//! ENCODE handler — the write router.
//!
//! ENCODE expresses *intent*: the text to remember, where it belongs,
//! and when its content happened. The mechanical decisions — memory
//! `kind`, `salience`, whether the write deduplicates, and which edges
//! get wired — are decided here, server-side, not by the client. The
//! wire `EncodeRequest` does not carry them.
//!
//! Without `txn_id`: validate + dedup check + embed + reserve id +
//! build a single-phase Write (UpsertMemory) and submit.
//! With `txn_id`: validate + embed + reserve a `MemoryId`, push to
//! the buffer, return a preview response. Writes happen at TXN_COMMIT.

use crate::clock::now_unix_nanos;
use redb::ReadableTable;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId, Salience, SessionId, SpaceId};
use brain_core::{SubjectId, TrustTier};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject};
use brain_metadata::{ContentHitRequest, SpaceEncodeReceipt, SpaceEncodeReceiptError};
use brain_protocol::envelope::request::EncodeRequest;
use brain_protocol::envelope::response::{
    EncodeResponse, EncodeStageArtifact, EncodeStageGraph, EncodeStageRecord, EncodeTrace,
    EncodeTraceArtifacts, EncodeTraceDedup, EncodeTraceEntity, EncodeTraceIndex,
    EncodeTraceRelation, EncodeTraceStage, EncodeTraceStageStatus, EncodeTraceStatement,
};
use brain_protocol::{StageKind, WaitMode};
use brain_storage::SpaceIdentity;

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::schema_scope;
use crate::handlers::writer_handle::real_writer_handle;
use crate::txn::{BufferedEncode, BufferedReplay};
use crate::write::{Phase, PhaseAck, Write, WriteId};
use crate::RequestCaller;

/// Microseconds elapsed since `start`, saturating into `u64`.
fn elapsed_us(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// Human-readable phase name for an async [`StageKind`], matching the
/// synchronous phase-name vocabulary used in [`EncodeTrace::stages`].
fn stage_kind_name(kind: StageKind) -> &'static str {
    match kind {
        StageKind::AutoEdge => "auto_edge",
        StageKind::TemporalEdge => "temporal_edge",
        StageKind::Extractor => "extractor",
        StageKind::Hype => "hype",
    }
}

/// Router-owned memory kind for an ENCODE. A real classifier is future
/// work; until then every text encode files as Episodic.
const DEFAULT_KIND: MemoryKind = MemoryKind::Episodic;

/// Router-owned salience floor for an ENCODE. The client supplies no
/// hint; the write router decides it.
const DEFAULT_SALIENCE: f32 = 0.5;

#[tracing::instrument(name = "brain.encode", skip_all)]
/// Reject the write when this namespace is KNOWN to have no usable LLM
/// provider credential.
///
/// Brain cannot ground a memory it has no key for: HyPE and the extraction
/// tier both need one, so a write admitted without a credential lands as text
/// with no questions, no entities and no statements. It looks stored, and
/// recall quietly gets worse.
///
/// ## This gate is deterministic
///
/// The credential store is local, so the probe is one point read and the
/// answer is definitive: a namespace with no registered key has **every**
/// ENCODE refused, not an unlucky fraction of them. The synchronous write
/// path still never blocks on a network round trip, because there is no
/// longer a remote to ask.
///
/// `None` is reserved for "could not find out" — a storage fault, or a
/// sealing key that is no longer loaded — and **admits** the write, because
/// neither is evidence that the tenant has no key. The derivation stages
/// re-resolve and retry when they run.
///
/// ## What a caller sees
///
/// A refusal is `LlmCredentialMissing`, terminal, naming the namespace and
/// what to do about it. That is the signal for "no key registered".
///
/// It is not the signal for a write that was admitted and then degraded —
/// the `Unavailable` case, and a deployment with no credential store at all.
/// For those, `publish_hype_completed` reports `StageOutcome::Failed` on the
/// encode trace, which is what separates "could not run" from "this text
/// warranted no questions". A caller diagnosing an empty graph reads the
/// stage statuses.
fn reject_if_no_llm_credential(ctx: &OpsContext) -> Result<(), OpError> {
    let Some(resolver) = ctx.llm_credential_resolver.as_ref() else {
        // No resolver wired (tests, credential-free deployments): admit.
        return Ok(());
    };
    let namespace = ctx.executor.caller_namespace;
    // One point read on the hot path, and only when a resolver is wired.
    // An unresolvable id falls back to the system namespace, matching how the
    // extractor worker names namespaces — the two must agree or the gate and
    // the derivation would disagree about which tenant this write belongs to.
    // The name→id registry is shard-level and is never split per tenant, so
    // this is the shard store deliberately: a per-namespace handle holds no
    // registry row and would name every caller the system namespace.
    let name = ctx
        .executor
        .stores
        .shared()
        .read_txn()
        .ok()
        .and_then(|rtxn| {
            brain_metadata::namespace::namespace_name(&rtxn, namespace)
                .ok()
                .flatten()
        })
        .unwrap_or_else(|| brain_extractors::SYSTEM_NAMESPACE.to_string());
    require_llm_for_encode(resolver.as_ref(), &name)
}

fn require_llm_for_encode(
    resolver: &dyn brain_llm::LlmCredentialResolver,
    namespace: &str,
) -> Result<(), OpError> {
    if resolver.can_serve(namespace, None) == Some(false) {
        return Err(OpError::LlmCredentialMissing {
            namespace: namespace.to_owned(),
            detail: resolver.missing_reason(namespace),
        });
    }
    Ok(())
}

pub async fn handle_encode(
    mut req: EncodeRequest,
    ctx: &OpsContext,
) -> Result<EncodeResponse, OpError> {
    if let Some(txn_id) = req.txn_id {
        return handle_encode_in_txn(req, txn_id, ctx).await;
    }

    // Opt-in synchronous write-analysis trace. When set we time each
    // synchronous phase and, after the durable write, wait for THIS write's
    // async stages to drain so the whole timeline comes back in one
    // response. When unset every `.then(...)` below is `None`, so the hot
    // path allocates nothing and takes no timestamps — `trace = false` is
    // byte-identical to before.
    // Write-completion mode: `Derived` blocks for async derivation + returns
    // the full trace; `Ack` (default) returns after the durable sync ack. This
    // is the single write knob (the `trace` bool is reads-only).
    let trace_enabled = req.wait == brain_protocol::WaitMode::Derived;
    let pipeline_start = trace_enabled.then(Instant::now);
    let mut trace_stages: Vec<EncodeTraceStage> = Vec::new();
    // Subscribe to the stage bus BEFORE the write so no `StageCompleted`
    // published between submit and the drain can be missed (same
    // subscribe-first discipline the SUBSCRIBE registry uses).
    let mut stage_rx = trace_enabled.then(|| ctx.events.receiver());

    // Validate the borrowed text and enforce the planner's operation budget.
    let t_validate = trace_enabled.then(Instant::now);
    validate_encode_request(&req, &ctx.planner_ctx)?;
    reject_if_no_llm_credential(ctx)?;
    if let Some(start) = t_validate {
        trace_stages.push(EncodeTraceStage {
            name: "validate".into(),
            status: EncodeTraceStageStatus::Ok,
            latency_us: elapsed_us(start),
            detail: String::new(),
            artifact: None,
        });
    }
    let salience = DEFAULT_SALIENCE;

    // 1b. Idempotency replay short-circuit. The same
    // request_id arriving twice must return the original response. The
    // writer's idempotency cache is keyed by WriteId, but it lives
    // behind submit() — by then we've already burned embedding work
    // and a slot reservation. Peek it up-front so a replay is free.
    // A mismatched request hash on the same WriteId is a Conflict.
    let real_writer = real_writer_handle(ctx)?;
    let write_id = WriteId::from_request(
        brain_core::RequestId::from(req.request_id),
        ctx.executor.caller_space,
    );
    let session_id = SessionId::from(req.session_id);
    let kind = DEFAULT_KIND;
    let embedder = crate::handlers::embed_credential::embedder_for_reactor_safe(
        ctx,
        &crate::handlers::embed_credential::caller_namespace_name(ctx),
        ctx.executor.caller_space.into(),
    )
    .await?;
    let embedding_model_fp = embedder.fingerprint();
    let request_hash = encode_request_hash(
        &req,
        embedding_model_fp,
        ctx.executor.caller_space,
        ctx.memory_subject()?,
        ctx.caller_trust_tier,
    );
    match real_writer.idempotency_lookup(write_id, Some(request_hash)) {
        crate::writer::submit::CacheLookup::Hit(cached) => {
            return reconstruct_encode_response(ctx, &req, &cached, salience, embedding_model_fp);
        }
        crate::writer::submit::CacheLookup::Conflict => {
            return Err(OpError::Conflict(format!(
                "encode request_id replay with different params: request_id={}",
                hex_short(&req.request_id),
            )));
        }
        crate::writer::submit::CacheLookup::Miss => {}
    }

    // 2. Content dedup is on by default; the client can opt out per request
    // (`allow_duplicates`) to force a distinct memory for byte-identical text.
    let content_hash = *blake3::hash(req.text.as_bytes()).as_bytes();
    let deduplicate = !req.allow_duplicates;

    // 3. Dedup check — default policy is content dedup, scoped to
    // (space, subject) as §4c r1 scopes it. On hit, return the existing
    // memory id without embedding or submitting a Write. The hit path
    // writes nothing: a re-assertion by the same writer refreshes no
    // recency, which is what stops re-submitting old text manufacturing a
    // recency boost (§12).
    if deduplicate {
        if let Some((existing, stored_fingerprint)) =
            lookup_fingerprint(ctx, content_hash, ctx.memory_subject()?)?
        {
            return Ok(EncodeResponse {
                memory_id: existing.raw(),
                was_deduplicated: true,
                salience,
                auto_edges_added: 0,
                lsn: 0,
                space_id: ctx.executor.caller_space.into(),
                session_id: req.session_id,
                kind: kind.into(),
                created_at_unix_nanos: 0,
                edges_out_count: 0,
                embedding_model_fp: stored_fingerprint,
                // Dedup hit — no fresh write, so no background stages
                // were queued. The client has nothing to wait for.
                pending_stages: Vec::new(),
                has_active_schema: schema_scope::has_active_schema(ctx),
                trace: None,
            });
        }
    }

    // 4. Embed text → vector. This runs only for writes that survived the
    // content-dedup check, because the duplicate path has no vector to store.
    // The shard's batch window carries this text through the model alongside
    // whatever other writes are waiting on the same shard, so a loaded shard
    // spends one forward pass on many rows instead of one pass each.
    let t_embed = trace_enabled.then(Instant::now);
    let vector = crate::embedding::embed_batched_reactor_safe(&embedder, &req.text)
        .await
        .map_err(|e| OpError::ExecError(brain_planner::ExecError::EmbedFailed(e)))?;
    // Captured before `vector`/`req.text` are moved into the write phase, so
    // the persist stage's record artifact can report the stored dimensions.
    let vector_dim = vector.len();
    let text_len = req.text.len();
    if let Some(start) = t_embed {
        // embed → the actual embedding this stage produced. Trace-only clone
        // (the vector is moved into the write phase below); skipped entirely
        // when `trace = false`.
        trace_stages.push(EncodeTraceStage {
            name: "embed".into(),
            status: EncodeTraceStageStatus::Ok,
            latency_us: elapsed_us(start),
            detail: format!("dim={}", vector.len()),
            artifact: Some(EncodeStageArtifact {
                vector: vector.to_vec(),
                ..Default::default()
            }),
        });
    }

    // 5. Reserve a fresh MemoryId via the writer's slot allocator.
    let t_reserve = trace_enabled.then(Instant::now);
    let memory_id = ctx
        .executor
        .writer
        .reserve_memory_id(ctx.executor.caller_namespace)
        .await
        .map_err(|e| OpError::ExecError(brain_planner::ExecError::WriterFailed(e)))?;
    if let Some(start) = t_reserve {
        trace_stages.push(EncodeTraceStage {
            name: "reserve".into(),
            status: EncodeTraceStageStatus::Ok,
            latency_us: elapsed_us(start),
            detail: format!("memory_id={}", memory_id.raw()),
            artifact: None,
        });
    }
    let created_at = now_unix_nanos();

    // Stage journal (S1 embed). The embed itself ran above, before the id
    // was reserved; we log it here so every write stage shares one
    // `memory_id` key and the eval probe can stitch a single write's
    // stages back together. Debug-level, so it costs nothing in prod.
    tracing::debug!(
        target: "brain_debug::stage",
        stage = "S1_embed",
        memory_id = memory_id.raw(),
        text_len = req.text.len(),
        vector_dim = vector.len(),
        "write stage: text embedded",
    );

    // 6. Build the single-phase Write: UpsertMemory. ENCODE carries no
    // client edges — auto/temporal-edge derivation is the workers' job,
    // enqueued post-commit by submit(). `req.text` is no longer read
    // after this point (the embedding ran off `&req.text` above and
    // `req.text` doesn't surface in the response). Move the string into
    // the phase instead of cloning it — clients can ship multi-KB
    // memories and that clone showed up in hot-path allocator traces.
    let auto_edges_added: u32 = 0;
    // §3c / §12a: both come from the credential and the path, never from the
    // request. A self-declared tier is the first thing an attacker would set,
    // and a self-declared subject would let one credential file its writes
    // under an identity whose erasure it does not control.
    let subject = ctx.memory_subject()?;
    let tier = ctx.caller_trust_tier;
    let phases: Vec<Phase> = vec![Phase::UpsertMemory {
        id: memory_id,
        text: std::mem::take(&mut req.text),
        vector: Box::new(vector),
        kind,
        salience: Salience::new(salience),
        session_id,
        subject,
        tier,
        created_at_unix_nanos: created_at,
        occurred_at_unix_nanos: req.occurred_at_unix_nanos,
        arena_slot: memory_id.slot(),
        embedding_model_fp,
        content_hash: if deduplicate {
            Some(content_hash)
        } else {
            None
        },
        deduplicate,
    }];

    // 7. Submit.
    let t_persist = trace_enabled.then(Instant::now);
    let write = Write::from_phases(write_id, ctx.executor.caller_space, phases)
        .with_namespace(ctx.executor.caller_namespace)
        .with_space_string(ctx.executor.caller_space_string.clone())
        .with_request_hash(request_hash);
    let ack = real_writer
        .submit(write)
        .await
        .map_err(|e| OpError::ExecError(brain_planner::ExecError::WriterFailed(e)))?;
    debug_assert!(matches!(ack.phase_acks[0], PhaseAck::UpsertedMemory(_)));
    if let Some(start) = t_persist {
        // persist → the durable metadata row this stage wrote, carrying the
        // real WAL log-sequence number the write landed at.
        let kind_byte = match kind {
            MemoryKind::Episodic => 0,
            MemoryKind::Semantic => 1,
            MemoryKind::Consolidated => 2,
        };
        trace_stages.push(EncodeTraceStage {
            name: "persist".into(),
            status: EncodeTraceStageStatus::Ok,
            latency_us: elapsed_us(start),
            detail: format!("lsn={}", ack.lsn_first.raw()),
            artifact: Some(EncodeStageArtifact {
                record: Some(EncodeStageRecord {
                    memory_id: memory_id.raw(),
                    kind: kind_byte,
                    salience,
                    created_at_unix_nanos: created_at,
                    occurred_at_unix_nanos: req.occurred_at_unix_nanos.unwrap_or(0),
                    vector_dim: vector_dim as u32,
                    text_len: text_len as u32,
                    lsn: ack.lsn_first.raw(),
                }),
                ..Default::default()
            }),
        });
    }

    // Stage journal (S2 WAL fsync + S3 arena/redb/HNSW persist). The ack
    // returning at all is the durability signal: WAL-before-ack means the
    // record is fsynced and the memory row + arena slot + HNSW point are
    // live. `lsn` is the durable log position; the extractor stages fire
    // asynchronously off `pending_stages`.
    tracing::debug!(
        target: "brain_debug::stage",
        stage = "S2_S3_durable",
        memory_id = memory_id.raw(),
        lsn = ack.lsn_first.raw(),
        "write stage: WAL durable + memory persisted",
    );

    // Project the write's pending background stages onto the wire
    // response. Clients waiting via `--wait` decrement this list as
    // `StageCompleted` events arrive on the subscribe stream. This is the
    // documented async-completion join key (lsn + pending_stages) and is
    // ALWAYS surfaced, trace or not — the synchronous drain below is an
    // additive convenience for opted-in callers, not a replacement.
    let pending_stages: Vec<StageKind> = ack
        .pending_stages
        .iter()
        .filter(|s| s.memory_id == memory_id)
        .map(|s| s.stage_kind)
        .collect();

    // Synchronous trace: wait for this write's async stages to drain, then
    // resolve the artifacts they produced, and assemble the full timeline.
    // `trace = false` skips this entirely (nothing timed, no bus receiver,
    // no wait).
    let trace = if trace_enabled {
        if let Some(rx) = stage_rx.as_mut() {
            await_stage_completions(
                memory_id,
                &pending_stages,
                ctx.encode_trace_drain_window,
                rx,
                &mut trace_stages,
            )
            .await;
        }
        let artifacts = build_encode_artifacts(ctx, memory_id, false, None);
        // extractor → the typed graph this write produced. Attach it to the
        // async `extractor` stage so the trace is per-stage (embed→vector,
        // persist→record, extractor→graph), mirroring the durable bundle the
        // extractor worker persists for later MEMORY_INSPECT. HyPE's own
        // `hype` stage is folded into `pending_stages` alongside auto_edge /
        // temporal_edge / extractor (it runs over every item the extractor
        // batch processes, so it's enqueued 1:1 with `extractor`) and was
        // already awaited by `await_stage_completions` above; by the time
        // that event fires the HyPE questions are already durable
        // (`HypeGenerator::generate_for` persists before publishing), so
        // reading the bundle now sees them.
        let bundle = crate::memory_artifact::read_memory_artifact(
            ctx.executor.tenant_store()?.as_ref(),
            ctx.executor.caller_scope(),
            memory_id,
        )
        .ok()
        .flatten();

        // extractor → the derived knowledge graph.
        let graph = encode_artifacts_to_graph(&artifacts);
        if let Some(stage) = trace_stages
            .iter_mut()
            .find(|s| s.name == stage_kind_name(StageKind::Extractor))
        {
            stage.artifact = Some(EncodeStageArtifact {
                graph: Some(graph),
                ..Default::default()
            });
        }
        // persist → also carry the analyzed keyword terms (the exact tokens the
        // memory_text index matches on), read from the durable bundle.
        if let Some(kw) = bundle
            .as_ref()
            .map(|b| b.keyword_fields.clone())
            .filter(|k| !k.is_empty())
        {
            if let Some(stage) = trace_stages.iter_mut().find(|s| s.name == "persist") {
                match stage.artifact.as_mut() {
                    Some(art) => art.keyword_fields = kw,
                    None => {
                        stage.artifact = Some(EncodeStageArtifact {
                            keyword_fields: kw,
                            ..Default::default()
                        });
                    }
                }
            }
        }
        // hype → the hypothetical questions the write-time HyPE worker
        // generated, read back from the durable bundle and attached to the
        // `hype` trace stage `await_stage_completions` already recorded
        // above (real `Ok`/`Empty`/`Timeout` status from the genuine
        // `StageCompleted{Hype}` event, not a synthetic one). Absent
        // entirely when HyPE was never enqueued for this write (extraction
        // itself didn't enqueue — see the `pending_stages` construction in
        // `writer::submit`), same as any other stage that never queued.
        if let Some(hype) = bundle
            .as_ref()
            .map(|b| b.hype_questions.clone())
            .filter(|h| !h.is_empty())
        {
            if let Some(stage) = trace_stages
                .iter_mut()
                .find(|s| s.name == stage_kind_name(StageKind::Hype))
            {
                stage.artifact = Some(EncodeStageArtifact {
                    hype_questions: hype,
                    ..Default::default()
                });
            }
        }

        Some(EncodeTrace {
            stages: trace_stages,
            artifacts,
            total_latency_us: pipeline_start.map(elapsed_us).unwrap_or(0),
        })
    } else {
        None
    };

    Ok(EncodeResponse {
        memory_id: memory_id.into(),
        was_deduplicated: false,
        salience,
        auto_edges_added,
        lsn: ack.lsn_first.raw(),
        space_id: ctx.executor.caller_space.into(),
        session_id: req.session_id,
        kind: kind.into(),
        created_at_unix_nanos: created_at,
        edges_out_count: auto_edges_added,
        embedding_model_fp,
        pending_stages,
        has_active_schema: schema_scope::has_active_schema(ctx),
        trace,
    })
}

/// Wait for THIS write's queued async stages (`pending`) to publish their
/// `StageCompleted` events on the per-shard bus, appending one
/// [`EncodeTraceStage`] per completion in arrival order. Bounded by
/// `drain_window` (`OpsContext::encode_trace_drain_window`): any stage still
/// outstanding when the deadline fires is appended as `Timeout` (its event
/// still flows through SUBSCRIBE later) so the ENCODE never hangs. The wait
/// is event-driven and returns the instant the last stage completes, so the
/// window bounds only a stalled worker, not the happy path. Filters strictly
/// on `memory_id` so a concurrent write's stages can't be mis-attributed.
///
/// The Glommio-timer race mirrors [`crate::handlers::subscribe`]: the
/// receiver is a `tokio::sync::broadcast` channel polled with
/// `futures_lite`, and the deadline uses the shard timer. The non-Linux
/// build has no shard timer, so it records the queued stages as `Timeout`
/// immediately rather than blocking.
#[cfg(target_os = "linux")]
async fn await_stage_completions(
    memory_id: MemoryId,
    pending: &[StageKind],
    drain_window: Duration,
    rx: &mut tokio::sync::broadcast::Receiver<crate::subscribe::EventEnvelope>,
    stages: &mut Vec<EncodeTraceStage>,
) {
    use brain_protocol::envelope::response::EventType;
    use futures_lite::FutureExt;
    use tokio::sync::broadcast::error::RecvError;

    let stage_start = Instant::now();
    let deadline = stage_start + drain_window;
    let mut remaining: Vec<StageKind> = pending.to_vec();

    while !remaining.is_empty() {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let wait = deadline - now;
        let recv_arm = async { Some(rx.recv().await) };
        let timer_arm = async {
            glommio::timer::sleep(wait).await;
            None
        };
        match recv_arm.or(timer_arm).await {
            Some(Ok(env)) => {
                if env.event_type != EventType::StageCompleted || env.memory_id != memory_id {
                    continue;
                }
                let Some(kind) = env.stage_kind else { continue };
                let Some(pos) = remaining.iter().position(|k| *k == kind) else {
                    continue;
                };
                remaining.remove(pos);
                stages.push(EncodeTraceStage {
                    name: stage_kind_name(kind).into(),
                    status: stage_status_from_env(&env),
                    latency_us: elapsed_us(stage_start),
                    detail: stage_detail_from_env(&env),
                    artifact: None,
                });
            }
            // A lagged trace subscriber just retries — the write is already
            // durable, this is best-effort observability.
            Some(Err(RecvError::Lagged(_))) => continue,
            Some(Err(RecvError::Closed)) => break,
            // Timer fired first.
            None => break,
        }
    }

    for kind in remaining {
        stages.push(EncodeTraceStage {
            name: stage_kind_name(kind).into(),
            status: EncodeTraceStageStatus::Timeout,
            latency_us: 0,
            detail: "stage did not complete within the trace wait window".into(),
            artifact: None,
        });
    }
}

#[cfg(not(target_os = "linux"))]
async fn await_stage_completions(
    _memory_id: MemoryId,
    pending: &[StageKind],
    _drain_window: Duration,
    _rx: &mut tokio::sync::broadcast::Receiver<crate::subscribe::EventEnvelope>,
    stages: &mut Vec<EncodeTraceStage>,
) {
    // No shard timer off Linux (Brain runs on Linux); record the queued
    // stages as Timeout so the trace shape is identical without blocking.
    for kind in pending {
        stages.push(EncodeTraceStage {
            name: stage_kind_name(*kind).into(),
            status: EncodeTraceStageStatus::Timeout,
            latency_us: 0,
            detail: "stage drain unavailable off Linux".into(),
            artifact: None,
        });
    }
}

/// Map a drained stage's `StageOutcome` to the trace status. `Empty`
/// (ran-but-produced-nothing) is `Ok` for trace purposes — the stage
/// completed cleanly; the empty artifact lists tell the rest of the story.
#[cfg(target_os = "linux")]
fn stage_status_from_env(env: &crate::subscribe::EventEnvelope) -> EncodeTraceStageStatus {
    use brain_protocol::StageOutcome;
    match env.stage_outcome {
        Some(StageOutcome::Failed) => EncodeTraceStageStatus::Failed,
        _ => EncodeTraceStageStatus::Ok,
    }
}

/// Render a drained stage's payload into a human-readable `detail` string:
/// produced counts for the extractor, edge counts for the edge stages.
#[cfg(target_os = "linux")]
fn stage_detail_from_env(env: &crate::subscribe::EventEnvelope) -> String {
    use brain_protocol::StagePayload;
    match &env.stage_payload {
        Some(StagePayload::Extractor(p)) => {
            let mut s = format!(
                "entities={} statements={} relations={} audit={:?}",
                p.entity_count, p.statement_count, p.relation_count, p.audit_status
            );
            if !p.error_message.is_empty() {
                s.push_str(&format!(" error={}", p.error_message));
            }
            s
        }
        Some(StagePayload::AutoEdge(p)) => format!("edges={}", p.edges_written),
        Some(StagePayload::TemporalEdge(p)) => format!("edges={}", p.edges_written),
        Some(StagePayload::Hype(p)) => format!("questions={}", p.questions_written),
        None => String::new(),
    }
}

/// Fold the trace's already-resolved [`EncodeTraceArtifacts`] (entities /
/// statements / relations) into a renderable [`EncodeStageGraph`] for the
/// `extractor` stage's per-stage artifact. Entities become nodes (they carry
/// ids); statement objects and relation endpoints are matched back to those
/// node ids by canonical name. A statement object that isn't a mentioned
/// entity in this write is a literal value (e.g. "manages **the billing
/// platform team**") — it gets a synthetic `"literal"` node (deduped by id
/// within this call) instead of the all-zero placeholder, so the rendered
/// graph carries the real value. An edge whose entity endpoint does not
/// resolve to a node (a subject beyond the enrichment cap, or a relation
/// endpoint this write did not mention) is skipped rather than rendered
/// against the all-zero id — a nil endpoint is a dangling edge, mirroring
/// [`enrichment_to_graph_counted`](crate::memory_artifact::enrichment_to_graph_counted).
/// The synthetic id comes from the shared
/// [`literal_node_id`](crate::memory_artifact::literal_node_id), so this live
/// trace and the durable `MEMORY_INSPECT` bundle agree on one id per fact.
fn encode_artifacts_to_graph(artifacts: &EncodeTraceArtifacts) -> EncodeStageGraph {
    use brain_protocol::envelope::response::{EncodeGraphEdge, EncodeGraphNode};

    use crate::memory_artifact::literal_node_id;

    let mut nodes: Vec<EncodeGraphNode> = artifacts
        .entities
        .iter()
        .map(|e| EncodeGraphNode {
            id: e.id,
            name: e.name.clone(),
            kind: "entity".to_string(),
            type_qname: e.type_qname.clone(),
        })
        .collect();

    // Only named entities are keyed: an unnamed one has no name to be found
    // by, and keying it under a stand-in would wire every unnamed endpoint
    // to it.
    let id_by_name: std::collections::HashMap<&str, [u8; 16]> = artifacts
        .entities
        .iter()
        .filter_map(|e| e.name.as_deref().map(|name| (name, e.id)))
        .collect();
    let lookup = |name: Option<&str>| id_by_name.get(name?).copied();

    let mut seen_literals: std::collections::HashSet<[u8; 16]> = std::collections::HashSet::new();
    let mut edges: Vec<EncodeGraphEdge> = Vec::new();
    for s in &artifacts.statements {
        let Some(source) = lookup(s.subject_name.as_deref()) else {
            tracing::debug!(
                subject = ?s.subject_name,
                predicate = %s.predicate,
                "encode trace: statement subject not among this write's entities; edge skipped",
            );
            continue;
        };
        let target = match lookup(s.object_name.as_deref()) {
            Some(id) => id,
            None => {
                // No label means an entity object that is unnamed: there is
                // neither a node to find nor a literal to mint.
                let Some(label) = s.object_name.as_deref() else {
                    tracing::debug!(
                        predicate = %s.predicate,
                        "encode trace: statement object is an unnamed entity; edge skipped",
                    );
                    continue;
                };
                let lit_id = literal_node_id(&source, &s.predicate, label);
                if seen_literals.insert(lit_id) {
                    nodes.push(EncodeGraphNode {
                        id: lit_id,
                        name: s.object_name.clone(),
                        kind: "literal".to_string(),
                        type_qname: String::new(),
                    });
                }
                lit_id
            }
        };
        edges.push(EncodeGraphEdge {
            source,
            target,
            predicate: s.predicate.clone(),
            kind: "statement".to_string(),
            confidence: s.confidence,
            event_at_unix_nanos: s.event_at_unix_nanos,
        });
    }
    for r in &artifacts.relations {
        let (Some(source), Some(target)) = (
            lookup(r.source_name.as_deref()),
            lookup(r.target_name.as_deref()),
        ) else {
            tracing::debug!(
                source = ?r.source_name,
                predicate = %r.predicate,
                target = ?r.target_name,
                "encode trace: relation endpoint not among this write's entities; edge skipped",
            );
            continue;
        };
        edges.push(EncodeGraphEdge {
            source,
            target,
            predicate: r.predicate.clone(),
            kind: "relation".to_string(),
            confidence: 1.0,
            // A typed relation row carries no event time of its own.
            event_at_unix_nanos: None,
        });
    }

    EncodeStageGraph { nodes, edges }
}

/// Resolve the typed-graph rows + index state this write produced into the
/// trace's `artifacts` section. Entities / statements / relations are read
/// back through the same enrichment resolver RECALL uses (`include_graph`),
/// so the content is real (canonical names, predicates, confidences), not
/// just counts. Index membership is derived from what the write wired
/// rather than probed — the memory always lands in the HNSW, text indexing
/// depends on the dispatchers being provisioned, and statement indexing
/// only applies when statements were produced.
fn build_encode_artifacts(
    ctx: &OpsContext,
    memory_id: MemoryId,
    was_deduplicated: bool,
    matched_memory_id: Option<MemoryId>,
) -> EncodeTraceArtifacts {
    // The store is held for the whole projection: the entity keys borrow
    // from it, and a graph node's label is what a mention under a subject's
    // key spells — there is no name column to read instead.
    let store = ctx.executor.tenant_store();
    let opened = store.as_ref().map_err(|e| e.to_string()).and_then(|s| {
        let keys = s.entity_keys().map_err(|e| e.to_string())?;
        let rtxn = s.read_txn().map_err(|e| e.to_string())?;
        Ok((rtxn, keys))
    });
    let (entities, statements, relations) = match opened {
        Ok((rtxn, keys)) => {
            let scope = brain_metadata::RowScope::new(
                ctx.executor.caller_namespace,
                ctx.executor.caller_space,
            );
            match crate::handlers::graph_enrichment::fetch_enrichment_for(
                &[memory_id],
                scope,
                None,
                &rtxn,
                keys,
            ) {
                Ok(mut enr) => {
                    let g = enr.pop().unwrap_or_else(|| {
                        brain_protocol::envelope::response::GraphEnrichment {
                            entities: Vec::new(),
                            statements: Vec::new(),
                            relations: Vec::new(),
                        }
                    });
                    let entities: Vec<EncodeTraceEntity> = g
                        .entities
                        .into_iter()
                        .map(|e| EncodeTraceEntity {
                            id: e.id,
                            name: e.name,
                            type_qname: e.type_qname,
                        })
                        .collect();
                    let statements: Vec<EncodeTraceStatement> = g
                        .statements
                        .into_iter()
                        .map(|s| EncodeTraceStatement {
                            id: s.id,
                            subject_name: s.subject_name,
                            predicate: s.predicate,
                            object_name: s.object_label,
                            confidence: s.confidence,
                            event_at_unix_nanos: s.event_at_unix_nanos,
                        })
                        .collect();
                    let relations: Vec<EncodeTraceRelation> = g
                        .relations
                        .into_iter()
                        .map(|r| EncodeTraceRelation {
                            source_name: r.from_name,
                            predicate: r.predicate,
                            target_name: r.to_name,
                        })
                        .collect();
                    (entities, statements, relations)
                }
                Err(_) => (Vec::new(), Vec::new(), Vec::new()),
            }
        }
        Err(_) => (Vec::new(), Vec::new(), Vec::new()),
    };

    let ok_or_skip = |present: bool| {
        if present {
            EncodeTraceStageStatus::Ok
        } else {
            EncodeTraceStageStatus::Skipped
        }
    };
    let has_statements = !statements.is_empty();
    let indexes = vec![
        // The memory HNSW is mandatory and always receives the new vector.
        EncodeTraceIndex {
            name: "memory_hnsw".into(),
            status: EncodeTraceStageStatus::Ok,
        },
        EncodeTraceIndex {
            name: "memory_text".into(),
            status: ok_or_skip(ctx.lexical.indexes_memories()),
        },
        EncodeTraceIndex {
            name: "statement_text".into(),
            status: ok_or_skip(has_statements && ctx.lexical.indexes_statements()),
        },
    ];

    EncodeTraceArtifacts {
        entities,
        statements,
        relations,
        indexes,
        dedup: EncodeTraceDedup {
            was_deduplicated,
            matched_memory_id: matched_memory_id.map(|m| m.raw()),
        },
    }
}

/// Look up a dedup index entry to deduplicate against an existing memory.
///
/// Returns `Some(MemoryId)` when the caller's `(space, subject)` partition
/// already holds this content under that partition's keyed digest.
///
/// Three outcomes, and only one of them is a miss. A partition with no MAC
/// key has no entries, so there is nothing to collide with and `None` is the
/// truth. A key that is present and will not open, and a storage failure
/// reading the index, are **refusals**: an entry whose digest cannot be
/// computed is not evidence that the text is new, and answering "no match"
/// there would admit a duplicate write — a correctness failure, not a
/// privacy one. What reaches the caller is coarse (**I5**); which key was
/// missing is in the log and nowhere else.
fn lookup_fingerprint(
    ctx: &OpsContext,
    content_hash: [u8; 32],
    subject: Option<brain_metadata::tables::memory::MemorySubject>,
) -> Result<Option<(MemoryId, [u8; 16])>, OpError> {
    use brain_metadata::tables::fingerprint as fp;

    let read_failed = |detail: &str| {
        OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(
            detail.to_string(),
        ))
    };
    let store = ctx.executor.tenant_store()?;
    let rtxn = store.read_txn().map_err(|e| read_failed(&e.to_string()))?;
    let subject_id = subject.map(brain_metadata::tables::memory::MemorySubject::subject);
    let mac = match fp::dedup_mac(
        &rtxn,
        store.subject_keys(),
        ctx.executor.caller_namespace.raw(),
        ctx.executor.caller_space,
        subject_id,
    ) {
        Ok(Some(mac)) => mac,
        Ok(None) => return Ok(None),
        Err(e) => {
            tracing::warn!(
                target: "brain_ops::encode",
                refusal = %e,
                "dedup index key unreachable; refusing the write rather than admitting \
                 a write that may be a duplicate",
            );
            return Err(read_failed("dedup index unavailable"));
        }
    };
    let t = rtxn
        .open_table(fp::FINGERPRINTS_TABLE)
        .map_err(|e| read_failed(&e.to_string()))?;
    let digest = mac.digest(&content_hash);
    let key = fp::fingerprint_key(ctx.executor.caller_space, subject_id, &digest);
    let found = t.get(&key).map_err(|e| read_failed(&e.to_string()))?;
    let Some(found) = found else {
        return Ok(None);
    };
    let memory_id = found.value().memory_id();
    let memories = rtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .map_err(|error| read_failed(&error.to_string()))?;
    let row = memories
        .get(&memory_id.to_be_bytes())
        .map_err(|error| read_failed(&error.to_string()))?
        .ok_or_else(|| read_failed("dedup index names a missing memory"))?
        .value();
    if memory_id.namespace() != ctx.executor.caller_namespace
        || row.memory_id_bytes != memory_id.to_be_bytes()
        || row.namespace_id != ctx.executor.caller_namespace.raw()
        || row.space_id_bytes != *ctx.executor.caller_space.0.as_bytes()
        || row.subject_bytes != subject_id.map(|subject| subject.to_bytes())
        || row.content_hash != Some(digest)
        || !row.is_active()
    {
        return Err(read_failed("dedup index and memory scope disagree"));
    }
    Ok(Some((memory_id, row.embedding_model_fp)))
}

fn validate_encode_request(
    request: &EncodeRequest,
    context: &brain_planner::PlannerContext,
) -> Result<(), OpError> {
    brain_planner::validate_text(&request.text)?;
    brain_planner::cost::check_budget(brain_planner::cost::cost_encode(false, 0), context)?;
    Ok(())
}

/// An owned ENCODE authorized for the effective caller's named space.
pub struct ValidatedNativeEncode {
    request: EncodeRequest,
    namespace_name: String,
    space: SpaceId,
    candidate_subject: Option<SubjectId>,
    tier: TrustTier,
}

impl ValidatedNativeEncode {
    pub fn new(
        request: EncodeRequest,
        caller: &RequestCaller,
        context: &brain_planner::PlannerContext,
    ) -> Result<Self, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "ENCODE")?;
        if caller.space_id == SpaceId::NIL || caller.namespace.is_empty() {
            return Err(OpError::Unauthorized(
                "ENCODE requires an authenticated namespace and space".into(),
            ));
        }
        validate_encode_request(&request, context)?;
        Ok(Self {
            request,
            namespace_name: caller.namespace.clone(),
            space: caller.space_id,
            candidate_subject: caller.mention_subject(),
            tier: caller.trust_tier(),
        })
    }

    pub fn namespace_name(&self) -> &str {
        &self.namespace_name
    }

    pub fn space_id(&self) -> SpaceId {
        self.space
    }

    /// Select the serving dispatcher for the authorized, resolved scope.
    pub async fn select(
        self,
        ctx: &OpsContext,
        namespace: NamespaceId,
        identity: SpaceIdentity,
    ) -> Result<PreparedNativeEncode, OpError> {
        if let Some(resolver) = ctx.llm_credential_resolver.clone() {
            let namespace = self.namespace_name.clone();
            glommio::executor()
                .spawn_blocking(move || require_llm_for_encode(resolver.as_ref(), &namespace))
                .await?;
        }
        let dispatcher = crate::handlers::embed_credential::embedder_for_reactor_safe(
            ctx,
            &self.namespace_name,
            self.space.into(),
        )
        .await?;
        self.prepare(namespace, identity, dispatcher)
    }

    /// Bind the request to the generation and dispatcher selected by its serving owner.
    pub fn prepare(
        self,
        namespace: NamespaceId,
        identity: SpaceIdentity,
        dispatcher: Arc<dyn Dispatcher>,
    ) -> Result<PreparedNativeEncode, OpError> {
        if namespace.is_system() || identity.space() != self.space {
            return Err(OpError::Unauthorized(
                "ENCODE requires the authenticated namespace and selected space".into(),
            ));
        }
        let subject = MemorySubject::for_scope(namespace, self.space, self.candidate_subject)
            .map_err(|error| OpError::InvalidRequest(error.to_string()))?;
        let embedding_model_fp = dispatcher.fingerprint();
        let request_digest = encode_request_hash(
            &self.request,
            embedding_model_fp,
            self.space,
            subject,
            self.tier,
        );
        let content_hash = (!self.request.allow_duplicates)
            .then(|| *blake3::hash(self.request.text.as_bytes()).as_bytes());
        Ok(PreparedNativeEncode {
            request: self.request,
            identity,
            namespace,
            subject,
            tier: self.tier,
            dispatcher,
            embedding_model_fp,
            request_digest,
            content_hash,
        })
    }
}

/// Exact request facts retained through preflight, embedding and write assembly.
pub struct PreparedNativeEncode {
    request: EncodeRequest,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    subject: Option<MemorySubject>,
    tier: TrustTier,
    dispatcher: Arc<dyn Dispatcher>,
    embedding_model_fp: [u8; 16],
    request_digest: [u8; 32],
    content_hash: Option<[u8; 32]>,
}

impl PreparedNativeEncode {
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    pub fn request_id(&self) -> RequestId {
        RequestId::from(self.request.request_id)
    }

    pub fn request_digest(&self) -> &[u8; 32] {
        &self.request_digest
    }

    pub fn subject(&self) -> Option<MemorySubject> {
        self.subject
    }

    pub fn tier(&self) -> TrustTier {
        self.tier
    }

    pub fn session_id(&self) -> SessionId {
        SessionId::from(self.request.session_id)
    }

    pub fn content_hash(&self) -> Option<[u8; 32]> {
        self.content_hash
    }

    pub fn deduplicate(&self) -> bool {
        self.content_hash.is_some()
    }

    pub fn wait(&self) -> WaitMode {
        self.request.wait
    }

    pub fn txn_id(&self) -> Option<[u8; 16]> {
        self.request.txn_id
    }

    pub fn embedding_model_fp(&self) -> [u8; 16] {
        self.embedding_model_fp
    }

    pub fn content_hit_request(
        &self,
    ) -> Result<Option<ContentHitRequest>, SpaceEncodeReceiptError> {
        self.content_hash
            .map(|content_hash| {
                ContentHitRequest::new(
                    self.identity,
                    self.namespace,
                    self.request_id(),
                    self.request_digest,
                    content_hash,
                    SessionId::from(self.request.session_id),
                    self.subject,
                )
            })
            .transpose()
    }

    pub async fn embed(&self) -> Result<[f32; VECTOR_DIM], OpError> {
        crate::embedding::embed_batched_reactor_safe(&self.dispatcher, &self.request.text)
            .await
            .map_err(|error| OpError::ExecError(brain_planner::ExecError::EmbedFailed(error)))
    }

    /// Assemble a single write using the ID reserved by the owning generation.
    pub fn into_write(
        self,
        memory_id: MemoryId,
        vector: [f32; VECTOR_DIM],
        created_at_unix_nanos: u64,
    ) -> Result<Write, OpError> {
        if memory_id.namespace() != self.namespace
            || memory_id.version() == 0
            || memory_id.reserved() != 0
        {
            return Err(OpError::Internal(
                "allocated memory ID does not belong to the prepared ENCODE".into(),
            ));
        }
        let space = self.identity.space();
        let write_id = WriteId::from_request(self.request_id(), space);
        let deduplicate = self.deduplicate();
        let phase = Phase::UpsertMemory {
            id: memory_id,
            text: self.request.text,
            vector: Box::new(vector),
            kind: DEFAULT_KIND,
            salience: Salience::new(DEFAULT_SALIENCE),
            session_id: SessionId::from(self.request.session_id),
            subject: self.subject,
            tier: self.tier,
            created_at_unix_nanos,
            occurred_at_unix_nanos: self.request.occurred_at_unix_nanos,
            arena_slot: memory_id.slot(),
            embedding_model_fp: self.embedding_model_fp,
            content_hash: self.content_hash,
            deduplicate,
        };
        Ok(Write::single(write_id, space, phase)
            .with_namespace(self.namespace)
            .with_request_hash(self.request_digest))
    }

    /// Consume the prepared native request into the transaction's bounded
    /// ENCODE value. Keeping this construction beside `into_write` ensures
    /// standalone and buffered writes retain the same validated facts.
    pub fn into_buffered_encode(
        self,
        memory_id: MemoryId,
        vector: [f32; VECTOR_DIM],
        created_at_unix_nanos: u64,
    ) -> Result<BufferedEncode, OpError> {
        if memory_id.namespace() != self.namespace
            || memory_id.version() == 0
            || memory_id.reserved() != 0
        {
            return Err(OpError::Internal(
                "allocated memory ID does not belong to the prepared ENCODE".into(),
            ));
        }
        let text_size = u32::try_from(self.request.text.len()).map_err(|_| {
            OpError::InvalidRequest("ENCODE text length exceeds metadata capacity".into())
        })?;
        let space_id = self.identity.space();
        let session_id = SessionId::from(self.request.session_id);
        let metadata = MemoryMetadata::new_active(
            memory_id,
            self.namespace,
            space_id,
            session_id,
            memory_id.slot(),
            memory_id.version(),
            self.subject,
            self.tier,
            DEFAULT_KIND,
            self.embedding_model_fp,
            DEFAULT_SALIENCE,
            text_size,
            created_at_unix_nanos,
        )
        .with_occurred_at(self.request.occurred_at_unix_nanos);

        Ok(BufferedEncode {
            memory_id,
            metadata,
            text: self.request.text,
            vector,
            edges: Vec::new(),
            kind: DEFAULT_KIND,
            session_id,
            salience_initial: DEFAULT_SALIENCE,
            fingerprint: self.embedding_model_fp,
            request_id: self.request.request_id,
            request_hash: self.request_digest,
            created_at_unix_nanos,
            occurred_at_unix_nanos: self.request.occurred_at_unix_nanos,
            space_id,
            subject: self.subject,
            tier: self.tier,
        })
    }
}

/// Project the immutable acknowledgment for a committed exact-space request.
pub fn encode_ack(receipt: &SpaceEncodeReceipt) -> EncodeResponse {
    use brain_storage::wal::payload::SpaceEncodeStage;
    EncodeResponse {
        memory_id: receipt.memory_id().raw(),
        was_deduplicated: receipt.was_deduplicated(),
        salience: receipt.salience(),
        auto_edges_added: 0,
        lsn: receipt.lsn().raw(),
        space_id: receipt.identity().space().into(),
        session_id: receipt.session_id().raw(),
        kind: receipt.kind().into(),
        created_at_unix_nanos: receipt.operation_time_unix_nanos(),
        edges_out_count: 0,
        embedding_model_fp: receipt.embedding_model_fp(),
        pending_stages: receipt
            .queued_stages()
            .map(|stage| match stage {
                SpaceEncodeStage::Extractor => StageKind::Extractor,
                SpaceEncodeStage::AutoEdge => StageKind::AutoEdge,
                SpaceEncodeStage::TemporalEdge => StageKind::TemporalEdge,
            })
            .collect(),
        has_active_schema: receipt.has_active_schema(),
        trace: None,
    }
}

/// Digest of the stored operation, including its effective write identity.
/// Request IDs identify retries. Completion wait and transaction IDs affect
/// delivery and buffering without changing the stored operation.
fn encode_request_hash(
    req: &EncodeRequest,
    embedding_model_fp: [u8; 16],
    space: brain_core::SpaceId,
    subject: Option<brain_metadata::tables::memory::MemorySubject>,
    tier: brain_core::TrustTier,
) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"brain.encode.operation\0");
    hash.update(&(req.text.len() as u64).to_be_bytes());
    hash.update(req.text.as_bytes());
    hash.update(&req.session_id.to_be_bytes());
    hash.update(space.0.as_bytes());
    hash.update(&embedding_model_fp);
    hash.update(&[
        DEFAULT_KIND as u8,
        tier as u8,
        u8::from(req.allow_duplicates),
    ]);
    hash.update(&DEFAULT_SALIENCE.to_bits().to_be_bytes());
    match subject {
        Some(subject) => {
            hash.update(&[1]);
            hash.update(&subject.to_bytes());
        }
        None => {
            hash.update(&[0]);
        }
    }
    match req.occurred_at_unix_nanos {
        Some(time) => {
            hash.update(&[1]);
            hash.update(&time.to_be_bytes());
        }
        None => {
            hash.update(&[0]);
        }
    }
    *hash.finalize().as_bytes()
}

/// Build the response for an idempotency-replay hit. The cached
/// `WriteAck` carries the original memory_id (in phase_acks[0]) and
/// LSN; the `created_at` field is recovered by reading the row from
/// `MEMORIES_TABLE` since the apply stamped it there. Everything else
/// is deterministic from the request.
fn reconstruct_encode_response(
    ctx: &OpsContext,
    req: &EncodeRequest,
    cached: &crate::write::WriteAck,
    salience: f32,
    embedding_model_fp: [u8; 16],
) -> Result<EncodeResponse, OpError> {
    let memory_id = match cached.phase_acks.first() {
        Some(PhaseAck::UpsertedMemory(id)) => *id,
        _ => {
            return Err(OpError::Internal(
                "idempotency cache hit but phase_acks[0] is not UpsertedMemory".into(),
            ));
        }
    };
    let auto_edges_added = cached
        .phase_acks
        .iter()
        .filter(|a| matches!(a, PhaseAck::Linked))
        .count() as u32;

    // Recover the original created_at by reading the row. Cache hits
    // are rare; the extra read is cheaper than carrying created_at on
    // every PhaseAck for this one case.
    let created_at = {
        let rtxn = ctx.executor.tenant_store()?.read_txn().map_err(|e| {
            OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
        })?;
        let t = rtxn
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .map_err(|e| {
                OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
            })?;
        t.get(memory_id.to_be_bytes())
            .ok()
            .flatten()
            .map(|g| g.value().created_at_unix_nanos)
            .unwrap_or(0)
    };

    let pending_stages = cached
        .pending_stages
        .iter()
        .filter(|s| s.memory_id == memory_id)
        .map(|s| s.stage_kind)
        .collect();

    Ok(EncodeResponse {
        memory_id: memory_id.into(),
        was_deduplicated: false,
        salience,
        auto_edges_added,
        lsn: cached.lsn_first.raw(),
        space_id: ctx.executor.caller_space.into(),
        session_id: req.session_id,
        kind: DEFAULT_KIND.into(),
        created_at_unix_nanos: created_at,
        edges_out_count: auto_edges_added,
        embedding_model_fp,
        pending_stages,
        has_active_schema: schema_scope::has_active_schema(ctx),
        trace: None,
    })
}

async fn handle_encode_in_txn(
    req: EncodeRequest,
    txn_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<EncodeResponse, OpError> {
    // Validate text and budget before transaction lookup or provider work.
    validate_encode_request(&req, &ctx.planner_ctx)?;
    let salience = DEFAULT_SALIENCE;

    // 2. Validate the txn is Active.
    ctx.validate_transaction_active(txn_id)?;

    let embedder = crate::handlers::embed_credential::embedder_for_reactor_safe(
        ctx,
        &crate::handlers::embed_credential::caller_namespace_name(ctx),
        ctx.executor.caller_space.into(),
    )
    .await?;
    let embedding_model_fp = embedder.fingerprint();

    // Standalone and buffered retries bind the same effective operation.
    let request_hash = encode_request_hash(
        &req,
        embedding_model_fp,
        ctx.executor.caller_space,
        ctx.memory_subject()?,
        ctx.caller_trust_tier,
    );

    // 4. Intra-txn replay check.
    let replay = ctx.with_transaction_buffer(txn_id, |buf| {
        if let Some(prior_hash) = buf.request_hashes.get(&req.request_id) {
            if prior_hash != &request_hash {
                return Err(OpError::Conflict(format!(
                    "encode in-txn request_id replay with different params: txn={}",
                    hex_short(&txn_id)
                )));
            }
            // Same request → return cached preview. ENCODE carries no
            // client edges, so the replayed auto-edge count is always 0.
            if let Some(BufferedReplay::Encode { memory_id, .. }) =
                buf.request_id_cache.get(&req.request_id)
            {
                return Ok(Some((*memory_id, 0u32)));
            }
        }
        Ok(None)
    })?;
    if let Some((memory_id, auto_edges_added)) = replay {
        return Ok(EncodeResponse {
            memory_id: memory_id.into(),
            // Intra-txn request_id replay is idempotency, not
            // dedup. Per, idempotency replay is
            // transparent to the caller — surface whatever the
            // original response would have carried. The original
            // was a buffered encode (no dedup hit possible during
            // a txn in v1; in-txn dedup would require cross-encode
            // coordination), so `false` is correct.
            was_deduplicated: false,
            salience,
            auto_edges_added,
            // Buffered ops aren't WAL'd until TXN_COMMIT; LSN is
            // unknown at this point — the COMMIT-time ack carries
            // it. Clients chaining subscribe-from-encode inside a
            // txn must subscribe after COMMIT instead.
            lsn: 0,
            space_id: ctx.executor.caller_space.into(),
            session_id: req.session_id,
            kind: DEFAULT_KIND.into(),
            created_at_unix_nanos: 0,
            edges_out_count: auto_edges_added,
            embedding_model_fp,
            // Buffered inside a txn — no background work has been
            // queued yet (workers fire post-commit). The COMMIT
            // ack carries the aggregated stages for the whole txn.
            pending_stages: Vec::new(),
            has_active_schema: schema_scope::has_active_schema(ctx),
            trace: None,
        });
    }

    // 4a. Reject the 1001st op now — after the replay-cache miss
    //     (an idempotent re-submit against a full buffer must still
    //     replay) but before we burn embed + writer-reserve work on a
    //     doomed buffer.
    ctx.with_transaction_buffer(txn_id, |buf| buf.check_capacity_for_push())?;

    // 5. Embed, sharing a forward pass with the shard's other waiting writes.
    let vector = crate::embedding::embed_batched_reactor_safe(&embedder, &req.text)
        .await
        .map_err(|e| OpError::ExecError(brain_planner::ExecError::EmbedFailed(e)))?;

    // 6. Reserve a MemoryId from the writer.
    let memory_id = ctx
        .executor
        .writer
        .reserve_memory_id(ctx.executor.caller_namespace)
        .await
        .map_err(|e| OpError::ExecError(brain_planner::ExecError::WriterFailed(e)))?;
    let created_at = now_unix_nanos();

    // 7. ENCODE carries no client edges — the auto/temporal-edge
    //    workers derive edges post-commit. The buffer therefore stores
    //    zero edges; the COMMIT path runs unchanged with an empty list.
    let auto_edges_added: u32 = 0;

    // 8. Build the BufferedEncode and push. Slot version comes from
    //    the reserved id (`reserve_memory_id` consults the
    //    slot-version table) so reclaimed-then-reused slots get the
    //    bumped version, not a hardcoded 1.
    // §3c / §12a: resolved from the credential at buffer time, so the
    // transaction commits under the identity and tier that opened it rather
    // than whatever is connected when COMMIT arrives.
    let subject = ctx.memory_subject()?;
    let tier = ctx.caller_trust_tier;
    let metadata = MemoryMetadata::new_active(
        memory_id,
        ctx.executor.caller_namespace,
        brain_core::SpaceId(uuid::Uuid::nil()),
        SessionId::from(req.session_id),
        memory_id.slot(),
        memory_id.version(),
        subject,
        tier,
        DEFAULT_KIND,
        embedding_model_fp,
        salience,
        req.text.len() as u32,
        created_at,
    )
    .with_occurred_at(req.occurred_at_unix_nanos);

    let buffered = BufferedEncode {
        memory_id,
        metadata,
        text: req.text.clone(),
        vector,
        edges: Vec::new(),
        kind: DEFAULT_KIND,
        session_id: SessionId::from(req.session_id),
        salience_initial: salience,
        fingerprint: embedding_model_fp,
        request_id: req.request_id,
        request_hash,
        created_at_unix_nanos: created_at,
        occurred_at_unix_nanos: req.occurred_at_unix_nanos,
        space_id: ctx.executor.caller_space,
        subject,
        tier,
    };

    ctx.with_transaction_buffer(txn_id, |buf| {
        buf.push_encode(buffered)?;
        buf.request_hashes.insert(req.request_id, request_hash);
        buf.request_id_cache.insert(
            req.request_id,
            BufferedReplay::Encode {
                memory_id,
                edge_outcomes: Vec::new(),
            },
        );
        Ok(())
    })?;

    Ok(EncodeResponse {
        memory_id: memory_id.into(),
        was_deduplicated: false,
        salience,
        auto_edges_added,
        // Buffered op — durable LSN lands at TXN_COMMIT.
        lsn: 0,
        space_id: ctx.executor.caller_space.into(),
        session_id: req.session_id,
        kind: DEFAULT_KIND.into(),
        created_at_unix_nanos: created_at,
        edges_out_count: auto_edges_added,
        embedding_model_fp,
        // Workers fire post-commit; the COMMIT ack carries the
        // aggregated stages for the whole txn.
        pending_stages: Vec::new(),
        has_active_schema: schema_scope::has_active_schema(ctx),
        trace: None,
    })
}

fn hex_short(bytes: &[u8; 16]) -> String {
    let mut s = String::with_capacity(8);
    for b in &bytes[..4] {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_protocol::envelope::response::{
        EncodeTraceDedup, EncodeTraceEntity, EncodeTraceStatement,
    };

    fn digest_request() -> EncodeRequest {
        EncodeRequest {
            text: "first observation".into(),
            session_id: 7,
            request_id: [1; 16],
            txn_id: None,
            occurred_at_unix_nanos: None,
            act_as: None,
            wait: brain_protocol::ops::memory::WaitMode::Ack,
            allow_duplicates: false,
        }
    }

    fn native_encode_caller(space: SpaceId, permissions: u32) -> RequestCaller {
        RequestCaller::from_scope(space, [1; 16], [2; 16], "tenant".into(), permissions)
    }

    fn native_encode_identity(space: SpaceId) -> SpaceIdentity {
        SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([5; 16]),
            space,
            uuid::Uuid::from_bytes([6; 16]),
        )
        .unwrap()
    }

    #[test]
    fn space_ack_promises_every_derivation_stage() {
        use brain_storage::wal::payload::{EncodePayload, SpaceEncodePayload};

        let space = SpaceId::from([7; 16]);
        let identity = native_encode_identity(space);
        let namespace = NamespaceId::from(17);
        let memory_id = MemoryId::pack(namespace.raw(), 3, 1);
        let body = EncodePayload {
            memory_id,
            request_id: RequestId::from([9; 16]),
            space_id: space,
            namespace_id: namespace,
            session_id: SessionId::from(41),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [3; 16],
            sealed_text: vec![1; 48],
            text_len: 5,
            sealed_vector: vec![],
            vector_dims: 0,
            edges: vec![],
            request_hash: [4; 32],
            response_payload: vec![],
            deduplicate: false,
            content_hash: None,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 1_000,
            subject: None,
            tier: 1,
        };
        let record = SpaceEncodePayload::new(identity, RequestId::from([8; 16]), body).unwrap();
        let receipt = SpaceEncodeReceipt::from_payload(
            namespace,
            brain_storage::wal::Lsn(12),
            &SpaceEncodePayload::decode(&record.encode_to_bytes()).unwrap(),
        )
        .unwrap();
        let ack = encode_ack(&receipt);
        assert_eq!(
            ack.pending_stages,
            [
                StageKind::AutoEdge,
                StageKind::TemporalEdge,
                StageKind::Extractor
            ]
        );
        assert_eq!(ack.memory_id, memory_id.raw());
        assert_eq!(ack.lsn, 12);
        assert!(!ack.was_deduplicated);
    }

    #[test]
    fn native_encode_prepared_request_authorizes_before_text_validation() {
        use brain_metadata::api_keys::bits::{ENCODE, RECALL};

        let mut request = digest_request();
        request.text.clear();
        let context = brain_planner::PlannerContext::default();
        let space = SpaceId::from([7; 16]);
        let mut unbound_namespace = native_encode_caller(space, ENCODE);
        unbound_namespace.namespace.clear();
        for caller in [
            native_encode_caller(space, RECALL),
            native_encode_caller(SpaceId::NIL, ENCODE),
            unbound_namespace,
        ] {
            assert!(matches!(
                ValidatedNativeEncode::new(request.clone(), &caller, &context),
                Err(OpError::Unauthorized(_))
            ));
        }
        let caller = native_encode_caller(space, ENCODE);
        assert!(matches!(
            ValidatedNativeEncode::new(request, &caller, &context),
            Err(error) if !matches!(error, OpError::Unauthorized(_))
        ));
    }

    #[test]
    fn native_encode_prepared_request_refuses_foreign_scope_and_invalid_allocated_ids() {
        let space = SpaceId::from([7; 16]);
        let identity = native_encode_identity(space);
        let namespace = NamespaceId::from(8);
        let caller = native_encode_caller(space, brain_metadata::api_keys::bits::ENCODE);
        let context = brain_planner::PlannerContext::default();
        let selected = Arc::new(PreparationEmbedder([4; 16], Arc::default()));
        let validated = || ValidatedNativeEncode::new(digest_request(), &caller, &context).unwrap();

        assert!(matches!(
            validated().prepare(NamespaceId::SYSTEM, identity, selected.clone()),
            Err(OpError::Unauthorized(_))
        ));
        assert!(matches!(
            validated().prepare(
                namespace,
                native_encode_identity(SpaceId::from([9; 16])),
                selected.clone()
            ),
            Err(OpError::Unauthorized(_))
        ));
        let canonical = MemoryId::pack(namespace.raw(), 1, 1);
        for invalid in [
            MemoryId::pack(namespace.raw() + 1, 1, 1),
            MemoryId::pack(namespace.raw(), 1, 0),
            MemoryId::from_raw(canonical.raw() | 1),
        ] {
            let prepared = validated()
                .prepare(namespace, identity, selected.clone())
                .unwrap();
            assert!(matches!(
                prepared.into_write(invalid, [0.0; VECTOR_DIM], 100),
                Err(OpError::Internal(_))
            ));
        }
    }

    #[test]
    fn native_encode_prepared_request_retains_model_digest_and_owned_text() {
        use std::sync::atomic::Ordering;

        crate::test_support::run_in_glommio(|| async {
            let space = SpaceId::from([7; 16]);
            let identity = native_encode_identity(space);
            let namespace = NamespaceId::from(8);
            let caller = native_encode_caller(space, brain_metadata::api_keys::bits::ENCODE);
            let mut request = digest_request();
            request.text = "écriture originale".into();
            request.occurred_at_unix_nanos = Some(72);
            request.wait = WaitMode::Derived;
            request.txn_id = Some([9; 16]);
            let text_address = request.text.as_ptr() as usize;
            let text_digest = *blake3::hash(request.text.as_bytes()).as_bytes();
            let request_id = RequestId::from(request.request_id);
            let session = SessionId::from(request.session_id);
            let selected_fp = [4; 16];
            let subject =
                MemorySubject::for_scope(namespace, space, caller.mention_subject()).unwrap();
            let digest =
                encode_request_hash(&request, selected_fp, space, subject, caller.trust_tier());
            let calls = Arc::default();
            let selected = Arc::new(PreparationEmbedder(selected_fp, Arc::clone(&calls)));
            let original_dispatcher = Arc::downgrade(&selected);
            let context = brain_planner::PlannerContext::default();
            let validated = ValidatedNativeEncode::new(request, &caller, &context).unwrap();
            assert_eq!(validated.namespace_name(), "tenant");
            assert_eq!(validated.space_id(), space);
            let prepared = validated.prepare(namespace, identity, selected).unwrap();
            assert!(original_dispatcher.upgrade().is_some());
            assert_eq!(prepared.identity(), identity);
            assert_eq!(prepared.namespace(), namespace);
            assert_eq!(prepared.request_id(), request_id);
            assert_eq!(prepared.request_digest(), &digest);
            assert_eq!(prepared.embedding_model_fp(), selected_fp);
            assert_eq!(prepared.txn_id(), Some([9; 16]));
            assert_eq!(prepared.wait(), WaitMode::Derived);
            assert!(prepared.deduplicate());
            assert_eq!(prepared.subject(), subject);
            let hit = prepared.content_hit_request().unwrap().unwrap();
            let vector = prepared.embed().await.unwrap();
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            let memory = MemoryId::pack(namespace.raw(), 19, 7);
            let write = prepared.into_write(memory, vector, 100).unwrap();
            assert_eq!(write.namespace, namespace);
            assert_eq!(write.space_id, space);
            assert_eq!(write.write_id, WriteId::from_request(request_id, space));
            assert_eq!(write.request_hash, Some(digest));
            let expected_hit = ContentHitRequest::new(
                identity,
                namespace,
                request_id,
                write.request_hash.unwrap(),
                text_digest,
                session,
                subject,
            )
            .unwrap();
            assert_eq!(format!("{hit:?}"), format!("{expected_hit:?}"));
            let [Phase::UpsertMemory {
                id,
                text,
                vector: phase_vector,
                kind,
                session_id,
                subject: phase_subject,
                tier,
                created_at_unix_nanos,
                occurred_at_unix_nanos,
                arena_slot,
                embedding_model_fp,
                content_hash,
                deduplicate,
                ..
            }] = write.phases.as_slice()
            else {
                panic!("expected one memory upsert");
            };
            assert_eq!(*id, memory);
            assert_eq!(text, "écriture originale");
            assert_eq!(text.as_ptr() as usize, text_address);
            assert_eq!(phase_vector.as_ref(), &vector);
            assert_eq!(*kind, DEFAULT_KIND);
            assert_eq!(*session_id, session);
            assert_eq!(*phase_subject, subject);
            assert_eq!(*tier, TrustTier::Asserted);
            assert_eq!(*created_at_unix_nanos, 100);
            assert_eq!(*occurred_at_unix_nanos, Some(72));
            assert_eq!(*arena_slot, memory.slot());
            assert_eq!(*embedding_model_fp, selected_fp);
            assert_eq!(*content_hash, Some(text_digest));
            assert!(*deduplicate);
        });
    }

    #[test]
    fn native_txn_encode_buffer_value() {
        let namespace = NamespaceId::from(8);
        let space = SpaceId::from([7; 16]);
        let identity = native_encode_identity(space);
        let caller = native_encode_caller(space, brain_metadata::api_keys::bits::ENCODE);
        let mut request = digest_request();
        request.text = "buffered exact-space text".into();
        request.occurred_at_unix_nanos = Some(72);
        request.txn_id = Some([9; 16]);
        let selected_fp = [4; 16];
        let subject = MemorySubject::for_scope(namespace, space, caller.mention_subject()).unwrap();
        let request_hash =
            encode_request_hash(&request, selected_fp, space, subject, caller.trust_tier());
        let prepared = ValidatedNativeEncode::new(
            request.clone(),
            &caller,
            &brain_planner::PlannerContext::default(),
        )
        .unwrap()
        .prepare(
            namespace,
            identity,
            Arc::new(PreparationEmbedder(selected_fp, Arc::default())),
        )
        .unwrap();
        let memory_id = MemoryId::pack(namespace.raw(), 19, 7);
        let vector = [0.25; VECTOR_DIM];
        let buffered = prepared
            .into_buffered_encode(memory_id, vector, 100)
            .unwrap();

        assert_eq!(buffered.memory_id, memory_id);
        assert_eq!(buffered.text, request.text);
        assert_eq!(buffered.vector, vector);
        assert_eq!(buffered.session_id, SessionId::from(request.session_id));
        assert_eq!(buffered.request_id, request.request_id);
        assert_eq!(buffered.request_hash, request_hash);
        assert_eq!(buffered.created_at_unix_nanos, 100);
        assert_eq!(buffered.occurred_at_unix_nanos, Some(72));
        assert_eq!(buffered.space_id, space);
        assert_eq!(buffered.subject, subject);
        assert_eq!(buffered.tier, caller.trust_tier());
        assert_eq!(buffered.fingerprint, selected_fp);
        assert_eq!(buffered.metadata.memory_id_bytes, memory_id.to_be_bytes());
        assert_eq!(buffered.metadata.namespace_id, namespace.raw());
        let space_bytes: [u8; 16] = space.into();
        assert_eq!(buffered.metadata.space_id_bytes, space_bytes);
        assert_eq!(buffered.metadata.session_id, request.session_id);
        assert_eq!(buffered.metadata.slot_id, memory_id.slot());
        assert_eq!(buffered.metadata.slot_version, memory_id.version());
        assert_eq!(
            buffered.metadata.subject_bytes,
            subject.map(MemorySubject::to_bytes)
        );
        assert_eq!(buffered.metadata.occurred_at_unix_nanos, Some(72));
        assert_eq!(buffered.metadata.text_size, request.text.len() as u32);

        let invalid = MemoryId::pack(namespace.raw() + 1, 19, 7);
        let prepared =
            ValidatedNativeEncode::new(request, &caller, &brain_planner::PlannerContext::default())
                .unwrap()
                .prepare(
                    namespace,
                    identity,
                    Arc::new(PreparationEmbedder(selected_fp, Arc::default())),
                )
                .unwrap();
        assert!(matches!(
            prepared.into_buffered_encode(invalid, vector, 100),
            Err(OpError::Internal(_))
        ));
    }

    #[test]
    fn native_encode_prepared_request_uses_effective_subject_and_opt_out() {
        let namespace = NamespaceId::from(8);
        let ordinary = SpaceId::from([7; 16]);
        let knowledge = SpaceId::from(brain_metadata::knowledge_space(namespace.raw()));
        let actor = SubjectId::from_bytes([4; 16]);
        let context = brain_planner::PlannerContext::default();
        let selected = Arc::new(PreparationEmbedder([4; 16], Arc::default()));

        for (space, effective_subject) in [(ordinary, Some(actor)), (knowledge, None)] {
            let caller = native_encode_caller(space, brain_metadata::api_keys::bits::ENCODE)
                .delegated(Some(actor));
            let mut request = digest_request();
            request.allow_duplicates = true;
            let prepared = ValidatedNativeEncode::new(request, &caller, &context)
                .unwrap()
                .prepare(namespace, native_encode_identity(space), selected.clone())
                .unwrap();
            assert_eq!(
                prepared.subject().map(MemorySubject::subject),
                effective_subject
            );
            assert!(!prepared.deduplicate());
            assert!(prepared.content_hit_request().unwrap().is_none());
            let write = prepared
                .into_write(
                    MemoryId::pack(namespace.raw(), 1, 1),
                    [0.0; VECTOR_DIM],
                    100,
                )
                .unwrap();
            assert!(matches!(
                write.phases.as_slice(),
                [Phase::UpsertMemory {
                    subject,
                    tier: TrustTier::Observed,
                    content_hash: None,
                    deduplicate: false,
                    ..
                }] if subject.map(MemorySubject::subject) == effective_subject
            ));
        }
    }

    fn request_digest(request: &EncodeRequest) -> [u8; 32] {
        encode_request_hash(
            request,
            [3; 16],
            brain_core::SpaceId::NIL,
            None,
            brain_core::TrustTier::Observed,
        )
    }

    #[test]
    fn native_encode_request_digest_tracks_each_stored_request_field() {
        let request = digest_request();
        let original = request_digest(&request);
        assert_eq!(original, request_digest(&request));
        let mut changed = request.clone();
        changed.text.push('!');
        assert_ne!(original, request_digest(&changed));
        changed = request.clone();
        changed.session_id += 1;
        assert_ne!(original, request_digest(&changed));
        changed = request.clone();
        changed.allow_duplicates = true;
        assert_ne!(original, request_digest(&changed));
        let mut times = std::collections::HashSet::from([original]);
        for time in [0, 1, u64::MAX] {
            changed = request.clone();
            changed.occurred_at_unix_nanos = Some(time);
            assert!(times.insert(request_digest(&changed)));
        }
        let mut texts = std::collections::HashSet::new();
        for text in ["", "\0", "a", "a\0", "é", "é\0"] {
            changed.text = text.into();
            assert!(texts.insert(request_digest(&changed)));
        }
    }

    #[test]
    fn native_encode_request_digest_binds_effective_scope_subject_tier_and_model() {
        let request = digest_request();
        let original = request_digest(&request);
        let space = brain_core::SpaceId::NIL;
        let tier = brain_core::TrustTier::Observed;
        assert_ne!(
            original,
            encode_request_hash(&request, [4; 16], space, None, tier)
        );
        assert_ne!(
            original,
            encode_request_hash(&request, [3; 16], brain_core::SpaceId::new(), None, tier)
        );
        let mut subjects = std::collections::HashSet::from([original]);
        for value in [1, 2] {
            let subject = brain_metadata::tables::memory::MemorySubject::new(
                brain_core::SubjectId::from_bytes([value; 16]),
            )
            .unwrap();
            assert!(subjects.insert(encode_request_hash(
                &request,
                [3; 16],
                space,
                Some(subject),
                tier
            )));
        }
        let mut tiers = std::collections::HashSet::new();
        for tier in [
            brain_core::TrustTier::Reported,
            brain_core::TrustTier::Observed,
            brain_core::TrustTier::Asserted,
            brain_core::TrustTier::Curated,
        ] {
            assert!(tiers.insert(encode_request_hash(&request, [3; 16], space, None, tier)));
        }
    }

    #[test]
    fn native_encode_request_digest_ignores_retry_and_observer_selection() {
        let request = digest_request();
        let original = request_digest(&request);
        let mut changed = request.clone();
        changed.request_id = [9; 16];
        assert_eq!(original, request_digest(&changed));
        changed.txn_id = Some([8; 16]);
        assert_eq!(original, request_digest(&changed));
        changed.wait = brain_protocol::ops::memory::WaitMode::Derived;
        assert_eq!(original, request_digest(&changed));
    }

    struct PreparationEmbedder([u8; 16], std::sync::Arc<std::sync::atomic::AtomicUsize>);

    impl brain_embed::Dispatcher for PreparationEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Box::pin(async { Ok([0.0; brain_embed::VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            self.1
                .fetch_add(texts.len(), std::sync::atomic::Ordering::Relaxed);
            Box::pin(async move { Ok(vec![[0.0; brain_embed::VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            self.0
        }
    }

    struct PreparationResolver {
        resolution: PreparationResolution,
        reactor: std::thread::ThreadId,
        calls: std::sync::Mutex<Vec<(String, [u8; 16])>>,
    }

    enum PreparationResolution {
        Selected(std::sync::Arc<dyn brain_embed::Dispatcher>),
        Missing,
        Fault,
    }

    impl std::fmt::Debug for PreparationResolver {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter
                .debug_struct("PreparationResolver")
                .finish_non_exhaustive()
        }
    }

    impl crate::embed_credential::TenantEmbedderResolver for PreparationResolver {
        fn embedder_for(
            &self,
            namespace: &str,
            space: [u8; 16],
        ) -> Result<
            Option<std::sync::Arc<dyn brain_embed::Dispatcher>>,
            crate::embed_credential::TenantEmbedderResolutionError,
        > {
            assert_ne!(std::thread::current().id(), self.reactor);
            self.calls
                .lock()
                .unwrap()
                .push((namespace.to_owned(), space));
            match &self.resolution {
                PreparationResolution::Selected(dispatcher) => Ok(Some(dispatcher.clone())),
                PreparationResolution::Missing => Ok(None),
                PreparationResolution::Fault => {
                    Err(crate::embed_credential::TenantEmbedderResolutionError::CredentialChanged)
                }
            }
        }
    }

    #[test]
    fn native_encode_prepare_validation_reuses_text_and_budget_rules() {
        let mut request = digest_request();
        let context = brain_planner::PlannerContext::default();
        assert!(validate_encode_request(&request, &context).is_ok());
        for text in ["", " ", "\u{3000}"] {
            request.text = text.into();
            assert!(validate_encode_request(&request, &context).is_err());
        }
        request.text = "x".repeat(brain_planner::MAX_TEXT_BYTES + 1);
        assert!(validate_encode_request(&request, &context).is_err());
        request = digest_request();
        let context = brain_planner::PlannerContext {
            config: brain_planner::PlannerConfig {
                cost_budget_ms: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(validate_encode_request(&request, &context).is_err());
    }

    #[test]
    fn native_encode_prepare_retains_selected_provider_for_standalone_and_buffered_writes() {
        crate::test_support::run_in_glommio(|| async {
            use brain_protocol::envelope::request::RequestBody;
            use brain_protocol::envelope::response::ResponseBody;
            use std::sync::Arc;
            let directory = tempfile::tempdir().unwrap();
            let base_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let selected_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let fixture = crate::test_support::keyed_ops_context_for_tests(
                Arc::new(PreparationEmbedder([3; 16], base_calls.clone())),
                directory.path(),
            );
            let resolver = Arc::new(PreparationResolver {
                resolution: PreparationResolution::Selected(Arc::new(PreparationEmbedder(
                    [4; 16],
                    selected_calls.clone(),
                ))),
                reactor: std::thread::current().id(),
                calls: std::sync::Mutex::new(Vec::new()),
            });
            let context = fixture
                .ctx
                .with_tenant_embedder_resolver(Some(resolver.clone()));
            let space = brain_core::SpaceId::new();
            let caller = crate::RequestCaller::from_scope(
                space,
                [1; 16],
                [2; 16],
                "prepare-tenant".into(),
                brain_metadata::api_keys::bits::FULL,
            );
            let mut request = digest_request();
            let mut invalid = request.clone();
            invalid.text.clear();
            assert!(crate::dispatch::dispatch(
                RequestBody::Encode(invalid),
                caller.clone(),
                &context
            )
            .await
            .is_err());
            let mut invalid = request.clone();
            invalid.txn_id = Some([99; 16]);
            assert!(matches!(
                crate::dispatch::dispatch(RequestBody::Encode(invalid), caller.clone(), &context)
                    .await,
                Err(OpError::TxnNotFound)
            ));
            assert!(resolver.calls.lock().unwrap().is_empty());
            let response = crate::dispatch::dispatch(
                RequestBody::Encode(request.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let ResponseBody::Encode(response) = crate::test_support::single_body(response) else {
                panic!("encode response");
            };
            assert_eq!(response.embedding_model_fp, [4; 16]);
            let original_memory = response.memory_id;
            let response = crate::dispatch::dispatch(
                RequestBody::Encode(request.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let ResponseBody::Encode(repeated) = crate::test_support::single_body(response) else {
                panic!("encode retry response");
            };
            assert_eq!(repeated.memory_id, original_memory);
            assert_eq!(repeated.embedding_model_fp, [4; 16]);
            let txn = [7; 16];
            crate::dispatch::dispatch(
                RequestBody::TxnBegin(brain_protocol::TxnBeginRequest {
                    txn_id: txn,
                    timeout_seconds: 30,
                    act_as: None,
                }),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            request.request_id = [8; 16];
            request.txn_id = Some(txn);
            let response = crate::dispatch::dispatch(
                RequestBody::Encode(request.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let ResponseBody::Encode(response) = crate::test_support::single_body(response) else {
                panic!("buffered response");
            };
            assert_eq!(response.embedding_model_fp, [4; 16]);
            crate::dispatch::dispatch(
                RequestBody::Encode(request.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            context
                .txn_store
                .with_buffer(txn, caller.connection_id, |buffer| {
                    assert_eq!(buffer.ordered_operations().unwrap().len(), 1);
                    let encoded = &buffer.encodes[0];
                    assert_eq!(encoded.fingerprint, [4; 16]);
                    assert_eq!(encoded.metadata.embedding_model_fp, [4; 16]);
                    assert_eq!(
                        encoded.request_hash,
                        encode_request_hash(
                            &request,
                            [4; 16],
                            space,
                            Some(
                                brain_metadata::tables::memory::MemorySubject::new(
                                    brain_core::SubjectId::from_bytes([2; 16])
                                )
                                .unwrap()
                            ),
                            brain_core::TrustTier::Asserted
                        )
                    );
                    Ok(())
                })
                .unwrap();
            assert_eq!(base_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
            assert_eq!(selected_calls.load(std::sync::atomic::Ordering::Relaxed), 2);
            let calls = resolver.calls.lock().unwrap();
            assert_eq!(calls.len(), 4);
            assert!(calls
                .iter()
                .all(|(namespace, selected_space)| namespace == "prepare-tenant"
                    && *selected_space == *space.0.as_bytes()));
        });
    }

    #[test]
    fn native_encode_prepare_applies_absence_policy_and_refuses_resolution_faults() {
        crate::test_support::run_in_glommio(|| async {
            use crate::embed_credential::NoEmbedCredentialPolicy::{
                FallbackToOperator, RefuseWrite,
            };
            use brain_protocol::envelope::request::RequestBody;
            use brain_protocol::envelope::response::ResponseBody;
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Arc;

            let directory = tempfile::tempdir().unwrap();
            let shard = Arc::new(
                brain_metadata::MetadataDb::open(directory.path().join("metadata.redb")).unwrap(),
            );
            let stores = crate::test_support::keyed_stores_for_tests(shard, directory.path());
            let (index, index_writer) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default_v1()).unwrap();
            let sink = Arc::new(crate::writer::RecordingWalSink::new());
            let writer = Arc::new(
                crate::RealWriterHandle::new(stores.clone(), index_writer)
                    .with_wal_sink(sink.clone()),
            );
            let base_calls = Arc::new(AtomicUsize::new(0));
            let executor = crate::test_support::executor_sharing_stores(
                Arc::new(PreparationEmbedder([3; 16], base_calls.clone())),
                index,
                stores,
                writer,
            );
            let context = crate::test_support::ops_context_for_tests(executor, directory.path());
            let space = brain_core::SpaceId::new();
            let caller = crate::RequestCaller::from_scope(
                space,
                [1; 16],
                [2; 16],
                "embed-policy-tenant".into(),
                brain_metadata::api_keys::bits::FULL,
            );
            let txn_id = [7; 16];
            crate::dispatch::dispatch(
                RequestBody::TxnBegin(brain_protocol::TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 30,
                    act_as: None,
                }),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let resolver = |resolution| {
                Arc::new(PreparationResolver {
                    resolution,
                    reactor: std::thread::current().id(),
                    calls: std::sync::Mutex::new(Vec::new()),
                })
            };
            for (resolution, policy) in [
                (PreparationResolution::Fault, FallbackToOperator),
                (PreparationResolution::Fault, RefuseWrite),
                (PreparationResolution::Missing, RefuseWrite),
            ] {
                let missing = matches!(&resolution, PreparationResolution::Missing);
                let resolver = resolver(resolution);
                let context = context
                    .clone()
                    .with_tenant_embedder_resolver(Some(resolver.clone()))
                    .with_no_embed_credential_policy(policy);
                for txn_id in [None, Some(txn_id)] {
                    let mut request = digest_request();
                    request.txn_id = txn_id;
                    let error = crate::dispatch::dispatch(
                        RequestBody::Encode(request),
                        caller.clone(),
                        &context,
                    )
                    .await
                    .unwrap_err();
                    if missing {
                        assert!(
                            matches!(error, OpError::LlmCredentialMissing { namespace, .. } if namespace == "embed-policy-tenant")
                        );
                    } else {
                        assert!(matches!(error, OpError::NamespaceStorageUnavailable { .. }));
                    }
                }
                assert_eq!(
                    *resolver.calls.lock().unwrap(),
                    vec![("embed-policy-tenant".to_owned(), space.into()); 2],
                );
            }
            context
                .txn_store
                .with_buffer(txn_id, caller.connection_id, |buffer| {
                    assert!(buffer.encodes.is_empty());
                    Ok(())
                })
                .unwrap();
            assert_eq!(base_calls.load(Ordering::Relaxed), 0);
            assert_eq!(sink.len(), 0);

            let context = context
                .with_tenant_embedder_resolver(Some(resolver(PreparationResolution::Missing)))
                .with_no_embed_credential_policy(FallbackToOperator);
            let response =
                crate::dispatch::dispatch(RequestBody::Encode(digest_request()), caller, &context)
                    .await
                    .unwrap();
            let ResponseBody::Encode(response) = crate::test_support::single_body(response) else {
                panic!("encode response");
            };
            assert_eq!(response.embedding_model_fp, [3; 16]);
            assert_eq!(base_calls.load(Ordering::Relaxed), 1);
            assert_eq!(sink.len(), 1);
        });
    }

    #[test]
    fn native_encode_prepare_refuses_selected_model_before_wal_or_memory_commit() {
        crate::test_support::run_in_glommio(|| async {
            use brain_protocol::envelope::request::RequestBody;
            use redb::ReadableTableMetadata;
            use std::sync::Arc;
            let directory = tempfile::tempdir().unwrap();
            let shard = Arc::new(
                brain_metadata::MetadataDb::open(directory.path().join("metadata.redb")).unwrap(),
            );
            let stores = crate::test_support::keyed_stores_for_tests(shard, directory.path());
            let (index, index_writer) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default_v1()).unwrap();
            let sink = Arc::new(crate::writer::RecordingWalSink::new());
            let mut writer = crate::RealWriterHandle::new(stores.clone(), index_writer)
                .with_wal_sink(sink.clone());
            writer.seed_embedding_model([3; 16]);
            let base_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let selected_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let executor = crate::test_support::executor_sharing_stores(
                Arc::new(PreparationEmbedder([3; 16], base_calls.clone())),
                index,
                stores.clone(),
                Arc::new(writer),
            );
            let resolver = Arc::new(PreparationResolver {
                resolution: PreparationResolution::Selected(Arc::new(PreparationEmbedder(
                    [4; 16],
                    selected_calls.clone(),
                ))),
                reactor: std::thread::current().id(),
                calls: std::sync::Mutex::new(Vec::new()),
            });
            let context = crate::test_support::ops_context_for_tests(executor, directory.path())
                .with_tenant_embedder_resolver(Some(resolver));
            let caller = crate::RequestCaller::from_scope(
                brain_core::SpaceId::new(),
                [1; 16],
                [2; 16],
                "model-gate-tenant".into(),
                brain_metadata::api_keys::bits::FULL,
            );
            let error =
                crate::dispatch::dispatch(RequestBody::Encode(digest_request()), caller, &context)
                    .await
                    .unwrap_err();
            assert!(
                matches!(error, OpError::ExecError(brain_planner::ExecError::WriterFailed(brain_planner::WriterError::InvalidRequest(ref detail))) if detail.contains("embedding model mismatch"))
            );
            assert_eq!(base_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
            assert_eq!(selected_calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(sink.len(), 0);
            let tenant = crate::test_support::tenant_store_named(&context, "model-gate-tenant");
            let transaction = tenant.read_txn().unwrap();
            match transaction.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) {
                Ok(table) => assert_eq!(table.len().unwrap(), 0),
                Err(redb::TableError::TableDoesNotExist(_)) => {}
                Err(error) => panic!("memory table: {error}"),
            };
        });
    }

    #[test]
    fn native_encode_prepare_dedup_reports_original_model_after_provider_change() {
        crate::test_support::run_in_glommio(|| async {
            use brain_protocol::envelope::request::RequestBody;
            use brain_protocol::envelope::response::ResponseBody;
            use std::sync::Arc;
            let directory = tempfile::tempdir().unwrap();
            let shard = Arc::new(
                brain_metadata::MetadataDb::open(directory.path().join("metadata.redb")).unwrap(),
            );
            let stores = crate::test_support::keyed_stores_for_tests(shard, directory.path());
            let (index, index_writer) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default_v1()).unwrap();
            let sink = Arc::new(crate::writer::RecordingWalSink::new());
            let writer = crate::RealWriterHandle::new(stores.clone(), index_writer)
                .with_wal_sink(sink.clone());
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let executor = crate::test_support::executor_sharing_stores(
                Arc::new(PreparationEmbedder([3; 16], calls.clone())),
                index,
                stores,
                Arc::new(writer),
            );
            let resolver = |fingerprint| {
                Arc::new(PreparationResolver {
                    resolution: PreparationResolution::Selected(Arc::new(PreparationEmbedder(
                        fingerprint,
                        calls.clone(),
                    ))),
                    reactor: std::thread::current().id(),
                    calls: std::sync::Mutex::new(Vec::new()),
                })
            };
            let context = crate::test_support::ops_context_for_tests(executor, directory.path())
                .with_tenant_embedder_resolver(Some(resolver([4; 16])));
            let caller = crate::RequestCaller::from_scope(
                brain_core::SpaceId::new(),
                [1; 16],
                [2; 16],
                "dedup-model-tenant".into(),
                brain_metadata::api_keys::bits::FULL,
            );
            let original = digest_request();
            let outcome = crate::dispatch::dispatch(
                RequestBody::Encode(original.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let ResponseBody::Encode(first) = crate::test_support::single_body(outcome) else {
                panic!("encode response");
            };
            let writes = sink.len();
            assert!(writes > 0);
            let context = context.with_tenant_embedder_resolver(Some(resolver([5; 16])));
            assert!(matches!(
                crate::dispatch::dispatch(
                    RequestBody::Encode(original.clone()),
                    caller.clone(),
                    &context
                )
                .await,
                Err(OpError::Conflict(_))
            ));
            let mut duplicate = original;
            duplicate.request_id = [6; 16];
            let outcome = crate::dispatch::dispatch(
                RequestBody::Encode(duplicate.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let ResponseBody::Encode(repeated) = crate::test_support::single_body(outcome) else {
                panic!("dedup response");
            };
            assert_eq!(repeated.memory_id, first.memory_id);
            assert!(repeated.was_deduplicated);
            assert_eq!(repeated.embedding_model_fp, [4; 16]);
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(sink.len(), writes);
            let tenant = crate::test_support::tenant_store_named(&context, "dedup-model-tenant");
            let transaction = tenant.write_txn().unwrap();
            {
                let mut table = transaction
                    .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                    .unwrap();
                let row = table
                    .get(&first.memory_id.to_be_bytes())
                    .unwrap()
                    .unwrap()
                    .value();
                let other_id = MemoryId::pack(row.namespace_id, row.slot_id + 1, row.slot_version);
                let mismatched = MemoryMetadata::new_active(
                    other_id,
                    row.namespace(),
                    row.space_id(),
                    row.session(),
                    other_id.slot(),
                    other_id.version(),
                    row.subject()
                        .map(brain_metadata::tables::memory::MemorySubject::new)
                        .transpose()
                        .unwrap(),
                    row.tier().unwrap(),
                    row.kind().unwrap(),
                    row.embedding_model_fp,
                    row.salience_initial,
                    row.text_size,
                    row.created_at_unix_nanos,
                )
                .with_content_hash(row.content_hash.unwrap());
                table
                    .insert(&first.memory_id.to_be_bytes(), mismatched)
                    .unwrap();
            }
            transaction.commit().unwrap();
            duplicate.request_id = [7; 16];
            assert!(matches!(
                crate::dispatch::dispatch(
                    RequestBody::Encode(duplicate.clone()),
                    caller.clone(),
                    &context
                )
                .await,
                Err(OpError::ExecError(
                    brain_planner::ExecError::MetadataReadFailed(_)
                ))
            ));
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(sink.len(), writes);
            let transaction = tenant.write_txn().unwrap();
            transaction
                .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                .unwrap()
                .remove(&first.memory_id.to_be_bytes())
                .unwrap();
            transaction.commit().unwrap();
            duplicate.request_id = [8; 16];
            assert!(matches!(
                crate::dispatch::dispatch(RequestBody::Encode(duplicate), caller, &context).await,
                Err(OpError::ExecError(
                    brain_planner::ExecError::MetadataReadFailed(_)
                ))
            ));
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(sink.len(), writes);
        });
    }

    fn priya_id() -> [u8; 16] {
        [1u8; 16]
    }

    /// Fixture: "Priya manages the billing platform team" — a subject
    /// entity, a `manages` statement whose object is a literal value with
    /// no matching entity in this write (the case a parallel fix in
    /// `brain-workers` ensures the object text is genuinely captured for,
    /// rather than left empty).
    fn literal_object_artifacts() -> EncodeTraceArtifacts {
        EncodeTraceArtifacts {
            entities: vec![EncodeTraceEntity {
                id: priya_id(),
                name: Some("Priya".into()),
                type_qname: "brain:person".into(),
            }],
            statements: vec![EncodeTraceStatement {
                id: [2u8; 16],
                subject_name: Some("Priya".into()),
                predicate: "manages".into(),
                object_name: Some("the billing platform team".into()),
                confidence: 0.9,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
            indexes: Vec::new(),
            dedup: EncodeTraceDedup {
                was_deduplicated: false,
                matched_memory_id: None,
            },
        }
    }

    #[test]
    fn relation_with_unmentioned_endpoint_is_skipped_never_nil() {
        let mut artifacts = literal_object_artifacts();
        artifacts.relations = vec![
            brain_protocol::envelope::response::EncodeTraceRelation {
                source_name: Some("space:da6ce18abcb75e7bacc022e44956b287".into()),
                predicate: "brain:works_at".into(),
                target_name: Some("Priya".into()),
            },
            brain_protocol::envelope::response::EncodeTraceRelation {
                source_name: Some("Priya".into()),
                predicate: "brain:knows".into(),
                target_name: Some("Priya".into()),
            },
        ];
        let graph = encode_artifacts_to_graph(&artifacts);
        let relations: Vec<_> = graph
            .edges
            .iter()
            .filter(|e| e.kind == "relation")
            .collect();
        assert_eq!(
            relations.len(),
            1,
            "only the fully-resolved relation survives"
        );
        assert!(
            graph
                .edges
                .iter()
                .all(|e| e.source != [0u8; 16] && e.target != [0u8; 16]),
            "no edge may point at the nil id: {:?}",
            graph.edges
        );
    }

    #[test]
    fn literal_statement_object_renders_as_literal_node() {
        let artifacts = literal_object_artifacts();
        let graph = encode_artifacts_to_graph(&artifacts);

        let literal_node = graph
            .nodes
            .iter()
            .find(|n| n.kind == "literal")
            .expect("a literal node must be synthesized for the literal-object statement");
        assert_eq!(
            literal_node.name.as_deref(),
            Some("the billing platform team")
        );
        assert_eq!(literal_node.type_qname, "");
        assert_ne!(
            literal_node.id, [0u8; 16],
            "must not be the zero placeholder"
        );

        let edge = &graph.edges[0];
        assert_eq!(edge.kind, "statement");
        assert_eq!(edge.source, priya_id());
        assert_eq!(
            edge.target, literal_node.id,
            "edge target must point at the synthetic literal node, not the zero id"
        );

        // Exactly one entity node (Priya) plus one literal node.
        assert_eq!(graph.nodes.len(), 2);
    }

    #[test]
    fn literal_node_id_is_deterministic() {
        let artifacts = literal_object_artifacts();
        let first = encode_artifacts_to_graph(&artifacts);
        let second = encode_artifacts_to_graph(&artifacts);

        let first_id = first
            .nodes
            .iter()
            .find(|n| n.kind == "literal")
            .expect("literal node")
            .id;
        let second_id = second
            .nodes
            .iter()
            .find(|n| n.kind == "literal")
            .expect("literal node")
            .id;
        assert_eq!(
            first_id, second_id,
            "the same fact inspected twice must synthesize the same literal node id"
        );
    }

    #[test]
    fn repeated_literal_value_dedupes_to_one_node() {
        let mut artifacts = literal_object_artifacts();
        // A second statement with the same subject/predicate/object — the
        // same literal fact restated — must not mint a second node.
        artifacts.statements.push(artifacts.statements[0].clone());
        let graph = encode_artifacts_to_graph(&artifacts);

        let literal_nodes: Vec<_> = graph.nodes.iter().filter(|n| n.kind == "literal").collect();
        assert_eq!(
            literal_nodes.len(),
            1,
            "duplicate literal facts dedupe to one node"
        );
        assert_eq!(
            graph.edges.len(),
            2,
            "both statement edges are still emitted"
        );
        assert_eq!(graph.edges[0].target, graph.edges[1].target);
    }

    /// The live ENCODE trace and the durable `MEMORY_INSPECT` bundle render
    /// the same fact through different functions over different DTOs. Both
    /// must mint the SAME synthetic literal id, or one literal would appear
    /// under two ids depending on which path the caller inspected.
    #[test]
    fn literal_node_id_agrees_across_trace_and_bundle_paths() {
        use brain_protocol::envelope::response::{
            EnrichedEntity, EnrichedStatement, GraphEnrichment,
        };

        let artifacts = literal_object_artifacts();
        let s = &artifacts.statements[0];
        let enr = GraphEnrichment {
            entities: vec![EnrichedEntity {
                id: priya_id(),
                name: artifacts.entities[0].name.clone(),
                type_qname: artifacts.entities[0].type_qname.clone(),
            }],
            statements: vec![EnrichedStatement {
                object_entity_id: None,
                id: s.id,
                subject_name: s.subject_name.clone(),
                predicate: s.predicate.clone(),
                object_label: s.object_name.clone(),
                confidence: s.confidence,
                event_at_unix_nanos: s.event_at_unix_nanos,
            }],
            relations: Vec::new(),
        };

        let trace_graph = encode_artifacts_to_graph(&artifacts);
        let bundle_graph = crate::memory_artifact::enrichment_to_graph(Some(enr));

        let literal_of = |g: &EncodeStageGraph| {
            g.nodes
                .iter()
                .find(|n| n.kind == "literal")
                .expect("literal node")
                .clone()
        };
        let from_trace = literal_of(&trace_graph);
        let from_bundle = literal_of(&bundle_graph);

        assert_eq!(
            from_trace.id, from_bundle.id,
            "both renderers must derive the same synthetic id for the same fact"
        );
        assert_eq!(from_trace.name, from_bundle.name);
        assert_eq!(trace_graph.edges[0].target, bundle_graph.edges[0].target);
    }

    #[test]
    fn entity_statement_object_resolves_to_real_entity_node() {
        let artifacts = EncodeTraceArtifacts {
            entities: vec![
                EncodeTraceEntity {
                    id: priya_id(),
                    name: Some("Priya".into()),
                    type_qname: "brain:person".into(),
                },
                EncodeTraceEntity {
                    id: [3u8; 16],
                    name: Some("Stripe".into()),
                    type_qname: "brain:org".into(),
                },
            ],
            statements: vec![EncodeTraceStatement {
                id: [2u8; 16],
                subject_name: Some("Priya".into()),
                predicate: "works_at".into(),
                object_name: Some("Stripe".into()),
                confidence: 0.95,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
            indexes: Vec::new(),
            dedup: EncodeTraceDedup {
                was_deduplicated: false,
                matched_memory_id: None,
            },
        };
        let graph = encode_artifacts_to_graph(&artifacts);

        assert!(
            graph.nodes.iter().all(|n| n.kind != "literal"),
            "an entity-object statement must not synthesize a literal node"
        );
        assert_eq!(graph.edges[0].target, [3u8; 16]);
    }
}
