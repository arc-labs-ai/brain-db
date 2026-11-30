//! Integration tests for `handle_encode`.
//!
//! Drives the full pipeline:
//!   dispatcher → handle_encode → plan_encode_inner →
//!   RealWriterHandle::submit(Write) → metadata + HNSW
//!
//! The embedder is a deterministic mock: the write path's contract is the
//! width, the fingerprint and the order in which stages run, none of which
//! depends on which endpoint served the vector.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, DispatchOutcome, OpsContext};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{EncodeRequest, RequestBody};
use brain_protocol::envelope::response::{EncodeResponse, ResponseBody};

// ---------------------------------------------------------------------------
// Mock dispatcher: deterministic per-text vector + stable fingerprint.
// ---------------------------------------------------------------------------

struct MockDispatcher {
    embed_calls: Arc<AtomicUsize>,
}

impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            self.embed_calls.fetch_add(1, Ordering::Relaxed);
            let mut v = [0.0f32; VECTOR_DIM];
            // Hash text bytes into a few slots so distinct texts yield
            // distinct vectors. Norm doesn't matter for these tests.
            for (i, byte) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*byte) / 255.0;
            }
            Ok(v)
        })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(self.embed(t).await?);
            }
            Ok(out)
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

struct Fixture {
    ctx: OpsContext,
    metadata: SharedMetadataDb,
    _tempdir: tempfile::TempDir,
}

fn build_fixture() -> Fixture {
    build_fixture_with_embedder(Arc::new(MockDispatcher {
        embed_calls: Arc::new(AtomicUsize::new(0)),
    }) as Arc<dyn Dispatcher>)
}

fn build_fixture_with_embedder(embedder: Arc<dyn Dispatcher>) -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let db_path = tempdir.path().join("metadata.redb");
    let metadata: SharedMetadataDb = Arc::new(MetadataDb::open(&db_path).unwrap());

    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        embedder,
        shared,
        hnsw_writer,
        metadata.clone(),
        tempdir.path(),
    );

    Fixture {
        ctx: brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor),
        metadata,
        _tempdir: tempdir,
    }
}

fn encode_req(request_id: [u8; 16], text: &str) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id: 42,
        request_id,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

fn unwrap_encode_resp(outcome: DispatchOutcome) -> EncodeResponse {
    match single_body(outcome) {
        ResponseBody::Encode(r) => r,
        other => panic!("expected ResponseBody::Encode, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 1. Full pipeline.
// ---------------------------------------------------------------------------

#[test]
fn encode_full_pipeline_returns_memory_id() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let req = encode_req([1; 16], "hello world");
        let resp = dispatch(
            RequestBody::Encode(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();
        let enc = unwrap_encode_resp(resp);

        assert_ne!(enc.memory_id, 0, "memory_id must be non-zero");
        assert!(!enc.was_deduplicated);
        assert_eq!(enc.salience, 0.5, "salience is the router default");
        assert_eq!(enc.auto_edges_added, 0);
    })
}

/// The shard executor must be able to run a second operation while the model
/// call is in flight. A dispatcher that sleeps makes the assertion independent
/// of model speed: inline embedding makes the second operation observe a
/// finished embed, while the blocking-pool path observes it still running.
#[test]
fn same_shard_operation_progresses_during_offloaded_embed() {
    run_in_glommio(|| async {
        struct SlowDispatcher {
            started: Arc<AtomicBool>,
            finished: Arc<AtomicBool>,
        }

        impl Dispatcher for SlowDispatcher {
            fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move {
                    self.started.store(true, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(100));
                    self.finished.store(true, Ordering::SeqCst);
                    Ok([0.0; VECTOR_DIM])
                })
            }

            fn embed_batch<'a>(
                &'a self,
                texts: &'a [&'a str],
            ) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move {
                    let mut out = Vec::with_capacity(texts.len());
                    for t in texts {
                        out.push(self.embed(t).await?);
                    }
                    Ok(out)
                })
            }

            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xAD; 16]
            }
        }

        let started = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let second_operation_completed = Arc::new(AtomicBool::new(false));
        let embedder: Arc<dyn Dispatcher> = Arc::new(SlowDispatcher {
            started: started.clone(),
            finished: finished.clone(),
        });

        let embed = brain_ops::embedding::embed_reactor_safe(&embedder, "slow cue");
        let second = async {
            while !started.load(Ordering::SeqCst) {
                glommio::timer::sleep(Duration::from_millis(1)).await;
            }
            second_operation_completed.store(true, Ordering::SeqCst);
            !finished.load(Ordering::SeqCst)
        };
        let (embedded, progressed_while_in_flight) = futures_lite::future::zip(embed, second).await;

        assert!(embedded.is_ok());
        assert!(second_operation_completed.load(Ordering::SeqCst));
        assert!(progressed_while_in_flight);
    });
}

// ---------------------------------------------------------------------------
// Opt-in synchronous write-analysis trace. `trace = false` leaves the
// response's `trace` field `None` (zero-cost, unchanged payload); `trace =
// true` populates an `EncodeTrace` — the synchronous phase timeline plus the
// artifacts the write produced. The unit fixture wires no background workers,
// so no async stages are queued: the drain returns immediately and the trace
// carries only the synchronous phases (no timeout wait).
// ---------------------------------------------------------------------------

#[test]
fn encode_trace_absent_when_not_requested() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let enc = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req([0xE0; 16], "no trace please")),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(
            enc.trace.is_none(),
            "trace=false must leave the response trace unpopulated",
        );
    })
}

#[test]
fn encode_trace_populated_when_requested() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = encode_req([0xE1; 16], "trace this write");
        req.wait = brain_protocol::WaitMode::Derived;
        let enc = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        let trace = enc
            .trace
            .expect("trace=true must populate the response trace");
        assert!(
            !trace.stages.is_empty(),
            "trace must record the synchronous write phases",
        );
        let names: Vec<&str> = trace.stages.iter().map(|s| s.name.as_str()).collect();
        assert!(
            names.contains(&"embed"),
            "trace must include the embed phase"
        );
        assert!(
            names.contains(&"persist"),
            "trace must include the persist phase",
        );
        // Every recorded phase carries a status and a latency reading.
        assert!(
            trace.stages.iter().all(|s| s.latency_us < u64::MAX),
            "each phase latency is a real microsecond reading",
        );
        // The memory landed in the mandatory HNSW; the artifacts section is
        // always present (possibly empty) so a caller can render it.
        assert!(
            trace
                .artifacts
                .indexes
                .iter()
                .any(|i| i.name == "memory_hnsw"),
            "artifacts must record the memory HNSW insertion",
        );
        assert!(
            !trace.artifacts.dedup.was_deduplicated,
            "a fresh write is not a dedup hit",
        );
    })
}

// ---------------------------------------------------------------------------
// 2. Idempotency replay is transparent.
// ---------------------------------------------------------------------------
//
// same `RequestId` retried returns the original
// responsea: idempotency replay does NOT set
// `was_deduplicated` — that flag is for fingerprint dedup
// (`deduplicate = true`) only. The two mechanisms
// are intentionally separate.

#[test]
fn encode_replay_returns_same_response_transparently() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let req = encode_req([2; 16], "replay me");

        let first = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(req.clone()),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(
            !first.was_deduplicated,
            "fresh encode without --deduplicate must not report dedup",
        );

        let second = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(
            first.memory_id, second.memory_id,
            "retry returns the same MemoryId (idempotency)",
        );
        assert!(
            !second.was_deduplicated,
            "replay is transparent — was_deduplicated mirrors the original (false here)",
        );
    })
}

// ---------------------------------------------------------------------------
// 2b. BYOK: ENCODE refuses a namespace with no LLM provider credential.
// ---------------------------------------------------------------------------

/// Resolver that definitively has no credential for any namespace.
struct NoCredentialResolver;

impl brain_llm::LlmCredentialResolver for NoCredentialResolver {
    fn client_for<'a>(
        &'a self,
        _namespace: &'a str,
        _preferred_model: Option<&'a str>,
    ) -> brain_llm::CredentialFuture<'a> {
        Box::pin(async { brain_llm::CredentialOutcome::Missing })
    }

    fn can_serve(&self, _namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
        Some(false)
    }

    fn missing_reason(&self, namespace: &str) -> String {
        format!("no provider key registered for {namespace}")
    }
}

/// Resolver that cannot answer without I/O — the cold-cache case.
struct UnknownCredentialResolver;

impl brain_llm::LlmCredentialResolver for UnknownCredentialResolver {
    fn client_for<'a>(
        &'a self,
        _namespace: &'a str,
        _preferred_model: Option<&'a str>,
    ) -> brain_llm::CredentialFuture<'a> {
        Box::pin(async { brain_llm::CredentialOutcome::Unavailable })
    }

    fn can_serve(&self, _namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
        None
    }
}

#[test]
fn encode_without_an_llm_credential_is_rejected_at_the_door() {
    // Brain cannot store a memory it will not be able to ground: HyPE and
    // extraction are mandatory. Acking the write would leave it stored but
    // with no questions, entities or statements — recall quietly degrades and
    // nothing tells the caller why. The rejection must be terminal and name
    // what to fix.
    run_in_glommio(|| async {
        use brain_ops::ErrorCode;

        let mut fix = build_fixture();
        fix.ctx = fix
            .ctx
            .with_llm_credential_resolver(Some(Arc::new(NoCredentialResolver)));

        let err = dispatch(
            RequestBody::Encode(encode_req([9; 16], "ungroundable")),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .expect_err("a namespace with no provider key must not accept writes");

        assert_eq!(
            err.error_code(),
            ErrorCode::LlmCredentialMissing,
            "must surface the dedicated terminal code, not a generic failure"
        );
        assert!(
            err.to_string().contains("no provider key registered"),
            "the error must say what the operator has to fix: {err}"
        );
    });
}

#[test]
fn encode_is_admitted_when_credential_state_is_unknown() {
    // `can_serve` returning `None` means "unknown" — the resolver could not
    // read its own store. That is not evidence of a missing key, so the write
    // is ADMITTED and the derivation stages resolve (and retry) when they run.
    // Rejecting here would turn a transient storage fault into a tenant-facing
    // refusal for a namespace whose credential is perfectly good.
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        fix.ctx = fix
            .ctx
            .with_llm_credential_resolver(Some(Arc::new(UnknownCredentialResolver)));

        dispatch(
            RequestBody::Encode(encode_req([10; 16], "admitted on unknown")),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .expect("an unknown credential state must admit the write, not reject it");
    });
}

#[test]
fn encode_is_admitted_when_no_resolver_is_wired() {
    // Self-host / tests / credential-free deployments wire no resolver at
    // all. That must behave exactly as it did before BYOK existed.
    run_in_glommio(|| async {
        let fix = build_fixture();
        dispatch(
            RequestBody::Encode(encode_req([11; 16], "no resolver wired")),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .expect("no resolver must admit the write");
    });
}

// ---------------------------------------------------------------------------
// 3. Conflict path.
// ---------------------------------------------------------------------------

#[test]
fn encode_conflict_returns_conflict_error_code() {
    run_in_glommio(|| async {
        use brain_ops::ErrorCode;

        let fix = build_fixture();
        let first = encode_req([3; 16], "original");
        let conflicting = encode_req([3; 16], "DIFFERENT");

        let _ok = dispatch(
            RequestBody::Encode(first),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();
        let err = dispatch(
            RequestBody::Encode(conflicting),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::Conflict);
    })
}

// ---------------------------------------------------------------------------
// 4. Memory kind is router-decided.
// ---------------------------------------------------------------------------
//
// The client does not choose the memory kind — ENCODE carries no `kind`
// field — so the write router files every text encode as Episodic. There
// is nothing on this path for a per-kind rejection test to exercise.

// ---------------------------------------------------------------------------
// 5b. Fingerprint dedup (a).
// ---------------------------------------------------------------------------
//
// Dedup is a DB policy — on by default for text ENCODE, scoped per
// `(shard, space_id, session_id)`, tombstone-aware. The client's only
// control is the per-request `allow_duplicates` opt-out; the default
// builder produces a dedup-on encode (only request_id / text / context
// vary), and `encode_req_allow_dup` sets the opt-out to force a distinct
// memory for byte-identical text.

fn encode_req_with_dedup(request_id: [u8; 16], text: &str, session_id: u64) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id,
        request_id,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

fn encode_req_allow_dup(request_id: [u8; 16], text: &str, session_id: u64) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id,
        request_id,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: true,
    }
}

#[test]
fn same_text_dedupes_to_one_memory() {
    // Content dedup is on by default: byte-identical text under the same
    // `(space_id, session_id)` collapses to one memory even across distinct
    // request_ids. The second encode reports `was_deduplicated = true` and
    // returns the first memory's id — no new slot, WAL record, or index node.
    run_in_glommio(|| async {
        let fix = build_fixture();
        let first = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_with_dedup([3; 16], "dedup me", 1)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!first.was_deduplicated);

        // Same text + same context, different request_id → dedup hit.
        let second = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_with_dedup([4; 16], "dedup me", 1)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(
            second.was_deduplicated,
            "byte-identical text under the same context must dedup",
        );
        assert_eq!(
            first.memory_id, second.memory_id,
            "dedup returns the existing memory id",
        );
    })
}

#[test]
fn duplicate_encode_skips_embedding() {
    run_in_glommio(|| async {
        let embed_calls = Arc::new(AtomicUsize::new(0));
        let fix = build_fixture_with_embedder(Arc::new(MockDispatcher {
            embed_calls: embed_calls.clone(),
        }) as Arc<dyn Dispatcher>);

        let first = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_with_dedup([11; 16], "count me", 1)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!first.was_deduplicated);

        let second = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_with_dedup([12; 16], "count me", 1)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(second.was_deduplicated);
        assert_eq!(embed_calls.load(Ordering::Relaxed), 1);
    })
}

#[test]
fn allow_duplicates_forces_distinct_memories() {
    // The `allow_duplicates` opt-out bypasses content dedup: byte-identical
    // text under the same context becomes two distinct memories, neither
    // reporting a dedup hit.
    run_in_glommio(|| async {
        let fix = build_fixture();
        let first = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_allow_dup([7; 16], "keep both", 1)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!first.was_deduplicated);

        let second = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_allow_dup([8; 16], "keep both", 1)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(
            !second.was_deduplicated,
            "allow_duplicates must not dedup byte-identical text",
        );
        assert_ne!(
            first.memory_id, second.memory_id,
            "allow_duplicates yields a distinct memory",
        );
    })
}

/// Two subjects saying the same thing are two facts, not one: identical text
/// from two credentials dedups to neither.
///
/// The dedup partition is `(space, subject)`. It is NOT the session, and the
/// test this replaced asserted that it was — it wrote identical text in two
/// sessions as one caller and required two memories. That property is not
/// offered: the same subject re-asserting identical text in a later session
/// folds, which is the whole point of an exact-dedup keyed on the subject.
///
/// What IS forbidden is the fold this test pins against. Under the old bare
/// hash, two subjects writing identical text in ONE session shared a key and
/// one memory folded into the other's row — a cross-subject fold, and a
/// membership oracle: a writer could learn that someone else had said a
/// specific thing by saying it and watching for the hit.
#[test]
fn identical_text_from_two_subjects_dedups_to_neither() {
    run_in_glommio(|| async {
        let fix = build_fixture();

        let mut other = brain_ops::RequestCaller::for_tests();
        other.user_id = [0xB2; 16];

        let first = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_with_dedup([5; 16], "same text", 1)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let second = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_with_dedup([6; 16], "same text", 1)),
                other,
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        assert!(!first.was_deduplicated);
        assert!(
            !second.was_deduplicated,
            "a second subject's identical text must not hit the first subject's \
             fingerprint -- that fold is both a wrong answer and an oracle"
        );
        assert_ne!(
            first.memory_id, second.memory_id,
            "two subjects, two memories",
        );
    })
}

#[test]
fn dedup_after_forget_evicts_and_misses() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let first = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_with_dedup([9; 16], "evict me", 1)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!first.was_deduplicated);

        // Forget the dedup-indexed memory.
        let forget = brain_protocol::envelope::request::ForgetRequest {
            memory_id: first.memory_id,
            mode: brain_protocol::envelope::request::ForgetMode::Soft,
            request_id: [0xAA; 16],
            txn_id: None,
            act_as: None,
        };
        dispatch(
            RequestBody::Forget(forget),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();

        // Re-encode the same text with dedup. The fingerprint entry
        // was evicted in the same txn as the tombstone — must miss.
        let after = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_with_dedup([10; 16], "evict me", 1)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(
            !after.was_deduplicated,
            "fingerprint was evicted on FORGET → dedup must miss",
        );
        assert_ne!(first.memory_id, after.memory_id, "fresh slot allocated");
    })
}

// ---------------------------------------------------------------------------
// 6. Live writer persists text to TEXTS_TABLE.
// ---------------------------------------------------------------------------

#[test]
fn encode_persists_text_to_texts_table_atomically() {
    use brain_metadata::tables::text::TEXTS_TABLE;
    run_in_glommio(|| async {
        let fix = build_fixture();
        let text = "exact-bytes-we-encoded";
        let resp = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req([0x60; 16], text)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        // Reach into the metadata DB and assert the texts row exists
        // and equals exactly what we encoded. Same redb file the live
        // writer just wrote.
        let memory_id_bytes = resp.memory_id.to_be_bytes();
        // The caller that wrote is `RequestCaller::for_tests()`, whose
        // namespace is not the fixture context's: a read through
        // `ctx.executor.tenant_store()` resolves the context's own namespace
        // and finds a store the write never touched.
        let store = brain_ops::test_support::default_tenant_store(&fix.ctx);
        let rtxn = store.read_txn().expect("read_txn");
        let table = rtxn.open_table(TEXTS_TABLE).expect("texts table exists");
        let row = table
            .get(memory_id_bytes)
            .expect("get ok")
            .expect("texts row present");
        assert!(
            matches!(row.value(), brain_metadata::MemoryPayload::Subject(_)),
            "a first-party ENCODE names a subject, so its text is stored SEALED and never in \
             the clear"
        );
        drop(row);
        // And the seal really opens to the text that was written.
        assert_eq!(
            brain_metadata::TextReader::open(
                &rtxn,
                store.subject_keys(),
                brain_metadata::RowScope::new(
                    fix.ctx.executor.caller_namespace,
                    fix.ctx.executor.caller_space,
                ),
            )
            .expect("open texts")
            .get_string(brain_core::MemoryId::from_be_bytes(memory_id_bytes))
            .expect("text opens")
            .expect("text present"),
            text
        );
    })
}

/// Read the stored text for `memory_id` from the fixture's metadata.
/// Returns `None` if the row is absent and panics on any other error
/// (open / get / borrow) — tests use this on the happy path only.
fn read_text(fix: &Fixture, memory_id: u128) -> Option<Vec<u8>> {
    let store = brain_ops::test_support::default_tenant_store(&fix.ctx);
    let rtxn = store.read_txn().expect("read_txn");
    brain_metadata::TextReader::open(
        &rtxn,
        store.subject_keys(),
        brain_metadata::RowScope::new(
            fix.ctx.executor.caller_namespace,
            fix.ctx.executor.caller_space,
        ),
    )
    .expect("open texts")
    .get(brain_core::MemoryId::from(memory_id))
    .expect("text opens")
    .map(|b| b.to_vec())
}

/// Text with no content is refused before the writer — and whitespace
/// counts as no content.
///
/// A single space passed the old byte-level `is_empty()` check and was
/// embedded, persisted, indexed and auto-linked, producing a memory that
/// occupied an id, a vector slot and graph edges while saying nothing.
/// Asserted here at dispatch, not only in the planner's own unit test,
/// because the guarantee that matters is that no caller can get such a row
/// through the front door.
#[test]
fn encode_blank_text_is_rejected_at_planner() {
    use brain_ops::ErrorCode;
    run_in_glommio(|| async {
        let fix = build_fixture();
        for blank in ["", " ", "   ", "\t\n", "\u{00a0}"] {
            let err = dispatch(
                RequestBody::Encode(encode_req([0x61; 16], blank)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .expect_err("blank text must be rejected upstream of the writer");
            assert_eq!(err.error_code(), ErrorCode::InvalidRequest, "{blank:?}");
            let msg = format!("{err:?}");
            assert!(
                msg.contains("text"),
                "{blank:?}: should name the field, got {msg}"
            );
            assert!(
                msg.contains("non-whitespace"),
                "{blank:?}: should state the rule, got {msg}"
            );
        }
    })
}

#[test]
fn encode_unicode_text_round_trips_byte_for_byte() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        // Mixture of ASCII, multibyte UTF-8, emoji (4-byte UTF-8),
        // and a combining mark.
        let text = "héllo 🌍 — naïve café é\u{0301}";
        let resp = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req([0x62; 16], text)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let got = read_text(&fix, resp.memory_id).expect("row present");
        assert_eq!(got, text.as_bytes(), "byte-for-byte round trip");
    })
}

#[test]
fn encode_large_text_round_trips() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        // 64 KiB — well under the wire frame cap, well above redb's
        // internal page size so it exercises the variable-length value
        // path.
        let text: String = "lorem ipsum ".repeat(5500);
        let resp = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req([0x63; 16], &text)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let got = read_text(&fix, resp.memory_id).expect("row present");
        assert_eq!(got, text.as_bytes());
        assert!(got.len() >= 64_000);
    })
}

#[test]
fn encode_idempotent_retry_keeps_single_text_row_unchanged() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let text = "idempotent-text-payload";
        let req = encode_req([0x64; 16], text);

        let first = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(req.clone()),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let second = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        // Idempotency replay must return the same memory_id and leave
        // the texts row unchanged (and untwinned).
        assert_eq!(first.memory_id, second.memory_id);
        assert_eq!(
            read_text(&fix, first.memory_id),
            Some(text.as_bytes().to_vec())
        );
    })
}

#[test]
fn same_text_second_encode_leaves_first_text_row_intact() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let original_text = "dedup-original-text";

        let first = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_allow_dup([0x70; 16], original_text, 9)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!first.was_deduplicated);
        assert_eq!(
            read_text(&fix, first.memory_id),
            Some(original_text.as_bytes().to_vec())
        );

        // Same text + context under a different request_id, opting OUT of
        // dedup (`allow_duplicates`): the write path stores it faithfully as a
        // second, independent memory — the first memory's text row is never
        // mutated or collapsed.
        let second = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req_allow_dup([0x71; 16], original_text, 9)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!second.was_deduplicated);
        assert_ne!(first.memory_id, second.memory_id);
        assert_eq!(
            read_text(&fix, first.memory_id),
            Some(original_text.as_bytes().to_vec()),
            "the first text row is untouched by the second encode",
        );
        assert_eq!(
            read_text(&fix, second.memory_id),
            Some(original_text.as_bytes().to_vec()),
            "the second encode stores its own faithful text row",
        );
    })
}

#[test]
fn encode_fresh_then_replay_returns_was_deduplicated_false() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let req = encode_req([0x82; 16], "fresh-then-replay");

        let first = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(req.clone()),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!first.was_deduplicated);

        let second = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(first.memory_id, second.memory_id);
        assert!(
            !second.was_deduplicated,
            "fresh-write replay must surface was_deduplicated=false",
        );
    })
}

// ---------------------------------------------------------------------------
// Vector round trip: ENCODE → MEMORY_INSPECT.
// ---------------------------------------------------------------------------

/// The embedding a write produces has exactly one durable home — the by-id
/// `memory_vectors` row — and both of its readers must get the identical
/// floats back out of it: `get_artifact_vector` (the resolver recall uses per
/// candidate) and `MEMORY_INSPECT` (which folds the `embed` stage's output
/// back into the per-stage view). The durable artifact bundle carries no copy
/// of it, so an inspect answer that still shows the vector proves the
/// hydration, not a leftover.
#[test]
fn encoded_vector_round_trips_to_inspect_and_to_the_by_id_resolver() {
    use brain_protocol::envelope::request::MemoryInspectRequest;

    run_in_glommio(|| async {
        let fix = build_fixture();
        let text = "a vector with a distinct value in every lane";
        let expected = MockDispatcher {
            embed_calls: Arc::new(AtomicUsize::new(0)),
        }
        .embed(text)
        .await
        .unwrap();

        let enc = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req([0x5A; 16], text)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        // The resolver every per-candidate read goes through.
        {
            let store = fix.ctx.executor.tenant_store().unwrap();
            let rtxn = store.read_txn().unwrap();
            let got = brain_ops::memory_artifact::get_artifact_vector(
                &rtxn,
                store.subject_keys(),
                brain_core::MemoryId::from(enc.memory_id).to_be_bytes(),
            )
            .expect("the vector opens")
            .expect("vector resolves by id");
            assert_eq!(got, expected, "every float survives the write path");
        }

        // The inspect view, hydrated from that same row.
        let inspected = match single_body(
            dispatch(
                RequestBody::MemoryInspect(MemoryInspectRequest {
                    memory_id: enc.memory_id,
                    act_as: None,
                }),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        ) {
            ResponseBody::MemoryInspect(r) => r,
            other => panic!("expected ResponseBody::MemoryInspect, got {other:?}"),
        };
        assert_eq!(inspected.text, text);
        assert_eq!(
            inspected.artifact.vector.as_slice(),
            expected.as_slice(),
            "MEMORY_INSPECT must report the embedding verbatim",
        );
    })
}

// ---------------------------------------------------------------------------
// Schema presence on the ack.
// ---------------------------------------------------------------------------

const ACME_SCHEMA: &str = r#"
namespace acme

define entity_type Widget { attributes {} }

define predicate blocked_by {
    kind: Fact
    object: Value<text>
}
"#;

/// The space every caller in this section acts in.
const ACME_SPACE: [u8; 16] = [0xCD; 16];

fn acme_caller() -> brain_ops::RequestCaller {
    brain_ops::RequestCaller::from_scope(
        brain_core::SpaceId(uuid::Uuid::from_bytes(ACME_SPACE)),
        [0u8; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        "acme".to_string(),
        brain_metadata::api_keys::bits::FULL,
    )
}

/// `has_active_schema` is what a client reads to tell a schemaless
/// deployment from one whose declared predicates this text failed to match.
/// A tenant that has declared nothing must therefore report `false`, and the
/// same tenant must report `true` once it declares a vocabulary — the write
/// path answers from the store, not from a constant.
#[test]
fn encode_reports_the_tenants_declared_vocabulary() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        {
            let wtxn = fix.metadata.write_txn().expect("write txn");
            brain_metadata::namespace::namespace_intern_or_get(&wtxn, "acme", 0)
                .expect("intern acme");
            wtxn.commit().expect("commit");
        }

        let undeclared = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req([7; 16], "priya manages billing")),
                acme_caller(),
                &fix.ctx,
            )
            .await
            .expect("encode dispatch"),
        );
        assert!(
            !undeclared.has_active_schema,
            "a tenant that declared no vocabulary has no active schema",
        );

        {
            let parsed = brain_protocol::schema::parse_schema(ACME_SCHEMA).expect("parse");
            let validated = brain_protocol::schema::validate(&parsed).expect("validate");
            // A declaration is namespace state, so it lands in acme's
            // `ns.meta` — not in the shard store that holds the registry, nor
            // in a space store, which holds rows and no schema.
            let acme = brain_ops::test_support::namespace_store_named(&fix.ctx, "acme");
            let wtxn = acme.write_txn().expect("write txn");
            brain_metadata::schema::store::schema_upload(
                &wtxn,
                &validated,
                brain_metadata::tables::scope::SPACE_BASE,
                0,
            )
            .expect("schema upload");
            wtxn.commit().expect("commit");
        }

        let declared = unwrap_encode_resp(
            dispatch(
                RequestBody::Encode(encode_req([8; 16], "priya manages payments")),
                acme_caller(),
                &fix.ctx,
            )
            .await
            .expect("encode dispatch"),
        );
        assert!(
            declared.has_active_schema,
            "the tenant's declared vocabulary must reach the ack",
        );
    })
}
