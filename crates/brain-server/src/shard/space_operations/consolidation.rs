//! The consolidation worker's commits on a space's write lane. Each commit is
//! one `SpaceConsolidation` record: at most one `Consolidated` memory derived
//! from its sources, and the memories that leave the consolidation queue.
//!
//! The summary text and its embedding are made off the lane by the caller.
//! Staging checks the sources on the generation as the writer holds it and
//! seals the memory only while they are fresh; apply checks them again, so
//! the record decides the same outcome live and on replay. A commit whose
//! sources went stale writes no memory, and its memories still leave the
//! queue.

use std::sync::Arc;

use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
use brain_core::{MemoryId, MemoryKind, RequestId, Salience, SessionId, SubjectId, TrustTier};
use brain_embed::VECTOR_DIM;
use brain_metadata::tables::memory::MemorySubject;
use brain_metadata::tables::scope::RowScope;
use brain_metadata::{
    check_consolidation_sources, ConsolidationCommitted, ConsolidationSources, GenerationRootKeys,
    SpaceConsolidation, SpaceConsolidationOutcome,
};
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::write::{Phase, SpaceEncodeIntent, Write, WriteId};
use brain_ops::writer::{wal_map::space_encode_to_wal_payload, WalSinkError};
use brain_ops::{OpError, RealWriterHandle};
use brain_storage::wal::payload::SpaceEncodePayload;
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use brain_workers::workers::space_consolidation::ConsolidationApplied;
use brain_workers::workers::{SpaceDerivationPortError, SpaceDerivationTarget};

use super::custody::CustodyError;
use super::errors::{custody_refusal, port_error, unavailable};
use super::registry::{JobClass, SlotKey};
use super::writes::{
    apply_failed, unresolved, Effect, LaneCtx, LaneReply, SlotJob, SlotWrite, Stage, StageError,
    WriteFault,
};
use super::{now_unix_nanos, PayloadKeys, SpaceOperations};

/// The most bytes a consolidated memory's summary text holds.
pub const MAX_CONSOLIDATED_TEXT_BYTES: usize = 64 * 1024;

const SETTLE_DOMAIN: &[u8] = b"space-consolidation-settle";
const DIGEST_DOMAIN: &[u8] = b"space-consolidation-memory";
const CONSOLIDATED_SALIENCE: f32 = 0.5;

/// The text and embedding of a consolidated memory, made off the lane, and
/// the said-at it inherits: the latest said-at among its sources, or none
/// when no source states one (its times then resolve against its ingestion).
#[derive(Clone)]
pub struct ConsolidatedSummary {
    text: String,
    vector: Box<[f32; VECTOR_DIM]>,
    embedding_model_fp: [u8; 16],
    said_at: Option<CreatedAt>,
}

impl ConsolidatedSummary {
    /// A summary of 1..=[`MAX_CONSOLIDATED_TEXT_BYTES`] bytes of text and a
    /// finite embedding made by the model `embedding_model_fp` names.
    pub fn new(
        text: String,
        vector: Box<[f32; VECTOR_DIM]>,
        embedding_model_fp: [u8; 16],
    ) -> Result<Self, OpError> {
        if text.is_empty() || text.len() > MAX_CONSOLIDATED_TEXT_BYTES {
            return Err(OpError::InvalidRequest(format!(
                "a consolidated summary holds 1..={MAX_CONSOLIDATED_TEXT_BYTES} bytes"
            )));
        }
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(OpError::InvalidRequest(
                "a consolidated summary's embedding must be finite".into(),
            ));
        }
        Ok(Self {
            text,
            vector,
            embedding_model_fp,
            said_at: None,
        })
    }

    /// The summary dated at `said_at`, the latest said-at among its sources.
    #[must_use]
    pub fn said_at(self, said_at: Option<CreatedAt>) -> Self {
        Self { said_at, ..self }
    }
}

/// One commit of a consolidation plan.
pub enum ConsolidationCommit {
    /// Write one `Consolidated` memory of `summary`, derived from `sources`,
    /// and settle `sources` and `also_settles`. `request_id` is the
    /// cluster's deterministic request; `writer` reserves the memory's slot.
    Consolidate {
        request_id: RequestId,
        sources: Vec<MemoryId>,
        also_settles: Vec<MemoryId>,
        summary: ConsolidatedSummary,
        writer: Arc<RealWriterHandle>,
    },
    /// Settle `memories`; no memory is written.
    Settle { memories: Vec<MemoryId> },
}

/// A consolidation commit on its space's lane.
pub struct ConsolidationWrite {
    commit: ConsolidationCommit,
}

/// A staged consolidation step waiting for its WAL record's disposition,
/// with the payload keys its memory was sealed under and the memory's
/// lexical change.
pub struct PendingConsolidation {
    step: SpaceConsolidation,
    keys: Option<PayloadKeys>,
    lexical: Vec<LexicalChange>,
}

impl SpaceOperations {
    /// Commit one step of a consolidation plan to the target's published
    /// generation as one WAL record, a background write of the space.
    ///
    /// A consolidating commit writes its memory only while every source is
    /// an active, unconsolidated `Episodic` memory of the space, and answers
    /// [`ConsolidationApplied::Stale`] otherwise. Sources already derived into
    /// one consolidated memory answer that memory. Every commit's memories
    /// leave the queue, whatever it answers.
    pub async fn commit_consolidation(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        commit: ConsolidationCommit,
    ) -> Result<ConsolidationApplied, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        self.submit(
            key,
            ConsolidationWrite { commit },
            JobClass::Background,
            None,
        )
        .await
        .map_err(port_error)
    }
}

impl SlotJob for ConsolidationWrite {
    type Output = ConsolidationApplied;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Consolidation(self, reply)
    }
}

impl ConsolidationWrite {
    /// Check the sources, seal the memory when they are fresh, and yield the
    /// step's WAL record. A memory's subject key is admitted and the space
    /// marked for derivation and links before the record.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<ConsolidationApplied, PendingConsolidation> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<ConsolidationApplied, PendingConsolidation>, StageError> {
        let identity = ctx.identity();
        let namespace = ctx.namespace();
        let at = now_unix_nanos()?;
        let (step, keys, lexical) = match self.commit {
            ConsolidationCommit::Settle { memories } => {
                let request_id = settle_request_id(identity, at, &memories);
                let step =
                    SpaceConsolidation::settle(identity, namespace, request_id, at, memories)
                        .map_err(invalid)?;
                (step, None, Vec::new())
            }
            ConsolidationCommit::Consolidate {
                request_id,
                sources,
                also_settles,
                summary,
                writer,
            } => {
                let bare = SpaceConsolidation::consolidate(
                    identity,
                    namespace,
                    request_id,
                    at,
                    sources,
                    also_settles,
                    None,
                )
                .map_err(invalid)?;
                let scope = RowScope::new(namespace, identity.space());
                let state = ctx.records().check_usage(unavailable, |txn| {
                    check_consolidation_sources(txn, scope, bare.sources()).map_err(unavailable)
                })?;
                let written = ctx
                    .records()
                    .encode_receipt(request_id)
                    .map_err(unavailable)?
                    .is_some();
                match state {
                    ConsolidationSources::Fresh { subject, tier } if !written => {
                        let sealed = seal_memory(ctx, &bare, subject, tier, summary, &writer)?;
                        let step = SpaceConsolidation::consolidate(
                            identity,
                            namespace,
                            request_id,
                            at,
                            bare.sources().to_vec(),
                            bare.settled().to_vec(),
                            Some(sealed.payload),
                        )
                        .map_err(invalid)?;
                        ctx.mark_derivation()?;
                        ctx.mark_links()?;
                        (step, Some(sealed.keys), sealed.lexical)
                    }
                    _ => (bare, None, Vec::new()),
                }
            }
        };
        let record = step.to_record().map_err(invalid)?.wal_record();
        Ok(Stage::Append {
            record,
            pending: PendingConsolidation {
                step,
                keys,
                lexical,
            },
        })
    }
}

impl PendingConsolidation {
    /// Apply the step at its synced LSN. An unresolved append or a failed
    /// apply faults the space. The memory's lexical change is published only
    /// when this step wrote it.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<ConsolidationApplied, OpError>) {
        let Self {
            step,
            keys,
            lexical,
        } = self;
        let request_id = step.request_id();
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space consolidation", request_id, error),
        };
        let committed = ctx.records().commit_consolidation(
            ctx.placement(),
            lsn,
            &step,
            keys.as_ref()
                .map(|keys| keys as &dyn brain_metadata::SubjectDataKeys),
        );
        let outcome = match committed {
            Ok(ConsolidationCommitted::Applied { outcome, .. }) => outcome,
            Ok(ConsolidationCommitted::AlreadyApplied) => {
                tracing::error!(
                    wal_lsn = lsn.raw(),
                    "synced space consolidation found a later step applied"
                );
                return apply_failed(request_id, lsn);
            }
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space consolidation needs replay reconciliation");
                return apply_failed(request_id, lsn);
            }
        };
        let written = step
            .memory()
            .and_then(|memory| memory.body_for(step.identity(), step.namespace()).ok())
            .is_some_and(|body| outcome == SpaceConsolidationOutcome::Consolidated(body.memory_id));
        if written {
            ctx.measure_backlog();
        }
        let applied = match outcome {
            SpaceConsolidationOutcome::Consolidated(memory) => {
                ConsolidationApplied::Consolidated(memory)
            }
            SpaceConsolidationOutcome::Stale => ConsolidationApplied::Stale,
            SpaceConsolidationOutcome::Settled => ConsolidationApplied::Settled,
        };
        (
            Effect::Applied {
                lsn,
                lexical: if written { lexical } else { Vec::new() },
            },
            Ok(applied),
        )
    }
}

/// A consolidated memory sealed for its record.
struct SealedMemory {
    payload: SpaceEncodePayload,
    keys: PayloadKeys,
    lexical: Vec<LexicalChange>,
}

/// Reserve the memory's slot, admit its subject's payload key and seal it as
/// a `Consolidated` ENCODE of the step's request; its apply writes one
/// `DerivedFrom` edge to each source. The memory takes its sources' subject
/// and least tier, and the latest said-at among them as its own `created_at`.
/// A custody publication whose outcome is unknown faults the space.
fn seal_memory(
    ctx: &mut LaneCtx<'_>,
    bare: &SpaceConsolidation,
    subject: Option<SubjectId>,
    tier: TrustTier,
    summary: ConsolidatedSummary,
    writer: &RealWriterHandle,
) -> Result<SealedMemory, StageError> {
    let identity = bare.identity();
    let namespace = bare.namespace();
    let request_id = bare.request_id();
    if writer
        .embedding_model_fp_active()
        .is_some_and(|active| active != summary.embedding_model_fp)
    {
        return Err(OpError::InvalidRequest(
            "consolidated summary embedding model does not match the shard's active model".into(),
        )
        .into());
    }
    let memory_subject = MemorySubject::for_scope(namespace, identity.space(), subject)
        .map_err(|error| OpError::PermanentFault(error.to_string()))?;
    let slot = writer
        .reserve_memory_slot()
        .map_err(|error| OpError::ExecError(brain_planner::ExecError::WriterFailed(error)))?;
    let memory_id = ctx
        .records()
        .memory_id_for_slot(slot)
        .map_err(unavailable)?;
    let digest = memory_digest(request_id, bare.sources(), &summary.text);
    let source_context = summary
        .said_at
        .map(|created_at| {
            SourceContext::new(
                SourceContextParts {
                    created_at: Some(created_at),
                    creator: None,
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    attachments: Vec::new(),
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                &summary.text,
            )
        })
        .transpose()
        .map_err(invalid)?;
    let phase = Phase::UpsertMemory {
        source_context,
        id: memory_id,
        text: summary.text,
        vector: Some(summary.vector),
        kind: MemoryKind::Consolidated,
        salience: Salience::new(CONSOLIDATED_SALIENCE),
        session_id: SessionId::DEFAULT,
        subject: memory_subject,
        tier,
        ingested_at: bare.at_unix_nanos(),
        arena_slot: memory_id.slot(),
        embedding_model_fp: summary.embedding_model_fp,
        content_hash: None,
        deduplicate: false,
    };
    let write = Write::single(
        WriteId::from_request(request_id, identity.space()),
        identity.space(),
        phase,
    )
    .with_namespace(namespace)
    .with_request_hash(digest);
    let intent = SpaceEncodeIntent::new(identity, ctx.stores().catalog(), request_id, write)
        .map_err(unavailable)?;
    let binding = ctx.binding();
    let keys = ctx.custody().write(|keystore, ring| {
        PayloadKeys::admit(
            &mut GenerationRootKeys::new(identity, keystore, ring)?,
            binding,
            subject,
        )
    });
    let keys = match keys {
        Ok(keys) => keys,
        Err(CustodyError::Uncertain(error)) => {
            tracing::error!(error = %error, "space payload custody publication needs reconciliation");
            return Err(StageError::Faulted(WriteFault::new(request_id, None)));
        }
        Err(error) => return Err(custody_refusal(error).into()),
    };
    let payload = space_encode_to_wal_payload(&intent, &keys).map_err(unavailable)?;
    Ok(SealedMemory {
        payload,
        keys,
        lexical: LexicalChange::of_write(intent.write()),
    })
}

/// A settle-only step's request id: unique to its generation, staging time
/// and memories.
fn settle_request_id(
    identity: SpaceIdentity,
    at_unix_nanos: u64,
    memories: &[MemoryId],
) -> RequestId {
    let mut hasher = blake3::Hasher::new();
    hasher.update(SETTLE_DOMAIN);
    hasher.update(identity.namespace().as_bytes());
    hasher.update(identity.space().0.as_bytes());
    hasher.update(identity.generation().as_bytes());
    hasher.update(&at_unix_nanos.to_le_bytes());
    for memory in memories {
        hasher.update(&memory.to_be_bytes());
    }
    let mut id = [0; 16];
    id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    RequestId::from(id)
}

/// The consolidated memory's request digest over its request, sources and
/// text.
fn memory_digest(request_id: RequestId, sources: &[MemoryId], text: &str) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DIGEST_DOMAIN);
    hasher.update(request_id.0.as_bytes());
    for source in sources {
        hasher.update(&source.to_be_bytes());
    }
    hasher.update(text.as_bytes());
    *hasher.finalize().as_bytes()
}

fn invalid(error: impl std::fmt::Display) -> OpError {
    OpError::InvalidRequest(format!("consolidation: {error}"))
}
