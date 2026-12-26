//! Erasing one subject from one space's generation, as a write of the
//! space's lane.
//!
//! The erasure is refused whole while any legal hold covers the subject in
//! the space or the generation has incompatible relation attribution indexes.
//! Once admitted, one `SpaceSubjectErase` record is synced, and once it
//! is synced the erasure completes: the subject's payload key in the
//! generation and every row-key wrapping beneath it are destroyed with signed
//! records first. The live generation evicts the subject's cached key ring,
//! decoded IVF chunks and resident tails. Then the subject's memories are
//! hard-forgotten and its mentions, attributions and derived edges removed
//! in steps of at most [`MAX_SPACE_SUBJECT_ERASE_LIMIT`] memories, each step
//! its own transaction. Each transaction checkpoints the next step for
//! replay. The last step clears the checkpoint and advances the generation
//! past the record.
//!
//! No other subject, space or generation is touched, and the knowledge-base
//! subject is refused.

use std::sync::Arc;
use std::time::Instant;

use brain_core::{EntityId, NamespaceId, RequestId, SpaceId, SubjectId};
use brain_crypto::{Destroyed, GenerationBindingId, LogSigner};
use brain_metadata::erasure_receipt::ErasureCounts;
use brain_metadata::legal_hold::legal_holds_covering_in_write;
use brain_metadata::tables::entity_mention::open_relation_attribution_indexes;
use brain_metadata::{
    GenerationRootKeys, GenerationSubjectErased, LiveStoreReport, MetadataDb, RowScope,
    SpaceSubjectErasureError, SubjectSweep, SubjectSweepLimit,
};
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::writer::WalSinkError;
use brain_ops::OpError;
use brain_planner::executor::ResidentSpaceRecordsError;
use brain_planner::executor::{KeyDomain, VectorBudget};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{SpaceSubjectErasePayload, MAX_SPACE_SUBJECT_ERASE_LIMIT};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;

use super::custody::{CustodyError, CustodyOpenError, NamespaceCustody};
use super::registry::{JobClass, SlotKey};
use super::writes::{
    apply_failed, unresolved, Effect, LaneCtx, LaneReply, SlotJob, SlotWrite, Stage, StageError,
};
use super::{now_unix_nanos, unavailable, KeystoreKeySources, SpaceOperations};
use crate::erasure_access::DestructionSigner as _;

/// What erasing a subject from one space answered, once per erasure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "one outcome per erasure request, moved once across the shard channel"
)]
pub enum SpaceSubjectEraseOutcome {
    /// The namespace or the space is not held here.
    NotFound,
    Erased(SpaceSubjectErasure),
}

/// One key an erasure destroyed, as a receipt cites it: the key and the
/// place of its signed record in the destruction log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyDestruction {
    key_id: [u8; 32],
    seq: u64,
}

impl KeyDestruction {
    fn of(destroyed: &Destroyed) -> Self {
        Self {
            key_id: *destroyed.key_id.as_bytes(),
            seq: destroyed.tombstone.seq,
        }
    }

    /// The destroyed key's id.
    #[must_use]
    pub fn key_id(&self) -> [u8; 32] {
        self.key_id
    }

    /// The destruction record's position in the destruction log.
    #[must_use]
    pub fn seq(&self) -> u64 {
        self.seq
    }
}

/// What one subject erasure did to one generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceSubjectErasure {
    identity: SpaceIdentity,
    key_was_live: bool,
    wrappings: u64,
    memories: u64,
    edges_unlinked: u64,
    /// The subject's payload key in the generation. A repeat cites the
    /// record of the destruction that already happened.
    data_key: KeyDestruction,
    counts: ErasureCounts,
    steps: u32,
    erase_ms: u64,
}

impl SpaceSubjectErasure {
    /// The generation the subject was erased from.
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    /// False when the subject's key in the generation was already destroyed,
    /// or never held.
    #[must_use]
    pub fn key_was_live(&self) -> bool {
        self.key_was_live
    }

    /// Row-key wrappings beneath the subject's key this erasure destroyed.
    #[must_use]
    pub fn wrappings(&self) -> u64 {
        self.wrappings
    }

    /// The subject's memories this erasure hard-forgot.
    #[must_use]
    pub fn memories(&self) -> u64 {
        self.memories
    }

    /// Derived edges removed with those memories.
    #[must_use]
    pub fn edges_unlinked(&self) -> u64 {
        self.edges_unlinked
    }

    /// The subject's mentions removed from the generation's graph.
    #[must_use]
    pub fn mentions_removed(&self) -> u64 {
        self.counts.mentions_removed
    }

    /// Entities left with no recoverable mention.
    #[must_use]
    pub fn entities_orphaned(&self) -> u64 {
        self.counts.entity_rows_orphaned
    }

    /// The destruction of the subject's payload key in the generation, the
    /// record every wrapping beneath it and every swept row is licensed by.
    #[must_use]
    pub fn data_key(&self) -> KeyDestruction {
        self.data_key
    }

    /// The erasure's receipt counts: the payload key if it was live and every
    /// wrapping destroyed beneath it, and what every sweep step removed,
    /// unnamed or dropped.
    #[must_use]
    pub fn counts(&self) -> ErasureCounts {
        self.counts
    }

    /// Sweep steps, each one transaction of the generation.
    #[must_use]
    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// The erasure as an operator's evidence: one INFO line per erasure.
    fn log(&self) {
        tracing::info!(
            generation = %self.identity.generation(),
            key_was_live = self.key_was_live,
            wrappings = self.wrappings,
            memories = self.memories,
            edges_unlinked = self.edges_unlinked,
            keys_destroyed = self.counts.keys_destroyed,
            mentions_removed = self.counts.mentions_removed,
            entities_orphaned = self.counts.entity_rows_orphaned,
            steps = self.steps,
            erase_ms = self.erase_ms,
            "space subject erased"
        );
    }
}

/// An erasure of one subject from the space's generation.
pub struct SubjectEraseWrite {
    subject: SubjectId,
    request_id: RequestId,
    sources: Arc<KeystoreKeySources>,
    vector_budget: Arc<VectorBudget>,
}

/// A staged erasure waiting for its record's disposition, with the signer
/// its destruction records are signed by.
pub struct PendingSubjectErase {
    payload: SpaceSubjectErasePayload,
    signer: LogSigner,
    vector_budget: Arc<VectorBudget>,
}

impl SlotJob for SubjectEraseWrite {
    type Output = SpaceSubjectErasure;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::SubjectErase(self, reply)
    }
}

impl SpaceOperations {
    /// Erase `subject` from the space `(namespace, space)` names, behind every
    /// write its lane already holds.
    ///
    /// Refused with `Conflict`, changing nothing, while a legal hold covers
    /// the space or the subject in it. The knowledge-base subject and a nil
    /// request id are refused. A repeat erases nothing more and answers with
    /// `key_was_live` false.
    pub async fn erase_space_subject(
        self: Arc<Self>,
        namespace: NamespaceId,
        space: SpaceId,
        subject: SubjectId,
        request_id: RequestId,
    ) -> Result<SpaceSubjectEraseOutcome, OpError> {
        let started = Instant::now();
        match self
            .sweep_space_subject(namespace, space, subject, request_id)
            .await?
        {
            SpaceSubjectEraseOutcome::Erased(mut erasure) => {
                let key = SlotKey::new(namespace, space)?;
                self.retire_disk_ivf_erasure(key, erasure.identity())
                    .await?;
                erasure.erase_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                erasure.log();
                Ok(SpaceSubjectEraseOutcome::Erased(erasure))
            }
            SpaceSubjectEraseOutcome::NotFound => Ok(SpaceSubjectEraseOutcome::NotFound),
        }
    }

    /// Apply the WAL sweep. The operator reply also waits for IVF retirement.
    pub async fn sweep_space_subject(
        self: &Arc<Self>,
        namespace: NamespaceId,
        space: SpaceId,
        subject: SubjectId,
        request_id: RequestId,
    ) -> Result<SpaceSubjectEraseOutcome, OpError> {
        if subject.is_knowledge_base() {
            return Err(OpError::InvalidRequest(
                "the knowledge-base subject is outside every erasure".into(),
            ));
        }
        if request_id.0.is_nil() {
            return Err(OpError::InvalidRequest(
                "a subject erasure needs a request id".into(),
            ));
        }
        let sources = self
            .registry
            .custody()
            .sources()
            .cloned()
            .ok_or_else(|| unavailable("no key custody holds destruction records"))?;
        let key = SlotKey::new(namespace, space)?;
        let job = SubjectEraseWrite {
            subject,
            request_id,
            sources,
            vector_budget: Arc::clone(&self.vector_budget),
        };
        match self.submit(key, job, JobClass::Foreground, None).await {
            Ok(erasure) => Ok(SpaceSubjectEraseOutcome::Erased(erasure)),
            Err(OpError::NotFound { what: "space", .. }) => Ok(SpaceSubjectEraseOutcome::NotFound),
            Err(refusal) => Err(refusal),
        }
    }
}

impl SubjectEraseWrite {
    /// Check legal holds and generation attribution before yielding the erasure record.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<SpaceSubjectErasure, PendingSubjectErase> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<SpaceSubjectErasure, PendingSubjectErase>, StageError> {
        let identity = ctx.identity();
        let scope = RowScope::new(ctx.namespace(), identity.space());
        let holds = {
            let control = ctx.stores().get(ctx.namespace()).map_err(unavailable)?;
            let txn = control.write_txn().map_err(unavailable)?;
            legal_holds_covering_in_write(&txn, scope, self.subject).map_err(unavailable)?
        };
        if !holds.is_empty() {
            return Err(
                OpError::Conflict("the subject is under legal hold in this space".into()).into(),
            );
        }
        ctx.records()
            .commit_with_records(ctx.placement(), unavailable, |_, txn| {
                open_relation_attribution_indexes(&txn).map_err(unavailable)?;
                Ok::<(), OpError>(())
            })?;
        let payload = SpaceSubjectErasePayload::new(
            identity,
            ctx.namespace(),
            self.subject,
            self.request_id,
            now_unix_nanos()?,
            MAX_SPACE_SUBJECT_ERASE_LIMIT,
        )
        .map_err(|invalid| OpError::InvalidRequest(format!("subject erasure: {invalid}")))?;
        let signer = self.sources.signer().map_err(unavailable)?;
        // The sweep queues a renamed entity whose vector it drops for a new
        // vector; the space is marked before the record reaches the WAL.
        ctx.mark_entity_vectors()?;
        Ok(Stage::Append {
            record: payload.wal_record(),
            pending: PendingSubjectErase {
                payload,
                signer,
                vector_budget: self.vector_budget,
            },
        })
    }
}

impl PendingSubjectErase {
    /// Complete the erasure at its synced LSN. An unresolved append, or any
    /// part that fails once the record synced, faults the space until replay
    /// completes the erasure. A completed erasure leaves no resident term count
    /// derived from the erased subject. The write lane requests a new summary
    /// from the post-erasure store.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<SpaceSubjectErasure, OpError>) {
        let request_id = self.payload.request_id();
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space subject erase", request_id, error),
        };
        let mut erased = Vec::new();
        let sweep = SubjectErasure::new(&self.payload, &self.signer, lsn).run_with_eviction(
            ctx,
            |memories| erased.extend_from_slice(memories),
            |identity, subject| {
                let domain = KeyDomain::Subject(subject);
                self.vector_budget.forget_domain(identity, domain);
                ctx.vectors().disk_ivf().forget_tail_domain(domain);
            },
        );
        match sweep {
            Ok(erasure) => {
                ctx.records().discard_term_summary("erasure");
                let space = erasure.identity.space();
                let lexical = erased
                    .into_iter()
                    .map(|id| LexicalChange::MemoryForgotten {
                        id,
                        space,
                        hard: true,
                    })
                    .collect();
                (Effect::Applied { lsn, lexical }, Ok(erasure))
            }
            Err(cause) => {
                tracing::warn!(wal_lsn = lsn.raw(), step = cause.step(), error = %cause, "synced space subject erasure needs replay");
                match cause {
                    SubjectEraseError::Destroy(CustodyError::Lost(lost))
                    | SubjectEraseError::Sweep(CustodyError::Lost(lost)) => {
                        let (effect, _) = apply_failed::<SpaceSubjectErasure>(request_id, lsn);
                        (effect, Err(CustodyOpenError::Keystore(lost).into()))
                    }
                    _ => apply_failed(request_id, lsn),
                }
            }
        }
    }
}

/// The generation one subject erasure runs against: the live space's lane
/// or a startup replay's open generation.
pub trait ErasedGeneration {
    /// The custody of the generation's namespace.
    fn custody(&self) -> &NamespaceCustody;
    /// The generation's root binding.
    fn binding(&self) -> GenerationBindingId;
    /// The local namespace that owns the generation.
    fn namespace(&self) -> NamespaceId;
    /// Drops every ring of `subject` the generation's readers hold.
    fn forget_subject(&self, subject: SubjectId);
    /// Drops `dropped`, entities whose stored vectors a committed step of
    /// generation `identity` dropped, from the generation's warm entity
    /// index. A generation without a warm entity index has none to drop.
    fn forget_entity_vectors(&self, _identity: SpaceIdentity, _dropped: &[EntityId]) {}
    /// Hands `step` the generation's records and a write transaction of them
    /// once the generation is proven to own its placement. `step` commits it;
    /// dropping it writes nothing.
    fn commit_step(
        &self,
        step: impl FnOnce(
            &MetadataDb,
            brain_metadata::StatementWriteTransaction,
        ) -> Result<SubjectSweep, SubjectEraseError>,
    ) -> Result<SubjectSweep, SubjectEraseError>;
}

impl ErasedGeneration for LaneCtx<'_> {
    fn custody(&self) -> &NamespaceCustody {
        LaneCtx::custody(self)
    }

    fn binding(&self) -> GenerationBindingId {
        LaneCtx::binding(self)
    }

    fn namespace(&self) -> NamespaceId {
        LaneCtx::namespace(self)
    }

    fn forget_subject(&self, subject: SubjectId) {
        self.keys().forget_subject(subject);
    }

    fn forget_entity_vectors(&self, identity: SpaceIdentity, dropped: &[EntityId]) {
        if dropped.is_empty() {
            return;
        }
        if let Err(error) = self.vectors().forget_entities(identity, dropped) {
            tracing::warn!(error = %error, "erased entity vectors were not dropped from their generation's warm index");
        }
    }

    fn commit_step(
        &self,
        step: impl FnOnce(
            &MetadataDb,
            brain_metadata::StatementWriteTransaction,
        ) -> Result<SubjectSweep, SubjectEraseError>,
    ) -> Result<SubjectSweep, SubjectEraseError> {
        self.records()
            .commit_with_records(self.placement(), SubjectEraseError::Records, step)
    }
}

/// One synced `SpaceSubjectErase` record carried out against its generation:
/// the subject's payload key and every wrapping beneath it are destroyed,
/// its resident key ring is cleared, and its rows are swept in steps of at
/// most the record's limit. Every part repeats to the same end state.
pub struct SubjectErasure<'a> {
    payload: &'a SpaceSubjectErasePayload,
    signer: &'a LogSigner,
    lsn: Lsn,
}

impl<'a> SubjectErasure<'a> {
    /// The erasure `payload` records, synced at `lsn`, its destruction
    /// records signed by `signer`.
    #[must_use]
    pub fn new(payload: &'a SpaceSubjectErasePayload, signer: &'a LogSigner, lsn: Lsn) -> Self {
        Self {
            payload,
            signer,
            lsn,
        }
    }

    /// Destroy the subject's keys, clear its cached ring and sweep its rows.
    pub fn run(
        &self,
        generation: &impl ErasedGeneration,
    ) -> Result<SpaceSubjectErasure, SubjectEraseError> {
        self.run_with_eviction(generation, |_| {}, |_, _| {})
    }

    fn run_with_eviction(
        &self,
        generation: &impl ErasedGeneration,
        mut forgot: impl FnMut(&[brain_core::MemoryId]),
        evict: impl FnOnce(SpaceIdentity, SubjectId),
    ) -> Result<SpaceSubjectErasure, SubjectEraseError> {
        let identity = self.payload.identity();
        let subject = self.payload.subject();
        let binding = generation.binding();
        let at_unix_ms = self.payload.at_unix_nanos() / 1_000_000;
        let destroyed = generation
            .custody()
            .write(|keystore, ring| {
                GenerationRootKeys::new(identity, keystore, ring)?.destroy_subject_payload(
                    self.signer,
                    binding,
                    subject,
                    at_unix_ms,
                )
            })
            .map_err(SubjectEraseError::Destroy)?;
        generation.forget_subject(subject);
        let licence = GenerationSubjectErased::new(identity, subject, destroyed.data_key())
            .map_err(SubjectEraseError::Licence)?;
        evict(identity, subject);
        let limit = SubjectSweepLimit::new(usize::from(self.payload.limit()))
            .map_err(SubjectEraseError::Licence)?;
        let wrappings = u64::try_from(destroyed.wrappings()).unwrap_or(u64::MAX);
        let mut erasure = SpaceSubjectErasure {
            identity,
            key_was_live: destroyed.key_was_live(),
            wrappings,
            memories: 0,
            edges_unlinked: 0,
            data_key: KeyDestruction::of(destroyed.data_key()),
            counts: ErasureCounts {
                keys_destroyed: u64::from(destroyed.key_was_live()).saturating_add(wrappings),
                ..ErasureCounts::default()
            },
            steps: 0,
            erase_ms: 0,
        };
        loop {
            let swept = self.sweep_step(generation, &licence, limit)?;
            let step = swept.step();
            erasure.steps += 1;
            erasure.memories += step.memories().len() as u64;
            erasure.edges_unlinked += step.edges_unlinked() as u64;
            forgot(step.memories());
            generation.forget_entity_vectors(identity, step.entity_vectors_dropped());
            if let Some(live) = step.live_store() {
                absorb(&mut erasure.counts, live);
            }
            tracing::debug!(
                step = erasure.steps,
                memories = step.memories().len(),
                edges_unlinked = step.edges_unlinked(),
                "space subject sweep step committed"
            );
            if matches!(swept, SubjectSweep::Done(_)) {
                break;
            }
        }
        generation.forget_subject(subject);
        Ok(erasure)
    }

    /// One sweep step in its own transaction of the generation, holding the
    /// namespace custody only for the step. The step that finds no more of
    /// the subject's memories also advances the generation past the record.
    fn sweep_step(
        &self,
        generation: &impl ErasedGeneration,
        licence: &GenerationSubjectErased,
        limit: SubjectSweepLimit,
    ) -> Result<SubjectSweep, SubjectEraseError> {
        let identity = licence.identity();
        let binding = generation.binding();
        let namespace = generation.namespace();
        let lsn = self.lsn;
        generation
            .custody()
            .write(|keystore, ring| {
                let root = GenerationRootKeys::new(identity, keystore, ring)?;
                Ok(generation.commit_step(|records, txn| {
                    let swept = licence
                        .sweep_record_step(records, &txn, &root, binding, namespace, limit, lsn)
                        .map_err(SubjectEraseError::Rows)?;
                    txn.commit()
                        .map_err(|error| SubjectEraseError::Store(error.into()))?;
                    Ok(swept)
                }))
            })
            .map_err(SubjectEraseError::Sweep)?
    }
}

/// Add one sweep step's live-store report to the erasure's counts.
fn absorb(counts: &mut ErasureCounts, live: &LiveStoreReport) {
    counts.mentions_removed += live.entity.mentions_removed as u64;
    counts.relation_rows_removed += live.entity.relations_removed as u64;
    counts.entity_rows_orphaned += live.entity.orphaned.len() as u64;
    counts.relation_rows_unattributed += live.rows_unattributed as u64;
    counts.memory_rows_unnamed += live.memories_unnamed as u64;
    counts.statement_rows_unnamed += live.statements_unnamed as u64;
    counts.properties_dropped += live.properties_dropped as u64;
    counts.citations_dropped += live.citations_dropped as u64;
    counts.dedup_entries_dropped += live.dedup_entries_dropped as u64;
    counts.aids_dropped += live.aids_dropped as u64;
}

/// Why a synced erasure did not complete.
#[derive(Debug, thiserror::Error)]
pub enum SubjectEraseError {
    #[error("destroying the subject's keys: {0}")]
    Destroy(CustodyError),
    #[error("destruction licence: {0}")]
    Licence(SpaceSubjectErasureError),
    #[error("sweep custody: {0}")]
    Sweep(CustodyError),
    #[error("generation records: {0}")]
    Records(ResidentSpaceRecordsError),
    #[error("generation ownership: {0}")]
    Owner(MetadataSinkError),
    #[error("subject rows: {0}")]
    Rows(SpaceSubjectErasureError),
    #[error("generation store: {0}")]
    Store(redb::Error),
}

impl SubjectEraseError {
    /// The part of the erasure that failed: `destroy_keys` or `sweep`.
    #[must_use]
    pub fn step(&self) -> &'static str {
        match self {
            Self::Destroy(_) | Self::Licence(_) => "destroy_keys",
            Self::Sweep(_) | Self::Records(_) | Self::Owner(_) | Self::Rows(_) | Self::Store(_) => {
                "sweep"
            }
        }
    }
}
