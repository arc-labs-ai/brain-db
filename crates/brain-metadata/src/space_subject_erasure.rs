//! Erasing one subject from one space generation's records, in bounded steps.
//!
//! The subject's payload key in the generation is destroyed first, and a
//! [`GenerationSubjectErased`] carries that destruction record: it is the only
//! licence a step accepts, and a step runs only while custody also cites the
//! destruction of that key. Each step hard-forgets up to its limit of the
//! subject's memories, at the time the destruction was recorded: each memory
//! leaves the active set, the timeline, the session index, the dedup
//! fingerprints and the lexical postings, loses its text, artifacts and
//! vector pointer, and takes its FORGET cascade, which journals no undo and
//! discards the undo a soft FORGET left. Its derived edges and link-queue row
//! are removed, and the row's subject and content hash are overwritten, as
//! subject erasure phase 1 overwrites them.
//!
//! Once no memory names the subject, a step spends what is left of its limit
//! on the live-store half of phase 1 over the generation (relation
//! attributions, mentions, dedup entries, memory rows and statements, with
//! citation records and retrieval aids), and drops the entity vectors the
//! erasure left unreadable: every vector of an orphaned entity, and the
//! vector of a renamed entity sealed under the subject's key, which is
//! queued again for the name it kept. A step that leaves any of the subject's
//! rows answers [`SubjectSweep::More`]; the step that leaves none answers
//! [`SubjectSweep::Done`], and a step after that changes nothing.
//!
//! A step selects from the state it runs against, so a replayed step selects
//! the same rows as the live one and writes the same rows. A memory row keeps
//! its place and its session.
//!
//! The generation's tenant rows, sealed under the space payload key, name no
//! subject: no step selects them, and the knowledge-base subject is refused.

use crate::StatementWriteTransaction;
use std::num::NonZeroUsize;

use brain_core::{EntityId, MemoryId, NamespaceId, RequestId};
use brain_crypto::{Destroyed, GenerationBindingId, WriteOnceReplica};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::cascade::CascadeHistory;
use crate::db::MetadataDb;
use crate::entity::erasure::{
    subject_erase_live_store_step, LiveStoreReport, LiveStoreSweep, Phase1Error,
};
use crate::generation_keys::{GenerationKeyError, GenerationKeyScope, GenerationRootKeys};
use crate::recovery::memory::cascade_space_forget;
use crate::space_entity_vectors::{drop_erased_subject_entity_vectors, SpaceEntityVectorsError};
use crate::space_history::{append_history_at, HistoryStoreError};
use crate::space_link::{unlink_derived_memory_edges, SpaceLinkError};
use crate::tables::edge::ScopedEdgeWriter;
use crate::tables::entity_mention::{SubjectDataKeys, SubjectId, SubjectKeyState};
use crate::tables::memory::{MemoryVersion, MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE};
use crate::tables::memory_ivf_list::{
    advance_erasure_epoch, checkpoint_erasure_lists, clear_erasure_lists_through,
    erasure_epoch_for_write, MemoryIvfListError,
};
use crate::tables::next_lsn::NEXT_LSN_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::vector_pointer::{mark_reclaim_identity_changed, VectorPointerOpError};

const NEXT_ERASURE_STEP: TableDefinition<u64, u32> =
    TableDefinition::new("__space_subject_erasure_next_step");

const IVF_ERASURE_RETIRED: TableDefinition<(), u64> =
    TableDefinition::new("__space_subject_erasure_ivf_retired");

/// The most memories one step withdraws.
pub const MAX_SUBJECT_SWEEP_MEMORIES: usize = 1024;

#[derive(Debug, thiserror::Error)]
pub enum SpaceSubjectErasureError {
    #[error("the knowledge-base subject is outside every erasure")]
    KnowledgeBaseSubject,
    #[error("a subject sweep step takes 1 to {MAX_SUBJECT_SWEEP_MEMORIES} memories, not {0}")]
    Limit(usize),
    #[error("the destruction record names another key than the subject's payload key in this generation")]
    ForeignDestruction,
    #[error("the generation keys belong to another generation than the erasure")]
    ForeignGeneration,
    #[error("the subject's payload key in this generation still opens")]
    KeyStillLive,
    #[error("custody cites no destruction of the subject's payload key in this generation")]
    NoDestructionRecord,
    #[error("generation keys: {0}")]
    Keys(#[from] GenerationKeyError),
    #[error("derived edges: {0}")]
    Link(#[from] SpaceLinkError),
    #[error("hard forget: {0}")]
    Forget(#[from] MetadataSinkError),
    #[error("history for memory {id:032x}: {source}", id = .memory.raw())]
    History {
        memory: MemoryId,
        source: HistoryStoreError,
    },
    #[error("live store: {0}")]
    LiveStore(#[from] Phase1Error),
    #[error("subject erasure record {lsn} needs more than 65536 sweep steps")]
    Steps { lsn: Lsn },
    #[error("subject erasure publication: {0}")]
    Publication(#[source] redb::StorageError),
    #[error("subject erasure progress: {0}")]
    Progress(#[source] redb::Error),
    #[error("disk IVF erasure checkpoint: {0}")]
    IvfCheckpoint(#[from] MemoryIvfListError),
    #[error("retired erasure epoch {retired} is ahead of the sweep epoch {current}")]
    RetirementAhead { retired: u64, current: u64 },
    #[error("memory rows: {0}")]
    Store(#[from] redb::Error),
    #[error("vector reclaim watch: {0}")]
    Reclaim(#[from] VectorPointerOpError),
    #[error("entity vectors: {0}")]
    EntityVectors(#[from] SpaceEntityVectorsError),
}

/// How many memories one step withdraws, 1 to [`MAX_SUBJECT_SWEEP_MEMORIES`];
/// a step changes at most as many memories and live-store rows together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubjectSweepLimit(usize);

impl SubjectSweepLimit {
    pub fn new(memories: usize) -> Result<Self, SpaceSubjectErasureError> {
        if (1..=MAX_SUBJECT_SWEEP_MEMORIES).contains(&memories) {
            Ok(Self(memories))
        } else {
            Err(SpaceSubjectErasureError::Limit(memories))
        }
    }

    #[must_use]
    pub fn get(self) -> usize {
        self.0
    }
}

/// One subject's payload key in one generation, proven destroyed by its
/// destruction record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenerationSubjectErased {
    identity: SpaceIdentity,
    subject: SubjectId,
    erased_at_unix_nanos: u64,
}

impl GenerationSubjectErased {
    /// The latest sweep epoch with durable IVF file retirement.
    pub fn ivf_retired_epoch(txn: &ReadTransaction) -> Result<u64, SpaceSubjectErasureError> {
        let table = match txn.open_table(IVF_ERASURE_RETIRED) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(0),
            Err(error) => return Err(SpaceSubjectErasureError::Progress(error.into())),
        };
        let retired = table
            .get(())
            .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?;
        Ok(retired.map_or(0, |value| value.value()))
    }

    /// Complete retirement after the manifest and segment directories are
    /// synced. The sweep WAL cursor advances independently.
    pub fn record_ivf_retirement(
        txn: &WriteTransaction,
        epoch: u64,
    ) -> Result<(), SpaceSubjectErasureError> {
        let current = erasure_epoch_for_write(txn)?;
        if epoch > current {
            return Err(SpaceSubjectErasureError::RetirementAhead {
                retired: epoch,
                current,
            });
        }
        let mut retired = txn
            .open_table(IVF_ERASURE_RETIRED)
            .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?;
        let previous = retired
            .get(())
            .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?
            .map_or(0, |value| value.value());
        if epoch > previous {
            clear_erasure_lists_through(txn, epoch)?;
            retired
                .insert((), epoch)
                .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?;
        }
        Ok(())
    }

    /// Accepts `data_key` only when it names `subject`'s payload key in
    /// `identity`'s generation.
    pub fn new(
        identity: SpaceIdentity,
        subject: SubjectId,
        data_key: &Destroyed,
    ) -> Result<Self, SpaceSubjectErasureError> {
        if subject.is_knowledge_base() {
            return Err(SpaceSubjectErasureError::KnowledgeBaseSubject);
        }
        if data_key.key_id != GenerationKeyScope::new(identity)?.subject_data_key(subject) {
            return Err(SpaceSubjectErasureError::ForeignDestruction);
        }
        Ok(Self {
            identity,
            subject,
            erased_at_unix_nanos: data_key
                .tombstone
                .recorded_at_unix_ms
                .saturating_mul(1_000_000),
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn subject(&self) -> SubjectId {
        self.subject
    }

    /// Sweeps the next step of this WAL record and checkpoints its progress
    /// in the same transaction as its rows and history. The first step
    /// fences disk IVF publications. The final step clears the checkpoint
    /// and advances the WAL cursor in that transaction.
    #[allow(clippy::too_many_arguments)]
    pub fn sweep_record_step<R: WriteOnceReplica>(
        &self,
        records: &MetadataDb,
        txn: &StatementWriteTransaction,
        root: &GenerationRootKeys<'_, R>,
        binding: GenerationBindingId,
        namespace: NamespaceId,
        limit: SubjectSweepLimit,
        lsn: Lsn,
    ) -> Result<SubjectSweep, SpaceSubjectErasureError> {
        let mut wal_cursor = txn
            .open_table(NEXT_LSN_TABLE)
            .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?;
        let next_lsn = wal_cursor
            .get(())
            .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?
            .map_or(0, |value| value.value());
        if next_lsn > lsn.raw() {
            return Ok(SubjectSweep::Done(SubjectSweepStep::default()));
        }
        let mut progress = txn
            .open_table(NEXT_ERASURE_STEP)
            .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?;
        let next = progress
            .get(lsn.raw())
            .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?
            .map_or(0, |value| value.value());
        if next == 0 {
            advance_erasure_epoch(txn)?;
        }
        let ordinal = u16::try_from(next).map_err(|_| SpaceSubjectErasureError::Steps { lsn })?;
        let keys = root.entity_keys(binding)?;
        let scope = RowScope::new(namespace, self.identity.space());
        let swept =
            txn.with_graph_versions(scope, SpaceSubjectErasureError::Publication, |txn| {
                space_subject_sweep(
                    records,
                    txn,
                    root,
                    binding,
                    self,
                    namespace,
                    limit,
                    (lsn, ordinal),
                )
            })?;
        txn.stage_statement_publication(
            scope,
            lsn,
            u32::from(ordinal),
            self.erased_at_unix_nanos,
            Some(&keys),
        )
        .map_err(SpaceSubjectErasureError::Publication)?;
        match &swept {
            SubjectSweep::More(_) => {
                progress
                    .insert(lsn.raw(), next + 1)
                    .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?;
            }
            SubjectSweep::Done(_) => {
                progress
                    .remove(lsn.raw())
                    .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?;
                wal_cursor
                    .insert((), lsn.raw().saturating_add(1))
                    .map_err(|error| SpaceSubjectErasureError::Progress(error.into()))?;
            }
        }
        Ok(swept)
    }

    /// When the destruction was recorded: the forget time of every memory
    /// the sweep removes.
    #[must_use]
    pub fn erased_at_unix_nanos(&self) -> u64 {
        self.erased_at_unix_nanos
    }
}

/// What one step changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SubjectSweepStep {
    memories: Vec<MemoryId>,
    edges_unlinked: usize,
    dequeued: usize,
    live_store: Option<LiveStoreReport>,
    entity_vectors_dropped: Vec<EntityId>,
}

impl SubjectSweepStep {
    /// The memories this step hard-forgot and unnamed, in memory-id order.
    #[must_use]
    pub fn memories(&self) -> &[MemoryId] {
        &self.memories
    }
    /// Derived edge rows removed with those memories.
    #[must_use]
    pub fn edges_unlinked(&self) -> usize {
        self.edges_unlinked
    }
    /// Those memories that were waiting to be linked.
    #[must_use]
    pub fn dequeued(&self) -> usize {
        self.dequeued
    }
    /// What this step's part of the live-store half of phase 1 did, present
    /// on each step that found no more of the subject's memories.
    #[must_use]
    pub fn live_store(&self) -> Option<&LiveStoreReport> {
        self.live_store.as_ref()
    }
    /// Entities whose stored vector this step dropped; a warm entity index
    /// of the generation drops them too.
    #[must_use]
    pub fn entity_vectors_dropped(&self) -> &[EntityId] {
        &self.entity_vectors_dropped
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubjectSweep {
    /// More of the subject's rows remain for another step.
    More(SubjectSweepStep),
    /// The subject is gone from the generation's live store.
    Done(SubjectSweepStep),
}

impl SubjectSweep {
    #[must_use]
    pub fn step(&self) -> &SubjectSweepStep {
        match self {
            Self::More(step) | Self::Done(step) => step,
        }
    }
}

/// Runs one step of `erased`'s sweep in `txn`, a write transaction of
/// `records`, the generation's records. `root` and `binding` must name the
/// erased generation's live root, and the subject's payload key must no
/// longer open under it. The caller commits `txn`; a refusal leaves it for
/// the caller to drop. History uses the erasure record's LSN and the step's
/// zero-based ordinal.
#[allow(clippy::too_many_arguments)]
pub fn space_subject_sweep<R: WriteOnceReplica>(
    records: &MetadataDb,
    txn: &StatementWriteTransaction,
    root: &GenerationRootKeys<'_, R>,
    binding: GenerationBindingId,
    erased: &GenerationSubjectErased,
    namespace: NamespaceId,
    limit: SubjectSweepLimit,
    position: (Lsn, u16),
) -> Result<SubjectSweep, SpaceSubjectErasureError> {
    if root.scope().identity() != erased.identity {
        return Err(SpaceSubjectErasureError::ForeignGeneration);
    }
    let keys = root.entity_keys(binding)?;
    match keys.subject_key_state(erased.subject) {
        SubjectKeyState::Erased => {}
        SubjectKeyState::Live => return Err(SpaceSubjectErasureError::KeyStillLive),
        SubjectKeyState::Unknown => return Err(SpaceSubjectErasureError::NoDestructionRecord),
    }
    let scope = RowScope::new(namespace, erased.identity.space());
    let mut named = named_memories(txn, scope, erased.subject, limit.get() + 1)?;
    let more = named.len() > limit.get();
    named.truncate(limit.get());

    let writer =
        ScopedEdgeWriter::new(txn, scope, erased.identity).map_err(SpaceLinkError::from)?;
    let unlinked = unlink_derived_memory_edges(txn, &writer, &named)?;
    checkpoint_erasure_lists(txn, &named)?;
    hard_forget(records, txn, erased, namespace, &named, position)?;
    unname(txn, scope, &named)?;
    let left = NonZeroUsize::new(limit.get() - named.len());
    let mut step = SubjectSweepStep {
        memories: named,
        edges_unlinked: unlinked.edges(),
        dequeued: unlinked.dequeued(),
        live_store: None,
        entity_vectors_dropped: Vec::new(),
    };
    let Some(left) = left.filter(|_| !more) else {
        return Ok(SubjectSweep::More(step));
    };
    let live = subject_erase_live_store_step(txn, None, &keys, scope, erased.subject, left)?;
    let report = live.report();
    step.entity_vectors_dropped = drop_erased_subject_entity_vectors(
        txn,
        scope,
        erased.subject,
        &report.entity.orphaned,
        &report.entity.renamed,
        erased.erased_at_unix_nanos,
    )?;
    Ok(match live {
        LiveStoreSweep::More(report) => {
            step.live_store = Some(report);
            SubjectSweep::More(step)
        }
        LiveStoreSweep::Done(report) => {
            step.live_store = Some(report);
            SubjectSweep::Done(step)
        }
    })
}

/// Up to `take` memories of `scope` still filed under `subject`, in memory-id
/// order.
fn named_memories(
    txn: &WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
    take: usize,
) -> Result<Vec<MemoryId>, redb::Error> {
    let members = txn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
    let rows = txn.open_table(MEMORIES_TABLE)?;
    let low = (scope.namespace_id, scope.space_id_bytes, [0u8; 16]);
    let high = (scope.namespace_id, scope.space_id_bytes, [0xFFu8; 16]);
    let mut out = Vec::with_capacity(take.min(MAX_SUBJECT_SWEEP_MEMORIES + 1));
    for entry in members.range(low..=high)? {
        let (key, _) = entry?;
        let id = key.value().2;
        let Some(row) = rows.get(&id)? else {
            continue;
        };
        if row.value().subject() == Some(subject) {
            out.push(MemoryId::from_be_bytes(id));
            if out.len() == take {
                break;
            }
        }
    }
    Ok(out)
}

/// Hard-forgets each memory with its FORGET cascade, at the erasure's time.
/// Each memory's state before the forget decides its cascade: an active one
/// is cascaded with no undo, a soft-forgotten one loses the undo its FORGET
/// left, and a hard-forgotten one changes no dependent row.
fn hard_forget(
    records: &MetadataDb,
    txn: &StatementWriteTransaction,
    erased: &GenerationSubjectErased,
    namespace: NamespaceId,
    memories: &[MemoryId],
    (lsn, step): (Lsn, u16),
) -> Result<(), SpaceSubjectErasureError> {
    let mut history = CascadeHistory::new();
    for memory in memories {
        let forget = ForgetPayload {
            memory_id: *memory,
            request_id: RequestId(uuid::Uuid::nil()),
            space_id: erased.identity.space(),
            namespace_id: namespace,
            mode: ForgetMode::Hard,
            reason: ForgetReason::ClientRequest,
        };
        let prior =
            records.forget_memory_in_txn(txn, lsn.raw(), erased.erased_at_unix_nanos, &forget)?;
        let cascade = cascade_space_forget(
            txn,
            &forget,
            lsn.raw(),
            prior,
            erased.erased_at_unix_nanos,
            records.forget_grace(),
        )?;
        for (affected, events) in cascade {
            let pending = history.entry(affected).or_default();
            let previous_len = pending.len();
            pending.extend(events);
            if affected == *memory && pending.len() > previous_len {
                // The cascade puts the memory's lifecycle event first.
                pending[..=previous_len].rotate_right(1);
            }
        }
    }
    for (memory, events) in history {
        append_history_at(
            txn,
            memory,
            erased.erased_at_unix_nanos,
            (lsn.raw(), u32::from(step)),
            &events,
            txn.history_retention(),
        )
        .map_err(|source| SpaceSubjectErasureError::History { memory, source })?;
    }
    Ok(())
}

/// Overwrites the subject and content hash of each memory row.
fn unname(
    txn: &WriteTransaction,
    scope: RowScope,
    memories: &[MemoryId],
) -> Result<(), SpaceSubjectErasureError> {
    if memories.is_empty() {
        return Ok(());
    }
    mark_reclaim_identity_changed(txn, scope)?;
    let mut rows = txn.open_table(MEMORIES_TABLE).map_err(redb::Error::from)?;
    for memory in memories {
        let key = memory.to_be_bytes();
        let row = rows
            .get(&key)
            .map_err(redb::Error::from)?
            .map(|row| row.value());
        let Some(mut row) = row else {
            continue;
        };
        MemoryVersion::erase(txn, scope, *memory).map_err(redb::Error::from)?;
        row.subject_bytes = None;
        row.content_hash = None;
        rows.insert(&key, &row).map_err(redb::Error::from)?;
    }
    Ok(())
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use brain_core::{EdgeKind, EdgeKindRef, EntityId, EntityType, NodeRef, SessionId, SpaceId};
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_storage::NamespaceUuid;

    use crate::space_session_index::refile_session_memory;
    use crate::tables::edge::{
        derived_by, list_memory_edges_from, list_memory_edges_to, origin, zero_disambiguator,
        EdgeData,
    };
    use crate::tables::fingerprint::{fingerprint_key, FingerprintEntry, FINGERPRINTS_TABLE};
    use crate::tables::forget_undo::{
        forget_undo_key, outcome, record_kind, ForgetUndoRecord, FORGET_UNDO_LOG_TABLE,
    };
    use crate::tables::memory::{
        space_timeline_key, MemoryMetadata, MEMORIES_BY_SPACE_TIMELINE_TABLE,
    };
    use crate::test_support::write_memory;
    use crate::{
        entity_embed_enqueue, entity_embed_queue_len, entity_get, entity_identity_get,
        entity_resolve_or_create, link_queue, link_queue_enqueue, session_memories_first_n,
        EntityKeys, MentionWrite,
    };

    type Custody = GenerationKeystore<Arc<MemoryReplica>>;

    const NAMESPACE: NamespaceId = NamespaceId(7);
    const ALICE: SubjectId = SubjectId::from_bytes([0x22; 16]);
    const BOB: SubjectId = SubjectId::from_bytes([0x23; 16]);
    const AT: u64 = 1_700_000_000_000_000_000;
    const DESTROYED_AT_MS: u64 = 1_700_000_100_000;

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([0x17; 16]),
        )
        .unwrap()
    }

    fn other_generation() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([0x18; 16]),
        )
        .unwrap()
    }

    fn scope() -> RowScope {
        RowScope::new(NAMESPACE, identity().space())
    }

    fn mem(slot: u64) -> MemoryId {
        MemoryId::pack(NAMESPACE.raw(), slot, 1)
    }

    /// One generation: its custody with a live root, payload keys for Alice,
    /// Bob and the space, and its records file.
    struct Generation {
        _dir: tempfile::TempDir,
        ring: KeyRing,
        signer: LogSigner,
        custody: Custody,
        binding: GenerationBindingId,
        db: MetadataDb,
    }

    impl Generation {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            let signer = LogSigner::generate().unwrap();
            let mut custody = GenerationKeystore::create(
                &dir.path().join("custody"),
                Arc::new(MemoryReplica::new()),
                signer.verifier(),
            )
            .unwrap();
            let binding = {
                let mut root = GenerationRootKeys::new(identity(), &mut custody, &ring).unwrap();
                let binding = root.mint_root().unwrap().binding();
                for subject in [Some(ALICE), Some(BOB), None] {
                    root.admit_payload_key(binding, subject).unwrap();
                }
                binding
            };
            let db = crate::test_support::open_fixture_store(
                dir.path().join("records.redb"),
                NAMESPACE.raw(),
            );
            Self {
                _dir: dir,
                ring,
                signer,
                custody,
                binding,
                db,
            }
        }

        fn destroy(&mut self, subject: SubjectId) -> Destroyed {
            *GenerationRootKeys::new(identity(), &mut self.custody, &self.ring)
                .unwrap()
                .destroy_subject_payload(&self.signer, self.binding, subject, DESTROYED_AT_MS)
                .unwrap()
                .data_key()
        }

        fn sweep(
            &mut self,
            erased: &GenerationSubjectErased,
            limit: usize,
            position: (Lsn, u16),
        ) -> Result<SubjectSweep, SpaceSubjectErasureError> {
            let root = GenerationRootKeys::new(identity(), &mut self.custody, &self.ring).unwrap();
            let txn = self.db.statement_write_txn().unwrap();
            let out = space_subject_sweep(
                &self.db,
                &txn,
                &root,
                self.binding,
                erased,
                NAMESPACE,
                SubjectSweepLimit::new(limit).unwrap(),
                position,
            )?;
            txn.commit().unwrap();
            Ok(out)
        }
    }

    use crate::space_history::append_history;

    fn timeline_key(row: &MemoryMetadata) -> Vec<u8> {
        space_timeline_key(
            row.namespace_id,
            row.space_id_bytes,
            row.ingested_at,
            row.session_id,
            row.memory_id_bytes,
        )
        .to_vec()
    }

    fn fingerprint_of(subject: Option<SubjectId>, slot: u64) -> [u8; 64] {
        fingerprint_key(identity().space(), subject, &[slot as u8; 32])
    }

    /// An active memory filed as the encode path files it: its row, scope
    /// and session index entries, its timeline entry, its dedup fingerprint
    /// and its link-queue row.
    fn memory(txn: &WriteTransaction, slot: u64, subject: Option<SubjectId>, session: u64) {
        write_memory(txn, scope(), mem(slot)).unwrap();
        let row = {
            let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = rows.get(&mem(slot).to_be_bytes()).unwrap().unwrap().value();
            row.subject_bytes = subject.map(|s| s.to_bytes());
            row.session_id = session;
            row.content_hash = Some([slot as u8; 32]);
            rows.insert(&mem(slot).to_be_bytes(), &row).unwrap();
            row
        };
        let key = timeline_key(&row).try_into().unwrap();
        crate::tables::memory::set_timeline_posting(txn, &key, true).unwrap();
        txn.open_table(FINGERPRINTS_TABLE)
            .unwrap()
            .insert(
                fingerprint_of(subject, slot),
                FingerprintEntry::new(mem(slot), AT),
            )
            .unwrap();
        refile_session_memory(txn, mem(slot)).unwrap();
        link_queue_enqueue(txn, mem(slot), AT).unwrap();
    }

    #[test]
    fn subject_erasure_blocks_retained_memory_versions() {
        let mut generation = Generation::new();
        let write = generation.db.statement_write_txn().unwrap();
        write
            .with_graph_versions(
                scope(),
                |error| error,
                |txn| {
                    memory(txn, 1, Some(ALICE), 1);
                    memory(txn, 2, Some(BOB), 1);
                    let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
                    for id in [mem(1), mem(2)] {
                        let row = rows.get(id.to_be_bytes()).unwrap().unwrap().value();
                        MemoryVersion::write_head(txn, &mut rows, &row)?;
                    }
                    Ok(())
                },
            )
            .unwrap();
        write
            .stage_record_publication(scope(), Lsn(1), 0, AT)
            .unwrap();
        write.commit().unwrap();

        let pinned = generation.db.read_txn().unwrap();
        let retained = crate::MetadataDb::generation_records(&pinned, scope());
        {
            let root =
                GenerationRootKeys::new(identity(), &mut generation.custody, &generation.ring)
                    .unwrap();
            let keys = root.entity_keys(generation.binding).unwrap();
            assert!(retained
                .memory_version(mem(1), Some(AT), &keys, |_| true)
                .unwrap()
                .is_some());
        }
        let destroyed = generation.destroy(ALICE);
        let erased = GenerationSubjectErased::new(identity(), ALICE, &destroyed).unwrap();
        {
            let root =
                GenerationRootKeys::new(identity(), &mut generation.custody, &generation.ring)
                    .unwrap();
            let keys = root.entity_keys(generation.binding).unwrap();
            assert!(retained
                .memory_version(mem(1), Some(AT), &keys, |_| true)
                .unwrap()
                .is_none());
            assert!(retained
                .memory_version(mem(2), Some(AT), &keys, |_| true)
                .unwrap()
                .is_some());
        }
        generation.sweep(&erased, 2, (Lsn(2), 0)).unwrap();
        let current = generation.db.read_txn().unwrap();
        let versions = crate::VersionRead::open(&current, scope(), Some(AT)).unwrap();
        assert!(versions
            .image(crate::VersionRow::Memory(mem(1)))
            .unwrap()
            .is_none());
        assert!(versions
            .image(crate::VersionRow::Memory(mem(2)))
            .unwrap()
            .is_some());
    }

    fn derived(txn: &WriteTransaction, from: u64, kind: EdgeKind, to: u64) {
        ScopedEdgeWriter::new(txn, scope(), identity())
            .unwrap()
            .link(
                NodeRef::Memory(mem(from)),
                EdgeKindRef::Builtin(kind),
                NodeRef::Memory(mem(to)),
                zero_disambiguator(),
                &EdgeData::new(0.9, origin::AUTO_DERIVED, derived_by::SIMILARITY_WORKER, AT),
            )
            .unwrap();
    }

    fn name(txn: &WriteTransaction, keys: &dyn EntityKeys, mention: &MentionWrite) -> EntityId {
        entity_resolve_or_create(
            txn,
            keys,
            scope(),
            EntityId::new(),
            EntityType::PERSON_ID,
            mention,
        )
        .unwrap()
    }

    struct Seeded {
        alice: EntityId,
        bob: EntityId,
        tenant: EntityId,
    }

    /// Alice: memories 1..=`alice_memories` across sessions 1..=3, derived
    /// edges among 1, 2 and 3, and an entity named from memory 1. Bob:
    /// memories 100 and 101 in session 1, linked, and an entity. The tenant:
    /// memory 200 in session 1 and an entity named under the space payload key.
    fn seed(g: &mut Generation, alice_memories: u64) -> Seeded {
        let root = GenerationRootKeys::new(identity(), &mut g.custody, &g.ring).unwrap();
        let keys = root.entity_keys(g.binding).unwrap();
        let txn = g.db.write_txn().unwrap();
        for slot in 1..=alice_memories {
            memory(&txn, slot, Some(ALICE), 1 + slot % 3);
        }
        memory(&txn, 100, Some(BOB), 1);
        memory(&txn, 101, Some(BOB), 1);
        memory(&txn, 200, None, 1);
        derived(&txn, 1, EdgeKind::SimilarTo, 2);
        derived(&txn, 1, EdgeKind::FollowedBy, 3);
        derived(&txn, 100, EdgeKind::SimilarTo, 101);
        let alice = name(
            &txn,
            &keys,
            &MentionWrite::named(ALICE, SessionId(1), mem(1), AT, "Priya Patel"),
        );
        let bob = name(
            &txn,
            &keys,
            &MentionWrite::named(BOB, SessionId(1), mem(100), AT, "Bob Jones"),
        );
        let tenant = name(
            &txn,
            &keys,
            &MentionWrite::tenant_named(SessionId(1), mem(200), AT, "Acme Corp"),
        );
        txn.commit().unwrap();
        Seeded { alice, bob, tenant }
    }

    /// Soft-forgets `slot` as a client FORGET does and journals one undo
    /// record for it, as its cascade does for a statement it changed.
    fn soft_forget_with_undo(g: &Generation, slot: u64) {
        let txn = g.db.statement_write_txn().unwrap();
        let forget = ForgetPayload {
            memory_id: mem(slot),
            request_id: RequestId(uuid::Uuid::from_bytes([9; 16])),
            space_id: identity().space(),
            namespace_id: NAMESPACE,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        };
        let prior = g.db.forget_memory_in_txn(&txn, 1, AT, &forget).unwrap();
        let history = cascade_space_forget(
            &txn,
            &forget,
            1,
            prior,
            AT,
            crate::cascade::ForgetGrace::DEFAULT,
        )
        .unwrap();
        for (id, events) in history {
            append_history(&txn, id, AT, 1, &events, txn.history_retention()).unwrap();
        }
        txn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap()
            .insert(&(), &2)
            .unwrap();
        txn.open_table(FORGET_UNDO_LOG_TABLE)
            .unwrap()
            .insert(
                forget_undo_key(scope(), mem(slot).to_be_bytes(), [0x51; 16]),
                ForgetUndoRecord {
                    record_kind: record_kind::STATEMENT,
                    dropped_memory_id_bytes: mem(slot).to_be_bytes(),
                    dropped_source_group_id: 1,
                    dropped_confidence_milli: 900,
                    dropped_timestamp_unix_nanos: AT,
                    dropped_extractor_id: 1,
                    prior_confidence: 0.9,
                    prior_is_current: 1,
                    prior_tombstone_reason: 0,
                    prior_overflow_id_bytes: None,
                    outcome: outcome::EVIDENCE_DROPPED,
                    grace_expiry_unix_nanos: u64::MAX,
                },
            )
            .unwrap();
        txn.commit().unwrap();
    }

    fn row(db: &MetadataDb, slot: u64) -> MemoryMetadata {
        let rtxn = db.read_txn().unwrap();
        let rows = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = rows.get(&mem(slot).to_be_bytes()).unwrap().unwrap().value();
        row
    }

    fn edges_of(db: &MetadataDb, slot: u64) -> u64 {
        let rtxn = db.read_txn().unwrap();
        list_memory_edges_from(&rtxn, mem(slot), None, 0)
            .unwrap()
            .total
            + list_memory_edges_to(&rtxn, mem(slot), None, 0)
                .unwrap()
                .total
    }

    /// The memory-facing records of a generation: rows, timeline, session
    /// index, fingerprints, derived edges, link queue and undo journal.
    #[derive(Debug, PartialEq)]
    struct Records {
        rows: Vec<MemoryMetadata>,
        timeline: Vec<Vec<u8>>,
        sessions: BTreeMap<u64, Vec<MemoryId>>,
        fingerprints: Vec<([u8; 64], [u8; 16])>,
        edges: Vec<u64>,
        queue: Vec<MemoryId>,
        undo: usize,
    }

    fn records(db: &MetadataDb) -> Records {
        let txn = db.write_txn().unwrap();
        let rows = {
            let table = txn.open_table(MEMORIES_TABLE).unwrap();
            let rows: Vec<MemoryMetadata> = table
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().1.value())
                .collect();
            rows
        };
        let timeline = {
            let table = txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
            let keys: Vec<Vec<u8>> = table
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().0.value().to_vec())
                .collect();
            keys
        };
        let sessions = (0..=4)
            .map(|s| {
                let ids = session_memories_first_n(&txn, SessionId(s), usize::MAX).unwrap();
                (s, ids)
            })
            .filter(|(_, ids)| !ids.is_empty())
            .collect();
        let fingerprints = {
            let table = txn.open_table(FINGERPRINTS_TABLE).unwrap();
            let entries: Vec<([u8; 64], [u8; 16])> = table
                .iter()
                .unwrap()
                .map(|entry| {
                    let (key, value) = entry.unwrap();
                    (key.value(), value.value().memory_id_bytes)
                })
                .collect();
            entries
        };
        let undo = txn
            .open_table(FORGET_UNDO_LOG_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count();
        drop(txn);
        let edges = rows
            .iter()
            .map(|row| edges_of(db, MemoryId::from_be_bytes(row.memory_id_bytes).slot()))
            .collect();
        let queue = link_queue(&db.read_txn().unwrap(), usize::MAX).unwrap();
        Records {
            rows,
            timeline,
            sessions,
            fingerprints,
            edges,
            queue,
            undo,
        }
    }

    /// The session index holds exactly each session's active memories.
    fn assert_session_index_exact(db: &MetadataDb) {
        let state = records(db);
        let mut expected: BTreeMap<u64, Vec<MemoryId>> = BTreeMap::new();
        for row in state.rows.iter().filter(|row| row.is_active()) {
            expected
                .entry(row.session_id)
                .or_default()
                .push(MemoryId::from_be_bytes(row.memory_id_bytes));
        }
        assert_eq!(state.sessions, expected);
    }

    /// `slot` is gone from every recall-facing index: inactive and
    /// hard-forgotten at the erasure's time, unnamed, and absent from the
    /// timeline, the session index, the fingerprints and the derived graph.
    fn assert_erased(g: &Generation, state: &Records, subject: SubjectId, slot: u64) {
        let row = row(&g.db, slot);
        assert!(!row.is_active(), "{slot}");
        assert!(row.is_hard_forgotten(), "{slot}");
        let erased_at = DESTROYED_AT_MS * 1_000_000;
        assert_eq!(row.tombstoned_at_unix_nanos, Some(erased_at), "{slot}");
        assert_eq!(row.forgot_at_unix_nanos, Some(erased_at), "{slot}");
        assert_eq!((row.subject(), row.content_hash), (None, None), "{slot}");
        assert_eq!(row.session_id, 1 + slot % 3, "{slot}");
        assert!(!state.timeline.contains(&timeline_key(&row)), "{slot}");
        assert!(state.sessions.values().all(|ids| !ids.contains(&mem(slot))));
        let key = fingerprint_of(Some(subject), slot);
        assert!(state.fingerprints.iter().all(|(k, _)| *k != key), "{slot}");
        assert_eq!(edges_of(&g.db, slot), 0, "{slot}");
        assert!(!state.queue.contains(&mem(slot)), "{slot}");
    }

    /// `slot` is exactly as seeded: active, named, in the timeline, its
    /// session and the fingerprints.
    fn assert_intact(g: &Generation, state: &Records, subject: Option<SubjectId>, slot: u64) {
        let row = row(&g.db, slot);
        assert!(row.is_active(), "{slot}");
        assert_eq!(row.subject(), subject, "{slot}");
        assert_eq!(row.content_hash, Some([slot as u8; 32]), "{slot}");
        assert!(state.timeline.contains(&timeline_key(&row)), "{slot}");
        assert!(
            state.sessions[&row.session_id].contains(&mem(slot)),
            "{slot}"
        );
        let key = fingerprint_of(subject, slot);
        assert!(
            state.fingerprints.contains(&(key, mem(slot).to_be_bytes())),
            "{slot}"
        );
        assert!(state.queue.contains(&mem(slot)), "{slot}");
    }

    fn count_fixture(with_derived: bool) -> (Generation, EntityId) {
        let g = Generation::new();
        let txn = g.db.write_txn().unwrap();
        memory(&txn, 1, Some(ALICE), 1);
        for slot in 2..=10 {
            memory(&txn, slot, Some(BOB), 1);
        }
        let writer = ScopedEdgeWriter::new(&txn, scope(), identity()).unwrap();
        let entity = EntityId::new();
        for (kind, to, origin) in [
            (
                EdgeKind::FollowedBy,
                NodeRef::Memory(mem(2)),
                origin::EXPLICIT,
            ),
            (
                EdgeKind::References,
                NodeRef::Entity(entity),
                origin::AUTO_DERIVED,
            ),
        ] {
            writer
                .link(
                    NodeRef::Memory(mem(1)),
                    EdgeKindRef::Builtin(kind),
                    to,
                    zero_disambiguator(),
                    &EdgeData::new(0.8, origin, derived_by::SIMILARITY_WORKER, AT),
                )
                .unwrap();
        }
        if with_derived {
            derived(&txn, 1, EdgeKind::SimilarTo, 2);
            derived(&txn, 2, EdgeKind::FollowedBy, 1);
        }
        txn.commit().unwrap();
        (g, entity)
    }

    fn counts(db: &MetadataDb, slot: u64) -> crate::MemoryCounts {
        crate::read_memory_counts(
            &db.read_txn().unwrap(),
            scope(),
            identity(),
            identity(),
            mem(slot),
        )
        .unwrap()
    }

    #[test]
    fn memories_count_links_derived_subject_erasure() {
        let (mut g, entity) = count_fixture(true);
        let before = counts(&g.db, 2);
        assert_eq!((before.links_in(), before.links_out()), (2, 2));

        let erased = GenerationSubjectErased::new(identity(), ALICE, &g.destroy(ALICE)).unwrap();
        let result = g.sweep(&erased, 25, (Lsn(2), 0)).unwrap();
        assert!(matches!(result, SubjectSweep::Done(_)));
        assert_eq!(result.step().memories(), &[mem(1)]);
        assert_eq!(result.step().edges_unlinked(), 3);
        let after = counts(&g.db, 2);
        assert_eq!((after.links_in(), after.links_out()), (1, 0));
        let txn = g.db.read_txn().unwrap();
        let retained =
            crate::tables::edge::walk_outgoing(&txn, NodeRef::Memory(mem(1)), None).unwrap();
        assert_eq!(retained.len(), 2);
        assert!(retained.iter().any(|(kind, node, _, data)| *kind
            == EdgeKindRef::Builtin(EdgeKind::FollowedBy)
            && *node == NodeRef::Memory(mem(2))
            && data.origin == origin::EXPLICIT));
        assert!(retained.iter().any(|(kind, node, _, _)| *kind
            == EdgeKindRef::Builtin(EdgeKind::References)
            && *node == NodeRef::Entity(entity)));
    }

    #[test]
    fn memories_count_links_derived_no_derived_edges() {
        let (mut g, _) = count_fixture(false);
        let before: Vec<_> = (1..=10).map(|slot| counts(&g.db, slot)).collect();
        assert_eq!(before[1].links_in(), 1);

        let erased = GenerationSubjectErased::new(identity(), ALICE, &g.destroy(ALICE)).unwrap();
        let result = g.sweep(&erased, 25, (Lsn(2), 0)).unwrap();
        assert!(matches!(result, SubjectSweep::Done(_)));
        assert_eq!(result.step().memories(), &[mem(1)]);
        assert_eq!(result.step().edges_unlinked(), 0);
        assert_eq!(
            (1..=10).map(|slot| counts(&g.db, slot)).collect::<Vec<_>>(),
            before
        );
    }

    #[test]
    fn space_subject_erasure_sweeps_in_bounded_steps_and_leaves_bob_and_the_tenant() {
        let mut g = Generation::new();
        let seeded = seed(&mut g, 5);
        {
            let txn = g.db.write_txn().unwrap();
            for entity in [seeded.alice, seeded.bob] {
                assert!(entity_embed_enqueue(&txn, entity, AT).unwrap());
            }
            txn.commit().unwrap();
        }
        let destroyed = g.destroy(ALICE);
        let erased = GenerationSubjectErased::new(identity(), ALICE, &destroyed).unwrap();
        assert_eq!(erased.erased_at_unix_nanos(), DESTROYED_AT_MS * 1_000_000);

        let first = g.sweep(&erased, 2, (Lsn(2), 0)).unwrap();
        let SubjectSweep::More(step) = &first else {
            panic!("expected More, got {first:?}");
        };
        assert_eq!(step.memories(), &[mem(1), mem(2)]);
        // 1↔2 similar (two stored rows) and 1→3 followed.
        assert_eq!((step.edges_unlinked(), step.dequeued()), (3, 2));
        assert!(step.live_store().is_none());
        assert_session_index_exact(&g.db);
        let state = records(&g.db);
        for slot in [1, 2] {
            assert_erased(&g, &state, ALICE, slot);
        }
        assert!(row(&g.db, 3).is_active());

        let second = g.sweep(&erased, 2, (Lsn(2), 1)).unwrap();
        assert!(matches!(&second, SubjectSweep::More(s) if s.memories() == [mem(3), mem(4)]));
        assert_eq!(second.step().edges_unlinked(), 0);

        let last = g.sweep(&erased, 2, (Lsn(2), 2)).unwrap();
        let SubjectSweep::Done(step) = &last else {
            panic!("expected Done, got {last:?}");
        };
        assert_eq!(step.memories(), &[mem(5)]);
        let live = step.live_store().unwrap();
        assert_eq!(live.entity.mentions_removed, 1);
        assert_eq!(live.entity.orphaned, vec![seeded.alice]);
        assert!(step.entity_vectors_dropped().is_empty());
        let queued = entity_embed_queue_len(&g.db.read_txn().unwrap()).unwrap();
        assert_eq!(queued, 1, "the orphaned entity leaves the embed queue");
        assert_session_index_exact(&g.db);

        let state = records(&g.db);
        for slot in 1..=5 {
            assert_erased(&g, &state, ALICE, slot);
        }
        for slot in [100, 101] {
            assert_intact(&g, &state, Some(BOB), slot);
            assert_eq!(edges_of(&g.db, slot), 2, "{slot}");
        }
        assert_intact(&g, &state, None, 200);
        assert_eq!(state.queue, vec![mem(100), mem(101), mem(200)]);
        assert_eq!(state.undo, 0);

        let root = GenerationRootKeys::new(identity(), &mut g.custody, &g.ring).unwrap();
        let keys = root.entity_keys(g.binding).unwrap();
        let rtxn = g.db.read_txn().unwrap();
        assert!(entity_identity_get(&rtxn, seeded.alice)
            .unwrap()
            .unwrap()
            .is_orphaned());
        let rendered = |id| {
            entity_get(&rtxn, &keys, id)
                .unwrap()
                .unwrap()
                .canonical_name
        };
        assert_eq!(rendered(seeded.bob).as_deref(), Some("Bob Jones"));
        assert_eq!(rendered(seeded.tenant).as_deref(), Some("Acme Corp"));
        assert!(keys.holds_subject(BOB));
        assert!(keys.holds_space_payload_key());
        drop(rtxn);
        drop(keys);
        drop(root);

        let repeat = g.sweep(&erased, 2, (Lsn(2), 2)).unwrap();
        let SubjectSweep::Done(step) = &repeat else {
            panic!("expected Done, got {repeat:?}");
        };
        assert!(step.memories().is_empty());
        assert!(step.live_store().unwrap().is_empty());
        assert_eq!(records(&g.db), state);
    }

    #[test]
    fn space_subject_erasure_discards_the_undo_of_a_soft_forgotten_memory() {
        let mut g = Generation::new();
        seed(&mut g, 3);
        soft_forget_with_undo(&g, 2);
        let before = row(&g.db, 2);
        assert!(!before.is_active() && !before.is_hard_forgotten());
        assert_eq!(records(&g.db).undo, 1);

        let destroyed = g.destroy(ALICE);
        let erased = GenerationSubjectErased::new(identity(), ALICE, &destroyed).unwrap();
        // Three memories and Alice's one mention.
        let out = g.sweep(&erased, 4, (Lsn(2), 0)).unwrap();
        assert!(matches!(&out, SubjectSweep::Done(s) if s.memories() == [mem(1), mem(2), mem(3)]));

        let state = records(&g.db);
        assert_eq!(state.undo, 0);
        for slot in 1..=3 {
            assert_erased(&g, &state, ALICE, slot);
        }
        assert_session_index_exact(&g.db);
    }

    fn seed_erasure_fact(db: &MetadataDb, memory_id: MemoryId, evidence_ids: Vec<MemoryId>) {
        use crate::schema::predicate::predicate_intern;
        use crate::statement::{evidence::pack_evidence_ids, statement_create};
        use crate::tables::scope::DeclScope;
        use brain_core::{
            ExtractorId, Polarity, SourceGroup, Statement, StatementId, StatementKind,
            StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
        };

        let scope = scope();
        let txn = db.statement_write_txn().unwrap();
        let predicate = predicate_intern(
            &txn,
            DeclScope::space("fixture", scope.space_id_bytes),
            "color",
            Some(StatementKind::Fact),
            2,
            0,
            "",
            false,
            AT,
        )
        .unwrap();
        let evidence = pack_evidence_ids(
            &txn,
            scope,
            evidence_ids,
            SourceGroup::from_group_id(1),
            0.9,
            AT,
            ExtractorId::from(0),
        )
        .unwrap();
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Memory(memory_id),
            predicate,
            StatementObject::Value(StatementValue::Text("blue".into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            evidence,
            ExtractorId::from(0),
            AT,
            1,
        );
        statement_create(&txn, scope, SessionId(2), &statement, AT).unwrap();
        txn.commit().unwrap();
    }

    #[test]
    fn memories_history_forget_replay() {
        assert_erasure_history(8);
    }

    #[test]
    fn memories_history_erasure_position() {
        assert_erasure_history(2);
    }

    #[test]
    fn memories_history_erasure_step_resume() {
        use crate::space_history::{HistoryChange, HistorySnapshot};

        let mut g = Generation::new();
        seed(&mut g, 7);
        for slot in [1, 3, 5] {
            seed_erasure_fact(&g.db, mem(slot), vec![mem(slot), mem(7)]);
        }
        let erased = GenerationSubjectErased::new(identity(), ALICE, &g.destroy(ALICE)).unwrap();
        let lsn = Lsn(2);
        let sweep = |g: &mut Generation| {
            let root = GenerationRootKeys::new(identity(), &mut g.custody, &g.ring).unwrap();
            let txn = g.db.statement_write_txn().unwrap();
            let result = erased
                .sweep_record_step(
                    &g.db,
                    &txn,
                    &root,
                    g.binding,
                    NAMESPACE,
                    SubjectSweepLimit::new(2).unwrap(),
                    lsn,
                )
                .unwrap();
            txn.commit().unwrap();
            result
        };

        assert!(matches!(sweep(&mut g), SubjectSweep::More(_)));
        assert!(matches!(sweep(&mut g), SubjectSweep::More(_)));
        drop(g.db);
        g.db = MetadataDb::open(g._dir.path().join("records.redb")).unwrap();

        assert!(matches!(
            sweep(&mut g),
            SubjectSweep::More(step) if step.memories() == [mem(5), mem(6)]
        ));
        assert!(matches!(sweep(&mut g), SubjectSweep::Done(_)));

        let read = g.db.read_txn().unwrap();
        let progress = read.open_table(NEXT_ERASURE_STEP).unwrap();
        assert!(progress.get(lsn.raw()).unwrap().is_none());
        let erased_at = erased.erased_at_unix_nanos();
        let snapshot =
            HistorySnapshot::open(&read, g.db.history_retention(), erased_at + 1).unwrap();
        let evidence_drops = snapshot
            .page(mem(7), None, NonZeroUsize::new(16).unwrap())
            .unwrap()
            .items
            .into_iter()
            .filter(|entry| matches!(entry.event.change, HistoryChange::EvidenceDropped(_)))
            .map(|entry| {
                let (at, lsn, ordinal) = entry.position.parts();
                (entry.event.by_memory, at, lsn, ordinal >> 16)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            evidence_drops,
            [
                (Some(mem(1)), erased_at, lsn.raw(), 0),
                (Some(mem(3)), erased_at, lsn.raw(), 1),
                (Some(mem(5)), erased_at, lsn.raw(), 2),
            ]
        );
    }

    fn assert_erasure_history(limit: usize) {
        use crate::space_history::{HistoryChange, HistoryEvent, HistorySnapshot};
        use crate::tables::next_lsn::NEXT_LSN_TABLE;

        let mut g = Generation::new();
        seed(&mut g, 7);
        seed_erasure_fact(&g.db, mem(1), vec![mem(1), mem(7)]);
        seed_erasure_fact(&g.db, mem(3), vec![mem(3), mem(7)]);
        soft_forget_with_undo(&g, 2);
        let txn = g.db.write_txn().unwrap();
        txn.open_table(NEXT_LSN_TABLE)
            .unwrap()
            .insert(&(), &3)
            .unwrap();
        txn.commit().unwrap();

        let erased = GenerationSubjectErased::new(identity(), ALICE, &g.destroy(ALICE)).unwrap();
        let erased_at = erased.erased_at_unix_nanos();
        let read_history = |db: &MetadataDb| {
            let read = db.read_txn().unwrap();
            let snapshot =
                HistorySnapshot::open(&read, db.history_retention(), erased_at + 1).unwrap();
            (1..=7)
                .map(|slot| {
                    snapshot
                        .page(mem(slot), None, NonZeroUsize::new(10).unwrap())
                        .unwrap()
                        .items
                })
                .collect::<Vec<_>>()
        };
        let first = g.sweep(&erased, limit, (Lsn(2), 0)).unwrap();
        let mut swept = first.step().memories().to_vec();
        if matches!(first, SubjectSweep::More(_)) {
            let before = read_history(&g.db);
            let before_rows = records(&g.db);
            let result = {
                const STATE: redb::TableDefinition<u128, &[u8]> =
                    redb::TableDefinition::new("__memory_history_retention");
                let root = GenerationRootKeys::new(identity(), &mut g.custody, &g.ring).unwrap();
                let txn = g.db.statement_write_txn().unwrap();
                txn.open_table(STATE)
                    .unwrap()
                    .insert(mem(4).raw(), &[0u8][..])
                    .unwrap();
                space_subject_sweep(
                    &g.db,
                    &txn,
                    &root,
                    g.binding,
                    &erased,
                    NAMESPACE,
                    SubjectSweepLimit::new(limit).unwrap(),
                    (Lsn(2), 1),
                )
            };
            assert!(matches!(
                result,
                Err(SpaceSubjectErasureError::History {
                    memory,
                    source: HistoryStoreError::Storage(redb::StorageError::Corrupted(_)),
                }) if memory == mem(4)
            ));
            assert_eq!(read_history(&g.db), before);
            assert_eq!(records(&g.db), before_rows);

            for ordinal in 1.. {
                let step = g.sweep(&erased, limit, (Lsn(2), ordinal)).unwrap();
                swept.extend_from_slice(step.step().memories());
                if matches!(step, SubjectSweep::Done(_)) {
                    break;
                }
            }
        }
        assert_eq!(swept, (1..=7).map(mem).collect::<Vec<_>>());
        let history = read_history(&g.db);
        for (index, entries) in history.iter().enumerate() {
            let step = u32::try_from(index / limit).unwrap();
            let first = entries
                .iter()
                .find(|entry| entry.position.parts() == (erased_at, 2, step << 16))
                .unwrap();
            assert!(matches!(first.event.change, HistoryChange::Forgotten(_)));
        }
        let shared = &history[6];
        let evidence_drops = shared
            .iter()
            .filter(|entry| matches!(entry.event.change, HistoryChange::EvidenceDropped(_)))
            .map(|entry| {
                let (_, lsn, ordinal) = entry.position.parts();
                (entry.event.by_memory, lsn, ordinal >> 16)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            evidence_drops,
            [
                (Some(mem(1)), 2, 0),
                (Some(mem(3)), 2, u32::try_from(2 / limit).unwrap())
            ]
        );
        assert_eq!(
            shared
                .iter()
                .filter(|entry| matches!(entry.event.change, HistoryChange::FactRetracted(_)))
                .count(),
            2
        );

        for ordinal in 0..7u16.div_ceil(u16::try_from(limit).unwrap()) {
            let replayed = g.sweep(&erased, limit, (Lsn(2), ordinal)).unwrap();
            assert!(replayed.step().memories().is_empty());
        }
        assert_eq!(read_history(&g.db), history);

        let txn = g.db.statement_write_txn().unwrap();
        append_history(
            &txn,
            mem(7),
            erased_at + 1,
            3,
            &[HistoryEvent {
                change: HistoryChange::Stored,
                by_memory: None,
                actor: None,
            }],
            txn.history_retention(),
        )
        .unwrap();
        txn.commit().unwrap();
        let after = read_history(&g.db);
        assert_eq!(after[6].len(), shared.len() + 1);
        assert_eq!(&after[6][..shared.len()], shared);
        assert_eq!(
            after[6].last().unwrap().position.parts(),
            (erased_at + 1, 3, 0)
        );
    }

    #[test]
    fn space_subject_erasure_replayed_steps_write_the_same_records() {
        let mut live = Generation::new();
        let mut replay = Generation::new();
        seed(&mut live, 7);
        seed(&mut replay, 7);
        let live_erased =
            GenerationSubjectErased::new(identity(), ALICE, &live.destroy(ALICE)).unwrap();
        let replay_erased =
            GenerationSubjectErased::new(identity(), ALICE, &replay.destroy(ALICE)).unwrap();
        assert_eq!(records(&live.db), records(&replay.db));
        for ordinal in 0.. {
            let a = live.sweep(&live_erased, 3, (Lsn(2), ordinal)).unwrap();
            let b = replay.sweep(&replay_erased, 3, (Lsn(2), ordinal)).unwrap();
            assert_eq!(a.step().memories(), b.step().memories());
            assert_eq!(records(&live.db), records(&replay.db));
            if matches!(a, SubjectSweep::Done(_)) {
                assert!(matches!(b, SubjectSweep::Done(_)));
                break;
            }
        }
        let settled = records(&live.db);
        assert!(live
            .sweep(&live_erased, 3, (Lsn(2), 0))
            .unwrap()
            .step()
            .memories()
            .is_empty());
        assert_eq!(records(&live.db), settled);
    }

    #[test]
    fn space_subject_erasure_steps_never_exceed_their_limit() {
        for alice_memories in [7u64, 11] {
            let mut g = Generation::new();
            seed(&mut g, alice_memories);
            let destroyed = g.destroy(ALICE);
            let erased = GenerationSubjectErased::new(identity(), ALICE, &destroyed).unwrap();
            let mut sizes = Vec::new();
            loop {
                let out = g
                    .sweep(&erased, 3, (Lsn(2), u16::try_from(sizes.len()).unwrap()))
                    .unwrap();
                sizes.push(out.step().memories().len());
                assert_session_index_exact(&g.db);
                if matches!(out, SubjectSweep::Done(_)) {
                    break;
                }
            }
            assert!(sizes.iter().all(|n| *n <= 3), "{sizes:?}");
            assert_eq!(sizes.iter().sum::<usize>() as u64, alice_memories);
            assert_eq!(sizes.len() as u64, alice_memories.div_ceil(3));
        }
    }

    #[test]
    fn space_subject_erasure_refuses_without_a_destruction_of_this_key() {
        let mut live = Generation::new();
        seed(&mut live, 3);
        // The same key name destroyed in another custody licenses nothing
        // here: the payload key still opens.
        let mut elsewhere = Generation::new();
        let foreign = elsewhere.destroy(ALICE);
        let erased = GenerationSubjectErased::new(identity(), ALICE, &foreign).unwrap();
        assert!(matches!(
            live.sweep(&erased, 2, (Lsn(2), 0)),
            Err(SpaceSubjectErasureError::KeyStillLive)
        ));
        assert_eq!(row(&live.db, 1).subject(), Some(ALICE));
        assert!(row(&live.db, 1).is_active());
        assert_eq!(edges_of(&live.db, 1), 3);

        let bob = live.destroy(BOB);
        assert!(matches!(
            GenerationSubjectErased::new(identity(), ALICE, &bob),
            Err(SpaceSubjectErasureError::ForeignDestruction)
        ));
        assert!(matches!(
            GenerationSubjectErased::new(other_generation(), BOB, &bob),
            Err(SpaceSubjectErasureError::ForeignDestruction)
        ));
        assert!(matches!(
            GenerationSubjectErased::new(identity(), SubjectId::KNOWLEDGE_BASE, &bob),
            Err(SpaceSubjectErasureError::KnowledgeBaseSubject)
        ));

        let erased_bob = GenerationSubjectErased::new(identity(), BOB, &bob).unwrap();
        let root =
            GenerationRootKeys::new(other_generation(), &mut live.custody, &live.ring).unwrap();
        let txn = live.db.statement_write_txn().unwrap();
        assert!(matches!(
            space_subject_sweep(
                &live.db,
                &txn,
                &root,
                live.binding,
                &erased_bob,
                NAMESPACE,
                SubjectSweepLimit::new(1).unwrap(),
                (Lsn(2), 0),
            ),
            Err(SpaceSubjectErasureError::ForeignGeneration)
        ));
    }

    #[test]
    fn space_subject_erasure_limit_is_one_to_1024() {
        for bad in [0, MAX_SUBJECT_SWEEP_MEMORIES + 1] {
            assert!(matches!(
                SubjectSweepLimit::new(bad),
                Err(SpaceSubjectErasureError::Limit(n)) if n == bad
            ));
        }
        assert_eq!(SubjectSweepLimit::new(1).unwrap().get(), 1);
        assert_eq!(
            SubjectSweepLimit::new(MAX_SUBJECT_SWEEP_MEMORIES)
                .unwrap()
                .get(),
            MAX_SUBJECT_SWEEP_MEMORIES
        );
    }
}
