//! Exclusive startup owner for exact-generation WAL replay.
//!
//! Replay reaches each namespace's keystore through one custody cache, so a
//! namespace's custody opens once however its spaces interleave in the WAL.
//! Replay holds up to as many generations open as the shard keeps spaces
//! resident, so within that bound a generation opens once however its space
//! interleaves with others.
//! Every space slot with a pending repair intent has its own repair range,
//! verified independently after the replay.
//!
//! A record of a generation whose root key is destroyed is skipped: nothing
//! under a destroyed root can be applied or read. A generation a delete has
//! claimed (`Retiring`) still owns its records: the claim is returned to
//! `Active` before the generation opens, because a claim with no `SpaceRetire`
//! record was never acknowledged, and a later `SpaceRetire` record erases the
//! generation whatever its placement state.
//!
//! A `SpaceSubjectErase` record replays the erasure the live lane ran, to the
//! same end state. Custody refuses to admit a subject's key once it records
//! the key's destruction, and destroys it only after the subject's erasure
//! record is synced, so every record sealed under that key precedes the
//! erasure record and is replayed before it. Each such record converges to
//! the live end state:
//! - an ENCODE or transaction of the subject is skipped whole;
//! - a derivation record applies its other entries and leaves out the
//!   subject's, which open under no key;
//! - an entity-vector entry of the subject opens with no vector and settles
//!   storing none;
//! - an entity update or rename of the subject, whose spellings open under
//!   no key, is skipped whole; every other edit seals nothing and applies as
//!   written;
//! - a link record seals nothing and applies as written.
//!
//! The live lane committed each of them before the erasure ran, so replay
//! finds their receipts and writes nothing again; a generation behind its
//! WAL loses only rows the erasure record's sweep removes when it replays.
//! Entries left out are counted once per boot.

mod consolidation;
mod replay_generations;

use std::borrow::Cow;
use std::cell::{Cell, RefCell, RefMut};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::PathBuf;
use std::sync::Arc;

use brain_core::bounds::SlotStoreBounds;
use brain_core::{MemoryId, NamespaceId, RequestId, SpaceId, SubjectId};
use brain_crypto::GenerationBindingId;
use brain_metadata::{
    abort_space_retirement, apply_space_derivation_in_txn, check_space_entity_vectors,
    check_space_link, check_space_memory_vectors, check_space_statement_vectors,
    commit_space_claim, commit_space_derivations_settling, commit_space_entity_vectors,
    commit_space_link, commit_space_memory_vectors, commit_space_statement_vectors,
    open_derived_vectors, read_space_claim_receipt, read_space_derivation_receipt,
    read_space_encode_receipt, read_space_txn_receipt,
    recovery::memory::{SpaceRangeRefusal, SpaceTransactionEffects},
    select_active_space,
    space_edit::{commit_space_edit, read_space_edit_receipt, SpaceEditError},
    space_schema::{
        apply_schema_activation, verify_schema_activation_receipt, SchemaSnapshotLimits,
        SpaceSchemaError,
    },
    space_usage::{
        commit_space_usage, read_space_usage_receipt, SpaceUsageBatch, SpaceUsageCorruption,
        SpaceUsageError,
    },
    tables::{
        extraction_queue::EXTRACTION_QUEUE_TABLE, memory::MemoryMetadata, memory::MEMORIES_TABLE,
        next_lsn::NEXT_LSN_TABLE, statement::OpenStatementRows,
    },
    DerivationOrigin, DerivedVectorRecord, EntityOpError, ExtractionQueueError, GenerationKeyState,
    GenerationReadKeys, GenerationRootKeys, HistoryRetention, LexicalAnalyzer, LexicalIndexing,
    MentionKeyError, MetadataDb, PlacementState, PredicateOpError, PublishedSpaceRecords,
    RelationOpError, RelationTypeOpError, RowScope, SpaceClaim, SpaceClaimCorruption,
    SpaceClaimError, SpaceDerivation, SpaceDerivationError, SpaceEncodeReceipt,
    SpaceEntityVectorsCorruption, SpaceEntityVectorsError, SpaceEntityVectorsOutcome,
    SpaceLinkBatch, SpaceLinkCorruption, SpaceLinkError, SpaceLinkOutcome, SpacePlacement,
    SpacePlacements, SpaceRepairIntent, SpaceRepairJournal, SpaceRepairJournalError,
    SpaceRepairTarget, SpaceRetirementError, SpaceTxnReceipt, SpaceWork, SubjectDataKeys,
    SubjectKeyState, SubjectSweep,
};
use brain_metadata::{memory_frames::MemoryFrameSink, receipt_store::ReceiptStore};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::{
    ProcessLexicalAnalyzer, ResidentSpaceRecords, ResidentSpaceRecordsError,
};
use brain_storage::arena::{ArenaFile, SlotAllocator};
use brain_storage::recovery::{
    recover, MetadataSink, MetadataSinkError, RecoveryError, RecoveryReport,
};
use brain_storage::wal::{
    payload::{
        ForgetMode, SpaceClaimPayload, SpaceDerivationBody, SpaceDerivationOrigin,
        SpaceDerivationPayload, SpaceEditPayload, SpaceEncodePayload, SpaceEntityVectorsPayload,
        SpaceKeyRotationPayload, SpaceLinkPayload, SpaceRetirePayload, SpaceSchemaPayload,
        SpaceSubjectErasePayload, SpaceTransactionOperationPayload, SpaceTransactionPayload,
        SpaceUsagePayload,
    },
    record::{DurableLsn, Lsn},
    WalReader, WalRecord, WalRecordKind,
};
use brain_storage::{NamespaceCatalog, NamespaceUuid, ShardPaths, SpaceIdentity};
use redb::ReadableTable;
use tracing::{debug, info, warn};

use brain_metadata::entity::rotation::{RotationApplied, RotationStore, SpaceKeyRotationError};

use super::keys::KeystoreKeySources;
use super::quarantine::HeldRecords;
use super::space_operations::{
    edit_of_record, edit_record_header, logged_rotation, usage_batch_of_record, CustodyCache,
    CustodyError, CustodyOpenError, EditRecordError, EditRecordHeader, ErasedGeneration,
    GenerationKeyCustody, NamespaceCustody, PayloadKeys, SlotKey, SubjectEraseError,
    SubjectErasure,
};
use super::space_retire::GenerationRetirement;
use super::{ShardError, ShardRecoverySinks};
use crate::erasure_access::DestructionSigner as _;
use replay_generations::ReplayGenerations;

/// Startup proof bound to the exact catalog and shared metadata owner used by replay.
pub struct ReconciledSpaceWal {
    catalog: Arc<NamespaceCatalog>,
    shared: Arc<MetadataDb>,
    paths: ShardPaths,
    shard_uuid: [u8; 16],
    repair_capacity: NonZeroUsize,
    through: Lsn,
    replay_retired_skipped: u64,
    records_repairs: HashSet<SpaceIdentity>,
}

impl ReconciledSpaceWal {
    /// Replays the shard WAL and proves every pending repair intent's bound
    /// lies inside the replayed prefix. `repair_capacity` is how many repair
    /// intents the shard admits at once: as many as it keeps spaces resident.
    #[allow(clippy::too_many_arguments)]
    pub fn reconcile(
        arena: &mut ArenaFile,
        paths: ShardPaths,
        shard_uuid: [u8; 16],
        stores: &NamespaceStores,
        receipts: &Arc<ReceiptStore>,
        custody: Option<Arc<KeystoreKeySources>>,
        quarantine: &Arc<super::quarantine::Quarantine>,
        repair_capacity: NonZeroUsize,
    ) -> Result<(Option<RecoveryReport>, SlotAllocator, Self), ShardError> {
        let shared = stores.shared();
        let pending =
            SpaceRepairJournal::new(shared, &paths, shard_uuid, repair_capacity)?.pending_all()?;
        let required = pending
            .iter()
            .map(|intent| intent.resolved_through())
            .max_by_key(|through| through.raw());
        let wal_dir = paths.wal_dir();
        let durable = MetadataSink::durable_lsn(shared.as_ref());
        let (report, allocator, replay_retired_skipped, records_repairs) =
            if super::wal_segments_present(&wal_dir)? {
                if let Some(required) = required.filter(|required| required.raw() > durable) {
                    let mut reader =
                        WalReader::open(&wal_dir, shard_uuid).map_err(RecoveryError::from)?;
                    let mut found = durable;
                    for record in &mut reader {
                        found = record.map_err(RecoveryError::from)?.lsn.raw();
                        if found >= required.raw() {
                            break;
                        }
                    }
                    require_repair_prefix(Some(required), Lsn(found))?;
                }
                let mut sinks = ShardRecoverySinks::new(stores.clone())
                    .with_receipts(Arc::clone(receipts))
                    .with_holds(Arc::clone(quarantine))
                    .with_space_custody(custody.clone(), pending, repair_capacity)?;
                if let Some(space) = &mut sinks.space {
                    space.derivation_log = Some(DerivationReplayLog::Wal {
                        directory: wal_dir.clone(),
                        shard_uuid,
                    });
                }
                let (report, allocator) = recover(arena, &wal_dir, shard_uuid, &sinks)?;
                let (skipped, repairs) = match sinks.space {
                    Some(space) => (space.finish(stores)?, space.records_repairs.into_inner()),
                    None => (0, HashSet::new()),
                };
                (Some(report), allocator, skipped, repairs)
            } else {
                if durable != 0 {
                    return Err(RecoveryError::MissingWalAfterCheckpoint {
                        durable_lsn: durable,
                    }
                    .into());
                }
                (
                    None,
                    SlotAllocator::rebuild_from_arena(arena),
                    0,
                    HashSet::new(),
                )
            };
        quarantine.persist_holds(stores.catalog())?;
        let through = Lsn(report.as_ref().map_or(0, |report| report.next_lsn - 1));
        require_repair_prefix(required, through)?;
        let proof = Self {
            catalog: Arc::clone(stores.catalog()),
            shared: Arc::clone(shared),
            paths,
            shard_uuid,
            repair_capacity,
            through,
            replay_retired_skipped,
            records_repairs,
        };
        Ok((report, allocator, proof))
    }

    pub fn through(&self) -> Lsn {
        self.through
    }

    pub fn replay_retired_skipped(&self) -> u64 {
        self.replay_retired_skipped
    }

    pub fn take_records_repairs(&mut self) -> HashSet<SpaceIdentity> {
        std::mem::take(&mut self.records_repairs)
    }

    pub fn startup_records<'a>(
        &self,
        stores: &'a NamespaceStores,
        custody: &'a CustodyCache,
    ) -> Result<StartupRecordsRecovery<'a>, SpaceRepairJournalError> {
        Ok(StartupRecordsRecovery {
            journal: self.journal(stores)?,
            catalog: stores.catalog(),
            custody,
            checkpoint: stores.shared().checkpoint_durability(),
            through: self.through,
            forget_grace: stores.shared().forget_grace(),
            history_retention: stores.shared().history_retention(),
        })
    }

    pub fn journal<'a>(
        &self,
        stores: &'a NamespaceStores,
    ) -> Result<SpaceRepairJournal<'a>, SpaceRepairJournalError> {
        if !Arc::ptr_eq(&self.catalog, stores.catalog())
            || !Arc::ptr_eq(&self.shared, stores.shared())
        {
            return Err(SpaceRepairJournalError::WrongStore);
        }
        SpaceRepairJournal::new(
            stores.shared(),
            &self.paths,
            self.shard_uuid,
            self.repair_capacity,
        )
    }
}

/// Replays a quarantined namespace's held records, with `faulted`, the
/// records its faulted spaces logged but never applied, in LSN order on the
/// running or booting shard. Every apply is idempotent on its LSN, so a rerun
/// after an interrupted lift is safe. The caller removes the hold and lifts
/// the gate.
#[allow(clippy::too_many_arguments)]
pub fn replay_held_namespace(
    stores: &NamespaceStores,
    custody: Arc<KeystoreKeySources>,
    paths: &ShardPaths,
    shard_uuid: [u8; 16],
    namespace: NamespaceId,
    address: NamespaceUuid,
    resident: NonZeroUsize,
    faulted: Vec<WalRecord>,
) -> Result<HeldReplay, ShardError> {
    let ns_paths = stores
        .catalog()
        .lookup(namespace)
        .filter(|p| p.uuid() == address)
        .ok_or_else(|| ShardError::QuarantinedNamespaceMissing(address.to_string()))?;
    let mut held = HeldRecords::load(&ns_paths)?;
    for record in faulted {
        held.entry(record.lsn.raw()).or_insert(record);
    }
    let records: Arc<[WalRecord]> = held.into_values().collect();
    let view = stores.admitting(namespace);
    if records.is_empty() {
        refile_held_spaces(
            &view,
            namespace,
            &ns_paths,
            &CustodyCache::new(Some(custody)),
        )?;
        return Ok(HeldReplay::default());
    }
    let pending = SpaceRepairJournal::new(view.shared(), paths, shard_uuid, resident)?
        .pending_all()?
        .into_iter()
        .filter(|intent| intent.target().namespace() == namespace)
        .collect();
    let mut sinks = ShardRecoverySinks::new(view.clone()).with_space_custody(
        Some(custody),
        pending,
        resident,
    )?;
    if let Some(space) = &mut sinks.space {
        space.derivation_log = Some(DerivationReplayLog::Held(Arc::clone(&records)));
    }
    let n = brain_storage::recovery::replay_held(&sinks, &records)?;
    let (records_repairs, marked_work) = match sinks.space {
        Some(space) => {
            space.finish(&view)?;
            refile_held_spaces(&view, namespace, &ns_paths, &space.custody)?;
            let marked = space.take_marked_work();
            (space.records_repairs.into_inner(), marked)
        }
        None => (HashSet::new(), BTreeSet::new()),
    };
    debug!(namespace = %address, held_replayed = n, "held WAL records replayed");
    Ok(HeldReplay {
        replayed: n,
        records_repairs,
        marked_work,
    })
}

fn refile_held_spaces(
    stores: &NamespaceStores,
    namespace: NamespaceId,
    paths: &brain_storage::NamespacePaths,
    cache: &CustodyCache,
) -> Result<(), ShardError> {
    use super::tantivy_recovery::{namespace_placements, RecoveryError};

    let recover = || {
        let control = stores
            .get(namespace)
            .map_err(|error| RecoveryError::Stores(error.to_string()))?;
        let placements = namespace_placements(namespace, &control, paths)?;
        for placement in placements {
            let identity = placement.intent().identity();
            let space = brain_index::SpaceAddress::new(namespace, identity.space());
            let custody =
                cache
                    .existing(namespace, paths)
                    .map_err(|source| RecoveryError::CustodyOpen {
                        space,
                        source: Box::new(source),
                    })?;
            let placement_error = |source| RecoveryError::Placement { space, source };
            let selected = custody
                .write(|keystore, ring| {
                    Ok(select_active_space(
                        &control,
                        stores.catalog(),
                        namespace,
                        identity.space(),
                        keystore,
                        ring,
                        NonZeroU64::MIN,
                    ))
                })
                .map_err(|error| placement_error(Box::new(error)))?
                .map_err(|error| placement_error(Box::new(error)))?;
            if selected.placement() != placement {
                return Err(placement_error("active placement changed".into()));
            }
            let pin = selected
                .pin()
                .map_err(|error| placement_error(Box::new(error)))?;
            let records_error = |source| RecoveryError::Records {
                space,
                generation: identity,
                source: Box::new(source),
            };
            let bounds = SlotStoreBounds::for_machine(brain_core::bounds::active());
            let cache_bytes = bounds.page_cache_bytes();
            let analyzer = ProcessLexicalAnalyzer;
            if !pin
                .probe_lexical_corpus(cache_bytes, analyzer.fingerprint())
                .map_err(|error| records_error(error.into()))?
            {
                let (db, _pin) = pin
                    .with_checkpoint_durability(stores.shared().checkpoint_durability().clone())
                    .open_clean_pinned(cache_bytes)
                    .map_err(|error| records_error(error.into()))?;
                StartupRecordsRecovery::refile(
                    &db, namespace, placement, &custody, &analyzer, bounds,
                )
                .map_err(records_error)?;
            }
        }
        Ok(())
    };
    recover().map_err(|source| ShardError::TantivyRecoveryFailed { source })
}

/// The spaces a replay marked as holding post-ack work, by kind.
pub type ReplayedWork = BTreeSet<(SlotKey, SpaceWork)>;

/// What replaying a quarantined namespace's held records did.
#[derive(Default)]
pub struct HeldReplay {
    /// The held records replayed.
    pub replayed: u64,
    /// The generations whose records replay repaired.
    pub records_repairs: HashSet<SpaceIdentity>,
    /// The spaces the replay marked as holding post-ack work, by kind.
    pub marked_work: ReplayedWork,
}

/// The records the faulted space of `identity` logged from `lsn` on, every
/// one of which its slot left unapplied: the space's records in the WAL from
/// the faulting write to the tail. `None` when the WAL no longer holds the
/// faulting write; only a restart replay reconciles that space.
pub fn faulted_records(
    wal_dir: &std::path::Path,
    shard_uuid: [u8; 16],
    identity: SpaceIdentity,
    lsn: Lsn,
) -> Result<Option<Vec<WalRecord>>, brain_storage::wal::WalReadError> {
    let space = identity.space().0.as_u128() as u64;
    let mut records = Vec::new();
    for record in WalReader::iter_from(wal_dir, shard_uuid, lsn.raw())? {
        let record = record?;
        if record.kind == WalRecordKind::OperationReceipt || record.space_id_lo64 != space {
            continue;
        }
        if records.is_empty() && record.lsn != lsn {
            return Ok(None);
        }
        records.push(record);
    }
    Ok((!records.is_empty()).then_some(records))
}

#[derive(Debug, thiserror::Error)]
pub enum StartupRecordsError {
    #[error(transparent)]
    Records(#[from] brain_metadata::SpaceRecordsError),
    #[error(transparent)]
    WalFrontier(#[from] Box<ResidentSpaceRecordsError>),
    #[error(transparent)]
    Journal(#[from] SpaceRepairJournalError),
    #[error("records namespace differs from the catalog address")]
    Namespace,
    #[error("disk IVF erasure recovery: {0}")]
    Ivf(#[source] brain_ops::OpError),
    #[error(transparent)]
    Custody(#[from] Box<CustodyOpenError>),
    #[error(transparent)]
    Binding(#[from] brain_crypto::GenerationInputError),
    #[error(transparent)]
    Key(#[from] brain_metadata::GenerationKeyError),
}

fn unavailable_ivf(error: impl std::fmt::Display) -> brain_ops::OpError {
    brain_ops::OpError::NamespaceStorageUnavailable {
        detail: error.to_string(),
    }
}

pub enum StartupRecords {
    Clean,
    PendingRepair,
    Repaired,
}

pub struct StartupRecordsRecovery<'a> {
    journal: SpaceRepairJournal<'a>,
    catalog: &'a NamespaceCatalog,
    custody: &'a CustodyCache,
    checkpoint: &'a Arc<brain_metadata::CheckpointDurability>,
    through: Lsn,
    forget_grace: brain_metadata::cascade::ForgetGrace,
    history_retention: HistoryRetention,
}

impl StartupRecordsRecovery<'_> {
    /// Reconcile a pinned generation before its startup readers may open it.
    /// Rebuilding requires a verified repair frontier. Resident admission completes the intent.
    pub fn reconcile(
        &self,
        pin: PublishedSpaceRecords,
        namespace: NamespaceId,
        placement: SpacePlacement,
        cache_bytes: NonZeroUsize,
    ) -> Result<StartupRecords, StartupRecordsError> {
        let target = SpaceRepairTarget::from_active(namespace, placement)?;
        let pending = self.journal.pending_for(target)?;
        if pending.is_some_and(|intent| intent.target() != target) {
            return Err(SpaceRepairJournalError::Occupied.into());
        }
        let analyzer = ProcessLexicalAnalyzer;
        match pin.probe_lexical_corpus(cache_bytes, analyzer.fingerprint()) {
            Ok(current) => {
                let frame_paths = pin
                    .generation()
                    .frame_paths()
                    .map_err(brain_metadata::SpaceRecordsError::from)?;
                let ivf = frame_paths
                    .memory_ivf()
                    .try_exists()
                    .map_err(|error| StartupRecordsError::Ivf(unavailable_ivf(error)))?;
                if !current || ivf {
                    let (db, pin) = pin
                        .with_checkpoint_durability(self.checkpoint.clone())
                        .open_clean_pinned(cache_bytes)?;
                    if let Some(intent) = pending {
                        ResidentSpaceRecords::require_engine_resolved_through(
                            &db,
                            intent.resolved_through(),
                        )
                        .map_err(Box::new)?;
                    }
                    if !current {
                        self.refile_pinned(&db, namespace, placement, &analyzer, cache_bytes)?;
                    }
                    if ivf {
                        self.resume_ivf_erasure(&db, &pin, namespace, placement)?;
                    }
                }
                Ok(if pending.is_some() {
                    StartupRecords::PendingRepair
                } else {
                    StartupRecords::Clean
                })
            }
            Err(brain_metadata::SpaceRecordsError::RepairRequired) => {
                let intent = self.journal.begin(target, self.through)?;
                let pin = pin
                    .with_forget_grace(self.forget_grace)
                    .with_history_retention(self.history_retention);
                let (db, pin, repaired) =
                    open_replay_records(pin, namespace, cache_bytes, self.checkpoint.clone())?;
                ResidentSpaceRecords::require_engine_resolved_through(
                    &db,
                    intent.resolved_through(),
                )
                .map_err(Box::new)?;
                self.refile_pinned(&db, namespace, placement, &analyzer, cache_bytes)?;
                self.resume_ivf_erasure(&db, &pin, namespace, placement)?;
                drop(db);
                pin.probe_clean(cache_bytes)?;
                Ok(if repaired {
                    StartupRecords::Repaired
                } else {
                    StartupRecords::PendingRepair
                })
            }
            Err(error) => Err(error.into()),
        }
    }

    fn resume_ivf_erasure(
        &self,
        db: &MetadataDb,
        pin: &PublishedSpaceRecords,
        namespace: NamespaceId,
        placement: SpacePlacement,
    ) -> Result<(), StartupRecordsError> {
        let identity = pin.identity();
        let paths = self
            .catalog
            .lookup(namespace)
            .filter(|paths| paths.uuid() == identity.namespace())
            .ok_or(StartupRecordsError::Namespace)?;
        let custody = self.custody.existing(namespace, &paths).map_err(Box::new)?;
        let PlacementState::Active(active) = placement.state() else {
            return Err(brain_metadata::SpaceRecordsError::InactivePlacement.into());
        };
        let binding = GenerationBindingId::from_bytes(active.key_binding())?;
        let bounds = SlotStoreBounds::for_machine(brain_core::bounds::active());
        let keys = custody.read_keys(identity, binding, bounds.read_keys())?;
        super::space_operations::SpaceOperations::resume_disk_ivf_erasure(db, pin, namespace, &keys)
            .map_err(StartupRecordsError::Ivf)
    }

    fn refile_pinned(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        placement: SpacePlacement,
        analyzer: &ProcessLexicalAnalyzer,
        cache_bytes: NonZeroUsize,
    ) -> Result<(), StartupRecordsError> {
        let identity = placement.intent().identity();
        let paths = self
            .catalog
            .lookup(namespace)
            .filter(|paths| paths.uuid() == identity.namespace())
            .ok_or(StartupRecordsError::Namespace)?;
        let custody = self.custody.existing(namespace, &paths).map_err(Box::new)?;
        let bounds = SlotStoreBounds::for_machine(brain_core::bounds::active())
            .with_page_cache_bytes(cache_bytes);
        Self::refile(db, namespace, placement, &custody, analyzer, bounds)
    }

    fn refile(
        db: &MetadataDb,
        namespace: NamespaceId,
        placement: SpacePlacement,
        custody: &NamespaceCustody,
        analyzer: &ProcessLexicalAnalyzer,
        bounds: SlotStoreBounds,
    ) -> Result<(), StartupRecordsError> {
        let identity = placement.intent().identity();
        let PlacementState::Active(active) = placement.state() else {
            return Err(brain_metadata::SpaceRecordsError::InactivePlacement.into());
        };
        let binding = GenerationBindingId::from_bytes(active.key_binding())?;
        let keys = custody.read_keys(identity, binding, bounds.read_keys())?;
        let lexical = LexicalIndexing::new(analyzer, &keys);
        let native = lexical.refile_on_open(db, namespace, identity.space())?;
        lexical.reconcile_generation_terms(
            db,
            RowScope::new(namespace, identity.space()),
            bounds.page_cache_bytes(),
        )?;
        if let Some(summary) = native {
            let previous = summary.previous();
            let documents = summary.documents();
            let fingerprint = analyzer.fingerprint();
            if previous.is_some() || documents > 0 {
                info!(
                    namespace = namespace.raw(),
                    space = %identity.space().0,
                    documents,
                    previous_analyzer = previous.as_ref().map(tracing::field::display),
                    analyzer = %fingerprint,
                    "space lexical postings refiled"
                );
            } else {
                debug!(
                    namespace = namespace.raw(),
                    space = %identity.space().0,
                    documents,
                    analyzer = %fingerprint,
                    "space lexical postings refiled"
                );
            }
        }
        Ok(())
    }
}

fn open_replay_records(
    pin: PublishedSpaceRecords,
    namespace: NamespaceId,
    cache_bytes: NonZeroUsize,
    checkpoint: Arc<brain_metadata::CheckpointDurability>,
) -> Result<(MetadataDb, PublishedSpaceRecords, bool), brain_metadata::SpaceRecordsError> {
    let started = std::time::Instant::now();
    let identity = pin.identity();
    let opened = pin.open_for_replay_with_repair(cache_bytes, || checkpoint)?;
    if opened.2 {
        tracing::warn!(
            namespace = namespace.raw(),
            space = %identity.space().0,
            generation = %identity.generation(),
            repair_kind = "redb_allocator_rebuild",
            duration_ms = started.elapsed().as_millis() as u64,
            "space records repaired",
        );
    }
    Ok(opened)
}

/// `found` must reach `required`, the highest bound of any pending repair.
fn require_repair_prefix(required: Option<Lsn>, found: Lsn) -> Result<(), ShardError> {
    if let Some(required) = required {
        if found.raw() < required.raw() {
            return Err(ShardError::SpaceRepairPrefix {
                required: required.raw(),
                found: found.raw(),
            });
        }
    }
    Ok(())
}

/// The startup replay driver is synchronous and visits records in LSN order.
/// Generations stay open across records, at most `resident` of them; the
/// least recently used one is closed before another is admitted.
/// Each space slot with a pending repair intent is verified against its own
/// intent and collects its own repair range.
pub struct SpaceRecovery {
    custody: CustodyCache,
    generations: RefCell<ReplayGenerations>,
    cache_bytes: NonZeroUsize,
    read_keys: NonZeroUsize,
    pending_repair: BTreeMap<SlotKey, SpaceRepairIntent>,
    repair_ranges: RefCell<BTreeMap<SlotKey, RepairRange>>,
    retired_skipped: Cell<u64>,
    records_repairs: RefCell<HashSet<SpaceIdentity>>,
    erased_skipped: Cell<u64>,
    /// The generations whose replay left out an erased subject's entries.
    left_out_rows: RefCell<HashSet<SpaceIdentity>>,
    derivation_log: Option<DerivationReplayLog>,
    /// The spaces this replay has marked as holding post-ack work, by kind.
    marked_work: RefCell<ReplayedWork>,
}

enum DerivationReplayLog {
    Wal {
        directory: PathBuf,
        shard_uuid: [u8; 16],
    },
    Held(Arc<[WalRecord]>),
}

impl DerivationReplayLog {
    fn after(
        &self,
        lsn: Lsn,
    ) -> Result<
        impl Iterator<Item = Result<Cow<'_, WalRecord>, MetadataSinkError>>,
        MetadataSinkError,
    > {
        let records: Box<dyn Iterator<Item = _>> = match self {
            Self::Wal {
                directory,
                shard_uuid,
            } => Box::new(
                WalReader::iter_from(directory, *shard_uuid, lsn.next().raw())
                    .map_err(unavailable)?
                    .map(|entry| entry.map(Cow::Owned).map_err(scope)),
            ),
            Self::Held(records) => {
                let after = records.partition_point(|record| record.lsn <= lsn);
                Box::new(
                    records[after..]
                        .iter()
                        .map(|record| Ok(Cow::Borrowed(record))),
                )
            }
        };
        Ok(records)
    }
}

struct WithdrawalCandidate {
    memory: MemoryId,
    source: Option<MemoryMetadata>,
    receipt_lsn: Lsn,
}

impl WithdrawalCandidate {
    fn matches_forget(&self, transaction: &SpaceTransactionPayload) -> bool {
        transaction.members().iter().any(|member| {
            let mode = match member.payload() {
                SpaceTransactionOperationPayload::Forget(payload)
                    if payload.memory_id == self.memory =>
                {
                    payload.mode
                }
                SpaceTransactionOperationPayload::ForgetSession {
                    session_id,
                    mode,
                    memories,
                    ..
                } if memories.contains(&self.memory)
                    && self
                        .source
                        .as_ref()
                        .is_none_or(|row| row.session() == *session_id) =>
                {
                    *mode
                }
                _ => return false,
            };
            self.source.as_ref().is_none_or(|row| {
                row.tombstoned_at_unix_nanos == Some(member.timestamp_ns())
                    && (mode != ForgetMode::Hard || row.is_hard_forgotten())
            })
        })
    }
}

/// The WAL transactions a pending repair covers for its target space, in LSN
/// order. A transaction's saved state is judged against what every later
/// transaction in the range did, so the range is verified once, after the last
/// of them, and each transaction is held in its WAL encoding until then.
struct RepairRange {
    identity: brain_storage::SpaceIdentity,
    namespace: NamespaceId,
    effects: SpaceTransactionEffects,
    transactions: Vec<(Lsn, Vec<u8>)>,
}

impl RepairRange {
    fn new(identity: brain_storage::SpaceIdentity, namespace: NamespaceId) -> Self {
        Self {
            identity,
            namespace,
            effects: SpaceTransactionEffects::new(identity, namespace),
            transactions: Vec::new(),
        }
    }

    fn push(
        &mut self,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
    ) -> Result<(), MetadataSinkError> {
        self.effects.fold(lsn, transaction)?;
        self.transactions.push((lsn, transaction.encode_to_bytes()));
        Ok(())
    }
}

// Declaration order closes the engine and the memory frame appender before
// the pin that anchors the generation's files.
struct ReplayGeneration {
    db: MetadataDb,
    memory_frames: Option<MemoryFrameSink>,
    pin: PublishedSpaceRecords,
    custody: NamespaceCustody,
    placement: SpacePlacement,
    namespace: NamespaceId,
    binding: GenerationBindingId,
    read_keys: NonZeroUsize,
    entity_keys: Option<GenerationReadKeys>,
    verify_through: Option<Lsn>,
}

impl SpaceRecovery {
    /// Replay through `custody`'s key sources, verifying every intent in
    /// `pending_repair` against its own slot. Each slot has at most one
    /// intent; a second intent for a slot is refused. At most `resident`
    /// generations are open at once, each with a resident space's page cache.
    pub fn new(
        custody: Arc<KeystoreKeySources>,
        pending_repair: Vec<SpaceRepairIntent>,
        resident: NonZeroUsize,
    ) -> Result<Self, SpaceRepairJournalError> {
        let mut pending = BTreeMap::new();
        for intent in pending_repair {
            let target = intent.target();
            let key = SlotKey::new(target.namespace(), target.identity().space())
                .map_err(|_| SpaceRepairJournalError::MalformedIntent)?;
            if pending.insert(key, intent).is_some() {
                return Err(SpaceRepairJournalError::MalformedIntent);
            }
        }
        let slot = SlotStoreBounds::for_machine(brain_core::bounds::active());
        Ok(Self {
            custody: CustodyCache::new(Some(custody)),
            generations: RefCell::new(ReplayGenerations::new(resident)),
            cache_bytes: slot.page_cache_bytes(),
            read_keys: slot.read_keys(),
            pending_repair: pending,
            repair_ranges: RefCell::new(BTreeMap::new()),
            retired_skipped: Cell::new(0),
            records_repairs: RefCell::new(HashSet::new()),
            erased_skipped: Cell::new(0),
            left_out_rows: RefCell::new(HashSet::new()),
            derivation_log: None,
            marked_work: RefCell::new(BTreeSet::new()),
        })
    }

    pub fn apply(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceEncodePayload,
    ) -> Result<(), MetadataSinkError> {
        let identity = record.identity();
        let namespace = record.local_namespace();
        record.body_for(identity, namespace).map_err(scope)?;
        let Some(mut owner) = self.ensure_owner(stores, identity, namespace, lsn)? else {
            return Ok(());
        };
        let erased = owner.apply(lsn, record)?;
        drop(owner);
        self.count_erased(identity, erased);
        if record.effects().embeds_later() {
            self.mark_work(
                stores,
                namespace,
                identity.space(),
                SpaceWork::MemoryVectors,
            )?;
        }
        Ok(())
    }

    /// Marks the space durably as holding `kind` work that a replayed record
    /// queued, once per space and kind in this replay: the record's live write
    /// marked it before the WAL, and a replay that applies the record keeps
    /// the mark, so the queued work is found without waiting for another
    /// write. A spurious mark is cleared by the worker that finds the queue
    /// empty.
    fn mark_work(
        &self,
        stores: &NamespaceStores,
        namespace: NamespaceId,
        space: SpaceId,
        kind: SpaceWork,
    ) -> Result<(), MetadataSinkError> {
        let key = SlotKey::new(namespace, space).map_err(scope)?;
        if !self.marked_work.borrow_mut().insert((key, kind)) {
            return Ok(());
        }
        let at_unix_nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(unavailable)?
            .as_nanos();
        let at_unix_nanos = u64::try_from(at_unix_nanos).map_err(unavailable)?;
        let control = stores.get(namespace).map_err(unavailable)?;
        let txn = control.write_txn().map_err(unavailable)?;
        brain_metadata::work_pending_mark(&txn, space, kind, at_unix_nanos).map_err(unavailable)?;
        txn.commit().map_err(unavailable)
    }

    /// The spaces this replay marked as holding post-ack work, by kind.
    pub fn take_marked_work(&self) -> ReplayedWork {
        std::mem::take(&mut *self.marked_work.borrow_mut())
    }

    pub fn apply_transaction(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
    ) -> Result<(), MetadataSinkError> {
        let identity = transaction.identity();
        let namespace = transaction.local_namespace();
        let mut expected_subject = None;
        for record in transaction.operations() {
            let body = record.body_for(identity, namespace).map_err(scope)?;
            match expected_subject {
                Some(expected) if expected != body.subject => {
                    return Err(scope("transaction ENCODE subjects do not match"));
                }
                None => expected_subject = Some(body.subject),
                _ => {}
            }
        }
        let Some(mut generation) = self.ensure_owner(stores, identity, namespace, lsn)? else {
            return Ok(());
        };
        if let Some(ceiling) = generation.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
            let key = SlotKey::new(namespace, identity.space()).map_err(scope)?;
            return self
                .repair_ranges
                .borrow_mut()
                .entry(key)
                .or_insert_with(|| RepairRange::new(identity, namespace))
                .push(lsn, transaction);
        }
        let erased = generation.apply_transaction(lsn, transaction)?;
        drop(generation);
        self.count_erased(identity, erased);
        if transaction
            .operations()
            .iter()
            .any(|record| record.effects().embeds_later())
        {
            self.mark_work(
                stores,
                namespace,
                identity.space(),
                SpaceWork::MemoryVectors,
            )?;
        }
        Ok(())
    }

    /// Ends the replay: verifies the transactions each pending repair covers
    /// against its slot's saved state at that repair's ceiling, slot by slot
    /// in slot order, then closes every generation still open, in slot order.
    /// A refused range leaves the remaining generations to close on drop.
    /// Records skipped because their generation was retired, and entries
    /// left out because their subject was erased, are reported once.
    pub fn finish(&self, stores: &NamespaceStores) -> Result<u64, RecoveryError> {
        let ranges = std::mem::take(&mut *self.repair_ranges.borrow_mut());
        for range in ranges.into_values() {
            self.verify_one_range(stores, &range)?;
        }
        self.generations.borrow_mut().close_all();
        let skipped = self.retired_skipped.get();
        if skipped > 0 {
            info!(
                replay_retired_skipped = skipped,
                "space replay skipped records of retired generations"
            );
        }
        let erased = self.erased_skipped.get();
        if erased > 0 {
            info!(
                replay_erased_subject_skipped = erased,
                "space replay left out entries of erased subjects"
            );
        }
        Ok(skipped)
    }

    /// Counts `entries` of one record of `identity`'s generation left out
    /// because their subject's key in the generation is erased.
    fn count_erased(&self, identity: SpaceIdentity, entries: u64) {
        if entries == 0 {
            return;
        }
        self.erased_skipped
            .set(self.erased_skipped.get().saturating_add(entries));
        self.left_out_rows.borrow_mut().insert(identity);
    }

    /// Replays one `SpaceRetire` record: the generation it names is erased
    /// through [`GenerationRetirement::run`], which repeats as a no-op for
    /// every step a previous run completed. A generation replay holds open
    /// for the slot is closed first, so no later record reaches its erased
    /// files. Replay never begins a repair intent, so the boot's pending intents are
    /// every intent the journal holds; a pending intent for the retired
    /// generation is refused, as a live delete is never admitted on a slot
    /// whose repair is unresolved.
    pub fn apply_retire(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceRetirePayload,
    ) -> Result<(), MetadataSinkError> {
        let identity = record.identity();
        let namespace = record.local_namespace();
        if namespace.is_system() {
            return Err(scope("the system namespace cannot own a space"));
        }
        stores
            .catalog()
            .lookup(namespace)
            .filter(|paths| paths.uuid() == identity.namespace())
            .ok_or_else(|| scope("WAL namespace differs from the shard catalog address"))?;
        let key = SlotKey::new(namespace, identity.space()).map_err(scope)?;
        if self
            .pending_repair
            .get(&key)
            .is_some_and(|intent| intent.target().identity() == identity)
        {
            return Err(scope("WAL retires a generation with a pending repair"));
        }
        self.generations.borrow_mut().close(&key);
        let report = GenerationRetirement::new(stores, &self.custody, None)
            .run(record, lsn, None)
            .map_err(unavailable)?;
        report.log();
        Ok(())
    }

    /// Replays one `SpaceSubjectErase` record into the generation that owns
    /// it. The generation's attribution indexes must be compatible before
    /// the subject's keys are destroyed, then
    /// its rows swept step by step, the last step advancing the generation
    /// past the record. A rerun finds the keys destroyed and nothing left to
    /// sweep. A record of a retired generation is skipped. A record inside a
    /// pending repair's range is refused, as a live erasure is never admitted
    /// on a slot whose repair is unresolved.
    pub fn apply_subject_erase(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceSubjectErasePayload,
    ) -> Result<(), MetadataSinkError> {
        let Some(owner) =
            self.ensure_owner(stores, record.identity(), record.local_namespace(), lsn)?
        else {
            return Ok(());
        };
        if owner.verify_through.is_some() {
            return Err(scope("WAL erases a subject inside a pending space repair"));
        }
        {
            let txn = owner.db.statement_write_txn().map_err(unavailable)?;
            owner
                .pin
                .require_encode_owner(&owner.db, &txn, owner.namespace, owner.placement)?;
            brain_metadata::tables::entity_mention::open_relation_attribution_indexes(&txn)
                .map_err(unavailable)?;
        }
        let signer = self
            .custody
            .sources()
            .ok_or_else(|| scope("no key custody holds destruction records"))?
            .signer()
            .map_err(unavailable)?;
        let erasure = SubjectErasure::new(record, &signer, lsn)
            .run(&*owner)
            .map_err(|error| erase_refusal(lsn, error))?;
        debug!(
            wal_lsn = lsn.raw(),
            generation = %erasure.identity().generation(),
            key_was_live = erasure.key_was_live(),
            memories = erasure.memories(),
            steps = erasure.steps(),
            "space replay erased a subject"
        );
        Ok(())
    }

    /// Replays one `SpaceKeyRotation` record into the generation that owns
    /// it: the generation's name tags are re-keyed under the staged root
    /// generation and published at the record's position, then the staged
    /// generation activates. A rerun finds the tags on the record's rotation
    /// and only finishes the activation; a record whose rotation is no longer
    /// staged and that the tags never reached changes nothing. A record of a
    /// retired generation is skipped. A record inside a pending repair's range
    /// is refused, and a namespace whose custody does not open stops replay.
    pub fn apply_key_rotation(
        &self,
        stores: &NamespaceStores,
        lsn: DurableLsn,
        record: &SpaceKeyRotationPayload,
    ) -> Result<(), MetadataSinkError> {
        let Some(mut owner) = self.ensure_owner(
            stores,
            record.identity(),
            record.local_namespace(),
            lsn.lsn(),
        )?
        else {
            return Ok(());
        };
        if owner.verify_through.is_some() {
            return Err(scope("WAL rotates a key inside a pending space repair"));
        }
        owner.ensure_read_keys().map_err(unavailable)?;
        let logged = logged_rotation(owner.namespace, record, lsn)
            .map_err(|invalid| MetadataSinkError::Corruption(invalid.to_string()))?;
        let Some(keys) = owner.entity_keys.as_ref() else {
            return Err(scope("generation entity keys are not open"));
        };
        let custody = GenerationKeyCustody::new(&owner.custody, keys);
        match logged.apply(&*owner, &custody) {
            Ok(applied) => {
                debug!(
                    wal_lsn = lsn.lsn().raw(),
                    generation = %record.identity().generation(),
                    to_generation = record.target_generation(),
                    outcome = rotation_outcome(&applied),
                    "space replay applied a key rotation"
                );
                Ok(())
            }
            Err(SpaceKeyRotationError::Refused { source, .. }) => {
                warn!(
                    wal_lsn = lsn.lsn().raw(),
                    generation = %record.identity().generation(),
                    refusal = %source,
                    "replayed space key rotation refused; the space keeps its key"
                );
                Ok(())
            }
            Err(inconsistent @ SpaceKeyRotationError::Inconsistent { .. }) => {
                Err(MetadataSinkError::Corruption(inconsistent.to_string()))
            }
            Err(error) => Err(unavailable(error)),
        }
    }

    fn verify_one_range(
        &self,
        stores: &NamespaceStores,
        range: &RepairRange,
    ) -> Result<(), RecoveryError> {
        let Some(&(last, _)) = range.transactions.last() else {
            return Ok(());
        };
        let refused = |lsn: Lsn, source| RecoveryError::SinkError {
            lsn: lsn.raw(),
            source,
        };
        let Some(mut owner) = self
            .ensure_owner(stores, range.identity, range.namespace, last)
            .map_err(|source| refused(last, source))?
        else {
            return Ok(());
        };
        owner
            .verify_range(range)
            .map_err(|refusal| refused(refusal.lsn(), refusal.into_source()))
    }

    /// Replays one standalone claim into the generation that owns it. The
    /// claim's namespace is the namespace of its evidence memories.
    pub fn apply_claim(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceClaimPayload,
    ) -> Result<(), MetadataSinkError> {
        let identity = record.identity();
        let namespace = record
            .claim()
            .evidence()
            .first()
            .map(|memory| memory.namespace())
            .ok_or_else(|| {
                scope(format!(
                    "space claim record at lsn {} has no evidence",
                    lsn.raw()
                ))
            })?;
        let Some(mut owner) = self.ensure_owner(stores, identity, namespace, lsn)? else {
            return Ok(());
        };
        owner.apply_claim(lsn, record)
    }

    /// Replays one derivation record into the generation that owns it, every
    /// entry at the record's LSN in one commit. The record's local namespace
    /// owns it.
    pub fn apply_derivation(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceDerivationPayload,
    ) -> Result<(), MetadataSinkError> {
        let Some(mut owner) =
            self.ensure_owner(stores, record.identity(), record.local_namespace(), lsn)?
        else {
            return Ok(());
        };
        let erased = owner.apply_derivation(lsn, record, self.derivation_log.as_ref())?;
        drop(owner);
        self.count_erased(record.identity(), erased);
        Ok(())
    }

    /// Replays one claim, entity or relation correction into the generation
    /// that owns it. The record's local namespace owns it, and its body
    /// rebuilds the edit the owner committed; a body that does not rebuild is
    /// corruption, unless its spellings are sealed under an erased subject's
    /// key, or it names a row this replay left out of its generation as an
    /// erased subject's.
    pub fn apply_edit(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceEditPayload,
    ) -> Result<(), MetadataSinkError> {
        let Some(mut owner) =
            self.ensure_owner(stores, record.identity(), record.local_namespace(), lsn)?
        else {
            return Ok(());
        };
        let rows_left_out = self.left_out_rows.borrow().contains(&record.identity());
        let erased = owner.apply_edit(lsn, record, rows_left_out)?;
        drop(owner);
        self.count_erased(record.identity(), erased);
        Ok(())
    }

    /// Replays one feedback record into the generation that owns it. The
    /// record's local namespace owns it, and its body rebuilds the batch the
    /// owner counted; a body that does not rebuild is corruption.
    pub fn apply_usage(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceUsagePayload,
    ) -> Result<(), MetadataSinkError> {
        let Some(mut owner) =
            self.ensure_owner(stores, record.identity(), record.local_namespace(), lsn)?
        else {
            return Ok(());
        };
        owner.apply_usage(lsn, record)
    }

    /// Replays one schema record into the generation that owns it. The
    /// record's local namespace owns the sealed activation.
    pub fn apply_schema(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceSchemaPayload,
    ) -> Result<(), MetadataSinkError> {
        let Some(mut owner) =
            self.ensure_owner(stores, record.identity(), record.local_namespace(), lsn)?
        else {
            return Ok(());
        };
        owner.apply_schema(lsn, record)
    }

    /// Replays one link record into the generation that owns it. The record's
    /// local namespace owns it; a body that does not decode is corruption.
    pub fn apply_link(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceLinkPayload,
    ) -> Result<(), MetadataSinkError> {
        let Some(mut owner) =
            self.ensure_owner(stores, record.identity(), record.local_namespace(), lsn)?
        else {
            return Ok(());
        };
        owner.apply_link(lsn, record)
    }

    /// Replays one entity-vector record into the generation that owns it,
    /// opening its sealed body under the generation's entity keys. The
    /// record's local namespace owns it.
    pub fn apply_entity_vectors(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceEntityVectorsPayload,
    ) -> Result<(), MetadataSinkError> {
        let Some(mut owner) =
            self.ensure_owner(stores, record.identity(), record.local_namespace(), lsn)?
        else {
            return Ok(());
        };
        let (erased, queued_links) = owner.apply_entity_vectors(lsn, record)?;
        drop(owner);
        self.count_erased(record.identity(), erased);
        if queued_links {
            self.mark_work(
                stores,
                record.local_namespace(),
                record.identity().space(),
                SpaceWork::Links,
            )?;
        }
        Ok(())
    }

    /// The open generation of `identity`'s slot in `namespace`, opened for
    /// replay when it is not held, or `None` when `identity`'s root key is
    /// destroyed and its record is skipped. A held generation of another
    /// identity for the same slot is closed first. A delete's claim on the
    /// slot's placement is returned to `Active` before the generation opens.
    fn ensure_owner(
        &self,
        stores: &NamespaceStores,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        lsn: Lsn,
    ) -> Result<Option<RefMut<'_, ReplayGeneration>>, MetadataSinkError> {
        if namespace.is_system() {
            return Err(scope("the system namespace cannot own a space ENCODE"));
        }
        let key = SlotKey::new(namespace, identity.space()).map_err(scope)?;
        let held = RefMut::filter_map(self.generations.borrow_mut(), |generations| {
            generations
                .get_mut(&key)
                .filter(|held| held.pin.identity() == identity)
        });
        let mut generations = match held {
            Ok(held) => return Ok(Some(held)),
            Err(generations) => generations,
        };

        let catalog = stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .filter(|paths| paths.uuid() == identity.namespace())
            .ok_or_else(|| scope("WAL namespace differs from the shard catalog address"))?;
        if !std::fs::symlink_metadata(paths.metadata_db())
            .map_err(unavailable)?
            .is_file()
        {
            return Err(scope("namespace control is not an existing file"));
        }
        let custody = self
            .custody
            .existing(namespace, &paths)
            .map_err(custody_unavailable)?;
        let root = custody
            .write(|keystore, ring| {
                GenerationRootKeys::new(identity, keystore, ring)?.lookup_existing()
            })
            .map_err(custody_refusal)?;
        if let GenerationKeyState::Destroyed(_) = root {
            self.retired_skipped.set(self.retired_skipped.get() + 1);
            debug!(
                wal_lsn = lsn.raw(),
                generation = %identity.generation(),
                "space replay skipped a record of a retired generation"
            );
            return Ok(None);
        }
        generations.close(&key);

        let pending = self.pending_repair.get(&key).copied();
        if let Some(intent) = pending {
            if intent.target().identity() != identity || lsn.raw() > intent.resolved_through().raw()
            {
                return Err(scope("WAL conflicts with a pending exact space repair"));
            }
        }
        let control = stores.get(namespace).map_err(unavailable)?;
        revert_unlogged_retirement(&control, paths.uuid(), identity.space())
            .map_err(unavailable)?;
        // Selection only reads placement. Its creation admission limit is unused.
        let selected = custody
            .write(|keystore, ring| {
                Ok(select_active_space(
                    &control,
                    catalog,
                    namespace,
                    identity.space(),
                    keystore,
                    ring,
                    NonZeroU64::MIN,
                ))
            })
            .map_err(custody_refusal)?
            .map_err(scope)?;
        if selected.identity() != identity {
            return Err(scope(
                "WAL names a generation other than the active placement",
            ));
        }
        let placement = selected.placement();
        let PlacementState::Active(active) = placement.state() else {
            return Err(scope("WAL space placement is not active"));
        };
        let binding = GenerationBindingId::from_bytes(active.key_binding()).map_err(scope)?;
        if let Some(intent) = pending {
            if SpaceRepairTarget::from_active(namespace, placement).map_err(scope)?
                != intent.target()
            {
                return Err(scope("WAL space placement differs from its pending repair"));
            }
        }
        let generation = identity.generation();
        let pin = selected
            .pin()
            .map_err(|error| {
                scope(format!(
                    "space replay at lsn {} could not pin generation {generation}: {error}",
                    lsn.raw()
                ))
            })?
            .with_statement_maintainers(control.statement_maintainers())
            .with_forget_grace(stores.shared().forget_grace())
            .with_history_retention(stores.shared().history_retention());
        let (db, pin, repaired) = open_replay_records(
            pin,
            namespace,
            self.cache_bytes,
            stores.shared().checkpoint_durability().clone(),
        )
        .map_err(|error| {
            unavailable(format!(
                "space replay at lsn {} could not open generation {generation}: {error}",
                lsn.raw()
            ))
        })?;
        if repaired {
            self.records_repairs.borrow_mut().insert(identity);
        }
        let verify_through = pending.map(SpaceRepairIntent::resolved_through);
        if let Some(through) = verify_through {
            ResidentSpaceRecords::require_engine_resolved_through(&db, through).map_err(scope)?;
        }
        let owner = ReplayGeneration {
            db,
            memory_frames: None,
            pin,
            custody,
            placement,
            namespace,
            binding,
            read_keys: self.read_keys,
            entity_keys: None,
            verify_through,
        };
        Ok(Some(RefMut::map(generations, |generations| {
            generations.admit(key, owner)
        })))
    }
}

/// Every rotation write is proven to still own the generation's placement.
impl RotationStore for ReplayGeneration {
    fn write_txn(
        &self,
    ) -> Result<brain_metadata::StatementWriteTransaction, SpaceKeyRotationError> {
        let refused =
            |error: &dyn std::fmt::Display| SpaceKeyRotationError::Store(error.to_string());
        let txn = self
            .db
            .statement_write_txn()
            .map_err(|error| refused(&error))?;
        self.pin
            .require_encode_owner(&self.db, &txn, self.namespace, self.placement)
            .map_err(|error| refused(&error))?;
        Ok(txn)
    }
}

/// A replayed rotation's outcome as a log field.
fn rotation_outcome(applied: &RotationApplied) -> &'static str {
    match applied {
        RotationApplied::Rotated { .. } => "rotated",
        RotationApplied::AlreadyApplied(_) => "already_applied",
        RotationApplied::Void => "void",
        RotationApplied::SpaceKeyDestroyed => "space_key_destroyed",
    }
}

impl ErasedGeneration for ReplayGeneration {
    fn custody(&self) -> &NamespaceCustody {
        &self.custody
    }

    fn binding(&self) -> GenerationBindingId {
        self.binding
    }

    fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    fn forget_subject(&self, subject: SubjectId) {
        if let Some(keys) = &self.entity_keys {
            keys.forget_subject(subject);
        }
    }

    fn commit_step(
        &self,
        step: impl FnOnce(
            &MetadataDb,
            brain_metadata::StatementWriteTransaction,
        ) -> Result<SubjectSweep, SubjectEraseError>,
    ) -> Result<SubjectSweep, SubjectEraseError> {
        let txn = self
            .db
            .statement_write_txn()
            .map_err(|error| SubjectEraseError::Store(error.into()))?;
        self.pin
            .require_encode_owner(&self.db, &txn, self.namespace, self.placement)
            .map_err(SubjectEraseError::Owner)?;
        step(&self.db, txn)
    }
}

/// Recover interrupted claims before the generation's first read is published.
pub fn recover_settlement_claims(
    records: &ResidentSpaceRecords,
    placement: brain_metadata::SpacePlacement,
) -> Result<(), brain_ops::OpError> {
    fn refusal(error: impl std::fmt::Display) -> brain_ops::OpError {
        brain_ops::OpError::NamespaceStorageUnavailable {
            detail: error.to_string(),
        }
    }

    let has_claims = records
        .try_read(records.identity())
        .map_err(refusal)?
        .with_scoped_snapshot(refusal, |txn, _| {
            let status = brain_metadata::read_status(txn).map_err(refusal)?;
            Ok(status
                .counts(brain_metadata::ReportedStage::StatementVectors)
                .running()
                != 0)
        })?;
    if !has_claims {
        return Ok(());
    }

    let page_size = NonZeroUsize::new(32).expect("nonzero claim recovery page");
    let writer = records.try_write(records.identity()).map_err(refusal)?;
    let mut after = None;
    loop {
        after = writer.resident().commit_usage(placement, refusal, |txn| {
            let next =
                brain_metadata::StatementEmbedCandidate::recover_claims(&txn, after, page_size)
                    .map_err(refusal)?;
            if next.is_some() {
                txn.commit().map_err(refusal)?;
            }
            Ok(next)
        })?;
        if after.is_none() {
            return Ok(());
        }
    }
}

/// Returns a delete's claim on `space`'s placement to `Active`. A claim that
/// survives a restart without a replayed `SpaceRetire` record belongs to a
/// delete that was never logged, so never acknowledged, and its generation
/// serves again. Every other placement is left as found. Answers the
/// generation whose claim was reverted.
pub fn revert_unlogged_retirement(
    control: &MetadataDb,
    namespace: NamespaceUuid,
    space: SpaceId,
) -> Result<Option<SpaceIdentity>, SpaceRetirementError> {
    let placement =
        SpacePlacements::new(control.db(), namespace, NonZeroU64::MIN)?.lookup(space)?;
    let Some(placement) = placement else {
        return Ok(None);
    };
    let PlacementState::Retiring { request_id, .. } = placement.state() else {
        return Ok(None);
    };
    let identity = placement.intent().identity();
    abort_space_retirement(control.db(), identity, request_id)?;
    warn!(
        generation = %identity.generation(),
        "unlogged space delete reverted"
    );
    Ok(Some(identity))
}

impl ReplayGeneration {
    /// Releases the generation's record store and its pin. Every replayed
    /// record is already committed, so closing publishes nothing further.
    fn close(self) {
        drop(self);
    }

    fn ensure_read_keys(&mut self) -> Result<(), brain_metadata::GenerationKeyError> {
        if self.entity_keys.is_none() {
            self.entity_keys = Some(self.custody.read_keys(
                self.pin.identity(),
                self.binding,
                self.read_keys,
            )?);
        }
        Ok(())
    }

    fn generation_write_txn(
        &self,
        lsn: Lsn,
        keys: &dyn SubjectDataKeys,
    ) -> Result<brain_metadata::StatementWriteTransaction, MetadataSinkError> {
        ProcessLexicalAnalyzer::begin_records_write(
            &self.db,
            brain_metadata::RowScope::new(self.namespace, self.pin.identity().space()),
            lsn,
            keys,
        )
        .map_err(unavailable)
    }

    /// Applies one ENCODE; answers 1 when it is left out because its
    /// subject's key is erased, else 0.
    fn apply(&mut self, lsn: Lsn, record: &SpaceEncodePayload) -> Result<u64, MetadataSinkError> {
        if let Some(ceiling) = self.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
            return self.verify_committed(lsn, record).map(|()| 0);
        }
        let identity = self.pin.identity();
        let body = record.body_for(identity, self.namespace).map_err(scope)?;
        let Some(keys) = self.payload_keys(lsn, body.subject.map(SubjectId::from_bytes))? else {
            return Ok(1);
        };
        let analyzer = ProcessLexicalAnalyzer::shared();
        let lexical = LexicalIndexing::new(analyzer.as_ref(), &keys);
        let txn = self.generation_write_txn(lsn, &keys)?;
        self.pin
            .require_encode_owner(&self.db, &txn, self.namespace, self.placement)?;
        self.pin.write_space_encode_stored(
            &self.db,
            &txn,
            self.namespace,
            lsn,
            record,
            &keys,
            Some(&lexical),
        )?;
        txn.commit().map_err(unavailable)?;
        Ok(0)
    }

    fn apply_claim(
        &mut self,
        lsn: Lsn,
        record: &SpaceClaimPayload,
    ) -> Result<(), MetadataSinkError> {
        if let Some(ceiling) = self.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
        }
        let claim = SpaceClaim::from_wal(self.pin.identity(), self.namespace, record)
            .map_err(|error| self.claim_refusal(lsn, error))?;
        if self.verify_through.is_some() {
            return self.verify_claim(lsn, record);
        }
        self.ensure_read_keys().map_err(unavailable)?;
        let keys = self.entity_keys.as_ref().expect("generation read keys");
        let txn = self.generation_write_txn(lsn, keys)?;
        self.pin
            .require_encode_owner(&self.db, &txn, self.namespace, self.placement)?;
        commit_space_claim(txn, &claim, lsn, keys)
            .map_err(|error| self.claim_refusal(lsn, error))?;
        Ok(())
    }

    fn verify_claim(&self, lsn: Lsn, record: &SpaceClaimPayload) -> Result<(), MetadataSinkError> {
        let txn = self.db.read_txn().map_err(unavailable)?;
        let receipt = read_space_claim_receipt(
            &txn,
            self.pin.identity(),
            self.namespace,
            record.request_id(),
        )
        .map_err(|error| self.claim_refusal(lsn, error))?;
        let stored = receipt
            .filter(|receipt| {
                receipt.request_digest() == record.request_hash()
                    && receipt.statement_id() == record.claim().statement_id()
                    && receipt.lsn() == lsn
            })
            .map(|receipt| receipt.stored_statement_id());
        let statements = txn.open_statement_rows().map_err(unavailable)?;
        let row_present = match stored {
            Some(stored) => statements
                .get(&stored.to_bytes())
                .map_err(unavailable)?
                .is_some(),
            None => false,
        };
        if !row_present {
            return Err(scope(format!(
                "pending repair requires exact committed claim evidence in generation {} at lsn {}",
                self.pin.identity().generation(),
                lsn.raw()
            )));
        }
        Ok(())
    }

    fn claim_refusal(&self, lsn: Lsn, error: SpaceClaimError) -> MetadataSinkError {
        let generation = self.pin.identity().generation();
        let detail = format!(
            "space claim at lsn {} refused by generation {generation}: {error}",
            lsn.raw()
        );
        match error {
            SpaceClaimError::Table(_)
            | SpaceClaimError::Storage(_)
            | SpaceClaimError::Commit(_)
            | SpaceClaimError::LexicalChange(_)
            | SpaceClaimError::Statement(
                brain_metadata::statement::StatementOpError::Storage(_)
                | brain_metadata::statement::StatementOpError::Table(_),
            ) => MetadataSinkError::Transient(detail),
            SpaceClaimError::Statement(_) => MetadataSinkError::Corruption(detail),
            SpaceClaimError::Corruption(
                SpaceClaimCorruption::ConflictingRepeat
                | SpaceClaimCorruption::StatementIdTaken
                | SpaceClaimCorruption::ReceiptEncoding
                | SpaceClaimCorruption::WrongOwner
                | SpaceClaimCorruption::RequestKeyMismatch,
            )
            | SpaceClaimError::EvidenceNotFound(_) => MetadataSinkError::Corruption(detail),
            _ => MetadataSinkError::ScopeMismatch(detail),
        }
    }

    /// Opens each entry's sealed body under this generation's entity keys,
    /// its own subject's key for each, and commits every opened entry at the
    /// record's LSN in one transaction: all of them or none. An entry of a
    /// subject whose key custody cites as destroyed in this generation is
    /// left out: no reader can open what it wrote, the live lane committed it
    /// before the erasure ran, and the erasure record that follows it sweeps
    /// the subject's rows. Every other entry that does not open refuses the
    /// record. Answers how many entries were left out. Under a pending repair
    /// the committed receipts are verified instead, and nothing is written.
    fn apply_derivation(
        &mut self,
        lsn: Lsn,
        record: &SpaceDerivationPayload,
        log: Option<&DerivationReplayLog>,
    ) -> Result<u64, MetadataSinkError> {
        if self.verify_through.is_some_and(|ceiling| lsn > ceiling) {
            return Err(scope("WAL record exceeds its pending space repair ceiling"));
        }
        let withdrawn = log
            .map(|log| self.derivation_withdrawals(lsn, record, log))
            .transpose()?
            .flatten();
        if self.verify_through.is_some() && withdrawn.is_none() {
            return self.verify_derivation(lsn, record).map(|()| 0);
        }
        let identity = self.pin.identity();
        let refused = |error| derivation_refusal(identity, lsn, error);
        self.ensure_read_keys().map_err(scope)?;
        let keys = self.entity_keys.as_ref().expect("generation read keys");
        if withdrawn.is_none() {
            let applied = commit_space_derivations_settling(
                || -> Result<_, ReplayFault> {
                    let txn = self.generation_write_txn(lsn, keys)?;
                    self.pin.require_encode_owner(
                        &self.db,
                        &txn,
                        self.namespace,
                        self.placement,
                    )?;
                    Ok(txn)
                },
                record,
                keys,
                lsn,
            )
            .map_err(|fault| match fault {
                ReplayFault::Sink(error) => error,
                ReplayFault::Derivation(error) => refused(error),
            })?;
            let left_out = applied.iter().filter(|member| member.is_err()).count();
            if left_out > 0 {
                debug!(
                    wal_lsn = lsn.raw(),
                    generation = %identity.generation(),
                    entries = left_out,
                    "space replay left out derivation entries their apply refused"
                );
            }
            let erased = (record.entries().len() - applied.len()) as u64;
            if erased > 0 {
                debug!(
                    wal_lsn = lsn.raw(),
                    generation = %identity.generation(),
                    entries = erased,
                    "space replay left out derivation entries of an erased subject"
                );
            }
            return Ok(erased);
        }
        let mut derivations = Vec::with_capacity(record.entries().len());
        let mut erased = 0;
        let proof = self.db.read_txn().map_err(unavailable)?;
        for (index, entry) in record.entries().iter().enumerate() {
            let body = entry.body();
            let subject = entry.subject().map(SubjectId::from_bytes);
            if withdrawn.as_ref().is_some_and(|withdrawn| withdrawn[index])
                && matches!(body, SpaceDerivationBody::AssertionSet(_))
            {
                match SpaceDerivation::verify_withdrawn_wal_entry(
                    &proof,
                    identity,
                    self.namespace,
                    entry,
                    keys,
                    lsn,
                ) {
                    Ok(true) => continue,
                    Ok(false) => return Err(unproven_derivation(identity, lsn)),
                    Err(SpaceDerivationError::Seal(MentionKeyError::NoSubjectKey))
                        if subject_erased(keys, subject) =>
                    {
                        erased += 1;
                        continue;
                    }
                    Err(error) => return Err(refused(error)),
                }
            }
            let opened =
                SpaceDerivation::open_wal_entry(&proof, identity, self.namespace, entry, keys);
            match opened {
                Ok(derivation) => {
                    if let Some(withdrawn) = &withdrawn {
                        if withdrawn[index] {
                            let DerivationOrigin::Extraction { memory_id } = derivation.origin()
                            else {
                                return Err(unproven_derivation(identity, lsn));
                            };
                            let sources = proof.open_table(MEMORIES_TABLE).map_err(unavailable)?;
                            if sources
                                .get(memory_id.to_be_bytes())
                                .map_err(unavailable)?
                                .is_some_and(|row| {
                                    let row = row.value();
                                    row.subject() != derivation.subject()
                                        || row.session() != derivation.session()
                                })
                            {
                                return Err(unproven_derivation(identity, lsn));
                            }
                        } else if !derivation_committed(
                            &proof,
                            identity,
                            derivation.origin(),
                            lsn,
                            body,
                        )? {
                            return Err(unproven_derivation(identity, lsn));
                        }
                    }
                    derivations.push(derivation);
                }
                Err(SpaceDerivationError::Seal(MentionKeyError::NoSubjectKey))
                    if subject_erased(keys, subject) =>
                {
                    erased += 1;
                }
                Err(error) => return Err(refused(error)),
            }
        }
        drop(proof);
        if erased > 0 {
            debug!(
                wal_lsn = lsn.raw(),
                generation = %identity.generation(),
                entries = erased,
                "space replay left out derivation entries of an erased subject"
            );
        }
        if derivations.is_empty() {
            return Ok(erased);
        }
        let txn = self.db.statement_write_txn().map_err(unavailable)?;
        self.pin
            .require_encode_owner(&self.db, &txn, self.namespace, self.placement)?;
        // A committed batch retains its member positions. Authored entries
        // must also match the body digest from their exact-repeat receipt.
        for derivation in derivations
            .iter()
            .filter(|entry| entry.authored_graph().is_some())
        {
            let applied =
                apply_space_derivation_in_txn(&txn, derivation, keys, lsn).map_err(refused)?;
            if !matches!(
                applied.outcome(),
                brain_metadata::SpaceDerivationOutcome::ExactRepeat(receipt)
                    if receipt.lsn() == lsn
            ) {
                return Err(unproven_derivation(identity, lsn));
            }
        }
        Ok(erased)
    }

    /// A withdrawn extraction can settle only against a later committed
    /// FORGET of its source in this owner. The entire derivation record was
    /// committed together, so its siblings must verify at the original LSN.
    fn derivation_withdrawals(
        &self,
        lsn: Lsn,
        record: &SpaceDerivationPayload,
        log: &DerivationReplayLog,
    ) -> Result<Option<Vec<bool>>, MetadataSinkError> {
        let identity = self.pin.identity();
        let txn = self.db.read_txn().map_err(unavailable)?;
        let sources = txn.open_table(MEMORIES_TABLE).map_err(unavailable)?;
        let mut candidates = Vec::with_capacity(record.entries().len());
        for entry in record.entries() {
            let (origin @ DerivationOrigin::Extraction { memory_id: memory }, body) =
                (derivation_origin(entry.origin()), entry.body())
            else {
                candidates.push(None);
                continue;
            };
            let source = sources
                .get(memory.to_be_bytes())
                .map_err(unavailable)?
                .map(|row| row.value());
            let receipt_lsn = match source.as_ref() {
                Some(row)
                    if row.is_active()
                        || row.memory_id() != memory
                        || row.namespace() != self.namespace
                        || row.space_id() != identity.space()
                        || row.subject().map(SubjectId::to_bytes) != entry.subject() =>
                {
                    None
                }
                _ => withdrawn_receipt_lsn(&txn, identity, origin, body, source.as_ref(), lsn)?,
            };
            let candidate = receipt_lsn.map(|receipt_lsn| WithdrawalCandidate {
                memory,
                source,
                receipt_lsn,
            });
            candidates.push(candidate);
        }
        if candidates.iter().all(Option::is_none) {
            return Ok(None);
        }
        let through = txn
            .open_table(NEXT_LSN_TABLE)
            .map_err(unavailable)?
            .get(())
            .map_err(unavailable)?
            .map_or(Lsn::ZERO, |row| Lsn(row.value().saturating_sub(1)));
        let through = self
            .verify_through
            .map_or(through, |ceiling| ceiling.min(through));
        let mut pending = candidates.iter().flatten().count();
        let mut withdrawn = vec![false; candidates.len()];
        for frame in log.after(lsn)? {
            let frame = frame?;
            if frame.lsn > through {
                break;
            }
            if frame.kind != WalRecordKind::SpaceTransaction
                || frame.flags != 0
                || frame.space_id_lo64 != identity.space().0.as_u128() as u64
            {
                continue;
            }
            let transaction = SpaceTransactionPayload::decode(&frame.payload).map_err(scope)?;
            if transaction.identity() != identity || transaction.local_namespace() != self.namespace
            {
                continue;
            }
            let matching = candidates
                .iter()
                .enumerate()
                .filter(|(index, candidate)| {
                    !withdrawn[*index]
                        && candidate.as_ref().is_some_and(|candidate| {
                            candidate.receipt_lsn < frame.lsn
                                && candidate.matches_forget(&transaction)
                        })
                })
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            if matching.is_empty() {
                continue;
            }
            let expected = SpaceTxnReceipt::from_transaction(identity, frame.lsn, &transaction)
                .map_err(scope)?;
            let committed = read_space_txn_receipt(&txn, identity, transaction.transaction_id())
                .map_err(|error| match error {
                    brain_metadata::SpaceTxnReceiptError::Table(_)
                    | brain_metadata::SpaceTxnReceiptError::Storage(_) => unavailable(error),
                    _ => scope(error),
                })?;
            match committed {
                Some(receipt) if receipt == expected => {
                    for index in matching {
                        withdrawn[index] = true;
                        pending -= 1;
                    }
                    if pending == 0 {
                        break;
                    }
                }
                Some(_) => {
                    return Err(scope(
                        "FORGET transaction receipt conflicts with its WAL record",
                    ))
                }
                None => {}
            }
        }
        Ok(withdrawn
            .iter()
            .any(|&matched| matched)
            .then_some(withdrawn))
    }

    /// A derivation record inside a pending repair must already hold every
    /// entry's receipt at the record's LSN, and each extraction origin's queue
    /// row must be settled.
    fn verify_derivation(
        &self,
        lsn: Lsn,
        record: &SpaceDerivationPayload,
    ) -> Result<(), MetadataSinkError> {
        let identity = self.pin.identity();
        let txn = self.db.read_txn().map_err(unavailable)?;
        for entry in record.entries() {
            let committed = derivation_committed(
                &txn,
                identity,
                derivation_origin(entry.origin()),
                lsn,
                entry.body(),
            )?;
            if !committed {
                return Err(unproven_derivation(identity, lsn));
            }
        }
        Ok(())
    }

    /// Opens the record's sealed spellings under this generation's keys and
    /// commits its edit at its LSN unless its receipt already holds it. An
    /// entity update or rename whose subject custody cites as erased in this
    /// generation is left out: its spellings open under no key, the live lane
    /// committed it before the erasure ran, and the erasure record that
    /// follows it sweeps the subject's mentions. When `rows_left_out`, an
    /// edit naming an entity, relation, claim or memory this generation does
    /// not hold is left out too: replay left that row out as an erased
    /// subject's, and the live lane committed the edit before the erasure
    /// ran. Answers 1 when the record is left out, else 0. Under a pending
    /// repair the committed receipt is verified from the record's clear part
    /// instead, and nothing is written.
    fn apply_edit(
        &mut self,
        lsn: Lsn,
        record: &SpaceEditPayload,
        rows_left_out: bool,
    ) -> Result<u64, MetadataSinkError> {
        if let Some(ceiling) = self.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
        }
        let identity = self.pin.identity();
        let unreadable = move |error: EditRecordError| {
            MetadataSinkError::Corruption(format!(
                "space edit at lsn {} refused by generation {}: {error}",
                lsn.raw(),
                identity.generation()
            ))
        };
        let header = edit_record_header(record).map_err(unreadable)?;
        if self.verify_through.is_some() {
            return self
                .verify_edit(lsn, record.request_id(), header)
                .map(|()| 0);
        }
        self.ensure_read_keys().map_err(scope)?;
        let keys = self.entity_keys.as_ref().expect("generation read keys");
        let edit = match edit_of_record(record, keys) {
            Ok(edit) => edit,
            Err(EditRecordError::Seal(MentionKeyError::NoSubjectKey))
                if subject_erased(keys, header.subject) =>
            {
                debug!(
                    wal_lsn = lsn.raw(),
                    generation = %identity.generation(),
                    "space replay left out an edit of an erased subject"
                );
                return Ok(1);
            }
            Err(error) => return Err(unreadable(error)),
        };
        let txn = self.generation_write_txn(lsn, keys)?;
        self.pin
            .require_encode_owner(&self.db, &txn, self.namespace, self.placement)?;
        match commit_space_edit(txn, &edit, keys, lsn) {
            Ok(_) => Ok(0),
            Err(error) if rows_left_out && names_absent_row(&error) => {
                debug!(
                    wal_lsn = lsn.raw(),
                    generation = %identity.generation(),
                    "space replay left out an edit of a row of an erased subject"
                );
                Ok(1)
            }
            Err(error) => Err(edit_refusal(identity, lsn, error)),
        }
    }

    /// An edit record inside a pending repair must already hold its receipt,
    /// with the record's operation and digest, at the record's LSN.
    fn verify_edit(
        &self,
        lsn: Lsn,
        request_id: RequestId,
        header: EditRecordHeader,
    ) -> Result<(), MetadataSinkError> {
        let identity = self.pin.identity();
        let txn = self.db.read_txn().map_err(unavailable)?;
        let receipt = read_space_edit_receipt(&txn, identity, self.namespace, request_id)
            .map_err(|error| edit_refusal(identity, lsn, error))?;
        let committed = receipt.is_some_and(|receipt| {
            receipt.request_digest() == header.request_digest
                && receipt.kind() == header.kind
                && receipt.lsn() == lsn
        });
        if !committed {
            return Err(unproven("edit", identity, lsn));
        }
        Ok(())
    }

    /// Counts the record's batch at its LSN unless its receipt already holds
    /// it. Under a pending repair the committed receipt is verified instead,
    /// and nothing is written.
    fn apply_usage(
        &mut self,
        lsn: Lsn,
        record: &SpaceUsagePayload,
    ) -> Result<(), MetadataSinkError> {
        if let Some(ceiling) = self.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
        }
        let identity = self.pin.identity();
        let batch = usage_batch_of_record(record).map_err(|error| {
            MetadataSinkError::Corruption(format!(
                "space usage at lsn {} refused by generation {}: {error}",
                lsn.raw(),
                identity.generation()
            ))
        })?;
        if self.verify_through.is_some() {
            return self.verify_usage(lsn, &batch);
        }
        let txn = self.db.write_txn().map_err(unavailable)?;
        self.pin
            .require_encode_owner(&self.db, &txn, self.namespace, self.placement)?;
        commit_space_usage(txn, &batch, lsn)
            .map_err(|error| usage_refusal(identity, lsn, error))?;
        Ok(())
    }

    /// Applies the record's schema change at its LSN unless its receipt
    /// already holds it. Under a pending repair the committed receipt is
    /// verified instead, and nothing is written.
    fn apply_schema(
        &mut self,
        lsn: Lsn,
        record: &SpaceSchemaPayload,
    ) -> Result<(), MetadataSinkError> {
        if let Some(ceiling) = self.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
        }
        let identity = self.pin.identity();
        if self.verify_through.is_some() {
            let txn = self.db.read_txn().map_err(unavailable)?;
            let committed = verify_schema_activation_receipt(&txn, record, lsn)
                .map_err(|error| schema_refusal(identity, lsn, error))?;
            return if committed {
                Ok(())
            } else {
                Err(unproven("schema", identity, lsn))
            };
        }
        let txn = self.db.statement_write_txn().map_err(unavailable)?;
        self.pin
            .require_encode_owner(&self.db, &txn, self.namespace, self.placement)?;
        apply_schema_activation(txn, record, lsn, SchemaSnapshotLimits::EMBEDDED)
            .map_err(|error| schema_refusal(identity, lsn, error))?;
        Ok(())
    }

    /// A feedback record inside a pending repair must already hold its
    /// receipt, with the record's content, at the record's LSN.
    fn verify_usage(&self, lsn: Lsn, batch: &SpaceUsageBatch) -> Result<(), MetadataSinkError> {
        let identity = self.pin.identity();
        let txn = self.db.read_txn().map_err(unavailable)?;
        let receipt = read_space_usage_receipt(&txn, identity, self.namespace, batch.request_id())
            .map_err(|error| usage_refusal(identity, lsn, error))?;
        let committed = receipt.is_some_and(|receipt| {
            receipt.origin() == batch.origin()
                && receipt.digest() == batch.digest()
                && receipt.lsn() == lsn
        });
        if !committed {
            return Err(scope(format!(
                "pending repair requires exact committed usage evidence in generation {} at lsn {}",
                identity.generation(),
                lsn.raw()
            )));
        }
        Ok(())
    }

    /// Applies the record's link batch at its LSN; a batch already applied
    /// writes nothing. Under a pending repair the batch must already be
    /// applied at this LSN with the same content, and nothing is written.
    fn apply_link(&mut self, lsn: Lsn, record: &SpaceLinkPayload) -> Result<(), MetadataSinkError> {
        if let Some(ceiling) = self.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
        }
        let identity = self.pin.identity();
        let refused = |error| link_refusal(identity, lsn, error);
        let batch = SpaceLinkBatch::decode(
            identity,
            self.namespace,
            record.batch(),
            record.derived_at_unix_nanos(),
            record.body(),
        )
        .map_err(|invalid| {
            MetadataSinkError::Corruption(format!(
                "space link at lsn {} refused by generation {}: {invalid}",
                lsn.raw(),
                identity.generation()
            ))
        })?;
        if self.verify_through.is_some() {
            let txn = self.db.write_txn().map_err(unavailable)?;
            let checked = check_space_link(&txn, &batch).map_err(refused)?;
            drop(txn);
            return match checked.outcome() {
                SpaceLinkOutcome::ExactRepeat(receipt) if receipt.lsn() == lsn => Ok(()),
                _ => Err(unproven("link", identity, lsn)),
            };
        }
        let txn = self.db.write_txn().map_err(unavailable)?;
        self.pin
            .require_encode_owner(&self.db, &txn, self.namespace, self.placement)?;
        commit_space_link(txn, &batch, lsn, self.db.history_retention()).map_err(refused)?;
        Ok(())
    }

    /// Applies a derived vector record under this generation's keys at its
    /// synced LSN. A pending repair requires a matching receipt at that LSN.
    /// Returns the number of entity entries whose subject keys were erased.
    fn apply_entity_vectors(
        &mut self,
        lsn: Lsn,
        record: &SpaceEntityVectorsPayload,
    ) -> Result<(u64, bool), MetadataSinkError> {
        if let Some(ceiling) = self.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
        }
        let identity = self.pin.identity();
        let refused = |error| entity_vectors_refusal(identity, lsn, error);
        if self.entity_keys.is_none() {
            let keys = self
                .custody
                .read_keys(identity, self.binding, self.read_keys)
                .map_err(scope)?;
            self.entity_keys = Some(keys);
        }
        let Some(keys) = self.entity_keys.as_ref() else {
            return Err(scope("generation entity keys are not open"));
        };
        let record = open_derived_vectors(
            identity,
            self.namespace,
            record.batch(),
            record.derived_at_unix_nanos(),
            record.body(),
            keys,
        )
        .map_err(refused)?;
        match record {
            DerivedVectorRecord::Entities(sealed) => {
                if self.verify_through.is_some() {
                    let txn = self.db.write_txn().map_err(unavailable)?;
                    let checked =
                        check_space_entity_vectors(&txn, &sealed, keys).map_err(refused)?;
                    drop(txn);
                    return match checked.outcome() {
                        SpaceEntityVectorsOutcome::ExactRepeat(receipt) if receipt.lsn() == lsn => {
                            Ok((0, false))
                        }
                        _ => Err(unproven("entity vector", identity, lsn)),
                    };
                }
                let erased = sealed
                    .record()
                    .entries()
                    .iter()
                    .filter(|entry| {
                        entry.vector().is_none() && subject_erased(keys, entry.sealed_under())
                    })
                    .count() as u64;
                if erased > 0 {
                    debug!(
                        wal_lsn = lsn.raw(),
                        generation = %identity.generation(),
                        entries = erased,
                        "space replay settled entity vectors of an erased subject without a vector"
                    );
                }
                let frames = self.pin.generation().frame_paths().map_err(unavailable)?;
                let txn = self.db.write_txn().map_err(unavailable)?;
                self.pin
                    .require_encode_owner(&self.db, &txn, self.namespace, self.placement)?;
                commit_space_entity_vectors(txn, &sealed, keys, &frames, lsn).map_err(refused)?;
                Ok((erased, false))
            }
            DerivedVectorRecord::Memories(sealed) => {
                if self.verify_through.is_some() {
                    let txn = self.db.write_txn().map_err(unavailable)?;
                    let checked = check_space_memory_vectors(&txn, &sealed).map_err(refused)?;
                    drop(txn);
                    return match checked.outcome() {
                        SpaceEntityVectorsOutcome::ExactRepeat(receipt) if receipt.lsn() == lsn => {
                            Ok((0, false))
                        }
                        _ => Err(unproven("memory vector", identity, lsn)),
                    };
                }
                if self.memory_frames.is_none() {
                    let paths = self.pin.generation().frame_paths().map_err(unavailable)?;
                    self.memory_frames = Some(MemoryFrameSink::new(paths, identity.space()));
                }
                let Some(frames) = self.memory_frames.as_ref() else {
                    return Err(scope("generation memory frames are not open"));
                };
                let txn = self.db.statement_write_txn().map_err(unavailable)?;
                self.pin
                    .require_encode_owner(&self.db, &txn, self.namespace, self.placement)?;
                commit_space_memory_vectors(txn, &sealed, keys, frames, lsn).map_err(refused)?;
                Ok((0, true))
            }
            DerivedVectorRecord::Statements(sealed) => {
                if self.verify_through.is_some() {
                    let txn = self.db.write_txn().map_err(unavailable)?;
                    let checked =
                        check_space_statement_vectors(&txn, &sealed, keys).map_err(refused)?;
                    drop(txn);
                    return match checked.outcome() {
                        SpaceEntityVectorsOutcome::ExactRepeat(receipt) if receipt.lsn() == lsn => {
                            Ok((0, false))
                        }
                        _ => Err(unproven("statement vector", identity, lsn)),
                    };
                }
                let frames = self.pin.generation().frame_paths().map_err(unavailable)?;
                let txn = self.db.write_txn().map_err(unavailable)?;
                self.pin
                    .require_encode_owner(&self.db, &txn, self.namespace, self.placement)?;
                commit_space_statement_vectors(txn, &sealed, keys, &frames, lsn)
                    .map_err(refused)?;
                Ok((0, false))
            }
        }
    }

    /// Applies one transaction; answers 1 when it is left out because its
    /// ENCODE subject's key is erased, else 0.
    fn apply_transaction(
        &mut self,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
    ) -> Result<u64, MetadataSinkError> {
        let encode_subject = transaction.operations().first();
        let keys = if let Some(record) = encode_subject {
            let body = record
                .body_for(self.pin.identity(), self.namespace)
                .map_err(scope)?;
            let Some(keys) = self.payload_keys(lsn, body.subject.map(SubjectId::from_bytes))?
            else {
                return Ok(1);
            };
            Some(keys)
        } else {
            None
        };
        let restores = transaction.members().iter().any(|member| {
            matches!(
                member.payload(),
                SpaceTransactionOperationPayload::Restore(_)
            )
        });
        let keys: &dyn SubjectDataKeys = match keys.as_ref() {
            Some(keys) if !restores => keys,
            _ => {
                self.ensure_read_keys().map_err(scope)?;
                self.entity_keys.as_ref().expect("generation read keys")
            }
        };
        let analyzer = ProcessLexicalAnalyzer::shared();
        let lexical = LexicalIndexing::new(analyzer.as_ref(), keys);
        let txn = self.generation_write_txn(lsn, keys)?;
        self.pin.commit_space_transaction_in(
            &self.db,
            txn,
            self.namespace,
            self.placement,
            lsn,
            transaction,
            Some(keys),
            Some(&lexical),
        )?;
        Ok(0)
    }

    fn verify_range(&mut self, range: &RepairRange) -> Result<(), SpaceRangeRefusal> {
        let identity = self.pin.identity();
        let namespace = self.namespace;
        let binding = self.binding;
        let effects = &range.effects;
        let custody = &self.custody;
        let transactions = range
            .transactions
            .iter()
            .map(|(lsn, bytes)| (*lsn, SpaceTransactionPayload::decode(bytes).map_err(scope)));
        self.pin
            .verify_space_range(&self.db, namespace, effects, transactions, |transaction| {
                let survivor = transaction.members().iter().find_map(|member| {
                    let SpaceTransactionOperationPayload::Encode(record) = member.payload() else {
                        return None;
                    };
                    let body = record.body_for(identity, namespace).ok()?;
                    effects.encode_survives(body.memory_id).then_some(body)
                });
                let Some(body) = survivor else {
                    return Ok(None);
                };
                let subject = body.subject.map(SubjectId::from_bytes);
                let keys = custody
                    .write(|keystore, ring| {
                        GenerationRootKeys::new(identity, keystore, ring)?
                            .replay_payload_key(binding, subject)
                    })
                    .map_err(custody_refusal)?;
                let keys: Box<dyn SubjectDataKeys> = Box::new(keys);
                Ok(Some(keys))
            })
    }

    /// The existing payload keys of a replayed record's subject. Never mints:
    /// a ring that cannot be opened is the error, except a subject erased
    /// from the generation, whose record is skipped (`None`). A subject's
    /// key is destroyed only by its erasure record, which follows every
    /// record of the subject in the space's lane and sweeps whatever they
    /// wrote.
    fn payload_keys(
        &self,
        lsn: Lsn,
        subject: Option<SubjectId>,
    ) -> Result<Option<PayloadKeys>, MetadataSinkError> {
        let identity = self.pin.identity();
        let binding = self.binding;
        let keys = self
            .custody
            .write(|keystore, ring| {
                let root = GenerationRootKeys::new(identity, keystore, ring)?;
                match PayloadKeys::replay(&root, binding, subject) {
                    Ok(keys) => Ok(Some(keys)),
                    Err(error) => match subject {
                        Some(subject)
                            if root.entity_keys(binding)?.subject_key_state(subject)
                                == SubjectKeyState::Erased =>
                        {
                            Ok(None)
                        }
                        _ => Err(error),
                    },
                }
            })
            .map_err(custody_refusal)?;
        if keys.is_none() {
            debug!(
                wal_lsn = lsn.raw(),
                generation = %identity.generation(),
                "space replay skipped a record of an erased subject"
            );
        }
        Ok(keys)
    }

    fn verify_committed(
        &self,
        lsn: Lsn,
        record: &SpaceEncodePayload,
    ) -> Result<(), MetadataSinkError> {
        let identity = self.pin.identity();
        let body = record.body_for(identity, self.namespace).map_err(scope)?;
        let expected =
            SpaceEncodeReceipt::from_payload(self.namespace, lsn, record).map_err(scope)?;
        let txn = self.db.read_txn().map_err(unavailable)?;
        let receipt =
            read_space_encode_receipt(&txn, identity, self.namespace, record.native_request_id())
                .map_err(unavailable)?;
        let rows = txn.open_table(MEMORIES_TABLE).map_err(unavailable)?;
        let memory_id = body.memory_id.to_be_bytes();
        let row = rows
            .get(memory_id)
            .map_err(unavailable)?
            .map(|row| row.value());
        let row_matches = row.is_some_and(|row| {
            row.memory_id_bytes == memory_id
                && row.namespace_id == self.namespace.raw()
                && row.space_id_bytes == <[u8; 16]>::from(identity.space())
                && row.slot_id == body.memory_id.slot()
                && row.slot_version == body.memory_id.version()
                && row.encoded_at_lsn == lsn.raw()
                && row.ingested_at == body.created_at_unix_nanos
                && row.sealed_source_context() == body.sealed_source_context
                && row.subject_bytes == body.subject
                && row.embedding_model_fp == body.embedding_model_fp
        });
        if receipt != Some(expected) || !row_matches {
            return Err(scope(
                "pending repair requires exact committed ENCODE evidence",
            ));
        }
        Ok(())
    }
}

/// Whether `subject` names a subject whose key custody cites as destroyed in
/// the generation `keys` open. The space payload key is never erased this way.
fn subject_erased(keys: &dyn SubjectDataKeys, subject: Option<SubjectId>) -> bool {
    subject.is_some_and(|subject| keys.subject_key_state(subject) == SubjectKeyState::Erased)
}

fn withdrawn_receipt_lsn(
    txn: &redb::ReadTransaction,
    identity: SpaceIdentity,
    origin: DerivationOrigin,
    body: &SpaceDerivationBody,
    source: Option<&MemoryMetadata>,
    lsn: Lsn,
) -> Result<Option<Lsn>, MetadataSinkError> {
    let refused = |error| derivation_refusal(identity, lsn, error);
    let receipt = read_space_derivation_receipt(txn, identity, origin).map_err(refused)?;
    match body {
        SpaceDerivationBody::AssertionSet(_) => Ok(receipt
            .filter(|receipt| {
                receipt.origin() == origin
                    && receipt.lsn() >= lsn
                    && receipt.extraction_revision().is_some_and(|revision| {
                        revision < lsn.raw()
                            && source.is_none_or(|row| row.encoded_at_lsn == revision)
                    })
            })
            .map(|receipt| receipt.lsn())),
        SpaceDerivationBody::TerminalSettlement(_) => {
            if receipt.is_some_and(|receipt| receipt.lsn() == lsn && !receipt.is_stale()) {
                return Ok(Some(lsn));
            }
            let DerivationOrigin::Extraction { memory_id } = origin else {
                return Ok(None);
            };
            let failed =
                brain_metadata::read_failed_derivation_lsn(txn, memory_id).map_err(refused)?;
            Ok(failed.filter(|&failed| failed == lsn))
        }
        SpaceDerivationBody::DetectionCatchUp(_) => {
            let DerivationOrigin::Extraction { memory_id } = origin else {
                return Ok(None);
            };
            let recorded =
                brain_metadata::extraction::queue::detection_catch_up_recorded(txn, memory_id, lsn)
                    .map_err(|error| refused(error.into()))?;
            Ok(recorded.then_some(lsn))
        }
        SpaceDerivationBody::AuthoredGraph(_) => Ok(None),
    }
}

/// The derivation origin a graph or assertion entry applies under.
fn derivation_origin(origin: SpaceDerivationOrigin) -> DerivationOrigin {
    match origin {
        SpaceDerivationOrigin::Extraction { memory_id } => {
            DerivationOrigin::Extraction { memory_id }
        }
        SpaceDerivationOrigin::Request {
            request_id,
            request_hash,
        } => DerivationOrigin::Request {
            request_id,
            request_digest: request_hash,
        },
    }
}

fn unproven_derivation(identity: SpaceIdentity, lsn: Lsn) -> MetadataSinkError {
    scope(format!(
        "pending repair requires exact committed derivation evidence in generation {} at lsn {}",
        identity.generation(),
        lsn.raw()
    ))
}

/// Whether `origin`'s receipt in this generation records `lsn`, with an
/// extraction origin's queue row settled.
fn derivation_committed(
    txn: &redb::ReadTransaction,
    identity: brain_storage::SpaceIdentity,
    origin: DerivationOrigin,
    lsn: Lsn,
    body: &brain_storage::wal::payload::SpaceDerivationBody,
) -> Result<bool, MetadataSinkError> {
    if let (DerivationOrigin::Extraction { memory_id }, SpaceDerivationBody::DetectionCatchUp(_)) =
        (origin, body)
    {
        return brain_metadata::extraction::queue::detection_catch_up_recorded(txn, memory_id, lsn)
            .map_err(|error| derivation_refusal(identity, lsn, error.into()));
    }
    let receipt = read_space_derivation_receipt(txn, identity, origin)
        .map_err(|error| derivation_refusal(identity, lsn, error))?;
    let queue_settled = match origin {
        DerivationOrigin::Extraction { memory_id } => {
            match txn.open_table(EXTRACTION_QUEUE_TABLE) {
                Ok(queue) => queue
                    .get(memory_id.to_be_bytes())
                    .map_err(unavailable)?
                    .is_none(),
                Err(redb::TableError::TableDoesNotExist(_)) => true,
                Err(error) => return Err(unavailable(error)),
            }
        }
        DerivationOrigin::Request { .. } => true,
    };
    let matches = receipt.is_some_and(|receipt| {
        receipt.identity() == identity && receipt.origin() == origin && receipt.lsn() == lsn
    });
    if !queue_settled || matches {
        return Ok(queue_settled && matches);
    }
    if let (
        DerivationOrigin::Extraction { memory_id },
        brain_storage::wal::payload::SpaceDerivationBody::TerminalSettlement(_),
    ) = (origin, body)
    {
        let failure = brain_metadata::read_failed_derivation_lsn(txn, memory_id)
            .map_err(|error| derivation_refusal(identity, lsn, error))?;
        return Ok(failure == Some(lsn));
    }
    Ok(false)
}

/// Storage faults are transient. A record the generation cannot apply as
/// written (a conflicting repeat, a missing entity or evidence memory, an
/// unreadable body) is corruption. A record whose keys are gone or whose
/// contents are invalid for this owner does not belong to it.
fn derivation_refusal(
    identity: brain_storage::SpaceIdentity,
    lsn: Lsn,
    error: SpaceDerivationError,
) -> MetadataSinkError {
    let detail = format!(
        "space derivation at lsn {} refused by generation {}: {error}",
        lsn.raw(),
        identity.generation()
    );
    match error {
        SpaceDerivationError::Table(_)
        | SpaceDerivationError::Storage(_)
        | SpaceDerivationError::Commit(_)
        | SpaceDerivationError::AssertionTable(
            brain_metadata::AssertionTableError::Table(_)
            | brain_metadata::AssertionTableError::Storage(_),
        )
        | SpaceDerivationError::Queue(
            ExtractionQueueError::Storage(_) | ExtractionQueueError::Table(_),
        )
        | SpaceDerivationError::Entity(EntityOpError::Storage(_) | EntityOpError::Table(_))
        | SpaceDerivationError::Statement(
            brain_metadata::statement::StatementOpError::Storage(_)
            | brain_metadata::statement::StatementOpError::Table(_),
        )
        | SpaceDerivationError::Relation(RelationOpError::Storage(_) | RelationOpError::Table(_))
        | SpaceDerivationError::Predicate(
            PredicateOpError::Storage(_) | PredicateOpError::Table(_),
        )
        | SpaceDerivationError::RelationType(
            RelationTypeOpError::Storage(_) | RelationTypeOpError::Table(_),
        )
        | SpaceDerivationError::Edge(
            brain_metadata::tables::edge::EdgeOpError::Storage(_)
            | brain_metadata::tables::edge::EdgeOpError::Table(_),
        )
        | SpaceDerivationError::Links(brain_metadata::tables::edge::ScopedEdgeError::Edge(
            brain_metadata::tables::edge::EdgeOpError::Storage(_)
            | brain_metadata::tables::edge::EdgeOpError::Table(_),
        ))
        | SpaceDerivationError::Agency(brain_metadata::attribution::AgencyReadError::Space(
            SpaceSchemaError::Storage(_) | SpaceSchemaError::Table(_),
        )) => MetadataSinkError::Transient(detail),
        SpaceDerivationError::Seal(
            MentionKeyError::NoSubjectKey
            | MentionKeyError::NoSpaceKey
            | MentionKeyError::KnowledgeBaseSubject
            | MentionKeyError::SubjectScopeMismatch,
        )
        | SpaceDerivationError::Invalid(_)
        | SpaceDerivationError::MissingLsn => MetadataSinkError::ScopeMismatch(detail),
        SpaceDerivationError::Seal(_)
        | SpaceDerivationError::Links(_)
        | SpaceDerivationError::Corruption(_)
        | SpaceDerivationError::Settlement(_)
        | SpaceDerivationError::StatementVectors(_)
        | SpaceDerivationError::Assertion(_)
        | SpaceDerivationError::AssertionTable(_)
        | SpaceDerivationError::AssertionCodec(_)
        | SpaceDerivationError::EvidenceNotFound(_)
        | SpaceDerivationError::EntityNotFound(_)
        | SpaceDerivationError::Entity(_)
        | SpaceDerivationError::Statement(_)
        | SpaceDerivationError::Relation(_)
        | SpaceDerivationError::Predicate(_)
        | SpaceDerivationError::RelationType(_)
        | SpaceDerivationError::Edge(_)
        | SpaceDerivationError::Agency(_) => MetadataSinkError::Corruption(detail),
    }
}

/// Storage faults are transient. A synced edit the generation refuses, or a
/// receipt it cannot read as written, is corruption. An edit invalid for
/// this owner does not belong to it.
/// Whether `error` refuses an edit because an entity, relation, claim or
/// memory it names is not in the generation.
fn names_absent_row(error: &SpaceEditError) -> bool {
    use brain_metadata::entity::merge::EntityMergeOpError;
    use brain_metadata::statement::StatementOpError;
    let absent_claim = |error: &StatementOpError| {
        matches!(
            error,
            StatementOpError::NotFound(_)
                | StatementOpError::UnknownSubject(_)
                | StatementOpError::UnknownObjectEntity(_)
                | StatementOpError::UnknownEvidenceMemory(_)
        )
    };
    match error {
        SpaceEditError::Entity(EntityOpError::NotFound(_))
        | SpaceEditError::EntityMerge(
            EntityMergeOpError::EntityNotFound(_)
            | EntityMergeOpError::EntityOp(EntityOpError::NotFound(_)),
        )
        | SpaceEditError::Relation(
            RelationOpError::NotFound(_) | RelationOpError::UnknownEntity(_),
        ) => true,
        SpaceEditError::Statement(error)
        | SpaceEditError::EntityMerge(EntityMergeOpError::StatementOp(error)) => {
            absent_claim(error)
        }
        _ => false,
    }
}

fn edit_refusal(
    identity: brain_storage::SpaceIdentity,
    lsn: Lsn,
    error: SpaceEditError,
) -> MetadataSinkError {
    use brain_metadata::statement::StatementOpError;
    let detail = format!(
        "space edit at lsn {} refused by generation {}: {error}",
        lsn.raw(),
        identity.generation()
    );
    match error {
        SpaceEditError::Table(_)
        | SpaceEditError::Storage(_)
        | SpaceEditError::Commit(_)
        | SpaceEditError::LexicalChange(_)
        | SpaceEditError::Statement(StatementOpError::Storage(_) | StatementOpError::Table(_)) => {
            MetadataSinkError::Transient(detail)
        }
        SpaceEditError::Invalid(_) | SpaceEditError::MissingLsn => {
            MetadataSinkError::ScopeMismatch(detail)
        }
        SpaceEditError::Refused(_)
        | SpaceEditError::Corruption(_)
        | SpaceEditError::Projection(_)
        | SpaceEditError::Statement(_)
        | SpaceEditError::Entity(_)
        | SpaceEditError::EntityMerge(_)
        | SpaceEditError::MergeProposal(_)
        | SpaceEditError::Relation(_) => MetadataSinkError::Corruption(detail),
    }
}

/// Storage faults are transient. A batch the generation cannot count as
/// written (a conflicting repeat, an unreadable stored row or receipt) is
/// corruption. A batch invalid for this owner does not belong to it.
fn usage_refusal(
    identity: brain_storage::SpaceIdentity,
    lsn: Lsn,
    error: SpaceUsageError,
) -> MetadataSinkError {
    let detail = format!(
        "space usage at lsn {} refused by generation {}: {error}",
        lsn.raw(),
        identity.generation()
    );
    match error {
        SpaceUsageError::Table(_) | SpaceUsageError::Storage(_) | SpaceUsageError::Commit(_) => {
            MetadataSinkError::Transient(detail)
        }
        SpaceUsageError::Corruption(
            SpaceUsageCorruption::ConflictingRepeat
            | SpaceUsageCorruption::ReceiptEncoding
            | SpaceUsageCorruption::WrongOwner
            | SpaceUsageCorruption::RequestKeyMismatch
            | SpaceUsageCorruption::RowEncoding,
        ) => MetadataSinkError::Corruption(detail),
        SpaceUsageError::Invalid(_) | SpaceUsageError::MissingLsn => {
            MetadataSinkError::ScopeMismatch(detail)
        }
    }
}

/// Storage faults are transient. A change the generation cannot apply as its
/// lane applied it (a refusal, a conflicting repeat, an unreadable receipt or
/// stored schema) is corruption. A change invalid for this owner does not
/// belong to it.
fn schema_refusal(
    identity: brain_storage::SpaceIdentity,
    lsn: Lsn,
    error: SpaceSchemaError,
) -> MetadataSinkError {
    use brain_metadata::schema::apply::SchemaApplyError;
    use brain_metadata::schema::store::{EffectiveSchemaError, SchemaStoreError};
    use brain_metadata::space_schema::SchemaRebuildError;
    let detail = format!(
        "space schema at lsn {} refused by generation {}: {error}",
        lsn.raw(),
        identity.generation()
    );
    match error {
        SpaceSchemaError::Table(_)
        | SpaceSchemaError::Storage(_)
        | SpaceSchemaError::Commit(_)
        | SpaceSchemaError::Registry(SchemaApplyError::Storage(_) | SchemaApplyError::Table(_))
        | SpaceSchemaError::Rebuild(
            SchemaRebuildError::Storage(_)
            | SchemaRebuildError::Table(_)
            | SchemaRebuildError::Queue(_),
        )
        | SpaceSchemaError::ActiveSchema(EffectiveSchemaError::Store(
            SchemaStoreError::Storage(_)
            | SchemaStoreError::Table(_)
            | SchemaStoreError::Transaction(_),
        )) => MetadataSinkError::Transient(detail),
        SpaceSchemaError::Refused(_)
        | SpaceSchemaError::ActiveSchema(_)
        | SpaceSchemaError::Effective(_)
        | SpaceSchemaError::System(_)
        | SpaceSchemaError::Body(_)
        | SpaceSchemaError::Activation(_)
        | SpaceSchemaError::Rebuild(_)
        | SpaceSchemaError::Registry(_)
        | SpaceSchemaError::Corruption(_)
        | SpaceSchemaError::UnknownPredicate(_)
        | SpaceSchemaError::Predicate(_)
        | SpaceSchemaError::Statement(_)
        | SpaceSchemaError::RelationType(_)
        | SpaceSchemaError::Relation(_) => MetadataSinkError::Corruption(detail),
        SpaceSchemaError::Invalid(_) | SpaceSchemaError::MissingLsn => {
            MetadataSinkError::ScopeMismatch(detail)
        }
    }
}

/// A pending repair whose `kind` record at `lsn` is not applied with the
/// same content.
fn unproven(kind: &str, identity: brain_storage::SpaceIdentity, lsn: Lsn) -> MetadataSinkError {
    scope(format!(
        "pending repair requires exact committed {kind} evidence in generation {} at lsn {}",
        identity.generation(),
        lsn.raw()
    ))
}

/// Storage faults are transient. Conflicting repeats, unreadable receipts or
/// edge keys, invalid link counts, dangling count evidence, and count rebuild
/// refusals are corruption. Invalid batches and missing LSNs are scope mismatches.
fn link_refusal(
    identity: brain_storage::SpaceIdentity,
    lsn: Lsn,
    error: SpaceLinkError,
) -> MetadataSinkError {
    use brain_metadata::tables::edge::{EdgeOpError, ScopedEdgeError};
    use brain_metadata::{MemoryCountError, SimilarityCalibrationError};

    let detail = format!(
        "space link at lsn {} refused by generation {}: {error}",
        lsn.raw(),
        identity.generation()
    );
    match error {
        SpaceLinkError::Table(_)
        | SpaceLinkError::Storage(_)
        | SpaceLinkError::Commit(_)
        | SpaceLinkError::Edge(EdgeOpError::Storage(_) | EdgeOpError::Table(_))
        | SpaceLinkError::Counts(
            ScopedEdgeError::Edge(EdgeOpError::Storage(_) | EdgeOpError::Table(_))
            | ScopedEdgeError::Counts(
                MemoryCountError::Table(_)
                | MemoryCountError::Storage(_)
                | MemoryCountError::Edge(EdgeOpError::Storage(_) | EdgeOpError::Table(_)),
            ),
        )
        | SpaceLinkError::Calibration(
            SimilarityCalibrationError::Table(_) | SimilarityCalibrationError::Storage(_),
        ) => MetadataSinkError::Transient(detail),
        SpaceLinkError::Calibration(SimilarityCalibrationError::Corrupt(_))
        | SpaceLinkError::Corruption(
            SpaceLinkCorruption::ConflictingRepeat
            | SpaceLinkCorruption::WrongOwner
            | SpaceLinkCorruption::ReceiptEncoding
            | SpaceLinkCorruption::Settlement(_),
        )
        | SpaceLinkError::Edge(EdgeOpError::KeyDecode(_))
        | SpaceLinkError::Counts(
            ScopedEdgeError::WrongSpace
            | ScopedEdgeError::Edge(EdgeOpError::KeyDecode(_))
            | ScopedEdgeError::Counts(
                MemoryCountError::Overflow(_)
                | MemoryCountError::ForeignGeneration
                | MemoryCountError::MergeRedirectCycle(_)
                | MemoryCountError::DanglingEvidence { .. }
                | MemoryCountError::MissingRebuildBank
                | MemoryCountError::StaleRebuildCursor
                | MemoryCountError::RevisionMoved
                | MemoryCountError::RecordsOwner(_)
                | MemoryCountError::Edge(EdgeOpError::KeyDecode(_)),
            ),
        ) => MetadataSinkError::Corruption(detail),
        SpaceLinkError::Invalid(_) | SpaceLinkError::MissingLsn => {
            MetadataSinkError::ScopeMismatch(detail)
        }
    }
}

/// Storage and frame I/O faults are transient. A record the generation
/// cannot apply as written (a conflicting repeat, a body or stored row that
/// does not decode) is corruption. A record whose keys are gone, or that is
/// invalid for this owner, does not belong to it.
fn entity_vectors_refusal(
    identity: brain_storage::SpaceIdentity,
    lsn: Lsn,
    error: SpaceEntityVectorsError,
) -> MetadataSinkError {
    use brain_metadata::SimilarityCalibrationError;
    let detail = format!(
        "space entity vectors at lsn {} refused by generation {}: {error}",
        lsn.raw(),
        identity.generation()
    );
    match error {
        SpaceEntityVectorsError::Table(_)
        | SpaceEntityVectorsError::Storage(_)
        | SpaceEntityVectorsError::Commit(_)
        | SpaceEntityVectorsError::Frame(_)
        | SpaceEntityVectorsError::LinkQueue(_)
        | SpaceEntityVectorsError::Calibration(
            SimilarityCalibrationError::Table(_) | SimilarityCalibrationError::Storage(_),
        )
        | SpaceEntityVectorsError::Entity(EntityOpError::Storage(_) | EntityOpError::Table(_)) => {
            MetadataSinkError::Transient(detail)
        }
        SpaceEntityVectorsError::Seal(_)
        | SpaceEntityVectorsError::NameTag(_)
        | SpaceEntityVectorsError::MissingLsn => MetadataSinkError::ScopeMismatch(detail),
        SpaceEntityVectorsError::Invalid(_)
        | SpaceEntityVectorsError::Corruption(
            SpaceEntityVectorsCorruption::ConflictingRepeat
            | SpaceEntityVectorsCorruption::WrongOwner
            | SpaceEntityVectorsCorruption::ReceiptEncoding
            | SpaceEntityVectorsCorruption::PointerEncoding
            | SpaceEntityVectorsCorruption::FrameRow
            | SpaceEntityVectorsCorruption::AbsentSegment { .. }
            | SpaceEntityVectorsCorruption::PlacementIndex,
        )
        | SpaceEntityVectorsError::Unreadable
        | SpaceEntityVectorsError::Entity(_)
        | SpaceEntityVectorsError::Segment(_)
        | SpaceEntityVectorsError::FrameBody(_)
        | SpaceEntityVectorsError::Pointer(_)
        | SpaceEntityVectorsError::ReclaimWatch(_)
        | SpaceEntityVectorsError::MemoryFrame(_)
        | SpaceEntityVectorsError::Calibration(SimilarityCalibrationError::Corrupt(_))
        | SpaceEntityVectorsError::Settlement(_) => MetadataSinkError::Corruption(detail),
    }
}

/// A refused key lookup does not belong to this owner; custody that cannot
/// be reached is transient.
/// A replayed subject erasure that did not complete refuses the boot: an
/// ownership refusal as itself, a custody refusal as custody refuses, any
/// other failure as retryable.
fn erase_refusal(lsn: Lsn, error: SubjectEraseError) -> MetadataSinkError {
    match error {
        SubjectEraseError::Owner(refusal) => refusal,
        SubjectEraseError::Destroy(error) | SubjectEraseError::Sweep(error) => {
            custody_refusal(error)
        }
        other => MetadataSinkError::Transient(format!(
            "space subject erasure at lsn {} failed in {}: {other}",
            lsn.raw(),
            other.step()
        )),
    }
}

fn custody_refusal(error: CustodyError) -> MetadataSinkError {
    match error {
        CustodyError::Key(error) => scope(error),
        CustodyError::Lost(lost) => MetadataSinkError::CustodyUnavailable(lost.to_string()),
        CustodyError::Faulted(_) | CustodyError::Uncertain(_) => unavailable(error),
    }
}

fn scope(error: impl std::fmt::Display) -> MetadataSinkError {
    MetadataSinkError::ScopeMismatch(error.to_string())
}

fn unavailable(error: impl std::fmt::Display) -> MetadataSinkError {
    MetadataSinkError::Transient(error.to_string())
}

/// A namespace whose existing custody does not open refuses the record under
/// that cause, naming the keystore or replica path that refused.
fn custody_unavailable(error: CustodyOpenError) -> MetadataSinkError {
    MetadataSinkError::CustodyUnavailable(error.to_string())
}

/// Why a derivation record's replay stopped: the store or its owner, or the
/// record itself.
enum ReplayFault {
    Sink(MetadataSinkError),
    Derivation(SpaceDerivationError),
}

impl From<MetadataSinkError> for ReplayFault {
    fn from(error: MetadataSinkError) -> Self {
        Self::Sink(error)
    }
}

impl From<SpaceDerivationError> for ReplayFault {
    fn from(error: SpaceDerivationError) -> Self {
        Self::Derivation(error)
    }
}

#[cfg(test)]
pub use tests::{
    check_configured_space_grace, with_booted_sibling_spaces, with_retired_replay_proof,
};

#[cfg(test)]
mod tests {
    use brain_metadata::{commit_space_derivations, SpaceDerivation};

    use std::io::{self, Read, Write as _};
    use std::os::unix::{
        net::{UnixListener, UnixStream},
        process::ExitStatusExt,
    };
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command};
    use std::time::{Duration, Instant};

    use brain_core::{
        EdgeKind, EdgeKindRef, EdgeOrigin, MemoryId, MemoryKind, NodeRef, RequestId, Salience,
        SessionId, SpaceId, TrustTier, TxnId,
    };
    use brain_crypto::{FileReplica, KeyId, Keystore};
    use brain_metadata::{
        tables::{
            edge,
            fingerprint::{content_hash, fingerprint_key, FingerprintEntry, FINGERPRINTS_TABLE},
            memory::{
                flags, space_timeline_key, MemoryMetadata, MemorySubject,
                MEMORIES_BY_SPACE_TIMELINE_TABLE,
            },
            memory_artifacts::ArtifactSectionData,
            memory_payload::{
                artifact_outputs_in_write, keying_in_write, put_artifact_sections, put_text,
            },
            text::TEXTS_TABLE,
            vector_pointer::MEMORY_VECTOR_POINTERS_TABLE,
        },
        ContentHitRequest, GenerationKeyScope, GenerationPayloadKey, RowScope, SpacePlacements,
        SpaceProvisionOutcome, SpacePublicationContinuation, SpaceRecordsError, SpaceTxnReceipt,
        StagedSpaceRegistration, TextReader,
    };
    use brain_ops::write::{Phase, SpaceEncodeIntent, Write, WriteId};
    use brain_ops::{DispatchOutcome, OpError, RequestCaller};
    use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
    use brain_protocol::ops::memory::{RecallRequest, RecallScopeWire};
    use brain_protocol::shared::enums::RetrieverNameWire;
    use brain_protocol::MemoryInspectRequest;
    use brain_storage::recovery::{MetadataSink, RecoveryError};
    use brain_storage::wal::payload::{
        EdgePayload, ForgetMode, ForgetPayload, ForgetReason, LinkPayload,
        SpaceTransactionOperation, SpaceTransactionPayload, TxnAbortPayload, UnlinkPayload,
    };
    use brain_storage::wal::{
        CheckpointBeginPayload, CheckpointEndPayload, Wal, WalPayload, WalRecord,
    };
    use brain_storage::{NamespaceCatalog, NamespacePaths, ShardPaths, SpaceIdentity};
    use redb::ReadableTable;

    use super::*;
    use crate::shard::{spawn_shard, DispatchError, ShardError, ShardSpawnConfig};

    const SHARD: [u8; 16] = [1; 16];
    const MODEL: [u8; 16] = [9; 16];
    const LIMIT: NonZeroU64 = NonZeroU64::new(2).unwrap();
    const CACHE: NonZeroUsize = NonZeroUsize::new(4 * 1024 * 1024).unwrap();
    const REPAIR_CAPACITY: NonZeroUsize = NonZeroUsize::new(8).unwrap();

    struct Fixture {
        root: tempfile::TempDir,
        layout: ShardPaths,
        catalog: Arc<NamespaceCatalog>,
        paths: NamespacePaths,
        namespace: NamespaceId,
        custody: Arc<KeystoreKeySources>,
    }

    impl Fixture {
        fn receipt_path(&self) -> PathBuf {
            self.layout.receipts_db()
        }

        fn receipt_store(&self, metadata: &MetadataDb) -> Arc<ReceiptStore> {
            let path = self.receipt_path();
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let capacity = NonZeroU64::new(ReceiptStore::BATCH_LIMIT as u64).unwrap();
            // Keep fixture receipts live while the crash image is inspected and replayed.
            let ttl = NonZeroU64::MAX;
            Arc::new(
                ReceiptStore::open(&path, capacity, ttl, metadata.checkpoint_durability()).unwrap(),
            )
        }

        fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            let shard_root = root.path().join("0");
            brain_storage::ensure_dirs(&shard_root).unwrap();
            let layout = ShardPaths::at(&shard_root);
            let custody = Arc::new(fixture_custody(root.path()));
            let shared = Arc::new(MetadataDb::open(layout.metadata_db()).unwrap());
            let write = shared.write_txn().unwrap();
            let namespace =
                brain_metadata::namespace::namespace_intern_or_get(&write, "replay", 1).unwrap();
            write.commit().unwrap();
            let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
            let catalog = stores.catalog().clone();
            let paths = catalog.lookup(namespace).unwrap();
            std::fs::create_dir_all(paths.root()).unwrap();
            let control = MetadataDb::open(paths.metadata_db()).unwrap();
            SpacePlacements::new(control.db(), paths.uuid(), LIMIT)
                .unwrap()
                .initialize()
                .unwrap();
            std::fs::write(layout.shard_uuid(), SHARD).unwrap();
            Self {
                root,
                layout,
                catalog,
                paths,
                namespace,
                custody,
            }
        }

        fn payload(&self, number: u8, text: &str) -> SpaceEncodePayload {
            self.payload_with_dedup(number, text, false)
        }

        fn payload_with_dedup(
            &self,
            number: u8,
            text: &str,
            deduplicate: bool,
        ) -> SpaceEncodePayload {
            self.payload_with_vector(number, text, deduplicate, [0.25; brain_core::VECTOR_DIM])
        }

        fn payload_with_vector(
            &self,
            number: u8,
            text: &str,
            deduplicate: bool,
            vector: [f32; brain_core::VECTOR_DIM],
        ) -> SpaceEncodePayload {
            let space = SpaceId::from([number; 16]);
            let control = MetadataDb::open(self.paths.metadata_db()).unwrap();
            let generation = if self.paths.spaces_keystore().is_file() {
                self.custody.open_generation_custody_existing(&self.paths)
            } else {
                self.custody.initialize_generation_custody(&self.paths)
            }
            .unwrap();
            let (_, mut generation, ring) = generation.into_parts();
            let (keystore, ring) = (&mut generation, ring.as_ref());
            let mut publication = SpacePublicationContinuation::new(
                &control,
                &self.catalog,
                self.namespace,
                keystore,
                ring,
                CACHE,
                LIMIT,
            )
            .unwrap();
            let registration = StagedSpaceRegistration::new(
                self.paths.uuid(),
                space,
                [5; 16],
                10,
                "replay target".into(),
                None,
            )
            .unwrap();
            let SpaceProvisionOutcome::Published(receipt) =
                publication.provision_first(registration).unwrap()
            else {
                panic!("fresh generation should publish");
            };
            let active = publication
                .active_after_publication(receipt)
                .unwrap()
                .placement();
            let identity = active.intent().identity();
            let PlacementState::Active(evidence) = active.state() else {
                panic!("placement should be active");
            };
            let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
            assert!(GenerationRootKeys::new(identity, keystore, ring)
                .unwrap()
                .replay_payload_key(binding, None)
                .is_err());
            drop(control);

            let scope = GenerationKeyScope::new(identity).unwrap();
            let names = scope.names();
            let replica_path = self
                .root
                .path()
                .join("replica")
                .join(self.paths.uuid().to_string())
                .join("spaces");
            let replica = Arc::new(FileReplica::open_existing(&replica_path).unwrap());
            let mut key_store = Keystore::open_existing_generation(
                &self.paths.spaces_keystore(),
                replica,
                self.custody.verifier(),
            )
            .unwrap();
            let key_id = KeyId::space_payload_key(names.namespace(), names.space());
            let material = brain_crypto::generate_data_key().unwrap();
            key_store
                .wrap_data_key(
                    ring,
                    names.namespace(),
                    names.space(),
                    key_id,
                    material.as_slice(),
                )
                .unwrap();
            drop(key_store);
            drop(generation);

            let generation = self
                .custody
                .open_generation_custody_existing(&self.paths)
                .unwrap();
            let (_, mut generation, ring) = generation.into_parts();
            let (keystore, ring) = (&mut generation, ring.as_ref());
            let keys = GenerationRootKeys::new(identity, keystore, ring)
                .unwrap()
                .replay_payload_key(binding, None)
                .unwrap();
            self.encode_payload(
                identity,
                &keys,
                space,
                self.memory(),
                RequestId::from([4; 16]),
                text,
                deduplicate,
                vector,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_payload(
            &self,
            identity: SpaceIdentity,
            keys: &GenerationPayloadKey,
            space: SpaceId,
            memory: MemoryId,
            request: RequestId,
            text: &str,
            deduplicate: bool,
            vector: [f32; brain_core::VECTOR_DIM],
        ) -> SpaceEncodePayload {
            let write = Write::single(
                WriteId::from_request(request, space),
                space,
                Phase::UpsertMemory {
                    source_context: None,
                    id: memory,
                    text: text.into(),
                    vector: Some(Box::new(vector)),
                    kind: MemoryKind::Episodic,
                    salience: Salience::default(),
                    session_id: SessionId(2),
                    subject: None,
                    tier: TrustTier::Observed,
                    ingested_at: 11,
                    arena_slot: memory.slot(),
                    embedding_model_fp: MODEL,
                    content_hash: deduplicate.then(|| content_hash(text)),
                    deduplicate,
                },
            )
            .with_namespace(self.namespace)
            .with_request_hash([6; 32]);
            let intent = SpaceEncodeIntent::new(identity, &self.catalog, request, write).unwrap();
            brain_ops::writer::wal_map::space_encode_to_wal_payload(&intent, keys).unwrap()
        }

        fn memory(&self) -> MemoryId {
            MemoryId::pack(self.namespace.raw(), 40, 1)
        }

        fn write_wal(&self, records: Vec<WalRecord>) {
            let wal_root = self.layout.wal_dir();
            glommio::LocalExecutorBuilder::default()
                .spawn(move || async move {
                    let wal = Wal::create(wal_root, SHARD).await.unwrap();
                    for (index, record) in records.into_iter().enumerate() {
                        assert_eq!(wal.append(record).await.unwrap(), Lsn(index as u64 + 1));
                    }
                    wal.shutdown().await.unwrap();
                })
                .unwrap()
                .join()
                .unwrap();
        }

        fn spawn_config(&self, dispatcher: Arc<dyn brain_embed::Dispatcher>) -> ShardSpawnConfig {
            ShardSpawnConfig::new(self.root.path(), dispatcher)
                .with_key_sources(self.custody.clone())
                .with_generation_custody(Some(self.custody.clone()))
        }
    }

    fn fixture_custody(root: &Path) -> KeystoreKeySources {
        let config = crate::config::KeystoreConfig {
            dir: Some(root.join("deployment-keys")),
            replica_dir: Some(root.join("replica")),
            signing_seed: None,
        };
        super::super::keys::open(&config, root, None).unwrap()
    }

    /// Commits as the live path does: the postings are filed with the row.
    trait IndexedCommit {
        fn commit_encode_indexed(
            &self,
            db: &MetadataDb,
            namespace: NamespaceId,
            active: SpacePlacement,
            lsn: Lsn,
            record: &SpaceEncodePayload,
            keys: &dyn SubjectDataKeys,
        ) -> Result<SpaceEncodeReceipt, MetadataSinkError>;

        fn commit_transaction_indexed(
            &self,
            db: &MetadataDb,
            namespace: NamespaceId,
            active: SpacePlacement,
            lsn: Lsn,
            transaction: &SpaceTransactionPayload,
            keys: &dyn SubjectDataKeys,
        ) -> Result<Vec<SpaceEncodeReceipt>, MetadataSinkError>;
    }

    impl IndexedCommit for PublishedSpaceRecords {
        fn commit_encode_indexed(
            &self,
            db: &MetadataDb,
            namespace: NamespaceId,
            active: SpacePlacement,
            lsn: Lsn,
            record: &SpaceEncodePayload,
            keys: &dyn SubjectDataKeys,
        ) -> Result<SpaceEncodeReceipt, MetadataSinkError> {
            let lexical = LexicalIndexing::new(&ProcessLexicalAnalyzer, keys);
            self.commit_space_encode_indexed(
                db,
                namespace,
                active,
                lsn,
                record,
                keys,
                Some(&lexical),
            )
        }

        fn commit_transaction_indexed(
            &self,
            db: &MetadataDb,
            namespace: NamespaceId,
            active: SpacePlacement,
            lsn: Lsn,
            transaction: &SpaceTransactionPayload,
            keys: &dyn SubjectDataKeys,
        ) -> Result<Vec<SpaceEncodeReceipt>, MetadataSinkError> {
            let lexical = LexicalIndexing::new(&ProcessLexicalAnalyzer, keys);
            self.commit_space_transaction_indexed(
                db,
                namespace,
                active,
                lsn,
                transaction,
                keys,
                Some(&lexical),
            )
        }
    }

    const POSTINGS_SUBJECT: [u8; 16] = [0x5A; 16];

    impl Fixture {
        /// Publish a generation for `number` holding no payload ring.
        fn provisioned(&self, number: u8) -> (SpaceIdentity, GenerationBindingId) {
            let control = MetadataDb::open(self.paths.metadata_db()).unwrap();
            let generation = if self.paths.spaces_keystore().is_file() {
                self.custody.open_generation_custody_existing(&self.paths)
            } else {
                self.custody.initialize_generation_custody(&self.paths)
            }
            .unwrap();
            let (_, mut generation, ring) = generation.into_parts();
            let (keystore, ring) = (&mut generation, ring.as_ref());
            let mut publication = SpacePublicationContinuation::new(
                &control,
                &self.catalog,
                self.namespace,
                keystore,
                ring,
                CACHE,
                LIMIT,
            )
            .unwrap();
            let registration = StagedSpaceRegistration::new(
                self.paths.uuid(),
                SpaceId::from([number; 16]),
                [5; 16],
                10,
                "replay target".into(),
                None,
            )
            .unwrap();
            let SpaceProvisionOutcome::Published(receipt) =
                publication.provision_first(registration).unwrap()
            else {
                panic!("fresh generation should publish");
            };
            let active = publication
                .active_after_publication(receipt)
                .unwrap()
                .placement();
            let PlacementState::Active(evidence) = active.state() else {
                panic!("placement should be active");
            };
            (
                active.intent().identity(),
                GenerationBindingId::from_bytes(evidence.key_binding()).unwrap(),
            )
        }

        /// A subject-attributed ENCODE sealed under the subject ring, and
        /// under the space ring too when `admit_space`.
        fn subject_payload(
            &self,
            number: u8,
            text: &str,
            admit_space: bool,
        ) -> (SpaceEncodePayload, GenerationBindingId, SpaceIdentity) {
            let (identity, binding) = self.provisioned(number);
            let subject = SubjectId::from_bytes(POSTINGS_SUBJECT);
            let generation = self
                .custody
                .open_generation_custody_existing(&self.paths)
                .unwrap();
            let (_, mut generation, ring) = generation.into_parts();
            let (keystore, ring) = (&mut generation, ring.as_ref());
            let mut source = GenerationRootKeys::new(identity, keystore, ring).unwrap();
            let keys: Box<dyn SubjectDataKeys> = if admit_space {
                Box::new(PayloadKeys::admit(&mut source, binding, Some(subject)).unwrap())
            } else {
                Box::new(source.admit_payload_key(binding, Some(subject)).unwrap())
            };
            let space = SpaceId::from([number; 16]);
            let request = RequestId::from([4; 16]);
            let memory = self.memory();
            let write = Write::single(
                WriteId::from_request(request, space),
                space,
                Phase::UpsertMemory {
                    source_context: None,
                    id: memory,
                    text: text.into(),
                    vector: Some(Box::new([0.25; brain_core::VECTOR_DIM])),
                    kind: MemoryKind::Episodic,
                    salience: Salience::default(),
                    session_id: SessionId(2),
                    subject: Some(MemorySubject::new(subject).unwrap()),
                    tier: TrustTier::Observed,
                    ingested_at: 11,
                    arena_slot: memory.slot(),
                    embedding_model_fp: MODEL,
                    content_hash: None,
                    deduplicate: false,
                },
            )
            .with_namespace(self.namespace)
            .with_request_hash([6; 32]);
            let intent = SpaceEncodeIntent::new(identity, &self.catalog, request, write).unwrap();
            let payload =
                brain_ops::writer::wal_map::space_encode_to_wal_payload(&intent, keys.as_ref())
                    .unwrap();
            (payload, binding, identity)
        }

        fn space_ring_present(
            &self,
            identity: SpaceIdentity,
            binding: GenerationBindingId,
        ) -> bool {
            let generation = self
                .custody
                .open_generation_custody_existing(&self.paths)
                .unwrap();
            let (_, mut generation, ring) = generation.into_parts();
            let (keystore, ring) = (&mut generation, ring.as_ref());
            GenerationRootKeys::new(identity, keystore, ring)
                .unwrap()
                .replay_payload_key(binding, None)
                .is_ok()
        }
    }

    #[test]
    fn postings_subject_write_admits_space_ring() {
        let fixture = Fixture::new();
        let (identity, binding) = fixture.provisioned(3);
        assert!(!fixture.space_ring_present(identity, binding));
        let subject = SubjectId::from_bytes(POSTINGS_SUBJECT);
        let generation = fixture
            .custody
            .open_generation_custody_existing(&fixture.paths)
            .unwrap();
        let (_, mut generation, ring) = generation.into_parts();
        let (keystore, ring) = (&mut generation, ring.as_ref());
        let mut source = GenerationRootKeys::new(identity, keystore, ring).unwrap();
        let keys = PayloadKeys::admit(&mut source, binding, Some(subject)).unwrap();
        assert!(keys.holds_subject(subject));
        assert!(keys.holds_space_payload_key());
        // The lexical lane asks the recall key source for `None`; it is the
        // space ring the write just admitted.
        assert!(source
            .replay_payload_key(binding, None)
            .unwrap()
            .holds_space_payload_key());
    }

    #[test]
    fn postings_replay_never_mints_space_ring() {
        let fixture = Fixture::new();
        let (payload, binding, identity) = fixture.subject_payload(3, "alpha beta", false);
        assert!(!fixture.space_ring_present(identity, binding));
        let subject = SubjectId::from_bytes(POSTINGS_SUBJECT);
        {
            let generation = fixture
                .custody
                .open_generation_custody_existing(&fixture.paths)
                .unwrap();
            let (_, mut generation, ring) = generation.into_parts();
            let (keystore, ring) = (&mut generation, ring.as_ref());
            let source = GenerationRootKeys::new(identity, keystore, ring).unwrap();
            assert!(PayloadKeys::replay(&source, binding, Some(subject)).is_err());
        }
        fixture.write_wal(vec![payload.wal_record()]);
        match spawn_shard(
            0,
            fixture.spawn_config(crate::shard::tests::stub_dispatcher()),
        ) {
            Err(ShardError::Recovery(RecoveryError::SinkError {
                lsn: 1,
                source: MetadataSinkError::ScopeMismatch(cause),
            })) => assert!(!cause.is_empty(), "the refusal names its cause"),
            Err(error) => panic!("unexpected startup refusal: {error}"),
            Ok(_) => panic!("replay accepted a write whose space ring is unavailable"),
        }
        assert!(!fixture.space_ring_present(identity, binding));
    }

    #[test]
    fn postings_subject_encode_replays_to_identical_postings() {
        let fixture = Fixture::new();
        let text = "alpha beta gamma";
        let (payload, binding, identity) = fixture.subject_payload(3, text, true);
        assert!(fixture.space_ring_present(identity, binding));
        fixture.write_wal(vec![payload.wal_record()]);
        let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder)))
            .unwrap_or_else(|error| panic!("replay failed: {error}"));
        drop(handle);
        joiner.join().unwrap();

        let (pin, _, keys) = select_fixture_generation(fixture.root.path(), fixture.namespace, 3);
        let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
        let txn = db.read_txn().unwrap();
        let key = brain_metadata::lexical_key(
            &txn,
            Some(&keys),
            fixture.namespace.raw(),
            identity.space(),
        )
        .unwrap();
        let reader = brain_metadata::PostingsReader::open(&txn).unwrap();
        let mut terms = brain_index::tantivy_shard::tokenizer::lexical_terms(text);
        terms.sort();
        terms.dedup();
        assert!(!terms.is_empty());
        for term in &terms {
            let filed = reader
                .memories(&key.digest(term))
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            assert_eq!(filed, vec![fixture.memory()], "term {term}");
        }
        let absent = reader
            .memories(&key.digest("zzzabsent"))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert!(absent.is_empty());
    }

    #[test]
    fn exact_space_startup_recovery_commits_then_refuses_a_stale_generation() {
        let fixture = Fixture::new();
        let expected = "durable exact-space replay";
        let payload = fixture.payload(3, expected);
        let identity = payload.identity();
        let request = payload.native_request_id();
        let memory = fixture.memory();
        let stale =
            SpaceIdentity::new(identity.namespace(), identity.space(), SpaceId::new().0).unwrap();
        let stale_record = SpaceEncodePayload::new(
            stale,
            request,
            payload
                .body_for(identity, fixture.namespace)
                .unwrap()
                .clone(),
        )
        .unwrap()
        .wal_record();
        fixture.write_wal(vec![payload.wal_record(), stale_record]);

        for _ in 0..2 {
            match spawn_shard(
                0,
                fixture.spawn_config(crate::shard::tests::stub_dispatcher()),
            ) {
                Err(ShardError::Recovery(RecoveryError::SinkError {
                    lsn: 2,
                    source: MetadataSinkError::ScopeMismatch(_),
                })) => {}
                Err(error) => panic!("unexpected startup refusal: {error}"),
                Ok(_) => panic!("startup accepted a stale generation"),
            }
            let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
            assert_eq!(MetadataSink::durable_lsn(&shared), 0);
        }

        let control = MetadataDb::open(fixture.paths.metadata_db()).unwrap();
        let generation = fixture
            .custody
            .open_generation_custody_existing(&fixture.paths)
            .unwrap();
        let (_, mut generation, ring) = generation.into_parts();
        let (keystore, ring) = (&mut generation, ring.as_ref());
        let selected = select_active_space(
            &control,
            &fixture.catalog,
            fixture.namespace,
            identity.space(),
            keystore,
            ring,
            LIMIT,
        )
        .unwrap();
        let PlacementState::Active(evidence) = selected.placement().state() else {
            panic!("placement should be active");
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
        let keys = GenerationRootKeys::new(identity, keystore, ring)
            .unwrap()
            .replay_payload_key(binding, None)
            .unwrap();
        let (db, pin) = selected.pin().unwrap().open_clean_pinned(CACHE).unwrap();
        let txn = db.read_txn().unwrap();
        let receipt =
            brain_metadata::read_space_encode_receipt(&txn, identity, fixture.namespace, request)
                .unwrap()
                .unwrap();
        assert_eq!(receipt.lsn(), Lsn(1));
        assert_eq!(receipt.memory_id(), memory);
        let memories = txn
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .unwrap();
        let row = memories.get(memory.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.encoded_at_lsn, 1);
        let reader = TextReader::open(
            &txn,
            Some(&keys),
            RowScope::new(fixture.namespace, identity.space()),
        )
        .unwrap();
        assert_eq!(
            reader.get_string_of_row(&row).unwrap().as_deref(),
            Some(expected)
        );
        assert_eq!(
            brain_metadata::memory_frames::read_generation_memory_frame(
                pin.generation(),
                &txn,
                fixture.namespace,
                &row,
                &keys,
            )
            .unwrap(),
            Some([0.25; brain_core::VECTOR_DIM]),
        );
    }

    /// Replay refuses a missing destruction-log replica and names its path.
    /// Startup quarantines that namespace and preserves its unapplied record.
    #[test]
    fn startup_quarantines_a_namespace_with_a_missing_custody_replica() {
        use crate::shard::quarantine::HeldRecords;
        use std::os::unix::fs::PermissionsExt;

        let fixture = Fixture::new();
        let payload = fixture.payload(3, "written before the replica was lost");
        fixture.write_wal(vec![payload.wal_record()]);
        let record = WalReader::open(fixture.layout.wal_dir(), SHARD)
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let replica = fixture
            .root
            .path()
            .join("replica")
            .join(fixture.paths.uuid().to_string());
        std::fs::remove_dir_all(&replica).unwrap();
        let spaces_replica = replica.join("spaces");
        for _ in 0..2 {
            let stores = stores_of(&fixture);
            let mut arena = ArenaFile::open(fixture.layout.arena(), SHARD, 16).unwrap();
            match ReconciledSpaceWal::reconcile(
                &mut arena,
                fixture.layout.clone(),
                SHARD,
                &stores,
                &fixture.receipt_store(stores.shared()),
                Some(fixture.custody.clone()),
                &Arc::new(crate::shard::quarantine::Quarantine::empty()),
                REPAIR_CAPACITY,
            ) {
                Err(ShardError::Recovery(RecoveryError::SinkError {
                    lsn: 1,
                    source: MetadataSinkError::CustodyUnavailable(reason),
                })) => {
                    assert!(reason.contains("keystore.replica_lost"), "{reason}");
                    assert!(
                        reason.contains(&spaces_replica.display().to_string()),
                        "{reason}"
                    );
                }
                Err(error) => panic!("unexpected replay refusal: {error}"),
                Ok(_) => panic!("replayed without the namespace's custody replica"),
            }
            assert_eq!(MetadataSink::durable_lsn(stores.shared().as_ref()), 0);
            drop((arena, stores));

            let (handle, joiner) = spawn_shard(
                0,
                fixture.spawn_config(crate::shard::tests::stub_dispatcher()),
            )
            .unwrap_or_else(|error| panic!("startup failed to quarantine the namespace: {error}"));
            let access = handle
                .namespace_stores
                .as_ref()
                .unwrap()
                .get(fixture.namespace);
            drop(handle);
            joiner.join().unwrap();
            let Err(brain_metadata::MetadataDbError::KeyCustodyLost { namespace, detail }) = access
            else {
                panic!("the namespace should refuse access for confirmed custody loss");
            };
            assert_eq!(namespace, fixture.paths.uuid().to_string());
            assert!(detail.contains("custody_lost"), "{detail}");
            assert_eq!(
                HeldRecords::load(&fixture.paths).unwrap(),
                std::collections::BTreeMap::from([(record.lsn.raw(), record.clone())])
            );
            assert!(!replica.try_exists().unwrap());
            let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
            assert_eq!(MetadataSink::durable_lsn(&shared), 0);
        }

        let blocked = Fixture::new();
        blocked.write_wal(vec![blocked
            .payload(3, "custody hold must be durable")
            .wal_record()]);
        std::fs::remove_dir_all(
            blocked
                .root
                .path()
                .join("replica")
                .join(blocked.paths.uuid().to_string()),
        )
        .unwrap();
        let root = blocked.paths.root();
        let original = std::fs::metadata(root).unwrap().permissions();
        // A directory at the staging path also denies file creation under root.
        std::fs::create_dir(root.join("custody-hold.wal.staging")).unwrap();
        std::fs::set_permissions(root, std::fs::Permissions::from_mode(0o555)).unwrap();
        let startup = spawn_shard(
            0,
            blocked.spawn_config(crate::shard::tests::stub_dispatcher()),
        );
        std::fs::set_permissions(root, original).unwrap();
        match startup {
            Err(error) => assert!(error.to_string().contains("custody-hold.wal"), "{error}"),
            Ok((handle, joiner)) => {
                drop(handle);
                joiner.join().unwrap();
                panic!("startup succeeded without a durable custody hold");
            }
        }
    }

    struct ReadEmbedder;

    impl brain_embed::Dispatcher for ReadEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async { Ok([0.25; brain_core::VECTOR_DIM]) })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.25; brain_core::VECTOR_DIM]; texts.len()]) })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            MODEL
        }
    }

    fn cue(text: &str) -> RecallRequest {
        RecallRequest {
            cue_text: text.into(),
            subject_name: String::new(),
            max_results: 4,
            confidence_threshold: 0.1,
            session_filter: Some(vec![2]),
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kinds: Vec::new(),
            speaker: None,
            entity: None,
            state: brain_protocol::ops::memory::MemoryListStateWire::Current,
            salience_floor: 0.0,
            include_edges: true,
            include_graph: false,
            include_text: true,
            txn_id: None,
            trace: false,
            act_as: None,
            scope: RecallScopeWire::Space,
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        }
    }

    #[tokio::test]
    async fn exact_space_native_read_keeps_equal_ids_isolated_across_siblings() {
        let fixture = Fixture::new();
        let apple = fixture.payload(3, "orchard apple");
        let walnut = fixture.payload(7, "orchard walnut");
        fixture.write_wal(vec![apple.wal_record(), walnut.wal_record()]);
        let (handle, joiner) =
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
        let permission = brain_metadata::api_keys::bits::RECALL;
        let memory_id = fixture.memory().raw();

        let mut reads = tokio::spawn(async move {
            for (number, expected, lsn) in [
                (3, "orchard apple", 1),
                (7, "orchard walnut", 2),
                (3, "orchard apple", 1),
            ] {
                let caller = RequestCaller::from_scope(
                    SpaceId::from([number; 16]),
                    [0; 16],
                    [0; 16],
                    "replay".into(),
                    permission,
                );
                let inspect = handle
                    .dispatch_op(
                        RequestBody::MemoryInspect(MemoryInspectRequest {
                            limit: None,
                            cursors: Default::default(),
                            trace: false,
                            memory_id,
                            section_limit: None,
                            as_of: None,
                            include: vec![
                                brain_protocol::ops::memory::MemoryInspectInclude::Vector,
                            ],
                            act_as: None,
                        }),
                        caller.clone(),
                        tracing::Span::none(),
                    )
                    .await?;
                let DispatchOutcome::Single(ResponseBody::MemoryInspect(inspect)) = inspect else {
                    panic!("expected inspection response");
                };
                assert_eq!(inspect.text, expected);
                assert_eq!(inspect.artifact.vector, vec![0.25; brain_core::VECTOR_DIM]);
                let mut traced = cue("orchard");
                traced.trace = true;
                let recall = handle
                    .dispatch_op(RequestBody::Recall(traced), caller, tracing::Span::none())
                    .await?;
                let DispatchOutcome::Single(ResponseBody::Recall(recall)) = recall else {
                    panic!("expected recall response");
                };
                assert_eq!(recall.memories.len(), 1);
                let hit = &recall.memories[0];
                assert_eq!(hit.memory_id, memory_id);
                assert_eq!(hit.space_id, [number; 16]);
                assert_eq!(hit.text, expected);
                assert_eq!(hit.lsn, lsn);
                let direct = [RetrieverNameWire::Lexical, RetrieverNameWire::Semantic];
                assert_eq!(hit.contributing_retrievers.len(), direct.len());
                assert!(direct
                    .iter()
                    .all(|lane| hit.contributing_retrievers.contains(lane)));
                let trace = recall.trace.expect("native trace should be present");
                assert_eq!(trace.assembly.order_into_resolution, [memory_id]);
                for name in direct {
                    let mut lanes = trace.retrievers.iter().filter(|lane| lane.name == name);
                    let lane = lanes.next().expect("direct retrieval lane");
                    assert_eq!(lane.candidate_count, 1);
                    assert_eq!(lane.candidates.len(), 1);
                    assert_eq!(lane.candidates[0].item_id, memory_id);
                    assert!(lanes.next().is_none());
                }
                for lane in trace
                    .retrievers
                    .iter()
                    .filter(|lane| !direct.contains(&lane.name))
                {
                    assert_eq!(lane.name, RetrieverNameWire::Statement);
                    assert_eq!(lane.candidate_count, 0);
                    assert!(lane.candidates.is_empty());
                }
            }
            let caller = RequestCaller::from_scope(
                SpaceId::from([3; 16]),
                [0; 16],
                [0; 16],
                "replay".into(),
                permission,
            );
            let mut filtered = cue("orchard");
            filtered.session_filter = Some(vec![99]);
            let filtered = handle
                .dispatch_op(RequestBody::Recall(filtered), caller, tracing::Span::none())
                .await?;
            assert!(matches!(
                filtered,
                DispatchOutcome::Single(ResponseBody::Recall(frame)) if frame.memories.is_empty()
            ));
            let denied = RequestCaller::from_scope(
                SpaceId::from([3; 16]),
                [0; 16],
                [0; 16],
                "replay".into(),
                0,
            );
            let result = handle
                .dispatch_op(
                    RequestBody::Recall(cue("orchard")),
                    denied,
                    tracing::Span::none(),
                )
                .await;
            assert!(matches!(
                result,
                Err(DispatchError::Op(OpError::Unauthorized(_)))
            ));
            Ok::<(), DispatchError>(())
        });
        let result = tokio::time::timeout(std::time::Duration::from_secs(10), &mut reads).await;
        if result.is_err() {
            reads.abort();
            let _ = reads.await;
        }
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        result.expect("native reads must finish").unwrap().unwrap();
    }

    const DIRTY_CHILD_ROOT: &str = "BRAIN_TEST_DIRTY_SPACE_ROOT";
    const DIRTY_CHILD_NAMESPACE: &str = "BRAIN_TEST_DIRTY_SPACE_NAMESPACE";
    const DIRTY_CHILD_BIND: &str = "BRAIN_TEST_DIRTY_SPACE_BIND";
    const DIRTY_SOCKET: &str = "dirty-space.sock";
    const DIRTY_TARGET: u8 = 3;
    const DIRTY_SIBLING: u8 = 7;
    const DIRTY_TEXT: &str = "the checkpointed target retains its content";
    const SIBLING_TEXT: &str = "the equal-ID sibling retains distinct content";
    const HIT_REQUEST: RequestId = RequestId(uuid::Uuid::from_bytes([8; 16]));
    const HIT_DIGEST: [u8; 32] = [9; 32];
    const CHILD_TIMEOUT: Duration = Duration::from_secs(15);
    const SIGKILL: i32 = 9;

    fn checkpoint_records() -> [WalRecord; 2] {
        let begin = WalPayload::CheckpointBegin(CheckpointBeginPayload {
            checkpoint_id: 1,
            started_at_unix_nanos: 20,
        });
        let end = WalPayload::CheckpointEnd(CheckpointEndPayload {
            checkpoint_id: 1,
            durable_lsn: 2,
            arena_capacity: crate::shard::DEFAULT_INITIAL_CAPACITY_SLOTS,
        });
        [
            WalRecord::from_typed(Lsn::ZERO, 0, 20, 0, &begin),
            WalRecord::from_typed(Lsn::ZERO, 0, 21, 0, &end),
        ]
    }

    fn select_fixture_generation(
        root: &Path,
        namespace: NamespaceId,
        number: u8,
    ) -> (PublishedSpaceRecords, SpacePlacement, GenerationPayloadKey) {
        let catalog =
            NamespaceCatalog::reconcile(&root.join("0"), &[(namespace.raw(), "replay".into())])
                .unwrap();
        let paths = catalog.lookup(namespace).unwrap();
        let control = MetadataDb::open(paths.metadata_db()).unwrap();
        let custody = fixture_custody(root);
        let generation = custody.open_generation_custody_existing(&paths).unwrap();
        let (_, mut generation, ring) = generation.into_parts();
        let (keystore, ring) = (&mut generation, ring.as_ref());
        let selected = select_active_space(
            &control,
            &catalog,
            namespace,
            SpaceId::from([number; 16]),
            keystore,
            ring,
            LIMIT,
        )
        .unwrap();
        let placement = selected.placement();
        let PlacementState::Active(evidence) = placement.state() else {
            panic!("published fixture must have active placement");
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
        let keys = GenerationRootKeys::new(placement.intent().identity(), keystore, ring)
            .unwrap()
            .replay_payload_key(binding, None)
            .unwrap();
        (selected.pin().unwrap(), placement, keys)
    }

    #[test]
    #[ignore = "run only as the owned dirty-space fixture child"]
    fn open_dirty_space_child() {
        let root = PathBuf::from(std::env::var_os(DIRTY_CHILD_ROOT).expect("owned fixture root"));
        let namespace = NamespaceId::from(
            std::env::var(DIRTY_CHILD_NAMESPACE)
                .unwrap()
                .parse::<u32>()
                .unwrap(),
        );
        let mut stream = UnixStream::connect(root.join(DIRTY_SOCKET)).unwrap();
        stream.set_read_timeout(Some(CHILD_TIMEOUT * 3)).unwrap();
        stream.set_write_timeout(Some(CHILD_TIMEOUT)).unwrap();
        let (pin, placement, keys) = select_fixture_generation(&root, namespace, DIRTY_TARGET);
        let (db, pin) = pin.open_clean_pinned(CACHE).unwrap();
        let source = if std::env::var_os(DIRTY_CHILD_BIND).is_some_and(|bind| bind == "yes") {
            let request = ContentHitRequest::new(
                pin.identity(),
                namespace,
                HIT_REQUEST,
                HIT_DIGEST,
                content_hash(DIRTY_TEXT),
                SessionId(5),
                None,
            )
            .unwrap();
            let receipt = pin
                .commit_content_hit_with_keys(
                    &db,
                    namespace,
                    placement,
                    &request,
                    true,
                    Some(&keys),
                )
                .unwrap()
                .unwrap();
            assert!(receipt.receipt().was_deduplicated());
            receipt.receipt().source_lsn()
        } else {
            Lsn::ZERO
        };
        stream.write_all(&source.raw().to_le_bytes()).unwrap();
        let outcome = stream.read_exact(&mut [0]);
        drop(db);
        panic!("dirty-space child left the crash boundary: {outcome:?}");
    }

    struct DirtySpaceChild(Child);

    impl Drop for DirtySpaceChild {
        fn drop(&mut self) {
            if !matches!(self.0.try_wait(), Ok(Some(_))) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
    }

    fn kill_with_open_records(fixture: &Fixture, receipt_source: Option<Lsn>) {
        let listener = UnixListener::bind(fixture.root.path().join(DIRTY_SOCKET)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let mut child = DirtySpaceChild(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "shard::space_recovery::tests::open_dirty_space_child",
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(DIRTY_CHILD_ROOT, fixture.root.path())
                .env(DIRTY_CHILD_NAMESPACE, fixture.namespace.raw().to_string())
                .env(
                    DIRTY_CHILD_BIND,
                    if receipt_source.is_some() {
                        "yes"
                    } else {
                        "no"
                    },
                )
                .spawn()
                .unwrap(),
        );
        let deadline = Instant::now() + CHILD_TIMEOUT;
        let mut stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                Err(error) => panic!("accept dirty-space child: {error}"),
            }
            assert!(
                child.0.try_wait().unwrap().is_none(),
                "dirty-space child exited before connecting"
            );
            assert!(
                Instant::now() < deadline,
                "dirty-space child did not connect"
            );
            std::thread::sleep(Duration::from_millis(5));
        };
        stream.set_read_timeout(Some(CHILD_TIMEOUT)).unwrap();
        let mut source_lsn = [0; 8];
        stream
            .read_exact(&mut source_lsn)
            .expect("open child records acknowledgment");
        assert_eq!(
            Lsn(u64::from_le_bytes(source_lsn)),
            receipt_source.unwrap_or(Lsn::ZERO)
        );
        child.0.kill().unwrap();
        assert_eq!(child.0.wait().unwrap().signal(), Some(SIGKILL));
    }

    async fn checkpointed_space_reads(fixture: &Fixture, stage: &str) {
        let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder)))
            .unwrap_or_else(|error| panic!("{stage}: normal shard startup failed: {error}"));
        let memory_id = fixture.memory().raw();
        let mut reads = tokio::spawn(async move {
            for (number, text, lsn) in [
                (DIRTY_SIBLING, SIBLING_TEXT, 2),
                (DIRTY_TARGET, DIRTY_TEXT, 1),
            ] {
                let caller = RequestCaller::from_scope(
                    SpaceId::from([number; 16]),
                    [0; 16],
                    [0; 16],
                    "replay".into(),
                    brain_metadata::api_keys::bits::RECALL,
                );
                let inspect = handle
                    .dispatch_op(
                        RequestBody::MemoryInspect(MemoryInspectRequest {
                            limit: None,
                            cursors: Default::default(),
                            trace: false,
                            memory_id,
                            section_limit: None,
                            as_of: None,
                            include: vec![
                                brain_protocol::ops::memory::MemoryInspectInclude::Vector,
                            ],
                            act_as: None,
                        }),
                        caller.clone(),
                        tracing::Span::none(),
                    )
                    .await
                    .map_err(|error| format!("MEMORY_INSPECT space {number}: {error:?}"))?;
                let DispatchOutcome::Single(ResponseBody::MemoryInspect(inspect)) = inspect else {
                    panic!("expected scoped inspection");
                };
                assert_eq!(inspect.text, text);
                let recalled = handle
                    .dispatch_op(
                        RequestBody::Recall(cue("checkpoint")),
                        caller,
                        tracing::Span::none(),
                    )
                    .await
                    .map_err(|error| format!("RECALL space {number}: {error:?}"))?;
                let DispatchOutcome::Single(ResponseBody::Recall(recalled)) = recalled else {
                    panic!("expected scoped recall");
                };
                let [hit] = recalled.memories.as_slice() else {
                    panic!("expected exactly one scoped result")
                };
                assert_eq!(
                    (hit.memory_id, hit.space_id, hit.lsn),
                    (memory_id, [number; 16], lsn)
                );
                assert_eq!(hit.text, text);
            }
            Ok::<(), String>(())
        });
        let result = tokio::time::timeout(Duration::from_secs(10), &mut reads).await;
        if result.is_err() {
            reads.abort();
            let _ = reads.await;
        }
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        result
            .unwrap_or_else(|_| panic!("{stage}: scoped reads must finish"))
            .unwrap()
            .unwrap_or_else(|error| panic!("{stage}: {error}"));
    }

    /// A shard booted over a WAL holding a sibling space's ENCODE at LSN 1
    /// and the target space's ENCODE at LSN 2, both replayed into their
    /// records, with the startup reconciliation proof of the second boot.
    pub fn with_booted_sibling_spaces(
        assert: impl FnOnce(&NamespaceStores, CustodyCache, SlotKey, ReconciledSpaceWal),
    ) {
        let fixture = Fixture::new();
        let sibling = fixture.payload(DIRTY_SIBLING, SIBLING_TEXT);
        let target = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let key = SlotKey::new(fixture.namespace, target.identity().space()).unwrap();
        fixture.write_wal(vec![sibling.wal_record(), target.wal_record()]);
        let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder)))
            .unwrap_or_else(|error| panic!("replay refused the boot: {error}"));
        drop(handle);
        joiner.join().unwrap();

        let stores = stores_of(&fixture);
        let mut arena = ArenaFile::open(fixture.layout.arena(), SHARD, 16).unwrap();
        let (_, _, proof) = ReconciledSpaceWal::reconcile(
            &mut arena,
            fixture.layout.clone(),
            SHARD,
            &stores,
            &fixture.receipt_store(stores.shared()),
            Some(Arc::clone(&fixture.custody)),
            &Arc::new(crate::shard::quarantine::Quarantine::empty()),
            REPAIR_CAPACITY,
        )
        .unwrap();
        let custody = CustodyCache::new(Some(Arc::clone(&fixture.custody)));
        assert(&stores, custody, key, proof);
    }

    pub fn check_configured_space_grace(
        assert_resident_grace: impl Fn(
            &NamespaceStores,
            CustodyCache,
            SlotKey,
            Option<ReconciledSpaceWal>,
            brain_metadata::cascade::ForgetGrace,
            HistoryRetention,
        ),
    ) {
        use brain_metadata::cascade::ForgetGrace;

        let fixture = Fixture::new();
        let payload = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let identity = payload.identity();
        let key = SlotKey::new(fixture.namespace, identity.space()).unwrap();
        let config: crate::config::MemoryConfig =
            toml::from_str("forget_grace = 86400\nmax_entries_per_memory = 7").unwrap();
        let grace = config.forget_grace();
        let retention = config.history_retention();
        let shared = Arc::new(crate::shard::configure_shard_metadata(
            MetadataDb::open(fixture.layout.metadata_db()).unwrap(),
            grace,
            retention,
            None,
        ));
        assert_eq!(shared.forget_grace(), grace, "shard metadata");
        let open_stores = || {
            NamespaceStores::try_new(Arc::clone(&shared), &fixture.root.path().join("0")).unwrap()
        };
        let stores = open_stores();
        let custody = CustodyCache::new(Some(Arc::clone(&fixture.custody)));

        assert_resident_grace(&stores, custody, key, None, grace, retention);
        drop(stores);

        kill_with_open_records(&fixture, None);
        let stores = open_stores();
        let custody = CustodyCache::new(Some(Arc::clone(&fixture.custody)));

        let mut arena = ArenaFile::open(fixture.layout.arena(), SHARD, 16).unwrap();
        let (_, _, proof) = ReconciledSpaceWal::reconcile(
            &mut arena,
            fixture.layout.clone(),
            SHARD,
            &stores,
            &fixture.receipt_store(stores.shared()),
            Some(Arc::clone(&fixture.custody)),
            &Arc::new(crate::shard::quarantine::Quarantine::empty()),
            REPAIR_CAPACITY,
        )
        .unwrap();
        let (pin, _, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        assert!(matches!(
            pin.open_clean_pinned(CACHE),
            Err(SpaceRecordsError::RepairRequired)
        ));
        assert_resident_grace(&stores, custody, key, Some(proof), grace, retention);

        let replay = SpaceRecovery::new(fixture.custody.clone(), vec![], REPAIR_CAPACITY).unwrap();
        replay.apply(&stores, Lsn(1), &payload).unwrap();
        let mut generations = replay.generations.borrow_mut();
        let owner = generations
            .get_mut(&key)
            .expect("replay must open the space");
        assert_eq!(owner.db.forget_grace(), grace, "WAL replay");
        assert_ne!(grace, ForgetGrace::DEFAULT);
        assert_eq!(
            format!("{:?}", owner.db.history_retention()),
            format!("{retention:?}"),
            "WAL replay"
        );
    }

    #[tokio::test]
    async fn checkpointed_dirty_space_recovers_on_normal_restart() {
        let fixture = Fixture::new();
        let target = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let sibling = fixture.payload(DIRTY_SIBLING, SIBLING_TEXT);
        let mut wal = vec![target.wal_record(), sibling.wal_record()];
        wal.extend(checkpoint_records());
        fixture.write_wal(wal);
        checkpointed_space_reads(&fixture, "first boot with WAL replay").await;
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        assert_eq!(MetadataSink::durable_lsn(&shared), 2);
        drop(shared);

        kill_with_open_records(&fixture, Some(Lsn(1)));
        let (pin, _, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        assert!(matches!(
            pin.open_clean_pinned(CACHE),
            Err(SpaceRecordsError::RepairRequired)
        ));

        for stage in [
            "first restart after SIGKILL",
            "second restart after SIGKILL",
        ] {
            checkpointed_space_reads(&fixture, stage).await;
            let (pin, _, _) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
            let (db, pin) = pin.open_clean_pinned(CACHE).unwrap();
            let txn = db.read_txn().unwrap();
            let receipt = brain_metadata::read_space_encode_receipt(
                &txn,
                pin.identity(),
                fixture.namespace,
                HIT_REQUEST,
            )
            .unwrap()
            .unwrap();
            assert!(receipt.was_deduplicated());
            assert!(receipt.has_active_schema());
            assert_eq!(receipt.source_lsn(), Lsn(1));
            assert_eq!(receipt.lsn(), Lsn::ZERO);
            assert_eq!(receipt.request_digest(), &HIT_DIGEST);
            assert_eq!(receipt.memory_id(), fixture.memory());
            assert_eq!(receipt.session_id(), SessionId(5));
        }
    }

    fn pending_intents(fixture: &Fixture) -> Vec<SpaceRepairIntent> {
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        SpaceRepairJournal::new(&shared, &fixture.layout, SHARD, REPAIR_CAPACITY)
            .unwrap()
            .pending_all()
            .unwrap()
    }

    fn record_intent(fixture: &Fixture, through: Lsn) -> SpaceRepairIntent {
        record_intent_for(fixture, DIRTY_TARGET, through)
    }

    fn record_intent_for(fixture: &Fixture, number: u8, through: Lsn) -> SpaceRepairIntent {
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        let (_, placement, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, number);
        let target = SpaceRepairTarget::from_active(fixture.namespace, placement).unwrap();
        SpaceRepairJournal::new(&shared, &fixture.layout, SHARD, REPAIR_CAPACITY)
            .unwrap()
            .begin(target, through)
            .unwrap()
    }

    fn mixed_transaction(fixture: &Fixture) -> SpaceTransactionPayload {
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let identity = encode.identity();
        let memory = NodeRef::Memory(fixture.memory());
        let namespace = fixture.namespace;
        let space = SpaceId::from([DIRTY_TARGET; 16]);
        let members = vec![
            SpaceTransactionOperation::encode(encode).unwrap(),
            SpaceTransactionOperation::link(
                LinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    weight: 0.7,
                    origin: EdgeOrigin::Explicit,
                    space_id: space,
                    namespace_id: namespace,
                },
                RequestId::from([10; 16]),
                [10; 32],
                20,
            )
            .unwrap(),
            SpaceTransactionOperation::unlink(
                UnlinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    edge_seq: 0,
                    space_id: space,
                    namespace_id: namespace,
                },
                RequestId::from([11; 16]),
                [11; 32],
                21,
            )
            .unwrap(),
            SpaceTransactionOperation::link(
                LinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    weight: 0.8,
                    origin: EdgeOrigin::Explicit,
                    space_id: space,
                    namespace_id: namespace,
                },
                RequestId::from([12; 16]),
                [12; 32],
                22,
            )
            .unwrap(),
            SpaceTransactionOperation::link(
                LinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Supports),
                    weight: 0.6,
                    origin: EdgeOrigin::Explicit,
                    space_id: space,
                    namespace_id: namespace,
                },
                RequestId::from([19; 16]),
                [19; 32],
                22,
            )
            .unwrap(),
            SpaceTransactionOperation::unlink(
                UnlinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Supports),
                    edge_seq: 0,
                    space_id: space,
                    namespace_id: namespace,
                },
                RequestId::from([13; 16]),
                [13; 32],
                23,
            )
            .unwrap(),
            SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id: fixture.memory(),
                    request_id: RequestId::from([14; 16]),
                    space_id: space,
                    namespace_id: namespace,
                    mode: ForgetMode::Hard,
                    reason: ForgetReason::ClientRequest,
                },
                [14; 32],
                24,
            )
            .unwrap(),
        ];
        SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([20; 16])),
            25,
            members,
        )
        .unwrap()
    }

    fn encode_only_transaction(fixture: &Fixture) -> SpaceTransactionPayload {
        single_encode_group(fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true))
    }

    fn single_encode_group(encode: SpaceEncodePayload) -> SpaceTransactionPayload {
        SpaceTransactionPayload::new_group(
            encode.identity(),
            TxnId(uuid::Uuid::from_bytes([0x51; 16])),
            25,
            vec![SpaceTransactionOperation::encode(encode).unwrap()],
        )
        .unwrap()
    }

    fn seed_transaction(
        fixture: &Fixture,
        transaction: &SpaceTransactionPayload,
    ) -> (MetadataDb, PublishedSpaceRecords, GenerationPayloadKey) {
        let (selected, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        pin.commit_transaction_indexed(
            &db,
            fixture.namespace,
            placement,
            Lsn(2),
            transaction,
            &keys,
        )
        .unwrap();
        (db, pin, keys)
    }

    /// `offset` nanoseconds after one instant taken from the wall clock when
    /// the test process first asks. A tombstone stamped here stays inside any
    /// forget grace while the test runs, so a booted shard's reclaim worker
    /// leaves its row for the test to read.
    fn recent_instant(offset: u64) -> u64 {
        static BASE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let base = *BASE.get_or_init(|| {
            u64::try_from(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .expect("clock after the epoch")
                    .as_nanos(),
            )
            .expect("instant fits u64 nanoseconds")
        });
        base + offset
    }

    fn forget_only_transaction(
        fixture: &Fixture,
        identity: SpaceIdentity,
    ) -> SpaceTransactionPayload {
        let member = SpaceTransactionOperation::forget(
            ForgetPayload {
                memory_id: fixture.memory(),
                request_id: RequestId::from([14; 16]),
                space_id: SpaceId::from([DIRTY_TARGET; 16]),
                namespace_id: fixture.namespace,
                mode: ForgetMode::Hard,
                reason: ForgetReason::ClientRequest,
            },
            [14; 32],
            recent_instant(0),
        )
        .unwrap();
        SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([15; 16])),
            recent_instant(1),
            vec![member],
        )
        .unwrap()
    }

    fn soft_forget_only_transaction(
        fixture: &Fixture,
        identity: SpaceIdentity,
    ) -> SpaceTransactionPayload {
        let member = SpaceTransactionOperation::forget(
            ForgetPayload {
                memory_id: fixture.memory(),
                request_id: RequestId::from([17; 16]),
                space_id: SpaceId::from([DIRTY_TARGET; 16]),
                namespace_id: fixture.namespace,
                mode: ForgetMode::Soft,
                reason: ForgetReason::ClientRequest,
            },
            [17; 32],
            recent_instant(2),
        )
        .unwrap();
        SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([18; 16])),
            recent_instant(3),
            vec![member],
        )
        .unwrap()
    }

    fn preceding_abort() -> WalRecord {
        preceding_abort_for([16; 16])
    }

    fn preceding_abort_for(id: [u8; 16]) -> WalRecord {
        WalRecord::from_typed(
            Lsn::ZERO,
            0,
            10,
            0,
            &WalPayload::TxnAbort(TxnAbortPayload {
                txn_id: TxnId(uuid::Uuid::from_bytes(id)),
                reason_code: 0,
            }),
        )
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PendingFailure<'a> {
        Corruption(&'a str),
        ScopeMismatch(&'a str),
    }

    fn assert_pending_transaction_refused(
        fixture: &Fixture,
        case: &str,
        resolved_through: Lsn,
        failed_at: Lsn,
        expected: PendingFailure<'_>,
    ) {
        let checkpoint = {
            let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
            MetadataSink::durable_lsn(&shared)
        };
        let intent = record_intent(fixture, resolved_through);
        kill_with_open_records(fixture, None);
        let (lsn, failure) = match spawn_shard(
            0,
            fixture.spawn_config(crate::shard::tests::stub_dispatcher()),
        ) {
            Err(ShardError::Recovery(RecoveryError::SinkError { lsn, source })) => (lsn, source),
            Err(other) => panic!("{case}: expected startup WAL sink refusal, got {other:?}"),
            Ok((handle, joiner)) => {
                drop(handle);
                joiner.join().unwrap();
                panic!("{case}: startup accepted the fault");
            }
        };
        assert_eq!(lsn, failed_at.raw(), "{case}");
        let actual = match &failure {
            MetadataSinkError::Corruption(reason) => PendingFailure::Corruption(reason),
            MetadataSinkError::ScopeMismatch(reason) => PendingFailure::ScopeMismatch(reason),
            other => panic!("{case}: expected corruption or scope refusal, got {other:?}"),
        };
        assert_eq!(actual, expected, "{case}");
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        assert_eq!(MetadataSink::durable_lsn(&shared), checkpoint, "{case}");
        assert_eq!(
            SpaceRepairJournal::new(&shared, &fixture.layout, SHARD, REPAIR_CAPACITY)
                .unwrap()
                .pending_all()
                .unwrap(),
            vec![intent],
            "{case}"
        );
    }

    async fn assert_pending_transaction_resolved(fixture: &Fixture, expected_memories: usize) {
        let (handle, joiner) =
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
        let opened = handle
            .dispatch_op(
                RequestBody::Recall(cue("repair")),
                fixture_caller(DIRTY_TARGET),
                tracing::Span::none(),
            )
            .await
            .unwrap();
        assert!(matches!(
            opened,
            DispatchOutcome::Single(ResponseBody::Recall(frame))
                if frame.memories.len() == expected_memories
        ));
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        assert_eq!(MetadataSink::durable_lsn(&shared), 0);
        assert_eq!(
            SpaceRepairJournal::new(&shared, &fixture.layout, SHARD, REPAIR_CAPACITY)
                .unwrap()
                .pending_all()
                .unwrap(),
            vec![]
        );
    }

    fn fixture_caller(number: u8) -> RequestCaller {
        RequestCaller::from_scope(
            SpaceId::from([number; 16]),
            [0; 16],
            [0; 16],
            "replay".into(),
            brain_metadata::api_keys::bits::RECALL,
        )
    }

    #[tokio::test]
    async fn checkpointed_dirty_space_repairs_an_empty_generation_without_wal() {
        let fixture = Fixture::new();
        fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        assert!(!super::super::wal_segments_present(&fixture.layout.wal_dir()).unwrap());
        kill_with_open_records(&fixture, None);
        let (handle, joiner) =
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
        let result = handle
            .dispatch_op(
                RequestBody::Recall(cue("empty")),
                fixture_caller(DIRTY_TARGET),
                tracing::Span::none(),
            )
            .await;
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(result.unwrap(), DispatchOutcome::Single(ResponseBody::Recall(frame)) if frame.memories.is_empty())
        );
        assert_eq!(pending_intents(&fixture), vec![]);
    }

    async fn refuse_dirty_target(fixture: &Fixture, expected: &str) {
        let (handle, joiner) =
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
        let target = RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            trace: false,
            memory_id: fixture.memory().raw(),
            section_limit: None,
            as_of: None,
            include: Vec::new(),
            act_as: None,
        });
        let first = handle
            .dispatch_op(
                target.clone(),
                fixture_caller(DIRTY_TARGET),
                tracing::Span::none(),
            )
            .await;
        let retry = handle
            .dispatch_op(target, fixture_caller(DIRTY_TARGET), tracing::Span::none())
            .await;
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        // The first caller already learns the refusal is permanent, and the
        // failed check stays in the server-side detail.
        assert!(
            matches!(&first, Err(DispatchError::Op(OpError::SpaceRepairFaulted { detail })) if detail.contains(expected)),
            "{first:?}"
        );
        assert!(
            matches!(&retry, Err(DispatchError::Op(OpError::SpaceRepairFaulted { detail })) if detail.contains(expected)),
            "{retry:?}"
        );
    }

    fn append_unrelated_wal(fixture: &Fixture, record: WalRecord) {
        use brain_storage::recovery::WalTail;
        use brain_storage::wal::{WalConfig, WAL_SEGMENT_HEADER_LEN};
        let dir = fixture.layout.wal_dir();
        let mut reader = WalReader::open(&dir, SHARD).unwrap();
        for record in &mut reader {
            record.unwrap();
        }
        let next = reader.next_expected_lsn();
        let tail = WalTail {
            segment_seq: reader
                .last_record_segment_seq()
                .unwrap_or_else(|| reader.active_segment_seq().unwrap()),
            offset: reader
                .last_record_end_offset()
                .unwrap_or(WAL_SEGMENT_HEADER_LEN) as u64,
        };
        drop(reader);
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                let wal = Wal::open_existing(dir, SHARD, next, tail, WalConfig::default())
                    .await
                    .unwrap();
                assert_eq!(wal.append(record).await.unwrap(), Lsn(next));
                wal.shutdown().await.unwrap();
            })
            .unwrap()
            .join()
            .unwrap();
    }

    fn seed_fixture_target(
        fixture: &Fixture,
        payload: &SpaceEncodePayload,
    ) -> (MetadataDb, PublishedSpaceRecords) {
        seed_fixture_space(fixture, DIRTY_TARGET, payload)
    }

    fn seed_fixture_space(
        fixture: &Fixture,
        number: u8,
        payload: &SpaceEncodePayload,
    ) -> (MetadataDb, PublishedSpaceRecords) {
        let (pin, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, number);
        let (db, pin) = pin.open_clean_pinned(CACHE).unwrap();
        let txn = db.write_txn().unwrap();
        brain_metadata::test_support::fixture_entity_types(&txn, fixture.namespace.raw());
        txn.commit().unwrap();
        pin.commit_encode_indexed(&db, fixture.namespace, placement, Lsn(1), payload, &keys)
            .unwrap();
        (db, pin)
    }

    #[tokio::test]
    async fn checkpointed_dirty_space_keeps_original_bound_across_restart() {
        let fixture = Fixture::new();
        let target = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let sibling = fixture.payload(DIRTY_SIBLING, SIBLING_TEXT);
        drop(seed_fixture_target(&fixture, &target));
        kill_with_open_records(&fixture, None);
        refuse_dirty_target(&fixture, "exceeds reconciled WAL LSN 0").await;
        let [original] = pending_intents(&fixture)[..] else {
            panic!("one pending repair");
        };
        assert_eq!(original.resolved_through(), Lsn::ZERO);
        let (pin, _, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        drop(pin.open_clean_pinned(CACHE).unwrap());

        append_unrelated_wal(&fixture, sibling.wal_record());
        refuse_dirty_target(&fixture, "exceeds reconciled WAL LSN 0").await;
        assert_eq!(pending_intents(&fixture), vec![original]);
    }

    #[tokio::test]
    async fn checkpointed_dirty_space_refuses_missing_cursor_with_populated_rows() {
        let fixture = Fixture::new();
        let target = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let sibling = fixture.payload(DIRTY_SIBLING, SIBLING_TEXT);
        let (db, pin) = seed_fixture_target(&fixture, &target);
        let txn = db.write_txn().unwrap();
        txn.open_table(brain_metadata::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap()
            .remove(())
            .unwrap();
        txn.commit().unwrap();
        drop(db);
        drop(pin);
        fixture.write_wal(vec![sibling.wal_record()]);
        kill_with_open_records(&fixture, None);
        refuse_dirty_target(&fixture, "invalid scoped WAL cursor").await;
        assert_eq!(pending_intents(&fixture)[0].resolved_through(), Lsn(1));
    }

    #[tokio::test]
    async fn checkpointed_dirty_space_verifies_uncheckpointed_receipt_under_saved_intent() {
        let fixture = Fixture::new();
        let target = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let sibling = fixture.payload(DIRTY_SIBLING, SIBLING_TEXT);
        drop(seed_fixture_target(&fixture, &target));
        fixture.write_wal(vec![target.wal_record(), sibling.wal_record()]);
        record_intent(&fixture, Lsn(1));
        kill_with_open_records(&fixture, Some(Lsn(1)));
        checkpointed_space_reads(&fixture, "restart with an uncheckpointed repaired receipt").await;
        assert_eq!(pending_intents(&fixture), vec![]);
    }

    const CLAIM_REQUEST: RequestId = RequestId(uuid::Uuid::from_bytes([0x31; 16]));
    const CLAIM_DIGEST: [u8; 32] = [0x32; 32];
    const CLAIM_LSN: Lsn = Lsn(2);
    /// The claim subject every claim fixture creates in its space.
    const CLAIM_SUBJECT: brain_core::EntityId = brain_core::EntityId::from_bytes([0x33; 16]);

    /// Seeds the fixture target with its first encode and the claim subject.
    fn seed_claim_target(
        fixture: &Fixture,
        payload: &SpaceEncodePayload,
    ) -> (MetadataDb, PublishedSpaceRecords) {
        let (db, pin) = seed_fixture_target(fixture, payload);
        let scope = brain_metadata::RowScope::from_bytes(
            fixture.namespace.raw(),
            payload.identity().space().into(),
        );
        let entity = brain_core::Entity::new_active(
            CLAIM_SUBJECT,
            brain_core::EntityType::PERSON_ID,
            "priya".to_owned(),
            brain_metadata::normalize_name("priya"),
            1,
        );
        let txn = db.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &txn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &entity,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::NONE,
            fixture.memory(),
            0,
        )
        .unwrap();
        txn.commit().unwrap();
        (db, pin)
    }

    fn claim_payload(
        fixture: &Fixture,
        identity: SpaceIdentity,
        statement_id: brain_core::StatementId,
        digest: [u8; 32],
    ) -> SpaceClaimPayload {
        request_claim_payload(fixture, identity, CLAIM_REQUEST, statement_id, digest)
    }

    fn request_claim_payload(
        fixture: &Fixture,
        identity: SpaceIdentity,
        request_id: RequestId,
        statement_id: brain_core::StatementId,
        digest: [u8; 32],
    ) -> SpaceClaimPayload {
        // An undeclared predicate is admitted only as a text preference.
        let claim = brain_storage::wal::payload::SpaceClaim::new(
            statement_id,
            brain_core::StatementKind::Preference,
            CLAIM_SUBJECT.to_bytes(),
            "facts:likes".into(),
            brain_core::StatementObject::Value(brain_core::StatementValue::Text("tea".into())),
            0.8,
            0,
            0,
            2,
            None,
            None,
            None,
            vec![fixture.memory()],
            brain_storage::wal::payload::ClaimWriter::new(2, 7, 9, None, None).unwrap(),
        )
        .unwrap();
        SpaceClaimPayload::new(identity, request_id, digest, 12, claim).unwrap()
    }

    fn commit_claim(db: &MetadataDb, fixture: &Fixture, payload: &SpaceClaimPayload, lsn: Lsn) {
        let claim = SpaceClaim::from_wal(payload.identity(), fixture.namespace, payload).unwrap();
        let cache = CustodyCache::new(Some(fixture.custody.clone()));
        let custody = cache.existing(fixture.namespace, &fixture.paths).unwrap();
        let control = MetadataDb::open(fixture.paths.metadata_db()).unwrap();
        let placement = SpacePlacements::new(control.db(), fixture.paths.uuid(), LIMIT)
            .unwrap()
            .lookup(payload.identity().space())
            .unwrap()
            .unwrap();
        let PlacementState::Active(evidence) = placement.state() else {
            panic!("fixture claim needs an active generation");
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
        let keys = custody
            .read_keys(payload.identity(), binding, NonZeroUsize::MIN)
            .unwrap();
        commit_space_claim(db.statement_write_txn().unwrap(), &claim, lsn, &keys).unwrap();
    }

    fn committed_claim_state(
        fixture: &Fixture,
        identity: SpaceIdentity,
    ) -> (Vec<[u8; 16]>, Option<brain_metadata::SpaceClaimReceipt>) {
        let (pin, _, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
        let txn = db.read_txn().unwrap();
        let rows = txn
            .open_statement_rows()
            .unwrap()
            .iter()
            .unwrap()
            .map(|row| row.unwrap().0.value())
            .collect();
        let receipt =
            read_space_claim_receipt(&txn, identity, fixture.namespace, CLAIM_REQUEST).unwrap();
        (rows, receipt)
    }

    #[tokio::test]
    async fn claim_replay_verifies_pending_repair() {
        let fixture = Fixture::new();
        let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let identity = encode.identity();
        let statement = brain_core::StatementId::new();
        let claim = claim_payload(&fixture, identity, statement, CLAIM_DIGEST);
        let (db, pin) = seed_claim_target(&fixture, &encode);
        commit_claim(&db, &fixture, &claim, CLAIM_LSN);
        drop((db, pin));
        fixture.write_wal(vec![encode.wal_record(), claim.wal_record()]);
        let before = committed_claim_state(&fixture, identity);
        assert_eq!(before.0, vec![statement.to_bytes()]);
        record_intent(&fixture, CLAIM_LSN);
        kill_with_open_records(&fixture, None);

        assert_pending_transaction_resolved(&fixture, 1).await;

        assert_eq!(
            committed_claim_state(&fixture, identity),
            before,
            "verification applies nothing again"
        );
    }

    #[tokio::test]
    async fn claim_replay_verifies_pending_repair_of_a_folded_claim() {
        let fixture = Fixture::new();
        let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let identity = encode.identity();
        let first_statement = brain_core::StatementId::new();
        let first = request_claim_payload(
            &fixture,
            identity,
            RequestId(uuid::Uuid::from_bytes([0x35; 16])),
            first_statement,
            [0x36; 32],
        );
        let folded = claim_payload(
            &fixture,
            identity,
            brain_core::StatementId::new(),
            CLAIM_DIGEST,
        );
        let folded_lsn = Lsn(CLAIM_LSN.raw() + 1);
        let (db, pin) = seed_claim_target(&fixture, &encode);
        commit_claim(&db, &fixture, &first, CLAIM_LSN);
        commit_claim(&db, &fixture, &folded, folded_lsn);
        drop((db, pin));
        fixture.write_wal(vec![
            encode.wal_record(),
            first.wal_record(),
            folded.wal_record(),
        ]);
        let before = committed_claim_state(&fixture, identity);
        assert_eq!(before.0, vec![first_statement.to_bytes()]);
        assert_eq!(
            before
                .1
                .as_ref()
                .map(|receipt| receipt.stored_statement_id()),
            Some(first_statement),
            "the repeated claim folds into the first"
        );
        record_intent(&fixture, folded_lsn);
        kill_with_open_records(&fixture, None);

        assert_pending_transaction_resolved(&fixture, 1).await;

        assert_eq!(
            committed_claim_state(&fixture, identity),
            before,
            "verification applies nothing again"
        );
    }

    #[test]
    fn claim_replay_refuses_pending_repair_receipt_mismatches() {
        let digest = [0x34; 32];
        let replay_lsn = Lsn(CLAIM_LSN.raw() + 1);
        let cases: [(&str, bool, [u8; 32], Lsn); 3] = [
            ("request digest differs", false, digest, replay_lsn),
            ("statement id differs", true, CLAIM_DIGEST, replay_lsn),
            ("receipt lsn differs", false, CLAIM_DIGEST, CLAIM_LSN),
        ];
        for (case, other_statement, committed_digest, committed_lsn) in cases {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let identity = encode.identity();
            let statement = brain_core::StatementId::new();
            let wal_claim = claim_payload(&fixture, identity, statement, CLAIM_DIGEST);
            let committed_statement = if other_statement {
                brain_core::StatementId::new()
            } else {
                statement
            };
            let committed =
                claim_payload(&fixture, identity, committed_statement, committed_digest);
            let (db, pin) = seed_claim_target(&fixture, &encode);
            commit_claim(&db, &fixture, &committed, committed_lsn);
            drop((db, pin));
            fixture.write_wal(vec![
                encode.wal_record(),
                preceding_abort(),
                wal_claim.wal_record(),
            ]);
            let expected = format!(
                "pending repair requires exact committed claim evidence in generation {} at lsn {}",
                identity.generation(),
                replay_lsn.raw()
            );
            assert_pending_transaction_refused(
                &fixture,
                case,
                replay_lsn,
                replay_lsn,
                PendingFailure::ScopeMismatch(&expected),
            );
        }
    }

    #[tokio::test]
    async fn pending_repair_transaction_accepts_exact_mixed_effects() {
        let fixture = Fixture::new();
        let transaction = mixed_transaction(&fixture);
        fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
        drop(seed_transaction(&fixture, &transaction));
        record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture, 0).await;
    }

    #[tokio::test]
    async fn pending_repair_transaction_accepts_surviving_encode() {
        let fixture = Fixture::new();
        let transaction = encode_only_transaction(&fixture);
        fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
        drop(seed_transaction(&fixture, &transaction));
        record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture, 1).await;

        let encode = transaction
            .members()
            .iter()
            .find_map(|member| {
                if let SpaceTransactionOperationPayload::Encode(record) = member.payload() {
                    Some(record)
                } else {
                    None
                }
            })
            .unwrap();
        let body = encode
            .body_for(encode.identity(), fixture.namespace)
            .unwrap();
        let (selected, _, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        let read = db.read_txn().unwrap();
        let row = read
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(body.memory_id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert!(row.is_active());
        assert_eq!(row.tombstoned_at_unix_nanos, None);
        assert_eq!(row.forgot_at_unix_nanos, None);
        let receipt = brain_metadata::read_space_encode_receipt(
            &read,
            encode.identity(),
            fixture.namespace,
            encode.native_request_id(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(receipt.memory_id(), body.memory_id);
        assert_eq!(receipt.lsn(), Lsn(2));
        let reader = TextReader::open(
            &read,
            Some(&keys),
            RowScope::new(fixture.namespace, encode.identity().space()),
        )
        .unwrap();
        assert_eq!(
            reader.get_string_of_row(&row).unwrap().as_deref(),
            Some(DIRTY_TEXT)
        );
        assert_eq!(
            brain_metadata::memory_frames::read_generation_memory_frame(
                pin.generation(),
                &read,
                fixture.namespace,
                &row,
                &keys,
            )
            .unwrap(),
            Some([0.25; brain_core::VECTOR_DIM])
        );
        drop(read);
        drop(db);
        drop(pin);
    }

    #[test]
    fn pending_repair_rebuilds_lost_space_stats() {
        use std::time::Duration;

        use brain_core::{bounds::MachineBounds, MemoryBudget};
        use brain_metadata::space_stats::{
            purge_space_stats, RedbSpaceStats, StatsAnswer, StatsDimension, StatsProvider,
        };
        use brain_ops::{writer::channel_wal_sink, RedbCommittedWatermark, TxnStore};

        use crate::machine::StatsScanExecutor;
        use crate::shard::space_operations::{
            RegistryBounds, SpaceOperations, TransactionReaderPurpose,
        };

        const EPISODIC: u8 = 0;
        let fixture = Fixture::new();
        let transaction = encode_only_transaction(&fixture);
        fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
        let (db, pin, _) = seed_transaction(&fixture, &transaction);
        let scope = RowScope::new(fixture.namespace, pin.identity().space());
        let write = db.write_txn().unwrap();
        purge_space_stats(&write, scope).unwrap();
        write.commit().unwrap();
        drop((db, pin));
        record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);

        let stores = stores_of(&fixture);
        let mut arena = ArenaFile::open(fixture.layout.arena(), SHARD, 16).unwrap();
        let (_, _, proof) = ReconciledSpaceWal::reconcile(
            &mut arena,
            fixture.layout.clone(),
            SHARD,
            &stores,
            &fixture.receipt_store(stores.shared()),
            Some(fixture.custody.clone()),
            &Arc::new(crate::shard::quarantine::Quarantine::empty()),
            REPAIR_CAPACITY,
        )
        .unwrap();
        let control = stores.get(fixture.namespace).unwrap();
        let (_, mut keystore, ring) = fixture
            .custody
            .open_generation_custody_existing(&fixture.paths)
            .unwrap()
            .into_parts();
        let pin = select_active_space(
            &control,
            stores.catalog(),
            fixture.namespace,
            SpaceId::from([DIRTY_TARGET; 16]),
            &mut keystore,
            ring.as_ref(),
            LIMIT,
        )
        .unwrap()
        .pin()
        .unwrap();
        let (db, pin) = pin.open_clean_pinned(CACHE).unwrap();
        let kind = |read: &redb::ReadTransaction, scope| {
            RedbSpaceStats::new(read, scope)
                .cardinality(StatsDimension::Kind(EPISODIC))
                .unwrap()
        };
        assert_eq!(kind(&db.read_txn().unwrap(), scope), StatsAnswer::Unindexed);
        drop((db, pin));

        let bounds = MachineBounds {
            stats_rebuild_scans_per_shard: 1,
            stats_rebuild_scan_cache_bytes_per_store: 1024 * 1024,
            ..MachineBounds::default()
        };
        let scans = Arc::new(
            StatsScanExecutor::new(
                MemoryBudget::from_sensed(Some(bounds.stats_rebuild_scan_cache_bytes_per_store)),
                &bounds,
            )
            .unwrap(),
        );
        let custody = fixture.custody.clone();
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(10), async move {
                    let (wal, _drain) = channel_wal_sink();
                    let owner = Arc::new(
                        SpaceOperations::with_bounds(
                            stores,
                            Some(custody),
                            wal,
                            RedbCommittedWatermark::sealed_through(proof.through().raw()),
                            RegistryBounds::for_shard(&bounds, bounds.requests_per_shard),
                            Some(proof),
                            Default::default(),
                            scans,
                            None,
                        )
                        .unwrap(),
                    );
                    let caller = RequestCaller::from_scope(
                        SpaceId::from([DIRTY_TARGET; 16]),
                        [0; 16],
                        [0; 16],
                        "replay".into(),
                        brain_metadata::api_keys::bits::ENCODE,
                    );
                    let txn_id = [0x62; 16];
                    let store = Arc::new(TxnStore::new());
                    owner
                        .clone()
                        .begin_transaction(
                            caller.clone(),
                            brain_protocol::TxnBeginRequest {
                                txn_id,
                                timeout_seconds: 30,
                                act_as: None,
                            },
                            &store,
                        )
                        .await
                        .unwrap();
                    let (_, reader) = owner
                        .clone()
                        .authorize_transaction_request_with_reader(
                            caller,
                            txn_id,
                            store,
                            TransactionReaderPurpose::Query,
                        )
                        .await
                        .unwrap();
                    let span = tracing::Span::current();
                    loop {
                        let reader = reader.clone();
                        let span = span.clone();
                        let observed = brain_blocking::spawn(move || {
                            span.in_scope(|| {
                                reader.with_scoped_snapshot(
                                    |error| error,
                                    |read, scope| {
                                        let StatsAnswer::Exact(indexed) = kind(read, scope) else {
                                            return Ok(None);
                                        };
                                        let recounted = read
                                            .open_table(MEMORIES_TABLE)
                                            .unwrap()
                                            .iter()
                                            .unwrap()
                                            .map(|entry| entry.unwrap().1.value())
                                            .filter(|row| {
                                                row.namespace_id == scope.namespace_id
                                                    && row.space_id_bytes == scope.space_id_bytes
                                                    && row.is_active()
                                                    && row.kind == EPISODIC
                                            })
                                            .count()
                                            as u64;
                                        Ok(Some((indexed, recounted)))
                                    },
                                )
                            })
                        })
                        .await
                        .unwrap();
                        if let Some((indexed, recounted)) = observed {
                            assert_eq!(recounted, 1);
                            assert_eq!(indexed, recounted);
                            break;
                        }
                        glommio::timer::sleep(Duration::from_millis(5)).await;
                    }
                    drop(reader);
                    owner.close().await;
                    Ok(())
                })
                .await
                .expect("stats owner did not publish after replay");
            })
            .unwrap()
            .join()
            .unwrap();
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        assert!(
            SpaceRepairJournal::new(&shared, &fixture.layout, SHARD, REPAIR_CAPACITY)
                .unwrap()
                .pending_all()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn session_create_replays_once() {
        use brain_metadata::registry::read_session_create_receipt;
        use brain_storage::wal::payload::SpaceTransactionOperation;

        let fixture = Fixture::new();
        let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let id = SessionId(100);
        let request = RequestId::from([44; 16]);
        let at = 100;
        let create = SpaceTransactionOperation::create_session(
            fixture.namespace,
            encode.identity().space(),
            id,
            Some("durable".into()),
            request,
            [42; 32],
            at,
        )
        .unwrap();
        let transaction = SpaceTransactionPayload::new_group(
            encode.identity(),
            TxnId(uuid::Uuid::now_v7()),
            at,
            vec![create],
        )
        .unwrap();
        fixture.write_wal(vec![encode.wal_record(), transaction.wal_record()]);
        let (handle, joiner) =
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
        drop(handle);
        joiner.join().unwrap();

        let snapshot = || {
            let (selected, _, _) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
            let (db, _pin) = selected.open_clean_pinned(CACHE).unwrap();
            let read = db.read_txn().unwrap();
            let sessions = brain_metadata::session_list(
                &read,
                fixture.namespace.raw(),
                encode.identity().space().into(),
                None,
                usize::MAX,
            )
            .unwrap()
            .into_parts()
            .0;
            let receipt = read_session_create_receipt(&read, request, at)
                .unwrap()
                .unwrap();
            assert!(receipt.matches([42; 32]));
            assert_eq!(receipt.original_fields(), (at, at, 0));
            let rows = sessions
                .into_iter()
                .filter(|row| row.session_id == id.raw())
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].meta.title.as_deref(), Some("durable"));
            rows[0].meta.clone()
        };
        let original = snapshot();
        {
            let shared = Arc::new(MetadataDb::open(fixture.layout.metadata_db()).unwrap());
            let stores = NamespaceStores::try_new(shared, &fixture.root.path().join("0")).unwrap();
            let recovery =
                SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap();
            recovery
                .apply_transaction(&stores, Lsn(2), &transaction)
                .unwrap();
        }
        assert_eq!(snapshot(), original);
    }

    #[tokio::test]
    async fn pending_repair_forget_only_transaction_accepts_exact_effect_without_payload_key() {
        let fixture = Fixture::new();
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let transaction = forget_only_transaction(&fixture, encode.identity());
        fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
        let (selected, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        pin.commit_encode_indexed(&db, fixture.namespace, placement, Lsn(1), &encode, &keys)
            .unwrap();
        pin.commit_space_transaction_without_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(2),
            &transaction,
        )
        .unwrap();
        drop(db);
        drop(pin);
        record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture, 0).await;
    }

    #[tokio::test]
    async fn pending_repair_soft_forget_preserves_prior_hard_state() {
        let fixture = Fixture::new();
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let hard_transaction = forget_only_transaction(&fixture, encode.identity());
        let soft_transaction = soft_forget_only_transaction(&fixture, encode.identity());
        fixture.write_wal(vec![
            preceding_abort(),
            preceding_abort_for([20; 16]),
            soft_transaction.wal_record(),
        ]);
        let (selected, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        pin.commit_encode_indexed(&db, fixture.namespace, placement, Lsn(1), &encode, &keys)
            .unwrap();
        pin.commit_space_transaction_without_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(2),
            &hard_transaction,
        )
        .unwrap();
        let prior_hard_timestamp = recent_instant(0);
        pin.commit_space_transaction_without_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(3),
            &soft_transaction,
        )
        .unwrap();
        {
            let read = db.read_txn().unwrap();
            let row = read
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(fixture.memory().to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            assert!(row.is_hard_forgotten());
            assert_eq!(row.forgot_at_unix_nanos, Some(prior_hard_timestamp));
            assert_eq!(row.tombstoned_at_unix_nanos, Some(recent_instant(2)));
        }
        drop(db);
        drop(pin);

        record_intent(&fixture, Lsn(3));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture, 0).await;
        let (selected, _, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        let read = db.read_txn().unwrap();
        let row = read
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(fixture.memory().to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert!(row.is_hard_forgotten());
        assert_eq!(row.forgot_at_unix_nanos, Some(prior_hard_timestamp));
        assert_eq!(row.tombstoned_at_unix_nanos, Some(recent_instant(2)));
        drop(db);
        drop(pin);
    }

    fn repeated_hard_forget_transaction(
        fixture: &Fixture,
        identity: SpaceIdentity,
    ) -> SpaceTransactionPayload {
        let member = SpaceTransactionOperation::forget(
            ForgetPayload {
                memory_id: fixture.memory(),
                request_id: RequestId::from([19; 16]),
                space_id: SpaceId::from([DIRTY_TARGET; 16]),
                namespace_id: fixture.namespace,
                mode: ForgetMode::Hard,
                reason: ForgetReason::ClientRequest,
            },
            [19; 32],
            recent_instant(4),
        )
        .unwrap();
        SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([21; 16])),
            recent_instant(5),
            vec![member],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn pending_repair_forget_already_forgotten_member_is_accepted() {
        let fixture = Fixture::new();
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let first = forget_only_transaction(&fixture, encode.identity());
        let repeated = repeated_hard_forget_transaction(&fixture, encode.identity());
        fixture.write_wal(vec![
            preceding_abort(),
            first.wal_record(),
            repeated.wal_record(),
        ]);
        drop(seed_transactions_after_encode(
            &fixture,
            &encode,
            &[&first, &repeated],
        ));
        record_intent(&fixture, Lsn(3));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture, 0).await;
    }

    #[test]
    fn pending_repair_forget_absent_member_is_refused() {
        let fixture = Fixture::new();
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let forget = forget_only_transaction(&fixture, encode.identity());
        fixture.write_wal(vec![preceding_abort(), forget.wal_record()]);
        let (selected, placement, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        pin.commit_space_transaction_without_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(2),
            &forget,
        )
        .unwrap();
        drop(db);
        drop(pin);
        assert_pending_transaction_refused(
            &fixture,
            "absent forget target",
            Lsn(2),
            Lsn(2),
            PendingFailure::Corruption("pending repair requires the exact committed FORGET effect"),
        );
    }

    #[tokio::test]
    async fn pending_repair_forget_then_dedup_encode_of_same_text_in_one_range() {
        let fixture = Fixture::new();
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let forget = forget_only_transaction(&fixture, encode.identity());
        let (selected, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let later = fixture.encode_payload(
            encode.identity(),
            &keys,
            SpaceId::from([DIRTY_TARGET; 16]),
            MemoryId::pack(fixture.namespace.raw(), 41, 1),
            RequestId::from([0x71; 16]),
            DIRTY_TEXT,
            true,
            [0.25; brain_core::VECTOR_DIM],
        );
        fixture.write_wal(vec![
            preceding_abort(),
            forget.wal_record(),
            later.wal_record(),
        ]);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        pin.commit_encode_indexed(&db, fixture.namespace, placement, Lsn(1), &encode, &keys)
            .unwrap();
        pin.commit_space_transaction_without_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(2),
            &forget,
        )
        .unwrap();
        pin.commit_encode_indexed(&db, fixture.namespace, placement, Lsn(3), &later, &keys)
            .unwrap();
        drop(db);
        drop(pin);
        record_intent(&fixture, Lsn(3));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture, 1).await;
    }

    fn edge_transaction(
        fixture: &Fixture,
        identity: SpaceIdentity,
        txn: u8,
        weight: Option<f32>,
    ) -> SpaceTransactionPayload {
        let memory = NodeRef::Memory(fixture.memory());
        let space = SpaceId::from([DIRTY_TARGET; 16]);
        let request = RequestId::from([txn; 16]);
        let member = match weight {
            Some(weight) => SpaceTransactionOperation::link(
                LinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    weight,
                    origin: EdgeOrigin::Explicit,
                    space_id: space,
                    namespace_id: fixture.namespace,
                },
                request,
                [txn; 32],
                u64::from(txn),
            ),
            None => SpaceTransactionOperation::unlink(
                UnlinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    edge_seq: 0,
                    space_id: space,
                    namespace_id: fixture.namespace,
                },
                request,
                [txn; 32],
                u64::from(txn),
            ),
        }
        .unwrap();
        SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([txn; 16])),
            u64::from(txn) + 1,
            vec![member],
        )
        .unwrap()
    }

    /// Commits the ENCODE at LSN 1 and each transaction at the following LSNs,
    /// the saved state of a repair that was interrupted after its ceiling.
    fn seed_transactions_after_encode(
        fixture: &Fixture,
        encode: &SpaceEncodePayload,
        transactions: &[&SpaceTransactionPayload],
    ) -> (MetadataDb, PublishedSpaceRecords) {
        let (selected, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        pin.commit_encode_indexed(&db, fixture.namespace, placement, Lsn(1), encode, &keys)
            .unwrap();
        for (offset, transaction) in transactions.iter().enumerate() {
            pin.commit_space_transaction_without_keys(
                &db,
                fixture.namespace,
                placement,
                Lsn(2 + offset as u64),
                transaction,
            )
            .unwrap();
        }
        (db, pin)
    }

    #[tokio::test]
    async fn pending_repair_link_then_unlink_verifies() {
        let fixture = Fixture::new();
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let link = edge_transaction(&fixture, encode.identity(), 0x61, Some(0.7));
        let unlink = edge_transaction(&fixture, encode.identity(), 0x62, None);
        fixture.write_wal(vec![
            preceding_abort(),
            link.wal_record(),
            unlink.wal_record(),
        ]);
        drop(seed_transactions_after_encode(
            &fixture,
            &encode,
            &[&link, &unlink],
        ));
        record_intent(&fixture, Lsn(3));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture, 1).await;
    }

    #[tokio::test]
    async fn pending_repair_relink_with_new_weight_verifies() {
        let fixture = Fixture::new();
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let first = edge_transaction(&fixture, encode.identity(), 0x63, Some(0.7));
        let second = edge_transaction(&fixture, encode.identity(), 0x64, Some(0.9));
        fixture.write_wal(vec![
            preceding_abort(),
            first.wal_record(),
            second.wal_record(),
        ]);
        drop(seed_transactions_after_encode(
            &fixture,
            &encode,
            &[&first, &second],
        ));
        record_intent(&fixture, Lsn(3));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture, 1).await;
    }

    #[tokio::test]
    async fn pending_repair_encode_then_forget_verifies() {
        let fixture = Fixture::new();
        let encode = encode_only_transaction(&fixture);
        let forget = forget_only_transaction(&fixture, encode.identity());
        fixture.write_wal(vec![
            preceding_abort(),
            encode.wal_record(),
            forget.wal_record(),
        ]);
        let (selected, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        pin.commit_transaction_indexed(&db, fixture.namespace, placement, Lsn(2), &encode, &keys)
            .unwrap();
        pin.commit_space_transaction_without_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(3),
            &forget,
        )
        .unwrap();
        drop(db);
        drop(pin);
        record_intent(&fixture, Lsn(3));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture, 0).await;
    }

    #[test]
    fn pending_repair_refuses_edge_state_that_differs_from_folded_effects() {
        let fixture = Fixture::new();
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let first = edge_transaction(&fixture, encode.identity(), 0x65, Some(0.7));
        let second = edge_transaction(&fixture, encode.identity(), 0x66, Some(0.9));
        fixture.write_wal(vec![
            preceding_abort(),
            first.wal_record(),
            second.wal_record(),
        ]);
        let (db, pin) = seed_transactions_after_encode(&fixture, &encode, &[&first, &second]);
        let write = db.write_txn().unwrap();
        {
            let node = NodeRef::Memory(fixture.memory());
            let kind = EdgeKindRef::Builtin(EdgeKind::Caused);
            let mut forward = write.open_table(edge::EDGES_TABLE).unwrap();
            let mut reverse = write.open_table(edge::EDGES_REVERSE_TABLE).unwrap();
            let stale = edge::client_edge_data(0.7, edge::origin::EXPLICIT, 0x65);
            edge::link(
                &mut forward,
                &mut reverse,
                node,
                kind,
                node,
                edge::zero_disambiguator(),
                &stale,
            )
            .unwrap();
        }
        write.commit().unwrap();
        drop(db);
        drop(pin);
        assert_pending_transaction_refused(
            &fixture,
            "saved edge keeps the first LINK's weight",
            Lsn(3),
            Lsn(3),
            PendingFailure::Corruption(
                "pending repair requires exact committed LINK and UNLINK effects",
            ),
        );
    }

    const TRANSACTION_RECEIPTS: redb::TableDefinition<&[u8; 16], &[u8]> =
        redb::TableDefinition::new("__space_txn_receipts");
    const TRANSACTION_ORDER: redb::TableDefinition<&[u8; 24], [u8; 16]> =
        redb::TableDefinition::new("__space_txn_receipts_by_lsn");

    fn replace_transaction_receipt(
        write: &redb::WriteTransaction,
        key: TxnId,
        receipt: SpaceTxnReceipt,
    ) {
        assert!(write
            .open_table(TRANSACTION_RECEIPTS)
            .unwrap()
            .insert(key.0.as_bytes(), receipt.encode().as_slice())
            .unwrap()
            .is_some());
    }

    #[derive(Clone, Copy, Debug)]
    enum ReceiptFault {
        Missing,
        MissingOrder,
        WrongGeneration,
        WrongTransactionId,
        WrongDigest,
        WrongLsn,
        WrongCommitTime,
        WrongOperationCount,
        WrongOrderValue,
    }

    impl ReceiptFault {
        fn inject(self, db: &MetadataDb, transaction: &SpaceTransactionPayload) -> &'static str {
            let receipt = brain_metadata::read_space_txn_receipt(
                &db.read_txn().unwrap(),
                transaction.identity(),
                transaction.transaction_id(),
            )
            .unwrap()
            .unwrap();
            let write = db.write_txn().unwrap();
            let key = receipt.transaction_id();
            let other_id = uuid::Uuid::from_bytes([0xA5; 16]);
            let exact_receipt = "pending repair requires the exact committed transaction receipt";
            let expected = match self {
                Self::Missing => {
                    assert!(write
                        .open_table(TRANSACTION_RECEIPTS)
                        .unwrap()
                        .remove(key.0.as_bytes())
                        .unwrap()
                        .is_some());
                    exact_receipt
                }
                Self::MissingOrder => {
                    assert!(write
                        .open_table(TRANSACTION_ORDER)
                        .unwrap()
                        .remove(&receipt.order_key())
                        .unwrap()
                        .is_some());
                    "transaction receipt is missing its ordered LSN index entry"
                }
                Self::WrongOrderValue => {
                    write
                        .open_table(TRANSACTION_ORDER)
                        .unwrap()
                        .insert(&receipt.order_key(), other_id.into_bytes())
                        .unwrap();
                    "transaction receipt ordered index points to another transaction"
                }
                fault => {
                    let mut identity = receipt.identity();
                    let mut transaction_id = key;
                    let mut digest = receipt.payload_digest();
                    let mut lsn = receipt.lsn();
                    let mut committed_at = receipt.committed_at_unix_nanos();
                    let mut operations = receipt.operations_applied();
                    let reason = match fault {
                        Self::WrongGeneration => {
                            identity = SpaceIdentity::new(
                                identity.namespace(),
                                identity.space(),
                                other_id,
                            )
                            .unwrap();
                            "transaction receipt belongs to another exact generation"
                        }
                        Self::WrongTransactionId => {
                            transaction_id = TxnId(other_id);
                            "transaction receipt key differs from its value"
                        }
                        Self::WrongDigest => {
                            digest[0] ^= 1;
                            exact_receipt
                        }
                        Self::WrongLsn => {
                            lsn = Lsn(receipt.lsn().raw() + 1);
                            exact_receipt
                        }
                        Self::WrongCommitTime => {
                            committed_at += 1;
                            exact_receipt
                        }
                        Self::WrongOperationCount => {
                            operations += 1;
                            exact_receipt
                        }
                        _ => unreachable!("receipt payload field required"),
                    };
                    let wrong = SpaceTxnReceipt::new(
                        identity,
                        transaction_id,
                        digest,
                        lsn,
                        committed_at,
                        operations,
                    )
                    .unwrap();
                    replace_transaction_receipt(&write, key, wrong);
                    if matches!(fault, Self::WrongLsn) {
                        let mut order = write.open_table(TRANSACTION_ORDER).unwrap();
                        assert!(order.remove(&receipt.order_key()).unwrap().is_some());
                        order.insert(&wrong.order_key(), *key.0.as_bytes()).unwrap();
                    }
                    reason
                }
            };
            write.commit().unwrap();
            expected
        }
    }

    #[test]
    fn pending_repair_transaction_refuses_receipt_mismatches() {
        for fault in [
            ReceiptFault::Missing,
            ReceiptFault::MissingOrder,
            ReceiptFault::WrongGeneration,
            ReceiptFault::WrongTransactionId,
            ReceiptFault::WrongDigest,
            ReceiptFault::WrongLsn,
            ReceiptFault::WrongCommitTime,
            ReceiptFault::WrongOperationCount,
            ReceiptFault::WrongOrderValue,
        ] {
            let fixture = Fixture::new();
            let transaction = mixed_transaction(&fixture);
            fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
            let (db, pin, _) = seed_transaction(&fixture, &transaction);
            let expected = fault.inject(&db, &transaction);
            drop(db);
            drop(pin);
            assert_pending_transaction_refused(
                &fixture,
                &format!("{fault:?}"),
                Lsn(2),
                Lsn(2),
                PendingFailure::Corruption(expected),
            );
        }
    }

    #[test]
    fn pending_repair_transaction_refuses_mixed_edge_mismatches() {
        let expected = PendingFailure::Corruption(
            "pending repair requires exact committed LINK and UNLINK effects",
        );
        for (case, kind, weight) in [
            ("changed final LINK", EdgeKind::Caused, Some(0.9)),
            ("missing final LINK", EdgeKind::Caused, None),
            ("surviving UNLINK", EdgeKind::Supports, Some(0.6)),
        ] {
            let fixture = Fixture::new();
            let transaction = mixed_transaction(&fixture);
            fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
            let (db, pin, _) = seed_transaction(&fixture, &transaction);
            let write = db.write_txn().unwrap();
            {
                let node = NodeRef::Memory(fixture.memory());
                let kind = EdgeKindRef::Builtin(kind);
                let disambiguator = edge::zero_disambiguator();
                let key = edge::link_key_pairs(node, kind, node, disambiguator)
                    .next()
                    .unwrap()
                    .forward()
                    .encode();
                let mut forward = write.open_table(edge::EDGES_TABLE).unwrap();
                let mut reverse = write.open_table(edge::EDGES_REVERSE_TABLE).unwrap();
                match weight {
                    Some(weight) => {
                        let original = forward.get(key.as_slice()).unwrap().map(|v| v.value());
                        assert_eq!(original.is_none(), case == "surviving UNLINK");
                        let mut data = original.unwrap_or_else(|| {
                            edge::client_edge_data(weight, edge::origin::EXPLICIT, 23)
                        });
                        data.weight = weight;
                        edge::link(
                            &mut forward,
                            &mut reverse,
                            node,
                            kind,
                            node,
                            disambiguator,
                            &data,
                        )
                        .unwrap();
                    }
                    None => assert!(edge::unlink(
                        &mut forward,
                        &mut reverse,
                        node,
                        kind,
                        node,
                        disambiguator,
                    )
                    .unwrap()),
                }
            }
            write.commit().unwrap();
            drop(db);
            drop(pin);
            assert_pending_transaction_refused(&fixture, case, Lsn(2), Lsn(2), expected);
        }
    }

    #[test]
    fn pending_repair_transaction_refuses_each_edge_index_independently() {
        for (case, mutate_forward) in [("forward only", true), ("reverse only", false)] {
            let fixture = Fixture::new();
            let transaction = mixed_transaction(&fixture);
            fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
            let (db, pin, _) = seed_transaction(&fixture, &transaction);
            let write = db.write_txn().unwrap();
            {
                let node = NodeRef::Memory(fixture.memory());
                let pair = edge::link_key_pairs(
                    node,
                    EdgeKindRef::Builtin(EdgeKind::Caused),
                    node,
                    edge::zero_disambiguator(),
                )
                .next()
                .unwrap();
                let forward_key = pair.forward().encode();
                let reverse_key = pair.reverse().encode();
                let mut forward = write.open_table(edge::EDGES_TABLE).unwrap();
                let mut reverse = write.open_table(edge::EDGES_REVERSE_TABLE).unwrap();
                let expected = edge::client_edge_data(0.8, edge::origin::EXPLICIT, 22);
                let mut changed = expected.clone();
                changed.weight = 0.9;
                assert_eq!(
                    forward
                        .get(forward_key.as_slice())
                        .unwrap()
                        .unwrap()
                        .value(),
                    expected
                );
                assert_eq!(
                    reverse
                        .get(reverse_key.as_slice())
                        .unwrap()
                        .unwrap()
                        .value(),
                    expected
                );
                if mutate_forward {
                    forward.insert(forward_key.as_slice(), &changed).unwrap();
                } else {
                    reverse.insert(reverse_key.as_slice(), &changed).unwrap();
                }
                let (expected_forward, expected_reverse) = if mutate_forward {
                    (changed, expected)
                } else {
                    (expected, changed)
                };
                assert_eq!(
                    forward
                        .get(forward_key.as_slice())
                        .unwrap()
                        .unwrap()
                        .value(),
                    expected_forward
                );
                assert_eq!(
                    reverse
                        .get(reverse_key.as_slice())
                        .unwrap()
                        .unwrap()
                        .value(),
                    expected_reverse
                );
            }
            write.commit().unwrap();
            drop(db);
            drop(pin);
            assert_pending_transaction_refused(
                &fixture,
                case,
                Lsn(2),
                Lsn(2),
                PendingFailure::Corruption(
                    "pending repair requires exact committed LINK and UNLINK effects",
                ),
            );
        }
    }

    #[test]
    fn pending_repair_transaction_refuses_inline_encode_edges() {
        let fixture = Fixture::new();
        let original = encode_only_transaction(&fixture);
        let identity = original.identity();
        let encode = &original.operations()[0];
        let mut body = encode
            .body_for(identity, fixture.namespace)
            .unwrap()
            .clone();
        let node = NodeRef::Memory(fixture.memory());
        body.edges.push(EdgePayload {
            source: node,
            target: node,
            kind: EdgeKindRef::Builtin(EdgeKind::References),
            weight: 0.5,
            origin: EdgeOrigin::Explicit,
        });
        let encode = SpaceEncodePayload::new(identity, encode.native_request_id(), body)
            .unwrap()
            .with_effects(encode.effects());
        let inline = SpaceTransactionPayload::new_group(
            identity,
            original.transaction_id(),
            original.committed_at_unix_nanos(),
            vec![SpaceTransactionOperation::encode(encode).unwrap()],
        )
        .unwrap();
        let reason = "space ENCODE insert receipts require no inline edges or opaque response";
        let (selected, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        assert!(matches!(
            pin.commit_transaction_indexed(
                &db,
                fixture.namespace,
                placement,
                Lsn(2),
                &inline,
                &keys,
            ),
            Err(MetadataSinkError::Corruption(actual)) if actual == reason
        ));
        pin.commit_transaction_indexed(&db, fixture.namespace, placement, Lsn(2), &original, &keys)
            .unwrap();

        // A matching group receipt cannot authorize an inline ENCODE edge.
        let write = db.write_txn().unwrap();
        replace_transaction_receipt(
            &write,
            inline.transaction_id(),
            SpaceTxnReceipt::from_transaction(identity, Lsn(2), &inline).unwrap(),
        );
        write.commit().unwrap();
        drop(db);
        drop(pin);
        fixture.write_wal(vec![preceding_abort(), inline.wal_record()]);
        assert_pending_transaction_refused(
            &fixture,
            "inline ENCODE edge",
            Lsn(2),
            Lsn(2),
            PendingFailure::Corruption(reason),
        );
    }

    fn update_memory_row(
        write: &redb::WriteTransaction,
        id: MemoryId,
        update: impl FnOnce(&mut MemoryMetadata),
    ) {
        let mut table = write.open_table(MEMORIES_TABLE).unwrap();
        let key = id.to_be_bytes();
        let mut row = table.get(&key).unwrap().unwrap().value();
        update(&mut row);
        table.insert(&key, row).unwrap();
    }

    #[derive(Clone, Copy, Debug)]
    enum EncodeFault {
        MissingText,
        ReplacedText,
        ChangedVector,
        VectorSignBit,
        MissingVectorPointer,
        ChangedArtifact,
        WrongTimelineSession,
        WrongRowSession,
        StaleTombstone,
        HardForgetTimestamp,
    }

    impl EncodeFault {
        fn inject(
            self,
            fixture: &Fixture,
            db: &MetadataDb,
            pin: &PublishedSpaceRecords,
            keys: &GenerationPayloadKey,
        ) -> &'static str {
            let write = db.write_txn().unwrap();
            let id = fixture.memory();
            let scope = RowScope::new(fixture.namespace, pin.identity().space());
            let text_reason = "pending repair requires the exact committed ENCODE text payload";
            let vector_reason = "pending repair requires the exact committed ENCODE vector";
            let row_reason = "pending repair requires the exact committed ENCODE row";
            let expected = match self {
                Self::MissingText => {
                    assert!(write
                        .open_table(TEXTS_TABLE)
                        .unwrap()
                        .remove(id.to_be_bytes())
                        .unwrap()
                        .is_some());
                    text_reason
                }
                Self::ReplacedText => {
                    let mut replacement = DIRTY_TEXT.as_bytes().to_vec();
                    replacement[0] = b'T';
                    put_text(&write, Some(keys), scope, id, &replacement).unwrap();
                    text_reason
                }
                Self::ChangedVector => {
                    brain_metadata::memory_frames::append_memory_frame_at(
                        &write,
                        &pin.generation().frame_paths().unwrap(),
                        scope,
                        keys,
                        id,
                        &[0.5; brain_core::VECTOR_DIM],
                    )
                    .unwrap();
                    vector_reason
                }
                Self::VectorSignBit => {
                    let mut lanes = [0.25; brain_core::VECTOR_DIM];
                    lanes[0] = 0.0;
                    brain_metadata::memory_frames::append_memory_frame_at(
                        &write,
                        &pin.generation().frame_paths().unwrap(),
                        scope,
                        keys,
                        id,
                        &lanes,
                    )
                    .unwrap();
                    vector_reason
                }
                Self::MissingVectorPointer => {
                    assert!(write
                        .open_table(MEMORY_VECTOR_POINTERS_TABLE)
                        .unwrap()
                        .remove(id.to_be_bytes())
                        .unwrap()
                        .is_some());
                    vector_reason
                }
                Self::ChangedArtifact => {
                    let keying = keying_in_write(&write, scope, id).unwrap();
                    let mut artifact =
                        artifact_outputs_in_write(&write, Some(keys), &keying).unwrap();
                    artifact.record.as_mut().unwrap().lsn += 1;
                    put_artifact_sections(
                        &write,
                        Some(keys),
                        &keying,
                        [ArtifactSectionData::Record(artifact.record)],
                    )
                    .unwrap();
                    "pending repair requires the WAL-derived ENCODE artifact record"
                }
                Self::WrongTimelineSession => {
                    let row = write
                        .open_table(MEMORIES_TABLE)
                        .unwrap()
                        .get(id.to_be_bytes())
                        .unwrap()
                        .unwrap()
                        .value();
                    let key = |session| {
                        space_timeline_key(
                            row.namespace_id,
                            row.space_id_bytes,
                            row.ingested_at,
                            session,
                            row.memory_id_bytes,
                        )
                    };
                    let mut timeline = write.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
                    assert!(timeline
                        .remove(key(row.session_id).as_slice())
                        .unwrap()
                        .is_some());
                    timeline
                        .insert(key(row.session_id + 1).as_slice(), ())
                        .unwrap();
                    "pending repair requires the committed ENCODE timeline index"
                }
                Self::WrongRowSession => {
                    update_memory_row(&write, id, |row| {
                        let key = space_timeline_key(
                            row.namespace_id,
                            row.space_id_bytes,
                            row.ingested_at,
                            row.session_id,
                            row.memory_id_bytes,
                        );
                        assert!(write
                            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                            .unwrap()
                            .get(key.as_slice())
                            .unwrap()
                            .is_some());
                        row.session_id += 1;
                    });
                    row_reason
                }
                Self::StaleTombstone => {
                    update_memory_row(&write, id, |row| row.tombstoned_at_unix_nanos = Some(12));
                    row_reason
                }
                Self::HardForgetTimestamp => {
                    update_memory_row(&write, id, |row| row.forgot_at_unix_nanos = Some(12));
                    row_reason
                }
            };
            write.commit().unwrap();
            expected
        }
    }

    #[test]
    fn pending_repair_transaction_refuses_surviving_encode_mismatches() {
        for fault in [
            EncodeFault::MissingText,
            EncodeFault::ReplacedText,
            EncodeFault::ChangedVector,
            EncodeFault::VectorSignBit,
            EncodeFault::MissingVectorPointer,
            EncodeFault::ChangedArtifact,
            EncodeFault::WrongTimelineSession,
            EncodeFault::WrongRowSession,
            EncodeFault::StaleTombstone,
            EncodeFault::HardForgetTimestamp,
        ] {
            let fixture = Fixture::new();
            let mut signed_zero_vector = [0.25; brain_core::VECTOR_DIM];
            signed_zero_vector[0] = -0.0;
            let transaction = if matches!(fault, EncodeFault::VectorSignBit) {
                single_encode_group(fixture.payload_with_vector(
                    DIRTY_TARGET,
                    DIRTY_TEXT,
                    true,
                    signed_zero_vector,
                ))
            } else {
                encode_only_transaction(&fixture)
            };
            fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
            let (db, pin, keys) = seed_transaction(&fixture, &transaction);
            let persisted_lane_bits = || {
                let read = db.read_txn().unwrap();
                let row = read
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .get(fixture.memory().to_be_bytes())
                    .unwrap()
                    .unwrap()
                    .value();
                brain_metadata::memory_frames::read_generation_memory_frame(
                    pin.generation(),
                    &read,
                    fixture.namespace,
                    &row,
                    &keys,
                )
                .unwrap()
                .unwrap()
                .map(f32::to_bits)
            };
            if matches!(fault, EncodeFault::VectorSignBit) {
                assert_eq!(persisted_lane_bits(), signed_zero_vector.map(f32::to_bits));
            }
            let expected = fault.inject(&fixture, &db, &pin, &keys);
            if matches!(fault, EncodeFault::VectorSignBit) {
                signed_zero_vector[0] = 0.0;
                assert_eq!(persisted_lane_bits(), signed_zero_vector.map(f32::to_bits));
            }
            drop(db);
            drop(pin);
            assert_pending_transaction_refused(
                &fixture,
                &format!("{fault:?}"),
                Lsn(2),
                Lsn(2),
                PendingFailure::Corruption(expected),
            );
        }
    }

    #[test]
    fn pending_repair_transaction_refuses_a_stale_fingerprint_after_erasure() {
        let fixture = Fixture::new();
        let transaction = mixed_transaction(&fixture);
        fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
        let (db, pin, _) = seed_transaction(&fixture, &transaction);
        let write = db.write_txn().unwrap();
        let row = write
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(fixture.memory().to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let key = fingerprint_key(row.space_id(), row.subject(), &row.content_hash.unwrap());
        assert!(write
            .open_table(FINGERPRINTS_TABLE)
            .unwrap()
            .insert(
                &key,
                FingerprintEntry::new(row.memory_id(), row.ingested_at)
            )
            .unwrap()
            .is_none());
        write.commit().unwrap();
        drop(db);
        drop(pin);
        assert_pending_transaction_refused(
            &fixture,
            "stale fingerprint after hard FORGET",
            Lsn(2),
            Lsn(2),
            PendingFailure::Corruption(
                "pending repair requires the ordered final fingerprint index",
            ),
        );
    }

    #[derive(Clone, Copy, Debug)]
    enum ForgetFault {
        WrongRowIdentity,
        ActiveFlag,
        WrongSoftTimestamp,
        WrongHardTimestamp,
        ResidualText,
    }

    #[test]
    fn pending_repair_forget_only_transaction_refuses_mismatched_effects() {
        for fault in [
            ForgetFault::WrongRowIdentity,
            ForgetFault::ActiveFlag,
            ForgetFault::WrongSoftTimestamp,
            ForgetFault::WrongHardTimestamp,
            ForgetFault::ResidualText,
        ] {
            let fixture = Fixture::new();
            let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
            let transaction = if matches!(fault, ForgetFault::WrongSoftTimestamp) {
                soft_forget_only_transaction(&fixture, encode.identity())
            } else {
                forget_only_transaction(&fixture, encode.identity())
            };
            fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
            let (selected, placement, keys) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
            let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
            pin.commit_encode_indexed(&db, fixture.namespace, placement, Lsn(1), &encode, &keys)
                .unwrap();
            pin.commit_space_transaction_without_keys(
                &db,
                fixture.namespace,
                placement,
                Lsn(2),
                &transaction,
            )
            .unwrap();

            let write = db.write_txn().unwrap();
            let id = fixture.memory();
            let wrong_effect = PendingFailure::Corruption(
                "pending repair requires the exact committed FORGET effect",
            );
            let expected = match fault {
                ForgetFault::WrongRowIdentity => {
                    update_memory_row(&write, id, |row| {
                        row.memory_id_bytes =
                            MemoryId::pack(fixture.namespace.raw(), 41, 1).to_be_bytes();
                    });
                    PendingFailure::ScopeMismatch(
                        "pending repair fingerprint FORGET row has the wrong owner",
                    )
                }
                ForgetFault::ActiveFlag => {
                    update_memory_row(&write, id, |row| row.set_flag(flags::ACTIVE, true));
                    wrong_effect
                }
                ForgetFault::WrongSoftTimestamp => {
                    update_memory_row(&write, id, |row| row.tombstoned_at_unix_nanos = Some(31));
                    wrong_effect
                }
                ForgetFault::WrongHardTimestamp => {
                    update_memory_row(&write, id, |row| row.forgot_at_unix_nanos = Some(29));
                    wrong_effect
                }
                ForgetFault::ResidualText => {
                    let scope = RowScope::new(fixture.namespace, pin.identity().space());
                    put_text(&write, Some(&keys), scope, id, DIRTY_TEXT.as_bytes()).unwrap();
                    PendingFailure::Corruption(
                        "pending repair requires hard-FORGET payload erasure",
                    )
                }
            };
            write.commit().unwrap();
            drop(db);
            drop(pin);
            assert_pending_transaction_refused(
                &fixture,
                &format!("{fault:?}"),
                Lsn(2),
                Lsn(2),
                expected,
            );
        }
    }

    #[test]
    fn pending_repair_transaction_refuses_a_record_above_its_ceiling() {
        let fixture = Fixture::new();
        let transaction = encode_only_transaction(&fixture);
        let identity = transaction.identity();
        let mut body = transaction.operations()[0]
            .body_for(identity, fixture.namespace)
            .unwrap()
            .clone();
        // The later ENCODE names a subject with no payload key in this generation.
        body.subject = Some([0xA6; 16]);
        let later_encode =
            SpaceEncodePayload::new(identity, RequestId::from([0xA7; 16]), body).unwrap();
        let later = SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([0xA8; 16])),
            30,
            vec![SpaceTransactionOperation::encode(later_encode).unwrap()],
        )
        .unwrap();
        fixture.write_wal(vec![
            preceding_abort(),
            transaction.wal_record(),
            later.wal_record(),
        ]);
        drop(seed_transaction(&fixture, &transaction));
        assert_pending_transaction_refused(
            &fixture,
            "same generation above pending ceiling",
            Lsn(2),
            Lsn(3),
            PendingFailure::ScopeMismatch("WAL record exceeds its pending space repair ceiling"),
        );
    }

    #[test]
    fn checkpointed_dirty_space_refuses_a_shorter_boot_prefix() {
        let fixture = Fixture::new();
        fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let original = record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);
        assert!(matches!(
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))),
            Err(ShardError::SpaceRepairPrefix {
                required: 2,
                found: 0
            })
        ));
        assert_eq!(pending_intents(&fixture), vec![original]);
        let (pin, _, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        assert!(matches!(
            pin.open_clean_pinned(CACHE),
            Err(SpaceRecordsError::RepairRequired)
        ));
    }

    mod derivation {
        use brain_core::nodes::assertion_derivation::{
            AssertionCandidate, AssertionCandidateParts, CandidateEntity, CandidateEntityRef,
            CandidateOutcome, CandidatePredicate, CandidateRole, CandidateSlot, CitationRef,
            ComposeLimits, ComposedAssertions, ComposedCandidate, DerivationAttemptContext,
            DerivationGeneration, DerivationKey, DetectedMatch, DetectedSpans,
        };
        use brain_core::nodes::{
            AssertionKind, AssertionPredicate, Modality, Polarity, PredicateResolution, Recurrence,
            StructuralSlot,
        };
        use brain_core::time::Span;
        use brain_metadata::schema::declared::{ActiveVocabulary, PredicateMatch};
        use brain_metadata::space_schema::{
            apply_schema_activation, prepare_schema_activation, SchemaSnapshotLimits,
            SpaceSchemaDecls, SpaceSchemaMode, SpaceSchemaOrigin, SpaceSchemaPreparation,
            SpaceSchemaRequest,
        };
        use brain_metadata::system_schema::system_declarations;
        use brain_metadata::{
            apply_space_derivation_in_txn, AdmissionInput, DerivationSettlement,
            SpaceDerivationOutcome, SpaceDerivationReceipt,
        };
        use brain_protocol::schema::{parse_schema, validator::validate_composed};
        use brain_storage::wal::payload::{SpaceDerivationEntry, SpaceSchemaPayload};

        use super::*;

        const DERIVED_AT: u64 = 40;
        const SCHEMA_LSN: Lsn = Lsn(2);
        const DERIVATION_LSN: Lsn = Lsn(3);
        const MEETING_TEXT: &str = "Ada met Grace at a meeting and again at a different meeting";
        const MEETING_SCHEMA: &str = r#"
namespace acme

define entity_type Person {}

define label_group people {
    kind: Entity
    labels: [attendee: "attendee" -> acme:Person]
}
define predicate met {
    kind: Event
    subject: Entity<acme:Person>
    object: Value<text>
}
"#;

        /// Runs `f` against the target generation's records and entity keys.
        fn with_generation<T>(
            fixture: &Fixture,
            f: impl FnOnce(SpaceIdentity, &MetadataDb, &GenerationReadKeys) -> T,
        ) -> T {
            let control = MetadataDb::open(fixture.paths.metadata_db()).unwrap();
            let generation = fixture
                .custody
                .open_generation_custody_existing(&fixture.paths)
                .unwrap();
            let (_, mut generation, ring) = generation.into_parts();
            let selected = select_active_space(
                &control,
                &fixture.catalog,
                fixture.namespace,
                SpaceId::from([DIRTY_TARGET; 16]),
                &mut generation,
                &ring,
                LIMIT,
            )
            .unwrap();
            let placement = selected.placement();
            let PlacementState::Active(evidence) = placement.state() else {
                panic!("published fixture must have active placement");
            };
            let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
            let identity = placement.intent().identity();
            let (db, _pin) = selected.pin().unwrap().open_clean_pinned(CACHE).unwrap();
            let keys = GenerationReadKeys::open(
                identity,
                binding,
                ring,
                Arc::new(generation),
                NonZeroUsize::MIN,
            )
            .unwrap();
            f(identity, &db, &keys)
        }

        /// The generation's identity.
        fn identity_of(fixture: &Fixture) -> SpaceIdentity {
            with_generation(fixture, |identity, _, _| identity)
        }

        /// Activates a schema declaring `acme:met` between a person and a text,
        /// as its SPACE_SCHEMA record at `SCHEMA_LSN` would.
        fn declare_meeting_schema(fixture: &Fixture) {
            let system = system_declarations().unwrap();
            let declarations = SpaceSchemaDecls::from_schema(
                validate_composed(
                    &parse_schema(MEETING_SCHEMA).unwrap(),
                    system.schema().as_schema(),
                )
                .unwrap(),
            )
            .unwrap();
            with_generation(fixture, |identity, db, _| {
                let request = SpaceSchemaRequest::new(
                    SpaceSchemaOrigin {
                        identity,
                        namespace: fixture.namespace,
                        request_id: RequestId::from([0x81; 16]),
                        request_digest: [0x82; 32],
                        at_unix_nanos: 30,
                    },
                    SpaceSchemaMode::Merge(declarations),
                    1,
                )
                .unwrap();
                let txn = db.statement_write_txn().unwrap();
                let SpaceSchemaPreparation::Ready(prepared) = prepare_schema_activation(
                    &txn,
                    &request,
                    SchemaSnapshotLimits::EMBEDDED,
                    Lsn(1),
                )
                .unwrap() else {
                    panic!("expected an uncommitted schema");
                };
                drop(txn);
                let record = SpaceSchemaPayload::decode(&prepared.into_record().encode()).unwrap();
                apply_schema_activation(
                    db.statement_write_txn().unwrap(),
                    &record,
                    SCHEMA_LSN,
                    SchemaSnapshotLimits::EMBEDDED,
                )
                .unwrap();
            });
        }

        fn quote(text: &str, quoted: &str) -> Span {
            let start = text.find(quoted).unwrap();
            Span::new(
                start.try_into().unwrap(),
                (start + quoted.len()).try_into().unwrap(),
            )
            .unwrap()
        }

        /// The memory's extraction: Ada `met` the quoted `object`, admitted
        /// as an assertion set under the declared schema. Preparation reads
        /// the generation and writes nothing.
        fn derivation(fixture: &Fixture, object: &str) -> SpaceDerivation {
            let memory = fixture.memory();
            with_generation(fixture, |identity, db, keys| {
                let scope = RowScope::new(fixture.namespace, identity.space());
                let read = db.read_txn().unwrap();
                let source = read
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .get(memory.to_be_bytes())
                    .unwrap()
                    .unwrap()
                    .value();
                let vocabulary = ActiveVocabulary::read_exact(
                    &read,
                    scope,
                    identity,
                    SchemaSnapshotLimits::EMBEDDED,
                )
                .unwrap();
                drop(read);
                let labels = vocabulary.detection_labels();
                let person = labels
                    .groups()
                    .iter()
                    .flat_map(|group| &group.labels)
                    .find(|label| &*label.key == "attendee")
                    .unwrap()
                    .id;
                let findings = DetectedSpans::new(
                    vec![DetectedMatch {
                        label: person,
                        span: quote(MEETING_TEXT, "Ada"),
                        score: 0.9,
                    }],
                    labels,
                    MEETING_TEXT,
                    1,
                )
                .unwrap();
                let PredicateMatch::Declared { definition, .. } =
                    vocabulary.resolve_predicate("met")
                else {
                    panic!("the schema declares met");
                };
                let predicate = quote(MEETING_TEXT, "met");
                let candidate = AssertionCandidate::new(AssertionCandidateParts {
                    id: 1,
                    text: MEETING_TEXT.into(),
                    span: CitationRef::Text(quote(MEETING_TEXT, MEETING_TEXT)),
                    predicate: Some(CandidatePredicate {
                        sense: AssertionPredicate::new(
                            "met".into(),
                            "a meeting between people".into(),
                            Some("met".into()),
                            Some(predicate),
                            "en".into(),
                            PredicateResolution::Declared(definition.id),
                            MEETING_TEXT,
                        )
                        .unwrap(),
                        citation: Some(CitationRef::Text(predicate)),
                    }),
                    kind: AssertionKind::Event,
                    roles: vec![
                        CandidateRole::Slot {
                            slot: StructuralSlot::Subject,
                            value: CandidateSlot::Entity(CandidateEntity::new(
                                CandidateEntityRef::Finding(findings.as_slice()[0].id),
                                None,
                                false,
                            )),
                        },
                        CandidateRole::Slot {
                            slot: StructuralSlot::Object,
                            value: CandidateSlot::Literal {
                                citation: brain_core::nodes::assertion_derivation::CandidateCitation::Quote(
                                    CitationRef::Text(quote(MEETING_TEXT, object)),
                                ),
                                text: object.into(),
                            },
                        },
                    ],
                    circumstances: Vec::new(),
                    polarity: Polarity::Positive,
                    modality: Modality::Actual,
                    recurrence: Recurrence::Single,
                    property: None,
                    attribution: Vec::new(),
                    links: Vec::new(),
                    nested: false,
                    schema_generation: vocabulary.schema().schema_generation_id(),
                })
                .unwrap();
                let composed = ComposedAssertions::new(
                    vec![ComposedCandidate {
                        ordinal: 1,
                        outcome: CandidateOutcome::Decoded(candidate),
                    }],
                    ComposeLimits {
                        max_candidates: 4,
                        max_roles: 8,
                    },
                )
                .unwrap();
                let attempt = DerivationAttemptContext::new(
                    DerivationKey::new(memory, DerivationGeneration::new(1).unwrap()).unwrap(),
                    source.encoded_at_lsn,
                    source
                        .open_source_context(Some(keys), MEETING_TEXT)
                        .unwrap(),
                    brain_core::nodes::IngestedAt::from_commit_clock(source.ingested_at),
                    Arc::clone(vocabulary.schema()),
                )
                .unwrap();
                let input = AdmissionInput::new(
                    identity,
                    scope,
                    &attempt,
                    MEETING_TEXT,
                    &findings,
                    &composed,
                )
                .unwrap();
                let txn = db.statement_write_txn().unwrap();
                let prepared =
                    SpaceDerivation::prepare_assertions(&txn, keys, &vocabulary, input, &|_| None)
                        .unwrap();
                drop(txn);
                {
                    let settlement = DerivationSettlement::Assertions(prepared);
                    SpaceDerivation::new(
                        identity,
                        fixture.namespace,
                        DerivationOrigin::Extraction { memory_id: memory },
                        source.subject(),
                        source.session(),
                        brain_core::derivation_order::DerivationStamp::new(
                            brain_core::derivation_order::OriginKey::new(
                                settlement.source_revision().unwrap_or(1),
                            )
                            .unwrap(),
                            DERIVED_AT,
                        )
                        .unwrap(),
                        settlement,
                    )
                }
                .unwrap()
            })
        }

        /// A request-origin derivation authoring an empty graph.
        fn request_derivation(
            identity: SpaceIdentity,
            namespace: NamespaceId,
            tag: u8,
        ) -> SpaceDerivation {
            request_derivation_with_digest(identity, namespace, tag, tag)
        }

        /// Request `tag`'s empty authored graph under request digest `digest`.
        fn request_derivation_with_digest(
            identity: SpaceIdentity,
            namespace: NamespaceId,
            tag: u8,
            digest: u8,
        ) -> SpaceDerivation {
            {
                let settlement = DerivationSettlement::Graph(
                    brain_metadata::DerivedGraph::new(Vec::new(), Vec::new(), Vec::new()).unwrap(),
                );
                SpaceDerivation::new(
                    identity,
                    namespace,
                    DerivationOrigin::Request {
                        request_id: RequestId::from([tag; 16]),
                        request_digest: [digest; 32],
                    },
                    None,
                    SessionId(2),
                    brain_core::derivation_order::DerivationStamp::new(
                        brain_core::derivation_order::OriginKey::new(
                            settlement.source_revision().unwrap_or(1),
                        )
                        .unwrap(),
                        DERIVED_AT,
                    )
                    .unwrap(),
                    settlement,
                )
            }
            .unwrap()
        }

        fn wal_origin(origin: DerivationOrigin) -> SpaceDerivationOrigin {
            match origin {
                DerivationOrigin::Extraction { memory_id } => {
                    SpaceDerivationOrigin::Extraction { memory_id }
                }
                DerivationOrigin::Request {
                    request_id,
                    request_digest,
                } => SpaceDerivationOrigin::Request {
                    request_id,
                    request_hash: request_digest,
                },
            }
        }

        /// The WAL record the live owner would append for `members`.
        fn record_of(fixture: &Fixture, members: &[SpaceDerivation]) -> SpaceDerivationPayload {
            with_generation(fixture, |identity, _, keys| {
                let entries = members
                    .iter()
                    .map(|member| {
                        SpaceDerivationEntry::new(
                            wal_origin(member.origin()),
                            member.stamp(),
                            member.subject().map(SubjectId::to_bytes),
                            member.seal_wal_body(keys).unwrap(),
                        )
                        .unwrap()
                    })
                    .collect();
                SpaceDerivationPayload::new(identity, fixture.namespace, entries).unwrap()
            })
        }

        /// The memory's extraction, then two requests tagged `first` and `second`.
        fn three(
            fixture: &Fixture,
            extraction: &SpaceDerivation,
            first: u8,
            second: u8,
        ) -> Vec<SpaceDerivation> {
            let identity = extraction.identity();
            vec![
                extraction.clone(),
                request_derivation(identity, fixture.namespace, first),
                request_derivation(identity, fixture.namespace, second),
            ]
        }

        fn request_receipt(fixture: &Fixture, tag: u8) -> Option<SpaceDerivationReceipt> {
            with_generation(fixture, |identity, db, _| {
                let txn = db.read_txn().unwrap();
                read_space_derivation_receipt(
                    &txn,
                    identity,
                    DerivationOrigin::Request {
                        request_id: RequestId::from([tag; 16]),
                        request_digest: [tag; 32],
                    },
                )
                .unwrap()
            })
        }

        /// A target generation holding one subject's encoded memory at LSN 1,
        /// with its extraction queue row pending, and the meeting schema active
        /// at LSN 2.
        fn seeded() -> Fixture {
            let fixture = Fixture::new();
            let (encode, _, _) = fixture.subject_payload(DIRTY_TARGET, MEETING_TEXT, true);
            {
                let stores = stores_of(&fixture);
                let recovery =
                    SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY)
                        .unwrap();
                recovery.apply(&stores, Lsn(1), &encode).unwrap();
                recovery.finish(&stores).unwrap();
            }
            declare_meeting_schema(&fixture);
            fixture
        }

        fn replay(
            fixture: &Fixture,
            pending: Option<SpaceRepairIntent>,
            lsn: Lsn,
            record: &SpaceDerivationPayload,
        ) -> Result<(), MetadataSinkError> {
            let shared = Arc::new(MetadataDb::open(fixture.layout.metadata_db()).unwrap());
            let stores = NamespaceStores::try_new(shared, &fixture.root.path().join("0")).unwrap();
            let recovery = SpaceRecovery::new(
                fixture.custody.clone(),
                pending.into_iter().collect(),
                REPAIR_CAPACITY,
            )
            .unwrap();
            recovery.apply_derivation(&stores, lsn, record)
        }

        #[derive(Debug, PartialEq)]
        struct DerivedState {
            statements: Vec<[u8; 16]>,
            queued: bool,
            receipt: Option<SpaceDerivationReceipt>,
        }

        fn derived_state(fixture: &Fixture) -> DerivedState {
            let memory = fixture.memory();
            with_generation(fixture, |identity, db, _| {
                let txn = db.read_txn().unwrap();
                let statements = txn
                    .open_statement_rows()
                    .map(|table| {
                        table
                            .iter()
                            .unwrap()
                            .map(|row| row.unwrap().0.value())
                            .collect()
                    })
                    .unwrap_or_default();
                let queued = txn
                    .open_table(EXTRACTION_QUEUE_TABLE)
                    .unwrap()
                    .get(memory.to_be_bytes())
                    .unwrap()
                    .is_some();
                let receipt = read_space_derivation_receipt(
                    &txn,
                    identity,
                    DerivationOrigin::Extraction { memory_id: memory },
                )
                .unwrap();
                DerivedState {
                    statements,
                    queued,
                    receipt,
                }
            })
        }

        #[test]
        fn derivation_replay_applies_once() {
            let fixture = seeded();
            let record = record_of(&fixture, &[derivation(&fixture, "a meeting")]);
            let before = derived_state(&fixture);
            assert!(before.queued, "the encoded memory awaits derivation");
            assert_eq!(before.receipt, None);

            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            let applied = derived_state(&fixture);
            assert_eq!(applied.statements.len(), 1);
            assert!(!applied.queued, "the queue row settles with the derivation");
            let receipt = applied.receipt.expect("replay writes the receipt");
            assert_eq!(receipt.lsn(), DERIVATION_LSN);
            assert_eq!(receipt.counts().statements, 1);
            assert!(!receipt.is_stale());

            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            assert_eq!(
                derived_state(&fixture),
                applied,
                "a second replay writes nothing"
            );
        }

        #[test]
        fn a_replayed_derivation_leaves_its_statements_in_the_text_search_tail() {
            use brain_index::{
                LexicalGenerationIdentity, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig,
                RankedItemId, SpaceAddress, SpaceLexical, TantivyLexicalRetriever,
            };
            use brain_metadata::{pending_lexical_changes, LexicalSubject};
            use brain_ops::index::text_indexer::{lexical_indexes, read_statement_tail};

            let fixture = seeded();
            let record = record_of(&fixture, &[derivation(&fixture, "a meeting")]);
            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();

            let [statement] = derived_state(&fixture).statements.try_into().unwrap();
            let (identity, tail) = with_generation(&fixture, |identity, db, keys| {
                let txn = db.read_txn().unwrap();
                let [change]: [_; 1] = pending_lexical_changes(&txn, None, Lsn(u64::MAX), 2)
                    .unwrap()
                    .try_into()
                    .unwrap();
                assert_eq!(change.lsn(), DERIVATION_LSN);
                assert_eq!(change.subject(), LexicalSubject::Source(fixture.memory()));
                let scope = RowScope::new(fixture.namespace, identity.space());
                (
                    identity,
                    read_statement_tail(&txn, identity, scope, keys).unwrap(),
                )
            });
            let lexical = Arc::new(
                crate::shard::tantivy_recovery::GenerationLexical::with_key_sources(
                    stores_of(&fixture),
                    Arc::clone(&fixture.custody),
                    brain_core::bounds::SlotStoreBounds::for_machine(brain_core::bounds::active()),
                ),
            );
            let dirs = lexical.dirs();
            let address = SpaceAddress::new(fixture.namespace, identity.space());
            let generation = LexicalGenerationIdentity::new(
                *identity.namespace().as_bytes(),
                *identity.space().0.as_bytes(),
                *identity.generation().as_bytes(),
            )
            .unwrap();
            // An empty published index makes the replayed fact searchable only through the tail.
            drop(SpaceLexical::open(dirs.as_ref(), address).unwrap());
            let retriever = TantivyLexicalRetriever::new(lexical_indexes(dirs));
            let published = retriever
                .published_statements(address, generation, &mut || {})
                .unwrap();
            let hits = retriever
                .retrieve_facts(
                    address,
                    generation,
                    &LexicalQuery {
                        terms: vec!["meeting".into()],
                        ..LexicalQuery::default()
                    },
                    &tail.with_published(published).unwrap(),
                    &LexicalRetrieverConfig::default(),
                )
                .unwrap();
            assert_eq!(
                hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
                [RankedItemId::Statement(
                    brain_core::StatementId::from_bytes(statement)
                )],
            );
        }

        #[test]
        fn a_restart_publishes_replayed_statements_into_the_text_index() {
            use brain_index::{
                LexicalGenerationIdentity, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig,
                RankedItemId, SpaceAddress, SpaceLexical, StatementTail, TantivyLexicalRetriever,
            };
            use brain_ops::index::text_indexer::lexical_indexes;

            let fixture = seeded();
            let identity = identity_of(&fixture);
            let address = SpaceAddress::new(fixture.namespace, identity.space());
            let generation = LexicalGenerationIdentity::new(
                *identity.namespace().as_bytes(),
                *identity.space().0.as_bytes(),
                *identity.generation().as_bytes(),
            )
            .unwrap();
            let lexical = |fixture: &Fixture| {
                Arc::new(
                    crate::shard::tantivy_recovery::GenerationLexical::with_key_sources(
                        stores_of(fixture),
                        Arc::clone(&fixture.custody),
                        brain_core::bounds::SlotStoreBounds::for_machine(
                            brain_core::bounds::active(),
                        ),
                    ),
                )
            };
            // The published index predates the replayed derivation, as a crash
            // after the WAL append and before the publication leaves it.
            drop(SpaceLexical::open(lexical(&fixture).dirs().as_ref(), address).unwrap());
            let record = record_of(&fixture, &[derivation(&fixture, "a meeting")]);
            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            let [statement] = derived_state(&fixture).statements.try_into().unwrap();

            let (handle, joiner) =
                spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
            drop(handle);
            joiner.join().unwrap();

            // With an empty tail, only the published index can answer.
            let retriever = TantivyLexicalRetriever::new(lexical_indexes(lexical(&fixture).dirs()));
            let published = retriever
                .published_statements(address, generation, &mut || {})
                .unwrap();
            let hits = retriever
                .retrieve_facts(
                    address,
                    generation,
                    &LexicalQuery {
                        terms: vec!["meeting".into()],
                        ..LexicalQuery::default()
                    },
                    &StatementTail::default().with_published(published).unwrap(),
                    &LexicalRetrieverConfig::default(),
                )
                .unwrap();
            assert_eq!(
                hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
                [RankedItemId::Statement(
                    brain_core::StatementId::from_bytes(statement)
                )],
            );
        }

        #[test]
        fn derivation_replay_repeat_is_exact_repeat() {
            let fixture = seeded();
            let extraction = derivation(&fixture, "a meeting");
            let record = record_of(&fixture, std::slice::from_ref(&extraction));
            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            let committed = derived_state(&fixture).receipt.unwrap();

            let outcome = with_generation(&fixture, |_, db, keys| {
                let txn = db.statement_write_txn().unwrap();
                let applied =
                    apply_space_derivation_in_txn(&txn, &extraction, keys, Lsn(5)).unwrap();
                *applied.outcome()
            });
            assert_eq!(outcome, SpaceDerivationOutcome::ExactRepeat(committed));
        }

        #[test]
        fn derivation_replay_of_another_set_for_a_published_generation_keeps_the_committed_set() {
            let fixture = seeded();
            let record = record_of(&fixture, &[derivation(&fixture, "a meeting")]);
            let other = record_of(&fixture, &[derivation(&fixture, "a different meeting")]);
            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            let applied = derived_state(&fixture);

            replay(&fixture, None, Lsn(4), &other).unwrap();
            assert_eq!(
                derived_state(&fixture),
                applied,
                "the derivation generation is published once; a later set for it writes nothing"
            );
        }

        #[test]
        fn derivation_replay_of_a_request_repeated_with_different_content_writes_nothing() {
            let fixture = seeded();
            let identity = identity_of(&fixture);
            let record = record_of(
                &fixture,
                &[request_derivation(identity, fixture.namespace, 0x61)],
            );
            let conflicting = record_of(
                &fixture,
                &[request_derivation_with_digest(
                    identity,
                    fixture.namespace,
                    0x61,
                    0x99,
                )],
            );
            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            let applied = (derived_state(&fixture), request_receipt(&fixture, 0x61));

            replay(&fixture, None, Lsn(4), &conflicting).unwrap();
            assert_eq!(
                (derived_state(&fixture), request_receipt(&fixture, 0x61)),
                applied,
                "the repeated request is refused as the live apply refused it"
            );
            assert_eq!(
                (derived_state(&fixture), request_receipt(&fixture, 0x61)),
                applied,
                "a refusal commits nothing"
            );
        }

        #[test]
        fn derivation_replay_verifies_pending_repair() {
            let fixture = seeded();
            let record = record_of(&fixture, &[derivation(&fixture, "a meeting")]);
            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            let committed = derived_state(&fixture);
            let intent = record_intent(&fixture, DERIVATION_LSN);

            replay(&fixture, Some(intent), DERIVATION_LSN, &record).unwrap();
            assert_eq!(
                derived_state(&fixture),
                committed,
                "verification applies nothing again"
            );

            let refused = replay(&fixture, Some(intent), Lsn(1), &record).unwrap_err();
            let identity = committed.receipt.unwrap().identity();
            let expected = format!(
                "pending repair requires exact committed derivation evidence in generation {} at lsn 1",
                identity.generation()
            );
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail) if *detail == expected),
                "{refused:?}"
            );
        }

        #[test]
        fn derivation_replay_of_a_three_entry_record_is_idempotent() {
            let fixture = seeded();
            let extraction = derivation(&fixture, "a meeting");
            let record = record_of(&fixture, &three(&fixture, &extraction, 0x61, 0x62));
            assert_eq!(record.entries().len(), 3);

            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            let applied = derived_state(&fixture);
            assert_eq!(applied.statements.len(), 1);
            assert!(
                !applied.queued,
                "the extraction entry settles its queue row"
            );
            assert_eq!(applied.receipt.unwrap().lsn(), DERIVATION_LSN);
            for tag in [0x61, 0x62] {
                let receipt = request_receipt(&fixture, tag).expect("every entry is committed");
                assert_eq!(
                    receipt.lsn(),
                    DERIVATION_LSN,
                    "every entry shares the record LSN"
                );
            }

            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            assert_eq!(
                derived_state(&fixture),
                applied,
                "a second replay writes nothing"
            );

            let outcomes = with_generation(&fixture, |_, db, keys| {
                commit_space_derivations(
                    db.statement_write_txn().unwrap(),
                    three(&fixture, &extraction, 0x61, 0x62).as_slice(),
                    keys,
                    Lsn(5),
                )
                .unwrap()
            });
            assert_eq!(outcomes.len(), 3);
            for applied in &outcomes {
                assert!(
                    matches!(applied.outcome(), SpaceDerivationOutcome::ExactRepeat(receipt)
                        if receipt.lsn() == DERIVATION_LSN),
                    "{:?}",
                    applied.outcome()
                );
            }
        }

        #[test]
        fn derivation_replay_leaves_out_the_entry_the_apply_refuses_and_commits_the_rest() {
            let fixture = seeded();
            let extraction = derivation(&fixture, "a meeting");
            let identity = extraction.identity();
            let record = record_of(
                &fixture,
                &[
                    extraction,
                    request_derivation(identity, fixture.namespace, 0x61),
                ],
            );
            // A fresh request before a request that conflicts with its receipt.
            let conflicting = record_of(
                &fixture,
                &[
                    request_derivation(identity, fixture.namespace, 0x63),
                    request_derivation_with_digest(identity, fixture.namespace, 0x61, 0x99),
                ],
            );
            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            let committed = derived_state(&fixture);

            let receipt = request_receipt(&fixture, 0x61);
            replay(&fixture, None, Lsn(4), &conflicting).unwrap();
            assert!(
                request_receipt(&fixture, 0x63).is_some(),
                "the fresh request commits"
            );
            assert_eq!(derived_state(&fixture), committed);
            assert_eq!(
                request_receipt(&fixture, 0x61),
                receipt,
                "the conflicting request is left out"
            );
        }

        #[test]
        fn derivation_replay_verifies_every_entry_of_a_pending_repair() {
            let fixture = seeded();
            let extraction = derivation(&fixture, "a meeting");
            let record = record_of(&fixture, &three(&fixture, &extraction, 0x61, 0x62));
            replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
            let committed = derived_state(&fixture);
            let intent = record_intent(&fixture, DERIVATION_LSN);

            replay(&fixture, Some(intent), DERIVATION_LSN, &record).unwrap();
            assert_eq!(derived_state(&fixture), committed);

            // The last entry was never committed.
            let unproven = record_of(&fixture, &three(&fixture, &extraction, 0x61, 0x64));
            let refused = replay(&fixture, Some(intent), DERIVATION_LSN, &unproven).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
                    if detail.starts_with("pending repair requires exact committed derivation evidence")),
                "{refused:?}"
            );
            assert_eq!(
                request_receipt(&fixture, 0x64),
                None,
                "verification writes nothing"
            );
        }

        #[test]
        fn derivation_replay_refuses_an_unsettled_pending_repair() {
            let fixture = seeded();
            let record = record_of(&fixture, &[derivation(&fixture, "a meeting")]);
            let before = derived_state(&fixture);
            let intent = record_intent(&fixture, DERIVATION_LSN);
            let refused = replay(&fixture, Some(intent), DERIVATION_LSN, &record).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
                    if detail.starts_with("pending repair requires exact committed derivation evidence")),
                "{refused:?}"
            );
            assert_eq!(
                derived_state(&fixture),
                before,
                "verification writes nothing"
            );
        }

        /// A claim correction of the statement a replayed extraction derived.
        mod edit {
            use brain_core::{StatementId, TombstoneReason};
            use brain_metadata::space_edit::{
                SpaceEdit, SpaceEditAnswer, SpaceEditOp, SpaceEditOrigin, SpaceEditReceipt,
            };
            use brain_storage::wal::payload::ClaimWriter;

            use super::super::super::super::space_operations::edit_record;
            use super::*;

            const EDIT_LSN: Lsn = Lsn(4);

            fn tombstone(fixture: &Fixture, request: u8, statement: [u8; 16]) -> SpaceEditPayload {
                with_generation(fixture, |identity, _, keys| {
                    let origin = SpaceEditOrigin {
                        identity,
                        namespace: fixture.namespace,
                        request_id: RequestId::from([request; 16]),
                        request_digest: [request; 32],
                        at_unix_nanos: 60,
                        writer: ClaimWriter::new(2, 7, 8, None, None).unwrap(),
                        subject: None,
                    };
                    let op = SpaceEditOp::Tombstone {
                        id: StatementId::from_bytes(statement),
                        reason: TombstoneReason::UserRequest,
                    };
                    edit_record(&SpaceEdit::new(origin, op).unwrap(), keys).unwrap()
                })
            }

            fn replay_edit(
                fixture: &Fixture,
                pending: Option<SpaceRepairIntent>,
                lsn: Lsn,
                record: &SpaceEditPayload,
            ) -> Result<(), MetadataSinkError> {
                let shared = Arc::new(MetadataDb::open(fixture.layout.metadata_db()).unwrap());
                let stores =
                    NamespaceStores::try_new(shared, &fixture.root.path().join("0")).unwrap();
                let recovery = SpaceRecovery::new(
                    fixture.custody.clone(),
                    pending.into_iter().collect(),
                    REPAIR_CAPACITY,
                )
                .unwrap();
                recovery.apply_edit(&stores, lsn, record)
            }

            fn receipt(fixture: &Fixture, request: u8) -> Option<SpaceEditReceipt> {
                with_generation(fixture, |identity, db, _| {
                    let txn = db.read_txn().unwrap();
                    read_space_edit_receipt(
                        &txn,
                        identity,
                        fixture.namespace,
                        RequestId::from([request; 16]),
                    )
                    .unwrap()
                })
            }

            /// A target generation holding the extraction's derived claim, and
            /// the claim's statement id.
            fn derived() -> (Fixture, [u8; 16]) {
                let fixture = seeded();
                let record = record_of(&fixture, &[derivation(&fixture, "a meeting")]);
                replay(&fixture, None, DERIVATION_LSN, &record).unwrap();
                let [derived] = derived_state(&fixture).statements[..] else {
                    panic!("the replayed extraction derives one claim");
                };
                (fixture, derived)
            }

            #[test]
            fn edit_replay_commits_once_and_verifies_a_pending_repair() {
                let (fixture, derived) = derived();
                let record = tombstone(&fixture, 0x91, derived);
                let decoded = SpaceEditPayload::decode(&record.encode()).unwrap();
                replay_edit(&fixture, None, EDIT_LSN, &decoded).unwrap();
                let committed = receipt(&fixture, 0x91).expect("replay wrote the receipt");
                assert_eq!(committed.lsn(), EDIT_LSN);
                assert_eq!(
                    committed.answer(),
                    SpaceEditAnswer::Tombstoned {
                        id: StatementId::from_bytes(derived),
                        reason: TombstoneReason::UserRequest,
                    }
                );

                replay_edit(&fixture, None, EDIT_LSN, &record).unwrap();
                assert_eq!(
                    receipt(&fixture, 0x91),
                    Some(committed),
                    "a repeat writes nothing"
                );

                let intent = record_intent(&fixture, EDIT_LSN);
                replay_edit(&fixture, Some(intent), EDIT_LSN, &record).unwrap();
                let unproven = tombstone(&fixture, 0x93, derived);
                let refused = replay_edit(&fixture, Some(intent), EDIT_LSN, &unproven).unwrap_err();
                assert!(
                    matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
                        if detail.starts_with("pending repair requires exact committed edit evidence")),
                    "{refused:?}"
                );
                assert_eq!(receipt(&fixture, 0x93), None, "verification writes nothing");
            }

            #[test]
            fn edit_replay_refuses_a_record_its_generation_cannot_commit() {
                let (fixture, derived) = derived();
                let absent = tombstone(&fixture, 0x94, [0x5F; 16]);
                let refused = replay_edit(&fixture, None, EDIT_LSN, &absent).unwrap_err();
                assert!(
                    matches!(&refused, MetadataSinkError::Corruption(detail)
                        if detail.starts_with("space edit at lsn 4")),
                    "{refused:?}"
                );
                assert_eq!(receipt(&fixture, 0x94), None);

                let valid = tombstone(&fixture, 0x95, derived);
                let mut body = valid.body().to_vec();
                body[0] = 9;
                let unreadable = SpaceEditPayload::new(
                    valid.identity(),
                    valid.local_namespace(),
                    valid.request_id(),
                    valid.at_unix_nanos(),
                    body,
                )
                .unwrap();
                let refused = replay_edit(&fixture, None, EDIT_LSN, &unreadable).unwrap_err();
                assert!(
                    matches!(&refused, MetadataSinkError::Corruption(detail)
                        if detail.contains("schema 9")),
                    "{refused:?}"
                );
                assert_eq!(receipt(&fixture, 0x95), None);
            }
        }
    }

    mod schema;

    mod usage {
        use brain_metadata::space_usage::{usage_of, SpaceMemoryUsage, SpaceUsageOutcome};

        use super::*;

        const USAGE_REQUEST: RequestId = RequestId(uuid::Uuid::from_bytes([0x71; 16]));
        const USAGE_DIGEST: [u8; 32] = [0x72; 32];
        const USAGE_AT: u64 = 50;
        const USAGE_LSN: Lsn = Lsn(2);
        const USED: u8 = 0;

        /// A `SpaceUsage` record body: `schema | digest | count | (memory | verdict)*`.
        fn body(items: &[(MemoryId, u8)]) -> Vec<u8> {
            let mut body = vec![1];
            body.extend_from_slice(&USAGE_DIGEST);
            body.push(u8::try_from(items.len()).unwrap());
            for (memory, verdict) in items {
                body.extend_from_slice(&memory.to_be_bytes());
                body.push(*verdict);
            }
            body
        }

        fn usage_record(
            fixture: &Fixture,
            encode: &SpaceEncodePayload,
            request: RequestId,
            body: Vec<u8>,
        ) -> SpaceUsagePayload {
            SpaceUsagePayload::new(
                encode.identity(),
                fixture.namespace,
                request,
                USAGE_AT,
                body,
            )
            .unwrap()
        }

        fn used_record(fixture: &Fixture, encode: &SpaceEncodePayload) -> SpaceUsagePayload {
            usage_record(
                fixture,
                encode,
                USAGE_REQUEST,
                body(&[(fixture.memory(), USED)]),
            )
        }

        fn replay(
            fixture: &Fixture,
            pending: Option<SpaceRepairIntent>,
            lsn: Lsn,
            record: &SpaceUsagePayload,
        ) -> Result<(), MetadataSinkError> {
            let shared = Arc::new(MetadataDb::open(fixture.layout.metadata_db()).unwrap());
            let stores = NamespaceStores::try_new(shared, &fixture.root.path().join("0")).unwrap();
            let recovery = SpaceRecovery::new(
                fixture.custody.clone(),
                pending.into_iter().collect(),
                REPAIR_CAPACITY,
            )
            .unwrap();
            recovery.apply_usage(&stores, lsn, record)
        }

        /// The memory's usage row and the request's receipt LSN.
        fn counted(fixture: &Fixture) -> (Option<SpaceMemoryUsage>, Option<Lsn>) {
            let (pin, _, _) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
            let identity = pin.identity();
            let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
            let txn = db.read_txn().unwrap();
            let scope =
                RowScope::from_bytes(fixture.namespace.raw(), <[u8; 16]>::from(identity.space()));
            let row = usage_of(&txn, scope, fixture.memory()).unwrap();
            let receipt =
                read_space_usage_receipt(&txn, identity, fixture.namespace, USAGE_REQUEST)
                    .unwrap()
                    .map(|receipt| receipt.lsn());
            (row, receipt)
        }

        #[test]
        fn usage_replay_counts_an_uncommitted_record_once_at_boot() {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let record = used_record(&fixture, &encode);
            fixture.write_wal(vec![encode.wal_record(), record.wal_record()]);
            let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder)))
                .unwrap_or_else(|error| panic!("feedback replay refused the boot: {error}"));
            drop(handle);
            joiner.join().unwrap();

            let (row, receipt) = counted(&fixture);
            let row = row.expect("replay counts the feedback");
            assert_eq!((row.used, row.not_used, row.wrong), (1, 0, 0));
            assert_eq!(row.applied_lsn, USAGE_LSN.raw());
            assert_eq!(receipt, Some(USAGE_LSN));

            replay(&fixture, None, USAGE_LSN, &record).unwrap();
            assert_eq!(
                counted(&fixture),
                (Some(row), Some(USAGE_LSN)),
                "a second replay counts nothing"
            );

            let (pin, _, _) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
            let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
            let batch = usage_batch_of_record(&record).unwrap();
            let outcome = commit_space_usage(db.write_txn().unwrap(), &batch, Lsn(5)).unwrap();
            assert!(
                matches!(outcome, SpaceUsageOutcome::ExactRepeat(_)),
                "{outcome:?}"
            );
        }

        #[test]
        fn usage_replay_refuses_a_corrupt_body_as_corruption() {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let corrupt = usage_record(
                &fixture,
                &encode,
                USAGE_REQUEST,
                body(&[(fixture.memory(), 9)]),
            );
            fixture.write_wal(vec![encode.wal_record(), corrupt.wal_record()]);
            match spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))) {
                Err(ShardError::Recovery(RecoveryError::SinkError {
                    lsn: 2,
                    source: MetadataSinkError::Corruption(detail),
                })) => assert!(detail.contains("verdict 9 is unknown"), "{detail}"),
                Err(error) => panic!("unexpected startup refusal: {error}"),
                Ok(_) => panic!("replay accepted a usage record it cannot decode"),
            }
        }

        #[test]
        fn usage_replay_conflicting_repeat_is_corruption() {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            drop(seed_fixture_target(&fixture, &encode));
            replay(&fixture, None, USAGE_LSN, &used_record(&fixture, &encode)).unwrap();
            let applied = counted(&fixture);

            let mut other = body(&[(fixture.memory(), USED)]);
            other[1] ^= 0xFF;
            let conflicting = usage_record(&fixture, &encode, USAGE_REQUEST, other);
            let refused = replay(&fixture, None, Lsn(3), &conflicting).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::Corruption(_)),
                "{refused:?}"
            );
            assert_eq!(counted(&fixture), applied, "a refusal counts nothing");
        }

        #[test]
        fn usage_replay_verifies_pending_repair() {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            drop(seed_fixture_target(&fixture, &encode));
            let record = used_record(&fixture, &encode);
            replay(&fixture, None, USAGE_LSN, &record).unwrap();
            let committed = counted(&fixture);
            let intent = record_intent(&fixture, USAGE_LSN);

            replay(&fixture, Some(intent), USAGE_LSN, &record).unwrap();
            assert_eq!(counted(&fixture), committed, "verification counts nothing");

            let unproven = usage_record(
                &fixture,
                &encode,
                RequestId::from([0x73; 16]),
                body(&[(fixture.memory(), USED)]),
            );
            let refused = replay(&fixture, Some(intent), USAGE_LSN, &unproven).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
                    if detail.starts_with("pending repair requires exact committed usage evidence")),
                "{refused:?}"
            );
        }

        #[test]
        fn usage_replay_verifies_two_pending_repairs_each_against_its_own_slot() {
            let fixture = Fixture::new();
            let target = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let sibling = fixture.payload(DIRTY_SIBLING, SIBLING_TEXT);
            drop(seed_fixture_space(&fixture, DIRTY_TARGET, &target));
            drop(seed_fixture_space(&fixture, DIRTY_SIBLING, &sibling));
            let target_usage = used_record(&fixture, &target);
            let sibling_usage = used_record(&fixture, &sibling);
            let sibling_lsn = Lsn(USAGE_LSN.raw() + 1);
            replay(&fixture, None, USAGE_LSN, &target_usage).unwrap();
            replay(&fixture, None, sibling_lsn, &sibling_usage).unwrap();
            let committed = counted(&fixture);
            let target_intent = record_intent_for(&fixture, DIRTY_TARGET, USAGE_LSN);
            let sibling_intent = record_intent_for(&fixture, DIRTY_SIBLING, sibling_lsn);
            assert_eq!(
                pending_intents(&fixture),
                vec![target_intent, sibling_intent],
                "both slots hold a repair intent at once"
            );

            let shared = Arc::new(MetadataDb::open(fixture.layout.metadata_db()).unwrap());
            let stores = NamespaceStores::try_new(shared, &fixture.root.path().join("0")).unwrap();
            let recovery = SpaceRecovery::new(
                fixture.custody.clone(),
                vec![sibling_intent, target_intent],
                REPAIR_CAPACITY,
            )
            .unwrap();
            recovery
                .apply_usage(&stores, USAGE_LSN, &target_usage)
                .unwrap();
            recovery
                .apply_usage(&stores, sibling_lsn, &sibling_usage)
                .unwrap();
            recovery
                .apply_usage(&stores, USAGE_LSN, &target_usage)
                .unwrap();
            let refused = recovery
                .apply_usage(&stores, sibling_lsn, &target_usage)
                .unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
                    if detail.contains("pending space repair ceiling")),
                "the target's ceiling holds beside the sibling's higher one: {refused:?}"
            );
            drop((recovery, stores));
            assert_eq!(counted(&fixture), committed, "verification counts nothing");
            assert!(
                SpaceRecovery::new(
                    fixture.custody.clone(),
                    vec![target_intent, target_intent],
                    REPAIR_CAPACITY,
                )
                .is_err(),
                "a slot holds at most one intent"
            );
        }
    }

    /// Runs `f` against the target generation's records, its pin and its
    /// entity keys.
    fn with_target<T>(
        fixture: &Fixture,
        f: impl FnOnce(SpaceIdentity, &MetadataDb, &PublishedSpaceRecords, &dyn EntityKeysForTests) -> T,
    ) -> T {
        let control = MetadataDb::open(fixture.paths.metadata_db()).unwrap();
        let generation = fixture
            .custody
            .open_generation_custody_existing(&fixture.paths)
            .unwrap();
        let (_, mut generation, ring) = generation.into_parts();
        let (keystore, ring) = (&mut generation, ring.as_ref());
        let selected = select_active_space(
            &control,
            &fixture.catalog,
            fixture.namespace,
            SpaceId::from([DIRTY_TARGET; 16]),
            keystore,
            ring,
            LIMIT,
        )
        .unwrap();
        let placement = selected.placement();
        let PlacementState::Active(evidence) = placement.state() else {
            panic!("published fixture must have active placement");
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
        let identity = placement.intent().identity();
        let (db, pin) = selected.pin().unwrap().open_clean_pinned(CACHE).unwrap();
        let root = GenerationRootKeys::new(identity, keystore, ring).unwrap();
        let keys = root.entity_keys(binding).unwrap();
        f(identity, &db, &pin, &keys)
    }

    use brain_metadata::EntityKeys as EntityKeysForTests;

    fn stores_of(fixture: &Fixture) -> NamespaceStores {
        let shared = Arc::new(MetadataDb::open(fixture.layout.metadata_db()).unwrap());
        NamespaceStores::try_new(shared, &fixture.root.path().join("0")).unwrap()
    }

    mod lexical_refile {
        use super::*;
        use brain_metadata::{tables::lexical_postings as postings, AnalyzerFingerprint};

        fn boot(fixture: &Fixture) {
            let (handle, joiner) =
                spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
            drop(handle);
            joiner.join().unwrap();
        }

        fn seeded_with_foreign_postings() -> Fixture {
            let fixture = Fixture::new();
            let payload = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            fixture.write_wal(vec![payload.wal_record()]);
            boot(&fixture);
            with_target(&fixture, |_, db, _, _| {
                let txn = db.statement_write_txn().unwrap();
                postings::clear_corpus(&txn).unwrap();
                postings::stamp_analyzer(&txn, AnalyzerFingerprint::new([0xab; 32])).unwrap();
                txn.commit_durable().unwrap();
            });
            fixture
        }

        fn assert_refiled(fixture: &Fixture) {
            with_target(fixture, |identity, db, _, keys| {
                let txn = db.read_txn().unwrap();
                let analyzer = ProcessLexicalAnalyzer;
                assert_eq!(
                    postings::analyzer_fingerprint(&txn).unwrap(),
                    Some(analyzer.fingerprint())
                );
                let key = postings::lexical_key(
                    &txn,
                    Some(keys),
                    fixture.namespace.raw(),
                    identity.space(),
                )
                .unwrap();
                let mut terms = Vec::new();
                analyzer.terms(DIRTY_TEXT, &mut terms);
                let reader = postings::PostingsReader::open(&txn).unwrap();
                let matches = reader
                    .memories(&key.digest(&terms[0]))
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                assert_eq!(matches, vec![fixture.memory()]);
            });
        }

        #[test]
        fn generation_term_admission_preserves_published_rows_when_a_derived_input_is_malformed() {
            use brain_metadata::tables::{
                statement::{StatementMetadata, STATEMENTS_BY_EVIDENCE_TABLE},
                ArchiveBytes,
            };
            use postings::{
                generation_terms_cover, records_lexical_frontier, GenerationTermReader,
            };
            use redb::TableDefinition;

            let fixture = Fixture::new();
            let payload = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            fixture.write_wal(vec![payload.wal_record()]);
            boot(&fixture);
            with_target(&fixture, |identity, db, _, keys| {
                let scope = RowScope::new(fixture.namespace, identity.space());
                let analyzer = ProcessLexicalAnalyzer;
                let fingerprint = analyzer.fingerprint();
                let records = db.read_txn().unwrap();
                let covered = records_lexical_frontier(&records, 1).unwrap().unwrap();
                let replacement = covered.next();
                let memory = fixture.memory();
                let mut terms = Vec::new();
                analyzer.terms(DIRTY_TEXT, &mut terms);
                let memberships = || terms.iter().map(|term| (memory, term.as_str()));
                let raw_statements =
                    TableDefinition::<[u8; 16], ArchiveBytes<StatementMetadata>>::new("statements");
                let fact = *uuid::Uuid::new_v4().as_bytes();
                let evidence = (
                    scope.namespace_id,
                    scope.space_id_bytes,
                    memory.to_be_bytes(),
                    fact,
                );

                let write = db.statement_write_txn().unwrap();
                write
                    .open_table(raw_statements)
                    .unwrap()
                    .insert(fact, &[255_u8][..])
                    .unwrap();
                write
                    .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                    .unwrap()
                    .insert(evidence, ())
                    .unwrap();
                write
                    .open_table(NEXT_LSN_TABLE)
                    .unwrap()
                    .insert((), replacement.next().raw())
                    .unwrap();
                write.commit_durable().unwrap();

                let lexical = LexicalIndexing::new(&analyzer, keys);
                assert!(lexical
                    .reconcile_generation_terms(db, scope, NonZeroUsize::MIN)
                    .is_err());
                let read = db.read_txn().unwrap();
                assert!(!generation_terms_cover(&read, fingerprint, replacement).unwrap());
                assert_eq!(postings::generation_term_frontier(&read).unwrap(), covered);
                let staged = TableDefinition::<([u8; 16], [u8; 32]), (bool, u32)>::new(
                    "lexical_generation_term_rebuild_counts",
                );
                // One contribution per batch writes body rows before the faulty fact is read.
                assert!(
                    !redb::ReadableTableMetadata::is_empty(&read.open_table(staged).unwrap())
                        .unwrap()
                );
                for read in [&records, &read] {
                    let reader = GenerationTermReader::after_recount(
                        read,
                        scope,
                        keys,
                        fingerprint,
                        covered,
                        memberships(),
                    )
                    .unwrap();
                    assert_eq!(reader.document_frequency(&terms[0]).unwrap(), 1);
                }
                drop((records, read));

                // A dangling reverse reference supplies no derived terms.
                let write = db.statement_write_txn().unwrap();
                write
                    .open_table(raw_statements)
                    .unwrap()
                    .remove(fact)
                    .unwrap();
                write.commit_durable().unwrap();
                assert_eq!(
                    lexical
                        .reconcile_generation_terms(db, scope, NonZeroUsize::MIN)
                        .unwrap(),
                    Some(1)
                );
                let read = db.read_txn().unwrap();
                assert!(generation_terms_cover(&read, fingerprint, replacement).unwrap());
                let reader = GenerationTermReader::after_recount(
                    &read,
                    scope,
                    keys,
                    fingerprint,
                    replacement,
                    memberships(),
                )
                .unwrap();
                assert_eq!(reader.document_frequency(&terms[0]).unwrap(), 1);
            });
        }

        #[test]
        fn a_boot_refiles_postings_stamped_by_another_analyzer_before_the_space_serves() {
            let fixture = seeded_with_foreign_postings();
            boot(&fixture);
            assert_refiled(&fixture);
        }

        #[tokio::test]
        async fn a_boot_of_a_created_space_with_no_memory_opens_clean_and_stamps_it() {
            let fixture = Fixture::new();
            let (identity, _) = fixture.provisioned(DIRTY_TARGET);
            with_target(&fixture, |_, db, _, _| {
                assert_eq!(
                    postings::analyzer_fingerprint(&db.read_txn().unwrap()).unwrap(),
                    None
                );
            });
            let mut boot = None;
            let events = crate::logging::capture_json(|| {
                boot = Some(spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap());
            });
            let (handle, joiner) = boot.unwrap();
            let result = handle
                .dispatch_op(
                    RequestBody::Recall(cue("empty")),
                    fixture_caller(DIRTY_TARGET),
                    tracing::Span::none(),
                )
                .await;
            drop(handle);
            tokio::task::spawn_blocking(move || joiner.join())
                .await
                .unwrap()
                .unwrap();
            assert!(
                events.iter().all(|event| !matches!(
                    event["fields"]["message"].as_str(),
                    Some(
                        "namespace generation custody recovery failed"
                            | "generation lexical custody unavailable"
                            | "space records recovery failed"
                    )
                )),
                "empty generation produced a custody or records fault: {events:?}"
            );
            assert!(
                matches!(result.unwrap(), DispatchOutcome::Single(ResponseBody::Recall(frame)) if frame.memories.is_empty())
            );
            with_target(&fixture, |_, db, _, _| {
                assert_eq!(
                    postings::analyzer_fingerprint(&db.read_txn().unwrap()).unwrap(),
                    Some(ProcessLexicalAnalyzer.fingerprint())
                );
            });
            let paths = brain_storage::SpaceGenerationPaths::new(
                fixture.catalog.shard_root(),
                &fixture.paths,
                identity,
            )
            .unwrap();
            use brain_storage::layout::{MEMORY_TEXT_TANTIVY_DIR, STATEMENTS_TANTIVY_DIR};
            for index in [MEMORY_TEXT_TANTIVY_DIR, STATEMENTS_TANTIVY_DIR] {
                assert!(!paths.derived().join(index).try_exists().unwrap());
            }
        }

        #[test]
        fn a_lifted_namespace_refiles_postings_stamped_by_another_analyzer() {
            let fixture = seeded_with_foreign_postings();
            let stores = stores_of(&fixture);
            let replay = replay_held_namespace(
                &stores,
                fixture.custody.clone(),
                &fixture.layout,
                SHARD,
                fixture.namespace,
                fixture.paths.uuid(),
                REPAIR_CAPACITY,
                Vec::new(),
            )
            .unwrap();
            assert_eq!(replay.replayed, 0);
            drop(stores);
            assert_refiled(&fixture);
        }
    }

    mod links {
        use brain_metadata::{
            link_queue, read_space_link_receipt, LinkStageOutcome, SimilarLink, SourceLinks,
            SpaceLinkReceipt,
        };

        use super::*;

        const LINK_LSN: Lsn = Lsn(3);
        const LINKED_AT: u64 = 60;
        const BATCH: [u8; 16] = [0x4C; 16];

        fn second_memory(fixture: &Fixture) -> MemoryId {
            MemoryId::pack(fixture.namespace.raw(), 41, 1)
        }

        /// The target generation holding two encoded memories at LSNs 1 and
        /// 2, both queued for linking: a generation rewound to before its
        /// link record.
        fn seeded() -> Fixture {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let (db, pin) = seed_fixture_target(&fixture, &encode);
            let (_, placement, keys) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
            let second = fixture.encode_payload(
                encode.identity(),
                &keys,
                SpaceId::from([DIRTY_TARGET; 16]),
                second_memory(&fixture),
                RequestId::from([5; 16]),
                SIBLING_TEXT,
                false,
                [0.5; brain_core::VECTOR_DIM],
            );
            pin.commit_encode_indexed(&db, fixture.namespace, placement, Lsn(2), &second, &keys)
                .unwrap();
            drop((db, pin));
            fixture
        }

        /// The first memory links to the second at `weight`; the second has
        /// nothing to link.
        fn link_record(fixture: &Fixture, batch: [u8; 16], weight: f32) -> SpaceLinkPayload {
            let identity = with_target(fixture, |identity, _, _, _| identity);
            let linked = SourceLinks::new(
                fixture.memory(),
                LinkStageOutcome::Linked,
                vec![SimilarLink::new(second_memory(fixture), weight).unwrap()],
                LinkStageOutcome::Empty,
            )
            .unwrap();
            let unlinked = SourceLinks::empty(second_memory(fixture)).unwrap();
            let body = SpaceLinkBatch::new(
                identity,
                fixture.namespace,
                batch,
                LINKED_AT,
                vec![linked, unlinked],
            )
            .unwrap()
            .encode_body();
            SpaceLinkPayload::new(identity, fixture.namespace, batch, LINKED_AT, body).unwrap()
        }

        fn replay(
            fixture: &Fixture,
            pending: Option<SpaceRepairIntent>,
            lsn: Lsn,
            record: &SpaceLinkPayload,
        ) -> Result<(), MetadataSinkError> {
            let recovery = SpaceRecovery::new(
                fixture.custody.clone(),
                pending.into_iter().collect(),
                REPAIR_CAPACITY,
            )
            .unwrap();
            recovery.apply_link(&stores_of(fixture), lsn, record)
        }

        #[derive(Debug, PartialEq)]
        struct LinkState {
            edges: usize,
            queued: Vec<MemoryId>,
            receipt: Option<SpaceLinkReceipt>,
        }

        fn link_state(fixture: &Fixture) -> LinkState {
            with_target(fixture, |identity, db, _, _| {
                let txn = db.read_txn().unwrap();
                LinkState {
                    edges: redb::ReadableTableMetadata::len(
                        &txn.open_table(edge::EDGES_TABLE).unwrap(),
                    )
                    .unwrap() as usize,
                    queued: link_queue(&txn, 8).unwrap(),
                    receipt: read_space_link_receipt(&txn, identity, BATCH).unwrap(),
                }
            })
        }

        #[test]
        fn links_replay_of_a_rewound_generation_applies_exactly_once() {
            let fixture = seeded();
            let record = link_record(&fixture, BATCH, 0.9);
            let before = link_state(&fixture);
            assert_eq!(before.edges, 0);
            assert_eq!(before.queued.len(), 2, "both memories await linking");
            assert_eq!(before.receipt, None);

            replay(&fixture, None, LINK_LSN, &record).unwrap();
            let applied = link_state(&fixture);
            assert_eq!(
                applied.edges, 2,
                "the similarity edge and its mirror are written"
            );
            assert!(applied.queued.is_empty(), "both sources settle");
            let receipt = applied.receipt.expect("replay writes the receipt");
            assert_eq!(receipt.lsn(), LINK_LSN);
            assert_eq!((receipt.sources(), receipt.similar()), (2, 1));

            replay(&fixture, None, LINK_LSN, &record).unwrap();
            assert_eq!(
                link_state(&fixture),
                applied,
                "a second replay writes nothing"
            );
        }

        #[test]
        fn links_replay_conflicting_digest_is_corruption() {
            let fixture = seeded();
            replay(&fixture, None, LINK_LSN, &link_record(&fixture, BATCH, 0.9)).unwrap();
            let applied = link_state(&fixture);

            let conflicting = link_record(&fixture, BATCH, 0.5);
            let refused = replay(&fixture, None, Lsn(4), &conflicting).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::Corruption(detail)
                    if detail.contains("repeated with different content")),
                "{refused:?}"
            );
            assert_eq!(link_state(&fixture), applied, "a refusal commits nothing");
        }

        #[test]
        fn links_replay_refuses_a_body_that_does_not_decode() {
            let fixture = seeded();
            let record = link_record(&fixture, BATCH, 0.9);
            let mut body = record.body().to_vec();
            body.push(0);
            let corrupt =
                SpaceLinkPayload::new(record.identity(), fixture.namespace, BATCH, LINKED_AT, body)
                    .unwrap();
            let refused = replay(&fixture, None, LINK_LSN, &corrupt).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::Corruption(_)),
                "{refused:?}"
            );
            assert_eq!(link_state(&fixture).receipt, None);
        }

        #[test]
        fn links_replay_verifies_pending_repair() {
            let fixture = seeded();
            let record = link_record(&fixture, BATCH, 0.9);
            replay(&fixture, None, LINK_LSN, &record).unwrap();
            let committed = link_state(&fixture);
            let intent = record_intent(&fixture, LINK_LSN);

            replay(&fixture, Some(intent), LINK_LSN, &record).unwrap();
            assert_eq!(
                link_state(&fixture),
                committed,
                "verification applies nothing again"
            );

            let identity = committed.receipt.unwrap().identity();
            let expected = format!(
                "pending repair requires exact committed link evidence in generation {} at lsn 2",
                identity.generation()
            );
            let refused = replay(&fixture, Some(intent), Lsn(2), &record).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail) if *detail == expected),
                "a receipt at another LSN does not prove the record: {refused:?}"
            );
            let unapplied = link_record(&fixture, [0x4D; 16], 0.9);
            let refused = replay(&fixture, Some(intent), LINK_LSN, &unapplied).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
                    if detail.starts_with("pending repair requires exact committed link evidence")),
                "{refused:?}"
            );
            let conflicting = link_record(&fixture, BATCH, 0.5);
            let refused = replay(&fixture, Some(intent), LINK_LSN, &conflicting).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::Corruption(_)),
                "{refused:?}"
            );
            let refused = replay(&fixture, Some(intent), Lsn(4), &record).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
                    if detail.contains("conflicts with a pending exact space repair")),
                "{refused:?}"
            );
            assert_eq!(
                link_state(&fixture),
                committed,
                "verification writes nothing"
            );
        }
    }

    mod entity_vectors {
        use brain_core::EntityId;
        use brain_metadata::{
            commit_space_derivations, entity_embed_queue, entity_vector_rows,
            read_space_entity_vectors_receipt, DerivationSettlement, DerivedEntity, DerivedGraph,
            EmbedCandidate, QualifiedName, SpaceEntityVectors, SpaceEntityVectorsReceipt,
        };

        use super::*;

        const VECTORS_LSN: Lsn = Lsn(3);
        const EMBEDDED_AT: u64 = 70;
        const BATCH: [u8; 16] = [0x45; 16];
        const MODEL_FP: [u8; 16] = [0x3C; 16];
        const VECTOR: [f32; brain_core::VECTOR_DIM] = [0.5; brain_core::VECTOR_DIM];

        /// The target generation holding one encoded memory at LSN 1 and a
        /// tenant ENTITY_CREATE at LSN 2, its entity now queued for a vector:
        /// a generation rewound to before its entity-vector record.
        fn seeded() -> (Fixture, EntityId) {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            drop(seed_fixture_target(&fixture, &encode));
            let entity = EntityId::from_bytes([0x45; 16]);
            with_target(&fixture, |identity, db, _, keys| {
                let created = DerivedEntity::new(
                    entity,
                    QualifiedName::parse("fixture:Concept").unwrap(),
                    "Acme Corporation".into(),
                    Vec::new(),
                    0.9,
                )
                .unwrap();
                let derivation = {
                    let settlement = DerivationSettlement::Graph(
                        DerivedGraph::new(vec![created], Vec::new(), Vec::new()).unwrap(),
                    );
                    SpaceDerivation::new(
                        identity,
                        fixture.namespace,
                        DerivationOrigin::Request {
                            request_id: RequestId::from([0x44; 16]),
                            request_digest: [0x44; 32],
                        },
                        None,
                        SessionId(2),
                        brain_core::derivation_order::DerivationStamp::new(
                            brain_core::derivation_order::OriginKey::new(
                                settlement.source_revision().unwrap_or(1),
                            )
                            .unwrap(),
                            EMBEDDED_AT,
                        )
                        .unwrap(),
                        settlement,
                    )
                }
                .unwrap();
                commit_space_derivations(
                    db.statement_write_txn().unwrap(),
                    &[derivation],
                    keys,
                    Lsn(2),
                )
                .unwrap();
            });
            (fixture, entity)
        }

        /// The record the live lane would append for the queued entity under
        /// `batch`, embedding `vector`.
        fn vectors_record(
            fixture: &Fixture,
            batch: [u8; 16],
            vector: &[f32; brain_core::VECTOR_DIM],
        ) -> SpaceEntityVectorsPayload {
            with_target(fixture, |identity, db, _, keys| {
                let txn = db.read_txn().unwrap();
                let [EmbedCandidate::Embed(request)] =
                    &entity_embed_queue(&txn, keys, 8).unwrap()[..]
                else {
                    panic!("the created entity is queued with its spelling");
                };
                let entry = request.clone().into_entry(MODEL_FP, vector).unwrap();
                let sealed = SpaceEntityVectors::new(
                    identity,
                    fixture.namespace,
                    batch,
                    EMBEDDED_AT,
                    vec![entry],
                )
                .unwrap()
                .seal(keys)
                .unwrap();
                SpaceEntityVectorsPayload::new(
                    identity,
                    fixture.namespace,
                    batch,
                    EMBEDDED_AT,
                    sealed.body().to_vec(),
                )
                .unwrap()
            })
        }

        fn replay(
            fixture: &Fixture,
            pending: Option<SpaceRepairIntent>,
            lsn: Lsn,
            record: &SpaceEntityVectorsPayload,
        ) -> Result<(), MetadataSinkError> {
            let recovery = SpaceRecovery::new(
                fixture.custody.clone(),
                pending.into_iter().collect(),
                REPAIR_CAPACITY,
            )
            .unwrap();
            recovery.apply_entity_vectors(&stores_of(fixture), lsn, record)
        }

        #[derive(Debug, PartialEq)]
        struct VectorState {
            queued: usize,
            stored: Vec<(EntityId, [u8; 16], bool)>,
            receipt: Option<SpaceEntityVectorsReceipt>,
        }

        fn vector_state(fixture: &Fixture) -> VectorState {
            with_target(fixture, |identity, db, pin, keys| {
                let txn = db.read_txn().unwrap();
                let frames = pin.generation().frame_paths().unwrap();
                let scope = RowScope::from_bytes(
                    fixture.namespace.raw(),
                    <[u8; 16]>::from(identity.space()),
                );
                let page = entity_vector_rows(&txn, &frames, scope, keys, None, 8).unwrap();
                VectorState {
                    queued: entity_embed_queue(&txn, keys, 8).unwrap().len(),
                    stored: page
                        .rows
                        .iter()
                        .map(|row| (row.entity, row.model_fp, row.vector == VECTOR))
                        .collect(),
                    receipt: read_space_entity_vectors_receipt(&txn, identity, BATCH).unwrap(),
                }
            })
        }

        #[test]
        fn entity_vectors_replay_of_a_rewound_generation_applies_exactly_once() {
            let (fixture, entity) = seeded();
            let record = vectors_record(&fixture, BATCH, &VECTOR);
            let before = vector_state(&fixture);
            assert_eq!(before.queued, 1, "the created entity awaits a vector");
            assert!(before.stored.is_empty());
            assert_eq!(before.receipt, None);

            replay(&fixture, None, VECTORS_LSN, &record).unwrap();
            let applied = vector_state(&fixture);
            assert_eq!(applied.queued, 0, "the entity's queue row settles");
            assert_eq!(
                applied.stored,
                [(entity, MODEL_FP, true)],
                "the vector opens from the generation's frames"
            );
            let receipt = applied.receipt.expect("replay writes the receipt");
            assert_eq!(receipt.lsn(), VECTORS_LSN);
            assert_eq!((receipt.entries(), receipt.stored()), (1, 1));

            replay(&fixture, None, VECTORS_LSN, &record).unwrap();
            assert_eq!(
                vector_state(&fixture),
                applied,
                "a second replay writes nothing"
            );
        }

        #[test]
        fn entity_vectors_replay_conflicting_digest_is_corruption() {
            let (fixture, _) = seeded();
            let record = vectors_record(&fixture, BATCH, &VECTOR);
            replay(&fixture, None, VECTORS_LSN, &record).unwrap();
            let applied = vector_state(&fixture);

            let mut body = record.body().to_vec();
            let last = body.len() - 1;
            body[last] ^= 0xFF;
            let conflicting = SpaceEntityVectorsPayload::new(
                record.identity(),
                fixture.namespace,
                BATCH,
                EMBEDDED_AT,
                body,
            )
            .unwrap();
            let refused = replay(&fixture, None, Lsn(4), &conflicting).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::Corruption(_)),
                "{refused:?}"
            );
            assert_eq!(vector_state(&fixture), applied, "a refusal commits nothing");
        }

        #[test]
        fn entity_vectors_replay_verifies_pending_repair() {
            let (fixture, _) = seeded();
            let record = vectors_record(&fixture, BATCH, &VECTOR);
            let unapplied = record_after(&fixture, &record);
            replay(&fixture, None, VECTORS_LSN, &record).unwrap();
            let committed = vector_state(&fixture);
            let intent = record_intent(&fixture, VECTORS_LSN);

            replay(&fixture, Some(intent), VECTORS_LSN, &record).unwrap();
            assert_eq!(
                vector_state(&fixture),
                committed,
                "verification applies nothing again"
            );

            let refused = replay(&fixture, Some(intent), Lsn(2), &record).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
                    if detail.starts_with("pending repair requires exact committed entity vector evidence")),
                "a receipt at another LSN does not prove the record: {refused:?}"
            );
            let refused = replay(&fixture, Some(intent), VECTORS_LSN, &unapplied).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
                    if detail.starts_with("pending repair requires exact committed entity vector evidence")),
                "{refused:?}"
            );
            let refused = replay(&fixture, Some(intent), Lsn(4), &record).unwrap_err();
            assert!(
                matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
                    if detail.contains("conflicts with a pending exact space repair")),
                "{refused:?}"
            );
            assert_eq!(
                vector_state(&fixture),
                committed,
                "verification writes nothing"
            );
        }

        /// The same entry under another batch id, built while the entity is
        /// still queued.
        fn record_after(
            fixture: &Fixture,
            record: &SpaceEntityVectorsPayload,
        ) -> SpaceEntityVectorsPayload {
            let other = vectors_record(fixture, [0x46; 16], &VECTOR);
            assert_ne!(other.batch(), record.batch());
            other
        }
    }

    use brain_storage::recovery::{RecoverySinks, SinkRouteError};

    /// The record kinds every space of the interleaved WAL appends, in the
    /// order each space appends them.
    const INTERLEAVED_KINDS: usize = 6;
    /// The spaces of the interleaved WAL, in the order their records
    /// alternate. The last two hold a pending repair intent at restart.
    const INTERLEAVED_SPACES: [u8; 3] = [21, 22, 23];
    const INTERLEAVED_PENDING: [u8; 2] = [22, 23];
    const INTERLEAVED_LINK_BATCH: [u8; 16] = [0x4C; 16];
    const INTERLEAVED_VECTOR_BATCH: [u8; 16] = [0x45; 16];
    const INTERLEAVED_ENTITY: [u8; 16] = [0x45; 16];
    const INTERLEAVED_USAGE_REQUEST: RequestId = RequestId(uuid::Uuid::from_bytes([0x71; 16]));
    const INTERLEAVED_ENTITY_REQUEST: RequestId = RequestId(uuid::Uuid::from_bytes([0x44; 16]));
    const INTERLEAVED_SPELLING: &str = "Acme Corporation";

    /// The WAL LSN of space `space`'s record of kind `kind`: every kind is
    /// appended by each space in turn before the next kind.
    fn interleaved_lsn(kind: usize, space: usize) -> Lsn {
        Lsn((kind * INTERLEAVED_SPACES.len() + space + 1) as u64)
    }

    fn interleaved_second_memory(fixture: &Fixture) -> MemoryId {
        MemoryId::pack(fixture.namespace.raw(), 41, 1)
    }

    /// One exact-space WAL record as the live owner appends it.
    enum SpaceRecord {
        Encode(Box<SpaceEncodePayload>),
        Transaction(SpaceTransactionPayload),
        Derivation(SpaceDerivationPayload),
        Link(SpaceLinkPayload),
        EntityVectors(SpaceEntityVectorsPayload),
        Usage(SpaceUsagePayload),
    }

    impl SpaceRecord {
        fn wal_record(&self) -> WalRecord {
            match self {
                Self::Encode(record) => record.wal_record(),
                Self::Transaction(record) => record.wal_record(),
                Self::Derivation(record) => record.wal_record(),
                Self::Link(record) => record.wal_record(),
                Self::EntityVectors(record) => record.wal_record(),
                Self::Usage(record) => record.wal_record(),
            }
        }

        /// Commits the record as the live owner did before the crash.
        fn commit(&self, recovery: &SpaceRecovery, stores: &NamespaceStores, lsn: Lsn) {
            match self {
                Self::Encode(record) => recovery.apply(stores, lsn, record),
                Self::Transaction(record) => recovery.apply_transaction(stores, lsn, record),
                Self::Derivation(record) => recovery.apply_derivation(stores, lsn, record),
                Self::Link(record) => recovery.apply_link(stores, lsn, record),
                Self::EntityVectors(record) => recovery.apply_entity_vectors(stores, lsn, record),
                Self::Usage(record) => recovery.apply_usage(stores, lsn, record),
            }
            .unwrap_or_else(|error| panic!("live commit at lsn {}: {error:?}", lsn.raw()));
        }
    }

    /// The extraction of `memory`, encoded at `source_revision`, settled as a
    /// failed composition: the terminal settlement the live lane records when
    /// its provider cannot answer. Built against the generation's active schema.
    fn failed_extraction(
        db: &MetadataDb,
        identity: SpaceIdentity,
        namespace: brain_core::NamespaceId,
        memory: MemoryId,
        subject: Option<brain_core::SubjectId>,
        source_revision: u64,
        derived_at: u64,
    ) -> SpaceDerivation {
        use brain_core::nodes::assertion_derivation::{
            ComposeFailure, DerivationAttemptContext, DerivationGeneration, DerivationKey,
            DerivationReceipt, StageState,
        };
        use brain_metadata::schema::declared::ActiveVocabulary;
        use brain_metadata::space_schema::SchemaSnapshotLimits;

        let txn = db.read_txn().unwrap();
        let vocabulary = ActiveVocabulary::read_exact(
            &txn,
            RowScope::new(namespace, identity.space()),
            identity,
            SchemaSnapshotLimits::EMBEDDED,
        )
        .unwrap();
        let attempt = DerivationAttemptContext::new(
            DerivationKey::new(memory, DerivationGeneration::new(1).unwrap()).unwrap(),
            source_revision,
            None,
            brain_core::nodes::IngestedAt::from_commit_clock(0),
            Arc::clone(vocabulary.schema()),
        )
        .unwrap();
        let receipt = DerivationReceipt::new(
            StageState::NotRun,
            StageState::Failed(ComposeFailure::ProviderRefused),
            StageState::NotRun,
        )
        .unwrap();
        {
            let settlement = brain_metadata::DerivationSettlement::Failed { attempt, receipt };
            SpaceDerivation::new(
                identity,
                namespace,
                DerivationOrigin::Extraction { memory_id: memory },
                subject,
                SessionId(2),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    derived_at,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap()
    }

    /// Publishes space `number` and builds its six records: an ENCODE, a
    /// transaction encoding a second memory, a derivation settling the first
    /// memory's extraction and creating an entity, a link batch, the entity's
    /// vector and a usage report. Every space uses the same memory, entity,
    /// batch and request ids; only its text differs.
    fn interleaved_records(fixture: &Fixture, number: u8) -> (SpaceIdentity, Vec<SpaceRecord>) {
        use brain_core::EntityId;
        use brain_metadata::{
            DerivationSettlement, DerivedEntity, DerivedGraph, EmbedRequest, LinkStageOutcome,
            QualifiedName, SimilarLink, SourceLinks, SpaceEntityVectors,
        };
        use brain_storage::wal::payload::SpaceDerivationEntry;

        let first_text = format!("space {number} keeps its first memory");
        let second_text = format!("space {number} keeps its second memory");
        let encode = fixture.payload(number, &first_text);
        let control = MetadataDb::open(fixture.paths.metadata_db()).unwrap();
        let generation = fixture
            .custody
            .open_generation_custody_existing(&fixture.paths)
            .unwrap();
        let (_, mut generation, ring) = generation.into_parts();
        let (keystore, ring) = (&mut generation, ring.as_ref());
        let selected = select_active_space(
            &control,
            &fixture.catalog,
            fixture.namespace,
            SpaceId::from([number; 16]),
            keystore,
            ring,
            LIMIT,
        )
        .unwrap();
        let placement = selected.placement();
        let PlacementState::Active(evidence) = placement.state() else {
            panic!("published fixture must have active placement");
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
        let identity = placement.intent().identity();
        let first = fixture.memory();
        let space = INTERLEAVED_SPACES
            .iter()
            .position(|&each| each == number)
            .unwrap();
        let extraction = {
            let (db, _pin) = selected.pin().unwrap().open_clean_pinned(CACHE).unwrap();
            let txn = db.write_txn().unwrap();
            brain_metadata::test_support::fixture_entity_types(&txn, fixture.namespace.raw());
            txn.commit().unwrap();
            failed_extraction(
                &db,
                identity,
                fixture.namespace,
                first,
                None,
                interleaved_lsn(0, space).raw(),
                40,
            )
        };
        let root = GenerationRootKeys::new(identity, keystore, ring).unwrap();
        let payload_key = root.replay_payload_key(binding, None).unwrap();
        let keys = root.entity_keys(binding).unwrap();
        let namespace = fixture.namespace;
        let second = interleaved_second_memory(fixture);

        let second_encode = fixture.encode_payload(
            identity,
            &payload_key,
            SpaceId::from([number; 16]),
            second,
            RequestId::from([5; 16]),
            &second_text,
            false,
            [0.5; brain_core::VECTOR_DIM],
        );
        let transaction = SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([number; 16])),
            25,
            vec![SpaceTransactionOperation::encode(second_encode).unwrap()],
        )
        .unwrap();

        let entity = DerivedEntity::new(
            EntityId::from_bytes(INTERLEAVED_ENTITY),
            QualifiedName::parse("fixture:Concept").unwrap(),
            INTERLEAVED_SPELLING.into(),
            Vec::new(),
            0.9,
        )
        .unwrap();
        let created = {
            let settlement = DerivationSettlement::Graph(
                DerivedGraph::new(vec![entity], Vec::new(), Vec::new()).unwrap(),
            );
            SpaceDerivation::new(
                identity,
                namespace,
                DerivationOrigin::Request {
                    request_id: INTERLEAVED_ENTITY_REQUEST,
                    request_digest: [0x44; 32],
                },
                None,
                SessionId(2),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    40,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap();
        let derivations = [
            (
                SpaceDerivationOrigin::Extraction { memory_id: first },
                extraction,
            ),
            (
                SpaceDerivationOrigin::Request {
                    request_id: INTERLEAVED_ENTITY_REQUEST,
                    request_hash: [0x44; 32],
                },
                created,
            ),
        ];
        let entries = derivations
            .into_iter()
            .map(|(wal_origin, derivation)| {
                SpaceDerivationEntry::new(
                    wal_origin,
                    derivation.stamp(),
                    None,
                    derivation.seal_wal_body(&keys).unwrap(),
                )
                .unwrap()
            })
            .collect();
        let derivation = SpaceDerivationPayload::new(identity, namespace, entries).unwrap();

        let linked = SourceLinks::new(
            first,
            LinkStageOutcome::Linked,
            vec![SimilarLink::new(second, 0.9).unwrap()],
            LinkStageOutcome::Empty,
        )
        .unwrap();
        let body = SpaceLinkBatch::new(
            identity,
            namespace,
            INTERLEAVED_LINK_BATCH,
            60,
            vec![linked, SourceLinks::empty(second).unwrap()],
        )
        .unwrap()
        .encode_body();
        let link =
            SpaceLinkPayload::new(identity, namespace, INTERLEAVED_LINK_BATCH, 60, body).unwrap();

        let entry = EmbedRequest::new(
            &keys,
            brain_metadata::TagGeneration::FIRST,
            EntityId::from_bytes(INTERLEAVED_ENTITY),
            INTERLEAVED_SPELLING.into(),
            None,
        )
        .unwrap()
        .into_entry([0x3C; 16], &[0.5; brain_core::VECTOR_DIM])
        .unwrap();
        let sealed = SpaceEntityVectors::new(
            identity,
            namespace,
            INTERLEAVED_VECTOR_BATCH,
            70,
            vec![entry],
        )
        .unwrap()
        .seal(&keys)
        .unwrap();
        let vectors = SpaceEntityVectorsPayload::new(
            identity,
            namespace,
            INTERLEAVED_VECTOR_BATCH,
            70,
            sealed.body().to_vec(),
        )
        .unwrap();

        let mut usage_body = vec![1];
        usage_body.extend_from_slice(&[0x72; 32]);
        usage_body.push(1);
        usage_body.extend_from_slice(&first.to_be_bytes());
        usage_body.push(0);
        let usage = SpaceUsagePayload::new(
            identity,
            namespace,
            INTERLEAVED_USAGE_REQUEST,
            50,
            usage_body,
        )
        .unwrap();

        let records = vec![
            SpaceRecord::Encode(Box::new(encode)),
            SpaceRecord::Transaction(transaction),
            SpaceRecord::Derivation(derivation),
            SpaceRecord::Link(link),
            SpaceRecord::EntityVectors(vectors),
            SpaceRecord::Usage(usage),
        ];
        assert_eq!(records.len(), INTERLEAVED_KINDS);
        (identity, records)
    }

    /// Startup sinks that note, after each exact-space record, the space whose
    /// generation took it and whether that generation was opened for it.
    struct ReplayProbe {
        sinks: ShardRecoverySinks,
        visits: RefCell<Vec<(u64, SpaceIdentity)>>,
        opens: std::cell::Cell<usize>,
        resident: NonZeroUsize,
    }

    impl ReplayProbe {
        fn recovery(&self) -> &SpaceRecovery {
            self.sinks
                .space
                .as_ref()
                .expect("replay holds generation custody")
        }

        /// A freshly opened generation carries the recovery's read-key bound;
        /// the probe marks the held one with another bound, so a generation
        /// still carrying the recovery's was opened for this record.
        fn observe(&self, lsn: Lsn, identity: SpaceIdentity) {
            let recovery = self.recovery();
            let fresh = recovery.read_keys;
            let mut generations = recovery.generations.borrow_mut();
            assert!(
                generations.len() <= self.resident.get(),
                "replay holds at most its resident bound of generations"
            );
            let held = generations
                .iter_mut()
                .find(|held| held.pin.identity() == identity)
                .unwrap_or_else(|| panic!("lsn {} replayed into no held generation", lsn.raw()));
            if held.read_keys == fresh {
                self.opens.set(self.opens.get() + 1);
                held.read_keys = NonZeroUsize::new(fresh.get() + 1).unwrap_or(NonZeroUsize::MIN);
            }
            self.visits.borrow_mut().push((lsn.raw(), identity));
        }

        fn observed<T>(
            &self,
            lsn: Lsn,
            identity: SpaceIdentity,
            applied: Result<T, MetadataSinkError>,
        ) -> Result<T, MetadataSinkError> {
            let applied = applied?;
            self.observe(lsn, identity);
            Ok(applied)
        }
    }

    impl RecoverySinks for ReplayProbe {
        fn durable_lsn(&self) -> u64 {
            self.sinks.durable_lsn()
        }

        fn apply_space_encode(
            &self,
            lsn: Lsn,
            record: &SpaceEncodePayload,
        ) -> Result<(), MetadataSinkError> {
            self.observed(
                lsn,
                record.identity(),
                self.sinks.apply_space_encode(lsn, record),
            )
        }

        fn apply_space_transaction(
            &self,
            lsn: Lsn,
            record: &SpaceTransactionPayload,
        ) -> Result<(), MetadataSinkError> {
            self.observed(
                lsn,
                record.identity(),
                self.sinks.apply_space_transaction(lsn, record),
            )
        }

        fn apply_space_derivation(
            &self,
            lsn: Lsn,
            record: &SpaceDerivationPayload,
        ) -> Result<(), MetadataSinkError> {
            self.observed(
                lsn,
                record.identity(),
                self.sinks.apply_space_derivation(lsn, record),
            )
        }

        fn apply_space_usage(
            &self,
            lsn: Lsn,
            record: &SpaceUsagePayload,
        ) -> Result<(), MetadataSinkError> {
            self.observed(
                lsn,
                record.identity(),
                self.sinks.apply_space_usage(lsn, record),
            )
        }

        fn apply_space_link(
            &self,
            lsn: Lsn,
            record: &SpaceLinkPayload,
        ) -> Result<(), MetadataSinkError> {
            self.observed(
                lsn,
                record.identity(),
                self.sinks.apply_space_link(lsn, record),
            )
        }

        fn apply_space_entity_vectors(
            &self,
            lsn: Lsn,
            record: &SpaceEntityVectorsPayload,
        ) -> Result<(), MetadataSinkError> {
            self.observed(
                lsn,
                record.identity(),
                self.sinks.apply_space_entity_vectors(lsn, record),
            )
        }

        fn namespace_sink(
            &self,
            namespace: NamespaceId,
        ) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
            self.sinks.namespace_sink(namespace)
        }

        fn shard_sink(&self) -> Arc<dyn MetadataSink> {
            self.sinks.shard_sink()
        }

        fn phase_body_namespace(
            &self,
            record: &brain_storage::wal::payload::PhaseBodyRecord,
        ) -> Result<NamespaceId, SinkRouteError> {
            self.sinks.phase_body_namespace(record)
        }
    }

    /// What one space's generation holds of the interleaved WAL.
    #[derive(Debug, PartialEq)]
    struct ReplayedSpace {
        rows: Vec<(u64, [u8; 16])>,
        encode_receipts: [Option<Lsn>; 2],
        derivation_receipts: [Option<Lsn>; 2],
        link_receipt: Option<Lsn>,
        vector_receipt: Option<(Lsn, u16)>,
        usage: Option<(u32, u32, u32, u64)>,
        usage_receipt: Option<Lsn>,
        watermark: Option<u64>,
    }

    impl ReplayedSpace {
        /// Space `space`'s records each applied exactly once, at its own LSN.
        fn expected(space: usize) -> Self {
            let lsn = |kind| interleaved_lsn(kind, space);
            let number = INTERLEAVED_SPACES[space];
            Self {
                rows: vec![(lsn(0).raw(), [number; 16]), (lsn(1).raw(), [number; 16])],
                encode_receipts: [Some(lsn(0)), Some(lsn(1))],
                derivation_receipts: [Some(lsn(2)), Some(lsn(2))],
                link_receipt: Some(lsn(3)),
                vector_receipt: Some((lsn(4), 1)),
                usage: Some((1, 0, 0, lsn(5).raw())),
                usage_receipt: Some(lsn(5)),
                watermark: Some(lsn(5).raw()),
            }
        }

        fn read(fixture: &Fixture, number: u8) -> Self {
            use brain_metadata::{read_space_entity_vectors_receipt, read_space_link_receipt};

            let (pin, _, _) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, number);
            let (db, pin) = pin.open_clean_pinned(CACHE).unwrap();
            let identity = pin.identity();
            let namespace = fixture.namespace;
            let txn = db.read_txn().unwrap();
            let mut rows = txn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .map(|row| {
                    let row = row.unwrap().1.value();
                    (row.encoded_at_lsn, row.space_id_bytes)
                })
                .collect::<Vec<_>>();
            rows.sort_unstable();
            let encode = |request: [u8; 16]| {
                read_space_encode_receipt(&txn, identity, namespace, RequestId::from(request))
                    .unwrap()
                    .map(|receipt| receipt.lsn())
            };
            let derivation = |origin| {
                read_space_derivation_receipt(&txn, identity, origin)
                    .unwrap()
                    .map(|receipt| receipt.lsn())
            };
            let scope = RowScope::from_bytes(namespace.raw(), <[u8; 16]>::from(identity.space()));
            Self {
                rows,
                encode_receipts: [encode([4; 16]), encode([5; 16])],
                derivation_receipts: [
                    derivation(DerivationOrigin::Extraction {
                        memory_id: fixture.memory(),
                    }),
                    derivation(DerivationOrigin::Request {
                        request_id: INTERLEAVED_ENTITY_REQUEST,
                        request_digest: [0x44; 32],
                    }),
                ],
                link_receipt: read_space_link_receipt(&txn, identity, INTERLEAVED_LINK_BATCH)
                    .unwrap()
                    .map(|receipt| receipt.lsn()),
                vector_receipt: read_space_entity_vectors_receipt(
                    &txn,
                    identity,
                    INTERLEAVED_VECTOR_BATCH,
                )
                .unwrap()
                .map(|receipt| (receipt.lsn(), receipt.stored())),
                usage: brain_metadata::space_usage::usage_of(&txn, scope, fixture.memory())
                    .unwrap()
                    .map(|row| (row.used, row.not_used, row.wrong, row.applied_lsn)),
                usage_receipt: read_space_usage_receipt(
                    &txn,
                    identity,
                    namespace,
                    INTERLEAVED_USAGE_REQUEST,
                )
                .unwrap()
                .map(|receipt| receipt.lsn()),
                watermark: txn
                    .open_table(brain_metadata::tables::next_lsn::NEXT_LSN_TABLE)
                    .ok()
                    .and_then(|table| table.get(()).unwrap().map(|next| next.value() - 1)),
            }
        }
    }

    /// Three spaces append ENCODE, transaction, derivation, link, entity
    /// vector and usage records in turn, so every record is a space switch.
    /// The first space's records were synced but never applied; the other two
    /// were applied and each holds a pending repair intent with its own
    /// bound. A restart holding at most `resident` generations applies the
    /// first space's records once and verifies the others', every record in
    /// its own space's generation, and a second restart through the startup
    /// reconciler changes nothing. Answers how many generations the restart
    /// opened.
    fn replay_interleaved(resident: NonZeroUsize) -> usize {
        let fixture = Fixture::new();
        let spaces = INTERLEAVED_SPACES
            .iter()
            .map(|&number| interleaved_records(&fixture, number))
            .collect::<Vec<_>>();
        let mut plan = Vec::new();
        for kind in 0..INTERLEAVED_KINDS {
            for (space, (identity, records)) in spaces.iter().enumerate() {
                plan.push((interleaved_lsn(kind, space), *identity, &records[kind]));
            }
        }
        fixture.write_wal(
            plan.iter()
                .map(|(_, _, record)| record.wal_record())
                .collect(),
        );

        let pending = spaces
            .iter()
            .zip(INTERLEAVED_SPACES)
            .filter(|(_, number)| INTERLEAVED_PENDING.contains(number))
            .map(|((identity, _), _)| *identity)
            .collect::<Vec<_>>();
        {
            let stores = stores_of(&fixture);
            let live =
                SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap();
            for (lsn, identity, record) in &plan {
                if pending.contains(identity) {
                    record.commit(&live, &stores, *lsn);
                }
            }
        }
        let bounds = INTERLEAVED_PENDING.map(|number| {
            let space = INTERLEAVED_SPACES
                .iter()
                .position(|&each| each == number)
                .unwrap();
            let through = interleaved_lsn(INTERLEAVED_KINDS - 1, space);
            (number, record_intent_for(&fixture, number, through))
        });
        assert_ne!(
            bounds[0].1.resolved_through(),
            bounds[1].1.resolved_through(),
            "each pending space keeps its own bound"
        );
        for (space, &number) in INTERLEAVED_SPACES.iter().enumerate() {
            let state = ReplayedSpace::read(&fixture, number);
            if INTERLEAVED_PENDING.contains(&number) {
                assert_eq!(
                    state,
                    ReplayedSpace::expected(space),
                    "space {number} before restart"
                );
            } else {
                assert_eq!(state.rows, Vec::new(), "space {number} was never applied");
                assert_eq!(state.watermark, None, "space {number} was never applied");
            }
        }

        let mut arena = ArenaFile::open(fixture.layout.arena(), SHARD, 16).unwrap();
        let opens = {
            let intents = pending_intents(&fixture);
            let stores = stores_of(&fixture);
            assert_eq!(intents.len(), INTERLEAVED_PENDING.len());
            let probe = ReplayProbe {
                sinks: ShardRecoverySinks::new(stores.clone())
                    .with_space_custody(Some(fixture.custody.clone()), intents, resident)
                    .unwrap(),
                visits: RefCell::new(Vec::new()),
                opens: std::cell::Cell::new(0),
                resident,
            };
            let (report, _) =
                recover(&mut arena, &fixture.layout.wal_dir(), SHARD, &probe).unwrap();
            assert_eq!(report.next_lsn - 1, plan.len() as u64);
            assert_eq!(
                *probe.visits.borrow(),
                plan.iter()
                    .map(|(lsn, identity, _)| (lsn.raw(), *identity))
                    .collect::<Vec<_>>(),
                "every record replays once, in WAL order, into its own space"
            );

            let ranges = std::mem::take(&mut *probe.recovery().repair_ranges.borrow_mut());
            assert_eq!(
                ranges
                    .values()
                    .map(|range| range.identity)
                    .collect::<Vec<_>>(),
                pending,
                "each pending space collects its own transaction range"
            );
            for range in ranges.into_values() {
                let last = range.transactions.last().unwrap().0;
                probe.recovery().verify_one_range(&stores, &range).unwrap();
                probe.observe(last, range.identity);
            }
            probe.opens.get()
        };

        let replayed = INTERLEAVED_SPACES
            .iter()
            .map(|&number| ReplayedSpace::read(&fixture, number))
            .collect::<Vec<_>>();
        for (space, state) in replayed.iter().enumerate() {
            assert_eq!(
                *state,
                ReplayedSpace::expected(space),
                "space {} after restart",
                INTERLEAVED_SPACES[space]
            );
        }

        let stores = stores_of(&fixture);
        let (report, _, proof) = ReconciledSpaceWal::reconcile(
            &mut arena,
            fixture.layout.clone(),
            SHARD,
            &stores,
            &fixture.receipt_store(stores.shared()),
            Some(fixture.custody.clone()),
            &Arc::new(crate::shard::quarantine::Quarantine::empty()),
            resident,
        )
        .unwrap();
        assert_eq!(report.unwrap().next_lsn - 1, plan.len() as u64);
        assert_eq!(proof.through(), Lsn(plan.len() as u64));
        drop((proof, stores));
        for (space, &number) in INTERLEAVED_SPACES.iter().enumerate() {
            assert_eq!(
                ReplayedSpace::read(&fixture, number),
                replayed[space],
                "a second restart applies nothing to space {number}"
            );
        }
        opens
    }

    /// Within the resident bound every generation opens once, however its
    /// space interleaves with the others, and verification reuses it.
    #[test]
    fn interleaved_spaces_replay_once_each() {
        assert!(REPAIR_CAPACITY.get() >= INTERLEAVED_SPACES.len());
        assert_eq!(
            replay_interleaved(REPAIR_CAPACITY),
            INTERLEAVED_SPACES.len(),
            "replay opens each generation once, one per space"
        );
    }

    /// With fewer resident generations than interleaved spaces, round robin
    /// closes the least recently used generation before its space's next
    /// record, so every record reopens its generation, and the two pending
    /// spaces, used last, are still held for verification. Each record still
    /// applies once.
    #[test]
    fn interleaved_spaces_past_the_resident_bound_reopen_and_apply_once() {
        let resident = NonZeroUsize::new(INTERLEAVED_SPACES.len() - 1).unwrap();
        assert_eq!(resident.get(), INTERLEAVED_PENDING.len());
        assert_eq!(
            replay_interleaved(resident),
            INTERLEAVED_KINDS * INTERLEAVED_SPACES.len(),
            "each record past the bound reopens its evicted generation"
        );
    }

    /// A failed extraction applied once replays as its own repeat even after
    /// its memory left the space: replay recognises the record it applied
    /// before judging the memory, so a restart never refuses it.
    #[test]
    fn a_failed_extraction_replays_as_its_own_repeat_after_its_memory_left() {
        let fixture = Fixture::new();
        let number = INTERLEAVED_SPACES[0];
        let (_, records) = interleaved_records(&fixture, number);
        {
            let stores = stores_of(&fixture);
            let live =
                SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap();
            for (kind, record) in records.iter().enumerate().take(3) {
                record.commit(&live, &stores, interleaved_lsn(kind, 0));
            }
            live.finish(&stores).unwrap();
        }
        {
            let (pin, _, _) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, number);
            let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
            let txn = db.write_txn().unwrap();
            {
                let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
                let key = fixture.memory().to_be_bytes();
                let mut row = memories.get(key).unwrap().unwrap().value();
                row.set_flag(brain_metadata::tables::memory::flags::ACTIVE, false);
                memories.insert(key, row).unwrap();
            }
            txn.commit().unwrap();
        }

        let replay =
            SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap();
        {
            let stores = stores_of(&fixture);
            records[0].commit(&replay, &stores, interleaved_lsn(0, 0));
            records[2].commit(&replay, &stores, interleaved_lsn(2, 0));
            replay.finish(&stores).unwrap();
        }
    }

    /// Replaying an ENCODE whose memory is embedded after its ack marks the
    /// space durably as holding embedding work, so the embedder finds the
    /// queued memory without waiting for another write.
    #[test]
    fn replaying_an_encode_without_its_vector_marks_the_space_for_embedding() {
        let fixture = Fixture::new();
        let embedded = fixture.payload(31, "replay embeds this memory after its ack");
        let identity = embedded.identity();
        let namespace = embedded.local_namespace();
        let mut body = embedded.body_for(identity, namespace).unwrap().clone();
        body.sealed_vector = Vec::new();
        body.vector_dims = 0;
        let later = SpaceEncodePayload::new(identity, embedded.native_request_id(), body).unwrap();
        assert!(later.effects().embeds_later());

        let replay =
            SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap();
        {
            let stores = stores_of(&fixture);
            replay.apply(&stores, Lsn(1), &later).unwrap();
            replay.finish(&stores).unwrap();
        }
        let key = SlotKey::new(namespace, identity.space()).unwrap();
        assert_eq!(
            replay.take_marked_work().into_iter().collect::<Vec<_>>(),
            [(key, SpaceWork::MemoryVectors)]
        );
        let control = MetadataDb::open(fixture.paths.metadata_db()).unwrap();
        let hint = brain_metadata::work_pending_get(&control.read_txn().unwrap(), identity.space())
            .unwrap()
            .expect("the replayed ENCODE leaves a durable hint");
        assert!(hint.is_pending(SpaceWork::MemoryVectors));
    }

    pub use retire::with_retired_replay_proof;

    mod retire {
        use brain_metadata::{begin_space_retirement, finish_space_retirement, GenerationKeyError};

        use super::*;

        const DELETE: [u8; 16] = [0xD1; 16];

        fn retire_record(fixture: &Fixture, identity: SpaceIdentity) -> SpaceRetirePayload {
            SpaceRetirePayload::new(
                identity,
                fixture.namespace,
                RequestId::from(DELETE),
                [7; 32],
                1_700_000_000_000_000_000,
            )
            .unwrap()
        }

        fn recovery(fixture: &Fixture) -> SpaceRecovery {
            SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap()
        }

        fn placement(
            stores: &NamespaceStores,
            fixture: &Fixture,
            identity: SpaceIdentity,
        ) -> Option<SpacePlacement> {
            let control = stores.get(fixture.namespace).unwrap();
            SpacePlacements::new(control.db(), fixture.paths.uuid(), LIMIT)
                .unwrap()
                .lookup(identity.space())
                .unwrap()
        }

        fn root_state(fixture: &Fixture, identity: SpaceIdentity) -> &'static str {
            let custody = CustodyCache::new(Some(fixture.custody.clone()))
                .existing(fixture.namespace, &fixture.paths)
                .unwrap();
            let state = custody
                .write(|keystore, ring| {
                    GenerationRootKeys::new(identity, keystore, ring)?.lookup_existing()
                })
                .unwrap();
            match state {
                GenerationKeyState::Live(_) => "live",
                GenerationKeyState::Absent => "absent",
                GenerationKeyState::Destroyed(_) => "destroyed",
            }
        }

        fn generation_root(fixture: &Fixture, identity: SpaceIdentity) -> PathBuf {
            brain_storage::SpaceGenerationPaths::new(
                fixture.catalog.shard_root(),
                &fixture.paths,
                identity,
            )
            .unwrap()
            .root()
            .to_path_buf()
        }

        fn mark_retiring(fixture: &Fixture, identity: SpaceIdentity) {
            let control = MetadataDb::open(fixture.paths.metadata_db()).unwrap();
            begin_space_retirement(control.db(), identity, fixture.namespace, DELETE).unwrap();
        }

        fn destroy_root(fixture: &Fixture, identity: SpaceIdentity) {
            let cache = CustodyCache::new(Some(fixture.custody.clone()));
            let signer = cache.sources().unwrap().signer().unwrap();
            let names = GenerationKeyScope::new(identity).unwrap();
            cache
                .existing(fixture.namespace, &fixture.paths)
                .unwrap()
                .write(|keystore, _ring| {
                    keystore
                        .destroy_root(&signer, names.names(), 1)
                        .map_err(GenerationKeyError::Custody)
                })
                .unwrap();
        }

        /// A retire record closes the generation replay holds for its slot
        /// before erasing it, so a later record of the generation finds its
        /// root destroyed and is skipped rather than applied to the erased
        /// generation. A rerun of the record changes nothing.
        #[test]
        fn retire_replay_erases_the_held_generation_and_skips_its_later_records() {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let identity = encode.identity();
            let record = retire_record(&fixture, identity);
            let stores = stores_of(&fixture);
            let recovery = recovery(&fixture);

            recovery.apply(&stores, Lsn(1), &encode).unwrap();
            assert_eq!(recovery.generations.borrow().len(), 1);
            recovery.apply_retire(&stores, Lsn(2), &record).unwrap();
            assert_eq!(
                recovery.generations.borrow().len(),
                0,
                "the retired generation is not held"
            );
            recovery.apply(&stores, Lsn(3), &encode).unwrap();
            assert_eq!(recovery.retired_skipped.get(), 1);
            assert_eq!(recovery.generations.borrow().len(), 0);
            recovery.apply_retire(&stores, Lsn(2), &record).unwrap();
            assert_eq!(recovery.finish(&stores).unwrap(), 1);

            assert_eq!(placement(&stores, &fixture, identity), None);
            assert!(!generation_root(&fixture, identity).exists());
            assert_eq!(root_state(&fixture, identity), "destroyed");
        }

        /// A delete's claim owns its generation for replay: the records
        /// before the retire record apply, and the record then erases it.
        #[test]
        fn retire_replay_applies_earlier_records_of_a_retiring_generation() {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let identity = encode.identity();
            mark_retiring(&fixture, identity);
            let record = retire_record(&fixture, identity);
            let stores = stores_of(&fixture);
            let recovery = recovery(&fixture);

            recovery.apply(&stores, Lsn(1), &encode).unwrap();
            assert_eq!(recovery.retired_skipped.get(), 0);
            assert!(matches!(
                placement(&stores, &fixture, identity).map(SpacePlacement::state),
                Some(PlacementState::Active(_))
            ));
            recovery.apply_retire(&stores, Lsn(2), &record).unwrap();
            assert_eq!(recovery.finish(&stores).unwrap(), 0);

            assert_eq!(placement(&stores, &fixture, identity), None);
            assert!(!generation_root(&fixture, identity).exists());
        }

        /// After a crash past the root's destruction, every record of the
        /// generation is skipped though its placement still claims it, and
        /// the retire record's rerun completes the erase.
        #[test]
        fn retire_replay_skips_records_once_the_root_is_destroyed() {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let identity = encode.identity();
            mark_retiring(&fixture, identity);
            destroy_root(&fixture, identity);
            let record = retire_record(&fixture, identity);
            let stores = stores_of(&fixture);
            let recovery = recovery(&fixture);

            recovery.apply(&stores, Lsn(1), &encode).unwrap();
            assert_eq!(recovery.retired_skipped.get(), 1);
            assert!(matches!(
                placement(&stores, &fixture, identity).map(SpacePlacement::state),
                Some(PlacementState::Retiring { .. })
            ));
            recovery.apply_retire(&stores, Lsn(2), &record).unwrap();
            recovery.finish(&stores).unwrap();

            assert_eq!(placement(&stores, &fixture, identity), None);
            assert!(!generation_root(&fixture, identity).exists());
        }

        /// A record whose generation has no placement while its root is live
        /// is still refused.
        #[test]
        fn retire_rule_keeps_refusing_a_missing_placement_with_a_live_root() {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let identity = encode.identity();
            let control = MetadataDb::open(fixture.paths.metadata_db()).unwrap();
            finish_space_retirement(control.db(), identity).unwrap();
            drop(control);
            let stores = stores_of(&fixture);
            let recovery = recovery(&fixture);

            assert!(recovery.apply(&stores, Lsn(1), &encode).is_err());
            assert_eq!(recovery.retired_skipped.get(), 0);
            assert_eq!(root_state(&fixture, identity), "live");
        }

        pub fn with_retired_replay_proof(
            assert: impl FnOnce(NamespaceStores, Arc<KeystoreKeySources>, ReconciledSpaceWal),
        ) {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let identity = encode.identity();
            mark_retiring(&fixture, identity);
            let record = retire_record(&fixture, identity);
            fixture.write_wal(vec![
                encode.wal_record(),
                record.wal_record(),
                encode.wal_record(),
            ]);

            let mut arena = ArenaFile::open(fixture.layout.arena(), SHARD, 16).unwrap();
            let stores = stores_of(&fixture);
            let (_, _, proof) = ReconciledSpaceWal::reconcile(
                &mut arena,
                fixture.layout.clone(),
                SHARD,
                &stores,
                &fixture.receipt_store(stores.shared()),
                Some(fixture.custody.clone()),
                &Arc::new(crate::shard::quarantine::Quarantine::empty()),
                REPAIR_CAPACITY,
            )
            .unwrap();
            assert_eq!(proof.replay_retired_skipped(), 1);
            assert(stores, fixture.custody.clone(), proof);
        }

        /// A synced retire record whose range the watermark never committed
        /// replays at boot: the boot completes the delete.
        #[test]
        fn retire_record_synced_before_a_crash_completes_at_boot() {
            let fixture = Fixture::new();
            let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
            let identity = encode.identity();
            mark_retiring(&fixture, identity);
            let record = retire_record(&fixture, identity);
            fixture.write_wal(vec![encode.wal_record(), record.wal_record()]);

            let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder)))
                .unwrap_or_else(|error| panic!("retire replay refused the boot: {error}"));
            drop(handle);
            joiner.join().unwrap();

            let stores = stores_of(&fixture);
            assert_eq!(placement(&stores, &fixture, identity), None);
            assert!(!generation_root(&fixture, identity).exists());
            assert_eq!(root_state(&fixture, identity), "destroyed");
        }
    }

    mod key_rotation {
        use brain_crypto::StagedRotation;
        use brain_metadata::GenerationKeyError;

        use super::*;

        const TARGET: u8 = 3;
        const TEXT: &str = "alpha beta gamma";
        const ROTATED_AT: u64 = 1_700_000_000_000_000_000;

        fn custody(fixture: &Fixture) -> NamespaceCustody {
            CustodyCache::new(Some(fixture.custody.clone()))
                .existing(fixture.namespace, &fixture.paths)
                .unwrap()
        }

        /// Stage the next root generation of `identity` and answer the
        /// record that logs it.
        fn staged_record(fixture: &Fixture, identity: SpaceIdentity) -> SpaceKeyRotationPayload {
            let staged = custody(fixture)
                .write(|keystore, ring| {
                    GenerationRootKeys::new(identity, keystore, ring)?.stage_rotation()
                })
                .unwrap();
            SpaceKeyRotationPayload::new(
                identity,
                fixture.namespace,
                *staged.rotation.as_bytes(),
                staged.to_generation,
                ROTATED_AT,
            )
            .unwrap()
        }

        /// The root generation of `identity` and its staged rotation.
        fn root_of(
            fixture: &Fixture,
            identity: SpaceIdentity,
            binding: GenerationBindingId,
        ) -> (u32, Option<StagedRotation>) {
            custody(fixture)
                .write(|keystore, ring| {
                    let root = GenerationRootKeys::new(identity, keystore, ring)?;
                    Ok((root.root_generation(binding)?, root.staged_rotation()))
                })
                .unwrap()
        }

        fn recovery(fixture: &Fixture) -> SpaceRecovery {
            SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap()
        }

        /// A rotation whose record synced before a crash, and whose apply
        /// never ran, applies and activates at boot; the subject's sealed
        /// memory still opens.
        #[test]
        fn a_rotation_logged_before_a_crash_applies_and_activates_at_boot() {
            let fixture = Fixture::new();
            let (encode, binding, identity) = fixture.subject_payload(TARGET, TEXT, true);
            let (_, sibling_binding, sibling) = fixture.subject_payload(TARGET + 1, TEXT, true);
            let record = staged_record(&fixture, identity);
            fixture.write_wal(vec![encode.wal_record(), record.wal_record()]);

            let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder)))
                .unwrap_or_else(|error| panic!("rotation replay refused the boot: {error}"));
            drop(handle);
            joiner.join().unwrap();

            assert_eq!(root_of(&fixture, identity, binding), (2, None));
            assert_eq!(
                root_of(&fixture, sibling, sibling_binding),
                (1, None),
                "the sibling space keeps its key"
            );
            assert!(fixture.space_ring_present(identity, binding));
            let (pin, _, _) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, TARGET);
            let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
            let txn = db.read_txn().unwrap();
            let watermark = txn
                .open_table(brain_metadata::tables::next_lsn::NEXT_LSN_TABLE)
                .unwrap()
                .get(())
                .unwrap()
                .map(|next| next.value() - 1);
            assert_eq!(watermark, Some(2), "the rotation published at its position");
        }

        /// Replaying a rotation record a second time changes nothing.
        #[test]
        fn a_replayed_rotation_record_applies_once() {
            let fixture = Fixture::new();
            let (encode, binding, identity) = fixture.subject_payload(TARGET, TEXT, true);
            let record = staged_record(&fixture, identity);
            let stores = stores_of(&fixture);
            let recovery = recovery(&fixture);
            recovery.apply(&stores, Lsn(1), &encode).unwrap();
            recovery
                .apply_key_rotation(&stores, DurableLsn::fixture(Lsn(2)), &record)
                .unwrap();
            recovery
                .apply_key_rotation(&stores, DurableLsn::fixture(Lsn(2)), &record)
                .unwrap();
            recovery.finish(&stores).unwrap();
            assert_eq!(root_of(&fixture, identity, binding), (2, None));
        }

        /// A rotation record of a space whose root a purge destroyed is void:
        /// replay skips it and boot goes on.
        #[test]
        fn a_rotation_record_of_a_purged_space_is_void_at_replay() {
            let fixture = Fixture::new();
            let (_, _, identity) = fixture.subject_payload(TARGET, TEXT, true);
            let record = staged_record(&fixture, identity);
            let cache = CustodyCache::new(Some(fixture.custody.clone()));
            let signer = cache.sources().unwrap().signer().unwrap();
            let names = GenerationKeyScope::new(identity).unwrap();
            custody(&fixture)
                .write(|keystore, _ring| {
                    keystore
                        .destroy_root(&signer, names.names(), 1)
                        .map_err(GenerationKeyError::Custody)
                })
                .unwrap();
            let stores = stores_of(&fixture);
            let recovery = recovery(&fixture);

            recovery
                .apply_key_rotation(&stores, DurableLsn::fixture(Lsn(1)), &record)
                .unwrap();
            assert_eq!(recovery.retired_skipped.get(), 1);
        }

        /// A rotation record whose namespace custody does not open stops
        /// replay: the shard does not serve over keys it cannot settle.
        #[test]
        fn a_rotation_record_without_its_custody_stops_replay() {
            let fixture = Fixture::new();
            let (_, _, identity) = fixture.subject_payload(TARGET, TEXT, true);
            let record = staged_record(&fixture, identity);
            std::fs::remove_file(fixture.paths.spaces_keystore()).unwrap();
            let stores = stores_of(&fixture);
            let recovery = recovery(&fixture);

            let refused =
                recovery.apply_key_rotation(&stores, DurableLsn::fixture(Lsn(1)), &record);
            assert!(refused.is_err(), "{refused:?}");
        }
    }

    mod subject_erase {
        use brain_core::{EntityId, ExtractorId, Relation, RelationId, RelationTypeId};
        use brain_metadata::space_stats::GraphRowTable;
        use brain_metadata::tables::entity_mention::{
            RELATIONS_BY_SUBJECT_TABLE, SUBJECTS_BY_RELATION_TABLE,
        };
        use brain_metadata::tables::relation::{
            metadata_from_relation, RelationAttribution, RELATION_METADATA_TABLE,
        };
        use brain_metadata::GenerationKeyError;
        use brain_storage::wal::payload::MAX_SPACE_SUBJECT_ERASE_LIMIT;
        use redb::TableHandle;

        use super::*;

        const ERASE: [u8; 16] = [0xE5; 16];
        const TARGET: u8 = 3;
        const TEXT: &str = "alpha beta gamma";
        const ERASED_AT_UNIX_NANOS: u64 = 1_700_000_000_000_000_000;

        fn subject() -> SubjectId {
            SubjectId::from_bytes(POSTINGS_SUBJECT)
        }

        fn erase_record(fixture: &Fixture, identity: SpaceIdentity) -> SpaceSubjectErasePayload {
            SpaceSubjectErasePayload::new(
                identity,
                fixture.namespace,
                subject(),
                RequestId::from(ERASE),
                ERASED_AT_UNIX_NANOS,
                MAX_SPACE_SUBJECT_ERASE_LIMIT,
            )
            .unwrap()
        }

        fn recovery(fixture: &Fixture) -> SpaceRecovery {
            SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap()
        }

        /// What the erasure leaves of the subject in the generation.
        #[derive(Debug, PartialEq, Eq)]
        struct Erased {
            key: SubjectKeyState,
            active: bool,
            hard_forgotten: bool,
            subject: Option<SubjectId>,
            watermark: Option<u64>,
        }

        impl Erased {
            fn read(
                fixture: &Fixture,
                identity: SpaceIdentity,
                binding: GenerationBindingId,
            ) -> Self {
                let generation = fixture
                    .custody
                    .open_generation_custody_existing(&fixture.paths)
                    .unwrap();
                let (_, mut generation, ring) = generation.into_parts();
                let (keystore, ring) = (&mut generation, ring.as_ref());
                let key = GenerationRootKeys::new(identity, keystore, ring)
                    .unwrap()
                    .entity_keys(binding)
                    .unwrap()
                    .subject_key_state(subject());
                drop(generation);
                let (pin, _, _) =
                    select_fixture_generation(fixture.root.path(), fixture.namespace, TARGET);
                let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
                let txn = db.read_txn().unwrap();
                let row = txn
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .get(fixture.memory().to_be_bytes())
                    .unwrap()
                    .unwrap()
                    .value();
                let watermark = txn
                    .open_table(brain_metadata::tables::next_lsn::NEXT_LSN_TABLE)
                    .ok()
                    .and_then(|table| table.get(()).unwrap().map(|next| next.value() - 1));
                Self {
                    key,
                    active: row.is_active(),
                    hard_forgotten: row.is_hard_forgotten(),
                    subject: row.subject(),
                    watermark,
                }
            }

            /// The subject erased by the record at `lsn`.
            fn complete(lsn: u64) -> Self {
                Self {
                    key: SubjectKeyState::Erased,
                    active: false,
                    hard_forgotten: true,
                    subject: None,
                    watermark: Some(lsn),
                }
            }
        }

        /// The live lane's first part, done before a crash: the subject's
        /// keys in the generation destroyed, no row swept.
        fn destroy_subject_keys(
            fixture: &Fixture,
            identity: SpaceIdentity,
            binding: GenerationBindingId,
        ) {
            let cache = CustodyCache::new(Some(fixture.custody.clone()));
            let signer = cache.sources().unwrap().signer().unwrap();
            cache
                .existing(fixture.namespace, &fixture.paths)
                .unwrap()
                .write(|keystore, ring| {
                    GenerationRootKeys::new(identity, keystore, ring)?
                        .destroy_subject_payload(
                            &signer,
                            binding,
                            subject(),
                            ERASED_AT_UNIX_NANOS / 1_000_000,
                        )
                        .map(|_| ())
                })
                .unwrap();
        }

        fn boot(fixture: &Fixture) {
            let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder)))
                .unwrap_or_else(|error| panic!("subject erase replay refused the boot: {error}"));
            drop(handle);
            joiner.join().unwrap();
        }

        /// A synced erase record whose erasure never ran before a crash
        /// completes at boot: the subject's key is destroyed, its memory
        /// hard-forgotten and unnamed, and the generation advanced past the
        /// record.
        #[test]
        fn subject_erase_synced_before_a_crash_completes_at_boot() {
            let fixture = Fixture::new();
            let (encode, binding, identity) = fixture.subject_payload(TARGET, TEXT, true);
            let record = erase_record(&fixture, identity);
            fixture.write_wal(vec![encode.wal_record(), record.wal_record()]);

            boot(&fixture);

            assert_eq!(
                Erased::read(&fixture, identity, binding),
                Erased::complete(2)
            );
        }

        #[test]
        fn subject_erase_replay_refuses_forward_only_attribution_before_destroying_key() {
            let fixture = Fixture::new();
            let (encode, binding, identity) = fixture.subject_payload(TARGET, TEXT, true);
            {
                let stores = stores_of(&fixture);
                let recovery = recovery(&fixture);
                recovery.apply(&stores, Lsn(1), &encode).unwrap();
                recovery.finish(&stores).unwrap();
            }
            let scope = RowScope::new(fixture.namespace, identity.space());
            let id = RelationId::from([9; 16]);
            let attribution = (
                scope.namespace_id,
                scope.space_id_bytes,
                subject().to_bytes(),
                id.to_bytes(),
            );
            let relation = Relation::new_root(
                id,
                RelationTypeId::from(1),
                EntityId::from_bytes([5; 16]),
                EntityId::from_bytes([6; 16]),
                1.0,
                vec![fixture.memory()],
                ExtractorId::from(0),
                1,
                true,
            );
            let row = metadata_from_relation(&relation, scope, &RelationAttribution::Unattributed)
                .unwrap();

            {
                let (pin, _, _) =
                    select_fixture_generation(fixture.root.path(), fixture.namespace, TARGET);
                let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
                let txn = db.write_txn().unwrap();
                txn.open_table(RELATION_METADATA_TABLE)
                    .unwrap()
                    .put_graph_row(&txn, &id.to_bytes(), &row)
                    .unwrap();
                txn.open_table(RELATIONS_BY_SUBJECT_TABLE)
                    .unwrap()
                    .insert(attribution, ())
                    .unwrap();
                txn.open_table(SUBJECTS_BY_RELATION_TABLE).unwrap();
                assert!(txn.delete_table(SUBJECTS_BY_RELATION_TABLE).unwrap());

                txn.commit().unwrap();
            }
            let before = Erased::read(&fixture, identity, binding);
            assert_eq!(before.key, SubjectKeyState::Live);
            assert!(before.active);
            assert_eq!(before.subject, Some(subject()));
            fixture.write_wal(vec![
                encode.wal_record(),
                erase_record(&fixture, identity).wal_record(),
            ]);

            match spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))) {
                Err(ShardError::Recovery(RecoveryError::SinkError {
                    lsn: 2,
                    source: MetadataSinkError::Transient(detail),
                })) => assert!(
                    detail.contains(SUBJECTS_BY_RELATION_TABLE.name()),
                    "{detail}"
                ),
                Err(error) => panic!("unexpected startup refusal: {error}"),
                Ok((handle, joiner)) => {
                    drop(handle);
                    joiner.join().unwrap();
                    panic!("replay accepted incompatible relation attribution");
                }
            }

            assert_eq!(Erased::read(&fixture, identity, binding), before);
            let (pin, _, _) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, TARGET);
            let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
            let txn = db.read_txn().unwrap();
            assert!(txn
                .open_table(RELATION_METADATA_TABLE)
                .unwrap()
                .get(id.to_bytes())
                .unwrap()
                .is_some());
            assert!(txn
                .open_table(RELATIONS_BY_SUBJECT_TABLE)
                .unwrap()
                .get(attribution)
                .unwrap()
                .is_some());

            assert!(matches!(
                txn.open_table(SUBJECTS_BY_RELATION_TABLE),
                Err(redb::TableError::TableDoesNotExist(name))
                    if name == SUBJECTS_BY_RELATION_TABLE.name()
            ));
        }

        /// A crash after the subject's keys were destroyed and before the
        /// sweep's last step: the subject's earlier ENCODE no longer opens
        /// and is skipped, and the erase record completes the sweep.
        #[test]
        fn subject_erase_after_key_destruction_completes_at_boot() {
            let fixture = Fixture::new();
            let (encode, binding, identity) = fixture.subject_payload(TARGET, TEXT, true);
            let record = erase_record(&fixture, identity);
            {
                let stores = stores_of(&fixture);
                let recovery = recovery(&fixture);
                recovery.apply(&stores, Lsn(1), &encode).unwrap();
                recovery.finish(&stores).unwrap();
            }
            destroy_subject_keys(&fixture, identity, binding);
            fixture.write_wal(vec![encode.wal_record(), record.wal_record()]);

            boot(&fixture);

            assert_eq!(
                Erased::read(&fixture, identity, binding),
                Erased::complete(2)
            );
        }

        /// Replaying the erase record again, and booting again over the same
        /// WAL, changes nothing.
        #[test]
        fn subject_erase_replayed_twice_changes_nothing() {
            let fixture = Fixture::new();
            let (encode, binding, identity) = fixture.subject_payload(TARGET, TEXT, true);
            let record = erase_record(&fixture, identity);
            {
                let stores = stores_of(&fixture);
                let recovery = recovery(&fixture);
                recovery.apply(&stores, Lsn(1), &encode).unwrap();
                recovery
                    .apply_subject_erase(&stores, Lsn(2), &record)
                    .unwrap();
                recovery
                    .apply_subject_erase(&stores, Lsn(2), &record)
                    .unwrap();
                recovery.finish(&stores).unwrap();
            }
            let once = Erased::read(&fixture, identity, binding);
            assert_eq!(once, Erased::complete(2));
            fixture.write_wal(vec![encode.wal_record(), record.wal_record()]);

            boot(&fixture);
            boot(&fixture);

            assert_eq!(Erased::read(&fixture, identity, binding), once);
        }

        /// The erasure drops the subject's ring from the entity keys replay
        /// holds for the generation, so no later record opens it.
        #[test]
        fn subject_erase_replay_drops_the_held_generation_ring() {
            let fixture = Fixture::new();
            let (encode, binding, identity) = fixture.subject_payload(TARGET, TEXT, true);
            let record = erase_record(&fixture, identity);
            let stores = stores_of(&fixture);
            let recovery = recovery(&fixture);
            recovery.apply(&stores, Lsn(1), &encode).unwrap();
            {
                let mut generations = recovery.generations.borrow_mut();
                let held = generations.iter_mut().next().unwrap();
                let keys = held
                    .custody
                    .read_keys(identity, binding, held.read_keys)
                    .unwrap();
                assert!(keys.holds_subject(subject()));
                held.entity_keys = Some(keys);
            }

            recovery
                .apply_subject_erase(&stores, Lsn(2), &record)
                .unwrap();

            let mut generations = recovery.generations.borrow_mut();
            let held = generations.iter_mut().next().unwrap();
            let keys = held.entity_keys.as_ref().unwrap();
            assert!(!keys.holds_subject(subject()));
            assert_eq!(keys.subject_key_state(subject()), SubjectKeyState::Erased);
        }

        /// An erase record of a retired generation is skipped, as every other
        /// record of it is.
        #[test]
        fn subject_erase_of_a_retired_generation_is_skipped() {
            let fixture = Fixture::new();
            let (encode, _, identity) = fixture.subject_payload(TARGET, TEXT, true);
            let record = erase_record(&fixture, identity);
            let cache = CustodyCache::new(Some(fixture.custody.clone()));
            let signer = cache.sources().unwrap().signer().unwrap();
            let names = GenerationKeyScope::new(identity).unwrap();
            cache
                .existing(fixture.namespace, &fixture.paths)
                .unwrap()
                .write(|keystore, _ring| {
                    keystore
                        .destroy_root(&signer, names.names(), 1)
                        .map_err(GenerationKeyError::Custody)
                })
                .unwrap();
            let stores = stores_of(&fixture);
            let recovery = recovery(&fixture);

            recovery.apply(&stores, Lsn(1), &encode).unwrap();
            recovery
                .apply_subject_erase(&stores, Lsn(2), &record)
                .unwrap();

            assert_eq!(recovery.retired_skipped.get(), 2);
            assert_eq!(recovery.generations.borrow().len(), 0);
            recovery.finish(&stores).unwrap();
        }
    }

    mod checkpoint_durability;
    mod consolidation;
    mod erased_subject;
}
