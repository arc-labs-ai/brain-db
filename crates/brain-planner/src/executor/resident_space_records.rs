//! Blocking-only physical record ownership. Caller authentication, placement
//! and crypto leases remain external prerequisites; these handles confer none.

#[path = "resident_exact_recall.rs"]
mod exact_recall;
#[cfg(feature = "proof-test-observer")]
pub use exact_recall::install_required_cue_proof_observer;
pub use exact_recall::membership::{MembershipAccount, MembershipAdmission, MembershipExclusion};
pub use exact_recall::shape::{LaneFloor, RecallShape, ShapeAccount, ShapeBasis};
pub use exact_recall::statements as statement_lanes;
pub use exact_recall::{
    CheckedAnswer, CheckedAnswerCount, CheckedAnswerIncomplete, CheckedAnswerValue, ClaimOutcome,
    CoveredLexicalRead, EvidenceOmissions, ExactRecallInputs, ExactRecallMetrics,
    ExactRecallOutput, HitRowSource, PathEdge, PathEvidence, PlannedSpaceRecall,
    PremiseUncertainty, PremiseWitness, PreparedVectorLane, RecallEvidence, RecallLaneMetrics,
    RecallPlanning, RecalledWalk, RequiredCoverage, RequiredPremiseVerdict, RequiredPremises,
    ResidentProofDisposition, ResidentProofPage, ResidentProofPremise, ResidentProofRead,
    ResidentProofRequest, ResidentProofResult, ResidentRankedContext, VectorLaneOutcome,
    WalkCompletion, WalkDepth, WalkPath, WalkReport, WalkStop, WeighingAccount,
};

#[path = "resident_space_postings.rs"]
mod postings;
pub use postings::ProcessLexicalAnalyzer;

mod facet_snapshot;
pub use facet_snapshot::FacetBuildJob;

mod planning;
pub use self::planning::{
    BuildTicket, FacetBuildTicket, FacetPredicate, KindSet, MatchFacet, PlanningCounts,
    SpacePlanning, TermSummaryInstall, TermSummaryState,
};

#[cfg(test)]
#[path = "resident_space_records_planning_tests.rs"]
mod planning_tests;

#[cfg(test)]
#[path = "resident_space_records_tests.rs"]
mod tests;

use brain_index::tantivy_shard::LexicalFrontier;
use brain_index::LexicalGenerationIdentity;
use brain_metadata::db::StoreRead;
use brain_metadata::query_access::{
    CandidateRefusal, CursorBudget, CursorItem, IndexKey, ReadAdmission, ReadBudget, ScopedRead,
    ScopedReadError, VisibleClaim,
};
use brain_metadata::tables::lexical_postings::{GenerationTermError, GenerationTermReader};
use brain_metadata::StatementWriteTransaction;
use brain_metadata::{
    OverlayVisibility, ReadCoordinates, RecordedSelection, VersionId, VersionRow,
};
use std::fs::File;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use brain_core::bounds::SlotStoreBounds;
use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::nodes::SourceContext;
use brain_core::{
    CacheGrant, EdgeKind, EdgeKindRef, EntityId, MemoryId, NamespaceId, NodeRef, RelationId,
    RequestId, SessionId, SlotIndex, SpaceId, StatementId, TxnId, MAX_SLOT_INDEX, VECTOR_DIM,
};
use brain_metadata::space_edit::{
    check_space_edit, commit_space_edit, SpaceEdit, SpaceEditAnswer, SpaceEditCommit,
    SpaceEditCorruption, SpaceEditError,
};
use brain_metadata::space_schema::{
    apply_schema_activation, prepare_schema_activation, SchemaSnapshotLimits,
    SpaceSchemaCorruption, SpaceSchemaError, SpaceSchemaOutcome, SpaceSchemaPreparation,
    SpaceSchemaRequest,
};
#[cfg(test)]
use brain_metadata::space_schema::{check_space_schema, commit_space_schema};
use brain_metadata::space_stats::{
    MemoryLifecycleState, RedbSpaceStats, SpaceStatsError as FacetStatsError, StatsAnswer,
    StatsDimension, StatsProvider, StatsRebuildError, StatsRebuildProgress, StatsRebuildScan,
    StatsRebuildWriter, StatsReconcile,
};
use brain_metadata::space_usage::{SpaceMemoryUsage, SpaceUsageError};
use brain_metadata::{
    commit_space_claim, indexed_documents, lexical_key,
    memory_frames::{GenerationFrameReader, MemoryFrameSink},
    postings_totals, read_space_claim_receipt, read_space_encode_receipt, read_space_txn_receipt,
    registry::{self, RegistryError},
    require_lexical_key,
    tables::edge::{
        list_memory_edges_from, list_memory_edges_to, visit_memory_incident_edges, EdgeKey,
        EdgeOpError, MemoryEdgePage, EDGES_TABLE,
    },
    tables::entity_mention::{
        citation_key_of_by_memory, mention_key_of_by_memory, mentions_of_memory_bounds,
        EntityFacetReader, ScopedRecallInventory, ENTITY_MENTIONS_BY_MEMORY_TABLE,
        ENTITY_MENTIONS_BY_SUBJECT_TABLE, ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
        RELATIONS_BY_SUBJECT_TABLE,
    },
    tables::memory::{MemoryMetadata, MEMORIES_TABLE},
    tables::next_lsn::NEXT_LSN_TABLE,
    tables::slot_version::{version_for_next_occupant, SlotVersionError},
    tables::space::SpaceMetadata,
    ActiveSpaceProvision, ActiveSpaceRequest, ArtifactBundle, ArtifactReader, BuildStep,
    ContentHitRequest, EntityKeys, ExtractionQueueError, GenerationKeyError, GenerationReadKeys,
    LexicalAnalyzer, LexicalIndexing, LexicalPostingsError, MemberCommit, MemoryPayloadError,
    MetadataDb, MetadataDbError, PostingsReader, PublishedSpaceRecords, RowScope, SpaceClaim,
    SpaceClaimError, SpaceClaimReceipt, SpaceDerivation, SpaceDerivationApplied,
    SpaceDerivationCorruption, SpaceDerivationError, SpaceEncodeReceipt, SpaceEncodeReceiptError,
    SpaceEncodeReplay, SpacePlacement, SpaceRecordsError, SpaceRegistrationError, SpaceTxnReceipt,
    SpaceTxnReceiptError, SubjectDataKeys, SubjectId, SubjectKeyState, TermSummary,
    TermSummaryBuild, TermSummaryError, TextReader,
};
use brain_metadata::{ConsolidationCommitted, SpaceConsolidation};
use brain_storage::frames::SegmentHandles;
use brain_storage::layout::SpacePaths;
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::{
    payload::{SpaceEncodePayload, SpaceSchemaPayload, SpaceTransactionPayload},
    Lsn,
};
use brain_storage::{
    GenerationFileIdentity, NamespaceCatalog, SpaceGenerationPaths, SpaceIdentity,
};
use parking_lot::{Mutex, MutexGuard};
use redb::{ReadableDatabase, ReadableTable, ReadableTableMetadata};

use crate::query::{LexicalState, SpaceCounts, SpaceStats, SpaceStatsError, VectorResidency};
use crate::recall_limits::ReverseWorkBudget;

use self::exact_recall::RecallTxnOverlay;
use self::planning::MEMORY_KINDS;

use super::{
    QueryDeadline, QueryInterrupted, SpaceAccessAdmission, SpaceAccessDrain, SpaceAccessError,
    SpaceAccessGate, SpaceAccessState, SpaceReadCapacity, SpaceReadPermit, SpaceWritePermit,
};

/// Owned metadata, optional text, and optional vector from one resident snapshot.
pub type ResidentMemoryContent = (MemoryMetadata, Option<String>, Option<[f32; VECTOR_DIM]>);

/// Utterance, validated source context and Brain ingestion time in Unix nanoseconds.
pub type ResidentMemorySource = (String, Option<SourceContext>, u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidentMemoryLifecycle {
    Missing,
    Active,
    SoftForgotten,
    HardForgotten,
}

#[derive(Debug, thiserror::Error)]
pub enum ResidentSpaceRecordsError {
    #[error("local namespace locator does not match the published generation")]
    NamespaceLocatorMismatch,
    #[error("space records have an invalid scoped WAL cursor")]
    InvalidWalCursor,
    #[error("space records source LSN {source_lsn} exceeds reconciled WAL LSN {through}")]
    OutsideReconciledWal { source_lsn: u64, through: u64 },
    #[error(transparent)]
    Records(#[from] SpaceRecordsError),
    #[error(transparent)]
    ScopedRead(#[from] brain_metadata::query_access::ScopedReadError),
    #[error(transparent)]
    Access(#[from] SpaceAccessError),
    #[error(transparent)]
    Metadata(#[from] MetadataDbError),
    #[error(transparent)]
    Registry(Box<RegistryError>),
    #[error(transparent)]
    Registration(Box<SpaceRegistrationError>),
    #[error(transparent)]
    EncodeReceipt(#[from] SpaceEncodeReceiptError),
    #[error(transparent)]
    TransactionReceipt(#[from] SpaceTxnReceiptError),
    #[error(transparent)]
    EncodeCommit(#[from] MetadataSinkError),
    #[error("cannot read stats readiness: {0}")]
    StatsReadiness(#[source] MetadataSinkError),
    #[error(transparent)]
    StatsRebuild(#[from] StatsRebuildError),
    #[error(transparent)]
    Claim(#[from] SpaceClaimError),
    #[error(transparent)]
    Calibration(#[from] brain_metadata::SimilarityCalibrationError),
    #[error(transparent)]
    Derivation(#[from] SpaceDerivationError),
    #[error(transparent)]
    Edit(#[from] SpaceEditError),
    #[error(transparent)]
    SpaceSchema(#[from] SpaceSchemaError),
    #[error(transparent)]
    Usage(#[from] SpaceUsageError),
    #[error("memory embedding queue: {0}")]
    MemoryVectors(Box<brain_metadata::SpaceEntityVectorsError>),
    #[error("slot {slot} is outside the 48-bit memory identifier range")]
    SlotOutOfRange { slot: SlotIndex },
    #[error("slot {slot} has a zero version in the resident records")]
    ZeroSlotVersion { slot: SlotIndex },
    #[error(transparent)]
    SlotVersion(#[from] SlotVersionError),
    #[error("memory batch of {requested} exceeds the configured budget {budget}")]
    MemoryBatchLimit {
        requested: usize,
        budget: NonZeroUsize,
    },
    #[error("memory row identity differs from its storage key")]
    MemoryKeyMismatch,
    #[error("memory row owner differs from the resident generation scope")]
    MemoryOwnerMismatch,
    #[error("ranked memory is missing from the resident snapshot")]
    RankedMemoryMissing,
    #[error("memory metadata table: {0}")]
    MemoryTable(#[from] redb::TableError),
    #[error("memory metadata storage: {0}")]
    MemoryStorage(#[from] redb::StorageError),
    #[error(transparent)]
    Payload(#[from] MemoryPayloadError),
    #[error(transparent)]
    Keys(#[from] GenerationKeyError),
    #[error(transparent)]
    Edges(#[from] EdgeOpError),
    #[error("space search exceeds its {resource} budget of {limit}")]
    SearchBudget { resource: &'static str, limit: u64 },
    #[error("exact-generation memory edge reads require a nonzero result limit")]
    ZeroMemoryEdgeLimit,
    #[error("space search index: {0}")]
    SearchIndex(String),
    /// The generation's lexical index was withdrawn from readers each time
    /// this read opened it: the generation is draining. Nothing was read.
    #[error("space search index: {0}")]
    SearchWithdrawn(#[source] brain_index::LexicalError),
    /// The statement documents published when the recall's snapshot opened
    /// could not be pinned beside it. Nothing was read.
    #[error("published statement documents: {0}")]
    PublishedStatements(#[source] brain_index::LexicalError),
    #[error("lexical postings: {0}")]
    LexicalPostings(#[from] LexicalPostingsError),
    #[error("the membership recount must cover this recall's generation and WAL frontier")]
    GenerationTermRecountFrontier,
    #[error(transparent)]
    GenerationTerms(#[from] GenerationTermError),
    #[error(transparent)]
    TermSummary(#[from] TermSummaryError),
    #[error("space statistics: {0}")]
    Stats(#[from] SpaceStatsError),
    #[error(transparent)]
    FacetStats(#[from] FacetStatsError),
    #[error("recall snapshot belongs to another generation")]
    RecallSnapshotMismatch,
    #[error(transparent)]
    RecallPredicate(#[from] brain_metadata::schema::predicate::PredicateOpError),
    #[error(transparent)]
    RecallRelationType(#[from] brain_metadata::relation::types::RelationTypeOpError),
}

impl ResidentSpaceRecordsError {
    /// The generation refused admission because its read lane is full, its
    /// writer is held or it is draining, or its lexical index was withdrawn
    /// while this read opened it. Nothing was read or written; the same
    /// request can be admitted once a held permit is released or the
    /// generation is reopened.
    #[must_use]
    pub fn is_admission_busy(&self) -> bool {
        matches!(
            self,
            Self::Access(
                SpaceAccessError::ReadersAtCapacity
                    | SpaceAccessError::WriterHeld
                    | SpaceAccessError::Draining
            ) | Self::SearchWithdrawn(_)
        )
    }

    /// The read met an invalid vocabulary row or a storage fault while
    /// preparing the term summary.
    #[must_use]
    pub fn is_internal_fault(&self) -> bool {
        use brain_metadata::relation::types::RelationTypeOpError;
        use brain_metadata::schema::predicate::PredicateOpError;
        matches!(
            self,
            Self::TermSummary(
                TermSummaryError::Storage(_)
                    | TermSummaryError::Postings(LexicalPostingsError::Storage(_))
            ) | Self::RecallPredicate(
                PredicateOpError::InvalidIdentifier { .. } | PredicateOpError::AlreadyExists { .. }
            ) | Self::RecallRelationType(
                RelationTypeOpError::InvalidIdentifier { .. }
                    | RelationTypeOpError::AlreadyExists { .. }
            )
        )
    }
}

impl From<RegistryError> for ResidentSpaceRecordsError {
    fn from(error: RegistryError) -> Self {
        Self::Registry(Box::new(error))
    }
}

impl From<SpaceRegistrationError> for ResidentSpaceRecordsError {
    fn from(error: SpaceRegistrationError) -> Self {
        Self::Registration(Box::new(error))
    }
}

pub struct ResidentMemoryInspection {
    text: String,
    vector: Option<[f32; VECTOR_DIM]>,
    artifact: Option<ArtifactBundle>,
    outgoing: MemoryEdgePage,
    incoming: MemoryEdgePage,
}

impl ResidentMemoryInspection {
    pub fn into_parts(
        self,
    ) -> (
        String,
        Option<[f32; VECTOR_DIM]>,
        Option<ArtifactBundle>,
        MemoryEdgePage,
        MemoryEdgePage,
    ) {
        (
            self.text,
            self.vector,
            self.artifact,
            self.outgoing,
            self.incoming,
        )
    }
}

/// Segment descriptors one resident generation holds for its lifetime.
///
/// Segments open on first read and stay open across reads, bounded by the
/// slot's segment handle and index budgets. The lock is held only inside a
/// synchronous read and never across an await.
struct FrameHandles(Mutex<SegmentHandles>);

impl FrameHandles {
    fn new(paths: SpacePaths, space: SpaceId, store: SlotStoreBounds) -> Self {
        Self(Mutex::new(SegmentHandles::new(
            paths,
            space,
            store.segment_handles().get(),
            store.segment_index_bytes().get(),
        )))
    }

    /// Revalidate the held segments once, then run `read` over one reader.
    /// The work is reported whether or not `read` succeeds.
    fn with_reader<T, E>(
        &self,
        rtxn: &redb::ReadTransaction,
        scope: RowScope,
        cache_budget_bytes: usize,
        read: impl FnOnce(&mut GenerationFrameReader<'_, '_>) -> Result<T, E>,
    ) -> (Result<T, E>, FrameReadWork) {
        Self::read_held(self.0.lock(), rtxn, scope, cache_budget_bytes, read)
    }

    /// [`Self::with_reader`], waiting for the held segments only until `until`: `None`
    /// when another reader still holds them then, and `read` never runs.
    fn with_reader_until<T, E>(
        &self,
        until: Instant,
        rtxn: &redb::ReadTransaction,
        scope: RowScope,
        cache_budget_bytes: usize,
        read: impl FnOnce(&mut GenerationFrameReader<'_, '_>) -> Result<T, E>,
    ) -> Option<(Result<T, E>, FrameReadWork)> {
        let handles = self.0.try_lock_until(until)?;
        Some(Self::read_held(
            handles,
            rtxn,
            scope,
            cache_budget_bytes,
            read,
        ))
    }

    fn read_held<T, E>(
        mut handles: MutexGuard<'_, SegmentHandles>,
        rtxn: &redb::ReadTransaction,
        scope: RowScope,
        cache_budget_bytes: usize,
        read: impl FnOnce(&mut GenerationFrameReader<'_, '_>) -> Result<T, E>,
    ) -> (Result<T, E>, FrameReadWork) {
        let opens_before = handles.opens();
        let (result, decodes, decode_time, hits) = {
            let mut scan = handles.scan();
            let mut reader = GenerationFrameReader::new(&mut scan, rtxn, scope, cache_budget_bytes);
            let result = read(&mut reader);
            (
                result,
                reader.decodes(),
                reader.decode_time(),
                reader.hits(),
            )
        };
        let work = FrameReadWork {
            segment_opens: handles.opens() - opens_before,
            frame_decodes: decodes,
            frame_decode_time: decode_time,
            cache_hits: hits,
        };
        (result, work)
    }
}

/// What one frame-reading phase cost: descriptors opened or reopened,
/// frames authenticated and decoded, and reads served from a decoded frame.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameReadWork {
    segment_opens: u64,
    frame_decodes: u64,
    frame_decode_time: Duration,
    cache_hits: u64,
}

impl FrameReadWork {
    #[must_use]
    pub const fn segment_opens(&self) -> u64 {
        self.segment_opens
    }

    #[must_use]
    pub const fn frame_decodes(&self) -> u64 {
        self.frame_decodes
    }

    /// Time spent reading, authenticating and decoding those frames.
    #[must_use]
    pub const fn frame_decode_time(&self) -> Duration {
        self.frame_decode_time
    }

    #[must_use]
    pub const fn cache_hits(&self) -> u64 {
        self.cache_hits
    }
}

// Declaration order closes the engine, then the segment descriptors, before
// the independent descriptor pin that anchors both.
struct Records {
    db: MetadataDb,
    frames: FrameHandles,
    memory_frames: MemoryFrameSink,
    pin: PublishedSpaceRecords,
    namespace: NamespaceId,
    admission: SpaceAccessAdmission,
    planning: SpacePlanning,
}

fn require_stats_generation(admission: &SpaceAccessAdmission) -> Result<(), StatsRebuildError> {
    match admission.state() {
        SpaceAccessState::Accepting { .. } => Ok(()),
        SpaceAccessState::Draining { .. } => Err(StatsRebuildError::Stale),
    }
}

/// The shard owner's store bounds: its own page cache over the installed
/// machine's per-space segment bounds.
fn machine_store(cache_bytes: NonZeroUsize) -> SlotStoreBounds {
    SlotStoreBounds::for_machine(brain_core::bounds::active()).with_page_cache_bytes(cache_bytes)
}

/// Unique resident authority, used only on an owning blocking worker. A future
/// resolver must ensure only one such owner is admitted for each generation.
pub struct ResidentSpaceRecords {
    records: Arc<Records>,
    access: SpaceAccessGate,
}

impl ResidentSpaceRecords {
    /// Open with the default read lane, a page cache of `cache_bytes`, and
    /// the installed machine's per-space segment bounds.
    pub fn open(
        published: PublishedSpaceRecords,
        namespace: NamespaceId,
        catalog: &NamespaceCatalog,
        cache_bytes: NonZeroUsize,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        Self::open_with_readers(
            published,
            namespace,
            catalog,
            machine_store(cache_bytes),
            SpaceReadCapacity::DEFAULT,
        )
    }

    /// Open with `store`'s page cache and segment bounds and `readers`
    /// concurrent read permits beside the single writer.
    pub fn open_with_readers(
        published: PublishedSpaceRecords,
        namespace: NamespaceId,
        catalog: &NamespaceCatalog,
        store: SlotStoreBounds,
        readers: SpaceReadCapacity,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        Self::open_with(published, namespace, catalog, store, readers, |pin| {
            pin.open_clean_pinned(store.page_cache_bytes())
        })
    }

    /// The owner has persisted the attested repair intent before this writable
    /// open, which runs on a page cache of `cache_bytes` and the installed
    /// machine's per-space segment bounds.
    pub fn open_after_wal_reconciliation(
        published: PublishedSpaceRecords,
        namespace: NamespaceId,
        catalog: &NamespaceCatalog,
        cache_bytes: NonZeroUsize,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        Self::open_after_wal_reconciliation_with_readers(
            published,
            namespace,
            catalog,
            machine_store(cache_bytes),
            SpaceReadCapacity::DEFAULT,
        )
    }

    /// The owner has persisted the attested repair intent before this writable
    /// open, which runs on `store`'s page cache and segment bounds and admits
    /// `readers` concurrent read permits beside the writer.
    pub fn open_after_wal_reconciliation_with_readers(
        published: PublishedSpaceRecords,
        namespace: NamespaceId,
        catalog: &NamespaceCatalog,
        store: SlotStoreBounds,
        readers: SpaceReadCapacity,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        Self::open_with(published, namespace, catalog, store, readers, |pin| {
            pin.open_for_replay(store.page_cache_bytes())
        })
    }

    fn open_with(
        published: PublishedSpaceRecords,
        namespace: NamespaceId,
        catalog: &NamespaceCatalog,
        store: SlotStoreBounds,
        readers: SpaceReadCapacity,
        open: impl FnOnce(
            PublishedSpaceRecords,
        ) -> Result<(MetadataDb, PublishedSpaceRecords), SpaceRecordsError>,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        let identity = published.identity();
        let locator_matches = catalog.lookup(namespace).is_some_and(|namespace_paths| {
            SpaceGenerationPaths::new(catalog.shard_root(), &namespace_paths, identity)
                .is_ok_and(|paths| published.matches_paths(&paths))
        });
        if !locator_matches {
            return Err(ResidentSpaceRecordsError::NamespaceLocatorMismatch);
        }
        let access = SpaceAccessGate::new(identity, readers);
        let (db, pin) = open(published)?;
        // The summary gets the segment-index share, one quarter of the slot page cache.
        let budget_bytes = store.segment_index_bytes().get();
        let counts = read_planning_counts(&db, identity, namespace)?;
        let planning = SpacePlanning::new(counts, budget_bytes);
        let frame_paths = pin
            .generation()
            .frame_paths()
            .map_err(SpaceRecordsError::from)?;
        let memory_frames = MemoryFrameSink::new(frame_paths.clone(), identity.space());
        let frames = FrameHandles::new(frame_paths, identity.space(), store);
        Ok(Self {
            records: Arc::new(Records {
                db,
                frames,
                memory_frames,
                pin,
                namespace,
                admission: access.admission(),
                planning,
            }),
            access,
        })
    }

    pub fn require_resolved_through(&self, through: Lsn) -> Result<(), ResidentSpaceRecordsError> {
        Self::require_engine_resolved_through(&self.records.db, through)
    }

    /// Check the scoped insert frontier under the already-open exact engine.
    pub fn require_engine_resolved_through(
        db: &MetadataDb,
        through: Lsn,
    ) -> Result<(), ResidentSpaceRecordsError> {
        let txn = db.read_txn().map_err(MetadataDbError::from)?;
        let cursor = txn
            .open_table(NEXT_LSN_TABLE)?
            .get(())?
            .map(|value| value.value());
        let source_lsn = match cursor {
            Some(next) if next > 1 => next - 1,
            None if txn.open_table(MEMORIES_TABLE)?.is_empty()? => 0,
            _ => return Err(ResidentSpaceRecordsError::InvalidWalCursor),
        };
        if source_lsn > through.raw() {
            return Err(ResidentSpaceRecordsError::OutsideReconciledWal {
                source_lsn,
                through: through.raw(),
            });
        }
        Ok(())
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.access.identity()
    }

    /// Whether this generation wants a summary build, without taking a permit.
    pub fn term_summary_wanted(&self) -> bool {
        self.records.planning.wants_build()
    }

    /// Admit one reader of this generation. A held write permit never
    /// refuses it; only a full read lane or a draining generation does.
    pub fn try_read(
        &self,
        identity: SpaceIdentity,
    ) -> Result<ResidentSpaceRead, ResidentSpaceRecordsError> {
        let permit = self.access.admission().try_read(identity)?;
        Ok(ResidentSpaceRead {
            resident: ResidentSpaceUse {
                records: Arc::clone(&self.records),
                permit: Arc::new(UseCharge::Read(permit)),
                statement_changes: None,
            },
        })
    }

    /// Admit this generation's single writer. A second writer is refused with
    /// [`SpaceAccessError::WriterHeld`]; held readers never refuse it.
    pub fn try_write(
        &self,
        identity: SpaceIdentity,
    ) -> Result<ResidentSpaceWrite, ResidentSpaceRecordsError> {
        let permit = self.access.admission().try_write(identity)?;
        Ok(ResidentSpaceWrite {
            resident: ResidentSpaceUse {
                records: Arc::clone(&self.records),
                permit: Arc::new(UseCharge::Write(permit)),
                statement_changes: None,
            },
        })
    }

    #[must_use]
    pub fn read_capacity(&self) -> SpaceReadCapacity {
        self.access.read_capacity()
    }

    /// Read a terminal commit receipt from this exact generation while holding
    /// one read permit.
    pub fn transaction_receipt(
        &self,
        transaction_id: TxnId,
    ) -> Result<Option<SpaceTxnReceipt>, ResidentSpaceRecordsError> {
        self.try_read(self.identity())?
            .transaction_receipt(transaction_id)
    }

    #[must_use]
    pub fn begin_close(self) -> DrainingSpaceRecords {
        DrainingSpaceRecords {
            records: self.records,
            drain: self.access.begin_drain(),
        }
    }
}

/// Counted operation ownership, including file lifetime. A blocking job
/// retains the charge through completion even when its observer cancels.
/// The records drop before the permit so zero counts imply no read owner.
pub struct ResidentSpaceUse {
    records: Arc<Records>,
    permit: Arc<UseCharge>,
    statement_changes: Option<Arc<Mutex<Vec<StatementId>>>>,
}

/// The counted permit a resident use holds: one reader or the single writer.
enum UseCharge {
    Read(SpaceReadPermit),
    Write(SpaceWritePermit),
}

impl UseCharge {
    fn identity(&self) -> SpaceIdentity {
        match self {
            Self::Read(permit) => permit.identity(),
            Self::Write(permit) => permit.identity(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecordsFrontier {
    next_lsn: u64,
    memory_rows: u64,
}

impl RecordsFrontier {
    #[must_use]
    pub fn next_lsn(&self) -> u64 {
        self.next_lsn
    }

    #[must_use]
    pub fn applied_lsn(&self) -> u64 {
        self.next_lsn.saturating_sub(1)
    }

    #[must_use]
    pub fn memory_rows(&self) -> u64 {
        self.memory_rows
    }
}

/// Records read view scoped to one synchronous phase.
pub struct RecordsPhaseSnapshot<'a> {
    txn: &'a redb::ReadTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
}

/// One read transaction of an admitted generation, held for a whole query so
/// that every phase reads the same committed state. A commit that lands while
/// the query runs is invisible to every phase of it. On a budgeted store the
/// snapshot holds the store's read lease until the query ends.
pub struct PinnedRecordsSnapshot {
    txn: brain_metadata::db::StoreRead,
    identity: SpaceIdentity,
    namespace: NamespaceId,
}

/// One admitted generation's records and read keys for the lifetime of a recall.
/// Redb retains pages freed by later commits until this read ends, and the lease
/// excludes the records store from eviction. The recall deadline bounds this hold.
pub struct RecallSnapshot<K> {
    records: PinnedRecordsSnapshot,
    _generation: ResidentSpaceUse,
    keys: Arc<K>,
}

impl<K> RecallSnapshot<K> {
    pub fn identity(&self) -> SpaceIdentity {
        self.records.identity
    }

    pub fn keys(&self) -> &Arc<K> {
        &self.keys
    }

    pub fn records(&self) -> &PinnedRecordsSnapshot {
        &self.records
    }
}

impl<K: SubjectDataKeys> RecallSnapshot<K> {
    /// Open the term memberships after comparing them with an independent
    /// memory-document recount from a searcher covering this exact snapshot.
    pub fn generation_terms_after_recount<'term>(
        &self,
        oracle: LexicalFrontier,
        memberships: impl IntoIterator<Item = (MemoryId, &'term str)>,
    ) -> Result<GenerationTermReader<'_>, ResidentSpaceRecordsError> {
        let phase = self.records.phase();
        let identity = self.identity();
        let generation = LexicalGenerationIdentity::new(
            *identity.namespace().as_bytes(),
            *identity.space().0.as_bytes(),
            *identity.generation().as_bytes(),
        )
        .map_err(|_| ResidentSpaceRecordsError::GenerationTermRecountFrontier)?;
        let frontier = phase.frontier()?;
        let applied = frontier.applied_lsn();
        if frontier.next_lsn() == 0 || oracle.through_for(generation, applied) != Some(applied) {
            return Err(ResidentSpaceRecordsError::GenerationTermRecountFrontier);
        }
        Ok(GenerationTermReader::after_recount(
            phase.txn,
            phase.scope(),
            self.keys.as_ref(),
            ProcessLexicalAnalyzer.fingerprint(),
            Lsn(applied),
            memberships,
        )?)
    }
}

impl PinnedRecordsSnapshot {
    pub fn check_identity(&self, identity: SpaceIdentity) -> Result<(), ResidentSpaceRecordsError> {
        if self.identity != identity {
            return Err(ResidentSpaceRecordsError::RecallSnapshotMismatch);
        }
        Ok(())
    }

    #[must_use]
    pub fn phase(&self) -> RecordsPhaseSnapshot<'_> {
        RecordsPhaseSnapshot {
            txn: &self.txn,
            identity: self.identity,
            namespace: self.namespace,
        }
    }
}

impl RecordsPhaseSnapshot<'_> {
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn transaction(&self) -> &redb::ReadTransaction {
        self.txn
    }

    pub fn scope(&self) -> RowScope {
        RowScope::new(self.namespace, self.identity.space())
    }

    pub fn frontier(&self) -> Result<RecordsFrontier, ResidentSpaceRecordsError> {
        let next_lsn = self
            .txn
            .open_table(NEXT_LSN_TABLE)?
            .get(())?
            .map_or(0, |value| value.value());
        let memory_rows = self.txn.open_table(MEMORIES_TABLE)?.len()?;
        Ok(RecordsFrontier {
            next_lsn,
            memory_rows,
        })
    }

    pub fn planning_counts(&self) -> Result<PlanningCounts, ResidentSpaceRecordsError> {
        let next_lsn = self
            .txn
            .open_table(NEXT_LSN_TABLE)?
            .get(())?
            .map_or(0, |value| value.value());
        let memory_rows = table_len(self.txn.open_table(MEMORIES_TABLE))?;
        let edges = table_len(self.txn.open_table(EDGES_TABLE))?;
        let claims = table_len(brain_metadata::space_stats::statement_snapshot(self.txn))?;
        let lexical = match require_lexical_key(self.txn) {
            Ok(()) => LexicalState::Ready,
            Err(LexicalPostingsError::KeyAbsent) => LexicalState::Absent,
            Err(error) => return Err(error.into()),
        };
        let scope = RowScope::new(self.namespace, self.identity.space());
        let dimensions: [_; MEMORY_KINDS.len() + 1] = std::array::from_fn(|index| {
            MEMORY_KINDS
                .get(index)
                .copied()
                .map_or(StatsDimension::Tombstoned, StatsDimension::for_memory_kind)
        });
        let [kinds @ .., tombstoned] =
            RedbSpaceStats::new(self.txn, scope).cardinalities(dimensions)?;
        let count = |answer| match answer {
            StatsAnswer::Exact(count) => Some(count),
            StatsAnswer::Unindexed => None,
        };
        let kinds = kinds.map(count);
        let mut current = [None; MEMORY_KINDS.len()];
        for (index, kind) in MEMORY_KINDS.into_iter().enumerate() {
            if let Some(active) = kinds[index] {
                let superseded =
                    MemoryLifecycleState::read_superseded_kind_count(self.txn, scope, kind)
                        .map_err(|error| {
                            ResidentSpaceRecordsError::SearchIndex(error.to_string())
                        })?;
                current[index] = active.checked_sub(superseded);
            }
        }
        Ok(PlanningCounts::new(
            memory_rows,
            edges,
            claims,
            lexical,
            next_lsn.saturating_sub(1),
            indexed_documents(self.txn)?,
            postings_totals(self.txn)?,
        )
        .with_facet_counts(kinds, count(tombstoned))
        .with_current_kinds(current))
    }

    fn entity_facet(
        &self,
        entity: EntityId,
    ) -> Result<EntityFacetReader<'_>, ResidentSpaceRecordsError> {
        Ok(EntityFacetReader::open(self.txn, self.scope(), entity)?)
    }

    /// Materialized candidate IDs from slot and speaker indexes, in ascending key order.
    fn facet_matches(
        &self,
        facet: MatchFacet,
    ) -> Result<Option<Vec<MemoryId>>, ResidentSpaceRecordsError> {
        let scope = RowScope::new(self.namespace, self.identity.space());
        let stats = RedbSpaceStats::new(self.txn, scope);
        let (kinds, tombstoned) = match facet {
            MatchFacet::Kinds(kinds) => (Some(kinds), None),
            MatchFacet::Forgotten => (None, Some(StatsDimension::Tombstoned)),
            MatchFacet::Session(session) => (None, Some(StatsDimension::Session(session.raw()))),
            MatchFacet::Day(day) => (None, Some(StatsDimension::Day(day))),
            MatchFacet::Entity(_) => return Ok(None),
            MatchFacet::Speaker(speaker) => {
                return Ok(
                    brain_metadata::tables::lexical_postings::speaker_posting_members(
                        self.txn,
                        speaker.key_id(),
                        speaker.digest(),
                    )?,
                );
            }
        };
        let dimensions = kinds
            .into_iter()
            .flat_map(KindSet::iter)
            .map(StatsDimension::for_memory_kind)
            .chain(tombstoned);
        let mut slots = None;
        for dimension in dimensions {
            let StatsAnswer::Exact(members) = stats.members(dimension)? else {
                return Ok(None);
            };
            slots = Some(match slots {
                Some(union) => union | members,
                None => members,
            });
        }
        let mut ids = Vec::new();
        if let Some(slots) = slots {
            let table = self.txn.open_table(MEMORIES_TABLE)?;
            for slot in slots {
                let lo = MemoryId::pack(self.namespace.raw(), slot, 0).to_be_bytes();
                let last_version = MemoryId::pack(self.namespace.raw(), slot, u32::MAX);
                // Include the entire reserved u16 suffix of the final version.
                let hi = (last_version.raw() | u128::from(u16::MAX)).to_be_bytes();
                for row in table.range(lo..=hi)? {
                    let (key, _) = row?;
                    ids.push(MemoryId::from_be_bytes(key.value()));
                }
            }
        }
        Ok(Some(ids))
    }

    /// Statistics of the generation in this snapshot: its memory rows, edges and
    /// claims, the last applied LSN, and whether its lexical postings match the
    /// process analyzer. Every memory row carries a vector, and the vector lane
    /// decrypts each from the generation's files. The lexical estimate charges
    /// every row.
    pub fn stats(&self) -> Result<SpaceStats, ResidentSpaceRecordsError> {
        let frontier = self.frontier()?;
        let edges = table_len(self.txn.open_table(EDGES_TABLE))?;
        let claims = table_len(brain_metadata::space_stats::statement_snapshot(self.txn))?;
        let lexical = match require_lexical_key(self.txn) {
            Ok(()) => LexicalState::Ready,
            Err(LexicalPostingsError::KeyAbsent) => LexicalState::Absent,
            Err(error) => return Err(error.into()),
        };
        let rows = frontier.memory_rows();
        let counts = SpaceCounts::new(rows, rows, edges, claims)?;
        let applied_lsn = Lsn(frontier.applied_lsn());
        Ok(SpaceStats::observed(
            counts,
            lexical,
            VectorResidency::OnDisk,
            applied_lsn,
            0,
        )?)
    }

    #[cfg(test)]
    fn read_fixture<T>(
        db: &MetadataDb,
        identity: SpaceIdentity,
        read: impl FnOnce(&RecordsPhaseSnapshot<'_>) -> Result<T, ResidentSpaceRecordsError>,
    ) -> Result<T, ResidentSpaceRecordsError> {
        let txn = db.read_txn().map_err(MetadataDbError::from)?;
        read(&RecordsPhaseSnapshot {
            txn: &txn,
            identity,
            namespace: super::resident_space_vectors::fixture::NAMESPACE,
        })
    }

    fn read<T, E>(
        resident: &ResidentSpaceUse,
        map_error: impl FnOnce(ResidentSpaceRecordsError) -> E,
        read: impl FnOnce(&RecordsPhaseSnapshot<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        let txn = resident
            .records
            .db
            .read_txn()
            .map_err(|error| map_error(MetadataDbError::from(error).into()))?;
        read(&RecordsPhaseSnapshot {
            txn: &txn,
            identity: resident.identity(),
            namespace: resident.records.namespace,
        })
    }
}

/// Visibility and key access shared by slot resolution and reverse reads.
pub struct RecallReadPolicy<'a> {
    keys: &'a dyn EntityKeys,
    admits_mention: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
    admits_source: &'a dyn Fn(&MemoryMetadata) -> bool,
    overlay: Option<&'a RecallTxnOverlay>,
    deadline: &'a QueryDeadline,
    read_at: u64,
    record_as_of: Option<u64>,
    graph: bool,
}

impl<'a> RecallReadPolicy<'a> {
    pub fn new(
        keys: &'a dyn EntityKeys,
        admits_mention: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
        admits_source: &'a dyn Fn(&MemoryMetadata) -> bool,
        deadline: &'a QueryDeadline,
        read_at: u64,
    ) -> Self {
        Self {
            keys,
            admits_mention,
            admits_source,
            deadline,
            read_at,
            record_as_of: None,
            overlay: None,
            graph: false,
        }
    }

    #[must_use]
    pub fn with_record_as_of(mut self, cutoff: Option<u64>) -> Self {
        self.record_as_of = cutoff;
        self
    }

    #[must_use]
    pub fn with_overlay(mut self, overlay: Option<&'a RecallTxnOverlay>) -> Self {
        self.overlay = overlay;
        self
    }

    #[must_use]
    pub fn with_graph(mut self, graph: bool) -> Self {
        self.graph = graph;
        self
    }
}

/// Resident families whose membership has different retention and publication contracts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidentReadFamily {
    Claims,
    Entities,
    Sources,
    Events,
    Classes,
    Frames,
    PremiseDerivation,
}

#[derive(Debug, thiserror::Error)]
pub enum RequiredResidentReadError {
    #[error("retained membership is unavailable for {0:?}")]
    HistoryUnavailable(ResidentReadFamily),
    #[error("required membership is unsupported for {0:?}")]
    Unsupported(ResidentReadFamily),
    #[error("pending writes have no published derivations")]
    PendingDerivations,
    #[error("the accelerator belongs to another generation")]
    WrongGeneration,
    #[error("the accelerator does not cover the selected publication")]
    Publication,
    #[error(transparent)]
    Read(#[from] ScopedReadError),
    #[error(transparent)]
    Records(ResidentSpaceRecordsError),
    #[error(transparent)]
    Time(#[from] crate::query::BindingError),
    #[error(transparent)]
    Event(#[from] SpaceDerivationError),
}

enum RecallPin<'a> {
    Owned(Box<ScopedRead<'a>>),
    Borrowed(&'a ScopedRead<'a>),
}

pub struct ResidentRecallRead<'a> {
    policy: RecallReadPolicy<'a>,
    pin: RecallPin<'a>,
}

impl<'a> ResidentRecallRead<'a> {
    pub fn open(
        txn: &'a redb::ReadTransaction,
        scope: RowScope,
        policy: RecallReadPolicy<'a>,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        let admission = Self::admission(&policy)
            .excluding(policy.overlay.map(RecallTxnOverlay::forgotten_memories));
        let scoped = ScopedRead::open(
            txn,
            scope,
            policy.record_as_of,
            Some(if policy.read_at == 0 {
                u64::MAX
            } else {
                policy.read_at
            }),
            admission,
        )?;
        Ok(Self {
            policy,
            pin: RecallPin::Owned(Box::new(scoped)),
        })
    }

    pub fn resume(
        phase: &'a RecordsPhaseSnapshot<'a>,
        retained: &brain_metadata::query_access::RetainedReadPin,
        policy: RecallReadPolicy<'a>,
        excluded: &'a std::collections::HashSet<MemoryId>,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        let admission = Self::admission(&policy).excluding(Some(excluded));
        let scoped = ScopedRead::resume(phase.transaction(), retained, admission)?;
        if scoped.scope() != phase.scope()
            || scoped
                .generation()
                .is_some_and(|owner| owner != phase.identity())
        {
            return Err(ResidentSpaceRecordsError::RecallSnapshotMismatch);
        }
        Ok(Self {
            policy,
            pin: RecallPin::Owned(Box::new(scoped)),
        })
    }

    fn admission(policy: &RecallReadPolicy<'a>) -> ReadAdmission<'a> {
        ReadAdmission::new(policy.keys, policy.admits_mention, policy.admits_source)
            .with_evidence_limit(brain_core::INLINE_EVIDENCE_CAP)
    }

    /// Adapt the caller's admission without resolving another record or valid selector.
    pub fn from_pin(
        phase: &RecordsPhaseSnapshot<'a>,
        pin: &'a ScopedRead<'a>,
        policy: RecallReadPolicy<'a>,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        if !std::ptr::eq(phase.transaction(), pin.transaction())
            || phase.scope() != pin.scope()
            || pin
                .generation()
                .is_some_and(|owner| owner != phase.identity())
        {
            return Err(ResidentSpaceRecordsError::RecallSnapshotMismatch);
        }
        Ok(Self {
            policy,
            pin: RecallPin::Borrowed(pin),
        })
    }

    /// A required access path must establish coverage before opening its first cursor.
    pub fn required_pin(
        &self,
        family: ResidentReadFamily,
    ) -> Result<&ScopedRead<'a>, RequiredResidentReadError> {
        use RequiredResidentReadError as Error;
        use ResidentReadFamily as Family;

        let coordinates = self.coordinates();
        if matches!(
            family,
            Family::Events | Family::Classes | Family::Frames | Family::PremiseDerivation
        ) && !matches!(coordinates.recorded(), RecordedSelection::Current(_))
        {
            return Err(Error::HistoryUnavailable(family));
        }
        if family == Family::Frames {
            return Err(Error::Unsupported(family));
        }
        if coordinates.overlay() == OverlayVisibility::IncludePending
            && self.has_required_overlay()
            && family != Family::Sources
        {
            return Err(Error::PendingDerivations);
        }
        Ok(self.scoped())
    }

    /// Check a generation-head accelerator before using any of its candidates.
    /// Exact coverage still requires an exhaustive cursor and a primary recheck of every hit.
    pub fn current_accelerator(
        &self,
        phase: &RecordsPhaseSnapshot<'_>,
        owner: SpaceIdentity,
        through: Lsn,
    ) -> Result<(), RequiredResidentReadError> {
        use RequiredResidentReadError as Error;
        if phase.identity() != owner
            || phase.scope() != self.scope()
            || !std::ptr::eq(phase.transaction(), self.transaction())
        {
            return Err(Error::WrongGeneration);
        }

        let coordinates = self.coordinates();
        let frontier = phase.frontier().map_err(Error::Records)?;
        if !matches!(coordinates.recorded(), RecordedSelection::Current(_))
            || frontier.next_lsn() == 0
            || frontier.applied_lsn() != through.raw()
            || coordinates
                .applied()
                .is_some_and(|stamp| stamp.wal_order().0 > through.raw())
        {
            return Err(Error::Publication);
        }
        if coordinates.overlay() == OverlayVisibility::IncludePending && self.has_required_overlay()
        {
            return Err(Error::PendingDerivations);
        }
        Ok(())
    }

    /// Retained schema type is available from the entity image. Additional
    /// class memberships require the current class relation.
    pub fn required_class(
        &self,
        entity: &brain_metadata::query_access::VisibleEntity,
        class: u32,
        budget: &mut impl ReadBudget,
    ) -> Result<bool, RequiredResidentReadError> {
        let pin = self.required_pin(ResidentReadFamily::Entities)?;
        let canonical = entity.canonical();
        if canonical.pin() != pin.identity() {
            return Err(ScopedReadError::WitnessMismatch.into());
        }
        if canonical.row().entity_type().raw() == class {
            return Ok(true);
        }
        let pin = self.required_pin(ResidentReadFamily::Classes)?;
        budget.lookup()?;
        let scope = pin.scope();
        let classes = pin
            .transaction()
            .open_table(brain_metadata::tables::entity_class::CLASSES_BY_ENTITY_TABLE)
            .map_err(ScopedReadError::from)?;
        let member = classes
            .get((
                scope.namespace_id,
                scope.space_id_bytes,
                canonical.key().id().to_bytes(),
                class,
            ))
            .map_err(ScopedReadError::from)?
            .is_some();
        Ok(member)
    }

    pub fn coordinates(&self) -> ReadCoordinates {
        self.scoped().coordinates()
    }

    /// Reopen the exact claim image used by a required proof or premise.
    pub fn reopen_claim(
        &self,
        expected: VersionId,
        citation: Option<MemoryId>,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<VisibleClaim>, RequiredResidentReadError> {
        let VersionRow::Statement(id) = expected.row() else {
            return Err(ScopedReadError::WitnessMismatch.into());
        };
        if expected.scope() != self.scope() {
            return Err(ScopedReadError::WitnessMismatch.into());
        }
        let key = citation.map_or(IndexKey::Claim(id), IndexKey::Source);
        let pin = self.required_pin(ResidentReadFamily::Claims)?;
        match pin.claim(key, id, Some(expected.recorded_from()), budget)? {
            CursorItem::Claim(claim) if claim.id() == expected => Ok(Some(claim)),
            CursorItem::Refused(
                CandidateRefusal::NotAdmitted | CandidateRefusal::ExcludedSources,
            ) => Ok(None),
            CursorItem::Refused(CandidateRefusal::UnavailableSources) => {
                Err(RequiredResidentReadError::Publication)
            }
            _ => Err(ScopedReadError::WitnessMismatch.into()),
        }
    }

    /// Hydrate source metadata only from the version carried by the proof.
    pub fn reopen_source(
        &self,
        expected: VersionId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<MemoryMetadata>, RequiredResidentReadError> {
        Ok(self
            .required_pin(ResidentReadFamily::Sources)?
            .reopen_source(expected, budget)?)
    }

    /// Reopen evidence text against the same live custody and retained source image.
    pub fn reopen_source_text(
        &self,
        expected: VersionId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<String>, RequiredResidentReadError> {
        let pin = self.required_pin(ResidentReadFamily::Sources)?;
        let Some(row) = pin.reopen_source(expected, budget)? else {
            return Ok(None);
        };
        budget.lookup()?;
        budget.retain_bytes(row.text_size as usize)?;
        let text = pin
            .source_text_reader()
            .map_err(ResidentSpaceRecordsError::from)
            .map_err(RequiredResidentReadError::Records)?;
        text.get_string_of_row(&row)
            .map_err(ResidentSpaceRecordsError::from)
            .map_err(RequiredResidentReadError::Records)?
            .map(Some)
            .ok_or_else(|| ScopedReadError::MissingSource(row.memory_id()).into())
    }

    pub fn with_inventory<T>(&self, plan: impl FnOnce(&ScopedRecallInventory<'_>) -> T) -> T {
        let admits_source = |row: &MemoryMetadata| self.admits_source(row);
        let inventory = MetadataDb::generation_records(self.transaction(), self.scope())
            .recall_inventory(self.policy.keys, self.policy.admits_mention, &admits_source);
        plan(&inventory)
    }

    pub fn scoped(&self) -> &ScopedRead<'a> {
        match &self.pin {
            RecallPin::Owned(pin) => pin,
            RecallPin::Borrowed(pin) => pin,
        }
    }

    pub fn cursor_budget(&self, rows: usize, work: usize) -> CursorBudget {
        CursorBudget::new(rows, work, Some(self.policy.deadline.expires_at()))
    }

    /// Select one source at this pin with current custody and the recall deadline.
    pub fn source(&self, memory: MemoryId) -> Result<Option<MemoryMetadata>, ScopedReadError> {
        self.scoped()
            .source(memory, &mut self.cursor_budget(0, usize::MAX))
    }

    pub fn admits_source(&self, row: &MemoryMetadata) -> bool {
        self.source(row.memory_id()).is_ok_and(|row| row.is_some())
    }

    pub fn admits_candidate(&self, row: &MemoryMetadata, pending: bool) -> bool {
        let subject = row.subject();
        let session = SessionId::from(row.session_id);
        let has_key = match (pending, subject) {
            (true, Some(subject)) => {
                self.policy.keys.subject_key_state(subject) != SubjectKeyState::Erased
            }
            (false, Some(subject)) => self.policy.keys.holds_subject(subject),
            (_, None) => true,
        };
        has_key && (self.policy.admits_mention)(subject, session)
    }

    pub fn admits_contributor(&self, subject: Option<SubjectId>, session: SessionId) -> bool {
        (self.policy.admits_mention)(subject, session)
            && subject.is_none_or(|subject| self.policy.keys.holds_subject(subject))
    }

    pub fn scope(&self) -> RowScope {
        self.scoped().scope()
    }

    pub fn transaction(&self) -> &'a redb::ReadTransaction {
        self.scoped().transaction()
    }

    pub fn record_cutoff(&self) -> Option<u64> {
        match self.coordinates().recorded() {
            RecordedSelection::Current(_) => None,
            RecordedSelection::Through(cutoff) => Some(cutoff),
            RecordedSelection::ThroughStamp(stamp) => Some(stamp.recorded_at()),
        }
    }

    pub fn read_at(&self) -> u64 {
        self.policy.read_at
    }

    /// The keys the recall's reader opens entity mentions with.
    pub fn entity_keys(&self) -> &'a dyn EntityKeys {
        self.policy.keys
    }

    pub fn has_required_overlay(&self) -> bool {
        self.policy
            .overlay
            .is_some_and(RecallTxnOverlay::has_required_mutations)
    }

    pub fn graph_enabled(&self) -> bool {
        self.policy.graph
    }

    pub fn deadline(&self) -> &QueryDeadline {
        self.policy.deadline
    }

    pub fn relation_attributed_to(
        &self,
        work: &mut ReverseReadWork<'_>,
        relation: RelationId,
        subject: SubjectId,
    ) -> Result<bool, ResidentSpaceRecordsError> {
        let table = self.transaction().open_table(RELATIONS_BY_SUBJECT_TABLE)?;
        Ok(work.probe(ReverseReadStage::Relation)
            && table
                .get((
                    self.scope().namespace_id,
                    self.scope().space_id_bytes,
                    subject.to_bytes(),
                    relation.to_bytes(),
                ))?
                .is_some())
    }

    /// A folded relation can use another contributor's citation when that memory
    /// also supplies an authenticated mention of the matched endpoint.
    pub fn relation_mention(
        &self,
        work: &mut ReverseReadWork<'_>,
        source: &MemoryMetadata,
        entity: EntityId,
        as_of: u64,
    ) -> Result<
        Option<brain_metadata::tables::entity_mention::MentionByMemoryKey>,
        ResidentSpaceRecordsError,
    > {
        let postings = self
            .transaction()
            .open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
        let (lo, hi) = mentions_of_memory_bounds(self.scope(), source.memory_id());
        let scope_entity = (lo.0, lo.1, lo.2, entity.to_bytes());
        let mut cursor = postings.range(
            (
                scope_entity.0,
                scope_entity.1,
                scope_entity.2,
                scope_entity.3,
                lo.4,
                lo.5,
            )
                ..=(
                    scope_entity.0,
                    scope_entity.1,
                    scope_entity.2,
                    scope_entity.3,
                    hi.4,
                    hi.5,
                ),
        )?;
        let spellings = self.transaction().open_table(ENTITY_MENTIONS_TABLE)?;
        let subject_postings = self
            .transaction()
            .open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)?;
        let citations = self
            .transaction()
            .open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
        while let Some(entry) = work.next(ReverseReadStage::Mention, &mut cursor) {
            let posting = entry?.0.value();
            let spelling_key = mention_key_of_by_memory(posting);
            if !work.probe(ReverseReadStage::Mention) {
                break;
            }
            let Some(spelling) = spellings.get(spelling_key)?.map(|row| row.value()) else {
                continue;
            };
            if spelling.key() != spelling_key
                || spelling.subject() != source.subject()
                || spelling.first_seen_at() > as_of
            {
                continue;
            }
            if !work.probe(ReverseReadStage::Mention) {
                break;
            }
            if subject_postings.get(spelling.by_subject_key())?.is_none() {
                continue;
            }
            let citation_key = citation_key_of_by_memory(posting);
            if !work.probe(ReverseReadStage::Mention) {
                break;
            }
            let Some(citation) = citations.get(citation_key)?.map(|row| row.value()) else {
                continue;
            };
            if citation.key() != citation_key
                || citation.is_archived()
                || citation.recorded_at_unix_nanos() > as_of
                || citation.session().raw() != source.session_id
            {
                continue;
            }
            let Ok(aad) = citation.aad(&spelling) else {
                continue;
            };
            if !work.probe(ReverseReadStage::Mention) {
                break;
            }
            if self
                .policy
                .keys
                .open_mention(spelling.subject(), &spelling.aad(), spelling.sealed())
                .is_err()
            {
                continue;
            }
            if !work.probe(ReverseReadStage::Mention) {
                break;
            }
            if self
                .policy
                .keys
                .open_mention(spelling.subject(), &aad, citation.sealed_attributes())
                .is_ok()
            {
                return Ok(Some(posting));
            }
        }
        Ok(None)
    }

    pub fn opens_relation(
        &self,
        id: RelationId,
        row: &brain_metadata::tables::relation::RelationMetadata,
    ) -> bool {
        brain_metadata::tables::relation::relation_properties(
            self.policy.keys,
            self.scope(),
            id,
            row,
        )
        .is_ok()
    }

    pub fn source_text_reader(&self) -> Result<TextReader<'a>, ResidentSpaceRecordsError> {
        Ok(TextReader::open(
            self.transaction(),
            Some(self.policy.keys),
            self.scope(),
        )?)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReverseReadStage {
    SelectPosting,
    Fact,
    Relation,
    Mention,
    Evidence,
}

pub struct ReverseReadWork<'a> {
    deadline: &'a QueryDeadline,
    remaining: ReverseWorkBudget,
    stop: Option<(
        ReverseReadStage,
        brain_protocol::ops::memory::RecallTraceStop,
    )>,
}

impl<'a> ReverseReadWork<'a> {
    pub fn new(deadline: &'a QueryDeadline, remaining: ReverseWorkBudget) -> Self {
        Self {
            deadline,
            remaining,
            stop: None,
        }
    }

    fn can_probe(&mut self, stage: ReverseReadStage) -> bool {
        use brain_protocol::ops::memory::RecallTraceStop;
        let reason = match self.deadline.check() {
            Err(QueryInterrupted::Deadline(_)) => Some(RecallTraceStop::Deadline),
            Err(QueryInterrupted::Cancelled) => Some(RecallTraceStop::Cancelled),
            Ok(()) if self.remaining.probes() == 0 => Some(RecallTraceStop::WorkLimit),
            Ok(()) => None,
        };
        if let Some(reason) = reason {
            self.stop.get_or_insert((stage, reason));
        }
        self.stop.is_none()
    }

    pub fn probe(&mut self, stage: ReverseReadStage) -> bool {
        self.can_probe(stage) && self.remaining.charge_probe()
    }

    pub fn next<I: Iterator>(
        &mut self,
        stage: ReverseReadStage,
        cursor: &mut I,
    ) -> Option<I::Item> {
        if !self.can_probe(stage) {
            return None;
        }
        let entry = cursor.next()?;
        let charged = self.remaining.charge_probe();
        debug_assert!(charged);
        Some(entry)
    }

    pub fn candidate(&mut self) -> bool {
        use brain_protocol::ops::memory::RecallTraceStop;
        if !self.can_probe(ReverseReadStage::Evidence) {
            return false;
        }
        if !self.remaining.charge_candidate() {
            self.stop
                .get_or_insert((ReverseReadStage::Evidence, RecallTraceStop::CandidateLimit));
            return false;
        }
        true
    }

    pub fn remaining(&self) -> ReverseWorkBudget {
        self.remaining
    }

    pub fn first_stop(
        &self,
    ) -> Option<(
        ReverseReadStage,
        brain_protocol::ops::memory::RecallTraceStop,
    )> {
        self.stop
    }
}

/// Entries in `table`; a table this generation never wrote holds none.
fn table_len<K: redb::Key + 'static, V: redb::Value + 'static>(
    table: Result<redb::ReadOnlyTable<K, V>, redb::TableError>,
) -> Result<u64, ResidentSpaceRecordsError> {
    match table {
        Ok(table) => Ok(table.len()?),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(0),
        Err(error) => Err(error.into()),
    }
}

/// One exact-generation snapshot for memory lifecycle and incident edge reads.
pub struct ResidentMemorySnapshot<'a> {
    owner: &'a ResidentSpaceUse,
    txn: &'a redb::ReadTransaction,
    memories: redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
    anchor: MemoryId,
    anchor_lifecycle: ResidentMemoryLifecycle,
}

impl ResidentMemorySnapshot<'_> {
    pub fn anchor_lifecycle(&self) -> ResidentMemoryLifecycle {
        self.anchor_lifecycle
    }

    pub fn lifecycle(
        &self,
        id: MemoryId,
    ) -> Result<ResidentMemoryLifecycle, ResidentSpaceRecordsError> {
        self.owner.memory_lifecycle_from(&self.memories, id)
    }

    pub fn visit_live_incident_edges<E>(
        &self,
        map_error: impl Fn(ResidentSpaceRecordsError) -> E,
        checkpoint: impl FnMut() -> Result<(), E>,
        mut visit: impl FnMut(MemoryId, EdgeKind, MemoryId),
    ) -> Result<(), E> {
        if self.anchor_lifecycle != ResidentMemoryLifecycle::Active {
            return Ok(());
        }
        let id = self.anchor;
        visit_memory_incident_edges(
            self.txn,
            id,
            |error| map_error(error.into()),
            checkpoint,
            |incoming, kind, peer, _| {
                let row = self
                    .owner
                    .read_edge_peer(&self.memories, peer)
                    .map_err(&map_error)?;
                if row.is_active() && !(incoming && peer == id) {
                    let (source, target) = if incoming { (peer, id) } else { (id, peer) };
                    visit(source, kind, target);
                }
                Ok(())
            },
        )
    }
}

/// One synced ENCODE of a run [`ResidentSpaceUse::commit_stamped_encodes`]
/// applies: its LSN, payload, the keys it is sealed under and the schema
/// generation it was staged against.
pub struct StampedEncode<'a> {
    pub lsn: Lsn,
    pub payload: &'a SpaceEncodePayload,
    pub keys: &'a dyn SubjectDataKeys,
    pub generation: SchemaGenerationId,
}

impl ResidentSpaceUse {
    fn committed<T, E>(&self, body: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        let basis = facet_snapshot::commit_basis(&self.records.db, &self.records.planning);
        let result = body();
        self.publish_counts(None, basis);
        result
    }

    fn committed_with_lexical_credit<T>(
        &self,
        serving: Option<&Arc<TermSummary>>,
        body: impl FnOnce() -> Result<(T, u64), ResidentSpaceRecordsError>,
    ) -> Result<T, ResidentSpaceRecordsError> {
        let basis = facet_snapshot::commit_basis(&self.records.db, &self.records.planning);
        let result = body();
        let credit = result
            .as_ref()
            .ok()
            .and_then(|(_, filed)| serving.map(|summary| (summary, *filed)));
        self.publish_counts(credit, basis);
        result.map(|(value, _)| value)
    }

    /// Refresh the published counts on the worker that attempted the commit.
    fn publish_counts(
        &self,
        credit: Option<(&Arc<TermSummary>, u64)>,
        basis: Result<Option<StoreRead>, ResidentSpaceRecordsError>,
    ) {
        refresh_planning_inner(
            &self.records.db,
            self.identity(),
            self.records.namespace,
            &self.records.planning,
            credit,
            basis,
        );
    }

    pub fn discard_term_summary(&self, reason: &'static str) {
        self.records.planning.discard(reason);
    }

    pub fn term_summary_wanted(&self) -> bool {
        self.records.planning.wants_build()
    }

    fn check_search_row(
        &self,
        id: MemoryId,
        row: &MemoryMetadata,
    ) -> Result<(), ResidentSpaceRecordsError> {
        if row.memory_id() != id {
            return Err(ResidentSpaceRecordsError::MemoryKeyMismatch);
        }
        if id.namespace() != self.records.namespace
            || row.namespace() != self.records.namespace
            || row.space_id() != self.identity().space()
        {
            return Err(ResidentSpaceRecordsError::MemoryOwnerMismatch);
        }
        Ok(())
    }

    /// Share the same counted ownership with a blocking job.
    pub fn share_for_blocking(&self) -> Self {
        Self {
            records: Arc::clone(&self.records),
            permit: Arc::clone(&self.permit),
            statement_changes: self.statement_changes.clone(),
        }
    }

    /// Share this write permit with a job that projects the statements it commits.
    #[must_use]
    pub fn projecting_statement_changes(&self, changes: Arc<Mutex<Vec<StatementId>>>) -> Self {
        Self {
            statement_changes: Some(changes),
            ..self.share_for_blocking()
        }
    }

    fn statement_write_txn(&self) -> Result<StatementWriteTransaction, ResidentSpaceRecordsError> {
        let txn = self
            .records
            .db
            .statement_write_txn()
            .map_err(MetadataDbError::from)?;
        Ok(match &self.statement_changes {
            Some(changes) => txn.record_statement_changes(Arc::clone(changes)),
            None => txn,
        })
    }

    fn generation_write_txn(
        &self,
        lsn: Lsn,
        keys: &dyn SubjectDataKeys,
    ) -> Result<StatementWriteTransaction, ResidentSpaceRecordsError> {
        let txn = ProcessLexicalAnalyzer::begin_records_write(
            &self.records.db,
            RowScope::new(self.records.namespace, self.identity().space()),
            lsn,
            keys,
        )?;
        Ok(match &self.statement_changes {
            Some(changes) => txn.record_statement_changes(Arc::clone(changes)),
            None => txn,
        })
    }

    /// Statistics of the admitted generation, read in one snapshot.
    pub fn stats(&self) -> Result<SpaceStats, ResidentSpaceRecordsError> {
        RecordsPhaseSnapshot::read(self, std::convert::identity, |snapshot| snapshot.stats())
    }

    /// Hold one read transaction on the admitted generation for the phase.
    pub fn with_phase_snapshot<T, E>(
        &self,
        map_error: impl FnOnce(ResidentSpaceRecordsError) -> E,
        read: impl FnOnce(&RecordsPhaseSnapshot<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        RecordsPhaseSnapshot::read(self, map_error, read)
    }

    /// Open the read transaction a query holds across all of its phases.
    pub fn pin_snapshot(&self) -> Result<PinnedRecordsSnapshot, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        Ok(PinnedRecordsSnapshot {
            txn,
            identity: self.identity(),
            namespace: self.records.namespace,
        })
    }

    pub fn recall_read<'a>(
        &self,
        snapshot: &RecordsPhaseSnapshot<'a>,
        policy: RecallReadPolicy<'a>,
    ) -> Result<ResidentRecallRead<'a>, ResidentSpaceRecordsError> {
        if snapshot.identity != self.identity() {
            return Err(ResidentSpaceRecordsError::RecallSnapshotMismatch);
        }
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        ResidentRecallRead::open(snapshot.txn, scope, policy)
    }

    /// Hold one read transaction of this generation's rows, scoped to the
    /// generation's own namespace and space.
    pub fn with_scoped_snapshot<T, E>(
        &self,
        map_error: impl FnOnce(ResidentSpaceRecordsError) -> E,
        read: impl FnOnce(&redb::ReadTransaction, RowScope) -> Result<T, E>,
    ) -> Result<T, E> {
        let txn = self
            .records
            .db
            .read_txn()
            .map_err(|error| map_error(MetadataDbError::from(error).into()))?;
        read(
            &txn,
            RowScope::new(self.records.namespace, self.identity().space()),
        )
    }

    /// Run `read` over this generation's held segment handles, revalidated
    /// once for the call. Frames decode at most once per call while their rows
    /// fit `cache_budget_bytes`. Concurrent calls on one resident take turns.
    /// The counters are returned even when `read` fails.
    pub fn with_frame_reader<T, E>(
        &self,
        rtxn: &redb::ReadTransaction,
        cache_budget_bytes: usize,
        read: impl FnOnce(&mut GenerationFrameReader<'_, '_>) -> Result<T, E>,
    ) -> (Result<T, E>, FrameReadWork) {
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        self.records
            .frames
            .with_reader(rtxn, scope, cache_budget_bytes, read)
    }

    /// [`Self::with_frame_reader`] for a read that must end by `until`: it waits for the
    /// held segment handles only until then, and answers `None` without running `read`
    /// when another reader still holds them.
    pub fn with_frame_reader_until<T, E>(
        &self,
        rtxn: &redb::ReadTransaction,
        cache_budget_bytes: usize,
        until: Instant,
        read: impl FnOnce(&mut GenerationFrameReader<'_, '_>) -> Result<T, E>,
    ) -> Option<(Result<T, E>, FrameReadWork)> {
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        self.records
            .frames
            .with_reader_until(until, rtxn, scope, cache_budget_bytes, read)
    }

    /// The generation's memory-embedding appender, held while the
    /// generation is resident.
    pub fn memory_frames(&self) -> &MemoryFrameSink {
        &self.records.memory_frames
    }

    /// The generation's vector frame directory, for readers that open
    /// segments themselves.
    pub fn frame_paths(&self) -> Result<SpacePaths, ResidentSpaceRecordsError> {
        Ok(self
            .records
            .pin
            .generation()
            .frame_paths()
            .map_err(SpaceRecordsError::from)?)
    }

    pub fn with_memory_snapshot<T, E>(
        &self,
        anchor: MemoryId,
        map_error: impl Fn(ResidentSpaceRecordsError) -> E,
        read: impl FnOnce(ResidentMemorySnapshot<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        let txn = self
            .records
            .db
            .read_txn()
            .map_err(|error| map_error(MetadataDbError::from(error).into()))?;
        let memories = txn
            .open_table(MEMORIES_TABLE)
            .map_err(|error| map_error(error.into()))?;
        let anchor_lifecycle = self
            .memory_lifecycle_from(&memories, anchor)
            .map_err(map_error)?;
        read(ResidentMemorySnapshot {
            owner: self,
            txn: &txn,
            memories,
            anchor,
            anchor_lifecycle,
        })
    }

    /// Resolve the identifier for an already reserved shard slot against
    /// this generation's occupancy and version. This check writes no state.
    pub fn memory_id_for_slot(
        &self,
        slot: SlotIndex,
    ) -> Result<MemoryId, ResidentSpaceRecordsError> {
        if slot > MAX_SLOT_INDEX {
            return Err(ResidentSpaceRecordsError::SlotOutOfRange { slot });
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let namespace = self.records.namespace;
        let version = version_for_next_occupant(&txn, namespace, slot)?;
        if version == 0 {
            return Err(ResidentSpaceRecordsError::ZeroSlotVersion { slot });
        }
        Ok(MemoryId::pack(namespace.raw(), slot, version))
    }

    /// Look up the request in this generation's receipt table.
    pub fn encode_receipt(
        &self,
        request_id: RequestId,
    ) -> Result<Option<SpaceEncodeReceipt>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        Ok(read_space_encode_receipt(
            &txn,
            self.identity(),
            self.records.namespace,
            request_id,
        )?)
    }

    /// Look up the request's committed ENCODE together with the stages it
    /// queued that are still outstanding, both from one snapshot.
    pub fn encode_replay(
        &self,
        request_id: RequestId,
    ) -> Result<Option<SpaceEncodeReplay>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let Some(receipt) =
            read_space_encode_receipt(&txn, self.identity(), self.records.namespace, request_id)?
        else {
            return Ok(None);
        };
        SpaceEncodeReplay::read(&txn, receipt)
            .map(Some)
            .map_err(|error| SpaceDerivationError::Settlement(error).into())
    }

    /// Look up the request in this generation's claim receipt table.
    pub fn claim_receipt(
        &self,
        request_id: RequestId,
    ) -> Result<Option<SpaceClaimReceipt>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        Ok(read_space_claim_receipt(
            &txn,
            self.identity(),
            self.records.namespace,
            request_id,
        )?)
    }

    /// Refuses a claim that its generation would refuse at commit, and writes nothing; the
    /// returned receipt describes how the commit would end the claim in its cell.
    pub fn check_claim(
        &self,
        claim: &SpaceClaim,
        keys: &dyn SubjectDataKeys,
    ) -> Result<SpaceClaimReceipt, ResidentSpaceRecordsError> {
        let txn = self
            .records
            .db
            .statement_write_txn()
            .map_err(MetadataDbError::from)?;
        Ok(brain_metadata::apply_space_claim_in_txn(&txn, claim, Lsn(1), keys)?.into_receipt())
    }

    /// Apply a synced standalone claim in one write transaction of the held generation.
    /// The caller retains lifecycle custody through the commit.
    pub fn commit_claim(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        claim: &SpaceClaim,
        keys: &dyn SubjectDataKeys,
    ) -> Result<SpaceClaimReceipt, ResidentSpaceRecordsError> {
        self.committed(|| {
            let txn = self.owned_generation_write_txn(active, lsn, keys)?;
            let outcome = commit_space_claim(txn, claim, lsn, keys)?;
            Ok(outcome.into_receipt())
        })
    }

    /// Runs `check` in a write transaction of the held generation that is
    /// never committed, so a usage batch is checked and nothing is written.
    pub fn check_usage<T, E>(
        &self,
        map_error: impl FnOnce(ResidentSpaceRecordsError) -> E,
        check: impl FnOnce(&redb::WriteTransaction) -> Result<T, E>,
    ) -> Result<T, E> {
        let txn = self
            .records
            .db
            .write_txn()
            .map_err(|error| map_error(MetadataDbError::from(error).into()))?;
        check(&txn)
    }

    /// Hands `commit` the write transaction that counts a synced usage batch,
    /// once the generation is proven to still own `active`. `commit` commits
    /// it; dropping it writes nothing.
    pub fn commit_usage<T, E>(
        &self,
        active: SpacePlacement,
        map_error: impl FnOnce(ResidentSpaceRecordsError) -> E,
        commit: impl FnOnce(redb::WriteTransaction) -> Result<T, E>,
    ) -> Result<T, E> {
        self.committed(|| {
            let owned = self
                .records
                .db
                .write_txn()
                .map_err(|error| ResidentSpaceRecordsError::from(MetadataDbError::from(error)))
                .and_then(|txn| {
                    self.records
                        .pin
                        .require_encode_owner(
                            &self.records.db,
                            &txn,
                            self.records.namespace,
                            active,
                        )
                        .map_err(ResidentSpaceRecordsError::from)?;
                    Ok(txn)
                });
            commit(owned.map_err(map_error)?)
        })
    }

    /// Hands `commit` the generation's records and a write transaction of
    /// them, once the generation is proven to still own `active`. `commit`
    /// commits it; dropping it writes nothing.
    pub fn commit_with_records<T, E>(
        &self,
        active: SpacePlacement,
        map_error: impl FnOnce(ResidentSpaceRecordsError) -> E,
        commit: impl FnOnce(&MetadataDb, StatementWriteTransaction) -> Result<T, E>,
    ) -> Result<T, E> {
        self.committed(|| {
            let txn = self.owned_write_txn(active).map_err(map_error)?;
            commit(&self.records.db, txn)
        })
    }

    /// Answers what committing `edit` would answer, and writes nothing. An
    /// edit naming another generation or namespace is refused.
    pub fn check_edit(
        &self,
        edit: &SpaceEdit,
        keys: &dyn EntityKeys,
    ) -> Result<SpaceEditAnswer, ResidentSpaceRecordsError> {
        check_edit_in(
            &self.records.db,
            self.identity(),
            self.records.namespace,
            edit,
            keys,
        )
    }

    /// Applies a synced edit and its receipt at `lsn` in one write
    /// transaction of the held generation, once the generation is proven to
    /// still own `active`. A refusal commits nothing. The caller retains
    /// lifecycle custody through the commit.
    pub fn commit_edit(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        edit: &SpaceEdit,
        keys: &dyn EntityKeys,
    ) -> Result<SpaceEditCommit, ResidentSpaceRecordsError> {
        self.committed(|| {
            let txn = self.owned_generation_write_txn(active, lsn, keys)?;
            commit_edit_in(
                txn,
                self.identity(),
                self.records.namespace,
                edit,
                keys,
                lsn,
            )
        })
    }

    /// Seals the activation against the current placement and accepted write frontier.
    pub fn prepare_schema(
        &self,
        active: SpacePlacement,
        request: &SpaceSchemaRequest,
        limits: SchemaSnapshotLimits,
    ) -> Result<SpaceSchemaPreparation, ResidentSpaceRecordsError> {
        let origin = request.origin();
        require_schema_owner(
            self.identity(),
            self.records.namespace,
            origin.identity,
            origin.namespace,
        )?;
        let txn = self.owned_write_txn(active)?;
        let next = txn
            .open_table(NEXT_LSN_TABLE)?
            .get(())?
            .map_or(0, |row| row.value());
        let accepted_frontier = Lsn(next.saturating_sub(1));
        Ok(prepare_schema_activation(
            &txn,
            request,
            limits,
            accepted_frontier,
        )?)
    }

    /// Applies the synced activation, rebuild target and receipt in the active placement.
    pub fn commit_schema(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        record: &SpaceSchemaPayload,
        limits: SchemaSnapshotLimits,
    ) -> Result<SpaceSchemaOutcome, ResidentSpaceRecordsError> {
        self.committed(|| {
            require_schema_owner(
                self.identity(),
                self.records.namespace,
                record.identity(),
                record.local_namespace(),
            )?;
            let txn = self.owned_write_txn(active)?;
            Ok(apply_schema_activation(txn, record, lsn, limits)?)
        })
    }

    /// Up to `limit` usage rows of this space in ascending memory order,
    /// starting after `after`. A page shorter than `limit` is the last one.
    /// Reads at most `limit` rows; a limit outside the page bounds is refused.
    pub fn usage_rows(
        &self,
        after: Option<MemoryId>,
        limit: usize,
    ) -> Result<Vec<(MemoryId, SpaceMemoryUsage)>, ResidentSpaceRecordsError> {
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        usage_rows_in(&self.records.db, scope, after, limit)
    }

    fn owned_write_txn(
        &self,
        active: SpacePlacement,
    ) -> Result<StatementWriteTransaction, ResidentSpaceRecordsError> {
        let txn = self.statement_write_txn()?;
        self.records.pin.require_encode_owner(
            &self.records.db,
            &txn,
            self.records.namespace,
            active,
        )?;
        Ok(txn)
    }

    fn owned_generation_write_txn(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        keys: &dyn SubjectDataKeys,
    ) -> Result<StatementWriteTransaction, ResidentSpaceRecordsError> {
        let txn = self.generation_write_txn(lsn, keys)?;
        self.records.pin.require_encode_owner(
            &self.records.db,
            &txn,
            self.records.namespace,
            active,
        )?;
        Ok(txn)
    }

    /// Refuses a derivation its generation would refuse at commit, and writes
    /// nothing; the returned rows describe what the commit would write.
    pub fn check_derivation(
        &self,
        derivation: &SpaceDerivation,
        keys: &dyn EntityKeys,
    ) -> Result<SpaceDerivationApplied, ResidentSpaceRecordsError> {
        check_derivation_in(
            &self.records.db,
            self.identity(),
            self.records.namespace,
            derivation,
            keys,
        )
    }

    /// Prepares each member of a batch for one derivation record in one write
    /// transaction of this store that is never committed, against the rows
    /// the batch found: member `index` by `prepare(txn, index)`. Answers each
    /// member's derivation or refusal, in input order. A member naming another
    /// generation or namespace, a store fault, or an `Err` from `prepare` ends
    /// the batch.
    pub fn prepare_derivations<E>(
        &self,
        count: usize,
        prepare: impl FnMut(
            &StatementWriteTransaction,
            usize,
        ) -> Result<Result<SpaceDerivation, SpaceDerivationError>, E>,
    ) -> Result<Vec<Result<SpaceDerivation, SpaceDerivationError>>, E>
    where
        E: From<ResidentSpaceRecordsError>,
    {
        prepare_derivations_in(
            &self.records.db,
            self.identity(),
            self.records.namespace,
            count,
            prepare,
        )
    }

    /// Apply the members of a synced derivation record once each, in one
    /// write transaction of the held generation at the record's `lsn`. A
    /// member the apply refuses is left out and the rest commit without it
    /// ([`brain_metadata::commit_space_derivations_settling`]). Answers each
    /// member's outcome in order. The caller retains lifecycle custody through
    /// the commit.
    pub fn commit_derivations(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        derivations: &[SpaceDerivation],
        keys: &dyn EntityKeys,
    ) -> Result<Vec<MemberCommit>, ResidentSpaceRecordsError> {
        self.committed(|| {
            commit_derivations_in(
                || self.owned_generation_write_txn(active, lsn, keys),
                self.identity(),
                self.records.namespace,
                derivations,
                keys,
                lsn,
            )
        })
    }

    /// At most `limit` queued memories and their enqueue timestamps, in
    /// memory-id order.
    pub fn derivation_queue(
        &self,
        limit: usize,
    ) -> Result<Vec<(MemoryId, u64)>, ResidentSpaceRecordsError> {
        derivation_queue_in(&self.records.db, limit)
    }

    /// How many memories of this generation await derivation, read from table
    /// metadata without visiting queue rows.
    pub fn derivation_queue_len(&self) -> Result<u64, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        Self::derivation_queue_len_from(&txn)
    }

    pub fn derivation_queue_counts(&self) -> Result<(u64, u64), ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let queued = Self::derivation_queue_len_from(&txn)?;
        let catching_up = brain_metadata::extraction::queue::detection_catch_up_count(&txn)
            .map_err(SpaceDerivationError::from)?;
        Ok((queued, catching_up))
    }

    fn derivation_queue_len_from(
        txn: &redb::ReadTransaction,
    ) -> Result<u64, ResidentSpaceRecordsError> {
        match brain_metadata::extraction_queue_len(txn) {
            Ok(queued) => Ok(queued),
            Err(ExtractionQueueError::Table(redb::TableError::TableDoesNotExist(_))) => Ok(0),
            Err(error) => Err(SpaceDerivationError::from(error).into()),
        }
    }

    /// The number of statement lexical changes awaiting publication.
    pub fn pending_lexical_change_count(&self) -> Result<u64, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        brain_metadata::pending_lexical_change_count(&txn)
            .map_err(|error| SpaceDerivationError::Settlement(error).into())
    }

    /// Memories of this generation waiting for their embedding.
    pub fn memory_embed_queue_len(&self) -> Result<u64, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        brain_metadata::memory_embed_queue_len(&txn)
            .map_err(|error| ResidentSpaceRecordsError::MemoryVectors(Box::new(error)))
    }

    /// Look up a terminal transaction response in this exact records store.
    pub fn transaction_receipt(
        &self,
        transaction_id: TxnId,
    ) -> Result<Option<SpaceTxnReceipt>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        Ok(read_space_txn_receipt(
            &txn,
            self.identity(),
            transaction_id,
        )?)
    }

    /// Observe one stored MAC slot without loading or creating key material.
    pub fn content_hit_mac_present(
        &self,
        subject: Option<SubjectId>,
    ) -> Result<bool, ResidentSpaceRecordsError> {
        use brain_metadata::tables::fingerprint::{dedup_mac_key_row, DEDUP_MAC_KEYS_TABLE};
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = match txn.open_table(DEDUP_MAC_KEYS_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        let present = table
            .get(&dedup_mac_key_row(self.identity().space(), subject))?
            .is_some();
        Ok(present)
    }

    /// Bind a content hit while the generation's counted use and custody remain held.
    pub fn commit_content_hit(
        &self,
        active: SpacePlacement,
        request: &ContentHitRequest,
        has_active_schema: bool,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<Option<SpaceEncodeReplay>, ResidentSpaceRecordsError> {
        self.committed(|| {
            Ok(self.records.pin.commit_content_hit_with_keys(
                &self.records.db,
                self.records.namespace,
                active,
                request,
                has_active_schema,
                keys,
            )?)
        })
    }

    /// Apply a synced ENCODE using the held generation engine and descriptor.
    /// The caller retains lifecycle and exact key custody through the commit.
    pub fn commit_encode(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        payload: &SpaceEncodePayload,
        keys: &dyn SubjectDataKeys,
    ) -> Result<SpaceEncodeReceipt, ResidentSpaceRecordsError> {
        let serving = self.records.planning.serving();
        self.committed_with_lexical_credit(serving.as_ref(), || {
            let analyzer = ProcessLexicalAnalyzer::shared();
            let lexical = indexing(analyzer.as_ref(), keys, serving.as_deref());
            let txn = self.owned_generation_write_txn(active, lsn, keys)?;
            let receipt = self.records.pin.write_space_encode_stored(
                &self.records.db,
                &txn,
                self.records.namespace,
                lsn,
                payload,
                keys,
                Some(&lexical),
            )?;
            txn.commit().map_err(MetadataDbError::from)?;
            let filed = lexical.filed();
            Ok((receipt, filed))
        })
    }

    /// Apply fresh ENCODE under the observed schema. Its synced LSN is the
    /// admission point used by the historical rebuild cutoff.
    pub fn commit_stamped_encode(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        payload: &SpaceEncodePayload,
        keys: &dyn SubjectDataKeys,
        generation: SchemaGenerationId,
    ) -> Result<SpaceEncodeReceipt, ResidentSpaceRecordsError> {
        let serving = self.records.planning.serving();
        self.committed_with_lexical_credit(serving.as_ref(), || {
            let txn = self.owned_generation_write_txn(active, lsn, keys)?;
            {
                let generations = txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?;
                let current = generations.get(())?.map(|row| row.value().1);
                if current != Some(*generation.as_bytes()) {
                    return Err(SpaceRecordsError::SchemaGenerationMismatch.into());
                }
            }
            let analyzer = ProcessLexicalAnalyzer::shared();
            let lexical = indexing(analyzer.as_ref(), keys, serving.as_deref());
            let receipt = self.records.pin.write_space_encode_stored(
                &self.records.db,
                &txn,
                self.records.namespace,
                lsn,
                payload,
                keys,
                Some(&lexical),
            )?;
            txn.commit().map_err(MetadataDbError::from)?;
            let filed = lexical.filed();
            Ok((receipt, filed))
        })
    }

    /// Apply a run of fresh ENCODEs, in LSN order, in one metadata commit.
    /// Each is applied as [`Self::commit_stamped_encode`] would apply it
    /// alone; a refusal of any one commits none of them.
    pub fn commit_stamped_encodes(
        &self,
        active: SpacePlacement,
        run: &[StampedEncode<'_>],
    ) -> Result<Vec<SpaceEncodeReceipt>, ResidentSpaceRecordsError> {
        let Some(last) = run.last() else {
            return Ok(Vec::new());
        };
        let serving = self.records.planning.serving();
        self.committed_with_lexical_credit(serving.as_ref(), || {
            let txn = self.owned_generation_write_txn(active, last.lsn, last.keys)?;
            let current = txn
                .open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?
                .get(())?
                .map(|row| row.value().1);
            let analyzer = ProcessLexicalAnalyzer::shared();
            let mut receipts = Vec::with_capacity(run.len());
            let mut filed = 0u64;
            for encode in run {
                if current != Some(*encode.generation.as_bytes()) {
                    return Err(SpaceRecordsError::SchemaGenerationMismatch.into());
                }
                let lexical = indexing(analyzer.as_ref(), encode.keys, serving.as_deref());
                receipts.push(self.records.pin.write_space_encode_stored(
                    &self.records.db,
                    &txn,
                    self.records.namespace,
                    encode.lsn,
                    encode.payload,
                    encode.keys,
                    Some(&lexical),
                )?);
                filed = filed.saturating_add(lexical.filed());
            }
            txn.commit().map_err(MetadataDbError::from)?;
            Ok((receipts, filed))
        })
    }

    /// Apply a synced consolidation step in the held generation. Its memory,
    /// when its sources are still fresh, is written under `keys` with its text
    /// filed in the generation's postings; `keys` is `None` only when the
    /// memory's subject is erased from the generation, and the memory is then
    /// left out. The caller retains lifecycle and exact key custody through
    /// the commit.
    pub fn commit_consolidation(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        step: &SpaceConsolidation,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<ConsolidationCommitted, ResidentSpaceRecordsError> {
        let serving = self.records.planning.serving();
        self.committed_with_lexical_credit(serving.as_ref(), || {
            let analyzer = ProcessLexicalAnalyzer::shared();
            let txn = match keys {
                Some(keys) => self.generation_write_txn(lsn, keys)?,
                None => self.statement_write_txn()?,
            };
            let lexical = keys.map(|keys| indexing(analyzer.as_ref(), keys, serving.as_deref()));
            let outcome = self.records.pin.commit_space_consolidation(
                &self.records.db,
                txn,
                self.records.namespace,
                active,
                lsn,
                step,
                keys,
                lexical.as_ref(),
            )?;
            let filed = lexical.as_ref().map_or(0, LexicalIndexing::filed);
            Ok((outcome, filed))
        })
    }

    /// Apply the synced transaction, including schema-page requeues, in the
    /// records of the active exact placement.
    pub fn commit_transaction(
        &self,
        active: SpacePlacement,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<Vec<SpaceEncodeReceipt>, ResidentSpaceRecordsError> {
        let keys = keys.ok_or_else(|| {
            MetadataSinkError::ScopeMismatch("space transaction requires generation keys".into())
        })?;
        let serving = self.records.planning.serving();
        self.committed_with_lexical_credit(serving.as_ref(), || {
            let analyzer = ProcessLexicalAnalyzer::shared();
            let lexical = indexing(analyzer.as_ref(), keys, serving.as_deref());
            let txn = self.generation_write_txn(lsn, keys)?;
            let receipts = self.records.pin.commit_space_transaction_in(
                &self.records.db,
                txn,
                self.records.namespace,
                active,
                lsn,
                transaction,
                Some(keys),
                Some(&lexical),
            )?;
            let filed = lexical.filed();
            Ok((receipts, filed))
        })
    }

    /// Return owned active metadata, text and vector under this same counted
    /// generation and one snapshot. Keys must be this owner's live scoped
    /// source; no namespace-store key or path fallback is attempted.
    pub fn memory_content_get(
        &self,
        id: MemoryId,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Option<ResidentMemoryContent>, ResidentSpaceRecordsError> {
        if id.namespace() != self.records.namespace {
            return Ok(None);
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        let Some(row) = self.read_memory_from(&table, id)? else {
            return Ok(None);
        };
        let (text, vector) = self.payloads(&txn, &row, keys)?;
        Ok(Some((row, text, vector)))
    }

    /// Use the row's stored subject to acquire its key inside the same snapshot.
    pub fn inspect_memory<K: SubjectDataKeys>(
        &self,
        id: MemoryId,
        edge_limit: NonZeroUsize,
        keys: impl FnOnce(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    ) -> Result<Option<ResidentMemoryInspection>, ResidentSpaceRecordsError> {
        if id.namespace() != self.records.namespace {
            return Ok(None);
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        let Some(row) = self.read_memory_from(&table, id)? else {
            return Ok(None);
        };
        let keys = keys(row.subject())?;
        let (text, vector) = self.payloads(&txn, &row, &keys)?;
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        let artifact = ArtifactReader::open(&txn, Some(&keys), scope)?.bundle(id)?;
        let outgoing = list_memory_edges_from(&txn, id, None, edge_limit.get())?;
        let incoming = list_memory_edges_to(&txn, id, None, edge_limit.get())?;
        self.check_edge_owners(&table, &outgoing)?;
        self.check_edge_owners(&table, &incoming)?;
        Ok(Some(ResidentMemoryInspection {
            text: text.unwrap_or_default(),
            vector,
            artifact,
            outgoing,
            incoming,
        }))
    }

    fn check_edge_owners(
        &self,
        table: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        edges: &MemoryEdgePage,
    ) -> Result<(), ResidentSpaceRecordsError> {
        for (_, peer, _) in &edges.rows {
            self.read_edge_peer(table, *peer)?;
        }
        Ok(())
    }

    fn read_edge_peer(
        &self,
        table: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        peer: MemoryId,
    ) -> Result<MemoryMetadata, ResidentSpaceRecordsError> {
        match self.read_memory_row_from(table, peer) {
            Ok(None) | Err(ResidentSpaceRecordsError::MemoryKeyMismatch) => {
                Err(ResidentSpaceRecordsError::MemoryOwnerMismatch)
            }
            Ok(Some(row)) => Ok(row),
            Err(error) => Err(error),
        }
    }

    fn payloads(
        &self,
        txn: &redb::ReadTransaction,
        row: &MemoryMetadata,
        keys: &dyn SubjectDataKeys,
    ) -> Result<(Option<String>, Option<[f32; VECTOR_DIM]>), ResidentSpaceRecordsError> {
        let text = self.read_text(txn, row, keys)?;
        let (vector, _) = self.with_frame_reader(txn, 0, |reader| reader.read(row, keys));
        Ok((text, vector?))
    }

    fn read_text(
        &self,
        txn: &redb::ReadTransaction,
        row: &MemoryMetadata,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Option<String>, ResidentSpaceRecordsError> {
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        let text = TextReader::open(txn, Some(keys), scope)?.get_string_of_row(row)?;
        if text.as_ref().map_or(0, String::len) != row.text_size as usize {
            return Err(MemoryPayloadError::Unreadable.into());
        }
        Ok(text)
    }

    /// Read active metadata only from this counted generation. A foreign
    /// encoded namespace is absent without opening a transaction or its ID.
    pub fn memory_get(
        &self,
        id: MemoryId,
    ) -> Result<Option<MemoryMetadata>, ResidentSpaceRecordsError> {
        if id.namespace() != self.records.namespace {
            return Ok(None);
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        self.read_memory_from(&table, id)
    }

    /// Read the lifecycle state of a memory without exposing another space's row.
    pub fn memory_lifecycle(
        &self,
        id: MemoryId,
    ) -> Result<ResidentMemoryLifecycle, ResidentSpaceRecordsError> {
        if id.namespace() != self.records.namespace {
            return Ok(ResidentMemoryLifecycle::Missing);
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        self.memory_lifecycle_from(&table, id)
    }

    fn memory_lifecycle_from(
        &self,
        table: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        id: MemoryId,
    ) -> Result<ResidentMemoryLifecycle, ResidentSpaceRecordsError> {
        let Some(row) = self.read_memory_row_from(table, id)? else {
            return Ok(ResidentMemoryLifecycle::Missing);
        };
        Ok(
            if row.flags & brain_metadata::tables::memory::flags::HARD_FORGOTTEN != 0 {
                ResidentMemoryLifecycle::HardForgotten
            } else if row.is_active() {
                ResidentMemoryLifecycle::Active
            } else {
                ResidentMemoryLifecycle::SoftForgotten
            },
        )
    }

    /// Read a canonical edge only when both active endpoints belong to this
    /// exact generation. Missing and foreign IDs remain indistinguishable.
    pub fn memory_edge_exists(
        &self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
    ) -> Result<bool, ResidentSpaceRecordsError> {
        if source.namespace() != self.records.namespace
            || target.namespace() != self.records.namespace
        {
            return Ok(false);
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let memories = txn.open_table(MEMORIES_TABLE)?;
        if self.read_memory_from(&memories, source)?.is_none()
            || self.read_memory_from(&memories, target)?.is_none()
        {
            return Ok(false);
        }
        let edges = txn.open_table(EDGES_TABLE)?;
        let key = EdgeKey {
            from: NodeRef::Memory(source),
            kind: EdgeKindRef::Builtin(kind),
            to: NodeRef::Memory(target),
            disambiguator: brain_metadata::tables::edge::zero_disambiguator(),
        }
        .encode();
        let exists = edges.get(key.as_slice())?.is_some();
        Ok(exists)
    }

    /// Read bounded outgoing and incoming edge pages from one generation
    /// snapshot. The page total counts candidates before inactive peers are
    /// removed, so callers can detect an incomplete active-edge result.
    pub fn memory_edges(
        &self,
        id: MemoryId,
        limit: usize,
    ) -> Result<Option<(MemoryEdgePage, MemoryEdgePage)>, ResidentSpaceRecordsError> {
        if limit == 0 {
            return Err(ResidentSpaceRecordsError::ZeroMemoryEdgeLimit);
        }
        if id.namespace() != self.records.namespace {
            return Ok(None);
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let memories = txn.open_table(MEMORIES_TABLE)?;
        if self.read_memory_from(&memories, id)?.is_none() {
            return Ok(None);
        }
        let mut outgoing = list_memory_edges_from(&txn, id, None, limit)?;
        let mut incoming = list_memory_edges_to(&txn, id, None, limit)?;
        self.check_edge_owners(&memories, &outgoing)?;
        self.check_edge_owners(&memories, &incoming)?;
        self.retain_active_edge_peers(&memories, &mut outgoing)?;
        self.retain_active_edge_peers(&memories, &mut incoming)?;
        Ok(Some((outgoing, incoming)))
    }

    fn retain_active_edge_peers(
        &self,
        memories: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        page: &mut MemoryEdgePage,
    ) -> Result<(), ResidentSpaceRecordsError> {
        let mut active = Vec::with_capacity(page.rows.len());
        for (kind, peer, data) in std::mem::take(&mut page.rows) {
            if self.read_memory_from(memories, peer)?.is_some() {
                active.push((kind, peer, data));
            }
        }
        page.rows = active;
        Ok(())
    }

    /// The query plan/configuration supplies the ceiling. Check it before
    /// transaction admission or result allocation; preserve order and duplicates
    /// in one metadata snapshot, with no raw MVCC or file guard in the result.
    pub fn memory_hydrate(
        &self,
        ids: &[MemoryId],
        budget: NonZeroUsize,
    ) -> Result<Vec<Option<MemoryMetadata>>, ResidentSpaceRecordsError> {
        if ids.len() > budget.get() {
            return Err(ResidentSpaceRecordsError::MemoryBatchLimit {
                requested: ids.len(),
                budget,
            });
        }
        if ids
            .iter()
            .all(|id| id.namespace() != self.records.namespace)
        {
            return Ok((0..ids.len()).map(|_| None).collect());
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        let mut rows = Vec::with_capacity(ids.len());
        for id in ids {
            rows.push(self.read_memory_from(&table, *id)?);
        }
        Ok(rows)
    }

    fn read_memory_from(
        &self,
        table: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        id: MemoryId,
    ) -> Result<Option<MemoryMetadata>, ResidentSpaceRecordsError> {
        Ok(self
            .read_memory_row_from(table, id)?
            .filter(MemoryMetadata::is_active))
    }

    fn read_memory_row_from(
        &self,
        table: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        id: MemoryId,
    ) -> Result<Option<MemoryMetadata>, ResidentSpaceRecordsError> {
        if id.namespace() != self.records.namespace {
            return Ok(None);
        }
        let row = match table.get(id.to_be_bytes())? {
            Some(value) => value.value(),
            None => return Ok(None),
        };
        if row.memory_id_bytes != id.to_be_bytes() {
            return Err(ResidentSpaceRecordsError::MemoryKeyMismatch);
        }
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        if row.namespace_id != scope.namespace_id || row.space_id_bytes != scope.space_id_bytes {
            return Err(ResidentSpaceRecordsError::MemoryOwnerMismatch);
        }
        Ok(Some(row))
    }

    /// Hydrate an immutable provisioning decision under this exact counted
    /// resident generation. Caller keeps its placement and key leases current.
    pub fn read_active_creation(
        &self,
        active: ActiveSpaceProvision,
    ) -> Result<(bool, SpaceMetadata), ResidentSpaceRecordsError> {
        let (receipt, row) = self.records.pin.read_active_creation(
            &self.records.db,
            self.records.namespace,
            active.placement(),
        )?;
        let created = match active.request() {
            ActiveSpaceRequest::OriginalRequest | ActiveSpaceRequest::ReplayedRequest => {
                receipt.created()
            }
            ActiveSpaceRequest::ExistingSpace => false,
        };
        Ok((created, row))
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.permit.identity()
    }

    /// Owns all redb guards locally; the result cannot retain an MVCC/file guard.
    pub fn registry_read(&self) -> Result<Option<SpaceMetadata>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        Ok(registry::space_get(
            &txn,
            self.records.namespace.raw(),
            *self.identity().space().0.as_bytes(),
        )?)
    }

    /// Oldest age-index stamp eligible for cleanup in this generation.
    pub fn oldest_history_stamp(&self) -> Result<Option<u64>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        Ok(PublishedSpaceRecords::oldest_history_stamp(&txn, scope)?)
    }

    /// The oldest tombstone instant in this generation's space.
    pub fn oldest_tombstone(&self) -> Result<Option<u64>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        Ok(brain_metadata::space_stats::oldest_tombstone(&txn, scope)?)
    }
}

/// A counted reader of one published generation: the shared records and one
/// read permit. Clones share that one permit, which drops with the last clone.
/// Every read runs on its own MVCC snapshot and never waits on the writer.
/// It exposes no write.
pub struct ResidentSpaceRead {
    resident: ResidentSpaceUse,
}

impl Clone for ResidentSpaceRead {
    fn clone(&self) -> Self {
        Self {
            resident: self.resident.share_for_blocking(),
        }
    }
}

impl ResidentSpaceRead {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.resident.identity()
    }

    /// The namespace and space this generation's rows belong to.
    #[must_use]
    pub fn scope(&self) -> RowScope {
        RowScope::new(self.resident.records.namespace, self.identity().space())
    }

    pub fn pin_snapshot(&self) -> Result<PinnedRecordsSnapshot, ResidentSpaceRecordsError> {
        self.resident.pin_snapshot()
    }

    /// Pin the admitted records transaction, generation, and its read keys.
    pub fn open_recall_snapshot<K>(
        &self,
        keys: Arc<K>,
    ) -> Result<RecallSnapshot<K>, ResidentSpaceRecordsError> {
        Ok(RecallSnapshot {
            records: self.pin_snapshot()?,
            _generation: self.resident.share_for_blocking(),
            keys,
        })
    }

    pub fn recall_read<'a>(
        &self,
        snapshot: &RecordsPhaseSnapshot<'a>,
        policy: RecallReadPolicy<'a>,
    ) -> Result<ResidentRecallRead<'a>, ResidentSpaceRecordsError> {
        self.resident.recall_read(snapshot, policy)
    }

    /// Read the control row on a blocking worker under this generation's read permit.
    pub fn stats_readiness(&self) -> Result<StatsReconcile, ResidentSpaceRecordsError> {
        let records = &self.resident.records;
        require_stats_generation(&records.admission)?;
        records
            .pin
            .reconcile_space_stats(&records.db, records.namespace)
            .map_err(ResidentSpaceRecordsError::StatsReadiness)
    }

    /// Run the snapshot scan on a blocking worker holding this counted reader.
    pub fn run_stats_rebuild_scan(
        &self,
        scan: StatsRebuildScan,
        file: File,
        grant: CacheGrant,
    ) -> Result<(), StatsRebuildError> {
        let records = &self.resident.records;
        require_stats_generation(&records.admission)?;
        scan.run(&records.pin, &records.db, file, grant)
    }

    pub fn planning_stats(&self, cue: &str) -> Result<SpaceStats, ResidentSpaceRecordsError> {
        Ok(self
            .resident
            .records
            .planning
            .stats(cue, &postings::ProcessLexicalAnalyzer)?)
    }

    pub fn planning_counts(&self) -> PlanningCounts {
        self.resident.records.planning.counts()
    }

    pub fn predicate_matches(&self, predicate: FacetPredicate) -> crate::query::PredicateMatches {
        self.resident.records.planning.predicate_matches(predicate)
    }

    /// The speaker key uses the same generation key and normalizer as the recall predicate.
    pub fn speaker_match_facet(&self, speaker: &str) -> Option<MatchFacet> {
        let normalized = brain_core::nodes::source_context::normalize_speaker_name(speaker);
        self.resident.records.planning.speaker_facet(&normalized)
    }

    pub fn term_summary_state(&self) -> TermSummaryState {
        self.resident.records.planning.state()
    }

    pub fn with_phase_snapshot<T, E>(
        &self,
        map_error: impl FnOnce(ResidentSpaceRecordsError) -> E,
        read: impl FnOnce(&RecordsPhaseSnapshot<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        self.resident.with_phase_snapshot(map_error, read)
    }

    /// One read transaction of this generation's rows, scoped to the
    /// generation's own namespace and space.
    pub fn with_scoped_snapshot<T, E>(
        &self,
        map_error: impl FnOnce(ResidentSpaceRecordsError) -> E,
        read: impl FnOnce(&redb::ReadTransaction, RowScope) -> Result<T, E>,
    ) -> Result<T, E> {
        self.resident.with_scoped_snapshot(map_error, read)
    }

    /// Read the source of an active row from the caller's scoped snapshot.
    pub fn memory_source_from(
        &self,
        txn: &redb::ReadTransaction,
        id: MemoryId,
        row: &MemoryMetadata,
        keys: &GenerationReadKeys,
    ) -> Result<ResidentMemorySource, ResidentSpaceRecordsError> {
        self.resident.check_search_row(id, row)?;
        if !row.is_active() || keys.identity() != self.identity() {
            return Err(MemoryPayloadError::Unreadable.into());
        }
        let key = keys.payload_key(row.subject())?;
        let text = self
            .resident
            .read_text(txn, row, key.as_ref())?
            .unwrap_or_default();
        let source = row.open_source_context(Some(key.as_ref()), &text)?;
        Ok((text, source, row.ingested_at))
    }

    /// Run `read` over the generation's held segment handles; see
    /// [`ResidentSpaceUse::with_frame_reader`].
    pub fn with_frame_reader<T, E>(
        &self,
        rtxn: &redb::ReadTransaction,
        cache_budget_bytes: usize,
        read: impl FnOnce(&mut GenerationFrameReader<'_, '_>) -> Result<T, E>,
    ) -> (Result<T, E>, FrameReadWork) {
        self.resident
            .with_frame_reader(rtxn, cache_budget_bytes, read)
    }

    /// Run `read` over the generation's held segment handles if they are free by `until`;
    /// see [`ResidentSpaceRead::with_frame_reader_until`].
    pub fn with_frame_reader_until<T, E>(
        &self,
        rtxn: &redb::ReadTransaction,
        cache_budget_bytes: usize,
        until: Instant,
        read: impl FnOnce(&mut GenerationFrameReader<'_, '_>) -> Result<T, E>,
    ) -> Option<(Result<T, E>, FrameReadWork)> {
        self.resident
            .with_frame_reader_until(rtxn, cache_budget_bytes, until, read)
    }

    /// The generation's vector frame directory.
    pub fn frame_paths(&self) -> Result<SpacePaths, ResidentSpaceRecordsError> {
        self.resident.frame_paths()
    }

    /// The identity of the generation's records file, which a disk vector
    /// index binds to.
    #[must_use]
    pub fn records_file_identity(&self) -> GenerationFileIdentity {
        self.resident.records.pin.file_identity()
    }

    pub fn with_memory_snapshot<T, E>(
        &self,
        anchor: MemoryId,
        map_error: impl Fn(ResidentSpaceRecordsError) -> E,
        read: impl FnOnce(ResidentMemorySnapshot<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        self.resident.with_memory_snapshot(anchor, map_error, read)
    }

    pub fn memory_get(
        &self,
        id: MemoryId,
    ) -> Result<Option<MemoryMetadata>, ResidentSpaceRecordsError> {
        self.resident.memory_get(id)
    }

    pub fn memory_lifecycle(
        &self,
        id: MemoryId,
    ) -> Result<ResidentMemoryLifecycle, ResidentSpaceRecordsError> {
        self.resident.memory_lifecycle(id)
    }

    pub fn memory_hydrate(
        &self,
        ids: &[MemoryId],
        budget: NonZeroUsize,
    ) -> Result<Vec<Option<MemoryMetadata>>, ResidentSpaceRecordsError> {
        self.resident.memory_hydrate(ids, budget)
    }

    pub fn memory_content_get(
        &self,
        id: MemoryId,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Option<ResidentMemoryContent>, ResidentSpaceRecordsError> {
        self.resident.memory_content_get(id, keys)
    }

    pub fn inspect_memory<K: SubjectDataKeys>(
        &self,
        id: MemoryId,
        edge_limit: NonZeroUsize,
        keys: impl FnOnce(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    ) -> Result<Option<ResidentMemoryInspection>, ResidentSpaceRecordsError> {
        self.resident.inspect_memory(id, edge_limit, keys)
    }

    pub fn memory_edge_exists(
        &self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
    ) -> Result<bool, ResidentSpaceRecordsError> {
        self.resident.memory_edge_exists(source, kind, target)
    }

    pub fn memory_edges(
        &self,
        id: MemoryId,
        limit: usize,
    ) -> Result<Option<(MemoryEdgePage, MemoryEdgePage)>, ResidentSpaceRecordsError> {
        self.resident.memory_edges(id, limit)
    }

    pub fn encode_receipt(
        &self,
        request_id: RequestId,
    ) -> Result<Option<SpaceEncodeReceipt>, ResidentSpaceRecordsError> {
        self.resident.encode_receipt(request_id)
    }

    pub fn encode_replay(
        &self,
        request_id: RequestId,
    ) -> Result<Option<SpaceEncodeReplay>, ResidentSpaceRecordsError> {
        self.resident.encode_replay(request_id)
    }

    pub fn claim_receipt(
        &self,
        request_id: RequestId,
    ) -> Result<Option<SpaceClaimReceipt>, ResidentSpaceRecordsError> {
        self.resident.claim_receipt(request_id)
    }

    pub fn transaction_receipt(
        &self,
        transaction_id: TxnId,
    ) -> Result<Option<SpaceTxnReceipt>, ResidentSpaceRecordsError> {
        self.resident.transaction_receipt(transaction_id)
    }

    pub fn content_hit_mac_present(
        &self,
        subject: Option<SubjectId>,
    ) -> Result<bool, ResidentSpaceRecordsError> {
        self.resident.content_hit_mac_present(subject)
    }

    pub fn derivation_queue(
        &self,
        limit: usize,
    ) -> Result<Vec<(MemoryId, u64)>, ResidentSpaceRecordsError> {
        self.resident.derivation_queue(limit)
    }

    pub fn derivation_queue_len(&self) -> Result<u64, ResidentSpaceRecordsError> {
        self.resident.derivation_queue_len()
    }

    pub fn derivation_queue_counts(&self) -> Result<(u64, u64), ResidentSpaceRecordsError> {
        self.resident.derivation_queue_counts()
    }

    pub fn memory_embed_queue_len(&self) -> Result<u64, ResidentSpaceRecordsError> {
        self.resident.memory_embed_queue_len()
    }

    /// The identifier an already reserved shard slot takes in this
    /// generation. Writes nothing.
    pub fn memory_id_for_slot(
        &self,
        slot: SlotIndex,
    ) -> Result<MemoryId, ResidentSpaceRecordsError> {
        self.resident.memory_id_for_slot(slot)
    }

    pub fn registry_read(&self) -> Result<Option<SpaceMetadata>, ResidentSpaceRecordsError> {
        self.resident.registry_read()
    }

    pub fn oldest_history_stamp(&self) -> Result<Option<u64>, ResidentSpaceRecordsError> {
        self.resident.oldest_history_stamp()
    }

    pub fn oldest_tombstone(&self) -> Result<Option<u64>, ResidentSpaceRecordsError> {
        self.resident.oldest_tombstone()
    }

    pub fn read_active_creation(
        &self,
        active: ActiveSpaceProvision,
    ) -> Result<(bool, SpaceMetadata), ResidentSpaceRecordsError> {
        self.resident.read_active_creation(active)
    }

    pub fn execute_exact_recall<K: SubjectDataKeys>(
        &self,
        plan: &crate::query::ExactRecallPlan,
        deadline: super::QueryDeadline,
        inputs: ExactRecallInputs<'_>,
        accepts: impl Fn(&MemoryMetadata) -> bool,
        keys: impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        capture_trace: bool,
    ) -> Result<ExactRecallOutput, super::QueryExecutionError> {
        self.resident
            .execute_exact_recall(plan, deadline, inputs, accepts, keys, capture_trace)
    }
}

/// The generation's single writer: the shared records and the one write
/// permit. Move-only; readers proceed beside it on their own snapshots.
/// Commit entry points refresh the planning counts on their blocking worker.
/// Dropping the writer releases its permit without store work.
/// Stats rebuild writes only stats and derived banks that planning counts do not read.
pub struct ResidentSpaceWrite {
    resident: ResidentSpaceUse,
}

impl ResidentSpaceWrite {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.resident.identity()
    }

    /// Repair membership before this generation offers its published view.
    pub fn reconcile_disk_ivf<E: std::error::Error + 'static>(
        &self,
        store: &brain_storage::vector_index::VectorIndexStore,
        open_chunk: impl FnMut(
            brain_storage::vector_index::ChunkPointer,
            brain_storage::vector_index::SealedChunk<'_>,
        ) -> Result<Vec<(MemoryId, u32)>, E>,
    ) -> Result<brain_metadata::memory_ivf::Reconciled, brain_metadata::memory_ivf::MemoryIvfError<E>>
    {
        brain_metadata::memory_ivf::reconcile_at_load(store, &self.resident.records.db, open_chunk)
    }

    /// Publish a disk IVF manifest, then commit its placements and applied
    /// sequence to the generation's records in one transaction.
    ///
    /// # Errors
    /// See [`brain_metadata::memory_ivf::publish_with_membership`]: after a
    /// published manifest whose membership commit failed, the next load
    /// reconciles.
    pub fn publish_disk_ivf(
        &self,
        store: &mut brain_storage::vector_index::VectorIndexStore,
        manifest: brain_storage::vector_index::Manifest,
        commit: &brain_metadata::tables::memory_ivf_list::PlacementCommit,
        erasure_epoch: u64,
    ) -> Result<
        brain_metadata::tables::memory_ivf_list::CommittedPlacements,
        brain_metadata::memory_ivf::MemoryIvfError,
    > {
        brain_metadata::memory_ivf::publish_with_membership(
            store,
            manifest,
            &self.resident.records.db,
            commit,
            erasure_epoch,
        )
    }

    /// Pin the build snapshot under this generation's write permit.
    pub fn begin_term_summary_build(
        &self,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Option<TermSummaryBuildJob>, ResidentSpaceRecordsError> {
        let records = &self.resident.records;
        begin_term_summary_build_in(
            &records.db,
            self.identity(),
            &records.planning,
            keys,
            records.namespace.raw(),
        )
    }

    /// Install against counts read under the same write permit.
    pub fn install_term_summary(
        &self,
        finished: FinishedTermSummary,
    ) -> Result<TermSummaryInstall, ResidentSpaceRecordsError> {
        let records = &self.resident.records;
        install_term_summary_in(
            &records.db,
            self.identity(),
            records.namespace,
            &records.planning,
            finished,
        )
    }

    pub fn abandon_term_summary(&self, ticket: BuildTicket) {
        self.resident.records.planning.abandon(ticket);
    }

    /// Start an attempt under the counted writer on a blocking worker.
    pub fn begin_stats_rebuild(
        &self,
        attempt: NonZeroU64,
    ) -> Result<StatsRebuildWriter, StatsRebuildError> {
        let records = &self.resident.records;
        require_stats_generation(&records.admission)?;
        records
            .pin
            .begin_stats_rebuild(&records.db, records.namespace, attempt)
    }

    /// Clear one batch. When this returns true, the candidate can start scanning.
    pub fn clear_stats_rebuild_batch(
        &self,
        candidate: &mut StatsRebuildWriter,
    ) -> Result<bool, StatsRebuildError> {
        let records = &self.resident.records;
        require_stats_generation(&records.admission)?;
        candidate.clear_batch(&records.pin, &records.db)
    }

    /// Import, catch up, or publish in one bounded continuation.
    pub fn advance_stats_rebuild(
        &self,
        candidate: &mut StatsRebuildWriter,
    ) -> Result<StatsRebuildProgress, StatsRebuildError> {
        let records = &self.resident.records;
        require_stats_generation(&records.admission)?;
        candidate.advance(&records.pin, &records.db)
    }

    /// The writer's full resident operations, held under its write permit.
    #[must_use]
    pub fn resident(&self) -> &ResidentSpaceUse {
        &self.resident
    }
}

impl ProcessLexicalAnalyzer {
    /// The process analyzer shared by native filings and generation term advances.
    pub fn shared() -> Arc<dyn LexicalAnalyzer> {
        static ANALYZER: OnceLock<Arc<dyn LexicalAnalyzer>> = OnceLock::new();
        Arc::clone(ANALYZER.get_or_init(|| Arc::new(Self)))
    }

    /// Start a live or replay records commit. A generation without a space
    /// payload ring has no lexical corpus until the first indexed ENCODE.
    pub fn begin_records_write(
        db: &MetadataDb,
        scope: RowScope,
        lsn: Lsn,
        keys: &dyn SubjectDataKeys,
    ) -> Result<StatementWriteTransaction, ResidentSpaceRecordsError> {
        if !keys.holds_space_payload_key()
            && brain_metadata::tables::lexical_postings::lexical_key_id(
                &*db.read_txn().map_err(MetadataDbError::from)?,
            )?
            .is_none()
        {
            return Ok(db.statement_write_txn().map_err(MetadataDbError::from)?);
        }
        Ok(db.statement_write_txn_with_generation_terms(scope, lsn, Self::shared(), keys)?)
    }
}

fn indexing<'a>(
    analyzer: &'a dyn LexicalAnalyzer,
    keys: &'a dyn SubjectDataKeys,
    serving: Option<&'a TermSummary>,
) -> LexicalIndexing<'a> {
    let lexical = LexicalIndexing::new(analyzer, keys);
    match serving {
        Some(summary) => lexical.with_term_summary(summary),
        None => lexical,
    }
}

#[cfg(test)]
thread_local! {
    static PLANNING_COUNT_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn planning_count_reads_on_this_thread() -> u64 {
    PLANNING_COUNT_READS.get()
}

fn read_planning_counts(
    db: &MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
) -> Result<PlanningCounts, ResidentSpaceRecordsError> {
    #[cfg(test)]
    PLANNING_COUNT_READS.set(PLANNING_COUNT_READS.get() + 1);
    let txn = db.read_txn().map_err(MetadataDbError::from)?;
    RecordsPhaseSnapshot {
        txn: &txn,
        identity,
        namespace,
    }
    .planning_counts()
}

#[cfg(test)]
fn refresh_planning(
    db: &MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    planning: &SpacePlanning,
    credit: Option<(&Arc<TermSummary>, u64)>,
) {
    refresh_planning_inner(db, identity, namespace, planning, credit, Ok(None));
}

fn refresh_planning_inner(
    db: &MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    planning: &SpacePlanning,
    credit: Option<(&Arc<TermSummary>, u64)>,
    basis: Result<Option<StoreRead>, ResidentSpaceRecordsError>,
) {
    if let Some((summary, filed)) = credit.filter(|(_, filed)| *filed > 0) {
        planning.credit_files(summary, filed);
    }
    #[cfg(test)]
    PLANNING_COUNT_READS.set(PLANNING_COUNT_READS.get() + 1);
    let refreshed = (|| {
        let txn = db.read_txn().map_err(MetadataDbError::from)?;
        let counts = RecordsPhaseSnapshot {
            txn: &txn,
            identity,
            namespace,
        }
        .planning_counts()?;
        facet_snapshot::refresh(
            basis,
            &txn,
            RowScope::new(namespace, identity.space()),
            planning,
        )?;
        Ok::<_, ResidentSpaceRecordsError>(counts)
    })();
    if refreshed.is_err() {
        planning.discard_facets();
    }
    planning.publish(refreshed);
}

/// A resumable scan with a pinned snapshot and its store lease.
pub struct TermSummaryBuildJob {
    build: TermSummaryBuild,
    ticket: BuildTicket,
    started: Instant,
    _lease: StoreRead,
}

impl TermSummaryBuildJob {
    pub fn step(&mut self, keys: NonZeroUsize) -> Result<BuildStep, TermSummaryError> {
        self.build.step(keys)
    }

    pub fn finish(self) -> Result<FinishedTermSummary, (BuildTicket, TermSummaryError)> {
        let summary = self.build.finish().map_err(|error| (self.ticket, error))?;
        Ok(FinishedTermSummary {
            summary,
            ticket: self.ticket,
            started: self.started,
        })
    }

    pub fn ticket(&self) -> BuildTicket {
        self.ticket
    }
}

pub struct FinishedTermSummary {
    summary: TermSummary,
    ticket: BuildTicket,
    started: Instant,
}

fn begin_term_summary_build_in(
    db: &MetadataDb,
    identity: SpaceIdentity,
    planning: &SpacePlanning,
    keys: &dyn SubjectDataKeys,
    namespace_id: u32,
) -> Result<Option<TermSummaryBuildJob>, ResidentSpaceRecordsError> {
    if !planning.wants_build() {
        return Ok(None);
    }
    let started = Instant::now();
    let _lease = db
        .read_txn()
        .map_err(|error| TermSummaryError::Storage(error.to_string()))?;
    let snapshot = db
        .db()
        .begin_read()
        .map_err(|error| TermSummaryError::Storage(error.to_string()))?;
    let key = match lexical_key(&snapshot, Some(keys), namespace_id, identity.space()) {
        Ok(key) => key,
        Err(LexicalPostingsError::KeyAbsent) => return Ok(None),
        Err(error) => return Err(TermSummaryError::from(error).into()),
    };
    // Refuse an unreadable postings table before occupying the build slot.
    PostingsReader::open(&snapshot).map_err(TermSummaryError::from)?;
    let build = TermSummaryBuild::start(snapshot, key, planning.term_budget_bytes())?;
    let Some(ticket) = planning.pin() else {
        return Ok(None);
    };
    Ok(Some(TermSummaryBuildJob {
        build,
        ticket,
        started,
        _lease,
    }))
}

fn install_term_summary_in(
    db: &MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    planning: &SpacePlanning,
    finished: FinishedTermSummary,
) -> Result<TermSummaryInstall, ResidentSpaceRecordsError> {
    let FinishedTermSummary {
        summary,
        ticket,
        started,
    } = finished;
    let counts = match read_planning_counts(db, identity, namespace) {
        Ok(counts) => counts,
        Err(error) => {
            planning.abandon(ticket);
            return Err(error);
        }
    };
    let tracked = summary.tracked();
    let min_count = summary.min_count();
    let bytes = summary.bytes();
    let basis = summary.basis();
    let installed = planning.install(ticket, summary, counts);
    if installed == TermSummaryInstall::Installed {
        let slack = counts.totals().filed() - basis.filed();
        tracing::info!(
            terms = tracked,
            min_count,
            bytes,
            documents = basis.documents(),
            slack,
            build_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            "term summary ready"
        );
    }
    Ok(installed)
}

fn require_derivation_owner(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    derivation: &SpaceDerivation,
) -> Result<(), ResidentSpaceRecordsError> {
    if derivation.identity() != identity || derivation.namespace() != namespace {
        return Err(SpaceDerivationError::from(SpaceDerivationCorruption::WrongOwner).into());
    }
    Ok(())
}

fn check_derivation_in(
    db: &MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    derivation: &SpaceDerivation,
    keys: &dyn EntityKeys,
) -> Result<SpaceDerivationApplied, ResidentSpaceRecordsError> {
    require_derivation_owner(identity, namespace, derivation)?;
    let txn = db.statement_write_txn().map_err(MetadataDbError::from)?;
    let applied = brain_metadata::apply_space_derivation_in_txn(&txn, derivation, keys, Lsn(1))?;
    drop(txn);
    Ok(applied)
}

fn prepare_derivations_in<E>(
    db: &MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    count: usize,
    mut prepare: impl FnMut(
        &StatementWriteTransaction,
        usize,
    ) -> Result<Result<SpaceDerivation, SpaceDerivationError>, E>,
) -> Result<Vec<Result<SpaceDerivation, SpaceDerivationError>>, E>
where
    E: From<ResidentSpaceRecordsError>,
{
    let txn = db
        .statement_write_txn()
        .map_err(|error| E::from(MetadataDbError::from(error).into()))?;
    let mut prepared = Vec::with_capacity(count);
    for index in 0..count {
        let member = prepare(&txn, index)?;
        if let Ok(derivation) = &member {
            require_derivation_owner(identity, namespace, derivation).map_err(E::from)?;
        }
        prepared.push(member);
    }
    drop(txn);
    Ok(prepared)
}

fn commit_derivations_in(
    begin: impl FnMut() -> Result<StatementWriteTransaction, ResidentSpaceRecordsError>,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    derivations: &[SpaceDerivation],
    keys: &dyn EntityKeys,
    lsn: Lsn,
) -> Result<Vec<MemberCommit>, ResidentSpaceRecordsError> {
    if let Some(first) = derivations.first() {
        require_derivation_owner(identity, namespace, first)?;
    }
    brain_metadata::commit_space_derivations_settling(begin, derivations, keys, lsn)
}

fn require_edit_owner(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    edit: &SpaceEdit,
) -> Result<(), ResidentSpaceRecordsError> {
    let origin = edit.origin();
    if origin.identity != identity || origin.namespace != namespace {
        return Err(SpaceEditError::from(SpaceEditCorruption::WrongOwner).into());
    }
    Ok(())
}

fn check_edit_in(
    db: &MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    edit: &SpaceEdit,
    keys: &dyn EntityKeys,
) -> Result<SpaceEditAnswer, ResidentSpaceRecordsError> {
    require_edit_owner(identity, namespace, edit)?;
    let txn = db.statement_write_txn().map_err(MetadataDbError::from)?;
    let answer = check_space_edit(&txn, edit, keys)?;
    drop(txn);
    Ok(answer)
}

fn commit_edit_in(
    txn: StatementWriteTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    edit: &SpaceEdit,
    keys: &dyn EntityKeys,
    lsn: Lsn,
) -> Result<SpaceEditCommit, ResidentSpaceRecordsError> {
    require_edit_owner(identity, namespace, edit)?;
    Ok(commit_space_edit(txn, edit, keys, lsn)?)
}

fn require_schema_owner(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    requested_identity: SpaceIdentity,
    requested_namespace: NamespaceId,
) -> Result<(), ResidentSpaceRecordsError> {
    if requested_identity != identity || requested_namespace != namespace {
        return Err(SpaceSchemaError::from(SpaceSchemaCorruption::WrongOwner).into());
    }
    Ok(())
}

#[cfg(test)]
fn check_schema_in(
    db: &MetadataDb,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request: &SpaceSchemaRequest,
) -> Result<SpaceSchemaOutcome, ResidentSpaceRecordsError> {
    let origin = request.origin();
    require_schema_owner(identity, namespace, origin.identity, origin.namespace)?;
    let txn = db.statement_write_txn().map_err(MetadataDbError::from)?;
    let outcome = check_space_schema(&txn, request)?;
    drop(txn);
    Ok(outcome)
}

#[cfg(test)]
fn commit_schema_in(
    txn: StatementWriteTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request: &SpaceSchemaRequest,
    lsn: Lsn,
) -> Result<SpaceSchemaOutcome, ResidentSpaceRecordsError> {
    let origin = request.origin();
    require_schema_owner(identity, namespace, origin.identity, origin.namespace)?;
    Ok(commit_space_schema(txn, request, lsn)?)
}

fn usage_rows_in(
    db: &MetadataDb,
    scope: RowScope,
    after: Option<MemoryId>,
    limit: usize,
) -> Result<Vec<(MemoryId, SpaceMemoryUsage)>, ResidentSpaceRecordsError> {
    let txn = db.read_txn().map_err(MetadataDbError::from)?;
    Ok(brain_metadata::space_usage::usage_rows(
        &txn, scope, after, limit,
    )?)
}

fn derivation_queue_in(
    db: &MetadataDb,
    limit: usize,
) -> Result<Vec<(MemoryId, u64)>, ResidentSpaceRecordsError> {
    let txn = db.read_txn().map_err(MetadataDbError::from)?;
    match brain_metadata::extraction_queue_drain(&txn, limit) {
        Ok(rows) => Ok(rows),
        Err(ExtractionQueueError::Table(redb::TableError::TableDoesNotExist(_))) => Ok(Vec::new()),
        Err(error) => Err(SpaceDerivationError::from(error).into()),
    }
}

/// Pending close retains the database and its reservation obligation. Dropping
/// this observer never revokes an accepted use; that use still owns the file.
/// All owners must be dropped on a blocking worker, including cancellation.
pub struct DrainingSpaceRecords {
    records: Arc<Records>,
    drain: SpaceAccessDrain,
}

impl DrainingSpaceRecords {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.drain.identity()
    }

    #[must_use]
    pub fn active(&self) -> usize {
        self.drain.active()
    }

    /// A pending result returns this same owner for bounded later observation.
    /// Only a completed result permits the caller to release its reservation.
    pub fn try_close(self) -> Result<ClosedSpaceRecords, Self> {
        if self.drain.active() != 0 {
            return Err(self);
        }
        let Self { records, drain } = self;
        // Admission is closed; operation Arcs drop before their final count.
        let drained = drain
            .try_finish()
            .expect("closed admission has zero readers and no writer");
        let records = match Arc::try_unwrap(records) {
            Ok(records) => records,
            Err(_) => unreachable!("only counted operations share resident records"),
        };
        let closed = ClosedSpaceRecords {
            identity: drained.identity(),
            file_identity: records.pin.file_identity(),
        };
        drop(records); // redb close work finishes before publishing this proof.
        Ok(closed)
    }
}

/// Physical close completed. This is neither placement nor key revocation.
#[derive(Debug)]
pub struct ClosedSpaceRecords {
    identity: SpaceIdentity,
    file_identity: GenerationFileIdentity,
}

impl ClosedSpaceRecords {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.file_identity
    }
}

#[cfg(test)]
mod access_tests {
    use super::*;
    use brain_core::SpaceId;
    use brain_storage::NamespaceUuid;
    use uuid::Uuid;

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId(Uuid::from_bytes([2; 16])),
            Uuid::from_bytes([3; 16]),
        )
        .unwrap()
    }

    fn access(readers: usize) -> SpaceAccessGate {
        SpaceAccessGate::new(identity(), SpaceReadCapacity::new(readers).unwrap())
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn stats_lease_refuses_retired_generation() {
        let access = access(1);
        let admission = access.admission();
        let reader = admission.try_read(identity()).unwrap();
        let writer = admission.try_write(identity()).unwrap();
        require_stats_generation(&admission).unwrap();

        let drain = access.begin_drain();
        assert_eq!(drain.active(), 2);
        assert!(matches!(
            require_stats_generation(&admission),
            Err(StatsRebuildError::Stale)
        ));
        drop(writer);
        drop(reader);
        assert_eq!(drain.active(), 0);
    }

    #[test]
    fn resident_space_records_read_and_write_handles_are_shareable() {
        assert_send_sync::<ResidentSpaceRead>();
        assert_send_sync::<ResidentSpaceWrite>();
    }

    #[test]
    fn resident_space_records_shared_read_charge_counts_once_across_clones() {
        let id = identity();
        let access = access(1);
        let charge = Arc::new(UseCharge::Read(access.admission().try_read(id).unwrap()));
        let clones: Vec<_> = (0..8).map(|_| Arc::clone(&charge)).collect();
        assert_eq!(charge.identity(), id);
        assert_eq!(
            access.state(),
            super::super::SpaceAccessState::Accepting {
                readers: 1,
                writer: false
            }
        );
        drop(charge);
        drop(clones);
        assert!(access.admission().try_read(id).is_ok());
    }

    #[test]
    fn resident_space_records_write_charge_refuses_a_second_writer_until_dropped() {
        let id = identity();
        let access = access(1);
        let writer = UseCharge::Write(access.admission().try_write(id).unwrap());
        assert_eq!(writer.identity(), id);
        assert_eq!(
            access.admission().try_write(id).unwrap_err(),
            SpaceAccessError::WriterHeld
        );
        drop(writer);
        assert!(access.admission().try_write(id).is_ok());
    }

    /// Full or draining lanes are admission backpressure; a wrong
    /// generation, a bad capacity or a storage fault is not.
    #[test]
    fn resident_space_records_admission_busy_is_only_full_or_draining_lanes() {
        let id = identity();
        let access = access(1);
        let reader = access.admission().try_read(id).unwrap();
        let readers_full = access.admission().try_read(id).unwrap_err();
        assert!(ResidentSpaceRecordsError::from(readers_full).is_admission_busy());
        drop(reader);
        let writer = access.admission().try_write(id).unwrap();
        let writer_held = access.admission().try_write(id).unwrap_err();
        assert!(ResidentSpaceRecordsError::from(writer_held).is_admission_busy());
        drop(writer);

        assert!(ResidentSpaceRecordsError::Access(SpaceAccessError::Draining).is_admission_busy());
        for refused in [
            ResidentSpaceRecordsError::Access(SpaceAccessError::WrongGeneration),
            ResidentSpaceRecordsError::Access(SpaceAccessError::InvalidReadCapacity),
            ResidentSpaceRecordsError::InvalidWalCursor,
        ] {
            assert!(!refused.is_admission_busy(), "{refused}");
        }
    }

    /// A read whose lexical index was withdrawn on every open is retryable
    /// backpressure; any other search-index failure is not.
    #[test]
    fn a_search_withdrawn_on_every_open_is_retryable_admission_backpressure() {
        let space = brain_index::SpaceAddress::new(
            brain_core::NamespaceId::from(1),
            brain_core::SpaceId::from([3u8; 16]),
        );
        let withdrawn =
            ResidentSpaceRecordsError::SearchWithdrawn(brain_index::LexicalError::Withdrawn {
                space,
                attempts: 3,
            });
        assert!(withdrawn.is_admission_busy(), "{withdrawn}");
        let failed = ResidentSpaceRecordsError::SearchIndex("search: corrupt segment".into());
        assert!(!failed.is_admission_busy(), "{failed}");
    }
}
