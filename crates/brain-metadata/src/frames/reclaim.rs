//! Pointer-authoritative erasure of sealed vector frames.
//!
//! A space's `vectors/` segments hold memory, entity, and statement vector
//! frames. A frame row is live while a vector pointer names it. Each referenced
//! frame is opened under the class of its pointer set. Frames named by more
//! than one class are refused.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};
use std::{fs, io};

use brain_core::{EntityId, MemoryId, StatementId, SubjectId};
use brain_storage::frames::compact::{plan_rewrite, CompactionIntent, CompactionReport};
use brain_storage::frames::format::{FormatError, SegmentHeader, SEGMENT_HEADER_BYTES};
use brain_storage::frames::pipeline::{FrameBinding, FrameOpener, FrameSealer, PipelineError};
use brain_storage::frames::segment::{
    read_tip, write_tip, ReclaimSegment, SegmentError, SegmentFrame, VectorSegment,
};
use brain_storage::frames::writer::FrameKey;
use brain_storage::frames::{
    row_ids, FrameError, Tip, FRAME_LEN_BYTES, FRAME_MAX_ROWS, FRAME_NONCE_BYTES,
};
use brain_storage::layout::SpacePaths;

use crate::space_entity_vectors::{
    entity_vector_placements, entity_vector_pointer, entity_vector_pointer_relocate,
    statement_vector_placements, statement_vector_pointer, statement_vector_pointer_relocate,
    EntityVectorPlacements, SpaceEntityVectorsError, StatementVectorPlacements,
    ENTITY_VECTOR_FRAME_CLASS, STATEMENT_VECTOR_FRAME_CLASS,
};
use crate::tables::entity_mention::SubjectDataKeys;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::vector_pointer::{
    arm_watch, read_watch, PlacementReader, ReclaimWatch, ReclaimWatchState,
};
use crate::{
    memory_vector_pointer_get, memory_vector_pointer_put, DurabilityMark, FrameCrypto, MetadataDb,
    RowScope, SealedUnder, VectorPointer, VectorPointerOpError,
};

const MEMORY_CLASS: &str = "memory_embedding";
const RETIREMENT_BUDGET: u64 = 64;

/// The pointer set a frame belongs to, which names the class it is sealed under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum FrameClass {
    Memory,
    Entity,
    Statement,
}

impl FrameClass {
    fn name(self) -> &'static str {
        match self {
            Self::Memory => MEMORY_CLASS,
            Self::Entity => ENTITY_VECTOR_FRAME_CLASS,
            Self::Statement => STATEMENT_VECTOR_FRAME_CLASS,
        }
    }

    fn owner(self, row_id: u128) -> RowOwner {
        match self {
            Self::Memory => RowOwner::Memory(row_id),
            Self::Entity => RowOwner::Entity(row_id),
            Self::Statement => RowOwner::Statement(row_id),
        }
    }
}

/// The pointer that keeps a frame row live, by the row id the frame stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RowOwner {
    Memory(u128),
    Entity(u128),
    Statement(u128),
}

impl RowOwner {
    fn class(self) -> FrameClass {
        match self {
            Self::Memory(_) => FrameClass::Memory,
            Self::Entity(_) => FrameClass::Entity,
            Self::Statement(_) => FrameClass::Statement,
        }
    }

    fn row_id(self) -> u128 {
        match self {
            Self::Memory(id) | Self::Entity(id) | Self::Statement(id) => id,
        }
    }
}

/// A live row's owner, the pointer naming where its vector sits, and the key
/// that sealed the frame holding it.
type LiveRow = (RowOwner, VectorPointer, FrameKey);

/// One live row found by position: its owner, its pointer, and the subject
/// whose key seals it (`None` for the space payload key).
struct LiveRef {
    owner: RowOwner,
    pointer: VectorPointer,
    subject: Option<SubjectId>,
}

/// Every vector segment a committed pointer in `scope` names in this
/// snapshot: memory, entity and statement vectors. A store that never
/// created one of the pointer tables names no segment through it.
/// Costs one ordered seek per named segment.
///
/// # Errors
/// A redb failure or an invalid stored pointer.
pub fn referenced_segments(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
) -> Result<BTreeSet<u64>, ReclaimError> {
    let memories = absent_as_none(PlacementReader::open(rtxn, scope), |error| {
        matches!(
            error,
            VectorPointerOpError::Table(redb::TableError::TableDoesNotExist(_))
        )
    })?;
    let entities = absent_as_none(entity_vector_placements(rtxn, scope), entity_table_absent)?;
    let statements = absent_as_none(
        statement_vector_placements(rtxn, scope),
        entity_table_absent,
    )?;
    let mut segments = BTreeSet::new();
    let mut from = 0;
    loop {
        let memory = match &memories {
            Some(reader) => reader.first_segment(from, u64::MAX)?,
            None => None,
        };
        let entity = match &entities {
            Some(reader) => reader.first_segment(from, u64::MAX)?,
            None => None,
        };
        let statement = match &statements {
            Some(reader) => reader.first_segment(from, u64::MAX)?,
            None => None,
        };
        let Some(segment) = memory.into_iter().chain(entity).chain(statement).min() else {
            return Ok(segments);
        };
        segments.insert(segment);
        let Some(next) = segment.checked_add(1) else {
            return Ok(segments);
        };
        from = next;
    }
}

fn absent_as_none<T, E>(opened: Result<T, E>, absent: impl Fn(&E) -> bool) -> Result<Option<T>, E> {
    match opened {
        Ok(reader) => Ok(Some(reader)),
        Err(error) if absent(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

fn entity_table_absent(error: &SpaceEntityVectorsError) -> bool {
    matches!(
        error,
        SpaceEntityVectorsError::Table(redb::TableError::TableDoesNotExist(_))
    )
}

/// Every pointer that keeps a frame row live in one space and one snapshot:
/// the memory, entity, and statement vector pointers.
struct References<'txn> {
    memories: PlacementReader<'txn>,
    entities: EntityVectorPlacements<'txn>,
    statements: StatementVectorPlacements<'txn>,
}

impl<'txn> References<'txn> {
    fn open(rtxn: &'txn redb::ReadTransaction, scope: RowScope) -> Result<Self, ReclaimError> {
        Ok(Self {
            memories: PlacementReader::open(rtxn, scope)?,
            entities: entity_vector_placements(rtxn, scope)?,
            statements: statement_vector_placements(rtxn, scope)?,
        })
    }

    fn first_segment(&self, from: u64, through: u64) -> Result<Option<u64>, ReclaimError> {
        let memory = self.memories.first_segment(from, through)?;
        let entity = self.entities.first_segment(from, through)?;
        let statement = self.statements.first_segment(from, through)?;
        Ok(memory.into_iter().chain(entity).chain(statement).min())
    }

    fn last_segment(&self) -> Result<Option<u64>, ReclaimError> {
        let memory = self.memories.last_segment()?;
        let entity = self.entities.last_segment()?;
        let statement = self.statements.last_segment()?;
        Ok(memory.into_iter().chain(entity).chain(statement).max())
    }

    fn representative(&self, segment: u64) -> Result<Option<VectorPointer>, ReclaimError> {
        if let Some(pointer) = self.memories.representative(segment)? {
            return Ok(Some(pointer));
        }
        if let Some(pointer) = self.entities.first_at_or_after(segment, 0)? {
            return Ok(Some(pointer));
        }
        Ok(self.statements.first_at_or_after(segment, 0)?)
    }

    fn first_at_or_after(
        &self,
        segment: u64,
        offset: u64,
    ) -> Result<Option<VectorPointer>, ReclaimError> {
        let memory = self.memories.first_at_or_after(segment, offset)?;
        let entity = self.entities.first_at_or_after(segment, offset)?;
        let statement = self.statements.first_at_or_after(segment, offset)?;
        Ok(memory
            .into_iter()
            .chain(entity)
            .chain(statement)
            .min_by_key(|pointer| pointer.frame_offset))
    }

    /// The live rows within the frame interval, at most the frame row bound
    /// of them, and the first placement beyond that bound.
    fn frame_rows(
        &self,
        segment: u64,
        start: u64,
        end: u64,
    ) -> Result<(Vec<LiveRef>, Option<VectorPointer>), ReclaimError> {
        let (memory, overflow) = self.memories.frame_rows(segment, start, end)?;
        let mut rows: Vec<LiveRef> = memory
            .into_iter()
            .map(|(row, pointer)| LiveRef {
                owner: RowOwner::Memory(row.memory_id().raw()),
                pointer,
                subject: row.subject(),
            })
            .collect();
        if overflow.is_some() {
            return Ok((rows, overflow));
        }
        let (entity, mut overflow) = self.entities.frame_rows(segment, start, end)?;
        rows.extend(entity.into_iter().map(|placement| LiveRef {
            owner: RowOwner::Entity(u128::from_be_bytes(placement.entity.to_bytes())),
            pointer: placement.pointer,
            subject: placement.sealed_under,
        }));
        if overflow.is_none() {
            let (statements, statement_overflow) =
                self.statements.frame_rows(segment, start, end)?;
            rows.extend(statements.into_iter().map(|placement| LiveRef {
                owner: RowOwner::Statement(u128::from_be_bytes(placement.statement.to_bytes())),
                pointer: placement.pointer,
                subject: placement.sealed_under,
            }));
            overflow = statement_overflow;
        }
        if rows.len() > FRAME_MAX_ROWS {
            overflow = overflow
                .into_iter()
                .chain(rows.drain(FRAME_MAX_ROWS..).map(|row| row.pointer))
                .min_by_key(|pointer| pointer.frame_offset);
        }
        Ok((rows, overflow))
    }
}

/// A referenced frame whose segment, key, body, or pointer failed validation.
#[derive(Debug, thiserror::Error)]
#[error("live frame refused: {reason}")]
pub struct FrameRefusal {
    pub segment: u64,
    pub frame_offset: u64,
    /// Absent when the pointer does not name a readable frame boundary.
    pub frame_index: Option<u64>,
    #[source]
    reason: FrameRefusalReason,
}

impl FrameRefusal {
    pub fn reason(&self) -> &FrameRefusalReason {
        &self.reason
    }
}

#[derive(Debug, thiserror::Error)]
pub enum FrameRefusalReason {
    #[error("pointer sealing identity disagrees with memory")]
    PointerSealingIdentity,
    #[error("frame pointers name different sealing keys")]
    ConflictingSealingKeys,
    #[error("pointer row identity disagrees with frame")]
    PointerRowIdentity,
    #[error("memory and entity pointers name the same frame")]
    ConflictingFrameClasses,
    #[error("pointer does not name a frame boundary")]
    InvalidFrameBoundary,
    #[error("pointer names unpublished segment")]
    UnpublishedSegment,
    #[error("segment sequence disagrees with pathname")]
    SegmentSequence,
    #[error("truncated frame payload")]
    TruncatedPayload,
    #[error("active segment requires appender recovery")]
    AppenderRecoveryRequired,
    #[error("reading source segment failed: {0}")]
    Io(#[from] io::Error),
    #[error("invalid segment header: {0}")]
    SegmentHeader(#[from] FormatError),
    #[error("opening live frame failed: {0}")]
    Open(#[source] PipelineError),
    #[error("invalid live frame body: {0}")]
    FrameBody(#[source] FrameError),
}

impl FrameRefusalReason {
    pub fn code(&self) -> &'static str {
        match self {
            Self::PointerSealingIdentity => "pointer_sealing_identity",
            Self::ConflictingSealingKeys => "conflicting_sealing_keys",
            Self::PointerRowIdentity => "pointer_row_identity",
            Self::ConflictingFrameClasses => "conflicting_frame_classes",
            Self::InvalidFrameBoundary => "invalid_frame_boundary",
            Self::UnpublishedSegment => "unpublished_segment",
            Self::SegmentSequence => "segment_sequence",
            Self::TruncatedPayload => "truncated_payload",
            Self::AppenderRecoveryRequired => "appender_recovery_required",
            Self::Io(_) => "io",
            Self::SegmentHeader(_) => "segment_header",
            Self::Open(_) => "open",
            Self::FrameBody(_) => "frame_body",
        }
    }
}

/// A successful batch certifies only its selected frames.
#[derive(Debug, Default)]
pub struct ReclaimReport {
    /// True after the sweep's source frames were covered without refusal and
    /// their retirement is complete. If appends occurred between passes, a new
    /// sweep is required before the caller can certify the current space.
    /// False requires continuation or refusal repair.
    pub space_complete: bool,
    /// Frames inspected in this batch, including unopened dead frames.
    pub frames_examined: u64,
    /// Traversal position for the next bounded batch, including after refusal.
    pub next_batch: Option<ReclaimCursor>,
    /// A skipped refusal prevents certification; repair it and start a new sweep.
    pub restart_required: bool,
    /// Dead frames encountered inside pointer-referenced segments, never opened.
    pub frames_dropped_unopened: u64,
    /// Sealed payload bytes of unopened frames omitted from the installed replacement,
    /// including tags and key selectors. These bytes remain in pending segments.
    /// Excludes framing, segment headers, and unreferenced segments never read;
    /// retirement on a later pass does not recount these bytes.
    pub dead_frame_sealed_bytes_omitted_from_replacement: u64,
    /// Opened input frames whose survivors were installed in the replacement.
    pub frames_rewritten: u64,
    /// Planned ids not moved because their pointer, row scope or subject changed after the snapshot.
    pub skipped_changed: u64,
    /// Planned ids not moved because their pointer or row was removed after the snapshot.
    pub skipped_gone: u64,
    /// Opened plaintext accounting from the installed rewrite plan only.
    /// Its row counts exclude unopened frames whose row counts are unknowable.
    /// Reclaimed plaintext bytes describe the replacement, not physical deletion.
    pub compaction: CompactionReport,
    /// Segment sequences whose files were actually retired during this pass.
    pub segments_retired: Vec<u64>,
    /// Superseded segments encountered in this pass's retirement page and
    /// retained for readers of old pointers. Further work is tracked by `next_batch`.
    pub segments_superseded_pending_retirement: Vec<u64>,
    /// Published tip sequence; zero is unspecified when the ceiling is zero.
    pub active_sequence: u64,
    /// An aborted preflight changes no file, tip, or pointer and has zero counters.
    pub refused_frame: Option<FrameRefusal>,
}

#[derive(Debug, thiserror::Error)]
pub enum ReclaimError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Segment(#[from] SegmentError),
    #[error(transparent)]
    Pipeline(#[from] PipelineError),
    #[error(transparent)]
    Pointer(#[from] VectorPointerOpError),
    #[error(transparent)]
    EntityVectors(#[from] SpaceEntityVectorsError),
    #[error(transparent)]
    Transaction(#[from] redb::TransactionError),
    #[error(transparent)]
    Commit(#[from] redb::CommitError),
    #[error("no vector segment sequence remains above {0}")]
    SequenceExhausted(u64),
    #[error("unpublished vector segment {0} has indexed placements")]
    ReferencedSuccessor(u64),
}

struct Group {
    class: FrameClass,
    key: FrameKey,
    bodies: Vec<Vec<u8>>,
    rewritten: Vec<Vec<u8>>,
    live: BTreeSet<u128>,
    occurrences: BTreeMap<u128, usize>,
    // Repeated live ids retain the occurrence each committed pointer selected.
    selected: BTreeMap<u128, usize>,
}

/// Erase rows without pointers in a batch and publish its survivors.
///
/// The caller must close this space's appenders and exclude other segment and
/// tip writers for the entire call. Readers may overlap successive passes.
/// An absent segment requires a fresh pointer read. A pointer still naming
/// that segment is corruption. Continued relocation can exhaust a reader's
/// retry budget.
/// Key destruction may overlap a pass. Every open and seal uses the live key
/// source. A refused open of a referenced frame aborts its batch. A failed
/// replacement seal prevents tip and pointer publication.
/// Paths and keys must belong to `scope`. Planning uses a read snapshot.
/// Publication replaces a pointer only while it still names the planned frame
/// and the memory retains its sealing identity. A changed watch cannot be re-armed.
/// Tombstones with pointers survive. Every referenced frame in the selected batch
/// validates before any mutation. A refusal abandons the entire pass without
/// changes and certifies no erasure for that batch. No claim covers frames outside
/// the batch. This entry point selects an unbounded batch; the bounded entry point
/// accepts a frame ceiling and a caller-held traversal cursor.
///
/// Space erasure completes after successive passes cover the current space and
/// retire outstanding source segments.
/// The bounded caller may resume across appends that extend the active segment
/// and preserve all existing pointers and sealing identities. Any added pointer
/// must name newly appended bytes. If appends occurred during the sweep, finish
/// its retirement and start another sweep before certifying the space as clean.
/// Discard the cursor after other changes that can invalidate covered frames,
/// including pointer removal or relocation and changes to sealing identities.
///
/// After a successful batch without refusal, its pointers name only live rows;
/// tombstoned rows retaining pointers count as live. Dropped rows are absent from
/// the batch replacement, but their bytes may persist in superseded segments until
/// a later pass. Crypto-shredding makes a destroyed subject's data unreadable;
/// this pass does not provide that guarantee.
///
/// The replacement is durable before its tip, and the tip before one atomic
/// pointer commit. Below the tip, retirement removes only segments that were
/// already unreferenced at pass entry and remain unreferenced after publication.
/// Segments superseded by this pass remain on disk pending a later pass.
/// Published replacements preserve old pointer targets until a subsequent pass
/// relocates them.
///
/// Reclaim recovers an unpublished replacement at the checked successor of the
/// published tip without opening an appender. It retires the successor only if
/// it is a regular file with no indexed placements. A removed successor counts
/// toward the retirement budget and its sequence is available for allocation.
/// Each retirement phase checks a bounded page of sequence positions and
/// syncs the vector directory when present, including pages with no unlinks.
/// A sync error fails the pass without returning retirement progress.
///
/// Each call starts a fresh retirement sweep. To continue, pass the returned
/// `next_batch` to [`reclaim_memory_frames_bounded`].
pub fn reclaim_memory_frames(
    db: &MetadataDb,
    scope: RowScope,
    paths: &SpacePaths,
    keys: &dyn SubjectDataKeys,
) -> Result<ReclaimReport, ReclaimError> {
    reclaim_with_hook(db, scope, paths, keys, |_| {})
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    ReplacementSynced,
    TipPublished,
    PointersCommitted,
}

fn reclaim_with_hook(
    db: &MetadataDb,
    scope: RowScope,
    paths: &SpacePaths,
    keys: &dyn SubjectDataKeys,
    hook: impl FnMut(Stage),
) -> Result<ReclaimReport, ReclaimError> {
    reclaim_bounded_with_hook(db, scope, paths, keys, usize::MAX, None, hook)
}

/// A caller-held traversal position, containing no keys or validated bodies.
/// Resume in the same space under the lifecycle and coverage requirements of
/// [`reclaim_memory_frames`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReclaimCursor {
    through_segment: u64,
    segment: Option<u64>,
    retire_from: u64,
    offset: u64,
    frame_index: u64,
    refused: bool,
}

impl ReclaimCursor {
    fn start(placements: &References<'_>) -> Result<Self, ReclaimError> {
        let through_segment = placements.last_segment()?.unwrap_or(0);
        Ok(Self {
            through_segment,
            segment: placements.first_segment(0, through_segment)?,
            retire_from: 0,
            offset: SEGMENT_HEADER_BYTES as u64,
            frame_index: 0,
            refused: false,
        })
    }

    fn revisit_retirement(&mut self, sequence: u64) {
        self.retire_from = self.retire_from.min(sequence);
    }

    fn advance_retirement(&mut self, next: u64) {
        self.retire_from = next;
    }

    fn finish_page(self, active: u64, report: &mut ReclaimReport) {
        report.space_complete =
            self.segment.is_none() && !self.refused && self.retire_from == active;
        report.next_batch = (!report.space_complete).then_some(self);
    }

    fn advance_segment(
        &mut self,
        sequence: u64,
        placements: &References<'_>,
    ) -> Result<(), ReclaimError> {
        self.segment = match sequence.checked_add(1) {
            Some(from) => placements.first_segment(from, self.through_segment)?,
            None => None,
        };
        self.offset = SEGMENT_HEADER_BYTES as u64;
        self.frame_index = 0;
        Ok(())
    }
}

/// Reclaim at most `frame_ceiling` source frames, counting dead frames as work.
///
/// Frames are visited by ascending source segment and byte offset. Replacement
/// segments are outside this sweep. Resume with `next_batch`; finite source
/// frames cannot be overtaken by replacement frames. Each batch validates before
/// publication and retains its source segments for existing readers.
/// A refusal changes nothing; its next cursor skips that batch (or the remainder
/// of a segment whose framing cannot be traversed). Certification requires
/// repairing the refusal and restarting with `None`.
/// `space_complete` includes retirement for this sweep; the final cleanup call
/// may inspect zero frames. If appends occurred between passes, the caller must
/// sweep the current space again before certifying it as clean.
/// A zero ceiling performs no reads or mutations and certifies nothing.
/// The lifecycle ownership requirements of [`reclaim_memory_frames`] apply.
pub fn reclaim_memory_frames_bounded(
    db: &MetadataDb,
    scope: RowScope,
    paths: &SpacePaths,
    keys: &dyn SubjectDataKeys,
    frame_ceiling: usize,
    cursor: Option<ReclaimCursor>,
) -> Result<ReclaimReport, ReclaimError> {
    reclaim_bounded_with_hook(db, scope, paths, keys, frame_ceiling, cursor, |_| {})
}

fn reclaim_bounded_with_hook(
    db: &MetadataDb,
    scope: RowScope,
    paths: &SpacePaths,
    keys: &dyn SubjectDataKeys,
    frame_ceiling: usize,
    cursor: Option<ReclaimCursor>,
    hook: impl FnMut(Stage),
) -> Result<ReclaimReport, ReclaimError> {
    reclaim_bounded_with_hooks(
        db,
        scope,
        paths,
        keys,
        frame_ceiling,
        cursor,
        ReclaimHooks {
            stage: hook,
            sync_directory: fs::File::sync_all,
            sync_replacement: &mut fs::File::sync_all,
        },
    )
}

/// A committed observation of the active segment and its reclaim watch.
pub struct SweepSnapshot {
    token: [u8; 16],
    tip: Tip,
    active_len: u64,
}

impl SweepSnapshot {
    fn active_len(paths: &SpacePaths, tip: Tip) -> io::Result<u64> {
        match fs::metadata(paths.vector_segment(tip.sequence)) {
            Ok(metadata) => Ok(metadata.len()),
            Err(error) if error.kind() == io::ErrorKind::NotFound && tip == Tip::empty() => Ok(0),
            Err(error) => Err(error),
        }
    }

    fn arm(
        wtxn: &redb::WriteTransaction,
        scope: RowScope,
        tip: Tip,
        active_len: u64,
    ) -> Result<Self, ReclaimError> {
        let token = *brain_core::SpaceId::new().0.as_bytes();
        arm_watch(wtxn, scope, token, tip.sequence, active_len)?;
        Ok(Self {
            token,
            tip,
            active_len,
        })
    }

    fn continuation(
        &self,
        rtxn: &redb::ReadTransaction,
        scope: RowScope,
        paths: &SpacePaths,
        tip: Tip,
    ) -> Result<SweepContinuation, ReclaimError> {
        let active_len = Self::active_len(paths, tip)?;
        let Some(watch) = read_watch(rtxn, scope)?.filter(|watch| watch.matches_token(self.token))
        else {
            return Ok(SweepContinuation::Restarted);
        };
        if watch.state() == ReclaimWatchState::Unchanged
            && self.tip == tip
            && self.active_len == active_len
        {
            return Ok(SweepContinuation::Unchanged);
        }
        if watch.state() != ReclaimWatchState::Invalidated
            && self.tip.sequence == tip.sequence
            && self.tip.frames < tip.frames
            && self.tip.rows < tip.rows
            && self.active_len < active_len
        {
            return Ok(SweepContinuation::Appended);
        }
        Ok(SweepContinuation::Restarted)
    }
}

pub enum TrackedProgress<'a> {
    Complete {
        snapshot: &'a SweepSnapshot,
    },
    InFlight {
        snapshot: &'a SweepSnapshot,
        cursor: &'a ReclaimCursor,
    },
}

#[derive(Clone, Copy)]
pub enum SweepContinuation {
    Unchanged,
    Appended,
    Restarted,
}

pub enum TrackedReclaim {
    Unchanged,
    Ran {
        report: Box<ReclaimReport>,
        snapshot: Option<SweepSnapshot>,
        continuation: SweepContinuation,
    },
}

/// Reclaim one bounded batch using a transactional watch to validate prior coverage.
/// The lifecycle ownership requirements of [`reclaim_memory_frames`] apply.
/// Stages, commits and retires on the caller's thread.
pub fn reclaim_memory_frames_tracked(
    db: &MetadataDb,
    scope: RowScope,
    paths: &SpacePaths,
    keys: &dyn SubjectDataKeys,
    frame_ceiling: usize,
    progress: Option<TrackedProgress<'_>>,
) -> Result<TrackedReclaim, ReclaimError> {
    plan_and_stage(db, scope, paths, keys, frame_ceiling, progress)?
        .commit(db)?
        .finish(db, paths)
}

/// Stage a bounded batch under the space's lifecycle guard using only a read snapshot.
pub fn plan_and_stage(
    db: &MetadataDb,
    scope: RowScope,
    paths: &SpacePaths,
    keys: &dyn SubjectDataKeys,
    frame_ceiling: usize,
    progress: Option<TrackedProgress<'_>>,
) -> Result<StagedReclaim, ReclaimError> {
    if frame_ceiling == 0 {
        let cursor = match progress {
            Some(TrackedProgress::InFlight { cursor, .. }) => Some(cursor.clone()),
            _ => None,
        };
        return Ok(StagedReclaim {
            scope,
            batch: Some(StagedBatch::Uncertified {
                report: zero_ceiling_report(cursor),
            }),
            continuation: SweepContinuation::Unchanged,
        });
    }
    let transaction = ReclaimRead::begin(db, paths)?;
    let (cursor, continuation) = match progress {
        None => (None, SweepContinuation::Restarted),
        Some(TrackedProgress::Complete { snapshot }) => {
            if matches!(
                snapshot.continuation(&transaction.snapshot, scope, paths, transaction.tip)?,
                SweepContinuation::Unchanged
            ) {
                return Ok(StagedReclaim {
                    scope,
                    batch: None,
                    continuation: SweepContinuation::Unchanged,
                });
            }
            (None, SweepContinuation::Restarted)
        }
        Some(TrackedProgress::InFlight { snapshot, cursor }) => {
            let continuation =
                snapshot.continuation(&transaction.snapshot, scope, paths, transaction.tip)?;
            let cursor = match continuation {
                SweepContinuation::Restarted => None,
                _ => Some(cursor.clone()),
            };
            (cursor, continuation)
        }
    };
    let batch = stage_batch(
        scope,
        paths,
        keys,
        BatchTraversal {
            frame_ceiling,
            cursor,
            watch: WatchMode::Track,
        },
        transaction,
        &mut ReclaimHooks {
            stage: |_| {},
            sync_directory: fs::File::sync_all,
            sync_replacement: &mut fs::File::sync_all,
        },
    )?;
    Ok(StagedReclaim {
        scope,
        batch: Some(batch),
        continuation,
    })
}

struct ReclaimRead {
    snapshot: crate::db::StoreRead,
    tip: Tip,
    mark: DurabilityMark,
}

impl ReclaimRead {
    fn begin(db: &MetadataDb, paths: &SpacePaths) -> Result<Self, ReclaimError> {
        let snapshot = db.read_txn()?;
        // Sampled after the snapshot, so it covers every commit the snapshot sees.
        let mark = db.durability_mark();
        let tip = read_tip(paths)?;
        Ok(Self {
            snapshot,
            tip,
            mark,
        })
    }
}

enum WatchMode {
    Track,
    Skip,
}

struct PlannedPointer {
    owner: RowOwner,
    old: VectorPointer,
    key: FrameKey,
}

enum PointerStatus {
    Current,
    Changed,
    Gone,
}

impl PlannedPointer {
    fn status(
        &self,
        current: &redb::ReadTransaction,
        memories: &impl redb::ReadableTable<[u8; 16], MemoryMetadata>,
        scope: RowScope,
    ) -> Result<PointerStatus, ReclaimError> {
        let id = match self.owner {
            RowOwner::Memory(id) => MemoryId::from_be_bytes(id.to_be_bytes()),
            RowOwner::Entity(id) => {
                let entity = EntityId::from_bytes(id.to_be_bytes());
                return Ok(match entity_vector_pointer(current, entity)? {
                    None => PointerStatus::Gone,
                    Some(placement)
                        if placement.pointer == self.old
                            && placement.sealed_under == self.key.subject =>
                    {
                        PointerStatus::Current
                    }
                    Some(_) => PointerStatus::Changed,
                });
            }
            RowOwner::Statement(id) => {
                let statement = StatementId::from_bytes(id.to_be_bytes());
                return Ok(match statement_vector_pointer(current, statement)? {
                    None => PointerStatus::Gone,
                    Some(placement)
                        if placement.pointer() == self.old
                            && placement.sealed_under() == self.key.subject =>
                    {
                        PointerStatus::Current
                    }
                    Some(_) => PointerStatus::Changed,
                });
            }
        };
        let pointer = memory_vector_pointer_get(current, id)?;
        let row = memories
            .get(id.to_be_bytes())
            .map_err(VectorPointerOpError::from)?
            .map(|row| row.value());
        Ok(match (pointer, row) {
            (None, _) | (_, None) => PointerStatus::Gone,
            (Some(pointer), Some(row))
                if pointer == self.old
                    && row.namespace() == scope.namespace()
                    && row.space_id() == self.key.space
                    && row.subject() == self.key.subject =>
            {
                PointerStatus::Current
            }
            _ => PointerStatus::Changed,
        })
    }
}

struct WatchArm {
    expected: Option<ReclaimWatch>,
    active_len: u64,
}

struct Retirement {
    cursor: ReclaimCursor,
    tip: Tip,
    protected: BTreeSet<u64>,
    /// Every commit the pass-start snapshot saw. A segment unreferenced there
    /// is unreferenced in what a crash recovers once the store is durable
    /// through this mark.
    mark: DurabilityMark,
}

impl Retirement {
    fn plan(
        cursor: ReclaimCursor,
        tip: Tip,
        mut protected: BTreeSet<u64>,
        placements: &References<'_>,
        retired: usize,
        mark: DurabilityMark,
    ) -> Result<Self, ReclaimError> {
        let (mut from, end) = retirement_range(&cursor, tip.sequence, retired);
        // Retire only segments that were already unreferenced when the pass began.
        while from < end {
            if cursor.segment == Some(from) {
                from += 1;
                continue;
            }
            let Some(segment) = placements.first_segment(from, end - 1)? else {
                break;
            };
            protected.insert(segment);
            from = segment + 1;
        }
        Ok(Self {
            cursor,
            tip,
            protected,
            mark,
        })
    }
}

enum StagedBatch {
    /// Zero ceiling or refused plan: nothing to check or commit.
    Uncertified { report: ReclaimReport },
    /// Planned pointers are checked before the watch is armed.
    Clean {
        report: ReclaimReport,
        pointers: Vec<PlannedPointer>,
        watch: Option<WatchArm>,
        retirement: Retirement,
    },
    /// The replacement is synced and its tip published before pointers can move.
    Rewritten {
        report: ReclaimReport,
        pointers: Vec<(PlannedPointer, VectorPointer)>,
        watch: Option<WatchArm>,
        retirement: Retirement,
    },
}

/// A staged batch holds no transaction. Keep the lifecycle guard through finish.
pub struct StagedReclaim {
    scope: RowScope,
    batch: Option<StagedBatch>,
    continuation: SweepContinuation,
}

impl StagedReclaim {
    /// Commit pointer and watch changes while holding the namespace write lock.
    pub fn commit(self, db: &MetadataDb) -> Result<CommittedReclaim, ReclaimError> {
        self.commit_with_hook(db, &mut |_| {})
    }

    fn commit_with_hook(
        self,
        db: &MetadataDb,
        hook: &mut impl FnMut(Stage),
    ) -> Result<CommittedReclaim, ReclaimError> {
        let Self {
            scope,
            batch,
            mut continuation,
        } = self;
        let (report, retirement, observation) = match batch {
            None => {
                return Ok(CommittedReclaim {
                    scope,
                    outcome: TrackedReclaim::Unchanged,
                    retirement: None,
                });
            }
            Some(StagedBatch::Uncertified { report }) => (report, None, None),
            Some(StagedBatch::Clean {
                report,
                watch: None,
                retirement,
                ..
            }) => (report, Some(retirement), None),
            Some(StagedBatch::Clean {
                mut report,
                pointers,
                watch: Some(watch),
                retirement,
            }) => {
                let observation = Self::commit_checked(
                    db,
                    scope,
                    pointers.into_iter().map(|planned| (planned, None)),
                    Some(watch),
                    retirement.tip,
                    &mut report,
                    &mut continuation,
                )?;
                (report, Some(retirement), observation)
            }
            Some(StagedBatch::Rewritten {
                mut report,
                pointers,
                watch,
                retirement,
            }) => {
                let observation = Self::commit_checked(
                    db,
                    scope,
                    pointers
                        .into_iter()
                        .map(|(planned, replacement)| (planned, Some(replacement))),
                    watch,
                    retirement.tip,
                    &mut report,
                    &mut continuation,
                )?;
                hook(Stage::PointersCommitted);
                (report, Some(retirement), observation)
            }
        };

        Ok(CommittedReclaim {
            scope,
            outcome: TrackedReclaim::Ran {
                report: Box::new(report),
                snapshot: observation,
                continuation,
            },
            retirement,
        })
    }

    fn commit_checked(
        db: &MetadataDb,
        scope: RowScope,
        pointers: impl IntoIterator<Item = (PlannedPointer, Option<VectorPointer>)>,
        watch: Option<WatchArm>,
        tip: Tip,
        report: &mut ReclaimReport,
        continuation: &mut SweepContinuation,
    ) -> Result<Option<SweepSnapshot>, ReclaimError> {
        let wtxn = db.write_txn()?;
        // This snapshot is the transaction's committed base under the writer lock.
        let current = db.read_txn()?;
        let watch_matches = match &watch {
            Some(arm) => read_watch(&current, scope)? == arm.expected,
            None => true,
        };
        let memories = current
            .open_table(MEMORIES_TABLE)
            .map_err(VectorPointerOpError::from)?;
        for (planned, replacement) in pointers {
            match planned.status(&current, &memories, scope)? {
                PointerStatus::Current => match (planned.owner, replacement) {
                    (_, None) => {}
                    (RowOwner::Memory(id), Some(pointer)) => {
                        let id = MemoryId::from_be_bytes(id.to_be_bytes());
                        memory_vector_pointer_put(&wtxn, id, pointer)?;
                    }
                    (RowOwner::Entity(id), Some(pointer)) => {
                        let entity = EntityId::from_bytes(id.to_be_bytes());
                        entity_vector_pointer_relocate(&wtxn, scope, entity, pointer)?;
                    }
                    (RowOwner::Statement(id), Some(pointer)) => {
                        let statement = StatementId::from_bytes(id.to_be_bytes());
                        statement_vector_pointer_relocate(&wtxn, scope, statement, pointer)?;
                    }
                },
                PointerStatus::Changed => report.skipped_changed += 1,
                PointerStatus::Gone => report.skipped_gone += 1,
            }
        }
        let mut observation = None;
        if !watch_matches || report.skipped_gone != 0 || report.skipped_changed != 0 {
            report.restart_required = true;
            *continuation = SweepContinuation::Restarted;
        } else if let Some(arm) = watch {
            observation = Some(SweepSnapshot::arm(&wtxn, scope, tip, arm.active_len)?);
        }
        drop(memories);
        drop(current);
        wtxn.commit()?;
        Ok(observation)
    }
}

/// A committed batch whose bounded retirement page can run off the reactor.
pub struct CommittedReclaim {
    scope: RowScope,
    outcome: TrackedReclaim,
    retirement: Option<Retirement>,
}

impl CommittedReclaim {
    pub fn needs_retirement(&self) -> bool {
        self.retirement.is_some()
    }

    pub fn finish(
        self,
        db: &MetadataDb,
        paths: &SpacePaths,
    ) -> Result<TrackedReclaim, ReclaimError> {
        self.finish_with_sync(db, paths, fs::File::sync_all)
    }

    fn finish_with_sync(
        mut self,
        db: &MetadataDb,
        paths: &SpacePaths,
        sync_directory: fn(&fs::File) -> io::Result<()>,
    ) -> Result<TrackedReclaim, ReclaimError> {
        if let (
            Some(Retirement {
                mut cursor,
                tip,
                protected,
                mark,
            }),
            TrackedReclaim::Ran { report, .. },
        ) = (self.retirement, &mut self.outcome)
        {
            let snapshot = db.read_txn()?;
            let placements = References::open(&snapshot, self.scope)?;
            // A segment goes only once what a crash recovers no longer names
            // it and no backup is copying the shard.
            let permit = if db.is_durable_through(mark) {
                db.checkpoint_durability().capture_fence().try_remove()
            } else {
                None
            };
            let removal = match permit {
                Some(_) => Removal::Admitted {
                    protected: &protected,
                },
                None => Removal::Deferred,
            };
            let next = retire_page(
                paths,
                &placements,
                &cursor,
                tip.sequence,
                removal,
                report,
                sync_directory,
            )?;
            drop(permit);
            cursor.advance_retirement(next);
            cursor.refused |= report.restart_required;
            cursor.finish_page(tip.sequence, report);
        }
        Ok(self.outcome)
    }
}

struct ReclaimHooks<'a, H> {
    stage: H,
    sync_directory: fn(&fs::File) -> io::Result<()>,
    sync_replacement: &'a mut dyn FnMut(&fs::File) -> io::Result<()>,
}

fn zero_ceiling_report(cursor: Option<ReclaimCursor>) -> ReclaimReport {
    ReclaimReport {
        restart_required: cursor.as_ref().is_some_and(|cursor| cursor.refused),
        next_batch: cursor,
        ..Default::default()
    }
}

fn reclaim_bounded_with_hooks(
    db: &MetadataDb,
    scope: RowScope,
    paths: &SpacePaths,
    keys: &dyn SubjectDataKeys,
    frame_ceiling: usize,
    cursor: Option<ReclaimCursor>,
    mut hooks: ReclaimHooks<'_, impl FnMut(Stage)>,
) -> Result<ReclaimReport, ReclaimError> {
    if frame_ceiling == 0 {
        return Ok(zero_ceiling_report(cursor));
    }
    let transaction = ReclaimRead::begin(db, paths)?;
    let batch = stage_batch(
        scope,
        paths,
        keys,
        BatchTraversal {
            frame_ceiling,
            cursor,
            watch: WatchMode::Skip,
        },
        transaction,
        &mut hooks,
    )?;
    let result = StagedReclaim {
        scope,
        batch: Some(batch),
        continuation: SweepContinuation::Restarted,
    }
    .commit_with_hook(db, &mut hooks.stage)?
    .finish_with_sync(db, paths, hooks.sync_directory)?;
    let TrackedReclaim::Ran { report, .. } = result else {
        unreachable!("an untracked batch always returns a report");
    };
    Ok(*report)
}

struct BatchTraversal {
    frame_ceiling: usize,
    cursor: Option<ReclaimCursor>,
    watch: WatchMode,
}

fn stage_batch(
    scope: RowScope,
    paths: &SpacePaths,
    keys: &dyn SubjectDataKeys,
    traversal: BatchTraversal,
    transaction: ReclaimRead,
    hooks: &mut ReclaimHooks<'_, impl FnMut(Stage)>,
) -> Result<StagedBatch, ReclaimError> {
    let BatchTraversal {
        frame_ceiling,
        cursor,
        watch,
    } = traversal;
    let ReclaimRead {
        snapshot,
        tip,
        mark,
    } = transaction;
    let uncertified = |report| Ok(StagedBatch::Uncertified { report });
    let placements = References::open(&snapshot, scope)?;
    let active_path = paths.vector_segment(tip.sequence);
    let active_len = match fs::symlink_metadata(&active_path) {
        Ok(metadata) if metadata.is_file() => Some(metadata.len()),
        Ok(_) => return Err(PipelineError::InvalidSegmentFile { path: active_path }.into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound && tip == Tip::empty() => None,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(PipelineError::MissingActiveSegment {
                sequence: tip.sequence,
                highest: None,
            }
            .into());
        }
        Err(error) => return Err(error.into()),
    };
    let mut cursor = match cursor {
        Some(cursor) => cursor,
        None => ReclaimCursor::start(&placements)?,
    };
    let source_at_entry = cursor.segment;
    let batch = match read_batch(paths, scope, tip, &placements, &mut cursor, frame_ceiling)? {
        Ok(batch) => batch,
        Err(report) => return uncertified(report),
    };
    if let Some(sequence) = source_at_entry.filter(|_| source_at_entry != cursor.segment) {
        cursor.revisit_retirement(sequence);
    }
    let mut report = ReclaimReport {
        active_sequence: tip.sequence,
        frames_examined: batch.examined,
        frames_dropped_unopened: batch.dropped,
        dead_frame_sealed_bytes_omitted_from_replacement: batch.dead_bytes,
        restart_required: cursor.refused,
        ..Default::default()
    };
    let mut pointers = BTreeMap::new();
    let mut frames: BTreeMap<(u64, u64), Vec<LiveRow>> = BTreeMap::new();
    for LiveRef {
        owner,
        pointer,
        subject,
    } in batch.rows
    {
        let subject = match (pointer.sealed_under, subject) {
            (SealedUnder::Space, None) => None,
            (SealedUnder::Subject, Some(subject)) => Some(subject),
            _ => {
                return uncertified(refused_batch(
                    &cursor,
                    tip,
                    pointer,
                    None,
                    FrameRefusalReason::PointerSealingIdentity,
                ))
            }
        };
        let key = FrameKey {
            space: scope.space(),
            subject,
        };
        pointers.insert(owner, (pointer, key));
        frames
            .entry((pointer.segment, pointer.frame_offset))
            .or_default()
            .push((owner, pointer, key));
    }
    let selected_segments: BTreeSet<_> = pointers.values().map(|(p, _)| p.segment).collect();
    let crypto = FrameCrypto::new(scope, keys);
    let mut groups: Vec<Group> = Vec::new();
    for (&sequence, stored) in &batch.frames {
        for frame in stored {
            let Some(wanted) = frames.remove(&(sequence, frame.offset)) else {
                report.frames_dropped_unopened += 1;
                report.dead_frame_sealed_bytes_omitted_from_replacement +=
                    frame.sealed.len() as u64;
                continue;
            };
            let (owner, pointer, key) = wanted[0];
            let class = owner.class();
            let index = Some(frame.frame_index);
            if wanted.iter().any(|(other, _, _)| other.class() != class) {
                return uncertified(refused_batch(
                    &cursor,
                    tip,
                    pointer,
                    index,
                    FrameRefusalReason::ConflictingFrameClasses,
                ));
            }
            if wanted.iter().any(|(_, _, other)| *other != key) {
                return uncertified(refused_batch(
                    &cursor,
                    tip,
                    pointer,
                    index,
                    FrameRefusalReason::ConflictingSealingKeys,
                ));
            }
            let body = match crypto.open(
                key,
                FrameBinding {
                    segment: sequence,
                    frame_index: frame.frame_index,
                    class: class.name(),
                },
                &frame.nonce,
                &frame.sealed,
            ) {
                Ok(body) => body,
                Err(error) => {
                    return uncertified(refused_batch(
                        &cursor,
                        tip,
                        pointer,
                        index,
                        FrameRefusalReason::Open(error),
                    ))
                }
            };
            let ids = match row_ids(&body) {
                Ok(ids) => ids,
                Err(error) => {
                    return uncertified(refused_batch(
                        &cursor,
                        tip,
                        pointer,
                        index,
                        FrameRefusalReason::FrameBody(error),
                    ))
                }
            };
            for &(owner, p, _) in &wanted {
                if ids.get(usize::from(p.row_index())) != Some(&owner.row_id()) {
                    return uncertified(refused_batch(
                        &cursor,
                        tip,
                        p,
                        index,
                        FrameRefusalReason::PointerRowIdentity,
                    ));
                }
            }
            let group = match groups
                .iter()
                .position(|group| group.class == class && group.key == key)
            {
                Some(group) => group,
                None => {
                    groups.push(Group {
                        class,
                        key,
                        bodies: Vec::new(),
                        rewritten: Vec::new(),
                        live: pointers
                            .iter()
                            .filter_map(|(&owner, (_, sealing))| {
                                (owner.class() == class && *sealing == key)
                                    .then_some(owner.row_id())
                            })
                            .collect(),
                        occurrences: BTreeMap::new(),
                        selected: BTreeMap::new(),
                    });
                    groups.len() - 1
                }
            };
            for (row_index, &id) in ids.iter().enumerate() {
                if !groups[group].live.contains(&id) {
                    continue;
                }
                let (p, _) = pointers[&class.owner(id)];
                let occurrence = groups[group].occurrences.entry(id).or_default();
                let ordinal = *occurrence;
                *occurrence += 1;
                if p.segment == sequence
                    && p.frame_offset == frame.offset
                    && usize::from(p.row_index()) == row_index
                {
                    groups[group].selected.insert(id, ordinal);
                }
            }
            groups[group].bodies.push(body);
        }
    }
    if let Some(wanted) = frames.values().next() {
        return uncertified(refused_batch(
            &cursor,
            tip,
            wanted[0].1,
            None,
            FrameRefusalReason::InvalidFrameBoundary,
        ));
    }
    for group in &mut groups {
        let (rewritten, accounting) =
            plan_rewrite(&group.bodies, &group.live, CompactionIntent::Erase)
                .expect("all input bodies validated before planning");
        group.rewritten = rewritten;
        add_report(&mut report.compaction, accounting);
    }
    let last_referenced = placements.last_segment()?;
    let first_referenced = placements.first_segment(0, last_referenced.unwrap_or(0))?;
    let any_referenced = last_referenced.is_some();
    let located_on_active =
        first_referenced == Some(tip.sequence) && last_referenced == Some(tip.sequence);
    let successor = tip.sequence.checked_add(1);
    if let Some(sequence) = successor {
        let path = paths.vector_segment(sequence);
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.is_file() => {
                if placements.first_segment(sequence, sequence)?.is_some() {
                    return Err(ReclaimError::ReferencedSuccessor(sequence));
                }
                if VectorSegment::retire(paths, scope.space(), sequence)? {
                    report.segments_retired.push(sequence);
                }
            }
            Ok(_) => return Err(PipelineError::InvalidSegmentFile { path }.into()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    let empty_active =
        tip.frames == 0 && active_len.is_none_or(|length| length == SEGMENT_HEADER_BYTES as u64);
    let clean = cursor.segment.is_none()
        && (any_referenced || empty_active)
        && (batch.examined == 0
            || (located_on_active
                && (!any_referenced || selected_segments.contains(&tip.sequence))
                && report.frames_dropped_unopened == 0
                && groups.iter().all(|group| group.bodies == group.rewritten)));
    let expected_watch = if matches!(watch, WatchMode::Track) && !cursor.refused {
        Some(read_watch(&snapshot, scope)?)
    } else {
        None
    };
    if clean {
        let retirement = Retirement::plan(
            cursor,
            tip,
            BTreeSet::new(),
            &placements,
            report.segments_retired.len(),
            mark,
        )?;
        report.compaction = CompactionReport::default();
        return Ok(StagedBatch::Clean {
            report,
            pointers: pointers
                .into_iter()
                .map(|(owner, (old, key))| PlannedPointer { owner, old, key })
                .collect(),
            watch: expected_watch.map(|expected| WatchArm {
                expected,
                active_len: active_len.unwrap_or(0),
            }),
            retirement,
        });
    }
    let sequence = successor.ok_or(ReclaimError::SequenceExhausted(tip.sequence))?;
    if let Some(&source) = selected_segments.first() {
        cursor.revisit_retirement(source);
    }
    let mut replacement = ReclaimSegment::create(paths, scope.space(), sequence)?;
    let mut updated = Vec::new();
    let mut replacement_tip = Tip {
        sequence,
        frames: 0,
        rows: 0,
    };
    for group in groups {
        let mut occurrences: BTreeMap<u128, usize> = BTreeMap::new();
        for body in group.rewritten {
            let (nonce, sealed) = crypto.seal(
                group.key,
                FrameBinding {
                    segment: sequence,
                    frame_index: replacement_tip.frames,
                    class: group.class.name(),
                },
                &body,
            )?;
            let offset = replacement.append_sealed(&nonce, &sealed)?;
            let ids = row_ids(&body).expect("planned body is valid");
            replacement_tip = replacement_tip.appended(ids.len() as u64);
            for (row_index, id) in ids.into_iter().enumerate() {
                let occurrence = occurrences.entry(id).or_default();
                let ordinal = *occurrence;
                *occurrence += 1;
                if group.selected.get(&id) != Some(&ordinal) {
                    continue;
                }
                let owner = group.class.owner(id);
                let (old, key) = pointers[&owner];
                let pointer =
                    VectorPointer::new(sequence, offset, row_index as u16, old.sealed_under)
                        .expect("planner bounds frame rows");
                updated.push((PlannedPointer { owner, old, key }, pointer));
            }
        }
    }
    let retirement = Retirement::plan(
        cursor,
        replacement_tip,
        selected_segments,
        &placements,
        report.segments_retired.len(),
        mark,
    )?;
    drop(placements);
    drop(snapshot);
    // Sync the replacement, publish its tip, commit pointers, then retire later.
    replacement.finish(&mut *hooks.sync_replacement)?;
    (hooks.stage)(Stage::ReplacementSynced);
    let watch = expected_watch
        .map(|expected| {
            SweepSnapshot::active_len(paths, replacement_tip).map(|active_len| WatchArm {
                expected,
                active_len,
            })
        })
        .transpose()?;
    write_tip(paths, replacement_tip)?;
    (hooks.stage)(Stage::TipPublished);
    report.active_sequence = sequence;
    report.frames_rewritten = report.compaction.frames_read;
    Ok(StagedBatch::Rewritten {
        report,
        pointers: updated,
        watch,
        retirement,
    })
}

struct BatchFrames {
    frames: BTreeMap<u64, Vec<SegmentFrame>>,
    rows: Vec<LiveRef>,
    examined: u64,
    dropped: u64,
    dead_bytes: u64,
}

fn refused_batch(
    cursor: &ReclaimCursor,
    tip: Tip,
    pointer: VectorPointer,
    index: Option<u64>,
    reason: FrameRefusalReason,
) -> ReclaimReport {
    let mut next = cursor.clone();
    next.refused = true;
    ReclaimReport {
        next_batch: Some(next),
        restart_required: true,
        ..refused(tip, pointer, index, reason)
    }
}

enum SegmentReadError {
    Pointer(ReclaimError),
    Framing(FrameRefusalReason),
}

impl From<ReclaimError> for SegmentReadError {
    fn from(error: ReclaimError) -> Self {
        Self::Pointer(error)
    }
}

impl From<io::Error> for SegmentReadError {
    fn from(error: io::Error) -> Self {
        Self::Framing(error.into())
    }
}

impl From<FrameRefusalReason> for SegmentReadError {
    fn from(reason: FrameRefusalReason) -> Self {
        Self::Framing(reason)
    }
}

fn read_batch(
    paths: &SpacePaths,
    scope: RowScope,
    tip: Tip,
    placements: &References<'_>,
    cursor: &mut ReclaimCursor,
    ceiling: usize,
) -> Result<Result<BatchFrames, ReclaimReport>, ReclaimError> {
    let mut batch = BatchFrames {
        frames: BTreeMap::new(),
        rows: Vec::new(),
        examined: 0,
        dropped: 0,
        dead_bytes: 0,
    };
    let frame_limit = u64::try_from(ceiling).unwrap_or(u64::MAX);
    for _ in 0..ceiling {
        let Some(sequence) = cursor.segment.filter(|_| batch.examined < frame_limit) else {
            break;
        };
        let representative = placements.representative(sequence)?.unwrap_or_else(|| {
            VectorPointer::new(sequence, cursor.offset, 0, SealedUnder::Space)
                .expect("zero row index is valid")
        });
        let mut read = || -> Result<Option<ReclaimReport>, SegmentReadError> {
            if sequence > tip.sequence {
                return Err(FrameRefusalReason::UnpublishedSegment.into());
            }
            let mut file = fs::File::open(paths.vector_segment(sequence))?;
            let length = file.metadata()?.len();
            let mut raw = [0; SEGMENT_HEADER_BYTES];
            file.read_exact(&mut raw)?;
            let header = SegmentHeader::from_bytes(&raw).map_err(FrameRefusalReason::from)?;
            header
                .accept(*scope.space().0.as_bytes())
                .map_err(FrameRefusalReason::from)?;
            if header.sequence != sequence {
                return Err(FrameRefusalReason::SegmentSequence.into());
            }
            if cursor.offset == SEGMENT_HEADER_BYTES as u64 {
                if let Some(pointer) = placements.first_at_or_after(sequence, 0)? {
                    if pointer.frame_offset < cursor.offset {
                        cursor.advance_segment(sequence, placements)?;
                        return Ok(Some(refused_batch(
                            cursor,
                            tip,
                            pointer,
                            None,
                            FrameRefusalReason::InvalidFrameBoundary,
                        )));
                    }
                }
            }
            if cursor.offset > length {
                return Err(FrameRefusalReason::InvalidFrameBoundary.into());
            }
            while cursor.offset < length && batch.examined < frame_limit {
                let offset = cursor.offset;
                let frame_index = cursor.frame_index;
                file.seek(SeekFrom::Start(offset))?;
                let mut nonce = [0; FRAME_NONCE_BYTES];
                let mut size = [0; FRAME_LEN_BYTES];
                file.read_exact(&mut nonce)?;
                file.read_exact(&mut size)?;
                let size = u32::from_le_bytes(size) as usize;
                let next = offset
                    .checked_add((FRAME_NONCE_BYTES + FRAME_LEN_BYTES) as u64)
                    .and_then(|offset| offset.checked_add(size as u64))
                    .filter(|&end| end <= length)
                    .ok_or(FrameRefusalReason::TruncatedPayload)?;
                let (rows, overflow) = placements.frame_rows(sequence, offset, next)?;
                cursor.offset = next;
                cursor.frame_index += 1;
                batch.examined += 1;
                if let Some(pointer) = rows
                    .iter()
                    .map(|row| row.pointer)
                    .chain(overflow)
                    .find(|pointer| pointer.frame_offset != offset)
                {
                    return Ok(Some(refused_batch(
                        cursor,
                        tip,
                        pointer,
                        None,
                        FrameRefusalReason::InvalidFrameBoundary,
                    )));
                }
                if let Some(pointer) = overflow {
                    return Ok(Some(refused_batch(
                        cursor,
                        tip,
                        pointer,
                        Some(frame_index),
                        FrameRefusalReason::PointerRowIdentity,
                    )));
                }
                if rows.is_empty() {
                    batch.dropped += 1;
                    batch.dead_bytes += size as u64;
                    continue;
                }
                let mut sealed = vec![0; size];
                file.read_exact(&mut sealed)?;
                batch.rows.extend(rows);
                batch
                    .frames
                    .entry(sequence)
                    .or_default()
                    .push(SegmentFrame {
                        frame_index,
                        offset,
                        nonce,
                        sealed,
                    });
            }
            if cursor.offset == length {
                if let Some(pointer) = placements.first_at_or_after(sequence, length)? {
                    cursor.advance_segment(sequence, placements)?;
                    return Ok(Some(refused_batch(
                        cursor,
                        tip,
                        pointer,
                        None,
                        FrameRefusalReason::InvalidFrameBoundary,
                    )));
                }
                if sequence == tip.sequence && cursor.frame_index != tip.frames {
                    return Err(FrameRefusalReason::AppenderRecoveryRequired.into());
                }
                cursor.advance_segment(sequence, placements)?;
            }
            Ok(None)
        };
        match read() {
            Ok(None) => {}
            Ok(Some(report)) => return Ok(Err(report)),
            Err(SegmentReadError::Pointer(error)) => return Err(error),
            Err(SegmentReadError::Framing(reason)) => {
                cursor.advance_segment(sequence, placements)?;
                return Ok(Err(refused_batch(
                    cursor,
                    tip,
                    representative,
                    None,
                    reason,
                )));
            }
        }
    }
    Ok(Ok(batch))
}

fn refused(
    tip: Tip,
    pointer: VectorPointer,
    frame_index: Option<u64>,
    reason: FrameRefusalReason,
) -> ReclaimReport {
    ReclaimReport {
        active_sequence: tip.sequence,
        refused_frame: Some(FrameRefusal {
            segment: pointer.segment,
            frame_offset: pointer.frame_offset,
            frame_index,
            reason,
        }),
        ..Default::default()
    }
}

fn add_report(total: &mut CompactionReport, next: CompactionReport) {
    total.frames_read += next.frames_read;
    total.frames_skipped += next.frames_skipped;
    total.frames_written += next.frames_written;
    total.frames_passed_through += next.frames_passed_through;
    total.rows_kept += next.rows_kept;
    total.rows_dropped += next.rows_dropped;
    total.bytes_reclaimed += next.bytes_reclaimed;
}

fn retirement_range(cursor: &ReclaimCursor, active: u64, retired: usize) -> (u64, u64) {
    let start = cursor.retire_from.min(active);
    let remaining = RETIREMENT_BUDGET - retired as u64;
    (start, start.saturating_add(remaining).min(active))
}

/// Which unreferenced segments a retirement page may unlink.
#[derive(Clone, Copy, Debug)]
enum Removal<'a> {
    /// The pass-start snapshot is durable and no backup is copying: every
    /// candidate except the segments referenced when the pass began.
    Admitted { protected: &'a BTreeSet<u64> },
    /// A pointer change may be missing from the durable root, or a backup is
    /// copying the shard: every candidate stays pending for a later page.
    Deferred,
}

impl Removal<'_> {
    fn keeps(self, sequence: u64) -> bool {
        match self {
            Self::Admitted { protected } => protected.contains(&sequence),
            Self::Deferred => true,
        }
    }
}

fn retire_page(
    paths: &SpacePaths,
    placements: &References<'_>,
    cursor: &ReclaimCursor,
    active: u64,
    removal: Removal<'_>,
    report: &mut ReclaimReport,
    sync_directory: fn(&fs::File) -> io::Result<()>,
) -> Result<u64, ReclaimError> {
    let retired_before = report.segments_retired.len();
    let (start, end) = retirement_range(cursor, active, retired_before);
    let mut next = end;
    for sequence in start..end {
        if cursor.segment == Some(sequence) {
            continue;
        }
        let path = paths.vector_segment(sequence);
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.is_file() => {}
            Ok(_) => return Err(PipelineError::InvalidSegmentFile { path }.into()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(SegmentError::from(error).into()),
        }
        if placements.first_segment(sequence, sequence)?.is_some() {
            continue;
        }
        if removal.keeps(sequence) {
            next = next.min(sequence);
            report.segments_superseded_pending_retirement.push(sequence);
            continue;
        }
        match fs::remove_file(path) {
            Ok(()) => report.segments_retired.push(sequence),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(SegmentError::from(error).into()),
        }
    }

    match fs::File::open(paths.vectors()) {
        Ok(directory) => sync_directory(&directory).map_err(SegmentError::from)?,
        Err(error)
            if error.kind() == io::ErrorKind::NotFound
                && report.segments_retired.len() == retired_before => {}
        Err(error) => return Err(SegmentError::from(error).into()),
    }
    Ok(next)
}

#[cfg(test)]
fn sequences(paths: &SpacePaths) -> Result<Vec<u64>, ReclaimError> {
    let entries = match fs::read_dir(paths.vectors()) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut sequences = Vec::new();
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("vec") {
            continue;
        }
        let sequence = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| stem.parse::<u64>().ok())
            .filter(|&sequence| path == paths.vector_segment(sequence))
            .ok_or_else(|| PipelineError::InvalidSegmentName { path: path.clone() })?;
        if !entry.file_type()?.is_file() {
            return Err(PipelineError::InvalidSegmentFile { path }.into());
        }
        sequences.push(sequence);
    }
    sequences.sort_unstable();
    Ok(sequences)
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use brain_core::{
        MemoryKind, NamespaceId, SessionId, SpaceId, SubjectId, TrustTier, VECTOR_DIM,
    };
    use brain_storage::frames::pipeline::{open_frame, FrameAppender};
    use brain_storage::frames::{decode_body, encode_body, FRAME_MAX_ROWS};
    use redb::ReadableTable;

    use crate::memory_vector_pointer_remove;
    use crate::tables::entity_mention::MintingFixtureKeys;
    use crate::tables::memory::{
        flags, memory_scope_index_put, MemoryMetadata, MemorySubject, MEMORIES_TABLE,
    };
    use crate::tables::vector_pointer::observe_placement_keys;

    use super::*;

    const SUBJECT: SubjectId = SubjectId::from_bytes([2; 16]);

    struct Fixture {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        paths: SpacePaths,
        scope: RowScope,
        keys: MintingFixtureKeys,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
            let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
            let paths = SpacePaths::at(dir.path(), scope.space());
            Self {
                _dir: dir,
                db,
                paths,
                scope,
                keys: MintingFixtureKeys::new(),
            }
        }

        fn key(&self, subject: Option<SubjectId>) -> FrameKey {
            FrameKey {
                space: self.scope.space(),
                subject,
            }
        }

        fn id(n: u64) -> MemoryId {
            MemoryId::pack(0, n, 0)
        }

        fn vector(n: u64) -> [f32; VECTOR_DIM] {
            std::array::from_fn(|lane| n as f32 + lane as f32 * 0.125)
        }

        fn add_frame(&self, subject: Option<SubjectId>, ids: &[u64]) -> Vec<u8> {
            let tip = read_tip(&self.paths).unwrap();
            let mut segment =
                VectorSegment::open(&self.paths, self.scope.space(), tip.sequence).unwrap();
            let rows: Vec<_> = ids
                .iter()
                .map(|&n| (Self::id(n).raw(), Self::vector(n)))
                .collect();
            let body = encode_body(&rows).unwrap();
            let (nonce, sealed) = FrameCrypto::new(self.scope, &self.keys)
                .seal(
                    self.key(subject),
                    FrameBinding {
                        segment: tip.sequence,
                        frame_index: tip.frames,
                        class: MEMORY_CLASS,
                    },
                    &body,
                )
                .unwrap();
            let offset = segment.append_sealed(&nonce, &sealed).unwrap();
            write_tip(
                &self.paths,
                Tip {
                    frames: tip.frames + 1,
                    rows: tip.rows + rows.len() as u64,
                    ..tip
                },
            )
            .unwrap();
            drop(segment);
            let wtxn = self.db.write_txn().unwrap();
            for (row_index, &n) in ids.iter().enumerate() {
                let pointer = VectorPointer::new(
                    tip.sequence,
                    offset,
                    row_index as u16,
                    if subject.is_some() {
                        SealedUnder::Subject
                    } else {
                        SealedUnder::Space
                    },
                )
                .unwrap();
                self.insert_placement(&wtxn, n, subject, pointer);
            }
            wtxn.commit().unwrap();
            sealed
        }

        fn insert_placement(
            &self,
            wtxn: &redb::WriteTransaction,
            n: u64,
            subject: Option<SubjectId>,
            pointer: VectorPointer,
        ) {
            let id = Self::id(n);
            let row = MemoryMetadata::new_active(
                id,
                NamespaceId::SYSTEM,
                self.scope.space(),
                SessionId::NONE,
                id.slot(),
                id.version(),
                subject.map(|subject| MemorySubject::new(subject).unwrap()),
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                4,
                1,
            );
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(id.to_be_bytes(), row)
                .unwrap();
            memory_scope_index_put(
                wtxn,
                self.scope.namespace_id,
                self.scope.space_id_bytes,
                id.to_be_bytes(),
            )
            .unwrap();
            memory_vector_pointer_put(wtxn, id, pointer).unwrap();
        }

        fn forget(&self, n: u64, hard: bool) {
            let id = Self::id(n);
            let wtxn = self.db.write_txn().unwrap();
            {
                let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
                let mut row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
                row.flags &= !flags::ACTIVE;
                if hard {
                    row.flags |= flags::HARD_FORGOTTEN;
                }
                memories.insert(id.to_be_bytes(), row).unwrap();
            }
            if hard {
                memory_vector_pointer_remove(&wtxn, id).unwrap();
            }
            wtxn.commit().unwrap();
        }

        fn pointer(&self, n: u64) -> Option<VectorPointer> {
            memory_vector_pointer_get(&self.db.read_txn().unwrap(), Self::id(n)).unwrap()
        }

        fn assert_vector(&self, n: u64) {
            let snapshot = self.db.read_txn().unwrap();
            let pointer = memory_vector_pointer_get(&snapshot, Self::id(n))
                .unwrap()
                .unwrap();
            let row = snapshot
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(Self::id(n).to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            let segment =
                VectorSegment::open_read_only(&self.paths, self.scope.space(), pointer.segment)
                    .unwrap();
            let body = open_frame(
                &segment,
                &FrameCrypto::new(self.scope, &self.keys),
                self.key(row.subject()),
                pointer.frame_offset,
                MEMORY_CLASS,
            )
            .unwrap();
            assert_eq!(
                decode_body(&body).unwrap()[usize::from(pointer.row_index())],
                (Self::id(n).raw(), Self::vector(n))
            );
        }

        fn reclaim(&self) -> ReclaimReport {
            let report =
                reclaim_memory_frames(&self.db, self.scope, &self.paths, &self.keys).unwrap();
            assert!(report.refused_frame.is_none(), "{report:?}");
            report
        }

        fn crash(&self, stage: Stage) {
            let interrupted = catch_unwind(AssertUnwindSafe(|| {
                reclaim_with_hook(&self.db, self.scope, &self.paths, &self.keys, |at| {
                    if at == stage {
                        panic!("simulated crash");
                    }
                })
                .unwrap();
            }));
            assert!(interrupted.is_err());
        }

        fn assert_seal_absent(&self, seal: &[u8]) {
            for sequence in sequences(&self.paths).unwrap() {
                let bytes = fs::read(self.paths.vector_segment(sequence)).unwrap();
                assert!(!bytes.windows(seal.len()).any(|window| window == seal));
            }
        }

        fn reopen_appender(&self) {
            drop(
                FrameAppender::open(self.paths.clone(), self.scope.space(), MEMORY_CLASS).unwrap(),
            );
        }
    }

    impl Fixture {
        fn batch(&self, ceiling: usize, cursor: Option<ReclaimCursor>) -> ReclaimReport {
            reclaim_memory_frames_bounded(
                &self.db,
                self.scope,
                &self.paths,
                &self.keys,
                ceiling,
                cursor,
            )
            .unwrap()
        }

        fn finish_batches(&self, ceiling: usize, mut cursor: Option<ReclaimCursor>) {
            for _ in 0..32 {
                let report = self.batch(ceiling, cursor);
                assert!(report.refused_frame.is_none(), "{report:?}");
                assert!(!report.restart_required);
                assert!(report.frames_examined <= ceiling as u64);
                if report.space_complete {
                    assert!(report.next_batch.is_none());
                    assert!(report.segments_superseded_pending_retirement.is_empty());
                    return;
                }
                cursor = Some(report.next_batch.expect("unfinished sweep has a cursor"));
            }
            panic!("bounded sweep did not finish");
        }

        fn disk_state(&self) -> (Vec<u8>, Vec<(u64, Vec<u8>)>) {
            (
                fs::read(self.paths.tip()).unwrap(),
                sequences(&self.paths)
                    .unwrap()
                    .into_iter()
                    .map(|s| (s, fs::read(self.paths.vector_segment(s)).unwrap()))
                    .collect(),
            )
        }

        fn installed_rows(&self) -> Vec<(u128, Vec<f32>)> {
            let mut rows = Vec::new();
            for sequence in sequences(&self.paths).unwrap() {
                let segment =
                    VectorSegment::open_read_only(&self.paths, self.scope.space(), sequence)
                        .unwrap();
                for frame in segment.read_all().unwrap() {
                    let body = open_frame(
                        &segment,
                        &FrameCrypto::new(self.scope, &self.keys),
                        self.key(None),
                        frame.offset,
                        MEMORY_CLASS,
                    )
                    .unwrap();
                    rows.extend(
                        decode_body(&body)
                            .unwrap()
                            .into_iter()
                            .map(|(id, vector)| (id, vector.to_vec())),
                    );
                }
            }
            rows.sort_by_key(|(id, _)| *id);
            rows
        }
    }

    fn stage_dirty_fixture(subject: Option<SubjectId>) -> (Fixture, StagedReclaim) {
        let f = Fixture::new();
        f.add_frame(subject, &[1, 2]);
        f.forget(2, true);
        let tip = read_tip(&f.paths).unwrap();
        let wtxn = f.db.write_txn().unwrap();
        SweepSnapshot::arm(
            &wtxn,
            f.scope,
            tip,
            SweepSnapshot::active_len(&f.paths, tip).unwrap(),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let staged = plan_and_stage(&f.db, f.scope, &f.paths, &f.keys, 64, None).unwrap();
        assert_eq!(read_tip(&f.paths).unwrap().sequence, tip.sequence + 1);
        (f, staged)
    }

    fn row(f: &Fixture, id: MemoryId) -> Option<MemoryMetadata> {
        f.db.read_txn()
            .unwrap()
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(id.to_be_bytes())
            .unwrap()
            .map(|row| row.value())
    }

    fn assert_reclaim_restarts_after_change(
        f: &Fixture,
        staged: StagedReclaim,
        skipped_changed: u64,
        skipped_gone: u64,
    ) {
        let before = read_watch(&f.db.read_txn().unwrap(), f.scope).unwrap();
        assert_eq!(
            before.as_ref().unwrap().state(),
            ReclaimWatchState::Invalidated
        );
        let TrackedReclaim::Ran {
            report,
            snapshot: None,
            continuation: SweepContinuation::Restarted,
        } = staged
            .commit(&f.db)
            .unwrap()
            .finish(&f.db, &f.paths)
            .unwrap()
        else {
            panic!("a changed batch must leave coverage uncertified");
        };
        assert!(report.restart_required);
        assert!(!report.space_complete);
        assert_eq!(report.skipped_changed, skipped_changed);
        assert_eq!(report.skipped_gone, skipped_gone);
        assert_eq!(
            read_watch(&f.db.read_txn().unwrap(), f.scope).unwrap(),
            before
        );
    }

    fn assert_reclaim_visits_again(f: &Fixture) {
        let tip = read_tip(&f.paths).unwrap();
        let TrackedReclaim::Ran {
            report,
            continuation: SweepContinuation::Restarted,
            ..
        } = reclaim_memory_frames_tracked(&f.db, f.scope, &f.paths, &f.keys, 64, None).unwrap()
        else {
            panic!("the space must start a fresh pass");
        };
        assert!(report.refused_frame.is_some() || report.active_sequence > tip.sequence);
    }

    #[test]
    fn reclaim_commit_keeps_hard_forgotten_pointer_absent() {
        let (f, staged) = stage_dirty_fixture(None);
        f.forget(1, true);
        assert_reclaim_restarts_after_change(&f, staged, 0, 1);
        assert_eq!(f.pointer(1), None);
        assert_ne!(
            row(&f, Fixture::id(1)).unwrap().flags & flags::HARD_FORGOTTEN,
            0
        );
        assert_reclaim_visits_again(&f);
    }

    #[test]
    fn reclaim_commit_keeps_reclaimed_slot_absent() {
        let (f, staged) = stage_dirty_fixture(None);
        let id = Fixture::id(1);
        f.db.apply_reclaim(
            1,
            &brain_storage::wal::payload::ReclaimPayload {
                slot_id: id.slot(),
                old_version: id.version(),
                new_version: id.version() + 1,
                memory_id: id,
                at_unix_nanos: 1,
            },
        )
        .unwrap();
        assert_reclaim_restarts_after_change(&f, staged, 0, 1);
        assert_eq!(f.pointer(1), None);
        assert!(row(&f, id).is_none());
        assert_reclaim_visits_again(&f);
    }

    #[test]
    fn reclaim_commit_keeps_erased_subject_unattributed() {
        let (f, staged) = stage_dirty_fixture(Some(SUBJECT));
        assert!(f.keys.destroy_subject(SUBJECT));
        let old = f.pointer(1).unwrap();
        let id = Fixture::id(1);
        let wtxn = f.db.statement_write_txn().unwrap();
        let erased = crate::entity::erasure::subject_erase_phase1_live_store(
            &wtxn, None, &f.keys, f.scope, SUBJECT,
        )
        .unwrap();
        assert!(erased.affected_memory_ids.contains(&id));
        wtxn.commit().unwrap();
        assert_reclaim_restarts_after_change(&f, staged, 1, 0);
        assert_eq!(f.pointer(1), Some(old));
        assert_eq!(row(&f, id).unwrap().subject(), None);
        assert_reclaim_visits_again(&f);
    }

    #[test]
    fn reclaim_clean_stage_does_not_rearm_a_changed_watch() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let tip = read_tip(&f.paths).unwrap();
        let wtxn = f.db.write_txn().unwrap();
        let previous = SweepSnapshot::arm(
            &wtxn,
            f.scope,
            tip,
            SweepSnapshot::active_len(&f.paths, tip).unwrap(),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let staged = plan_and_stage(&f.db, f.scope, &f.paths, &f.keys, 64, None).unwrap();
        assert_eq!(read_tip(&f.paths).unwrap(), tip);

        let wtxn = f.db.write_txn().unwrap();
        crate::tables::vector_pointer::mark_reclaim_identity_changed(&wtxn, f.scope).unwrap();
        wtxn.commit().unwrap();

        assert_reclaim_restarts_after_change(&f, staged, 0, 0);
        let next = reclaim_memory_frames_tracked(
            &f.db,
            f.scope,
            &f.paths,
            &f.keys,
            64,
            Some(TrackedProgress::Complete {
                snapshot: &previous,
            }),
        )
        .unwrap();
        assert!(matches!(
            next,
            TrackedReclaim::Ran {
                continuation: SweepContinuation::Restarted,
                ..
            }
        ));
    }

    #[test]
    fn reclaim_staging_allows_another_space_write_and_syncs_one_replacement() {
        use std::sync::mpsc;
        use std::time::Duration;

        let f = Fixture::new();
        f.add_frame(None, &[1]);
        f.add_frame(None, &[2]);
        f.add_frame(Some(SUBJECT), &[3]);
        f.forget(2, true);
        let (ready, start) = mpsc::channel();
        let (committed, written) = mpsc::channel();
        let mut syncs = 0;
        std::thread::scope(|threads| {
            let db = &f.db;
            let namespace = f.scope.namespace();
            threads.spawn(move || {
                start.recv_timeout(Duration::from_secs(5)).unwrap();
                let wtxn = db.write_txn().unwrap();
                let other_space = SpaceId::from([0x7f; 16]);
                {
                    use crate::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
                    wtxn.open_table(SPACES_TABLE)
                        .unwrap()
                        .insert(
                            space_key(namespace.raw(), *other_space.0.as_bytes()),
                            SpaceMetadata::new(1, "other space".into(), None),
                        )
                        .unwrap();
                }
                wtxn.commit().unwrap();
                let _ = committed.send(());
            });
            let report = reclaim_bounded_with_hooks(
                &f.db,
                f.scope,
                &f.paths,
                &f.keys,
                64,
                None,
                ReclaimHooks {
                    stage: |_| {},
                    sync_directory: fs::File::sync_all,
                    sync_replacement: &mut |file| {
                        syncs += 1;
                        ready.send(()).unwrap();
                        written
                            .recv_timeout(Duration::from_secs(5))
                            .map_err(io::Error::other)?;
                        file.sync_all()
                    },
                },
            )
            .unwrap();
            assert_eq!(report.frames_rewritten, 2);
        });
        assert_eq!(syncs, 1);
        assert_eq!(read_tip(&f.paths).unwrap().frames, 2);
        f.assert_vector(1);
        f.assert_vector(3);
    }

    #[test]
    fn below_ceiling_publishes_a_whole_batch_and_preserves_every_pointer() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.add_frame(None, &[3, 4]);
        f.forget(2, true);
        f.forget(4, true);
        let old = f.pointer(3).unwrap();
        let report = f.batch(1, None);
        assert_eq!(report.frames_examined, 1);
        assert_eq!(report.frames_rewritten, 1);
        assert!(!report.space_complete);
        assert!(report.next_batch.is_some());
        assert_ne!(f.pointer(1).unwrap().segment, old.segment);
        assert_eq!(f.pointer(3), Some(old));
        assert_eq!(read_tip(&f.paths).unwrap().sequence, report.active_sequence);
        assert!(f.paths.vector_segment(report.active_sequence).exists());
        for id in [1, 3] {
            f.assert_vector(id);
        }
        assert!(f.pointer(2).is_none());
        assert!(f.pointer(4).is_none());
    }

    #[test]
    fn successive_batches_have_the_same_erased_rows_and_vectors_as_unbounded() {
        let bounded = Fixture::new();
        let unbounded = Fixture::new();
        for f in [&bounded, &unbounded] {
            f.add_frame(None, &[1, 2]);
            f.add_frame(None, &[3]);
            f.add_frame(None, &[4, 5]);
            for id in [2, 3, 5] {
                f.forget(id, true);
            }
        }
        let first = bounded.batch(1, None);
        assert_eq!(first.compaction.rows_kept, 1);
        assert_eq!(first.compaction.rows_dropped, 1);
        bounded.assert_vector(1);
        bounded.assert_vector(4);
        bounded.finish_batches(1, first.next_batch);
        unbounded.reclaim();
        assert!(unbounded.reclaim().space_complete);
        assert_eq!(bounded.installed_rows(), unbounded.installed_rows());
        for f in [&bounded, &unbounded] {
            for id in [1, 4] {
                f.assert_vector(id);
            }
            for id in [2, 3, 5] {
                assert!(f.pointer(id).is_none());
            }
            let referenced: BTreeSet<_> = [1, 4].map(|id| f.pointer(id).unwrap().segment).into();
            assert!(sequences(&f.paths)
                .unwrap()
                .iter()
                .all(|s| referenced.contains(s)));
        }
    }

    #[test]
    fn above_ceiling_completes_clean_space_and_dirty_space_after_reader_retirement() {
        let clean = Fixture::new();
        clean.add_frame(None, &[1]);
        let report = clean.batch(8, None);
        assert!(report.space_complete);
        assert!(report.next_batch.is_none());
        assert!(report.segments_superseded_pending_retirement.is_empty());

        let dirty = Fixture::new();
        dirty.add_frame(None, &[1, 2]);
        dirty.forget(2, true);
        let report = dirty.batch(8, None);
        assert_eq!(report.frames_examined, 1);
        assert!(!report.space_complete);
        assert_eq!(report.segments_superseded_pending_retirement, vec![0]);
        let cleanup = dirty.batch(8, report.next_batch);
        assert!(cleanup.space_complete);
        assert_eq!(cleanup.frames_examined, 0);
        assert_eq!(cleanup.segments_retired, vec![0]);
        assert!(cleanup.next_batch.is_none());
        dirty.assert_vector(1);
    }

    fn assert_success_report(actual: ReclaimReport, expected: ReclaimReport) {
        let ReclaimReport {
            space_complete,
            frames_examined,
            next_batch,
            restart_required,
            frames_dropped_unopened,
            dead_frame_sealed_bytes_omitted_from_replacement,
            frames_rewritten,
            skipped_changed,
            skipped_gone,
            compaction,
            segments_retired,
            segments_superseded_pending_retirement,
            active_sequence,
            refused_frame,
        } = actual;
        assert!(refused_frame.is_none());
        assert!(expected.refused_frame.is_none());
        assert_eq!(space_complete, expected.space_complete);
        assert_eq!(frames_examined, expected.frames_examined);
        assert_eq!(next_batch, expected.next_batch);
        assert_eq!(restart_required, expected.restart_required);
        assert_eq!(frames_dropped_unopened, expected.frames_dropped_unopened);
        assert_eq!(
            dead_frame_sealed_bytes_omitted_from_replacement,
            expected.dead_frame_sealed_bytes_omitted_from_replacement
        );
        assert_eq!(frames_rewritten, expected.frames_rewritten);
        assert_eq!(skipped_changed, expected.skipped_changed);
        assert_eq!(skipped_gone, expected.skipped_gone);
        assert_eq!(compaction, expected.compaction);
        assert_eq!(segments_retired, expected.segments_retired);
        assert_eq!(
            segments_superseded_pending_retirement,
            expected.segments_superseded_pending_retirement
        );
        assert_eq!(active_sequence, expected.active_sequence);
    }

    #[test]
    fn zero_ceiling_does_not_read_or_change_even_an_unreadable_tip() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.add_frame(None, &[3]);
        f.forget(2, true);
        let first = f.batch(1, None);
        fs::write(f.paths.tip(), b"unreadable tip").unwrap();
        let before = f.disk_state();
        let pointers = [f.pointer(1), f.pointer(3)];
        let cursor = first.next_batch;
        let report = f.batch(0, cursor.clone());
        assert_success_report(
            report,
            ReclaimReport {
                next_batch: cursor,
                ..Default::default()
            },
        );
        assert_eq!(f.disk_state(), before);
        assert_eq!([f.pointer(1), f.pointer(3)], pointers);
        assert_success_report(f.batch(0, None), ReclaimReport::default());
    }

    #[test]
    fn refusal_abandons_only_its_batch_and_a_different_batch_can_publish() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.add_frame(Some(SUBJECT), &[3]);
        f.add_frame(None, &[4, 5]);
        f.forget(2, true);
        f.forget(5, true);
        let before = f.disk_state();
        let pointers = [f.pointer(1), f.pointer(3), f.pointer(4)];
        assert!(f.keys.destroy_subject(SUBJECT));
        let refused = f.batch(2, None);
        assert_eq!(refused.refused_frame.as_ref().unwrap().frame_index, Some(1));
        assert_eq!(refused.frames_rewritten, 0);
        assert_eq!(refused.frames_examined, 0);
        assert_eq!(refused.compaction, CompactionReport::default());
        assert!(!refused.space_complete);
        assert!(refused.restart_required);
        assert_eq!(f.disk_state(), before);
        assert_eq!([f.pointer(1), f.pointer(3), f.pointer(4)], pointers);
        let next = f.batch(1, refused.next_batch);
        assert!(next.refused_frame.is_none());
        assert_eq!(next.frames_rewritten, 1);
        assert!(next.restart_required);
        assert!(!next.space_complete);
        assert_eq!([f.pointer(1), f.pointer(3)], [pointers[0], pointers[1]]);
        f.assert_vector(1);
        f.assert_vector(4);
    }

    #[test]
    fn deterministic_batches_visit_each_source_frame_once_without_starvation() {
        let f = Fixture::new();
        for id in 1..=6 {
            f.add_frame(None, &[id]);
        }
        let original: Vec<_> = (1..=6).map(|id| f.pointer(id).unwrap()).collect();
        let mut cursor = None;
        for visited in 1..=6 {
            let report = f.batch(1, cursor);
            assert_eq!(report.frames_examined, 1);
            assert!(report.refused_frame.is_none());
            for id in 1..=6 {
                let pointer = f.pointer(id).unwrap();
                if id <= visited {
                    assert_ne!(pointer, original[(id - 1) as usize]);
                } else {
                    assert_eq!(pointer, original[(id - 1) as usize]);
                }
                f.assert_vector(id);
            }
            cursor = report.next_batch;
        }
        let report = f.batch(1, cursor);
        assert!(report.space_complete);
        assert_eq!(report.frames_examined, 0);
        assert!(!f.paths.vector_segment(0).exists());
    }

    #[test]
    fn bounded_publication_retains_old_readers_soft_rows_and_unselected_frames() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.add_frame(None, &[3]);
        f.forget(1, false);
        f.forget(2, true);
        let old = f.pointer(1).unwrap();
        let bytes = fs::read(f.paths.vector_segment(old.segment)).unwrap();
        let report = f.batch(1, None);
        assert_eq!(
            fs::read(f.paths.vector_segment(old.segment)).unwrap(),
            bytes
        );
        let segment =
            VectorSegment::open_read_only(&f.paths, f.scope.space(), old.segment).unwrap();
        let body = open_frame(
            &segment,
            &FrameCrypto::new(f.scope, &f.keys),
            f.key(None),
            old.frame_offset,
            MEMORY_CLASS,
        )
        .unwrap();
        assert_eq!(
            decode_body(&body).unwrap()[usize::from(old.row_index())].1,
            Fixture::vector(1)
        );
        f.finish_batches(1, report.next_batch);
        for id in [1, 3] {
            f.assert_vector(id);
        }
        assert!(f
            .db
            .read_txn()
            .unwrap()
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(Fixture::id(1).to_be_bytes())
            .unwrap()
            .unwrap()
            .value()
            .is_tombstoned());
    }

    #[test]
    fn dead_frames_consume_the_ceiling_and_segment_order_preserves_frame_bindings() {
        let f = Fixture::new();
        let dead = f.add_frame(Some(SUBJECT), &[1]);
        f.add_frame(None, &[2]);
        f.forget(1, true);
        assert!(f.keys.destroy_subject(SUBJECT));
        drop(VectorSegment::create_exclusive(&f.paths, f.scope.space(), 1).unwrap());
        write_tip(
            &f.paths,
            Tip {
                sequence: 1,
                frames: 0,
                rows: 0,
            },
        )
        .unwrap();
        f.add_frame(None, &[3]);
        let old = [f.pointer(2), f.pointer(3)];
        let first = f.batch(1, None);
        assert!(first.refused_frame.is_none());
        assert_eq!(first.frames_examined, 1);
        assert_eq!(first.frames_dropped_unopened, 1);
        assert_eq!(first.frames_rewritten, 0);
        assert_eq!(
            first.dead_frame_sealed_bytes_omitted_from_replacement,
            dead.len() as u64
        );
        assert_eq!([f.pointer(2), f.pointer(3)], old);
        let second = f.batch(1, first.next_batch);
        assert!(second.refused_frame.is_none());
        assert_ne!(f.pointer(2), old[0]);
        assert_eq!(f.pointer(3), old[1]);
        f.assert_vector(2);
        f.assert_vector(3);
        f.finish_batches(1, second.next_batch);
        f.assert_seal_absent(&dead);
        f.assert_vector(2);
        f.assert_vector(3);
    }

    #[test]
    fn bounded_crashes_preserve_selected_and_unselected_pointer_targets() {
        for stage in [
            Stage::ReplacementSynced,
            Stage::TipPublished,
            Stage::PointersCommitted,
        ] {
            let f = Fixture::new();
            f.add_frame(None, &[1, 2]);
            f.add_frame(None, &[3]);
            f.forget(2, true);
            let untouched = f.pointer(3);
            let interrupted = catch_unwind(AssertUnwindSafe(|| {
                reclaim_bounded_with_hook(&f.db, f.scope, &f.paths, &f.keys, 1, None, |at| {
                    if at == stage {
                        panic!("simulated bounded crash");
                    }
                })
                .unwrap();
            }));
            assert!(interrupted.is_err());
            assert_eq!(f.pointer(3), untouched);
            f.reopen_appender();
            for id in [1, 3] {
                f.assert_vector(id);
            }
            f.finish_batches(1, None);
            for id in [1, 3] {
                f.assert_vector(id);
            }
        }
    }

    #[test]
    fn one_frame_pass_visits_constant_keys_with_more_later_placements() {
        let first_pass = |later_rows: usize| {
            let f = Fixture::new();
            f.add_frame(None, &[1]);
            let later_ids: Vec<_> = (2..2 + later_rows as u64).collect();
            f.add_frame(None, &later_ids);
            let first = f.pointer(1).unwrap();
            let later = f.pointer(2).unwrap();
            assert_eq!(sequences(&f.paths).unwrap(), vec![first.segment]);
            assert_eq!(later.segment, first.segment);
            assert!(later.frame_offset > first.frame_offset);

            let (report, visits) = observe_placement_keys(|| f.batch(1, None));
            assert_eq!(report.frames_examined, 1);
            assert!(report.refused_frame.is_none());
            assert!(!report.restart_required);
            assert!(report.next_batch.is_some());
            assert_eq!(f.pointer(2), Some(later));
            visits
        };

        let baseline = first_pass(1);
        assert!((1..=8).contains(&baseline.0));
        assert_eq!(baseline.1, 1);
        assert_eq!(first_pass(FRAME_MAX_ROWS), baseline);
    }

    #[test]
    fn frame_interval_refuses_the_first_entry_over_capacity() {
        let f = Fixture::new();
        let capacity = FRAME_MAX_ROWS as u64;
        let frame_ids: Vec<_> = (1..=capacity).collect();
        f.add_frame(None, &frame_ids);
        let first = f.pointer(1).unwrap();
        let wtxn = f.db.write_txn().unwrap();
        for id in capacity + 1..=capacity + 2 {
            f.insert_placement(&wtxn, id, None, first);
        }
        wtxn.commit().unwrap();

        let disk = f.disk_state();
        let pointers = || {
            (1..=capacity + 2)
                .map(|id| f.pointer(id).unwrap())
                .collect::<Vec<_>>()
        };
        let placement_keys = || {
            let snapshot = f.db.read_txn().unwrap();
            PlacementReader::open(&snapshot, f.scope)
                .unwrap()
                .placement_keys()
        };
        let before_pointers = pointers();
        let before_keys = placement_keys();
        assert_eq!(before_keys.len(), FRAME_MAX_ROWS + 2);

        let (report, (_, interval_keys)) = observe_placement_keys(|| f.batch(1, None));
        assert_eq!(interval_keys, FRAME_MAX_ROWS + 1);
        let frame = report.refused_frame.unwrap();
        assert_eq!(frame.segment, first.segment);
        assert_eq!(frame.frame_offset, first.frame_offset);
        assert_eq!(frame.frame_index, Some(0));
        assert!(matches!(
            frame.reason(),
            FrameRefusalReason::PointerRowIdentity
        ));
        assert!(report.restart_required);
        assert_eq!(f.disk_state(), disk);
        assert_eq!(pointers(), before_pointers);
        assert_eq!(placement_keys(), before_keys);
    }

    #[test]
    fn placement_before_the_segment_header_refuses_without_publication() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let first = f.pointer(1).unwrap();
        let offset = SEGMENT_HEADER_BYTES as u64 - 1;
        let invalid = VectorPointer::new(first.segment, offset, 0, SealedUnder::Space).unwrap();
        let wtxn = f.db.write_txn().unwrap();
        memory_vector_pointer_put(&wtxn, Fixture::id(1), invalid).unwrap();
        wtxn.commit().unwrap();

        let disk = f.disk_state();
        let placement_keys = || {
            let snapshot = f.db.read_txn().unwrap();
            PlacementReader::open(&snapshot, f.scope)
                .unwrap()
                .placement_keys()
        };
        let before_keys = placement_keys();
        assert_eq!(before_keys.len(), 1);

        let (report, (_, interval_keys)) = observe_placement_keys(|| f.batch(1, None));
        assert_eq!(interval_keys, 0);
        let frame = report.refused_frame.unwrap();
        assert_eq!(frame.segment, first.segment);
        assert_eq!(frame.frame_offset, offset);
        assert!(matches!(
            frame.reason(),
            FrameRefusalReason::InvalidFrameBoundary
        ));
        assert!(report.restart_required);
        assert_eq!(f.disk_state(), disk);
        assert_eq!(f.pointer(1), Some(invalid));
        assert_eq!(placement_keys(), before_keys);
    }

    #[test]
    fn placement_index_bounds_frame_reads_and_refuses_interior_pointer() {
        for terminal in [false, true] {
            let f = Fixture::new();
            f.add_frame(None, &[1]);
            f.add_frame(None, &[2]);
            let second = f.pointer(2).unwrap();
            let offset = if terminal {
                fs::metadata(f.paths.vector_segment(second.segment))
                    .unwrap()
                    .len()
            } else {
                second.frame_offset + 1
            };
            let invalid =
                VectorPointer::new(second.segment, offset, 0, SealedUnder::Space).unwrap();
            let wtxn = f.db.write_txn().unwrap();
            memory_vector_pointer_put(&wtxn, Fixture::id(2), invalid).unwrap();
            wtxn.commit().unwrap();

            let first = f.batch(1, None);
            assert_eq!(first.frames_examined, 1);
            assert!(first.refused_frame.is_none());
            assert_eq!(f.pointer(2), Some(invalid));

            let before = f.disk_state();
            let pointers = [f.pointer(1), f.pointer(2)];
            let refused = f.batch(1, Some(first.next_batch.unwrap()));
            let frame = refused.refused_frame.unwrap();
            assert_eq!(frame.segment, second.segment);
            assert_eq!(frame.frame_offset, offset);
            assert!(matches!(
                frame.reason(),
                FrameRefusalReason::InvalidFrameBoundary
            ));
            assert!(refused.restart_required);
            assert_eq!(f.disk_state(), before);
            assert_eq!([f.pointer(1), f.pointer(2)], pointers);
        }
    }

    #[test]
    fn placement_index_survives_reopen_at_reclaim_commit_boundaries() {
        for stage in [
            Stage::ReplacementSynced,
            Stage::TipPublished,
            Stage::PointersCommitted,
        ] {
            let mut f = Fixture::new();
            f.add_frame(None, &[1, 2]);
            f.add_frame(None, &[3]);
            f.forget(2, true);
            let selected = f.pointer(1).unwrap();
            let unselected = f.pointer(3).unwrap();
            let interrupted = catch_unwind(AssertUnwindSafe(|| {
                reclaim_bounded_with_hook(&f.db, f.scope, &f.paths, &f.keys, 1, None, |at| {
                    if at == stage {
                        panic!("simulated bounded crash");
                    }
                })
                .unwrap();
            }));
            assert!(interrupted.is_err());

            drop(f.db);
            f.db = MetadataDb::open(f._dir.path().join("metadata.redb")).unwrap();
            {
                let snapshot = f.db.read_txn().unwrap();
                let placements = PlacementReader::open(&snapshot, f.scope).unwrap();
                let committed = memory_vector_pointer_get(&snapshot, Fixture::id(1))
                    .unwrap()
                    .unwrap();
                assert_eq!(committed != selected, stage == Stage::PointersCommitted);
                assert_eq!(
                    memory_vector_pointer_get(&snapshot, Fixture::id(3)).unwrap(),
                    Some(unselected)
                );
                for (id, pointer) in [(1, committed), (3, unselected)] {
                    let (rows, overflow) = placements
                        .frame_rows(
                            pointer.segment,
                            pointer.frame_offset,
                            pointer.frame_offset + 1,
                        )
                        .unwrap();
                    assert!(overflow.is_none());
                    assert_eq!(rows.len(), 1);
                    assert_eq!(rows[0].0.memory_id(), Fixture::id(id));
                    assert_eq!(rows[0].1, pointer);
                }
                if committed != selected {
                    let (rows, overflow) = placements
                        .frame_rows(
                            selected.segment,
                            selected.frame_offset,
                            selected.frame_offset + 1,
                        )
                        .unwrap();
                    assert!(rows.is_empty());
                    assert!(overflow.is_none());
                }
            }

            f.reopen_appender();
            f.finish_batches(1, None);
            assert!(!f.paths.vector_segment(selected.segment).exists());
            assert!(f.pointer(2).is_none());
            for id in [1, 3] {
                f.assert_vector(id);
            }
        }
    }

    #[test]
    fn superseded_segment_remains_readable_through_a_precommit_pointer() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        let snapshot = f.db.read_txn().unwrap();
        let old_pointer = memory_vector_pointer_get(&snapshot, Fixture::id(1))
            .unwrap()
            .unwrap();
        let old_bytes = fs::read(f.paths.vector_segment(old_pointer.segment)).unwrap();

        let report = f.reclaim();

        assert!(report.segments_retired.is_empty());
        assert_eq!(
            report.segments_superseded_pending_retirement,
            vec![old_pointer.segment]
        );
        assert_ne!(f.pointer(1).unwrap().segment, old_pointer.segment);
        assert_eq!(
            memory_vector_pointer_get(&snapshot, Fixture::id(1)).unwrap(),
            Some(old_pointer)
        );
        assert_eq!(
            fs::read(f.paths.vector_segment(old_pointer.segment)).unwrap(),
            old_bytes
        );
        let segment =
            VectorSegment::open_read_only(&f.paths, f.scope.space(), old_pointer.segment).unwrap();
        let body = open_frame(
            &segment,
            &FrameCrypto::new(f.scope, &f.keys),
            f.key(None),
            old_pointer.frame_offset,
            MEMORY_CLASS,
        )
        .unwrap();
        assert_eq!(
            decode_body(&body).unwrap()[usize::from(old_pointer.row_index())],
            (Fixture::id(1).raw(), Fixture::vector(1))
        );
    }

    #[test]
    fn next_pass_retires_pending_segment_and_removes_forgotten_frame_bytes() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let dead = f.add_frame(None, &[2]);
        f.forget(2, true);

        let first = f.reclaim();
        assert_eq!(first.frames_dropped_unopened, 1);
        assert_eq!(
            first.dead_frame_sealed_bytes_omitted_from_replacement,
            dead.len() as u64
        );
        assert!(first.segments_retired.is_empty());
        assert_eq!(first.segments_superseded_pending_retirement, vec![0]);
        assert!(fs::read(f.paths.vector_segment(0))
            .unwrap()
            .windows(dead.len())
            .any(|window| window == dead));
        let active = fs::read(f.paths.vector_segment(first.active_sequence)).unwrap();
        assert!(!active.windows(dead.len()).any(|window| window == dead));

        let second = f.reclaim();
        assert_eq!(second.segments_retired, vec![0]);
        assert!(second.segments_superseded_pending_retirement.is_empty());
        assert_eq!(second.frames_dropped_unopened, 0);
        assert_eq!(second.dead_frame_sealed_bytes_omitted_from_replacement, 0);
        assert!(!f.paths.vector_segment(0).exists());
        f.assert_seal_absent(&dead);
        f.assert_vector(1);
        assert_eq!(read_tip(&f.paths).unwrap().sequence, first.active_sequence);
        assert_eq!(
            fs::read(f.paths.vector_segment(first.active_sequence)).unwrap(),
            active
        );
    }

    #[test]
    fn reclaim_retries_failed_retirement_sync_after_unlinked_segment_disappears() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        f.add_frame(None, &[2]);
        f.forget(2, true);
        let first = f.reclaim();
        assert_eq!(first.segments_superseded_pending_retirement, vec![0]);

        let obsolete = f.paths.vector_segment(0);
        let active = f.paths.vector_segment(first.active_sequence);
        let active_bytes = fs::read(&active).unwrap();
        let tip_bytes = fs::read(f.paths.tip()).unwrap();
        assert!(obsolete.exists());

        for _ in 0..2 {
            let error = reclaim_bounded_with_hooks(
                &f.db,
                f.scope,
                &f.paths,
                &f.keys,
                usize::MAX,
                None,
                ReclaimHooks {
                    stage: |_| {},
                    sync_directory: |_| Err(io::Error::other("injected retirement sync failure")),
                    sync_replacement: &mut fs::File::sync_all,
                },
            )
            .unwrap_err();
            let ReclaimError::Segment(SegmentError::Io(cause)) = error else {
                panic!("expected a retirement sync error, got {error:?}");
            };
            assert_eq!(cause.to_string(), "injected retirement sync failure");
            assert!(!obsolete.exists());
        }

        let retry = f.reclaim();
        assert!(retry.space_complete);
        assert!(retry.segments_retired.is_empty());
        assert!(retry.segments_superseded_pending_retirement.is_empty());
        assert_eq!(fs::read(f.paths.tip()).unwrap(), tip_bytes);
        assert_eq!(fs::read(active).unwrap(), active_bytes);
        f.assert_vector(1);
    }

    #[test]
    fn retirement_preserves_live_pointer_target_and_unreferenced_tip_across_two_passes() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        for sequence in [1, 2] {
            drop(VectorSegment::create_exclusive(&f.paths, f.scope.space(), sequence).unwrap());
        }
        let tip = Tip {
            sequence: 2,
            frames: 0,
            rows: 0,
        };
        write_tip(&f.paths, tip).unwrap();
        let live_bytes = fs::read(f.paths.vector_segment(0)).unwrap();
        let tip_bytes = fs::read(f.paths.vector_segment(2)).unwrap();
        let snapshot = f.db.read_txn().unwrap();
        let placements = References::open(&snapshot, f.scope).unwrap();
        let mut cursor = ReclaimCursor::start(&placements).unwrap();
        cursor.segment = None;
        for pass in 0..2 {
            let mut report = ReclaimReport::default();
            let next = retire_page(
                &f.paths,
                &placements,
                &cursor,
                tip.sequence,
                Removal::Admitted {
                    protected: &BTreeSet::new(),
                },
                &mut report,
                fs::File::sync_all,
            )
            .unwrap();
            assert_eq!(next, tip.sequence);
            assert_eq!(
                report.segments_retired,
                if pass == 0 { vec![1] } else { vec![] }
            );
            assert!(report.segments_superseded_pending_retirement.is_empty());
            assert_eq!(fs::read(f.paths.vector_segment(0)).unwrap(), live_bytes);
            assert_eq!(fs::read(f.paths.vector_segment(2)).unwrap(), tip_bytes);
            assert_eq!(read_tip(&f.paths).unwrap(), tip);
            f.assert_vector(1);
        }
    }

    #[test]
    fn settled_pass_retires_nothing_and_preserves_tip_and_segment_bytes() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        f.reclaim();
        assert_eq!(f.reclaim().segments_retired, vec![0]);
        let tip = fs::read(f.paths.tip()).unwrap();
        let before: Vec<_> = sequences(&f.paths)
            .unwrap()
            .into_iter()
            .map(|sequence| {
                (
                    sequence,
                    fs::read(f.paths.vector_segment(sequence)).unwrap(),
                )
            })
            .collect();

        let report = f.reclaim();

        assert_success_report(
            report,
            ReclaimReport {
                space_complete: true,
                frames_examined: 1,
                active_sequence: read_tip(&f.paths).unwrap().sequence,
                ..Default::default()
            },
        );
        assert_eq!(fs::read(f.paths.tip()).unwrap(), tip);
        assert_eq!(
            sequences(&f.paths).unwrap(),
            before.iter().map(|(s, _)| *s).collect::<Vec<_>>()
        );
        for (sequence, bytes) in before {
            assert_eq!(fs::read(f.paths.vector_segment(sequence)).unwrap(), bytes);
        }
        f.assert_vector(1);
    }

    #[test]
    fn dead_frame_is_dropped_unopened_even_after_its_key_is_destroyed() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let dead = f.add_frame(Some(SUBJECT), &[2]);
        f.forget(2, true);
        assert!(f.keys.destroy_subject(SUBJECT));
        let report = f.reclaim();
        assert_eq!(report.frames_dropped_unopened, 1);
        assert_eq!(
            report.dead_frame_sealed_bytes_omitted_from_replacement,
            dead.len() as u64
        );
        assert!(report.dead_frame_sealed_bytes_omitted_from_replacement > 0);
        assert_eq!(report.compaction.bytes_reclaimed, 0);
        assert!(report.segments_retired.is_empty());
        assert_eq!(report.segments_superseded_pending_retirement, vec![0]);
        assert!(fs::read(f.paths.vector_segment(0))
            .unwrap()
            .windows(dead.len())
            .any(|window| window == dead));
        let retired = f.reclaim();
        assert_eq!(retired.segments_retired, vec![0]);
        assert!(retired.segments_superseded_pending_retirement.is_empty());
        assert_eq!(retired.dead_frame_sealed_bytes_omitted_from_replacement, 0);
        f.assert_seal_absent(&dead);
        assert!(f.pointer(2).is_none());
        f.assert_vector(1);
    }

    #[test]
    fn mixed_frame_keeps_exact_live_vectors_and_commits_their_placements() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2, 3]);
        f.forget(2, true);
        let report = f.reclaim();
        assert_eq!(report.compaction.rows_kept, 2);
        assert_eq!(report.compaction.rows_dropped, 1);
        assert!(report.compaction.bytes_reclaimed > 0);
        assert_eq!(report.dead_frame_sealed_bytes_omitted_from_replacement, 0);
        for n in [1, 3] {
            assert_eq!(f.pointer(n).unwrap().segment, report.active_sequence);
            f.assert_vector(n);
        }
        assert!(f.pointer(2).is_none());
    }

    #[test]
    fn subject_and_space_key_groups_survive_in_one_replacement() {
        let f = Fixture::new();
        f.add_frame(Some(SUBJECT), &[1, 2]);
        f.add_frame(None, &[3]);
        f.add_frame(Some(SubjectId::from_bytes([3; 16])), &[4]);
        f.forget(2, true);
        let report = f.reclaim();
        assert_eq!(report.compaction.rows_kept, 3);
        assert_eq!(
            sequences(&f.paths).unwrap(),
            vec![0, report.active_sequence]
        );
        assert_eq!(report.segments_superseded_pending_retirement, vec![0]);
        for n in [1, 3, 4] {
            f.assert_vector(n);
        }
        assert_eq!(f.pointer(1).unwrap().sealed_under, SealedUnder::Subject);
        assert_eq!(f.pointer(3).unwrap().sealed_under, SealedUnder::Space);
    }

    #[test]
    fn soft_forgotten_pointer_survives_rewrite() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(1, false);
        f.forget(2, true);
        let report = f.reclaim();
        assert_eq!(report.compaction.rows_kept, 1);
        f.assert_vector(1);
        let snapshot = f.db.read_txn().unwrap();
        assert!(snapshot
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(Fixture::id(1).to_be_bytes())
            .unwrap()
            .unwrap()
            .value()
            .is_tombstoned());
    }

    #[test]
    fn refusing_live_frame_aborts_without_any_mutation() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.add_frame(Some(SUBJECT), &[3]);
        f.forget(2, true);
        let old = fs::read(f.paths.vector_segment(0)).unwrap();
        let tip = fs::read(f.paths.tip()).unwrap();
        let pointers = [f.pointer(1), f.pointer(3)];
        assert!(f.keys.destroy_subject(SUBJECT));
        let report = reclaim_memory_frames(&f.db, f.scope, &f.paths, &f.keys).unwrap();
        let refusal = report.refused_frame.unwrap();
        assert!(matches!(
            refusal.reason(),
            FrameRefusalReason::Open(PipelineError::Open { .. })
        ));
        assert_eq!(refusal.segment, 0);
        assert_eq!(refusal.frame_index, Some(1));
        assert_eq!(refusal.frame_offset, pointers[1].unwrap().frame_offset);
        assert_eq!(report.compaction, CompactionReport::default());
        assert_eq!(fs::read(f.paths.vector_segment(0)).unwrap(), old);
        assert_eq!(fs::read(f.paths.tip()).unwrap(), tip);
        assert_eq!([f.pointer(1), f.pointer(3)], pointers);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0]);
    }

    #[test]
    fn crash_before_tip_publication_is_cleaned_by_appender_open() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        let pointer = f.pointer(1);
        f.crash(Stage::ReplacementSynced);
        assert_eq!(read_tip(&f.paths).unwrap().sequence, 0);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0, 1]);
        assert_eq!(f.pointer(1), pointer);
        f.reopen_appender();
        assert_eq!(sequences(&f.paths).unwrap(), vec![0]);
        f.assert_vector(1);
    }

    #[test]
    fn crash_after_pointer_commit_is_finished_without_rewriting_active() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        f.crash(Stage::PointersCommitted);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0, 1]);
        assert_eq!(f.pointer(1).unwrap().segment, 1);
        let tip = read_tip(&f.paths).unwrap();
        let active = fs::read(f.paths.vector_segment(1)).unwrap();
        f.reopen_appender();
        let report = f.reclaim();
        assert_eq!(report.segments_retired, vec![0]);
        assert_eq!(read_tip(&f.paths).unwrap(), tip);
        assert_eq!(fs::read(f.paths.vector_segment(1)).unwrap(), active);
        f.assert_vector(1);
    }

    #[test]
    fn second_pass_preserves_tip_and_active_bytes() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        let first = f.reclaim();
        let tip = fs::read(f.paths.tip()).unwrap();
        let active = fs::read(f.paths.vector_segment(first.active_sequence)).unwrap();
        let second = f.reclaim();
        assert_eq!(second.active_sequence, first.active_sequence);
        assert_eq!(second.frames_dropped_unopened, 0);
        assert_eq!(second.dead_frame_sealed_bytes_omitted_from_replacement, 0);
        assert_eq!(second.compaction, CompactionReport::default());
        assert_eq!(second.segments_retired, vec![0]);
        assert!(second.segments_superseded_pending_retirement.is_empty());
        assert_eq!(fs::read(f.paths.tip()).unwrap(), tip);
        assert_eq!(
            fs::read(f.paths.vector_segment(first.active_sequence)).unwrap(),
            active
        );
    }

    #[test]
    fn dead_frame_before_live_frame_preserves_rebound_vector() {
        let f = Fixture::new();
        let dead = f.add_frame(None, &[1]);
        f.add_frame(None, &[2]);
        f.forget(1, true);
        let old_offset = f.pointer(2).unwrap().frame_offset;
        let report = f.reclaim();
        assert_eq!(report.frames_dropped_unopened, 1);
        assert!(f.pointer(2).unwrap().frame_offset < old_offset);
        f.assert_vector(2);
        assert_eq!(f.reclaim().segments_retired, vec![0]);
        f.assert_seal_absent(&dead);
    }

    #[test]
    fn crash_after_tip_before_pointers_follows_old_pointers_and_erases_both_old_files() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let dead = f.add_frame(Some(SUBJECT), &[2]);
        f.forget(2, true);
        let old_pointer = f.pointer(1);
        f.crash(Stage::TipPublished);
        assert_eq!(read_tip(&f.paths).unwrap().sequence, 1);
        assert_eq!(f.pointer(1), old_pointer);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0, 1]);
        f.reopen_appender();
        f.assert_vector(1);
        let report = f.reclaim();
        assert_eq!(report.active_sequence, 2);
        assert_eq!(report.segments_retired, vec![1]);
        assert_eq!(report.segments_superseded_pending_retirement, vec![0]);
        assert_eq!(report.compaction.rows_kept, 1);
        assert_eq!(report.frames_dropped_unopened, 1);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0, 2]);
        assert_eq!(f.pointer(1).unwrap().segment, 2);
        f.assert_vector(1);
        assert_eq!(f.reclaim().segments_retired, vec![0]);
        f.assert_seal_absent(&dead);
        f.reopen_appender();
    }

    #[test]
    fn appends_after_tip_pointer_crash_preserve_all_referenced_segments_and_key_order() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let dead = f.add_frame(Some(SUBJECT), &[2]);
        f.forget(2, true);
        f.crash(Stage::TipPublished);
        f.reopen_appender();
        f.add_frame(None, &[3]);
        assert_eq!(f.pointer(1).unwrap().segment, 0);
        assert_eq!(f.pointer(3).unwrap().segment, 1);
        let report = f.reclaim();
        assert!(report.segments_retired.is_empty());
        assert_eq!(report.segments_superseded_pending_retirement, vec![0, 1]);
        assert_eq!(report.compaction.rows_kept, 2);
        for n in [1, 3] {
            f.assert_vector(n);
        }
        let p1 = f.pointer(1).unwrap();
        let p3 = f.pointer(3).unwrap();
        assert_eq!(p1.frame_offset, p3.frame_offset);
        let segment =
            VectorSegment::open_read_only(&f.paths, f.scope.space(), report.active_sequence)
                .unwrap();
        let body = open_frame(
            &segment,
            &FrameCrypto::new(f.scope, &f.keys),
            f.key(None),
            p1.frame_offset,
            MEMORY_CLASS,
        )
        .unwrap();
        assert_eq!(
            row_ids(&body).unwrap(),
            vec![Fixture::id(1).raw(), Fixture::id(3).raw()]
        );
        assert_eq!(p1.row_index(), 0);
        assert_eq!(p3.row_index(), 1);
        assert_eq!(f.reclaim().segments_retired, vec![0, 1]);
        f.assert_seal_absent(&dead);
        f.reopen_appender();
    }

    #[test]
    fn reclaim_recovers_unpublished_successor_without_appender_open() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let forgotten = f.add_frame(None, &[2]);
        f.forget(2, true);
        let tip = read_tip(&f.paths).unwrap();
        let pointer = f.pointer(1);
        let successor = tip.sequence.checked_add(1).unwrap();
        f.crash(Stage::ReplacementSynced);
        assert_eq!(read_tip(&f.paths).unwrap(), tip);
        assert_eq!(f.pointer(1), pointer);
        let segment = VectorSegment::open_read_only(&f.paths, f.scope.space(), successor).unwrap();
        let (_, orphan) = segment.read_at(SEGMENT_HEADER_BYTES as u64).unwrap();
        drop(segment);

        let report = f.reclaim();
        assert_eq!(report.active_sequence, successor);
        assert_eq!(report.segments_retired, vec![successor]);
        assert_eq!(
            report.segments_superseded_pending_retirement,
            vec![tip.sequence]
        );
        f.assert_seal_absent(&orphan);
        assert_eq!(f.reclaim().segments_retired, vec![tip.sequence]);
        f.assert_seal_absent(&forgotten);
        f.assert_vector(1);
    }

    #[test]
    fn retirement_budget_counts_existing_files_and_sequence_gaps() {
        for dense in [false, true] {
            let f = Fixture::new();
            let active = 2 * RETIREMENT_BUDGET;
            for sequence in 0..=active {
                if dense || sequence == RETIREMENT_BUDGET || sequence == active {
                    drop(
                        VectorSegment::create_exclusive(&f.paths, f.scope.space(), sequence)
                            .unwrap(),
                    );
                }
            }
            let tip = Tip {
                sequence: active,
                frames: 0,
                rows: 0,
            };
            write_tip(&f.paths, tip).unwrap();
            let active_path = f.paths.vector_segment(active);
            let active_bytes = fs::read(&active_path).unwrap();

            let first = f.batch(1, None);
            assert_eq!(first.frames_examined, 0);
            assert!(!first.space_complete);
            assert_eq!(
                first.segments_retired,
                if dense {
                    (0..RETIREMENT_BUDGET).collect::<Vec<_>>()
                } else {
                    Vec::new()
                }
            );
            let cursor = first.next_batch.unwrap();
            assert_eq!(cursor.retire_from, RETIREMENT_BUDGET);
            assert!(f.paths.vector_segment(RETIREMENT_BUDGET).exists());

            let second = f.batch(1, Some(cursor));
            assert_eq!(second.frames_examined, 0);
            assert!(second.space_complete);
            assert!(second.next_batch.is_none());
            assert_eq!(
                second.segments_retired,
                if dense {
                    (RETIREMENT_BUDGET..active).collect::<Vec<_>>()
                } else {
                    vec![RETIREMENT_BUDGET]
                }
            );
            assert_eq!(sequences(&f.paths).unwrap(), vec![active]);
            assert_eq!(read_tip(&f.paths).unwrap(), tip);
            assert_eq!(fs::read(active_path).unwrap(), active_bytes);
        }
    }

    #[test]
    fn fully_unreferenced_active_is_retired_without_opening_its_destroyed_key() {
        let f = Fixture::new();
        let dead = f.add_frame(Some(SUBJECT), &[1]);
        f.forget(1, true);
        assert!(f.keys.destroy_subject(SUBJECT));
        let report = f.reclaim();
        assert_eq!(report.frames_dropped_unopened, 0);
        assert_eq!(report.compaction, CompactionReport::default());
        assert_eq!(report.segments_retired, vec![0]);
        let tip = read_tip(&f.paths).unwrap();
        assert_eq!((tip.frames, tip.rows), (0, 0));
        f.assert_seal_absent(&dead);
        f.reopen_appender();
        assert!(f.reclaim().segments_retired.is_empty());
        assert_eq!(read_tip(&f.paths).unwrap(), tip);
    }
}
