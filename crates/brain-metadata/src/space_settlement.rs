//! Durable settlement state for one exact-space records generation.

use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::ops::Bound::{Excluded, Unbounded};

use brain_storage::wal::payload::SpaceEncodeStage;
#[cfg(target_os = "linux")]
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition, TableHandle, WriteTransaction};
use rkyv::{Archive, Deserialize, Serialize};

pub mod memory_resolution;
pub mod observations;
mod resolution;

use observations::{register, Observation};
pub use resolution::{ResolutionCountError, ResolutionCounter, ResolutionCounts, ResolutionEvent};

use crate::space_history::HistoryForgetMode;
use crate::{PublishedSpaceRecords, SpaceRecordsError};

type RootKey = (u64, u32);
type OperationRow = (u64, u8, u32, u32);
type ObligationKey = (RootKey, u8, [u8; 16], u64);
type FailureOrder = (OperationRow, RootKey);

const SUMMARY: TableDefinition<(), &[u8]> = TableDefinition::new("__settlement_summary");
const PENDING: TableDefinition<RootKey, WriteProgressRow> =
    TableDefinition::new("__settlement_pending");
const OBLIGATIONS: TableDefinition<ObligationKey, bool> =
    TableDefinition::new("__settlement_obligations");
const FAILED: TableDefinition<RootKey, &[u8]> = TableDefinition::new("__settlement_failed");
const FAILURE_ORDER: TableDefinition<FailureOrder, ()> =
    TableDefinition::new("__settlement_failure_order");
const APPLIED: TableDefinition<OperationRow, ()> = TableDefinition::new("__settlement_applied");
const JOURNAL: TableDefinition<u64, &[u8]> = TableDefinition::new("__settlement_journal");
/// Hard-forgotten memories with a pending settlement root.
const ERASED_MEMORIES: TableDefinition<[u8; 16], ()> =
    TableDefinition::new("__settlement_erased_memories");
/// The pending settlement root of each hard-forgotten memory, mapped to that
/// memory; the row is released in the root's terminal transition.
const ERASED_WRITES: TableDefinition<RootKey, [u8; 16]> =
    TableDefinition::new("__settlement_erased_writes");

const PIPELINES: TableDefinition<RootKey, &[u8]> = TableDefinition::new("__settlement_pipelines");
const INACTIVE_PIPELINES: TableDefinition<RootKey, &[u8]> =
    TableDefinition::new("__settlement_pipelines_inactive");

const RETAINED_EVENTS: NonZeroU64 = NonZeroU64::new(1024).unwrap();
const PAGE_EVENTS: usize = 32;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Archive, Deserialize, Serialize)]
pub struct WriteKey {
    lsn: u64,
    member: u32,
}

impl WriteKey {
    pub fn new(lsn: u64, member: u32) -> Self {
        Self { lsn, member }
    }

    pub fn lsn(self) -> u64 {
        self.lsn
    }

    pub fn member(self) -> u32 {
        self.member
    }

    /// Whether the extraction stage was skipped in the caller's snapshot.
    pub fn extraction_was_skipped(self, txn: &ReadTransaction) -> Result<bool, SettlementError> {
        match txn.open_table(PIPELINES) {
            Ok(table) => Ok(skipped_extraction(&table, self)?.is_some()),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    pub fn extraction_skipped(self, txn: &WriteTransaction) -> Result<bool, SettlementError> {
        Ok(skipped_extraction(&txn.open_table(PIPELINES)?, self)?.is_some())
    }

    fn key(self) -> RootKey {
        (self.lsn, self.member)
    }
}

/// The work a settlement transition records. Each kind numbers its members
/// and steps on its own, so no two kinds share an operation key, however many
/// members a record holds.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Archive, Deserialize, Serialize)]
#[repr(u8)]
pub enum OperationKind {
    /// A WAL record member itself: a write's admission or a re-extraction.
    WalMember,
    /// A derivation member settling its write's extraction family.
    GraphProgress,
    /// One attempt to publish a derivation member's lexical change.
    LexicalPublication,
    /// A memory vector settling its write's embedding.
    MemoryVector,
    /// A link batch member settling its write's edge stages.
    MemoryLinks,
    /// Statement-vector maintenance of a write, numbered per write.
    StatementVectors,
}

/// The identity of one settlement transition: the WAL record that applies
/// it, the kind of work, the record member it settles and its step within
/// that member. Replaying a record repeats its keys, so each transition
/// applies once.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Archive, Deserialize, Serialize)]
pub struct OperationKey {
    record_lsn: u64,
    kind: OperationKind,
    member: u32,
    step: u32,
}

impl OperationKey {
    /// The first step of `kind`'s work for `member` of the record at `record_lsn`.
    pub fn new(record_lsn: u64, kind: OperationKind, member: u32) -> Self {
        Self {
            record_lsn,
            kind,
            member,
            step: 0,
        }
    }

    /// The WAL record member at `position` itself.
    pub fn wal_member(position: WriteKey) -> Self {
        Self::new(position.lsn(), OperationKind::WalMember, position.member())
    }

    /// The same work's step `step`.
    #[must_use]
    pub fn step(self, step: u32) -> Self {
        Self { step, ..self }
    }

    pub fn record_lsn(self) -> u64 {
        self.record_lsn
    }

    pub fn kind(self) -> OperationKind {
        self.kind
    }

    pub fn member(self) -> u32 {
        self.member
    }

    fn row(self) -> OperationRow {
        (self.record_lsn, self.kind as u8, self.member, self.step)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
#[repr(u8)]
pub enum Stage {
    Embedding,
    Extraction,
    EntityResolution,
    StatementIndexing,
    LexicalPublication,
    StatementVectors,
    AutoEdges,
    TemporalEdges,
}

impl Stage {
    const EXTRACTION_DEPENDENTS: [Self; 4] = [
        Self::EntityResolution,
        Self::StatementIndexing,
        Self::LexicalPublication,
        Self::StatementVectors,
    ];

    const MEANING: [Self; 3] = [Self::Embedding, Self::AutoEdges, Self::TemporalEdges];

    const LINKS: [Self; 2] = [Self::AutoEdges, Self::TemporalEdges];

    const EXTRACTION_FAMILY: [Self; 5] = [
        Self::Extraction,
        Self::EntityResolution,
        Self::StatementIndexing,
        Self::LexicalPublication,
        Self::StatementVectors,
    ];

    /// The stages a terminal failure of this stage ends: the stage itself and
    /// the work that cannot proceed without it. A memory's links need its
    /// embedding; extraction's dependents need extraction. Every other stage
    /// of the write proceeds and settles on its own.
    fn ended_by_failure(self) -> &'static [Self] {
        match self {
            Self::Embedding => &Self::MEANING,
            Self::AutoEdges | Self::TemporalEdges => &Self::LINKS,
            Self::Extraction
            | Self::EntityResolution
            | Self::StatementIndexing
            | Self::LexicalPublication
            | Self::StatementVectors => &Self::EXTRACTION_FAMILY,
        }
    }

    const ALL: [Self; 8] = [
        Self::Embedding,
        Self::Extraction,
        Self::EntityResolution,
        Self::StatementIndexing,
        Self::LexicalPublication,
        Self::StatementVectors,
        Self::AutoEdges,
        Self::TemporalEdges,
    ];

    const PROJECTED: [Self; 8] = [
        Self::Embedding,
        Self::Extraction,
        Self::EntityResolution,
        Self::StatementIndexing,
        Self::LexicalPublication,
        Self::StatementVectors,
        Self::AutoEdges,
        Self::TemporalEdges,
    ];

    fn index(self) -> usize {
        match self {
            Self::Embedding => 0,
            Self::Extraction => 1,
            Self::EntityResolution => 2,
            Self::StatementIndexing => 3,
            Self::LexicalPublication => 4,
            Self::StatementVectors => 5,
            Self::AutoEdges => 6,
            Self::TemporalEdges => 7,
        }
    }

    /// The lifecycle stage that owns this work in read projections.
    pub fn reported(self) -> ReportedStage {
        match self {
            Self::Embedding => ReportedStage::Embedding,
            Self::Extraction => ReportedStage::Extraction,
            Self::EntityResolution => ReportedStage::EntityResolution,
            Self::StatementIndexing => ReportedStage::StatementIndexing,
            Self::LexicalPublication => ReportedStage::LexicalPublication,
            Self::StatementVectors => ReportedStage::StatementVectors,
            Self::AutoEdges => ReportedStage::AutoEdges,
            Self::TemporalEdges => ReportedStage::TemporalEdges,
        }
    }
}

/// The set of lifecycle stages shown on every external surface.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReportedStage {
    Embedding,
    Extraction,
    EntityResolution,
    StatementIndexing,
    LexicalPublication,
    StatementVectors,
    AutoEdges,
    TemporalEdges,
}

impl ReportedStage {
    fn index(self) -> usize {
        match self {
            Self::Embedding => 0,
            Self::Extraction => 1,
            Self::EntityResolution => 2,
            Self::StatementIndexing => 3,
            Self::LexicalPublication => 4,
            Self::StatementVectors => 5,
            Self::AutoEdges => 6,
            Self::TemporalEdges => 7,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Obligation {
    stage: Stage,
    item: [u8; 16],
    token: u64,
}

impl Obligation {
    pub fn new(stage: Stage, item: [u8; 16], token: u64) -> Self {
        Self { stage, item, token }
    }

    pub fn stage(self) -> Stage {
        self.stage
    }

    pub fn item(self) -> [u8; 16] {
        self.item
    }

    pub fn token(self) -> u64 {
        self.token
    }

    fn key(self, root: RootKey) -> ObligationKey {
        (root, self.stage as u8, self.item, self.token)
    }

    /// The same obligation with [`MemoryId::NULL`](brain_core::MemoryId::NULL) as its item when
    /// its item is a hard-forgotten memory; its stage and token are kept.
    fn redact_erased_memory(
        self,
        is_erased: &mut impl FnMut([u8; 16]) -> Result<bool, SettlementError>,
    ) -> Result<Self, SettlementError> {
        Ok(if is_erased(self.item)? {
            Self {
                item: brain_core::MemoryId::NULL.to_be_bytes(),
                ..self
            }
        } else {
            self
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum FailureCause {
    PermanentProviderFailure,
    RetryExhausted,
    PublicationFailed,
    InvalidData,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Failure {
    write: WriteKey,
    stage: Stage,
    cause: FailureCause,
}

impl Failure {
    pub fn write(self) -> WriteKey {
        self.write
    }

    pub fn stage(self) -> ReportedStage {
        self.stage.reported()
    }

    pub fn cause(self) -> FailureCause {
        self.cause
    }
}

#[derive(Clone, Copy, Archive, Deserialize, Serialize)]
struct FailureRow {
    operation: OperationKey,
    attempt: u64,
    failure: Failure,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StatusFailure {
    failure: Failure,
    at_unix_nanos: Option<u64>,
    memory_id: Option<brain_core::MemoryId>,
}

impl StatusFailure {
    pub fn failure(self) -> Failure {
        self.failure
    }

    pub fn at_unix_nanos(self) -> Option<u64> {
        self.at_unix_nanos
    }

    pub fn memory_id(self) -> Option<brain_core::MemoryId> {
        self.memory_id
    }
}

impl FailureRow {
    fn status(self, txn: &ReadTransaction) -> Result<StatusFailure, SettlementError> {
        let failure = self.failure;
        let at_unix_nanos = read_pipeline(txn, failure.write)?
            .filter(|pipeline| pipeline.failure() == Some(failure))
            .and_then(|pipeline| pipeline.stages[failure.stage.index()])
            .filter(|stage| {
                stage.attempt == self.attempt
                    && stage.state == PipelineStageState::Failed(failure.cause)
            })
            .and_then(PipelineStage::at_unix_nanos);
        Ok(StatusFailure {
            failure,
            at_unix_nanos,
            memory_id: failure.write.memory_id(txn)?,
        })
    }
}

pub enum ProgressChange {
    Accept {
        obligations: Vec<Obligation>,
    },
    Start(Obligation),
    Retry(Obligation),
    Complete {
        obligation: Obligation,
        count: u64,
        extracted: Option<ExtractionYield>,
        successors: Vec<Obligation>,
    },
    Skip(Obligation),
    SkipExtractionOnAdmission(Obligation),
    Replace {
        obligation: Obligation,
        replacement: Obligation,
    },
    Fail {
        obligation: Obligation,
        cause: FailureCause,
    },
    Repair {
        obligations: Vec<Obligation>,
    },
}

pub struct Transition {
    operation: Option<OperationKey>,
    write: WriteKey,
    change: ProgressChange,
    at_unix_nanos: Option<u64>,
}

impl Transition {
    pub fn new(operation: OperationKey, write: WriteKey, change: ProgressChange) -> Self {
        Self {
            operation: Some(operation),
            write,
            change,
            at_unix_nanos: None,
        }
    }

    /// Supply the event time recorded by the operation being applied or replayed.
    pub fn with_event_time(mut self, at_unix_nanos: u64) -> Self {
        self.at_unix_nanos = Some(at_unix_nanos);
        self
    }
}

type WriteProgressRow = (u64, u64);

#[derive(Clone, Copy)]
struct WriteProgress {
    attempt: u64,
    outstanding: u64,
}

impl From<WriteProgressRow> for WriteProgress {
    fn from((attempt, outstanding): WriteProgressRow) -> Self {
        Self {
            attempt,
            outstanding,
        }
    }
}

/// What one extraction verdict derived from its memory, journalled on the
/// extraction obligation's completion.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ExtractionYield {
    pub entities: u32,
    pub statements: u32,
    pub relations: u32,
    /// Extracted statements and relations the space's schema or merges left out.
    pub dropped: u32,
    /// Model tokens the verdict's compose attempt spent; `None` when no model
    /// call was made or the provider reported no usage.
    pub usage: Option<DerivationUsage>,
}

/// Model tokens one derivation attempt spent, as its provider reported them.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct DerivationUsage {
    /// Every input token, cached ones included.
    pub prompt_tokens: u64,
    /// The input tokens served from the provider's prompt cache.
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
}

impl DerivationUsage {
    /// The usage a provider reported as `[input, cached, output, reasoning]`
    /// tokens; `None` when it reported none.
    #[must_use]
    pub fn reported(
        [prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens]: [u64; 4],
    ) -> Option<Self> {
        (prompt_tokens != 0 || completion_tokens != 0 || reasoning_tokens != 0).then_some(Self {
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            reasoning_tokens,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum WriteEvent {
    Accepted,
    RepairStarted,
    Queued(Obligation),
    Started(Obligation),
    Retrying(Obligation),
    Completed {
        obligation: Obligation,
        count: u64,
        extracted: Option<ExtractionYield>,
    },
    Skipped(Obligation),
    Replaced {
        obligation: Obligation,
        replacement: Obligation,
    },
    Failed(Failure),
    Settled,
    /// The write's attempt ended with nothing outstanding and a stage failure
    /// recorded; it names the failure the write reports. Only an operator
    /// repair opens a new attempt, which ends in `Settled` or `Halted` again.
    Halted(Failure),
    Superseded {
        memory_id: [u8; 16],
        by_memory: Option<[u8; 16]>,
        ordinal: u16,
    },
    Forgotten {
        memory_id: [u8; 16],
        mode: HistoryForgetMode,
        ordinal: u16,
    },
    Restored {
        memory_id: [u8; 16],
        ordinal: u16,
    },
    HistoryChanged {
        memory_id: [u8; 16],
        ordinal: u16,
    },
    /// A hard-forgotten memory’s history notice keeps its journal position, write, attempt and time and names no memory.
    Redacted {
        ordinal: u16,
    },
}

impl WriteEvent {
    fn redact_erased_memory(
        self,
        mut is_erased: impl FnMut([u8; 16]) -> Result<bool, SettlementError>,
    ) -> Result<Self, SettlementError> {
        match self {
            Self::Superseded {
                memory_id,
                by_memory,
                ordinal,
            } => {
                if is_erased(memory_id)? {
                    return Ok(Self::Redacted { ordinal });
                }
                let by_memory = match by_memory {
                    Some(replacement) if is_erased(replacement)? => None,
                    other => other,
                };
                Ok(Self::Superseded {
                    memory_id,
                    by_memory,
                    ordinal,
                })
            }
            Self::Forgotten {
                memory_id,
                mode: HistoryForgetMode::Soft,
                ordinal,
            }
            | Self::Restored { memory_id, ordinal }
            | Self::HistoryChanged { memory_id, ordinal }
                if is_erased(memory_id)? =>
            {
                Ok(Self::Redacted { ordinal })
            }
            Self::Queued(obligation) => Ok(Self::Queued(
                obligation.redact_erased_memory(&mut is_erased)?,
            )),
            Self::Started(obligation) => Ok(Self::Started(
                obligation.redact_erased_memory(&mut is_erased)?,
            )),
            Self::Retrying(obligation) => Ok(Self::Retrying(
                obligation.redact_erased_memory(&mut is_erased)?,
            )),
            Self::Skipped(obligation) => Ok(Self::Skipped(
                obligation.redact_erased_memory(&mut is_erased)?,
            )),
            Self::Completed {
                obligation,
                count,
                extracted,
            } => Ok(Self::Completed {
                obligation: obligation.redact_erased_memory(&mut is_erased)?,
                count,
                extracted,
            }),
            Self::Replaced {
                obligation,
                replacement,
            } => Ok(Self::Replaced {
                obligation: obligation.redact_erased_memory(&mut is_erased)?,
                replacement: replacement.redact_erased_memory(&mut is_erased)?,
            }),
            _ => Ok(self),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct JournalItem {
    position: u64,
    write: WriteKey,
    attempt: u64,
    event: WriteEvent,
    at_unix_nanos: Option<u64>,
}

impl JournalItem {
    pub fn position(self) -> u64 {
        self.position
    }

    /// The pipeline write key, or the WAL position of a history notice.
    pub fn write(self) -> WriteKey {
        self.write
    }

    pub fn attempt(self) -> u64 {
        self.attempt
    }

    pub fn event(self) -> WriteEvent {
        self.event
    }

    pub fn at_unix_nanos(self) -> Option<u64> {
        self.at_unix_nanos
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum PipelineStageState {
    Queued,
    Started,
    Retrying,
    Completed,
    Failed(FailureCause),
    Skipped,
}

/// One stage of a write's current attempt: its latest state and when it was
/// reached, and when the stage first became runnable in that attempt.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct PipelineStage {
    state: PipelineStageState,
    attempt: u64,
    at_unix_nanos: Option<u64>,
    queued_at_unix_nanos: Option<u64>,
}

impl PipelineStage {
    pub fn state(self) -> PipelineStageState {
        self.state
    }

    pub fn attempt(self) -> u64 {
        self.attempt
    }

    pub fn at_unix_nanos(self) -> Option<u64> {
        self.at_unix_nanos
    }

    /// The time of the attempt's earliest `Queued` event for this stage: the
    /// acknowledgement for a stage the write queues, a predecessor's
    /// completion for a stage it queues. `None` when the attempt journalled
    /// no timed `Queued` event for the stage.
    pub fn queued_at_unix_nanos(self) -> Option<u64> {
        self.queued_at_unix_nanos
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum PipelineSummary {
    #[default]
    Processing,
    Settled,
    /// A stage failed in this attempt while other stages may still drain.
    Failed(Failure),
    /// The attempt ended with the failure recorded and nothing outstanding.
    Halted(Failure),
}

#[derive(Debug, Default, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct MemoryPipeline {
    stages: [Option<PipelineStage>; Stage::ALL.len()],
    outstanding: [u64; Stage::ALL.len()],
    summary: PipelineSummary,
}

impl MemoryPipeline {
    fn skipped_extraction(&self) -> Option<PipelineStage> {
        self.stages[Stage::Extraction.index()]
            .filter(|stage| stage.state() == PipelineStageState::Skipped)
    }

    pub fn stage(&self, stage: Stage) -> Option<PipelineStage> {
        self.stages[stage.index()]
    }

    pub fn stages(&self) -> impl Iterator<Item = (ReportedStage, PipelineStage)> + '_ {
        Stage::PROJECTED
            .into_iter()
            .filter_map(|stage| self.stage(stage).map(|entry| (stage.reported(), entry)))
    }

    pub fn summary(&self) -> PipelineSummary {
        self.summary
    }

    pub fn settled(&self) -> bool {
        self.summary == PipelineSummary::Settled
    }

    /// Whether the attempt ended in a stage failure with nothing outstanding.
    pub fn halted(&self) -> bool {
        matches!(self.summary, PipelineSummary::Halted(_))
    }

    pub fn failure(&self) -> Option<Failure> {
        match self.summary {
            PipelineSummary::Failed(failure) | PipelineSummary::Halted(failure) => Some(failure),
            PipelineSummary::Processing | PipelineSummary::Settled => None,
        }
    }

    /// Whether the work an ENCODE acknowledgment names as `stage` still holds
    /// an outstanding obligation. Extraction holds until extraction and every
    /// stage that depends on it have settled. A stage ended by a terminal
    /// failure holds nothing: it will not complete, and the failure is
    /// reported on the write's pipeline.
    pub fn holds(&self, stage: SpaceEncodeStage) -> bool {
        let stages: &[Stage] = match stage {
            SpaceEncodeStage::Embedding => &[Stage::Embedding],
            SpaceEncodeStage::AutoEdge => &[Stage::AutoEdges],
            SpaceEncodeStage::TemporalEdge => &[Stage::TemporalEdges],
            SpaceEncodeStage::Extractor => &Stage::EXTRACTION_FAMILY,
        };
        stages
            .iter()
            .any(|stage| self.outstanding[stage.index()] != 0)
    }

    /// Whether extraction or a stage depending on it ended this attempt in a
    /// terminal failure.
    pub fn extraction_failed(&self) -> bool {
        Stage::EXTRACTION_FAMILY.iter().any(|stage| {
            self.stage(*stage)
                .is_some_and(|entry| matches!(entry.state(), PipelineStageState::Failed(_)))
        })
    }

    pub fn processing_stage(&self) -> Option<ReportedStage> {
        Stage::PROJECTED
            .into_iter()
            .find(|stage| self.outstanding[stage.index()] != 0)
            .map(Stage::reported)
    }

    fn reduce_row(row: &mut Option<Self>, item: JournalItem) -> Result<(), SettlementError> {
        if let Some(pipeline) = row {
            return pipeline.reduce(item);
        }

        // A terminal event without a tracked attempt establishes only the summary.
        let summary = match item.event {
            WriteEvent::Accepted | WriteEvent::RepairStarted => PipelineSummary::Processing,
            WriteEvent::Failed(failure) => PipelineSummary::Failed(failure),
            WriteEvent::Settled => PipelineSummary::Settled,
            WriteEvent::Halted(failure) => PipelineSummary::Halted(failure),
            _ => return Ok(()),
        };
        *row = Some(Self {
            summary,
            ..Self::default()
        });
        Ok(())
    }

    fn reduce(&mut self, item: JournalItem) -> Result<(), SettlementError> {
        // Read before a failure clears the stages it ends.
        let queued_in_attempt = self.stages.map(|entry| {
            entry
                .filter(|entry| entry.attempt == item.attempt)
                .and_then(PipelineStage::queued_at_unix_nanos)
        });
        let (stage, state) = match item.event {
            WriteEvent::Accepted | WriteEvent::RepairStarted => {
                self.summary = PipelineSummary::Processing;
                return Ok(());
            }
            WriteEvent::Settled => {
                self.summary = PipelineSummary::Settled;
                return Ok(());
            }
            WriteEvent::Halted(failure) => {
                self.summary = PipelineSummary::Halted(failure);
                return Ok(());
            }
            WriteEvent::Superseded { .. }
            | WriteEvent::Forgotten { .. }
            | WriteEvent::Restored { .. }
            | WriteEvent::HistoryChanged { .. }
            | WriteEvent::Redacted { .. } => return Ok(()),
            WriteEvent::Queued(obligation) => {
                let outstanding = &mut self.outstanding[obligation.stage.index()];
                *outstanding = outstanding
                    .checked_add(1)
                    .ok_or(SettlementError::Overflow)?;
                (obligation.stage, PipelineStageState::Queued)
            }
            WriteEvent::Started(obligation) => (obligation.stage, PipelineStageState::Started),
            WriteEvent::Retrying(obligation) => (obligation.stage, PipelineStageState::Retrying),
            WriteEvent::Replaced { obligation, .. } => {
                self.release(obligation.stage)?;
                return Ok(());
            }
            WriteEvent::Completed { obligation, .. } | WriteEvent::Skipped(obligation) => {
                self.release(obligation.stage)?;
                if self.outstanding[obligation.stage.index()] != 0 {
                    return Ok(());
                }
                let state = match item.event {
                    WriteEvent::Skipped(_) => PipelineStageState::Skipped,
                    _ => PipelineStageState::Completed,
                };
                (obligation.stage, state)
            }
            WriteEvent::Failed(failure) => {
                self.summary = PipelineSummary::Failed(failure);
                for ended in failure.stage.ended_by_failure() {
                    self.outstanding[ended.index()] = 0;
                    let stage = &mut self.stages[ended.index()];
                    if stage.is_some_and(|entry| {
                        matches!(
                            entry.state,
                            PipelineStageState::Queued
                                | PipelineStageState::Started
                                | PipelineStageState::Retrying
                        )
                    }) {
                        *stage = None;
                    }
                }
                (failure.stage, PipelineStageState::Failed(failure.cause))
            }
        };
        let queued_at = queued_in_attempt[stage.index()];
        let queued_at_unix_nanos = match state {
            PipelineStageState::Queued => queued_at.or(item.at_unix_nanos),
            _ => queued_at,
        };
        self.stages[stage.index()] = Some(PipelineStage {
            state,
            attempt: item.attempt,
            at_unix_nanos: item.at_unix_nanos,
            queued_at_unix_nanos,
        });
        Ok(())
    }

    fn release(&mut self, stage: Stage) -> Result<(), SettlementError> {
        let outstanding = &mut self.outstanding[stage.index()];
        *outstanding = outstanding
            .checked_sub(1)
            .ok_or(SettlementError::Inconsistent)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MissedEvents {
    first_missed: u64,
    last_missed: u64,
}

impl MissedEvents {
    pub fn first_missed(self) -> u64 {
        self.first_missed
    }

    pub fn last_missed(self) -> u64 {
        self.last_missed
    }
}

pub struct EventPage {
    missed: Option<MissedEvents>,
    items: Vec<JournalItem>,
}

impl EventPage {
    pub fn into_parts(self) -> (Option<MissedEvents>, Vec<JournalItem>) {
        (self.missed, self.items)
    }
}

#[derive(Archive, Deserialize, Serialize)]
struct Summary {
    accepted: Option<WriteKey>,
    queued: [u64; Stage::PROJECTED.len()],
    running: [u64; Stage::PROJECTED.len()],
    failed_writes: u64,
    /// Resolution states reported beside `failed_writes`, never folded into
    /// it and never holding settlement.
    resolution: ResolutionCounts,
    tail: u64,
    retained_events: NonZeroU64,
}

impl Default for Summary {
    fn default() -> Self {
        Self::new(RETAINED_EVENTS)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StageCounts {
    queued: u64,
    running: u64,
}

impl StageCounts {
    pub fn queued(self) -> u64 {
        self.queued
    }

    pub fn running(self) -> u64 {
        self.running
    }

    pub fn pending(self) -> u64 {
        self.queued + self.running
    }
}

pub struct SpaceSettlement {
    summary: Summary,
    settled_through_lsn: u64,
    first_failure: Option<FailureRow>,
    latest_failure: Option<FailureRow>,
}

impl SpaceSettlement {
    /// Replay up to one page from the pinned generation. A fresh step clears the
    /// inactive bank in the same transaction, then replays from the journal floor.
    /// A continuation resumes strictly after the returned position.
    /// Commit the cursor with the bank writes and abort the transaction on error.
    /// The returned boolean says the source snapshot's tail was reached. Before
    /// publication, continue from the same cursor with a newer source read
    /// transaction to catch up to the current tail of the same generation.
    #[cfg(target_os = "linux")]
    pub fn rebuild_pipeline_step(
        source: &ReadTransaction,
        destination: &WriteTransaction,
        identity: SpaceIdentity,
        after: Option<u64>,
    ) -> Result<(u64, bool), SettlementError> {
        if PublishedSpaceRecords::read_records_owner(destination)
            .map_err(|error| SettlementError::RecordsOwner(Box::new(error)))?
            != Some(identity)
            || PublishedSpaceRecords::read_snapshot_owner(source)
                .map_err(|error| SettlementError::RecordsOwner(Box::new(error)))?
                != Some(identity)
        {
            return Err(SettlementError::ForeignGeneration);
        }

        let summary = read_summary(source)?.unwrap_or_default();
        let tail = summary.tail;
        let floor = summary.journal_floor();
        let start = after.unwrap_or(floor);
        if start > tail {
            return Err(SettlementError::CursorAhead);
        }
        if start < floor {
            return Err(SettlementError::Invalid("rebuild journal cursor expired"));
        }

        let end = start.saturating_add(PAGE_EVENTS as u64).min(tail);
        let mut events = Vec::new();
        if start < end {
            let journal = source.open_table(JOURNAL)?;
            let mut position = start;
            for entry in journal.range((Excluded(start), std::ops::Bound::Included(end)))? {
                let (key, row) = entry?;
                position += 1;
                let item = decode_journal_item(row.value())?;
                if key.value() != position || item.position() != position {
                    return Err(SettlementError::Inconsistent);
                }
                events.push(item);
            }
            if position != end {
                return Err(SettlementError::Inconsistent);
            }
        }

        if after.is_none() {
            destination.delete_table(INACTIVE_PIPELINES)?;
        }
        let mut bank = destination.open_table(INACTIVE_PIPELINES)?;
        for item in events {
            let root = item.write.key();
            let mut pipeline = bank
                .get(root)?
                .map(|row| decode_pipeline(row.value()))
                .transpose()?;
            MemoryPipeline::reduce_row(&mut pipeline, item)?;
            if let Some(pipeline) = pipeline {
                let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&pipeline)?;
                bank.insert(root, bytes.as_slice())?;
            }
        }
        Ok((end, end == tail))
    }

    /// Switch banks in the transaction that publishes readiness for this generation.
    /// Abort the transaction on error.
    pub fn publish_rebuilt_pipelines(
        txn: &WriteTransaction,
        cursor: u64,
    ) -> Result<(), SettlementError> {
        let mut has_summary = false;
        let mut has_bank = false;
        for table in txn.list_tables()? {
            has_summary |= table.name() == SUMMARY.name();
            has_bank |= table.name() == INACTIVE_PIPELINES.name();
        }
        if !has_bank {
            return Err(SettlementError::Invalid(
                "inactive pipeline bank is missing",
            ));
        }
        if !has_summary {
            return Err(SettlementError::Inconsistent);
        }
        let summary = decode_summary(&txn.open_table(SUMMARY)?)?;
        if cursor != summary.tail {
            return Err(SettlementError::Invalid(
                "rebuild cursor must match journal tail",
            ));
        }
        txn.delete_table(PIPELINES)?;
        txn.rename_table(INACTIVE_PIPELINES, PIPELINES)?;
        Ok(())
    }

    pub fn accepted_write_lsn(&self) -> u64 {
        self.summary.accepted.map_or(0, WriteKey::lsn)
    }

    pub fn settled_through_lsn(&self) -> u64 {
        self.settled_through_lsn
    }

    pub fn settled(&self) -> bool {
        self.settled_through_lsn == self.accepted_write_lsn()
    }

    pub fn counts(&self, stage: ReportedStage) -> StageCounts {
        let index = stage.index();
        StageCounts {
            queued: self.summary.queued[index],
            running: self.summary.running[index],
        }
    }

    pub fn failed_writes(&self) -> u64 {
        self.summary.failed_writes
    }

    /// Open, ambiguous and unkeyed references and refused facts. None of
    /// them is a failed write, and none holds `settled`.
    pub fn resolution(&self) -> ResolutionCounts {
        self.summary.resolution
    }

    /// Apply `events` in order to the space's resolution counts, in the
    /// caller's transaction, and return the counts they leave. Call it in the
    /// transaction that applies the change being counted, so a replay that
    /// skips that change skips its events too. An event that would take a
    /// count below zero refuses the whole call and writes nothing; the caller
    /// aborts the transaction.
    ///
    /// # Errors
    /// As [`Self::record_resolution_repeated`].
    pub fn record_resolution(
        txn: &WriteTransaction,
        events: &[ResolutionEvent],
    ) -> Result<ResolutionCounts, SettlementError> {
        update_resolution(txn, |counts| {
            events
                .iter()
                .try_fold(counts, |counts, &event| counts.after(event))
        })
    }

    /// As [`Self::record_resolution`], each event applied the number of
    /// times beside it in one step: the work is proportional to the events
    /// named, never to the size of the change.
    ///
    /// # Errors
    /// [`SettlementError::ResolutionCount`] for a change past either end of
    /// a count, or the storage error redb reports.
    pub fn record_resolution_repeated(
        txn: &WriteTransaction,
        events: &[(ResolutionEvent, u64)],
    ) -> Result<ResolutionCounts, SettlementError> {
        update_resolution(txn, |counts| {
            events.iter().try_fold(counts, |counts, &(event, times)| {
                counts.after_repeated(event, times)
            })
        })
    }

    pub fn first_failure(&self) -> Option<Failure> {
        self.first_failure.map(|row| row.failure)
    }

    pub fn latest_failure(&self) -> Option<Failure> {
        self.latest_failure.map(|row| row.failure)
    }

    pub fn failure_details(
        &self,
        txn: &ReadTransaction,
    ) -> Result<(Option<StatusFailure>, Option<StatusFailure>), SettlementError> {
        self.resolve_failure_details(|row| row.status(txn))
    }

    fn resolve_failure_details(
        &self,
        mut resolve: impl FnMut(FailureRow) -> Result<StatusFailure, SettlementError>,
    ) -> Result<(Option<StatusFailure>, Option<StatusFailure>), SettlementError> {
        let first = self.first_failure.map(&mut resolve).transpose()?;
        let latest = match (self.first_failure, self.latest_failure) {
            (Some(first_row), Some(latest_row))
                if first_row.failure.write == latest_row.failure.write =>
            {
                first
            }
            (_, latest) => latest.map(resolve).transpose()?,
        };
        Ok((first, latest))
    }

    pub fn event_tail(&self) -> u64 {
        self.summary.tail
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SettlementError {
    #[cfg(target_os = "linux")]
    #[error("settlement rebuild requires the owning records generation")]
    ForeignGeneration,
    #[cfg(target_os = "linux")]
    #[error("settlement rebuild records owner: {0}")]
    RecordsOwner(#[source] Box<SpaceRecordsError>),
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error("settlement records are inconsistent")]
    Inconsistent,
    #[error("settlement record encoding: {0}")]
    Encoding(#[from] rkyv::rancor::Error),
    #[error("invalid settlement transition: {0}")]
    Invalid(&'static str),
    #[error("settlement counter or position overflow")]
    Overflow,
    #[error("event cursor is ahead of this generation's journal")]
    CursorAhead,
    #[error(transparent)]
    ResolutionCount(#[from] ResolutionCountError),
}

/// Whether the write still has this obligation queued or running.
pub fn obligation_is_open(
    txn: &WriteTransaction,
    write: WriteKey,
    obligation: Obligation,
) -> Result<bool, SettlementError> {
    Ok(txn
        .open_table(OBLIGATIONS)?
        .get(obligation.key(write.key()))?
        .is_some())
}

/// Initialize the settlement ledger in the transaction creating the generation.
pub fn initialize_settlement(txn: &WriteTransaction) -> Result<(), SettlementError> {
    initialize_with_summary(txn, Summary::default())
}

fn initialize_with_summary(
    txn: &WriteTransaction,
    summary: Summary,
) -> Result<(), SettlementError> {
    let mut table = txn.open_table(SUMMARY)?;
    if table.get(())?.is_none() {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&summary)?;
        table.insert((), bytes.as_slice())?;
    }
    txn.open_table(PENDING)?;
    txn.open_table(OBLIGATIONS)?;
    txn.open_table(FAILED)?;
    txn.open_table(FAILURE_ORDER)?;
    txn.open_table(APPLIED)?;
    txn.open_table(JOURNAL)?;
    txn.open_table(PIPELINES)?;
    Ok(())
}

/// Replaces the space's resolution counts with what `change` makes of them,
/// writing the summary only when they changed.
fn update_resolution(
    txn: &WriteTransaction,
    change: impl FnOnce(ResolutionCounts) -> Result<ResolutionCounts, ResolutionCountError>,
) -> Result<ResolutionCounts, SettlementError> {
    if txn.open_table(SUMMARY)?.get(())?.is_none() {
        initialize_settlement(txn)?;
    }
    let mut table = txn.open_table(SUMMARY)?;
    let mut summary = decode_summary(&table)?;
    let counts = change(summary.resolution)?;
    if counts != summary.resolution {
        summary.resolution = counts;
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&summary)?;
        table.insert((), bytes.as_slice())?;
    }
    Ok(counts)
}

fn decode_summary(
    table: &impl ReadableTable<(), &'static [u8]>,
) -> Result<Summary, SettlementError> {
    let row = table.get(())?.ok_or(SettlementError::Inconsistent)?;
    let bytes = aligned(row.value());
    Ok(rkyv::from_bytes::<Summary, rkyv::rancor::Error>(&bytes)?)
}

fn aligned(bytes: &[u8]) -> rkyv::util::AlignedVec<16> {
    let mut aligned = rkyv::util::AlignedVec::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    aligned
}

fn decode_pipeline(bytes: &[u8]) -> Result<MemoryPipeline, SettlementError> {
    let bytes = aligned(bytes);
    Ok(rkyv::from_bytes::<MemoryPipeline, rkyv::rancor::Error>(
        &bytes,
    )?)
}

fn decode_journal_item(bytes: &[u8]) -> Result<JournalItem, SettlementError> {
    let bytes = aligned(bytes);
    Ok(rkyv::from_bytes::<JournalItem, rkyv::rancor::Error>(
        &bytes,
    )?)
}

fn decode_failure(bytes: &[u8]) -> Result<FailureRow, SettlementError> {
    let bytes = aligned(bytes);
    Ok(rkyv::from_bytes::<FailureRow, rkyv::rancor::Error>(&bytes)?)
}

fn read_summary(txn: &ReadTransaction) -> Result<Option<Summary>, SettlementError> {
    match txn.open_table(SUMMARY) {
        Ok(table) => decode_summary(&table).map(Some),
        Err(redb::TableError::TableDoesNotExist(_)) => match txn.open_table(JOURNAL) {
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
            Ok(_) => Err(SettlementError::Inconsistent),
            Err(error) => Err(error.into()),
        },
        Err(error) => Err(error.into()),
    }
}

/// Outstanding work and terminal failure for one accepted write.
pub enum WriteSettlement {
    Pending,
    Complete,
    Failed(Failure),
}

pub fn read_write_settlement(
    txn: &ReadTransaction,
    write: WriteKey,
) -> Result<WriteSettlement, SettlementError> {
    let failed = txn.open_table(FAILED)?;
    if let Some(row) = failed.get(write.key())? {
        return Ok(WriteSettlement::Failed(
            decode_failure(row.value())?.failure,
        ));
    }
    let pending = txn.open_table(PENDING)?;
    if pending.get(write.key())?.is_some() {
        return Ok(WriteSettlement::Pending);
    }
    Ok(WriteSettlement::Complete)
}

pub fn read_status(txn: &ReadTransaction) -> Result<SpaceSettlement, SettlementError> {
    let Some(summary) = read_summary(txn)? else {
        return Ok(SpaceSettlement {
            summary: Summary::default(),
            settled_through_lsn: 0,
            first_failure: None,
            latest_failure: None,
        });
    };
    let pending = txn.open_table(PENDING)?;
    let failed = txn.open_table(FAILED)?;
    let failure_order = txn.open_table(FAILURE_ORDER)?;
    let first_failure = failed
        .first()?
        .map(|(_, row)| decode_failure(row.value()))
        .transpose()?;
    let latest_failure = match failure_order.last()? {
        Some((key, _)) => {
            let (_, root) = key.value();
            let row = failed.get(root)?.ok_or(SettlementError::Inconsistent)?;
            Some(decode_failure(row.value())?)
        }
        None => None,
    };
    // Only outstanding work holds the watermark. A write whose processing
    // ended in a terminal failure is settled with that failure: it stays
    // reported through the failure fields and never holds later writes.
    let earliest_blocking = pending.first()?.map(|(key, _)| key.value().0);
    let accepted = summary.accepted.map_or(0, WriteKey::lsn);
    let settled_through_lsn = match earliest_blocking {
        Some(lsn) => accepted.min(lsn.checked_sub(1).ok_or(SettlementError::Inconsistent)?),
        None => accepted,
    };
    Ok(SpaceSettlement {
        summary,
        settled_through_lsn,
        first_failure,
        latest_failure,
    })
}

/// Read this write member within the records generation owning the transaction.
pub fn read_pipeline(
    txn: &ReadTransaction,
    write: WriteKey,
) -> Result<Option<MemoryPipeline>, SettlementError> {
    match txn.open_table(PIPELINES) {
        Ok(table) => pipeline_row(&table, write),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Read this write member as the caller's uncommitted transaction sees it.
pub fn read_pipeline_in_txn(
    txn: &WriteTransaction,
    write: WriteKey,
) -> Result<Option<MemoryPipeline>, SettlementError> {
    pipeline_row(&txn.open_table(PIPELINES)?, write)
}

fn pipeline_row(
    table: &impl ReadableTable<RootKey, &'static [u8]>,
    write: WriteKey,
) -> Result<Option<MemoryPipeline>, SettlementError> {
    table
        .get(write.key())?
        .map(|row| decode_pipeline(row.value()))
        .transpose()
}

/// Read positions strictly after `after`.
///
/// The caller validates the cursor generation and clips `limit` to the
/// subscription's admitted credit. A lag notification uses one slot.
pub fn read_events(
    txn: &ReadTransaction,
    after: u64,
    limit: usize,
) -> Result<EventPage, SettlementError> {
    let summary = read_summary(txn)?.unwrap_or_default();
    if after > summary.tail {
        return Err(SettlementError::CursorAhead);
    }
    let limit = limit.min(PAGE_EVENTS);
    let evicted_through = summary.journal_floor();
    if limit == 0 || after == summary.tail {
        return Ok(EventPage {
            missed: None,
            items: Vec::new(),
        });
    }
    let missed = (after < evicted_through).then(|| MissedEvents {
        first_missed: after + 1,
        last_missed: evicted_through,
    });
    let journal = txn.open_table(JOURNAL)?;
    let start = after.max(evicted_through);
    let items = journal
        .range((Excluded(start), Unbounded))?
        .take(limit - usize::from(missed.is_some()))
        .map(|entry| {
            let (_, row) = entry?;
            decode_journal_item(row.value())
        })
        .collect::<Result<Vec<_>, SettlementError>>()?;
    Ok(EventPage { missed, items })
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum WorkState {
    Queued,
    Running,
}

impl WorkState {
    fn from_running(running: bool) -> Self {
        if running {
            Self::Running
        } else {
            Self::Queued
        }
    }

    fn is_running(self) -> bool {
        self == Self::Running
    }
}

impl Summary {
    fn new(retained_events: NonZeroU64) -> Self {
        Self {
            accepted: None,
            queued: [0; Stage::PROJECTED.len()],
            running: [0; Stage::PROJECTED.len()],
            failed_writes: 0,
            resolution: ResolutionCounts::default(),
            tail: 0,
            retained_events,
        }
    }

    fn journal_floor(&self) -> u64 {
        self.tail.saturating_sub(self.retained_events.get())
    }

    fn append_events(
        &mut self,
        txn: &WriteTransaction,
        events: impl ExactSizeIterator<Item = WriteEvent>,
        mut item: impl FnMut(u64, WriteEvent) -> Result<JournalItem, SettlementError>,
    ) -> Result<(), SettlementError> {
        let count = u64::try_from(events.len()).map_err(|_| SettlementError::Overflow)?;
        let previous_tail = self.tail;
        let previous_floor = self.journal_floor();
        let tail = previous_tail
            .checked_add(count)
            .ok_or(SettlementError::Overflow)?;
        let floor = tail.saturating_sub(self.retained_events.get());
        let mut journal = txn.open_table(JOURNAL)?;
        for position in previous_floor + 1..=floor.min(previous_tail) {
            journal.remove(position)?;
        }
        for (position, event) in (previous_tail..tail)
            .map(|position| position + 1)
            .zip(events)
        {
            let item = item(position, event)?;
            if position > floor {
                let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&item)?;
                journal.insert(position, bytes.as_slice())?;
            }
        }
        self.tail = tail;
        Ok(())
    }

    fn adjust(
        &mut self,
        stage: Stage,
        previous: Option<WorkState>,
        next: Option<WorkState>,
    ) -> Result<(), SettlementError> {
        let index = stage.reported().index();
        let mut queued = self.queued[index];
        let mut running = self.running[index];
        if let Some(state) = previous {
            let count = if state.is_running() {
                &mut running
            } else {
                &mut queued
            };
            *count = count.checked_sub(1).ok_or(SettlementError::Inconsistent)?;
        }
        if let Some(state) = next {
            let count = if state.is_running() {
                &mut running
            } else {
                &mut queued
            };
            *count = count.checked_add(1).ok_or(SettlementError::Overflow)?;
        }
        queued
            .checked_add(running)
            .ok_or(SettlementError::Overflow)?;
        self.queued[index] = queued;
        self.running[index] = running;
        Ok(())
    }
}

struct Effects {
    progress: WriteProgress,
    obligations: Vec<(ObligationKey, Option<WorkState>)>,
    events: Vec<WriteEvent>,
    failure: Option<FailureRow>,
}

impl Effects {
    fn new(progress: WriteProgress) -> Self {
        Self {
            progress,
            obligations: Vec::new(),
            events: Vec::new(),
            failure: None,
        }
    }

    fn enqueue(
        &mut self,
        root: RootKey,
        summary: &mut Summary,
        table: &impl ReadableTable<ObligationKey, bool>,
        obligations: Vec<Obligation>,
    ) -> Result<(), SettlementError> {
        let mut seen = BTreeSet::new();
        for obligation in obligations {
            let key = obligation.key(root);
            if !seen.insert(key) || table.get(key)?.is_some() {
                return Err(SettlementError::Invalid("duplicate obligation"));
            }
            self.progress.outstanding = self
                .progress
                .outstanding
                .checked_add(1)
                .ok_or(SettlementError::Overflow)?;
            summary.adjust(obligation.stage, None, Some(WorkState::Queued))?;
            self.obligations.push((key, Some(WorkState::Queued)));
            self.events.push(WriteEvent::Queued(obligation));
        }
        Ok(())
    }

    fn release(
        &mut self,
        key: ObligationKey,
        stage: Stage,
        state: WorkState,
        summary: &mut Summary,
    ) -> Result<(), SettlementError> {
        self.progress.outstanding = self
            .progress
            .outstanding
            .checked_sub(1)
            .ok_or(SettlementError::Inconsistent)?;
        summary.adjust(stage, Some(state), None)?;
        self.obligations.push((key, None));
        Ok(())
    }

    fn change_state(
        &mut self,
        obligation: Obligation,
        key: ObligationKey,
        current: WorkState,
        next: WorkState,
        summary: &mut Summary,
    ) -> Result<(), SettlementError> {
        if current == next {
            return Err(SettlementError::Invalid(
                "obligation already in requested state",
            ));
        }
        summary.adjust(obligation.stage, Some(current), Some(next))?;
        self.obligations.push((key, Some(next)));
        self.events.push(match next {
            WorkState::Queued => WriteEvent::Retrying(obligation),
            WorkState::Running => WriteEvent::Started(obligation),
        });
        Ok(())
    }

    fn update(
        &mut self,
        transition: Transition,
        summary: &mut Summary,
        table: &impl ReadableTable<ObligationKey, bool>,
        pipeline: Option<&MemoryPipeline>,
    ) -> Result<(), SettlementError> {
        let root = transition.write.key();
        let obligation = match &transition.change {
            ProgressChange::Accept { .. } | ProgressChange::Repair { .. } => {
                return Err(SettlementError::Invalid("write already pending"));
            }
            ProgressChange::Start(obligation)
            | ProgressChange::Retry(obligation)
            | ProgressChange::Skip(obligation)
            | ProgressChange::SkipExtractionOnAdmission(obligation)
            | ProgressChange::Complete { obligation, .. }
            | ProgressChange::Replace { obligation, .. }
            | ProgressChange::Fail { obligation, .. } => *obligation,
        };
        let key = obligation.key(root);
        let current = table
            .get(key)?
            .map(|row| WorkState::from_running(row.value()))
            .ok_or(SettlementError::Invalid("unknown obligation token"))?;
        match transition.change {
            ProgressChange::Start(_) => {
                self.change_state(obligation, key, current, WorkState::Running, summary)?;
            }
            ProgressChange::Retry(_) => {
                self.change_state(obligation, key, current, WorkState::Queued, summary)?;
            }
            ProgressChange::Complete {
                count,
                extracted,
                successors,
                ..
            } => {
                if current != WorkState::Running {
                    return Err(SettlementError::Invalid(
                        "completion requires a running obligation",
                    ));
                }
                self.release(key, obligation.stage, current, summary)?;
                self.events.push(WriteEvent::Completed {
                    obligation,
                    count,
                    extracted,
                });
                self.enqueue(root, summary, table, successors)?;
            }
            ProgressChange::Skip(_) | ProgressChange::SkipExtractionOnAdmission(_) => {
                let skip_dependents = matches!(
                    transition.change,
                    ProgressChange::SkipExtractionOnAdmission(_)
                );
                if skip_dependents && obligation.stage != Stage::Extraction {
                    return Err(SettlementError::Invalid(
                        "extraction admission skip requires an extraction obligation",
                    ));
                }
                if current != WorkState::Queued {
                    return Err(SettlementError::Invalid(
                        "skip requires a queued obligation",
                    ));
                }
                self.release(key, obligation.stage, current, summary)?;
                self.events.push(WriteEvent::Skipped(obligation));
                if skip_dependents {
                    self.skip_extraction_dependents(obligation, None);
                }
            }
            ProgressChange::Replace { replacement, .. } => {
                if replacement.stage != obligation.stage || replacement.item != obligation.item {
                    return Err(SettlementError::Invalid(
                        "replacement must serve the same stage and item",
                    ));
                }
                self.release(key, obligation.stage, current, summary)?;
                self.events.push(WriteEvent::Replaced {
                    obligation,
                    replacement,
                });
                self.enqueue(root, summary, table, vec![replacement])?;
            }
            ProgressChange::Fail { cause, .. } => {
                if current != WorkState::Running {
                    return Err(SettlementError::Invalid(
                        "failure requires a running obligation",
                    ));
                }
                let ended = obligation.stage.ended_by_failure();
                let first = (root, 0, [0; 16], 0);
                let last = (root, u8::MAX, [u8::MAX; 16], u64::MAX);
                for row in table.range(first..=last)? {
                    let (key, state) = row?;
                    let key = key.value();
                    let stage = *Stage::ALL
                        .get(usize::from(key.1))
                        .ok_or(SettlementError::Inconsistent)?;
                    if ended.contains(&stage) {
                        self.release(key, stage, WorkState::from_running(state.value()), summary)?;
                    }
                }
                let failure = Failure {
                    write: transition.write,
                    stage: obligation.stage,
                    cause,
                };
                self.failure = Some(FailureRow {
                    operation: transition.operation.ok_or(SettlementError::Inconsistent)?,
                    attempt: self.progress.attempt,
                    failure,
                });
                self.events.push(WriteEvent::Failed(failure));
                if obligation.stage == Stage::Extraction {
                    self.skip_extraction_dependents(obligation, pipeline);
                }
            }
            ProgressChange::Accept { .. } | ProgressChange::Repair { .. } => {
                return Err(SettlementError::Invalid("write already pending"));
            }
        }
        Ok(())
    }

    fn skip_extraction_dependents(
        &mut self,
        extraction: Obligation,
        pipeline: Option<&MemoryPipeline>,
    ) {
        for stage in Stage::EXTRACTION_DEPENDENTS {
            if matches!(
                pipeline
                    .and_then(|pipeline| pipeline.stage(stage))
                    .map(PipelineStage::state),
                Some(
                    PipelineStageState::Completed
                        | PipelineStageState::Skipped
                        | PipelineStageState::Failed(_)
                )
            ) {
                continue;
            }
            let dependent = Obligation::new(stage, extraction.item, extraction.token);
            self.events.push(WriteEvent::Queued(dependent));
            self.events.push(WriteEvent::Skipped(dependent));
        }
    }
}

fn skipped_extraction(
    table: &impl ReadableTable<RootKey, &'static [u8]>,
    write: WriteKey,
) -> Result<Option<PipelineStage>, SettlementError> {
    Ok(table
        .get(write.key())?
        .map(|row| decode_pipeline(row.value()))
        .transpose()?
        .and_then(|pipeline| pipeline.skipped_extraction()))
}

/// Remove references to a hard-forgotten memory from retained journal rows,
/// and list it as erased exactly while one of its writes is pending.
pub fn erase_memory_from_journal(
    txn: &WriteTransaction,
    memory_id: brain_core::MemoryId,
) -> Result<(), SettlementError> {
    // A re-extraction repairs the memory's original write root and settles
    // under it, so that root is the only one to list.
    if let Some(write) = crate::space_derivation::memory_write_root(txn, memory_id)? {
        if txn.open_table(PENDING)?.get(write.key())?.is_some() {
            let id = memory_id.to_be_bytes();
            txn.open_table(ERASED_WRITES)?.insert(write.key(), id)?;
            txn.open_table(ERASED_MEMORIES)?.insert(id, ())?;
        }
    }
    let memory_id = memory_id.to_be_bytes();
    let mut has_summary = false;
    let mut has_journal = false;
    for table in txn.list_tables()? {
        has_summary |= table.name() == SUMMARY.name();
        has_journal |= table.name() == JOURNAL.name();
    }
    match (has_summary, has_journal) {
        (false, false) => return Ok(()),
        (true, true) => {}
        _ => return Err(SettlementError::Inconsistent),
    }
    let summary = decode_summary(&txn.open_table(SUMMARY)?)?;
    let mut journal = txn.open_table(JOURNAL)?;
    for position in (summary.journal_floor()..summary.tail).map(|previous| previous + 1) {
        let mut item = {
            let row = journal
                .get(position)?
                .ok_or(SettlementError::Inconsistent)?;
            decode_journal_item(row.value())?
        };
        if item.position != position {
            return Err(SettlementError::Inconsistent);
        }
        let event = item.event.redact_erased_memory(|id| Ok(id == memory_id))?;
        if event != item.event {
            item.event = event;
            let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&item)?;
            journal.insert(position, bytes.as_slice())?;
        }
    }
    Ok(())
}

/// Whether `item` names a memory whose hard forget has applied.
fn names_erased_memory(
    erased: &impl ReadableTable<[u8; 16], ()>,
    item: [u8; 16],
) -> Result<bool, SettlementError> {
    Ok(erased.get(item)?.is_some())
}

/// Append notices for history changes admitted by the history replay guard.
pub fn append_history_notices(
    txn: &WriteTransaction,
    operation: WriteKey,
    at_unix_nanos: u64,
    events: impl ExactSizeIterator<Item = WriteEvent>,
) -> Result<(), SettlementError> {
    let needs_initialization = txn.open_table(SUMMARY)?.get(())?.is_none();
    if needs_initialization {
        initialize_settlement(txn)?;
    }
    let mut table = txn.open_table(SUMMARY)?;
    let mut summary = decode_summary(&table)?;
    let erased = txn.open_table(ERASED_MEMORIES)?;
    summary.append_events(txn, events, |position, event| {
        let event = event.redact_erased_memory(|id| names_erased_memory(&erased, id))?;
        Ok(JournalItem {
            position,
            write: operation,
            attempt: 0,
            event,
            at_unix_nanos: Some(at_unix_nanos),
        })
    })?;
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&summary)?;
    table.insert((), bytes.as_slice())?;
    Ok(())
}

/// Skip queued extraction and its dependent stages in the admission transaction.
pub fn skip_extraction_on_admission(
    txn: &WriteTransaction,
    write: WriteKey,
    obligation: Obligation,
    at_unix_nanos: u64,
) -> Result<(), SettlementError> {
    apply_transition(
        txn,
        Transition {
            operation: None,
            write,
            change: ProgressChange::SkipExtractionOnAdmission(obligation),
            at_unix_nanos: Some(at_unix_nanos),
        },
    )
}

/// Apply one WAL operation member. The owner must abort the transaction on error.
pub fn apply_transition(
    txn: &WriteTransaction,
    transition: Transition,
) -> Result<(), SettlementError> {
    let operation = transition.operation;
    let root = transition.write.key();
    if root.0 == 0
        || operation.is_some_and(|operation| operation.record_lsn() < transition.write.lsn())
    {
        return Err(SettlementError::Invalid("invalid root or operation LSN"));
    }

    let mut summary_table = txn.open_table(SUMMARY)?;
    let mut summary = decode_summary(&summary_table)?;
    let mut applied = txn.open_table(APPLIED)?;
    if let Some(operation) = operation {
        if applied.get(operation.row())?.is_some() {
            return Ok(());
        }
    }
    let mut pending = txn.open_table(PENDING)?;
    let mut failed = txn.open_table(FAILED)?;
    let mut failure_order = txn.open_table(FAILURE_ORDER)?;
    let mut obligations = txn.open_table(OBLIGATIONS)?;
    let previous_failure = failed
        .get(root)?
        .map(|row| decode_failure(row.value()))
        .transpose()?;
    let progress = pending
        .get(root)?
        .map(|row| WriteProgress::from(row.value()));

    let write = transition.write;
    let at_unix_nanos = transition.at_unix_nanos;
    let mut pipelines = txn.open_table(PIPELINES)?;
    let mut pipeline = pipelines
        .get(root)?
        .map(|row| decode_pipeline(row.value()))
        .transpose()?;
    // A failure recorded in this attempt while the write's other stages
    // still drain: the write stays failed once they settle.
    let draining_failure = previous_failure
        .is_some_and(|row| progress.is_some_and(|progress| progress.attempt == row.attempt));
    let mut effects = match (transition.change, progress, previous_failure) {
        (
            ProgressChange::Accept {
                obligations: initial,
            },
            None,
            None,
        ) if operation == Some(OperationKey::wal_member(write))
            && summary.accepted.is_none_or(|accepted| write > accepted) =>
        {
            summary.accepted = Some(write);
            if let Some(entry) = initial
                .iter()
                .find(|entry| entry.stage() == Stage::Extraction)
            {
                register(Observation::Accepted {
                    write,
                    memory: brain_core::MemoryId::from_be_bytes(entry.item()),
                });
            }
            let mut effects = Effects::new(WriteProgress {
                attempt: 0,
                outstanding: 0,
            });
            effects.events.push(WriteEvent::Accepted);
            effects.enqueue(root, &mut summary, &obligations, initial)?;
            effects
        }
        (
            ProgressChange::Repair {
                obligations: initial,
            },
            None,
            Some(failure),
        ) if !initial.is_empty() => {
            let attempt = failure
                .attempt
                .checked_add(1)
                .ok_or(SettlementError::Overflow)?;
            let mut effects = Effects::new(WriteProgress {
                attempt,
                outstanding: 0,
            });
            effects.events.push(WriteEvent::RepairStarted);
            effects.enqueue(root, &mut summary, &obligations, initial)?;
            effects
        }
        (
            ProgressChange::Repair {
                obligations: initial,
            },
            progress,
            None,
        ) if initial.len() == 1 && initial[0].stage == Stage::Extraction => {
            let attempt = pipeline
                .as_ref()
                .and_then(MemoryPipeline::skipped_extraction)
                .ok_or(SettlementError::Invalid("extraction was not skipped"))?
                .attempt()
                .checked_add(1)
                .ok_or(SettlementError::Overflow)?;
            let mut progress = progress.unwrap_or(WriteProgress {
                attempt,
                outstanding: 0,
            });
            progress.attempt = attempt;
            let mut effects = Effects::new(progress);
            effects.events.push(WriteEvent::RepairStarted);
            effects.enqueue(root, &mut summary, &obligations, initial)?;
            effects
        }
        // A failed stage is repaired while the write's independent stages
        // still drain: the repair opens the next attempt beside them.
        (
            ProgressChange::Repair {
                obligations: initial,
            },
            Some(progress),
            Some(failure),
        ) if !initial.is_empty() && draining_failure => {
            let attempt = failure
                .attempt
                .checked_add(1)
                .ok_or(SettlementError::Overflow)?;
            let mut effects = Effects::new(WriteProgress {
                attempt,
                outstanding: progress.outstanding,
            });
            effects.events.push(WriteEvent::RepairStarted);
            effects.enqueue(root, &mut summary, &obligations, initial)?;
            effects
        }
        (change, Some(progress), _) => {
            let mut effects = Effects::new(progress);
            effects.update(
                Transition {
                    change,
                    ..transition
                },
                &mut summary,
                &obligations,
                pipeline.as_ref(),
            )?;
            effects
        }
        _ => {
            return Err(SettlementError::Invalid(
                "write cannot accept this transition",
            ))
        }
    };

    // A failure is recorded when it happens, whether or not the write's other
    // stages still drain; a repaired write that completes clears it. The
    // write reports the failure recorded last in its current attempt.
    let terminal = effects.progress.outstanding == 0;
    let repaired = terminal && previous_failure.is_some() && !draining_failure;
    let reported_failure = effects
        .failure
        .or_else(|| previous_failure.filter(|_| draining_failure))
        .map(|row| row.failure);
    let write_failed = reported_failure.is_some();
    if effects.failure.is_some() && previous_failure.is_none() {
        summary.failed_writes = summary
            .failed_writes
            .checked_add(1)
            .ok_or(SettlementError::Overflow)?;
    }
    if repaired && effects.failure.is_none() {
        summary.failed_writes = summary
            .failed_writes
            .checked_sub(1)
            .ok_or(SettlementError::Inconsistent)?;
    }
    // Each attempt that ends with nothing outstanding has exactly one terminal
    // outcome, journaled in the transaction that ends it.
    if terminal {
        effects.events.push(match reported_failure {
            Some(failure) => WriteEvent::Halted(failure),
            None => WriteEvent::Settled,
        });
    }

    let mut erased = txn.open_table(ERASED_MEMORIES)?;
    summary.append_events(txn, effects.events.into_iter(), |position, event| {
        let event = event.redact_erased_memory(|id| names_erased_memory(&erased, id))?;
        let item = JournalItem {
            position,
            write,
            attempt: effects.progress.attempt,
            event,
            at_unix_nanos,
        };
        MemoryPipeline::reduce_row(&mut pipeline, item)?;
        Ok(item)
    })?;
    let pipeline_bytes = pipeline
        .map(|pipeline| rkyv::to_bytes::<rkyv::rancor::Error>(&pipeline))
        .transpose()?;
    let summary_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&summary)?;
    let failure_bytes = effects
        .failure
        .map(|row| {
            rkyv::to_bytes::<rkyv::rancor::Error>(&row).map(|bytes| (row.operation.row(), bytes))
        })
        .transpose()?;

    for (key, state) in effects.obligations {
        match state {
            Some(state) => obligations.insert(key, state.is_running())?,
            None => obligations.remove(key)?,
        };
    }
    let replaced = failure_bytes.is_some() || (repaired && effects.failure.is_none());
    if let Some(previous) = previous_failure.filter(|_| replaced) {
        failure_order.remove((previous.operation.row(), root))?;
        failed.remove(root)?;
    }
    if let Some((operation, bytes)) = failure_bytes {
        failed.insert(root, bytes.as_slice())?;
        failure_order.insert((operation, root), ())?;
    }
    if terminal {
        // An erased memory stays listed exactly while its admission root is
        // pending, including while this transition journals its final events.
        if let Some(memory) = txn
            .open_table(ERASED_WRITES)?
            .remove(root)?
            .map(|row| row.value())
        {
            erased.remove(memory)?;
        }
        pending.remove(root)?;
    } else {
        pending.insert(
            root,
            (effects.progress.attempt, effects.progress.outstanding),
        )?;
    }

    if let Some(bytes) = pipeline_bytes {
        pipelines.insert(root, bytes.as_slice())?;
    }
    summary_table.insert((), summary_bytes.as_slice())?;
    if let Some(operation) = operation {
        applied.insert(operation.row(), ())?;
    }
    if terminal {
        register(Observation::Terminal {
            write,
            outcome: if write_failed {
                brain_core::derivation_timing::Outcome::Failed
            } else {
                brain_core::derivation_timing::Outcome::Success
            },
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    mod erased_write_isolation;
    mod resolution_counts;
    use redb::{Database, ReadableDatabase, ReadableTableMetadata};

    use crate::tables::memory::MEMORIES_TABLE;

    use super::*;

    mod settlement_erased_release {
        use super::*;
        use brain_core::MemoryId;

        const MEMORY_WRITES: TableDefinition<[u8; 16], RootKey> =
            TableDefinition::new("__space_settlement_memory_writes");
        const FAILED_WRITES: TableDefinition<[u8; 16], RootKey> =
            TableDefinition::new("__space_settlement_failed_memory_writes");

        pub fn accept(txn: &WriteTransaction, write: WriteKey, id: MemoryId, stages: &[Stage]) {
            apply_transition(
                txn,
                Transition::new(
                    OperationKey::wal_member(write),
                    write,
                    ProgressChange::Accept {
                        obligations: stages
                            .iter()
                            .map(|stage| {
                                crate::space_derivation::memory_obligation(write, id, *stage)
                            })
                            .collect(),
                    },
                ),
            )
            .unwrap();
            txn.open_table(MEMORY_WRITES)
                .unwrap()
                .insert(id.to_be_bytes(), write.key())
                .unwrap();
        }

        fn pending(stages: &[Stage]) -> (Ledger, MemoryId) {
            let ledger = Ledger::new();
            let id = MemoryId::pack(7, 1, 1);
            let txn = ledger.db.begin_write().unwrap();
            accept(&txn, ledger.write, id, stages);
            txn.commit().unwrap();
            (ledger, id)
        }

        fn forget(ledger: &Ledger, id: MemoryId) {
            let txn = ledger.db.begin_write().unwrap();
            erase_memory_from_journal(&txn, id).unwrap();
            crate::space_derivation::remove_memory_write_identity(&txn, id).unwrap();
            txn.commit().unwrap();
        }

        fn assert_listing(txn: &WriteTransaction, write: WriteKey, id: MemoryId, listed: bool) {
            assert_eq!(
                txn.open_table(ERASED_WRITES)
                    .unwrap()
                    .get(write.key())
                    .unwrap()
                    .map(|row| row.value()),
                listed.then(|| id.to_be_bytes()),
            );
            assert_eq!(
                txn.open_table(ERASED_MEMORIES)
                    .unwrap()
                    .get(id.to_be_bytes())
                    .unwrap()
                    .map(|row| row.value()),
                listed.then_some(()),
            );
        }

        fn assert_released(ledger: &Ledger, id: MemoryId) {
            let txn = ledger.db.begin_write().unwrap();
            assert_listing(&txn, ledger.write, id, false);
            assert!(txn.open_table(OBLIGATIONS).unwrap().is_empty().unwrap());
        }

        fn assert_redacted_completion(ledger: &Ledger, stage: Stage) {
            let journal = ledger.journal();
            assert!(journal.iter().any(|item| matches!(
                item.event(),
                WriteEvent::Completed { obligation, .. }
                    if obligation.stage() == stage
                        && obligation.item() == MemoryId::NULL.to_be_bytes()
            )));
        }

        #[test]
        fn forget_with_nothing_pending_lists_nothing() {
            let (ledger, id) = pending(&[Stage::Embedding]);
            ledger.run(
                6,
                crate::space_derivation::memory_obligation(ledger.write, id, Stage::Embedding),
            );
            forget(&ledger, id);
            assert_released(&ledger, id);
        }

        #[test]
        fn forget_with_embedding_and_auto_edges_pending_releases_at_terminal() {
            let (ledger, id) = pending(&[Stage::Embedding, Stage::AutoEdges]);
            forget(&ledger, id);
            for (index, stage) in [Stage::Embedding, Stage::AutoEdges].into_iter().enumerate() {
                ledger.run(
                    6 + index as u64 * 2,
                    crate::space_derivation::memory_obligation(ledger.write, id, stage),
                );
                assert_redacted_completion(&ledger, stage);
            }
            assert_released(&ledger, id);
        }

        #[test]
        fn halted_terminal_releases_too() {
            let (ledger, id) = pending(&[Stage::Embedding]);
            forget(&ledger, id);
            ledger.fail(
                6,
                crate::space_derivation::memory_obligation(ledger.write, id, Stage::Embedding),
                FailureCause::InvalidData,
            );
            assert!(matches!(
                ledger.journal().last().unwrap().event(),
                WriteEvent::Halted(_)
            ));
            assert_released(&ledger, id);
        }

        #[test]
        fn pending_reextraction_at_forget_is_listed_and_released() {
            let (ledger, id) = pending(&[Stage::Extraction]);
            let extraction =
                crate::space_derivation::memory_obligation(ledger.write, id, Stage::Extraction);
            ledger.fail(6, extraction, FailureCause::InvalidData);

            let txn = ledger.db.begin_write().unwrap();
            let scope = crate::RowScope::from_bytes(7, [2; 16]);
            crate::test_support::write_memory(&txn, scope, id).unwrap();
            txn.open_table(MEMORY_WRITES)
                .unwrap()
                .remove(id.to_be_bytes())
                .unwrap();
            txn.open_table(FAILED_WRITES)
                .unwrap()
                .insert(id.to_be_bytes(), ledger.write.key())
                .unwrap();
            let reextract = WriteKey::new(8, 1);
            crate::MetadataDb::apply_positioned_reextract(&txn, scope, id, reextract, 108).unwrap();
            crate::test_support::hard_forget_memory(&txn, id);
            assert_listing(&txn, ledger.write, id, true);
            assert!(txn
                .open_table(PENDING)
                .unwrap()
                .get(reextract.key())
                .unwrap()
                .is_none());
            assert!(txn
                .open_table(ERASED_WRITES)
                .unwrap()
                .get(reextract.key())
                .unwrap()
                .is_none());
            txn.commit().unwrap();

            ledger.run(9, extraction);
            assert_redacted_completion(&ledger, Stage::Extraction);
            assert_released(&ledger, id);
        }

        #[cfg(all(target_os = "linux", not(miri)))]
        #[test]
        fn replay_above_durable_point_yields_same_settlement_tables() {
            use brain_core::{NamespaceId, RequestId, TxnId};
            use brain_storage::wal::payload::{
                ForgetMode, ForgetPayload, ForgetReason, SpaceEntityVectorsPayload,
                SpaceTransactionOperation, SpaceTransactionPayload,
            };
            use brain_storage::wal::{DecodeOutcome, Lsn, WalRecord};

            const DURABLE_LSN: u64 = 5;
            const AT: u64 = 1_700_000_000_000_000_000;
            let dir = tempfile::tempdir().unwrap();
            let (db, pin, active) = crate::recovery::reclaim::open_lifecycle_records(dir.path());
            let identity = pin.identity();
            let namespace = NamespaceId::from(1u32);
            let id = MemoryId::pack(1, 1, 1);
            let write = WriteKey::new(DURABLE_LSN, 0);
            let txn = db.db().begin_write().unwrap();
            crate::test_support::write_memory(
                &txn,
                crate::RowScope::new(namespace, identity.space()),
                id,
            )
            .unwrap();
            accept(&txn, write, id, &[Stage::Embedding, Stage::AutoEdges]);
            crate::memory_embed_enqueue(&txn, id, AT).unwrap();
            txn.commit().unwrap();

            let txn = db.db().begin_write().unwrap();
            let checkpoint = txn.ephemeral_savepoint().unwrap();
            txn.abort().unwrap();

            let group = SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_u128(6)),
                AT + 1,
                vec![SpaceTransactionOperation::forget(
                    ForgetPayload {
                        memory_id: id,
                        request_id: RequestId(uuid::Uuid::from_u128(6)),
                        space_id: identity.space(),
                        namespace_id: namespace,
                        mode: ForgetMode::Hard,
                        reason: ForgetReason::ClientRequest,
                    },
                    [6; 32],
                    AT + 1,
                )
                .unwrap()],
            )
            .unwrap();
            let keys = crate::tables::entity_mention::fixture_entity_keys();
            let frames = crate::memory_frames::MemoryFrameSink::new(
                pin.generation().frame_paths().unwrap(),
                identity.space(),
            );
            let vectors = crate::SpaceMemoryVectors::new(
                identity,
                namespace,
                [7; 16],
                AT + 2,
                vec![crate::MemoryVectorEntry::withdrawn(id)],
            )
            .unwrap()
            .seal(&keys)
            .unwrap();
            let mut forget_record = group.wal_record();
            forget_record.lsn = Lsn(DURABLE_LSN + 1);
            let mut vector_record = SpaceEntityVectorsPayload::new(
                identity,
                namespace,
                vectors.record().batch(),
                vectors.record().derived_at_unix_nanos(),
                vectors.body().to_vec(),
            )
            .unwrap()
            .wal_record();
            vector_record.lsn = Lsn(DURABLE_LSN + 2);
            let wal_tail = [forget_record.encode(), vector_record.encode()];
            let apply_forget = |lsn, group: &SpaceTransactionPayload| {
                pin.commit_space_transaction_without_keys(&db, namespace, active, lsn, group)
                    .unwrap();
            };
            let apply_vectors = |lsn, vectors: &crate::SealedSpaceMemoryVectors| {
                let applied = crate::commit_space_memory_vectors(
                    db.statement_write_txn().unwrap(),
                    vectors,
                    &keys,
                    &frames,
                    lsn,
                )
                .unwrap();
                assert_eq!(
                    applied.settlements(),
                    [(id, crate::MemoryVectorSettlement::Withdrawn)]
                );
            };
            let snapshot = || {
                let txn = db.read_txn().unwrap();
                let memories = txn.open_table(ERASED_MEMORIES).unwrap();
                let writes = txn.open_table(ERASED_WRITES).unwrap();
                let obligations = txn.open_table(OBLIGATIONS).unwrap();
                (
                    memories
                        .iter()
                        .unwrap()
                        .map(|row| {
                            let (key, value) = row.unwrap();
                            (key.value(), value.value())
                        })
                        .collect::<Vec<_>>(),
                    writes
                        .iter()
                        .unwrap()
                        .map(|row| {
                            let (key, value) = row.unwrap();
                            (key.value(), value.value())
                        })
                        .collect::<Vec<_>>(),
                    obligations
                        .iter()
                        .unwrap()
                        .map(|row| {
                            let (key, value) = row.unwrap();
                            (key.value(), value.value())
                        })
                        .collect::<Vec<_>>(),
                )
            };

            apply_forget(forget_record.lsn, &group);
            let live_pending = snapshot();
            assert_eq!(live_pending.0, vec![(id.to_be_bytes(), ())]);
            assert_eq!(live_pending.1, vec![(write.key(), id.to_be_bytes())]);
            assert_eq!(live_pending.2.len(), 2);
            apply_vectors(vector_record.lsn, &vectors);
            let live_terminal = snapshot();
            assert_eq!(live_terminal, (vec![], vec![], vec![]));

            let mut txn = db.db().begin_write().unwrap();
            txn.restore_savepoint(&checkpoint).unwrap();
            txn.commit().unwrap();

            let decode = |bytes: &[u8]| {
                let DecodeOutcome::Record { record, consumed } =
                    WalRecord::decode_one(bytes).unwrap()
                else {
                    panic!("expected one complete WAL frame");
                };
                assert_eq!(consumed, bytes.len());
                assert!(record.lsn.raw() > DURABLE_LSN);
                record
            };
            let record = decode(&wal_tail[0]);
            let group = SpaceTransactionPayload::decode(&record.payload).unwrap();
            apply_forget(record.lsn, &group);
            assert_eq!(snapshot(), live_pending);
            let record = decode(&wal_tail[1]);
            let payload = SpaceEntityVectorsPayload::from_wal_record(&record).unwrap();
            let vectors = crate::SealedSpaceMemoryVectors::open(
                payload.identity(),
                payload.local_namespace(),
                payload.batch(),
                payload.derived_at_unix_nanos(),
                payload.body(),
                &keys,
            )
            .unwrap();
            apply_vectors(record.lsn, &vectors);
            assert_eq!(snapshot(), live_terminal);
        }

        #[test]
        fn reclaim_leaves_pending_erased_entry() {
            let (ledger, id) = pending(&[Stage::Embedding]);
            forget(&ledger, id);
            let txn = crate::StatementWriteTransaction::begin(&ledger.db, None).unwrap();
            crate::recovery::reclaim::reclaim_in_txn(
                &txn,
                6,
                &brain_storage::wal::payload::ReclaimPayload {
                    slot_id: id.slot(),
                    old_version: id.version(),
                    new_version: id.version() + 1,
                    memory_id: id,
                    at_unix_nanos: 106,
                },
                None,
            )
            .unwrap();
            assert_listing(&txn, ledger.write, id, true);
            txn.commit().unwrap();
            ledger.run(
                7,
                crate::space_derivation::memory_obligation(ledger.write, id, Stage::Embedding),
            );
            assert_redacted_completion(&ledger, Stage::Embedding);
        }

        #[test]
        fn non_terminal_transition_keeps_erased_rows() {
            let (ledger, id) = pending(&[Stage::Embedding, Stage::AutoEdges]);
            forget(&ledger, id);
            ledger.run(
                6,
                crate::space_derivation::memory_obligation(ledger.write, id, Stage::Embedding),
            );
            let txn = ledger.db.begin_write().unwrap();
            assert_listing(&txn, ledger.write, id, true);
            assert_eq!(txn.open_table(OBLIGATIONS).unwrap().len().unwrap(), 1);
        }
    }

    #[test]
    fn a_hard_forget_redacts_every_journal_entry_naming_the_memory_but_its_forget() {
        use crate::tables::memory::flags;
        use brain_core::MemoryId;

        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let erased = MemoryId::pack(7, 1, 1);
        let empty = db.begin_write().unwrap();
        erase_memory_from_journal(&empty, erased).unwrap();
        empty.commit().unwrap();
        assert_eq!(
            read_events(&db.begin_read().unwrap(), 0, 32)
                .unwrap()
                .into_parts(),
            (None, Vec::new())
        );

        let memory_id = erased.to_be_bytes();
        let kept = MemoryId::pack(7, 2, 1).to_be_bytes();
        let original_write = WriteKey::new(1, 2);
        let forget_write = WriteKey::new(2, 3);
        let kept_superseded = WriteEvent::Superseded {
            memory_id: kept,
            by_memory: Some(memory_id),
            ordinal: 4,
        };
        let hard_forget = WriteEvent::Forgotten {
            memory_id,
            mode: HistoryForgetMode::Hard,
            ordinal: 0,
        };

        let txn = db.begin_write().unwrap();
        initialize_settlement(&txn).unwrap();
        settlement_erased_release::accept(&txn, original_write, erased, &[Stage::Embedding]);
        crate::test_support::write_memory(&txn, crate::RowScope::from_bytes(7, [2; 16]), erased)
            .unwrap();
        append_history_notices(
            &txn,
            original_write,
            10,
            [
                WriteEvent::HistoryChanged {
                    memory_id,
                    ordinal: 0,
                },
                WriteEvent::Superseded {
                    memory_id,
                    by_memory: Some(kept),
                    ordinal: 1,
                },
                WriteEvent::Forgotten {
                    memory_id,
                    mode: HistoryForgetMode::Soft,
                    ordinal: 2,
                },
                WriteEvent::Restored {
                    memory_id,
                    ordinal: 3,
                },
                kept_superseded,
            ]
            .into_iter(),
        )
        .unwrap();

        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories.get(memory_id).unwrap().unwrap().value();
            row.set_flag(flags::HARD_FORGOTTEN, true);
            memories.insert(memory_id, row).unwrap();
        }
        erase_memory_from_journal(&txn, erased).unwrap();
        append_history_notices(
            &txn,
            forget_write,
            20,
            [
                hard_forget,
                WriteEvent::HistoryChanged {
                    memory_id,
                    ordinal: 1,
                },
                kept_superseded,
            ]
            .into_iter(),
        )
        .unwrap();
        txn.commit().unwrap();

        let items = || {
            let read = db.begin_read().unwrap();
            let (missed, items) = read_events(&read, 2, 32).unwrap().into_parts();
            assert_eq!(missed, None);
            items
        };
        let before_replay = items();
        let kept_redacted = WriteEvent::Superseded {
            memory_id: kept,
            by_memory: None,
            ordinal: 4,
        };
        assert_eq!(
            before_replay
                .iter()
                .map(|item| item.event())
                .collect::<Vec<_>>(),
            [
                WriteEvent::Redacted { ordinal: 0 },
                WriteEvent::Redacted { ordinal: 1 },
                WriteEvent::Redacted { ordinal: 2 },
                WriteEvent::Redacted { ordinal: 3 },
                kept_redacted,
                hard_forget,
                WriteEvent::Redacted { ordinal: 1 },
                kept_redacted,
            ],
        );
        for (index, item) in before_replay.iter().enumerate() {
            assert_eq!(item.position(), index as u64 + 3);
            assert_eq!(item.attempt(), 0);
            let (write, time) = if index < 5 {
                (original_write, 10)
            } else {
                (forget_write, 20)
            };
            assert_eq!(item.write(), write);
            assert_eq!(item.at_unix_nanos(), Some(time));
        }

        let replay = db.begin_write().unwrap();
        erase_memory_from_journal(&replay, erased).unwrap();
        replay.commit().unwrap();
        assert_eq!(items(), before_replay);
    }

    #[test]
    fn a_terminal_failure_does_not_hold_the_watermark_below_later_processed_writes() {
        let db = generation();
        let failing = WriteKey::new(5, 0);
        let later = WriteKey::new(13, 0);
        let retried = WriteKey::new(20, 0);
        let extraction = |item| Obligation::new(Stage::Extraction, [item; 16], 1);
        let apply = |operation: u64, write: WriteKey, change| {
            let txn = db.begin_write().unwrap();
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(operation, 0)),
                    write,
                    change,
                )
                .with_event_time(100 + operation),
            )
            .unwrap();
            txn.commit().unwrap();
        };
        let accept = |obligation| ProgressChange::Accept {
            obligations: vec![obligation],
        };
        let complete = |obligation| ProgressChange::Complete {
            obligation,
            count: 1,
            extracted: None,
            successors: Vec::new(),
        };
        let status = || read_status(&db.begin_read().unwrap()).unwrap();

        apply(5, failing, accept(extraction(1)));
        apply(13, later, accept(extraction(2)));
        apply(14, failing, ProgressChange::Start(extraction(1)));
        apply(
            15,
            failing,
            ProgressChange::Fail {
                obligation: extraction(1),
                cause: FailureCause::InvalidData,
            },
        );
        apply(16, later, ProgressChange::Start(extraction(2)));
        apply(17, later, complete(extraction(2)));

        let settled = status();
        assert_eq!(settled.settled_through_lsn(), 13);
        assert!(settled.settled(), "a terminal failure is settled with it");
        assert_eq!(settled.failed_writes(), 1);
        assert_eq!(settled.first_failure().map(|f| f.write()), Some(failing));

        // A transient failure goes back to the queue and still holds the watermark.
        apply(20, retried, accept(extraction(3)));
        apply(21, retried, ProgressChange::Start(extraction(3)));
        apply(22, retried, ProgressChange::Retry(extraction(3)));
        let held = status();
        assert_eq!(held.settled_through_lsn(), 19);
        assert!(!held.settled());
        apply(23, retried, ProgressChange::Start(extraction(3)));
        apply(24, retried, complete(extraction(3)));
        assert_eq!(status().settled_through_lsn(), 20);
        assert_eq!(status().failed_writes(), 1);
    }

    #[test]
    fn an_extraction_failure_leaves_the_embedding_to_settle_on_its_own() {
        let db = generation();
        let write = WriteKey::new(5, 0);
        let embedding = Obligation::new(Stage::Embedding, [1; 16], 1);
        let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        let links = [
            Obligation::new(Stage::AutoEdges, [1; 16], 1),
            Obligation::new(Stage::TemporalEdges, [1; 16], 1),
        ];
        let apply = |operation: u64, change| {
            let txn = db.begin_write().unwrap();
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(operation, 0)),
                    write,
                    change,
                )
                .with_event_time(100 + operation),
            )
            .unwrap();
            txn.commit().unwrap();
        };
        let complete = |obligation| ProgressChange::Complete {
            obligation,
            count: 0,
            extracted: None,
            successors: Vec::new(),
        };
        let status = || read_status(&db.begin_read().unwrap()).unwrap();

        let mut obligations = vec![embedding, extraction];
        obligations.extend(links);
        apply(5, ProgressChange::Accept { obligations });
        apply(6, ProgressChange::Start(extraction));
        apply(
            7,
            ProgressChange::Fail {
                obligation: extraction,
                cause: FailureCause::PermanentProviderFailure,
            },
        );
        let failed = status();
        assert_eq!(failed.failed_writes(), 1, "the failure is reported at once");
        assert_eq!(failed.first_failure().map(|f| f.write()), Some(write));
        assert_eq!(
            failed.settled_through_lsn(),
            4,
            "the outstanding embedding holds the watermark"
        );
        assert!(!failed.settled());
        assert_eq!(failed.counts(ReportedStage::Embedding).pending(), 1);
        assert_eq!(failed.counts(ReportedStage::AutoEdges).pending(), 1);

        apply(8, ProgressChange::Start(embedding));
        apply(9, complete(embedding));
        for (operation, link) in (10..).step_by(2).zip(links) {
            apply(operation, ProgressChange::Start(link));
            apply(operation + 1, complete(link));
        }
        let settled = status();
        assert_eq!(settled.settled_through_lsn(), 5);
        assert!(settled.settled());
        assert_eq!(settled.failed_writes(), 1, "the write stays failed");
        assert_eq!(
            settled.first_failure().map(|f| f.stage()),
            Some(ReportedStage::Extraction)
        );
        let pipeline = read_pipeline(&db.begin_read().unwrap(), write)
            .unwrap()
            .unwrap();
        assert!(pipeline.halted());
        assert_eq!(
            pipeline.failure().map(Failure::stage),
            Some(ReportedStage::Extraction)
        );
    }

    #[test]
    fn a_failed_extraction_is_repaired_while_its_embedding_still_drains() {
        let db = generation();
        let write = WriteKey::new(5, 0);
        let embedding = Obligation::new(Stage::Embedding, [1; 16], 1);
        let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        let retried = Obligation::new(Stage::Extraction, [1; 16], 2);
        let apply = |operation: u64, change| {
            let txn = db.begin_write().unwrap();
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(operation, 0)),
                    write,
                    change,
                )
                .with_event_time(100 + operation),
            )
            .unwrap();
            txn.commit().unwrap();
        };
        let complete = |obligation| ProgressChange::Complete {
            obligation,
            count: 0,
            extracted: None,
            successors: Vec::new(),
        };
        let status = || read_status(&db.begin_read().unwrap()).unwrap();

        apply(
            5,
            ProgressChange::Accept {
                obligations: vec![embedding, extraction],
            },
        );
        apply(6, ProgressChange::Start(extraction));
        apply(
            7,
            ProgressChange::Fail {
                obligation: extraction,
                cause: FailureCause::RetryExhausted,
            },
        );
        apply(
            8,
            ProgressChange::Repair {
                obligations: vec![retried],
            },
        );
        apply(9, ProgressChange::Start(retried));
        apply(10, complete(retried));
        assert_eq!(
            status().settled_through_lsn(),
            4,
            "the embedding still holds"
        );
        apply(11, ProgressChange::Start(embedding));
        apply(12, complete(embedding));

        let repaired = status();
        assert_eq!(repaired.settled_through_lsn(), 5);
        assert_eq!(
            repaired.failed_writes(),
            0,
            "the repair cleared the failure"
        );
        assert!(repaired.first_failure().is_none());
        let pipeline = read_pipeline(&db.begin_read().unwrap(), write)
            .unwrap()
            .unwrap();
        assert_eq!(pipeline.summary(), PipelineSummary::Settled);
        assert_eq!(
            terminal_outcomes(&journal_of(&db, write)),
            vec![(1, WriteEvent::Settled)],
            "an attempt repaired before its drain ends has no terminal outcome of its own"
        );
    }

    #[test]
    fn an_embedding_failure_ends_the_links_that_need_it() {
        let db = generation();
        let write = WriteKey::new(5, 0);
        let embedding = Obligation::new(Stage::Embedding, [1; 16], 1);
        let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        let auto = Obligation::new(Stage::AutoEdges, [1; 16], 1);
        let temporal = Obligation::new(Stage::TemporalEdges, [1; 16], 1);
        let apply = |operation: u64, change| {
            let txn = db.begin_write().unwrap();
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(operation, 0)),
                    write,
                    change,
                )
                .with_event_time(100 + operation),
            )
            .unwrap();
            txn.commit().unwrap();
        };
        let status = || read_status(&db.begin_read().unwrap()).unwrap();

        apply(
            5,
            ProgressChange::Accept {
                obligations: vec![embedding, extraction, auto, temporal],
            },
        );
        apply(6, ProgressChange::Start(embedding));
        apply(
            7,
            ProgressChange::Fail {
                obligation: embedding,
                cause: FailureCause::PermanentProviderFailure,
            },
        );
        let failed = status();
        assert_eq!(failed.counts(ReportedStage::AutoEdges).pending(), 0);
        assert_eq!(failed.counts(ReportedStage::TemporalEdges).pending(), 0);
        assert_eq!(
            failed.counts(ReportedStage::Extraction).pending(),
            1,
            "extraction does not need the embedding"
        );
        assert_eq!(failed.settled_through_lsn(), 4);

        apply(8, ProgressChange::Start(extraction));
        apply(
            9,
            ProgressChange::Complete {
                obligation: extraction,
                count: 0,
                extracted: None,
                successors: Vec::new(),
            },
        );
        let settled = status();
        assert_eq!(settled.settled_through_lsn(), 5);
        assert_eq!(settled.failed_writes(), 1);
    }

    /// One write's journal entries, in commit order.
    fn journal_of(db: &Database, write: WriteKey) -> Vec<JournalItem> {
        let (_, items) = read_events(&db.begin_read().unwrap(), 0, 1024)
            .unwrap()
            .into_parts();
        items
            .into_iter()
            .filter(|item| item.write() == write)
            .collect()
    }

    fn terminal_outcomes(journal: &[JournalItem]) -> Vec<(u64, WriteEvent)> {
        journal
            .iter()
            .filter(|item| matches!(item.event(), WriteEvent::Settled | WriteEvent::Halted(_)))
            .map(|item| (item.attempt(), item.event()))
            .collect()
    }

    struct Ledger {
        db: Database,
        write: WriteKey,
    }

    impl Ledger {
        fn new() -> Self {
            Self {
                db: generation(),
                write: WriteKey::new(5, 0),
            }
        }

        fn apply(&self, operation: u64, change: ProgressChange) {
            let txn = self.db.begin_write().unwrap();
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(operation, 0)),
                    self.write,
                    change,
                )
                .with_event_time(100 + operation),
            )
            .unwrap();
            txn.commit().unwrap();
        }

        fn run(&self, operation: u64, obligation: Obligation) {
            self.apply(operation, ProgressChange::Start(obligation));
            self.apply(
                operation + 1,
                ProgressChange::Complete {
                    obligation,
                    count: 0,
                    extracted: None,
                    successors: Vec::new(),
                },
            );
        }

        fn fail(&self, operation: u64, obligation: Obligation, cause: FailureCause) {
            self.apply(operation, ProgressChange::Start(obligation));
            self.apply(operation + 1, ProgressChange::Fail { obligation, cause });
        }

        fn journal(&self) -> Vec<JournalItem> {
            journal_of(&self.db, self.write)
        }

        fn pipeline(&self) -> MemoryPipeline {
            read_pipeline(&self.db.begin_read().unwrap(), self.write)
                .unwrap()
                .unwrap()
        }
    }

    #[test]
    fn a_failed_write_with_nothing_left_in_flight_halts_in_the_failing_transaction() {
        let ledger = Ledger::new();
        let embedding = Obligation::new(Stage::Embedding, [1; 16], 1);
        let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        ledger.apply(
            5,
            ProgressChange::Accept {
                obligations: vec![embedding, extraction],
            },
        );
        ledger.run(6, embedding);
        ledger.fail(8, extraction, FailureCause::RetryExhausted);

        let journal = ledger.journal();
        let failing: Vec<_> = journal
            .iter()
            .filter(|item| item.at_unix_nanos() == Some(109))
            .map(|item| item.event())
            .collect();
        let halt = WriteEvent::Halted(Failure {
            write: ledger.write,
            stage: Stage::Extraction,
            cause: FailureCause::RetryExhausted,
        });
        assert!(matches!(failing.first(), Some(WriteEvent::Failed(_))));
        assert_eq!(failing.last(), Some(&halt), "{failing:?}");
        assert_eq!(terminal_outcomes(&journal), vec![(0, halt)]);
        assert_eq!(journal.last().map(|item| item.event()), Some(halt));
        let pipeline = ledger.pipeline();
        assert!(pipeline.halted());
        assert!(!pipeline.settled());
    }

    #[test]
    fn a_failure_while_an_independent_stage_drains_halts_once_the_drain_ends() {
        let ledger = Ledger::new();
        let embedding = Obligation::new(Stage::Embedding, [1; 16], 1);
        let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        ledger.apply(
            5,
            ProgressChange::Accept {
                obligations: vec![embedding, extraction],
            },
        );
        ledger.fail(6, extraction, FailureCause::PermanentProviderFailure);
        assert!(terminal_outcomes(&ledger.journal()).is_empty());
        assert!(!ledger.pipeline().halted());
        assert!(ledger.pipeline().failure().is_some());

        ledger.apply(8, ProgressChange::Start(embedding));
        assert!(terminal_outcomes(&ledger.journal()).is_empty());
        ledger.apply(
            9,
            ProgressChange::Complete {
                obligation: embedding,
                count: 0,
                extracted: None,
                successors: Vec::new(),
            },
        );

        let journal = ledger.journal();
        let halt = WriteEvent::Halted(Failure {
            write: ledger.write,
            stage: Stage::Extraction,
            cause: FailureCause::PermanentProviderFailure,
        });
        assert_eq!(terminal_outcomes(&journal), vec![(0, halt)]);
        let last = journal.last().unwrap();
        assert_eq!(
            (last.event(), last.at_unix_nanos()),
            (halt, Some(109)),
            "the halt is journaled by the transaction that ends the drain"
        );
        assert!(ledger.pipeline().halted());
    }

    #[test]
    fn a_second_failure_while_draining_halts_once_naming_the_reported_failure() {
        let ledger = Ledger::new();
        let embedding = Obligation::new(Stage::Embedding, [1; 16], 1);
        let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        ledger.apply(
            5,
            ProgressChange::Accept {
                obligations: vec![embedding, extraction],
            },
        );
        ledger.fail(6, extraction, FailureCause::RetryExhausted);
        ledger.fail(8, embedding, FailureCause::PermanentProviderFailure);

        let reported = Failure {
            write: ledger.write,
            stage: Stage::Embedding,
            cause: FailureCause::PermanentProviderFailure,
        };
        assert_eq!(
            terminal_outcomes(&ledger.journal()),
            vec![(0, WriteEvent::Halted(reported))]
        );
        assert_eq!(ledger.pipeline().failure(), Some(reported));
        let status = read_status(&ledger.db.begin_read().unwrap()).unwrap();
        assert_eq!(status.failed_writes(), 1);
        assert_eq!(status.latest_failure(), Some(reported));
    }

    #[test]
    fn a_repair_after_the_halt_opens_an_attempt_with_its_own_terminal_outcome() {
        for repair_fails in [false, true] {
            let ledger = Ledger::new();
            let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
            let retried = Obligation::new(Stage::Extraction, [1; 16], 2);
            ledger.apply(
                5,
                ProgressChange::Accept {
                    obligations: vec![extraction],
                },
            );
            ledger.fail(6, extraction, FailureCause::RetryExhausted);
            ledger.apply(
                8,
                ProgressChange::Repair {
                    obligations: vec![retried],
                },
            );
            assert!(!ledger.pipeline().halted(), "a repair reopens the write");
            if repair_fails {
                ledger.fail(9, retried, FailureCause::InvalidData);
            } else {
                ledger.run(9, retried);
            }

            let journal = ledger.journal();
            let halt = |cause| {
                WriteEvent::Halted(Failure {
                    write: ledger.write,
                    stage: Stage::Extraction,
                    cause,
                })
            };
            let second = if repair_fails {
                halt(FailureCause::InvalidData)
            } else {
                WriteEvent::Settled
            };
            assert_eq!(
                terminal_outcomes(&journal),
                vec![(0, halt(FailureCause::RetryExhausted)), (1, second)]
            );
            let repair = journal
                .iter()
                .position(|item| item.event() == WriteEvent::RepairStarted)
                .unwrap();
            let halts: Vec<_> = journal
                .iter()
                .enumerate()
                .filter(|(_, item)| matches!(item.event(), WriteEvent::Halted(_)))
                .map(|(index, _)| index)
                .collect();
            assert!(halts[0] < repair, "{journal:?}");
            assert_eq!(journal.last().map(|item| item.event()), Some(second));
            let pipeline = ledger.pipeline();
            assert_eq!(pipeline.halted(), repair_fails);
            assert_eq!(pipeline.settled(), !repair_fails);
            let status = read_status(&ledger.db.begin_read().unwrap()).unwrap();
            assert_eq!(status.failed_writes(), u64::from(repair_fails));
        }
    }

    #[test]
    fn a_successful_write_settles_exactly_once_and_never_halts() {
        let ledger = Ledger::new();
        let embedding = Obligation::new(Stage::Embedding, [1; 16], 1);
        let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        ledger.apply(
            5,
            ProgressChange::Accept {
                obligations: vec![embedding, extraction],
            },
        );
        ledger.run(6, extraction);
        assert!(terminal_outcomes(&ledger.journal()).is_empty());
        ledger.run(8, embedding);

        assert_eq!(
            terminal_outcomes(&ledger.journal()),
            vec![(0, WriteEvent::Settled)]
        );
        let pipeline = ledger.pipeline();
        assert!(pipeline.settled());
        assert!(!pipeline.halted());
    }

    #[test]
    fn memories_reported_stage() {
        assert_eq!(
            Stage::ALL.map(Stage::reported),
            [
                ReportedStage::Embedding,
                ReportedStage::Extraction,
                ReportedStage::EntityResolution,
                ReportedStage::StatementIndexing,
                ReportedStage::LexicalPublication,
                ReportedStage::StatementVectors,
                ReportedStage::AutoEdges,
                ReportedStage::TemporalEdges,
            ]
        );

        let summary = Summary {
            queued: [8, 1, 2, 3, 4, 5, 6, 7],
            running: [9, 7, 6, 5, 4, 3, 2, 1],
            ..Summary::default()
        };
        let status = SpaceSettlement {
            summary,
            settled_through_lsn: 0,
            first_failure: None,
            latest_failure: None,
        };
        for (stage, queued, running) in [
            (ReportedStage::Embedding, 8, 9),
            (ReportedStage::Extraction, 1, 7),
            (ReportedStage::EntityResolution, 2, 6),
            (ReportedStage::StatementIndexing, 3, 5),
            (ReportedStage::LexicalPublication, 4, 4),
            (ReportedStage::StatementVectors, 5, 3),
            (ReportedStage::AutoEdges, 6, 2),
            (ReportedStage::TemporalEdges, 7, 1),
        ] {
            let counts = status.counts(stage);
            assert_eq!(
                (counts.queued(), counts.running()),
                (queued, running),
                "{stage:?}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    fn identity(generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([1; 16]),
            brain_core::SpaceId::from([2; 16]),
            uuid::Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn generation() -> Database {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        initialize_settlement(&txn).unwrap();
        #[cfg(target_os = "linux")]
        {
            let mut owner = [4; 64];
            owner[..16].fill(1);
            owner[16..32].fill(2);
            owner[32..48].fill(3);
            txn.open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
                .unwrap()
                .insert("generation", owner.as_slice())
                .unwrap();
        }
        txn.commit().unwrap();
        db
    }

    #[test]
    fn status_failure_detail_lookup_count_is_independent_of_ledger_size() {
        for (size, expected_resolutions) in [(1, 1), (2, 2), (128, 2)] {
            let db = generation();
            let txn = db.begin_write().unwrap();
            let obligation = Obligation::new(Stage::Extraction, [1; 16], 1);
            let cause = FailureCause::PermanentProviderFailure;
            let root = |index| WriteKey::new(3 * index + 1, 0);
            for index in 0..size {
                let write = root(index);
                for (offset, change) in [
                    (
                        0,
                        ProgressChange::Accept {
                            obligations: vec![obligation],
                        },
                    ),
                    (1, ProgressChange::Start(obligation)),
                    (2, ProgressChange::Fail { obligation, cause }),
                ] {
                    let operation = WriteKey::new(write.lsn() + offset, 0);
                    apply_transition(
                        &txn,
                        Transition::new(OperationKey::wal_member(operation), write, change)
                            .with_event_time(100 + operation.lsn()),
                    )
                    .unwrap();
                }
            }
            txn.commit().unwrap();

            let txn = db.begin_read().unwrap();
            let status = read_status(&txn).unwrap();
            assert_eq!(status.failed_writes(), size);
            let mut resolutions = 0;
            let (first, latest) = status
                .resolve_failure_details(|row| {
                    resolutions += 1;
                    row.status(&txn)
                })
                .unwrap();
            assert_eq!(resolutions, expected_resolutions);
            if size == 1 {
                assert_eq!(first, latest);
            }
            for (detail, write) in [(first, root(0)), (latest, root(size - 1))] {
                let detail = detail.unwrap();
                assert_eq!(detail.failure().write(), write);
                assert_eq!(detail.at_unix_nanos(), Some(102 + write.lsn()));
            }
        }
    }

    #[test]
    fn memories_journal_durable_notices() {
        use brain_core::MemoryId;

        use crate::space_history::{
            append_history_at, initialize_history, HistoryChange, HistoryEvent, HistoryRetention,
        };

        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        initialize_history(&txn).unwrap();
        initialize_with_summary(&txn, Summary::new(NonZeroU64::new(3).unwrap())).unwrap();
        txn.commit().unwrap();

        let memory = MemoryId::pack(7, 1, 1);
        let replacement = MemoryId::pack(7, 2, 1);
        let superseded = HistoryEvent {
            change: HistoryChange::Superseded,
            by_memory: Some(replacement),
            actor: None,
        };
        let restored = HistoryEvent {
            change: HistoryChange::Restored,
            by_memory: None,
            actor: None,
        };
        let edited = HistoryEvent {
            change: HistoryChange::FactAdded([3; 16]),
            ..restored.clone()
        };
        let retention = HistoryRetention::DEFAULT;
        let restore_changes = [restored, edited];
        let append = |txn: &WriteTransaction, memory, lsn, step, events: &[HistoryEvent]| {
            append_history_at(txn, memory, 10, (lsn, step), events, retention).unwrap();
        };

        let initial = db.begin_write().unwrap();
        append(&initial, memory, 1, 0, std::slice::from_ref(&superseded));
        initial.commit().unwrap();
        let txn = db.begin_write().unwrap();
        append(&txn, memory, 2, 3, &restore_changes);
        txn.abort().unwrap();

        let read = db.begin_read().unwrap();
        let (_, items) = read_events(&read, 1, 32).unwrap().into_parts();
        assert!(items.is_empty());
        drop(read);

        let txn = db.begin_write().unwrap();
        append(&txn, memory, 2, 3, &restore_changes);
        append(&txn, memory, 2, 3, &restore_changes);
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let (missed, items) = read_events(&read, 0, 32).unwrap().into_parts();
        assert_eq!(missed, None);
        let memory_id = memory.to_be_bytes();
        assert_eq!(
            items
                .iter()
                .map(|item| (item.position(), item.event()))
                .collect::<Vec<_>>(),
            [
                (
                    1,
                    WriteEvent::Superseded {
                        memory_id,
                        by_memory: Some(replacement.to_be_bytes()),
                        ordinal: 0,
                    }
                ),
                (
                    2,
                    WriteEvent::Restored {
                        memory_id,
                        ordinal: 0
                    }
                ),
                (
                    3,
                    WriteEvent::HistoryChanged {
                        memory_id,
                        ordinal: 1
                    }
                ),
            ],
        );
        assert_eq!(items[2].write(), WriteKey::new(2, 3));
        assert_eq!(items[2].at_unix_nanos(), Some(10));
        assert_eq!(read_pipeline(&read, WriteKey::new(2, 3)).unwrap(), None);
        drop(read);

        for slot in 3..=11 {
            let txn = db.begin_write().unwrap();
            let stored = HistoryEvent {
                change: HistoryChange::Stored,
                by_memory: None,
                actor: None,
            };
            append(&txn, MemoryId::pack(7, slot, 1), slot + 1, 0, &[stored]);
            txn.commit().unwrap();

            if slot == 3 || slot == 11 {
                let read = db.begin_read().unwrap();
                let tail = slot + 1;
                let (missed, items) = read_events(&read, 0, 32).unwrap().into_parts();
                let missed = missed.unwrap();
                assert_eq!((missed.first_missed(), missed.last_missed()), (1, tail - 3));
                assert_eq!(
                    items.iter().map(|item| item.position()).collect::<Vec<_>>(),
                    [tail - 2, tail - 1, tail]
                );
                assert_eq!(read.open_table(JOURNAL).unwrap().len().unwrap(), 3);
                let (missed, resumed) = read_events(&read, tail - 1, 32).unwrap().into_parts();
                assert_eq!(missed, None);
                assert_eq!(resumed, items[2..]);
            }
        }

        let txn = db.begin_write().unwrap();
        append(&txn, memory, 1, 0, &[superseded]);
        txn.commit().unwrap();
        let read = db.begin_read().unwrap();
        let (_, items) = read_events(&read, 12, 32).unwrap().into_parts();
        assert!(items.is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn extraction_off_skip_projects_all_dependents() {
        use brain_core::MemoryId;
        use brain_storage::wal::Lsn;

        use crate::space_derivation::{
            admit_memory_write, memory_obligation, skip_memory_extraction,
        };

        let db = generation();
        let write = WriteKey::new(1, 0);
        let memory = MemoryId::pack(1, 1, 1);
        let txn = db.begin_write().unwrap();
        admit_memory_write(&txn, memory, Lsn(1), 0, 10, false).unwrap();
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        let extraction = memory_obligation(write, memory, Stage::Extraction);
        apply_transition(
            &txn,
            Transition::new(
                OperationKey::wal_member(WriteKey::new(2, 0)),
                write,
                ProgressChange::Start(extraction),
            ),
        )
        .unwrap();
        let journal_len = txn.open_table(JOURNAL).unwrap().len().unwrap();
        assert!(matches!(
            skip_memory_extraction(&txn, memory, 20),
            Err(SettlementError::Invalid(
                "skip requires a queued obligation"
            ))
        ));
        assert_eq!(txn.open_table(JOURNAL).unwrap().len().unwrap(), journal_len);
        txn.abort().unwrap();

        let txn = db.begin_write().unwrap();
        skip_memory_extraction(&txn, memory, 20).unwrap();
        assert_eq!(txn.open_table(OBLIGATIONS).unwrap().len().unwrap(), 2);
        txn.commit().unwrap();

        let source = db.begin_read().unwrap();
        let live = read_pipeline(&source, write).unwrap().unwrap();
        use PipelineStageState::{Queued, Skipped};
        assert_eq!(
            live.stages()
                .map(|(stage, entry)| (stage, entry.state()))
                .collect::<Vec<_>>(),
            [
                (ReportedStage::Extraction, Skipped),
                (ReportedStage::EntityResolution, Skipped),
                (ReportedStage::StatementIndexing, Skipped),
                (ReportedStage::LexicalPublication, Skipped),
                (ReportedStage::StatementVectors, Skipped),
                (ReportedStage::AutoEdges, Queued),
                (ReportedStage::TemporalEdges, Queued),
            ]
        );
        assert_eq!(live.outstanding, [0, 0, 0, 0, 0, 0, 1, 1]);
        assert_eq!(live.summary(), PipelineSummary::Processing);

        let txn = db.begin_write().unwrap();
        let (cursor, done) =
            SpaceSettlement::rebuild_pipeline_step(&source, &txn, identity(3), None).unwrap();
        assert!(done);
        SpaceSettlement::publish_rebuilt_pipelines(&txn, cursor).unwrap();
        txn.commit().unwrap();
        let rebuilt = read_pipeline(&db.begin_read().unwrap(), write)
            .unwrap()
            .unwrap();
        assert_eq!(rebuilt, live);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn space_settlement_extraction_failure_projects_all_dependents() {
        let db = generation();
        let write = WriteKey::new(1, 0);
        let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        let cause = FailureCause::PermanentProviderFailure;
        let txn = db.begin_write().unwrap();
        for (lsn, change) in [
            (
                1,
                ProgressChange::Accept {
                    obligations: vec![extraction],
                },
            ),
            (2, ProgressChange::Start(extraction)),
            (
                3,
                ProgressChange::Fail {
                    obligation: extraction,
                    cause,
                },
            ),
        ] {
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(lsn, 0)),
                    write,
                    change,
                ),
            )
            .unwrap();
        }
        txn.commit().unwrap();

        let pipeline = read_pipeline(&db.begin_read().unwrap(), write)
            .unwrap()
            .unwrap();
        assert_eq!(
            pipeline.stage(Stage::Extraction).map(|entry| entry.state()),
            Some(PipelineStageState::Failed(cause))
        );
        for stage in [
            Stage::EntityResolution,
            Stage::StatementIndexing,
            Stage::LexicalPublication,
            Stage::StatementVectors,
        ] {
            assert_eq!(
                pipeline.stage(stage).map(|entry| entry.state()),
                Some(PipelineStageState::Skipped),
                "{stage:?}"
            );
        }
        assert_eq!(
            pipeline.summary(),
            PipelineSummary::Halted(Failure {
                write,
                stage: Stage::Extraction,
                cause,
            })
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn space_settlement_extraction_failure_keeps_terminal_dependents() {
        let db = generation();
        let write = WriteKey::new(100, 0);
        let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        let lexical = Obligation::new(Stage::LexicalPublication, [1; 16], 1);
        let indexing = Obligation::new(Stage::StatementIndexing, [1; 16], 1);
        let txn = db.begin_write().unwrap();
        for (lsn, change) in [
            (
                100,
                ProgressChange::Accept {
                    obligations: vec![extraction, lexical, indexing],
                },
            ),
            (101, ProgressChange::Skip(lexical)),
            (102, ProgressChange::Start(extraction)),
            (
                103,
                ProgressChange::Fail {
                    obligation: extraction,
                    cause: FailureCause::PermanentProviderFailure,
                },
            ),
        ] {
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(lsn, 0)),
                    write,
                    change,
                )
                .with_event_time(lsn),
            )
            .unwrap();
        }
        txn.commit().unwrap();

        let pipeline = read_pipeline(&db.begin_read().unwrap(), write)
            .unwrap()
            .unwrap();
        for (stage, at) in [(lexical.stage(), 101), (indexing.stage(), 103)] {
            let entry = pipeline.stage(stage).unwrap();
            assert_eq!(entry.state(), PipelineStageState::Skipped);
            assert_eq!(entry.at_unix_nanos(), Some(at), "{stage:?}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn space_settlement_stage_keeps_when_its_attempt_queued_it() {
        let db = generation();
        let write = WriteKey::new(100, 0);
        let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        let resolution = Obligation::new(Stage::EntityResolution, [1; 16], 1);
        let embedding = Obligation::new(Stage::Embedding, [1; 16], 1);
        let txn = db.begin_write().unwrap();
        for (lsn, change) in [
            (
                100,
                ProgressChange::Accept {
                    obligations: vec![extraction, embedding],
                },
            ),
            (104, ProgressChange::Start(embedding)),
            (
                105,
                ProgressChange::Complete {
                    obligation: embedding,
                    count: 1,
                    extracted: None,
                    successors: vec![],
                },
            ),
            (109, ProgressChange::Start(extraction)),
            (
                110,
                ProgressChange::Complete {
                    obligation: extraction,
                    count: 1,
                    extracted: None,
                    successors: vec![resolution],
                },
            ),
            (112, ProgressChange::Start(resolution)),
        ] {
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(lsn, 0)),
                    write,
                    change,
                )
                .with_event_time(lsn),
            )
            .unwrap();
        }
        txn.commit().unwrap();

        let pipeline = read_pipeline(&db.begin_read().unwrap(), write)
            .unwrap()
            .unwrap();
        for (stage, state, queued_at, at) in [
            (Stage::Embedding, PipelineStageState::Completed, 100, 105),
            (Stage::Extraction, PipelineStageState::Completed, 100, 110),
            (
                Stage::EntityResolution,
                PipelineStageState::Started,
                110,
                112,
            ),
        ] {
            let entry = pipeline.stage(stage).unwrap();
            assert_eq!(entry.state(), state, "{stage:?}");
            assert_eq!(entry.queued_at_unix_nanos(), Some(queued_at), "{stage:?}");
            assert_eq!(entry.at_unix_nanos(), Some(at), "{stage:?}");
        }

        // A replacement queues the stage again inside the same attempt; the
        // stage keeps the attempt's first queue time.
        let replacement = Obligation::new(Stage::EntityResolution, [1; 16], 2);
        let txn = db.begin_write().unwrap();
        apply_transition(
            &txn,
            Transition::new(
                OperationKey::wal_member(WriteKey::new(115, 0)),
                write,
                ProgressChange::Replace {
                    obligation: resolution,
                    replacement,
                },
            )
            .with_event_time(115),
        )
        .unwrap();
        txn.commit().unwrap();
        let pipeline = read_pipeline(&db.begin_read().unwrap(), write)
            .unwrap()
            .unwrap();
        let entry = pipeline.stage(Stage::EntityResolution).unwrap();
        assert_eq!(entry.state(), PipelineStageState::Queued);
        assert_eq!(entry.queued_at_unix_nanos(), Some(110));
        assert_eq!(entry.at_unix_nanos(), Some(115));

        // A repair opens a new attempt, which queues its stages afresh.
        let txn = db.begin_write().unwrap();
        apply_transition(
            &txn,
            Transition::new(
                OperationKey::wal_member(WriteKey::new(118, 0)),
                write,
                ProgressChange::Start(replacement),
            )
            .with_event_time(118),
        )
        .unwrap();
        apply_transition(
            &txn,
            Transition::new(
                OperationKey::wal_member(WriteKey::new(120, 0)),
                write,
                ProgressChange::Fail {
                    obligation: replacement,
                    cause: FailureCause::PermanentProviderFailure,
                },
            )
            .with_event_time(120),
        )
        .unwrap();
        apply_transition(
            &txn,
            Transition::new(
                OperationKey::wal_member(WriteKey::new(130, 0)),
                write,
                ProgressChange::Repair {
                    obligations: vec![replacement],
                },
            )
            .with_event_time(130),
        )
        .unwrap();
        txn.commit().unwrap();
        let pipeline = read_pipeline(&db.begin_read().unwrap(), write)
            .unwrap()
            .unwrap();
        let entry = pipeline.stage(Stage::EntityResolution).unwrap();
        assert_eq!(entry.state(), PipelineStageState::Queued);
        assert_eq!(entry.queued_at_unix_nanos(), Some(130));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_settlement_skip_distinguishes_zero_count_completion_on_rebuild() {
        let db = generation();
        let write = WriteKey::new(1, 0);
        let extraction = Obligation::new(Stage::Extraction, [0; 16], 1);
        let vectors = Obligation::new(Stage::StatementVectors, [0; 16], 1);
        let txn = db.begin_write().unwrap();
        for (lsn, change) in [
            (
                1,
                ProgressChange::Accept {
                    obligations: vec![extraction, vectors],
                },
            ),
            (2, ProgressChange::Skip(extraction)),
            (3, ProgressChange::Start(vectors)),
            (
                4,
                ProgressChange::Complete {
                    obligation: vectors,
                    count: 0,
                    extracted: None,
                    successors: vec![],
                },
            ),
        ] {
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(lsn, 0)),
                    write,
                    change,
                ),
            )
            .unwrap();
        }
        txn.commit().unwrap();

        let source = db.begin_read().unwrap();
        let (_, events) = read_events(&source, 0, PAGE_EVENTS).unwrap().into_parts();
        assert_eq!(
            events.iter().map(|item| item.event()).collect::<Vec<_>>(),
            [
                WriteEvent::Accepted,
                WriteEvent::Queued(extraction),
                WriteEvent::Queued(vectors),
                WriteEvent::Skipped(extraction),
                WriteEvent::Started(vectors),
                WriteEvent::Completed {
                    obligation: vectors,
                    count: 0,
                    extracted: None,
                },
                WriteEvent::Settled,
            ]
        );
        let live = read_pipeline(&source, write).unwrap().unwrap();
        assert_eq!(
            live.stage(Stage::Extraction).unwrap().state(),
            PipelineStageState::Skipped
        );
        assert_eq!(
            live.stage(Stage::StatementVectors).unwrap().state(),
            PipelineStageState::Completed
        );

        let txn = db.begin_write().unwrap();
        assert!(txn
            .open_table(PIPELINES)
            .unwrap()
            .remove(write.key())
            .unwrap()
            .is_some());
        let (cursor, done) =
            SpaceSettlement::rebuild_pipeline_step(&source, &txn, identity(3), None).unwrap();
        assert!(done);
        SpaceSettlement::publish_rebuilt_pipelines(&txn, cursor).unwrap();
        txn.commit().unwrap();
        let rebuilt = read_pipeline(&db.begin_read().unwrap(), write)
            .unwrap()
            .unwrap();
        assert_eq!(rebuilt, live);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_settlement_rebuild_restarts() {
        let db = generation();
        let owner = identity(3);
        let txn = db.begin_write().unwrap();
        let obligation = Obligation::new(Stage::Extraction, [0; 16], 1);
        for lsn in 1..=20 {
            let write = WriteKey::new(lsn, 0);
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(write),
                    write,
                    ProgressChange::Accept {
                        obligations: vec![obligation],
                    },
                ),
            )
            .unwrap();
        }
        txn.commit().unwrap();
        let source = db.begin_read().unwrap();

        let rows = |table: redb::ReadOnlyTable<RootKey, &'static [u8]>| {
            table
                .iter()
                .unwrap()
                .map(|entry| {
                    let (key, row) = entry.unwrap();
                    (key.value(), row.value().to_vec())
                })
                .collect::<Vec<_>>()
        };
        let finish = || {
            let txn = db.begin_write().unwrap();
            let (cursor, done) =
                SpaceSettlement::rebuild_pipeline_step(&source, &txn, owner, None).unwrap();
            assert!(!done);
            txn.commit().unwrap();

            let txn = db.begin_write().unwrap();
            let (tail, done) =
                SpaceSettlement::rebuild_pipeline_step(&source, &txn, owner, Some(cursor)).unwrap();
            assert!(done);
            txn.commit().unwrap();
            tail
        };
        let publish = |tail| {
            let txn = db.begin_write().unwrap();
            SpaceSettlement::publish_rebuilt_pipelines(&txn, tail).unwrap();
            txn.commit().unwrap();
            rows(db.begin_read().unwrap().open_table(PIPELINES).unwrap())
        };

        let uninterrupted = publish(finish());
        assert_eq!(uninterrupted.len(), 20);

        let txn = db.begin_write().unwrap();
        let (_, done) = SpaceSettlement::rebuild_pipeline_step(&source, &txn, owner, None).unwrap();
        assert!(!done);
        // A candidate from an earlier attempt may include a key absent from this journal.
        txn.open_table(INACTIVE_PIPELINES)
            .unwrap()
            .insert((99, 0), uninterrupted[0].1.as_slice())
            .unwrap();
        txn.commit().unwrap();
        let interrupted = rows(
            db.begin_read()
                .unwrap()
                .open_table(INACTIVE_PIPELINES)
                .unwrap(),
        );
        assert!(interrupted.len() > 1 && interrupted.len() < uninterrupted.len());

        let txn = db.begin_write().unwrap();
        assert!(matches!(
            SpaceSettlement::rebuild_pipeline_step(&source, &txn, identity(9), None),
            Err(SettlementError::ForeignGeneration)
        ));
        txn.commit().unwrap();
        assert_eq!(
            rows(
                db.begin_read()
                    .unwrap()
                    .open_table(INACTIVE_PIPELINES)
                    .unwrap()
            ),
            interrupted
        );

        let tail = finish();
        assert_eq!(
            rows(db.begin_read().unwrap().open_table(PIPELINES).unwrap()),
            uninterrupted
        );
        assert_eq!(publish(tail), uninterrupted);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_rebuild_settlement_history() {
        let obligation = Obligation::new(Stage::Extraction, [0; 16], 1);
        let truncated = WriteKey::new(1, 0);
        let complete = WriteKey::new(1, 1);
        let mut page_ends = Vec::new();
        for members in [10, 15] {
            let db = generation();
            let txn = db.begin_write().unwrap();
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(truncated),
                    truncated,
                    ProgressChange::Accept {
                        obligations: vec![obligation],
                    },
                ),
            )
            .unwrap();
            let floor = 1;
            let tail = floor + RETAINED_EVENTS.get();
            assert!(matches!(
                SpaceSettlement::publish_rebuilt_pipelines(&txn, floor + 1),
                Err(SettlementError::Invalid(
                    "inactive pipeline bank is missing"
                ))
            ));
            let mut active = txn.open_table(PIPELINES).unwrap();
            assert!(active.remove(truncated.key()).unwrap().is_some());
            drop(active);
            let mut journal = txn.open_table(JOURNAL).unwrap();
            assert!(journal.remove(floor).unwrap().is_some());
            for position in floor + 2..=tail {
                let (write, event) = match position - floor {
                    3 => (complete, WriteEvent::Accepted),
                    4 => (complete, WriteEvent::Queued(obligation)),
                    33 => (complete, WriteEvent::Skipped(obligation)),
                    34 => (complete, WriteEvent::Settled),
                    _ => (
                        WriteKey::new(2 + position % (members - 2), 0),
                        WriteEvent::Accepted,
                    ),
                };
                let item = JournalItem {
                    position,
                    write,
                    event,
                    attempt: 0,
                    at_unix_nanos: Some(position),
                };
                let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&item).unwrap();
                journal.insert(position, bytes.as_slice()).unwrap();
            }
            drop(journal);
            let mut summary_table = txn.open_table(SUMMARY).unwrap();
            let mut summary = decode_summary(&summary_table).unwrap();
            summary.tail = tail;
            let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&summary).unwrap();
            summary_table.insert((), bytes.as_slice()).unwrap();
            drop(summary_table);
            txn.commit().unwrap();
            let source = db.begin_read().unwrap();

            let txn = db.begin_write().unwrap();
            assert_eq!(
                SpaceSettlement::rebuild_pipeline_step(&source, &txn, identity(3), None).unwrap(),
                (floor + PAGE_EVENTS as u64, false)
            );
            txn.abort().unwrap();
            assert!(matches!(
                db.begin_read().unwrap().open_table(INACTIVE_PIPELINES),
                Err(redb::TableError::TableDoesNotExist(_))
            ));

            let mut after = None;
            let cursor = loop {
                let txn = db.begin_write().unwrap();
                let (end, done) =
                    SpaceSettlement::rebuild_pipeline_step(&source, &txn, identity(3), after)
                        .unwrap();
                assert_eq!(end - after.unwrap_or(floor), PAGE_EVENTS as u64);
                assert_eq!(done, end == tail);
                if after.is_none() {
                    page_ends.push(end);
                }
                txn.commit().unwrap();
                assert!(read_pipeline(&db.begin_read().unwrap(), complete)
                    .unwrap()
                    .is_none());
                if done {
                    break end;
                }
                after = Some(end);
            };

            let txn = db.begin_write().unwrap();
            let (change, expected) = if members == 10 {
                (ProgressChange::Skip(obligation), PipelineSummary::Settled)
            } else {
                let cause = FailureCause::PermanentProviderFailure;
                apply_transition(
                    &txn,
                    Transition::new(
                        OperationKey::wal_member(WriteKey::new(20, 0)),
                        truncated,
                        ProgressChange::Start(obligation),
                    ),
                )
                .unwrap();
                (
                    ProgressChange::Fail { obligation, cause },
                    PipelineSummary::Halted(Failure {
                        write: truncated,
                        stage: obligation.stage(),
                        cause,
                    }),
                )
            };
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(21, 0)),
                    truncated,
                    change,
                ),
            )
            .unwrap();
            assert!(matches!(
                SpaceSettlement::publish_rebuilt_pipelines(&txn, cursor),
                Err(SettlementError::Invalid(
                    "rebuild cursor must match journal tail"
                ))
            ));
            txn.commit().unwrap();

            let latest = db.begin_read().unwrap();
            assert!(read_pipeline(&latest, complete).unwrap().is_none());
            let live = read_pipeline(&latest, truncated).unwrap().unwrap();
            assert_eq!(live.summary(), expected);
            let expected_stages = match expected {
                PipelineSummary::Halted(_) => Stage::EXTRACTION_DEPENDENTS.len(),
                _ => 0,
            };
            assert_eq!(live.stages().count(), expected_stages);
            let current_tail = read_status(&latest).unwrap().event_tail();
            assert!(current_tail > cursor);

            let txn = db.begin_write().unwrap();
            assert_eq!(
                SpaceSettlement::rebuild_pipeline_step(&latest, &txn, identity(3), Some(cursor))
                    .unwrap(),
                (current_tail, true)
            );
            SpaceSettlement::publish_rebuilt_pipelines(&txn, current_tail).unwrap();
            txn.commit().unwrap();

            let read = db.begin_read().unwrap();
            assert_eq!(read_pipeline(&read, truncated).unwrap(), Some(live));
            let rebuilt = read_pipeline(&read, complete).unwrap().unwrap();
            assert!(rebuilt.settled());
            let stage = rebuilt.stage(Stage::Extraction).unwrap();
            assert_eq!(stage.state(), PipelineStageState::Skipped);
            assert_eq!(stage.at_unix_nanos(), Some(floor + 33));
            assert!(read_pipeline(&read, WriteKey::new(1, 2)).unwrap().is_none());

            let txn = db.begin_write().unwrap();
            txn.open_table(JOURNAL)
                .unwrap()
                .remove(current_tail)
                .unwrap();
            txn.commit().unwrap();
            let missing = db.begin_read().unwrap();
            let txn = db.begin_write().unwrap();
            assert!(matches!(
                SpaceSettlement::rebuild_pipeline_step(
                    &missing,
                    &txn,
                    identity(3),
                    Some(current_tail - 1)
                ),
                Err(SettlementError::Inconsistent)
            ));
            assert!(matches!(
                SpaceSettlement::rebuild_pipeline_step(
                    &missing,
                    &txn,
                    identity(3),
                    Some(floor - 1)
                ),
                Err(SettlementError::Invalid("rebuild journal cursor expired"))
            ));
            txn.abort().unwrap();
        }
        assert_eq!(page_ends[0], page_ends[1]);
    }

    #[test]
    fn memory_pipeline_projection_replays_and_keeps_failed_and_skipped() {
        let uninitialized = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let missing = WriteKey::new(1, 0);
        assert_eq!(
            read_pipeline(&uninitialized.begin_read().unwrap(), missing).unwrap(),
            None,
            "an uninitialized generation has no stage projection"
        );

        let without_projection = generation();
        let extraction = Obligation::new(Stage::Extraction, [0; 16], 1);
        let txn = without_projection.begin_write().unwrap();
        apply_transition(
            &txn,
            Transition::new(
                OperationKey::wal_member(missing),
                missing,
                ProgressChange::Accept {
                    obligations: vec![extraction],
                },
            ),
        )
        .unwrap();
        txn.open_table(PIPELINES)
            .unwrap()
            .remove(missing.key())
            .unwrap();
        txn.commit().unwrap();
        assert!(!read_status(&without_projection.begin_read().unwrap())
            .unwrap()
            .settled());
        for (lsn, change) in [
            (2, ProgressChange::Start(extraction)),
            (
                3,
                ProgressChange::Complete {
                    obligation: extraction,
                    count: 0,
                    extracted: None,
                    successors: vec![],
                },
            ),
        ] {
            let txn = without_projection.begin_write().unwrap();
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(WriteKey::new(lsn, 0)),
                    missing,
                    change,
                ),
            )
            .expect("a missing projection must not prevent settlement");
            txn.commit().unwrap();
        }
        let read = without_projection.begin_read().unwrap();
        assert_eq!(
            read_status(&read).unwrap().settled_through_lsn(),
            missing.lsn()
        );
        let terminal = read_pipeline(&read, missing).unwrap().unwrap();
        assert!(terminal.settled());
        assert_eq!(terminal.stages().count(), 0);
        let (_, events) = read_events(&read, 0, PAGE_EVENTS).unwrap().into_parts();
        assert!(matches!(
            events.last().unwrap().event(),
            WriteEvent::Settled
        ));

        let live = generation();
        let replay = generation();
        let failed = WriteKey::new(1, 0);
        let skipped = WriteKey::new(1, 1);
        let auto_edges = Obligation::new(Stage::AutoEdges, [0; 16], 1);
        let lexical = Obligation::new(Stage::LexicalPublication, [0; 16], 1);
        let skipped_extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
        let vectors = Obligation::new(Stage::StatementVectors, [2; 16], 1);
        let second_vectors = Obligation::new(Stage::StatementVectors, [3; 16], 1);
        let replacement = Obligation::new(Stage::StatementVectors, [3; 16], 2);
        for db in [&live, &replay] {
            let apply = |operation: WriteKey, write, change| {
                let txn = db.begin_write().unwrap();
                apply_transition(
                    &txn,
                    Transition::new(OperationKey::wal_member(operation), write, change)
                        .with_event_time(100 + operation.lsn()),
                )
                .unwrap();
                txn.commit().unwrap();
            };
            for root in [failed, skipped] {
                let obligations = if root == failed {
                    vec![extraction, auto_edges, lexical]
                } else {
                    vec![skipped_extraction, vectors, second_vectors]
                };
                apply(root, root, ProgressChange::Accept { obligations });
            }
            for lsn in 2..=4 {
                let root = WriteKey::new(lsn, 0);
                apply(
                    root,
                    root,
                    ProgressChange::Accept {
                        obligations: vec![],
                    },
                );
            }
            let snapshot = db.begin_read().unwrap();
            let queued = read_pipeline(&snapshot, failed).unwrap().unwrap();
            assert_eq!(queued.summary(), PipelineSummary::Processing);
            assert_eq!(queued.processing_stage(), Some(ReportedStage::Extraction));
            assert_eq!(
                queued.stage(Stage::Extraction).unwrap().state(),
                PipelineStageState::Queued
            );

            let start = WriteKey::new(10, 0);
            if std::ptr::eq(db, &live) {
                let txn = db.begin_write().unwrap();
                apply_transition(
                    &txn,
                    Transition::new(
                        OperationKey::wal_member(start),
                        failed,
                        ProgressChange::Start(extraction),
                    )
                    .with_event_time(999),
                )
                .unwrap();
                txn.abort().unwrap();
                assert_eq!(
                    read_pipeline(&db.begin_read().unwrap(), failed).unwrap(),
                    Some(queued)
                );
            }
            apply(start, failed, ProgressChange::Start(extraction));
            assert_eq!(
                read_pipeline(&db.begin_read().unwrap(), failed)
                    .unwrap()
                    .unwrap()
                    .stage(Stage::Extraction)
                    .unwrap()
                    .state(),
                PipelineStageState::Started
            );

            apply(
                WriteKey::new(11, 0),
                failed,
                ProgressChange::Retry(extraction),
            );
            assert_eq!(
                read_pipeline(&db.begin_read().unwrap(), failed)
                    .unwrap()
                    .unwrap()
                    .stage(Stage::Extraction)
                    .unwrap()
                    .state(),
                PipelineStageState::Retrying
            );
            apply(
                WriteKey::new(12, 0),
                failed,
                ProgressChange::Start(extraction),
            );
            apply(
                WriteKey::new(12, 1),
                failed,
                ProgressChange::Start(auto_edges),
            );
            apply(WriteKey::new(12, 2), failed, ProgressChange::Skip(lexical));
            apply(
                WriteKey::new(13, 0),
                failed,
                ProgressChange::Fail {
                    obligation: extraction,
                    cause: FailureCause::PermanentProviderFailure,
                },
            );
            apply(
                WriteKey::new(14, 0),
                skipped,
                ProgressChange::Skip(skipped_extraction),
            );
            apply(
                WriteKey::new(15, 0),
                skipped,
                ProgressChange::Start(vectors),
            );
            apply(
                WriteKey::new(16, 0),
                skipped,
                ProgressChange::Complete {
                    obligation: vectors,
                    count: 0,
                    extracted: None,
                    successors: vec![],
                },
            );
            let partial = read_pipeline(&db.begin_read().unwrap(), skipped)
                .unwrap()
                .unwrap();
            assert_eq!(
                partial.stage(Stage::StatementVectors).unwrap().state(),
                PipelineStageState::Started,
                "the first completion must leave the stage live"
            );
            assert_eq!(
                partial.processing_stage(),
                Some(ReportedStage::StatementVectors)
            );
            apply(
                WriteKey::new(17, 0),
                skipped,
                ProgressChange::Replace {
                    obligation: second_vectors,
                    replacement,
                },
            );
            let replaced = read_pipeline(&db.begin_read().unwrap(), skipped)
                .unwrap()
                .unwrap();
            assert_eq!(
                replaced.processing_stage(),
                Some(ReportedStage::StatementVectors)
            );
            assert_eq!(
                replaced.stage(Stage::StatementVectors).unwrap().state(),
                PipelineStageState::Queued
            );
            assert_eq!(replaced.summary(), PipelineSummary::Processing);
            apply(
                WriteKey::new(18, 0),
                skipped,
                ProgressChange::Start(replacement),
            );
            apply(
                WriteKey::new(19, 0),
                skipped,
                ProgressChange::Complete {
                    obligation: replacement,
                    count: 0,
                    extracted: None,
                    successors: vec![],
                },
            );
            let tail = read_status(&db.begin_read().unwrap()).unwrap().event_tail();
            apply(start, failed, ProgressChange::Start(extraction));
            assert_eq!(
                read_status(&db.begin_read().unwrap()).unwrap().event_tail(),
                tail
            );
            let read = db.begin_read().unwrap();
            let failure = read_pipeline(&read, failed).unwrap().unwrap();
            assert_eq!(
                failure.stage(Stage::AutoEdges).map(PipelineStage::state),
                Some(PipelineStageState::Started),
                "an extraction failure leaves the independent link stage live"
            );
            assert_eq!(
                failure.stage(Stage::LexicalPublication).unwrap().state(),
                PipelineStageState::Skipped
            );
            let extraction_failure = failure.stage(Stage::Extraction).unwrap();
            assert_eq!(
                failure.failure().unwrap().cause(),
                FailureCause::PermanentProviderFailure
            );
            assert_eq!(
                extraction_failure.state(),
                PipelineStageState::Failed(FailureCause::PermanentProviderFailure)
            );
            assert_eq!(extraction_failure.at_unix_nanos(), Some(113));
            assert_eq!(extraction_failure.attempt(), 0);
            let skipped_pipeline = read_pipeline(&read, skipped).unwrap().unwrap();
            assert!(skipped_pipeline.settled());
            assert_eq!(
                skipped_pipeline.stage(Stage::Extraction).unwrap().state(),
                PipelineStageState::Skipped
            );
            assert_eq!(
                skipped_pipeline
                    .stage(Stage::StatementVectors)
                    .unwrap()
                    .state(),
                PipelineStageState::Completed
            );
            assert!(skipped_pipeline.stage(Stage::EntityResolution).is_none());
            assert_eq!(skipped_pipeline.stages().count(), 2);
            let mut after = 0;
            let mut from_journal = MemoryPipeline::default();
            while after < tail {
                let (_, events) = read_events(&read, after, PAGE_EVENTS).unwrap().into_parts();
                after = events.last().unwrap().position();
                for item in events.into_iter().filter(|item| item.write() == skipped) {
                    from_journal.reduce(item).unwrap();
                }
            }
            assert_eq!(from_journal, skipped_pipeline);
            assert!(read_pipeline(&read, WriteKey::new(1, 2)).unwrap().is_none());
            // The independent link stage settles on its own; the write halts.
            apply(
                WriteKey::new(19, 1),
                failed,
                ProgressChange::Complete {
                    obligation: auto_edges,
                    count: 0,
                    extracted: None,
                    successors: vec![],
                },
            );
            let drained = read_pipeline(&db.begin_read().unwrap(), failed)
                .unwrap()
                .unwrap();
            assert!(matches!(drained.summary(), PipelineSummary::Halted(_)));
            apply(
                WriteKey::new(20, 0),
                failed,
                ProgressChange::Repair {
                    obligations: vec![extraction],
                },
            );
            let repaired = read_pipeline(&db.begin_read().unwrap(), failed)
                .unwrap()
                .unwrap();
            assert_eq!(repaired.summary(), PipelineSummary::Processing);
            assert_eq!(repaired.processing_stage(), Some(ReportedStage::Extraction));
            let stage = repaired.stage(Stage::Extraction).unwrap();
            assert_eq!(stage.state(), PipelineStageState::Queued);
            assert_eq!(stage.attempt(), 1);
        }
        for write in [failed, skipped] {
            assert_eq!(
                read_pipeline(&live.begin_read().unwrap(), write).unwrap(),
                read_pipeline(&replay.begin_read().unwrap(), write).unwrap()
            );
        }
    }
}
