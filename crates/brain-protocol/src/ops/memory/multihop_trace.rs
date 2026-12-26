//! Opt-in diagnostic projections for recall, inspection, and extraction.

use std::io::{self, Write};

use brain_core::nodes::{Modality, Polarity, Recurrence};
use serde::{Deserialize, Serialize};

use super::{EdgeDirectionWire, WantWire};
use crate::ops::assertion_read::{
    CreatedAtView, ModalityCodec, PolarityCodec, PromotedAssertionView, RecurrenceCodec,
};
use crate::{ServerRequestId, WireMemoryId, WireSessionId, WireUuid};

/// Encoded CBOR allowance for each diagnostic projection, including its sections.
pub const TRACE_MAX_ENCODED_BYTES: usize = 64 * 1024;
pub const TRACE_MAX_SECTION_ROWS: usize = 64;
pub const TRACE_MAX_ROW_WITNESSES: usize = 8;
/// Maximum UTF-8 byte length of a normalized diagnostic clause label.
pub const TRACE_MAX_LABEL_BYTES: usize = 256;

/// Measure the CBOR representation charged against the projection's allowance.
#[must_use]
pub fn trace_encoded_len(value: &impl Serialize) -> usize {
    #[derive(Default)]
    struct ByteCount(usize);

    impl Write for ByteCount {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut count = ByteCount::default();
    ciborium::into_writer(value, &mut count).expect("diagnostic values encode as CBOR");
    count.0
}

/// Observed work and its deterministic sample. An executed empty section has
/// zero observations. Truncation signals that the projection omitted detail.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceSection<T> {
    pub observed: u64,
    pub rows: Vec<T>,
    pub truncated: bool,
}

impl<T> Default for TraceSection<T> {
    fn default() -> Self {
        Self {
            observed: 0,
            rows: Vec::new(),
            truncated: false,
        }
    }
}

/// A nonempty half-open byte range within a source memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "TraceSpanFields")]
pub struct TraceSpan {
    start: u32,
    end: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("citation start must precede its end")]
pub struct InvalidTraceSpan;

impl TraceSpan {
    /// The source reader checks that the offsets are within the cited UTF-8
    /// memory and land on character boundaries.
    pub fn new(start: u32, end: u32) -> Result<Self, InvalidTraceSpan> {
        if start >= end {
            return Err(InvalidTraceSpan);
        }
        Ok(Self { start, end })
    }

    #[must_use]
    pub fn start(self) -> u32 {
        self.start
    }

    #[must_use]
    pub fn end(self) -> u32 {
        self.end
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TraceSpanFields {
    start: u32,
    end: u32,
}

impl TryFrom<TraceSpanFields> for TraceSpan {
    type Error = InvalidTraceSpan;

    fn try_from(fields: TraceSpanFields) -> Result<Self, Self::Error> {
        Self::new(fields.start, fields.end)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceCitation {
    pub memory_id: WireMemoryId,
    pub span: TraceSpan,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallTraceIdentity {
    /// Server build revision.
    pub build_id: String,
    pub query_id: ServerRequestId,
    #[serde(with = "crate::cbor::byte_array16")]
    pub namespace_id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub space_id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub generation_id: WireUuid,
    pub records_frontier: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay: Option<RecallTraceOverlay>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallTraceOverlay {
    #[serde(with = "crate::cbor::byte_array16")]
    pub transaction_id: WireUuid,
    pub frontier: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultihopRecallTrace {
    pub identity: RecallTraceIdentity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slots: Option<TraceSection<RecallTraceSlot>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clauses: Option<TraceSection<RecallTraceClause>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lanes: Option<TraceSection<RecallTraceLaneBudget>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispositions: Option<TraceSection<RecallTraceDisposition>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ranks: Option<TraceSection<RecallTraceRanks>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<TraceSection<RecallTraceCoverageRow>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hydration: Option<TraceSection<RecallTraceHydration>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecallTraceSlot {
    Subject {
        operand: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        direction: Option<EdgeDirectionWire>,
        resolution: RecallTraceSlotResolution<RecallTraceSlotEntity>,
    },
    Relation {
        resolution: RecallTraceSlotResolution<u32>,
    },
    AnswerType {
        resolution: RecallTraceSlotResolution<u32>,
    },
    Time {
        resolution: RecallTraceSlotResolution<TraceTimeBounds>,
    },
    Shape {
        resolution: RecallTraceSlotResolution<WantWire>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RecallTraceSlotResolution<T> {
    Unknown,
    Ambiguous { matches: u64 },
    Resolved { value: T },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallTraceSlotEntity(#[serde(with = "crate::cbor::byte_array16")] pub WireUuid);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceTimeBounds {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_unix_nanos: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until_unix_nanos: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallTraceClause {
    pub lane: RecallTraceLane,
    pub field: TracePostingField,
    pub occurrence: RecallTraceClauseOccurrence,
    pub kind: RecallTraceClauseKind,
    /// One normalized label from the authorized field or inventory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceClauseOccurrence {
    Required,
    Optional,
    Excluded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecallTraceClauseKind {
    Term,
    Phrase { slop: u32 },
    Filter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceLane {
    Semantic,
    MemoryLexical,
    StatementLexical,
    StatementVector,
    /// The answered-question lane (HyPE): the cue scored against the questions
    /// each memory answers, over the generated-question bucket.
    Hype,
    StatementSubject,
    ReverseIndex,
    TypedGraph,
    OccurrenceWalk,
    Coverage,
    Hydration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceWork {
    Candidates,
    PostingVisits,
    EvidenceLookups,
    DecodedCitations,
    EdgeVisits,
    Windows,
    Tokens,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceStatementBucket {
    Facts,
    OccurrenceAndRelationshipDocuments,
    GeneratedQuestions,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallTraceLaneBudget {
    pub lane: RecallTraceLane,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statement_bucket: Option<RecallTraceStatementBucket>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<TraceReadBackend>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lexical_fallback: Option<RecallTraceLexicalFallback>,
    pub work: RecallTraceWork,
    pub ceiling: u64,
    pub consumed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_stop: Option<RecallTraceStop>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceLexicalFallback {
    NoReader,
    SearchFailed,
    QueryRejected,
    SearchTimedOut,
    UnprovenFrontier,
    RecordsFrontierUnavailable,
    WrongGeneration,
    AheadOfRecords,
    Regressed,
    MalformedHits,
    InconsistentCoveredHit,
    ShortlistLimit,
    MissingCoveredMatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceStop {
    WorkLimit,
    CandidateLimit,
    EvidenceLimit,
    WindowLimit,
    TokenLimit,
    Deadline,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceEvidenceId {
    Memory(WireMemoryId),
    Fact(#[serde(with = "crate::cbor::byte_array16")] WireUuid),
    Event(#[serde(with = "crate::cbor::byte_array16")] WireUuid),
    Episode(#[serde(with = "crate::cbor::byte_array16")] WireUuid),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceDocumentKind {
    Occurrence,
    Relationship,
    GeneratedQuestion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceRefusal {
    UnresolvedSlot,
    SubjectMismatch,
    RelationMismatch,
    MissingEvidence,
    NotVisible,
    NotLive,
    OutsideTime,
    Duplicate,
    WorkLimit,
    Deadline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RecallTraceAdmission {
    Admitted,
    Refused { reason: RecallTraceRefusal },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallTraceDisposition {
    pub lane: RecallTraceLane,
    pub admission: RecallTraceAdmission,
    /// Number of candidates with this outcome. Scope refusals expose counts only.
    pub count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_memory_id: Option<WireMemoryId>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::cbor::opt_byte_array16"
    )]
    pub document_id: Option<WireUuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_kind: Option<TraceDocumentKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<TraceEvidenceId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallTraceRanks {
    pub memory_id: WireMemoryId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<TraceReadBackend>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane: Option<RecallTraceLane>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_rank: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fused_rank: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weighted_rank: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceCoverageDecision {
    AddsEvidence,
    FillsRemainingSlot,
    RepeatedWindow,
    NoNewEvidence,
    OutsideLimit,
    Unrenderable,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallTraceCoverageRow {
    pub memory_id: WireMemoryId,
    pub window_anchor_id: WireMemoryId,
    pub decision: RecallTraceCoverageDecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_evidence: Option<TraceSection<TraceEvidenceId>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTraceHydrationOutcome {
    Returned,
    TrimmedForBudget,
    Duplicate,
    NotVisible,
    NotLive,
    Missing,
    Deadline,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallTraceHydration {
    pub window_anchor_id: WireMemoryId,
    pub outcome: RecallTraceHydrationOutcome,
    pub tokens_used: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub witnesses: Option<TraceSection<TraceCitation>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryInspectDiagnostics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occurrences: Option<TraceSection<InspectOccurrence>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relationships: Option<TraceSection<InspectRelationshipDocument>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sieve: Option<TraceSection<InspectSieve>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posting_membership: Option<TraceSection<InspectPostingMembership>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reader_parity: Option<TraceSection<InspectReaderParity>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neighbours: Option<TraceSection<InspectNeighbour>>,
    /// Recent live timings for the inspected memory's source revision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derivation_timing: Option<InspectDerivationTiming>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectDerivationTiming {
    pub stages: Vec<InspectDerivationStage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compose_usage: Option<InspectComposeUsage>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectDerivationStage {
    pub stage: brain_core::derivation_timing::Stage,
    pub outcome: brain_core::derivation_timing::Outcome,
    pub elapsed_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectComposeUsage {
    pub input: u64,
    pub cached_input: u64,
    pub output: u64,
    pub reasoning: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceOccurrenceId {
    pub memory_id: WireMemoryId,
    pub local_id: u16,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectOccurrence {
    pub citation: TraceCitation,
    pub local_id: u16,
    pub canonical_id: TraceOccurrenceId,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::cbor::opt_strict_byte_array16"
    )]
    pub event_id: Option<WireUuid>,
    pub kind: InspectOccurrenceKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicate_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<CreatedAtView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promoted_assertion: Option<PromotedAssertionView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mentions: Option<TraceSection<InspectMention>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InspectOccurrenceKind {
    Occurrence,
    State,
    Preference,
    Plan,
    Attribute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InspectOccurrenceRole {
    Actor,
    Participant,
    Experiencer,
    Recipient,
    Patient,
    Theme,
    Origin,
    Destination,
    Beneficiary,
    Instrument,
    Place,
    Occasion,
    Reporter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectMention {
    #[serde(with = "crate::cbor::byte_array16")]
    pub entity_id: WireUuid,
    pub role: InspectOccurrenceRole,
    /// Offsets within the occurrence's source memory.
    pub span: TraceSpan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extractor_id: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectRelationshipDocument {
    #[serde(with = "crate::cbor::byte_array16")]
    pub document_id: WireUuid,
    pub citation: TraceCitation,
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject_id: WireUuid,
    pub predicate_id: u32,
    #[serde(with = "crate::cbor::byte_array16")]
    pub object_id: WireUuid,
    #[serde(with = "PolarityCodec")]
    pub polarity: Polarity,
    #[serde(with = "ModalityCodec")]
    pub modality: Modality,
    #[serde(with = "RecurrenceCodec")]
    pub recurrence: Recurrence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promoted_assertion: Option<PromotedAssertionView>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InspectProjection {
    Occurrences,
    Relationships,
    PostingMembership,
    ReaderParity,
    Neighbours,
    Receipt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InspectSieveReason {
    NotVisible,
    NotLive,
    MissingCitation,
    Unresolved,
    Pending,
    Unavailable,
    WorkLimit,
    RowLimit,
    ByteLimit,
    WitnessLimit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectSieve {
    pub projection: InspectProjection,
    pub reason: InspectSieveReason,
    pub count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TracePostingField {
    Body,
    Keyword,
    MemoryKind,
    Speaker,
    Session,
    RecordTime,
    EventTime,
    Entity,
    Subject,
    Predicate,
    Object,
    Role,
    Question,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceReadBackend {
    Records,
    NativePostings,
    Tantivy,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InspectPostingKey {
    /// One normalized term in an authorized field.
    Term {
        field: TracePostingField,
        label: String,
    },
    /// Exact posting for the cited memory's stored speaker.
    Speaker,
    Entity {
        field: TracePostingField,
        #[serde(with = "crate::cbor::byte_array16")]
        entity_id: WireUuid,
    },
    Predicate {
        predicate_id: u32,
    },
    Role {
        role: InspectOccurrenceRole,
        #[serde(with = "crate::cbor::byte_array16")]
        entity_id: WireUuid,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectPostingMembership {
    pub backend: TraceReadBackend,
    pub key: InspectPostingKey,
    pub citation: TraceCitation,
    pub present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub term_frequency: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InspectReaderState {
    Visible,
    Pending,
    Stale,
    Missing,
    Unavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InspectReaderIndex {
    MemoryText,
    StatementText,
    Occurrences,
    Facts,
    Relationships,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectReaderParity {
    pub backend: TraceReadBackend,
    pub index: InspectReaderIndex,
    pub state: InspectReaderState,
    #[serde(with = "crate::cbor::byte_array16")]
    pub generation_id: WireUuid,
    pub records_frontier: u64,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::cbor::opt_byte_array16"
    )]
    pub reader_generation_id: Option<WireUuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reader_frontier: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InspectNeighbourDirection {
    Previous,
    Next,
}

/// A visible neighbour in stored exchange order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectNeighbour {
    pub direction: InspectNeighbourDirection,
    pub session_id: WireSessionId,
    pub citation: TraceCitation,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractionReceiptView {
    pub status: ExtractionAttemptStatus,
    /// Candidates outside admission, when countable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overflow_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_totals: Option<TraceSection<ExtractionStageTotal>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidates: Option<TraceSection<ExtractionCandidateView>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtractionAttemptStatus {
    Pending,
    NoModelOutput,
    Failed,
    Incomplete,
    Complete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtractionStage {
    Parse,
    Resolve,
    Normalize,
    Dedup,
    Apply,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractionStageTotal {
    pub stage: ExtractionStage,
    pub examined: u64,
    pub dropped: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtractionDropReason {
    InvalidShape,
    InvalidRole,
    InvalidQuote,
    QuoteAbsent,
    InvalidPrecision,
    InvalidQuestion,
    UnknownEntity,
    AmbiguousEntity,
    UnknownPredicate,
    InvalidValue,
    Duplicate,
    NotLive,
    Refused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ExtractionCandidateDisposition {
    /// The candidate reached the terminal apply stage and was published.
    Applied,
    Dropped {
        stage: ExtractionStage,
        reason: ExtractionDropReason,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractionCandidateView {
    #[serde(with = "crate::cbor::byte_array16")]
    pub candidate_id: WireUuid,
    pub disposition: ExtractionCandidateDisposition,
}
