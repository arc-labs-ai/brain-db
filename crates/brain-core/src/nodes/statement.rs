//! `Statement` value types — the typed-graph statement node.
//!
//! Pure value types — no I/O, no async, no rkyv. The rkyv-archived
//! storage shape lives in `brain-metadata::tables::statement`
//! and the wire-archived shape lives in
//! `brain-protocol::ops::statement`. Conversion between this
//! brain-core value type and those crates is the respective crate's
//! responsibility (via `From` impls).
//!
//! ## Four-timestamp bi-temporal model
//!
//! Every statement carries four independent timestamps so an space can
//! answer both "what was true on date X" and "what did I believe on
//! date X" without resurrecting tombstones (Zep / Graphiti's bi-temporal
//! model, applied to a typed graph):
//!
//! | Axis         | Field                              | Meaning                                                                 |
//! | ------------ | ---------------------------------- | ----------------------------------------------------------------------- |
//! | Object time  | `valid_from_unix_nanos`            | when the fact became true in reality                                    |
//! | Object time  | `valid_to_unix_nanos`              | when the fact stopped being true in reality (open-ended when `None`)    |
//! | Record time  | `extracted_at_unix_nanos`          | when the substrate first ingested the claim                             |
//! | Record time  | `record_invalidated_at_unix_nanos` | when the substrate stopped believing the claim (open-ended when `None`) |
//!
//! Object-time and record-time diverge under late-arriving corrections.
//! Example: in May we learn that Alice changed jobs in February —
//! `valid_to = February` (object) but `record_invalidated_at = May`
//! (record). A query "what did I believe on April 1?" returns the
//! superseded statement (record axis still active then); a query "what
//! was true on April 1?" does not (object axis already closed).

use crate::truth::claim::{
    ClaimModality, Currency, Polarity, SourceGroup, TrustTier, WriterChannel,
};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::ids::AuditId;
use crate::ids::{EntityId, EvidenceOverflowId, ExtractorId, PredicateId, StatementId, SubjectId};
use crate::nodes::kinds::StatementKind;
use crate::MemoryId;

mod derived_fact;
mod literal_subject;
mod occurred_time;
mod stated_time;

pub use derived_fact::{CanonicalFact, EvidenceSpan, FactObjectKey, FactValidationError};
pub use literal_subject::{LiteralId, LiteralSubject};
pub use occurred_time::OccurredTime;
pub use stated_time::StatedTime;

// ---------------------------------------------------------------------------
// Constants.
// ---------------------------------------------------------------------------

/// Inline-evidence cap. Statements with more than
/// this many evidence entries spill to [`EvidenceRef::Overflow`].
pub const INLINE_EVIDENCE_CAP: usize = 8;

// ---------------------------------------------------------------------------
// SubjectRef.
// ---------------------------------------------------------------------------

/// The subject of a statement — a resolved entity, the source memory
/// itself, or a pending resolution audit (when the resolver returns
/// `Ambiguous`).
///
/// `Memory` lets a statement be *about a memory* rather than an entity —
/// e.g. a temporal Event ("this memory's content occurred on
/// 2020-01-15"), where there is no natural entity subject. Entity ids
/// (UUID) and memory ids (packed u128) occupy disjoint byte spaces, so
/// the by-subject index keys both by their raw 16 bytes without a kind
/// discriminant in the key; the row's `subject_kind` disambiguates on
/// read.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum SubjectRef {
    Entity(EntityId),
    /// The statement is about the source memory itself (no entity
    /// subject). Used by the temporal-expressions extractor for Event
    /// statements.
    Memory(MemoryId),
    /// The resolver returned `Ambiguous`; the bound audit row records
    /// the candidate set. Query paths excluding pending subjects skip
    /// these.
    Pending(AuditId),
    /// Words no entity is bound to ([`LiteralSubject`]); the statement's
    /// `literal_subject` holds them.
    Literal(LiteralId),
}

impl SubjectRef {
    /// Returns the resolved entity id if this is `Entity`, else `None`.
    #[must_use]
    pub fn as_entity(&self) -> Option<EntityId> {
        match self {
            Self::Entity(id) => Some(*id),
            Self::Memory(_) | Self::Pending(_) | Self::Literal(_) => None,
        }
    }

    /// Returns the memory id if this subject is the source memory, else
    /// `None`.
    #[must_use]
    pub fn as_memory(&self) -> Option<MemoryId> {
        match self {
            Self::Memory(id) => Some(*id),
            Self::Entity(_) | Self::Pending(_) | Self::Literal(_) => None,
        }
    }

    /// True iff this subject is bound to an audit row pending review.
    #[must_use]
    pub fn is_pending(&self) -> bool {
        matches!(self, Self::Pending(_))
    }
}

// ---------------------------------------------------------------------------
// StatementValue (literal scalar).
// ---------------------------------------------------------------------------

/// Typed literal value used in [`StatementObject::Value`].
///
/// These match the value types the wire layer encodes in
/// `brain-protocol::ops::statement::StatementValueWire`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum StatementValue {
    Text(String),
    Integer(i64),
    Float(f64),
    Bool(bool),
    UnixNanos(u64),
    /// Opaque bytes (caps at 64 KiB at the wire layer).
    Blob(Vec<u8>),
    /// A time of day, date, date and time or period the claim states as its
    /// value ("the standup is at 9:30" → `T09:30`).
    Time(StatedTime),
}

impl Eq for StatementValue {}

impl StatementValue {
    /// True if `other` represents the same value. Useful for
    /// contradiction detection — different `object` variants always
    /// differ, same variant compares structurally.
    #[must_use]
    pub fn matches(&self, other: &StatementValue) -> bool {
        self == other
    }
}

// ---------------------------------------------------------------------------
// StatementObject (tagged union).
// ---------------------------------------------------------------------------

/// The object of a statement:
///
/// ```text
/// enum StatementObject {
///     Entity(EntityId),
///     Value(typed_literal),
///     Memory(MemoryId),
///     Statement(StatementId),   // meta-statement
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum StatementObject {
    Entity(EntityId),
    Value(StatementValue),
    Memory(MemoryId),
    /// Meta-statement — this object is itself a statement. Used for
    /// claims about claims (provenance, retraction reasons, etc.).
    Statement(StatementId),
}

impl Eq for StatementObject {}

impl StatementObject {
    /// Discriminant byte. Stable across versions; used in audit and
    /// for contradiction-comparison fast paths.
    #[must_use]
    pub const fn discriminant(&self) -> u8 {
        match self {
            Self::Entity(_) => 0,
            Self::Value(_) => 1,
            Self::Memory(_) => 2,
            Self::Statement(_) => 3,
        }
    }

    /// Resolved entity id if this object is an `Entity(_)`, else
    /// `None`. Convenience for graph queries.
    #[must_use]
    pub fn as_entity(&self) -> Option<EntityId> {
        match self {
            Self::Entity(id) => Some(*id),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// EvidenceEntry + EvidenceRef.
// ---------------------------------------------------------------------------

/// One piece of evidence backing a statement.
///
/// Evidence is keyed on `(source_group, memory_id)`: the credential that
/// contributed it and the memory cited. Independent credentials citing one
/// memory corroborate it; one credential citing it for multiple end users or
/// through multiple extractors contributes only once.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct EvidenceEntry {
    pub memory_id: MemoryId,
    /// The credential that cited `memory_id`, without its delegated subject.
    pub source_group: SourceGroup,
    /// Per-source confidence in `[0, 1]`. Aggregated into the
    /// statement's `confidence` via noisy-OR.
    pub confidence_milli: u16,
    /// When the evidence was first observed. Drives confidence decay.
    pub timestamp_unix_nanos: u64,
    /// Which extractor (`0` = user-authored). Descriptive, not part of the
    /// key: two extractors under one credential corroborate nothing.
    pub extractor_id: ExtractorId,
}

impl EvidenceEntry {
    /// Returns `confidence_milli` as a `f32` in `[0, 1]`. Stored as
    /// `u16 / 1000` so the value-type is `Copy` + `Hash` (which f32
    /// is not).
    #[must_use]
    pub fn confidence(&self) -> f32 {
        (self.confidence_milli as f32) / 1000.0
    }

    /// Build from a float `[0, 1]` confidence.
    ///
    /// `source_group` names the credential citing `memory_id` and has no default.
    ///
    /// # Panics
    /// Panics if `confidence` is not in `[0, 1]` or is NaN.
    #[must_use]
    pub fn from_parts(
        memory_id: MemoryId,
        source_group: SourceGroup,
        confidence: f32,
        timestamp_unix_nanos: u64,
        extractor_id: ExtractorId,
    ) -> Self {
        assert!(
            (0.0..=1.0).contains(&confidence) && !confidence.is_nan(),
            "invariant: confidence must be in [0, 1]"
        );
        let confidence_milli = (confidence * 1000.0).round() as u16;
        Self {
            memory_id,
            source_group,
            confidence_milli: confidence_milli.min(1000),
            timestamp_unix_nanos,
            extractor_id,
        }
    }

    /// The `(source_group, memory_id)` pair distinguishing corroboration from
    /// repetition. The group excludes the delegated subject, so one credential
    /// cannot corroborate itself by naming another end user. Extractor,
    /// confidence and timestamp do not distinguish independent evidence.
    #[must_use]
    pub const fn key(&self) -> (SourceGroup, MemoryId) {
        (self.source_group, self.memory_id)
    }
}

/// Evidence pointer — inline (up to `INLINE_EVIDENCE_CAP`) or
/// overflow row pointer.
///
/// The inline payload is boxed: the inline `SmallVec` carries an
/// 8-wide `EvidenceEntry` buffer (~272 bytes); without boxing every
/// enum value would pay that cost even for the `Overflow` discriminant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvidenceRef {
    Inline(Box<SmallVec<[EvidenceEntry; INLINE_EVIDENCE_CAP]>>),
    /// Pointer to a row in `EVIDENCE_OVERFLOW_TABLE`. Caller resolves
    /// against `brain-metadata::statement_ops::evidence_overflow_load`.
    Overflow(EvidenceOverflowId),
}

impl Default for EvidenceRef {
    fn default() -> Self {
        Self::Inline(Box::new(SmallVec::new()))
    }
}

impl EvidenceRef {
    /// Construct an inline `EvidenceRef` from a `SmallVec`, handling
    /// the boxing internally.
    #[must_use]
    pub fn inline(entries: SmallVec<[EvidenceEntry; INLINE_EVIDENCE_CAP]>) -> Self {
        Self::Inline(Box::new(entries))
    }

    /// Construct an inline `EvidenceRef` from any slice of entries.
    #[must_use]
    pub fn inline_from_slice(entries: &[EvidenceEntry]) -> Self {
        Self::Inline(Box::new(SmallVec::from_slice(entries)))
    }
}

impl EvidenceRef {
    /// `true` if no evidence backs this statement. Used by the
    /// FORGET cascade to decide auto-tombstone.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Inline(v) => v.is_empty(),
            // Overflow is non-empty by construction (we don't allocate
            // an overflow row for zero entries).
            Self::Overflow(_) => false,
        }
    }

    /// `Some(n)` if inline; `None` if overflow (caller must load the
    /// row).
    #[must_use]
    pub fn inline_len(&self) -> Option<usize> {
        match self {
            Self::Inline(v) => Some(v.len()),
            Self::Overflow(_) => None,
        }
    }
}

// ---------------------------------------------------------------------------
// TombstoneReason.
// ---------------------------------------------------------------------------

/// Why a statement was tombstoned. Mirrors the byte discriminants in
/// `brain-metadata::tables::nodes::statement::tombstone_reason`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TombstoneReason {
    SourceMemoryForgotten = 1,
    UserRequest = 2,
    SchemaInvalidation = 3,
    ExtractorRetraction = 4,
    /// Hard-delete intent from `STATEMENT_RETRACT` / `FORGET_STATEMENT`.
    /// Distinct from the other reasons so the physical-reclamation GC
    /// worker can select only rows the caller asked to remove (vs.
    /// soft tombstones and superseded rows, which are kept for audit).
    /// The retract handler stamps this regardless of the caller's
    /// audit reason byte.
    Retract = 5,
    /// Soft-tombstoned by the reclaim worker because the statement outlived
    /// its predicate's declared `retention` TTL. Like `Retract`, it is
    /// physically reclaimed after the tombstone grace (an explicit retention
    /// policy means the data is meant to be removed, not kept for audit).
    RetentionExpired = 6,
}

impl TombstoneReason {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[must_use]
    pub const fn from_u8(b: u8) -> Option<Self> {
        Some(match b {
            1 => Self::SourceMemoryForgotten,
            2 => Self::UserRequest,
            3 => Self::SchemaInvalidation,
            4 => Self::ExtractorRetraction,
            5 => Self::Retract,
            6 => Self::RetentionExpired,
            _ => return None,
        })
    }

    /// True iff this reason marks a hard-delete (retract) — the signal
    /// the reclamation GC worker keys on.
    #[must_use]
    pub const fn is_retract(self) -> bool {
        matches!(self, Self::Retract)
    }

    /// True iff a caller may name this reason on a tombstone request.
    ///
    /// The four audit reasons describe WHY a row was retired and leave it
    /// readable. [`Retract`](Self::Retract) and
    /// [`RetentionExpired`](Self::RetentionExpired) mean something else
    /// entirely — they are the markers the reclamation pass selects on to
    /// physically remove a row once the grace period is up — and the server
    /// stamps them itself, on the retract path and the retention sweep.
    #[must_use]
    pub const fn is_caller_supplied(self) -> bool {
        matches!(
            self,
            Self::SourceMemoryForgotten
                | Self::UserRequest
                | Self::SchemaInvalidation
                | Self::ExtractorRetraction
        )
    }

    /// Decode a reason byte that arrived from a caller.
    ///
    /// Narrower than [`from_u8`](Self::from_u8) on purpose: that one decodes
    /// any stored byte, including the two the server stamps, which is what a
    /// read of an existing row needs. A request is not a read. Accepting a
    /// server-stamped byte here would let a caller ask for a soft,
    /// audit-preserving tombstone and have the row classified as a hard
    /// delete, which the reclamation pass then removes for good.
    #[must_use]
    pub const fn from_caller_byte(b: u8) -> Option<Self> {
        match Self::from_u8(b) {
            Some(r) if r.is_caller_supplied() => Some(r),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Slot.
// ---------------------------------------------------------------------------

/// Which slot of a reified fact a bridge question leaves unbound (and thus
/// answers). `Object` = "what is S's P"; `Subject` = "who P'd O"; `Time` =
/// "when did S P" (needs the statement's `event_at`). The statement-embed
/// worker generates and indexes questions for all three.
///
/// A statement is a slotted record (subject / predicate / object / time / …).
/// A bridge question is generated by omitting exactly one slot, so the omitted
/// slot is known by construction — no interrogative-word heuristics. Tagging
/// each question point with its slot lets the read path project the matched
/// slot's value rather than always returning the object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Slot {
    Object = 0,
    Subject = 1,
    Time = 2,
}

impl Slot {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[must_use]
    pub const fn from_u8(b: u8) -> Option<Self> {
        Some(match b {
            0 => Self::Object,
            1 => Self::Subject,
            2 => Self::Time,
            _ => return None,
        })
    }
}

// ---------------------------------------------------------------------------
// Statement (the value type).
// ---------------------------------------------------------------------------

/// A typed claim about an entity.
///
/// Pure value type. The brain-metadata storage layer holds the rkyv-
/// archived form (`brain_metadata::tables::statement::StatementMetadata`);
/// the wire layer holds the rkyv-archived view
/// (`brain_protocol::ops::statement::StatementView`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Statement {
    pub id: StatementId,
    pub kind: StatementKind,
    pub subject: SubjectRef,
    pub predicate: PredicateId,
    pub object: StatementObject,

    /// Whether this claim affirms its object or denies it. Stored, never
    /// inferred from the text.
    pub polarity: Polarity,
    /// Whether this claim states what holds or a commitment (an intent, an
    /// arrangement, a duty or a permission). Stored, never inferred from the
    /// text.
    pub modality: ClaimModality,
    /// Provenance. A higher tier wins outright in a single-valued cell and
    /// between two claims naming one object; claims naming different objects
    /// of a multi-valued cell coexist whatever their tiers. A writer may lower
    /// its own tier, never raise it.
    pub tier: TrustTier,
    /// The channel that wrote this claim. A claim from a subject's own
    /// delegated channel is never defeated silently by a tier comparison.
    pub writer: WriterChannel,
    /// The end user whose memory asserted this claim — not the claim's own
    /// `subject`, which is the S of its triple. `None` is a permitted state: a
    /// claim with no contributing end user is still a claim.
    pub asserted_by: Option<SubjectId>,
    /// The entity that stated this claim in its memory: the attribution's
    /// named agent, the teller of content a subject reports of itself, else
    /// the speaker of the stating words when the memory declares that speaker
    /// as an entity. `None` when the memory names no stating entity.
    ///
    /// - Chat by Ana "you should try the clinic on 5th" → `Some(Ana)`.
    /// - Incident note "Per Ravi, the failover is planned" → `Some(Ravi)`.
    pub stated_by: Option<EntityId>,

    pub confidence: f32,
    pub evidence: EvidenceRef,
    pub extractor_id: ExtractorId,
    pub extracted_at_unix_nanos: u64,
    pub schema_version: u32,

    /// Open-ended if `None`.
    pub valid_from_unix_nanos: Option<u64>,
    /// Open-ended if `None`. Set on supersession.
    pub valid_to_unix_nanos: Option<u64>,
    /// Required for `Event` kind; `None` for `Fact` / `Preference`.
    pub event_at_unix_nanos: Option<u64>,
    /// When an event happened as its source states it — a date, a date and
    /// time, a time of day or a period — whether or not that places it on
    /// the timeline: the "10:05 deploy" → `T10:05`, errors "for 14 minutes
    /// after the 10:05 deploy" → `T10:05/T10:19`, a signing "on March 3" →
    /// `XXXX-03-03`. `event_at` is its start when it names an instant.
    /// `None` for a claim that is no event and for an event whose source
    /// states no time.
    pub event_time: Option<StatedTime>,
    /// When what the claim states happened or began, as the time its own
    /// words cite resolves; `None` when it cites no time that resolves. A
    /// claim citing no time is not dated by its memory's said-at here.
    pub occurred: Option<OccurredTime>,
    /// The words of a [`SubjectRef::Literal`] subject; `None` for every other
    /// subject.
    pub literal_subject: Option<LiteralSubject>,

    pub version: u32,
    pub superseded_by: Option<StatementId>,
    pub supersedes: Option<StatementId>,
    /// Id of the first statement in this chain.
    /// Self-referential for un-superseded statements.
    pub chain_root: StatementId,

    pub tombstoned: bool,
    pub tombstoned_at_unix_nanos: Option<u64>,
    pub tombstone_reason: Option<TombstoneReason>,

    /// Record-time invalidation timestamp. `Some(t)` means the substrate
    /// stopped believing this statement at unix-nanos `t` — superseded,
    /// tombstoned, or invalidated by FORGET cascade. `None` means the
    /// substrate still believes it (canonical "current" version of its
    /// chain).
    ///
    /// Distinct from `valid_to_unix_nanos`: `valid_to` answers "when did
    /// the fact stop being true in reality", `record_invalidated_at`
    /// answers "when did Brain stop recording it as truth". The two
    /// diverge under late-arriving corrections — e.g., if we learn in
    /// May that Alice changed jobs in February, `valid_to` is set to
    /// February but `record_invalidated_at` is May. This enables
    /// time-travel queries of the form "what did the space believe on
    /// date X" without resurrecting tombstones.
    pub record_invalidated_at_unix_nanos: Option<u64>,

    /// The one stored state this claim is in. Time eligibility is not a state
    /// and is not stored here: a lapsed lease and a future plan are both
    /// `Current` rows that a read declines to report, which
    /// [`Statement::in_force`] computes from the validity window.
    pub currency: Currency,
    /// The record-time instant this claim entered `currency`. Without it a
    /// present-tense state flag would rewrite the record axis, and a read at an
    /// earlier record time would report a state the claim was not yet in.
    pub state_since_unix_nanos: u64,

    /// Per-statement statefulness flag. Copied from
    /// `PredicateDefinition.is_stateful` at write time for schema-
    /// declared predicates.
    pub is_stateful: bool,
}

impl Statement {
    /// Build a fresh, never-superseded statement. Sets:
    /// - `chain_root = id`
    /// - `version = 1`
    /// - `superseded_by = None`, `supersedes = None`
    /// - `tombstoned = false`
    /// - `modality = Actual`
    /// - `valid_from / valid_to / event_at / event_time = None` (caller may
    ///   override)
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new_root(
        id: StatementId,
        kind: StatementKind,
        subject: SubjectRef,
        predicate: PredicateId,
        object: StatementObject,
        polarity: Polarity,
        tier: TrustTier,
        writer: WriterChannel,
        confidence: f32,
        evidence: EvidenceRef,
        extractor_id: ExtractorId,
        extracted_at_unix_nanos: u64,
        schema_version: u32,
    ) -> Self {
        Self {
            id,
            kind,
            subject,
            predicate,
            object,
            polarity,
            modality: ClaimModality::Actual,
            tier,
            writer,
            asserted_by: None,
            stated_by: None,
            confidence,
            evidence,
            extractor_id,
            extracted_at_unix_nanos,
            schema_version,
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            event_at_unix_nanos: None,
            event_time: None,
            occurred: None,
            literal_subject: None,
            version: 1,
            superseded_by: None,
            supersedes: None,
            chain_root: id,
            tombstoned: false,
            tombstoned_at_unix_nanos: None,
            tombstone_reason: None,
            record_invalidated_at_unix_nanos: None,
            currency: Currency::Current,
            state_since_unix_nanos: extracted_at_unix_nanos,
            is_stateful: false,
        }
    }

    /// `true` iff `now` falls inside `[valid_from, valid_to)`.
    ///
    /// Time eligibility only, and it says nothing about what the substrate
    /// believes. A lapsed lease and a future plan are both stored as `Current`
    /// and are excluded here, which is why the expiry sweep only materialises
    /// what a read already decided.
    #[must_use]
    pub fn in_force(&self, now_unix_nanos: u64) -> bool {
        self.validity().holds_at(now_unix_nanos)
    }

    /// The statement's half-open validity window `[valid_from, valid_to)`.
    #[must_use]
    pub fn validity(&self) -> crate::nodes::relation::ValidityInterval {
        crate::nodes::relation::ValidityInterval::stored(
            self.valid_from_unix_nanos,
            self.valid_to_unix_nanos,
        )
    }

    /// `true` iff a read may report a value from this statement: the stored
    /// state is `Current` and `now` falls inside the validity window.
    ///
    /// Every reason a claim might not be reportable is conjoined here, so no
    /// single source can make a displaced claim read as current.
    #[must_use]
    pub fn is_current(&self, now_unix_nanos: u64) -> bool {
        self.currency.reportable()
            && !self.tombstoned
            && self.superseded_by.is_none()
            && self.in_force(now_unix_nanos)
    }

    /// `true` iff this statement is the chain root (was never
    /// superseded).
    #[must_use]
    pub fn is_chain_root(&self) -> bool {
        self.supersedes.is_none() && self.chain_root == self.id
    }

    /// `true` iff `kind == Event`. Event-specific rules (no
    /// supersession, `event_at` required) gate on this.
    #[must_use]
    pub fn is_event(&self) -> bool {
        matches!(self.kind, StatementKind::Event)
    }
}

// ---------------------------------------------------------------------------
// Predicate (the registry value type).
// ---------------------------------------------------------------------------

/// A registered predicate.
///
/// The id is a u32 (`PredicateId`), interned at first use in the
/// `predicates` redb table. `kind_constraint` / `object_type_constraint`
/// gate the validator in `statement_ops::statement_create`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Predicate {
    pub id: PredicateId,
    pub namespace: String,
    pub name: String,
    /// `None` means any kind is allowed for this predicate.
    pub kind_constraint: Option<StatementKind>,
    /// Per-predicate object-type constraint: which `StatementObject`
    /// variant the object must be. `0` = any.
    pub object_type_constraint_byte: u8,
    /// Narrows [`Self::object_type_constraint_byte`] when it selects
    /// `Entity`: the `EntityTypeId` the object entity must have, from a
    /// declared `object: Entity<SomeType>` range. `0` = any entity type
    /// (a bare `Entity` declaration, or an object variant other than
    /// `Entity`).
    pub object_entity_type_id: u32,
    /// The `EntityTypeId` this predicate's SUBJECT must have, from a
    /// declared `subject: Entity<SomeType>`. `0` = any subject, which is
    /// what a schema that omits `subject` means: the predicate then lands
    /// on whatever entity the extractor resolved.
    pub subject_entity_type_id: u32,
    pub schema_version: u32,
    pub description: String,
    /// When true, a new statement with the same `(subject, predicate)`
    /// supersedes the prior active one. When false, observations
    /// accumulate. Resolved from the schema's `stateful` keyword or
    /// the kind-derived default at intern time.
    pub is_stateful: bool,
    /// The predicate's value legitimately changes over time, so §6c's world-time
    /// rung may supersede on a later `valid_from` instead of contesting.
    ///
    /// Declared, never derived. A `stateful` predicate is not volatile by
    /// implication: `stateful` says a later observation replaces the prior one,
    /// while `volatile` says the value itself moves in the world. Deriving one
    /// from the other would supersede facts that cannot change.
    pub volatile: bool,
}

impl Predicate {
    /// Canonical wire form: `"namespace:name"`.
    #[must_use]
    pub fn canonical(&self) -> String {
        format!("{}:{}", self.namespace, self.name)
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SessionId;

    fn sample_subject() -> SubjectRef {
        SubjectRef::Entity(EntityId::new())
    }

    fn sample_evidence() -> EvidenceRef {
        let entry = EvidenceEntry::from_parts(
            MemoryId::pack(1, SessionId::NONE.into(), 0),
            SourceGroup::from_group_id(1),
            0.9,
            1_700_000_000_000_000_000,
            ExtractorId::default(),
        );
        EvidenceRef::Inline(Box::new(SmallVec::from_buf_and_len(
            [entry; INLINE_EVIDENCE_CAP],
            1,
        )))
    }

    fn sample_statement(kind: StatementKind) -> Statement {
        let id = StatementId::new();
        Statement::new_root(
            id,
            kind,
            sample_subject(),
            PredicateId::default(),
            StatementObject::Value(StatementValue::Text("test".into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            sample_evidence(),
            ExtractorId::default(),
            1_700_000_000_000_000_000,
            1,
        )
    }

    // ---- stored state versus time eligibility (I7) ----

    /// A lapsed lease is stored `Current` and is simply not reported. The
    /// state is not rewritten by the passage of time.
    #[test]
    fn a_lapsed_lease_stays_current_and_stops_being_reported() {
        let mut st = sample_statement(StatementKind::Fact);
        st.valid_from_unix_nanos = Some(100);
        st.valid_to_unix_nanos = Some(200);
        assert!(st.is_current(150), "inside the window it is reportable");
        assert!(
            !st.is_current(250),
            "past valid_to a read must not report it"
        );
        assert!(!st.in_force(250));
        assert_eq!(
            st.currency,
            Currency::Current,
            "expiry is a property of the read, never a stored state"
        );
    }

    /// A plan is stored `Current` too, and is not reported until its time.
    #[test]
    fn a_future_plan_stays_current_and_is_not_yet_reported() {
        let mut st = sample_statement(StatementKind::Fact);
        st.valid_from_unix_nanos = Some(1_000);
        assert!(!st.is_current(500));
        assert!(!st.in_force(500));
        assert!(st.is_current(1_500));
        assert_eq!(st.currency, Currency::Current);
    }

    /// Every reason a claim is unreportable is conjoined, so no single source
    /// can make a displaced claim read as current.
    #[test]
    fn a_displaced_claim_is_never_reported_whichever_source_says_so() {
        let base = sample_statement(StatementKind::Fact);
        let now = base.extracted_at_unix_nanos;
        assert!(base.is_current(now));

        let mut by_state = base.clone();
        by_state.currency = Currency::Contested;
        assert!(!by_state.is_current(now));

        let mut by_tombstone = base.clone();
        by_tombstone.tombstoned = true;
        assert!(!by_tombstone.is_current(now));

        let mut by_pointer = base.clone();
        by_pointer.superseded_by = Some(StatementId::new());
        assert!(!by_pointer.is_current(now));
    }

    /// A new claim enters `Current` at the instant it was recorded, so the
    /// record axis can answer what state it was in at an earlier read.
    #[test]
    fn a_new_claim_is_stamped_when_it_enters_its_state() {
        let st = sample_statement(StatementKind::Fact);
        assert_eq!(st.currency, Currency::Current);
        assert_eq!(st.state_since_unix_nanos, st.extracted_at_unix_nanos);
    }

    /// Polarity is carried by the claim rather than inferred at read time.
    #[test]
    fn polarity_is_stored_on_the_claim() {
        let mut st = sample_statement(StatementKind::Fact);
        assert_eq!(st.polarity, Polarity::Affirmed);
        st.polarity = Polarity::Denied;
        assert!(st.polarity.is_denied());
    }

    // ---- EvidenceEntry / EvidenceRef ----

    #[test]
    fn evidence_entry_round_trips_confidence() {
        let entry = EvidenceEntry::from_parts(
            MemoryId::pack(1, 0, 0),
            SourceGroup::from_group_id(1),
            0.873,
            1_700_000_000_000_000_000,
            ExtractorId::default(),
        );
        // u16 milli-precision rounds to nearest; 0.873 → 873.
        assert_eq!(entry.confidence_milli, 873);
        assert!((entry.confidence() - 0.873).abs() < 1e-6);
    }

    #[test]
    fn evidence_entry_clamps_at_one() {
        let entry = EvidenceEntry::from_parts(
            MemoryId::pack(1, 0, 0),
            SourceGroup::from_group_id(1),
            1.0,
            0,
            ExtractorId::default(),
        );
        assert_eq!(entry.confidence_milli, 1000);
        assert!((entry.confidence() - 1.0).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "invariant: confidence must be in [0, 1]")]
    fn evidence_entry_rejects_out_of_range() {
        let _ = EvidenceEntry::from_parts(
            MemoryId::pack(1, 0, 0),
            SourceGroup::from_group_id(1),
            1.5,
            0,
            ExtractorId::default(),
        );
    }

    #[test]
    fn evidence_ref_inline_empty_reports_empty() {
        let r: EvidenceRef = EvidenceRef::default();
        assert!(r.is_empty());
        assert_eq!(r.inline_len(), Some(0));
    }

    #[test]
    fn evidence_ref_overflow_is_not_empty() {
        let r = EvidenceRef::Overflow(EvidenceOverflowId::new());
        assert!(!r.is_empty());
        assert_eq!(r.inline_len(), None);
    }

    // ---- the (source_group, memory_id) key ----

    fn entry_by(source_group_id: u64, memory: u64, extractor: u32) -> EvidenceEntry {
        EvidenceEntry::from_parts(
            MemoryId::pack(1, SessionId::NONE.into(), memory as u32),
            SourceGroup::from_group_id(source_group_id),
            0.9,
            1_700_000_000_000_000_000,
            ExtractorId::from(extractor),
        )
    }

    /// Independent source groups citing one memory are two keys.
    #[test]
    fn two_source_groups_citing_one_memory_are_two_keys() {
        assert_ne!(entry_by(1, 7, 0).key(), entry_by(2, 7, 0).key());
    }

    /// One credential reaching one memory through two extractors is one key.
    #[test]
    fn one_source_group_through_two_extractors_is_one_key() {
        assert_eq!(entry_by(1, 7, 0).key(), entry_by(1, 7, 9).key());
    }

    /// One source group citing two memories contributes evidence from two places.
    #[test]
    fn one_source_group_citing_two_memories_are_two_keys() {
        assert_ne!(entry_by(1, 7, 0).key(), entry_by(1, 8, 0).key());
    }

    /// Per-entry confidence and timestamp describe a citation; they do not
    /// identify one. Two entries differing only there are the same piece of
    /// evidence recorded twice, so re-submission cannot split one key in two
    /// by varying them.
    #[test]
    fn confidence_and_timestamp_are_not_part_of_the_key() {
        let a = EvidenceEntry::from_parts(
            MemoryId::pack(1, SessionId::NONE.into(), 7),
            SourceGroup::from_group_id(1),
            0.1,
            1,
            ExtractorId::from(0),
        );
        let b = EvidenceEntry::from_parts(
            MemoryId::pack(1, SessionId::NONE.into(), 7),
            SourceGroup::from_group_id(1),
            0.99,
            999_999,
            ExtractorId::from(0),
        );
        assert_eq!(a.key(), b.key());
    }

    // ---- Statement ----

    #[test]
    fn new_root_self_chains() {
        let s = sample_statement(StatementKind::Fact);
        assert_eq!(s.chain_root, s.id);
        assert_eq!(s.version, 1);
        assert!(s.is_chain_root());
        assert_eq!(s.superseded_by, None);
        assert_eq!(s.supersedes, None);
    }

    #[test]
    fn is_current_for_fresh_statement() {
        let s = sample_statement(StatementKind::Fact);
        assert!(s.is_current(s.extracted_at_unix_nanos));
        assert!(s.is_current(s.extracted_at_unix_nanos + 60_000_000_000));
    }

    #[test]
    fn is_current_false_when_superseded() {
        let mut s = sample_statement(StatementKind::Preference);
        s.superseded_by = Some(StatementId::new());
        assert!(!s.is_current(s.extracted_at_unix_nanos));
    }

    #[test]
    fn is_current_false_when_tombstoned() {
        let mut s = sample_statement(StatementKind::Fact);
        s.tombstoned = true;
        assert!(!s.is_current(s.extracted_at_unix_nanos));
    }

    #[test]
    fn is_current_respects_valid_from() {
        let mut s = sample_statement(StatementKind::Fact);
        s.valid_from_unix_nanos = Some(s.extracted_at_unix_nanos + 60_000_000_000);
        assert!(!s.is_current(s.extracted_at_unix_nanos));
        assert!(s.is_current(s.extracted_at_unix_nanos + 60_000_000_000));
    }

    #[test]
    fn is_current_respects_valid_to() {
        let mut s = sample_statement(StatementKind::Fact);
        s.valid_to_unix_nanos = Some(s.extracted_at_unix_nanos + 60_000_000_000);
        assert!(s.is_current(s.extracted_at_unix_nanos));
        // At valid_to exactly: half-open interval excludes.
        assert!(!s.is_current(s.extracted_at_unix_nanos + 60_000_000_000));
    }

    #[test]
    fn is_event_predicate() {
        let s = sample_statement(StatementKind::Event);
        assert!(s.is_event());
        let s = sample_statement(StatementKind::Fact);
        assert!(!s.is_event());
    }

    // ---- Slot ----

    #[test]
    fn slot_round_trips() {
        for s in [Slot::Object, Slot::Subject, Slot::Time] {
            assert_eq!(Slot::from_u8(s.as_u8()), Some(s));
        }
        assert_eq!(Slot::from_u8(0), Some(Slot::Object));
        assert_eq!(Slot::from_u8(2), Some(Slot::Time));
        assert_eq!(Slot::from_u8(3), None);
        assert_eq!(Slot::from_u8(255), None);
    }

    // ---- Predicate ----

    #[test]
    fn predicate_canonical_form() {
        let p = Predicate {
            subject_entity_type_id: 0,
            id: PredicateId::from(7),
            namespace: "brain".into(),
            name: "is_a".into(),
            kind_constraint: Some(StatementKind::Fact),
            object_type_constraint_byte: 0,
            object_entity_type_id: 0,
            schema_version: 1,
            description: "entity type assertion".into(),
            is_stateful: false,
            volatile: false,
        };
        assert_eq!(p.canonical(), "brain:is_a");
    }

    // -----------------------------------------------------------------------
    // TombstoneReason: which bytes a caller may name.
    // -----------------------------------------------------------------------

    #[test]
    fn the_four_audit_reasons_are_caller_supplied() {
        for b in 1..=4u8 {
            let r = TombstoneReason::from_caller_byte(b)
                .unwrap_or_else(|| panic!("byte {b} is an audit reason"));
            assert_eq!(r.as_u8(), b);
            assert!(r.is_caller_supplied());
        }
    }

    #[test]
    fn the_server_stamped_reasons_are_refused_from_a_caller() {
        // Retract and RetentionExpired are what the reclamation pass selects
        // on to physically remove a row. Decoding either from a request would
        // let a caller ask for a soft, audit-preserving tombstone and have the
        // row deleted for good once the grace period expired.
        for b in [
            TombstoneReason::Retract.as_u8(),
            TombstoneReason::RetentionExpired.as_u8(),
        ] {
            assert!(
                TombstoneReason::from_u8(b).is_some(),
                "byte {b} is still a valid STORED reason",
            );
            assert!(
                TombstoneReason::from_caller_byte(b).is_none(),
                "byte {b} must not be decodable from a request",
            );
            assert!(!TombstoneReason::from_u8(b).unwrap().is_caller_supplied());
        }
    }

    #[test]
    fn an_unknown_reason_byte_decodes_to_nothing() {
        for b in [0u8, 7, 255] {
            assert!(TombstoneReason::from_u8(b).is_none());
            assert!(TombstoneReason::from_caller_byte(b).is_none());
        }
    }
}
