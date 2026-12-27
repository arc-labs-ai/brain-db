//! Declared and projected edges between entities.
//!
//! Pure value types — no I/O, no async, no rkyv. The rkyv-archived
//! storage shape lives in `brain-metadata::tables::relation`;
//! the wire-archived shape lives in `brain-protocol::ops::relation`.

use crate::truth::claim::TrustTier;
use serde::{Deserialize, Serialize};

use crate::ids::{
    EntityId, EntityTypeId, ExtractorId, PredicateId, RelationId, RelationTypeId, SubjectId,
};
use crate::nodes::assertion::{Modality, Polarity};
use crate::nodes::kinds::Cardinality;
use crate::nodes::{
    AssertionPredicate, Modality as AssertionModality, Polarity as AssertionPolarity,
    PredicateResolution, Recurrence, StructuralSlot, ValueError,
};
use crate::MemoryId;

// ---------------------------------------------------------------------------
// RelationType — registry value type.
// ---------------------------------------------------------------------------

/// A registered relation type.
///
/// `from_type` / `to_type` constrain the endpoints to specific
/// entity types. `None` accepts any entity type.
///
/// `is_symmetric` triggers dual-index population so reads from either
/// endpoint find the relation, and canonical from/to ordering at write
/// time for an edge without an open label.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationType {
    pub id: RelationTypeId,
    pub namespace: String,
    pub name: String,
    pub from_type: Option<EntityTypeId>,
    pub to_type: Option<EntityTypeId>,
    pub cardinality: Cardinality,
    pub is_symmetric: bool,
    pub schema_version: u32,
    pub description: String,
    /// The tier this relation type was declared a refinement hierarchy at, if
    /// it was. `Some` makes its edges readable by §6c's refinement rung.
    ///
    /// Only `Asserted` and `Curated` are admissible: a hierarchy edge changes
    /// how truth resolves, so a lower tier declaring one would let an extraction
    /// error decide which claims contradict. The tier lives in the declaration
    /// because no ambient tier exists to test against — `SCHEMA_UPLOAD` is gated
    /// by capability, not by tier.
    pub hierarchy_tier: Option<TrustTier>,
}

impl RelationType {
    /// Canonical wire form: `"namespace:name"`.
    #[must_use]
    pub fn canonical(&self) -> String {
        format!("{}:{}", self.namespace, self.name)
    }
}

// ---------------------------------------------------------------------------
// Relation — the value type.
// ---------------------------------------------------------------------------

/// The verbatim relation surface and sense supplied by the author of an open edge.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenRelationLabel {
    /// The wording the caller supplied.
    /// Chat “I made room for Imani” → `"made room for"`.
    /// Research note “S7 was subsampled from S5” → `"was subsampled from"`.
    pub text: String,
    /// The sense intended by the caller.
    /// Chat “I made room for Imani” → `"reserved space for another person"`.
    /// Research note “S7 was subsampled from S5” → `"is a portion sampled from a larger specimen"`.
    pub definition: String,
    /// The part the target entity plays in the assertion that projects the
    /// edge. An authored edge has none: its target is the surface's object.
    /// Chat “Mia moved from Lima to Quito” → `role={slot: destination}` on the edge to Quito.
    /// Email “Ana is the lead at Vega” → `role={slot: qualifier, name: organization}` on the edge to Vega.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<RelationRole>,
    /// The source endpoint’s role when the edge projects an assertion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_role: Option<RelationRole>,
    /// The stored predicate sense of the assertion that projected this edge.
    /// An authored edge has no projecting assertion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicate: Option<PredicateId>,
}

impl OpenRelationLabel {
    /// An authored open edge: the caller's surface and sense, no assertion role.
    pub fn new(text: String, definition: String) -> Result<Self, ValueError> {
        AssertionPredicate::new(
            text.as_str().into(),
            definition.as_str().into(),
            None,
            None,
            "und".into(),
            PredicateResolution::Open,
            "",
        )?;
        Ok(Self {
            text,
            definition,
            role: None,
            source_role: None,
            predicate: None,
        })
    }

    /// An edge projected from an assertion: its predicate surface and sense,
    /// the role its target entity fills and the canonical predicate it states.
    pub fn projected(
        text: String,
        definition: String,
        role: RelationRole,
        predicate: PredicateId,
    ) -> Result<Self, ValueError> {
        Ok(Self {
            role: Some(role),
            predicate: Some(predicate),
            ..Self::new(text, definition)?
        })
    }

    /// Preserve a sealed assertion's cited wording and ordered role bindings.
    #[must_use]
    pub fn from_assertion(
        sense: &AssertionPredicate,
        predicate: PredicateId,
        from_role: RelationRole,
        to_role: RelationRole,
    ) -> Self {
        Self {
            text: sense.text().unwrap_or(sense.base_form()).into(),
            definition: sense.definition().into(),
            role: Some(to_role),
            source_role: Some(from_role),
            predicate: Some(predicate),
        }
    }

    /// Whether the edge reads the same from either endpoint. Only a
    /// co-participant link has no direction: the subject and the participant
    /// take part in the fact alike. Every other role (object, recipient,
    /// origin, destination, location, a named qualifier) is directed from the
    /// fact's subject to the role's filler, and an authored label is directed
    /// from its source to its target.
    /// - Bakery note "Leah works there with Tom" → `participant`: symmetric.
    /// - Org chart "Neria reports to David" → `object`: directed Neria→David.
    #[must_use]
    pub fn is_symmetric(&self) -> bool {
        self.role
            .as_ref()
            .is_some_and(|role| role.slot() == GenericRelationSlot::Participant)
    }

    /// Whether two labels name the same relation: projected labels by their
    /// canonical predicate and role, whatever surface or sense words each
    /// assertion used; authored labels by every field.
    #[must_use]
    pub fn same_relation(&self, other: &Self) -> bool {
        match (self.predicate, other.predicate) {
            (Some(left), Some(right)) => {
                left == right && self.role == other.role && self.source_role == other.source_role
            }
            _ => self == other,
        }
    }
}

/// A typed edge between two entities.
///
/// Pure value type. The brain-metadata storage layer holds the rkyv-
/// archived form (`RelationMetadata`); the wire layer holds
/// `RelationView`. Conversion between this and those layers is the
/// respective layer's responsibility.
///
/// `is_symmetric` carries the type's traversal rule on the row for
/// fast reads. An open label retains the author's direction: a symmetric
/// open edge is traversable from either endpoint and keeps its stored
/// `from` and `to` in the order the label reads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Relation {
    pub id: RelationId,
    pub relation_type: RelationTypeId,
    pub open_label: Option<OpenRelationLabel>,
    pub from_entity: EntityId,
    pub to_entity: EntityId,
    pub polarity: Polarity,
    pub modality: Modality,

    /// Opaque properties blob, stored and replayed verbatim. The
    /// substrate interprets none of it; relation creates leave it empty.
    pub properties_blob: Vec<u8>,

    pub confidence: f32,
    pub evidence: Vec<MemoryId>,
    pub extractor_id: ExtractorId,
    pub extracted_at_unix_nanos: u64,

    /// The subject whose memory asserted this relation: a relation row
    /// belongs to its asserting subject, and an erasure of that subject
    /// reaches it. `None` is a permitted state, not a gap: a graph edge with
    /// no contributing subject is still an edge, and only its properties are
    /// refused.
    ///
    /// This is the read-back of what the row stores. On write the row's
    /// subject is decided by the `RelationAttribution` passed to
    /// `metadata_from_relation`, which also holds the key the properties seal
    /// under, so a caller that sets this field without that attribution
    /// stores nothing.
    pub asserted_by: Option<SubjectId>,

    /// Open-ended if `None`.
    pub valid_from_unix_nanos: Option<u64>,
    /// Open-ended if `None`. Set on supersession.
    pub valid_to_unix_nanos: Option<u64>,

    pub version: u32,
    pub superseded_by: Option<RelationId>,
    pub supersedes: Option<RelationId>,
    /// Chain root — id of the first relation in this
    /// chain. Self-referential for un-superseded relations.
    pub chain_root: RelationId,

    pub tombstoned: bool,
    pub tombstoned_at_unix_nanos: Option<u64>,

    /// Mirrored from `RelationType.is_symmetric` for fast read-path
    /// dispatch. Writers set this from the registry lookup.
    pub is_symmetric: bool,
}

/// The structural slot of an edge's target in the assertion that projects it.
///
/// These are the participant slots: every structural role except `subject`
/// (the edge's source), `content` (a proposition) and `about` (unstructured
/// topics), plus the `location` circumstance. An entity in any of them is
/// linked to the assertion's entity subject; time, reason, manner, condition
/// and quantity qualify the whole fact and link nothing.
///
/// - Chat "Mia moved from Lima to Quito" → `origin` (Lima), `destination` (Quito).
/// - Ticket "Ana assigned INC-7 to Kai in the payments service" → `object`, `recipient`, `location`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum GenericRelationSlot {
    Object = 0,
    Recipient = 1,
    Participant = 2,
    Destination = 3,
    Location = 4,
    Origin = 5,
    /// A labelled qualifier; its label names the role.
    Qualifier = 6,
    Subject = 7,
    Content = 8,
    About = 9,
    Time = 10,
    Reason = 11,
    Manner = 12,
    Condition = 13,
    Quantity = 14,
}

impl GenericRelationSlot {
    /// The participant slot a structural slot fills, if it links entities.
    #[must_use]
    pub const fn from_structural_slot(slot: StructuralSlot) -> Option<Self> {
        Some(match slot {
            StructuralSlot::Object => Self::Object,
            StructuralSlot::Recipient => Self::Recipient,
            StructuralSlot::Participant => Self::Participant,
            StructuralSlot::Destination => Self::Destination,
            StructuralSlot::Location => Self::Location,
            StructuralSlot::Origin => Self::Origin,
            StructuralSlot::Qualifiers => Self::Qualifier,
            StructuralSlot::Subject
            | StructuralSlot::Content
            | StructuralSlot::About
            | StructuralSlot::Time
            | StructuralSlot::Reason
            | StructuralSlot::Manner
            | StructuralSlot::Condition
            | StructuralSlot::Quantity => return None,
        })
    }

    /// The exact role or circumstance in a sealed assertion.
    #[must_use]
    pub const fn of_binding(slot: StructuralSlot) -> Self {
        match slot {
            StructuralSlot::Subject => Self::Subject,
            StructuralSlot::Content => Self::Content,
            StructuralSlot::About => Self::About,
            StructuralSlot::Time => Self::Time,
            StructuralSlot::Reason => Self::Reason,
            StructuralSlot::Manner => Self::Manner,
            StructuralSlot::Condition => Self::Condition,
            StructuralSlot::Quantity => Self::Quantity,
            slot => match Self::from_structural_slot(slot) {
                Some(role) => role,
                None => unreachable!(),
            },
        }
    }

    #[must_use]
    pub const fn structural_slot(self) -> StructuralSlot {
        match self {
            Self::Object => StructuralSlot::Object,
            Self::Recipient => StructuralSlot::Recipient,
            Self::Participant => StructuralSlot::Participant,
            Self::Destination => StructuralSlot::Destination,
            Self::Location => StructuralSlot::Location,
            Self::Origin => StructuralSlot::Origin,
            Self::Qualifier => StructuralSlot::Qualifiers,
            Self::Quantity => StructuralSlot::Quantity,
            Self::Condition => StructuralSlot::Condition,
            Self::Manner => StructuralSlot::Manner,
            Self::Reason => StructuralSlot::Reason,
            Self::Time => StructuralSlot::Time,
            Self::About => StructuralSlot::About,
            Self::Content => StructuralSlot::Content,
            Self::Subject => StructuralSlot::Subject,
        }
    }

    /// The stored tag of the slot.
    #[must_use]
    pub const fn tag(self) -> u8 {
        self as u8
    }

    /// The slot a stored tag names.
    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        Some(match tag {
            0 => Self::Object,
            1 => Self::Recipient,
            2 => Self::Participant,
            3 => Self::Destination,
            4 => Self::Location,
            5 => Self::Origin,
            6 => Self::Qualifier,
            7 => Self::Subject,
            8 => Self::Content,
            9 => Self::About,
            10 => Self::Time,
            11 => Self::Reason,
            12 => Self::Manner,
            13 => Self::Condition,
            14 => Self::Quantity,
            _ => return None,
        })
    }
}

/// Upper bound on a role name's UTF-8 bytes, the limit of a qualifier label.
pub const MAX_RELATION_ROLE_NAME_BYTES: usize = 256;

/// The part an edge's target entity plays in the assertion the edge projects:
/// its participant slot and, when one names it, the role's name — the
/// qualifier's label or the active schema role the filler is bound to.
///
/// - Chat "Mia moved from Lima to Quito" → `slot=destination` for Quito.
/// - Email "Ana is the lead at Vega" → `slot=qualifier, name=organization` for Vega.
/// - Clinical note "Dr. Ruiz prescribed insulin for Kai" under a declaration → `slot=recipient, name=patient` for Kai.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RelationRoleFields", into = "RelationRoleFields")]
pub struct RelationRole {
    slot: GenericRelationSlot,
    name: Option<Box<str>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RelationRoleFields {
    slot: GenericRelationSlot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<Box<str>>,
}

impl TryFrom<RelationRoleFields> for RelationRole {
    type Error = ValueError;

    fn try_from(fields: RelationRoleFields) -> Result<Self, ValueError> {
        Self::new(fields.slot, fields.name)
    }
}

impl From<RelationRole> for RelationRoleFields {
    fn from(role: RelationRole) -> Self {
        Self {
            slot: role.slot,
            name: role.name,
        }
    }
}

impl RelationRole {
    /// A qualifier role must be named; a name is nonblank text within
    /// [`MAX_RELATION_ROLE_NAME_BYTES`], the rule its assertion label met.
    pub fn new(slot: GenericRelationSlot, name: Option<Box<str>>) -> Result<Self, ValueError> {
        match name.as_deref() {
            None if slot == GenericRelationSlot::Qualifier => {
                return Err(ValueError::EmptyText("qualifier role name"));
            }
            None => {}
            Some(name) if name.trim().is_empty() => {
                return Err(ValueError::EmptyText("relation role name"));
            }
            Some(name) if name.len() > MAX_RELATION_ROLE_NAME_BYTES => {
                return Err(ValueError::Limit {
                    field: "relation role name",
                    limit: MAX_RELATION_ROLE_NAME_BYTES,
                });
            }
            Some(_) => {}
        }
        Ok(Self { slot, name })
    }

    #[must_use]
    pub const fn slot(&self) -> GenericRelationSlot {
        self.slot
    }

    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

/// Assertion qualifiers remain visible on graph reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelationQualification {
    pub polarity: AssertionPolarity,
    pub modality: AssertionModality,
    pub recurrence: Recurrence,
}

impl RelationQualification {
    /// Default traversal follows positive actual assertions, including recurring ones.
    #[must_use]
    pub const fn is_default_traversable(self) -> bool {
        matches!(self.polarity, AssertionPolarity::Positive)
            && matches!(self.modality, AssertionModality::Actual)
    }
}

/// Optional bounds of a fact's validity window, half-open `[from, to)`.
///
/// A fact is in force at `t` exactly when `from <= t < to`, an open bound
/// reaching without limit. A window whose end equals its start is in force at
/// no instant: it is how a claim displaced before it began is recorded. Every
/// as-of and time-range read decides through [`Self::holds_at`] and
/// [`Self::holds_during`], so two readers never disagree about which claim
/// holds a single-valued slot at an instant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidityInterval {
    from: Option<u64>,
    to: Option<u64>,
}

/// Refusal of a stated validity window that is in force at no instant: its
/// end does not pass its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("validity interval is empty: valid_to must be greater than valid_from")]
pub struct InvalidInterval;

impl ValidityInterval {
    /// The window a writer states. `None` is an open bound. Returns
    /// `Err(InvalidInterval)` when both bounds are present and `from >= to`:
    /// such a window is in force at no instant, so no write may state it.
    /// Only a displacement records an empty window ([`Self::closed_by`]).
    pub fn new(from: Option<u64>, to: Option<u64>) -> Result<Self, InvalidInterval> {
        if matches!((from, to), (Some(from), Some(to)) if from >= to) {
            return Err(InvalidInterval);
        }
        Ok(Self { from, to })
    }

    /// A window that starts at `from` (open when `None`) and has not ended.
    #[must_use]
    pub const fn open_from(from: Option<u64>) -> Self {
        Self { from, to: None }
    }

    /// The window a stored row records. An end before its start is in force
    /// at no instant, so it reads as the empty window at its start.
    #[must_use]
    pub fn stored(from: Option<u64>, to: Option<u64>) -> Self {
        let to = match (from, to) {
            (Some(from), Some(to)) => Some(to.max(from)),
            (_, to) => to,
        };
        Self { from, to }
    }

    /// Whether the window is in force at no instant: its end does not pass
    /// its start, an open start being the first representable instant.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.to.is_some_and(|to| to <= self.from.unwrap_or(0))
    }

    /// Whether the fact is in force at `at`: `from <= at < to`.
    #[must_use]
    pub fn holds_at(self, at: u64) -> bool {
        self.from.is_none_or(|from| from <= at) && self.to.is_none_or(|to| at < to)
    }

    /// Whether the fact is in force at some instant of the half-open query
    /// window `[from, to)`, each query bound open when `None`. An empty query
    /// window holds no instant, so no fact is in force during it.
    #[must_use]
    pub fn holds_during(self, from: Option<u64>, to: Option<u64>) -> bool {
        let start = self.from.unwrap_or(0);
        let query_start = from.unwrap_or(0);
        !self.is_empty()
            && to.is_none_or(|to| start < to && query_start < to)
            && self.to.is_none_or(|end| from.is_none_or(|from| from < end))
    }

    /// Whether the fact is in force at no instant from `at` on: its window
    /// is empty or ended at or before `at`.
    #[must_use]
    pub fn has_ended_by(self, at: u64) -> bool {
        self.is_empty() || self.to.is_some_and(|to| to <= at)
    }

    /// Whether the fact comes into force only after `at`: its window is not
    /// empty and starts later.
    #[must_use]
    pub fn starts_after(self, at: u64) -> bool {
        !self.is_empty() && self.from.is_some_and(|from| from > at)
    }

    /// This window as it stands once a successor whose window starts at
    /// `successor_start` displaces it.
    ///
    /// A window that already ends keeps its end. An open window ends at the
    /// later of `successor_start` and its own start, so a closed window never
    /// ends before it starts: a window displaced by a successor that began
    /// earlier ends at its own start and is in force at no instant. A
    /// successor with no stated start starts when it was recorded; callers
    /// pass `valid_from` or else `extracted_at`.
    #[must_use]
    pub fn closed_by(self, successor_start: u64) -> Self {
        let to = self.to.unwrap_or_else(|| {
            self.from
                .map_or(successor_start, |from| from.max(successor_start))
        });
        Self {
            from: self.from,
            to: Some(to),
        }
    }

    /// Returns the start in Unix nanoseconds, or `None` for an open start.
    #[must_use]
    pub fn from(&self) -> Option<u64> {
        self.from
    }

    /// Returns the end in Unix nanoseconds, or `None` for an open end.
    #[must_use]
    pub fn to(&self) -> Option<u64> {
        self.to
    }
}

/// Which validity windows a graph read admits.
///
/// A window is half-open `[from, to)` ([`ValidityInterval`]); a window whose
/// bounds are equal holds at no instant, so only `Any` admits it. An open
/// bound reaches without limit, so a fact with no recorded validity holds at
/// every time and every filter admits it.
///
/// - Chat "Mia lived in Lima until 2019" (`to=2019`) → `AsOf(2020)` refuses it,
///   `AsOf(2018)` admits it.
/// - Ticket "INC-7 was open 09:00–11:00" → `Window{from: 10:00, to: 12:00}`
///   admits it; `Window{from: 11:00, to: 12:00}` refuses it.
/// - Lab log "S7 was split from S5" (no time) → every filter admits it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ValidityFilter {
    /// Every window.
    #[default]
    Any,
    /// Windows that hold at this instant.
    AsOf(u64),
    /// Windows that overlap `[from, to)`; at least one bound is present.
    Window { from: Option<u64>, to: Option<u64> },
}

/// Refusal of a validity filter window that is empty or unbounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum InvalidValidityFilter {
    #[error("a validity window needs a from or a to bound")]
    Unbounded,
    #[error("a validity window's from must precede its to")]
    Empty,
}

impl ValidityFilter {
    /// A window filter over `[from, to)`.
    ///
    /// # Errors
    /// `Unbounded` when both bounds are absent, `Empty` when `from >= to`.
    pub fn window(from: Option<u64>, to: Option<u64>) -> Result<Self, InvalidValidityFilter> {
        match (from, to) {
            (None, None) => Err(InvalidValidityFilter::Unbounded),
            (Some(from), Some(to)) if from >= to => Err(InvalidValidityFilter::Empty),
            _ => Ok(Self::Window { from, to }),
        }
    }

    /// Whether a fact valid over `[valid_from, valid_to)` passes the filter.
    #[must_use]
    pub fn admits(self, valid_from: Option<u64>, valid_to: Option<u64>) -> bool {
        let window = ValidityInterval::stored(valid_from, valid_to);
        match self {
            Self::Any => true,
            Self::AsOf(at) => window.holds_at(at),
            Self::Window { from, to } => window.holds_during(from, to),
        }
    }
}

impl Relation {
    /// The relation's validity bounds `(valid_from, valid_to)`, each `None`
    /// when open.
    #[must_use]
    pub const fn validity_bounds(&self) -> (Option<u64>, Option<u64>) {
        (self.valid_from_unix_nanos, self.valid_to_unix_nanos)
    }

    /// The canonical open label text, when the relation carries one.
    #[must_use]
    pub fn open_label_text(&self) -> Option<&str> {
        self.open_label.as_ref().map(|label| label.text.as_str())
    }

    /// The polarity and modality of the projecting assertion.
    #[must_use]
    pub fn with_assertion_qualification(
        mut self,
        qualification: RelationQualification,
    ) -> Option<Self> {
        use super::{Modality as AssertionModality, Polarity as AssertionPolarity, Recurrence};

        self.polarity = match qualification.polarity {
            AssertionPolarity::Positive => Polarity::Affirmed,
            AssertionPolarity::Negative => Polarity::Denied,
        };
        self.modality = match qualification.modality {
            AssertionModality::Actual if qualification.recurrence == Recurrence::Recurring => {
                Modality::Habitual
            }
            AssertionModality::Actual => Modality::Actual,
            AssertionModality::Possible => Modality::Possible,
            AssertionModality::Expected => Modality::Expected,
            AssertionModality::Intended => Modality::Planned,
            AssertionModality::Scheduled => Modality::Scheduled,
            AssertionModality::Desired => Modality::Desired,
            AssertionModality::Required => Modality::Required,
            AssertionModality::Permitted => Modality::Permitted,
            AssertionModality::Counterfactual => Modality::Counterfactual,
            AssertionModality::Recommended => Modality::Recommended,
            AssertionModality::Asked => Modality::Asked,
        };
        Some(self)
    }

    /// Build an affirmed actual relation at the root of its chain. Sets:
    /// - `chain_root = id`
    /// - `version = 1`
    /// - `superseded_by / supersedes / tombstone fields = None / false`
    /// - `valid_from / valid_to = None`
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new_root(
        id: RelationId,
        relation_type: RelationTypeId,
        from_entity: EntityId,
        to_entity: EntityId,
        confidence: f32,
        evidence: Vec<MemoryId>,
        extractor_id: ExtractorId,
        extracted_at_unix_nanos: u64,
        is_symmetric: bool,
    ) -> Self {
        Self {
            id,
            relation_type,
            open_label: None,
            from_entity,
            to_entity,
            polarity: Polarity::Affirmed,
            modality: Modality::Actual,
            properties_blob: Vec::new(),
            confidence,
            evidence,
            extractor_id,
            extracted_at_unix_nanos,
            // A new root names no subject; the write path that knows one
            // sets it (see `apply_upsert_relation`).
            asserted_by: None,
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            version: 1,
            superseded_by: None,
            supersedes: None,
            chain_root: id,
            tombstoned: false,
            tombstoned_at_unix_nanos: None,
            is_symmetric,
        }
    }

    /// Default traversal and recall graph votes follow affirmed actual or habitual relations.
    #[must_use]
    pub const fn is_default_traversable(polarity: Polarity, modality: Modality) -> bool {
        matches!(
            (polarity, modality),
            (Polarity::Affirmed, Modality::Actual | Modality::Habitual)
        )
    }

    /// Whether a walk judged at `at` follows a relation by default: an
    /// affirmed actual or habitual relation always, and an affirmed planned or
    /// scheduled one once its stated start (`valid_from`) has come by `at`.
    /// A plan with no stated start (`None`) never comes to pass on its own;
    /// it is walked only when the caller asks for qualified relations. Every
    /// stated start is an instant, the first representable one included.
    #[must_use]
    pub fn is_walkable_at(
        polarity: Polarity,
        modality: Modality,
        valid_from: Option<u64>,
        at: u64,
    ) -> bool {
        Self::is_default_traversable(polarity, modality)
            || (polarity == Polarity::Affirmed
                && matches!(modality, Modality::Planned | Modality::Scheduled)
                && valid_from.is_some_and(|start| start <= at))
    }

    /// Set the validated interval and properties on a relation.
    #[must_use]
    pub fn with_validity_and_properties(
        mut self,
        interval: ValidityInterval,
        properties_blob: Vec<u8>,
    ) -> Self {
        self.valid_from_unix_nanos = interval.from;
        self.valid_to_unix_nanos = interval.to;
        self.properties_blob = properties_blob;
        self
    }

    /// `true` iff the relation is current at `now`: not superseded,
    /// not tombstoned, and (if validity-bounded) `now` falls within
    /// `[valid_from, valid_to)`. Mirrors `Statement::is_current`.
    #[must_use]
    pub fn is_current(&self, now_unix_nanos: u64) -> bool {
        !self.tombstoned
            && self.superseded_by.is_none()
            && ValidityInterval::stored(self.valid_from_unix_nanos, self.valid_to_unix_nanos)
                .holds_at(now_unix_nanos)
    }

    /// `true` iff this relation is the chain root (never superseded).
    #[must_use]
    pub fn is_chain_root(&self) -> bool {
        self.supersedes.is_none() && self.chain_root == self.id
    }
}

// ---------------------------------------------------------------------------
// canonical_pair — symmetric canonicalisation.
// ---------------------------------------------------------------------------

/// Order a pair of EntityIds for symmetric-relation storage.
/// Returns `(min, max)` byte-wise.
///
/// Asymmetric relations pass `from, to` verbatim through this
/// function (or don't call it at all); only symmetric relations
/// require canonical ordering.
#[must_use]
pub fn canonical_pair(a: EntityId, b: EntityId) -> (EntityId, EntityId) {
    if a.to_bytes() <= b.to_bytes() {
        (a, b)
    } else {
        (b, a)
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::{EntityId, ExtractorId, RelationId, RelationTypeId};

    #[test]
    fn assertion_labels_preserve_valid_cited_surface_bytes() {
        for surface in [
            " relayed",
            "relayed ",
            "re\nlayed",
            "re\tlayed",
            "re\r\nlayed",
        ] {
            let span = crate::time::Span::new(0, surface.len().try_into().unwrap()).unwrap();
            let sense = AssertionPredicate::new(
                "relay".into(),
                "send a signal onward".into(),
                Some(surface.into()),
                Some(span),
                "und".into(),
                PredicateResolution::Open,
                surface,
            )
            .unwrap();
            let label = OpenRelationLabel::from_assertion(
                &sense,
                PredicateId::from(1),
                RelationRole::new(GenericRelationSlot::Subject, None).unwrap(),
                RelationRole::new(GenericRelationSlot::Object, None).unwrap(),
            );
            assert_eq!(label.text, surface);
        }
    }

    fn rid(byte: u8) -> RelationId {
        let mut b = [0u8; 16];
        b[15] = byte;
        RelationId::from_bytes(b)
    }

    fn eid(byte: u8) -> EntityId {
        let mut b = [0u8; 16];
        b[15] = byte;
        EntityId::from_bytes(b)
    }

    fn sample(symmetric: bool) -> Relation {
        Relation::new_root(
            rid(1),
            RelationTypeId::from(7),
            eid(2),
            eid(3),
            0.9,
            vec![],
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            symmetric,
        )
    }

    // ----- is_current -----

    #[test]
    fn is_current_true_when_active() {
        let r = sample(false);
        assert!(r.is_current(1_700_000_000_000_000_001));
    }

    #[test]
    fn is_current_false_after_tombstone() {
        let mut r = sample(false);
        r.tombstoned = true;
        r.tombstoned_at_unix_nanos = Some(1_700_000_000_000_000_001);
        assert!(!r.is_current(1_700_000_000_000_000_002));
    }

    #[test]
    fn is_current_false_after_supersede() {
        let mut r = sample(false);
        r.superseded_by = Some(rid(99));
        assert!(!r.is_current(1_700_000_000_000_000_002));
    }

    #[test]
    fn is_current_respects_valid_window() {
        let interval = ValidityInterval::new(Some(100), Some(200)).unwrap();
        let r = sample(false).with_validity_and_properties(interval, Vec::new());
        assert!(!r.is_current(50)); // before window
        assert!(r.is_current(150)); // inside
        assert!(!r.is_current(200)); // at end (exclusive)
        assert!(!r.is_current(250)); // after
    }

    #[test]
    fn validity_interval_refuses_inverted_bounds() {
        assert_eq!(
            ValidityInterval::new(Some(2), Some(1)),
            Err(InvalidInterval)
        );
    }

    #[test]
    fn validity_interval_refuses_a_window_in_force_at_no_instant() {
        for at in [0, 2, u64::MAX] {
            assert_eq!(
                ValidityInterval::new(Some(at), Some(at)),
                Err(InvalidInterval)
            );
        }
    }

    #[test]
    fn validity_interval_accepts_ordered_and_open_bounds() {
        for (from, to) in [
            (Some(1), Some(2)),
            (Some(2), None),
            (None, Some(2)),
            (None, None),
        ] {
            let interval = ValidityInterval::new(from, to).unwrap();
            assert_eq!((interval.from(), interval.to()), (from, to));
        }
    }

    #[test]
    fn closing_a_window_keeps_a_recorded_end() {
        let interval = ValidityInterval::new(Some(10), Some(20)).unwrap();
        assert_eq!(interval.closed_by(5), interval);
        assert_eq!(interval.closed_by(30), interval);
    }

    #[test]
    fn closing_a_later_starting_window_ends_it_at_its_own_start() {
        let closed = ValidityInterval::open_from(Some(110)).closed_by(90);
        assert_eq!((closed.from(), closed.to()), (Some(110), Some(110)));
        assert!(closed.is_empty());
        for at in [109, 110, 111] {
            assert!(!ValidityFilter::AsOf(at).admits(closed.from(), closed.to()));
        }
        assert!(ValidityFilter::Any.admits(closed.from(), closed.to()));
    }

    #[test]
    fn closing_an_earlier_starting_window_ends_it_at_the_successor_start() {
        let closed = ValidityInterval::open_from(Some(80)).closed_by(90);
        assert_eq!((closed.from(), closed.to()), (Some(80), Some(90)));
        let open_start = ValidityInterval::open_from(None).closed_by(90);
        assert_eq!((open_start.from(), open_start.to()), (None, Some(90)));
    }

    proptest::proptest! {
        #[test]
        fn a_closed_window_never_ends_before_it_starts(
            from in proptest::option::of(proptest::num::u64::ANY),
            to in proptest::option::of(proptest::num::u64::ANY),
            successor_start in proptest::num::u64::ANY,
        ) {
            let Ok(interval) = ValidityInterval::new(from, to) else {
                return Ok(());
            };
            let closed = interval.closed_by(successor_start);
            let end = closed.to().expect("a closed window has an end");
            proptest::prop_assert_eq!(closed.from(), from);
            proptest::prop_assert!(from.is_none_or(|from| from <= end));
            proptest::prop_assert_eq!(ValidityInterval::stored(closed.from(), closed.to()), closed);
            match to {
                Some(to) => proptest::prop_assert_eq!(end, to),
                None => proptest::prop_assert_eq!(
                    end,
                    from.map_or(successor_start, |from| from.max(successor_start))
                ),
            }
        }
    }

    #[test]
    fn is_chain_root_after_supersede_returns_false() {
        let mut r = sample(false);
        r.supersedes = Some(rid(50));
        r.chain_root = rid(50);
        r.version = 2;
        assert!(!r.is_chain_root());
    }

    // ----- canonical_pair -----

    #[test]
    fn canonical_pair_sorts_ascending() {
        let a = eid(1);
        let b = eid(2);
        assert_eq!(canonical_pair(a, b), (a, b));
        assert_eq!(canonical_pair(b, a), (a, b));
    }

    #[test]
    fn canonical_pair_handles_equal() {
        let a = eid(7);
        assert_eq!(canonical_pair(a, a), (a, a));
    }
}

#[cfg(test)]
mod hierarchy_tier_tests {
    use super::*;
    use crate::truth::claim::TrustTier;

    /// A relation type is not a hierarchy unless it was declared one. Absence
    /// of a hierarchy degrades precision, never correctness (§6a).
    #[test]
    fn a_relation_type_is_not_a_hierarchy_by_default() {
        let rt = RelationType {
            id: crate::ids::RelationTypeId::from(1),
            namespace: "brain".into(),
            name: "within".into(),
            from_type: None,
            to_type: None,
            cardinality: crate::nodes::kinds::Cardinality::ManyToOne,
            is_symmetric: false,
            schema_version: 1,
            description: String::new(),
            hierarchy_tier: None,
        };
        assert!(rt.hierarchy_tier.is_none());
    }

    /// Only a high-provenance declaration may change how truth resolves, so the
    /// two admissible tiers are the two the declaration accepts.
    #[test]
    fn only_asserted_and_curated_are_admissible_hierarchy_tiers() {
        for t in [TrustTier::Asserted, TrustTier::Curated] {
            assert!(t >= TrustTier::Asserted);
        }
        for t in [TrustTier::Observed, TrustTier::Reported] {
            assert!(t < TrustTier::Asserted);
        }
    }

    #[test]
    fn a_plan_is_walked_once_its_stated_start_has_come_and_reported_as_planned() {
        // Meeting room move, clinic appointment, shipment departure: a
        // scheduled or intended relation with a stated start.
        let start = 1_000;
        for modality in [Modality::Scheduled, Modality::Planned] {
            assert!(!Relation::is_walkable_at(
                Polarity::Affirmed,
                modality,
                Some(start),
                start - 1
            ));
            assert!(Relation::is_walkable_at(
                Polarity::Affirmed,
                modality,
                Some(start),
                start
            ));
            assert!(Relation::is_walkable_at(
                Polarity::Affirmed,
                modality,
                Some(start),
                start + 1
            ));
            // An undated plan, and a denied one, never come to pass on their own.
            assert!(!Relation::is_walkable_at(
                Polarity::Affirmed,
                modality,
                None,
                u64::MAX
            ));
            // A plan stated to start at the first representable instant is
            // dated: it has come to pass at that instant and every later one.
            for at in [0, 1, u64::MAX] {
                assert!(Relation::is_walkable_at(
                    Polarity::Affirmed,
                    modality,
                    Some(0),
                    at
                ));
            }
            assert!(!Relation::is_walkable_at(
                Polarity::Denied,
                modality,
                Some(start),
                u64::MAX
            ));
        }
        // Permission, possibility and wishes describe no happening: never walked by default.
        for modality in [Modality::Permitted, Modality::Possible, Modality::Desired] {
            assert!(!Relation::is_walkable_at(
                Polarity::Affirmed,
                modality,
                Some(start),
                u64::MAX
            ));
        }
        assert!(Relation::is_walkable_at(
            Polarity::Affirmed,
            Modality::Actual,
            None,
            0
        ));
    }
}
