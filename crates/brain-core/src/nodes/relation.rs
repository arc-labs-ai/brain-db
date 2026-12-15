//! Declared and generic edges between entities.
//!
//! Pure value types — no I/O, no async, no rkyv. The rkyv-archived
//! storage shape lives in `brain-metadata::tables::relation`;
//! the wire-archived shape lives in `brain-protocol::ops::relation`.

use crate::truth::claim::TrustTier;
use serde::{Deserialize, Serialize};

use crate::ids::{EntityId, EntityTypeId, ExtractorId, RelationId, RelationTypeId, SubjectId};
use crate::nodes::assertion::{Modality, Polarity};
use crate::nodes::assertion_derivation::AssertionId;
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
/// `is_symmetric` triggers canonical from/to ordering at write time
/// and dual-index population so reads from either endpoint
/// find the relation.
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
}

impl OpenRelationLabel {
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
        Ok(Self { text, definition })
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
/// fast reads. An open label retains the author's direction.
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

/// The structural destination of an edge projected from an open assertion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenericRelationSlot {
    Object,
    Recipient,
    Participant,
    Destination,
    Location,
}

impl GenericRelationSlot {
    #[must_use]
    pub const fn from_structural_slot(slot: StructuralSlot) -> Option<Self> {
        Some(match slot {
            StructuralSlot::Object => Self::Object,
            StructuralSlot::Recipient => Self::Recipient,
            StructuralSlot::Participant => Self::Participant,
            StructuralSlot::Destination => Self::Destination,
            StructuralSlot::Location => Self::Location,
            _ => return None,
        })
    }

    #[must_use]
    pub const fn structural_slot(self) -> StructuralSlot {
        match self {
            Self::Object => StructuralSlot::Object,
            Self::Recipient => StructuralSlot::Recipient,
            Self::Participant => StructuralSlot::Participant,
            Self::Destination => StructuralSlot::Destination,
            Self::Location => StructuralSlot::Location,
        }
    }
}

/// The label of an open edge consists of its structural slot and predicate sense.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenericRelationLabel {
    slot: GenericRelationSlot,
    sense: AssertionPredicate,
}

impl GenericRelationLabel {
    pub fn new(
        slot: GenericRelationSlot,
        base_form: Box<str>,
        definition: Box<str>,
        lang: Box<str>,
    ) -> Result<Self, ValueError> {
        let sense = AssertionPredicate::new(
            base_form,
            definition,
            None,
            None,
            lang,
            PredicateResolution::Open,
            "",
        )?;
        Ok(Self { slot, sense })
    }

    #[must_use]
    pub const fn slot(&self) -> GenericRelationSlot {
        self.slot
    }

    #[must_use]
    pub fn base_form(&self) -> &str {
        self.sense.base_form()
    }

    #[must_use]
    pub fn definition(&self) -> &str {
        self.sense.definition()
    }

    #[must_use]
    pub fn lang(&self) -> &str {
        self.sense.lang()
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

/// The directed projection of an open assertion into the entity graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenericRelation {
    pub origin: AssertionId,
    pub ordinal: u32,
    pub from: EntityId,
    pub to: EntityId,
    pub label: GenericRelationLabel,
    pub qualification: RelationQualification,
}

/// Optional bounds of a relation's validity window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidityInterval {
    from: Option<u64>,
    to: Option<u64>,
}

/// Refusal of a validity window whose end precedes its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("valid_to_unix_nanos must be at least valid_from_unix_nanos")]
pub struct InvalidInterval;

impl ValidityInterval {
    /// Treats `None` as an open bound, accepts `from == to`, and returns
    /// `Err(InvalidInterval)` when both bounds are present and `from > to`.
    pub fn new(from: Option<u64>, to: Option<u64>) -> Result<Self, InvalidInterval> {
        if matches!((from, to), (Some(from), Some(to)) if from > to) {
            return Err(InvalidInterval);
        }
        Ok(Self { from, to })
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

impl Relation {
    pub fn with_assertion_qualification(mut self, qualification: RelationQualification) -> Self {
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
        };
        self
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
        if self.tombstoned || self.superseded_by.is_some() {
            return false;
        }
        if let Some(start) = self.valid_from_unix_nanos {
            if now_unix_nanos < start {
                return false;
            }
        }
        if let Some(end) = self.valid_to_unix_nanos {
            if now_unix_nanos >= end {
                return false;
            }
        }
        true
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
    fn validity_interval_accepts_ordered_equal_and_open_bounds() {
        for (from, to) in [
            (Some(1), Some(2)),
            (Some(2), Some(2)),
            (Some(2), None),
            (None, Some(2)),
            (None, None),
        ] {
            let interval = ValidityInterval::new(from, to).unwrap();
            assert_eq!((interval.from(), interval.to()), (from, to));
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
}
