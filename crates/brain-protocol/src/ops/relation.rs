//! Relation-op request payloads.
//!
//! Mirrors the value-side `brain_core::Relation` /
//! `RelationType` but uses wire-domain primitives so the wire types
//! stay decoupled from brain-core. Conversion lives alongside
//! [`RelationView`] in this module.

use crate::envelope::request::WireUuid;
use crate::ops::memory::ActAs;
use crate::ops::statement::EvidenceRefWire;

// ---------------------------------------------------------------------------
// Request structs.
// ---------------------------------------------------------------------------

/// `RELATION_CREATE` (`0x0150`).
///
/// Server allocates `relation_id`. An active user relation type uses its canonical
/// `"namespace:name"` form. With a definition, an unmatched surface is retained
/// as a directed open label on a `brain:related_to` edge.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationCreateRequest {
    pub relation_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition: Option<String>,
    #[serde(with = "serde_bytes")]
    pub from_entity: WireUuid,
    #[serde(with = "serde_bytes")]
    pub to_entity: WireUuid,
    pub properties_blob: Vec<u8>,
    pub evidence: EvidenceRefWire,
    pub extractor_id: u32,
    pub confidence: f32,
    pub valid_from_unix_nanos: u64,
    pub valid_to_unix_nanos: u64,
    /// Optional conversation/run this relation belongs to. `0`
    /// (`SessionId::DEFAULT`, the default when omitted) is the default
    /// session. A grouping key, not an isolation boundary — the server
    /// stamps it onto the relation row for session-scoped read coherence.
    #[serde(default)]
    pub session_id: u64,
    /// Effective identity this relation-create runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `RELATION_GET` (`0x0151`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RelationGetRequest {
    #[serde(with = "serde_bytes")]
    pub relation_id: WireUuid,
    pub follow_supersession: bool,
    /// Effective identity this get runs as, on behalf of the authenticated
    /// connection principal. `None` (the common case, and omitted on the wire)
    /// means the op runs as the connection's own key-bound identity. Scoped to
    /// the effective `(namespace, space)` — a foreign tenant's relation id reads
    /// as `NotFound`, never across the boundary.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `RELATION_SUPERSEDE` (`0x0152`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationSupersedeRequest {
    #[serde(with = "serde_bytes")]
    pub old_relation_id: WireUuid,
    pub new_relation: RelationCreateRequest,
    /// Effective identity this supersede runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    ///
    /// This is the one that counts: `new_relation` carries its own `act_as`
    /// field because it is a standalone request type, but the server reads
    /// the selector off the outer request, so setting it on the inner one
    /// has no effect.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `RELATION_TOMBSTONE` (`0x0153`).
///
/// `reason` byte values: `1=SourceMemoryForgotten / 2=UserRequest /
/// 3=SchemaInvalidation / 4=ExtractorRetraction`, the same closed set
/// `STATEMENT_TOMBSTONE` takes, so one audit trail classifies a retired
/// relation and a retired statement the same way. `reason_message` is the
/// free-text note and is capped at 4 KiB by the validator.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationTombstoneRequest {
    #[serde(with = "serde_bytes")]
    pub relation_id: WireUuid,
    pub reason: u8,
    pub reason_message: String,
    /// Effective identity this tombstone runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `RELATION_LIST_FROM` (`0x0154`).
///
/// `relation_type_filter == ""` → any type. `label_filter == ""` → any open
/// label; otherwise only edges whose open label has the same canonical form
/// (see [`ValidityFilterWire`] for `validity`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationListFromRequest {
    #[serde(with = "serde_bytes")]
    pub from_entity: WireUuid,
    pub relation_type_filter: String,
    pub label_filter: String,
    pub validity: ValidityFilterWire,
    pub include_superseded: bool,
    pub include_tombstoned: bool,
    pub limit: u32,
    pub cursor: Vec<u8>,
    /// Effective identity this list runs as. `None` (omitted on the wire) means
    /// the op runs as the connection's own key-bound identity. Scoped to the
    /// effective `(namespace, space)`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `RELATION_LIST_TO` (`0x0155`).
///
/// Identical shape to LIST_FROM but anchors on `to_entity`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationListToRequest {
    #[serde(with = "serde_bytes")]
    pub to_entity: WireUuid,
    pub relation_type_filter: String,
    pub label_filter: String,
    pub validity: ValidityFilterWire,
    pub include_superseded: bool,
    pub include_tombstoned: bool,
    pub limit: u32,
    pub cursor: Vec<u8>,
    /// Effective identity this list runs as. `None` (omitted on the wire) means
    /// the op runs as the connection's own key-bound identity. Scoped to the
    /// effective `(namespace, space)`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `RELATION_TRAVERSE` (`0x0156`).
///
/// `direction`: `0` = Outgoing / `1` = Incoming / `2` = Both.
/// `max_depth` in `1..=5`. `max_nodes` in `1..=1000` caps the entities the
/// walk reaches besides the start. `relation_types` and `labels` are each
/// empty for any; a non-empty list admits an edge matching one entry.
/// `validity` admits only edges whose validity window passes it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationTraverseRequest {
    #[serde(with = "serde_bytes")]
    pub start_entity: WireUuid,
    pub relation_types: Vec<String>,
    pub labels: Vec<String>,
    pub direction: u8,
    pub max_depth: u32,
    pub max_nodes: u32,
    pub validity: ValidityFilterWire,
    pub include_superseded: bool,
    /// Effective identity this traversal runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity. The walk is scoped to the effective
    /// `(namespace, space)`, so it only follows that tenant's relations.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// The validity windows a relation or graph read admits.
///
/// - `any`: every window.
/// - `as_of`: windows that hold at `at_unix_nanos`.
/// - `window`: windows overlapping `[from_unix_nanos, to_unix_nanos)`; at
///   least one bound, and `from < to` when both are present.
///
/// A fact with no recorded validity holds at every time and passes every
/// filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ValidityFilterWire {
    #[default]
    Any,
    AsOf {
        at_unix_nanos: u64,
    },
    Window {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from_unix_nanos: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_unix_nanos: Option<u64>,
    },
}

impl ValidityFilterWire {
    /// The domain filter this selection names.
    ///
    /// # Errors
    /// A window with no bound, or whose `from` does not precede its `to`.
    pub fn to_filter(
        self,
    ) -> Result<
        brain_core::nodes::relation::ValidityFilter,
        brain_core::nodes::relation::InvalidValidityFilter,
    > {
        use brain_core::nodes::relation::ValidityFilter;
        match self {
            Self::Any => Ok(ValidityFilter::Any),
            Self::AsOf { at_unix_nanos } => Ok(ValidityFilter::AsOf(at_unix_nanos)),
            Self::Window {
                from_unix_nanos,
                to_unix_nanos,
            } => ValidityFilter::window(from_unix_nanos, to_unix_nanos),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests live in `statement_req.rs`-style colocation; round-trip tests
// for the relation opcodes lives in `relation_resp.rs::tests`
// (response + request share the test harness with the same
// req_round_trip / resp_round_trip helpers).
// ---------------------------------------------------------------------------

// ============================================================
// Response payloads
// ============================================================

use brain_core::nodes::assertion::{Modality as StoredModality, Polarity as StoredPolarity};
use brain_core::nodes::assertion_derivation::AssertionId;
use brain_core::nodes::relation::{
    GenericRelation, GenericRelationLabel, GenericRelationSlot, RelationQualification, RelationRole,
};
use brain_core::nodes::{Modality, Polarity, Recurrence};
use brain_core::{
    EntityId, ExtractorId, MemoryId, Relation, RelationId, RelationType, RelationTypeId,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::ops::assertion_read::{assertion_id, ModalityCodec, PolarityCodec, RecurrenceCodec};

// ---------------------------------------------------------------------------
// RelationView — read-side projection.
// ---------------------------------------------------------------------------

/// A directed entity edge with the identity of its owning projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationView {
    Typed(TypedRelationView),
    Generic(GenericRelationView),
}

/// The identity carried by traversal and graph exports.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationIdentity {
    Typed(TypedRelationIdentity),
    Generic(GenericRelationIdentity),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedRelationIdentity {
    #[serde(with = "crate::cbor::byte_array16")]
    pub relation_id: WireUuid,
    /// Canonical relation type, qualified by its schema namespace.
    pub relation_type: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "assertion_id::optional"
    )]
    pub assertion_id: Option<AssertionId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_label: Option<Box<brain_core::nodes::relation::OpenRelationLabel>>,
}

/// An open edge is identified by its source assertion and projection ordinal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GenericRelationIdentity {
    pub assertion_id: AssertionId,
    pub ordinal: u32,
    pub label: GenericRelationLabel,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GenericRelationIdentityFields<T> {
    #[serde(with = "assertion_id")]
    assertion_id: AssertionId,
    ordinal: u32,
    slot: GenericRelationSlot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    role: Option<T>,
    base_form: T,
    definition: T,
    lang: T,
}

impl Serialize for GenericRelationIdentity {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        GenericRelationIdentityFields {
            assertion_id: self.assertion_id,
            ordinal: self.ordinal,
            slot: self.label.slot(),
            role: self.label.role().name(),
            base_form: self.label.base_form(),
            definition: self.label.definition(),
            lang: self.label.lang(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for GenericRelationIdentity {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields = GenericRelationIdentityFields::<Box<str>>::deserialize(deserializer)?;
        let role = RelationRole::new(fields.slot, fields.role).map_err(serde::de::Error::custom)?;
        let label =
            GenericRelationLabel::new(role, fields.base_form, fields.definition, fields.lang)
                .map_err(serde::de::Error::custom)?;
        Ok(Self {
            assertion_id: fields.assertion_id,
            ordinal: fields.ordinal,
            label,
        })
    }
}

impl From<&GenericRelation> for GenericRelationIdentity {
    fn from(relation: &GenericRelation) -> Self {
        Self {
            assertion_id: relation.origin,
            ordinal: relation.ordinal,
            label: relation.label.clone(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenericRelationView {
    pub identity: GenericRelationIdentity,
    #[serde(with = "crate::cbor::byte_array16")]
    pub from_entity: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub to_entity: WireUuid,
    #[serde(with = "PolarityCodec")]
    pub polarity: Polarity,
    #[serde(with = "ModalityCodec")]
    pub modality: Modality,
    #[serde(with = "RecurrenceCodec")]
    pub recurrence: Recurrence,
}

impl From<&GenericRelation> for RelationView {
    fn from(relation: &GenericRelation) -> Self {
        Self::Generic(GenericRelationView {
            identity: GenericRelationIdentity::from(relation),
            from_entity: relation.from.to_bytes(),
            to_entity: relation.to.to_bytes(),
            polarity: relation.qualification.polarity,
            modality: relation.qualification.modality,
            recurrence: relation.qualification.recurrence,
        })
    }
}

/// Optional supersession and validity fields use zero sentinels.
/// Bit 0 of `flags` records whether the relation is symmetric.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedRelationView {
    pub identity: TypedRelationIdentity,
    #[serde(with = "crate::cbor::byte_array16")]
    pub chain_root: WireUuid,
    #[serde(with = "PolarityCodec")]
    pub polarity: Polarity,
    #[serde(with = "ModalityCodec")]
    pub modality: Modality,
    #[serde(with = "RecurrenceCodec")]
    pub recurrence: Recurrence,
    #[serde(with = "crate::cbor::byte_array16")]
    pub from_entity: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub to_entity: WireUuid,
    pub properties_blob: Vec<u8>,
    pub evidence: EvidenceRefWire,
    pub extractor_id: u32,
    pub extracted_at_unix_nanos: u64,
    pub confidence: f32,
    pub valid_from_unix_nanos: u64,
    pub valid_to_unix_nanos: u64,
    pub version: u32,
    #[serde(with = "crate::cbor::byte_array16")]
    pub superseded_by: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub supersedes: WireUuid,
    pub tombstoned: bool,
    pub tombstoned_at_unix_nanos: u64,
    pub flags: u32,
}

impl RelationView {
    #[must_use]
    pub fn from_relation(
        relation: &Relation,
        relation_type: String,
        assertion: Option<(AssertionId, RelationQualification)>,
    ) -> Self {
        Self::Typed(TypedRelationView::from_relation(
            relation,
            relation_type,
            assertion,
        ))
    }
}

/// Project the qualification retained in the typed relation store.
#[must_use]
pub const fn typed_relation_qualification(
    polarity: StoredPolarity,
    modality: StoredModality,
) -> RelationQualification {
    RelationQualification {
        polarity: match polarity {
            StoredPolarity::Affirmed => Polarity::Positive,
            StoredPolarity::Denied => Polarity::Negative,
        },
        modality: match modality {
            StoredModality::Actual | StoredModality::Habitual => Modality::Actual,
            StoredModality::Planned => Modality::Intended,
            StoredModality::Possible | StoredModality::Hypothetical => Modality::Possible,
            StoredModality::Expected => Modality::Expected,
            StoredModality::Scheduled => Modality::Scheduled,
            StoredModality::Desired => Modality::Desired,
            StoredModality::Required => Modality::Required,
            StoredModality::Permitted => Modality::Permitted,
            StoredModality::Counterfactual => Modality::Counterfactual,
            StoredModality::Recommended => Modality::Recommended,
        },
        recurrence: match modality {
            StoredModality::Habitual => Recurrence::Recurring,
            _ => Recurrence::Single,
        },
    }
}

impl TypedRelationView {
    #[must_use]
    pub fn from_relation(
        r: &Relation,
        relation_type: String,
        assertion: Option<(AssertionId, RelationQualification)>,
    ) -> Self {
        let memory_ids: Vec<[u8; 16]> = r.evidence.iter().map(|m| m.to_be_bytes()).collect();
        let flags = if r.is_symmetric { 1u32 } else { 0u32 };
        let (assertion_id, qualification) = match assertion {
            Some((id, qualification)) => (Some(id), qualification),
            None => (None, typed_relation_qualification(r.polarity, r.modality)),
        };
        Self {
            identity: TypedRelationIdentity {
                relation_id: r.id.to_bytes(),
                relation_type,
                open_label: r.open_label.clone().map(Box::new),
                assertion_id,
            },
            chain_root: r.chain_root.to_bytes(),
            polarity: qualification.polarity,
            modality: qualification.modality,
            recurrence: qualification.recurrence,
            from_entity: r.from_entity.to_bytes(),
            to_entity: r.to_entity.to_bytes(),
            properties_blob: r.properties_blob.clone(),
            evidence: EvidenceRefWire::Inline(memory_ids),
            extractor_id: r.extractor_id.raw(),
            extracted_at_unix_nanos: r.extracted_at_unix_nanos,
            confidence: r.confidence,
            valid_from_unix_nanos: r.valid_from_unix_nanos.unwrap_or(0),
            valid_to_unix_nanos: r.valid_to_unix_nanos.unwrap_or(0),
            version: r.version,
            superseded_by: r
                .superseded_by
                .map(RelationId::to_bytes)
                .unwrap_or([0u8; 16]),
            supersedes: r.supersedes.map(RelationId::to_bytes).unwrap_or([0u8; 16]),
            tombstoned: r.tombstoned,
            tombstoned_at_unix_nanos: r.tombstoned_at_unix_nanos.unwrap_or(0),
            flags,
        }
    }

    /// Reconstruct the typed relation with a registry-resolved type ID.
    #[must_use]
    pub fn to_relation(&self, relation_type: RelationTypeId) -> Relation {
        let EvidenceRefWire::Inline(memory_ids) = &self.evidence;
        let evidence = memory_ids
            .iter()
            .map(|b| MemoryId::from_be_bytes(*b))
            .collect::<Vec<_>>();

        let opt_id = |b: [u8; 16]| {
            if b == [0u8; 16] {
                None
            } else {
                Some(RelationId::from_bytes(b))
            }
        };
        let opt_nz = |v: u64| if v == 0 { None } else { Some(v) };

        Relation {
            id: RelationId::from_bytes(self.identity.relation_id),
            relation_type,
            polarity: StoredPolarity::Affirmed,
            modality: StoredModality::Actual,
            from_entity: EntityId::from_bytes(self.from_entity),
            to_entity: EntityId::from_bytes(self.to_entity),
            open_label: self.identity.open_label.as_deref().cloned(),
            properties_blob: self.properties_blob.clone(),
            confidence: self.confidence,
            evidence,
            extractor_id: ExtractorId::from(self.extractor_id),
            extracted_at_unix_nanos: self.extracted_at_unix_nanos,
            asserted_by: None,
            valid_from_unix_nanos: opt_nz(self.valid_from_unix_nanos),
            valid_to_unix_nanos: opt_nz(self.valid_to_unix_nanos),
            version: self.version,
            superseded_by: opt_id(self.superseded_by),
            supersedes: opt_id(self.supersedes),
            chain_root: RelationId::from_bytes(self.chain_root),
            tombstoned: self.tombstoned,
            tombstoned_at_unix_nanos: opt_nz(self.tombstoned_at_unix_nanos),
            is_symmetric: self.flags & 1 != 0,
        }
        .with_assertion_qualification(RelationQualification {
            polarity: self.polarity,
            modality: self.modality,
            recurrence: self.recurrence,
        })
    }
}

// ---------------------------------------------------------------------------
// Traversal wire shape.
// ---------------------------------------------------------------------------

/// How a traversal step walked its edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepDirectionWire {
    /// From the edge's stored source to its stored target.
    Forward,
    /// From the edge's stored target back to its stored source.
    Reverse,
}

/// One step in a `RELATION_TRAVERSE` path, in walk order: `from` is the
/// entity the walk left and `to` the entity it reached, so each step's `to`
/// is the next step's `from`. `direction` says whether the walk followed the
/// edge as stored (`forward`: `from` is the edge's source) or against it
/// (`reverse`: `from` is the edge's target).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraversalStepWire {
    pub identity: RelationIdentity,
    #[serde(with = "crate::cbor::byte_array16")]
    pub from: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub to: WireUuid,
    pub direction: StepDirectionWire,
    #[serde(with = "PolarityCodec")]
    pub polarity: Polarity,
    #[serde(with = "ModalityCodec")]
    pub modality: Modality,
    #[serde(with = "RecurrenceCodec")]
    pub recurrence: Recurrence,
    pub depth: u32,
}

/// One full path. The traversal returns N of these in a single
/// response frame.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TraversalPathWire {
    pub steps: Vec<TraversalStepWire>,
}

// ---------------------------------------------------------------------------
// Response structs.
// ---------------------------------------------------------------------------

/// Reply to `RELATION_CREATE` (`0x01D0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RelationCreateResponse {
    #[serde(with = "serde_bytes")]
    pub relation_id: WireUuid,
}

/// Reply to `RELATION_GET` (`0x01D1`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationGetResponse {
    pub relation: RelationView,
    pub returned_via_supersession: bool,
}

/// Reply to `RELATION_SUPERSEDE` (`0x01D2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RelationSupersedeResponse {
    #[serde(with = "serde_bytes")]
    pub new_relation_id: WireUuid,
    pub version: u32,
}

/// Reply to `RELATION_TOMBSTONE` (`0x01D3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RelationTombstoneResponse {
    pub tombstoned_at_unix_nanos: u64,
}

/// Single-frame reply to `RELATION_LIST_FROM` (`0x01D4`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationListFromResponseFrame {
    pub items: Vec<RelationView>,
    pub next_cursor: Vec<u8>,
    pub cumulative_count: u32,
    pub is_final: bool,
}

impl RelationListFromResponseFrame {
    #[must_use]
    pub fn is_final(&self) -> bool {
        self.is_final
    }
}

/// Reply to `RELATION_LIST_TO` (`0x01D5`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationListToResponseFrame {
    pub items: Vec<RelationView>,
    pub next_cursor: Vec<u8>,
    pub cumulative_count: u32,
    pub is_final: bool,
}

impl RelationListToResponseFrame {
    #[must_use]
    pub fn is_final(&self) -> bool {
        self.is_final
    }
}

/// One entity a traversal reached, or its start.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraversalNodeWire {
    #[serde(with = "crate::cbor::byte_array16")]
    pub entity_id: WireUuid,
    /// The entity's readable name; `None` when no readable mention names it.
    pub name: Option<String>,
    /// The entity's open kind (`person`, `organization`, `place`, `thing` or
    /// a user detection label); `None` when no labelled evidence created it.
    pub kind: Option<String>,
}

/// Reply to `RELATION_TRAVERSE` (`0x01D6`) — single-frame snapshot.
///
/// The walk is breadth-first and reaches each entity once, so every path
/// ends at a distinct entity. `nodes` holds the start and every entity a
/// returned path touches. `truncated` is `true` when a bound cut the walk
/// short: `max_nodes` was reached with more entities reachable, or an entity
/// had more edges than one expansion reads. `total_paths` counts the paths
/// found; it equals `paths.len()` and is exact when `truncated` is `false`
/// and a lower bound otherwise. `max_depth` is the question asked, not a
/// bound that truncates.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationTraverseResponseFrame {
    pub paths: Vec<TraversalPathWire>,
    pub nodes: Vec<TraversalNodeWire>,
    pub total_paths: u32,
    pub truncated: bool,
    pub is_final: bool,
}

impl RelationTraverseResponseFrame {
    #[must_use]
    pub fn is_final(&self) -> bool {
        self.is_final
    }
}

// ---------------------------------------------------------------------------
// Conversion helpers — RelationType ↔ wire qname (handler-resolved).
// ---------------------------------------------------------------------------

/// Canonical qname for a `RelationType` row. Pure helper.
#[must_use]
pub fn relation_type_canonical(rt: &RelationType) -> String {
    rt.canonical()
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_uuid(seed: u8) -> WireUuid {
        let mut u = [0u8; 16];
        for (i, b) in u.iter_mut().enumerate() {
            *b = seed.wrapping_add(i as u8);
        }
        u
    }

    fn sample_view() -> TypedRelationView {
        TypedRelationView {
            identity: TypedRelationIdentity {
                relation_id: sample_uuid(10),
                relation_type: "test:knows".into(),
                open_label: None,
                assertion_id: None,
            },
            chain_root: sample_uuid(10),
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            recurrence: Recurrence::Single,
            from_entity: sample_uuid(11),
            to_entity: sample_uuid(12),
            properties_blob: Vec::new(),
            // A well-formed MemoryId: the reserved low-32-bits (bytes
            // 12..16) must be zero, since decode normalizes them.
            evidence: EvidenceRefWire::Inline(vec![[
                5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 0, 0, 0, 0,
            ]]),
            extractor_id: 0,
            extracted_at_unix_nanos: 1_700_000_000_000_000_000,
            confidence: 0.9,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            version: 1,
            superseded_by: [0u8; 16],
            supersedes: [0u8; 16],
            tombstoned: false,
            tombstoned_at_unix_nanos: 0,
            flags: 0,
        }
    }

    // ----- View conversion -----

    #[test]
    fn view_round_trip() {
        let mut view = sample_view();
        view.identity.open_label = Some(Box::new(
            brain_core::nodes::relation::OpenRelationLabel::new(
                "knows".into(),
                "is acquainted with".into(),
            )
            .unwrap(),
        ));
        let r = view.to_relation(RelationTypeId::from(7));
        let view2 = TypedRelationView::from_relation(&r, "test:knows".into(), None);
        assert_eq!(view, view2);
    }

    fn cbor_round_trip<T: Serialize + for<'de> Deserialize<'de>>(value: &T) -> T {
        let mut bytes = Vec::new();
        ciborium::into_writer(value, &mut bytes).unwrap();
        ciborium::from_reader(bytes.as_slice()).unwrap()
    }

    #[test]
    fn a_projected_edge_carries_its_target_role_on_the_wire() {
        let role =
            RelationRole::new(GenericRelationSlot::Qualifier, Some("organization".into())).unwrap();
        let mut view = sample_view();
        view.identity.open_label = Some(Box::new(
            brain_core::nodes::relation::OpenRelationLabel::projected(
                "is the lead at".into(),
                "holds a leading position in an organization".into(),
                role.clone(),
            )
            .unwrap(),
        ));
        assert_eq!(cbor_round_trip(&view), view);
        let json = serde_json::to_value(&view.identity.open_label).unwrap();
        assert_eq!(
            json["role"],
            serde_json::json!({"slot": "qualifier", "name": "organization"})
        );

        let generic = GenericRelationIdentity {
            assertion_id: brain_core::nodes::assertion_derivation::DerivationKey::new(
                MemoryId::pack(7, 42, 3),
                brain_core::nodes::assertion_derivation::DerivationGeneration::new(1).unwrap(),
            )
            .unwrap()
            .assertion_id(2),
            ordinal: 3,
            label: GenericRelationLabel::new(
                RelationRole::new(GenericRelationSlot::Origin, None).unwrap(),
                "move".into(),
                "change residence".into(),
                "en".into(),
            )
            .unwrap(),
        };
        assert_eq!(cbor_round_trip(&generic), generic);
    }

    #[test]
    fn an_unnamed_qualifier_role_is_refused_on_the_wire() {
        let json = serde_json::json!({"slot": "qualifier"});
        assert!(serde_json::from_value::<RelationRole>(json).is_err());
    }

    #[test]
    fn view_symmetric_flag() {
        let mut view = sample_view();
        view.flags = 1;
        let r = view.to_relation(RelationTypeId::from(7));
        assert!(r.is_symmetric);
        let view2 = TypedRelationView::from_relation(&r, "test:knows".into(), None);
        assert_eq!(view2.flags & 1, 1);
    }
}
