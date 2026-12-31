//! Relation-op request payloads.
//!
//! Mirrors the value-side `brain_core::Relation` /
//! `RelationType` but uses wire-domain primitives so the wire types
//! stay decoupled from brain-core. Conversion lives alongside
//! [`RelationView`] in this module.

use crate::envelope::request::{WireMemoryId, WireUuid};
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
#[serde(deny_unknown_fields)]
pub struct RelationCreateRequest {
    pub relation_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition: Option<String>,
    #[serde(with = "crate::cbor::byte_array16")]
    pub from_entity: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub to_entity: WireUuid,
    pub properties_blob: Vec<u8>,
    pub evidence: EvidenceRefWire,
    pub extractor_id: u32,
    pub confidence: f32,
    pub valid_from_unix_nanos: u64,
    pub valid_to_unix_nanos: u64,
    /// Optional conversation/run this relation belongs to. `0`
    /// (`SessionId::NONE`, the default when omitted) is the default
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
#[serde(deny_unknown_fields)]
pub struct RelationGetRequest {
    #[serde(with = "crate::cbor::byte_array16")]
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
#[serde(deny_unknown_fields)]
pub struct RelationSupersedeRequest {
    #[serde(with = "crate::cbor::byte_array16")]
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
#[serde(deny_unknown_fields)]
pub struct RelationTombstoneRequest {
    #[serde(with = "crate::cbor::byte_array16")]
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
#[serde(deny_unknown_fields)]
pub struct RelationListFromRequest {
    #[serde(with = "crate::cbor::byte_array16")]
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
#[serde(deny_unknown_fields)]
pub struct RelationListToRequest {
    #[serde(with = "crate::cbor::byte_array16")]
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
#[serde(deny_unknown_fields)]
pub struct RelationTraverseRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub start_entity: WireUuid,
    pub relation_types: Vec<String>,
    pub labels: Vec<String>,
    pub direction: u8,
    pub max_depth: u32,
    pub max_nodes: u32,
    pub validity: ValidityFilterWire,
    pub include_superseded: bool,
    /// Follow every relation whatever its polarity and modality. Without it
    /// the walk follows affirmed actual or habitual relations, and affirmed
    /// planned or scheduled ones whose stated start has come by the `as_of`
    /// instant, else by the time of the read.
    pub include_qualified: bool,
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
use brain_core::nodes::relation::{OpenRelationLabel, RelationQualification};
use brain_core::nodes::{Modality, Polarity, Recurrence};
use brain_core::{MemoryId, Relation, RelationId, RelationType};
use serde::{Deserialize, Serialize};

use crate::ops::assertion_read::{assertion_id, ModalityCodec, PolarityCodec, RecurrenceCodec};

// ---------------------------------------------------------------------------
// RelationView — read-side projection.
// ---------------------------------------------------------------------------

/// Upper bound on the sources one relation read lists; `evidence.count`
/// still counts every memory behind the relation.
pub const MAX_RELATION_EVIDENCE_SOURCES: usize = 32;

/// What every relation read names a relation by: list rows, RELATION_GET,
/// traversal steps and graph exports carry the same identity, direction rule
/// and evidence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationIdentity {
    #[serde(with = "crate::cbor::byte_array16")]
    pub relation_id: WireUuid,
    /// Canonical relation type, qualified by its schema namespace.
    pub relation_type: String,
    /// The predicate surface, sense, target role and canonical predicate of
    /// a `brain:related_to` edge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_label: Option<Box<OpenRelationLabel>>,
    /// Whether the relation reads the same from either endpoint. A symmetric
    /// relation is listed from both endpoints and traversed in either
    /// direction; a directed one only from `from` to `to`.
    pub symmetric: bool,
    pub evidence: RelationEvidence,
}

/// The memories and assertions behind a relation.
///
/// - Sensor logs "T-4 is in hall C" in three memories → `count=3`, one source
///   per memory, each naming the assertion that stated it.
/// - A relation written directly with RELATION_CREATE → its evidence memories,
///   without assertions.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationEvidence {
    /// Every distinct memory evidencing the relation.
    pub count: u32,
    /// The first [`MAX_RELATION_EVIDENCE_SOURCES`] sources in evidence order:
    /// each assertion that projected the relation, or the memory alone when
    /// no assertion did.
    pub sources: Vec<RelationSource>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assertion_times: Vec<crate::ops::statement::CitedAssertionTime>,
}

/// One memory, and the assertion of it when one projected the relation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationSource {
    pub memory_id: WireMemoryId,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "assertion_id::optional"
    )]
    pub assertion_id: Option<AssertionId>,
}

impl RelationEvidence {
    /// The evidence of a relation whose row names `memories`, given the
    /// assertions of those memories that projected it. A memory with no
    /// projecting assertion is listed on its own.
    #[must_use]
    pub fn new(memories: &[MemoryId], assertions: &[(MemoryId, AssertionId)]) -> Self {
        let mut sources = Vec::new();
        for &memory in memories {
            if sources.len() == MAX_RELATION_EVIDENCE_SOURCES {
                break;
            }
            let mut projected = assertions
                .iter()
                .filter(|(source, _)| *source == memory)
                .map(|&(_, assertion)| Some(assertion))
                .peekable();
            let listed: Vec<Option<AssertionId>> = if projected.peek().is_some() {
                projected.collect()
            } else {
                vec![None]
            };
            for assertion_id in listed {
                if sources.len() == MAX_RELATION_EVIDENCE_SOURCES {
                    break;
                }
                sources.push(RelationSource {
                    memory_id: memory.raw(),
                    assertion_id,
                });
            }
        }
        Self {
            count: u32::try_from(memories.len()).unwrap_or(u32::MAX),
            sources,
            assertion_times: Vec::new(),
        }
    }
}

/// An entity edge: its identity, qualification, endpoints in the direction
/// the fact reads, validity and history.
///
/// Optional supersession and validity fields use zero sentinels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationView {
    pub identity: RelationIdentity,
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
    /// `from_entity`'s name and kind, read in the snapshot that read the edge.
    pub from_caption: EntityCaptionWire,
    /// `to_entity`'s name and kind, read in the snapshot that read the edge.
    pub to_caption: EntityCaptionWire,
    pub properties_blob: Vec<u8>,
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
}

/// An entity endpoint's readable name and open kind, as the read that
/// returned the row naming the entity saw them.
///
/// `name` is the entity's canonical name; `None` when no readable mention
/// names it or the entity row is gone. `kind` is its open kind (`person`,
/// `organization`, `place`, `thing` or a user detection label); `None` when
/// no labelled evidence created it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntityCaptionWire {
    pub name: Option<String>,
    pub kind: Option<String>,
}

/// The wire polarity of a stored relation: affirmed is `positive`, denied
/// `negative`.
#[must_use]
pub const fn relation_polarity(polarity: StoredPolarity) -> Polarity {
    match polarity {
        StoredPolarity::Affirmed => Polarity::Positive,
        StoredPolarity::Denied => Polarity::Negative,
    }
}

/// Project the qualification retained in the typed relation store.
#[must_use]
pub const fn typed_relation_qualification(
    polarity: StoredPolarity,
    modality: StoredModality,
) -> RelationQualification {
    RelationQualification {
        polarity: relation_polarity(polarity),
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
            StoredModality::Asked => Modality::Asked,
        },
        recurrence: match modality {
            StoredModality::Habitual => Recurrence::Recurring,
            _ => Recurrence::Single,
        },
    }
}

impl RelationIdentity {
    /// The identity of `r` under its resolved type qname and its evidence.
    #[must_use]
    pub fn of(r: &Relation, relation_type: String, evidence: RelationEvidence) -> Self {
        Self {
            relation_id: r.id.to_bytes(),
            relation_type,
            open_label: r.open_label.clone().map(Box::new),
            symmetric: r.is_symmetric,
            evidence,
        }
    }
}

impl RelationView {
    /// The wire view of `r`, its endpoints captioned by `from_caption` and
    /// `to_caption`.
    #[must_use]
    pub fn from_relation(
        r: &Relation,
        relation_type: String,
        evidence: RelationEvidence,
        [from_caption, to_caption]: [EntityCaptionWire; 2],
    ) -> Self {
        let qualification = typed_relation_qualification(r.polarity, r.modality);
        Self {
            identity: RelationIdentity::of(r, relation_type, evidence),
            chain_root: r.chain_root.to_bytes(),
            polarity: qualification.polarity,
            modality: qualification.modality,
            recurrence: qualification.recurrence,
            from_entity: r.from_entity.to_bytes(),
            to_entity: r.to_entity.to_bytes(),
            from_caption,
            to_caption,
            properties_blob: r.properties_blob.clone(),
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
        }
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
    #[serde(with = "crate::cbor::byte_array16")]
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
    #[serde(with = "crate::cbor::byte_array16")]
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
    use brain_core::nodes::assertion_derivation::{DerivationGeneration, DerivationKey};
    use brain_core::nodes::relation::{GenericRelationSlot, RelationRole};
    use brain_core::{EntityId, ExtractorId, PredicateId, RelationTypeId};

    fn assertion(memory: MemoryId, ordinal: u32) -> AssertionId {
        DerivationKey::new(memory, DerivationGeneration::new(1).unwrap())
            .unwrap()
            .assertion_id(ordinal)
    }

    fn sample_relation() -> Relation {
        Relation::new_root(
            RelationId::from_bytes([10; 16]),
            RelationTypeId::from(7),
            EntityId::from_bytes([11; 16]),
            EntityId::from_bytes([12; 16]),
            0.9,
            vec![MemoryId::pack(7, 42, 3), MemoryId::pack(7, 43, 3)],
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            false,
        )
    }

    fn cbor_round_trip<T: Serialize + for<'de> Deserialize<'de>>(value: &T) -> T {
        let mut bytes = Vec::new();
        ciborium::into_writer(value, &mut bytes).unwrap();
        ciborium::from_reader(bytes.as_slice()).unwrap()
    }

    #[test]
    fn a_projected_relation_names_its_role_predicate_direction_and_sources_on_the_wire() {
        let mut relation = sample_relation();
        relation.open_label = Some(
            OpenRelationLabel::projected(
                "is the lead at".into(),
                "holds a leading position in an organization".into(),
                RelationRole::new(GenericRelationSlot::Qualifier, Some("organization".into()))
                    .unwrap(),
                PredicateId::from(9),
            )
            .unwrap(),
        );
        let [first, second] = relation.evidence[..] else {
            panic!("two memories");
        };
        let evidence = RelationEvidence::new(
            &relation.evidence,
            &[(first, assertion(first, 0)), (first, assertion(first, 2))],
        );
        let view = RelationView::from_relation(
            &relation,
            "brain:related_to".into(),
            evidence,
            Default::default(),
        );
        assert_eq!(cbor_round_trip(&view), view);
        assert!(!view.identity.symmetric);
        assert_eq!(view.identity.evidence.count, 2, "two memories");
        assert_eq!(
            view.identity
                .evidence
                .sources
                .iter()
                .map(|source| (source.memory_id, source.assertion_id))
                .collect::<Vec<_>>(),
            vec![
                (first.raw(), Some(assertion(first, 0))),
                (first.raw(), Some(assertion(first, 2))),
                (second.raw(), None),
            ],
            "each projecting assertion, else the memory alone"
        );
        let json = serde_json::to_value(&view.identity.open_label).unwrap();
        assert_eq!(
            json["role"],
            serde_json::json!({"slot": "qualifier", "name": "organization"})
        );
        assert_eq!(json["predicate"], 9);
    }

    #[test]
    fn listed_sources_are_bounded_and_the_count_is_not() {
        let memories: Vec<MemoryId> = (0..u64::try_from(MAX_RELATION_EVIDENCE_SOURCES).unwrap()
            + 5)
            .map(|seq| MemoryId::pack(7, seq, 3))
            .collect();
        let evidence = RelationEvidence::new(&memories, &[]);
        assert_eq!(evidence.count as usize, memories.len());
        assert_eq!(evidence.sources.len(), MAX_RELATION_EVIDENCE_SOURCES);
    }

    #[test]
    fn an_unnamed_qualifier_role_is_refused_on_the_wire() {
        let json = serde_json::json!({"slot": "qualifier"});
        assert!(serde_json::from_value::<RelationRole>(json).is_err());
    }

    #[test]
    fn a_symmetric_relation_says_so_on_the_wire() {
        let mut relation = sample_relation();
        relation.is_symmetric = true;
        let view = RelationView::from_relation(
            &relation,
            "test:knows".into(),
            RelationEvidence::new(&relation.evidence, &[]),
            Default::default(),
        );
        assert!(cbor_round_trip(&view).identity.symmetric);
    }

    #[test]
    fn a_relation_view_names_both_endpoints_on_the_wire() {
        let relation = sample_relation();
        let neria = EntityCaptionWire {
            name: Some("Neria Chen".into()),
            kind: Some("person".into()),
        };
        let unnamed = EntityCaptionWire::default();
        let view = RelationView::from_relation(
            &relation,
            "test:knows".into(),
            RelationEvidence::new(&relation.evidence, &[]),
            [neria.clone(), unnamed.clone()],
        );
        let back = cbor_round_trip(&view);
        assert_eq!(back.from_caption, neria);
        assert_eq!(back.to_caption, unnamed);
    }
}
