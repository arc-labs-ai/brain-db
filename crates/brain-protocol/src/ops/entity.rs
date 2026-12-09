//! Entity-op request payloads.

use crate::envelope::request::WireUuid;
use crate::ops::memory::ActAs;

/// `ENTITY_CREATE` (0x0130).
///
/// `entity_type_id` is the u32 raw form of the registry id. Built-in
/// types (Person = 1, etc.) ship pre-registered; user-declared types
/// arrive via the schema DSL. `attributes_blob` is opaque (typed
/// accessors are a follow-up). `aliases` are stored verbatim,
/// normalized inside the handler.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityCreateRequest {
    pub entity_type_id: u32,
    pub canonical_name: String,
    pub aliases: Vec<String>,
    pub attributes_blob: Vec<u8>,
    /// Optional session that first mentions this entity. `0`
    /// (`SessionId::DEFAULT`, the default when omitted) is the default
    /// session. Recorded as FIRST-MENTION provenance only — entity
    /// identity is session-agnostic and a later mention never overwrites
    /// it. A grouping column, never an isolation boundary.
    #[serde(default)]
    pub session_id: u64,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    /// Effective identity this entity-create runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `ENTITY_GET` (0x0131).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityGetRequest {
    #[serde(with = "serde_bytes")]
    pub entity_id: WireUuid,
    /// Effective identity this get runs as, on behalf of the authenticated
    /// connection principal. `None` (the common case, and omitted on the wire)
    /// means the op runs as the connection's own key-bound identity. The get is
    /// scoped to the effective `(namespace, space)` — a foreign tenant's entity
    /// id reads as `NotFound`, never across the boundary.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `ENTITY_UPDATE` (0x0132).
///
/// Carries the **full desired state** for the mutable fields. The
/// handler reads the current row, applies the delta, and writes back
/// inside one redb transaction (per `brain-metadata::entity_ops::entity_update`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityUpdateRequest {
    #[serde(with = "serde_bytes")]
    pub entity_id: WireUuid,
    /// New canonical_name (the handler treats unchanged-vs-rename
    /// using the same comparison as `entity_update`).
    pub canonical_name: String,
    pub aliases: Vec<String>,
    pub attributes_blob: Vec<u8>,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    /// Effective identity this update runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    /// The update is scoped to the effective `(namespace, space)`: a foreign
    /// tenant's entity id reads as `NotFound`, never across the boundary.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `ENTITY_RENAME` (0x0133).
///
/// When `move_to_alias = true` (default semantics), the
/// old canonical_name is appended to the entity's aliases atomically
/// with the swap. The handler currently always moves to alias
/// (matching `brain-metadata::entity_ops::entity_rename`); the flag is
/// here for forward compat with a future "no-trail" mode.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityRenameRequest {
    #[serde(with = "serde_bytes")]
    pub entity_id: WireUuid,
    pub new_canonical_name: String,
    pub move_to_alias: bool,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    /// Effective identity this rename runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `ENTITY_MERGE` (0x0134).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityMergeRequest {
    #[serde(with = "serde_bytes")]
    pub survivor: WireUuid,
    #[serde(with = "serde_bytes")]
    pub merged: WireUuid,
    pub confidence: f32,
    pub reason: String,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    /// Effective identity this merge runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `ENTITY_UNMERGE` (0x0135).
/// No longer `Copy`: the `act_as` selector owns two `String`s.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityUnmergeRequest {
    #[serde(with = "serde_bytes")]
    pub merged_entity: WireUuid,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    /// Effective identity this unmerge runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `ENTITY_RESOLVE` (0x0136).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityResolveRequest {
    pub candidate_name: String,
    pub resolution_context: String,
    /// `0` = no hint; otherwise an EntityTypeId.
    pub entity_type_hint: u32,
    pub allow_create: bool,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    /// Effective identity this resolve runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity. Resolution is scoped to the effective
    /// `(namespace, space)`, so a multi-tenant front-door can resolve a
    /// name inside a tenant's own entity space without leaking across
    /// tenants.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `ENTITY_LIST` (0x0137).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityListRequest {
    /// The EntityTypeId to enumerate. Required: listing every type at once
    /// is not offered in v1.0, and `0` is refused as an invalid request.
    pub entity_type_id: u32,
    /// Empty = no filter.
    pub name_prefix: String,
    /// Drop entities cited by fewer distinct memories than this; see
    /// [`EntityView::mention_count`]. `0` = no filter.
    pub mention_count_min: u32,
    pub include_tombstoned: bool,
    pub include_merged: bool,
    /// 1..=1000.
    pub limit: u32,
    /// Empty on first page; opaque continuation token from a previous
    /// response's tail.
    pub cursor: Vec<u8>,
    /// Effective identity this list runs as, on behalf of the authenticated
    /// connection principal. `None` (the common case, and omitted on the wire)
    /// means the op runs as the connection's own key-bound identity. The list
    /// is scoped to the effective `(namespace, space)`, so it enumerates only
    /// that tenant's entities.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `ENTITY_TOMBSTONE` (0x0138).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityTombstoneRequest {
    #[serde(with = "serde_bytes")]
    pub entity_id: WireUuid,
    pub reason: String,
    #[serde(with = "serde_bytes")]
    pub request_id: WireUuid,
    /// Effective identity this tombstone runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    /// Scoped to the effective `(namespace, space)` — a foreign tenant's
    /// entity id reads as `NotFound` rather than being tombstoned.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::response::ResponseBody;

    fn sample_uuid(seed: u8) -> WireUuid {
        let mut u = [0u8; 16];
        for (i, b) in u.iter_mut().enumerate() {
            *b = seed.wrapping_add(i as u8);
        }
        u
    }

    fn resp_round_trip(body: ResponseBody) {
        let bytes = body.encode();
        let decoded = ResponseBody::decode(body.opcode(), &bytes).expect("decode resp");
        assert_eq!(decoded, body);
    }

    #[test]
    fn entity_resolve_response_roundtrip_all_outcomes() {
        use crate::ops::entity::EntityResolveResponse;
        for outcome in [
            ResolutionOutcomeWire::Resolved,
            ResolutionOutcomeWire::Created,
            ResolutionOutcomeWire::Ambiguous,
            ResolutionOutcomeWire::NotFound,
        ] {
            resp_round_trip(ResponseBody::EntityResolve(EntityResolveResponse {
                outcome,
                tier: 1,
                confidence: 0.9,
                resolved_entity: if matches!(
                    outcome,
                    ResolutionOutcomeWire::Resolved | ResolutionOutcomeWire::Created
                ) {
                    sample_uuid(30)
                } else {
                    [0; 16]
                },
                candidate_ids: if matches!(outcome, ResolutionOutcomeWire::Ambiguous) {
                    vec![sample_uuid(31), sample_uuid(32)]
                } else {
                    Vec::new()
                },
                audit_id: if matches!(outcome, ResolutionOutcomeWire::Ambiguous) {
                    sample_uuid(33)
                } else {
                    [0; 16]
                },
            }));
        }
    }

    #[test]
    fn entity_get_response_roundtrips_with_resolved_from_and_duplicate_candidates() {
        use crate::ops::entity::{EntityGetResponse, EntityView};
        let view = EntityView {
            entity_id: sample_uuid(1),
            entity_type_id: 1,
            canonical_name: Some("Alice".to_owned()),
            normalized_name: Some("alice".to_owned()),
            aliases: vec!["Alyss".to_owned()],
            attributes_blob: Vec::new(),
            mention_count: 3,
            created_at_unix_nanos: Some(1),
            updated_at_unix_nanos: Some(2),
            merged_into: [0; 16],
            embedding_version: 1,
            flags: 0,
        };
        // Non-empty audit trail: A → B → survivor.
        resp_round_trip(ResponseBody::EntityGet(EntityGetResponse {
            entity: view.clone(),
            resolved_from: vec![sample_uuid(40), sample_uuid(41)],
            duplicate_candidates: vec![sample_uuid(50), sample_uuid(51)],
        }));
        // Empty audit trail: direct hit on a live entity.
        resp_round_trip(ResponseBody::EntityGet(EntityGetResponse {
            entity: view,
            resolved_from: Vec::new(),
            duplicate_candidates: Vec::new(),
        }));
    }
}

// ============================================================
// Response payloads
// ============================================================

/// Read-side view of an entity. Mirrors `brain_core::Entity` but uses
/// wire-domain primitives (`[u8; 16]` for the entity id, `u32` for the
/// type id) so the wire types stay decoupled from `brain-core`
/// value types.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityView {
    #[serde(with = "serde_bytes")]
    pub entity_id: WireUuid,
    pub entity_type_id: u32,
    /// The earliest readable mention's spelling. `None` when the entity is
    /// unnamed — every subject who named it was erased, or its mentions are
    /// archived. `Some("")` is a name that is empty; the two never coincide.
    pub canonical_name: Option<String>,
    /// `canonical_name` normalized; `None` exactly when it is.
    pub normalized_name: Option<String>,
    pub aliases: Vec<String>,
    pub attributes_blob: Vec<u8>,
    /// How many distinct memories cite the entity, whatever the spelling or
    /// subject. A forgotten memory does not count, and a direct entity write
    /// cites no memory, so a named entity may report `0`. `0` when unnamed.
    pub mention_count: u32,
    /// The earliest and latest readable mention's `recorded_at`. `None` for
    /// an unnamed entity: the identity row records no time.
    pub created_at_unix_nanos: Option<u64>,
    pub updated_at_unix_nanos: Option<u64>,
    /// `[0; 16]` when not merged (the wire form avoids `Option<[u8; 16]>`;
    /// consumers treat all-zero as None).
    #[serde(with = "serde_bytes")]
    pub merged_into: WireUuid,
    pub embedding_version: u32,
    pub flags: u32,
}

/// Reply to `ENTITY_CREATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityCreateResponse {
    #[serde(with = "serde_bytes")]
    pub entity_id: WireUuid,
}

/// Reply to `ENTITY_GET`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityGetResponse {
    pub entity: EntityView,
    /// Merge audit trail: the chain of redirect ids the GET walked through
    /// to reach `entity` (the surviving row), in order, EXCLUDING the
    /// survivor itself. Empty on a direct hit (the requested id was live).
    ///
    /// For `A → B → C`, `ENTITY_GET(A)` returns `entity = C` and
    /// `resolved_from = [A, B]` — the two merges that were followed.
    pub resolved_from: Vec<WireUuid>,
    /// Live entities of the caller's `(namespace, space)` that a merge
    /// proposal pairs with `entity`, on either side: at most
    /// `MAX_DUPLICATE_CANDIDATES`, distinct, never `entity` itself. A
    /// non-empty list invites `ENTITY_MERGE`; a merge or tombstone of either
    /// side removes the pair. Empty when no proposal names the entity.
    pub duplicate_candidates: Vec<WireUuid>,
}

/// Most ids one `ENTITY_GET` reports in
/// [`EntityGetResponse::duplicate_candidates`].
pub const MAX_DUPLICATE_CANDIDATES: usize = 8;

/// Reply to `ENTITY_UPDATE`. Carries the post-update view for the
/// client's convenience (avoids a follow-up `ENTITY_GET`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityUpdateResponse {
    pub entity: EntityView,
}

/// Reply to `ENTITY_RENAME`. Carries the post-rename view.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityRenameResponse {
    pub entity: EntityView,
}

/// Reply to `ENTITY_MERGE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityMergeResponse {
    /// MergeId (the audit row id), not an EntityId.
    #[serde(with = "serde_bytes")]
    pub audit_id: WireUuid,
    pub grace_period_seconds: u64,
}

/// Reply to `ENTITY_UNMERGE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityUnmergeResponse {
    #[serde(with = "serde_bytes")]
    pub restored_entity_id: WireUuid,
}

/// `ResolutionOutcome` wire enum — mirrors `brain_core::ResolutionOutcome`
/// but flattened to a u8 for wire simplicity.
///
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum ResolutionOutcomeWire {
    Resolved = 1,
    Created = 2,
    Ambiguous = 3,
    NotFound = 4,
    /// A resolver outcome this build cannot name reads as unknown; the
    /// surrounding response still decodes, so a peer one version ahead can
    /// describe an outcome this build does not know.
    #[serde(other)]
    Unknown = 255,
}

/// Reply to `ENTITY_RESOLVE`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityResolveResponse {
    pub outcome: ResolutionOutcomeWire,
    /// Which tier resolved (1..=5; 0 if unresolved).
    pub tier: u8,
    pub confidence: f32,
    /// Populated when outcome == Resolved or Created (single id).
    /// `[0; 16]` for Ambiguous / NotFound.
    #[serde(with = "serde_bytes")]
    pub resolved_entity: WireUuid,
    /// Populated when outcome == Ambiguous; ranked by score.
    #[serde(with = "crate::cbor::vec_byte_array16")]
    pub candidate_ids: Vec<WireUuid>,
    /// `[0; 16]` unless an ambiguity audit was written.
    #[serde(with = "serde_bytes")]
    pub audit_id: WireUuid,
}

/// One entity in an `ENTITY_LIST` response batch.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityListItem {
    pub entity: EntityView,
}

/// Response body for `ENTITY_LIST` (`0x01B7`). Carries one or more
/// `EntityListItem`s per frame; `is_final = true` on the last frame.
/// Mirrors `RecallResponseFrame`'s streaming shape.
///
/// v1 emits a single frame with `is_final = true` carrying the entire
/// snapshot. A later cut splits this into per-batch streaming.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityListResponseFrame {
    pub items: Vec<EntityListItem>,
    /// Empty on intermediate frames; populated only on the final
    /// frame. Empty `next_cursor` on the final frame means "exhausted";
    /// non-empty means "more pages available, resume with this".
    pub next_cursor: Vec<u8>,
    /// Cumulative count of items emitted across all frames in this
    /// stream so far.
    pub cumulative_count: u32,
    pub is_final: bool,
}

impl EntityListResponseFrame {
    /// True for the final tail frame; false for per-batch intermediate
    /// frames. Mirrors the body-side `is_final` signal used by other
    /// streaming responses.
    #[must_use]
    pub fn is_final(&self) -> bool {
        self.is_final
    }
}

/// Reply to `ENTITY_TOMBSTONE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityTombstoneResponse {
    pub tombstoned_at_unix_nanos: u64,
}

// ============================================================
// Entity type introspection
// ============================================================

/// `ENTITY_TYPE_LIST` (`0x0139`). The entity types the caller can use,
/// each with the numeric id the rest of this API takes.
///
/// Every other entity op identifies a type by `entity_type_id`, a u32 the
/// registry assigns. Nothing else reports it: a schema document names its
/// types without ids, and a type the extractor coined is not in any
/// document at all. A caller who read `acme:Device` off a recalled memory
/// had no way to turn that name into the number `ENTITY_CREATE` and
/// `ENTITY_LIST` demand, short of guessing integers.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityTypeListRequest {
    /// Effective identity this listing runs as. `None` means the
    /// connection's own key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<crate::ActAs>,
}

/// One row in [`EntityTypeListResponseFrame`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityTypeListItem {
    /// What every other entity op means by `entity_type_id`.
    pub entity_type_id: u32,
    /// `<namespace>:<Name>` — `brain:Person` for a built-in, the caller's
    /// own namespace for a type they declared or the extractor coined.
    pub type_qname: String,
    /// False when the type was coined from a write rather than declared in
    /// a schema document. Both are usable; only a declared type survives a
    /// schema replace.
    pub declared: bool,
    pub created_at_unix_nanos: u64,
}

/// `ENTITY_TYPE_LIST_RESP` (`0x01B9`). Single-frame snapshot: the registry
/// holds the built-ins plus whatever one tenant has declared or coined,
/// which is bounded by a domain rather than by corpus size.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityTypeListResponseFrame {
    pub items: Vec<EntityTypeListItem>,
    pub total: u32,
}
