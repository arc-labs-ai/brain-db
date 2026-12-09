//! Entity wire-op handlers — `ENTITY_CREATE` / `_GET` / `_UPDATE` /
//! `_RENAME` / `_MERGE` / `_UNMERGE` / `_TOMBSTONE` / `_LIST` /
//! `_RESOLVE` / `ENTITY_TYPE_LIST`.
//!
//! A write handler validates the request, pre-allocates the ids its
//! phase carries, builds a `Write` and submits it through the unified
//! writer, then emits the matching typed-graph subscription event once
//! the commit lands. `ENTITY_CREATE` and the resolver's create
//! fallback additionally embed the canonical name into the per-shard
//! entity vector index, best-effort, so tier-3 resolution reaches the
//! new entity without waiting for a rebuild.
//!
//! A read handler (GET / LIST / RESOLVE / ENTITY_TYPE_LIST) opens an
//! rtxn and reads; it emits nothing.
//!
//! `EntityOpError` maps onto `OpError`'s error codes through the
//! `From<EntityOpError>` impl.

use crate::clock::now_unix_nanos;
use redb::ReadableTable;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use brain_core::{Entity, EntityAttributes, EntityId, EntityTypeId, RequestId};
use brain_index::EntityVectorIndex;
use brain_metadata::entity::duplicates::merge_proposal_counterparts;
use brain_metadata::entity::merge::MergeActor;
use brain_metadata::entity::ops::{
    entity_answers_to, entity_get, entity_get_resolved_with_chain, entity_identity_get,
    entity_list_by_type_page, entity_lookup_by_alias, entity_lookup_by_name_tag,
    entity_spelling_count, resolve_survivor, EntityListFilter, EntityOpError, MAX_ENTITY_MENTIONS,
};
use brain_metadata::entity::trigram::{
    candidates_for_query, extract_trigrams, jaccard, trigrams_of_entity,
};
use brain_metadata::tables::entity_mention::{EntityKeys, SubjectId};
use brain_planner::executor::writer::WriteRefusal;
use brain_planner::WriterError;
use brain_protocol::envelope::response::EventType;
use brain_protocol::{
    EntityCreateRequest, EntityCreateResponse, EntityCreatedEvent, EntityGetRequest,
    EntityGetResponse, EntityListItem, EntityListRequest, EntityListResponseFrame,
    EntityMergeRequest, EntityMergeResponse, EntityMergedEvent, EntityRenameRequest,
    EntityRenameResponse, EntityRenamedEvent, EntityResolveRequest, EntityResolveResponse,
    EntityTombstoneRequest, EntityTombstoneResponse, EntityTombstonedEvent, EntityTypeListItem,
    EntityTypeListRequest, EntityTypeListResponseFrame, EntityUnmergeRequest,
    EntityUnmergeResponse, EntityUnmergedEvent, EntityUpdateRequest, EntityUpdateResponse,
    EntityUpdatedEvent, EntityView, GraphEventPayload, ResolutionOutcomeWire, WireUuid,
    MAX_DUPLICATE_CANDIDATES,
};

use crate::context::OpsContext;
use crate::dispatch::RequestCaller;
use crate::error::OpError;
use crate::handlers::cursor::{self, PageBudget};
use crate::handlers::events::emit_graph_event;
use crate::handlers::limits::{
    check_byte_len, ENTITY_NAME_MAX_BYTES, NAME_PREFIX_MAX_BYTES, REASON_MESSAGE_MAX_BYTES,
    RESOLUTION_CONTEXT_MAX_BYTES,
};
use crate::handlers::writer_handle::real_writer_handle;
use crate::write::{Phase, PhaseAck, TombstoneTarget, Write, WriteId};

// Default grace window for ENTITY_MERGE — 7 days.
const DEFAULT_MERGE_GRACE_SECS: u64 = 7 * 24 * 60 * 60;

/// Resolver tier-3 (embedding) tunables: search the entity HNSW for the top-5
/// nearest and resolve to a unique candidate whose cosine clears 0.78.
const EMBEDDING_TOP_K: usize = 5;
const EMBEDDING_THRESHOLD: f32 = 0.78;
/// The nearest entity vectors one tier-3 resolve reads: four per answer
/// slot, so hits outside the scope, the type hint or the name band still
/// leave room for in-band ones. Hits beyond this many are not read.
pub const ENTITY_RESOLVE_VECTOR_HITS: usize = EMBEDDING_TOP_K * 4;
/// Maximum number of resolution context characters consumed by tier-3 embedding.
const RESOLUTION_CONTEXT_EMBED_CHARS: usize = 100;

/// Lexical corroboration floor for a tier-3 embedding hit. Raw name embeddings
/// are noisy — two unrelated short names ("Zelda", "Alice") sit close enough in
/// the embedding space to clear the cosine floor, which would silently alias distinct
/// entities. Neither signal alone is trusted: an embedding hit only resolves if
/// the candidate also shares this much trigram-Jaccard with the matched entity's
/// name/aliases. That admits misspellings and variants (moderate overlap on both
/// axes) while rejecting semantically-near-but-lexically-disjoint names (which
/// score ~0 here and fall through to NotFound / create-fallback). The floor sits
/// well below tier-2's standalone 0.85 bar because it is corroboration, not a
/// standalone match.
const EMBEDDING_LEXICAL_CORROBORATION: f32 = 0.3;

/// Whether `id`'s primary row belongs to the caller's `(namespace,
/// space)` scope, read in its own transaction of the namespace store.
fn entity_id_in_caller_scope(ctx: &OpsContext, id: EntityId) -> bool {
    let Ok(rtxn) = ctx
        .executor
        .tenant_store()
        .and_then(|store| store.read_txn().map_err(Into::into))
    else {
        return false;
    };
    entity_id_in_scope(
        &rtxn,
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space),
        id,
    )
}

/// Whether `id`'s primary row belongs to `scope`. The brain-core [`Entity`]
/// returned by `entity_get` drops the scope (brain-core has no slot for it),
/// so the tenant wall is enforced here by re-reading the row's
/// `namespace_id` / `space_id_bytes` from [`ENTITIES_TABLE`]. Returns `false`
/// (deny) on a missing row or any read error — fail-closed.
fn entity_id_in_scope(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    id: EntityId,
) -> bool {
    use brain_metadata::tables::entity::{EntityMetadata, ENTITIES_TABLE};
    let Ok(t) = rtxn.open_table(ENTITIES_TABLE) else {
        return false;
    };
    let row: Option<EntityMetadata> = t.get(&id.to_bytes()).ok().flatten().map(|g| g.value());
    row.is_some_and(|m| {
        m.namespace_id == scope.namespace_id && m.space_id_bytes == scope.space_id_bytes
    })
}

/// Read an entity's `(namespace_id, space_id_bytes, entity_type_id)` in a
/// single lookup against a caller-provided read txn. Used by the resolver's
/// tier-3 scope+type filter so it can screen many HNSW hits under one txn
/// (rather than opening one per hit). Returns `None` on a missing row or read
/// error — the caller treats that as fail-closed and drops the candidate.
fn entity_scope_and_type(
    rtxn: &redb::ReadTransaction,
    id: EntityId,
) -> Option<(u32, [u8; 16], u32)> {
    use brain_metadata::tables::entity::{EntityMetadata, ENTITIES_TABLE};
    let t = rtxn.open_table(ENTITIES_TABLE).ok()?;
    let m: EntityMetadata = t.get(&id.to_bytes()).ok().flatten().map(|g| g.value())?;
    Some((m.namespace_id, m.space_id_bytes, m.entity_type_id))
}

/// The subject this request's entity mentions belong to (§3c).
///
/// Every spelling of an entity's name is sealed under one subject's data
/// key, so an entity write names a subject or it does not happen. A request
/// whose `act_as` selector named no end user is refused here rather than
/// having its mention filed under the delegating credential, which would put
/// every end user's names on one identity and out of reach of any one
/// erasure.
/// The subject an entity this request creates is named under.
///
/// **A write into the reserved knowledge space names NO subject, whoever
/// sent it.** The name is true for the whole tenant and has no
/// contributing end user, so the mention seals under the space-level
/// payload key and no subject erasure reaches it. Naming the writing
/// credential's own subject there would let one end user's erasure strip
/// the name off an entity every space in the namespace reads, and mark it
/// orphaned.
///
/// Everywhere else a subject is required: an entity name is stored per
/// subject, and a request that names no end user has nothing to store it
/// under.
fn mention_subject(ctx: &OpsContext) -> Result<Option<SubjectId>, OpError> {
    if ctx.writes_to_knowledge_space() {
        return Ok(None);
    }
    ctx.caller_subject.map(Some).ok_or_else(|| {
        OpError::InvalidRequest(
            "this write names no subject: an entity name is stored per subject, \
             and this request named no end user to store it under"
                .into(),
        )
    })
}

fn require_entity_type(ctx: &OpsContext, entity_type: EntityTypeId) -> Result<(), OpError> {
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    if !brain_metadata::entity_type_exists_rtxn(&rtxn, entity_type)
        .map_err(|e| OpError::Internal(format!("entity_type_exists: {e}")))?
    {
        return Err(OpError::Refused(WriteRefusal::EntityTypeMismatch(format!(
            "unknown entity_type_id {}",
            entity_type.raw()
        ))));
    }
    Ok(())
}

/// The request-shape checks of an ENTITY_CREATE, made before any store is
/// read: a non-empty canonical name within its byte cap and an attribute
/// blob within its byte cap. The aliases are bounded by the space-derived
/// entity they become (`brain_metadata::space_derivation::DerivedEntity::with_aliases`).
///
/// # Errors
/// `InvalidRequest` or `InvalidField` naming the offending field.
pub fn validate_entity_create_request(req: &EntityCreateRequest) -> Result<(), OpError> {
    check_entity_name("canonical_name", &req.canonical_name)?;
    check_byte_len(
        "attributes_blob",
        req.attributes_blob.len(),
        EntityAttributes::MAX_BYTES,
    )
}

/// An update records exactly one spelling, so a list of alternate names
/// submitted alongside it is refused rather than dropped.
fn validate_entity_update_request(req: &EntityUpdateRequest) -> Result<(), OpError> {
    check_entity_name("canonical_name", &req.canonical_name)?;
    if !req.aliases.is_empty() {
        return Err(OpError::InvalidRequest(
            "aliases must be empty: each spelling of a name is its own write, \
             so send one ENTITY_UPDATE per alternate name"
                .into(),
        ));
    }
    check_byte_len(
        "attributes_blob",
        req.attributes_blob.len(),
        EntityAttributes::MAX_BYTES,
    )
}

fn check_entity_name(field: &str, value: &str) -> Result<(), OpError> {
    if value.trim().is_empty() {
        return Err(OpError::InvalidRequest(format!(
            "{field} must be non-empty"
        )));
    }
    check_byte_len(field, value.len(), ENTITY_NAME_MAX_BYTES)
}

fn refuse_new_spelling_at_cap(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
    field: &str,
    spelling: &str,
) -> Result<(), OpError> {
    if entity_answers_to(rtxn, keys, id, spelling).map_err(OpError::from)? {
        return Ok(());
    }
    if entity_spelling_count(rtxn, id).map_err(OpError::from)? >= MAX_ENTITY_MENTIONS {
        return Err(OpError::InvalidField {
            field: field.into(),
            expected: None,
            actual: None,
            reason: crate::error::mention_cap_reason(MAX_ENTITY_MENTIONS),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ENTITY_CREATE
// ---------------------------------------------------------------------------

pub async fn handle_entity_create(
    req: EntityCreateRequest,
    ctx: &OpsContext,
) -> Result<EntityCreateResponse, OpError> {
    validate_entity_create_request(&req)?;

    let entity_type = EntityTypeId(req.entity_type_id);
    require_entity_type(ctx, entity_type)?;
    let now = now_unix_nanos();
    // Pre-allocate the id here so the request hash + cached replay both
    // see the same value across retries. (Replays still hit the writer's
    // idempotency cache and recover the *original* id via the ack — see
    // `match ack.single_phase()` below.)
    let id = EntityId::new();
    let attributes = EntityAttributes::from(req.attributes_blob.clone());
    let subject = mention_subject(ctx)?;

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_entity_create_request(&req);

    let phase = Phase::UpsertEntity {
        id,
        ty: entity_type,
        subject,
        session: brain_core::SessionId::from(req.session_id),
        canonical: req.canonical_name.clone(),
        attributes,
        created_at_unix_nanos: now,
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer.submit(write).await.map_err(map_writer_err)?;
    let created_id = match ack.single_phase() {
        PhaseAck::UpsertedEntity(eid) => *eid,
        other => {
            return Err(OpError::PermanentFault(format!(
                "unexpected phase ack for ENTITY_CREATE: {other:?}"
            )));
        }
    };

    // Embed + index the new entity so tier-3 resolution can find it without
    // waiting for a rebuild (best-effort; the entity is already durable).
    index_entity_embedding(ctx, created_id, &req.canonical_name).await;

    // Emit ENTITY_CREATED event post-commit.
    emit_graph_event(
        ctx,
        EventType::EntityCreated,
        GraphEventPayload::EntityCreated(EntityCreatedEvent {
            entity_id: created_id.to_bytes(),
            entity_type_id: req.entity_type_id,
            canonical_name: req.canonical_name,
        }),
        now,
    )
    .await;

    Ok(EntityCreateResponse {
        entity_id: created_id.to_bytes(),
    })
}

// ---------------------------------------------------------------------------
// ENTITY_GET
// ---------------------------------------------------------------------------

pub async fn handle_entity_get(
    req: EntityGetRequest,
    ctx: &OpsContext,
) -> Result<EntityGetResponse, OpError> {
    let store = ctx.executor.tenant_store()?;
    let keys = store.entity_keys()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    let scope =
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    entity_get_in(&rtxn, scope, keys, req)
}

/// ENTITY_GET of one store's read transaction, walled to `scope`.
///
/// A merged entity's id answers with the surviving entity (multi-hop chains
/// collapsed), plus the redirect hops walked to reach it. The name comes from
/// the surviving entity's earliest readable mention; an entity with none is
/// returned unnamed. The surviving entity's merge proposals answer as
/// `duplicate_candidates` ([`duplicate_candidates_of`]).
///
/// # Errors
/// NotFound for an absent id and for an id whose row belongs to another
/// `(namespace, space)`: the caller cannot tell the two apart.
pub fn entity_get_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: EntityGetRequest,
) -> Result<EntityGetResponse, OpError> {
    let id = EntityId::from(req.entity_id);
    let not_found = || OpError::NotFound {
        what: "entity",
        detail: format!("{id:?}"),
    };
    let (entity, chain) = entity_get_resolved_with_chain(rtxn, keys, id)
        .map_err(OpError::from)?
        .ok_or_else(not_found)?;
    if !entity_id_in_scope(rtxn, scope, id) {
        return Err(not_found());
    }
    let duplicate_candidates = duplicate_candidates_of(rtxn, scope, entity.id)?;
    Ok(EntityGetResponse {
        entity: entity_to_view(&entity),
        resolved_from: chain.into_iter().map(|e| e.to_bytes()).collect(),
        duplicate_candidates,
    })
}

/// The entities a merge proposal pairs with `entity`, on either side, that
/// are live and in `scope`; at most [`MAX_DUPLICATE_CANDIDATES`]. Reads at
/// most that many proposal rows per side and one identity row per id,
/// whatever the size of the space.
fn duplicate_candidates_of(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    entity: EntityId,
) -> Result<Vec<WireUuid>, OpError> {
    let paired = merge_proposal_counterparts(rtxn, entity, MAX_DUPLICATE_CANDIDATES)
        .map_err(|e| OpError::Internal(format!("merge proposals: {e}")))?;
    let mut out = Vec::with_capacity(paired.len());
    for id in paired {
        if id == entity {
            continue;
        }
        let Some(row) = entity_identity_get(rtxn, id)? else {
            continue;
        };
        if row.scope() == scope && row.merged_into().is_none() && !row.is_tombstoned() {
            out.push(id.to_bytes());
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// ENTITY_UPDATE
// ---------------------------------------------------------------------------

pub async fn handle_entity_update(
    req: EntityUpdateRequest,
    ctx: &OpsContext,
) -> Result<EntityUpdateResponse, OpError> {
    validate_entity_update_request(&req)?;
    let id = EntityId::from(req.entity_id);
    let now = now_unix_nanos();

    // Tenant wall (early): a foreign / absent id reads as NotFound before
    // the write is built. The apply-layer wall re-checks atomically.
    if !entity_id_in_caller_scope(ctx, id) {
        return Err(OpError::NotFound {
            what: "entity",
            detail: format!("{id:?}"),
        });
    }

    {
        let store = ctx.executor.tenant_store()?;
        let keys = store.entity_keys()?;
        let rtxn = store
            .read_txn()
            .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
        refuse_new_spelling_at_cap(&rtxn, keys, id, "canonical_name", &req.canonical_name)?;
    }

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_entity_update_request(&req, id);

    let phase = Phase::UpdateEntity {
        id,
        subject: mention_subject(ctx)?,
        // `ENTITY_UPDATE` carries no session: an entity's identity is
        // session-agnostic, and the mention's session column is provenance
        // only. A directly-asserted name belongs to no conversation.
        session: brain_core::SessionId::DEFAULT,
        spelling: req.canonical_name.clone(),
        attributes_blob: req.attributes_blob.clone(),
        at_unix_nanos: now,
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer.submit(write).await.map_err(map_writer_err)?;
    let after = match ack.single_phase() {
        PhaseAck::EntityUpdated { snapshot, .. } => (**snapshot).clone(),
        other => {
            return Err(OpError::PermanentFault(format!(
                "unexpected phase ack for ENTITY_UPDATE: {other:?}"
            )));
        }
    };

    emit_graph_event(
        ctx,
        EventType::EntityUpdated,
        GraphEventPayload::EntityUpdated(EntityUpdatedEvent {
            entity_id: id.to_bytes(),
            entity_type_id: after.entity_type.raw(),
            canonical_name: after.canonical_name.clone(),
            embedding_version_changed: after.embedding_version > 0,
        }),
        now,
    )
    .await;

    Ok(EntityUpdateResponse {
        entity: entity_to_view(&after),
    })
}

// ---------------------------------------------------------------------------
// ENTITY_RENAME
// ---------------------------------------------------------------------------

pub async fn handle_entity_rename(
    req: EntityRenameRequest,
    ctx: &OpsContext,
) -> Result<EntityRenameResponse, OpError> {
    check_entity_name("new_canonical_name", &req.new_canonical_name)?;
    // `move_to_alias = false` would mean "discard old name, no alias
    // trail". The metadata rename helper always appends to aliases;
    // reject the no-trail mode until the policy is explicit.
    if !req.move_to_alias {
        return Err(OpError::InvalidRequest(
            "rename with move_to_alias=false is not yet supported".into(),
        ));
    }
    let id = EntityId::from(req.entity_id);
    let now = now_unix_nanos();

    // Tenant wall (early): a foreign / absent id reads as NotFound before
    // the write is built. The apply-layer wall re-checks atomically.
    if !entity_id_in_caller_scope(ctx, id) {
        return Err(OpError::NotFound {
            what: "entity",
            detail: format!("{id:?}"),
        });
    }

    {
        let store = ctx.executor.tenant_store()?;
        let keys = store.entity_keys()?;
        let rtxn = store
            .read_txn()
            .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
        refuse_new_spelling_at_cap(
            &rtxn,
            keys,
            id,
            "new_canonical_name",
            &req.new_canonical_name,
        )?;
    }

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_entity_rename_request(&req, id);

    let phase = Phase::RenameEntity {
        id,
        subject: mention_subject(ctx)?,
        session: brain_core::SessionId::DEFAULT,
        new_spelling: req.new_canonical_name.clone(),
        at_unix_nanos: now,
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer.submit(write).await.map_err(map_writer_err)?;
    let (rendered_before, after) = match ack.single_phase() {
        PhaseAck::EntityRenamed {
            old_canonical_name,
            snapshot,
            ..
        } => (old_canonical_name.clone(), (**snapshot).clone()),
        other => {
            return Err(OpError::PermanentFault(format!(
                "unexpected phase ack for ENTITY_RENAME: {other:?}"
            )));
        }
    };

    emit_graph_event(
        ctx,
        EventType::EntityRenamed,
        GraphEventPayload::EntityRenamed(entity_renamed_event(
            id,
            rendered_before,
            after.canonical_name.clone(),
            req.move_to_alias,
        )),
        now,
    )
    .await;

    // The response reports the name a read renders: the entity's earliest
    // surviving mention (§6b). A rename promotes `new_canonical_name` to the
    // entity's identity tag — what resolution and the per-type uniqueness
    // constraint key on — and records it as one more mention, so the promoted
    // spelling reaches the caller among `aliases` and never as
    // `canonical_name`. No field on this response names which spelling holds
    // the identity tag.
    Ok(EntityRenameResponse {
        entity: entity_to_view(&after),
    })
}

/// The event an `ENTITY_RENAME` publishes.
///
/// Both names are names a read renders: the entity's earliest surviving
/// mention before the write, and after it. A rename promotes a spelling to the
/// entity's identity tag and demotes the displaced tag to an alias tag; it
/// does not change which mention is earliest, so the two names differ only
/// when the rename's own mention becomes the earliest surviving one — an
/// entity that rendered unnamed, or one whose earlier mentions are gone.
///
/// The promoted spelling is not reported here. No read renders it as a
/// canonical name, so a subscriber that treated it as one would display a name
/// the engine never returns.
///
/// `None` on either side is an unnamed render, passed through as such.
fn entity_renamed_event(
    entity_id: EntityId,
    rendered_before: Option<String>,
    rendered_after: Option<String>,
    old_moved_to_alias: bool,
) -> EntityRenamedEvent {
    EntityRenamedEvent {
        entity_id: entity_id.to_bytes(),
        old_canonical_name: rendered_before,
        new_canonical_name: rendered_after,
        old_moved_to_alias,
    }
}

#[cfg(test)]
mod rename_event_tests {
    use super::entity_renamed_event;
    use brain_core::EntityId;

    /// The event's new name comes from the post-write snapshot, not from the
    /// request: the promoted spelling never appears as a canonical name.
    #[test]
    fn the_rename_event_reports_the_rendered_name_not_the_promoted_spelling() {
        let id = EntityId::from([3u8; 16]);
        let promoted = "Alice Cooper";
        // The earliest surviving mention still says "Alice", so that is what
        // a read renders before and after the rename.
        let rendered = "Alice";
        let event = entity_renamed_event(id, Some(rendered.into()), Some(rendered.into()), true);
        assert_eq!(event.entity_id, id.to_bytes());
        assert_eq!(event.old_canonical_name.as_deref(), Some(rendered));
        assert_eq!(
            event.new_canonical_name.as_deref(),
            Some(rendered),
            "the event reports what a read renders, which the rename left alone",
        );
        assert_ne!(
            event.new_canonical_name.as_deref(),
            Some(promoted),
            "the promoted spelling is not a canonical name: no read renders it",
        );
    }

    /// When the rename's own mention becomes the earliest surviving one the
    /// rendered name does move, and the event reports the move.
    #[test]
    fn a_rename_that_moves_the_rendered_name_reports_both_names() {
        let id = EntityId::from([4u8; 16]);
        // No earlier mention is readable, so the entity rendered unnamed.
        let event = entity_renamed_event(id, None, Some("Alice Cooper".into()), true);
        assert_eq!(
            event.old_canonical_name, None,
            "an unnamed render is reported absent, not as an empty name",
        );
        assert_eq!(
            event.new_canonical_name.as_deref(),
            Some("Alice Cooper"),
            "the rename's mention is now the earliest surviving one, so a read \
             renders it",
        );
    }
}

// ---------------------------------------------------------------------------
// ENTITY_MERGE
// ---------------------------------------------------------------------------

pub async fn handle_entity_merge(
    req: EntityMergeRequest,
    ctx: &OpsContext,
) -> Result<EntityMergeResponse, OpError> {
    check_byte_len("reason", req.reason.len(), REASON_MESSAGE_MAX_BYTES)?;
    if !(0.0..=1.0).contains(&req.confidence) {
        return Err(OpError::InvalidField {
            field: "confidence".into(),
            expected: Some("0..=1".into()),
            actual: Some(req.confidence.to_string()),
            reason: "confidence must be a finite number in [0, 1]".into(),
        });
    }
    let survivor = EntityId::from(req.survivor);
    let merged = EntityId::from(req.merged);
    let now = now_unix_nanos();

    // Tenant wall (early): the caller must own both endpoints. A foreign /
    // absent endpoint reads as NotFound before the write is built. The
    // apply-layer wall re-checks both atomically.
    if !entity_id_in_caller_scope(ctx, survivor) || !entity_id_in_caller_scope(ctx, merged) {
        return Err(OpError::NotFound {
            what: "entity",
            detail: format!("survivor={survivor:?} merged={merged:?}"),
        });
    }

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_entity_merge_request(&req);
    // Wire-initiated merges always carry the caller's space_id (operator
    // merge). The `System` actor is reserved for resolver / background
    // workers.
    let actor = MergeActor::Space(ctx.executor.caller_space.into());

    let phase = Phase::MergeEntities {
        source: merged,
        target: survivor,
        retain_aliases: true,
        retain_attributes: true,
        at_unix_nanos: now,
        confidence: req.confidence,
        reason: req.reason.clone(),
        actor,
        grace_seconds: DEFAULT_MERGE_GRACE_SECS,
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer.submit(write).await.map_err(map_writer_err)?;
    let (audit_id, statements_rerouted, relations_rerouted) = match ack.single_phase() {
        PhaseAck::EntityMerged {
            audit_id,
            statements_rerouted,
            relations_rerouted,
            ..
        } => (*audit_id, *statements_rerouted, *relations_rerouted),
        other => {
            return Err(OpError::PermanentFault(format!(
                "unexpected phase ack for ENTITY_MERGE: {other:?}"
            )));
        }
    };

    // Emit ENTITY_MERGED event.
    emit_graph_event(
        ctx,
        EventType::EntityMerged,
        GraphEventPayload::EntityMerged(EntityMergedEvent {
            survivor: req.survivor,
            merged: req.merged,
            audit_id: audit_id.to_bytes(),
            confidence: req.confidence,
            statements_rerouted,
            relations_rerouted,
        }),
        now,
    )
    .await;

    Ok(EntityMergeResponse {
        audit_id: audit_id.to_bytes(),
        grace_period_seconds: DEFAULT_MERGE_GRACE_SECS,
    })
}

// ---------------------------------------------------------------------------
// ENTITY_UNMERGE
// ---------------------------------------------------------------------------

pub async fn handle_entity_unmerge(
    req: EntityUnmergeRequest,
    ctx: &OpsContext,
) -> Result<EntityUnmergeResponse, OpError> {
    let merged = EntityId::from(req.merged_entity);
    let now = now_unix_nanos();

    // Tenant wall (early): a foreign / absent id reads as NotFound before
    // the write is built. The apply-layer wall re-checks atomically.
    if !entity_id_in_caller_scope(ctx, merged) {
        return Err(OpError::NotFound {
            what: "entity",
            detail: format!("{merged:?}"),
        });
    }

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_entity_unmerge_request(&req, merged);

    // Operator-initiated unmerges attribute to the caller's space —
    // mirrors handle_entity_merge. `System` is reserved for resolver /
    // background workers that auto-unmerge after a heuristic.
    let phase = Phase::UnmergeEntities {
        merged,
        actor: MergeActor::Space(ctx.executor.caller_space.into()),
        at_unix_nanos: now,
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer.submit(write).await.map_err(map_writer_err)?;
    let survivor = match ack.single_phase() {
        PhaseAck::EntitiesUnmerged { survivor, .. } => *survivor,
        other => {
            return Err(OpError::PermanentFault(format!(
                "unexpected phase ack for ENTITY_UNMERGE: {other:?}"
            )));
        }
    };

    // audit_id is not returned by the metadata unmerge helper today;
    // emit [0;16] as the sentinel until that API surfaces it.
    emit_graph_event(
        ctx,
        EventType::EntityUnmerged,
        GraphEventPayload::EntityUnmerged(EntityUnmergedEvent {
            restored_entity_id: merged.to_bytes(),
            from_survivor: survivor.to_bytes(),
            audit_id: [0; 16],
        }),
        now,
    )
    .await;

    Ok(EntityUnmergeResponse {
        restored_entity_id: merged.to_bytes(),
    })
}

// ---------------------------------------------------------------------------
// ENTITY_TOMBSTONE
// ---------------------------------------------------------------------------

pub async fn handle_entity_tombstone(
    req: EntityTombstoneRequest,
    ctx: &OpsContext,
) -> Result<EntityTombstoneResponse, OpError> {
    check_byte_len("reason", req.reason.len(), REASON_MESSAGE_MAX_BYTES)?;
    let id = EntityId::from(req.entity_id);
    let now = now_unix_nanos();

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_entity_tombstone_request(&req, id);

    // Pre-check existence AND ownership so we return NotFound at the
    // handler edge before the writer accepts a phase whose apply would
    // surface the same error. Scope-aware: an entity owned by another
    // tenant is indistinguishable from a missing one (no existence leak).
    // The apply-layer wall re-checks atomically.
    if !entity_id_in_caller_scope(ctx, id) {
        return Err(OpError::NotFound {
            what: "entity",
            detail: format!("{id:?}"),
        });
    }

    let phase = Phase::Tombstone {
        target: TombstoneTarget::Entity(id),
        // Reason byte mirrors the substrate FORGET / Tombstone-Memory
        // path: 1 = ClientRequest. The full reason string lives only
        // on the subscribe event payload below.
        reason: 1,
        at_unix_nanos: now,
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer.submit(write).await.map_err(map_writer_err)?;
    // Pull the tombstone timestamp from the ack so idempotency replays
    // surface the originally-stored value rather than today's clock.
    let tombstoned_at_unix_nanos = match ack.single_phase() {
        PhaseAck::Tombstoned {
            tombstoned_at_unix_nanos,
            ..
        } => *tombstoned_at_unix_nanos,
        other => {
            return Err(OpError::PermanentFault(format!(
                "unexpected phase ack for ENTITY_TOMBSTONE: {other:?}"
            )));
        }
    };

    emit_graph_event(
        ctx,
        EventType::EntityTombstoned,
        GraphEventPayload::EntityTombstoned(EntityTombstonedEvent {
            entity_id: id.to_bytes(),
            reason: req.reason,
        }),
        now,
    )
    .await;

    Ok(EntityTombstoneResponse {
        tombstoned_at_unix_nanos,
    })
}

/// BLAKE3 over the canonical entity-tombstone request fields. Excludes
/// `request_id` (it's the cache key). The reason string is folded in
/// so two tombstones with different reasons on the same entity_id
/// reuse-attempt counts as a conflict, matching the substrate
/// idempotency model in.
fn hash_entity_tombstone_request(req: &EntityTombstoneRequest, id: EntityId) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"entity_tombstone:");
    h.update(&id.to_bytes());
    h.update(b"\0");
    h.update(req.reason.as_bytes());
    *h.finalize().as_bytes()
}

/// BLAKE3 over the canonical ENTITY_CREATE request fields. Excludes
/// `request_id` (cache key). Aliases hash in order — a reordering
/// counts as a different request, matching the substrate idempotency
/// model in.
fn hash_entity_create_request(req: &EntityCreateRequest) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"entity_create:");
    h.update(&req.entity_type_id.to_le_bytes());
    h.update(b"\0");
    h.update(req.canonical_name.as_bytes());
    h.update(b"\0");
    for alias in &req.aliases {
        h.update(alias.as_bytes());
        h.update(b"\0");
    }
    h.update(b"\0");
    h.update(&req.attributes_blob);
    h.update(b"\0");
    h.update(&req.session_id.to_le_bytes());
    *h.finalize().as_bytes()
}

/// BLAKE3 over the canonical ENTITY_MERGE request fields. Excludes
/// `request_id` (cache key). The reason string is folded in so a
/// retry with a changed reason on the same survivor/merged pair
/// counts as a Conflict rather than a silent replay.
fn hash_entity_merge_request(req: &EntityMergeRequest) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"entity_merge:");
    h.update(&req.survivor);
    h.update(b"\0");
    h.update(&req.merged);
    h.update(b"\0");
    h.update(&req.confidence.to_le_bytes());
    h.update(b"\0");
    h.update(req.reason.as_bytes());
    *h.finalize().as_bytes()
}

/// BLAKE3 over the canonical ENTITY_UPDATE request fields. Excludes
/// `request_id` (cache key). Aliases hash in order — reordering is a
/// distinct request.
fn hash_entity_update_request(req: &EntityUpdateRequest, id: EntityId) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"entity_update:");
    h.update(&id.to_bytes());
    h.update(b"\0");
    h.update(req.canonical_name.as_bytes());
    h.update(b"\0");
    for alias in &req.aliases {
        h.update(alias.as_bytes());
        h.update(b"\0");
    }
    h.update(b"\0");
    h.update(&req.attributes_blob);
    *h.finalize().as_bytes()
}

/// BLAKE3 over the canonical ENTITY_RENAME request fields. Excludes
/// `request_id` (cache key). `move_to_alias` folds in so toggling it
/// across retries is a Conflict.
fn hash_entity_rename_request(req: &EntityRenameRequest, id: EntityId) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"entity_rename:");
    h.update(&id.to_bytes());
    h.update(b"\0");
    h.update(req.new_canonical_name.as_bytes());
    h.update(b"\0");
    h.update(&[u8::from(req.move_to_alias)]);
    *h.finalize().as_bytes()
}

/// BLAKE3 over the canonical ENTITY_UNMERGE request fields. Excludes
/// `request_id` (cache key).
fn hash_entity_unmerge_request(_req: &EntityUnmergeRequest, merged: EntityId) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"entity_unmerge:");
    h.update(&merged.to_bytes());
    *h.finalize().as_bytes()
}

/// Project a writer fault into the wire error taxonomy. The writer's own
/// variants already carry the classification, so this forwards them intact.
fn map_writer_err(err: WriterError) -> OpError {
    OpError::ExecError(brain_planner::ExecError::WriterFailed(err))
}

// ---------------------------------------------------------------------------
// ENTITY_LIST (single-frame snapshot — streaming refinement lands later)
// ---------------------------------------------------------------------------

pub async fn handle_entity_list(
    req: EntityListRequest,
    ctx: &OpsContext,
) -> Result<EntityListResponseFrame, OpError> {
    let store = ctx.executor.tenant_store()?;
    let keys = store.entity_keys()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    let scope =
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    entity_list_in(&rtxn, scope, keys, req)
}

/// ENTITY_LIST of one store's read transaction: one keyset page of
/// `scope`'s entities of one type, in ascending id order.
///
/// # Errors
/// InvalidRequest for a name prefix over its cap, a limit outside
/// `1..=1000`, a zero type filter, or a cursor minted for another scope.
pub fn entity_list_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: EntityListRequest,
) -> Result<EntityListResponseFrame, OpError> {
    check_byte_len("name_prefix", req.name_prefix.len(), NAME_PREFIX_MAX_BYTES)?;
    if req.limit == 0 || req.limit > 1000 {
        return Err(OpError::InvalidRequest("limit must be in 1..=1000".into()));
    }
    if req.entity_type_id == 0 {
        return Err(OpError::InvalidRequest(
            "entity_type_id filter is required in v1.0 ENTITY_LIST".into(),
        ));
    }
    let resume_after = cursor::decode_opt(scope, &req.cursor)?;
    let limit = req.limit as usize;
    let type_id = EntityTypeId(req.entity_type_id);
    let filter = EntityListFilter {
        include_tombstoned: req.include_tombstoned,
        include_merged: req.include_merged,
        mention_count_min: req.mention_count_min,
        name_prefix_norm: if req.name_prefix.is_empty() {
            None
        } else {
            Some(brain_metadata::entity::ops::normalize_name(
                &req.name_prefix,
            ))
        },
    };

    // Keyset page directly off the (scope, type) index: the walk applies
    // every wire filter and resumes strictly past the cursor id, so a page
    // costs one page — not the whole (scope, type) bucket re-scanned per
    // request. Ascending EntityId order matches the cursor's resume order.
    let page = entity_list_by_type_page(rtxn, keys, scope, type_id, &filter, resume_after, limit)
        .map_err(OpError::from)?;

    let (rows, byte_cursor) = cursor::paginate_within(
        scope,
        page.rows,
        None,
        PageBudget::for_response(limit),
        |entity| entity.id.to_bytes(),
        entity_list_item_size,
    );
    let next_cursor = if byte_cursor.is_empty() && page.has_more {
        page.last_id
            .map(|id| cursor::encode(scope, id))
            .unwrap_or_default()
    } else {
        byte_cursor
    };

    let items: Vec<EntityListItem> = rows
        .iter()
        .map(|e| EntityListItem {
            entity: entity_to_view(e),
        })
        .collect();
    let cumulative_count = items.len() as u32;
    let frame = EntityListResponseFrame {
        items,
        next_cursor,
        cumulative_count,
        is_final: true,
    };
    Ok(frame)
}

fn entity_list_item_size(entity: &Entity) -> usize {
    const FIXED_BYTES: usize = 512;
    const ALIAS_HEADER_BYTES: usize = 5;
    // EntityView encodes the attribute blob as a CBOR array of integers, up to two bytes per byte.
    FIXED_BYTES
        + entity.canonical_name.as_ref().map_or(0, String::len)
        + entity.normalized_name.as_ref().map_or(0, String::len)
        + entity
            .aliases
            .iter()
            .map(|alias| ALIAS_HEADER_BYTES + alias.len())
            .sum::<usize>()
        + 2 * entity.attributes.as_bytes().len()
}

// ---------------------------------------------------------------------------
// ENTITY_RESOLVE — tiers 1 (exact/alias), 2 (trigram fuzzy), 3 (embedding
// HNSW tie-break), and 5 (create fallback under allow_create). Tier 4 (LLM
// disambiguation) is the extraction resolver's, not this wire path's.
// ---------------------------------------------------------------------------
//
// Wire ENTITY_RESOLVE returns the wire outcome surface (Resolved | Ambiguous |
// Created | NotFound). It is read-only except tier 5, which mints a new entity
// via a Phase::UpsertEntity write when allow_create is set and no tier matched.
// The extractor pipeline runs its own resolve-or-create primitive
// (resolve_or_create_with_deps) separately.

fn live_resolve_candidate(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<EntityId>, OpError> {
    match resolve_survivor(rtxn, keys, id) {
        Ok(survivor) => Ok(Some(survivor)),
        Err(EntityOpError::NotFound(_) | EntityOpError::Tombstoned(_)) => Ok(None),
        Err(error) => Err(OpError::from(error)),
    }
}

fn distinct_survivors(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    candidates: Vec<EntityId>,
) -> Result<Vec<EntityId>, OpError> {
    let mut seen = HashSet::new();
    let mut survivors = Vec::new();
    for id in candidates {
        if let Some(survivor) = live_resolve_candidate(rtxn, keys, id)? {
            if seen.insert(survivor) {
                survivors.push(survivor);
            }
        }
    }
    Ok(survivors)
}

pub async fn handle_entity_resolve(
    req: EntityResolveRequest,
    ctx: &OpsContext,
) -> Result<EntityResolveResponse, OpError> {
    validate_entity_resolve_request(&req)?;
    let scope =
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    let lexical = {
        let store = ctx.executor.tenant_store()?;
        let keys = store.entity_keys()?;
        let rtxn = store
            .read_txn()
            .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
        resolve_by_name(&rtxn, scope, keys, &req)?
    };
    if let Some(response) = lexical {
        return Ok(response);
    }
    let type_id = EntityTypeId(req.entity_type_hint);

    if req.allow_create {
        require_entity_type(ctx, type_id)?;
    }

    // No match at tiers 1+2. Tier 3 (embedding HNSW tie-break) resolves when
    // the candidate embedding lands a unique entity above threshold; multiple
    // in-band hits are Ambiguous. Skipped when no entity vector index is wired
    // (tests) — then we fall straight through to the create fallback.
    if let Some(index) = ctx.entity_vector_index.as_ref() {
        if let Some(resp) = resolve_via_embedding(ctx, &req, index).await? {
            return Ok(resp);
        }
    }

    // Tier 5 — create fallback. Per spec the resolver auto-creates a new entity
    // on a clean no-match and returns `Created`. The wire's `allow_create=false`
    // lets a caller opt out of creation, in which case we report `NotFound`.
    if req.allow_create {
        let created = create_fallback_entity(ctx, &req, type_id).await?;
        return Ok(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Created,
            tier: 5,
            confidence: 1.0,
            resolved_entity: created.to_bytes(),
            candidate_ids: Vec::new(),
            audit_id: [0; 16],
        });
    }
    Ok(resolve_not_found())
}

/// ENTITY_RESOLVE of one store's read transaction, walled to `scope`: the
/// exact tiers (identity tag, then alias) and, under a type hint, the trigram
/// tier. Only live survivors of `scope` are answered; an entity of another
/// `(namespace, space)` is never a candidate.
///
/// A candidate no lexical tier matches answers NotFound. The embedding tier
/// needs the candidate's embedding and the create fallback writes, so
/// neither is reached from here; [`EntityVectorResolve`] continues a
/// type-hinted resolve with the embedding tier.
///
/// # Errors
/// InvalidRequest for an empty or oversized candidate name or an oversized
/// resolution context; Internal for a store read that fails.
pub fn entity_resolve_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: EntityResolveRequest,
) -> Result<EntityResolveResponse, OpError> {
    validate_entity_resolve_request(&req)?;
    Ok(resolve_by_name(rtxn, scope, keys, &req)?.unwrap_or_else(resolve_not_found))
}

/// The embedding tier of one ENTITY_RESOLVE that names an entity type.
///
/// It runs only after the lexical tiers answered NotFound
/// ([`Self::runs_after`]): the caller embeds [`Self::embed_text`], searches
/// the scope's entity vectors of the same embedding model for at most
/// [`ENTITY_RESOLVE_VECTOR_HITS`] nearest, and decides with
/// [`Self::resolve_in`]. A resolve without a type hint is decided by the
/// exact tiers alone and has no embedding tier.
#[derive(Clone, Debug)]
pub struct EntityVectorResolve {
    request: EntityResolveRequest,
}

impl EntityVectorResolve {
    /// The embedding tier of `request`, or `None` when it names no entity
    /// type.
    #[must_use]
    pub fn of(request: EntityResolveRequest) -> Option<Self> {
        (request.entity_type_hint != 0).then_some(Self { request })
    }

    /// Whether `lexical`, the lexical tiers' answer to the same request,
    /// leaves the decision to the embedding tier: only a NotFound does.
    #[must_use]
    pub fn runs_after(&self, lexical: &EntityResolveResponse) -> bool {
        lexical.outcome == ResolutionOutcomeWire::NotFound
    }

    /// The text to embed: the candidate name, then at most the first 100
    /// characters of the resolution context.
    #[must_use]
    pub fn embed_text(&self) -> std::borrow::Cow<'_, str> {
        resolution_embed_text(&self.request)
    }

    /// The embedding tier's answer over `hits`, the `(entity, cosine)`
    /// nearest neighbours of [`Self::embed_text`] among `scope`'s entity
    /// vectors; see [`entity_resolve_by_vector_in`].
    ///
    /// # Errors
    /// As [`entity_resolve_by_vector_in`].
    pub fn resolve_in(
        &self,
        rtxn: &redb::ReadTransaction,
        scope: brain_metadata::RowScope,
        keys: &dyn EntityKeys,
        hits: &[(EntityId, f32)],
    ) -> Result<EntityResolveResponse, OpError> {
        entity_resolve_by_vector_in(rtxn, scope, keys, &self.request, hits)
    }
}

/// Tier 3 of an ENTITY_RESOLVE over one store's read transaction, walled to
/// `scope`, given `hits`: the `(entity, cosine)` nearest neighbours of the
/// request's embedding among stored vectors of the same embedding model.
///
/// The namespace tier-3 rule decides: only the
/// [`ENTITY_RESOLVE_VECTOR_HITS`] highest-scoring hits are read; a hit counts
/// when its cosine is at least 0.78, its entity belongs to `scope`, has the
/// hinted type and a readable name, and that name or an alias shares enough
/// trigrams with the candidate; merged hits count as their survivor. One
/// counted entity is Resolved at tier 3, several (at most five) are
/// Ambiguous, none is NotFound. A request without a type hint is NotFound:
/// the exact tiers alone decide it.
///
/// # Errors
/// InvalidRequest for an empty or oversized candidate name or an oversized
/// resolution context; Internal for a store read that fails.
pub fn entity_resolve_by_vector_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: &EntityResolveRequest,
    hits: &[(EntityId, f32)],
) -> Result<EntityResolveResponse, OpError> {
    validate_entity_resolve_request(req)?;
    if req.entity_type_hint == 0 {
        return Ok(resolve_not_found());
    }
    Ok(resolve_by_vector(rtxn, scope, keys, req, hits)?.unwrap_or_else(resolve_not_found))
}

fn validate_entity_resolve_request(req: &EntityResolveRequest) -> Result<(), OpError> {
    check_byte_len(
        "resolution_context",
        req.resolution_context.len(),
        RESOLUTION_CONTEXT_MAX_BYTES,
    )?;
    if req.candidate_name.trim().is_empty() {
        return Err(OpError::InvalidRequest(
            "candidate_name must be non-empty".into(),
        ));
    }
    check_byte_len(
        "candidate_name",
        req.candidate_name.len(),
        ENTITY_NAME_MAX_BYTES,
    )
}

fn resolve_not_found() -> EntityResolveResponse {
    EntityResolveResponse {
        outcome: ResolutionOutcomeWire::NotFound,
        tier: 0,
        confidence: 0.0,
        resolved_entity: [0; 16],
        candidate_ids: Vec::new(),
        audit_id: [0; 16],
    }
}

/// The lexical tiers. Without a type hint the answer is always decided here;
/// with one, `None` means no exact, alias or trigram candidate matched.
fn resolve_by_name(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: &EntityResolveRequest,
) -> Result<Option<EntityResolveResponse>, OpError> {
    // No type hint → cross-type EXACT resolve across every declared entity
    // type. This is the grounded-read default: a caller asking about "Alice"
    // shouldn't have to know her entity type. One exact hit → resolved;
    // several distinct hits → ambiguous; none → not found. The fuzzy tier
    // (trigram) needs a specific type, so the no-hint path stays exact-only
    // — precise and fast.
    //
    // Aliases count as exact. An alias is a declared alternate name, so
    // matching one is the same kind of statement as matching a canonical
    // name, and the reason a caller is spared the type applies to both: the
    // name they know a thing by may well be the alias. Canonical is tried
    // first and wins outright, so an entity whose CANONICAL name is the cue
    // is never shadowed by another entity that merely lists it as an alias.
    if req.entity_type_hint == 0 {
        let canonical_hits = brain_metadata::entity_resolve_canonical_all_types(
            rtxn,
            keys,
            scope,
            &req.candidate_name,
        )
        .map_err(OpError::from)?;
        let mut ids = distinct_survivors(rtxn, keys, canonical_hits)?;
        if ids.is_empty() {
            let alias_hits = brain_metadata::entity_resolve_alias_all_types(
                rtxn,
                keys,
                scope,
                &req.candidate_name,
            )
            .map_err(OpError::from)?;
            ids = distinct_survivors(rtxn, keys, alias_hits)?;
        }
        return Ok(Some(match ids.as_slice() {
            [id] => EntityResolveResponse {
                outcome: ResolutionOutcomeWire::Resolved,
                tier: 1,
                confidence: 1.0,
                resolved_entity: id.to_bytes(),
                candidate_ids: Vec::new(),
                audit_id: [0; 16],
            },
            [] => resolve_not_found(),
            many => EntityResolveResponse {
                outcome: ResolutionOutcomeWire::Ambiguous,
                tier: 1,
                confidence: 1.0,
                resolved_entity: [0; 16],
                candidate_ids: many.iter().map(|id| id.to_bytes()).collect(),
                audit_id: [0; 16],
            },
        }));
    }
    let type_id = EntityTypeId(req.entity_type_hint);
    let candidate_norm = brain_metadata::entity::ops::normalize_name(&req.candidate_name);

    // Tier 1: exact identity-tag match — the keyed digest of
    // `(type, normalised name)`, which is where the uniqueness constraint
    // lives now that the row carries no name.
    let exact_hit = entity_lookup_by_name_tag(rtxn, keys, scope, type_id, &req.candidate_name)
        .map_err(OpError::from)?;
    let exact_survivor = match exact_hit {
        Some(id) => live_resolve_candidate(rtxn, keys, id)?,
        None => None,
    };
    if let Some(eid) = exact_survivor {
        return Ok(Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Resolved,
            tier: 1,
            confidence: 1.0,
            resolved_entity: eid.to_bytes(),
            candidate_ids: Vec::new(),
            audit_id: [0; 16],
        }));
    }

    // Tier 1b: alias match.
    let alias_hits = entity_lookup_by_alias(rtxn, keys, scope, type_id, &req.candidate_name)
        .map_err(OpError::from)?;
    let alias_hits = distinct_survivors(rtxn, keys, alias_hits)?;
    if alias_hits.len() == 1 {
        return Ok(Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Resolved,
            tier: 1,
            confidence: 1.0,
            resolved_entity: alias_hits[0].to_bytes(),
            candidate_ids: Vec::new(),
            audit_id: [0; 16],
        }));
    }

    // Tier 2: trigram fuzzy match.
    let candidate_trigrams = extract_trigrams(&candidate_norm);
    let trigram_candidates = candidates_for_query(rtxn, scope, type_id, &candidate_norm)
        .map_err(|e| OpError::Internal(format!("trigram lookup: {e}")))?;

    let mut best_scores = HashMap::<EntityId, f32>::new();
    for cand_id in trigram_candidates {
        if let Some(cand_entity) = entity_get(rtxn, keys, cand_id).map_err(OpError::from)? {
            let cand_trigrams = trigrams_of_entity(&cand_entity);
            let score = jaccard(&candidate_trigrams, &cand_trigrams);
            if score >= 0.85 {
                if let Some(survivor) = live_resolve_candidate(rtxn, keys, cand_id)? {
                    best_scores
                        .entry(survivor)
                        .and_modify(|best| *best = best.max(score))
                        .or_insert(score);
                }
            }
        }
    }
    let mut scored: Vec<_> = best_scores.into_iter().collect();
    scored.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.to_bytes().cmp(&b.0.to_bytes()))
    });

    Ok(match scored.as_slice() {
        [] => None,
        [(id, conf)] => Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Resolved,
            tier: 2,
            confidence: *conf,
            resolved_entity: id.to_bytes(),
            candidate_ids: Vec::new(),
            audit_id: [0; 16],
        }),
        many => Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Ambiguous,
            tier: 2,
            confidence: many[0].1,
            resolved_entity: [0; 16],
            candidate_ids: many.iter().map(|(id, _)| id.to_bytes()).collect(),
            audit_id: [0; 16],
        }),
    })
}

/// Tier-5 create fallback: mint a new entity for the unresolved candidate and
/// return its id. Mirrors [`handle_entity_create`]'s write-submit path so the
/// resolver's auto-create is durable and idempotent by `request_id`.
async fn create_fallback_entity(
    ctx: &OpsContext,
    req: &EntityResolveRequest,
    entity_type: EntityTypeId,
) -> Result<EntityId, OpError> {
    let now = now_unix_nanos();
    let id = EntityId::new();

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let phase = Phase::UpsertEntity {
        id,
        ty: entity_type,
        subject: mention_subject(ctx)?,
        session: brain_core::SessionId::DEFAULT,
        canonical: req.candidate_name.clone(),
        attributes: EntityAttributes::from(Vec::new()),
        created_at_unix_nanos: now,
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace);
    let ack = real_writer.submit(write).await.map_err(map_writer_err)?;
    match ack.single_phase() {
        PhaseAck::UpsertedEntity(eid) => {
            let eid = *eid;
            // Index the fresh entity so an immediate tier-3 re-resolve finds it.
            index_entity_embedding(ctx, eid, &req.candidate_name).await;
            Ok(eid)
        }
        other => Err(OpError::PermanentFault(format!(
            "unexpected phase ack for resolver create-fallback: {other:?}"
        ))),
    }
}

/// Best-effort: embed the entity's canonical name and insert it into the
/// per-shard entity vector index, so tier-3 (embedding) resolution can reach an
/// explicitly-created entity without waiting for a rebuild. Mirrors the
/// extraction path, which stages entity vectors into the same index; the stored
/// vector is the name embedding, matching the rebuild path. A missing index
/// (tests) or an embed error is a no-op — the entity is already durable, just
/// tier-3-unreachable until a rebuild.
async fn index_entity_embedding(ctx: &OpsContext, entity_id: EntityId, canonical_name: &str) {
    let Some(index) = ctx.entity_vector_index.as_ref() else {
        return;
    };
    let embedder = crate::handlers::embed_credential::embedder_for(
        ctx,
        &crate::handlers::embed_credential::caller_namespace_name(ctx),
        ctx.executor.caller_space.into(),
    );
    match crate::embedding::embed_reactor_safe(&embedder, canonical_name).await {
        Ok(vector) => index.insert(entity_id, &vector),
        Err(e) => tracing::warn!(
            target: "brain_ops::write_trace",
            ?entity_id,
            error = %e,
            "entity embed for tier-3 index failed; entity durable but tier-3-unreachable until rebuild",
        ),
    }
}

/// Tier-3 embedding tie-break over the per-shard entity vector index: embed
/// the candidate and its context, search the index, and decide with the
/// shared tier-3 rule ([`resolve_by_vector`]). `None` means no hit counted,
/// so the caller falls through to the create fallback.
async fn resolve_via_embedding(
    ctx: &OpsContext,
    req: &EntityResolveRequest,
    index: &Arc<dyn EntityVectorIndex>,
) -> Result<Option<EntityResolveResponse>, OpError> {
    let embedder = crate::handlers::embed_credential::embedder_for(
        ctx,
        &crate::handlers::embed_credential::caller_namespace_name(ctx),
        ctx.executor.caller_space.into(),
    );
    let vector = crate::embedding::embed_reactor_safe(&embedder, &resolution_embed_text(req))
        .await
        .map_err(|e| OpError::Internal(format!("resolver embed: {e}")))?;
    // The per-shard index holds every tenant's entities of every type; the
    // shared rule keeps only hits of the caller's scope and hinted type.
    let hits = index.search(&vector, ENTITY_RESOLVE_VECTOR_HITS);
    let scope =
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    let store = ctx.executor.tenant_store()?;
    let keys = store.entity_keys()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| OpError::Internal(format!("resolver read_txn: {e}")))?;
    resolve_by_vector(&rtxn, scope, keys, req, &hits)
}

/// The text tier 3 embeds: the candidate name, then a space and at most the
/// first [`RESOLUTION_CONTEXT_EMBED_CHARS`] characters of the resolution
/// context when there is one.
fn resolution_embed_text(req: &EntityResolveRequest) -> std::borrow::Cow<'_, str> {
    if req.resolution_context.is_empty() {
        return std::borrow::Cow::Borrowed(req.candidate_name.as_str());
    }
    let context = req.resolution_context.as_str();
    let end = context
        .char_indices()
        .nth(RESOLUTION_CONTEXT_EMBED_CHARS)
        .map_or(context.len(), |(offset, _)| offset);
    std::borrow::Cow::Owned(format!("{} {}", req.candidate_name, &context[..end]))
}

/// The tier-3 decision shared by the namespace and space paths, over the
/// `(entity, cosine)` hits of the candidate's embedding.
///
/// The [`ENTITY_RESOLVE_VECTOR_HITS`] highest-scoring hits at or above
/// `EMBEDDING_THRESHOLD` are read in score order. A hit counts only when its
/// row belongs to `scope` and to the type hint (`0` accepts any type), its
/// name is readable, the candidate shares at least
/// `EMBEDDING_LEXICAL_CORROBORATION` trigram-Jaccard with that name and its
/// aliases, and it is live; a merged hit counts as its survivor, once. A
/// missing row drops the hit. One counted entity is Resolved at tier 3; two to
/// `EMBEDDING_TOP_K` are Ambiguous with the best score as confidence; none is
/// `None`.
fn resolve_by_vector(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: &EntityResolveRequest,
    hits: &[(EntityId, f32)],
) -> Result<Option<EntityResolveResponse>, OpError> {
    let mut ranked: Vec<(EntityId, f32)> = hits
        .iter()
        .copied()
        .filter(|(_, score)| *score >= EMBEDDING_THRESHOLD)
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(ENTITY_RESOLVE_VECTOR_HITS);

    let type_hint = req.entity_type_hint;
    let candidate_trigrams = extract_trigrams(&normalize_name(&req.candidate_name));
    let mut in_band: Vec<(EntityId, f32)> = Vec::with_capacity(EMBEDDING_TOP_K);
    for (id, score) in ranked {
        let Some((ns, space, ty)) = entity_scope_and_type(rtxn, id) else {
            continue;
        };
        let scope_ok = ns == scope.namespace_id && space == scope.space_id_bytes;
        let type_ok = type_hint == 0 || ty == type_hint;
        if !(scope_ok && type_ok) {
            continue;
        }
        // An embedding hit alone aliases unrelated short names: the
        // candidate must also share trigrams with the entity's readable
        // name and aliases.
        let Some(cand_entity) = entity_get(rtxn, keys, id).map_err(OpError::from)? else {
            continue;
        };
        if cand_entity.canonical_name.is_none() {
            continue;
        }
        let cand_trigrams = trigrams_of_entity(&cand_entity);
        if jaccard(&candidate_trigrams, &cand_trigrams) < EMBEDDING_LEXICAL_CORROBORATION {
            continue;
        }
        let Some(survivor) = live_resolve_candidate(rtxn, keys, id)? else {
            continue;
        };
        if in_band.iter().any(|(id, _)| *id == survivor) {
            continue;
        }
        in_band.push((survivor, score));
        if in_band.len() == EMBEDDING_TOP_K {
            break;
        }
    }

    Ok(match in_band.as_slice() {
        [] => None,
        [(id, score)] => Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Resolved,
            tier: 3,
            confidence: *score,
            resolved_entity: id.to_bytes(),
            candidate_ids: Vec::new(),
            audit_id: [0; 16],
        }),
        many => Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Ambiguous,
            tier: 3,
            confidence: many[0].1,
            resolved_entity: [0; 16],
            candidate_ids: many.iter().map(|(id, _)| id.to_bytes()).collect(),
            audit_id: [0; 16],
        }),
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Normalize per `brain-metadata::entity::ops::normalize_name`. Inlined
/// here to avoid threading the metadata crate into the wire types.
fn normalize_name(s: &str) -> String {
    brain_metadata::entity::ops::normalize_name(s)
}

fn entity_to_view(e: &Entity) -> EntityView {
    let merged_into = e.merged_into.map(|id| id.to_bytes()).unwrap_or([0u8; 16]);
    EntityView {
        entity_id: e.id.to_bytes(),
        entity_type_id: e.entity_type.raw(),
        canonical_name: e.canonical_name.clone(),
        normalized_name: e.normalized_name.clone(),
        aliases: e.aliases.clone(),
        attributes_blob: e.attributes.as_bytes().to_vec(),
        mention_count: e.mention_count,
        created_at_unix_nanos: e.created_at_unix_nanos,
        updated_at_unix_nanos: e.updated_at_unix_nanos,
        merged_into,
        embedding_version: e.embedding_version,
        flags: e.flags,
    }
}

// Entity error classification lives in `OpError`'s `From<EntityOpError>`
// impl (crate::error) — handlers use `OpError::from`.

// ---------------------------------------------------------------------------
// Entity type introspection
// ---------------------------------------------------------------------------

/// `ENTITY_TYPE_LIST` — the types the caller can use, with their ids.
///
/// Every other entity op takes `entity_type_id`, and until this op nothing
/// reported it: a schema document names its types without ids, and a type
/// the extractor coined appears in no document. A caller who read
/// `acme:Device` off a recalled memory could not turn that name into the
/// number `ENTITY_CREATE` and `ENTITY_LIST` require.
pub async fn handle_entity_type_list(
    req: EntityTypeListRequest,
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<EntityTypeListResponseFrame, OpError> {
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;

    let namespace_id =
        brain_metadata::namespace::namespace_lookup_by_name(&rtxn, &caller.namespace)
            .map_err(|e| OpError::Internal(format!("namespace lookup: {e}")))?
            .map_or(brain_core::NamespaceId::SYSTEM.raw(), |n| n.raw());
    let scope = brain_metadata::RowScope::from_bytes(
        namespace_id,
        ctx.executor.caller_space.0.into_bytes(),
    );
    entity_type_list_in(&rtxn, scope, &caller.namespace, req)
}

/// ENTITY_TYPE_LIST of one store's read transaction: the entity types of
/// `scope`, each with its id and qualified name. A type is declared when the
/// active schema document of `namespace_name` names it.
///
/// # Errors
/// Internal when the type registry does not read.
pub fn entity_type_list_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    namespace_name: &str,
    _req: EntityTypeListRequest,
) -> Result<EntityTypeListResponseFrame, OpError> {
    let type_scope = brain_metadata::TypeScope::space(scope.namespace_id, scope.space_id_bytes);
    let rows = brain_metadata::entity_type_list_scoped(rtxn, type_scope)
        .map_err(|e| OpError::Internal(format!("entity_type_list: {e}")))?;

    // Declared means "named by the active schema document", which is the
    // only thing that distinguishes a type an operator can promote or drop
    // from one a single sentence produced. An empty attribute blob does not
    // say it: a declared type with no attributes has one too.
    let declared =
        brain_metadata::declared_entity_type_names(rtxn, namespace_name).unwrap_or_default();

    let mut qnames = brain_metadata::EntityTypeQnames::new();
    let items: Vec<EntityTypeListItem> = rows
        .into_iter()
        .map(|r| EntityTypeListItem {
            type_qname: qnames.resolve(rtxn, r.entity_type_id),
            declared: declared.contains(&r.name),
            entity_type_id: r.entity_type_id,
            created_at_unix_nanos: r.created_at_unix_nanos,
        })
        .collect();
    let total = items.len() as u32;
    Ok(EntityTypeListResponseFrame { items, total })
}

#[cfg(test)]
pub fn entity_handler_test_context(root: &std::path::Path) -> OpsContext {
    struct UnusedEmbedder;

    impl brain_embed::Dispatcher for UnusedEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            unreachable!("these handlers must refuse before embedding")
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            unreachable!("these handlers must refuse before embedding")
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    crate::test_support::keyed_ops_context_for_tests(Arc::new(UnusedEmbedder), root).ctx
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{EntityType, MemoryId, NamespaceId, SessionId};
    use brain_metadata::entity::ops::{entity_mention_record, entity_put, MentionWrite};
    use brain_metadata::tables::entity_mention::{
        fixture_entity_keys, AttributeIntent, MentionPayload, FIXTURE_SUBJECT,
    };
    use brain_metadata::{MetadataDb, RowScope};

    use crate::test_support::run_in_glommio;

    #[test]
    fn resolve_enforces_resolution_context_byte_cap() {
        run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let ctx = entity_handler_test_context(dir.path());
            let at_cap = "é".repeat(RESOLUTION_CONTEXT_MAX_BYTES / 2);
            let request = |resolution_context| EntityResolveRequest {
                candidate_name: "Unknown candidate".into(),
                resolution_context,
                entity_type_hint: 0,
                allow_create: false,
                request_id: RequestId::new().into(),
                act_as: None,
            };

            let response = handle_entity_resolve(request(at_cap.clone()), &ctx)
                .await
                .unwrap();
            assert!(matches!(response.outcome, ResolutionOutcomeWire::NotFound));

            let err = handle_entity_resolve(request(at_cap + "x"), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(
                err,
                OpError::InvalidField { field, .. } if field == "resolution_context"
            ));
            assert_no_submits(&ctx);
        });
    }

    #[test]
    fn list_enforces_name_prefix_byte_cap() {
        run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let ctx = entity_handler_test_context(dir.path());
            let at_cap = "é".repeat(NAME_PREFIX_MAX_BYTES / 2);
            let request = |name_prefix| EntityListRequest {
                entity_type_id: EntityType::PERSON_ID.raw(),
                name_prefix,
                mention_count_min: 0,
                include_tombstoned: false,
                include_merged: false,
                limit: 1,
                cursor: Vec::new(),
                act_as: None,
            };

            let response = handle_entity_list(request(at_cap.clone()), &ctx)
                .await
                .unwrap();
            assert!(response.items.is_empty());

            let err = handle_entity_list(request(at_cap + "x"), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(
                err,
                OpError::InvalidField { field, .. } if field == "name_prefix"
            ));
        });
    }

    #[test]
    fn list_cuts_large_attribute_pages_and_resumes_without_gaps() {
        run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let ctx = entity_handler_test_context(dir.path());
            let scope = RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
            let entity_type = EntityType::PERSON_ID;
            let mut expected = Vec::new();
            {
                let store = ctx.executor.tenant_store().unwrap();
                let keys = store.entity_keys().unwrap();
                let wtxn = store.write_txn().unwrap();
                for n in 0..140 {
                    let id = EntityId::new();
                    let mention = MentionWrite {
                        subject: Some(FIXTURE_SUBJECT),
                        session: SessionId::DEFAULT,
                        memory_id: MemoryId::from_raw(1),
                        recorded_at_unix_nanos: 1,
                        payload: MentionPayload::new(
                            format!("Person {n}"),
                            AttributeIntent::Set(vec![u8::MAX; EntityAttributes::MAX_BYTES]),
                        ),
                    };
                    entity_put(&wtxn, keys, scope, id, entity_type, &mention).unwrap();
                    expected.push(id.to_bytes());
                }
                wtxn.commit().unwrap();
            }
            expected.sort_unstable();

            let mut cursor = Vec::new();
            let mut seen = Vec::new();
            loop {
                let request = EntityListRequest {
                    entity_type_id: entity_type.raw(),
                    name_prefix: String::new(),
                    mention_count_min: 0,
                    include_tombstoned: false,
                    include_merged: false,
                    limit: 1000,
                    cursor,
                    act_as: None,
                };
                let response = handle_entity_list(request, &ctx).await.unwrap();
                if seen.is_empty() {
                    assert!(!response.next_cursor.is_empty());
                }
                assert!(!response.items.is_empty());
                assert_eq!(response.cumulative_count as usize, response.items.len());
                for item in &response.items {
                    assert_eq!(
                        item.entity.attributes_blob.len(),
                        EntityAttributes::MAX_BYTES
                    );
                    seen.push(item.entity.entity_id);
                }
                assert!(expected.starts_with(&seen));
                cursor = response.next_cursor.clone();
                let encoded = brain_protocol::ResponseBody::EntityList(response).encode();
                assert!(encoded.len() <= brain_protocol::MAX_PAYLOAD_BYTES);
                if cursor.is_empty() {
                    break;
                }
            }
            assert_eq!(seen, expected);
        });
    }

    #[test]
    fn resolve_create_refuses_unknown_type_before_submit() {
        struct UnusedEntityIndex;

        impl EntityVectorIndex for UnusedEntityIndex {
            fn search(&self, _: &[f32], _: usize) -> Vec<(EntityId, f32)> {
                unreachable!("unknown types must be refused before vector search")
            }

            fn insert(&self, _: EntityId, _: &[f32]) {
                unreachable!("unknown types must be refused before indexing")
            }
        }

        run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let ctx = entity_handler_test_context(dir.path())
                .with_entity_vector_index(Arc::new(UnusedEntityIndex));
            let req = EntityResolveRequest {
                candidate_name: "Unknown candidate".into(),
                resolution_context: String::new(),
                entity_type_hint: u32::MAX,
                allow_create: true,
                request_id: RequestId::new().into(),
                act_as: None,
            };
            let err = handle_entity_resolve(req, &ctx).await.unwrap_err();
            assert!(matches!(
                err,
                OpError::Refused(WriteRefusal::EntityTypeMismatch(_))
            ));
            assert_no_submits(&ctx);
        });
    }

    #[test]
    fn merge_refuses_invalid_confidence_before_submit() {
        run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let ctx = entity_handler_test_context(dir.path());
            for confidence in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 7.0] {
                let req = EntityMergeRequest {
                    survivor: EntityId::new().to_bytes(),
                    merged: EntityId::new().to_bytes(),
                    confidence,
                    reason: String::new(),
                    request_id: RequestId::new().into(),
                    act_as: None,
                };
                let err = handle_entity_merge(req, &ctx).await.unwrap_err();
                assert!(matches!(
                    err,
                    OpError::InvalidField { field, expected: Some(range), .. }
                        if field == "confidence" && range == "0..=1"
                ));
            }
            assert_no_submits(&ctx);
        });
    }

    fn assert_no_submits(ctx: &OpsContext) {
        let metrics = real_writer_handle(ctx).unwrap().writer_metrics().snapshot();
        assert!(metrics.by_phase.is_empty());
        assert_eq!(metrics.idempotency_hit, 0);
        assert_eq!(metrics.idempotency_miss, 0);
        assert_eq!(metrics.idempotency_conflict, 0);
    }

    /// A name at the cap is accepted; one byte past it is refused as a
    /// client-actionable error. The bound matches the one `ENTITY_RESOLVE`
    /// already enforces on `candidate_name`, so every stored name stays
    /// resolvable by name.
    #[test]
    fn canonical_name_cap_is_enforced_at_the_boundary() {
        let at_cap = "x".repeat(ENTITY_NAME_MAX_BYTES);
        assert!(check_entity_name("canonical_name", &at_cap).is_ok());

        let over = "x".repeat(ENTITY_NAME_MAX_BYTES + 1);
        let err = check_entity_name("canonical_name", &over).expect_err("over-cap name must fail");
        let OpError::InvalidField { field, .. } = err else {
            panic!("an over-cap name must name the offending field");
        };
        assert_eq!(field, "canonical_name");
    }

    /// An empty or whitespace-only name is refused before the length check.
    #[test]
    fn blank_canonical_name_is_refused() {
        assert!(matches!(
            check_entity_name("canonical_name", "   "),
            Err(OpError::InvalidRequest(_))
        ));
    }

    #[test]
    fn new_spelling_is_refused_at_the_mention_cap() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let keys = fixture_entity_keys();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let id = EntityId::new();
        let mention = |at, spelling: &str| {
            MentionWrite::named(
                FIXTURE_SUBJECT,
                SessionId::DEFAULT,
                MemoryId::from_raw(1),
                at,
                spelling,
            )
        };

        let wtxn = db.write_txn().unwrap();
        entity_put(
            &wtxn,
            &keys,
            scope,
            id,
            EntityType::PERSON_ID,
            &mention(1, "Priya Patel"),
        )
        .unwrap();
        for at in 2..MAX_ENTITY_MENTIONS {
            let spelling = format!("Patel Alias {at}");
            entity_mention_record(&wtxn, &keys, id, &mention(at as u64, &spelling)).unwrap();
        }
        wtxn.commit().unwrap();
        {
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                entity_spelling_count(&rtxn, id).unwrap(),
                MAX_ENTITY_MENTIONS - 1
            );
            refuse_new_spelling_at_cap(&rtxn, &keys, id, "canonical_name", "Patel").unwrap();
        }

        let wtxn = db.write_txn().unwrap();
        entity_mention_record(
            &wtxn,
            &keys,
            id,
            &mention(MAX_ENTITY_MENTIONS as u64, "P. Patel"),
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_spelling_count(&rtxn, id).unwrap(),
            MAX_ENTITY_MENTIONS
        );
        let err = refuse_new_spelling_at_cap(&rtxn, &keys, id, "canonical_name", "Patel")
            .expect_err("a new spelling must be refused at the cap");
        let OpError::InvalidField { field, reason, .. } = err else {
            panic!("the mention cap must name the offending field");
        };
        assert_eq!(field, "canonical_name");
        assert_eq!(reason, "entity has the maximum number of mentions (256)");
        refuse_new_spelling_at_cap(&rtxn, &keys, id, "canonical_name", "P. Patel").unwrap();
    }

    #[test]
    fn create_request_shape_leaves_aliases_to_the_space_bounds() {
        let req = EntityCreateRequest {
            entity_type_id: EntityType::PERSON_ID.raw(),
            canonical_name: "Priya Patel".into(),
            aliases: vec!["Priya".into(), "P. Patel".into()],
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id: [0; 16],
            act_as: None,
        };
        assert!(validate_entity_create_request(&req).is_ok());
    }

    #[test]
    fn resolve_tier3_rule_accepts_any_type_without_a_hint() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let keys = fixture_entity_keys();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let id = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        entity_put(
            &wtxn,
            &keys,
            scope,
            id,
            EntityType::PERSON_ID,
            &MentionWrite::named(
                FIXTURE_SUBJECT,
                SessionId::DEFAULT,
                MemoryId::from_raw(1),
                1,
                "Priya Patel",
            ),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        let request = |entity_type_hint| EntityResolveRequest {
            candidate_name: "Priya Patell".into(),
            resolution_context: String::new(),
            entity_type_hint,
            allow_create: false,
            request_id: [0; 16],
            act_as: None,
        };

        // The namespace path's rule: no hint accepts the entity of any type.
        let answer = resolve_by_vector(&rtxn, scope, &keys, &request(0), &[(id, 0.9)])
            .unwrap()
            .expect("an in-band hit of any type counts without a hint");
        assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved);
        assert_eq!(answer.tier, 3);

        // Without a hint the exact tiers alone decide a resolve.
        let answer =
            entity_resolve_by_vector_in(&rtxn, scope, &keys, &request(0), &[(id, 0.9)]).unwrap();
        assert_eq!(answer.outcome, ResolutionOutcomeWire::NotFound);
        let person = EntityType::PERSON_ID.raw();
        let answer =
            entity_resolve_by_vector_in(&rtxn, scope, &keys, &request(person), &[(id, 0.9)])
                .unwrap();
        assert_eq!(answer.resolved_entity, id.to_bytes());
        let error = entity_resolve_by_vector_in(
            &rtxn,
            scope,
            &keys,
            &EntityResolveRequest {
                candidate_name: " ".into(),
                ..request(person)
            },
            &[(id, 0.9)],
        )
        .unwrap_err();
        assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
    }

    #[test]
    fn get_reports_live_in_scope_duplicate_candidates_from_both_sides() {
        use brain_metadata::entity::duplicates::{merge_proposal_put, MergeProposal, ProposalRule};
        use brain_metadata::entity::ops::entity_tombstone;

        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let keys = fixture_entity_keys();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let other_space = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xCD; 16]);
        let wtxn = db.write_txn().unwrap();
        let put = |scope, name: &str| {
            let id = EntityId::new();
            entity_put(
                &wtxn,
                &keys,
                scope,
                id,
                EntityType::PERSON_ID,
                &MentionWrite::named(
                    FIXTURE_SUBJECT,
                    SessionId::DEFAULT,
                    MemoryId::from_raw(1),
                    1,
                    name,
                ),
            )
            .unwrap();
            id
        };
        let propose = |new_entity, candidate| {
            let proposal = MergeProposal {
                candidate,
                score: 6_000,
                rule: ProposalRule::Extraction,
                at_unix_nanos: 1,
            };
            merge_proposal_put(&wtxn, new_entity, proposal).unwrap();
        };
        let nair = put(scope, "Priya Nair");
        let priya = put(scope, "Priya");
        let gone = put(scope, "P. Nair");
        let foreign = put(other_space, "Priya N.");
        let solo = put(scope, "Priya S.");
        propose(priya, nair);
        propose(priya, solo);
        propose(priya, gone);
        propose(priya, foreign);
        entity_tombstone(&wtxn, &keys, gone).unwrap();
        let proposers: Vec<EntityId> = (0..MAX_DUPLICATE_CANDIDATES)
            .map(|i| put(scope, &format!("Nair {i}")))
            .collect();
        for proposer in &proposers {
            propose(*proposer, nair);
        }
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let get = |id: EntityId| {
            let req = EntityGetRequest {
                entity_id: id.to_bytes(),
                act_as: None,
            };
            entity_get_in(&rtxn, scope, &keys, req)
                .unwrap()
                .duplicate_candidates
        };
        let mut of_priya = get(priya);
        of_priya.sort_unstable();
        let mut expected = vec![nair.to_bytes(), solo.to_bytes()];
        expected.sort_unstable();
        assert_eq!(
            of_priya, expected,
            "a tombstoned or out-of-space candidate is never reported"
        );
        assert_eq!(
            get(solo),
            vec![priya.to_bytes()],
            "the proposing side is reported for the candidate"
        );
        let of_nair = get(nair);
        assert_eq!(of_nair.len(), MAX_DUPLICATE_CANDIDATES, "capped");
        assert!(of_nair.iter().all(|id| {
            *id == priya.to_bytes() || proposers.iter().any(|p| p.to_bytes() == *id)
        }));
        assert_eq!(get(proposers[0]), vec![nair.to_bytes()]);
    }
}
