//! Apply functions for entity-shaped phases.
//!
//! Implemented:
//! - apply_upsert_entity         — entity_ops::entity_put
//! - apply_tombstone_entity      — entity_ops::entity_tombstone
//! - apply_update_entity         — entity_ops::entity_mention_record
//! - apply_rename_entity         — entity_ops::entity_rename
//! - apply_unmerge_entities      — entity_merge::unmerge_entity
//! - apply_merge_entities        — entity_merge_ops::merge_entity
//!
//! Every one of them that touches a name takes the space's key source: an
//! entity row holds no name, so writing one seals a mention under the
//! writing subject's data key and reading one opens the mentions that
//! survive. A space with no key source refuses an entity write, which is
//! the same state a purged space is in.

use brain_core::{EntityId, MemoryId};
use brain_metadata::entity::merge::EntityMergeOpError;
use brain_metadata::entity::ops::{
    entity_get_inside_wtxn, entity_mention_record, entity_put, entity_rename, entity_tombstone,
    EntityOpError, MentionWrite,
};
use brain_metadata::entity::review::{proposal_get_inside_wtxn, update_proposal_status};
use brain_metadata::tables::entity::{EntityMetadata, ENTITIES_TABLE};
use brain_metadata::tables::entity_mention::EntityKeys;
use brain_metadata::tables::merge_review_queue::proposal_status;
use redb::{ReadableTable, WriteTransaction};

use super::ApplyError;
use crate::write::{Phase, PhaseAck, TombstoneTarget, Write};

/// Classify an [`EntityOpError`] for the wire. A missing row and a
/// name-tag collision are both the caller's request against committed
/// state; the rest are the engine's own faults.
fn entity_op_err(ctx: &'static str, e: EntityOpError) -> ApplyError {
    use brain_metadata::entity::ops::EntityOpError as E;
    let detail = format!("{ctx}: {e}");
    match e {
        E::NotFound(_) => ApplyError::NotFound {
            what: "entity",
            detail,
        },
        E::DuplicateNameTag { .. } => ApplyError::Conflict(detail),
        _ => ApplyError::Metadata(detail),
    }
}

/// Classify an [`EntityMergeOpError`] for the wire, delegating the
/// forwarded entity-op case so both paths agree on one classification.
fn entity_merge_op_err(ctx: &'static str, e: EntityMergeOpError) -> ApplyError {
    let detail = format!("{ctx}: {e}");
    match e {
        EntityMergeOpError::EntityNotFound(_) => ApplyError::NotFound {
            what: "entity",
            detail,
        },
        EntityMergeOpError::EntityOp(inner) => entity_op_err(ctx, inner),
        _ => ApplyError::Metadata(detail),
    }
}

/// Tenant wall for an entity mutation. Loads the primary row inside the
/// wtxn and confirms it belongs to the caller's `(namespace, space)`
/// scope; a row owned by another tenant (or a missing one) reads as
/// NotFound — no existence leak. Mirrors the memory-layer wall in
/// `apply_tombstone_memory`: the `entity::ops` mutators look rows up by
/// global id alone, so the apply layer is the atomic last line of
/// defense against a cross-tenant `EntityId`.
fn entity_scope_guard(
    wtxn: &WriteTransaction,
    id: EntityId,
    write: &Write,
) -> Result<(), ApplyError> {
    let row: Option<EntityMetadata> = {
        let t = wtxn
            .open_table(ENTITIES_TABLE)
            .map_err(|e| ApplyError::storage("open entities", &e))?;
        let got = t
            .get(&id.to_bytes())
            .map_err(|e| ApplyError::storage("entity lookup", &e))?;
        got.map(|g| g.value())
    };
    let caller = brain_metadata::RowScope::new(write.namespace, write.space_id);
    match row {
        Some(m) if m.scope() == caller => Ok(()),
        _ => Err(ApplyError::NotFound {
            what: "entity",
            detail: format!("{id:?}"),
        }),
    }
}

/// The memory a directly-asserted mention cites: none.
///
/// A wire `ENTITY_CREATE` / `ENTITY_UPDATE` / `ENTITY_RENAME` is a subject
/// asserting a name, not a memory mentioning one. A `FORGET` enumerates
/// mentions by memory id, so it never archives these — a name asserted
/// directly survives forgetting any memory. An **erasure** still reaches
/// them, because a mention is reached through its subject's data key and
/// never through the memory it cites.
pub(crate) const NO_CITING_MEMORY: MemoryId = MemoryId::from_raw(0);

/// Build the mention a [`Phase::UpsertEntity`] records. Shared by the
/// apply path (which seals it via `entity_put`) and the WAL-mapping path
/// (which serializes it into the WAL body), so a replay re-seals exactly
/// the spelling the live write sealed. Returns `None` for any other phase
/// shape.
pub(crate) fn mention_from_upsert_phase(phase: &Phase) -> Option<(EntityId, MentionWrite)> {
    let Phase::UpsertEntity {
        id,
        ty: _,
        subject,
        session,
        canonical,
        attributes,
        created_at_unix_nanos,
    } = phase
    else {
        return None;
    };
    Some((
        *id,
        MentionWrite {
            subject: *subject,
            session: *session,
            memory_id: NO_CITING_MEMORY,
            recorded_at_unix_nanos: *created_at_unix_nanos,
            payload: brain_metadata::tables::entity_mention::MentionPayload {
                spelling: canonical.clone(),
                attributes: attributes.as_bytes().to_vec(),
            },
        },
    ))
}

pub fn apply_upsert_entity(
    wtxn: &WriteTransaction,
    ns: &super::NamespaceTxn<'_>,
    keys: &dyn EntityKeys,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let scope = brain_metadata::RowScope::new(write.namespace, write.space_id);
    let Phase::UpsertEntity { ty, .. } = phase else {
        return Err(ApplyError::PhaseMisShape("expected UpsertEntity"));
    };
    // The type is schema, checked by `entity_put` against the namespace's
    // `ns.meta` the writer entered.
    let _ = ns;
    let (id, mention) = mention_from_upsert_phase(phase)
        .ok_or(ApplyError::PhaseMisShape("expected UpsertEntity"))?;
    entity_put(wtxn, keys, scope, id, *ty, &mention).map_err(|e| entity_op_err("entity_put", e))?;
    // Write-path trace: which entity was minted, and under which subject.
    // The spelling is NOT logged: it is payload under that subject's key,
    // and a log line is not a place a destroyed key can reach.
    tracing::debug!(
        target: "brain_ops::write_trace",
        ?id,
        subject = ?mention.subject,
        type_id = ?ty,
        "write: entity upserted"
    );
    Ok(PhaseAck::UpsertedEntity(id))
}

pub fn apply_tombstone_entity(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::Tombstone {
        target,
        at_unix_nanos,
        ..
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected Tombstone"));
    };
    let TombstoneTarget::Entity(id) = target else {
        return Err(ApplyError::PhaseMisShape("expected Tombstone(Entity)"));
    };
    entity_scope_guard(wtxn, *id, write)?;
    // Retiring the row tears down every resolver structure the entity's
    // mentions imply, which needs the keys that read those spellings: a tag
    // is a digest of a name, so it cannot be removed without recomputing it.
    entity_tombstone(wtxn, keys, *id).map_err(|e| entity_op_err("entity_tombstone", e))?;
    Ok(PhaseAck::Tombstoned {
        target: *target,
        tombstoned_at_unix_nanos: *at_unix_nanos,
    })
}

/// Link (or unlink) an entity to a knowledge-base entity. The tenant wall
/// holds as for every entity phase: the row must belong to the write's scope.
pub fn apply_set_entity_kb_ref(
    wtxn: &WriteTransaction,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::SetEntityKbRef { id, kb_ref, .. } = phase else {
        return Err(ApplyError::PhaseMisShape("expected SetEntityKbRef"));
    };
    entity_scope_guard(wtxn, *id, write)?;
    brain_metadata::entity_set_kb_ref(wtxn, *id, *kb_ref)
        .map_err(|e| entity_op_err("entity_set_kb_ref", e))?;
    Ok(PhaseAck::EntityKbRefSet {
        id: *id,
        kb_ref: *kb_ref,
    })
}

pub fn apply_merge_entities(
    wtxn: &WriteTransaction,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::MergeEntities {
        source,
        target,
        at_unix_nanos,
        confidence,
        reason,
        actor,
        grace_seconds,
        ..
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected MergeEntities"));
    };
    // Wall: the caller must own both endpoints. `merge_entity` already
    // requires source and target to share a scope, but that scope could
    // be a foreign tenant's — guard against the caller scope here.
    entity_scope_guard(wtxn, *target, write)?;
    entity_scope_guard(wtxn, *source, write)?;
    let outcome = brain_metadata::entity::merge::merge_entity(
        wtxn,
        *target,
        *source,
        *confidence,
        reason.clone(),
        *actor,
        *grace_seconds,
        *at_unix_nanos,
    )
    .map_err(|e| entity_merge_op_err("merge_entity", e))?;
    Ok(PhaseAck::EntityMerged {
        source: *source,
        target: *target,
        audit_id: outcome.merge_id,
        statements_rerouted: outcome.statements_rerouted,
        relations_rerouted: outcome.relations_rerouted,
    })
}

/// Record one more mention of an existing entity.
///
/// There is no row state to overwrite: the row holds no name, so an update
/// is the mention and nothing else. The ack's snapshot is the entity as a
/// read now renders it — by its EARLIEST surviving mention — so an update
/// that adds a later spelling returns the earlier name, which is the
/// rendering rule and not a stale read.
pub fn apply_update_entity(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::UpdateEntity {
        id,
        subject,
        session,
        spelling,
        attributes_blob,
        at_unix_nanos,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected UpdateEntity"));
    };
    entity_scope_guard(wtxn, *id, write)?;
    let mention = MentionWrite {
        subject: *subject,
        session: *session,
        memory_id: NO_CITING_MEMORY,
        recorded_at_unix_nanos: *at_unix_nanos,
        payload: brain_metadata::tables::entity_mention::MentionPayload {
            spelling: spelling.clone(),
            attributes: attributes_blob.clone(),
        },
    };
    entity_mention_record(wtxn, keys, *id, &mention)
        .map_err(|e| entity_op_err("entity_mention_record", e))?;

    let persisted = entity_get_inside_wtxn(wtxn, keys, *id)
        .map_err(|e| ApplyError::Metadata(format!("entity_get post-update: {e}")))?
        .ok_or_else(|| ApplyError::Invariant(format!("entity {id:?} missing post-update")))?;

    Ok(PhaseAck::EntityUpdated {
        id: *id,
        snapshot: Box::new(persisted),
    })
}

pub fn apply_rename_entity(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::RenameEntity {
        id,
        subject,
        session,
        new_spelling,
        at_unix_nanos,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected RenameEntity"));
    };
    entity_scope_guard(wtxn, *id, write)?;
    // The name the ack reports as the old one is what a read rendered
    // before this write: the earliest surviving mention. An entity nobody's
    // surviving mention names reports `None`: it had no name to report.
    let old_canonical_name = entity_get_inside_wtxn(wtxn, keys, *id)
        .map_err(|e| ApplyError::Metadata(format!("entity_get: {e}")))?
        .ok_or_else(|| ApplyError::NotFound {
            what: "entity",
            detail: format!("{id:?}"),
        })?
        .canonical_name;

    let mention = MentionWrite::named(
        *subject,
        *session,
        NO_CITING_MEMORY,
        *at_unix_nanos,
        new_spelling.clone(),
    );
    entity_rename(wtxn, keys, *id, &mention).map_err(|e| entity_op_err("entity_rename", e))?;

    let persisted = entity_get_inside_wtxn(wtxn, keys, *id)
        .map_err(|e| ApplyError::Metadata(format!("entity_get post-rename: {e}")))?
        .ok_or_else(|| ApplyError::Invariant(format!("entity {id:?} missing post-rename")))?;

    Ok(PhaseAck::EntityRenamed {
        id: *id,
        old_canonical_name,
        snapshot: Box::new(persisted),
    })
}

/// Approve a Pending merge proposal. Looks up the proposal, executes
/// the underlying `merge_entity(source → candidate)`, and stamps the
/// proposal row `Approved` — all inside the caller's wtxn. Fails if
/// the proposal is missing, already-terminal, or the underlying
/// merge's pre-conditions don't hold.
///
/// The ambiguity-resolver worker, which does promote proposals, stamps
/// `AutoApplied` through its own write path.
pub fn apply_approve_merge(
    wtxn: &WriteTransaction,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::ApproveMerge {
        proposal_id,
        actor,
        grace_seconds,
        at_unix_nanos,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected ApproveMerge"));
    };
    apply_approve_merge_with_status(
        wtxn,
        *proposal_id,
        *actor,
        *grace_seconds,
        *at_unix_nanos,
        proposal_status::APPROVED,
        write,
    )
}

/// Lower-level approve that takes the terminal status to stamp, so a
/// caller can record `AutoApplied` rather than `Approved`. Its only
/// caller is [`apply_approve_merge`]; no worker reaches it.
#[allow(clippy::too_many_arguments)]
pub fn apply_approve_merge_with_status(
    wtxn: &WriteTransaction,
    proposal_id: brain_core::MergeId,
    actor: brain_metadata::entity::merge::MergeActor,
    grace_seconds: u64,
    at_unix_nanos: u64,
    new_status: u8,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let scope = brain_metadata::RowScope::new(write.namespace, write.space_id);
    let proposal = proposal_get_inside_wtxn(wtxn, scope, proposal_id)
        .map_err(|e| ApplyError::Metadata(format!("proposal_get: {e}")))?
        .ok_or_else(|| ApplyError::NotFound {
            what: "merge_proposal",
            detail: format!("{proposal_id:?}"),
        })?;
    if proposal.is_terminal() {
        return Err(ApplyError::Invariant(format!(
            "proposal {proposal_id:?} is already in terminal state {}",
            proposal.status
        )));
    }
    let source = EntityId::from(proposal.source_entity);
    let candidate = EntityId::from(proposal.candidate_entity);
    // The proposal points "merge source into candidate" — candidate
    // is canonical (it pre-dated the source).
    let audit_id = brain_metadata::entity::merge::merge_entity(
        wtxn,
        candidate,
        source,
        // The recheck score is more accurate than the proposal-time
        // score; fall back to proposal confidence when the worker
        // never ran (operator clicked approve before any tick visited
        // the proposal).
        if proposal.last_recheck_confidence > 0.0 {
            proposal.last_recheck_confidence
        } else {
            proposal.confidence
        },
        "merge_review_queue: proposal approved".to_string(),
        actor,
        grace_seconds,
        at_unix_nanos,
    )
    .map_err(|e| entity_merge_op_err("merge_entity", e))?
    .merge_id;
    update_proposal_status(
        wtxn,
        scope,
        proposal_id,
        new_status,
        proposal.last_recheck_confidence,
        at_unix_nanos,
    )
    .map_err(|e| ApplyError::Metadata(format!("update_proposal_status: {e}")))?;
    Ok(PhaseAck::MergeProposalApproved {
        proposal_id,
        audit_id,
    })
}

/// Reject a Pending merge proposal. Stamps the proposal `Rejected`;
/// leaves the source and candidate entities untouched.
pub fn apply_reject_merge(
    wtxn: &WriteTransaction,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::RejectMerge {
        proposal_id,
        at_unix_nanos,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected RejectMerge"));
    };
    let scope = brain_metadata::RowScope::new(write.namespace, write.space_id);
    let proposal = proposal_get_inside_wtxn(wtxn, scope, *proposal_id)
        .map_err(|e| ApplyError::Metadata(format!("proposal_get: {e}")))?
        .ok_or_else(|| ApplyError::NotFound {
            what: "merge_proposal",
            detail: format!("{proposal_id:?}"),
        })?;
    if proposal.is_terminal() {
        return Err(ApplyError::Invariant(format!(
            "proposal {proposal_id:?} is already in terminal state {}",
            proposal.status
        )));
    }
    update_proposal_status(
        wtxn,
        scope,
        *proposal_id,
        proposal_status::REJECTED,
        proposal.last_recheck_confidence,
        *at_unix_nanos,
    )
    .map_err(|e| ApplyError::Metadata(format!("update_proposal_status: {e}")))?;
    Ok(PhaseAck::MergeProposalRejected {
        proposal_id: *proposal_id,
    })
}

pub fn apply_unmerge_entities(
    wtxn: &WriteTransaction,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::UnmergeEntities {
        merged,
        actor,
        at_unix_nanos,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected UnmergeEntities"));
    };
    // Wall: the caller must own the merged entity. Its survivor shares the
    // same scope (a merge never crosses tenants), so guarding `merged` is
    // sufficient.
    entity_scope_guard(wtxn, *merged, write)?;
    let survivor =
        brain_metadata::entity::merge::unmerge_entity(wtxn, *merged, *actor, *at_unix_nanos)
            .map_err(|e| entity_merge_op_err("unmerge_entity", e))?;

    Ok(PhaseAck::EntitiesUnmerged {
        restored: *merged,
        survivor,
    })
}

#[cfg(all(test, not(miri)))]
mod tests {
    //! The entity apply path, asserted against the mention model: a create
    //! names a subject and a read renders the name from that subject's
    //! mention, never from a column on the row.
    use super::*;
    use brain_core::{EntityAttributes, EntityId, EntityType};
    use brain_metadata::entity::merge::MergeActor;
    use brain_metadata::entity::ops::{entity_get, entity_rendered_name};
    use brain_metadata::tables::entity_mention::{
        fixture_entity_keys, InMemoryEntityKeys, FIXTURE_SUBJECT,
    };
    use brain_metadata::{MetadataDb, RowScope};
    use std::sync::Arc;
    use tempfile::TempDir;

    use crate::write::{Phase, TombstoneTarget, Write, WriteId};

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn keys() -> InMemoryEntityKeys {
        fixture_entity_keys()
    }

    fn scope_a() -> RowScope {
        RowScope::from_bytes(1, [0xA1; 16])
    }
    fn scope_b() -> RowScope {
        RowScope::from_bytes(2, [0xB2; 16])
    }

    /// A store whose entity key source is the fixture's, so the apply path
    /// and the assertions compute the same tags and open the same mentions.
    fn open_db() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(keys()));
        (dir, db)
    }

    fn write_for(scope: RowScope, phase: Phase) -> Write {
        Write::single(WriteId::new(), scope.space(), phase).with_namespace(scope.namespace())
    }

    fn create_phase(id: EntityId, name: &str) -> Phase {
        Phase::UpsertEntity {
            id,
            ty: EntityType::PERSON_ID,
            subject: FIXTURE_SUBJECT,
            session: brain_core::SessionId::DEFAULT,
            canonical: name.into(),
            attributes: EntityAttributes::empty(),
            created_at_unix_nanos: NOW,
        }
    }

    fn seed_entity(db: &MetadataDb, scope: RowScope, name: &str) -> EntityId {
        let id = EntityId::new();
        let phase = create_phase(id, name);
        let wtxn = db.write_txn().unwrap();
        apply_upsert_entity(
            &wtxn,
            &crate::apply::NamespaceTxn::same(&wtxn),
            &keys(),
            &phase,
            &write_for(scope, phase.clone()),
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// A create stores no spelling on the row: the name comes back only
    /// because the create also recorded a mention, and it comes back through
    /// the key that mention was sealed under.
    #[test]
    fn an_upsert_names_the_entity_through_its_mention_and_not_the_row() {
        let (_dir, db) = open_db();
        let id = EntityId::new();
        let phase = create_phase(id, "Alice");
        let wtxn = db.write_txn().unwrap();
        let ack = apply_upsert_entity(
            &wtxn,
            &crate::apply::NamespaceTxn::same(&wtxn),
            &keys(),
            &phase,
            &write_for(scope_a(), phase.clone()),
        )
        .unwrap();
        assert!(matches!(ack, PhaseAck::UpsertedEntity(eid) if eid == id));
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        // Rendered with the keys: the spelling is there.
        let rendered = entity_rendered_name(&rtxn, &keys(), id)
            .unwrap()
            .expect("the create's mention names the entity");
        assert_eq!(rendered.canonical_name, "Alice");

        // Rendered with a key source holding the tag key but NOT the
        // subject's data key: the entity exists and is unnamed. That is the
        // mechanism — the name is payload under a subject's key, so losing
        // the key loses the name while the identity row survives.
        let tag_only = InMemoryEntityKeys::new([0x5A; 32]);
        assert!(
            entity_rendered_name(&rtxn, &tag_only, id)
                .unwrap()
                .is_none(),
            "without the writing subject's data key the entity must be unnamed"
        );
        let unnamed = entity_get(&rtxn, &tag_only, id).unwrap().unwrap();
        assert_eq!(unnamed.id, id);
        assert_eq!(unnamed.canonical_name, None);
        assert_eq!(unnamed.created_at_unix_nanos, None);
    }

    /// An update is one more mention, and a read still renders the EARLIEST
    /// surviving one — which is what makes the second spelling an alias
    /// rather than an overwrite.
    #[test]
    fn an_update_adds_a_mention_and_the_earliest_one_still_names_the_entity() {
        let (_dir, db) = open_db();
        let id = seed_entity(&db, scope_a(), "Alice");
        let phase = Phase::UpdateEntity {
            id,
            subject: FIXTURE_SUBJECT,
            session: brain_core::SessionId::DEFAULT,
            spelling: "Alice Liddell".into(),
            attributes_blob: Vec::new(),
            at_unix_nanos: NOW + 1_000,
        };
        let wtxn = db.write_txn().unwrap();
        let ack = apply_update_entity(&wtxn, &keys(), &phase, &write_for(scope_a(), phase.clone()))
            .unwrap();
        wtxn.commit().unwrap();
        let PhaseAck::EntityUpdated { snapshot, .. } = ack else {
            panic!("expected EntityUpdated");
        };
        assert_eq!(snapshot.canonical_name.as_deref(), Some("Alice"));
        assert!(
            snapshot.aliases.iter().any(|a| a == "Alice Liddell"),
            "the later spelling is an alias, not an overwrite: {:?}",
            snapshot.aliases
        );
    }

    /// A rename promotes the new spelling to the identity tag, and the ack
    /// reports the name the read rendered before it.
    #[test]
    fn a_rename_reports_the_name_the_read_rendered_before_it() {
        let (_dir, db) = open_db();
        let id = seed_entity(&db, scope_a(), "Alice");
        let phase = Phase::RenameEntity {
            id,
            subject: FIXTURE_SUBJECT,
            session: brain_core::SessionId::DEFAULT,
            new_spelling: "Alicia".into(),
            at_unix_nanos: NOW + 1_000,
        };
        let wtxn = db.write_txn().unwrap();
        let ack = apply_rename_entity(&wtxn, &keys(), &phase, &write_for(scope_a(), phase.clone()))
            .unwrap();
        wtxn.commit().unwrap();
        let PhaseAck::EntityRenamed {
            old_canonical_name, ..
        } = ack
        else {
            panic!("expected EntityRenamed");
        };
        assert_eq!(old_canonical_name.as_deref(), Some("Alice"));
    }

    #[test]
    fn tombstone_entity_retires_the_row() {
        let (_dir, db) = open_db();
        let id = seed_entity(&db, scope_a(), "Alice");
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Entity(id),
            reason: 0,
            at_unix_nanos: NOW + 1_000,
        };
        let wtxn = db.write_txn().unwrap();
        let ack =
            apply_tombstone_entity(&wtxn, &keys(), &phase, &write_for(scope_a(), phase.clone()))
                .unwrap();
        assert!(matches!(ack, PhaseAck::Tombstoned { .. }));
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = brain_metadata::entity::ops::entity_identity_get(&rtxn, id)
            .unwrap()
            .unwrap();
        assert!(got.is_tombstoned());
    }

    // ---------------------------------------------------------------
    // Cross-tenant write isolation. A caller in tenant B must not
    // tombstone / update / rename / merge an entity owned by tenant A;
    // the mutation reads as NotFound and A's row is left untouched.
    // ---------------------------------------------------------------

    #[test]
    fn cross_tenant_tombstone_denied_and_row_untouched() {
        let (_dir, db) = open_db();
        let id = seed_entity(&db, scope_a(), "Alice");
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Entity(id),
            reason: 1,
            at_unix_nanos: NOW + 1_000,
        };
        let wtxn = db.write_txn().unwrap();
        let err =
            apply_tombstone_entity(&wtxn, &keys(), &phase, &write_for(scope_b(), phase.clone()))
                .expect_err("tenant B must not tombstone tenant A's entity");
        assert!(matches!(err, ApplyError::NotFound { what: "entity", .. }));
        drop(wtxn);

        let rtxn = db.read_txn().unwrap();
        let got = brain_metadata::entity::ops::entity_identity_get(&rtxn, id)
            .unwrap()
            .expect("A's entity present");
        assert!(!got.is_tombstoned());
    }

    #[test]
    fn cross_tenant_update_denied_and_name_untouched() {
        let (_dir, db) = open_db();
        let id = seed_entity(&db, scope_a(), "Alice");
        let phase = Phase::UpdateEntity {
            id,
            subject: FIXTURE_SUBJECT,
            session: brain_core::SessionId::DEFAULT,
            spelling: "Mallory".into(),
            attributes_blob: Vec::new(),
            at_unix_nanos: NOW + 1_000,
        };
        let wtxn = db.write_txn().unwrap();
        let err = apply_update_entity(&wtxn, &keys(), &phase, &write_for(scope_b(), phase.clone()))
            .expect_err("tenant B must not update tenant A's entity");
        assert!(matches!(err, ApplyError::NotFound { what: "entity", .. }));
        drop(wtxn);

        let rtxn = db.read_txn().unwrap();
        let got = entity_get(&rtxn, &keys(), id).unwrap().unwrap();
        assert_eq!(
            got.canonical_name.as_deref(),
            Some("Alice"),
            "A's name must be unchanged"
        );
        assert!(
            !got.aliases.iter().any(|a| a == "Mallory"),
            "B's spelling must not have become an alias of A's entity"
        );
    }

    #[test]
    fn cross_tenant_rename_denied_and_name_untouched() {
        let (_dir, db) = open_db();
        let id = seed_entity(&db, scope_a(), "Alice");
        let phase = Phase::RenameEntity {
            id,
            subject: FIXTURE_SUBJECT,
            session: brain_core::SessionId::DEFAULT,
            new_spelling: "Mallory".into(),
            at_unix_nanos: NOW + 1_000,
        };
        let wtxn = db.write_txn().unwrap();
        let err = apply_rename_entity(&wtxn, &keys(), &phase, &write_for(scope_b(), phase.clone()))
            .expect_err("tenant B must not rename tenant A's entity");
        assert!(matches!(err, ApplyError::NotFound { what: "entity", .. }));
        drop(wtxn);

        let rtxn = db.read_txn().unwrap();
        let got = entity_get(&rtxn, &keys(), id).unwrap().unwrap();
        assert_eq!(got.canonical_name.as_deref(), Some("Alice"));
    }

    #[test]
    fn cross_tenant_merge_denied_and_rows_untouched() {
        let (_dir, db) = open_db();
        let survivor = seed_entity(&db, scope_a(), "Alice");
        let merged = seed_entity(&db, scope_a(), "Alicia");
        let phase = Phase::MergeEntities {
            source: merged,
            target: survivor,
            retain_aliases: true,
            retain_attributes: true,
            at_unix_nanos: NOW + 1_000,
            confidence: 0.95,
            reason: "b-initiated".into(),
            actor: MergeActor::Space(scope_b().space_id_bytes),
            grace_seconds: 7 * 24 * 60 * 60,
        };
        let wtxn = db.write_txn().unwrap();
        let err = apply_merge_entities(&wtxn, &phase, &write_for(scope_b(), phase.clone()))
            .expect_err("tenant B must not merge tenant A's entities");
        assert!(matches!(err, ApplyError::NotFound { what: "entity", .. }));
        drop(wtxn);

        let rtxn = db.read_txn().unwrap();
        let got = brain_metadata::entity::ops::entity_identity_get(&rtxn, merged)
            .unwrap()
            .unwrap();
        assert!(got.merged_into().is_none(), "A's entity must not be merged");
    }

    #[test]
    fn same_tenant_tombstone_succeeds() {
        let (_dir, db) = open_db();
        let id = seed_entity(&db, scope_a(), "Alice");
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Entity(id),
            reason: 1,
            at_unix_nanos: NOW + 1_000,
        };
        let wtxn = db.write_txn().unwrap();
        apply_tombstone_entity(&wtxn, &keys(), &phase, &write_for(scope_a(), phase.clone()))
            .expect("same-tenant tombstone must succeed");
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = brain_metadata::entity::ops::entity_identity_get(&rtxn, id)
            .unwrap()
            .unwrap();
        assert!(got.is_tombstoned());
    }

    /// The §6b uniqueness refusal reaches the wire as a conflict, and it
    /// carries no spelling: a tag is engine-internal, and a refusal is not a
    /// surface for the name either.
    #[test]
    fn entity_faults_are_classified_for_the_wire() {
        assert!(matches!(
            entity_op_err(
                "entity_mention_record",
                brain_metadata::entity::ops::EntityOpError::NotFound(EntityId::new())
            ),
            ApplyError::NotFound { what: "entity", .. }
        ));
        let dup = entity_op_err(
            "entity_put",
            brain_metadata::entity::ops::EntityOpError::DuplicateNameTag {
                type_id: brain_core::EntityTypeId::from(1),
                existing: EntityId::new(),
            },
        );
        assert!(matches!(dup, ApplyError::Conflict(_)));
        assert!(
            !format!("{dup:?}").contains("Alice"),
            "a duplicate-tag refusal must not carry a spelling"
        );
        assert!(matches!(
            entity_op_err(
                "entity_put",
                brain_metadata::entity::ops::EntityOpError::Storage(
                    redb::StorageError::DatabaseClosed
                )
            ),
            ApplyError::Metadata(_)
        ));
    }
}
