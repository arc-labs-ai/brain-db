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
use brain_metadata::entity::trigram::TrigramOpError;
use brain_metadata::tables::entity::{EntityMetadata, ENTITIES_TABLE};
use brain_metadata::tables::entity_mention::{
    AttributeIntent, EntityKeys, MentionPayload, MentionStorageError,
};
use brain_metadata::tables::merge_review_queue::proposal_status;
use brain_planner::executor::writer::WriteRefusal;
use redb::{ReadableTable, WriteTransaction};

use super::ApplyError;
use crate::error::mention_cap_reason;
use crate::write::{Phase, PhaseAck, TombstoneTarget, Write};

/// Classifies entity mutations: a taken name is `NameTaken`, an unknown type is
/// `EntityTypeMismatch`, and an unnamed entity is `StateConflict`. Missing and
/// tombstoned rows are entity `NotFound`. Merged rows report their redirect
/// through `EntityMergeConflict`. Redb faults become `Storage` and remaining
/// engine faults become `Metadata`.
/// The exhaustive match requires classification of every new metadata variant.
fn entity_op_err(ctx: &'static str, e: EntityOpError) -> ApplyError {
    use EntityOpError as E;

    match e {
        E::NotFound(_) | E::Tombstoned(_) => ApplyError::NotFound {
            what: "entity",
            detail: format!("{ctx}: {e}"),
        },
        E::Merged { .. } => {
            ApplyError::Refused(WriteRefusal::EntityMergeConflict(format!("{ctx}: {e}")))
        }
        E::DuplicateNameTag { .. } => ApplyError::Refused(WriteRefusal::NameTaken(format!(
            "{ctx}: canonical name is taken"
        ))),
        E::UnknownEntityType(_) => {
            ApplyError::Refused(WriteRefusal::EntityTypeMismatch(format!("{ctx}: {e}")))
        }
        E::MentionCap { max, .. } => ApplyError::InvalidRequest(mention_cap_reason(max)),
        E::Unnamed(_) => ApplyError::Refused(WriteRefusal::StateConflict(format!("{ctx}: {e}"))),
        E::Storage(error) | E::TrigramOp(TrigramOpError::Storage(error)) => {
            ApplyError::storage(ctx, &error)
        }
        E::MentionStorage(MentionStorageError::Storage(error)) => ApplyError::storage(ctx, &error),
        E::Table(error) | E::TrigramOp(TrigramOpError::Table(error)) => {
            ApplyError::storage(ctx, &error)
        }
        E::MentionStorage(MentionStorageError::Table(error)) => ApplyError::storage(ctx, &error),
        E::MentionStorage(_) | E::MentionIndexCorrupt => {
            ApplyError::Invariant(format!("{ctx}: {e}"))
        }
        E::Key(_) | E::MergeRedirectCycle(_) => ApplyError::Metadata(format!("{ctx}: {e}")),
    }
}

/// Classifies merges and unmerges: merge-state and scope refusals are
/// `EntityMergeConflict`, type refusals are `EntityTypeMismatch`, and missing
/// rows are entity `NotFound`. Nested entity operations use `entity_op_err`,
/// including `NameTaken` for name collisions. Direct redb faults become
/// `Storage` and remaining engine faults become `Metadata`.
/// Refusal details include only caller-supplied IDs. The exhaustive match
/// requires classification of every new metadata variant.
fn entity_merge_op_err(ctx: &'static str, e: EntityMergeOpError) -> ApplyError {
    use EntityMergeOpError as E;

    match e {
        E::EntityNotFound(_) => ApplyError::NotFound {
            what: "entity",
            detail: format!("{ctx}: {e}"),
        },
        E::EntityOp(inner) => entity_op_err(ctx, inner),
        E::AlreadyMerged(id, _) => ApplyError::Refused(WriteRefusal::EntityMergeConflict(format!(
            "{ctx}: entity {id:?} is already merged"
        ))),
        // A TypeMismatch naming the same type on both sides refuses a merge across scopes.
        E::TypeMismatch { survivor, merged } if survivor == merged => {
            ApplyError::Refused(WriteRefusal::EntityMergeConflict(format!(
                "{ctx}: entities belong to different scopes"
            )))
        }
        E::TypeMismatch { .. } => ApplyError::Refused(WriteRefusal::EntityTypeMismatch(format!(
            "{ctx}: entities have different types"
        ))),
        E::SelfMerge
        | E::Tombstoned(_)
        | E::NotMerged(_)
        | E::LowConfidence(_)
        | E::OutOfGracePeriod
        | E::AuditMissing(_)
        | E::BoundExceeded(_) => {
            ApplyError::Refused(WriteRefusal::EntityMergeConflict(format!("{ctx}: {e}")))
        }
        E::Storage(error) | E::TrigramOp(TrigramOpError::Storage(error)) => {
            ApplyError::storage(ctx, &error)
        }
        E::Table(error) | E::TrigramOp(TrigramOpError::Table(error)) => {
            ApplyError::storage(ctx, &error)
        }
        E::EdgeOp(_) | E::EdgeKey(_) | E::StatementOp(_) => {
            ApplyError::Metadata(format!("{ctx}: {e}"))
        }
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

/// Build the mention a [`Phase::UpsertEntity`] records for a new entity, or return `None`
/// for another phase. Nonempty attribute bytes set the initial value. An empty blob leaves
/// attributes unchanged. Live apply and `EntityCreate` WAL replay use the same intent.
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
    let bytes = attributes.as_bytes();
    let payload = if bytes.is_empty() {
        MentionPayload::named(canonical.clone())
    } else {
        MentionPayload::new(canonical.clone(), AttributeIntent::Set(bytes.to_vec()))
    };
    Some((
        *id,
        MentionWrite {
            subject: *subject,
            session: *session,
            memory_id: NO_CITING_MEMORY,
            recorded_at_unix_nanos: *created_at_unix_nanos,
            payload,
        },
    ))
}

pub fn apply_upsert_entity(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let scope = brain_metadata::RowScope::new(write.namespace, write.space_id);
    let Phase::UpsertEntity { ty, .. } = phase else {
        return Err(ApplyError::PhaseMisShape("expected UpsertEntity"));
    };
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
        payload: MentionPayload::new(
            spelling.clone(),
            AttributeIntent::Set(attributes_blob.clone()),
        ),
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

    let mention = MentionWrite {
        subject: *subject,
        session: *session,
        memory_id: NO_CITING_MEMORY,
        recorded_at_unix_nanos: *at_unix_nanos,
        payload: MentionPayload::named(new_spelling.clone()),
    };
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

    use crate::apply::dispatch;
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
            subject: Some(FIXTURE_SUBJECT),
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
        apply_upsert_entity(&wtxn, &keys(), &phase, &write_for(scope, phase.clone())).unwrap();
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
        let ack = apply_upsert_entity(&wtxn, &keys(), &phase, &write_for(scope_a(), phase.clone()))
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
            subject: Some(FIXTURE_SUBJECT),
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
            subject: Some(FIXTURE_SUBJECT),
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
            subject: Some(FIXTURE_SUBJECT),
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
            subject: Some(FIXTURE_SUBJECT),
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

    #[test]
    fn merge_with_tombstoned_source_is_refused() {
        let (_dir, db) = open_db();
        let scope = scope_a();
        let target = seed_entity(&db, scope, "Alice");
        let source = seed_entity(&db, scope, "Alicia");
        let tombstone = Phase::Tombstone {
            target: TombstoneTarget::Entity(source),
            reason: 1,
            at_unix_nanos: NOW + 1,
        };
        let wtxn = db.write_txn().unwrap();
        dispatch(&wtxn, &db, &tombstone, &write_for(scope, tombstone.clone())).unwrap();
        wtxn.commit().unwrap();

        let phase = Phase::MergeEntities {
            source,
            target,
            retain_aliases: true,
            retain_attributes: true,
            at_unix_nanos: NOW + 2,
            confidence: 0.95,
            reason: "test merge".into(),
            actor: MergeActor::Space(scope.space_id_bytes),
            grace_seconds: 7 * 24 * 60 * 60,
        };
        let wtxn = db.write_txn().unwrap();
        let err = dispatch(&wtxn, &db, &phase, &write_for(scope, phase.clone())).unwrap_err();
        assert!(matches!(
            err,
            ApplyError::Refused(WriteRefusal::EntityMergeConflict(detail))
                if detail.contains(&format!("{source:?}"))
        ));
        let table = wtxn.open_table(ENTITIES_TABLE).unwrap();
        let row = table.get(&source.to_bytes()).unwrap().unwrap().value();
        assert!(row.is_tombstoned());
        assert!(row.merged_into().is_none());
        drop(table);
        drop(wtxn);

        let rtxn = db.read_txn().unwrap();
        let row = brain_metadata::entity::ops::entity_identity_get(&rtxn, source)
            .unwrap()
            .unwrap();
        assert!(row.is_tombstoned());
        assert!(row.merged_into().is_none());
    }

    #[test]
    fn dispatch_refuses_tombstoned_updates_and_merged_renames() {
        let (_dir, db) = open_db();
        let scope = scope_a();
        let retired = seed_entity(&db, scope, "Retired");
        let source = seed_entity(&db, scope, "Alice");
        let target = seed_entity(&db, scope, "Alicia");
        let wtxn = db.write_txn().unwrap();
        for phase in [
            Phase::Tombstone {
                target: TombstoneTarget::Entity(retired),
                reason: 1,
                at_unix_nanos: NOW + 1,
            },
            Phase::MergeEntities {
                source,
                target,
                retain_aliases: true,
                retain_attributes: true,
                at_unix_nanos: NOW + 2,
                confidence: 0.95,
                reason: "test merge".into(),
                actor: MergeActor::Space(scope.space_id_bytes),
                grace_seconds: 60,
            },
        ] {
            dispatch(&wtxn, &db, &phase, &write_for(scope, phase.clone())).unwrap();
        }
        wtxn.commit().unwrap();

        let update = Phase::UpdateEntity {
            id: retired,
            subject: Some(FIXTURE_SUBJECT),
            session: brain_core::SessionId::DEFAULT,
            spelling: "Retired Update".into(),
            attributes_blob: Vec::new(),
            at_unix_nanos: NOW + 3,
        };
        let rename = Phase::RenameEntity {
            id: source,
            subject: Some(FIXTURE_SUBJECT),
            session: brain_core::SessionId::DEFAULT,
            new_spelling: "Merged Rename".into(),
            at_unix_nanos: NOW + 4,
        };
        let wtxn = db.write_txn().unwrap();
        assert!(matches!(
            dispatch(&wtxn, &db, &update, &write_for(scope, update.clone())),
            Err(ApplyError::NotFound { what: "entity", .. })
        ));
        assert!(matches!(
            dispatch(&wtxn, &db, &rename, &write_for(scope, rename.clone())),
            Err(ApplyError::Refused(WriteRefusal::EntityMergeConflict(detail)))
                if detail.contains(&format!("{target:?}"))
        ));
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            brain_metadata::entity::ops::entity_mentions(&rtxn, retired)
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn create_with_taken_name_is_refused() {
        let (_dir, db) = open_db();
        let scope = scope_a();
        let existing = seed_entity(&db, scope, "Alice");
        let id = EntityId::new();
        let phase = create_phase(id, "Alice");
        let wtxn = db.write_txn().unwrap();
        let err = dispatch(&wtxn, &db, &phase, &write_for(scope, phase.clone())).unwrap_err();
        assert!(matches!(
            err,
            ApplyError::Refused(WriteRefusal::NameTaken(detail))
                if !detail.contains("Alice") && !detail.contains(&format!("{existing:?}"))
        ));
        assert!(entity_get_inside_wtxn(&wtxn, &keys(), id)
            .unwrap()
            .is_none());
    }

    #[test]
    fn unmerge_of_unmerged_entity_is_refused() {
        let (_dir, db) = open_db();
        let scope = scope_a();
        let merged = seed_entity(&db, scope, "Alice");
        let phase = Phase::UnmergeEntities {
            merged,
            actor: MergeActor::Space(scope.space_id_bytes),
            at_unix_nanos: NOW + 1,
        };
        let wtxn = db.write_txn().unwrap();
        let err = dispatch(&wtxn, &db, &phase, &write_for(scope, phase.clone())).unwrap_err();
        assert!(matches!(
            err,
            ApplyError::Refused(WriteRefusal::EntityMergeConflict(detail))
                if detail.contains(&format!("{merged:?}"))
        ));
    }

    #[test]
    fn entity_faults_are_classified_for_the_wire() {
        assert!(matches!(
            entity_op_err(
                "entity_mention_record",
                EntityOpError::NotFound(EntityId::new())
            ),
            ApplyError::NotFound { what: "entity", .. }
        ));
        assert!(matches!(
            entity_op_err(
                "entity_put",
                EntityOpError::Storage(redb::StorageError::DatabaseClosed)
            ),
            ApplyError::Storage { .. }
        ));
        assert!(matches!(
            entity_merge_op_err(
                "merge_entity",
                EntityMergeOpError::Storage(redb::StorageError::DatabaseClosed),
            ),
            ApplyError::Storage { .. }
        ));
    }
}
