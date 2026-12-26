//! Apply functions for relation-shaped phases.
//!
//! Covers UpsertRelation, Tombstone(Relation), and
//! Supersede(Relation).

#[cfg(test)]
use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::{Relation, RelationId};
use brain_metadata::entity::{
    duplicates::MergeProposalError, ops::EntityOpError, trigram::TrigramOpError,
};
use brain_metadata::relation::ops::{
    relation_create, relation_supersede, relation_tombstone, RelationOpError,
};
use brain_metadata::relation::types::{relation_type_intern_or_get, RelationTypeOpError};
use brain_metadata::tables::edge::EdgeOpError;
use brain_metadata::tables::entity_mention::MentionStorageError;
use brain_metadata::tables::relation::{RelationMetadata, RELATION_METADATA_TABLE};
use brain_metadata::tables::relation_type::{RelationTypeDefinition, RELATION_TYPES_TABLE};
use brain_metadata::DeclScope;
use brain_planner::executor::writer::WriteRefusal;
use redb::{ReadableTable, WriteTransaction};

use super::{ApplyError, RedbFault};
use crate::error::mention_cap_reason;
use crate::write::{
    Phase, PhaseAck, SupersedeReplacement, SupersedeTarget, TombstoneTarget, Write,
};

/// Loads the relation row in the write transaction and checks the caller's
/// exact `(namespace, space)` scope. Missing and out-of-scope rows both
/// return `NotFound`.
fn relation_scope_guard(
    wtxn: &WriteTransaction,
    id: RelationId,
    write: &Write,
) -> Result<(), ApplyError> {
    let row: Option<RelationMetadata> = {
        let t = wtxn
            .open_table(RELATION_METADATA_TABLE)
            .map_err(|e| ApplyError::storage("open relation metadata", &e))?;
        let got = t
            .get(&id.to_bytes())
            .map_err(|e| ApplyError::storage("relation lookup", &e))?;
        got.map(|g| g.value())
    };
    let caller = brain_metadata::RowScope::new(write.namespace, write.space_id);
    match row {
        Some(m) if m.scope() == caller => Ok(()),
        _ => Err(ApplyError::NotFound {
            what: "relation",
            detail: format!("{id:?}"),
        }),
    }
}

/// Incompatible redeclarations are refused as `StateConflict`. Invalid
/// identifiers are `InvalidRequest`. redb faults retain their retry
/// classification as `Storage`.
fn relation_type_op_err(ctx: &'static str, e: RelationTypeOpError) -> ApplyError {
    use RelationTypeOpError as E;
    match e {
        E::AlreadyExists { .. } => {
            ApplyError::Refused(WriteRefusal::StateConflict(format!("{ctx}: {e}")))
        }
        E::InvalidIdentifier { .. } => ApplyError::InvalidRequest(format!("{ctx}: {e}")),
        E::Storage(e) => ApplyError::storage(ctx, &e),
        E::Table(e) => ApplyError::storage(ctx, &e),
        E::IdMarkLost => ApplyError::Invariant(format!("{ctx}: {e}")),
    }
}

/// Missing relations, missing or tombstoned entities, and missing hierarchy
/// types are `NotFound` tagged "relation", "entity", and "relation_type".
/// Merged entities and duplicate names are refused as `EntityMergeConflict`
/// and `NameTaken`. Unknown relation types, invalid arguments or properties,
/// endpoint and type mismatches, hierarchy cycle or tier violations, and
/// entity type or name requirements are `InvalidRequest`. Duplicate or
/// terminal relations and cardinality violations are `Conflict`. Key faults,
/// redirect cycles, and oversized hierarchy searches are `Invariant`.
/// Declaration failures use the relation type classifier. redb faults
/// retain their retry classification as `Storage`.
fn relation_op_err(ctx: &'static str, e: RelationOpError) -> ApplyError {
    use brain_metadata::schema::hierarchy::HierarchyError as H;
    use RelationOpError as E;
    let detail = format!("{ctx}: {e}");
    match e {
        E::NotFound(_) => ApplyError::NotFound {
            what: "relation",
            detail,
        },
        E::UnknownEntity(_)
        | E::EntityOp(EntityOpError::NotFound(_) | EntityOpError::Tombstoned(_)) => {
            ApplyError::NotFound {
                what: "entity",
                detail,
            }
        }
        E::Hierarchy(H::NotFound(_)) => ApplyError::NotFound {
            what: "relation_type",
            detail,
        },
        E::AlreadyExists(_)
        | E::AlreadySuperseded(..)
        | E::AlreadyTombstoned(_)
        | E::CardinalityViolation { .. } => ApplyError::Conflict(detail),
        E::Storage(ref e)
        | E::EdgeOp(EdgeOpError::Storage(ref e))
        | E::Hierarchy(H::Storage(ref e))
        | E::EntityOp(
            EntityOpError::Storage(ref e)
            | EntityOpError::TrigramOp(TrigramOpError::Storage(ref e))
            | EntityOpError::MentionStorage(MentionStorageError::Storage(ref e))
            | EntityOpError::MergeProposal(MergeProposalError::Storage(ref e)),
        ) => ApplyError::Storage {
            fault: e.storage_fault(),
            detail,
        },
        E::Table(ref e)
        | E::EdgeOp(EdgeOpError::Table(ref e))
        | E::Hierarchy(H::Table(ref e))
        | E::EntityOp(
            EntityOpError::Table(ref e)
            | EntityOpError::TrigramOp(TrigramOpError::Table(ref e))
            | EntityOpError::MentionStorage(MentionStorageError::Table(ref e))
            | EntityOpError::MergeProposal(MergeProposalError::Table(ref e)),
        ) => ApplyError::Storage {
            fault: e.storage_fault(),
            detail,
        },
        E::UnknownRelationType(_)
        | E::InvalidArgument(_)
        | E::TypeMismatch { .. }
        | E::EndpointMismatch
        | E::EndpointTypeViolation { .. }
        | E::Properties(_)
        | E::Hierarchy(
            H::WouldCloseCycle { .. } | H::AlreadyCyclic { .. } | H::TierTooLow { .. },
        )
        | E::EntityOp(EntityOpError::UnknownEntityType(_) | EntityOpError::Unnamed(_)) => {
            ApplyError::InvalidRequest(detail)
        }
        E::EntityOp(EntityOpError::MentionCap { max, .. }) => {
            ApplyError::InvalidRequest(mention_cap_reason(max))
        }
        E::EntityOp(EntityOpError::Merged { .. }) => {
            ApplyError::Refused(WriteRefusal::EntityMergeConflict(detail))
        }
        E::EntityOp(EntityOpError::DuplicateNameTag { .. }) => ApplyError::Refused(
            WriteRefusal::NameTaken(format!("{ctx}: canonical name is taken")),
        ),
        E::RelationTypeOp(inner) => relation_type_op_err(ctx, inner),
        E::EdgeKey(_)
        | E::EdgeOp(EdgeOpError::KeyDecode(_))
        | E::Hierarchy(H::KeyDecode(_) | H::SearchTooLarge(_))
        | E::EntityOp(
            EntityOpError::Key(_)
            | EntityOpError::MergeRedirectCycle(_)
            | EntityOpError::MentionStorage(_)
            | EntityOpError::MentionIndexCorrupt
            | EntityOpError::MergeProposal(MergeProposalError::UnknownRule(_)),
        ) => ApplyError::Invariant(detail),
    }
}

pub fn apply_upsert_relation(
    wtxn: &WriteTransaction,
    keys: Option<&dyn brain_metadata::tables::entity_mention::EntityKeys>,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let scope = brain_metadata::RowScope::new(write.namespace, write.space_id);
    let Phase::UpsertRelation {
        id,
        subject,
        ty,
        session,
        from,
        to,
        polarity,
        modality,
        confidence,
        evidence_memories,
        is_symmetric,
        extractor,
        extracted_at_unix_nanos,
        properties_blob,
        valid_from_unix_nanos,
        valid_to_unix_nanos,
        relation_type_intern_hint,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected UpsertRelation"));
    };

    // Schemaless path: intern the relation_type inside this wtxn so the
    // schemaless RELATION_CREATE costs one fsync instead of two.
    // `relation_type_intern_or_get` is idempotent — concurrent writers
    // converge on the same id without conflict.
    //
    // `is_symmetric` is encoded into the relation row itself; the
    // handler reads it from the resolved row before submit when the
    // hint is `None` (strict mode). For the hint path we have to look
    // up the row's is_symmetric here because intern may have allocated
    // a fresh row with the (open-vocab) default — see the lookup
    // immediately below.
    let resolved_ty = match relation_type_intern_hint {
        None => *ty,
        Some((namespace, name)) => {
            relation_type_intern_or_get(
                wtxn,
                DeclScope::base(namespace),
                name,
                /* first_seen_lsn */ 0,
                *extracted_at_unix_nanos,
            )
            .map_err(|e| relation_type_op_err("relation_type_intern_or_get", e))?
        }
    };
    // For the schemaless hint path, the canonical `is_symmetric` lives
    // on the (possibly just-allocated) relation_type row. Re-read it so
    // a concurrent SCHEMA_UPLOAD that already adopted the qname with a
    // declared symmetry wins over the handler's open-vocab default.
    let effective_is_symmetric = if relation_type_intern_hint.is_some() {
        lookup_is_symmetric_in_wtxn(wtxn, resolved_ty)?
    } else {
        *is_symmetric
    };

    // A relation row belongs to the subject whose memory asserted it. With
    // no subject the edge is still written and its properties are refused,
    // because a property blob with no subject has no key an erasure reaches.
    // In the knowledge space the row belongs to the tenant instead: whoever
    // wrote it, it names no end user and seals under the space-level key.
    let attribution = match (subject, keys) {
        (_, Some(k)) if scope.is_knowledge_space() => {
            brain_metadata::tables::relation::RelationAttribution::Tenant { keys: k }
        }
        (Some(s), Some(k)) => brain_metadata::tables::relation::RelationAttribution::Subject {
            subject: *s,
            keys: k,
        },
        _ => brain_metadata::tables::relation::RelationAttribution::Unattributed,
    };
    let relation = Relation {
        asserted_by: attribution.subject(),
        polarity: *polarity,
        modality: *modality,
        properties_blob: properties_blob.clone(),
        valid_from_unix_nanos: *valid_from_unix_nanos,
        valid_to_unix_nanos: *valid_to_unix_nanos,
        ..Relation::new_root(
            *id,
            resolved_ty,
            *from,
            *to,
            *confidence,
            evidence_memories.clone(),
            *extractor,
            *extracted_at_unix_nanos,
            effective_is_symmetric,
        )
    };
    let stored_id = relation_create(
        wtxn,
        scope,
        &attribution,
        *session,
        &relation,
        *extracted_at_unix_nanos,
    )
    .map_err(|e| relation_op_err("relation_create", e))?;
    // Ack the row `relation_create` actually settled on, not the phase's
    // minted id: the function has three exits — a fresh insert at the
    // minted id, a cardinality supersession, and a content-dedup no-op
    // that keeps a pre-existing identical active `(from, type, to)` edge
    // and returns ITS id. Acking the minted id on the dedup path would
    // hand the client a relation_id that names no stored row.
    Ok(PhaseAck::UpsertedRelation(stored_id, 1))
}

/// Read `is_symmetric` for a `RelationTypeId` inside a write txn.
/// Used when the schemaless intern path didn't have a pre-resolved
/// relation_type row.
fn lookup_is_symmetric_in_wtxn(
    wtxn: &WriteTransaction,
    ty: brain_core::RelationTypeId,
) -> Result<bool, ApplyError> {
    let t = wtxn
        .open_table(RELATION_TYPES_TABLE)
        .map_err(|e| ApplyError::storage("open relation_types", &e))?;
    let row = t
        .get(&ty.raw())
        .map_err(|e| ApplyError::storage("relation_types lookup", &e))?;
    let row: RelationTypeDefinition = row
        .ok_or_else(|| ApplyError::Invariant(format!("relation_type {ty:?} missing after intern")))?
        .value();
    Ok(row.to_relation_type().is_symmetric)
}

pub fn apply_supersede_relation(
    wtxn: &WriteTransaction,
    keys: Option<&dyn brain_metadata::tables::entity_mention::EntityKeys>,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let scope = brain_metadata::RowScope::new(write.namespace, write.space_id);
    let Phase::Supersede {
        target,
        replacement,
        subject,
        at_unix_nanos,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected Supersede"));
    };
    let SupersedeTarget::Relation(old_id) = target else {
        return Err(ApplyError::PhaseMisShape("expected Supersede(Relation)"));
    };
    let SupersedeReplacement::Relation(new_relation) = replacement else {
        return Err(ApplyError::PhaseMisShape(
            "expected Supersede with Relation replacement",
        ));
    };
    // Wall: the caller must own the row it supersedes. `relation_supersede`
    // re-checks this too (defense in depth); guarding here keeps the write
    // from touching any table when the target is foreign / absent.
    relation_scope_guard(wtxn, *old_id, write)?;
    // Explicit RELATION_SUPERSEDE carries no session on the phase; the
    // replacement row carries no session. A knowledge-space row
    // belongs to the tenant, so it names no end user whoever wrote it.
    let attribution = match (subject, keys) {
        (_, Some(k)) if scope.is_knowledge_space() => {
            brain_metadata::tables::relation::RelationAttribution::Tenant { keys: k }
        }
        (Some(s), Some(k)) => brain_metadata::tables::relation::RelationAttribution::Subject {
            subject: *s,
            keys: k,
        },
        _ => brain_metadata::tables::relation::RelationAttribution::Unattributed,
    };
    // The replacement is stored under this attribution, so it carries this
    // subject — not whatever the handler left on the phase's relation.
    let replacement_row = Relation {
        asserted_by: attribution.subject(),
        ..new_relation.as_ref().clone()
    };
    relation_supersede(
        wtxn,
        scope,
        &attribution,
        brain_core::SessionId::NONE,
        *old_id,
        &replacement_row,
        *at_unix_nanos,
    )
    .map_err(|e| relation_op_err("relation_supersede", e))?;
    Ok(PhaseAck::Superseded(*target, replacement.id()))
}

pub fn apply_tombstone_relation(
    wtxn: &WriteTransaction,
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
    let TombstoneTarget::Relation(id) = target else {
        return Err(ApplyError::PhaseMisShape("expected Tombstone(Relation)"));
    };
    relation_scope_guard(wtxn, *id, write)?;
    relation_tombstone(wtxn, *id, *at_unix_nanos)
        .map_err(|e| relation_op_err("relation_tombstone", e))?;
    Ok(PhaseAck::Tombstoned {
        target: *target,
        tombstoned_at_unix_nanos: *at_unix_nanos,
    })
}

#[cfg(all(test, not(miri)))]
mod tenant_wall_tests {
    //! Cross-tenant write isolation for the relation apply path. A caller
    //! in tenant B must not tombstone / supersede a relation owned by
    //! tenant A; the mutation reads as NotFound and A's row is untouched.
    use super::*;
    use brain_core::{
        Cardinality, Entity, EntityId, EntityType, ExtractorId, RelationTypeId, SessionId,
    };
    use brain_metadata::entity::ops::normalize_name;
    use brain_metadata::relation::ops::{relation_create, relation_get};
    use brain_metadata::relation::types::relation_type_intern;
    use brain_metadata::{MetadataDb, RowScope};
    use tempfile::TempDir;

    use crate::write::{
        Phase, SupersedeReplacement, SupersedeTarget, TombstoneTarget, Write, WriteId,
    };

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn scope_a() -> RowScope {
        RowScope::from_bytes(1, [0xA1; 16])
    }
    fn scope_b() -> RowScope {
        RowScope::from_bytes(2, [0xB2; 16])
    }

    fn open_db() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        (dir, db)
    }

    fn write_for(scope: RowScope, phase: Phase) -> Write {
        Write::single(WriteId::new(), scope.space(), phase).with_namespace(scope.namespace())
    }

    fn make_entity(db: &MetadataDb, scope: RowScope, name: &str) -> EntityId {
        let id = EntityId::new();
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            NOW,
        );
        let wtxn = db.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &e,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_type(db: &MetadataDb, name: &str) -> RelationTypeId {
        let wtxn = db.write_txn().unwrap();
        let id = relation_type_intern(
            &wtxn,
            DeclScope::base("test"),
            name,
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn fresh_rel(ty: RelationTypeId, from: EntityId, to: EntityId) -> Relation {
        Relation::new_root(
            RelationId::new(),
            ty,
            from,
            to,
            0.9,
            vec![],
            ExtractorId::from(0),
            NOW,
            false,
        )
    }

    /// Seed a current relation owned by tenant A. Returns (id, type, from, to).
    fn seed_a(db: &MetadataDb) -> (RelationId, RelationTypeId, EntityId, EntityId) {
        let from = make_entity(db, scope_a(), "ada");
        let to = make_entity(db, scope_a(), "charles");
        let ty = intern_type(db, "knows");
        let r = fresh_rel(ty, from, to);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            scope_a(),
            &brain_metadata::tables::relation::RelationAttribution::Unattributed,
            SessionId::NONE,
            &r,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        (r.id, ty, from, to)
    }

    #[test]
    fn cross_tenant_tombstone_denied_and_row_untouched() {
        let (_dir, db) = open_db();
        let (id, _, _, _) = seed_a(&db);
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Relation(id),
            reason: 0,
            at_unix_nanos: NOW + 1_000,
        };
        let wtxn = db.write_txn().unwrap();
        let err = apply_tombstone_relation(&wtxn, &phase, &write_for(scope_b(), phase.clone()))
            .expect_err("tenant B must not tombstone tenant A's relation");
        assert!(matches!(
            err,
            ApplyError::NotFound {
                what: "relation",
                ..
            }
        ));
        drop(wtxn);

        let rtxn = db.read_txn().unwrap();
        let got = relation_get(&rtxn, id)
            .unwrap()
            .expect("A's relation present");
        assert!(!got.tombstoned, "A's relation must not be tombstoned");
    }

    #[test]
    fn cross_tenant_supersede_denied_no_row_in_victim_scope() {
        let (_dir, db) = open_db();
        let (old_id, ty, from, to) = seed_a(&db);
        let replacement = fresh_rel(ty, from, to);
        let new_id = replacement.id;
        let phase = Phase::Supersede {
            target: SupersedeTarget::Relation(old_id),
            replacement: SupersedeReplacement::Relation(Box::new(replacement)),
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            at_unix_nanos: NOW + 1_000,
        };
        let wtxn = db.write_txn().unwrap();
        let err = apply_supersede_relation(
            &wtxn,
            Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
            &phase,
            &write_for(scope_b(), phase.clone()),
        )
        .expect_err("tenant B must not supersede tenant A's relation");
        assert!(matches!(
            err,
            ApplyError::NotFound {
                what: "relation",
                ..
            }
        ));
        drop(wtxn);

        let rtxn = db.read_txn().unwrap();
        let old_got = relation_get(&rtxn, old_id).unwrap().unwrap();
        assert!(
            old_got.superseded_by.is_none() && !old_got.tombstoned,
            "A's relation must stay current"
        );
        assert!(
            relation_get(&rtxn, new_id).unwrap().is_none(),
            "no B-authored replacement may land in A's scope"
        );
    }

    #[test]
    fn same_tenant_tombstone_succeeds() {
        let (_dir, db) = open_db();
        let (id, _, _, _) = seed_a(&db);
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Relation(id),
            reason: 0,
            at_unix_nanos: NOW + 1_000,
        };
        let wtxn = db.write_txn().unwrap();
        apply_tombstone_relation(&wtxn, &phase, &write_for(scope_a(), phase.clone()))
            .expect("same-tenant tombstone must succeed");
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = relation_get(&rtxn, id).unwrap().unwrap();
        assert!(got.tombstoned, "same-tenant tombstone must apply");
    }
}

#[cfg(all(test, not(miri)))]
mod content_dedup_tests {
    //! Re-asserting a byte-identical `(from, type, to)` edge is
    //! idempotent: `relation_create` keeps the edge it already has and
    //! writes nothing. The ack has to carry that pre-existing edge's
    //! id. Acking the phase's own minted id instead hands the client a
    //! `relation_id` that names no stored row — and because the
    //! relation handler does no post-commit read-back, the write still
    //! reports success, so the phantom id only surfaces much later on a
    //! RELATION_GET that cannot find it.
    use super::*;
    use brain_core::{Entity, EntityId, EntityType, ExtractorId, RelationTypeId, SessionId};
    use brain_metadata::entity::ops::normalize_name;
    use brain_metadata::relation::ops::relation_get;
    use brain_metadata::RowScope;
    use tempfile::TempDir;

    use crate::write::{Phase, PhaseAck, Write, WriteId};

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn scope() -> RowScope {
        RowScope::from_bytes(1, [0xD4; 16])
    }

    /// A fresh phase for the same `(from, knows, to)` edge. Each call
    /// mints its own phase id, exactly as a repeated client request
    /// does.
    fn upsert_phase(ty: RelationTypeId, from: EntityId, to: EntityId) -> Phase {
        Phase::UpsertRelation {
            id: RelationId::new(),
            ty,
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::NONE,
            from,
            to,
            polarity: Polarity::Affirmed,
            modality: Modality::Actual,
            confidence: 0.9,
            evidence_memories: Vec::new(),
            is_symmetric: false,
            extractor: ExtractorId::from(0),
            extracted_at_unix_nanos: NOW,
            properties_blob: Vec::new(),
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            relation_type_intern_hint: None,
        }
    }

    fn minted_id(phase: &Phase) -> RelationId {
        match phase {
            Phase::UpsertRelation { id, .. } => *id,
            _ => unreachable!("built as UpsertRelation"),
        }
    }

    #[test]
    fn repeating_an_identical_edge_acks_the_relation_that_already_exists() {
        let dir = TempDir::new().unwrap();
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let scope = scope();

        let put_entity = |name: &str| {
            let id = EntityId::new();
            let wtxn = db.write_txn().unwrap();
            let e = Entity::new_active(
                id,
                EntityType::PERSON_ID,
                name.into(),
                normalize_name(name),
                NOW,
            );
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                scope,
                &e,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
            id
        };
        let from = put_entity("ada");
        let to = put_entity("grace");

        // An interned (open-vocab) relation type is ManyToMany, so no
        // cardinality conflict catches the repeat and content dedup is
        // the only thing that collapses it.
        let ty = {
            let wtxn = db.write_txn().unwrap();
            let id = relation_type_intern_or_get(&wtxn, DeclScope::base("test"), "knows", 0, NOW)
                .unwrap();
            wtxn.commit().unwrap();
            id
        };

        let apply = |phase: &Phase| -> RelationId {
            let write = Write::single(WriteId::new(), scope.space(), phase.clone())
                .with_namespace(scope.namespace());
            let wtxn = db.write_txn().unwrap();
            let ack =
                apply_upsert_relation(&wtxn, None, phase, &write).expect("apply must succeed");
            wtxn.commit().unwrap();
            match ack {
                PhaseAck::UpsertedRelation(id, _) => id,
                other => panic!("expected an UpsertedRelation ack, got {other:?}"),
            }
        };

        let first_phase = upsert_phase(ty, from, to);
        let second_phase = upsert_phase(ty, from, to);
        assert_ne!(
            minted_id(&first_phase),
            minted_id(&second_phase),
            "the two attempts must mint distinct phase ids"
        );

        let first = apply(&first_phase);
        let second = apply(&second_phase);

        assert_eq!(
            first, second,
            "the repeat must ack the existing edge's id, not its own minted id"
        );
        assert_ne!(
            second,
            minted_id(&second_phase),
            "the dedup no-op wrote no row at the second phase's minted id"
        );
        let rtxn = db.read_txn().unwrap();
        assert!(
            relation_get(&rtxn, second).unwrap().is_some(),
            "the acked id must resolve to a stored relation"
        );
    }
}

#[cfg(all(test, not(miri)))]
mod missing_endpoint_tests {
    //! A relation create naming an endpoint entity that does not exist is the
    //! caller's mistake and can never succeed on a retry, so it must leave the
    //! apply path as a not-found. Classifying it as `ApplyError::Metadata`
    //! makes it `WriterError::Internal`, so the client sees a retryable 5xx
    //! and retries forever.
    use super::*;
    use brain_core::{Entity, EntityId, EntityType, ExtractorId, RelationTypeId, SessionId};
    use brain_metadata::entity::ops::normalize_name;
    use brain_metadata::{MetadataDb, RowScope};
    use tempfile::TempDir;

    use crate::write::{Phase, Write, WriteId};

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn scope() -> RowScope {
        RowScope::from_bytes(1, [0xD4; 16])
    }

    fn upsert_phase(ty: RelationTypeId, from: EntityId, to: EntityId) -> Phase {
        Phase::UpsertRelation {
            id: RelationId::new(),
            ty,
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::NONE,
            from,
            to,
            polarity: Polarity::Affirmed,
            modality: Modality::Actual,
            confidence: 0.9,
            evidence_memories: Vec::new(),
            is_symmetric: false,
            extractor: ExtractorId::from(0),
            extracted_at_unix_nanos: NOW,
            properties_blob: Vec::new(),
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            relation_type_intern_hint: None,
        }
    }

    fn put_entity(db: &MetadataDb, name: &str) -> EntityId {
        let scope = scope();
        let id = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            NOW,
        );
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &e,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_type(db: &MetadataDb) -> RelationTypeId {
        let wtxn = db.write_txn().unwrap();
        let id =
            relation_type_intern_or_get(&wtxn, DeclScope::base("test"), "knows", 0, NOW).unwrap();
        wtxn.commit().unwrap();
        id
    }

    #[test]
    fn dispatch_refuses_invalid_relation_type_intern_hint() {
        let dir = TempDir::new().unwrap();
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let mut phase = upsert_phase(RelationTypeId::from(0), EntityId::new(), EntityId::new());
        let Phase::UpsertRelation {
            relation_type_intern_hint,
            ..
        } = &mut phase
        else {
            unreachable!("fixture builds UpsertRelation")
        };
        *relation_type_intern_hint = Some(("test".into(), String::new()));
        let scope = scope();
        let write = Write::single(WriteId::new(), scope.space(), phase.clone())
            .with_namespace(scope.namespace());
        let wtxn = db.statement_write_txn().unwrap();
        assert!(matches!(
            crate::apply::dispatch(&wtxn, &db, &phase, &write),
            Err(ApplyError::InvalidRequest(_))
        ));
    }

    #[test]
    fn missing_from_entity_is_not_found() {
        let dir = TempDir::new().unwrap();
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let scope = scope();
        let to = put_entity(&db, "grace");
        let from = EntityId::new();
        let ty = intern_type(&db);
        let phase = upsert_phase(ty, from, to);
        let write = Write::single(WriteId::new(), scope.space(), phase.clone())
            .with_namespace(scope.namespace());
        let wtxn = db.write_txn().unwrap();
        let err = apply_upsert_relation(&wtxn, None, &phase, &write)
            .expect_err("a missing from entity must be rejected as not found");
        assert!(
            matches!(err, ApplyError::NotFound { what: "entity", .. }),
            "a missing from entity must surface as a not-found so the client does not retry"
        );
        assert!(
            !matches!(err, ApplyError::Metadata(_)),
            "a missing from entity must not become an internal retryable error"
        );
    }

    #[test]
    fn missing_to_entity_is_not_found() {
        let dir = TempDir::new().unwrap();
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let scope = scope();
        let from = put_entity(&db, "ada");
        let to = EntityId::new();
        let ty = intern_type(&db);
        let phase = upsert_phase(ty, from, to);
        let write = Write::single(WriteId::new(), scope.space(), phase.clone())
            .with_namespace(scope.namespace());
        let wtxn = db.write_txn().unwrap();
        let err = apply_upsert_relation(&wtxn, None, &phase, &write)
            .expect_err("a missing to entity must be rejected as not found");
        assert!(
            matches!(err, ApplyError::NotFound { what: "entity", .. }),
            "a missing to entity must surface as a not-found so the client does not retry"
        );
        assert!(
            !matches!(err, ApplyError::Metadata(_)),
            "a missing to entity must not become an internal retryable error"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{EntityId, EntityTypeId, RelationTypeId};

    #[test]
    fn relation_entity_lifecycle_errors_are_classified() {
        let id = EntityId::new();
        assert!(matches!(
            relation_op_err(
                "relation_create",
                RelationOpError::EntityOp(EntityOpError::Tombstoned(id))
            ),
            ApplyError::NotFound { what: "entity", .. }
        ));
        assert!(matches!(
            relation_op_err(
                "relation_create",
                RelationOpError::EntityOp(EntityOpError::Merged {
                    id,
                    into: EntityId::new(),
                })
            ),
            ApplyError::Refused(WriteRefusal::EntityMergeConflict(_))
        ));
    }

    #[test]
    fn relation_type_redeclaration_is_a_state_conflict() {
        use brain_core::Cardinality;
        use brain_metadata::relation::types::relation_type_intern;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let wtxn = db.write_txn().unwrap();
        let declare = |symmetric| {
            relation_type_intern(
                &wtxn,
                DeclScope::base("test"),
                "knows",
                None,
                None,
                Cardinality::ManyToMany,
                symmetric,
                1,
                "",
                1,
            )
        };

        declare(false).unwrap();
        let error = declare(true).unwrap_err();
        assert!(matches!(
            relation_type_op_err("relation_type_intern", error),
            ApplyError::Refused(WriteRefusal::StateConflict(_))
        ));
    }

    /// Every relation refusal the caller can fix must leave the apply layer as
    /// an invalid request. Flattened into `Metadata` it becomes an engine
    /// fault on the wire, in a category clients retry — against a write that
    /// is refused identically every time.
    #[test]
    fn caller_fixable_relation_faults_are_invalid_requests() {
        let cases = [
            RelationOpError::UnknownRelationType(RelationTypeId::from(7)),
            RelationOpError::InvalidArgument("confidence out of range"),
            RelationOpError::TypeMismatch {
                old: RelationTypeId::from(1),
                new: RelationTypeId::from(2),
            },
            RelationOpError::EndpointMismatch,
            RelationOpError::EndpointTypeViolation {
                side: "from",
                entity: EntityId::from_bytes([0; 16]),
                expected: EntityTypeId::from(4),
                actual: EntityTypeId::from(5),
            },
        ];
        for case in cases {
            let rendered = case.to_string();
            let mapped = relation_op_err("relation_create", case);
            assert!(
                matches!(mapped, ApplyError::InvalidRequest(_)),
                "{rendered} must classify as an invalid request, got {mapped:?}"
            );
        }
    }
}

#[cfg(all(test, not(miri)))]
mod subject_tests {
    //! A relation row belongs to the subject whose memory asserted it. The
    //! domain `Relation.subject` and the stored row must agree in both
    //! directions through the apply path, and the refusal of properties with
    //! no contributing subject must stay reachable from it.
    use super::*;
    use brain_core::{Cardinality, Entity, EntityId, EntityType, ExtractorId, RelationTypeId};
    use brain_core::{Relation, SessionId};
    use brain_metadata::entity::ops::normalize_name;
    use brain_metadata::relation::ops::relation_get;
    use brain_metadata::relation::types::relation_type_intern;
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::{MetadataDb, RowScope};
    use tempfile::TempDir;

    use crate::write::{Phase, SupersedeReplacement, SupersedeTarget, Write, WriteId};

    const NOW: u64 = 1_700_000_000_000_000_000;
    const PROPERTIES: &[u8] = b"{\"since\":2020}";

    fn scope() -> RowScope {
        RowScope::from_bytes(1, [0xC3; 16])
    }

    fn write_for(phase: Phase) -> Write {
        write_in(scope(), phase)
    }

    fn write_in(scope: RowScope, phase: Phase) -> Write {
        Write::single(WriteId::new(), scope.space(), phase).with_namespace(scope.namespace())
    }

    fn knowledge_scope() -> RowScope {
        RowScope::from_bytes(1, brain_metadata::knowledge_space(1))
    }

    struct Fixture {
        _dir: TempDir,
        db: MetadataDb,
        ty: RelationTypeId,
        from: EntityId,
        to: EntityId,
    }

    fn fixture() -> Fixture {
        fixture_in(scope())
    }

    /// Entities and the relation type, planted in `scope`. A knowledge-space
    /// entity names no end user, so its mention carries none.
    fn fixture_in(scope: RowScope) -> Fixture {
        let dir = TempDir::new().unwrap();
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let wtxn = db.write_txn().unwrap();
        let put = |name: &str| {
            let id = EntityId::new();
            let e = Entity::new_active(
                id,
                EntityType::PERSON_ID,
                name.into(),
                normalize_name(name),
                NOW,
            );
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &fixture_entity_keys(),
                scope,
                &e,
                (!scope.is_knowledge_space()).then_some(FIXTURE_SUBJECT),
                SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            id
        };
        let from = put("ada");
        let to = put("charles");
        let ty = relation_type_intern(
            &wtxn,
            DeclScope::base("test"),
            "knows",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        Fixture {
            _dir: dir,
            db,
            ty,
            from,
            to,
        }
    }

    fn upsert(f: &Fixture, subject: Option<brain_core::SubjectId>, props: &[u8]) -> Phase {
        Phase::UpsertRelation {
            id: RelationId::new(),
            ty: f.ty,
            subject,
            session: SessionId::NONE,
            from: f.from,
            to: f.to,
            polarity: Polarity::Affirmed,
            modality: Modality::Actual,
            confidence: 0.9,
            evidence_memories: Vec::new(),
            is_symmetric: false,
            extractor: ExtractorId::from(0),
            extracted_at_unix_nanos: NOW,
            properties_blob: props.to_vec(),
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            relation_type_intern_hint: None,
        }
    }

    fn stored(f: &Fixture, id: RelationId) -> Relation {
        let rtxn = f.db.read_txn().unwrap();
        relation_get(&rtxn, id).unwrap().expect("row stored")
    }

    #[test]
    fn a_relation_asserted_by_a_subject_reads_back_with_that_subject() {
        let f = fixture();
        let phase = upsert(&f, Some(FIXTURE_SUBJECT), PROPERTIES);
        let wtxn = f.db.write_txn().unwrap();
        let ack = apply_upsert_relation(
            &wtxn,
            Some(&fixture_entity_keys()),
            &phase,
            &write_for(phase.clone()),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let PhaseAck::UpsertedRelation(id, _) = ack else {
            panic!("expected UpsertedRelation")
        };

        let got = stored(&f, id);
        assert_eq!(got.asserted_by, Some(FIXTURE_SUBJECT));
    }

    #[test]
    fn a_relation_with_no_key_source_is_stored_unattributed() {
        let f = fixture();
        let phase = upsert(&f, Some(FIXTURE_SUBJECT), &[]);
        let wtxn = f.db.write_txn().unwrap();
        let ack = apply_upsert_relation(&wtxn, None, &phase, &write_for(phase.clone())).unwrap();
        wtxn.commit().unwrap();
        let PhaseAck::UpsertedRelation(id, _) = ack else {
            panic!("expected UpsertedRelation")
        };

        // The edge is written, and the domain value agrees with the row: the
        // row names no subject, so neither does the relation.
        assert_eq!(stored(&f, id).asserted_by, None);
    }

    #[test]
    fn properties_with_no_contributing_subject_are_still_refused() {
        let f = fixture();
        // The phase names a subject but there is no key source to seal under,
        // so the write is unattributed and carries a property blob.
        let phase = upsert(&f, Some(FIXTURE_SUBJECT), PROPERTIES);
        let wtxn = f.db.write_txn().unwrap();
        let err = apply_upsert_relation(&wtxn, None, &phase, &write_for(phase.clone()))
            .expect_err("properties with no subject key must be refused");
        drop(wtxn);

        match err {
            ApplyError::InvalidRequest(detail) => assert!(
                detail.contains("need a contributing subject"),
                "wrong refusal: {detail}"
            ),
            other => panic!("expected the properties refusal, got {other:?}"),
        }
        let Phase::UpsertRelation { id, .. } = &phase else {
            unreachable!()
        };
        let rtxn = f.db.read_txn().unwrap();
        assert!(
            relation_get(&rtxn, *id).unwrap().is_none(),
            "a refused write stores no row"
        );
    }

    #[test]
    fn superseding_a_relation_that_has_properties_succeeds_and_keeps_the_subject() {
        let f = fixture();
        let first = upsert(&f, Some(FIXTURE_SUBJECT), PROPERTIES);
        let wtxn = f.db.write_txn().unwrap();
        let PhaseAck::UpsertedRelation(old_id, _) = apply_upsert_relation(
            &wtxn,
            Some(&fixture_entity_keys()),
            &first,
            &write_for(first.clone()),
        )
        .unwrap() else {
            panic!("expected UpsertedRelation")
        };
        wtxn.commit().unwrap();

        // The handler builds the replacement with `new_root`, which names no
        // subject; the phase carries it.
        let mut replacement = Relation::new_root(
            RelationId::new(),
            f.ty,
            f.from,
            f.to,
            0.8,
            vec![],
            ExtractorId::from(0),
            NOW + 1,
            false,
        );
        replacement.properties_blob = PROPERTIES.to_vec();
        let new_id = replacement.id;
        let phase = Phase::Supersede {
            target: SupersedeTarget::Relation(old_id),
            replacement: SupersedeReplacement::Relation(Box::new(replacement)),
            subject: Some(FIXTURE_SUBJECT),
            at_unix_nanos: NOW + 2,
        };
        let wtxn = f.db.write_txn().unwrap();
        apply_supersede_relation(
            &wtxn,
            Some(&fixture_entity_keys()),
            &phase,
            &write_for(phase.clone()),
        )
        .expect("a supersede of a relation with properties must not be refused");
        wtxn.commit().unwrap();

        assert_eq!(stored(&f, new_id).asserted_by, Some(FIXTURE_SUBJECT));
        assert_eq!(stored(&f, old_id).asserted_by, Some(FIXTURE_SUBJECT));
    }

    /// A knowledge-space key can carry a nonzero user id. The row still
    /// belongs to the tenant, so the write must not be refused for naming that
    /// user and must not store it.
    #[test]
    fn a_knowledge_space_relation_names_no_subject_whoever_wrote_it() {
        let scope = knowledge_scope();
        let f = fixture_in(scope);
        let phase = upsert(&f, Some(FIXTURE_SUBJECT), PROPERTIES);
        let wtxn = f.db.write_txn().unwrap();
        let ack = apply_upsert_relation(
            &wtxn,
            Some(&fixture_entity_keys()),
            &phase,
            &write_in(scope, phase.clone()),
        )
        .expect("a knowledge-space relation must not be refused for the user id");
        wtxn.commit().unwrap();
        let PhaseAck::UpsertedRelation(id, _) = ack else {
            panic!("expected UpsertedRelation")
        };

        assert_eq!(stored(&f, id).asserted_by, None);
    }

    #[test]
    fn superseding_a_knowledge_space_relation_names_no_subject() {
        let scope = knowledge_scope();
        let f = fixture_in(scope);
        let first = upsert(&f, None, PROPERTIES);
        let wtxn = f.db.write_txn().unwrap();
        let PhaseAck::UpsertedRelation(old_id, _) = apply_upsert_relation(
            &wtxn,
            Some(&fixture_entity_keys()),
            &first,
            &write_in(scope, first.clone()),
        )
        .unwrap() else {
            panic!("expected UpsertedRelation")
        };
        wtxn.commit().unwrap();

        let mut replacement = Relation::new_root(
            RelationId::new(),
            f.ty,
            f.from,
            f.to,
            0.8,
            vec![],
            ExtractorId::from(0),
            NOW + 1,
            false,
        );
        replacement.properties_blob = PROPERTIES.to_vec();
        let new_id = replacement.id;
        let phase = Phase::Supersede {
            target: SupersedeTarget::Relation(old_id),
            replacement: SupersedeReplacement::Relation(Box::new(replacement)),
            subject: Some(FIXTURE_SUBJECT),
            at_unix_nanos: NOW + 2,
        };
        let wtxn = f.db.write_txn().unwrap();
        apply_supersede_relation(
            &wtxn,
            Some(&fixture_entity_keys()),
            &phase,
            &write_in(scope, phase.clone()),
        )
        .expect("a knowledge-space supersede must not be refused for the user id");
        wtxn.commit().unwrap();

        assert_eq!(stored(&f, new_id).asserted_by, None);
    }
}
