//! Statement retirement, shared by the workers that retire statements.
//!
//! A statement that stops being current stops being a recall probe target:
//! its embedding and its question-bridge points leave its space's aid cache
//! and its loaded pools, so they stop consuming probe slots.

use brain_core::StatementId;
use brain_metadata::MetadataDb;

/// Retire each statement in `retired` from the space `store` holds, and
/// report how many statements were retired.
///
/// Retiring a statement that owns no vectors has no effect and does not stop
/// the rest of the batch: a statement the embed queue has not reached yet and
/// a statement that was already retired are both ordinary members of a batch.
pub(crate) fn retire_question_points(store: &MetadataDb, retired: &[StatementId]) -> usize {
    for id in retired {
        if let Err(error) = brain_planner::executor::pools::retire_statement(store, *id) {
            tracing::warn!(
                target: "brain_workers::question_bridge",
                statement_id = ?id,
                error,
                "a retired statement's aid rows were not dropped; the read path \
                 validates every hit against the statement row",
            );
        }
    }
    retired.len()
}

/// The statements that `created` replaced.
///
/// A single-valued write supersedes the prior current statement for its
/// `(subject, predicate)` inside the apply transaction, and the committed
/// replacement names its predecessor in `supersedes`. Reading the committed rows
/// back is therefore how a caller that did not perform the supersession learns
/// which statements it retired.
///
/// A write that superseded nothing contributes nothing, and a row that no longer
/// exists is skipped: a statement that cannot be read owns no probe slots this
/// caller can account for.
pub(crate) fn replaced_statement_ids(
    metadata: &MetadataDb,
    created: &[StatementId],
) -> Vec<StatementId> {
    if created.is_empty() {
        return Vec::new();
    }
    let rtxn = match metadata.read_txn() {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!(
                target: "brain_workers::question_bridge",
                error = %e,
                "read_txn failed; replaced statements keep their probe slots until the \
                 shard restarts",
            );
            return Vec::new();
        }
    };
    let mut replaced = Vec::new();
    for id in created {
        match brain_metadata::statement::statement_get(&rtxn, *id) {
            Ok(Some(row)) => {
                if let Some(prior) = row.supersedes {
                    replaced.push(prior);
                }
            }
            Ok(None) => {}
            Err(e) => {
                tracing::warn!(
                    target: "brain_workers::question_bridge",
                    statement_id = ?id,
                    error = %e,
                    "statement read-back failed; a replaced statement keeps its probe \
                     slots until the shard restarts",
                );
            }
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use super::retire_question_points;
    use brain_core::{Slot, StatementId};
    use brain_embed::VECTOR_DIM;
    use brain_planner::executor::pools::{owner_statement, with_pool, Lane};

    fn one_hot(seed: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        v[seed % VECTOR_DIM] = 1.0;
        v
    }

    /// A space store with its aid cache attached.
    fn space_store() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("rows.redb");
        let mut db = MetadataDb::open(&path).unwrap();
        db.set_aids(std::sync::Arc::new(
            brain_metadata::AidsCache::open_beside(&path).unwrap(),
        ));
        (dir, db)
    }

    /// Both slots of `id`, each with its own vector, stored in the aid cache.
    fn seed(
        store: &MetadataDb,
        id: StatementId,
        object_vector: &[f32; VECTOR_DIM],
        subject_vector: &[f32; VECTOR_DIM],
    ) {
        let aids = store.aids().unwrap();
        let wtxn = aids.write_txn().unwrap();
        brain_metadata::statement_question_put(&wtxn, id, 0, Slot::Object, object_vector).unwrap();
        brain_metadata::statement_question_put(&wtxn, id, 1, Slot::Subject, subject_vector)
            .unwrap();
        wtxn.commit().unwrap();
    }

    fn probeable(store: &MetadataDb, v: &[f32; VECTOR_DIM]) -> Vec<StatementId> {
        with_pool(store, Lane::StatementQuestion, |pool| {
            pool.search(v, 32, 64, |_| true)
                .into_iter()
                .filter(|(_, _, score)| *score > 0.5)
                .map(|(owner, _, _)| owner_statement(&owner))
                .collect()
        })
    }

    #[test]
    fn a_retired_statement_stops_coming_back_from_a_real_search() {
        let (_dir, store) = space_store();
        let retired_id = StatementId::new();
        let kept = StatementId::new();
        seed(&store, retired_id, &one_hot(0), &one_hot(1));
        seed(&store, kept, &one_hot(2), &one_hot(3));
        for (seed_at, id) in [(0, retired_id), (1, retired_id), (2, kept), (3, kept)] {
            assert!(
                probeable(&store, &one_hot(seed_at)).contains(&id),
                "each statement point must be probeable before retirement"
            );
        }

        assert_eq!(retire_question_points(&store, &[retired_id]), 1);

        for seed_at in [0, 1] {
            assert!(
                !probeable(&store, &one_hot(seed_at)).contains(&retired_id),
                "a retired statement's points must not come back from a real search"
            );
        }
        for seed_at in [2, 3] {
            assert!(probeable(&store, &one_hot(seed_at)).contains(&kept));
        }
        // And not from the durable rows either: a fresh load finds none.
        let reloaded = {
            let aids = store.aids().unwrap();
            brain_metadata::statement_question_iter_all(&aids.read_txn().unwrap()).unwrap()
        };
        assert!(reloaded.iter().all(|(id, _, _)| *id != retired_id));
    }

    #[test]
    fn a_batch_retires_every_statement_it_names_and_tolerates_strangers() {
        let (_dir, store) = space_store();
        let a = StatementId::new();
        let b = StatementId::new();
        let kept = StatementId::new();
        let no_points = StatementId::new();
        seed(&store, a, &one_hot(0), &one_hot(1));
        seed(&store, b, &one_hot(2), &one_hot(3));
        seed(&store, kept, &one_hot(4), &one_hot(5));

        assert_eq!(retire_question_points(&store, &[a, no_points, b]), 3);
        assert_eq!(
            retire_question_points(&store, &[a]),
            1,
            "a repeat is stable"
        );
        assert_eq!(retire_question_points(&store, &[]), 0);

        for (seed_at, id) in [(0, a), (1, a), (2, b), (3, b)] {
            assert!(!probeable(&store, &one_hot(seed_at)).contains(&id));
        }
        for seed_at in [4, 5] {
            assert!(probeable(&store, &one_hot(seed_at)).contains(&kept));
        }
    }

    use brain_core::{
        Entity, EntityId, EntityType, ExtractorId, PredicateId, SessionId, Statement,
        StatementKind, StatementObject, StatementValue, SubjectRef,
    };
    use brain_metadata::entity::ops::normalize_name;
    use brain_metadata::schema::predicate::predicate_intern;
    use brain_metadata::statement::statement_create;
    use brain_metadata::{MetadataDb, RowScope};
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn open_db() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb")).unwrap();
        (dir, db)
    }

    fn make_entity(db: &MetadataDb, name: &str) -> EntityId {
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
            scope(),
            &e,
            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
            SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// An Attribute-declaring, value-object predicate. `is_stateful: false`, so
    /// the supersession under test is driven by the kind, not the flag.
    fn intern_attribute_pred(db: &MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            brain_metadata::DeclScope::base("test"),
            name,
            Some(StatementKind::Attribute),
            /* object: Value */ 2,
            /* schema_version */ 1,
            "",
            /* is_stateful */ false,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// One Attribute write through the real metadata write path, declaring
    /// `valid_from` as the instant the value became true. Returns the id
    /// `statement_create` settled on.
    ///
    /// The instant is a parameter because supersession needs an ordering and
    /// nothing else supplies one. Rung 3 of the resolution ladder reads
    /// `valid_from`, and two constraints decide a chain's shape:
    ///
    /// - an EQUAL or absent pair carries no ordering, so it falls through to
    ///   rung 4 and the cell CONTESTS. Writing a corrected value at the same
    ///   instant as the value it corrects therefore replaces nothing — the
    ///   behaviour, not a gap: breaking the tie by record order would let the
    ///   record axis decide world truth;
    /// - a `valid_from` in the FUTURE of the write is a plan, not a fact
    ///   (§7a), and both claims stay current.
    ///
    /// So a chain backdates the values it replaces rather than post-dating the
    /// one that replaces them: each earlier value became true earlier, and the
    /// newest became true no later than the write.
    fn write_attribute_at(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        value: &str,
        valid_from: u64,
    ) -> StatementId {
        let mut s = Statement::new_root(
            StatementId::new(),
            StatementKind::Attribute,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(value.into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            brain_core::EvidenceRef::default(),
            ExtractorId::from(0),
            NOW,
            1,
        );
        s.valid_from_unix_nanos = Some(valid_from);
        let wtxn = db.write_txn().unwrap();
        let id = statement_create(&wtxn, scope(), SessionId::DEFAULT, &s, NOW).unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// A single write whose cell has nothing to order against.
    fn write_attribute(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        value: &str,
    ) -> StatementId {
        write_attribute_at(db, subject, predicate, value, NOW)
    }

    /// One day, so each write in a chain declares a later `valid_from` than
    /// the value it replaces.
    const DAY: u64 = 24 * 60 * 60 * 1_000_000_000;

    #[test]
    fn an_auto_superseding_write_names_the_statement_it_replaced() {
        let (_dir, db) = open_db();
        let subject = make_entity(&db, "priya");
        let predicate = intern_attribute_pred(&db, "city");

        let first = write_attribute_at(&db, subject, predicate, "Paris", NOW - DAY);
        let second = write_attribute_at(&db, subject, predicate, "Berlin", NOW);
        assert_ne!(
            first, second,
            "the second Attribute write mints its own row"
        );

        assert_eq!(
            super::replaced_statement_ids(&db, &[second]),
            vec![first],
            "an Attribute write replaces the prior current statement for its \
             subject and predicate"
        );
    }

    #[test]
    fn a_first_write_replaces_nothing() {
        let (_dir, db) = open_db();
        let subject = make_entity(&db, "arun");
        let predicate = intern_attribute_pred(&db, "team");

        let only = write_attribute(&db, subject, predicate, "platform");

        assert!(
            super::replaced_statement_ids(&db, &[only]).is_empty(),
            "the first Attribute for a subject and predicate replaces nothing"
        );
    }

    #[test]
    fn a_third_write_names_the_second_statement_not_the_chain_root() {
        // Each supersession replaces the statement that was current, so the
        // third write replaces the second — not the root of the chain.
        let (_dir, db) = open_db();
        let subject = make_entity(&db, "mira");
        let predicate = intern_attribute_pred(&db, "role");

        let first = write_attribute_at(&db, subject, predicate, "ic", NOW - 2 * DAY);
        let second = write_attribute_at(&db, subject, predicate, "lead", NOW - DAY);
        let third = write_attribute_at(&db, subject, predicate, "director", NOW);

        let replaced = super::replaced_statement_ids(&db, &[third]);
        assert_eq!(
            replaced,
            vec![second],
            "the third write replaces the second statement"
        );
        assert!(
            !replaced.contains(&first),
            "the chain root is not what a later supersession replaces"
        );
    }

    #[test]
    fn a_batch_names_every_statement_its_writes_replaced() {
        let (_dir, db) = open_db();
        let a = make_entity(&db, "alpha");
        let b = make_entity(&db, "beta");
        let predicate = intern_attribute_pred(&db, "city");

        let a1 = write_attribute_at(&db, a, predicate, "Paris", NOW - DAY);
        let b1 = write_attribute_at(&db, b, predicate, "Lisbon", NOW - DAY);
        let a2 = write_attribute_at(&db, a, predicate, "Berlin", NOW);
        let b2 = write_attribute_at(&db, b, predicate, "Porto", NOW);

        let replaced = super::replaced_statement_ids(&db, &[a2, b2]);
        assert_eq!(replaced.len(), 2, "both writes replaced a statement");
        assert!(replaced.contains(&a1));
        assert!(replaced.contains(&b1));
    }

    #[test]
    fn an_unknown_statement_id_names_nothing() {
        let (_dir, db) = open_db();
        assert!(
            super::replaced_statement_ids(&db, &[StatementId::new()]).is_empty(),
            "a statement with no row owns no probe slots to account for"
        );
    }

    #[test]
    fn an_empty_batch_reads_nothing_back() {
        let (_dir, db) = open_db();
        assert!(super::replaced_statement_ids(&db, &[]).is_empty());
    }
}
