//! Question-bridge retirement, shared by the workers that retire statements.
//!
//! A statement that stops being current stops being a recall probe target. Its
//! question points must be tombstoned in the per-shard pool or they keep
//! consuming probe slots: the retrieval path fetches a fixed width, filters
//! retired statements out and truncates, so a point left behind is a slot
//! nothing refills until the shard restarts.

use brain_core::StatementId;
use brain_index::statement_question_hnsw::StatementQuestionHnswIndex;
use brain_metadata::MetadataDb;
use parking_lot::RwLock;

/// Tombstone every question point owned by each statement in `retired`, and
/// report how many statements were retired.
///
/// Retiring a statement that owns no question points has no effect and does not
/// stop the rest of the batch: a statement the embed queue has not reached yet
/// and a statement that was already retired are both ordinary members of a
/// batch.
pub fn retire_question_points(
    bridge: &RwLock<StatementQuestionHnswIndex>,
    retired: &[StatementId],
) -> usize {
    if retired.is_empty() {
        return 0;
    }
    let mut index = bridge.write();
    for id in retired {
        index.mark_statement_tombstoned(*id);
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
pub fn replaced_statement_ids(metadata: &MetadataDb, created: &[StatementId]) -> Vec<StatementId> {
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
    use brain_index::statement_question_hnsw::{
        statement_question_default_params, StatementQuestionHnswIndex,
    };
    use parking_lot::RwLock;

    fn one_hot(seed: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        v[seed % VECTOR_DIM] = 1.0;
        v
    }

    fn pool() -> RwLock<StatementQuestionHnswIndex> {
        RwLock::new(StatementQuestionHnswIndex::new(statement_question_default_params()).unwrap())
    }

    /// Both slots of `id`, each with its own vector, so every point the statement owns is independently probeable.
    fn seed(
        pool: &RwLock<StatementQuestionHnswIndex>,
        id: StatementId,
        object_vector: &[f32; VECTOR_DIM],
        subject_vector: &[f32; VECTOR_DIM],
    ) {
        let mut idx = pool.write();
        idx.insert(id, Slot::Object, object_vector);
        idx.insert(id, Slot::Subject, subject_vector);
    }

    fn probeable(
        pool: &RwLock<StatementQuestionHnswIndex>,
        v: &[f32; VECTOR_DIM],
    ) -> Vec<StatementId> {
        pool.read()
            .search(v, 32)
            .expect("question-bridge search")
            .into_iter()
            .map(|(id, _slot, _sim)| id)
            .collect()
    }

    #[test]
    fn a_retired_statement_stops_coming_back_from_a_real_search() {
        let pool = pool();
        let retired_id = StatementId::new();
        let kept = StatementId::new();
        let retired_object = one_hot(0);
        let retired_subject = one_hot(1);
        let kept_object = one_hot(2);
        let kept_subject = one_hot(3);
        seed(&pool, retired_id, &retired_object, &retired_subject);
        seed(&pool, kept, &kept_object, &kept_subject);
        for (vector, id) in [
            (&retired_object, retired_id),
            (&retired_subject, retired_id),
            (&kept_object, kept),
            (&kept_subject, kept),
        ] {
            assert!(
                probeable(&pool, vector).contains(&id),
                "each statement point must be probeable before retirement"
            );
        }

        assert_eq!(
            retire_question_points(&pool, &[retired_id]),
            1,
            "retiring one named statement must report one retired statement"
        );

        assert!(
            !probeable(&pool, &retired_object).contains(&retired_id),
            "a retired statement's object point must not come back from a real search"
        );
        assert!(
            !probeable(&pool, &retired_subject).contains(&retired_id),
            "a retired statement's subject point must not come back from a real search"
        );
        assert!(
            probeable(&pool, &kept_object).contains(&kept),
            "a statement that was not retired keeps its object point"
        );
        assert!(
            probeable(&pool, &kept_subject).contains(&kept),
            "a statement that was not retired keeps its subject point"
        );
    }

    #[test]
    fn a_batch_retires_every_statement_it_names() {
        let pool = pool();
        let a = StatementId::new();
        let b = StatementId::new();
        let kept = StatementId::new();
        let a_object = one_hot(0);
        let a_subject = one_hot(1);
        let b_object = one_hot(2);
        let b_subject = one_hot(3);
        let kept_object = one_hot(4);
        let kept_subject = one_hot(5);
        seed(&pool, a, &a_object, &a_subject);
        seed(&pool, b, &b_object, &b_subject);
        seed(&pool, kept, &kept_object, &kept_subject);

        assert_eq!(
            retire_question_points(&pool, &[a, b]),
            2,
            "retiring two named statements must report both retired statements"
        );

        for (vector, id, message) in [
            (
                &a_object,
                a,
                "the first statement's object point in the batch is retired",
            ),
            (
                &a_subject,
                a,
                "the first statement's subject point in the batch is retired",
            ),
            (
                &b_object,
                b,
                "the second statement's object point in the batch is retired",
            ),
            (
                &b_subject,
                b,
                "the second statement's subject point in the batch is retired",
            ),
        ] {
            assert!(!probeable(&pool, vector).contains(&id), "{message}");
        }
        assert!(
            probeable(&pool, &kept_object).contains(&kept),
            "only the untouched statement's object point stays probeable"
        );
        assert!(
            probeable(&pool, &kept_subject).contains(&kept),
            "only the untouched statement's subject point stays probeable"
        );
    }

    #[test]
    fn a_statement_with_no_question_points_does_not_stop_the_batch() {
        // The embed queue has not reached every retired statement, so a batch
        // routinely names statements that own no points. The rest of the batch
        // must still be retired.
        let pool = pool();
        let no_points = StatementId::new();
        let has_points = StatementId::new();
        let object = one_hot(0);
        let subject = one_hot(1);
        seed(&pool, has_points, &object, &subject);

        assert_eq!(
            retire_question_points(&pool, &[no_points, has_points]),
            2,
            "a no-point statement must not stop the batch reporting both named retirements"
        );

        assert!(
            !probeable(&pool, &object).contains(&has_points),
            "a statement with no points must not stop the batch retiring the object's statement point"
        );
        assert!(
            !probeable(&pool, &subject).contains(&has_points),
            "a statement with no points must not stop the batch retiring the subject's statement point"
        );
    }

    #[test]
    fn retiring_the_same_statement_twice_is_stable() {
        let pool = pool();
        let id = StatementId::new();
        let kept = StatementId::new();
        let id_object = one_hot(0);
        let id_subject = one_hot(1);
        let kept_object = one_hot(2);
        let kept_subject = one_hot(3);
        seed(&pool, id, &id_object, &id_subject);
        seed(&pool, kept, &kept_object, &kept_subject);

        retire_question_points(&pool, &[id]);
        retire_question_points(&pool, &[id]);

        assert!(
            !probeable(&pool, &id_object).contains(&id),
            "repeated retirement leaves the statement's object point retired"
        );
        assert!(
            !probeable(&pool, &id_subject).contains(&id),
            "repeated retirement leaves the statement's subject point retired"
        );
        assert!(
            probeable(&pool, &kept_object).contains(&kept),
            "a repeated retirement leaves the other statement's object point probeable"
        );
        assert!(
            probeable(&pool, &kept_subject).contains(&kept),
            "a repeated retirement leaves the other statement's subject point probeable"
        );
    }

    #[test]
    fn an_empty_batch_retires_nothing() {
        let pool = pool();
        let id = StatementId::new();
        let object = one_hot(0);
        let subject = one_hot(1);
        seed(&pool, id, &object, &subject);

        assert_eq!(
            retire_question_points(&pool, &[]),
            0,
            "an empty retirement batch must report no retired statements"
        );

        assert!(
            probeable(&pool, &object).contains(&id),
            "an empty batch leaves the statement's object point probeable"
        );
        assert!(
            probeable(&pool, &subject).contains(&id),
            "an empty batch leaves the statement's subject point probeable"
        );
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
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("md.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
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
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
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
        let wtxn = db.statement_write_txn().unwrap();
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
