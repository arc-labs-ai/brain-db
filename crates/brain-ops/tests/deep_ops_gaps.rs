//! Two brain-ops guarantees that no other test binary reaches through the
//! crate's public API, each read back from the rows or pool it governs.
//!
//! Guarantees this file proves:
//! - `supersede_verb`: the namespace STATEMENT_SUPERSEDE apply
//!   (`apply::statement::apply_supersede_statement`) refuses to replace a
//!   Contested claim. A contest closes only through a resolve that names the
//!   survivor, so after the refused supersede both contestants are still
//!   Contested, no replacement row exists, and the contest row is still
//!   pending over both. The same call on a Current claim is accepted, which
//!   shows the refusal is about the contest and not the phase's shape.
//! - `rebuild_writer_heap`: a lexical rebuild builds no writer heap outside
//!   the shard's writer-permit pool, and that pool holds no more heaps than
//!   the memory budget reserves for a shard's lexical writers.

use std::sync::Arc;

use brain_core::{
    Currency, Entity, EntityId, EntityType, EvidenceRef, ExtractorId, MemoryId, NamespaceId,
    Polarity, PredicateId, SessionId, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::{MetadataDb, RowScope};

const T0: u64 = 1_700_000_000_000_000_000;

/// The namespace every fixture row is written under.
const NS: NamespaceId = NamespaceId::SYSTEM;

/// The space every fixture row is written to.
const SPACE: [u8; 16] = [0xA1; 16];

fn scope() -> RowScope {
    RowScope::new(NS, SpaceId::from(SPACE))
}

mod supersede_verb {
    use super::*;

    use brain_metadata::entity::ops::{entity_put_named, normalize_name};
    use brain_metadata::schema::predicate::predicate_intern;
    use brain_metadata::statement::{statement_create, statement_get};
    use brain_metadata::tables::contradiction::{
        contest_index_key, contradiction_outcome, ContradictionAudit,
        STATEMENT_CONTRADICTION_AUDIT_TABLE,
    };
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::DeclScope;
    use brain_ops::apply::statement::apply_supersede_statement;
    use brain_ops::{Phase, PhaseAck, SupersedeReplacement, SupersedeTarget, Write, WriteId};
    use redb::ReadableTable;

    fn open_db(dir: &tempfile::TempDir) -> MetadataDb {
        brain_metadata::test_support::open_fixture_store(
            dir.path().join("metadata.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        )
    }

    /// One subject resident in [`scope`].
    fn make_subject(db: &MetadataDb, name: &str) -> EntityId {
        let id = EntityId::new();
        let entity = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            T0,
        );
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &fixture_entity_keys(),
            scope(),
            &entity,
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            MemoryId::from_raw(1),
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// A single-valued Fact predicate: two claims with differing objects
    /// cannot both be current.
    fn intern_single(db: &MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            2,
            1,
            "",
            true,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn claim(subject: EntityId, predicate: PredicateId, value: &str, writer_key: u64) -> Statement {
        Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(value.into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(writer_key),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            T0,
            1,
        )
    }

    /// Two claims from two writer channels on a single-valued predicate
    /// nobody declared volatile: the ladder reaches the contest rung, so
    /// neither is current and a pending contest row names both.
    fn contest_the_cell(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
    ) -> (StatementId, StatementId) {
        let first = claim(subject, predicate, "payments", 1);
        let second = claim(subject, predicate, "platform", 2);
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, scope(), SessionId::NONE, &first, T0).unwrap();
        statement_create(&wtxn, scope(), SessionId::NONE, &second, T0 + 1).unwrap();
        wtxn.commit().unwrap();
        (first.id, second.id)
    }

    fn row(db: &MetadataDb, id: StatementId) -> Option<Statement> {
        let rtxn = db.read_txn().unwrap();
        statement_get(&rtxn, id).unwrap()
    }

    fn contest_row(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
    ) -> Option<ContradictionAudit> {
        let rtxn = db.read_txn().unwrap();
        let table = rtxn
            .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
            .unwrap();
        table
            .get(&contest_index_key(scope(), subject, predicate))
            .unwrap()
            .map(|g| g.value())
    }

    /// The replacement, cloned from the stored row so its kind, subject and
    /// predicate match: `statement_supersede` refuses a mismatch on any of
    /// them, which would refuse the call for a reason other than the one
    /// under test.
    fn replacement_for(db: &MetadataDb, old: StatementId, value: &str) -> Statement {
        let mut next = row(db, old).expect("the claim being replaced");
        next.id = StatementId::new();
        next.object = StatementObject::Value(StatementValue::Text(value.into()));
        next
    }

    /// Run the namespace STATEMENT_SUPERSEDE apply in its own transaction,
    /// committing only when it was accepted (as the writer does).
    fn supersede(
        db: &MetadataDb,
        old: StatementId,
        replacement: &Statement,
    ) -> Result<PhaseAck, brain_ops::apply::ApplyError> {
        let phase = Phase::Supersede {
            target: SupersedeTarget::Statement(old),
            replacement: SupersedeReplacement::Statement(Box::new(replacement.clone())),
            subject: None,
            at_unix_nanos: T0 + 10,
        };
        let write =
            Write::single(WriteId::new(), SpaceId::from(SPACE), phase.clone()).with_namespace(NS);
        let wtxn = db.statement_write_txn().unwrap();
        let outcome = apply_supersede_statement(&wtxn, None, &phase, &write);
        if outcome.is_ok() {
            wtxn.commit().unwrap();
        }
        outcome
    }

    /// The control: the fixture's phase shape is one the apply accepts, so
    /// a refusal in the contested case below is a refusal of the contest.
    #[test]
    fn a_supersede_of_a_current_claim_replaces_it_through_the_namespace_apply() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let subject = make_subject(&db, "ada");
        let predicate = intern_single(&db, "works_in");
        let only = claim(subject, predicate, "payments", 1);
        {
            let wtxn = db.statement_write_txn().unwrap();
            statement_create(&wtxn, scope(), SessionId::NONE, &only, T0).unwrap();
            wtxn.commit().unwrap();
        }
        assert_eq!(row(&db, only.id).unwrap().currency, Currency::Current);

        let next = replacement_for(&db, only.id, "platform");
        supersede(&db, only.id, &next).expect("a current claim is superseded");

        let old = row(&db, only.id).expect("the replaced row stays");
        assert_eq!(old.currency, Currency::Superseded);
        assert_eq!(old.superseded_by, Some(next.id));
        let new = row(&db, next.id).expect("the replacement row is written");
        assert_eq!(new.currency, Currency::Current);
        assert_eq!(new.supersedes, Some(only.id));
    }

    #[test]
    fn a_supersede_of_a_contested_claim_is_refused_and_leaves_the_contest_open() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let subject = make_subject(&db, "priya");
        let predicate = intern_single(&db, "role");
        let (first, second) = contest_the_cell(&db, subject, predicate);

        // The staged state: both contestants Contested, one pending contest.
        assert_eq!(row(&db, first).unwrap().currency, Currency::Contested);
        assert_eq!(row(&db, second).unwrap().currency, Currency::Contested);
        let before = contest_row(&db, subject, predicate).expect("the cell is contested");
        assert_eq!(before.outcome, contradiction_outcome::PENDING);

        let next = replacement_for(&db, first, "staff");
        let outcome = supersede(&db, first, &next);
        assert!(
            outcome.is_err(),
            "a supersede must not close a contest by replacing one contestant, got {:?}",
            outcome.map(|_| ()),
        );

        let first_row = row(&db, first).expect("the named contestant stays");
        assert_eq!(first_row.currency, Currency::Contested);
        assert_eq!(
            first_row.superseded_by, None,
            "it is not chained to a replacement"
        );
        assert_eq!(
            row(&db, second)
                .expect("the other contestant stays")
                .currency,
            Currency::Contested,
        );
        assert!(
            row(&db, next.id).is_none(),
            "no replacement row is written into a contested cell",
        );
        let after = contest_row(&db, subject, predicate).expect("the contest row stays");
        assert_eq!(after.outcome, contradiction_outcome::PENDING);
        assert_eq!(
            after.contradicting_statement_ids, before.contradicting_statement_ids,
            "the contest still names both contestants",
        );
    }
}

mod rebuild_writer_heap {
    use super::*;

    use brain_core::bounds::TEXT_WRITERS_PER_SHARD;
    use brain_index::SpaceAddress;
    use brain_metadata::GenerationReadKeys;
    use brain_ops::index::text_indexer::{
        lexical_indexes, rebuild_memory_text, RebuildError, RebuildReport, RebuildSnapshot,
        ShardLexicalDirs,
    };
    use brain_ops::test_support::{lexical_dirs_for_tests, lexical_generation_for_tests};

    fn home() -> SpaceAddress {
        SpaceAddress::new(NS, SpaceId::from(SPACE))
    }

    struct Fixture {
        dirs: Arc<ShardLexicalDirs>,
        keys: Arc<GenerationReadKeys>,
        metadata: MetadataDb,
    }

    fn fixture(dir: &tempfile::TempDir) -> Fixture {
        let catalog =
            brain_storage::NamespaceCatalog::reconcile(dir.path(), &[(NS.raw(), "brain".into())])
                .expect("reconcile a fresh shard catalog");
        let keys = lexical_generation_for_tests(&catalog, home());
        let dirs = lexical_dirs_for_tests(catalog, [(NS, keys.clone())]);
        let mut metadata =
            MetadataDb::open(dir.path().join("metadata.redb")).expect("open metadata");
        metadata.set_entity_keys(Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        ));
        metadata.set_space_keys(Arc::new(
            brain_metadata::registry::keys::InMemorySpaceKeys::new(),
        ));
        Fixture {
            dirs,
            keys,
            metadata,
        }
    }

    impl Fixture {
        /// Stamp the records file as the generation's own and register the
        /// space, then rebuild the memory-text index from a snapshot of it.
        fn rebuild_memory_text(
            &self,
            writers: &brain_index::WriterPermits,
        ) -> Result<RebuildReport, RebuildError> {
            let identity = self.keys.identity();
            let txn = self.metadata.write_txn().unwrap();
            let stamp = [
                identity.namespace().as_bytes().as_slice(),
                identity.space().0.as_bytes().as_slice(),
                identity.generation().as_bytes().as_slice(),
                self.keys.binding().as_bytes().as_slice(),
            ]
            .concat();
            txn.open_table(brain_metadata::db::SPACE_RECORDS_OWNER_TABLE)
                .unwrap()
                .insert("generation", stamp.as_slice())
                .unwrap();
            {
                use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
                use redb::ReadableTable;

                let mut spaces = txn.open_table(SPACES_TABLE).unwrap();
                let key = space_key(NS.raw(), SPACE);
                if spaces.get(key).unwrap().is_none() {
                    spaces
                        .insert(key, SpaceMetadata::new(1, "org:fixture".into(), None))
                        .unwrap();
                }
            }
            txn.commit().unwrap();
            let txn = self.metadata.read_txn().unwrap();
            let snapshot = RebuildSnapshot::new(identity, scope(), &txn, &self.keys)?;
            rebuild_memory_text(self.dirs.as_ref(), writers, &snapshot)
        }
    }

    /// Every permit of the shard's pool is held by a checked-out writer (the
    /// live memory-text and statement-text indexers of other spaces). A
    /// quiesce closes only the rebuilt space's writer, so it frees none of
    /// them. A rebuild that still builds its writer has allocated a heap the
    /// pool never granted; it must instead be refused, or wait, until a
    /// permit is free.
    #[test]
    fn a_rebuild_builds_no_writer_heap_while_every_permit_is_held() {
        let dir = tempfile::tempdir().unwrap();
        let fix = fixture(&dir);
        let indexes = lexical_indexes(fix.dirs.clone());
        let pool = indexes.writers();
        let held: Vec<_> = std::iter::from_fn(|| pool.try_acquire()).collect();
        assert_eq!(held.len(), pool.total(), "every permit is checked out");
        assert_eq!(pool.available(), 0);

        let outcome = fix.rebuild_memory_text(indexes.writers());
        assert!(
            outcome.is_err(),
            "a rebuild with no free permit must not build a writer, got {:?}",
            outcome.map(|report| report.rows_processed),
        );
        assert_eq!(
            pool.available(),
            0,
            "the refused rebuild took no permit it did not return"
        );

        drop(held);
        fix.rebuild_memory_text(indexes.writers())
            .expect("with a permit free the rebuild runs");
        assert_eq!(
            pool.available(),
            pool.total(),
            "the rebuild returns the permit it built its writer under",
        );
    }

    /// The memory budget reserves `TEXT_WRITERS_PER_SHARD` writer heaps per
    /// shard. The pool the shard builds its lexical writers from must not
    /// grant more heaps than that, or the lexical writers can hold more
    /// memory than the budget accounted for.
    #[test]
    fn the_shard_writer_pool_grants_no_more_heaps_than_the_budget_reserves() {
        let dir = tempfile::tempdir().unwrap();
        let fix = fixture(&dir);
        let indexes = lexical_indexes(fix.dirs.clone());
        assert!(
            indexes.writers().total() <= TEXT_WRITERS_PER_SHARD,
            "the pool grants {} writer heaps; the budget reserves {}",
            indexes.writers().total(),
            TEXT_WRITERS_PER_SHARD,
        );
    }
}
