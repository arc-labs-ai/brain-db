//! A merge's reverse record lists every chain key it moves, retained keys whose
//! statement rows were reclaimed included, and is bounded before any key moves:
//! it holds at most `MERGE_REROUTE_MAX_STATEMENTS` entries, and a chain version
//! that would pass `u32::MAX` is refused rather than saturated onto another key.
//! The merge reports as rerouted only the statement rows it re-pointed.

use brain_core::{
    Entity, EntityId, EntityType, EvidenceRef, ExtractorId, MemoryId, NamespaceId, Polarity,
    SessionId, Statement, StatementId, StatementKind, StatementObject, StatementValue, SubjectRef,
    TrustTier, WriterChannel,
};
use brain_metadata::entity::merge::{
    merge_entity, EntityMergeOpError, MergeActor, MergeBound, MergeOutcome,
    MERGE_REROUTE_MAX_STATEMENTS,
};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::tables::statement::STATEMENT_CHAIN_TABLE;
use brain_metadata::{
    entity_put_named, normalize_name, predicate_intern, statement_create, DeclScope, MetadataDb,
    RowScope, StatementOpError,
};

const T0: u64 = 1_700_000_000_000_000_000;
const GRACE_SECS: u64 = 7 * 24 * 60 * 60;

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0x68; 16])
}

struct Fixture {
    _dir: tempfile::TempDir,
    db: MetadataDb,
    survivor: EntityId,
    merged: EntityId,
    /// The chain root of the merged entity's one statement, at version 1.
    root: [u8; 16],
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    let (survivor, merged) = (EntityId::new(), EntityId::new());
    let wtxn = db.write_txn().unwrap();
    for (id, name) in [(survivor, "Survivor"), (merged, "Merged")] {
        entity_put_named(
            &wtxn,
            &fixture_entity_keys(),
            scope(),
            &Entity::new_active(
                id,
                EntityType::PERSON_ID,
                name.into(),
                normalize_name(name),
                T0,
            ),
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            MemoryId::from_raw(1),
            T0,
        )
        .unwrap();
    }
    let predicate = predicate_intern(
        &wtxn,
        DeclScope::base("test"),
        "reverse_record",
        Some(StatementKind::Fact),
        2,
        1,
        "",
        true,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    let claim = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(merged),
        predicate,
        StatementObject::Value(StatementValue::Text("Paris".into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        T0,
        1,
    );
    let wtxn = db.statement_write_txn().unwrap();
    let id = statement_create(&wtxn, scope(), SessionId::NONE, &claim, T0).unwrap();
    wtxn.commit().unwrap();
    Fixture {
        _dir: dir,
        db,
        survivor,
        merged,
        root: id.to_bytes(),
    }
}

impl Fixture {
    /// Retained chain keys at `versions` whose statement rows no longer exist.
    fn retain_rowless_keys(&self, versions: impl IntoIterator<Item = u32>) {
        let wtxn = self.db.statement_write_txn().unwrap();
        {
            let mut chain = wtxn.open_table(STATEMENT_CHAIN_TABLE).unwrap();
            let (ns, space) = (scope().namespace_id, scope().space_id_bytes);
            for version in versions {
                chain
                    .insert(
                        &(ns, space, self.root, version),
                        &StatementId::new().to_bytes(),
                    )
                    .unwrap();
            }
        }
        wtxn.commit().unwrap();
    }

    /// The merge's outcome; nothing it wrote is committed.
    fn try_merge(&self) -> Result<MergeOutcome, EntityMergeOpError> {
        let wtxn = self.db.statement_write_txn().unwrap();
        merge_entity(
            &wtxn,
            self.survivor,
            self.merged,
            0.99,
            "duplicate".into(),
            MergeActor::Space([1; 16]),
            brain_metadata::entity::merge::MergeAuthority::Reviewer,
            GRACE_SECS,
            T0 + 1,
        )
    }
}

#[test]
fn rowless_retained_chain_keys_count_against_the_reroute_bound() {
    let max = u32::try_from(MERGE_REROUTE_MAX_STATEMENTS).unwrap();
    let fx = fixture();
    // The statement's own key plus row-less keys up to the bound exactly.
    fx.retain_rowless_keys(2..=max);
    fx.try_merge()
        .expect("a record of exactly the bound is accepted");

    fx.retain_rowless_keys([max + 1]);
    assert!(matches!(
        fx.try_merge(),
        Err(EntityMergeOpError::BoundExceeded(MergeBound::Statements { statements }))
            if statements == MERGE_REROUTE_MAX_STATEMENTS + 1
    ));
}

#[test]
fn a_chain_version_past_u32_max_is_refused_not_saturated() {
    let fx = fixture();
    // The chain's last version leaves room for its two moved entries exactly.
    fx.retain_rowless_keys([u32::MAX - 2]);
    fx.try_merge()
        .expect("a move ending at u32::MAX is accepted");

    fx.retain_rowless_keys([u32::MAX - 1]);
    assert!(matches!(
        fx.try_merge(),
        Err(EntityMergeOpError::StatementOp(
            StatementOpError::InvalidArgument(_)
        ))
    ));
}

#[test]
fn a_merge_reports_only_the_statement_rows_it_rerouted() {
    let fx = fixture();
    fx.retain_rowless_keys(2..=4);
    let outcome = fx.try_merge().unwrap();
    assert_eq!(outcome.statements_rerouted, 1);
}
