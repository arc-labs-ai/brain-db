use brain_core::derivation_order::OriginKey;
use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::{
    Cardinality, Entity, EntityId, EntityType, ExtractorId, Relation, RelationId, RelationTypeId,
    SessionId,
};
use proptest::prelude::*;
use redb::{ReadableTable, ReadableTableMetadata};

use super::super::super::edge_log::{group_relations, EdgeGroup, EdgeLogEntry, EdgeLogKey};
use super::super::{relation_create, relation_create_ordered, RelationOrder};
use crate::entity::ops::{entity_put_named, normalize_name};
use crate::relation::types::relation_type_intern;
use crate::relation::EDGE_LOG_TABLE;
use crate::tables::relation::{RelationAttribution, RELATION_METADATA_TABLE};
use crate::tables::scope::RowScope;

const T0: u64 = 1_700_000_000_000_000_000;

fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

/// A store holding two entities and one relation type relating many to many,
/// the same in every store this module opens.
fn store(from: &str, to: &str, relation: &str) -> (tempfile::TempDir, crate::MetadataDb, Pair) {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("md.redb")).unwrap();
    let wtxn = db.write_txn().unwrap();
    crate::test_support::fixture_entity_type(&wtxn, scope().namespace_id, "Person");
    let mut ends = [
        EntityId::from_bytes([0x10; 16]),
        EntityId::from_bytes([0x20; 16]),
    ];
    for (id, name) in ends.iter_mut().zip([from, to]) {
        entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            scope(),
            &Entity::new_active(
                *id,
                EntityType::PERSON_ID,
                name.into(),
                normalize_name(name),
                T0,
            ),
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            T0,
        )
        .unwrap();
    }
    let relation_type = relation_type_intern(
        &wtxn,
        crate::tables::scope::DeclScope::base("test"),
        relation,
        None,
        None,
        Cardinality::ManyToMany,
        false,
        1,
        "",
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    (
        dir,
        db,
        Pair {
            relation_type,
            from: ends[0],
            to: ends[1],
        },
    )
}

#[derive(Clone, Copy, Debug)]
struct Pair {
    relation_type: RelationTypeId,
    from: EntityId,
    to: EntityId,
}

impl Pair {
    fn group(self) -> EdgeGroup {
        EdgeGroup::of(self.relation_type, self.from, self.to, false)
    }
}

/// One derived relation: its own id, and the polarity and modality it states.
#[derive(Clone, Copy, Debug)]
struct Stated {
    id: u8,
    polarity: Polarity,
    modality: Modality,
}

fn stated(id: u8, polarity: Polarity, modality: Modality) -> Stated {
    Stated {
        id,
        polarity,
        modality,
    }
}

fn relation(pair: Pair, s: Stated, origin: u64) -> Relation {
    let mut r = Relation::new_root(
        RelationId::from([s.id; 16]),
        pair.relation_type,
        pair.from,
        pair.to,
        1.0,
        vec![brain_core::MemoryId::from_raw(u128::from(origin))],
        ExtractorId::from(0),
        T0 + origin,
        false,
    );
    r.polarity = s.polarity;
    r.modality = s.modality;
    r
}

/// Commit the relation derived from the write at `origin`, at that write's
/// time, and return the relation it landed in.
fn commit(db: &crate::MetadataDb, pair: Pair, s: Stated, origin: u64) -> RelationId {
    let wtxn = db.write_txn().unwrap();
    let (landed, _) = relation_create_ordered(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::NONE,
        &relation(pair, s, origin),
        RelationOrder::Origin {
            claim: OriginKey::new(origin).unwrap().claim(0),
            at_unix_nanos: T0 + origin,
        },
    )
    .unwrap();
    wtxn.commit().unwrap();
    landed
}

/// Where one logged relation stands.
#[derive(Debug, PartialEq)]
enum Standing {
    /// A contribution to another relation.
    Folded { into: [u8; 16] },
    /// A row of its own, with every field a fold writes.
    Row {
        current: bool,
        superseded_by: Option<[u8; 16]>,
        supersedes: Option<[u8; 16]>,
        chain_root: [u8; 16],
        version: u32,
        valid_to: Option<u64>,
    },
}

/// The group as its log and rows describe it, relation by relation in
/// origin order, and the ids of every current relation of the pair.
type GroupState = (Vec<([u8; 16], Standing)>, Vec<[u8; 16]>);

fn group(db: &crate::MetadataDb, pair: Pair) -> GroupState {
    let wtxn = db.write_txn().unwrap();
    let logged = group_relations(&wtxn, scope(), pair.group()).unwrap();
    let current = super::super::current_relations_keyed(
        &wtxn,
        scope(),
        pair.relation_type,
        pair.from,
        pair.to,
    )
    .unwrap();
    let rows = wtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    let standings = logged
        .iter()
        .map(|logged| {
            let standing = match logged.folded_into() {
                Some(into) => Standing::Folded {
                    into: into.to_bytes(),
                },
                None => {
                    let m = rows
                        .get(&logged.id.to_bytes())
                        .unwrap()
                        .expect("a relation that is not folded has a row")
                        .value();
                    Standing::Row {
                        current: m.is_current(),
                        superseded_by: m.superseded_by_bytes,
                        supersedes: m.supersedes_bytes,
                        chain_root: m.chain_root_bytes,
                        version: m.version,
                        valid_to: m.valid_to_unix_nanos,
                    }
                }
            };
            (logged.id.to_bytes(), standing)
        })
        .collect();
    let mut current: Vec<_> = current.iter().map(|(id, _)| id.to_bytes()).collect();
    current.sort_unstable();
    (standings, current)
}

/// Commit `relations` (the one at index `i` derived from the write at
/// `2i + 1`) in `arrival` order and return the group.
fn settle_in(
    names: (&str, &str, &str),
    relations: &[Stated],
    arrival: &[usize],
) -> (tempfile::TempDir, crate::MetadataDb, Pair, GroupState) {
    let (dir, db, pair) = store(names.0, names.1, names.2);
    for &i in arrival {
        commit(&db, pair, relations[i], 2 * i as u64 + 1);
    }
    let state = group(&db, pair);
    (dir, db, pair, state)
}

fn in_order(n: usize) -> Vec<usize> {
    (0..n).collect()
}

const DRUG: (&str, &str, &str) = ("aspirin", "tension headache", "treats");
const SERVICE: (&str, &str, &str) = ("auth-service", "postgres", "depends_on");

#[test]
fn a_planned_treatment_reported_done_first_is_still_requalified_in_write_order() {
    let relations = [
        stated(0x0A, Polarity::Affirmed, Modality::Planned),
        stated(0x0B, Polarity::Affirmed, Modality::Actual),
    ];
    let (_a, _, _, strict) = settle_in(DRUG, &relations, &in_order(2));
    let (_b, _, _, reversed) = settle_in(DRUG, &relations, &[1, 0]);
    assert_eq!(reversed, strict);
    assert_eq!(
        strict.0,
        vec![
            (
                [0x0A; 16],
                Standing::Row {
                    current: false,
                    superseded_by: Some([0x0B; 16]),
                    supersedes: None,
                    chain_root: [0x0A; 16],
                    version: 1,
                    valid_to: Some(T0 + 3),
                }
            ),
            (
                [0x0B; 16],
                Standing::Row {
                    current: true,
                    superseded_by: None,
                    supersedes: Some([0x0A; 16]),
                    chain_root: [0x0A; 16],
                    version: 2,
                    valid_to: None,
                }
            ),
        ],
        "the later report replaces the plan"
    );
    assert_eq!(strict.1, vec![[0x0B; 16]]);
}

#[test]
fn a_dependency_stated_twice_folds_into_the_earlier_statement_whichever_commits_first() {
    let relations = [
        stated(0x2F, Polarity::Affirmed, Modality::Actual),
        stated(0x01, Polarity::Affirmed, Modality::Actual),
    ];
    let (_a, _, _, strict) = settle_in(SERVICE, &relations, &in_order(2));
    let (_b, db, pair, reversed) = settle_in(SERVICE, &relations, &[1, 0]);
    assert_eq!(reversed, strict);
    assert_eq!(
        strict.0[1].1,
        Standing::Folded { into: [0x2F; 16] },
        "the restatement is a contribution to the earlier relation"
    );
    assert_eq!(strict.1, vec![[0x2F; 16]]);

    let wtxn = db.write_txn().unwrap();
    let rows = wtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    let kept = rows.get(&[0x01; 16]).unwrap().unwrap().value();
    assert!(
        !kept.is_current(),
        "the restatement committed first keeps a superseded row"
    );
    assert_eq!(kept.superseded_by_bytes, Some([0x2F; 16]));
    drop(rows);
    drop(wtxn);
    assert_eq!(
        commit(
            &db,
            pair,
            stated(0x33, Polarity::Affirmed, Modality::Actual),
            99
        ),
        RelationId::from([0x2F; 16]),
        "a later restatement folds into the earliest statement"
    );
}

#[test]
fn a_relation_an_operator_wrote_settles_late_relations_in_arrival_order() {
    let (_dir, db, pair) = store(SERVICE.0, SERVICE.1, SERVICE.2);
    commit(
        &db,
        pair,
        stated(0x05, Polarity::Affirmed, Modality::Planned),
        9,
    );
    let wtxn = db.write_txn().unwrap();
    relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::NONE,
        &relation(
            pair,
            stated(0x06, Polarity::Affirmed, Modality::Desired),
            10,
        ),
        T0 + 10,
    )
    .unwrap();
    wtxn.commit().unwrap();
    let landed = commit(
        &db,
        pair,
        stated(0x07, Polarity::Affirmed, Modality::Actual),
        3,
    );
    assert_eq!(landed, RelationId::from([0x07; 16]));
    let (standings, current) = group(&db, pair);
    assert_eq!(standings.len(), 2, "the late relation is still logged");
    assert_eq!(
        current,
        vec![[0x07; 16]],
        "it settled against the rows as they stood"
    );
}

#[test]
fn an_edge_log_entry_takes_a_bounded_number_of_bytes() {
    let relations = [
        stated(0x0A, Polarity::Affirmed, Modality::Planned),
        stated(0x0B, Polarity::Affirmed, Modality::Actual),
    ];
    let (_a, db, _, _) = settle_in(DRUG, &relations, &[1, 0]);
    let rtxn = db.read_txn().unwrap();
    let log = rtxn.open_table(EDGE_LOG_TABLE).unwrap();
    assert_eq!(log.len().unwrap(), 2);
    for entry in log.iter().unwrap() {
        let (key, value) = entry.unwrap();
        let key_bytes = <EdgeLogKey as redb::Value>::as_bytes(&key.value()).len();
        let value_bytes = <EdgeLogEntry as redb::Value>::as_bytes(&value.value()).len();
        eprintln!("edge log entry: key {key_bytes} B, value {value_bytes} B");
        assert!(
            key_bytes + value_bytes <= 512,
            "a logged relation takes {key_bytes} + {value_bytes} bytes"
        );
    }
}

fn arb_stated() -> impl Strategy<Value = Stated> {
    (
        any::<u8>(),
        prop::bool::weighted(0.2),
        prop::sample::select(vec![Modality::Actual, Modality::Planned, Modality::Desired]),
    )
        .prop_map(|(id, denied, modality)| Stated {
            id,
            polarity: if denied {
                Polarity::Denied
            } else {
                Polarity::Affirmed
            },
            modality,
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn any_arrival_order_settles_an_edge_group_like_origin_order(
        (relations, arrival) in prop::collection::vec(arb_stated(), 2..6)
            .prop_map(|mut relations| {
                relations.sort_by_key(|s| s.id);
                relations.dedup_by_key(|s| s.id);
                relations
            })
            .prop_filter("two relations", |relations| relations.len() >= 2)
            .prop_flat_map(|relations| {
                let n = relations.len();
                (Just(relations), Just(in_order(n)).prop_shuffle())
            })
    ) {
        let (_a, _, _, strict) = settle_in(SERVICE, &relations, &in_order(relations.len()));
        let (_b, _, _, shuffled) = settle_in(SERVICE, &relations, &arrival);
        prop_assert_eq!(shuffled, strict, "arrival order {:?}", arrival);
    }
}

#[test]
fn refold_replay_preserves_relation_versions() {
    use brain_storage::wal::Lsn;

    use crate::tables::relation::RelationVersion;
    use crate::{VersionRead, VersionRow};

    let (_live_dir, live, live_pair) = store("inlet", "outlet", "connects");
    let (replay_dir, replay, replay_pair) = store("inlet", "outlet", "connects");
    let later = stated(0x0B, Polarity::Affirmed, Modality::Actual);
    let earlier = stated(0x0A, Polarity::Affirmed, Modality::Planned);
    let frames = [(later, 3, 1, T0 + 10), (earlier, 1, 2, T0 + 11)];
    let apply = |txn: &crate::StatementWriteTransaction, pair, row, origin| {
        let mut relation = relation(pair, row, origin);
        relation.valid_to_unix_nanos = Some(T0 + 20);
        relation_create_ordered(
            txn,
            scope(),
            &RelationAttribution::Unattributed,
            SessionId::NONE,
            &relation,
            RelationOrder::Origin {
                claim: OriginKey::new(origin).unwrap().claim(0),
                at_unix_nanos: T0 + origin,
            },
        )?;
        Ok::<_, crate::relation::ops::RelationOpError>(())
    };
    for (row, origin, lsn, prepared_at) in frames {
        let txn = live.statement_write_txn().unwrap();
        txn.with_graph_versions(
            scope(),
            crate::relation::ops::RelationOpError::from,
            |txn| apply(txn, live_pair, row, origin),
        )
        .unwrap();
        txn.stage_record_publication(scope(), Lsn(lsn), 0, prepared_at)
            .unwrap();
        txn.commit().unwrap();
        replay
            .replay_graph_member(scope(), lsn, prepared_at, |txn| {
                apply(txn, replay_pair, row, origin).unwrap();
                Ok(true)
            })
            .unwrap();
    }

    replay
        .replay_graph_member(scope(), 1, T0 + 10, |_| {
            panic!("a covered member must leave the refold untouched")
        })
        .unwrap();
    drop(replay);
    let replay = crate::MetadataDb::open(replay_dir.path().join("md.redb")).unwrap();
    let later_key = VersionRow::Relation(RelationId::from([later.id; 16]));
    let earlier_key = VersionRow::Relation(RelationId::from([earlier.id; 16]));
    for db in [&live, &replay] {
        let read = db.read_txn().unwrap();
        let before = VersionRead::open(&read, scope(), Some(T0 + 10)).unwrap();
        let original = before.image(later_key).unwrap().unwrap();
        assert_eq!(
            original.header().recorded_until().unwrap().wal_order(),
            (2, 0)
        );
        assert_eq!(
            RelationVersion::open(&original).unwrap().supersedes_bytes,
            None
        );
        assert_eq!(original.header().validity().to(), Some(T0 + 20));
        assert!(before.image(earlier_key).unwrap().is_none());

        let after = VersionRead::open(&read, scope(), Some(T0 + 11)).unwrap();
        let later_image = after.image(later_key).unwrap().unwrap();
        let row = RelationVersion::open(&later_image).unwrap();
        assert_eq!(row.supersedes_bytes, Some([earlier.id; 16]));
        assert_eq!(row.chain_root_bytes, [earlier.id; 16]);
        assert_eq!(
            later_image.header().id().recorded_from().wal_order(),
            (2, 0)
        );
        assert!(after.visible(earlier_key, Some(T0 + 2)).unwrap().is_some());
        assert!(after.visible(earlier_key, Some(T0 + 3)).unwrap().is_none());
        let other = VersionRead::open(
            &read,
            RowScope::from_bytes(scope().namespace_id, [0; 16]),
            None,
        )
        .unwrap();
        assert!(other.image(later_key).unwrap().is_none());
    }

    let txn = replay.write_txn().unwrap();
    crate::relation::purge_relation(&txn, scope(), RelationId::from([later.id; 16])).unwrap();
    txn.commit().unwrap();
    let read = replay.read_txn().unwrap();
    let before = VersionRead::open(&read, scope(), Some(T0 + 10)).unwrap();
    assert!(before.image(later_key).unwrap().is_none());
    let after = VersionRead::open(&read, scope(), Some(T0 + 11)).unwrap();
    assert!(after.image(later_key).unwrap().is_none());
    assert!(after.image(earlier_key).unwrap().is_some());
}
