//! An entity's kind and the order of its spellings are functions of the
//! derived writes that gave them: committed in any order, they end as
//! committed in write order.

use brain_core::derivation_order::OriginKey;
use brain_core::{EntityId, EntityKind, MemoryId, SessionId};
use proptest::prelude::*;
use redb::ReadableTable;

use super::ops::{
    entity_identity_get, entity_mention_record_ordered, entity_record_kind_evidence,
    entity_rendered_name, put_assertion_entity_ordered, EntityOpError, MentionOrder, MentionWrite,
    OPEN_ASSERTION_ENTITY_TYPE,
};
use crate::tables::entity::{EntityMetadata, KindEvidence};
use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use crate::tables::scope::RowScope;
use crate::MetadataDb;

const T0: u64 = 1_700_000_000_000_000_000;

fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

fn store() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("metadata.redb"))
        .unwrap()
        .with_entity_keys(std::sync::Arc::new(fixture_entity_keys()));
    (dir, db)
}

/// One memory's contribution to an entity: the write it derives from, the
/// kind its evidence gives the entity, and the spellings it cites after the
/// entity's own name.
#[derive(Clone, Debug)]
struct Contribution {
    origin: u64,
    kind: Option<&'static str>,
    others: Vec<&'static str>,
}

/// Where a write's claim stands: written at its origin's instant.
fn order(origin: u64, ordinal: u32) -> MentionOrder {
    MentionOrder::Origin {
        written_at_unix_nanos: T0 + origin,
        claim: OriginKey::new(origin).unwrap().claim(ordinal),
    }
}

/// Commit one memory's derivation the way the derivation apply does: the
/// first to commit creates the entity named `name`, a later one finds it
/// created and adds its kind and spelling; the memory's other spellings rank
/// after its name. Each derivation is recorded at its own commit time.
fn commit(db: &MetadataDb, id: EntityId, name: &str, c: &Contribution, committed_at: u64) {
    let keys = db.entity_keys(scope()).unwrap();
    let keys = &*keys;
    let wtxn = db.write_txn().unwrap();
    let mention = |spelling: &str| {
        MentionWrite::named(
            FIXTURE_SUBJECT,
            SessionId::NONE,
            MemoryId::from_raw(u128::from(c.origin)),
            committed_at,
            spelling,
        )
    };
    let kind = c.kind.map(|kind| EntityKind::new(kind).unwrap());
    match put_assertion_entity_ordered(
        &wtxn,
        keys,
        scope(),
        id,
        OPEN_ASSERTION_ENTITY_TYPE,
        kind.as_ref(),
        &mention(name),
        order(c.origin, 0),
    ) {
        Ok(()) => {}
        Err(EntityOpError::DuplicateNameTag { existing, .. }) if existing == id => {
            if let Some(kind) = &kind {
                let vote = OriginKey::new(c.origin)
                    .map(|origin| (origin, MemoryId::from_raw(u128::from(c.origin))));
                entity_record_kind_evidence(&wtxn, id, kind, vote).unwrap();
            }
            entity_mention_record_ordered(&wtxn, keys, id, &mention(name), order(c.origin, 0))
                .unwrap();
        }
        Err(error) => panic!("{error}"),
    }
    for spelling in &c.others {
        entity_mention_record_ordered(&wtxn, keys, id, &mention(spelling), order(c.origin, 1))
            .unwrap();
    }
    wtxn.commit().unwrap();
}

/// What the entity ends as: its kind, its kind evidence by kind, its
/// canonical name, aliases in rank order and first record instant.
type EntityState = (
    Option<String>,
    Vec<(String, u32, u64)>,
    String,
    Vec<String>,
    u64,
);

fn state(db: &MetadataDb, id: EntityId) -> EntityState {
    let rtxn = db.read_txn().unwrap();
    let row = entity_identity_get(&rtxn, id).unwrap().unwrap();
    let mut evidence: Vec<_> = row
        .kind_evidence()
        .iter()
        .map(|e| (e.kind.clone(), e.memories, e.first_origin))
        .collect();
    evidence.sort();
    let name = entity_rendered_name(&rtxn, &*db.entity_keys(scope()).unwrap(), id)
        .unwrap()
        .unwrap();
    (
        row.kind,
        evidence,
        name.canonical_name,
        name.aliases,
        name.first_recorded_at_unix_nanos,
    )
}

/// Commit `contributions` in `arrival` order, each at the next commit time.
fn settle(name: &str, contributions: &[Contribution], arrival: &[usize]) -> EntityState {
    let (_dir, db) = store();
    let id = EntityId::new();
    for (step, &i) in arrival.iter().enumerate() {
        commit(&db, id, name, &contributions[i], T0 + 1_000 + step as u64);
    }
    state(&db, id)
}

fn strict(n: usize) -> Vec<usize> {
    (0..n).collect()
}

#[test]
fn a_drug_labelled_two_ways_keeps_the_kind_the_earlier_memory_gave() {
    let contributions = [
        Contribution {
            origin: 3,
            kind: Some("drug"),
            others: vec!["metformin hydrochloride"],
        },
        Contribution {
            origin: 5,
            kind: Some("chemical"),
            others: vec!["dimethylbiguanide"],
        },
    ];
    let in_order = settle("metformin", &contributions, &strict(2));
    let reversed = settle("metformin", &contributions, &[1, 0]);
    assert_eq!(reversed, in_order);
    assert_eq!(
        in_order.0.as_deref(),
        Some("drug"),
        "a tie goes to the earlier write"
    );
    assert_eq!(in_order.2, "metformin");
    assert_eq!(
        in_order.3,
        vec!["metformin hydrochloride", "dimethylbiguanide"],
        "spellings rank in write order"
    );
    assert_eq!(
        in_order.4,
        T0 + 3,
        "first recorded where the earliest write was accepted"
    );
}

#[test]
fn a_party_named_in_two_filings_renders_the_earlier_filing_spelling() {
    let contributions = [
        Contribution {
            origin: 11,
            kind: Some("organization"),
            others: vec!["Globex Corp."],
        },
        Contribution {
            origin: 12,
            kind: Some("party"),
            others: vec!["the Defendant"],
        },
        Contribution {
            origin: 19,
            kind: Some("party"),
            others: vec!["Globex Corp."],
        },
    ];
    let in_order = settle("Globex Corporation", &contributions, &strict(3));
    for arrival in [[2, 1, 0], [1, 2, 0], [2, 0, 1]] {
        assert_eq!(
            settle("Globex Corporation", &contributions, &arrival),
            in_order,
            "arrival {arrival:?}"
        );
    }
    assert_eq!(
        in_order.0.as_deref(),
        Some("party"),
        "two memories outvote one"
    );
    assert_eq!(in_order.3, vec!["Globex Corp.", "the Defendant"]);
}

#[test]
fn kind_evidence_with_no_origin_keeps_the_held_kind_on_a_tie() {
    let mut row = EntityMetadata::new_identity(
        EntityId::new(),
        scope(),
        OPEN_ASSERTION_ENTITY_TYPE,
        crate::tables::entity_mention::NO_NAME_TAG,
    );
    row.record_kind_evidence(&EntityKind::new("thing").unwrap(), None);
    row.record_kind_evidence(&EntityKind::new("person").unwrap(), None);
    assert_eq!(row.kind.as_deref(), Some("thing"));
    row.record_kind_evidence(&EntityKind::new("person").unwrap(), OriginKey::new(4));
    assert_eq!(row.kind.as_deref(), Some("person"));
    let person = row
        .kind_evidence()
        .iter()
        .find(|e| e.kind == "person")
        .unwrap();
    assert_eq!((person.memories, person.first_origin), (2, 4));
    let thing = row.kind_evidence().iter().find(|e| e.kind == "thing");
    assert_eq!(thing.unwrap().first_origin, KindEvidence::NO_ORIGIN);
}

fn arb_contribution() -> impl Strategy<Value = Contribution> {
    (
        prop::option::of(prop::sample::select(vec!["person", "pet", "place"])),
        prop::collection::vec(
            prop::sample::select(vec!["Vey", "Mellie", "M. Smith"]),
            0..3,
        ),
    )
        .prop_map(|(kind, others)| Contribution {
            origin: 0,
            kind,
            others,
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn any_commit_order_gives_an_entity_its_write_order_kind_and_name(
        (contributions, arrival) in prop::collection::vec(arb_contribution(), 1..6)
            .prop_flat_map(|mut contributions| {
                for (i, c) in contributions.iter_mut().enumerate() {
                    c.origin = 2 * i as u64 + 1;
                }
                let n = contributions.len();
                (Just(contributions), Just(strict(n)).prop_shuffle())
            })
    ) {
        let in_order = settle("Veyrana", &contributions, &strict(contributions.len()));
        let shuffled = settle("Veyrana", &contributions, &arrival);
        prop_assert_eq!(shuffled, in_order, "arrival order {:?}", arrival);
    }
}

#[test]
fn a_mention_row_records_its_sighting_beside_its_identity() {
    let (_dir, db) = store();
    let id = EntityId::new();
    commit(
        &db,
        id,
        "Ada",
        &Contribution {
            origin: 7,
            kind: None,
            others: Vec::new(),
        },
        T0 + 50,
    );
    let rtxn = db.read_txn().unwrap();
    let t = rtxn
        .open_table(crate::tables::entity_mention::ENTITY_MENTIONS_TABLE)
        .unwrap();
    let (_, row) = t.iter().unwrap().next().unwrap().unwrap();
    let row = row.value();
    assert_eq!(row.first_seen_at(), T0 + 50);
    assert_eq!(row.sighting().at_unix_nanos(), T0 + 7);
    assert_eq!(
        row.sighting().claim(),
        Some(OriginKey::new(7).unwrap().claim(0))
    );
}
