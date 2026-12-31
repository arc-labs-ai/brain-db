//! One memory's account of a property never contests itself: a value it
//! denies, or reports a change away from, held until the memory's own end of
//! it, and the value it says holds is the cell's current value. Two memories
//! that give no order between their values still contest, and the values of a
//! many-valued property still accumulate.

use super::liveness::{vocabulary, FixtureExtraction};
use super::*;
use crate::statement::contest_claims;
use crate::tables::statement::statement_from_metadata;
use brain_core::nodes::{AssertionKind, Polarity, PropertyValues, StateProperty, StructuralSlot};
use brain_core::truth::{Currency, Polarity as ClaimPolarity};

pub const DAY: u64 = 86_400_000_000_000;
/// When the earlier memory was received, before the derivations run at `AT`.
pub const FIRST_SAID: u64 = AT - 200 * DAY;
/// When the memory reporting the move was received, months later.
pub const MOVE_SAID: u64 = AT - 25 * DAY;

pub fn residence() -> StateProperty {
    StateProperty::new("city of residence", PropertyValues::One).unwrap()
}

/// Every statement on record.
pub fn statements(db: &crate::MetadataDb) -> Vec<Statement> {
    let read = db.read_txn().unwrap();
    let table = crate::space_stats::statement_snapshot(&read).unwrap();
    table
        .iter()
        .unwrap()
        .map(|entry| statement_from_metadata(&entry.unwrap().1.value()).unwrap())
        .collect()
}

/// Every statement in the cell of `like`: one subject, one predicate.
pub fn cell(db: &crate::MetadataDb, like: &Statement) -> Vec<Statement> {
    statements(db)
        .into_iter()
        .filter(|s| s.subject == like.subject && s.predicate == like.predicate)
        .collect()
}

/// Whether `s` cites `memory` among its evidence.
pub fn cites(s: &Statement, memory: MemoryId) -> bool {
    match &s.evidence {
        brain_core::EvidenceRef::Inline(entries) => {
            entries.iter().any(|entry| entry.memory_id == memory)
        }
        brain_core::EvidenceRef::Overflow(_) => panic!("one memory's evidence is inline"),
    }
}

pub fn subject_entity(s: &Statement) -> EntityId {
    match s.subject {
        SubjectRef::Entity(entity) => entity,
        ref other => panic!("entity subject expected: {other:?}"),
    }
}

/// A memory stating where a person lives, its time uncited.
pub struct Lives {
    pub text: &'static str,
    pub person: &'static str,
    pub city: &'static str,
}

pub const PRIYA_IN_BERLIN: Lives = Lives {
    text: "Priya Raman lives in Berlin.",
    person: "Priya Raman",
    city: "Berlin",
};

const PRIYA_IN_AMSTERDAM: Lives = Lives {
    text: "Priya Raman lives in Amsterdam.",
    person: "Priya Raman",
    city: "Amsterdam",
};

/// Publishes `lives`, received at `said`, and returns its residence
/// statement.
pub fn publish_residence(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    lives: &Lives,
    said: u64,
) -> Statement {
    let Lives { text, person, city } = *lives;
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let mut input =
        FixtureExtraction::new(vocabulary, text, &[(person, "person"), (city, "place")]);
    input.ingested_at(said);
    input.stated_value("lives", &[person, city], None, residence());
    input.publish(db, memory_id, lsn);
    let residence = statements(db)
        .into_iter()
        .filter(|s| cites(s, memory_id))
        .collect::<Vec<_>>();
    let [statement] = residence.try_into().unwrap();
    statement
}

/// The move as the compose contract states it, in `order`: the change from
/// Berlin to Amsterdam, Amsterdam as the residence that holds, Berlin denied,
/// and Berlin as the residence held before the change, its time uncited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fact {
    Change,
    Holds,
    Denied,
    HeldBefore,
}

const MOVE: &str = "Priya Raman has moved from Berlin to Amsterdam; she no longer lives in Berlin.";

fn publish_move(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    order: [Fact; 4],
) {
    seed_memory(db, memory_id, Some(SUBJECT));
    let mut input = FixtureExtraction::new(
        vocabulary,
        MOVE,
        &[
            ("Priya Raman", "person"),
            ("Berlin", "place"),
            ("Amsterdam", "place"),
        ],
    );
    input.ingested_at(MOVE_SAID);
    for fact in order {
        match fact {
            Fact::Change => {
                let roles = vec![
                    input.slot_role(StructuralSlot::Subject, "Priya Raman"),
                    input.slot_role(StructuralSlot::Origin, "Berlin"),
                    input.slot_role(StructuralSlot::Destination, "Amsterdam"),
                ];
                input.push(AssertionKind::Event, "moved", roles, Vec::new(), None);
            }
            Fact::Holds => {
                input.stated_value("moved", &["Priya Raman", "Amsterdam"], None, residence());
            }
            Fact::Denied => {
                input.with_polarity(Polarity::Negative);
                input.stated_value("lives", &["Priya Raman", "Berlin"], None, residence());
                input.with_polarity(Polarity::Positive);
            }
            Fact::HeldBefore => {
                input.stated_value("moved", &["Priya Raman", "Berlin"], None, residence());
            }
        }
    }
    input.publish(db, memory_id, lsn);
}

/// Asserts the residence cell after "lives in Berlin" and then the move:
/// Amsterdam is the one current value, open from the move and continuing the
/// earlier Berlin claim's chain; every affirmed Berlin claim ended at the
/// move; Berlin's denial stands; and the cell holds no contest.
fn assert_moved(db: &crate::MetadataDb, earlier: &Statement, order: [Fact; 4]) {
    let rows = cell(db, earlier);
    let berlin = &earlier.object;
    let amsterdam: Vec<_> = rows.iter().filter(|s| s.object != *berlin).collect();
    let [amsterdam] = amsterdam.as_slice() else {
        panic!("{order:?}: one Amsterdam claim: {rows:#?}");
    };
    assert_eq!(amsterdam.currency, Currency::Current, "{order:?}");
    assert_eq!(amsterdam.polarity, ClaimPolarity::Affirmed, "{order:?}");
    assert_eq!(
        amsterdam.valid_from_unix_nanos,
        Some(MOVE_SAID),
        "{order:?}"
    );
    assert_eq!(amsterdam.valid_to_unix_nanos, None, "{order:?}");
    assert_eq!(amsterdam.supersedes, Some(earlier.id), "{order:?}");
    assert_eq!(amsterdam.chain_root, earlier.chain_root, "{order:?}");

    let first = rows.iter().find(|s| s.id == earlier.id).unwrap();
    assert_eq!(first.currency, Currency::Superseded, "{order:?}");
    assert_eq!(first.superseded_by, Some(amsterdam.id), "{order:?}");
    assert_eq!(first.valid_to_unix_nanos, Some(MOVE_SAID), "{order:?}");

    for claim in rows.iter().filter(|s| s.object == *berlin) {
        assert_ne!(claim.currency, Currency::Contested, "{order:?}: {claim:#?}");
        if claim.polarity == ClaimPolarity::Affirmed {
            assert!(
                claim.valid_to_unix_nanos.is_some_and(|to| to <= MOVE_SAID),
                "{order:?}: an affirmed Berlin claim ended at the move: {claim:#?}"
            );
        } else {
            assert_eq!(claim.currency, Currency::Current, "{order:?}");
        }
    }
    assert!(
        rows.iter()
            .any(|s| s.object == *berlin && s.polarity == ClaimPolarity::Denied),
        "{order:?}: the denial is on record"
    );

    let txn = db.write_txn().unwrap();
    let contest =
        contest_claims(&txn, scope(), subject_entity(earlier), earlier.predicate).unwrap();
    assert!(contest.is_empty(), "{order:?}: no contest: {contest:#?}");
}

#[test]
fn a_move_that_denies_the_old_city_leaves_the_new_city_current_and_the_old_city_ended() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
    let order = [Fact::Change, Fact::Holds, Fact::Denied, Fact::HeldBefore];
    publish_move(&db, &vocabulary, memory(2), 11, order);
    assert_moved(&db, &earlier, order);

    let held_before = cell(&db, &earlier)
        .into_iter()
        .find(|s| {
            s.object == earlier.object
                && s.polarity == ClaimPolarity::Affirmed
                && cites(s, memory(2))
        })
        .unwrap();
    assert_eq!(held_before.valid_from_unix_nanos, None, "start unstated");
    assert_eq!(held_before.valid_to_unix_nanos, Some(MOVE_SAID));
}

#[test]
fn the_order_a_memory_states_its_facts_in_does_not_change_the_cell() {
    for order in [
        [Fact::Denied, Fact::HeldBefore, Fact::Change, Fact::Holds],
        [Fact::HeldBefore, Fact::Denied, Fact::Holds, Fact::Change],
        [Fact::Holds, Fact::HeldBefore, Fact::Denied, Fact::Change],
    ] {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
        publish_move(&db, &vocabulary, memory(2), 11, order);
        assert_moved(&db, &earlier, order);
    }
}

/// "Priya moved from Berlin to Amsterdam" with no denial: the change alone
/// ends the old city, in the same way.
#[test]
fn a_reported_change_alone_ends_the_value_it_left() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
    let text = "Priya Raman moved from Berlin to Amsterdam.";
    seed_memory(&db, memory(2), Some(SUBJECT));
    let mut input = FixtureExtraction::new(
        &vocabulary,
        text,
        &[
            ("Priya Raman", "person"),
            ("Berlin", "place"),
            ("Amsterdam", "place"),
        ],
    );
    input.ingested_at(MOVE_SAID);
    let roles = vec![
        input.slot_role(StructuralSlot::Subject, "Priya Raman"),
        input.slot_role(StructuralSlot::Origin, "Berlin"),
        input.slot_role(StructuralSlot::Destination, "Amsterdam"),
    ];
    input.push(AssertionKind::Event, "moved", roles, Vec::new(), None);
    input.stated_value("moved", &["Priya Raman", "Amsterdam"], None, residence());
    input.stated_value("moved", &["Priya Raman", "Berlin"], None, residence());
    input.publish(&db, memory(2), 11);

    let rows = cell(&db, &earlier);
    let current: Vec<_> = rows
        .iter()
        .filter(|s| s.currency == Currency::Current && s.valid_to_unix_nanos.is_none())
        .collect();
    let [amsterdam] = current.as_slice() else {
        panic!("one value in force: {rows:#?}");
    };
    assert_ne!(amsterdam.object, earlier.object);
    assert_eq!(amsterdam.chain_root, earlier.chain_root);
    assert!(rows.iter().all(|s| s.currency != Currency::Contested));
}

/// Two memories said at one instant, each naming a different value with no
/// change or denial to order them, still contest the cell.
#[test]
fn two_memories_naming_different_values_for_one_instant_still_contest() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let berlin = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, MOVE_SAID);
    let amsterdam = publish_residence(
        &db,
        &vocabulary,
        memory(2),
        11,
        &PRIYA_IN_AMSTERDAM,
        MOVE_SAID,
    );
    for row in cell(&db, &berlin) {
        assert_eq!(row.currency, Currency::Contested, "{row:#?}");
        assert_eq!(row.valid_to_unix_nanos, None);
    }
    let txn = db.write_txn().unwrap();
    let mut contested: Vec<_> =
        contest_claims(&txn, scope(), subject_entity(&berlin), berlin.predicate)
            .unwrap()
            .iter()
            .map(|claim| claim.id)
            .collect();
    contested.sort_unstable();
    let mut expected = vec![berlin.id, amsterdam.id];
    expected.sort_unstable();
    assert_eq!(contested, expected);
}

/// A memory naming two values of a one-valued property with nothing in its
/// own account to order them leaves them contesting: only a denial or a
/// reported change ends a value.
#[test]
fn one_memory_naming_two_values_without_an_order_still_contests() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Priya Raman lives in Berlin and lives in Amsterdam.";
    let mut input = FixtureExtraction::new(
        &vocabulary,
        text,
        &[
            ("Priya Raman", "person"),
            ("Berlin", "place"),
            ("Amsterdam", "place"),
        ],
    );
    input.ingested_at(MOVE_SAID);
    input.stated_value("lives", &["Priya Raman", "Berlin"], None, residence());
    input.stated_value("lives", &["Priya Raman", "Amsterdam"], None, residence());
    input.publish(&db, first, 10);
    let rows = statements(&db);
    assert_eq!(rows.len(), 2, "{rows:#?}");
    for row in rows {
        assert_eq!(row.currency, Currency::Contested, "{row:#?}");
        assert_eq!(row.valid_to_unix_nanos, None);
    }
}

/// A many-valued property keeps every value the memory affirms, beside a
/// value it denies: "Leah plays chess and the cello, not the piano".
#[test]
fn a_denial_beside_many_valued_values_ends_none_of_them() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Leah plays chess and the cello, not the piano.";
    let many = || StateProperty::new("instrument played", PropertyValues::Many).unwrap();
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Leah", "person")]);
    input.ingested_at(MOVE_SAID);
    input.stated_value("plays", &["Leah", "chess"], None, many());
    input.stated_value("plays", &["Leah", "the cello"], None, many());
    input.with_polarity(Polarity::Negative);
    input.stated_value("plays", &["Leah", "the piano"], None, many());
    input.publish(&db, first, 10);

    let rows = statements(&db);
    let affirmed: Vec<_> = rows
        .iter()
        .filter(|s| s.polarity == ClaimPolarity::Affirmed)
        .collect();
    assert_eq!(affirmed.len(), 2, "{rows:#?}");
    for row in affirmed {
        assert_eq!(row.currency, Currency::Current, "{row:#?}");
        assert_eq!(row.valid_from_unix_nanos, Some(MOVE_SAID));
        assert_eq!(row.valid_to_unix_nanos, None);
    }
}

/// A memory whose first fact naming a new entity is a denial still projects
/// every fact: "Leah does not play the piano; she plays chess" creates Leah
/// though its affirmation is applied first.
#[test]
fn a_denial_naming_a_new_entity_first_still_projects_the_affirmation_after_it() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Leah does not play the piano; Leah plays chess.";
    let many = || StateProperty::new("instrument played", PropertyValues::Many).unwrap();
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Leah", "person")]);
    input.ingested_at(MOVE_SAID);
    input.with_polarity(Polarity::Negative);
    input.stated_value("play", &["Leah", "the piano"], None, many());
    input.with_polarity(Polarity::Positive);
    input.stated_value("plays", &["Leah", "chess"], None, many());
    input.publish(&db, first, 10);

    let rows = statements(&db);
    assert_eq!(rows.len(), 2, "{rows:#?}");
    let [denied, affirmed] = [ClaimPolarity::Denied, ClaimPolarity::Affirmed].map(|polarity| {
        rows.iter()
            .find(|s| s.polarity == polarity)
            .unwrap_or_else(|| panic!("{polarity:?} claim: {rows:#?}"))
    });
    assert_eq!(subject_entity(denied), subject_entity(affirmed));
    assert_eq!(affirmed.currency, Currency::Current, "{affirmed:#?}");
}
