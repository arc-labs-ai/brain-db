//! A denial in one memory and an affirmation of the same value in another are
//! that value's history when world time orders them: on a property whose value
//! changes, the later of the two holds the value from its own start and the
//! earlier one held it until then. A pair said at one instant, or on a property
//! whose values do not change, still contests the value.

use super::liveness::{vocabulary as space_vocabulary, FixtureExtraction};
use super::own_account::{
    cell, cites, publish_residence, residence, statements, subject_entity, Lives, FIRST_SAID,
    MOVE_SAID, PRIYA_IN_BERLIN,
};
use super::*;
use crate::statement::contest_claims;
use brain_core::nodes::{Polarity, PropertyValues, StateProperty};
use brain_core::truth::{Currency, Polarity as ClaimPolarity};

const PRIYA_NOT_IN_BERLIN: Lives = Lives {
    text: "Priya Raman no longer lives in Berlin.",
    person: "Priya Raman",
    city: "Berlin",
};

/// Publishes the denial of `lives`, received at `said`, with no new value
/// beside it, and returns the denied statement.
fn publish_denial(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    lives: &Lives,
    said: u64,
    property: StateProperty,
) -> Statement {
    let Lives { text, person, city } = *lives;
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let mut input =
        FixtureExtraction::new(vocabulary, text, &[(person, "person"), (city, "place")]);
    input.ingested_at(said);
    input.with_polarity(Polarity::Negative);
    input.stated_value("lives", &[person, city], None, property);
    input.publish(db, memory_id, lsn);
    let denied = statements(db)
        .into_iter()
        .filter(|s| cites(s, memory_id))
        .collect::<Vec<_>>();
    let [statement] = denied.try_into().unwrap();
    assert_eq!(statement.polarity, ClaimPolarity::Denied);
    statement
}

fn row(db: &crate::MetadataDb, of: &Statement) -> Statement {
    cell(db, of).into_iter().find(|s| s.id == of.id).unwrap()
}

fn assert_no_contest(db: &crate::MetadataDb, of: &Statement) {
    let txn = db.write_txn().unwrap();
    let contest = contest_claims(&txn, scope(), subject_entity(of), of.predicate).unwrap();
    assert!(contest.is_empty(), "no contest: {contest:#?}");
}

/// "Priya lives in Berlin", then months later "Priya no longer lives in
/// Berlin": Berlin held until the denial, and the denial is the cell's
/// current account of Berlin.
#[test]
fn a_later_denial_ends_the_value_an_earlier_memory_affirmed() {
    let (_dir, db, first) = fixture();
    let vocabulary = space_vocabulary(&db);
    let earlier = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, FIRST_SAID);
    let denial = publish_denial(
        &db,
        &vocabulary,
        memory(2),
        11,
        &PRIYA_NOT_IN_BERLIN,
        MOVE_SAID,
        residence(),
    );

    let affirmed = row(&db, &earlier);
    assert_eq!(affirmed.currency, Currency::Superseded, "{affirmed:#?}");
    assert_eq!(affirmed.superseded_by, Some(denial.id));
    assert_eq!(affirmed.valid_from_unix_nanos, Some(FIRST_SAID));
    assert_eq!(affirmed.valid_to_unix_nanos, Some(MOVE_SAID));

    let denial = row(&db, &denial);
    assert_eq!(denial.currency, Currency::Current, "{denial:#?}");
    assert_eq!(denial.valid_from_unix_nanos, Some(MOVE_SAID));
    assert_eq!(denial.valid_to_unix_nanos, None);
    assert_eq!(denial.supersedes, Some(earlier.id));
    assert_eq!(denial.chain_root, earlier.chain_root);
    assert_no_contest(&db, &earlier);
}

/// "Priya no longer lives in Berlin", then later "Priya lives in Berlin":
/// the later affirmation is current, whichever memory is derived first.
#[test]
fn a_later_affirmation_holds_over_an_earlier_denial_in_either_arrival_order() {
    // The denial is derived first.
    let (_dir, db, first) = fixture();
    let vocabulary = space_vocabulary(&db);
    let denial = publish_denial(
        &db,
        &vocabulary,
        first,
        10,
        &PRIYA_NOT_IN_BERLIN,
        FIRST_SAID,
        residence(),
    );
    let affirmed = publish_residence(&db, &vocabulary, memory(2), 11, &PRIYA_IN_BERLIN, MOVE_SAID);
    let affirmed = row(&db, &affirmed);
    assert_eq!(affirmed.currency, Currency::Current, "{affirmed:#?}");
    assert_eq!(affirmed.valid_to_unix_nanos, None);
    let denial = row(&db, &denial);
    assert_eq!(denial.currency, Currency::Superseded, "{denial:#?}");
    assert_eq!(denial.superseded_by, Some(affirmed.id));
    assert_eq!(denial.valid_to_unix_nanos, Some(MOVE_SAID));
    assert_no_contest(&db, &affirmed);

    // The affirmation is derived first, and the earlier-dated denial meets it.
    let (_dir, db, first) = fixture();
    let vocabulary = space_vocabulary(&db);
    let affirmed = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, MOVE_SAID);
    let denial = publish_denial(
        &db,
        &vocabulary,
        memory(2),
        11,
        &PRIYA_NOT_IN_BERLIN,
        FIRST_SAID,
        residence(),
    );
    let affirmed = row(&db, &affirmed);
    assert_eq!(affirmed.currency, Currency::Current, "{affirmed:#?}");
    assert_eq!(affirmed.valid_to_unix_nanos, None);
    let denial = row(&db, &denial);
    assert_eq!(denial.currency, Currency::Superseded, "{denial:#?}");
    assert_eq!(denial.superseded_by, Some(affirmed.id));
    assert_no_contest(&db, &affirmed);
}

/// Two memories said at one instant, one affirming Berlin and one denying
/// it, give no order: the value is contested.
#[test]
fn an_affirmation_and_a_denial_said_at_one_instant_contest_the_value() {
    let (_dir, db, first) = fixture();
    let vocabulary = space_vocabulary(&db);
    let affirmed = publish_residence(&db, &vocabulary, first, 10, &PRIYA_IN_BERLIN, MOVE_SAID);
    let denial = publish_denial(
        &db,
        &vocabulary,
        memory(2),
        11,
        &PRIYA_NOT_IN_BERLIN,
        MOVE_SAID,
        residence(),
    );
    assert_contested(&db, &affirmed, &denial);
}

/// A property whose values accumulate rather than change is not volatile: a
/// later denial of one of its values contests that value instead of ending
/// it.
#[test]
fn a_later_denial_on_a_property_whose_values_do_not_change_contests_the_value() {
    let many = || StateProperty::new("city lived in", PropertyValues::Many).unwrap();
    let (_dir, db, first) = fixture();
    let vocabulary = space_vocabulary(&db);
    let mut input = FixtureExtraction::new(
        &vocabulary,
        PRIYA_IN_BERLIN.text,
        &[("Priya Raman", "person"), ("Berlin", "place")],
    );
    input.ingested_at(FIRST_SAID);
    input.stated_value("lives", &["Priya Raman", "Berlin"], None, many());
    input.publish(&db, first, 10);
    let [affirmed] = statements(&db).try_into().unwrap();
    let denial = publish_denial(
        &db,
        &vocabulary,
        memory(2),
        11,
        &PRIYA_NOT_IN_BERLIN,
        MOVE_SAID,
        many(),
    );
    assert_contested(&db, &affirmed, &denial);
}

fn assert_contested(db: &crate::MetadataDb, affirmed: &Statement, denial: &Statement) {
    for claim in [affirmed, denial] {
        let claim = row(db, claim);
        assert_eq!(claim.currency, Currency::Contested, "{claim:#?}");
        assert_eq!(claim.valid_to_unix_nanos, None);
    }
    let txn = db.write_txn().unwrap();
    let mut contested: Vec<_> =
        contest_claims(&txn, scope(), subject_entity(affirmed), affirmed.predicate)
            .unwrap()
            .iter()
            .map(|claim| claim.id)
            .collect();
    contested.sort_unstable();
    let mut expected = vec![affirmed.id, denial.id];
    expected.sort_unstable();
    assert_eq!(contested, expected);
}
