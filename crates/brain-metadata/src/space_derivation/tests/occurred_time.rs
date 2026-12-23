//! A statement carries the time its claim's own words cite, resolved on the
//! timeline: a calendar date with no zone is its UTC reading, the day it names
//! is the interval, and the source's "around" marks it approximate. The
//! space's occurred index names the statement for a window over that time
//! and drops it when the memory is forgotten. A claim citing no time carries
//! none: its memory's said-at dates it instead.

use super::liveness::{vocabulary, FixtureExtraction};
use super::own_account::{cites, statements};
use super::*;
use crate::tables::statement::statements_occurred_between;
use brain_core::nodes::AssertionKind;
use brain_core::time::{CivilDateTime, TimePrecision};

fn utc(year: i32, month: u8, day: u8) -> i64 {
    i64::try_from(
        CivilDateTime::new(year, month, day, 0, 0, 0, 0)
            .unwrap()
            .utc_nanos(),
    )
    .unwrap()
}

/// The statements of the space whose occurred time starts in `[from, until)`.
fn occurred_between(db: &crate::MetadataDb, from: i64, until: i64) -> Vec<StatementId> {
    let read = db.read_txn().unwrap();
    let budget = std::num::NonZeroUsize::new(16).unwrap();
    let scan =
        statements_occurred_between(&read, scope(), Some(from), Some(until), budget).unwrap();
    assert!(scan.complete());
    scan.statements().iter().map(|(id, _)| *id).collect()
}

fn only_statement_of(db: &crate::MetadataDb, memory: MemoryId) -> Statement {
    let cited: Vec<Statement> = statements(db)
        .into_iter()
        .filter(|statement| cites(statement, memory))
        .collect();
    let [statement] = cited.try_into().unwrap();
    statement
}

fn forget(db: &crate::MetadataDb, memory: MemoryId) {
    let txn = db.statement_write_txn().unwrap();
    crate::cascade::cascade_forget_to_cited_statements(&txn, scope(), memory, 0.2, AT + 1, None)
        .unwrap();
    txn.commit().unwrap();
}

#[test]
fn a_medication_start_date_is_the_statements_occurred_day_and_a_window_names_it() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Mara Lind started warfarin on 2024-03-02.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Mara Lind", "individual")]);
    input.ingested_at(AT);
    input.dated(
        (AssertionKind::Event, "started", &["Mara Lind", "warfarin"]),
        ("2024-03-02", "2024-03-02", TimePrecision::Day),
        false,
    );
    input.publish(&db, first, 10);

    let started = only_statement_of(&db, first);
    let occurred = started.occurred.expect("the cited date dates the claim");
    assert_eq!(occurred.start_unix_nanos(), utc(2024, 3, 2));
    assert_eq!(occurred.end_unix_nanos(), Some(utc(2024, 3, 3)));
    assert!(!occurred.approximate());
    assert_eq!(
        started.event_at_unix_nanos,
        u64::try_from(utc(2024, 3, 2)).ok(),
        "a zone-less date is its UTC reading"
    );

    assert_eq!(
        occurred_between(&db, utc(2024, 3, 1), utc(2024, 4, 1)),
        [started.id]
    );
    assert!(occurred_between(&db, utc(2024, 3, 3), utc(2024, 4, 1)).is_empty());
}

#[test]
fn an_approximate_deploy_date_is_marked_approximate_and_forgetting_the_memory_drops_it() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Acme Corp deployed v2 around 2025-07-14.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Acme Corp", "employer")]);
    input.ingested_at(AT);
    input.dated(
        (AssertionKind::Event, "deployed", &["Acme Corp", "v2"]),
        ("2025-07-14", "2025-07-14", TimePrecision::Day),
        true,
    );
    input.publish(&db, first, 10);

    let deployed = only_statement_of(&db, first);
    let occurred = deployed.occurred.expect("the cited date dates the claim");
    assert_eq!(occurred.start_unix_nanos(), utc(2025, 7, 14));
    assert!(occurred.approximate());
    let july = (utc(2025, 7, 1), utc(2025, 8, 1));
    assert_eq!(occurred_between(&db, july.0, july.1), [deployed.id]);

    forget(&db, first);
    assert!(
        occurred_between(&db, july.0, july.1).is_empty(),
        "a forgotten memory's statement leaves the occurred index"
    );
}

#[test]
fn a_claim_citing_no_time_carries_no_occurred_time_and_is_not_indexed() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let text = "Mara Lind takes warfarin.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Mara Lind", "individual")]);
    input.ingested_at(AT);
    input.candidate(AssertionKind::State, "takes", &["Mara Lind", "warfarin"]);
    input.publish(&db, first, 10);

    let takes = only_statement_of(&db, first);
    assert_eq!(takes.occurred, None);
    assert!(occurred_between(&db, i64::MIN, i64::MAX).is_empty());
}

mod property {
    use super::*;
    use proptest::prelude::*;

    const DAY: i64 = 86_400_000_000_000;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        /// Any claim whose words cite a calendar day carries that day as its
        /// occurred interval, approximate exactly when the source says so; a
        /// window over the day names it and a window after it does not; and
        /// forgetting the memory removes it from the index.
        #[test]
        fn every_cited_day_is_on_its_statement_and_in_the_index_until_forgotten(
            year in 1970_i32..2100,
            month in 1_u8..=12,
            day in 1_u8..=28,
            approximate in any::<bool>(),
            code in any::<bool>(),
        ) {
            let (_dir, db, first) = fixture();
            let vocabulary = vocabulary(&db);
            let date = format!("{year:04}-{month:02}-{day:02}");
            let (holder, key, verb, object) = if code {
                ("Acme Corp", "employer", "deployed", "v2")
            } else {
                ("Mara Lind", "individual", "started", "warfarin")
            };
            let text = format!("{holder} {verb} {object} on {date}.");
            let mut input = FixtureExtraction::new(&vocabulary, &text, &[(holder, key)]);
            input.ingested_at(AT);
            input.dated(
                (AssertionKind::Event, verb, &[holder, object]),
                (date.as_str(), date.as_str(), TimePrecision::Day),
                approximate,
            );
            input.publish(&db, first, 10);

            let stated = only_statement_of(&db, first);
            let start = utc(year, month, day);
            let occurred = stated.occurred.expect("a cited day dates the claim");
            prop_assert_eq!(occurred.start_unix_nanos(), start);
            prop_assert_eq!(occurred.end_unix_nanos(), Some(start + DAY));
            prop_assert_eq!(occurred.approximate(), approximate);
            prop_assert_eq!(occurred_between(&db, start, start + 1), vec![stated.id]);
            prop_assert!(occurred_between(&db, start + DAY, start + 2 * DAY).is_empty());

            forget(&db, first);
            prop_assert!(occurred_between(&db, start, start + 1).is_empty());
        }
    }
}
