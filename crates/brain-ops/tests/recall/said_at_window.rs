//! The said-at window through RECALL: memories said inside it rank above
//! close ones said outside it, no memory is removed, and a recall without a
//! window ranks as before. A source time with no zone is the instant its
//! calendar reading names in UTC.

use brain_core::time::CivilDateTime;
use brain_metadata::tables::memory::{memories_said_between, MemoryMetadata};
use brain_protocol::ops::memory::RecallTimeWindowWire;

use super::*;

const DAY: i64 = 86_400 * 1_000_000_000;

/// Two tellings close enough that the cue ranks both.
const TELLINGS: [&str; 2] = [
    "Okoro replaced the intake valve at pump station P7",
    "Okoro replaced the outlet valve at pump station P7",
];

/// As a chat or log records when it was said: a calendar time to the
/// minute with no zone.
fn said_on(year: i32, month: u8, day: u8) -> CreatedAt {
    let civil = CivilDateTime::new(year, month, day, 13, 56, 0, 0).unwrap();
    CreatedAt::new(TimePoint::Civil(civil), TimePrecision::Minute, None).unwrap()
}

fn utc_midnight(year: i32, month: u8, day: u8) -> i64 {
    i64::try_from(
        CivilDateTime::new(year, month, day, 0, 0, 0, 0)
            .unwrap()
            .utc_nanos(),
    )
    .unwrap()
}

fn ask(cue: &str, window: Option<RecallTimeWindowWire>) -> RecallRequest {
    RecallRequest {
        include_text: true,
        time_window: window,
        ..recall_req(cue, 5)
    }
}

fn range(from: i64, until: i64) -> Option<RecallTimeWindowWire> {
    Some(RecallTimeWindowWire {
        from_unix_nanos: Some(from),
        until_unix_nanos: Some(until),
        reference_unix_nanos: None,
    })
}

fn order(frame: &RecallResponseFrame) -> Vec<u128> {
    frame.memories.iter().map(|hit| hit.memory_id).collect()
}

fn texts(frame: &RecallResponseFrame) -> Vec<String> {
    frame.memories.iter().map(|hit| hit.text.clone()).collect()
}

/// Seed the tellings in order, each said on its date.
async fn seed(fix: &Fixture, dates: [CreatedAt; 2]) -> [u128; 2] {
    let [first, second] = dates;
    [
        fix.seed_with_created_at(TELLINGS[0], Some(first)).await,
        fix.seed_with_created_at(TELLINGS[1], Some(second)).await,
    ]
}

fn row(fix: &Fixture, id: u128) -> MemoryMetadata {
    let db = redb::Database::open(fix.paths.records()).unwrap();
    let read = redb::ReadableDatabase::begin_read(&db).unwrap();
    read.open_table(MEMORIES_TABLE)
        .unwrap()
        .get(id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value()
}

#[test]
fn a_zone_less_said_at_is_its_calendar_reading_in_utc_and_is_indexed() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let [may, july] = seed(&fix, [said_on(2023, 5, 7), said_on(2023, 7, 20)]).await;
        let at = utc_midnight(2023, 5, 7) + (13 * 60 + 56) * 60 * 1_000_000_000;
        assert_eq!(row(&fix, may).said_at_unix_nanos(), Some(at));

        let db = redb::Database::open(fix.paths.records()).unwrap();
        let read = redb::ReadableDatabase::begin_read(&db).unwrap();
        let scope = RowScope::new(fix.published.namespace(), fix.space);
        let budget = std::num::NonZeroUsize::new(8).unwrap();
        let named = |from, until| {
            memories_said_between(&read, scope, from, until, budget)
                .unwrap()
                .memories()
                .iter()
                .map(|(id, _)| id.raw())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            named(
                Some(utc_midnight(2023, 5, 7)),
                Some(utc_midnight(2023, 5, 8))
            ),
            [may]
        );
        assert_eq!(named(None, None), [may, july]);
        assert!(named(Some(at + 1), Some(utc_midnight(2023, 7, 20))).is_empty());
        let one = std::num::NonZeroUsize::MIN;
        assert!(!memories_said_between(&read, scope, None, None, one)
            .unwrap()
            .complete());
    })
}

#[test]
fn memories_said_in_the_window_rank_above_ones_said_outside_it() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let ids = seed(&fix, [said_on(2023, 5, 7), said_on(2023, 7, 20)]).await;
        let cue = "Which valve did Okoro replace at pump station P7?";
        let unwindowed = order(&fix.recall(ask(cue, None)).await.unwrap());
        assert_eq!(unwindowed.len(), 2, "the cue ranks both tellings");
        let lower = unwindowed[1];
        let (from, until) = if lower == ids[0] {
            (utc_midnight(2023, 5, 7), utc_midnight(2023, 5, 8))
        } else {
            (utc_midnight(2023, 7, 20), utc_midnight(2023, 7, 21))
        };

        let windowed = order(&fix.recall(ask(cue, range(from, until))).await.unwrap());
        assert_eq!(windowed, [lower, unwindowed[0]]);
    })
}

#[test]
fn a_window_no_memory_was_said_in_leaves_the_ranking_unchanged() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        seed(&fix, [said_on(2023, 5, 7), said_on(2023, 7, 20)]).await;
        let cue = "Which valve did Okoro replace at pump station P7?";
        let unwindowed = fix.recall(ask(cue, None)).await.unwrap();
        let elsewhere = range(utc_midnight(2020, 1, 1), utc_midnight(2020, 1, 1) + DAY);
        let windowed = fix.recall(ask(cue, elsewhere)).await.unwrap();
        assert_eq!(order(&windowed), order(&unwindowed));
        let scores = |frame: &RecallResponseFrame| -> Vec<u32> {
            frame
                .memories
                .iter()
                .map(|hit| hit.fused_score.to_bits())
                .collect()
        };
        assert_eq!(scores(&windowed), scores(&unwindowed));
    })
}

#[test]
fn a_non_english_numeric_date_in_the_cue_raises_the_memory_said_that_day() {
    run_in_glommio(|| async {
        let cue = "Welches Ventil hat Okoro am 25.05.2023 an Pumpstation P7 ersetzt?";
        // Neither telling was said on the cue's date: the cue's own order.
        let undated = build_fixture();
        seed(&undated, [said_on(2023, 1, 3), said_on(2023, 1, 4)]).await;
        let unwindowed = texts(&undated.recall(ask(cue, None)).await.unwrap());
        assert_eq!(unwindowed.len(), 2, "the cue ranks both tellings");

        // The same tellings, the lower one said on the cue's date.
        let dated = build_fixture();
        let lower_first = unwindowed[1] == TELLINGS[0];
        let dates = if lower_first {
            [said_on(2023, 5, 25), said_on(2023, 1, 4)]
        } else {
            [said_on(2023, 1, 3), said_on(2023, 5, 25)]
        };
        seed(&dated, dates).await;
        let windowed = texts(&dated.recall(ask(cue, None)).await.unwrap());
        assert_eq!(windowed, [unwindowed[1].clone(), unwindowed[0].clone()]);
    })
}

#[test]
fn a_window_that_is_neither_a_range_nor_a_reference_is_refused() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        for window in [
            RecallTimeWindowWire::default(),
            RecallTimeWindowWire {
                from_unix_nanos: Some(1),
                reference_unix_nanos: Some(1),
                ..RecallTimeWindowWire::default()
            },
            RecallTimeWindowWire {
                from_unix_nanos: Some(2),
                until_unix_nanos: Some(2),
                ..RecallTimeWindowWire::default()
            },
        ] {
            assert!(
                matches!(
                    fix.recall(ask("Okoro", Some(window))).await,
                    Err(OpError::InvalidRequest(_))
                ),
                "{window:?}"
            );
        }
    })
}
