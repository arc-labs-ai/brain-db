//! What a request receipt's stage clock guarantees.
//!
//! - Each stage reads the time since the previous mark, an unmarked stage
//!   reads none, and in-order stages sum exactly to the receipt's total.
//! - A second mark of a stage keeps the first and is counted, saturating.
//! - A mark at or before the clock's start reads zero; a stage longer than
//!   the receipt's field holds saturates.
//! - A mark earlier than the previous one (worker-captured instants arriving
//!   out of order) reads zero rather than a wrapped duration.

use std::thread;
use std::time::{Duration, Instant};

use brain_protocol::receipt::{Stage, StageTimings};
use brain_telemetry::StageClock;

fn stage(timings: &StageTimings, stage: Stage) -> Option<u64> {
    timings
        .iter()
        .find(|(index, _)| *index == stage as usize)
        .map(|(_, micros)| micros)
}

/// An instant at least `gap` after `from`.
fn after(from: Instant, gap: Duration) -> Instant {
    from.checked_add(gap).expect("a representable instant")
}

mod marks {
    use super::*;

    #[test]
    fn an_unmarked_stage_reads_none_and_a_clock_with_no_marks_totals_zero() {
        let clock = StageClock::start();
        let (timings, total) = clock.finish();
        for each in Stage::ALL {
            assert_eq!(stage(&timings, each), None, "{each:?}");
        }
        assert_eq!(total, 0);
    }

    #[test]
    fn stages_marked_in_order_sum_exactly_to_the_total() {
        let clock = StageClock::start();
        let base = Instant::now();
        let marks = [
            (Stage::Queue, 150),
            (Stage::Admit, 1_250),
            (Stage::Embed, 9_999),
            (Stage::Respond, 40_001),
        ];
        for (each, micros) in marks {
            clock.mark_at(each, after(base, Duration::from_micros(micros)));
        }
        let (timings, total) = clock.finish();
        let sum: u64 = timings.iter().map(|(_, micros)| micros).sum();
        assert_eq!(sum, total, "every microsecond is attributed to one stage");
        assert!(total >= 40_001, "{total}");
        assert_eq!(stage(&timings, Stage::Admit), Some(1_100));
        assert_eq!(stage(&timings, Stage::Embed), Some(8_749));
        assert_eq!(stage(&timings, Stage::Respond), Some(30_002));
        assert_eq!(
            stage(&timings, Stage::Route),
            None,
            "a skipped stage stays unmarked"
        );
    }

    #[test]
    fn a_second_mark_of_a_stage_keeps_the_first_and_is_counted() {
        let clock = StageClock::start();
        let base = Instant::now();
        clock.mark_at(Stage::Wal, after(base, Duration::from_millis(1)));
        let first = clock.duplicate_marks();
        clock.mark_at(Stage::Wal, after(base, Duration::from_millis(50)));
        clock.mark_at(Stage::Apply, after(base, Duration::from_millis(3)));
        assert_eq!((first, clock.duplicate_marks()), (0, 1));
        let (timings, total) = clock.finish();
        let wal = stage(&timings, Stage::Wal).expect("marked");
        assert!(
            wal < 50_000,
            "the second mark did not move the stage: {wal}"
        );
        assert_eq!(
            stage(&timings, Stage::Apply),
            Some(2_000),
            "the next stage runs from the first mark, not the ignored one"
        );
        assert_eq!(wal + 2_000, total);
    }

    #[test]
    fn duplicate_marks_saturate_at_the_counter_width() {
        let clock = StageClock::start();
        clock.mark(Stage::Queue);
        for _ in 0..300 {
            clock.mark(Stage::Queue);
        }
        assert_eq!(clock.duplicate_marks(), u8::MAX);
    }

    #[test]
    fn mark_records_the_time_since_the_previous_mark() {
        let clock = StageClock::start();
        thread::sleep(Duration::from_millis(2));
        clock.mark(Stage::Plan);
        let (timings, total) = clock.finish();
        let plan = stage(&timings, Stage::Plan).expect("marked");
        assert!(plan >= 2_000, "{plan}");
        assert_eq!(plan, total);
    }
}

mod edges {
    use super::*;

    #[test]
    fn a_mark_before_the_clock_started_reads_zero() {
        let before = Instant::now();
        thread::sleep(Duration::from_millis(1));
        let clock = StageClock::start();
        clock.mark_at(Stage::Queue, before);
        let (timings, total) = clock.finish();
        assert_eq!(stage(&timings, Stage::Queue), Some(0));
        assert_eq!(total, 0);
    }

    #[test]
    fn a_stage_longer_than_the_receipt_field_holds_saturates() {
        let clock = StageClock::start();
        let far = after(Instant::now(), Duration::from_secs(2 * 60 * 60));
        clock.mark_at(Stage::Execute, far);
        let (timings, total) = clock.finish();
        assert_eq!(stage(&timings, Stage::Execute), Some(u64::from(u32::MAX)));
        assert!(
            total >= 2 * 60 * 60 * 1_000_000,
            "the total keeps its width: {total}"
        );
    }

    #[test]
    fn a_stage_marked_before_the_previous_mark_reads_zero_not_a_wrapped_duration() {
        let clock = StageClock::start();
        let base = Instant::now();
        let early = after(base, Duration::from_millis(1));
        let late = after(base, Duration::from_millis(20));
        clock.mark_at(Stage::Retrieve, late);
        clock.mark_at(Stage::Rank, early);
        let (timings, total) = clock.finish();
        let retrieve = stage(&timings, Stage::Retrieve).expect("marked");
        assert!(retrieve >= 20_000, "{retrieve}");
        assert_eq!(
            stage(&timings, Stage::Rank),
            Some(0),
            "an out-of-order end is a zero-length stage, never ~71 minutes"
        );
        assert!(
            total >= retrieve,
            "a receipt's total never falls below one of its stages: {total} < {retrieve}"
        );
    }
}
