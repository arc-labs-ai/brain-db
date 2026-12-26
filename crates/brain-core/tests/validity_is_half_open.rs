//! A fact's validity is the half-open window `[from, to)`: it is in force at
//! `t` exactly when `from <= t < to`, and a window whose end is its start is in
//! force at no instant. Every reader decides through the same predicate, so a
//! single-valued slot never has two holders at one instant.

use brain_core::nodes::relation::{ValidityFilter, ValidityInterval};
use proptest::prelude::*;

fn in_force(from: Option<u64>, to: Option<u64>, at: u64) -> bool {
    from.is_none_or(|from| from <= at) && to.is_none_or(|to| at < to)
}

proptest! {
    /// A claim displaced by a successor closes where the successor starts,
    /// or at its own start when the successor began earlier; at no instant
    /// are both in force, through either reader.
    #[test]
    fn a_displaced_claim_and_its_successor_never_hold_at_the_same_instant(
        from in proptest::option::of(any::<u64>()),
        successor_start in any::<u64>(),
        offset in any::<i8>(),
    ) {
        let displaced = ValidityInterval::open_from(from).closed_by(successor_start);
        let successor = ValidityInterval::open_from(Some(successor_start));
        let pivot = displaced.to().expect("a closed window has an end");
        for at in [pivot, successor_start, pivot.saturating_add_signed(i64::from(offset))] {
            let holders = [displaced, successor]
                .into_iter()
                .filter(|window| ValidityFilter::AsOf(at).admits(window.from(), window.to()))
                .count();
            prop_assert!(holders <= 1, "{holders} holders at {at}: {displaced:?} {successor:?}");
            prop_assert!(!(displaced.holds_at(at) && successor.holds_at(at)));
        }
    }

    /// The as-of filter, the window filter over one tick and the shared
    /// predicate all answer `from <= t < to` for any stored bounds; an end
    /// before its start is in force at no instant.
    #[test]
    fn every_reader_answers_from_at_or_before_t_and_t_before_to(
        from in proptest::option::of(any::<u64>()),
        to in proptest::option::of(any::<u64>()),
        at in any::<u64>(),
    ) {
        let window = ValidityInterval::stored(from, to);
        let expected = in_force(from, to, at);
        prop_assert_eq!(window.holds_at(at), expected);
        prop_assert_eq!(ValidityFilter::AsOf(at).admits(from, to), expected);
        prop_assert_eq!(window.holds_during(Some(at), at.checked_add(1)), expected);
        prop_assert!(ValidityFilter::Any.admits(from, to));
    }

    /// A window whose end is its start holds at no instant and overlaps no
    /// query window, however wide.
    #[test]
    fn an_empty_window_is_in_force_at_no_instant(
        start in any::<u64>(),
        at in any::<u64>(),
        lo in proptest::option::of(any::<u64>()),
        hi in proptest::option::of(any::<u64>()),
    ) {
        let empty = ValidityInterval::open_from(Some(start)).closed_by(start);
        prop_assert!(empty.is_empty());
        prop_assert!(!empty.holds_at(at));
        prop_assert!(!empty.holds_during(lo, hi));
        prop_assert!(empty.has_ended_by(at));
        prop_assert!(!empty.starts_after(at));
        if let Ok(filter) = ValidityFilter::window(lo, hi) {
            prop_assert!(!filter.admits(Some(start), Some(start)));
        }
    }
}

/// A window meets the query `[lo, hi)` exactly when it is in force at one of
/// its instants: the first instant it is in force inside the query is the
/// later of the two starts.
#[test]
fn a_window_meets_a_query_window_exactly_when_it_holds_at_one_of_its_instants() {
    let bounds = [None, Some(0), Some(1), Some(5), Some(9), Some(10)];
    for from in bounds {
        for to in bounds {
            if matches!((from, to), (Some(from), Some(to)) if from > to) {
                continue;
            }
            let window = ValidityInterval::stored(from, to);
            for lo in bounds {
                for hi in bounds {
                    let first = lo.unwrap_or(0).max(from.unwrap_or(0));
                    let expected = hi.is_none_or(|hi| first < hi) && window.holds_at(first);
                    assert_eq!(
                        window.holds_during(lo, hi),
                        expected,
                        "{window:?} in [{lo:?}, {hi:?})"
                    );
                }
            }
        }
    }
}
