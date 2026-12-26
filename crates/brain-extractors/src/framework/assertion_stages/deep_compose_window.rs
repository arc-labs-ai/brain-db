//! Compose-window planning at its limits.
//!
//! Guarantees proven here, for `windows::plan`:
//! - an ASCII memory whose `ceil(bytes / 4)` estimate is within the token budget is one
//!   unit (an empty plan), and one byte more makes it a windowed plan;
//! - a window holds sentences while its token estimate stays within the budget,
//!   so an ASCII window of exactly `4 · tokens` bytes is kept and one more byte splits;
//! - a plan of exactly `max_windows` windows succeeds, one fewer succeeds, and one
//!   more is refused with `ComposeFailure::LimitExceeded`, both when the extra
//!   window is the trailing one and when it is found mid-text;
//! - `max_windows` is clamped to `1..=MAX_COMPOSE_WINDOWS`;
//! - every successful plan partitions the sentences: ordered, disjoint windows on
//!   sentence boundaries, separated only by whitespace, covering every sentence.
//!
//! Each non-ASCII code point counts as one estimated token.

use brain_core::nodes::assertion_derivation::{ComposeFailure, MAX_COMPOSE_WINDOWS};
use brain_core::time::Span;

use super::windows::{plan, sentence_spans, ComposeWindowLimits};

/// `n` three-byte sentences joined by one space. Under a one-token budget every
/// sentence fits alone (3 bytes) and no two fit together (7 bytes), so the plan
/// has exactly one window per sentence.
fn sentences(n: usize) -> String {
    vec!["Ab."; n].join(" ")
}

fn one_token(max_windows: usize) -> ComposeWindowLimits {
    ComposeWindowLimits::new(1, max_windows, 1)
}

fn slices<'a>(text: &'a str, windows: &[Span]) -> Vec<&'a str> {
    windows
        .iter()
        .map(|window| window.slice(text).expect("window inside the text"))
        .collect()
}

/// Asserts that `windows` partition the sentences of `text`.
fn assert_partition(text: &str, windows: &[Span]) {
    assert!(!windows.is_empty(), "a windowed plan has a window");
    let sentence_list = sentence_spans(text).collect::<Vec<_>>();
    assert_eq!(windows[0].start(), 0, "the first window starts the text");
    assert_eq!(
        windows.last().unwrap().end(),
        sentence_list.last().unwrap().end(),
        "the last window ends at the last sentence"
    );
    for pair in windows.windows(2) {
        assert!(
            pair[0].end() <= pair[1].start(),
            "windows are ordered and disjoint"
        );
        let gap = &text[pair[0].end() as usize..pair[1].start() as usize];
        assert!(
            gap.chars().all(char::is_whitespace),
            "only whitespace lies between windows: {gap:?}"
        );
    }
    for sentence in &sentence_list {
        let holders = windows
            .iter()
            .filter(|window| sentence.start() >= window.start() && sentence.end() <= window.end())
            .count();
        assert_eq!(
            holders, 1,
            "sentence {sentence:?} lies in exactly one window"
        );
    }
    for window in windows {
        let starts_on_sentence =
            sentence_list.iter().any(|s| s.start() == window.start()) || window.start() == 0;
        let ends_on_sentence = sentence_list.iter().any(|s| s.end() == window.end());
        assert!(
            starts_on_sentence && ends_on_sentence,
            "window {window:?} is sentence-aligned"
        );
    }
}

mod window_count {
    use super::*;

    #[test]
    fn exactly_max_compose_windows_sentence_windows_are_planned() {
        let text = sentences(MAX_COMPOSE_WINDOWS);
        let windows = plan(&text, ComposeWindowLimits::for_prompt(1, 1)).unwrap();
        assert_eq!(windows.len(), MAX_COMPOSE_WINDOWS);
        assert!(slices(&text, &windows).iter().all(|slice| *slice == "Ab."));
        assert_partition(&text, &windows);
    }

    #[test]
    fn one_window_below_the_maximum_is_planned() {
        let text = sentences(MAX_COMPOSE_WINDOWS - 1);
        let windows = plan(&text, ComposeWindowLimits::for_prompt(1, 1)).unwrap();
        assert_eq!(windows.len(), MAX_COMPOSE_WINDOWS - 1);
        assert_partition(&text, &windows);
    }

    #[test]
    fn one_window_past_the_maximum_is_refused_as_limit_exceeded() {
        let text = sentences(MAX_COMPOSE_WINDOWS + 1);
        assert_eq!(
            plan(&text, ComposeWindowLimits::for_prompt(1, 1)),
            Err(ComposeFailure::LimitExceeded)
        );
    }

    #[test]
    fn an_overflow_found_mid_text_is_refused_as_limit_exceeded() {
        let text = sentences(MAX_COMPOSE_WINDOWS + 2);
        assert_eq!(
            plan(&text, ComposeWindowLimits::for_prompt(1, 1)),
            Err(ComposeFailure::LimitExceeded)
        );
    }

    #[test]
    fn a_configured_cap_admits_exactly_its_count() {
        for (n, expected) in [
            (2, Ok(2)),
            (3, Ok(3)),
            (4, Err(ComposeFailure::LimitExceeded)),
            (5, Err(ComposeFailure::LimitExceeded)),
        ] {
            let text = sentences(n);
            let planned = plan(&text, one_token(3)).map(|windows| {
                assert_partition(&text, &windows);
                windows.len()
            });
            assert_eq!(planned, expected, "{n} sentences under a cap of 3");
        }
    }

    #[test]
    fn a_cap_above_the_maximum_is_clamped_to_the_maximum() {
        let fits = sentences(MAX_COMPOSE_WINDOWS);
        assert_eq!(
            plan(&fits, one_token(MAX_COMPOSE_WINDOWS + 100))
                .unwrap()
                .len(),
            MAX_COMPOSE_WINDOWS
        );
        let over = sentences(MAX_COMPOSE_WINDOWS + 1);
        assert_eq!(
            plan(&over, one_token(MAX_COMPOSE_WINDOWS + 100)),
            Err(ComposeFailure::LimitExceeded)
        );
    }

    #[test]
    fn a_zero_cap_is_clamped_to_one_window() {
        let one = "Unbreakable sentence.";
        assert_eq!(slices(one, &plan(one, one_token(0)).unwrap()), [one]);
        assert_eq!(
            plan(&sentences(2), one_token(0)),
            Err(ComposeFailure::LimitExceeded)
        );
    }

    #[test]
    fn a_memory_within_budget_is_never_refused_whatever_its_sentence_count() {
        let text = sentences(MAX_COMPOSE_WINDOWS + 1);
        let tokens = text.len().div_ceil(4);
        assert_eq!(
            plan(&text, ComposeWindowLimits::new(tokens, 1, 1)),
            Ok(Vec::new())
        );
    }
}

mod token_budget {
    use super::*;

    const TOKENS: usize = 4;

    #[test]
    fn a_text_of_exactly_four_bytes_per_token_stays_one_unit() {
        let text = "Aaaaaaa. Bbbbbb.";
        assert_eq!(text.len(), 4 * TOKENS);
        assert_eq!(
            plan(text, ComposeWindowLimits::for_prompt(TOKENS, 1)),
            Ok(Vec::new())
        );
    }

    #[test]
    fn a_text_one_byte_under_the_budget_stays_one_unit() {
        let text = "Aaaaaaa. Bbbbb.";
        assert_eq!(text.len(), 4 * TOKENS - 1);
        assert_eq!(
            plan(text, ComposeWindowLimits::for_prompt(TOKENS, 1)),
            Ok(Vec::new())
        );
    }

    #[test]
    fn one_byte_past_the_budget_makes_a_windowed_plan() {
        let text = "Aaaaaaa. Bbbbbbb.";
        assert_eq!(text.len(), 4 * TOKENS + 1);
        let windows = plan(text, ComposeWindowLimits::for_prompt(TOKENS, 1)).unwrap();
        assert_eq!(slices(text, &windows), ["Aaaaaaa.", "Bbbbbbb."]);
        assert_partition(text, &windows);
    }

    #[test]
    fn a_zero_token_budget_is_treated_as_one_token() {
        let text = "Ab. Cd.";
        let zero = plan(text, ComposeWindowLimits::for_prompt(0, 1)).unwrap();
        let one = plan(text, ComposeWindowLimits::for_prompt(1, 1)).unwrap();
        assert_eq!(zero, one);
        assert_eq!(slices(text, &zero), ["Ab.", "Cd."]);
    }
}

mod window_edge {
    use super::*;

    const TOKENS: usize = 3;

    #[test]
    fn a_window_of_exactly_four_bytes_per_token_keeps_both_sentences() {
        let text = "Aaaa. Bbbbb. Cc.";
        assert_eq!("Aaaa. Bbbbb.".len(), 4 * TOKENS);
        let windows = plan(text, ComposeWindowLimits::for_prompt(TOKENS, 1)).unwrap();
        assert_eq!(slices(text, &windows), ["Aaaa. Bbbbb.", "Cc."]);
        assert_partition(text, &windows);
    }

    #[test]
    fn one_byte_more_moves_the_sentence_into_the_next_window() {
        let text = "Aaaa. Bbbbbb. Cc.";
        assert_eq!("Aaaa. Bbbbbb.".len(), 4 * TOKENS + 1);
        let windows = plan(text, ComposeWindowLimits::for_prompt(TOKENS, 1)).unwrap();
        assert_eq!(slices(text, &windows), ["Aaaa.", "Bbbbbb. Cc."]);
        assert_partition(text, &windows);
    }

    #[test]
    fn the_whitespace_between_sentences_counts_against_the_window() {
        let tight = "Aaaa. Bbbbb. Cc.";
        let spaced = "Aaaa.  Bbbbb. Cc.";
        let limits = ComposeWindowLimits::for_prompt(TOKENS, 1);
        assert_eq!(
            slices(tight, &plan(tight, limits).unwrap())[0],
            "Aaaa. Bbbbb."
        );
        assert_eq!(slices(spaced, &plan(spaced, limits).unwrap())[0], "Aaaa.");
    }

    #[test]
    fn a_window_after_a_split_does_not_count_the_leading_whitespace() {
        let text = "Aaaaaaaaaaaaaa.     Bbbb. Ccccc.";
        let windows = plan(text, ComposeWindowLimits::for_prompt(TOKENS, 1)).unwrap();
        assert_eq!(slices(text, &windows), ["Aaaaaaaaaaaaaa.", "Bbbb. Ccccc."]);
        assert_eq!(windows[1].slice(text).unwrap().len(), 4 * TOKENS);
        assert_partition(text, &windows);
    }

    #[test]
    fn a_window_ends_at_the_last_sentence_not_at_trailing_whitespace() {
        let text = "Aaaa. Bbbbbb. Cc.   ";
        let windows = plan(text, ComposeWindowLimits::for_prompt(TOKENS, 1)).unwrap();
        assert_eq!(
            windows.last().unwrap().end() as usize,
            text.trim_end().len()
        );
        assert_partition(text, &windows);
    }
}

mod token_estimate {
    use super::*;

    #[test]
    fn mixed_script_windows_round_ascii_bytes_across_sentences() {
        let text = "ab你。cd你。你!";
        let windows = plan(text, ComposeWindowLimits::for_prompt(5, 1)).unwrap();

        assert_eq!(slices(text, &windows), ["ab你。cd你。", "你!"]);
        assert_partition(text, &windows);
    }

    #[test]
    fn cjk_windows_stay_within_the_estimated_token_budget() {
        let tokens = 6;
        let sentence = "你好你。";
        let text = format!("{sentence}{sentence}");
        assert_eq!(text.len(), 4 * tokens);
        assert!(text.chars().count() > tokens);
        let windows = plan(&text, ComposeWindowLimits::for_prompt(tokens, 1)).unwrap();
        let parts = slices(&text, &windows);
        assert_eq!(parts, [sentence, sentence]);
        assert!(parts.iter().all(|part| part.chars().count() <= tokens));
        assert_partition(&text, &windows);

        let text = format!("{text}{sentence}");
        let windows = plan(&text, ComposeWindowLimits::for_prompt(tokens, 1)).unwrap();
        let parts = slices(&text, &windows);
        assert_eq!(parts, [sentence, sentence, sentence]);
        assert!(parts.iter().all(|part| part.chars().count() <= tokens));
        assert_partition(&text, &windows);
    }
}
