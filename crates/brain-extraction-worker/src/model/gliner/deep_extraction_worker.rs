//! Deep tests of the extraction worker's own guarantees, with no model bundle
//! unless a test says otherwise.
//!
//! What this file proves:
//! - `span_decode`: GLiNER character spans become byte spans of the memory
//!   that slice exactly the surface the model reported, at any window offset
//!   and over multibyte text; the period GLiNER appends to a window that does
//!   not end in ASCII `.`, `!` or `?` never reaches a span; one invalid span
//!   fails only its own label group; overlapping windows keep one span at its
//!   highest score; and the 4096-span memory budget is enforced and returned
//!   by a failed group.
//! - `admission`: a zero activation budget refuses every window as a
//!   retryable memory limit and the admission loop still drains.
//! - `request_limits`: request validation at each of its limits.
//! - `framing`: the length-prefixed frame reader and writer at their edges.
//! - `scheduler`: submit-time deadline, overload and disconnect paths.
//! - `windows`: the classifier input cap at its byte and character edges.
//! - `crash`: a panicking batch returns internal while another batch completes.
//!   The pool keeps running after a job panics outside batch containment.
//!
//! The period rule is checked against the vendored gliner-rs 0.3.1
//! (`crates/vendor/gliner-rs/src/processor.rs`, `Processor::prepare`): an empty
//! text becomes ".", a text ending in ASCII `.`, `!` or `?` is kept, and every
//! other text gets "." appended before word splitting.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use super::admission::{Admission, EncoderShape};
use super::spans::{Predictions, Window};
use super::windows::classifier_prefix;
use crate::protocol::{Failure, Input, Label, LabelGroup};

/// Spans one memory may hold across its label groups (`spans.rs`).
const MAX_MEMORY_SPANS: usize = 4096;

fn group(group_id: u16, labels: &[(u16, &str)]) -> LabelGroup {
    LabelGroup {
        group_id,
        labels: labels
            .iter()
            .map(|&(label_id, prompt)| Label {
                label_id,
                prompt: prompt.into(),
            })
            .collect(),
    }
}

fn input(id: u8, text: &str, groups: Vec<LabelGroup>) -> Input {
    Input {
        memory_id: [id; 16],
        text: text.into(),
        groups,
    }
}

/// The character span of the first occurrence of `surface` in `window`, as
/// GLiNER reports it.
fn char_span(window: &str, surface: &str) -> (usize, usize) {
    let byte = window.find(surface).expect("surface in window");
    let start = window[..byte].chars().count();
    (start, start + surface.chars().count())
}

fn entity(text: &str, (start, end): (usize, usize), confidence: f64) -> Value {
    json!({"text": text, "start": start, "end": end, "confidence": confidence})
}

fn prediction(label: &str, entities: Vec<Value>) -> Value {
    json!({"entities": {label: entities}})
}

fn labels<'a>(entries: &[(&'a str, Vec<u16>)]) -> BTreeMap<&'a str, Vec<u16>> {
    entries.iter().cloned().collect()
}

/// One decoded window as the batch loop handles it: a window of a refused
/// group is skipped, and a decode error fails the window's group.
fn decode_into(
    output: &mut Predictions,
    window: &Window<'_>,
    prediction: Value,
    labels: &BTreeMap<&str, Vec<u16>>,
) {
    if output.is_refused(window.row()) {
        return;
    }
    if let Err(error) = window.decode(prediction, labels, output) {
        output.fail(window.row(), error);
    }
}

fn finish(output: Predictions) -> Value {
    serde_json::to_value(output.finish()).expect("serialize outputs")
}

/// `(start, end, label_id, score)` of every span in one group's result.
fn spans_of(result: &Value, memory: usize, group: usize) -> Vec<(u64, u64, u64, f64)> {
    let group = &result[memory]["groups"][group];
    group["spans"]
        .as_array()
        .unwrap_or_else(|| panic!("group holds spans: {group}"))
        .iter()
        .map(|span| {
            (
                span["start"].as_u64().unwrap(),
                span["end"].as_u64().unwrap(),
                span["label_id"].as_u64().unwrap(),
                span["score"].as_f64().unwrap(),
            )
        })
        .collect()
}

fn group_error(result: &Value, memory: usize, group: usize) -> &Value {
    let group = &result[memory]["groups"][group];
    assert!(
        group.get("spans").is_none(),
        "group must have failed: {group}"
    );
    &group["err"]
}

fn failure_json(failure: &Failure) -> Value {
    serde_json::to_value(failure).expect("serialize failure")
}

mod span_decode {
    use super::*;

    /// Decodes `entities` for `label` over one whole-memory window of `text`.
    fn decode_one(text: &str, label: &str, entities: Vec<Value>) -> Value {
        let items = [input(1, text, vec![group(0, &[(7, label)])])];
        let mut output = Predictions::new(&items).unwrap();
        let window = Window::new(0, 0, 0, 8, text);
        decode_into(
            &mut output,
            &window,
            prediction(label, entities),
            &labels(&[(label, vec![7])]),
        );
        finish(output)
    }

    #[test]
    fn a_span_through_the_period_appended_after_a_cjk_full_stop_cites_the_full_stop() {
        let text = "张伟毕业于清华大学。";
        let chars = text.chars().count();
        // GLiNER saw "张伟毕业于清华大学。." and reports the span through its own period.
        let result = decode_one(
            text,
            "organization",
            vec![entity("张伟毕业于清华大学。.", (0, chars + 1), 0.9)],
        );
        let spans = spans_of(&result, 0, 0);
        assert_eq!(spans.len(), 1);
        let (start, end, label, _) = spans[0];
        assert_eq!((start, end, label), (0, text.len() as u64, 7));
        assert_eq!(&text[start as usize..end as usize], text);
    }

    #[test]
    fn the_appended_period_alone_never_becomes_a_span_after_non_ascii_terminal_punctuation() {
        for terminal in ["。", "؟", "…", "！", "\u{0964}"] {
            let text = format!("Ana met Lee{terminal}");
            let chars = text.chars().count();
            let result = decode_one(&text, "person", vec![entity(".", (chars, chars + 1), 0.95)]);
            assert!(
                spans_of(&result, 0, 0).is_empty(),
                "{terminal}: the appended period is dropped: {result}"
            );
        }
    }

    #[test]
    fn a_span_ending_at_the_window_end_is_not_mistaken_for_the_appended_period() {
        let text = "Ana met Lee。";
        let (start, end) = char_span(text, "Lee。");
        let result = decode_one(text, "person", vec![entity("Lee。", (start, end), 0.9)]);
        let lee = text.find("Lee").unwrap() as u64;
        assert_eq!(
            spans_of(&result, 0, 0),
            [(lee, text.len() as u64, 7, 0.9f32 as f64)]
        );
    }

    #[test]
    fn a_window_ending_in_ascii_terminal_punctuation_has_no_appended_period_to_strip() {
        for terminal in [".", "!", "?"] {
            let text = format!("Ana met Lee{terminal}");
            let chars = text.chars().count();
            // GLiNER appends nothing here, so a span past the last character is a fault.
            let result = decode_one(
                &text,
                "person",
                vec![entity(
                    &format!("Lee{terminal}."),
                    (chars - 4, chars + 1),
                    0.9,
                )],
            );
            let err = group_error(&result, 0, 0);
            assert_eq!(err["code"], "internal", "{terminal}: {result}");
            assert_eq!(err["retryable"], true);
        }
    }

    #[test]
    fn char_spans_of_a_window_at_a_byte_offset_slice_the_memory_at_the_reported_surface() {
        let text = "Intro 東京 مرحبا\u{200F} 👨\u{200D}👩\u{200D}👧 Cafe\u{301} end";
        let offset = text.find("東京").unwrap();
        let window_end = text.find(" end").unwrap();
        let window_text = &text[offset..window_end];
        assert!(window_text.ends_with('\u{301}'));
        let surfaces = [
            "東京",
            "مرحبا",
            "مرحبا\u{200F}",
            "👨\u{200D}👩\u{200D}👧",
            "Cafe\u{301}",
        ];
        let mut entities: Vec<Value> = surfaces
            .iter()
            .map(|surface| entity(surface, char_span(window_text, surface), 0.8))
            .collect();
        // The window ends in a combining mark, so GLiNER appended a period after it.
        let chars = window_text.chars().count();
        let (cafe_start, _) = char_span(window_text, "Cafe\u{301}");
        entities.push(entity("Cafe\u{301}.", (cafe_start, chars + 1), 0.85));

        let items = [input(1, text, vec![group(0, &[(3, "thing")])])];
        let mut output = Predictions::new(&items).unwrap();
        let window = Window::new(0, 0, offset, 32, window_text);
        decode_into(
            &mut output,
            &window,
            prediction("thing", entities),
            &labels(&[("thing", vec![3])]),
        );
        let result = finish(output);
        let spans = spans_of(&result, 0, 0);
        assert_eq!(spans.len(), surfaces.len(), "{result}");
        for surface in surfaces {
            let start = text.find(surface).unwrap() as u64;
            let end = start + surface.len() as u64;
            let span = spans
                .iter()
                .find(|span| (span.0, span.1) == (start, end))
                .unwrap_or_else(|| panic!("{surface:?} at {start}..{end}: {spans:?}"));
            assert_eq!(&text[span.0 as usize..span.1 as usize], surface);
        }
        // The appended-period span and the exact span name one span, at the higher score.
        let cafe = text.find("Cafe").unwrap() as u64;
        let cafe = spans.iter().find(|span| span.0 == cafe).unwrap();
        assert_eq!(cafe.3, 0.85f32 as f64);
    }

    /// One memory with two label groups and a sibling memory; the first group's
    /// window carries one valid span plus `bad`.
    fn decode_with_bad_span(bad: Value, bad_label: &str) -> Value {
        let text = "Ana met Lee in Oslo";
        let items = [
            input(
                1,
                text,
                vec![group(0, &[(1, "person")]), group(1, &[(2, "place")])],
            ),
            input(2, "Bob", vec![group(0, &[(1, "person")])]),
        ];
        let mut output = Predictions::new(&items).unwrap();
        let person = labels(&[("person", vec![1])]);
        let place = labels(&[("place", vec![2])]);
        let mut entities = serde_json::Map::new();
        entities.insert("person".into(), json!([entity("Ana", (0, 3), 0.9)]));
        entities
            .entry(bad_label)
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .unwrap()
            .push(bad);
        let first = json!({ "entities": entities });
        decode_into(&mut output, &Window::new(0, 0, 0, 8, text), first, &person);
        decode_into(
            &mut output,
            &Window::new(1, 1, 0, 8, text),
            prediction("place", vec![entity("Oslo", char_span(text, "Oslo"), 0.9)]),
            &place,
        );
        decode_into(
            &mut output,
            &Window::new(2, 0, 0, 2, "Bob"),
            prediction("person", vec![entity("Bob", (0, 3), 0.9)]),
            &person,
        );
        finish(output)
    }

    #[test]
    fn one_invalid_span_fails_only_its_own_group_as_retryable_internal() {
        let cases = [
            (
                "end past the text",
                entity("Oslo!!", (15, 25), 0.9),
                "person",
            ),
            ("empty span", entity("", (4, 4), 0.9), "person"),
            ("start after end", entity("met", (7, 4), 0.9), "person"),
            ("surface mismatch", entity("Bob", (0, 3), 0.9), "person"),
            ("score above one", entity("Lee", (8, 11), 1.01), "person"),
            ("negative score", entity("Lee", (8, 11), -0.01), "person"),
            (
                "score absent on the wire (a NaN serialises as null)",
                json!({"text": "Lee", "start": 8, "end": 11, "confidence": null}),
                "person",
            ),
            (
                "label outside the prompt",
                entity("Lee", (8, 11), 0.9),
                "organization",
            ),
        ];
        for (case, bad, label) in cases {
            let result = decode_with_bad_span(bad, label);
            let err = group_error(&result, 0, 0);
            assert_eq!(err["code"], "internal", "{case}: {result}");
            assert_eq!(err["retryable"], true, "{case}");
            assert_eq!(
                spans_of(&result, 0, 1),
                [(15, 19, 2, 0.9f32 as f64)],
                "{case}: the sibling group keeps its span"
            );
            assert_eq!(
                spans_of(&result, 1, 0),
                [(0, 3, 1, 0.9f32 as f64)],
                "{case}: the sibling memory keeps its span"
            );
        }
    }

    #[test]
    fn a_valid_group_decodes_its_spans_unchanged() {
        let result = decode_with_bad_span(entity("Lee", (8, 11), 0.7), "person");
        assert_eq!(
            spans_of(&result, 0, 0),
            [(0, 3, 1, 0.9f32 as f64), (8, 11, 1, 0.7f32 as f64)]
        );
    }

    #[test]
    fn overlapping_windows_keep_one_span_at_its_highest_score_in_either_order() {
        let text = "Ana met Lee at noon";
        let overlap = text.find("met").unwrap();
        for (first, second) in [(0.8, 0.9), (0.9, 0.8)] {
            let items = [input(1, text, vec![group(0, &[(4, "person")])])];
            let mut output = Predictions::new(&items).unwrap();
            let person = labels(&[("person", vec![4])]);
            decode_into(
                &mut output,
                &Window::new(0, 0, 0, 8, text),
                prediction("person", vec![entity("Lee", char_span(text, "Lee"), first)]),
                &person,
            );
            let tail = &text[overlap..];
            decode_into(
                &mut output,
                &Window::new(0, 0, overlap, 6, tail),
                prediction(
                    "person",
                    vec![entity("Lee", char_span(tail, "Lee"), second)],
                ),
                &person,
            );
            assert_eq!(
                spans_of(&finish(output), 0, 0),
                [(8, 11, 4, 0.9f32 as f64)],
                "{first} then {second}"
            );
        }
    }

    #[test]
    fn labels_sharing_one_prompt_each_receive_the_span() {
        let items = [input(
            1,
            "Ana",
            vec![group(0, &[(3, "person"), (5, "person")])],
        )];
        let mut output = Predictions::new(&items).unwrap();
        decode_into(
            &mut output,
            &Window::new(0, 0, 0, 2, "Ana"),
            prediction("person", vec![entity("Ana", (0, 3), 0.9)]),
            &labels(&[("person", vec![3, 5])]),
        );
        let spans = spans_of(&finish(output), 0, 0);
        assert_eq!(spans.iter().map(|span| span.2).collect::<Vec<_>>(), [3, 5]);
    }

    /// Decodes one "Ana" span for `ids` label ids sharing one prompt, which
    /// yields one distinct span per id.
    fn fill(output: &mut Predictions, row: usize, ids: std::ops::Range<u16>) {
        decode_into(
            output,
            &Window::new(row, 0, 0, 2, "Ana"),
            prediction("x", vec![entity("Ana", (0, 3), 0.9)]),
            &labels(&[("x", ids.collect())]),
        );
    }

    #[test]
    fn a_memory_holds_exactly_the_span_budget_and_one_more_fails_its_group() {
        let at_limit = MAX_MEMORY_SPANS as u16;
        let items = [input(1, "Ana", vec![group(0, &[]), group(1, &[])])];
        let mut output = Predictions::new(&items).unwrap();
        fill(&mut output, 0, 0..at_limit);
        fill(&mut output, 1, at_limit..at_limit + 1);
        let result = finish(output);
        assert_eq!(spans_of(&result, 0, 0).len(), MAX_MEMORY_SPANS);
        let err = group_error(&result, 0, 1);
        assert_eq!(err["code"], "bad_request");
        assert_eq!(err["retryable"], false);
        assert_eq!(err["message"], "predictions exceed the result limit");
    }

    #[test]
    fn a_failed_group_returns_its_spans_to_the_memory_budget() {
        let items = [input(1, "Ana", vec![group(0, &[]), group(1, &[])])];
        let mut output = Predictions::new(&items).unwrap();
        fill(&mut output, 0, 0..4000);
        output.fail(0, Failure::internal());
        fill(&mut output, 1, 0..MAX_MEMORY_SPANS as u16);
        let result = finish(output);
        assert_eq!(group_error(&result, 0, 0)["code"], "internal");
        assert_eq!(spans_of(&result, 0, 1).len(), MAX_MEMORY_SPANS);
    }

    #[test]
    fn a_refused_group_skips_its_later_windows_and_returns_its_budget() {
        let items = [input(1, "Ana", vec![group(0, &[]), group(1, &[])])];
        let mut output = Predictions::new(&items).unwrap();
        fill(&mut output, 0, 0..4000);
        output.refuse(0);
        fill(&mut output, 0, 4000..4010);
        fill(&mut output, 1, 0..MAX_MEMORY_SPANS as u16);
        let result = finish(output);
        let err = group_error(&result, 0, 0);
        assert_eq!(err["code"], "memory_limit");
        assert_eq!(err["retryable"], true);
        assert_eq!(spans_of(&result, 0, 1).len(), MAX_MEMORY_SPANS);
    }

    #[test]
    fn the_span_budget_belongs_to_each_memory_not_the_batch() {
        let items = [
            input(1, "Ana", vec![group(0, &[])]),
            input(2, "Ana", vec![group(0, &[])]),
        ];
        let mut output = Predictions::new(&items).unwrap();
        fill(&mut output, 0, 0..MAX_MEMORY_SPANS as u16);
        fill(&mut output, 1, 0..MAX_MEMORY_SPANS as u16);
        let result = finish(output);
        assert_eq!(spans_of(&result, 0, 0).len(), MAX_MEMORY_SPANS);
        assert_eq!(spans_of(&result, 1, 0).len(), MAX_MEMORY_SPANS);
    }
}

mod admission {
    use super::*;

    fn shape() -> EncoderShape {
        serde_json::from_value(json!({
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
        }))
        .unwrap()
    }

    #[test]
    fn a_zero_activation_budget_refuses_every_window_and_the_admission_loop_drains() {
        let items = [
            input(
                1,
                "Ana met Lee",
                vec![group(0, &[(1, "person")]), group(1, &[(2, "place")])],
            ),
            input(2, "Bob", vec![group(0, &[(1, "person")])]),
        ];
        let mut output = Predictions::new(&items).unwrap();
        let windows = [
            Window::new(0, 0, 0, 1, "Ana met Lee"),
            Window::new(0, 0, 4, 1, "met Lee"),
            Window::new(1, 1, 0, 1, "Ana met Lee"),
            Window::new(2, 0, 0, 1, "Bob"),
        ];
        let mut pending = windows.as_slice();
        let mut waves = 0;
        // The batch loop: one admission per wave until nothing is pending.
        while !pending.is_empty() {
            waves += 1;
            assert!(waves <= windows.len(), "the admission loop must drain");
            let wave = Admission::new(0, 4).fill(&mut pending, &shape(), &mut output, None);
            assert!(wave.is_empty(), "no window fits a zero budget");
        }
        let result = finish(output);
        for (memory, group) in [(0, 0), (0, 1), (1, 0)] {
            let err = group_error(&result, memory, group);
            assert_eq!(err["code"], "memory_limit");
            assert_eq!(err["retryable"], true);
        }
    }

    #[test]
    fn an_activation_budget_sampled_at_zero_stays_zero_for_the_budget_lifetime() {
        // A 1 MiB limit is below any test process's resident set, so the first
        // sample leaves no activation room; the budget never samples again.
        let budget = crate::runtime::MemoryBudget::new(1).unwrap();
        assert_eq!(budget.activation_bytes().ok(), Some(0));
        assert_eq!(budget.activation_bytes().ok(), Some(0));
        let err = failure_json(&budget.check().expect_err("RSS above 1 MiB"));
        assert_eq!(err["code"], "memory_limit");
        assert_eq!(err["retryable"], true);
    }
}

mod request_limits {
    use super::*;
    use crate::model::ModelSelection;
    use crate::protocol::Request;

    const BATCH_MAX: usize = 32;

    fn model() -> String {
        ModelSelection::default().name().into()
    }

    fn request(items: Vec<Input>) -> Request {
        Request::fixture(1, model(), items)
    }

    fn one_label(id: u8) -> Input {
        input(id, "Ana", vec![group(0, &[(0, "person")])])
    }

    /// The refusal message, or `None` when the request is valid.
    fn refusal(request: &Request) -> Option<String> {
        request
            .validate_for(&model(), BATCH_MAX)
            .err()
            .map(|error| {
                let error = failure_json(&error);
                assert_eq!(error["code"], "bad_request");
                assert_eq!(error["retryable"], false);
                error["message"].as_str().unwrap().to_owned()
            })
    }

    fn labels_per_group(count: usize, base: u16) -> Vec<(u16, &'static str)> {
        (0..count).map(|i| (base + i as u16, "person")).collect()
    }

    #[test]
    fn the_threshold_must_be_a_number_in_the_closed_unit_interval() {
        let above_one = f32::from_bits(1.0f32.to_bits() + 1);
        for (threshold, valid) in [
            (0.0, true),
            (-0.0, true),
            (1.0, true),
            (0.5, true),
            (above_one, false),
            (-f32::MIN_POSITIVE, false),
            (f32::NAN, false),
            (f32::INFINITY, false),
        ] {
            let mut request = request(vec![one_label(1)]);
            request.threshold = threshold;
            let refused = refusal(&request);
            assert_eq!(refused.is_none(), valid, "{threshold}: {refused:?}");
            if !valid {
                assert_eq!(refused.as_deref(), Some("invalid threshold"));
            }
        }
    }

    #[test]
    fn a_batch_holds_one_to_batch_max_memories() {
        assert_eq!(
            refusal(&request(Vec::new())).as_deref(),
            Some("invalid batch size")
        );
        let full: Vec<_> = (0..BATCH_MAX as u8).map(one_label).collect();
        assert_eq!(refusal(&request(full)), None);
        let over: Vec<_> = (0..=BATCH_MAX as u8).map(one_label).collect();
        assert_eq!(
            refusal(&request(over)).as_deref(),
            Some("invalid batch size")
        );
    }

    #[test]
    fn a_request_for_another_model_is_refused() {
        let mut request = request(vec![one_label(1)]);
        request.model = "another-model".into();
        assert_eq!(
            refusal(&request).as_deref(),
            Some("model does not match the configured extraction model")
        );
    }

    #[test]
    fn memory_ids_are_unique_within_a_batch() {
        assert_eq!(
            refusal(&request(vec![one_label(1), one_label(1)])).as_deref(),
            Some("duplicate memory ID")
        );
    }

    #[test]
    fn label_ids_are_unique_within_a_memory_but_may_repeat_across_memories() {
        let shared = input(
            1,
            "Ana",
            vec![group(0, &[(9, "person")]), group(1, &[(9, "place")])],
        );
        assert_eq!(
            refusal(&request(vec![shared])).as_deref(),
            Some("duplicate detection label ID")
        );
        let repeated_group = input(
            1,
            "Ana",
            vec![group(4, &[(1, "person")]), group(4, &[(2, "place")])],
        );
        assert_eq!(
            refusal(&request(vec![repeated_group])).as_deref(),
            Some("duplicate label group ID")
        );
        assert_eq!(refusal(&request(vec![one_label(1), one_label(2)])), None);
    }

    #[test]
    fn a_memory_carries_at_most_256_labels_and_an_empty_group_costs_one() {
        let at_limit = input(1, "Ana", vec![group(0, &labels_per_group(256, 0))]);
        assert_eq!(refusal(&request(vec![at_limit])), None);
        let over = input(1, "Ana", vec![group(0, &labels_per_group(257, 0))]);
        assert_eq!(
            refusal(&request(vec![over])).as_deref(),
            Some("memory labels exceed limit")
        );
        let with_empty = input(
            1,
            "Ana",
            vec![group(0, &labels_per_group(255, 0)), group(1, &[])],
        );
        assert_eq!(refusal(&request(vec![with_empty])), None);
        let over_with_empty = input(
            1,
            "Ana",
            vec![group(0, &labels_per_group(256, 0)), group(1, &[])],
        );
        assert_eq!(
            refusal(&request(vec![over_with_empty])).as_deref(),
            Some("memory labels exceed limit")
        );
    }

    #[test]
    fn a_memory_carries_at_most_256_label_groups() {
        let groups = |count: u16| (0..count).map(|id| group(id, &[])).collect::<Vec<_>>();
        assert_eq!(refusal(&request(vec![input(1, "Ana", groups(256))])), None);
        assert_eq!(
            refusal(&request(vec![input(1, "Ana", groups(257))])).as_deref(),
            Some("memory label groups exceed limit")
        );
    }

    #[test]
    fn a_batch_carries_at_most_4096_labels_across_its_memories() {
        let full = |id: u8| input(id, "Ana", vec![group(0, &labels_per_group(256, 0))]);
        let at_limit: Vec<_> = (0..16).map(full).collect();
        assert_eq!(refusal(&request(at_limit)), None);
        let mut over: Vec<_> = (0..16).map(full).collect();
        over.push(one_label(16));
        assert_eq!(
            refusal(&request(over)).as_deref(),
            Some("batch label groups exceed limit")
        );
    }

    #[test]
    fn a_group_prompt_is_non_blank_and_at_most_1024_bytes() {
        let prompt_of = |prompt: String| LabelGroup {
            group_id: 0,
            labels: vec![Label {
                label_id: 0,
                prompt,
            }],
        };
        assert!(prompt_of("p".repeat(1024)).validate_prompts().is_ok());
        // A multibyte prompt is measured in bytes, not characters.
        assert!(prompt_of("é".repeat(512)).validate_prompts().is_ok());
        for refused in [
            "p".repeat(1025),
            "é".repeat(513),
            String::new(),
            " \t\n".into(),
        ] {
            let err = prompt_of(refused.clone())
                .validate_prompts()
                .expect_err("refused prompt");
            assert_eq!(
                failure_json(&err)["message"],
                "invalid label group prompts",
                "{refused:?}"
            );
        }
        assert!(group(0, &[]).validate_prompts().is_err());
    }
}

mod framing {
    use std::io::ErrorKind;

    use super::*;
    use crate::model::ModelSelection;
    use crate::protocol::{
        read_frame, write_frame, Frame, GroupOutput, Output, Request, Response, Span, MAX_FRAME,
    };

    fn framed(body: &[u8]) -> Vec<u8> {
        let mut bytes = (body.len() as u32).to_be_bytes().to_vec();
        bytes.extend_from_slice(body);
        bytes
    }

    fn request_body(batch_id: u64) -> Vec<u8> {
        let request = Request::fixture(
            batch_id,
            ModelSelection::default().name().into(),
            vec![input(1, "Ana", vec![group(0, &[(0, "person")])])],
        );
        let mut body = Vec::new();
        ciborium::into_writer(&request, &mut body).unwrap();
        body
    }

    async fn read(bytes: &[u8]) -> std::io::Result<Option<Frame>> {
        let mut reader = bytes;
        read_frame(&mut reader).await
    }

    #[tokio::test]
    async fn an_empty_stream_is_a_clean_end_of_stream() {
        assert!(matches!(read(&[]).await, Ok(None)));
    }

    #[tokio::test]
    async fn a_stream_ending_inside_the_length_header_is_an_error_not_a_clean_end() {
        for len in 1..4 {
            let error = read(&[0; 4][..len]).await.err().expect("truncated header");
            assert_eq!(error.kind(), ErrorKind::UnexpectedEof, "{len} header bytes");
        }
    }

    #[tokio::test]
    async fn a_zero_length_frame_is_a_ping() {
        assert!(matches!(read(&[0; 4]).await, Ok(Some(Frame::Ping))));
    }

    #[tokio::test]
    async fn a_frame_of_exactly_max_frame_bytes_is_read_and_one_byte_more_is_refused() {
        let at_limit = framed(&vec![0xff; MAX_FRAME]);
        assert!(matches!(
            read(&at_limit).await,
            Ok(Some(Frame::Invalid { batch_id: 0 }))
        ));
        let header = ((MAX_FRAME + 1) as u32).to_be_bytes();
        let error = read(&header).await.err().expect("oversize frame");
        assert_eq!(error.kind(), ErrorKind::InvalidData);
    }

    #[tokio::test]
    async fn a_body_shorter_than_its_length_is_an_error() {
        let mut bytes = framed(&request_body(5));
        bytes.truncate(bytes.len() - 1);
        let error = read(&bytes).await.err().expect("short body");
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    }

    #[tokio::test]
    async fn trailing_bytes_after_a_request_make_the_frame_invalid_and_keep_its_batch_id() {
        let mut body = request_body(77);
        body.push(0x00);
        assert!(matches!(
            read(&framed(&body)).await,
            Ok(Some(Frame::Invalid { batch_id: 77 }))
        ));
    }

    #[tokio::test]
    async fn an_unparseable_body_is_invalid_with_batch_id_zero() {
        assert!(matches!(
            read(&framed(b"not cbor at all")).await,
            Ok(Some(Frame::Invalid { batch_id: 0 }))
        ));
    }

    #[tokio::test]
    async fn a_well_formed_request_reads_as_a_request() {
        let frame = read(&framed(&request_body(9))).await.unwrap();
        assert!(matches!(frame, Some(Frame::Request(request)) if request.batch_id == 9));
    }

    #[tokio::test]
    async fn a_response_over_the_frame_limit_is_written_as_a_bad_request_refusal() {
        let spans = (0..60_000u32)
            .map(|i| Span {
                start: i,
                end: i + 1,
                label_id: 1,
                score: 0.5,
            })
            .collect();
        let response = Response::new(
            7,
            Ok(vec![Output::new(
                [1; 16],
                vec![GroupOutput::new(0, Ok(spans))],
            )]),
        );
        let mut oversized = Vec::new();
        ciborium::into_writer(&response, &mut oversized).unwrap();
        assert!(
            oversized.len() > MAX_FRAME,
            "fixture exceeds the frame limit"
        );

        let mut wire = Vec::new();
        write_frame(&mut wire, &response).await.unwrap();
        let len = u32::from_be_bytes(wire[..4].try_into().unwrap()) as usize;
        assert_eq!(len, wire.len() - 4);
        assert!(len <= MAX_FRAME);
        let written: Value = ciborium::from_reader(&wire[4..]).unwrap();
        assert_eq!(written["batch_id"], 7);
        assert_eq!(written["err"]["code"], "bad_request");
        assert_eq!(
            written["err"]["message"],
            "predictions exceed the frame limit"
        );
        assert!(written.get("ok").is_none());
    }
}

mod scheduler {
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::sync::{oneshot, watch};

    use super::*;
    use crate::batching::Scheduler;
    use crate::config::Config;
    use crate::model::ModelSelection;
    use crate::protocol::{Request, Response};
    use crate::runtime::MemoryBudget;

    pub fn config(max_inflight: usize) -> Config {
        let max_inflight = max_inflight.to_string();
        Config::parse(
            [
                "--data-dir",
                "/unused",
                "--model-dir",
                "/dev/null",
                "--threads",
                "1",
                "--memory-limit-mb",
                "4096",
                "--max-inflight-batches",
                max_inflight.as_str(),
            ]
            .map(Into::into),
        )
        .unwrap()
    }

    fn scheduler(max_inflight: usize) -> Arc<Scheduler> {
        Arc::new(Scheduler::new(
            config(max_inflight),
            MemoryBudget::new(4096).unwrap(),
        ))
    }

    pub fn request(batch_id: u64) -> Request {
        Request::fixture(
            batch_id,
            ModelSelection::default().name().into(),
            vec![input(1, "Ada", vec![group(0, &[(0, "person")])])],
        )
    }

    fn json(response: Response) -> Value {
        serde_json::to_value(response).unwrap()
    }

    pub async fn answer(receive: oneshot::Receiver<Response>) -> Value {
        json(
            tokio::time::timeout(Duration::from_secs(5), receive)
                .await
                .expect("answered in time")
                .expect("a reply"),
        )
    }

    #[tokio::test]
    async fn a_batch_whose_deadline_has_passed_is_answered_deadline_at_submit() {
        let scheduler = scheduler(1);
        let mut expired = request(3);
        expired.timeout_ms = 0;
        let (send, mut receive) = oneshot::channel();
        let (progress, _changes) = watch::channel(());
        scheduler.submit(expired, send, progress);
        // Answered synchronously, before any task could run.
        let response = json(receive.try_recv().expect("answered at submit"));
        assert_eq!(response["batch_id"], 3);
        assert_eq!(response["err"]["code"], "deadline");
        assert_eq!(response["err"]["retryable"], true);
        // The refused batch took no slot.
        let (send, receive) = oneshot::channel();
        let (progress, _changes) = watch::channel(());
        scheduler.submit(request(4), send, progress);
        assert_eq!(answer(receive).await["err"]["code"], "model_unavailable");
    }

    #[tokio::test]
    async fn a_batch_past_the_inflight_limit_waits_and_both_batches_answer() {
        let scheduler = scheduler(1);
        let (send_first, first) = oneshot::channel();
        let (progress_first, _first_changes) = watch::channel(());
        scheduler.submit(request(1), send_first, progress_first);
        let (send_second, mut second) = oneshot::channel();
        let (progress_second, _second_changes) = watch::channel(());
        scheduler.submit(request(2), send_second, progress_second);
        assert!(matches!(
            second.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        let first = answer(first).await;
        assert_eq!(first["batch_id"], 1);
        assert_eq!(first["err"]["code"], "model_unavailable");
        let second = answer(second).await;
        assert_eq!(second["batch_id"], 2);
        assert_eq!(second["err"]["code"], "model_unavailable");
    }

    #[tokio::test]
    async fn a_client_gone_before_its_batch_starts_gets_no_reply_and_frees_its_slot() {
        let scheduler = scheduler(1);
        let (send, receive) = oneshot::channel();
        let (progress, changes) = watch::channel(());
        drop(changes);
        scheduler.submit(request(1), send, progress);
        let outcome = tokio::time::timeout(Duration::from_secs(5), receive)
            .await
            .expect("the batch task ends");
        assert!(outcome.is_err(), "no reply is sent to a gone client");
        // The activity guard was released, so the worker can go idle.
        tokio::time::timeout(
            Duration::from_secs(5),
            scheduler.wait_until_idle(Duration::from_millis(1)),
        )
        .await
        .expect("idle once the abandoned batch ends");
        // The slot was released, so a new batch is admitted, not overloaded.
        let (send, receive) = oneshot::channel();
        let (progress, _changes) = watch::channel(());
        scheduler.submit(request(2), send, progress);
        assert_eq!(answer(receive).await["err"]["code"], "model_unavailable");
    }
}

mod windows {
    use super::*;

    const MAX_INPUT_BYTES: usize = 64 * 1024;

    #[test]
    fn text_of_exactly_the_input_cap_is_classified_whole() {
        let text = "a ".repeat(MAX_INPUT_BYTES / 2);
        assert_eq!(text.len(), MAX_INPUT_BYTES);
        assert_eq!(classifier_prefix(&text).len(), text.len());
    }

    #[test]
    fn a_four_byte_character_straddling_the_cap_never_splits() {
        let text = format!("{}😀b", "a".repeat(MAX_INPUT_BYTES - 2));
        let prefix = classifier_prefix(&text);
        assert!(text.is_char_boundary(prefix.len()));
        assert_eq!(prefix.len(), MAX_INPUT_BYTES - 2);
        assert!(prefix.len() < text.len(), "the batch refuses the memory");
    }

    #[test]
    fn text_past_the_cap_is_cut_at_the_last_whitespace_before_it() {
        let text = format!(
            "{} tail{}",
            "a".repeat(MAX_INPUT_BYTES - 10),
            "b".repeat(20)
        );
        let prefix = classifier_prefix(&text);
        assert_eq!(prefix, "a".repeat(MAX_INPUT_BYTES - 10));
        let at_space = format!("{} {}", "a".repeat(MAX_INPUT_BYTES), "b");
        assert_eq!(classifier_prefix(&at_space).len(), MAX_INPUT_BYTES);
    }

    fn model_dir() -> std::path::PathBuf {
        std::env::var_os("BRAIN_TEST_EXTRACTION_MODEL")
            .expect("BRAIN_TEST_EXTRACTION_MODEL names a packed model directory")
            .into()
    }

    fn visited(text: &str) -> Vec<std::ops::Range<usize>> {
        let model = super::super::Model::load(&model_dir()).unwrap();
        let planner = super::super::windows::Planner::new(&model.encoder);
        let schema = gliner_rs::Schema::new().entities(["person"]);
        let mut ranges = Vec::new();
        planner
            .visit_windows(text, &schema, |range, _| {
                ranges.push(range);
                Ok(())
            })
            .unwrap();
        ranges
    }

    #[test]
    #[ignore = "needs model bundle"]
    fn whitespace_only_text_has_no_windows_and_is_not_a_failure() {
        assert!(visited(" \n\t  ").is_empty());
    }

    #[test]
    #[ignore = "needs model bundle"]
    fn one_long_word_is_split_into_contiguous_pieces_on_char_boundaries() {
        let word = "é".repeat(2560);
        let text = format!("Ana {word} Lee");
        let start = text.find('é').unwrap();
        let end = start + word.len();
        let pieces: Vec<_> = visited(&text)
            .into_iter()
            .filter(|range| range.start >= start && range.end <= end)
            .collect();
        assert!(pieces.len() > 1);
        assert_eq!(pieces.first().unwrap().start, start);
        assert_eq!(pieces.last().unwrap().end, end);
        for pair in pieces.windows(2) {
            assert_eq!(pair[0].end, pair[1].start, "pieces are contiguous");
        }
        for piece in &pieces {
            assert!(text.is_char_boundary(piece.start) && text.is_char_boundary(piece.end));
            assert!(piece.len() <= 4096);
        }
    }
}

mod crash {
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    use tokio::sync::{oneshot, watch};

    use super::scheduler::{answer, config, request};
    use crate::batching::Scheduler;
    use crate::model::{BatchProgress, ExtractionModel};
    use crate::protocol::{Failure, Output, Request};
    use crate::runtime::{rayon_pool_builder, MemoryBudget};

    #[test]
    fn a_job_panic_outside_batch_containment_is_handled_and_the_pool_keeps_running() {
        let pool = rayon_pool_builder(1).build().expect("local Rayon pool");
        let (send, received) = mpsc::channel();
        let span = tracing::Span::current();
        pool.spawn_fifo(move || span.in_scope(|| panic!("job panicked outside batch containment")));
        let span = tracing::Span::current();
        pool.spawn_fifo(move || span.in_scope(|| send.send(()).expect("test receiver is alive")));
        received
            .recv_timeout(Duration::from_secs(5))
            .expect("the pool ran the job queued after the panic");
    }

    struct PanickingModel {
        release: mpsc::Receiver<()>,
    }

    impl ExtractionModel for PanickingModel {
        fn extract(
            &self,
            request: Request,
            _budget: &MemoryBudget,
            progress: &BatchProgress,
        ) -> Result<Vec<Output>, Failure> {
            if request.batch_id == 1 {
                progress.window_completed();
                self.release
                    .recv_timeout(Duration::from_secs(5))
                    .expect("second batch submitted");
                panic!("model forward pass panicked");
            }
            Ok(Vec::new())
        }
    }

    #[tokio::test]
    async fn a_panicking_batch_answers_internal_and_another_inflight_batch_completes() {
        let (release, held) = mpsc::channel();
        let worker = Arc::new(
            Scheduler::new(config(2), MemoryBudget::new(4096).unwrap())
                .with_test_model(PanickingModel { release: held }),
        );
        let (send, panicking) = oneshot::channel();
        let (progress, mut entered) = watch::channel(());
        worker.submit(request(1), send, progress);
        tokio::time::timeout(Duration::from_secs(5), entered.changed())
            .await
            .expect("first batch reached the model in time")
            .expect("first batch entered the model");

        let (send, healthy) = oneshot::channel();
        let (progress, _changes) = watch::channel(());
        worker.submit(request(2), send, progress);
        release.send(()).unwrap();

        let failed = answer(panicking).await;
        assert_eq!(failed["batch_id"], 1);
        assert_eq!(failed["err"]["code"], "internal");
        assert_eq!(failed["err"]["retryable"], true);
        let completed = answer(healthy).await;
        assert_eq!(completed["batch_id"], 2);
        assert_eq!(completed["ok"]["items"], serde_json::json!([]));
    }
}
