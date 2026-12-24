use super::*;

#[test]
fn sentence_offsets_cover_multiple_scripts_in_code_points() {
    let text = "Sen paid 3.5. उसने कहा।你好！أين؟ “Done.”";
    let points = CodePoints::new(text);
    let spans = sentence_spans(text).collect::<Vec<_>>();
    let sentences = spans
        .iter()
        .map(|span| span.slice(text).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        sentences,
        ["Sen paid 3.5.", "उसने कहा।", "你好！", "أين؟", "“Done.”"]
    );
    for span in spans {
        let [start, end] = points.span(span).unwrap();
        let snippet: String = text.chars().skip(start).take(end - start).collect();
        assert_eq!(snippet, span.slice(text).unwrap());
    }
}

/// ASCII text costs one token per declared bytes-per-token unit, rounded up,
/// and every non-ASCII code point one token whatever its script.
#[test]
fn ascii_bytes_share_a_token_and_each_non_ascii_code_point_costs_one() {
    for len in [0, 1, ASCII_BYTES_PER_TOKEN, ASCII_BYTES_PER_TOKEN + 1, 1000] {
        assert_eq!(
            estimate_tokens(&"a".repeat(len)),
            len.div_ceil(ASCII_BYTES_PER_TOKEN)
        );
    }
    let ascii = "a".repeat(ASCII_BYTES_PER_TOKEN * 3);
    for non_ascii in ["你好", "é", "дом", "\u{301}"] {
        let text = format!("{ascii}{non_ascii}");
        assert_eq!(estimate_tokens(&text), 3 + non_ascii.chars().count());
    }
}

#[test]
fn whole_memory_stays_one_unit_until_token_budget_is_exceeded() {
    let text = "One. Two.";
    assert!(plan(
        text,
        ComposeWindowLimits::for_prompt(text.len().div_ceil(ASCII_BYTES_PER_TOKEN), 1)
    )
    .unwrap()
    .is_empty());
    let windows = plan(text, ComposeWindowLimits::for_prompt(1, 1)).unwrap();
    assert_eq!(
        windows
            .iter()
            .map(|span| span.slice(text).unwrap())
            .collect::<Vec<_>>(),
        ["One.", "Two."]
    );
}

#[test]
fn an_oversize_sentence_stays_intact() {
    let text = "Unbreakable sentence. Small.";
    let windows = plan(text, ComposeWindowLimits::for_prompt(1, 1)).unwrap();
    assert_eq!(windows[0].slice(text).unwrap(), "Unbreakable sentence.");
    assert_eq!(windows[1].slice(text).unwrap(), "Small.");
}
