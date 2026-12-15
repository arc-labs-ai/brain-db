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

#[test]
fn whole_memory_stays_one_unit_until_token_budget_is_exceeded() {
    let text = "One. Two.";
    assert!(plan(
        text,
        ComposeWindowLimits::for_prompt(text.len().div_ceil(4), 1)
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
