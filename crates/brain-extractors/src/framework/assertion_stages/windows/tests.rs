use super::*;
use brain_core::nodes::assertion_derivation::DetectionLabelId;

fn finding(id: u32, start: u32, end: u32) -> DetectedSpan {
    DetectedSpan {
        id: SpanId(id),
        label: DetectionLabelId(0),
        span: Span::new(start, end).unwrap(),
        score: 1.0,
    }
}

#[test]
fn compose_window_budgets_preserve_unicode_sentences_and_findings() {
    let text = "Élan waits。 Next moves! Last rests.";
    let next = text.find("Next").unwrap() as u32;
    let last = text.find("Last").unwrap() as u32;

    let plan_by_findings = plan(
        text,
        &[
            finding(0, 0, 5),
            finding(1, next, next + 4),
            finding(2, last, last + 4),
        ],
        ComposeWindowLimits::new(100, 1, 1),
    )
    .unwrap();
    assert_eq!(
        plan_by_findings
            .iter()
            .map(|window| window.span.slice(text).unwrap())
            .collect::<Vec<_>>(),
        ["Élan waits。 ", "Next moves! ", "Last rests."]
    );
    assert!(plan_by_findings.iter().all(|window| window.compose));

    let plan_crossing = plan(
        text,
        &[finding(0, next - 4, next + 4)],
        ComposeWindowLimits::new(12, 1, 1),
    )
    .unwrap();
    let [ref oversized, ref last] = plan_crossing[..] else {
        panic!("expected one refused and one independent window");
    };
    assert!(!oversized.compose);
    assert_eq!(
        oversized.span.slice(text).unwrap(),
        "Élan waits。 Next moves! "
    );
    assert!(last.compose);
    assert_eq!(last.span.slice(text).unwrap(), "Last rests.");
}

#[test]
fn compose_window_reservation_receipts_the_remaining_text() {
    let sentence = "A sentence! ";
    let text = sentence.repeat(MAX_COMPOSE_WINDOWS + 2);
    let windows = plan(&text, &[], ComposeWindowLimits::new(sentence.len(), 1, 2)).unwrap();
    assert_eq!(windows.len(), MAX_COMPOSE_WINDOWS);
    let (last, ready) = windows.split_last().unwrap();
    assert!(ready.iter().all(|window| window.compose));
    assert!(!last.compose);
    assert_eq!(last.span.slice(&text).unwrap(), sentence.repeat(3));
}
