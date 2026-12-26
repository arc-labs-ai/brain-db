use super::*;
use crate::recall_limits::LEXICAL_CANDIDATES;

fn counts() -> PlanningCounts {
    let rows = LEXICAL_CANDIDATES + 1;
    PlanningCounts::new(
        rows,
        2,
        3,
        LexicalState::Ready,
        4,
        5,
        PostingsTotals::default(),
    )
}

#[test]
fn a_failed_count_refresh_marks_counts_stale_and_keeps_the_previous_values() {
    let previous = counts();
    let planning = SpacePlanning::new(previous, 0);

    planning.publish(Err("read failed"));
    let stale = planning.counts();
    assert!(stale.is_stale());
    assert_eq!(stale, previous.into_stale());
    let stats = planning.stats("cue", &UnusedAnalyzer).unwrap();
    assert!(!stats.is_known());
    assert_eq!(stats.lexical_estimate().coverage(), "unknown");
    assert_eq!(stats.vector_estimate().coverage(), "unknown");

    planning.publish(Ok::<_, &str>(previous));
    assert!(!planning.counts().is_stale());
    assert_eq!(planning.counts(), previous);
}

struct UnusedAnalyzer;

impl LexicalAnalyzer for UnusedAnalyzer {
    fn fingerprint(&self) -> brain_metadata::AnalyzerFingerprint {
        brain_metadata::AnalyzerFingerprint::new([0x16; 32])
    }

    fn terms(&self, _: &str, _: &mut Vec<String>) {
        panic!("the rows fallback does not analyze the cue");
    }
}

#[test]
fn a_recall_on_an_absent_summary_requests_the_lazy_build() {
    let planning = SpacePlanning::new(counts(), 0);
    assert_eq!(planning.state(), TermSummaryState::Absent);
    assert!(!planning.wants_build());

    let stats = planning.stats("cue", &UnusedAnalyzer).unwrap();

    assert_eq!(stats.lexical_postings(), Some(LEXICAL_CANDIDATES));
    assert_eq!(planning.state(), TermSummaryState::Wanted);
    assert!(planning.wants_build());
    assert!(planning.serving().is_none());
}
