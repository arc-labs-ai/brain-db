//! Whether a recall frame's evidence is complete.
//!
//! A frame's `evidence_complete` is one derived value with three parts: the
//! required read finished, the checked answer was not stopped, and no gap
//! names missing evidence. Every part that fails makes the evidence
//! incomplete; a gap always does.

use brain_protocol::ops::memory::{CheckedAnswerWire, CheckedStopWire, RecallResponseFrame};

/// The parts a recall frame's evidence completeness is derived from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvidenceCompleteness {
    required_read_finished: bool,
    answer_stopped: bool,
    gapped: bool,
}

impl EvidenceCompleteness {
    /// Evidence as resolution left it: `gapped` when resolution recorded a
    /// cited row the caller does not receive.
    #[must_use]
    pub const fn resolved(gapped: bool) -> Self {
        Self {
            required_read_finished: true,
            answer_stopped: false,
            gapped,
        }
    }

    /// With whether the read an answer requirement needs ran to its end.
    #[must_use]
    pub const fn with_required_read(self, finished: bool) -> Self {
        Self {
            required_read_finished: finished,
            ..self
        }
    }

    /// With the frame's checked answer: one the frame could not carry with
    /// its proof sources is stopped, as `SourceUnavailable` or `PageBudget`.
    #[must_use]
    pub fn with_checked_answer(self, frame: &RecallResponseFrame) -> Self {
        let answer_stopped = matches!(
            frame.checked_answer.as_deref(),
            Some(CheckedAnswerWire::Incomplete {
                reason: CheckedStopWire::SourceUnavailable | CheckedStopWire::PageBudget
            })
        );
        Self {
            answer_stopped,
            ..self
        }
    }

    /// With more gaps when `gapped`: a gap is never taken back.
    #[must_use]
    pub const fn with_gaps(self, gapped: bool) -> Self {
        Self {
            gapped: self.gapped || gapped,
            ..self
        }
    }

    /// Complete exactly when the required read finished, the answer was not
    /// stopped and no gap names missing evidence.
    #[must_use]
    pub const fn is_complete(self) -> bool {
        self.required_read_finished && !self.answer_stopped && !self.gapped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_answering(answer: Option<CheckedAnswerWire>) -> RecallResponseFrame {
        let resolved = crate::resolution::resolve_passages(&[], Some(10), 0, &[]).unwrap();
        let mut frame = crate::handlers::recall::recall_frame(Vec::new(), &resolved, None, None);
        frame.checked_answer = answer.map(Box::new);
        frame
    }

    #[test]
    fn evidence_with_every_part_clear_is_complete() {
        let frame = frame_answering(Some(CheckedAnswerWire::Absent));
        assert!(EvidenceCompleteness::resolved(false)
            .with_required_read(true)
            .with_checked_answer(&frame)
            .with_gaps(false)
            .is_complete());
    }

    #[test]
    fn an_unfinished_required_read_leaves_the_evidence_incomplete_without_a_gap() {
        let frame = frame_answering(None);
        assert!(!EvidenceCompleteness::resolved(false)
            .with_required_read(false)
            .with_checked_answer(&frame)
            .with_gaps(false)
            .is_complete());
    }

    #[test]
    fn a_checked_answer_the_frame_could_not_carry_leaves_the_evidence_incomplete() {
        for reason in [
            CheckedStopWire::SourceUnavailable,
            CheckedStopWire::PageBudget,
        ] {
            let frame = frame_answering(Some(CheckedAnswerWire::Incomplete { reason }));
            assert!(!EvidenceCompleteness::resolved(false)
                .with_checked_answer(&frame)
                .is_complete());
        }
        let frame = frame_answering(Some(CheckedAnswerWire::Incomplete {
            reason: CheckedStopWire::Deadline,
        }));
        assert!(
            EvidenceCompleteness::resolved(false)
                .with_checked_answer(&frame)
                .is_complete(),
            "a read stop is the required read's part, not the answer's"
        );
    }

    #[test]
    fn a_gap_always_leaves_the_evidence_incomplete() {
        assert!(!EvidenceCompleteness::resolved(true).is_complete());
        assert!(!EvidenceCompleteness::resolved(false)
            .with_gaps(true)
            .with_gaps(false)
            .is_complete());
    }
}
