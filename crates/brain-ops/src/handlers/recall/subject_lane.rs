use std::sync::Arc;

use brain_planner::executor::statement_lanes::StatementLane;
use brain_planner::executor::{QuestionSubjectScorer, QUESTION_SUBJECT_LANE};

use crate::error::OpError;

use super::ResidentRecall;

impl ResidentRecall {
    /// Adds the lane that reaches answered questions (HyPE) from the entities
    /// the cue's subjects resolve to, through the question-entity index.
    pub fn with_question_subjects(self) -> Result<Self, OpError> {
        let record_time = self.request.as_of_record_time_unix_nanos;
        self.with_statement_lane(StatementLane::owned(
            Arc::new(QuestionSubjectScorer),
            QUESTION_SUBJECT_LANE,
            record_time,
        ))
    }
}
