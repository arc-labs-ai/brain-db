use std::sync::Arc;

use brain_planner::executor::statement_lanes::StatementLane;
use brain_planner::executor::{QuestionSubjectScorer, QUESTION_SUBJECT_LANE};
use brain_planner::plan::recall::{
    ReadInstant, RecallSlotInput, RecallTimeConstraint, ScopedRecallInventory,
};
use brain_planner::query::QueryScope;

use crate::error::OpError;

use super::ResidentRecall;

impl ResidentRecall {
    /// The cue's slot input, read at the current instant: a relation binds
    /// only through claims live now.
    pub fn subject_slot_input<'a>(
        &'a self,
        scope: QueryScope,
        inventory: &'a ScopedRecallInventory<'a>,
    ) -> RecallSlotInput<'a> {
        RecallSlotInput::new(
            scope,
            inventory,
            &self.request.cue_text,
            ReadInstant::at_unix_nanos(crate::clock::now_unix_nanos()),
        )
        .with_subject_hint(&self.request.subject_name)
        .with_time(RecallTimeConstraint {
            event_from_unix_nanos: self.request.age_bound_unix_nanos,
            record_as_of_unix_nanos: self.request.as_of_record_time_unix_nanos,
        })
    }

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
