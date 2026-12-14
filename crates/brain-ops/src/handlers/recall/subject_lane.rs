use brain_planner::plan::recall::{RecallSlotInput, RecallTimeConstraint, ScopedRecallInventory};
use brain_planner::query::QueryScope;

use super::ResidentRecall;

impl ResidentRecall {
    pub fn subject_slot_input<'a>(
        &'a self,
        scope: QueryScope,
        inventory: &'a ScopedRecallInventory<'a>,
    ) -> RecallSlotInput<'a> {
        RecallSlotInput::new(scope, inventory, &self.request.cue_text)
            .with_subject_hint(&self.request.subject_name)
            .with_time(RecallTimeConstraint {
                event_from_unix_nanos: self.request.age_bound_unix_nanos,
                record_as_of_unix_nanos: self.request.as_of_record_time_unix_nanos,
            })
    }
}
