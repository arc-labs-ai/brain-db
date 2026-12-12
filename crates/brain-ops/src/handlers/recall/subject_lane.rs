use std::sync::Arc;

use brain_metadata::EntityKeys;
use brain_planner::executor::statement_lanes::StatementLane;
use brain_planner::executor::{QueryDeadline, QueryExecutionError, ResidentSpaceRead};

use super::{resident_recall_execution_error, ResidentRecall};
use crate::error::OpError;
use crate::subject_recall::{
    detect_subjects, SubjectRecall, SubjectRecallLimits, SUBJECT_LANE_TAG,
};

impl ResidentRecall {
    pub fn with_subject_recall(
        self,
        reader: &ResidentSpaceRead,
        keys: Arc<dyn EntityKeys + Send + Sync>,
        limits: SubjectRecallLimits,
        deadline: &QueryDeadline,
    ) -> Result<Self, OpError> {
        if !limits.enabled() || self.request.cue_text.trim().is_empty() {
            return Ok(self);
        }

        let detected = reader.with_scoped_snapshot(
            |error| {
                resident_recall_execution_error(
                    reader.identity(),
                    QueryExecutionError::Records(error),
                )
            },
            |rtxn, scope| {
                detect_subjects(
                    rtxn,
                    scope,
                    keys.as_ref(),
                    &self.request.subject_name,
                    &self.request.cue_text,
                    limits,
                    &|| deadline.check().map_err(QueryExecutionError::Interrupted),
                )
                .map_err(|error| resident_recall_execution_error(reader.identity(), error))
            },
        )?;
        if detected.is_empty() {
            return Ok(self);
        }

        let as_of = self.request.as_of_record_time_unix_nanos;
        self.with_statement_lane(StatementLane::owned(
            Arc::new(SubjectRecall::new(detected, keys, limits)),
            SUBJECT_LANE_TAG,
            as_of,
        ))
    }
}
