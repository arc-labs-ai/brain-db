//! The writer's question-bridge upkeep that a handler drives.

use brain_core::StatementId;

/// Retire every question-bridge point owned by a statement. A statement
/// that stops being current stops being a probe target. A statement that
/// owns no question points, and a writer with no question-bridge pool
/// behind it, are both no-ops.
pub trait RetireQuestionPoints {
    fn retire_statement_question_points(&self, statement_id: StatementId);
}
