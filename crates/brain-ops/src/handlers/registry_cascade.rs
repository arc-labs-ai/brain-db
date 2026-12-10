use crate::error::OpError;

/// Map a writer error to an `OpError`.
pub fn writer_err(e: brain_planner::WriterError) -> OpError {
    OpError::ExecError(brain_planner::ExecError::WriterFailed(e))
}
