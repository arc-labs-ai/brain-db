//! Shared ground for every handler that writes through `submit(Write)`.
//!
//! `OpsContext` hands out the writer as a trait object, but the unified write
//! path is not part of that trait: `submit(Write)`, the idempotency cache and
//! the phase acks all live on the concrete [`RealWriterHandle`]. Every handler
//! that writes therefore has to recover the concrete type first, and does it
//! through `real_writer_handle`.
//!
//! A context whose writer is some other `WriterHandle` impl (a test
//! double) cannot serve the unified path at all, so the recovery fails
//! loudly rather than silently degrading the write.

use crate::context::OpsContext;
use crate::error::OpError;
use crate::writer::RealWriterHandle;

/// Recover the concrete [`RealWriterHandle`] behind `ctx.executor.writer`.
///
/// The failure is an internal invariant break, not a client error: a request
/// only reaches a unified-path handler when the executor was built with the
/// real writer, so a stand-in writer here means the process was wired wrong.
pub(super) fn real_writer_handle(ctx: &OpsContext) -> Result<&RealWriterHandle, OpError> {
    ctx.executor
        .writer
        .as_any()
        .downcast_ref::<RealWriterHandle>()
        .ok_or_else(|| OpError::Internal("unified path requires RealWriterHandle".into()))
}
