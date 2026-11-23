//! Summarizer seam for the consolidation worker.
//!
//! Brain doesn't bundle an LLM; a deployment injects a `Summarizer`
//! impl that calls its own LLM service. The default
//! [`DisabledSummarizer`] makes the consolidation worker a no-op, so a
//! deployment without an LLM gets no consolidation at all rather than a
//! degraded form of it.

use std::future::Future;
use std::pin::Pin;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SummarizerError {
    /// No LLM configured. The consolidation worker treats this as the
    /// disabled state and produces zero consolidations per cycle.
    #[error("summarizer disabled")]
    Disabled,
    /// LLM service unreachable, timeout, or returned an error.
    #[error("summarizer call failed: {0}")]
    Failed(String),
}

/// Async summarization. Implementations call into an LLM and return
/// the consolidated text.
///
/// We use the `Pin<Box<Future>>` pattern (same as `WriterHandle`) to
/// avoid pulling in `async-trait`.
pub trait Summarizer: Send + Sync + 'static {
    /// Whether this deployment has a summarization backend at all.
    ///
    /// The consolidation worker checks this once per cycle and skips the
    /// whole pass when it is false, so a deployment without a
    /// summarization backend does no clustering work. An implementation
    /// must answer it without calling its backend.
    fn enabled(&self) -> bool;

    /// Summarize `memories`, billing the call to `namespace`.
    ///
    /// The namespace is required rather than inferred: a consolidation run
    /// is paid for by the tenant whose memories it consolidates, so a
    /// backend that needs a credential resolves that tenant's. The
    /// consolidation worker clusters strictly within one
    /// `(namespace, space, session)`, so every call has exactly one owner.
    fn summarize<'a>(
        &'a self,
        namespace: &'a str,
        memories: &'a [&'a str],
    ) -> Pin<Box<dyn Future<Output = Result<String, SummarizerError>> + 'a>>;
}

/// The substrate-default summarizer. Always returns
/// `SummarizerError::Disabled`: consolidation is a no-op
/// until an LLM-backed impl is injected.
pub struct DisabledSummarizer;

impl Summarizer for DisabledSummarizer {
    fn enabled(&self) -> bool {
        false
    }

    fn summarize<'a>(
        &'a self,
        _namespace: &'a str,
        _memories: &'a [&'a str],
    ) -> Pin<Box<dyn Future<Output = Result<String, SummarizerError>> + 'a>> {
        Box::pin(async { Err(SummarizerError::Disabled) })
    }
}
