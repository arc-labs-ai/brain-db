//! Error type for `brain-embed`.
//!
//! Covers what an embed can fail on: the endpoint's answer, the numbers it
//! carried, and the shared fate of a text that rode a failed batch.

use std::sync::Arc;

use brain_core::provider_status::ProviderRefusal;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum EmbedError {
    /// The embed produced a pathological vector: NaN, Inf, or a norm too
    /// near zero to normalise. The vector is refused rather than stored.
    #[error("numeric failure in embedding output: {0}")]
    NumericFailure(String),

    /// A row's width is not `VECTOR_DIM`. The endpoint answered in a width
    /// other than the one it was asked for, and the engine stores exactly
    /// one width.
    #[error("model output dim mismatch: expected {expected}, got {got}")]
    OutputDimMismatch { expected: usize, got: usize },

    /// The provider rejected the deployment's credential, or none was
    /// presented. Terminal: the same credential is presented on every later
    /// call, so no retry reaches a vector.
    ///
    /// Carries no credential material, here or in any variant below. A
    /// provider key reaches a log only if something puts it there, and
    /// embedding errors travel to the client.
    #[error("embedding provider {provider} rejected the credential")]
    ProviderAuth { provider: &'static str },

    /// The provider throttled the call. `retry_after_ms` is what it asked
    /// for, or zero when it asked for nothing.
    #[error("embedding provider {provider} rate limited; retry after {retry_after_ms} ms")]
    ProviderRateLimit {
        provider: &'static str,
        retry_after_ms: u64,
    },

    /// The provider answered with a status that is neither success nor one of
    /// the statuses above. `message` is a bounded, redacted provider message
    /// or synthetic spend-cap text.
    #[error("embedding provider {provider} failed (status {status}): {message}")]
    ProviderError {
        provider: &'static str,
        status: u16,
        message: String,
    },

    /// The round trip did not complete within the call's timeout.
    #[error("embedding provider {provider} request timed out")]
    ProviderTimeout { provider: &'static str },

    /// The request never reached the provider: DNS, TLS, connect or a
    /// mid-body transport failure.
    #[error("embedding provider {provider} transport failure: {detail}")]
    ProviderTransport {
        provider: &'static str,
        detail: String,
    },

    /// A 2xx body did not parse as the provider's documented response shape.
    #[error("embedding provider {provider} response decode failed: {detail}")]
    ProviderDecode {
        provider: &'static str,
        detail: String,
    },

    /// The provider answered a different number of vectors than the batch had
    /// texts. No row can be matched to its text with any confidence, so the
    /// whole batch fails rather than storing a plausible vector against the
    /// wrong memory.
    #[error("embedding provider {provider} returned {got} vectors for {expected} inputs")]
    ProviderRowCountMismatch {
        provider: &'static str,
        expected: usize,
        got: usize,
    },

    /// The HTTP runtime a hosted embedder's requests run on could not be
    /// built. Terminal for the process: the outcome is settled once, so no
    /// later call reaches a provider.
    #[error("embedding provider {provider} runtime unavailable: hosted embedding is disabled for this process")]
    ProviderRuntimeUnavailable { provider: &'static str },

    /// Every text in a shared embedding pass shares its outcome.
    #[error("shared embedding batch failed: {0}")]
    BatchFailed(BatchFailure),

    /// The operator's embedding endpoint answers in another vector space than
    /// the one this deployment's vectors live in. No vector from it is
    /// stored or compared until an operator points the deployment back at an
    /// endpoint serving `bound`; the work it was asked for stays queued.
    #[error(
        "the embedding endpoint answers in vector space `{measured}`, and this deployment's \
         vectors live in `{bound}`: vectors from two spaces are not comparable, so embedding \
         is refused until the endpoint serves `{bound}` again"
    )]
    VectorSpaceMismatch { bound: String, measured: String },

    /// The operator's embedding endpoint has not confirmed the deployment's
    /// vector space and is being probed again. The work it was asked for
    /// stays queued and is retried.
    #[error("embedding is unavailable: {cause}")]
    EmbedderUnavailable { cause: String },
}

/// The failure of a shared embedding pass or its coordinator.
#[derive(Debug, Error)]
pub enum BatchFailure {
    /// The typed cause of a failed pass, shared by every requester in it.
    #[error(transparent)]
    Pass(Arc<EmbedError>),

    /// Batching could not deliver a pass result. A requester stopped waiting,
    /// the collector went away, the dispatcher permits zero passes, or the
    /// returned row count cannot be matched to the texts.
    #[error("{0}")]
    Coordinator(String),
}

impl From<&str> for BatchFailure {
    fn from(detail: &str) -> Self {
        Self::Coordinator(detail.to_owned())
    }
}

impl EmbedError {
    /// Whether the operator endpoint's gate refused the embed before any
    /// request was sent: the vector space is unverified or another one. The
    /// work stays queued, and the probe that settles the gate logs the state
    /// once, so a caller retrying the work logs it at DEBUG.
    #[must_use]
    pub fn is_gate_refusal(&self) -> bool {
        matches!(
            self,
            Self::VectorSpaceMismatch { .. } | Self::EmbedderUnavailable { .. }
        )
    }

    /// Whether the refusal holds for the life of the process: the endpoint
    /// serves another vector space until an operator restarts against one
    /// serving the deployment's own.
    #[must_use]
    pub fn is_final_gate_refusal(&self) -> bool {
        matches!(self, Self::VectorSpaceMismatch { .. })
    }

    /// Whether this failure warrants isolating inputs and retiring an input
    /// that fails on its own.
    #[must_use]
    pub fn is_permanent(&self) -> bool {
        match self {
            Self::ProviderError { status, .. } => {
                ProviderRefusal::of(*status) == Some(ProviderRefusal::Permanent)
            }
            Self::NumericFailure(_)
            | Self::OutputDimMismatch { .. }
            | Self::ProviderDecode { .. } => true,
            Self::ProviderTimeout { .. }
            | Self::ProviderTransport { .. }
            | Self::ProviderRateLimit { .. }
            | Self::ProviderAuth { .. }
            | Self::ProviderRowCountMismatch { .. }
            | Self::ProviderRuntimeUnavailable { .. }
            | Self::BatchFailed(_)
            | Self::VectorSpaceMismatch { .. }
            | Self::EmbedderUnavailable { .. } => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_pass_failure_displays_the_provider_message_once() {
        let cause = Arc::new(EmbedError::ProviderError {
            provider: "test",
            status: 503,
            message: "service unavailable".into(),
        });
        let failure = BatchFailure::Pass(cause);
        assert!(std::error::Error::source(&failure).is_none());

        let error = EmbedError::BatchFailed(failure);
        assert_eq!(
            error.to_string(),
            "shared embedding batch failed: embedding provider test failed (status 503): service unavailable"
        );
        assert!(std::error::Error::source(&error).is_none());
    }

    #[test]
    fn classifies_permanent_embedding_failures() {
        let provider = "test";
        for (status, permanent) in [
            (400, true),
            (413, true),
            (408, false),
            (501, true),
            (505, true),
            (429, false),
            (500, false),
            (502, false),
            (503, false),
            (504, false),
            (425, false),
        ] {
            let error = EmbedError::ProviderError {
                provider,
                status,
                message: String::new(),
            };
            assert_eq!(error.is_permanent(), permanent, "{error}");
        }
        for (error, permanent) in [
            (EmbedError::NumericFailure(String::new()), true),
            (
                EmbedError::OutputDimMismatch {
                    expected: 2,
                    got: 3,
                },
                true,
            ),
            (
                EmbedError::ProviderDecode {
                    provider,
                    detail: String::new(),
                },
                true,
            ),
            (EmbedError::ProviderTimeout { provider }, false),
            (
                EmbedError::ProviderTransport {
                    provider,
                    detail: String::new(),
                },
                false,
            ),
            (
                EmbedError::ProviderRateLimit {
                    provider,
                    retry_after_ms: 0,
                },
                false,
            ),
            (EmbedError::ProviderAuth { provider }, false),
            (
                EmbedError::ProviderRowCountMismatch {
                    provider,
                    expected: 2,
                    got: 3,
                },
                false,
            ),
            (EmbedError::ProviderRuntimeUnavailable { provider }, false),
            (EmbedError::BatchFailed("".into()), false),
            (
                EmbedError::VectorSpaceMismatch {
                    bound: String::new(),
                    measured: String::new(),
                },
                false,
            ),
            (
                EmbedError::EmbedderUnavailable {
                    cause: String::new(),
                },
                false,
            ),
        ] {
            assert_eq!(error.is_permanent(), permanent, "{error}");
        }
    }
}
