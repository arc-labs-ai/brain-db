//! Error type for `brain-embed`.
//!
//! Covers what an embed can fail on: the endpoint's answer, the numbers it
//! carried, and the shared fate of a text that rode a failed batch.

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
    /// the statuses above. `message` is the provider's own body.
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

    /// A text shared a pass with others and that pass failed. The failure
    /// belongs to the batch rather than to this text: one batch is one fate,
    /// and this variant carries that fate to every requester in it because
    /// the underlying error cannot be handed to more than one.
    #[error("shared embedding batch failed: {0}")]
    BatchFailed(String),
}

impl EmbedError {
    /// Whether this failure warrants isolating inputs and retiring an input
    /// that fails on its own.
    #[must_use]
    pub fn is_permanent(&self) -> bool {
        match self {
            Self::ProviderError { status, .. } => {
                (400..500).contains(status) && !matches!(status, 408 | 429)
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
            | Self::BatchFailed(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_permanent_embedding_failures() {
        let provider = "test";
        for (status, permanent) in [
            (400, true),
            (413, true),
            (408, false),
            (429, false),
            (500, false),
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
            (EmbedError::BatchFailed(String::new()), false),
        ] {
            assert_eq!(error.is_permanent(), permanent, "{error}");
        }
    }
}
