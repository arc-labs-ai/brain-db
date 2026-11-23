//! Error type for `brain-embed`.
//!
//! Covers the model-load, tokenisation and forward-pass failure modes,
//! plus the shared fate of a text that rode a failed batch.

use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum EmbedError {
    #[error("model path does not exist or is not a directory: {0}")]
    ModelPathInvalid(PathBuf),

    #[error("config.json missing or unreadable in {dir}: {source}")]
    ConfigRead {
        dir: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("config.json failed to parse: {0}")]
    ConfigParse(String),

    #[error("tokenizer.json missing or unreadable in {dir}: {source}")]
    TokenizerRead {
        dir: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("tokenizer.json failed to load: {0}")]
    TokenizerParse(String),

    /// We refuse `pytorch_model.bin` outright. `model.safetensors`
    /// is the only accepted weight format.
    #[error("model.safetensors missing in {0}; pickle (.bin) weights are refused")]
    WeightsMissing(PathBuf),

    #[error("weights load failed: {0}")]
    WeightsLoad(String),

    #[error("weights hash read failed: {0}")]
    WeightsHash(#[source] std::io::Error),

    /// Raised for a non-CPU device and for any dtype other than F32.
    #[error("unsupported device (v1 is CPU-only)")]
    UnsupportedDevice,

    #[error("warm-up inference failed: {0}")]
    WarmupFailed(String),

    /// Tokeniser failed to encode (vocab missing, internal error, etc.).
    #[error("tokenisation failed: {0}")]
    TokenizationFailed(String),

    /// Building one of the BERT input tensors from token ids failed.
    /// Distinct from `WarmupFailed` because the failure is at tensor
    /// construction time, not during the forward pass.
    #[error("tensor build failed: {0}")]
    TensorBuild(String),

    /// The forward pass returned a pathological vector: NaN, Inf, or
    /// a near-zero norm mandate rejection.
    #[error("numeric failure in embedding output: {0}")]
    NumericFailure(String),

    /// Model output dimension did not match `VECTOR_DIM` (384 for v1).
    /// Almost always means the operator pointed `model_path` at a
    /// non-BGE-small model.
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

    /// A text shared a forward pass with others and that pass failed. The
    /// failure belongs to the batch rather than to this text: one batch is one
    /// fate, and this variant carries that fate to every requester in it
    /// because the underlying error cannot be handed to more than one.
    #[error("shared embedding batch failed: {0}")]
    BatchFailed(String),
}
