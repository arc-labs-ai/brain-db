//! Runtime errors raised by the executor. Distinct from `PlanError`,
//! which is the plan-time failure mode.
//!
//! Each variant maps to a wire-protocol error code at the server
//! boundary. The executor surfaces these through `execute_reason`
//! / `execute_path`; the unified write path
//! (brain-ops `submit(Write)`) raises its own `WriterError` and the
//! handlers wrap it here.

use brain_embed::EmbedError;
use brain_metadata::{db::StoreAdmission, MetadataDbError};
use thiserror::Error;

use super::writer::WriterError;

#[derive(Debug, Error)]
pub enum ExecError {
    #[error("reasoning work budget exhausted")]
    ReasoningBudget,

    #[error(transparent)]
    ReasoningInterrupted(super::QueryInterrupted),

    /// The embedder failed (model load, forward pass, tokenisation,
    /// numeric failure). Wraps `brain-embed`'s typed error.
    #[error("embedding failed: {0}")]
    EmbedFailed(#[from] EmbedError),

    /// ANN search returned an error (or panicked behind a result;
    /// `SharedHnsw::search_active` itself is infallible, so this is
    /// mostly future-proofing).
    #[error("ANN search failed: {0}")]
    IndexSearchFailed(String),

    /// Reading from the metadata DB failed (txn open, table open, key
    /// lookup). Keep the message as a string — `redb`'s error tree is
    /// large and we don't yet need to discriminate at the executor.
    #[error("metadata read failed: {0}")]
    MetadataReadFailed(String),

    #[error(transparent)]
    StoreAdmission(StoreAdmission),

    /// HNSW returned a `MemoryId` not present in the metadata store —
    /// indicates a desync between the two. Surfaced loudly so it
    /// shows up in tests instead of silently swallowing the candidate.
    #[error("metadata missing for HNSW hit: {memory_id:?}")]
    MemoryNotFound { memory_id: brain_core::MemoryId },

    /// Request shape we accepted at plan-time but can't actually
    /// execute yet. Different from `PlanError::Unsupported`, which
    /// fires before the executor is reached.
    #[error("unsupported at execute-time: {0}")]
    Unsupported(&'static str),

    /// The handler did not prepare a query cue for the request text. The
    /// executor never embeds, so every text a request searches by must
    /// arrive with its cue. The error carries the request text length in bytes.
    #[error("no query cue prepared for the {text_bytes} byte request text")]
    QueryCueMissing { text_bytes: usize },

    /// The prepared cue was produced by a different embedding model than
    /// the one the space's semantic index is bound to, so its similarity
    /// to the indexed vectors is meaningless. Fingerprints are 16 bytes, rendered as lowercase
    /// hex. The error carries the request text length in bytes.
    #[error(
        "query cue for the {text_bytes} byte request text was embedded by model {} but the space holds model {}",
        hex16(cue),
        hex16(space)
    )]
    QueryCueModelMismatch {
        text_bytes: usize,
        cue: [u8; 16],
        space: [u8; 16],
    },

    /// A query cue failed construction: empty text, or a vector whose
    /// length is not `VECTOR_DIM`.
    #[error("invalid query cue: {reason}")]
    QueryCueInvalid { reason: String },

    /// Catch-all for internal bookkeeping errors that don't have a
    /// dedicated variant yet.
    #[error("internal executor error: {0}")]
    Internal(String),

    /// Writer rejected or failed (overloaded queue, internal error).
    /// The writer's backpressure surfaces here.
    #[error("writer rejected: {0}")]
    WriterFailed(#[from] WriterError),
}

impl From<MetadataDbError> for ExecError {
    fn from(error: MetadataDbError) -> Self {
        match error {
            MetadataDbError::Admission(cause) => Self::StoreAdmission(cause),
            other => Self::MetadataReadFailed(other.to_string()),
        }
    }
}

fn hex16(bytes: &[u8; 16]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(32), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

#[cfg(test)]
mod tests {
    use super::ExecError;

    #[test]
    fn query_cue_redaction() {
        let sentinel = "sensitive café";
        let text_bytes = sentinel.len();
        let missing = ExecError::QueryCueMissing { text_bytes };
        let mismatch = ExecError::QueryCueModelMismatch {
            text_bytes,
            cue: [0xab; 16],
            space: [0x01; 16],
        };

        assert_eq!(
            missing.to_string(),
            "no query cue prepared for the 15 byte request text"
        );
        assert!(mismatch.to_string().contains(&"ab".repeat(16)));
        assert!(mismatch.to_string().contains(&"01".repeat(16)));

        for error in [missing, mismatch] {
            let display = error.to_string();
            let debug = format!("{error:?}");
            assert!(!display.contains(sentinel));
            assert!(!debug.contains(sentinel));
            assert!(display.contains("15 byte request text"));
            assert!(debug.contains("text_bytes: 15"));
        }
    }

    #[test]
    fn invalid_query_cue_names_the_reason() {
        let invalid = ExecError::QueryCueInvalid {
            reason: "empty text".into(),
        }
        .to_string();
        assert_eq!(invalid, "invalid query cue: empty text");
    }
}
