//! Runtime errors raised by the executor. Distinct from `PlanError`,
//! which is the plan-time failure mode.
//!
//! Each variant maps to a wire-protocol error code at the server
//! boundary. The executor surfaces these through `execute_reason`
//! / `execute_path`; the unified write path
//! (brain-ops `submit(Write)`) raises its own `WriterError` and the
//! handlers wrap it here.

use brain_embed::EmbedError;
use thiserror::Error;

use super::writer::WriterError;

#[derive(Debug, Error)]
pub enum ExecError {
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
    /// arrive with its cue. The text is carried for the server log; the
    /// message names only its length.
    #[error("no query cue prepared for the {} byte request text", text.len())]
    QueryCueMissing { text: String },

    /// The prepared cue was produced by a different embedding model than
    /// the one the space's semantic index is bound to, so its similarity
    /// to the indexed vectors is meaningless. Fingerprints are 16 bytes, rendered as lowercase
    /// hex; the message names only the text length.
    #[error(
        "query cue for the {} byte request text was embedded by model {} but the space holds model {}",
        text.len(),
        hex16(cue),
        hex16(space)
    )]
    QueryCueModelMismatch {
        text: String,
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

/// A namespace's store failing to open is a metadata access failure. It is
/// never answered with another namespace's store, so this is the only way the
/// condition can reach a caller.
impl From<brain_metadata::MetadataDbError> for ExecError {
    fn from(error: brain_metadata::MetadataDbError) -> Self {
        Self::MetadataReadFailed(error.to_string())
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
    fn query_cue_errors_name_models_and_lengths_but_not_the_text() {
        let missing = ExecError::QueryCueMissing {
            text: "secret words".into(),
        }
        .to_string();
        assert_eq!(
            missing,
            "no query cue prepared for the 12 byte request text"
        );

        let mismatch = ExecError::QueryCueModelMismatch {
            text: "secret words".into(),
            cue: [0xab; 16],
            space: [0x01; 16],
        }
        .to_string();
        assert!(mismatch.contains(&"ab".repeat(16)));
        assert!(mismatch.contains(&"01".repeat(16)));
        assert!(!mismatch.contains("secret"));

        let invalid = ExecError::QueryCueInvalid {
            reason: "empty text".into(),
        }
        .to_string();
        assert_eq!(invalid, "invalid query cue: empty text");
    }
}
