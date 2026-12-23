//! # brain-rerank
//!
//! Cross-encoder reranker for Brain's retrieval. Loads
//! `BAAI/bge-reranker-base` — an `XLMRobertaForSequenceClassification`
//! with `num_labels = 1`, not a BERT model — via candle and scores
//! `(query, candidate)` pairs.
//!
//! The substrate calls [`CrossEncoder::score_pairs`] on the top 50
//! candidates RRF fusion produced: each pair's score is the raw logit
//! from the classification head — higher is more relevant. The planner
//! does not sort on that logit alone; it re-sorts on
//! `normalize(fused_score) + 0.5 · normalize(logit)`, so fusion leads
//! and the cross-encoder refines, then trims to the requested `top_k`.
//!
//! **The default build loads no reranker.** This crate compiles only with
//! the opt-in `rerank` cargo feature of `brain-server`, and running it needs
//! `[rerank] enabled = true` plus a model directory named in
//! `BRAIN_RERANK_MODEL_DIR`; no image, script or config ships or downloads
//! the weights. Enabling it
//! without them is not a degradation to RRF-only ranking: the shard
//! fails to spawn with `CrossEncoderInitFailed`. Left disabled — the
//! default — every recall orders by RRF alone and no request is
//! refused, and `GET_CAPABILITIES` reports `rerank: false` so a client
//! knows whether the results it holds were reranked.

#![allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]
#![forbid(unsafe_code)]

mod model;
mod service;

pub use model::{CrossEncoder, RerankError, DEFAULT_MAX_TOKEN_LEN};
pub use service::RerankService;

use std::env;
use std::path::PathBuf;

/// The one place a cross-encoder model directory is named. No default
/// location exists: a process without it set finds no model.
const ENV_VAR: &str = "BRAIN_RERANK_MODEL_DIR";

/// The cross-encoder model directory the operator named in
/// `BRAIN_RERANK_MODEL_DIR`. `None` when it is unset or empty.
#[must_use]
pub fn configured_model_dir() -> Option<PathBuf> {
    env::var_os(ENV_VAR)
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
}

/// Load the configured cross-encoder, returning `Ok(None)` when no
/// directory is configured or the configured path is not a directory.
///
/// `Ok(None)` is not a fallback: the shard spawn path only calls this
/// when the operator set `[rerank] enabled = true`, and turns `None`
/// into `ShardError::CrossEncoderInitFailed` so an enabled-but-missing
/// reranker stops the server instead of quietly changing result order.
///
/// Hard errors (corrupt weights, unsupported device on an existing
/// directory) propagate so operators see the cause.
pub fn try_load() -> Result<Option<CrossEncoder>, RerankError> {
    let Some(dir) = configured_model_dir() else {
        return Ok(None);
    };
    if !dir.is_dir() {
        tracing::info!(
            target: "brain_rerank",
            model_dir = %dir.display(),
            "cross-encoder model directory not present; reranker disabled",
        );
        return Ok(None);
    }
    Ok(Some(CrossEncoder::load(&dir)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    // These tests mutate the process-global `BRAIN_RERANK_MODEL_DIR`,
    // so they run one at a time.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn env_guard() -> std::sync::MutexGuard<'static, ()> {
        ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn no_model_directory_is_found_unless_the_operator_names_one() {
        let _env = env_guard();
        env::remove_var(ENV_VAR);
        assert_eq!(configured_model_dir(), None);
        assert!(matches!(try_load(), Ok(None)));
    }

    #[test]
    fn the_named_model_directory_is_used_verbatim() {
        let _env = env_guard();
        env::set_var(ENV_VAR, "/tmp/brain-rerank-test-override");
        let path = configured_model_dir();
        env::remove_var(ENV_VAR);
        assert_eq!(path, Some(PathBuf::from("/tmp/brain-rerank-test-override")));
    }

    #[test]
    fn try_load_returns_none_when_directory_missing() {
        let _env = env_guard();
        // Point at a path that definitely doesn't exist; expect
        // graceful disable (Ok(None)) not a hard error.
        env::set_var(ENV_VAR, "/tmp/nonexistent-brain-rerank-dir-xyzzy");
        let result = try_load();
        env::remove_var(ENV_VAR);
        assert!(matches!(result, Ok(None)));
    }
}
