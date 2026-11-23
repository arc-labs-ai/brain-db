//! # brain-embed
//!
//! Substrate-owned embedding layer. Clients send text; the substrate
//! runs the embedding model (BGE-small-en-v1.5 by default) and returns
//! a 384-dim L2-normalised `f32` vector.
//!
//! ## Module map
//!
//! - [`model`] — the inference pipeline (model load, tokenize, forward).
//! - [`dispatcher`] — caller-facing surface (the async `Dispatcher`
//!   trait, `CpuDispatcher`, `CachingDispatcher`).
//! - [`config`] — `EmbedderConfig` (model path, device, dtype, warm-up).
//! - [`fingerprint`] — `compute_fingerprint` over weights + tokenizer +
//!   config bytes, and `compute_api_fingerprint` over the measured vector-space
//!   identity and width of a model served over an API; used by storage to
//!   detect cross-model bytes. Also `cache_key`, which keys the dispatcher cache on
//!   text and retrieval role.
//! - [`passes`] — how many batches one shard may have inside its model at
//!   once, configured from outside by the process that builds the shards.
//! - [`error`] — `EmbedError` taxonomy.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![forbid(unsafe_code)]

pub mod config;
pub mod dispatcher;
pub mod error;
pub mod fingerprint;
pub mod model;
pub mod passes;

pub use config::EmbedderConfig;
pub use dispatcher::{
    entries_for_bytes, CacheStats, CachingDispatcher, CpuDispatcher, Dispatcher, EmbedBatchFuture,
    EmbedFuture, BGE_QUERY_PREFIX, ENTRY_BYTES,
};
pub use error::EmbedError;
pub use fingerprint::{
    blake3_hash_file, cache_key, compute_api_fingerprint, compute_fingerprint, EmbedRole,
};
pub use model::{
    embed_batch, embed_text, encode_batch, encode_single, forward_pooled, l2_normalize_in_place,
    matmul_split_count, ModelHandle, Tokenized, MAX_TOKEN_LENGTH, VECTOR_DIM,
};
