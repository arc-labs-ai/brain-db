//! # brain-embed
//!
//! Substrate-owned embedding layer. Clients send text; the substrate embeds
//! it through the one endpoint the deployment configured and returns a
//! 1024-dim L2-normalised `f32` vector for storage and retrieval.
//!
//! This crate owns the surface, not the transport: the `Dispatcher` trait
//! every embedder implements, the normalisation and width every stored
//! vector satisfies, the cue cache, the fingerprint a stored vector is
//! stamped with, and the pass bound a shard admits against. The HTTP client
//! that reaches an endpoint lives in `brain-llm`, which depends on this
//! crate, so `reqwest` and `tokio` stay out of it.
//!
//! ## Module map
//!
//! - [`dispatcher`] — caller-facing surface (the async `Dispatcher` trait,
//!   `CachingDispatcher`).
//! - [`vector`] — `VECTOR_DIM` and the L2 normalisation every stored vector
//!   passes through.
//! - [`fingerprint`] — `compute_api_fingerprint` over the measured
//!   vector-space identity and width of a model served over an API, and
//!   `compute_fingerprint` over the weights, tokenizer and config bytes of a
//!   model read from disk; used by storage to detect cross-model bytes. Also
//!   `cache_key`, which keys the dispatcher cache on text and retrieval role.
//! - [`passes`] — how many batches one shard may have inside its model at
//!   once, configured from outside by the process that builds the shards.
//! - [`error`] — `EmbedError` taxonomy.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![forbid(unsafe_code)]

pub mod dispatcher;
pub mod error;
pub mod fingerprint;
pub mod passes;
pub mod vector;

pub use dispatcher::cache::{cache_meter, CacheMeterSnapshot};
pub use dispatcher::{
    entries_for_bytes, CacheStats, CachingDispatcher, Dispatcher, EmbedBatchFuture, EmbedFuture,
    BGE_QUERY_PREFIX, ENTRY_BYTES,
};
pub use error::EmbedError;
pub use fingerprint::{
    blake3_hash_file, cache_key, compute_api_fingerprint, compute_fingerprint, EmbedRole,
};
pub use vector::{l2_normalize_in_place, VECTOR_DIM};
