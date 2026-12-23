//! Caller-facing dispatcher surface.
//!
//! - [`surface`] — the `Dispatcher` trait every embedder implements, and the
//!   retrieval prefix the `bge` model family asks for on the query side.
//! - [`cache`] — the process's `CueCache`: one byte-bounded, striped store
//!   whose rows are keyed per namespace, credential, model, role and text.

pub mod cache;
pub mod surface;

pub use cache::{
    entries_for_bytes, stripes_for_shards, CueBilling, CueCache, CueCacheError, CueCounts,
    CueStats, ENTRY_BYTES,
};
pub use surface::{BatchLimits, Dispatcher, EmbedBatchFuture, EmbedFuture, BGE_QUERY_PREFIX};
