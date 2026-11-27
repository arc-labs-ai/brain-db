//! Caller-facing dispatcher surface.
//!
//! - [`surface`] — the `Dispatcher` trait every embedder implements, and the
//!   retrieval prefix the `bge` model family asks for on the query side.
//! - [`cache`] — `CachingDispatcher` decorator (byte-bounded LRU over
//!   text hash).

pub mod cache;
pub mod surface;

pub use cache::{entries_for_bytes, CacheStats, CachingDispatcher, ENTRY_BYTES};
pub use surface::{Dispatcher, EmbedBatchFuture, EmbedFuture, BGE_QUERY_PREFIX};
