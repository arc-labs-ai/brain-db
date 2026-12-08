//! Caller-facing dispatcher surface.
//!
//! - [`surface`] — the `Dispatcher` trait every embedder implements, and the
//!   retrieval prefix the `bge` model family asks for on the query side.
//! - [`cache`] — the shared, striped, byte-bounded `CueCache` and the
//!   `CachingDispatcher` view one `DispatcherScope` reads and fills.

pub mod cache;
pub mod surface;

pub use cache::{
    entries_for_bytes, stripes_for_shards, CacheStats, CachingDispatcher, CueCache,
    DispatcherScope, ENTRY_BYTES,
};
pub use surface::{Dispatcher, EmbedBatchFuture, EmbedFuture, BGE_QUERY_PREFIX};
