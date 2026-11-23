//! Caller-facing dispatcher surface.
//!
//! - [`cpu`] — the `Dispatcher` trait + `CpuDispatcher` (runs the
//!   model on whichever thread polls its future).
//! - [`cache`] — `CachingDispatcher` decorator (byte-bounded LRU over
//!   text hash).

pub mod cache;
pub mod cpu;

pub use cache::{entries_for_bytes, CacheStats, CachingDispatcher, ENTRY_BYTES};
pub use cpu::{CpuDispatcher, Dispatcher, EmbedBatchFuture, EmbedFuture, BGE_QUERY_PREFIX};
