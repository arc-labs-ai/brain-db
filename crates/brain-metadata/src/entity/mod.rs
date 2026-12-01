//! Entity metadata: identity rows, per-subject mentions, the lifecycle,
//! merge audit, trigram fuzzy index, type interning.

pub mod erasure;
pub mod keys;
pub mod lifecycle;
pub mod merge;
pub mod ops;
pub mod reindex;
pub mod review;
pub mod trigram;
pub mod types;
pub mod vector_frames;
