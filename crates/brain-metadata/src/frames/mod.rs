//! Reclaim pointer-unreferenced memory embeddings in one space.

pub mod reclaim;

pub use reclaim::{
    reclaim_memory_frames, referenced_segments, FrameRefusal, ReclaimError, ReclaimReport,
};
