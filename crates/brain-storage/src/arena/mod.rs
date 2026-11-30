//! Memory-mapped vector arena.
//!
//! Exposes the slot-level POD types, the file header, mmap open/grow, and
//! the per-space arena set.

pub mod file;
pub mod set;
pub mod slot;

pub use file::{
    ArenaBindError, ArenaFile, ArenaGrowError, ArenaOpenError, DEFAULT_INITIAL_CAPACITY_SLOTS,
    FORMAT_VERSION_V1, HEADER_CRC_COVERAGE_END, HEADER_LEN, HEADER_MAGIC, NO_MODEL_BOUND,
};
pub use set::{ArenaSet, ArenaSetError};
pub use slot::{
    flags, Slot, SlotMeta, META_BYTES, META_CRC_COVERAGE_END, META_OFFSET_IN_SLOT, SLOT_ALIGN,
    SLOT_SIZE, VECTOR_DIM,
};
