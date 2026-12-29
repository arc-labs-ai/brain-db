//! The byte a memory row stores for its [`MemoryKind`].
//!
//! The same mapping as the WAL payload codec's, so a replayed record and a
//! live write store the same byte.

use brain_core::MemoryKind;

use crate::tables::memory::BadMemoryKind;

/// The stored byte for `k`.
pub fn memory_kind_to_u8(k: MemoryKind) -> u8 {
    match k {
        MemoryKind::Episodic => 0,
        MemoryKind::Semantic => 1,
        MemoryKind::Consolidated => 2,
    }
}

/// The kind a stored byte names; any other byte is refused.
pub fn memory_kind_from_u8(b: u8) -> Result<MemoryKind, BadMemoryKind> {
    Ok(match b {
        0 => MemoryKind::Episodic,
        1 => MemoryKind::Semantic,
        2 => MemoryKind::Consolidated,
        other => return Err(BadMemoryKind::Invalid(other)),
    })
}
