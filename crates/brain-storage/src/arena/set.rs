//! The per-space arenas of one shard (§2: `vectors.arena` is space-local; §3:
//! a memory id's `slot` is the offset into its space's own arena).
//!
//! An [`ArenaSet`] opens a space's arena on first touch and keeps it open for
//! the life of the set, which is one operation: a boot's replay, one space's
//! deferred replay, one hard forget. Nothing holds an arena open between
//! operations, so an evicted, offloaded or deleted space has no mapping left
//! to close, and a space nobody touches is never opened. Dropping the set
//! syncs every arena it opened, so what it wrote is durable when it is gone.

use std::collections::BTreeMap;
use std::path::PathBuf;

use brain_core::{MemoryId, NamespaceId};

use super::file::{ArenaBindError, ArenaFile, ArenaOpenError, NO_MODEL_BOUND};
use crate::layout::{SpaceOrd, SpacePaths};

/// Why a space's arena could not be reached.
#[derive(Debug, thiserror::Error)]
pub enum ArenaSetError {
    #[error("space directory: {0}")]
    Dir(#[from] std::io::Error),
    #[error("open: {0}")]
    Open(#[from] ArenaOpenError),
    #[error("bind model: {0}")]
    Bind(#[from] ArenaBindError),
}

/// The arenas one operation touches, opened lazily by space.
pub struct ArenaSet {
    shard_root: PathBuf,
    shard_uuid: [u8; 16],
    initial_slots: u64,
    /// The shard's embedding model, stamped into each arena's header as
    /// provenance when the arena is first opened. [`NO_MODEL_BOUND`] stamps
    /// nothing.
    model_fp: [u8; 16],
    open: BTreeMap<(u32, SpaceOrd), ArenaFile>,
}

impl ArenaSet {
    #[must_use]
    pub fn new(
        shard_root: impl Into<PathBuf>,
        shard_uuid: [u8; 16],
        initial_slots: u64,
        model_fp: Option<[u8; 16]>,
    ) -> Self {
        Self {
            shard_root: shard_root.into(),
            shard_uuid,
            initial_slots,
            model_fp: model_fp.unwrap_or(NO_MODEL_BOUND),
            open: BTreeMap::new(),
        }
    }

    /// The arena of the space `memory` lives in, named by its id.
    ///
    /// # Errors
    /// As [`Self::space`].
    pub fn for_memory(&mut self, memory: MemoryId) -> Result<&mut ArenaFile, ArenaSetError> {
        self.space(memory.namespace(), memory.space_ord())
    }

    /// Space `ord` of `namespace`'s arena, created if absent.
    ///
    /// # Errors
    /// The space directory or the arena file could not be created or opened.
    pub fn space(
        &mut self,
        namespace: NamespaceId,
        ord: SpaceOrd,
    ) -> Result<&mut ArenaFile, ArenaSetError> {
        use std::collections::btree_map::Entry;
        match self.open.entry((namespace.raw(), ord)) {
            Entry::Occupied(found) => Ok(found.into_mut()),
            Entry::Vacant(slot) => {
                let paths = SpacePaths::at(&self.shard_root, namespace, ord);
                std::fs::create_dir_all(paths.root())?;
                let mut arena =
                    ArenaFile::open(paths.vectors_arena(), self.shard_uuid, self.initial_slots)?;
                arena.bind_embedding_model(self.model_fp)?;
                Ok(slot.insert(arena))
            }
        }
    }

    /// Spaces whose arena this set holds open.
    #[must_use]
    pub fn len(&self) -> usize {
        self.open.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.open.is_empty()
    }

    /// `msync` every arena this set holds open.
    ///
    /// # Errors
    /// The first sync that failed.
    pub fn msync_all(&self) -> std::io::Result<()> {
        self.open.values().try_for_each(ArenaFile::msync_all)
    }
}

impl Drop for ArenaSet {
    fn drop(&mut self) {
        if let Err(error) = self.msync_all() {
            tracing::error!(%error, "arena sync on close failed; the next replay rewrites it");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two spaces get two files, the same slot index in each is independent,
    /// and what one set wrote is what the next set reads.
    #[test]
    fn each_space_has_its_own_arena_and_slots_do_not_collide() {
        let dir = tempfile::tempdir().unwrap();
        let ns = NamespaceId::from(7u32);
        {
            let mut set = ArenaSet::new(dir.path(), [1; 16], 4, Some([9; 16]));
            set.space(ns, 1).unwrap().slot_mut(2).metadata.slot_version = 11;
            set.space(ns, 2).unwrap().slot_mut(2).metadata.slot_version = 22;
            assert_eq!(set.len(), 2);
        }
        for ord in [1u16, 2] {
            let path = SpacePaths::at(dir.path(), ns, ord).vectors_arena();
            assert!(path.exists(), "space {ord} has its own vectors.arena");
        }
        let mut set = ArenaSet::new(dir.path(), [1; 16], 4, None);
        assert_eq!(set.space(ns, 1).unwrap().slot(2).metadata.slot_version, 11);
        assert_eq!(set.space(ns, 2).unwrap().slot(2).metadata.slot_version, 22);
        assert_eq!(
            set.space(ns, 1).unwrap().embedding_model_fp_active(),
            Some([9; 16]),
            "the model is stamped at first open and kept"
        );
        let id = MemoryId::pack_in(7, 2, 2, 0);
        assert_eq!(
            set.for_memory(id).unwrap().slot(2).metadata.slot_version,
            22
        );
    }
}
