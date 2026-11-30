//! Persisted high-water cursors for metadata identifier spaces and arena slots.

use redb::{ReadableTable, TableDefinition, WriteTransaction};

/// The persisted high-water mark for namespace identifiers.
pub const NAMESPACE_ID_CURSOR_TABLE: TableDefinition<'static, (), u32> =
    TableDefinition::new("namespace_id_cursor");

/// The persisted high-water mark for entity-type identifiers. One id space
/// serves every namespace and space in the store, because the entity-type
/// registry is keyed on the bare id.
pub const ENTITY_TYPE_ID_CURSOR_TABLE: TableDefinition<'static, (), u32> =
    TableDefinition::new("entity_type_id_cursor");

/// The persisted high-water mark for custom statement-kind bytes.
pub const KIND_BYTE_CURSOR_TABLE: TableDefinition<'static, (), u8> =
    TableDefinition::new("kind_byte_cursor");

/// The persisted high-water mark for one space's arena slot indices.
///
/// A space store's own table (§3: a memory id's `slot` is the offset into
/// its space's own arena), so two spaces hand out the same slot numbers
/// independently — the id's `space_ord` keeps their memories apart.
pub const ARENA_SLOT_CURSOR_TABLE: TableDefinition<'static, (), u64> =
    TableDefinition::new("arena_slot_cursor");

/// The shard's embedding model: the one fingerprint every space's vectors on
/// this shard come from. Bound once, by the first real model offered, and
/// kept; a shard-store table because no single space's arena header can
/// speak for the shard.
pub const SHARD_EMBEDDING_MODEL_TABLE: TableDefinition<'static, (), [u8; 16]> =
    TableDefinition::new("shard_embedding_model");

/// Bind the shard's embedding model in the caller's write transaction and
/// report the binding: the model already bound, else `fp` when it is a real
/// model, else `None` (the all-zero "no model" sentinel is never recorded).
///
/// # Errors
/// redb failure.
pub fn bind_shard_embedding_model(
    wtxn: &WriteTransaction,
    fp: [u8; 16],
) -> Result<Option<[u8; 16]>, redb::Error> {
    let mut table = wtxn.open_table(SHARD_EMBEDDING_MODEL_TABLE)?;
    if let Some(bound) = table.get(&())? {
        return Ok(Some(bound.value()));
    }
    if fp == [0; 16] {
        return Ok(None);
    }
    table.insert(&(), &fp)?;
    Ok(Some(fp))
}

/// Witness that this space store has handed out at least one run of arena
/// slots.
///
/// One unkeyed row, written in the transaction that writes the store's first
/// cursor mark and never updated again; its value is the last slot of that
/// first run. It distinguishes a store that has never allocated from one
/// whose cursor row is gone, without scanning its memory rows.
pub const ARENA_SLOT_CURSOR_WITNESS_TABLE: TableDefinition<'static, (), u64> =
    TableDefinition::new("arena_slot_cursor_witness");

/// Arena slots a writer reserves in one pass.
pub const ARENA_SLOT_RUN_LEN: u64 = 1024;

/// Why a run of arena slots could not be reserved.
#[derive(thiserror::Error, Debug)]
pub enum ArenaSlotError {
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    /// This store has reserved arena slots before and its cursor row is gone.
    #[error(
        "this store has reserved arena slots before but its slot cursor row is gone: \
         reserving slots would re-mint ids that are already live"
    )]
    CursorLost,
    /// Every representable arena slot has been assigned.
    #[error("the arena slot space is exhausted")]
    Exhausted,
}

/// Reserve the next `len` arena slots in the caller's write transaction,
/// returning the first and last slot of the run inclusive.
///
/// The cursor advances to the end of the run before the caller hands out any
/// of it, so a crash between reservation and use skips the rest of the run
/// rather than issuing a slot twice. A slot is never reused, so the run sits
/// above every slot the space has ever assigned, and a reclaimed slot's
/// index is never handed back.
///
/// A store with no cursor row has either never reserved a run or lost the
/// row. The two are told apart by [`ARENA_SLOT_CURSOR_WITNESS_TABLE`]: the
/// first run writes the witness alongside the cursor, so a missing cursor
/// under a present witness is a lost row and is refused.
///
/// # Errors
/// [`ArenaSlotError::CursorLost`] for a store that has reserved slots before
/// and no longer has its cursor row, and [`ArenaSlotError::Exhausted`] once
/// the slot space is spent; both write nothing.
pub fn reserve_arena_slot_run(
    wtxn: &WriteTransaction,
    len: u64,
) -> Result<(u64, u64), ArenaSlotError> {
    let stored = wtxn
        .open_table(ARENA_SLOT_CURSOR_TABLE)?
        .get(&())?
        .map(|v| v.value());
    let witnessed = wtxn
        .open_table(ARENA_SLOT_CURSOR_WITNESS_TABLE)?
        .get(&())?
        .is_some();
    let mark = match stored {
        Some(mark) => mark,
        None => {
            if witnessed {
                return Err(ArenaSlotError::CursorLost);
            }
            0
        }
    };
    let first = mark.checked_add(1).ok_or(ArenaSlotError::Exhausted)?;
    let last = mark.checked_add(len).ok_or(ArenaSlotError::Exhausted)?;
    if last > brain_core::MAX_SLOT_INDEX {
        return Err(ArenaSlotError::Exhausted);
    }
    wtxn.open_table(ARENA_SLOT_CURSOR_TABLE)?
        .insert(&(), &last)?;
    if !witnessed {
        wtxn.open_table(ARENA_SLOT_CURSOR_WITNESS_TABLE)?
            .insert(&(), &last)?;
    }
    Ok((first, last))
}

/// Advance a `u32` identifier cursor in the caller's write transaction.
pub fn next_u32<E>(
    wtxn: &WriteTransaction,
    cursor: TableDefinition<'static, (), u32>,
    seed: impl FnOnce(&WriteTransaction) -> Result<u32, E>,
) -> Result<Option<u32>, E>
where
    E: From<redb::TableError> + From<redb::StorageError>,
{
    let stored: Option<u32> = wtxn.open_table(cursor)?.get(&())?.map(|v| v.value());
    let mark = match stored {
        Some(mark) => mark,
        None => seed(wtxn)?,
    };
    let Some(next) = mark.checked_add(1) else {
        return Ok(None);
    };
    wtxn.open_table(cursor)?.insert(&(), &next)?;
    Ok(Some(next))
}

/// Advance a `u8` identifier cursor in the caller's write transaction.
pub fn next_u8<E>(
    wtxn: &WriteTransaction,
    cursor: TableDefinition<'static, (), u8>,
    seed: impl FnOnce(&WriteTransaction) -> Result<u8, E>,
) -> Result<Option<u8>, E>
where
    E: From<redb::TableError> + From<redb::StorageError>,
{
    let stored: Option<u8> = wtxn.open_table(cursor)?.get(&())?.map(|v| v.value());
    let mark = match stored {
        Some(mark) => mark,
        None => seed(wtxn)?,
    };
    let Some(next) = mark.checked_add(1) else {
        return Ok(None);
    };
    wtxn.open_table(cursor)?.insert(&(), &next)?;
    Ok(Some(next))
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use redb::{ReadableDatabase, ReadableTable};

    #[test]
    fn arena_slot_runs_are_contiguous_and_ascending() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        assert_eq!(reserve_arena_slot_run(&wtxn, 4).unwrap(), (1, 4));
        assert_eq!(reserve_arena_slot_run(&wtxn, 4).unwrap(), (5, 8));
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            rtxn.open_table(ARENA_SLOT_CURSOR_TABLE)
                .unwrap()
                .get(&())
                .unwrap()
                .unwrap()
                .value(),
            8
        );
    }

    #[test]
    fn a_fresh_store_allocates_from_the_start_and_leaves_a_witness() {
        // No cursor and no witness is the one state that means "nothing has
        // ever been handed out here", so it is the one state that may
        // allocate from the start of the space.
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        assert_eq!(reserve_arena_slot_run(&wtxn, 4).unwrap(), (1, 4));
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            rtxn.open_table(ARENA_SLOT_CURSOR_WITNESS_TABLE)
                .unwrap()
                .get(&())
                .unwrap()
                .unwrap()
                .value(),
            4,
            "the first run is witnessed, so a later loss of the cursor row is \
             distinguishable from a store that never allocated"
        );
    }

    #[test]
    fn a_store_that_lost_its_cursor_row_is_refused() {
        // The condition the old guard claimed to check and could not: this
        // store's memory rows live in each namespace's own store, so the
        // witness is what proves slots were handed out here.
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        {
            let wtxn = db.begin_write().unwrap();
            reserve_arena_slot_run(&wtxn, 4).unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = db.begin_write().unwrap();
            wtxn.open_table(ARENA_SLOT_CURSOR_TABLE)
                .unwrap()
                .remove(&())
                .unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = db.begin_write().unwrap();
        assert!(matches!(
            reserve_arena_slot_run(&wtxn, 4),
            Err(ArenaSlotError::CursorLost)
        ));
        assert!(
            wtxn.open_table(ARENA_SLOT_CURSOR_TABLE)
                .unwrap()
                .get(&())
                .unwrap()
                .is_none(),
            "a refusal writes nothing"
        );
        wtxn.commit().unwrap();
    }

    #[test]
    fn a_store_already_past_its_first_run_is_back_filled_with_a_witness() {
        // A store whose first run predates the witness must gain one, or the
        // guard protects only stores created after it.
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        {
            let wtxn = db.begin_write().unwrap();
            wtxn.open_table(ARENA_SLOT_CURSOR_TABLE)
                .unwrap()
                .insert(&(), &900u64)
                .unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = db.begin_write().unwrap();
        assert_eq!(reserve_arena_slot_run(&wtxn, 4).unwrap(), (901, 904));
        assert_eq!(
            wtxn.open_table(ARENA_SLOT_CURSOR_WITNESS_TABLE)
                .unwrap()
                .get(&())
                .unwrap()
                .unwrap()
                .value(),
            904
        );
        wtxn.commit().unwrap();
    }

    #[test]
    fn the_arena_slot_space_reports_exhaustion_at_the_ceiling() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        wtxn.open_table(ARENA_SLOT_CURSOR_TABLE)
            .unwrap()
            .insert(&(), &brain_core::MAX_SLOT_INDEX)
            .unwrap();
        assert!(matches!(
            reserve_arena_slot_run(&wtxn, 1),
            Err(ArenaSlotError::Exhausted)
        ));
        assert_eq!(
            wtxn.open_table(ARENA_SLOT_CURSOR_TABLE)
                .unwrap()
                .get(&())
                .unwrap()
                .unwrap()
                .value(),
            brain_core::MAX_SLOT_INDEX
        );
        wtxn.commit().unwrap();
    }
}
