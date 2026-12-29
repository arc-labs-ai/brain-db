//! `slot_versions` table: per-slot version counter for lazy reclaim.
//!
//! The value is the generation for a slot, allowing reclaimed slots to be
//! named distinctly from their previous occupants.
//!
//! ## Why this is not a tombstone table
//!
//! Tombstone *state* does not live here — it lives as
//! `flags & HARD_FORGOTTEN` + `forgot_at_unix_nanos` on the existing
//! `memories` row; the reclaim worker scans memories for
//! `forgot_at + grace < now`. This table only tracks the per-slot
//! version counter that lets a reclaimed slot mint a fresh `MemoryId`.
//!
//! ## Where this table lives
//!
//! In the store that holds the namespace's rows, and nowhere else. A
//! retirement commits in the same transaction that removes the memory row it
//! retires, and that row is namespace-local, so no other store can hold the
//! two together. A reader in the shard-level store finds no row for any slot,
//! and this table's absent row means "this slot has no retired occupant" —
//! which an allocator reads as "mint version 1".
//!
//! ## What lives here
//!
//! - [`SLOT_VERSIONS_TABLE`] — `slot_id` (u64) → current `version` (u32).
//!   The slot id alone is the key: the store names the namespace, so the row
//!   does not.
//! - [`retire_slot`] — atomic read-modify-write inside the caller's
//!   transaction. Stores one past the version the departing occupant held,
//!   which is the version the slot's next occupant is minted with;
//!   `u32::MAX` returns [`SlotVersionError::Exhausted`] and does not write.
//! - [`version_for_next_occupant`] — the one read the id minter makes. It
//!   refuses a slot that still holds a memory rather than minting onto it.
//! - [`has_retired`] — whether a memory this store held was reclaimed: the
//!   evidence replay and RESTORE read once the memory's row is gone.
//!
//! ## What does NOT live here
//!
//! - Composition with FORGET / reclaim (retirement + memory-row remove
//!   + arena zero in one txn) — `MetadataDb` + the reclaim worker.
//! - MemoryId minting (packing `slot_id + version` into 16 bytes) —
//!   `brain-core`'s identifier code.
//! - Recovery cross-check vs the arena's slot metadata — composition
//!   lives in the `MetadataSink` impl.
//! - Retirement strategy for u32::MAX-overflowed slots — the substrate
//!   surfaces the error and lets the caller decide.

use brain_core::{MemoryId, NamespaceId};
use redb::{ReadTransaction, ReadableTable, Table, TableDefinition};

/// The `slot_versions` table. Key is `slot_id` as `u64`; value is the
/// current `version` as `u32`. Uses redb's built-in scalar `Value`
/// impls — no rkyv wrapper (no struct to evolve).
///
/// **A row is the version of the slot's current occupant while the slot holds
/// a memory, and the version its next occupant must carry once it does not.**
/// Whether a memory row exists at the slot is what decides which, and it is
/// the reason both writers agree: replay stores the version the memory it
/// rebuilds carries, [`retire_slot`] stores one above the version the
/// departing memory held, and `max` keeps the value from ever moving down.
/// A slot with no row has named no memory in this namespace.
///
/// `slot_id` is logically 48 bits in the MemoryId but is stored as
/// `u64` here.
pub const SLOT_VERSIONS_TABLE: TableDefinition<'static, u64, u32> =
    TableDefinition::new("slot_versions");

/// Errors from [`retire_slot`].
#[derive(thiserror::Error, Debug)]
pub enum SlotVersionError {
    /// redb storage-layer failure (I/O, corruption, etc.).
    #[error("storage error: {0}")]
    Storage(#[from] redb::StorageError),

    /// The slot's version field is already `u32::MAX`. Incrementing
    /// would wrap to zero and silently violate 's
    /// MemoryId-stability invariant ("A `MemoryId` that previously
    /// identified memory M never identifies a different memory"), so
    /// storage refuses the write. The caller decides how to surface
    /// (likely permanent retirement; v1 doesn't auto-retire).
    #[error("slot {slot_id} version exhausted (reached u32::MAX)")]
    Exhausted { slot_id: u64 },

    /// redb table-layer failure (a table that will not open).
    #[error("table error: {0}")]
    Table(#[from] redb::TableError),

    /// The slot still holds a live memory row under this namespace, so the
    /// version this call would hand out names a memory that already exists.
    /// Minting here would answer a surviving reference to `occupant` with a
    /// different memory. Refused: a slot leaves this state by being reclaimed,
    /// never by being minted over.
    #[error(
        "slot {slot} in namespace {namespace} still holds memory \
         {occupant:02x?}: minting here would re-issue an identifier that is \
         already live"
    )]
    SlotOccupied {
        namespace: u32,
        slot: u64,
        occupant: [u8; 16],
    },
}

/// Retire the slot an occupant has just vacated: store the version the
/// slot's next occupant must carry, and return it.
///
/// The stored value is what the writer packs into the next memory minted at
/// this slot, so it has to sit strictly above the version the departing
/// memory held. At or below it, the slot re-mints an identifier its last
/// occupant already used, and every surviving reference to that memory — a
/// dangling edge, an un-rebuilt index node, an id a client is holding —
/// silently resolves to a different memory.
///
///
/// `u32::MAX` is the end of the slot's identifier space: the slot can name
/// no further distinct memory, so this returns [`SlotVersionError::Exhausted`]
/// and writes nothing.
///
/// The caller owns the redb transaction, so the retirement commits atomically
/// with the removal of the memory it retires.
pub fn retire_slot(
    table: &mut Table<'_, u64, u32>,
    slot_id: u64,
    retired_version: u32,
) -> Result<u32, SlotVersionError> {
    let current = table.get(&slot_id)?.map_or(0u32, |access| access.value());
    let next = current
        .max(retired_version)
        .checked_add(1)
        .ok_or(SlotVersionError::Exhausted { slot_id })?;
    table.insert(&slot_id, &next)?;
    Ok(next)
}

/// Whether this store's slot has retired `memory`: the slot's recorded
/// version is above the memory's, which only a retirement writes. While the
/// memory's row exists the slot records the memory's own version, and a slot
/// with no row never named a memory in this store, so both answer `false`.
/// A retired memory's row is gone for good: slots are retired, never
/// recycled, so no later memory can bring the version back down.
pub fn has_retired(
    table: &impl ReadableTable<u64, u32>,
    memory: MemoryId,
) -> Result<bool, redb::StorageError> {
    Ok(table
        .get(&memory.slot())?
        .is_some_and(|version| version.value() > memory.version()))
}

/// The version the next memory minted at `slot` under `namespace` must carry.
///
/// `rtxn` must be a transaction on the store that holds `namespace`'s rows.
/// That is the table's only home, and it is the reason this read can trust
/// what it finds: the memory rows that would contradict the answer are in the
/// same transaction. In the shard-level store they are not, so every slot
/// reads as having no retired occupant and as holding no live memory — two
/// absences that together are indistinguishable from a virgin slot.
///
/// Three states, and the refusal is the one that matters:
///
/// - a live memory row at `(namespace, slot)` — the slot is still occupied, so
///   the identifier this call would hand out already names a memory.
///   [`SlotVersionError::SlotOccupied`], and nothing is minted.
/// - a retirement row — that version, which [`retire_slot`] placed strictly
///   above the version the departing occupant held.
/// - neither — version 1. No memory holds the slot and none was retired here,
///   so no surviving reference names it.
///
/// The pair that must not repeat is `(namespace, slot)`, because a `MemoryId`
/// is `namespace | slot | version`: the same slot handed to a different
/// namespace yields a different identifier, which is why this read is scoped
/// to one namespace and the occupancy check is too.
///
/// # Errors
/// [`SlotVersionError::SlotOccupied`] for a slot that still holds a memory,
/// and the redb variants for a storage or table failure.
pub fn version_for_next_occupant(
    rtxn: &ReadTransaction,
    namespace: NamespaceId,
    slot: u64,
) -> Result<u32, SlotVersionError> {
    if let Some(occupant) = occupant_at(rtxn, namespace, slot)? {
        return Err(SlotVersionError::SlotOccupied {
            namespace: namespace.raw(),
            slot,
            occupant,
        });
    }
    let table = rtxn.open_table(SLOT_VERSIONS_TABLE)?;
    let version = table.get(&slot)?.map_or(1u32, |access| access.value());
    Ok(version)
}

/// The key of a memory row still occupying `(namespace, slot)`, if there is
/// one.
///
/// A `MemoryId` is `namespace 32 | slot 48 | version 32 | reserved 16` in
/// big-endian order, so every identifier for one `(namespace, slot)` pair
/// falls in one contiguous key range whatever version or reserved bits it
/// carries. The range is bounded on both ends rather than computed from
/// `slot + 1`, which would carry into the namespace field at the top slot.
fn occupant_at(
    rtxn: &ReadTransaction,
    namespace: NamespaceId,
    slot: u64,
) -> Result<Option<[u8; 16]>, SlotVersionError> {
    let first = MemoryId::pack(namespace.raw(), slot, 0).to_be_bytes();
    let last = MemoryId::from_raw(
        MemoryId::pack(namespace.raw(), slot, u32::MAX).raw() | u128::from(u16::MAX),
    )
    .to_be_bytes();
    let table = rtxn.open_table(crate::tables::memory::MEMORIES_TABLE)?;
    let occupant = match table.range(first..=last)?.next() {
        Some(row) => Some(row?.0.value()),
        None => None,
    };
    Ok(occupant)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_core::{MemoryKind, SessionId, SpaceId, TrustTier};
    use redb::{Database, ReadableDatabase};

    /// A store with the main catalog materialized: the minter's read
    /// cross-checks the memory rows, and a table that does not exist is not
    /// the same answer as a table with no row.
    fn fresh_db(dir: &tempfile::TempDir) -> Database {
        crate::tables::fresh_db(dir)
    }

    const NS: NamespaceId = NamespaceId::SYSTEM;

    /// Put a live memory row at `id`, so the slot it names is occupied.
    fn occupy(db: &Database, id: MemoryId) {
        let row = MemoryMetadata::new_active(
            id,
            id.namespace(),
            SpaceId::default(),
            SessionId(1),
            id.slot(),
            id.version(),
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            11,
            1_000,
        );
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
            t.insert(&id.to_be_bytes(), &row).unwrap();
        }
        wtxn.commit().unwrap();
    }

    /// Reclaim `id`'s slot the way the reclaim worker does: the memory row
    /// leaves and the retirement lands in the same transaction.
    fn reclaim(db: &Database, id: MemoryId) {
        let wtxn = db.begin_write().unwrap();
        {
            let mut m = wtxn.open_table(MEMORIES_TABLE).unwrap();
            m.remove(&id.to_be_bytes()).unwrap();
        }
        {
            let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
            retire_slot(&mut t, id.slot(), id.version()).unwrap();
        }
        wtxn.commit().unwrap();
    }

    /// Only a retirement above the memory's own version proves the store
    /// reclaimed it: a slot with no row, or one still recording the memory's
    /// version (its row is held), has not retired it, and a later memory at
    /// another version of the slot is not retired by the earlier one's reclaim.
    #[test]
    fn a_slot_has_retired_exactly_the_memories_it_reclaimed() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let held = MemoryId::pack(NS.raw(), 5, 1);
        let reclaimed = MemoryId::pack(NS.raw(), 6, 1);
        let never = MemoryId::pack(NS.raw(), 7, 1);
        occupy(&db, held);
        occupy(&db, reclaimed);
        {
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
                t.insert(&held.slot(), &held.version()).unwrap();
            }
            wtxn.commit().unwrap();
        }
        reclaim(&db, reclaimed);

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
        assert!(has_retired(&t, reclaimed).unwrap());
        assert!(!has_retired(&t, held).unwrap());
        assert!(!has_retired(&t, never).unwrap());
        assert!(!has_retired(&t, MemoryId::pack(NS.raw(), 6, 2)).unwrap());
    }

    /// A slot whose occupant was minted from a missing row held version 1,
    /// so retiring it must store 2 — storing 1 would hand the slot straight
    /// back the identifier it just freed.
    #[test]
    fn retire_slot_lands_above_the_departing_version() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);

        let wtxn = db.begin_write().unwrap();
        let returned = {
            let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
            retire_slot(&mut t, 42, 1).unwrap()
        };
        wtxn.commit().unwrap();
        assert_eq!(returned, 2);

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
        assert_eq!(t.get(&42u64).unwrap().unwrap().value(), 2);
    }

    #[test]
    fn retire_slot_existing_returns_above_both_versions() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);

        // Seed slot 7 at version 5.
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
            t.insert(&7u64, &5u32).unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let returned = {
            let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
            retire_slot(&mut t, 7, 5).unwrap()
        };
        wtxn.commit().unwrap();
        assert_eq!(returned, 6);

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
        assert_eq!(t.get(&7u64).unwrap().unwrap().value(), 6);
    }

    #[test]
    fn retire_slot_is_monotonic_across_calls() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let slot = 99u64;

        for (retired_version, expected) in (1u32..=3).zip(2u32..=4) {
            let wtxn = db.begin_write().unwrap();
            let got = {
                let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
                retire_slot(&mut t, slot, retired_version).unwrap()
            };
            wtxn.commit().unwrap();
            assert_eq!(got, expected);
        }

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
        assert_eq!(t.get(&slot).unwrap().unwrap().value(), 4);
    }

    #[test]
    fn independent_slots_dont_interfere() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let slot_a = 1u64;
        let slot_b = 2u64;

        // Retire A three times, B five times, interleaved.
        let retirements = [
            (slot_a, 1),
            (slot_b, 1),
            (slot_a, 2),
            (slot_b, 2),
            (slot_a, 3),
            (slot_b, 3),
            (slot_b, 4),
            (slot_b, 5),
        ];
        for (slot, retired_version) in retirements {
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
                retire_slot(&mut t, slot, retired_version).unwrap();
            }
            wtxn.commit().unwrap();
        }

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
        assert_eq!(t.get(&slot_a).unwrap().unwrap().value(), 4);
        assert_eq!(t.get(&slot_b).unwrap().unwrap().value(), 6);
    }

    #[test]
    fn overflow_returns_exhausted_and_does_not_write() {
        // The catastrophic-failure-mode pin: a slot at u32::MAX must
        // not wrap to 0 on retirement. Silent wrap would violate the
        // MemoryId-stability invariant.
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let slot = 0xDEAD_BEEFu64;

        // Pre-seed at u32::MAX.
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
            t.insert(&slot, &u32::MAX).unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let result = {
            let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
            retire_slot(&mut t, slot, u32::MAX)
        };
        wtxn.commit().unwrap();

        match result {
            Err(SlotVersionError::Exhausted { slot_id }) => assert_eq!(slot_id, slot),
            other => panic!("expected Exhausted, got {other:?}"),
        }

        // The row is untouched — still u32::MAX, not 0.
        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
        assert_eq!(t.get(&slot).unwrap().unwrap().value(), u32::MAX);
    }

    /// A slot with no occupant and no retirement has named no memory, so its
    /// first occupant is version 1.
    #[test]
    fn an_unused_slot_mints_at_version_one() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();
        assert_eq!(version_for_next_occupant(&rtxn, NS, 12).unwrap(), 1);
    }

    /// The property the version field exists for: the slot's next occupant is
    /// minted strictly above the version the departing one held, so the two
    /// cannot share an identifier.
    #[test]
    fn a_reclaimed_slot_mints_strictly_above_the_departed_version() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let departed = MemoryId::pack(NS.raw(), 12, 7);

        occupy(&db, departed);
        reclaim(&db, departed);

        let rtxn = db.begin_read().unwrap();
        let minted = version_for_next_occupant(&rtxn, NS, departed.slot()).unwrap();
        assert!(
            minted > departed.version(),
            "the next occupant must sit above the departed version, got {minted} \
             against {}",
            departed.version(),
        );
    }

    /// The mechanism, not the number: an identifier a client still holds for
    /// the departed occupant must not address the memory that takes the slot
    /// next. Asserted by looking the stale key up against the new row.
    #[test]
    fn a_stale_id_for_the_departed_occupant_does_not_address_the_new_memory() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let stale = MemoryId::pack(NS.raw(), 12, 7);

        occupy(&db, stale);
        reclaim(&db, stale);

        let successor = {
            let rtxn = db.begin_read().unwrap();
            let version = version_for_next_occupant(&rtxn, NS, stale.slot()).unwrap();
            MemoryId::pack(NS.raw(), stale.slot(), version)
        };
        assert_ne!(stale, successor);
        occupy(&db, successor);

        let rtxn = db.begin_read().unwrap();
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        assert!(
            memories.get(&stale.to_be_bytes()).unwrap().is_none(),
            "the stale identifier must address nothing, not the successor",
        );
        assert!(
            memories.get(&successor.to_be_bytes()).unwrap().is_some(),
            "the successor is the row the slot now holds",
        );
    }

    /// Made impossible, and pinned: a slot that still holds a memory is
    /// refused rather than minted over. This is the state a lost allocator
    /// cursor produces, and the refusal is what keeps the live row from being
    /// addressed by a second identifier.
    #[test]
    fn a_slot_that_still_holds_a_memory_is_refused_not_minted() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let live = MemoryId::pack(NS.raw(), 12, 3);
        occupy(&db, live);

        let rtxn = db.begin_read().unwrap();
        match version_for_next_occupant(&rtxn, NS, live.slot()) {
            Err(SlotVersionError::SlotOccupied {
                namespace,
                slot,
                occupant,
            }) => {
                assert_eq!(namespace, NS.raw());
                assert_eq!(slot, live.slot());
                assert_eq!(occupant, live.to_be_bytes());
            }
            other => panic!("expected SlotOccupied, got {other:?}"),
        }
    }

    /// The pair that must not repeat is `(namespace, slot)`, not the slot
    /// alone: the same slot under another namespace yields a different
    /// identifier, so another namespace's row neither blocks this mint nor
    /// raises its version.
    #[test]
    fn another_namespaces_row_at_the_same_slot_is_a_different_identifier() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let elsewhere = MemoryId::pack(NS.raw() + 1, 12, 3);
        occupy(&db, elsewhere);

        let rtxn = db.begin_read().unwrap();
        let minted = version_for_next_occupant(&rtxn, NS, 12).unwrap();
        assert_eq!(minted, 1);
        assert_ne!(MemoryId::pack(NS.raw(), 12, minted), elsewhere);
    }
}
