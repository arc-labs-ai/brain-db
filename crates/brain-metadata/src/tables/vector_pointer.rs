//! The pointer home for memory vectors: redb stores each memory's segment,
//! frame offset, row index, and sealing key variant. The sealed vector bytes
//! live in the space's append-only segments; nothing in redb holds a vector.
//!
//! Pre-frame stores have rows with no pointers, so those vectors are unreachable.
//! No backward compatibility is provided; local stores must be rebuilt. Destroying
//! the sealing key makes a vector unreadable; its frame bytes remain until compaction.
//!
//! Pointers encode to 19 bytes with big-endian integer fields and a trailing
//! sealing tag. Their byte order preserves `(segment, frame_offset)` order.
//! Frame fetches group every
//! requested row by frame and visit frames in ascending segment and offset
//! order, with rows ascending by their stored row index.

use std::collections::BTreeMap;

use brain_core::MemoryId;
use brain_storage::frames::FRAME_MAX_ROWS;
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

/// Which key opens the frame row this pointer names.
///
/// A row whose memory names a contributing subject is sealed under that
/// subject's data key, so destroying the key makes it unreadable. A row whose
/// memory names none is sealed under the space-level payload key, which dies
/// with the space and which no subject erasure reaches.
///
/// Carried in the pointer because the write path must refuse a space-sealed
/// vector for a row an erasure has already unnamed, and after the bytes move
/// into a frame the pointer is the only thing redb still holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SealedUnder {
    Subject,
    Space,
}

/// A pointer must name a possible frame row and a recognized sealing key variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum VectorPointerError {
    #[error("vector pointer row index {index} must be below frame row bound {bound}")]
    RowIndexOutOfBounds { index: u16, bound: usize },
    #[error("invalid vector pointer sealing tag {tag}; expected 0 (subject) or 1 (space)")]
    InvalidSealedUnder { tag: u8 },
}

/// The exact `(segment, frame_offset, row_index)` placement of one memory's vector.
///
/// Every pointer names a frame and a row within the frame row bound; there is no
/// unplaced pointer. The memory's space determines which segment directory to use.
/// A placement does not prove that its frame exists on disk. A pointer whose frame
/// is missing is a recovery concern the caller must handle, not an absent vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorPointer {
    /// Segment sequence number inside the space's `vectors/` directory.
    pub segment: u64,
    /// Byte offset the frame starts at, as the segment's append returned it.
    pub frame_offset: u64,
    /// Which row inside that frame, always below the frame row bound.
    row_index: u16,
    /// Which key seals the frame containing this row.
    pub sealed_under: SealedUnder,
}

/// Encoded width: eight-byte segment, eight-byte offset, two-byte row, one-byte tag.
pub const VECTOR_POINTER_BYTES: usize = 19;

impl VectorPointer {
    /// Construct a pointer with an exact frame placement and a permitted row index.
    ///
    /// The caller supplies the placement returned by the frame append. Construction
    /// does not check the frame's existence, durability, row count, or memory identity.
    ///
    /// # Errors
    /// Refuses row indices at or above [`FRAME_MAX_ROWS`].
    pub fn new(
        segment: u64,
        frame_offset: u64,
        row_index: u16,
        sealed_under: SealedUnder,
    ) -> Result<Self, VectorPointerError> {
        if usize::from(row_index) >= FRAME_MAX_ROWS {
            return Err(VectorPointerError::RowIndexOutOfBounds {
                index: row_index,
                bound: FRAME_MAX_ROWS,
            });
        }
        Ok(Self {
            segment,
            frame_offset,
            row_index,
            sealed_under,
        })
    }

    /// Which row inside the frame, in the frame's own stored order.
    #[must_use]
    pub const fn row_index(self) -> u16 {
        self.row_index
    }

    /// Encode big-endian segment, frame offset, and row index, then the sealing tag.
    #[must_use]
    pub fn to_bytes(self) -> [u8; VECTOR_POINTER_BYTES] {
        let mut raw = [0; VECTOR_POINTER_BYTES];
        raw[..8].copy_from_slice(&self.segment.to_be_bytes());
        raw[8..16].copy_from_slice(&self.frame_offset.to_be_bytes());
        raw[16..18].copy_from_slice(&self.row_index.to_be_bytes());
        raw[18] = match self.sealed_under {
            SealedUnder::Subject => 0,
            SealedUnder::Space => 1,
        };
        raw
    }

    /// Decode one fixed-width pointer with a row permitted by the frame format.
    ///
    /// # Errors
    /// Refuses an unknown sealing tag with [`VectorPointerError::InvalidSealedUnder`]
    /// and an impossible row with [`VectorPointerError::RowIndexOutOfBounds`].
    pub fn from_bytes(raw: [u8; VECTOR_POINTER_BYTES]) -> Result<Self, VectorPointerError> {
        let sealed_under = match raw[18] {
            0 => SealedUnder::Subject,
            1 => SealedUnder::Space,
            tag => return Err(VectorPointerError::InvalidSealedUnder { tag }),
        };
        let mut segment = [0; 8];
        let mut frame_offset = [0; 8];
        let mut row_index = [0; 2];
        segment.copy_from_slice(&raw[..8]);
        frame_offset.copy_from_slice(&raw[8..16]);
        row_index.copy_from_slice(&raw[16..18]);
        Self::new(
            u64::from_be_bytes(segment),
            u64::from_be_bytes(frame_offset),
            u16::from_be_bytes(row_index),
            sealed_under,
        )
    }
}

/// `MemoryId.to_be_bytes()` maps to its vector's exact frame placement.
///
/// Materialized by [`super::materialize_all_tables`] on store open.
pub const MEMORY_VECTOR_POINTERS_TABLE: redb::TableDefinition<
    'static,
    [u8; 16],
    [u8; VECTOR_POINTER_BYTES],
> = redb::TableDefinition::new("memory_vector_pointers");

/// Why a vector placement could not be stored, read, or removed.
#[derive(thiserror::Error, Debug)]
pub enum VectorPointerOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    #[error("invalid vector pointer for memory {memory_id:?}: {source}")]
    InvalidPointer {
        memory_id: MemoryId,
        #[source]
        source: VectorPointerError,
    },
}

/// Store `memory_id`'s exact frame placement in the caller's write transaction.
///
/// Requires a complete [`VectorPointer`]; an unplaced vector cannot be stored.
/// Replaces any prior placement for this id. The caller must fsync the frame before
/// committing this transaction and commit the memory row in the same transaction.
/// A crash between the frame fsync and the pointer commit can leave an unreferenced
/// frame. A pointer present with no frame on disk is a recovery concern the caller
/// must handle; this table neither checks nor repairs frame files.
///
/// # Errors
/// Returns the redb failure that stopped the write.
pub fn memory_vector_pointer_put(
    wtxn: &WriteTransaction,
    memory_id: MemoryId,
    pointer: VectorPointer,
) -> Result<(), VectorPointerOpError> {
    let mut table = wtxn.open_table(MEMORY_VECTOR_POINTERS_TABLE)?;
    table.insert(&memory_id.to_be_bytes(), &pointer.to_bytes())?;
    Ok(())
}

/// Read `memory_id`'s exact frame placement from this transaction's snapshot.
///
/// Returns `None` only when the id has no pointer. The caller must resolve the
/// memory's space and handle a missing frame as a recovery concern.
///
/// # Errors
/// Returns a redb failure or refuses a stored pointer with an invalid row or sealing tag.
pub fn memory_vector_pointer_get(
    rtxn: &ReadTransaction,
    memory_id: MemoryId,
) -> Result<Option<VectorPointer>, VectorPointerOpError> {
    let table = rtxn.open_table(MEMORY_VECTOR_POINTERS_TABLE)?;
    pointer_from_table(&table, memory_id)
}

/// Remove `memory_id`'s placement in the caller's write transaction.
///
/// An absent id is a no-op. Removing a pointer does not remove its frame or any
/// other row in that frame. The caller coordinates the memory's deletion in this
/// transaction and frame reclamation after readers no longer need the frame.
///
/// # Errors
/// Returns the redb failure that stopped the removal.
pub fn memory_vector_pointer_remove(
    wtxn: &WriteTransaction,
    memory_id: MemoryId,
) -> Result<(), VectorPointerOpError> {
    let mut table = wtxn.open_table(MEMORY_VECTOR_POINTERS_TABLE)?;
    table.remove(&memory_id.to_be_bytes())?;
    Ok(())
}

/// Resolve a shortlist of memory ids to exact frame placements in one snapshot.
///
/// Opens the table once, omits absent ids, and retains input order and duplicate
/// occurrences. The result feeds [`group_by_frame`] directly. Empty input returns
/// no placements. The caller must establish that the ids belong to one space before
/// grouping them: segment and frame numbers are local to a space. Missing frame files
/// remain the caller's recovery concern.
///
/// # Errors
/// Returns a redb failure or refuses any stored pointer with an invalid row or sealing tag.
pub fn memory_vector_pointer_get_batch(
    rtxn: &ReadTransaction,
    memory_ids: &[MemoryId],
) -> Result<Vec<(u128, VectorPointer)>, VectorPointerOpError> {
    let table = rtxn.open_table(MEMORY_VECTOR_POINTERS_TABLE)?;
    let mut pointers = Vec::with_capacity(memory_ids.len());
    for &memory_id in memory_ids {
        if let Some(pointer) = pointer_from_table(&table, memory_id)? {
            pointers.push((memory_id.raw(), pointer));
        }
    }
    Ok(pointers)
}

fn pointer_from_table(
    table: &impl ReadableTable<[u8; 16], [u8; VECTOR_POINTER_BYTES]>,
    memory_id: MemoryId,
) -> Result<Option<VectorPointer>, VectorPointerOpError> {
    table
        .get(&memory_id.to_be_bytes())?
        .map(|row| {
            VectorPointer::from_bytes(row.value())
                .map_err(|source| VectorPointerOpError::InvalidPointer { memory_id, source })
        })
        .transpose()
}

/// One space's pointers and owning rows from the same snapshot, including tombstones.
///
/// Only the space's membership range is visited. A pointer without its owning
/// scoped row refuses the scan; a subject identity is never inferred from a key.
pub fn memory_vector_pointer_scan_space(
    rtxn: &ReadTransaction,
    scope: super::scope::RowScope,
) -> Result<Vec<(super::memory::MemoryMetadata, VectorPointer)>, VectorPointerOpError> {
    use super::memory::{MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE};

    let membership = rtxn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
    let memories = rtxn.open_table(MEMORIES_TABLE)?;
    let pointers = rtxn.open_table(MEMORY_VECTOR_POINTERS_TABLE)?;
    let start = (scope.namespace_id, scope.space_id_bytes, [0; 16]);
    let end = (scope.namespace_id, scope.space_id_bytes, [u8::MAX; 16]);
    let mut result = Vec::new();
    for entry in membership.range(start..=end)? {
        let (key, _) = entry?;
        let (_, _, id) = key.value();
        let memory_id = MemoryId::from_be_bytes(id);
        let Some(pointer) = pointer_from_table(&pointers, memory_id)? else {
            continue;
        };
        let row = memories
            .get(id)?
            .ok_or(redb::StorageError::Corrupted(
                "scoped vector pointer has no memory row".into(),
            ))?
            .value();
        if row.namespace_id != scope.namespace_id
            || row.space_id_bytes != scope.space_id_bytes
            || row.memory_id_bytes != id
        {
            return Err(redb::StorageError::Corrupted(
                "scoped vector pointer has a foreign memory row".into(),
            )
            .into());
        }
        result.push((row, pointer));
    }
    Ok(result)
}

/// All requested rows served by opening one frame in a space's segments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameFetch {
    pub segment: u64,
    pub frame_offset: u64,
    /// `(memory id, row index within the frame)`, ascending by row index.
    pub rows: Vec<(u128, u16)>,
}

/// Group pointers so every row wanted from one frame is read with that frame.
///
/// A rescore holding a shortlist of ids resolves them by frame rather than by
/// row: one frame opened once serves every shortlisted row inside it. Returns
/// groups ordered by `(segment, frame_offset)` so a reader walks the segment
/// forward instead of seeking back and forth. Every input occurrence is
/// retained; equal row indices keep their input order. Empty input returns
/// no groups.
#[must_use]
pub fn group_by_frame(pointers: &[(u128, VectorPointer)]) -> Vec<FrameFetch> {
    let mut frames: BTreeMap<(u64, u64), Vec<(u128, u16)>> = BTreeMap::new();
    for &(memory_id, pointer) in pointers {
        frames
            .entry((pointer.segment, pointer.frame_offset))
            .or_default()
            .push((memory_id, pointer.row_index));
    }
    frames
        .into_iter()
        .map(|((segment, frame_offset), mut rows)| {
            rows.sort_by_key(|&(_, row_index)| row_index);
            FrameFetch {
                segment,
                frame_offset,
                rows,
            }
        })
        .collect()
}

#[cfg(all(test, not(miri)))]
mod table_tests {
    use super::*;
    use redb::ReadableDatabase;

    #[test]
    fn pointer_table_round_trips_and_replaces_a_placement() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let memory_id = MemoryId::pack(7, 12, 1);
        let subject = VectorPointer::new(2, 4096, 3, SealedUnder::Subject).unwrap();
        let space = VectorPointer::new(3, 8192, 0, SealedUnder::Space).unwrap();

        for pointer in [subject, space] {
            let wtxn = db.begin_write().unwrap();
            memory_vector_pointer_put(&wtxn, memory_id, pointer).unwrap();
            wtxn.commit().unwrap();

            let rtxn = db.begin_read().unwrap();
            assert_eq!(
                memory_vector_pointer_get(&rtxn, memory_id).unwrap(),
                Some(pointer),
            );
        }
    }

    #[test]
    fn fresh_store_has_no_pointer_for_an_absent_id() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            memory_vector_pointer_get(&rtxn, MemoryId::pack(7, 12, 1)).unwrap(),
            None,
        );
    }

    #[test]
    fn removal_leaves_other_pointers_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let removed = MemoryId::pack(7, 12, 1);
        let retained = MemoryId::pack(7, 13, 1);
        let pointer = VectorPointer::new(2, 4096, 3, SealedUnder::Subject).unwrap();
        let wtxn = db.begin_write().unwrap();
        for memory_id in [removed, retained] {
            memory_vector_pointer_put(&wtxn, memory_id, pointer).unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        memory_vector_pointer_remove(&wtxn, removed).unwrap();
        memory_vector_pointer_remove(&wtxn, removed).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        assert_eq!(memory_vector_pointer_get(&rtxn, removed).unwrap(), None);
        assert_eq!(
            memory_vector_pointer_get(&rtxn, retained).unwrap(),
            Some(pointer),
        );
    }

    #[test]
    fn batch_preserves_requested_occurrences_and_groups_by_frame() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let first = MemoryId::pack(7, 12, 1);
        let second = MemoryId::pack(7, 13, 1);
        let absent = MemoryId::pack(7, 14, 1);
        let first_pointer = VectorPointer::new(2, 4096, 3, SealedUnder::Subject).unwrap();
        let second_pointer = VectorPointer::new(2, 4096, 1, SealedUnder::Subject).unwrap();
        let wtxn = db.begin_write().unwrap();
        memory_vector_pointer_put(&wtxn, first, first_pointer).unwrap();
        memory_vector_pointer_put(&wtxn, second, second_pointer).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let pointers =
            memory_vector_pointer_get_batch(&rtxn, &[first, absent, second, first]).unwrap();
        assert_eq!(
            pointers,
            vec![
                (first.raw(), first_pointer),
                (second.raw(), second_pointer),
                (first.raw(), first_pointer),
            ],
        );
        assert_eq!(
            group_by_frame(&pointers),
            vec![FrameFetch {
                segment: 2,
                frame_offset: 4096,
                rows: vec![(second.raw(), 1), (first.raw(), 3), (first.raw(), 3)],
            }],
        );
        assert!(memory_vector_pointer_get_batch(&rtxn, &[])
            .unwrap()
            .is_empty());
        assert!(memory_vector_pointer_get_batch(&rtxn, &[absent])
            .unwrap()
            .is_empty());
    }

    #[test]
    fn an_aborted_write_does_not_publish_a_pointer() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let memory_id = MemoryId::pack(7, 12, 1);
        let pointer = VectorPointer::new(2, 4096, 3, SealedUnder::Subject).unwrap();
        let wtxn = db.begin_write().unwrap();
        memory_vector_pointer_put(&wtxn, memory_id, pointer).unwrap();
        wtxn.abort().unwrap();

        let rtxn = db.begin_read().unwrap();
        assert_eq!(memory_vector_pointer_get(&rtxn, memory_id).unwrap(), None);
    }

    #[test]
    fn single_and_batch_reads_refuse_invalid_stored_pointers() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let memory_id = MemoryId::pack(7, 12, 1);
        let mut raw = VectorPointer::new(2, 4096, 3, SealedUnder::Subject)
            .unwrap()
            .to_bytes();
        raw[18] = 2;
        let wtxn = db.begin_write().unwrap();
        {
            let mut table = wtxn.open_table(MEMORY_VECTOR_POINTERS_TABLE).unwrap();
            table.insert(&memory_id.to_be_bytes(), &raw).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let single_error = memory_vector_pointer_get(&rtxn, memory_id).unwrap_err();
        let batch_error = memory_vector_pointer_get_batch(&rtxn, &[memory_id]).unwrap_err();
        for error in [single_error, batch_error] {
            assert!(matches!(
                error,
                VectorPointerOpError::InvalidPointer {
                    memory_id: id,
                    source: VectorPointerError::InvalidSealedUnder { tag: 2 },
                } if id == memory_id
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn encoded_width_matches_the_parts() {
        assert_eq!(VECTOR_POINTER_BYTES, 19);
        assert_eq!(
            VECTOR_POINTER_BYTES,
            size_of::<u64>()
                .saturating_add(size_of::<u64>())
                .saturating_add(size_of::<u16>())
                .saturating_add(size_of::<u8>())
        );
    }

    #[test]
    fn encoding_has_big_endian_fields() {
        let pointer = VectorPointer {
            segment: 0x0102_0304_0506_0708,
            frame_offset: 0x1112_1314_1516_1718,
            row_index: 0x0022,
            sealed_under: SealedUnder::Subject,
        };
        let raw = [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
            0x17, 0x18, 0x00, 0x22, 0x00,
        ];
        assert_eq!(pointer.to_bytes(), raw);
        assert_eq!(VectorPointer::from_bytes(raw), Ok(pointer));
    }

    #[test]
    fn encoding_round_trips_integer_boundaries() {
        let last_row = u16::try_from(FRAME_MAX_ROWS.saturating_sub(1)).unwrap();
        for segment in [0, 1, 255, 256, u64::MAX] {
            for frame_offset in [0, 1, 255, 256, u64::MAX] {
                for row_index in [0, 1, last_row] {
                    for sealed_under in [SealedUnder::Subject, SealedUnder::Space] {
                        let pointer =
                            VectorPointer::new(segment, frame_offset, row_index, sealed_under)
                                .unwrap();
                        assert_eq!(VectorPointer::from_bytes(pointer.to_bytes()), Ok(pointer));
                        assert_eq!(pointer.row_index(), row_index);
                    }
                }
            }
        }
    }

    #[test]
    fn construction_and_parsing_refuse_every_row_at_or_above_the_bound() {
        let bound = u16::try_from(FRAME_MAX_ROWS).unwrap();
        let last_row = bound.checked_sub(1).unwrap();
        for sealed_under in [SealedUnder::Subject, SealedUnder::Space] {
            let pointer = VectorPointer::new(7, 9, last_row, sealed_under).unwrap();
            assert_eq!(pointer.row_index(), last_row);
            assert_eq!(pointer.segment, 7);
            assert_eq!(pointer.frame_offset, 9);
            assert_eq!(pointer.sealed_under, sealed_under);
            assert_eq!(VectorPointer::from_bytes(pointer.to_bytes()), Ok(pointer));

            for index in bound..=u16::MAX {
                let refusal = VectorPointerError::RowIndexOutOfBounds {
                    index,
                    bound: FRAME_MAX_ROWS,
                };
                assert_eq!(VectorPointer::new(7, 9, index, sealed_under), Err(refusal),);
                let mut raw = pointer.to_bytes();
                raw[16..18].copy_from_slice(&index.to_be_bytes());
                assert_eq!(VectorPointer::from_bytes(raw), Err(refusal));
            }
        }
        assert_eq!(
            VectorPointerError::RowIndexOutOfBounds {
                index: bound,
                bound: FRAME_MAX_ROWS,
            }
            .to_string(),
            format!(
                "vector pointer row index {bound} must be below frame row bound {FRAME_MAX_ROWS}"
            ),
        );
    }

    #[test]
    fn byte_order_preserves_segment_and_offset_order() {
        let last_row = u16::try_from(FRAME_MAX_ROWS.saturating_sub(1)).unwrap();
        let ordered = [
            VectorPointer {
                segment: 0,
                frame_offset: 255,
                row_index: last_row,
                sealed_under: SealedUnder::Subject,
            },
            VectorPointer {
                segment: 0,
                frame_offset: 256,
                row_index: 0,
                sealed_under: SealedUnder::Space,
            },
            VectorPointer {
                segment: 0,
                frame_offset: u64::MAX,
                row_index: 1,
                sealed_under: SealedUnder::Subject,
            },
            VectorPointer {
                segment: 1,
                frame_offset: 0,
                row_index: 0,
                sealed_under: SealedUnder::Space,
            },
            VectorPointer {
                segment: 255,
                frame_offset: u64::MAX,
                row_index: last_row,
                sealed_under: SealedUnder::Subject,
            },
            VectorPointer {
                segment: 256,
                frame_offset: 0,
                row_index: 0,
                sealed_under: SealedUnder::Space,
            },
            VectorPointer {
                segment: u64::MAX,
                frame_offset: u64::MAX,
                row_index: 0,
                sealed_under: SealedUnder::Subject,
            },
        ];
        for left in ordered {
            for right in ordered {
                assert_eq!(
                    left.to_bytes().cmp(&right.to_bytes()),
                    (left.segment, left.frame_offset).cmp(&(right.segment, right.frame_offset))
                );
            }
        }
    }

    #[test]
    fn sealing_tag_is_last_and_cannot_reorder_frames() {
        let subject = VectorPointer {
            segment: 255,
            frame_offset: 255,
            row_index: u16::try_from(FRAME_MAX_ROWS.saturating_sub(1)).unwrap(),
            sealed_under: SealedUnder::Subject,
        };
        let space = VectorPointer {
            sealed_under: SealedUnder::Space,
            ..subject
        };
        let subject_bytes = subject.to_bytes();
        let space_bytes = space.to_bytes();
        assert_eq!(&subject_bytes[..18], &space_bytes[..18]);
        assert_eq!(subject_bytes[18], 0);
        assert_eq!(space_bytes[18], 1);
        assert_ne!(subject_bytes, space_bytes);
        assert_eq!(VectorPointer::from_bytes(subject_bytes), Ok(subject));
        assert_eq!(VectorPointer::from_bytes(space_bytes), Ok(space));

        for left in [subject, space] {
            for sealed_under in [SealedUnder::Subject, SealedUnder::Space] {
                for (segment, frame_offset) in [(255, 256), (256, 0)] {
                    let right = VectorPointer {
                        segment,
                        frame_offset,
                        row_index: 0,
                        sealed_under,
                    };
                    assert!(left.to_bytes() < right.to_bytes());
                    assert_eq!(
                        left.to_bytes().cmp(&right.to_bytes()),
                        (left.segment, left.frame_offset).cmp(&(right.segment, right.frame_offset))
                    );
                    assert_eq!(
                        right.to_bytes().cmp(&left.to_bytes()),
                        (right.segment, right.frame_offset).cmp(&(left.segment, left.frame_offset))
                    );
                }
            }
        }
    }

    #[test]
    fn unknown_sealing_tags_are_refused_with_the_offending_byte() {
        for tag in 2..=u8::MAX {
            let mut raw = [0; VECTOR_POINTER_BYTES];
            raw[18] = tag;
            assert_eq!(
                VectorPointer::from_bytes(raw),
                Err(VectorPointerError::InvalidSealedUnder { tag })
            );
        }
        assert_eq!(
            VectorPointerError::InvalidSealedUnder { tag: 255 }.to_string(),
            "invalid vector pointer sealing tag 255; expected 0 (subject) or 1 (space)"
        );
    }

    #[test]
    fn five_rows_in_two_frames_produce_two_sorted_fetches() {
        let pointers = [
            (
                50,
                VectorPointer {
                    segment: 4,
                    frame_offset: 800,
                    row_index: 9,
                    sealed_under: SealedUnder::Subject,
                },
            ),
            (
                20,
                VectorPointer {
                    segment: 4,
                    frame_offset: 100,
                    row_index: 3,
                    sealed_under: SealedUnder::Space,
                },
            ),
            (
                30,
                VectorPointer {
                    segment: 4,
                    frame_offset: 800,
                    row_index: 1,
                    sealed_under: SealedUnder::Subject,
                },
            ),
            (
                10,
                VectorPointer {
                    segment: 4,
                    frame_offset: 100,
                    row_index: 0,
                    sealed_under: SealedUnder::Space,
                },
            ),
            (
                40,
                VectorPointer {
                    segment: 4,
                    frame_offset: 800,
                    row_index: 4,
                    sealed_under: SealedUnder::Subject,
                },
            ),
        ];
        let groups = group_by_frame(&pointers);
        assert_eq!(groups.len(), 2);
        assert_eq!(
            groups,
            vec![
                FrameFetch {
                    segment: 4,
                    frame_offset: 100,
                    rows: vec![(10, 0), (20, 3)]
                },
                FrameFetch {
                    segment: 4,
                    frame_offset: 800,
                    rows: vec![(30, 1), (40, 4), (50, 9)]
                },
            ]
        );
    }

    #[test]
    fn shuffled_frames_are_ordered_by_segment_then_offset() {
        let pointers = [
            (
                4,
                VectorPointer {
                    segment: 256,
                    frame_offset: 0,
                    row_index: 0,
                    sealed_under: SealedUnder::Space,
                },
            ),
            (
                2,
                VectorPointer {
                    segment: 1,
                    frame_offset: 256,
                    row_index: 0,
                    sealed_under: SealedUnder::Subject,
                },
            ),
            (
                3,
                VectorPointer {
                    segment: 255,
                    frame_offset: 0,
                    row_index: 0,
                    sealed_under: SealedUnder::Space,
                },
            ),
            (
                1,
                VectorPointer {
                    segment: 1,
                    frame_offset: 255,
                    row_index: 0,
                    sealed_under: SealedUnder::Subject,
                },
            ),
        ];
        assert_eq!(
            group_by_frame(&pointers),
            vec![
                FrameFetch {
                    segment: 1,
                    frame_offset: 255,
                    rows: vec![(1, 0)]
                },
                FrameFetch {
                    segment: 1,
                    frame_offset: 256,
                    rows: vec![(2, 0)]
                },
                FrameFetch {
                    segment: 255,
                    frame_offset: 0,
                    rows: vec![(3, 0)]
                },
                FrameFetch {
                    segment: 256,
                    frame_offset: 0,
                    rows: vec![(4, 0)]
                },
            ]
        );
    }

    #[test]
    fn repeated_rows_are_retained_in_input_order() {
        let pointer = VectorPointer {
            segment: 3,
            frame_offset: 100,
            row_index: 7,
            sealed_under: SealedUnder::Subject,
        };
        assert_eq!(
            group_by_frame(&[(20, pointer), (10, pointer), (20, pointer)]),
            vec![FrameFetch {
                segment: 3,
                frame_offset: 100,
                rows: vec![(20, 7), (10, 7), (20, 7)],
            }]
        );
    }

    #[test]
    fn empty_input_has_no_fetches() {
        assert_eq!(group_by_frame(&[]), Vec::<FrameFetch>::new());
    }

    #[test]
    fn single_row_has_one_fetch_with_that_row() {
        let pointer = VectorPointer {
            segment: 8,
            frame_offset: 1234,
            row_index: 6,
            sealed_under: SealedUnder::Space,
        };
        assert_eq!(
            group_by_frame(&[(42, pointer)]),
            vec![FrameFetch {
                segment: 8,
                frame_offset: 1234,
                rows: vec![(42, 6)]
            }]
        );
    }
}
