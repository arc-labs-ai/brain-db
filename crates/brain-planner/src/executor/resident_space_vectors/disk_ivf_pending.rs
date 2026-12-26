//! The pending IVF port over one generation's records and frame snapshot.

use std::cell::RefCell;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_metadata::memory_frames::GenerationFrameReader;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::memory_ivf_pending::{
    PendingIndexError, PendingPosition, PendingReader,
};
use brain_metadata::{
    memory_vector_pointer_get, MemoryPayloadError, RowScope, SealedUnder, SubjectDataKeys,
    SubjectKeyState, VectorPointerOpError,
};
use redb::{ReadTransaction, ReadableTable};

use super::disk_ivf::KeyDomain;
use super::disk_ivf_tail::{
    EncodeWatermark, PendingBatch, PendingRows, PendingVectorRow, PointerPosition,
};
use super::{owns_memory, SpaceVectorSnapshot};

#[derive(Debug, thiserror::Error)]
pub enum SnapshotPendingError {
    #[error(transparent)]
    Index(#[from] PendingIndexError),
    #[error(transparent)]
    Pointer(#[from] VectorPointerOpError),
    #[error("cannot read the pending vector for memory {memory:?}: {source}")]
    Payload {
        memory: MemoryId,
        #[source]
        source: MemoryPayloadError,
    },
    #[error("memory table: {0}")]
    Table(#[from] redb::TableError),
    #[error("memory storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("pending memory {memory:?} has no memory row")]
    MissingMemory { memory: MemoryId },
    #[error(
        "pending memory {memory:?} is outside the snapshot's scope or stored under the wrong ID"
    )]
    ForeignMemory { memory: MemoryId },
    #[error("pending memory {memory:?} has no vector")]
    MissingVector { memory: MemoryId },
    #[error("pending position differs from the vector pointer for memory {memory:?}")]
    PositionMismatch { memory: MemoryId },
    #[error("vector sealing and subject disagree for pending memory {memory:?}")]
    SealingDomainMismatch { memory: MemoryId },
}

pub struct SnapshotPendingRows<'s, 'a, 'h> {
    txn: &'s ReadTransaction,
    scope: RowScope,
    keys: &'s dyn SubjectDataKeys,
    frames: RefCell<&'s mut GenerationFrameReader<'a, 'h>>,
}

impl<'s, 'a, 'h> SpaceVectorSnapshot<'s, 'a, 'h> {
    pub fn pending_rows(&mut self) -> SnapshotPendingRows<'_, 'a, 'h> {
        SnapshotPendingRows {
            txn: self.txn,
            scope: self.scope,
            keys: self.keys,
            frames: RefCell::new(self.memory_frames),
        }
    }
}

impl SnapshotPendingRows<'_, '_, '_> {
    fn memory(
        &self,
        table: &impl ReadableTable<[u8; 16], MemoryMetadata>,
        memory: MemoryId,
    ) -> Result<MemoryMetadata, SnapshotPendingError> {
        let row = table
            .get(memory.to_be_bytes())?
            .ok_or(SnapshotPendingError::MissingMemory { memory })?
            .value();
        if !owns_memory(self.scope, memory, &row) {
            return Err(SnapshotPendingError::ForeignMemory { memory });
        }
        Ok(row)
    }
}

impl PendingRows for SnapshotPendingRows<'_, '_, '_> {
    type Error = SnapshotPendingError;

    fn pending(
        &self,
        manifest_sequence: u64,
        after: EncodeWatermark,
        limit: usize,
    ) -> Result<PendingBatch, Self::Error> {
        let after = match after {
            EncodeWatermark::NothingEncoded => None,
            EncodeWatermark::After(position) => Some(PendingPosition::from(position.components())),
        };
        let reader = PendingReader::open(self.txn)?;
        let page = reader.pending(manifest_sequence, after, limit)?;
        let table = self.txn.open_table(MEMORIES_TABLE)?;
        let mut rows = Vec::with_capacity(page.rows().len());
        for entry in page.rows() {
            let memory = entry.memory();
            let pointer = memory_vector_pointer_get(self.txn, memory)?
                .ok_or(SnapshotPendingError::MissingVector { memory })?;
            let position = PointerPosition::from(pointer);
            if PendingPosition::from(position.components()) != entry.position() {
                return Err(SnapshotPendingError::PositionMismatch { memory });
            }
            let row = self.memory(&table, memory)?;
            let domain = match (pointer.sealed_under, row.subject()) {
                (SealedUnder::Subject, Some(subject)) => KeyDomain::Subject(subject),
                (SealedUnder::Space, None) => KeyDomain::Space,
                _ => return Err(SnapshotPendingError::SealingDomainMismatch { memory }),
            };
            rows.push(PendingVectorRow::new(memory, domain, position));
        }
        Ok(PendingBatch::new(rows, page.rows_left()))
    }

    fn read_vectors(
        &self,
        rows: &[PendingVectorRow],
    ) -> Result<Vec<[f32; VECTOR_DIM]>, Self::Error> {
        let table = self.txn.open_table(MEMORIES_TABLE)?;
        let mut frames = self.frames.borrow_mut();
        rows.iter()
            .map(|row| {
                let memory = row.memory();
                let metadata = self.memory(&table, memory)?;
                frames
                    .read(&metadata, self.keys)
                    .map_err(|source| SnapshotPendingError::Payload { memory, source })?
                    .ok_or(SnapshotPendingError::MissingVector { memory })
            })
            .collect()
    }

    fn read_exact_vectors(
        &self,
        rows: &[PendingVectorRow],
    ) -> Result<Vec<Option<[f32; VECTOR_DIM]>>, Self::Error> {
        let table = self.txn.open_table(MEMORIES_TABLE)?;
        let mut frames = self.frames.borrow_mut();
        rows.iter()
            .map(|row| {
                let memory = row.memory();
                let metadata = self.memory(&table, memory)?;
                let erased = || {
                    metadata.subject().is_some_and(|subject| {
                        self.keys.subject_key_state(subject) == SubjectKeyState::Erased
                    })
                };
                if erased() {
                    return Ok(None);
                }
                match frames.read(&metadata, self.keys) {
                    Ok(Some(vector)) => Ok(Some(vector)),
                    Ok(None) => Err(SnapshotPendingError::MissingVector { memory }),
                    Err(MemoryPayloadError::NoSubjectKey) if erased() => Ok(None),
                    Err(source) => Err(SnapshotPendingError::Payload { memory, source }),
                }
            })
            .collect()
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use std::num::NonZeroUsize;

    use brain_index::rabitq::{RabitqQuery, RerankSet, Rotation};
    use brain_metadata::tables::memory_ivf_list::{commit_placements, PlacementCommit};

    use super::*;
    use crate::executor::resident_space_vectors::disk_ivf_fixture::{bits, bound, fixture_view};
    use crate::executor::resident_space_vectors::fixture::{axis, id, Generation, Memory, ALICE};
    use crate::executor::resident_space_vectors::DiskIvfTails;
    use crate::executor::VectorBudget;

    #[test]
    fn the_snapshot_adapter_lists_pending_rows_with_their_key_domains_and_reads_their_vectors() {
        let generation = Generation::new(1);
        let subject = Memory {
            subject: Some(ALICE),
            ..Memory::new(4, axis(0))
        };
        let space = Memory::new(1, axis(1));
        let placed = Memory::new(2, axis(2));
        let same_frame = Memory::new(3, axis(3));
        generation.add(&[subject]);
        generation.add(&[space, placed, same_frame]);

        let wtxn = generation.db.write_txn().unwrap();
        let mut commit = PlacementCommit::new(1);
        commit.place(id(placed.slot), 0);
        commit_placements(&wtxn, &commit).unwrap();
        wtxn.commit().unwrap();

        generation.snapshot(|snapshot| {
            let pending = snapshot.pending_rows();
            let batch = pending
                .pending(1, EncodeWatermark::NothingEncoded, 3)
                .unwrap();
            assert_eq!(batch.rows_left(), 0);
            assert_eq!(
                batch
                    .rows()
                    .iter()
                    .map(|row| (row.memory(), row.domain()))
                    .collect::<Vec<_>>(),
                [
                    (id(subject.slot), KeyDomain::Subject(ALICE)),
                    (id(space.slot), KeyDomain::Space),
                    (id(same_frame.slot), KeyDomain::Space)
                ]
            );
            assert!(batch
                .rows()
                .windows(2)
                .all(|rows| rows[0].position() < rows[1].position()));
            let after = EncodeWatermark::After(batch.rows()[0].position());
            let page = pending.pending(1, after, 1).unwrap();
            assert_eq!(page.rows(), &batch.rows()[1..2]);
            assert_eq!(page.rows_left(), 1);
            assert_eq!(
                pending.read_vectors(batch.rows()).unwrap(),
                [axis(0), axis(1), axis(3)]
            );
            assert_eq!(snapshot.memory_frames.decodes(), 2);
        });
    }

    #[test]
    fn a_tail_rebuild_over_the_snapshot_adapter_encodes_exactly_the_unplaced_rows() {
        let generation = Generation::new(1);
        let placed = Memory::new(1, axis(0));
        let first_tail = Memory {
            subject: Some(ALICE),
            ..Memory::new(4, axis(1))
        };
        let last_tail = Memory::new(3, axis(2));
        let backlog = Memory::new(2, axis(3));
        generation.add(&[placed]);
        generation.add(&[first_tail]);
        generation.add(&[last_tail, backlog]);

        let sequence = 1;
        let wtxn = generation.db.write_txn().unwrap();
        let mut commit = PlacementCommit::new(sequence);
        commit.place(id(placed.slot), 0);
        commit_placements(&wtxn, &commit).unwrap();
        wtxn.commit().unwrap();

        let (view, _) = fixture_view(sequence, &[id(placed.slot)]);
        // Two full vectors leave room for the two tail codes and their per-entry metadata.
        let budget = VectorBudget::new((2 * size_of::<[f32; VECTOR_DIM]>()) as u64);
        generation.snapshot(|snapshot| {
            let last_pointer = memory_vector_pointer_get(snapshot.txn, id(last_tail.slot))
                .unwrap()
                .unwrap();
            let pending = snapshot.pending_rows();
            let tails =
                DiskIvfTails::rebuild(&view, &pending, budget.as_ref(), bound(2), bits()).unwrap();
            assert_eq!(tails.len(), 2);
            assert_eq!(
                tails.watermark(),
                EncodeWatermark::After(last_pointer.into())
            );
            assert_eq!(tails.backlog_rows(&pending).unwrap(), 1);

            let rotation = Rotation::from_seed(view.rotation_seed());
            let query = RabitqQuery::new(&axis(1), &rotation).unwrap();
            let mut rerank = RerankSet::new(NonZeroUsize::new(tails.len()).unwrap());
            assert_eq!(
                tails
                    .score(
                        &view,
                        &rotation,
                        &query,
                        &[0, 1],
                        |_| true,
                        |bounds, memory| {
                            rerank.push(bounds, memory);
                        }
                    )
                    .unwrap(),
                tails.len()
            );
            let mut keys: Vec<_> = rerank
                .finish()
                .into_iter()
                .map(|(memory, _)| memory)
                .collect();
            keys.sort_unstable();
            assert_eq!(keys, [id(last_tail.slot), id(first_tail.slot)]);
        });
    }
}
