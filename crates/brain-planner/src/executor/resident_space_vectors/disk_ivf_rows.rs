//! The rerank-row port of a disk IVF probe over one generation's records and
//! frame snapshot.
//!
//! A candidate's row is located through the vector pointer the snapshot holds
//! for it. A row read takes two extents in the same batch: the frame's head,
//! which carries the wrapped frame key, and the row's sealed record. Opening
//! authenticates the record at that pointer under the row's key, with the frame
//! index the held segment's offset index gives. Frame heads are read per probe;
//! nothing here caches them across recalls.

use std::cell::RefCell;
use std::num::NonZeroUsize;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_metadata::memory_frames::GenerationFrameReader;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::{
    memory_vector_pointer_get, MemoryPayloadError, RowScope, SubjectDataKeys, VectorPointerOpError,
};
use brain_storage::frames::{row_record_offset, FRAME_HEAD_BYTES, ROW_RECORD_BYTES};
use brain_storage::page_source::{Extent, PageSourceError};
use redb::{ReadTransaction, ReadableTable};

use super::{owns_memory, SpaceVectorSnapshot};
use crate::executor::{RerankRows, RowRead, RowRefused};

/// Why a snapshot row could not be located or opened.
#[derive(Debug, thiserror::Error)]
pub enum RowOpenError {
    #[error(transparent)]
    Pointer(#[from] VectorPointerOpError),
    #[error("memory table: {0}")]
    Table(#[from] redb::TableError),
    #[error("memory storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("row extent: {0}")]
    Extent(#[from] PageSourceError),
    #[error("row record offset of frame {frame_offset} row {row_index} overflows")]
    RecordOffset { frame_offset: u64, row_index: u16 },
    #[error("memory {memory:?} has no row in the snapshot")]
    MissingMemory { memory: MemoryId },
    #[error("memory {memory:?} is outside the snapshot's scope or stored under the wrong ID")]
    ForeignMemory { memory: MemoryId },
    #[error("row read holds {actual} bytes, expected a frame head and a record ({expected})")]
    ReadLength { expected: usize, actual: usize },
    #[error("cannot open the row of memory {memory:?}: {source}")]
    Payload {
        memory: MemoryId,
        #[source]
        source: MemoryPayloadError,
    },
}

impl From<RowOpenError> for RowRefused {
    fn from(error: RowOpenError) -> Self {
        Self::Storage(Box::new(error))
    }
}

/// Bytes one row read returns: the frame head followed by the row record.
pub const ROW_READ_BYTES: usize = FRAME_HEAD_BYTES + ROW_RECORD_BYTES;

/// Locates and opens rerank rows on the probe's planning snapshot.
pub struct SnapshotRerankRows<'s, 'a, 'h> {
    txn: &'s ReadTransaction,
    scope: RowScope,
    keys: &'s dyn SubjectDataKeys,
    frames: RefCell<&'s mut GenerationFrameReader<'a, 'h>>,
}

impl<'s, 'a, 'h> SpaceVectorSnapshot<'s, 'a, 'h> {
    pub fn rerank_rows(&mut self) -> SnapshotRerankRows<'_, 'a, 'h> {
        SnapshotRerankRows {
            txn: self.txn,
            scope: self.scope,
            keys: self.keys,
            frames: RefCell::new(self.memory_frames),
        }
    }
}

impl SnapshotRerankRows<'_, '_, '_> {
    fn locate_row(&self, memory: MemoryId) -> Result<Option<RowRead>, RowOpenError> {
        if memory.namespace() != self.scope.namespace() {
            return Ok(None);
        }
        let Some(pointer) = memory_vector_pointer_get(self.txn, memory)? else {
            return Ok(None);
        };
        let row_index = pointer.row_index();
        let record_offset = row_record_offset(pointer.frame_offset, row_index).ok_or(
            RowOpenError::RecordOffset {
                frame_offset: pointer.frame_offset,
                row_index,
            },
        )?;
        let head = Extent::new(pointer.frame_offset, nonzero(FRAME_HEAD_BYTES))?;
        let record = Extent::new(record_offset, nonzero(ROW_RECORD_BYTES))?;
        Ok(Some(RowRead::new(memory, pointer, head, record)))
    }

    fn open_row(
        &self,
        read: &RowRead,
        page: &[u8],
        out: &mut [f32; VECTOR_DIM],
    ) -> Result<(), RowOpenError> {
        let memory = read.memory();
        let (Some((head, record)), true) = (
            page.split_first_chunk::<FRAME_HEAD_BYTES>(),
            page.len() == ROW_READ_BYTES,
        ) else {
            return Err(RowOpenError::ReadLength {
                expected: ROW_READ_BYTES,
                actual: page.len(),
            });
        };
        let table = self.txn.open_table(MEMORIES_TABLE)?;
        let row = table
            .get(memory.to_be_bytes())?
            .ok_or(RowOpenError::MissingMemory { memory })?
            .value();
        if !owns_memory(self.scope, memory, &row) {
            return Err(RowOpenError::ForeignMemory { memory });
        }
        let mut record: [u8; ROW_RECORD_BYTES] = record
            .try_into()
            .expect("the length check sizes the record");
        *out = self
            .frames
            .borrow_mut()
            .open_read_row(&row, self.keys, head, &mut record)
            .map_err(|source| RowOpenError::Payload { memory, source })?;
        Ok(())
    }
}

impl RerankRows for SnapshotRerankRows<'_, '_, '_> {
    fn locate(&self, memory: MemoryId) -> Result<Option<RowRead>, RowRefused> {
        Ok(self.locate_row(memory)?)
    }

    fn open(
        &self,
        read: &RowRead,
        page: &[u8],
        out: &mut [f32; VECTOR_DIM],
    ) -> Result<(), RowRefused> {
        Ok(self.open_row(read, page, out)?)
    }
}

fn nonzero(bytes: usize) -> NonZeroUsize {
    NonZeroUsize::new(bytes).expect("frame heads and row records have a positive size")
}
