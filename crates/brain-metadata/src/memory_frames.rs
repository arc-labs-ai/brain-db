//! Memory embeddings live only in their space's sealed vector frames.
//!
//! Rows written before frames have no pointers and their vectors are unreachable.
//! There is no backward compatibility; local stores must be rebuilt. Destroying a
//! subject key makes that subject's vectors unreadable. Frame bytes remain until compaction.

use brain_core::{MemoryId, VECTOR_DIM};
use brain_storage::frames::pipeline::{open_frame, FrameAppender, PipelineError};
use brain_storage::frames::segment::{SegmentError, VectorSegment};
use brain_storage::frames::writer::FrameKey;
use brain_storage::layout::SpacePaths;
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::memory_payload::MemoryPayloadError;
use crate::{FrameCrypto, FrameCryptoError, MetadataDb, RowScope, SealedUnder, VectorPointer};

/// Resolve one memory's frame using its owning row, for internal maintenance.
pub fn read_memory_frame(
    db: &MetadataDb,
    rtxn: &ReadTransaction,
    id: MemoryId,
) -> Result<Option<[f32; VECTOR_DIM]>, MemoryPayloadError> {
    let memories = rtxn.open_table(MEMORIES_TABLE).map_err(storage)?;
    let Some(row) = memories.get(id.to_be_bytes()).map_err(storage)? else {
        return Ok(None);
    };
    let row = row.value();
    let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    MemoryFrameReader::new(db, rtxn, scope).get_of_row(&row)
}

/// Resolve pointers and memory identities in one metadata snapshot, then open frames.
pub struct MemoryFrameReader<'a> {
    db: &'a MetadataDb,
    rtxn: &'a ReadTransaction,
    scope: RowScope,
}

impl<'a> MemoryFrameReader<'a> {
    #[must_use]
    pub const fn new(db: &'a MetadataDb, rtxn: &'a ReadTransaction, scope: RowScope) -> Self {
        Self { db, rtxn, scope }
    }

    /// A missing row or pointer has no vector. Reclamation cannot hide a live
    /// vector: an absent segment triggers one fresh row and pointer read. A fresh
    /// pointer to an absent segment reports `AbsentVectorSegment` corruption.
    /// A subject pointer never falls back to the space key.
    pub fn get(&self, id: MemoryId) -> Result<Option<[f32; VECTOR_DIM]>, MemoryPayloadError> {
        let memories = self.rtxn.open_table(MEMORIES_TABLE).map_err(storage)?;
        let Some(row) = memories.get(id.to_be_bytes()).map_err(storage)? else {
            return Ok(None);
        };
        let row = row.value();
        if row.namespace_id != self.scope.namespace_id
            || row.space_id_bytes != self.scope.space_id_bytes
        {
            return Ok(None);
        }
        self.get_of_row(&row)
    }

    /// Read using the owning row's scope, for a sweep spanning several spaces.
    /// An absent segment refreshes the owning row and pointer once; a fresh
    /// pointer to an absent segment is a reported fault, never a missing vector.
    pub fn get_of_row(
        &self,
        row: &MemoryMetadata,
    ) -> Result<Option<[f32; VECTOR_DIM]>, MemoryPayloadError> {
        let Some(pointer) =
            crate::memory_vector_pointer_get(self.rtxn, row.memory_id()).map_err(storage)?
        else {
            return Ok(None);
        };
        match self.read_at(row, pointer) {
            Err(MemoryPayloadError::AbsentVectorSegment { .. }) => {
                let fresh = self.db.read_txn().map_err(storage)?;
                let memories = fresh.open_table(MEMORIES_TABLE).map_err(storage)?;
                let Some(current) = memories
                    .get(row.memory_id().to_be_bytes())
                    .map_err(storage)?
                else {
                    return Ok(None);
                };
                let current = current.value();
                if current.namespace_id != row.namespace_id
                    || current.space_id_bytes != row.space_id_bytes
                {
                    return Ok(None);
                }
                let Some(pointer) =
                    crate::memory_vector_pointer_get(&fresh, row.memory_id()).map_err(storage)?
                else {
                    return Ok(None);
                };
                self.read_at(&current, pointer)
            }
            result => result,
        }
    }

    fn read_at(
        &self,
        row: &MemoryMetadata,
        pointer: VectorPointer,
    ) -> Result<Option<[f32; VECTOR_DIM]>, MemoryPayloadError> {
        match (pointer.sealed_under, row.subject()) {
            (SealedUnder::Subject, None) => return Err(MemoryPayloadError::SubjectUnnamed),
            (SealedUnder::Space, Some(_)) => return Err(MemoryPayloadError::VariantMismatch),
            _ => {}
        }
        let keys = self
            .db
            .subject_keys()
            .ok_or(MemoryPayloadError::Unreadable)?;
        let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
        let paths = paths(self.db, scope);
        let segment = VectorSegment::open_read_only(&paths, scope.space(), pointer.segment)
            .map_err(|error| match error {
                SegmentError::Io(ref io) if io.kind() == std::io::ErrorKind::NotFound => {
                    MemoryPayloadError::AbsentVectorSegment {
                        memory_id: row.memory_id(),
                        segment: pointer.segment,
                    }
                }
                error => storage(error),
            })?;
        let body = open_frame(
            &segment,
            &FrameCrypto::new(scope, keys),
            FrameKey {
                space: scope.space(),
                subject: row.subject(),
            },
            pointer.frame_offset,
            "memory_embedding",
        )
        .map_err(|error| match error {
            PipelineError::Segment(SegmentError::Io(ref io))
                if io.kind() == std::io::ErrorKind::NotFound =>
            {
                MemoryPayloadError::AbsentVectorSegment {
                    memory_id: row.memory_id(),
                    segment: pointer.segment,
                }
            }
            _ => MemoryPayloadError::Unreadable,
        })?;
        let rows = brain_storage::frames::decode_body(&body).map_err(storage)?;
        let Some(&(id, vector)) = rows.get(usize::from(pointer.row_index())) else {
            return Err(MemoryPayloadError::Unreadable);
        };
        if id != row.memory_id().raw() {
            return Err(MemoryPayloadError::Unreadable);
        }
        Ok(Some(vector))
    }
}

/// Append one memory's vector and publish its pointer in the caller's transaction.
///
/// The row must already exist in that transaction. Frame bytes and the tip are
/// synced before the pointer can commit. An aborted transaction can leave an orphan
/// frame; compaction reclaims it. Live batches use their grouped frame appender.
pub fn append_memory_frame(
    db: &MetadataDb,
    wtxn: &WriteTransaction,
    id: MemoryId,
    vector: &[f32; VECTOR_DIM],
) -> Result<(), MemoryPayloadError> {
    let memories = wtxn.open_table(MEMORIES_TABLE).map_err(storage)?;
    let row = memories
        .get(id.to_be_bytes())
        .map_err(storage)?
        .ok_or(MemoryPayloadError::NoRow)?
        .value();
    let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    // An erased row cannot be re-sealed under the space key.
    if let Some(pointer) = wtxn
        .open_table(crate::MEMORY_VECTOR_POINTERS_TABLE)
        .map_err(storage)?
        .get(id.to_be_bytes())
        .map_err(storage)?
    {
        let pointer = VectorPointer::from_bytes(pointer.value()).map_err(storage)?;
        if pointer.sealed_under == SealedUnder::Subject && row.subject().is_none() {
            return Err(MemoryPayloadError::SubjectUnnamed);
        }
    }
    let keys = db.subject_keys().ok_or(MemoryPayloadError::Unreadable)?;
    let crypto = FrameCrypto::new(scope, keys);
    let key = FrameKey {
        space: scope.space(),
        subject: row.subject(),
    };
    let mut appender = FrameAppender::open(paths(db, scope), scope.space(), "memory_embedding")
        .map_err(storage)?;
    let mut placements = appender
        .push(&crypto, key, id.raw(), *vector)
        .map_err(append_error)?;
    placements.extend(appender.flush(&crypto).map_err(append_error)?);
    let placement = placements.first().ok_or(MemoryPayloadError::Unreadable)?;
    let sealed_under = if key.subject.is_some() {
        SealedUnder::Subject
    } else {
        SealedUnder::Space
    };
    let pointer = VectorPointer::new(
        placement.segment,
        placement.frame_offset,
        placement.row_index,
        sealed_under,
    )
    .map_err(storage)?;
    crate::memory_vector_pointer_put(wtxn, id, pointer).map_err(storage)
}

fn paths(db: &MetadataDb, scope: RowScope) -> SpacePaths {
    SpacePaths::at(
        db.path().parent().expect("metadata has a directory"),
        scope.space(),
    )
}

fn storage(error: impl std::fmt::Display) -> MemoryPayloadError {
    MemoryPayloadError::Storage(error.to_string())
}

fn append_error(error: PipelineError) -> MemoryPayloadError {
    if let PipelineError::Seal { ref source, .. } = error {
        match source.downcast_ref::<FrameCryptoError>() {
            Some(FrameCryptoError::NoSubjectKey) => return MemoryPayloadError::NoSubjectKey,
            Some(FrameCryptoError::NoSpaceKey) => return MemoryPayloadError::NoSpaceKey,
            _ => {}
        }
    }
    storage(error)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use brain_core::{MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
    use redb::TableHandle;

    use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use crate::tables::memory::MemorySubject;

    use super::*;

    fn seed(db: &MetadataDb, with_vector: bool) -> MemoryId {
        let id = MemoryId::pack(0, 1, 0);
        let row = MemoryMetadata::new_active(
            id,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            SessionId::DEFAULT,
            id.slot(),
            id.version(),
            Some(MemorySubject::new(FIXTURE_SUBJECT).unwrap()),
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            4,
            1,
        );
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), row)
            .unwrap();
        if with_vector {
            let vector = std::array::from_fn(|lane| lane as f32 * 0.125);
            append_memory_frame(db, &wtxn, id, &vector).unwrap();
        }
        wtxn.commit().unwrap();
        id
    }

    #[test]
    fn vector_survives_write_read_and_reopen_without_a_by_id_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.redb");
        let db = MetadataDb::open(&path)
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let id = seed(&db, true);
        let expected = std::array::from_fn(|lane| lane as f32 * 0.125);
        {
            let rtxn = db.read_txn().unwrap();
            assert_eq!(read_memory_frame(&db, &rtxn, id).unwrap(), Some(expected));
            assert!(rtxn
                .list_tables()
                .unwrap()
                .all(|table| table.name() != "memory_vectors"));
        }
        drop(db);
        let db = MetadataDb::open(path)
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let rtxn = db.read_txn().unwrap();
        assert_eq!(read_memory_frame(&db, &rtxn, id).unwrap(), Some(expected));
    }

    #[test]
    fn a_memory_without_a_pointer_has_no_vector() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let id = seed(&db, false);
        assert_eq!(
            read_memory_frame(&db, &db.read_txn().unwrap(), id).unwrap(),
            None
        );
    }

    #[test]
    fn destroying_the_key_leaves_frame_bytes_but_no_openable_vector() {
        let dir = tempfile::tempdir().unwrap();
        let mut db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let id = seed(&db, true);
        let rtxn = db.read_txn().unwrap();
        let pointer = crate::memory_vector_pointer_get(&rtxn, id)
            .unwrap()
            .unwrap();
        let path = paths(&db, RowScope::new(NamespaceId::SYSTEM, SpaceId::default()))
            .vector_segment(pointer.segment);
        let bytes = std::fs::read(&path).unwrap();
        assert!(read_memory_frame(&db, &rtxn, id).unwrap().is_some());
        drop(rtxn);

        let mut keys = fixture_entity_keys();
        assert!(keys.destroy_subject(FIXTURE_SUBJECT));
        db.set_entity_keys(Arc::new(keys));
        let rtxn = db.read_txn().unwrap();
        assert!(read_memory_frame(&db, &rtxn, id).is_err());
        assert_eq!(std::fs::read(path).unwrap(), bytes);
        drop(rtxn);

        let wtxn = db.write_txn().unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
            row.subject_bytes = None;
            memories.insert(id.to_be_bytes(), row).unwrap();
        }
        assert_eq!(
            append_memory_frame(&db, &wtxn, id, &[1.0; VECTOR_DIM]),
            Err(MemoryPayloadError::SubjectUnnamed),
        );
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert!(read_memory_frame(&db, &rtxn, id).is_err());
    }
}
