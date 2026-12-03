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

/// A rebuild may reuse a graph vector only after a verified binding fails to read.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum RebuildFrameError {
    /// The pointer decoded, its sealing variant matched the row's subject or space, and the matching payload key is held. The frame read failed, so the rebuild may keep the last graph vector.
    #[error("vector read failed with a verified binding: {0}")]
    VerifiedBinding(#[source] MemoryPayloadError),
    /// The pointer, binding, or key could not be confirmed, including on refresh errors or at the relocation limit. The rebuild counts the row and never carries its vector.
    #[error("vector read failed with an unverified binding: {0}")]
    UnverifiedBinding(#[source] MemoryPayloadError),
}

impl RebuildFrameError {
    fn error(&self) -> &MemoryPayloadError {
        match self {
            Self::VerifiedBinding(error) | Self::UnverifiedBinding(error) => error,
        }
    }

    fn into_error(self) -> MemoryPayloadError {
        match self {
            Self::VerifiedBinding(error) | Self::UnverifiedBinding(error) => error,
        }
    }
}

impl From<MemoryPayloadError> for RebuildFrameError {
    fn from(error: MemoryPayloadError) -> Self {
        Self::UnverifiedBinding(error)
    }
}

/// Maximum replacement reads after the initial vector read misses its segment.
pub const VECTOR_RELOCATION_RETRIES: usize = 2;

#[cfg(test)]
thread_local! {
    static BEFORE_POINT_POINTER_REFRESH: std::cell::RefCell<Option<Box<dyn FnMut(u64)>>> = const { std::cell::RefCell::new(None) };
}

impl<'a> MemoryFrameReader<'a> {
    #[must_use]
    pub const fn new(db: &'a MetadataDb, rtxn: &'a ReadTransaction, scope: RowScope) -> Self {
        Self { db, rtxn, scope }
    }

    /// A missing row or pointer has no vector. A subject pointer never falls
    /// back to the space key.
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
    /// After a missing segment, a fresh snapshot must show a different segment
    /// before the read can retry. A still-referenced absent segment is corruption.
    pub fn get_of_row(
        &self,
        row: &MemoryMetadata,
    ) -> Result<Option<[f32; VECTOR_DIM]>, MemoryPayloadError> {
        self.read_for_rebuild(row)
            .map_err(RebuildFrameError::into_error)
    }

    /// Read the row's vector and report whether a read failure permits reuse.
    pub fn read_for_rebuild(
        &self,
        row: &MemoryMetadata,
    ) -> Result<Option<[f32; VECTOR_DIM]>, RebuildFrameError> {
        let id = row.memory_id();
        let Some(mut pointer) = crate::memory_vector_pointer_get(self.rtxn, id).map_err(storage)?
        else {
            return Ok(None);
        };
        let mut checked_subject = row.subject();
        let mut result = self.read_at(row, pointer);
        for attempt in 0..=VECTOR_RELOCATION_RETRIES {
            let Err(error) = &result else {
                return result;
            };
            let &MemoryPayloadError::AbsentVectorSegment { segment, .. } = error.error() else {
                return result;
            };
            #[cfg(test)]
            BEFORE_POINT_POINTER_REFRESH.with(|hook| {
                let callback = hook.borrow_mut().take();
                if let Some(mut callback) = callback {
                    callback(segment);
                    *hook.borrow_mut() = Some(callback);
                }
            });
            let fresh = self.db.read_txn().map_err(storage)?;
            let memories = fresh.open_table(MEMORIES_TABLE).map_err(storage)?;
            let Some(current) = memories.get(id.to_be_bytes()).map_err(storage)? else {
                return Ok(None);
            };
            let current = current.value();
            if current.namespace_id != row.namespace_id
                || current.space_id_bytes != row.space_id_bytes
            {
                return Ok(None);
            }
            let Some(replacement) =
                crate::memory_vector_pointer_get(&fresh, id).map_err(storage)?
            else {
                return Ok(None);
            };
            if replacement.segment == segment {
                // A same-segment refresh can only reuse the binding the failed read checked.
                if replacement != pointer
                    || current.subject() != checked_subject
                    || !self
                        .db
                        .subject_keys()
                        .is_some_and(|keys| key_held(keys, checked_subject))
                {
                    return result.map_err(|error| error.into_error().into());
                }
                return result;
            }
            if attempt == VECTOR_RELOCATION_RETRIES {
                return Err(MemoryPayloadError::VectorRelocationLimit { memory_id: id }.into());
            }
            pointer = replacement;
            checked_subject = current.subject();
            result = self.read_at(&current, pointer);
        }
        unreachable!("the final relocation check returns");
    }

    fn read_at(
        &self,
        row: &MemoryMetadata,
        pointer: VectorPointer,
    ) -> Result<Option<[f32; VECTOR_DIM]>, RebuildFrameError> {
        let subject = row.subject();
        match (pointer.sealed_under, subject) {
            (SealedUnder::Subject, None) => return Err(MemoryPayloadError::SubjectUnnamed.into()),
            (SealedUnder::Space, Some(_)) => return Err(MemoryPayloadError::VariantMismatch.into()),
            _ => {}
        }
        let keys = self
            .db
            .subject_keys()
            .ok_or(MemoryPayloadError::Unreadable)?;
        self.read_frame(row, pointer, keys).map_err(|error| {
            if key_held(keys, subject) {
                RebuildFrameError::VerifiedBinding(error)
            } else {
                RebuildFrameError::UnverifiedBinding(error)
            }
        })
    }

    fn read_frame(
        &self,
        row: &MemoryMetadata,
        pointer: VectorPointer,
        keys: &dyn crate::SubjectDataKeys,
    ) -> Result<Option<[f32; VECTOR_DIM]>, MemoryPayloadError> {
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
    let row = {
        let memories = wtxn.open_table(MEMORIES_TABLE).map_err(storage)?;
        let row = memories
            .get(id.to_be_bytes())
            .map_err(storage)?
            .ok_or(MemoryPayloadError::NoRow)?
            .value();
        row
    };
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

fn key_held(keys: &dyn crate::SubjectDataKeys, subject: Option<brain_core::SubjectId>) -> bool {
    match subject {
        Some(subject) => keys.holds_subject(subject),
        None => keys.holds_space_payload_key(),
    }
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
    fn point_read_reports_vector_relocation_limit() {
        use std::cell::Cell;
        use std::rc::Rc;

        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(
            MetadataDb::open(dir.path().join("metadata.redb"))
                .unwrap()
                .with_entity_keys(Arc::new(fixture_entity_keys())),
        );
        let id = seed(&db, true);
        let rtxn = db.read_txn().unwrap();
        let initial = crate::memory_vector_pointer_get(&rtxn, id)
            .unwrap()
            .unwrap();
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        assert!(VectorSegment::retire(&paths(&db, scope), scope.space(), initial.segment).unwrap());

        let misses = Rc::new(Cell::new(0));
        let hook_misses = Rc::clone(&misses);
        let hook_db = Arc::clone(&db);
        BEFORE_POINT_POINTER_REFRESH.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move |segment| {
                let count = hook_misses.get();
                assert_eq!(segment, initial.segment + count);
                let replacement = VectorPointer::new(
                    segment + 1,
                    initial.frame_offset,
                    initial.row_index(),
                    initial.sealed_under,
                )
                .unwrap();
                let txn = hook_db.write_txn().unwrap();
                crate::memory_vector_pointer_put(&txn, id, replacement).unwrap();
                txn.commit().unwrap();
                hook_misses.set(count + 1);
            }));
        });
        let reader = MemoryFrameReader::new(&db, &rtxn, scope);
        let result = reader.get(id);
        assert_eq!(misses.replace(0), 3);
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
        let rebuild = reader.read_for_rebuild(&row);
        BEFORE_POINT_POINTER_REFRESH.with(|hook| {
            *hook.borrow_mut() = None;
        });

        assert_eq!(
            result,
            Err(MemoryPayloadError::VectorRelocationLimit { memory_id: id })
        );
        assert_eq!(
            rebuild,
            Err(RebuildFrameError::UnverifiedBinding(
                MemoryPayloadError::VectorRelocationLimit { memory_id: id }
            ))
        );
        assert_eq!(misses.get(), 3);
    }

    #[test]
    fn point_read_rebuild_refuses_an_unreadable_relocation_refresh() {
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(
            MetadataDb::open(dir.path().join("metadata.redb"))
                .unwrap()
                .with_entity_keys(Arc::new(fixture_entity_keys())),
        );
        let id = seed(&db, true);
        let rtxn = db.read_txn().unwrap();
        let pointer = crate::memory_vector_pointer_get(&rtxn, id)
            .unwrap()
            .unwrap();
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        assert!(VectorSegment::retire(&paths(&db, scope), scope.space(), pointer.segment).unwrap());

        let hook_db = Arc::clone(&db);
        BEFORE_POINT_POINTER_REFRESH.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move |_| {
                let mut invalid_pointer = pointer.to_bytes();
                invalid_pointer[18] = u8::MAX;
                let txn = hook_db.write_txn().unwrap();
                txn.open_table(crate::MEMORY_VECTOR_POINTERS_TABLE)
                    .unwrap()
                    .insert(id.to_be_bytes(), invalid_pointer)
                    .unwrap();
                txn.commit().unwrap();
            }));
        });
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
        let result = MemoryFrameReader::new(&db, &rtxn, scope).read_for_rebuild(&row);
        BEFORE_POINT_POINTER_REFRESH.with(|hook| {
            *hook.borrow_mut() = None;
        });
        assert!(matches!(
            result,
            Err(RebuildFrameError::UnverifiedBinding(
                MemoryPayloadError::Storage(_)
            ))
        ));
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
