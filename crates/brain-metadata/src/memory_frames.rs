//! Memory embeddings live only in their space's sealed vector frames.
//!
//! Destroying a subject key makes that subject's vectors unreadable.
//! Frame bytes remain until compaction.

use brain_core::{MemoryId, NamespaceId, SpaceId, VECTOR_DIM};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use brain_storage::frames::pipeline::{
    open_frame, open_frame_with_context, open_read_row, FrameAppender, PipelineError, Placement,
};
use brain_storage::frames::segment::{SegmentError, SegmentReadContext, VectorSegment};
use brain_storage::frames::writer::FrameKey;
use brain_storage::frames::{HandleScan, FRAME_HEAD_BYTES, ROW_RECORD_BYTES};
use brain_storage::layout::SpacePaths;
use brain_storage::PinnedSpaceGeneration;
use redb::{ReadTransaction, ReadableTable, WriteTransaction};
use zeroize::Zeroize;

use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::memory_payload::MemoryPayloadError;
use crate::{FrameCrypto, FrameCryptoError, MetadataDb, RowScope, SealedUnder, VectorPointer};

/// The frame class memory embeddings are sealed under.
const MEMORY_CLASS: &str = "memory_embedding";

/// Open a referenced frame from the held exact-generation directory. The
/// caller owns the matching transaction and live scoped key source. No row,
/// database path or missing frame can select another physical store.
pub fn read_generation_memory_frame(
    generation: &PinnedSpaceGeneration,
    rtxn: &ReadTransaction,
    namespace: NamespaceId,
    row: &MemoryMetadata,
    keys: &dyn crate::SubjectDataKeys,
) -> Result<Option<[f32; VECTOR_DIM]>, MemoryPayloadError> {
    let scope = RowScope::new(namespace, generation.identity().space());
    if row.namespace_id != scope.namespace_id
        || row.space_id_bytes != scope.space_id_bytes
        || row.memory_id().namespace() != namespace
    {
        return Err(MemoryPayloadError::NoRow);
    }
    let Some(pointer) = crate::memory_vector_pointer_get(rtxn, row.memory_id()).map_err(storage)?
    else {
        return Ok(None);
    };
    match (pointer.sealed_under, row.subject()) {
        (SealedUnder::Subject, None) => return Err(MemoryPayloadError::SubjectUnnamed),
        (SealedUnder::Space, Some(_)) => return Err(MemoryPayloadError::VariantMismatch),
        _ => {}
    }
    if !key_held(keys, row.subject()) {
        return Err(if row.subject().is_some() {
            MemoryPayloadError::NoSubjectKey
        } else {
            MemoryPayloadError::NoSpaceKey
        });
    }
    let paths = generation.frame_paths().map_err(storage)?;
    let segment =
        VectorSegment::open_read_only(&paths, scope.space(), pointer.segment).map_err(|error| {
            match error {
                SegmentError::Io(ref io) if io.kind() == std::io::ErrorKind::NotFound => {
                    MemoryPayloadError::AbsentVectorSegment {
                        memory_id: row.memory_id(),
                        segment: pointer.segment,
                    }
                }
                error => storage(error),
            }
        })?;
    let crypto = FrameCrypto::new(scope, keys);
    let key = FrameKey {
        space: scope.space(),
        subject: row.subject(),
    };
    let body = open_frame(
        &segment,
        &crypto,
        key,
        pointer.frame_offset,
        "memory_embedding",
    )
    .map_err(|error| match &error {
        PipelineError::Open { source, .. } => match source.downcast_ref::<FrameCryptoError>() {
            Some(FrameCryptoError::NoSubjectKey) => MemoryPayloadError::NoSubjectKey,
            Some(FrameCryptoError::NoSpaceKey) => MemoryPayloadError::NoSpaceKey,
            _ => MemoryPayloadError::Unreadable,
        },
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

/// An owned decoded embedding, wiped when released.
pub struct DecodedMemoryVector(Box<[f32; VECTOR_DIM]>);

impl DecodedMemoryVector {
    pub fn new(vector: &[f32; VECTOR_DIM]) -> Self {
        Self(Box::new(*vector))
    }

    pub fn as_slice(&self) -> &[f32] {
        self.0.as_slice()
    }
}

impl Drop for DecodedMemoryVector {
    fn drop(&mut self) {
        self.0.as_mut().zeroize();
    }
}

type DecodedRows = Vec<(u128, [f32; VECTOR_DIM])>;

const DECODED_ROW_BYTES: usize = std::mem::size_of::<(u128, [f32; VECTOR_DIM])>();

fn wipe_rows(rows: &mut DecodedRows) {
    for (id, vector) in rows.iter_mut() {
        id.zeroize();
        vector.zeroize();
    }
    rows.clear();
}

/// One RECALL's reads of a generation's memory frames over held segment handles.
///
/// The caller owns the lock on the handles and the read snapshot; this reader
/// borrows both. Decoded frames are retained up to `cache_budget_bytes`; a new
/// frame past the budget evicts (and wipes) the frames decoded longest ago, so a
/// read that walks the generation in write order decodes each frame once
/// whatever its size, and retained plaintext never exceeds the budget. A frame
/// larger than the whole budget is decoded for the row asked and not retained.
/// Cached decoded frames are wiped when the reader drops. The row's key is checked
/// on every read against the keys passed for that row's subject, so a destroyed key refuses even a frame already decoded.
pub struct GenerationFrameReader<'a, 'h> {
    scan: &'a mut HandleScan<'h>,
    rtxn: &'a ReadTransaction,
    scope: RowScope,
    cache: HashMap<(u64, u64), DecodedRows>,
    /// Retained frames, decoded longest ago first.
    decoded_order: VecDeque<(u64, u64)>,
    cache_budget_bytes: usize,
    cached_bytes: usize,
    decodes: u64,
    decode_time: Duration,
    hits: u64,
}

impl<'a, 'h> GenerationFrameReader<'a, 'h> {
    #[must_use]
    pub fn new(
        scan: &'a mut HandleScan<'h>,
        rtxn: &'a ReadTransaction,
        scope: RowScope,
        cache_budget_bytes: usize,
    ) -> Self {
        Self {
            scan,
            rtxn,
            scope,
            cache: HashMap::new(),
            decoded_order: VecDeque::new(),
            cache_budget_bytes,
            cached_bytes: 0,
            decodes: 0,
            decode_time: Duration::ZERO,
            hits: 0,
        }
    }

    /// Frames authenticated and decoded so far, counting a frame read again
    /// after the budget refused to keep it.
    #[must_use]
    pub const fn decodes(&self) -> u64 {
        self.decodes
    }

    /// Time spent reading, authenticating and decoding the [`Self::decodes`] frames.
    #[must_use]
    pub const fn decode_time(&self) -> Duration {
        self.decode_time
    }

    /// Reads served from an already decoded frame.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Bytes of decoded rows currently retained.
    #[must_use]
    pub const fn cached_bytes(&self) -> usize {
        self.cached_bytes
    }

    /// The row's vector, refusing exactly as [`read_generation_memory_frame`].
    pub fn read(
        &mut self,
        row: &MemoryMetadata,
        keys: &dyn crate::SubjectDataKeys,
    ) -> Result<Option<[f32; VECTOR_DIM]>, MemoryPayloadError> {
        let scope = self.scope;
        if row.namespace_id != scope.namespace_id
            || row.space_id_bytes != scope.space_id_bytes
            || row.memory_id().namespace().raw() != scope.namespace_id
        {
            return Err(MemoryPayloadError::NoRow);
        }
        let Some(pointer) =
            crate::memory_vector_pointer_get(self.rtxn, row.memory_id()).map_err(storage)?
        else {
            return Ok(None);
        };
        match (pointer.sealed_under, row.subject()) {
            (SealedUnder::Subject, None) => return Err(MemoryPayloadError::SubjectUnnamed),
            (SealedUnder::Space, Some(_)) => return Err(MemoryPayloadError::VariantMismatch),
            _ => {}
        }
        if !key_held(keys, row.subject()) {
            return Err(if row.subject().is_some() {
                MemoryPayloadError::NoSubjectKey
            } else {
                MemoryPayloadError::NoSpaceKey
            });
        }
        let cache_key = (pointer.segment, pointer.frame_offset);
        let index = usize::from(pointer.row_index());
        if let Some(rows) = self.cache.get(&cache_key) {
            self.hits += 1;
            return pick_row(rows, index, row);
        }
        let mut rows = self.decode(row, keys, pointer.segment, pointer.frame_offset)?;
        let picked = pick_row(&rows, index, row);
        let bytes = rows.len().saturating_mul(DECODED_ROW_BYTES);
        if bytes > self.cache_budget_bytes {
            wipe_rows(&mut rows);
            return picked;
        }
        while self.cached_bytes.saturating_add(bytes) > self.cache_budget_bytes {
            let Some(oldest) = self.decoded_order.pop_front() else {
                break;
            };
            if let Some(mut evicted) = self.cache.remove(&oldest) {
                self.cached_bytes = self
                    .cached_bytes
                    .saturating_sub(evicted.len().saturating_mul(DECODED_ROW_BYTES));
                wipe_rows(&mut evicted);
            }
        }
        self.cached_bytes += bytes;
        self.cache.insert(cache_key, rows);
        self.decoded_order.push_back(cache_key);
        picked
    }

    fn decode(
        &mut self,
        row: &MemoryMetadata,
        keys: &dyn crate::SubjectDataKeys,
        segment: u64,
        frame_offset: u64,
    ) -> Result<DecodedRows, MemoryPayloadError> {
        let started = Instant::now();
        let crypto = FrameCrypto::new(self.scope, keys);
        let key = FrameKey {
            space: self.scope.space(),
            subject: row.subject(),
        };
        let mut body = self
            .scan
            .open_frame(&crypto, key, segment, frame_offset, MEMORY_CLASS)
            .map_err(|error| frame_payload_error(&error, row.memory_id(), segment))?;
        self.decodes += 1;
        let decoded = brain_storage::frames::decode_body(&body);
        body.zeroize();
        self.decode_time = self.decode_time.saturating_add(started.elapsed());
        decoded.map_err(storage)
    }
}

impl GenerationFrameReader<'_, '_> {
    /// The row's vector from its frame head and row record, which the caller
    /// read at the row's pointer in this reader's snapshot. Refuses exactly
    /// as [`Self::read`] for scope, sealing and keys; the bytes must
    /// authenticate at the pointer this snapshot holds for the row, and the
    /// frame index comes from the held segment's offset index without I/O.
    /// `record` is opened in place and wiped before returning.
    pub fn open_read_row(
        &mut self,
        row: &MemoryMetadata,
        keys: &dyn crate::SubjectDataKeys,
        head: &[u8; FRAME_HEAD_BYTES],
        record: &mut [u8; ROW_RECORD_BYTES],
    ) -> Result<[f32; VECTOR_DIM], MemoryPayloadError> {
        let opened = self.open_read_row_in_place(row, keys, head, record);
        record.zeroize();
        opened
    }

    fn open_read_row_in_place(
        &mut self,
        row: &MemoryMetadata,
        keys: &dyn crate::SubjectDataKeys,
        head: &[u8; FRAME_HEAD_BYTES],
        record: &mut [u8; ROW_RECORD_BYTES],
    ) -> Result<[f32; VECTOR_DIM], MemoryPayloadError> {
        let scope = self.scope;
        if row.namespace_id != scope.namespace_id
            || row.space_id_bytes != scope.space_id_bytes
            || row.memory_id().namespace().raw() != scope.namespace_id
        {
            return Err(MemoryPayloadError::NoRow);
        }
        let pointer = crate::memory_vector_pointer_get(self.rtxn, row.memory_id())
            .map_err(storage)?
            .ok_or(MemoryPayloadError::Unreadable)?;
        match (pointer.sealed_under, row.subject()) {
            (SealedUnder::Subject, None) => return Err(MemoryPayloadError::SubjectUnnamed),
            (SealedUnder::Space, Some(_)) => return Err(MemoryPayloadError::VariantMismatch),
            _ => {}
        }
        if !key_held(keys, row.subject()) {
            return Err(if row.subject().is_some() {
                MemoryPayloadError::NoSubjectKey
            } else {
                MemoryPayloadError::NoSpaceKey
            });
        }
        let crypto = FrameCrypto::new(scope, keys);
        let key = FrameKey {
            space: scope.space(),
            subject: row.subject(),
        };
        let segment = self.scan.segment(pointer.segment).map_err(|error| {
            frame_payload_error(&error.into(), row.memory_id(), pointer.segment)
        })?;
        let mut out = [0.0; VECTOR_DIM];
        open_read_row(
            segment,
            &crypto,
            key,
            (pointer.frame_offset, pointer.row_index()),
            MEMORY_CLASS,
            row.memory_id().raw(),
            (head, record),
            &mut out,
        )
        .map_err(|error| frame_payload_error(&error, row.memory_id(), pointer.segment))?;
        Ok(out)
    }
}

/// A frame read's refusal in payload terms: a missing key, an absent
/// segment, or an unreadable frame.
fn frame_payload_error(
    error: &PipelineError,
    memory_id: MemoryId,
    segment: u64,
) -> MemoryPayloadError {
    match error {
        PipelineError::Open { source, .. } => match source.downcast_ref::<FrameCryptoError>() {
            Some(FrameCryptoError::NoSubjectKey) => MemoryPayloadError::NoSubjectKey,
            Some(FrameCryptoError::NoSpaceKey) => MemoryPayloadError::NoSpaceKey,
            _ => MemoryPayloadError::Unreadable,
        },
        PipelineError::Segment(SegmentError::Io(io))
            if io.kind() == std::io::ErrorKind::NotFound =>
        {
            MemoryPayloadError::AbsentVectorSegment { memory_id, segment }
        }
        _ => MemoryPayloadError::Unreadable,
    }
}

impl Drop for GenerationFrameReader<'_, '_> {
    fn drop(&mut self) {
        for rows in self.cache.values_mut() {
            wipe_rows(rows);
        }
    }
}

fn pick_row(
    rows: &DecodedRows,
    index: usize,
    row: &MemoryMetadata,
) -> Result<Option<[f32; VECTOR_DIM]>, MemoryPayloadError> {
    match rows.get(index) {
        Some(&(id, vector)) if id == row.memory_id().raw() => Ok(Some(vector)),
        _ => Err(MemoryPayloadError::Unreadable),
    }
}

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

/// One metadata snapshot's bounded, authenticated rebuild reads.
/// The segment index contains only offsets; every row resolves its own current
/// key and crypto scope. All index state is dropped with this scan reader.
pub struct RebuildFrameReader<'a> {
    db: &'a MetadataDb,
    rtxn: &'a ReadTransaction,
    context: SegmentReadContext,
}

impl<'a> RebuildFrameReader<'a> {
    #[must_use]
    pub const fn new(
        db: &'a MetadataDb,
        rtxn: &'a ReadTransaction,
        index_budget_bytes: usize,
    ) -> Self {
        Self {
            db,
            rtxn,
            context: SegmentReadContext::new(index_budget_bytes),
        }
    }

    /// Read under the owning row's namespace, space and optional subject.
    pub fn read_for_rebuild(
        &mut self,
        row: &MemoryMetadata,
    ) -> Result<Option<[f32; VECTOR_DIM]>, RebuildFrameError> {
        MemoryFrameReader::new(
            self.db,
            self.rtxn,
            RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
        )
        .read_for_rebuild_core(row, Some(&mut self.context))
    }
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
type PointPointerRefreshHook = Box<dyn FnMut(u64)>;

#[cfg(test)]
thread_local! {
    static BEFORE_POINT_POINTER_REFRESH: std::cell::RefCell<Option<PointPointerRefreshHook>> =
        const { std::cell::RefCell::new(None) };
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
        self.read_for_rebuild_core(row, None)
    }

    fn read_for_rebuild_core(
        &self,
        row: &MemoryMetadata,
        mut context: Option<&mut SegmentReadContext>,
    ) -> Result<Option<[f32; VECTOR_DIM]>, RebuildFrameError> {
        let id = row.memory_id();
        let Some(mut pointer) = crate::memory_vector_pointer_get(self.rtxn, id).map_err(storage)?
        else {
            return Ok(None);
        };
        let mut checked_subject = row.subject();
        let mut result = self.read_at(row, pointer, context.as_deref_mut());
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
                        .subject_keys(RowScope::from_bytes(
                            current.namespace_id,
                            current.space_id_bytes,
                        ))
                        .is_some_and(|keys| key_held(&*keys, checked_subject))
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
            result = self.read_at(&current, pointer, context.as_deref_mut());
        }
        unreachable!("the final relocation check returns");
    }

    fn read_at(
        &self,
        row: &MemoryMetadata,
        pointer: VectorPointer,
        context: Option<&mut SegmentReadContext>,
    ) -> Result<Option<[f32; VECTOR_DIM]>, RebuildFrameError> {
        let subject = row.subject();
        match (pointer.sealed_under, subject) {
            (SealedUnder::Subject, None) => return Err(MemoryPayloadError::SubjectUnnamed.into()),
            (SealedUnder::Space, Some(_)) => return Err(MemoryPayloadError::VariantMismatch.into()),
            _ => {}
        }
        let keys = self
            .db
            .subject_keys(RowScope::from_bytes(row.namespace_id, row.space_id_bytes))
            .ok_or(MemoryPayloadError::Unreadable)?;
        self.read_frame(row, pointer, &*keys, context)
            .map_err(|error| {
                if key_held(&*keys, subject) {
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
        context: Option<&mut SegmentReadContext>,
    ) -> Result<Option<[f32; VECTOR_DIM]>, MemoryPayloadError> {
        let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
        let paths = paths(self.db, scope);
        let key = FrameKey {
            space: scope.space(),
            subject: row.subject(),
        };
        let crypto = FrameCrypto::new(scope, keys);
        let segment_error = |error| match error {
            SegmentError::Io(ref io) if io.kind() == std::io::ErrorKind::NotFound => {
                MemoryPayloadError::AbsentVectorSegment {
                    memory_id: row.memory_id(),
                    segment: pointer.segment,
                }
            }
            error => storage(error),
        };
        let body = if let Some(context) = context {
            open_frame_with_context(
                context,
                &paths,
                &crypto,
                key,
                pointer.segment,
                pointer.frame_offset,
                "memory_embedding",
            )
            .map_err(|error| match error {
                PipelineError::Segment(
                    SegmentError::OffsetBeforeFrames { .. } | SegmentError::NotFrameBoundary { .. },
                ) => MemoryPayloadError::Unreadable,
                PipelineError::Segment(error) => segment_error(error),
                _ => MemoryPayloadError::Unreadable,
            })
        } else {
            let segment = VectorSegment::open_read_only(&paths, scope.space(), pointer.segment)
                .map_err(segment_error)?;
            open_frame(
                &segment,
                &crypto,
                key,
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
            })
        }?;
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
    let row = frame_row_in_write(wtxn, id)?;
    let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    let keys = db.subject_keys(scope);
    append_memory_frame_row(
        wtxn,
        paths(db, scope),
        scope,
        keys.as_deref().map(|keys| keys as _),
        &row,
        id,
        vector,
    )
}

/// Append through an already held physical location and explicit scoped keys.
/// The transaction owner publishes the pointer together with its scoped row.
pub fn append_memory_frame_at(
    wtxn: &WriteTransaction,
    paths: &SpacePaths,
    scope: RowScope,
    keys: &dyn crate::SubjectDataKeys,
    id: MemoryId,
    vector: &[f32; VECTOR_DIM],
) -> Result<(), MemoryPayloadError> {
    let row = frame_row_in_write(wtxn, id)?;
    if row.memory_id() != id
        || id.namespace().raw() != scope.namespace_id
        || row.namespace_id != scope.namespace_id
        || row.space_id_bytes != scope.space_id_bytes
    {
        return Err(MemoryPayloadError::NoRow);
    }
    append_memory_frame_row(wtxn, paths.clone(), scope, Some(keys), &row, id, vector)
}

fn frame_row_in_write(
    wtxn: &WriteTransaction,
    id: MemoryId,
) -> Result<MemoryMetadata, MemoryPayloadError> {
    let row = {
        let memories = wtxn.open_table(MEMORIES_TABLE).map_err(storage)?;
        let row = memories
            .get(id.to_be_bytes())
            .map_err(storage)?
            .ok_or(MemoryPayloadError::NoRow)?
            .value();
        row
    };
    Ok(row)
}

fn append_memory_frame_row(
    wtxn: &WriteTransaction,
    paths: SpacePaths,
    scope: RowScope,
    keys: Option<&dyn crate::SubjectDataKeys>,
    row: &MemoryMetadata,
    id: MemoryId,
    vector: &[f32; VECTOR_DIM],
) -> Result<(), MemoryPayloadError> {
    let key = sealing_key(wtxn, scope, row, id)?;
    let keys = keys.ok_or(MemoryPayloadError::Unreadable)?;
    MemoryFrameSink::new(paths, scope.space()).append_keyed(wtxn, scope, keys, &[(id, key, vector)])
}

/// The key `row`'s vector is sealed under. An erased row cannot be re-sealed
/// under the space key.
fn sealing_key(
    wtxn: &WriteTransaction,
    scope: RowScope,
    row: &MemoryMetadata,
    id: MemoryId,
) -> Result<FrameKey, MemoryPayloadError> {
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
    Ok(FrameKey {
        space: scope.space(),
        subject: row.subject(),
    })
}

/// One space's memory-embedding appender, opened on its first append and held
/// until the sink drops, so an append costs the frames it writes and not the
/// size of the segment it extends.
///
/// Every append first checks that the space's published tip is still the one
/// the held appender left: a tip another appender published reopens it, and a
/// failed append drops it, so the next append resumes from the published tip.
pub struct MemoryFrameSink {
    paths: SpacePaths,
    space: SpaceId,
    appender: Mutex<Option<FrameAppender>>,
}

impl MemoryFrameSink {
    /// The sink of `space`'s frames under `paths`.
    #[must_use]
    pub fn new(paths: SpacePaths, space: SpaceId) -> Self {
        Self {
            paths,
            space,
            appender: Mutex::new(None),
        }
    }

    /// The space directory the sink appends under.
    #[must_use]
    pub fn paths(&self) -> &SpacePaths {
        &self.paths
    }

    /// Seal the vectors of memories whose rows are in `wtxn` and put each
    /// memory's pointer in `wtxn`. Every frame and the tip are synced before
    /// this returns; an aborted transaction leaves orphan frames that
    /// compaction reclaims. A memory outside `scope` is refused with nothing
    /// appended.
    pub fn append(
        &self,
        wtxn: &WriteTransaction,
        scope: RowScope,
        keys: &dyn crate::SubjectDataKeys,
        vectors: &[(MemoryId, &[f32; VECTOR_DIM])],
    ) -> Result<(), MemoryPayloadError> {
        let mut keyed = Vec::with_capacity(vectors.len());
        for &(id, vector) in vectors {
            let row = frame_row_in_write(wtxn, id)?;
            if row.memory_id() != id
                || id.namespace().raw() != scope.namespace_id
                || row.namespace_id != scope.namespace_id
                || row.space_id_bytes != scope.space_id_bytes
            {
                return Err(MemoryPayloadError::NoRow);
            }
            keyed.push((id, sealing_key(wtxn, scope, &row, id)?, vector));
        }
        self.append_keyed(wtxn, scope, keys, &keyed)
    }

    fn append_keyed(
        &self,
        wtxn: &WriteTransaction,
        scope: RowScope,
        keys: &dyn crate::SubjectDataKeys,
        vectors: &[(MemoryId, FrameKey, &[f32; VECTOR_DIM])],
    ) -> Result<(), MemoryPayloadError> {
        if vectors.is_empty() {
            return Ok(());
        }
        let crypto = FrameCrypto::new(scope, keys);
        let placements = {
            let mut held = self.appender.lock();
            let sealed = self.seal(&mut held, &crypto, vectors);
            if sealed.is_err() {
                *held = None;
            }
            sealed?
        };
        let mut by_memory: HashMap<u128, VecDeque<Placement>> =
            HashMap::with_capacity(placements.len());
        for placement in placements {
            by_memory
                .entry(placement.row_id)
                .or_default()
                .push_back(placement);
        }
        for (id, key, _) in vectors {
            let placement = by_memory
                .get_mut(&id.raw())
                .and_then(VecDeque::pop_front)
                .ok_or(MemoryPayloadError::Unreadable)?;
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
            crate::memory_vector_pointer_put(wtxn, *id, pointer).map_err(storage)?;
        }
        Ok(())
    }

    /// Push every vector through the held appender, reopened when absent or
    /// when another appender moved the tip, and flush.
    fn seal(
        &self,
        held: &mut Option<FrameAppender>,
        crypto: &FrameCrypto<'_>,
        vectors: &[(MemoryId, FrameKey, &[f32; VECTOR_DIM])],
    ) -> Result<Vec<Placement>, MemoryPayloadError> {
        let current = match held.as_ref() {
            Some(appender) => appender.holds_published_tip().map_err(storage)?,
            None => false,
        };
        if !current {
            *held = None;
            *held = Some(
                FrameAppender::open(self.paths.clone(), self.space, MEMORY_CLASS)
                    .map_err(storage)?,
            );
        }
        let appender = held.as_mut().ok_or(MemoryPayloadError::Unreadable)?;
        let mut placements = Vec::with_capacity(vectors.len());
        for (id, key, vector) in vectors {
            placements.extend(
                appender
                    .push(crypto, *key, id.raw(), **vector)
                    .map_err(append_error)?,
            );
        }
        placements.extend(appender.flush(crypto).map_err(append_error)?);
        Ok(placements)
    }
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
            SessionId::NONE,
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

    fn scan_seed(
        db: &MetadataDb,
        slot: u64,
        namespace: NamespaceId,
        space: SpaceId,
        subject: brain_core::SubjectId,
    ) -> (MemoryMetadata, [f32; VECTOR_DIM]) {
        let id = MemoryId::pack(0, slot, 0);
        let row = MemoryMetadata::new_active(
            id,
            namespace,
            space,
            SessionId::NONE,
            id.slot(),
            id.version(),
            Some(MemorySubject::new(subject).unwrap()),
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            4,
            1,
        );
        let vector = [slot as f32; VECTOR_DIM];
        let txn = db.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), &row)
            .unwrap();
        append_memory_frame(db, &txn, id, &vector).unwrap();
        txn.commit().unwrap();
        (row, vector)
    }

    fn scan_change_time(file: &std::fs::File) {
        let modified = file.metadata().unwrap().modified().unwrap();
        file.set_times(
            std::fs::FileTimes::new().set_modified(modified + std::time::Duration::from_secs(1)),
        )
        .unwrap();
    }

    #[test]
    fn scan_reader_alternates_row_scopes_and_subjects_under_tiny_and_full_budgets() {
        let dir = tempfile::tempdir().unwrap();
        let keys = Arc::new(crate::tables::entity_mention::MintingFixtureKeys::new());
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(keys.clone());
        let other_subject = brain_core::SubjectId::from_bytes([0x44; 16]);
        let rows = [
            scan_seed(
                &db,
                1,
                NamespaceId::SYSTEM,
                SpaceId::default(),
                FIXTURE_SUBJECT,
            ),
            scan_seed(
                &db,
                2,
                NamespaceId::from(1),
                SpaceId::default(),
                other_subject,
            ),
            scan_seed(
                &db,
                3,
                NamespaceId::SYSTEM,
                SpaceId(uuid::Uuid::from_bytes([7; 16])),
                FIXTURE_SUBJECT,
            ),
        ];
        let txn = db.read_txn().unwrap();
        for budget in [0, 7, 64 * 1024] {
            let mut reader = RebuildFrameReader::new(&db, &txn, budget);
            for index in [0, 1, 0, 2, 1, 2] {
                let (row, vector) = &rows[index];
                assert_eq!(reader.read_for_rebuild(row).unwrap(), Some(*vector));
                assert_eq!(
                    MemoryFrameReader::new(
                        &db,
                        &txn,
                        RowScope::from_bytes(row.namespace_id, row.space_id_bytes)
                    )
                    .read_for_rebuild(row)
                    .unwrap(),
                    Some(*vector)
                );
            }
        }
        let mut reader = RebuildFrameReader::new(&db, &txn, 64 * 1024);
        assert_eq!(
            reader.read_for_rebuild(&rows[0].0).unwrap(),
            Some(rows[0].1)
        );
        assert!(keys.destroy_subject(FIXTURE_SUBJECT));
        assert!(matches!(
            reader.read_for_rebuild(&rows[0].0),
            Err(RebuildFrameError::UnverifiedBinding(_))
        ));
        assert_eq!(
            reader.read_for_rebuild(&rows[1].0).unwrap(),
            Some(rows[1].1)
        );
    }

    #[test]
    fn scan_reader_never_caches_plaintext_and_new_scan_sees_corruption() {
        use std::io::{Seek, SeekFrom, Write};
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let (row, vector) = scan_seed(
            &db,
            1,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            FIXTURE_SUBJECT,
        );
        let txn = db.read_txn().unwrap();
        let pointer = crate::memory_vector_pointer_get(&txn, row.memory_id())
            .unwrap()
            .unwrap();
        let mut reader = RebuildFrameReader::new(&db, &txn, 64 * 1024);
        assert_eq!(reader.read_for_rebuild(&row).unwrap(), Some(vector));
        let path = paths(&db, RowScope::new(NamespaceId::SYSTEM, SpaceId::default()))
            .vector_segment(pointer.segment);
        let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        file.seek(SeekFrom::Start(pointer.frame_offset)).unwrap();
        file.write_all(&[0xA5; brain_storage::frames::FRAME_NONCE_BYTES])
            .unwrap();
        scan_change_time(&file);
        assert!(matches!(
            reader.read_for_rebuild(&row),
            Err(RebuildFrameError::VerifiedBinding(_))
        ));
        drop(reader);
        assert!(matches!(
            RebuildFrameReader::new(&db, &txn, 64 * 1024).read_for_rebuild(&row),
            Err(RebuildFrameError::VerifiedBinding(_))
        ));
    }

    #[test]
    fn scan_reader_revalidates_torn_and_same_length_corrupt_headers() {
        use std::io::{Seek, SeekFrom, Write};
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let (first, _) = scan_seed(
            &db,
            1,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            FIXTURE_SUBJECT,
        );
        let (second, vector) = scan_seed(
            &db,
            2,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            FIXTURE_SUBJECT,
        );
        let txn = db.read_txn().unwrap();
        let initial = crate::memory_vector_pointer_get(&txn, first.memory_id())
            .unwrap()
            .unwrap();
        let path = paths(&db, RowScope::new(NamespaceId::SYSTEM, SpaceId::default()))
            .vector_segment(initial.segment);
        let bytes = std::fs::read(&path).unwrap();
        let mut reader = RebuildFrameReader::new(&db, &txn, 64 * 1024);
        assert_eq!(reader.read_for_rebuild(&second).unwrap(), Some(vector));
        let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(
            initial.frame_offset + brain_storage::frames::FRAME_NONCE_BYTES as u64,
        ))
        .unwrap();
        file.write_all(&u32::MAX.to_le_bytes()).unwrap();
        scan_change_time(&file);
        assert_eq!(file.metadata().unwrap().len(), bytes.len() as u64);
        let damaged = reader.read_for_rebuild(&second);
        assert!(matches!(
            &damaged,
            Err(RebuildFrameError::VerifiedBinding(_))
        ));
        assert_eq!(
            damaged,
            MemoryFrameReader::new(
                &db,
                &txn,
                RowScope::new(NamespaceId::SYSTEM, SpaceId::default())
            )
            .read_for_rebuild(&second)
        );
        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(&bytes).unwrap();
        scan_change_time(&file);
        assert_eq!(reader.read_for_rebuild(&second).unwrap(), Some(vector));
        file.seek(SeekFrom::End(0)).unwrap();
        file.write_all(&[0]).unwrap();
        scan_change_time(&file);
        assert!(matches!(
            reader.read_for_rebuild(&first),
            Err(RebuildFrameError::VerifiedBinding(_))
        ));
    }

    #[test]
    fn scan_reader_replaced_same_length_segment_is_fresh_in_this_and_next_scan() {
        use brain_storage::frames::pipeline::{FrameBinding, FrameSealer};
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let (row, vector) = scan_seed(
            &db,
            1,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            FIXTURE_SUBJECT,
        );
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let txn = db.read_txn().unwrap();
        let pointer = crate::memory_vector_pointer_get(&txn, row.memory_id())
            .unwrap()
            .unwrap();
        let current = paths(&db, scope).vector_segment(pointer.segment);
        let mut reader = RebuildFrameReader::new(&db, &txn, 64 * 1024);
        assert_eq!(reader.read_for_rebuild(&row).unwrap(), Some(vector));
        let next_vector = [8.0; VECTOR_DIM];
        let body =
            brain_storage::frames::encode_body(&[(row.memory_id().raw(), next_vector)]).unwrap();
        let held = db.subject_keys(scope).unwrap();
        let crypto = FrameCrypto::new(scope, &*held);
        let (nonce, sealed) = crypto
            .seal(
                FrameKey {
                    space: scope.space(),
                    subject: row.subject(),
                },
                FrameBinding {
                    segment: pointer.segment,
                    frame_index: 0,
                    class: "memory_embedding",
                },
                &body,
            )
            .unwrap();
        let replacement_paths = SpacePaths::at(dir.path().join("replacement"), scope.space());
        let mut replacement =
            VectorSegment::open(&replacement_paths, scope.space(), pointer.segment).unwrap();
        assert_eq!(
            replacement.append_sealed(&nonce, &sealed).unwrap(),
            pointer.frame_offset
        );
        drop(replacement);
        let replacement_path = replacement_paths.vector_segment(pointer.segment);
        assert_eq!(
            std::fs::metadata(&replacement_path).unwrap().len(),
            std::fs::metadata(&current).unwrap().len()
        );
        std::fs::rename(replacement_path, current).unwrap();
        assert_eq!(reader.read_for_rebuild(&row).unwrap(), Some(next_vector));
        drop(reader);
        assert_eq!(
            RebuildFrameReader::new(&db, &txn, 64 * 1024)
                .read_for_rebuild(&row)
                .unwrap(),
            Some(next_vector)
        );
    }

    #[test]
    fn scan_reader_warm_index_never_upgrades_unverified_sealing_variant() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let (first, vector) = scan_seed(
            &db,
            1,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            FIXTURE_SUBJECT,
        );
        let (second, _) = scan_seed(
            &db,
            2,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            FIXTURE_SUBJECT,
        );
        let txn = db.read_txn().unwrap();
        let pointer = crate::memory_vector_pointer_get(&txn, second.memory_id())
            .unwrap()
            .unwrap();
        drop(txn);
        let write = db.write_txn().unwrap();
        let wrong = VectorPointer::new(
            pointer.segment,
            pointer.frame_offset,
            pointer.row_index(),
            SealedUnder::Space,
        )
        .unwrap();
        crate::memory_vector_pointer_put(&write, second.memory_id(), wrong).unwrap();
        write.commit().unwrap();
        let txn = db.read_txn().unwrap();
        let mut reader = RebuildFrameReader::new(&db, &txn, 64 * 1024);
        assert_eq!(reader.read_for_rebuild(&first).unwrap(), Some(vector));
        assert_eq!(
            reader.read_for_rebuild(&second),
            Err(RebuildFrameError::UnverifiedBinding(
                MemoryPayloadError::VariantMismatch
            ))
        );
    }

    #[test]
    fn scan_reader_missing_cached_segment_uses_fresh_relocated_pointer() {
        use brain_storage::frames::pipeline::{FrameBinding, FrameSealer};
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let (row, vector) = scan_seed(
            &db,
            1,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            FIXTURE_SUBJECT,
        );
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let txn = db.read_txn().unwrap();
        let old = crate::memory_vector_pointer_get(&txn, row.memory_id())
            .unwrap()
            .unwrap();
        let mut reader = RebuildFrameReader::new(&db, &txn, 64 * 1024);
        assert_eq!(reader.read_for_rebuild(&row).unwrap(), Some(vector));
        let next_vector = [9.0; VECTOR_DIM];
        let body =
            brain_storage::frames::encode_body(&[(row.memory_id().raw(), next_vector)]).unwrap();
        let next_sequence = old.segment + 1;
        let held = db.subject_keys(scope).unwrap();
        let crypto = FrameCrypto::new(scope, &*held);
        let (nonce, sealed) = crypto
            .seal(
                FrameKey {
                    space: scope.space(),
                    subject: row.subject(),
                },
                FrameBinding {
                    segment: next_sequence,
                    frame_index: 0,
                    class: "memory_embedding",
                },
                &body,
            )
            .unwrap();
        let mut segment =
            VectorSegment::open(&paths(&db, scope), scope.space(), next_sequence).unwrap();
        let offset = segment.append_sealed(&nonce, &sealed).unwrap();
        drop(segment);
        let replacement = VectorPointer::new(next_sequence, offset, 0, old.sealed_under).unwrap();
        let write = db.write_txn().unwrap();
        crate::memory_vector_pointer_put(&write, row.memory_id(), replacement).unwrap();
        write.commit().unwrap();
        assert!(VectorSegment::retire(&paths(&db, scope), scope.space(), old.segment).unwrap());
        assert_eq!(reader.read_for_rebuild(&row).unwrap(), Some(next_vector));
        drop(reader);
        assert_eq!(
            RebuildFrameReader::new(&db, &txn, 64 * 1024)
                .read_for_rebuild(&row)
                .unwrap(),
            Some(next_vector)
        );
    }

    type ReaderFixture = (
        tempfile::TempDir,
        MetadataDb,
        Arc<crate::tables::entity_mention::MintingFixtureKeys>,
        Vec<(MemoryMetadata, [f32; VECTOR_DIM])>,
    );

    fn reader_fixture(rows: usize, per_frame: usize) -> ReaderFixture {
        let dir = tempfile::tempdir().unwrap();
        let keys = Arc::new(crate::tables::entity_mention::MintingFixtureKeys::new());
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(keys.clone());
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let held = db.subject_keys(scope).unwrap();
        let crypto = FrameCrypto::new(scope, &*held);
        let key = FrameKey {
            space: scope.space(),
            subject: Some(FIXTURE_SUBJECT),
        };
        let mut appender =
            FrameAppender::open(paths(&db, scope), scope.space(), MEMORY_CLASS).unwrap();
        let txn = db.write_txn().unwrap();
        let mut out = Vec::new();
        let mut placements = Vec::new();
        for slot in 1..=rows as u64 {
            let id = MemoryId::pack(0, slot, 0);
            let row = MemoryMetadata::new_active(
                id,
                NamespaceId::SYSTEM,
                SpaceId::default(),
                SessionId::NONE,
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
            txn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(id.to_be_bytes(), &row)
                .unwrap();
            let vector = [slot as f32; VECTOR_DIM];
            placements.extend(appender.push(&crypto, key, id.raw(), vector).unwrap());
            if (slot as usize).is_multiple_of(per_frame) {
                placements.extend(appender.flush(&crypto).unwrap());
            }
            out.push((row, vector));
        }
        placements.extend(appender.flush(&crypto).unwrap());
        for placement in placements {
            let pointer = VectorPointer::new(
                placement.segment,
                placement.frame_offset,
                placement.row_index,
                SealedUnder::Subject,
            )
            .unwrap();
            crate::memory_vector_pointer_put(&txn, MemoryId::from_raw(placement.row_id), pointer)
                .unwrap();
        }
        txn.commit().unwrap();
        (dir, db, keys, out)
    }

    fn reader_handles(db: &MetadataDb) -> brain_storage::frames::SegmentHandles {
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        brain_storage::frames::SegmentHandles::new(paths(db, scope), scope.space(), 4, 1024 * 1024)
    }

    #[test]
    fn generation_frame_reader_decodes_each_multi_row_frame_once_and_opens_each_segment_once() {
        let (_dir, db, _keys, rows) = reader_fixture(9, 3);
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let txn = db.read_txn().unwrap();
        let mut handles = reader_handles(&db);
        {
            let mut scan = handles.scan();
            let mut reader = GenerationFrameReader::new(&mut scan, &txn, scope, 1024 * 1024);
            for (row, vector) in rows.iter().chain(rows.iter()) {
                assert_eq!(
                    reader.read(row, &*db.subject_keys(scope).unwrap()).unwrap(),
                    Some(*vector)
                );
            }
            assert_eq!(reader.decodes(), 3);
            assert_eq!(reader.hits(), 15);
            assert_eq!(reader.cached_bytes(), 9 * DECODED_ROW_BYTES);
        }
        assert_eq!(handles.opens(), 1);
    }

    #[test]
    fn a_read_in_write_order_past_the_cache_budget_decodes_each_frame_once() {
        let (_dir, db, _keys, rows) = reader_fixture(9, 3);
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let txn = db.read_txn().unwrap();
        let mut handles = reader_handles(&db);
        let mut scan = handles.scan();
        let budget = 3 * DECODED_ROW_BYTES;
        let mut reader = GenerationFrameReader::new(&mut scan, &txn, scope, budget);
        for (row, vector) in &rows {
            assert_eq!(
                reader.read(row, &*db.subject_keys(scope).unwrap()).unwrap(),
                Some(*vector)
            );
            assert!(reader.cached_bytes() <= budget);
        }
        assert_eq!((reader.decodes(), reader.hits()), (3, 6));
    }

    #[test]
    fn generation_frame_reader_over_budget_cache_still_returns_correct_rows() {
        let (_dir, db, _keys, rows) = reader_fixture(6, 3);
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let txn = db.read_txn().unwrap();
        let mut handles = reader_handles(&db);
        let mut scan = handles.scan();
        let mut reader = GenerationFrameReader::new(&mut scan, &txn, scope, DECODED_ROW_BYTES);
        for (row, vector) in rows.iter().chain(rows.iter()) {
            assert_eq!(
                reader.read(row, &*db.subject_keys(scope).unwrap()).unwrap(),
                Some(*vector)
            );
        }
        assert_eq!(reader.hits(), 0);
        assert_eq!(reader.decodes(), 12);
        assert_eq!(reader.cached_bytes(), 0);
    }

    #[test]
    fn generation_frame_reader_refuses_destroyed_key() {
        let (_dir, db, keys, rows) = reader_fixture(3, 3);
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let txn = db.read_txn().unwrap();
        let mut handles = reader_handles(&db);
        let mut scan = handles.scan();
        let mut reader = GenerationFrameReader::new(&mut scan, &txn, scope, 1024 * 1024);
        assert_eq!(
            reader
                .read(&rows[0].0, &*db.subject_keys(scope).unwrap())
                .unwrap(),
            Some(rows[0].1)
        );
        assert!(keys.destroy_subject(FIXTURE_SUBJECT));
        assert_eq!(
            reader.read(&rows[1].0, &*db.subject_keys(scope).unwrap()),
            Err(MemoryPayloadError::NoSubjectKey)
        );
        assert_eq!(reader.decodes(), 1);
        drop(reader);
        let mut reader = GenerationFrameReader::new(&mut scan, &txn, scope, 1024 * 1024);
        assert_eq!(
            reader.read(&rows[0].0, &*db.subject_keys(scope).unwrap()),
            Err(MemoryPayloadError::NoSubjectKey)
        );
        assert_eq!(reader.decodes(), 0);
    }

    #[test]
    fn generation_frame_reader_checks_each_rows_own_keys() {
        use crate::tables::entity_mention::InMemoryEntityKeys;
        let (_dir, db, _keys, rows) = reader_fixture(3, 3);
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let other_subject = brain_core::SubjectId::from_bytes([0x22; 16]);
        let mut other_keys = InMemoryEntityKeys::new([0x5A; 32]);
        other_keys.admit_subject(other_subject, [0x22; 32]);
        let txn = db.read_txn().unwrap();
        let mut handles = reader_handles(&db);
        let mut scan = handles.scan();
        let mut reader = GenerationFrameReader::new(&mut scan, &txn, scope, 1024 * 1024);
        assert_eq!(
            reader
                .read(&rows[0].0, &*db.subject_keys(scope).unwrap())
                .unwrap(),
            Some(rows[0].1)
        );
        assert_eq!(reader.decodes(), 1);
        assert_eq!(
            reader.read(&rows[1].0, &other_keys),
            Err(MemoryPayloadError::NoSubjectKey)
        );
        assert_eq!(
            reader.read(&rows[0].0, &other_keys),
            Err(MemoryPayloadError::NoSubjectKey)
        );
        assert_eq!((reader.decodes(), reader.hits()), (1, 0));
        assert_eq!(
            reader
                .read(&rows[2].0, &*db.subject_keys(scope).unwrap())
                .unwrap(),
            Some(rows[2].1)
        );
        assert_eq!(reader.hits(), 1);
    }

    #[test]
    fn generation_frame_reader_detects_corruption() {
        use std::io::{Seek, SeekFrom, Write};
        let (_dir, db, _keys, rows) = reader_fixture(2, 1);
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let txn = db.read_txn().unwrap();
        let pointer = crate::memory_vector_pointer_get(&txn, rows[1].0.memory_id())
            .unwrap()
            .unwrap();
        let path = paths(&db, scope).vector_segment(pointer.segment);
        let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        file.seek(SeekFrom::Start(pointer.frame_offset)).unwrap();
        file.write_all(&[0xA5; brain_storage::frames::FRAME_NONCE_BYTES])
            .unwrap();
        let expected = MemoryFrameReader::new(&db, &txn, scope)
            .get_of_row(&rows[1].0)
            .unwrap_err();
        let mut handles = reader_handles(&db);
        let mut scan = handles.scan();
        let mut reader = GenerationFrameReader::new(&mut scan, &txn, scope, 1024 * 1024);
        assert_eq!(
            reader.read(&rows[1].0, &*db.subject_keys(scope).unwrap()),
            Err(expected)
        );
        assert_eq!(
            reader
                .read(&rows[0].0, &*db.subject_keys(scope).unwrap())
                .unwrap(),
            Some(rows[0].1)
        );
        assert_eq!(reader.cached_bytes(), DECODED_ROW_BYTES);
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

    /// A committed memory row at `slot` that holds no vector yet.
    fn unembedded(db: &MetadataDb, slot: u64) -> MemoryId {
        let id = MemoryId::pack(0, slot, 0);
        let row = MemoryMetadata::new_active(
            id,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            SessionId::NONE,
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
        let txn = db.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), &row)
            .unwrap();
        txn.commit().unwrap();
        id
    }

    #[test]
    fn a_held_sink_seals_batches_and_resumes_after_another_appender_published() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let keys = fixture_entity_keys();
        let sink = MemoryFrameSink::new(paths(&db, scope), scope.space());
        let ids: Vec<MemoryId> = (1..=4).map(|slot| unembedded(&db, slot)).collect();
        let vector = |id: MemoryId| [id.slot() as f32; VECTOR_DIM];

        let txn = db.write_txn().unwrap();
        let (first, second) = (vector(ids[0]), vector(ids[1]));
        sink.append(&txn, scope, &keys, &[(ids[0], &first), (ids[1], &second)])
            .unwrap();
        txn.commit().unwrap();
        // Another appender of the same space publishes a later tip.
        let txn = db.write_txn().unwrap();
        append_memory_frame(&db, &txn, ids[2], &vector(ids[2])).unwrap();
        txn.commit().unwrap();
        let txn = db.write_txn().unwrap();
        sink.append(&txn, scope, &keys, &[(ids[3], &vector(ids[3]))])
            .unwrap();
        txn.commit().unwrap();

        let txn = db.read_txn().unwrap();
        for id in &ids {
            assert_eq!(
                read_memory_frame(&db, &txn, *id).unwrap(),
                Some(vector(*id)),
                "{id:?}"
            );
        }
        let tip = brain_storage::frames::segment::read_tip(&paths(&db, scope)).unwrap();
        assert_eq!((tip.frames, tip.rows), (3, 4), "one frame per append");
    }

    #[test]
    fn a_held_sink_refuses_a_memory_of_another_space_with_nothing_appended() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(fixture_entity_keys()));
        let other = RowScope::new(NamespaceId::SYSTEM, SpaceId::from([9; 16]));
        let sink = MemoryFrameSink::new(paths(&db, other), other.space());
        let id = unembedded(&db, 1);
        let txn = db.write_txn().unwrap();
        assert_eq!(
            sink.append(
                &txn,
                other,
                &fixture_entity_keys(),
                &[(id, &[1.0; VECTOR_DIM])]
            ),
            Err(MemoryPayloadError::NoRow)
        );
        drop(txn);
        assert_eq!(
            brain_storage::frames::segment::read_tip(&paths(&db, other)).unwrap(),
            brain_storage::frames::Tip::empty()
        );
    }
}
