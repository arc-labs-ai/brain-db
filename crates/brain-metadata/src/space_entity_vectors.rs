//! Generation-local entity embeddings for semantic entity resolution.
//!
//! An entity's vector embeds its rendered canonical name, the spelling of its
//! earliest surviving mention, and is sealed under the same key as that
//! mention: the mention's subject data key, or the space payload key for a
//! tenant mention. Erasing the subject therefore makes the vector unreadable
//! together with the name it embeds.
//!
//! Vectors live only in the generation's sealed `vectors/` frames, under the
//! `entity_embedding` frame class. Redb holds each entity's frame pointer,
//! sealing identity, model fingerprint and a keyed tag of the embedded
//! spelling, never a vector.
//!
//! Work arrives through a queue of entities waiting for a vector. A record
//! settles up to [`MAX_ENTITY_VECTORS_PER_RECORD`] queued entities with an
//! idempotency receipt. Apply re-checks every entry against the generation
//! state it is applied to, so the rows a record leaves are a function of that
//! state, the record and the keys alone.

mod memories;
mod statements;

pub use memories::{
    check_space_memory_vectors, commit_space_memory_vectors, memory_embed_dequeue,
    memory_embed_enqueue, memory_embed_queue, memory_embed_queue_len,
    memory_embed_queue_len_in_write, MemoryVectorEntry, MemoryVectorSettlement,
    SealedSpaceMemoryVectors, SpaceMemoryVectors, SpaceMemoryVectorsApplied,
    MAX_MEMORY_VECTORS_PER_RECORD, MEMORY_BODY_TAG,
};

pub use statements::{
    check_space_statement_vectors, commit_space_statement_vectors, statement_vector_placements,
    statement_vector_pointer, statement_vector_pointer_relocate, statement_vector_rows,
    SealedSpaceStatementVectors, SpaceStatementVectors, SpaceStatementVectorsApplied,
    StatementFrameRows, StatementVectorEntry, StatementVectorPage, StatementVectorPlacement,
    StatementVectorPlacements, StatementVectorSettlement, StatementVectorWarmRow,
    STATEMENT_BODY_TAG, STATEMENT_VECTOR_FRAME_CLASS,
};

use std::collections::{BTreeMap, HashSet};
use std::marker::PhantomData;

use crate::records_frontier::advance_next_lsn;
use crate::space_stats::{record_resident_cardinality, ResidentCardinality};
use brain_core::similarity_calibration::{pair_draw, pair_key, SimilarityPopulation};
use brain_core::{EntityId, EntityTypeId, NamespaceId, SubjectId, VECTOR_DIM};
use brain_crypto::SealedSecret;
use brain_storage::frames::pipeline::{open_frame, FrameAppender, PipelineError};
use brain_storage::frames::segment::{SegmentError, VectorSegment};
use brain_storage::frames::writer::FrameKey;
use brain_storage::frames::{FrameError, FRAME_MAX_ROWS};
use brain_storage::layout::SpacePaths;
use brain_storage::{wal::Lsn, SpaceIdentity};
use redb::{
    ReadOnlyTable, ReadTransaction, ReadableTable, ReadableTableMetadata, TableDefinition,
    WriteTransaction,
};
use zeroize::Zeroize;

use crate::entity::ops::{
    entity_identity_get, entity_identity_get_inside_wtxn, entity_rendered_name,
    entity_rendered_name_inside_wtxn, EntityOpError,
};
use crate::entity::rotation::TagSnapshot;
use crate::row_aad::{push_hex, SPACE_KEYED};
use crate::tables::entity::EntityMetadata;
use crate::tables::entity_mention::{
    EntityKeys, MentionKeyError, NameTag, NameTagKey, RowAad, SubjectDataKeys, TagGeneration,
    NAME_TAG_LEN,
};
use crate::tables::scope::RowScope;
use crate::tables::vector_pointer::mark_reclaim_identity_changed;
use crate::{
    FrameCrypto, FrameCryptoError, SealedUnder, VectorPointer, VectorPointerError,
    VectorPointerOpError,
};

/// The most entities one record settles.
pub const MAX_ENTITY_VECTORS_PER_RECORD: usize = 16;
/// The frame class entity vectors are sealed under in the generation's
/// `vectors/` segments.
pub const ENTITY_VECTOR_FRAME_CLASS: &str = "entity_embedding";

const QUEUE: TableDefinition<[u8; 16], u64> = TableDefinition::new("__space_entity_embed_queue");
const POINTERS: TableDefinition<[u8; 16], [u8; POINTER_ROW_LEN]> =
    TableDefinition::new("__space_entity_vectors");
const RECEIPTS: TableDefinition<[u8; 16], &[u8]> =
    TableDefinition::new("__space_entity_vector_receipts");
/// `(namespace, space, segment, frame offset, entity)` for every pointer row,
/// so frame reclamation finds the entity rows a frame holds by position.
const PLACEMENTS: TableDefinition<PlacementKey, ()> =
    TableDefinition::new("__space_entity_vector_placements");

type PlacementKey = (u32, [u8; 16], u64, u64, [u8; 16]);

const POINTER_ROW_LEN: usize = crate::VECTOR_POINTER_BYTES + 16 + 16 + NAME_TAG_LEN;
const RECEIPT_TAG: [u8; 4] = *b"BEVC";
const RECEIPT_LEN: usize = 4 + 48 + 4 + 16 + 32 + 8 + 2 + 2;
const DIGEST_DOMAIN: &[u8] = b"brain:space-entity-vectors";
const ENTRY_PURPOSE: &str = "brain:space-entity-vector";
const ENTITY_BODY_TAG: u8 = b'E';
const ENTRY_VECTOR: u8 = 0;
const ENTRY_UNNAMED: u8 = 1;
const SEALED_SUBJECT: u8 = 0;
const SEALED_SPACE: u8 = 1;
const VECTOR_BYTES: usize = VECTOR_DIM * 4;

#[derive(Debug)]
pub enum DerivedVectorRecord {
    Entities(SealedSpaceEntityVectors),
    Statements(SealedSpaceStatementVectors),
    Memories(SealedSpaceMemoryVectors),
}

pub fn open_derived_vectors(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    batch: [u8; 16],
    derived_at_unix_nanos: u64,
    body: &[u8],
    keys: &dyn SubjectDataKeys,
) -> Result<DerivedVectorRecord, SpaceEntityVectorsError> {
    match body.first().copied() {
        Some(ENTITY_BODY_TAG) => SealedSpaceEntityVectors::open(
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            body,
            keys,
        )
        .map(DerivedVectorRecord::Entities),
        Some(STATEMENT_BODY_TAG) => SealedSpaceStatementVectors::open(
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            body,
            keys,
        )
        .map(DerivedVectorRecord::Statements),
        Some(MEMORY_BODY_TAG) => SealedSpaceMemoryVectors::open(
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            body,
            keys,
        )
        .map(DerivedVectorRecord::Memories),
        _ => Err(SpaceEntityVectorsInvalid::BodyEncoding.into()),
    }
}

/// Count the stored entity vectors in the generation's transaction.
pub fn stored_entity_vector_count(
    txn: &WriteTransaction,
) -> Result<u64, crate::space_stats::SpaceStatsError> {
    Ok(txn.open_table(POINTERS)?.len()?)
}

/// The entity type no declared type uses; it separates the embedded-spelling
/// tag from every entity name tag under the same tag key.
const SPELLING_TAG_TYPE: EntityTypeId = EntityTypeId(0);
const SPELLING_TAG_DOMAIN: &str = "space-entity-vector-spelling:";
/// The most rows a warming page reserves room for up front.
const WARM_PAGE_CAPACITY: usize = 512;
/// The LSN a check applies under. A check is rolled back, so its receipt
/// never persists.
const CHECK_LSN: Lsn = Lsn(1);

#[derive(Debug, PartialEq, thiserror::Error)]
pub enum SpaceEntityVectorsInvalid {
    #[error("entity vectors require a user namespace")]
    SystemNamespace,
    #[error("entity vector time must be nonzero")]
    ZeroTime,
    #[error("entity vector batch id must be non-nil")]
    NilBatch,
    #[error("an entity vector record requires at least one entry")]
    EmptyBatch,
    #[error("an entity vector record of {len} entries exceeds {MAX_ENTITY_VECTORS_PER_RECORD}")]
    TooManyEntries { len: usize },
    #[error("entity {0:?} appears more than once")]
    DuplicateEntity(EntityId),
    #[error("statement {0:?} appears more than once")]
    DuplicateStatement(brain_core::StatementId),
    #[error("memory {0:?} appears more than once")]
    DuplicateMemory(brain_core::MemoryId),
    #[error("entity ids must be non-nil")]
    NilEntity,
    #[error("the model fingerprint must be non-nil")]
    NilModel,
    #[error("a subject-sealed vector must name a non-nil subject")]
    NilSubject,
    #[error("entity vectors must be finite")]
    NonFiniteVector,
    #[error("entity vector body encoding is invalid")]
    BodyEncoding,
}

/// Stored entity vector data is corrupt or names another owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SpaceEntityVectorsCorruption {
    #[error("entity vector batch was repeated with different content")]
    ConflictingRepeat,
    #[error("entity vector batch belongs to another owner")]
    WrongOwner,
    #[error("entity vector receipt encoding is invalid")]
    ReceiptEncoding,
    #[error("entity vector pointer encoding is invalid")]
    PointerEncoding,
    #[error("entity vector frame row does not name its entity")]
    FrameRow,
    #[error("entity vector segment {segment} is absent")]
    AbsentSegment { segment: u64 },
    #[error("entity vector placement index disagrees with its pointer rows")]
    PlacementIndex,
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceEntityVectorsError {
    #[error("invalid entity vectors: {0}")]
    Invalid(#[from] SpaceEntityVectorsInvalid),
    #[error("space entity vector corruption: {0}")]
    Corruption(#[from] SpaceEntityVectorsCorruption),
    #[error("space entity vectors require the actual WAL sequence number")]
    MissingLsn,
    #[error("entity vector seal: {0}")]
    Seal(MentionKeyError),
    #[error("an entity vector entry did not open")]
    Unreadable,
    #[error("entity operation: {0}")]
    Entity(#[from] EntityOpError),
    #[error("entity vector name tag: {0}")]
    NameTag(MentionKeyError),
    #[error("entity vector frame: {0}")]
    Frame(#[from] PipelineError),
    #[error("entity vector segment: {0}")]
    Segment(#[from] SegmentError),
    #[error("entity vector frame body: {0}")]
    FrameBody(#[from] FrameError),
    #[error("entity vector pointer: {0}")]
    Pointer(#[from] VectorPointerError),
    #[error("frame reclaim watch: {0}")]
    ReclaimWatch(#[from] VectorPointerOpError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb commit: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("memory vector frame: {0}")]
    MemoryFrame(crate::MemoryPayloadError),
    #[error("memory vector settlement: {0}")]
    Settlement(Box<crate::SettlementError>),
    #[error("memory vector link queue: {0}")]
    LinkQueue(Box<crate::SpaceLinkError>),
    #[error("entity name calibration: {0}")]
    Calibration(#[from] crate::SimilarityCalibrationError),
}

// ---------------------------------------------------------------------------
// Entries.
// ---------------------------------------------------------------------------

/// The key an entity vector is sealed under: `Some` subject's data key, or
/// the space payload key for `None`.
type SealedUnderSubject = Option<SubjectId>;

#[derive(Clone, PartialEq)]
enum EntryContent {
    /// A vector of the canonical spelling `name` tags. `vector` is `None`
    /// only in a record opened after its sealing key was destroyed.
    Vector {
        sealed_under: SealedUnderSubject,
        name: NameTag,
        model: [u8; 16],
        vector: Option<Box<[f32; VECTOR_DIM]>>,
    },
    /// The entity had no readable name when planned; its queue row settles
    /// with no vector.
    Unnamed,
}

/// One queued entity's settlement in a record: a vector of its canonical
/// spelling, or the statement that it had no readable name.
///
/// A vector entry is built only from the [`EmbedRequest`] the queue reader
/// produced, so it carries that spelling's sealing subject and tag.
#[derive(Clone, PartialEq)]
pub struct EntityVectorEntry {
    entity: EntityId,
    content: EntryContent,
}

impl std::fmt::Debug for EntityVectorEntry {
    /// Prints shape only; a vector reconstructs the name it embeds.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut out = f.debug_struct("EntityVectorEntry");
        out.field("entity", &self.entity);
        match &self.content {
            EntryContent::Vector {
                sealed_under,
                model,
                vector,
                ..
            } => out
                .field("sealed_under", sealed_under)
                .field("model", model)
                .field("readable", &vector.is_some()),
            EntryContent::Unnamed => out.field("unnamed", &true),
        };
        out.finish()
    }
}

impl Drop for EntityVectorEntry {
    fn drop(&mut self) {
        if let EntryContent::Vector {
            vector: Some(vector),
            ..
        } = &mut self.content
        {
            vector.zeroize();
        }
    }
}

impl EntityVectorEntry {
    /// Settles a queued entity that has no readable name.
    pub fn unnamed(entity: EntityId) -> Result<Self, SpaceEntityVectorsInvalid> {
        require_entity(entity)?;
        Ok(Self {
            entity,
            content: EntryContent::Unnamed,
        })
    }

    pub fn entity(&self) -> EntityId {
        self.entity
    }

    /// The subject whose key seals the vector, `None` for the space payload
    /// key; `None` also for an unnamed entry.
    pub fn sealed_under(&self) -> Option<SubjectId> {
        match &self.content {
            EntryContent::Vector { sealed_under, .. } => *sealed_under,
            EntryContent::Unnamed => None,
        }
    }

    /// The embedding model's fingerprint; `None` for an unnamed entry.
    pub fn model_fp(&self) -> Option<[u8; 16]> {
        match &self.content {
            EntryContent::Vector { model, .. } => Some(*model),
            EntryContent::Unnamed => None,
        }
    }

    pub fn is_unnamed(&self) -> bool {
        matches!(self.content, EntryContent::Unnamed)
    }

    /// The plaintext vector; `None` for an unnamed entry and for an entry
    /// whose sealing key was destroyed before the record was opened.
    pub fn vector(&self) -> Option<&[f32; VECTOR_DIM]> {
        match &self.content {
            EntryContent::Vector { vector, .. } => vector.as_deref(),
            EntryContent::Unnamed => None,
        }
    }
}

/// A queued entity waiting for a vector, as the queue reader saw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbedCandidate {
    /// Embed this spelling and build the entry with [`EmbedRequest::into_entry`].
    Embed(EmbedRequest),
    /// The entity is gone, merged, tombstoned or has no readable name; settle
    /// it with [`EntityVectorEntry::unnamed`].
    Unnamed(EntityId),
}

impl EmbedCandidate {
    pub fn entity(&self) -> EntityId {
        match self {
            Self::Embed(request) => request.entity,
            Self::Unnamed(entity) => *entity,
        }
    }
}

/// The canonical spelling of one queued entity and the key its vector must
/// be sealed under.
#[derive(Clone, PartialEq, Eq)]
pub struct EmbedRequest {
    entity: EntityId,
    spelling: String,
    sealed_under: SealedUnderSubject,
    name: NameTag,
}

impl std::fmt::Debug for EmbedRequest {
    /// Prints shape only; the spelling is tenant payload.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbedRequest")
            .field("entity", &self.entity)
            .field("sealed_under", &self.sealed_under)
            .finish_non_exhaustive()
    }
}

impl EmbedRequest {
    /// The request to embed `spelling`, the canonical spelling of `entity`
    /// that a queue read rendered, sealed under `sealed_under`'s key (`None`
    /// for the space payload key), tagged in tag generation `generation`. Apply stores its vector only while the
    /// entity is still spelled so and its spelling still comes from that
    /// subject's mention.
    ///
    /// # Errors
    /// [`SpaceEntityVectorsError::NameTag`] when `keys` cannot tag the
    /// spelling.
    pub fn new(
        keys: &dyn NameTagKey,
        generation: TagGeneration,
        entity: EntityId,
        spelling: String,
        sealed_under: Option<SubjectId>,
    ) -> Result<Self, SpaceEntityVectorsError> {
        let name = spelling_tag(keys, generation, &spelling)?;
        Ok(Self {
            entity,
            spelling,
            sealed_under,
            name,
        })
    }

    pub fn entity(&self) -> EntityId {
        self.entity
    }
    /// The canonical spelling to embed. Tenant payload: never logged.
    pub fn spelling(&self) -> &str {
        &self.spelling
    }
    /// The subject of the mention supplying the spelling, `None` for a
    /// tenant mention.
    pub fn sealed_under(&self) -> Option<SubjectId> {
        self.sealed_under
    }

    /// The entry carrying `vector`, the embedding of [`Self::spelling`] under
    /// model `model_fp`.
    pub fn into_entry(
        self,
        model_fp: [u8; 16],
        vector: &[f32; VECTOR_DIM],
    ) -> Result<EntityVectorEntry, SpaceEntityVectorsInvalid> {
        require_vector_parts(self.entity, self.sealed_under, model_fp)?;
        if vector.iter().any(|v| !v.is_finite()) {
            return Err(SpaceEntityVectorsInvalid::NonFiniteVector);
        }
        Ok(EntityVectorEntry {
            entity: self.entity,
            content: EntryContent::Vector {
                sealed_under: self.sealed_under,
                name: self.name,
                model: model_fp,
                vector: Some(Box::new(*vector)),
            },
        })
    }
}

fn require_entity(entity: EntityId) -> Result<(), SpaceEntityVectorsInvalid> {
    if entity.to_bytes() == [0; 16] {
        return Err(SpaceEntityVectorsInvalid::NilEntity);
    }
    Ok(())
}

fn require_vector_parts(
    entity: EntityId,
    sealed_under: SealedUnderSubject,
    model: [u8; 16],
) -> Result<(), SpaceEntityVectorsInvalid> {
    require_entity(entity)?;
    if model == [0; 16] {
        return Err(SpaceEntityVectorsInvalid::NilModel);
    }
    if sealed_under.is_some_and(|s| s.to_bytes() == [0; 16]) {
        return Err(SpaceEntityVectorsInvalid::NilSubject);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Records.
// ---------------------------------------------------------------------------

/// One record of entity vectors in plaintext: a tenant namespace, a non-nil
/// batch id, a nonzero derivation time and 1..=[`MAX_ENTITY_VECTORS_PER_RECORD`]
/// entries naming distinct entities.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceEntityVectors {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    batch: [u8; 16],
    derived_at_unix_nanos: u64,
    entries: Vec<EntityVectorEntry>,
}

impl SpaceEntityVectors {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        batch: [u8; 16],
        derived_at_unix_nanos: u64,
        entries: Vec<EntityVectorEntry>,
    ) -> Result<Self, SpaceEntityVectorsInvalid> {
        if namespace.is_system() {
            return Err(SpaceEntityVectorsInvalid::SystemNamespace);
        }
        if batch == [0; 16] {
            return Err(SpaceEntityVectorsInvalid::NilBatch);
        }
        if derived_at_unix_nanos == 0 {
            return Err(SpaceEntityVectorsInvalid::ZeroTime);
        }
        if entries.is_empty() {
            return Err(SpaceEntityVectorsInvalid::EmptyBatch);
        }
        if entries.len() > MAX_ENTITY_VECTORS_PER_RECORD {
            return Err(SpaceEntityVectorsInvalid::TooManyEntries { len: entries.len() });
        }
        let mut seen = HashSet::with_capacity(entries.len());
        for entry in &entries {
            if !seen.insert(entry.entity) {
                return Err(SpaceEntityVectorsInvalid::DuplicateEntity(entry.entity));
            }
        }
        Ok(Self {
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            entries,
        })
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }
    pub fn batch(&self) -> [u8; 16] {
        self.batch
    }
    pub fn derived_at_unix_nanos(&self) -> u64 {
        self.derived_at_unix_nanos
    }
    pub fn entries(&self) -> &[EntityVectorEntry] {
        &self.entries
    }

    /// Seals every vector under its entry's key and returns the record with
    /// its canonical body: record kind, entry count, then each entry's entity, kind, sealing
    /// identity, model, spelling tag and sealed vector, big-endian, in record
    /// order.
    ///
    /// # Errors
    /// [`SpaceEntityVectorsError::Seal`] when a sealing key is absent or
    /// destroyed; nothing is sealed under another key in its place.
    pub fn seal(
        self,
        keys: &dyn SubjectDataKeys,
    ) -> Result<SealedSpaceEntityVectors, SpaceEntityVectorsError> {
        let per_entry = 16 + 1 + 1 + 16 + 16 + NAME_TAG_LEN + 4 + 12 + 4 + VECTOR_BYTES + 16;
        let mut body = Vec::with_capacity(2 + self.entries.len() * per_entry);
        body.push(ENTITY_BODY_TAG);
        body.push(self.entries.len() as u8);
        for entry in &self.entries {
            body.extend_from_slice(&entry.entity.to_bytes());
            match &entry.content {
                EntryContent::Unnamed => body.push(ENTRY_UNNAMED),
                EntryContent::Vector {
                    sealed_under,
                    name,
                    model,
                    vector,
                } => {
                    let vector = vector
                        .as_deref()
                        .ok_or(SpaceEntityVectorsError::Unreadable)?;
                    body.push(ENTRY_VECTOR);
                    put_sealed_under(&mut body, *sealed_under);
                    body.extend_from_slice(model);
                    body.extend_from_slice(name);
                    let aad = self.entry_aad(entry.entity, *sealed_under, *model, name);
                    let mut plain = vector_bytes(vector);
                    let sealed = match sealed_under {
                        Some(subject) => keys.seal_subject_payload(*subject, &aad, &plain),
                        None => keys.seal_space_payload(&aad, &plain),
                    };
                    plain.zeroize();
                    let sealed = sealed.map_err(SpaceEntityVectorsError::Seal)?;
                    body.extend_from_slice(&sealed.kek_id.to_be_bytes());
                    body.extend_from_slice(&sealed.nonce);
                    body.extend_from_slice(&(sealed.ciphertext.len() as u32).to_be_bytes());
                    body.extend_from_slice(&sealed.ciphertext);
                }
            }
        }
        Ok(SealedSpaceEntityVectors { record: self, body })
    }

    fn entry_aad(
        &self,
        entity: EntityId,
        sealed_under: SealedUnderSubject,
        model: [u8; 16],
        name: &NameTag,
    ) -> RowAad {
        let mut row = format!(
            "space-entity-vector/{}/{}/",
            self.identity.space().0,
            self.identity.generation()
        );
        push_hex(&mut row, &entity.to_bytes());
        row.push('/');
        match sealed_under {
            Some(subject) => push_hex(&mut row, &subject.to_bytes()),
            None => row.push_str(SPACE_KEYED),
        }
        row.push('/');
        push_hex(&mut row, &model);
        row.push('/');
        push_hex(&mut row, name);
        RowAad::new(self.identity.namespace().to_string(), row, ENTRY_PURPOSE)
    }

    fn scope(&self) -> RowScope {
        RowScope::new(self.namespace, self.identity.space())
    }
}

/// A record together with the sealed body its WAL record carries.
#[derive(Clone, Debug, PartialEq)]
pub struct SealedSpaceEntityVectors {
    record: SpaceEntityVectors,
    body: Vec<u8>,
}

impl SealedSpaceEntityVectors {
    /// Opens a body written by [`SpaceEntityVectors::seal`]. An entry whose
    /// sealing key was destroyed opens with no vector; every other refusal,
    /// including any byte string `seal` cannot produce, refuses the record.
    pub fn open(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        batch: [u8; 16],
        derived_at_unix_nanos: u64,
        body: &[u8],
        keys: &dyn SubjectDataKeys,
    ) -> Result<Self, SpaceEntityVectorsError> {
        let bad = || SpaceEntityVectorsError::from(SpaceEntityVectorsInvalid::BodyEncoding);
        let mut r = Reader::new(body);
        if r.u8().ok_or_else(bad)? != ENTITY_BODY_TAG {
            return Err(bad());
        }
        let count = usize::from(r.u8().ok_or_else(bad)?);
        if count > MAX_ENTITY_VECTORS_PER_RECORD {
            return Err(SpaceEntityVectorsInvalid::TooManyEntries { len: count }.into());
        }
        // The identity fields bind each entry's associated data, so the
        // shell is built before any entry opens.
        let mut record = SpaceEntityVectors {
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            entries: Vec::new(),
        };
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            let entity = EntityId::from_bytes(r.array().ok_or_else(bad)?);
            let entry = match r.u8().ok_or_else(bad)? {
                ENTRY_UNNAMED => EntityVectorEntry::unnamed(entity)?,
                ENTRY_VECTOR => {
                    let sealed_under = match r.u8().ok_or_else(bad)? {
                        SEALED_SUBJECT => Some(SubjectId::from_bytes(r.array().ok_or_else(bad)?)),
                        SEALED_SPACE => None,
                        _ => return Err(bad()),
                    };
                    let model = r.array::<16>().ok_or_else(bad)?;
                    let name = r.array::<NAME_TAG_LEN>().ok_or_else(bad)?;
                    require_vector_parts(entity, sealed_under, model)?;
                    let kek_id = r.u32().ok_or_else(bad)?;
                    let nonce = r.array::<12>().ok_or_else(bad)?;
                    let len = r.u32().ok_or_else(bad)? as usize;
                    let ciphertext = r.take(len).ok_or_else(bad)?.to_vec();
                    let secret = SealedSecret {
                        kek_id,
                        nonce,
                        ciphertext,
                    };
                    let aad = record.entry_aad(entity, sealed_under, model, &name);
                    let opened = match sealed_under {
                        Some(subject) => keys.open_subject_payload(subject, &aad, &secret),
                        None => keys.open_space_payload(&aad, &secret),
                    };
                    let vector = match opened {
                        Ok(plain) => {
                            let vector = vector_from_bytes(&plain).ok_or_else(bad)?;
                            if vector.iter().any(|v| !v.is_finite()) {
                                return Err(SpaceEntityVectorsInvalid::NonFiniteVector.into());
                            }
                            Some(vector)
                        }
                        Err(MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey) => None,
                        Err(_) => return Err(SpaceEntityVectorsError::Unreadable),
                    };
                    EntityVectorEntry {
                        entity,
                        content: EntryContent::Vector {
                            sealed_under,
                            name,
                            model,
                            vector,
                        },
                    }
                }
                _ => return Err(bad()),
            };
            entries.push(entry);
        }
        if !r.is_empty() {
            return Err(bad());
        }
        record =
            SpaceEntityVectors::new(identity, namespace, batch, derived_at_unix_nanos, entries)?;
        Ok(Self {
            record,
            body: body.to_vec(),
        })
    }

    pub fn record(&self) -> &SpaceEntityVectors {
        &self.record
    }
    /// The sealed body the WAL record carries.
    pub fn body(&self) -> &[u8] {
        &self.body
    }

    /// Unkeyed: the body holds no plaintext vector, only ids, sealing
    /// identities, keyed spelling tags and ciphertext.
    fn digest(&self) -> [u8; 32] {
        let r = &self.record;
        let mut hasher = blake3::Hasher::new();
        hasher.update(DIGEST_DOMAIN);
        hasher.update(&identity_bytes(r.identity));
        hasher.update(&r.namespace.raw().to_be_bytes());
        hasher.update(&r.batch);
        hasher.update(&r.derived_at_unix_nanos.to_be_bytes());
        hasher.update(&self.body);
        *hasher.finalize().as_bytes()
    }
}

// ---------------------------------------------------------------------------
// Settlement.
// ---------------------------------------------------------------------------

/// What apply did for one entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntityVectorSettlement {
    /// The vector was sealed into a frame and its pointer stored; the queue
    /// row was removed.
    Stored,
    /// The entity is gone, merged, tombstoned or unnamed: its queue row and
    /// any stored vector pointer were removed.
    Retired,
    /// The entity's canonical spelling or its sealing subject differs from
    /// the planned one, or an unnamed entity has since been named: nothing
    /// was written and the queue row stays for a fresh plan.
    Requeued,
    /// The vector's sealing key was destroyed before the record was opened:
    /// the queue row was removed and no vector stored.
    Erased,
    /// The entity was no longer queued: nothing was written.
    Stale,
}

/// Durable binding between a batch id and what its record applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceEntityVectorsReceipt {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    batch: [u8; 16],
    digest: [u8; 32],
    lsn: Lsn,
    entries: u16,
    stored: u16,
}

impl SpaceEntityVectorsReceipt {
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }
    pub fn batch(&self) -> [u8; 16] {
        self.batch
    }
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }
    pub fn entries(&self) -> u16 {
        self.entries
    }
    pub fn stored(&self) -> u16 {
        self.stored
    }
}

/// `Applied` wrote the record; `ExactRepeat` found the same record already
/// applied and wrote nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceEntityVectorsOutcome {
    Applied(SpaceEntityVectorsReceipt),
    ExactRepeat(SpaceEntityVectorsReceipt),
}

impl SpaceEntityVectorsOutcome {
    pub fn receipt(&self) -> &SpaceEntityVectorsReceipt {
        match self {
            Self::Applied(r) | Self::ExactRepeat(r) => r,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpaceEntityVectorsApplied {
    outcome: SpaceEntityVectorsOutcome,
    settlements: Vec<(EntityId, EntityVectorSettlement)>,
}

impl SpaceEntityVectorsApplied {
    pub fn outcome(&self) -> &SpaceEntityVectorsOutcome {
        &self.outcome
    }
    /// One settlement per entry in record order; empty for an exact repeat.
    pub fn settlements(&self) -> &[(EntityId, EntityVectorSettlement)] {
        &self.settlements
    }
}

// ---------------------------------------------------------------------------
// Queue.
// ---------------------------------------------------------------------------

/// Creates the queue, pointer, receipt and placement tables in `wtxn`, so a
/// read transaction finds them on a fresh generation.
pub fn materialize_space_entity_vector_tables(
    wtxn: &WriteTransaction,
) -> Result<(), redb::TableError> {
    wtxn.open_table(QUEUE)?;
    wtxn.open_table(POINTERS)?;
    wtxn.open_table(RECEIPTS)?;
    wtxn.open_table(PLACEMENTS)?;
    Ok(())
}

/// Queues `entity` for a vector. Returns `true` only when a row is new. An
/// entity that is absent, merged or tombstoned, already has a vector, or is
/// already queued is not queued again; a queued entity keeps the earliest
/// instant it was queued at, whatever order the queueing writes commit in.
pub fn entity_embed_enqueue(
    txn: &WriteTransaction,
    entity: EntityId,
    enqueued_at_unix_nanos: u64,
) -> Result<bool, EntityOpError> {
    let Some(row) = entity_identity_get_inside_wtxn(txn, entity)? else {
        return Ok(false);
    };
    if !is_live(&row) {
        return Ok(false);
    }
    let key = entity.to_bytes();
    if txn.open_table(POINTERS)?.get(key)?.is_some() {
        return Ok(false);
    }
    let mut queue = txn.open_table(QUEUE)?;
    let queued = queue.get(key)?.map(|at| at.value());
    if let Some(queued) = queued {
        if enqueued_at_unix_nanos < queued {
            queue.insert(key, enqueued_at_unix_nanos)?;
        }
        return Ok(false);
    }
    queue.insert(key, enqueued_at_unix_nanos)?;
    Ok(true)
}

/// The number of entities waiting for a vector, from table metadata without
/// visiting queue rows. Zero is the evidence that lets the space's
/// entity-vector work hint clear.
pub fn entity_embed_queue_len(txn: &ReadTransaction) -> Result<u64, SpaceEntityVectorsError> {
    Ok(txn.open_table(QUEUE)?.len()?)
}

/// The first `limit` queued entities in entity-id order, each with the
/// canonical spelling to embed and the key to seal it under, or marked
/// unnamed when it has no readable name or is no longer live.
pub fn entity_embed_queue(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    limit: usize,
) -> Result<Vec<EmbedCandidate>, SpaceEntityVectorsError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let queued = {
        let queue = txn.open_table(QUEUE)?;
        let mut queued = Vec::with_capacity(limit.min(MAX_ENTITY_VECTORS_PER_RECORD));
        for entry in queue.iter()? {
            queued.push(EntityId::from_bytes(entry?.0.value()));
            if queued.len() == limit {
                break;
            }
        }
        queued
    };
    let mut out = Vec::with_capacity(queued.len());
    for entity in queued {
        let live = entity_identity_get(txn, entity)?.filter(is_live);
        let rendered = match &live {
            Some(_) => entity_rendered_name(txn, keys, entity)?,
            None => None,
        };
        out.push(match (rendered, live) {
            (Some(rendered), Some(row)) => {
                let spelling = rendered.canonical_name;
                EmbedCandidate::Embed(EmbedRequest {
                    entity,
                    name: spelling_tag(keys, txn.tag_generation(row.scope())?, &spelling)?,
                    spelling,
                    sealed_under: rendered.subject,
                })
            }
            _ => EmbedCandidate::Unnamed(entity),
        });
    }
    Ok(out)
}

/// Drops the vector rows a subject erasure left behind in `txn`: every row
/// and queue entry of an `orphaned` entity, and the row of a `renamed`
/// entity sealed under `subject`'s destroyed key, which is queued again at
/// `at_unix_nanos` for the name it kept. A renamed entity's row sealed under
/// another key stays. Returns the entities whose rows were dropped, in the
/// order given; a repeat drops nothing.
///
/// # Errors
/// A pointer row or placement that disagrees with its encoding, or storage.
pub fn drop_erased_subject_entity_vectors(
    txn: &WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
    orphaned: &[EntityId],
    renamed: &[EntityId],
    at_unix_nanos: u64,
) -> Result<Vec<EntityId>, SpaceEntityVectorsError> {
    let mut dropped = Vec::new();
    {
        let mut queue = txn.open_table(QUEUE)?;
        for entity in orphaned {
            queue.remove(entity.to_bytes())?;
        }
    }
    for entity in orphaned {
        if drop_pointer(txn, scope, *entity, |_| true)? {
            dropped.push(*entity);
        }
    }
    for entity in renamed {
        if drop_pointer(txn, scope, *entity, |row| row.subject == Some(subject))? {
            entity_embed_enqueue(txn, *entity, at_unix_nanos)?;
            dropped.push(*entity);
        }
    }
    if !dropped.is_empty() {
        mark_reclaim_identity_changed(txn, scope)?;
    }
    Ok(dropped)
}

/// Removes `entity`'s pointer row and its placement when `doomed` accepts
/// the row. Returns whether a row was removed.
fn drop_pointer(
    txn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    doomed: impl FnOnce(&EntityVectorPointer) -> bool,
) -> Result<bool, SpaceEntityVectorsError> {
    let key = entity.to_bytes();
    let mut pointers = txn.open_table(POINTERS)?;
    let row = pointers
        .get(key)?
        .map(|row| EntityVectorPointer::decode(row.value()))
        .transpose()?;
    let Some(row) = row.filter(doomed) else {
        return Ok(false);
    };
    pointers.remove(key)?;
    record_resident_cardinality(
        txn,
        scope,
        ResidentCardinality::EntityVectors(pointers.len()?),
    )?;
    drop(pointers);
    unplace(txn, scope, entity, row.pointer)?;
    Ok(true)
}

// ---------------------------------------------------------------------------
// Apply.
// ---------------------------------------------------------------------------

/// Applies `record` inside `txn` under a placeholder LSN without sealing any
/// frame. The caller rolls `txn` back; the result shows what a commit would
/// settle against the same state.
pub fn check_space_entity_vectors(
    txn: &WriteTransaction,
    record: &SealedSpaceEntityVectors,
    keys: &dyn EntityKeys,
) -> Result<SpaceEntityVectorsApplied, SpaceEntityVectorsError> {
    apply(txn, record, keys, None, CHECK_LSN)
}

/// Applies the record, advances the generation's next LSN past `lsn`, and
/// commits `txn` as one atomic step. A refusal commits nothing.
pub fn commit_space_entity_vectors(
    txn: WriteTransaction,
    record: &SealedSpaceEntityVectors,
    keys: &dyn EntityKeys,
    frames: &SpacePaths,
    lsn: Lsn,
) -> Result<SpaceEntityVectorsApplied, SpaceEntityVectorsError> {
    let applied = apply_space_entity_vectors_in_txn(&txn, record, keys, frames, lsn)?;
    advance_next_lsn(&txn, lsn)?;
    txn.commit()?;
    Ok(applied)
}

/// Seals each storable vector into the generation's frames under `frames`,
/// stores its pointer, settles every entry's queue row and writes the
/// receipt in `txn`, in record order. Frame bytes are synced before the
/// pointers can commit; an aborted transaction leaves orphan frame bytes
/// that reclamation removes. A refusal leaves the caller's transaction
/// unusable for commit: the caller drops it. Repeating a recorded batch with
/// the same body writes nothing; with a different body it is corruption.
pub fn apply_space_entity_vectors_in_txn(
    txn: &WriteTransaction,
    record: &SealedSpaceEntityVectors,
    keys: &dyn EntityKeys,
    frames: &SpacePaths,
    lsn: Lsn,
) -> Result<SpaceEntityVectorsApplied, SpaceEntityVectorsError> {
    apply(txn, record, keys, Some(frames), lsn)
}

fn apply(
    txn: &WriteTransaction,
    sealed: &SealedSpaceEntityVectors,
    keys: &dyn EntityKeys,
    frames: Option<&SpacePaths>,
    lsn: Lsn,
) -> Result<SpaceEntityVectorsApplied, SpaceEntityVectorsError> {
    if lsn.raw() == 0 {
        return Err(SpaceEntityVectorsError::MissingLsn);
    }
    let record = &sealed.record;
    let digest = sealed.digest();
    let stored = {
        let receipts = txn.open_table(RECEIPTS)?;
        let stored = receipts
            .get(record.batch)?
            .map(|v| {
                decode_receipt(
                    v.value(),
                    record.identity,
                    record.batch,
                    MAX_ENTITY_VECTORS_PER_RECORD,
                )
            })
            .transpose()?;
        stored
    };
    if let Some(receipt) = stored {
        if receipt.namespace != record.namespace {
            return Err(SpaceEntityVectorsCorruption::WrongOwner.into());
        }
        if receipt.digest == digest {
            return Ok(SpaceEntityVectorsApplied {
                outcome: SpaceEntityVectorsOutcome::ExactRepeat(receipt),
                settlements: Vec::new(),
            });
        }
        return Err(SpaceEntityVectorsCorruption::ConflictingRepeat.into());
    }

    let scope = record.scope();
    let mut settlements = Vec::with_capacity(record.entries.len());
    let mut storable = Vec::new();
    for entry in &record.entries {
        let settlement = settle(txn, keys, scope, entry)?;
        if settlement == EntityVectorSettlement::Stored {
            storable.push(entry);
        }
        settlements.push((entry.entity, settlement));
    }

    if let Some(paths) = frames {
        fold_name_pairs(txn, paths, scope, keys, record.batch, &storable)?;
        store_vectors(txn, paths, scope, keys, &storable)?;
    }
    {
        let mut queue = txn.open_table(QUEUE)?;
        let mut pointers = txn.open_table(POINTERS)?;
        for (entity, settlement) in &settlements {
            let key = entity.to_bytes();
            match settlement {
                EntityVectorSettlement::Stored | EntityVectorSettlement::Erased => {
                    queue.remove(key)?;
                }
                EntityVectorSettlement::Retired => {
                    queue.remove(key)?;
                    let previous = pointers
                        .remove(key)?
                        .map(|row| EntityVectorPointer::decode(row.value()))
                        .transpose()?;
                    if let Some(previous) = previous {
                        record_resident_cardinality(
                            txn,
                            scope,
                            ResidentCardinality::EntityVectors(pointers.len()?),
                        )?;
                        unplace(txn, scope, *entity, previous.pointer)?;
                        mark_reclaim_identity_changed(txn, scope)?;
                    }
                }
                EntityVectorSettlement::Requeued | EntityVectorSettlement::Stale => {}
            }
        }
    }

    let receipt = SpaceEntityVectorsReceipt {
        identity: record.identity,
        namespace: record.namespace,
        batch: record.batch,
        digest,
        lsn,
        entries: record.entries.len() as u16,
        stored: storable.len() as u16,
    };
    txn.open_table(RECEIPTS)?
        .insert(record.batch, encode_receipt(receipt).as_slice())?;
    Ok(SpaceEntityVectorsApplied {
        outcome: SpaceEntityVectorsOutcome::Applied(receipt),
        settlements,
    })
}

/// Decides one entry against the current state of `txn`, writing nothing.
/// Folds into the space's entity-name calibration of each embedding model
/// the cosines between the vectors one record stores and vectors the space
/// already holds: as many pairs as the calibration lacks while it is cold,
/// one once it is warm. Each stored peer is the first pointer at or after a
/// key spread uniformly over the stored entity key range by the entry and
/// batch ids, so the choice never depends on similarity and a record folds
/// the same pairs whenever it applies to the same stored state. A peer of
/// another model, not live in `scope`, or whose key is gone measures
/// nothing.
fn fold_name_pairs(
    txn: &WriteTransaction,
    frames: &SpacePaths,
    scope: RowScope,
    keys: &dyn EntityKeys,
    batch: [u8; 16],
    stored: &[&EntityVectorEntry],
) -> Result<(), SpaceEntityVectorsError> {
    let mut models: Vec<[u8; 16]> = stored.iter().filter_map(|e| e.model_fp()).collect();
    models.sort_unstable();
    models.dedup();
    for model in models {
        let fresh: Vec<(EntityId, &[f32; VECTOR_DIM])> = stored
            .iter()
            .filter(|entry| entry.model_fp() == Some(model))
            .filter_map(|entry| entry.vector().map(|vector| (entry.entity, vector)))
            .collect();
        let wanted = crate::read_calibration_in_txn(txn, model, SimilarityPopulation::EntityName)?
            .deficit()
            .max(1);
        let draws = wanted.div_ceil(fresh.len().max(1));
        let peers = drawn_peers(txn, scope, keys, model, batch, &fresh, draws)?;
        let mut pointed: Vec<(EntityId, EntityVectorPointer)> = peers
            .iter()
            .map(|(_, peer, pointer)| (*peer, *pointer))
            .collect();
        pointed.sort_by_key(|(peer, _)| peer.to_bytes());
        pointed.dedup_by_key(|(peer, _)| peer.to_bytes());
        let rows = open_pointed_vectors(frames, scope, keys, pointed)?;
        let mut samples = Vec::with_capacity(peers.len());
        for (index, (at, peer, _)) in peers.iter().enumerate() {
            let Ok(row) = rows.binary_search_by_key(&peer.to_bytes(), |row| row.entity.to_bytes())
            else {
                continue;
            };
            let (entity, vector) = fresh[*at];
            if let Some(score) = cosine(vector, &rows[row].vector) {
                let draw = pair_draw(entity.to_bytes(), batch, index as u32);
                samples.push(crate::PairSample::new(score, draw));
            }
        }
        crate::observe_calibration(txn, model, SimilarityPopulation::EntityName, &samples)?;
    }
    Ok(())
}

/// Up to `draws` distinct stored peers of each `fresh` entry, as
/// `(entry index, peer, pointer)`: live in `scope`, of `model`, readable
/// under a held key, and not the entry itself.
fn drawn_peers(
    txn: &WriteTransaction,
    scope: RowScope,
    keys: &dyn EntityKeys,
    model: [u8; 16],
    batch: [u8; 16],
    fresh: &[(EntityId, &[f32; VECTOR_DIM])],
    draws: usize,
) -> Result<Vec<(usize, EntityId, EntityVectorPointer)>, SpaceEntityVectorsError> {
    let pointers = txn.open_table(POINTERS)?;
    let (Some(first), Some(last)) = (pointers.first()?, pointers.last()?) else {
        return Ok(Vec::new());
    };
    let low = u128::from_be_bytes(first.0.value());
    let span = u128::from_be_bytes(last.0.value()) - low;
    drop((first, last));
    let mut peers = Vec::with_capacity(fresh.len() * draws);
    for (at, (entity, _)) in fresh.iter().enumerate() {
        let mut drawn = HashSet::with_capacity(draws);
        for index in (0u32..).take(draws) {
            let spread = u128::from_be_bytes(pair_key(entity.to_bytes(), batch, index));
            let key = low + span.checked_add(1).map_or(spread, |width| spread % width);
            let Some(entry) = pointers.range(key.to_be_bytes()..)?.next() else {
                continue;
            };
            let (peer, pointer) = entry?;
            let peer = EntityId::from_bytes(peer.value());
            let pointer = EntityVectorPointer::decode(pointer.value())?;
            if peer == *entity || pointer.model != model || !drawn.insert(peer) {
                continue;
            }
            let live = entity_identity_get_inside_wtxn(txn, peer)?
                .is_some_and(|row| row.scope() == scope && is_live(&row));
            let key_held = match pointer.subject {
                Some(subject) => keys.holds_subject(subject),
                None => keys.holds_space_payload_key(),
            };
            if live && key_held {
                peers.push((at, peer, pointer));
            }
        }
    }
    Ok(peers)
}

/// The cosine of two vectors in [-1, 1]; `None` when either has no
/// direction.
fn cosine(a: &[f32; VECTOR_DIM], b: &[f32; VECTOR_DIM]) -> Option<f32> {
    let (mut dot, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    let norm = (aa * bb).sqrt();
    (norm > 0.0 && norm.is_finite()).then(|| (dot / norm).clamp(-1.0, 1.0) as f32)
}

fn settle(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entry: &EntityVectorEntry,
) -> Result<EntityVectorSettlement, SpaceEntityVectorsError> {
    if txn
        .open_table(QUEUE)?
        .get(entry.entity.to_bytes())?
        .is_none()
    {
        return Ok(EntityVectorSettlement::Stale);
    }
    let live = entity_identity_get_inside_wtxn(txn, entry.entity)?
        .is_some_and(|row| row.scope() == scope && is_live(&row));
    let rendered = if live {
        entity_rendered_name_inside_wtxn(txn, keys, entry.entity)?
    } else {
        None
    };
    let Some(rendered) = rendered else {
        return Ok(EntityVectorSettlement::Retired);
    };
    let EntryContent::Vector {
        sealed_under,
        name,
        vector,
        ..
    } = &entry.content
    else {
        return Ok(EntityVectorSettlement::Requeued);
    };
    if rendered.subject != *sealed_under
        || spelling_tag(keys, txn.tag_generation(scope)?, &rendered.canonical_name)? != *name
    {
        return Ok(EntityVectorSettlement::Requeued);
    }
    Ok(if vector.is_some() {
        EntityVectorSettlement::Stored
    } else {
        EntityVectorSettlement::Erased
    })
}

/// Seals `entries` into frames, one frame per sealing key, and stores each
/// entity's pointer row, replacing any earlier one.
fn store_vectors(
    txn: &WriteTransaction,
    paths: &SpacePaths,
    scope: RowScope,
    keys: &dyn EntityKeys,
    entries: &[&EntityVectorEntry],
) -> Result<(), SpaceEntityVectorsError> {
    if entries.is_empty() {
        return Ok(());
    }
    let crypto = FrameCrypto::new(scope, keys);
    let mut appender =
        FrameAppender::open(paths.clone(), scope.space(), ENTITY_VECTOR_FRAME_CLASS)?;
    let mut placements = Vec::with_capacity(entries.len());
    for entry in entries {
        let EntryContent::Vector {
            sealed_under,
            vector: Some(vector),
            ..
        } = &entry.content
        else {
            continue;
        };
        let key = FrameKey {
            space: scope.space(),
            subject: *sealed_under,
        };
        placements.extend(appender.push(&crypto, key, entity_row_id(entry.entity), **vector)?);
    }
    placements.extend(appender.flush(&crypto)?);
    let placed: BTreeMap<u128, _> = placements.into_iter().map(|p| (p.row_id, p)).collect();
    let mut pointers = txn.open_table(POINTERS)?;
    for entry in entries {
        let EntryContent::Vector {
            sealed_under,
            name,
            model,
            ..
        } = &entry.content
        else {
            continue;
        };
        let placement = placed
            .get(&entity_row_id(entry.entity))
            .ok_or(SpaceEntityVectorsCorruption::FrameRow)?;
        let pointer = VectorPointer::new(
            placement.segment,
            placement.frame_offset,
            placement.row_index,
            if sealed_under.is_some() {
                SealedUnder::Subject
            } else {
                SealedUnder::Space
            },
        )?;
        let row = EntityVectorPointer {
            pointer,
            subject: *sealed_under,
            model: *model,
            name: *name,
        };
        let previous = pointers
            .insert(entry.entity.to_bytes(), row.encode())?
            .map(|row| EntityVectorPointer::decode(row.value()))
            .transpose()?;
        if let Some(previous) = previous {
            unplace(txn, scope, entry.entity, previous.pointer)?;
            mark_reclaim_identity_changed(txn, scope)?;
        }
        place(txn, scope, entry.entity, pointer)?;
    }
    record_resident_cardinality(
        txn,
        scope,
        ResidentCardinality::EntityVectors(pointers.len()?),
    )?;
    Ok(())
}

/// Reads an entity vector receipt only when its owner matches `identity`.
pub fn read_space_entity_vectors_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    batch: [u8; 16],
) -> Result<Option<SpaceEntityVectorsReceipt>, SpaceEntityVectorsError> {
    txn.open_table(RECEIPTS)?
        .get(batch)?
        .map(|v| decode_receipt(v.value(), identity, batch, MAX_ENTITY_VECTORS_PER_RECORD))
        .transpose()
}

// ---------------------------------------------------------------------------
// Warming reader.
// ---------------------------------------------------------------------------

/// One readable stored entity vector.
#[derive(Clone, PartialEq)]
pub struct EntityVectorRow {
    pub entity: EntityId,
    /// The subject whose key seals the vector, `None` for the space key.
    pub sealed_under: Option<SubjectId>,
    pub model_fp: [u8; 16],
    pub vector: [f32; VECTOR_DIM],
}

impl std::fmt::Debug for EntityVectorRow {
    /// Prints shape only; a vector reconstructs the name it embeds.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EntityVectorRow")
            .field("entity", &self.entity)
            .field("sealed_under", &self.sealed_under)
            .field("model_fp", &self.model_fp)
            .finish_non_exhaustive()
    }
}

/// One page of stored entity vectors.
#[derive(Debug, Default)]
pub struct EntityVectorPage {
    pub rows: Vec<EntityVectorRow>,
    /// Where the next page starts; `None` once every pointer was visited.
    pub resume_after: Option<EntityId>,
}

/// Up to `limit` stored vectors of live entities of `scope`, after `after`
/// in entity-id order, opened from the generation's frames under `frames`.
///
/// Entities that are gone, merged or tombstoned, and vectors whose sealing
/// key was destroyed, are skipped but still advance `resume_after`. Each
/// frame is opened at most once per page and its decoded rows are wiped
/// before the next frame opens.
pub fn entity_vector_rows(
    txn: &ReadTransaction,
    frames: &SpacePaths,
    scope: RowScope,
    keys: &dyn SubjectDataKeys,
    after: Option<EntityId>,
    limit: usize,
) -> Result<EntityVectorPage, SpaceEntityVectorsError> {
    if limit == 0 {
        return Ok(EntityVectorPage {
            rows: Vec::new(),
            resume_after: after,
        });
    }
    let mut visited = Vec::with_capacity(limit.min(WARM_PAGE_CAPACITY));
    let mut resume_after = None;
    {
        let pointers = txn.open_table(POINTERS)?;
        let lower = after.map_or(std::ops::Bound::Unbounded, |a| {
            std::ops::Bound::Excluded(a.to_bytes())
        });
        let upper: std::ops::Bound<[u8; 16]> = std::ops::Bound::Unbounded;
        for entry in pointers.range((lower, upper))? {
            let (key, value) = entry?;
            if visited.len() == limit {
                resume_after = visited.last().map(|(entity, _)| *entity);
                break;
            }
            let entity = EntityId::from_bytes(key.value());
            visited.push((entity, EntityVectorPointer::decode(value.value())?));
        }
    }
    let mut wanted: Vec<(EntityId, EntityVectorPointer)> = Vec::with_capacity(visited.len());
    for (entity, pointer) in visited {
        let live = entity_identity_get(txn, entity)?
            .is_some_and(|row| row.scope() == scope && is_live(&row));
        let key_held = match pointer.subject {
            Some(subject) => keys.holds_subject(subject),
            None => keys.holds_space_payload_key(),
        };
        if live && key_held {
            wanted.push((entity, pointer));
        }
    }
    let rows = open_pointed_vectors(frames, scope, keys, wanted)?;
    Ok(EntityVectorPage { rows, resume_after })
}

/// The vectors `wanted` points at, sorted by entity; a vector whose sealing
/// key is gone is left out.
fn open_pointed_vectors(
    frames: &SpacePaths,
    scope: RowScope,
    keys: &dyn SubjectDataKeys,
    mut wanted: Vec<(EntityId, EntityVectorPointer)>,
) -> Result<Vec<EntityVectorRow>, SpaceEntityVectorsError> {
    wanted.sort_by_key(|(entity, p)| (p.pointer.segment, p.pointer.frame_offset, *entity));

    let crypto = FrameCrypto::new(scope, keys);
    let mut rows = Vec::with_capacity(wanted.len());
    let mut segment: Option<(u64, VectorSegment)> = None;
    let mut index = 0;
    while index < wanted.len() {
        let place = wanted[index].1.pointer;
        let end = wanted[index..]
            .iter()
            .position(|(_, p)| {
                (p.pointer.segment, p.pointer.frame_offset) != (place.segment, place.frame_offset)
            })
            .map_or(wanted.len(), |n| index + n);
        if segment
            .as_ref()
            .is_none_or(|(seq, _)| *seq != place.segment)
        {
            let opened = VectorSegment::open_read_only(frames, scope.space(), place.segment)
                .map_err(|error| match error {
                    SegmentError::Io(ref io) if io.kind() == std::io::ErrorKind::NotFound => {
                        SpaceEntityVectorsError::from(SpaceEntityVectorsCorruption::AbsentSegment {
                            segment: place.segment,
                        })
                    }
                    error => error.into(),
                })?;
            segment = Some((place.segment, opened));
        }
        let (_, handle) = segment.as_ref().expect("segment opened above");
        let key = FrameKey {
            space: scope.space(),
            subject: wanted[index].1.subject,
        };
        let body = match open_frame(
            handle,
            &crypto,
            key,
            place.frame_offset,
            ENTITY_VECTOR_FRAME_CLASS,
        ) {
            Ok(body) => Some(body),
            Err(PipelineError::Open { ref source, .. })
                if matches!(
                    source.downcast_ref::<FrameCryptoError>(),
                    Some(FrameCryptoError::NoSubjectKey | FrameCryptoError::NoSpaceKey)
                ) =>
            {
                None
            }
            Err(error) => return Err(error.into()),
        };
        if let Some(mut body) = body {
            let decoded = brain_storage::frames::decode_body(&body);
            body.zeroize();
            let mut decoded = decoded?;
            for (entity, pointer) in &wanted[index..end] {
                let Some(&(row_id, vector)) = decoded.get(usize::from(pointer.pointer.row_index()))
                else {
                    wipe(&mut decoded);
                    return Err(SpaceEntityVectorsCorruption::FrameRow.into());
                };
                if row_id != entity_row_id(*entity) {
                    wipe(&mut decoded);
                    return Err(SpaceEntityVectorsCorruption::FrameRow.into());
                }
                rows.push(EntityVectorRow {
                    entity: *entity,
                    sealed_under: pointer.subject,
                    model_fp: pointer.model,
                    vector,
                });
            }
            wipe(&mut decoded);
        }
        index = end;
    }
    rows.sort_by_key(|row| row.entity.to_bytes());
    Ok(rows)
}

fn wipe(rows: &mut Vec<(u128, [f32; VECTOR_DIM])>) {
    for (id, vector) in rows.iter_mut() {
        id.zeroize();
        vector.zeroize();
    }
    rows.clear();
}

// ---------------------------------------------------------------------------
// Pointer rows.
// ---------------------------------------------------------------------------

/// Where an entity's sealed vector sits, the subject whose key seals it, the
/// model that produced it and the tag of the spelling it embeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EntityVectorPointer {
    pointer: VectorPointer,
    subject: SealedUnderSubject,
    model: [u8; 16],
    name: NameTag,
}

impl EntityVectorPointer {
    fn encode(self) -> [u8; POINTER_ROW_LEN] {
        let mut out = [0; POINTER_ROW_LEN];
        let p = crate::VECTOR_POINTER_BYTES;
        out[..p].copy_from_slice(&self.pointer.to_bytes());
        if let Some(subject) = self.subject {
            out[p..p + 16].copy_from_slice(&subject.to_bytes());
        }
        out[p + 16..p + 32].copy_from_slice(&self.model);
        out[p + 32..].copy_from_slice(&self.name);
        out
    }

    /// Refuses a row whose sealing tag and subject disagree.
    fn decode(raw: [u8; POINTER_ROW_LEN]) -> Result<Self, SpaceEntityVectorsError> {
        let p = crate::VECTOR_POINTER_BYTES;
        let mut pointer = [0; crate::VECTOR_POINTER_BYTES];
        pointer.copy_from_slice(&raw[..p]);
        let pointer = VectorPointer::from_bytes(pointer)?;
        let mut subject = [0; 16];
        subject.copy_from_slice(&raw[p..p + 16]);
        let subject = match (pointer.sealed_under, subject == [0; 16]) {
            (SealedUnder::Subject, false) => Some(SubjectId::from_bytes(subject)),
            (SealedUnder::Space, true) => None,
            _ => return Err(SpaceEntityVectorsCorruption::PointerEncoding.into()),
        };
        let mut model = [0; 16];
        model.copy_from_slice(&raw[p + 16..p + 32]);
        let mut name = [0; NAME_TAG_LEN];
        name.copy_from_slice(&raw[p + 32..]);
        Ok(Self {
            pointer,
            subject,
            model,
            name,
        })
    }
}

fn placement_key(scope: RowScope, entity: EntityId, pointer: VectorPointer) -> PlacementKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        pointer.segment,
        pointer.frame_offset,
        entity.to_bytes(),
    )
}

fn place(
    txn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    pointer: VectorPointer,
) -> Result<(), SpaceEntityVectorsError> {
    if txn
        .open_table(PLACEMENTS)?
        .insert(placement_key(scope, entity, pointer), ())?
        .is_some()
    {
        return Err(SpaceEntityVectorsCorruption::PlacementIndex.into());
    }
    Ok(())
}

fn unplace(
    txn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    pointer: VectorPointer,
) -> Result<(), SpaceEntityVectorsError> {
    if txn
        .open_table(PLACEMENTS)?
        .remove(placement_key(scope, entity, pointer))?
        .is_none()
    {
        return Err(SpaceEntityVectorsCorruption::PlacementIndex.into());
    }
    Ok(())
}

/// One entity row a frame holds: the entity, its pointer, and the subject
/// whose key seals the frame (`None` for the space payload key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntityVectorPlacement {
    pub entity: EntityId,
    pub pointer: VectorPointer,
    pub sealed_under: Option<SubjectId>,
}

/// The rows within one frame interval, and the first placement beyond the
/// frame row capacity.
pub type EntityFrameRows = (Vec<EntityVectorPlacement>, Option<VectorPointer>);

/// Position-ordered lookups over one space's entity vector pointers in a
/// single snapshot.
pub struct EntityVectorPlacements<'txn> {
    placements: ReadOnlyTable<PlacementKey, ()>,
    pointers: ReadOnlyTable<[u8; 16], [u8; POINTER_ROW_LEN]>,
    scope: RowScope,
    snapshot: PhantomData<&'txn ReadTransaction>,
}

/// Opens the entity vector placements of `scope` in `txn`'s snapshot.
pub fn entity_vector_placements(
    txn: &ReadTransaction,
    scope: RowScope,
) -> Result<EntityVectorPlacements<'_>, SpaceEntityVectorsError> {
    Ok(EntityVectorPlacements {
        placements: txn.open_table(PLACEMENTS)?,
        pointers: txn.open_table(POINTERS)?,
        scope,
        snapshot: PhantomData,
    })
}

impl EntityVectorPlacements<'_> {
    /// The lowest segment in `from..=through` an entity pointer names.
    pub fn first_segment(
        &self,
        from: u64,
        through: u64,
    ) -> Result<Option<u64>, SpaceEntityVectorsError> {
        if from > through {
            return Ok(None);
        }
        Ok(self.first_key(from, 0, through)?.map(|key| key.2))
    }

    /// The highest segment any entity pointer names.
    pub fn last_segment(&self) -> Result<Option<u64>, SpaceEntityVectorsError> {
        let (namespace, space) = (self.scope.namespace_id, self.scope.space_id_bytes);
        let start = (namespace, space, 0, 0, [0; 16]);
        let end = (namespace, space, u64::MAX, u64::MAX, [u8::MAX; 16]);
        Ok(self
            .placements
            .range(start..=end)?
            .next_back()
            .transpose()?
            .map(|(key, _)| key.value().2))
    }

    /// The first entity pointer at or after `offset` in `segment`.
    pub fn first_at_or_after(
        &self,
        segment: u64,
        offset: u64,
    ) -> Result<Option<VectorPointer>, SpaceEntityVectorsError> {
        match self.first_key(segment, offset, segment)? {
            Some(key) => Ok(Some(self.require(key)?.pointer)),
            None => Ok(None),
        }
    }

    /// The entity rows placed in `segment` at offsets `start..end`, at most
    /// the frame row bound of them, and the first placement past that bound.
    pub fn frame_rows(
        &self,
        segment: u64,
        start: u64,
        end: u64,
    ) -> Result<EntityFrameRows, SpaceEntityVectorsError> {
        let mut rows = Vec::new();
        if start >= end {
            return Ok((rows, None));
        }
        let (namespace, space) = (self.scope.namespace_id, self.scope.space_id_bytes);
        let range =
            (namespace, space, segment, start, [0; 16])..(namespace, space, segment, end, [0; 16]);
        for entry in self.placements.range(range)?.take(FRAME_MAX_ROWS + 1) {
            let placement = self.require(entry?.0.value())?;
            if rows.len() == FRAME_MAX_ROWS {
                return Ok((rows, Some(placement.pointer)));
            }
            rows.push(placement);
        }
        Ok((rows, None))
    }

    fn first_key(
        &self,
        segment: u64,
        offset: u64,
        through: u64,
    ) -> Result<Option<PlacementKey>, SpaceEntityVectorsError> {
        let (namespace, space) = (self.scope.namespace_id, self.scope.space_id_bytes);
        let start = (namespace, space, segment, offset, [0; 16]);
        let end = (namespace, space, through, u64::MAX, [u8::MAX; 16]);
        Ok(self
            .placements
            .range(start..=end)?
            .next()
            .transpose()?
            .map(|(key, _)| key.value()))
    }

    /// The pointer row an index entry names; an entry whose row is absent or
    /// names another position is corruption.
    fn require(&self, key: PlacementKey) -> Result<EntityVectorPlacement, SpaceEntityVectorsError> {
        let entity = EntityId::from_bytes(key.4);
        let row = self
            .pointers
            .get(key.4)?
            .map(|row| EntityVectorPointer::decode(row.value()))
            .transpose()?
            .ok_or(SpaceEntityVectorsCorruption::PlacementIndex)?;
        if placement_key(self.scope, entity, row.pointer) != key {
            return Err(SpaceEntityVectorsCorruption::PlacementIndex.into());
        }
        Ok(EntityVectorPlacement {
            entity,
            pointer: row.pointer,
            sealed_under: row.subject,
        })
    }
}

/// `entity`'s pointer row in `txn`'s snapshot, if it has one.
pub fn entity_vector_pointer(
    txn: &ReadTransaction,
    entity: EntityId,
) -> Result<Option<EntityVectorPlacement>, SpaceEntityVectorsError> {
    let pointers = txn.open_table(POINTERS)?;
    let row = pointers
        .get(entity.to_bytes())?
        .map(|row| EntityVectorPointer::decode(row.value()))
        .transpose()?;
    Ok(row.map(|row| EntityVectorPlacement {
        entity,
        pointer: row.pointer,
        sealed_under: row.subject,
    }))
}

/// Moves `entity`'s vector to `new` in `txn`, keeping its sealing subject,
/// model and spelling tag. The caller has checked that the pointer row is
/// unchanged since it planned the move, and has made the frame at `new`
/// durable with the same row sealed under the same key and frame class.
/// Refuses a move that changes the sealing variant.
pub fn entity_vector_pointer_relocate(
    txn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    new: VectorPointer,
) -> Result<(), SpaceEntityVectorsError> {
    let mut pointers = txn.open_table(POINTERS)?;
    let current = pointers
        .get(entity.to_bytes())?
        .map(|row| EntityVectorPointer::decode(row.value()))
        .transpose()?
        .ok_or(SpaceEntityVectorsCorruption::PlacementIndex)?;
    if new.sealed_under != current.pointer.sealed_under {
        return Err(SpaceEntityVectorsCorruption::PointerEncoding.into());
    }
    let previous = current.pointer;
    let row = EntityVectorPointer {
        pointer: new,
        ..current
    };
    pointers.insert(entity.to_bytes(), row.encode())?;
    drop(pointers);
    unplace(txn, scope, entity, previous)?;
    place(txn, scope, entity, new)
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

fn is_live(row: &EntityMetadata) -> bool {
    row.merged_into().is_none() && !row.is_tombstoned()
}

fn entity_row_id(entity: EntityId) -> u128 {
    u128::from_be_bytes(entity.to_bytes())
}

/// A keyed tag of the exact canonical spelling a vector embeds; it confirms
/// no guessed spelling to a reader without the tag key.
fn spelling_tag(
    keys: &dyn NameTagKey,
    generation: TagGeneration,
    spelling: &str,
) -> Result<NameTag, SpaceEntityVectorsError> {
    let mut preimage = String::with_capacity(SPELLING_TAG_DOMAIN.len() + spelling.len());
    preimage.push_str(SPELLING_TAG_DOMAIN);
    preimage.push_str(spelling);
    let tag = keys
        .name_tag(generation, SPELLING_TAG_TYPE, &preimage)
        .map_err(SpaceEntityVectorsError::NameTag);
    preimage.zeroize();
    tag
}

fn put_sealed_under(out: &mut Vec<u8>, sealed_under: SealedUnderSubject) {
    match sealed_under {
        Some(subject) => {
            out.push(SEALED_SUBJECT);
            out.extend_from_slice(&subject.to_bytes());
        }
        None => out.push(SEALED_SPACE),
    }
}

fn vector_bytes(vector: &[f32; VECTOR_DIM]) -> Vec<u8> {
    let mut out = Vec::with_capacity(VECTOR_BYTES);
    for v in vector {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn vector_from_bytes(bytes: &[u8]) -> Option<Box<[f32; VECTOR_DIM]>> {
    if bytes.len() != VECTOR_BYTES {
        return None;
    }
    let mut out = Box::new([0.0f32; VECTOR_DIM]);
    let (lanes, _) = bytes.as_chunks::<4>();
    for (value, lane) in out.iter_mut().zip(lanes) {
        *value = f32::from_le_bytes(*lane);
    }
    Some(out)
}

fn identity_bytes(identity: SpaceIdentity) -> [u8; 48] {
    let mut out = [0u8; 48];
    out[..16].copy_from_slice(identity.namespace().as_bytes());
    out[16..32].copy_from_slice(identity.space().0.as_bytes());
    out[32..].copy_from_slice(identity.generation().as_bytes());
    out
}

fn encode_receipt(receipt: SpaceEntityVectorsReceipt) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(RECEIPT_LEN);
    bytes.extend_from_slice(&RECEIPT_TAG);
    bytes.extend_from_slice(&identity_bytes(receipt.identity));
    bytes.extend_from_slice(&receipt.namespace.raw().to_be_bytes());
    bytes.extend_from_slice(&receipt.batch);
    bytes.extend_from_slice(&receipt.digest);
    bytes.extend_from_slice(&receipt.lsn.raw().to_be_bytes());
    bytes.extend_from_slice(&receipt.entries.to_be_bytes());
    bytes.extend_from_slice(&receipt.stored.to_be_bytes());
    bytes
}

fn decode_receipt(
    bytes: &[u8],
    identity: SpaceIdentity,
    batch: [u8; 16],
    max_entries: usize,
) -> Result<SpaceEntityVectorsReceipt, SpaceEntityVectorsError> {
    let corrupt = || SpaceEntityVectorsError::from(SpaceEntityVectorsCorruption::ReceiptEncoding);
    if bytes.len() != RECEIPT_LEN || bytes[..4] != RECEIPT_TAG {
        return Err(corrupt());
    }
    let mut r = Reader::new(&bytes[4..]);
    let mut id = || r.array::<16>().ok_or_else(corrupt);
    let owner = SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes(id()?),
        brain_core::SpaceId(uuid::Uuid::from_bytes(id()?)),
        uuid::Uuid::from_bytes(id()?),
    )
    .map_err(|_| corrupt())?;
    if owner != identity {
        return Err(SpaceEntityVectorsCorruption::WrongOwner.into());
    }
    let namespace = NamespaceId::from(r.u32().ok_or_else(corrupt)?);
    if r.array::<16>().ok_or_else(corrupt)? != batch {
        return Err(corrupt());
    }
    let digest = r.array::<32>().ok_or_else(corrupt)?;
    let lsn = Lsn(r.u64().ok_or_else(corrupt)?);
    let entries = r.u16().ok_or_else(corrupt)?;
    let stored = r.u16().ok_or_else(corrupt)?;
    if lsn.raw() == 0 || entries == 0 || usize::from(entries) > max_entries || stored > entries {
        return Err(corrupt());
    }
    Ok(SpaceEntityVectorsReceipt {
        identity: owner,
        namespace,
        batch,
        digest,
        lsn,
        entries,
        stored,
    })
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }
    fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.bytes.split_at_checked(n)?;
        self.bytes = rest;
        Some(head)
    }
    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.bytes.split_first_chunk::<N>()?;
        self.bytes = rest;
        Some(*head)
    }
    fn u8(&mut self) -> Option<u8> {
        self.array::<1>().map(|[b]| b)
    }
    fn u16(&mut self) -> Option<u16> {
        self.array().map(u16::from_be_bytes)
    }
    fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_be_bytes)
    }
    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_be_bytes)
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::space_derivation::{
        commit_space_derivation, DerivationOrigin, DerivationSettlement, DerivedEntity,
        DerivedGraph, QualifiedName, SpaceDerivation,
    };
    use crate::tables::entity::ENTITIES_TABLE;
    use crate::tables::entity_mention::InMemoryEntityKeys;
    use brain_core::{RequestId, SessionId, SpaceId};
    use brain_storage::NamespaceUuid;

    const NAMESPACE: NamespaceId = NamespaceId(7);
    const ALICE: SubjectId = SubjectId::from_bytes([0x22; 16]);
    const AT: u64 = 1_700_000_000_000_000_000;
    const MODEL: [u8; 16] = [0x4D; 16];

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([0x17; 16]),
        )
        .unwrap()
    }

    fn scope() -> RowScope {
        RowScope::new(NAMESPACE, identity().space())
    }

    fn keys() -> InMemoryEntityKeys {
        let mut keys = InMemoryEntityKeys::new([0x5A; 32]);
        keys.admit_subject(ALICE, [0x33; 32]);
        keys
    }

    fn entity_id(id: u8) -> EntityId {
        EntityId::from_bytes([id; 16])
    }

    fn vector(seed: f32) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        for (i, lane) in v.iter_mut().enumerate() {
            *lane = seed + i as f32 / 1024.0;
        }
        v
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        db: crate::MetadataDb,
        frames: SpacePaths,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::test_support::open_fixture_store(
            dir.path().join("records.redb"),
            NAMESPACE.raw(),
        );
        let frames = SpacePaths::at(dir.path().join("ns"), identity().space());
        std::fs::create_dir_all(frames.vectors()).unwrap();
        Fixture {
            _dir: dir,
            db,
            frames,
        }
    }

    /// Creates `name` as entity `id` through a request derivation, sealed
    /// under `subject`, or under the space payload key for `None`.
    fn create(f: &Fixture, id: u8, name: &str, subject: Option<SubjectId>, lsn: u64) {
        let request = lsn as u8;
        let graph = DerivedGraph::new(
            vec![DerivedEntity::new(
                entity_id(id),
                QualifiedName::parse("acme:Organization").unwrap(),
                name.into(),
                Vec::new(),
                0.9,
            )
            .unwrap()],
            vec![],
            vec![],
        )
        .unwrap();
        let derivation = {
            let settlement = DerivationSettlement::Graph(graph);
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Request {
                    request_id: RequestId(uuid::Uuid::from_bytes([request; 16])),
                    request_digest: [request; 32],
                },
                subject,
                SessionId(4),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    AT + lsn,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap();
        commit_space_derivation(
            f.db.statement_write_txn().unwrap(),
            &derivation,
            &keys(),
            Lsn(lsn),
        )
        .unwrap();
    }

    fn queue(f: &Fixture, keys: &InMemoryEntityKeys) -> Vec<EmbedCandidate> {
        entity_embed_queue(&f.db.read_txn().unwrap(), keys, usize::MAX).unwrap()
    }

    fn queued_ids(f: &Fixture) -> Vec<EntityId> {
        queue(f, &keys())
            .iter()
            .map(EmbedCandidate::entity)
            .collect()
    }

    fn request(candidate: EmbedCandidate) -> EmbedRequest {
        match candidate {
            EmbedCandidate::Embed(request) => request,
            EmbedCandidate::Unnamed(entity) => panic!("{entity:?} is unnamed"),
        }
    }

    fn record(batch: u8, entries: Vec<EntityVectorEntry>) -> SpaceEntityVectors {
        SpaceEntityVectors::new(identity(), NAMESPACE, [batch; 16], AT + 99, entries).unwrap()
    }

    fn commit(
        f: &Fixture,
        sealed: &SealedSpaceEntityVectors,
        keys: &InMemoryEntityKeys,
        lsn: u64,
    ) -> Result<SpaceEntityVectorsApplied, SpaceEntityVectorsError> {
        commit_space_entity_vectors(f.db.write_txn().unwrap(), sealed, keys, &f.frames, Lsn(lsn))
    }

    fn rows(f: &Fixture, keys: &InMemoryEntityKeys) -> Vec<EntityVectorRow> {
        entity_vector_rows(
            &f.db.read_txn().unwrap(),
            &f.frames,
            scope(),
            keys,
            None,
            usize::MAX,
        )
        .unwrap()
        .rows
    }

    fn pointer(f: &Fixture, entity: EntityId) -> Option<EntityVectorPointer> {
        let rtxn = f.db.read_txn().unwrap();
        let table = rtxn.open_table(POINTERS).unwrap();
        let row = table.get(entity.to_bytes()).unwrap().map(|v| v.value());
        row.map(|raw| EntityVectorPointer::decode(raw).unwrap())
    }

    fn settlements(applied: &SpaceEntityVectorsApplied) -> Vec<EntityVectorSettlement> {
        applied.settlements().iter().map(|(_, s)| *s).collect()
    }

    #[test]
    fn space_entity_vectors_seal_and_open_round_trip_under_each_key() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        let mut candidates = queue(&f, &keys()).into_iter();
        let alice = request(candidates.next().unwrap());
        let acme = request(candidates.next().unwrap());
        assert_eq!(alice.spelling(), "Alice Johnson");
        assert_eq!(alice.sealed_under(), Some(ALICE));
        assert_eq!(acme.spelling(), "Acme Corporation");
        assert_eq!(
            acme.sealed_under(),
            None,
            "a tenant mention seals under the space key"
        );
        let plain = record(
            1,
            vec![
                alice.into_entry(MODEL, &vector(0.1)).unwrap(),
                acme.into_entry(MODEL, &vector(0.2)).unwrap(),
                EntityVectorEntry::unnamed(entity_id(0x43)).unwrap(),
            ],
        );
        let sealed = plain.clone().seal(&keys()).unwrap();
        assert!(
            !sealed
                .body()
                .windows(16)
                .any(|w| w == &vector_bytes(&vector(0.1))[..16]),
            "no plaintext vector bytes in the body"
        );
        let opened = SealedSpaceEntityVectors::open(
            identity(),
            NAMESPACE,
            [1; 16],
            AT + 99,
            sealed.body(),
            &keys(),
        )
        .unwrap();
        assert_eq!(opened.record(), &plain);
        assert_eq!(opened.body(), sealed.body());
        assert_eq!(opened.record().entries()[0].vector(), Some(&vector(0.1)));
        assert_eq!(opened.record().entries()[1].sealed_under(), None);
        assert!(opened.record().entries()[2].is_unnamed());
    }

    #[test]
    fn space_entity_vectors_open_refuses_wrong_key_aad_and_tampering() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        let alice = request(queue(&f, &keys()).remove(0));
        let sealed = record(1, vec![alice.into_entry(MODEL, &vector(0.1)).unwrap()])
            .seal(&keys())
            .unwrap();
        let open = |identity, batch: [u8; 16], body: &[u8], keys: &InMemoryEntityKeys| {
            SealedSpaceEntityVectors::open(identity, NAMESPACE, batch, AT + 99, body, keys)
        };

        assert!(matches!(
            open(
                identity(),
                [1; 16],
                &sealed.body()[..sealed.body().len() - 1],
                &keys()
            ),
            Err(SpaceEntityVectorsError::Invalid(
                SpaceEntityVectorsInvalid::BodyEncoding
            ))
        ));

        let mut other_key = InMemoryEntityKeys::new([0x5A; 32]);
        other_key.admit_subject(ALICE, [0x34; 32]);
        assert!(matches!(
            open(identity(), [1; 16], sealed.body(), &other_key),
            Err(SpaceEntityVectorsError::Unreadable)
        ));
        let other_generation = SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([0x18; 16]),
        )
        .unwrap();
        assert!(matches!(
            open(other_generation, [1; 16], sealed.body(), &keys()),
            Err(SpaceEntityVectorsError::Unreadable)
        ));
        // The model fingerprint is bound into the entry's associated data.
        let mut swapped = sealed.body().to_vec();
        let model_at = 2 + 16 + 1 + 1 + 16;
        swapped[model_at] ^= 1;
        assert!(matches!(
            open(identity(), [1; 16], &swapped, &keys()),
            Err(SpaceEntityVectorsError::Unreadable)
        ));
        let mut trailing = sealed.body().to_vec();
        trailing.push(0);
        assert!(matches!(
            open(identity(), [1; 16], &trailing, &keys()),
            Err(SpaceEntityVectorsError::Invalid(
                SpaceEntityVectorsInvalid::BodyEncoding
            ))
        ));
        let mut destroyed = keys();
        destroyed.destroy_subject(ALICE);
        let erased = open(identity(), [1; 16], sealed.body(), &destroyed).unwrap();
        assert_eq!(
            erased.record().entries()[0].vector(),
            None,
            "a destroyed key opens the entry with no vector"
        );
        assert!(matches!(
            erased.record().clone().seal(&keys()),
            Err(SpaceEntityVectorsError::Unreadable)
        ));
    }

    #[test]
    fn applying_a_vector_folds_its_cosine_to_a_stored_peer_into_the_name_calibration() {
        use brain_core::similarity_calibration::SimilarityPopulation;
        let calibration = |f: &Fixture| {
            crate::read_calibration(
                &f.db.read_txn().unwrap(),
                MODEL,
                SimilarityPopulation::EntityName,
            )
            .unwrap()
        };
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        let first = request(queue(&f, &keys()).remove(0))
            .into_entry(MODEL, &vector(0.1))
            .unwrap();
        let sealed = record(1, vec![first]).seal(&keys()).unwrap();
        commit(&f, &sealed, &keys(), 20).unwrap();
        // The first vector has no stored peer to measure against.
        assert_eq!(calibration(&f).observed(), 0);

        create(&f, 0x42, "Acme Corporation", None, 3);
        let second = request(queue(&f, &keys()).remove(0))
            .into_entry(MODEL, &vector(0.2))
            .unwrap();
        let sealed = record(2, vec![second]).seal(&keys()).unwrap();
        commit(&f, &sealed, &keys(), 21).unwrap();
        // Every draw lands on the one stored peer, measured once.
        assert_eq!(calibration(&f).observed(), 1);

        // An exact repeat hits the receipt and folds nothing more.
        commit(&f, &sealed, &keys(), 22).unwrap();
        assert_eq!(calibration(&f).observed(), 1);
        // One pair is far from the sample a judgement needs.
        assert!(!calibration(&f).related(1.0));
    }

    #[test]
    fn stored_vectors_read_while_a_later_frame_is_still_being_appended() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        let entries: Vec<_> = queue(&f, &keys())
            .into_iter()
            .zip([0.1, 0.2])
            .map(|(c, seed)| request(c).into_entry(MODEL, &vector(seed)).unwrap())
            .collect();
        let sealed = record(1, entries).seal(&keys()).unwrap();
        commit(&f, &sealed, &keys(), 20).unwrap();
        let segment = pointer(&f, entity_id(0x41)).unwrap().pointer.segment;
        let path = f.frames.vector_segment(segment);
        // A writer mid-append has put a frame's nonce and part of its length
        // on disk, and no record names that frame yet.
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        std::io::Write::write_all(
            &mut file,
            &[7; brain_storage::frames::FRAME_NONCE_BYTES + 2],
        )
        .unwrap();
        drop(file);

        let rows = rows(&f, &keys());
        assert_eq!(
            rows.iter().map(|row| row.entity).collect::<Vec<_>>(),
            [entity_id(0x41), entity_id(0x42)]
        );
        assert_eq!(rows[0].vector, vector(0.1));
        assert_eq!(rows[1].vector, vector(0.2));
    }

    #[test]
    fn space_entity_vectors_apply_stores_frames_and_removes_queue_rows() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        let entries: Vec<_> = queue(&f, &keys())
            .into_iter()
            .zip([0.1, 0.2])
            .map(|(c, seed)| request(c).into_entry(MODEL, &vector(seed)).unwrap())
            .collect();
        let sealed = record(1, entries).seal(&keys()).unwrap();
        let applied = commit(&f, &sealed, &keys(), 20).unwrap();
        let SpaceEntityVectorsOutcome::Applied(receipt) = *applied.outcome() else {
            panic!("first apply writes rows");
        };
        assert_eq!(
            (receipt.entries(), receipt.stored(), receipt.lsn()),
            (2, 2, Lsn(20))
        );
        assert_eq!(
            settlements(&applied),
            [
                EntityVectorSettlement::Stored,
                EntityVectorSettlement::Stored
            ]
        );
        assert!(queued_ids(&f).is_empty());
        let alice = pointer(&f, entity_id(0x41)).unwrap();
        assert_eq!(alice.subject, Some(ALICE));
        assert_eq!(alice.pointer.sealed_under, SealedUnder::Subject);
        let acme = pointer(&f, entity_id(0x42)).unwrap();
        assert_eq!(acme.subject, None);
        assert_eq!(acme.pointer.sealed_under, SealedUnder::Space);
        assert_eq!(alice.model, MODEL);

        let rows = rows(&f, &keys());
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].entity, entity_id(0x41));
        assert_eq!(rows[0].vector, vector(0.1));
        assert_eq!(rows[0].sealed_under, Some(ALICE));
        assert_eq!(rows[1].entity, entity_id(0x42));
        assert_eq!(rows[1].vector, vector(0.2));
        assert_eq!(rows[1].model_fp, MODEL);

        // The frame is sealed under the entity class only.
        let segment =
            VectorSegment::open_read_only(&f.frames, scope().space(), alice.pointer.segment)
                .unwrap();
        let k = keys();
        let crypto = FrameCrypto::new(scope(), &k);
        let key = FrameKey {
            space: scope().space(),
            subject: Some(ALICE),
        };
        assert!(open_frame(
            &segment,
            &crypto,
            key,
            alice.pointer.frame_offset,
            "memory_embedding"
        )
        .is_err());

        let rtxn = f.db.read_txn().unwrap();
        assert_eq!(
            read_space_entity_vectors_receipt(&rtxn, identity(), [1; 16]).unwrap(),
            Some(receipt)
        );
        let next = rtxn
            .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap()
            .get(())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(next, 21);
    }

    #[test]
    fn space_entity_vectors_erased_subject_drops_orphaned_and_its_own_sealed_rows() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        create(&f, 0x43, "Priya Patel", Some(ALICE), 4);
        let entries: Vec<_> = queue(&f, &keys())
            .into_iter()
            .zip([0.1, 0.2, 0.3])
            .map(|(c, seed)| request(c).into_entry(MODEL, &vector(seed)).unwrap())
            .collect();
        commit(&f, &record(1, entries).seal(&keys()).unwrap(), &keys(), 20).unwrap();
        create(&f, 0x44, "Zed", Some(ALICE), 5);
        assert_eq!(queued_ids(&f), [entity_id(0x44)]);

        let drop = |orphaned: &[EntityId], renamed: &[EntityId]| {
            let txn = f.db.write_txn().unwrap();
            let dropped =
                drop_erased_subject_entity_vectors(&txn, scope(), ALICE, orphaned, renamed, AT)
                    .unwrap();
            txn.commit().unwrap();
            dropped
        };
        let orphaned = [entity_id(0x43), entity_id(0x44)];
        let renamed = [entity_id(0x41), entity_id(0x42)];
        assert_eq!(
            drop(&orphaned, &renamed),
            [entity_id(0x43), entity_id(0x41)]
        );
        assert_eq!(pointer(&f, entity_id(0x41)), None);
        assert_eq!(pointer(&f, entity_id(0x43)), None);
        assert_eq!(pointer(&f, entity_id(0x42)).unwrap().subject, None);
        assert_eq!(queued_ids(&f), [entity_id(0x41)]);
        let rows = rows(&f, &keys());
        assert_eq!(
            rows.iter().map(|row| row.entity).collect::<Vec<_>>(),
            [entity_id(0x42)]
        );
        let placed: Vec<[u8; 16]> = {
            let rtxn = f.db.read_txn().unwrap();
            let table = rtxn.open_table(PLACEMENTS).unwrap();
            let placed = table
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().0.value().4)
                .collect();
            placed
        };
        assert_eq!(placed, [entity_id(0x42).to_bytes()]);
        assert!(drop(&orphaned, &renamed).is_empty());
        assert_eq!(queued_ids(&f), [entity_id(0x41)]);
    }

    #[test]
    fn space_entity_vectors_repeat_is_exact_and_different_body_is_corruption() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        let alice = request(queue(&f, &keys()).remove(0));
        let plain = record(1, vec![alice.into_entry(MODEL, &vector(0.1)).unwrap()]);
        let sealed = plain.clone().seal(&keys()).unwrap();
        let first = commit(&f, &sealed, &keys(), 20).unwrap();
        let before = pointer(&f, entity_id(0x41));
        let repeat = commit(&f, &sealed, &keys(), 21).unwrap();
        assert_eq!(
            repeat.outcome(),
            &SpaceEntityVectorsOutcome::ExactRepeat(*first.outcome().receipt())
        );
        assert!(repeat.settlements().is_empty());
        assert_eq!(pointer(&f, entity_id(0x41)), before);
        let resealed = plain.seal(&keys()).unwrap();
        assert_ne!(
            resealed.body(),
            sealed.body(),
            "every seal draws a fresh nonce"
        );
        assert!(matches!(
            commit(&f, &resealed, &keys(), 22),
            Err(SpaceEntityVectorsError::Corruption(
                SpaceEntityVectorsCorruption::ConflictingRepeat
            ))
        ));
        assert_eq!(pointer(&f, entity_id(0x41)), before);
    }

    const MEMORY_CLASS: &str = "memory_embedding";

    /// Seals one memory vector into its own space-key frame; a live memory
    /// also gets its row and pointer.
    fn memory_frame(f: &Fixture, n: u64, live: bool) -> brain_core::MemoryId {
        let id = brain_core::MemoryId::pack(0, n, 0);
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let key = FrameKey {
            space: scope().space(),
            subject: None,
        };
        let mut appender =
            FrameAppender::open(f.frames.clone(), scope().space(), MEMORY_CLASS).unwrap();
        let mut placed = appender
            .push(&crypto, key, id.raw(), vector(n as f32))
            .unwrap();
        placed.extend(appender.flush(&crypto).unwrap());
        drop(appender);
        if live {
            let placement = placed[0];
            let row = crate::tables::memory::MemoryMetadata::new_active(
                id,
                NAMESPACE,
                scope().space(),
                SessionId(4),
                id.slot(),
                id.version(),
                None,
                brain_core::TrustTier::Observed,
                brain_core::MemoryKind::Episodic,
                [0; 16],
                0.5,
                4,
                1,
            );
            let txn = f.db.write_txn().unwrap();
            txn.open_table(crate::tables::memory::MEMORIES_TABLE)
                .unwrap()
                .insert(id.to_be_bytes(), row)
                .unwrap();
            let pointer = VectorPointer::new(
                placement.segment,
                placement.frame_offset,
                placement.row_index,
                SealedUnder::Space,
            )
            .unwrap();
            crate::memory_vector_pointer_put(&txn, id, pointer).unwrap();
            txn.commit().unwrap();
        }
        id
    }

    #[test]
    fn space_entity_vectors_survive_frame_reclaim_beside_memory_frames() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        let live_memory = memory_frame(&f, 1, true);
        memory_frame(&f, 2, false);
        // One record seals one frame per key: Alice under her subject key,
        // Acme under the space key.
        let entries: Vec<_> = queue(&f, &keys())
            .into_iter()
            .zip([0.1, 0.2])
            .map(|(c, seed)| request(c).into_entry(MODEL, &vector(seed)).unwrap())
            .collect();
        commit(&f, &record(1, entries).seal(&keys()).unwrap(), &keys(), 20).unwrap();
        let alice = pointer(&f, entity_id(0x41)).unwrap().pointer;
        let acme = pointer(&f, entity_id(0x42)).unwrap().pointer;
        assert_eq!(alice.segment, acme.segment);
        assert_ne!(alice.frame_offset, acme.frame_offset);

        // Alice is tombstoned and her queued entry retires her pointer, so
        // her frame is dead.
        let txn = f.db.write_txn().unwrap();
        crate::entity::ops::entity_tombstone(&txn, &keys(), entity_id(0x41)).unwrap();
        txn.open_table(QUEUE)
            .unwrap()
            .insert(entity_id(0x41).to_bytes(), AT)
            .unwrap();
        txn.commit().unwrap();
        let retire = record(
            2,
            vec![EntityVectorEntry::unnamed(entity_id(0x41)).unwrap()],
        )
        .seal(&keys())
        .unwrap();
        let applied = commit(&f, &retire, &keys(), 21).unwrap();
        assert_eq!(settlements(&applied), [EntityVectorSettlement::Retired]);
        assert_eq!(pointer(&f, entity_id(0x41)), None);
        let source = brain_storage::frames::segment::read_tip(&f.frames).unwrap();
        assert_eq!((source.frames, source.rows), (4, 4));

        let first = crate::reclaim_memory_frames(&f.db, scope(), &f.frames, &keys()).unwrap();
        assert!(first.refused_frame.is_none(), "{first:?}");
        assert_eq!(first.frames_dropped_unopened, 2);
        let second = crate::reclaim_memory_frames(&f.db, scope(), &f.frames, &keys()).unwrap();
        assert!(second.space_complete, "{second:?}");
        assert!(!f.frames.vector_segment(source.sequence).exists());

        let tip = brain_storage::frames::segment::read_tip(&f.frames).unwrap();
        assert_eq!((tip.frames, tip.rows), (2, 2), "only the live rows remain");
        let rtxn = f.db.read_txn().unwrap();
        let memory = crate::memory_vector_pointer_get(&rtxn, live_memory)
            .unwrap()
            .unwrap();
        assert_eq!(memory.segment, tip.sequence);
        let segment =
            VectorSegment::open_read_only(&f.frames, scope().space(), tip.sequence).unwrap();
        let key = FrameKey {
            space: scope().space(),
            subject: None,
        };
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let body = open_frame(&segment, &crypto, key, memory.frame_offset, MEMORY_CLASS).unwrap();
        assert_eq!(
            brain_storage::frames::decode_body(&body).unwrap(),
            [(live_memory.raw(), vector(1.0))]
        );
        let acme = pointer(&f, entity_id(0x42)).unwrap().pointer;
        assert_eq!(acme.segment, tip.sequence);
        let rows = rows(&f, &keys);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].entity, entity_id(0x42));
        assert_eq!(rows[0].vector, vector(0.2));
    }

    #[test]
    fn space_entity_vectors_merged_tombstoned_or_gone_entities_are_retired() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        create(&f, 0x43, "Initech", None, 4);
        let entries: Vec<_> = queue(&f, &keys())
            .into_iter()
            .map(|c| request(c).into_entry(MODEL, &vector(0.3)).unwrap())
            .collect();
        let sealed = record(1, entries).seal(&keys()).unwrap();
        let txn = f.db.write_txn().unwrap();
        crate::entity::ops::entity_tombstone(&txn, &keys(), entity_id(0x41)).unwrap();
        {
            let mut entities = txn.open_table(ENTITIES_TABLE).unwrap();
            let mut acme = entities
                .get(entity_id(0x42).to_bytes())
                .unwrap()
                .unwrap()
                .value();
            acme.merged_into_bytes = Some(entity_id(0x43).to_bytes());
            entities.insert(entity_id(0x42).to_bytes(), acme).unwrap();
            entities.remove(entity_id(0x43).to_bytes()).unwrap();
        }
        txn.commit().unwrap();
        assert!(matches!(
            &queue(&f, &keys())[..],
            [
                EmbedCandidate::Unnamed(_),
                EmbedCandidate::Unnamed(_),
                EmbedCandidate::Unnamed(_)
            ]
        ));
        let applied = commit(&f, &sealed, &keys(), 20).unwrap();
        assert_eq!(settlements(&applied), [EntityVectorSettlement::Retired; 3]);
        assert_eq!(applied.outcome().receipt().stored(), 0);
        assert!(queued_ids(&f).is_empty());
        for id in [0x41, 0x42, 0x43] {
            assert_eq!(pointer(&f, entity_id(id)), None);
        }
    }

    #[test]
    fn space_entity_vectors_changed_spelling_or_named_entity_is_requeued() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        let mut candidates = queue(&f, &keys()).into_iter();
        let mut alice = request(candidates.next().unwrap());
        alice.name = spelling_tag(&keys(), crate::TagGeneration::FIRST, "Alice J.").unwrap();
        let wrong_subject = {
            let mut acme = request(candidates.next().unwrap());
            acme.sealed_under = Some(ALICE);
            acme
        };
        let sealed = record(
            1,
            vec![
                alice.into_entry(MODEL, &vector(0.1)).unwrap(),
                wrong_subject.into_entry(MODEL, &vector(0.2)).unwrap(),
            ],
        )
        .seal(&keys())
        .unwrap();
        let applied = commit(&f, &sealed, &keys(), 20).unwrap();
        assert_eq!(settlements(&applied), [EntityVectorSettlement::Requeued; 2]);
        assert_eq!(queued_ids(&f), [entity_id(0x41), entity_id(0x42)]);
        assert_eq!(pointer(&f, entity_id(0x41)), None);

        let unnamed = record(
            2,
            vec![EntityVectorEntry::unnamed(entity_id(0x41)).unwrap()],
        )
        .seal(&keys())
        .unwrap();
        let applied = commit(&f, &unnamed, &keys(), 21).unwrap();
        assert_eq!(settlements(&applied), [EntityVectorSettlement::Requeued]);
        assert_eq!(queued_ids(&f).len(), 2);
    }

    /// A request rebuilt from the spelling a queue read rendered equals that
    /// read's request; one rebuilt from a spelling the entity no longer has
    /// is requeued.
    #[test]
    fn space_entity_vectors_request_rebuilt_from_its_spelling_stores_only_that_spelling() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        let mut candidates = queue(&f, &keys()).into_iter();
        let alice = request(candidates.next().unwrap());
        let rebuilt = EmbedRequest::new(
            &keys(),
            crate::TagGeneration::FIRST,
            alice.entity(),
            alice.spelling().to_owned(),
            alice.sealed_under(),
        )
        .unwrap();
        assert_eq!(rebuilt, alice);
        let stale = EmbedRequest::new(
            &keys(),
            crate::TagGeneration::FIRST,
            entity_id(0x42),
            "Acme Corp".into(),
            None,
        )
        .unwrap();
        let sealed = record(
            1,
            vec![
                rebuilt.into_entry(MODEL, &vector(0.1)).unwrap(),
                stale.into_entry(MODEL, &vector(0.2)).unwrap(),
            ],
        )
        .seal(&keys())
        .unwrap();
        let applied = commit(&f, &sealed, &keys(), 20).unwrap();
        assert_eq!(
            settlements(&applied),
            [
                EntityVectorSettlement::Stored,
                EntityVectorSettlement::Requeued
            ]
        );
        assert_eq!(queued_ids(&f), [entity_id(0x42)]);
    }

    #[test]
    fn space_entity_vectors_erased_key_and_unqueued_entities_store_nothing() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        let alice = request(queue(&f, &keys()).remove(0));
        let sealed = record(1, vec![alice.into_entry(MODEL, &vector(0.1)).unwrap()])
            .seal(&keys())
            .unwrap();
        // The tenant mention keeps Acme named after Alice's key is destroyed.
        let mut destroyed = keys();
        destroyed.destroy_subject(ALICE);
        let replayed = SealedSpaceEntityVectors::open(
            identity(),
            NAMESPACE,
            [1; 16],
            AT + 99,
            sealed.body(),
            &destroyed,
        )
        .unwrap();
        let applied = commit(&f, &replayed, &destroyed, 20).unwrap();
        assert_eq!(settlements(&applied), [EntityVectorSettlement::Retired]);
        assert_eq!(pointer(&f, entity_id(0x41)), None);
        assert_eq!(queued_ids(&f), [entity_id(0x42)]);

        let acme = request(queue(&f, &destroyed).remove(0));
        let gone = record(
            2,
            vec![
                acme.into_entry(MODEL, &vector(0.2)).unwrap(),
                EntityVectorEntry::unnamed(entity_id(0x41)).unwrap(),
            ],
        )
        .seal(&destroyed)
        .unwrap();
        let applied = commit(&f, &gone, &destroyed, 21).unwrap();
        assert_eq!(
            settlements(&applied),
            [
                EntityVectorSettlement::Stored,
                EntityVectorSettlement::Stale
            ]
        );
    }

    #[test]
    fn space_entity_vectors_entry_with_destroyed_key_settles_erased() {
        let f = fixture();
        create(&f, 0x42, "Acme Corporation", None, 3);
        let acme = request(queue(&f, &keys()).remove(0));
        let sealed = record(1, vec![acme.into_entry(MODEL, &vector(0.2)).unwrap()])
            .seal(&keys())
            .unwrap();
        // A key source that names the entity but no longer opens the
        // record's seal: the body was sealed under a payload key since
        // replaced.
        let mut rotated = InMemoryEntityKeys::new([0x5A; 32]);
        rotated.destroy_space();
        let opened = SealedSpaceEntityVectors::open(
            identity(),
            NAMESPACE,
            [1; 16],
            AT + 99,
            sealed.body(),
            &rotated,
        )
        .unwrap();
        assert_eq!(opened.record().entries()[0].vector(), None);
        let txn = f.db.write_txn().unwrap();
        let entry = &opened.record().entries()[0];
        // Against the live keys the canonical spelling still matches, so only
        // the missing vector decides.
        assert_eq!(
            settle(&txn, &keys(), scope(), entry).unwrap(),
            EntityVectorSettlement::Erased
        );
    }

    #[test]
    fn space_entity_vectors_derivation_enqueues_only_entities_without_a_vector() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        assert_eq!(queued_ids(&f), [entity_id(0x41)]);
        let alice = request(queue(&f, &keys()).remove(0));
        let sealed = record(1, vec![alice.into_entry(MODEL, &vector(0.1)).unwrap()])
            .seal(&keys())
            .unwrap();
        commit(&f, &sealed, &keys(), 20).unwrap();
        assert!(queued_ids(&f).is_empty());

        // A later derivation naming the same entity resolves to it and leaves
        // it unqueued; a new entity is queued.
        create(&f, 0x51, "Alice Johnson", Some(ALICE), 21);
        create(&f, 0x44, "Globex", None, 22);
        assert_eq!(queued_ids(&f), [entity_id(0x44)]);

        let txn = f.db.write_txn().unwrap();
        crate::entity::ops::entity_tombstone(&txn, &keys(), entity_id(0x44)).unwrap();
        assert!(!entity_embed_enqueue(&txn, entity_id(0x44), AT).unwrap());
        assert!(!entity_embed_enqueue(&txn, entity_id(0x45), AT).unwrap());
        assert!(!entity_embed_enqueue(&txn, entity_id(0x41), AT).unwrap());
    }

    #[test]
    fn a_queued_entity_keeps_the_earliest_instant_any_write_queued_it_at() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        let instant = |f: &Fixture| {
            let txn = f.db.read_txn().unwrap();
            let at = txn
                .open_table(QUEUE)
                .unwrap()
                .get(entity_id(0x41).to_bytes())
                .unwrap()
                .map(|at| at.value());
            at
        };
        let queued = instant(&f).unwrap();
        let txn = f.db.write_txn().unwrap();
        assert!(!entity_embed_enqueue(&txn, entity_id(0x41), queued + 9).unwrap());
        assert!(!entity_embed_enqueue(&txn, entity_id(0x41), queued - 4).unwrap());
        assert!(!entity_embed_enqueue(&txn, entity_id(0x41), queued - 1).unwrap());
        txn.commit().unwrap();
        assert_eq!(instant(&f), Some(queued - 4));
    }

    #[test]
    fn space_entity_vectors_queue_len_counts_until_every_entry_settles() {
        let f = fixture();
        let len = |f: &Fixture| entity_embed_queue_len(&f.db.read_txn().unwrap()).unwrap();
        assert_eq!(len(&f), 0);
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        assert_eq!(len(&f), 2);

        // A queued entity is not counted twice; an aborted enqueue counts
        // nothing.
        let txn = f.db.write_txn().unwrap();
        assert!(!entity_embed_enqueue(&txn, entity_id(0x41), AT).unwrap());
        txn.open_table(QUEUE)
            .unwrap()
            .insert(entity_id(0x43).to_bytes(), AT)
            .unwrap();
        drop(txn);
        assert_eq!(len(&f), 2);

        let mut candidates = queue(&f, &keys());
        let alice = request(candidates.remove(0));
        let sealed = record(1, vec![alice.into_entry(MODEL, &vector(0.1)).unwrap()])
            .seal(&keys())
            .unwrap();
        commit(&f, &sealed, &keys(), 20).unwrap();
        assert_eq!(len(&f), 1);

        let acme = request(candidates.remove(0));
        let sealed = record(2, vec![acme.into_entry(MODEL, &vector(0.2)).unwrap()])
            .seal(&keys())
            .unwrap();
        commit(&f, &sealed, &keys(), 21).unwrap();
        assert_eq!(len(&f), 0);
    }

    #[test]
    fn space_entity_vectors_check_writes_no_frame() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        let alice = request(queue(&f, &keys()).remove(0));
        let sealed = record(1, vec![alice.into_entry(MODEL, &vector(0.1)).unwrap()])
            .seal(&keys())
            .unwrap();
        let txn = f.db.write_txn().unwrap();
        let checked = check_space_entity_vectors(&txn, &sealed, &keys()).unwrap();
        assert_eq!(settlements(&checked), [EntityVectorSettlement::Stored]);
        drop(txn);
        assert_eq!(
            std::fs::read_dir(f.frames.vectors()).unwrap().count(),
            0,
            "a check seals no frame"
        );
        assert_eq!(queued_ids(&f), [entity_id(0x41)]);
    }

    #[test]
    fn space_entity_vectors_warming_pages_and_skips_destroyed_keys() {
        let f = fixture();
        create(&f, 0x41, "Alice Johnson", Some(ALICE), 2);
        create(&f, 0x42, "Acme Corporation", None, 3);
        create(&f, 0x43, "Initech", None, 4);
        let entries: Vec<_> = queue(&f, &keys())
            .into_iter()
            .zip([0.1, 0.2, 0.3])
            .map(|(c, seed)| request(c).into_entry(MODEL, &vector(seed)).unwrap())
            .collect();
        commit(&f, &record(1, entries).seal(&keys()).unwrap(), &keys(), 20).unwrap();

        let page = |after, keys: &InMemoryEntityKeys| {
            entity_vector_rows(
                &f.db.read_txn().unwrap(),
                &f.frames,
                scope(),
                keys,
                after,
                2,
            )
            .unwrap()
        };
        let first = page(None, &keys());
        assert_eq!(
            first.rows.iter().map(|r| r.entity).collect::<Vec<_>>(),
            [entity_id(0x41), entity_id(0x42)]
        );
        assert_eq!(first.resume_after, Some(entity_id(0x42)));
        let second = page(first.resume_after, &keys());
        assert_eq!(second.rows.len(), 1);
        assert_eq!(second.rows[0].vector, vector(0.3));
        assert_eq!(second.resume_after, None);

        let mut destroyed = keys();
        destroyed.destroy_subject(ALICE);
        let skipped = page(None, &destroyed);
        assert_eq!(
            skipped.rows.iter().map(|r| r.entity).collect::<Vec<_>>(),
            [entity_id(0x42)]
        );
        assert_eq!(skipped.resume_after, Some(entity_id(0x42)));
    }

    #[test]
    fn space_entity_vectors_constructors_refuse_invalid_records() {
        let entry = || EntityVectorEntry::unnamed(entity_id(1)).unwrap();
        let new = |ns, batch, at, entries| {
            SpaceEntityVectors::new(identity(), ns, batch, at, entries).unwrap_err()
        };
        assert_eq!(
            new(NamespaceId::SYSTEM, [1; 16], 1, vec![entry()]),
            SpaceEntityVectorsInvalid::SystemNamespace
        );
        assert_eq!(
            new(NAMESPACE, [0; 16], 1, vec![entry()]),
            SpaceEntityVectorsInvalid::NilBatch
        );
        assert_eq!(
            new(NAMESPACE, [1; 16], 0, vec![entry()]),
            SpaceEntityVectorsInvalid::ZeroTime
        );
        assert_eq!(
            new(NAMESPACE, [1; 16], 1, vec![]),
            SpaceEntityVectorsInvalid::EmptyBatch
        );
        assert_eq!(
            new(NAMESPACE, [1; 16], 1, vec![entry(), entry()]),
            SpaceEntityVectorsInvalid::DuplicateEntity(entity_id(1))
        );
        let many = (1..=17)
            .map(|i| EntityVectorEntry::unnamed(entity_id(i)).unwrap())
            .collect();
        assert_eq!(
            new(NAMESPACE, [1; 16], 1, many),
            SpaceEntityVectorsInvalid::TooManyEntries { len: 17 }
        );
        assert_eq!(
            EntityVectorEntry::unnamed(EntityId::from_bytes([0; 16])).unwrap_err(),
            SpaceEntityVectorsInvalid::NilEntity
        );
        let request = |sealed_under| EmbedRequest {
            entity: entity_id(1),
            spelling: "x".into(),
            sealed_under,
            name: [9; NAME_TAG_LEN],
        };
        assert_eq!(
            request(None).into_entry([0; 16], &vector(0.1)).unwrap_err(),
            SpaceEntityVectorsInvalid::NilModel
        );
        assert_eq!(
            request(Some(SubjectId::from_bytes([0; 16])))
                .into_entry(MODEL, &vector(0.1))
                .unwrap_err(),
            SpaceEntityVectorsInvalid::NilSubject
        );
        let mut nan = vector(0.1);
        nan[7] = f32::NAN;
        assert_eq!(
            request(None).into_entry(MODEL, &nan).unwrap_err(),
            SpaceEntityVectorsInvalid::NonFiniteVector
        );
    }
}
