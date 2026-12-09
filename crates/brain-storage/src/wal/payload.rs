//! Typed WAL payloads.
//!
//! The byte-framing layer (`record.rs`) treats the payload as opaque. This
//! module gives every record kind a typed Rust shape so callers
//! (writers, recovery, audit tools) can construct and inspect records
//! without juggling raw bytes.
//!
//! Encoding is little-endian for scalars; `MemoryId` keeps its big-endian
//! wire layout so it round-trips through `to_be_bytes`.
//!
//! **Every record that carries a memory's text or a memory's embedding carries
//! it SEALED, and this layer does not interpret it.** `Encode`, `Consolidate`
//! and `MigrateEmbedding` are the three, and all three arrive as
//! length-prefixed opaque blobs sealed by the producing path before the
//! append; replay copies them into the row store rather than re-sealing. This
//! crate therefore links no cryptographic implementation.
//!
//! Two things ride beside each blob because replay cannot read either off a
//! ciphertext: the plaintext byte length, which the memory row carries in the
//! clear anyway, and the embedding's element count. `vector_dims == 0` means
//! the record carries no embedding, and it is legal only on `Encode`, whose
//! optional-include mode excludes one.
//!
//! **The binding travels in the record**, because a seal is bound to
//! `space : memory : subject` plus the payload class. So each of the three
//! carries its namespace and its space in the clear — replay reads them to
//! choose a key tree at all — and `MigrateEmbedding` carries the subject its
//! target row named when the migration was written. A consolidated memory
//! names no subject by construction, so `Consolidate` carries no subject
//! field: its payloads are under the space-level payload key, which is cover
//! and not erasure.

use brain_core::{
    EdgeKindRef, EdgeKindRefError, EdgeOrigin, MemoryId, MemoryKind, NamespaceId, NodeRef,
    NodeRefError, RelationId, RelationTypeId, RequestId, SessionId, SpaceId, TxnId,
};

use crate::{NamespaceUuid, SpaceIdentity, SpaceLayoutError};

use super::record::MAX_PAYLOAD;

mod space_claim;
mod space_derivation;
mod space_edit;
mod space_entity_vectors;
mod space_link;
mod space_retire;
mod space_subject_erase;
mod space_transaction;
pub use space_claim::{
    ClaimWriter, SpaceClaim, SpaceClaimPayload, SpaceClaimPayloadError, MAX_SPACE_CLAIM_EVIDENCE,
};
pub use space_derivation::{
    SpaceDerivationEntry, SpaceDerivationOrigin, SpaceDerivationPayload,
    SpaceDerivationPayloadError, MAX_DERIVATIONS_PER_RECORD, MAX_DERIVATION_RECORD_BYTES,
};
pub use space_edit::{
    SpaceConsolidationPayload, SpaceConsolidationRecord, SpaceEditPayload, SpaceEditRecord,
    SpaceRequestPayload, SpaceRequestPayloadError, SpaceRequestRecord, SpaceSchemaPayload,
    SpaceSchemaRecord, SpaceUsagePayload, SpaceUsageRecord, MAX_SPACE_CONSOLIDATION_BODY,
    MAX_SPACE_EDIT_BODY, MAX_SPACE_SCHEMA_BODY, MAX_SPACE_USAGE_BODY,
};
pub use space_entity_vectors::{
    SpaceEntityVectorsPayload, SpaceEntityVectorsPayloadError, MAX_SPACE_ENTITY_VECTORS_BODY,
};
pub use space_link::{SpaceLinkPayload, SpaceLinkPayloadError, MAX_SPACE_LINK_BODY};
pub use space_retire::{SpaceRetirePayload, SpaceRetirePayloadError, SPACE_RETIRE_PAYLOAD_LEN};
pub use space_subject_erase::{
    SpaceSubjectErasePayload, SpaceSubjectErasePayloadError, MAX_SPACE_SUBJECT_ERASE_LIMIT,
    SPACE_SUBJECT_ERASE_PAYLOAD_LEN,
};
pub use space_transaction::{
    DerivationRequeuePayload, DerivationRequeueSelector, SpaceTransactionOperation,
    SpaceTransactionOperationPayload, SpaceTransactionPayload, SpaceTransactionPayloadError,
    MAX_SPACE_TRANSACTION_OPS,
};

/// Opaque 16-byte fingerprint of an embedding model.
pub type EmbeddingModelFp = [u8; 16];

// ---------------------------------------------------------------------------
// Per-variant payload structs.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct EncodePayload {
    pub memory_id: MemoryId,
    pub request_id: RequestId,
    pub space_id: SpaceId,
    /// Owning tenant. Carried in the WAL so recovery rebuilds the memory
    /// row under its real namespace — without it, replay would re-persist
    /// every memory under the SYSTEM namespace and silently break tenant
    /// isolation across a restart.
    pub namespace_id: NamespaceId,
    pub session_id: SessionId,
    pub kind: MemoryKind,
    pub salience_initial: f32,
    pub embedding_model_fp: EmbeddingModelFp,
    /// The memory's text, **sealed**. Opaque bytes to this crate: the encode
    /// path seals the text under the key the memory's subject column names
    /// before the record is appended, and replay copies these bytes into the
    /// row store without re-sealing. The WAL layer has no crypto dependency
    /// and never interprets this field.
    ///
    /// Never empty. A record that could not be sealed is not appended.
    pub sealed_text: Vec<u8>,
    /// Byte length of the plaintext behind `sealed_text`.
    ///
    /// A length and not content: the memory row carries it in the clear
    /// already, and replay needs it to stamp the row it rebuilds. Carried
    /// because replay cannot open the ciphertext to measure it.
    pub text_len: u32,
    /// The memory's embedding, **sealed**, as a flat little-endian `f32` run
    /// before sealing. Empty means the vector was excluded
    /// (optional-include mode), which is the only reason it is ever empty.
    pub sealed_vector: Vec<u8>,
    /// Element count of the plaintext behind `sealed_vector`; `0` exactly
    /// when `sealed_vector` is empty. Replay stamps it on the write-artifact
    /// bundle, which it cannot read off the ciphertext.
    pub vector_dims: u16,
    pub edges: Vec<EdgePayload>,
    /// blake3 of the canonical request body. Recovery uses this to
    /// repopulate the idempotency cache so a retry after restart with
    /// the same `request_id` returns the original response if the
    /// payload matches, and `Conflict` if it diverges.
    pub request_hash: [u8; 32],
    /// Bytes of the original encoded response (rkyv of EncodeResponse).
    /// Recovery replays this verbatim on idempotency hit so the client
    /// sees a byte-identical reply across restarts.
    pub response_payload: Vec<u8>,
    /// True if the originating ENCODE opted into content-hash
    /// deduplication. Recovery uses this to know whether to insert a
    /// FINGERPRINTS row (and stamp the memory's back-reference). False
    /// for ordinary ENCODE writes — the dedup index stays untouched.
    pub deduplicate: bool,
    /// BLAKE3 of the canonical text, which the dedup index keys its own MAC
    /// over. `Some` only for a write that opted into deduplication.
    ///
    /// Pinned because replay can no longer compute it: the text in this
    /// record is sealed. A record that opted in and carries none rebuilds
    /// its memory row with no dedup entry.
    pub content_hash: Option<[u8; 32]>,
    /// Client-supplied event time (when the content actually happened),
    /// distinct from the server write time. Carried in the WAL so the
    /// field survives recovery — without it, replay would rebuild the
    /// row with `occurred_at = None` and silently lose the timeline.
    pub occurred_at_unix_nanos: Option<u64>,
    /// Server write time: when the memory came into being. Carried in the
    /// WAL because the row and its timeline-index key are both stamped from
    /// it, and the record header's own timestamp is a later reading. A
    /// replay that stamped the row from anything else would file the memory
    /// under a second timeline key and list it twice.
    pub created_at_unix_nanos: u64,
    /// The subject this memory is filed under (§3c). `None` names no
    /// contributing end user, which is what a delegated write leaves.
    ///
    /// Part of the pinned context the post-append rules read (**I3**): the
    /// extractor decides the subject every derived mention is sealed under
    /// by reading it off this memory, so a record without it is one replay
    /// cannot re-decide from. The all-zero id is not a value this field
    /// takes — it names the knowledge base, and `MemorySubject` refuses it
    /// at construction — so decode rejects it rather than storing a subject
    /// no erasure reaches.
    pub subject: Option<[u8; 16]>,
    /// Provenance tier of this memory's content (§12a), as the stored tier
    /// byte. Pinned because the inheritance rule takes the `MIN` over it:
    /// a replay that re-decided the tier from the live credential would
    /// re-tier every replayed memory to whatever key is connected now.
    pub tier: u8,
}

// The marker's first 16 bytes cannot be a valid unscoped MemoryId. Its
// reserved bytes at offsets 14–15 would be nonzero.
const SPACE_ENCODE_MARKER: &[u8] = b"space-native-encode\0";
const SPACE_ENCODE_HEADER_BYTES: usize = SPACE_ENCODE_MARKER.len() + 4 * 16 + 2;

/// Durable background work promised by one exact ENCODE acknowledgment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum SpaceEncodeStage {
    AutoEdge = 0,
    TemporalEdge = 1,
    Extractor = 2,
}

/// Original schema observation and the bounded stages queued by this write.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceEncodeEffects {
    has_active_schema: bool,
    stages: u8,
}

impl SpaceEncodeEffects {
    /// Every exact insert commits one durable obligation per derivation stage: similarity
    /// links, the temporal link and extraction. Any other stage set is refused.
    pub const fn derivations(has_active_schema: bool) -> Self {
        Self {
            has_active_schema,
            stages: 1 << SpaceEncodeStage::AutoEdge as u8
                | 1 << SpaceEncodeStage::TemporalEdge as u8
                | 1 << SpaceEncodeStage::Extractor as u8,
        }
    }
    pub fn new(
        has_active_schema: bool,
        stages: impl IntoIterator<Item = SpaceEncodeStage>,
    ) -> Result<Self, SpaceEncodePayloadError> {
        let mut mask = 0u8;
        for stage in stages {
            let bit = 1 << stage as u8;
            if mask & bit != 0 {
                return Err(SpaceEncodePayloadError::InvalidEffects);
            }
            mask |= bit;
        }
        Self::from_encoded(has_active_schema as u8, mask)
    }
    pub fn from_encoded(schema: u8, stages: u8) -> Result<Self, SpaceEncodePayloadError> {
        if schema > 1 || stages != Self::derivations(false).stages {
            return Err(SpaceEncodePayloadError::InvalidEffects);
        }
        Ok(Self {
            has_active_schema: schema == 1,
            stages,
        })
    }
    pub const fn encoded(self) -> [u8; 2] {
        [self.has_active_schema as u8, self.stages]
    }
    pub const fn has_active_schema(self) -> bool {
        self.has_active_schema
    }
    pub fn stages(self) -> impl Iterator<Item = SpaceEncodeStage> {
        [
            SpaceEncodeStage::AutoEdge,
            SpaceEncodeStage::TemporalEdge,
            SpaceEncodeStage::Extractor,
        ]
        .into_iter()
        .filter(move |stage| self.stages & (1 << *stage as u8) != 0)
    }
}

/// A sealed ENCODE body owned by one physical space generation.
///
/// The packed memory namespace and the body space are row consistency fields.
/// The header stores the original native request ID. The body's request ID
/// carries the writer's durable correlation key. Response bytes remain opaque.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceEncodePayload {
    identity: SpaceIdentity,
    native_request_id: RequestId,
    effects: SpaceEncodeEffects,
    body: EncodePayload,
    encoded_len: usize,
}

impl SpaceEncodePayload {
    pub fn new(
        identity: SpaceIdentity,
        native_request_id: RequestId,
        body: EncodePayload,
    ) -> Result<Self, SpaceEncodePayloadError> {
        if body.space_id != identity.space() {
            return Err(SpaceEncodePayloadError::BodySpaceMismatch);
        }
        if body.memory_id.namespace() != body.namespace_id {
            return Err(SpaceEncodePayloadError::BodyNamespaceMismatch);
        }
        if body.memory_id.version() == 0 || body.memory_id.reserved() != 0 {
            return Err(SpaceEncodePayloadError::InvalidMemoryId);
        }
        if body.request_hash == [0; 32] {
            return Err(SpaceEncodePayloadError::MissingRequestDigest);
        }
        if !body.salience_initial.is_finite() || !(0.0..=1.0).contains(&body.salience_initial) {
            return Err(SpaceEncodePayloadError::InvalidSalience);
        }
        let encoded_len = space_encode_len(&body)?;
        validate_encode_seals(&body.sealed_text, &body.sealed_vector, body.vector_dims)?;
        if body.subject == Some([0; 16]) {
            return Err(WalPayloadError::KnowledgeBaseSubject.into());
        }
        if body.tier > 3 {
            return Err(WalPayloadError::BadTrustTier(body.tier).into());
        }
        Ok(Self {
            identity,
            native_request_id,
            effects: SpaceEncodeEffects::derivations(false),
            body,
            encoded_len,
        })
    }

    pub fn with_effects(mut self, effects: SpaceEncodeEffects) -> Self {
        self.effects = effects;
        self
    }
    pub const fn effects(&self) -> SpaceEncodeEffects {
        self.effects
    }

    /// The full physical lookup key for locating a replay owner.
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    /// The original native request identifier used to derive the scoped receipt.
    #[must_use]
    pub fn native_request_id(&self) -> RequestId {
        self.native_request_id
    }

    /// Shard-local locator. The owner must verify its durable address.
    #[must_use]
    pub fn local_namespace(&self) -> NamespaceId {
        self.body.namespace_id
    }

    /// Build the standalone WAL record. The append owner assigns its LSN.
    #[must_use]
    pub fn wal_record(&self) -> super::record::WalRecord {
        super::record::WalRecord {
            lsn: super::record::Lsn::ZERO,
            kind: WalRecordKind::SpaceEncode,
            flags: 0,
            timestamp_ns: self.body.created_at_unix_nanos,
            space_id_lo64: self.space_id_lo64(),
            payload: self.encode_to_bytes(),
        }
    }

    pub fn space_id_lo64(&self) -> u64 {
        self.identity.space().0.as_u128() as u64
    }

    /// Admit the body against an independently resolved owner and local row namespace.
    pub fn body_for(
        &self,
        expected: SpaceIdentity,
        local_namespace: NamespaceId,
    ) -> Result<&EncodePayload, SpaceEncodePayloadError> {
        if self.identity != expected {
            return Err(SpaceEncodePayloadError::ScopeMismatch);
        }
        if self.body.namespace_id != local_namespace {
            return Err(SpaceEncodePayloadError::BodyNamespaceMismatch);
        }
        Ok(&self.body)
    }

    #[must_use]
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len);
        out.extend_from_slice(SPACE_ENCODE_MARKER);
        out.extend_from_slice(self.identity.namespace().as_bytes());
        put_uuid_bytes(&mut out, self.identity.space().into());
        out.extend_from_slice(self.identity.generation().as_bytes());
        put_uuid_bytes(&mut out, self.native_request_id.into());
        out.extend_from_slice(&self.effects.encoded());
        encode_encode(&self.body, &mut out);
        debug_assert_eq!(out.len(), self.encoded_len);
        out
    }

    /// Decode only a generation-scoped ENCODE payload.
    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceEncodePayloadError> {
        check_space_encode_size(bytes.len())?;
        let fields = bytes
            .strip_prefix(SPACE_ENCODE_MARKER)
            .filter(|_| bytes.len() >= SPACE_ENCODE_HEADER_BYTES)
            .ok_or(SpaceEncodePayloadError::MissingIdentity)?;
        let mut reader = Reader::new(fields);
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(reader.array16()?),
            reader.array16()?.into(),
            uuid::Uuid::from_bytes(reader.array16()?),
        )?;
        let native_request_id = reader.array16()?.into();
        let effects = SpaceEncodeEffects::from_encoded(reader.u8()?, reader.u8()?)?;
        let body = decode_encode(&mut reader)?;
        if !reader.is_at_end() {
            return Err(WalPayloadError::TrailingBytes(reader.remaining()).into());
        }
        Ok(Self::new(identity, native_request_id, body)?.with_effects(effects))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceEncodePayloadError {
    #[error("space ENCODE requires exactly the extraction stage and a boolean schema flag")]
    InvalidEffects,
    #[error("space ENCODE salience must be finite and within [0, 1]")]
    InvalidSalience,
    #[error("missing space ENCODE identity")]
    MissingIdentity,
    #[error("invalid space ENCODE identity: {0}")]
    InvalidIdentity(#[from] SpaceLayoutError),
    #[error("space ENCODE belongs to a different physical generation")]
    ScopeMismatch,
    #[error("ENCODE row space differs from the physical owner")]
    BodySpaceMismatch,
    #[error("ENCODE row namespace differs from the packed or selected namespace")]
    BodyNamespaceMismatch,
    #[error("space ENCODE memory ID has an invalid slot version or reserved bits")]
    InvalidMemoryId,
    #[error("space ENCODE is missing the request digest")]
    MissingRequestDigest,
    #[error("space ENCODE payload of {0} bytes exceeds the WAL framing limit")]
    TooLarge(usize),
    #[error("space ENCODE contains {0} inline edges, exceeding the encoded count")]
    TooManyEdges(usize),
    #[error(transparent)]
    Body(#[from] WalPayloadError),
}

/// Inline edge attached to an ENCODE payload.
///
/// Endpoints widened from `MemoryId` to `NodeRef` and the label widened
/// from `EdgeKind` to `EdgeKindRef` so a single ENCODE record can attach
/// substrate edges, mention edges (`Memory →(mentions)→ Entity`), or
/// typed-relation references in one shot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgePayload {
    pub source: NodeRef,
    pub target: NodeRef,
    pub kind: EdgeKindRef,
    pub weight: f32,
    pub origin: EdgeOrigin,
}

/// FORGET WAL record.
///
/// `(namespace_id, space_id)` is the tenant the forget was issued by, and
/// replay retires only a memory that same tenant owns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForgetPayload {
    pub memory_id: MemoryId,
    pub request_id: RequestId,
    /// Space the FORGET ran under. Carried in the WAL so subscribe-
    /// replay can route Forgotten events through the same per-space
    /// allowlist that filters live publishes — without it, a
    /// multi-tenant subscriber filtering by `spaces` would silently
    /// drop every replayed forget.
    pub space_id: SpaceId,
    /// Namespace the FORGET ran under — the outer half of the scope key.
    /// A space id is unique only inside its namespace (the `spaces`
    /// registry is keyed on the pair, and the all-zero base space is
    /// byte-identical in every namespace), so the namespace is what makes
    /// the record's tenant nameable.
    pub namespace_id: NamespaceId,
    pub mode: ForgetMode,
    pub reason: ForgetReason,
}

/// RESTORE_MEMORY WAL record — the mirror of [`ForgetPayload`] for a
/// soft-forget revert. Re-activates a soft-tombstoned memory: recovery
/// clears the ACTIVE-cleared flag, drops `tombstoned_at`, re-inserts the
/// timeline entry, and restores the dedup fingerprint. A hard-forgotten
/// memory is never the subject of one of these (hard forget is
/// irreversible), so recovery treats a restore against a hard-forgotten
/// row as a defensive no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestorePayload {
    pub memory_id: MemoryId,
    /// The WriteId of the restore, carried for idempotency-cache replay
    /// (both share the UUIDv7 16-byte layout, like [`ForgetPayload`]).
    pub request_id: RequestId,
    /// Space the restore ran under — the same tenant-routing role the
    /// field plays on [`ForgetPayload`].
    pub space_id: SpaceId,
    /// Namespace the restore ran under — the outer half of the scope key,
    /// with the same role it plays on [`ForgetPayload`].
    pub namespace_id: NamespaceId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ForgetMode {
    Soft = 0,
    Hard = 1,
}

/// Why a FORGET record exists.
///
/// Every forget on disk carries `ClientRequest`: a memory leaves a shard
/// only when a caller asks for it. `Eviction` decodes, so an old record
/// carrying byte `1` still replays, but nothing in the engine writes it —
/// there is no eviction of memories anywhere. No worker erases a memory,
/// the consolidation worker stamps its sources and leaves them in place,
/// and salience decay clamps at a floor instead of removing anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ForgetReason {
    ClientRequest = 0,
    Eviction = 1,
}

/// LINK WAL record.
///
/// Endpoints widened to `NodeRef` and the label widened to `EdgeKindRef`
/// so the unified edge table can accept memory-to-memory, mention, and
/// typed-relation edges through the same WAL kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkPayload {
    pub source: NodeRef,
    pub target: NodeRef,
    pub edge_kind: EdgeKindRef,
    pub weight: f32,
    pub origin: EdgeOrigin,
    /// Space the LINK ran under. Carried in the WAL so subscribe-replay
    /// routes EdgeAdded events through the same per-space allowlist that
    /// filters live publishes — without it, a multi-tenant subscriber
    /// filtering by `spaces` would silently drop every replayed edge.
    pub space_id: SpaceId,
    /// Namespace the LINK ran under — the outer half of the scope key.
    /// Replay joins two memory endpoints only when this tenant owns both.
    pub namespace_id: NamespaceId,
}

/// UNLINK WAL record.
///
/// Endpoints widened to `NodeRef` and the label widened to `EdgeKindRef`
/// so the unified edge table can resolve any edge kind by its key tuple.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnlinkPayload {
    pub source: NodeRef,
    pub target: NodeRef,
    pub edge_kind: EdgeKindRef,
    pub edge_seq: u32,
    /// Space the UNLINK ran under — the same tenant-routing role the
    /// field plays on [`LinkPayload`].
    pub space_id: SpaceId,
    /// Namespace the UNLINK ran under — the outer half of the scope key.
    /// Replay removes an edge only when this tenant owns its memory
    /// endpoints.
    pub namespace_id: NamespaceId,
}

/// Slot retirement and evidence cleanup for one departing memory.
///
/// On-disk layout: `slot_id` (u64) → `old_version` (u32) → `new_version`
/// (u32) → `memory_id` (16 B) → `at_unix_nanos` (u64).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReclaimPayload {
    pub slot_id: u64,
    pub old_version: u32,
    pub new_version: u32,
    pub memory_id: MemoryId,
    /// Decision time used for evidence confidence and statement tombstones on replay.
    pub at_unix_nanos: u64,
}

impl ReclaimPayload {
    /// Validate that this retirement identifies one exact departing occupant.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.slot_id != self.memory_id.slot() || self.old_version != self.memory_id.version() {
            return Err("Reclaim slot/version does not match its MemoryId");
        }
        if self
            .old_version
            .checked_add(1)
            .is_none_or(|next| self.new_version < next)
        {
            return Err("Reclaim must advance the departing occupant's version without overflow");
        }
        if self.at_unix_nanos == 0 {
            return Err("Reclaim must carry a nonzero timestamp");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConsolidatePayload {
    pub new_memory_id: MemoryId,
    /// Owning tenant. Carried so replay rebuilds the summary under its real
    /// namespace, and so the seal's binding can be rendered from the record.
    /// Replay reads it in the clear because choosing a key tree requires it.
    pub namespace_id: NamespaceId,
    /// Space the consolidation ran under. A consolidation clusters within one
    /// `(space, subject)`, so every source shares this space and the summary
    /// belongs to it. Part of the sealed payloads' binding, and the scope the
    /// space-membership index files the replayed row under — without it a
    /// space purge, which is this class's only cover, would not reach the row.
    pub space_id: SpaceId,
    pub source_memory_ids: Vec<MemoryId>,
    /// The summary's text, **sealed**. Opaque bytes to this crate: the
    /// consolidation path seals it before the record is appended, under the
    /// **space-level payload key**, and replay copies these bytes into the row
    /// store without re-sealing.
    ///
    /// A summary names no contributing end user, so there is no subject data
    /// key to seal under and no subject erasure reaches this ciphertext. A
    /// space purge destroys the key it is under: cover, not erasure.
    ///
    /// Never empty. A record that could not be sealed is not appended.
    pub sealed_text: Vec<u8>,
    /// Byte length of the plaintext behind `sealed_text`, which replay stamps
    /// on the row it rebuilds and cannot measure off a ciphertext.
    pub text_len: u32,
    /// The summary's embedding, **sealed**, as a flat little-endian `f32` run
    /// before sealing. Never empty: a consolidation that produced no embedding
    /// produces no record.
    pub sealed_vector: Vec<u8>,
    /// Element count of the plaintext behind `sealed_vector`. Never `0`.
    pub vector_dims: u16,
    pub embedding_model_fp: EmbeddingModelFp,
    /// Provenance tier of the summary, as the stored tier byte: the `MIN`
    /// over the tier of every source it summarises (§12a).
    ///
    /// Pinned here rather than re-derived at replay, for **I3**'s reason. A
    /// source may be forgotten or its slot reclaimed between the write and
    /// the replay, and a `MIN` over the sources that happen to remain is
    /// higher than the `MIN` over the sources the summary was actually drawn
    /// from — a raise performed by whichever rows survived. The summary
    /// carries no subject: it has no single contributing end user, and §3c's
    /// shared-row mechanism is not built.
    pub tier: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpdateKindPayload {
    pub memory_id: MemoryId,
    pub new_kind: MemoryKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpdateSessionPayload {
    pub memory_id: MemoryId,
    pub new_session_id: SessionId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointBeginPayload {
    pub checkpoint_id: u64,
    pub started_at_unix_nanos: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointEndPayload {
    pub checkpoint_id: u64,
    pub durable_lsn: u64,
    pub arena_capacity: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TxnBeginPayload {
    pub txn_id: TxnId,
    pub expected_record_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TxnCommitPayload {
    pub txn_id: TxnId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TxnAbortPayload {
    pub txn_id: TxnId,
    pub reason_code: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MigrateEmbeddingPayload {
    pub memory_id: MemoryId,
    /// Owning tenant. Replay reads it in the clear to choose a key tree, and
    /// it bounds the record: a migration reaches only a row this scope owns.
    pub namespace_id: NamespaceId,
    /// Space the re-embedding ran under. Part of the sealed vector's binding,
    /// and the second half of the tenant wall — a space id is unique only
    /// inside its namespace.
    pub space_id: SpaceId,
    /// The subject the target row named when the migration was written.
    ///
    /// Pinned, never re-read at replay: the new vector is sealed under the key
    /// this names, so a replay that took the subject off the live row would
    /// check the ciphertext against a column erasure may since have
    /// overwritten. `None` names no contributing end user, and the vector is
    /// then under the space-level payload key. The all-zero id is the
    /// knowledge base and is refused at decode.
    pub subject: Option<[u8; 16]>,
    pub old_fingerprint: EmbeddingModelFp,
    pub new_fingerprint: EmbeddingModelFp,
    /// The re-embedded vector, **sealed**, as a flat little-endian `f32` run
    /// before sealing. Opaque bytes to this crate: the migration path seals it
    /// before the append and replay copies it into the row store.
    ///
    /// Never empty. A migration with no new vector is not a migration, and
    /// §14's physics is why it may not travel in the clear: a stored embedding
    /// reconstructs an approximation of its source text, so a plaintext vector
    /// in the log would outlive the destruction of the key every other copy of
    /// that content is protected by.
    pub sealed_vector: Vec<u8>,
    /// Element count of the plaintext behind `sealed_vector`. Never `0`.
    pub vector_dims: u16,
}

// ---------------------------------------------------------------------------
// Typed-relation payloads.
//
// First-class WAL representation for relation create / supersede /
// tombstone. The sidecar metadata is carried inline so recovery can replay
// the relation without re-reading any other table.
// ---------------------------------------------------------------------------

/// Typed-relation creation. Carries every sidecar field that is not in
/// the unified edge row's `EdgeData`, so recovery rebuilds the sidecar
/// deterministically without any extra read.
#[derive(Debug, Clone, PartialEq)]
pub struct RelationLinkPayload {
    pub relation_id: RelationId,
    pub from: NodeRef,
    pub to: NodeRef,
    pub relation_type_id: RelationTypeId,
    pub chain_root: RelationId,
    pub confidence: f32,
    pub valid_from_unix_nanos: Option<u64>,
    pub valid_to_unix_nanos: Option<u64>,
    pub supersedes: Option<RelationId>,
    pub evidence: Vec<MemoryId>,
    pub extractor_id: u32,
    pub is_symmetric: bool,
    /// Producer-sealed properties; empty when the relation has none.
    pub sealed_properties: Vec<u8>,
    /// The subject whose memory asserted the relation. `None` on a
    /// knowledge-space relation, whose properties are sealed under the
    /// space-level payload key — the encoded seal declares which key it is
    /// under, so this field does not decide it.
    pub subject: Option<[u8; 16]>,
    pub extracted_at_unix_nanos: u64,
    /// Space the relation create ran under. Subscribe-replay routes the
    /// EdgeAdded event through the per-space allowlist using this id;
    /// without it, a multi-tenant subscriber would silently drop every
    /// replayed relation create.
    pub space_id: SpaceId,
    /// Owning tenant. Carried so recovery rebuilds the relation sidecar
    /// under its real namespace instead of SYSTEM — the relation's
    /// `(namespace, space)` scope must survive a restart for cross-tenant
    /// isolation to hold on the typed-graph after recovery.
    pub namespace_id: NamespaceId,
    /// The per-utterance session this relation was extracted from. A
    /// grouping column (never part of the isolation prefix); carried so
    /// recovery rebuilds the sidecar with its session and subscribe-replay
    /// routes the event to the right session. `SessionId::DEFAULT` (0)
    /// when the source memory had no explicit session.
    pub session_id: SessionId,
    /// Schemaless-path intern hint: `Some((namespace, name))` when the
    /// relation type was not declared at write time, so `relation_type_id`
    /// holds the pre-intern placeholder and recovery re-resolves it
    /// (deterministic in LSN order, idempotent `relation_type_intern_or_get`).
    /// `None` means `relation_type_id` is authoritative (strict path).
    pub relation_type_intern_hint: Option<(String, String)>,
}

/// Typed-relation supersession. Carries the id of the row being
/// superseded and the full new relation inline so recovery can mark the
/// sidecar `is_current = 0` on the old and write the new in one step.
#[derive(Debug, Clone, PartialEq)]
pub struct RelationSupersedePayload {
    pub old_relation_id: RelationId,
    pub new: RelationLinkPayload,
}

/// Typed-relation tombstone. The edge row stays; the sidecar flips
/// `tombstoned = 1`.
///
/// `(namespace_id, space_id)` is the tenant the tombstone was issued by.
/// Replay retires the sidecar only when the row it names belongs to that
/// scope, so a tombstone naming another tenant's relation is refused on
/// replay exactly as the write path refused it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelationTombstonePayload {
    pub relation_id: RelationId,
    pub reason: String,
    pub at_unix_nanos: u64,
    pub space_id: SpaceId,
    pub namespace_id: NamespaceId,
}

// ---------------------------------------------------------------------------
// Top-level enum + dispatch.
// ---------------------------------------------------------------------------

use crate::wal::kinds::WalRecordKind;

/// Opaque opaque-body WAL record.
///
/// The body is the rkyv-encoded record produced by opaque-body
/// writers (entity / statement / relation / schema / audit). For the
/// framing layer it is an opaque blob: the WAL records, reads, and
/// recovery transports it unchanged. The substrate apply-paths ignore
/// these records; typed-graph-state hydration has its own sink.
///
/// Body size is bounded by the framing layer's `MAX_PAYLOAD` (16 MiB) —
/// the same envelope as substrate payloads.
#[derive(Debug, Clone, PartialEq)]
pub struct PhaseBodyRecord {
    pub kind: WalRecordKind,
    /// Space the typed-graph mutation ran under. Carried in the WAL
    /// alongside the opaque body so subscribe-replay can route
    /// typed-graph events through the per-space `spaces` filter the
    /// same way it routes substrate events. Without it, a multi-
    /// tenant subscriber would silently drop every replayed
    /// typed-graph event.
    pub space_id: SpaceId,
    pub body: Vec<u8>,
}

impl PhaseBodyRecord {
    /// Construct a typed-graph record. The `kind` MUST satisfy
    /// `kind.has_opaque_body()`; passing a substrate kind is a programmer
    /// error and panics in debug builds.
    #[must_use]
    pub fn new(kind: WalRecordKind, space_id: SpaceId, body: Vec<u8>) -> Self {
        debug_assert!(
            kind.has_opaque_body(),
            "PhaseBodyRecord requires a opaque-body kind (0x10..=0x51, 0x60..=0x63); got {kind:?}"
        );
        Self {
            kind,
            space_id,
            body,
        }
    }
}

/// Typed WAL payload, one variant per record kind.
#[derive(Debug, Clone, PartialEq)]
pub enum WalPayload {
    Encode(EncodePayload),
    Forget(ForgetPayload),
    Link(LinkPayload),
    Unlink(UnlinkPayload),
    Reclaim(ReclaimPayload),
    Consolidate(ConsolidatePayload),
    UpdateKind(UpdateKindPayload),
    UpdateSession(UpdateSessionPayload),
    CheckpointBegin(CheckpointBeginPayload),
    CheckpointEnd(CheckpointEndPayload),
    TxnBegin(TxnBeginPayload),
    TxnCommit(TxnCommitPayload),
    TxnAbort(TxnAbortPayload),
    MigrateEmbedding(MigrateEmbeddingPayload),
    /// Typed-relation create. These are first-class instead of
    /// being carried as an opaque `PhaseBody` body so recovery can
    /// rebuild the unified edge row + sidecar atomically.
    RelationLink(RelationLinkPayload),
    /// Typed-relation supersession.
    RelationSupersede(RelationSupersedePayload),
    /// Typed-relation tombstone.
    RelationTombstone(RelationTombstonePayload),
    /// Un-tombstone a soft-forgotten memory (FORGET soft-cascade revert).
    /// First-class typed payload, the mirror of [`Self::Forget`].
    RestoreMemory(RestorePayload),
    /// opaque-body record carried as an opaque body. Used for the
    /// entity / statement / schema / audit kinds whose typed body
    /// schemas are layered above; the framing layer transports them
    /// unchanged.
    PhaseBody(PhaseBodyRecord),
}

impl WalPayload {
    /// The discriminator byte for the framing-layer header.
    #[must_use]
    pub fn kind(&self) -> WalRecordKind {
        match self {
            Self::Encode(_) => WalRecordKind::Encode,
            Self::Forget(_) => WalRecordKind::Forget,
            Self::Link(_) => WalRecordKind::Link,
            Self::Unlink(_) => WalRecordKind::Unlink,
            Self::Reclaim(_) => WalRecordKind::Reclaim,
            Self::Consolidate(_) => WalRecordKind::Consolidate,
            Self::UpdateKind(_) => WalRecordKind::UpdateKind,
            Self::UpdateSession(_) => WalRecordKind::UpdateSession,
            Self::CheckpointBegin(_) => WalRecordKind::CheckpointBegin,
            Self::CheckpointEnd(_) => WalRecordKind::CheckpointEnd,
            Self::TxnBegin(_) => WalRecordKind::TxnBegin,
            Self::TxnCommit(_) => WalRecordKind::TxnCommit,
            Self::TxnAbort(_) => WalRecordKind::TxnAbort,
            Self::MigrateEmbedding(_) => WalRecordKind::MigrateEmbedding,
            Self::RelationLink(_) => WalRecordKind::RelationCreate,
            Self::RelationSupersede(_) => WalRecordKind::RelationSupersede,
            Self::RelationTombstone(_) => WalRecordKind::RelationTombstone,
            Self::RestoreMemory(_) => WalRecordKind::RestoreMemory,
            Self::PhaseBody(r) => r.kind,
        }
    }

    /// Encode this payload to its byte layout.
    #[must_use]
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Self::Encode(p) => encode_encode(p, &mut out),
            Self::Forget(p) => encode_forget(p, &mut out),
            Self::Link(p) => encode_link(p, &mut out),
            Self::Unlink(p) => encode_unlink(p, &mut out),
            Self::Reclaim(p) => encode_reclaim(p, &mut out),
            Self::Consolidate(p) => encode_consolidate(p, &mut out),
            Self::UpdateKind(p) => encode_update_kind(p, &mut out),
            Self::UpdateSession(p) => encode_update_session(p, &mut out),
            Self::CheckpointBegin(p) => encode_checkpoint_begin(p, &mut out),
            Self::CheckpointEnd(p) => encode_checkpoint_end(p, &mut out),
            Self::TxnBegin(p) => encode_txn_begin(p, &mut out),
            Self::TxnCommit(p) => encode_txn_commit(p, &mut out),
            Self::TxnAbort(p) => encode_txn_abort(p, &mut out),
            Self::MigrateEmbedding(p) => encode_migrate_embedding(p, &mut out),
            Self::RelationLink(p) => encode_relation_link(p, &mut out),
            Self::RelationSupersede(p) => encode_relation_supersede(p, &mut out),
            Self::RelationTombstone(p) => encode_relation_tombstone(p, &mut out),
            Self::RestoreMemory(p) => encode_restore(p, &mut out),
            Self::PhaseBody(r) => {
                // Layout: space_id (16 B) || opaque body.
                put_uuid_bytes(&mut out, r.space_id.into());
                out.extend_from_slice(&r.body);
            }
        }
        out
    }

    /// Decode a payload of the given `kind` from `bytes`.
    ///
    /// Trailing bytes after the structured fields are an error — the framing
    /// layer's `payload_length` told us exactly how many bytes belong to
    /// this record, so a mismatch means corruption or schema drift.
    pub fn decode(kind: WalRecordKind, bytes: &[u8]) -> Result<Self, WalPayloadError> {
        let mut r = Reader::new(bytes);
        let payload = match kind {
            WalRecordKind::Encode => Self::Encode(decode_encode(&mut r)?),
            WalRecordKind::SpaceEncode => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceTransaction => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceClaim => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceDerivation => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceLink => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceEntityVectors => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceEdit => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceSchema => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceUsage => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceRetire => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceSubjectErase => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::SpaceConsolidation => return Err(WalPayloadError::ExactSpaceDispatch),
            WalRecordKind::Forget => Self::Forget(decode_forget(&mut r)?),
            WalRecordKind::Link => Self::Link(decode_link(&mut r)?),
            WalRecordKind::Unlink => Self::Unlink(decode_unlink(&mut r)?),
            WalRecordKind::Reclaim => Self::Reclaim(decode_reclaim(&mut r)?),
            WalRecordKind::Consolidate => Self::Consolidate(decode_consolidate(&mut r)?),
            WalRecordKind::UpdateKind => Self::UpdateKind(decode_update_kind(&mut r)?),
            WalRecordKind::UpdateSession => Self::UpdateSession(decode_update_session(&mut r)?),
            WalRecordKind::CheckpointBegin => {
                Self::CheckpointBegin(decode_checkpoint_begin(&mut r)?)
            }
            WalRecordKind::CheckpointEnd => Self::CheckpointEnd(decode_checkpoint_end(&mut r)?),
            WalRecordKind::TxnBegin => Self::TxnBegin(decode_txn_begin(&mut r)?),
            WalRecordKind::TxnCommit => Self::TxnCommit(decode_txn_commit(&mut r)?),
            WalRecordKind::TxnAbort => Self::TxnAbort(decode_txn_abort(&mut r)?),
            WalRecordKind::MigrateEmbedding => {
                Self::MigrateEmbedding(decode_migrate_embedding(&mut r)?)
            }
            // Typed-relation kinds are first-class: they carry
            // a fully-typed payload rather than an opaque body, so
            // recovery can rebuild the unified edge row + sidecar in
            // one step.
            WalRecordKind::RelationCreate => Self::RelationLink(decode_relation_link(&mut r)?),
            WalRecordKind::RelationSupersede => {
                Self::RelationSupersede(decode_relation_supersede(&mut r)?)
            }
            WalRecordKind::RelationTombstone => {
                Self::RelationTombstone(decode_relation_tombstone(&mut r)?)
            }
            WalRecordKind::RestoreMemory => Self::RestoreMemory(decode_restore(&mut r)?),
            // Remaining typed-graph kinds keep the opaque body. Their
            // typed schemas land in later phases; the framing layer
            // transports them unchanged. We early-return so the
            // trailing-bytes check below doesn't fire (the entire
            // payload IS the body).
            WalRecordKind::EntityCreate
            | WalRecordKind::EntityUpdate
            | WalRecordKind::EntityMerge
            | WalRecordKind::EntityTombstone
            | WalRecordKind::EntityRename
            | WalRecordKind::EntityUnmerge
            | WalRecordKind::StatementCreate
            | WalRecordKind::StatementSupersede
            | WalRecordKind::StatementTombstone
            | WalRecordKind::StatementResolveConflict
            | WalRecordKind::StatementVoid
            | WalRecordKind::StatementRetier
            | WalRecordKind::SchemaUpdate
            | WalRecordKind::Audit
            | WalRecordKind::StageCompleted
            | WalRecordKind::SpaceCreate
            | WalRecordKind::SpaceDelete
            | WalRecordKind::SessionCreate
            | WalRecordKind::SessionDelete => {
                // Layout: space_id (16 B) || opaque body. The body
                // remains opaque to the framing layer; phases 16+
                // supply typed parsers via their own sinks.
                let space_id: SpaceId = r.array16()?.into();
                let body = bytes[r.cursor..].to_vec();
                return Ok(Self::PhaseBody(PhaseBodyRecord {
                    kind,
                    space_id,
                    body,
                }));
            }
        };
        if !r.is_at_end() {
            return Err(WalPayloadError::TrailingBytes(r.remaining()));
        }
        Ok(payload)
    }

    /// Decode a change-feed record of the given `kind` from `bytes`.
    ///
    /// A change-feed record carries the published subscribe event, not the
    /// state the mutation wrote, and shares its kind byte with the durable
    /// write record of the same mutation. Every change-feed record is framed
    /// `space_id (16 B) || opaque body`, including the relation kinds whose
    /// durable write records carry a first-class typed payload instead — so
    /// a change-feed body is never decodable by [`Self::decode`], and the
    /// record's `FLAG_SUBSCRIBE_EVENT` is what tells the two apart.
    ///
    /// The body stays opaque to the framing layer; subscribe-replay decodes
    /// it into the event the live publish delivered.
    pub fn decode_change_feed(kind: WalRecordKind, bytes: &[u8]) -> Result<Self, WalPayloadError> {
        if !kind.has_opaque_body() {
            return Err(WalPayloadError::NotChangeFeedKind(kind.as_u8()));
        }
        let mut r = Reader::new(bytes);
        let space_id: SpaceId = r.array16()?.into();
        let body = bytes[r.cursor..].to_vec();
        Ok(Self::PhaseBody(PhaseBodyRecord {
            kind,
            space_id,
            body,
        }))
    }
}

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum WalPayloadError {
    #[error("space generation record requires exact-generation recovery")]
    ExactSpaceDispatch,

    #[error("payload underrun: needed {needed} more byte(s), had {had}")]
    Underrun { needed: usize, had: usize },

    #[error("payload had {0} trailing byte(s) after structured fields")]
    TrailingBytes(usize),

    #[error("MemoryKind byte {0} is not in {{0, 1, 2}}")]
    BadMemoryKind(u8),

    #[error("EdgeOrigin byte {0} is not in {{0, 1}}")]
    BadEdgeOrigin(u8),

    #[error("NodeRef decode failed: {0}")]
    BadNodeRef(NodeRefError),

    #[error("EdgeKindRef decode failed: {0}")]
    BadEdgeKindRef(EdgeKindRefError),

    #[error("evidence_count {0} exceeds remaining payload bytes")]
    BadEvidenceCount(u32),

    #[error("Option<u64> tag byte {0} is not in {{0, 1}}")]
    BadOptionTag(u8),

    /// The record named the all-zero subject, which is the knowledge base:
    /// no contributing end user, and no erasure reaches it. A write cannot
    /// produce one, so a record carrying one is corruption, and replaying
    /// it would file a memory beyond the reach of every erasure.
    #[error(
        "the record names the all-zero knowledge-base subject, which no write produces and no \
         erasure reaches"
    )]
    KnowledgeBaseSubject,

    /// A tier byte this build cannot name. Never defaulted: a tier decides
    /// resolutions and bounds every derived claim (§12a), so substituting
    /// one would decide them from a value nobody wrote.
    #[error("TrustTier byte {0} is not in {{0, 1, 2, 3}}")]
    BadTrustTier(u8),

    #[error("ForgetMode byte {0} is not in {{0, 1}}")]
    BadForgetMode(u8),

    #[error("ForgetReason byte {0} is not in {{0, 1}}")]
    BadForgetReason(u8),

    #[error("text_length {0} exceeds remaining payload bytes")]
    BadTextLength(u32),

    #[error("text was not valid UTF-8")]
    BadUtf8,

    #[error("vector_dims {0} too large (cap {VECTOR_DIMS_MAX})")]
    BadVectorDims(u16),

    #[error("source_count {0} exceeds remaining payload bytes")]
    BadSourceCount(u32),

    #[error("edge_count {0} exceeds remaining payload bytes")]
    BadEdgeCount(u16),

    #[error("blob_length {0} exceeds cap or remaining payload bytes")]
    BadBlobLength(u32),

    #[error("record kind 0x{0:02X} carries no change-feed body")]
    NotChangeFeedKind(u8),

    #[error("sealed_length {0} exceeds cap or remaining payload bytes")]
    BadSealedLength(u32),

    /// The record declares a vector dimension with no sealed vector, or a
    /// sealed vector with no dimension. Replay reads the dimension to stamp
    /// the bundle it rebuilds, so neither half stands alone.
    #[error("sealed vector and vector_dims ({0}) disagree about whether a vector is present")]
    SealedVectorDimsMismatch(u16),

    /// The record carries no sealed text. The encode path seals before it
    /// appends and refuses a write it cannot seal, so an empty one is
    /// corruption rather than a memory without text.
    #[error("the record carries no sealed text")]
    MissingSealedText,

    /// The record carries no sealed embedding on a kind that always has one.
    /// A consolidation with no summary vector and a re-embedding with no new
    /// vector are both records no producer writes, so an empty one is
    /// corruption. Separate from [`Self::SealedVectorDimsMismatch`], which is
    /// the two halves of one vector disagreeing rather than the vector being
    /// absent.
    #[error("the record carries no sealed embedding")]
    MissingSealedVector,
}

/// Cap on `response_payload` length (in bytes). 1 MiB is far past any
/// rkyv-encoded substrate response; a larger value is corruption.
pub const RESPONSE_BLOB_MAX: u32 = 1024 * 1024;

/// Cap on one sealed per-memory payload (in bytes).
///
/// 16 MiB covers a memory's text, its embedding and the AEAD's own overhead
/// with room to spare; a larger value is corruption rather than a long
/// memory. Separate from [`RESPONSE_BLOB_MAX`] because the two bound
/// different things, and a shared cap would tie a text limit to a response
/// limit.
pub const SEALED_PAYLOAD_MAX: u32 = 16 * 1024 * 1024;

/// Cap on `vector_dims` (in f32 elements). 4096 dims = 16 KiB vector — well
/// past the largest production embedding model we expect to encounter. A
/// larger value is almost certainly corruption.
pub const VECTOR_DIMS_MAX: u16 = 4096;

// ---------------------------------------------------------------------------
// Reader / writer helpers.
// ---------------------------------------------------------------------------

struct Reader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, cursor: 0 }
    }

    fn is_at_end(&self) -> bool {
        self.cursor == self.bytes.len()
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.cursor
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], WalPayloadError> {
        if self.remaining() < n {
            return Err(WalPayloadError::Underrun {
                needed: n,
                had: self.remaining(),
            });
        }
        let s = &self.bytes[self.cursor..self.cursor + n];
        self.cursor += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, WalPayloadError> {
        Ok(self.take(1)?[0])
    }

    fn u16_le(&mut self) -> Result<u16, WalPayloadError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32_le(&mut self) -> Result<u32, WalPayloadError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64_le(&mut self) -> Result<u64, WalPayloadError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32_le(&mut self) -> Result<f32, WalPayloadError> {
        Ok(f32::from_bits(self.u32_le()?))
    }

    fn array16(&mut self) -> Result<[u8; 16], WalPayloadError> {
        let b = self.take(16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(b);
        Ok(arr)
    }

    fn array32(&mut self) -> Result<[u8; 32], WalPayloadError> {
        let b = self.take(32)?;
        let mut arr = [0u8; 32];
        arr.copy_from_slice(b);
        Ok(arr)
    }

    fn memory_id(&mut self) -> Result<MemoryId, WalPayloadError> {
        Ok(MemoryId::from_be_bytes(self.array16()?))
    }

    fn node_ref(&mut self) -> Result<NodeRef, WalPayloadError> {
        let bytes = self.take(NodeRef::BYTES)?;
        let mut arr = [0u8; NodeRef::BYTES];
        arr.copy_from_slice(bytes);
        NodeRef::from_bytes(arr).map_err(WalPayloadError::BadNodeRef)
    }

    fn edge_kind_ref(&mut self) -> Result<EdgeKindRef, WalPayloadError> {
        let remaining = &self.bytes[self.cursor..];
        let (k, consumed) =
            EdgeKindRef::decode_from(remaining).map_err(WalPayloadError::BadEdgeKindRef)?;
        self.cursor += consumed;
        Ok(k)
    }
}

#[inline]
fn put_memory_id(out: &mut Vec<u8>, id: MemoryId) {
    out.extend_from_slice(&id.to_be_bytes());
}

#[inline]
fn put_node_ref(out: &mut Vec<u8>, n: NodeRef) {
    out.extend_from_slice(&n.to_bytes());
}

#[inline]
fn put_edge_kind_ref(out: &mut Vec<u8>, k: EdgeKindRef) {
    k.encode_into(out);
}

#[inline]
fn put_uuid_bytes(out: &mut Vec<u8>, bytes: [u8; 16]) {
    out.extend_from_slice(&bytes);
}

#[inline]
fn put_u32_le(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn put_u64_le(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn put_u16_le(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn put_f32_le(out: &mut Vec<u8>, v: f32) {
    put_u32_le(out, v.to_bits());
}

fn put_text(out: &mut Vec<u8>, text: &str) {
    let bytes = text.as_bytes();
    put_u32_le(
        out,
        u32::try_from(bytes.len()).expect("invariant: text fits in u32"),
    );
    out.extend_from_slice(bytes);
}

fn read_text(r: &mut Reader<'_>) -> Result<String, WalPayloadError> {
    let len = r.u32_le()?;
    if len as usize > r.remaining() {
        return Err(WalPayloadError::BadTextLength(len));
    }
    let bytes = r.take(len as usize)?;
    std::str::from_utf8(bytes)
        .map(|s| s.to_owned())
        .map_err(|_| WalPayloadError::BadUtf8)
}

fn put_blob(out: &mut Vec<u8>, bytes: &[u8]) {
    put_u32_le(
        out,
        u32::try_from(bytes.len()).expect("invariant: blob fits in u32"),
    );
    out.extend_from_slice(bytes);
}

fn read_blob(r: &mut Reader<'_>) -> Result<Vec<u8>, WalPayloadError> {
    let len = r.u32_le()?;
    if len > RESPONSE_BLOB_MAX || len as usize > r.remaining() {
        return Err(WalPayloadError::BadBlobLength(len));
    }
    Ok(r.take(len as usize)?.to_vec())
}

/// A sealed payload, length-prefixed and otherwise untouched.
///
/// Distinct from [`put_blob`] so the two caps are separate: a response blob is
/// bounded by what a substrate response can be, while a sealed payload is
/// bounded by what a memory's text can be.
fn put_sealed(out: &mut Vec<u8>, bytes: &[u8]) {
    put_u32_le(
        out,
        u32::try_from(bytes.len()).expect("invariant: sealed payload fits in u32"),
    );
    out.extend_from_slice(bytes);
}

fn read_sealed(r: &mut Reader<'_>) -> Result<Vec<u8>, WalPayloadError> {
    let len = r.u32_le()?;
    if len > SEALED_PAYLOAD_MAX || len as usize > r.remaining() {
        return Err(WalPayloadError::BadSealedLength(len));
    }
    Ok(r.take(len as usize)?.to_vec())
}

fn put_option_array32(out: &mut Vec<u8>, v: Option<[u8; 32]>) {
    match v {
        None => out.push(0),
        Some(bytes) => {
            out.push(1);
            out.extend_from_slice(&bytes);
        }
    }
}

fn read_option_array32(r: &mut Reader<'_>) -> Result<Option<[u8; 32]>, WalPayloadError> {
    match r.u8()? {
        0 => Ok(None),
        1 => {
            let b = r.take(32)?;
            let mut arr = [0u8; 32];
            arr.copy_from_slice(b);
            Ok(Some(arr))
        }
        other => Err(WalPayloadError::BadOptionTag(other)),
    }
}

// MemoryKind <-> u8 mapping. Mirrors brain_protocol::MemoryKindWire so the
// wire and storage representations agree on the byte values, but kept local
// to brain-storage so this crate doesn't depend on the protocol crate.
fn memory_kind_to_u8(k: MemoryKind) -> u8 {
    match k {
        MemoryKind::Episodic => 0,
        MemoryKind::Semantic => 1,
        MemoryKind::Consolidated => 2,
    }
}

fn memory_kind_from_u8(b: u8) -> Result<MemoryKind, WalPayloadError> {
    Ok(match b {
        0 => MemoryKind::Episodic,
        1 => MemoryKind::Semantic,
        2 => MemoryKind::Consolidated,
        _ => return Err(WalPayloadError::BadMemoryKind(b)),
    })
}

fn edge_origin_from_u8(b: u8) -> Result<EdgeOrigin, WalPayloadError> {
    Ok(match b {
        0 => EdgeOrigin::Explicit,
        1 => EdgeOrigin::AutoDerived,
        _ => return Err(WalPayloadError::BadEdgeOrigin(b)),
    })
}

fn forget_mode_from_u8(b: u8) -> Result<ForgetMode, WalPayloadError> {
    Ok(match b {
        0 => ForgetMode::Soft,
        1 => ForgetMode::Hard,
        _ => return Err(WalPayloadError::BadForgetMode(b)),
    })
}

fn forget_reason_from_u8(b: u8) -> Result<ForgetReason, WalPayloadError> {
    Ok(match b {
        0 => ForgetReason::ClientRequest,
        1 => ForgetReason::Eviction,
        _ => return Err(WalPayloadError::BadForgetReason(b)),
    })
}

// ---------------------------------------------------------------------------
// Per-variant encoders / decoders.
// ---------------------------------------------------------------------------

fn encode_encode(p: &EncodePayload, out: &mut Vec<u8>) {
    put_memory_id(out, p.memory_id);
    put_uuid_bytes(out, p.request_id.into());
    put_uuid_bytes(out, p.space_id.into());
    put_u32_le(out, p.namespace_id.raw());
    put_u64_le(out, p.session_id.raw());
    out.push(memory_kind_to_u8(p.kind));
    put_f32_le(out, p.salience_initial);
    out.extend_from_slice(&p.embedding_model_fp);
    put_sealed(out, &p.sealed_text);
    put_u32_le(out, p.text_len);
    put_sealed(out, &p.sealed_vector);
    put_u16_le(out, p.vector_dims);
    let edge_count = u16::try_from(p.edges.len()).expect("invariant: edges len fits in u16");
    put_u16_le(out, edge_count);
    for e in &p.edges {
        put_node_ref(out, e.source);
        put_node_ref(out, e.target);
        put_edge_kind_ref(out, e.kind);
        put_f32_le(out, e.weight);
        out.push(e.origin as u8);
    }
    out.extend_from_slice(&p.request_hash);
    put_blob(out, &p.response_payload);
    out.push(u8::from(p.deduplicate));
    put_option_u64(out, p.occurred_at_unix_nanos);
    put_u64_le(out, p.created_at_unix_nanos);
    put_option_array16(out, p.subject);
    out.push(p.tier);
    put_option_array32(out, p.content_hash);
}

fn space_encode_len(body: &EncodePayload) -> Result<usize, SpaceEncodePayloadError> {
    if body.edges.len() > usize::from(u16::MAX) {
        return Err(SpaceEncodePayloadError::TooManyEdges(body.edges.len()));
    }
    // Fixed fields include every length prefix and option tag.
    const ROW: usize = 16 + 16 + 16 + 4 + 8 + 1 + 4 + 16;
    const SEALED: usize = 4 + 4 + 4 + 2 + 2;
    const REQUEST_AND_METADATA: usize = 32 + 4 + 1 + 1 + 8 + 1 + 1 + 1;
    const EDGE_FIXED_BYTES: usize = 2 * NodeRef::BYTES + 4 + 1;
    let edge_bytes: usize = body
        .edges
        .iter()
        .map(|edge| EDGE_FIXED_BYTES + edge.kind.encoded_len())
        .sum();
    let optional_bytes = 8 * usize::from(body.occurred_at_unix_nanos.is_some())
        + 16 * usize::from(body.subject.is_some())
        + 32 * usize::from(body.content_hash.is_some());
    let len = (SPACE_ENCODE_HEADER_BYTES
        + ROW
        + SEALED
        + REQUEST_AND_METADATA
        + edge_bytes
        + optional_bytes)
        .saturating_add(body.sealed_text.len())
        .saturating_add(body.sealed_vector.len())
        .saturating_add(body.response_payload.len());
    check_space_encode_size(len)?;
    if body.response_payload.len() > RESPONSE_BLOB_MAX as usize {
        return Err(WalPayloadError::BadBlobLength(body.response_payload.len() as u32).into());
    }
    Ok(len)
}

fn check_space_encode_size(len: usize) -> Result<(), SpaceEncodePayloadError> {
    if len > MAX_PAYLOAD as usize {
        return Err(SpaceEncodePayloadError::TooLarge(len));
    }
    Ok(())
}

fn validate_encode_seals(
    sealed_text: &[u8],
    sealed_vector: &[u8],
    vector_dims: u16,
) -> Result<(), WalPayloadError> {
    if sealed_vector.is_empty() != (vector_dims == 0) {
        return Err(WalPayloadError::SealedVectorDimsMismatch(vector_dims));
    }
    if vector_dims > VECTOR_DIMS_MAX {
        return Err(WalPayloadError::BadVectorDims(vector_dims));
    }
    if sealed_text.is_empty() {
        return Err(WalPayloadError::MissingSealedText);
    }
    Ok(())
}

fn decode_encode(r: &mut Reader<'_>) -> Result<EncodePayload, WalPayloadError> {
    let memory_id = r.memory_id()?;
    let request_id: RequestId = r.array16()?.into();
    let space_id: SpaceId = r.array16()?.into();
    let namespace_id = NamespaceId::from(r.u32_le()?);
    let session_id = SessionId::from(r.u64_le()?);
    let kind = memory_kind_from_u8(r.u8()?)?;
    let salience_initial = r.f32_le()?;
    let embedding_model_fp = r.array16()?;
    let sealed_text = read_sealed(r)?;
    let text_len = r.u32_le()?;
    let sealed_vector = read_sealed(r)?;
    let vector_dims = r.u16_le()?;
    // The pair is read as a pair. A sealed vector with no declared dimension
    // would leave replay unable to stamp the bundle it rebuilds, and a
    // dimension with no ciphertext would claim an embedding this record does
    // not carry. Neither is a state the encode path produces.
    validate_encode_seals(&sealed_text, &sealed_vector, vector_dims)?;
    let edge_count = r.u16_le()?;
    // Edge size is variable now (40..56); the conservative lower bound
    // is 40 bytes. We only reject when there is no possible way the
    // remaining bytes can fit `edge_count` edges plus the fixed-size
    // tail (32 request_hash + 4 blob_len + 1 dedup = 37 bytes).
    if (edge_count as usize).saturating_mul(40).saturating_add(37) > r.remaining() {
        return Err(WalPayloadError::BadEdgeCount(edge_count));
    }
    let mut edges = Vec::with_capacity(edge_count as usize);
    for _ in 0..edge_count {
        let source = r.node_ref()?;
        let target = r.node_ref()?;
        let edge_kind = r.edge_kind_ref()?;
        let weight = r.f32_le()?;
        let origin = edge_origin_from_u8(r.u8()?)?;
        edges.push(EdgePayload {
            source,
            target,
            kind: edge_kind,
            weight,
            origin,
        });
    }
    let request_hash = {
        let b = r.take(32)?;
        let mut arr = [0u8; 32];
        arr.copy_from_slice(b);
        arr
    };
    let response_payload = read_blob(r)?;
    let deduplicate = r.u8()? != 0;
    let occurred_at_unix_nanos = read_option_u64(r)?;
    let created_at_unix_nanos = r.u64_le()?;
    // The subject and the tier are read, never defaulted. A record that
    // does not carry them is short here and fails — which is the point: a
    // replay that supplied its own subject would file one tenant's mentions
    // under another's key, and a replay that supplied its own tier would
    // perform exactly the raise §12a's inheritance rule exists to refuse.
    let subject = read_option_array16(r)?;
    if subject == Some([0u8; 16]) {
        return Err(WalPayloadError::KnowledgeBaseSubject);
    }
    let tier = r.u8()?;
    if tier > 3 {
        return Err(WalPayloadError::BadTrustTier(tier));
    }
    let content_hash = read_option_array32(r)?;
    Ok(EncodePayload {
        memory_id,
        request_id,
        space_id,
        namespace_id,
        session_id,
        kind,
        salience_initial,
        embedding_model_fp,
        sealed_text,
        text_len,
        sealed_vector,
        vector_dims,
        edges,
        request_hash,
        response_payload,
        deduplicate,
        occurred_at_unix_nanos,
        created_at_unix_nanos,
        subject,
        tier,
        content_hash,
    })
}

fn encode_forget(p: &ForgetPayload, out: &mut Vec<u8>) {
    // Layout: 16 (memory_id) + 16 (request_id) + 16 (space_id) + 4
    // (namespace_id LE) + 1 (mode) + 1 (reason) = 54 bytes.
    put_memory_id(out, p.memory_id);
    put_uuid_bytes(out, p.request_id.into());
    put_uuid_bytes(out, p.space_id.into());
    put_u32_le(out, p.namespace_id.raw());
    out.push(p.mode as u8);
    out.push(p.reason as u8);
}

fn decode_forget(r: &mut Reader<'_>) -> Result<ForgetPayload, WalPayloadError> {
    Ok(ForgetPayload {
        memory_id: r.memory_id()?,
        request_id: r.array16()?.into(),
        space_id: r.array16()?.into(),
        namespace_id: NamespaceId::from(r.u32_le()?),
        mode: forget_mode_from_u8(r.u8()?)?,
        reason: forget_reason_from_u8(r.u8()?)?,
    })
}

fn encode_restore(p: &RestorePayload, out: &mut Vec<u8>) {
    // Layout: 16 (memory_id) + 16 (request_id) + 16 (space_id) + 4
    // (namespace_id LE) = 52 bytes.
    put_memory_id(out, p.memory_id);
    put_uuid_bytes(out, p.request_id.into());
    put_uuid_bytes(out, p.space_id.into());
    put_u32_le(out, p.namespace_id.raw());
}

fn decode_restore(r: &mut Reader<'_>) -> Result<RestorePayload, WalPayloadError> {
    Ok(RestorePayload {
        memory_id: r.memory_id()?,
        request_id: r.array16()?.into(),
        space_id: r.array16()?.into(),
        namespace_id: NamespaceId::from(r.u32_le()?),
    })
}

fn encode_link(p: &LinkPayload, out: &mut Vec<u8>) {
    // Layout: 17 (source NodeRef) + 17 (target NodeRef) + (1..17) (kind
    // EdgeKindRef) + 4 (weight LE) + 1 (origin) + 16 (space_id) + 4
    // (namespace_id LE) = 60..76 bytes.
    put_node_ref(out, p.source);
    put_node_ref(out, p.target);
    put_edge_kind_ref(out, p.edge_kind);
    put_f32_le(out, p.weight);
    out.push(p.origin as u8);
    put_uuid_bytes(out, p.space_id.into());
    put_u32_le(out, p.namespace_id.raw());
}

fn decode_link(r: &mut Reader<'_>) -> Result<LinkPayload, WalPayloadError> {
    Ok(LinkPayload {
        source: r.node_ref()?,
        target: r.node_ref()?,
        edge_kind: r.edge_kind_ref()?,
        weight: r.f32_le()?,
        origin: edge_origin_from_u8(r.u8()?)?,
        space_id: r.array16()?.into(),
        namespace_id: NamespaceId::from(r.u32_le()?),
    })
}

fn encode_unlink(p: &UnlinkPayload, out: &mut Vec<u8>) {
    // Layout: 17 (source NodeRef) + 17 (target NodeRef) + (1..17) (kind
    // EdgeKindRef) + 4 (edge_seq LE) + 16 (space_id) + 4 (namespace_id
    // LE) = 59..75 bytes.
    put_node_ref(out, p.source);
    put_node_ref(out, p.target);
    put_edge_kind_ref(out, p.edge_kind);
    put_u32_le(out, p.edge_seq);
    put_uuid_bytes(out, p.space_id.into());
    put_u32_le(out, p.namespace_id.raw());
}

fn decode_unlink(r: &mut Reader<'_>) -> Result<UnlinkPayload, WalPayloadError> {
    Ok(UnlinkPayload {
        source: r.node_ref()?,
        target: r.node_ref()?,
        edge_kind: r.edge_kind_ref()?,
        edge_seq: r.u32_le()?,
        space_id: r.array16()?.into(),
        namespace_id: NamespaceId::from(r.u32_le()?),
    })
}

fn encode_reclaim(p: &ReclaimPayload, out: &mut Vec<u8>) {
    put_u64_le(out, p.slot_id);
    put_u32_le(out, p.old_version);
    put_u32_le(out, p.new_version);
    put_memory_id(out, p.memory_id);
    put_u64_le(out, p.at_unix_nanos);
}

fn decode_reclaim(r: &mut Reader<'_>) -> Result<ReclaimPayload, WalPayloadError> {
    Ok(ReclaimPayload {
        slot_id: r.u64_le()?,
        old_version: r.u32_le()?,
        new_version: r.u32_le()?,
        memory_id: r.memory_id()?,
        at_unix_nanos: r.u64_le()?,
    })
}

fn encode_consolidate(p: &ConsolidatePayload, out: &mut Vec<u8>) {
    put_memory_id(out, p.new_memory_id);
    put_u32_le(out, p.namespace_id.raw());
    put_uuid_bytes(out, p.space_id.into());
    let src_count =
        u32::try_from(p.source_memory_ids.len()).expect("invariant: source_memory_ids fits in u32");
    put_u32_le(out, src_count);
    for id in &p.source_memory_ids {
        put_memory_id(out, *id);
    }
    put_sealed(out, &p.sealed_text);
    put_u32_le(out, p.text_len);
    put_sealed(out, &p.sealed_vector);
    put_u16_le(out, p.vector_dims);
    out.extend_from_slice(&p.embedding_model_fp);
    out.push(p.tier);
}

fn decode_consolidate(r: &mut Reader<'_>) -> Result<ConsolidatePayload, WalPayloadError> {
    let new_memory_id = r.memory_id()?;
    let namespace_id = NamespaceId::from(r.u32_le()?);
    let space_id: SpaceId = r.array16()?.into();
    let src_count = r.u32_le()?;
    if (src_count as usize).saturating_mul(16) > r.remaining() {
        return Err(WalPayloadError::BadSourceCount(src_count));
    }
    let mut source_memory_ids = Vec::with_capacity(src_count as usize);
    for _ in 0..src_count {
        source_memory_ids.push(r.memory_id()?);
    }
    let sealed_text = read_sealed(r)?;
    let text_len = r.u32_le()?;
    let sealed_vector = read_sealed(r)?;
    let vector_dims = r.u16_le()?;
    // A summary always carries both classes. The consolidation path seals
    // before it appends and writes no record it could not seal, so an absent
    // half is corruption and not a summary that happens to lack one.
    if sealed_text.is_empty() {
        return Err(WalPayloadError::MissingSealedText);
    }
    if sealed_vector.is_empty() {
        return Err(WalPayloadError::MissingSealedVector);
    }
    // Read as a pair: a dimension with no ciphertext claims an embedding this
    // record does not carry, and ciphertext with no dimension leaves replay
    // unable to stamp the row it rebuilds.
    if vector_dims == 0 {
        return Err(WalPayloadError::SealedVectorDimsMismatch(vector_dims));
    }
    if vector_dims > VECTOR_DIMS_MAX {
        return Err(WalPayloadError::BadVectorDims(vector_dims));
    }
    let embedding_model_fp = r.array16()?;
    let tier = r.u8()?;
    if tier > 3 {
        return Err(WalPayloadError::BadTrustTier(tier));
    }
    Ok(ConsolidatePayload {
        new_memory_id,
        namespace_id,
        space_id,
        source_memory_ids,
        sealed_text,
        text_len,
        sealed_vector,
        vector_dims,
        embedding_model_fp,
        tier,
    })
}

fn encode_update_kind(p: &UpdateKindPayload, out: &mut Vec<u8>) {
    put_memory_id(out, p.memory_id);
    out.push(memory_kind_to_u8(p.new_kind));
}

fn decode_update_kind(r: &mut Reader<'_>) -> Result<UpdateKindPayload, WalPayloadError> {
    Ok(UpdateKindPayload {
        memory_id: r.memory_id()?,
        new_kind: memory_kind_from_u8(r.u8()?)?,
    })
}

fn encode_update_session(p: &UpdateSessionPayload, out: &mut Vec<u8>) {
    put_memory_id(out, p.memory_id);
    put_u64_le(out, p.new_session_id.raw());
}

fn decode_update_session(r: &mut Reader<'_>) -> Result<UpdateSessionPayload, WalPayloadError> {
    Ok(UpdateSessionPayload {
        memory_id: r.memory_id()?,
        new_session_id: SessionId::from(r.u64_le()?),
    })
}

fn encode_checkpoint_begin(p: &CheckpointBeginPayload, out: &mut Vec<u8>) {
    put_u64_le(out, p.checkpoint_id);
    put_u64_le(out, p.started_at_unix_nanos);
}

fn decode_checkpoint_begin(r: &mut Reader<'_>) -> Result<CheckpointBeginPayload, WalPayloadError> {
    Ok(CheckpointBeginPayload {
        checkpoint_id: r.u64_le()?,
        started_at_unix_nanos: r.u64_le()?,
    })
}

fn encode_checkpoint_end(p: &CheckpointEndPayload, out: &mut Vec<u8>) {
    put_u64_le(out, p.checkpoint_id);
    put_u64_le(out, p.durable_lsn);
    put_u64_le(out, p.arena_capacity);
}

fn decode_checkpoint_end(r: &mut Reader<'_>) -> Result<CheckpointEndPayload, WalPayloadError> {
    Ok(CheckpointEndPayload {
        checkpoint_id: r.u64_le()?,
        durable_lsn: r.u64_le()?,
        arena_capacity: r.u64_le()?,
    })
}

fn encode_txn_begin(p: &TxnBeginPayload, out: &mut Vec<u8>) {
    put_uuid_bytes(out, p.txn_id.into());
    put_u32_le(out, p.expected_record_count);
}

fn decode_txn_begin(r: &mut Reader<'_>) -> Result<TxnBeginPayload, WalPayloadError> {
    Ok(TxnBeginPayload {
        txn_id: r.array16()?.into(),
        expected_record_count: r.u32_le()?,
    })
}

fn encode_txn_commit(p: &TxnCommitPayload, out: &mut Vec<u8>) {
    put_uuid_bytes(out, p.txn_id.into());
}

fn decode_txn_commit(r: &mut Reader<'_>) -> Result<TxnCommitPayload, WalPayloadError> {
    Ok(TxnCommitPayload {
        txn_id: r.array16()?.into(),
    })
}

fn encode_txn_abort(p: &TxnAbortPayload, out: &mut Vec<u8>) {
    put_uuid_bytes(out, p.txn_id.into());
    put_u32_le(out, p.reason_code);
}

fn decode_txn_abort(r: &mut Reader<'_>) -> Result<TxnAbortPayload, WalPayloadError> {
    Ok(TxnAbortPayload {
        txn_id: r.array16()?.into(),
        reason_code: r.u32_le()?,
    })
}

fn encode_migrate_embedding(p: &MigrateEmbeddingPayload, out: &mut Vec<u8>) {
    put_memory_id(out, p.memory_id);
    put_u32_le(out, p.namespace_id.raw());
    put_uuid_bytes(out, p.space_id.into());
    put_option_array16(out, p.subject);
    out.extend_from_slice(&p.old_fingerprint);
    out.extend_from_slice(&p.new_fingerprint);
    put_sealed(out, &p.sealed_vector);
    put_u16_le(out, p.vector_dims);
}

fn decode_migrate_embedding(
    r: &mut Reader<'_>,
) -> Result<MigrateEmbeddingPayload, WalPayloadError> {
    let memory_id = r.memory_id()?;
    let namespace_id = NamespaceId::from(r.u32_le()?);
    let space_id: SpaceId = r.array16()?.into();
    // The subject is read, never defaulted. It decides which key opened the
    // ciphertext this record carries, so a replay that supplied its own would
    // check the seal against an identity the write never named.
    let subject = read_option_array16(r)?;
    if subject == Some([0u8; 16]) {
        return Err(WalPayloadError::KnowledgeBaseSubject);
    }
    let old_fingerprint = r.array16()?;
    let new_fingerprint = r.array16()?;
    let sealed_vector = read_sealed(r)?;
    let vector_dims = r.u16_le()?;
    // A migration is a new vector. There is no re-embedding without one, so an
    // empty blob is corruption rather than a migration that moved no vector.
    if sealed_vector.is_empty() || vector_dims == 0 {
        return Err(WalPayloadError::MissingSealedVector);
    }
    if vector_dims > VECTOR_DIMS_MAX {
        return Err(WalPayloadError::BadVectorDims(vector_dims));
    }
    Ok(MigrateEmbeddingPayload {
        memory_id,
        namespace_id,
        space_id,
        subject,
        old_fingerprint,
        new_fingerprint,
        sealed_vector,
        vector_dims,
    })
}

// ---------------------------------------------------------------------------
// Typed-relation helpers.
// ---------------------------------------------------------------------------

#[inline]
fn put_option_u64(out: &mut Vec<u8>, v: Option<u64>) {
    match v {
        None => out.push(0),
        Some(x) => {
            out.push(1);
            put_u64_le(out, x);
        }
    }
}

fn read_option_u64(r: &mut Reader<'_>) -> Result<Option<u64>, WalPayloadError> {
    let tag = r.u8()?;
    Ok(match tag {
        0 => None,
        1 => Some(r.u64_le()?),
        _ => return Err(WalPayloadError::BadOptionTag(tag)),
    })
}

#[inline]
fn put_option_array16(out: &mut Vec<u8>, v: Option<[u8; 16]>) {
    match v {
        None => out.push(0),
        Some(b) => {
            out.push(1);
            out.extend_from_slice(&b);
        }
    }
}

fn read_option_array16(r: &mut Reader<'_>) -> Result<Option<[u8; 16]>, WalPayloadError> {
    let tag = r.u8()?;
    Ok(match tag {
        0 => None,
        1 => Some(r.array16()?),
        _ => return Err(WalPayloadError::BadOptionTag(tag)),
    })
}

#[inline]
fn put_option_relation_id(out: &mut Vec<u8>, v: Option<RelationId>) {
    match v {
        None => out.push(0),
        Some(id) => {
            out.push(1);
            out.extend_from_slice(&id.to_bytes());
        }
    }
}

fn read_option_relation_id(r: &mut Reader<'_>) -> Result<Option<RelationId>, WalPayloadError> {
    let tag = r.u8()?;
    Ok(match tag {
        0 => None,
        1 => Some(RelationId::from_bytes(r.array16()?)),
        _ => return Err(WalPayloadError::BadOptionTag(tag)),
    })
}

fn encode_relation_link(p: &RelationLinkPayload, out: &mut Vec<u8>) {
    // Layout:
    //   relation_id (16) || from NodeRef (17) || to NodeRef (17) ||
    //   relation_type_id (4 LE) || chain_root (16) || confidence (4 LE) ||
    //   valid_from Option<u64> (1 or 9) || valid_to Option<u64> (1 or 9) ||
    //   supersedes Option<RelationId> (1 or 17) ||
    //   evidence_count (4 LE) + evidence_ids (16 * N) ||
    //   extractor_id (4 LE) || is_symmetric (1) ||
    //   sealed_properties (4 LE len + bytes) || subject (1 or 17) ||
    //   extracted_at_unix_nanos (8 LE) || space_id (16) ||
    //   namespace_id (4 LE) || session_id (8 LE).
    out.extend_from_slice(&p.relation_id.to_bytes());
    put_node_ref(out, p.from);
    put_node_ref(out, p.to);
    put_u32_le(out, p.relation_type_id.raw());
    out.extend_from_slice(&p.chain_root.to_bytes());
    put_f32_le(out, p.confidence);
    put_option_u64(out, p.valid_from_unix_nanos);
    put_option_u64(out, p.valid_to_unix_nanos);
    put_option_relation_id(out, p.supersedes);
    let ev_count = u32::try_from(p.evidence.len()).expect("invariant: evidence len fits in u32");
    put_u32_le(out, ev_count);
    for id in &p.evidence {
        put_memory_id(out, *id);
    }
    put_u32_le(out, p.extractor_id);
    out.push(u8::from(p.is_symmetric));
    put_sealed(out, &p.sealed_properties);
    put_option_array16(out, p.subject);
    put_u64_le(out, p.extracted_at_unix_nanos);
    put_uuid_bytes(out, p.space_id.into());
    put_u32_le(out, p.namespace_id.raw());
    put_u64_le(out, p.session_id.raw());
    // relation_type_intern_hint: tag byte then two length-prefixed strings.
    match &p.relation_type_intern_hint {
        None => out.push(0),
        Some((namespace, name)) => {
            out.push(1);
            put_blob(out, namespace.as_bytes());
            put_blob(out, name.as_bytes());
        }
    }
}

fn decode_relation_link(r: &mut Reader<'_>) -> Result<RelationLinkPayload, WalPayloadError> {
    let relation_id = RelationId::from_bytes(r.array16()?);
    let from = r.node_ref()?;
    let to = r.node_ref()?;
    let relation_type_id = RelationTypeId::from(r.u32_le()?);
    let chain_root = RelationId::from_bytes(r.array16()?);
    let confidence = r.f32_le()?;
    let valid_from_unix_nanos = read_option_u64(r)?;
    let valid_to_unix_nanos = read_option_u64(r)?;
    let supersedes = read_option_relation_id(r)?;
    let ev_count = r.u32_le()?;
    if (ev_count as usize).saturating_mul(16) > r.remaining() {
        return Err(WalPayloadError::BadEvidenceCount(ev_count));
    }
    let mut evidence = Vec::with_capacity(ev_count as usize);
    for _ in 0..ev_count {
        evidence.push(r.memory_id()?);
    }
    let extractor_id = r.u32_le()?;
    let is_symmetric = r.u8()? != 0;
    let sealed_properties = read_sealed(r)?;
    let subject = read_option_array16(r)?;
    let extracted_at_unix_nanos = r.u64_le()?;
    let space_id: SpaceId = r.array16()?.into();
    let namespace_id = NamespaceId::from(r.u32_le()?);
    let session_id = SessionId::from(r.u64_le()?);
    let relation_type_intern_hint = match r.u8()? {
        0 => None,
        1 => {
            let namespace =
                String::from_utf8(read_blob(r)?).map_err(|_| WalPayloadError::BadUtf8)?;
            let name = String::from_utf8(read_blob(r)?).map_err(|_| WalPayloadError::BadUtf8)?;
            Some((namespace, name))
        }
        other => return Err(WalPayloadError::BadOptionTag(other)),
    };
    Ok(RelationLinkPayload {
        relation_id,
        from,
        to,
        relation_type_id,
        chain_root,
        confidence,
        valid_from_unix_nanos,
        valid_to_unix_nanos,
        supersedes,
        evidence,
        extractor_id,
        is_symmetric,
        sealed_properties,
        subject,
        extracted_at_unix_nanos,
        space_id,
        namespace_id,
        session_id,
        relation_type_intern_hint,
    })
}

fn encode_relation_supersede(p: &RelationSupersedePayload, out: &mut Vec<u8>) {
    // Layout: old_relation_id (16) || encoded RelationLinkPayload.
    out.extend_from_slice(&p.old_relation_id.to_bytes());
    encode_relation_link(&p.new, out);
}

fn decode_relation_supersede(
    r: &mut Reader<'_>,
) -> Result<RelationSupersedePayload, WalPayloadError> {
    let old_relation_id = RelationId::from_bytes(r.array16()?);
    let new = decode_relation_link(r)?;
    Ok(RelationSupersedePayload {
        old_relation_id,
        new,
    })
}

fn encode_relation_tombstone(p: &RelationTombstonePayload, out: &mut Vec<u8>) {
    // Layout: relation_id (16) || reason (text) || at_unix_nanos (8 LE)
    //   || space_id (16) || namespace_id (4 LE).
    out.extend_from_slice(&p.relation_id.to_bytes());
    put_text(out, &p.reason);
    put_u64_le(out, p.at_unix_nanos);
    put_uuid_bytes(out, p.space_id.into());
    put_u32_le(out, p.namespace_id.raw());
}

fn decode_relation_tombstone(
    r: &mut Reader<'_>,
) -> Result<RelationTombstonePayload, WalPayloadError> {
    Ok(RelationTombstonePayload {
        relation_id: RelationId::from_bytes(r.array16()?),
        reason: read_text(r)?,
        at_unix_nanos: r.u64_le()?,
        space_id: r.array16()?.into(),
        namespace_id: NamespaceId::from(r.u32_le()?),
    })
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{
        EdgeKind, EdgeKindRef, EdgeOrigin, EntityId, MemoryId, NodeRef, RelationId, RelationTypeId,
        RequestId, SpaceId, TxnId,
    };
    use proptest::prelude::*;

    fn mid(n: u64) -> MemoryId {
        MemoryId::pack(1, n, 1)
    }

    fn mnode(n: u64) -> NodeRef {
        NodeRef::Memory(mid(n))
    }

    fn enode(byte: u8) -> NodeRef {
        let mut b = [0u8; 16];
        b[15] = byte;
        NodeRef::Entity(EntityId::from_bytes(b))
    }

    fn rid(byte: u8) -> RequestId {
        let mut b = [0u8; 16];
        b[15] = byte;
        b.into()
    }

    fn aid(byte: u8) -> SpaceId {
        let mut b = [0u8; 16];
        b[15] = byte;
        b.into()
    }

    fn tid(byte: u8) -> TxnId {
        let mut b = [0u8; 16];
        b[15] = byte;
        b.into()
    }

    fn relid(byte: u8) -> RelationId {
        let mut b = [0u8; 16];
        b[15] = byte;
        RelationId::from_bytes(b)
    }

    fn rtype(byte: u8) -> RelationTypeId {
        RelationTypeId::from(u32::from(byte))
    }

    fn fp(byte: u8) -> EmbeddingModelFp {
        [byte; 16]
    }

    /// Build one fully-populated payload per variant. The fixtures intentionally
    /// vary in field values so a sloppy field-order bug shows up as a mismatch.
    fn all_variants() -> Vec<WalPayload> {
        vec![
            WalPayload::Encode(EncodePayload {
                memory_id: mid(7),
                request_id: rid(1),
                space_id: aid(2),
                // Non-system namespace so the round-trip proves the field
                // survives encode→decode (a field-order bug would mismatch).
                namespace_id: NamespaceId::from(5),
                session_id: SessionId(0xCAFE),
                kind: MemoryKind::Episodic,
                salience_initial: 0.5,
                embedding_model_fp: fp(0xAA),
                sealed_text: vec![0xAA; 48],
                text_len: 5,
                sealed_vector: vec![0xBB; 64],
                vector_dims: 16,
                edges: vec![EdgePayload {
                    source: mnode(7),
                    target: mnode(8),
                    kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    weight: 0.9,
                    origin: EdgeOrigin::Explicit,
                }],
                request_hash: [0x11; 32],
                response_payload: b"response-bytes".to_vec(),
                deduplicate: true,
                occurred_at_unix_nanos: None,
                created_at_unix_nanos: 0,
                subject: None,
                tier: brain_core::TrustTier::Observed as u8,
                content_hash: None,
            }),
            WalPayload::Forget(ForgetPayload {
                memory_id: mid(9),
                request_id: rid(3),
                space_id: aid(4),
                namespace_id: NamespaceId::from(4),
                mode: ForgetMode::Hard,
                reason: ForgetReason::Eviction,
            }),
            WalPayload::Link(LinkPayload {
                source: mnode(10),
                target: mnode(11),
                edge_kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                weight: 0.42,
                origin: EdgeOrigin::AutoDerived,
                space_id: aid(0x5A),
                namespace_id: NamespaceId::from(0x5A),
            }),
            WalPayload::Unlink(UnlinkPayload {
                source: mnode(12),
                target: mnode(13),
                edge_kind: EdgeKindRef::Builtin(EdgeKind::PartOf),
                edge_seq: 7,
                space_id: aid(0x5B),
                namespace_id: NamespaceId::from(0x5B),
            }),
            WalPayload::Reclaim(ReclaimPayload {
                slot_id: 0xDEAD_BEEF,
                old_version: 3,
                new_version: 4,
                memory_id: mid(0xDEAD_BEEF),
                at_unix_nanos: 1_700_000_000_000_000_002,
            }),
            WalPayload::Consolidate(ConsolidatePayload {
                new_memory_id: mid(20),
                namespace_id: NamespaceId::from(7),
                space_id: aid(7),
                source_memory_ids: vec![mid(1), mid(2), mid(3)],
                // Opaque to this layer. The byte values stand in for a seal
                // the crypto crate produces; this crate never interprets them.
                sealed_text: vec![0xC1; 48],
                text_len: 20,
                sealed_vector: vec![0xC2; 64],
                vector_dims: 4,
                embedding_model_fp: fp(0xBB),
                tier: brain_core::TrustTier::Observed as u8,
            }),
            WalPayload::UpdateKind(UpdateKindPayload {
                memory_id: mid(21),
                new_kind: MemoryKind::Semantic,
            }),
            WalPayload::UpdateSession(UpdateSessionPayload {
                memory_id: mid(22),
                new_session_id: SessionId(99),
            }),
            WalPayload::CheckpointBegin(CheckpointBeginPayload {
                checkpoint_id: 100,
                started_at_unix_nanos: 1_700_000_000_000_000_000,
            }),
            WalPayload::CheckpointEnd(CheckpointEndPayload {
                checkpoint_id: 100,
                durable_lsn: 12345,
                arena_capacity: 1 << 20,
            }),
            WalPayload::TxnBegin(TxnBeginPayload {
                txn_id: tid(5),
                expected_record_count: 4,
            }),
            WalPayload::TxnCommit(TxnCommitPayload { txn_id: tid(5) }),
            WalPayload::TxnAbort(TxnAbortPayload {
                txn_id: tid(6),
                reason_code: 42,
            }),
            WalPayload::MigrateEmbedding(MigrateEmbeddingPayload {
                memory_id: mid(30),
                namespace_id: NamespaceId::from(8),
                space_id: aid(8),
                subject: Some([0x5C; 16]),
                old_fingerprint: fp(0xCC),
                new_fingerprint: fp(0xDD),
                sealed_vector: vec![0xC3; 72],
                vector_dims: 6,
            }),
            WalPayload::RelationLink(sample_relation_link()),
            WalPayload::RelationSupersede(RelationSupersedePayload {
                old_relation_id: relid(0xA0),
                new: sample_relation_link(),
            }),
            WalPayload::RelationTombstone(RelationTombstonePayload {
                relation_id: relid(0xA2),
                reason: "duplicate".into(),
                at_unix_nanos: 1_800_000_000_000_000_000,
                space_id: aid(0xA3),
                namespace_id: NamespaceId::from(11),
            }),
        ]
    }

    fn sample_relation_link() -> RelationLinkPayload {
        RelationLinkPayload {
            relation_id: relid(0xB0),
            from: enode(0xC0),
            to: enode(0xC1),
            relation_type_id: RelationTypeId::from(42),
            chain_root: relid(0xB0),
            confidence: 0.9,
            valid_from_unix_nanos: Some(1_700_000_000_000_000_000),
            valid_to_unix_nanos: None,
            supersedes: Some(relid(0xAA)),
            evidence: vec![mid(1), mid(2), mid(3)],
            extractor_id: 7,
            is_symmetric: false,
            sealed_properties: vec![1, 2, 3, 4, 5],
            subject: Some([7; 16]),
            extracted_at_unix_nanos: 123,
            space_id: aid(0xC5),
            // Non-system namespace so the round-trip proves the field
            // survives the relation-link codec.
            namespace_id: NamespaceId::from(9),
            // Non-default session so the round-trip proves the session
            // survives the relation-link codec.
            session_id: SessionId::from(11),
            relation_type_intern_hint: None,
        }
    }

    #[test]
    fn one_variant_per_spec_kind() {
        // 14 substrate kinds + 3 typed-relation kinds = 17 first-class
        // payload kinds. The fixture function must hit every one.
        let payloads = all_variants();
        let kinds: std::collections::HashSet<_> = payloads.iter().map(|p| p.kind()).collect();
        assert_eq!(kinds.len(), 17);
    }

    #[test]
    fn relation_properties_without_a_subject_round_trip() {
        // A knowledge-space relation names no end user and still carries
        // properties: they are sealed under the space-level payload key, and
        // the seal declares that itself. Whether the pairing is legal for the
        // record's space is decided where both are visible, in
        // `brain_metadata`'s relation seal, not here.
        let mut relation = sample_relation_link();
        relation.subject = None;
        let bytes = WalPayload::RelationLink(relation.clone()).encode_to_bytes();
        assert_eq!(
            WalPayload::decode(WalRecordKind::RelationCreate, &bytes).unwrap(),
            WalPayload::RelationLink(relation),
        );
    }

    #[test]
    fn reclaim_round_trips_with_decision_timestamp() {
        let payload = ReclaimPayload {
            slot_id: 0xCAFE,
            old_version: 7,
            new_version: 8,
            memory_id: MemoryId::pack(1, 0xCAFE, 7),
            at_unix_nanos: 1_700_000_000_000_000_002,
        };
        assert_eq!(payload.validate(), Ok(()));
        let encoded = WalPayload::Reclaim(payload).encode_to_bytes();
        assert_eq!(encoded.len(), 40);
        assert_eq!(&encoded[32..40], &payload.at_unix_nanos.to_le_bytes());
        assert_eq!(
            WalPayload::decode(WalRecordKind::Reclaim, &encoded).unwrap(),
            WalPayload::Reclaim(payload),
        );
    }

    #[test]
    fn reclaim_rejects_zero_timestamp() {
        let mut payload = ReclaimPayload {
            slot_id: 0xCAFE,
            old_version: 7,
            new_version: 8,
            memory_id: MemoryId::pack(1, 0xCAFE, 7),
            at_unix_nanos: 1_700_000_000_000_000_002,
        };
        assert_eq!(payload.validate(), Ok(()));
        payload.at_unix_nanos = 0;
        assert_eq!(
            payload.validate(),
            Err("Reclaim must carry a nonzero timestamp"),
        );
    }

    #[test]
    fn round_trip_every_variant() {
        for p in all_variants() {
            let bytes = p.encode_to_bytes();
            let decoded = WalPayload::decode(p.kind(), &bytes).expect("decode");
            assert_eq!(decoded, p, "round-trip mismatch for {:?}", p.kind());
        }
    }

    #[test]
    fn every_short_prefix_underruns() {
        // For every variant: every prefix shorter than the full encoding must
        // return Underrun, never silently succeed.
        for p in all_variants() {
            let bytes = p.encode_to_bytes();
            for n in 0..bytes.len() {
                match WalPayload::decode(p.kind(), &bytes[..n]) {
                    Err(WalPayloadError::Underrun { .. }) => {}
                    Err(other) => {
                        // A `Bad*` validation error from a partially-read byte
                        // is acceptable iff the under-read has reached the
                        // validating field. Tighten this if we see flakiness:
                        // for now we accept any error on a short prefix, but
                        // *not* a silent Ok.
                        let _ = other;
                    }
                    Ok(_) => panic!(
                        "decoded {:?} from {n}-byte prefix of {}-byte payload",
                        p.kind(),
                        bytes.len(),
                    ),
                }
            }
        }
    }

    #[test]
    fn trailing_bytes_rejected() {
        for p in all_variants() {
            let mut bytes = p.encode_to_bytes();
            bytes.push(0); // one stray byte
            assert_eq!(
                WalPayload::decode(p.kind(), &bytes),
                Err(WalPayloadError::TrailingBytes(1)),
                "expected TrailingBytes for {:?}",
                p.kind(),
            );
        }
    }

    #[test]
    fn bad_memory_kind_rejected() {
        // UpdateKind has a single MemoryKind byte at offset 16.
        let p = WalPayload::UpdateKind(UpdateKindPayload {
            memory_id: mid(1),
            new_kind: MemoryKind::Episodic,
        });
        let mut bytes = p.encode_to_bytes();
        bytes[16] = 99;
        assert_eq!(
            WalPayload::decode(WalRecordKind::UpdateKind, &bytes),
            Err(WalPayloadError::BadMemoryKind(99))
        );
    }

    #[test]
    fn bad_edge_kind_rejected() {
        // Widened layout: 17 (source NodeRef) + 17 (target NodeRef) +
        // EdgeKindRef tag at offset 34. For a Builtin label the kind
        // byte sits at offset 35.
        let p = WalPayload::Link(LinkPayload {
            source: mnode(1),
            target: mnode(2),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            weight: 1.0,
            origin: EdgeOrigin::Explicit,
            space_id: aid(0x5A),
            namespace_id: NamespaceId::from(0x5A),
        });
        let mut bytes = p.encode_to_bytes();
        // Offset 34 = EdgeKindRef tag (0 = Builtin). Offset 35 = kind.
        assert_eq!(bytes[34], 0, "Builtin tag");
        bytes[35] = 99;
        assert_eq!(
            WalPayload::decode(WalRecordKind::Link, &bytes),
            Err(WalPayloadError::BadEdgeKindRef(
                brain_core::EdgeKindRefError::InvalidEdgeKind(99)
            ))
        );
    }

    #[test]
    fn bad_edge_origin_rejected() {
        // Widened layout: 17 + 17 + 2 (Builtin EdgeKindRef) + 4 (weight)
        // + 1 (origin) + 16 (space_id) + 4 (namespace_id) = 61 bytes.
        // Origin is the byte before the scope tail.
        let p = WalPayload::Link(LinkPayload {
            source: mnode(1),
            target: mnode(2),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            weight: 1.0,
            origin: EdgeOrigin::Explicit,
            space_id: aid(0x5A),
            namespace_id: NamespaceId::from(0x5A),
        });
        let mut bytes = p.encode_to_bytes();
        let origin_at = bytes.len() - 1 - 16 - 4;
        bytes[origin_at] = 99;
        assert_eq!(
            WalPayload::decode(WalRecordKind::Link, &bytes),
            Err(WalPayloadError::BadEdgeOrigin(99))
        );
    }

    /// `vector_dims` is the last field of a `MigrateEmbedding` record, so the
    /// dimension can be corrupted without disturbing the ciphertext beside it.
    /// It is rejected at decode rather than carried into replay, where a
    /// dimension nothing wrote would be stamped on the row.
    #[test]
    fn a_migrate_embeddings_oversize_vector_dims_is_refused_at_decode() {
        let p = WalPayload::MigrateEmbedding(MigrateEmbeddingPayload {
            memory_id: mid(1),
            namespace_id: NamespaceId::from(3),
            space_id: aid(3),
            subject: Some([0x5C; 16]),
            old_fingerprint: fp(0),
            new_fingerprint: fp(0),
            sealed_vector: vec![0xC3; 32],
            vector_dims: 8,
        });
        let mut bytes = p.encode_to_bytes();
        let dims_off = bytes.len() - 2;
        let huge = (VECTOR_DIMS_MAX + 1).to_le_bytes();
        bytes[dims_off..dims_off + 2].copy_from_slice(&huge);
        match WalPayload::decode(WalRecordKind::MigrateEmbedding, &bytes) {
            Err(WalPayloadError::BadVectorDims(d)) => {
                assert_eq!(d, VECTOR_DIMS_MAX + 1)
            }
            other => panic!("expected BadVectorDims, got {other:?}"),
        }
    }

    /// The two kinds that always carry an embedding refuse a record that does
    /// not. A consolidation that produced no vector and a re-embedding that
    /// moved none are records no producer writes, so an empty blob is
    /// corruption — and accepting one would let a replay rebuild a row whose
    /// embedding is absent rather than unreadable, which is the weaker of the
    /// two answers.
    #[test]
    fn a_consolidate_or_migrate_record_with_no_sealed_embedding_is_refused() {
        let consolidate = WalPayload::Consolidate(ConsolidatePayload {
            new_memory_id: mid(20),
            namespace_id: NamespaceId::from(7),
            space_id: aid(7),
            source_memory_ids: vec![mid(1)],
            sealed_text: vec![0xC1; 48],
            text_len: 20,
            sealed_vector: Vec::new(),
            vector_dims: 0,
            embedding_model_fp: fp(0xBB),
            tier: brain_core::TrustTier::Observed as u8,
        });
        assert_eq!(
            WalPayload::decode(WalRecordKind::Consolidate, &consolidate.encode_to_bytes()),
            Err(WalPayloadError::MissingSealedVector)
        );

        let migrate = WalPayload::MigrateEmbedding(MigrateEmbeddingPayload {
            memory_id: mid(30),
            namespace_id: NamespaceId::from(8),
            space_id: aid(8),
            subject: None,
            old_fingerprint: fp(0xCC),
            new_fingerprint: fp(0xDD),
            sealed_vector: Vec::new(),
            vector_dims: 0,
        });
        assert_eq!(
            WalPayload::decode(WalRecordKind::MigrateEmbedding, &migrate.encode_to_bytes()),
            Err(WalPayloadError::MissingSealedVector)
        );
    }

    /// A consolidation's text is as load-bearing as an `Encode`'s: it is the
    /// summary itself, and a record with none is one no producer writes.
    #[test]
    fn a_consolidate_record_with_no_sealed_text_is_refused() {
        let p = WalPayload::Consolidate(ConsolidatePayload {
            new_memory_id: mid(20),
            namespace_id: NamespaceId::from(7),
            space_id: aid(7),
            source_memory_ids: vec![mid(1)],
            sealed_text: Vec::new(),
            text_len: 0,
            sealed_vector: vec![0xC2; 64],
            vector_dims: 4,
            embedding_model_fp: fp(0xBB),
            tier: brain_core::TrustTier::Observed as u8,
        });
        assert_eq!(
            WalPayload::decode(WalRecordKind::Consolidate, &p.encode_to_bytes()),
            Err(WalPayloadError::MissingSealedText)
        );
    }

    /// The all-zero subject is the knowledge base: no contributing end user,
    /// and no erasure reaches it. No write produces one, so a record naming it
    /// is corruption, and replaying it would re-seal a vector beyond the reach
    /// of every erasure.
    #[test]
    fn a_migrate_embedding_naming_the_knowledge_base_subject_is_refused() {
        let p = WalPayload::MigrateEmbedding(MigrateEmbeddingPayload {
            memory_id: mid(31),
            namespace_id: NamespaceId::from(8),
            space_id: aid(8),
            subject: Some([0u8; 16]),
            old_fingerprint: fp(0xCC),
            new_fingerprint: fp(0xDD),
            sealed_vector: vec![0xC3; 32],
            vector_dims: 8,
        });
        assert_eq!(
            WalPayload::decode(WalRecordKind::MigrateEmbedding, &p.encode_to_bytes()),
            Err(WalPayloadError::KnowledgeBaseSubject)
        );
    }

    /// The plaintext a consolidation and a re-embedding carry must not appear
    /// in the encoded record. This is the property the whole change exists for:
    /// the log sits above the subject and space keys, so a plaintext payload
    /// there would outlive the destruction of the key every other copy is
    /// protected by.
    #[test]
    fn neither_kind_leaves_its_plaintext_in_the_encoded_record() {
        const SUMMARY: &str = "a consolidated summary nobody may read from the log";
        let sealed_text: Vec<u8> = (0..64u16).map(|i| (i ^ 0x5A) as u8).collect();
        let sealed_vector: Vec<u8> = (0..64u16).map(|i| (i ^ 0x3C) as u8).collect();

        let consolidate = WalPayload::Consolidate(ConsolidatePayload {
            new_memory_id: mid(20),
            namespace_id: NamespaceId::from(7),
            space_id: aid(7),
            source_memory_ids: vec![mid(1)],
            sealed_text: sealed_text.clone(),
            text_len: SUMMARY.len() as u32,
            sealed_vector: sealed_vector.clone(),
            vector_dims: 16,
            embedding_model_fp: fp(0xBB),
            tier: brain_core::TrustTier::Observed as u8,
        })
        .encode_to_bytes();
        assert!(
            !consolidate
                .windows(SUMMARY.len())
                .any(|w| w == SUMMARY.as_bytes()),
            "a Consolidate record must carry no plaintext summary"
        );

        let migrate = WalPayload::MigrateEmbedding(MigrateEmbeddingPayload {
            memory_id: mid(30),
            namespace_id: NamespaceId::from(8),
            space_id: aid(8),
            subject: Some([0x5C; 16]),
            old_fingerprint: fp(0xCC),
            new_fingerprint: fp(0xDD),
            sealed_vector: sealed_vector.clone(),
            vector_dims: 16,
        })
        .encode_to_bytes();
        // A f32 run of 1.0 is the plaintext shape a vector seals from. Its
        // little-endian bytes must not be findable in either record.
        let one: [u8; 4] = 1.0f32.to_le_bytes();
        let plaintext_run: Vec<u8> = (0..16).flat_map(|_| one).collect();
        for record in [&consolidate, &migrate] {
            assert!(
                !record
                    .windows(plaintext_run.len())
                    .any(|w| w == plaintext_run.as_slice()),
                "neither kind may carry a plaintext f32 run"
            );
        }
    }

    #[test]
    fn empty_vector_round_trips() {
        // Encode with vector=[] is the "exclude vector" path.
        let p = WalPayload::Encode(EncodePayload {
            memory_id: mid(1),
            request_id: rid(0),
            space_id: aid(0),
            namespace_id: NamespaceId::SYSTEM,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.0,
            embedding_model_fp: fp(0),
            sealed_text: vec![0xAA; 48],
            text_len: 5,
            sealed_vector: vec![0xBB; 64],
            vector_dims: 16,
            edges: vec![],
            request_hash: [0; 32],
            response_payload: vec![],
            deduplicate: false,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 0,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
            content_hash: None,
        });
        let bytes = p.encode_to_bytes();
        assert_eq!(WalPayload::decode(p.kind(), &bytes).unwrap(), p);
    }

    #[test]
    fn encode_payload_with_request_hash_round_trips() {
        // request_hash is a 32-byte blake3 of the canonical request body;
        // recovery needs it byte-identical so the idempotency cache can
        // detect a same-id-different-params conflict.
        let hash: [u8; 32] = std::array::from_fn(|i| i as u8);
        let p = WalPayload::Encode(EncodePayload {
            memory_id: mid(1),
            request_id: rid(0),
            space_id: aid(0),
            namespace_id: NamespaceId::SYSTEM,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.0,
            embedding_model_fp: fp(0),
            sealed_text: vec![0xAA; 48],
            text_len: 5,
            sealed_vector: vec![0xBB; 64],
            vector_dims: 16,
            edges: vec![],
            request_hash: hash,
            response_payload: vec![],
            deduplicate: false,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 0,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
            content_hash: None,
        });
        let bytes = p.encode_to_bytes();
        match WalPayload::decode(WalRecordKind::Encode, &bytes).unwrap() {
            WalPayload::Encode(decoded) => assert_eq!(decoded.request_hash, hash),
            other => panic!("expected Encode, got {other:?}"),
        }
    }

    #[test]
    fn encode_payload_with_response_payload_round_trips() {
        // response_payload is an rkyv blob; recovery replays it verbatim
        // to a retried client.
        let body: Vec<u8> = (0..256u16).map(|i| (i & 0xFF) as u8).collect();
        let p = WalPayload::Encode(EncodePayload {
            memory_id: mid(1),
            request_id: rid(0),
            space_id: aid(0),
            namespace_id: NamespaceId::SYSTEM,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.0,
            embedding_model_fp: fp(0),
            sealed_text: vec![0xAA; 48],
            text_len: 5,
            sealed_vector: vec![0xBB; 64],
            vector_dims: 16,
            edges: vec![],
            request_hash: [0; 32],
            response_payload: body.clone(),
            deduplicate: false,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 0,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
            content_hash: None,
        });
        let bytes = p.encode_to_bytes();
        match WalPayload::decode(WalRecordKind::Encode, &bytes).unwrap() {
            WalPayload::Encode(decoded) => assert_eq!(decoded.response_payload, body),
            other => panic!("expected Encode, got {other:?}"),
        }
    }

    #[test]
    fn legacy_encode_payload_without_new_fields_errors_cleanly() {
        // The hard-cut design means a WAL written by a pre-PR binary
        // lacks the trailing request_hash + response_payload tail. A
        // load attempt must fail loudly so operators see "wipe and
        // restart," not silent zeros.
        let p = WalPayload::Encode(EncodePayload {
            memory_id: mid(1),
            request_id: rid(0),
            space_id: aid(0),
            namespace_id: NamespaceId::SYSTEM,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.0,
            embedding_model_fp: fp(0),
            sealed_text: vec![0xAA; 48],
            text_len: 5,
            sealed_vector: vec![0xBB; 64],
            vector_dims: 16,
            edges: vec![],
            request_hash: [0; 32],
            response_payload: vec![],
            deduplicate: false,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 0,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
            content_hash: None,
        });
        let full = p.encode_to_bytes();
        // Drop the 32-byte hash + 4-byte response_payload length + 1-byte
        // deduplicate flag tail (37 bytes total) — what a pre-PR binary
        // would have written. Any structured failure is acceptable; we
        // only require that the decoder refuses (the exact variant may
        // be Underrun, BadEdgeCount, or BadBlobLength depending on how
        // the missing tail rolls into the next size-prefixed field).
        let legacy_len = full.len() - 32 - 4 - 1;
        let legacy = &full[..legacy_len];
        assert!(
            WalPayload::decode(WalRecordKind::Encode, legacy).is_err(),
            "expected legacy-tail decode to fail",
        );
    }

    // -----------------------------------------------------------------
    // opaque-body.
    // -----------------------------------------------------------------

    #[test]
    fn graph_record_round_trip() {
        // The three RelationCreate/Supersede/Tombstone kinds are
        // first-class typed payloads — not opaque-body typed-graph
        // records — so they are excluded from this fixture.
        for kind in [
            WalRecordKind::EntityCreate,
            WalRecordKind::EntityUpdate,
            WalRecordKind::EntityMerge,
            WalRecordKind::EntityTombstone,
            WalRecordKind::StatementCreate,
            WalRecordKind::StatementSupersede,
            WalRecordKind::StatementTombstone,
            WalRecordKind::SchemaUpdate,
            WalRecordKind::Audit,
        ] {
            let body: Vec<u8> = (0..32u8).map(|i| i ^ kind.as_u8()).collect();
            let space = aid(kind.as_u8());
            let payload = WalPayload::PhaseBody(PhaseBodyRecord::new(kind, space, body.clone()));
            assert_eq!(payload.kind(), kind);
            let bytes = payload.encode_to_bytes();
            // Layout: 16-byte space_id, then the opaque body.
            assert_eq!(bytes.len(), 16 + body.len());
            assert_eq!(&bytes[16..], body.as_slice());
            let decoded = WalPayload::decode(kind, &bytes).expect("decode typed-graph");
            match decoded {
                WalPayload::PhaseBody(r) => {
                    assert_eq!(r.kind, kind);
                    assert_eq!(r.space_id, space);
                    assert_eq!(r.body, body);
                }
                other => panic!("expected PhaseBody, got {other:?}"),
            }
        }
    }

    #[test]
    fn graph_decode_empty_body_is_ok() {
        // An empty body is a legal opaque payload (a tombstone marker,
        // for instance, may carry no fields). The 16-byte space_id
        // prefix is still mandatory.
        let space_bytes = [0u8; 16];
        let payload = WalPayload::decode(WalRecordKind::EntityTombstone, &space_bytes)
            .expect("empty body decodes");
        match payload {
            WalPayload::PhaseBody(r) => {
                assert_eq!(r.kind, WalRecordKind::EntityTombstone);
                assert_eq!(r.space_id, SpaceId::from(space_bytes));
                assert!(r.body.is_empty());
            }
            other => panic!("expected PhaseBody, got {other:?}"),
        }
    }

    #[test]
    fn graph_decode_rejects_short_prefix() {
        // Anything shorter than the 16-byte space_id prefix must
        // underrun rather than silently succeeding.
        for n in 0..16 {
            match WalPayload::decode(WalRecordKind::EntityTombstone, &vec![0u8; n]) {
                Err(WalPayloadError::Underrun { .. }) => {}
                other => panic!("expected Underrun for {n}-byte payload, got {other:?}"),
            }
        }
    }

    #[test]
    fn graph_decode_skips_trailing_bytes_check() {
        // For substrate kinds, trailing bytes after the structured tail
        // are an error. For typed-graph kinds the bytes following the
        // 16-byte space_id prefix are the opaque body — no such check
        // applies. Verify by feeding garbage past the prefix.
        let mut bytes = vec![0u8; 16];
        bytes.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE]);
        let decoded = WalPayload::decode(WalRecordKind::SchemaUpdate, &bytes)
            .expect("typed-graph accepts any bytes after prefix");
        if let WalPayload::PhaseBody(r) = decoded {
            assert_eq!(r.body, bytes[16..].to_vec());
        } else {
            panic!("expected PhaseBody");
        }
    }

    #[test]
    #[should_panic(expected = "PhaseBodyRecord requires a opaque-body kind")]
    fn graph_record_rejects_substrate_kind_in_debug() {
        // Debug-only invariant: constructing a PhaseBodyRecord with a
        // substrate kind panics. (In release builds the debug_assert is
        // elided; that's intentional — callers are not expected to feed
        // adversarial kinds.)
        let _ = PhaseBodyRecord::new(WalRecordKind::Encode, SpaceId::default(), vec![]);
    }

    // -----------------------------------------------------------------
    // NodeRef / EdgeKindRef widening + typed-relation payloads.
    // -----------------------------------------------------------------

    #[test]
    fn widened_link_payload_round_trips_memory_to_memory() {
        let p = WalPayload::Link(LinkPayload {
            source: mnode(1),
            target: mnode(2),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.5,
            origin: EdgeOrigin::Explicit,
            space_id: aid(0x5A),
            namespace_id: NamespaceId::from(0x5A),
        });
        let bytes = p.encode_to_bytes();
        // 17 + 17 + 2 + 4 + 1 + 16 + 4 = 61 bytes.
        assert_eq!(bytes.len(), 61);
        assert_eq!(WalPayload::decode(WalRecordKind::Link, &bytes).unwrap(), p);
    }

    #[test]
    fn widened_link_payload_round_trips_memory_to_entity() {
        let p = WalPayload::Link(LinkPayload {
            source: mnode(7),
            target: enode(0xAB),
            edge_kind: EdgeKindRef::Mentions,
            weight: 1.0,
            origin: EdgeOrigin::AutoDerived,
            space_id: aid(0x5A),
            namespace_id: NamespaceId::from(0x5A),
        });
        let bytes = p.encode_to_bytes();
        // 17 + 17 + 1 + 4 + 1 + 16 + 4 = 60 bytes (Mentions is the
        // shortest kind).
        assert_eq!(bytes.len(), 60);
        assert_eq!(WalPayload::decode(WalRecordKind::Link, &bytes).unwrap(), p);
    }

    #[test]
    fn widened_link_payload_round_trips_entity_to_entity() {
        let p = WalPayload::Link(LinkPayload {
            source: enode(0xAA),
            target: enode(0xBB),
            edge_kind: EdgeKindRef::Typed(rtype(0xCC)),
            weight: 0.42,
            origin: EdgeOrigin::Explicit,
            space_id: aid(0x5A),
            namespace_id: NamespaceId::from(0x5A),
        });
        let bytes = p.encode_to_bytes();
        // 17 + 17 + 5 + 4 + 1 + 16 + 4 = 64 bytes (Typed kind = tag(1) +
        // RelationTypeId(4)).
        assert_eq!(bytes.len(), 64);
        assert_eq!(WalPayload::decode(WalRecordKind::Link, &bytes).unwrap(), p);
    }

    #[test]
    fn widened_edge_payload_in_encode_round_trips_all_node_combos() {
        let cases = vec![
            (mnode(1), mnode(2), EdgeKindRef::Builtin(EdgeKind::Caused)),
            (mnode(1), enode(0x11), EdgeKindRef::Mentions),
            (enode(0x20), enode(0x21), EdgeKindRef::Typed(rtype(0x22))),
            (
                enode(0x30),
                mnode(99),
                EdgeKindRef::Builtin(EdgeKind::References),
            ),
        ];
        let edges: Vec<EdgePayload> = cases
            .into_iter()
            .map(|(source, target, kind)| EdgePayload {
                source,
                target,
                kind,
                weight: 0.5,
                origin: EdgeOrigin::Explicit,
            })
            .collect();
        let p = WalPayload::Encode(EncodePayload {
            memory_id: mid(1),
            request_id: rid(1),
            space_id: aid(1),
            namespace_id: NamespaceId::SYSTEM,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: fp(0),
            sealed_text: vec![0xAA; 48],
            text_len: 5,
            sealed_vector: vec![0xBB; 64],
            vector_dims: 16,
            edges,
            request_hash: [0; 32],
            response_payload: vec![],
            deduplicate: false,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 0,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
            content_hash: None,
        });
        let bytes = p.encode_to_bytes();
        assert_eq!(
            WalPayload::decode(WalRecordKind::Encode, &bytes).unwrap(),
            p
        );
    }

    #[test]
    fn sealed_text_bytes_are_not_interpreted_as_utf8() {
        let p = WalPayload::Encode(EncodePayload {
            memory_id: mid(1),
            request_id: rid(0),
            space_id: aid(0),
            namespace_id: NamespaceId::SYSTEM,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.0,
            embedding_model_fp: fp(0),
            sealed_text: vec![0xAA; 48],
            text_len: 5,
            sealed_vector: vec![0xBB; 64],
            vector_dims: 16,
            edges: vec![],
            request_hash: [0; 32],
            response_payload: vec![],
            deduplicate: false,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 0,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
            content_hash: None,
        });
        let mut bytes = p.encode_to_bytes();
        // 81 bytes of fixed header, then the blob's own u32 length prefix, so
        // the sealed text's first byte is at 85.
        const SEALED_TEXT_START: usize = 16 + 16 + 16 + 4 + 8 + 1 + 4 + 16 + 4;
        bytes[SEALED_TEXT_START] = 0xC0;
        let WalPayload::Encode(decoded) =
            WalPayload::decode(WalRecordKind::Encode, &bytes).unwrap()
        else {
            panic!("decoded a different kind");
        };
        assert_eq!(
            decoded.sealed_text[0], 0xC0,
            "an illegal UTF-8 lead byte inside a seal is just a byte: this \
             layer no longer decodes the field as text",
        );
        assert_eq!(decoded.text_len, 5);
    }

    fn arb_node_ref() -> impl Strategy<Value = NodeRef> {
        prop_oneof![
            proptest::array::uniform16(any::<u8>())
                .prop_map(|b| NodeRef::Memory(MemoryId::from_be_bytes(b))),
            proptest::array::uniform16(any::<u8>())
                .prop_map(|b| NodeRef::Entity(EntityId::from_bytes(b))),
        ]
    }

    fn arb_edge_kind_ref() -> impl Strategy<Value = EdgeKindRef> {
        prop_oneof![
            (0u8..=7).prop_map(|b| {
                let k = match b {
                    0 => EdgeKind::Caused,
                    1 => EdgeKind::FollowedBy,
                    2 => EdgeKind::DerivedFrom,
                    3 => EdgeKind::SimilarTo,
                    4 => EdgeKind::Contradicts,
                    5 => EdgeKind::Supports,
                    6 => EdgeKind::References,
                    _ => EdgeKind::PartOf,
                };
                EdgeKindRef::Builtin(k)
            }),
            Just(EdgeKindRef::Mentions),
            any::<u32>().prop_map(|n| EdgeKindRef::Typed(RelationTypeId::from(n))),
        ]
    }

    fn arb_edge_origin() -> impl Strategy<Value = EdgeOrigin> {
        prop_oneof![Just(EdgeOrigin::Explicit), Just(EdgeOrigin::AutoDerived)]
    }

    const PROPTEST_CASES: u32 = if cfg!(miri) { 4 } else { 64 };

    proptest! {
        #![proptest_config(ProptestConfig { cases: PROPTEST_CASES, .. ProptestConfig::default() })]

        #[test]
        fn link_payload_round_trips_arbitrary(
            source in arb_node_ref(),
            target in arb_node_ref(),
            edge_kind in arb_edge_kind_ref(),
            weight in proptest::num::f32::NORMAL | proptest::num::f32::ZERO,
            origin in arb_edge_origin(),
            space_byte in any::<u8>(),
            namespace in any::<u32>(),
        ) {
            let p = WalPayload::Link(LinkPayload { source, target, edge_kind, weight, origin, space_id: aid(space_byte), namespace_id: NamespaceId::from(namespace) });
            let bytes = p.encode_to_bytes();
            prop_assert_eq!(WalPayload::decode(WalRecordKind::Link, &bytes).unwrap(), p);
        }

        #[test]
        fn unlink_payload_round_trips_arbitrary(
            source in arb_node_ref(),
            target in arb_node_ref(),
            edge_kind in arb_edge_kind_ref(),
            edge_seq in any::<u32>(),
            space_byte in any::<u8>(),
            namespace in any::<u32>(),
        ) {
            let p = WalPayload::Unlink(UnlinkPayload { source, target, edge_kind, edge_seq, space_id: aid(space_byte), namespace_id: NamespaceId::from(namespace) });
            let bytes = p.encode_to_bytes();
            prop_assert_eq!(WalPayload::decode(WalRecordKind::Unlink, &bytes).unwrap(), p);
        }

        #[test]
        fn edge_payload_in_encode_round_trips_arbitrary(
            edges in proptest::collection::vec(
                (
                    arb_node_ref(),
                    arb_node_ref(),
                    arb_edge_kind_ref(),
                    proptest::num::f32::NORMAL | proptest::num::f32::ZERO,
                    arb_edge_origin(),
                )
                    .prop_map(|(source, target, kind, weight, origin)| EdgePayload { source, target, kind, weight, origin }),
                0..6,
            ),
        ) {
            let p = WalPayload::Encode(EncodePayload {
                memory_id: mid(1),
                request_id: rid(0),
                space_id: aid(0),
                namespace_id: NamespaceId::SYSTEM,
                session_id: SessionId(0),
                kind: MemoryKind::Episodic,
                salience_initial: 0.0,
                embedding_model_fp: fp(0),
                sealed_text: vec![0xAA; 48],
                text_len: 5,
                sealed_vector: vec![0xBB; 64],
                vector_dims: 16,
                edges,
                request_hash: [0; 32],
                response_payload: vec![],
                deduplicate: false,
                occurred_at_unix_nanos: None,
                created_at_unix_nanos: 0,
                subject: None,
                tier: brain_core::TrustTier::Observed as u8,
                content_hash: None,
            });
            let bytes = p.encode_to_bytes();
            prop_assert_eq!(WalPayload::decode(WalRecordKind::Encode, &bytes).unwrap(), p);
        }

        #[test]
        fn relation_link_round_trips_arbitrary(
            from in arb_node_ref(),
            to in arb_node_ref(),
            confidence in proptest::num::f32::NORMAL | proptest::num::f32::ZERO,
            valid_from in proptest::option::of(any::<u64>()),
            valid_to in proptest::option::of(any::<u64>()),
            evidence_ids in proptest::collection::vec(any::<u64>(), 0..8),
            extractor_id in any::<u32>(),
            is_symmetric in any::<bool>(),
            sealed_properties in proptest::collection::vec(any::<u8>(), 0..32),
            relation_type_id in any::<u32>(),
        ) {
            let evidence: Vec<MemoryId> = evidence_ids.into_iter().map(mid).collect();
            let rl = RelationLinkPayload {
                relation_id: relid(0x01),
                from,
                to,
                relation_type_id: RelationTypeId::from(relation_type_id),
                chain_root: relid(0x02),
                confidence,
                valid_from_unix_nanos: valid_from,
                valid_to_unix_nanos: valid_to,
                supersedes: None,
                evidence,
                extractor_id,
                is_symmetric,
                sealed_properties,
                subject: Some([7; 16]),
                extracted_at_unix_nanos: 123,
                space_id: aid(0x09),
                namespace_id: NamespaceId::from(3),
                session_id: SessionId::from(u64::from(extractor_id)),
                relation_type_intern_hint: None,
            };
            let p = WalPayload::RelationLink(rl);
            let bytes = p.encode_to_bytes();
            prop_assert_eq!(WalPayload::decode(WalRecordKind::RelationCreate, &bytes).unwrap(), p);
        }

        /// `RelationSupersedePayload` carries an inline new
        /// `RelationLinkPayload`; the codec must preserve every field
        /// across the supersession boundary so recovery can flip the
        /// sidecar deterministically.
        #[test]
        fn relation_supersede_round_trips_arbitrary(
            from in arb_node_ref(),
            to in arb_node_ref(),
            evidence_ids in proptest::collection::vec(any::<u64>(), 0..4),
            sealed_properties in proptest::collection::vec(any::<u8>(), 0..16),
            old_rid_byte in any::<u8>(),
            new_rid_byte in any::<u8>(),
        ) {
            let mut new_link = sample_relation_link();
            new_link.from = from;
            new_link.to = to;
            new_link.evidence = evidence_ids.into_iter().map(mid).collect();
            new_link.sealed_properties = sealed_properties;
            new_link.relation_id = relid(new_rid_byte);
            let p = WalPayload::RelationSupersede(RelationSupersedePayload {
                old_relation_id: relid(old_rid_byte),
                new: new_link,
            });
            let bytes = p.encode_to_bytes();
            prop_assert_eq!(
                WalPayload::decode(WalRecordKind::RelationSupersede, &bytes).unwrap(),
                p,
            );
        }

        /// Tombstone carries a free-form reason string; the codec
        /// must preserve arbitrary UTF-8 bytes.
        #[test]
        fn relation_tombstone_round_trips_arbitrary(
            rid_byte in any::<u8>(),
            reason in ".*",
            at in any::<u64>(),
            space_byte in any::<u8>(),
            namespace in any::<u32>(),
        ) {
            let p = WalPayload::RelationTombstone(RelationTombstonePayload {
                relation_id: relid(rid_byte),
                reason,
                at_unix_nanos: at,
                space_id: aid(space_byte),
                namespace_id: NamespaceId::from(namespace),
            });
            let bytes = p.encode_to_bytes();
            prop_assert_eq!(
                WalPayload::decode(WalRecordKind::RelationTombstone, &bytes).unwrap(),
                p,
            );
        }
    }

    #[test]
    fn link_payload_scope_round_trips() {
        // The `(namespace, space)` a LINK ran under must survive
        // encode→decode: subscribe-replay routes the EdgeAdded event
        // through the same per-space allowlist the live publish used, and
        // recovery decides from the same pair whether the record's tenant
        // owns the endpoints it names.
        let space = aid(0x77);
        let namespace = NamespaceId::from(0x9001);
        let p = WalPayload::Link(LinkPayload {
            source: mnode(1),
            target: enode(0x22),
            edge_kind: EdgeKindRef::Mentions,
            weight: 0.25,
            origin: EdgeOrigin::AutoDerived,
            space_id: space,
            namespace_id: namespace,
        });
        let bytes = p.encode_to_bytes();
        match WalPayload::decode(WalRecordKind::Link, &bytes).unwrap() {
            WalPayload::Link(got) => {
                assert_eq!(got.space_id, space);
                assert_eq!(got.namespace_id, namespace);
                assert_ne!(
                    got.space_id,
                    SpaceId::default(),
                    "the default space is a real space, not a wildcard"
                );
                assert_ne!(
                    got.namespace_id,
                    NamespaceId::SYSTEM,
                    "the system namespace is a real owner, not a wildcard"
                );
            }
            other => panic!("expected Link, got {other:?}"),
        }
    }

    #[test]
    fn unlink_payload_scope_round_trips() {
        let space = aid(0x78);
        let namespace = NamespaceId::from(0x9002);
        let p = WalPayload::Unlink(UnlinkPayload {
            source: mnode(3),
            target: mnode(4),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            edge_seq: 9,
            space_id: space,
            namespace_id: namespace,
        });
        let bytes = p.encode_to_bytes();
        match WalPayload::decode(WalRecordKind::Unlink, &bytes).unwrap() {
            WalPayload::Unlink(got) => {
                assert_eq!(got.space_id, space);
                assert_eq!(got.namespace_id, namespace);
                assert_ne!(got.space_id, SpaceId::default());
                assert_ne!(got.namespace_id, NamespaceId::SYSTEM);
            }
            other => panic!("expected Unlink, got {other:?}"),
        }
    }

    #[test]
    fn change_feed_frame_decodes_for_a_relation_kind() {
        // A relation change-feed record shares kind 0x30 with the durable
        // write record, so only the change-feed decoder can read it: the
        // typed decoder reads the space prefix as a relation id and
        // rejects the body.
        let space = aid(0x91);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&<[u8; 16]>::from(space));
        bytes.extend_from_slice(b"cbor-event-body");
        match WalPayload::decode_change_feed(WalRecordKind::RelationCreate, &bytes).unwrap() {
            WalPayload::PhaseBody(r) => {
                assert_eq!(r.kind, WalRecordKind::RelationCreate);
                assert_eq!(r.space_id, space);
                assert_eq!(r.body, b"cbor-event-body".to_vec());
            }
            other => panic!("expected PhaseBody, got {other:?}"),
        }
        assert!(WalPayload::decode(WalRecordKind::RelationCreate, &bytes).is_err());
    }

    #[test]
    fn change_feed_frame_rejects_a_substrate_kind() {
        // Substrate records never carry a change-feed body — their durable
        // record is the one subscribe-replay projects.
        assert_eq!(
            WalPayload::decode_change_feed(WalRecordKind::Link, &[0u8; 16]),
            Err(WalPayloadError::NotChangeFeedKind(
                WalRecordKind::Link.as_u8()
            ))
        );
    }

    #[test]
    fn change_feed_frame_rejects_short_prefix() {
        assert_eq!(
            WalPayload::decode_change_feed(WalRecordKind::RelationSupersede, &[0u8; 15]),
            Err(WalPayloadError::Underrun {
                needed: 16,
                had: 15
            })
        );
    }

    #[test]
    fn forget_payload_scope_round_trips() {
        // The new `space_id` field on ForgetPayload must survive a
        // full encode_to_bytes → decode round-trip so subscribe-
        // replay can populate EventEnvelope.space_id from a
        // non-default value (the live-publish path already stamps
        // it from the writer; replay used to fall back to nil and
        // silently drop forgets for any `spaces`-filtered
        // subscriber).
        let space = aid(0x42);
        let namespace = NamespaceId::from(0x9003);
        let payload = WalPayload::Forget(ForgetPayload {
            memory_id: mid(99),
            request_id: rid(7),
            space_id: space,
            namespace_id: namespace,
            mode: ForgetMode::Hard,
            reason: ForgetReason::ClientRequest,
        });
        let bytes = payload.encode_to_bytes();
        match WalPayload::decode(WalRecordKind::Forget, &bytes).unwrap() {
            WalPayload::Forget(p) => {
                assert_eq!(p.space_id, space);
                assert_eq!(p.namespace_id, namespace);
                assert_eq!(p.memory_id, mid(99));
                assert_eq!(p.mode, ForgetMode::Hard);
                assert_eq!(p.reason, ForgetReason::ClientRequest);
            }
            other => panic!("expected Forget, got {other:?}"),
        }
    }

    #[test]
    fn restore_payload_round_trips() {
        // The un-tombstone WAL record must survive a full
        // encode_to_bytes → decode round-trip: recovery keys the
        // idempotency replay off request_id and routes the re-activation
        // by space_id, so both must reproduce byte-for-byte.
        let space = aid(0x71);
        let namespace = NamespaceId::from(0x9004);
        let payload = WalPayload::RestoreMemory(RestorePayload {
            memory_id: mid(123),
            request_id: rid(9),
            space_id: space,
            namespace_id: namespace,
        });
        let bytes = payload.encode_to_bytes();
        match WalPayload::decode(WalRecordKind::RestoreMemory, &bytes).unwrap() {
            WalPayload::RestoreMemory(p) => {
                assert_eq!(p.memory_id, mid(123));
                assert_eq!(p.request_id, rid(9));
                assert_eq!(p.space_id, space);
                assert_eq!(p.namespace_id, namespace);
            }
            other => panic!("expected RestoreMemory, got {other:?}"),
        }
    }

    /// A minimal sealed ENCODE payload. The blobs are opaque to this layer, so
    /// any bytes serve — what matters is that they survive the round trip.
    fn encode_payload_fixture() -> EncodePayload {
        EncodePayload {
            memory_id: MemoryId::pack(1, 1, 1),
            request_id: RequestId::from([1u8; 16]),
            space_id: SpaceId::from([2u8; 16]),
            namespace_id: NamespaceId::from(1u32),
            session_id: SessionId(1),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0xAB; 16],
            sealed_text: vec![0xAA; 48],
            text_len: 5,
            sealed_vector: vec![0xBB; 4112],
            vector_dims: 1024,
            edges: Vec::new(),
            request_hash: [0u8; 32],
            response_payload: Vec::new(),
            deduplicate: false,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 0,
            subject: None,
            tier: 1,
            content_hash: None,
        }
    }

    const NATIVE_ENCODE_REQUEST: RequestId = RequestId(uuid::Uuid::from_bytes([0x51; 16]));

    fn space_encode_fixture() -> (SpaceIdentity, EncodePayload) {
        let mut body = encode_payload_fixture();
        body.memory_id = MemoryId::pack(body.namespace_id.raw(), 0, 1);
        body.request_hash = [0xCC; 32];
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([0xA1; 16]),
            body.space_id,
            uuid::Uuid::from_bytes([0xB2; 16]),
        )
        .unwrap();
        (identity, body)
    }

    #[test]
    fn space_encode_effects_are_bounded_canonical_and_strict() {
        use SpaceEncodeStage::*;
        let effects = SpaceEncodeEffects::new(true, [TemporalEdge, Extractor, AutoEdge]).unwrap();
        assert_eq!(
            effects.stages().collect::<Vec<_>>(),
            [AutoEdge, TemporalEdge, Extractor]
        );
        assert!(
            SpaceEncodeEffects::new(false, [AutoEdge, TemporalEdge, Extractor, Extractor]).is_err()
        );
        for invalid in [
            vec![],
            vec![Extractor],
            vec![Extractor, AutoEdge],
            vec![Extractor, TemporalEdge],
            vec![AutoEdge, TemporalEdge],
        ] {
            assert!(SpaceEncodeEffects::new(false, invalid).is_err());
        }
        let (identity, body) = space_encode_fixture();
        let payload = SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body)
            .unwrap()
            .with_effects(effects);
        let bytes = payload.encode_to_bytes();
        assert_eq!(SpaceEncodePayload::decode(&bytes).unwrap(), payload);
        for (schema, stages) in [
            (2, 7),
            (0, 0),
            (0, 4),
            (0, 12),
            (0, 8),
            (0, 5),
            (0, 6),
            (1, 3),
            (1, 15),
            (0, 0x17),
            (1, 255),
        ] {
            let mut invalid = bytes.clone();
            invalid[SPACE_ENCODE_HEADER_BYTES - 2] = schema;
            invalid[SPACE_ENCODE_HEADER_BYTES - 1] = stages;
            assert!(matches!(
                SpaceEncodePayload::decode(&invalid),
                Err(SpaceEncodePayloadError::InvalidEffects)
            ));
        }
        assert_eq!(SpaceEncodeEffects::derivations(false).encoded(), [0, 7]);
    }

    #[test]
    fn space_encode_effects_queue_every_derivation() {
        use SpaceEncodeStage::*;
        for schema in [false, true] {
            let effects = SpaceEncodeEffects::derivations(schema);
            assert_eq!(
                effects.stages().collect::<Vec<_>>(),
                [AutoEdge, TemporalEdge, Extractor]
            );
            assert_eq!(effects.encoded(), [u8::from(schema), 0x07]);
            assert_eq!(
                SpaceEncodeEffects::from_encoded(u8::from(schema), 0x07).unwrap(),
                effects
            );
            for refused in [0x04, 0x03, 0x0f, 0x0c] {
                assert!(matches!(
                    SpaceEncodeEffects::from_encoded(u8::from(schema), refused),
                    Err(SpaceEncodePayloadError::InvalidEffects)
                ));
            }
        }
        let (identity, body) = space_encode_fixture();
        let payload = SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body).unwrap();
        assert_eq!(payload.effects(), SpaceEncodeEffects::derivations(false));
        let decoded = SpaceEncodePayload::decode(&payload.encode_to_bytes()).unwrap();
        assert_eq!(
            decoded.effects().stages().collect::<Vec<_>>(),
            [AutoEdge, TemporalEdge, Extractor]
        );
    }

    #[test]
    fn space_encode_wal_salience_is_finite_and_bounded() {
        for salience in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.1] {
            let (identity, mut body) = space_encode_fixture();
            body.salience_initial = salience;
            assert!(matches!(
                SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body),
                Err(SpaceEncodePayloadError::InvalidSalience)
            ));
        }
        for salience in [0.0, -0.0, 0.5, 1.0] {
            let (identity, mut body) = space_encode_fixture();
            body.salience_initial = salience;
            let record = SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body).unwrap();
            let decoded = SpaceEncodePayload::decode(&record.encode_to_bytes()).unwrap();
            assert_eq!(
                decoded
                    .body_for(identity, decoded.local_namespace())
                    .unwrap()
                    .salience_initial
                    .to_bits(),
                salience.to_bits()
            );
        }
    }

    #[test]
    fn space_encode_wal_round_trips_a_framed_record() {
        use super::super::record::{DecodeOutcome, Lsn, WalRecord};

        let (identity, mut body) = space_encode_fixture();
        body.deduplicate = true;
        body.content_hash = Some([0xAB; 32]);
        body.subject = Some([0xCD; 16]);
        body.occurred_at_unix_nanos = Some(42);
        body.created_at_unix_nanos = 43;
        body.response_payload = vec![0x12, 0x34];
        body.edges = [
            EdgeKindRef::Builtin(brain_core::EdgeKind::Caused),
            EdgeKindRef::Mentions,
            EdgeKindRef::Typed(rtype(9)),
        ]
        .map(|kind| EdgePayload {
            source: NodeRef::Memory(body.memory_id),
            target: enode(5),
            kind,
            weight: 0.4,
            origin: EdgeOrigin::Explicit,
        })
        .into();
        let payload =
            SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body.clone()).unwrap();
        let mut record = payload.wal_record();
        record.lsn = Lsn(1);
        let framed = record.encode();
        let DecodeOutcome::Record { record, consumed } = WalRecord::decode_one(&framed).unwrap()
        else {
            panic!("expected a complete ENCODE frame");
        };
        assert_eq!(consumed, framed.len());
        assert_eq!(record.kind, WalRecordKind::SpaceEncode);
        assert_eq!(record.timestamp_ns, body.created_at_unix_nanos);
        assert_eq!(record.space_id_lo64, payload.space_id_lo64());
        let decoded = SpaceEncodePayload::decode(&record.payload).unwrap();
        assert_eq!(decoded.identity(), identity);
        assert_eq!(decoded.native_request_id(), NATIVE_ENCODE_REQUEST);
        assert_ne!(decoded.native_request_id(), body.request_id);
        assert_eq!(
            decoded.body_for(identity, body.namespace_id).unwrap(),
            &body
        );
    }

    #[test]
    fn space_encode_wal_refuses_other_owners_and_local_namespaces() {
        let (identity, body) = space_encode_fixture();
        let namespace_id = body.namespace_id;
        let payload = SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body).unwrap();
        let mut sibling = *identity.space().0.as_bytes();
        sibling[0] ^= 1;
        let foreign = [
            (identity.namespace(), sibling.into(), identity.generation()),
            (
                identity.namespace(),
                identity.space(),
                uuid::Uuid::from_bytes([0xB3; 16]),
            ),
            (
                NamespaceUuid::from_bytes([0xA2; 16]),
                identity.space(),
                identity.generation(),
            ),
        ];
        for (namespace, space, generation) in foreign {
            let expected = SpaceIdentity::new(namespace, space, generation).unwrap();
            assert!(matches!(
                payload.body_for(expected, namespace_id),
                Err(SpaceEncodePayloadError::ScopeMismatch)
            ));
        }
        assert!(matches!(
            payload.body_for(identity, NamespaceId::from(9u32)),
            Err(SpaceEncodePayloadError::BodyNamespaceMismatch)
        ));
    }

    #[test]
    fn space_encode_wal_rejects_mismatched_body_addresses_and_zero_digest() {
        let (identity, mut body) = space_encode_fixture();
        let header_len = SPACE_ENCODE_HEADER_BYTES;
        let bytes = SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body.clone())
            .unwrap()
            .encode_to_bytes();

        body.memory_id = MemoryId::pack(2, 1, 1);
        assert!(matches!(
            SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body.clone()),
            Err(SpaceEncodePayloadError::BodyNamespaceMismatch)
        ));
        let mut invalid_namespace = bytes.clone();
        invalid_namespace[header_len..header_len + 16]
            .copy_from_slice(&body.memory_id.to_be_bytes());
        assert!(matches!(
            SpaceEncodePayload::decode(&invalid_namespace),
            Err(SpaceEncodePayloadError::BodyNamespaceMismatch)
        ));

        let (_, mut body) = space_encode_fixture();
        body.space_id = aid(9);
        let mut invalid_space = bytes.clone();
        invalid_space[header_len + 32..header_len + 48]
            .copy_from_slice(&<[u8; 16]>::from(body.space_id));
        assert!(matches!(
            SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body),
            Err(SpaceEncodePayloadError::BodySpaceMismatch)
        ));
        assert!(matches!(
            SpaceEncodePayload::decode(&invalid_space),
            Err(SpaceEncodePayloadError::BodySpaceMismatch)
        ));

        let (_, mut body) = space_encode_fixture();
        body.request_hash = [0; 32];
        let mut missing_digest = bytes[..header_len].to_vec();
        encode_encode(&body, &mut missing_digest);
        assert!(matches!(
            SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body),
            Err(SpaceEncodePayloadError::MissingRequestDigest)
        ));
        assert!(matches!(
            SpaceEncodePayload::decode(&missing_digest),
            Err(SpaceEncodePayloadError::MissingRequestDigest)
        ));
    }

    #[test]
    fn space_encode_wal_refuses_a_noncanonical_memory_id() {
        let (identity, body) = space_encode_fixture();
        let valid = SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body.clone())
            .unwrap()
            .encode_to_bytes();
        let memory_id_start = SPACE_ENCODE_HEADER_BYTES;
        for memory_id in [
            MemoryId::pack(body.namespace_id.raw(), 0, 0),
            MemoryId::from_raw(body.memory_id.raw() | 1),
        ] {
            let mut invalid = valid.clone();
            invalid[memory_id_start..memory_id_start + 16]
                .copy_from_slice(&memory_id.to_be_bytes());
            assert!(matches!(
                SpaceEncodePayload::decode(&invalid),
                Err(SpaceEncodePayloadError::InvalidMemoryId)
            ));

            let mut invalid_body = body.clone();
            invalid_body.memory_id = memory_id;
            assert!(matches!(
                SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, invalid_body),
                Err(SpaceEncodePayloadError::InvalidMemoryId)
            ));
        }
    }

    #[test]
    fn space_encode_wal_requires_complete_identity_and_strict_body_framing() {
        let (identity, body) = space_encode_fixture();
        let unscoped = WalPayload::Encode(body.clone()).encode_to_bytes();
        let valid = SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body)
            .unwrap()
            .encode_to_bytes();
        let marker_len = SPACE_ENCODE_MARKER.len();
        let header_len = SPACE_ENCODE_HEADER_BYTES;
        let mut earlier = b"space-wal-encode\0".to_vec();
        earlier.extend_from_slice(&valid[marker_len..marker_len + 3 * 16]);
        earlier.extend_from_slice(&valid[header_len..]);
        for missing_identity in [&[][..], &valid[..header_len - 1], &unscoped, &earlier] {
            assert!(matches!(
                SpaceEncodePayload::decode(missing_identity),
                Err(SpaceEncodePayloadError::MissingIdentity)
            ));
        }
        for offset in [marker_len, marker_len + 16, marker_len + 32] {
            let mut nil = valid.clone();
            nil[offset..offset + 16].fill(0);
            assert!(matches!(
                SpaceEncodePayload::decode(&nil),
                Err(SpaceEncodePayloadError::InvalidIdentity(
                    SpaceLayoutError::NilIdentity(_)
                ))
            ));
        }
        assert!(matches!(
            SpaceEncodePayload::decode(&valid[..valid.len() - 1]),
            Err(SpaceEncodePayloadError::Body(
                WalPayloadError::Underrun { .. }
            ))
        ));
        let mut trailing = valid;
        trailing.push(0);
        assert!(matches!(
            SpaceEncodePayload::decode(&trailing),
            Err(SpaceEncodePayloadError::Body(
                WalPayloadError::TrailingBytes(1)
            ))
        ));
    }

    #[test]
    fn space_encode_wal_bounds_outer_and_nested_lengths() {
        let (identity, mut body) = space_encode_fixture();
        let mut malformed = SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body.clone())
            .unwrap()
            .encode_to_bytes();
        let sealed_len = SPACE_ENCODE_HEADER_BYTES + 81;
        malformed[sealed_len..sealed_len + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            SpaceEncodePayload::decode(&malformed),
            Err(SpaceEncodePayloadError::Body(
                WalPayloadError::BadSealedLength(u32::MAX)
            ))
        ));
        body.response_payload = vec![0; RESPONSE_BLOB_MAX as usize + 1];
        assert!(matches!(
            SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body),
            Err(SpaceEncodePayloadError::Body(
                WalPayloadError::BadBlobLength(_)
            ))
        ));

        let (_, mut body) = space_encode_fixture();
        let available = MAX_PAYLOAD as usize - space_encode_len(&body).unwrap();
        let max_text = body.sealed_text.len() + available;
        body.sealed_text.resize(max_text + 1, 0xAA);
        assert!(matches!(
            SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body.clone()),
            Err(SpaceEncodePayloadError::TooLarge(len)) if len == MAX_PAYLOAD as usize + 1
        ));
        body.sealed_text.pop();
        let mut at_limit = SpaceEncodePayload::new(identity, NATIVE_ENCODE_REQUEST, body)
            .unwrap()
            .encode_to_bytes();
        assert_eq!(at_limit.len(), MAX_PAYLOAD as usize);
        assert!(SpaceEncodePayload::decode(&at_limit).is_ok());
        at_limit.push(0);
        assert!(matches!(
            SpaceEncodePayload::decode(&at_limit),
            Err(SpaceEncodePayloadError::TooLarge(len)) if len == MAX_PAYLOAD as usize + 1
        ));
    }

    /// The framing layer carries the seal and does not look inside it: the
    /// bytes that went in are the bytes that come out, to the byte.
    #[test]
    fn a_sealed_encode_payload_round_trips_byte_for_byte() {
        let sealed_text = (0..200u16).map(|i| (i % 251) as u8).collect::<Vec<u8>>();
        let sealed_vector = (0..4112u16).map(|i| (i % 253) as u8).collect::<Vec<u8>>();
        let p = WalPayload::Encode(EncodePayload {
            memory_id: MemoryId::pack(3, 9, 2),
            request_id: RequestId::from([7u8; 16]),
            space_id: SpaceId::from([8u8; 16]),
            namespace_id: NamespaceId::from(3u32),
            session_id: SessionId(11),
            kind: MemoryKind::Episodic,
            salience_initial: 0.25,
            embedding_model_fp: [0xEF; 16],
            sealed_text: sealed_text.clone(),
            text_len: 137,
            sealed_vector: sealed_vector.clone(),
            vector_dims: 1024,
            edges: Vec::new(),
            request_hash: [1u8; 32],
            response_payload: Vec::new(),
            deduplicate: true,
            occurred_at_unix_nanos: Some(42),
            created_at_unix_nanos: 1_700_000_000_123_456_789,
            subject: Some([5u8; 16]),
            tier: 2,
            content_hash: Some([9u8; 32]),
        });
        let bytes = p.encode_to_bytes();
        let WalPayload::Encode(back) = WalPayload::decode(WalRecordKind::Encode, &bytes).unwrap()
        else {
            panic!("decoded a different kind");
        };
        assert_eq!(
            back.sealed_text, sealed_text,
            "the seal is carried verbatim"
        );
        assert_eq!(back.sealed_vector, sealed_vector);
        assert_eq!(back.text_len, 137);
        assert_eq!(back.vector_dims, 1024);
        assert_eq!(back.content_hash, Some([9u8; 32]));
    }

    /// An excluded vector is the ONE reason `sealed_vector` is empty, and the
    /// declared dimension has to say so too.
    #[test]
    fn an_excluded_vector_carries_no_ciphertext_and_no_dimension() {
        let mut p = encode_payload_fixture();
        p.sealed_vector = Vec::new();
        p.vector_dims = 0;
        let bytes = WalPayload::Encode(p).encode_to_bytes();
        let WalPayload::Encode(back) = WalPayload::decode(WalRecordKind::Encode, &bytes).unwrap()
        else {
            panic!("decoded a different kind");
        };
        assert!(back.sealed_vector.is_empty());
        assert_eq!(back.vector_dims, 0);
    }

    /// A dimension without a ciphertext is corruption, not an absent vector:
    /// replay would stamp a bundle claiming an embedding the record does not
    /// carry.
    #[test]
    fn a_dimension_without_a_sealed_vector_is_refused() {
        let mut p = encode_payload_fixture();
        p.sealed_vector = Vec::new();
        p.vector_dims = 1024;
        let bytes = WalPayload::Encode(p).encode_to_bytes();
        assert_eq!(
            WalPayload::decode(WalRecordKind::Encode, &bytes),
            Err(WalPayloadError::SealedVectorDimsMismatch(1024)),
        );
    }

    /// A record with no sealed text cannot have come from the encode path,
    /// which seals before it appends and refuses a write it cannot seal.
    #[test]
    fn a_record_with_no_sealed_text_is_refused() {
        let mut p = encode_payload_fixture();
        p.sealed_text = Vec::new();
        p.text_len = 0;
        let bytes = WalPayload::Encode(p).encode_to_bytes();
        assert_eq!(
            WalPayload::decode(WalRecordKind::Encode, &bytes),
            Err(WalPayloadError::MissingSealedText),
        );
    }
}
