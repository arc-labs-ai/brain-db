use std::collections::HashSet;

use brain_core::{MemoryId, NamespaceId, NodeRef, RequestId, SessionId, SpaceId, TxnId};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity};

use super::super::kinds::WalRecordKind;
use super::super::record::{Lsn, WalRecord, MAX_PAYLOAD};
use super::schema_page::{decode_schema_page, encode_schema_page, SchemaPage, SchemaPageError};
use super::{
    decode_forget, decode_restore, encode_forget, encode_restore, ForgetMode, ForgetPayload,
    LinkPayload, Reader, RestorePayload, SpaceEncodePayload, UnlinkPayload, WalPayload,
};

const MARKER: &[u8] = b"space-native-transaction\0";
const SCHEMA: u8 = 6;
const MEMBER_HEADER_BYTES: usize = 1 + 16 + 32 + 8 + 4;
pub const SESSION_TITLE_MAX_BYTES: usize = 256;
pub const MAX_SPACE_TRANSACTION_OPS: usize = 1_000;
pub const MAX_BACKFILL_EXTRACTORS: usize = 64;

/// Ordered payload carried by one exact-space transaction member.
#[derive(Debug, PartialEq)]
pub enum SpaceTransactionOperationPayload {
    /// The same checked ENCODE body used for standalone writes, including the source seal.
    Encode(Box<SpaceEncodePayload>),
    Forget(ForgetPayload),
    Link(LinkPayload),
    Unlink(UnlinkPayload),
    /// Reverses a soft FORGET of one memory of this space.
    Restore(RestorePayload),
    Reclaim(SpaceReclaim),
    /// Puts the selected memories of this space back on its derivation queue.
    Requeue(DerivationRequeuePayload),
    /// Advances the active rebuild cursor and queues the page's sealed selection.
    SchemaPage(SchemaPage),
    /// Visits one memory of this space for the listed extractors; a live visit also queues them.
    Backfill(BackfillPayload),
    /// Forgets the listed memories of one session of this space, each as a
    /// FORGET in `mode`. The owner selects `memories` when it stages the
    /// record, so a replay forgets exactly the same set. The apply forgets a
    /// listed memory only while it is active and still belongs to
    /// `session_id` in this space; any other listed memory is left as it is.
    /// A session FORGET never names no session, and lists between 1
    /// and [`MAX_SPACE_TRANSACTION_OPS`] memories of its namespace in strictly
    /// ascending order.
    ForgetSession {
        namespace_id: NamespaceId,
        space_id: SpaceId,
        session_id: SessionId,
        mode: ForgetMode,
        memories: Vec<MemoryId>,
    },
    CreateSession {
        namespace_id: NamespaceId,
        space_id: SpaceId,
        session_id: SessionId,
        title: Option<String>,
    },
    DeleteSession {
        namespace_id: NamespaceId,
        space_id: SpaceId,
        session_id: SessionId,
        state: SessionDeleteState,
    },
}

/// A durable decision to retire one exact tombstone in a space.
#[derive(Debug, PartialEq, Eq)]
pub struct SpaceReclaim {
    space_id: SpaceId,
    tombstoned_at_unix_nanos: u64,
    retirement: super::ReclaimPayload,
}

impl SpaceReclaim {
    #[must_use]
    pub fn tombstoned_at_unix_nanos(&self) -> u64 {
        self.tombstoned_at_unix_nanos
    }

    #[must_use]
    pub fn retirement(&self) -> &super::ReclaimPayload {
        &self.retirement
    }
}

/// Durable outcome or continuation of one request to delete a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionDeleteState {
    Absent,
    Draining { incarnation: TxnId, forgotten: u64 },
    Removed { forgotten: u64 },
}

fn decode_delete_session(
    bytes: &[u8],
) -> Result<SpaceTransactionOperationPayload, SpaceTransactionPayloadError> {
    let truncated = |_| SpaceTransactionPayloadError::Truncated;
    let mut reader = Reader::new(bytes);
    let namespace_id = NamespaceId::from(reader.u32_le().map_err(truncated)?);
    let space_id = SpaceId::from(reader.array16().map_err(truncated)?);
    let session_id = SessionId(reader.u64_le().map_err(truncated)?);
    let state = match reader.u8().map_err(truncated)? {
        0 => SessionDeleteState::Absent,
        1 => SessionDeleteState::Draining {
            incarnation: TxnId(Uuid::from_bytes(reader.array16().map_err(truncated)?)),
            forgotten: reader.u64_le().map_err(truncated)?,
        },
        2 => SessionDeleteState::Removed {
            forgotten: reader.u64_le().map_err(truncated)?,
        },
        _ => {
            return Err(SpaceTransactionPayloadError::Invalid(
                "invalid session DELETE state",
            ))
        }
    };
    if !reader.is_at_end() {
        return Err(SpaceTransactionPayloadError::Invalid(
            "trailing session DELETE bytes",
        ));
    }
    Ok(SpaceTransactionOperationPayload::DeleteSession {
        namespace_id,
        space_id,
        session_id,
        state,
    })
}

fn decode_create_session(
    bytes: &[u8],
) -> Result<SpaceTransactionOperationPayload, SpaceTransactionPayloadError> {
    let truncated = |_| SpaceTransactionPayloadError::Truncated;
    let mut reader = Reader::new(bytes);
    let namespace_id = NamespaceId::from(reader.u32_le().map_err(truncated)?);
    let space_id = SpaceId::from(reader.array16().map_err(truncated)?);
    let session_id = SessionId(reader.u64_le().map_err(truncated)?);
    let title = match reader.u8().map_err(truncated)? {
        0 => None,
        1 => {
            let len = usize::from(reader.u16_le().map_err(truncated)?);
            if len > SESSION_TITLE_MAX_BYTES {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "session title exceeds byte limit",
                ));
            }
            let title = std::str::from_utf8(reader.take(len).map_err(truncated)?)
                .map_err(|_| SpaceTransactionPayloadError::Invalid("session title is not UTF-8"))?;
            Some(title.to_owned())
        }
        _ => {
            return Err(SpaceTransactionPayloadError::Invalid(
                "invalid session title marker",
            ))
        }
    };
    if !reader.is_at_end() {
        return Err(SpaceTransactionPayloadError::Invalid(
            "trailing session CREATE bytes",
        ));
    }
    Ok(SpaceTransactionOperationPayload::CreateSession {
        namespace_id,
        space_id,
        session_id,
        title,
    })
}

/// Encoded length of a session FORGET member's nested bytes before its
/// memory ids.
const FORGET_SESSION_HEADER_LEN: usize = 4 + 16 + 8 + 1 + 2;

fn encode_forget_session(
    namespace_id: NamespaceId,
    space_id: SpaceId,
    session_id: SessionId,
    mode: ForgetMode,
    memories: &[MemoryId],
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(FORGET_SESSION_HEADER_LEN + 16 * memories.len());
    bytes.extend_from_slice(&namespace_id.raw().to_le_bytes());
    bytes.extend_from_slice(&<[u8; 16]>::from(space_id));
    bytes.extend_from_slice(&session_id.raw().to_le_bytes());
    bytes.push(mode as u8);
    // The constructor bounds the list to MAX_SPACE_TRANSACTION_OPS.
    bytes.extend_from_slice(&(memories.len() as u16).to_le_bytes());
    for memory_id in memories {
        bytes.extend_from_slice(&memory_id.to_be_bytes());
    }
    bytes
}

/// Refuses a session FORGET that names no session, or whose memory
/// list is empty, longer than [`MAX_SPACE_TRANSACTION_OPS`], not strictly
/// ascending, or names a memory of another namespace.
fn validate_forget_session(
    namespace_id: NamespaceId,
    session_id: SessionId,
    memories: &[MemoryId],
) -> Result<(), SpaceTransactionPayloadError> {
    if session_id == SessionId::NONE {
        return Err(SpaceTransactionPayloadError::Invalid(
            "session FORGET names no session",
        ));
    }
    if memories.is_empty() || memories.len() > MAX_SPACE_TRANSACTION_OPS {
        return Err(SpaceTransactionPayloadError::Invalid(
            "session FORGET lists outside 1..=1000 memories",
        ));
    }
    if memories.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(SpaceTransactionPayloadError::Invalid(
            "session FORGET memories are not strictly ascending",
        ));
    }
    if memories
        .iter()
        .any(|memory_id| memory_id.namespace() != namespace_id)
    {
        return Err(SpaceTransactionPayloadError::Invalid(
            "session FORGET memory belongs to another namespace",
        ));
    }
    Ok(())
}

fn decode_forget_session(
    bytes: &[u8],
) -> Result<SpaceTransactionOperationPayload, SpaceTransactionPayloadError> {
    let truncated = |_| SpaceTransactionPayloadError::Truncated;
    let mut reader = Reader::new(bytes);
    let namespace_id = NamespaceId::from(reader.u32_le().map_err(truncated)?);
    let space_id = SpaceId::from(reader.array16().map_err(truncated)?);
    let session_id = SessionId(reader.u64_le().map_err(truncated)?);
    let mode = match reader.u8().map_err(truncated)? {
        0 => ForgetMode::Soft,
        1 => ForgetMode::Hard,
        _ => {
            return Err(SpaceTransactionPayloadError::Invalid(
                "unknown session FORGET mode",
            ))
        }
    };
    let count = usize::from(reader.u16_le().map_err(truncated)?);
    if count == 0 || count > MAX_SPACE_TRANSACTION_OPS {
        return Err(SpaceTransactionPayloadError::Invalid(
            "session FORGET lists outside 1..=1000 memories",
        ));
    }
    let mut memories = Vec::with_capacity(count);
    for _ in 0..count {
        memories.push(reader.memory_id().map_err(truncated)?);
    }
    if !reader.is_at_end() {
        return Err(SpaceTransactionPayloadError::Invalid(
            "trailing session FORGET bytes",
        ));
    }
    Ok(SpaceTransactionOperationPayload::ForgetSession {
        namespace_id,
        space_id,
        session_id,
        mode,
        memories,
    })
}

/// Which memories of a space a derivation requeue selects. The apply decides
/// membership against the generation as it stands at the record's LSN, so a
/// replay selects the same memories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivationRequeueSelector {
    /// One memory of the space.
    Memory(MemoryId),
    /// Every memory of the space created at or after this instant.
    CreatedSince { unix_nanos: u64 },
    /// Every memory of the space.
    All,
}

/// Requeue the selected memories of one space for derivation. Only an active
/// memory that has no derivation receipt is queued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DerivationRequeuePayload {
    pub namespace_id: NamespaceId,
    pub space_id: SpaceId,
    pub selector: DerivationRequeueSelector,
}

impl DerivationRequeuePayload {
    const ENCODED_LEN: usize = 4 + 16 + 1 + 16;

    fn encode_to_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::ENCODED_LEN);
        bytes.extend_from_slice(&self.namespace_id.raw().to_le_bytes());
        bytes.extend_from_slice(&<[u8; 16]>::from(self.space_id));
        match self.selector {
            DerivationRequeueSelector::Memory(memory_id) => {
                bytes.push(0);
                bytes.extend_from_slice(&memory_id.to_be_bytes());
            }
            DerivationRequeueSelector::CreatedSince { unix_nanos } => {
                bytes.push(1);
                bytes.extend_from_slice(&unix_nanos.to_le_bytes());
            }
            DerivationRequeueSelector::All => bytes.push(2),
        }
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, SpaceTransactionPayloadError> {
        let truncated = |_| SpaceTransactionPayloadError::Truncated;
        let mut reader = Reader::new(bytes);
        let namespace_id = NamespaceId::from(reader.u32_le().map_err(truncated)?);
        let space_id = SpaceId::from(reader.array16().map_err(truncated)?);
        let selector = match reader.u8().map_err(truncated)? {
            0 => DerivationRequeueSelector::Memory(MemoryId::from_be_bytes(
                reader.array16().map_err(truncated)?,
            )),
            1 => DerivationRequeueSelector::CreatedSince {
                unix_nanos: reader.u64_le().map_err(truncated)?,
            },
            2 => DerivationRequeueSelector::All,
            _ => {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "unknown REQUEUE selector",
                ))
            }
        };
        if !reader.is_at_end() {
            return Err(SpaceTransactionPayloadError::Invalid(
                "trailing REQUEUE bytes",
            ));
        }
        Ok(Self {
            namespace_id,
            space_id,
            selector,
        })
    }
}

/// Whether a backfill visit also queues extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BackfillMode {
    Live = 0,
    DryRun = 1,
}

/// One exact-space memory visit and its requested extractor pairs.
#[derive(Debug, PartialEq, Eq)]
pub struct BackfillPayload {
    namespace_id: NamespaceId,
    space_id: SpaceId,
    memory_id: MemoryId,
    extractor_ids: Vec<u32>,
    mode: BackfillMode,
}

impl BackfillPayload {
    pub fn new(
        namespace_id: NamespaceId,
        space_id: SpaceId,
        memory_id: MemoryId,
        extractor_ids: Vec<u32>,
        mode: BackfillMode,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::validate_count(extractor_ids.len())?;
        if !extractor_ids.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(SpaceTransactionPayloadError::Invalid(
                "BACKFILL extractor IDs must be strictly ascending",
            ));
        }
        Ok(Self {
            namespace_id,
            space_id,
            memory_id,
            extractor_ids,
            mode,
        })
    }

    pub fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    pub fn extractor_ids(&self) -> &[u32] {
        &self.extractor_ids
    }

    pub fn mode(&self) -> BackfillMode {
        self.mode
    }

    fn validate_count(count: usize) -> Result<(), SpaceTransactionPayloadError> {
        if !(1..=MAX_BACKFILL_EXTRACTORS).contains(&count) {
            return Err(SpaceTransactionPayloadError::Invalid(
                "invalid BACKFILL extractor count",
            ));
        }
        Ok(())
    }

    fn encode_to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(38 + self.extractor_ids.len() * 4);
        bytes.extend_from_slice(&self.namespace_id.raw().to_le_bytes());
        bytes.extend_from_slice(&<[u8; 16]>::from(self.space_id));
        bytes.extend_from_slice(&self.memory_id.to_be_bytes());
        bytes.push(self.mode as u8);
        bytes.push(self.extractor_ids.len() as u8);
        for extractor_id in &self.extractor_ids {
            bytes.extend_from_slice(&extractor_id.to_le_bytes());
        }
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, SpaceTransactionPayloadError> {
        let truncated = |_| SpaceTransactionPayloadError::Truncated;
        let mut reader = Reader::new(bytes);
        let namespace_id = NamespaceId::from(reader.u32_le().map_err(truncated)?);
        let space_id = SpaceId::from(reader.array16().map_err(truncated)?);
        let memory_id = MemoryId::from_be_bytes(reader.array16().map_err(truncated)?);
        let mode = match reader.u8().map_err(truncated)? {
            0 => BackfillMode::Live,
            1 => BackfillMode::DryRun,
            _ => {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "unknown BACKFILL mode",
                ))
            }
        };
        let count = usize::from(reader.u8().map_err(truncated)?);
        Self::validate_count(count)?;
        let mut extractor_ids = Vec::with_capacity(count);
        for _ in 0..count {
            extractor_ids.push(reader.u32_le().map_err(truncated)?);
        }
        if !reader.is_at_end() {
            return Err(SpaceTransactionPayloadError::Invalid(
                "trailing BACKFILL bytes",
            ));
        }
        Self::new(namespace_id, space_id, memory_id, extractor_ids, mode)
    }
}

/// One operation and its native idempotency identity within a transaction.
#[derive(Debug, PartialEq)]
pub struct SpaceTransactionOperation {
    request_id: RequestId,
    request_hash: [u8; 32],
    timestamp_ns: u64,
    payload: SpaceTransactionOperationPayload,
    expected_predecessor: Option<MemoryId>,
}

impl SpaceTransactionOperation {
    pub fn encode(payload: SpaceEncodePayload) -> Result<Self, SpaceTransactionPayloadError> {
        Self::encode_replacing(payload, None)
    }

    /// Encode a memory with an optional current predecessor in the same space.
    pub fn encode_replacing(
        payload: SpaceEncodePayload,
        expected_predecessor: Option<MemoryId>,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        let body = payload
            .body_for(payload.identity(), payload.local_namespace())
            .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?;
        if expected_predecessor.is_some_and(|id| {
            id.is_null() || id == body.memory_id || id.namespace() != payload.local_namespace()
        }) {
            return Err(SpaceTransactionPayloadError::Invalid(
                "invalid ENCODE predecessor",
            ));
        }
        let mut member = Self::new(
            payload.native_request_id(),
            body.request_hash,
            body.created_at_unix_nanos,
            SpaceTransactionOperationPayload::Encode(Box::new(payload)),
        )?;
        member.expected_predecessor = expected_predecessor;
        Ok(member)
    }

    #[must_use]
    pub fn expected_predecessor(&self) -> Option<MemoryId> {
        self.expected_predecessor
    }

    pub fn forget(
        payload: ForgetPayload,
        request_hash: [u8; 32],
        timestamp_ns: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            payload.request_id,
            request_hash,
            timestamp_ns,
            SpaceTransactionOperationPayload::Forget(payload),
        )
    }

    pub fn restore(
        payload: RestorePayload,
        request_hash: [u8; 32],
        timestamp_ns: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            payload.request_id,
            request_hash,
            timestamp_ns,
            SpaceTransactionOperationPayload::Restore(payload),
        )
    }

    pub fn reclaim(
        namespace: NamespaceId,
        space_id: SpaceId,
        memory_id: MemoryId,
        tombstoned_at_unix_nanos: u64,
        request_id: RequestId,
        request_hash: [u8; 32],
        decision_at_unix_nanos: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        if memory_id.is_null() || memory_id.namespace() != namespace {
            return Err(SpaceTransactionPayloadError::Invalid(
                "invalid RECLAIM memory namespace",
            ));
        }
        if tombstoned_at_unix_nanos > decision_at_unix_nanos {
            return Err(SpaceTransactionPayloadError::Invalid(
                "RECLAIM tombstone is newer than its decision",
            ));
        }
        let old_version = memory_id.version();
        let new_version =
            old_version
                .checked_add(1)
                .ok_or(SpaceTransactionPayloadError::Invalid(
                    "RECLAIM version overflows",
                ))?;
        Self::new(
            request_id,
            request_hash,
            decision_at_unix_nanos,
            SpaceTransactionOperationPayload::Reclaim(SpaceReclaim {
                space_id,
                tombstoned_at_unix_nanos,
                retirement: super::ReclaimPayload {
                    slot_id: memory_id.slot(),
                    old_version,
                    new_version,
                    memory_id,
                    at_unix_nanos: decision_at_unix_nanos,
                },
            }),
        )
    }

    pub fn requeue(
        payload: DerivationRequeuePayload,
        request_id: RequestId,
        request_hash: [u8; 32],
        timestamp_ns: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            request_id,
            request_hash,
            timestamp_ns,
            SpaceTransactionOperationPayload::Requeue(payload),
        )
    }

    /// A rebuild page uses the request ID of its exact owner, target and expected cursor.
    pub fn schema_page(
        page: SchemaPage,
        timestamp_ns: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        let request_id = page.request_id();
        Self::new(
            request_id,
            schema_page_request_hash(request_id, &encode_schema_page(&page)),
            timestamp_ns,
            SpaceTransactionOperationPayload::SchemaPage(page),
        )
    }

    pub fn backfill(
        payload: BackfillPayload,
        request_id: RequestId,
        request_hash: [u8; 32],
        timestamp_ns: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            request_id,
            request_hash,
            timestamp_ns,
            SpaceTransactionOperationPayload::Backfill(payload),
        )
    }

    pub fn link(
        payload: LinkPayload,
        request_id: RequestId,
        request_hash: [u8; 32],
        timestamp_ns: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            request_id,
            request_hash,
            timestamp_ns,
            SpaceTransactionOperationPayload::Link(payload),
        )
    }

    pub fn unlink(
        payload: UnlinkPayload,
        request_id: RequestId,
        request_hash: [u8; 32],
        timestamp_ns: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            request_id,
            request_hash,
            timestamp_ns,
            SpaceTransactionOperationPayload::Unlink(payload),
        )
    }

    /// A member that forgets the listed `memories` of `session_id` that are
    /// still active in it when the record applies.
    ///
    /// # Errors
    /// Refuses no session, and a memory list that is empty, longer
    /// than [`MAX_SPACE_TRANSACTION_OPS`], not strictly ascending, or names a
    /// memory of another namespace.
    #[allow(clippy::too_many_arguments)]
    pub fn forget_session(
        namespace_id: NamespaceId,
        space_id: SpaceId,
        session_id: SessionId,
        mode: ForgetMode,
        memories: Vec<MemoryId>,
        request_id: RequestId,
        request_hash: [u8; 32],
        timestamp_ns: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            request_id,
            request_hash,
            timestamp_ns,
            SpaceTransactionOperationPayload::ForgetSession {
                namespace_id,
                space_id,
                session_id,
                mode,
                memories,
            },
        )
    }

    /// A member that explicitly provisions or binds a request to a session.
    pub fn create_session(
        namespace_id: NamespaceId,
        space_id: SpaceId,
        session_id: SessionId,
        title: Option<String>,
        request_id: RequestId,
        request_hash: [u8; 32],
        timestamp_ns: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            request_id,
            request_hash,
            timestamp_ns,
            SpaceTransactionOperationPayload::CreateSession {
                namespace_id,
                space_id,
                session_id,
                title,
            },
        )
    }

    /// Bind one request to its committed deletion progress or result.
    pub fn delete_session(
        namespace_id: NamespaceId,
        space_id: SpaceId,
        session_id: SessionId,
        state: SessionDeleteState,
        request_id: RequestId,
        request_hash: [u8; 32],
        at: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            request_id,
            request_hash,
            at,
            SpaceTransactionOperationPayload::DeleteSession {
                namespace_id,
                space_id,
                session_id,
                state,
            },
        )
    }

    fn new(
        request_id: RequestId,
        request_hash: [u8; 32],
        timestamp_ns: u64,
        payload: SpaceTransactionOperationPayload,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        if let SpaceTransactionOperationPayload::ForgetSession {
            namespace_id,
            session_id,
            memories,
            ..
        } = &payload
        {
            validate_forget_session(*namespace_id, *session_id, memories)?;
        }
        if let SpaceTransactionOperationPayload::CreateSession {
            title: Some(title), ..
        } = &payload
        {
            if title.len() > SESSION_TITLE_MAX_BYTES {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "session title exceeds byte limit",
                ));
            }
        }
        if let SpaceTransactionOperationPayload::DeleteSession {
            session_id, state, ..
        } = payload
        {
            if session_id == SessionId::NONE {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "DELETE names no session",
                ));
            }
            if matches!(state, SessionDeleteState::Draining { incarnation, .. } if incarnation.0.is_nil())
            {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "nil session incarnation",
                ));
            }
        }
        if request_hash == [0; 32] {
            return Err(SpaceTransactionPayloadError::Invalid(
                "operation request digest is zero",
            ));
        }
        if timestamp_ns == 0 {
            return Err(SpaceTransactionPayloadError::Invalid(
                "operation timestamp is zero",
            ));
        }
        Ok(Self {
            request_id,
            request_hash,
            timestamp_ns,
            payload,
            expected_predecessor: None,
        })
    }

    #[must_use]
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }

    #[must_use]
    pub fn request_hash(&self) -> [u8; 32] {
        self.request_hash
    }

    /// The owner-assigned operation timestamp. For ENCODE this is the memory's ingestion time.
    #[must_use]
    pub fn timestamp_ns(&self) -> u64 {
        self.timestamp_ns
    }

    #[must_use]
    pub fn payload(&self) -> &SpaceTransactionOperationPayload {
        &self.payload
    }

    fn local_namespace(&self) -> NamespaceId {
        match &self.payload {
            SpaceTransactionOperationPayload::Encode(payload) => payload.local_namespace(),
            SpaceTransactionOperationPayload::Forget(payload) => payload.namespace_id,
            SpaceTransactionOperationPayload::Link(payload) => payload.namespace_id,
            SpaceTransactionOperationPayload::Unlink(payload) => payload.namespace_id,
            SpaceTransactionOperationPayload::Restore(payload) => payload.namespace_id,
            SpaceTransactionOperationPayload::Reclaim(payload) => {
                payload.retirement.memory_id.namespace()
            }
            SpaceTransactionOperationPayload::Requeue(payload) => payload.namespace_id,
            SpaceTransactionOperationPayload::SchemaPage(page) => page.namespace(),
            SpaceTransactionOperationPayload::Backfill(payload) => payload.namespace_id,
            SpaceTransactionOperationPayload::ForgetSession { namespace_id, .. }
            | SpaceTransactionOperationPayload::CreateSession { namespace_id, .. }
            | SpaceTransactionOperationPayload::DeleteSession { namespace_id, .. } => *namespace_id,
        }
    }

    fn space_id(&self) -> SpaceId {
        match &self.payload {
            SpaceTransactionOperationPayload::Encode(payload) => payload.identity().space(),
            SpaceTransactionOperationPayload::Forget(payload) => payload.space_id,
            SpaceTransactionOperationPayload::Link(payload) => payload.space_id,
            SpaceTransactionOperationPayload::Unlink(payload) => payload.space_id,
            SpaceTransactionOperationPayload::Restore(payload) => payload.space_id,
            SpaceTransactionOperationPayload::Reclaim(payload) => payload.space_id,
            SpaceTransactionOperationPayload::Requeue(payload) => payload.space_id,
            SpaceTransactionOperationPayload::SchemaPage(page) => page.identity().space(),
            SpaceTransactionOperationPayload::Backfill(payload) => payload.space_id,
            SpaceTransactionOperationPayload::ForgetSession { space_id, .. }
            | SpaceTransactionOperationPayload::CreateSession { space_id, .. }
            | SpaceTransactionOperationPayload::DeleteSession { space_id, .. } => *space_id,
        }
    }

    fn encode_to_bytes(&self) -> Vec<u8> {
        let (tag, nested) = match &self.payload {
            SpaceTransactionOperationPayload::Encode(payload) => (0, payload.encode_to_bytes()),
            SpaceTransactionOperationPayload::Forget(payload) => {
                let mut bytes = Vec::new();
                encode_forget(payload, &mut bytes);
                (1, bytes)
            }
            SpaceTransactionOperationPayload::Link(payload) => {
                (2, WalPayload::Link(*payload).encode_to_bytes())
            }
            SpaceTransactionOperationPayload::Unlink(payload) => {
                (3, WalPayload::Unlink(*payload).encode_to_bytes())
            }
            SpaceTransactionOperationPayload::Restore(payload) => {
                let mut bytes = Vec::new();
                encode_restore(payload, &mut bytes);
                (4, bytes)
            }
            SpaceTransactionOperationPayload::Reclaim(payload) => {
                let mut bytes = Vec::with_capacity(44);
                bytes.extend_from_slice(&<[u8; 16]>::from(payload.space_id));
                bytes.extend_from_slice(&payload.retirement.memory_id.to_be_bytes());
                bytes.extend_from_slice(&payload.tombstoned_at_unix_nanos.to_le_bytes());
                bytes.extend_from_slice(&payload.retirement.new_version.to_le_bytes());
                (11, bytes)
            }
            SpaceTransactionOperationPayload::Requeue(payload) => (5, payload.encode_to_bytes()),
            SpaceTransactionOperationPayload::SchemaPage(page) => (9, encode_schema_page(page)),
            SpaceTransactionOperationPayload::Backfill(payload) => (10, payload.encode_to_bytes()),
            SpaceTransactionOperationPayload::DeleteSession {
                namespace_id,
                space_id,
                session_id,
                state,
            } => {
                let mut bytes = Vec::with_capacity(53);
                bytes.extend_from_slice(&namespace_id.raw().to_le_bytes());
                bytes.extend_from_slice(&<[u8; 16]>::from(*space_id));
                bytes.extend_from_slice(&session_id.raw().to_le_bytes());
                match state {
                    SessionDeleteState::Absent => bytes.push(0),
                    SessionDeleteState::Draining {
                        incarnation,
                        forgotten,
                    } => {
                        bytes.push(1);
                        bytes.extend_from_slice(incarnation.0.as_bytes());
                        bytes.extend_from_slice(&forgotten.to_le_bytes());
                    }
                    SessionDeleteState::Removed { forgotten } => {
                        bytes.push(2);
                        bytes.extend_from_slice(&forgotten.to_le_bytes());
                    }
                }
                (8, bytes)
            }
            SpaceTransactionOperationPayload::CreateSession {
                namespace_id,
                space_id,
                session_id,
                title,
            } => {
                let mut bytes = Vec::with_capacity(31 + title.as_ref().map_or(0, String::len));
                bytes.extend_from_slice(&namespace_id.raw().to_le_bytes());
                bytes.extend_from_slice(&<[u8; 16]>::from(*space_id));
                bytes.extend_from_slice(&session_id.raw().to_le_bytes());
                bytes.push(u8::from(title.is_some()));
                if let Some(title) = title {
                    bytes.extend_from_slice(&(title.len() as u16).to_le_bytes());
                    bytes.extend_from_slice(title.as_bytes());
                }
                (7, bytes)
            }
            SpaceTransactionOperationPayload::ForgetSession {
                namespace_id,
                space_id,
                session_id,
                mode,
                memories,
            } => (
                6,
                encode_forget_session(*namespace_id, *space_id, *session_id, *mode, memories),
            ),
        };
        let predecessor_bytes =
            usize::from(tag == 0) + 16 * usize::from(self.expected_predecessor.is_some());
        let mut bytes = Vec::with_capacity(MEMBER_HEADER_BYTES + nested.len() + predecessor_bytes);
        bytes.push(tag);
        bytes.extend_from_slice(self.request_id.0.as_bytes());
        bytes.extend_from_slice(&self.request_hash);
        bytes.extend_from_slice(&self.timestamp_ns.to_le_bytes());
        bytes.extend_from_slice(&(nested.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&nested);
        if tag == 0 {
            bytes.push(u8::from(self.expected_predecessor.is_some()));
            if let Some(id) = self.expected_predecessor {
                bytes.extend_from_slice(&id.to_be_bytes());
            }
        }
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, SpaceTransactionPayloadError> {
        let mut reader = Reader::new(bytes);
        let tag = reader
            .u8()
            .map_err(|_| SpaceTransactionPayloadError::Truncated)?;
        let request_id = RequestId(Uuid::from_bytes(
            reader
                .array16()
                .map_err(|_| SpaceTransactionPayloadError::Truncated)?,
        ));
        let request_hash = reader
            .array32()
            .map_err(|_| SpaceTransactionPayloadError::Truncated)?;
        let timestamp_ns = reader
            .u64_le()
            .map_err(|_| SpaceTransactionPayloadError::Truncated)?;
        let nested_len = reader
            .u32_le()
            .map_err(|_| SpaceTransactionPayloadError::Truncated)?
            as usize;
        if nested_len == 0 || nested_len > MAX_PAYLOAD as usize {
            return Err(SpaceTransactionPayloadError::Invalid(
                "invalid nested operation length",
            ));
        }
        let nested = reader
            .take(nested_len)
            .map_err(|_| SpaceTransactionPayloadError::Truncated)?;
        let expected_predecessor = if tag == 0 {
            let truncated = |_| SpaceTransactionPayloadError::Truncated;
            match reader.u8().map_err(truncated)? {
                0 => None,
                1 => Some(MemoryId::from_be_bytes(
                    reader.array16().map_err(truncated)?,
                )),
                _ => {
                    return Err(SpaceTransactionPayloadError::Invalid(
                        "invalid ENCODE predecessor tag",
                    ))
                }
            }
        } else {
            None
        };
        if !reader.is_at_end() {
            return Err(SpaceTransactionPayloadError::Invalid(
                "trailing nested operation bytes",
            ));
        }
        let payload = match tag {
            0 => {
                let payload = SpaceEncodePayload::decode(nested)
                    .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?;
                let body = payload
                    .body_for(payload.identity(), payload.local_namespace())
                    .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?;
                if payload.native_request_id() != request_id
                    || body.request_hash != request_hash
                    || body.created_at_unix_nanos != timestamp_ns
                {
                    return Err(SpaceTransactionPayloadError::Invalid(
                        "ENCODE wrapper differs from its nested request facts",
                    ));
                }
                return Self::encode_replacing(payload, expected_predecessor);
            }
            1 => {
                let mut reader = Reader::new(nested);
                let payload = decode_forget(&mut reader)
                    .and_then(|payload| reader.finish().map(|()| payload))
                    .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?;
                if payload.request_id != request_id {
                    return Err(SpaceTransactionPayloadError::Invalid(
                        "FORGET wrapper differs from its nested request identity",
                    ));
                }
                SpaceTransactionOperationPayload::Forget(payload)
            }
            2 => match WalPayload::decode(WalRecordKind::Link, nested)
                .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?
            {
                WalPayload::Link(payload) => SpaceTransactionOperationPayload::Link(payload),
                _ => return Err(SpaceTransactionPayloadError::Invalid("bad LINK member")),
            },
            3 => match WalPayload::decode(WalRecordKind::Unlink, nested)
                .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?
            {
                WalPayload::Unlink(payload) => SpaceTransactionOperationPayload::Unlink(payload),
                _ => return Err(SpaceTransactionPayloadError::Invalid("bad UNLINK member")),
            },
            4 => {
                let mut reader = Reader::new(nested);
                let payload = decode_restore(&mut reader)
                    .and_then(|payload| reader.finish().map(|()| payload))
                    .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?;
                if payload.request_id != request_id {
                    return Err(SpaceTransactionPayloadError::Invalid(
                        "RESTORE wrapper differs from its nested request identity",
                    ));
                }
                SpaceTransactionOperationPayload::Restore(payload)
            }
            5 => {
                SpaceTransactionOperationPayload::Requeue(DerivationRequeuePayload::decode(nested)?)
            }
            6 => decode_forget_session(nested)?,
            7 => decode_create_session(nested)?,
            8 => decode_delete_session(nested)?,
            9 => {
                let page = decode_schema_page(nested)?;
                if request_id != page.request_id()
                    || request_hash != schema_page_request_hash(request_id, nested)
                {
                    return Err(SpaceTransactionPayloadError::Invalid(
                        "schema page wrapper differs from its nested request facts",
                    ));
                }
                SpaceTransactionOperationPayload::SchemaPage(page)
            }
            10 => SpaceTransactionOperationPayload::Backfill(BackfillPayload::decode(nested)?),
            11 => {
                let mut reader = Reader::new(nested);
                let truncated = |_| SpaceTransactionPayloadError::Truncated;
                let space_id = SpaceId::from(reader.array16().map_err(truncated)?);
                let memory_id = MemoryId::from_be_bytes(reader.array16().map_err(truncated)?);
                let tombstoned_at = reader.u64_le().map_err(truncated)?;
                let version = reader.u32_le().map_err(truncated)?;
                let operation = Self::reclaim(
                    memory_id.namespace(),
                    space_id,
                    memory_id,
                    tombstoned_at,
                    request_id,
                    request_hash,
                    timestamp_ns,
                )?;
                if !reader.is_at_end() || memory_id.version().checked_add(1) != Some(version) {
                    return Err(SpaceTransactionPayloadError::Invalid(
                        "invalid RECLAIM body",
                    ));
                }
                return Ok(operation);
            }
            _ => {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "unknown operation tag",
                ))
            }
        };
        Self::new(request_id, request_hash, timestamp_ns, payload)
    }
}

fn schema_page_request_hash(request_id: RequestId, body: &[u8]) -> [u8; 32] {
    let mut digest = [0; 32];
    digest[..16].copy_from_slice(request_id.0.as_bytes());
    digest[16..].copy_from_slice(Uuid::new_v5(&request_id.0, body).as_bytes());
    digest
}

/// One bounded ordered transaction for exactly one physical space generation.
#[derive(Debug, PartialEq)]
pub struct SpaceTransactionPayload {
    identity: SpaceIdentity,
    transaction_id: TxnId,
    local_namespace: NamespaceId,
    committed_at_unix_nanos: u64,
    members: Vec<SpaceTransactionOperation>,
    operations: Vec<SpaceEncodePayload>,
    encoded_len: usize,
}

impl SpaceTransactionPayload {
    pub fn new(
        identity: SpaceIdentity,
        transaction_id: TxnId,
        operations: Vec<SpaceEncodePayload>,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        if operations.is_empty() {
            return Err(SpaceTransactionPayloadError::Invalid(
                "empty operation group",
            ));
        }
        let mut committed_at = 0;
        for operation in &operations {
            if operation.identity() != identity {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "ENCODE belongs to another physical generation",
                ));
            }
            let body = operation
                .body_for(identity, operation.local_namespace())
                .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?;
            committed_at = committed_at.max(body.created_at_unix_nanos);
        }
        let members = operations
            .into_iter()
            .map(SpaceTransactionOperation::encode)
            .collect::<Result<Vec<_>, _>>()?;
        Self::new_group(identity, transaction_id, committed_at, members)
    }

    pub fn new_group(
        identity: SpaceIdentity,
        transaction_id: TxnId,
        committed_at_unix_nanos: u64,
        members: Vec<SpaceTransactionOperation>,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        let first = members
            .first()
            .ok_or(SpaceTransactionPayloadError::Invalid(
                "empty operation group",
            ))?;
        let local_namespace = first.local_namespace();
        Self::new_group_in(
            identity,
            local_namespace,
            transaction_id,
            committed_at_unix_nanos,
            members,
        )
    }

    pub fn new_group_in(
        identity: SpaceIdentity,
        local_namespace: NamespaceId,
        transaction_id: TxnId,
        committed_at_unix_nanos: u64,
        members: Vec<SpaceTransactionOperation>,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        if transaction_id.0.is_nil() {
            return Err(SpaceTransactionPayloadError::Invalid("nil transaction ID"));
        }
        if committed_at_unix_nanos == 0 {
            return Err(SpaceTransactionPayloadError::Invalid(
                "zero commit timestamp",
            ));
        }
        if local_namespace.is_system() {
            return Err(SpaceTransactionPayloadError::Invalid(
                "transaction belongs to the system namespace",
            ));
        }
        if members.len() > MAX_SPACE_TRANSACTION_OPS {
            return Err(SpaceTransactionPayloadError::TooManyOperations(
                members.len(),
            ));
        }

        let mut memory_ids = HashSet::with_capacity(members.len());
        let mut request_ids = HashSet::with_capacity(members.len());
        let mut encode_subject: Option<Option<[u8; 16]>> = None;
        let mut encoded_len = MARKER.len() + 1 + 16 * 4 + 4 + 8 + 4;
        let mut operations = Vec::new();
        for member in &members {
            if member.timestamp_ns() > committed_at_unix_nanos {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "operation timestamp exceeds transaction commit timestamp",
                ));
            }
            if member.space_id() != identity.space() {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "operation belongs to another space",
                ));
            }
            if member.local_namespace() != local_namespace {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "operation belongs to another registry namespace",
                ));
            }
            if !request_ids.insert(member.request_id()) {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "duplicate native request ID in transaction group",
                ));
            }
            match &member.payload {
                SpaceTransactionOperationPayload::Encode(payload) => {
                    if payload.identity() != identity {
                        return Err(SpaceTransactionPayloadError::Invalid(
                            "ENCODE belongs to another physical generation",
                        ));
                    }
                    let body = payload
                        .body_for(identity, local_namespace)
                        .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?;
                    if encode_subject.is_some_and(|subject| subject != body.subject) {
                        return Err(SpaceTransactionPayloadError::Invalid(
                            "ENCODE members use different subject payload keys",
                        ));
                    }
                    encode_subject = Some(body.subject);
                    if !memory_ids.insert(body.memory_id) {
                        return Err(SpaceTransactionPayloadError::Invalid(
                            "duplicate memory ID in transaction group",
                        ));
                    }
                    operations.push((**payload).clone());
                }
                SpaceTransactionOperationPayload::Forget(payload) => {
                    validate_operation_scope(
                        payload.space_id,
                        payload.namespace_id,
                        identity.space(),
                        local_namespace,
                    )?;
                    if payload.memory_id.namespace() != local_namespace {
                        return Err(SpaceTransactionPayloadError::Invalid(
                            "FORGET memory belongs to another namespace",
                        ));
                    }
                }
                SpaceTransactionOperationPayload::Restore(payload) => {
                    validate_operation_scope(
                        payload.space_id,
                        payload.namespace_id,
                        identity.space(),
                        local_namespace,
                    )?;
                    if payload.memory_id.namespace() != local_namespace {
                        return Err(SpaceTransactionPayloadError::Invalid(
                            "RESTORE memory belongs to another namespace",
                        ));
                    }
                }
                SpaceTransactionOperationPayload::Reclaim(_) => {}
                SpaceTransactionOperationPayload::Requeue(payload) => {
                    validate_operation_scope(
                        payload.space_id,
                        payload.namespace_id,
                        identity.space(),
                        local_namespace,
                    )?;
                    if let DerivationRequeueSelector::Memory(memory_id) = payload.selector {
                        if memory_id.namespace() != local_namespace {
                            return Err(SpaceTransactionPayloadError::Invalid(
                                "REQUEUE memory belongs to another namespace",
                            ));
                        }
                    }
                }
                SpaceTransactionOperationPayload::SchemaPage(page) => {
                    if page.identity() != identity {
                        return Err(SpaceTransactionPayloadError::Invalid(
                            "schema page belongs to another physical generation",
                        ));
                    }
                }
                SpaceTransactionOperationPayload::Backfill(payload) => {
                    validate_operation_scope(
                        payload.space_id,
                        payload.namespace_id,
                        identity.space(),
                        local_namespace,
                    )?;
                    if payload.memory_id.namespace() != local_namespace {
                        return Err(SpaceTransactionPayloadError::Invalid(
                            "BACKFILL memory belongs to another namespace",
                        ));
                    }
                }
                SpaceTransactionOperationPayload::ForgetSession {
                    namespace_id,
                    space_id,
                    ..
                }
                | SpaceTransactionOperationPayload::CreateSession {
                    namespace_id,
                    space_id,
                    ..
                }
                | SpaceTransactionOperationPayload::DeleteSession {
                    namespace_id,
                    space_id,
                    ..
                } => {
                    validate_operation_scope(
                        *space_id,
                        *namespace_id,
                        identity.space(),
                        local_namespace,
                    )?;
                }
                SpaceTransactionOperationPayload::Link(payload) => {
                    validate_operation_scope(
                        payload.space_id,
                        payload.namespace_id,
                        identity.space(),
                        local_namespace,
                    )?;
                    validate_node_scope(payload.source, local_namespace)?;
                    validate_node_scope(payload.target, local_namespace)?;
                }
                SpaceTransactionOperationPayload::Unlink(payload) => {
                    validate_operation_scope(
                        payload.space_id,
                        payload.namespace_id,
                        identity.space(),
                        local_namespace,
                    )?;
                    validate_node_scope(payload.source, local_namespace)?;
                    validate_node_scope(payload.target, local_namespace)?;
                }
            }
            let nested_len = member.encode_to_bytes().len();
            encoded_len = encoded_len
                .checked_add(4)
                .and_then(|len| len.checked_add(nested_len))
                .ok_or(SpaceTransactionPayloadError::TooLarge(usize::MAX))?;
            if encoded_len > MAX_PAYLOAD as usize {
                return Err(SpaceTransactionPayloadError::TooLarge(encoded_len));
            }
        }
        Ok(Self {
            identity,
            transaction_id,
            local_namespace,
            committed_at_unix_nanos,
            members,
            operations,
            encoded_len,
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn transaction_id(&self) -> TxnId {
        self.transaction_id
    }

    #[must_use]
    pub fn local_namespace(&self) -> NamespaceId {
        self.local_namespace
    }

    #[must_use]
    pub fn committed_at_unix_nanos(&self) -> u64 {
        self.committed_at_unix_nanos
    }

    #[must_use]
    pub fn members(&self) -> &[SpaceTransactionOperation] {
        &self.members
    }

    #[must_use]
    pub fn operations(&self) -> &[SpaceEncodePayload] {
        &self.operations
    }

    #[must_use]
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len);
        out.extend_from_slice(MARKER);
        out.push(SCHEMA);
        out.extend_from_slice(self.identity.namespace().as_bytes());
        out.extend_from_slice(self.identity.space().0.as_bytes());
        out.extend_from_slice(self.identity.generation().as_bytes());
        out.extend_from_slice(self.transaction_id.0.as_bytes());
        out.extend_from_slice(&self.local_namespace.raw().to_le_bytes());
        out.extend_from_slice(&self.committed_at_unix_nanos.to_le_bytes());
        out.extend_from_slice(&(self.members.len() as u32).to_le_bytes());
        for operation in &self.members {
            let nested = operation.encode_to_bytes();
            out.extend_from_slice(&(nested.len() as u32).to_le_bytes());
            out.extend_from_slice(&nested);
        }
        debug_assert_eq!(out.len(), self.encoded_len);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceTransactionPayloadError> {
        if bytes.len() > MAX_PAYLOAD as usize {
            return Err(SpaceTransactionPayloadError::TooLarge(bytes.len()));
        }
        let mut reader = Reader::new(bytes);
        let marker = reader
            .take(MARKER.len())
            .map_err(|_| SpaceTransactionPayloadError::Truncated)?;
        if marker != MARKER {
            return Err(SpaceTransactionPayloadError::Invalid("bad marker"));
        }
        if reader
            .u8()
            .map_err(|_| SpaceTransactionPayloadError::Truncated)?
            != SCHEMA
        {
            return Err(SpaceTransactionPayloadError::Invalid("unsupported schema"));
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(
                reader
                    .array16()
                    .map_err(|_| SpaceTransactionPayloadError::Truncated)?,
            ),
            SpaceId::from(
                reader
                    .array16()
                    .map_err(|_| SpaceTransactionPayloadError::Truncated)?,
            ),
            Uuid::from_bytes(
                reader
                    .array16()
                    .map_err(|_| SpaceTransactionPayloadError::Truncated)?,
            ),
        )
        .map_err(|_| SpaceTransactionPayloadError::Invalid("invalid physical identity"))?;
        let transaction_id = TxnId(Uuid::from_bytes(
            reader
                .array16()
                .map_err(|_| SpaceTransactionPayloadError::Truncated)?,
        ));
        let local_namespace = NamespaceId::from(
            reader
                .u32_le()
                .map_err(|_| SpaceTransactionPayloadError::Truncated)?,
        );
        let committed_at_unix_nanos = reader
            .u64_le()
            .map_err(|_| SpaceTransactionPayloadError::Truncated)?;
        let count = reader
            .u32_le()
            .map_err(|_| SpaceTransactionPayloadError::Truncated)? as usize;
        if count > MAX_SPACE_TRANSACTION_OPS {
            return Err(SpaceTransactionPayloadError::TooManyOperations(count));
        }
        if count > reader.remaining() / (4 + MEMBER_HEADER_BYTES + 1) {
            return Err(SpaceTransactionPayloadError::Truncated);
        }
        let mut members = Vec::with_capacity(count);
        for _ in 0..count {
            let nested_len = reader
                .u32_le()
                .map_err(|_| SpaceTransactionPayloadError::Truncated)?
                as usize;
            if nested_len == 0 || nested_len > MAX_PAYLOAD as usize {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "invalid nested operation length",
                ));
            }
            let nested = reader
                .take(nested_len)
                .map_err(|_| SpaceTransactionPayloadError::Truncated)?;
            members.push(SpaceTransactionOperation::decode(nested)?);
        }
        if !reader.is_at_end() {
            return Err(SpaceTransactionPayloadError::Invalid(
                "trailing transaction bytes",
            ));
        }
        Self::new_group_in(
            identity,
            local_namespace,
            transaction_id,
            committed_at_unix_nanos,
            members,
        )
    }

    #[must_use]
    pub fn wal_record(&self) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind: WalRecordKind::SpaceTransaction,
            flags: 0,
            timestamp_ns: self.committed_at_unix_nanos,
            space_id_lo64: self.identity.space().0.as_u128() as u64,
            payload: self.encode_to_bytes(),
        }
    }
}

fn validate_operation_scope(
    actual_space: SpaceId,
    actual_namespace: NamespaceId,
    expected_space: SpaceId,
    expected_namespace: NamespaceId,
) -> Result<(), SpaceTransactionPayloadError> {
    if actual_space != expected_space || actual_namespace != expected_namespace {
        return Err(SpaceTransactionPayloadError::Invalid(
            "operation belongs to another namespace or space",
        ));
    }
    Ok(())
}

fn validate_node_scope(
    node: NodeRef,
    expected_namespace: NamespaceId,
) -> Result<(), SpaceTransactionPayloadError> {
    if let NodeRef::Memory(memory_id) = node {
        let memory_id: MemoryId = memory_id;
        if memory_id.namespace() != expected_namespace {
            return Err(SpaceTransactionPayloadError::Invalid(
                "memory edge endpoint belongs to another namespace",
            ));
        }
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceTransactionPayloadError {
    #[error("invalid exact-generation transaction payload: {0}")]
    Invalid(&'static str),
    #[error("exact-generation transaction payload is truncated")]
    Truncated,
    #[error("exact-generation transaction has {0} operations; maximum is 1000")]
    TooManyOperations(usize),
    #[error("exact-generation transaction payload of {0} bytes exceeds the WAL frame limit")]
    TooLarge(usize),
    #[error("nested space ENCODE payload is invalid: {0}")]
    Nested(String),
    #[error("nested schema page payload is invalid: {0}")]
    SchemaPage(#[from] SchemaPageError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wal::payload::{
        EncodePayload, ForgetMode, ForgetPayload, ForgetReason, LinkPayload, RestorePayload,
        UnlinkPayload,
    };
    use crate::wal::record::{DecodeOutcome, Lsn, WalRecord, WalRecordError, FOOTER_LEN};
    use brain_core::{EdgeKind, EdgeKindRef, EdgeOrigin, MemoryId, RequestId};
    use brain_core::{MemoryKind, SessionId};

    fn fixture_identity(space_byte: u8, generation_byte: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([0xA1; 16]),
            SpaceId::from([space_byte; 16]),
            Uuid::from_bytes([generation_byte; 16]),
        )
        .unwrap()
    }

    fn operation(
        identity: SpaceIdentity,
        memory_slot: u64,
        request_byte: u8,
        sealed_text_len: usize,
    ) -> SpaceEncodePayload {
        operation_in_namespace(
            identity,
            NamespaceId::from(7),
            memory_slot,
            request_byte,
            sealed_text_len,
        )
    }

    #[test]
    fn reclaim_member_round_trips_and_refuses_invalid_decisions() {
        let identity = fixture_identity(4, 5);
        let namespace = NamespaceId::from(7);
        let id = MemoryId::pack(7, 9, 3);
        let member = |id, tombstoned_at| {
            SpaceTransactionOperation::reclaim(
                namespace,
                identity.space(),
                id,
                tombstoned_at,
                RequestId::from([8; 16]),
                [8; 32],
                200,
            )
        };
        assert!(member(MemoryId::pack(8, 9, 3), 100).is_err());
        assert!(member(MemoryId::pack(7, 9, u32::MAX), 100).is_err());

        let group = SpaceTransactionPayload::new_group_in(
            identity,
            namespace,
            TxnId(Uuid::from_bytes([6; 16])),
            201,
            vec![member(id, 100).unwrap()],
        )
        .unwrap();
        let bytes = group.encode_to_bytes();
        assert_eq!(SpaceTransactionPayload::decode(&bytes).unwrap(), group);

        let mut future_tombstone = bytes.clone();
        let tombstone_offset = bytes.len() - 12;
        future_tombstone[tombstone_offset..tombstone_offset + 8]
            .copy_from_slice(&201u64.to_le_bytes());
        assert_eq!(
            (
                member(id, 201).is_err(),
                matches!(
                    SpaceTransactionPayload::decode(&future_tombstone),
                    Err(SpaceTransactionPayloadError::Invalid(_))
                ),
            ),
            (true, true),
            "constructor and decoder must both refuse a tombstone newer than the decision"
        );

        for (offset, replacement) in [
            (
                bytes.len() - 28,
                MemoryId::pack(8, 9, 3).to_be_bytes().to_vec(),
            ),
            (
                bytes.len() - 28,
                MemoryId::pack(7, 9, u32::MAX).to_be_bytes().to_vec(),
            ),
            (bytes.len() - 4, 5u32.to_le_bytes().to_vec()),
        ] {
            let mut malformed = bytes.clone();
            malformed[offset..offset + replacement.len()].copy_from_slice(&replacement);
            assert!(matches!(
                SpaceTransactionPayload::decode(&malformed),
                Err(SpaceTransactionPayloadError::Invalid(_))
            ));
        }
    }

    #[test]
    fn zero_member_group_round_trips() {
        let payload = SpaceTransactionPayload::new_group_in(
            fixture_identity(4, 5),
            NamespaceId::from(7),
            TxnId(Uuid::from_bytes([6; 16])),
            100,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(
            SpaceTransactionPayload::decode(&payload.encode_to_bytes()).unwrap(),
            payload
        );
    }

    #[test]
    fn group_header_namespace_must_match_its_member() {
        let identity = fixture_identity(4, 5);
        let payload = SpaceTransactionPayload::new(
            identity,
            TxnId(Uuid::from_bytes([6; 16])),
            vec![operation(identity, 1, 8, 48)],
        )
        .unwrap();
        let mut bytes = payload.encode_to_bytes();
        let namespace_offset = MARKER.len() + 1 + 16 * 4;
        bytes[namespace_offset..namespace_offset + 4].copy_from_slice(&8u32.to_le_bytes());
        assert!(matches!(
            SpaceTransactionPayload::decode(&bytes),
            Err(SpaceTransactionPayloadError::Invalid(
                "operation belongs to another registry namespace"
            ))
        ));
    }

    #[test]
    fn memories_source_wal_grouped() {
        let identity = fixture_identity(4, 5);
        let source = vec![0xA1, 0xB2, 0xC3];
        let group = SpaceTransactionPayload::new(
            identity,
            TxnId(Uuid::from_bytes([7; 16])),
            vec![
                operation(identity, 1, 8, 48)
                    .with_sealed_source(source.clone())
                    .unwrap(),
                operation(identity, 2, 9, 48),
            ],
        )
        .unwrap();
        let decoded = SpaceTransactionPayload::decode(&group.encode_to_bytes()).unwrap();
        assert_eq!(decoded.operations()[0].sealed_source(), source);
        assert!(decoded.operations()[1].sealed_source().is_empty());
    }

    fn operation_in_namespace(
        identity: SpaceIdentity,
        namespace_id: NamespaceId,
        memory_slot: u64,
        request_byte: u8,
        sealed_text_len: usize,
    ) -> SpaceEncodePayload {
        let body = EncodePayload {
            sealed_source_context: vec![0xAC; 72],
            memory_id: MemoryId::pack(namespace_id.raw(), memory_slot, 1),
            request_id: RequestId::from([request_byte; 16]),
            space_id: identity.space(),
            namespace_id,
            session_id: SessionId(8),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0xBB; 16],
            sealed_text: vec![0xCC; sealed_text_len],
            text_len: u32::try_from(sealed_text_len).unwrap_or(u32::MAX),
            sealed_vector: vec![0xDD; 4],
            vector_dims: 1,
            edges: Vec::new(),
            request_hash: [0xEE; 32],
            response_payload: Vec::new(),
            deduplicate: false,
            content_hash: None,
            created_at_unix_nanos: 100 + memory_slot,
            subject: None,
            tier: 1,
        };
        SpaceEncodePayload::new(identity, RequestId::from([request_byte; 16]), body).unwrap()
    }

    #[test]
    fn space_txn_encode_wal_frame_round_trips() {
        let identity = fixture_identity(2, 3);
        let transaction_id = TxnId(Uuid::from_bytes([0x41; 16]));
        let payload = SpaceTransactionPayload::new(
            identity,
            transaction_id,
            vec![operation(identity, 1, 4, 8), operation(identity, 2, 5, 9)],
        )
        .unwrap();
        let mut record = payload.wal_record();
        record.lsn = Lsn(17);
        assert_eq!(record.kind, WalRecordKind::SpaceTransaction);
        assert_eq!(record.timestamp_ns, 102);
        assert_eq!(record.space_id_lo64, identity.space().0.as_u128() as u64);

        let frame = record.encode();
        let DecodeOutcome::Record {
            record: decoded_record,
            consumed,
        } = WalRecord::decode_one(&frame).unwrap()
        else {
            panic!("expected a complete transaction frame");
        };
        assert_eq!(consumed, frame.len());
        assert_eq!(decoded_record.kind, WalRecordKind::SpaceTransaction);
        assert_eq!(decoded_record.lsn, Lsn(17));
        let decoded = SpaceTransactionPayload::decode(&decoded_record.payload).unwrap();
        assert_eq!(decoded.identity(), identity);
        assert_eq!(decoded.transaction_id(), transaction_id);
        assert_eq!(decoded.operations(), payload.operations());
        assert_eq!(decoded.local_namespace(), NamespaceId::from(7));
        assert_eq!(decoded.committed_at_unix_nanos(), 102);
        assert_eq!(
            super::super::WalPayload::decode(WalRecordKind::SpaceTransaction, &record.payload),
            Err(super::super::WalPayloadError::ExactSpaceDispatch)
        );
        assert!(
            SpaceTransactionPayload::decode(&record.payload[..record.payload.len() - 1]).is_err()
        );

        let mut corrupted = frame;
        let last_source_byte = corrupted.len() - FOOTER_LEN - 1;
        corrupted[last_source_byte] ^= 1;
        assert!(matches!(
            WalRecord::decode_one(&corrupted),
            Err(WalRecordError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn space_txn_mixed_members_preserve_order_and_commit_timestamp() {
        let identity = fixture_identity(2, 3);
        let namespace = NamespaceId::from(7);
        let first = operation(identity, 1, 4, 8);
        let memory_a = first.body_for(identity, namespace).unwrap().memory_id;
        let memory_b = operation(identity, 2, 5, 9)
            .body_for(identity, namespace)
            .unwrap()
            .memory_id;
        let members = vec![
            SpaceTransactionOperation::encode(first).unwrap(),
            SpaceTransactionOperation::link(
                LinkPayload {
                    source: NodeRef::Memory(memory_a),
                    target: NodeRef::Memory(memory_b),
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    weight: 0.75,
                    origin: EdgeOrigin::Explicit,
                    space_id: identity.space(),
                    namespace_id: namespace,
                },
                RequestId::from([0x21; 16]),
                [0xA1; 32],
                201,
            )
            .unwrap(),
            SpaceTransactionOperation::unlink(
                UnlinkPayload {
                    source: NodeRef::Memory(memory_a),
                    target: NodeRef::Memory(memory_b),
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    edge_seq: 3,
                    space_id: identity.space(),
                    namespace_id: namespace,
                },
                RequestId::from([0x22; 16]),
                [0xA2; 32],
                202,
            )
            .unwrap(),
            SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id: memory_b,
                    request_id: RequestId::from([0x23; 16]),
                    space_id: identity.space(),
                    namespace_id: namespace,
                    mode: ForgetMode::Soft,
                    reason: ForgetReason::ClientRequest,
                },
                [0xA3; 32],
                203,
            )
            .unwrap(),
        ];
        let transaction = SpaceTransactionPayload::new_group(
            identity,
            TxnId(Uuid::from_bytes([0x41; 16])),
            987_654,
            members,
        )
        .unwrap();
        let decoded = SpaceTransactionPayload::decode(&transaction.encode_to_bytes()).unwrap();

        assert_eq!(decoded.committed_at_unix_nanos(), 987_654);
        assert_eq!(decoded.wal_record().timestamp_ns, 987_654);
        assert_eq!(decoded.members(), transaction.members());
        assert_eq!(
            decoded
                .members()
                .iter()
                .map(SpaceTransactionOperation::timestamp_ns)
                .collect::<Vec<_>>(),
            [101, 201, 202, 203]
        );
        assert!(matches!(
            decoded.members()[0].payload(),
            SpaceTransactionOperationPayload::Encode(_)
        ));
        assert!(matches!(
            decoded.members()[1].payload(),
            SpaceTransactionOperationPayload::Link(_)
        ));
        assert!(matches!(
            decoded.members()[2].payload(),
            SpaceTransactionOperationPayload::Unlink(_)
        ));
        assert!(matches!(
            decoded.members()[3].payload(),
            SpaceTransactionOperationPayload::Forget(_)
        ));
    }

    #[test]
    fn space_txn_restore_member_round_trips_and_checks_its_scope() {
        let identity = fixture_identity(2, 3);
        let namespace = NamespaceId::from(7);
        let memory = MemoryId::pack(namespace.raw(), 9, 1);
        let restore = |memory_id: MemoryId, space_id: SpaceId, request: u8| RestorePayload {
            memory_id,
            request_id: RequestId::from([request; 16]),
            space_id,
            namespace_id: namespace,
        };
        let members = vec![
            SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id: memory,
                    request_id: RequestId::from([0x31; 16]),
                    space_id: identity.space(),
                    namespace_id: namespace,
                    mode: ForgetMode::Soft,
                    reason: ForgetReason::ClientRequest,
                },
                [0xB1; 32],
                301,
            )
            .unwrap(),
            SpaceTransactionOperation::restore(
                restore(memory, identity.space(), 0x32),
                [0xB2; 32],
                302,
            )
            .unwrap(),
        ];
        let transaction = SpaceTransactionPayload::new_group(
            identity,
            TxnId(Uuid::from_bytes([0x42; 16])),
            302,
            members,
        )
        .unwrap();
        let mut record = transaction.wal_record();
        record.lsn = Lsn(5);
        let DecodeOutcome::Record {
            record: decoded_record,
            ..
        } = WalRecord::decode_one(&record.encode()).unwrap()
        else {
            panic!("expected a complete transaction frame");
        };
        let decoded = SpaceTransactionPayload::decode(&decoded_record.payload).unwrap();
        assert_eq!(decoded.members(), transaction.members());
        let SpaceTransactionOperationPayload::Restore(restored) = decoded.members()[1].payload()
        else {
            panic!("expected the RESTORE member");
        };
        assert_eq!(restored.memory_id, memory);
        assert_eq!(
            decoded.members()[1].request_id(),
            RequestId::from([0x32; 16])
        );
        assert_eq!(decoded.members()[1].timestamp_ns(), 302);

        let foreign_space = SpaceTransactionOperation::restore(
            restore(memory, SpaceId::from([9; 16]), 0x33),
            [0xB3; 32],
            302,
        )
        .unwrap();
        assert!(SpaceTransactionPayload::new_group(
            identity,
            TxnId(Uuid::from_bytes([0x43; 16])),
            302,
            vec![foreign_space],
        )
        .is_err());
        let foreign_namespace = SpaceTransactionOperation::restore(
            restore(MemoryId::pack(8, 9, 1), identity.space(), 0x34),
            [0xB4; 32],
            302,
        )
        .unwrap();
        assert!(SpaceTransactionPayload::new_group(
            identity,
            TxnId(Uuid::from_bytes([0x44; 16])),
            302,
            vec![foreign_namespace],
        )
        .is_err());

        let mut bytes = decoded.members()[1].encode_to_bytes();
        bytes[1] ^= 0xFF;
        assert!(matches!(
            SpaceTransactionOperation::decode(&bytes),
            Err(SpaceTransactionPayloadError::Invalid(
                "RESTORE wrapper differs from its nested request identity"
            ))
        ));
    }

    #[test]
    fn backfill_member_round_trips_and_refuses_bad_lists() {
        let identity = fixture_identity(2, 3);
        let namespace = NamespaceId::from(7);
        let memory = MemoryId::pack(namespace.raw(), 9, 1);
        let valid_ids: Vec<_> = (1..=MAX_BACKFILL_EXTRACTORS as u32).collect();
        let member = |tag, mode| {
            let payload =
                BackfillPayload::new(namespace, identity.space(), memory, valid_ids.clone(), mode)
                    .unwrap();
            SpaceTransactionOperation::backfill(payload, RequestId::from([tag; 16]), [tag; 32], 400)
                .unwrap()
        };
        let group = SpaceTransactionPayload::new_group(
            identity,
            TxnId(Uuid::from_bytes([0x45; 16])),
            401,
            vec![
                member(1, BackfillMode::Live),
                member(2, BackfillMode::DryRun),
            ],
        )
        .unwrap();
        let bytes = group.wal_record().payload;
        let decoded = SpaceTransactionPayload::decode(&bytes).unwrap();
        assert_eq!(decoded, group);

        const SCOPE_BYTES: usize = 4 + 16 + 16;
        let payload_len = SCOPE_BYTES + 2 + valid_ids.len() * 4;
        let mode_at = bytes.len() - payload_len + SCOPE_BYTES;
        let count_at = mode_at + 1;
        let ids_at = count_at + 1;
        assert_eq!(&bytes[mode_at..ids_at], &[1, MAX_BACKFILL_EXTRACTORS as u8]);

        let mut invalid = bytes.to_vec();
        for count in [0, MAX_BACKFILL_EXTRACTORS as u8 + 1] {
            invalid[count_at] = count;
            assert!(matches!(
                SpaceTransactionPayload::decode(&invalid),
                Err(SpaceTransactionPayloadError::Invalid(
                    "invalid BACKFILL extractor count"
                ))
            ));
        }
        invalid.copy_from_slice(&bytes);
        invalid[mode_at] = 2;
        assert!(matches!(
            SpaceTransactionPayload::decode(&invalid),
            Err(SpaceTransactionPayloadError::Invalid(
                "unknown BACKFILL mode"
            ))
        ));
        for ids in [vec![2, 1], vec![1, 1]] {
            invalid.copy_from_slice(&bytes);
            for (encoded, id) in invalid[ids_at..]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&ids)
            {
                encoded.copy_from_slice(&u32::to_le_bytes(*id));
            }
            assert!(matches!(
                SpaceTransactionPayload::decode(&invalid),
                Err(SpaceTransactionPayloadError::Invalid(
                    "BACKFILL extractor IDs must be strictly ascending"
                ))
            ));
            assert!(matches!(
                BackfillPayload::new(namespace, identity.space(), memory, ids, BackfillMode::Live),
                Err(SpaceTransactionPayloadError::Invalid(_))
            ));
        }
        for ids in [vec![], (0..=MAX_BACKFILL_EXTRACTORS as u32).collect()] {
            assert!(matches!(
                BackfillPayload::new(namespace, identity.space(), memory, ids, BackfillMode::Live),
                Err(SpaceTransactionPayloadError::Invalid(_))
            ));
        }
        let payload_at = mode_at - SCOPE_BYTES;
        for (offset, message) in [
            (0, "operation belongs to another registry namespace"),
            (4, "operation belongs to another space"),
            (20, "BACKFILL memory belongs to another namespace"),
        ] {
            invalid.copy_from_slice(&bytes);
            invalid[payload_at + offset] ^= 1;
            assert!(matches!(
                SpaceTransactionPayload::decode(&invalid),
                Err(SpaceTransactionPayloadError::Invalid(reason)) if reason == message
            ));
        }
    }

    #[test]
    fn space_txn_requeue_member_round_trips_every_selector() {
        let identity = fixture_identity(2, 3);
        let namespace = NamespaceId::from(7);
        let requeue = |selector| DerivationRequeuePayload {
            namespace_id: namespace,
            space_id: identity.space(),
            selector,
        };
        let selectors = [
            DerivationRequeueSelector::Memory(MemoryId::pack(namespace.raw(), 9, 1)),
            DerivationRequeueSelector::CreatedSince { unix_nanos: 77 },
            DerivationRequeueSelector::All,
        ];
        let members = selectors
            .iter()
            .enumerate()
            .map(|(index, selector)| {
                SpaceTransactionOperation::requeue(
                    requeue(*selector),
                    RequestId::from([0x50 + index as u8; 16]),
                    [0xC0 + index as u8; 32],
                    400 + index as u64,
                )
                .unwrap()
            })
            .collect();
        let transaction = SpaceTransactionPayload::new_group(
            identity,
            TxnId(Uuid::from_bytes([0x45; 16])),
            402,
            members,
        )
        .unwrap();
        let mut record = transaction.wal_record();
        record.lsn = Lsn(6);
        let DecodeOutcome::Record {
            record: decoded_record,
            ..
        } = WalRecord::decode_one(&record.encode()).unwrap()
        else {
            panic!("expected a complete transaction frame");
        };
        let decoded = SpaceTransactionPayload::decode(&decoded_record.payload).unwrap();
        assert_eq!(decoded.members(), transaction.members());
        for (member, selector) in decoded.members().iter().zip(selectors) {
            assert_eq!(
                member.payload(),
                &SpaceTransactionOperationPayload::Requeue(requeue(selector))
            );
        }

        let foreign = SpaceTransactionOperation::requeue(
            requeue(DerivationRequeueSelector::Memory(MemoryId::pack(8, 9, 1))),
            RequestId::from([0x5F; 16]),
            [0xCF; 32],
            402,
        )
        .unwrap();
        assert!(SpaceTransactionPayload::new_group(
            identity,
            TxnId(Uuid::from_bytes([0x46; 16])),
            402,
            vec![foreign],
        )
        .is_err());

        let mut bytes = decoded.members()[2].encode_to_bytes();
        let selector_at = bytes.len() - 1;
        bytes[selector_at] = 9;
        assert!(matches!(
            SpaceTransactionOperation::decode(&bytes),
            Err(SpaceTransactionPayloadError::Invalid(
                "unknown REQUEUE selector"
            ))
        ));
    }

    #[test]
    fn space_txn_forget_session_member_round_trips_and_checks_its_bounds() {
        let identity = fixture_identity(2, 3);
        let namespace = NamespaceId::from(7);
        let session = SessionId(11);
        let ids = |slots: &[u64]| -> Vec<MemoryId> {
            slots
                .iter()
                .map(|slot| MemoryId::pack(namespace.raw(), *slot, 1))
                .collect()
        };
        let member = |session_id, mode, memories, space_id, namespace_id, request: u8| {
            SpaceTransactionOperation::forget_session(
                namespace_id,
                space_id,
                session_id,
                mode,
                memories,
                RequestId::from([request; 16]),
                [0xD0; 32],
                500,
            )
        };
        let full: Vec<MemoryId> = (1..=1_000).map(|slot| ids(&[slot])[0]).collect();
        let members = vec![
            member(
                session,
                ForgetMode::Soft,
                ids(&[4]),
                identity.space(),
                namespace,
                0x61,
            )
            .unwrap(),
            member(
                SessionId(u64::MAX),
                ForgetMode::Hard,
                full.clone(),
                identity.space(),
                namespace,
                0x62,
            )
            .unwrap(),
        ];
        let transaction = SpaceTransactionPayload::new_group(
            identity,
            TxnId(Uuid::from_bytes([0x47; 16])),
            500,
            members,
        )
        .unwrap();
        let mut record = transaction.wal_record();
        record.lsn = Lsn(8);
        let DecodeOutcome::Record {
            record: decoded_record,
            ..
        } = WalRecord::decode_one(&record.encode()).unwrap()
        else {
            panic!("expected a complete transaction frame");
        };
        let decoded = SpaceTransactionPayload::decode(&decoded_record.payload).unwrap();
        assert_eq!(decoded.members(), transaction.members());
        assert_eq!(
            decoded.members()[1].payload(),
            &SpaceTransactionOperationPayload::ForgetSession {
                namespace_id: namespace,
                space_id: identity.space(),
                session_id: SessionId(u64::MAX),
                mode: ForgetMode::Hard,
                memories: full.clone(),
            }
        );
        assert_eq!(
            decoded.members()[0].request_id(),
            RequestId::from([0x61; 16])
        );

        let mut over_bound = full.clone();
        over_bound.push(MemoryId::pack(namespace.raw(), 1_001, 1));
        let foreign_namespace = vec![MemoryId::pack(8, 1, 1)];
        for (session_id, memories, refusal) in [
            (
                SessionId::NONE,
                ids(&[1]),
                "session FORGET names no session",
            ),
            (
                session,
                Vec::new(),
                "session FORGET lists outside 1..=1000 memories",
            ),
            (
                session,
                over_bound,
                "session FORGET lists outside 1..=1000 memories",
            ),
            (
                session,
                ids(&[2, 1]),
                "session FORGET memories are not strictly ascending",
            ),
            (
                session,
                ids(&[1, 1]),
                "session FORGET memories are not strictly ascending",
            ),
            (
                session,
                foreign_namespace,
                "session FORGET memory belongs to another namespace",
            ),
        ] {
            assert!(matches!(
                member(
                    session_id,
                    ForgetMode::Soft,
                    memories,
                    identity.space(),
                    namespace,
                    0x63
                ),
                Err(SpaceTransactionPayloadError::Invalid(message)) if message == refusal
            ));
        }
        for (space_id, namespace_id) in [
            (SpaceId::from([9; 16]), namespace),
            (identity.space(), NamespaceId::from(8)),
        ] {
            let memories = vec![MemoryId::pack(namespace_id.raw(), 5, 1)];
            let foreign = member(
                session,
                ForgetMode::Soft,
                memories,
                space_id,
                namespace_id,
                0x64,
            )
            .unwrap();
            let anchor =
                SpaceTransactionOperation::encode(operation(identity, 1, 0x65, 4)).unwrap();
            assert!(SpaceTransactionPayload::new_group(
                identity,
                TxnId(Uuid::from_bytes([0x48; 16])),
                500,
                vec![anchor, foreign],
            )
            .is_err());
        }

        let pair = member(
            session,
            ForgetMode::Soft,
            ids(&[3, 4]),
            identity.space(),
            namespace,
            0x66,
        )
        .unwrap()
        .encode_to_bytes();
        let body_at = 1 + 16 + 32 + 8 + 4;
        let mode_at = body_at + 4 + 16 + 8;
        let count_at = mode_at + 1;
        let ids_at = count_at + 2;
        let refused = |bytes: &[u8], refusal: &str| {
            assert!(matches!(
                SpaceTransactionOperation::decode(bytes),
                Err(SpaceTransactionPayloadError::Invalid(message)) if message == refusal
            ));
        };
        let mut bad_mode = pair.clone();
        bad_mode[mode_at] = 7;
        refused(&bad_mode, "unknown session FORGET mode");
        let mut unsorted = pair.clone();
        let (first, second) = (ids(&[3])[0].to_be_bytes(), ids(&[4])[0].to_be_bytes());
        unsorted[ids_at..ids_at + 16].copy_from_slice(&second);
        unsorted[ids_at + 16..ids_at + 32].copy_from_slice(&first);
        refused(
            &unsorted,
            "session FORGET memories are not strictly ascending",
        );
        let mut duplicate = pair.clone();
        duplicate[ids_at + 16..ids_at + 32].copy_from_slice(&second);
        duplicate[ids_at..ids_at + 16].copy_from_slice(&second);
        refused(
            &duplicate,
            "session FORGET memories are not strictly ascending",
        );
        let mut foreign = pair.clone();
        foreign[ids_at + 16..ids_at + 32].copy_from_slice(&MemoryId::pack(8, 1, 1).to_be_bytes());
        refused(
            &foreign,
            "session FORGET memory belongs to another namespace",
        );
        let mut default_session = pair.clone();
        default_session[body_at + 20..body_at + 28].copy_from_slice(&0u64.to_le_bytes());
        refused(&default_session, "session FORGET names no session");

        let with_count = |count: u16| {
            let mut bytes = pair.clone();
            bytes[count_at..count_at + 2].copy_from_slice(&count.to_le_bytes());
            bytes
        };
        refused(
            &with_count(0),
            "session FORGET lists outside 1..=1000 memories",
        );
        refused(
            &with_count(1_001),
            "session FORGET lists outside 1..=1000 memories",
        );
        refused(&with_count(1), "trailing session FORGET bytes");
        assert!(matches!(
            SpaceTransactionOperation::decode(&with_count(3)),
            Err(SpaceTransactionPayloadError::Truncated)
        ));

        let over_bound = decoded.members()[1].encode_to_bytes();
        let mut over_bound = over_bound;
        let extra = MemoryId::pack(namespace.raw(), 1_001, 1).to_be_bytes();
        over_bound.extend_from_slice(&extra);
        over_bound[count_at..count_at + 2].copy_from_slice(&1_001u16.to_le_bytes());
        let length_at = 1 + 16 + 32 + 8;
        let nested_len = (over_bound.len() - body_at) as u32;
        over_bound[length_at..length_at + 4].copy_from_slice(&nested_len.to_le_bytes());
        refused(
            &over_bound,
            "session FORGET lists outside 1..=1000 memories",
        );
    }

    #[test]
    fn space_txn_encodes_must_share_one_subject_key_scope() {
        let identity = fixture_identity(2, 3);
        let mut second = operation(identity, 2, 5, 9)
            .body_for(identity, NamespaceId::from(7))
            .unwrap()
            .clone();
        second.subject = Some([0xB3; 16]);
        let second = SpaceEncodePayload::new(identity, RequestId::from([5; 16]), second).unwrap();
        let members = vec![
            SpaceTransactionOperation::encode(operation(identity, 1, 4, 8)).unwrap(),
            SpaceTransactionOperation::encode(second).unwrap(),
        ];
        assert!(matches!(
            SpaceTransactionPayload::new_group(
                identity,
                TxnId(Uuid::from_bytes([0x41; 16])),
                987_654,
                members,
            ),
            Err(SpaceTransactionPayloadError::Invalid(_))
        ));
    }

    #[test]
    fn space_txn_encode_wal_frame_refuses_invalid_groups() {
        let identity = fixture_identity(2, 3);
        let transaction_id = TxnId(Uuid::from_bytes([0x41; 16]));
        assert!(matches!(
            SpaceTransactionPayload::new(identity, transaction_id, Vec::new()),
            Err(SpaceTransactionPayloadError::Invalid(_))
        ));
        assert!(matches!(
            SpaceTransactionPayload::new(
                identity,
                transaction_id,
                vec![operation(identity, 1, 4, 8), operation(identity, 1, 5, 9)],
            ),
            Err(SpaceTransactionPayloadError::Invalid(_))
        ));
        assert!(matches!(
            SpaceTransactionPayload::new(
                identity,
                transaction_id,
                vec![
                    operation(identity, 1, 6, 8),
                    operation_in_namespace(identity, NamespaceId::from(8), 2, 7, 9),
                ],
            ),
            Err(SpaceTransactionPayloadError::Invalid(_))
        ));
        assert!(matches!(
            SpaceTransactionPayload::new(
                identity,
                transaction_id,
                vec![operation(identity, 1, 4, 8), operation(identity, 2, 4, 9)],
            ),
            Err(SpaceTransactionPayloadError::Invalid(_))
        ));
        assert!(matches!(
            SpaceTransactionPayload::new(
                identity,
                transaction_id,
                vec![
                    operation(identity, 1, 4, 8),
                    operation(fixture_identity(5, 6), 2, 5, 9)
                ],
            ),
            Err(SpaceTransactionPayloadError::Invalid(_))
        ));
        let too_many = (0..=MAX_SPACE_TRANSACTION_OPS)
            .map(|index| operation(identity, index as u64 + 1, (index % 255 + 1) as u8, 1))
            .collect();
        assert!(matches!(
            SpaceTransactionPayload::new(identity, transaction_id, too_many),
            Err(SpaceTransactionPayloadError::TooManyOperations(_))
        ));
    }

    #[test]
    fn space_txn_encode_wal_frame_bounds_aggregate_size_and_schema() {
        let identity = fixture_identity(2, 3);
        let transaction_id = TxnId(Uuid::from_bytes([0x41; 16]));
        assert!(matches!(
            SpaceTransactionPayload::new(
                identity,
                transaction_id,
                vec![
                    operation(identity, 1, 4, 8 * 1024 * 1024),
                    operation(identity, 2, 5, 8 * 1024 * 1024),
                ],
            ),
            Err(SpaceTransactionPayloadError::TooLarge(_))
        ));
        let payload = SpaceTransactionPayload::new(
            identity,
            transaction_id,
            vec![operation(identity, 1, 4, 8)],
        )
        .unwrap();
        let mut bytes = payload.encode_to_bytes();
        bytes[MARKER.len()] = SCHEMA + 1;
        assert!(matches!(
            SpaceTransactionPayload::decode(&bytes),
            Err(SpaceTransactionPayloadError::Invalid(_))
        ));
    }
}
