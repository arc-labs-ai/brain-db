use std::collections::HashSet;

use brain_core::{MemoryId, NamespaceId, NodeRef, RequestId, SpaceId, TxnId};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity};

use super::super::kinds::WalRecordKind;
use super::super::record::{Lsn, WalRecord, MAX_PAYLOAD};
use super::{
    ForgetPayload, LinkPayload, Reader, RestorePayload, SpaceEncodePayload, UnlinkPayload,
    WalPayload,
};

const MARKER: &[u8] = b"space-native-transaction\0";
const SCHEMA: u8 = 2;
pub const MAX_SPACE_TRANSACTION_OPS: usize = 1_000;

/// Ordered payload carried by one exact-space transaction member.
#[derive(Debug, PartialEq)]
pub enum SpaceTransactionOperationPayload {
    Encode(Box<SpaceEncodePayload>),
    Forget(ForgetPayload),
    Link(LinkPayload),
    Unlink(UnlinkPayload),
    /// Reverses a soft FORGET of one memory of this space.
    Restore(RestorePayload),
    /// Puts the selected memories of this space back on its derivation queue.
    Requeue(DerivationRequeuePayload),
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

/// One operation and its native idempotency identity within a transaction.
#[derive(Debug, PartialEq)]
pub struct SpaceTransactionOperation {
    request_id: RequestId,
    request_hash: [u8; 32],
    created_at_unix_nanos: u64,
    payload: SpaceTransactionOperationPayload,
}

impl SpaceTransactionOperation {
    pub fn encode(payload: SpaceEncodePayload) -> Result<Self, SpaceTransactionPayloadError> {
        let body = payload
            .body_for(payload.identity(), payload.local_namespace())
            .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?;
        Self::new(
            payload.native_request_id(),
            body.request_hash,
            body.created_at_unix_nanos,
            SpaceTransactionOperationPayload::Encode(Box::new(payload)),
        )
    }

    pub fn forget(
        payload: ForgetPayload,
        request_hash: [u8; 32],
        created_at_unix_nanos: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            payload.request_id,
            request_hash,
            created_at_unix_nanos,
            SpaceTransactionOperationPayload::Forget(payload),
        )
    }

    pub fn restore(
        payload: RestorePayload,
        request_hash: [u8; 32],
        created_at_unix_nanos: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            payload.request_id,
            request_hash,
            created_at_unix_nanos,
            SpaceTransactionOperationPayload::Restore(payload),
        )
    }

    pub fn requeue(
        payload: DerivationRequeuePayload,
        request_id: RequestId,
        request_hash: [u8; 32],
        created_at_unix_nanos: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            request_id,
            request_hash,
            created_at_unix_nanos,
            SpaceTransactionOperationPayload::Requeue(payload),
        )
    }

    pub fn link(
        payload: LinkPayload,
        request_id: RequestId,
        request_hash: [u8; 32],
        created_at_unix_nanos: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            request_id,
            request_hash,
            created_at_unix_nanos,
            SpaceTransactionOperationPayload::Link(payload),
        )
    }

    pub fn unlink(
        payload: UnlinkPayload,
        request_id: RequestId,
        request_hash: [u8; 32],
        created_at_unix_nanos: u64,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        Self::new(
            request_id,
            request_hash,
            created_at_unix_nanos,
            SpaceTransactionOperationPayload::Unlink(payload),
        )
    }

    fn new(
        request_id: RequestId,
        request_hash: [u8; 32],
        created_at_unix_nanos: u64,
        payload: SpaceTransactionOperationPayload,
    ) -> Result<Self, SpaceTransactionPayloadError> {
        if request_hash == [0; 32] {
            return Err(SpaceTransactionPayloadError::Invalid(
                "operation request digest is zero",
            ));
        }
        if created_at_unix_nanos == 0 {
            return Err(SpaceTransactionPayloadError::Invalid(
                "operation timestamp is zero",
            ));
        }
        Ok(Self {
            request_id,
            request_hash,
            created_at_unix_nanos,
            payload,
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

    #[must_use]
    pub fn created_at_unix_nanos(&self) -> u64 {
        self.created_at_unix_nanos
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
            SpaceTransactionOperationPayload::Requeue(payload) => payload.namespace_id,
        }
    }

    fn space_id(&self) -> SpaceId {
        match &self.payload {
            SpaceTransactionOperationPayload::Encode(payload) => payload.identity().space(),
            SpaceTransactionOperationPayload::Forget(payload) => payload.space_id,
            SpaceTransactionOperationPayload::Link(payload) => payload.space_id,
            SpaceTransactionOperationPayload::Unlink(payload) => payload.space_id,
            SpaceTransactionOperationPayload::Restore(payload) => payload.space_id,
            SpaceTransactionOperationPayload::Requeue(payload) => payload.space_id,
        }
    }

    fn encode_to_bytes(&self) -> Vec<u8> {
        let (tag, nested) = match &self.payload {
            SpaceTransactionOperationPayload::Encode(payload) => (0, payload.encode_to_bytes()),
            SpaceTransactionOperationPayload::Forget(payload) => {
                (1, WalPayload::Forget(*payload).encode_to_bytes())
            }
            SpaceTransactionOperationPayload::Link(payload) => {
                (2, WalPayload::Link(*payload).encode_to_bytes())
            }
            SpaceTransactionOperationPayload::Unlink(payload) => {
                (3, WalPayload::Unlink(*payload).encode_to_bytes())
            }
            SpaceTransactionOperationPayload::Restore(payload) => {
                (4, WalPayload::RestoreMemory(*payload).encode_to_bytes())
            }
            SpaceTransactionOperationPayload::Requeue(payload) => (5, payload.encode_to_bytes()),
        };
        let mut bytes = Vec::with_capacity(1 + 16 + 32 + 8 + 4 + nested.len());
        bytes.push(tag);
        bytes.extend_from_slice(self.request_id.0.as_bytes());
        bytes.extend_from_slice(&self.request_hash);
        bytes.extend_from_slice(&self.created_at_unix_nanos.to_le_bytes());
        bytes.extend_from_slice(&(nested.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&nested);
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
        let created_at_unix_nanos = reader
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
                    || body.created_at_unix_nanos != created_at_unix_nanos
                {
                    return Err(SpaceTransactionPayloadError::Invalid(
                        "ENCODE wrapper differs from its nested request facts",
                    ));
                }
                SpaceTransactionOperationPayload::Encode(Box::new(payload))
            }
            1 => match WalPayload::decode(WalRecordKind::Forget, nested)
                .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?
            {
                WalPayload::Forget(payload) if payload.request_id == request_id => {
                    SpaceTransactionOperationPayload::Forget(payload)
                }
                _ => {
                    return Err(SpaceTransactionPayloadError::Invalid(
                        "FORGET wrapper differs from its nested request identity",
                    ));
                }
            },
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
            4 => match WalPayload::decode(WalRecordKind::RestoreMemory, nested)
                .map_err(|error| SpaceTransactionPayloadError::Nested(error.to_string()))?
            {
                WalPayload::RestoreMemory(payload) if payload.request_id == request_id => {
                    SpaceTransactionOperationPayload::Restore(payload)
                }
                _ => {
                    return Err(SpaceTransactionPayloadError::Invalid(
                        "RESTORE wrapper differs from its nested request identity",
                    ));
                }
            },
            5 => {
                SpaceTransactionOperationPayload::Requeue(DerivationRequeuePayload::decode(nested)?)
            }
            _ => {
                return Err(SpaceTransactionPayloadError::Invalid(
                    "unknown operation tag",
                ))
            }
        };
        Self::new(request_id, request_hash, created_at_unix_nanos, payload)
    }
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
        if transaction_id.0.is_nil() {
            return Err(SpaceTransactionPayloadError::Invalid("nil transaction ID"));
        }
        if committed_at_unix_nanos == 0 {
            return Err(SpaceTransactionPayloadError::Invalid(
                "zero commit timestamp",
            ));
        }
        let first = members
            .first()
            .ok_or(SpaceTransactionPayloadError::Invalid(
                "empty operation group",
            ))?;
        let local_namespace = first.local_namespace();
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
        let mut encoded_len = MARKER.len() + 1 + 16 * 4 + 8 + 4;
        let mut operations = Vec::new();
        for member in &members {
            if member.created_at_unix_nanos() > committed_at_unix_nanos {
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
        let committed_at_unix_nanos = reader
            .u64_le()
            .map_err(|_| SpaceTransactionPayloadError::Truncated)?;
        let count = reader
            .u32_le()
            .map_err(|_| SpaceTransactionPayloadError::Truncated)? as usize;
        if count == 0 {
            return Err(SpaceTransactionPayloadError::Invalid(
                "empty operation group",
            ));
        }
        if count > MAX_SPACE_TRANSACTION_OPS {
            return Err(SpaceTransactionPayloadError::TooManyOperations(count));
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
        Self::new_group(identity, transaction_id, committed_at_unix_nanos, members)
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wal::payload::{
        EncodePayload, ForgetMode, ForgetPayload, ForgetReason, LinkPayload, RestorePayload,
        UnlinkPayload,
    };
    use crate::wal::record::{DecodeOutcome, Lsn, WalRecord};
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

    fn operation_in_namespace(
        identity: SpaceIdentity,
        namespace_id: NamespaceId,
        memory_slot: u64,
        request_byte: u8,
        sealed_text_len: usize,
    ) -> SpaceEncodePayload {
        let body = EncodePayload {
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
            occurred_at_unix_nanos: None,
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
                .map(SpaceTransactionOperation::created_at_unix_nanos)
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
        assert_eq!(decoded.members()[1].created_at_unix_nanos(), 302);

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
