//! `__space_usage_receipts`: one row per committed usage batch.
//!
//! Key: `namespace u32 | space id (16) | request id (16)`, so a space's
//! receipts are one contiguous range and a purge erases them by that range.
//! Value: `TAG | identity (48) | namespace u32 |
//! request id (16) | origin u8 | batch u64 | digest (32) | lsn u64 |
//! recorded_at u64 | recorded u16 | unknown count u16 | unknown memories (16
//! each)`, big-endian.

use brain_core::{MemoryId, NamespaceId, RequestId, SpaceId};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use super::{
    SpaceUsageAnswer, SpaceUsageBatch, SpaceUsageCorruption, SpaceUsageError, UsageOrigin,
    MAX_RECALL_HIT_MEMORIES,
};

pub const RECEIPTS: TableDefinition<[u8; KEY_LEN], &[u8]> =
    TableDefinition::new("__space_usage_receipts");
const KEY_LEN: usize = 4 + 16 + 16;
const TAG: [u8; 4] = *b"BSUR";
const HEADER_LEN: usize = 4 + 48 + 4 + 16 + 1 + 8 + 32 + 8 + 8 + 2 + 2;
const REQUEST: u8 = 1;
const IMPLICIT: u8 = 2;

/// Durable binding between a usage batch and what it answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceUsageReceipt {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    origin: UsageOrigin,
    digest: [u8; 32],
    lsn: Lsn,
    answer: SpaceUsageAnswer,
}

impl SpaceUsageReceipt {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    #[must_use]
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }
    #[must_use]
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }
    #[must_use]
    pub fn origin(&self) -> UsageOrigin {
        self.origin
    }
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
    /// The LSN of the record that first committed the batch.
    #[must_use]
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }
    #[must_use]
    pub fn answer(&self) -> &SpaceUsageAnswer {
        &self.answer
    }
}

/// Reads a usage receipt only when its owner and request key match the
/// supplied identity.
pub fn read_space_usage_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<Option<SpaceUsageReceipt>, SpaceUsageError> {
    let table = txn.open_table(RECEIPTS)?;
    let row = table.get(key(namespace, identity.space(), request_id))?;
    row.map(|row| decode(row.value(), identity, namespace, request_id))
        .transpose()
}

/// The answer `batch` gave when its request id is already on record with the
/// same origin, batch number and digest; any other content under that id is
/// corruption.
pub fn repeat_answer(
    txn: &WriteTransaction,
    batch: &SpaceUsageBatch,
) -> Result<Option<SpaceUsageAnswer>, SpaceUsageError> {
    let target = &batch.target;
    let table = txn.open_table(RECEIPTS)?;
    let Some(row) = table.get(key(
        target.namespace,
        target.identity.space(),
        batch.request_id,
    ))?
    else {
        return Ok(None);
    };
    let receipt = decode(
        row.value(),
        batch.target.identity,
        batch.target.namespace,
        batch.request_id,
    )?;
    if receipt.origin != batch.origin || receipt.digest != batch.digest {
        return Err(SpaceUsageCorruption::ConflictingRepeat.into());
    }
    Ok(Some(receipt.answer))
}

/// Records that `batch` committed at `lsn`, answering `answer`.
pub fn write(
    txn: &WriteTransaction,
    batch: &SpaceUsageBatch,
    lsn: Lsn,
    answer: &SpaceUsageAnswer,
) -> Result<(), SpaceUsageError> {
    let identity = batch.target.identity;
    let unknown = u16::try_from(answer.unknown.len())
        .expect("a usage batch holds at most MAX_RECALL_HIT_MEMORIES entries");
    let recorded = u16::try_from(answer.recorded)
        .expect("a usage batch holds at most MAX_RECALL_HIT_MEMORIES");
    let mut bytes = Vec::with_capacity(HEADER_LEN + 16 * answer.unknown.len());
    bytes.extend_from_slice(&TAG);
    bytes.extend_from_slice(identity.namespace().as_bytes());
    bytes.extend_from_slice(identity.space().0.as_bytes());
    bytes.extend_from_slice(identity.generation().as_bytes());
    bytes.extend_from_slice(&batch.target.namespace.raw().to_be_bytes());
    bytes.extend_from_slice(&<[u8; 16]>::from(batch.request_id));
    let (kind, number) = match batch.origin {
        UsageOrigin::Request { .. } => (REQUEST, 0),
        UsageOrigin::Implicit { batch } => (IMPLICIT, batch),
    };
    bytes.push(kind);
    bytes.extend_from_slice(&number.to_be_bytes());
    bytes.extend_from_slice(&batch.digest);
    bytes.extend_from_slice(&lsn.raw().to_be_bytes());
    bytes.extend_from_slice(&answer.recorded_at_unix_nanos.to_be_bytes());
    bytes.extend_from_slice(&recorded.to_be_bytes());
    bytes.extend_from_slice(&unknown.to_be_bytes());
    for memory in &answer.unknown {
        bytes.extend_from_slice(&memory.to_be_bytes());
    }
    let mut table = txn.open_table(RECEIPTS)?;
    table.insert(
        key(batch.target.namespace, identity.space(), batch.request_id),
        bytes.as_slice(),
    )?;
    Ok(())
}

fn key(namespace: NamespaceId, space: SpaceId, request_id: RequestId) -> [u8; KEY_LEN] {
    let mut key = [0u8; KEY_LEN];
    key[..4].copy_from_slice(&namespace.raw().to_be_bytes());
    key[4..20].copy_from_slice(space.0.as_bytes());
    key[20..].copy_from_slice(&<[u8; 16]>::from(request_id));
    key
}

fn decode(
    bytes: &[u8],
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<SpaceUsageReceipt, SpaceUsageError> {
    let encoding = SpaceUsageCorruption::ReceiptEncoding;
    if bytes.len() < HEADER_LEN || bytes[..4] != TAG {
        return Err(encoding.into());
    }
    let field = |range: std::ops::Range<usize>| &bytes[range];
    let uuid =
        |range| uuid::Uuid::from_bytes(field(range).try_into().expect("fixed receipt range"));
    let u64_at =
        |at: usize| u64::from_be_bytes(field(at..at + 8).try_into().expect("fixed receipt range"));
    let u16_at =
        |at: usize| u16::from_be_bytes(field(at..at + 2).try_into().expect("fixed receipt range"));
    let owner = SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes(
            field(4..20).try_into().expect("fixed receipt range"),
        ),
        brain_core::SpaceId(uuid(20..36)),
        uuid(36..52),
    )
    .map_err(|_| encoding)?;
    let stored_namespace = NamespaceId::from(u32::from_be_bytes(
        field(52..56).try_into().expect("fixed receipt range"),
    ));
    if owner != identity || stored_namespace != namespace {
        return Err(SpaceUsageCorruption::WrongOwner.into());
    }
    if field(56..72) != <[u8; 16]>::from(request_id).as_slice() {
        return Err(SpaceUsageCorruption::RequestKeyMismatch.into());
    }
    let batch = u64_at(73);
    let digest: [u8; 32] = field(81..113).try_into().expect("fixed receipt range");
    let origin = match (bytes[72], batch) {
        (REQUEST, 0) => UsageOrigin::Request {
            request_id: request_id.into(),
            request_digest: digest,
        },
        (IMPLICIT, batch) => UsageOrigin::Implicit { batch },
        _ => return Err(encoding.into()),
    };
    let lsn = Lsn(u64_at(113));
    let recorded_at_unix_nanos = u64_at(121);
    let recorded = u16_at(129);
    let unknown_len = usize::from(u16_at(131));
    let total = usize::from(recorded) + unknown_len;
    if digest == [0; 32]
        || lsn.raw() == 0
        || recorded_at_unix_nanos == 0
        || total == 0
        || total > MAX_RECALL_HIT_MEMORIES
        || bytes.len() != HEADER_LEN + 16 * unknown_len
    {
        return Err(encoding.into());
    }
    let unknown = bytes[HEADER_LEN..]
        .as_chunks::<16>()
        .0
        .iter()
        .map(|chunk| MemoryId::from_be_bytes(*chunk))
        .collect();
    Ok(SpaceUsageReceipt {
        identity: owner,
        namespace: stored_namespace,
        request_id,
        origin,
        digest,
        lsn,
        answer: SpaceUsageAnswer {
            recorded: u32::from(recorded),
            unknown,
            recorded_at_unix_nanos,
        },
    })
}
