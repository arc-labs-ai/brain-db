//! Durable exact-generation responses for native transaction commits.
//!
//! Receipts live in one generation's records file and are keyed by
//! transaction id, with `__space_txn_receipts_by_lsn` ordering them by
//! `lsn | transaction id`. The store retains at most
//! [`MAX_SPACE_TXN_RECEIPTS`] transactions. A keyed admin response expires
//! with the transaction that recorded it. The records file holds one space.

use brain_core::{MemoryId, RequestId, SpaceId, TxnId};
use brain_storage::wal::payload::SpaceTransactionPayload;
use brain_storage::{wal::Lsn, SpaceIdentity};
use redb::{
    MultimapTableDefinition, ReadTransaction, ReadableTable, ReadableTableMetadata,
    TableDefinition, WriteTransaction,
};
use std::ops::Range;

const RECEIPTS: TableDefinition<&[u8; 16], &[u8]> = TableDefinition::new("__space_txn_receipts");
const ORDER: TableDefinition<&[u8; 24], [u8; 16]> =
    TableDefinition::new("__space_txn_receipts_by_lsn");
const ADMIN_RECEIPTS: TableDefinition<&[u8; 16], [u8; 57]> =
    TableDefinition::new("__space_admin_receipts");
const ADMIN_BY_TRANSACTION: MultimapTableDefinition<&[u8; 16], [u8; 16]> =
    MultimapTableDefinition::new("__space_admin_receipts_by_transaction");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceAdminOperation {
    Restore,
    Reextract,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceAdminResponse {
    Restored(MemoryId),
    AlreadyActive(MemoryId),
    Queued { memory_id: MemoryId, write_lsn: u64 },
    AlreadyExtracted { memory_id: MemoryId, write_lsn: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceAdminReceiptLookup {
    Match(SpaceAdminResponse),
    Mismatch,
    Absent,
}

#[cfg(target_os = "linux")]
impl SpaceAdminResponse {
    fn encode(self, hash: [u8; 32]) -> [u8; 57] {
        let (tag, memory, lsn) = match self {
            Self::Restored(id) => (0, id, 0),
            Self::AlreadyActive(id) => (1, id, 0),
            Self::Queued {
                memory_id,
                write_lsn,
            } => (2, memory_id, write_lsn),
            Self::AlreadyExtracted {
                memory_id,
                write_lsn,
            } => (3, memory_id, write_lsn),
        };
        let mut bytes = [0; 57];
        bytes[0] = tag;
        bytes[1..33].copy_from_slice(&hash);
        bytes[33..49].copy_from_slice(&memory.to_be_bytes());
        bytes[49..].copy_from_slice(&lsn.to_le_bytes());
        bytes
    }
}

fn match_admin_receipt(
    bytes: [u8; 57],
    operation: SpaceAdminOperation,
    hash: [u8; 32],
) -> Result<SpaceAdminReceiptLookup, SpaceTxnReceiptError> {
    let memory_id = MemoryId::from_be_bytes(bytes[33..49].try_into().unwrap());
    let write_lsn = u64::from_le_bytes(bytes[49..].try_into().unwrap());
    let (stored_op, response) = match bytes[0] {
        0 if write_lsn == 0 => (
            SpaceAdminOperation::Restore,
            SpaceAdminResponse::Restored(memory_id),
        ),
        1 if write_lsn == 0 => (
            SpaceAdminOperation::Restore,
            SpaceAdminResponse::AlreadyActive(memory_id),
        ),
        2 => (
            SpaceAdminOperation::Reextract,
            SpaceAdminResponse::Queued {
                memory_id,
                write_lsn,
            },
        ),
        3 => (
            SpaceAdminOperation::Reextract,
            SpaceAdminResponse::AlreadyExtracted {
                memory_id,
                write_lsn,
            },
        ),
        _ => return Err(SpaceTxnReceiptError::InvalidEncoding),
    };
    Ok(if operation == stored_op && bytes[1..33] == hash {
        SpaceAdminReceiptLookup::Match(response)
    } else {
        SpaceAdminReceiptLookup::Mismatch
    })
}

/// Look up an admin response in the read snapshot of its exact generation.
pub fn read_space_admin_receipt(
    txn: &ReadTransaction,
    key: RequestId,
    operation: SpaceAdminOperation,
    hash: [u8; 32],
) -> Result<SpaceAdminReceiptLookup, SpaceTxnReceiptError> {
    match txn.open_table(ADMIN_RECEIPTS)?.get(key.0.as_bytes())? {
        Some(value) => match_admin_receipt(value.value(), operation, hash),
        None => Ok(SpaceAdminReceiptLookup::Absent),
    }
}

#[cfg(target_os = "linux")]
pub fn admin_receipt_already_applied(
    txn: &WriteTransaction,
    key: RequestId,
    operation: SpaceAdminOperation,
    hash: [u8; 32],
) -> Result<bool, SpaceTxnReceiptError> {
    let table = txn.open_table(ADMIN_RECEIPTS)?;
    let Some(value) = table.get(key.0.as_bytes())? else {
        return Ok(false);
    };
    match match_admin_receipt(value.value(), operation, hash)? {
        SpaceAdminReceiptLookup::Match(_) => Ok(true),
        SpaceAdminReceiptLookup::Mismatch => Err(SpaceTxnReceiptError::Conflict),
        SpaceAdminReceiptLookup::Absent => Ok(false),
    }
}

#[cfg(target_os = "linux")]
pub fn insert_space_admin_receipt(
    txn: &WriteTransaction,
    parent: TxnId,
    key: RequestId,
    hash: [u8; 32],
    response: SpaceAdminResponse,
) -> Result<(), SpaceTxnReceiptError> {
    if txn
        .open_table(RECEIPTS)?
        .get(parent.0.as_bytes())?
        .is_some()
    {
        txn.open_table(ADMIN_RECEIPTS)?
            .insert(key.0.as_bytes(), response.encode(hash))?;
        txn.open_multimap_table(ADMIN_BY_TRANSACTION)?
            .insert(parent.0.as_bytes(), *key.0.as_bytes())?;
    }
    Ok(())
}

const TAG: [u8; 4] = *b"BTXR";
const ENCODED_LENGTH: usize = 4 + 16 + 16 + 16 + 16 + 32 + 8 + 8 + 4;
const NAMESPACE: Range<usize> = 4..20;
const SPACE: Range<usize> = 20..36;
const GENERATION: Range<usize> = 36..52;
const TRANSACTION_ID: Range<usize> = 52..68;
const DIGEST: Range<usize> = 68..100;
const LSN: Range<usize> = 100..108;
const COMMITTED_AT: Range<usize> = 108..116;
const OPERATIONS: Range<usize> = 116..120;

/// Maximum retained terminal transaction responses in one generation.
pub const MAX_SPACE_TXN_RECEIPTS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceTxnReceiptInsert {
    Inserted,
    ExactRepeat,
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceTxnReceiptError {
    #[error("transaction receipt requires a non-nil transaction ID")]
    NilTransactionId,
    #[error("transaction receipt requires a non-zero payload digest")]
    MissingPayloadDigest,
    #[error("transaction receipt requires a committed WAL sequence")]
    MissingLsn,
    #[error("transaction receipt requires a commit timestamp")]
    MissingCommitTime,
    #[error("transaction receipt requires at least one applied operation")]
    EmptyTransaction,
    #[error("transaction receipt has an invalid fixed encoding")]
    InvalidEncoding,
    #[error("transaction receipt operation count exceeds u32")]
    OperationCountOverflow,
    #[error("transaction receipt belongs to another exact generation")]
    WrongOwner,
    #[error("transaction receipt key differs from its value")]
    TransactionKeyMismatch,
    #[error("transaction receipt is missing its ordered LSN index entry")]
    MissingOrderIndex,
    #[error("transaction receipt ordered index points to another transaction")]
    OrderIndexMismatch,
    #[error("transaction receipt conflicts with the existing committed result")]
    Conflict,
    #[error("transaction receipt table: {0}")]
    Table(#[from] redb::TableError),
    #[error("transaction receipt storage: {0}")]
    Storage(#[from] redb::StorageError),
}

/// Immutable terminal response for one transaction in one physical generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceTxnReceipt {
    identity: SpaceIdentity,
    transaction_id: TxnId,
    payload_digest: [u8; 32],
    lsn: Lsn,
    committed_at_unix_nanos: u64,
    operations_applied: u32,
}

impl SpaceTxnReceipt {
    /// Build the terminal receipt from the same canonical WAL facts used by
    /// both transaction application and pending-repair verification.
    pub fn from_transaction(
        identity: SpaceIdentity,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
    ) -> Result<Self, SpaceTxnReceiptError> {
        if transaction.identity() != identity {
            return Err(SpaceTxnReceiptError::WrongOwner);
        }
        let operations_applied = u32::try_from(transaction.members().len())
            .map_err(|_| SpaceTxnReceiptError::OperationCountOverflow)?;
        Self::new(
            identity,
            transaction.transaction_id(),
            *blake3::hash(&transaction.encode_to_bytes()).as_bytes(),
            lsn,
            transaction.committed_at_unix_nanos(),
            operations_applied,
        )
    }

    pub fn new(
        identity: SpaceIdentity,
        transaction_id: TxnId,
        payload_digest: [u8; 32],
        lsn: Lsn,
        committed_at_unix_nanos: u64,
        operations_applied: u32,
    ) -> Result<Self, SpaceTxnReceiptError> {
        if transaction_id.0.is_nil() {
            return Err(SpaceTxnReceiptError::NilTransactionId);
        }
        if payload_digest == [0; 32] {
            return Err(SpaceTxnReceiptError::MissingPayloadDigest);
        }
        if lsn.raw() == 0 {
            return Err(SpaceTxnReceiptError::MissingLsn);
        }
        if committed_at_unix_nanos == 0 {
            return Err(SpaceTxnReceiptError::MissingCommitTime);
        }
        if operations_applied == 0 {
            return Err(SpaceTxnReceiptError::EmptyTransaction);
        }
        Ok(Self {
            identity,
            transaction_id,
            payload_digest,
            lsn,
            committed_at_unix_nanos,
            operations_applied,
        })
    }

    #[must_use]
    pub fn identity(self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn transaction_id(self) -> TxnId {
        self.transaction_id
    }

    #[must_use]
    pub fn payload_digest(self) -> [u8; 32] {
        self.payload_digest
    }

    #[must_use]
    pub fn lsn(self) -> Lsn {
        self.lsn
    }

    #[must_use]
    pub fn committed_at_unix_nanos(self) -> u64 {
        self.committed_at_unix_nanos
    }

    #[must_use]
    pub fn operations_applied(self) -> u32 {
        self.operations_applied
    }

    #[must_use]
    pub fn order_key(self) -> [u8; 24] {
        let mut key = [0; 24];
        key[..8].copy_from_slice(&self.lsn.raw().to_be_bytes());
        key[8..].copy_from_slice(self.transaction_id.0.as_bytes());
        key
    }

    #[must_use]
    pub fn encode(self) -> [u8; ENCODED_LENGTH] {
        let mut bytes = [0; ENCODED_LENGTH];
        bytes[..4].copy_from_slice(&TAG);
        bytes[NAMESPACE].copy_from_slice(self.identity.namespace().as_bytes());
        bytes[SPACE].copy_from_slice(self.identity.space().0.as_bytes());
        bytes[GENERATION].copy_from_slice(self.identity.generation().as_bytes());
        bytes[TRANSACTION_ID].copy_from_slice(self.transaction_id.0.as_bytes());
        bytes[DIGEST].copy_from_slice(&self.payload_digest);
        bytes[LSN].copy_from_slice(&self.lsn.raw().to_le_bytes());
        bytes[COMMITTED_AT].copy_from_slice(&self.committed_at_unix_nanos.to_le_bytes());
        bytes[OPERATIONS].copy_from_slice(&self.operations_applied.to_le_bytes());
        bytes
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceTxnReceiptError> {
        if bytes.len() != ENCODED_LENGTH || bytes[..4] != TAG {
            return Err(SpaceTxnReceiptError::InvalidEncoding);
        }
        let identity = SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes(bytes[NAMESPACE].try_into().unwrap()),
            SpaceId::from(<[u8; 16]>::try_from(&bytes[SPACE]).unwrap()),
            uuid::Uuid::from_bytes(bytes[GENERATION].try_into().unwrap()),
        )
        .map_err(|_| SpaceTxnReceiptError::InvalidEncoding)?;
        Self::new(
            identity,
            TxnId(uuid::Uuid::from_bytes(
                bytes[TRANSACTION_ID].try_into().unwrap(),
            )),
            bytes[DIGEST].try_into().unwrap(),
            Lsn(u64::from_le_bytes(bytes[LSN].try_into().unwrap())),
            u64::from_le_bytes(bytes[COMMITTED_AT].try_into().unwrap()),
            u32::from_le_bytes(bytes[OPERATIONS].try_into().unwrap()),
        )
    }
}

/// Read a receipt only from the exact generation records database.
pub fn read_space_txn_receipt(
    transaction: &ReadTransaction,
    identity: SpaceIdentity,
    transaction_id: TxnId,
) -> Result<Option<SpaceTxnReceipt>, SpaceTxnReceiptError> {
    read_space_txn_receipt_with_policy(
        transaction,
        identity,
        transaction_id,
        OrderedIndexPolicy::Membership,
    )
}

/// Read a terminal receipt and require its ordered LSN entry to point back to
/// the same transaction. Pending-repair proof uses this stricter lookup.
pub fn read_space_txn_receipt_for_repair(
    transaction: &ReadTransaction,
    identity: SpaceIdentity,
    transaction_id: TxnId,
) -> Result<Option<SpaceTxnReceipt>, SpaceTxnReceiptError> {
    read_space_txn_receipt_with_policy(
        transaction,
        identity,
        transaction_id,
        OrderedIndexPolicy::ExactValue,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OrderedIndexPolicy {
    Membership,
    ExactValue,
}

fn read_space_txn_receipt_with_policy(
    transaction: &ReadTransaction,
    identity: SpaceIdentity,
    transaction_id: TxnId,
    policy: OrderedIndexPolicy,
) -> Result<Option<SpaceTxnReceipt>, SpaceTxnReceiptError> {
    let table = transaction.open_table(RECEIPTS)?;
    let Some(value) = table.get(transaction_id.0.as_bytes())? else {
        return Ok(None);
    };
    let receipt = SpaceTxnReceipt::decode(value.value())?;
    if receipt.transaction_id != transaction_id {
        return Err(SpaceTxnReceiptError::TransactionKeyMismatch);
    }
    if receipt.identity != identity {
        return Err(SpaceTxnReceiptError::WrongOwner);
    }
    let ordered = transaction.open_table(ORDER)?;
    let Some(indexed_transaction) = ordered.get(&receipt.order_key())? else {
        return Err(SpaceTxnReceiptError::MissingOrderIndex);
    };
    if policy == OrderedIndexPolicy::ExactValue
        && indexed_transaction.value() != *transaction_id.0.as_bytes()
    {
        return Err(SpaceTxnReceiptError::OrderIndexMismatch);
    }
    Ok(Some(receipt))
}

/// The LSN below which this generation has evicted transaction receipts.
///
/// Receipts are evicted only once the retained set is full, lowest LSN first,
/// so a full set proves every committed transaction below its lowest LSN may
/// have lost its receipt. `None` means nothing has been evicted.
pub fn space_txn_receipt_eviction_floor(
    transaction: &ReadTransaction,
) -> Result<Option<Lsn>, SpaceTxnReceiptError> {
    let ordered = transaction.open_table(ORDER)?;
    if ordered.len()? < MAX_SPACE_TXN_RECEIPTS as u64 {
        return Ok(None);
    }
    let Some((lowest, _)) = ordered.first()? else {
        return Ok(None);
    };
    let mut lsn = [0; 8];
    lsn.copy_from_slice(&lowest.value()[..8]);
    Ok(Some(Lsn(u64::from_be_bytes(lsn))))
}

/// Creates the receipt tables and indexes for a new generation.
pub fn materialize_space_txn_receipts(txn: &WriteTransaction) -> Result<(), redb::TableError> {
    txn.open_table(RECEIPTS)?;
    txn.open_table(ORDER)?;
    txn.open_table(ADMIN_RECEIPTS)?;
    txn.open_multimap_table(ADMIN_BY_TRANSACTION)?;
    Ok(())
}

/// Insert a terminal response and keep the per-generation receipt set bounded.
/// The caller commits this with the transaction's data and recovery checkpoint.
pub fn insert_space_txn_receipt(
    transaction: &WriteTransaction,
    receipt: SpaceTxnReceipt,
) -> Result<SpaceTxnReceiptInsert, SpaceTxnReceiptError> {
    let key = *receipt.transaction_id.0.as_bytes();
    {
        let mut receipts = transaction.open_table(RECEIPTS)?;
        if let Some(existing) = receipts.get(&key)? {
            let existing = SpaceTxnReceipt::decode(existing.value())?;
            if existing == receipt {
                let ordered = transaction.open_table(ORDER)?;
                if ordered.get(&receipt.order_key())?.is_none() {
                    return Err(SpaceTxnReceiptError::MissingOrderIndex);
                }
                return Ok(SpaceTxnReceiptInsert::ExactRepeat);
            }
            return Err(SpaceTxnReceiptError::Conflict);
        }
        receipts.insert(&key, receipt.encode().as_slice())?;
    }
    {
        let mut ordered = transaction.open_table(ORDER)?;
        if ordered.get(&receipt.order_key())?.is_some() {
            return Err(SpaceTxnReceiptError::Conflict);
        }
        ordered.insert(&receipt.order_key(), key)?;
        while ordered.len()? > MAX_SPACE_TXN_RECEIPTS as u64 {
            let (old_order, old_transaction) = {
                let Some((old_order, old_transaction)) = ordered.first()? else {
                    return Err(SpaceTxnReceiptError::MissingOrderIndex);
                };
                (*old_order.value(), old_transaction.value())
            };
            ordered.remove(&old_order)?;
            drop(ordered);
            transaction.open_table(RECEIPTS)?.remove(&old_transaction)?;
            let mut index = transaction.open_multimap_table(ADMIN_BY_TRANSACTION)?;
            let mut admin = transaction.open_table(ADMIN_RECEIPTS)?;
            for key in index.remove_all(&old_transaction)? {
                admin.remove(&key?.value())?;
            }
            ordered = transaction.open_table(ORDER)?;
        }
    }
    Ok(SpaceTxnReceiptInsert::Inserted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(space: u8, generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([0xA1; 16]),
            SpaceId::from([space; 16]),
            uuid::Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn receipt(identity: SpaceIdentity, id: u8) -> SpaceTxnReceipt {
        SpaceTxnReceipt::new(
            identity,
            TxnId(uuid::Uuid::from_bytes([id; 16])),
            [0xB2; 32],
            Lsn(7),
            99,
            3,
        )
        .unwrap()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_keyed_admin_receipt_expires_with_parent() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let owner = identity(1, 2);
        let parent = receipt(owner, 3);
        let key = RequestId::from([4; 16]);
        let hash = [0xA5; 32];
        let response = SpaceAdminResponse::AlreadyExtracted {
            memory_id: MemoryId::pack(7, 1, 1),
            write_lsn: 5,
        };
        let write = db.write_txn().unwrap();
        insert_space_txn_receipt(&write, parent).unwrap();
        insert_space_admin_receipt(&write, parent.transaction_id(), key, hash, response).unwrap();
        write.commit().unwrap();

        let lookup = || {
            read_space_admin_receipt(
                &db.read_txn().unwrap(),
                key,
                SpaceAdminOperation::Reextract,
                hash,
            )
            .unwrap()
        };
        assert_eq!(lookup(), SpaceAdminReceiptLookup::Match(response));

        let write = db.write_txn().unwrap();
        for index in 0..MAX_SPACE_TXN_RECEIPTS {
            let newer = SpaceTxnReceipt::new(
                owner,
                TxnId(uuid::Uuid::from_u128(index as u128 + 1)),
                [0xB2; 32],
                Lsn(8 + index as u64),
                100,
                1,
            )
            .unwrap();
            insert_space_txn_receipt(&write, newer).unwrap();
        }
        write.commit().unwrap();
        assert_eq!(lookup(), SpaceAdminReceiptLookup::Absent);
    }

    #[test]
    fn space_txn_receipt_round_trips_fixed_fields() {
        let expected = receipt(identity(1, 2), 3);
        assert_eq!(
            SpaceTxnReceipt::decode(&expected.encode()).unwrap(),
            expected
        );
        assert!(SpaceTxnReceipt::decode(&expected.encode()[..119]).is_err());
    }

    #[test]
    fn space_txn_receipt_rejects_invalid_terminal_facts() {
        let owner = identity(1, 2);
        let transaction_id = TxnId(uuid::Uuid::from_bytes([3; 16]));
        for (digest, lsn, time, operations, expected) in [
            ([0; 32], Lsn(7), 99, 3, "digest"),
            ([0xB2; 32], Lsn(0), 99, 3, "lsn"),
            ([0xB2; 32], Lsn(7), 0, 3, "time"),
            ([0xB2; 32], Lsn(7), 99, 0, "operations"),
        ] {
            let result = SpaceTxnReceipt::new(owner, transaction_id, digest, lsn, time, operations);
            assert!(result.is_err(), "invalid {expected} must be refused");
        }
        assert!(
            SpaceTxnReceipt::new(owner, TxnId(uuid::Uuid::nil()), [0xB2; 32], Lsn(7), 99, 1)
                .is_err()
        );
    }

    #[test]
    fn space_txn_receipt_table_is_scoped_to_its_generation() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let expected = receipt(identity(1, 2), 3);
        let write = db.write_txn().unwrap();
        write
            .open_table(RECEIPTS)
            .unwrap()
            .insert(
                expected.transaction_id.0.as_bytes(),
                expected.encode().as_slice(),
            )
            .unwrap();
        write
            .open_table(ORDER)
            .unwrap()
            .insert(&expected.order_key(), *expected.transaction_id.0.as_bytes())
            .unwrap();
        write.commit().unwrap();
        let read = db.read_txn().unwrap();
        assert_eq!(
            read_space_txn_receipt(&read, expected.identity(), expected.transaction_id()).unwrap(),
            Some(expected)
        );
        assert!(matches!(
            read_space_txn_receipt(&read, identity(9, 8), expected.transaction_id()),
            Err(SpaceTxnReceiptError::WrongOwner)
        ));
        drop(db);
    }

    #[test]
    fn space_txn_receipt_lookup_rejects_missing_order_entry() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let expected = receipt(identity(1, 2), 4);
        let write = db.write_txn().unwrap();
        write
            .open_table(RECEIPTS)
            .unwrap()
            .insert(
                expected.transaction_id.0.as_bytes(),
                expected.encode().as_slice(),
            )
            .unwrap();
        write.open_table(ORDER).unwrap();
        write.commit().unwrap();
        let read = db.read_txn().unwrap();
        assert!(matches!(
            read_space_txn_receipt(&read, expected.identity(), expected.transaction_id()),
            Err(SpaceTxnReceiptError::MissingOrderIndex)
        ));
    }

    #[test]
    fn space_txn_repair_proof_rejects_an_order_index_for_another_transaction() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let expected = receipt(identity(1, 2), 4);
        let write = db.write_txn().unwrap();
        write
            .open_table(RECEIPTS)
            .unwrap()
            .insert(
                expected.transaction_id.0.as_bytes(),
                expected.encode().as_slice(),
            )
            .unwrap();
        write
            .open_table(ORDER)
            .unwrap()
            .insert(&expected.order_key(), [0xA5; 16])
            .unwrap();
        write.commit().unwrap();
        let read = db.read_txn().unwrap();
        assert_eq!(
            read_space_txn_receipt(&read, expected.identity(), expected.transaction_id()).unwrap(),
            Some(expected)
        );
        assert!(matches!(
            read_space_txn_receipt_for_repair(
                &read,
                expected.identity(),
                expected.transaction_id()
            ),
            Err(SpaceTxnReceiptError::OrderIndexMismatch)
        ));
    }

    #[test]
    fn space_txn_receipt_insert_is_idempotent_and_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let owner = identity(1, 2);
        let write = db.write_txn().unwrap();
        let first = SpaceTxnReceipt::new(
            owner,
            TxnId(uuid::Uuid::from_u128(1)),
            [0xB2; 32],
            Lsn(1),
            99,
            1,
        )
        .unwrap();
        assert_eq!(
            insert_space_txn_receipt(&write, first).unwrap(),
            SpaceTxnReceiptInsert::Inserted
        );
        assert_eq!(
            insert_space_txn_receipt(&write, first).unwrap(),
            SpaceTxnReceiptInsert::ExactRepeat
        );
        for index in 2..=(MAX_SPACE_TXN_RECEIPTS as u128 + 1) {
            let receipt = SpaceTxnReceipt::new(
                owner,
                TxnId(uuid::Uuid::from_u128(index)),
                [0xB2; 32],
                Lsn(index as u64),
                100 + index as u64,
                1,
            )
            .unwrap();
            insert_space_txn_receipt(&write, receipt).unwrap();
        }
        write.commit().unwrap();

        let read = db.read_txn().unwrap();
        assert_eq!(
            read_space_txn_receipt(&read, owner, first.transaction_id()).unwrap(),
            None
        );
        assert_eq!(
            space_txn_receipt_eviction_floor(&read).unwrap(),
            Some(Lsn(2))
        );
        let newest = TxnId(uuid::Uuid::from_u128(MAX_SPACE_TXN_RECEIPTS as u128 + 1));
        assert!(read_space_txn_receipt(&read, owner, newest)
            .unwrap()
            .is_some());
        assert_eq!(
            read.open_table(ORDER).unwrap().len().unwrap(),
            MAX_SPACE_TXN_RECEIPTS as u64
        );
    }

    #[test]
    fn space_txn_receipt_reads_on_a_fresh_store_are_empty() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let read = db.read_txn().unwrap();
        let transaction_id = TxnId(uuid::Uuid::from_bytes([3; 16]));
        assert_eq!(
            read_space_txn_receipt(&read, identity(1, 2), transaction_id).unwrap(),
            None
        );
        assert_eq!(
            read_space_txn_receipt_for_repair(&read, identity(1, 2), transaction_id).unwrap(),
            None
        );
        assert_eq!(space_txn_receipt_eviction_floor(&read).unwrap(), None);
    }
}
