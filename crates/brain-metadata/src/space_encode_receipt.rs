//! Durable success facts for a native memory insert, stored with its memory row.

use std::ops::Range;

use brain_core::{MemoryId, NamespaceId, RequestId, SpaceId};
use brain_storage::{wal::Lsn, NamespaceUuid, SpaceIdentity};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

const RECEIPTS: TableDefinition<&[u8; 16], &[u8]> = TableDefinition::new("__space_encode_receipts");

const TAG: [u8; 4] = *b"BENC";
const NAMESPACE: Range<usize> = 4..20;
const SPACE: Range<usize> = 20..36;
const GENERATION: Range<usize> = 36..52;
const LOCAL_NAMESPACE: Range<usize> = 52..56;
const REQUEST_ID: Range<usize> = 56..72;
const DIGEST: Range<usize> = 72..104;
const OPERATION_TIME: Range<usize> = 104..112;
const LSN: Range<usize> = 112..120;
const MEMORY_ID: Range<usize> = 120..136;
const ENCODED_LENGTH: usize = MEMORY_ID.end;

#[derive(Debug, thiserror::Error)]
pub enum SpaceEncodeReceiptError {
    #[error("space ENCODE receipts require a user namespace")]
    SystemNamespace,
    #[error("space ENCODE receipt memory belongs to another local namespace")]
    MemoryNamespaceMismatch,
    #[error("space ENCODE receipt requires a canonical allocated memory identifier")]
    InvalidMemoryId,
    #[error("space ENCODE receipt requires the canonical request digest")]
    MissingRequestDigest,
    #[error("space ENCODE receipt requires the actual WAL sequence number")]
    MissingLsn,
    #[error("space ENCODE receipt has an invalid encoding")]
    InvalidEncoding,
    #[error("space ENCODE receipt belongs to another records owner")]
    WrongOwner,
    #[error("space ENCODE receipt request does not match its table key")]
    RequestKeyMismatch,
    #[error("space ENCODE receipt conflicts with the existing committed result")]
    Conflict,
    #[error("space ENCODE receipt table: {0}")]
    Table(#[from] redb::TableError),
    #[error("space ENCODE receipt storage: {0}")]
    Storage(#[from] redb::StorageError),
}

/// Immutable success facts. The caller commits them together with the memory
/// row and acknowledges only after that transaction succeeds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceEncodeReceipt {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    operation_time_unix_nanos: u64,
    lsn: Lsn,
    memory_id: MemoryId,
}

impl SpaceEncodeReceipt {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        request_id: RequestId,
        request_digest: [u8; 32],
        operation_time_unix_nanos: u64,
        lsn: Lsn,
        memory_id: MemoryId,
    ) -> Result<Self, SpaceEncodeReceiptError> {
        use SpaceEncodeReceiptError as Error;

        if namespace.is_system() {
            return Err(Error::SystemNamespace);
        }
        if memory_id.version() == 0 || memory_id.reserved() != 0 {
            return Err(Error::InvalidMemoryId);
        }
        if memory_id.namespace() != namespace {
            return Err(Error::MemoryNamespaceMismatch);
        }
        if request_digest == [0; 32] {
            return Err(Error::MissingRequestDigest);
        }
        if lsn == Lsn::ZERO {
            return Err(Error::MissingLsn);
        }
        Ok(Self {
            identity,
            namespace,
            request_id,
            request_digest,
            operation_time_unix_nanos,
            lsn,
            memory_id,
        })
    }

    #[must_use]
    pub const fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub const fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    #[must_use]
    pub const fn request_id(&self) -> RequestId {
        self.request_id
    }

    #[must_use]
    pub const fn request_digest(&self) -> &[u8; 32] {
        &self.request_digest
    }

    #[must_use]
    pub const fn operation_time_unix_nanos(&self) -> u64 {
        self.operation_time_unix_nanos
    }

    #[must_use]
    pub const fn lsn(&self) -> Lsn {
        self.lsn
    }

    #[must_use]
    pub const fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    fn require_owner(
        &self,
        identity: SpaceIdentity,
        namespace: NamespaceId,
    ) -> Result<(), SpaceEncodeReceiptError> {
        if self.identity != identity || self.namespace != namespace {
            return Err(SpaceEncodeReceiptError::WrongOwner);
        }
        Ok(())
    }

    fn encode(&self) -> [u8; ENCODED_LENGTH] {
        let mut bytes = [0; ENCODED_LENGTH];
        bytes[..TAG.len()].copy_from_slice(&TAG);
        bytes[NAMESPACE].copy_from_slice(self.identity.namespace().as_bytes());
        bytes[SPACE].copy_from_slice(self.identity.space().0.as_bytes());
        bytes[GENERATION].copy_from_slice(self.identity.generation().as_bytes());
        bytes[LOCAL_NAMESPACE].copy_from_slice(&self.namespace.raw().to_le_bytes());
        bytes[REQUEST_ID].copy_from_slice(self.request_id.0.as_bytes());
        bytes[DIGEST].copy_from_slice(&self.request_digest);
        bytes[OPERATION_TIME].copy_from_slice(&self.operation_time_unix_nanos.to_le_bytes());
        bytes[LSN].copy_from_slice(&self.lsn.raw().to_le_bytes());
        bytes[MEMORY_ID].copy_from_slice(&self.memory_id.to_be_bytes());
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, SpaceEncodeReceiptError> {
        use SpaceEncodeReceiptError as Error;

        if bytes.len() != ENCODED_LENGTH || !bytes.starts_with(&TAG) {
            return Err(Error::InvalidEncoding);
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(field(bytes, NAMESPACE)),
            SpaceId::from(field(bytes, SPACE)),
            SpaceId::from(field(bytes, GENERATION)).0,
        )
        .map_err(|_| Error::InvalidEncoding)?;
        Self::new(
            identity,
            NamespaceId::from(u32::from_le_bytes(field(bytes, LOCAL_NAMESPACE))),
            RequestId::from(field(bytes, REQUEST_ID)),
            field(bytes, DIGEST),
            u64::from_le_bytes(field(bytes, OPERATION_TIME)),
            Lsn(u64::from_le_bytes(field(bytes, LSN))),
            MemoryId::from_be_bytes(field(bytes, MEMORY_ID)),
        )
    }
}

fn field<const N: usize>(bytes: &[u8], range: Range<usize>) -> [u8; N] {
    bytes[range].try_into().expect("fixed receipt field width")
}

fn check_stored_receipt(
    bytes: &[u8],
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<SpaceEncodeReceipt, SpaceEncodeReceiptError> {
    let receipt = SpaceEncodeReceipt::decode(bytes)?;
    receipt.require_owner(identity, namespace)?;
    if receipt.request_id != request_id {
        return Err(SpaceEncodeReceiptError::RequestKeyMismatch);
    }
    Ok(receipt)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpaceEncodeReceiptInsert {
    Inserted,
    ExactRepeat,
}

/// Insert in the caller's transaction on its admitted exact records store.
/// An existing request must match every committed field before it is reused.
pub fn insert_space_encode_receipt(
    txn: &WriteTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    receipt: &SpaceEncodeReceipt,
) -> Result<SpaceEncodeReceiptInsert, SpaceEncodeReceiptError> {
    receipt.require_owner(identity, namespace)?;
    let key: [u8; 16] = receipt.request_id.into();
    let mut table = txn.open_table(RECEIPTS)?;
    if let Some(bytes) = table.get(&key)? {
        let stored = check_stored_receipt(bytes.value(), identity, namespace, receipt.request_id)?;
        return if stored == *receipt {
            Ok(SpaceEncodeReceiptInsert::ExactRepeat)
        } else {
            Err(SpaceEncodeReceiptError::Conflict)
        };
    }
    table.insert(&key, receipt.encode().as_slice())?;
    Ok(SpaceEncodeReceiptInsert::Inserted)
}

/// Read from the caller's admitted exact records store. An empty store has
/// no receipt table until its first committed insert.
pub fn read_space_encode_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<Option<SpaceEncodeReceipt>, SpaceEncodeReceiptError> {
    if namespace.is_system() {
        return Err(SpaceEncodeReceiptError::SystemNamespace);
    }
    let table = match txn.open_table(RECEIPTS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let key: [u8; 16] = request_id.into();
    let Some(bytes) = table.get(&key)? else {
        return Ok(None);
    };
    check_stored_receipt(bytes.value(), identity, namespace, request_id).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use redb::{Database, Durability, ReadableDatabase, ReadableTableMetadata};

    use SpaceEncodeReceiptError as Error;
    use SpaceEncodeReceiptInsert::{ExactRepeat, Inserted};

    fn identity(namespace_byte: u8, space: u8, generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([namespace_byte; 16]),
            SpaceId::from([space; 16]),
            uuid::Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn receipt(identity: SpaceIdentity, slot: u64, lsn: u64) -> SpaceEncodeReceipt {
        SpaceEncodeReceipt::new(
            identity,
            NamespaceId::from(17),
            RequestId::from([39; 16]),
            [22; 32],
            4_248,
            Lsn(lsn),
            MemoryId::pack(17, slot, 1),
        )
        .unwrap()
    }

    fn lookup(
        db: &Database,
        owner: SpaceEncodeReceipt,
    ) -> Result<Option<SpaceEncodeReceipt>, Error> {
        read_space_encode_receipt(
            &db.begin_read().unwrap(),
            owner.identity(),
            owner.namespace(),
            owner.request_id(),
        )
    }

    fn persist(db: &Database, receipt: &SpaceEncodeReceipt) {
        let mut txn = db.begin_write().unwrap();
        txn.set_durability(Durability::Immediate).unwrap();
        assert_eq!(
            insert_space_encode_receipt(&txn, receipt.identity(), receipt.namespace(), receipt)
                .unwrap(),
            Inserted,
        );
        txn.commit().unwrap();
    }

    #[test]
    fn roundtrip_reopens_exact_committed_fields() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("records.redb");
        let db = Database::create(&path).unwrap();
        let expected = receipt(identity(1, 2, 3), 0, 123);
        assert_eq!(lookup(&db, expected).unwrap(), None);
        persist(&db, &expected);
        drop(db);

        let db = Database::open(&path).unwrap();
        let loaded = lookup(&db, expected).unwrap().unwrap();
        assert_eq!(loaded, expected);
        assert_eq!(loaded.memory_id(), MemoryId::pack(17, 0, 1));
        assert_eq!(loaded.operation_time_unix_nanos(), 4_248);
        assert_eq!(loaded.lsn(), Lsn(123));
        assert_eq!(loaded.request_digest(), &[22; 32]);
    }

    #[test]
    fn repeat_is_exact_and_conflicts_never_replace_the_one_committed_row() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::create(root.path().join("records.redb")).unwrap();
        let original = receipt(identity(1, 2, 3), 5, 123);
        persist(&db, &original);

        let txn = db.begin_write().unwrap();
        let insert = |receipt: &SpaceEncodeReceipt| {
            insert_space_encode_receipt(&txn, original.identity(), original.namespace(), receipt)
        };
        assert_eq!(insert(&original).unwrap(), ExactRepeat);
        for conflict in [
            SpaceEncodeReceipt {
                request_digest: [33; 32],
                ..original
            },
            SpaceEncodeReceipt {
                memory_id: MemoryId::pack(17, 99, 1),
                ..original
            },
            SpaceEncodeReceipt {
                lsn: Lsn(125),
                ..original
            },
            SpaceEncodeReceipt {
                operation_time_unix_nanos: 4_249,
                ..original
            },
        ] {
            assert!(matches!(insert(&conflict), Err(Error::Conflict)));
        }
        assert_eq!(insert(&original).unwrap(), ExactRepeat);
        txn.commit().unwrap();

        assert_eq!(lookup(&db, original).unwrap(), Some(original));
        let txn = db.begin_read().unwrap();
        assert_eq!(txn.open_table(RECEIPTS).unwrap().len().unwrap(), 1);
    }

    #[test]
    fn abort_keeps_the_receipt_and_its_table_absent() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::create(root.path().join("records.redb")).unwrap();
        let receipt = receipt(identity(1, 2, 3), 5, 123);
        let txn = db.begin_write().unwrap();
        assert_eq!(
            insert_space_encode_receipt(&txn, receipt.identity(), receipt.namespace(), &receipt)
                .unwrap(),
            Inserted,
        );
        txn.abort().unwrap();

        assert_eq!(lookup(&db, receipt).unwrap(), None);
        let txn = db.begin_read().unwrap();
        assert!(matches!(
            txn.open_table(RECEIPTS),
            Err(redb::TableError::TableDoesNotExist(_))
        ));
    }

    #[test]
    fn same_request_is_independent_in_sibling_and_recreated_space_files() {
        let root = tempfile::tempdir().unwrap();
        let original = receipt(identity(1, 2, 3), 5, 123);
        let sibling = receipt(identity(1, 4, 3), 6, 124);
        let recreated = receipt(identity(1, 2, 5), 7, 125);
        assert_eq!(original.request_id(), sibling.request_id());
        assert_eq!(original.request_id(), recreated.request_id());

        let files = [
            ("original.redb", original),
            ("sibling.redb", sibling),
            ("recreated.redb", recreated),
        ];
        for (name, receipt) in files {
            let db = Database::create(root.path().join(name)).unwrap();
            persist(&db, &receipt);
        }
        for (name, receipt) in files {
            let db = Database::open(root.path().join(name)).unwrap();
            assert_eq!(lookup(&db, receipt).unwrap(), Some(receipt));
        }
    }

    #[test]
    fn foreign_identity_and_local_namespace_are_refused_before_reusing_evidence() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::create(root.path().join("records.redb")).unwrap();
        let original = receipt(identity(1, 2, 3), 5, 123);
        let other_generation = receipt(identity(1, 2, 4), 5, 123);
        let other_namespace = receipt(identity(9, 2, 3), 5, 123);
        let txn = db.begin_write().unwrap();
        for foreign in [other_generation, other_namespace] {
            assert!(matches!(
                insert_space_encode_receipt(
                    &txn,
                    original.identity(),
                    original.namespace(),
                    &foreign
                ),
                Err(Error::WrongOwner),
            ));
        }
        txn.commit().unwrap();
        assert_eq!(lookup(&db, original).unwrap(), None);

        persist(&db, &original);
        for foreign in [other_generation, other_namespace] {
            assert!(matches!(lookup(&db, foreign), Err(Error::WrongOwner)));
            let txn = db.begin_write().unwrap();
            // Even a receipt matching the requested owner cannot replace
            // an existing row that names a different owner.
            assert!(matches!(
                insert_space_encode_receipt(
                    &txn,
                    foreign.identity(),
                    foreign.namespace(),
                    &foreign
                ),
                Err(Error::WrongOwner),
            ));
            txn.commit().unwrap();
        }
        assert!(matches!(
            read_space_encode_receipt(
                &db.begin_read().unwrap(),
                original.identity(),
                NamespaceId::from(18),
                original.request_id(),
            ),
            Err(Error::WrongOwner),
        ));
        assert_eq!(lookup(&db, original).unwrap(), Some(original));
    }

    #[test]
    fn malformed_receipt_or_mismatched_key_is_never_overwritten() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::create(root.path().join("records.redb")).unwrap();
        let valid = receipt(identity(1, 2, 3), 5, 123);
        let good = valid.encode();
        let key: [u8; 16] = valid.request_id().into();
        let mut trailing = good.to_vec();
        trailing.push(0);
        let mut wrong_tag = good;
        wrong_tag[0] ^= 1;
        let mut nil_generation = good;
        nil_generation[GENERATION].fill(0);
        let mut wrong_key = good;
        wrong_key[REQUEST_ID].fill(45);

        for (bad, mismatched_key) in [
            (&good[..ENCODED_LENGTH - 1], false),
            (trailing.as_slice(), false),
            (wrong_tag.as_slice(), false),
            (nil_generation.as_slice(), false),
            (wrong_key.as_slice(), true),
        ] {
            let txn = db.begin_write().unwrap();
            txn.open_table(RECEIPTS).unwrap().insert(&key, bad).unwrap();
            txn.commit().unwrap();

            let check = |error| {
                if mismatched_key {
                    assert!(matches!(error, Error::RequestKeyMismatch));
                } else {
                    assert!(matches!(error, Error::InvalidEncoding));
                }
            };
            check(lookup(&db, valid).unwrap_err());
            let txn = db.begin_write().unwrap();
            check(
                insert_space_encode_receipt(&txn, valid.identity(), valid.namespace(), &valid)
                    .unwrap_err(),
            );
            txn.commit().unwrap();
            let txn = db.begin_read().unwrap();
            let table = txn.open_table(RECEIPTS).unwrap();
            assert_eq!(table.get(&key).unwrap().unwrap().value(), bad);
        }
    }

    #[test]
    fn invalid_committed_facts_are_refused() {
        let original = receipt(identity(1, 2, 3), 5, 123);
        let build = |namespace, digest, lsn, memory_id| {
            SpaceEncodeReceipt::new(
                original.identity(),
                namespace,
                original.request_id(),
                digest,
                4_248,
                lsn,
                memory_id,
            )
        };
        let namespace = original.namespace();
        let digest = *original.request_digest();
        let lsn = original.lsn();
        let memory = original.memory_id();
        assert!(matches!(
            build(NamespaceId::SYSTEM, digest, lsn, memory),
            Err(Error::SystemNamespace)
        ));
        assert!(matches!(
            build(namespace, digest, lsn, MemoryId::pack(18, 5, 1)),
            Err(Error::MemoryNamespaceMismatch)
        ));
        for invalid in [
            MemoryId::pack(17, 5, 0),
            MemoryId::from_raw(memory.raw() | 1),
        ] {
            assert!(matches!(
                build(namespace, digest, lsn, invalid),
                Err(Error::InvalidMemoryId)
            ));
        }
        assert!(matches!(
            build(namespace, [0; 32], lsn, memory),
            Err(Error::MissingRequestDigest)
        ));
        assert!(matches!(
            build(namespace, digest, Lsn::ZERO, memory),
            Err(Error::MissingLsn)
        ));
    }
}
