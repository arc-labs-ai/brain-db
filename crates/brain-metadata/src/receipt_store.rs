//! The shard receipt index becomes durable at shard checkpoints or on clean close.
//! Every receipt above the checkpoint is in the shard WAL as an
//! `OPERATION_RECEIPT` record, and recovery re-applies it.

use std::{
    num::NonZeroU64,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use brain_protocol::{ops::receipt_lookup::ReceiptLookupBy, receipt::Receipt};
use brain_storage::wal::payload::{OperationReceiptPayload, OperationReceiptPayloadError};
use redb::{
    Database, Durability, ReadableDatabase, ReadableTable, ReadableTableMetadata, TableDefinition,
};

use crate::checkpoint_durability::{CheckpointDurability, CommitMode, DeferredStore};

type ScopeKey = ([u8; 16], [u8; 16], [u8; 16]);
type StoredValue<'a> = (u64, [u8; 16], &'a [u8]);
type ExpiryKey = (u64, [u8; 16]);

const RECEIPTS: TableDefinition<ScopeKey, StoredValue<'_>> = TableDefinition::new("receipts");
const BY_ID: TableDefinition<[u8; 16], ScopeKey> = TableDefinition::new("receipt_ids");
const EXPIRIES: TableDefinition<ExpiryKey, ScopeKey> = TableDefinition::new("receipt_expiries");

#[derive(Debug, thiserror::Error)]
pub enum ReceiptStoreError {
    #[error("receipt database: {0}")]
    Database(#[from] redb::Error),
    #[error("invalid stored receipt: {0}")]
    Decode(#[from] ciborium::de::Error<std::io::Error>),
    #[error("could not encode receipt: {0}")]
    Encode(#[from] ciborium::ser::Error<std::io::Error>),
    #[error("invalid WAL receipt: {0}")]
    WalPayload(#[from] OperationReceiptPayloadError),
}

pub struct ReceiptStore {
    db: Arc<Database>,
    commit: CommitMode,
    startup_entries: AtomicU64,
    capacity: NonZeroU64,
    ttl_secs: NonZeroU64,
}

#[derive(Clone)]
pub struct CompletedReceipt {
    namespace: [u8; 16],
    space: [u8; 16],
    key: [u8; 16],
    receipt: Receipt,
    completed_at: u64,
}

impl CompletedReceipt {
    #[must_use]
    pub fn new(
        namespace: [u8; 16],
        space: [u8; 16],
        key: [u8; 16],
        receipt: Receipt,
        completed_at: u64,
    ) -> Self {
        Self {
            namespace,
            space,
            key,
            receipt,
            completed_at,
        }
    }

    pub fn into_receipt(self) -> Receipt {
        self.receipt
    }

    pub fn from_wal(payload: &OperationReceiptPayload) -> Result<Self, ReceiptStoreError> {
        Ok(Self::new(
            payload.namespace(),
            payload.space(),
            payload.key(),
            ciborium::from_reader(payload.receipt())?,
            payload.completed_at_unix_secs(),
        ))
    }

    pub fn to_wal(&self) -> Result<OperationReceiptPayload, ReceiptStoreError> {
        let mut receipt = Vec::new();
        ciborium::into_writer(&self.receipt, &mut receipt)?;
        Ok(OperationReceiptPayload::new(
            self.namespace,
            self.space,
            self.key,
            self.completed_at,
            receipt,
        )?)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ReceiptCommit {
    pub entries: u64,
    pub evicted: u64,
}

impl ReceiptStore {
    pub const BATCH_LIMIT: usize = 256;
    const MAX_CACHE_BYTES: usize = 4 * 1024 * 1024;

    pub fn open(
        path: &Path,
        capacity: NonZeroU64,
        ttl_secs: NonZeroU64,
        checkpoint: &Arc<CheckpointDurability>,
    ) -> Result<Self, ReceiptStoreError> {
        let mut builder = Database::builder();
        builder.set_cache_size(crate::page_cache::metadata_bytes().min(Self::MAX_CACHE_BYTES));
        let db = checkpoint
            .open_store(path, &builder, true, std::convert::identity)
            .map_err(redb::Error::from)?;
        let mut txn = db.begin_write().map_err(redb::Error::from)?;
        txn.set_durability(Durability::Immediate)
            .map_err(redb::Error::from)?;
        let entries_at_open = txn
            .open_table(RECEIPTS)
            .map_err(redb::Error::from)?
            .len()
            .map_err(redb::Error::from)?;
        drop(txn.open_table(BY_ID).map_err(redb::Error::from)?);
        drop(txn.open_table(EXPIRIES).map_err(redb::Error::from)?);
        txn.commit().map_err(redb::Error::from)?;
        let db = Arc::new(db);
        let commit = CommitMode::Deferred(DeferredStore::register(checkpoint, &db, path));
        Ok(Self {
            db,
            commit,
            startup_entries: AtomicU64::new(entries_at_open),
            capacity,
            ttl_secs,
        })
    }

    /// Entry count after opening and replaying the shard WAL.
    #[must_use]
    pub fn startup_entries(&self) -> u64 {
        self.startup_entries.load(Ordering::Relaxed)
    }

    pub fn lookup(
        &self,
        namespace: [u8; 16],
        space: [u8; 16],
        by: ReceiptLookupBy,
        now: u64,
    ) -> Result<Option<Receipt>, ReceiptStoreError> {
        let txn = self.db.begin_read().map_err(redb::Error::from)?;
        let key = match by {
            ReceiptLookupBy::IdempotencyKey(key) => (namespace, space, key),
            ReceiptLookupBy::ServerRequestId(id) => {
                let ids = txn.open_table(BY_ID).map_err(redb::Error::from)?;
                let Some(key) = ids.get(id.0.to_be_bytes()).map_err(redb::Error::from)? else {
                    return Ok(None);
                };
                let key = key.value();
                if key.0 != namespace || key.1 != space {
                    return Ok(None);
                }
                key
            }
        };
        let receipts = txn.open_table(RECEIPTS).map_err(redb::Error::from)?;
        let Some(row) = receipts.get(key).map_err(redb::Error::from)? else {
            return Ok(None);
        };
        let (expiry, _, payload) = row.value();
        if expiry <= now {
            return Ok(None);
        }
        Ok(Some(ciborium::from_reader(payload)?))
    }

    pub fn replay(&self, receipt: &CompletedReceipt, now: u64) -> Result<(), ReceiptStoreError> {
        let summary = self.commit_batch(std::slice::from_ref(receipt), now)?;
        self.startup_entries
            .store(summary.entries, Ordering::Relaxed);
        Ok(())
    }

    pub fn commit_batch(
        &self,
        batch: &[CompletedReceipt],
        now: u64,
    ) -> Result<ReceiptCommit, ReceiptStoreError> {
        let txn = self.commit.begin(&self.db).map_err(redb::Error::from)?;
        let summary;
        {
            let mut receipts = txn.open_table(RECEIPTS).map_err(redb::Error::from)?;
            let mut ids = txn.open_table(BY_ID).map_err(redb::Error::from)?;
            let mut expiries = txn.open_table(EXPIRIES).map_err(redb::Error::from)?;
            for _ in 0..Self::BATCH_LIMIT {
                let Some((index, key)) = expiries
                    .first()
                    .map_err(redb::Error::from)?
                    .map(|(index, key)| (index.value(), key.value()))
                else {
                    break;
                };
                if index.0 > now {
                    break;
                }
                expiries.remove(index).map_err(redb::Error::from)?;
                ids.remove(index.1).map_err(redb::Error::from)?;
                receipts.remove(key).map_err(redb::Error::from)?;
            }

            let mut entries = receipts.len().map_err(redb::Error::from)?;
            let mut evicted = 0;
            for item in batch {
                let key = (item.namespace, item.space, item.key);
                let prior = receipts.get(key).map_err(redb::Error::from)?.map(|value| {
                    let (expiry, id, _) = value.value();
                    (expiry, id)
                });
                if let Some(prior) = prior {
                    if prior.0 > now {
                        continue;
                    }
                    expiries.remove(prior).map_err(redb::Error::from)?;
                    ids.remove(prior.1).map_err(redb::Error::from)?;
                } else {
                    if entries >= self.capacity.get() {
                        if let Some((index, oldest)) =
                            expiries.pop_first().map_err(redb::Error::from)?
                        {
                            ids.remove(index.value().1).map_err(redb::Error::from)?;
                            receipts.remove(oldest.value()).map_err(redb::Error::from)?;
                            entries -= 1;
                            evicted += 1;
                        }
                    }
                    entries += 1;
                }
                let expiry = item.completed_at.saturating_add(self.ttl_secs.get());
                let id = item.receipt.server_request_id.0.to_be_bytes();
                let mut payload = Vec::new();
                ciborium::into_writer(&item.receipt, &mut payload)?;
                receipts
                    .insert(key, (expiry, id, payload.as_slice()))
                    .map_err(redb::Error::from)?;
                ids.insert(id, key).map_err(redb::Error::from)?;
                expiries
                    .insert((expiry, id), key)
                    .map_err(redb::Error::from)?;
            }
            summary = ReceiptCommit { entries, evicted };
        }
        txn.commit().map_err(redb::Error::from)?;
        Ok(summary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_protocol::{
        codec::opcode::Opcode, envelope::ServerRequestId, receipt::ReceiptOutcome,
    };

    #[test]
    fn receipt_replay_keeps_the_live_key_and_its_request_id() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("receipts.redb");
        let checkpoint = Arc::default();
        // A one-entry store can keep a live receipt for the one key and refuse its replacement.
        let store =
            ReceiptStore::open(&path, NonZeroU64::MIN, NonZeroU64::MIN, &checkpoint).unwrap();
        let scope = u128::MIN.to_be_bytes();
        let key = scope;
        let at = u64::MIN;
        let receipt = |id| {
            Receipt::new(
                Opcode::EncodeReq.as_u16(),
                ServerRequestId(id),
                ReceiptOutcome::Ok,
            )
        };
        let original = CompletedReceipt::new(scope, scope, key, receipt(u128::MIN), at);
        let original = CompletedReceipt::from_wal(&original.to_wal().unwrap()).unwrap();
        let replacement = CompletedReceipt::new(scope, scope, key, receipt(u128::MAX), at);
        store.replay(&original, at).unwrap();
        store.replay(&replacement, at).unwrap();
        assert_eq!(store.startup_entries(), NonZeroU64::MIN.get());

        for by in [
            ReceiptLookupBy::IdempotencyKey(key),
            ReceiptLookupBy::ServerRequestId(original.receipt.server_request_id),
        ] {
            assert_eq!(
                store.lookup(scope, scope, by, at).unwrap(),
                Some(original.receipt.clone())
            );
        }
        assert!(store
            .lookup(
                scope,
                scope,
                ReceiptLookupBy::ServerRequestId(replacement.receipt.server_request_id),
                at,
            )
            .unwrap()
            .is_none());
    }
}
