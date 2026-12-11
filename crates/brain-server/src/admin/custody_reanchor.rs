use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_crypto::KeystoreError;
use brain_storage::{namespace_catalog::NamespaceUuid, NamespacePaths};

use super::handlers::custody::{CustodyReanchor, ReanchorError, ReanchorOutcome};
use crate::erasure_access::ShardNamespaceStores as _;
use crate::shard::keys::{CustodyReplica, KeystoreKeySources, NamespaceKeystoreError};
use crate::shard::ShardHandle;

pub struct StoreCustodyReanchor {
    shards: Arc<Vec<ShardHandle>>,
    keys: Arc<KeystoreKeySources>,
}

impl StoreCustodyReanchor {
    pub fn new(shards: Arc<Vec<ShardHandle>>, keys: Arc<KeystoreKeySources>) -> Self {
        Self { shards, keys }
    }
}

impl CustodyReanchor for StoreCustodyReanchor {
    fn reanchor(
        &self,
        namespace: NamespaceUuid,
        replica: CustodyReplica,
        attest_head: u64,
    ) -> Result<ReanchorOutcome, ReanchorError> {
        let paths = self
            .shards
            .iter()
            .filter_map(|shard| shard.namespace_stores())
            .find_map(|stores| {
                let catalog = stores.catalog();
                catalog
                    .snapshot()
                    .values()
                    .any(|entry| entry.uuid == namespace)
                    .then(|| NamespacePaths::at(catalog.shard_root(), namespace))
            })
            .ok_or(ReanchorError::UnknownNamespace)?;
        let elapsed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| ReanchorError::Failed(error.to_string()))?;
        let now_unix_ms = u64::try_from(elapsed.as_millis())
            .map_err(|error| ReanchorError::Failed(error.to_string()))?;
        let r = self
            .keys
            .reanchor(&paths, replica, attest_head, now_unix_ms)
            .map_err(|error| match error {
                NamespaceKeystoreError::KeystoreAbsent { .. } => ReanchorError::KeystoreAbsent,
                NamespaceKeystoreError::ReplicaPresent { .. } => ReanchorError::ReplicaPresent,
                NamespaceKeystoreError::Unopenable {
                    source:
                        KeystoreError::AttestationMismatch {
                            attested,
                            applied_through,
                        },
                    ..
                } => ReanchorError::AttestationMismatch {
                    attested,
                    applied_through,
                },
                other => ReanchorError::Failed(other.to_string()),
            })?;
        Ok(ReanchorOutcome {
            replica,
            attested_head: r.attested_head,
            first_seq: r.record.record.seq,
            records_lost: r.attested_head,
            pending_carried: r.pending_carried as u64,
        })
    }
}
