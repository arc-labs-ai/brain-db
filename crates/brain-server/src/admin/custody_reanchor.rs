use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_crypto::KeystoreError;
use brain_storage::{namespace_catalog::NamespaceUuid, NamespacePaths};

use super::handlers::custody::{CustodyReanchor, ReanchorError, ReanchorOutcome};
use crate::erasure_access::ShardNamespaceStores as _;
use crate::shard::keys::{CustodyReplica, KeystoreKeySources, NamespaceKeystoreError};
use crate::shard::quarantine::LiftOutcome;
use crate::shard::ShardHandle;

pub struct StoreCustodyReanchor {
    shards: Arc<Vec<ShardHandle>>,
    keys: Arc<KeystoreKeySources>,
    lifts: parking_lot::Mutex<()>,
}

impl StoreCustodyReanchor {
    pub fn new(shards: Arc<Vec<ShardHandle>>, keys: Arc<KeystoreKeySources>) -> Self {
        Self {
            shards,
            keys,
            lifts: parking_lot::Mutex::new(()),
        }
    }
}

impl CustodyReanchor for StoreCustodyReanchor {
    fn reanchor(
        &self,
        namespace: NamespaceUuid,
        replica: CustodyReplica,
        attest_head: u64,
    ) -> Result<ReanchorOutcome, ReanchorError> {
        let (shard, paths) = self
            .shards
            .iter()
            .find_map(|shard| {
                let stores = shard.namespace_stores()?;
                let catalog = stores.catalog();
                catalog
                    .snapshot()
                    .values()
                    .any(|entry| entry.uuid == namespace)
                    .then(|| (shard, NamespacePaths::at(catalog.shard_root(), namespace)))
            })
            .ok_or(ReanchorError::UnknownNamespace)?;
        let elapsed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| ReanchorError::Failed(error.to_string()))?;
        let now_unix_ms = u64::try_from(elapsed.as_millis())
            .map_err(|error| ReanchorError::Failed(error.to_string()))?;
        let _serial = self.lifts.lock();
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
        let quarantine = match shard.lift_quarantine(namespace) {
            Ok(outcome) => outcome,
            Err(reason) => {
                tracing::warn!(target: "brain_server::admin", namespace = %namespace, reason, "custody re-anchored but the namespace quarantine was not lifted; the next boot lifts it");
                LiftOutcome::Held
            }
        };
        Ok(ReanchorOutcome {
            quarantine,
            replica,
            attested_head: r.attested_head,
            first_seq: r.record.record.seq,
            records_lost: r.attested_head,
            pending_carried: r.pending_carried as u64,
        })
    }
}
