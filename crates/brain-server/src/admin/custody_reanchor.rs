use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_crypto::KeystoreError;
use brain_storage::{namespace_catalog::NamespaceUuid, NamespacePaths};

use super::handlers::custody::{CustodyReanchor, ReanchorError, ReanchorOutcome};
use crate::erasure_access::ShardNamespaceStores as _;
use crate::shard::keys::{CustodyReplica, KeystoreKeySources, NamespaceKeystoreError};
use crate::shard::quarantine::LiftOutcome;
use crate::shard::{ShardError, ShardHandle};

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
        let r = match self
            .keys
            .reanchor(&paths, replica, attest_head, now_unix_ms)
        {
            Ok(result) => result,
            Err(NamespaceKeystoreError::ReplicaPresent { .. }) => {
                return relift_outcome(shard.lift_quarantine(namespace));
            }
            Err(NamespaceKeystoreError::KeystoreAbsent { .. }) => {
                return Err(ReanchorError::KeystoreAbsent);
            }
            Err(NamespaceKeystoreError::Unopenable {
                source:
                    KeystoreError::AttestationMismatch {
                        attested,
                        applied_through,
                    },
                ..
            }) => {
                return Err(ReanchorError::AttestationMismatch {
                    attested,
                    applied_through,
                })
            }
            Err(other) => return Err(ReanchorError::Failed(other.to_string())),
        };
        let quarantine = match shard.lift_quarantine(namespace) {
            Ok(outcome) => outcome,
            Err(reason) => {
                tracing::warn!(target: "brain_server::admin", namespace = %namespace, reason = %reason, "custody re-anchored with namespace quarantine still held");
                LiftOutcome::Held
            }
        };
        Ok(ReanchorOutcome::Reanchored {
            quarantine,
            attested_head: r.attested_head,
            first_seq: r.record.record.seq,
            records_lost: r.attested_head,
            pending_carried: r.pending_carried as u64,
        })
    }
}

fn relift_outcome(
    result: Result<LiftOutcome, ShardError>,
) -> Result<ReanchorOutcome, ReanchorError> {
    match result {
        Ok(LiftOutcome::NotQuarantined) => Err(ReanchorError::ReplicaPresent),
        Ok(LiftOutcome::Held) | Err(ShardError::QuarantineLift(_)) => {
            Ok(ReanchorOutcome::QuarantineHeld)
        }
        Ok(LiftOutcome::Lifted { held_replayed }) => {
            Ok(ReanchorOutcome::QuarantineLifted { held_replayed })
        }
        Err(error) => Err(ReanchorError::Failed(error.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relift_refuses_a_disconnected_shard() {
        let Err(ReanchorError::Failed(cause)) = relift_outcome(Err(ShardError::ShardDisconnected))
        else {
            panic!("expected a failed re-anchor carrying the shard disconnect");
        };
        assert_eq!(cause, ShardError::ShardDisconnected.to_string());
    }
}
