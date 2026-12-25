//! Reclamation of expired tombstones on their exact-space write lane.

use std::num::NonZeroU64;
use std::sync::Arc;

use brain_core::{NamespaceId, RequestId, SpaceId, TxnId};
use brain_metadata::{space_stats::reclaim_due, PlacementState, SpacePlacements, SpaceSummaries};
use brain_ops::writer::WalSinkError;
use brain_ops::OpError;
use brain_storage::wal::{
    payload::{SpaceTransactionOperation, SpaceTransactionPayload, MAX_SPACE_TRANSACTION_OPS},
    Lsn,
};
use uuid::Uuid;

use super::errors::{defers_maintenance, unavailable};
use super::registry::{JobClass, SlotKey};
use super::transaction::{PendingTransaction, SettledTransaction};
use super::writes::{Effect, LaneCtx, Stage, StageError};
use super::SpaceOperations;

pub struct ReclaimExpired {
    now: u64,
    budget: usize,
}

impl SpaceOperations {
    /// Reclaim one batch of due tombstones in the active generation.
    /// A closed generation with no due tombstones stays closed.
    #[allow(dead_code, reason = "entry point for the slot reclamation worker")]
    pub async fn reclaim_expired(
        self: &Arc<Self>,
        namespace: NamespaceId,
        space: SpaceId,
        now: u64,
        budget: usize,
    ) -> Result<usize, OpError> {
        let key = SlotKey::new(namespace, space)?;
        if budget == 0 {
            return Ok(0);
        }
        if self.registry.resident(key).is_none()
            && self
                .closed_without_due_tombstones(namespace, space, now)
                .await
        {
            return Ok(0);
        }
        match self
            .submit(
                key,
                ReclaimExpired { now, budget },
                JobClass::Background,
                None,
            )
            .await
        {
            Err(OpError::NotFound { what: "space", .. }) => Ok(0),
            Err(error) if defers_maintenance(&error) => Ok(0),
            Err(OpError::SpaceRepairFaulted { detail }) => {
                tracing::debug!(
                    namespace = namespace.raw(),
                    space = %space.0,
                    detail = %detail,
                    "reclamation skipped a space that failed its repair check"
                );
                Ok(0)
            }
            Err(error @ OpError::NamespaceStorageUnavailable { .. }) => {
                let stores = self.stores.clone();
                let span = tracing::Span::current();
                brain_blocking::spawn(move || {
                    span.in_scope(|| {
                        let Some(paths) = stores.catalog().lookup(namespace) else {
                            return Err(error);
                        };
                        let control = stores.get(namespace).map_err(unavailable)?;
                        let placement =
                            SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
                                .and_then(|placements| placements.lookup(space))
                                .map_err(unavailable)?;
                        match placement.map(|placement| placement.state()) {
                            None | Some(PlacementState::Retiring { .. }) => Ok(0),
                            _ => Err(error),
                        }
                    })
                })
                .await
            }
            result => result,
        }
    }
}

impl SpaceOperations {
    /// Read the active generation's summary without opening its records.
    /// If the summary cannot answer, admission checks the generation itself.
    async fn closed_without_due_tombstones(
        self: &Arc<Self>,
        namespace: NamespaceId,
        space: SpaceId,
        now: u64,
    ) -> bool {
        let stores = self.stores.clone();
        let grace = stores.shared().forget_grace();
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                let Some(paths) = stores.catalog().lookup(namespace) else {
                    return false;
                };
                let Ok(control) = stores.get(namespace) else {
                    return false;
                };
                let placement = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
                    .and_then(|placements| placements.lookup(space));
                let Ok(Some(placement)) = placement else {
                    return false;
                };
                if !matches!(placement.state(), PlacementState::Active(_)) {
                    return false;
                }
                SpaceSummaries::new(control.db())
                    .read(&[placement.intent().identity()])
                    .is_ok_and(|summaries| {
                        summaries
                            .into_iter()
                            .flatten()
                            .next()
                            .is_some_and(|summary| !summary.holds_reclaimable(grace, now))
                    })
            })
        })
        .await
    }
}

pub struct PendingReclaim {
    transaction: PendingTransaction,
    count: usize,
}

impl ReclaimExpired {
    pub fn stage(self, ctx: &LaneCtx<'_>) -> Stage<usize, PendingReclaim> {
        self.try_stage(ctx).into()
    }

    fn try_stage(self, ctx: &LaneCtx<'_>) -> Result<Stage<usize, PendingReclaim>, StageError> {
        let namespace = ctx.namespace();
        let space = ctx.identity().space();
        let grace = ctx.stores().shared().forget_grace().as_nanos();
        let limit = self.budget.min(MAX_SPACE_TRANSACTION_OPS);
        let mut due = ctx
            .records()
            .with_scoped_snapshot(unavailable, |txn, scope| {
                reclaim_due(txn, scope, self.now, grace, limit).map_err(unavailable)
            })?;
        if due.is_empty() {
            return Ok(Stage::Answer(Ok(0)));
        }

        due.sort_unstable_by_key(|(id, _)| id.to_be_bytes());
        let mut hash = blake3::Hasher::new();
        hash.update(b"brain:space-admin-reclaim");
        hash.update(&namespace.raw().to_le_bytes());
        hash.update(&<[u8; 16]>::from(space));
        for (id, _) in &due {
            hash.update(&id.to_be_bytes());
        }
        let request_hash = *hash.finalize().as_bytes();
        let count = due.len();
        let members = due
            .into_iter()
            .map(|(id, instant)| {
                SpaceTransactionOperation::reclaim(
                    namespace,
                    space,
                    id,
                    instant,
                    RequestId(Uuid::now_v7()),
                    request_hash,
                    self.now,
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(unavailable)?;
        let transaction = SpaceTransactionPayload::new_group(
            ctx.identity(),
            TxnId(Uuid::now_v7()),
            self.now,
            members,
        )
        .map_err(unavailable)?;

        Ok(Stage::Append {
            record: transaction.wal_record(),
            pending: PendingReclaim {
                transaction: PendingTransaction::admin(transaction),
                count,
            },
        })
    }
}

impl PendingReclaim {
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<usize, OpError>) {
        let (effect, settled) = self.transaction.finish(ctx, outcome);
        let answer = settled.and_then(|settled| match settled {
            SettledTransaction::Admin => Ok(self.count),
            SettledTransaction::Scoped(_) | SettledTransaction::Single(_) => Err(
                OpError::Internal("reclaim settled as a caller transaction".into()),
            ),
        });
        (effect, answer)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use brain_core::{MemoryId, MemoryKind, SessionId, TrustTier};
    use brain_metadata::cascade::ForgetGrace;
    use brain_metadata::space_stats::{record_transition, StatsBudget, StatsImage};
    use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::MetadataDb;
    use brain_ops::writer::channel_wal_sink;
    use brain_ops::RedbCommittedWatermark;
    use brain_planner::executor::context::NamespaceStores;
    use brain_storage::wal::WalRecordKind;
    use brain_storage::ShardPaths;
    use redb::ReadableTable;

    use super::*;
    use crate::shard::space_operations::{published_encode_fixture, writes::RecordsEdit};

    fn assert_present(owner: &SpaceOperations, key: SlotKey, expected: [(u64, bool); 4]) {
        let published = owner.registry.resident(key).unwrap();
        let read = published.records().try_read(published.identity()).unwrap();
        read.with_scoped_snapshot(unavailable, |txn, scope| {
            let table = txn.open_table(MEMORIES_TABLE).unwrap();
            for (slot, present) in expected {
                let id = MemoryId::pack(scope.namespace().raw(), slot, 1);
                assert_eq!(table.get(id.to_be_bytes()).unwrap().is_some(), present);
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn space_reclaim_owner_job() {
        let (root, keys, caller) = published_encode_fixture();
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(15), async move {
                    let shard_root = root.path().join("0");
                    let paths = ShardPaths::at(&shard_root);
                    let grace = ForgetGrace::new(Duration::from_nanos(10)).unwrap();
                    let shared = Arc::new(
                        MetadataDb::open(paths.metadata_db())
                            .unwrap()
                            .with_forget_grace(grace),
                    );
                    let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
                    let make_owner = |wal| {
                        Arc::new(
                            SpaceOperations::new(
                                stores.clone(),
                                Some(Arc::clone(&keys)),
                                wal,
                                RedbCommittedWatermark::new(),
                            )
                            .unwrap(),
                        )
                    };
                    let (wal, drain) = channel_wal_sink();
                    let owner = make_owner(wal);
                    let key = owner.slot_key(&caller).await.unwrap();
                    let namespace = key.namespace();
                    let space = key.space();
                    owner
                        .submit(
                            key,
                            RecordsEdit::new(move |ctx| {
                                ctx.records().commit_with_records(
                                    ctx.placement(),
                                    unavailable,
                                    |_, txn| {
                                        for (slot, instant, hard) in [
                                            (1, Some(8), false),
                                            (2, Some(4), true),
                                            (3, None, false),
                                            (4, Some(15), false),
                                        ] {
                                            let id = MemoryId::pack(namespace.raw(), slot, 1);
                                            let mut row = MemoryMetadata::new_active(
                                                id,
                                                namespace,
                                                space,
                                                SessionId(0),
                                                slot,
                                                1,
                                                None,
                                                TrustTier::Observed,
                                                MemoryKind::Episodic,
                                                [0; 16],
                                                0.5,
                                                4,
                                                0,
                                            );
                                            if instant.is_some() {
                                                row.flags &= !flags::ACTIVE;
                                            }
                                            if hard {
                                                row.flags |= flags::HARD_FORGOTTEN;
                                            }
                                            row.tombstoned_at_unix_nanos = instant;
                                            txn.open_table(MEMORIES_TABLE)
                                                .unwrap()
                                                .insert(row.memory_id_bytes, &row)
                                                .unwrap();
                                            record_transition(
                                                &txn,
                                                &StatsBudget::PER_SPACE,
                                                None,
                                                Some(StatsImage::of(&row)),
                                            )
                                            .unwrap();
                                        }
                                        txn.commit().unwrap();
                                        Ok(())
                                    },
                                )
                            }),
                            JobClass::Foreground,
                            None,
                        )
                        .await
                        .unwrap();

                    drop(drain);
                    assert!(matches!(
                        owner.reclaim_expired(namespace, space, 20, 2).await,
                        Err(OpError::PermanentFault(_))
                    ));
                    owner.close().await;

                    let (wal, drain) = channel_wal_sink();
                    let owner = make_owner(wal.clone());
                    let published = owner
                        .published(key, JobClass::Foreground, None)
                        .await
                        .unwrap();
                    drop(published);
                    assert_present(&owner, key, [(1, true), (2, true), (3, true), (4, true)]);
                    let reclaim = || owner.reclaim_expired(namespace, space, 20, 2);
                    let sync = async {
                        let message = drain.recv_async().await.unwrap();
                        assert_eq!(message.records.len(), 1);
                        let record = &message.records[0];
                        assert_eq!(record.kind, WalRecordKind::SpaceTransaction);
                        let transaction = SpaceTransactionPayload::decode(&record.payload).unwrap();
                        assert_eq!(transaction.members().len(), 2);
                        message.reply.send(Ok(vec![Lsn(1)])).unwrap();
                    };
                    let (count, ()) = tokio::join!(reclaim(), sync);
                    assert_eq!(count.unwrap(), 2);
                    assert_present(&owner, key, [(1, false), (2, false), (3, true), (4, true)]);
                    assert_eq!(reclaim().await.unwrap(), 0);

                    owner.close().await;
                    let owner = make_owner(wal);
                    assert!(owner.registry.resident(key).is_none());
                    assert_eq!(
                        owner
                            .reclaim_expired(namespace, space, 20, 2)
                            .await
                            .unwrap(),
                        0
                    );
                    assert!(owner.registry.resident(key).is_none());
                    assert_eq!(
                        owner
                            .reclaim_expired(namespace, SpaceId::from([99; 16]), 20, 2)
                            .await
                            .unwrap(),
                        0
                    );
                    assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
                    owner.close().await;
                    Ok(())
                })
                .await
                .expect("reclamation fixture timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
