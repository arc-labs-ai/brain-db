//! Expiry of retained history on its exact-space write lane.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::{NamespaceId, SpaceId};
use brain_metadata::{PlacementState, PublishedSpaceRecords, SpacePlacements, SpaceSummaries};
use brain_ops::OpError;

use super::errors::{defers_maintenance, unavailable};
use super::registry::{JobClass, SlotKey};
use super::writes::LaneCtx;
use super::SpaceOperations;

pub struct HistoryExpiry {
    now: u64,
    budget: NonZeroUsize,
}

impl SpaceOperations {
    /// Expire one page in the active generation. A missing or retiring space
    /// has no history eligible for maintenance, and neither has a space whose
    /// storage failed its repair check: that space refuses every operation,
    /// its fault was reported when it was recorded, and its history waits.
    /// A closed generation whose summary holds no expired history is left
    /// closed: a pass opens only the spaces it has work in. A space that
    /// cannot admit maintenance is left for the next sweep.
    pub async fn expire_history(
        self: &Arc<Self>,
        namespace: NamespaceId,
        space: SpaceId,
        now: u64,
        budget: NonZeroUsize,
    ) -> Result<usize, OpError> {
        let key = SlotKey::new(namespace, space)?;
        if self.registry.resident(key).is_none()
            && self
                .closed_without_expired_history(namespace, space, now)
                .await
        {
            return Ok(0);
        }
        match self
            .submit(
                key,
                HistoryExpiry { now, budget },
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
                    "history expiry skipped a space that failed its repair check"
                );
                Ok(0)
            }
            Err(error @ OpError::NamespaceStorageUnavailable { .. }) => self
                .unavailable_space_holds_no_work(namespace, space, error)
                .await
                .map(|()| 0),
            result => result,
        }
    }
}

impl SpaceOperations {
    /// Whether the active generation of `space` is closed with a summary
    /// that holds no history past its age limit at `now`, read from the
    /// namespace control store without opening the space. Any other state,
    /// and a control store that cannot be read here, answers `false` and is
    /// left to the open, which reports its own failure.
    async fn closed_without_expired_history(
        self: &Arc<Self>,
        namespace: NamespaceId,
        space: SpaceId,
        now: u64,
    ) -> bool {
        let stores = self.stores.clone();
        let retention = self.registry.history_retention();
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
                            .is_some_and(|summary| !summary.holds_expired_history(retention, now))
                    })
            })
        })
        .await
    }
}

impl HistoryExpiry {
    pub fn commit(self, ctx: &LaneCtx<'_>) -> Result<usize, OpError> {
        ctx.records()
            .commit_with_records(ctx.placement(), unavailable, |_, txn| {
                PublishedSpaceRecords::expire_history(txn, ctx.namespace(), self.now, self.budget)
                    .map_err(unavailable)
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::time::Duration;

    use brain_core::MemoryId;
    use brain_metadata::{
        append_history, begin_space_retirement, HistoryChange, HistoryEvent, HistoryPosition,
        HistoryRetention, HistorySnapshot, MetadataDb,
    };
    use brain_ops::writer::channel_wal_sink;
    use brain_planner::executor::context::NamespaceStores;
    use brain_storage::ShardPaths;
    use redb::{ReadableTable, ReadableTableMetadata, TableDefinition};

    use super::*;
    use crate::shard::space_operations::writes::RecordsEdit;
    use crate::shard::space_operations::{published_encode_fixture, RedbCommittedWatermark};

    const ENTRIES: TableDefinition<&[u8], &[u8]> = TableDefinition::new("__memory_history");
    type AgeKey = ((u64, u64, u16, u16), u128);
    const AGE: TableDefinition<AgeKey, ()> = TableDefinition::new("__memory_history_by_age");

    /// Run `edit` on `key`'s records in its turn on the space's lane, so no
    /// lane job or background build of the space holds its writer meanwhile.
    async fn edit_records(
        owner: &Arc<SpaceOperations>,
        key: SlotKey,
        edit: impl FnOnce(&LaneCtx<'_>) -> Result<(), OpError> + Send + 'static,
    ) {
        owner
            .submit(key, RecordsEdit::new(edit), JobClass::Foreground, None)
            .await
            .unwrap();
    }

    #[test]
    fn history_expiry_skips_a_draining_generation_until_reopen() {
        let (root, keys, caller) = published_encode_fixture();
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(15), async move {
                    let shard_root = root.path().join("0");
                    let paths = ShardPaths::at(&shard_root);
                    let shared = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
                    let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
                    let retention = HistoryRetention::new(
                        NonZeroU32::new(100).unwrap(),
                        NonZeroU64::new(10).unwrap(),
                    );
                    let (wal, drain) = channel_wal_sink();
                    let machine = brain_core::bounds::active();
                    let owner = Arc::new(
                        SpaceOperations::with_bounds(
                            stores,
                            Some(keys),
                            wal.clone(),
                            RedbCommittedWatermark::new(),
                            super::super::RegistryBounds::for_shard(
                                machine,
                                machine.requests_per_shard,
                            )
                            .with_service_deadline(Duration::from_secs(2)),
                            None,
                            Default::default(),
                            super::super::stats_rebuild::test_executor(),
                            None,
                        )
                        .unwrap()
                        .with_history_retention(retention)
                        .unwrap(),
                    );
                    let key = owner.slot_key(&caller).await.unwrap();
                    let namespace = key.namespace();
                    let memory = MemoryId::pack(namespace.raw(), 1, 1);
                    let published = owner
                        .published(key, JobClass::Foreground, None)
                        .await
                        .unwrap();
                    edit_records(&owner, key, move |ctx| {
                        ctx.records()
                            .commit_with_records(ctx.placement(), unavailable, |_, txn| {
                                append_history(
                                    &txn,
                                    memory,
                                    1,
                                    1,
                                    &[HistoryEvent {
                                        change: HistoryChange::Stored,
                                        by_memory: None,
                                        actor: None,
                                    }],
                                    retention,
                                )
                                .unwrap();
                                txn.commit().unwrap();
                                Ok(())
                            })
                    })
                    .await;

                    let read = published.records().try_read(published.identity()).unwrap();
                    drop(published);
                    owner.registry.evict_once_idle().await;
                    assert!(owner.registry.resident(key).is_none());

                    let budget = NonZeroUsize::MIN;
                    let expire = || owner.expire_history(namespace, key.space(), 20, budget);
                    assert_eq!(expire().await.unwrap(), 0);
                    assert!(owner.registry.resident(key).is_none());
                    read.with_scoped_snapshot(unavailable, |txn, _| {
                        let snapshot = HistorySnapshot::open(txn, retention, 0).unwrap();
                        let page = snapshot.page(memory, None, budget).unwrap();
                        assert_eq!(page.items.len(), 1);
                        assert!(page.truncated_before.is_none());
                        Ok(())
                    })
                    .unwrap();
                    drop(read);

                    assert_eq!(expire().await.unwrap(), 1);
                    assert!(owner.registry.resident(key).is_some());
                    owner.close().await;
                    let received = drain.try_recv().map(|message| message.records.len());
                    assert!(
                        matches!(received, Err(flume::TryRecvError::Empty)),
                        "expected an empty WAL channel, received {received:?} (Ok counts WAL records)"
                    );
                    Ok(())
                })
                .await
                .expect("history expiry fixture timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn memories_history_expiry_owner_job() {
        let (root, keys, caller) = published_encode_fixture();
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(15), async move {
                    let shard_root = root.path().join("0");
                    let paths = ShardPaths::at(&shard_root);
                    let shared = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
                    let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
                    let retention = HistoryRetention::new(
                        NonZeroU32::new(100).unwrap(),
                        NonZeroU64::new(10).unwrap(),
                    );
                    let (wal, drain) = channel_wal_sink();
                    let make_owner = || {
                        Arc::new(
                            SpaceOperations::new(
                                stores.clone(),
                                Some(Arc::clone(&keys)),
                                wal.clone(),
                                RedbCommittedWatermark::new(),
                            )
                            .unwrap()
                            .with_history_retention(retention)
                            .unwrap(),
                        )
                    };
                    let seed_owner = make_owner();
                    let key = seed_owner.slot_key(&caller).await.unwrap();
                    let namespace = key.namespace();
                    let memory = move |slot| MemoryId::pack(namespace.raw(), slot, 1);
                    let seed = seed_owner
                        .published(key, JobClass::Foreground, None)
                        .await
                        .unwrap();
                    let identity = seed.identity();
                    let (seeded, seeded_entry) = flume::bounded(1);
                    edit_records(&seed_owner, key, move |ctx| {
                        let entry = ctx.records().commit_with_records(
                            ctx.placement(),
                            unavailable,
                            |_, txn| {
                                for slot in 1..=12 {
                                    append_history(
                                        &txn,
                                        memory(slot),
                                        if slot == 12 { 20 } else { slot },
                                        slot,
                                        &[HistoryEvent {
                                            change: HistoryChange::Stored,
                                            by_memory: None,
                                            actor: None,
                                        }],
                                        retention,
                                    )
                                    .unwrap();
                                }
                                // Leave the second expired age posting without its entry.
                                let (key, value) = {
                                    let mut entries = txn.open_table(ENTRIES).unwrap();
                                    let key = entries
                                        .iter()
                                        .unwrap()
                                        .nth(1)
                                        .unwrap()
                                        .unwrap()
                                        .0
                                        .value()
                                        .to_vec();
                                    let value = entries
                                        .remove(key.as_slice())
                                        .unwrap()
                                        .unwrap()
                                        .value()
                                        .to_vec();
                                    (key, value)
                                };
                                txn.commit().unwrap();
                                Ok((key, value))
                            },
                        )?;
                        seeded.send(entry).unwrap();
                        Ok(())
                    })
                    .await;
                    let (missing_key, missing_value) = seeded_entry.recv().unwrap();
                    drop(seed);
                    seed_owner.close().await;

                    let owner = make_owner();
                    let budget = NonZeroUsize::new(2).unwrap();
                    let expire = || owner.expire_history(namespace, key.space(), 20, budget);
                    assert!(owner.registry.resident(key).is_none());
                    let error = expire().await.unwrap_err();
                    assert!(matches!(error, OpError::NamespaceStorageUnavailable { .. }));
                    let published = owner.registry.resident(key).unwrap();

                    // Verify and repair the fixture under the same generation permit.
                    edit_records(&owner, key, move |ctx| {
                        ctx.records().commit_with_records(
                            ctx.placement(),
                            unavailable,
                            |db, txn| {
                                let read = db.read_txn().unwrap();
                                assert_eq!(read.open_table(ENTRIES).unwrap().len().unwrap(), 11);
                                assert_eq!(read.open_table(AGE).unwrap().len().unwrap(), 12);
                                let snapshot = HistorySnapshot::open(&read, retention, 0).unwrap();
                                let first = snapshot.page(memory(1), None, budget).unwrap();
                                assert_eq!(first.items.len(), 1);
                                assert!(first.truncated_before.is_none());
                                txn.open_table(ENTRIES)
                                    .unwrap()
                                    .insert(missing_key.as_slice(), missing_value.as_slice())
                                    .unwrap();
                                txn.commit().unwrap();
                                Ok(())
                            },
                        )
                    })
                    .await;

                    assert_eq!(expire().await.unwrap(), 2);
                    let expired = move |db: &MetadataDb| {
                        let read = db.read_txn().unwrap();
                        assert_eq!(read.open_table(ENTRIES).unwrap().len().unwrap(), 10);
                        assert_eq!(read.open_table(AGE).unwrap().len().unwrap(), 10);
                        let snapshot = HistorySnapshot::open(&read, retention, 0).unwrap();
                        let first = snapshot.page(memory(1), None, budget).unwrap();
                        assert!(first.items.is_empty());
                        assert_eq!(first.truncated_before, Some(HistoryPosition::new(1, 1, 0)));
                        let recent = snapshot.page(memory(12), None, budget).unwrap();
                        assert_eq!(recent.items.len(), 1);
                        assert_eq!(recent.items[0].position, HistoryPosition::new(20, 12, 0));
                    };
                    edit_records(&owner, key, move |ctx| {
                        ctx.records()
                            .commit_with_records(ctx.placement(), unavailable, |db, _| {
                                expired(db);
                                Ok(())
                            })
                    })
                    .await;
                    assert_eq!(
                        owner
                            .expire_history(namespace, SpaceId::from([99; 16]), 20, budget)
                            .await
                            .unwrap(),
                        0
                    );
                    drop(published);
                    owner.close().await;

                    // A cold open returns an unlogged delete claim to Active,
                    // so its expired history stays eligible.
                    let control = stores.get(namespace).unwrap();
                    begin_space_retirement(control.db(), identity, namespace, [98; 16]).unwrap();
                    let owner = make_owner();
                    assert_eq!(
                        owner
                            .expire_history(namespace, key.space(), 20, budget)
                            .await
                            .unwrap(),
                        2
                    );
                    let placement = SpacePlacements::new(
                        control.db(),
                        stores.catalog().lookup(namespace).unwrap().uuid(),
                        NonZeroU64::MIN,
                    )
                    .unwrap()
                    .lookup(key.space())
                    .unwrap()
                    .unwrap();
                    assert!(matches!(placement.state(), PlacementState::Active(_)));

                    // A space whose delete is under way removes nothing.
                    let published = owner.registry.resident(key).unwrap();
                    let slot = owner.registry.slot(key).unwrap();
                    owner
                        .registry
                        .begin_retire(
                            &slot,
                            brain_core::RequestId(uuid::Uuid::from_bytes([98; 16])),
                        )
                        .unwrap();
                    assert_eq!(
                        owner
                            .expire_history(namespace, key.space(), 20, budget)
                            .await
                            .unwrap(),
                        0
                    );
                    assert!(owner.registry.abort_retire(&slot));
                    edit_records(&owner, key, |ctx| {
                        ctx.records()
                            .commit_with_records(ctx.placement(), unavailable, |db, _| {
                                let read = db.read_txn().unwrap();
                                assert_eq!(read.open_table(ENTRIES).unwrap().len().unwrap(), 8);
                                assert_eq!(read.open_table(AGE).unwrap().len().unwrap(), 8);
                                Ok(())
                            })
                    })
                    .await;
                    drop((slot, published));
                    owner.close().await;
                    assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
                    Ok(())
                })
                .await
                .expect("history expiry fixture timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn history_expiry_leaves_a_closed_space_closed_until_its_oldest_history_is_due() {
        let (root, keys, caller) = published_encode_fixture();
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(15), async move {
                    let shard_root = root.path().join("0");
                    let paths = ShardPaths::at(&shard_root);
                    let shared = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
                    let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
                    let retention = HistoryRetention::new(
                        NonZeroU32::new(100).unwrap(),
                        NonZeroU64::new(10).unwrap(),
                    );
                    let (wal, drain) = channel_wal_sink();
                    let make_owner = || {
                        Arc::new(
                            SpaceOperations::new(
                                stores.clone(),
                                Some(Arc::clone(&keys)),
                                wal.clone(),
                                RedbCommittedWatermark::new(),
                            )
                            .unwrap()
                            .with_history_retention(retention)
                            .unwrap(),
                        )
                    };
                    let seed_owner = make_owner();
                    let key = seed_owner.slot_key(&caller).await.unwrap();
                    let namespace = key.namespace();
                    let seed = seed_owner
                        .published(key, JobClass::Foreground, None)
                        .await
                        .unwrap();
                    // History stamped 5 and 10: due once `now` passes 15, then 20.
                    edit_records(&seed_owner, key, move |ctx| {
                        ctx.records()
                            .commit_with_records(ctx.placement(), unavailable, |_, txn| {
                                for slot in 1..=2 {
                                    append_history(
                                        &txn,
                                        MemoryId::pack(namespace.raw(), slot, 1),
                                        5 * slot,
                                        slot,
                                        &[HistoryEvent {
                                            change: HistoryChange::Stored,
                                            by_memory: None,
                                            actor: None,
                                        }],
                                        retention,
                                    )
                                    .unwrap();
                                }
                                txn.commit().unwrap();
                                Ok(())
                            })
                    })
                    .await;
                    drop(seed);
                    seed_owner.close().await;

                    let budget = NonZeroUsize::new(2).unwrap();
                    let owner = make_owner();
                    for now in [0, 10, 15] {
                        assert_eq!(
                            owner
                                .expire_history(namespace, key.space(), now, budget)
                                .await
                                .unwrap(),
                            0
                        );
                        assert!(
                            owner.registry.resident(key).is_none(),
                            "nothing is due at {now}, so the space stays closed"
                        );
                    }
                    assert_eq!(
                        owner
                            .expire_history(namespace, key.space(), 16, budget)
                            .await
                            .unwrap(),
                        1
                    );
                    assert!(
                        owner.registry.resident(key).is_some(),
                        "due history opens the space"
                    );
                    owner.close().await;

                    let owner = make_owner();
                    assert_eq!(
                        owner
                            .expire_history(namespace, key.space(), 20, budget)
                            .await
                            .unwrap(),
                        0
                    );
                    assert!(
                        owner.registry.resident(key).is_none(),
                        "the close recorded the next oldest stamp, which is not yet due"
                    );
                    owner.close().await;
                    assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
                    Ok(())
                })
                .await
                .expect("history expiry fixture timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn history_expiry_reopens_a_closed_generation_with_expired_versions() {
        use brain_metadata::RowScope;
        use brain_storage::wal::Lsn;

        let (root, keys, caller) = published_encode_fixture();
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(15), async move {
                    let shard_root = root.path().join("0");
                    let paths = ShardPaths::at(&shard_root);
                    let shared = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
                    let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
                    let retention =
                        HistoryRetention::new(NonZeroU32::MIN, NonZeroU64::new(10).unwrap());
                    let (wal, drain) = channel_wal_sink();
                    let make_owner = || {
                        Arc::new(
                            SpaceOperations::new(
                                stores.clone(),
                                Some(Arc::clone(&keys)),
                                wal.clone(),
                                RedbCommittedWatermark::new(),
                            )
                            .unwrap()
                            .with_history_retention(retention)
                            .unwrap(),
                        )
                    };
                    let seed_owner = make_owner();
                    let key = seed_owner.slot_key(&caller).await.unwrap();
                    let scope = RowScope::new(key.namespace(), key.space());
                    edit_records(&seed_owner, key, move |ctx| {
                        ctx.records()
                            .commit_with_records(ctx.placement(), unavailable, |_, txn| {
                                for ordinal in 0..=1 {
                                    txn.stage_record_publication(scope, Lsn(1), ordinal, 5)
                                        .unwrap();
                                }
                                txn.commit().unwrap();
                                Ok(())
                            })
                    })
                    .await;
                    seed_owner.close().await;

                    let budget = NonZeroUsize::MIN;
                    let owner = make_owner();
                    let expire =
                        |now| owner.expire_history(key.namespace(), key.space(), now, budget);
                    assert_eq!(expire(15).await.unwrap(), 0);
                    assert!(owner.registry.resident(key).is_none());
                    assert_eq!(expire(16).await.unwrap(), 1, "aged versions open the space");
                    assert!(owner.registry.resident(key).is_some());
                    owner.close().await;

                    let owner = make_owner();
                    assert_eq!(
                        owner
                            .expire_history(key.namespace(), key.space(), 17, budget)
                            .await
                            .unwrap(),
                        0
                    );
                    assert!(
                        owner.registry.resident(key).is_none(),
                        "a floor anchor stays closed"
                    );
                    owner.close().await;
                    assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
                    Ok(())
                })
                .await
                .expect("history expiry fixture timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn history_expiry_skips_a_space_that_failed_its_repair_check_and_the_space_refuses_with_its_cause(
    ) {
        let (root, keys, caller) = published_encode_fixture();
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(15), async move {
                    let shard_root = root.path().join("0");
                    let paths = ShardPaths::at(&shard_root);
                    let shared = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
                    let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
                    let (wal, drain) = channel_wal_sink();
                    let seed_owner = Arc::new(
                        SpaceOperations::new(
                            stores.clone(),
                            Some(Arc::clone(&keys)),
                            wal.clone(),
                            RedbCommittedWatermark::new(),
                        )
                        .unwrap(),
                    );
                    let key = seed_owner.slot_key(&caller).await.unwrap();
                    let seed = seed_owner
                        .published(key, JobClass::Foreground, None)
                        .await
                        .unwrap();
                    let identity = seed.identity();
                    drop(seed);
                    seed_owner.close().await;

                    let cause = "generation lexical custody unavailable: fixture";
                    let machine = brain_core::bounds::active();
                    let owner = Arc::new(
                        SpaceOperations::with_bounds(
                            stores,
                            Some(Arc::clone(&keys)),
                            wal,
                            RedbCommittedWatermark::new(),
                            super::super::RegistryBounds::for_shard(
                                machine,
                                machine.requests_per_shard,
                            ),
                            None,
                            std::collections::HashMap::from([(identity, cause.to_owned())]),
                            super::super::stats_rebuild::test_executor(),
                            None,
                        )
                        .unwrap(),
                    );
                    let budget = NonZeroUsize::new(2).unwrap();
                    for _cycle in 0..2 {
                        assert_eq!(
                            owner
                                .expire_history(key.namespace(), key.space(), 20, budget)
                                .await
                                .unwrap(),
                            0
                        );
                    }
                    let refused = owner
                        .published(key, JobClass::Foreground, None)
                        .await
                        .err()
                        .expect("the faulted space refuses");
                    assert!(
                        matches!(&refused, OpError::SpaceRepairFaulted { detail } if detail == cause),
                        "{refused:?}"
                    );
                    owner.close().await;
                    drop(drain);
                    Ok(())
                })
                .await
                .expect("history expiry fixture timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
