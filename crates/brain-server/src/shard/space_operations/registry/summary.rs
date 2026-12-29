//! The space summary of a generation leaving residency: its registry row,
//! recorded in the namespace control store so SPACE_LIST reads the space
//! without opening it. See `brain_metadata::SpaceSummaries`.

use brain_core::NamespaceId;
use brain_metadata::{SpaceSummaries, SpaceSummary};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::ResidentSpaceRecords;

/// Where a closing generation records its summary.
pub struct ClosingSummary {
    stores: NamespaceStores,
    namespace: NamespaceId,
}

impl ClosingSummary {
    pub fn new(stores: NamespaceStores, namespace: NamespaceId) -> Self {
        Self { stores, namespace }
    }

    /// Record the registry row, oldest retained history stamp, and oldest
    /// tombstone instant as the space's summary. The caller owns `records`
    /// alone. A failure leaves the space without a summary. Blocking pool only.
    pub fn record(&self, records: &ResidentSpaceRecords) {
        let identity = records.identity();
        let recorded = records
            .try_read(identity)
            .map_err(|error| error.to_string())
            .and_then(|read| {
                let row = read.registry_read().map_err(|error| error.to_string())?;
                let oldest_history_stamp = read
                    .oldest_history_stamp()
                    .map_err(|error| error.to_string())?;
                let oldest_tombstone =
                    read.oldest_tombstone().map_err(|error| error.to_string())?;
                Ok((row, oldest_history_stamp, oldest_tombstone))
            })
            .and_then(|(row, oldest_history_stamp, oldest_tombstone)| {
                row.map(|row| (row, oldest_history_stamp, oldest_tombstone))
                    .ok_or_else(|| "the generation has no registry row".to_owned())
            })
            .and_then(|(row, oldest_history_stamp, oldest_tombstone)| {
                let control = self
                    .stores
                    .get(self.namespace)
                    .map_err(|error| error.to_string())?;
                let summary = SpaceSummary::new(
                    row.space_string,
                    row.created_at_unix_nanos,
                    row.last_active_unix_nanos,
                    row.memory_count,
                    row.session_count,
                    oldest_history_stamp,
                    oldest_tombstone,
                );
                SpaceSummaries::new(control.db())
                    .record(&[(identity, summary)])
                    .map_err(|error| error.to_string())
            });
        if let Err(error) = recorded {
            tracing::warn!(
                error = %error,
                space_id = %identity.space().0,
                "space summary was not recorded; listing reads the space from its records"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId, TrustTier};
    use brain_metadata::cascade::ForgetGrace;
    use brain_metadata::space_stats::{record_transition, StatsBudget, StatsImage};
    use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::{MetadataDb, RowScope, SpaceSummaries};
    use brain_ops::writer::channel_wal_sink;
    use brain_ops::RedbCommittedWatermark;
    use brain_planner::executor::context::NamespaceStores;
    use brain_storage::ShardPaths;

    use crate::shard::space_operations::writes::RecordsEdit;
    use crate::shard::space_operations::{
        errors::unavailable, published_encode_fixture, JobClass, SpaceOperations,
    };

    #[test]
    fn a_close_records_the_oldest_tombstone_in_the_space_summary() {
        let (root, keys, caller) = published_encode_fixture();
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(15), async move {
                    let shard_root = root.path().join("0");
                    let paths = ShardPaths::at(&shard_root);
                    let shared = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
                    let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
                    let (wal, _drain) = channel_wal_sink();
                    let owner = Arc::new(
                        SpaceOperations::new(
                            stores.clone(),
                            Some(keys),
                            wal,
                            RedbCommittedWatermark::new(),
                        )
                        .unwrap(),
                    );
                    let key = owner.slot_key(&caller).await.unwrap();
                    let published = owner
                        .published(key, JobClass::Foreground, None)
                        .await
                        .unwrap();
                    let identity = published.identity();
                    let scope = RowScope::new(key.namespace(), key.space());
                    owner
                        .submit(
                            key,
                            RecordsEdit::new(move |ctx| {
                                ctx.records().commit_with_records(
                                    ctx.placement(),
                                    unavailable,
                                    |_, txn| {
                                        for (slot, instant, hard) in [(1, 50, true), (2, 30, false)]
                                        {
                                            let id =
                                                MemoryId::pack(scope.namespace().raw(), slot, 1);
                                            let mut row = MemoryMetadata::new_active(
                                                id,
                                                scope.namespace(),
                                                scope.space(),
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
                                            row.flags &= !flags::ACTIVE;
                                            row.tombstoned_at_unix_nanos = Some(instant);
                                            if hard {
                                                row.flags |= flags::HARD_FORGOTTEN;
                                            }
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

                    let mut sibling_caller = caller;
                    sibling_caller.space_id = SpaceId::from([6; 16]);
                    let sibling_key = owner.slot_key(&sibling_caller).await.unwrap();
                    let sibling = owner
                        .published(sibling_key, JobClass::Foreground, None)
                        .await
                        .unwrap();
                    let sibling_identity = sibling.identity();
                    drop((published, sibling));
                    owner.close().await;

                    let control = stores.get(key.namespace()).unwrap();
                    let summaries = SpaceSummaries::new(control.db())
                        .read(&[identity, sibling_identity])
                        .unwrap();
                    let grace = ForgetGrace::new(Duration::from_nanos(10)).unwrap();
                    let summary = summaries[0].as_ref().expect("tombstoned space summary");
                    assert!(!summary.holds_reclaimable(grace, 39));
                    assert!(summary.holds_reclaimable(grace, 40));
                    let sibling_summary = summaries[1].as_ref().expect("empty space summary");
                    assert!(!sibling_summary.holds_reclaimable(grace, u64::MAX));
                    Ok(())
                })
                .await
                .expect("space summary fixture timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
