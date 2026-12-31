//! Reclamation skips a space that failed its repair check: the pass counts nothing reclaimed
//! for it and goes on, the space keeps its due tombstones and refuses its readers with the
//! cause, and an owner whose repair check passes reclaims them.

use std::collections::HashMap;
use std::time::Duration;

use brain_core::{MemoryId, MemoryKind, SessionId, TrustTier};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::space_stats::{record_transition, StatsBudget, StatsImage};
use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_ops::writer::channel_wal_sink;
use brain_ops::RedbCommittedWatermark;
use brain_planner::executor::context::NamespaceStores;
use brain_storage::ShardPaths;

use super::super::stats_rebuild::test_executor;
use super::super::RegistryBounds;
use super::*;
use crate::shard::space_operations::{published_encode_fixture, writes::RecordsEdit};

/// The tombstone's instant and the pass's: past the fixture's grace, so the tombstone is due.
const TOMBSTONED_AT: u64 = 8;
const NOW: u64 = 20;

#[test]
fn reclamation_skips_a_space_that_failed_its_repair_check_and_leaves_its_tombstones_due() {
    let (root, keys, caller) = published_encode_fixture();
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            glommio::timer::timeout(Duration::from_secs(30), async move {
                let shard_root = root.path().join("0");
                let paths = ShardPaths::at(&shard_root);
                let grace = ForgetGrace::new(Duration::from_nanos(1)).unwrap();
                let shared = Arc::new(
                    MetadataDb::open(paths.metadata_db())
                        .unwrap()
                        .with_forget_grace(grace),
                );
                let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
                let (wal, drain) = channel_wal_sink();
                let owner_with = |faults: HashMap<_, String>| {
                    let machine = brain_core::bounds::active();
                    Arc::new(
                        SpaceOperations::with_bounds(
                            stores.clone(),
                            Some(Arc::clone(&keys)),
                            wal.clone(),
                            RedbCommittedWatermark::new(),
                            RegistryBounds::for_shard(machine, machine.requests_per_shard),
                            None,
                            faults,
                            test_executor(),
                            None,
                        )
                        .unwrap(),
                    )
                };

                let seed_owner = owner_with(HashMap::new());
                let key = seed_owner.slot_key(&caller).await.unwrap();
                let (namespace, space) = (key.namespace(), key.space());
                seed_owner
                    .submit(
                        key,
                        RecordsEdit::new(move |ctx| {
                            ctx.records().commit_with_records(
                                ctx.placement(),
                                unavailable,
                                |_, txn| {
                                    let id = MemoryId::pack(namespace.raw(), 1, 1);
                                    let mut row = MemoryMetadata::new_active(
                                        id,
                                        namespace,
                                        space,
                                        SessionId(0),
                                        1,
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
                                    row.tombstoned_at_unix_nanos = Some(TOMBSTONED_AT);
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
                let identity = seed_owner
                    .published(key, JobClass::Foreground, None)
                    .await
                    .unwrap()
                    .identity();
                seed_owner.close().await;

                let cause = "generation lexical custody unavailable: fixture";
                let faulted = owner_with(HashMap::from([(identity, cause.to_owned())]));
                for _pass in 0..2 {
                    assert_eq!(
                        faulted
                            .reclaim_expired(namespace, space, NOW, 2)
                            .await
                            .unwrap(),
                        0
                    );
                }
                let refused = faulted
                    .published(key, JobClass::Foreground, None)
                    .await
                    .err()
                    .expect("the faulted space refuses");
                assert!(
                    matches!(&refused, OpError::SpaceRepairFaulted { detail } if detail == cause),
                    "{refused:?}"
                );
                faulted.close().await;
                assert!(
                    matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)),
                    "the skipped space logged no reclamation"
                );

                let healthy = owner_with(HashMap::new());
                let reclaim = || healthy.reclaim_expired(namespace, space, NOW, 2);
                let sync = async {
                    let message = drain.recv_async().await.unwrap();
                    message
                        .reply
                        .send(Ok(vec![brain_storage::wal::DurableLsn::fixture(
                            brain_storage::wal::Lsn(1),
                        )]))
                        .unwrap();
                };
                let (reclaimed, ()) = tokio::join!(reclaim(), sync);
                assert_eq!(
                    reclaimed.unwrap(),
                    1,
                    "the tombstone the faulted pass skipped was still due"
                );
                healthy.close().await;
                Ok(())
            })
            .await
            .expect("reclamation fixture timed out");
        })
        .unwrap()
        .join()
        .unwrap();
}
