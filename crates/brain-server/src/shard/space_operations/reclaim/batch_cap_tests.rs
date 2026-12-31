//! One reclaim job logs at most one space transaction's worth of members,
//! whatever budget its caller passes.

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

use super::*;
use crate::shard::space_operations::{published_encode_fixture, writes::RecordsEdit};

#[test]
fn a_budget_above_the_transaction_member_limit_reclaims_one_full_transaction() {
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
                let owner = Arc::new(
                    SpaceOperations::new(stores, Some(keys), wal, RedbCommittedWatermark::new())
                        .unwrap(),
                );
                let key = owner.slot_key(&caller).await.unwrap();
                let namespace = key.namespace();
                let space = key.space();
                let due = u32::try_from(MAX_SPACE_TRANSACTION_OPS + 1).unwrap();
                owner
                    .submit(
                        key,
                        RecordsEdit::new(move |ctx| {
                            ctx.records().commit_with_records(
                                ctx.placement(),
                                unavailable,
                                |_, txn| {
                                    for slot in 1..=due {
                                        let id = MemoryId::pack(namespace.raw(), slot.into(), 1);
                                        let mut row = MemoryMetadata::new_active(
                                            id,
                                            namespace,
                                            space,
                                            SessionId(0),
                                            slot.into(),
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
                                        row.tombstoned_at_unix_nanos = Some(1);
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

                let budget = MAX_SPACE_TRANSACTION_OPS * 2;
                let sync = async {
                    let message = drain.recv_async().await.unwrap();
                    assert_eq!(message.records.len(), 1);
                    let transaction =
                        SpaceTransactionPayload::decode(&message.records[0].payload).unwrap();
                    assert_eq!(transaction.members().len(), MAX_SPACE_TRANSACTION_OPS);
                    message
                        .reply
                        .send(Ok(vec![brain_storage::wal::DurableLsn::fixture(Lsn(1))]))
                        .unwrap();
                };
                let (count, ()) =
                    tokio::join!(owner.reclaim_expired(namespace, space, 100, budget), sync);
                assert_eq!(count.unwrap(), MAX_SPACE_TRANSACTION_OPS);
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
