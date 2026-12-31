//! Consolidation commits on a space's write lane: each is one
//! `SpaceConsolidation` record, writes its memory only while its sources are
//! fresh, and settles its memories whatever it answers.

use brain_metadata::{
    consolidation_queue, LinkStageOutcome, SimilarLink, SourceLinks, SpaceLinkBatch,
};
use brain_ops::RealWriterHandle;
use brain_workers::workers::space_consolidation::ConsolidationApplied;
use redb::ReadableTable;

use super::super::consolidation::{ConsolidatedSummary, ConsolidationCommit};
use super::derivation::{encode, target};
use super::*;

const MODEL_FP: [u8; 16] = [1; 16];

fn writer(fixture: &Fixture) -> Arc<RealWriterHandle> {
    let (_, hnsw) = brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
    Arc::new(RealWriterHandle::new(fixture.stores.clone(), hnsw))
}

fn summary() -> ConsolidatedSummary {
    ConsolidatedSummary::new(
        "the user prefers short answers".into(),
        Box::new([0.5; brain_embed::VECTOR_DIM]),
        MODEL_FP,
    )
    .unwrap()
}

fn consolidate(
    fixture: &Fixture,
    tag: u8,
    sources: &[u64],
    writer: &Arc<RealWriterHandle>,
) -> ConsolidationCommit {
    ConsolidationCommit::Consolidate {
        request_id: RequestId::from([tag; 16]),
        sources: sources.iter().map(|slot| fixture.memory(*slot)).collect(),
        also_settles: Vec::new(),
        summary: summary(),
        writer: Arc::clone(writer),
    }
}

/// Encodes memories 101 and 102 of one subject at LSNs 1 and 2 and links
/// them strongly at LSN 3, which queues both for consolidation.
async fn queued_pair(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
) {
    encode(fixture, owner, drain, 101, 1).await;
    encode(fixture, owner, drain, 102, 2).await;
    let linked = SourceLinks::new(
        fixture.memory(101),
        LinkStageOutcome::Linked,
        vec![SimilarLink::new(fixture.memory(102), 0.9).unwrap()],
        LinkStageOutcome::Empty,
    )
    .unwrap();
    let batch = SpaceLinkBatch::new(
        fixture.first,
        fixture.namespace,
        [0x4C; 16],
        100,
        vec![linked, SourceLinks::empty(fixture.memory(102)).unwrap()],
    )
    .unwrap();
    let first = target(fixture, fixture.first);
    let link = {
        let owner = owner.clone();
        glommio::spawn_local(async move { owner.clone().commit_links(first, batch).await })
    };
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(3));
    link.await.unwrap();
    assert_eq!(
        queued(fixture, owner).await,
        [fixture.memory(101), fixture.memory(102)]
    );
}

/// Commits `commit`, checks it reached the WAL as one consolidation record,
/// syncs it at `lsn` and answers the lane's reply.
async fn commit(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    commit: ConsolidationCommit,
    lsn: u64,
) -> ConsolidationApplied {
    let first = target(fixture, fixture.first);
    let write = {
        let owner = owner.clone();
        glommio::spawn_local(async move { owner.commit_consolidation(first, commit).await })
    };
    let message = drain.recv_async().await.unwrap();
    let [record] = message.records.as_slice() else {
        panic!("a consolidation commit is one WAL record");
    };
    assert_eq!(record.kind, WalRecordKind::SpaceConsolidation);
    deliver(message, owner, Lsn(lsn));
    write.await.unwrap()
}

async fn queued(fixture: &Fixture, owner: &Arc<SpaceOperations>) -> Vec<MemoryId> {
    let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
    let read = owner
        .published(key, JobClass::Foreground, None)
        .await
        .unwrap()
        .read()
        .unwrap();
    read.records()
        .with_scoped_snapshot(unavailable, |txn, _| {
            consolidation_queue(txn, 8).map_err(unavailable)
        })
        .unwrap()
        .into_iter()
        .map(|(memory, _)| memory)
        .collect()
}

/// The kind of `memory`'s row in the published generation, if it has one.
async fn kind_of(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    memory: MemoryId,
) -> Option<MemoryKind> {
    let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
    let read = owner
        .published(key, JobClass::Foreground, None)
        .await
        .unwrap()
        .read()
        .unwrap();
    read.records()
        .with_scoped_snapshot(unavailable, |txn, _| {
            let rows = txn
                .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                .map_err(unavailable)?;
            let row = rows.get(memory.to_be_bytes()).map_err(unavailable)?;
            Ok::<_, OpError>(row.map(|row| row.value().kind().unwrap()))
        })
        .unwrap()
}

#[test]
fn consolidation_writes_its_memory_once_and_settles_its_sources() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let writer = writer(&fixture);
        queued_pair(&fixture, &owner, &drain).await;
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        assert!(terms_cover_records(&owner, key).await);

        let applied = commit(
            &fixture,
            &owner,
            &drain,
            consolidate(&fixture, 0xC1, &[101, 102], &writer),
            4,
        )
        .await;
        let ConsolidationApplied::Consolidated(memory) = applied else {
            panic!("fresh sources consolidate: {applied:?}");
        };
        assert!(
            terms_cover_records(&owner, key).await,
            "a consolidation commit counts its memory and covers the records"
        );
        assert_eq!(
            kind_of(&fixture, &owner, memory).await,
            Some(MemoryKind::Consolidated)
        );
        assert!(queued(&fixture, &owner).await.is_empty(), "sources settle");

        let again = commit(
            &fixture,
            &owner,
            &drain,
            consolidate(&fixture, 0xC2, &[101, 102], &writer),
            5,
        )
        .await;
        assert_eq!(
            again,
            ConsolidationApplied::Consolidated(memory),
            "consolidated sources answer the memory derived from them"
        );
        owner.close().await;
    });
}

#[test]
fn consolidation_of_a_gone_source_writes_nothing_and_still_settles() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let writer = writer(&fixture);
        queued_pair(&fixture, &owner, &drain).await;

        let applied = commit(
            &fixture,
            &owner,
            &drain,
            consolidate(&fixture, 0xC3, &[101, 199], &writer),
            4,
        )
        .await;
        assert_eq!(applied, ConsolidationApplied::Stale);
        assert_eq!(
            queued(&fixture, &owner).await,
            [fixture.memory(102)],
            "the present source leaves the queue"
        );
        owner.close().await;
    });
}

#[test]
fn consolidation_settle_only_writes_no_memory_and_empties_the_queue() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        queued_pair(&fixture, &owner, &drain).await;

        let applied = commit(
            &fixture,
            &owner,
            &drain,
            ConsolidationCommit::Settle {
                memories: vec![fixture.memory(102), fixture.memory(101)],
            },
            4,
        )
        .await;
        assert_eq!(applied, ConsolidationApplied::Settled);
        assert!(queued(&fixture, &owner).await.is_empty());
        owner.close().await;
    });
}
