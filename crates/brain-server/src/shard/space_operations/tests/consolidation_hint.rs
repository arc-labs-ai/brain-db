//! The consolidation hint of one space: a link record carrying a similarity
//! edge marks the space before it reaches the WAL, and a record without one
//! leaves it unmarked.

use brain_metadata::{
    consolidation_queue, LinkStageOutcome, SimilarLink, SourceLinks, SpaceLinkBatch, SpaceWork,
};
use brain_workers::workers::SpaceDerivationPortError;

use super::derivation::{encode, target};
use super::*;

fn limit() -> NonZeroUsize {
    NonZeroUsize::new(16).unwrap()
}

/// Memory 1 links to memory 2 at `weight`; memory 2 has nothing to link.
fn batch(fixture: &Fixture, weight: f32) -> SpaceLinkBatch {
    let linked = SourceLinks::new(
        fixture.memory(1),
        LinkStageOutcome::Linked,
        vec![SimilarLink::new(fixture.memory(2), weight).unwrap()],
        LinkStageOutcome::Empty,
        None,
    )
    .unwrap();
    sources(fixture, linked)
}

/// Neither memory has a similarity peer.
fn unlinked_batch(fixture: &Fixture) -> SpaceLinkBatch {
    sources(fixture, SourceLinks::empty(fixture.memory(1)).unwrap())
}

/// A record of `first` and memory 2 with nothing to link.
fn sources(fixture: &Fixture, first: SourceLinks) -> SpaceLinkBatch {
    let unlinked = SourceLinks::empty(fixture.memory(2)).unwrap();
    SpaceLinkBatch::new(
        fixture.first,
        fixture.namespace,
        [0x4C; 16],
        100,
        vec![first, unlinked],
    )
    .unwrap()
}

/// Encodes memories 1 and 2 of one subject, then stages `batch` and answers
/// the spaces whose consolidation hint is set while its WAL record is
/// pending, and once it is applied.
async fn hinted_around_link(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    batch: SpaceLinkBatch,
) -> (Vec<SpaceDerivationTarget>, Vec<SpaceDerivationTarget>) {
    encode(fixture, owner, drain, 1, 1).await;
    encode(fixture, owner, drain, 2, 2).await;
    let first = target(fixture, fixture.first);
    let commit = {
        let owner = owner.clone();
        glommio::spawn_local(async move {
            for _ in 0..100 {
                match owner.clone().commit_links(first, batch.clone()).await {
                    Err(SpaceDerivationPortError::QueueFull { .. }) => {
                        glommio::timer::sleep(Duration::from_millis(1)).await;
                    }
                    answered => return answered,
                }
            }
            panic!("the background seat never freed");
        })
    };
    let message = drain.recv_async().await.unwrap();
    let before_apply = hinted(owner).await;
    deliver(message, owner, Lsn(3));
    commit.await.unwrap();
    (before_apply, hinted(owner).await)
}

async fn hinted(owner: &Arc<SpaceOperations>) -> Vec<SpaceDerivationTarget> {
    owner
        .clone()
        .hinted_targets(SpaceWork::Consolidation, limit())
        .await
        .unwrap()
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

#[test]
fn a_similarity_edge_marks_the_consolidation_hint_before_the_wal() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        let (before_apply, applied) =
            hinted_around_link(&fixture, &owner, &drain, batch(&fixture, 0.9)).await;
        assert_eq!(before_apply, [first], "marked before the record syncs");
        assert_eq!(applied, [first]);
        assert_eq!(
            queued(&fixture, &owner).await,
            [fixture.memory(1), fixture.memory(2)]
        );
        owner.close().await;
    });
}

#[test]
fn a_record_without_a_similarity_edge_leaves_the_consolidation_hint_unset() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let (before_apply, applied) =
            hinted_around_link(&fixture, &owner, &drain, unlinked_batch(&fixture)).await;
        assert!(before_apply.is_empty() && applied.is_empty());
        assert!(queued(&fixture, &owner).await.is_empty());
        owner.close().await;
    });
}
