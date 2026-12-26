//! The consolidation reads of one space: a link record with a strong
//! similarity edge marks the space, its queued memories are read with their
//! similarity neighbourhood from one snapshot, its sources' texts are read
//! for summarising, and its hint clears once its queue is empty.

use brain_metadata::{LinkStageOutcome, SimilarLink, SourceLinks, SpaceLinkBatch};
use brain_workers::workers::space_consolidation::ConsolidationApplied;
use brain_workers::workers::SpaceDerivationPortError;

use super::super::consolidation::ConsolidationCommit;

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
    let unlinked = SourceLinks::empty(fixture.memory(2)).unwrap();
    SpaceLinkBatch::new(
        fixture.first,
        fixture.namespace,
        [0x4C; 16],
        100,
        vec![linked, unlinked],
    )
    .unwrap()
}

/// `call`'s answer once the space's background seat, which a just-answered
/// write may still hold, is free.
async fn when_free<T, F, Fut>(mut call: F) -> Result<T, SpaceDerivationPortError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, SpaceDerivationPortError>>,
{
    for _ in 0..100 {
        match call().await {
            Err(SpaceDerivationPortError::QueueFull { .. }) => {
                glommio::timer::sleep(Duration::from_millis(1)).await;
            }
            answered => return answered,
        }
    }
    panic!("the background seat never freed");
}

/// Encodes memories 1 and 2 of one subject and commits `batch` at LSN 3.
async fn linked(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    batch: SpaceLinkBatch,
) {
    encode(fixture, owner, drain, 1, 1).await;
    encode(fixture, owner, drain, 2, 2).await;
    let first = target(fixture, fixture.first);
    let commit = {
        let owner = owner.clone();
        glommio::spawn_local(async move {
            when_free(|| owner.clone().commit_links(first, batch.clone())).await
        })
    };
    let message = drain.recv_async().await.unwrap();
    deliver(message, owner, Lsn(3));
    commit.await.unwrap();
}

#[test]
fn strong_similarity_marks_the_space_and_loads_its_cluster() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        let (one, two) = (fixture.memory(1), fixture.memory(2));
        linked(&fixture, &owner, &drain, batch(&fixture, 0.9)).await;
        assert_eq!(
            owner.clone().consolidation_targets(limit()).await.unwrap(),
            [first]
        );

        let graph = owner
            .clone()
            .consolidation_graph(first, limit())
            .await
            .unwrap();
        assert_eq!(graph.identity(), fixture.first);
        assert_eq!(graph.loaded(), [one, two]);
        let plan = graph.plan();
        let [cluster] = plan.clusters() else {
            panic!("one mutual pair: {plan:?}");
        };
        assert_eq!(cluster.sources(), [one, two]);
        assert!(plan.unclustered().is_empty());

        // The queue still holds both memories, so the hint stays.
        assert!(!when_free(|| owner.clone().clear_consolidation_hint(first))
            .await
            .unwrap());
        assert_eq!(
            owner.clone().consolidation_targets(limit()).await.unwrap(),
            [first]
        );

        // The sibling space holds no queued memory.
        let sibling = target(&fixture, fixture.sibling);
        let graph = owner
            .clone()
            .consolidation_graph(sibling, limit())
            .await
            .unwrap();
        assert!(graph.loaded().is_empty());
        owner.close().await;
    });
}

#[test]
fn consolidation_texts_read_each_active_source_in_order() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        let (one, two) = (fixture.memory(1), fixture.memory(2));
        linked(&fixture, &owner, &drain, batch(&fixture, 0.9)).await;

        let (namespace, read) = owner
            .clone()
            .consolidation_texts(first, vec![two, one])
            .await
            .unwrap();
        assert_eq!(namespace, NAMESPACE);
        let read = read.unwrap();
        assert_eq!(read.texts, vec![TEXT.to_owned(), TEXT.to_owned()]);
        // Neither source states a said-at.
        assert_eq!(read.said_at, None);

        // A source that is not an active memory of the space has no text.
        let (_, texts) = owner
            .clone()
            .consolidation_texts(first, vec![one, fixture.memory(9)])
            .await
            .unwrap();
        assert!(texts.is_none());
        owner.close().await;
    });
}

#[test]
fn consolidation_hint_clears_once_its_queue_is_settled() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        linked(&fixture, &owner, &drain, batch(&fixture, 0.9)).await;
        let settle = ConsolidationCommit::Settle {
            memories: vec![fixture.memory(1), fixture.memory(2)],
        };
        let commit = {
            let owner = owner.clone();
            glommio::spawn_local(async move { owner.commit_consolidation(first, settle).await })
        };
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(4));
        assert_eq!(commit.await.unwrap(), ConsolidationApplied::Settled);

        let graph = owner
            .clone()
            .consolidation_graph(first, limit())
            .await
            .unwrap();
        assert!(graph.loaded().is_empty());
        assert!(when_free(|| owner.clone().clear_consolidation_hint(first))
            .await
            .unwrap());
        assert!(owner
            .clone()
            .consolidation_targets(limit())
            .await
            .unwrap()
            .is_empty());
        owner.close().await;
    });
}
