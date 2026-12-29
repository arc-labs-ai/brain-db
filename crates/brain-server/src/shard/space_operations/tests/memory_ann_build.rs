//! The background build of a resident generation's memory ANN index: started
//! only when a plan asked for it, at most once per generation, charged to the
//! shard's index budget, and counted in the shard's footprint once built.

use brain_planner::executor::{ann_bytes_per_node, AnnBuildStart, ResidentSpaceVectors};
use brain_planner::query::AnnState;

use super::derivation::encode;
use super::*;

/// The fixture's space operations with an index budget of `bytes`.
fn owner_with_vector_budget(
    fixture: &Fixture,
    bytes: u64,
) -> (Arc<SpaceOperations>, flume::Receiver<WalAppendMessage>) {
    let (wal, drain) = channel_wal_sink();
    let owner = SpaceOperations::new(
        fixture.stores.clone(),
        Some(Arc::clone(&fixture.keys)),
        wal,
        RedbCommittedWatermark::new(),
    )
    .unwrap()
    .with_vector_budget(bytes);
    (Arc::new(owner), drain)
}

/// Three encoded memories in the fixture's first space, and its published
/// vector sets.
async fn three_memories(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
) -> (SlotKey, Arc<ResidentSpaceVectors>) {
    for slot in 1..=3 {
        encode(fixture, owner, drain, slot, slot).await;
    }
    let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
    let vectors = Arc::clone(
        owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap()
            .vectors(),
    );
    (key, vectors)
}

/// The index's state once its build left `Building`.
async fn settled(vectors: &ResidentSpaceVectors) -> AnnState {
    for _ in 0..1000 {
        let state = vectors.memory_ann().pin().state();
        if state != AnnState::Building {
            return state;
        }
        glommio::timer::sleep(Duration::from_millis(1)).await;
    }
    panic!("the build never ended");
}

#[test]
fn a_wanted_index_is_built_once_in_the_background_over_every_active_vector() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = owner_with_vector_budget(&fixture, u64::MAX);
        let (key, vectors) = three_memories(&fixture, &owner, &drain).await;
        let ann = vectors.memory_ann();

        owner.start_memory_ann_build(key, &vectors);
        assert_eq!(
            ann.pin().state(),
            AnnState::Absent,
            "an index no plan asked for is never built"
        );

        ann.want(3);
        owner.start_memory_ann_build(key, &vectors);
        assert_eq!(
            ann.begin_build(&owner.vector_budget),
            AnnBuildStart::NotWanted,
            "the started build is the generation's only one"
        );
        assert_eq!(
            settled(&vectors).await,
            AnnState::Ready {
                nodes: 3,
                tombstoned: 0
            }
        );
        let footprint = owner.registry_sample().footprint();
        let (label, bytes) = footprint.bytes()[4];
        assert_eq!(label, "memory_ann");
        assert_eq!(bytes, 3 * ann_bytes_per_node(ann.params()));
        assert_eq!(owner.vector_budget.reserved(), bytes);
        drop(vectors);
        owner.close().await;
    });
}

#[test]
fn an_index_past_the_shard_budget_is_refused_before_its_build_and_holds_no_bytes() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let one_node = ann_bytes_per_node(brain_index::IndexParams::default());
        let (owner, drain) = owner_with_vector_budget(&fixture, one_node);
        let (key, vectors) = three_memories(&fixture, &owner, &drain).await;

        vectors.memory_ann().want(3);
        owner.start_memory_ann_build(key, &vectors);
        let AnnState::Refused(refusal) = vectors.memory_ann().pin().state() else {
            panic!("three nodes cannot fit a one-node budget");
        };
        assert_eq!(refusal.rows(), 3);
        assert_eq!(refusal.needed(), 3 * one_node);
        assert_eq!(refusal.available(), one_node);
        assert_eq!(owner.vector_budget.reserved(), 0);
        assert_eq!(owner.registry_sample().footprint().bytes()[4].1, 0);
        drop(vectors);
        owner.close().await;
    });
}
