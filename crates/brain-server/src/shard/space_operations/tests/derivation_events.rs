//! The live subscribe events a space's writes publish: each inserted memory
//! its `Encoded` event, each applied derivation one typed-graph event per
//! object it committed, naming the memory whose derivation committed it.

use brain_protocol::envelope::response::EventType;
use brain_protocol::GraphEventPayload;
use brain_workers::workers::DerivationMemberOutcome;

use super::derivation::{encode, target};
use super::*;

fn drain_events(
    observer: &mut tokio::sync::broadcast::Receiver<brain_ops::EventEnvelope>,
) -> Vec<brain_ops::EventEnvelope> {
    std::iter::from_fn(|| observer.try_recv().ok()).collect()
}

#[test]
fn derivations_publish_the_objects_they_committed_for_their_memory() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (wal, drain) = channel_wal_sink();
        let events = Arc::new(brain_ops::EventBus::default());
        let mut observer = events.receiver();
        let owner = Arc::new(
            SpaceOperations::new(
                fixture.stores.clone(),
                Some(Arc::clone(&fixture.keys)),
                wal,
                RedbCommittedWatermark::new(),
            )
            .unwrap()
            .with_events(events),
        );
        let space = target(&fixture, fixture.first);

        encode(&fixture, &owner, &drain, 1, 2).await;
        let encoded = drain_events(&mut observer);
        assert_eq!(encoded.len(), 1, "{encoded:?}");
        assert_eq!(encoded[0].event_type, EventType::Encoded);
        assert_eq!(encoded[0].memory_id, fixture.memory(1));
        assert_eq!(encoded[0].lsn, 2);

        let member = AssertionFixture::PERSON
            .load(&owner, space, fixture.memory(1))
            .await;
        let commit = glommio::spawn_local(owner.clone().commit_derivations(
            space,
            vec![member],
            brain_workers::workers::CommitGate::default(),
        ));
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(3));
        let outcomes = commit.await.unwrap();
        let [DerivationMemberOutcome::Committed(committed)] = outcomes.as_slice() else {
            panic!("the derivation commits: {outcomes:?}");
        };
        let published = drain_events(&mut observer);
        assert!(published
            .iter()
            .all(|event| event.memory_id == fixture.memory(1)
                && event.space_id == fixture.first.space()
                && event.timestamp_unix_nanos != 0));
        let entities: Vec<_> = published
            .iter()
            .filter_map(|event| match &event.graph_payload {
                Some(GraphEventPayload::EntityCreated(entity)) => {
                    Some(entity.canonical_name.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(entities, ["Priya Nair"]);
        let statements: Vec<_> = published
            .iter()
            .filter_map(|event| match &event.graph_payload {
                Some(GraphEventPayload::StatementCreated(statement)) => Some(statement),
                _ => None,
            })
            .collect();
        assert_eq!(statements.len() as u32, committed.counts().statements);
        assert!(
            statements[0].predicate.ends_with("affect"),
            "{statements:?}"
        );
        assert_eq!(statements[0].kind, 1);

        // The entity is on record: a later memory naming it creates none.
        encode(&fixture, &owner, &drain, 2, 4).await;
        drain_events(&mut observer);
        let member = AssertionFixture::PERSON
            .load(&owner, space, fixture.memory(2))
            .await;
        let commit = glommio::spawn_local(owner.clone().commit_derivations(
            space,
            vec![member],
            brain_workers::workers::CommitGate::default(),
        ));
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(5));
        commit.await.unwrap();
        let later = drain_events(&mut observer);
        assert!(later
            .iter()
            .all(|event| event.memory_id == fixture.memory(2)));
        assert!(!later
            .iter()
            .any(|event| event.event_type == EventType::EntityCreated));
        owner.close().await;
    });
}
