//! SPACE_DELETE through the space's lane: a synced delete erases exactly its
//! generation before it answers, every later caller of the space finds it
//! absent, its sibling keeps serving, and the space can be created again as
//! a new generation. A hold, an unresolved record and a delete already under
//! way each leave the outcome the caller can rely on.

use std::cell::Cell;
use std::rc::Rc;

use brain_metadata::legal_hold::{legal_hold_set, HoldScope};
use brain_metadata::{GenerationKeyState, RowScope, SpacePlacement};
use brain_protocol::{SpaceCreateRequest, SpaceDeleteRequest};
use brain_storage::wal::payload::SpaceRetirePayload;

use super::*;

fn deleter(space: SpaceId) -> RequestCaller {
    RequestCaller::from_scope(
        space,
        [7; 16],
        [8; 16],
        NAMESPACE.into(),
        brain_metadata::api_keys::bits::FULL,
    )
    .with_space_string(format!("space-{}", space.0))
    .with_operation_key([9; 16])
}

fn delete() -> SpaceDeleteRequest {
    SpaceDeleteRequest { act_as: None }
}

fn key(fixture: &Fixture, identity: SpaceIdentity) -> SlotKey {
    SlotKey::new(fixture.namespace, identity.space()).unwrap()
}

/// The one record a delete appends: a `SpaceRetire` of exactly `identity`.
fn expect_retire(message: &WalAppendMessage, identity: SpaceIdentity) -> SpaceRetirePayload {
    let [record] = message.records.as_slice() else {
        panic!("a SPACE_DELETE issues one WAL record");
    };
    assert_eq!(record.kind, WalRecordKind::SpaceRetire);
    let order = SpaceRetirePayload::from_wal_record(record).unwrap();
    assert_eq!(order.identity(), identity);
    order
}

/// Encode memory `slot` into `identity`, its record synced at `lsn`.
async fn encode(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    identity: SpaceIdentity,
    slot: u64,
    lsn: u64,
) {
    let caller = fixture.caller(identity, None);
    let request = RequestId::from([slot as u8; 16]);
    let intent = fixture.intent(identity, &caller, slot, request, 11);
    let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
    let message = drain.recv_async().await.unwrap();
    expect_payload(&message, identity);
    deliver(message, owner, Lsn(lsn));
    write.await.unwrap();
}

async fn inspect(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    identity: SpaceIdentity,
    slot: u64,
) -> Result<String, OpError> {
    owner
        .clone()
        .inspect(
            fixture.caller(identity, None),
            MemoryInspectRequest {
                limit: None,
                cursors: Default::default(),
                trace: false,
                memory_id: fixture.memory(slot).raw(),
                section_limit: None,
                as_of: None,
                include: Vec::new(),
                act_as: None,
            },
        )
        .await
        .map(|inspected| inspected.text)
}

fn placement(fixture: &Fixture, identity: SpaceIdentity) -> Option<SpacePlacement> {
    let control = fixture.stores.get(fixture.namespace).unwrap();
    SpacePlacements::new(control.db(), fixture.paths.uuid(), LIMIT)
        .unwrap()
        .lookup(identity.space())
        .unwrap()
}

/// Whether `identity`'s root key is destroyed. The caller's owner is closed.
fn root_destroyed(fixture: &Fixture, identity: SpaceIdentity) -> bool {
    let (_, mut keystore, ring) = fixture
        .keys
        .open_generation_custody_existing(&fixture.paths)
        .unwrap()
        .into_parts();
    let state = GenerationRootKeys::new(identity, &mut keystore, &ring)
        .unwrap()
        .lookup_existing()
        .unwrap();
    matches!(state, GenerationKeyState::Destroyed(_))
}

fn is_space_absent(result: Result<impl std::fmt::Debug, OpError>) -> bool {
    matches!(result, Err(OpError::NotFound { what: "space", .. }))
}

fn is_retryable_refusal(result: Result<impl std::fmt::Debug, OpError>) -> bool {
    matches!(result, Err(OpError::NamespaceStorageUnavailable { .. }))
}

#[test]
fn space_delete_preserves_quarantined_custody_before_lane_admission() {
    assert_quarantined_delete(QuarantineOrder::BeforeAdmission);
}

#[test]
fn space_delete_preserves_quarantined_custody_after_lane_admission() {
    assert_quarantined_delete(QuarantineOrder::AfterAdmission);
}

#[derive(Clone, Copy)]
enum QuarantineOrder {
    BeforeAdmission,
    AfterAdmission,
}

fn assert_quarantined_delete(order: QuarantineOrder) {
    use brain_planner::executor::context::StoreGate;
    use futures_lite::future::{poll_once, yield_now};

    use super::super::super::quarantine::Quarantine;

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let gate = Arc::new(Quarantine::assess(fixture.stores.catalog(), None));
        let control = fixture.stores.get(fixture.namespace).unwrap();
        let placements = SpacePlacements::new(control.db(), fixture.paths.uuid(), LIMIT).unwrap();
        let (wal, drain) = channel_wal_sink();
        let owner = Arc::new(
            SpaceOperations::new(
                fixture.stores.clone().with_gate(gate.clone()),
                Some(Arc::clone(&fixture.keys)),
                wal,
                RedbCommittedWatermark::new(),
            )
            .unwrap(),
        );
        let slot_key = key(&fixture, fixture.first);
        let published = owner
            .published(slot_key, JobClass::Foreground, None)
            .await
            .unwrap();
        assert_eq!(published.identity(), fixture.first);
        drop(published);
        planning_builds_settled(&owner, slot_key).await;

        let writer = fixture.caller(fixture.first, None);
        let intent = fixture.intent(fixture.first, &writer, 1, RequestId::from([1; 16]), 11);
        let ahead = glommio::spawn_local(owner.clone().persist_encode(writer, intent));
        let held = drain.recv_async().await.unwrap();
        expect_payload(&held, fixture.first);
        let depth = || owner.registry.sample().max_lane_depth();
        let initial_depth = depth();
        assert_eq!(initial_depth, 1);

        let quarantine = || {
            gate.enter(fixture.namespace, fixture.paths.uuid(), "replica lost");
        };
        if matches!(order, QuarantineOrder::BeforeAdmission) {
            quarantine();
        }
        let mut deleting = std::pin::pin!(owner
            .clone()
            .delete_space(deleter(fixture.first.space()), delete()));
        let mut response = None;
        let until = std::time::Instant::now() + Duration::from_secs(2);
        while depth() == initial_depth && std::time::Instant::now() < until {
            response = poll_once(deleting.as_mut()).await;
            if response.is_some() {
                break;
            }
            yield_now().await;
        }
        let observed_depth = depth();
        if matches!(order, QuarantineOrder::AfterAdmission) {
            quarantine();
        }
        deliver(held, &owner, Lsn(1));
        ahead.await.unwrap();

        let result = match order {
            QuarantineOrder::BeforeAdmission => {
                assert_eq!(
                    observed_depth, initial_depth,
                    "quarantined delete entered the lane"
                );
                response.expect("quarantined delete must answer while the write is held")
            }
            QuarantineOrder::AfterAdmission => {
                assert_eq!(
                    observed_depth,
                    initial_depth + 1,
                    "delete must queue before quarantine"
                );
                assert!(response.is_none());
                deleting.await
            }
        };
        match result {
            Err(OpError::NamespaceCustodyLost { namespace, detail }) => {
                assert_eq!(namespace, fixture.paths.uuid().to_string());
                assert!(detail.starts_with("keystore.quarantined:"), "{detail}");
            }
            other => panic!("expected permanent namespace custody loss, got {other:?}"),
        }
        let placement = placements.lookup(fixture.first.space()).unwrap().unwrap();
        assert!(matches!(placement.state(), PlacementState::Active(_)));
        assert_eq!(
            owner.registry.resident(slot_key).unwrap().identity(),
            fixture.first
        );
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

#[test]
fn retire_erases_only_the_space_and_a_repeat_finds_nothing() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, fixture.first, 1, 1).await;
        encode(&fixture, &owner, &drain, fixture.first, 2, 2).await;
        encode(&fixture, &owner, &drain, fixture.sibling, 3, 3).await;
        let sibling_placement = placement(&fixture, fixture.sibling);

        let caller = deleter(fixture.first.space());
        let deleting = glommio::spawn_local(owner.clone().delete_space(caller.clone(), delete()));
        let message = drain.recv_async().await.unwrap();
        let order = expect_retire(&message, fixture.first);
        assert_eq!(order.local_namespace(), fixture.namespace);
        assert_eq!(order.request_id(), RequestId::from([9; 16]));
        deliver(message, &owner, Lsn(4));
        let response = deleting.await.unwrap();
        assert!(response.existed);
        assert_eq!(response.memories_forgotten, 2);
        assert_eq!(response.space, caller.space_string);
        assert_eq!(
            owner.watermark.load(),
            4,
            "the watermark passes the erased record"
        );

        // Every later read and write of the space finds it absent.
        assert!(is_space_absent(
            inspect(&fixture, &owner, fixture.first, 1).await
        ));
        let writer = fixture.caller(fixture.first, None);
        let intent = fixture.intent(fixture.first, &writer, 5, RequestId::from([5; 16]), 11);
        assert!(is_space_absent(
            owner.clone().persist_encode(writer, intent).await
        ));
        assert!(placement(&fixture, fixture.first).is_none());
        assert!(!fixture.frame_paths(fixture.first).root().exists());

        // The sibling serves as before.
        assert_eq!(
            inspect(&fixture, &owner, fixture.sibling, 3).await.unwrap(),
            TEXT
        );
        assert_eq!(placement(&fixture, fixture.sibling), sibling_placement);
        assert!(fixture.frame_paths(fixture.sibling).root().exists());

        // A repeat, and a delete of a space never created, change nothing.
        let repeat = owner
            .clone()
            .delete_space(caller.clone().with_operation_key([10; 16]), delete())
            .await
            .unwrap();
        assert!(!repeat.existed);
        assert_eq!(repeat.memories_forgotten, 0);
        let never = deleter(SpaceId::from([77; 16]));
        assert!(
            !owner
                .clone()
                .delete_space(never.with_operation_key([11; 16]), delete())
                .await
                .unwrap()
                .existed
        );
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
        assert!(root_destroyed(&fixture, fixture.first));
        assert!(!root_destroyed(&fixture, fixture.sibling));
    });
}

#[test]
fn a_write_queued_behind_the_delete_is_answered_absent() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let writer = fixture.caller(fixture.first, None);
        let ahead = fixture.intent(fixture.first, &writer, 1, RequestId::from([1; 16]), 11);
        let ahead = glommio::spawn_local(owner.clone().persist_encode(writer.clone(), ahead));
        let held = drain.recv_async().await.unwrap();

        // The delete and a later write queue behind the held write.
        let deleting = glommio::spawn_local(
            owner
                .clone()
                .delete_space(deleter(fixture.first.space()), delete()),
        );
        glommio::timer::sleep(Duration::from_millis(50)).await;
        let behind = fixture.intent(fixture.first, &writer, 2, RequestId::from([2; 16]), 11);
        let behind = glommio::spawn_local(owner.clone().persist_encode(writer, behind));
        glommio::timer::sleep(Duration::from_millis(50)).await;

        deliver(held, &owner, Lsn(1));
        ahead.await.unwrap();
        let message = drain.recv_async().await.unwrap();
        expect_retire(&message, fixture.first);
        deliver(message, &owner, Lsn(2));
        let response = deleting.await.unwrap();
        assert!(response.existed);
        assert_eq!(response.memories_forgotten, 1, "the write ahead is counted");
        assert!(is_space_absent(behind.await));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

#[test]
fn a_reader_admitted_before_the_delete_drains_before_the_erase() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, fixture.first, 1, 1).await;
        let published = owner
            .published(key(&fixture, fixture.first), JobClass::Foreground, None)
            .await
            .unwrap();
        let reader = published.read().unwrap();
        drop(published);

        let answered = Rc::new(Cell::new(false));
        let seen = Rc::clone(&answered);
        let deleting = glommio::spawn_local({
            let owner = owner.clone();
            async move {
                let response = owner
                    .delete_space(deleter(fixture.first.space()), delete())
                    .await;
                seen.set(true);
                response
            }
        });
        let message = drain.recv_async().await.unwrap();
        expect_retire(&message, fixture.first);
        deliver(message, &owner, Lsn(2));
        glommio::timer::sleep(Duration::from_millis(100)).await;
        assert!(!answered.get(), "the delete waits for the admitted reader");
        assert!(fixture.frame_paths(fixture.first).root().exists());
        assert_eq!(
            owner.watermark.load(),
            1,
            "no checkpoint passes an unfinished erase"
        );

        drop(reader);
        assert!(deleting.await.unwrap().existed);
        assert!(!fixture.frame_paths(fixture.first).root().exists());
        assert_eq!(owner.watermark.load(), 2);
        owner.close().await;
    });
}

#[test]
fn a_legal_hold_refuses_the_delete_with_nothing_changed() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, fixture.first, 1, 1).await;
        let control = fixture.stores.get(fixture.namespace).unwrap();
        let txn = control.write_txn().unwrap();
        legal_hold_set(
            &txn,
            fixture.paths.uuid(),
            RowScope::new(fixture.namespace, fixture.first.space()),
            HoldScope::Space,
            "op",
            "case",
            1,
        )
        .unwrap();
        txn.commit().unwrap();
        let before = placement(&fixture, fixture.first);

        assert!(matches!(
            owner
                .clone()
                .delete_space(deleter(fixture.first.space()), delete())
                .await,
            Err(OpError::Conflict(_))
        ));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        assert_eq!(placement(&fixture, fixture.first), before);
        assert_eq!(
            inspect(&fixture, &owner, fixture.first, 1).await.unwrap(),
            TEXT
        );
        encode(&fixture, &owner, &drain, fixture.first, 2, 2).await;
        owner.close().await;
        assert!(!root_destroyed(&fixture, fixture.first));
    });
}

#[test]
fn a_delete_or_create_meeting_a_delete_under_way_is_refused_as_retryable() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let caller = deleter(fixture.first.space());
        let deleting = glommio::spawn_local(owner.clone().delete_space(caller.clone(), delete()));
        let message = drain.recv_async().await.unwrap();
        expect_retire(&message, fixture.first);

        assert!(is_retryable_refusal(
            owner
                .clone()
                .delete_space(caller.clone().with_operation_key([10; 16]), delete())
                .await
        ));
        let create = SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        };
        assert!(is_retryable_refusal(
            owner.clone().create(caller.clone(), create).await
        ));
        assert!(is_space_absent(
            inspect(&fixture, &owner, fixture.first, 1).await
        ));

        deliver(message, &owner, Lsn(1));
        assert!(deleting.await.unwrap().existed);
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

/// A whole SPACE_DELETE that lands between a create's publication and its
/// answer leaves the create refused as retryable, not answered absent.
#[test]
fn a_create_whose_space_is_deleted_after_publication_is_refused_as_retryable() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let caller = deleter(fixture.first.space());
        let create = SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        };
        let (key, active) = owner.publish(caller.clone(), create).await.unwrap();
        assert_eq!(active.placement().intent().identity(), fixture.first);

        let deleting = glommio::spawn_local(owner.clone().delete_space(caller.clone(), delete()));
        let message = drain.recv_async().await.unwrap();
        expect_retire(&message, fixture.first);
        deliver(message, &owner, Lsn(1));
        assert!(deleting.await.unwrap().existed);
        assert!(!owner.registry.is_retiring(key));

        assert!(is_retryable_refusal(
            owner.clone().answer_created(key, active).await
        ));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

#[test]
fn recreating_a_deleted_space_publishes_a_new_generation() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, fixture.first, 1, 1).await;
        let caller = deleter(fixture.first.space());
        let deleting = glommio::spawn_local(owner.clone().delete_space(caller.clone(), delete()));
        let message = drain.recv_async().await.unwrap();
        deliver(message, &owner, Lsn(2));
        assert!(deleting.await.unwrap().existed);

        let created = owner
            .clone()
            .create(
                caller,
                SpaceCreateRequest {
                    metadata: None,
                    act_as: None,
                    extraction: brain_protocol::ExtractionMode::Enabled,
                },
            )
            .await
            .unwrap();
        assert!(created.created);
        assert_eq!(created.memory_count, 0);
        let recreated = placement(&fixture, fixture.first)
            .unwrap()
            .intent()
            .identity();
        assert_eq!(recreated.space(), fixture.first.space());
        assert_ne!(recreated.generation(), fixture.first.generation());
        let published = owner
            .published(key(&fixture, fixture.first), JobClass::Foreground, None)
            .await
            .unwrap();
        assert_eq!(published.identity(), recreated);
        drop(published);
        assert!(!fixture.frame_paths(fixture.first).root().exists());
        assert!(fixture.frame_paths(recreated).root().exists());
        owner.close().await;
        assert!(root_destroyed(&fixture, fixture.first));
        assert!(!root_destroyed(&fixture, recreated));
    });
}

#[test]
fn an_unresolved_retire_record_faults_the_space_until_restart() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode(&fixture, &owner, &drain, fixture.first, 1, 1).await;
        let deleting = glommio::spawn_local(
            owner
                .clone()
                .delete_space(deleter(fixture.first.space()), delete()),
        );
        let message = drain.recv_async().await.unwrap();
        expect_retire(&message, fixture.first);
        drop(message.reply);
        assert!(matches!(deleting.await, Err(OpError::PermanentFault(_))));

        assert!(matches!(
            inspect(&fixture, &owner, fixture.first, 1).await,
            Err(OpError::PermanentFault(_))
        ));
        assert!(matches!(
            placement(&fixture, fixture.first).unwrap().state(),
            PlacementState::Retiring { .. }
        ));
        assert!(fixture.frame_paths(fixture.first).root().exists());
        assert_eq!(owner.watermark.load(), 1);

        // The sibling keeps serving.
        encode(&fixture, &owner, &drain, fixture.sibling, 2, 2).await;
        assert_eq!(
            inspect(&fixture, &owner, fixture.sibling, 2).await.unwrap(),
            TEXT
        );
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
        assert!(!root_destroyed(&fixture, fixture.first));
    });
}

#[test]
fn a_delete_needs_forget_and_a_named_request() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let reader = RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::RECALL,
        );
        assert!(matches!(
            owner.clone().delete_space(reader, delete()).await,
            Err(OpError::Unauthorized(_))
        ));
        assert!(matches!(
            owner
                .clone()
                .delete_space(
                    deleter(fixture.first.space()).with_operation_key([0; 16]),
                    delete()
                )
                .await,
            Err(OpError::InvalidField { .. })
        ));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        assert!(placement(&fixture, fixture.first).is_some());
        owner.close().await;
    });
}
