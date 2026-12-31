//! Space isolation through the registry: a write held at the WAL in one
//! space never stops a read or a write in another space, nor a read of its
//! own space; writes to one space apply in admission order; a full lane
//! answers backpressure with a retry estimate; and a fault refuses only the
//! space it happened in.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use brain_core::bounds::{resolve, MachineBounds, Overrides, Probe};
use brain_metadata::SpaceEncodeReceipt;
use brain_ops::writer::WalSinkError;
use brain_ops::BackpressureCause;
use brain_protocol::{
    EdgeKindWire, LinkRequest, MemoryListDirWire, MemoryListItem, MemoryListRequest,
    MemoryListSortWire, RecallRequest, RecallResponseFrame, RequestBody,
};
use brain_storage::wal::payload::{SpaceTransactionOperationPayload, SpaceTransactionPayload};

use super::super::registry::ReportPhase;
use super::*;

/// How long a request in one space may take while another space's write is
/// held. Far above any served answer; a request that waits on the held write
/// never answers within it.
const ANSWER_WITHIN: Duration = Duration::from_secs(3);
/// A space record share smaller than one space's charge: the shard keeps its
/// floor of two resident spaces.
const TWO_RESIDENT_SHARE: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

/// Registry bounds of one shard dispatching `requests_in_flight` requests,
/// with `share_bytes` for space records. Lane depth is half the requests in
/// flight, never below two.
fn bounds(share_bytes: u64, requests_in_flight: usize) -> RegistryBounds {
    let machine = MachineBounds {
        space_records_cache_share_bytes: share_bytes,
        ..resolve(&Probe::unconfigured(), &Overrides::default())
    };
    RegistryBounds::for_shard(&machine, requests_in_flight)
        .with_service_deadline(std::time::Duration::from_secs(2))
}

fn owner_with(
    fixture: &Fixture,
    bounds: RegistryBounds,
) -> (Arc<SpaceOperations>, flume::Receiver<WalAppendMessage>) {
    let (wal, drain) = channel_wal_sink();
    let owner = SpaceOperations::with_bounds(
        fixture.stores.clone(),
        Some(Arc::clone(&fixture.keys)),
        wal,
        RedbCommittedWatermark::new(),
        bounds,
        None,
        Default::default(),
        super::super::stats_rebuild::test_executor(),
        None,
    )
    .unwrap();
    (Arc::new(owner), drain)
}

/// A first-party caller of `identity` holding every permission.
fn full_caller(identity: SpaceIdentity) -> RequestCaller {
    RequestCaller::from_scope(
        identity.space(),
        [7; 16],
        [8; 16],
        NAMESPACE.into(),
        brain_metadata::api_keys::bits::FULL,
    )
}

fn key(fixture: &Fixture, identity: SpaceIdentity) -> SlotKey {
    SlotKey::new(fixture.namespace, identity.space()).unwrap()
}

/// Await `answer`, failing the test when it does not answer within
/// [`ANSWER_WITHIN`]. The wait lives on the heap, so a test's own future
/// stays small on the executor's stack.
fn answers<'a, T: 'a>(
    what: &'a str,
    answer: impl Future<Output = T> + 'a,
) -> std::pin::Pin<Box<dyn Future<Output = T> + 'a>> {
    Box::pin(async move {
        glommio::timer::timeout(ANSWER_WITHIN, async { Ok(answer.await) })
            .await
            .unwrap_or_else(|_| panic!("{what} did not answer within {ANSWER_WITHIN:?}"))
    })
}

/// ENCODE memory `slot` into `identity`, running beside the test.
fn spawn_encode(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    identity: SpaceIdentity,
    slot: u64,
) -> glommio::Task<Result<SpaceEncodeReceipt, OpError>> {
    let caller = full_caller(identity);
    let request = RequestId::from([slot as u8; 16]);
    let intent = fixture.intent(identity, &caller, slot, request, 11);
    glommio::spawn_local(owner.clone().persist_encode(caller, intent))
}

/// ENCODE memory `slot` into `identity` for a caller whose deadline is
/// `deadline`, running beside the test.
fn spawn_encode_until(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    identity: SpaceIdentity,
    slot: u64,
    deadline: Instant,
) -> glommio::Task<Result<SpaceEncodeReceipt, OpError>> {
    let caller = full_caller(identity);
    let request = RequestId::from([slot as u8; 16]);
    let intent = fixture.intent(identity, &caller, slot, request, 11);
    glommio::spawn_local(
        owner
            .clone()
            .persist_encode_until(caller, intent, Some(deadline)),
    )
}

/// ENCODE memory `slot` into `identity` as a write that may share the
/// pipeline with the writes in flight.
fn spawn_pipelined_encode(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    identity: SpaceIdentity,
    slot: u64,
) -> glommio::Task<Result<SpaceEncodeReceipt, OpError>> {
    let caller = full_caller(identity);
    let request = RequestId::from([slot as u8; 16]);
    let intent = fixture.intent(identity, &caller, slot, request, slot as u8);
    glommio::spawn_local(owner.clone().persist_pipelined_encode(caller, intent))
}

/// ENCODE memory `slot` into `identity` and commit it at `lsn`.
async fn encode_committed(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    identity: SpaceIdentity,
    slot: u64,
    lsn: u64,
) {
    let write = spawn_encode(fixture, owner, identity, slot);
    let message = drain.recv_async().await.unwrap();
    expect_payload(&message, identity);
    deliver(message, owner, Lsn(lsn));
    assert_eq!(write.await.unwrap().lsn(), Lsn(lsn));
}

/// Answer `message` as an append whose outcome is unknown.
fn fail(message: WalAppendMessage, owner: &SpaceOperations) {
    WalReplyDisposition::for_records(&message.records).complete(
        &owner.watermark,
        message.reply,
        Err(WalSinkError::Internal("injected append failure".into())),
    );
}

async fn list(
    owner: &Arc<SpaceOperations>,
    identity: SpaceIdentity,
) -> Result<Vec<MemoryListItem>, OpError> {
    let caller = full_caller(identity);
    let body = RequestBody::MemoryList(MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Asc,
        limit: 100,
        cursor: Vec::new(),
        kinds: Vec::new(),
        q: None,
        state: Default::default(),
        pipeline: None,
        speaker: None,
        entity: None,
        session: None,
        ids: Vec::new(),
        ingested_from: None,
        ingested_to: None,
        act_as: None,
    });
    let read = brain_ops::NativeSpaceRead::prepare(&caller, body).unwrap();
    match owner.clone().read_space(caller, read).await? {
        ResponseBody::MemoryList(page) => Ok(page.items),
        other => panic!("MEMORY_LIST answers a memory page, not {other:?}"),
    }
}

fn listed(items: &[MemoryListItem]) -> Vec<u128> {
    items.iter().map(|item| item.memory_id).collect()
}

/// A request context whose embedder answers every cue with the fixture's
/// vector, over the fixture's own namespace stores.
pub fn recall_context(fixture: &Fixture) -> brain_ops::OpsContext {
    let (index, writer) =
        brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
    let writer = Arc::new(brain_ops::RealWriterHandle::new(
        fixture.stores.clone(),
        writer,
    ));
    let executor = brain_planner::ExecutorContext::new(
        Arc::new(NativeFixtureEmbedder::default()),
        index,
        fixture.stores.clone(),
        writer,
    );
    brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)
}

pub fn recall_request(txn_id: Option<[u8; 16]>) -> RecallRequest {
    RecallRequest {
        cue_text: TEXT.into(),
        subject_name: String::new(),
        max_results: 10,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: brain_protocol::ops::memory::MemoryListStateWire::Current,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        txn_id,
        trace: false,
        act_as: None,
        scope: Default::default(),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

async fn recall(
    owner: &Arc<SpaceOperations>,
    caller: RequestCaller,
    request: RecallRequest,
    ctx: &brain_ops::OpsContext,
) -> Result<RecallResponseFrame, OpError> {
    Box::pin(owner.clone().recall(
        caller,
        request,
        brain_protocol::envelope::ServerRequestId(1),
        ctx,
        Instant::now() + ANSWER_WITHIN,
        &brain_telemetry::StageClock::start(),
        None,
    ))
    .await
}

fn recalled(frame: &RecallResponseFrame) -> Vec<u128> {
    frame
        .memories
        .iter()
        .map(|memory| memory.memory_id)
        .collect()
}

/// The registry's summary fields, as its shutdown line renders them.
fn summary(owner: &SpaceOperations) -> serde_json::Value {
    #[derive(Clone, Default)]
    struct LogBuffer(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for LogBuffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(bytes)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let log = LogBuffer::default();
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_max_level(tracing::Level::INFO)
        .with_writer({
            let log = log.clone();
            move || log.clone()
        })
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        owner.registry.report().log(ReportPhase::Shutdown);
    });
    let bytes = log.0.lock().unwrap();
    let event: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    event["fields"].clone()
}

/// Wait until the busiest space lane holds `queued` admitted jobs, polling
/// the registry's census.
async fn lane_holds(owner: &SpaceOperations, queued: u64) {
    let until = Instant::now() + ANSWER_WITHIN;
    while summary(owner)["max_lane_depth"] != queued {
        assert!(
            Instant::now() < until,
            "the lane never held {queued} jobs: {}",
            summary(owner)
        );
        glommio::timer::sleep(Duration::from_millis(1)).await;
    }
}

#[test]
fn write_to_a_does_not_block_read_or_write_to_b() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let (a, b) = (fixture.first, fixture.sibling);
        encode_committed(&fixture, &owner, &drain, a, 1, 1).await;

        // A's second write reaches the WAL and is held there.
        let held = spawn_encode(&fixture, &owner, a, 2);
        let held_message = drain.recv_async().await.unwrap();
        expect_payload(&held_message, a);

        // B's write is admitted, appended and answered beside it. The drain
        // assigns LSNs in the order it appends, so B's record takes the next
        // LSN and A's held record the one after it.
        let write_b = spawn_encode(&fixture, &owner, b, 3);
        let message_b = answers("B's write", drain.recv_async()).await.unwrap();
        expect_payload(&message_b, b);
        deliver(message_b, &owner, Lsn(2));
        let receipt = answers("B's write", write_b).await.unwrap();
        assert_eq!(receipt.lsn(), Lsn(2));
        assert_eq!(receipt.memory_id(), fixture.memory(3));

        // B lists its own write; A recalls only its committed memory.
        let items = answers("B's MEMORY_LIST", list(&owner, b)).await.unwrap();
        assert_eq!(listed(&items), [fixture.memory(3).raw()]);
        let ctx = recall_context(&fixture);
        let frame = answers(
            "A's RECALL",
            recall(&owner, full_caller(a), recall_request(None), &ctx),
        )
        .await
        .unwrap();
        assert_eq!(recalled(&frame), [fixture.memory(1).raw()]);

        deliver(held_message, &owner, Lsn(3));
        assert_eq!(held.await.unwrap().lsn(), Lsn(3));
        let items = list(&owner, a).await.unwrap();
        assert_eq!(
            listed(&items),
            [fixture.memory(1).raw(), fixture.memory(2).raw()]
        );
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

#[test]
fn read_runs_during_pending_write_and_sees_the_prior_state() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let a = fixture.first;
        encode_committed(&fixture, &owner, &drain, a, 1, 1).await;

        let held = spawn_encode(&fixture, &owner, a, 2);
        let message = drain.recv_async().await.unwrap();
        expect_payload(&message, a);

        let items = answers("A's MEMORY_LIST", list(&owner, a)).await.unwrap();
        assert_eq!(listed(&items), [fixture.memory(1).raw()]);
        let published = owner.registry.resident(key(&fixture, a)).unwrap();
        assert_eq!(published.epoch(), 1);
        assert_eq!(published.applied_lsn(), Lsn(1));

        deliver(message, &owner, Lsn(2));
        held.await.unwrap();
        let items = list(&owner, a).await.unwrap();
        assert_eq!(
            listed(&items),
            [fixture.memory(1).raw(), fixture.memory(2).raw()]
        );
        let published = owner.registry.resident(key(&fixture, a)).unwrap();
        assert_eq!(published.epoch(), 2);
        assert_eq!(published.applied_lsn(), Lsn(2));
        owner.close().await;
    });
}

#[test]
fn writes_of_one_space_apply_in_admission_order() {
    const KINDS: [EdgeKindWire; 5] = [
        EdgeKindWire::Caused,
        EdgeKindWire::FollowedBy,
        EdgeKindWire::DerivedFrom,
        EdgeKindWire::SimilarTo,
        EdgeKindWire::Supports,
    ];
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = owner_with(&fixture, bounds(GIB, 16));
        owner.stats.set_executor(None);
        let a = fixture.first;
        encode_committed(&fixture, &owner, &drain, a, 1, 1).await;
        encode_committed(&fixture, &owner, &drain, a, 2, 2).await;
        planning_builds_settled(&owner, key(&fixture, a)).await;

        // Five LINKs, each admitted to A's lane before the next is submitted.
        let answered = Rc::new(RefCell::new(Vec::new()));
        let mut links = Vec::new();
        for (index, kind) in KINDS.into_iter().enumerate() {
            let caller = full_caller(a).with_operation_key([0x30 + index as u8; 16]);
            let body = RequestBody::Link(LinkRequest {
                source: fixture.memory(1).raw(),
                target: fixture.memory(2).raw(),
                kind,
                weight: 0.5,
                txn_id: None,
                act_as: None,
            });
            let operation = brain_ops::NativeSingleOperation::prepare(&caller, body).unwrap();
            let operations = owner.clone();
            let order = Rc::clone(&answered);
            links.push(glommio::spawn_local(async move {
                let response = operations.single_operation(caller, operation).await;
                order.borrow_mut().push(index);
                response
            }));
            lane_holds(&owner, index as u64 + 1).await;
        }

        for (index, lsn) in (0..KINDS.len()).zip(10_u64..) {
            let message = drain.recv_async().await.unwrap();
            let [record] = message.records.as_slice() else {
                panic!("a LINK appends one WAL record");
            };
            assert_eq!(record.kind, WalRecordKind::SpaceTransaction);
            let payload = SpaceTransactionPayload::decode(&record.payload).unwrap();
            assert_eq!(payload.identity(), a);
            let [member] = payload.members() else {
                panic!("a LINK commits one member");
            };
            let SpaceTransactionOperationPayload::Link(link) = member.payload() else {
                panic!("a LINK transaction must carry a LINK member");
            };
            assert_eq!(link.namespace_id, fixture.namespace);
            assert_eq!(link.space_id, a.space());
            assert_eq!(
                member.request_id(),
                RequestId::from([0x30 + index as u8; 16]),
                "WAL record {index} is not the {index}th admitted LINK"
            );
            assert_eq!(
                *answered.borrow(),
                (0..index).collect::<Vec<_>>(),
                "a LINK reached the WAL before every earlier LINK was answered"
            );
            deliver(message, &owner, Lsn(lsn));
        }
        for link in links {
            assert!(matches!(link.await.unwrap(), ResponseBody::Link(_)));
        }
        assert_eq!(*answered.borrow(), [0, 1, 2, 3, 4]);
        let published = owner.registry.resident(key(&fixture, a)).unwrap();
        assert_eq!(published.applied_lsn(), Lsn(14));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

/// Two writes' bytes fill the shard's write budget: a third write waits for
/// room and is answered backpressure once its deadline passes, and a write
/// waiting when an admitted write is answered takes the room it frees.
#[test]
fn an_exhausted_write_budget_answers_backpressure_with_retry_after() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let record = u64::try_from(brain_core::bounds::WAL_RECORD_BUDGET_BYTES).unwrap();
        let budget = std::num::NonZeroU64::new(2 * record).unwrap();
        let (owner, drain) = owner_with(&fixture, bounds(GIB, 4).with_write_budget(budget));
        let a = fixture.first;

        // The first write runs and is held at the WAL; the second waits behind
        // it. Together they hold the whole budget.
        let first = spawn_encode(&fixture, &owner, a, 1);
        let message = drain.recv_async().await.unwrap();
        expect_payload(&message, a);
        let second = spawn_encode(&fixture, &owner, a, 2);
        lane_holds(&owner, 2).await;

        let refused = [
            spawn_encode(&fixture, &owner, a, 3),
            spawn_encode(&fixture, &owner, a, 4),
        ];
        for refused in refused {
            let refused = answers("a write beyond the budget", refused)
                .await
                .unwrap_err();
            let OpError::SpaceWriteBackpressure {
                cause,
                retry_after_ms,
            } = &refused
            else {
                panic!("an exhausted budget answers backpressure, not {refused:?}");
            };
            assert_eq!(*cause, BackpressureCause::QueueFull);
            assert!(retry_after_ms.get() > 0);
            assert_eq!(refused.retry_after_ms(), Some(retry_after_ms.get()));
        }
        assert_eq!(summary(&owner)["foreground_backpressure_queue_full"], 2);
        assert_eq!(summary(&owner)["background_backpressure_queue_full"], 0);

        // The second write waited behind the held first past the lane's
        // limit and never runs. A write waiting for room is admitted once
        // the first is answered, and the refused writes left nothing behind.
        // Its caller's deadline outlasts the first write's apply however
        // slowly the shard runs, so it is still waiting when room frees.
        let waiting =
            spawn_encode_until(&fixture, &owner, a, 5, Instant::now() + 10 * ANSWER_WITHIN);
        deliver(message, &owner, Lsn(1));
        assert_eq!(first.await.unwrap().lsn(), Lsn(1));
        assert!(matches!(
            second.await,
            Err(OpError::SpaceWriteBackpressure {
                cause: BackpressureCause::QueueDeadline,
                ..
            })
        ));
        let message = answers("the waiting write", drain.recv_async())
            .await
            .unwrap();
        expect_payload(&message, a);
        deliver(message, &owner, Lsn(2));
        assert_eq!(waiting.await.unwrap().lsn(), Lsn(2));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        let items = list(&owner, a).await.unwrap();
        assert_eq!(
            listed(&items),
            [fixture.memory(1).raw(), fixture.memory(5).raw()]
        );
        owner.close().await;
    });
}

/// A write is logged without waiting for the sync of the write ahead of it,
/// and each is answered once its own record is durable and applied: the
/// first is answered and listed while the second's record still waits for
/// its sync.
#[test]
fn a_write_is_answered_once_its_record_is_durable_while_later_writes_wait() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = owner_with(&fixture, bounds(GIB, 4));
        // A stats rebuild step runs alone, after every write in flight.
        owner.stats.set_executor(None);
        let a = fixture.first;

        let first = spawn_pipelined_encode(&fixture, &owner, a, 1);
        let first_record = drain.recv_async().await.unwrap();
        expect_payload(&first_record, a);
        let second = spawn_pipelined_encode(&fixture, &owner, a, 2);
        let second_record = answers(
            "the second record, logged before the first is durable",
            drain.recv_async(),
        )
        .await
        .unwrap();
        expect_payload(&second_record, a);

        deliver(first_record, &owner, Lsn(1));
        assert_eq!(
            answers("the first write", first).await.unwrap().lsn(),
            Lsn(1)
        );
        assert_eq!(
            listed(&list(&owner, a).await.unwrap()),
            [fixture.memory(1).raw()],
            "the second write is not applied before its record is durable"
        );

        deliver(second_record, &owner, Lsn(2));
        assert_eq!(
            answers("the second write", second).await.unwrap().lsn(),
            Lsn(2)
        );
        assert_eq!(
            listed(&list(&owner, a).await.unwrap()),
            [fixture.memory(1).raw(), fixture.memory(2).raw()]
        );
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

/// A write that may not share the pipeline is staged only once every write
/// in flight is applied.
#[test]
fn a_write_that_runs_alone_waits_for_the_writes_in_flight() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = owner_with(&fixture, bounds(GIB, 4));
        // A stats rebuild step runs alone, after every write in flight.
        owner.stats.set_executor(None);
        let a = fixture.first;

        let first = spawn_pipelined_encode(&fixture, &owner, a, 1);
        let first_record = drain.recv_async().await.unwrap();
        let alone = spawn_encode(&fixture, &owner, a, 2);
        lane_holds(&owner, 2).await;
        glommio::timer::sleep(Duration::from_millis(20)).await;
        assert!(
            matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)),
            "a write that runs alone was logged while a write was in flight"
        );

        deliver(first_record, &owner, Lsn(1));
        assert_eq!(
            answers("the first write", first).await.unwrap().lsn(),
            Lsn(1)
        );
        let record = answers("the write that runs alone", drain.recv_async())
            .await
            .unwrap();
        deliver(record, &owner, Lsn(2));
        assert_eq!(
            answers("the second write", alone).await.unwrap().lsn(),
            Lsn(2)
        );
        owner.close().await;
    });
}

/// Writes that name the same request are never in flight together: the
/// second is staged against the first's applied receipt and answered with
/// it, without a record of its own.
#[test]
fn a_repeated_request_waits_for_the_write_in_flight_and_answers_its_receipt() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = owner_with(&fixture, bounds(GIB, 4));
        // A stats rebuild step runs alone, after every write in flight.
        owner.stats.set_executor(None);
        let a = fixture.first;

        let first = spawn_pipelined_encode(&fixture, &owner, a, 1);
        let first_record = drain.recv_async().await.unwrap();
        let repeat = spawn_pipelined_encode(&fixture, &owner, a, 1);
        lane_holds(&owner, 2).await;
        glommio::timer::sleep(Duration::from_millis(20)).await;
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));

        deliver(first_record, &owner, Lsn(1));
        assert_eq!(
            answers("the first write", first).await.unwrap().lsn(),
            Lsn(1)
        );
        assert_eq!(answers("the repeat", repeat).await.unwrap().lsn(), Lsn(1));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

#[test]
fn fault_isolates_one_space() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = owner_with(&fixture, bounds(TWO_RESIDENT_SHARE, 16));
        assert_eq!(owner.registry.bounds().max_resident().get(), 2);
        let (a, b, c) = (fixture.first, fixture.sibling, fixture.knowledge);

        // A's write is held at the WAL with a second write queued behind it.
        let failing = spawn_encode(&fixture, &owner, a, 1);
        let message = drain.recv_async().await.unwrap();
        expect_payload(&message, a);
        let queued = spawn_encode(&fixture, &owner, a, 2);
        lane_holds(&owner, 2).await;

        // The append's outcome is unknown: A faults, and its queued write is
        // refused without reaching the WAL.
        fail(message, &owner);
        assert!(matches!(failing.await, Err(OpError::PermanentFault(_))));
        assert!(matches!(queued.await, Err(OpError::PermanentFault(_))));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        let fields = summary(&owner);
        assert_eq!(fields["faulted"], 1, "A stays resident, faulted: {fields}");
        answers(
            "A's refusals",
            assert_space_faulted(&fixture, &owner, RequestId::from([1; 16])),
        )
        .await;
        assert!(matches!(
            answers("A's MEMORY_LIST", list(&owner, a)).await,
            Err(OpError::PermanentFault(_))
        ));

        // B reads and writes.
        encode_committed(&fixture, &owner, &drain, b, 3, 2).await;
        assert_eq!(
            listed(&list(&owner, b).await.unwrap()),
            [fixture.memory(3).raw()]
        );

        // C and B take the shard's two resident places in turn; the faulted
        // A is never evicted to make room, so it never reopens and serves.
        encode_committed(&fixture, &owner, &drain, c, 4, 3).await;
        assert_eq!(
            listed(&list(&owner, c).await.unwrap()),
            [fixture.memory(4).raw()]
        );
        assert_eq!(
            listed(&list(&owner, b).await.unwrap()),
            [fixture.memory(3).raw()]
        );
        assert!(matches!(
            answers("A's MEMORY_LIST", list(&owner, a)).await,
            Err(OpError::PermanentFault(_))
        ));
        let fields = summary(&owner);
        assert_eq!(fields["faulted"], 1, "{fields}");
        assert_eq!(fields["slot_faults"], 1, "{fields}");
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

#[test]
fn transaction_reader_runs_beside_a_pending_write() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let a = fixture.first;
        encode_committed(&fixture, &owner, &drain, a, 1, 1).await;

        let store = Arc::new(brain_ops::TxnStore::new());
        let caller = full_caller(a).with_session_id([0xE5; 16]);
        let txn_id = [0xE6; 16];
        owner
            .clone()
            .begin_transaction(
                caller.clone(),
                brain_protocol::TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 30,
                    act_as: None,
                },
                &store,
            )
            .await
            .unwrap();

        // A's next write is held at the WAL.
        let held = spawn_encode(&fixture, &owner, a, 2);
        let message = drain.recv_async().await.unwrap();
        expect_payload(&message, a);

        // The transaction's request is authorized and its RECALL runs on the
        // transaction's reader while the write is held.
        let (authority, reader) = answers(
            "the transaction's authorization",
            owner.clone().authorize_transaction_request_with_reader(
                caller.clone(),
                txn_id,
                Arc::clone(&store),
                super::super::TransactionReaderPurpose::Query,
            ),
        )
        .await
        .unwrap();
        let ctx = recall_context(&fixture)
            .with_txn_store(Arc::clone(&store))
            .with_transaction_authority(authority)
            .with_transaction_space_reader(reader)
            .unwrap();
        let frame = answers(
            "the transaction's RECALL",
            recall(&owner, caller.clone(), recall_request(Some(txn_id)), &ctx),
        )
        .await
        .unwrap();
        assert_eq!(recalled(&frame), [fixture.memory(1).raw()]);

        deliver(message, &owner, Lsn(2));
        assert_eq!(held.await.unwrap().lsn(), Lsn(2));
        drop(ctx);
        owner
            .clone()
            .abort_transaction(caller, txn_id, store)
            .await
            .unwrap();
        owner.close().await;
    });
}

async fn plain_read_fixture(fixture: &Fixture) -> Arc<SpaceOperations> {
    let (owner, drain) = fixture.owner();
    encode_committed(fixture, &owner, &drain, fixture.first, 1, 1).await;
    owner
}

#[test]
fn plain_reads_count_one_acquisition_each_recall() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let owner = plain_read_fixture(&fixture).await;
        let before = owner.registry_sample().reads();
        let frame = recall(
            &owner,
            full_caller(fixture.first),
            recall_request(None),
            &recall_context(&fixture),
        )
        .await
        .unwrap();
        assert_eq!(owner.registry_sample().reads() - before, 1, "recall");
        assert_eq!(recalled(&frame), [fixture.memory(1).raw()]);
        owner.close().await;
    });
}

#[test]
fn plain_reads_count_one_acquisition_each_inspect() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let owner = plain_read_fixture(&fixture).await;
        let before = owner.registry_sample().reads();
        let response = owner
            .clone()
            .inspect(
                full_caller(fixture.first),
                MemoryInspectRequest {
                    limit: None,
                    cursors: Default::default(),
                    trace: false,
                    memory_id: fixture.memory(1).raw(),
                    section_limit: None,
                    as_of: None,
                    include: Vec::new(),
                    act_as: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(owner.registry_sample().reads() - before, 1, "inspect");
        assert_eq!(response.text, TEXT);
        owner.close().await;
    });
}

#[test]
fn plain_reads_count_one_acquisition_each_explain() {
    use brain_protocol::{QueryExplainRequest, QueryRequest, RetrieverSelectionWire};

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let owner = plain_read_fixture(&fixture).await;
        let before = owner.registry_sample().reads();
        owner
            .clone()
            .explain(
                full_caller(fixture.first),
                QueryExplainRequest {
                    query: QueryRequest {
                        text: TEXT.into(),
                        entity_anchor: None,
                        kind_filter: Vec::new(),
                        predicate_filter: Vec::new(),
                        session_filter: None,
                        time_filter: None,
                        as_of_record_time_unix_nanos: None,
                        confidence_min: None,
                        include_tombstoned: false,
                        include_superseded: false,
                        limit: 10,
                        retrievers: RetrieverSelectionWire::Auto,
                        fusion_config: None,
                    },
                    act_as: None,
                },
                Default::default(),
                Instant::now() + ANSWER_WITHIN,
            )
            .await
            .unwrap();
        assert_eq!(owner.registry_sample().reads() - before, 1, "explain");
        owner.close().await;
    });
}

#[test]
fn plain_reads_count_one_acquisition_each_space_read() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let owner = plain_read_fixture(&fixture).await;
        let before = owner.registry_sample().reads();
        let items = list(&owner, fixture.first).await.unwrap();
        assert_eq!(owner.registry_sample().reads() - before, 1, "space read");
        assert_eq!(listed(&items), [fixture.memory(1).raw()]);
        owner.close().await;
    });
}
