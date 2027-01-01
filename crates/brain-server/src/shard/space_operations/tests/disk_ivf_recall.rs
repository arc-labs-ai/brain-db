//! Recall served from a space's disk IVF index: a space whose in-memory index
//! cannot fit the shard's vector budget asks for the disk tier, builds it, and
//! answers later recalls by probing it, with the exact scan's answer and scores;
//! filters and forgotten rows are honoured; a share that ends between the
//! probe's rounds answers partially; and the budget alone picks the tier.

use brain_planner::executor::{
    ann_bytes_per_node, ChunkKey, DiskIvfState, ProbeSamples, ResidentSpaceVectors, ROW_READ_BYTES,
};
use brain_planner::query::AnnState;
use brain_protocol::ops::memory::{
    RecallDegradedWire, RecallTraceDiskIvf, RecallTraceIvfCacheTemperature,
    RecallTraceReadStrategy, RecallTraceVectorPath, RecallTraceVectorPlan, RecallTraceVectorRegime,
};
use brain_protocol::{
    ForgetMode, ForgetRequest, RecallRequest, RecallResponseFrame, RequestBody, ResponseBody,
};

use super::disk_ivf_build::{distinct_vector, encode_vector, run_until_complete, settled};
use super::isolation::{recall_context, recall_request};
use super::*;

/// Memories in the space: enough that the disk index holds several lists.
const MEMORIES: u64 = 200;
/// The page each recall asks for, and the depth the disk index calibrates for.
const PAGE: u64 = 10;
/// A cue that shares no term with the memories' text, so only the vector lane answers.
const CUE: &str = "zephyr quokka marimba";
/// Far above any served answer, so only a lane's share ends a read.
const ANSWER_WITHIN: Duration = Duration::from_secs(10);
/// How late the shard executor may wake a sleeping timer. A stall reported
/// later than this past its deadline means the deadline moved.
const TIMER_LATENESS: Duration = Duration::from_secs(1);
/// The exact-row cost the shard has measured: 200 rows cost one second to scan, far more
/// than a probe's re-scores, so an index is worth building.
const MEASURED_ROW: Duration = Duration::from_millis(5);
/// The probe's rerank row cost the shard has measured: a row read by its pointer and scored
/// costs a fifth of a scanned row, so a probe that reranks every row of the space still
/// costs less than the scan.
const MEASURED_PROBE_ROW: Duration = Duration::from_millis(1);
/// Samples behind the measured row cost. Each further sample moves the estimate by
/// 1 ÷ √n of its error, so a recall's own sample moves it by about one percent.
const MEASURED_SAMPLES: u32 = 10_000;
/// Recalls that may pass before the plan's rest spread is measured and it asks for an
/// index: the spread needs two samples, so the third recall asks.
const RECALLS_BEFORE_INDEX: usize = 6;

/// The cue's direction: the fixture embedder answers every cue with `VECTOR`.
fn cue_unit() -> [f32; brain_core::VECTOR_DIM] {
    let norm = VECTOR.iter().map(|lane| lane * lane).sum::<f32>().sqrt();
    VECTOR.map(|lane| lane / norm)
}

/// Slot `slot`'s embedding: the page's slots lean toward the cue, each less than the one
/// before, and every other slot points its own way.
fn embedding(slot: u64) -> [f32; brain_core::VECTOR_DIM] {
    let lean = if slot <= PAGE {
        4.0 - slot as f32 * 0.25
    } else {
        0.0
    };
    let cue = cue_unit();
    let mut vector = distinct_vector(slot);
    vector
        .iter_mut()
        .zip(cue)
        .for_each(|(lane, toward)| *lane += lean * toward);
    let norm = vector.iter().map(|lane| lane * lane).sum::<f32>().sqrt();
    vector.map(|lane| lane / norm)
}

/// The fixture's space operations under a vector budget of `bytes`, on a shard that has
/// measured a costly exact row.
fn owner_with(
    fixture: &Fixture,
    bytes: u64,
    ends_probe_share_after_lists: bool,
) -> (Arc<SpaceOperations>, flume::Receiver<WalAppendMessage>) {
    let (wal, drain) = channel_wal_sink();
    let mut owner = SpaceOperations::new(
        fixture.stores.clone(),
        Some(Arc::clone(&fixture.keys)),
        wal,
        RedbCommittedWatermark::new(),
    )
    .unwrap()
    .with_vector_budget(bytes);
    owner.ends_disk_probe_share_after_lists = ends_probe_share_after_lists;
    let probe_row = ProbeSamples::default().with_row_random(MEASURED_PROBE_ROW);
    for _ in 0..MEASURED_SAMPLES {
        owner.vector_costs.record_exact(MEASURED_ROW, 1);
        owner.vector_costs.record_ivf(&probe_row);
    }
    (Arc::new(owner), drain)
}

/// A vector budget one byte short of the space's in-memory index.
fn budget_short_of_the_memory_index() -> u64 {
    MEMORIES * ann_bytes_per_node(brain_index::IndexParams::default()) - 1
}

async fn encode_space(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
) -> Arc<ResidentSpaceVectors> {
    for slot in 1..=MEMORIES {
        encode_vector(fixture, owner, drain, (slot, None), embedding(slot)).await;
    }
    let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
    let published = owner
        .published(key, JobClass::Foreground, None)
        .await
        .unwrap();
    Arc::clone(published.vectors())
}

fn traced_request() -> RecallRequest {
    let mut request = recall_request(None);
    request.cue_text = CUE.into();
    request.max_results = PAGE as u32;
    request.trace = true;
    request
}

async fn recall(
    owner: &Arc<SpaceOperations>,
    fixture: &Fixture,
    ctx: &brain_ops::OpsContext,
    request: RecallRequest,
) -> RecallResponseFrame {
    Box::pin(owner.clone().recall(
        fixture.caller(fixture.first, None),
        request,
        brain_protocol::envelope::ServerRequestId(1),
        ctx,
        Instant::now() + ANSWER_WITHIN,
        &brain_telemetry::StageClock::start(),
        None,
    ))
    .await
    .unwrap()
}

/// The vector plan the recall's space read reports.
fn planned(frame: &RecallResponseFrame) -> RecallTraceVectorPlan {
    frame
        .trace
        .as_ref()
        .expect("a traced recall carries its trace")
        .space_reads
        .iter()
        .find_map(|read| read.planned)
        .expect("the space read reports its vector plan")
}

fn disk_probe(frame: &RecallResponseFrame) -> RecallTraceDiskIvf {
    let read = &frame.trace.as_ref().unwrap().space_reads[0];
    assert_eq!(read.strategy, RecallTraceReadStrategy::DiskIvf);
    read.disk_ivf
        .expect("the disk read carries probe measurements")
}

/// The answer's memories with their similarity scores, in rank order.
fn ranked(frame: &RecallResponseFrame) -> Vec<(u128, f32)> {
    frame
        .memories
        .iter()
        .map(|memory| (memory.memory_id, memory.similarity_score))
        .collect()
}

/// Recall until a plan asks for the disk tier and its index is ready; every answer before
/// it is the exact scan's. Returns the first exact answer.
async fn recall_until_disk_ready(
    owner: &Arc<SpaceOperations>,
    fixture: &Fixture,
    ctx: &brain_ops::OpsContext,
    vectors: &ResidentSpaceVectors,
) -> RecallResponseFrame {
    let mut exact = None;
    for _ in 0..RECALLS_BEFORE_INDEX {
        let frame = recall(owner, fixture, ctx, traced_request()).await;
        assert_eq!(planned(&frame).path, RecallTraceVectorPath::Exact);
        assert!(
            !planned(&frame).index_wanted,
            "a space past the budget never asks for the in-memory index"
        );
        exact.get_or_insert(frame);
        if vectors.disk_ivf().state() != DiskIvfState::Absent {
            break;
        }
    }
    let state = settled(owner, vectors).await;
    assert!(
        matches!(
            state,
            DiskIvfState::Ready {
                codes: MEMORIES,
                ..
            }
        ),
        "the disk index the plan asked for is built over every row: {state:?}"
    );
    assert!(
        matches!(
            vectors.memory_ann().pin().state(),
            AnnState::Absent | AnnState::Refused(_)
        ),
        "no in-memory index holds the budget"
    );
    exact.expect("at least one recall ran")
}

/// Soft-forget `slot`'s memory, committed at `lsn`.
async fn forget(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    slot: u64,
    lsn: u64,
) {
    let caller = RequestCaller::from_scope(
        fixture.first.space(),
        [7; 16],
        [8; 16],
        NAMESPACE.into(),
        brain_metadata::api_keys::bits::FULL,
    );
    let request = RequestBody::Forget(ForgetRequest {
        memory_id: fixture.memory(slot).raw(),
        mode: ForgetMode::Soft,
        txn_id: None,
        act_as: None,
    });
    let operation = brain_ops::NativeSingleOperation::prepare(
        &caller
            .clone()
            .with_operation_key(*uuid::Uuid::now_v7().as_bytes()),
        request,
    )
    .unwrap();
    let forgotten = glommio::spawn_local(owner.clone().single_operation(caller, operation));
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(lsn));
    let ResponseBody::Forget(_) = forgotten.await.unwrap() else {
        panic!("a FORGET answers with its receipt");
    };
}

#[test]
fn a_space_past_the_memory_index_budget_recalls_the_exact_answer_from_its_disk_index() {
    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = recall_context(&fixture);
        let exact = recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;
        assert!(exact.trace.as_ref().unwrap().space_reads[0]
            .disk_ivf
            .is_none());
        let expected: Vec<u128> = (1..=PAGE).map(|slot| fixture.memory(slot).raw()).collect();
        assert_eq!(
            ranked(&exact).iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            expected,
            "the exact scan ranks the page's slots by how far they lean toward the cue"
        );

        let probed = recall(&owner, &fixture, &ctx, traced_request()).await;
        let plan = planned(&probed);
        assert!(
            matches!(plan.path, RecallTraceVectorPath::Ivf),
            "the plan probes the disk index: {plan:?}"
        );
        assert_eq!(plan.regime, RecallTraceVectorRegime::Unfiltered);
        assert_eq!(
            probed.degraded,
            Some(RecallDegradedWire::SemanticApproximate)
        );
        let cold = disk_probe(&probed);
        assert!(cold.complete);
        assert!((1..=cold.planned_lists).contains(&cold.lists_read));
        let base = vectors.disk_ivf().pin().unwrap();
        assert!(cold.planned_lists <= base.lists());
        assert!((1..=MEMORIES).contains(&cold.codes_scored));
        assert!((PAGE..=cold.rows_reranked).contains(&cold.rows_opened));
        assert!(cold.rows_reranked <= cold.codes_scored);
        assert_eq!(cold.chunks_erased, 0);
        assert_eq!(cold.cache_hits, 0);
        assert_eq!(cold.cache_temperature, RecallTraceIvfCacheTemperature::Cold);
        let warm = disk_probe(&recall(&owner, &fixture, &ctx, traced_request()).await);
        assert_eq!(warm.planned_lists, cold.planned_lists);
        assert_eq!(warm.lists_read, cold.lists_read);
        assert_eq!(warm.codes_scored, cold.codes_scored);
        assert_eq!(warm.rows_reranked, cold.rows_reranked);
        assert_eq!(warm.rows_opened, cold.rows_opened);
        assert_eq!(warm.bytes_read, warm.rows_reranked * ROW_READ_BYTES as u64);
        assert_eq!(warm.cache_hits, cold.chunks_opened);
        assert!(warm.cache_hits > 0);
        assert_eq!(warm.chunks_opened, 0);
        assert_eq!(warm.cache_temperature, RecallTraceIvfCacheTemperature::Warm);
        let chunk_bytes: u64 = base
            .directory()
            .iter()
            .filter_map(|(pointer, entry)| {
                let key = ChunkKey::new(base.identity(), *pointer, entry.domain());
                owner
                    .vector_budget
                    .chunk(&key)
                    .map(|_| pointer.framed_len())
            })
            .sum();
        assert_eq!(cold.bytes_read, warm.bytes_read + chunk_bytes);
        drop(base);
        // The calibration's target admits ⌊(1 − 0.95) × 10⌋ = 0 misses in a page of ten.
        let exact_scores: std::collections::HashMap<u128, f32> =
            ranked(&exact).into_iter().collect();
        let returned = ranked(&probed);
        assert_eq!(
            returned.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            expected
        );
        for (id, score) in returned {
            assert_eq!(
                score.to_bits(),
                exact_scores[&id].to_bits(),
                "memory {id:#x} carries the exact scan's score"
            );
        }
        drop(vectors);
        owner.close().await;
    });
}

#[test]
fn erasing_a_subject_excludes_its_vectors_from_an_already_built_disk_index() {
    use brain_planner::executor::KeyDomain;

    use super::super::ivf_files::probe_fixture;

    let fixture = Arc::new(Fixture::new());
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let subject = SubjectId::from_bytes([9; 16]);
        let erased_id = fixture.memory(1).raw();
        for slot in 1..=MEMORIES {
            encode_vector(
                &fixture,
                &owner,
                &drain,
                (slot, (slot == 1).then_some(subject)),
                embedding(slot),
            )
            .await;
        }
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let vectors = published.vectors();
        let ctx = std::rc::Rc::new(recall_context(&fixture));
        recall_until_disk_ready(&owner, &fixture, &ctx, vectors).await;
        let before = recall(&owner, &fixture, &ctx, traced_request()).await;
        assert_eq!(planned(&before).path, RecallTraceVectorPath::Ivf);
        assert_eq!(ranked(&before)[0].0, erased_id);
        let base = vectors.disk_ivf().pin().unwrap();
        assert_eq!(base.view().erasure_epoch(), 0);
        let subject_chunks: Vec<_> = base
            .directory()
            .iter()
            .filter(|(_, entry)| entry.domain() == KeyDomain::Subject(subject))
            .map(|(pointer, entry)| ChunkKey::new(base.identity(), *pointer, entry.domain()))
            .collect();
        assert!(!subject_chunks.is_empty());
        assert!(subject_chunks
            .iter()
            .any(|key| owner.vector_budget.chunk(key).is_some()));

        let probe = probe_fixture::observe();
        let in_flight = glommio::spawn_local({
            let (owner, fixture, ctx) = (
                Arc::clone(&owner),
                Arc::clone(&fixture),
                std::rc::Rc::clone(&ctx),
            );
            async move { recall(&owner, &fixture, &ctx, traced_request()).await }
        });
        observe(&probe.planned).await;
        let erasure = super::subject_erase::sweep(
            &fixture,
            &owner,
            &drain,
            fixture.first,
            subject,
            MEMORIES + 1,
        )
        .await;
        assert_eq!(erasure.memories(), 1);
        assert!(subject_chunks
            .iter()
            .all(|key| owner.vector_budget.chunk(key).is_none()));

        probe.resume.send(()).unwrap();

        let in_flight = in_flight.await;
        assert_eq!(
            disk_probe(&in_flight).chunks_erased,
            subject_chunks.len() as u64
        );
        for after in [
            in_flight,
            recall(&owner, &fixture, &ctx, traced_request()).await,
        ] {
            assert_eq!(planned(&after).path, RecallTraceVectorPath::Ivf);
            let returned = ranked(&after);
            assert!(!returned.is_empty(), "surviving vectors remain recallable");
            assert!(
                returned.iter().all(|(id, _)| *id != erased_id),
                "the pre-erasure index exposed the erased vector: {returned:?}"
            );
        }
        assert_eq!(
            vectors.disk_ivf().pin().unwrap().sequence(),
            base.sequence()
        );
        drop((base, published));
        owner.close().await;
    });
}

#[test]
fn filtered_reads_scan_and_a_forgotten_row_never_returns_from_the_disk_index() {
    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = recall_context(&fixture);
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;

        let mut sessions = traced_request();
        sessions.session_filter = Some(vec![5]);
        let frame = recall(&owner, &fixture, &ctx, sessions).await;
        let plan = planned(&frame);
        assert!(
            matches!(
                plan.path,
                RecallTraceVectorPath::Exact | RecallTraceVectorPath::ExactBounded
            ) && matches!(
                plan.regime,
                RecallTraceVectorRegime::ScanFiltered | RecallTraceVectorRegime::OverMatches
            ),
            "a session filter reads its counted matches or scans, never the disk index: {plan:?}"
        );
        assert!(frame.memories.is_empty(), "no memory is in that session");

        let mut as_of = traced_request();
        as_of.as_of_record_time_unix_nanos = Some(u64::MAX / 2);
        let frame = recall(&owner, &fixture, &ctx, as_of).await;
        let plan = planned(&frame);
        assert!(
            matches!(
                plan.path,
                RecallTraceVectorPath::Exact | RecallTraceVectorPath::ExactBounded
            ) && plan.regime == RecallTraceVectorRegime::ScanFiltered,
            "an as-of read scans: {plan:?}"
        );

        forget(&fixture, &owner, &drain, 1, MEMORIES + 1).await;
        let frame = recall(&owner, &fixture, &ctx, traced_request()).await;
        assert!(matches!(planned(&frame).path, RecallTraceVectorPath::Ivf));
        let returned: Vec<u128> = ranked(&frame).iter().map(|(id, _)| *id).collect();
        assert!(
            !returned.contains(&fixture.memory(1).raw()),
            "the forgotten memory still in the disk index is not returned"
        );
        assert_eq!(
            returned[..PAGE as usize - 1],
            (2..=PAGE)
                .map(|slot| fixture.memory(slot).raw())
                .collect::<Vec<_>>()[..]
        );
        drop(vectors);
        owner.close().await;
    });
}

#[test]
fn a_probe_whose_share_ends_after_its_list_read_answers_partially() {
    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), true);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = recall_context(&fixture);
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;

        let frame = recall(&owner, &fixture, &ctx, traced_request()).await;
        assert!(matches!(planned(&frame).path, RecallTraceVectorPath::Ivf));
        let probe = disk_probe(&frame);
        assert!(!probe.complete);
        assert!((1..=probe.planned_lists).contains(&probe.lists_read));
        assert!(probe.chunks_opened > 0 && probe.bytes_read > 0);
        assert_eq!(probe.rows_opened, 0);
        assert_eq!(probe.rows_reranked, 0);
        assert_eq!(
            frame.degraded,
            Some(RecallDegradedWire::SemanticPartial),
            "a probe stopped before its rerank reports the semantic lane partial"
        );
        let returned: Vec<u128> = ranked(&frame).iter().map(|(id, _)| *id).collect();
        assert!(
            returned
                .iter()
                .all(|id| (1..=MEMORIES).any(|slot| fixture.memory(slot).raw() == *id)),
            "every returned memory is one of the space's"
        );
        drop(vectors);
        owner.close().await;
    });
}

#[test]
fn the_vector_budget_alone_moves_a_space_between_the_memory_and_disk_tiers() {
    use tracing_subscriber::prelude::*;

    struct AnnFinished(flume::Sender<()>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for AnnFinished {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let metadata = event.metadata();
            if metadata.target().ends_with("::memory_ann_build")
                && metadata.fields().field("steps").is_some()
            {
                let _ = self.0.try_send(());
            }
        }
    }

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (finished, completion) = flume::bounded(1);
        let subscriber = tracing_subscriber::registry().with(AnnFinished(finished));
        let dispatch = tracing::Dispatch::new(subscriber);
        let _capture = tracing::dispatcher::set_default(&dispatch);
        let (owner, drain) = owner_with(&fixture, u64::MAX, false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = recall_context(&fixture);
        let mut wanted = false;
        for _ in 0..RECALLS_BEFORE_INDEX {
            let frame = recall(&owner, &fixture, &ctx, traced_request()).await;
            wanted |= planned(&frame).index_wanted;
            if wanted {
                break;
            }
        }
        assert!(
            wanted,
            "a space whose index fits asks for the in-memory index"
        );
        completion.recv_async().await.unwrap();
        assert!(matches!(
            vectors.memory_ann().pin().state(),
            AnnState::Ready { .. }
        ));
        let frame = recall(&owner, &fixture, &ctx, traced_request()).await;
        assert!(
            matches!(planned(&frame).path, RecallTraceVectorPath::Ann),
            "the memory tier probes the in-memory index: {:?}",
            planned(&frame)
        );
        assert_eq!(
            vectors.disk_ivf().state(),
            DiskIvfState::Absent,
            "the memory tier builds no disk index"
        );
        drop(vectors);
        owner.close().await;
        drop(drain);

        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let vectors = Arc::clone(published.vectors());
        drop(published);
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;
        let frame = recall(&owner, &fixture, &ctx, traced_request()).await;
        assert!(
            matches!(planned(&frame).path, RecallTraceVectorPath::Ivf),
            "the same space past a smaller budget probes its disk index"
        );
        assert_eq!(
            frame.degraded,
            Some(RecallDegradedWire::SemanticApproximate)
        );
        assert_eq!(
            ranked(&frame).iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            (1..=PAGE)
                .map(|slot| fixture.memory(slot).raw())
                .collect::<Vec<_>>()
        );
        drop((vectors, drain));
        owner.close().await;
    });
}

/// When a queued disk IVF step that has not reached its observation counts
/// as stalled: [`ANSWER_WITHIN`] after the latest announced progress. That is
/// the wait's `started`, the end of the latest coalescing window, the end of
/// the latest wait for the build seat and, while a step is queued for the
/// seat, its queueing and the seat holder's latest finished stage.
fn stalled_at(started: Instant) -> Instant {
    use super::super::disk_ivf_build::tail_refresh_fixture;

    let queued = tail_refresh_fixture::seat_queued_since().map(|since| {
        tail_refresh_fixture::seat_holder_progress_at().map_or(since, |at| at.max(since))
    });
    [
        tail_refresh_fixture::coalescing_until(),
        tail_refresh_fixture::seat_wait_ended_at(),
        queued,
    ]
    .into_iter()
    .flatten()
    .fold(started, Instant::max)
        + ANSWER_WITHIN
}

/// A queued disk IVF step made no announced progress within
/// [`ANSWER_WITHIN`].
struct Stalled;

/// Waits for a queued disk IVF step's observation, refused once the step
/// stalls ([`stalled_at`]).
async fn try_observe<T>(event: &flume::Receiver<T>) -> Result<T, Stalled> {
    let started = Instant::now();
    let received = async {
        Ok(event
            .recv_async()
            .await
            .expect("the observation is connected"))
    };
    let stalled = async {
        loop {
            let at = stalled_at(started);
            let now = Instant::now();
            if now >= at {
                return Err(Stalled);
            }
            glommio::timer::sleep(at - now).await;
        }
    };
    futures_lite::future::or(received, stalled).await
}

/// Waits for a queued disk IVF step's observation; a stalled step fails.
async fn observe<T>(event: &flume::Receiver<T>) -> T {
    try_observe(event)
        .await
        .unwrap_or_else(|Stalled| panic!("the queued disk IVF step did not reach its observation"))
}

/// Waits until a tail refresh step is queued for the build seat, and returns
/// since when; a step that stalls before queueing fails.
async fn queued_for_seat() -> Instant {
    use super::super::disk_ivf_build::tail_refresh_fixture;

    let started = Instant::now();
    loop {
        if let Some(since) = tail_refresh_fixture::seat_queued_since() {
            return since;
        }
        assert!(
            Instant::now() < stalled_at(started),
            "the tail refresh step never queued for the build seat"
        );
        glommio::timer::sleep(Duration::from_millis(5)).await;
    }
}

async fn finish_refresh(refresh: &super::super::disk_ivf_build::tail_refresh_fixture::Observation) {
    observe(&refresh.prepared).await;
    refresh.resume.send(()).unwrap();
    observe(&refresh.completed).await;
}

async fn settle_deferred_vector(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    slot: u64,
    refresh: &super::super::disk_ivf_build::tail_refresh_fixture::Observation,
) {
    use brain_workers::workers::space_memory_vectors::EmbeddedMemory;
    use brain_workers::workers::SpaceDerivationTarget;

    let caller = fixture.caller(fixture.first, None);
    let mut phase = fixture.memory_phase(fixture.first, &caller, slot, TEXT, None);
    let Phase::UpsertMemory { vector, .. } = &mut phase else {
        unreachable!("the fixture writes a memory");
    };
    *vector = None;
    let intent = fixture.intent_for_phase(fixture.first, RequestId::new(), 11, phase);
    let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(slot));
    write.await.unwrap();
    finish_refresh(refresh).await;

    let target = SpaceDerivationTarget::new(fixture.namespace, fixture.first.space());
    let model = brain_embed::Dispatcher::fingerprint(&NativeFixtureEmbedder::default());
    let stored = glommio::spawn_local(owner.clone().store_memory_vectors(
        target,
        model,
        vec![EmbeddedMemory::new(
            fixture.memory(slot),
            None,
            Box::new(cue_unit()),
        )],
        Vec::new(),
        Instant::now() + ANSWER_WITHIN,
    ));
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(slot + 1));
    assert_eq!(stored.await.unwrap(), 1);
}

#[test]
fn a_committed_vector_remains_recallable_across_the_tail_handoff() {
    use super::super::disk_ivf_build::tail_refresh_fixture;

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = recall_context(&fixture);
        let refresh = tail_refresh_fixture::observe();
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;
        finish_refresh(&refresh).await;

        let direct = MEMORIES + 1;
        encode_vector(&fixture, &owner, &drain, (direct, None), cue_unit()).await;
        finish_refresh(&refresh).await;
        assert_eq!(vectors.disk_ivf().pin().unwrap().tails().len(), 1);

        let deferred = direct + 1;
        settle_deferred_vector(&fixture, &owner, &drain, deferred, &refresh).await;
        finish_refresh(&refresh).await;
        assert_eq!(vectors.disk_ivf().pin().unwrap().tails().len(), 2);

        let frame = recall(&owner, &fixture, &ctx, traced_request()).await;
        assert_eq!(planned(&frame).path, RecallTraceVectorPath::Ivf);
        for slot in [direct, deferred] {
            assert!(ranked(&frame)
                .iter()
                .any(|(id, _)| *id == fixture.memory(slot).raw()));
        }
        drop(vectors);
        owner.close().await;
    });
}

#[test]
fn a_tail_refresh_prepares_only_after_its_announced_coalescing_window() {
    use super::super::disk_ivf_build::tail_refresh_fixture;

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = recall_context(&fixture);
        let refresh = tail_refresh_fixture::observe();
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;
        finish_refresh(&refresh).await;
        let before = tail_refresh_fixture::coalescing_until()
            .expect("the first refresh announced its coalescing window");

        encode_vector(&fixture, &owner, &drain, (MEMORIES + 1, None), cue_unit()).await;
        observe(&refresh.prepared).await;
        let announced = tail_refresh_fixture::coalescing_until()
            .expect("the refresh announced its coalescing window");
        assert!(
            announced > before,
            "the queued step announced its own window"
        );
        assert!(
            announced <= Instant::now(),
            "the step prepared before its announced window ended"
        );
        refresh.resume.send(()).unwrap();
        observe(&refresh.completed).await;

        drop(vectors);
        owner.close().await;
    });
}

#[test]
fn a_queued_tail_refresh_prepares_only_after_the_build_seat_is_released() {
    use super::super::disk_ivf_build::tail_refresh_fixture;

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = recall_context(&fixture);
        let refresh = tail_refresh_fixture::observe();
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;
        finish_refresh(&refresh).await;
        assert!(tail_refresh_fixture::seat_queued_since().is_none());

        // A holder that keeps finishing stages holds the seat for longer
        // than one step may go without progress.
        let held = owner.disk_ivf_build_seat.acquire().await.unwrap();
        encode_vector(&fixture, &owner, &drain, (MEMORIES + 1, None), cue_unit()).await;
        let holder = async move {
            let release_at = Instant::now() + ANSWER_WITHIN + Duration::from_secs(2);
            while Instant::now() < release_at {
                glommio::timer::sleep(Duration::from_secs(1)).await;
                tail_refresh_fixture::seat_holder_progressed();
            }
            let released = Instant::now();
            drop(held);
            released
        };
        let step = async {
            let queued = queued_for_seat().await;
            observe(&refresh.prepared).await;
            (queued, Instant::now())
        };
        let (released, (queued, prepared)) = futures_lite::future::zip(holder, step).await;
        assert!(
            queued <= released,
            "the step queued while the seat was held"
        );
        assert!(
            released <= prepared,
            "the step prepared while the seat was held"
        );
        assert!(tail_refresh_fixture::seat_queued_since().is_none());
        refresh.resume.send(()).unwrap();
        observe(&refresh.completed).await;

        drop(vectors);
        owner.close().await;
    });
}

#[test]
fn a_step_queued_behind_a_seat_holder_without_progress_stalls_within_the_answer_bound() {
    use super::super::disk_ivf_build::tail_refresh_fixture;

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = recall_context(&fixture);
        let refresh = tail_refresh_fixture::observe();
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;
        finish_refresh(&refresh).await;

        let held = owner.disk_ivf_build_seat.acquire().await.unwrap();
        encode_vector(&fixture, &owner, &drain, (MEMORIES + 1, None), cue_unit()).await;
        queued_for_seat().await;
        // The holder announces nothing after the step queued, so the stall
        // is due at the deadline the wait computes when it starts.
        let due = stalled_at(Instant::now());
        assert!(
            try_observe(&refresh.prepared).await.is_err(),
            "a step behind a wedged seat holder is reported stalled"
        );
        let reported = Instant::now();
        assert!(reported >= due, "the stall was reported before it was due");
        assert!(
            reported - due <= TIMER_LATENESS,
            "the stall was reported {:?} after it was due",
            reported - due
        );

        drop(held);
        finish_refresh(&refresh).await;
        drop(vectors);
        owner.close().await;
    });
}

#[test]
fn a_burst_of_committed_vectors_shares_one_follow_up_tail_rebuild() {
    use super::super::disk_ivf_build::tail_refresh_fixture;

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = recall_context(&fixture);
        let refresh = tail_refresh_fixture::observe();
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;
        finish_refresh(&refresh).await;
        let scheduled = tail_refresh_fixture::scheduled_count();

        let first = MEMORIES + 1;
        encode_vector(&fixture, &owner, &drain, (first, None), cue_unit()).await;
        observe(&refresh.prepared).await;
        // Every ack completes while the first rebuilt snapshot is paused.
        for slot in first + 1..=first + PAGE {
            encode_vector(&fixture, &owner, &drain, (slot, None), embedding(slot)).await;
        }
        assert_eq!(tail_refresh_fixture::scheduled_count() - scheduled, 1);
        refresh.resume.send(()).unwrap();
        observe(&refresh.completed).await;
        assert_eq!(vectors.disk_ivf().pin().unwrap().tails().len(), 1);

        finish_refresh(&refresh).await;
        assert_eq!(
            vectors.disk_ivf().pin().unwrap().tails().len(),
            1 + PAGE as usize
        );
        drop(vectors);
        owner.close().await;
    });
}

#[test]
fn a_reopened_disk_base_recovers_vectors_committed_while_it_was_offline() {
    use super::super::disk_ivf_build::tail_refresh_fixture;

    let fixture = Fixture::new();
    run_until_complete(move || async move {
        let bytes = budget_short_of_the_memory_index();
        let (owner, drain) = owner_with(&fixture, bytes, false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = recall_context(&fixture);
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;
        drop(vectors);
        owner.close().await;

        // The writer opens the records and never loads their derived disk index.
        let pending = MEMORIES + 1;
        let (writer, drain) = owner_with(&fixture, bytes, false);
        encode_vector(&fixture, &writer, &drain, (pending, None), cue_unit()).await;
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = writer
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        assert_eq!(published.vectors().disk_ivf().state(), DiskIvfState::Absent);
        drop(published);
        writer.close().await;

        let (reopened, _) = owner_with(&fixture, bytes, false);
        let published = reopened
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        let vectors = Arc::clone(published.vectors());
        let refresh = tail_refresh_fixture::observe();
        recall_until_disk_ready(&reopened, &fixture, &ctx, &vectors).await;
        observe(&refresh.prepared).await;
        let empty = vectors.disk_ivf().pin().unwrap();
        let read = published.read().unwrap();
        let backlog = brain_blocking::spawn(move || {
            let snapshot = read.records().pin_snapshot().unwrap();
            assert!(empty.tails().is_empty());
            empty.backlog_rows(snapshot.phase().transaction()).unwrap()
        })
        .await;
        assert_eq!(backlog, 1);
        let before = recall(&reopened, &fixture, &ctx, traced_request()).await;
        assert_eq!(planned(&before).path, RecallTraceVectorPath::Ivf);
        assert_eq!(ranked(&before)[0].0, fixture.memory(pending).raw());

        refresh.resume.send(()).unwrap();
        observe(&refresh.completed).await;
        let pin = vectors.disk_ivf().pin().unwrap();
        assert_eq!(pin.sequence(), 1);
        assert_eq!(pin.tails().len(), 1);
        let after = recall(&reopened, &fixture, &ctx, traced_request()).await;
        assert_eq!(planned(&after).path, RecallTraceVectorPath::Ivf);
        assert_eq!(ranked(&after)[0].0, fixture.memory(pending).raw());

        drop((pin, published, vectors));
        reopened.close().await;
    });
}

#[test]
fn disk_ivf_erasure_removes_resident_tails_and_refuses_a_refresh_of_the_old_prefix() {
    use super::super::disk_ivf_build::tail_refresh_fixture;
    use super::super::ivf_files::probe_fixture;

    let fixture = Arc::new(Fixture::new());
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = std::rc::Rc::new(recall_context(&fixture));
        let refresh = tail_refresh_fixture::observe();
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;
        finish_refresh(&refresh).await;

        let subject = SubjectId::from_bytes([9; 16]);
        let survivor = MEMORIES + 1;
        let erased = survivor + 1;
        let suffix = erased + 1;
        encode_vector(&fixture, &owner, &drain, (survivor, None), cue_unit()).await;
        finish_refresh(&refresh).await;
        encode_vector(
            &fixture,
            &owner,
            &drain,
            (erased, Some(subject)),
            cue_unit(),
        )
        .await;
        finish_refresh(&refresh).await;
        let old = vectors.disk_ivf().pin().unwrap();
        assert_eq!(old.tails().len(), 2);

        encode_vector(&fixture, &owner, &drain, (suffix, None), cue_unit()).await;
        observe(&refresh.prepared).await;
        let probe = probe_fixture::observe();
        let in_flight = glommio::spawn_local({
            let (owner, fixture, ctx) = (
                Arc::clone(&owner),
                Arc::clone(&fixture),
                std::rc::Rc::clone(&ctx),
            );
            async move { recall(&owner, &fixture, &ctx, traced_request()).await }
        });
        observe(&probe.planned).await;

        let erasure = super::subject_erase::sweep(
            &fixture,
            &owner,
            &drain,
            fixture.first,
            subject,
            suffix + 1,
        )
        .await;
        assert_eq!(erasure.memories(), 1);
        let filtered = vectors.disk_ivf().pin().unwrap();
        assert_eq!(filtered.tails().len(), 1);
        assert_eq!(filtered.tails().watermark(), old.tails().watermark());
        assert_eq!(old.tails().len(), 2);

        refresh.resume.send(()).unwrap();
        observe(&refresh.completed).await;
        let after_stale_refresh = vectors.disk_ivf().pin().unwrap();
        assert_eq!(after_stale_refresh.tails().len(), 1);
        assert_eq!(
            after_stale_refresh.tails().watermark(),
            old.tails().watermark()
        );

        probe.resume.send(()).unwrap();
        let pinned = in_flight.await;
        assert_eq!(observe(&probe.scanned).await, 1);
        let current = recall(&owner, &fixture, &ctx, traced_request()).await;
        assert_eq!(observe(&probe.scanned).await, 1);
        for frame in [pinned, current] {
            assert_eq!(planned(&frame).path, RecallTraceVectorPath::Ivf);
            let rows = ranked(&frame);
            for slot in [survivor, suffix] {
                assert!(rows.iter().any(|(id, _)| *id == fixture.memory(slot).raw()));
            }
            assert!(rows
                .iter()
                .all(|(id, _)| *id != fixture.memory(erased).raw()));
        }

        finish_refresh(&refresh).await;
        assert_eq!(vectors.disk_ivf().pin().unwrap().tails().len(), 2);

        // The next subject has a code in the paused refresh only.
        let pending_subject = SubjectId::from_bytes([10; 16]);
        let pending_slot = suffix + 2;
        encode_vector(
            &fixture,
            &owner,
            &drain,
            (pending_slot, Some(pending_subject)),
            cue_unit(),
        )
        .await;
        observe(&refresh.prepared).await;
        let before_pending_erase = vectors.disk_ivf().pin().unwrap();
        assert_eq!(before_pending_erase.tails().len(), 2);
        let probe = probe_fixture::observe();
        let exact_suffix = glommio::spawn_local({
            let (owner, fixture, ctx) = (
                Arc::clone(&owner),
                Arc::clone(&fixture),
                std::rc::Rc::clone(&ctx),
            );
            async move { recall(&owner, &fixture, &ctx, traced_request()).await }
        });
        observe(&probe.planned).await;
        let erasure = super::subject_erase::sweep(
            &fixture,
            &owner,
            &drain,
            fixture.first,
            pending_subject,
            pending_slot + 1,
        )
        .await;
        assert_eq!(erasure.memories(), 1);
        refresh.resume.send(()).unwrap();
        observe(&refresh.completed).await;
        let after_pending_erase = vectors.disk_ivf().pin().unwrap();
        assert_eq!(
            after_pending_erase.tails().len(),
            2,
            "a stale refresh restored pending subject codes"
        );
        assert_eq!(
            after_pending_erase.tails().watermark(),
            before_pending_erase.tails().watermark()
        );
        probe.resume.send(()).unwrap();
        let exact_suffix = exact_suffix.await;
        assert_eq!(planned(&exact_suffix).path, RecallTraceVectorPath::Ivf);
        let returned = ranked(&exact_suffix);
        assert!(returned
            .iter()
            .any(|(id, _)| *id == fixture.memory(suffix).raw()));
        assert!(returned
            .iter()
            .all(|(id, _)| *id != fixture.memory(pending_slot).raw()));
        finish_refresh(&refresh).await;

        drop((old, filtered, after_stale_refresh, vectors));
        owner.close().await;
    });
}

#[test]
fn a_recall_in_flight_keeps_the_tails_and_watermark_it_planned() {
    use super::super::disk_ivf_build::tail_refresh_fixture;
    use super::super::ivf_files::probe_fixture;

    let fixture = Arc::new(Fixture::new());
    run_until_complete(move || async move {
        let (owner, drain) = owner_with(&fixture, budget_short_of_the_memory_index(), false);
        let vectors = encode_space(&fixture, &owner, &drain).await;
        let ctx = std::rc::Rc::new(recall_context(&fixture));
        let refresh = tail_refresh_fixture::observe();
        recall_until_disk_ready(&owner, &fixture, &ctx, &vectors).await;
        finish_refresh(&refresh).await;

        let slot = MEMORIES + 1;
        encode_vector(&fixture, &owner, &drain, (slot, None), cue_unit()).await;
        observe(&refresh.prepared).await;
        let probe = probe_fixture::observe();
        let in_flight = glommio::spawn_local({
            let (owner, fixture, ctx) = (
                Arc::clone(&owner),
                Arc::clone(&fixture),
                std::rc::Rc::clone(&ctx),
            );
            async move { recall(&owner, &fixture, &ctx, traced_request()).await }
        });
        observe(&probe.planned).await;
        refresh.resume.send(()).unwrap();
        observe(&refresh.completed).await;
        assert_eq!(vectors.disk_ivf().pin().unwrap().tails().len(), 1);

        probe.resume.send(()).unwrap();
        let older = in_flight.await;
        assert_eq!(planned(&older).path, RecallTraceVectorPath::Ivf);
        assert_eq!(observe(&probe.scanned).await, 1);
        assert_eq!(ranked(&older)[0].0, fixture.memory(slot).raw());

        let newer = recall(&owner, &fixture, &ctx, traced_request()).await;
        assert_eq!(planned(&newer).path, RecallTraceVectorPath::Ivf);
        assert_eq!(observe(&probe.scanned).await, 0);
        assert_eq!(ranked(&newer)[0].0, fixture.memory(slot).raw());

        drop(vectors);
        owner.close().await;
    });
}
