//! Recall served from a space's disk IVF index: a space whose in-memory index
//! cannot fit the shard's vector budget asks for the disk tier, builds it, and
//! answers later recalls by probing it, with the exact scan's answer and scores;
//! filters and forgotten rows are honoured; a share that ends between the
//! probe's rounds answers partially; and the budget alone picks the tier.

use brain_planner::executor::{ann_bytes_per_node, DiskIvfState, ResidentSpaceVectors};
use brain_planner::query::AnnState;
use brain_protocol::ops::memory::{
    RecallDegradedWire, RecallTraceVectorPath, RecallTraceVectorPlan, RecallTraceVectorRegime,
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
/// The exact-row cost the shard has measured: 200 rows cost one second to scan, far more
/// than a probe's re-scores, so an index is worth building.
const MEASURED_ROW: Duration = Duration::from_millis(5);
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
    for _ in 0..MEASURED_SAMPLES {
        owner.vector_costs.record_exact(MEASURED_ROW, 1);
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
