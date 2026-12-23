#![cfg(target_os = "linux")]

//! The embedder gate as a client meets it. Writes are acknowledged in every
//! gate state, because embedding runs after the ack. What the gate decides is
//! whether the operator endpoint may embed: a pending gate holds embeds and
//! cue embeds until the probe settles, an unavailable one leaves memories
//! queued and recall without its semantic lane, and a mismatched one writes
//! no vector and refuses recall naming both spaces.

mod support_derived;
mod support_harness;

use std::sync::Arc;
use std::time::Duration;

use brain_embed::{Dispatcher, EmbedderGate, GateState, GatedDispatcher};
use brain_protocol::envelope::response::ErrorCodeWire;
use brain_protocol::ops::memory::RecallDegradedWire;
use brain_protocol::{ExtractionMode, RecallRequest, RequestBody, ResponseBody};
use brain_server::config;
use support_derived::{Client, Space};
use support_harness::KeywordDispatcher;

const SPACE: Space = Space::new("tenant_embedder_gate", "notes");
const SUBJECT: &str = "archivist";
const TEXT: &str = "the obsidian lighthouse keeper logs every storm";
const BOUND: &str = "declared:0123456789abcdef0123456789abcdef";
const MEASURED: &str = "measured:fedcba9876543210fedcba9876543210";

fn lighthouse(text: &str) -> bool {
    text.contains("lighthouse")
}

fn recall(cue: &str) -> RequestBody {
    RequestBody::Recall(RecallRequest {
        scope: Default::default(),
        trace: true,
        cue_text: cue.into(),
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
        include_text: true,
        txn_id: None,
        act_as: SPACE.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    })
}

/// The keyword fixture behind a gate in `state`, as the boot wires the
/// operator endpoint.
fn gated(
    fingerprint: u8,
    state: GateState,
) -> (
    Arc<KeywordDispatcher>,
    Arc<EmbedderGate>,
    Arc<dyn Dispatcher>,
) {
    let endpoint = KeywordDispatcher::new(&[("lighthouse", 0)], [fingerprint; 16]);
    let gate = Arc::new(EmbedderGate::with_state(state));
    let dispatcher: Arc<dyn Dispatcher> =
        Arc::new(GatedDispatcher::new(endpoint.clone(), gate.clone()));
    (endpoint, gate, dispatcher)
}

fn verified() -> GateState {
    GateState::Verified {
        space: BOUND.into(),
    }
}

fn unavailable() -> GateState {
    GateState::Unavailable {
        cause: "the endpoint did not answer the probe: connection refused".into(),
    }
}

async fn wait_embedding_pending(client: &mut Client, pending: u64) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while client.space_status(SPACE, SUBJECT).await.embedding_pending != pending {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("embedding_pending never reached {pending}"));
}

/// An endpoint down at boot: the write is acknowledged and stays queued,
/// recall answers lexically and says it ran without the semantic lane, and
/// once the probe verifies the space the queue drains and recall runs whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_provider_down_at_boot_acks_writes_degrades_recall_and_drains_once_it_recovers() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (endpoint, gate, dispatcher) = gated(0x51, unavailable());
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data.path(), dispatcher).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;

    let ack = client.encode(SPACE, SUBJECT, TEXT).await;
    assert!(ack.lsn > 0, "acknowledged while the gate is unavailable");
    wait_embedding_pending(&mut client, 1).await;

    let (_, body) = client.call(recall("lighthouse keeper storm")).await;
    let ResponseBody::Recall(frame) = body else {
        panic!("RECALL failed: {body:?}");
    };
    assert_eq!(
        frame.degraded,
        Some(RecallDegradedWire::SemanticUnavailable)
    );
    let trace = frame.trace.as_ref().expect("a traced recall");
    assert!(trace.embed.semantic_unavailable);
    assert!(
        frame.memories.iter().any(|m| m.memory_id == ack.memory_id),
        "the term lanes still find the memory"
    );
    assert!(
        frame.settled_through_lsn < ack.lsn,
        "the watermark stays honest"
    );
    assert!(
        endpoint.embedded().is_empty(),
        "an unavailable gate sends nothing to the endpoint"
    );

    gate.settle(verified()).expect("unavailable → verified");
    client.wait_embedded(SPACE, SUBJECT).await;
    assert!(endpoint.calls_matching(lighthouse) >= 1);

    let (_, body) = client.call(recall("lighthouse keeper storm")).await;
    let ResponseBody::Recall(frame) = body else {
        panic!("RECALL failed: {body:?}");
    };
    assert_eq!(frame.degraded, None, "a verified gate recalls whole");
    assert!(
        !frame
            .trace
            .as_ref()
            .expect("traced")
            .embed
            .semantic_unavailable
    );
    assert!(frame.memories.iter().any(|m| m.memory_id == ack.memory_id));

    drop(client);
    server.stop().await;
}

/// A recall that arrives before the probe has answered waits for it, then
/// completes with the semantic lane.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recall_during_a_pending_probe_waits_for_the_gate_then_completes() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (endpoint, gate, dispatcher) = gated(0x52, GateState::Pending);
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data.path(), dispatcher).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;
    let ack = client.encode(SPACE, SUBJECT, TEXT).await;
    assert!(ack.lsn > 0, "acknowledged while the gate is pending");

    let mut recaller = Client::connect(&server, &[SPACE.namespace]).await;
    let recalling = tokio::spawn(async move {
        let (_, body) = recaller.call(recall("lighthouse keeper storm")).await;
        body
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !recalling.is_finished(),
        "a pending gate holds the cue embed"
    );
    assert!(
        endpoint.embedded().is_empty(),
        "nothing reached the endpoint"
    );

    gate.settle(verified()).expect("pending → verified");
    let body = tokio::time::timeout(Duration::from_secs(10), recalling)
        .await
        .expect("the recall completes once the gate settles")
        .expect("the recall task");
    let ResponseBody::Recall(frame) = body else {
        panic!("RECALL failed: {body:?}");
    };
    assert_eq!(frame.degraded, None);
    assert!(endpoint.calls_matching(|text| text.contains("keeper storm")) >= 1);
    client.wait_embedded(SPACE, SUBJECT).await;

    drop(client);
    server.stop().await;
}

/// An endpoint serving another vector space: writes are acknowledged and no
/// vector is written, and recall is refused with a code and a message naming
/// both spaces.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_mismatched_space_writes_no_vector_and_refuses_recall_naming_both_spaces() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (endpoint, _gate, dispatcher) = gated(
        0x53,
        GateState::Mismatch {
            bound: BOUND.into(),
            measured: MEASURED.into(),
        },
    );
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data.path(), dispatcher).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;
    let ack = client.encode(SPACE, SUBJECT, TEXT).await;
    assert!(ack.lsn > 0, "acknowledged while the space is mismatched");
    wait_embedding_pending(&mut client, 1).await;

    let (_, body) = client.call(recall("lighthouse keeper storm")).await;
    let ResponseBody::Error(error) = body else {
        panic!("a mismatched space must refuse recall: {body:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::VectorSpaceMismatch);
    assert!(error.message.contains(BOUND), "{}", error.message);
    assert!(error.message.contains(MEASURED), "{}", error.message);

    tokio::time::sleep(Duration::from_millis(500)).await;
    let status = client.space_status(SPACE, SUBJECT).await;
    assert_eq!(
        status.embedding_pending, 1,
        "the work stays queued: {status:?}"
    );
    assert!(status.settled_through_lsn < ack.lsn, "{status:?}");
    assert!(
        endpoint.embedded().is_empty(),
        "no text reached an endpoint serving another space"
    );

    drop(client);
    server.stop().await;
}

/// A write queued while the endpoint was down survives a restart, waits on
/// the next boot's pending gate, and is embedded once that probe verifies the
/// space.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restart_replays_queued_embeddings_once_the_gate_verifies() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (endpoint, _, dispatcher) = gated(0x54, unavailable());
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data.path(), dispatcher).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;
    let ack = client.encode(SPACE, SUBJECT, TEXT).await;
    wait_embedding_pending(&mut client, 1).await;
    assert!(endpoint.embedded().is_empty());
    drop(client);
    server.stop().await;

    let (endpoint, gate, dispatcher) = gated(0x54, GateState::Pending);
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data.path(), dispatcher).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    wait_embedding_pending(&mut client, 1).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        client.space_status(SPACE, SUBJECT).await.embedding_pending,
        1,
        "a pending gate holds the replayed work"
    );
    assert!(endpoint.embedded().is_empty());

    gate.settle(verified()).expect("pending → verified");
    client.wait_embedded(SPACE, SUBJECT).await;
    assert!(endpoint.calls_matching(lighthouse) >= 1);
    // Links follow the embedding; the write settles once they land.
    client.wait_settled(SPACE, SUBJECT).await;
    let status = client.space_status(SPACE, SUBJECT).await;
    assert!(status.settled_through_lsn >= ack.lsn, "{status:?}");

    drop(client);
    server.stop().await;
}
