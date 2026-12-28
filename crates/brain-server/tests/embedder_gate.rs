#![cfg(target_os = "linux")]

//! The embedder gate as a client meets it. Writes are acknowledged in every
//! gate state, because embedding runs after the ack. The pending, unavailable
//! and mismatched gates hold queued write embeddings. Cold native recall uses
//! local retrieval in each state and after the endpoint recovers.

mod support_derived;
mod support_harness;

use std::sync::Arc;
use std::time::Duration;

use brain_embed::{Dispatcher, EmbedderGate, GateState, GatedDispatcher};
use brain_protocol::ops::memory::RecallDegradedWire;
use brain_protocol::{
    CheckedAnswerWire, CheckedStopWire, ExtractionMode, RecallRequest, RecallResponseFrame,
    RequestBody, ResponseBody, WantWire,
};
use brain_server::config;
use support_derived::{Client, Space};
use support_harness::KeywordDispatcher;

const SPACE: Space = Space::new("tenant_embedder_gate", "notes");
const SUBJECT: &str = "archivist";
const TEXT: &str = "the obsidian lighthouse keeper logs every storm";
const CUE: &str = "lighthouse keeper storm";
const CHECKED_CUE: &str = "obsidian lighthouse storm";
const READY_CUE: &str = "obsidian lighthouse keeper";
const BOUND: &str = "declared:0123456789abcdef0123456789abcdef";
const MEASURED: &str = "measured:fedcba9876543210fedcba9876543210";

fn lighthouse(text: &str) -> bool {
    text.contains("lighthouse")
}

fn recall(cue: &str, want: Option<WantWire>) -> RequestBody {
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
        want,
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

async fn assert_local_recall(
    client: &mut Client,
    cue: &str,
    want: Option<WantWire>,
    memory: u128,
) -> RecallResponseFrame {
    let (_, body) = tokio::time::timeout(Duration::from_secs(5), client.call(recall(cue, want)))
        .await
        .unwrap_or_else(|_| panic!("native recall waited for the provider for {cue:?}"));
    let ResponseBody::Recall(frame) = body else {
        panic!("RECALL failed for {cue:?}: {body:?}");
    };
    assert_eq!(
        frame.degraded,
        Some(RecallDegradedWire::SemanticUnavailable),
        "{cue:?}"
    );
    let trace = frame.trace.as_ref().expect("a traced recall");
    assert!(trace.embed.semantic_unavailable, "{cue:?}");
    assert!(
        frame.memories.iter().any(|hit| hit.memory_id == memory),
        "the term lanes find the write for {cue:?}"
    );
    let checked = want.map(|_| CheckedAnswerWire::Incomplete {
        reason: CheckedStopWire::Unbound,
    });
    assert_eq!(frame.checked_answer.as_deref(), checked.as_ref(), "{cue:?}");
    frame
}

/// An endpoint down at boot: the write is acknowledged and stays queued,
/// recall answers lexically, and once the probe verifies the space the queue
/// drains while a cold recall still uses local retrieval.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_recall_gate_recovers_writes_and_keeps_cold_reads_local() {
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

    let frame = assert_local_recall(&mut client, CUE, None, ack.memory_id).await;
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
    client.wait_settled(SPACE, SUBJECT).await;
    assert!(endpoint.calls_matching(|text| text == TEXT) >= 1);
    let received = endpoint.embedded();
    assert_local_recall(&mut client, READY_CUE, None, ack.memory_id).await;
    assert_local_recall(
        &mut client,
        CHECKED_CUE,
        Some(WantWire::Checked),
        ack.memory_id,
    )
    .await;
    assert_eq!(
        endpoint.embedded(),
        received,
        "the ready provider saw a cue"
    );

    drop(client);
    server.stop().await;
}

/// Reads finish while the probe is still pending and write embedding waits
/// for a verified endpoint.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_recall_gate_pending_completes_before_the_probe() {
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
    wait_embedding_pending(&mut client, 1).await;

    assert_local_recall(&mut client, CUE, None, ack.memory_id).await;
    assert_local_recall(
        &mut client,
        CHECKED_CUE,
        Some(WantWire::Checked),
        ack.memory_id,
    )
    .await;
    assert!(
        endpoint.embedded().is_empty(),
        "nothing reached the endpoint"
    );

    gate.settle(verified()).expect("pending → verified");
    client.wait_embedded(SPACE, SUBJECT).await;
    assert!(endpoint.calls_matching(|text| text == TEXT) >= 1);

    drop(client);
    server.stop().await;
}

/// An endpoint serving another vector space leaves write embedding queued
/// while the local read lanes continue to answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_recall_gate_mismatch_preserves_local_reads_and_queued_writes() {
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

    assert_local_recall(&mut client, CUE, None, ack.memory_id).await;
    assert_local_recall(
        &mut client,
        CHECKED_CUE,
        Some(WantWire::Checked),
        ack.memory_id,
    )
    .await;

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
