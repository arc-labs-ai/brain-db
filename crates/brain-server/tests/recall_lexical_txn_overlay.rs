#![cfg(target_os = "linux")]

//! A recall inside a transaction sees the transaction's own buffered writes:
//! the memory-text lane ranks the committed snapshot's matches together with
//! the transaction's buffered ENCODE, while a recall outside the transaction
//! ranks the committed matches alone.

mod support_derived;
mod support_harness;

use brain_protocol::ops::memory::{
    MemoryListStateWire, RecallResponseFrame, RecallTraceLane, RecallTraceRetriever,
};
use brain_protocol::{
    EncodeRequest, ExtractionMode, RecallRequest, RequestBody, ResponseBody, TxnAbortRequest,
    TxnBeginRequest, WaitMode,
};
use brain_server::config;
use support_derived::{Client, Space};

const SPACE: Space = Space::new("tenant_lexical_txn", "harbor");
const SUBJECT: &str = "harbormaster";
/// Memories holding the cue's term: fewer than half the space, so the term
/// tells memories apart and the lane matches on it.
const MATCHING: usize = 48;
/// Memories without the cue's term.
const OTHERS: usize = 3 * MATCHING;
const CUE: &str = "lantern";

fn recall(cue: &str, txn_id: Option<[u8; 16]>) -> RequestBody {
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
        state: MemoryListStateWire::Current,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        txn_id,
        act_as: SPACE.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    })
}

/// The memory-text lane's trace entry.
fn lexical_lane(frame: &RecallResponseFrame) -> &RecallTraceRetriever {
    frame
        .trace
        .as_ref()
        .expect("a traced recall")
        .retrievers
        .iter()
        .find(|lane| lane.lane == RecallTraceLane::MemoryLexical)
        .expect("a memory-text lane")
}

/// A `name=value` count of the lane's status detail.
fn count(lane: &RecallTraceRetriever, name: &str) -> u64 {
    lane.status_detail
        .split([' ', '|'])
        .find_map(|field| field.strip_prefix(name)?.strip_prefix('='))
        .unwrap_or_else(|| panic!("no {name} in {:?}", lane.status_detail))
        .parse()
        .expect("a count")
}

/// The memory-text lane of one recall, failing the test on any other reply.
async fn lane_of(client: &mut Client, txn_id: Option<[u8; 16]>) -> RecallTraceRetriever {
    match client.call(recall(CUE, txn_id)).await {
        (_, ResponseBody::Recall(frame)) => lexical_lane(&frame).clone(),
        (opcode, other) => panic!("RECALL failed: opcode={opcode:#06x} {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recall_in_a_transaction_matches_its_buffered_encode_and_a_recall_outside_does_not() {
    let data = tempfile::tempdir().expect("isolated storage");
    let server = support_harness::start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;
    for index in 0..MATCHING + OTHERS {
        let text = if index < MATCHING {
            format!("berth {index}: the {CUE} on pier {index} was relit")
        } else {
            format!("berth {index}: crate {index} cleared customs")
        };
        client.encode(SPACE, SUBJECT, &text).await;
    }
    client.wait_settled(SPACE, SUBJECT).await;

    let committed = lane_of(&mut client, None).await;
    assert_eq!(
        committed.candidate_count as usize, MATCHING,
        "the lane ranks every committed match: {:?}",
        committed.status_detail
    );
    assert_eq!(
        count(&committed, "posting_entries"),
        MATCHING as u64,
        "the committed matches come from the snapshot's postings: {:?}",
        committed.status_detail
    );

    let txn_id = *uuid::Uuid::now_v7().as_bytes();
    let (_, begun) = client
        .call(RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 60,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(matches!(begun, ResponseBody::TxnBegin(_)), "{begun:?}");
    let (_, buffered) = client
        .call(RequestBody::Encode(EncodeRequest {
            text: format!("the {CUE} in the vault was buffered"),
            session_id: 0,
            txn_id: Some(txn_id),
            source_context: None,
            act_as: SPACE.act_as(SUBJECT),
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }))
        .await;
    assert!(matches!(buffered, ResponseBody::Encode(_)), "{buffered:?}");

    let inside = lane_of(&mut client, Some(txn_id)).await;
    assert_eq!(
        inside.candidate_count as usize,
        MATCHING + 1,
        "the buffered ENCODE matches inside its transaction: {:?}",
        inside.status_detail
    );
    let outside = lane_of(&mut client, None).await;
    assert_eq!(
        outside.candidate_count as usize, MATCHING,
        "outside the transaction the buffered ENCODE is unseen: {:?}",
        outside.status_detail
    );
    let (_, aborted) = client
        .call(RequestBody::TxnAbort(TxnAbortRequest {
            txn_id,
            act_as: None,
        }))
        .await;
    assert!(matches!(aborted, ResponseBody::TxnAbort(_)), "{aborted:?}");
}
