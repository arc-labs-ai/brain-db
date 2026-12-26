#![cfg(target_os = "linux")]

//! A recall inside a transaction sees the transaction's own buffered writes.
//! Once the space's text index covers every committed write, the memory-text
//! lane may take the index's hits as its whole answer, but only for a recall
//! with no transaction overlay: a buffered ENCODE is in no text index, so a
//! recall inside the transaction still counts its matches through the
//! postings overlay.

mod support_derived;
mod support_harness;

use std::time::Duration;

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
/// How long the space's text index may take to cover the writes in a debug
/// build.
const COVERED_WITHIN: Duration = Duration::from_secs(120);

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

/// A `name=value` counter of the lane's status detail.
fn counter(lane: &RecallTraceRetriever, name: &str) -> Option<String> {
    lane.status_detail
        .split([' ', '|'])
        .find_map(|field| field.strip_prefix(name)?.strip_prefix('='))
        .map(str::to_owned)
}

fn count(lane: &RecallTraceRetriever, name: &str) -> u64 {
    counter(lane, name)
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
async fn a_recall_in_a_transaction_over_a_covered_snapshot_matches_its_buffered_encode() {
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

    tokio::time::timeout(COVERED_WITHIN, async {
        loop {
            let lane = lane_of(&mut client, None).await;
            if counter(&lane, "source").as_deref() == Some("partitioned")
                && lane.candidate_count as usize == MATCHING
                && count(&lane, "posting_entries") == 0
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .expect("the text index covers every committed write");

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
