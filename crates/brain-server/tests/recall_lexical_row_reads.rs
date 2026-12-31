#![cfg(target_os = "linux")]

//! The memory-text lane's work is proportional to the cue terms' postings,
//! not to the space: it walks each posting of the cue's terms once, reads the
//! row of each memory a posting names once, and reads no row of a memory
//! without a cue term. With no transaction overlay it reads no pending row.

mod support_derived;
mod support_harness;

use brain_protocol::ops::memory::{
    MemoryListStateWire, RecallResponseFrame, RecallTraceLane, RecallTraceRetriever,
};
use brain_protocol::{ExtractionMode, RecallRequest, RequestBody, ResponseBody};
use brain_server::config;
use support_derived::{Client, Space};

const SPACE: Space = Space::new("tenant_lexical_rows", "harbor");
const SUBJECT: &str = "harbormaster";
/// Memories holding the cue's term: fewer than half the space, so the term
/// tells memories apart and the lane matches on it.
const MATCHING: usize = 48;
/// Memories without the cue's term.
const OTHERS: usize = 3 * MATCHING;
const CUE: &str = "lantern";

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
        state: MemoryListStateWire::Current,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        txn_id: None,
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recall_walks_only_the_cue_terms_postings_and_reads_only_the_rows_they_name() {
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

    let frame = match client.call(recall(CUE)).await {
        (_, ResponseBody::Recall(frame)) => frame,
        (opcode, other) => panic!("RECALL failed: opcode={opcode:#06x} {other:?}"),
    };
    let lane = lexical_lane(&frame);
    assert_eq!(
        lane.candidate_count as usize, MATCHING,
        "the lane ranks every matching memory: {:?}",
        lane.status_detail
    );
    assert_eq!(
        count(lane, "posting_entries"),
        MATCHING as u64,
        "the lane walks each posting of the cue's term once, none other: {:?}",
        lane.status_detail
    );
    assert_eq!(
        count(lane, "predicate_evaluations"),
        MATCHING as u64,
        "the lane reads each matching row once and no row of the {OTHERS} others: {:?}",
        lane.status_detail
    );
    assert_eq!(
        count(lane, "source_rows"),
        0,
        "a recall outside a transaction reads no pending row: {:?}",
        lane.status_detail
    );
}
