#![cfg(target_os = "linux")]

//! The memory-text lane reads a memory's row once per recall. While the
//! space's text index has not covered every write, a postings traversal
//! checks the index and reads only the rows of the writes it has not covered.
//! Once the index covers every write in the recall's snapshot, its hits are
//! the lane's matches: the lane walks no posting and reads no row beyond the
//! hits it hands on.

mod support_derived;
mod support_harness;

use std::time::Duration;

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
/// How long the space's text index may take to cover the writes in a debug
/// build.
const COVERED_WITHIN: Duration = Duration::from_secs(120);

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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recall_over_a_covered_snapshot_walks_no_posting_and_reads_no_row_it_answered() {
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

    let covered = tokio::time::timeout(COVERED_WITHIN, async {
        loop {
            let frame = match client.call(recall(CUE)).await {
                (_, ResponseBody::Recall(frame)) => frame,
                (opcode, other) => panic!("RECALL failed: opcode={opcode:#06x} {other:?}"),
            };
            let lane = lexical_lane(&frame).clone();
            let partitioned = counter(&lane, "source").as_deref() == Some("partitioned");
            if partitioned
                && lane.candidate_count as usize == MATCHING
                && count(&lane, "predicate_evaluations") == 0
                && count(&lane, "posting_entries") == 0
            {
                return lane;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .expect("once the text index covers every write, a recall walks no posting");
    assert_eq!(
        count(&covered, "source_rows"),
        0,
        "no traversal reads a row: {:?}",
        covered.status_detail
    );
}
