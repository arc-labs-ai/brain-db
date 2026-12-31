#![cfg(target_os = "linux")]

//! The memory-text lane ranks the matches of the recall's own snapshot. A
//! match the recall may not read (here: a memory of another speaker than the
//! one the request names) is rejected before it is admitted, so it never
//! counts toward the lane's depth: the lane hands on every eligible match up
//! to its depth, however many ineligible matches outscore them, as soon as
//! the writes have settled.

mod support_derived;
mod support_harness;

use brain_protocol::ops::memory::{
    MemoryListStateWire, RecallResponseFrame, RecallTraceLane, RecallTraceRetriever,
};
use brain_protocol::{EncodeRequest, ExtractionMode, RecallRequest, RequestBody, ResponseBody};
use brain_server::config;
use support_derived::{Client, Space};

const SPACE: Space = Space::new("tenant_lexical_depth", "lighthouse");
const SUBJECT: &str = "keeper";
const CUE: &str = "lantern";
/// The speaker the recall names: only their memories are eligible.
const NAMED: &str = "marek";
/// Another speaker: their memories match the cue but are never eligible.
const OTHER: &str = "ines";
/// The lane's depth: the deepest lexical rank it hands fusion, one recall's
/// most results.
const DEPTH: usize = brain_planner::query::MAX_RECALL_RESULTS as usize;
/// Ineligible memories outranking every eligible one: a full depth of them, so
/// the index's first `DEPTH` hits hold no eligible memory at all.
const OUTRANKING: usize = DEPTH;
/// Eligible memories: fewer than the depth, so the lane hands on all of them.
const ELIGIBLE: usize = 24;
/// The answers asked for: fewer than the eligible memories, so a full answer
/// is all eligible.
const ANSWERS: usize = 10;

async fn encode_said_by(client: &mut Client, speaker: &str, text: &str) {
    let (_, body) = client
        .call(RequestBody::Encode(EncodeRequest {
            source_context: Some(support_harness::creator_context(speaker, text)),
            text: text.into(),
            session_id: 0,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: true,
        }))
        .await;
    let ResponseBody::Encode(_) = body else {
        panic!("ENCODE failed: {body:?}");
    };
}

fn recall_said_by(speaker: &str) -> RequestBody {
    RequestBody::Recall(RecallRequest {
        scope: Default::default(),
        trace: true,
        cue_text: CUE.into(),
        subject_name: String::new(),
        max_results: ANSWERS as u32,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: Some(speaker.into()),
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
async fn a_recall_hands_on_every_eligible_match_ranked_below_a_full_depth_of_ineligible_matches() {
    let data = tempfile::tempdir().expect("isolated storage");
    let server = support_harness::start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;
    // BM25: a short memory holding the term twice outscores a longer one
    // holding it once, so every ineligible memory ranks above every eligible
    // one.
    for index in 0..OUTRANKING {
        encode_said_by(&mut client, OTHER, &format!("{CUE} {CUE} {index}")).await;
    }
    for index in 0..ELIGIBLE {
        let text = format!(
            "berth {index}: the harbour pilot saw the {CUE} on pier {index} relit after the storm"
        );
        encode_said_by(&mut client, NAMED, &text).await;
    }
    client.wait_settled(SPACE, SUBJECT).await;

    let frame = match client.call(recall_said_by(NAMED)).await {
        (_, ResponseBody::Recall(frame)) => frame,
        (opcode, other) => panic!("RECALL failed: opcode={opcode:#06x} {other:?}"),
    };
    let lane = lexical_lane(&frame);
    assert_eq!(
        count(lane, "predicate_rejections"),
        OUTRANKING as u64,
        "every ineligible match is read and rejected: {:?}",
        lane.status_detail
    );
    assert_eq!(
        lane.candidate_count as usize,
        ELIGIBLE.min(DEPTH),
        "the lane hands on every eligible match below {OUTRANKING} ineligible matches: {:?}",
        lane.status_detail
    );
    assert_eq!(frame.memories.len(), ANSWERS, "the recall answers in full");
    assert!(
        frame
            .memories
            .iter()
            .all(|memory| memory.speaker.as_deref() == Some(NAMED)),
        "every answer is the named speaker's: {:?}",
        frame
            .memories
            .iter()
            .map(|memory| memory.speaker.as_deref())
            .collect::<Vec<_>>()
    );
}
