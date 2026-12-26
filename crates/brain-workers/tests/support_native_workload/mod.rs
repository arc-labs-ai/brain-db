use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::{RecallRequest, RecallResponseFrame};

use crate::support_derived::{Client, Space};

pub const SUBJECT: &str = "reader";

pub async fn recall(client: &mut Client, space: Space, cue: &str) -> RecallResponseFrame {
    let request = RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 5,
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
        txn_id: None,
        act_as: space.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    match client.call(RequestBody::Recall(request)).await {
        (_, ResponseBody::Recall(response)) => response,
        (opcode, body) => panic!("RECALL in {space:?} failed: opcode={opcode:#06x} {body:?}"),
    }
}
