#![allow(dead_code)]

use std::path::Path;

use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
use brain_core::time::{TimePoint, TimePrecision};
use brain_metadata::tables::memory::{MemoryVersion, MEMORIES_TABLE};
use brain_metadata::{RecordStamp, RowScope, VersionRead, VersionWriter};
use brain_protocol::{EncodeRequest, MemoryResult, RecallRequest, RequestBody, ResponseBody};
use redb::ReadableTable;

use crate::support_derived::{active_records, Client, Space};
use crate::support_harness::{self, Server};

pub const SPACE: Space = Space::new("tenant_exchange", "dialogue");
pub const SUBJECT: &str = "reader";
pub const SESSION: u64 = 42;

pub async fn connect(server: &Server) -> Client {
    Client::connect(server, &[SPACE.namespace]).await
}

pub async fn boot(data: &Path) -> (Server, Client) {
    let server = support_harness::start_with_real_keystore_drain_disabled(data).await;
    let client = connect(&server).await;
    (server, client)
}

pub async fn encode(
    client: &mut Client,
    space: Space,
    subject: &str,
    session_id: u64,
    text: &str,
    said_at_nanos: Option<u64>,
) -> u128 {
    let source_context = said_at_nanos.map(|nanos| {
        let context = SourceContext::new(
            SourceContextParts {
                created_at: Some(
                    CreatedAt::new(
                        TimePoint::Instant(i128::from(nanos)),
                        TimePrecision::Nanos,
                        None,
                    )
                    .unwrap(),
                ),
                creator: None,
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: None,
                region: None,
                segments: Vec::new(),
            },
            text,
        )
        .unwrap();
        (&context).into()
    });
    let (_, response) = client
        .call(RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id,
            txn_id: None,
            source_context,
            act_as: space.act_as(subject),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: true,
        }))
        .await;
    let ResponseBody::Encode(response) = response else {
        panic!("ENCODE failed: {response:?}");
    };
    response.memory_id
}

pub async fn turn(client: &mut Client, text: &str) -> u128 {
    encode(client, SPACE, SUBJECT, SESSION, text, None).await
}

pub fn request(cue: &str, max_results: u32) -> RecallRequest {
    RecallRequest {
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results,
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
        trace: false,
        act_as: SPACE.act_as(SUBJECT),
        scope: Default::default(),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

pub async fn recall(client: &mut Client, request: RecallRequest) -> Vec<MemoryResult> {
    let (_, response) = client.call(RequestBody::Recall(request)).await;
    let ResponseBody::Recall(response) = response else {
        panic!("RECALL failed: {response:?}");
    };
    assert!(response.is_final);
    response.memories
}

pub fn hit(hits: &[MemoryResult], id: u128) -> &MemoryResult {
    hits.iter()
        .find(|hit| hit.memory_id == id)
        .expect("ranked source")
}

pub fn exchange(hit: &MemoryResult, expected: &[u128]) {
    let ids: Vec<_> = hit.exchange.iter().map(|member| member.memory_id).collect();
    assert_eq!(ids, expected);
    for member in &hit.exchange {
        assert_eq!(member.matched, member.memory_id == hit.memory_id);
    }
}

pub fn clear_exchange_links(data: &Path) {
    let (_, records) = active_records(data, SPACE, None);
    let db = brain_metadata::MetadataDb::open(records).expect("open stopped generation");
    let (scope, baseline) = {
        let read = db.read_txn().expect("read fixture publication");
        let rows = read.open_table(MEMORIES_TABLE).expect("open memories");
        let (_, first) = rows.first().unwrap().expect("encoded fixture memories");
        let first = first.value();
        let scope = RowScope::new(first.namespace(), first.space_id());
        let record = VersionRead::open(&read, scope, None)
            .unwrap()
            .record()
            .expect("fixture publication");
        let (lsn, ordinal) = record.wal_order();
        (
            scope,
            RecordStamp::new(record.recorded_at(), lsn, ordinal + 1),
        )
    };
    let txn = db.write_txn().expect("begin fixture write");
    {
        let mut table = txn.open_table(MEMORIES_TABLE).expect("open memories");
        let linked: Vec<_> = table
            .iter()
            .expect("read memories")
            .map(|entry| entry.expect("read memory"))
            .filter_map(|(id, row)| {
                let mut row = row.value();
                row.exchange()?;
                row.set_exchange(None);
                Some((id.value(), row))
            })
            .collect();
        let mut versions = VersionWriter::open(&txn, scope).expect("open fixture versions");
        for (id, row) in linked {
            table.insert(id, &row).expect("clear fixture exchange link");
            MemoryVersion::publish(&mut versions, baseline, &row)
                .expect("publish fixture baseline row");
        }
    }
    txn.commit().expect("commit fixture baseline");
}
