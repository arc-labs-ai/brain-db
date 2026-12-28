#![cfg(target_os = "linux")]

//! A space holding more memories than the memory-vector lane once scanned
//! (4,096 rows, above which every RECALL was refused) answers every recall.
//! While its exact scan fits the request's deadline share the scan answers;
//! a recall whose scan does not fit is served within its share and asks for
//! the generation's ANN index, which the shard builds in the background.
//! Recalls after the build probe the index, a memory forgotten after the
//! build never comes back from it, and the index's bytes show in the shard's
//! metrics.

mod support_derived;
mod support_harness;

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::VECTOR_DIM;
use brain_embed::Dispatcher;
use brain_protocol::ops::memory::{
    MemoryListStateWire, RecallDegradedWire, RecallResponseFrame, RecallTraceReadStrategy,
};
use brain_protocol::{
    EncodeRequest, ErrorCodeWire, ExtractionMode, QueryExplainRequest, QueryRequest, RecallRequest,
    RequestBody, ResponseBody, RetrieverSelectionWire,
};
use brain_server::config;
use support_derived::{Client, Space};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const SPACE: Space = Space::new("tenant_recall_scale", "archive");
const SUBJECT: &str = "archivist";
/// The row count above which the memory-vector lane refused a RECALL before
/// its access path was planned from the deadline.
const OLD_SCAN_CAP: usize = 4096;
/// The memories written: one past the old cap, plus the one the cue names.
const FILLER: usize = OLD_SCAN_CAP + 1;
const TARGET: &str = "the lighthouse keeper logs every storm";
const CUE: &str = "lighthouse keeper";
/// The word shared by the target and the cue: both embed as one vector.
const KEYWORD: &str = "lighthouse";
/// How long the background work of a few thousand writes and one index
/// build may take in a debug build.
const SETTLE: Duration = Duration::from_secs(900);

/// A deterministic embedder whose vectors are dense and distinct: each text
/// embeds as a unit vector drawn from a hash of its seed, the shared keyword
/// when the text names it, else the whole text. Distinct seeds give nearly
/// orthogonal vectors, so the nearest neighbour of the cue is the target
/// alone.
struct SeededDispatcher;

impl SeededDispatcher {
    fn vector_of(text: &str) -> [f32; VECTOR_DIM] {
        let lower = text.to_lowercase();
        let seed = if lower.contains(KEYWORD) {
            KEYWORD
        } else {
            &lower
        };
        let mut state = seed.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
        let mut vector = [0.0f32; VECTOR_DIM];
        for value in &mut vector {
            // splitmix64
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            *value = (z >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        }
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        for value in &mut vector {
            *value /= norm;
        }
        vector
    }
}

impl Dispatcher for SeededDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok(Self::vector_of(text)) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(texts.iter().map(|text| Self::vector_of(text)).collect()) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn cached_query(&self, text: &str) -> Option<[f32; VECTOR_DIM]> {
        Some(Self::vector_of(text))
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0x5c; 16]
    }
}

#[tokio::test]
async fn local_recall_scan_fixture_preserves_the_exact_cue_vector() {
    let dispatcher = SeededDispatcher;
    let cue = dispatcher.embed_query(CUE).await.unwrap();
    assert_eq!(dispatcher.cached_query(CUE), Some(cue));
    assert_eq!(dispatcher.embed(TARGET).await.unwrap(), cue);
    assert_ne!(dispatcher.embed("filler row").await.unwrap(), cue);
}

fn recall(cue: &str) -> RequestBody {
    recall_in(cue, MemoryListStateWire::Current)
}

fn recall_in(cue: &str, state: MemoryListStateWire) -> RequestBody {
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
        state,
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

fn explain(cue: &str) -> RequestBody {
    RequestBody::QueryExplain(QueryExplainRequest {
        query: QueryRequest {
            text: cue.into(),
            entity_anchor: None,
            kind_filter: Vec::new(),
            predicate_filter: Vec::new(),
            session_filter: None,
            time_filter: None,
            as_of_record_time_unix_nanos: None,
            confidence_min: None,
            include_tombstoned: false,
            include_superseded: false,
            limit: 10,
            retrievers: RetrieverSelectionWire::Auto,
            fusion_config: None,
        },
        act_as: SPACE.act_as(SUBJECT),
    })
}

async fn encode(client: &mut Client, text: String) -> u128 {
    let request = RequestBody::Encode(EncodeRequest {
        text,
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: SPACE.act_as(SUBJECT),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    });
    match client.call_admitted(request).await {
        (_, ResponseBody::Encode(response)) => response.memory_id,
        (opcode, body) => panic!("ENCODE failed: opcode={opcode:#06x} {body:?}"),
    }
}

/// A recall's answer; a refusal for the space's size fails the test.
fn answered(body: ResponseBody) -> RecallResponseFrame {
    match body {
        ResponseBody::Recall(frame) => frame,
        ResponseBody::Error(error) => panic!("RECALL refused: {error:?}"),
        other => panic!("RECALL answered {other:?}"),
    }
}

/// The path the plan chose for the memory-vector lane, from the explain's
/// `Access strategy=Vector path=<name>` line.
fn planned_path(plan: &str) -> &str {
    plan.lines()
        .find_map(|line| line.trim().strip_prefix("Access strategy=Vector path="))
        .and_then(|rest| rest.split_whitespace().next())
        .unwrap_or_else(|| panic!("no vector access line in\n{plan}"))
}

/// Whether a short-deadline request ran out of time; any other refusal
/// fails the test.
fn timed_out(body: &ResponseBody) -> bool {
    match body {
        ResponseBody::Error(error) => {
            assert!(
                matches!(
                    error.code,
                    ErrorCodeWire::QueryTimeout | ErrorCodeWire::Cancelled
                ),
                "refused for a reason other than its deadline: {error:?}"
            );
            true
        }
        _ => false,
    }
}

/// Whether a request ran out of time before its plan executed.
fn timed_out_before_execution(body: &ResponseBody) -> bool {
    matches!(
        body,
        ResponseBody::Error(error)
            if error.code == ErrorCodeWire::QueryTimeout
                && !error.message.ends_with("during execute")
    )
}

/// Whether the recall's semantic lane probed the space's index.
fn probed(frame: &RecallResponseFrame) -> bool {
    frame
        .trace
        .as_ref()
        .expect("a traced recall")
        .space_reads
        .iter()
        .any(|read| read.strategy == RecallTraceReadStrategy::ResidentHnsw)
}

/// The `memory_ann` footprint of shard 0 on the admin scrape.
async fn memory_ann_bytes(server: &support_harness::Server) -> u64 {
    let mut stream = tokio::net::TcpStream::connect(server.admin_addr)
        .await
        .expect("connect admin");
    stream
        .write_all(b"GET /metrics HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n")
        .await
        .expect("send scrape");
    let mut body = String::new();
    stream.read_to_string(&mut body).await.expect("read scrape");
    let series = "brain_space_footprint_bytes{shard=\"0\",structure=\"memory_ann\"} ";
    body.lines()
        .find_map(|line| line.strip_prefix(series))
        .unwrap_or_else(|| panic!("no {series} series"))
        .trim()
        .parse()
        .expect("byte count")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_past_the_old_scan_cap_answers_recalls_by_scan_and_then_by_its_index() {
    // Size the process from the machine, as a server boot does: the shard's
    // index budget is its share of the machine's memory.
    brain_core::bounds::install(brain_core::bounds::resolve(
        &brain_server::machine::probe(
            brain_server::machine::available_memory_bytes(),
            brain_server::machine::fd_soft_limit(),
            None,
            1,
        ),
        &brain_core::bounds::Overrides::default(),
    ));
    let data = tempfile::tempdir().expect("isolated storage");
    let server = support_harness::start_with_real_keystore_with_dispatcher(
        data.path(),
        Arc::new(SeededDispatcher),
    )
    .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;

    let target = encode(&mut client, TARGET.into()).await;
    // One writer per core: the filler is written faster than by one
    // connection while the space's lane still orders every write.
    let writers_count = std::thread::available_parallelism().map_or(1, |cores| cores.get());
    let mut writers = Vec::with_capacity(writers_count);
    for writer in 0..writers_count {
        let mut client = Client::connect(&server, &[SPACE.namespace]).await;
        writers.push(tokio::spawn(async move {
            for index in (writer..FILLER).step_by(writers_count) {
                encode(
                    &mut client,
                    format!("ledger entry {index}: crate {index} cleared customs"),
                )
                .await;
            }
        }));
    }
    for writer in writers {
        writer.await.expect("filler writer");
    }
    tokio::time::timeout(SETTLE, async {
        while client.space_status(SPACE, SUBJECT).await.embedding_pending != 0 {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    })
    .await
    .expect("every memory is embedded");

    // A recall under the default deadline scans every row and answers.
    let started = Instant::now();
    let (_, body) = client.call(recall(CUE)).await;
    let scanned = started.elapsed();
    let frame = answered(body);
    assert_eq!(
        frame.memories.first().map(|memory| memory.memory_id),
        Some(target),
        "the scan ranks the cue's memory first"
    );

    // A deadline too short for the scan: the plan serves the lane within
    // its share and asks for the index, which builds in the background.
    let mut timeout_ms = u32::try_from(scanned.as_millis())
        .unwrap_or(u32::MAX)
        .max(1);
    let until = Instant::now() + SETTLE;
    let mut bounded_recalls = 0_u32;
    let mut partial_answers = 0_u32;
    loop {
        assert!(Instant::now() < until, "the index never became ready");
        let within = NonZeroU32::new(timeout_ms).expect("positive timeout");
        let (_, body) = client.call_within(explain(CUE), within).await;
        if timed_out(&body) {
            timeout_ms = timeout_ms.saturating_mul(2);
            continue;
        }
        let ResponseBody::QueryExplain(plan) = body else {
            panic!("QUERY_EXPLAIN answered {body:?}");
        };
        match planned_path(&plan.plan_text) {
            "exact" => timeout_ms = (timeout_ms / 2).max(1),
            "exact-bounded" => {
                // The scan stops at the end of its share, before the deadline, and the
                // recall answers with what it scored.
                let (_, body) = client.call_within(recall(CUE), within).await;
                // A deadline too short for the cue's embedding ends the request before
                // any lane runs; once the lanes run, the scan's share ends first. The
                // first bounded recall must answer; later ones run beside the index build,
                // whose steps hold the generation's segment handles and may delay the rest
                // of a recall past its deadline.
                if timed_out_before_execution(&body) {
                    timeout_ms = timeout_ms.saturating_mul(2);
                    continue;
                }
                bounded_recalls += 1;
                if bounded_recalls > 1 && timed_out(&body) {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    continue;
                }
                let frame = answered(body);
                let read = frame
                    .trace
                    .as_ref()
                    .expect("a traced recall")
                    .space_reads
                    .iter()
                    .find(|read| read.planned.is_some())
                    .expect("the semantic lane's read");
                let rows = read.planned.as_ref().and_then(|plan| plan.rows);
                if read.rows_visited < rows {
                    partial_answers += 1;
                    assert_eq!(
                        frame.degraded,
                        Some(RecallDegradedWire::SemanticPartial),
                        "a scan stopped at its share answers partially"
                    );
                } else {
                    assert_ne!(
                        frame.degraded,
                        Some(RecallDegradedWire::SemanticApproximate),
                        "a scan is not marked approximate"
                    );
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            "ann" => break,
            other => panic!("unknown vector path {other}"),
        }
    }
    assert!(
        partial_answers > 0,
        "a recall past its scan share answered partially ({bounded_recalls} bounded recalls)"
    );

    // The index answers a later recall: the cue's memory comes back from a
    // probe, re-scored exactly, and the answer says the lane was approximate.
    assert!(
        memory_ann_bytes(&server).await > 0,
        "the built index's bytes show in the shard's footprint"
    );
    let within = NonZeroU32::new(timeout_ms).expect("positive timeout");
    // Slot binding that overruns its share of the deadline marks the answer
    // SlotsPartial, which outranks SemanticApproximate on the wire's single
    // marker (`SemanticPartial` > `SlotsPartial` > `SemanticApproximate`), so
    // such an answer cannot show the lane's own marker: the recall is asked
    // again, like one that timed out.
    let mut slots_partial_answers = 0_u32;
    let frame = loop {
        assert!(
            Instant::now() < until,
            "no recall was served by the index ({slots_partial_answers} answers marked SlotsPartial)"
        );
        let (_, body) = client.call_within(recall(CUE), within).await;
        if timed_out(&body) {
            continue;
        }
        let frame = answered(body);
        if frame.degraded == Some(RecallDegradedWire::SlotsPartial) {
            slots_partial_answers += 1;
            continue;
        }
        break frame;
    };
    assert!(probed(&frame), "the semantic lane probed the index");
    assert!(
        matches!(
            frame.degraded,
            Some(RecallDegradedWire::SemanticApproximate | RecallDegradedWire::SemanticPartial)
        ),
        "an index answer is marked approximate, or partial past its share; marked {:?}",
        frame.degraded
    );
    assert!(
        frame
            .memories
            .iter()
            .any(|memory| memory.memory_id == target),
        "the probe finds the cue's memory"
    );

    // A memory forgotten after the build never comes back, from the index
    // or from a scan.
    client.forget(SPACE, SUBJECT, target).await;
    let frame = loop {
        assert!(
            Instant::now() < until,
            "no recall answered after the forget"
        );
        let (_, body) = client.call_within(recall(CUE), within).await;
        if timed_out(&body) {
            continue;
        }
        break answered(body);
    };
    assert!(
        probed(&frame),
        "the recall after the forget probed the index"
    );
    assert!(
        frame
            .memories
            .iter()
            .all(|memory| memory.memory_id != target),
        "a forgotten memory is never returned by the index"
    );
    let (_, body) = client.call(recall(CUE)).await;
    assert!(
        answered(body)
            .memories
            .iter()
            .all(|memory| memory.memory_id != target),
        "a forgotten memory is never returned by a scan"
    );

    // A recall of forgotten memories reads rows the index does not hold: it scans, and
    // finds the memory forgotten after the build.
    let (_, body) = client
        .call(recall_in(CUE, MemoryListStateWire::Forgotten))
        .await;
    let frame = answered(body);
    assert!(
        !probed(&frame),
        "a forgotten-state recall never probes the index"
    );
    assert!(
        frame
            .memories
            .iter()
            .any(|memory| memory.memory_id == target),
        "a forgotten-state recall finds the memory forgotten after the build"
    );

    drop(client);
    server.stop().await;
}
