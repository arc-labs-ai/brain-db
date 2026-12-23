#![cfg(target_os = "linux")]

mod receipt_support;
mod support_harness;

use brain_server::config;

use brain_protocol::envelope::request::{EncodeRequest, RecallRequest, RequestBody};
use brain_protocol::envelope::response::{EncodeResponse, ResponseBody};
use brain_protocol::envelope::RequestEnvelope;
use brain_protocol::receipt::ReceiptOutcome;
use brain_protocol::{
    ErrorCodeWire, ExtractionMode, Opcode, SchemaScope, SchemaUploadRequest, SpaceCreateRequest,
    SpaceStatusRequest, StageKind, WaitMode,
};

use receipt_support::{call, connect, create_space, raw_call};
use tracing::Instrument;

const TEXT: &str = "receipt evidence about meeting preferences";

fn encode(text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: false,
    })
}

#[tokio::test]
async fn every_response_carries_server_request_id_and_receipt() {
    let dir = tempfile::tempdir().expect("data dir");
    let server = support_harness::start_with_real_keystore(dir.path()).await;
    let mut client = connect(&server).await;
    create_space(&mut client).await;
    let (success, body) = call(&mut client, 3, encode(TEXT), RequestEnvelope::default()).await;
    assert!(matches!(body, ResponseBody::Encode(_)));
    assert_ne!(success.server_request_id.0, 0);
    assert_eq!(success.server_request_id, success.receipt.server_request_id);
    assert_eq!(success.receipt.outcome, ReceiptOutcome::Ok);

    let (refusal, body) = call(&mut client, 5, encode(""), RequestEnvelope::default()).await;
    let ResponseBody::Error(error) = body else {
        panic!("expected ENCODE refusal: {body:?}")
    };
    assert_ne!(refusal.server_request_id, success.server_request_id);
    assert_eq!(refusal.server_request_id, refusal.receipt.server_request_id);
    assert_eq!(
        refusal.receipt.outcome,
        ReceiptOutcome::Refused {
            code: error.code as u16
        }
    );

    let (failure, body) = raw_call(&mut client, 7, Opcode::EncodeReq, vec![0xff]).await;
    assert!(
        matches!(body, ResponseBody::Error(error) if error.code == ErrorCodeWire::MalformedPayload)
    );
    assert_ne!(failure.server_request_id, refusal.server_request_id);
    assert_eq!(failure.server_request_id, failure.receipt.server_request_id);
    assert_eq!(
        failure.receipt.outcome,
        ReceiptOutcome::Failed {
            code: ErrorCodeWire::MalformedPayload as u16
        }
    );
    server.stop().await;
}

#[tokio::test]
async fn receipt_counts_are_exact() {
    let dir = tempfile::tempdir().expect("data dir");
    let server = support_harness::start_with_real_keystore(dir.path()).await;
    let mut client = connect(&server).await;
    create_space(&mut client).await;

    let (schema, body) = call(
        &mut client,
        3,
        RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: "namespace test\ndefine entity_type ReceiptEvidence {}\n".into(),
            dry_run: false,
            act_as: None,
            scope: SchemaScope::Space,
        }),
        RequestEnvelope::default(),
    )
    .await;
    assert!(matches!(body, ResponseBody::SchemaUpload(response) if response.schema_version == 1));
    assert_eq!(schema.receipt.schema_version, Some(1));

    let (written, body) = call(&mut client, 5, encode(TEXT), RequestEnvelope::default()).await;
    assert!(matches!(body, ResponseBody::Encode(response) if !response.was_deduplicated));
    assert_eq!(written.receipt.memories_written, Some(1));
    assert_eq!(written.receipt.schema_version, Some(1));
    assert_eq!(written.receipt.memories_read, None);
    assert_eq!(written.receipt.embed_tokens, None);

    let (dedup, body) = call(&mut client, 7, encode(TEXT), RequestEnvelope::default()).await;
    assert!(matches!(body, ResponseBody::Encode(response) if response.was_deduplicated));
    assert_eq!(dedup.receipt.memories_written, Some(0));

    let (read, body) = call(
        &mut client,
        9,
        RequestBody::Recall(RecallRequest {
            scope: Default::default(),
            trace: false,
            cue_text: TEXT.into(),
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
            include_text: true,
            txn_id: None,
            act_as: None,
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        }),
        RequestEnvelope::default(),
    )
    .await;
    assert!(
        matches!(body, ResponseBody::Recall(response) if response.memories.len() == 1 && response.memories[0].text == TEXT)
    );
    assert_eq!(read.receipt.memories_read, Some(1));
    assert_eq!(read.receipt.memories_written, None);
    server.stop().await;
}

#[tokio::test]
async fn replay_receipt_points_to_original() {
    let dir = tempfile::tempdir().expect("data dir");
    let server = support_harness::start_with_real_keystore(dir.path()).await;
    let mut client = connect(&server).await;
    create_space(&mut client).await;
    let metadata = RequestEnvelope {
        idempotency_key: Some([7; 16]),
        ..RequestEnvelope::default()
    };
    let (original, body) = call(&mut client, 3, encode(TEXT), metadata.clone()).await;
    let (replay, replayed_body) = call(&mut client, 5, encode(TEXT), metadata.clone()).await;
    let (ResponseBody::Encode(body), ResponseBody::Encode(replayed_body)) = (body, replayed_body)
    else {
        panic!("original and replay must both answer ENCODE");
    };
    assert_eq!(durable_facts(&replayed_body), durable_facts(&body));
    assert!(replayed_body
        .pending_stages
        .iter()
        .all(|stage| body.pending_stages.contains(stage)));
    assert_ne!(original.server_request_id, replay.server_request_id);
    assert!(!original.receipt.replayed);
    assert_eq!(replay.receipt, original.receipt.into_replayed());

    let (_, conflict) = call(&mut client, 7, encode("changed inputs"), metadata).await;
    assert!(
        matches!(conflict, ResponseBody::Error(error) if error.code == ErrorCodeWire::IdempotencyConflict)
    );
    server.stop().await;
}

/// The acknowledgment with the fields that describe processing now cleared:
/// what remains is fixed when the write commits.
fn durable_facts(ack: &EncodeResponse) -> EncodeResponse {
    EncodeResponse {
        pending_stages: Vec::new(),
        processing_lag: 0,
        ..ack.clone()
    }
}

fn space_status() -> RequestBody {
    RequestBody::SpaceStatus(SpaceStatusRequest { act_as: None })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_encode_replay_lists_only_the_stages_still_outstanding() {
    const HELD: &str = "the obsidian lighthouse keeper logs every storm";
    fn held(text: &str) -> bool {
        text.contains("obsidian")
    }

    let dir = tempfile::tempdir().expect("data dir");
    let dispatcher = support_harness::KeywordDispatcher::new(&[("lighthouse", 0)], [0x43; 16]);
    dispatcher.hold_matching(held);
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(dir.path(), dispatcher.clone())
            .await;
    let mut client = connect(&server).await;
    let (_, created) = call(
        &mut client,
        1,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: ExtractionMode::Disabled,
        }),
        RequestEnvelope::default(),
    )
    .await;
    assert!(matches!(created, ResponseBody::SpaceCreate(created) if created.created));
    let metadata = RequestEnvelope {
        idempotency_key: Some([9; 16]),
        ..RequestEnvelope::default()
    };
    let (original, body) = call(&mut client, 3, encode(HELD), metadata.clone()).await;
    let ResponseBody::Encode(ack) = body else {
        panic!("ENCODE must be acknowledged: {body:?}");
    };
    let in_flight = [
        StageKind::Embedding,
        StageKind::AutoEdge,
        StageKind::TemporalEdge,
    ];
    assert_eq!(
        ack.pending_stages,
        [in_flight.as_slice(), &[StageKind::Extractor]].concat()
    );

    // The embedder holds the memory: its embedding and the links that need it
    // are still outstanding, while extraction, off for this space, settled
    // when the write was admitted.
    let (replay, body) = call(&mut client, 5, encode(HELD), metadata.clone()).await;
    let ResponseBody::Encode(held_replay) = body else {
        panic!("a replay answers ENCODE: {body:?}");
    };
    assert!(replay.receipt.replayed);
    assert_eq!(replay.receipt, original.receipt.clone().into_replayed());
    assert_eq!(durable_facts(&held_replay), durable_facts(&ack));
    assert_eq!(held_replay.pending_stages, in_flight);

    dispatcher.release();
    let mut stream = 7;
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        loop {
            let (_, body) = call(
                &mut client,
                stream,
                space_status(),
                RequestEnvelope::default(),
            )
            .await;
            stream += 2;
            let ResponseBody::SpaceStatus(status) = body else {
                panic!("SPACE_STATUS failed: {body:?}");
            };
            if status.settled_through_lsn >= ack.lsn {
                assert_eq!(status.failed_writes, 0, "{status:?}");
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the write settles once embedded");

    let (replay, body) = call(&mut client, stream, encode(HELD), metadata).await;
    let ResponseBody::Encode(settled_replay) = body else {
        panic!("a replay answers ENCODE: {body:?}");
    };
    assert!(replay.receipt.replayed);
    assert_eq!(replay.receipt, original.receipt.into_replayed());
    assert_eq!(durable_facts(&settled_replay), durable_facts(&ack));
    assert!(
        settled_replay.pending_stages.is_empty(),
        "a settled write has no pending stage: {:?}",
        settled_replay.pending_stages
    );
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_content_hit_lists_the_matched_memory_stages_still_outstanding() {
    const HELD: &str = "the basalt observatory records every eclipse";
    fn held(text: &str) -> bool {
        text.contains("basalt")
    }

    let dir = tempfile::tempdir().expect("data dir");
    let dispatcher = support_harness::KeywordDispatcher::new(&[("observatory", 0)], [0x44; 16]);
    dispatcher.hold_matching(held);
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(dir.path(), dispatcher.clone())
            .await;
    let mut client = connect(&server).await;
    let (_, created) = call(
        &mut client,
        1,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: ExtractionMode::Disabled,
        }),
        RequestEnvelope::default(),
    )
    .await;
    assert!(matches!(created, ResponseBody::SpaceCreate(created) if created.created));
    let (_, body) = call(&mut client, 3, encode(HELD), RequestEnvelope::default()).await;
    let ResponseBody::Encode(ack) = body else {
        panic!("ENCODE must be acknowledged: {body:?}");
    };
    assert!(!ack.was_deduplicated);
    let in_flight = [
        StageKind::Embedding,
        StageKind::AutoEdge,
        StageKind::TemporalEdge,
    ];
    assert_eq!(
        ack.pending_stages,
        [in_flight.as_slice(), &[StageKind::Extractor]].concat()
    );

    // The embedder holds the matched memory: a content hit lists its
    // embedding and the links that need it, while extraction, off for this
    // space, settled when the original write was admitted.
    let (_, body) = call(&mut client, 5, encode(HELD), RequestEnvelope::default()).await;
    let ResponseBody::Encode(held_hit) = body else {
        panic!("a content hit answers ENCODE: {body:?}");
    };
    assert!(held_hit.was_deduplicated);
    assert_eq!(held_hit.memory_id, ack.memory_id);
    assert_eq!(held_hit.pending_stages, in_flight);

    dispatcher.release();
    let mut stream = 7;
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        loop {
            let (_, body) = call(
                &mut client,
                stream,
                space_status(),
                RequestEnvelope::default(),
            )
            .await;
            stream += 2;
            let ResponseBody::SpaceStatus(status) = body else {
                panic!("SPACE_STATUS failed: {body:?}");
            };
            if status.settled_through_lsn >= ack.lsn {
                assert_eq!(status.failed_writes, 0, "{status:?}");
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the matched write settles once embedded");

    let (_, body) = call(
        &mut client,
        stream,
        encode(HELD),
        RequestEnvelope::default(),
    )
    .await;
    let ResponseBody::Encode(settled_hit) = body else {
        panic!("a content hit answers ENCODE: {body:?}");
    };
    assert!(settled_hit.was_deduplicated);
    assert_eq!(settled_hit.memory_id, ack.memory_id);
    assert!(
        settled_hit.pending_stages.is_empty(),
        "a settled memory has no pending stage: {:?}",
        settled_hit.pending_stages
    );
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn one_unreplayed_receipt_per_operation() {
    let dir = tempfile::tempdir().expect("data dir");
    let server = support_harness::start_with_real_keystore(dir.path()).await;
    let mut client = connect(&server).await;
    create_space(&mut client).await;
    let metadata = RequestEnvelope {
        idempotency_key: Some([8; 16]),
        ..RequestEnvelope::default()
    };
    let (original, body) = call(&mut client, 3, encode(TEXT), metadata.clone()).await;
    assert!(matches!(body, ResponseBody::Encode(_)));

    let mut retry_a = connect(&server).await;
    let mut retry_b = connect(&server).await;
    let ((first, body_a), (second, body_b)) = tokio::join!(
        call(&mut retry_a, 1, encode(TEXT), metadata.clone()),
        call(&mut retry_b, 1, encode(TEXT), metadata),
    );
    assert!(matches!(body_a, ResponseBody::Encode(_)));
    assert!(matches!(body_b, ResponseBody::Encode(_)));
    assert_eq!(first.receipt.server_request_id, original.server_request_id);
    assert_eq!(second.receipt.server_request_id, original.server_request_id);
    assert_eq!(
        [original, first, second]
            .iter()
            .filter(|answer| !answer.receipt.replayed)
            .count(),
        1
    );
    server.stop().await;
}

/// Concurrent writers with distinct idempotency keys each get their own ACK,
/// never another write's replay. A write the shard's byte budget refuses is
/// answered Overloaded with a retry hint and retried; a burst of small writes
/// fits the budget, so it need not be refused at all.
#[tokio::test]
async fn distinct_idempotency_keys_each_ack_once_across_concurrent_writers() {
    const CONNECTIONS: u32 = 8;
    const WRITES: u32 = 200;
    const ATTEMPTS: u32 = 100;

    let dir = tempfile::tempdir().expect("data dir");
    let server = support_harness::start_with_real_keystore_from_config(
        dir.path(),
        support_harness::stub_dispatcher(),
        |cfg| cfg.shard.wal_batch_bytes = Some(32 * 1024),
    )
    .await;
    let mut setup = connect(&server).await;
    create_space(&mut setup).await;

    let gate = std::sync::Arc::new(tokio::sync::Barrier::new(CONNECTIONS as usize));
    let mut lanes = tokio::task::JoinSet::new();
    for lane in 0..CONNECTIONS {
        let mut client = connect(&server).await;
        let gate = gate.clone();
        lanes.spawn(
            async move {
                let mut stream_id = 1;
                gate.wait().await;
                for index in (lane..WRITES).step_by(CONNECTIONS as usize) {
                    let mut key = [0xA7; 16];
                    key[12..].copy_from_slice(&index.to_be_bytes());
                    let metadata = RequestEnvelope {
                        idempotency_key: Some(key),
                        ..RequestEnvelope::default()
                    };
                    let request = format!("parallel receipt write {index}");
                    for attempt in 1..=ATTEMPTS {
                        let (envelope, body) =
                            call(&mut client, stream_id, encode(&request), metadata.clone()).await;
                        stream_id += 2;
                        match body {
                            ResponseBody::Encode(ack) => {
                                assert!(!ack.was_deduplicated, "write {index}");
                                assert!(!envelope.receipt.replayed, "write {index}");
                                break;
                            }
                            ResponseBody::Error(error)
                                if error.code == ErrorCodeWire::Overloaded
                                    && attempt < ATTEMPTS =>
                            {
                                let delay = u64::from(error.retry_after_ms.expect("retry hint"));
                                let stagger = u64::from(lane);
                                tokio::time::sleep(std::time::Duration::from_millis(
                                    delay + stagger,
                                ))
                                .await;
                            }
                            other => {
                                panic!(
                                    "write {index}, attempt {attempt}: expected ACK, got {other:?}"
                                )
                            }
                        }
                    }
                }
            }
            .in_current_span(),
        );
    }
    while let Some(result) = lanes.join_next().await {
        result.expect("every distinct key must ACK");
    }
    server.stop().await;
}
