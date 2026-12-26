#![cfg(target_os = "linux")]

//! An ENCODE is acknowledged on its durable record alone: no embedder call
//! is on the acknowledgement path. Text search sees the memory at once;
//! meaning, links and the settled watermark follow its embedding.

mod support_derived;
mod support_harness;

use std::time::Duration;

use brain_protocol::{ExtractionMode, RecallRequest, RequestBody, ResponseBody, StageKind};
use brain_server::config;
use support_derived::{Client, Space};
use support_harness::KeywordDispatcher;

const SPACE: Space = Space::new("tenant_write_ack", "notes");
const SUBJECT: &str = "archivist";
const HELD: &str = "the obsidian lighthouse keeper logs every storm";

fn held(text: &str) -> bool {
    text.contains("obsidian")
}

fn recall(cue: &str) -> RequestBody {
    RequestBody::Recall(RecallRequest {
        scope: Default::default(),
        trace: false,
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
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_encode_ack_does_not_wait_for_the_embedder() {
    let data = tempfile::tempdir().expect("isolated storage");
    let dispatcher = KeywordDispatcher::new(&[("lighthouse", 0)], [0x41; 16]);
    dispatcher.hold_matching(held);
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data.path(), dispatcher.clone())
            .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;

    // The embedder holds this text; the ack still comes back.
    let ack = tokio::time::timeout(Duration::from_secs(10), client.encode(SPACE, SUBJECT, HELD))
        .await
        .expect("the ack does not wait for the held embedding");
    assert!(ack.lsn > 0, "acknowledged on a durable record");
    assert!(
        ack.pending_stages.contains(&StageKind::Embedding),
        "the ack promises the embedding: {:?}",
        ack.pending_stages
    );

    // Text search sees the memory before it is embedded.
    let (_, body) = client.call(recall("lighthouse keeper storm")).await;
    let ResponseBody::Recall(frame) = body else {
        panic!("RECALL failed: {body:?}");
    };
    assert!(
        frame
            .memories
            .iter()
            .any(|memory| memory.memory_id == ack.memory_id),
        "the acknowledged memory is lexically readable at once"
    );
    assert!(
        frame.settled_through_lsn < ack.lsn,
        "the read reports a watermark below the unembedded write"
    );
    assert!(frame.accepted_write_lsn >= ack.lsn);

    let status = client.space_status(SPACE, SUBJECT).await;
    assert_eq!(status.embedding_pending, 1, "{status:?}");
    assert!(!status.settled);
    assert!(status.processing_lag >= 1);
    assert!(status.processing_lag_budget >= status.processing_lag);

    // Releasing the embedder settles the write.
    dispatcher.release();
    client.wait_embedded(SPACE, SUBJECT).await;
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let status = client.space_status(SPACE, SUBJECT).await;
            if status.settled_through_lsn >= ack.lsn {
                assert_eq!(status.embedding_pending, 0);
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the write settles once embedded");
    assert!(dispatcher.calls_matching(held) >= 1);

    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_memory_embedded_after_its_ack_survives_a_restart() {
    let data = tempfile::tempdir().expect("isolated storage");
    let dispatcher = KeywordDispatcher::new(&[("lighthouse", 0)], [0x42; 16]);
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data.path(), dispatcher.clone())
            .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;
    let ack = client.encode(SPACE, SUBJECT, HELD).await;
    client.wait_embedded(SPACE, SUBJECT).await;
    let embedded_calls = dispatcher.calls_matching(held);
    drop(client);
    server.stop().await;

    // Replay re-applies the vector record without embedding again.
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data.path(), dispatcher.clone())
            .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    let status = client.space_status(SPACE, SUBJECT).await;
    assert_eq!(status.embedding_pending, 0, "{status:?}");
    assert!(status.settled_through_lsn >= ack.lsn, "{status:?}");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(dispatcher.calls_matching(held), embedded_calls);
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_memory_embedded_after_its_ack_pairs_its_speaker_with_its_text() {
    use brain_core::nodes::source_context::SourceIdentity;
    use brain_core::nodes::{SourceContext, SourceContextParts};
    use brain_protocol::{EncodeRequest, WaitMode};

    const SPOKEN: &str = "I keep the obsidian lighthouse lamp lit";
    const ANONYMOUS: &str = "the obsidian lighthouse lamp burns oil";

    let data = tempfile::tempdir().expect("isolated storage");
    let dispatcher = KeywordDispatcher::new(&[("lighthouse", 0)], [0x43; 16]);
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data.path(), dispatcher.clone())
            .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;

    let spoken = SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(SourceIdentity::new("Joanna".into()).unwrap()),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        SPOKEN,
    )
    .unwrap();
    let (_, body) = client
        .call(RequestBody::Encode(EncodeRequest {
            source_context: Some((&spoken).into()),
            text: SPOKEN.into(),
            session_id: 0,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }))
        .await;
    assert!(matches!(body, ResponseBody::Encode(_)), "ENCODE: {body:?}");
    client.encode(SPACE, SUBJECT, ANONYMOUS).await;
    client.wait_embedded(SPACE, SUBJECT).await;

    let embedded = dispatcher.embedded();
    assert!(
        embedded
            .iter()
            .any(|text| text == "Joanna: I keep the obsidian lighthouse lamp lit"),
        "the stored meaning pairs the speaker's name with the turn: {embedded:?}"
    );
    assert!(
        !embedded.iter().any(|text| text == SPOKEN),
        "the bare first-person turn is not what the memory's meaning is embedded from: {embedded:?}"
    );
    assert!(
        embedded.iter().any(|text| text == ANONYMOUS),
        "a memory with no declared speaker embeds its text unchanged: {embedded:?}"
    );

    drop(client);
    server.stop().await;
}
