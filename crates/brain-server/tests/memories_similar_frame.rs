#![cfg(target_os = "linux")]

mod support_derived;
mod support_harness;

use brain_protocol::{MemorySimilarRequest, RequestBody, ResponseBody, MAX_PAYLOAD_BYTES};
use brain_server::config;
use support_derived::{Client, Space};
use support_harness::KeywordDispatcher;

const LARGE: Space = Space::new("tenant_similar_frame", "large");
const SMALL: Space = Space::new("tenant_similar_frame", "small");
const SUBJECT: &str = "archivist";
const LARGE_TEXT_BYTES: usize = 1024 * 1024;

fn large_text(index: usize) -> String {
    let prefix = format!("cedar record {index:02} ");
    let mut text = String::with_capacity(LARGE_TEXT_BYTES);
    text.push_str(&prefix);
    text.extend(std::iter::repeat_n('x', LARGE_TEXT_BYTES - prefix.len()));
    text
}

fn similar(space: Space, memory_id: u128, limit: u32) -> RequestBody {
    RequestBody::MemorySimilar(MemorySimilarRequest {
        memory_id,
        limit: Some(limit),
        min_score: Some(0.75),
        same_speaker: false,
        act_as: space.act_as(SUBJECT),
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_similar_frame_budget_returns_ranked_prefix() {
    let data = tempfile::tempdir().expect("isolated storage");
    let dispatcher = KeywordDispatcher::new(&[("cedar", 0)], [0x34; 16]);
    let server = support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(
        data.path(),
        dispatcher,
    )
    .await;
    let mut client = Client::connect(&server, &[LARGE.namespace]).await;
    client.create_space(LARGE, SUBJECT).await;
    client.create_space(SMALL, SUBJECT).await;

    let seed = client
        .encode(LARGE, SUBJECT, &large_text(0))
        .await
        .memory_id;
    let mut ranking = Vec::new();
    for index in 1..=16 {
        let peer = client.encode(LARGE, SUBJECT, &large_text(index)).await;
        ranking.push((peer.memory_id, index));
    }
    // The dispatcher gives all cedar texts identical vectors. Ties rank by memory ID.
    ranking.sort_unstable();
    assert!(ranking.windows(2).all(|pair| pair[0].0 != pair[1].0));
    assert!(ranking.iter().all(|&(id, _)| id != seed));

    // Similarity reads a memory once its embedding lands after the ack.
    client.wait_embedded(LARGE, SUBJECT).await;
    // Client::call reads the actual TCP frame with MAX_PAYLOAD_BYTES as its decode cap.
    let (_, body) = client.call(similar(LARGE, seed, 16)).await;
    let ResponseBody::MemorySimilar(result) = &body else {
        panic!("expected a successful similarity response: {body:?}");
    };
    assert!(result.incomplete);
    assert!((1..16).contains(&result.items.len()));
    for (item, &(id, index)) in result.items.iter().zip(&ranking) {
        assert_eq!(item.memory.memory_id, id);
        assert_eq!(item.memory.text, large_text(index));
        assert_eq!(item.score, 1.0);
    }
    assert!(body.encode().len() <= MAX_PAYLOAD_BYTES);

    let seed = client.encode(SMALL, SUBJECT, "cedar seed").await.memory_id;
    for index in 1..=4 {
        client
            .encode(SMALL, SUBJECT, &format!("cedar short record {index}"))
            .await;
    }
    client.wait_embedded(SMALL, SUBJECT).await;
    let (_, body) = client.call(similar(SMALL, seed, 4)).await;
    let ResponseBody::MemorySimilar(result) = body else {
        panic!("expected a successful similarity response: {body:?}");
    };
    assert_eq!(result.items.len(), 4);
    assert!(!result.incomplete);

    drop(client);
    server.stop().await;
}
