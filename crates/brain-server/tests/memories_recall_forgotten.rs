#![cfg(target_os = "linux")]

mod support_derived;
mod support_exchange;
mod support_harness;

use std::sync::Arc;
use std::time::Duration;

use brain_embed::{Dispatcher, EmbedBatchFuture, EmbedFuture, VECTOR_DIM};
use brain_metadata::api_keys::bits;
use brain_protocol::{
    ForgetMode, ForgetRequest, MemoryLifecycleWire, MemoryListStateWire, RecallRequest,
    RequestBody, ResponseBody,
};
use brain_server::config;
use support_derived::{Client, Space};
use support_exchange::recall;

const SUBJECT: &str = "owner";
const HOME: Space = Space::new("tenant_recall_grace", "home");
const SIBLING: Space = Space::new(HOME.namespace, "sibling");
const CUE: &str = "match the archive";
const NEAR: &str = "Cedar cabinet";
const FAR: &str = "Oak shelves";
const EXPIRED: &str = "Pine drawers";

struct ArchiveVectors;

impl ArchiveVectors {
    fn vector(text: &str) -> [f32; VECTOR_DIM] {
        let mut vector = [0.0; VECTOR_DIM];
        match text {
            CUE | NEAR | EXPIRED => vector[0] = 1.0,
            FAR => {
                vector[0] = 0.6;
                vector[1] = 0.8;
            }
            _ => vector[2] = 1.0,
        }
        vector
    }
}

impl Dispatcher for ArchiveVectors {
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        Box::pin(async move { Ok(Self::vector(text)) })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(texts.iter().map(|text| Self::vector(text)).collect()) })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn cached_query(&self, text: &str) -> Option<[f32; VECTOR_DIM]> {
        Some(Self::vector(text))
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0x34; 16]
    }
}

async fn soft_forget(client: &mut Client, id: u128) -> u64 {
    let (_, response) = client
        .call(RequestBody::Forget(ForgetRequest {
            memory_id: id,
            mode: ForgetMode::Soft,
            txn_id: None,
            act_as: HOME.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::Forget(result) = response else {
        panic!("expected FORGET response, got {response:?}");
    };
    assert_eq!(result.memory_id, id);
    assert!(!result.was_already_forgotten);
    result.restore_until.expect("soft-forget deadline")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_recall_state_forgotten_ranks_restorable() {
    let data = tempfile::tempdir().unwrap();
    let server = support_harness::start_with_real_keystore_from_config(
        data.path(),
        Arc::new(ArchiveVectors),
        |config| config.memory = toml::from_str("forget_grace = 3").unwrap(),
    )
    .await;
    let mut writer = Client::connect(&server, &[HOME.namespace]).await;
    writer.create_space(HOME, SUBJECT).await;
    writer.create_space(SIBLING, SUBJECT).await;

    let far = writer.encode(HOME, SUBJECT, FAR).await.memory_id;
    let near = writer.encode(HOME, SUBJECT, NEAR).await.memory_id;
    let expired = writer.encode(HOME, SUBJECT, EXPIRED).await.memory_id;
    for index in 0..9 {
        writer
            .encode(HOME, SUBJECT, &format!("Unrelated inventory item {index}"))
            .await;
    }

    let current = RecallRequest {
        act_as: HOME.act_as(SUBJECT),
        ..support_exchange::request(CUE, 12)
    };
    let baseline = recall(&mut writer, current.clone()).await;
    for id in [far, near, expired] {
        assert!(baseline.iter().any(|hit| hit.memory_id == id));
    }

    let expired_deadline = soft_forget(&mut writer, expired).await;
    let remaining = expired_deadline.saturating_sub(brain_ops::clock::now_unix_nanos());
    tokio::time::sleep(Duration::from_nanos(remaining) + Duration::from_millis(10)).await;
    let far_deadline = soft_forget(&mut writer, far).await;
    let near_deadline = soft_forget(&mut writer, near).await;

    let forgotten = RecallRequest {
        state: MemoryListStateWire::Forgotten,
        ..current.clone()
    };
    let hits = recall(&mut writer, forgotten.clone()).await;
    assert_eq!(
        hits.iter().map(|hit| hit.memory_id).collect::<Vec<_>>(),
        [near, far]
    );
    assert!(hits[0].similarity_score > hits[1].similarity_score);
    assert!(hits[1].similarity_score > 0.0);
    for (hit, (text, deadline)) in hits
        .iter()
        .zip([(NEAR, near_deadline), (FAR, far_deadline)])
    {
        assert_eq!(hit.space_id, HOME.id());
        assert_eq!(hit.text, text);
        assert!(matches!(
            hit.lifecycle,
            MemoryLifecycleWire::Forgotten { restore_until: Some(until), .. } if until == deadline
        ));
    }
    assert!(recall(&mut writer, current)
        .await
        .iter()
        .all(|hit| ![near, far, expired].contains(&hit.memory_id)));

    let token = server.mint(SIBLING.namespace, SIBLING.id(), bits::RECALL);
    let mut sibling = Client::connect_with_token(&server, &token).await;
    assert!(recall(
        &mut sibling,
        RecallRequest {
            act_as: None,
            ..forgotten
        }
    )
    .await
    .is_empty());

    drop((writer, sibling));
    server.stop().await;
}
