//! Exact-space recall returns the memories of the selected generation.

#![cfg(target_os = "linux")]

#[allow(dead_code)]
#[path = "support/published_space.rs"]
mod published_space;

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use brain_core::{MemoryKind, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::{api_keys::bits, InMemoryEntityKeys};
use brain_ops::{handlers::recall::ResidentRecall, test_support::run_in_glommio};
use brain_planner::executor::QueryDeadline;
use brain_protocol::envelope::request::RecallRequest;
use published_space::{MemorySeed, PublishedSpace};

const VECTOR: [f32; VECTOR_DIM] = [0.5; VECTOR_DIM];

struct FixtureDispatcher;

impl Dispatcher for FixtureDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async { Ok(VECTOR) })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![VECTOR; texts.len()]) })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

fn seed(text: &str) -> MemorySeed<'_> {
    MemorySeed {
        text,
        kind: MemoryKind::Episodic,
        session: SessionId::from(42),
        vector: Some(&VECTOR),
        subject_keyed: false,
        file_text: true,
    }
}

fn recall_req(cue: &str) -> RecallRequest {
    RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 50,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: Default::default(),
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        txn_id: None,
        act_as: None,
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

async fn recall_ids(fix: &PublishedSpace, space: SpaceId, cue: &str) -> Vec<u128> {
    let caller = fix.caller(space, bits::FULL);
    let query = ResidentRecall::prepare(recall_req(cue), &caller, fix.context_for(space))
        .await
        .unwrap();
    let frame = query
        .execute(
            fix.read(space),
            QueryDeadline::new(Instant::now() + Duration::from_secs(5), Arc::default()),
            None,
            |subject| {
                assert!(subject.is_none());
                Ok(InMemoryEntityKeys::new([8; 32]))
            },
        )
        .unwrap();
    assert!(frame.is_final);
    frame
        .memories
        .into_iter()
        .map(|row| row.memory_id)
        .collect()
}

#[test]
fn recall_returns_own_space_memory() {
    run_in_glommio(|| async {
        let fix = PublishedSpace::new(Arc::new(FixtureDispatcher), &["alpha", "beta"]);
        let alpha = fix.space("alpha");
        let beta = fix.space("beta");
        let alpha_text = "private launch code is alpha";
        let beta_text = "quarterly design doc";
        let alpha_memory = fix.seed_record(alpha, seed(alpha_text)).raw();
        let beta_memory = fix.seed_record(beta, seed(beta_text)).raw();

        let alpha_view = recall_ids(&fix, alpha, alpha_text).await;
        assert!(alpha_view.contains(&alpha_memory));
        assert!(!alpha_view.contains(&beta_memory));

        let beta_view = recall_ids(&fix, beta, beta_text).await;
        assert!(beta_view.contains(&beta_memory));
        assert!(!beta_view.contains(&alpha_memory));
    });
}
