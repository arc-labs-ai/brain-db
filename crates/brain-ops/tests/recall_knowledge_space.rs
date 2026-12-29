//! An ordinary ENCODE is bound to its selected application space.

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
use brain_ops::{handlers::encode::ValidatedNativeEncode, OpError};
use brain_ops::{handlers::recall::ResidentRecall, test_support::run_in_glommio};
use brain_planner::executor::QueryDeadline;
use brain_protocol::envelope::request::RecallRequest;
use brain_protocol::{EncodeRequest, WaitMode};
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
fn an_ordinary_write_is_bound_to_its_application_space() {
    run_in_glommio(|| async {
        let fix = PublishedSpace::new(Arc::new(FixtureDispatcher), &["writer-app", "reader-app"]);
        let writer = fix.space("writer-app");
        let reader = fix.space("reader-app");
        let text = "the staging configuration rotates on tuesdays";
        let private = fix.seed_record(writer, seed(text)).raw();
        let request = EncodeRequest {
            source_context: None,
            text: text.into(),
            session_id: 42,
            txn_id: None,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: true,
        };
        let caller = fix.caller(writer, bits::FULL).with_operation_key([1; 16]);
        let ctx = fix.context_for(writer);
        let identity = fix.read(writer).identity();
        let prepared = ValidatedNativeEncode::new(request.clone(), &caller, &ctx.planner_ctx)
            .unwrap()
            .select(ctx, fix.namespace(), identity)
            .await
            .unwrap();
        assert_eq!(prepared.identity(), identity);

        let foreign = ValidatedNativeEncode::new(request, &caller, &ctx.planner_ctx)
            .unwrap()
            .select(ctx, fix.namespace(), fix.read(reader).identity())
            .await;
        assert!(matches!(foreign, Err(OpError::Unauthorized(_))));

        assert!(recall_ids(&fix, writer, text).await.contains(&private));
        assert!(!recall_ids(&fix, reader, text).await.contains(&private));
    });
}
