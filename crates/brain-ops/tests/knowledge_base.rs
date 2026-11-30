//! The namespace knowledge base (§1, §3c, §5): readable by every key in the
//! namespace, writable only with `KB_WRITE`, joined to a space's reads by an
//! explicit `include_kb`, and linked to a space's entities only by an
//! asserted `kb_ref`.

use std::sync::Arc;

use brain_core::SpaceId;
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits;
use brain_metadata::MetadataDb;
use brain_ops::error::OpError;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{EncodeRequest, RecallRequest, RequestBody};
use brain_protocol::envelope::response::{EncodeResponse, RecallResponseFrame, ResponseBody};
use brain_protocol::{
    EntityCreateRequest, EntityCreateResponse, EntityGetRequest, EntityUpdateRequest,
};

struct MockDispatcher;

impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, byte) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*byte) / 255.0;
            }
            Ok(v)
        })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(self.embed(t).await?);
            }
            Ok(out)
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

struct Fixture {
    ctx: OpsContext,
    tempdir: tempfile::TempDir,
    metadata: SharedMetadataDb,
}

impl Fixture {
    fn reindex_lexical(&mut self) {
        self.ctx.lexical_retriever = brain_ops::test_support::reindex_memory_lexical_for_tests(
            self.tempdir.path(),
            &self.ctx,
        );
    }
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap());
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
        metadata.clone(),
        tempdir.path(),
    );
    let fix = Fixture {
        ctx: brain_ops::test_support::ops_context_for_tests(executor, tempdir.path()),
        tempdir,
        metadata,
    };
    let wtxn = fix.metadata.write_txn().unwrap();
    brain_metadata::namespace::namespace_intern_or_get(&wtxn, "acme", 0).unwrap();
    wtxn.commit().unwrap();
    fix
}

const SPACE: [u8; 16] = [0xCD; 16];

fn caller(space: SpaceId, permissions: u32) -> RequestCaller {
    RequestCaller::from_scope(
        space,
        [0u8; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        "acme".to_string(),
        permissions,
    )
}

fn curator() -> RequestCaller {
    caller(SpaceId::KB, bits::STANDARD_SPACE | bits::KB_WRITE)
}

fn member() -> RequestCaller {
    caller(SpaceId(uuid::Uuid::from_bytes(SPACE)), bits::FULL)
}

async fn encode(fix: &Fixture, who: RequestCaller, id: u8, text: &str) -> Result<u128, OpError> {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 0,
        request_id: [id; 16],
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    match single_body(dispatch(RequestBody::Encode(req), who, &fix.ctx).await?) {
        ResponseBody::Encode(EncodeResponse { memory_id, .. }) => Ok(memory_id),
        other => panic!("expected Encode response, got {other:?}"),
    }
}

async fn recall(fix: &Fixture, cue: &str, include_kb: bool) -> Vec<u128> {
    recall_weighted(fix, cue, include_kb, None)
        .await
        .expect("recall")
}

async fn recall_weighted(
    fix: &Fixture,
    cue: &str,
    include_kb: bool,
    kb_weight: Option<f32>,
) -> Result<Vec<u128>, OpError> {
    let req = RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 50,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kind_filter: None,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        request_id: None,
        txn_id: None,
        act_as: None,
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        include_kb,
        kb_weight,
    };
    let outcome = dispatch(RequestBody::Recall(req), member(), &fix.ctx).await?;
    let frame: RecallResponseFrame = match single_body(outcome) {
        ResponseBody::Recall(r) => r,
        other => panic!("expected Recall, got {other:?}"),
    };
    Ok(frame.memories.iter().map(|m| m.memory_id).collect())
}

/// The KB's weight in the one fusion moves its hits in both directions
/// (§5): zero probes nothing from the KB, a heavy weight puts a KB hit ahead
/// of the space's own, and a weight that is not a finite non-negative number
/// is refused.
#[test]
fn the_kb_weight_moves_kb_hits_in_both_directions() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let kb = encode(&fix, curator(), 5, "garden watering schedule for summer")
            .await
            .unwrap();
        let own = encode(
            &fix,
            member(),
            6,
            "garden watering schedule for summer garden watering",
        )
        .await
        .unwrap();
        fix.reindex_lexical();
        let cue = "garden watering schedule";

        let off = recall_weighted(&fix, cue, true, Some(0.0)).await.unwrap();
        assert!(off.contains(&own) && !off.contains(&kb), "{off:?}");

        let heavy = recall_weighted(&fix, cue, true, Some(50.0)).await.unwrap();
        assert_eq!(
            heavy.first(),
            Some(&kb),
            "a heavy KB weight leads: {heavy:?}"
        );

        let light = recall_weighted(&fix, cue, true, Some(0.01)).await.unwrap();
        assert_eq!(
            light.first(),
            Some(&own),
            "a light KB weight trails: {light:?}"
        );
        assert!(
            light.contains(&kb),
            "a light weight still admits the KB: {light:?}"
        );

        for bad in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(
                matches!(
                    recall_weighted(&fix, cue, true, Some(bad)).await,
                    Err(OpError::InvalidRequest(_))
                ),
                "kb_weight {bad} refused"
            );
        }
    })
}

/// A space's read sees the KB only when it asks, and then sees both.
#[test]
fn include_kb_adds_the_knowledge_base_to_a_spaces_recall() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let kb = encode(
            &fix,
            curator(),
            1,
            "the office holiday is on december twentyfifth",
        )
        .await
        .unwrap();
        let own = encode(
            &fix,
            member(),
            2,
            "my notes on the office holiday party plans",
        )
        .await
        .unwrap();
        fix.reindex_lexical();

        let alone = recall(&fix, "office holiday", false).await;
        assert!(alone.contains(&own), "{alone:?}");
        assert!(
            !alone.contains(&kb),
            "the KB is read only when asked: {alone:?}"
        );

        let joined = recall(&fix, "office holiday", true).await;
        assert!(joined.contains(&own) && joined.contains(&kb), "{joined:?}");
    })
}

/// A key bound to the KB without `KB_WRITE` reads it but cannot write it.
#[test]
fn writing_the_knowledge_base_requires_kb_write() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let reader = caller(SpaceId::KB, bits::STANDARD_SPACE);
        let refused = encode(&fix, reader, 3, "an uncurated claim").await;
        assert!(
            matches!(refused, Err(OpError::Unauthorized(_))),
            "{refused:?}"
        );
        encode(&fix, curator(), 4, "a curated claim").await.unwrap();
    })
}

async fn create_entity(fix: &Fixture, who: RequestCaller, id: u8, name: &str) -> [u8; 16] {
    let req = EntityCreateRequest {
        entity_type_id: 1,
        canonical_name: name.into(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,
        request_id: [id; 16],
        act_as: None,
    };
    match single_body(
        dispatch(RequestBody::EntityCreate(req), who, &fix.ctx)
            .await
            .unwrap(),
    ) {
        ResponseBody::EntityCreate(EntityCreateResponse { entity_id }) => entity_id,
        other => panic!("expected EntityCreate, got {other:?}"),
    }
}

async fn link(
    fix: &Fixture,
    who: RequestCaller,
    id: u8,
    entity: [u8; 16],
    kb_ref: [u8; 16],
) -> Result<ResponseBody, OpError> {
    let req = EntityUpdateRequest {
        entity_id: entity,
        canonical_name: "Acme Corp".into(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        request_id: [id; 16],
        act_as: None,
        kb_ref: Some(kb_ref),
    };
    dispatch(RequestBody::EntityUpdate(req), who, &fix.ctx)
        .await
        .map(single_body)
}

/// A space's entity links to a live KB entity by an asserted `kb_ref`, and
/// the link reads back; anything else is refused.
#[test]
fn a_kb_ref_links_a_space_entity_to_a_live_kb_entity_and_nothing_else() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let canonical = create_entity(&fix, curator(), 10, "ACME").await;
        let local = create_entity(&fix, member(), 11, "Acme Corp").await;

        match link(&fix, member(), 12, local, canonical).await.unwrap() {
            ResponseBody::EntityUpdate(r) => assert_eq!(r.entity.kb_ref, canonical),
            other => panic!("expected EntityUpdate, got {other:?}"),
        }
        let got = dispatch(
            RequestBody::EntityGet(EntityGetRequest {
                entity_id: local,
                act_as: None,
            }),
            member(),
            &fix.ctx,
        )
        .await
        .map(single_body)
        .unwrap();
        match got {
            ResponseBody::EntityGet(r) => assert_eq!(r.entity.kb_ref, canonical),
            other => panic!("expected EntityGet, got {other:?}"),
        }

        let other_space = create_entity(&fix, member(), 13, "Globex").await;
        assert!(matches!(
            link(&fix, member(), 14, local, other_space).await,
            Err(OpError::InvalidRequest(_))
        ));
        assert!(matches!(
            link(&fix, member(), 15, local, [0x77; 16]).await,
            Err(OpError::InvalidRequest(_))
        ));
        assert!(matches!(
            link(&fix, curator(), 16, canonical, canonical).await,
            Err(OpError::InvalidRequest(_))
        ));
    })
}
