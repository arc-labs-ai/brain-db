//! The reserved KNOWLEDGE SPACE, proved end to end through `dispatch`.
//!
//! A namespace has one knowledge space ([`brain_metadata::knowledge_space`]).
//! A space-scoped RECALL reads the caller's own space fused with it, so a fact
//! true for the whole tenant answers from every space in that tenant — a
//! brand-new space included. Nothing is promoted into it: a write reaches it
//! only by naming it, which here is a caller bound to that space id.
//!
//! Every test drives the real `dispatch` → `handle_encode` / `handle_recall`
//! path, because the question is what the read path admits and ranks, not what
//! a predicate returns in isolation.

use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{EncodeRequest, RecallRequest, RequestBody};
use brain_protocol::envelope::response::{EncodeResponse, RecallResponseFrame, ResponseBody};

// ---------------------------------------------------------------------------
// Fixture — the shape the recall and namespace-isolation suites already use.
// ---------------------------------------------------------------------------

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

    /// Intern a tenant namespace, as the AUTH path does before dispatch can
    /// resolve a key's namespace name to its id.
    fn intern_namespace(&self, name: &str) -> brain_core::NamespaceId {
        let wtxn = self.metadata.write_txn().expect("write txn");
        let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, 0)
            .expect("intern namespace");
        wtxn.commit().expect("commit");
        id
    }
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap());
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
        shared,
        hnsw_writer,
        metadata.clone(),
        tempdir.path(),
    );
    Fixture {
        ctx: brain_ops::test_support::ops_context_for_tests(executor, tempdir.path()),
        tempdir,
        metadata,
    }
}

const TENANT: &str = "acme";

/// A caller bound to one space of [`TENANT`], through the production
/// key-resolution path.
fn caller_in(space: [u8; 16]) -> RequestCaller {
    RequestCaller::from_scope(
        brain_core::SpaceId::from(space),
        [0u8; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        TENANT.to_string(),
        brain_metadata::api_keys::bits::FULL,
    )
}

/// The space a tenant's app writes in — an ordinary derived space id.
fn app_space(name: &str) -> [u8; 16] {
    brain_core::SpaceId::derive_from_string(TENANT, name).into()
}

fn encode_req(request_id: [u8; 16], text: &str) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id: 0,
        request_id,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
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
    }
}

async fn encode(fix: &Fixture, space: [u8; 16], request_id: [u8; 16], text: &str) -> u128 {
    let outcome = dispatch(
        RequestBody::Encode(encode_req(request_id, text)),
        caller_in(space),
        &fix.ctx,
    )
    .await
    .expect("encode dispatch");
    match single_body(outcome) {
        ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
        other => panic!("expected Encode response, got {other:?}"),
    }
}

async fn recall(fix: &Fixture, space: [u8; 16], cue: &str) -> RecallResponseFrame {
    let outcome = dispatch(
        RequestBody::Recall(recall_req(cue)),
        caller_in(space),
        &fix.ctx,
    )
    .await
    .expect("recall dispatch");
    match single_body(outcome) {
        ResponseBody::Recall(r) => r,
        other => panic!("expected Recall response, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// A space that holds nothing of its own still answers from the namespace's
/// knowledge space. This is the gap the knowledge space closes: before it, a
/// brand-new space was cold and a tenant-level fact had to be duplicated into
/// every space or be invisible outside the one it was written to.
#[test]
fn a_space_with_no_rows_of_its_own_still_recalls_the_knowledge_space() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let tenant = fix.intern_namespace(TENANT);
        let knowledge = brain_metadata::knowledge_space(tenant.raw());

        let tenant_fact = encode(
            &fix,
            knowledge,
            [1; 16],
            "the deployment runs on frankfurt region eu-central",
        )
        .await;
        // A second app space with rows of its own, to prove the fused read is
        // not simply namespace-wide.
        let sibling = encode(
            &fix,
            app_space("other-app"),
            [2; 16],
            "the deployment runs on frankfurt region eu-central",
        )
        .await;
        fix.reindex_lexical();

        let cold = app_space("brand-new-app");
        let frame = recall(&fix, cold, "which region does the deployment run on").await;
        let ids: Vec<u128> = frame.memories.iter().map(|m| m.memory_id).collect();

        assert!(
            ids.contains(&tenant_fact),
            "a cold space must still read the namespace's knowledge space; got {ids:?}",
        );
        assert!(
            !ids.contains(&sibling),
            "the fused read reached a SIBLING app space, which is namespace-wide and not \
             what a space-scoped recall may do; got {ids:?}",
        );
    });
}

/// PRECEDENCE. Where the caller's own space and the knowledge space both
/// answer, the specific beats the general: every row from the caller's own
/// space ranks ahead of every knowledge-space row.
#[test]
fn the_callers_own_space_outranks_the_knowledge_space() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let tenant = fix.intern_namespace(TENANT);
        let knowledge = brain_metadata::knowledge_space(tenant.raw());
        let mine = app_space("my-app");

        // The knowledge-space row is the better lexical and semantic match for
        // the cue, so only the precedence rule can put the caller's own row
        // first.
        let general = encode(
            &fix,
            knowledge,
            [1; 16],
            "the escalation policy is to page the on-call engineer",
        )
        .await;
        let specific = encode(
            &fix,
            mine,
            [2; 16],
            "escalation policy exception for this app",
        )
        .await;
        fix.reindex_lexical();

        let frame = recall(&fix, mine, "the escalation policy is to page the on-call").await;
        let ids: Vec<u128> = frame.memories.iter().map(|m| m.memory_id).collect();

        assert!(
            ids.contains(&general) && ids.contains(&specific),
            "both spaces must answer for precedence to mean anything; got {ids:?}",
        );
        let own = ids.iter().position(|id| *id == specific).expect("own row");
        let kb = ids.iter().position(|id| *id == general).expect("kb row");
        assert!(
            own < kb,
            "the caller's own space must outrank the knowledge space; got {ids:?}",
        );
    });
}

/// Nothing is implicitly promoted. A write lands in the caller's own space,
/// so another space does not read it — the knowledge space is reached only by
/// a write that names it.
#[test]
fn an_ordinary_write_is_not_promoted_into_the_knowledge_space() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let tenant = fix.intern_namespace(TENANT);
        let knowledge = brain_metadata::knowledge_space(tenant.raw());
        let writer = app_space("writer-app");

        let private = encode(
            &fix,
            writer,
            [1; 16],
            "the staging password rotation happens on tuesdays",
        )
        .await;
        fix.reindex_lexical();

        let frame = recall(
            &fix,
            app_space("reader-app"),
            "when does the staging password rotation happen",
        )
        .await;
        let ids: Vec<u128> = frame.memories.iter().map(|m| m.memory_id).collect();
        assert!(
            !ids.contains(&private),
            "an ordinary write reached another space's read; got {ids:?}",
        );

        // And the knowledge space itself holds nothing it was not given.
        let from_kb = recall(
            &fix,
            knowledge,
            "when does the staging password rotation happen",
        )
        .await;
        let kb_ids: Vec<u128> = from_kb.memories.iter().map(|m| m.memory_id).collect();
        assert!(
            !kb_ids.contains(&private),
            "an ordinary write was promoted into the knowledge space; got {kb_ids:?}",
        );
    });
}

/// The tenant wall is untouched: one namespace's knowledge space is another
/// namespace's foreign row, and no read crosses to it.
#[test]
fn a_knowledge_space_never_crosses_the_tenant_wall() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let acme = fix.intern_namespace(TENANT);
        let globex = fix.intern_namespace("globex");
        assert_ne!(acme, globex, "two tenants, or there is no wall to test");

        let foreign_knowledge = brain_metadata::knowledge_space(globex.raw());
        let outcome = dispatch(
            RequestBody::Encode(encode_req([1; 16], "globex internal routing table")),
            RequestCaller::from_scope(
                brain_core::SpaceId::from(foreign_knowledge),
                [0u8; 16],
                brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
                "globex".to_string(),
                brain_metadata::api_keys::bits::FULL,
            ),
            &fix.ctx,
        )
        .await
        .expect("encode dispatch");
        let foreign = match single_body(outcome) {
            ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
            other => panic!("expected Encode response, got {other:?}"),
        };
        fix.reindex_lexical();

        // As acme, from its own space AND from its own knowledge space.
        for space in [
            app_space("any-app"),
            brain_metadata::knowledge_space(acme.raw()),
        ] {
            let frame = recall(&fix, space, "globex internal routing table").await;
            let ids: Vec<u128> = frame.memories.iter().map(|m| m.memory_id).collect();
            assert!(
                !ids.contains(&foreign),
                "another tenant's knowledge space leaked into acme's read; got {ids:?}",
            );
        }
    });
}
