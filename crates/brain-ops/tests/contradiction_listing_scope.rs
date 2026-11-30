//! The operator's pending-contradictions listing is scoped to the caller's own
//! `(namespace, space)`: a contest is recorded in the namespace store of the
//! tenant that wrote the claims, and only that tenant's space is shown it.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    AdminListPendingContradictionsRequest, EntityCreateRequest, EntityCreateResponse,
    EvidenceRefWire, StatementCreateRequest, StatementCreateResponse, StatementKindWire,
    StatementObjectWire, StatementValueWire,
};

// ---------------------------------------------------------------------------
// Mock dispatcher (text-driven deterministic vectors; same as the memory proof).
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

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

struct Fixture {
    ctx: OpsContext,
    metadata: SharedMetadataDb,
}

impl Fixture {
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
    let db_path = tempdir.path().join("metadata.redb");
    let metadata: SharedMetadataDb = Arc::new(MetadataDb::open(&db_path).unwrap());

    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    let embedder: Arc<dyn Dispatcher> = Arc::new(MockDispatcher);
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        embedder,
        shared,
        hnsw_writer,
        metadata.clone(),
        tempdir.path(),
    );

    // tempdir is moved into the OpsContext builder; keep the handle alive by
    // leaking it into the context (the memory proof keeps it on the Fixture,
    // but the typed-graph proof doesn't reindex lexically, so we don't need
    // the path afterwards — the builder retains what it needs).
    let ctx = brain_ops::test_support::ops_context_for_tests(executor, tempdir.path());
    // Keep the tempdir alive for the lifetime of the test process.
    std::mem::forget(tempdir);
    Fixture { ctx, metadata }
}

/// The two spaces inside `acme`, plus globex's space. Distinct so the
/// space inner wall can be exercised independently of the namespace wall.
const ACME_CHATBOT: [u8; 16] = [0xC1; 16];
const ACME_RESEARCH: [u8; 16] = [0xC2; 16];
const GLOBEX_BOT: [u8; 16] = [0x6B; 16];

fn caller(namespace: &str, space_bytes: [u8; 16]) -> RequestCaller {
    let space = brain_core::SpaceId(uuid::Uuid::from_bytes(space_bytes));
    RequestCaller::from_scope(
        space,
        [0u8; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        namespace.to_string(),
        brain_metadata::api_keys::bits::FULL,
    )
}

// ---------------------------------------------------------------------------
// Wire op drivers.
// ---------------------------------------------------------------------------

async fn create_entity(
    fix: &Fixture,
    c: RequestCaller,
    request_id: [u8; 16],
    canonical: &str,
) -> [u8; 16] {
    let req = EntityCreateRequest {
        // brain:Person is seeded by the system schema at id = 1.
        entity_type_id: 1,
        canonical_name: canonical.to_string(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,
        request_id,
        act_as: None,
    };
    let outcome = dispatch(RequestBody::EntityCreate(req), c, &fix.ctx)
        .await
        .expect("entity_create dispatch");
    match single_body(outcome) {
        ResponseBody::EntityCreate(EntityCreateResponse { entity_id }) => entity_id,
        other => panic!("expected EntityCreate response, got {other:?}"),
    }
}

async fn create_statement(
    fix: &Fixture,
    c: RequestCaller,
    request_id: [u8; 16],
    subject: [u8; 16],
    predicate: &str,
    value: &str,
) -> [u8; 16] {
    let req = StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: predicate.to_string(),
        object: StatementObjectWire::Value(StatementValueWire::Text(value.to_string())),
        confidence: 0.95,
        evidence: EvidenceRefWire::Inline(Vec::new()),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        request_id,
        act_as: None,
    };
    let outcome = dispatch(RequestBody::StatementCreate(req), c, &fix.ctx)
        .await
        .expect("statement_create dispatch");
    match single_body(outcome) {
        ResponseBody::StatementCreate(StatementCreateResponse { statement_id, .. }) => statement_id,
        other => panic!("expected StatementCreate response, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

async fn list_pending(fix: &Fixture, c: RequestCaller) -> Vec<[u8; 16]> {
    let outcome = dispatch(
        RequestBody::AdminListPendingContradictions(AdminListPendingContradictionsRequest {
            limit: 100,
        }),
        c,
        &fix.ctx,
    )
    .await
    .expect("admin list dispatch");
    match single_body(outcome) {
        ResponseBody::AdminListPendingContradictions(r) => {
            r.contradictions.into_iter().map(|c| c.subject_id).collect()
        }
        other => panic!("expected AdminListPendingContradictions, got {other:?}"),
    }
}

#[test]
fn a_contest_is_listed_to_its_own_space_and_to_no_other_tenant() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let acme = fix.intern_namespace("acme");
        let _globex = fix.intern_namespace("globex");
        let acme_chatbot = caller("acme", ACME_CHATBOT);

        let subject = create_entity(&fix, acme_chatbot.clone(), [1; 16], "Acme Subject").await;
        let first = create_statement(
            &fix,
            acme_chatbot.clone(),
            [3; 16],
            subject,
            "app:role",
            "ceo",
        )
        .await;
        let second = create_statement(
            &fix,
            acme_chatbot.clone(),
            [4; 16],
            subject,
            "app:role",
            "cto",
        )
        .await;

        // Record the contest where the apply path records it: in the
        // namespace store of the tenant that wrote the claims.
        let scope = brain_metadata::RowScope::new(
            acme,
            brain_core::SpaceId(uuid::Uuid::from_bytes(ACME_CHATBOT)),
        );
        let subject_id = brain_core::EntityId::from_bytes(subject);
        let predicate = brain_core::PredicateId::from(1u32);
        let claims = [
            brain_core::StatementId::from_bytes(first),
            brain_core::StatementId::from_bytes(second),
        ];
        let store = fix
            .ctx
            .executor
            .stores
            .space(acme, ACME_CHATBOT)
            .expect("acme store");
        let wtxn = store.write_txn().unwrap();
        brain_metadata::statement::resolve::contest_record(
            &wtxn,
            scope,
            subject_id,
            predicate,
            &claims,
            brain_metadata::statement::resolve::contest_audit_id(
                subject_id, predicate, claims[1], 1,
            ),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();

        assert_eq!(
            list_pending(&fix, acme_chatbot).await,
            vec![subject],
            "the tenant that holds the contest must see it"
        );
        assert!(
            list_pending(&fix, caller("acme", ACME_RESEARCH))
                .await
                .is_empty(),
            "another space of the same tenant must not see it"
        );
        let leaked = list_pending(&fix, caller("globex", GLOBEX_BOT)).await;
        assert!(
            leaked.is_empty(),
            "TENANT BREACH: globex saw acme's contest subjects {leaked:?}"
        );
    })
}
