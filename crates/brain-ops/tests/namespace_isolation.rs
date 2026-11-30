//! Cross-namespace (tenant) isolation on the write+read path.
//!
//! Brain's namespace is the tenant data boundary: every memory row carries
//! its owning `namespace_id`, and a RECALL/QUERY must never surface a row that
//! belongs to a different namespace, on ANY retrieval lane.
//!
//! ## Why this test lives at the brain-ops (handler/dispatch) layer
//!
//! The analogous per-*space* proof (`brain-server/tests/space_isolation.rs`)
//! runs over the wire because the permissive (`AuthMethod::None`) handshake
//! lets a connection bind an arbitrary `space_id` directly. Namespace is
//! different: the caller's namespace is resolved at dispatch from the
//! *interned* namespace name carried on the API key (strict mode), and the
//! name must already be interned in the shard's metadata for the lookup to
//! resolve to a non-system id. The shared wire harness only opens its
//! `AuthStore` in permissive mode and exposes no hook to mint namespaced keys
//! or intern namespaces into a running shard's metadata, so a wire-level
//! strict-mode test cannot set two distinct caller namespaces today without
//! surgery on that shared scaffold.
//!
//! Rather than fake it, this test drives the *real* `dispatch` →
//! `handle_encode` / `handle_recall` path — the same code the wire layer
//! calls — but constructs two strict-mode `RequestCaller`s with different
//! interned namespaces directly. That is the lowest layer that can correctly
//! exercise distinct namespaces, and it exercises the production namespace
//! resolution (`dispatch` interns-lookup → `with_caller_namespace`) plus the
//! unconditional namespace wall on both the structured and semantic recall
//! lanes.
//!
//! The mock dispatcher derives a deterministic vector from text, so each
//! tenant's private memory is a strong semantic match for its own cue; the
//! test asserts purely on membership (which `memory_id`s appear), never on
//! score ordering.
//!
//! The merge-review admin surface is proven the same way, and for the same
//! reason: approve, reject and the pending listing all name a proposal by an
//! id the caller hands over, so the proposal row's `(namespace, space)` owner
//! is the only thing deciding whose merge an approve applies. Those cases call
//! the handlers directly over the context `dispatch` stamps, because the
//! proposal id is the whole of what the caller supplies and two interned
//! namespaces are what the case needs. The wire path those verbs are reached
//! by — `ADMIN_LIST_MERGE_PROPOSALS` / `ADMIN_APPROVE_MERGE` /
//! `ADMIN_REJECT_MERGE` through `dispatch` — is covered by its own case at the
//! end of this file.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::MetadataDb;
use brain_ops::handlers::admin::merge_review::{
    handle_admin_approve_merge, handle_admin_reject_merge,
};
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{
    AdminApproveMergeRequest, AdminListMergeProposalsRequest, AdminRejectMergeRequest,
    EdgeKindWire, EncodeRequest, ForgetMode, ForgetRequest, LinkRequest, RecallRequest,
    RequestBody, UnlinkRequest,
};
use brain_protocol::envelope::response::{
    AdminApproveMergeResponse, AdminListMergeProposalsResponse, AdminRejectMergeResponse,
    EncodeResponse, ForgetResponse, LinkResponse, RecallResponseFrame, ResponseBody,
    UnlinkResponse,
};
use brain_protocol::{EntityCreateRequest, EntityCreateResponse};

// ---------------------------------------------------------------------------
// Mock dispatcher: text-driven deterministic vectors (same shape as the
// recall integration test's mock).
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
    tempdir: tempfile::TempDir,
    metadata: SharedMetadataDb,
}

impl Fixture {
    /// Rebuild the lexical lane from redb so recall sees a fully-indexed
    /// corpus the way a production shard does (no text-indexer worker runs
    /// in-process).
    fn reindex_lexical(&mut self) {
        self.ctx.lexical_retriever = brain_ops::test_support::reindex_memory_lexical_for_tests(
            self.tempdir.path(),
            &self.ctx,
        );
    }

    /// Intern a tenant namespace into the shared metadata, returning its
    /// stable id. This mirrors the AUTH path, which interns a key's
    /// namespace so `dispatch` can resolve the name to its id.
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

    Fixture {
        ctx: brain_ops::test_support::ops_context_for_tests(executor, tempdir.path()),
        tempdir,
        metadata,
    }
}

/// Both tenants share ONE space id so default space-scoping can never be
/// what hides the foreign memory — only the namespace wall can. This makes the
/// proof specifically about the tenant boundary, not the (separately tested)
/// per-space boundary.
const SHARED_SPACE: [u8; 16] = [0xCD; 16];

/// A caller bound to `namespace`, carrying the shared space. Going through
/// `from_scope` (the production key-resolution path) with a real space id makes
/// `dispatch` resolve the namespace name to its interned id and stamp it onto
/// the executor — the production tenant-resolution path.
fn caller_for(namespace: &str) -> RequestCaller {
    let space = brain_core::SpaceId(uuid::Uuid::from_bytes(SHARED_SPACE));
    RequestCaller::from_scope(
        space,
        [0u8; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        namespace.to_string(),
        brain_metadata::api_keys::bits::FULL,
    )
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
        // Default scope. To isolate the NAMESPACE wall from the space wall,
        // both tenants share one space id (see `SHARED_SPACE`), so default
        // space-scoping admits both rows on the space axis and only the
        // namespace wall can separate them. Cross-space opt-in is rejected
        // under scoped auth anyway, so we keep the default here.
        act_as: None,
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
    }
}

async fn encode(fix: &Fixture, caller: RequestCaller, request_id: [u8; 16], text: &str) -> u128 {
    let outcome = dispatch(
        RequestBody::Encode(encode_req(request_id, text)),
        caller,
        &fix.ctx,
    )
    .await
    .expect("encode dispatch");
    match single_body(outcome) {
        ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
        other => panic!("expected Encode response, got {other:?}"),
    }
}

async fn recall_ids(fix: &Fixture, caller: RequestCaller, cue: &str) -> Vec<u128> {
    let outcome = dispatch(RequestBody::Recall(recall_req(cue)), caller, &fix.ctx)
        .await
        .expect("recall dispatch");
    let frame: RecallResponseFrame = match single_body(outcome) {
        ResponseBody::Recall(r) => r,
        other => panic!("expected Recall response, got {other:?}"),
    };
    assert!(frame.is_final, "v1 RECALL response must be final");
    frame.memories.iter().map(|m| m.memory_id).collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Two tenants (`acme`, `globex`) each store a private memory. A default
/// RECALL as one tenant must never return the other tenant's memory — even
/// when the cue is chosen to match the foreign memory's text and space
/// scoping is fully widened. The recall pipeline fans out to all three lanes
/// and the assertion holds for whichever lane surfaced a hit, so this covers
/// both the structured and the semantic vector path.
#[test]
fn recall_does_not_leak_across_namespaces() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();

        let acme = fix.intern_namespace("acme");
        let globex = fix.intern_namespace("globex");
        assert_ne!(acme, globex, "distinct tenants must intern to distinct ids");
        assert_ne!(
            acme,
            brain_core::NamespaceId::SYSTEM,
            "user namespace must not collapse to SYSTEM"
        );

        let acme_caller = caller_for("acme");
        let globex_caller = caller_for("globex");

        // Each tenant stores a private memory.
        let acme_mem = encode(
            &fix,
            acme_caller.clone(),
            [1; 16],
            "acme private: the launch code is hunter2",
        )
        .await;
        let globex_mem = encode(
            &fix,
            globex_caller.clone(),
            [2; 16],
            "globex private: review the quarterly design doc",
        )
        .await;
        assert_ne!(acme_mem, globex_mem);

        fix.reindex_lexical();

        // globex recalls with a cue aimed squarely at acme's private text.
        let globex_view =
            recall_ids(&fix, globex_caller.clone(), "private launch code hunter2").await;
        assert!(
            !globex_view.contains(&acme_mem),
            "TENANT BREACH: globex's recall returned acme's memory {acme_mem}; got {globex_view:?}"
        );
        for id in &globex_view {
            assert_eq!(
                *id, globex_mem,
                "globex recall returned an id it doesn't own: {id} (globex owns {globex_mem})"
            );
        }

        // Symmetrically, acme recalls with a cue aimed at globex's text.
        let acme_view = recall_ids(&fix, acme_caller.clone(), "quarterly design doc review").await;
        assert!(
            !acme_view.contains(&globex_mem),
            "TENANT BREACH: acme's recall returned globex's memory {globex_mem}; got {acme_view:?}"
        );
        for id in &acme_view {
            assert_eq!(
                *id, acme_mem,
                "acme recall returned an id it doesn't own: {id} (acme owns {acme_mem})"
            );
        }
    })
}

/// A tenant CAN see its own memory — proves the wall above is the namespace
/// filter doing its job, not the fixture hiding everything. Each tenant
/// recalls its own private cue and must get its own memory back.
#[test]
fn recall_returns_own_namespace_memory() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let _acme = fix.intern_namespace("acme");
        let _globex = fix.intern_namespace("globex");

        let acme_caller = caller_for("acme");
        let globex_caller = caller_for("globex");

        let acme_mem = encode(
            &fix,
            acme_caller.clone(),
            [1; 16],
            "acme private: the launch code is hunter2",
        )
        .await;
        let globex_mem = encode(
            &fix,
            globex_caller.clone(),
            [2; 16],
            "globex private: review the quarterly design doc",
        )
        .await;

        fix.reindex_lexical();

        let acme_view = recall_ids(&fix, acme_caller, "launch code hunter2").await;
        assert!(
            acme_view.contains(&acme_mem),
            "acme must see its own memory {acme_mem}; got {acme_view:?}"
        );

        let globex_view = recall_ids(&fix, globex_caller, "quarterly design doc").await;
        assert!(
            globex_view.contains(&globex_mem),
            "globex must see its own memory {globex_mem}; got {globex_view:?}"
        );
    })
}

// ---------------------------------------------------------------------------
// Mutation surface: FORGET / LINK / UNLINK, which name a row by id rather
// than by content and so need the tenant wall at the write itself.
// ---------------------------------------------------------------------------

async fn forget(
    fix: &Fixture,
    caller: RequestCaller,
    memory_id: u128,
    request_id: [u8; 16],
) -> ForgetResponse {
    let outcome = dispatch(
        RequestBody::Forget(ForgetRequest {
            memory_id,
            mode: ForgetMode::Soft,
            request_id,
            txn_id: None,
            act_as: None,
        }),
        caller,
        &fix.ctx,
    )
    .await
    .expect("forget dispatch");
    match single_body(outcome) {
        ResponseBody::Forget(r) => r,
        other => panic!("expected Forget response, got {other:?}"),
    }
}

async fn link(
    fix: &Fixture,
    caller: RequestCaller,
    source: u128,
    target: u128,
    kind: EdgeKindWire,
    request_id: [u8; 16],
) -> Result<LinkResponse, brain_ops::OpError> {
    let outcome = dispatch(
        RequestBody::Link(LinkRequest {
            source,
            target,
            kind,
            weight: 0.5,
            request_id,
            txn_id: None,
            act_as: None,
        }),
        caller,
        &fix.ctx,
    )
    .await?;
    match single_body(outcome) {
        ResponseBody::Link(r) => Ok(r),
        other => panic!("expected Link response, got {other:?}"),
    }
}

async fn unlink(
    fix: &Fixture,
    caller: RequestCaller,
    source: u128,
    target: u128,
    kind: EdgeKindWire,
    request_id: [u8; 16],
) -> UnlinkResponse {
    let outcome = dispatch(
        RequestBody::Unlink(UnlinkRequest {
            source,
            target,
            kind,
            request_id,
            txn_id: None,
            act_as: None,
        }),
        caller,
        &fix.ctx,
    )
    .await
    .expect("unlink dispatch");
    match single_body(outcome) {
        ResponseBody::Unlink(r) => r,
        other => panic!("expected Unlink response, got {other:?}"),
    }
}

/// The memory's own namespace owns the row, and a `MemoryId` carries that
/// namespace in its top bits — so the read follows the id rather than the
/// shard store, which holds the registry and no tenant's rows.
fn memory_is_active(fix: &Fixture, memory_id: u128) -> bool {
    let store =
        brain_ops::test_support::store_of_memory(&fix.ctx, brain_core::MemoryId::from(memory_id));
    let rtxn = store.read_txn().unwrap();
    let t = rtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .unwrap();
    let row = t
        .get(brain_core::MemoryId::from(memory_id).to_be_bytes())
        .unwrap()
        .expect("memory row")
        .value();
    row.flags & brain_metadata::tables::memory::flags::ACTIVE != 0
}

/// An edge belongs to the namespace whose memories it joins, so the read
/// follows `source`'s own store.
fn edge_exists(fix: &Fixture, source: u128, target: u128, kind: brain_core::EdgeKind) -> bool {
    let store =
        brain_ops::test_support::store_of_memory(&fix.ctx, brain_core::MemoryId::from(source));
    let rtxn = store.read_txn().unwrap();
    brain_metadata::tables::edge::edge_get(
        &rtxn,
        brain_core::NodeRef::Memory(brain_core::MemoryId::from(source)),
        brain_core::EdgeKindRef::Builtin(kind),
        brain_core::NodeRef::Memory(brain_core::MemoryId::from(target)),
        brain_metadata::tables::edge::zero_disambiguator(),
    )
    .unwrap()
    .is_some()
}

/// FORGET names a memory by an enumerable id, so the only thing standing
/// between two tenants at one space id is the owner check on the write. The
/// owner's FORGET retires the memory; the sibling tenant's answers exactly as
/// it would for an id that was never written, and the memory stays live.
#[test]
fn forget_retires_only_the_owning_namespaces_memory() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let _acme = fix.intern_namespace("acme");
        let _globex = fix.intern_namespace("globex");
        let acme_caller = caller_for("acme");
        let globex_caller = caller_for("globex");

        let acme_mem = encode(&fix, acme_caller.clone(), [1; 16], "acme private note").await;
        assert!(memory_is_active(&fix, acme_mem));

        let foreign = forget(&fix, globex_caller.clone(), acme_mem, [9; 16]).await;
        assert!(
            foreign.was_already_forgotten,
            "a foreign FORGET must answer as it does for an absent memory"
        );
        assert!(
            memory_is_active(&fix, acme_mem),
            "TENANT BREACH: globex's FORGET retired acme's memory {acme_mem}"
        );

        let own = forget(&fix, acme_caller, acme_mem, [10; 16]).await;
        assert!(
            !own.was_already_forgotten,
            "the owner's FORGET must do the work"
        );
        assert!(
            !memory_is_active(&fix, acme_mem),
            "the owner's FORGET must retire its own memory"
        );
    })
}

/// LINK and UNLINK name both endpoints by id. At one shared space id the
/// namespace is the only thing separating the two tenants' graphs: acme
/// builds and tears down its own edge, and globex can do neither.
#[test]
fn link_and_unlink_stay_inside_the_owning_namespace() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let _acme = fix.intern_namespace("acme");
        let _globex = fix.intern_namespace("globex");
        let acme_caller = caller_for("acme");
        let globex_caller = caller_for("globex");

        let a1 = encode(&fix, acme_caller.clone(), [1; 16], "acme alpha").await;
        let a2 = encode(&fix, acme_caller.clone(), [2; 16], "acme beta").await;

        // The owner's LINK lands.
        let resp = link(
            &fix,
            acme_caller.clone(),
            a1,
            a2,
            EdgeKindWire::Caused,
            [3; 16],
        )
        .await
        .expect("acme may link its own memories");
        assert!(!resp.already_existed);
        assert!(
            edge_exists(&fix, a1, a2, brain_core::EdgeKind::Caused),
            "the owner's LINK must create the edge"
        );

        // A sibling tenant's LINK over the same ids is refused outright —
        // the endpoints read as absent to it.
        let err = link(
            &fix,
            globex_caller.clone(),
            a1,
            a2,
            EdgeKindWire::FollowedBy,
            [4; 16],
        )
        .await
        .expect_err("globex must not link acme's memories");
        assert!(
            matches!(err, brain_ops::OpError::NotFound { .. }),
            "a foreign endpoint must read as absent, got {err:?}"
        );
        assert!(!edge_exists(&fix, a1, a2, brain_core::EdgeKind::FollowedBy));

        // A sibling tenant's UNLINK cannot tear the edge out, and is told
        // what it would be told about an edge that does not exist.
        let foreign = unlink(&fix, globex_caller, a1, a2, EdgeKindWire::Caused, [5; 16]).await;
        assert!(
            !foreign.removed,
            "a foreign UNLINK must report nothing removed"
        );
        assert!(
            edge_exists(&fix, a1, a2, brain_core::EdgeKind::Caused),
            "TENANT BREACH: globex's UNLINK removed acme's edge"
        );

        // The owner tears down its own edge.
        let own = unlink(&fix, acme_caller, a1, a2, EdgeKindWire::Caused, [6; 16]).await;
        assert!(own.removed, "the owner's UNLINK must remove the edge");
        assert!(
            !edge_exists(&fix, a1, a2, brain_core::EdgeKind::Caused),
            "the owner's UNLINK must remove the edge"
        );
    })
}

// ---------------------------------------------------------------------------
// Merge-review queue: approve / reject resolve a proposal by an id the
// caller supplies, so the proposal row's `(namespace, space)` owner is the
// only thing that decides whose merge an approve applies.
// ---------------------------------------------------------------------------

/// Proposal-time cosine the resolver's partial-match band would record —
/// above `MIN_MERGE_CONFIDENCE`, so an approve is allowed to apply the merge.
const PARTIAL_MATCH_CONFIDENCE: f32 = 0.74;

const SEED_NOW: u64 = 1_700_000_000_000_000_000;

/// The caller's typed-graph scope at the shared space id.
fn scope_for(namespace: brain_core::NamespaceId) -> brain_metadata::RowScope {
    brain_metadata::RowScope::new(
        namespace,
        brain_core::SpaceId(uuid::Uuid::from_bytes(SHARED_SPACE)),
    )
}

async fn create_entity(
    fix: &Fixture,
    caller: RequestCaller,
    request_id: [u8; 16],
    canonical: &str,
) -> brain_core::EntityId {
    let outcome = dispatch(
        RequestBody::EntityCreate(EntityCreateRequest {
            // brain:Person, seeded by the system schema at id 1.
            entity_type_id: 1,
            canonical_name: canonical.to_string(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id,
            act_as: None,
        }),
        caller,
        &fix.ctx,
    )
    .await
    .expect("entity_create dispatch");
    match single_body(outcome) {
        ResponseBody::EntityCreate(EntityCreateResponse { entity_id }) => {
            brain_core::EntityId::from(entity_id)
        }
        other => panic!("expected EntityCreate response, got {other:?}"),
    }
}

/// The store `scope`'s rows live in: its own space's.
fn tenant_store_of(
    fix: &Fixture,
    scope: brain_metadata::RowScope,
) -> brain_planner::SharedMetadataDb {
    fix.ctx
        .executor
        .stores
        .space(
            brain_core::NamespaceId::from(scope.namespace_id),
            scope.space_id_bytes,
        )
        .expect("the scope's space store must open")
}

/// Park a `Pending` proposal under `scope` through the same
/// `enqueue_merge_proposal` the resolver's partial-match band calls, so the
/// row is owned by the tenant that would really own it.
fn seed_proposal(
    fix: &Fixture,
    scope: brain_metadata::RowScope,
    proposal_id: brain_core::MergeId,
    source: brain_core::EntityId,
    candidate: brain_core::EntityId,
) {
    // The proposal is the scope's own row, so it lands in that namespace's
    // store — the one the approve/reject handler resolves.
    let store = tenant_store_of(fix, scope);
    let wtxn = store.write_txn().expect("write txn");
    brain_metadata::entity::review::enqueue_merge_proposal(
        &wtxn,
        scope,
        proposal_id,
        source,
        candidate,
        PARTIAL_MATCH_CONFIDENCE,
        brain_metadata::tables::merge_review_queue::proposal_tier::EMBEDDING,
        SEED_NOW,
    )
    .expect("enqueue proposal");
    wtxn.commit().expect("commit");
}

fn proposal_status_in(
    fix: &Fixture,
    scope: brain_metadata::RowScope,
    proposal_id: brain_core::MergeId,
) -> Option<u8> {
    let store = tenant_store_of(fix, scope);
    let rtxn = store.read_txn().unwrap();
    brain_metadata::entity::review::proposal_get(&rtxn, scope, proposal_id)
        .unwrap()
        .map(|p| p.status)
}

/// `scope` says whose entity row this is: an entity id carries no namespace,
/// so the caller has to name the store.
fn merged_into(
    fix: &Fixture,
    scope: brain_metadata::RowScope,
    id: brain_core::EntityId,
) -> Option<brain_core::EntityId> {
    let store = tenant_store_of(fix, scope);
    let rtxn = store.read_txn().unwrap();
    brain_metadata::entity::ops::entity_identity_get(&rtxn, id)
        .unwrap()
        .expect("entity row")
        .merged_into()
}

/// The per-request context `dispatch` stamps for an authenticated caller —
/// the same `(namespace, space)` every handler reads its scope from.
fn admin_ctx(fix: &Fixture, caller: &RequestCaller) -> OpsContext {
    brain_ops::dispatch::build_per_request_ctx(caller, &fix.ctx)
        .expect("per-request ctx")
        .expect("a caller bound to a real space yields an owned ctx")
}

/// Two tenants at one space id each park a proposal under the SAME proposal
/// id. An approve resolves the caller's own proposal and merges only the pair
/// that proposal names; the sibling tenant's proposal stays `Pending` and its
/// entities stay unmerged. A tenant holding no proposal at that id is told the
/// proposal does not exist.
#[test]
fn merge_approve_resolves_only_the_caller_namespaces_proposal() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let acme = fix.intern_namespace("acme");
        let globex = fix.intern_namespace("globex");
        let acme_caller = caller_for("acme");
        let globex_caller = caller_for("globex");

        // Identical names in both tenants — the entity rows are distinct
        // because the name index is scope-keyed, so nothing but the proposal
        // row's owner separates the two merges.
        let acme_source = create_entity(&fix, acme_caller.clone(), [1; 16], "Jon Smith").await;
        let acme_candidate = create_entity(&fix, acme_caller.clone(), [2; 16], "John Smith").await;
        let globex_source = create_entity(&fix, globex_caller.clone(), [3; 16], "Jon Smith").await;
        let globex_candidate =
            create_entity(&fix, globex_caller.clone(), [4; 16], "John Smith").await;
        assert_ne!(acme_source, globex_source);
        assert_ne!(acme_candidate, globex_candidate);

        let proposal_id = brain_core::MergeId::new();
        seed_proposal(
            &fix,
            scope_for(acme),
            proposal_id,
            acme_source,
            acme_candidate,
        );
        seed_proposal(
            &fix,
            scope_for(globex),
            proposal_id,
            globex_source,
            globex_candidate,
        );

        let ack = handle_admin_approve_merge(
            proposal_id,
            brain_core::RequestId::new(),
            &admin_ctx(&fix, &acme_caller),
        )
        .await
        .expect("acme must be able to approve its own proposal");
        assert_eq!(ack.proposal_id, proposal_id.to_bytes());

        assert_eq!(
            proposal_status_in(&fix, scope_for(acme), proposal_id),
            Some(brain_metadata::tables::merge_review_queue::proposal_status::APPROVED),
            "the owner's approve must stamp its own proposal Approved"
        );
        assert_eq!(
            merged_into(&fix, scope_for(acme), acme_source),
            Some(acme_candidate),
            "the owner's approve must merge the pair its proposal names"
        );

        assert_eq!(
            proposal_status_in(&fix, scope_for(globex), proposal_id),
            Some(brain_metadata::tables::merge_review_queue::proposal_status::PENDING),
            "TENANT BREACH: acme's approve resolved globex's proposal at the same id"
        );
        assert_eq!(
            merged_into(&fix, scope_for(globex), globex_source),
            None,
            "TENANT BREACH: acme's approve merged globex's entities"
        );

        // The sibling tenant's reject reaches its own proposal and leaves
        // acme's terminal row alone.
        handle_admin_reject_merge(
            proposal_id,
            brain_core::RequestId::new(),
            &admin_ctx(&fix, &globex_caller),
        )
        .await
        .expect("globex must be able to reject its own proposal");
        assert_eq!(
            proposal_status_in(&fix, scope_for(globex), proposal_id),
            Some(brain_metadata::tables::merge_review_queue::proposal_status::REJECTED),
        );
        assert_eq!(
            proposal_status_in(&fix, scope_for(acme), proposal_id),
            Some(brain_metadata::tables::merge_review_queue::proposal_status::APPROVED),
            "TENANT BREACH: globex's reject overwrote acme's proposal"
        );
        assert_eq!(
            merged_into(&fix, scope_for(globex), globex_source),
            None,
            "a reject must leave the proposed pair unmerged"
        );

        // A third tenant at the same space id holds no proposal at this id.
        let _initech = fix.intern_namespace("initech");
        let err = handle_admin_approve_merge(
            proposal_id,
            brain_core::RequestId::new(),
            &admin_ctx(&fix, &caller_for("initech")),
        )
        .await
        .expect_err("a tenant with no proposal at this id must be refused");
        assert!(
            matches!(
                err,
                brain_ops::OpError::NotFound {
                    what: "merge_proposal",
                    ..
                }
            ),
            "expected a merge_proposal NotFound, got {err:?}"
        );
    })
}

/// A non-system tenant's approve and reject both complete end to end: the
/// handler's pre-check and the apply resolve the proposal in the same
/// `(namespace, space)` scope the resolver parked it under.
#[test]
fn merge_approve_and_reject_land_for_a_non_system_tenant() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let acme = fix.intern_namespace("acme");
        assert_ne!(
            acme,
            brain_core::NamespaceId::SYSTEM,
            "the fixture tenant must not be the reserved system namespace"
        );
        let acme_caller = caller_for("acme");

        let source = create_entity(&fix, acme_caller.clone(), [1; 16], "Jon Smith").await;
        let candidate = create_entity(&fix, acme_caller.clone(), [2; 16], "John Smith").await;
        let approved = brain_core::MergeId::new();
        seed_proposal(&fix, scope_for(acme), approved, source, candidate);

        let ack = handle_admin_approve_merge(
            approved,
            brain_core::RequestId::new(),
            &admin_ctx(&fix, &acme_caller),
        )
        .await
        .expect("a tenant's approve must resolve the proposal it owns");
        assert_eq!(ack.proposal_id, approved.to_bytes());
        assert_ne!(ack.audit_id, [0u8; 16], "an approve records a merge audit");
        assert_eq!(
            proposal_status_in(&fix, scope_for(acme), approved),
            Some(brain_metadata::tables::merge_review_queue::proposal_status::APPROVED),
        );
        assert_eq!(merged_into(&fix, scope_for(acme), source), Some(candidate));

        let reject_source = create_entity(&fix, acme_caller.clone(), [3; 16], "Jo Smith").await;
        let reject_candidate =
            create_entity(&fix, acme_caller.clone(), [4; 16], "Joseph Smith").await;
        let rejected = brain_core::MergeId::new();
        seed_proposal(
            &fix,
            scope_for(acme),
            rejected,
            reject_source,
            reject_candidate,
        );

        handle_admin_reject_merge(
            rejected,
            brain_core::RequestId::new(),
            &admin_ctx(&fix, &acme_caller),
        )
        .await
        .expect("a tenant's reject must resolve the proposal it owns");
        assert_eq!(
            proposal_status_in(&fix, scope_for(acme), rejected),
            Some(brain_metadata::tables::merge_review_queue::proposal_status::REJECTED),
        );
        assert_eq!(
            merged_into(&fix, scope_for(acme), reject_source),
            None,
            "a reject leaves the proposed pair unmerged"
        );
    })
}

/// The pending-proposal listing covers the caller's own scope. Two tenants at
/// one space id each park a proposal; each operator sees exactly its own.
#[test]
fn merge_proposal_listing_covers_only_the_caller_namespace() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let acme = fix.intern_namespace("acme");
        let globex = fix.intern_namespace("globex");
        let acme_caller = caller_for("acme");
        let globex_caller = caller_for("globex");

        let acme_source = create_entity(&fix, acme_caller.clone(), [1; 16], "Jon Smith").await;
        let acme_candidate = create_entity(&fix, acme_caller.clone(), [2; 16], "John Smith").await;
        let globex_source = create_entity(&fix, globex_caller.clone(), [3; 16], "Jon Smith").await;
        let globex_candidate =
            create_entity(&fix, globex_caller.clone(), [4; 16], "John Smith").await;

        let acme_proposal = brain_core::MergeId::new();
        let globex_proposal = brain_core::MergeId::new();
        seed_proposal(
            &fix,
            scope_for(acme),
            acme_proposal,
            acme_source,
            acme_candidate,
        );
        seed_proposal(
            &fix,
            scope_for(globex),
            globex_proposal,
            globex_source,
            globex_candidate,
        );

        let acme_view =
            brain_ops::handlers::admin::merge_review::handle_admin_list_merge_proposals(
                None,
                &admin_ctx(&fix, &acme_caller),
            )
            .await
            .expect("acme lists its own queue");
        assert_eq!(
            acme_view
                .iter()
                .map(|p| p.proposal_id)
                .collect::<Vec<[u8; 16]>>(),
            vec![acme_proposal.to_bytes()],
            "TENANT BREACH: acme's pending listing is not exactly its own proposal"
        );

        let globex_view =
            brain_ops::handlers::admin::merge_review::handle_admin_list_merge_proposals(
                None,
                &admin_ctx(&fix, &globex_caller),
            )
            .await
            .expect("globex lists its own queue");
        assert_eq!(
            globex_view
                .iter()
                .map(|p| p.proposal_id)
                .collect::<Vec<[u8; 16]>>(),
            vec![globex_proposal.to_bytes()],
            "TENANT BREACH: globex's pending listing is not exactly its own proposal"
        );
    })
}

/// The three merge-review verbs are reachable over the wire: each
/// `RequestBody` variant routes through `dispatch` to its handler and comes
/// back as its own `ResponseBody`. A listing sees the parked proposal, an
/// approve merges the pair that proposal names, and a reject stamps a second
/// proposal without touching its entities.
///
/// The cases above prove whose proposal a verb resolves; this one proves an
/// operator can issue the verb at all.
#[test]
fn merge_review_verbs_are_reachable_through_dispatch() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let acme = fix.intern_namespace("acme");
        let caller = caller_for("acme");

        let source = create_entity(&fix, caller.clone(), [1; 16], "Jon Smith").await;
        let candidate = create_entity(&fix, caller.clone(), [2; 16], "John Smith").await;
        let approved = brain_core::MergeId::new();
        seed_proposal(&fix, scope_for(acme), approved, source, candidate);

        // `limit: 0` is the server default — the path an operator client takes.
        let outcome = dispatch(
            RequestBody::AdminListMergeProposals(AdminListMergeProposalsRequest { limit: 0 }),
            caller.clone(),
            &fix.ctx,
        )
        .await
        .expect("ADMIN_LIST_MERGE_PROPOSALS must dispatch");
        match single_body(outcome) {
            ResponseBody::AdminListMergeProposals(AdminListMergeProposalsResponse {
                proposals,
            }) => {
                assert_eq!(
                    proposals
                        .iter()
                        .map(|p| p.proposal_id)
                        .collect::<Vec<[u8; 16]>>(),
                    vec![approved.to_bytes()],
                    "the listing must carry the parked proposal and nothing else"
                );
            }
            other => panic!("expected AdminListMergeProposals response, got {other:?}"),
        }

        let outcome = dispatch(
            RequestBody::AdminApproveMerge(AdminApproveMergeRequest {
                proposal_id: approved.to_bytes(),
                request_id: [0x11; 16],
            }),
            caller.clone(),
            &fix.ctx,
        )
        .await
        .expect("ADMIN_APPROVE_MERGE must dispatch");
        match single_body(outcome) {
            ResponseBody::AdminApproveMerge(AdminApproveMergeResponse {
                proposal_id,
                audit_id,
            }) => {
                assert_eq!(proposal_id, approved.to_bytes());
                assert_ne!(audit_id, [0u8; 16], "an approve records a merge audit");
            }
            other => panic!("expected AdminApproveMerge response, got {other:?}"),
        }
        assert_eq!(
            proposal_status_in(&fix, scope_for(acme), approved),
            Some(brain_metadata::tables::merge_review_queue::proposal_status::APPROVED),
        );
        assert_eq!(merged_into(&fix, scope_for(acme), source), Some(candidate));

        // A second proposal, so the reject decides a Pending row rather than
        // one the approve above already stamped terminal.
        let reject_source = create_entity(&fix, caller.clone(), [3; 16], "Jo Smith").await;
        let reject_candidate = create_entity(&fix, caller.clone(), [4; 16], "Joseph Smith").await;
        let rejected = brain_core::MergeId::new();
        seed_proposal(
            &fix,
            scope_for(acme),
            rejected,
            reject_source,
            reject_candidate,
        );

        let outcome = dispatch(
            RequestBody::AdminRejectMerge(AdminRejectMergeRequest {
                proposal_id: rejected.to_bytes(),
                // Distinct from the approve's: the request id is the writer's
                // idempotency key, and a repeat would read as a retry.
                request_id: [0x22; 16],
            }),
            caller.clone(),
            &fix.ctx,
        )
        .await
        .expect("ADMIN_REJECT_MERGE must dispatch");
        match single_body(outcome) {
            ResponseBody::AdminRejectMerge(AdminRejectMergeResponse { proposal_id }) => {
                assert_eq!(proposal_id, rejected.to_bytes());
            }
            other => panic!("expected AdminRejectMerge response, got {other:?}"),
        }
        assert_eq!(
            proposal_status_in(&fix, scope_for(acme), rejected),
            Some(brain_metadata::tables::merge_review_queue::proposal_status::REJECTED),
        );
        assert_eq!(
            merged_into(&fix, scope_for(acme), reject_source),
            None,
            "a reject leaves the proposed pair unmerged"
        );
    })
}
