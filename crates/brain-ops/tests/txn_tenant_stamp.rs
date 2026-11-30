//! W2 regression: a write committed inside a transaction must be stamped
//! with the CALLER's namespace, not the reserved system namespace.
//!
//! `TXN_COMMIT` builds one multi-phase `Write` from the buffered ops and
//! submits it through the unified writer. That builder must thread the
//! authenticated caller's namespace onto the `Write` exactly like the
//! plain (non-txn) ENCODE path does; otherwise every row a transaction
//! produces lands under `NamespaceId::SYSTEM` and becomes invisible to a
//! same-tenant read (and cross-visible to others).
//!
//! This drives the real `dispatch` → handler path (TxnBegin → Encode with
//! a txn id → TxnCommit) as a namespaced caller, then proves both:
//!   1. the stored memory row's `namespace_id` equals the caller's
//!      namespace (not SYSTEM), read straight from redb; and
//!   2. a same-tenant `MEMORY_LIST` finds the memory.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, DispatchOutcome, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{
    EdgeKindWire, EncodeRequest, LinkRequest, RequestBody, UnlinkRequest,
};
use brain_protocol::envelope::response::{
    EncodeResponse, LinkResponse, ResponseBody, TxnBeginResponse, TxnCommitResponse, UnlinkResponse,
};
use brain_protocol::{
    MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListTimeAxisWire,
    TxnBeginRequest, TxnCommitRequest,
};

// ---------------------------------------------------------------------------
// Mock dispatcher (text-driven deterministic vectors; same as the sibling
// isolation proofs).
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
    metadata: SharedMetadataDb,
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
    let ctx = brain_ops::test_support::ops_context_for_tests(executor, tempdir.path());
    std::mem::forget(tempdir);
    Fixture { ctx, metadata }
}

const ACME_SPACE: [u8; 16] = [0xC1; 16];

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

fn unwrap_begin(r: DispatchOutcome) -> TxnBeginResponse {
    match single_body(r) {
        ResponseBody::TxnBegin(b) => b,
        other => panic!("expected TxnBegin, got {other:?}"),
    }
}

fn unwrap_commit(r: DispatchOutcome) -> TxnCommitResponse {
    match single_body(r) {
        ResponseBody::TxnCommit(c) => c,
        other => panic!("expected TxnCommit, got {other:?}"),
    }
}

#[test]
fn txn_committed_memory_is_stamped_with_caller_namespace() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let c = || caller("acme", ACME_SPACE);
        let txn_id = [0x7u8; 16];

        // Resolve the caller's interned namespace id up front so we can
        // compare the stored row against it.
        let acme_ns = {
            let wtxn = fix.metadata.write_txn().unwrap();
            let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, "acme", 0).unwrap();
            wtxn.commit().unwrap();
            id
        };
        assert_ne!(
            acme_ns,
            brain_core::NamespaceId::SYSTEM,
            "test namespace must not be the system namespace"
        );

        // TxnBegin.
        let _ = unwrap_begin(
            dispatch(
                RequestBody::TxnBegin(TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 60,
                    act_as: None,
                }),
                c(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        // Encode inside the transaction.
        let memory_id = match single_body(
            dispatch(
                RequestBody::Encode(EncodeRequest {
                    text: "the acme deployment shipped on friday".into(),
                    session_id: 1,
                    request_id: [0x11; 16],
                    txn_id: Some(txn_id),
                    occurred_at_unix_nanos: None,
                    act_as: None,
                    wait: brain_protocol::WaitMode::Ack,
                    allow_duplicates: false,
                }),
                c(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        ) {
            ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
            other => panic!("expected Encode, got {other:?}"),
        };

        // TxnCommit — this is the path W2 fixes.
        let _ = unwrap_commit(
            dispatch(
                RequestBody::TxnCommit(TxnCommitRequest { txn_id }),
                c(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        // (1) The stored row carries the caller namespace, not SYSTEM. Read
        // the store of the space the id names: the shard store holds the
        // registry the intern above wrote and no tenant's rows.
        let id_bytes = memory_id.to_be_bytes();
        let acme_store = brain_ops::test_support::store_of_memory(
            &fix.ctx,
            brain_core::MemoryId::from(memory_id),
        );
        let rtxn = acme_store.read_txn().unwrap();
        let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row: MemoryMetadata = t
            .get(&id_bytes)
            .unwrap()
            .expect("committed memory row present")
            .value();
        assert_eq!(
            row.namespace_id,
            acme_ns.raw(),
            "txn-committed memory must be stamped with the caller namespace, not SYSTEM"
        );
        assert_ne!(
            row.namespace_id,
            brain_core::NamespaceId::SYSTEM.raw(),
            "txn-committed memory must not land under the system namespace"
        );
        drop(rtxn);

        // (2) A same-tenant MEMORY_LIST finds it.
        let list = match single_body(
            dispatch(
                RequestBody::MemoryList(MemoryListRequest {
                    sort: MemoryListSortWire::Created,
                    dir: MemoryListDirWire::Desc,
                    limit: 50,
                    cursor: Vec::new(),
                    kinds: Vec::new(),
                    include_tombstoned: false,
                    time_axis: MemoryListTimeAxisWire::Created,
                    from_unix_nanos: 0,
                    to_unix_nanos: 0,
                    salience_min: 0.0,
                    salience_max: 1.0,
                    text_contains: String::new(),
                    act_as: None,
                }),
                c(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        ) {
            ResponseBody::MemoryList(frame) => frame,
            other => panic!("expected MemoryList, got {other:?}"),
        };
        assert!(
            list.items.iter().any(|it| it.memory_id == memory_id),
            "same-tenant MEMORY_LIST must find the txn-committed memory"
        );
    });
}

// ---------------------------------------------------------------------------
// The same tenant wall, inside a transaction.
//
// Both callers below carry ONE space id and differ only in namespace, which
// is the shape that makes a space-only owner check look correct. TXN_COMMIT
// threads the caller's namespace onto the committed `Write`, so the apply
// guard sees both halves; the in-txn preview must answer on the same terms,
// or `removed` becomes an oracle over another tenant's graph.
// ---------------------------------------------------------------------------

async fn begin(fix: &Fixture, who: RequestCaller, txn_id: [u8; 16]) {
    let _ = unwrap_begin(
        dispatch(
            RequestBody::TxnBegin(TxnBeginRequest {
                txn_id,
                timeout_seconds: 60,
                act_as: None,
            }),
            who,
            &fix.ctx,
        )
        .await
        .unwrap(),
    );
}

async fn commit(fix: &Fixture, who: RequestCaller, txn_id: [u8; 16]) {
    let _ = unwrap_commit(
        dispatch(
            RequestBody::TxnCommit(TxnCommitRequest { txn_id }),
            who,
            &fix.ctx,
        )
        .await
        .unwrap(),
    );
}

async fn encode_in_txn(
    fix: &Fixture,
    who: RequestCaller,
    txn_id: [u8; 16],
    request_id: [u8; 16],
    text: &str,
) -> u128 {
    match single_body(
        dispatch(
            RequestBody::Encode(EncodeRequest {
                text: text.into(),
                session_id: 1,
                request_id,
                txn_id: Some(txn_id),
                occurred_at_unix_nanos: None,
                act_as: None,
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            }),
            who,
            &fix.ctx,
        )
        .await
        .unwrap(),
    ) {
        ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
        other => panic!("expected Encode, got {other:?}"),
    }
}

async fn link_in_txn(
    fix: &Fixture,
    who: RequestCaller,
    txn_id: [u8; 16],
    source: u128,
    target: u128,
    request_id: [u8; 16],
) -> Result<LinkResponse, brain_ops::OpError> {
    let outcome = dispatch(
        RequestBody::Link(LinkRequest {
            source,
            target,
            kind: EdgeKindWire::Caused,
            weight: 0.5,
            request_id,
            txn_id: Some(txn_id),
            act_as: None,
        }),
        who,
        &fix.ctx,
    )
    .await?;
    match single_body(outcome) {
        ResponseBody::Link(r) => Ok(r),
        other => panic!("expected Link, got {other:?}"),
    }
}

async fn unlink_in_txn(
    fix: &Fixture,
    who: RequestCaller,
    txn_id: [u8; 16],
    source: u128,
    target: u128,
    request_id: [u8; 16],
) -> UnlinkResponse {
    match single_body(
        dispatch(
            RequestBody::Unlink(UnlinkRequest {
                source,
                target,
                kind: EdgeKindWire::Caused,
                request_id,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            who,
            &fix.ctx,
        )
        .await
        .unwrap(),
    ) {
        ResponseBody::Unlink(r) => r,
        other => panic!("expected Unlink, got {other:?}"),
    }
}

/// An edge belongs to the space whose memories it joins, so the read follows
/// `namespace`'s store for the callers' shared space rather than the shard
/// store.
fn edge_present(fix: &Fixture, namespace: &str, source: u128, target: u128) -> bool {
    let store = brain_ops::test_support::space_store_named(&fix.ctx, namespace, ACME_SPACE);
    let rtxn = store.read_txn().unwrap();
    brain_metadata::tables::edge::edge_get(
        &rtxn,
        brain_core::NodeRef::Memory(brain_core::MemoryId::from(source)),
        brain_core::EdgeKindRef::Builtin(brain_core::EdgeKind::Caused),
        brain_core::NodeRef::Memory(brain_core::MemoryId::from(target)),
        brain_metadata::tables::edge::zero_disambiguator(),
    )
    .unwrap()
    .is_some()
}

#[test]
fn txn_link_and_unlink_stay_inside_the_owning_namespace() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        for ns in ["acme", "globex"] {
            let wtxn = fix.metadata.write_txn().unwrap();
            brain_metadata::namespace::namespace_intern_or_get(&wtxn, ns, 0).unwrap();
            wtxn.commit().unwrap();
        }
        // One space id, two tenants.
        let acme = || caller("acme", ACME_SPACE);
        let globex = || caller("globex", ACME_SPACE);

        // acme encodes two memories in a transaction.
        begin(&fix, acme(), [1; 16]).await;
        let m1 = encode_in_txn(&fix, acme(), [1; 16], [0x11; 16], "acme alpha").await;
        let m2 = encode_in_txn(&fix, acme(), [1; 16], [0x12; 16], "acme beta").await;
        commit(&fix, acme(), [1; 16]).await;

        // acme links them in a transaction.
        begin(&fix, acme(), [2; 16]).await;
        link_in_txn(&fix, acme(), [2; 16], m1, m2, [0x21; 16])
            .await
            .expect("acme may link its own memories in a txn");
        commit(&fix, acme(), [2; 16]).await;
        assert!(
            edge_present(&fix, "acme", m1, m2),
            "the owner's in-txn LINK must create the edge"
        );

        // globex cannot link acme's memories: the endpoints read as absent.
        begin(&fix, globex(), [3; 16]).await;
        let err = link_in_txn(&fix, globex(), [3; 16], m1, m2, [0x31; 16])
            .await
            .expect_err("globex must not link acme's memories in a txn");
        assert!(
            matches!(err, brain_ops::OpError::NotFound { .. }),
            "a foreign endpoint must read as absent, got {err:?}"
        );
        commit(&fix, globex(), [3; 16]).await;

        // globex cannot unlink acme's edge, and the preview tells it only
        // what it would be told about an edge that does not exist.
        begin(&fix, globex(), [4; 16]).await;
        let foreign = unlink_in_txn(&fix, globex(), [4; 16], m1, m2, [0x41; 16]).await;
        assert!(
            !foreign.removed,
            "a foreign in-txn UNLINK must report nothing removed"
        );
        commit(&fix, globex(), [4; 16]).await;
        assert!(
            edge_present(&fix, "acme", m1, m2),
            "TENANT BREACH: globex's in-txn UNLINK removed acme's edge"
        );

        // The owner tears its own edge down.
        begin(&fix, acme(), [5; 16]).await;
        let own = unlink_in_txn(&fix, acme(), [5; 16], m1, m2, [0x51; 16]).await;
        assert!(
            own.removed,
            "the owner's in-txn UNLINK must remove the edge"
        );
        commit(&fix, acme(), [5; 16]).await;
        assert!(
            !edge_present(&fix, "acme", m1, m2),
            "the owner's in-txn UNLINK must remove the edge"
        );
    });
}
