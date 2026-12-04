//! Delegated transactions: a txn begun with `act_as` commits every buffered
//! write under the delegated `(namespace, space)`, not the identity of the
//! connection that happens to issue the commit.
//!
//! This is the transaction analogue of the direct delegated-write path
//! (ENCODE with `act_as`). The delegation is fixed at `TXN_BEGIN`; `TXN_COMMIT`
//! carries no `act_as` of its own and arrives under the connection principal's
//! own identity, yet the buffered writes must still land under the delegated
//! identity. Without the fix a delegated txn would commit its rows under the
//! committing connection's identity — a tenancy breach for the shared-pool
//! gateway model, where one service principal opens txns on behalf of many
//! tenants.
//!
//! The test drives the real `dispatch` → handler path with two distinct
//! identities on ONE connection:
//!   - BEGIN runs as the delegated identity ("acme") — modeling the effective
//!     caller the server materializes from an authorized `act_as`.
//!   - ENCODE (buffered) and COMMIT run as the connection's own identity
//!     ("gateway"), proving the committed row's placement is governed by the
//!     begin-time delegation and nothing else.
//!
//! It then asserts, straight from redb, that the committed row is stamped with
//! the delegated namespace + space (not the gateway's), and that a same-tenant
//! `MEMORY_LIST` as the delegated identity finds it while one as the gateway
//! identity does not.

#![cfg(target_os = "linux")]

use redb::ReadableTable;
use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::aids::hype::{hype_has_vectors, hype_vector_put};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body, tenant_store_for};
use brain_ops::{dispatch, DispatchOutcome, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{EncodeRequest, ForgetMode, ForgetRequest, RequestBody};
use brain_protocol::envelope::response::{
    EncodeResponse, ResponseBody, TxnBeginResponse, TxnCommitResponse,
};
use brain_protocol::{
    ActAs, MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListTimeAxisWire,
    TxnBeginRequest, TxnCommitRequest,
};

// ---------------------------------------------------------------------------
// Mock dispatcher (text-driven deterministic vectors; same as the sibling
// tenancy proofs).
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

// The one physical connection every op in the delegated txn rides.
const CONN: [u8; 16] = [0x5A; 16];
// The delegated identity ("acme") the txn is begun as.
const ACME_SPACE: [u8; 16] = [0xC1; 16];
// The connection principal's own identity ("gateway"), under which COMMIT and
// the buffered ENCODE actually run.
const GATEWAY_SPACE: [u8; 16] = [0x67; 16];

/// A caller bound to `(namespace, space)` on connection [`CONN`]. Modeling the
/// server's effective caller: BEGIN uses `caller("acme", ACME_SPACE)`, the
/// delegated identity; COMMIT/ENCODE use `caller("gateway", GATEWAY_SPACE)`,
/// the connection's own identity.
fn caller(namespace: &str, space_bytes: [u8; 16]) -> RequestCaller {
    let space = brain_core::SpaceId(uuid::Uuid::from_bytes(space_bytes));
    RequestCaller::from_scope(
        space,
        [0u8; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        namespace.to_string(),
        brain_metadata::api_keys::bits::STANDARD_SPACE,
    )
    .with_session_id(CONN)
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
fn delegated_commit_forget_removes_only_delegated_hype_aids() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let txn_id = [0x08; 16];
        let (acme_ns, gateway_ns) = {
            let wtxn = fix.metadata.write_txn().unwrap();
            let acme =
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, "acme", 0).unwrap();
            let gateway =
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, "gateway", 0).unwrap();
            wtxn.commit().unwrap();
            (acme, gateway)
        };
        assert_ne!(acme_ns, gateway_ns);

        let encoded = dispatch(
            RequestBody::Encode(EncodeRequest {
                text: "Acme memory with HyPE question vectors".into(),
                session_id: 1,
                request_id: [0x21; 16],
                txn_id: None,
                occurred_at_unix_nanos: None,
                act_as: None,
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            }),
            caller("acme", ACME_SPACE),
            &fix.ctx,
        )
        .await
        .unwrap();
        let ResponseBody::Encode(EncodeResponse { memory_id, .. }) = single_body(encoded) else {
            panic!("expected Encode response");
        };
        let memory_id = brain_core::MemoryId::from(memory_id);
        let acme_store = tenant_store_for(&fix.ctx, acme_ns);
        let gateway_store = tenant_store_for(&fix.ctx, gateway_ns);
        let acme_aids = acme_store.aids().unwrap();
        let gateway_aids = gateway_store.aids().unwrap();
        for aids in [acme_aids, gateway_aids] {
            let wtxn = aids.write_txn().unwrap();
            hype_vector_put(&wtxn, memory_id, 0, &[1.0; VECTOR_DIM]).unwrap();
            wtxn.commit().unwrap();
            assert!(hype_has_vectors(&aids.read_txn().unwrap(), memory_id).unwrap());
        }

        unwrap_begin(
            dispatch(
                RequestBody::TxnBegin(TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 60,
                    act_as: Some(ActAs {
                        namespace: "acme".into(),
                        space: "acme:main".into(),
                        subject: String::new(),
                        grant: brain_metadata::api_keys::bits::STANDARD_SPACE,
                    }),
                }),
                caller("acme", ACME_SPACE),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let forgotten = dispatch(
            RequestBody::Forget(ForgetRequest {
                memory_id: memory_id.raw(),
                mode: ForgetMode::Soft,
                request_id: [0x22; 16],
                txn_id: Some(txn_id),
                act_as: None,
            }),
            caller("acme", ACME_SPACE),
            &fix.ctx,
        )
        .await
        .unwrap();
        let ResponseBody::Forget(forgotten) = single_body(forgotten) else {
            panic!("expected Forget response");
        };
        assert_eq!(forgotten.memory_id, memory_id.raw());
        assert!(!forgotten.was_already_forgotten);
        assert!(hype_has_vectors(&acme_aids.read_txn().unwrap(), memory_id).unwrap());

        let commit = || async {
            unwrap_commit(
                dispatch(
                    RequestBody::TxnCommit(TxnCommitRequest { txn_id }),
                    caller("gateway", GATEWAY_SPACE),
                    &fix.ctx,
                )
                .await
                .unwrap(),
            )
        };
        let committed = commit().await;
        assert_eq!(committed.txn_id, txn_id);
        assert_eq!(committed.operations_applied, 1);
        {
            let rtxn = acme_store.read_txn().unwrap();
            let table = rtxn.open_table(MEMORIES_TABLE).unwrap();
            let row = table.get(memory_id.to_be_bytes()).unwrap().unwrap().value();
            assert!(!row.is_active());
        }
        assert!(!hype_has_vectors(&acme_aids.read_txn().unwrap(), memory_id).unwrap());
        assert!(hype_has_vectors(&gateway_aids.read_txn().unwrap(), memory_id).unwrap());

        let replayed = commit().await;
        assert_eq!(replayed.txn_id, committed.txn_id);
        assert_eq!(replayed.operations_applied, committed.operations_applied);
        assert_eq!(
            replayed.committed_at_unix_nanos,
            committed.committed_at_unix_nanos
        );
        assert!(!hype_has_vectors(&acme_aids.read_txn().unwrap(), memory_id).unwrap());
        assert!(hype_has_vectors(&gateway_aids.read_txn().unwrap(), memory_id).unwrap());
    });
}

#[test]
fn txn_begun_with_act_as_commits_under_delegated_identity() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let txn_id = [0x7u8; 16];

        // Intern both namespaces up front so we can compare the stored row's
        // id and prove it carries the delegated ("acme") one, not "gateway".
        let (acme_ns, gateway_ns) = {
            let wtxn = fix.metadata.write_txn().unwrap();
            let acme =
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, "acme", 0).unwrap();
            let gateway =
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, "gateway", 0).unwrap();
            wtxn.commit().unwrap();
            (acme, gateway)
        };
        assert_ne!(acme_ns, gateway_ns, "the two tenants must be distinct");

        // BEGIN as the delegated identity, carrying an `act_as`. In the live
        // server R1/R2 authorization runs before the handler and the effective
        // caller is already materialized; here the delegated caller stands in
        // for that materialized identity, and `act_as: Some(..)` is what tells
        // the handler to freeze it on the txn entry.
        let _ = unwrap_begin(
            dispatch(
                RequestBody::TxnBegin(TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 60,
                    act_as: Some(ActAs {
                        namespace: "acme".into(),
                        space: "acme:main".into(),
                        subject: String::new(),
                        // Delegation has no floor, so a delegation that
                        // drives ordinary tenant work names the standard set.
                        grant: brain_metadata::api_keys::bits::STANDARD_SPACE,
                    }),
                }),
                caller("acme", ACME_SPACE),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        // ENCODE inside the txn AS THE CONNECTION'S OWN identity (gateway),
        // with no `act_as` of its own. The buffered write's final placement
        // must come from the begin-time delegation, not this caller.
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
                caller("gateway", GATEWAY_SPACE),
                &fix.ctx,
            )
            .await
            .unwrap(),
        ) {
            ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
            other => panic!("expected Encode, got {other:?}"),
        };

        // COMMIT AS THE CONNECTION'S OWN identity (gateway) — TXN_COMMIT never
        // carries an `act_as`. The write must nonetheless land under "acme".
        let _ = unwrap_commit(
            dispatch(
                RequestBody::TxnCommit(TxnCommitRequest { txn_id }),
                caller("gateway", GATEWAY_SPACE),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        // (1) The stored row is stamped with the DELEGATED namespace + space.
        let id_bytes = memory_id.to_be_bytes();
        {
            // The delegated namespace owns the row, so its own store is where
            // the row is; the shard store holds only the registry.
            let acme_store = brain_ops::test_support::tenant_store_for(&fix.ctx, acme_ns);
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
                "delegated txn must commit under the act_as namespace (acme), not the committing connection's (gateway)"
            );
            assert_ne!(
                row.namespace_id,
                gateway_ns.raw(),
                "delegated txn must NOT commit under the committing connection's namespace"
            );
            assert_eq!(
                row.space_id_bytes, ACME_SPACE,
                "delegated txn must commit into the act_as space, not the connection's own"
            );
        }

        // (2) A MEMORY_LIST as the delegated identity finds it; one as the
        //     gateway identity does not — end-to-end tenant scoping.
        let list_as = |c: RequestCaller| async {
            match single_body(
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
                    c,
                    &fix.ctx,
                )
                .await
                .unwrap(),
            ) {
                ResponseBody::MemoryList(frame) => frame
                    .items
                    .iter()
                    .map(|it| it.memory_id)
                    .collect::<Vec<_>>(),
                other => panic!("expected MemoryList, got {other:?}"),
            }
        };

        let acme_ids = list_as(caller("acme", ACME_SPACE)).await;
        assert!(
            acme_ids.contains(&memory_id),
            "delegated identity's MEMORY_LIST must find the txn-committed memory"
        );

        let gateway_ids = list_as(caller("gateway", GATEWAY_SPACE)).await;
        assert!(
            !gateway_ids.contains(&memory_id),
            "the committing connection's own identity must NOT see the delegated write"
        );
    });
}
