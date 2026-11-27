//! Integration tests for `handle_link` / `handle_unlink`.
//!
//! Drives the full pipeline:
//!   dispatcher → handle_link/unlink → RealWriterHandle →
//!   redb edges_out + edges_in + memory edge-count denorms.
//!
//! Also pins the **encode flow**: inline
//! encode-edges now actually land in `edges_out` / `edges_in`. Prior
//! versions of the writer reported `EdgeOutcome::Inserted` but never
//! opened the edge tables — this file verifies the new behaviour.

use std::sync::Arc;

use brain_core::{EdgeKind as CoreEdgeKind, MemoryId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::tables::edge::edge_get;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, DispatchOutcome, ErrorCode, OpError, OpsContext, RealWriterHandle};
use brain_planner::{ExecutorContext, SharedMetadataDb, WriterHandle};
use brain_protocol::envelope::request::{
    EdgeKindWire, EncodeRequest, LinkRequest, RequestBody, UnlinkRequest,
};
use brain_protocol::envelope::response::{
    EncodeResponse, LinkResponse, ResponseBody, UnlinkResponse,
};

// ---------------------------------------------------------------------------
// Fixture.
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
    _tempdir: tempfile::TempDir,
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let db_path = tempdir.path().join("metadata.redb");
    let metadata: SharedMetadataDb = Arc::new(MetadataDb::open(&db_path).unwrap());

    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
        shared,
        hnsw_writer,
        metadata.clone(),
        tempdir.path(),
    );
    let ctx = brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor);
    // The store the LINK lands in: edges and memory rows belong to the
    // caller's namespace, not to the shard.
    let metadata = brain_ops::test_support::default_tenant_store(&ctx);
    Fixture {
        ctx,
        metadata,
        _tempdir: tempdir,
    }
}

fn encode_req(request_id: [u8; 16], text: &str) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id: 42,
        request_id,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

fn link_req(
    source: u128,
    target: u128,
    kind: EdgeKindWire,
    weight: f32,
    request_id: [u8; 16],
) -> LinkRequest {
    LinkRequest {
        source,
        target,
        kind,
        weight,
        request_id,
        txn_id: None,
        act_as: None,
    }
}

fn unlink_req(
    source: u128,
    target: u128,
    kind: EdgeKindWire,
    request_id: [u8; 16],
) -> UnlinkRequest {
    UnlinkRequest {
        source,
        target,
        kind,
        request_id,
        txn_id: None,
        act_as: None,
    }
}

async fn encode(fix: &Fixture, request_id: [u8; 16], text: &str) -> u128 {
    let req = encode_req(request_id, text);
    let outcome = dispatch(
        RequestBody::Encode(req),
        brain_ops::RequestCaller::for_tests(),
        &fix.ctx,
    )
    .await
    .unwrap();
    match single_body(outcome) {
        ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
        other => panic!("expected Encode response, got {other:?}"),
    }
}

fn unwrap_link(outcome: DispatchOutcome) -> LinkResponse {
    match single_body(outcome) {
        ResponseBody::Link(r) => r,
        other => panic!("expected ResponseBody::Link, got {other:?}"),
    }
}

fn unwrap_unlink(outcome: DispatchOutcome) -> UnlinkResponse {
    match single_body(outcome) {
        ResponseBody::Unlink(r) => r,
        other => panic!("expected ResponseBody::Unlink, got {other:?}"),
    }
}

fn edge_exists(fix: &Fixture, source: u128, kind: CoreEdgeKind, target: u128) -> bool {
    let rtxn = fix.metadata.read_txn().unwrap();
    edge_get(
        &rtxn,
        brain_core::NodeRef::Memory(MemoryId::from(source)),
        brain_core::EdgeKindRef::Builtin(kind),
        brain_core::NodeRef::Memory(MemoryId::from(target)),
        brain_metadata::tables::edge::zero_disambiguator(),
    )
    .unwrap()
    .is_some()
}

fn edge_counts(fix: &Fixture, memory_id: u128) -> (u32, u32) {
    let rtxn = fix.metadata.read_txn().unwrap();
    let table = rtxn.open_table(MEMORIES_TABLE).unwrap();
    let access = table
        .get(MemoryId::from(memory_id).to_be_bytes())
        .unwrap()
        .unwrap();
    let meta = access.value();
    (meta.edges_out_count, meta.edges_in_count)
}

// ===========================================================================
// LINK
// ===========================================================================

#[test]
fn link_inserts_edge_and_bumps_counts() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let b = encode(&fix, [2; 16], "beta").await;

        let resp = unwrap_link(
            dispatch(
                RequestBody::Link(link_req(a, b, EdgeKindWire::Caused, 0.7, [10; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(resp.source, a);
        assert_eq!(resp.target, b);
        assert!(!resp.already_existed);
        assert!((resp.weight - 0.7).abs() < 1e-6);

        // Edge actually present.
        assert!(edge_exists(&fix, a, CoreEdgeKind::Caused, b));

        // Counts bumped on both endpoints.
        let (a_out, _a_in) = edge_counts(&fix, a);
        let (_b_out, b_in) = edge_counts(&fix, b);
        assert_eq!(a_out, 1);
        assert_eq!(b_in, 1);
    })
}

#[test]
fn link_replays_same_request_id() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let b = encode(&fix, [2; 16], "beta").await;

        let req = link_req(a, b, EdgeKindWire::Caused, 0.5, [10; 16]);
        let first = unwrap_link(
            dispatch(
                RequestBody::Link(req.clone()),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let second = unwrap_link(
            dispatch(
                RequestBody::Link(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(first.source, second.source);
        assert_eq!(first.target, second.target);
        assert!((first.weight - second.weight).abs() < 1e-6);
        // The denormalized count must not double-bump.
        assert_eq!(edge_counts(&fix, a).0, 1);
    })
}

#[test]
fn link_overwrite_with_new_request_id_marks_already_existed() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let b = encode(&fix, [2; 16], "beta").await;

        let r1 = unwrap_link(
            dispatch(
                RequestBody::Link(link_req(a, b, EdgeKindWire::Caused, 0.5, [10; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!r1.already_existed);

        // Second LINK with a NEW request_id overwrites weight; already_existed=true.
        let r2 = unwrap_link(
            dispatch(
                RequestBody::Link(link_req(a, b, EdgeKindWire::Caused, 0.9, [11; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(r2.already_existed);
        assert!((r2.weight - 0.9).abs() < 1e-6);
        // No double-count.
        assert_eq!(edge_counts(&fix, a).0, 1);
    })
}

#[test]
fn link_conflict_on_request_id_reuse_with_different_target() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let b = encode(&fix, [2; 16], "beta").await;
        let c = encode(&fix, [3; 16], "gamma").await;

        let _ = dispatch(
            RequestBody::Link(link_req(a, b, EdgeKindWire::Caused, 0.5, [10; 16])),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();

        let err = dispatch(
            RequestBody::Link(link_req(a, c, EdgeKindWire::Caused, 0.5, [10; 16])),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::Conflict);
    })
}

#[test]
fn link_missing_target_returns_not_found() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let phantom: u128 = 0xDEAD_BEEF_DEAD_BEEF_0000_0000_0000_0000;

        let err = dispatch(
            RequestBody::Link(link_req(a, phantom, EdgeKindWire::Caused, 0.5, [10; 16])),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, OpError::NotFound { .. }));
        assert_eq!(err.error_code(), ErrorCode::NotFound);
    })
}

#[test]
fn link_invalid_weight_returns_invalid_request() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let b = encode(&fix, [2; 16], "beta").await;

        let err = dispatch(
            RequestBody::Link(link_req(a, b, EdgeKindWire::Caused, 1.5, [10; 16])),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
    })
}

#[test]
fn link_contradicts_allows_negative_weight() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let b = encode(&fix, [2; 16], "beta").await;

        let resp = unwrap_link(
            dispatch(
                RequestBody::Link(link_req(a, b, EdgeKindWire::Contradicts, -0.7, [10; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!((resp.weight + 0.7).abs() < 1e-6);
    })
}

// ===========================================================================
// UNLINK
// ===========================================================================

#[test]
fn unlink_removes_existing_edge_and_decrements_counts() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let b = encode(&fix, [2; 16], "beta").await;
        let _ = dispatch(
            RequestBody::Link(link_req(a, b, EdgeKindWire::Caused, 0.5, [10; 16])),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();
        assert_eq!(edge_counts(&fix, a).0, 1);

        let resp = unwrap_unlink(
            dispatch(
                RequestBody::Unlink(unlink_req(a, b, EdgeKindWire::Caused, [20; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(resp.removed);
        assert!(!edge_exists(&fix, a, CoreEdgeKind::Caused, b));
        let (a_out, _) = edge_counts(&fix, a);
        let (_, b_in) = edge_counts(&fix, b);
        assert_eq!(a_out, 0);
        assert_eq!(b_in, 0);
    })
}

#[test]
fn unlink_non_existent_edge_returns_false_not_error() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let b = encode(&fix, [2; 16], "beta").await;

        let resp = unwrap_unlink(
            dispatch(
                RequestBody::Unlink(unlink_req(a, b, EdgeKindWire::Caused, [20; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!resp.removed);
    })
}

#[test]
fn unlink_idempotent_replay() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let b = encode(&fix, [2; 16], "beta").await;
        let _ = dispatch(
            RequestBody::Link(link_req(a, b, EdgeKindWire::Caused, 0.5, [10; 16])),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();

        let req = unlink_req(a, b, EdgeKindWire::Caused, [20; 16]);
        let first = unwrap_unlink(
            dispatch(
                RequestBody::Unlink(req.clone()),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let second = unwrap_unlink(
            dispatch(
                RequestBody::Unlink(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(first.removed);
        // Replay must return the same outcome; counts must not double-decrement.
        assert_eq!(first.removed, second.removed);
        assert_eq!(edge_counts(&fix, a).0, 0);
    })
}

#[test]
fn unlink_conflict_on_request_id_reuse_with_different_target() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [1; 16], "alpha").await;
        let b = encode(&fix, [2; 16], "beta").await;
        let c = encode(&fix, [3; 16], "gamma").await;

        let _ = dispatch(
            RequestBody::Unlink(unlink_req(a, b, EdgeKindWire::Caused, [20; 16])),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();

        let err = dispatch(
            RequestBody::Unlink(unlink_req(a, c, EdgeKindWire::Caused, [20; 16])),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::Conflict);
    })
}

// ===========================================================================
// Encode-inline edge insertion
// ===========================================================================
//
// ENCODE no longer carries client edges (the `edges` field is gone) —
// edge derivation is the auto/temporal-edge workers' job now. The old
// `encode_inline_edges_actually_land_in_redb` test exercised that
// removed capability and has been deleted. Explicit edges are still
// covered by the LINK op tests above.
