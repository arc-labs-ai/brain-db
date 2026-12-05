//! Integration tests for `handle_encode_vector_direct`.
//!
//! Power-user encode path: client supplies the vector + fingerprint;
//! the server skips its own embed step but still runs idempotency,
//! dedup, slot reservation, edges, and write submission.

use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, TrustTier};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{default_tenant, run_in_glommio, single_body};
use brain_ops::{dispatch, DispatchOutcome, ErrorCode, OpError, OpsContext};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{
    EdgeKindWire, EdgeRequest, EncodeVectorDirectRequest, ForgetMode, ForgetRequest,
    MemoryKindWire, RequestBody,
};
use brain_protocol::envelope::response::{EncodeResponse, ResponseBody};
use redb::ReadableTableMetadata;

// ---------------------------------------------------------------------------
// Mock dispatcher: deterministic per-text vector + stable fingerprint.
// ---------------------------------------------------------------------------

const MOCK_FP: [u8; 16] = [0xAB; 16];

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
        MOCK_FP
    }
}

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

struct Fixture {
    ctx: OpsContext,
    _tempdir: tempfile::TempDir,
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
        ctx: brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor),
        _tempdir: tempdir,
    }
}

/// Build a unit-norm `VECTOR_DIM`-d vector with a single 1.0 at the requested
/// index. Deterministic, trivially normalised, distinct per `slot`.
fn unit_vector(slot: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; VECTOR_DIM];
    v[slot % VECTOR_DIM] = 1.0;
    v
}

fn vector_direct_req(request_id: [u8; 16], slot: usize) -> EncodeVectorDirectRequest {
    EncodeVectorDirectRequest {
        text: format!("vector-direct slot {slot}"),
        vector: unit_vector(slot),
        model_fingerprint: MOCK_FP,
        session_id: 42,
        kind: MemoryKindWire::Episodic,
        salience_hint: 0.5,
        edges: vec![],
        request_id,
        txn_id: None,
        deduplicate: false,
        act_as: None,
    }
}

fn unwrap_resp(outcome: DispatchOutcome) -> EncodeResponse {
    match single_body(outcome) {
        ResponseBody::EncodeVectorDirect(r) => r,
        other => panic!("expected ResponseBody::EncodeVectorDirect, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 1. Happy path.
// ---------------------------------------------------------------------------

#[test]
fn vector_direct_full_pipeline_returns_memory_id() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let req = vector_direct_req([1; 16], 7);
        let resp = dispatch(
            RequestBody::EncodeVectorDirect(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();
        let enc = unwrap_resp(resp);

        assert_ne!(enc.memory_id, 0, "memory_id must be non-zero");
        assert!(!enc.was_deduplicated);
        assert_eq!(enc.salience, 0.5);
        assert_eq!(enc.auto_edges_added, 0);
        assert_eq!(enc.embedding_model_fp, MOCK_FP);
    })
}

// ---------------------------------------------------------------------------
// 2. Fingerprint mismatch.
// ---------------------------------------------------------------------------

#[test]
fn vector_direct_fingerprint_mismatch_rejected() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = vector_direct_req([2; 16], 7);
        req.model_fingerprint = [0xCC; 16]; // Differs from MOCK_FP.

        let err = dispatch(
            RequestBody::EncodeVectorDirect(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, OpError::InvalidRequest(ref s) if s.contains("fingerprint")),
            "expected fingerprint InvalidRequest, got {err:?}"
        );
        assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
    })
}

// ---------------------------------------------------------------------------
// 3. Non-normalised vector.
// ---------------------------------------------------------------------------

#[test]
fn vector_direct_non_unit_norm_rejected() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = vector_direct_req([3; 16], 7);
        // Norm sqrt(2), way outside the +/- 1e-3 window.
        req.vector[0] = 1.0;
        req.vector[1] = 1.0;

        let err = dispatch(
            RequestBody::EncodeVectorDirect(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, OpError::InvalidRequest(ref s) if s.contains("L2 norm")),
            "expected L2-norm InvalidRequest, got {err:?}"
        );
        assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
    })
}

// ---------------------------------------------------------------------------
// 4. Wrong-dimensional vector.
// ---------------------------------------------------------------------------

#[test]
fn vector_direct_wrong_dim_rejected() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = vector_direct_req([4; 16], 7);
        req.vector = vec![1.0f32]; // length 1, not VECTOR_DIM.

        let err = dispatch(
            RequestBody::EncodeVectorDirect(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, OpError::InvalidRequest(ref s) if s.contains("dimension")),
            "expected dimension InvalidRequest, got {err:?}"
        );
    })
}

// ---------------------------------------------------------------------------
// 5. NaN element rejected.
// ---------------------------------------------------------------------------

#[test]
fn vector_direct_nan_element_rejected() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = vector_direct_req([5; 16], 7);
        req.vector[0] = f32::NAN;

        let err = dispatch(
            RequestBody::EncodeVectorDirect(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, OpError::InvalidRequest(ref s) if s.contains("NaN") || s.contains("Inf")),
            "expected NaN/Inf InvalidRequest, got {err:?}"
        );
    })
}

// ---------------------------------------------------------------------------
// 6. Idempotency replay binds the supplied vector.
// ---------------------------------------------------------------------------

#[test]
fn vector_direct_replay_returns_same_response() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let req = vector_direct_req([6; 16], 7);

        let first = unwrap_resp(
            dispatch(
                RequestBody::EncodeVectorDirect(req.clone()),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let second = unwrap_resp(
            dispatch(
                RequestBody::EncodeVectorDirect(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(
            first.memory_id, second.memory_id,
            "retry returns the same MemoryId"
        );
        assert_eq!(memory_count(&fix), 1);
    })
}

#[test]
fn vector_direct_replay_with_different_vector_conflicts() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = vector_direct_req([6; 16], 7);

        unwrap_resp(
            dispatch(
                RequestBody::EncodeVectorDirect(req.clone()),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        req.vector = unit_vector(8);
        let err = dispatch(
            RequestBody::EncodeVectorDirect(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();

        assert!(matches!(err, OpError::Conflict(_)), "got {err:?}");
        assert_eq!(memory_count(&fix), 1);
    })
}

// ---------------------------------------------------------------------------
// 7. Txn id rejected (not supported on this path in v1).
// ---------------------------------------------------------------------------

#[test]
fn vector_direct_txn_id_rejected() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = vector_direct_req([7; 16], 7);
        req.txn_id = Some([0xAB; 16]);

        let err = dispatch(
            RequestBody::EncodeVectorDirect(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, OpError::InvalidRequest(ref s) if s.contains("txn_id")),
            "expected txn_id InvalidRequest, got {err:?}"
        );
    })
}

fn reference_edge(target: u128) -> EdgeRequest {
    EdgeRequest {
        target,
        kind: EdgeKindWire::References,
        weight: 0.5,
    }
}

fn memory_count(fix: &Fixture) -> u64 {
    let (_, store) = default_tenant(&fix.ctx);
    let rtxn = store.read_txn().unwrap();
    rtxn.open_table(MEMORIES_TABLE).unwrap().len().unwrap()
}

async fn encode_target(fix: &Fixture) -> u128 {
    unwrap_resp(
        dispatch(
            RequestBody::EncodeVectorDirect(vector_direct_req([1; 16], 1)),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap(),
    )
    .memory_id
}

#[test]
fn vector_direct_foreign_and_unknown_edge_targets_return_same_error() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let owned_target = encode_target(&fix).await;
        let (caller_ns, store) = default_tenant(&fix.ctx);
        let foreign_namespace = NamespaceId::from(caller_ns.raw() ^ 1);
        let foreign_id = MemoryId::pack(foreign_namespace.raw(), 2, 1);
        let unknown_id = MemoryId::pack(foreign_namespace.raw(), 3, 1);
        let row = MemoryMetadata::new_active(
            foreign_id,
            foreign_namespace,
            fix.ctx.executor.caller_space,
            SessionId(42),
            foreign_id.slot(),
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            MOCK_FP,
            0.5,
            0,
            0,
        );
        let wtxn = store.write_txn().unwrap();
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(foreign_id.to_be_bytes(), row)
            .unwrap();
        wtxn.commit().unwrap();

        for target in [unknown_id.raw(), foreign_id.raw()] {
            let mut req = vector_direct_req([8; 16], 7);
            req.edges = vec![reference_edge(owned_target), reference_edge(target)];
            let err = dispatch(
                RequestBody::EncodeVectorDirect(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap_err();

            assert_eq!(err.error_code(), ErrorCode::MemoryNotFound);
            assert!(matches!(
                err,
                OpError::NotFound { what: "memory", ref detail } if detail == "edges[1].target"
            ));
            assert_eq!(err.to_string(), "memory not found: edges[1].target");
            assert_eq!(memory_count(&fix), 2);
        }
    })
}

#[test]
fn vector_direct_tombstoned_edge_target_is_refused() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let target = encode_target(&fix).await;
        dispatch(
            RequestBody::Forget(ForgetRequest {
                memory_id: target,
                mode: ForgetMode::Soft,
                request_id: [2; 16],
                txn_id: None,
                act_as: None,
            }),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();

        let mut req = vector_direct_req([3; 16], 7);
        req.edges = vec![reference_edge(target)];
        let err = dispatch(
            RequestBody::EncodeVectorDirect(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();

        assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
        assert!(matches!(
            err,
            OpError::InvalidField { field, .. } if field == "edges[0].target"
        ));
        assert_eq!(memory_count(&fix), 1);
    })
}

#[test]
fn vector_direct_counts_each_target_and_kind_once() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let target = encode_target(&fix).await;
        let mut req = vector_direct_req([2; 16], 7);
        req.edges = vec![
            reference_edge(target),
            reference_edge(target),
            EdgeRequest {
                target,
                kind: EdgeKindWire::PartOf,
                weight: 0.5,
            },
        ];

        for _ in 0..2 {
            let resp = unwrap_resp(
                dispatch(
                    RequestBody::EncodeVectorDirect(req.clone()),
                    brain_ops::RequestCaller::for_tests(),
                    &fix.ctx,
                )
                .await
                .unwrap(),
            );
            assert_eq!(resp.auto_edges_added, 2);
            assert_eq!(resp.edges_out_count, 2);
        }
        assert_eq!(memory_count(&fix), 2);
    })
}
