//! Integration tests for `handle_forget`.
//!
//! Drives the full pipeline:
//!   dispatcher → handle_forget → plan_forget_inner →
//!   RealWriterHandle::submit(Write) → wire ForgetResponse
//!
//! Pre-populates the index via ENCODE through the dispatcher so we
//! have real memories to forget.

use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, PendingCapacity, SharedHnsw, Writer};
use brain_metadata::MetadataDb;
use brain_ops::index::text_indexer::{MemoryTextDispatcher, MemoryTextOp};
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, DispatchOutcome, ErrorCode, OpError, OpsContext};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{EncodeRequest, ForgetMode, ForgetRequest, RequestBody};
use brain_protocol::envelope::response::{EncodeResponse, ForgetResponse, ResponseBody};

// ---------------------------------------------------------------------------
// Mock dispatcher.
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
    _tempdir: tempfile::TempDir,
}

fn build_fixture() -> Fixture {
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    build_fixture_with_index(shared, hnsw_writer)
}

fn build_fixture_with_index(shared: SharedHnsw, hnsw_writer: Writer) -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let db_path = tempdir.path().join("metadata.redb");
    let metadata: SharedMetadataDb = Arc::new(MetadataDb::open(&db_path).unwrap());

    let executor = brain_ops::test_support::keyed_executor_for_tests(
        Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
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

fn forget_req(memory_id: u128, request_id: [u8; 16]) -> ForgetRequest {
    ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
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

fn unwrap_forget_resp(outcome: DispatchOutcome) -> ForgetResponse {
    match single_body(outcome) {
        ResponseBody::Forget(r) => r,
        other => panic!("expected ResponseBody::Forget, got {other:?}"),
    }
}

fn seed_hype_vectors(fix: &Fixture, memory_id: u128, n: u8) {
    let id = brain_core::MemoryId::from(memory_id);
    let store = fix.ctx.executor.tenant_store().unwrap();
    let wtxn = store.aids().expect("aid cache").write_txn().unwrap();
    for i in 0..n {
        let mut v = [0.0f32; VECTOR_DIM];
        v[usize::from(i) % VECTOR_DIM] = 1.0;
        brain_metadata::hype_vector_put(&wtxn, id, i, &v).unwrap();
    }
    wtxn.commit().unwrap();
}

fn has_hype_vectors(fix: &Fixture, memory_id: u128) -> bool {
    let id = brain_core::MemoryId::from(memory_id);
    let store = fix.ctx.executor.tenant_store().unwrap();
    let rtxn = store.aids().expect("aid cache").read_txn().unwrap();
    brain_metadata::hype_has_vectors(&rtxn, id).unwrap()
}

// ---------------------------------------------------------------------------
// 1. Fresh forget.
// ---------------------------------------------------------------------------

#[test]
fn forget_full_pipeline_tombstones_memory() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let memory_id = encode(&fix, [1; 16], "forgetme").await;

        let resp = unwrap_forget_resp(
            dispatch(
                RequestBody::Forget(forget_req(memory_id, [2; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(resp.memory_id, memory_id);
        assert!(!resp.was_already_forgotten);
        assert_eq!(resp.edges_removed, 0);
    })
}

// ---------------------------------------------------------------------------
// 2. Second forget with a fresh RequestId surfaces AlreadyTombstoned.
// ---------------------------------------------------------------------------

#[test]
fn forget_already_tombstoned_returns_flag() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let memory_id = encode(&fix, [10; 16], "twice").await;

        let first = unwrap_forget_resp(
            dispatch(
                RequestBody::Forget(forget_req(memory_id, [11; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!first.was_already_forgotten);

        // Different RequestId targeting the same memory.
        let second = unwrap_forget_resp(
            dispatch(
                RequestBody::Forget(forget_req(memory_id, [12; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(second.was_already_forgotten);
        assert_eq!(second.memory_id, memory_id);
    })
}

// ---------------------------------------------------------------------------
// 3. MemoryNotFound is collapsed into the no-op flag.
// ---------------------------------------------------------------------------

#[test]
fn forget_memory_not_found_returns_flag_not_error() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let phantom: u128 = 0xDEAD_BEEF_DEAD_BEEF_0000_0000_0000_0000;

        let resp = unwrap_forget_resp(
            dispatch(
                RequestBody::Forget(forget_req(phantom, [20; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(resp.memory_id, phantom);
        assert!(resp.was_already_forgotten);
        assert_eq!(resp.edges_removed, 0);
    })
}

// ---------------------------------------------------------------------------
// 4. Idempotent replay is transparent on the wire.
// ---------------------------------------------------------------------------

#[test]
fn forget_idempotent_replay_returns_cached_response() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let memory_id = encode(&fix, [30; 16], "replay").await;

        let req = forget_req(memory_id, [31; 16]);
        let first = unwrap_forget_resp(
            dispatch(
                RequestBody::Forget(req.clone()),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let second = unwrap_forget_resp(
            dispatch(
                RequestBody::Forget(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        // Replay returns the cached outcome: same was_already_forgotten,
        // same memory_id. (The writer's replay flag is internal — the
        // wire shape can't distinguish a replay from a fresh result.)
        assert_eq!(first.was_already_forgotten, second.was_already_forgotten);
        assert_eq!(first.memory_id, second.memory_id);
    })
}

// ---------------------------------------------------------------------------
// 6. FORGET removes the memory's HyPE question-vectors promptly, on the
//    same policy as the lexical index (at tombstone time, Soft or Hard).
// ---------------------------------------------------------------------------

#[test]
fn forget_removes_hype_vectors() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let memory_id = encode(&fix, [50; 16], "hype-owner").await;
        // Simulate the HyPE worker having generated question-vectors.
        seed_hype_vectors(&fix, memory_id, 3);
        assert!(has_hype_vectors(&fix, memory_id));

        let resp = unwrap_forget_resp(
            dispatch(
                RequestBody::Forget(forget_req(memory_id, [51; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!resp.was_already_forgotten);
        assert!(
            !has_hype_vectors(&fix, memory_id),
            "FORGET must drop the memory's HyPE question-vectors"
        );
    })
}

#[test]
fn forget_pending_capacity_refusal_keeps_search_aids() {
    run_in_glommio(|| async {
        let capacity = PendingCapacity::new(2).unwrap();
        let (index, writer) =
            SharedHnsw::new_with_pending_capacity(IndexParams::default_v1(), capacity).unwrap();
        let reservation = writer.try_reserve(1).unwrap();
        let mut fix = build_fixture_with_index(index, writer);
        let memory_id = encode(&fix, [52; 16], "forget after capacity returns").await;
        seed_hype_vectors(&fix, memory_id, 3);

        let (dispatcher, receiver) = MemoryTextDispatcher::channel(2);
        fix.ctx = fix
            .ctx
            .with_memory_text_dispatcher(Some(Arc::new(dispatcher)));
        let mid = brain_core::MemoryId::from(memory_id);
        let store = brain_ops::test_support::store_of_memory(&fix.ctx, mid);
        let memory_is_active = || {
            let rtxn = store.read_txn().unwrap();
            let table = rtxn
                .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                .unwrap();
            let row = table.get(mid.to_be_bytes()).unwrap().unwrap().value();
            row.flags & brain_metadata::tables::memory::flags::ACTIVE != 0
        };
        let req = forget_req(memory_id, [53; 16]);

        let err = dispatch(
            RequestBody::Forget(req.clone()),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::Overloaded);
        assert!(memory_is_active());
        assert!(receiver.is_empty());
        assert!(has_hype_vectors(&fix, memory_id));

        drop(reservation);
        let resp = unwrap_forget_resp(
            dispatch(
                RequestBody::Forget(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(resp.memory_id, memory_id);
        assert!(!resp.was_already_forgotten);
        assert!(!memory_is_active());
        assert!(matches!(
            receiver.try_recv().unwrap(),
            MemoryTextOp::Forget { id, hard: false } if id == mid
        ));
        assert!(!has_hype_vectors(&fix, memory_id));
    })
}

// ---------------------------------------------------------------------------
// 7. A double-forget is a harmless no-op for the HyPE cleanup too — the
//    second call finds no vectors and succeeds.
// ---------------------------------------------------------------------------

#[test]
fn double_forget_hype_cleanup_is_noop() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let memory_id = encode(&fix, [60; 16], "hype-twice").await;
        seed_hype_vectors(&fix, memory_id, 2);

        // First FORGET drops the vectors.
        let first = unwrap_forget_resp(
            dispatch(
                RequestBody::Forget(forget_req(memory_id, [61; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(!first.was_already_forgotten);
        assert!(!has_hype_vectors(&fix, memory_id));

        // Second FORGET (fresh request_id) is AlreadyTombstoned; the HyPE
        // delete never runs again, and there's nothing to remove anyway.
        let second = unwrap_forget_resp(
            dispatch(
                RequestBody::Forget(forget_req(memory_id, [62; 16])),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(second.was_already_forgotten);
        assert!(!has_hype_vectors(&fix, memory_id));
    })
}

// ---------------------------------------------------------------------------
// 5. RequestId reuse with different memory_id → Conflict.
// ---------------------------------------------------------------------------

#[test]
fn forget_idempotency_conflict_returns_error() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let a = encode(&fix, [40; 16], "first-target").await;
        let b = encode(&fix, [41; 16], "second-target").await;

        let _ok = dispatch(
            RequestBody::Forget(forget_req(a, [42; 16])),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();
        let err = dispatch(
            RequestBody::Forget(forget_req(b, [42; 16])),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::Conflict);
        assert!(
            matches!(err, OpError::ExecError(_)),
            "Conflict surfaces from the writer through ExecError, got {err:?}"
        );
    })
}
