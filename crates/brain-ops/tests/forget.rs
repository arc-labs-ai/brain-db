//! Integration tests for `handle_forget`.
//!
//! Drives the full pipeline:
//!   dispatcher → handle_forget → plan_forget_inner →
//!   RealWriterHandle::submit(Write) → wire ForgetResponse
//!
//! Pre-populates the index via ENCODE through the dispatcher so we
//! have real memories to forget.

use redb::ReadableTable;
use std::sync::Arc;

use tracing::Instrument;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, PendingCapacity, SharedHnsw, Writer};
use brain_metadata::MetadataDb;
use brain_ops::index::text_indexer::{LexicalUpdates, MemoryTextDispatcher, MemoryTextOp};
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, DispatchOutcome, ErrorCode, OpError, OpsContext};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{
    EncodeRequest, ForgetMode, ForgetRequest, LinkRequest, MemoryInspectRequest, RequestBody,
    TxnBeginRequest, TxnCommitRequest,
};
use brain_protocol::envelope::response::{
    EncodeResponse, ForgetResponse, ResponseBody, TxnCommitResponse,
};
use brain_protocol::shared::primitives::EdgeKindWire;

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
    build_fixture_with_cascade(shared, hnsw_writer, None, LexicalUpdates::default())
}

/// A fixture whose writer publishes its memory lexical changes to the
/// returned queue.
fn build_fixture_with_lexical(
    shared: SharedHnsw,
    hnsw_writer: Writer,
) -> (Fixture, flume::Receiver<MemoryTextOp>) {
    let (dispatcher, receiver) = MemoryTextDispatcher::channel(64);
    let lexical = LexicalUpdates::new(Some(Arc::new(dispatcher)), None);
    (
        build_fixture_with_cascade(shared, hnsw_writer, None, lexical),
        receiver,
    )
}

fn build_default_fixture_with_lexical() -> (Fixture, flume::Receiver<MemoryTextOp>) {
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    build_fixture_with_lexical(shared, hnsw_writer)
}

/// Discard the documents the fixture's encodes indexed.
fn drain_written(receiver: &flume::Receiver<MemoryTextOp>) {
    while let Ok(op) = receiver.try_recv() {
        assert!(matches!(op, MemoryTextOp::Upsert { .. }), "{op:?}");
    }
}

fn build_fixture_with_cascade(
    shared: SharedHnsw,
    hnsw_writer: Writer,
    cascade: Option<flume::Sender<brain_ops::ForgetCascadeJob>>,
    lexical: LexicalUpdates,
) -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let db_path = tempdir.path().join("metadata.redb");
    let metadata: SharedMetadataDb = Arc::new(MetadataDb::open(&db_path).unwrap());

    let stores = brain_ops::test_support::keyed_stores_for_tests(metadata, tempdir.path());
    let mut writer = brain_ops::RealWriterHandle::new(stores.clone(), hnsw_writer);
    if let Some(sender) = cascade {
        writer.set_forget_cascade_sender(sender);
    }
    writer.set_lexical_updates(lexical.clone());
    let executor = brain_ops::test_support::executor_sharing_stores(
        Arc::new(MockDispatcher),
        shared,
        stores,
        Arc::new(writer),
    );

    Fixture {
        ctx: brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)
            .with_lexical_updates(lexical),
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
        assert!(has_stored_text(&fix, memory_id));
    })
}

fn has_stored_text(fix: &Fixture, memory_id: u128) -> bool {
    let id = brain_core::MemoryId::from(memory_id);
    let store = brain_ops::test_support::store_of_memory(&fix.ctx, id);
    let rtxn = store.read_txn().unwrap();
    let texts = rtxn
        .open_table(brain_metadata::tables::text::TEXTS_TABLE)
        .unwrap();
    let payload = texts.get(id.to_be_bytes()).unwrap();
    payload.is_some()
}

async fn assert_hard_forgotten(fix: &Fixture, memory_id: u128) {
    let row = memory_row(fix, memory_id);
    assert!(!row.is_active());
    assert_ne!(
        row.flags & brain_metadata::tables::memory::flags::HARD_FORGOTTEN,
        0
    );
    assert!(!has_stored_text(fix, memory_id));
    let err = dispatch(
        RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id,
            act_as: None,
        }),
        brain_ops::RequestCaller::for_tests(),
        &fix.ctx,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, OpError::NotFound { what: "memory", .. }),
        "{err:?}"
    );

    let tombstoned_at = row.tombstoned_at_unix_nanos.unwrap();
    let outcome = brain_ops::handle_admin_restore(
        &fix.ctx,
        brain_core::MemoryId::from(memory_id),
        brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE,
        1,
        tombstoned_at,
    )
    .await
    .unwrap();
    assert_eq!(outcome, brain_ops::AdminRestoreOutcome::HardForgotten);
}

#[test]
fn hard_forget_after_soft_erases_text_and_refuses_restore() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let memory_id = encode(&fix, [90; 16], "erase after soft forget").await;
        dispatch_forget(fix.ctx.clone(), memory_id, [91; 16]).await;
        assert!(has_stored_text(&fix, memory_id));

        let mut request = forget_req(memory_id, [92; 16]);
        request.mode = ForgetMode::Hard;
        let response = brain_ops::forget::handle_forget(request, &fix.ctx)
            .await
            .unwrap();
        assert!(!response.was_already_forgotten);
        assert_hard_forgotten(&fix, memory_id).await;
    })
}

#[test]
fn hard_forget_after_hard_is_noop() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let memory_id = encode(&fix, [93; 16], "forget twice").await;
        let mut request = forget_req(memory_id, [94; 16]);
        request.mode = ForgetMode::Hard;
        let first = brain_ops::forget::handle_forget(request.clone(), &fix.ctx)
            .await
            .unwrap();
        assert!(!first.was_already_forgotten);
        let first_row = memory_row(&fix, memory_id);

        request.request_id = [95; 16];
        let second = brain_ops::forget::handle_forget(request, &fix.ctx)
            .await
            .unwrap();
        assert!(second.was_already_forgotten);
        assert_eq!(
            memory_row(&fix, memory_id).tombstoned_at_unix_nanos,
            first_row.tombstoned_at_unix_nanos
        );
    })
}

#[test]
fn txn_hard_forget_after_soft_erases_text_at_commit() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let memory_id = encode(&fix, [96; 16], "erase at commit").await;
        dispatch_forget(fix.ctx.clone(), memory_id, [97; 16]).await;
        let txn_id = [98; 16];
        let caller = brain_ops::RequestCaller::for_tests().with_session_id([99; 16]);
        let begin = dispatch(
            RequestBody::TxnBegin(TxnBeginRequest {
                txn_id,
                timeout_seconds: 60,
                act_as: None,
            }),
            caller.clone(),
            &fix.ctx,
        )
        .await
        .unwrap();
        assert!(matches!(single_body(begin), ResponseBody::TxnBegin(_)));

        let mut request = forget_req(memory_id, [100; 16]);
        request.txn_id = Some(txn_id);
        let soft = dispatch(
            RequestBody::Forget(request.clone()),
            caller.clone(),
            &fix.ctx,
        )
        .await
        .unwrap();
        assert!(unwrap_forget_resp(soft).was_already_forgotten);

        request.request_id = [101; 16];
        request.mode = ForgetMode::Hard;
        let hard = dispatch(
            RequestBody::Forget(request.clone()),
            caller.clone(),
            &fix.ctx,
        )
        .await
        .unwrap();
        assert!(!unwrap_forget_resp(hard).was_already_forgotten);
        assert!(has_stored_text(&fix, memory_id));

        request.request_id = [102; 16];
        let repeat = dispatch(RequestBody::Forget(request), caller.clone(), &fix.ctx)
            .await
            .unwrap();
        assert!(unwrap_forget_resp(repeat).was_already_forgotten);

        let commit = dispatch(
            RequestBody::TxnCommit(TxnCommitRequest { txn_id }),
            caller,
            &fix.ctx,
        )
        .await
        .unwrap();
        let ResponseBody::TxnCommit(commit) = single_body(commit) else {
            panic!("expected TxnCommit response");
        };
        assert_eq!(commit.operations_applied, 1);
        assert_hard_forgotten(&fix, memory_id).await;
    })
}

#[test]
fn forget_counts_live_edges_and_hides_them_when_cascade_is_full() {
    run_in_glommio(|| async {
        for transactional in [false, true] {
            let (sender, receiver) = flume::bounded(0);
            let (index, writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
            let fix =
                build_fixture_with_cascade(index, writer, Some(sender), LexicalUpdates::default());
            let caller = brain_ops::RequestCaller::for_tests().with_session_id([110; 16]);
            let memory = encode(&fix, [111; 16], "memory to forget").await;
            let peer = encode(&fix, [112; 16], "memory to inspect").await;

            for (request_id, source, target, kind) in [
                ([113; 16], memory, peer, EdgeKindWire::Caused),
                ([114; 16], peer, memory, EdgeKindWire::References),
                ([115; 16], peer, memory, EdgeKindWire::Supports),
            ] {
                let reply = dispatch(
                    RequestBody::Link(LinkRequest {
                        source,
                        target,
                        kind,
                        weight: 0.5,
                        request_id,
                        txn_id: None,
                        act_as: None,
                    }),
                    caller.clone(),
                    &fix.ctx,
                )
                .await
                .unwrap();
                assert!(matches!(single_body(reply), ResponseBody::Link(_)));
            }

            let inspect = || {
                dispatch(
                    RequestBody::MemoryInspect(MemoryInspectRequest {
                        memory_id: peer,
                        act_as: None,
                    }),
                    caller.clone(),
                    &fix.ctx,
                )
            };
            let ResponseBody::MemoryInspect(before) = single_body(inspect().await.unwrap()) else {
                panic!("expected MemoryInspect");
            };
            assert_eq!(before.edges.len(), 3);

            let txn_id = [116; 16];
            let mut request = forget_req(memory, [117; 16]);
            if transactional {
                let begin = dispatch(
                    RequestBody::TxnBegin(TxnBeginRequest {
                        txn_id,
                        timeout_seconds: 60,
                        act_as: None,
                    }),
                    caller.clone(),
                    &fix.ctx,
                )
                .await
                .unwrap();
                assert!(matches!(single_body(begin), ResponseBody::TxnBegin(_)));
                request.txn_id = Some(txn_id);
            }

            let forget = |request| async {
                unwrap_forget_resp(
                    dispatch(RequestBody::Forget(request), caller.clone(), &fix.ctx)
                        .await
                        .unwrap(),
                )
            };
            let first = forget(request.clone()).await;
            assert!(!first.was_already_forgotten);
            assert_eq!(first.edges_removed, 3);
            let retry = forget(request).await;
            if transactional {
                // A transactional retry replays the stored first reply; a direct retry
                // answers from the writer's ack, which carries no edge count.
                assert_eq!(retry.edges_removed, first.edges_removed);
            } else {
                assert_eq!(retry.edges_removed, 0);
            }

            if transactional {
                assert!(memory_row(&fix, memory).is_active());
                let commit = dispatch(
                    RequestBody::TxnCommit(TxnCommitRequest { txn_id }),
                    caller.clone(),
                    &fix.ctx,
                )
                .await
                .unwrap();
                assert!(matches!(single_body(commit), ResponseBody::TxnCommit(_)));
            }
            let ResponseBody::MemoryInspect(after) = single_body(inspect().await.unwrap()) else {
                panic!("expected MemoryInspect");
            };
            assert!(after.edges.is_empty());
            assert_eq!(after.edge_total_count, Some(0));
            assert!(!after.edges_truncated);

            let repeat = forget(forget_req(memory, [118; 16])).await;
            assert!(repeat.was_already_forgotten);
            assert_eq!(repeat.edges_removed, 0);
            assert!(receiver.is_empty());

            let store = fix.ctx.executor.tenant_store().unwrap();
            let rtxn = store.read_txn().unwrap();
            let memory = brain_core::MemoryId::from(memory);
            let outgoing =
                brain_metadata::tables::edge::list_memory_edges_from(&rtxn, memory, None, 1)
                    .unwrap();
            let incoming =
                brain_metadata::tables::edge::list_memory_edges_to(&rtxn, memory, None, 1).unwrap();
            assert_eq!(outgoing.total, 1);
            assert_eq!(incoming.total, 2);
        }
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
        let (fix, receiver) = build_fixture_with_lexical(index, writer);
        let memory_id = encode(&fix, [52; 16], "forget after capacity returns").await;
        seed_hype_vectors(&fix, memory_id, 3);
        drain_written(&receiver);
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
            MemoryTextOp::Forget { id, space, hard: false }
                if id == mid && space == fix.ctx.executor.caller_space
        ));
        assert!(!has_hype_vectors(&fix, memory_id));
    })
}

async fn hold_aid_writer(
    fix: &Fixture,
) -> (
    std::sync::mpsc::Sender<()>,
    tokio::sync::oneshot::Receiver<bool>,
    std::thread::JoinHandle<()>,
) {
    let store = fix.ctx.executor.tenant_store().unwrap();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    let span = tracing::Span::current();
    let holder = std::thread::spawn(move || {
        let _entered = span.enter();
        let txn = store.aids().unwrap().write_txn().unwrap();
        ready_tx.send(()).unwrap();
        let released = release_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .is_ok();
        drop(txn);
        let _ = done_tx.send(released);
    });
    ready_rx.await.unwrap();
    (release_tx, done_rx, holder)
}

async fn dispatch_forget(ctx: OpsContext, memory_id: u128, request_id: [u8; 16]) {
    let response = unwrap_forget_resp(
        dispatch(
            RequestBody::Forget(forget_req(memory_id, request_id)),
            brain_ops::RequestCaller::for_tests(),
            &ctx,
        )
        .await
        .unwrap(),
    );
    assert_eq!(response.memory_id, memory_id);
    assert!(!response.was_already_forgotten);
}

fn memory_row(fix: &Fixture, memory_id: u128) -> brain_metadata::tables::memory::MemoryMetadata {
    let id = brain_core::MemoryId::from(memory_id);
    let store = brain_ops::test_support::store_of_memory(&fix.ctx, id);
    let rtxn = store.read_txn().unwrap();
    let table = rtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .unwrap();
    let row = table.get(id.to_be_bytes()).unwrap().unwrap();
    row.value()
}

#[test]
fn forget_hype_saturation_waits_for_admission() {
    let holders = run_in_glommio(|| async {
        let mut holders = Vec::new();
        for other_slots in [1, 64] {
            let (fix, lexical_rx) = build_default_fixture_with_lexical();
            let first = encode(&fix, [70; 16], "first HyPE owner").await;
            let second = encode(&fix, [71; 16], "second HyPE owner").await;
            let other = encode(&fix, [72; 16], "unrelated HyPE owner").await;
            seed_hype_vectors(&fix, first, 2);
            seed_hype_vectors(&fix, second, 2);
            seed_hype_vectors(&fix, other, other_slots);
            drain_written(&lexical_rx);
            let failures_before = fix.ctx.hype_cleanup().failures();
            let (release, done, holder) = hold_aid_writer(&fix).await;

            let first_task = glommio::spawn_local(
                dispatch_forget(fix.ctx.clone(), first, [73; 16]).in_current_span(),
            );
            assert!(matches!(
                lexical_rx.recv_async().await.unwrap(),
                MemoryTextOp::Forget { id, .. } if id.raw() == first
            ));
            let second_task = glommio::spawn_local(
                dispatch_forget(fix.ctx.clone(), second, [74; 16]).in_current_span(),
            );
            let mut second_task = std::pin::pin!(second_task);
            assert!(matches!(
                lexical_rx.recv_async().await.unwrap(),
                MemoryTextOp::Forget { id, .. } if id.raw() == second
            ));
            assert!(futures_lite::future::poll_once(second_task.as_mut())
                .await
                .is_none());
            assert!(!memory_row(&fix, second).is_active());
            assert_eq!(fix.ctx.hype_cleanup().failures(), failures_before);
            assert!(has_hype_vectors(&fix, first));
            assert!(has_hype_vectors(&fix, second));

            release.send(()).unwrap();
            assert!(done.await.unwrap());
            holders.push(holder);
            first_task.await;
            second_task.await;
            assert!(!has_hype_vectors(&fix, first));
            assert!(!has_hype_vectors(&fix, second));
            assert!(has_hype_vectors(&fix, other));
            assert_eq!(fix.ctx.hype_cleanup().failures(), failures_before);
            assert!(lexical_rx.is_empty());
        }
        holders
    });
    for holder in holders {
        holder.join().unwrap();
    }
}

#[test]
fn forget_txn_commit_waits_for_admission_and_replay_returns_cached_response() {
    async fn commit(
        ctx: &OpsContext,
        txn_id: [u8; 16],
        caller: brain_ops::RequestCaller,
    ) -> TxnCommitResponse {
        let outcome = dispatch(
            RequestBody::TxnCommit(TxnCommitRequest { txn_id }),
            caller,
            ctx,
        )
        .await
        .unwrap();
        match single_body(outcome) {
            ResponseBody::TxnCommit(response) => response,
            other => panic!("expected TxnCommit response, got {other:?}"),
        }
    }

    let holder = run_in_glommio(|| async {
        let (fix, lexical_rx) = build_default_fixture_with_lexical();
        let first = encode(&fix, [77; 16], "HyPE worker owner").await;
        let buffered = encode(&fix, [78; 16], "buffered HyPE owner").await;
        seed_hype_vectors(&fix, first, 2);
        seed_hype_vectors(&fix, buffered, 2);
        drain_written(&lexical_rx);
        let failures_before = fix.ctx.hype_cleanup().failures();
        let (release, done, holder) = hold_aid_writer(&fix).await;
        let first_task = glommio::spawn_local(
            dispatch_forget(fix.ctx.clone(), first, [79; 16]).in_current_span(),
        );
        assert!(matches!(
            lexical_rx.recv_async().await.unwrap(),
            MemoryTextOp::Forget { id, .. } if id.raw() == first
        ));

        let txn_id = [80; 16];
        let caller = brain_ops::RequestCaller::for_tests().with_session_id([82; 16]);
        let begin = dispatch(
            RequestBody::TxnBegin(TxnBeginRequest {
                txn_id,
                timeout_seconds: 60,
                act_as: None,
            }),
            caller.clone(),
            &fix.ctx,
        )
        .await
        .unwrap();
        assert!(matches!(single_body(begin), ResponseBody::TxnBegin(_)));

        let mut request = forget_req(buffered, [81; 16]);
        request.txn_id = Some(txn_id);
        let forget = unwrap_forget_resp(
            dispatch(RequestBody::Forget(request), caller.clone(), &fix.ctx)
                .await
                .unwrap(),
        );
        assert!(!forget.was_already_forgotten);
        assert!(memory_row(&fix, buffered).is_active());

        let ctx = fix.ctx.clone();
        let primary_caller = caller.clone();
        let primary = glommio::spawn_local(
            async move { commit(&ctx, txn_id, primary_caller).await }.in_current_span(),
        );
        let mut primary = std::pin::pin!(primary);
        assert!(matches!(
            lexical_rx.recv_async().await.unwrap(),
            MemoryTextOp::Forget { id, .. } if id.raw() == buffered
        ));
        let replay = commit(&fix.ctx, txn_id, caller).await;
        assert_eq!(replay.txn_id, txn_id);
        assert_eq!(replay.operations_applied, 1);
        assert!(lexical_rx.is_empty());
        assert!(futures_lite::future::poll_once(primary.as_mut())
            .await
            .is_none());
        assert!(has_hype_vectors(&fix, buffered));

        release.send(()).unwrap();
        assert!(done.await.unwrap());
        first_task.await;
        let response = primary.await;
        assert_eq!(response.txn_id, replay.txn_id);
        assert_eq!(
            response.committed_at_unix_nanos,
            replay.committed_at_unix_nanos
        );
        assert_eq!(response.operations_applied, replay.operations_applied);
        assert!(!memory_row(&fix, buffered).is_active());
        assert!(!has_hype_vectors(&fix, first));
        assert!(!has_hype_vectors(&fix, buffered));
        assert_eq!(fix.ctx.hype_cleanup().failures(), failures_before);
        assert!(lexical_rx.is_empty());
        holder
    });
    holder.join().unwrap();
}

#[test]
fn restore_waits_for_forget_cleanup_and_reactivates_without_aids() {
    let holder = run_in_glommio(|| async {
        let (fix, lexical_rx) = build_default_fixture_with_lexical();
        let memory_id = encode(&fix, [75; 16], "restore HyPE owner").await;
        seed_hype_vectors(&fix, memory_id, 2);
        drain_written(&lexical_rx);
        let failures_before = fix.ctx.hype_cleanup().failures();
        let (release, done, holder) = hold_aid_writer(&fix).await;

        let forget = glommio::spawn_local(
            dispatch_forget(fix.ctx.clone(), memory_id, [76; 16]).in_current_span(),
        );
        assert!(matches!(
            lexical_rx.recv_async().await.unwrap(),
            MemoryTextOp::Forget { id, .. } if id.raw() == memory_id
        ));
        let row = memory_row(&fix, memory_id);
        assert!(!row.is_active());
        let mut restore = std::pin::pin!(brain_ops::handle_admin_restore(
            &fix.ctx,
            brain_core::MemoryId::from(memory_id),
            brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE,
            1,
            row.tombstoned_at_unix_nanos.unwrap(),
        ));
        let early_ack = futures_lite::future::race(async { Some(restore.as_mut().await) }, async {
            glommio::timer::sleep(std::time::Duration::from_millis(50)).await;
            None
        })
        .await;
        assert!(early_ack.is_none());
        assert!(!memory_row(&fix, memory_id).is_active());

        release.send(()).unwrap();
        assert!(done.await.unwrap());
        forget.await;
        assert_eq!(
            restore.await.unwrap(),
            brain_ops::AdminRestoreOutcome::Restored
        );
        assert!(memory_row(&fix, memory_id).is_active());
        assert!(!has_hype_vectors(&fix, memory_id));
        assert_eq!(fix.ctx.hype_cleanup().failures(), failures_before);
        holder
    });
    holder.join().unwrap();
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
