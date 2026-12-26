//! Exact-space transaction admission, lifecycle and buffered mutation previews.

use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_ops::clock::TxnClock;
use brain_ops::handlers::encode::ValidatedNativeEncode;
use brain_ops::handlers::txn::{begin_scoped, ScopedCommitClaim, TxnAuthority, TxnFinalCommit};
use brain_ops::test_support::run_in_glommio;
use brain_ops::{dispatch, DispatchOutcome, ErrorCode, OpError, RequestCaller, TxnStore};
use brain_protocol::envelope::request::{
    EdgeKindWire, EncodeRequest, ForgetMode, ForgetRequest, LinkRequest, RequestBody,
    TxnBeginRequest, UnlinkRequest,
};
use brain_protocol::envelope::response::{
    ForgetResponse, ResponseBody, TxnAbortResponse, TxnBeginResponse, TxnCommitResponse,
};

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::PublishedSpace;

const CONN_A: [u8; 16] = [0xAA; 16];
const CONN_B: [u8; 16] = [0xBB; 16];

struct TestClock {
    now: std::sync::Mutex<Instant>,
    unix: std::sync::atomic::AtomicU64,
}

impl TestClock {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            now: std::sync::Mutex::new(Instant::now()),
            unix: std::sync::atomic::AtomicU64::new(1_000_000_000_000),
        })
    }

    fn advance(&self, by: Duration) {
        *self.now.lock().unwrap() += by;
    }

    fn set_unix(&self, unix: u64) {
        self.unix.store(unix, std::sync::atomic::Ordering::Relaxed);
    }
}

impl TxnClock for TestClock {
    fn monotonic_now(&self) -> Instant {
        *self.now.lock().unwrap()
    }
    fn unix_nanos(&self) -> u64 {
        self.unix.load(std::sync::atomic::Ordering::Relaxed)
    }
}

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
    published: PublishedSpace,
    space: SpaceId,
    store: Arc<TxnStore>,
    clock: Arc<TestClock>,
}

impl Fixture {
    fn new() -> Self {
        let clock = TestClock::new();
        let published = PublishedSpace::new(Arc::new(MockDispatcher), &["txn"]);
        let space = published.space("txn");
        let store = Arc::new(TxnStore::with_clock(clock.clone()));
        Self {
            published,
            space,
            store,
            clock,
        }
    }

    fn caller(&self, connection: [u8; 16]) -> RequestCaller {
        self.published
            .caller(self.space, FULL)
            .with_session_id(connection)
    }

    fn authority(&self, caller: &RequestCaller) -> TxnAuthority {
        TxnAuthority::new(
            self.published.read(self.space).identity(),
            self.published.namespace(),
            self.space,
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            caller.connection_id,
        )
        .unwrap()
    }

    fn begin(&self, txn: [u8; 16], timeout: u32, connection: [u8; 16]) -> TxnBeginResponse {
        begin_scoped(
            TxnBeginRequest {
                txn_id: txn,
                timeout_seconds: timeout,
                act_as: None,
            },
            self.authority(&self.caller(connection)),
            &self.store,
        )
        .unwrap()
    }

    fn claim(&self, txn: [u8; 16], connection: [u8; 16]) -> Result<ScopedCommitClaim, OpError> {
        self.store
            .claim_scoped_for_commit(txn, &self.authority(&self.caller(connection)))
    }

    fn finish(&self, txn: [u8; 16], connection: [u8; 16]) -> TxnCommitResponse {
        match self.claim(txn, connection).unwrap() {
            ScopedCommitClaim::Replay(response) => response,
            ScopedCommitClaim::Claimed { buffer, authority } => {
                let operations_applied =
                    u32::try_from(buffer.ordered_operations().unwrap().len()).unwrap();
                let committed_at_unix_nanos = self.clock.unix_nanos();
                self.store
                    .mark_scoped_committed(
                        txn,
                        &authority,
                        TxnFinalCommit {
                            operations_applied,
                            committed_at_unix_nanos,
                        },
                    )
                    .unwrap();
                TxnCommitResponse {
                    txn_id: txn,
                    operations_applied,
                    committed_at_unix_nanos,
                }
            }
        }
    }

    fn abort(&self, txn: [u8; 16], connection: [u8; 16]) -> Result<TxnAbortResponse, OpError> {
        self.store
            .abort_scoped(txn, &self.authority(&self.caller(connection)))
    }

    fn seed(&self, text: &str) -> u128 {
        self.published
            .seed_memory(
                self.space,
                text,
                MemoryKind::Episodic,
                SessionId::from(42),
                &[0.0; VECTOR_DIM],
            )
            .into()
    }

    fn prepare_encode(
        &self,
        txn: [u8; 16],
        request_id: [u8; 16],
        text: &str,
        caller: &RequestCaller,
        authority: &TxnAuthority,
    ) -> Result<brain_ops::handlers::encode::PreparedNativeEncode, OpError> {
        ValidatedNativeEncode::new(
            encode_req(text, Some(txn)),
            &caller.clone().with_operation_key(request_id),
            &self.published.context().planner_ctx,
        )?
        .prepare(
            self.published.namespace(),
            authority.identity(),
            Arc::new(MockDispatcher),
        )
    }

    async fn encode(
        &self,
        txn: [u8; 16],
        request_id: [u8; 16],
        text: &str,
        slot: u64,
        connection: [u8; 16],
    ) -> Result<u128, OpError> {
        let caller = self.caller(connection);
        let authority = self.authority(&caller);
        let prepared = self.prepare_encode(txn, request_id, text, &caller, &authority)?;
        if let Some(id) = self.store.scoped_encode_replay(
            txn,
            &authority,
            request_id,
            *prepared.request_digest(),
        )? {
            return Ok(id.into());
        }
        let vector = prepared.embed(brain_ops::WriteEmbedHedge::Off).await?;
        let id = MemoryId::pack(self.published.namespace().raw(), slot, 1);
        let buffered = prepared.into_buffered_encode(id, vector, self.clock.unix_nanos())?;
        self.store
            .admit_scoped_encode(txn, &authority, buffered)
            .map(Into::into)
    }

    async fn send(&self, (key, body): ([u8; 16], RequestBody)) -> Result<DispatchOutcome, OpError> {
        let caller = self.caller(CONN_A);
        let context = self
            .published
            .context()
            .clone()
            .with_txn_store(self.store.clone())
            .with_caller_connection_id(CONN_A)
            .with_transaction_authority(self.authority(&caller))
            .with_transaction_space_reader(self.published.read(self.space).clone())?;
        dispatch(body, caller.with_operation_key(key), &context).await
    }
}

fn encode_req(text: &str, txn: Option<[u8; 16]>) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id: 42,
        txn_id: txn,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

fn link_req(
    src: u128,
    tgt: u128,
    kind: EdgeKindWire,
    weight: f32,
    request_id: [u8; 16],
    txn: Option<[u8; 16]>,
) -> ([u8; 16], RequestBody) {
    (
        request_id,
        RequestBody::Link(LinkRequest {
            source: src,
            target: tgt,
            kind,
            weight,
            txn_id: txn,
            act_as: None,
        }),
    )
}

fn unlink_req(
    src: u128,
    tgt: u128,
    kind: EdgeKindWire,
    request_id: [u8; 16],
    txn: Option<[u8; 16]>,
) -> ([u8; 16], RequestBody) {
    (
        request_id,
        RequestBody::Unlink(UnlinkRequest {
            source: src,
            target: tgt,
            kind,
            txn_id: txn,
            act_as: None,
        }),
    )
}

fn forget_req(
    memory_id: u128,
    request_id: [u8; 16],
    txn: Option<[u8; 16]>,
) -> ([u8; 16], RequestBody) {
    (
        request_id,
        RequestBody::Forget(ForgetRequest {
            memory_id,
            mode: ForgetMode::Soft,
            txn_id: txn,
            act_as: None,
        }),
    )
}

fn rid(prefix: u8, i: u32) -> [u8; 16] {
    let mut id = [prefix; 16];
    id[12..16].copy_from_slice(&i.to_be_bytes());
    id
}

async fn buffer_encode(fix: &Fixture, txn: [u8; 16], i: u32) -> Result<u128, OpError> {
    let text = format!("cap-fill-{i}");
    fix.encode(txn, rid(0xE0, i), &text, u64::from(i) + 10, CONN_A)
        .await
}

fn unwrap_unlink(outcome: DispatchOutcome) -> brain_protocol::envelope::response::UnlinkResponse {
    let DispatchOutcome::Single(ResponseBody::Unlink(response)) = outcome else {
        panic!("expected UNLINK response");
    };
    response
}

async fn dispatch_forget(
    fix: &Fixture,
    req: ([u8; 16], RequestBody),
) -> Result<ForgetResponse, OpError> {
    match fix.send(req).await? {
        DispatchOutcome::Single(ResponseBody::Forget(response)) => Ok(response),
        _ => panic!("expected FORGET response"),
    }
}

#[test]
fn txn_begin_clamps_timeout_to_bounds() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        // Default (0) → 30 sec.
        let b1 = fix.begin([1; 16], 0, CONN_A);
        assert_eq!(b1.timeout_seconds, 30);
        // Above max (500) → clamped to 300.
        let b2 = fix.begin([2; 16], 500, CONN_A);
        assert_eq!(b2.timeout_seconds, 300);
        // Below min (0 was tested above; 1 is fine).
        let b3 = fix.begin([3; 16], 1, CONN_A);
        assert_eq!(b3.timeout_seconds, 1);
    })
}

#[test]
fn txn_begin_replays_on_same_id() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let b1 = fix.begin([4; 16], 60, CONN_A);
        fix.clock.set_unix(b1.started_at_unix_nanos + 1);
        let b2 = fix.begin([4; 16], 60, CONN_A);
        assert_eq!(b1.started_at_unix_nanos, b2.started_at_unix_nanos);
        assert_eq!(b1.timeout_seconds, b2.timeout_seconds);
    })
}

#[test]
fn expired_txn_swept_on_next_op() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [5; 16];
        fix.begin(txn, 1, CONN_A); // 1-sec timeout.
        fix.clock.advance(Duration::from_secs(1));
        // Now an in-txn encode must fail with TxnExpired.
        let err = fix.encode(txn, [99; 16], "x", 1, CONN_A).await.unwrap_err();
        assert!(matches!(err, OpError::TxnExpired));
    })
}

#[test]
fn op_with_unknown_txn_id_returns_txn_not_found() {
    // The id has never been created — distinct from "was active and
    // expired". Used by the shell to tell a typo from a stale txn.
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let err = fix
            .encode([99; 16], [100; 16], "x", 1, CONN_A)
            .await
            .unwrap_err();
        assert!(matches!(err, OpError::TxnNotFound), "got {err:?}");
        assert_eq!(err.error_code(), ErrorCode::TxnNotFound);
    })
}

#[test]
fn op_against_committed_txn_returns_txn_expired() {
    // The id IS real — it was Active, then we committed it. Subsequent
    // ops against it must surface as `TxnExpired` (not `TxnNotFound`)
    // so the shell shows a different message than the typo case.
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [110; 16];
        fix.begin(txn, 60, CONN_A);
        fix.encode(txn, [111; 16], "first", 111, CONN_A)
            .await
            .unwrap();
        fix.finish(txn, CONN_A);

        let err = fix
            .encode(txn, [112; 16], "after", 1, CONN_A)
            .await
            .unwrap_err();
        assert!(matches!(err, OpError::TxnExpired), "got {err:?}");
        assert_eq!(err.error_code(), ErrorCode::TxnExpired);
    })
}

#[test]
fn commit_replay_returns_cached_response() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [120; 16];
        fix.begin(txn, 60, CONN_A);
        fix.encode(txn, [121; 16], "once", 121, CONN_A)
            .await
            .unwrap();

        let c1 = fix.finish(txn, CONN_A);
        let c2 = fix.finish(txn, CONN_A);
        assert_eq!(c1.committed_at_unix_nanos, c2.committed_at_unix_nanos);
        assert_eq!(c1.operations_applied, c2.operations_applied);
    })
}

#[test]
fn txn_extends_on_each_op_inside_window() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [140; 16];
        // Each encode refreshes the one-second idle window.
        fix.begin(txn, 1, CONN_A);
        fix.encode(txn, [141; 16], "a", 141, CONN_A).await.unwrap();
        fix.clock.advance(Duration::from_millis(600));
        fix.encode(txn, [142; 16], "b", 142, CONN_A).await.unwrap();
        fix.clock.advance(Duration::from_millis(600));
        fix.encode(txn, [143; 16], "c", 143, CONN_A).await.unwrap();
        fix.clock.advance(Duration::from_millis(600));
        // The last activity was 600 ms ago, within the refreshed deadline.
        let resp = fix.finish(txn, CONN_A);
        assert_eq!(resp.operations_applied, 3);
    })
}

#[test]
fn txn_expires_after_idle_window() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [150; 16];
        fix.begin(txn, 1, CONN_A);
        fix.encode(txn, [151; 16], "alive", 151, CONN_A)
            .await
            .unwrap();
        // Advance to the exact idle cutoff with no activity.
        fix.clock.advance(Duration::from_secs(1));
        // Commit must report expired.
        let err = fix
            .claim(txn, CONN_A)
            .err()
            .expect("commit must be refused");
        assert!(matches!(err, OpError::TxnExpired), "got {err:?}");
    })
}

#[test]
fn txn_at_exactly_1000_commits_fine() {
    // Boundary test: a buffer filled to exactly MAX_TXN_OPS must still
    // commit. The 1001st op is what fails — not the 1000th.
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [160; 16];
        fix.begin(txn, 300, CONN_A); // generous timeout
        for i in 0..1000u32 {
            buffer_encode(&fix, txn, i)
                .await
                .unwrap_or_else(|e| panic!("encode #{i} failed: {e:?}"));
        }
        let c = fix.finish(txn, CONN_A);
        assert_eq!(
            c.operations_applied, 1000,
            "exactly-MAX_TXN_OPS commit must apply all ops"
        );
    })
}

#[test]
fn txn_rejects_op_beyond_1000_cap() {
    // Append-time check: the 1000th op succeeds, the 1001st returns
    // TransactionTooLarge. The space learns about the cap immediately
    // rather than burning thousands of doomed ops only to be rejected
    // at TXN_COMMIT.
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [161; 16];
        fix.begin(txn, 300, CONN_A);
        for i in 0..1000u32 {
            buffer_encode(&fix, txn, i)
                .await
                .unwrap_or_else(|e| panic!("encode #{i} failed: {e:?}"));
        }
        // The 1001st op must fail with TransactionTooLarge carrying
        // the current ops count + cap, so the client can surface a useful
        // message.
        let err = buffer_encode(&fix, txn, 1000).await.unwrap_err();
        match err {
            OpError::TransactionTooLarge { ops, cap } => {
                assert_eq!(ops, 1000, "ops should report the current buffered count");
                assert_eq!(cap, 1000, "cap should report MAX_TXN_OPS");
            }
            other => panic!("expected TransactionTooLarge, got {other:?}"),
        }
        // Wire-level error code maps to the dedicated TransactionTooLarge
        // code (not generic Conflict or InvalidArgument) so clients
        // can detect it programmatically.
        let err = buffer_encode(&fix, txn, 1001).await.unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::TransactionTooLarge);

        let err = dispatch_forget(&fix, forget_req(u128::MAX, [222; 16], Some(txn)))
            .await
            .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::TransactionTooLarge);

        // The buffer is intact at exactly 1000 — commit must succeed.
        // (Append-time rejection MUST NOT corrupt the buffer.)
        let c = fix.finish(txn, CONN_A);
        assert_eq!(c.operations_applied, 1000);
    })
}

#[test]
fn txn_replay_still_works_when_buffer_is_full() {
    // Edge case: at the cap, an idempotent re-submit of an already-
    // buffered request_id MUST still replay (return cached response)
    // — the replay path doesn't grow the buffer, so the cap doesn't
    // apply. Otherwise an space's automatic retry on a flaky
    // connection would fail the moment it hit the cap.
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [162; 16];
        fix.begin(txn, 300, CONN_A);
        let mut first_id: u128 = 0;
        for i in 0..1000u32 {
            let resp = buffer_encode(&fix, txn, i)
                .await
                .unwrap_or_else(|e| panic!("encode #{i} failed: {e:?}"));
            if i == 500 {
                first_id = resp;
            }
        }
        // Re-submit op #500 — same request_id, same params — should
        // hit the replay cache and return the same memory id, not
        // bump the buffer to 1001.
        let replay = buffer_encode(&fix, txn, 500)
            .await
            .expect("idempotent replay at-cap must succeed");
        assert_eq!(
            replay, first_id,
            "replayed encode must return the cached memory id"
        );
        // Commit still works.
        let c = fix.finish(txn, CONN_A);
        assert_eq!(c.operations_applied, 1000);
    })
}

#[test]
fn txn_idle_cutoff_is_independent_of_wall_clock() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [203; 16];
        fix.begin(txn, 1, CONN_A);
        fix.clock.set_unix(u64::MAX);
        fix.clock.advance(Duration::from_nanos(999_999_999));
        fix.encode(txn, [204; 16], "refresh", 204, CONN_A)
            .await
            .unwrap();
        fix.clock.set_unix(0);
        fix.clock.advance(Duration::from_nanos(999_999_999));
        fix.encode(txn, [205; 16], "refresh again", 205, CONN_A)
            .await
            .unwrap();
        fix.clock.set_unix(u64::MAX);
        fix.clock.advance(Duration::from_secs(1));
        let err = fix
            .claim(txn, CONN_A)
            .err()
            .expect("commit must be refused");
        assert!(matches!(err, OpError::TxnExpired));
        fix.clock.advance(Duration::from_nanos(29_999_999_999));
        assert!(matches!(fix.claim(txn, CONN_A), Err(OpError::TxnExpired)));
        fix.clock.advance(Duration::from_nanos(1));
        assert!(matches!(fix.claim(txn, CONN_A), Err(OpError::TxnNotFound)));
    })
}

#[test]
fn txn_noop_forget_shares_phase_capacity() {
    use brain_ops::handlers::txn::MAX_TXN_OPS;

    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [204; 16];
        fix.begin(txn, 60, CONN_A);
        buffer_encode(&fix, txn, 0).await.unwrap();

        for i in 1..MAX_TXN_OPS {
            let response = dispatch_forget(&fix, forget_req(u128::MAX, rid(205, i), Some(txn)))
                .await
                .unwrap();
            assert!(response.was_already_forgotten);
        }
        let err = dispatch_forget(
            &fix,
            forget_req(u128::MAX, rid(205, MAX_TXN_OPS), Some(txn)),
        )
        .await
        .unwrap_err();
        assert!(matches!(
            err,
            OpError::TransactionTooLarge {
                ops: MAX_TXN_OPS,
                cap: MAX_TXN_OPS
            }
        ));
        assert!(
            dispatch_forget(&fix, forget_req(u128::MAX, rid(205, 1), Some(txn)))
                .await
                .unwrap()
                .was_already_forgotten
        );
        assert_eq!(fix.finish(txn, CONN_A).operations_applied, 1);
    })
}

#[test]
fn txn_forget_replays_reply_with_buffered_link_count() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let source = fix.seed("edge source");
        let target = fix.seed("edge target");
        let txn = [223; 16];
        fix.begin(txn, 60, CONN_A);
        fix.send(link_req(
            source,
            target,
            EdgeKindWire::Caused,
            1.0,
            [224; 16],
            Some(txn),
        ))
        .await
        .unwrap();

        let request_id = [225; 16];
        let first = dispatch_forget(&fix, forget_req(target, request_id, Some(txn)))
            .await
            .unwrap();
        assert_eq!(first.memory_id, target);
        assert!(!first.was_already_forgotten);
        assert_eq!(first.edges_removed, 1);

        let replay = dispatch_forget(&fix, forget_req(target, request_id, Some(txn)))
            .await
            .unwrap();
        assert_eq!(
            ResponseBody::Forget(first).encode(),
            ResponseBody::Forget(replay).encode()
        );

        let mut changed = forget_req(target, request_id, Some(txn));
        let RequestBody::Forget(body) = &mut changed.1 else {
            unreachable!("forget_req builds FORGET");
        };
        body.mode = ForgetMode::Hard;
        let err = dispatch_forget(&fix, changed).await.unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::Conflict);
        assert_eq!(fix.abort(txn, CONN_A).unwrap().operations_discarded, 2);
    })
}

#[test]
fn txn_dispatch_replay_retention_uses_monotonic_cutoff() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let committed_id = [201; 16];
        let aborted_id = [202; 16];
        let begun = fix.begin(committed_id, 1, CONN_A);
        assert_eq!(begun.started_at_unix_nanos, fix.clock.unix_nanos());
        fix.clock.set_unix(0);
        fix.clock.advance(Duration::from_nanos(999_999_999));
        let committed = fix.finish(committed_id, CONN_A);
        assert_eq!(committed.committed_at_unix_nanos, 0);
        fix.begin(aborted_id, 1, CONN_A);
        let aborted = fix.abort(aborted_id, CONN_A).unwrap();
        fix.clock.set_unix(u64::MAX);
        fix.clock.advance(Duration::from_nanos(29_999_999_999));
        let replay = fix.finish(committed_id, CONN_A);
        assert_eq!(
            replay.committed_at_unix_nanos,
            committed.committed_at_unix_nanos
        );
        assert_eq!(replay.operations_applied, committed.operations_applied);
        assert_eq!(
            fix.abort(aborted_id, CONN_A).unwrap().operations_discarded,
            aborted.operations_discarded
        );
        fix.clock.set_unix(1);
        fix.clock.advance(Duration::from_nanos(1));
        assert!(matches!(
            fix.claim(committed_id, CONN_A),
            Err(OpError::TxnNotFound)
        ));
        assert!(matches!(
            fix.abort(aborted_id, CONN_A),
            Err(OpError::TxnNotFound)
        ));
    })
}

#[test]
fn txn_forget_counts_buffered_links_and_excludes_unlinks() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let a = fix.seed("edge source");
        let b = fix.seed("edge target");
        fix.published
            .seed_link(fix.space, a.into(), b.into(), brain_core::EdgeKind::Caused);

        let txn = [209; 16];
        fix.begin(txn, 60, CONN_A);
        let outcome = fix
            .send(unlink_req(a, b, EdgeKindWire::Caused, [210; 16], Some(txn)))
            .await
            .unwrap();
        assert!(unwrap_unlink(outcome).removed);
        let response = dispatch_forget(&fix, forget_req(b, [211; 16], Some(txn)))
            .await
            .unwrap();
        assert!(!response.was_already_forgotten);
        assert_eq!(response.edges_removed, 0);
        fix.abort(txn, CONN_A).unwrap();

        let txn = [212; 16];
        fix.begin(txn, 60, CONN_A);
        for (request_id, kind) in [
            ([213; 16], EdgeKindWire::Caused),
            ([214; 16], EdgeKindWire::Supports),
            ([215; 16], EdgeKindWire::Supports),
        ] {
            fix.send(link_req(a, b, kind, 1.0, request_id, Some(txn)))
                .await
                .unwrap();
        }
        let response = dispatch_forget(&fix, forget_req(b, [216; 16], Some(txn)))
            .await
            .unwrap();
        assert!(!response.was_already_forgotten);
        assert_eq!(response.edges_removed, 2);
    })
}

#[test]
fn foreign_connection_cannot_write_into_txn() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [172; 16];
        fix.begin(txn, 60, CONN_A);

        let err = fix
            .encode(txn, [173; 16], "b-injected", 1, CONN_B)
            .await
            .unwrap_err();
        assert!(matches!(err, OpError::TxnNotFound), "got {err:?}");
        assert_eq!(
            fix.finish(txn, CONN_A).operations_applied,
            0,
            "foreign write must not enter the txn buffer"
        );
    })
}

#[test]
fn foreign_connection_cannot_commit_or_abort_txn() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [174; 16];
        fix.begin(txn, 60, CONN_A);
        fix.encode(txn, [175; 16], "a-pending", 1, CONN_A)
            .await
            .unwrap();

        let commit_err = fix
            .claim(txn, CONN_B)
            .err()
            .expect("commit must be refused");
        assert!(
            matches!(commit_err, OpError::TxnNotFound),
            "got {commit_err:?}"
        );
        let abort_err = fix.abort(txn, CONN_B).unwrap_err();
        assert!(
            matches!(abort_err, OpError::TxnNotFound),
            "got {abort_err:?}"
        );
        assert_eq!(fix.finish(txn, CONN_A).operations_applied, 1);
    })
}

#[test]
fn auto_abort_sweep_is_noop_for_zero_session_id() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [230; 16];
        let no_session = [0; 16];
        fix.begin(txn, 30, no_session);
        fix.encode(txn, [231; 16], "still-here", 1, no_session)
            .await
            .unwrap();
        let aborted = fix.store.abort_orphaned_for_connection(no_session);
        assert!(aborted.is_empty(), "zero connection_id must be a no-op");
        assert_eq!(fix.finish(txn, no_session).operations_applied, 1);
    })
}

#[test]
fn phantom_link_refusal_preserves_buffered_encode() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [40; 16];
        fix.begin(txn, 60, CONN_A);
        let mid = fix.encode(txn, [41; 16], "alpha", 1, CONN_A).await.unwrap();
        let phantom = MemoryId::pack(fix.published.namespace().raw(), 999, 1);
        let err = fix
            .send(link_req(
                mid,
                phantom.into(),
                EdgeKindWire::Caused,
                1.0,
                [42; 16],
                Some(txn),
            ))
            .await
            .unwrap_err();
        assert!(matches!(err, OpError::NotFound { .. }));
        assert_eq!(fix.finish(txn, CONN_A).operations_applied, 1);
    })
}

#[test]
fn session_drop_aborts_open_txns() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn = [200; 16];
        fix.begin(txn, 30, CONN_A);
        let first = fix
            .encode(txn, [201; 16], "draft-1", 1, CONN_A)
            .await
            .unwrap();
        let second = fix
            .encode(txn, [202; 16], "draft-2", 2, CONN_A)
            .await
            .unwrap();
        assert_eq!(fix.store.abort_orphaned_for_connection(CONN_A), vec![txn]);
        let err = fix
            .claim(txn, CONN_A)
            .err()
            .expect("dropped session cannot commit");
        assert!(matches!(err, OpError::TxnExpired), "got {err:?}");
        for id in [first, second] {
            assert!(fix
                .published
                .read(fix.space)
                .memory_get(id.into())
                .unwrap()
                .is_none());
        }
    })
}

#[test]
fn session_drop_does_not_affect_other_sessions() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let txn_a = [210; 16];
        let txn_b = [211; 16];
        fix.begin(txn_a, 30, CONN_A);
        fix.begin(txn_b, 30, CONN_B);
        fix.encode(txn_b, [212; 16], "from-b", 1, CONN_B)
            .await
            .unwrap();
        assert_eq!(fix.store.abort_orphaned_for_connection(CONN_A), vec![txn_a]);
        assert_eq!(fix.finish(txn_b, CONN_B).operations_applied, 1);
    })
}

#[test]
fn reconnect_after_drop_sees_clean_state() {
    run_in_glommio(|| async {
        let fix = Fixture::new();
        let old_txn = [220; 16];
        fix.begin(old_txn, 30, CONN_A);
        fix.encode(old_txn, [221; 16], "lost-draft", 1, CONN_A)
            .await
            .unwrap();
        assert_eq!(
            fix.store.abort_orphaned_for_connection(CONN_A),
            vec![old_txn]
        );
        let new_txn = [222; 16];
        fix.begin(new_txn, 30, CONN_B);
        fix.encode(new_txn, [223; 16], "fresh-draft", 2, CONN_B)
            .await
            .unwrap();
        let authority = fix.authority(&fix.caller(CONN_B));
        fix.store
            .with_scoped_buffer(new_txn, &authority, |buffer| {
                let operations = buffer.ordered_operations()?;
                let texts: Vec<_> = operations
                    .iter()
                    .filter_map(|operation| match operation {
                        brain_ops::handlers::txn::TxnBufferOperation::Encode(encode) => {
                            Some(encode.text.as_str())
                        }
                        _ => None,
                    })
                    .collect();
                assert!(texts.contains(&"fresh-draft"));
                assert!(!texts.contains(&"lost-draft"));
                Ok(())
            })
            .unwrap();
        assert_eq!(fix.finish(new_txn, CONN_B).operations_applied, 1);
    })
}

#[test]
fn txn_forget_edge_count_follows_buffer_order() {
    run_in_glommio(|| async {
        // A symmetric edge is two directed rows; the last LINK or UNLINK of an edge decides it.
        for (case, kind, seed, expect_forget, expect_edge) in [
            (
                "reverse unlink",
                EdgeKindWire::SimilarTo,
                false,
                Some(0),
                false,
            ),
            (
                "reverse relink",
                EdgeKindWire::SimilarTo,
                true,
                Some(2),
                true,
            ),
            (
                "reverse relink without forget",
                EdgeKindWire::SimilarTo,
                true,
                None,
                true,
            ),
            ("directed relink", EdgeKindWire::Caused, true, Some(1), true),
            (
                "link without unlink",
                EdgeKindWire::SimilarTo,
                false,
                Some(2),
                true,
            ),
            (
                "unlink before first link",
                EdgeKindWire::SimilarTo,
                false,
                Some(2),
                true,
            ),
        ] {
            let fix = Fixture::new();
            let a = fix.seed("edge source");
            let b = fix.seed("edge target");
            let txn = [3; 16];
            let send = |body| fix.send(body);
            let link = |from, to, id, txn| link_req(from, to, kind, 1.0, [id; 16], txn);
            let unlink = |from, to, id| unlink_req(from, to, kind, [id; 16], Some(txn));

            if seed {
                fix.published
                    .seed_link(fix.space, a.into(), b.into(), kind.into());
            }
            fix.begin(txn, 60, CONN_A);
            match case {
                "reverse unlink" => {
                    send(link(a, b, 5, Some(txn))).await.unwrap();
                    assert!(unwrap_unlink(send(unlink(b, a, 6)).await.unwrap()).removed);
                }
                "link without unlink" => {
                    send(link(a, b, 5, Some(txn))).await.unwrap();
                }
                _ => {
                    assert_eq!(
                        unwrap_unlink(send(unlink(a, b, 6)).await.unwrap()).removed,
                        seed,
                        "{case}"
                    );
                    let (from, to) = if brain_core::EdgeKind::from(kind).is_symmetric() {
                        (b, a)
                    } else {
                        (a, b)
                    };
                    send(link(from, to, 5, Some(txn))).await.unwrap();
                }
            }

            if let Some(count) = expect_forget {
                let first = dispatch_forget(&fix, forget_req(a, [7; 16], Some(txn)))
                    .await
                    .unwrap();
                assert!(!first.was_already_forgotten, "{case}");
                assert_eq!(first.edges_removed, count, "{case}");
                let retry = dispatch_forget(&fix, forget_req(a, [7; 16], Some(txn)))
                    .await
                    .unwrap();
                assert_eq!(
                    ResponseBody::Forget(first).encode(),
                    ResponseBody::Forget(retry).encode(),
                    "{case}"
                );
            }
            let authority = fix.authority(&fix.caller(CONN_A));
            fix.store
                .with_scoped_buffer(txn, &authority, |buffer| {
                    let symmetric = brain_core::EdgeKind::from(kind).is_symmetric();
                    let links = buffer.linked_edges_at(a.into());
                    for (from, to) in [(a, b), (b, a)] {
                        assert_eq!(
                            links.contains(&(from.into(), kind.into(), to.into())),
                            expect_edge && (symmetric || (from, to) == (a, b)),
                            "{case}: {from} -> {to}"
                        );
                    }
                    Ok(())
                })
                .unwrap();
        }
    })
}

#[test]
fn txn_forget_counts_buffered_inline_edges() {
    use brain_ops::handlers::txn::{BufferedEdgeSpec, BufferedEncode};

    run_in_glommio(|| async {
        let fix = Fixture::new();
        let target = fix.seed("inline edge target");
        let txn = [218; 16];
        fix.begin(txn, 60, CONN_A);
        let caller = fix.caller(CONN_A);
        let authority = fix.authority(&caller);
        let prepared = fix
            .prepare_encode(txn, [219; 16], "inline edge source", &caller, &authority)
            .unwrap();
        let vector = prepared
            .embed(brain_ops::WriteEmbedHedge::Off)
            .await
            .unwrap();
        let source = MemoryId::pack(fix.published.namespace().raw(), 2, 1);
        let buffered = prepared
            .into_buffered_encode(source, vector, fix.clock.unix_nanos())
            .unwrap();
        fix.store
            .admit_scoped_encode(
                txn,
                &authority,
                BufferedEncode {
                    content_hash: buffered.content_hash,
                    edges: vec![BufferedEdgeSpec {
                        target: target.into(),
                        kind: brain_core::EdgeKind::Caused,
                        weight: 1.0,
                    }],
                    ..buffered
                },
            )
            .unwrap();

        let response = dispatch_forget(&fix, forget_req(source.into(), [220; 16], Some(txn)))
            .await
            .unwrap();
        assert!(!response.was_already_forgotten);
        assert_eq!(response.edges_removed, 1);
    })
}

#[test]
fn txn_noop_forget_replays_and_conflicts() {
    use brain_metadata::{MetadataDb, SpaceMemoryState, SpacePlacements};
    use brain_storage::{wal::payload, SpaceGenerationPaths};
    use std::num::NonZeroU64;

    run_in_glommio(|| async {
        let fix = Fixture::new();
        let forgotten = fix.seed("forgotten");
        {
            let namespace = fix.published.namespace();
            let stores = &fix.published.context().executor.stores;
            let locator = stores.catalog().lookup(namespace).unwrap();
            let tenant = stores.get(namespace).unwrap();
            let placement = SpacePlacements::new(tenant.db(), locator.uuid(), NonZeroU64::MIN)
                .unwrap()
                .lookup(fix.space)
                .unwrap()
                .unwrap();
            let root = stores.shared().path().parent().unwrap();
            let paths =
                SpaceGenerationPaths::new(root, &locator, placement.intent().identity()).unwrap();
            let records = MetadataDb::open(paths.records()).unwrap();
            let write = records.write_txn().unwrap();
            let previous = records
                .forget_memory_in_txn(
                    &write,
                    1,
                    fix.clock.unix_nanos(),
                    &payload::ForgetPayload {
                        memory_id: forgotten.into(),
                        request_id: brain_core::RequestId::from([201; 16]),
                        space_id: fix.space,
                        namespace_id: namespace,
                        mode: payload::ForgetMode::Soft,
                        reason: payload::ForgetReason::ClientRequest,
                    },
                )
                .unwrap();
            assert_eq!(previous, SpaceMemoryState::Active);
            write.commit().unwrap();
        }
        let txn = [202; 16];
        fix.begin(txn, 60, CONN_A);

        for (i, memory_id) in [forgotten, u128::MAX].into_iter().enumerate() {
            let request_id = rid(203, i as u32);
            let first = dispatch_forget(&fix, forget_req(memory_id, request_id, Some(txn)))
                .await
                .unwrap();
            assert_eq!(first.memory_id, memory_id);
            assert!(first.was_already_forgotten);
            assert_eq!(first.edges_removed, 0);
            let replay = dispatch_forget(&fix, forget_req(memory_id, request_id, Some(txn)))
                .await
                .unwrap();
            assert_eq!(
                ResponseBody::Forget(first).encode(),
                ResponseBody::Forget(replay).encode()
            );
            let mut changed = forget_req(memory_id, request_id, Some(txn));
            let RequestBody::Forget(body) = &mut changed.1 else {
                unreachable!("forget_req builds FORGET");
            };
            body.mode = ForgetMode::Hard;
            let err = dispatch_forget(&fix, changed).await.unwrap_err();
            // Network dispatch maps this conflict to IdempotencyConflict.
            assert_eq!(err.error_code(), ErrorCode::Conflict);
        }

        assert_eq!(fix.abort(txn, CONN_A).unwrap().operations_discarded, 0);
    })
}
