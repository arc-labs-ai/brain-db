//! Integration tests for SUBSCRIBE.
//!
//! Covers:
//! - **Lifecycle**: register/unregister, NotFound on unknown stream,
//!   NotYetImplemented on `similar_to`.
//! - **Publication**: encode and forget publish events with
//!   monotonically increasing LSNs; TXN_COMMIT publishes all
//!   buffered events in order; TXN_ABORT publishes nothing.
//! - **Filter**: session_filter / kinds / null / combined.
//! - **Dispatcher** (`handle_subscribe`): first-event match,
//!   timeout, `LsnTooOld` for `from_lsn=Some`.
//! - **Backpressure**: a lagged subscriber surfaces `Overloaded`,
//!   `final_lsn` stays frozen at `started_at_lsn`.
//!
//! Runs on Glommio via `run_in_glommio` — same runtime production
//! uses (`brain_ops::dispatch` lives inside the per-shard executor).

use std::sync::Arc;
use std::time::Duration;

use brain_core::{MemoryId, MemoryKind, SessionId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{
    dispatch, ErrorCode, EventBus, EventEnvelope, OpError, OpsContext, ParsedFilter,
    RealWriterHandle,
};
use brain_planner::{SharedMetadataDb, WriterHandle};
use brain_protocol::envelope::request::{
    EncodeRequest, ForgetMode, ForgetRequest, MemoryKindWire, RequestBody, SimilarityFilter,
    SubscribeRequest, SubscriptionFilter, TxnBeginRequest, TxnCommitRequest, UnsubscribeRequest,
};
use brain_protocol::envelope::response::{EventType, ResponseBody};
use futures_lite::FutureExt;
use tokio::sync::broadcast;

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
// Fixture: builds an OpsContext where the writer publishes onto the
// same bus the context's registry reads from.
// ---------------------------------------------------------------------------

struct Fixture {
    ctx: OpsContext,
    bus: Arc<EventBus>,
    _tempdir: tempfile::TempDir,
}

fn build_fixture() -> Fixture {
    build_fixture_with(EventBus::default())
}

fn build_fixture_with_capacity(cap: usize) -> Fixture {
    build_fixture_with(EventBus::new(cap))
}

fn build_fixture_with(bus: EventBus) -> Fixture {
    let bus = Arc::new(bus);
    let tempdir = tempfile::tempdir().unwrap();
    let db_path = tempdir.path().join("metadata.redb");
    let metadata: SharedMetadataDb = Arc::new(MetadataDb::open(&db_path).unwrap());
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    // One resolver for the writer and the executor both: a second over this
    // shard root could not open the per-namespace file redb already holds.
    let stores = brain_ops::test_support::keyed_stores_for_tests(metadata, tempdir.path());
    let writer =
        Arc::new(RealWriterHandle::new(stores.clone(), hnsw_writer).with_event_bus(bus.clone()));
    let executor = brain_ops::test_support::executor_sharing_stores(
        Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
        shared,
        stores,
        writer as Arc<dyn WriterHandle>,
    );
    let ctx = brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)
        .with_event_bus(bus.clone())
        .with_subscribe_poll_window(Duration::from_millis(200));
    Fixture {
        ctx,
        bus,
        _tempdir: tempdir,
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

// `_kind` is accepted for call-site compatibility but ignored: the
// write router decides the memory kind now (always Episodic).
fn encode_req(
    request_id: [u8; 16],
    text: &str,
    session_id: u64,
    _kind: MemoryKindWire,
) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id,
        request_id,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

fn empty_filter() -> SubscriptionFilter {
    SubscriptionFilter {
        session_filter: None,
        kinds: None,
        similar_to: None,
        spaces: None,
        memory_ids: None,
    }
}

fn sub_req(filter: SubscriptionFilter) -> SubscribeRequest {
    SubscribeRequest {
        filter,
        include_history: false,
        from_lsn: None,
        max_inflight: 100,
        act_as: None,
    }
}

async fn do_encode(ctx: &OpsContext, req: EncodeRequest) -> u128 {
    let outcome = dispatch(
        RequestBody::Encode(req),
        brain_ops::RequestCaller::for_tests(),
        ctx,
    )
    .await
    .unwrap();
    match single_body(outcome) {
        ResponseBody::Encode(r) => r.memory_id,
        other => panic!("expected Encode resp, got {other:?}"),
    }
}

async fn do_forget(ctx: &OpsContext, memory_id: u128, request_id: [u8; 16]) {
    let req = ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
        request_id,
        txn_id: None,
        act_as: None,
    };
    let outcome = dispatch(
        RequestBody::Forget(req),
        brain_ops::RequestCaller::for_tests(),
        ctx,
    )
    .await
    .unwrap();
    match single_body(outcome) {
        ResponseBody::Forget(_) => {}
        other => panic!("expected Forget resp, got {other:?}"),
    }
}

/// Drain matching events out of a receiver with a bounded wait.
/// Races the broadcast `recv()` against a Glommio timer.
async fn try_recv(
    rx: &mut broadcast::Receiver<EventEnvelope>,
    timeout: Duration,
) -> Option<EventEnvelope> {
    let recv_arm = async { Some(rx.recv().await) };
    let timer_arm = async {
        glommio::timer::sleep(timeout).await;
        None
    };
    match recv_arm.or(timer_arm).await {
        Some(Ok(env)) => Some(env),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Lifecycle (3).
// ---------------------------------------------------------------------------

#[test]
fn lifecycle_subscribe_then_unsubscribe_returns_final_lsn() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let handle = fix
            .ctx
            .subscriptions
            .register(&sub_req(empty_filter()))
            .unwrap();
        assert_eq!(handle.target_stream_id, 1);
        assert_eq!(handle.started_at_lsn, 0);
        let final_lsn = fix
            .ctx
            .subscriptions
            .unregister(handle.target_stream_id)
            .unwrap();
        assert_eq!(final_lsn, 0);
        assert_eq!(fix.ctx.subscriptions.active_count(), 0);
    })
}

#[test]
fn lifecycle_unsubscribe_unknown_stream_id_returns_not_found() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let resp = dispatch(
            RequestBody::Unsubscribe(UnsubscribeRequest {
                target_stream_id: 99,
            }),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await;
        let err = resp.unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::NotFound);
    })
}

#[test]
fn lifecycle_similar_to_filter_valid_threshold_registers() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut filter = empty_filter();
        filter.similar_to = Some(SimilarityFilter {
            reference_memory_id: 1,
            threshold: 0.5,
        });
        // A well-formed similarity filter now registers cleanly — the
        // reference vector is resolved shard-side by the connection
        // layer, not here.
        fix.ctx
            .subscriptions
            .register(&sub_req(filter))
            .expect("valid similarity filter registers");
    })
}

#[test]
fn lifecycle_similar_to_filter_rejects_nan_threshold() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut filter = empty_filter();
        filter.similar_to = Some(SimilarityFilter {
            reference_memory_id: 1,
            threshold: f32::NAN,
        });
        let err = match fix.ctx.subscriptions.register(&sub_req(filter)) {
            Err(e) => e,
            Ok(_) => panic!("expected InvalidRequest for NaN threshold"),
        };
        assert!(matches!(err, OpError::InvalidRequest(_)), "got {err:?}");
    })
}

// ---------------------------------------------------------------------------
// Event publication (4).
// ---------------------------------------------------------------------------

#[test]
fn publish_encode_emits_event_with_increasing_lsn() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut rx = fix.bus.receiver();
        let _id1 = do_encode(
            &fix.ctx,
            encode_req([1; 16], "alpha", 42, MemoryKindWire::Episodic),
        )
        .await;
        let _id2 = do_encode(
            &fix.ctx,
            encode_req([2; 16], "beta", 42, MemoryKindWire::Episodic),
        )
        .await;

        let e1 = try_recv(&mut rx, Duration::from_millis(500))
            .await
            .expect("first event");
        let e2 = try_recv(&mut rx, Duration::from_millis(500))
            .await
            .expect("second event");
        assert_eq!(e1.event_type, EventType::Encoded);
        assert_eq!(e2.event_type, EventType::Encoded);
        assert!(
            e2.lsn > e1.lsn,
            "lsn must strictly increase: {} then {}",
            e1.lsn,
            e2.lsn
        );
        assert_eq!(e1.session_id, SessionId(42));
        assert_eq!(e1.kind, MemoryKind::Episodic);
        assert_eq!(e1.text.as_deref(), Some("alpha"));
    })
}

#[test]
fn publish_txn_commit_emits_all_buffered_events_in_order() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut rx = fix.bus.receiver();
        let txn_id = [9; 16];

        // BEGIN.
        dispatch(
            RequestBody::TxnBegin(TxnBeginRequest {
                txn_id,
                timeout_seconds: 60,
                act_as: None,
            }),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();

        // Two encodes inside the txn — preview returns, no events yet.
        let id1 = match single_body(
            dispatch(
                RequestBody::Encode(EncodeRequest {
                    text: "one".into(),
                    session_id: 100,
                    request_id: [0xA; 16],
                    txn_id: Some(txn_id),
                    occurred_at_unix_nanos: None,
                    act_as: None,
                    wait: brain_protocol::WaitMode::Ack,
                    allow_duplicates: false,
                }),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        ) {
            ResponseBody::Encode(r) => r.memory_id,
            other => panic!("got {other:?}"),
        };
        let id2 = match single_body(
            dispatch(
                RequestBody::Encode(EncodeRequest {
                    text: "two".into(),
                    session_id: 100,
                    request_id: [0xB; 16],
                    txn_id: Some(txn_id),
                    occurred_at_unix_nanos: None,
                    act_as: None,
                    wait: brain_protocol::WaitMode::Ack,
                    allow_duplicates: false,
                }),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        ) {
            ResponseBody::Encode(r) => r.memory_id,
            other => panic!("got {other:?}"),
        };

        // No events before commit.
        assert!(
            try_recv(&mut rx, Duration::from_millis(50)).await.is_none(),
            "encodes-in-txn must not publish before commit"
        );

        // COMMIT.
        dispatch(
            RequestBody::TxnCommit(TxnCommitRequest { txn_id }),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();

        let e1 = try_recv(&mut rx, Duration::from_millis(500))
            .await
            .expect("first commit event");
        let e2 = try_recv(&mut rx, Duration::from_millis(500))
            .await
            .expect("second commit event");
        assert_eq!(e1.event_type, EventType::Encoded);
        assert_eq!(e2.event_type, EventType::Encoded);
        assert_eq!(e1.memory_id, MemoryId::from(id1));
        assert_eq!(e2.memory_id, MemoryId::from(id2));
        assert!(e2.lsn > e1.lsn);
    })
}

// ---------------------------------------------------------------------------
// Filter matching (4).
// ---------------------------------------------------------------------------

#[test]
fn filter_context_drops_off_context_events() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut filter = empty_filter();
        filter.session_filter = Some(vec![42]);
        let handle = fix.ctx.subscriptions.register(&sub_req(filter)).unwrap();
        let mut rx = handle.receiver;

        do_encode(
            &fix.ctx,
            encode_req([1; 16], "off", 7, MemoryKindWire::Episodic),
        )
        .await;
        do_encode(
            &fix.ctx,
            encode_req([2; 16], "on", 42, MemoryKindWire::Episodic),
        )
        .await;

        let mut matched = 0;
        for _ in 0..2 {
            if let Some(env) = try_recv(&mut rx, Duration::from_millis(200)).await {
                if handle.filter.matches(&env) {
                    matched += 1;
                    assert_eq!(env.session_id, SessionId(42));
                }
            }
        }
        assert_eq!(matched, 1);
    })
}

#[test]
fn filter_memory_ids_drops_off_target_memory_events() {
    run_in_glommio(|| async {
        let fix = build_fixture();

        // Encode first so we know the exact memory_id to scope the
        // subscription to — the filter must only admit events for THAT
        // memory, not the other one in flight on the same shard (this is
        // the scoped-progress-watch use case: a client wants to observe
        // one specific write's derivation without unrelated traffic).
        let target_id = do_encode(
            &fix.ctx,
            encode_req([1; 16], "target", 1, MemoryKindWire::Episodic),
        )
        .await;

        let mut filter = empty_filter();
        filter.memory_ids = Some(vec![target_id]);
        let handle = fix.ctx.subscriptions.register(&sub_req(filter)).unwrap();
        let mut rx = handle.receiver;

        do_encode(
            &fix.ctx,
            encode_req([2; 16], "other", 1, MemoryKindWire::Episodic),
        )
        .await;
        do_encode(
            &fix.ctx,
            encode_req([3; 16], "yet-another", 1, MemoryKindWire::Episodic),
        )
        .await;
        // A follow-up write against the SAME target memory_id (a forget —
        // a distinct event from the original encode) also matches — the
        // filter is keyed on memory_id, not on which write produced it.
        do_forget(&fix.ctx, target_id, [4; 16]).await;

        let mut matched_ids = Vec::new();
        for _ in 0..3 {
            if let Some(env) = try_recv(&mut rx, Duration::from_millis(200)).await {
                if handle.filter.matches(&env) {
                    matched_ids.push(env.memory_id);
                }
            }
        }
        assert_eq!(
            matched_ids,
            vec![MemoryId::from(target_id)],
            "only the forget event for the filtered memory_id must pass \
             (the other two memories' encodes must be dropped)",
        );
    })
}

// A kind-filter scenario that needs a non-Episodic event on the bus cannot
// be set up through ENCODE: the write router files every encode as Episodic,
// so the client cannot pick the kind. The filter-matching logic itself
// (kind/context AND-combine) is covered by `SubscriptionFilter::matches`
// unit tests.

#[test]
fn filter_null_passes_every_event() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let handle = fix
            .ctx
            .subscriptions
            .register(&sub_req(empty_filter()))
            .unwrap();
        let mut rx = handle.receiver;

        do_encode(
            &fix.ctx,
            encode_req([1; 16], "a", 1, MemoryKindWire::Episodic),
        )
        .await;
        do_encode(
            &fix.ctx,
            encode_req([2; 16], "b", 99, MemoryKindWire::Semantic),
        )
        .await;

        let mut matched = 0;
        for _ in 0..2 {
            if let Some(env) = try_recv(&mut rx, Duration::from_millis(200)).await {
                if handle.filter.matches(&env) {
                    matched += 1;
                }
            }
        }
        assert_eq!(matched, 2);
    })
}

// ---------------------------------------------------------------------------
// One-shot dispatcher (3).
// ---------------------------------------------------------------------------

#[test]
fn dispatcher_times_out_when_no_event_matches() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let err = dispatch(
            RequestBody::Subscribe(sub_req(empty_filter())),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::Overloaded);
    })
}

#[test]
fn dispatcher_with_from_lsn_returns_lsn_too_old() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = sub_req(empty_filter());
        req.from_lsn = Some(1);
        let err = dispatch(
            RequestBody::Subscribe(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::NotFound);
    })
}

#[test]
fn dispatcher_with_include_history_returns_not_found() {
    // The one-shot poller path has no WAL-replay machinery, so
    // `include_history` (like `from_lsn`) is rejected rather than
    // silently ignored and downgraded to a live-only subscription.
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = sub_req(empty_filter());
        req.include_history = true;
        let err = dispatch(
            RequestBody::Subscribe(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::NotFound);
    })
}

// ---------------------------------------------------------------------------
// Backpressure (1).
// ---------------------------------------------------------------------------

#[test]
fn lagged_subscriber_freezes_final_lsn_and_reports_overloaded() {
    run_in_glommio(|| async {
        // Small capacity so a few publishes overflow.
        let fix = build_fixture_with_capacity(4);

        // Build a registry handle but DON'T pump the receiver.
        let handle = fix
            .ctx
            .subscriptions
            .register(&sub_req(empty_filter()))
            .unwrap();
        let stream_id = handle.target_stream_id;
        let started = handle.started_at_lsn;
        let mut rx = handle.receiver;

        // Overflow the bus.
        for _ in 0..50 {
            fix.bus.publish(EventEnvelope {
                lsn: 0,
                event_type: EventType::Encoded,
                memory_id: MemoryId::from(1u128),
                session_id: SessionId(1),
                kind: MemoryKind::Episodic,
                salience: 0.5,
                timestamp_unix_nanos: 0,
                text: None,
                graph_payload: None,
                edge_payload: None,
                stage_kind: None,
                stage_outcome: None,
                stage_payload: None,
                space_id: brain_core::SpaceId::default(),
                vector: None,
            });
        }

        // First recv should report Lagged.
        let recv = rx.try_recv();
        assert!(
            matches!(recv, Err(broadcast::error::TryRecvError::Lagged(_))),
            "expected Lagged, got {recv:?}"
        );

        // final_lsn must not have advanced.
        assert_eq!(fix.ctx.subscriptions.final_lsn(stream_id), Some(started));
    })
}

// ---------------------------------------------------------------------------
// Cross-handler ordering (1).
// ---------------------------------------------------------------------------

#[test]
fn encode_then_forget_preserve_lsn_order() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut rx = fix.bus.receiver();
        let mid = do_encode(
            &fix.ctx,
            encode_req([1; 16], "x", 1, MemoryKindWire::Episodic),
        )
        .await;
        do_forget(&fix.ctx, mid, [2; 16]).await;

        let e1 = try_recv(&mut rx, Duration::from_millis(500))
            .await
            .expect("encode event");
        let e2 = try_recv(&mut rx, Duration::from_millis(500))
            .await
            .expect("forget event");
        assert_eq!(e1.event_type, EventType::Encoded);
        assert_eq!(e2.event_type, EventType::Forgotten);
        assert!(
            e2.lsn > e1.lsn,
            "forget LSN {} must follow encode LSN {}",
            e2.lsn,
            e1.lsn
        );
    })
}

// ---------------------------------------------------------------------------
// from_wal_record — unified-edge change feed.
// ---------------------------------------------------------------------------

mod wal_record_projection {
    use super::*;
    use brain_core::{
        EdgeKind, EdgeKindRef, EdgeOrigin, EntityId, NodeRef, RelationId, RelationTypeId,
        RequestId, SpaceId,
    };
    use brain_storage::wal::payload::{
        EdgePayload, EncodePayload, ForgetMode, ForgetPayload, ForgetReason, LinkPayload,
        PhaseBodyRecord, RelationLinkPayload, RelationSupersedePayload, RelationTombstonePayload,
        UnlinkPayload, WalPayload,
    };
    use brain_storage::wal::record::{Lsn, WalRecord};

    fn mid(slot: u64) -> MemoryId {
        MemoryId::pack(1, slot, 1)
    }

    fn entid(byte: u8) -> EntityId {
        let mut b = [0u8; 16];
        b[15] = byte;
        EntityId::from(b)
    }

    fn relid(byte: u8) -> RelationId {
        let mut b = [0u8; 16];
        b[0] = 0xA0;
        b[15] = byte;
        RelationId::from(b)
    }

    fn rec(p: WalPayload) -> WalRecord {
        WalRecord::from_typed(Lsn(7), 0, 1_700_000_000_000_000_000, 0xCAFE, &p)
    }

    /// The plaintext behind the sealed text these fixtures carry. Named so a
    /// test can say what a subscriber does NOT receive.
    const FIXTURE_TEXT: &str = "hello";

    /// Seal one ENCODE's payloads the way the encode path does, before the
    /// record is built. The record a crash leaves in the log holds ciphertext,
    /// so a projection fixture that held plaintext would be projecting a
    /// record no write path can produce.
    fn sealed_for(id: MemoryId) -> brain_metadata::recovery::memory::SealedMemoryPayloads {
        let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
        brain_metadata::recovery::memory::seal_encode_payloads(
            Some(&keys as &dyn brain_metadata::SubjectDataKeys),
            brain_metadata::RowScope::new(brain_core::NamespaceId::SYSTEM, SpaceId::default()),
            id,
            None,
            FIXTURE_TEXT,
            &vec![0.0f32; VECTOR_DIM],
        )
        .expect("the fixture key source holds the space-level payload key")
    }

    /// A change-feed record: the flagged `space_id (16 B) || CBOR(event)`
    /// frame `OpsContext::publish_notification` appends for every
    /// typed-graph event, under the same kind byte as the mutation's
    /// durable write record.
    fn change_feed_rec(
        kind: brain_storage::wal::kinds::WalRecordKind,
        space: SpaceId,
        event: &brain_protocol::GraphEventPayload,
    ) -> WalRecord {
        let mut body = Vec::with_capacity(16);
        body.extend_from_slice(&<[u8; 16]>::from(space));
        ciborium::into_writer(event, &mut body).unwrap();
        WalRecord {
            lsn: Lsn(7),
            kind,
            flags: brain_storage::wal::record::FLAG_SUBSCRIBE_EVENT,
            timestamp_ns: 1_700_000_000_000_000_000,
            space_id_lo64: 0,
            payload: body,
        }
    }

    fn spaceid(byte: u8) -> SpaceId {
        let mut b = [0u8; 16];
        b[15] = byte;
        SpaceId::from(b)
    }

    fn spaces_filter(s: SpaceId) -> ParsedFilter {
        ParsedFilter {
            spaces: Some(std::iter::once(s).collect()),
            ..ParsedFilter::default()
        }
    }

    // A replayed forget reaches a subscriber scoped to the space the forget
    // ran in, and no other space's subscriber.
    #[test]
    fn replayed_forget_is_scoped_to_the_space_it_ran_in() {
        let own = spaceid(9);
        let foreign = spaceid(10);
        let r = rec(WalPayload::Forget(ForgetPayload {
            memory_id: mid(1),
            request_id: RequestId::from([3u8; 16]),
            space_id: own,
            namespace_id: brain_core::NamespaceId::from(9),
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        }));
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].event_type, EventType::Forgotten);
        assert_eq!(envs[0].space_id, own);
        assert_ne!(
            envs[0].space_id,
            SpaceId::default(),
            "the default space is a real space, not a wildcard"
        );
        assert!(spaces_filter(own).matches(&envs[0]));
        assert!(!spaces_filter(foreign).matches(&envs[0]));
    }

    // A hard forget replays with the same space routing as a soft one.
    #[test]
    fn replayed_hard_forget_is_scoped_to_the_space_it_ran_in() {
        let own = spaceid(11);
        let r = rec(WalPayload::Forget(ForgetPayload {
            memory_id: mid(2),
            request_id: RequestId::from([4u8; 16]),
            space_id: own,
            namespace_id: brain_core::NamespaceId::from(11),
            mode: ForgetMode::Hard,
            reason: ForgetReason::ClientRequest,
        }));
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].space_id, own);
        assert!(spaces_filter(own).matches(&envs[0]));
        assert!(!spaces_filter(spaceid(12)).matches(&envs[0]));
    }

    // A replayed typed-graph event reaches a subscriber scoped to the space
    // the mutation ran in, and no other space's subscriber.
    #[test]
    fn replayed_typed_graph_event_is_scoped_to_its_space() {
        use brain_protocol::GraphEventPayload;
        let own = spaceid(13);
        let mut body = Vec::new();
        ciborium::into_writer(
            &GraphEventPayload::EntityCreated(brain_protocol::EntityCreatedEvent {
                entity_id: entid(7).to_bytes(),
                entity_type_id: 1,
                canonical_name: "acme".to_string(),
            }),
            &mut body,
        )
        .unwrap();
        let p = WalPayload::PhaseBody(PhaseBodyRecord::new(
            brain_storage::wal::kinds::WalRecordKind::EntityCreate,
            own,
            body,
        ));
        let r = WalRecord::from_typed(
            Lsn(8),
            brain_storage::wal::record::FLAG_SUBSCRIBE_EVENT,
            1_700_000_000_000_000_000,
            0xCAFE,
            &p,
        );
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].event_type, EventType::EntityCreated);
        assert_eq!(envs[0].space_id, own);
        assert!(spaces_filter(own).matches(&envs[0]));
        assert!(!spaces_filter(spaceid(14)).matches(&envs[0]));
    }

    // A replayed link carries its source memory, so a subscriber scoped to
    // that memory receives the replayed edge event.
    #[test]
    fn replayed_link_carries_its_source_memory_and_origin() {
        let r = rec(WalPayload::Link(LinkPayload {
            source: NodeRef::Memory(mid(4)),
            target: NodeRef::Memory(mid(5)),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.4,
            origin: EdgeOrigin::AutoDerived,
            space_id: spaceid(20),
            namespace_id: brain_core::NamespaceId::from(20),
        }));
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].memory_id, mid(4));
        let ep = envs[0].edge_payload.as_ref().unwrap();
        assert_eq!(
            ep.origin,
            brain_metadata::tables::edge::origin::AUTO_DERIVED
        );
        let scoped = ParsedFilter {
            memory_ids: Some(std::iter::once(mid(4)).collect()),
            ..ParsedFilter::default()
        };
        assert!(scoped.matches(&envs[0]));
        let other = ParsedFilter {
            memory_ids: Some(std::iter::once(mid(9)).collect()),
            ..ParsedFilter::default()
        };
        assert!(!other.matches(&envs[0]));
    }

    // A replayed unlink carries its source memory.
    #[test]
    fn replayed_unlink_carries_its_source_memory() {
        let r = rec(WalPayload::Unlink(UnlinkPayload {
            source: NodeRef::Memory(mid(6)),
            target: NodeRef::Memory(mid(7)),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            edge_seq: 0,
            space_id: spaceid(21),
            namespace_id: brain_core::NamespaceId::from(21),
        }));
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].memory_id, mid(6));
    }

    #[test]
    fn link_payload_projects_to_edge_added_event() {
        let r = rec(WalPayload::Link(LinkPayload {
            source: NodeRef::Memory(mid(1)),
            target: NodeRef::Memory(mid(2)),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            weight: 0.7,
            origin: EdgeOrigin::Explicit,
            space_id: spaceid(22),
            namespace_id: brain_core::NamespaceId::from(22),
        }));
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].event_type, EventType::EdgeAdded);
        let ep = envs[0].edge_payload.as_ref().expect("edge_payload");
        assert_eq!(ep.edge_kind_tag, 0, "Builtin tag");
        assert_eq!(ep.edge_kind_byte, EdgeKind::Caused as u8);
        assert!((ep.weight - 0.7).abs() < 1e-6);
        assert!(ep.relation_id.is_none());
        assert!(ep.relation_type_id.is_none());
        assert!(envs[0].graph_payload.is_none());
    }

    #[test]
    fn unlink_payload_projects_to_edge_removed_event() {
        let r = rec(WalPayload::Unlink(UnlinkPayload {
            source: NodeRef::Memory(mid(1)),
            target: NodeRef::Memory(mid(2)),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            edge_seq: 0,
            space_id: spaceid(23),
            namespace_id: brain_core::NamespaceId::from(23),
        }));
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].event_type, EventType::EdgeRemoved);
        let ep = envs[0].edge_payload.as_ref().unwrap();
        assert_eq!(ep.edge_kind_tag, 0);
        assert_eq!(ep.edge_kind_byte, EdgeKind::SimilarTo as u8);
    }

    fn sample_relation_link(relation: u8, from: u8, to: u8) -> RelationLinkPayload {
        RelationLinkPayload {
            relation_id: relid(relation),
            from: NodeRef::Entity(entid(from)),
            to: NodeRef::Entity(entid(to)),
            relation_type_id: RelationTypeId::from(42),
            chain_root: relid(relation),
            confidence: 0.9,
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            supersedes: None,
            evidence: vec![],
            extractor_id: 1,
            is_symmetric: false,
            sealed_properties: vec![],
            subject: None,
            extracted_at_unix_nanos: 0,
            space_id: spaceid(30),
            namespace_id: brain_core::NamespaceId::SYSTEM,
            session_id: brain_core::SessionId::from(88),
            relation_type_intern_hint: None,
        }
    }

    // A relation create publishes exactly one event, a RelationCreated
    // carrying the relation's qname and endpoints. Replay delivers that
    // same event from the change-feed record, and the durable write record
    // of the same mutation delivers nothing — a subscriber filtering on
    // event type sees the identical type live and on replay.
    #[test]
    fn relation_create_replays_as_the_relation_created_event_it_published() {
        use brain_protocol::{GraphEventPayload, RelationCreatedEvent};
        let own = spaceid(30);
        let event = GraphEventPayload::RelationCreated(RelationCreatedEvent {
            relation_id: relid(5).to_bytes(),
            relation_type: "hr:employs".into(),
            from: entid(2).to_bytes(),
            to: entid(3).to_bytes(),
        });
        let r = change_feed_rec(
            brain_storage::wal::kinds::WalRecordKind::RelationCreate,
            own,
            &event,
        );
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].event_type, EventType::RelationCreated);
        assert_eq!(envs[0].graph_payload.as_ref(), Some(&event));
        assert!(
            envs[0].edge_payload.is_none(),
            "the live publish carries the graph event, not an edge payload"
        );
        assert_eq!(envs[0].space_id, own);
        assert!(spaces_filter(own).matches(&envs[0]));
        assert!(!spaces_filter(spaceid(31)).matches(&envs[0]));
    }

    #[test]
    fn durable_relation_create_record_publishes_no_event() {
        let r = rec(WalPayload::RelationLink(sample_relation_link(5, 2, 3)));
        assert!(
            EventEnvelope::from_wal_record(&r).is_empty(),
            "the durable write record carries state, not an event; the live \
             write path publishes nothing for it"
        );
    }

    #[test]
    fn relation_supersede_replays_as_the_relation_superseded_event_it_published() {
        use brain_protocol::{GraphEventPayload, RelationSupersededEvent};
        let own = spaceid(32);
        let event = GraphEventPayload::RelationSuperseded(RelationSupersededEvent {
            old_relation_id: relid(5).to_bytes(),
            new_relation_id: relid(6).to_bytes(),
        });
        let r = change_feed_rec(
            brain_storage::wal::kinds::WalRecordKind::RelationSupersede,
            own,
            &event,
        );
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].event_type, EventType::RelationSuperseded);
        assert_eq!(envs[0].graph_payload.as_ref(), Some(&event));
        assert_eq!(envs[0].space_id, own);
        assert!(spaces_filter(own).matches(&envs[0]));
        assert!(!spaces_filter(spaceid(33)).matches(&envs[0]));
    }

    #[test]
    fn durable_relation_supersede_record_publishes_no_event() {
        let mut new = sample_relation_link(6, 2, 4);
        new.supersedes = Some(relid(5));
        new.chain_root = relid(5);
        let r = rec(WalPayload::RelationSupersede(RelationSupersedePayload {
            old_relation_id: relid(5),
            new,
        }));
        assert!(EventEnvelope::from_wal_record(&r).is_empty());
    }

    #[test]
    fn relation_tombstone_replays_as_the_relation_tombstoned_event_it_published() {
        use brain_protocol::{GraphEventPayload, RelationTombstonedEvent};
        let own = spaceid(34);
        let event = GraphEventPayload::RelationTombstoned(RelationTombstonedEvent {
            relation_id: relid(7).to_bytes(),
            reason: "superseded by payroll".into(),
        });
        let r = change_feed_rec(
            brain_storage::wal::kinds::WalRecordKind::RelationTombstone,
            own,
            &event,
        );
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].event_type, EventType::RelationTombstoned);
        assert_eq!(envs[0].graph_payload.as_ref(), Some(&event));
        assert_eq!(envs[0].space_id, own);
    }

    #[test]
    fn durable_relation_tombstone_record_publishes_no_event() {
        let r = rec(WalPayload::RelationTombstone(RelationTombstonePayload {
            relation_id: relid(7),
            reason: "test".into(),
            at_unix_nanos: 1,
            space_id: spaceid(34),
            namespace_id: brain_core::NamespaceId::from(5),
        }));
        assert!(EventEnvelope::from_wal_record(&r).is_empty());
    }

    // A replayed edge event reaches a subscriber scoped to the space the
    // LINK ran in, and no other space's subscriber.
    #[test]
    fn replayed_link_is_scoped_to_the_space_it_ran_in() {
        let own = spaceid(40);
        let r = rec(WalPayload::Link(LinkPayload {
            source: NodeRef::Memory(mid(4)),
            target: NodeRef::Memory(mid(5)),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.4,
            origin: EdgeOrigin::Explicit,
            space_id: own,
            namespace_id: brain_core::NamespaceId::from(40),
        }));
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].space_id, own);
        assert_ne!(
            envs[0].space_id,
            SpaceId::default(),
            "the default space is a real space, not a wildcard"
        );
        assert!(spaces_filter(own).matches(&envs[0]));
        assert!(!spaces_filter(spaceid(41)).matches(&envs[0]));
    }

    #[test]
    fn replayed_unlink_is_scoped_to_the_space_it_ran_in() {
        let own = spaceid(42);
        let r = rec(WalPayload::Unlink(UnlinkPayload {
            source: NodeRef::Memory(mid(6)),
            target: NodeRef::Memory(mid(7)),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            edge_seq: 0,
            space_id: own,
            namespace_id: brain_core::NamespaceId::from(42),
        }));
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].space_id, own);
        assert_ne!(envs[0].space_id, SpaceId::default());
        assert!(spaces_filter(own).matches(&envs[0]));
        assert!(!spaces_filter(spaceid(43)).matches(&envs[0]));
    }

    #[test]
    fn encode_with_edges_emits_encoded_plus_one_edge_added_per_edge() {
        let sealed = sealed_for(mid(1));
        let p = EncodePayload {
            memory_id: mid(1),
            request_id: RequestId::default(),
            space_id: SpaceId::default(),
            namespace_id: brain_core::NamespaceId::SYSTEM,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0xAB; 16],
            sealed_text: sealed.sealed_text,
            text_len: sealed.text_len,
            sealed_vector: sealed.sealed_vector,
            vector_dims: sealed.vector_dims,
            edges: vec![
                EdgePayload {
                    source: NodeRef::Memory(mid(1)),
                    target: NodeRef::Memory(mid(2)),
                    kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    weight: 0.5,
                    origin: EdgeOrigin::Explicit,
                },
                EdgePayload {
                    source: NodeRef::Memory(mid(1)),
                    target: NodeRef::Memory(mid(3)),
                    kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                    weight: 0.8,
                    origin: EdgeOrigin::AutoDerived,
                },
            ],
            request_hash: [0; 32],
            response_payload: vec![],
            deduplicate: false,
            // No dedup opt-in, so no preimage: the BLAKE3 of the text rides
            // the record only for a write that asked to deduplicate, because
            // replay can no longer compute one from a sealed text.
            content_hash: None,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
        };
        let r = rec(WalPayload::Encode(p));
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 3, "1 Encoded + 2 EdgeAdded");
        assert_eq!(envs[0].event_type, EventType::Encoded);
        assert!(envs[0].edge_payload.is_none());
        assert_eq!(envs[1].event_type, EventType::EdgeAdded);
        assert_eq!(envs[2].event_type, EventType::EdgeAdded);
        // All three envelopes share the LSN — replay frames them
        // separately and the per-shard tail subscription stays in
        // monotonic order.
        assert_eq!(envs[0].lsn, envs[1].lsn);
        assert_eq!(envs[1].lsn, envs[2].lsn);
        // Each inline-edge event carries its own source memory and its own
        // origin, so a subscriber scoped to a memory id receives the replayed
        // edges, and one distinguishing explicit from auto-derived edges sees
        // the same origins the live publish delivered.
        assert_eq!(envs[1].memory_id, mid(1));
        assert_eq!(envs[2].memory_id, mid(1));
        assert_eq!(
            envs[1].edge_payload.as_ref().unwrap().origin,
            brain_metadata::tables::edge::origin::EXPLICIT
        );
        assert_eq!(
            envs[2].edge_payload.as_ref().unwrap().origin,
            brain_metadata::tables::edge::origin::AUTO_DERIVED
        );
    }

    /// A **replayed** `Encoded` event carries NO text, and that absence is the
    /// correct answer rather than a gap.
    ///
    /// The record holds ciphertext, and this projection is a pure function on
    /// the record with no store access and no key, so there is nothing it
    /// could put here. Note the direction before reading this as a weakening:
    /// while the record held plaintext, this path served an **erased
    /// subject's text out of the WAL to any subscriber**, because the WAL sits
    /// above the subject key and a subscriber presents none. Losing it is
    /// strictly more correct.
    ///
    /// The LIVE publish is unaffected and keeps its text: it projects the
    /// request's own plaintext out of the write phase, above the seal, which
    /// `publish_encode_emits_event_with_increasing_lsn` asserts. A subscriber
    /// that needs a replayed memory's text resolves it by id, through a reader
    /// that holds the key.
    #[test]
    fn a_replayed_encoded_event_carries_no_text_because_the_record_holds_ciphertext() {
        let sealed = sealed_for(mid(9));
        let p = EncodePayload {
            memory_id: mid(9),
            request_id: RequestId::default(),
            space_id: SpaceId::default(),
            namespace_id: brain_core::NamespaceId::SYSTEM,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0xAB; 16],
            sealed_text: sealed.sealed_text,
            text_len: sealed.text_len,
            sealed_vector: sealed.sealed_vector,
            vector_dims: sealed.vector_dims,
            edges: vec![],
            request_hash: [0; 32],
            response_payload: vec![],
            deduplicate: false,
            content_hash: None,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
        };
        let envs = EventEnvelope::from_wal_record(&rec(WalPayload::Encode(p)));
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].event_type, EventType::Encoded);
        assert!(
            envs[0].text.is_none(),
            "a replayed Encoded event must carry no text: the record holds \
             ciphertext, and projecting it would hand an erased subject's \
             plaintext to a subscriber that holds no key"
        );
        // The rest of the envelope is unchanged, so the absence is this one
        // field and not a projection that stopped working.
        assert_eq!(envs[0].memory_id, mid(9));
        assert_eq!(envs[0].session_id, SessionId(0));
        assert_eq!(envs[0].kind, MemoryKind::Episodic);
        assert!(envs[0].vector.is_none());
    }

    #[test]
    fn forget_still_projects_to_single_forgotten_envelope() {
        let r = rec(WalPayload::Forget(ForgetPayload {
            memory_id: mid(1),
            request_id: RequestId::default(),
            space_id: SpaceId::default(),
            namespace_id: brain_core::NamespaceId::SYSTEM,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        }));
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0].event_type, EventType::Forgotten);
        assert!(envs[0].edge_payload.is_none());
    }

    // ----- typed-graph change-feed event records (publish_graph) --------
    //
    // Entity/statement/schema events ride a separate flagged WAL record
    // whose body is `space_id (16 B) || CBOR(GraphEventPayload)` — the same
    // opaque-body envelope the durable records use. These tests pin that
    // framing: from_wal_record must strip the space prefix and decode the
    // CBOR back to the event, and must do so ONLY for flagged records.

    fn entity_created_event_record(flags: u8) -> WalRecord {
        use brain_protocol::{EntityCreatedEvent, GraphEventPayload};
        let ev = GraphEventPayload::EntityCreated(EntityCreatedEvent {
            entity_id: entid(9).to_bytes(),
            entity_type_id: 1,
            canonical_name: "Priya Patel".into(),
        });
        // Mirror publish_graph: space_id (16 B) prefix, then CBOR.
        let mut body = Vec::with_capacity(16);
        body.extend_from_slice(&[0xAB; 16]);
        ciborium::into_writer(&ev, &mut body).unwrap();
        WalRecord {
            lsn: Lsn(7),
            kind: brain_storage::wal::kinds::WalRecordKind::EntityCreate,
            flags,
            timestamp_ns: 1_700_000_000_000_000_000,
            space_id_lo64: 0,
            payload: body,
        }
    }

    #[test]
    fn flagged_entity_event_record_projects_to_entity_created() {
        let r = entity_created_event_record(brain_storage::wal::record::FLAG_SUBSCRIBE_EVENT);
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1, "one EntityCreated event");
        assert_eq!(envs[0].event_type, EventType::EntityCreated);
        match envs[0].graph_payload.as_ref().expect("graph_payload") {
            brain_protocol::GraphEventPayload::EntityCreated(e) => {
                assert_eq!(e.canonical_name, "Priya Patel");
                assert_eq!(e.entity_type_id, 1);
            }
            other => panic!("expected EntityCreated, got {other:?}"),
        }
    }

    #[test]
    fn unflagged_phasebody_record_is_not_projected() {
        // Without the subscribe-event flag a record is a durable write,
        // reconstructed by recovery — not surfaced as a change-feed event.
        let r = entity_created_event_record(0);
        assert!(
            EventEnvelope::from_wal_record(&r).is_empty(),
            "unflagged opaque-body records must not project to events"
        );
    }

    // ----- StageCompleted notification records (publish_stage_event) ----
    //
    // Same durable-notification pattern as the typed-graph events above,
    // extended to a 4th event category (auto_edge / temporal_edge /
    // extractor / hype completion). Unlike typed-graph events there is no
    // separate durable write record for a stage completion — this flagged
    // record is the event's only WAL trace — so `from_wal_record` needs
    // its own decode arm (`StageCompletedEventBody`, keyed on real
    // `memory_id`) rather than reusing `GraphEventPayload`.

    fn stage_completed_event_record(
        memory_id: MemoryId,
        outcome: brain_protocol::StageOutcome,
        space_id: [u8; 16],
        flags: u8,
    ) -> WalRecord {
        use brain_protocol::{
            StageAutoEdgePayload, StageCompletedEventBody, StageKind, StagePayload,
        };
        let body = StageCompletedEventBody {
            memory_id: memory_id.into(),
            stage_kind: StageKind::AutoEdge,
            stage_outcome: outcome,
            stage_payload: StagePayload::AutoEdge(StageAutoEdgePayload { edges_written: 0 }),
        };
        // Mirror publish_notification: space_id (16 B) prefix, then CBOR.
        let mut payload = Vec::with_capacity(16);
        payload.extend_from_slice(&space_id);
        ciborium::into_writer(&body, &mut payload).unwrap();
        WalRecord {
            lsn: Lsn(9),
            kind: brain_storage::wal::kinds::WalRecordKind::StageCompleted,
            flags,
            timestamp_ns: 1_700_000_000_000_000_001,
            space_id_lo64: 0,
            payload,
        }
    }

    #[test]
    fn flagged_stage_completed_record_projects_to_stage_completed_event() {
        let mid = mid(11);
        let r = stage_completed_event_record(
            mid,
            brain_protocol::StageOutcome::Empty,
            [0xCD; 16],
            brain_storage::wal::record::FLAG_SUBSCRIBE_EVENT,
        );
        let envs = EventEnvelope::from_wal_record(&r);
        assert_eq!(envs.len(), 1, "one StageCompleted event");
        let env = &envs[0];
        assert_eq!(env.event_type, EventType::StageCompleted);
        assert_eq!(
            env.memory_id, mid,
            "real memory_id round-trips, unlike graph events"
        );
        assert_eq!(env.stage_kind, Some(brain_protocol::StageKind::AutoEdge));
        assert_eq!(
            env.stage_outcome,
            Some(brain_protocol::StageOutcome::Empty),
            "a genuine zero-result outcome round-trips, not just Ok"
        );
        match &env.stage_payload {
            Some(brain_protocol::StagePayload::AutoEdge(p)) => assert_eq!(p.edges_written, 0),
            other => panic!("expected AutoEdge payload, got {other:?}"),
        }
        assert_eq!(
            env.space_id,
            SpaceId::from([0xCDu8; 16]),
            "space_id recovers from the record's 16-byte prefix"
        );
        assert!(env.graph_payload.is_none());
        assert!(env.edge_payload.is_none());
    }

    #[test]
    fn unflagged_stage_completed_record_is_not_projected() {
        let r = stage_completed_event_record(mid(11), brain_protocol::StageOutcome::Ok, [0; 16], 0);
        assert!(
            EventEnvelope::from_wal_record(&r).is_empty(),
            "unflagged StageCompleted records must not project to events"
        );
    }
}

// ---------------------------------------------------------------------------
// StageCompleted WAL durability — the actual regression test for the
// ack-then-subscribe race auto_edge (and friends) hit.
// ---------------------------------------------------------------------------

mod stage_completed_durability {
    use brain_core::SpaceId;
    use brain_ops::writer::wal_sink::{RecordingWalSink, WalSink};
    use brain_protocol::{StageAutoEdgePayload, StageKind, StageOutcome, StagePayload};

    use super::*;

    fn stage_env(memory_id: MemoryId, outcome: StageOutcome, edges_written: u32) -> EventEnvelope {
        EventEnvelope {
            lsn: 0,
            event_type: EventType::StageCompleted,
            memory_id,
            session_id: SessionId::default(),
            kind: MemoryKind::Episodic,
            salience: 0.0,
            timestamp_unix_nanos: 1_700_000_000_000_000_002,
            text: None,
            graph_payload: None,
            edge_payload: None,
            stage_kind: Some(StageKind::AutoEdge),
            stage_outcome: Some(outcome),
            stage_payload: Some(StagePayload::AutoEdge(StageAutoEdgePayload {
                edges_written,
            })),
            space_id: SpaceId::default(),
            vector: None,
        }
    }

    #[test]
    fn stage_completed_survives_wal_tail_replay_with_no_live_subscriber() {
        run_in_glommio(|| async {
            let fixture = build_fixture();
            let sink = Arc::new(RecordingWalSink::new());
            let wal_sink: Arc<dyn WalSink> = sink.clone();
            let ctx = fixture.ctx.with_wal_sink(Some(wal_sink));

            // The exact race: nobody is subscribed when the stage
            // publishes. A bus-only publish would be dropped on the
            // floor here — `subscriber_count() == 0` means `send()`
            // returns `Err` and the event is gone forever for any
            // future subscriber.
            assert_eq!(ctx.events.subscriber_count(), 0);

            let mid = MemoryId::pack(1, 77, 2);
            // The zero-result case specifically — this is the outcome
            // that made the scan-based alternative unworkable (no
            // artifacts bundle is written for a genuine empty result)
            // and is exactly the case a real client must not hang on.
            ctx.publish_stage_event(stage_env(mid, StageOutcome::Empty, 0))
                .await;

            let appended = sink.appended();
            assert_eq!(appended.len(), 1, "exactly one WAL record appended");
            let rec = &appended[0];
            assert_eq!(
                rec.kind,
                brain_storage::wal::kinds::WalRecordKind::StageCompleted
            );
            assert_ne!(
                rec.flags & brain_storage::wal::record::FLAG_SUBSCRIBE_EVENT,
                0,
                "must be flagged so crash recovery skips it"
            );

            // The actual regression proof: a subscriber that registers
            // AFTER the stage already completed (simulating the
            // ack-then-subscribe race) recovers the event purely by
            // replaying this WAL record — not via the live bus.
            let envs = EventEnvelope::from_wal_record(rec);
            assert_eq!(envs.len(), 1);
            let recovered = &envs[0];
            assert_eq!(recovered.event_type, EventType::StageCompleted);
            assert_eq!(recovered.memory_id, mid);
            assert_eq!(recovered.stage_kind, Some(StageKind::AutoEdge));
            assert_eq!(
                recovered.stage_outcome,
                Some(StageOutcome::Empty),
                "the zero-result outcome recovers, not just success"
            );
            match &recovered.stage_payload {
                Some(StagePayload::AutoEdge(p)) => assert_eq!(p.edges_written, 0),
                other => panic!("expected AutoEdge payload, got {other:?}"),
            }
        });
    }

    #[test]
    fn stage_completed_ok_outcome_also_survives_replay() {
        run_in_glommio(|| async {
            let fixture = build_fixture();
            let sink = Arc::new(RecordingWalSink::new());
            let wal_sink: Arc<dyn WalSink> = sink.clone();
            let ctx = fixture.ctx.with_wal_sink(Some(wal_sink));

            let mid = MemoryId::pack(1, 78, 2);
            ctx.publish_stage_event(stage_env(mid, StageOutcome::Ok, 3))
                .await;

            let appended = sink.appended();
            assert_eq!(appended.len(), 1);
            let envs = EventEnvelope::from_wal_record(&appended[0]);
            assert_eq!(envs.len(), 1);
            assert_eq!(envs[0].stage_outcome, Some(StageOutcome::Ok));
            match &envs[0].stage_payload {
                Some(StagePayload::AutoEdge(p)) => assert_eq!(p.edges_written, 3),
                other => panic!("expected AutoEdge payload, got {other:?}"),
            }
        });
    }
}
