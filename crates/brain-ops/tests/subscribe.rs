//! Subscription registration, filters, and backpressure.

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::MetadataDb;
use brain_ops::test_support::run_in_glommio;
use brain_ops::{parse_filter, EventBus, EventEnvelope, OpError, OpsContext, RealWriterHandle};
use brain_planner::{SharedMetadataDb, WriterHandle};
use brain_protocol::envelope::request::{SimilarityFilter, SubscribeRequest, SubscriptionFilter};
use brain_protocol::envelope::response::EventType;
use std::sync::Arc;
use tokio::sync::broadcast;

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::PublishedSpace;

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
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).unwrap();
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
        .with_event_bus(bus.clone());
    Fixture {
        ctx,
        bus,
        _tempdir: tempdir,
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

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
        from_cursor: None,
        max_inflight: 100,
        act_as: None,
    }
}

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

fn subscription_event(
    space_id: SpaceId,
    memory_id: MemoryId,
    session_id: u64,
    event_type: EventType,
) -> EventEnvelope {
    EventEnvelope {
        lsn: 0,
        event_type,
        memory_id,
        session_id: SessionId(session_id),
        kind: MemoryKind::Episodic,
        salience: 0.5,
        timestamp_unix_nanos: 0,
        text: None,
        graph_payload: None,
        edge_payload: None,
        stage_kind: None,
        stage_outcome: None,
        stage_payload: None,
        space_id,
        vector: None,
    }
}

#[test]
fn filter_context_drops_off_context_events() {
    run_in_glommio(|| async {
        let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &["subscription"]);
        let caller = fixture.caller(fixture.space("subscription"), u32::MAX);
        let mut filter = empty_filter();
        filter.session_filter = Some(vec![42]);
        let filter = parse_filter(&sub_req(filter)).unwrap();
        let events = [
            subscription_event(
                caller.space_id,
                MemoryId::from(1u128),
                7,
                EventType::Encoded,
            ),
            subscription_event(
                caller.space_id,
                MemoryId::from(2u128),
                42,
                EventType::Encoded,
            ),
        ];

        let mut matched = 0;
        for event in events {
            if filter.matches(&event) {
                matched += 1;
                assert_eq!(event.session_id, SessionId(42));
            }
        }
        assert_eq!(matched, 1);
    })
}

#[test]
fn filter_memory_ids_drops_off_target_memory_events() {
    run_in_glommio(|| async {
        let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &["subscription"]);
        let caller = fixture.caller(fixture.space("subscription"), u32::MAX);
        let target_id = 1u128;
        let target = MemoryId::from(target_id);
        let mut filter = empty_filter();
        filter.memory_ids = Some(vec![target_id]);
        let filter = parse_filter(&sub_req(filter)).unwrap();
        let events = [
            subscription_event(
                caller.space_id,
                MemoryId::from(2u128),
                1,
                EventType::Encoded,
            ),
            subscription_event(
                caller.space_id,
                MemoryId::from(3u128),
                1,
                EventType::Encoded,
            ),
            subscription_event(caller.space_id, target, 1, EventType::Forgotten),
        ];

        let matched_ids = events
            .iter()
            .filter(|event| filter.matches(event))
            .map(|event| event.memory_id)
            .collect::<Vec<_>>();
        assert_eq!(
            matched_ids,
            vec![target],
            "only the forget event for the filtered memory_id must pass \
             (the other two memories' encodes must be dropped)",
        );
    })
}

#[test]
fn filter_null_passes_every_event() {
    run_in_glommio(|| async {
        let fixture = PublishedSpace::new(Arc::new(MockDispatcher), &["subscription"]);
        let caller = fixture.caller(fixture.space("subscription"), u32::MAX);
        let filter = parse_filter(&sub_req(empty_filter())).unwrap();
        let events = [
            subscription_event(
                caller.space_id,
                MemoryId::from(1u128),
                1,
                EventType::Encoded,
            ),
            subscription_event(
                caller.space_id,
                MemoryId::from(2u128),
                99,
                EventType::Encoded,
            ),
        ];

        assert_eq!(
            events.iter().filter(|event| filter.matches(event)).count(),
            2
        );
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
