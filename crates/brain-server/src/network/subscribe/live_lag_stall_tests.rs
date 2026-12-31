//! A subscription whose outgoing queue stays full while the shard's business feed runs past
//! the broadcast's retained window is told exactly what it missed: once its queue drains it
//! receives the event it held, one `live_lagged` notice counting every event evicted before it
//! read them and carrying the journal position it consumed through, then the retained events
//! in order. Lag is per subscription: a subscription that keeps up on the same shard receives
//! every event and no notice, and the live-lag counters move by the stalled subscription's
//! notice alone.

use brain_protocol::envelope::response::EventType;

use super::live_lag_cursor_tests::{space, InMemoryJournal};
use super::slot_reclaim_tests::{synthetic_event, test_hub};
use super::*;

const GENERATION: [u8; 16] = [4; 16];
const SLOW: u32 = 11;
const FAST: u32 = 12;

/// An `EntityUpdated` business event of the subscribed space at `lsn`.
fn entity_updated(lsn: u64) -> ShardFeedItem {
    ShardFeedItem::Event(EventEnvelope {
        event_type: EventType::EntityUpdated,
        space_id: space(),
        ..synthetic_event(lsn)
    })
}

fn decode(frame: &OutgoingFrame) -> SubscriptionEvent {
    let (frame, _) = Frame::decode(frame.bytes()).expect("a whole frame");
    match ResponseBody::decode(Opcode::SubscribeEvent, &frame.payload).expect("a subscribe event") {
        ResponseBody::SubscribeEvent(event) => event,
        other => panic!("expected a subscription event, got {other:?}"),
    }
}

fn delivery(
    registry: &SubscriptionRegistry,
    stream: u32,
    frame_tx: flume::Sender<OutgoingFrame>,
) -> Delivery<InMemoryJournal> {
    let hub = &registry.hub;
    Delivery {
        live_revocation: LiveRevocation::for_active_key(),
        owner: InMemoryJournal::with_writes(0),
        slot: registry.reserve(stream, space()).expect("a free stream"),
        frame_tx,
        filter: ParsedFilter::default(),
        business: LiveFeed(hub.subscribe_shard(0).expect("shard zero")),
        hints: hub.journal_hints[0].subscribe(),
        position: 0,
        generation: GENERATION,
        page_limit: 2,
        metrics: registry.metrics(),
    }
}

#[tokio::test]
async fn a_slow_consumer_of_the_business_feed_is_told_what_it_missed() {
    let (hub, tx) = test_hub();
    let retained = hub.broadcast_capacity as u64;
    // Events evicted from the broadcast before the stalled subscription reads them: any
    // positive count shows the gap; three makes it distinct from every other count asserted.
    let evicted = 3;
    let registry = SubscriptionRegistry::new(hub, 2, crate::connection::ConnectionTasks::new());

    // The stall: the slow subscription's outgoing queue holds one frame and is already full.
    let (slow_tx, slow_rx) = flume::bounded(1);
    slow_tx
        .try_send(OutgoingFrame::new(Vec::new()))
        .expect("the queue has room for the frame that fills it");
    let slow = tokio::spawn(delivery(&registry, SLOW, slow_tx).run(None));
    let (fast_tx, fast_rx) = flume::unbounded();
    let fast = tokio::spawn(delivery(&registry, FAST, fast_tx).run(None));

    // Both subscriptions read the first event; the slow one holds it, unable to queue it.
    tx.send(entity_updated(1)).expect("broadcast send");
    let first = decode(&fast_rx.recv_async().await.expect("the fast frame"));
    assert_eq!(first.lsn, 1);
    while !tx.is_empty() {
        tokio::task::yield_now().await;
    }

    // The feed runs past the retained window while the slow subscription is stalled; the fast
    // subscription reads each event before the next is published.
    let last = 1 + retained + evicted;
    for lsn in 2..=last {
        tx.send(entity_updated(lsn)).expect("broadcast send");
        let event = decode(&fast_rx.recv_async().await.expect("the fast frame"));
        assert_eq!((event.lsn, event.journal.is_none()), (lsn, true));
    }

    // Release the stall.
    slow_rx
        .recv_async()
        .await
        .expect("the frame that filled the queue");
    let mut seen = Vec::new();
    while seen.len() < 2 + retained as usize {
        seen.push(decode(&slow_rx.recv_async().await.expect("a slow frame")));
    }
    slow.abort();
    fast.abort();

    assert_eq!(
        (seen[0].event_type, seen[0].lsn),
        (EventType::EntityUpdated, 1)
    );
    assert_eq!(seen[1].event_type, EventType::Lagged);
    match seen[1].journal.as_deref() {
        Some(SubscriptionJournalEvent::LiveLagged(notice)) => {
            assert_eq!(notice.missed, evicted, "{notice:?}");
            assert_eq!(
                notice.cursor,
                SubscriptionCursor {
                    generation: GENERATION,
                    position: 0,
                },
                "{notice:?}"
            );
        }
        other => panic!("expected one live_lagged notice, got {other:?}"),
    }
    let resumed: Vec<_> = seen[2..].iter().map(|event| event.lsn).collect();
    let expected: Vec<_> = (2 + evicted..=last).collect();
    assert_eq!(
        resumed, expected,
        "the retained events follow the notice in order"
    );
    assert!(seen[2..].iter().all(|event| event.journal.is_none()));
    assert!(
        fast_rx.is_empty(),
        "the fast subscription was told of no gap"
    );

    let metrics = registry.metrics();
    assert_eq!(metrics.inner.live_lag_notices.load(Ordering::Relaxed), 1);
    assert_eq!(
        metrics.inner.live_events_missed.load(Ordering::Relaxed),
        evicted
    );
    assert_eq!(metrics.dropped_due_to_lag(), 0, "no journal gap");
}
