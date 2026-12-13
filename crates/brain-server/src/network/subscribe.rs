//! Exact-space journal delivery and live business change-feed fan-out.

#![cfg(target_os = "linux")]
// `num_shards` + `active_count` are diagnostic / test-only surfaces;
// production code paths don't call them yet (admin endpoints
// will). Avoid churning the surface for now.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Process-wide subscription counters. Cheap to clone (Arc inside).
#[derive(Default, Clone)]
pub struct SubscriptionMetrics {
    inner: Arc<SubscriptionMetricsInner>,
}

#[derive(Default)]
struct SubscriptionMetricsInner {
    /// Subscriptions started since process boot.
    started: AtomicU64,
    /// Journal lag notices delivered to subscribers.
    dropped_due_to_lag: AtomicU64,
    /// Positions skipped across delivered journal lag notices.
    skipped_events_on_lag: AtomicU64,
}

impl SubscriptionMetrics {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn started(&self) -> u64 {
        self.inner.started.load(Ordering::Relaxed)
    }
    pub fn dropped_due_to_lag(&self) -> u64 {
        self.inner.dropped_due_to_lag.load(Ordering::Relaxed)
    }
    pub fn skipped_events_on_lag(&self) -> u64 {
        self.inner.skipped_events_on_lag.load(Ordering::Relaxed)
    }
    fn record_start(&self) {
        self.inner.started.fetch_add(1, Ordering::Relaxed);
    }
    fn record_lag(&self, skipped: u64) {
        self.inner
            .dropped_due_to_lag
            .fetch_add(1, Ordering::Relaxed);
        self.inner
            .skipped_events_on_lag
            .fetch_add(skipped, Ordering::Relaxed);
    }
}

use brain_core::{ShardId, SpaceId};
use brain_metadata::{FailureCause, JournalItem, Obligation, Stage, WriteEvent};
use brain_ops::{parse_filter, EventEnvelope, ParsedFilter};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::envelope::request::{
    CancelStreamRequest, SubscribeRequest, UnsubscribeRequest,
};
use brain_protocol::envelope::response::{
    CancelStreamAck, ErrorCategoryWire, ErrorCodeWire, ErrorResponse, ResponseBody,
    UnsubscribeResponse,
};
use brain_protocol::error::{ErrorCode, ProtocolError};
use brain_protocol::ops::subscribe::{
    LaggedEvent, LifecycleEvent, LifecycleObligation, LifecycleState, SubscriptionCursor,
    SubscriptionEvent, SubscriptionJournalEvent,
};
use brain_protocol::shared::enums::{LifecycleFailureCause, LifecycleStage};
use brain_protocol::Frame;
use parking_lot::Mutex;
use tokio::sync::{broadcast, watch};
use tracing::{debug, warn, Instrument as _};

use crate::connection::{OutgoingFrame, SubscriptionOwnerLease};
use crate::shard::ShardHandle;

/// Capacity of the separate, live business change feed.
pub const DEFAULT_SUBSCRIPTION_BROADCAST_CAPACITY: usize = 1024;
const FLAG_EOS: u8 = 1 << 7;
const PAGE_LIMIT: usize = 32;
const JOURNAL_REFRESH: Duration = Duration::from_millis(250);
const OUTPUT_RETRY: Duration = Duration::from_millis(2);

/// One bridge per shard for live business events and coalescible journal hints.
#[derive(Clone)]
pub struct ShardEventHub {
    per_shard_bus: Arc<Vec<broadcast::Sender<EventEnvelope>>>,
    journal_hints: Arc<Vec<watch::Sender<()>>>,
    broadcast_capacity: usize,
}

impl ShardEventHub {
    pub fn spawn(shards: &[ShardHandle]) -> Self {
        Self::spawn_with_capacity(shards, DEFAULT_SUBSCRIPTION_BROADCAST_CAPACITY)
    }

    pub fn spawn_with_capacity(shards: &[ShardHandle], capacity: usize) -> Self {
        let mut per_shard_bus = Vec::with_capacity(shards.len());
        let mut journal_hints = Vec::with_capacity(shards.len());
        for shard in shards {
            let (tx, _) = broadcast::channel(capacity);
            let (hint, _) = watch::channel(());
            let task_tx = tx.clone();
            let task_hint = hint.clone();
            let events_rx = shard.events();
            let shard_id = shard.shard_id();
            tokio::spawn(
                async move {
                    bridge_task(shard_id, events_rx, task_tx, task_hint).await;
                }
                .in_current_span(),
            );
            per_shard_bus.push(tx);
            journal_hints.push(hint);
        }
        Self {
            per_shard_bus: Arc::new(per_shard_bus),
            journal_hints: Arc::new(journal_hints),
            broadcast_capacity: capacity,
        }
    }

    pub fn broadcast_capacity(&self) -> usize {
        self.broadcast_capacity
    }

    fn subscribe_shard(&self, shard_id: ShardId) -> Option<broadcast::Receiver<EventEnvelope>> {
        self.per_shard_bus
            .get(usize::from(shard_id))
            .map(|tx| tx.subscribe())
    }

    pub fn num_shards(&self) -> usize {
        self.per_shard_bus.len()
    }
}

async fn bridge_task(
    shard_id: ShardId,
    events_rx: flume::Receiver<EventEnvelope>,
    bcast_tx: broadcast::Sender<EventEnvelope>,
    hint: watch::Sender<()>,
) {
    while let Ok(env) = events_rx.recv_async().await {
        hint.send_replace(());
        if bcast_tx.receiver_count() != 0 && bcast_tx.send(env).is_err() {
            debug!(
                shard_id,
                "business feed receivers disconnected during publication"
            );
        }
    }
    debug!(shard_id, "event bridge exiting (shard disconnected)");
}

// ---------------------------------------------------------------------------
// SubscriptionRegistry (per-connection)
// ---------------------------------------------------------------------------

pub struct SubscriptionRegistry {
    hub: ShardEventHub,
    inner: Arc<Mutex<RegistryInner>>,
    metrics: SubscriptionMetrics,
    /// Per-connection cap on pending and active subscriptions.
    max_streams: usize,
}

/// Outcome of setting up event delivery on a reserved stream.
pub enum SubscriptionSetup {
    Started,
    Cancelled,
    Closed,
}

struct RegistryInner {
    streams: HashMap<u32, SubscriptionState>,
}

struct SubscriptionState {
    space: SpaceId,
    final_cursor: Option<SubscriptionCursor>,
    cancel: watch::Sender<bool>,
}

/// Owns one pending or active stream reservation until the task exits.
pub struct SubscriptionSlot {
    inner: std::sync::Weak<Mutex<RegistryInner>>,
    stream_id: u32,
    cancel_rx: watch::Receiver<bool>,
}

impl SubscriptionSlot {
    /// Return a receiver that wakes when this reservation is cancelled or invalidated.
    pub fn cancellation(&self) -> watch::Receiver<bool> {
        self.cancel_rx.clone()
    }

    fn owns_entry(&self, inner: &RegistryInner) -> bool {
        inner
            .streams
            .get(&self.stream_id)
            .is_some_and(|entry| entry.cancel.subscribe().same_channel(&self.cancel_rx))
    }
}

impl Drop for SubscriptionSlot {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.upgrade() {
            let mut inner = inner.lock();
            if self.owns_entry(&inner) {
                inner.streams.remove(&self.stream_id);
            }
        }
    }
}

impl SubscriptionRegistry {
    pub fn new(hub: ShardEventHub, max_streams: usize) -> Self {
        Self::with_metrics(hub, SubscriptionMetrics::default(), max_streams)
    }

    /// Share subscription counters with the admin exposition path.
    pub fn with_metrics(
        hub: ShardEventHub,
        metrics: SubscriptionMetrics,
        max_streams: usize,
    ) -> Self {
        Self {
            hub,
            inner: Arc::new(Mutex::new(RegistryInner {
                streams: HashMap::new(),
            })),
            max_streams: max_streams.max(1),
            metrics,
        }
    }

    /// Process-wide subscription counters. Clone-cheap; safe to read
    /// from any thread.
    pub fn metrics(&self) -> SubscriptionMetrics {
        self.metrics.clone()
    }

    /// Reserve capacity and the client stream ID for setup and delivery.
    pub fn reserve(&self, stream_id: u32, space: SpaceId) -> Result<SubscriptionSlot, OpError> {
        let mut inner = self.inner.lock();
        if inner.streams.contains_key(&stream_id) {
            return Err(OpError::StreamIdInUse);
        }
        if inner.streams.len() >= self.max_streams {
            return Err(OpError::StreamLimitExceeded);
        }
        let (cancel, cancel_rx) = watch::channel(false);
        inner.streams.insert(
            stream_id,
            SubscriptionState {
                space,
                final_cursor: None,
                cancel,
            },
        );
        Ok(SubscriptionSlot {
            inner: Arc::downgrade(&self.inner),
            stream_id,
            cancel_rx,
        })
    }

    /// Invalidate all reservations and wake their cancellation receivers.
    pub fn close(&self) {
        self.inner.lock().streams.clear();
    }

    /// Validate the cursor before emitting the metadata-only opening frame.
    #[allow(clippy::too_many_arguments, clippy::unused_async)]
    pub async fn start_authorized(
        &self,
        slot: SubscriptionSlot,
        owner: SubscriptionOwnerLease,
        target_shard: ShardId,
        req: &SubscribeRequest,
        frame_tx: flume::Sender<OutgoingFrame>,
        similarity_reference: Option<[f32; brain_embed::VECTOR_DIM]>,
        opening: Option<Frame>,
    ) -> Result<SubscriptionSetup, OpError> {
        if req.max_inflight == 0 {
            return Err(brain_ops::OpError::InvalidRequest(
                "subscribe: max_inflight must be positive".into(),
            )
            .into());
        }
        let identity = owner.identity();
        let generation = *identity.generation().as_bytes();
        let position = match req.from_cursor {
            Some(cursor) if cursor.generation == generation
                && cursor.position <= owner.opening_tail() => cursor.position,
            Some(_) => return Err(OpError::Ops(brain_ops::OpError::InvalidRequest(
                "subscribe: cursor must belong to the current generation and be at or below the journal tail".into(),
            ))),
            None if req.include_history => 0,
            None => owner.opening_tail(),
        };
        let mut filter = parse_filter(req)?;
        if let Some(similarity) = req.filter.similar_to {
            let reference = similarity_reference.ok_or_else(|| {
                brain_ops::OpError::InvalidRequest(
                    "subscribe: similar_to reference vector was not resolved".into(),
                )
            })?;
            filter.set_similarity_reference(reference, similarity.threshold);
        }
        let business = self
            .hub
            .subscribe_shard(target_shard)
            .ok_or(OpError::ShardOutOfRange(target_shard))?;
        let hints = self
            .hub
            .journal_hints
            .get(usize::from(target_shard))
            .ok_or(OpError::ShardOutOfRange(target_shard))?
            .subscribe();

        let inner = self.inner.lock();
        if !slot.owns_entry(&inner) {
            return Ok(SubscriptionSetup::Closed);
        }
        if *slot.cancel_rx.borrow() {
            return Ok(SubscriptionSetup::Cancelled);
        }
        self.metrics.record_start();
        let delivery = Delivery {
            owner,
            slot,
            frame_tx,
            filter,
            business,
            hints,
            position,
            generation,
            page_limit: (req.max_inflight as usize).min(PAGE_LIMIT),
            metrics: self.metrics.clone(),
        };
        tokio::spawn(delivery.run(opening).in_current_span());
        Ok(SubscriptionSetup::Started)
    }

    /// Cancel a subscription using the connection or target's effective space.
    pub fn unsubscribe(
        &self,
        stream_id: u32,
        bound_space: SpaceId,
    ) -> Result<Option<SubscriptionCursor>, brain_ops::OpError> {
        let inner = self.inner.lock();
        match inner.streams.get(&stream_id) {
            Some(entry) if bound_space != SpaceId::NIL || entry.space != SpaceId::NIL => {
                entry.cancel.send_replace(true);
                Ok(entry.final_cursor)
            }
            _ if bound_space == SpaceId::NIL => Err(brain_ops::OpError::SpaceRequired),
            _ => Ok(None),
        }
    }

    /// Cancel a subscription by its connection-local stream ID.
    pub fn cancel(&self, stream_id: u32) {
        if let Some(entry) = self.inner.lock().streams.get(&stream_id) {
            entry.cancel.send_replace(true);
        }
    }

    pub fn active_count(&self) -> usize {
        self.inner.lock().streams.len()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum OpError {
    #[error("subscribe: stream_id already in use")]
    StreamIdInUse,
    #[error("subscribe: per-connection concurrent stream limit reached")]
    StreamLimitExceeded,
    #[error("subscribe: target shard {0} out of range")]
    ShardOutOfRange(u16),
    #[error("subscription event exceeds the frame limit")]
    OversizeEvent,
    #[error(transparent)]
    Ops(#[from] brain_ops::OpError),
}

impl OpError {
    pub fn to_error_frame(&self, stream_id: u32) -> Frame {
        let (code, message) = match self {
            Self::StreamIdInUse => (ErrorCode::StreamIdInUse, self.to_string()),
            Self::StreamLimitExceeded => (ErrorCode::StreamLimitExceeded, self.to_string()),
            Self::ShardOutOfRange(_) => (ErrorCode::ShardUnavailable, self.to_string()),
            Self::OversizeEvent => (ErrorCode::OversizePayload, self.to_string()),
            Self::Ops(e) => {
                return super::dispatch::error_frame_from_op_error(
                    Opcode::SubscribeReq,
                    stream_id,
                    e,
                )
            }
        };
        let body = ResponseBody::Error(ErrorResponse {
            code: ErrorCodeWire::from(code),
            category: ErrorCategoryWire::from(code.category()),
            message,
            details: None,
            retry_after_ms: None,
        });
        Frame::new(Opcode::Error.as_u16(), FLAG_EOS, stream_id, body.encode())
    }
}

struct Delivery {
    owner: SubscriptionOwnerLease,
    slot: SubscriptionSlot,
    frame_tx: flume::Sender<OutgoingFrame>,
    filter: ParsedFilter,
    business: broadcast::Receiver<EventEnvelope>,
    hints: watch::Receiver<()>,
    position: u64,
    generation: [u8; 16],
    page_limit: usize,
    metrics: SubscriptionMetrics,
}

impl Delivery {
    async fn run(mut self, opening: Option<Frame>) {
        let mut cancel = self.slot.cancellation();
        let result = tokio::select! {
            biased;
            cancelled = cancel.wait_for(|cancelled| *cancelled) => {
                if cancelled.is_err() {
                    return;
                }
                Ok(())
            }
            result = self.deliver(opening) => result,
        };
        let cancelled = *cancel.borrow();
        let terminal = match result {
            _ if cancelled => empty_subscription_event_frame(self.slot.stream_id),
            Err(error) => error.to_error_frame(self.slot.stream_id),
            Ok(()) => return,
        };
        let Self { slot, frame_tx, .. } = self;
        if !slot.enqueue(&frame_tx, terminal, None, true).await {
            debug!(
                stream_id = slot.stream_id,
                "subscription closed without an outgoing stream"
            );
        }
    }

    async fn deliver(&mut self, opening: Option<Frame>) -> Result<(), OpError> {
        if let Some(frame) = opening {
            if !self.slot.enqueue(&self.frame_tx, frame, None, false).await {
                return Ok(());
            }
        }

        let space = self.owner.identity().space();
        // Journal commits can occur without a business-feed notification.
        let mut refresh = tokio::time::interval_at(
            tokio::time::Instant::now() + JOURNAL_REFRESH,
            JOURNAL_REFRESH,
        );
        refresh.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut read_journal = true;
        loop {
            if self.frame_tx.is_disconnected() {
                return Ok(());
            }
            if read_journal {
                let (missed, events) = self
                    .owner
                    .read_events(self.position, self.page_limit)
                    .await?
                    .into_parts();
                read_journal = missed.is_some() || !events.is_empty();
                if let Some(missed) = missed {
                    let first_missed = missed.first_missed();
                    let last_missed = missed.last_missed();
                    if !self
                        .send_journal(
                            last_missed,
                            SubscriptionJournalEvent::Lagged(LaggedEvent {
                                cursor: self.cursor(last_missed),
                                first_missed,
                                last_missed,
                            }),
                        )
                        .await?
                    {
                        return Ok(());
                    }
                    self.metrics.record_lag(last_missed - first_missed + 1);
                }
                for item in events {
                    let position = item.position();
                    let event = project_lifecycle(self.cursor(position), item);
                    if !self
                        .send_journal(position, SubscriptionJournalEvent::Lifecycle(event))
                        .await?
                    {
                        return Ok(());
                    }
                }
            }

            tokio::select! {
                hint = self.hints.changed() => {
                    if hint.is_err() {
                        return Ok(());
                    }
                    read_journal = true;
                }
                _ = refresh.tick() => read_journal = true,
                _ = tokio::task::yield_now(), if read_journal => {}
                event = self.business.recv() => match event {
                    Ok(event) if self.filter.matches_business_event(space, &event) => {
                        let frame = event_frame(self.slot.stream_id, event.to_wire())
                            .map_err(|_| OpError::OversizeEvent)?;
                        if !self.slot.enqueue(&self.frame_tx, frame, None, false).await {
                            return Ok(());
                        }
                    }
                    Ok(_) => {}
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        warn!(stream_id = self.slot.stream_id, skipped, "live business feed lagged");
                    }
                    Err(broadcast::error::RecvError::Closed) => return Ok(()),
                },
            }
        }
    }

    fn cursor(&self, position: u64) -> SubscriptionCursor {
        SubscriptionCursor {
            generation: self.generation,
            position,
        }
    }

    async fn send_journal(
        &mut self,
        position: u64,
        event: SubscriptionJournalEvent,
    ) -> Result<bool, OpError> {
        let frame = event_frame(self.slot.stream_id, SubscriptionEvent::from_journal(event))
            .map_err(|_| OpError::OversizeEvent)?;
        if !self
            .slot
            .enqueue(&self.frame_tx, frame, Some(self.cursor(position)), false)
            .await
        {
            return Ok(false);
        }
        self.position = position;
        Ok(true)
    }
}

impl SubscriptionSlot {
    /// Publish the frame and its resume position under the same registration lock.
    async fn enqueue(
        &self,
        frame_tx: &flume::Sender<OutgoingFrame>,
        frame: Frame,
        cursor: Option<SubscriptionCursor>,
        terminal: bool,
    ) -> bool {
        let mut frame = OutgoingFrame::new(frame.encode());
        loop {
            {
                let Some(inner) = self.inner.upgrade() else {
                    return false;
                };
                let mut inner = inner.lock();
                let Some(entry) = inner.streams.get_mut(&self.stream_id) else {
                    return false;
                };
                if !terminal && *entry.cancel.borrow() {
                    return false;
                }
                match frame_tx.try_send(frame) {
                    Ok(()) => {
                        if let Some(cursor) = cursor {
                            entry.final_cursor = Some(cursor);
                        }
                        return true;
                    }
                    Err(flume::TrySendError::Disconnected(_)) => return false,
                    Err(flume::TrySendError::Full(pending)) => frame = pending,
                }
            }
            tokio::time::sleep(OUTPUT_RETRY).await;
        }
    }
}

fn project_stage(stage: Stage) -> LifecycleStage {
    match stage {
        Stage::Extraction => LifecycleStage::Extraction,
        Stage::EntityResolution => LifecycleStage::EntityResolution,
        Stage::StatementIndexing => LifecycleStage::StatementIndexing,
        Stage::LexicalPublication => LifecycleStage::LexicalPublication,
        Stage::StatementVectors => LifecycleStage::StatementVectors,
        Stage::AutoEdges => LifecycleStage::AutoEdges,
        Stage::TemporalEdges => LifecycleStage::TemporalEdges,
    }
}

fn project_obligation(work: Obligation) -> LifecycleObligation {
    LifecycleObligation {
        stage: project_stage(work.stage()),
        item: work.item(),
        token: work.token(),
    }
}

fn project_lifecycle(cursor: SubscriptionCursor, item: JournalItem) -> LifecycleEvent {
    let state = match item.event() {
        WriteEvent::Accepted => LifecycleState::Accepted,
        WriteEvent::RepairStarted => LifecycleState::RepairStarted,
        WriteEvent::Queued(work) => LifecycleState::Queued {
            obligation: project_obligation(work),
        },
        WriteEvent::Started(work) => LifecycleState::Started {
            obligation: project_obligation(work),
        },
        WriteEvent::Retrying(work) => LifecycleState::Retrying {
            obligation: project_obligation(work),
        },
        WriteEvent::Completed { obligation, count } => LifecycleState::Completed {
            obligation: project_obligation(obligation),
            count,
        },
        WriteEvent::Replaced {
            obligation,
            replacement,
        } => LifecycleState::Replaced {
            obligation: project_obligation(obligation),
            replacement: project_obligation(replacement),
        },
        WriteEvent::Failed(failure) => LifecycleState::Failed {
            stage: project_stage(failure.stage()),
            cause: match failure.cause() {
                FailureCause::PermanentProviderFailure => {
                    LifecycleFailureCause::PermanentProviderFailure
                }
                FailureCause::RetryExhausted => LifecycleFailureCause::RetryExhausted,
                FailureCause::PublicationFailed => LifecycleFailureCause::PublicationFailed,
                FailureCause::InvalidData => LifecycleFailureCause::InvalidData,
            },
        },
        WriteEvent::Settled => LifecycleState::Settled,
    };
    LifecycleEvent {
        cursor,
        write_lsn: item.write().lsn(),
        member: item.write().member(),
        attempt: item.attempt(),
        state,
    }
}

fn event_frame(stream_id: u32, event: SubscriptionEvent) -> Result<Frame, ProtocolError> {
    Frame::try_new(
        Opcode::SubscribeEvent.as_u16(),
        0,
        stream_id,
        ResponseBody::SubscribeEvent(event).encode(),
    )
}

pub fn empty_subscription_event_frame(stream_id: u32) -> Frame {
    Frame::new(
        Opcode::SubscribeEvent.as_u16(),
        FLAG_EOS,
        stream_id,
        Vec::new(),
    )
}

// ---------------------------------------------------------------------------
// UNSUBSCRIBE / CANCEL_STREAM frame builders
// ---------------------------------------------------------------------------

pub fn build_unsubscribe_response_frame(
    request_stream_id: u32,
    req: &UnsubscribeRequest,
    final_cursor: Option<SubscriptionCursor>,
) -> Frame {
    let body = ResponseBody::Unsubscribe(UnsubscribeResponse {
        target_stream_id: req.target_stream_id,
        final_cursor,
    });
    Frame::new(
        Opcode::UnsubscribeResp.as_u16(),
        FLAG_EOS,
        request_stream_id,
        body.encode(),
    )
}

pub fn build_cancel_stream_ack_frame(
    request_stream_id: u32,
    req: &CancelStreamRequest,
    now_unix_nanos: u64,
) -> Frame {
    let body = ResponseBody::CancelStreamAck(CancelStreamAck {
        target_stream_id: req.target_stream_id,
        cancelled_at_unix_nanos: now_unix_nanos,
    });
    Frame::new(
        Opcode::CancelStreamAck.as_u16(),
        FLAG_EOS,
        request_stream_id,
        body.encode(),
    )
}

#[cfg(test)]
mod slot_reclaim_tests {
    use super::*;
    use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
    use brain_protocol::envelope::response::EventType;
    use std::time::Duration;

    /// A hub with one broadcast bus and no real shard behind it. The
    /// caller keeps the returned `Sender` to publish synthetic events
    /// onto the single shard's channel.
    fn test_hub() -> (ShardEventHub, broadcast::Sender<EventEnvelope>) {
        let (tx, _keep) = broadcast::channel::<EventEnvelope>(16);
        let hub = ShardEventHub {
            per_shard_bus: Arc::new(vec![tx.clone()]),
            journal_hints: Arc::new(vec![watch::channel(()).0]),
            broadcast_capacity: 16,
        };
        (hub, tx)
    }

    #[test]
    fn terminator_carries_no_event() {
        let frame = empty_subscription_event_frame(7);
        assert!(frame.payload.is_empty());
        assert_eq!(frame.header.flags_u8() & FLAG_EOS, FLAG_EOS);
    }

    fn start_test_feed(
        registry: &SubscriptionRegistry,
        stream_id: u32,
        frame_tx: flume::Sender<OutgoingFrame>,
    ) {
        let slot = registry
            .reserve(stream_id, SpaceId::NIL)
            .expect("reserve stream");
        let mut business = registry.hub.subscribe_shard(0).expect("test feed");
        let mut cancel = slot.cancellation();
        tokio::spawn(
            async move {
                let event = tokio::select! {
                    _ = cancel.wait_for(|cancelled| *cancelled) => return,
                    event = business.recv() => event.expect("event"),
                };
                let frame = event_frame(stream_id, event.to_wire()).expect("event frame");
                assert!(!slot.enqueue(&frame_tx, frame, None, false).await);
            }
            .in_current_span(),
        );
    }

    fn synthetic_event(lsn: u64) -> EventEnvelope {
        EventEnvelope {
            lsn,
            event_type: EventType::Encoded,
            memory_id: MemoryId::from(1u128),
            session_id: SessionId::default(),
            kind: MemoryKind::Episodic,
            salience: 0.5,
            timestamp_unix_nanos: 0,
            text: None,
            graph_payload: None,
            edge_payload: None,
            stage_kind: None,
            stage_outcome: None,
            stage_payload: None,
            space_id: SpaceId::default(),
            vector: None,
        }
    }

    async fn wait_for_count(registry: &SubscriptionRegistry, want: usize) {
        for _ in 0..200 {
            if registry.active_count() == want {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!(
            "active_count never reached {want}; stuck at {}",
            registry.active_count()
        );
    }

    #[test]
    fn subscription_space_refusal_leaves_an_unscoped_reservation_intact() {
        let (hub, _event_tx) = test_hub();
        let registry = SubscriptionRegistry::new(hub, 1);
        let slot = registry.reserve(7, SpaceId::NIL).expect("reserve stream");
        let cancellation = slot.cancellation();

        assert!(matches!(
            registry.unsubscribe(7, SpaceId::NIL),
            Err(brain_ops::OpError::SpaceRequired)
        ));
        assert_eq!(registry.active_count(), 1);
        assert!(!*cancellation.borrow());

        registry.cancel(7);
        assert!(*cancellation.borrow());
    }

    /// A subscription that exits *naturally* (client gone — the
    /// outgoing frame channel's receiver is dropped, so the task's
    /// frame send fails and it returns) must free its registry slot.
    /// Before the RAII guard, only `cancel()` freed the slot, so this
    /// path leaked one subscription slot forever.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn natural_exit_frees_slot() {
        let (hub, event_tx) = test_hub();
        let registry = SubscriptionRegistry::new(hub, 4);

        let (frame_tx, frame_rx) = flume::bounded(16);
        // Model a disconnected client: nothing will ever read frames,
        // and the sender sees the channel as closed.
        drop(frame_rx);

        start_test_feed(&registry, 1, frame_tx);
        // The active subscription keeps the reserved slot.
        assert_eq!(registry.active_count(), 1);

        // Publish an event; the task wakes, tries to forward it, the
        // send fails (receiver gone), the task returns, and the guard
        // reclaims the slot.
        event_tx.send(synthetic_event(1)).expect("broadcast send");

        wait_for_count(&registry, 0).await;
        assert_eq!(registry.active_count(), 0);
    }

    /// After a natural exit reclaims the slot, the same `stream_id`
    /// can be reused for a fresh subscription — proof the entry is
    /// truly gone and not merely dead-but-present (which would trip
    /// `StreamIdInUse`).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_id_reusable_after_natural_exit() {
        let (hub, event_tx) = test_hub();
        let registry = SubscriptionRegistry::new(hub, 4);

        let (frame_tx, frame_rx) = flume::bounded(16);
        drop(frame_rx);
        start_test_feed(&registry, 7, frame_tx);
        event_tx.send(synthetic_event(1)).expect("broadcast send");
        wait_for_count(&registry, 0).await;

        // Same stream_id, fresh live receiver — must not be
        // StreamIdInUse.
        let (frame_tx2, _frame_rx2) = flume::bounded(16);
        start_test_feed(&registry, 7, frame_tx2);
        assert_eq!(registry.active_count(), 1);
        // Clean shutdown of the live subscription.
        registry.cancel(7);
    }

    /// Churn `max_streams` subscriptions to natural exit, one at a
    /// time, then confirm a fresh subscribe still succeeds. Before the
    /// fix, leaked entries would exhaust the per-connection cap and
    /// this final subscribe would fail with `StreamLimitExceeded`
    /// despite zero live subscriptions.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn churn_does_not_exhaust_cap() {
        let (hub, event_tx) = test_hub();
        let max = 3;
        let registry = SubscriptionRegistry::new(hub, max);

        for id in 0..(max as u32 * 3) {
            let (frame_tx, frame_rx) = flume::bounded(16);
            drop(frame_rx);
            start_test_feed(&registry, id, frame_tx);
            event_tx.send(synthetic_event(1)).expect("broadcast send");
            wait_for_count(&registry, 0).await;
        }

        // Cap is fully reclaimed: a live subscription still fits.
        let (frame_tx, _frame_rx) = flume::bounded(16);
        start_test_feed(&registry, 999, frame_tx);
        assert_eq!(registry.active_count(), 1);
    }
}
