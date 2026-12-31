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
    /// Live lag notices delivered to subscribers.
    live_lag_notices: AtomicU64,
    /// Broadcast events missed across delivered live lag notices.
    live_events_missed: AtomicU64,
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
    fn record_live_lag(&self, missed: u64) {
        self.inner.live_lag_notices.fetch_add(1, Ordering::Relaxed);
        self.inner
            .live_events_missed
            .fetch_add(missed, Ordering::Relaxed);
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

use brain_core::{MemoryId, ShardId, SpaceId};
use brain_metadata::{
    FailureCause, HistoryForgetMode, JournalItem, Obligation, ReportedStage, WriteEvent,
};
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
    ForgottenEvent, LaggedEvent, LifecycleEvent, LifecycleObligation, LifecycleState,
    LiveLaggedEvent, RestoredEvent, SubscriptionCursor, SubscriptionEvent,
    SubscriptionJournalEvent, SupersededEvent,
};
use brain_protocol::shared::enums::{LifecycleFailureCause, LifecycleStage};
use brain_protocol::ForgetMode;
use brain_protocol::Frame;
use parking_lot::Mutex;
use tokio::sync::{broadcast, watch};
use tracing::{debug, warn, Instrument as _};

use super::dispatch::{LiveRevocation, LiveRevocationError};
use crate::connection::{
    ConnectionTasks, JournalMemory, OutgoingFrame, SubscriptionJournalPage, SubscriptionOwnerLease,
};
use crate::shard::{ShardFeedItem, ShardHandle};

/// Capacity of the separate, live business change feed.
pub const DEFAULT_SUBSCRIPTION_BROADCAST_CAPACITY: usize = 1024;
const FLAG_EOS: u8 = 1 << 7;
const PAGE_LIMIT: usize = 32;
const JOURNAL_REFRESH: Duration = Duration::from_millis(250);
const OUTPUT_RETRY: Duration = Duration::from_millis(2);

/// One bridge per shard for live business events and coalescible journal hints.
#[derive(Clone)]
pub struct ShardEventHub {
    per_shard_bus: Arc<Vec<broadcast::Sender<ShardFeedItem>>>,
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

    fn subscribe_shard(&self, shard_id: ShardId) -> Option<broadcast::Receiver<ShardFeedItem>> {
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
    events_rx: flume::Receiver<ShardFeedItem>,
    bcast_tx: broadcast::Sender<ShardFeedItem>,
    hint: watch::Sender<()>,
) {
    while let Ok(item) = events_rx.recv_async().await {
        hint.send_replace(());
        if bcast_tx.receiver_count() != 0 && bcast_tx.send(item).is_err() {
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
    /// The listener's task set every delivery task joins.
    tasks: ConnectionTasks,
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
    pub fn new(hub: ShardEventHub, max_streams: usize, tasks: ConnectionTasks) -> Self {
        Self::with_metrics(hub, SubscriptionMetrics::default(), max_streams, tasks)
    }

    /// Share subscription counters with the admin exposition path.
    pub fn with_metrics(
        hub: ShardEventHub,
        metrics: SubscriptionMetrics,
        max_streams: usize,
        tasks: ConnectionTasks,
    ) -> Self {
        Self {
            hub,
            inner: Arc::new(Mutex::new(RegistryInner {
                streams: HashMap::new(),
            })),
            max_streams: max_streams.max(1),
            metrics,
            tasks,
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

    /// Validate the cursor and journal filters before opening the stream.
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
        live_revocation: LiveRevocation,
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
        if let (Some(selector), Some(reference)) = (&req.filter.similar_to, similarity_reference) {
            filter.set_similarity_reference(reference, selector.threshold);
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
            live_revocation,
            owner,
            slot,
            frame_tx,
            filter,
            business: LiveFeed(business),
            hints,
            position,
            generation,
            page_limit: (req.max_inflight as usize).min(PAGE_LIMIT),
            metrics: self.metrics.clone(),
        };
        self.tasks.spawn(delivery.run(opening).in_current_span());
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
    #[error(transparent)]
    LiveRevocation(#[from] LiveRevocationError),
}

impl OpError {
    pub fn to_error_frame(&self, stream_id: u32) -> Frame {
        let (code, message) = match self {
            Self::StreamIdInUse => (ErrorCode::StreamIdInUse, self.to_string()),
            Self::StreamLimitExceeded => (ErrorCode::StreamLimitExceeded, self.to_string()),
            Self::ShardOutOfRange(_) => (ErrorCode::ShardUnavailable, self.to_string()),
            Self::OversizeEvent => (ErrorCode::OversizePayload, self.to_string()),
            Self::LiveRevocation(error) => return error.to_error_frame(stream_id),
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

/// Owns the shard's live receiver and translates broadcast gaps into missed-event counts.
struct LiveFeed(broadcast::Receiver<ShardFeedItem>);

/// A live event, a missed-item count, or closure of the shard's feed.
#[expect(
    clippy::large_enum_variant,
    reason = "The received live event is stored inline"
)]
enum LiveItem {
    Event(EventEnvelope),
    Missed(u64),
    Closed,
}

impl LiveFeed {
    /// Reports a gap before yielding the oldest retained event.
    async fn next(&mut self) -> LiveItem {
        match self.0.recv().await {
            Ok(ShardFeedItem::Event(event)) => LiveItem::Event(event),
            Ok(ShardFeedItem::Missed(missed))
            | Err(broadcast::error::RecvError::Lagged(missed)) => LiveItem::Missed(missed),
            Err(broadcast::error::RecvError::Closed) => LiveItem::Closed,
        }
    }
}

/// The journal a subscription delivers: its space and pages of entries after a position.
pub trait SubscriptionJournal: Send + Sync + 'static {
    fn space(&self) -> SpaceId;

    fn read_events(
        &self,
        after: u64,
        limit: usize,
        filter: &ParsedFilter,
    ) -> impl std::future::Future<Output = Result<SubscriptionJournalPage, brain_ops::OpError>> + Send;
}

impl SubscriptionJournal for SubscriptionOwnerLease {
    fn space(&self) -> SpaceId {
        self.identity().space()
    }

    fn read_events(
        &self,
        after: u64,
        limit: usize,
        filter: &ParsedFilter,
    ) -> impl std::future::Future<Output = Result<SubscriptionJournalPage, brain_ops::OpError>> + Send
    {
        Self::read_events(self, after, limit, filter)
    }
}

/// Delivers one subscription. Every frame it pushes, a live-lag notice included, carries
/// the journal position the subscription has consumed through, the position a client
/// resumes from.
struct Delivery<J> {
    live_revocation: LiveRevocation,
    owner: J,
    slot: SubscriptionSlot,
    frame_tx: flume::Sender<OutgoingFrame>,
    filter: ParsedFilter,
    business: LiveFeed,
    hints: watch::Receiver<()>,
    position: u64,
    generation: [u8; 16],
    page_limit: usize,
    metrics: SubscriptionMetrics,
}

impl<J: SubscriptionJournal> Delivery<J> {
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
            if !self.push(frame, None).await? {
                return Ok(());
            }
        }

        let space = self.owner.space();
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
                let page = self
                    .owner
                    .read_events(self.position, self.page_limit, &self.filter)
                    .await?;
                read_journal = page.missed().is_some() || !page.events().is_empty();
                if let Some(missed) = page.missed() {
                    let first_missed = missed.first_missed();
                    let last_missed = missed.last_missed();
                    if !self
                        .send_journal(
                            last_missed,
                            journal_frame(
                                self.slot.stream_id,
                                SubscriptionJournalEvent::Lagged(LaggedEvent {
                                    cursor: self.cursor(last_missed),
                                    first_missed,
                                    last_missed,
                                }),
                            ),
                        )
                        .await?
                    {
                        return Ok(());
                    }
                    self.metrics.record_lag(last_missed - first_missed + 1);
                }
                for &(item, memory_id) in page.events() {
                    let cursor = self.cursor(item.position());
                    if !self
                        .slot
                        .deliver_journal_entry(
                            &self.filter,
                            cursor,
                            item,
                            memory_id,
                            page.memory(memory_id),
                            |frame| self.push(frame, Some(cursor)),
                        )
                        .await?
                    {
                        return Ok(());
                    }
                    self.position = cursor.position;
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
                item = self.business.next() => match item {
                    LiveItem::Event(event) if self.filter.matches_business_event(space, &event) => {
                        let frame = event_frame(self.slot.stream_id, event.to_wire())
                            .map_err(|_| OpError::OversizeEvent)?;
                        if !self.push(frame, None).await? {
                            return Ok(());
                        }
                    }
                    LiveItem::Event(_) => {}
                    LiveItem::Missed(missed) => {
                        debug!(stream_id = self.slot.stream_id, missed, "live business feed lagged");
                        let frame = live_lag_frame(self.slot.stream_id, self.cursor(self.position), missed)?;
                        if !self.push(frame, None).await? {
                            return Ok(());
                        }
                        self.metrics.record_live_lag(missed);
                    }
                    LiveItem::Closed => return Ok(()),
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
        frame: Result<Frame, OpError>,
    ) -> Result<bool, OpError> {
        let frame = frame?;
        if !self.push(frame, Some(self.cursor(position))).await? {
            return Ok(false);
        }
        self.position = position;
        Ok(true)
    }

    async fn push(
        &self,
        frame: Frame,
        cursor: Option<SubscriptionCursor>,
    ) -> Result<bool, LiveRevocationError> {
        self.live_revocation.enforce_live_revocation().await?;
        Ok(self
            .slot
            .enqueue(&self.frame_tx, frame, cursor, false)
            .await)
    }
}

impl SubscriptionSlot {
    async fn deliver_journal_entry(
        &self,
        filter: &ParsedFilter,
        cursor: SubscriptionCursor,
        item: JournalItem,
        memory_id: Option<MemoryId>,
        memory: Option<&JournalMemory>,
        send: impl AsyncFnOnce(Frame) -> Result<bool, LiveRevocationError>,
    ) -> Result<bool, LiveRevocationError> {
        if !filter.matches_journal_entry(
            memory_id,
            memory.and_then(JournalMemory::session),
            memory.and_then(JournalMemory::kind),
            memory.and_then(JournalMemory::vector),
        ) {
            return Ok(self.advance_cursor(cursor));
        }
        match lifecycle_frame(self.stream_id, cursor, item, memory_id) {
            Ok(Some(frame)) => send(frame).await,
            Ok(None) => Ok(self.advance_cursor(cursor)),
            Err(error) => {
                warn!(position = cursor.position, error = %error, "skipped oversized journal event");
                Ok(self.advance_cursor(cursor))
            }
        }
    }

    /// Record a consumed journal position that produced no frame.
    fn advance_cursor(&self, cursor: SubscriptionCursor) -> bool {
        let Some(inner) = self.inner.upgrade() else {
            return false;
        };
        let mut inner = inner.lock();
        let Some(entry) = inner.streams.get_mut(&self.stream_id) else {
            return false;
        };
        if *entry.cancel.borrow() {
            return false;
        }
        entry.final_cursor = Some(cursor);
        true
    }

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

fn project_stage(stage: ReportedStage) -> LifecycleStage {
    match stage {
        ReportedStage::Embedding => LifecycleStage::Embedding,
        ReportedStage::Extraction => LifecycleStage::Extraction,
        ReportedStage::EntityResolution => LifecycleStage::EntityResolution,
        ReportedStage::StatementIndexing => LifecycleStage::StatementIndexing,
        ReportedStage::LexicalPublication => LifecycleStage::LexicalPublication,
        ReportedStage::StatementVectors => LifecycleStage::StatementVectors,
        ReportedStage::AutoEdges => LifecycleStage::AutoEdges,
        ReportedStage::TemporalEdges => LifecycleStage::TemporalEdges,
    }
}

fn project_cause(cause: FailureCause) -> LifecycleFailureCause {
    match cause {
        FailureCause::PermanentProviderFailure => LifecycleFailureCause::PermanentProviderFailure,
        FailureCause::RetryExhausted => LifecycleFailureCause::RetryExhausted,
        FailureCause::PublicationFailed => LifecycleFailureCause::PublicationFailed,
        FailureCause::InvalidData => LifecycleFailureCause::InvalidData,
    }
}

fn project_obligation(work: Obligation) -> LifecycleObligation {
    LifecycleObligation {
        stage: project_stage(work.stage().reported()),
        item: work.item(),
        token: work.token(),
    }
}

fn project_yield(extracted: brain_metadata::ExtractionYield) -> brain_protocol::ExtractionYield {
    brain_protocol::ExtractionYield {
        entities: extracted.entities,
        statements: extracted.statements,
        relations: extracted.relations,
        dropped: extracted.dropped,
        usage: extracted
            .usage
            .map(|usage| brain_protocol::DerivationUsage {
                prompt_tokens: usage.prompt_tokens,
                cached_tokens: usage.cached_tokens,
                completion_tokens: usage.completion_tokens,
                reasoning_tokens: usage.reasoning_tokens,
            }),
    }
}

fn lifecycle_frame(
    stream_id: u32,
    cursor: SubscriptionCursor,
    item: JournalItem,
    memory_id: Option<MemoryId>,
) -> Result<Option<Frame>, OpError> {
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
        WriteEvent::Completed {
            obligation,
            count,
            extracted,
        } => LifecycleState::Completed {
            obligation: project_obligation(obligation),
            count,
            extracted: extracted.map(project_yield),
        },
        WriteEvent::Skipped(work) => LifecycleState::Skipped {
            obligation: project_obligation(work),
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
            cause: project_cause(failure.cause()),
        },
        WriteEvent::Settled => LifecycleState::Settled,
        WriteEvent::Halted(failure) => LifecycleState::Halted {
            stage: project_stage(failure.stage()),
            cause: project_cause(failure.cause()),
        },
        WriteEvent::Superseded {
            memory_id,
            by_memory,
            ..
        } => {
            let Some(superseded_by) = by_memory.map(u128::from_be_bytes) else {
                debug!(
                    position = cursor.position,
                    "skipped superseded journal notice without replacement"
                );
                return Ok(None);
            };
            return journal_frame(
                stream_id,
                SubscriptionJournalEvent::Superseded(SupersededEvent {
                    cursor,
                    memory_id: u128::from_be_bytes(memory_id),
                    superseded_by,
                }),
            )
            .map(Some);
        }
        WriteEvent::Forgotten {
            memory_id, mode, ..
        } => {
            return journal_frame(
                stream_id,
                SubscriptionJournalEvent::Forgotten(ForgottenEvent {
                    cursor,
                    memory_id: u128::from_be_bytes(memory_id),
                    mode: match mode {
                        HistoryForgetMode::Soft => ForgetMode::Soft,
                        HistoryForgetMode::Hard => ForgetMode::Hard,
                    },
                }),
            )
            .map(Some);
        }
        WriteEvent::Restored { memory_id, .. } => {
            return journal_frame(
                stream_id,
                SubscriptionJournalEvent::Restored(RestoredEvent {
                    cursor,
                    memory_id: u128::from_be_bytes(memory_id),
                }),
            )
            .map(Some);
        }
        WriteEvent::HistoryChanged { ordinal, .. } | WriteEvent::Redacted { ordinal } => {
            LifecycleState::HistoryChanged { ordinal }
        }
    };
    journal_frame(
        stream_id,
        SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
            cursor,
            memory_id: memory_id.map(MemoryId::raw),
            write_lsn: item.write().lsn(),
            member: item.write().member(),
            attempt: item.attempt(),
            state,
        }),
    )
    .map(Some)
}

fn live_lag_frame(
    stream_id: u32,
    cursor: SubscriptionCursor,
    missed: u64,
) -> Result<Frame, OpError> {
    journal_frame(
        stream_id,
        SubscriptionJournalEvent::LiveLagged(LiveLaggedEvent { cursor, missed }),
    )
}

fn journal_frame(stream_id: u32, journal: SubscriptionJournalEvent) -> Result<Frame, OpError> {
    event_frame(stream_id, SubscriptionEvent::from_journal(journal))
        .map_err(|_| OpError::OversizeEvent)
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
    use brain_metadata::Stage;
    use brain_protocol::envelope::response::EventType;
    use std::time::Duration;

    /// A hub with one broadcast bus and no real shard behind it. The
    /// caller keeps the returned `Sender` to publish synthetic events
    /// onto the single shard's channel.
    pub fn test_hub() -> (ShardEventHub, broadcast::Sender<ShardFeedItem>) {
        let (tx, _keep) = broadcast::channel::<ShardFeedItem>(16);
        let hub = ShardEventHub {
            per_shard_bus: Arc::new(vec![tx.clone()]),
            journal_hints: Arc::new(vec![watch::channel(()).0]),
            broadcast_capacity: 16,
        };
        (hub, tx)
    }

    #[test]
    fn memories_settlement_skip_encodes_skipped_lifecycle_state() {
        use brain_metadata::{
            apply_transition, initialize_settlement, read_events, ProgressChange,
        };
        use brain_metadata::{Transition, WriteKey};
        use redb::ReadableDatabase;

        let db = redb::Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let write = WriteKey::new(1, 3);
        let work = Obligation::new(Stage::Extraction, [2; 16], 5);
        let txn = db.begin_write().unwrap();
        initialize_settlement(&txn).unwrap();
        apply_transition(
            &txn,
            Transition::new(
                brain_metadata::OperationKey::wal_member(write),
                write,
                ProgressChange::Accept {
                    obligations: vec![work],
                },
            ),
        )
        .unwrap();
        apply_transition(
            &txn,
            Transition::new(
                brain_metadata::OperationKey::wal_member(WriteKey::new(2, 0)),
                write,
                ProgressChange::Skip(work),
            ),
        )
        .unwrap();
        txn.commit().unwrap();

        let (_, events) = read_events(&db.begin_read().unwrap(), 0, 8)
            .unwrap()
            .into_parts();
        let skipped = events
            .into_iter()
            .find(|item| item.event() == WriteEvent::Skipped(work))
            .unwrap();
        let cursor = SubscriptionCursor {
            generation: [4; 16],
            position: skipped.position(),
        };
        let memory_id = MemoryId::from(42u128);
        let frame = lifecycle_frame(7, cursor, skipped, Some(memory_id))
            .unwrap()
            .unwrap();
        let event =
            ciborium::from_reader::<SubscriptionEvent, _>(frame.payload.as_slice()).unwrap();
        assert_eq!(event.event_type, EventType::Lifecycle);
        let Some(SubscriptionJournalEvent::Lifecycle(lifecycle)) = event.journal.as_deref() else {
            panic!("expected a lifecycle journal event");
        };
        assert_eq!(lifecycle.cursor, cursor);
        assert_eq!(lifecycle.memory_id, Some(memory_id.raw()));
        assert_eq!(lifecycle.write_lsn, 1);
        assert_eq!(lifecycle.member, 3);
        assert_eq!(lifecycle.attempt, 0);
        assert_eq!(
            lifecycle.state,
            LifecycleState::Skipped {
                obligation: LifecycleObligation {
                    stage: LifecycleStage::Extraction,
                    item: [2; 16],
                    token: 5,
                },
            }
        );
    }

    #[test]
    fn memories_extraction_completed_once() {
        use brain_metadata::{
            apply_transition, initialize_settlement, read_events, ProgressChange, Transition,
            WriteKey,
        };
        use redb::ReadableDatabase;

        let write = WriteKey::new(1, 0);
        let extraction = Obligation::new(Stage::Extraction, [2; 16], 5);
        let extraction_wire = LifecycleObligation {
            stage: LifecycleStage::Extraction,
            item: [2; 16],
            token: 5,
        };

        let db = redb::Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        initialize_settlement(&txn).unwrap();
        let changes = vec![
            ProgressChange::Accept {
                obligations: vec![extraction],
            },
            ProgressChange::Start(extraction),
            ProgressChange::Complete {
                obligation: extraction,
                count: 1,
                extracted: None,
                successors: vec![],
            },
        ];
        for (i, change) in changes.into_iter().enumerate() {
            let transition = Transition::new(
                brain_metadata::OperationKey::wal_member(WriteKey::new(i as u64 + 1, 0)),
                write,
                change,
            );
            apply_transition(&txn, transition).unwrap();
        }
        txn.commit().unwrap();

        let (_, events) = read_events(&db.begin_read().unwrap(), 0, 16)
            .unwrap()
            .into_parts();
        let memory_id = MemoryId::from(42u128);
        let mut states = Vec::new();
        for item in events.iter().copied() {
            let cursor = SubscriptionCursor {
                generation: [4; 16],
                position: item.position(),
            };
            if let Some(frame) = lifecycle_frame(7, cursor, item, Some(memory_id)).unwrap() {
                let event: SubscriptionEvent =
                    ciborium::from_reader(frame.payload.as_slice()).unwrap();
                let Some(SubscriptionJournalEvent::Lifecycle(lifecycle)) = event.journal.as_deref()
                else {
                    panic!("expected a lifecycle journal event");
                };
                assert_eq!(lifecycle.cursor, cursor);
                assert_eq!(lifecycle.memory_id, Some(memory_id.raw()));
                if !matches!(
                    lifecycle.state,
                    LifecycleState::Accepted | LifecycleState::Settled
                ) {
                    states.push(lifecycle.state);
                }
            }
        }
        assert_eq!(
            states,
            vec![
                LifecycleState::Queued {
                    obligation: extraction_wire,
                },
                LifecycleState::Started {
                    obligation: extraction_wire,
                },
                LifecycleState::Completed {
                    obligation: extraction_wire,
                    count: 1,
                    extracted: None,
                },
            ]
        );
    }

    #[tokio::test]
    async fn memories_subscribe_delivery_edges() {
        use brain_metadata::{
            append_history, apply_transition, initialize_settlement, read_events, HistoryChange,
            HistoryEvent, HistoryRetention, ProgressChange, Transition, WriteKey,
        };
        use redb::ReadableDatabase;

        let db = redb::Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        initialize_settlement(&txn).unwrap();
        let write = WriteKey::new(1, 0);
        apply_transition(
            &txn,
            Transition::new(
                brain_metadata::OperationKey::wal_member(write),
                write,
                ProgressChange::Accept {
                    obligations: vec![Obligation::new(Stage::Extraction, [2; 16], 5)],
                },
            ),
        )
        .unwrap();
        let memory_id = MemoryId::from(42u128);
        append_history(
            &txn,
            memory_id,
            1,
            2,
            &[
                HistoryEvent {
                    change: HistoryChange::Superseded,
                    by_memory: None,
                    actor: None,
                },
                HistoryEvent {
                    change: HistoryChange::Restored,
                    by_memory: None,
                    actor: None,
                },
            ],
            HistoryRetention::DEFAULT,
        )
        .unwrap();
        txn.commit().unwrap();
        let (_, events) = read_events(&db.begin_read().unwrap(), 0, 8)
            .unwrap()
            .into_parts();
        let accepted = events
            .iter()
            .copied()
            .find(|item| item.event() == WriteEvent::Accepted)
            .unwrap();
        let [superseded, restored] = events[events.len() - 2..] else {
            panic!("expected two history notices");
        };
        let (hub, _) = test_hub();
        let registry = SubscriptionRegistry::new(hub, 1, ConnectionTasks::new());
        let mut filter = ParsedFilter::default();
        let cursor = |item: JournalItem| SubscriptionCursor {
            generation: [4; 16],
            position: item.position(),
        };
        let frame = lifecycle_frame(7, cursor(accepted), accepted, None)
            .unwrap()
            .unwrap();
        let event: SubscriptionEvent = ciborium::from_reader(frame.payload.as_slice()).unwrap();
        assert!(matches!(
            event.journal.as_deref(),
            Some(SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
                memory_id: None,
                state: LifecycleState::Accepted,
                ..
            }))
        ));

        for filtered in [false, true] {
            if filtered {
                filter.memory_ids = Some([memory_id].into_iter().collect());
            }
            let slot = registry.reserve(7, SpaceId::NIL).unwrap();
            let (tx, rx) = flume::unbounded();
            for (item, id, should_send) in [
                (accepted, None, !filtered),
                (superseded, Some(memory_id), false),
                (restored, Some(memory_id), true),
            ] {
                let position = cursor(item);
                assert!(slot
                    .deliver_journal_entry(&filter, position, item, id, None, async |frame| {
                        Ok(slot.enqueue(&tx, frame, Some(position), false).await)
                    })
                    .await
                    .unwrap());
                assert_eq!(rx.len(), usize::from(should_send));
                if should_send {
                    rx.try_recv().unwrap();
                }
                assert_eq!(
                    registry.inner.lock().streams[&7].final_cursor,
                    Some(cursor(item))
                );
            }
        }
    }

    #[tokio::test]
    async fn a_redacted_journal_entry_is_a_history_change_that_names_no_memory() {
        use brain_metadata::{
            append_history, read_events, test_support, HistoryChange, HistoryEvent,
            HistoryRetention, RowScope, WriteKey,
        };
        use redb::ReadableDatabase;

        let db = redb::Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let txn = brain_metadata::StatementWriteTransaction::begin(&db, None).unwrap();
        let memory_id = MemoryId::pack(7, 1, 1);
        let scope = RowScope::from_bytes(7, [2; 16]);
        test_support::admit_pending_write_at_next_position(&txn, scope, memory_id, 0);
        test_support::write_memory(&txn, scope, memory_id).unwrap();
        test_support::hard_forget_memory(&txn, memory_id);
        let changes: [_; 4] = std::array::from_fn(|_| HistoryEvent {
            change: HistoryChange::Restored,
            by_memory: None,
            actor: None,
        });
        append_history(&txn, memory_id, 10, 2, &changes, HistoryRetention::DEFAULT).unwrap();
        txn.commit().unwrap();
        let (_, items) = read_events(&db.begin_read().unwrap(), 0, 8)
            .unwrap()
            .into_parts();
        let item = *items.last().unwrap();
        assert_eq!(item.event(), WriteEvent::Redacted { ordinal: 3 });
        assert_eq!(item.write(), WriteKey::new(2, 0));

        let cursor = SubscriptionCursor {
            generation: [4; 16],
            position: item.position(),
        };
        let frame = lifecycle_frame(7, cursor, item, None)
            .unwrap()
            .expect("redacted entry should produce a lifecycle frame");
        let event: SubscriptionEvent = ciborium::from_reader(frame.payload.as_slice()).unwrap();
        let Some(SubscriptionJournalEvent::Lifecycle(lifecycle)) = event.journal.as_deref() else {
            panic!("expected a lifecycle journal event");
        };
        assert_eq!(lifecycle.cursor, cursor);
        assert_eq!(lifecycle.write_lsn, item.write().lsn());
        assert_eq!(lifecycle.member, item.write().member());
        assert_eq!(lifecycle.memory_id, None);
        assert_eq!(
            lifecycle.state,
            LifecycleState::HistoryChanged { ordinal: 3 }
        );

        let (hub, _) = test_hub();
        let registry = SubscriptionRegistry::new(hub, 1, ConnectionTasks::new());
        for filtered in [false, true] {
            let mut filter = ParsedFilter::default();
            if filtered {
                filter.memory_ids = Some([memory_id].into_iter().collect());
            }
            let slot = registry.reserve(7, SpaceId::NIL).unwrap();
            let (tx, rx) = flume::unbounded();
            assert!(slot
                .deliver_journal_entry(&filter, cursor, item, None, None, async |frame| {
                    Ok(slot.enqueue(&tx, frame, Some(cursor), false).await)
                })
                .await
                .unwrap());
            assert_eq!(rx.len(), usize::from(!filtered));
        }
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
        let mut business = LiveFeed(registry.hub.subscribe_shard(0).expect("test feed"));
        let mut cancel = slot.cancellation();
        tokio::spawn(
            async move {
                let event = tokio::select! {
                    _ = cancel.wait_for(|cancelled| *cancelled) => return,
                    item = business.next() => item,
                };
                let LiveItem::Event(event) = event else {
                    panic!("expected a live event");
                };
                let frame = event_frame(stream_id, event.to_wire()).expect("event frame");
                assert!(!slot.enqueue(&frame_tx, frame, None, false).await);
            }
            .in_current_span(),
        );
    }

    pub fn synthetic_event(lsn: u64) -> EventEnvelope {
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
        let registry = SubscriptionRegistry::new(hub, 1, ConnectionTasks::new());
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
        let registry = SubscriptionRegistry::new(hub, 4, ConnectionTasks::new());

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
        event_tx
            .send(ShardFeedItem::Event(synthetic_event(1)))
            .expect("broadcast send");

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
        let registry = SubscriptionRegistry::new(hub, 4, ConnectionTasks::new());

        let (frame_tx, frame_rx) = flume::bounded(16);
        drop(frame_rx);
        start_test_feed(&registry, 7, frame_tx);
        event_tx
            .send(ShardFeedItem::Event(synthetic_event(1)))
            .expect("broadcast send");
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
        let registry = SubscriptionRegistry::new(hub, max, ConnectionTasks::new());

        for id in 0..(max as u32 * 3) {
            let (frame_tx, frame_rx) = flume::bounded(16);
            drop(frame_rx);
            start_test_feed(&registry, id, frame_tx);
            event_tx
                .send(ShardFeedItem::Event(synthetic_event(1)))
                .expect("broadcast send");
            wait_for_count(&registry, 0).await;
        }

        // Cap is fully reclaimed: a live subscription still fits.
        let (frame_tx, _frame_rx) = flume::bounded(16);
        start_test_feed(&registry, 999, frame_tx);
        assert_eq!(registry.active_count(), 1);
    }
}

#[cfg(test)]
mod live_lag_cursor_tests;

#[cfg(test)]
mod live_lag_stall_tests;

#[cfg(test)]
mod live_feed_tests {
    use super::slot_reclaim_tests::{synthetic_event, test_hub};
    use super::*;
    use brain_protocol::envelope::response::EventType;

    #[tokio::test]
    async fn reports_exact_gap_then_resumes_at_the_oldest_retained_event() {
        let (hub, tx) = test_hub();
        let mut feed = LiveFeed(hub.subscribe_shard(0).expect("shard zero"));
        for lsn in 1..=40 {
            tx.send(ShardFeedItem::Event(synthetic_event(lsn)))
                .expect("broadcast send");
        }
        drop(tx);
        drop(hub);

        assert!(matches!(feed.next().await, LiveItem::Missed(24)));
        for lsn in 25..=40 {
            assert!(matches!(feed.next().await, LiveItem::Event(event) if event.lsn == lsn));
        }
        assert!(matches!(feed.next().await, LiveItem::Closed));
    }

    #[tokio::test]
    async fn fanout_lag_reaches_every_live_subscription_as_live_lagged() {
        const RETAINED: u64 = 4;
        const MISSED: u64 = 6;
        let (bus_tx, bus_rx) = broadcast::channel::<EventEnvelope>(RETAINED as usize);
        for lsn in 1..=MISSED + RETAINED {
            bus_tx.send(synthetic_event(lsn)).expect("shard bus send");
        }
        drop(bus_tx);

        let (hub, tx) = test_hub();
        let mut feeds = std::array::from_fn::<_, 2, _>(|_| {
            LiveFeed(hub.subscribe_shard(0).expect("shard zero"))
        });
        let hint = hub.journal_hints[0].clone();
        drop(hub);

        let (events_tx, events_rx) = flume::bounded(16);
        crate::shard::fanout_task(bus_rx, events_tx).await;
        bridge_task(0, events_rx, tx, hint).await;

        for feed in &mut feeds {
            assert!(matches!(feed.next().await, LiveItem::Missed(MISSED)));
            for lsn in MISSED + 1..=MISSED + RETAINED {
                assert!(matches!(feed.next().await, LiveItem::Event(event) if event.lsn == lsn));
            }
            assert!(matches!(feed.next().await, LiveItem::Closed));
        }
    }

    #[test]
    fn live_lag_frame_carries_the_count_and_current_journal_cursor() {
        let cursor = SubscriptionCursor {
            generation: [3; 16],
            position: 42,
        };
        let frame = live_lag_frame(17, cursor, 24).expect("encode notice");
        assert_eq!(frame.header.opcode_u16(), Opcode::SubscribeEvent.as_u16());
        assert_eq!(frame.header.stream_id_u32(), 17);
        let ResponseBody::SubscribeEvent(event) =
            ResponseBody::decode(Opcode::SubscribeEvent, &frame.payload).expect("decode notice")
        else {
            panic!("expected a subscription event");
        };
        assert_eq!(event.event_type, EventType::Lagged);
        assert_eq!(event.event_type as u8, 35);
        assert_eq!(event.memory_id, None);
        assert!(matches!(
            event.journal.as_deref(),
            Some(SubscriptionJournalEvent::LiveLagged(notice))
                if notice.cursor == cursor && notice.missed == 24
        ));
    }

    #[test]
    fn records_live_lag_separately_from_journal_lag() {
        let metrics = SubscriptionMetrics::default();
        metrics.record_start();
        metrics.record_lag(7);
        metrics.record_live_lag(24);
        metrics.record_live_lag(3);

        assert_eq!(metrics.inner.live_lag_notices.load(Ordering::Relaxed), 2);
        assert_eq!(metrics.inner.live_events_missed.load(Ordering::Relaxed), 27);
        assert_eq!(metrics.started(), 1);
        assert_eq!(metrics.dropped_due_to_lag(), 1);
        assert_eq!(metrics.skipped_events_on_lag(), 7);
    }
}
