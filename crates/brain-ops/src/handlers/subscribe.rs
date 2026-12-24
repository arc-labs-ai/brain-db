//! In-process subscription filters, registry, and one-shot dispatcher.
//!
//! The dispatcher waits for the first matching live event on the event bus.
//! Native streaming reads the exact-space journal
//! (`brain-server/src/network/subscribe.rs:838`) and shares filter parsing
//! with the dispatcher.
//!
//! A lagged receiver returns `OpError::Overloaded` on the dispatcher path.
//! The registry keeps that stream's last delivered LSN.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, SessionId};
use brain_embed::VECTOR_DIM;
use brain_metadata::{LinkFailure, LinkStageOutcome, SpaceLinkBatch, SpaceLinkInvalid};
use brain_protocol::envelope::request::{SubscribeRequest, UnsubscribeRequest};
use brain_protocol::envelope::response::{
    EdgeEventPayload, EventType, SubscriptionEvent, UnsubscribeResponse,
};
use brain_protocol::shared::enums::{
    StageAutoEdgePayload, StageKind, StageOutcome, StagePayload, StageTemporalEdgePayload,
};
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::{
    ExtractionSettlement, SpaceDerivationPayload, SpaceDerivationPayloadError, SpaceLinkPayload,
    SpaceLinkPayloadError,
};
use brain_storage::wal::WalRecord;
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;
use tokio::sync::broadcast;

use crate::context::OpsContext;
use crate::error::OpError;

/// Default broadcast channel capacity. A subscriber that lags by more
/// than this many envelopes will receive
/// [`broadcast::error::RecvError::Lagged`].
pub const DEFAULT_EVENT_CHANNEL_CAPACITY: usize = 1024;

/// Upper bound on the entry count of any one subscription filter list
/// (`session_filter`, `kinds`, `spaces`). Otherwise bounded only by the 16 MiB
/// payload cap; an explicit cap rejects a crafted oversized filter with
/// a clear `InvalidRequest` instead of building a large `HashSet`. The
/// bound is generous — far above any legitimate subscription scope.
pub const MAX_SUBSCRIBE_FILTER_ENTRIES: usize = 1024;

// ---------------------------------------------------------------------------
// LSN allocator + envelope.
// ---------------------------------------------------------------------------

/// Strictly-increasing per-process LSN. Events published to the bus
/// without a durable WAL LSN draw from this allocator;
/// [`LsnAllocator::bump_to`] holds it at or above the WAL-stamped
/// LSNs so both sources share one strictly-increasing sequence.
/// Allocation order does not guarantee delivery order.
#[derive(Debug, Default)]
pub struct LsnAllocator(AtomicU64);

impl LsnAllocator {
    /// Reserve the next LSN. Returns a value strictly greater than any
    /// previously returned value.
    pub fn next_lsn(&self) -> u64 {
        self.0.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Read the highest-allocated LSN without consuming one. Used by
    /// [`SubscriptionRegistry::register`] to snapshot the "started at"
    /// LSN for a fresh subscription.
    pub fn current(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }

    /// Advance the watermark to at least `floor`. Used by the WAL-
    /// stamped publish path so events that already carry a durable
    /// LSN keep the local allocator monotonic with respect to them.
    pub fn bump_to(&self, floor: u64) {
        let mut cur = self.0.load(Ordering::SeqCst);
        while floor > cur {
            match self
                .0
                .compare_exchange_weak(cur, floor, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
    }
}

/// Internal event payload pushed onto the [`EventBus`]. Carries the
/// raw `brain-core` types so per-subscriber filter evaluation is
/// cheap (no wire-type conversion until we serialise the matched
/// event).
#[derive(Clone, Debug)]
pub struct EventEnvelope {
    pub lsn: u64,
    pub event_type: EventType,
    pub memory_id: MemoryId,
    pub session_id: SessionId,
    pub kind: MemoryKind,
    pub salience: f32,
    pub timestamp_unix_nanos: u64,
    /// Memory text — `Some` only if the publisher carries it
    /// (encode publishes the text; forget does not).
    pub text: Option<String>,
    /// Typed opaque-body payload — `None` for substrate events,
    /// `Some(_)` for the typed-graph event variants.
    pub graph_payload: Option<brain_protocol::GraphEventPayload>,
    /// Unified-edge change-feed payload — `Some(_)` when `event_type`
    /// is `EdgeAdded`, `EdgeRemoved` or `EdgeSuperseded`.
    pub edge_payload: Option<EdgeEventPayload>,
    /// Stage triple — `Some(_)` when `event_type == StageCompleted`.
    /// All three are populated together; the helper publishers in
    /// brain-workers fill all three on the same envelope. `None` on
    /// every non-stage event.
    pub stage_kind: Option<brain_protocol::StageKind>,
    pub stage_outcome: Option<brain_protocol::StageOutcome>,
    pub stage_payload: Option<brain_protocol::StagePayload>,
    /// Space the event was attributed to. Substrate writers stamp
    /// their bound space; typed-graph handlers stamp the auth-time
    /// space the request ran under.
    pub space_id: brain_core::SpaceId,
    /// Embedding vector of the memory this event is about — `Some`
    /// only on memory/encode events (the writer has the freshly-
    /// embedded vector at publish time), `None` for forget / graph /
    /// edge / stage events. Carried so a similarity subscription
    /// (`SubscriptionFilter.similar_to`) can be evaluated network-side
    /// without a per-event shard lookup. `Arc` keeps the broadcast
    /// clone cheap (one refcount bump per receiver, not a 4096-byte
    /// copy).
    pub vector: Option<Arc<[f32; VECTOR_DIM]>>,
}

impl EventEnvelope {
    /// Convert to the wire [`SubscriptionEvent`].
    #[must_use]
    pub fn to_wire(&self) -> SubscriptionEvent {
        SubscriptionEvent {
            event_type: self.event_type,
            memory_id: (!self.memory_id.is_null()).then_some(self.memory_id.into()),
            session_id: self.session_id.into(),
            text: self.text.clone().unwrap_or_default(),
            kind: self.kind.into(),
            salience: self.salience,
            timestamp_unix_nanos: self.timestamp_unix_nanos,
            lsn: self.lsn,
            graph_payload: self.graph_payload.clone(),
            edge_payload: self.edge_payload.clone(),
            stage_kind: self.stage_kind,
            stage_outcome: self.stage_outcome,
            stage_payload: self.stage_payload.clone(),
            journal: None,
        }
    }
}

// ---------------------------------------------------------------------------
// EventBus.
// ---------------------------------------------------------------------------

/// In-process broadcast bus owning the per-shard LSN allocator. One
/// instance per `OpsContext`. Cloning is cheap (Arc inside).
pub struct EventBus {
    sender: broadcast::Sender<EventEnvelope>,
    lsn: LsnAllocator,
}

impl EventBus {
    #[must_use]
    pub fn new(channel_capacity: usize) -> Self {
        let (sender, _rx) = broadcast::channel(channel_capacity);
        Self {
            sender,
            lsn: LsnAllocator::default(),
        }
    }

    /// Highest-allocated LSN. New subscribers anchor on this value.
    pub fn current_lsn(&self) -> u64 {
        self.lsn.current()
    }

    /// Allocate a fresh LSN, stamp it on the envelope, and publish to
    /// all active subscribers. Returns the assigned LSN.
    ///
    /// `send` returns `Err` when there are no receivers; that's not
    /// a failure for us — events are dropped on the floor
    /// ("delivered at-least-once" applies only to *active*
    /// subscribers).
    pub fn publish(&self, mut env: EventEnvelope) -> u64 {
        env.lsn = self.lsn.next_lsn();
        let lsn = env.lsn;
        let _ = self.sender.send(env);
        lsn
    }

    /// Publish without minting an LSN — the envelope already carries
    /// one (typically assigned by [`crate::writer::WalSink`]).
    /// The internal allocator is still advanced so future bus-only
    /// publishes (workers that don't go through the WAL) stay
    /// monotonic.
    pub fn publish_prestamped(&self, env: EventEnvelope) {
        self.lsn.bump_to(env.lsn.saturating_add(1));
        let _ = self.sender.send(env);
    }

    /// Get a fresh receiver. Only events sent *after* this call are
    /// delivered.
    pub fn receiver(&self) -> broadcast::Receiver<EventEnvelope> {
        self.sender.subscribe()
    }

    /// Active subscriber count (useful for tests).
    pub fn subscriber_count(&self) -> usize {
        self.sender.receiver_count()
    }
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new(DEFAULT_EVENT_CHANNEL_CAPACITY)
    }
}

// ---------------------------------------------------------------------------
// ParsedFilter.
// ---------------------------------------------------------------------------

/// Registry-side filter representation. Built once at `register` time
/// so per-event matching is cheap (set lookups, no wire conversions).
#[derive(Clone, Debug, Default)]
pub struct ParsedFilter {
    pub session_filter: Option<HashSet<SessionId>>,
    pub kinds: Option<HashSet<MemoryKind>>,
    /// Subset of space ids the subscriber wants events for. `None`
    /// = all spaces (substrate-wide). On a shared shard this is
    /// the difference between "I see only my space" and "I see
    /// every space on this shard.".
    pub spaces: Option<HashSet<brain_core::SpaceId>>,
    /// Subset of memory ids the subscriber wants events for. `None`
    /// = all memories. Lets a client scope a subscription to a
    /// single in-flight write (e.g. to watch that write's async
    /// derivation stages complete) without seeing unrelated traffic
    /// on a busy shard.
    pub memory_ids: Option<HashSet<MemoryId>>,
    /// Salience floor. The wire `SubscriptionFilter` carries no
    /// counterpart, so [`parse_filter`] always leaves this `None` and
    /// no event is gated on it.
    pub min_salience: Option<f32>,
    /// Similarity gate. `Some` only after the connection layer has
    /// resolved the reference memory's vector (once, at registration
    /// time — see [`ParsedFilter::set_similarity_reference`]). When set,
    /// only events whose envelope carries a vector cosine-similar to the
    /// reference at or above the threshold match; vector-less events
    /// (forget / graph / edge / stage) never match. [`parse_filter`]
    /// validates the wire threshold but leaves this `None`; the
    /// reference vector is injected shard-side because the network-layer
    /// registry has no direct access to shard vectors.
    pub similar_to: Option<SimilarityMatch>,
}

/// Resolved similarity filter: the reference memory's embedding vector
/// plus the cosine threshold. Cheap to `Copy` (a fixed array + one f32),
/// so per-event matching is a single dot-product with no allocation.
#[derive(Clone, Copy, Debug)]
pub struct SimilarityMatch {
    pub reference: [f32; VECTOR_DIM],
    pub threshold: f32,
}

impl ParsedFilter {
    /// Inject the resolved reference vector for a similarity
    /// subscription. Called by the connection layer after it has fetched
    /// the reference memory's vector from the owning shard (once, at
    /// registration). `threshold` was already validated by
    /// [`parse_filter`].
    pub fn set_similarity_reference(&mut self, reference: [f32; VECTOR_DIM], threshold: f32) {
        self.similar_to = Some(SimilarityMatch {
            reference,
            threshold,
        });
    }

    /// Match an ordinary business event after binding the feed to its space.
    #[must_use]
    pub fn matches_business_event(&self, space: brain_core::SpaceId, env: &EventEnvelope) -> bool {
        env.space_id == space && env.event_type != EventType::StageCompleted && self.matches(env)
    }

    #[must_use]
    pub fn matches(&self, env: &EventEnvelope) -> bool {
        if let Some(spaces) = &self.spaces {
            if !spaces.contains(&env.space_id) {
                return false;
            }
        }
        if let Some(sessions) = &self.session_filter {
            // An encode stamps the session its memory was written under, and a
            // sessionless encode stamps `0`: an `Encoded` event satisfies a
            // session filter only when that filter names its session (or `0`
            // for a sessionless write). Typed-graph, edge and stage events belong to no
            // conversation and are published unstamped, so a session-scoped
            // subscriber still receives them and keeps the graph half of its
            // feed.
            let carries_session =
                env.event_type == EventType::Encoded || env.session_id != SessionId(0);
            if carries_session && !sessions.contains(&env.session_id) {
                return false;
            }
        }
        if let Some(ks) = &self.kinds {
            if !ks.contains(&env.kind) {
                return false;
            }
        }
        if let Some(ids) = &self.memory_ids {
            if !ids.contains(&env.memory_id) {
                return false;
            }
        }
        if let Some(t) = self.min_salience {
            if env.salience < t {
                return false;
            }
        }
        if let Some(sim) = &self.similar_to {
            // Similarity is about memory content: an event without a
            // vector (forget / graph / edge / stage) can never satisfy a
            // similarity subscription, so it drops rather than passing
            // the gate vacuously.
            match &env.vector {
                Some(v) if cosine(v.as_slice(), sim.reference.as_slice()) >= sim.threshold => {}
                _ => return false,
            }
        }
        true
    }
}

/// Cosine similarity between a memory's vector and a subscription's reference.
///
/// A zero-norm or length-mismatched pair scores `0.0`, so it fails the
/// threshold rather than poisoning it with `NaN`.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Parse the wire `SubscribeRequest` into a registry-side
/// [`ParsedFilter`]. Public so `brain-server`'s
/// connection-layer registry can reuse the same shape.
pub fn parse_filter(req: &SubscribeRequest) -> Result<ParsedFilter, OpError> {
    // Validate the similarity threshold up front. The reference *vector*
    // is resolved later, shard-side (the network registry has no direct
    // vector access), so `similar_to` is left `None` here and injected by
    // `ParsedFilter::set_similarity_reference` after that round-trip.
    if let Some(sim) = req.filter.similar_to {
        if !sim.threshold.is_finite() || !(-1.0..=1.0).contains(&sim.threshold) {
            return Err(OpError::InvalidRequest(format!(
                "subscribe: filter.similar_to.threshold must be a finite cosine in [-1.0, 1.0], got {}",
                sim.threshold
            )));
        }
    }
    if let Some(ref v) = req.filter.session_filter {
        if v.len() > MAX_SUBSCRIBE_FILTER_ENTRIES {
            return Err(OpError::InvalidRequest(format!(
                "subscribe: filter.session_filter must have <= {MAX_SUBSCRIBE_FILTER_ENTRIES} entries"
            )));
        }
    }
    if let Some(ref v) = req.filter.kinds {
        if v.len() > MAX_SUBSCRIBE_FILTER_ENTRIES {
            return Err(OpError::InvalidRequest(format!(
                "subscribe: filter.kinds must have <= {MAX_SUBSCRIBE_FILTER_ENTRIES} entries"
            )));
        }
    }
    if let Some(ref v) = req.filter.spaces {
        if v.len() > MAX_SUBSCRIBE_FILTER_ENTRIES {
            return Err(OpError::InvalidRequest(format!(
                "subscribe: filter.spaces must have <= {MAX_SUBSCRIBE_FILTER_ENTRIES} entries"
            )));
        }
    }
    if let Some(ref v) = req.filter.memory_ids {
        if v.len() > MAX_SUBSCRIBE_FILTER_ENTRIES {
            return Err(OpError::InvalidRequest(format!(
                "subscribe: filter.memory_ids must have <= {MAX_SUBSCRIBE_FILTER_ENTRIES} entries"
            )));
        }
    }
    let session_filter = req
        .filter
        .session_filter
        .as_ref()
        .map(|v| v.iter().copied().map(SessionId).collect::<HashSet<_>>());
    let kinds = req.filter.kinds.as_ref().map(|v| {
        v.iter()
            .copied()
            .map(MemoryKind::from)
            .collect::<HashSet<_>>()
    });
    // An empty space list is "no filter" (same as None) — the wire
    // encoding can't tell them apart cleanly, and an empty allowlist
    // would silently drop every event, which is rarely what a
    // subscriber means.
    let spaces = req.filter.spaces.as_ref().and_then(|v| {
        if v.is_empty() {
            None
        } else {
            Some(
                v.iter()
                    .copied()
                    .map(brain_core::SpaceId::from)
                    .collect::<HashSet<_>>(),
            )
        }
    });
    // An empty memory_ids list is "no filter" (same as None), mirroring
    // the `spaces` handling above — an empty allowlist would silently
    // drop every event.
    let memory_ids = req.filter.memory_ids.as_ref().and_then(|v| {
        if v.is_empty() {
            None
        } else {
            Some(
                v.iter()
                    .copied()
                    .map(MemoryId::from)
                    .collect::<HashSet<_>>(),
            )
        }
    });
    Ok(ParsedFilter {
        session_filter,
        kinds,
        spaces,
        memory_ids,
        min_salience: None,
        // Resolved by the connection layer after the one-time
        // reference-vector round-trip; see `set_similarity_reference`.
        similar_to: None,
    })
}

// ---------------------------------------------------------------------------
// SubscriptionRegistry.
// ---------------------------------------------------------------------------

struct SubEntry {
    /// Where this subscription has read to.
    ///
    /// Seeded from `EventBus::current_lsn()` at register time, which is also
    /// what the caller gets on its [`SubscriptionHandle`] — the registry does
    /// not keep a second copy of the starting point, nor of the filter: the
    /// handle carries the filter the dispatcher actually consults.
    final_lsn: AtomicU64,
}

struct RegistryInner {
    next_stream_id: u32,
    streams: HashMap<u32, SubEntry>,
}

/// Tracks in-process subscriptions by stream ID and records the last
/// delivered LSN for each stream.
pub struct SubscriptionRegistry {
    bus: Arc<EventBus>,
    inner: Mutex<RegistryInner>,
}

/// Per-subscription handle returned to callers. Holds the receiver
/// the caller pumps to deliver events.
pub struct SubscriptionHandle {
    pub target_stream_id: u32,
    pub started_at_lsn: u64,
    pub filter: ParsedFilter,
    pub receiver: broadcast::Receiver<EventEnvelope>,
}

impl SubscriptionRegistry {
    #[must_use]
    pub fn new(bus: Arc<EventBus>) -> Self {
        Self {
            bus,
            inner: Mutex::new(RegistryInner {
                next_stream_id: 1,
                streams: HashMap::new(),
            }),
        }
    }

    /// Validate the request, allocate a stream id, install the entry,
    /// and return a receiver primed at the bus's current tail.
    pub fn register(&self, req: &SubscribeRequest) -> Result<SubscriptionHandle, OpError> {
        if req.from_cursor.is_some() || req.include_history {
            return Err(OpError::NotFound {
                what: "wal_segment",
                detail: "subscribe: historical replay (from_cursor / include_history) is not yet \
                         supported on this path. Omit both to subscribe to the live tail."
                    .into(),
            });
        }
        let filter = parse_filter(req)?;

        // Subscribe *first*, then snapshot the LSN. That ordering
        // means an event published between these two lines lands in
        // the receiver buffer (we'll see it) and may have lsn >
        // started_at_lsn (we won't miss it). The reverse ordering
        // would race the other way and could lose an event.
        let receiver = self.bus.receiver();
        let started_at_lsn = self.bus.current_lsn();

        let mut inner = self.inner.lock();
        let stream_id = inner.next_stream_id;
        inner.next_stream_id = inner
            .next_stream_id
            .checked_add(1)
            .ok_or_else(|| OpError::Overloaded("subscribe: out of stream ids".into()))?;
        inner.streams.insert(
            stream_id,
            SubEntry {
                final_lsn: AtomicU64::new(started_at_lsn),
            },
        );
        Ok(SubscriptionHandle {
            target_stream_id: stream_id,
            started_at_lsn,
            filter,
            receiver,
        })
    }

    /// Drop a subscription and return its last-delivered LSN. The
    /// matching wire response is `UnsubscribeResponse { stream_id,
    /// final_lsn }`.
    pub fn unregister(&self, stream_id: u32) -> Result<u64, OpError> {
        let mut inner = self.inner.lock();
        match inner.streams.remove(&stream_id) {
            Some(entry) => Ok(entry.final_lsn.load(Ordering::SeqCst)),
            None => Err(OpError::NotFound {
                what: "subscription",
                detail: format!("stream_id={stream_id}"),
            }),
        }
    }

    /// Advance the recorded `final_lsn` for a stream. The pump
    /// task calls this after each event it frames; the dispatcher
    /// calls it once after the first matching event. An LSN of 0 marks
    /// an event with no durable WAL position, so it is not a resume
    /// point; ignoring it prevents a resuming client from replaying
    /// the segment from the beginning.
    pub fn update_final_lsn(&self, stream_id: u32, lsn: u64) {
        if lsn == 0 {
            return;
        }
        let inner = self.inner.lock();
        if let Some(entry) = inner.streams.get(&stream_id) {
            entry.final_lsn.store(lsn, Ordering::SeqCst);
        }
    }

    /// Number of active streams.
    pub fn active_count(&self) -> usize {
        self.inner.lock().streams.len()
    }

    /// Inspect a stream's recorded `final_lsn` (used by tests).
    pub fn final_lsn(&self, stream_id: u32) -> Option<u64> {
        self.inner
            .lock()
            .streams
            .get(&stream_id)
            .map(|e| e.final_lsn.load(Ordering::SeqCst))
    }
}

// ---------------------------------------------------------------------------
// Dispatcher handlers.
// ---------------------------------------------------------------------------

/// — one-shot dispatcher contract.
///
/// 1. Register a live subscription. The registry refuses `from_cursor` and
///    `include_history`.
/// 2. Poll the receiver with a bounded window (default 5 s;
///    configured per-context via
///    [`OpsContext::with_subscribe_poll_window`]) for the first event
///    that matches the filter.
/// 3. On match → update `final_lsn`, return the wire event.
///    On `Lagged` → return `Overloaded`.
///    On timeout → return `Overloaded` ("retry / use the streaming
///    path").
///
/// The deadline race uses `glommio::timer::sleep` because this
/// function runs entirely inside the per-shard Glommio executor.
/// Using `tokio::time` here panicked at the first SUBSCRIBE_REQ in
/// production. The non-Linux stub returns `NotYetImplemented` —
/// Brain is Linux-only at runtime.
#[cfg(target_os = "linux")]
pub async fn handle_subscribe(
    req: SubscribeRequest,
    ctx: &OpsContext,
) -> Result<SubscriptionEvent, OpError> {
    use std::time::Instant;

    use futures_lite::FutureExt;

    let handle = ctx.subscriptions.register(&req)?;
    let stream_id = handle.target_stream_id;
    let filter = handle.filter.clone();
    let mut receiver = handle.receiver;

    let deadline = Instant::now() + ctx.subscribe_poll_window;

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(OpError::Overloaded(
                "subscribe: no matching event within poll window — \
                 long-lived streaming is not available"
                    .into(),
            ));
        }
        // Race recv against the remaining-deadline timer. `Some` =
        // event arrived; `None` = timer fired first.
        let recv_arm = async { Some(receiver.recv().await) };
        let timer_arm = async {
            glommio::timer::sleep(remaining).await;
            None
        };
        match recv_arm.or(timer_arm).await {
            Some(Ok(env)) => {
                if filter.matches(&env) {
                    ctx.subscriptions.update_final_lsn(stream_id, env.lsn);
                    return Ok(env.to_wire());
                }
                // Non-matching event — keep waiting.
                continue;
            }
            Some(Err(broadcast::error::RecvError::Lagged(_))) => {
                // Backpressure. `final_lsn` stays frozen at the
                // started_at_lsn; the registry entry survives so the
                // client can UNSUBSCRIBE and observe the freeze.
                return Err(OpError::Overloaded(
                    "subscribe: subscriber lagged — a long-lived stream that \
                     tolerates lag without dropping the subscription is not available"
                        .into(),
                ));
            }
            Some(Err(broadcast::error::RecvError::Closed)) => {
                return Err(OpError::Internal("subscribe: event bus closed".into()));
            }
            None => {
                return Err(OpError::Overloaded(
                    "subscribe: no matching event within poll window — \
                     long-lived streaming is not available"
                        .into(),
                ));
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub async fn handle_subscribe(
    _req: SubscribeRequest,
    _ctx: &OpsContext,
) -> Result<SubscriptionEvent, OpError> {
    Err(OpError::NotYetImplemented(
        "subscribe requires Linux (Glommio timer)",
    ))
}

/// Drop a one-shot business feed registration.
pub async fn handle_unsubscribe(
    req: UnsubscribeRequest,
    ctx: &OpsContext,
) -> Result<UnsubscribeResponse, OpError> {
    ctx.subscriptions.unregister(req.target_stream_id)?;
    Ok(UnsubscribeResponse {
        target_stream_id: req.target_stream_id,
        final_cursor: None,
    })
}

// ---------------------------------------------------------------------------
// Stage-completed change feed derived from commit records.
// ---------------------------------------------------------------------------

/// The commit a settled stage belongs to. Records naming the same commit
/// settle the same stages, so the feed delivers each of them once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum StageCommit {
    /// A link batch of one space generation; a repeat of the batch id carries
    /// the same body.
    Link {
        identity: SpaceIdentity,
        batch: [u8; 16],
    },
    /// The extraction of one memory, placed at the write it derives from.
    Extraction {
        identity: SpaceIdentity,
        origin: u64,
    },
}

/// One background stage a commit record settles for one memory.
///
/// Its outcome and payload are what the record states in plaintext:
/// - a link stage carries the edges the record settles for its source, which
///   apply may write fewer of when an endpoint went stale or a degree cap
///   holds;
/// - an extractor stage carries no payload, since its counts are sealed with
///   the derivation body and measured by apply. A recorded assertion set
///   reports `Ok`, a terminal settlement `Failed`.
#[derive(Clone, Debug, PartialEq)]
pub struct CommittedStage {
    commit: StageCommit,
    memory_id: MemoryId,
    kind: StageKind,
    outcome: StageOutcome,
    payload: Option<StagePayload>,
}

impl CommittedStage {
    pub fn space(&self) -> brain_core::SpaceId {
        match self.commit {
            StageCommit::Link { identity, .. } | StageCommit::Extraction { identity, .. } => {
                identity.space()
            }
        }
    }

    pub fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    pub fn kind(&self) -> StageKind {
        self.kind
    }

    pub fn outcome(&self) -> StageOutcome {
        self.outcome
    }

    pub fn payload(&self) -> Option<&StagePayload> {
        self.payload.as_ref()
    }

    /// The `StageCompleted` event of this stage, positioned at the LSN of the
    /// record that commits it.
    #[must_use]
    pub fn envelope(&self, lsn: u64, timestamp_unix_nanos: u64) -> EventEnvelope {
        EventEnvelope {
            lsn,
            event_type: EventType::StageCompleted,
            memory_id: self.memory_id,
            session_id: SessionId::default(),
            kind: MemoryKind::Episodic,
            salience: 0.0,
            timestamp_unix_nanos,
            text: None,
            graph_payload: None,
            edge_payload: None,
            stage_kind: Some(self.kind),
            stage_outcome: Some(self.outcome),
            stage_payload: self.payload.clone(),
            space_id: self.space(),
            vector: None,
        }
    }

    fn key(&self) -> (StageCommit, MemoryId, StageKind) {
        (self.commit, self.memory_id, self.kind)
    }
}

/// The wire outcome of a link stage that settles `edges` edges: `Failed` only
/// for a space too large to index, `Ok` when it settles an edge, `Empty`
/// otherwise.
#[must_use]
pub fn link_stage_outcome(outcome: LinkStageOutcome, edges: u32) -> StageOutcome {
    match outcome {
        LinkStageOutcome::Failed(LinkFailure::SpaceTooLarge) => StageOutcome::Failed,
        _ if edges > 0 => StageOutcome::Ok,
        _ => StageOutcome::Empty,
    }
}

/// A commit record the stage feed cannot read.
#[derive(Debug, thiserror::Error)]
pub enum StageFeedError {
    #[error("space link record at LSN {lsn}: {source}")]
    Link {
        lsn: u64,
        #[source]
        source: SpaceLinkPayloadError,
    },
    #[error("space link body at LSN {lsn}: {source}")]
    LinkBody {
        lsn: u64,
        #[source]
        source: SpaceLinkInvalid,
    },
    #[error("space derivation record at LSN {lsn}: {source}")]
    Derivation {
        lsn: u64,
        #[source]
        source: SpaceDerivationPayloadError,
    },
}

/// The stages `record` commits, in record order: per link source its
/// similarity stage then its temporal stage, per extraction entry its
/// extractor stage. Every other record kind, and an authored-graph entry,
/// commits none.
pub fn committed_stages(record: &WalRecord) -> Result<Vec<CommittedStage>, StageFeedError> {
    let lsn = record.lsn.raw();
    match record.kind {
        WalRecordKind::SpaceLink => {
            let payload = SpaceLinkPayload::from_wal_record(record)
                .map_err(|source| StageFeedError::Link { lsn, source })?;
            let batch = SpaceLinkBatch::decode(
                payload.identity(),
                payload.local_namespace(),
                payload.batch(),
                payload.derived_at_unix_nanos(),
                payload.body(),
            )
            .map_err(|source| StageFeedError::LinkBody { lsn, source })?;
            let commit = StageCommit::Link {
                identity: payload.identity(),
                batch: payload.batch(),
            };
            let mut stages = Vec::with_capacity(batch.sources().len() * 2);
            for source in batch.sources() {
                let similar = u32::try_from(source.similar().len())
                    .expect("a source names at most MAX_SIMILAR_PER_SOURCE peers");
                let followed = u32::from(source.followed().is_some());
                stages.push(CommittedStage {
                    commit,
                    memory_id: source.source(),
                    kind: StageKind::AutoEdge,
                    outcome: link_stage_outcome(source.auto(), similar),
                    payload: Some(StagePayload::AutoEdge(StageAutoEdgePayload {
                        edges_written: similar,
                    })),
                });
                stages.push(CommittedStage {
                    commit,
                    memory_id: source.source(),
                    kind: StageKind::TemporalEdge,
                    outcome: link_stage_outcome(source.temporal(), followed),
                    payload: Some(StagePayload::TemporalEdge(StageTemporalEdgePayload {
                        edges_written: followed,
                    })),
                });
            }
            Ok(stages)
        }
        WalRecordKind::SpaceDerivation => {
            let payload = SpaceDerivationPayload::from_wal_record(record)
                .map_err(|source| StageFeedError::Derivation { lsn, source })?;
            let identity = payload.identity();
            Ok(payload
                .entries()
                .iter()
                .filter_map(|entry| {
                    let (memory_id, settlement) = entry.extraction()?;
                    Some(CommittedStage {
                        commit: StageCommit::Extraction {
                            identity,
                            origin: entry.stamp().origin().lsn(),
                        },
                        memory_id,
                        kind: StageKind::Extractor,
                        outcome: match settlement {
                            ExtractionSettlement::Asserted => StageOutcome::Ok,
                            ExtractionSettlement::Terminal => StageOutcome::Failed,
                        },
                        payload: None,
                    })
                })
                .collect())
        }
        _ => Ok(Vec::new()),
    }
}

/// Replays the stage-completed change feed from commit records read in LSN
/// order after a resume position.
///
/// - Each committed stage is delivered once, at the LSN of the first record
///   that commits it; a later record repeating the same commit delivers
///   nothing.
/// - The events of one record share its LSN and keep record order, so a
///   resume position is a whole record.
/// - A record at or below the position was already delivered: it adds no
///   event, but its stages count as delivered, so a repeat of its commit above
///   the position stays silent. A reader therefore feeds the WAL from its
///   retained start.
///
/// Holds one key per stage of the records it reads, so its memory is bounded
/// by the WAL range it reads.
#[derive(Debug, Default)]
pub struct StageFeedReplay {
    position: u64,
    delivered: HashSet<(StageCommit, MemoryId, StageKind)>,
}

impl StageFeedReplay {
    /// A replay that delivers the stages committed above `position`.
    #[must_use]
    pub fn after(position: u64) -> Self {
        Self {
            position,
            delivered: HashSet::new(),
        }
    }

    /// The LSN of the last record consumed: the position to resume from.
    pub fn position(&self) -> u64 {
        self.position
    }

    /// The events `record` adds to the feed. A record that cannot be read
    /// leaves the replay as it was.
    pub fn replay(&mut self, record: &WalRecord) -> Result<Vec<EventEnvelope>, StageFeedError> {
        let lsn = record.lsn.raw();
        let stages = committed_stages(record)?;
        if lsn <= self.position {
            self.delivered
                .extend(stages.iter().map(CommittedStage::key));
            return Ok(Vec::new());
        }
        self.position = lsn;
        Ok(stages
            .into_iter()
            .filter(|stage| self.delivered.insert(stage.key()))
            .map(|stage| stage.envelope(lsn, record.timestamp_ns))
            .collect())
    }
}

// ---------------------------------------------------------------------------
// Send/Sync guards.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod similarity_tests {
    use super::*;
    use brain_protocol::envelope::request::SubscribeRequest;
    use brain_protocol::ops::subscribe::{SimilarityFilter, SubscriptionFilter};

    fn envelope_with_vector(vector: Option<[f32; VECTOR_DIM]>) -> EventEnvelope {
        EventEnvelope {
            lsn: 1,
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
            space_id: brain_core::SpaceId::default(),
            vector: vector.map(Arc::new),
        }
    }

    fn unit(index: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0_f32; VECTOR_DIM];
        v[index] = 1.0;
        v
    }

    fn filter_with_similarity(reference: [f32; VECTOR_DIM], threshold: f32) -> ParsedFilter {
        let mut f = ParsedFilter::default();
        f.set_similarity_reference(reference, threshold);
        f
    }

    #[test]
    fn matches_when_cosine_at_or_above_threshold() {
        let filter = filter_with_similarity(unit(0), 0.9);
        // Identical vector → cosine 1.0 ≥ 0.9.
        assert!(filter.matches(&envelope_with_vector(Some(unit(0)))));
    }

    #[test]
    fn drops_when_cosine_below_threshold() {
        let filter = filter_with_similarity(unit(0), 0.5);
        // Orthogonal vector → cosine 0.0 < 0.5.
        assert!(!filter.matches(&envelope_with_vector(Some(unit(1)))));
    }

    #[test]
    fn drops_vector_less_events() {
        let filter = filter_with_similarity(unit(0), -1.0);
        // Even at the most permissive threshold, a vector-less event
        // never satisfies a similarity subscription.
        assert!(!filter.matches(&envelope_with_vector(None)));
    }

    fn request_with_threshold(threshold: f32) -> SubscribeRequest {
        SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: None,
                kinds: None,
                similar_to: Some(SimilarityFilter {
                    reference_memory_id: MemoryId::from(1u128).into(),
                    threshold,
                }),
                spaces: None,
                memory_ids: None,
            },
            include_history: false,
            from_cursor: None,
            max_inflight: 0,
            act_as: None,
        }
    }

    #[test]
    fn parse_filter_rejects_nan_threshold() {
        let err = parse_filter(&request_with_threshold(f32::NAN));
        assert!(matches!(err, Err(OpError::InvalidRequest(_))));
    }

    #[test]
    fn parse_filter_rejects_out_of_range_threshold() {
        assert!(matches!(
            parse_filter(&request_with_threshold(1.5)),
            Err(OpError::InvalidRequest(_))
        ));
        assert!(matches!(
            parse_filter(&request_with_threshold(-2.0)),
            Err(OpError::InvalidRequest(_))
        ));
    }

    #[test]
    fn parse_filter_accepts_valid_threshold_but_leaves_reference_unresolved() {
        let parsed = parse_filter(&request_with_threshold(0.5)).expect("valid threshold");
        // The vector is resolved shard-side, so parse_filter alone
        // leaves the gate inert.
        assert!(parsed.similar_to.is_none());
    }
}

#[cfg(test)]
mod registry_tests {
    use super::*;
    use brain_protocol::envelope::request::SubscribeRequest;
    use brain_protocol::ops::subscribe::SubscriptionFilter;

    fn tail_request() -> SubscribeRequest {
        SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: None,
                kinds: None,
                similar_to: None,
                spaces: None,
                memory_ids: None,
            },
            include_history: false,
            from_cursor: None,
            max_inflight: 0,
            act_as: None,
        }
    }

    #[test]
    fn zero_lsn_does_not_move_the_resume_point() {
        let registry = SubscriptionRegistry::new(Arc::new(EventBus::default()));
        let handle = registry.register(&tail_request()).expect("register");
        let stream_id = handle.target_stream_id;

        registry.update_final_lsn(stream_id, 42);
        assert_eq!(registry.final_lsn(stream_id), Some(42));

        // An event with no durable WAL position is still delivered, but
        // it is not a position a client can resume from.
        registry.update_final_lsn(stream_id, 0);
        assert_eq!(registry.final_lsn(stream_id), Some(42));

        assert_eq!(registry.unregister(stream_id).expect("unregister"), 42);
    }
}

#[cfg(test)]
mod session_filter_tests {
    use super::*;
    use brain_protocol::ops::subscribe::{StatementCreatedEvent, SubscriptionFilter};

    fn envelope(event_type: EventType, session: u64, graph: bool) -> EventEnvelope {
        EventEnvelope {
            lsn: 1,
            event_type,
            memory_id: MemoryId::from(1u128),
            session_id: SessionId(session),
            kind: MemoryKind::Episodic,
            salience: 0.5,
            timestamp_unix_nanos: 0,
            text: None,
            graph_payload: graph.then(|| {
                brain_protocol::GraphEventPayload::StatementCreated(StatementCreatedEvent {
                    statement_id: [1u8; 16],
                    kind: 1,
                    subject: [2u8; 16],
                    predicate: "brain:has_role".into(),
                    confidence: 0.9,
                    polarity: brain_core::nodes::Polarity::Positive,
                })
            }),
            edge_payload: None,
            stage_kind: None,
            stage_outcome: None,
            stage_payload: None,
            space_id: brain_core::SpaceId::default(),
            vector: None,
        }
    }

    fn filter_for(sessions: &[u64]) -> ParsedFilter {
        let req = SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: Some(sessions.to_vec()),
                kinds: None,
                similar_to: None,
                spaces: None,
                memory_ids: None,
            },
            include_history: false,
            from_cursor: None,
            max_inflight: 0,
            act_as: None,
        };
        parse_filter(&req).expect("valid filter")
    }

    #[test]
    fn default_session_encode_stays_out_of_another_session() {
        let filter = filter_for(&[7]);
        assert!(!filter.matches(&envelope(EventType::Encoded, 0, false)));
    }

    #[test]
    fn default_session_encode_reaches_the_default_session() {
        let filter = filter_for(&[0]);
        assert!(filter.matches(&envelope(EventType::Encoded, 0, false)));
    }

    #[test]
    fn named_session_encode_reaches_only_its_own_session() {
        assert!(filter_for(&[5]).matches(&envelope(EventType::Encoded, 5, false)));
        assert!(!filter_for(&[7]).matches(&envelope(EventType::Encoded, 5, false)));
    }

    #[test]
    fn typed_graph_event_reaches_a_session_scoped_subscriber() {
        let filter = filter_for(&[7]);
        assert!(filter.matches(&envelope(EventType::StatementCreated, 0, true)));
    }

    #[test]
    fn relation_edge_event_in_another_session_is_excluded() {
        let filter = filter_for(&[7]);
        assert!(!filter.matches(&envelope(EventType::EdgeAdded, 9, false)));
    }
}

#[cfg(test)]
mod stage_feed_fixture {
    use brain_core::derivation_order::{DerivationStamp, OriginKey};
    use brain_core::{MemoryId, NamespaceId, SpaceId};
    use brain_metadata::{FollowedLink, LinkFailure, LinkStageOutcome, SimilarLink, SourceLinks};
    use brain_storage::wal::payload::{
        SpaceDerivationBody, SpaceDerivationEntry, SpaceDerivationOrigin, SpaceDerivationPayload,
        SpaceLinkPayload,
    };
    use brain_storage::wal::{Lsn, WalRecord};
    use brain_storage::{NamespaceUuid, SpaceIdentity};

    use super::SpaceLinkBatch;

    const NAMESPACE: u32 = 7;

    pub fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([2; 16]),
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap()
    }

    pub fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(NAMESPACE, slot, 1)
    }

    /// One source of a link batch: its similarity peers, whether it follows a
    /// predecessor, and whether its space was too large to index.
    #[derive(Clone, Copy, Debug)]
    pub struct LinkSource {
        pub slot: u64,
        pub peers: u64,
        pub followed: bool,
        pub too_large: bool,
    }

    pub fn link_record(batch: u8, sources: &[LinkSource]) -> WalRecord {
        let identity = identity();
        let namespace = NamespaceId::from(NAMESPACE);
        let sources = sources
            .iter()
            .map(|s| {
                let similar: Vec<_> = (0..s.peers)
                    .map(|k| SimilarLink::new(memory(1_000_000 + s.slot * 16 + k), 0.5).unwrap())
                    .collect();
                let auto = match (s.too_large, similar.is_empty()) {
                    (true, _) => LinkStageOutcome::Failed(LinkFailure::SpaceTooLarge),
                    (false, true) => LinkStageOutcome::Empty,
                    (false, false) => LinkStageOutcome::Linked,
                };
                let followed = s
                    .followed
                    .then(|| FollowedLink::new(memory(2_000_000 + s.slot), 0.5).unwrap());
                let temporal = if followed.is_some() {
                    LinkStageOutcome::Linked
                } else {
                    LinkStageOutcome::Empty
                };
                let similar = if s.too_large { Vec::new() } else { similar };
                SourceLinks::new(memory(s.slot), auto, similar, temporal, followed).unwrap()
            })
            .collect();
        let at = 1_000 + u64::from(batch);
        let body = SpaceLinkBatch::new(identity, namespace, [batch; 16], at, sources)
            .unwrap()
            .encode_body();
        SpaceLinkPayload::new(identity, namespace, [batch; 16], at, body)
            .unwrap()
            .wal_record()
    }

    /// One extraction entry: the memory's slot, and whether it recorded an
    /// assertion set (`true`) or a terminal settlement.
    pub fn derivation_record(entries: &[(u64, bool)], authored: bool) -> WalRecord {
        let mut built: Vec<_> = entries
            .iter()
            .map(|&(slot, asserted)| {
                let seal = vec![0xA5; 8];
                SpaceDerivationEntry::new(
                    SpaceDerivationOrigin::Extraction {
                        memory_id: memory(slot),
                    },
                    DerivationStamp::new(OriginKey::new(slot).unwrap(), 2_000 + slot).unwrap(),
                    None,
                    if asserted {
                        SpaceDerivationBody::AssertionSet(seal)
                    } else {
                        SpaceDerivationBody::TerminalSettlement(seal)
                    },
                )
                .unwrap()
            })
            .collect();
        if authored {
            built.push(
                SpaceDerivationEntry::new(
                    SpaceDerivationOrigin::Request {
                        request_id: brain_core::RequestId::from([9; 16]),
                        request_hash: [5; 32],
                    },
                    DerivationStamp::new(OriginKey::new(1).unwrap(), 3_000).unwrap(),
                    None,
                    SpaceDerivationBody::AuthoredGraph(vec![0x5A; 8]),
                )
                .unwrap(),
            );
        }
        SpaceDerivationPayload::new(identity(), NamespaceId::from(NAMESPACE), built)
            .unwrap()
            .wal_record()
    }

    pub fn at(mut record: WalRecord, lsn: u64) -> WalRecord {
        record.lsn = Lsn(lsn);
        record
    }
}

/// Every stage a commit record settles reaches the feed once, at the LSN of the
/// first record that commits it, in LSN order; a repeated commit and a record
/// at or below the resume position deliver nothing.
#[cfg(test)]
#[test]
fn stage_completed_replays_once_per_committed_stage_in_lsn_order() {
    use stage_feed_fixture::{at, derivation_record, link_record, memory, LinkSource};

    let link = link_record(
        4,
        &[
            LinkSource {
                slot: 10,
                peers: 2,
                followed: true,
                too_large: false,
            },
            LinkSource {
                slot: 11,
                peers: 0,
                followed: false,
                too_large: true,
            },
        ],
    );
    let log = vec![
        at(link.clone(), 3),
        at(derivation_record(&[(20, true), (21, false)], true), 5),
        at(link, 7),
    ];
    let replay_from = |position: u64| {
        let mut replay = StageFeedReplay::after(position);
        let mut events = Vec::new();
        for record in &log {
            events.extend(replay.replay(record).unwrap());
        }
        (events, replay.position())
    };

    let (events, position) = replay_from(0);
    assert_eq!(position, 7);
    let seen: Vec<_> = events
        .iter()
        .map(|e| {
            (
                e.lsn,
                e.memory_id,
                e.stage_kind.unwrap(),
                e.stage_outcome.unwrap(),
            )
        })
        .collect();
    assert_eq!(
        seen,
        vec![
            (3, memory(10), StageKind::AutoEdge, StageOutcome::Ok),
            (3, memory(10), StageKind::TemporalEdge, StageOutcome::Ok),
            (3, memory(11), StageKind::AutoEdge, StageOutcome::Failed),
            (3, memory(11), StageKind::TemporalEdge, StageOutcome::Empty),
            (5, memory(20), StageKind::Extractor, StageOutcome::Ok),
            (5, memory(21), StageKind::Extractor, StageOutcome::Failed),
        ]
    );
    assert!(events
        .iter()
        .all(|e| e.event_type == EventType::StageCompleted
            && e.space_id == stage_feed_fixture::identity().space()));
    assert_eq!(
        events[0].stage_payload,
        Some(StagePayload::AutoEdge(StageAutoEdgePayload {
            edges_written: 2
        }))
    );
    assert_eq!(
        events[1].stage_payload,
        Some(StagePayload::TemporalEdge(StageTemporalEdgePayload {
            edges_written: 1
        }))
    );
    assert_eq!(events[4].stage_payload, None);

    let (resumed, _) = replay_from(3);
    assert_eq!(
        resumed
            .iter()
            .map(|e| (e.lsn, e.memory_id))
            .collect::<Vec<_>>(),
        vec![(5, memory(20)), (5, memory(21))]
    );
}

#[cfg(test)]
mod stage_feed_crash_model {
    use proptest::prelude::*;

    use super::stage_feed_fixture::{at, derivation_record, link_record, memory, LinkSource};
    use super::{StageFeedReplay, StageKind, StageOutcome};
    use brain_core::MemoryId;
    use brain_storage::wal::WalRecord;

    /// A commit a writer may append, repeat after a crash, or lose.
    #[derive(Clone, Debug)]
    pub enum Commit {
        Link(Vec<LinkSource>),
        Extraction(Vec<bool>),
    }

    #[derive(Clone, Copy, Debug)]
    pub enum Step {
        /// Append commit `n` (modulo the commit count) to the WAL tail.
        Append(usize),
        /// Make the WAL tail durable.
        Flush,
        /// Lose the tail that is not durable; the WAL resumes after the
        /// durable end.
        Crash,
    }

    fn slot(commit: usize, item: usize) -> u64 {
        (commit * 64 + item + 1) as u64
    }

    pub fn record(commit: usize, spec: &Commit) -> WalRecord {
        match spec {
            Commit::Link(sources) => {
                let sources: Vec<_> = sources
                    .iter()
                    .enumerate()
                    .map(|(i, s)| LinkSource {
                        slot: slot(commit, i),
                        ..*s
                    })
                    .collect();
                link_record(u8::try_from(commit + 1).unwrap(), &sources)
            }
            Commit::Extraction(entries) => {
                let entries: Vec<_> = entries
                    .iter()
                    .enumerate()
                    .map(|(i, &asserted)| (slot(commit, i), asserted))
                    .collect();
                derivation_record(&entries, false)
            }
        }
    }

    /// The stages a commit settles, stated from the commit itself.
    pub fn stages(commit: usize, spec: &Commit) -> Vec<(MemoryId, StageKind, StageOutcome)> {
        match spec {
            Commit::Link(sources) => sources
                .iter()
                .enumerate()
                .flat_map(|(i, s)| {
                    let source = memory(slot(commit, i));
                    let auto = if s.too_large {
                        StageOutcome::Failed
                    } else if s.peers > 0 {
                        StageOutcome::Ok
                    } else {
                        StageOutcome::Empty
                    };
                    let temporal = if s.followed {
                        StageOutcome::Ok
                    } else {
                        StageOutcome::Empty
                    };
                    [
                        (source, StageKind::AutoEdge, auto),
                        (source, StageKind::TemporalEdge, temporal),
                    ]
                })
                .collect(),
            Commit::Extraction(entries) => entries
                .iter()
                .enumerate()
                .map(|(i, &asserted)| {
                    let outcome = if asserted {
                        StageOutcome::Ok
                    } else {
                        StageOutcome::Failed
                    };
                    (memory(slot(commit, i)), StageKind::Extractor, outcome)
                })
                .collect(),
        }
    }

    fn arb_commit() -> impl Strategy<Value = Commit> {
        prop_oneof![
            proptest::collection::vec(
                (0u64..4, any::<bool>(), any::<bool>()).prop_map(|(peers, followed, too_large)| {
                    LinkSource {
                        slot: 0,
                        peers,
                        followed,
                        too_large,
                    }
                }),
                1..4,
            )
            .prop_map(Commit::Link),
            proptest::collection::vec(any::<bool>(), 1..4).prop_map(Commit::Extraction),
        ]
    }

    fn arb_step() -> impl Strategy<Value = Step> {
        prop_oneof![
            3 => any::<usize>().prop_map(Step::Append),
            2 => Just(Step::Flush),
            1 => Just(Step::Crash),
        ]
    }

    /// The durable WAL a schedule leaves, each record with the commit it
    /// carries. The tail still buffered at the end is lost to a final crash.
    fn durable_log(commits: &[Commit], schedule: &[Step]) -> Vec<(usize, WalRecord)> {
        let mut durable: Vec<(usize, WalRecord)> = Vec::new();
        let mut tail: Vec<(usize, WalRecord)> = Vec::new();
        let mut next_lsn = 1;
        for step in schedule {
            match *step {
                Step::Append(n) => {
                    let commit = n % commits.len();
                    tail.push((commit, at(record(commit, &commits[commit]), next_lsn)));
                    next_lsn += 1;
                }
                Step::Flush => durable.append(&mut tail),
                Step::Crash => {
                    tail.clear();
                    next_lsn = durable.last().map_or(1, |(_, r)| r.lsn.raw() + 1);
                }
            }
        }
        durable
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 256, .. ProptestConfig::default() })]

        /// Over any interleaving of appends, flushes, crashes and repeated
        /// commits, replaying the durable WAL delivers each committed stage
        /// exactly once, at its commit's first durable LSN, in LSN order, and
        /// nothing for a commit whose every record was lost. A replay resumed
        /// after any durable record delivers exactly the stages committed
        /// above it.
        #[test]
        fn stage_completed_feed_survives_crash_interleavings(
            commits in proptest::collection::vec(arb_commit(), 1..6),
            schedule in proptest::collection::vec(arb_step(), 1..32),
            resume_at in any::<prop::sample::Index>(),
        ) {
            let log = durable_log(&commits, &schedule);

            let mut expected = Vec::new();
            let mut first_seen = std::collections::HashSet::new();
            for (commit, record) in &log {
                if first_seen.insert(*commit) {
                    for (memory_id, kind, outcome) in stages(*commit, &commits[*commit]) {
                        expected.push((record.lsn.raw(), memory_id, kind, outcome));
                    }
                }
            }

            let mut replay = StageFeedReplay::after(0);
            let mut delivered = Vec::new();
            for (_, record) in &log {
                for event in replay.replay(record).unwrap() {
                    delivered.push((
                        event.lsn,
                        event.memory_id,
                        event.stage_kind.unwrap(),
                        event.stage_outcome.unwrap(),
                    ));
                }
            }

            prop_assert!(delivered.windows(2).all(|w| w[0].0 <= w[1].0));
            let resume = log.get(resume_at.index(log.len().max(1))).map_or(0, |(_, r)| r.lsn.raw());
            let mut resumed = StageFeedReplay::after(resume);
            let mut after_resume = Vec::new();
            for (_, record) in &log {
                for event in resumed.replay(record).unwrap() {
                    after_resume.push((
                        event.lsn,
                        event.memory_id,
                        event.stage_kind.unwrap(),
                        event.stage_outcome.unwrap(),
                    ));
                }
            }
            let expected_after: Vec<_> =
                expected.iter().filter(|e| e.0 > resume).cloned().collect();
            prop_assert_eq!(after_resume, expected_after);
            let committed: std::collections::HashSet<MemoryId> = first_seen
                .iter()
                .flat_map(|&c| stages(c, &commits[c]).into_iter().map(|(m, _, _)| m))
                .collect();
            prop_assert!(delivered.iter().all(|(_, m, _, _)| committed.contains(m)));
            prop_assert_eq!(delivered, expected);
        }
    }
}
