//! Frame dispatcher — Tokio↔Glommio boundary.
//!
//! Owns:
//!
//! - The per-connection state machine (HELLO → WELCOME → AUTH → AUTH_OK
//!   → Established → Closing).
//! - Connection-management handlers (HELLO, AUTH, PING, CLIENT_PONG, BYE).
//! - Op routing: the request's NAMESPACE picks the shard — a namespace
//!   lives on exactly one shard (architecture §3a);
//!   `ShardHandle::dispatch_op` runs `brain_ops::dispatch` on the
//!   target shard's Glommio executor.
//! - Wire-error mapping: `OpError` → `ErrorResponse`.
//!
//! The I/O loops (reader / writer split, idle timer, shutdown handling)
//! live in [`crate::connection`]. The receive loop awaits live authorization
//! before handing a frame to the synchronous dispatcher. It awaits pending
//! AUTH credential resolution before reading the next frame.

#![cfg(target_os = "linux")]

use brain_protocol::envelope::{
    carries_envelope, RequestEnvelope, ResponseEnvelope, ServerRequestId,
};
use brain_protocol::receipt::{Receipt, ReceiptOutcome};
use brain_telemetry::StageClock;

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::watch;
use tracing::Instrument as _;

use brain_core::SpaceId;
use brain_metadata::api_keys::bits;
use brain_ops::error::OpError;
use brain_ops::writer::submit::WriterFaultDiagnostic;
use brain_planner::{ExecError, PlanError};
use brain_protocol::connection::handshake::{
    AuthOkPayload, AuthPayload, HelloPayload, ServerCapabilities, WelcomePayload,
};
use brain_protocol::error::ErrorCode;

use crate::auth::{
    act_as_grant_violation, act_as_namespace_violation, act_as_space_violation,
    derive_scope_from_handshake, hex32, AuthError, AuthStore, RequestScope,
};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::envelope::request::{RecallScopeWire, RequestBody};
use brain_protocol::envelope::response::{
    ErrorCategoryWire, ErrorCodeWire, ErrorDetails, ErrorResponse, PongResponse, ResponseBody,
    ServerPingResponse,
};
use brain_protocol::{Frame, ProtocolError, MAX_PAYLOAD_BYTES};

use crate::routing::RoutingTable;
use crate::shard::{DispatchError, ShardHandle};

// ---------------------------------------------------------------------------
// Conn state
// ---------------------------------------------------------------------------

/// Connection lifecycle phase.
#[derive(Clone)]
pub enum ConnPhase {
    AwaitingHello,
    AwaitingAuth,
    Established {
        bound_shard: u16,
        /// Resolved scope for this connection, derived entirely from the
        /// presented API key. The authoritative record of who the caller is:
        /// the space id and permissions are read from here rather than
        /// duplicated alongside it.
        scope: RequestScope,
        live_revocation: LiveRevocation,
    },
}

/// Mutable per-connection state. Lives on the receiver-loop stack.
pub struct ConnState {
    operation_connection: Option<u64>,
    operation_sequence: u32,
    pub phase: ConnPhase,
    pub connection_id: [u8; 16],
    /// Set once this connection dispatches a `TXN_BEGIN`. Gates the
    /// disconnect-time orphan-txn sweep: a connection that never opened a
    /// transaction has nothing to abort, so it skips the per-shard sweep
    /// entirely (the common case — most connections never open a txn).
    /// Conservatively latched on dispatch (not on shard-side success): if
    /// a `TXN_BEGIN` was sent we sweep, so a txn that did open is never
    /// missed even if its response never made it back.
    pub opened_txn: bool,
    /// Per-connection shard affinity for transactions opened by TXN_BEGIN.
    /// TXN_COMMIT and TXN_ABORT use the recorded shard when present. Without
    /// a route, they use the namespace named by `act_as` or the bound shard
    /// when no selector is supplied.
    pub txn_shards: TxnShardRouter,
    /// Whether this connection's transport protects its contents (TLS, mTLS,
    /// or a loopback peer). Set once at accept and never changed.
    pub transport_confidential: bool,
}

impl ConnState {
    pub fn new(transport_confidential: bool) -> Self {
        Self {
            operation_connection: None,
            operation_sequence: 0,
            phase: ConnPhase::AwaitingHello,
            connection_id: [0u8; 16],
            opened_txn: false,
            txn_shards: TxnShardRouter::new(),
            transport_confidential,
        }
    }

    #[cfg(test)]
    fn live_revocation(&self) -> &LiveRevocation {
        match &self.phase {
            ConnPhase::Established {
                live_revocation, ..
            } => live_revocation,
            _ => panic!("expected an established connection"),
        }
    }

    fn next_refusal_id(&mut self, topology: &Topology) -> ServerRequestId {
        let connection = *self.operation_connection.get_or_insert_with(|| {
            topology
                .connection_sequence
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        });
        self.operation_sequence = self
            .operation_sequence
            .checked_add(1)
            .expect("connection operation sequence exhausted");
        topology
            .boot_nonce
            .refused(connection, self.operation_sequence)
    }
}

/// Bound on the terminated-txn retry window kept per connection. Sized to
/// comfortably cover in-flight retries of recently-committed transactions
/// without letting a long-lived pooled connection accumulate a route entry
/// per transaction for its whole lifetime.
const TERMINATED_TXN_ROUTE_WINDOW: usize = 256;

/// Hard cap on the active tier — transactions begun on this connection whose
/// terminal outcome has not (yet) been confirmed. Open transactions are NOT
/// bounded by the stream cap: `TXN_BEGIN` releases its stream permit at ack
/// while the transaction stays open, so a pooled connection (notably a
/// wildcard-`may_act` gateway) can hold arbitrarily many genuinely-open txns.
/// A live route can never be evicted — dropping one would make a later
/// `TXN_COMMIT` / `TXN_ABORT` misroute to the bound shard (`TxnNotFound`,
/// losing the buffered writes). So when the active tier is full a fresh
/// `TXN_BEGIN` is instead REJECTED with `TransactionLimitExceeded`; only
/// confirmed-terminated / definitively refused routes ever leave the tier (via
/// [`TxnShardRouter::apply_outcome`]). Sized well above any realistic count of
/// concurrently-open transactions on one connection.
const ACTIVE_TXN_ROUTE_CAP: usize = 1024;

/// Completion of a BEGIN attempt or confirmation of a terminal transaction.
pub struct TxnRouteOutcome {
    pub txn_id: [u8; 16],
    pub kind: TxnRouteOutcomeKind,
}

#[derive(Clone, Copy)]
pub enum TxnRouteOutcomeKind {
    ConfirmedTerminal(u16),
    BeginSucceeded(u16),
    BeginUnconfirmed(u16),
    BeginRejected,
}

struct ActiveTxnRoute {
    shard: u16,
    latest_begin_shard: u16,
    pending_begins: usize,
    state: ActiveTxnRouteState,
}

#[derive(PartialEq, Eq)]
enum ActiveTxnRouteState {
    Optimistic,
    Unconfirmed,
    Succeeded,
    Terminated,
}

/// Per-connection `txn_id` → begin-shard routing table.
///
/// Split into two tiers so the state a pooled, long-lived connection carries
/// is bounded regardless of how many transactions it runs:
///
/// - `active`: routes for open transactions and outstanding BEGIN attempts.
///   A confirmed terminal moves its route to the retry window once outstanding
///   BEGINs for that ID settle. A BEGIN that would exceed
///   [`ACTIVE_TXN_ROUTE_CAP`] is refused.
/// - `terminated`: a bounded FIFO window of confirmed-terminated txns. Retained
///   only briefly so an idempotent retry of a delegated `TXN_COMMIT` /
///   `TXN_ABORT` still routes to the shard holding the cached replay response.
///   Oldest entries are evicted once the window is full, so this tier can never
///   grow past [`TERMINATED_TXN_ROUTE_WINDOW`].
pub struct TxnShardRouter {
    active: std::collections::HashMap<[u8; 16], ActiveTxnRoute>,
    terminated: std::collections::HashMap<[u8; 16], u16>,
    terminated_order: std::collections::VecDeque<[u8; 16]>,
}

impl TxnShardRouter {
    pub fn new() -> Self {
        Self {
            active: std::collections::HashMap::new(),
            terminated: std::collections::HashMap::new(),
            terminated_order: std::collections::VecDeque::new(),
        }
    }

    /// Record a BEGIN attempt before dispatch. Both the active tier and the
    /// number of outstanding BEGINs for any single ID are capped.
    #[must_use]
    pub fn begin(&mut self, txn_id: [u8; 16], shard: u16) -> bool {
        let at_capacity = self.active.len() >= ACTIVE_TXN_ROUTE_CAP;
        let route = match self.active.entry(txn_id) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) if !at_capacity => {
                entry.insert(ActiveTxnRoute {
                    shard,
                    latest_begin_shard: shard,
                    pending_begins: 0,
                    state: ActiveTxnRouteState::Optimistic,
                })
            }
            std::collections::hash_map::Entry::Vacant(_) => return false,
        };
        if route.pending_begins >= ACTIVE_TXN_ROUTE_CAP {
            return false;
        }
        if route.state == ActiveTxnRouteState::Optimistic {
            route.shard = shard;
        }
        route.latest_begin_shard = shard;
        route.pending_begins += 1;
        true
    }

    /// Resolve the begin-shard for a `txn_id`, checking active transactions
    /// first and then the bounded terminated-retry window.
    pub fn route(&self, txn_id: &[u8; 16]) -> Option<u16> {
        self.active
            .get(txn_id)
            .map(|route| route.shard)
            .or_else(|| self.terminated.get(txn_id).copied())
    }

    pub fn apply_outcome(&mut self, outcome: TxnRouteOutcome) {
        match outcome.kind {
            TxnRouteOutcomeKind::ConfirmedTerminal(shard) => {
                self.confirm_terminated(&outcome.txn_id, shard);
            }
            kind => self.finish_begin(&outcome.txn_id, kind),
        }
    }

    pub fn reject_begin(&mut self, txn_id: &[u8; 16]) {
        self.finish_begin(txn_id, TxnRouteOutcomeKind::BeginRejected);
    }

    fn finish_begin(&mut self, txn_id: &[u8; 16], kind: TxnRouteOutcomeKind) {
        let Some(route) = self.active.get_mut(txn_id) else {
            return;
        };
        route.pending_begins -= 1;
        match kind {
            TxnRouteOutcomeKind::BeginSucceeded(shard)
                if route.state != ActiveTxnRouteState::Terminated || route.shard != shard =>
            {
                route.shard = shard;
                route.state = ActiveTxnRouteState::Succeeded;
            }
            TxnRouteOutcomeKind::BeginUnconfirmed(shard)
                if (shard == route.latest_begin_shard && shard != route.shard)
                    || (shard == route.shard && route.state == ActiveTxnRouteState::Optimistic) =>
            {
                route.shard = shard;
                route.state = ActiveTxnRouteState::Unconfirmed;
            }
            _ => {}
        }
        self.retire_completed_route(txn_id);
    }

    fn confirm_terminated(&mut self, txn_id: &[u8; 16], shard: u16) {
        let Some(route) = self
            .active
            .get_mut(txn_id)
            .filter(|route| route.shard == shard)
        else {
            return;
        };
        route.state = ActiveTxnRouteState::Terminated;
        self.retire_completed_route(txn_id);
    }

    // Keep the active slot until its BEGIN results are accounted for, so a
    // delayed completion cannot consume an attempt on a replacement route.
    fn retire_completed_route(&mut self, txn_id: &[u8; 16]) {
        let Some(route) = self.active.get(txn_id) else {
            return;
        };
        if route.pending_begins != 0
            || matches!(
                route.state,
                ActiveTxnRouteState::Unconfirmed | ActiveTxnRouteState::Succeeded
            )
        {
            return;
        }
        let terminated_shard =
            (route.state == ActiveTxnRouteState::Terminated).then_some(route.shard);
        self.active.remove(txn_id);
        if let Some(shard) = terminated_shard {
            self.push_terminated(*txn_id, shard);
        }
    }

    fn push_terminated(&mut self, txn_id: [u8; 16], shard: u16) {
        // Re-terminating an entry already in the window (e.g. a duplicate
        // terminal that raced the active removal) refreshes the route without
        // double-counting it in the eviction order.
        if self.terminated.insert(txn_id, shard).is_none() {
            self.terminated_order.push_back(txn_id);
            while self.terminated_order.len() > TERMINATED_TXN_ROUTE_WINDOW {
                if let Some(evicted) = self.terminated_order.pop_front() {
                    self.terminated.remove(&evicted);
                }
            }
        }
    }

    /// Total routing entries currently held (active + terminated window).
    ///
    /// Only the tests need this: it is how they assert that neither tier
    /// grows without bound (`ACTIVE_TXN_ROUTE_CAP` and
    /// `TERMINATED_TXN_ROUTE_WINDOW`). Gated rather than suppressed, so the
    /// lib build is not carrying a method nothing calls.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.active.len() + self.terminated.len()
    }
}

/// Read-only handles a connection task uses: the shard pool + routing.
///
/// `routing` is wrapped in [`arc_swap::ArcSwap`] so future cluster
/// reconfiguration (admin RPC + gossip) can publish a
/// new `RoutingTable` atomically — without restarting connections.
/// Readers call `routing.load_full`
/// per request; the refcount bump is ~50 ns and invisible next to
/// the space-id hash + shard lookup.
#[derive(Clone)]
pub struct Topology {
    pub boot_nonce: crate::shard::BootNonce,
    pub connection_sequence: Arc<std::sync::atomic::AtomicU64>,
    pub shards: Arc<Vec<ShardHandle>>,
    pub routing: Arc<arc_swap::ArcSwap<RoutingTable>>,
    pub server_caps: Arc<ServerCapabilities>,
    /// Per-operation request metrics. Shared with the admin
    /// exposition path via `AdminState::request_metrics`.
    pub request_metrics: Arc<crate::metrics::request::RequestMetrics>,
    /// Scope-bound API key store. The AUTH handler resolves the
    /// presented secret here and stamps the result on `ConnPhase`.
    pub auth_store: Arc<AuthStore>,
}

// ---------------------------------------------------------------------------
// Dispatcher decision types
// ---------------------------------------------------------------------------

/// What the connection-layer loop should do with a decoded frame.
///
/// `Inline` is a synchronous response built without leaving the receiver
/// task. `OpDispatch` carries everything needed to await a shard reply
/// in a spawned sub-task. `CloseWith` emits a final frame and closes;
/// `Close` closes without sending anything.
// `Action` is an ephemeral per-frame decision returned by value from
// `dispatch_frame` and matched immediately by the connection loop. Boxing
// the largest variant to satisfy `large_enum_variant` would add a heap
// allocation on the dispatch hot path (every op) — which the perf guidance
// forbids — so we keep the variant inline and accept the size spread.
#[allow(clippy::large_enum_variant)]
pub enum Action {
    Inline(Frame),
    OpDispatch(OpDispatch),
    Authenticate(PendingAuth),
    /// Open a new SUBSCRIBE stream. The connection
    /// loop registers the subscription, spawns the per-sub task, and
    /// emits an opening empty SUBSCRIBE_EVENT frame on the same
    /// stream so the client sees the stream is open.
    Subscribe(SubscribeStart),
    /// Cancel an active subscription via UNSUBSCRIBE_REQ or
    /// CANCEL_STREAM. The connection loop pulls the matching entry
    /// out of the registry, sends the ack on the request's stream,
    /// and the per-sub task emits its own final EOS.
    CancelSubscribe(CancelSubscribe),
    CloseWith(Frame),
    Nothing,
}

pub struct OpDispatch {
    auth_store: Arc<AuthStore>,
    metadata: RequestEnvelope,
    clock: StageClock,
    refusal_id: ServerRequestId,
    counts: Arc<crate::metrics::request::RequestMetrics>,
    pub stream_id: u32,
    pub req: RequestBody,
    pub target_shard: u16,
    /// Resolved AUTH-time scope (org / user / namespace / space /
    /// permissions). Threaded into `brain_ops::dispatch` as a
    /// `RequestCaller` so handlers read scope from here instead of
    /// trusting client-supplied fields.
    pub scope: RequestScope,
    /// Wire-level session id minted at HELLO. Stamped onto the
    /// `RequestCaller` so TXN_BEGIN can link the new entry back to
    /// the originating connection — drives the connection-drop
    /// auto-abort sweep.
    pub connection_id: [u8; 16],
    /// Whether the connection this op arrived on protects its contents.
    /// Carried through to the `RequestCaller` so an op that accepts a secret
    /// can refuse a transport that would expose it.
    pub transport_confidential: bool,
    /// Effective-identity selector, present iff the request carried an
    /// `act_as` field that passed the R1/R2 authorization checks in
    /// `dispatch_frame`. When `Some`, `run_op_dispatch` builds the
    /// EFFECTIVE caller (target `(namespace, space)` under the fixed
    /// `STANDARD_SPACE` mask) instead of the principal's own caller, and
    /// records both principals on the request span. `None` = the op runs
    /// as the connection's own key-bound identity.
    pub act_as: Option<brain_protocol::ActAs>,
}

impl OpDispatch {
    pub fn is_cancellable(&self) -> bool {
        self.metadata.idempotency_key.is_none() && crate::shard::is_cancellable_read(&self.req)
    }

    pub fn ingress_refusal(&self) -> IngressRefusal {
        IngressRefusal {
            opcode: self.req.opcode().as_u16(),
            id: self.refusal_id,
        }
    }

    pub fn refuse(&self, frame: Frame) -> Frame {
        self.ingress_refusal().attach(frame, &self.counts)
    }
}

pub struct IngressRefusal {
    opcode: u16,
    id: ServerRequestId,
}

impl IngressRefusal {
    pub fn attach(
        &self,
        mut frame: Frame,
        counts: &crate::metrics::request::RequestMetrics,
    ) -> Frame {
        counts.record_ingress_refusal(self.opcode);
        attach_ingress_receipt(&mut frame, self.opcode, self.id);
        frame
    }
}

pub struct SubscribeStart {
    pub receipt_id: ServerRequestId,
    /// Stream id the SUBSCRIBE_REQ rode in on (and where SUBSCRIPTION_
    /// EVENT frames flow out).
    pub stream_id: u32,
    pub req: brain_protocol::envelope::request::SubscribeRequest,
    pub target_shard: u16,
    /// Effective space this subscription runs under (the `act_as`
    /// target when present, else the connection's key-bound space).
    /// Used to space-wall the one-time `similar_to` reference-vector
    /// lookup against the owning shard.
    pub space: SpaceId,
    pub caller: brain_ops::RequestCaller,
    pub live_revocation: LiveRevocation,
}

pub enum CancelSubscribe {
    Unsubscribe {
        receipt_id: ServerRequestId,
        request_stream_id: u32,
        req: brain_protocol::envelope::request::UnsubscribeRequest,
        bound_space: SpaceId,
    },
    CancelStream {
        request_stream_id: u32,
        req: brain_protocol::envelope::request::CancelStreamRequest,
    },
}

// ---------------------------------------------------------------------------
// Public entry — synchronous decision per frame
// ---------------------------------------------------------------------------

/// Decide what to do with `frame` given the current `state`.
/// For accepted AUTH frames, the caller awaits credential resolution
/// before the connection enters the established phase.
pub fn dispatch_frame(frame: Frame, state: &mut ConnState, topology: &Topology) -> Action {
    let op = frame.header.opcode_u16();
    let stream = frame.header.stream_id_u32();
    let mut action = dispatch_frame_inner(frame, state, topology);
    record_inline_response(&mut action, op, stream, state, topology);
    action
}

/// Checks live authorization for established operations before dispatch.
pub async fn check_request_revocation(
    frame: &Frame,
    state: &mut ConnState,
    topology: &Topology,
) -> Option<Action> {
    let ConnPhase::Established {
        live_revocation, ..
    } = &state.phase
    else {
        return None;
    };
    let Ok(opcode) = validate_frame_header(frame) else {
        return None;
    };
    if matches!(
        opcode,
        Opcode::Hello | Opcode::Auth | Opcode::Ping | Opcode::Bye | Opcode::ClientPong
    ) {
        return None;
    }
    match live_revocation.enforce_live_revocation().await {
        Ok(()) => None,
        Err(error) => {
            let stream = frame.header.stream_id_u32();
            let mut action = Action::CloseWith(error.to_error_frame(stream));
            record_inline_response(&mut action, opcode.as_u16(), stream, state, topology);
            Some(action)
        }
    }
}

fn record_inline_response(
    action: &mut Action,
    op: u16,
    stream: u32,
    state: &mut ConnState,
    topology: &Topology,
) {
    let carries = Opcode::from_u16(op).map_or(stream != 0, carries_envelope);
    if carries {
        if let Action::Inline(frame) | Action::CloseWith(frame) = action {
            if frame.header.opcode_u16() == Opcode::Error.as_u16() {
                topology.request_metrics.record_ingress_refusal(op);
            }
            let id = state.next_refusal_id(topology);
            attach_ingress_receipt(frame, op, id);
        }
    }
}

fn validate_frame_header(frame: &Frame) -> Result<Opcode, (ErrorCode, &'static str)> {
    let opcode = match Opcode::from_u16(frame.header.opcode_u16()) {
        Ok(o) => o,
        Err(_) => {
            // Unknown opcodes return BadOpcode and
            // the connection stays open (rather than closing).
            return Err((ErrorCode::BadOpcode, "unknown opcode"));
        }
    };

    // Stream-id rules:
    // - Connection-level opcodes (HELLO/AUTH/PING/PONG/BYE/…)
    //   MUST ride on stream_id = 0.
    // - Client-initiated op streams MUST be odd (and != 0).
    // - The ERROR opcode is exempt — the server can emit on
    //   either stream_id = 0 (handshake error) or the offending
    //   op's stream.
    let stream_id = frame.header.stream_id_u32();
    if opcode != Opcode::Error {
        if opcode.is_connection_level() {
            if stream_id != 0 {
                return Err((
                    ErrorCode::BadFrame,
                    "connection-level opcode requires stream_id = 0",
                ));
            }
        } else if stream_id == 0 || stream_id.is_multiple_of(2) {
            return Err((
                ErrorCode::BadFrame,
                "op streams must be non-zero and odd (client-initiated)",
            ));
        }
    }

    Ok(opcode)
}

fn dispatch_frame_inner(frame: Frame, state: &mut ConnState, topology: &Topology) -> Action {
    let clock = StageClock::start();
    let opcode = match validate_frame_header(&frame) {
        Ok(opcode) => opcode,
        Err((code, message)) => {
            return Action::Inline(error_frame(frame.header.stream_id_u32(), code, message));
        }
    };
    let stream_id = frame.header.stream_id_u32();

    // Connection-management opcodes are handled regardless of phase
    // (they're stream_id = 0 control frames).
    match opcode {
        Opcode::Hello => return on_hello(frame, state, topology),
        Opcode::Auth => return on_auth(frame, state, topology),
        Opcode::Ping => return on_ping(frame),
        Opcode::Bye => return on_bye(),
        Opcode::ClientPong => return Action::Nothing,
        _ => {}
    }

    // Everything else requires `Established`.
    let (bound_shard, scope, live_revocation) = match &state.phase {
        ConnPhase::Established {
            bound_shard,
            scope,
            live_revocation,
        } => (*bound_shard, scope.clone(), live_revocation),
        _ => {
            return Action::Inline(error_frame(
                frame.header.stream_id_u32(),
                ErrorCode::NotAuthenticated,
                "operation requires established (post-AUTH_OK) connection",
            ));
        }
    };

    // Reject opcodes we don't expect from the client (response opcodes,
    // server-pushed events).
    if !opcode.is_request() {
        return Action::Inline(error_frame(
            frame.header.stream_id_u32(),
            ErrorCode::BadOpcode,
            "client sent a response-opcode frame",
        ));
    }

    // Decode the body.
    let (metadata, payload) = if carries_envelope(opcode) {
        match RequestEnvelope::decode_prefix(&frame.payload) {
            Ok(prefix) => prefix,
            Err(error) => {
                return Action::Inline(error_frame(
                    stream_id,
                    protocol_error_to_code(&error),
                    &error.to_string(),
                ));
            }
        }
    } else {
        (RequestEnvelope::default(), frame.payload.as_slice())
    };
    if metadata
        .trace_context
        .as_ref()
        .is_some_and(|context| context.parent().is_none())
    {
        topology.request_metrics.record_malformed_trace_context();
    }
    let req = match RequestBody::decode(opcode, payload) {
        Ok(b) => b,
        Err(e) => {
            return Action::Inline(error_frame(
                frame.header.stream_id_u32(),
                protocol_error_to_code(&e),
                &e.to_string(),
            ));
        }
    };

    if let Some(selector) = brain_protocol::act_as_of(&req) {
        if let Err(error) = act_as_namespace_violation(&selector.namespace) {
            return Action::Inline(error_frame_from_op_error(opcode, stream_id, &error));
        }
        if let Err((code, message)) = check_act_as(&scope, selector) {
            return Action::Inline(error_frame(stream_id, code, message));
        }
        if let Err(error) = act_as_space_violation(&selector.space) {
            return Action::Inline(error_frame_from_op_error(opcode, stream_id, &error));
        }
    }

    if matches!(&req, RequestBody::Subscribe(_)) {
        let caller = match brain_protocol::act_as_of(&req) {
            Some(selector)
                if selector.space.is_empty() && selector.namespace != scope.namespace =>
            {
                return Action::Inline(error_frame(
                    stream_id,
                    ErrorCode::ActAsDenied,
                    "subscribe: key-bound space belongs to the connection namespace",
                ));
            }
            Some(selector) => match scope.to_effective_caller(selector, state.connection_id) {
                Ok(caller) => caller,
                Err(message) => {
                    return Action::Inline(error_frame(
                        stream_id,
                        ErrorCode::ActAsDenied,
                        &message,
                    ));
                }
            },
            None => scope.to_caller(state.connection_id),
        };
        if let Err(error) = brain_ops::dispatch::authorize_native_request(&caller, &req) {
            return Action::Inline(error_frame_from_op_error(opcode, stream_id, &error));
        }
        let RequestBody::Subscribe(sub_req) = req else {
            unreachable!();
        };
        let effective_space = caller.space_id;
        if effective_space == SpaceId::NIL {
            return Action::Inline(error_frame_from_op_error(
                opcode,
                stream_id,
                &OpError::SpaceRequired,
            ));
        }
        // A subscription filter may name only the effective caller's space.
        if !subscribe_spaces_allowed(effective_space, sub_req.filter.spaces.as_deref()) {
            return Action::Inline(error_frame(
                stream_id,
                ErrorCode::PermissionDenied,
                "subscribe: filter.spaces must name only the effective space",
            ));
        }
        let live_revocation = live_revocation.clone();
        return Action::Subscribe(SubscribeStart {
            receipt_id: state.next_refusal_id(topology),
            stream_id,
            req: sub_req,
            target_shard: topology
                .routing
                .load()
                .shard_for_namespace(&caller.namespace),
            space: effective_space,
            caller,
            live_revocation,
        });
    }

    let req = match req {
        RequestBody::Unsubscribe(un_req) => {
            return Action::CancelSubscribe(CancelSubscribe::Unsubscribe {
                receipt_id: state.next_refusal_id(topology),
                request_stream_id: stream_id,
                req: un_req,
                bound_space: scope.space_id,
            });
        }
        RequestBody::CancelStream(c_req) => {
            return Action::CancelSubscribe(CancelSubscribe::CancelStream {
                request_stream_id: stream_id,
                req: c_req,
            });
        }
        other => other,
    };

    // Route + dispatch. An `act_as` request lands on the target identity's
    // shard so the impersonated write joins that identity's timeline and
    // idempotency domain. Every other request uses its own namespace's bound
    // shard; memories a caller may act on belong to a space of that namespace,
    // and a namespace lives on exactly one shard (architecture §3a).
    let routing = topology.routing.load_full();
    let mut target_shard =
        pick_target_shard(bound_shard, &routing, brain_protocol::act_as_of(&req))
            .unwrap_or(bound_shard);
    if let RequestBody::ReceiptLookup(request) = &req {
        if let brain_protocol::ops::receipt_lookup::ReceiptLookupBy::ServerRequestId(id) =
            request.by
        {
            if usize::from(id.shard()) < topology.shards.len() {
                target_shard = id.shard();
            }
        }
    }
    // Pin TXN_COMMIT and TXN_ABORT to the TXN_BEGIN shard when a route exists.
    // Otherwise use the shard selected for the request's namespace.
    match &req {
        RequestBody::TxnBegin(r) => {
            // Reject at the active-route cap instead of evicting a live txn
            // route. A pooled wildcard-`may_act` connection can hold more open
            // txns than the stream cap (the begin releases its stream permit at
            // ack while the txn stays open); dropping the oldest live route to
            // admit a new begin would strand that txn's later commit/abort on
            // the wrong shard (`TxnNotFound`, losing its buffered writes).
            if !state.txn_shards.begin(r.txn_id, target_shard) {
                return Action::Inline(error_frame(
                    stream_id,
                    ErrorCode::TransactionLimitExceeded,
                    "too many concurrent open transactions on this connection",
                ));
            }
        }
        RequestBody::TxnCommit(r) => {
            if let Some(shard) = state.txn_shards.route(&r.txn_id) {
                target_shard = shard;
            }
            // The route is NOT evicted here: a terminal dispatched is not a
            // terminal confirmed. If this commit is lost, times out, or is
            // rejected before the shard applies it, the txn stays Active and a
            // retry must still route home. The per-op task reports the shard's
            // actual outcome back via `TxnRouteOutcome`, and only a confirmed
            // terminal demotes the route into the bounded retry window.
        }
        RequestBody::TxnAbort(r) => {
            if let Some(shard) = state.txn_shards.route(&r.txn_id) {
                target_shard = shard;
            }
            // Same as commit: demotion waits for the confirmed outcome.
        }
        _ => {}
    }
    // Capture the effective-identity selector for the dispatch task, which
    // builds the effective caller and records the delegation on the span.
    let act_as = brain_protocol::act_as_of(&req).cloned();

    Action::OpDispatch(OpDispatch {
        auth_store: topology.auth_store.clone(),
        metadata,
        clock,
        refusal_id: state.next_refusal_id(topology),
        counts: topology.request_metrics.clone(),
        stream_id: frame.header.stream_id_u32(),
        req,
        target_shard,
        // Stamp the AUTH-bound scope on every dispatched op. Handlers
        // read space / namespace / permissions from this object and
        // ignore whatever the client supplied — the shared-shard
        // cross-space leak the `spaces` subscribe filter needs to
        // enforce closes here.
        scope,
        // Wire session id rides alongside so TXN_BEGIN can stamp it
        // on the new entry; the connection-drop sweep needs it to
        // find buffered work owned by a dying connection.
        connection_id: state.connection_id,
        transport_confidential: state.transport_confidential,
        act_as,
    })
}

// ---------------------------------------------------------------------------
// Handshake handlers
// ---------------------------------------------------------------------------

fn on_hello(frame: Frame, state: &mut ConnState, topology: &Topology) -> Action {
    if !matches!(state.phase, ConnPhase::AwaitingHello) {
        return Action::CloseWith(error_frame(0, ErrorCode::BadFrame, "HELLO out of order"));
    }
    let hello = match HelloPayload::decode(&frame.payload) {
        Ok(h) => h,
        Err(e) => {
            return Action::CloseWith(error_frame(0, protocol_error_to_code(&e), &e.to_string()));
        }
    };
    let capabilities =
        match brain_protocol::connection::handshake::accept_hello(&hello, &topology.server_caps) {
            Ok(n) => n,
            Err(e) => {
                return Action::CloseWith(error_frame(
                    0,
                    protocol_error_to_code(&e),
                    &e.to_string(),
                ));
            }
        };

    let connection_id = *uuid::Uuid::now_v7().as_bytes();
    state.connection_id = connection_id;
    state.phase = ConnPhase::AwaitingAuth;

    let welcome = WelcomePayload {
        server_id: topology.server_caps.server_id.clone(),
        connection_id,
        capabilities,
        server_features: topology.server_caps.server_features.clone(),
    };
    Action::Inline(build_response_frame(
        0,
        true,
        ResponseBody::Welcome(welcome),
    ))
}

fn on_auth(frame: Frame, state: &mut ConnState, topology: &Topology) -> Action {
    if !matches!(state.phase, ConnPhase::AwaitingAuth) {
        return Action::CloseWith(error_frame(0, ErrorCode::BadFrame, "AUTH out of order"));
    }
    let auth = match AuthPayload::decode(&frame.payload) {
        Ok(a) => a,
        Err(e) => {
            return Action::CloseWith(error_frame(0, protocol_error_to_code(&e), &e.to_string()));
        }
    };

    // The server advertises its accepted methods; reject anything the
    // policy doesn't allow before resolving the credential.
    if !topology
        .server_caps
        .server_features
        .auth_methods
        .iter()
        .any(|m| std::mem::discriminant(m) == std::mem::discriminant(&auth.method))
    {
        return Action::CloseWith(error_frame(
            0,
            ErrorCode::NoSuchAuthMethod,
            "auth method not in server policy",
        ));
    }

    Action::Authenticate(PendingAuth { auth })
}

pub struct PendingAuth {
    auth: AuthPayload,
}

impl PendingAuth {
    /// Resolve the credential and finish AUTH before dispatching another frame.
    pub async fn complete(self, state: &mut ConnState, topology: &Topology) -> Action {
        self.complete_with_store(state, topology, topology.auth_store.clone())
            .await
    }

    async fn complete_with_store(
        self,
        state: &mut ConnState,
        topology: &Topology,
        key_activity: Arc<dyn KeyActivity>,
    ) -> Action {
        let store = Arc::clone(&key_activity);
        let auth = self.auth;
        let span = tracing::Span::current();
        let resolution =
            tokio::task::spawn_blocking(move || span.in_scope(|| store.resolve_handshake(&auth)))
                .await;
        let mut action = match resolution {
            Ok(resolved) => Self::finish(resolved, state, topology, key_activity),
            Err(error) => {
                tracing::warn!(
                    panicked = error.is_panic(),
                    cancelled = error.is_cancelled(),
                    "AUTH credential resolution job failed"
                );
                Action::CloseWith(error_frame(
                    0,
                    ErrorCode::AuthBackendUnavailable,
                    "api-key store unavailable; closing connection",
                ))
            }
        };
        record_inline_response(&mut action, Opcode::Auth.as_u16(), 0, state, topology);
        action
    }

    fn finish(
        resolved: Result<RequestScope, AuthError>,
        state: &mut ConnState,
        topology: &Topology,
        key_activity: Arc<dyn KeyActivity>,
    ) -> Action {
        let scope = match resolved {
            Ok(s) => s,
            Err(e) => {
                let code = match e {
                    AuthError::Missing | AuthError::Unknown | AuthError::Revoked => {
                        ErrorCode::Unauthenticated
                    }
                    AuthError::UnsupportedMethod => ErrorCode::NoSuchAuthMethod,
                    AuthError::Storage(_) => ErrorCode::AuthBackendUnavailable,
                };
                return Action::CloseWith(error_frame(0, code, &e.to_string()));
            }
        };

        let space = scope.space_id;
        // Refcount-bump load. The published table may swap between AUTH
        // and a later request; both observers see a coherent snapshot.
        let routing = topology.routing.load_full();
        // The connection binds to the shard that owns its key's NAMESPACE: a
        // namespace lives on exactly one shard, so every space the key can
        // reach is on that shard (architecture §3a).
        let bound_shard = routing.shard_for_namespace(&scope.namespace);
        let permissions = scope.to_space_permissions();
        state.phase = ConnPhase::Established {
            bound_shard,
            scope: scope.clone(),
            live_revocation: LiveRevocation::new(scope.key_hash, key_activity),
        };

        let auth_ok = AuthOkPayload {
            // The space is resolved entirely from the key — the client never
            // claims one. This is how the client learns its identity.
            space_id: *space.0.as_bytes(),
            // The key row's name for its space, read with the row above: the
            // client learns its space's name without a second lookup.
            space_name: scope.space_name.clone(),
            bound_shard_id: bound_shard,
            permissions,
            // Surface the tenant the connection resolved to (the key's
            // namespace). The client only displays this — it never sends one.
            namespace: scope.namespace.clone(),
            server_time_unix_nanos: now_unix_nanos(),
        };
        Action::Inline(build_response_frame(0, true, ResponseBody::AuthOk(auth_ok)))
    }
}

fn on_ping(frame: Frame) -> Action {
    let stream_id = frame.header.stream_id_u32();
    let req = match RequestBody::decode(Opcode::Ping, &frame.payload) {
        Ok(RequestBody::Ping(r)) => r,
        Ok(_) => unreachable!("RequestBody::decode for Opcode::Ping returns Ping"),
        Err(e) => {
            return Action::Inline(error_frame(
                stream_id,
                protocol_error_to_code(&e),
                &e.to_string(),
            ));
        }
    };
    let pong = PongResponse {
        client_timestamp_unix_nanos: req.client_timestamp_unix_nanos,
        server_timestamp_unix_nanos: now_unix_nanos(),
    };
    Action::Inline(build_response_frame(
        stream_id,
        true,
        ResponseBody::Pong(pong),
    ))
}

fn on_bye() -> Action {
    let reply = Frame::new(Opcode::Bye.as_u16(), FLAG_EOS, 0, Vec::new());
    Action::CloseWith(reply)
}

// ---------------------------------------------------------------------------
// OpDispatch — runs in a per-op tokio sub-task
// ---------------------------------------------------------------------------

/// Run an `OpDispatch` and return the wire frames to send back. Runs
/// in a spawned tokio task per request; the receiver loop hands off
/// here and continues reading frames.
///
/// Single-frame ops return a one-element `Vec`. Streaming ops (PLAN /
/// REASON) return one frame per emitted body, with `is_final = true`
/// on the last frame only.
pub async fn run_op_dispatch(
    op: OpDispatch,
    shards: Arc<Vec<ShardHandle>>,
    txn_route_tx: Option<flume::Sender<TxnRouteOutcome>>,
) -> Vec<Frame> {
    let txn_kind = txn_route_tx
        .as_ref()
        .and_then(|_| txn_req_kind(&op.req, op.target_shard));
    let mut pending_begin = match (&txn_route_tx, &txn_kind) {
        (Some(tx), Some(TxnReqKind::Begin(txn_id, _))) => Some(PendingBeginOutcome {
            tx,
            txn_id: *txn_id,
            kind: TxnRouteOutcomeKind::BeginUnconfirmed(op.target_shard),
        }),
        _ => None,
    };
    let stream_id = op.stream_id;
    let opcode = op.req.opcode();
    let refuse = |frame| vec![op.refuse(frame)];
    let shard = match shards.get(op.target_shard as usize) {
        Some(s) => s,
        None => {
            return refuse(error_frame(
                stream_id,
                ErrorCode::ShardUnavailable,
                &format!(
                    "target shard {} out of range [0, {})",
                    op.target_shard,
                    shards.len()
                ),
            ));
        }
    };
    // Build the caller. For an `act_as` request the effective caller runs as
    // the target `(namespace, space)`, for the end user the selector names,
    // holding `grant & principal & DELEGABLE` and nothing else; otherwise
    // the op runs as the connection principal's own key-bound identity.
    // Authorization (R1/R2) was already enforced in `dispatch_frame`; this
    // only materializes the identity.
    let caller = match &op.act_as {
        // A selector naming a subject that is not a subject is refused here,
        // before any work runs: the rows of a reshaped subject string would
        // belong to an end user nobody can name again and nobody can erase.
        Some(a) => match op.scope.to_effective_caller(a, op.connection_id) {
            Ok(caller) => caller,
            Err(message) => {
                if let Some(begin) = &mut pending_begin {
                    begin.kind = TxnRouteOutcomeKind::BeginRejected;
                }
                return refuse(error_frame(stream_id, ErrorCode::ActAsDenied, &message));
            }
        },
        None => op.scope.to_caller(op.connection_id),
    };
    if matches!(&op.req, RequestBody::Recall(recall) if recall.scope == RecallScopeWire::Namespace)
    {
        if let Err(error) = caller.require(bits::RECALL, "RECALL") {
            return refuse(error_frame_from_op_error(opcode, stream_id, &error));
        }
        return refuse(error_frame(
            stream_id,
            ErrorCode::InvalidArgument,
            "recall requires exactly one space",
        ));
    }
    // A delegated caller can never hold LLM_CREDENTIAL (it is not delegable),
    // so this only ever matters for the principal's own identity.
    let caller = if op.transport_confidential {
        caller.with_confidential_transport()
    } else {
        caller
    };
    let refusal_id = op.refusal_id;
    let counts = op.counts;
    let credential =
        matches!(&op.req, RequestBody::Recall(request) if request.event_operator.is_some())
            .then(|| crate::shard::RecallCredential::new(op.auth_store, op.scope.key_hash));
    let completed = shard
        .dispatch_operation(
            op.req,
            caller,
            tracing::Span::current(),
            op.metadata,
            op.clock,
            credential,
        )
        .await;
    let (result, envelope) = match completed {
        Ok(reply) => {
            let envelope = ResponseEnvelope {
                server_request_id: reply.server_request_id,
                receipt: reply.receipt,
                trace_id: reply.trace_id,
            };
            (reply.result, Some(envelope))
        }
        Err(error) => (Err(error), None),
    };

    if let (Some(tx), Some(kind)) = (txn_route_tx.as_ref(), txn_kind) {
        if let Some(outcome) = classify_txn_route_outcome(kind, &result) {
            if let Some(mut begin) = pending_begin.take() {
                begin.kind = outcome.kind;
            } else {
                let _ = tx.send(outcome);
            }
        }
    }

    let mut frames = frames_from_dispatch_result(opcode, stream_id, result);
    if let Some(envelope) = envelope {
        if let Some((last, preceding)) = frames.split_last_mut() {
            for (index, frame) in preceding.iter_mut().enumerate() {
                attach_envelope(frame, envelope.clone());
                if frame.header.opcode_u16() == Opcode::Error.as_u16() {
                    frames.truncate(index + 1);
                    return frames;
                }
            }
            attach_envelope(last, envelope);
        }
    } else if let Some(first) = frames.first_mut() {
        counts.record_ingress_refusal(opcode.as_u16());
        attach_ingress_receipt(first, opcode.as_u16(), refusal_id);
    }
    frames
}

fn frames_from_dispatch_result(
    opcode: Opcode,
    stream_id: u32,
    result: Result<brain_ops::DispatchOutcome, DispatchError>,
) -> Vec<Frame> {
    match result {
        Ok(outcome) => match outcome {
            brain_ops::DispatchOutcome::Single(body) => {
                vec![build_response_frame(stream_id, true, body)]
            }
            brain_ops::DispatchOutcome::Stream(bodies) => {
                // A replaced frame carries EOS, so the stream is over at that
                // point; emitting the remaining bodies would put frames on a
                // stream the client has already seen terminate.
                let n = bodies.len();
                let mut out = Vec::with_capacity(n);
                for (i, body) in bodies.into_iter().enumerate() {
                    let (frame, replaced) = encode_response_frame(stream_id, i + 1 == n, body);
                    out.push(frame);
                    if replaced {
                        break;
                    }
                }
                out
            }
        },
        Err(DispatchError::ShardDisconnected) => vec![error_frame(
            stream_id,
            ErrorCode::ShardUnavailable,
            "shard is no longer accepting requests",
        )],
        Err(DispatchError::Op(e)) => vec![error_frame_from_op_error(opcode, stream_id, &e)],
    }
}

struct PendingBeginOutcome<'a> {
    tx: &'a flume::Sender<TxnRouteOutcome>,
    txn_id: [u8; 16],
    kind: TxnRouteOutcomeKind,
}

impl Drop for PendingBeginOutcome<'_> {
    fn drop(&mut self) {
        let _ = self.tx.send(TxnRouteOutcome {
            txn_id: self.txn_id,
            kind: self.kind,
        });
    }
}

/// The transaction identity of a request, if it is a txn lifecycle op.
/// Captured before `dispatch_op` consumes the request body so the router can
/// be updated from the shard's actual outcome.
enum TxnReqKind {
    Begin([u8; 16], u16),
    Commit([u8; 16], u16),
    Abort([u8; 16], u16),
}

fn txn_req_kind(req: &RequestBody, shard: u16) -> Option<TxnReqKind> {
    match req {
        RequestBody::TxnBegin(r) => Some(TxnReqKind::Begin(r.txn_id, shard)),
        RequestBody::TxnCommit(r) => Some(TxnReqKind::Commit(r.txn_id, shard)),
        RequestBody::TxnAbort(r) => Some(TxnReqKind::Abort(r.txn_id, shard)),
        _ => None,
    }
}

/// Every BEGIN settles an attempt. COMMIT and ABORT report confirmed terminals.
fn classify_txn_route_outcome(
    kind: TxnReqKind,
    result: &Result<brain_ops::DispatchOutcome, DispatchError>,
) -> Option<TxnRouteOutcome> {
    match kind {
        TxnReqKind::Commit(txn_id, shard) | TxnReqKind::Abort(txn_id, shard) => {
            let confirmed = match result {
                Ok(_) => true,
                Err(DispatchError::Op(e)) => match e.error_code() {
                    brain_ops::error::ErrorCode::TxnNotFound
                    | brain_ops::error::ErrorCode::TxnExpired => true,
                    brain_ops::error::ErrorCode::TransactionTooLarge => {
                        matches!(kind, TxnReqKind::Commit(..))
                    }
                    _ => false,
                },
                Err(DispatchError::ShardDisconnected) => false,
            };
            confirmed.then_some(TxnRouteOutcome {
                txn_id,
                kind: TxnRouteOutcomeKind::ConfirmedTerminal(shard),
            })
        }
        TxnReqKind::Begin(txn_id, shard) => Some(TxnRouteOutcome {
            txn_id,
            kind: match result {
                Ok(_) => TxnRouteOutcomeKind::BeginSucceeded(shard),
                Err(e) if is_transient_dispatch_error(e) => {
                    TxnRouteOutcomeKind::BeginUnconfirmed(shard)
                }
                Err(_) => TxnRouteOutcomeKind::BeginRejected,
            },
        }),
    }
}

/// Whether a dispatch failure is transient — the op may have (or may yet)
/// take effect on a retry, so a txn route it carries must be retained.
fn is_transient_dispatch_error(e: &DispatchError) -> bool {
    match e {
        DispatchError::ShardDisconnected => true,
        DispatchError::Op(
            brain_ops::error::OpError::TxnStoreFull
            | brain_ops::error::OpError::NamespaceTxnQuota { .. },
        ) => false,
        DispatchError::Op(op) => matches!(
            op.error_code(),
            brain_ops::error::ErrorCode::Overloaded | brain_ops::error::ErrorCode::InternalError
        ),
    }
}

// ---------------------------------------------------------------------------
// Routing helpers
// ---------------------------------------------------------------------------

/// Authorize the selector's namespace and delegated grant before routing.
fn check_act_as(
    scope: &RequestScope,
    a: &brain_protocol::ActAs,
) -> Result<(), (ErrorCode, &'static str)> {
    if scope.permissions & bits::ACT_AS == 0 {
        return Err((
            ErrorCode::ActAsDenied,
            "act_as: connection principal lacks the ACT_AS grant",
        ));
    }
    // A `"*"` entry is the wildcard grant: the principal may act as any
    // namespace. This is the trusted-front-door case — a gateway/edge that
    // fronts every tenant can't enumerate a `may_act` allowlist that grows
    // with each new tenant, so it holds `["*"]` and Brain admits any target.
    // Named entries still match exactly; the two forms compose.
    let namespace_allowed = scope
        .may_act
        .iter()
        .any(|ns| ns == "*" || ns == &a.namespace);
    if !namespace_allowed {
        return Err((
            ErrorCode::ActAsDenied,
            "act_as: target namespace is not in the principal's may_act allowlist",
        ));
    }
    // R4 — the delegated grant. A delegated op holds `grant & principal &
    // DELEGABLE` and nothing more: there is no floor, so a selector names
    // every bit its op needs. Hard-reject (never silently mask) a grant that
    // names a non-delegable bit or one the delegator does not itself hold: a
    // caller asking for rights it can't have gets a clear ActAsDenied rather
    // than a confusing downstream PermissionDenied.
    if let Some(message) = act_as_grant_violation(scope.permissions, a.grant) {
        return Err((ErrorCode::ActAsDenied, message));
    }
    Ok(())
}

/// Maximum age of an active-key check when admitting a request or push.
const REVOCATION_RECHECK_WINDOW: Duration = Duration::from_secs(5);

/// Live authorization shared by an authenticated connection and its subscriptions.
#[derive(Clone)]
pub struct LiveRevocation {
    inner: Arc<LiveRevocationInner>,
}

struct LiveRevocationInner {
    key_hash: [u8; 32],
    key_activity: Arc<dyn KeyActivity>,
    status: parking_lot::Mutex<RevocationStatus>,
}

/// The key-store reads a connection's authorization performs.
trait KeyActivity: Send + Sync {
    fn resolve_handshake(self: Arc<Self>, auth: &AuthPayload) -> Result<RequestScope, AuthError>;
    fn is_key_active(&self, key_hash: &[u8; 32]) -> Result<bool, brain_metadata::ApiKeyError>;
}

impl KeyActivity for AuthStore {
    fn resolve_handshake(self: Arc<Self>, auth: &AuthPayload) -> Result<RequestScope, AuthError> {
        derive_scope_from_handshake(auth, &self)
    }

    fn is_key_active(&self, key_hash: &[u8; 32]) -> Result<bool, brain_metadata::ApiKeyError> {
        AuthStore::is_key_active(self, key_hash)
    }
}

type RevocationVerdict = Result<(), LiveRevocationError>;

enum RevocationStatus {
    Active(Instant),
    Checking(watch::Receiver<Option<RevocationVerdict>>),
    Denied(LiveRevocationError),
}

#[derive(Clone, Copy, Debug, thiserror::Error)]
pub enum LiveRevocationError {
    #[error("API key has been revoked")]
    Revoked,
    #[error("api-key store unavailable; closing connection")]
    BackendUnavailable,
}

impl LiveRevocationError {
    pub fn to_error_frame(self, stream_id: u32) -> Frame {
        let code = match self {
            Self::Revoked => ErrorCode::Unauthenticated,
            Self::BackendUnavailable => ErrorCode::AuthBackendUnavailable,
        };
        error_frame(stream_id, code, &self.to_string())
    }
}

impl LiveRevocation {
    fn new(key_hash: [u8; 32], key_activity: Arc<dyn KeyActivity>) -> Self {
        Self {
            inner: Arc::new(LiveRevocationInner {
                key_hash,
                key_activity,
                status: parking_lot::Mutex::new(RevocationStatus::Active(Instant::now())),
            }),
        }
    }

    /// Await any due recheck before admitting a request or push. A revoked key
    /// ends the subscription, and a store error denies with AuthBackendUnavailable.
    pub async fn enforce_live_revocation(&self) -> RevocationVerdict {
        let (mut verdict, publish) = {
            let mut status = self.inner.status.lock();
            match &*status {
                RevocationStatus::Denied(error) => return Err(*error),
                RevocationStatus::Active(last_check)
                    if last_check.elapsed() < REVOCATION_RECHECK_WINDOW =>
                {
                    return Ok(());
                }
                RevocationStatus::Checking(verdict) => (verdict.clone(), None),
                RevocationStatus::Active(_) => {
                    let (publish, verdict) = watch::channel(None);
                    *status = RevocationStatus::Checking(verdict.clone());
                    (verdict, Some(publish))
                }
            }
        };
        if let Some(publish) = publish {
            tokio::spawn(Arc::clone(&self.inner).recheck(publish).in_current_span());
        }
        let published = verdict.wait_for(Option::is_some).await;
        match published {
            Ok(decision) => decision.expect("published revocation verdict"),
            Err(error) => {
                tracing::warn!(error = %error, "live revocation verdict channel closed");
                Err(LiveRevocationError::BackendUnavailable)
            }
        }
    }

    /// A gate over a key that stays active, checked just now, for subscription tests.
    #[cfg(test)]
    pub fn for_active_key() -> Self {
        struct ActiveKey;

        impl KeyActivity for ActiveKey {
            fn resolve_handshake(
                self: Arc<Self>,
                _auth: &AuthPayload,
            ) -> Result<RequestScope, AuthError> {
                unreachable!("the gate starts with an established key")
            }

            fn is_key_active(
                &self,
                _key_hash: &[u8; 32],
            ) -> Result<bool, brain_metadata::ApiKeyError> {
                Ok(true)
            }
        }

        Self::new([0; 32], Arc::new(ActiveKey))
    }

    #[cfg(test)]
    fn set_last_check(&self, instant: Instant) {
        *self.inner.status.lock() = RevocationStatus::Active(instant);
    }

    #[cfg(test)]
    fn last_check(&self) -> Instant {
        match *self.inner.status.lock() {
            RevocationStatus::Active(instant) => instant,
            _ => panic!("expected an active key"),
        }
    }
}

impl LiveRevocationInner {
    async fn recheck(self: Arc<Self>, publish: watch::Sender<Option<RevocationVerdict>>) {
        let worker = Arc::clone(&self);
        let span = tracing::Span::current();
        let result = tokio::task::spawn_blocking(move || {
            span.in_scope(|| worker.key_activity.is_key_active(&worker.key_hash))
        })
        .await;
        let decision = match result {
            Ok(Ok(true)) => Ok(()),
            Ok(Ok(false)) => {
                tracing::warn!(
                    key_hash = %hex32(&self.key_hash),
                    "revoked key detected on live connection"
                );
                Err(LiveRevocationError::Revoked)
            }
            Ok(Err(error)) => {
                tracing::warn!(
                    key_hash = %hex32(&self.key_hash),
                    error = %error,
                    "api-key store unavailable during live revocation re-check"
                );
                Err(LiveRevocationError::BackendUnavailable)
            }
            Err(error) => {
                tracing::warn!(error = %error, "live revocation re-check job failed");
                Err(LiveRevocationError::BackendUnavailable)
            }
        };
        *self.status.lock() = match decision {
            Ok(()) => RevocationStatus::Active(Instant::now()),
            Err(error) => RevocationStatus::Denied(error),
        };
        publish.send_replace(Some(decision));
    }
}

/// Selects the shard for a request. An `act_as` request lands on the target
/// identity's shard so its impersonated write joins that identity's timeline
/// and idempotency domain. Every other request lands on its own namespace's
/// shard; memories a caller may act on belong to a space of that namespace,
/// and a namespace lives on exactly one shard (architecture §3a).
fn pick_target_shard(
    bound_shard: u16,
    routing: &RoutingTable,
    act_as: Option<&brain_protocol::ActAs>,
) -> Option<u16> {
    // An impersonated write joins the target identity's timeline and
    // idempotency domain.
    if let Some(a) = act_as {
        // A non-empty selector names a space of the target NAMESPACE, which
        // is owned by one shard. An empty selector means the connection's own
        // key-bound space, which is already on the bound shard.
        if !a.space.is_empty() {
            return Some(routing.shard_for_namespace(&a.namespace));
        }
    }
    Some(bound_shard)
}

// ---------------------------------------------------------------------------
// SERVER_PING (called by the connection layer's idle timer)
// ---------------------------------------------------------------------------

pub fn build_server_ping_frame() -> Frame {
    let payload = ResponseBody::ServerPing(ServerPingResponse {
        server_timestamp_unix_nanos: now_unix_nanos(),
    });
    build_response_frame(0, true, payload)
}

// ---------------------------------------------------------------------------
// Frame builders
// ---------------------------------------------------------------------------

const FLAG_EOS: u8 = 1 << 7;

fn build_response_frame(stream_id: u32, eos: bool, body: ResponseBody) -> Frame {
    encode_response_frame(stream_id, eos, body).0
}

/// Encode one response body into a frame, reporting whether the body had to
/// be replaced because it did not fit a frame.
///
/// Every response the server emits passes through here, which is why the
/// frame-size bound is enforced at this point rather than in each handler:
/// the per-item limits a handler enforces (rows per page, bytes per memory)
/// multiply out past the 16 MiB frame cap, and `Frame::new` asserts on that,
/// which would end the process rather than the request.
fn encode_response_frame(stream_id: u32, eos: bool, body: ResponseBody) -> (Frame, bool) {
    let opcode = body.opcode().as_u16();
    let flags = if eos { FLAG_EOS } else { 0 };
    let payload = body.encode();
    let len = payload.len();
    match Frame::try_new(opcode, flags, stream_id, payload) {
        Ok(frame) => (frame, false),
        Err(_) => (oversize_response_frame(stream_id, len), true),
    }
}

/// The frame sent in place of a response body that exceeds the frame cap.
///
/// Built with `Frame::new` directly, and deliberately not routed back
/// through `encode_response_frame`: the message is fixed-shape and a few
/// dozen bytes, so it fits by construction, and the oversize path therefore
/// has no way to re-enter itself. It always carries EOS — the stream this
/// terminates has no further frame coming.
fn oversize_response_frame(stream_id: u32, encoded_len: usize) -> Frame {
    let code = ErrorCode::OversizePayload;
    let body = ResponseBody::Error(ErrorResponse {
        code: ErrorCodeWire::from(code),
        category: ErrorCategoryWire::from(code.category()),
        message: format!(
            "response body is {encoded_len} bytes, over the \
             {MAX_PAYLOAD_BYTES}-byte frame limit; request fewer items per page"
        ),
        details: None,
        retry_after_ms: None,
    });
    Frame::new(body.opcode().as_u16(), FLAG_EOS, stream_id, body.encode())
}

/// Whether a SUBSCRIBE's `filter.spaces` is allowed for this scope.
///
/// A subscriber may only receive its own space's events, so `spaces` must
/// be a non-empty list naming only the caller's own space — `None`/empty
/// (= all spaces on the shard) is a cross-tenant leak and is rejected. This
/// is the SUBSCRIBE analogue of the per-space read isolation RECALL / QUERY
/// enforce structurally.
fn subscribe_spaces_allowed(own: SpaceId, spaces: Option<&[[u8; 16]]>) -> bool {
    spaces.is_some_and(|a| !a.is_empty() && a.iter().all(|b| SpaceId::from(*b) == own))
}

pub fn error_frame(stream_id: u32, code: ErrorCode, message: &str) -> Frame {
    let body = ResponseBody::Error(ErrorResponse {
        code: ErrorCodeWire::from(code),
        category: ErrorCategoryWire::from(code.category()),
        message: message.to_owned(),
        details: None,
        retry_after_ms: None,
    });
    build_response_frame(stream_id, true, body)
}

/// Structured input and lifecycle details clients can use to handle a refusal.
fn error_details_for(e: &OpError) -> Option<ErrorDetails> {
    match e {
        OpError::InvalidField {
            field,
            expected,
            actual,
            ..
        } => Some(ErrorDetails {
            field: Some(field.clone()),
            expected: expected.clone(),
            actual: actual.clone(),
            lifecycle_reason: None,
        }),
        OpError::InvalidInspectCursor { collection }
        | OpError::StaleInspectCursor { collection } => Some(ErrorDetails {
            field: Some(format!("cursors.{}", collection.field())),
            expected: None,
            actual: None,
            lifecycle_reason: None,
        }),
        OpError::InspectRowTooLarge { collection } => Some(ErrorDetails {
            field: Some(collection.field().into()),
            expected: None,
            actual: None,
            lifecycle_reason: None,
        }),
        OpError::PlanError(PlanError::InvalidParameters { field, .. }) => Some(ErrorDetails {
            field: Some((*field).to_owned()),
            expected: None,
            actual: None,
            lifecycle_reason: None,
        }),
        OpError::MemoryLifecycle(reason) => Some(ErrorDetails {
            field: None,
            expected: None,
            actual: None,
            lifecycle_reason: Some(*reason),
        }),
        _ => None,
    }
}

fn wire_error(e: &OpError) -> (ErrorCode, Option<u32>) {
    use brain_ops::error::ErrorCode as OpCode;
    match e.error_code() {
        OpCode::InvalidRequest => (ErrorCode::InvalidArgument, None),
        OpCode::InvalidInspectCursor => (ErrorCode::InvalidInspectCursor, None),
        OpCode::StaleInspectCursor => (ErrorCode::StaleInspectCursor, None),
        OpCode::InspectRowTooLarge => (ErrorCode::InspectRowTooLarge, None),
        OpCode::SpaceRequired => (ErrorCode::SpaceRequired, None),
        OpCode::ExactSpaceUnsupported => (ErrorCode::ExactSpaceUnsupported, None),
        // A not-found with no code of its own (a schema, relation or predicate)
        // carries the generic `MemoryNotFound` in the NotFound category; the
        // message names what was missing.
        OpCode::NotFound | OpCode::MemoryNotFound => (ErrorCode::MemoryNotFound, None),
        OpCode::EntityNotFound => (ErrorCode::EntityNotFound, None),
        OpCode::StatementNotFound => (ErrorCode::StatementNotFound, None),
        OpCode::SubscriptionNotFound => (ErrorCode::SubscriptionNotFound, None),
        OpCode::EntityMergeConflict => (ErrorCode::EntityMergeConflict, None),
        OpCode::EntityTypeMismatch => (ErrorCode::EntityTypeMismatch, None),
        OpCode::StatementObjectTypeMismatch => (ErrorCode::StatementObjectTypeMismatch, None),
        OpCode::StatementContradictsExisting => (ErrorCode::StatementContradictsExisting, None),
        OpCode::StateConflict => (ErrorCode::TransactionConflict, None),
        OpCode::QuotaExceeded => (ErrorCode::RateLimited, None),
        OpCode::Unauthorized => (ErrorCode::PermissionDenied, None),
        OpCode::Conflict => (ErrorCode::IdempotencyConflict, None),
        OpCode::TxnExpired => (ErrorCode::TransactionTimeout, None),
        OpCode::TxnNotFound => (ErrorCode::TxnNotFound, None),
        OpCode::TransactionTooLarge => (ErrorCode::TransactionTooLarge, None),
        OpCode::PredicateNotInSchema => (ErrorCode::PredicateNotInSchema, None),
        OpCode::RelationTypeNotInSchema => (ErrorCode::RelationTypeNotInSchema, None),
        OpCode::CardinalityViolation => (ErrorCode::CardinalityViolation, None),
        OpCode::LlmCredentialMissing => (ErrorCode::LlmCredentialMissing, None),
        OpCode::LlmCredentialBaseUrlKeyRequired => {
            (ErrorCode::LlmCredentialBaseUrlKeyRequired, None)
        }
        OpCode::Overloaded => (ErrorCode::Overloaded, e.retry_after_ms()),
        OpCode::ShardStorageFaulted => (ErrorCode::ShardStorageFaulted, None),
        OpCode::PermanentFault => (ErrorCode::UnrecoverableInternal, None),
        OpCode::VectorSpaceMismatch => (ErrorCode::VectorSpaceMismatch, None),
        OpCode::QueryTimeout => (ErrorCode::QueryTimeout, None),
        OpCode::Cancelled => (ErrorCode::Cancelled, None),
        OpCode::InternalError => (ErrorCode::Internal, None),
    }
}

pub fn receipt_outcome(result: &Result<brain_ops::DispatchOutcome, OpError>) -> ReceiptOutcome {
    match result {
        Ok(_) => ReceiptOutcome::Ok,
        Err(error) => outcome_for_code(wire_error(error).0),
    }
}

/// Puts the embedding usage a request recorded on its receipt: one entry per
/// model, the round trips as `provider_calls`, and the input tokens as
/// `embed_tokens` when every model reported them. A request that made no
/// round trip, such as one answered from the cue cache, reports none of these.
pub fn record_embed_usage(receipt: &mut Receipt, usage: &[brain_embed::usage::EmbedUsage]) {
    use brain_protocol::receipt::{ModelName, ProviderUsage};
    if usage.is_empty() {
        return;
    }
    let mut calls = 0_u64;
    let mut tokens = Some(0_u64);
    for model in usage {
        calls = calls.saturating_add(model.calls);
        tokens = tokens
            .zip(model.prompt_tokens)
            .map(|(held, added)| held.saturating_add(added));
        let entry = ProviderUsage {
            model: ModelName::new(Arc::clone(&model.model)),
            calls: model.calls,
            prompt_tokens: model.prompt_tokens,
            completion_tokens: None,
        };
        if receipt.provider_usage.try_push(entry).is_err() {
            break;
        }
    }
    receipt.provider_calls = Some(calls);
    receipt.embed_tokens = tokens;
}

fn outcome_for_code(code: ErrorCode) -> ReceiptOutcome {
    let wire = ErrorCodeWire::from(code) as u16;
    if code == ErrorCode::MalformedPayload
        || matches!(
            code.category(),
            brain_protocol::error::ErrorCategory::Internal
                | brain_protocol::error::ErrorCategory::OperatorIntervention
        )
    {
        ReceiptOutcome::Failed { code: wire }
    } else {
        ReceiptOutcome::Refused { code: wire }
    }
}

pub fn attach_ingress_receipt(frame: &mut Frame, opcode: u16, id: ServerRequestId) {
    let outcome = if frame.header.opcode_u16() == Opcode::Error.as_u16() {
        match ResponseBody::decode(Opcode::Error, &frame.payload) {
            Ok(ResponseBody::Error(error)) => outcome_for_code(error.code.into()),
            _ => outcome_for_code(ErrorCode::Internal),
        }
    } else {
        ReceiptOutcome::Ok
    };
    attach_envelope(
        frame,
        ResponseEnvelope {
            server_request_id: id,
            receipt: Receipt::new(opcode, id, outcome),
            trace_id: None,
        },
    );
}

fn attach_envelope(frame: &mut Frame, mut envelope: ResponseEnvelope) {
    let opcode = frame.header.opcode_u16();
    let flags = frame.header.flags_u8();
    let stream = frame.header.stream_id_u32();
    let mut payload = Vec::with_capacity(frame.payload.len());
    envelope.encode_into(&mut payload);
    payload.extend_from_slice(&frame.payload);
    match Frame::try_new(opcode, flags, stream, payload) {
        Ok(encoded) => *frame = encoded,
        Err(_) => {
            *frame = oversize_response_frame(stream, frame.payload.len());
            envelope.receipt.outcome = outcome_for_code(ErrorCode::OversizePayload);
            let mut payload = Vec::new();
            envelope.encode_into(&mut payload);
            payload.extend_from_slice(&frame.payload);
            *frame = Frame::new(Opcode::Error.as_u16(), FLAG_EOS, stream, payload);
        }
    }
}

pub fn error_frame_from_op_error(opcode: Opcode, stream_id: u32, e: &OpError) -> Frame {
    use brain_ops::error::ErrorCode as OpCode;

    let op_code = e.error_code();
    let (code, retry_after_ms) = wire_error(e);
    let wire_code = ErrorCodeWire::from(code);
    if matches!(op_code, OpCode::InternalError | OpCode::PermanentFault) {
        let diagnostic = match e {
            OpError::ExecError(ExecError::WriterFailed(source)) => {
                WriterFaultDiagnostic::from_writer_error(source)
            }
            _ => None,
        };
        let detail = e.server_detail();
        tracing::warn!(
            opcode = %format_args!("{:#06x}", opcode.as_u16()),
            stream_id,
            code = wire_code as u16,
            error = %e,
            detail = detail.as_deref(),
            cause_kind = diagnostic.as_ref().map(WriterFaultDiagnostic::cause_kind),
            os_errno = diagnostic.as_ref().and_then(WriterFaultDiagnostic::os_errno),
            ack_offset = diagnostic.as_ref().and_then(WriterFaultDiagnostic::ack_offset),
            "operation failed"
        );
    }
    let body = ResponseBody::Error(ErrorResponse {
        code: wire_code,
        category: ErrorCategoryWire::from(code.category()),
        message: e.to_string(),
        details: error_details_for(e),
        retry_after_ms,
    });
    build_response_frame(stream_id, true, body)
}

fn protocol_error_to_code(e: &ProtocolError) -> ErrorCode {
    e.code()
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Timers
// ---------------------------------------------------------------------------

/// Idle-timer state. Reset on every incoming frame; fires SERVER_PING
/// after `idle_timeout` of silence, then expects a CLIENT_PONG within
/// `ping_timeout` or closes the connection.
pub struct IdleTimer {
    pub idle_timeout: Duration,
    pub ping_timeout: Duration,
    pub last_activity: tokio::time::Instant,
    pub ping_sent_at: Option<tokio::time::Instant>,
}

impl IdleTimer {
    pub fn new(idle_timeout: Duration, ping_timeout: Duration) -> Self {
        Self {
            idle_timeout,
            ping_timeout,
            last_activity: tokio::time::Instant::now(),
            ping_sent_at: None,
        }
    }

    pub fn on_frame_received(&mut self) {
        self.last_activity = tokio::time::Instant::now();
        self.ping_sent_at = None;
    }

    /// Wait until the next event the idle timer cares about. Returns
    /// `Tick::SendPing` if it's time to emit SERVER_PING; `Tick::Close`
    /// if the ping went unanswered past `ping_timeout`.
    pub fn next_deadline(&self) -> tokio::time::Instant {
        match self.ping_sent_at {
            Some(t) => t + self.ping_timeout,
            None => self.last_activity + self.idle_timeout,
        }
    }

    /// Classify the event at the current deadline.
    pub fn fire(&mut self) -> Tick {
        match self.ping_sent_at {
            Some(_) => Tick::Close,
            None => {
                self.ping_sent_at = Some(tokio::time::Instant::now());
                Tick::SendPing
            }
        }
    }
}

pub enum Tick {
    SendPing,
    Close,
}

// ---------------------------------------------------------------------------
// Tests (pure state-machine)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod revocation_verdict_tests;

#[cfg(test)]
mod tests {
    mod auth_refusal_tests;

    use super::*;
    use brain_protocol::connection::handshake::{AuthCredentials, AuthMethod, HelloCapabilities};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct CountingKeyActivity {
        reads: AtomicUsize,
    }

    impl KeyActivity for CountingKeyActivity {
        fn resolve_handshake(
            self: Arc<Self>,
            _auth: &AuthPayload,
        ) -> Result<RequestScope, AuthError> {
            unreachable!("the revocation fixture starts with an established key")
        }

        fn is_key_active(&self, _key_hash: &[u8; 32]) -> Result<bool, brain_metadata::ApiKeyError> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        }
    }

    #[test]
    fn oversized_response_body_becomes_an_error_frame() {
        let stream_id = 41;
        let body = ResponseBody::Error(ErrorResponse {
            code: ErrorCodeWire::InvalidArgument,
            category: ErrorCategoryWire::Validation,
            message: "x".repeat(MAX_PAYLOAD_BYTES + 1),
            details: None,
            retry_after_ms: None,
        });

        let frame = build_response_frame(stream_id, true, body);

        assert!(frame.payload.len() <= MAX_PAYLOAD_BYTES);
        assert_eq!(frame.header.flags_u8() & FLAG_EOS, FLAG_EOS);
        assert_eq!(frame.header.stream_id_u32(), stream_id);
        let decoded = ResponseBody::decode(Opcode::Error, &frame.payload)
            .expect("replacement frame payload decodes");
        match decoded {
            ResponseBody::Error(error) => {
                assert_eq!(
                    error.code as u16,
                    ErrorCodeWire::from(ErrorCode::OversizePayload) as u16
                )
            }
            other => panic!("expected an error response, got {other:?}"),
        }
    }

    fn test_topology() -> Topology {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let auth_store = Arc::new(
            crate::auth::AuthStore::open(tmp.path().join("api_keys.redb"))
                .expect("open auth store"),
        );
        // Leak the tempdir into a 'static slot — we want the file alive
        // for the lifetime of the test, and the per-test `Topology` is
        // dropped at the end of the test anyway.
        std::mem::forget(tmp);
        Topology {
            boot_nonce: crate::shard::BootNonce::from_clock(),
            connection_sequence: Arc::new(std::sync::atomic::AtomicU64::new(1)),
            shards: Arc::new(Vec::new()),
            routing: Arc::new(arc_swap::ArcSwap::from_pointee(
                RoutingTable::new(1, std::collections::HashMap::new()).unwrap(),
            )),
            server_caps: Arc::new(ServerCapabilities::streaming_only(
                "brain-server/test",
                vec![AuthMethod::Token],
            )),
            request_metrics: Arc::new(crate::metrics::request::RequestMetrics::new()),
            auth_store,
        }
    }

    /// Like [`test_topology`] but with a routing table spanning
    /// `shard_count` shards, so delegated-op routing can land on a shard
    /// other than the connection's bound one.
    fn test_topology_shards(shard_count: u16) -> Topology {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let auth_store = Arc::new(
            crate::auth::AuthStore::open(tmp.path().join("api_keys.redb"))
                .expect("open auth store"),
        );
        std::mem::forget(tmp);
        Topology {
            boot_nonce: crate::shard::BootNonce::from_clock(),
            connection_sequence: Arc::new(std::sync::atomic::AtomicU64::new(1)),
            shards: Arc::new(Vec::new()),
            routing: Arc::new(arc_swap::ArcSwap::from_pointee(
                RoutingTable::new(shard_count, std::collections::HashMap::new()).unwrap(),
            )),
            server_caps: Arc::new(ServerCapabilities::streaming_only(
                "brain-server/test",
                vec![AuthMethod::Token],
            )),
            request_metrics: Arc::new(crate::metrics::request::RequestMetrics::new()),
            auth_store,
        }
    }

    fn build_hello_frame() -> Frame {
        let hello = HelloPayload {
            client_id: "tester/0.1".to_owned(),
            protocol_version: brain_protocol::connection::handshake::PROTOCOL_VERSION,
            capabilities: HelloCapabilities { streaming: true },
        };
        Frame::new(Opcode::Hello.as_u16(), FLAG_EOS, 0, hello.encode())
    }

    #[test]
    fn hello_transitions_to_awaiting_auth_and_emits_welcome() {
        let mut state = ConnState::new(true);
        let topo = test_topology();
        let action = dispatch_frame(build_hello_frame(), &mut state, &topo);
        match action {
            Action::Inline(f) => {
                assert_eq!(f.header.opcode_u16(), Opcode::Welcome.as_u16());
                assert!(matches!(state.phase, ConnPhase::AwaitingAuth));
                assert_ne!(state.connection_id, [0u8; 16]);
            }
            _ => panic!("expected Inline(WELCOME)"),
        }
    }

    #[test]
    fn op_before_auth_returns_not_authenticated() {
        let mut state = ConnState::new(true);
        let topo = test_topology();
        let _ = dispatch_frame(build_hello_frame(), &mut state, &topo);
        // Try an ENCODE while still AwaitingAuth.
        let body = RequestBody::Encode(brain_protocol::envelope::request::EncodeRequest {
            source_context: None,
            text: "hello".into(),
            session_id: 0,
            txn_id: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        });
        let frame = operation_frame(Opcode::EncodeReq.as_u16(), 1, &body);
        let action = dispatch_frame(frame, &mut state, &topo);
        match action {
            Action::Inline(f) => {
                assert_eq!(f.header.opcode_u16(), Opcode::Error.as_u16());
            }
            _ => panic!("expected Inline(ERROR)"),
        }
    }

    #[test]
    fn hello_with_unsupported_version_closes() {
        let mut state = ConnState::new(true);
        let topo = test_topology();
        let bad = HelloPayload {
            client_id: "tester".into(),
            protocol_version: 99,
            capabilities: HelloCapabilities { streaming: true },
        };
        let frame = Frame::new(Opcode::Hello.as_u16(), FLAG_EOS, 0, bad.encode());
        match dispatch_frame(frame, &mut state, &topo) {
            Action::CloseWith(f) => {
                let body = ResponseBody::decode(Opcode::Error, &f.payload).unwrap();
                assert!(matches!(
                    body,
                    ResponseBody::Error(ErrorResponse {
                        code: ErrorCodeWire::MalformedPayload,
                        ..
                    })
                ));
            }
            _ => panic!("expected CloseWith(ERROR)"),
        }
        assert!(matches!(state.phase, ConnPhase::AwaitingHello));
        assert_eq!(state.connection_id, [0; 16]);
    }

    #[test]
    fn truncated_hello_closes_before_allocating_a_connection_id() {
        let mut state = ConnState::new(true);
        let topo = test_topology();
        let mut payload = build_hello_frame().payload;
        payload.truncate(payload.len() - 1);
        let frame = Frame::new(Opcode::Hello.as_u16(), FLAG_EOS, 0, payload);

        let Action::CloseWith(reply) = dispatch_frame(frame, &mut state, &topo) else {
            panic!("expected CloseWith(ERROR)");
        };
        let body = ResponseBody::decode(Opcode::Error, &reply.payload).unwrap();
        assert!(matches!(
            body,
            ResponseBody::Error(ErrorResponse {
                code: ErrorCodeWire::MalformedPayload,
                ..
            })
        ));
        assert!(matches!(state.phase, ConnPhase::AwaitingHello));
        assert_eq!(state.connection_id, [0; 16]);
    }

    #[test]
    fn ping_round_trips_timestamps() {
        let payload = brain_protocol::envelope::request::PingRequest {
            client_timestamp_unix_nanos: 42,
        };
        let body = RequestBody::Ping(payload);
        let frame = Frame::new(Opcode::Ping.as_u16(), FLAG_EOS, 0, body.encode());
        let mut state = ConnState::new(true);
        let topo = test_topology();
        match dispatch_frame(frame, &mut state, &topo) {
            Action::Inline(f) => assert_eq!(f.header.opcode_u16(), Opcode::Pong.as_u16()),
            _ => panic!("expected Inline(PONG)"),
        }
    }

    /// HELLO with stream_id != 0 returns BadFrame and stays
    /// open.
    #[test]
    fn connection_level_opcode_rejects_nonzero_stream() {
        // HELLO payload is valid; the only violation is stream_id=1.
        let hello = build_hello_frame();
        let frame = Frame::new(Opcode::Hello.as_u16(), FLAG_EOS, 1, hello.payload);
        let mut state = ConnState::new(true);
        let topo = test_topology();
        match dispatch_frame(frame, &mut state, &topo) {
            Action::Inline(reply) => {
                assert_eq!(reply.header.opcode_u16(), Opcode::Error.as_u16());
                assert_eq!(reply.header.stream_id_u32(), 1);
            }
            _ => panic!("expected Inline(ERROR) on bad-stream HELLO"),
        }
    }

    /// Client op on even stream_id is BadFrame.
    #[test]
    fn op_stream_must_be_odd() {
        // EncodeReq on stream_id = 2 (even). The op is client-bound
        // (`is_request() == true`, `is_connection_level() == false`).
        let frame = Frame::new(Opcode::EncodeReq.as_u16(), FLAG_EOS, 2, Vec::new());
        let mut state = ConnState::new(true);
        let topo = test_topology();
        match dispatch_frame(frame, &mut state, &topo) {
            Action::Inline(reply) => {
                assert_eq!(reply.header.opcode_u16(), Opcode::Error.as_u16());
                assert_eq!(reply.header.stream_id_u32(), 2);
            }
            _ => panic!("expected Inline(ERROR) on even op stream_id"),
        }
    }

    #[test]
    fn subscribe_spaces_scope_guard() {
        let own = SpaceId::from([7u8; 16]);
        let other = [9u8; 16];
        // Allowed: a non-empty list naming only the caller's own space.
        assert!(subscribe_spaces_allowed(own, Some(&[[7u8; 16]])));
        // Rejected: None (= all), empty (= all), another space, and any
        // list that includes another space.
        assert!(!subscribe_spaces_allowed(own, None));
        assert!(!subscribe_spaces_allowed(own, Some(&[])));
        assert!(!subscribe_spaces_allowed(own, Some(&[other])));
        assert!(!subscribe_spaces_allowed(own, Some(&[[7u8; 16], other])));
    }

    /// Client op on stream_id = 0 is BadFrame.
    #[test]
    fn op_stream_must_be_nonzero() {
        let frame = Frame::new(Opcode::EncodeReq.as_u16(), FLAG_EOS, 0, Vec::new());
        let mut state = ConnState::new(true);
        let topo = test_topology();
        match dispatch_frame(frame, &mut state, &topo) {
            Action::Inline(reply) => {
                assert_eq!(reply.header.opcode_u16(), Opcode::Error.as_u16());
            }
            _ => panic!("expected Inline(ERROR) on stream_id=0 op"),
        }
    }

    #[test]
    fn subscription_space_refusal_nil_and_delegation_precedence() {
        use brain_protocol::ops::subscribe::{SubscribeRequest, SubscriptionFilter};

        let topology = test_topology();
        let subscribe = SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: None,
                kinds: None,
                similar_to: None,
                spaces: Some(vec![[0; 16]]),
                memory_ids: None,
            },
            include_history: false,
            from_cursor: None,
            max_inflight: 1,
            act_as: None,
        };
        let mut denied = subscribe.clone();
        denied.act_as = Some(brain_protocol::ActAs {
            namespace: "acme".into(),
            space: String::new(),
            subject: String::new(),
            grant: 0,
        });

        for (case, permissions, subscribe, expected) in [
            (
                "nil scope with RECALL",
                bits::RECALL,
                subscribe.clone(),
                ErrorCodeWire::SpaceRequired,
            ),
            (
                "nil scope without RECALL",
                0,
                subscribe,
                ErrorCodeWire::PermissionDenied,
            ),
            ("ungranted selector", 0, denied, ErrorCodeWire::ActAsDenied),
        ] {
            let mut state = ConnState::new(true);
            let scope = RequestScope {
                permissions,
                ..test_scope()
            };
            state.phase = ConnPhase::Established {
                bound_shard: 0,
                live_revocation: LiveRevocation::new(scope.key_hash, topology.auth_store.clone()),
                scope,
            };
            let request = RequestBody::Subscribe(subscribe);
            let frame = operation_frame(request.opcode().as_u16(), 5, &request);
            let Action::Inline(response) = dispatch_frame(frame, &mut state, &topology) else {
                panic!("{case}: expected an inline refusal without starting a subscription");
            };
            assert_eq!(response.header.stream_id_u32(), 5, "{case}");
            assert_eq!(response.header.flags_u8() & FLAG_EOS, FLAG_EOS, "{case}");
            assert_eq!(error_code_of(&response), expected as u16, "{case}");
        }
    }

    fn space_id_bytes(byte: u8) -> [u8; 16] {
        let mut a = [0u8; 16];
        a[15] = byte;
        a
    }

    fn operation_frame(opcode: u16, stream: u32, body: &RequestBody) -> Frame {
        let mut payload = Vec::new();
        RequestEnvelope::default()
            .encode_into(&mut payload)
            .unwrap();
        payload.extend(body.encode());
        Frame::new(opcode, FLAG_EOS, stream, payload)
    }

    fn encode_op_frame() -> Frame {
        let body = RequestBody::Encode(brain_protocol::envelope::request::EncodeRequest {
            source_context: None,
            text: "hello".into(),
            session_id: 0,
            txn_id: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        });
        operation_frame(Opcode::EncodeReq.as_u16(), 1, &body)
    }

    fn auth_frame(secret: Vec<u8>) -> Frame {
        let auth = AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(secret),
        };
        Frame::new(Opcode::Auth.as_u16(), FLAG_EOS, 0, auth.encode())
    }

    async fn dispatch_auth(topo: &Topology, state: &mut ConnState, secret: Vec<u8>) -> Action {
        assert!(matches!(
            dispatch_frame(build_hello_frame(), state, topo),
            Action::Inline(_)
        ));
        match dispatch_frame(auth_frame(secret), state, topo) {
            Action::Authenticate(auth) => auth.complete(state, topo).await,
            action => action,
        }
    }

    /// Drive HELLO + AUTH with `secret` and return the established state.
    async fn establish(topo: &Topology, secret: Vec<u8>) -> ConnState {
        let mut state = ConnState::new(true);
        let action = dispatch_auth(topo, &mut state, secret).await;
        assert!(
            matches!(action, Action::Inline(_)),
            "AUTH should be accepted"
        );
        assert!(matches!(state.phase, ConnPhase::Established { .. }));
        state
    }

    /// The AUTH_OK a key's secret earns.
    async fn auth_ok_for(topo: &Topology, secret: Vec<u8>) -> AuthOkPayload {
        let mut state = ConnState::new(true);
        let Action::Inline(reply) = dispatch_auth(topo, &mut state, secret).await else {
            panic!("AUTH should be accepted");
        };
        match ResponseBody::decode(Opcode::AuthOk, &reply.payload).expect("AUTH_OK decodes") {
            ResponseBody::AuthOk(auth_ok) => auth_ok,
            other => panic!("expected AUTH_OK, got {other:?}"),
        }
    }

    /// A key bound by name tells its connection that name at AUTH_OK; a key
    /// bound by storage id reports none.
    #[tokio::test]
    async fn auth_ok_names_the_space_the_key_binds() {
        let topo = test_topology();
        let name = "01a26961-64f5-7c00-bb01-0def32cfc36b";
        let named_space = *SpaceId::derive_from_string("acme", name).0.as_bytes();
        let named = topo
            .auth_store
            .mint_with_space_name(
                space_id_bytes(2),
                space_id_bytes(3),
                "acme".into(),
                named_space,
                Some(name.to_owned()),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let auth_ok = auth_ok_for(&topo, named.secret_bytes.to_vec()).await;
        assert_eq!(auth_ok.space_id, named_space);
        assert_eq!(auth_ok.space_name.as_deref(), Some(name));

        let opaque = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                space_id_bytes(3),
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let auth_ok = auth_ok_for(&topo, opaque.secret_bytes.to_vec()).await;
        assert_eq!(auth_ok.space_id, space_id_bytes(7));
        assert_eq!(auth_ok.space_name, None);
    }

    async fn dispatch_with_revocation(
        frame: Frame,
        state: &mut ConnState,
        topology: &Topology,
    ) -> Action {
        match check_request_revocation(&frame, state, topology).await {
            Some(refusal) => refusal,
            None => dispatch_frame(frame, state, topology),
        }
    }

    /// A key revoked mid-connection loses access on the next op once the
    /// live-re-check staleness window has elapsed, and the connection closes.
    #[tokio::test]
    async fn revoked_key_denied_after_window_on_live_connection() {
        let topo = test_topology();
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;

        // Within the freshly-anchored window: the op is admitted.
        match dispatch_with_revocation(encode_op_frame(), &mut state, &topo).await {
            Action::OpDispatch(_) => {}
            _ => panic!("expected OpDispatch within the re-check window"),
        }

        // Revoke mid-connection, then force the window to have elapsed.
        assert!(topo.auth_store.revoke(&minted.key_hash).unwrap());
        state.live_revocation().set_last_check(
            Instant::now()
                .checked_sub(REVOCATION_RECHECK_WINDOW * 2)
                .unwrap(),
        );

        // The next op re-looks-up the key, finds it revoked, denies, and closes.
        match dispatch_with_revocation(encode_op_frame(), &mut state, &topo).await {
            Action::CloseWith(f) => {
                assert_eq!(f.header.opcode_u16(), Opcode::Error.as_u16());
            }
            _ => panic!("expected CloseWith(ERROR) after revoke + elapsed window"),
        }
    }

    #[tokio::test]
    async fn a_caller_arriving_during_a_due_recheck_waits_for_its_verdict() {
        let topo = test_topology();
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let state = establish(&topo, minted.secret_bytes.to_vec()).await;

        assert!(topo.auth_store.revoke(&minted.key_hash).unwrap());
        let gate = state.live_revocation().clone();
        gate.set_last_check(
            Instant::now()
                .checked_sub(REVOCATION_RECHECK_WINDOW * 2)
                .unwrap(),
        );

        let first = gate.enforce_live_revocation();
        tokio::pin!(first);
        tokio::select! {
            biased;
            _ = &mut first => panic!("a due recheck answered before its read ran"),
            () = std::future::ready(()) => {}
        }

        assert!(matches!(
            gate.enforce_live_revocation().await,
            Err(LiveRevocationError::Revoked)
        ));
        assert!(matches!(first.await, Err(LiveRevocationError::Revoked)));
    }

    /// A non-revoked key keeps working across the staleness window: the
    /// re-check refreshes the timestamp and admits the op.
    #[tokio::test]
    async fn active_key_survives_window_on_live_connection() {
        let topo = test_topology();
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;

        // Force the window to have elapsed without revoking the key.
        state.live_revocation().set_last_check(
            Instant::now()
                .checked_sub(REVOCATION_RECHECK_WINDOW * 2)
                .unwrap(),
        );

        match dispatch_with_revocation(encode_op_frame(), &mut state, &topo).await {
            Action::OpDispatch(_) => {}
            _ => panic!("expected OpDispatch for an active key across the window"),
        }
        // The re-check refreshed the anchor, so the next op stays on the cheap path.
        assert!(state.live_revocation().last_check().elapsed() < REVOCATION_RECHECK_WINDOW);
    }

    /// The wire code carried by an ERROR frame.
    fn error_code_of(frame: &Frame) -> u16 {
        assert_eq!(frame.header.opcode_u16(), Opcode::Error.as_u16());
        let body = if frame.header.stream_id_u32() == 0 {
            &frame.payload
        } else {
            ResponseEnvelope::decode_prefix(&frame.payload)
                .expect("error envelope decodes")
                .1
        };
        match ResponseBody::decode(Opcode::Error, body).expect("error body decodes") {
            ResponseBody::Error(e) => e.code as u16,
            other => panic!("expected an error response, got {other:?}"),
        }
    }

    /// Drop the primary key table, so every lookup against the store fails
    /// the way an unreachable auth backend does.
    fn break_key_store(topo: &Topology) {
        topo.auth_store
            .write(|db| {
                let wtxn = db.write_txn()?;
                wtxn.delete_table(brain_metadata::tables::api_keys::API_KEYS_TABLE)?;
                wtxn.commit()?;
                Ok(())
            })
            .expect("drop the api-key table");
    }

    /// A store it cannot read leaves AUTH unable to judge the credential at
    /// all, so the server names the backend as unavailable rather than
    /// reporting a credential it never checked as rejected.
    #[tokio::test]
    async fn auth_reports_backend_unavailable_when_key_store_is_unreadable() {
        let topo = test_topology();
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        break_key_store(&topo);

        let mut state = ConnState::new(true);
        match dispatch_auth(&topo, &mut state, minted.secret_bytes.to_vec()).await {
            Action::CloseWith(f) => assert_eq!(
                error_code_of(&f),
                ErrorCodeWire::from(ErrorCode::AuthBackendUnavailable) as u16,
            ),
            _ => panic!("expected CloseWith(ERROR) when the key store is unreadable"),
        }
        assert!(!matches!(state.phase, ConnPhase::Established { .. }));
    }

    #[derive(Default)]
    struct RecordingKeyActivity {
        lookup_thread: std::sync::OnceLock<std::thread::ThreadId>,
    }

    impl KeyActivity for RecordingKeyActivity {
        fn resolve_handshake(
            self: Arc<Self>,
            _auth: &AuthPayload,
        ) -> Result<RequestScope, AuthError> {
            self.lookup_thread.set(std::thread::current().id()).unwrap();
            Ok(test_scope())
        }

        fn is_key_active(&self, _key_hash: &[u8; 32]) -> Result<bool, brain_metadata::ApiKeyError> {
            Ok(true)
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn auth_resolves_the_credential_off_the_executor() {
        let executor = std::thread::current().id();
        let topo = test_topology();
        let store = Arc::new(RecordingKeyActivity::default());
        let mut state = ConnState::new(true);
        assert!(matches!(
            dispatch_frame(build_hello_frame(), &mut state, &topo),
            Action::Inline(_)
        ));
        let Action::Authenticate(auth) = dispatch_frame(auth_frame(vec![1]), &mut state, &topo)
        else {
            panic!("expected pending AUTH");
        };
        let action = auth
            .complete_with_store(&mut state, &topo, store.clone())
            .await;
        assert_ne!(
            *store.lookup_thread.get().expect("credential resolved"),
            executor
        );
        assert!(matches!(
            action,
            Action::Inline(reply) if reply.header.opcode_u16() == Opcode::AuthOk.as_u16()
        ));
        assert!(matches!(state.phase, ConnPhase::Established { .. }));

        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                space_id_bytes(3),
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        assert!(topo.auth_store.revoke(&minted.key_hash).unwrap());
        let mut state = ConnState::new(true);
        let Action::CloseWith(reply) =
            dispatch_auth(&topo, &mut state, minted.secret_bytes.to_vec()).await
        else {
            panic!("expected CloseWith(ERROR) for a revoked key");
        };
        assert_eq!(
            error_code_of(&reply),
            ErrorCodeWire::from(ErrorCode::Unauthenticated) as u16
        );
        assert!(!matches!(state.phase, ConnPhase::Established { .. }));
    }

    /// The live re-check names the same unavailability: an established
    /// connection whose store stops answering can no longer prove its key
    /// is active, so it is denied and closed.
    #[tokio::test]
    async fn a_key_store_error_on_a_due_recheck_denies() {
        let topo = test_topology();
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;

        break_key_store(&topo);
        state.live_revocation().set_last_check(
            Instant::now()
                .checked_sub(REVOCATION_RECHECK_WINDOW * 2)
                .unwrap(),
        );

        match dispatch_with_revocation(encode_op_frame(), &mut state, &topo).await {
            Action::CloseWith(f) => assert_eq!(
                error_code_of(&f),
                ErrorCodeWire::from(ErrorCode::AuthBackendUnavailable) as u16,
            ),
            _ => panic!("expected CloseWith(ERROR) when the key store is unreadable"),
        }
    }

    #[tokio::test]
    async fn a_recheck_inside_its_window_does_not_read_the_store() {
        let key_activity = Arc::new(CountingKeyActivity::default());
        let gate = LiveRevocation::new([7; 32], key_activity.clone());
        gate.set_last_check(
            Instant::now()
                .checked_sub(REVOCATION_RECHECK_WINDOW)
                .expect("elapsed recheck window"),
        );

        gate.enforce_live_revocation().await.expect("due recheck");
        assert_eq!(key_activity.reads.load(Ordering::Relaxed), 1);
        gate.enforce_live_revocation().await.expect("fresh recheck");
        assert_eq!(key_activity.reads.load(Ordering::Relaxed), 1);
    }

    /// A TXN_COMMIT or TXN_ABORT whose act_as names a namespace on another shard, on a connection with no route for its txn, dispatches to that namespace's shard.
    #[tokio::test]
    async fn delegated_txn_commit_without_a_route_lands_on_the_act_as_shard() {
        use brain_protocol::envelope::request::{TxnAbortRequest, TxnCommitRequest};

        let topology = test_topology_shards(8);
        let routing = topology.routing.load_full();
        let bound_shard = routing.shard_for_namespace("acme");
        let namespace = (0..10_000)
            .map(|i| format!("target-ns-{i}"))
            .find(|ns| routing.shard_for_namespace(ns) != bound_shard)
            .expect("a namespace on another shard");
        let target_shard = routing.shard_for_namespace(&namespace);
        let minted = topology
            .auth_store
            .mint(
                space_id_bytes(2),
                [0; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE | bits::ACT_AS,
                vec![namespace.clone()],
                1,
            )
            .unwrap();
        let act_as = brain_protocol::ActAs {
            namespace,
            space: "space-0".into(),
            subject: String::new(),
            grant: bits::STANDARD_SPACE,
        };
        let txn_id = [0x5a; 16];
        for request in [
            RequestBody::TxnCommit(TxnCommitRequest {
                txn_id,
                act_as: Some(act_as.clone()),
            }),
            RequestBody::TxnAbort(TxnAbortRequest {
                txn_id,
                act_as: Some(act_as),
            }),
        ] {
            let mut state = establish(&topology, minted.secret_bytes.to_vec()).await;
            assert_eq!(state.txn_shards.route(&txn_id), None);
            let frame = operation_frame(request.opcode().as_u16(), 1, &request);
            let Action::OpDispatch(op) = dispatch_frame(frame, &mut state, &topology) else {
                panic!("expected dispatch for {:?}", request.opcode());
            };
            assert_eq!(op.target_shard, target_shard, "{:?}", request.opcode());
        }
    }

    /// A TXN_COMMIT act_as without the ACT_AS grant, or naming a namespace outside may_act, is refused inline with ActAsDenied and never dispatched.
    #[test]
    fn txn_commit_act_as_is_gated_like_begin() {
        use brain_protocol::envelope::request::TxnCommitRequest;

        let topology = test_topology_shards(8);
        let request = RequestBody::TxnCommit(TxnCommitRequest {
            txn_id: [0x5a; 16],
            act_as: Some(brain_protocol::ActAs {
                namespace: "target".into(),
                space: "space-0".into(),
                subject: String::new(),
                grant: bits::STANDARD_SPACE,
            }),
        });

        for (case, permissions, allowed_namespace) in [
            ("missing ACT_AS", bits::STANDARD_SPACE, "target"),
            (
                "namespace outside may_act",
                bits::STANDARD_SPACE | bits::ACT_AS,
                "other",
            ),
        ] {
            let scope = RequestScope {
                permissions,
                may_act: vec![allowed_namespace.into()],
                ..test_scope()
            };
            let mut state = ConnState::new(true);
            state.phase = ConnPhase::Established {
                bound_shard: topology
                    .routing
                    .load()
                    .shard_for_namespace(&scope.namespace),
                live_revocation: LiveRevocation::new(scope.key_hash, topology.auth_store.clone()),
                scope,
            };
            let frame = operation_frame(request.opcode().as_u16(), 1, &request);
            let Action::Inline(response) = dispatch_frame(frame, &mut state, &topology) else {
                panic!("{case}: expected inline refusal");
            };
            assert_eq!(
                error_code_of(&response),
                ErrorCodeWire::ActAsDenied as u16,
                "{case}"
            );
        }
    }

    /// A delegated TXN_BEGIN pins selector-free terminal requests to its shard.
    #[tokio::test]
    async fn delegated_txn_commit_abort_pin_to_begin_shard() {
        const SHARDS: u16 = 8;
        let topo = test_topology_shards(SHARDS);
        // A namespace lives on exactly one shard (§3a), so the shard a
        // delegated op lands on is fixed by the target NAMESPACE. Pick one
        // that is not the connection namespace's own shard, or the test
        // exercises nothing.
        let routing = topo.routing.load_full();
        let bound_namespace = "acme";
        let namespace: String = (0..10_000)
            .map(|i| format!("target-ns-{i}"))
            .find(|ns| {
                routing.shard_for_namespace(ns) != routing.shard_for_namespace(bound_namespace)
            })
            .expect("some namespace must hash to a non-bound shard across 8 shards");
        let target_shard = routing.shard_for_namespace(&namespace);

        // Mint a key that holds ACT_AS and may act as that namespace.
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                bound_namespace.into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE | bits::ACT_AS,
                vec![namespace.clone()],
                1,
            )
            .unwrap();
        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;
        let bound_shard = match &state.phase {
            ConnPhase::Established { bound_shard, .. } => *bound_shard,
            _ => panic!("not established"),
        };
        assert_eq!(
            bound_shard,
            routing.shard_for_namespace(bound_namespace),
            "AUTH must bind the connection to its key namespace's shard"
        );
        assert_ne!(
            target_shard, bound_shard,
            "test precondition: target must differ from bound shard"
        );
        let space_sel = "space-0".to_owned();

        let txn_id = [0x5a; 16];
        let act_as = brain_protocol::ActAs {
            namespace: namespace.clone(),
            space: space_sel,
            subject: String::new(),
            // Delegation has no floor: a selector that drives ordinary tenant
            // work names the standard set.
            grant: brain_metadata::api_keys::bits::STANDARD_SPACE,
        };

        // TXN_BEGIN with act_as → routes to the target space's shard and
        // records the affinity.
        let begin = RequestBody::TxnBegin(brain_protocol::envelope::request::TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: Some(act_as),
        });
        let frame = operation_frame(Opcode::TxnBegin.as_u16(), 1, &begin);
        match dispatch_frame(frame, &mut state, &topo) {
            Action::OpDispatch(op) => {
                assert_eq!(
                    op.target_shard, target_shard,
                    "TXN_BEGIN must route to the delegated target's shard"
                );
            }
            _ => panic!("expected OpDispatch for TXN_BEGIN"),
        }
        assert_eq!(state.txn_shards.route(&txn_id), Some(target_shard));

        // TXN_COMMIT carries no act_as → must be pinned to the begin shard,
        // NOT the bound shard.
        let commit = RequestBody::TxnCommit(brain_protocol::envelope::request::TxnCommitRequest {
            txn_id,
            act_as: None,
        });
        let frame = operation_frame(Opcode::TxnCommit.as_u16(), 3, &commit);
        match dispatch_frame(frame, &mut state, &topo) {
            Action::OpDispatch(op) => {
                assert_eq!(
                    op.target_shard, target_shard,
                    "TXN_COMMIT must be pinned to the shard TXN_BEGIN landed on"
                );
                assert_ne!(op.target_shard, bound_shard);
            }
            _ => panic!("expected OpDispatch for TXN_COMMIT"),
        }

        // A retried commit under the same txn_id still routes to the begin
        // shard — the affinity entry is retained so the cached replay
        // response is reachable.
        let commit = RequestBody::TxnCommit(brain_protocol::envelope::request::TxnCommitRequest {
            txn_id,
            act_as: None,
        });
        let frame = operation_frame(Opcode::TxnCommit.as_u16(), 5, &commit);
        match dispatch_frame(frame, &mut state, &topo) {
            Action::OpDispatch(op) => assert_eq!(op.target_shard, target_shard),
            _ => panic!("expected OpDispatch for retried TXN_COMMIT"),
        }

        // TXN_ABORT for the same txn is likewise pinned to the begin shard.
        let abort = RequestBody::TxnAbort(brain_protocol::envelope::request::TxnAbortRequest {
            txn_id,
            act_as: None,
        });
        let frame = operation_frame(Opcode::TxnAbort.as_u16(), 7, &abort);
        match dispatch_frame(frame, &mut state, &topo) {
            Action::OpDispatch(op) => {
                assert_eq!(
                    op.target_shard, target_shard,
                    "TXN_ABORT must be pinned to the shard TXN_BEGIN landed on"
                );
            }
            _ => panic!("expected OpDispatch for TXN_ABORT"),
        }
    }

    /// §3a's rule, stated as a test: **a namespace lives on exactly one
    /// shard, so two spaces of ONE namespace dispatch to the SAME shard.**
    ///
    /// This is the property whose absence minted byte-identical `MemoryId`s.
    /// `MemoryId` is `namespace | slot | version` with no shard and no
    /// `space_ord`, and each shard allocates arena slots from its own
    /// shard-root cursor, so two spaces of one namespace on two shards both
    /// receive slot 1 — and the cross-shard pool merge, which dedups by
    /// memory id, keeps whichever arrives first and silently drops the other
    /// space's memory. Two spaces on ONE shard draw from ONE cursor, so the
    /// slots differ and the ids differ.
    ///
    /// Asserted on the dispatcher's own routing decision, not on the routing
    /// table in isolation: the hazard was a call site that keyed on something
    /// space-derived, which a table-level test cannot see.
    #[tokio::test]
    async fn two_spaces_of_one_namespace_dispatch_to_the_same_shard() {
        use brain_core::time::{CivilDateTime, TimePrecision};

        const SHARDS: u16 = 8;
        let topo = test_topology_shards(SHARDS);
        let routing = topo.routing.load_full();
        let tenant = "acme";

        // A key in `tenant` that may also act as `tenant` (so a delegated op
        // names a second space of the SAME namespace).
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                tenant.into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE | bits::ACT_AS,
                vec![tenant.to_owned()],
                1,
            )
            .unwrap();
        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;
        let bound_shard = match &state.phase {
            ConnPhase::Established { bound_shard, .. } => *bound_shard,
            _ => panic!("not established"),
        };

        // Two space selectors whose DERIVED ids would have hashed to
        // different shards under the old space-keyed router — otherwise this
        // test does not reach the hazard it exists to pin.
        let mut pair: Option<(String, String)> = None;
        let space_hash = |sel: &str| -> u16 {
            let id = SpaceId::derive_from_string(tenant, sel);
            let h = blake3::hash(id.0.as_bytes());
            let prefix: [u8; 8] = h.as_bytes()[..8].try_into().unwrap();
            (u64::from_le_bytes(prefix) % u64::from(SHARDS)) as u16
        };
        let first = "space-0".to_owned();
        for i in 1..10_000 {
            let candidate = format!("space-{i}");
            if space_hash(&candidate) != space_hash(&first) {
                pair = Some((first.clone(), candidate));
                break;
            }
        }
        let (space_a, space_b) = pair.expect("two space selectors must hash apart across 8 shards");

        let source_context = brain_core::nodes::SourceContext::new(
            brain_core::nodes::SourceContextParts {
                created_at: Some(
                    brain_core::nodes::CreatedAt::new(
                        brain_core::time::TimePoint::Civil(
                            CivilDateTime::new(2022, 11, 11, 0, 6, 0, 0).unwrap(),
                        ),
                        TimePrecision::Minute,
                        None,
                    )
                    .unwrap(),
                ),
                creator: None,
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: Some("en-US".into()),
                region: None,
                segments: Vec::new(),
            },
            "hello",
        )
        .unwrap();
        let source_context =
            brain_protocol::ops::assertion_read::SourceContextView::from(&source_context);

        // Both spaces dispatch to the namespace's one shard.
        let mut shards_reached = std::collections::HashSet::new();
        for (stream, sel) in [(11u32, &space_a), (13, &space_b)] {
            let body = RequestBody::Encode(brain_protocol::envelope::request::EncodeRequest {
                source_context: Some(source_context.clone()),
                text: "hello".into(),
                session_id: 0,
                txn_id: None,
                act_as: Some(brain_protocol::ActAs {
                    namespace: tenant.to_owned(),
                    space: sel.clone(),
                    subject: String::new(),
                    grant: bits::STANDARD_SPACE,
                }),
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            });
            let frame = operation_frame(Opcode::EncodeReq.as_u16(), stream, &body);
            match dispatch_frame(frame, &mut state, &topo) {
                Action::OpDispatch(op) => {
                    shards_reached.insert(op.target_shard);
                    assert_eq!(op.req, body);
                }
                _ => panic!("expected OpDispatch for ENCODE on space selector {sel}"),
            }
        }
        assert_eq!(
            shards_reached.len(),
            1,
            "two spaces of namespace {tenant:?} straddled shards {shards_reached:?} — \
             §3a forbids it, and a straddling namespace mints colliding MemoryIds \
             because each shard allocates arena slots from its own cursor"
        );
        let owner = *shards_reached.iter().next().unwrap();
        assert_eq!(
            owner,
            routing.shard_for_namespace(tenant),
            "the shard both spaces reached must be the one the routing table \
             assigns to the namespace"
        );
        assert_eq!(
            owner, bound_shard,
            "the connection's bound shard is its namespace's shard, so a \
             sibling space of the same namespace needs no cross-shard hop"
        );
    }

    /// Regression: the per-connection txn→shard router must not grow without
    /// bound across many begin/commit cycles on a single long-lived (pooled)
    /// connection. Each terminal commit evicts the active entry; the retained
    /// retry window is capped at `TERMINATED_TXN_ROUTE_WINDOW`.
    #[test]
    fn txn_router_does_not_grow_unbounded_across_many_cycles() {
        let mut router = TxnShardRouter::new();
        for i in 0..100_000u32 {
            let mut txn_id = [0u8; 16];
            txn_id[..4].copy_from_slice(&i.to_le_bytes());
            assert!(router.begin(txn_id, (i % 8) as u16));
            // Confirmed terminal: the entry leaves the active tier and parks
            // in the bounded retry window.
            router.finish_begin(
                &txn_id,
                TxnRouteOutcomeKind::BeginUnconfirmed((i % 8) as u16),
            );
            router.confirm_terminated(&txn_id, (i % 8) as u16);
            assert!(
                router.len() <= TERMINATED_TXN_ROUTE_WINDOW,
                "router grew to {} entries at cycle {i} — should stay <= {}",
                router.len(),
                TERMINATED_TXN_ROUTE_WINDOW
            );
        }
        // After 100k cycles the router holds only the bounded retry window,
        // not one entry per transaction.
        assert_eq!(router.len(), TERMINATED_TXN_ROUTE_WINDOW);
    }

    /// The active tier is capped even when transactions never produce a terminal.
    #[test]
    fn active_tier_bounded_across_abandoned_begins() {
        let mut router = TxnShardRouter::new();
        for i in 0..(ACTIVE_TXN_ROUTE_CAP as u32 * 4) {
            let mut txn_id = [0u8; 16];
            txn_id[..4].copy_from_slice(&i.to_le_bytes());
            // Only ever a begin — no terminal is confirmed. Accepted until the
            // tier fills, rejected thereafter (never evicting a live route).
            let accepted = router.begin(txn_id, (i % 8) as u16);
            assert_eq!(
                accepted,
                (i as usize) < ACTIVE_TXN_ROUTE_CAP,
                "begin {i} acceptance must flip exactly at the cap"
            );
            assert!(
                router.len() <= ACTIVE_TXN_ROUTE_CAP,
                "active tier grew to {} at begin {i} — should stay <= {}",
                router.len(),
                ACTIVE_TXN_ROUTE_CAP
            );
        }
        assert_eq!(router.active.len(), ACTIVE_TXN_ROUTE_CAP);
        assert_eq!(router.terminated.len(), 0);
    }

    /// The active tier full of live routes rejects a *new* begin (never
    /// evicting a live route), still admits an idempotent re-begin of an
    /// already-active txn, and — the point of the fix — every one of the
    /// existing open transactions still routes to its own begin shard.
    #[test]
    fn active_tier_full_rejects_new_begin_and_keeps_live_routes() {
        let mut router = TxnShardRouter::new();
        // Fill the active tier to the cap with distinct open txns, each pinned
        // to a distinct-per-id shard so a misroute would be observable.
        for i in 0..(ACTIVE_TXN_ROUTE_CAP as u32) {
            let mut txn_id = [0u8; 16];
            txn_id[..4].copy_from_slice(&i.to_le_bytes());
            assert!(
                router.begin(txn_id, (i % 8) as u16),
                "begin {i} must be accepted while the tier is below the cap"
            );
        }
        assert_eq!(router.active.len(), ACTIVE_TXN_ROUTE_CAP);

        // A brand-new txn is rejected — the tier is full of live routes.
        let fresh = [0xFE; 16];
        assert!(
            !router.begin(fresh, 1),
            "a new begin at the cap must be rejected, not admitted by eviction"
        );
        assert_eq!(
            router.route(&fresh),
            None,
            "the rejected begin left no route"
        );
        assert_eq!(router.active.len(), ACTIVE_TXN_ROUTE_CAP);

        // A re-begin of an active txn can share its route slot.
        let mut existing = [0u8; 16];
        existing[..4].copy_from_slice(&0u32.to_le_bytes());
        assert!(
            router.begin(existing, 0),
            "re-begin of an active txn must be accepted (no growth)"
        );
        assert_eq!(router.active.len(), ACTIVE_TXN_ROUTE_CAP);

        // Every existing open txn still resolves to its own begin shard — none
        // was evicted to admit the (rejected) new begin.
        for i in 0..(ACTIVE_TXN_ROUTE_CAP as u32) {
            let mut txn_id = [0u8; 16];
            txn_id[..4].copy_from_slice(&i.to_le_bytes());
            assert_eq!(
                router.route(&txn_id),
                Some((i % 8) as u16),
                "live txn {i} must still route to its begin shard after a rejected begin"
            );
        }
    }

    /// End-to-end at the dispatcher: once the connection's active tier is full,
    /// a fresh `TXN_BEGIN` is rejected with `TransactionLimitExceeded` (a
    /// structured error, not a panic and not a misroute), while a `TXN_COMMIT`
    /// for an already-open txn still routes to that txn's begin shard.
    #[tokio::test]
    async fn txn_begin_rejected_with_transaction_limit_at_cap() {
        let topo = test_topology_shards(8);
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;
        let bound_shard = match &state.phase {
            ConnPhase::Established { bound_shard, .. } => *bound_shard,
            _ => panic!("not established"),
        };

        // Pre-fill the active tier to the cap with non-delegated open txns (all
        // pinned to the bound shard, as a real non-act_as begin would be).
        let mut first_open = [0u8; 16];
        first_open[..4].copy_from_slice(&0u32.to_le_bytes());
        for i in 0..(ACTIVE_TXN_ROUTE_CAP as u32) {
            let mut txn_id = [0u8; 16];
            txn_id[..4].copy_from_slice(&i.to_le_bytes());
            assert!(state.txn_shards.begin(txn_id, bound_shard));
        }

        // A fresh begin over the wire is rejected with a structured error.
        let begin = RequestBody::TxnBegin(brain_protocol::envelope::request::TxnBeginRequest {
            txn_id: [0xFE; 16],
            timeout_seconds: 30,
            act_as: None,
        });
        let frame = operation_frame(Opcode::TxnBegin.as_u16(), 1, &begin);
        match dispatch_frame(frame, &mut state, &topo) {
            Action::Inline(reply) => {
                assert_eq!(reply.header.opcode_u16(), Opcode::Error.as_u16());
                match ResponseBody::decode(
                    Opcode::Error,
                    ResponseEnvelope::decode_prefix(&reply.payload).unwrap().1,
                ) {
                    Ok(ResponseBody::Error(e)) => assert_eq!(
                        e.code as u16,
                        ErrorCodeWire::from(ErrorCode::TransactionLimitExceeded) as u16,
                        "a begin at the cap must fail as TransactionLimitExceeded"
                    ),
                    other => panic!("expected an Error body, got {other:?}"),
                }
            }
            _ => panic!("expected an Inline error rejecting the over-cap begin"),
        }
        // The rejected begin recorded no route.
        assert_eq!(state.txn_shards.route(&[0xFE; 16]), None);
        assert_eq!(state.txn_shards.active.len(), ACTIVE_TXN_ROUTE_CAP);

        // A commit for a still-open txn is unaffected — it routes to that txn's
        // begin shard, never misrouted or dropped.
        let commit = RequestBody::TxnCommit(brain_protocol::envelope::request::TxnCommitRequest {
            act_as: None,
            txn_id: first_open,
        });
        let frame = operation_frame(Opcode::TxnCommit.as_u16(), 3, &commit);
        match dispatch_frame(frame, &mut state, &topo) {
            Action::OpDispatch(op) => assert_eq!(
                op.target_shard, bound_shard,
                "an open txn's commit must still route to its begin shard"
            ),
            _ => panic!("expected OpDispatch for a live txn's commit"),
        }
    }

    #[tokio::test]
    async fn txn_route_begin_store_full_refusals_release_capacity() {
        let topo = test_topology_shards(8);
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;
        let begin_frame = |txn_id| {
            let begin = RequestBody::TxnBegin(brain_protocol::envelope::request::TxnBeginRequest {
                txn_id,
                timeout_seconds: 30,
                act_as: None,
            });
            operation_frame(Opcode::TxnBegin.as_u16(), 1, &begin)
        };

        for i in 0..ACTIVE_TXN_ROUTE_CAP {
            let txn_id = (i as u128).to_le_bytes();
            let Action::OpDispatch(op) = dispatch_frame(begin_frame(txn_id), &mut state, &topo)
            else {
                panic!("expected BEGIN dispatch at refusal {i}");
            };
            let outcome = classify_txn_route_outcome(
                TxnReqKind::Begin(txn_id, op.target_shard),
                &Err(DispatchError::Op(brain_ops::error::OpError::TxnStoreFull)),
            )
            .unwrap();
            state.txn_shards.apply_outcome(outcome);
            assert_eq!(state.txn_shards.len(), 0);
        }

        assert!(matches!(
            dispatch_frame(begin_frame([0xff; 16]), &mut state, &topo),
            Action::OpDispatch(_)
        ));
    }

    #[test]
    fn txn_route_begin_transient_error_retains_route_and_settles_attempt() {
        for error in [
            DispatchError::Op(brain_ops::error::OpError::Overloaded("busy".into())),
            DispatchError::Op(brain_ops::error::OpError::Internal("fault".into())),
            DispatchError::ShardDisconnected,
        ] {
            let mut router = TxnShardRouter::new();
            let txn_id = [0x33; 16];
            assert!(router.begin(txn_id, 4));
            router.apply_outcome(
                classify_txn_route_outcome(TxnReqKind::Begin(txn_id, 4), &Err(error)).unwrap(),
            );
            assert_eq!(router.active[&txn_id].pending_begins, 0);
            assert!(router.begin(txn_id, 5));
            router.reject_begin(&txn_id);
            assert_eq!(router.route(&txn_id), Some(4));
            assert_eq!(router.active[&txn_id].pending_begins, 0);
        }
    }

    #[test]
    fn txn_route_begin_same_id_success_survives_rejection_in_both_orders() {
        for reject_first in [true, false] {
            let mut router = TxnShardRouter::new();
            let txn_id = [0x33; 16];
            assert!(router.begin(txn_id, 4));
            assert!(router.begin(txn_id, 5));
            let rejected = classify_txn_route_outcome(
                TxnReqKind::Begin(txn_id, 5),
                &Err(DispatchError::Op(brain_ops::error::OpError::TxnStoreFull)),
            )
            .unwrap();
            let succeeded = classify_txn_route_outcome(
                TxnReqKind::Begin(txn_id, 4),
                &Ok(brain_ops::DispatchOutcome::Single(ResponseBody::TxnBegin(
                    brain_protocol::envelope::response::TxnBeginResponse {
                        txn_id,
                        timeout_seconds: 30,
                        started_at_unix_nanos: 1,
                    },
                ))),
            )
            .unwrap();
            let outcomes = if reject_first {
                [rejected, succeeded]
            } else {
                [succeeded, rejected]
            };
            for outcome in outcomes {
                router.apply_outcome(outcome);
                assert!(router.route(&txn_id).is_some());
            }
            assert_eq!(router.route(&txn_id), Some(4));
            assert_eq!(router.active[&txn_id].pending_begins, 0);
        }
    }

    #[tokio::test]
    async fn txn_route_begin_cross_shard_success_survives_old_terminal_in_both_orders() {
        use brain_protocol::envelope::{
            request::{TxnAbortRequest, TxnBeginRequest, TxnCommitRequest},
            response::{TxnAbortResponse, TxnBeginResponse, TxnCommitResponse},
        };

        let topo = test_topology_shards(8);
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let txn_id = [0x33; 16];
        let begin = RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        });
        let begin_succeeded = |shard| {
            classify_txn_route_outcome(
                txn_req_kind(&begin, shard).unwrap(),
                &Ok(brain_ops::DispatchOutcome::Single(ResponseBody::TxnBegin(
                    TxnBeginResponse {
                        txn_id,
                        timeout_seconds: 30,
                        started_at_unix_nanos: 1,
                    },
                ))),
            )
            .unwrap()
        };
        let commit = RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        });
        let abort = RequestBody::TxnAbort(TxnAbortRequest {
            txn_id,
            act_as: None,
        });
        for (opcode, request, response) in [
            (
                Opcode::TxnCommit,
                &commit,
                ResponseBody::TxnCommit(TxnCommitResponse {
                    txn_id,
                    committed_at_unix_nanos: 1,
                    operations_applied: 0,
                }),
            ),
            (
                Opcode::TxnAbort,
                &abort,
                ResponseBody::TxnAbort(TxnAbortResponse {
                    txn_id,
                    operations_discarded: 0,
                }),
            ),
        ] {
            for terminal_first in [true, false] {
                let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;
                let dispatch_terminal =
                    |state: &mut ConnState, opcode: Opcode, req: &RequestBody| {
                        let frame = operation_frame(opcode.as_u16(), 3, req);
                        let Action::OpDispatch(op) = dispatch_frame(frame, state, &topo) else {
                            panic!("expected terminal dispatch");
                        };
                        op
                    };
                let confirmed_terminal = |op: &OpDispatch| {
                    classify_txn_route_outcome(
                        txn_req_kind(&op.req, op.target_shard).unwrap(),
                        &Ok(brain_ops::DispatchOutcome::Single(response.clone())),
                    )
                    .unwrap()
                };

                assert!(state.txn_shards.begin(txn_id, 4));
                state.txn_shards.apply_outcome(begin_succeeded(4));
                let old_terminal = dispatch_terminal(&mut state, opcode, request);
                assert_eq!(old_terminal.target_shard, 4);
                assert!(state.txn_shards.begin(txn_id, 5));
                let terminal = confirmed_terminal(&old_terminal);
                let succeeded = begin_succeeded(5);
                let outcomes = if terminal_first {
                    [terminal, succeeded]
                } else {
                    [succeeded, terminal]
                };
                for outcome in outcomes {
                    state.txn_shards.apply_outcome(outcome);
                }

                assert_eq!(state.txn_shards.route(&txn_id), Some(5));
                assert!(state.txn_shards.active.contains_key(&txn_id));
                assert_eq!(state.txn_shards.active[&txn_id].pending_begins, 0);
                let next_commit = dispatch_terminal(&mut state, Opcode::TxnCommit, &commit);
                let next_abort = dispatch_terminal(&mut state, Opcode::TxnAbort, &abort);
                assert_eq!(next_commit.target_shard, 5);
                assert_eq!(next_abort.target_shard, 5);

                assert!(state.txn_shards.begin(txn_id, 5));
                let current_terminal = match opcode {
                    Opcode::TxnCommit => next_commit,
                    Opcode::TxnAbort => next_abort,
                    _ => unreachable!(),
                };
                state
                    .txn_shards
                    .apply_outcome(confirmed_terminal(&current_terminal));
                state.txn_shards.apply_outcome(begin_succeeded(5));
                assert!(!state.txn_shards.active.contains_key(&txn_id));
                assert_eq!(state.txn_shards.terminated.get(&txn_id), Some(&5));
                assert_eq!(
                    dispatch_terminal(&mut state, opcode, request).target_shard,
                    5
                );
            }
        }
    }

    #[tokio::test]
    async fn txn_route_begin_outcome_matrix_follows_latest_begin() {
        use brain_ops::{error::OpError, DispatchOutcome};
        use brain_protocol::envelope::{
            request::{TxnAbortRequest, TxnBeginRequest, TxnCommitRequest},
            response::{TxnAbortResponse, TxnBeginResponse, TxnCommitResponse},
        };

        #[derive(Clone, Copy, Debug)]
        enum BeginResult {
            Success,
            Transient,
            Drop,
            Rejected,
        }

        let topo = test_topology_shards(8);
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let txn_id = [0x33; 16];
        let begin = RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        });
        let begin_success = || {
            Ok(DispatchOutcome::Single(ResponseBody::TxnBegin(
                TxnBeginResponse {
                    txn_id,
                    timeout_seconds: 30,
                    started_at_unix_nanos: 1,
                },
            )))
        };
        let commit = RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        });
        let abort = RequestBody::TxnAbort(TxnAbortRequest {
            txn_id,
            act_as: None,
        });
        let dispatch = |state: &mut ConnState, opcode: Opcode, req: &RequestBody, cell: &str| {
            let frame = operation_frame(opcode.as_u16(), 1, req);
            let Action::OpDispatch(op) = dispatch_frame(frame, state, &topo) else {
                panic!("{cell}: expected transaction dispatch");
            };
            op
        };
        let dispatch_begin = |state: &mut ConnState, shard, cell: &str| {
            let ConnPhase::Established { bound_shard, .. } = &mut state.phase else {
                panic!("{cell}: expected established connection");
            };
            *bound_shard = shard;
            let op = dispatch(state, Opcode::TxnBegin, &begin, cell);
            assert_eq!(op.target_shard, shard, "{cell}: BEGIN target");
            op
        };
        let classify = |op: &OpDispatch, result, cell: &str| {
            let kind = txn_req_kind(&op.req, op.target_shard)
                .unwrap_or_else(|| panic!("{cell}: expected transaction request"));
            classify_txn_route_outcome(kind, &result)
                .unwrap_or_else(|| panic!("{cell}: expected route outcome"))
        };
        let check_route = |state: &mut ConnState, shard: u16, active: bool, cell: &str| {
            let router = &state.txn_shards;
            let route = router.active.get(&txn_id);
            assert_eq!(router.route(&txn_id), Some(shard), "{cell}: route");
            assert_eq!(route.is_some(), active, "{cell}: active");
            assert_eq!(
                route.map_or(0, |route| route.pending_begins),
                0,
                "{cell}: pending BEGINs"
            );
            if !active {
                assert_eq!(
                    router.terminated.get(&txn_id),
                    Some(&shard),
                    "{cell}: replay"
                );
            }
            let ConnPhase::Established { bound_shard, .. } = &mut state.phase else {
                panic!("{cell}: expected established connection");
            };
            *bound_shard = 7;
            for (opcode, request) in [(Opcode::TxnCommit, &commit), (Opcode::TxnAbort, &abort)] {
                assert_eq!(
                    dispatch(state, opcode, request, cell).target_shard,
                    shard,
                    "{cell}: next {opcode:?} target"
                );
            }
        };

        for (opcode, request, response) in [
            (
                Opcode::TxnCommit,
                &commit,
                ResponseBody::TxnCommit(TxnCommitResponse {
                    txn_id,
                    committed_at_unix_nanos: 1,
                    operations_applied: 0,
                }),
            ),
            (
                Opcode::TxnAbort,
                &abort,
                ResponseBody::TxnAbort(TxnAbortResponse {
                    txn_id,
                    operations_discarded: 0,
                }),
            ),
        ] {
            for new_shard in [4, 5] {
                for result in [
                    BeginResult::Success,
                    BeginResult::Transient,
                    BeginResult::Drop,
                    BeginResult::Rejected,
                ] {
                    for terminal_first in [true, false] {
                        let cell = format!("{opcode:?}, BEGIN on {new_shard} {result:?}, terminal_first={terminal_first}");
                        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;
                        let old_begin = dispatch_begin(&mut state, 4, &cell);
                        state.txn_shards.apply_outcome(classify(
                            &old_begin,
                            begin_success(),
                            &cell,
                        ));
                        let old_terminal = dispatch(&mut state, opcode, request, &cell);
                        assert_eq!(old_terminal.target_shard, 4, "{cell}: old terminal target");
                        let new_begin = dispatch_begin(&mut state, new_shard, &cell);

                        let terminal = || {
                            classify(
                                &old_terminal,
                                Ok(DispatchOutcome::Single(response.clone())),
                                &cell,
                            )
                        };
                        if terminal_first {
                            state.txn_shards.apply_outcome(terminal());
                        }
                        let outcome = match result {
                            BeginResult::Success => classify(&new_begin, begin_success(), &cell),
                            BeginResult::Transient => {
                                classify(&new_begin, Err(DispatchError::ShardDisconnected), &cell)
                            }
                            BeginResult::Drop => {
                                let (tx, rx) = flume::unbounded();
                                run_op_dispatch(new_begin, Arc::new(Vec::new()), Some(tx)).await;
                                let outcome = rx.try_recv().unwrap_or_else(|error| {
                                    panic!("{cell}: expected drop outcome, got {error}")
                                });
                                assert!(rx.try_recv().is_err(), "{cell}: duplicate drop outcome");
                                outcome
                            }
                            BeginResult::Rejected => classify(
                                &new_begin,
                                Err(DispatchError::Op(OpError::TxnStoreFull)),
                                &cell,
                            ),
                        };
                        state.txn_shards.apply_outcome(outcome);
                        if !terminal_first {
                            state.txn_shards.apply_outcome(terminal());
                        }

                        let active = new_shard == 5 && !matches!(result, BeginResult::Rejected);
                        check_route(&mut state, if active { 5 } else { 4 }, active, &cell);
                    }
                }
            }
        }

        let cell = "overlapping BEGINs with stale transient outcome";
        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;
        let old_begin = dispatch_begin(&mut state, 4, cell);
        let new_begin = dispatch_begin(&mut state, 5, cell);
        state
            .txn_shards
            .apply_outcome(classify(&new_begin, begin_success(), cell));
        state.txn_shards.apply_outcome(classify(
            &old_begin,
            Err(DispatchError::ShardDisconnected),
            cell,
        ));
        check_route(&mut state, 5, true, cell);
    }

    #[test]
    fn txn_route_begin_local_rejection_releases_attempt_at_cap() {
        let mut router = TxnShardRouter::new();
        let txn_id = [0x33; 16];
        for _ in 0..ACTIVE_TXN_ROUTE_CAP {
            assert!(router.begin(txn_id, 4));
        }
        assert!(!router.begin(txn_id, 4));
        for _ in 1..ACTIVE_TXN_ROUTE_CAP {
            router.reject_begin(&txn_id);
            assert_eq!(router.route(&txn_id), Some(4));
        }
        router.reject_begin(&txn_id);
        assert_eq!(router.len(), 0);
    }

    #[test]
    fn txn_route_begin_pending_rejection_settles_after_terminal_confirmation() {
        let mut router = TxnShardRouter::new();
        let txn_id = [0x33; 16];
        assert!(router.begin(txn_id, 4));
        router.finish_begin(&txn_id, TxnRouteOutcomeKind::BeginSucceeded(4));
        assert!(router.begin(txn_id, 5));

        router.confirm_terminated(&txn_id, 4);
        assert_eq!(router.active[&txn_id].pending_begins, 1);
        router.reject_begin(&txn_id);
        assert!(router.active.is_empty());
        assert_eq!(router.terminated.get(&txn_id), Some(&4));
    }

    #[tokio::test]
    async fn txn_route_begin_unreachable_shard_settles_attempt() {
        let mut router = TxnShardRouter::new();
        let txn_id = [0x33; 16];
        assert!(router.begin(txn_id, 4));
        let topology = test_topology();
        let op = OpDispatch {
            auth_store: topology.auth_store.clone(),
            refusal_id: ServerRequestId(1),
            metadata: RequestEnvelope::default(),
            clock: StageClock::start(),
            counts: Arc::new(crate::metrics::request::RequestMetrics::new()),
            stream_id: 3,
            req: RequestBody::TxnBegin(brain_protocol::envelope::request::TxnBeginRequest {
                txn_id,
                timeout_seconds: 30,
                act_as: None,
            }),
            target_shard: 4,
            scope: test_scope(),
            connection_id: [0u8; 16],
            transport_confidential: true,
            act_as: None,
        };
        let (tx, rx) = flume::unbounded();
        let frames = run_op_dispatch(op, Arc::new(Vec::new()), Some(tx)).await;
        let ResponseBody::Error(error) = ResponseBody::decode(
            Opcode::Error,
            ResponseEnvelope::decode_prefix(&frames[0].payload)
                .unwrap()
                .1,
        )
        .unwrap() else {
            panic!("expected a shard-unavailable error");
        };
        assert_eq!(error.code as u16, ErrorCodeWire::ShardUnavailable as u16);
        router.apply_outcome(rx.try_recv().unwrap());
        assert!(rx.try_recv().is_err());
        assert_eq!(router.route(&txn_id), Some(4));
        assert_eq!(router.active[&txn_id].pending_begins, 0);
    }

    #[test]
    fn txn_route_begin_store_full_matches_overloaded_wire_frame() {
        use brain_ops::error::OpError;

        let refused = error_frame_from_op_error(Opcode::TxnBegin, 7, &OpError::TxnStoreFull);
        let overloaded = error_frame_from_op_error(
            Opcode::TxnBegin,
            7,
            &OpError::Overloaded("transaction store capacity reached".into()),
        );
        assert_eq!(refused.encode(), overloaded.encode());
        let ResponseBody::Error(error) =
            ResponseBody::decode(Opcode::Error, &refused.payload).unwrap()
        else {
            panic!("expected an overload error");
        };
        assert_eq!(error.code as u16, ErrorCodeWire::Overloaded as u16);
        assert_eq!(error.retry_after_ms, Some(1000));
    }

    /// A not-found with no code of its own, such as a schema read on a space
    /// that declared none, reaches the wire in the NotFound category under the
    /// generic `MemoryNotFound`, with a message naming what was missing.
    #[test]
    fn an_untagged_not_found_reaches_the_wire_as_not_found() {
        use brain_ops::error::OpError;

        let missing = OpError::NotFound {
            what: "schema",
            detail: "no active schema for namespace \"acme\"".into(),
        };
        let frame = error_frame_from_op_error(Opcode::SchemaGetReq, 3, &missing);
        let ResponseBody::Error(error) =
            ResponseBody::decode(Opcode::Error, &frame.payload).unwrap()
        else {
            panic!("expected a not-found error");
        };
        assert_eq!(error.code as u16, ErrorCodeWire::MemoryNotFound as u16);
        assert_eq!(error.category as u8, ErrorCategoryWire::NotFound as u8);
        assert!(
            error.message.starts_with("schema not found"),
            "{}",
            error.message
        );
    }

    /// A space write refused as backpressure reaches the wire as Overloaded
    /// carrying the space's own retry estimate, not the default hint.
    #[test]
    fn space_backpressure_carries_retry_after() {
        use brain_ops::error::{BackpressureCause, OpError};

        for (cause, retry) in [
            (BackpressureCause::QueueFull, 250),
            (BackpressureCause::QueueDeadline, 40),
            (BackpressureCause::ResidencyFull, 3_000),
            (BackpressureCause::Busy, 1000),
        ] {
            let refused = OpError::SpaceWriteBackpressure {
                cause,
                retry_after_ms: std::num::NonZeroU32::new(retry).unwrap(),
            };
            let frame = error_frame_from_op_error(Opcode::EncodeReq, 9, &refused);
            let ResponseBody::Error(error) =
                ResponseBody::decode(Opcode::Error, &frame.payload).unwrap()
            else {
                panic!("expected an overload error");
            };
            assert_eq!(
                error.code as u16,
                ErrorCodeWire::Overloaded as u16,
                "{cause:?}"
            );
            assert_eq!(error.retry_after_ms, Some(retry), "{cause:?}");
            assert_eq!(error.message, refused.to_string());
        }
    }

    /// FIX (1): a still-active route survives the terminal churn of *other*
    /// transactions. This is the exact regression: a commit dispatched but not
    /// confirmed (lost / timed-out / rejected before the shard applied it) left
    /// its route in the small terminated window, where 256 later terminals of
    /// unrelated txns evicted it — so a retry misrouted to the bound shard and
    /// hit `TxnNotFound`. With demotion gated on a confirmed terminal, an
    /// unconfirmed route stays in the active tier, untouched by that churn.
    #[test]
    fn active_route_survives_terminal_churn_of_other_txns() {
        let mut router = TxnShardRouter::new();
        let a = [0xAA; 16];
        assert!(router.begin(a, 5));

        // Many other transactions begin and confirm-terminate, filling and
        // churning the bounded retry window several times over.
        for i in 0..(TERMINATED_TXN_ROUTE_WINDOW as u32 * 3) {
            let mut txn_id = [0u8; 16];
            txn_id[..4].copy_from_slice(&i.to_le_bytes());
            txn_id[15] = 0xBB; // keep distinct from `a`
            assert!(router.begin(txn_id, 6));
            router.finish_begin(&txn_id, TxnRouteOutcomeKind::BeginUnconfirmed(6));
            router.confirm_terminated(&txn_id, 6);
        }

        // `a` was never confirmed terminal, so its route is still resolvable.
        assert_eq!(
            router.route(&a),
            Some(5),
            "an unconfirmed route must survive churn of other terminals"
        );
        assert!(router.active.contains_key(&a));
    }

    /// A committed txn's route survives one commit into the bounded retry
    /// window so an idempotent delegated retry still pins to the begin shard;
    /// the active tier no longer holds it.
    #[test]
    fn txn_route_survives_commit_into_retry_window() {
        let mut router = TxnShardRouter::new();
        let txn_id = [0x11; 16];
        assert!(router.begin(txn_id, 5));
        assert_eq!(router.route(&txn_id), Some(5));
        router.finish_begin(&txn_id, TxnRouteOutcomeKind::BeginUnconfirmed(5));
        router.confirm_terminated(&txn_id, 5);
        // Retry after terminal still routes home (from the retry window).
        assert_eq!(router.route(&txn_id), Some(5));
        // But the entry no longer occupies the active tier.
        assert_eq!(router.active.len(), 0);
        assert_eq!(router.terminated.len(), 1);
    }

    /// The retry window evicts oldest-first, so a route pushed out of the
    /// window no longer resolves while recent ones still do.
    #[test]
    fn txn_retry_window_evicts_oldest_first() {
        let mut router = TxnShardRouter::new();
        // Fill the window plus one, all begun-then-terminated.
        for i in 0..=(TERMINATED_TXN_ROUTE_WINDOW as u32) {
            let mut txn_id = [0u8; 16];
            txn_id[..4].copy_from_slice(&i.to_le_bytes());
            assert!(router.begin(txn_id, 3));
            router.finish_begin(&txn_id, TxnRouteOutcomeKind::BeginUnconfirmed(3));
            router.confirm_terminated(&txn_id, 3);
        }
        // The very first txn was evicted; the last remains.
        let mut first = [0u8; 16];
        first[..4].copy_from_slice(&0u32.to_le_bytes());
        let mut last = [0u8; 16];
        last[..4].copy_from_slice(&(TERMINATED_TXN_ROUTE_WINDOW as u32).to_le_bytes());
        assert_eq!(router.route(&first), None, "oldest entry must be evicted");
        assert_eq!(router.route(&last), Some(3), "newest entry must survive");
        assert_eq!(router.len(), TERMINATED_TXN_ROUTE_WINDOW);
    }

    /// A commit for a txn_id this connection never began falls through to
    /// the bound shard (no affinity entry) — unchanged prior behavior.
    #[tokio::test]
    async fn unknown_txn_commit_falls_through_to_bound_shard() {
        const SHARDS: u16 = 8;
        let topo = test_topology_shards(SHARDS);
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;
        let bound_shard = match &state.phase {
            ConnPhase::Established { bound_shard, .. } => *bound_shard,
            _ => panic!("not established"),
        };
        let commit = RequestBody::TxnCommit(brain_protocol::envelope::request::TxnCommitRequest {
            act_as: None,
            txn_id: [0x11; 16],
        });
        let frame = operation_frame(Opcode::TxnCommit.as_u16(), 1, &commit);
        match dispatch_frame(frame, &mut state, &topo) {
            Action::OpDispatch(op) => assert_eq!(op.target_shard, bound_shard),
            _ => panic!("expected OpDispatch"),
        }
    }

    /// Unknown opcode returns BadOpcode but the connection stays
    /// open (Action::Inline, not CloseWith).
    #[test]
    fn unknown_opcode_stays_open() {
        // 0xAA is not in the Opcode enum.
        let frame = Frame::new(0xAA, 0, 7, Vec::new());
        let mut state = ConnState::new(true);
        let topo = test_topology();
        match dispatch_frame(frame, &mut state, &topo) {
            Action::Inline(reply) => {
                assert_eq!(
                    reply.header.opcode_u16(),
                    Opcode::Error.as_u16(),
                    "expected an Error frame"
                );
                assert_eq!(
                    reply.header.stream_id_u32(),
                    7,
                    "error should be on the offending stream id"
                );
            }
            Action::CloseWith(_) => panic!("connection closed on unknown opcode"),
            _ => panic!("expected Action::Inline(ERROR)"),
        }
    }

    fn test_scope() -> RequestScope {
        RequestScope {
            space_id: SpaceId::from([0u8; 16]),
            org_id: [0u8; 16],
            user_id: [0u8; 16],
            namespace: "acme".to_owned(),
            space_name: None,
            permissions: 0,
            may_act: Vec::new(),
            key_hash: [0u8; 32],
            key_id: brain_metadata::api_keys::KeyId::derive(&[0; 32]),
        }
    }

    #[test]
    fn space_list_key_name_is_carried_only_for_the_bound_effective_scope() {
        let bound_name = "service:worker";
        let bound_id = SpaceId::derive_from_string("acme", bound_name);
        let mut scope = test_scope();
        scope.space_id = bound_id;
        scope.space_name = Some(bound_name.to_owned());

        let same_scope = scope
            .to_effective_caller(
                &brain_protocol::ActAs {
                    namespace: "acme".into(),
                    space: String::new(),
                    subject: String::new(),
                    grant: 0,
                },
                [1; 16],
            )
            .expect("empty selector retains same-namespace bound scope");
        assert_eq!(same_scope.space_id, bound_id);
        assert_eq!(same_scope.space_string, bound_name);

        let mut opaque_scope = scope.clone();
        opaque_scope.space_name = None;
        assert!(opaque_scope.to_caller([1; 16]).space_string.is_empty());

        let other_namespace = scope
            .to_effective_caller(
                &brain_protocol::ActAs {
                    namespace: "other".into(),
                    space: String::new(),
                    subject: String::new(),
                    grant: 0,
                },
                [1; 16],
            )
            .expect("valid explicit namespace");
        assert_eq!(other_namespace.namespace, "other");
        assert!(other_namespace.space_string.is_empty());

        let explicit_other_space = scope
            .to_effective_caller(
                &brain_protocol::ActAs {
                    namespace: "other".into(),
                    space: "target:space".into(),
                    subject: String::new(),
                    grant: 0,
                },
                [1; 16],
            )
            .expect("valid explicit target space");
        assert_eq!(explicit_other_space.space_string, "target:space");
        assert_ne!(explicit_other_space.space_string, bound_name);
    }

    /// Dispatching a `TXN_COMMIT` must NOT demote the route at dispatch time.
    /// Running `terminate()` synchronously here parks the route in the small
    /// retry window before the terminal outcome is known; the route stays in
    /// the active tier until the shard confirms the terminal.
    #[tokio::test]
    async fn txn_commit_dispatch_does_not_demote_route() {
        let topo = test_topology_shards(8);
        let minted = topo
            .auth_store
            .mint(
                space_id_bytes(2),
                [0u8; 16],
                "acme".into(),
                space_id_bytes(7),
                bits::STANDARD_SPACE,
                Vec::new(),
                1,
            )
            .unwrap();
        let mut state = establish(&topo, minted.secret_bytes.to_vec()).await;
        let txn_id = [0x7e; 16];

        let begin = RequestBody::TxnBegin(brain_protocol::envelope::request::TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        });
        let frame = operation_frame(Opcode::TxnBegin.as_u16(), 1, &begin);
        assert!(matches!(
            dispatch_frame(frame, &mut state, &topo),
            Action::OpDispatch(_)
        ));
        assert!(state.txn_shards.active.contains_key(&txn_id));

        let commit = RequestBody::TxnCommit(brain_protocol::envelope::request::TxnCommitRequest {
            txn_id,
            act_as: None,
        });
        let frame = operation_frame(Opcode::TxnCommit.as_u16(), 3, &commit);
        assert!(matches!(
            dispatch_frame(frame, &mut state, &topo),
            Action::OpDispatch(_)
        ));
        assert!(
            state.txn_shards.active.contains_key(&txn_id),
            "route must stay active until the terminal is confirmed"
        );
        assert_eq!(
            state.txn_shards.terminated.len(),
            0,
            "the commit dispatch must not demote the route into the retry window"
        );

        let shard = state.txn_shards.route(&txn_id).unwrap();
        state
            .txn_shards
            .finish_begin(&txn_id, TxnRouteOutcomeKind::BeginUnconfirmed(shard));
        // Only the confirmed terminal (reported by the per-op task) demotes it.
        state.txn_shards.apply_outcome(TxnRouteOutcome {
            txn_id,
            kind: TxnRouteOutcomeKind::ConfirmedTerminal(shard),
        });
        assert!(!state.txn_shards.active.contains_key(&txn_id));
        assert!(
            state.txn_shards.route(&txn_id).is_some(),
            "a confirmed terminal keeps the route reachable in the retry window"
        );
    }

    /// FIX (1): a commit that never reaches a shard (here the target shard is
    /// out of range) reports no confirmed terminal, so its route is left active
    /// for a retry rather than being dropped.
    #[tokio::test]
    async fn commit_that_never_reaches_shard_reports_no_terminal() {
        let (tx, rx) = flume::unbounded::<TxnRouteOutcome>();
        let topology = test_topology();
        let op = OpDispatch {
            auth_store: topology.auth_store.clone(),
            refusal_id: ServerRequestId(1),
            metadata: RequestEnvelope::default(),
            clock: StageClock::start(),
            counts: Arc::new(crate::metrics::request::RequestMetrics::new()),
            stream_id: 3,
            req: RequestBody::TxnCommit(brain_protocol::envelope::request::TxnCommitRequest {
                act_as: None,
                txn_id: [0x9c; 16],
            }),
            target_shard: 0,
            scope: test_scope(),
            connection_id: [0u8; 16],
            transport_confidential: true,
            act_as: None,
        };
        // Empty shard vec → target shard 0 is out of range → ShardUnavailable,
        // and crucially no terminal is confirmed on the outcome channel.
        let frames = run_op_dispatch(op, Arc::new(Vec::new()), Some(tx)).await;
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].header.opcode_u16(), Opcode::Error.as_u16());
        assert!(
            rx.try_recv().is_err(),
            "a commit that never reached a shard must not confirm a terminal"
        );
    }

    #[test]
    fn classify_commit_success_confirms_terminal() {
        let out = classify_txn_route_outcome(
            TxnReqKind::Commit([1u8; 16], 4),
            &Ok(brain_ops::DispatchOutcome::Single(ResponseBody::TxnCommit(
                brain_protocol::envelope::response::TxnCommitResponse {
                    txn_id: [1u8; 16],
                    committed_at_unix_nanos: 1,
                    operations_applied: 0,
                },
            ))),
        );
        assert!(matches!(
            out,
            Some(TxnRouteOutcome {
                kind: TxnRouteOutcomeKind::ConfirmedTerminal(4),
                ..
            })
        ));
    }

    #[test]
    fn classify_commit_transient_failure_keeps_route() {
        let out = classify_txn_route_outcome(
            TxnReqKind::Commit([1u8; 16], 4),
            &Err(DispatchError::Op(brain_ops::error::OpError::Overloaded(
                "shedding".into(),
            ))),
        );
        assert!(out.is_none(), "an overloaded shard is a transient failure");
        let out = classify_txn_route_outcome(
            TxnReqKind::Abort([1u8; 16], 4),
            &Err(DispatchError::ShardDisconnected),
        );
        assert!(out.is_none(), "a disconnect is a transient failure");
    }

    #[test]
    fn classify_commit_txn_gone_confirms_terminal() {
        for e in [
            brain_ops::error::OpError::TxnNotFound,
            brain_ops::error::OpError::TxnExpired,
        ] {
            let out = classify_txn_route_outcome(
                TxnReqKind::Commit([1u8; 16], 4),
                &Err(DispatchError::Op(e)),
            );
            assert!(
                matches!(
                    out,
                    Some(TxnRouteOutcome {
                        kind: TxnRouteOutcomeKind::ConfirmedTerminal(4),
                        ..
                    })
                ),
                "a txn the shard reports gone is a confirmed terminal"
            );
        }
    }

    #[test]
    fn classify_commit_too_large_confirms_terminal() {
        for error in [
            brain_ops::error::OpError::TransactionTooLarge {
                ops: 1001,
                cap: 1000,
            },
            brain_ops::error::OpError::TransactionWalPayloadTooLarge {
                bytes: 17_000_000,
                limit: 16_777_216,
            },
        ] {
            let result = Err(DispatchError::Op(error));
            assert!(matches!(
                classify_txn_route_outcome(TxnReqKind::Commit([1; 16], 4), &result),
                Some(TxnRouteOutcome {
                    kind: TxnRouteOutcomeKind::ConfirmedTerminal(4),
                    ..
                })
            ));
            assert!(classify_txn_route_outcome(TxnReqKind::Abort([1; 16], 4), &result).is_none());
        }
    }

    #[test]
    fn classify_begin_rejection_vs_transient_vs_success() {
        // Definitive rejection (idempotency conflict) drops the route.
        let out = classify_txn_route_outcome(
            TxnReqKind::Begin([1u8; 16], 4),
            &Err(DispatchError::Op(brain_ops::error::OpError::Conflict(
                "dup".into(),
            ))),
        );
        assert!(matches!(
            out,
            Some(TxnRouteOutcome {
                kind: TxnRouteOutcomeKind::BeginRejected,
                ..
            })
        ));
        // Transient begin failure keeps the optimistic route.
        let out = classify_txn_route_outcome(
            TxnReqKind::Begin([1u8; 16], 4),
            &Err(DispatchError::Op(brain_ops::error::OpError::Overloaded(
                "busy".into(),
            ))),
        );
        assert!(matches!(
            out,
            Some(TxnRouteOutcome {
                kind: TxnRouteOutcomeKind::BeginUnconfirmed(4),
                ..
            })
        ));
        // Successful begin keeps the route active for the txn's lifetime.
        let out = classify_txn_route_outcome(
            TxnReqKind::Begin([1u8; 16], 4),
            &Ok(brain_ops::DispatchOutcome::Single(ResponseBody::TxnBegin(
                brain_protocol::envelope::response::TxnBeginResponse {
                    txn_id: [1u8; 16],
                    timeout_seconds: 30,
                    started_at_unix_nanos: 1,
                },
            ))),
        );
        assert!(matches!(
            out,
            Some(TxnRouteOutcome {
                kind: TxnRouteOutcomeKind::BeginSucceeded(4),
                ..
            })
        ));
    }

    #[test]
    fn all_ops_error_codes_reach_the_wire() {
        use brain_planner::executor::writer::WriteRefusal;
        use brain_planner::executor::QueryInterrupted;

        let missing = |what| OpError::NotFound {
            what,
            detail: "missing row".into(),
        };
        let cases = [
            (
                OpError::InvalidRequest("bad field".into()),
                ErrorCodeWire::InvalidArgument,
            ),
            (missing("space"), ErrorCodeWire::InvalidArgument),
            (missing("relation"), ErrorCodeWire::MemoryNotFound),
            (missing("memory"), ErrorCodeWire::MemoryNotFound),
            (missing("entity"), ErrorCodeWire::EntityNotFound),
            (missing("statement"), ErrorCodeWire::StatementNotFound),
            (missing("subscription"), ErrorCodeWire::SubscriptionNotFound),
            (
                OpError::Refused(WriteRefusal::EntityMergeConflict("merged".into())),
                ErrorCodeWire::EntityMergeConflict,
            ),
            (
                OpError::Refused(WriteRefusal::EntityTypeMismatch("different types".into())),
                ErrorCodeWire::EntityTypeMismatch,
            ),
            (
                OpError::Refused(WriteRefusal::StatementObjectTypeMismatch(
                    "wrong type".into(),
                )),
                ErrorCodeWire::StatementObjectTypeMismatch,
            ),
            (
                OpError::Refused(WriteRefusal::StatementContradictsExisting(
                    "contested".into(),
                )),
                ErrorCodeWire::StatementContradictsExisting,
            ),
            (
                OpError::Refused(WriteRefusal::NameTaken("duplicate name".into())),
                ErrorCodeWire::TransactionConflict,
            ),
            (
                OpError::QuotaExceeded("limit".into()),
                ErrorCodeWire::RateLimited,
            ),
            (
                OpError::Unauthorized("denied".into()),
                ErrorCodeWire::PermissionDenied,
            ),
            (
                OpError::Conflict("different request body for request id".into()),
                ErrorCodeWire::IdempotencyConflict,
            ),
            (OpError::TxnExpired, ErrorCodeWire::TransactionTimeout),
            (OpError::TxnNotFound, ErrorCodeWire::TxnNotFound),
            (
                OpError::TransactionTooLarge { ops: 2, cap: 1 },
                ErrorCodeWire::TransactionTooLarge,
            ),
            (
                OpError::PredicateNotInSchema {
                    predicate: "acme:x".into(),
                    namespace: "acme".into(),
                    version: 1,
                },
                ErrorCodeWire::PredicateNotInSchema,
            ),
            (
                OpError::RelationTypeNotInSchema {
                    type_name: "acme:knows".into(),
                    namespace: "acme".into(),
                    version: 1,
                },
                ErrorCodeWire::RelationTypeNotInSchema,
            ),
            (
                OpError::CardinalityViolation {
                    relation_type: "acme:knows".into(),
                    kind: "OneToOne",
                    existing: 2,
                    limit: 1,
                },
                ErrorCodeWire::CardinalityViolation,
            ),
            (
                OpError::LlmCredentialMissing {
                    namespace: "acme".into(),
                    detail: "no credential".into(),
                },
                ErrorCodeWire::LlmCredentialMissing,
            ),
            (
                OpError::LlmCredentialBaseUrlKeyRequired,
                ErrorCodeWire::LlmCredentialBaseUrlKeyRequired,
            ),
            (
                OpError::InvalidInspectCursor {
                    collection: brain_protocol::ops::assertion_read::InspectCollection::Assertions,
                },
                ErrorCodeWire::InvalidInspectCursor,
            ),
            (
                OpError::StaleInspectCursor {
                    collection:
                        brain_protocol::ops::assertion_read::InspectCollection::AdmitOutcomes,
                },
                ErrorCodeWire::StaleInspectCursor,
            ),
            (
                OpError::InspectRowTooLarge {
                    collection: brain_protocol::ops::assertion_read::InspectCollection::ComposeUsed,
                },
                ErrorCodeWire::InspectRowTooLarge,
            ),
            (
                OpError::MemoryLifecycle(
                    brain_protocol::error::MemoryLifecycleReason::AlreadySuperseded,
                ),
                ErrorCodeWire::TransactionConflict,
            ),
            (OpError::TxnStoreFull, ErrorCodeWire::Overloaded),
            (
                OpError::ShardStorageFaulted {
                    detail: "WAL fault".into(),
                },
                ErrorCodeWire::ShardStorageFaulted,
            ),
            (
                OpError::PermanentFault("corrupt row".into()),
                ErrorCodeWire::UnrecoverableInternal,
            ),
            (
                OpError::RecallInterrupted(QueryInterrupted::Deadline(
                    brain_core::deadline::DeadlineStage::Execute,
                )),
                ErrorCodeWire::QueryTimeout,
            ),
            (
                OpError::RecallInterrupted(QueryInterrupted::Cancelled),
                ErrorCodeWire::Cancelled,
            ),
            (
                OpError::Internal("read failed".into()),
                ErrorCodeWire::Internal,
            ),
        ];

        for (op_error, expected) in cases {
            let frame = error_frame_from_op_error(Opcode::TxnCommit, 7, &op_error);
            assert_eq!(frame.header.stream_id_u32(), 7);
            let ResponseBody::Error(error) =
                ResponseBody::decode(Opcode::Error, &frame.payload).unwrap()
            else {
                panic!("expected an error response");
            };
            assert_eq!(error.code as u16, expected as u16, "{op_error}");
            assert_eq!(error.message, op_error.to_string());
            if expected == ErrorCodeWire::TransactionConflict {
                assert_eq!(error.category as u8, ErrorCategoryWire::Conflict as u8);
            }
        }
    }

    #[test]
    fn memories_lifecycle_error_wire() {
        use brain_protocol::error::MemoryLifecycleReason;

        for (opcode, reason) in [
            (
                Opcode::MemorySupersedeReq,
                MemoryLifecycleReason::AlreadySuperseded,
            ),
            (Opcode::ReextractReq, MemoryLifecycleReason::Forgotten),
            (Opcode::RestoreReq, MemoryLifecycleReason::HardForgotten),
            (
                Opcode::RestoreReq,
                MemoryLifecycleReason::RestoreWindowClosed,
            ),
        ] {
            let frames = frames_from_dispatch_result(
                opcode,
                7,
                Err(DispatchError::Op(OpError::MemoryLifecycle(reason))),
            );
            let [frame] = frames.as_slice() else {
                panic!("{reason:?} must emit exactly one error frame");
            };
            assert_eq!(frame.header.stream_id_u32(), 7);
            assert_eq!(frame.header.flags_u8(), FLAG_EOS);
            assert_eq!(frame.header.opcode_u16(), Opcode::Error.as_u16());
            let ResponseBody::Error(error) =
                ResponseBody::decode(Opcode::Error, &frame.payload).unwrap()
            else {
                panic!("expected an error response");
            };
            assert_eq!(error.code, ErrorCodeWire::TransactionConflict);
            assert_eq!(error.category, ErrorCategoryWire::Conflict);
            assert_eq!(error.retry_after_ms, None);
            assert_eq!(
                error.details.expect("lifecycle details").lifecycle_reason,
                Some(reason)
            );
        }
    }

    #[test]
    fn recall_query_timeout_is_a_terminal_wire_error() {
        use brain_planner::executor::QueryInterrupted;

        for (cause, code, category) in [
            (
                QueryInterrupted::Deadline(brain_core::deadline::DeadlineStage::Execute),
                0x0160,
                ErrorCategoryWire::Unavailable,
            ),
            (
                QueryInterrupted::Cancelled,
                0x0085,
                ErrorCategoryWire::Internal,
            ),
        ] {
            let frames = frames_from_dispatch_result(
                Opcode::RecallReq,
                7,
                Err(DispatchError::Op(OpError::RecallInterrupted(cause))),
            );
            let [frame] = frames.as_slice() else {
                panic!("interrupted RECALL must emit exactly one frame");
            };
            assert_eq!(frame.header.stream_id_u32(), 7);
            assert_eq!(frame.header.flags_u8(), FLAG_EOS);
            assert_eq!(frame.header.opcode_u16(), Opcode::Error.as_u16());
            let ResponseBody::Error(error) =
                ResponseBody::decode(Opcode::Error, &frame.payload).unwrap()
            else {
                panic!("interrupted RECALL must only emit an error, with no hits");
            };
            assert_eq!(error.code as u16, code);
            assert_eq!(error.category as u8, category as u8);
            assert_eq!(error.message, cause.to_string());
            assert_eq!(error.details, None);
            assert_eq!(error.retry_after_ms, None);
        }
    }

    #[derive(Clone, Default)]
    struct LogBuffer(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for LogBuffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(bytes)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn op_faults_emit_one_warn_each_with_request_context() {
        let log = LogBuffer::default();
        let subscriber = tracing_subscriber::fmt()
            .json()
            .with_max_level(tracing::Level::WARN)
            .with_writer({
                let log = log.clone();
                move || log.clone()
            })
            .finish();

        let private = "space has no current placement at /owned-private/control.redb";
        let faults = [
            (
                OpError::Internal("read failed".into()),
                ErrorCodeWire::Internal,
                None,
            ),
            (
                OpError::PermanentFault("corrupt row".into()),
                ErrorCodeWire::UnrecoverableInternal,
                None,
            ),
            (
                OpError::NamespaceStorageUnavailable {
                    detail: private.into(),
                },
                ErrorCodeWire::Internal,
                Some(private),
            ),
            (
                OpError::NamespaceCustodyLost {
                    namespace: "01a2644f-3df2-7f22-9774-20fc0c8c1a41".into(),
                    detail: private.into(),
                },
                ErrorCodeWire::UnrecoverableInternal,
                Some(private),
            ),
        ];
        let frames = tracing::subscriber::with_default(subscriber, || {
            let frames: Vec<Frame> = faults
                .iter()
                .map(|(fault, _, _)| error_frame_from_op_error(Opcode::TxnCommit, 7, fault))
                .collect();
            let _frame = error_frame_from_op_error(Opcode::TxnCommit, 7, &OpError::TxnNotFound);
            frames
        });

        let bytes = log.0.lock().unwrap();
        let events: Vec<serde_json::Value> = serde_json::Deserializer::from_slice(&bytes)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(events.len(), faults.len());
        for ((event, frame), (fault, expected, detail)) in events.iter().zip(&frames).zip(&faults) {
            assert_eq!(event["level"], "WARN");
            let fields = &event["fields"];
            assert_eq!(fields["opcode"], "0x0041");
            assert_eq!(fields["stream_id"], 7);
            assert_eq!(fields["code"], *expected as u16);
            assert_eq!(fields["error"], fault.to_string());
            let ResponseBody::Error(error) =
                ResponseBody::decode(Opcode::Error, &frame.payload).unwrap()
            else {
                panic!("expected native error response");
            };
            assert_eq!(error.message, fault.to_string());
            match detail {
                Some(detail) => {
                    assert_eq!(fields["detail"], *detail);
                    assert!(!error.message.contains(detail));
                    assert!(!error.message.contains("owned-private"));
                }
                None => assert!(fields.get("detail").is_none()),
            }
        }
    }

    #[test]
    fn writer_fault_warn_keeps_cause_off_the_wire() {
        let log = LogBuffer::default();
        let subscriber = tracing_subscriber::fmt()
            .json()
            .with_max_level(tracing::Level::WARN)
            .with_writer({
                let log = log.clone();
                move || log.clone()
            })
            .finish();
        let fault = OpError::from(ExecError::WriterFailed(
            brain_planner::WriterError::MetadataCommit(redb::CommitError::Storage(
                redb::StorageError::Io(std::io::Error::from_raw_os_error(5)),
            )),
        ));
        let frame = tracing::subscriber::with_default(subscriber, || {
            error_frame_from_op_error(Opcode::TxnCommit, 7, &fault)
        });

        let message = "writer rejected: metadata transaction could not be committed";
        let expected = build_response_frame(
            7,
            true,
            ResponseBody::Error(ErrorResponse {
                code: ErrorCodeWire::Internal,
                category: ErrorCategoryWire::from(ErrorCode::Internal.category()),
                message: message.into(),
                details: None,
                retry_after_ms: None,
            }),
        );
        assert_eq!(frame.encode(), expected.encode());
        let ResponseBody::Error(error) =
            ResponseBody::decode(Opcode::Error, &frame.payload).unwrap()
        else {
            panic!("expected native error response");
        };
        assert_eq!(error.code as u16, 0x0080);
        assert_eq!(error.message, message);
        assert!(error.details.is_none());

        let event: serde_json::Value = serde_json::from_slice(&log.0.lock().unwrap()).unwrap();
        assert_eq!(event["level"], "WARN");
        assert_eq!(event["fields"]["message"], "operation failed");
        assert_eq!(event["fields"]["cause_kind"], "redb_io");
        assert_eq!(event["fields"]["os_errno"], 5);
        assert!(event["fields"].get("ack_offset").is_none());
        let detail = event["fields"]["detail"].as_str().unwrap();
        assert_eq!(detail, fault.server_detail().unwrap());
        assert!(!detail.is_empty());
        assert!(!error.message.contains(detail));
    }

    /// A corrupt row has no useful retry delay: the wire category must tell
    /// clients and HTTP proxies to stop immediately.
    #[test]
    fn permanent_fault_error_frame_is_operator_intervention() {
        let frame = error_frame_from_op_error(
            Opcode::RecallReq,
            7,
            &brain_ops::error::OpError::PermanentFault("chain dangling at 7".into()),
        );
        match ResponseBody::decode(Opcode::Error, &frame.payload).unwrap() {
            ResponseBody::Error(error) => {
                assert_eq!(
                    error.code as u16,
                    ErrorCodeWire::UnrecoverableInternal as u16
                );
                assert_eq!(
                    error.category as u8,
                    ErrorCategoryWire::OperatorIntervention as u8
                );
                assert_eq!(error.retry_after_ms, None);
            }
            other => panic!("expected an Error body, got {other:?}"),
        }
    }
}
