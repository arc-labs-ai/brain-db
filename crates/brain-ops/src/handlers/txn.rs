//! Transactions.
//!
//! True buffer-and-apply transaction semantics.
//! Operations carrying a `txn_id` push into a per-txn `TxnBuffer`
//! instead of mutating redb/HNSW. TXN_COMMIT translates the buffer
//! into a multi-phase `Write` and submits it through the unified
//! write path — every phase commits in one redb wtxn. TXN_ABORT
//! drops the buffer.
//!
//! The committed `Write` is WAL-framed like any other: its phases are
//! wrapped in a TxnBegin / TxnCommit envelope by the writer.
//!
//! Out of scope: cross-shard txns and substrate-level nested-txn
//! detection.

use crate::clock::{SystemTxnClock, TxnClock};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use brain_core::{EdgeKind, MemoryId, NamespaceId, SpaceId, SubjectId, TrustTier};
#[cfg(test)]
use brain_core::{MemoryKind, SessionId};
use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject};
use brain_protocol::envelope::request::{
    ForgetMode, TxnAbortRequest, TxnBeginRequest, TxnCommitRequest,
};
use brain_protocol::envelope::response::{
    ForgetResponse, TxnAbortResponse, TxnBeginResponse, TxnCommitResponse,
};
use parking_lot::Mutex;

use crate::context::OpsContext;
use crate::error::OpError;

pub type TxnId = [u8; 16];

const MIN_TIMEOUT_SECONDS: u32 = 1;
const MAX_TIMEOUT_SECONDS: u32 = 300;
const DEFAULT_TIMEOUT_SECONDS: u32 = 30;

/// Maximum number of buffered operations (ENCODE + FORGET + LINK +
/// UNLINK), including replay-only FORGETs, a single transaction may hold.
/// The limit is 1000. Further requests return `TransactionTooLarge`
/// and the client splits into multiple transactions.
///
/// Fixed at a compile-time constant in v1.0: the value is a protocol
/// commitment, not an operational knob. If a future deployment needs a
/// different cap, it becomes a runtime setting at that point — keeping
/// it static now avoids accumulating a config knob no one tunes.
pub const MAX_TXN_OPS: u32 = 1000;

// ---------------------------------------------------------------------------
// State + entries.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxnState {
    Active,
    /// The commit owns the buffer through writer submission and, on success,
    /// lexical dispatch and commit bookkeeping. Other operations cannot abort,
    /// expire or claim the transaction during this window.
    Committing,
    Committed,
    Aborted,
    Expired,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TxnFinalCommit {
    pub committed_at_unix_nanos: u64,
    pub operations_applied: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TxnFinalAbort {
    pub operations_discarded: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxnFinalResponse {
    Commit(TxnFinalCommit),
    Abort(TxnFinalAbort),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Admission {
    timeout_seconds: u32,
    started_at_unix_nanos: u64,
}

impl Admission {
    fn into_response(self, txn_id: TxnId) -> TxnBeginResponse {
        TxnBeginResponse {
            txn_id,
            timeout_seconds: self.timeout_seconds,
            started_at_unix_nanos: self.started_at_unix_nanos,
        }
    }
}

/// Effective identity every write buffered in a transaction commits as.
///
/// Captured once, at `TXN_BEGIN`, from the authorized `act_as` selector the
/// begin carried (delegation is fixed for the life of the txn). `TXN_COMMIT`
/// arrives under the connection's own key-bound identity — it carries no
/// `act_as` of its own — so the commit path reads the frozen identity from
/// here to submit the buffered writes as the delegated `(namespace, space)`
/// rather than the committing connection's identity. The three fields mirror
/// the per-request `ExecutorContext` caller triple.
#[derive(Debug, Clone)]
pub struct DelegatedIdentity {
    pub space_id: brain_core::SpaceId,
    pub namespace: brain_core::NamespaceId,
    pub space_string: String,
}

/// Authenticated authority frozen for an exact-generation transaction.
///
/// Only the server's space owner should construct this after resolving the
/// caller's Active placement. It binds both the physical incarnation and the
/// effective actor so a later request cannot reuse a transaction against a
/// sibling or recreated space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxnAuthority {
    identity: brain_storage::SpaceIdentity,
    namespace: NamespaceId,
    space: SpaceId,
    space_string: String,
    subject: Option<SubjectId>,
    tier: TrustTier,
    connection_id: [u8; 16],
}

impl TxnAuthority {
    pub fn new(
        identity: brain_storage::SpaceIdentity,
        namespace: NamespaceId,
        space: SpaceId,
        space_string: String,
        subject: Option<SubjectId>,
        tier: TrustTier,
        connection_id: [u8; 16],
    ) -> Result<Self, OpError> {
        if namespace.is_system() || space == SpaceId::NIL || identity.space() != space {
            return Err(OpError::Unauthorized(
                "transaction requires one authenticated user space generation".into(),
            ));
        }
        Ok(Self {
            identity,
            namespace,
            space,
            space_string,
            subject,
            tier,
            connection_id,
        })
    }

    #[must_use]
    pub fn identity(&self) -> brain_storage::SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    #[must_use]
    pub fn space(&self) -> SpaceId {
        self.space
    }

    #[must_use]
    pub fn space_string(&self) -> &str {
        &self.space_string
    }

    #[must_use]
    pub fn subject(&self) -> Option<SubjectId> {
        self.subject
    }

    #[must_use]
    pub fn tier(&self) -> TrustTier {
        self.tier
    }

    #[must_use]
    pub fn connection_id(&self) -> [u8; 16] {
        self.connection_id
    }
}

/// Authenticated caller-visible identity used to recover a transaction's
/// frozen generation authority. Physical generation identity is deliberately
/// absent; only begin-time owner resolution may supply it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxnRequestScope {
    namespace: NamespaceId,
    space: SpaceId,
    space_string: String,
    subject: Option<SubjectId>,
    tier: TrustTier,
    connection_id: [u8; 16],
}

impl TxnRequestScope {
    pub fn new(
        namespace: NamespaceId,
        space: SpaceId,
        space_string: String,
        subject: Option<SubjectId>,
        tier: TrustTier,
        connection_id: [u8; 16],
    ) -> Result<Self, OpError> {
        if namespace.is_system() || space == SpaceId::NIL {
            return Err(OpError::Unauthorized(
                "transaction request requires an authenticated user space".into(),
            ));
        }
        Ok(Self {
            namespace,
            space,
            space_string,
            subject,
            tier,
            connection_id,
        })
    }

    fn matches(&self, authority: &TxnAuthority) -> bool {
        self.namespace == authority.namespace
            && self.space == authority.space
            && self.space_string == authority.space_string
            && self.subject == authority.subject
            && self.tier == authority.tier
            && self.connection_id == authority.connection_id
    }
}

struct PendingHypeCleanup {
    namespace: brain_core::NamespaceId,
    remaining: Mutex<VecDeque<MemoryId>>,
    pass: tokio::sync::Semaphore,
}

impl PendingHypeCleanup {
    fn new(namespace: brain_core::NamespaceId, ids: HashSet<MemoryId>) -> Option<Arc<Self>> {
        if ids.is_empty() {
            return None;
        }
        Some(Arc::new(Self {
            namespace,
            remaining: Mutex::new(ids.into_iter().collect()),
            pass: tokio::sync::Semaphore::new(1),
        }))
    }

    async fn run_pass(&self, ctx: &OpsContext) {
        let attempts = self.remaining.lock().len();
        for _ in 0..attempts {
            let memory_id = *self.remaining.lock().front().expect("pending cleanup ID");
            let result =
                crate::handlers::hype_vectors::delete_hype_vectors(ctx, self.namespace, memory_id)
                    .await;
            let mut remaining = self.remaining.lock();
            remaining.pop_front();
            if result.is_err() {
                remaining.push_back(memory_id);
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.remaining.lock().is_empty()
    }
}

mod entry;
mod pending_edges;

use entry::TxnEntry;
use pending_edges::PendingEdges;
pub use pending_edges::{PendingEdge, PendingEdgeState};

// ---------------------------------------------------------------------------
// Buffer.
// ---------------------------------------------------------------------------

/// One buffered ENCODE within an active txn. Carries everything the
/// commit-time batch + the read-your-writes lens need.
#[derive(Debug, Clone)]
pub struct BufferedEncode {
    pub memory_id: MemoryId,
    pub metadata: MemoryMetadata,
    pub text: String,
    pub vector: [f32; brain_embed::VECTOR_DIM],
    pub edges: Vec<BufferedEdgeSpec>,
    pub kind: brain_core::MemoryKind,
    pub session_id: brain_core::SessionId,
    pub salience_initial: f32,
    pub fingerprint: [u8; 16],
    pub request_id: [u8; 16],
    pub request_hash: [u8; 32],
    pub created_at_unix_nanos: u64,
    /// Client-supplied event time, echoed from the buffered ENCODE so the
    /// committed `Phase::UpsertMemory` carries the same timeline a
    /// non-transactional encode would.
    pub occurred_at_unix_nanos: Option<u64>,
    pub space_id: brain_core::SpaceId,
    /// The subject this buffered memory is filed under (§3c), resolved from
    /// the credential at buffer time. Carried explicitly rather than decoded
    /// back out of `metadata`, because the commit path must not be able to
    /// default it: a buffered write whose subject failed to decode would
    /// commit a memory filed under nobody's key.
    pub subject: Option<brain_metadata::tables::memory::MemorySubject>,
    /// Provenance tier of this buffered memory (§12a), from the credential
    /// that opened the transaction. Carried for the same reason as
    /// `subject` — a defaulted tier at commit is the raise the rule forbids.
    pub tier: brain_core::TrustTier,
}

#[derive(Debug, Clone, Copy)]
pub struct BufferedEdgeSpec {
    pub target: MemoryId,
    pub kind: EdgeKind,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct BufferedLink {
    pub source: MemoryId,
    pub target: MemoryId,
    pub kind: EdgeKind,
    pub weight: f32,
    pub request_id: [u8; 16],
    pub request_hash: [u8; 32],
    pub created_at_unix_nanos: u64,
    pub space_id: brain_core::SpaceId,
}

#[derive(Debug, Clone, Copy)]
pub struct BufferedUnlink {
    pub source: MemoryId,
    pub target: MemoryId,
    pub kind: EdgeKind,
    pub request_id: [u8; 16],
    pub request_hash: [u8; 32],
    pub created_at_unix_nanos: u64,
    pub space_id: brain_core::SpaceId,
}

#[derive(Debug, Clone, Copy)]
pub struct BufferedForget {
    pub memory_id: MemoryId,
    pub mode: ForgetMode,
    pub request_id: [u8; 16],
    pub request_hash: [u8; 32],
    pub created_at_unix_nanos: u64,
    pub space_id: brain_core::SpaceId,
}

/// Cached per-`request_id` response within a txn so we can replay
/// intra-txn duplicate submits.
#[derive(Debug, Clone)]
pub enum BufferedReplay {
    Encode {
        memory_id: MemoryId,
        edge_outcomes: Vec<brain_planner::EdgeOutcome>,
    },
    Forget(ForgetResponse),
    Link {
        source: MemoryId,
        target: MemoryId,
        kind: EdgeKind,
        weight: f32,
        created_at_unix_nanos: u64,
        already_existed: bool,
    },
    Unlink {
        source: MemoryId,
        target: MemoryId,
        kind: EdgeKind,
        removed: bool,
    },
}

#[derive(Debug, Clone, Default)]
pub struct TxnBuffer {
    pub encodes: Vec<BufferedEncode>,
    pub forgets: Vec<BufferedForget>,
    pub links: Vec<BufferedLink>,
    pub unlinks: Vec<BufferedUnlink>,
    /// For RECALL/PLAN/REASON lensing.
    pub tombstoned: HashSet<MemoryId>,
    /// For intra-txn replay.
    pub request_id_cache: HashMap<[u8; 16], BufferedReplay>,
    /// For request-hash conflict detection on intra-txn replay.
    pub request_hashes: HashMap<[u8; 16], [u8; 32]>,
    replay_only_forgets: u32,
    forget_preview_identity: Option<Arc<()>>,
    operation_order: Vec<TxnBufferOperationIndex>,
    edges: PendingEdges,
}

pub struct ForgetOverlayRevision {
    identity: Arc<()>,
    operations: u32,
}

#[derive(Debug, Clone, Copy)]
enum TxnBufferOperationIndex {
    Encode(usize),
    Forget(usize),
    Link(usize),
    Unlink(usize),
}

#[derive(Debug, Clone, Copy)]
pub enum TxnBufferOperation<'a> {
    Encode(&'a BufferedEncode),
    Forget(&'a BufferedForget),
    Link(&'a BufferedLink),
    Unlink(&'a BufferedUnlink),
}

impl TxnBuffer {
    pub fn push_encode(&mut self, value: BufferedEncode) -> Result<(), OpError> {
        self.check_capacity_for_push()?;
        let index = self.encodes.len();
        for edge in &value.edges {
            self.edges.record(
                value.memory_id,
                edge.kind,
                edge.target,
                PendingEdgeState::Linked {
                    weight: edge.weight,
                },
            );
        }
        self.encodes.push(value);
        self.operation_order
            .push(TxnBufferOperationIndex::Encode(index));
        Ok(())
    }

    pub fn push_forget(&mut self, value: BufferedForget) -> Result<(), OpError> {
        self.check_capacity_for_push()?;
        let index = self.forgets.len();
        self.forgets.push(value);
        self.operation_order
            .push(TxnBufferOperationIndex::Forget(index));
        Ok(())
    }

    pub fn push_link(&mut self, value: BufferedLink) -> Result<(), OpError> {
        self.check_capacity_for_push()?;
        let index = self.links.len();
        self.edges.record(
            value.source,
            value.kind,
            value.target,
            PendingEdgeState::Linked {
                weight: value.weight,
            },
        );
        self.links.push(value);
        self.operation_order
            .push(TxnBufferOperationIndex::Link(index));
        Ok(())
    }

    pub fn push_unlink(&mut self, value: BufferedUnlink) -> Result<(), OpError> {
        self.check_capacity_for_push()?;
        let index = self.unlinks.len();
        self.unlinks.push(value);
        self.operation_order
            .push(TxnBufferOperationIndex::Unlink(index));
        Ok(())
    }

    pub fn ordered_operations(&self) -> Result<Vec<TxnBufferOperation<'_>>, OpError> {
        let operation_count = self.ops_count();
        if operation_count > MAX_TXN_OPS {
            return Err(OpError::TransactionTooLarge {
                ops: operation_count,
                cap: MAX_TXN_OPS,
            });
        }
        if self.operation_order.len() != operation_count as usize {
            return Err(OpError::Internal(
                "transaction buffer operation order is incomplete".into(),
            ));
        }
        let mut encodes = vec![false; self.encodes.len()];
        let mut forgets = vec![false; self.forgets.len()];
        let mut links = vec![false; self.links.len()];
        let mut unlinks = vec![false; self.unlinks.len()];
        let mut ordered = Vec::with_capacity(self.operation_order.len());
        for operation in &self.operation_order {
            let member = match *operation {
                TxnBufferOperationIndex::Encode(index) => {
                    let Some(seen) = encodes.get_mut(index) else {
                        return Err(OpError::Internal(
                            "transaction buffer ENCODE order index is invalid".into(),
                        ));
                    };
                    if std::mem::replace(seen, true) {
                        return Err(OpError::Internal(
                            "transaction buffer ENCODE order index repeats".into(),
                        ));
                    }
                    TxnBufferOperation::Encode(&self.encodes[index])
                }
                TxnBufferOperationIndex::Forget(index) => {
                    let Some(seen) = forgets.get_mut(index) else {
                        return Err(OpError::Internal(
                            "transaction buffer FORGET order index is invalid".into(),
                        ));
                    };
                    if std::mem::replace(seen, true) {
                        return Err(OpError::Internal(
                            "transaction buffer FORGET order index repeats".into(),
                        ));
                    }
                    TxnBufferOperation::Forget(&self.forgets[index])
                }
                TxnBufferOperationIndex::Link(index) => {
                    let Some(seen) = links.get_mut(index) else {
                        return Err(OpError::Internal(
                            "transaction buffer LINK order index is invalid".into(),
                        ));
                    };
                    if std::mem::replace(seen, true) {
                        return Err(OpError::Internal(
                            "transaction buffer LINK order index repeats".into(),
                        ));
                    }
                    TxnBufferOperation::Link(&self.links[index])
                }
                TxnBufferOperationIndex::Unlink(index) => {
                    let Some(seen) = unlinks.get_mut(index) else {
                        return Err(OpError::Internal(
                            "transaction buffer UNLINK order index is invalid".into(),
                        ));
                    };
                    if std::mem::replace(seen, true) {
                        return Err(OpError::Internal(
                            "transaction buffer UNLINK order index repeats".into(),
                        ));
                    }
                    TxnBufferOperation::Unlink(&self.unlinks[index])
                }
            };
            ordered.push(member);
        }
        if encodes.contains(&false)
            || forgets.contains(&false)
            || links.contains(&false)
            || unlinks.contains(&false)
        {
            return Err(OpError::Internal(
                "transaction buffer has an unindexed operation".into(),
            ));
        }
        Ok(ordered)
    }

    #[must_use]
    pub fn ops_count(&self) -> u32 {
        let n = self.encodes.len() + self.forgets.len() + self.links.len() + self.unlinks.len();
        u32::try_from(n).unwrap_or(u32::MAX)
    }

    fn capacity_used(&self) -> u32 {
        self.ops_count().saturating_add(self.replay_only_forgets)
    }

    pub fn replay_forget(
        &self,
        request_id: [u8; 16],
        request_hash: [u8; 32],
    ) -> Result<Option<ForgetResponse>, OpError> {
        if self
            .request_hashes
            .get(&request_id)
            .is_some_and(|prior| *prior != request_hash)
        {
            return Err(OpError::Conflict(
                "forget in-txn request_id replay with different params".into(),
            ));
        }
        match self.request_id_cache.get(&request_id) {
            Some(BufferedReplay::Forget(response)) => Ok(Some(*response)),
            _ => Ok(None),
        }
    }

    /// Each successful scoped overlay mutation consumes a buffer slot.
    pub fn forget_overlay_revision(&mut self) -> ForgetOverlayRevision {
        ForgetOverlayRevision {
            identity: Arc::clone(
                self.forget_preview_identity
                    .get_or_insert_with(Arc::default),
            ),
            operations: self.capacity_used(),
        }
    }

    /// Return a replay, record the current preview, or signal that a fresh
    /// snapshot is required. A stale preview cannot enter the reply cache.
    pub fn record_forget_if_current(
        &mut self,
        revision: &ForgetOverlayRevision,
        forget: BufferedForget,
        preview: Result<(brain_planner::ForgetOutcome, u32), OpError>,
    ) -> Result<Option<ForgetResponse>, OpError> {
        if let Some(response) = self.replay_forget(forget.request_id, forget.request_hash)? {
            return Ok(Some(response));
        }
        if revision.operations != self.capacity_used()
            || !self
                .forget_preview_identity
                .as_ref()
                .is_some_and(|identity| Arc::ptr_eq(identity, &revision.identity))
        {
            return Ok(None);
        }
        self.check_capacity_for_push()?;
        let (outcome, edges_removed) = preview?;
        Ok(Some(self.record_forget(forget, outcome, edges_removed)))
    }

    pub fn record_forget(
        &mut self,
        forget: BufferedForget,
        outcome: brain_planner::ForgetOutcome,
        edges_removed: u32,
    ) -> ForgetResponse {
        let tombstoned = matches!(outcome, brain_planner::ForgetOutcome::Tombstoned);
        let response = ForgetResponse {
            memory_id: forget.memory_id.raw(),
            was_already_forgotten: !tombstoned,
            edges_removed,
        };
        if tombstoned {
            let index = self.forgets.len();
            self.forgets.push(forget);
            self.operation_order
                .push(TxnBufferOperationIndex::Forget(index));
            self.tombstoned.insert(forget.memory_id);
        } else {
            self.replay_only_forgets += 1;
        }
        self.request_hashes
            .insert(forget.request_id, forget.request_hash);
        self.request_id_cache
            .insert(forget.request_id, BufferedReplay::Forget(response));
        response
    }

    /// Directed edge rows incident to the anchor that the transaction leaves linked, both
    /// orientations for a symmetric kind.
    pub fn linked_edges_at(&self, anchor: MemoryId) -> HashSet<(MemoryId, EdgeKind, MemoryId)> {
        self.edges
            .rows_at(anchor, |state| {
                matches!(state, PendingEdgeState::Linked { .. })
            })
            .collect()
    }

    /// Directed edge rows incident to the anchor that the transaction leaves unlinked, both
    /// orientations for a symmetric kind.
    pub fn unlinked_edges_at(&self, anchor: MemoryId) -> HashSet<(MemoryId, EdgeKind, MemoryId)> {
        self.edges
            .rows_at(anchor, |state| state == PendingEdgeState::Unlinked)
            .collect()
    }

    /// The transaction's last LINK or owned UNLINK of the edge, or `None` when it has not
    /// touched the edge. A symmetric kind matches either orientation.
    pub fn pending_edge(
        &self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
    ) -> Option<PendingEdgeState> {
        self.edges.state(source, kind, target)
    }

    /// Whether the edge exists once the transaction's operations apply in order to a store in
    /// which it exists exactly when `committed` holds.
    pub fn edge_exists(
        &self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
        committed: bool,
    ) -> bool {
        match self.pending_edge(source, kind, target) {
            Some(PendingEdgeState::Linked { .. }) => true,
            Some(PendingEdgeState::Unlinked) => false,
            None => committed,
        }
    }

    pub fn edge_is_unlinked(&self, source: MemoryId, kind: EdgeKind, target: MemoryId) -> bool {
        self.pending_edge(source, kind, target) == Some(PendingEdgeState::Unlinked)
    }

    /// Every edge identity the transaction touched, with its last state, in the order the
    /// transaction first touched it.
    pub fn pending_edges(&self) -> impl Iterator<Item = &PendingEdge> {
        self.edges.iter()
    }

    /// Records an UNLINK whose endpoints the caller owns. Commit replays operations in order,
    /// so the edge stays unlinked until a later LINK of the same identity; a symmetric kind
    /// matches either orientation.
    pub fn mark_edge_unlinked(&mut self, source: MemoryId, kind: EdgeKind, target: MemoryId) {
        self.edges
            .record(source, kind, target, PendingEdgeState::Unlinked);
    }

    /// Checks whether this transaction has buffered an ENCODE for the memory in the given space.
    pub fn encodes_memory_in(&self, id: MemoryId, space: brain_core::SpaceId) -> bool {
        self.encodes
            .iter()
            .any(|encode| encode.memory_id == id && encode.space_id == space)
    }

    /// Reject a buffer mutation that would push past the per-transaction
    /// op cap. Called at the top of every buffer-mutating in-txn handler
    /// so the 1001st op fails fast — the space learns about the cap
    /// immediately instead of buffering thousands of doomed ops only to
    /// be rejected at TXN_COMMIT. `handle_txn_commit` runs the same
    /// check on the taken buffer as defense-in-depth.
    pub fn check_capacity_for_push(&self) -> Result<(), OpError> {
        let current = self.capacity_used();
        if current >= MAX_TXN_OPS {
            return Err(OpError::TransactionTooLarge {
                ops: current,
                cap: MAX_TXN_OPS,
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// TxnStore.
// ---------------------------------------------------------------------------

const MAX_TXN_ENTRIES: usize = 4096;
const MAX_OPEN_TXNS_PER_NAMESPACE: u32 = MAX_TXN_ENTRIES as u32 / 8;

/// A bounded transaction store with monotonic idle and replay deadlines.
/// Deadlines saturate at the platform's last representable Instant. Idle expiry
/// and terminal replay retention end at that horizon.
/// Terminal responses are retained for 30 seconds, or until evicted to admit
/// a new transaction at capacity. Operations that require an existing
/// transaction (in-transaction reads and writes, TXN_COMMIT, TXN_ABORT) return
/// `TxnNotFound` for an evicted ID; TXN_BEGIN with that ID admits a new
/// transaction.
pub struct TxnStore {
    entries: Mutex<TxnEntries>,
    clock: Arc<dyn TxnClock>,
}

impl Default for TxnStore {
    fn default() -> Self {
        Self::with_clock(Arc::new(SystemTxnClock))
    }
}

use entries::{AdmissionRequest, TxnEntries};

mod entries {
    use super::{
        Admission, DelegatedIdentity, HashMap, NamespaceId, OpError, TxnAuthority, TxnEntry, TxnId,
        TxnState, MAX_OPEN_TXNS_PER_NAMESPACE, MAX_TXN_ENTRIES,
    };
    use std::collections::{hash_map::Entry, BTreeSet};
    use std::time::Instant;

    type DeadlineKey = (Instant, TxnId);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Schedule {
        Active(Instant),
        Terminal(Instant),
        Unscheduled,
    }

    impl Schedule {
        fn of(entry: &TxnEntry) -> Self {
            match entry.state() {
                TxnState::Committing => Self::Unscheduled,
                TxnState::Active => {
                    Self::Active(entry.scheduled_deadline().expect("active deadline"))
                }
                TxnState::Committed | TxnState::Aborted | TxnState::Expired => {
                    Self::Terminal(entry.scheduled_deadline().expect("terminal deadline"))
                }
            }
        }
    }

    struct StoredTxn {
        namespace: NamespaceId,
        entry: TxnEntry,
    }

    pub struct AdmissionRequest {
        pub id: TxnId,
        pub namespace: NamespaceId,
        pub connection_id: [u8; 16],
        pub now: Instant,
        pub timeout_seconds: u32,
        pub authority: Option<TxnAuthority>,
    }

    #[derive(Default)]
    pub struct TxnEntries {
        by_id: HashMap<TxnId, StoredTxn>,
        open_by_namespace: HashMap<NamespaceId, u32>,
        deadlines: BTreeSet<DeadlineKey>,
        terminal: BTreeSet<DeadlineKey>,
    }

    impl TxnEntries {
        fn reschedule(
            deadlines: &mut BTreeSet<DeadlineKey>,
            terminal: &mut BTreeSet<DeadlineKey>,
            id: TxnId,
            before: Schedule,
            after: Schedule,
        ) {
            if before == after {
                return;
            }
            match before {
                Schedule::Active(deadline) => deadlines.remove(&(deadline, id)),
                Schedule::Terminal(deadline) => terminal.remove(&(deadline, id)),
                Schedule::Unscheduled => false,
            };
            match after {
                Schedule::Active(deadline) => deadlines.insert((deadline, id)),
                Schedule::Terminal(deadline) => terminal.insert((deadline, id)),
                Schedule::Unscheduled => false,
            };
        }

        pub fn admit(
            &mut self,
            request: AdmissionRequest,
            started_at_unix_nanos: impl FnOnce() -> u64,
            delegated: impl FnOnce() -> Option<DelegatedIdentity>,
        ) -> Result<Admission, OpError> {
            let AdmissionRequest {
                id,
                namespace,
                connection_id,
                now,
                timeout_seconds,
                authority,
            } = request;
            if let Some(stored) = self.by_id.get(&id) {
                if stored.namespace != namespace
                    || stored.entry.connection_id() != connection_id
                    || stored.entry.authority() != authority.as_ref()
                {
                    return Err(OpError::TxnNotFound);
                }
                return Ok(Admission {
                    timeout_seconds: stored.entry.timeout_seconds(),
                    started_at_unix_nanos: stored.entry.started_at_unix_nanos(),
                });
            }
            let count = self.open_by_namespace.get(&namespace).copied().unwrap_or(0);
            if count >= MAX_OPEN_TXNS_PER_NAMESPACE {
                return Err(OpError::NamespaceTxnQuota {
                    namespace,
                    limit: MAX_OPEN_TXNS_PER_NAMESPACE,
                });
            }

            let evict = if self.by_id.len() == MAX_TXN_ENTRIES {
                Some(*self.terminal.first().ok_or(OpError::TxnStoreFull)?)
            } else {
                None
            };
            let started_at_unix_nanos = started_at_unix_nanos();
            let entry = TxnEntry::begin(
                now,
                started_at_unix_nanos,
                timeout_seconds,
                delegated(),
                connection_id,
                authority,
            );
            if let Some(key) = evict {
                self.remove_terminal(key);
            }
            Self::reschedule(
                &mut self.deadlines,
                &mut self.terminal,
                id,
                Schedule::Unscheduled,
                Schedule::of(&entry),
            );
            self.by_id.insert(id, StoredTxn { namespace, entry });
            self.open_by_namespace.insert(namespace, count + 1);
            Ok(Admission {
                timeout_seconds,
                started_at_unix_nanos,
            })
        }

        pub fn abort_for_connection(
            &mut self,
            connection_id: [u8; 16],
            now: Instant,
        ) -> Vec<TxnId> {
            let aborted: Vec<_> = self
                .by_id
                .iter()
                .filter_map(|(&id, stored)| {
                    let entry = &stored.entry;
                    (entry.connection_id() == connection_id && entry.state() == TxnState::Active)
                        .then_some(id)
                })
                .collect();
            for &id in &aborted {
                self.update(id, |entry| entry.abort(now))
                    .expect("active transaction can abort");
            }
            aborted
        }

        pub fn update<R>(
            &mut self,
            id: TxnId,
            f: impl FnOnce(&mut TxnEntry) -> Result<R, OpError>,
        ) -> Result<R, OpError> {
            let stored = self.by_id.get_mut(&id).ok_or(OpError::TxnNotFound)?;
            let before = Schedule::of(&stored.entry);
            let result = f(&mut stored.entry);
            let after = Schedule::of(&stored.entry);
            if !matches!(before, Schedule::Terminal(_)) && matches!(after, Schedule::Terminal(_)) {
                let Entry::Occupied(mut count) = self.open_by_namespace.entry(stored.namespace)
                else {
                    unreachable!("open transaction must have a namespace count");
                };
                if *count.get() == 1 {
                    count.remove();
                } else {
                    *count.get_mut() -= 1;
                }
            }
            Self::reschedule(&mut self.deadlines, &mut self.terminal, id, before, after);
            result
        }

        fn remove_terminal(&mut self, (deadline, id): DeadlineKey) {
            self.by_id
                .remove(&id)
                .expect("scheduled terminal transaction");
            Self::reschedule(
                &mut self.deadlines,
                &mut self.terminal,
                id,
                Schedule::Terminal(deadline),
                Schedule::Unscheduled,
            );
        }

        /// Reap due entries in deadline order under the store mutex.
        pub fn sweep(&mut self, now: Instant) -> usize {
            let mut processed = 0;
            loop {
                let active = self.deadlines.first().copied();
                let terminal = self.terminal.first().copied();
                if let Some(key) =
                    active.filter(|key| terminal.is_none_or(|terminal| *key <= terminal))
                {
                    let (deadline, id) = key;
                    if deadline > now {
                        break;
                    }
                    self.update(id, TxnEntry::expire)
                        .expect("scheduled active transaction");
                } else if let Some(key) = terminal.filter(|key| key.0 <= now) {
                    self.remove_terminal(key);
                } else {
                    break;
                }
                processed += 1;
            }
            processed
        }

        #[cfg(test)]
        pub fn get(&self, id: &TxnId) -> Option<&TxnEntry> {
            self.by_id.get(id).map(|stored| &stored.entry)
        }

        #[cfg(test)]
        pub fn sizes(&self) -> (usize, usize, usize) {
            (self.by_id.len(), self.deadlines.len(), self.terminal.len())
        }

        #[cfg(test)]
        pub fn keys(&self) -> (Vec<DeadlineKey>, Vec<DeadlineKey>) {
            (
                self.deadlines.iter().copied().collect(),
                self.terminal.iter().copied().collect(),
            )
        }
    }
}

/// What a `TXN_COMMIT` found when it tried to claim the transaction.
enum CommitClaim {
    /// The txn already committed; the cached response answers the retry.
    Replay {
        response: TxnCommitResponse,
        cleanup: Option<Arc<PendingHypeCleanup>>,
    },
    /// This call owns the commit. The buffer is out of the entry and the
    /// entry is `Committing`. The buffer is boxed so a `Replay` — the
    /// common retry path — doesn't pay for the buffer's footprint.
    Claimed {
        buffer: Box<TxnBuffer>,
        delegated: Option<DelegatedIdentity>,
    },
}

/// A terminal claim for an exact-generation transaction.
///
/// The authority travels with the extracted buffer so a commit adapter cannot
/// accidentally submit it using a caller reconstructed from the commit
/// request.
pub enum ScopedCommitClaim {
    Replay(TxnCommitResponse),
    Claimed {
        buffer: Box<TxnBuffer>,
        authority: TxnAuthority,
    },
}

fn buffered_encode_replay(
    buffer: &TxnBuffer,
    request_id: [u8; 16],
    request_hash: [u8; 32],
) -> Result<Option<MemoryId>, OpError> {
    let Some(prior_hash) = buffer.request_hashes.get(&request_id) else {
        return Ok(None);
    };
    if prior_hash != &request_hash {
        return Err(OpError::Conflict(
            "transaction ENCODE request ID was reused with different inputs".into(),
        ));
    }
    match buffer.request_id_cache.get(&request_id) {
        Some(BufferedReplay::Encode { memory_id, .. }) => Ok(Some(*memory_id)),
        Some(_) => Err(OpError::Conflict(
            "transaction request ID belongs to a different operation".into(),
        )),
        None => Err(OpError::Internal(
            "transaction request hash has no replay entry".into(),
        )),
    }
}

impl TxnStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a store with an explicit clock shared by all its transactions.
    #[must_use]
    pub fn with_clock(clock: Arc<dyn TxnClock>) -> Self {
        Self {
            entries: Mutex::new(TxnEntries::default()),
            clock,
        }
    }

    /// Return the exact generation authority frozen at begin after checking
    /// every caller-visible identity fact for this active request.
    pub fn scoped_authority_for_request(
        &self,
        txn_id: TxnId,
        request: &TxnRequestScope,
    ) -> Result<TxnAuthority, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            let authority = entry
                .authority()
                .filter(|authority| {
                    entry.connection_id() == request.connection_id && request.matches(authority)
                })
                .cloned()
                .ok_or(OpError::TxnNotFound)?;
            entry.touch_active(now)?;
            Ok(authority)
        })
    }

    /// The exact generation authority pinned at begin for an active
    /// transaction owned by `connection_id`. Every other transaction, and an
    /// unknown id, is `TxnNotFound`.
    pub fn scoped_authority_for_connection(
        &self,
        txn_id: TxnId,
        connection_id: [u8; 16],
    ) -> Result<TxnAuthority, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            entry
                .authority()
                .filter(|_| txn_owned_by(entry.connection_id(), connection_id))
                .cloned()
                .ok_or(OpError::TxnNotFound)
        })
    }

    #[cfg(test)]
    fn sweep_at(&self, now: Instant) -> usize {
        self.entries.lock().sweep(now)
    }

    /// Validate that `txn_id` exists, is owned by the calling
    /// connection, and is `Active`. Touches the sweeper inline so a
    /// stale "Active" entry past its expiry is observed as `Expired`.
    /// Bumps the txn's `expires_at` to `now + timeout_seconds` — every
    /// in-flight op resets the deadline, so an interactive REPL session
    /// doesn't expire while the user is typing. Returns the new monotonic
    /// deadline on success.
    ///
    /// `caller_connection_id` is the wire-level session issuing the op.
    /// A txn opened by a *different* connection is reported as
    /// `TxnNotFound` — also returned for an unknown or evicted id, so a
    /// connection that guesses another's `txn_id` learns nothing about
    /// its existence and cannot read its uncommitted writes. See
    /// [`txn_owned_by`].
    pub fn validate_active(
        &self,
        txn_id: TxnId,
        caller_connection_id: [u8; 16],
    ) -> Result<Instant, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            if entry.authority().is_some()
                || !txn_owned_by(entry.connection_id(), caller_connection_id)
            {
                return Err(OpError::TxnNotFound);
            }
            entry.touch_active(now)
        })
    }

    /// Auto-abort every Active txn opened by the given wire session.
    /// Drop buffered work and retain the abort response through its deadline.
    /// A dropped connection must not discard a commit whose write is in flight.
    ///
    /// `connection_id == [0u8; 16]` is treated as a no-op so in-process
    /// callers (tests, embedded harnesses) can't accidentally wipe
    /// their own txns by passing the default.
    ///
    /// Returns the list of txn ids that were aborted (for logging).
    pub fn abort_orphaned_for_connection(&self, connection_id: [u8; 16]) -> Vec<TxnId> {
        if connection_id == [0u8; 16] {
            return Vec::new();
        }
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.abort_for_connection(connection_id, now)
    }

    /// Apply `f` to the mutable buffer of an Active txn owned by the
    /// calling connection. Errors with `TxnNotFound` if the id is unknown,
    /// evicted, or belongs to another connection (see
    /// [`txn_owned_by`]), `TxnExpired` otherwise. Bumps `expires_at` on
    /// success — every buffer mutation counts as activity.
    pub fn with_buffer<R>(
        &self,
        txn_id: TxnId,
        caller_connection_id: [u8; 16],
        f: impl FnOnce(&mut TxnBuffer) -> Result<R, OpError>,
    ) -> Result<R, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            // The connection-only API is reserved for legacy unscoped
            // transactions. Exact-generation entries require the authority
            // checked by `with_scoped_buffer`.
            if entry.authority().is_some()
                || !txn_owned_by(entry.connection_id(), caller_connection_id)
            {
                return Err(OpError::TxnNotFound);
            }
            entry.with_active_buffer(now, f)
        })
    }

    /// Apply `f` only when both the opening connection and the frozen exact
    /// generation/actor authority match. Mismatches are intentionally
    /// indistinguishable from an unknown transaction.
    pub fn with_scoped_buffer<R>(
        &self,
        txn_id: TxnId,
        authority: &TxnAuthority,
        f: impl FnOnce(&mut TxnBuffer) -> Result<R, OpError>,
    ) -> Result<R, OpError> {
        self.with_scoped_entry(txn_id, authority, |entry, now| {
            entry.with_active_buffer(now, f)
        })
    }

    pub fn scoped_preview_deadline(
        &self,
        txn_id: TxnId,
        authority: &TxnAuthority,
    ) -> Result<Instant, OpError> {
        self.with_scoped_entry(txn_id, authority, TxnEntry::touch_active)
    }

    pub fn check_preview_deadline(&self, deadline: Instant) -> Result<(), OpError> {
        if self.clock.monotonic_now() >= deadline {
            return Err(OpError::TxnExpired);
        }
        Ok(())
    }

    fn with_scoped_entry<R>(
        &self,
        txn_id: TxnId,
        authority: &TxnAuthority,
        f: impl FnOnce(&mut TxnEntry, Instant) -> Result<R, OpError>,
    ) -> Result<R, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            if entry.authority() != Some(authority)
                || !txn_owned_by(entry.connection_id(), authority.connection_id())
            {
                return Err(OpError::TxnNotFound);
            }
            f(entry, now)
        })
    }

    /// Check the request-ID replay cache for a prepared exact-space ENCODE.
    /// This is safe before embedding because the authority and digest are
    /// already derived from the authenticated request.
    pub fn scoped_encode_replay(
        &self,
        txn_id: TxnId,
        authority: &TxnAuthority,
        request_id: [u8; 16],
        request_hash: [u8; 32],
    ) -> Result<Option<MemoryId>, OpError> {
        self.with_scoped_buffer(txn_id, authority, |buffer| {
            buffered_encode_replay(buffer, request_id, request_hash)
        })
    }

    /// Admit a prepared ENCODE and its replay facts as one bounded mutation.
    /// The buffer cannot be poisoned with a row for another namespace, space,
    /// actor, or trust tier even if an adapter supplies the wrong value.
    pub fn admit_scoped_encode(
        &self,
        txn_id: TxnId,
        authority: &TxnAuthority,
        encode: BufferedEncode,
    ) -> Result<MemoryId, OpError> {
        let space_bytes: [u8; 16] = authority.space().into();
        if encode.memory_id.namespace() != authority.namespace()
            || encode.space_id != authority.space()
            || encode.subject.map(MemorySubject::subject) != authority.subject()
            || encode.tier != authority.tier()
            || encode.metadata.memory_id_bytes != encode.memory_id.to_be_bytes()
            || encode.metadata.namespace_id != authority.namespace().raw()
            || encode.metadata.space_id_bytes != space_bytes
            || encode.metadata.subject_bytes != encode.subject.map(MemorySubject::to_bytes)
        {
            return Err(OpError::TxnNotFound);
        }
        let request_id = encode.request_id;
        let request_hash = encode.request_hash;
        let memory_id = encode.memory_id;
        self.with_scoped_buffer(txn_id, authority, |buffer| {
            if let Some(replayed) = buffered_encode_replay(buffer, request_id, request_hash)? {
                return Ok(replayed);
            }
            buffer.check_capacity_for_push()?;
            buffer.push_encode(encode)?;
            buffer.request_hashes.insert(request_id, request_hash);
            buffer.request_id_cache.insert(
                request_id,
                BufferedReplay::Encode {
                    memory_id,
                    edge_outcomes: Vec::new(),
                },
            );
            Ok(memory_id)
        })
    }

    /// Claim a scoped transaction using its full frozen authority. The
    /// connection ID alone is never sufficient for exact-generation commit.
    pub fn claim_scoped_for_commit(
        &self,
        txn_id: TxnId,
        authority: &TxnAuthority,
    ) -> Result<ScopedCommitClaim, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            if entry.authority() != Some(authority)
                || !txn_owned_by(entry.connection_id(), authority.connection_id())
            {
                return Err(OpError::TxnNotFound);
            }
            if let Some(TxnFinalResponse::Commit(committed)) = entry.final_response() {
                return Ok(ScopedCommitClaim::Replay(TxnCommitResponse {
                    txn_id,
                    committed_at_unix_nanos: committed.committed_at_unix_nanos,
                    operations_applied: committed.operations_applied,
                }));
            }
            let buffer = entry.mark_committing()?;
            Ok(ScopedCommitClaim::Claimed {
                buffer: Box::new(buffer),
                authority: authority.clone(),
            })
        })
    }

    /// Restore a claimed exact transaction only when the WAL adapter knows
    /// the record was not appended. Ambiguous WAL outcomes must stay claimed
    /// for startup reconciliation.
    pub fn restore_scoped_commit(
        &self,
        txn_id: TxnId,
        authority: &TxnAuthority,
        buffer: Box<TxnBuffer>,
    ) -> Result<(), OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            if entry.authority() != Some(authority)
                || !txn_owned_by(entry.connection_id(), authority.connection_id())
            {
                return Err(OpError::TxnNotFound);
            }
            entry.restore_active_after_refusal(*buffer)
        })
    }

    /// Record the terminal response after the exact generation commit is
    /// durable. The authority and Committing state must still match.
    pub fn mark_scoped_committed(
        &self,
        txn_id: TxnId,
        authority: &TxnAuthority,
        response: TxnFinalCommit,
    ) -> Result<(), OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            if entry.authority() != Some(authority)
                || !txn_owned_by(entry.connection_id(), authority.connection_id())
            {
                return Err(OpError::TxnNotFound);
            }
            entry.mark_committed(response, now)
        })
    }

    /// Terminally abort a scoped commit after a definite non-retryable
    /// refusal. The taken buffer is dropped with the transaction.
    pub fn abort_scoped_commit(
        &self,
        txn_id: TxnId,
        authority: &TxnAuthority,
        operations_discarded: u32,
    ) -> Result<(), OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            if entry.authority() != Some(authority)
                || !txn_owned_by(entry.connection_id(), authority.connection_id())
            {
                return Err(OpError::TxnNotFound);
            }
            entry.abort_commit(operations_discarded, now)
        })
    }

    /// Abort a scoped transaction only when the caller presents the exact
    /// authority that was pinned at begin.
    pub fn abort_scoped(
        &self,
        txn_id: TxnId,
        authority: &TxnAuthority,
    ) -> Result<TxnAbortResponse, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            if entry.authority() != Some(authority)
                || !txn_owned_by(entry.connection_id(), authority.connection_id())
            {
                return Err(OpError::TxnNotFound);
            }
            if let Some(TxnFinalResponse::Abort(aborted)) = entry.final_response() {
                return Ok(TxnAbortResponse {
                    txn_id,
                    operations_discarded: aborted.operations_discarded,
                });
            }
            let operations_discarded = entry.abort(now)?;
            Ok(TxnAbortResponse {
                txn_id,
                operations_discarded,
            })
        })
    }

    /// Claim `txn_id` for commit: take its buffer and move it to
    /// `Committing`, both under the one lock, so a concurrent abort can
    /// never observe an `Active` entry whose writes are already in flight.
    fn claim_for_commit(
        &self,
        txn_id: TxnId,
        caller_connection_id: [u8; 16],
    ) -> Result<CommitClaim, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries.update(txn_id, |entry| {
            // Connection ownership: only the connection that opened the txn
            // may commit it. A foreign connection is turned away as
            // TxnNotFound before it can learn the txn's state or apply the
            // opener's buffered writes under its own identity.
            if entry.authority().is_some()
                || !txn_owned_by(entry.connection_id(), caller_connection_id)
            {
                return Err(OpError::TxnNotFound);
            }
            // Replay support.
            if let Some(TxnFinalResponse::Commit(c)) = entry.final_response() {
                return Ok(CommitClaim::Replay {
                    response: TxnCommitResponse {
                        txn_id,
                        committed_at_unix_nanos: c.committed_at_unix_nanos,
                        operations_applied: c.operations_applied,
                    },
                    cleanup: entry.pending_hype_cleanup(),
                });
            }
            let buffer = entry.mark_committing()?;
            // The identity frozen at begin. `None` for a non-delegated txn.
            let delegated = entry.delegated().cloned();
            Ok(CommitClaim::Claimed {
                buffer: Box::new(buffer),
                delegated,
            })
        })
    }

    /// Abort `txn_id` on behalf of `caller_connection_id`.
    fn abort(
        &self,
        txn_id: TxnId,
        caller_connection_id: [u8; 16],
    ) -> Result<TxnAbortResponse, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);

        entries.update(txn_id, |entry| {
            // Connection ownership: only the opening connection may abort. A
            // foreign connection is rejected as TxnNotFound so it can neither
            // discard another connection's buffered work nor probe for its
            // existence.
            if entry.authority().is_some()
                || !txn_owned_by(entry.connection_id(), caller_connection_id)
            {
                return Err(OpError::TxnNotFound);
            }
            if let Some(TxnFinalResponse::Abort(a)) = entry.final_response() {
                return Ok(TxnAbortResponse {
                    txn_id,
                    operations_discarded: a.operations_discarded,
                });
            }
            let ops = entry.abort(now)?;

            Ok(TxnAbortResponse {
                txn_id,
                operations_discarded: ops,
            })
        })
    }

    fn begin(
        &self,
        txn_id: TxnId,
        timeout_seconds: u32,
        connection_id: [u8; 16],
        namespace: NamespaceId,
        delegated: impl FnOnce() -> Option<DelegatedIdentity>,
    ) -> Result<TxnBeginResponse, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);

        entries
            .admit(
                AdmissionRequest {
                    id: txn_id,
                    namespace,
                    connection_id,
                    now,
                    timeout_seconds,
                    authority: None,
                },
                || self.clock.unix_nanos(),
                delegated,
            )
            .map(|admission| admission.into_response(txn_id))
    }

    /// Begin or replay a transaction bound to the exact active generation.
    pub fn begin_scoped(
        &self,
        txn_id: TxnId,
        timeout_seconds: u32,
        authority: TxnAuthority,
    ) -> Result<TxnBeginResponse, OpError> {
        let mut entries = self.entries.lock();
        let now = self.clock.monotonic_now();
        entries.sweep(now);
        entries
            .admit(
                AdmissionRequest {
                    id: txn_id,
                    namespace: authority.namespace(),
                    connection_id: authority.connection_id(),
                    now,
                    timeout_seconds,
                    authority: Some(authority),
                },
                || self.clock.unix_nanos(),
                || None,
            )
            .map(|admission| admission.into_response(txn_id))
    }

    fn abort_commit(&self, txn_id: TxnId, operations_discarded: u32) -> Result<(), OpError> {
        self.entries.lock().update(txn_id, |entry| {
            entry.abort_commit(operations_discarded, self.clock.monotonic_now())
        })
    }

    fn restore_active_after_refusal(
        &self,
        txn_id: TxnId,
        buffer: TxnBuffer,
    ) -> Result<(), OpError> {
        self.entries
            .lock()
            .update(txn_id, |entry| entry.restore_active_after_refusal(buffer))
    }

    fn mark_committed(
        &self,
        txn_id: TxnId,
        response: TxnFinalCommit,
        cleanup: Option<Arc<PendingHypeCleanup>>,
    ) -> Result<(), OpError> {
        self.entries.lock().update(txn_id, |entry| {
            entry.mark_committed(response, self.clock.monotonic_now())?;
            entry.set_pending_hype_cleanup(cleanup);
            Ok(())
        })
    }

    fn clear_completed_hype(&self, txn_id: TxnId, cleanup: &Arc<PendingHypeCleanup>) {
        if cleanup.is_empty() {
            // An expired entry has already released its cleanup reference.
            let _ = self.entries.lock().update(txn_id, |entry| {
                entry.clear_pending_hype_cleanup(cleanup);
                Ok(())
            });
        }
    }
}

/// True iff a connection presenting `caller_connection_id` may act on a
/// txn opened by `entry_connection_id`.
///
/// A txn opened without a session (`entry_connection_id == [0; 16]` — the
/// in-process test path) imposes no ownership binding, so any caller may
/// act on it. Once a txn carries a real opener session, only that exact
/// session may touch it; every other connection (including a session-less
/// one) is turned away. Callers surface a rejection as `TxnNotFound` so a
/// foreign connection can't probe for another's transactions.
#[must_use]
pub fn txn_owned_by(entry_connection_id: [u8; 16], caller_connection_id: [u8; 16]) -> bool {
    entry_connection_id == [0u8; 16] || entry_connection_id == caller_connection_id
}

// ---------------------------------------------------------------------------
// Handlers.
// ---------------------------------------------------------------------------

pub async fn handle_txn_begin(
    req: TxnBeginRequest,
    connection_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<TxnBeginResponse, OpError> {
    let timeout_seconds = clamp_timeout(req.timeout_seconds);
    ctx.txn_store.begin(
        req.txn_id,
        timeout_seconds,
        connection_id,
        ctx.executor.caller_namespace,
        || {
            // Commit uses the authorized identity captured at begin.
            req.act_as.as_ref().map(|_| DelegatedIdentity {
                space_id: ctx.executor.caller_space,
                namespace: ctx.executor.caller_namespace,
                space_string: ctx.executor.caller_space_string.clone(),
            })
        },
    )
}

/// Admit a transaction whose exact-generation authority was resolved by the
/// server's space owner. The wire `act_as` value is intentionally not used as
/// authority; `TxnAuthority` contains the already-authorized effective actor.
pub fn begin_scoped(
    request: TxnBeginRequest,
    authority: TxnAuthority,
    store: &TxnStore,
) -> Result<TxnBeginResponse, OpError> {
    store.begin_scoped(
        request.txn_id,
        clamp_timeout(request.timeout_seconds),
        authority,
    )
}

enum CommitSubmitError {
    Lookup(OpError),
    Writer(brain_planner::WriterError),
}

pub async fn handle_txn_commit(
    req: TxnCommitRequest,
    ctx: &OpsContext,
) -> Result<TxnCommitResponse, OpError> {
    commit_with_submit(req, ctx, |write| async move {
        let writer = crate::handlers::writer_handle::real_writer_handle(ctx)
            .map_err(CommitSubmitError::Lookup)?;
        writer
            .submit(write)
            .await
            .map(drop)
            .map_err(CommitSubmitError::Writer)
    })
    .await
}

async fn commit_with_submit<F>(
    req: TxnCommitRequest,
    ctx: &OpsContext,
    submit: impl FnOnce(crate::write::Write) -> F,
) -> Result<TxnCommitResponse, OpError>
where
    F: std::future::Future<Output = Result<(), CommitSubmitError>>,
{
    let store = &*ctx.txn_store;

    let (mut buffer, delegated) =
        match store.claim_for_commit(req.txn_id, ctx.caller_connection_id)? {
            CommitClaim::Replay { response, cleanup } => {
                if let Some(cleanup) = cleanup {
                    if let Ok(_pass) = cleanup.pass.try_acquire() {
                        cleanup.run_pass(ctx).await;
                        store.clear_completed_hype(req.txn_id, &cleanup);
                    }
                }
                return Ok(response);
            }
            CommitClaim::Claimed { buffer, delegated } => (*buffer, delegated),
        };

    let ops_applied = buffer.ops_count();

    // Defense-in-depth: the append-time guard rejects any push that
    // would breach `MAX_TXN_OPS`, but a future code path that extends
    // the buffer through a different route would slip past it. Reject
    // an oversized buffer here too, before we touch the writer.
    let capacity_used = buffer.capacity_used();
    if capacity_used > MAX_TXN_OPS {
        record_commit_bookkeeping("abort", store.abort_commit(req.txn_id, ops_applied));
        return Err(OpError::TransactionTooLarge {
            ops: capacity_used,
            cap: MAX_TXN_OPS,
        });
    }

    // Build a single multi-phase Write from the buffer. The WAL
    // envelope (TxnBegin/Phase×N/TxnCommit) makes the whole commit
    // atomic; recovery's existing TXN state machine replays the
    // batch or discards it.
    let phases = match build_phases(&buffer) {
        Ok(phases) => phases,
        Err(error) => {
            record_commit_bookkeeping("abort", store.abort_commit(req.txn_id, ops_applied));
            return Err(error);
        }
    };
    // Deterministic WriteId from txn_id — a retried TXN_COMMIT under the
    // same txn_id resolves to the same idempotency cache key. The
    // request hash captures the phase plan so a buffer mutation
    // between the original commit and the retry surfaces as Conflict
    // instead of silently returning the cached ack.
    let write_id = write_id_from_txn(req.txn_id);
    let request_hash = hash_txn_commit_request(req.txn_id, &phases);
    // A txn begun with `act_as` commits every buffered write as the delegated
    // identity frozen at begin — not the identity of the connection that
    // happens to issue the commit. A non-delegated txn commits as the
    // committing connection's own key-bound identity (the two coincide when a
    // txn is opened and committed on one plain connection).
    let (space_id, namespace, space_string) = match &delegated {
        Some(d) => (d.space_id, d.namespace, d.space_string.clone()),
        None => (
            ctx.executor.caller_space,
            ctx.executor.caller_namespace,
            ctx.executor.caller_space_string.clone(),
        ),
    };
    let write = crate::write::Write::from_phases(write_id, space_id, phases)
        .with_namespace(namespace)
        .with_space_string(space_string)
        .with_request_hash(request_hash);
    match submit(write).await {
        Ok(()) => {}
        Err(CommitSubmitError::Lookup(err)) => {
            record_commit_bookkeeping(
                "restore",
                store.restore_active_after_refusal(req.txn_id, buffer),
            );
            return Err(err);
        }
        Err(CommitSubmitError::Writer(err)) => {
            if matches!(err, brain_planner::WriterError::PendingIndexFull { .. }) {
                record_commit_bookkeeping(
                    "restore",
                    store.restore_active_after_refusal(req.txn_id, buffer),
                );
            } else {
                record_commit_bookkeeping("abort", store.abort_commit(req.txn_id, ops_applied));
            }
            return Err(OpError::ExecError(brain_planner::ExecError::WriterFailed(
                err,
            )));
        }
    }

    // The writer removed the tombstoned memories' lexical documents when the
    // write committed; their HyPE question vectors are retired here.
    let cleanup = PendingHypeCleanup::new(namespace, std::mem::take(&mut buffer.tombstoned));
    let _pass = cleanup
        .as_ref()
        .map(|cleanup| cleanup.pass.try_acquire().expect("new cleanup pass"));
    let committed_at = store.clock.unix_nanos();
    record_commit_bookkeeping(
        "commit",
        store.mark_committed(
            req.txn_id,
            TxnFinalCommit {
                committed_at_unix_nanos: committed_at,
                operations_applied: ops_applied,
            },
            cleanup.clone(),
        ),
    );

    let response = TxnCommitResponse {
        txn_id: req.txn_id,
        committed_at_unix_nanos: committed_at,
        operations_applied: ops_applied,
    };
    drop(buffer);
    if let Some(cleanup) = cleanup.as_ref() {
        cleanup.run_pass(ctx).await;
        store.clear_completed_hype(req.txn_id, cleanup);
    }
    Ok(response)
}

fn record_commit_bookkeeping(transition: &'static str, result: Result<(), OpError>) {
    if let Err(error) = result {
        tracing::warn!(transition, error = %error, "transaction commit bookkeeping failed");
    }
}

pub async fn handle_txn_abort(
    req: TxnAbortRequest,
    ctx: &OpsContext,
) -> Result<TxnAbortResponse, OpError> {
    ctx.txn_store.abort(req.txn_id, ctx.caller_connection_id)
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

fn clamp_timeout(req: u32) -> u32 {
    let v = if req == 0 {
        DEFAULT_TIMEOUT_SECONDS
    } else {
        req
    };
    v.clamp(MIN_TIMEOUT_SECONDS, MAX_TIMEOUT_SECONDS)
}

/// Converts a `TxnBuffer` into the phases of one write, in the order the transaction admitted
/// its operations. An ENCODE contributes its `UpsertMemory` followed by a `Link` per inline
/// edge. A LINK or UNLINK can name a memory only after its ENCODE was admitted, so the memory
/// row lands before any edge that uses it, and the last LINK or UNLINK of an edge decides it.
fn build_phases(buffer: &TxnBuffer) -> Result<Vec<crate::write::Phase>, OpError> {
    use crate::write::phase::TombstoneMode as PhaseTombstoneMode;
    use crate::write::{Phase, TombstoneTarget};
    use brain_core::{EdgeKindRef, NodeRef, Salience};
    use brain_metadata::tables::edge::{derived_by, origin, zero_disambiguator};

    let operations = buffer.ordered_operations()?;
    let inline_edges: usize = buffer.encodes.iter().map(|e| e.edges.len()).sum();
    let mut phases: Vec<Phase> = Vec::with_capacity(operations.len() + inline_edges);

    for operation in operations {
        match operation {
            TxnBufferOperation::Encode(e) => {
                phases.push(Phase::UpsertMemory {
                    id: e.memory_id,
                    text: e.text.clone(),
                    vector: Box::new(e.vector),
                    kind: e.kind,
                    salience: Salience::new(e.salience_initial),
                    session_id: e.session_id,
                    subject: e.subject,
                    tier: e.tier,
                    created_at_unix_nanos: e.created_at_unix_nanos,
                    occurred_at_unix_nanos: e.occurred_at_unix_nanos,
                    arena_slot: e.memory_id.slot(),
                    embedding_model_fp: e.fingerprint,
                    content_hash: None,
                    deduplicate: false,
                });
                for edge in &e.edges {
                    phases.push(Phase::Link {
                        from: NodeRef::Memory(e.memory_id),
                        to: NodeRef::Memory(edge.target),
                        kind: EdgeKindRef::Builtin(edge.kind),
                        weight: edge.weight,
                        origin: origin::EXPLICIT,
                        derived_by: derived_by::CLIENT,
                        disambiguator: zero_disambiguator(),
                        created_at_unix_nanos: e.created_at_unix_nanos,
                    });
                }
            }
            TxnBufferOperation::Link(l) => phases.push(Phase::Link {
                from: NodeRef::Memory(l.source),
                to: NodeRef::Memory(l.target),
                kind: EdgeKindRef::Builtin(l.kind),
                weight: l.weight,
                origin: origin::EXPLICIT,
                derived_by: derived_by::CLIENT,
                disambiguator: zero_disambiguator(),
                created_at_unix_nanos: l.created_at_unix_nanos,
            }),
            TxnBufferOperation::Unlink(u) => phases.push(Phase::Unlink {
                from: NodeRef::Memory(u.source),
                to: NodeRef::Memory(u.target),
                kind: EdgeKindRef::Builtin(u.kind),
                disambiguator: zero_disambiguator(),
            }),
            TxnBufferOperation::Forget(f) => phases.push(Phase::Tombstone {
                target: TombstoneTarget::Memory {
                    id: f.memory_id,
                    mode: match f.mode {
                        brain_protocol::envelope::request::ForgetMode::Soft => {
                            PhaseTombstoneMode::Soft
                        }
                        brain_protocol::envelope::request::ForgetMode::Hard => {
                            PhaseTombstoneMode::Hard
                        }
                    },
                },
                reason: 1, // ClientRequest
                at_unix_nanos: f.created_at_unix_nanos,
            }),
        }
    }

    Ok(phases)
}

// Re-export for the lens.
pub use self::{
    BufferedEncode as PendingMemory, BufferedForget as PendingForget, BufferedLink as PendingLink,
    BufferedUnlink as PendingUnlink,
};

/// Deterministic WriteId for a TXN_COMMIT. TxnCommitRequest has no
/// `request_id`, so we derive the WriteId from the `txn_id` itself —
/// a retried commit under the same txn_id maps to the same cache slot.
fn write_id_from_txn(txn_id: TxnId) -> crate::write::WriteId {
    crate::write::WriteId::from_bytes(txn_id)
}

/// BLAKE3 over the canonical TXN_COMMIT plan: txn_id plus the Debug
/// form of every phase. Debug is stable per project convention; the
/// fold lets the idempotency cache detect a retry against a mutated
/// buffer (different phases) and surface Conflict instead of silently
/// returning the cached ack.
fn hash_txn_commit_request(txn_id: TxnId, phases: &[crate::write::Phase]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"txn_commit:");
    h.update(&txn_id);
    h.update(b"\0");
    for phase in phases {
        h.update(phase.tag().as_bytes());
        h.update(b"\0");
        let dbg = format!("{phase:?}");
        h.update(dbg.as_bytes());
        h.update(b"\0");
    }
    *h.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{keyed_ops_context_for_tests, run_in_glommio};
    use brain_planner::{ExecError, WriterError};
    use std::sync::Arc;

    use std::time::Duration;

    fn scoped_authority(
        space_byte: u8,
        generation_byte: u8,
        connection_id: [u8; 16],
    ) -> TxnAuthority {
        let space = SpaceId::from([space_byte; 16]);
        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([0xA1; 16]),
            space,
            uuid::Uuid::from_bytes([generation_byte; 16]),
        )
        .unwrap();
        TxnAuthority::new(
            identity,
            NamespaceId::from(17),
            space,
            format!("space-{space_byte}"),
            Some(SubjectId::from_bytes([0xB1; 16])),
            TrustTier::Asserted,
            connection_id,
        )
        .unwrap()
    }

    fn scoped_buffered_encode(
        authority: &TxnAuthority,
        memory_id: MemoryId,
        request_id: [u8; 16],
        request_hash: [u8; 32],
    ) -> BufferedEncode {
        let session_id = SessionId::from(0xA2_u64);
        let subject = authority
            .subject()
            .map(MemorySubject::new)
            .transpose()
            .unwrap();
        let metadata = MemoryMetadata::new_active(
            memory_id,
            authority.namespace(),
            authority.space(),
            session_id,
            memory_id.slot(),
            memory_id.version(),
            subject,
            authority.tier(),
            MemoryKind::Episodic,
            [0xA3; 16],
            0.5,
            4,
            123,
        );
        BufferedEncode {
            memory_id,
            metadata,
            text: "test".into(),
            vector: [0.25; brain_embed::VECTOR_DIM],
            edges: Vec::new(),
            kind: MemoryKind::Episodic,
            session_id,
            salience_initial: 0.5,
            fingerprint: [0xA3; 16],
            request_id,
            request_hash,
            created_at_unix_nanos: 123,
            occurred_at_unix_nanos: None,
            space_id: authority.space(),
            subject,
            tier: authority.tier(),
        }
    }

    #[test]
    fn txn_scope_authority_constructor_rejects_invalid_identity() {
        let space = SpaceId::from([1; 16]);
        let wrong_space_identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([2; 16]),
            space,
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        assert!(TxnAuthority::new(
            wrong_space_identity,
            NamespaceId::from(1),
            SpaceId::from([4; 16]),
            String::new(),
            None,
            TrustTier::Asserted,
            [5; 16],
        )
        .is_err());

        assert!(TxnAuthority::new(
            wrong_space_identity,
            NamespaceId::SYSTEM,
            space,
            String::new(),
            None,
            TrustTier::Asserted,
            [5; 16],
        )
        .is_err());
    }

    #[test]
    fn txn_scope_authority_pins_generation_actor_and_connection() {
        let store = TxnStore::new();
        let txn_id = [0xC1; 16];
        let authority = scoped_authority(1, 2, [3; 16]);
        let first = store
            .begin_scoped(txn_id, DEFAULT_TIMEOUT_SECONDS, authority.clone())
            .unwrap();
        let replay = store.begin_scoped(txn_id, 1, authority.clone()).unwrap();
        assert_eq!(first, replay);

        let calls = std::cell::Cell::new(0);
        store
            .with_scoped_buffer(txn_id, &authority, |_| {
                calls.set(calls.get() + 1);
                Ok(())
            })
            .unwrap();
        for changed in [
            scoped_authority(1, 9, [3; 16]),
            scoped_authority(2, 2, [3; 16]),
            scoped_authority(1, 2, [4; 16]),
        ] {
            assert!(matches!(
                store.with_scoped_buffer(txn_id, &changed, |_| {
                    calls.set(99);
                    Ok(())
                }),
                Err(OpError::TxnNotFound)
            ));
            assert!(matches!(
                store.begin_scoped(txn_id, DEFAULT_TIMEOUT_SECONDS, changed),
                Err(OpError::TxnNotFound)
            ));
        }
        assert_eq!(calls.get(), 1, "rejected scopes never touch the buffer");
    }

    #[test]
    fn txn_request_authority_matches_all_authenticated_scope_facts() {
        let store = TxnStore::new();
        let txn_id = [0xC7; 16];
        let authority = scoped_authority(3, 4, [5; 16]);
        store
            .begin_scoped(txn_id, DEFAULT_TIMEOUT_SECONDS, authority.clone())
            .unwrap();
        let request = |namespace, space, name: &str, subject, tier, connection| {
            TxnRequestScope::new(namespace, space, name.to_owned(), subject, tier, connection)
                .unwrap()
        };
        let exact = request(
            authority.namespace(),
            authority.space(),
            authority.space_string(),
            authority.subject(),
            authority.tier(),
            authority.connection_id(),
        );
        assert_eq!(
            store.scoped_authority_for_request(txn_id, &exact).unwrap(),
            authority
        );

        for changed in [
            request(
                NamespaceId::from(18),
                authority.space(),
                authority.space_string(),
                authority.subject(),
                authority.tier(),
                authority.connection_id(),
            ),
            request(
                authority.namespace(),
                SpaceId::from([0x44; 16]),
                authority.space_string(),
                authority.subject(),
                authority.tier(),
                authority.connection_id(),
            ),
            request(
                authority.namespace(),
                authority.space(),
                authority.space_string(),
                Some(SubjectId::from_bytes([0x45; 16])),
                authority.tier(),
                authority.connection_id(),
            ),
            request(
                authority.namespace(),
                authority.space(),
                authority.space_string(),
                authority.subject(),
                TrustTier::Curated,
                authority.connection_id(),
            ),
            request(
                authority.namespace(),
                authority.space(),
                authority.space_string(),
                authority.subject(),
                authority.tier(),
                [0x46; 16],
            ),
        ] {
            assert!(matches!(
                store.scoped_authority_for_request(txn_id, &changed),
                Err(OpError::TxnNotFound)
            ));
        }
        assert!(matches!(
            store.with_scoped_buffer(txn_id, &authority, |_| Ok(())),
            Ok(())
        ));
    }

    #[test]
    fn txn_scope_legacy_access_refuses_without_touching_state_or_buffer() {
        let store = TxnStore::new();
        let txn_id = [0xC2; 16];
        let authority = scoped_authority(8, 9, [7; 16]);
        store
            .begin_scoped(txn_id, DEFAULT_TIMEOUT_SECONDS, authority.clone())
            .unwrap();
        store
            .with_scoped_buffer(txn_id, &authority, |buffer| {
                fill_buffer(buffer, 2);
                Ok(())
            })
            .unwrap();

        let calls = std::cell::Cell::new(0);
        assert!(matches!(
            store.with_buffer(txn_id, [7; 16], |_| {
                calls.set(calls.get() + 1);
                Ok(())
            }),
            Err(OpError::TxnNotFound)
        ));
        assert!(matches!(
            store.validate_active(txn_id, [7; 16]),
            Err(OpError::TxnNotFound)
        ));
        assert!(matches!(
            store.claim_for_commit(txn_id, [7; 16]),
            Err(OpError::TxnNotFound)
        ));
        assert!(matches!(
            store.abort(txn_id, [7; 16]),
            Err(OpError::TxnNotFound)
        ));

        {
            let entries = store.entries.lock();
            let entry = entries.get(&txn_id).expect("scoped entry remains admitted");
            assert_eq!(entry.state(), TxnState::Active);
            assert_eq!(entry.authority(), Some(&authority));
        }
        let retained_ops = store
            .with_scoped_buffer(txn_id, &authority, |buffer| Ok(buffer.ops_count()))
            .unwrap();
        assert_eq!(
            retained_ops, 2,
            "legacy APIs must preserve the scoped buffer"
        );
        assert_eq!(calls.get(), 0, "refused access must not invoke its closure");
    }

    #[test]
    fn txn_scope_terminal_authority_claim_abort_and_replay() {
        let store = TxnStore::new();
        let txn_id = [0xC3; 16];
        let authority = scoped_authority(10, 11, [12; 16]);
        store
            .begin_scoped(txn_id, DEFAULT_TIMEOUT_SECONDS, authority.clone())
            .unwrap();
        store
            .with_scoped_buffer(txn_id, &authority, |buffer| {
                fill_buffer(buffer, 3);
                Ok(())
            })
            .unwrap();

        for changed in [
            scoped_authority(10, 13, [12; 16]),
            scoped_authority(14, 11, [12; 16]),
            scoped_authority(10, 11, [15; 16]),
        ] {
            assert!(matches!(
                store.claim_scoped_for_commit(txn_id, &changed),
                Err(OpError::TxnNotFound)
            ));
            assert!(matches!(
                store.abort_scoped(txn_id, &changed),
                Err(OpError::TxnNotFound)
            ));
        }
        {
            let entries = store.entries.lock();
            let entry = entries.get(&txn_id).unwrap();
            assert_eq!(entry.state(), TxnState::Active);
        }
        let retained_ops = store
            .with_scoped_buffer(txn_id, &authority, |buffer| Ok(buffer.ops_count()))
            .unwrap();
        assert_eq!(retained_ops, 3);

        let ScopedCommitClaim::Claimed {
            buffer,
            authority: pinned,
        } = store.claim_scoped_for_commit(txn_id, &authority).unwrap()
        else {
            panic!("first matching commit claim must own the buffer");
        };
        assert_eq!(pinned, authority);
        assert_eq!(buffer.ops_count(), 3);
        assert!(matches!(
            store.with_scoped_buffer(txn_id, &authority, |_| Ok(())),
            Err(OpError::TxnExpired)
        ));

        store
            .entries
            .lock()
            .update(txn_id, |entry| {
                entry.mark_committed(
                    TxnFinalCommit {
                        committed_at_unix_nanos: 99,
                        operations_applied: 3,
                    },
                    Instant::now(),
                )
            })
            .unwrap();
        assert!(matches!(
            store.claim_scoped_for_commit(txn_id, &authority),
            Ok(ScopedCommitClaim::Replay(TxnCommitResponse {
                committed_at_unix_nanos: 99,
                operations_applied: 3,
                ..
            }))
        ));

        let abort_store = TxnStore::new();
        let abort_id = [0xC4; 16];
        abort_store
            .begin_scoped(abort_id, DEFAULT_TIMEOUT_SECONDS, authority.clone())
            .unwrap();
        abort_store
            .with_scoped_buffer(abort_id, &authority, |buffer| {
                fill_buffer(buffer, 2);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            abort_store.abort_scoped(abort_id, &authority).unwrap(),
            TxnAbortResponse {
                txn_id: abort_id,
                operations_discarded: 2,
            }
        );
        assert!(matches!(
            abort_store.abort_scoped(abort_id, &authority),
            Ok(TxnAbortResponse {
                operations_discarded: 2,
                ..
            })
        ));
    }

    #[test]
    fn txn_scoped_commit_finalization() {
        let store = TxnStore::new();
        let txn_id = [0xC8; 16];
        let authority = scoped_authority(31, 32, [33; 16]);
        store
            .begin_scoped(txn_id, DEFAULT_TIMEOUT_SECONDS, authority.clone())
            .unwrap();
        store
            .with_scoped_buffer(txn_id, &authority, |buffer| {
                fill_buffer(buffer, 4);
                Ok(())
            })
            .unwrap();

        let ScopedCommitClaim::Claimed { buffer, .. } =
            store.claim_scoped_for_commit(txn_id, &authority).unwrap()
        else {
            panic!("first commit must own the active buffer");
        };
        let changed = scoped_authority(31, 32, [34; 16]);
        assert!(matches!(
            store.mark_scoped_committed(
                txn_id,
                &changed,
                TxnFinalCommit {
                    committed_at_unix_nanos: 90,
                    operations_applied: 4,
                }
            ),
            Err(OpError::TxnNotFound)
        ));
        store
            .restore_scoped_commit(txn_id, &authority, buffer)
            .unwrap();
        assert_eq!(
            store
                .with_scoped_buffer(txn_id, &authority, |buffer| Ok(buffer.ops_count()))
                .unwrap(),
            4
        );

        let ScopedCommitClaim::Claimed { buffer, .. } =
            store.claim_scoped_for_commit(txn_id, &authority).unwrap()
        else {
            panic!("restored commit must be claimable");
        };
        drop(buffer);
        store
            .mark_scoped_committed(
                txn_id,
                &authority,
                TxnFinalCommit {
                    committed_at_unix_nanos: 91,
                    operations_applied: 4,
                },
            )
            .unwrap();
        assert!(matches!(
            store.claim_scoped_for_commit(txn_id, &authority),
            Ok(ScopedCommitClaim::Replay(TxnCommitResponse {
                committed_at_unix_nanos: 91,
                operations_applied: 4,
                ..
            }))
        ));

        let abort_id = [0xC9; 16];
        store
            .begin_scoped(abort_id, DEFAULT_TIMEOUT_SECONDS, authority.clone())
            .unwrap();
        let ScopedCommitClaim::Claimed { buffer, .. } =
            store.claim_scoped_for_commit(abort_id, &authority).unwrap()
        else {
            panic!("abort fixture commit must be claimed");
        };
        drop(buffer);
        store.abort_scoped_commit(abort_id, &authority, 0).unwrap();
        assert_eq!(
            store.abort_scoped(abort_id, &authority).unwrap(),
            TxnAbortResponse {
                txn_id: abort_id,
                operations_discarded: 0,
            }
        );
    }

    #[test]
    fn txn_scoped_encode_admission_api() {
        let authority = scoped_authority(21, 22, [23; 16]);
        let txn_id = [0xC5; 16];
        let store = TxnStore::new();
        store
            .begin_scoped(txn_id, DEFAULT_TIMEOUT_SECONDS, authority.clone())
            .unwrap();
        let memory_id = MemoryId::pack(authority.namespace().raw(), 7, 2);
        let request_id = [0xC6; 16];
        let request_hash = [0xC7; 32];
        assert_eq!(
            store
                .scoped_encode_replay(txn_id, &authority, request_id, request_hash)
                .unwrap(),
            None
        );
        assert_eq!(
            store
                .admit_scoped_encode(
                    txn_id,
                    &authority,
                    scoped_buffered_encode(&authority, memory_id, request_id, request_hash),
                )
                .unwrap(),
            memory_id
        );
        assert_eq!(
            store
                .scoped_encode_replay(txn_id, &authority, request_id, request_hash)
                .unwrap(),
            Some(memory_id)
        );

        let conflict = store.admit_scoped_encode(
            txn_id,
            &authority,
            scoped_buffered_encode(&authority, memory_id, request_id, [0xC8; 32]),
        );
        assert!(matches!(conflict, Err(OpError::Conflict(_))));

        let mut foreign = scoped_buffered_encode(&authority, memory_id, [0xC9; 16], [0xCA; 32]);
        foreign.space_id = SpaceId::from([0xCB; 16]);
        assert!(matches!(
            store.admit_scoped_encode(txn_id, &authority, foreign),
            Err(OpError::TxnNotFound)
        ));

        let count = store
            .with_scoped_buffer(txn_id, &authority, |buffer| Ok(buffer.ops_count()))
            .unwrap();
        assert_eq!(
            count, 1,
            "conflicts and scope mismatch leave buffer unchanged"
        );

        let full_store = TxnStore::new();
        let full_id = [0xCC; 16];
        full_store
            .begin_scoped(full_id, DEFAULT_TIMEOUT_SECONDS, authority.clone())
            .unwrap();
        full_store
            .with_scoped_buffer(full_id, &authority, |buffer| {
                fill_buffer(buffer, MAX_TXN_OPS as usize);
                Ok(())
            })
            .unwrap();
        assert!(matches!(
            full_store.admit_scoped_encode(
                full_id,
                &authority,
                scoped_buffered_encode(
                    &authority,
                    MemoryId::pack(authority.namespace().raw(), 8, 1),
                    [0xCD; 16],
                    [0xCE; 32],
                ),
            ),
            Err(OpError::TransactionTooLarge { .. })
        ));
        let full_count = full_store
            .with_scoped_buffer(full_id, &authority, |buffer| Ok(buffer.ops_count()))
            .unwrap();
        assert_eq!(full_count, MAX_TXN_OPS);
    }

    #[test]
    fn txn_scope_authority_refuses_scoped_unscoped_id_collision() {
        let txn_id = [0xD1; 16];
        let store = TxnStore::new();
        store
            .begin(
                txn_id,
                DEFAULT_TIMEOUT_SECONDS,
                [1; 16],
                NamespaceId::SYSTEM,
                || None,
            )
            .unwrap();
        assert!(matches!(
            store.begin_scoped(
                txn_id,
                DEFAULT_TIMEOUT_SECONDS,
                scoped_authority(1, 2, [1; 16])
            ),
            Err(OpError::TxnNotFound)
        ));

        let other = TxnStore::new();
        other
            .begin_scoped(
                txn_id,
                DEFAULT_TIMEOUT_SECONDS,
                scoped_authority(1, 2, [1; 16]),
            )
            .unwrap();
        assert!(matches!(
            other.begin(
                txn_id,
                DEFAULT_TIMEOUT_SECONDS,
                [1; 16],
                NamespaceId::SYSTEM,
                || None,
            ),
            Err(OpError::TxnNotFound)
        ));
    }

    struct TestClock {
        now: Mutex<Instant>,
        unix: std::sync::atomic::AtomicU64,
        unix_reads: std::sync::atomic::AtomicU64,
    }

    impl TestClock {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                now: Mutex::new(Instant::now()),
                unix: std::sync::atomic::AtomicU64::new(1_000_000_000_000),
                unix_reads: std::sync::atomic::AtomicU64::new(0),
            })
        }

        fn unix_reads(&self) -> u64 {
            self.unix_reads.load(std::sync::atomic::Ordering::Relaxed)
        }

        fn advance(&self, by: Duration) {
            *self.now.lock() += by;
        }

        fn set_unix(&self, unix: u64) {
            self.unix.store(unix, std::sync::atomic::Ordering::Relaxed);
        }
    }

    impl TestClock {
        fn set_instant(&self, now: Instant) {
            let mut current = self.now.lock();
            assert!(now >= *current);
            *current = now;
        }
    }

    impl TxnClock for TestClock {
        fn monotonic_now(&self) -> Instant {
            *self.now.lock()
        }
        fn unix_nanos(&self) -> u64 {
            self.unix_reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.unix.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    pub fn injected_horizon() -> Instant {
        let mut horizon = Instant::now();
        for shift in (0..64).rev() {
            if let Some(next) = horizon.checked_add(Duration::from_secs(1u64 << shift)) {
                horizon = next;
            }
        }
        for shift in (0..30).rev() {
            if let Some(next) = horizon.checked_add(Duration::from_nanos(1u64 << shift)) {
                horizon = next;
            }
        }
        assert!(horizon.checked_add(Duration::from_nanos(1)).is_none());
        horizon
    }

    fn clock_context() -> (tempfile::TempDir, OpsContext, Arc<TestClock>) {
        let clock = TestClock::new();
        let (dir, ctx) = txn_test_context();
        let ctx = ctx.with_txn_store(Arc::new(TxnStore::with_clock(clock.clone())));
        (dir, ctx, clock)
    }

    struct TxnTestEmbedder;

    impl brain_embed::Dispatcher for TxnTestEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async { unreachable!() })
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async { unreachable!() })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    struct WrongWriter;

    impl brain_planner::WriterHandle for WrongWriter {
        fn reserve_memory_id(
            &self,
            _: brain_core::NamespaceId,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<MemoryId, WriterError>> + '_>>
        {
            Box::pin(async { unreachable!() })
        }
    }

    fn txn_test_context() -> (tempfile::TempDir, OpsContext) {
        let dir = tempfile::tempdir().unwrap();
        let fixture = keyed_ops_context_for_tests(Arc::new(TxnTestEmbedder), dir.path());
        (dir, fixture.ctx)
    }

    fn test_begin_request(txn_id: TxnId) -> TxnBeginRequest {
        TxnBeginRequest {
            txn_id,
            timeout_seconds: DEFAULT_TIMEOUT_SECONDS,
            act_as: None,
        }
    }

    /// Stuff `count` no-op forgets into the buffer to drive
    /// `ops_count` to a known value. The contents don't matter — the
    /// cap check looks only at the running total.
    fn fill_buffer(buf: &mut TxnBuffer, count: usize) {
        for i in 0..count {
            buf.forgets.push(BufferedForget {
                memory_id: MemoryId::from(u128::from(i as u64) + 1),
                mode: ForgetMode::Soft,
                request_id: [0u8; 16],
                request_hash: [0u8; 32],
                created_at_unix_nanos: 0,
                space_id: brain_core::SpaceId(uuid::Uuid::nil()),
            });
        }
    }

    #[test]
    fn txn_forget_overlay_revision() {
        let mut buffer = TxnBuffer::default();
        let forget = BufferedForget {
            memory_id: MemoryId::from(1u128),
            mode: ForgetMode::Soft,
            request_id: [1; 16],
            request_hash: [1; 32],
            created_at_unix_nanos: 0,
            space_id: SpaceId(uuid::Uuid::nil()),
        };
        let stale = buffer.forget_overlay_revision();
        let earlier = BufferedForget {
            memory_id: MemoryId::from(2u128),
            request_id: [2; 16],
            request_hash: [2; 32],
            ..forget
        };
        buffer.record_forget(earlier, brain_planner::ForgetOutcome::Tombstoned, 0);
        let preview = |edges| Ok((brain_planner::ForgetOutcome::Tombstoned, edges));
        assert!(buffer
            .record_forget_if_current(&stale, forget, preview(9))
            .unwrap()
            .is_none());
        assert!(buffer
            .replay_forget(forget.request_id, forget.request_hash)
            .unwrap()
            .is_none());
        assert!(!buffer.tombstoned.contains(&forget.memory_id));

        let current = buffer.forget_overlay_revision();
        let response = buffer
            .record_forget_if_current(&current, forget, preview(8))
            .unwrap()
            .unwrap();
        assert_eq!(response.edges_removed, 8);
        assert!(buffer.tombstoned.contains(&forget.memory_id));
        let replay = buffer
            .record_forget_if_current(&stale, forget, preview(9))
            .unwrap()
            .unwrap();
        assert_eq!(replay.edges_removed, 8);
        assert_eq!(buffer.ops_count(), 2);

        let mut replacement = TxnBuffer::default();
        replacement.forget_overlay_revision();
        assert!(replacement
            .record_forget_if_current(&stale, forget, preview(9))
            .unwrap()
            .is_none());
    }

    fn txn_forget_member(raw: u128, mode: ForgetMode) -> BufferedForget {
        BufferedForget {
            memory_id: MemoryId::from(raw),
            mode,
            request_id: [raw as u8; 16],
            request_hash: [raw as u8; 32],
            created_at_unix_nanos: 0,
            space_id: SpaceId(uuid::Uuid::nil()),
        }
    }

    fn txn_forget_ids(buffer: &TxnBuffer) -> Vec<u128> {
        buffer
            .ordered_operations()
            .unwrap()
            .into_iter()
            .filter_map(|operation| match operation {
                TxnBufferOperation::Forget(forget) => Some(forget.memory_id.raw()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn txn_forget_no_op_outcomes_add_no_member() {
        for outcome in [
            brain_planner::ForgetOutcome::MemoryNotFound,
            brain_planner::ForgetOutcome::AlreadyTombstoned,
        ] {
            let mut buffer = TxnBuffer::default();
            let forget = txn_forget_member(1, ForgetMode::Soft);
            let response = buffer.record_forget(forget, outcome, 3);
            assert!(response.was_already_forgotten);
            assert_eq!(response.edges_removed, 3);
            assert_eq!(buffer.ops_count(), 0);
            assert!(txn_forget_ids(&buffer).is_empty());
            assert!(!buffer.tombstoned.contains(&forget.memory_id));
            let replay = buffer
                .replay_forget(forget.request_id, forget.request_hash)
                .unwrap()
                .unwrap();
            assert_eq!(replay, response);
        }
    }

    #[test]
    fn txn_forget_missing_target_encoded_earlier_adds_one_member_in_order() {
        let authority = scoped_authority(1, 2, [3; 16]);
        let mut buffer = TxnBuffer::default();
        let memory_id = MemoryId::from(7u128);
        buffer
            .push_encode(scoped_buffered_encode(
                &authority, memory_id, [0xE1; 16], [0xE2; 32],
            ))
            .unwrap();
        let response = buffer.record_forget(
            txn_forget_member(7, ForgetMode::Soft),
            brain_planner::ForgetOutcome::Tombstoned,
            0,
        );
        assert!(!response.was_already_forgotten);
        let operations = buffer.ordered_operations().unwrap();
        assert_eq!(operations.len(), 2);
        assert!(matches!(operations[0], TxnBufferOperation::Encode(_)));
        assert!(matches!(
            operations[1],
            TxnBufferOperation::Forget(forget) if forget.memory_id == memory_id
        ));
        assert_eq!(txn_forget_ids(&buffer), vec![7]);
    }

    #[test]
    fn txn_forget_soft_then_hard_adds_one_member_each_in_order() {
        let mut buffer = TxnBuffer::default();
        buffer.record_forget(
            txn_forget_member(5, ForgetMode::Soft),
            brain_planner::ForgetOutcome::Tombstoned,
            0,
        );
        buffer.record_forget(
            txn_forget_member(5, ForgetMode::Hard),
            brain_planner::ForgetOutcome::Tombstoned,
            0,
        );
        assert_eq!(buffer.ops_count(), 2);
        let modes: Vec<_> = buffer
            .ordered_operations()
            .unwrap()
            .into_iter()
            .map(|operation| match operation {
                TxnBufferOperation::Forget(forget) => forget.mode,
                _ => panic!("expected only FORGET members"),
            })
            .collect();
        assert_eq!(modes, vec![ForgetMode::Soft, ForgetMode::Hard]);
    }

    #[test]
    fn check_capacity_for_push_passes_below_cap() {
        let mut buf = TxnBuffer::default();
        fill_buffer(&mut buf, (MAX_TXN_OPS - 1) as usize);
        // Pushing the 1000th op is fine — the cap is exclusive of the
        // pending push, so a count of 999 still has room.
        buf.check_capacity_for_push()
            .expect("999/1000 buffer must accept one more push");
    }

    #[test]
    fn check_capacity_for_push_rejects_at_cap() {
        let mut buf = TxnBuffer::default();
        fill_buffer(&mut buf, MAX_TXN_OPS as usize);
        // Pushing the 1001st op fails — the buffer is already at
        // MAX_TXN_OPS and one more would breach the cap.
        let err = buf
            .check_capacity_for_push()
            .expect_err("at-cap buffer must reject the next push");
        match err {
            OpError::TransactionTooLarge { ops, cap } => {
                assert_eq!(ops, MAX_TXN_OPS);
                assert_eq!(cap, MAX_TXN_OPS);
            }
            other => panic!("expected TransactionTooLarge, got {other:?}"),
        }
    }

    #[test]
    fn check_capacity_for_push_rejects_when_already_over_cap() {
        // Defense-in-depth case: if a future code path somehow pushed
        // past the cap, the check must still reject — never silently
        // accept an over-sized buffer.
        let mut buf = TxnBuffer::default();
        fill_buffer(&mut buf, (MAX_TXN_OPS as usize) + 5);
        let err = buf
            .check_capacity_for_push()
            .expect_err("over-cap buffer must reject");
        match err {
            OpError::TransactionTooLarge { ops, cap } => {
                assert_eq!(ops, MAX_TXN_OPS + 5);
                assert_eq!(cap, MAX_TXN_OPS);
            }
            other => panic!("expected TransactionTooLarge, got {other:?}"),
        }
    }

    #[test]
    fn ops_count_sums_across_kinds() {
        // Sanity: the cap is enforced against the total — encodes +
        // forgets + links + unlinks all count equally. Future cap
        // refactors must preserve this property.
        let mut buf = TxnBuffer::default();
        fill_buffer(&mut buf, 3);
        // Forge three different op kinds via direct pushes (the
        // BufferedX shapes don't need plausible payloads for the
        // count check).
        buf.links.push(BufferedLink {
            source: MemoryId::from(1u128),
            target: MemoryId::from(2u128),
            kind: EdgeKind::Caused,
            weight: 1.0,
            request_id: [0u8; 16],
            request_hash: [0u8; 32],
            created_at_unix_nanos: 0,
            space_id: brain_core::SpaceId(uuid::Uuid::nil()),
        });
        buf.unlinks.push(BufferedUnlink {
            source: MemoryId::from(3u128),
            target: MemoryId::from(4u128),
            kind: EdgeKind::Caused,
            request_id: [0u8; 16],
            request_hash: [0u8; 32],
            created_at_unix_nanos: 0,
            space_id: brain_core::SpaceId(uuid::Uuid::nil()),
        });
        assert_eq!(buf.ops_count(), 5);
    }

    fn edge_id(raw: u128) -> MemoryId {
        MemoryId::from(raw)
    }

    fn buffer_link(buf: &mut TxnBuffer, source: u128, kind: EdgeKind, target: u128, weight: f32) {
        buf.push_link(BufferedLink {
            source: edge_id(source),
            target: edge_id(target),
            kind,
            weight,
            request_id: [0; 16],
            request_hash: [0; 32],
            created_at_unix_nanos: 0,
            space_id: SpaceId(uuid::Uuid::nil()),
        })
        .unwrap();
    }

    fn buffer_unlink(buf: &mut TxnBuffer, source: u128, kind: EdgeKind, target: u128) {
        buf.push_unlink(BufferedUnlink {
            source: edge_id(source),
            target: edge_id(target),
            kind,
            request_id: [0; 16],
            request_hash: [0; 32],
            created_at_unix_nanos: 0,
            space_id: SpaceId(uuid::Uuid::nil()),
        })
        .unwrap();
        buf.mark_edge_unlinked(edge_id(source), kind, edge_id(target));
    }

    #[test]
    fn txn_edge_unlink_then_link_leaves_the_edge_linked() {
        let mut buf = TxnBuffer::default();
        buffer_unlink(&mut buf, 1, EdgeKind::Caused, 2);
        buffer_link(&mut buf, 1, EdgeKind::Caused, 2, 0.6);
        assert_eq!(
            buf.pending_edge(edge_id(1), EdgeKind::Caused, edge_id(2)),
            Some(PendingEdgeState::Linked { weight: 0.6 })
        );
        assert!(!buf.edge_is_unlinked(edge_id(1), EdgeKind::Caused, edge_id(2)));
        assert!(buf.edge_exists(edge_id(1), EdgeKind::Caused, edge_id(2), false));
        assert!(!buf.edge_exists(edge_id(2), EdgeKind::Caused, edge_id(1), false));
    }

    #[test]
    fn txn_edge_link_then_unlink_leaves_the_edge_unlinked() {
        let mut buf = TxnBuffer::default();
        buffer_link(&mut buf, 1, EdgeKind::Caused, 2, 0.6);
        buffer_unlink(&mut buf, 1, EdgeKind::Caused, 2);
        assert_eq!(
            buf.pending_edge(edge_id(1), EdgeKind::Caused, edge_id(2)),
            Some(PendingEdgeState::Unlinked)
        );
        assert!(!buf.edge_exists(edge_id(1), EdgeKind::Caused, edge_id(2), true));
        assert!(buf.linked_edges_at(edge_id(1)).is_empty());
    }

    #[test]
    fn txn_edge_symmetric_reverse_unlink_cancels_a_link() {
        let mut buf = TxnBuffer::default();
        buffer_link(&mut buf, 1, EdgeKind::SimilarTo, 2, 0.6);
        buffer_unlink(&mut buf, 2, EdgeKind::SimilarTo, 1);
        for (source, target) in [(1, 2), (2, 1)] {
            assert!(buf.edge_is_unlinked(edge_id(source), EdgeKind::SimilarTo, edge_id(target)));
            assert!(!buf.edge_exists(edge_id(source), EdgeKind::SimilarTo, edge_id(target), true));
        }
        assert!(buf.linked_edges_at(edge_id(1)).is_empty());
        assert_eq!(
            buf.unlinked_edges_at(edge_id(1)),
            HashSet::from([
                (edge_id(1), EdgeKind::SimilarTo, edge_id(2)),
                (edge_id(2), EdgeKind::SimilarTo, edge_id(1)),
            ])
        );
        assert_eq!(buf.pending_edges().count(), 1);
    }

    #[test]
    fn txn_edge_forget_count_and_link_already_existed_follow_operation_order() {
        let mut buf = TxnBuffer::default();
        // Committed symmetric edge 1-2, unlinked then relinked in reverse.
        buffer_unlink(&mut buf, 1, EdgeKind::SimilarTo, 2);
        assert!(!buf.edge_exists(edge_id(2), EdgeKind::SimilarTo, edge_id(1), true));
        buffer_link(&mut buf, 2, EdgeKind::SimilarTo, 1, 0.4);
        // Directed edge 1->3 linked, unlinked, linked, unlinked.
        buffer_link(&mut buf, 1, EdgeKind::Caused, 3, 0.5);
        buffer_unlink(&mut buf, 1, EdgeKind::Caused, 3);
        buffer_link(&mut buf, 1, EdgeKind::Caused, 3, 0.5);
        assert!(buf.edge_exists(edge_id(1), EdgeKind::Caused, edge_id(3), false));
        buffer_unlink(&mut buf, 1, EdgeKind::Caused, 3);
        assert!(!buf.edge_exists(edge_id(1), EdgeKind::Caused, edge_id(3), false));
        // Directed edge 4->1 unlinked then linked.
        buffer_unlink(&mut buf, 4, EdgeKind::Supports, 1);
        buffer_link(&mut buf, 4, EdgeKind::Supports, 1, 1.0);

        assert_eq!(
            buf.linked_edges_at(edge_id(1)),
            HashSet::from([
                (edge_id(1), EdgeKind::SimilarTo, edge_id(2)),
                (edge_id(2), EdgeKind::SimilarTo, edge_id(1)),
                (edge_id(4), EdgeKind::Supports, edge_id(1)),
            ])
        );
        assert_eq!(
            buf.unlinked_edges_at(edge_id(1)),
            HashSet::from([(edge_id(1), EdgeKind::Caused, edge_id(3))])
        );
        assert!(buf.edge_exists(edge_id(1), EdgeKind::SimilarTo, edge_id(2), false));
        assert!(buf.edge_exists(edge_id(4), EdgeKind::Supports, edge_id(1), false));
    }

    #[test]
    fn txn_build_phases_follow_admission_order() {
        use crate::write::Phase;

        let mut buf = TxnBuffer::default();
        buffer_link(&mut buf, 1, EdgeKind::Caused, 2, 0.6);
        buffer_unlink(&mut buf, 1, EdgeKind::Caused, 2);
        buffer_link(&mut buf, 1, EdgeKind::Caused, 2, 0.8);
        let phases = build_phases(&buf).unwrap();
        assert_eq!(phases.len(), 3);
        assert!(matches!(phases[0], Phase::Link { weight, .. } if weight == 0.6));
        assert!(matches!(phases[1], Phase::Unlink { .. }));
        assert!(matches!(phases[2], Phase::Link { weight, .. } if weight == 0.8));
    }

    #[test]
    fn txn_operation_order_preserves_admission_sequence() {
        let authority = scoped_authority(8, 9, [10; 16]);
        let memory_a = MemoryId::pack(authority.namespace().raw(), 1, 1);
        let memory_b = MemoryId::pack(authority.namespace().raw(), 2, 1);
        let mut buffer = TxnBuffer::default();
        buffer
            .push_encode(scoped_buffered_encode(
                &authority, memory_a, [11; 16], [12; 32],
            ))
            .unwrap();
        buffer
            .push_link(BufferedLink {
                source: memory_a,
                target: memory_b,
                kind: EdgeKind::Caused,
                weight: 0.7,
                request_id: [13; 16],
                request_hash: [14; 32],
                created_at_unix_nanos: 15,
                space_id: authority.space(),
            })
            .unwrap();
        buffer
            .push_forget(BufferedForget {
                memory_id: memory_b,
                mode: ForgetMode::Soft,
                request_id: [16; 16],
                request_hash: [17; 32],
                created_at_unix_nanos: 18,
                space_id: authority.space(),
            })
            .unwrap();
        buffer
            .push_unlink(BufferedUnlink {
                source: memory_b,
                target: memory_a,
                kind: EdgeKind::Supports,
                request_id: [19; 16],
                request_hash: [20; 32],
                created_at_unix_nanos: 21,
                space_id: authority.space(),
            })
            .unwrap();
        buffer
            .push_link(BufferedLink {
                source: memory_b,
                target: memory_a,
                kind: EdgeKind::Supports,
                weight: 0.4,
                request_id: [22; 16],
                request_hash: [23; 32],
                created_at_unix_nanos: 24,
                space_id: authority.space(),
            })
            .unwrap();

        let ordered = buffer.ordered_operations().unwrap();
        assert_eq!(ordered.len(), 5);
        assert!(matches!(ordered[0], TxnBufferOperation::Encode(_)));
        assert!(
            matches!(ordered[1], TxnBufferOperation::Link(link) if link.request_id == [13; 16])
        );
        assert!(
            matches!(ordered[2], TxnBufferOperation::Forget(forget) if forget.request_id == [16; 16])
        );
        assert!(
            matches!(ordered[3], TxnBufferOperation::Unlink(unlink) if unlink.request_id == [19; 16])
        );
        assert!(
            matches!(ordered[4], TxnBufferOperation::Link(link) if link.request_id == [22; 16])
        );
        assert_eq!(buffer.ordered_operations().unwrap().len(), 5);
    }

    #[test]
    fn abort_during_commit_refuses_and_leaves_the_txn_committing() {
        let store = TxnStore::new();
        let id = [1u8; 16];
        store
            .begin(
                id,
                DEFAULT_TIMEOUT_SECONDS,
                [0u8; 16],
                NamespaceId::SYSTEM,
                || None,
            )
            .unwrap();
        store
            .with_buffer(id, [0u8; 16], |buffer| {
                fill_buffer(buffer, 2);
                Ok(())
            })
            .unwrap();

        match store
            .claim_for_commit(id, [0u8; 16])
            .expect("active txn must be claimable")
        {
            CommitClaim::Claimed { buffer, .. } => assert_eq!(buffer.ops_count(), 2),
            CommitClaim::Replay { .. } => panic!("active txn must not replay a commit"),
        }

        assert!(matches!(
            store.abort(id, [0u8; 16]),
            Err(OpError::TxnExpired)
        ));

        let entries = store.entries.lock();
        let entry = entries.get(&id).expect("claimed txn must remain present");
        assert_eq!(entry.state(), TxnState::Committing);
        assert!(entry.final_response().is_none());
    }

    #[test]
    fn abort_active_txn_succeeds_and_reports_buffered_ops() {
        let store = TxnStore::new();
        let id = [2u8; 16];
        store
            .begin(
                id,
                DEFAULT_TIMEOUT_SECONDS,
                [0u8; 16],
                NamespaceId::SYSTEM,
                || None,
            )
            .unwrap();
        store
            .with_buffer(id, [0u8; 16], |buffer| {
                fill_buffer(buffer, 2);
                Ok(())
            })
            .unwrap();

        let response = store
            .abort(id, [0u8; 16])
            .expect("active txn must be abortable");
        assert_eq!(response.txn_id, id);
        assert_eq!(response.operations_discarded, 2);
    }

    #[test]
    fn txn_writer_error_survives_bookkeeping_failure() {
        run_in_glommio(|| async {
            let (_dir, ctx) = txn_test_context();
            let store = &*ctx.txn_store;
            for (id, pre_abort) in [([21; 16], false), ([22; 16], true)] {
                handle_txn_begin(test_begin_request(id), [0; 16], &ctx)
                    .await
                    .unwrap();
                let result = commit_with_submit(TxnCommitRequest { txn_id: id }, &ctx, |_| async {
                    assert_eq!(
                        store.entries.lock().get(&id).unwrap().state(),
                        TxnState::Committing
                    );
                    if pre_abort {
                        store.abort_commit(id, 0).unwrap();
                    }
                    Err(CommitSubmitError::Writer(WriterError::Conflict(
                        "writer conflict".into(),
                    )))
                })
                .await;
                assert!(matches!(
                    result,
                    Err(OpError::ExecError(ExecError::WriterFailed(WriterError::Conflict(message))))
                        if message == "writer conflict"
                ));
                assert_eq!(
                    store.entries.lock().get(&id).unwrap().state(),
                    TxnState::Aborted
                );
                assert!(matches!(
                    store.claim_for_commit(id, [0; 16]),
                    Err(OpError::TxnExpired)
                ));
            }

            let id = [23; 16];
            handle_txn_begin(test_begin_request(id), [0; 16], &ctx)
                .await
                .unwrap();
            let result = commit_with_submit(TxnCommitRequest { txn_id: id }, &ctx, |_| async {
                store.abort_commit(id, 0).unwrap();
                Err(CommitSubmitError::Writer(WriterError::PendingIndexFull {
                    requested: 1,
                    available: 0,
                }))
            })
            .await;
            assert!(matches!(
                result,
                Err(OpError::ExecError(ExecError::WriterFailed(
                    WriterError::PendingIndexFull {
                        requested: 1,
                        available: 0,
                    }
                )))
            ));
            assert_eq!(
                store.entries.lock().get(&id).unwrap().state(),
                TxnState::Aborted
            );
        });
    }

    #[test]
    fn txn_writer_lookup_failure_restores_claim() {
        run_in_glommio(|| async {
            let (_dir, mut ctx) = txn_test_context();
            let id = [24; 16];
            handle_txn_begin(test_begin_request(id), [0; 16], &ctx)
                .await
                .unwrap();
            let writer = std::mem::replace(&mut ctx.executor.writer, Arc::new(WrongWriter));
            let req = TxnCommitRequest { txn_id: id };
            assert!(matches!(
                handle_txn_commit(req, &ctx).await,
                Err(OpError::Internal(message)) if message == "unified path requires RealWriterHandle"
            ));
            assert!(ctx.txn_store.validate_active(id, [0; 16]).is_ok());

            ctx.executor.writer = writer;
            let committed = handle_txn_commit(req, &ctx).await.unwrap();
            assert_eq!(committed.txn_id, id);
            assert_eq!(committed.operations_applied, 0);
            let replay = handle_txn_commit(req, &ctx).await.unwrap();
            assert_eq!(
                replay.committed_at_unix_nanos,
                committed.committed_at_unix_nanos
            );
        });
    }

    #[test]
    fn txn_ack_survives_bookkeeping_failure() {
        run_in_glommio(|| async {
            let (_dir, ctx) = txn_test_context();
            let id = [25; 16];
            handle_txn_begin(test_begin_request(id), [0; 16], &ctx)
                .await
                .unwrap();
            let response =
                commit_with_submit(TxnCommitRequest { txn_id: id }, &ctx, |write| async {
                    crate::handlers::writer_handle::real_writer_handle(&ctx)
                        .unwrap()
                        .submit(write)
                        .await
                        .unwrap();
                    ctx.txn_store.abort_commit(id, 0).unwrap();
                    Ok(())
                })
                .await
                .unwrap();
            assert_eq!(response.txn_id, id);
            assert_eq!(response.operations_applied, 0);
        });
    }

    #[test]
    fn txn_retention_sweep_visits_only_due_entries() {
        for count in [32, MAX_TXN_ENTRIES] {
            let clock = TestClock::new();
            let store = TxnStore::with_clock(clock.clone());
            let base = clock.monotonic_now();
            for i in 0..count {
                if i == 1 {
                    clock.advance(Duration::from_secs(10));
                }
                let id = (i as u128).to_be_bytes();
                store
                    .begin(
                        id,
                        MAX_TIMEOUT_SECONDS,
                        [0; 16],
                        NamespaceId::SYSTEM,
                        || None,
                    )
                    .unwrap();
                assert!(matches!(
                    store.claim_for_commit(id, [0; 16]).unwrap(),
                    CommitClaim::Claimed { .. }
                ));
                store
                    .mark_committed(
                        id,
                        TxnFinalCommit {
                            committed_at_unix_nanos: 1,
                            operations_applied: 0,
                        },
                        None,
                    )
                    .unwrap();
            }
            let mut entries = store.entries.lock();
            assert_eq!(entries.sizes(), (count, 0, count));
            assert_eq!(
                entries.sweep(base + Duration::from_nanos(29_999_999_999)),
                0
            );
            assert_eq!(entries.sweep(base + Duration::from_secs(30)), 1);
            assert_eq!(entries.sizes(), (count - 1, 0, count - 1));
            assert!(entries.get(&[0; 16]).is_none());
            assert_eq!(entries.sweep(base + Duration::from_secs(40)), count - 1);
            assert_eq!(entries.sizes(), (0, 0, 0));
        }
    }

    #[test]
    fn txn_retention_reaps_replay_and_preserves_live_claims() {
        run_in_glommio(|| async {
            let (_dir, ctx, clock) = clock_context();
            let commit_id = [31; 16];
            let abort_id = [32; 16];
            let claimed_id = [33; 16];
            let active_id = [34; 16];
            let commit_req = TxnCommitRequest { txn_id: commit_id };
            let abort_req = TxnAbortRequest { txn_id: abort_id };
            handle_txn_begin(test_begin_request(commit_id), [0; 16], &ctx)
                .await
                .unwrap();
            let committed = handle_txn_commit(commit_req, &ctx).await.unwrap();
            assert_eq!(committed.committed_at_unix_nanos, clock.unix_nanos());
            handle_txn_begin(test_begin_request(abort_id), [0; 16], &ctx)
                .await
                .unwrap();
            let aborted = handle_txn_abort(abort_req, &ctx).await.unwrap();
            let short_begin = |txn_id| TxnBeginRequest {
                timeout_seconds: 1,
                ..test_begin_request(txn_id)
            };
            handle_txn_begin(short_begin(active_id), [0; 16], &ctx)
                .await
                .unwrap();
            handle_txn_begin(short_begin(claimed_id), [0; 16], &ctx)
                .await
                .unwrap();

            let claimed =
                commit_with_submit(TxnCommitRequest { txn_id: claimed_id }, &ctx, |_| async {
                    clock.advance(Duration::from_secs(1));
                    assert!(matches!(
                        handle_txn_commit(TxnCommitRequest { txn_id: active_id }, &ctx).await,
                        Err(OpError::TxnExpired)
                    ));
                    clock.set_unix(0);
                    clock.advance(Duration::from_nanos(28_999_999_999));
                    let replay = handle_txn_commit(commit_req, &ctx).await.unwrap();
                    assert_eq!(
                        replay.committed_at_unix_nanos,
                        committed.committed_at_unix_nanos
                    );
                    assert_eq!(replay.operations_applied, committed.operations_applied);
                    assert_eq!(
                        handle_txn_abort(abort_req, &ctx)
                            .await
                            .unwrap()
                            .operations_discarded,
                        aborted.operations_discarded
                    );
                    clock.set_unix(u64::MAX);
                    clock.advance(Duration::from_nanos(1));
                    assert!(matches!(
                        handle_txn_commit(commit_req, &ctx).await,
                        Err(OpError::TxnNotFound)
                    ));
                    assert!(matches!(
                        handle_txn_abort(abort_req, &ctx).await,
                        Err(OpError::TxnNotFound)
                    ));
                    assert!(matches!(
                        handle_txn_abort(TxnAbortRequest { txn_id: claimed_id }, &ctx).await,
                        Err(OpError::TxnExpired)
                    ));
                    clock.advance(Duration::from_secs(1));
                    assert!(matches!(
                        handle_txn_commit(TxnCommitRequest { txn_id: active_id }, &ctx).await,
                        Err(OpError::TxnNotFound)
                    ));
                    Ok(())
                })
                .await
                .unwrap();
            assert_eq!(claimed.committed_at_unix_nanos, u64::MAX);
            assert_eq!(
                handle_txn_commit(TxnCommitRequest { txn_id: claimed_id }, &ctx)
                    .await
                    .unwrap()
                    .committed_at_unix_nanos,
                u64::MAX
            );
            clock.advance(Duration::from_nanos(29_999_999_999));
            assert!(
                handle_txn_commit(TxnCommitRequest { txn_id: claimed_id }, &ctx)
                    .await
                    .is_ok()
            );
            clock.advance(Duration::from_nanos(1));
            assert!(matches!(
                handle_txn_commit(TxnCommitRequest { txn_id: claimed_id }, &ctx).await,
                Err(OpError::TxnNotFound)
            ));
        });
    }

    #[test]
    fn txn_index_insert_replay_refresh_claim_restore_expire_and_reap() {
        let clock = TestClock::new();
        let store = TxnStore::with_clock(clock.clone());
        let id = [1; 16];
        let conn = [2; 16];
        let begin = store
            .begin(id, MAX_TIMEOUT_SECONDS, conn, NamespaceId::SYSTEM, || None)
            .unwrap();
        let initial_deadline =
            clock.monotonic_now() + Duration::from_secs(u64::from(MAX_TIMEOUT_SECONDS));
        let active_keys = |deadline| (vec![(deadline, id)], vec![]);
        assert_eq!(store.entries.lock().keys(), active_keys(initial_deadline));
        let replay = store
            .begin(id, MIN_TIMEOUT_SECONDS, conn, NamespaceId::SYSTEM, || {
                panic!("replay must reuse the entry")
            })
            .unwrap();
        assert_eq!(replay.started_at_unix_nanos, begin.started_at_unix_nanos);
        assert_eq!(replay.timeout_seconds, begin.timeout_seconds);
        assert_eq!(store.entries.lock().keys(), active_keys(initial_deadline));
        clock.advance(Duration::from_secs(1));
        let refreshed = store.validate_active(id, conn).unwrap();
        assert_eq!(refreshed, initial_deadline + Duration::from_secs(1));
        assert_eq!(store.entries.lock().keys(), active_keys(refreshed));
        let CommitClaim::Claimed { buffer, .. } = store.claim_for_commit(id, conn).unwrap() else {
            panic!("active transaction must be claimed");
        };
        let unscheduled = (vec![], vec![]);
        assert_eq!(store.entries.lock().keys(), unscheduled);
        store.restore_active_after_refusal(id, *buffer).unwrap();
        assert_eq!(store.entries.lock().keys(), active_keys(refreshed));
        assert_eq!(store.sweep_at(refreshed), 1);
        let retention_deadline = refreshed + Duration::from_secs(30);
        {
            let entries = store.entries.lock();
            assert_eq!(entries.get(&id).unwrap().state(), TxnState::Expired);
            assert_eq!(entries.keys(), (vec![], vec![(retention_deadline, id)]));
        }
        assert_eq!(store.sweep_at(retention_deadline), 1);
        let entries = store.entries.lock();
        assert!(entries.get(&id).is_none());
        assert_eq!(entries.keys(), unscheduled);
    }

    #[test]
    fn txn_index_disconnect_aborts_only_owned_active_and_illegal_abort_preserves_keys() {
        let store = TxnStore::new();
        let conn = [1; 16];
        let other = [2; 16];
        let owned_id = [3; 16];
        let foreign_id = [4; 16];
        let claimed_id = [5; 16];
        for (id, owner) in [(owned_id, conn), (foreign_id, other), (claimed_id, conn)] {
            store
                .begin(id, MAX_TIMEOUT_SECONDS, owner, NamespaceId::SYSTEM, || None)
                .unwrap();
        }
        assert!(matches!(
            store.claim_for_commit(claimed_id, conn).unwrap(),
            CommitClaim::Claimed { .. }
        ));

        let snapshot = |id| {
            let entries = store.entries.lock();
            let entry = entries.get(&id).unwrap();
            (
                entry.state(),
                entry.scheduled_deadline(),
                entry.final_response(),
            )
        };
        let claimed = snapshot(claimed_id);
        let foreign = snapshot(foreign_id);
        let before = store.entries.lock().keys();
        assert!(matches!(
            store.abort(claimed_id, conn),
            Err(OpError::TxnExpired)
        ));
        assert_eq!(snapshot(claimed_id), claimed);
        assert_eq!(store.entries.lock().keys(), before);

        assert_eq!(store.abort_orphaned_for_connection(conn), vec![owned_id]);
        assert_eq!(snapshot(claimed_id), claimed);
        assert_eq!(snapshot(foreign_id), foreign);
        let (state, deadline, response) = snapshot(owned_id);
        assert_eq!(state, TxnState::Aborted);
        assert_eq!(
            response,
            Some(TxnFinalResponse::Abort(TxnFinalAbort {
                operations_discarded: 0
            }))
        );
        assert_eq!(
            store.entries.lock().keys(),
            (
                vec![(foreign.1.unwrap(), foreign_id)],
                vec![(deadline.unwrap(), owned_id)]
            )
        );
    }

    #[test]
    fn txn_retention_capacity_evicts_oldest_terminal_and_preserves_younger_replay() {
        run_in_glommio(|| async {
            let (_dir, ctx, clock) = clock_context();
            let store = &*ctx.txn_store;
            let oldest_id = [255; 16];
            let younger_id = [0; 16];
            let fresh_id = [254; 16];
            let base = clock.unix_nanos();
            for i in 0..MAX_TXN_ENTRIES {
                clock.advance(Duration::from_nanos(1));
                let id = if i == 0 {
                    oldest_id
                } else {
                    ((i - 1) as u128).to_be_bytes()
                };
                store
                    .begin(
                        id,
                        MAX_TIMEOUT_SECONDS,
                        [0; 16],
                        NamespaceId::SYSTEM,
                        || None,
                    )
                    .unwrap();
                assert!(matches!(
                    store.claim_for_commit(id, [0; 16]).unwrap(),
                    CommitClaim::Claimed { .. }
                ));
                store
                    .mark_committed(
                        id,
                        TxnFinalCommit {
                            committed_at_unix_nanos: base + i as u64,
                            operations_applied: 0,
                        },
                        None,
                    )
                    .unwrap();
            }

            assert_eq!(
                store.entries.lock().sizes(),
                (MAX_TXN_ENTRIES, 0, MAX_TXN_ENTRIES)
            );
            let oldest = TxnCommitRequest { txn_id: oldest_id };
            assert_eq!(
                handle_txn_commit(oldest, &ctx)
                    .await
                    .unwrap()
                    .committed_at_unix_nanos,
                base
            );
            let admitted = handle_txn_begin(test_begin_request(fresh_id), [0; 16], &ctx)
                .await
                .unwrap();
            assert_eq!(admitted.txn_id, fresh_id);
            assert!(admitted.started_at_unix_nanos < base + 30_000_000_000);
            assert_eq!(
                store.entries.lock().sizes(),
                (MAX_TXN_ENTRIES, 1, MAX_TXN_ENTRIES - 1)
            );
            assert!(matches!(
                handle_txn_commit(oldest, &ctx).await,
                Err(OpError::TxnNotFound)
            ));
            assert!(matches!(
                handle_txn_abort(TxnAbortRequest { txn_id: oldest_id }, &ctx).await,
                Err(OpError::TxnNotFound)
            ));
            let younger = handle_txn_commit(TxnCommitRequest { txn_id: younger_id }, &ctx)
                .await
                .unwrap();
            assert_eq!(younger.txn_id, younger_id);
            assert_eq!(younger.committed_at_unix_nanos, base + 1);
        });
    }

    fn in_namespace(ctx: &OpsContext, namespace: u32) -> OpsContext {
        let mut ctx = ctx.clone();
        ctx.executor = ctx
            .executor
            .with_caller_namespace(NamespaceId::from(namespace));
        ctx
    }

    async fn begin_numbered(
        i: u32,
        timeout_seconds: u32,
        ctx: &OpsContext,
    ) -> Result<TxnBeginResponse, OpError> {
        handle_txn_begin(
            TxnBeginRequest {
                timeout_seconds,
                ..test_begin_request(u128::from(i).to_be_bytes())
            },
            [0; 16],
            ctx,
        )
        .await
    }

    #[test]
    fn txn_namespace_quota_refuses_one_namespace_and_releases_one_slot_per_terminal_txn() {
        run_in_glommio(|| async {
            let (_dir, ctx, clock) = clock_context();
            let a = in_namespace(&ctx, 1);
            let b = in_namespace(&ctx, 2);
            let store = &*ctx.txn_store;
            let quota = MAX_OPEN_TXNS_PER_NAMESPACE;
            let expiring = begin_numbered(0, MIN_TIMEOUT_SECONDS, &a).await.unwrap();
            let committing = begin_numbered(1, MAX_TIMEOUT_SECONDS, &a).await.unwrap();
            let aborting = begin_numbered(2, MAX_TIMEOUT_SECONDS, &a).await.unwrap();
            for i in 3..quota {
                begin_numbered(i, MAX_TIMEOUT_SECONDS, &a).await.unwrap();
            }

            let before = store.entries.lock().keys();
            let reads = clock.unix_reads();
            let replay = begin_numbered(0, MAX_TIMEOUT_SECONDS, &a).await.unwrap();
            assert_eq!(replay.timeout_seconds, expiring.timeout_seconds);
            let error = begin_numbered(quota, MAX_TIMEOUT_SECONDS, &a)
                .await
                .unwrap_err();
            assert!(matches!(
                &error,
                OpError::NamespaceTxnQuota { namespace, limit }
                    if *namespace == a.executor.caller_namespace && *limit == quota
            ));
            assert_eq!(error.error_code(), crate::error::ErrorCode::Overloaded);
            assert_eq!(clock.unix_reads(), reads);
            assert_eq!(store.entries.lock().keys(), before);
            assert!(store
                .entries
                .lock()
                .get(&u128::from(quota).to_be_bytes())
                .is_none());
            begin_numbered(quota + 3, MAX_TIMEOUT_SECONDS, &b)
                .await
                .unwrap();

            let commit = TxnCommitRequest {
                txn_id: committing.txn_id,
            };
            let commit_ctx = &a;
            commit_with_submit(commit, commit_ctx, |_| async move {
                assert!(matches!(
                    begin_numbered(quota, MAX_TIMEOUT_SECONDS, commit_ctx).await,
                    Err(OpError::NamespaceTxnQuota { .. })
                ));
                Ok(())
            })
            .await
            .unwrap();
            assert!(matches!(
                store.mark_committed(
                    committing.txn_id,
                    TxnFinalCommit {
                        committed_at_unix_nanos: 1,
                        operations_applied: 0,
                    },
                    None,
                ),
                Err(OpError::TxnExpired)
            ));
            begin_numbered(quota, MAX_TIMEOUT_SECONDS, &a)
                .await
                .unwrap();
            assert!(matches!(
                begin_numbered(quota + 1, MAX_TIMEOUT_SECONDS, &a).await,
                Err(OpError::NamespaceTxnQuota { .. })
            ));

            let abort = TxnAbortRequest {
                txn_id: aborting.txn_id,
            };
            handle_txn_abort(abort, &a).await.unwrap();
            handle_txn_abort(abort, &a).await.unwrap();
            begin_numbered(quota + 1, MAX_TIMEOUT_SECONDS, &a)
                .await
                .unwrap();
            assert!(matches!(
                begin_numbered(quota + 2, MAX_TIMEOUT_SECONDS, &a).await,
                Err(OpError::NamespaceTxnQuota { .. })
            ));

            clock.advance(Duration::from_secs(u64::from(MIN_TIMEOUT_SECONDS)));
            begin_numbered(quota + 2, MAX_TIMEOUT_SECONDS, &a)
                .await
                .unwrap();
            clock.advance(Duration::from_secs(30));
            assert!(matches!(
                begin_numbered(quota + 4, MAX_TIMEOUT_SECONDS, &a).await,
                Err(OpError::NamespaceTxnQuota { .. })
            ));
            assert!(store.entries.lock().get(&expiring.txn_id).is_none());
        });
    }

    #[test]
    fn txn_retention_capacity_rejects_all_live_and_admits_after_abort() {
        run_in_glommio(|| async {
            let (_dir, ctx) = txn_test_context();
            let ctx = in_namespace(&ctx, 1);
            let overflow_ctx = in_namespace(
                &ctx,
                MAX_TXN_ENTRIES as u32 / MAX_OPEN_TXNS_PER_NAMESPACE + 1,
            );
            let store = &*ctx.txn_store;
            let first_id = [0; 16];
            let fresh_id = [255; 16];
            let begin = |txn_id| TxnBeginRequest {
                timeout_seconds: MAX_TIMEOUT_SECONDS,
                ..test_begin_request(txn_id)
            };
            let first = handle_txn_begin(begin(first_id), [0; 16], &ctx)
                .await
                .unwrap();
            for i in 1..MAX_TXN_ENTRIES {
                handle_txn_begin(
                    begin((i as u128).to_be_bytes()),
                    [0; 16],
                    &in_namespace(&ctx, i as u32 / MAX_OPEN_TXNS_PER_NAMESPACE + 1),
                )
                .await
                .unwrap();
            }

            let before = store.entries.lock().keys();
            let replay = handle_txn_begin(begin(first_id), [0; 16], &ctx)
                .await
                .unwrap();
            assert_eq!(replay.started_at_unix_nanos, first.started_at_unix_nanos);
            let Err(error) = handle_txn_begin(begin(fresh_id), [0; 16], &overflow_ctx).await else {
                panic!("all-live store must reject fresh BEGIN");
            };
            assert!(matches!(error, OpError::TxnStoreFull));
            assert_eq!(error.error_code(), crate::error::ErrorCode::Overloaded);
            {
                let entries = store.entries.lock();
                assert_eq!(entries.sizes(), (MAX_TXN_ENTRIES, MAX_TXN_ENTRIES, 0));
                assert_eq!(entries.keys(), before);
                assert!(entries.get(&fresh_id).is_none());
            }

            let abort = TxnAbortRequest { txn_id: first_id };
            handle_txn_abort(abort, &ctx).await.unwrap();
            let admitted = handle_txn_begin(begin(fresh_id), [0; 16], &ctx)
                .await
                .unwrap();
            assert_eq!(admitted.txn_id, fresh_id);
            assert!(matches!(
                handle_txn_abort(abort, &ctx).await,
                Err(OpError::TxnNotFound)
            ));
            assert_eq!(
                store.entries.lock().sizes(),
                (MAX_TXN_ENTRIES, MAX_TXN_ENTRIES, 0)
            );
        });
    }

    #[test]
    fn txn_deadline_horizon_keeps_commit_and_disconnect_indexes_consistent() {
        let clock = TestClock::new();
        let horizon = injected_horizon();
        clock.set_instant(horizon.checked_sub(Duration::from_secs(60)).unwrap());
        let store = TxnStore::with_clock(clock.clone());
        let id = [1; 16];
        let conn = [2; 16];
        store
            .begin(id, MAX_TIMEOUT_SECONDS, conn, NamespaceId::SYSTEM, || None)
            .unwrap();
        assert_eq!(store.entries.lock().keys(), (vec![(horizon, id)], vec![]));
        clock.set_instant(horizon.checked_sub(Duration::from_secs(1)).unwrap());
        assert_eq!(store.validate_active(id, conn).unwrap(), horizon);
        let CommitClaim::Claimed { .. } = store.claim_for_commit(id, conn).unwrap() else {
            panic!("active claim");
        };
        assert_eq!(store.entries.lock().keys(), (vec![], vec![]));
        store
            .mark_committed(
                id,
                TxnFinalCommit {
                    committed_at_unix_nanos: 7,
                    operations_applied: 0,
                },
                None,
            )
            .unwrap();
        assert_eq!(
            store.entries.lock().get(&id).unwrap().state(),
            TxnState::Committed
        );
        assert_eq!(store.entries.lock().keys(), (vec![], vec![(horizon, id)]));
        clock.set_instant(horizon);
        assert_eq!(store.sweep_at(horizon), 1);
        assert_eq!(store.entries.lock().sizes(), (0, 0, 0));

        let clock = TestClock::new();
        clock.set_instant(horizon.checked_sub(Duration::from_secs(1)).unwrap());
        let store = TxnStore::with_clock(clock.clone());
        store
            .begin(id, MAX_TIMEOUT_SECONDS, conn, NamespaceId::SYSTEM, || None)
            .unwrap();
        let other = [3; 16];
        store
            .begin(
                other,
                MAX_TIMEOUT_SECONDS,
                [4; 16],
                NamespaceId::SYSTEM,
                || None,
            )
            .unwrap();
        assert_eq!(store.abort_orphaned_for_connection(conn), [id]);
        assert_eq!(
            store.entries.lock().keys(),
            (vec![(horizon, other)], vec![(horizon, id)])
        );
        clock.set_instant(horizon);
        assert_eq!(store.sweep_at(horizon), 3);
        assert_eq!(store.entries.lock().sizes(), (0, 0, 0));
    }

    #[test]
    fn txn_deadline_horizon_preserves_bounded_terminal_capacity_eviction() {
        let clock = TestClock::new();
        let horizon = injected_horizon();
        clock.set_instant(horizon.checked_sub(Duration::from_secs(2)).unwrap());
        let store = TxnStore::with_clock(clock);
        let conn = [2; 16];
        for number in 0..MAX_TXN_ENTRIES {
            store
                .begin(
                    (number as u128).to_be_bytes(),
                    MIN_TIMEOUT_SECONDS,
                    conn,
                    NamespaceId::from(number as u32 / MAX_OPEN_TXNS_PER_NAMESPACE + 1),
                    || None,
                )
                .unwrap();
        }
        assert_eq!(
            store.abort_orphaned_for_connection(conn).len(),
            MAX_TXN_ENTRIES
        );
        assert_eq!(
            store.entries.lock().sizes(),
            (MAX_TXN_ENTRIES, 0, MAX_TXN_ENTRIES)
        );
        let fresh = [255; 16];
        store
            .begin(
                fresh,
                MIN_TIMEOUT_SECONDS,
                conn,
                NamespaceId::SYSTEM,
                || None,
            )
            .unwrap();
        let entries = store.entries.lock();
        assert!(entries.get(&[0; 16]).is_none());
        assert_eq!(entries.get(&fresh).unwrap().state(), TxnState::Active);
        assert_eq!(entries.sizes(), (MAX_TXN_ENTRIES, 1, MAX_TXN_ENTRIES - 1));
    }

    #[test]
    fn txn_begin_samples_unix_time_only_on_admission() {
        run_in_glommio(|| async {
            let (_dir, ctx, clock) = clock_context();
            let ctx = in_namespace(&ctx, 1);
            let overflow_ctx = in_namespace(
                &ctx,
                MAX_TXN_ENTRIES as u32 / MAX_OPEN_TXNS_PER_NAMESPACE + 1,
            );
            let store = &*ctx.txn_store;
            let first_id = [0; 16];
            let fresh_id = [255; 16];
            let begin = |txn_id| TxnBeginRequest {
                timeout_seconds: MAX_TIMEOUT_SECONDS,
                ..test_begin_request(txn_id)
            };

            clock.set_unix(7_000);
            assert_eq!(clock.unix_reads(), 0);
            let first = handle_txn_begin(begin(first_id), [0; 16], &ctx)
                .await
                .unwrap();
            assert_eq!(first.started_at_unix_nanos, 7_000);
            assert_eq!(clock.unix_reads(), 1);

            clock.set_unix(9_000);
            let replay = handle_txn_begin(begin(first_id), [0; 16], &ctx)
                .await
                .unwrap();
            assert_eq!(replay.started_at_unix_nanos, 7_000);
            assert_eq!(clock.unix_reads(), 1);

            for i in 1..MAX_TXN_ENTRIES {
                handle_txn_begin(
                    begin((i as u128).to_be_bytes()),
                    [0; 16],
                    &in_namespace(&ctx, i as u32 / MAX_OPEN_TXNS_PER_NAMESPACE + 1),
                )
                .await
                .unwrap();
            }
            let reads = clock.unix_reads();
            assert_eq!(reads, MAX_TXN_ENTRIES as u64);
            let Err(error) = handle_txn_begin(begin(fresh_id), [0; 16], &overflow_ctx).await else {
                panic!("all-live store must reject fresh BEGIN");
            };
            assert!(matches!(error, OpError::TxnStoreFull));
            assert_eq!(clock.unix_reads(), reads);
            assert!(store.entries.lock().get(&fresh_id).is_none());
        });
    }
}
