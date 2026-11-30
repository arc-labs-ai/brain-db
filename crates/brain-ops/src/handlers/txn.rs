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

use crate::clock::now_unix_nanos;
use std::collections::{HashMap, HashSet};

use brain_core::{EdgeKind, MemoryId};
use brain_metadata::tables::memory::MemoryMetadata;
use brain_protocol::envelope::request::{
    ForgetMode, TxnAbortRequest, TxnBeginRequest, TxnCommitRequest,
};
use brain_protocol::envelope::response::{TxnAbortResponse, TxnBeginResponse, TxnCommitResponse};
use parking_lot::Mutex;

use crate::context::OpsContext;
use crate::error::OpError;

pub type TxnId = [u8; 16];

const MIN_TIMEOUT_SECONDS: u32 = 1;
const MAX_TIMEOUT_SECONDS: u32 = 300;
const DEFAULT_TIMEOUT_SECONDS: u32 = 30;

/// Maximum number of buffered operations (ENCODE + FORGET + LINK +
/// UNLINK) a single transaction may hold. The limit is 1000; beyond
/// it, TXN_COMMIT returns `TransactionTooLarge`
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
    /// The commit has claimed the buffer and its write is in flight. The
    /// outcome belongs to that commit: the buffered work is on its way to
    /// durability, so nothing else may abort, expire or re-commit the txn
    /// until the submit resolves into `Committed` or `Aborted`.
    Committing,
    Committed,
    Aborted,
    Expired,
}

#[derive(Debug, Clone, Copy)]
pub struct TxnFinalCommit {
    pub committed_at_unix_nanos: u64,
    pub operations_applied: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct TxnFinalAbort {
    pub operations_discarded: u32,
}

#[derive(Debug, Clone, Copy)]
pub enum TxnFinalResponse {
    Commit(TxnFinalCommit),
    Abort(TxnFinalAbort),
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

pub struct TxnEntry {
    pub state: TxnState,
    pub started_at_unix_nanos: u64,
    pub expires_at_unix_nanos: u64,
    pub timeout_seconds: u32,
    pub final_response: Option<TxnFinalResponse>,
    pub buffer: Option<TxnBuffer>,
    /// Frozen delegated identity for a txn begun with `act_as`. `None` for a
    /// non-delegated txn, which commits as the connection's own identity.
    pub delegated: Option<DelegatedIdentity>,
    /// The `(namespace, space)` the txn buffers writes for — the caller's own
    /// at TXN_BEGIN, delegated or not. A space with an open txn is never
    /// evicted (§8c): its commit would land in a space no longer resident.
    pub scope: (brain_core::NamespaceId, brain_core::SpaceId),
    /// Wire-level session that opened this txn. The connection layer
    /// fans out [`TxnStore::abort_orphaned_for_connection`] when this
    /// session's TCP/TLS connection drops, so buffered work doesn't
    /// linger occupying RAM until the per-txn expiry sweep. All-zero
    /// means "no session" (in-process tests) — the sweep treats it as
    /// "never owned by any disconnect" and leaves the entry alone.
    pub connection_id: [u8; 16],
}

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
    Forget {
        memory_id: MemoryId,
        outcome: brain_planner::ForgetOutcome,
    },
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
    /// Edges the txn has unlinked (canonical triple).
    pub unlinked_edges: HashSet<(MemoryId, EdgeKind, MemoryId)>,
    /// For intra-txn replay.
    pub request_id_cache: HashMap<[u8; 16], BufferedReplay>,
    /// For request-hash conflict detection on intra-txn replay.
    pub request_hashes: HashMap<[u8; 16], [u8; 32]>,
}

impl TxnBuffer {
    #[must_use]
    pub fn ops_count(&self) -> u32 {
        let n = self.encodes.len() + self.forgets.len() + self.links.len() + self.unlinks.len();
        u32::try_from(n).unwrap_or(u32::MAX)
    }

    /// Reject a buffer mutation that would push past the per-transaction
    /// op cap. Called at the top of every buffer-mutating in-txn handler
    /// so the 1001st op fails fast — the space learns about the cap
    /// immediately instead of buffering thousands of doomed ops only to
    /// be rejected at TXN_COMMIT. `handle_txn_commit` runs the same
    /// check on the taken buffer as defense-in-depth.
    pub fn check_capacity_for_push(&self) -> Result<(), OpError> {
        let current = self.ops_count();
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

#[derive(Default)]
pub struct TxnStore {
    entries: Mutex<HashMap<TxnId, TxnEntry>>,
}

/// What a `TXN_COMMIT` found when it tried to claim the transaction.
pub(crate) enum CommitClaim {
    /// The txn already committed; the cached response answers the retry.
    Replay(TxnCommitResponse),
    /// This call owns the commit. The buffer is out of the entry and the
    /// entry is `Committing`. The buffer is boxed so a `Replay` — the
    /// common retry path — doesn't pay for the buffer's footprint.
    Claimed {
        buffer: Box<TxnBuffer>,
        started_at_unix_nanos: u64,
        delegated: Option<DelegatedIdentity>,
    },
}

impl TxnStore {
    /// Whether a txn buffering for `(namespace, space)` is open — Active or
    /// mid-commit.
    #[must_use]
    pub fn has_open_txn(
        &self,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
    ) -> bool {
        self.entries.lock().values().any(|entry| {
            entry.scope == (namespace, space)
                && matches!(entry.state, TxnState::Active | TxnState::Committing)
        })
    }

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sweep expired entries (state Active but past their expiry). A commit
    /// in flight remains Committing until its write resolves.
    /// Called inline on every TXN_BEGIN; cheap (one pass over the map).
    fn sweep_expired_locked(entries: &mut HashMap<TxnId, TxnEntry>, now_unix_nanos: u64) {
        for entry in entries.values_mut() {
            if matches!(entry.state, TxnState::Active)
                && entry.expires_at_unix_nanos <= now_unix_nanos
            {
                entry.state = TxnState::Expired;
                entry.buffer = None;
            }
        }
    }

    /// Validate that `txn_id` exists, is owned by the calling
    /// connection, and is `Active`. Touches the sweeper inline so a
    /// stale "Active" entry past its expiry is observed as `Expired`.
    /// Bumps the txn's `expires_at` to `now + timeout_seconds` — every
    /// in-flight op resets the deadline, so an interactive REPL session
    /// doesn't expire while the user is typing. Returns Ok with the
    /// (new) expiry.
    ///
    /// `caller_connection_id` is the wire-level session issuing the op.
    /// A txn opened by a *different* connection is reported as
    /// `TxnNotFound` — the same shape as a never-created id, so a
    /// connection that guesses another's `txn_id` learns nothing about
    /// its existence and cannot read its uncommitted writes. See
    /// [`txn_owned_by`].
    pub fn validate_active(
        &self,
        txn_id: TxnId,
        caller_connection_id: [u8; 16],
    ) -> Result<u64, OpError> {
        let mut entries = self.entries.lock();
        let now = now_unix_nanos();
        Self::sweep_expired_locked(&mut entries, now);
        match entries.get_mut(&txn_id) {
            None => Err(OpError::TxnNotFound),
            Some(e) => {
                if !txn_owned_by(e.connection_id, caller_connection_id) {
                    return Err(OpError::TxnNotFound);
                }
                match e.state {
                    TxnState::Active => {
                        e.expires_at_unix_nanos =
                            now.saturating_add(u64::from(e.timeout_seconds) * 1_000_000_000);
                        Ok(e.expires_at_unix_nanos)
                    }
                    TxnState::Committing => {
                        // A txn whose commit is in flight accepts no further operations.
                        Err(OpError::TxnExpired)
                    }
                    TxnState::Committed | TxnState::Aborted | TxnState::Expired => {
                        Err(OpError::TxnExpired)
                    }
                }
            }
        }
    }

    /// Auto-abort every Active txn opened by the given wire session.
    /// Called by the connection layer when a TCP/TLS connection drops
    /// before the client COMMIT/ABORT — buffered work from a dropped
    /// connection must not take effect, and the per-txn timeout sweep
    /// is too lazy:
    /// the entries would otherwise occupy RAM for up to
    /// `timeout_seconds` after the socket closed.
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
        let mut aborted = Vec::new();
        for (txn_id, entry) in entries.iter_mut() {
            if entry.connection_id != connection_id {
                continue;
            }
            if !matches!(entry.state, TxnState::Active) {
                continue;
            }
            let ops = entry.buffer.as_ref().map(TxnBuffer::ops_count).unwrap_or(0);
            entry.state = TxnState::Aborted;
            entry.buffer = None;
            entry.final_response = Some(TxnFinalResponse::Abort(TxnFinalAbort {
                operations_discarded: ops,
            }));
            aborted.push(*txn_id);
        }
        aborted
    }

    /// Apply `f` to the mutable buffer of an Active txn owned by the
    /// calling connection. Errors with `TxnNotFound` if no such id was
    /// ever created *or* it belongs to another connection (see
    /// [`txn_owned_by`]), `TxnExpired` otherwise. Bumps `expires_at` on
    /// success — every buffer mutation counts as activity.
    /// The delegated identity a txn was begun under (`act_as`), if any, for a
    /// buffered write that must carry it from the moment it is buffered: a
    /// memory's id names the space it will commit into.
    #[must_use]
    pub fn delegated(
        &self,
        txn_id: TxnId,
        caller_connection_id: [u8; 16],
    ) -> Option<DelegatedIdentity> {
        let entries = self.entries.lock();
        let entry = entries.get(&txn_id)?;
        if !txn_owned_by(entry.connection_id, caller_connection_id) {
            return None;
        }
        entry.delegated.clone()
    }

    pub fn with_buffer<R>(
        &self,
        txn_id: TxnId,
        caller_connection_id: [u8; 16],
        f: impl FnOnce(&mut TxnBuffer) -> Result<R, OpError>,
    ) -> Result<R, OpError> {
        let mut entries = self.entries.lock();
        let now = now_unix_nanos();
        Self::sweep_expired_locked(&mut entries, now);
        match entries.get_mut(&txn_id) {
            None => Err(OpError::TxnNotFound),
            Some(entry) => {
                if !txn_owned_by(entry.connection_id, caller_connection_id) {
                    return Err(OpError::TxnNotFound);
                }
                match (&entry.state, &mut entry.buffer) {
                    (TxnState::Active, Some(buf)) => {
                        let r = f(buf)?;
                        entry.expires_at_unix_nanos =
                            now.saturating_add(u64::from(entry.timeout_seconds) * 1_000_000_000);
                        Ok(r)
                    }
                    (TxnState::Committing, _) => {
                        // A txn whose commit is in flight accepts no further operations.
                        Err(OpError::TxnExpired)
                    }
                    _ => Err(OpError::TxnExpired),
                }
            }
        }
    }

    /// Claim `txn_id` for commit: take its buffer and move it to
    /// `Committing`, both under the one lock, so a concurrent abort can
    /// never observe an `Active` entry whose writes are already in flight.
    pub(crate) fn claim_for_commit(
        &self,
        txn_id: TxnId,
        caller_connection_id: [u8; 16],
    ) -> Result<CommitClaim, OpError> {
        let mut entries = self.entries.lock();
        let now = now_unix_nanos();
        Self::sweep_expired_locked(&mut entries, now);
        let entry = entries.get_mut(&txn_id).ok_or(OpError::TxnNotFound)?;
        // Connection ownership: only the connection that opened the txn
        // may commit it. A foreign connection is turned away as
        // TxnNotFound before it can learn the txn's state or apply the
        // opener's buffered writes under its own identity.
        if !txn_owned_by(entry.connection_id, caller_connection_id) {
            return Err(OpError::TxnNotFound);
        }
        // Replay support.
        if let Some(TxnFinalResponse::Commit(c)) = entry.final_response {
            return Ok(CommitClaim::Replay(TxnCommitResponse {
                txn_id,
                committed_at_unix_nanos: c.committed_at_unix_nanos,
                operations_applied: c.operations_applied,
            }));
        }
        if !matches!(entry.state, TxnState::Active) {
            return Err(OpError::TxnExpired);
        }
        let buffer = entry.buffer.take().ok_or(OpError::TxnExpired)?;
        entry.state = TxnState::Committing;
        let started_at_unix_nanos = entry.started_at_unix_nanos;
        // The identity frozen at begin. `None` for a non-delegated txn.
        let delegated = entry.delegated.clone();
        Ok(CommitClaim::Claimed {
            buffer: Box::new(buffer),
            started_at_unix_nanos,
            delegated,
        })
    }

    /// Abort `txn_id` on behalf of `caller_connection_id`.
    pub(crate) fn abort(
        &self,
        txn_id: TxnId,
        caller_connection_id: [u8; 16],
    ) -> Result<TxnAbortResponse, OpError> {
        let mut entries = self.entries.lock();
        let now = now_unix_nanos();
        Self::sweep_expired_locked(&mut entries, now);

        let entry = entries.get_mut(&txn_id).ok_or(OpError::TxnNotFound)?;
        // Connection ownership: only the opening connection may abort. A
        // foreign connection is rejected as TxnNotFound so it can neither
        // discard another connection's buffered work nor probe for its
        // existence.
        if !txn_owned_by(entry.connection_id, caller_connection_id) {
            return Err(OpError::TxnNotFound);
        }
        if let Some(TxnFinalResponse::Abort(a)) = entry.final_response {
            return Ok(TxnAbortResponse {
                txn_id,
                operations_discarded: a.operations_discarded,
            });
        }
        match entry.state {
            TxnState::Active => {}
            // A commit already claimed this txn's buffer and its write is in
            // flight. The buffered work will be durable, so the abort is refused:
            // answering Ok here would tell the client its writes were discarded
            // while every one of them lands.
            TxnState::Committing | TxnState::Committed | TxnState::Aborted | TxnState::Expired => {
                return Err(OpError::TxnExpired);
            }
        }

        let ops = entry.buffer.as_ref().map(TxnBuffer::ops_count).unwrap_or(0);
        entry.state = TxnState::Aborted;
        entry.buffer = None;
        entry.final_response = Some(TxnFinalResponse::Abort(TxnFinalAbort {
            operations_discarded: ops,
        }));

        Ok(TxnAbortResponse {
            txn_id,
            operations_discarded: ops,
        })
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
    let store = &*ctx.txn_store;
    let mut entries = store.entries.lock();
    let now = now_unix_nanos();
    TxnStore::sweep_expired_locked(&mut entries, now);

    // Replay support: same txn_id → return the cached begin response.
    if let Some(entry) = entries.get(&req.txn_id) {
        return Ok(TxnBeginResponse {
            txn_id: req.txn_id,
            timeout_seconds: entry.timeout_seconds,
            started_at_unix_nanos: entry.started_at_unix_nanos,
        });
    }

    // Freeze the delegated identity when the begin carried an `act_as`.
    // Authorization (R1: the ACT_AS grant, R2: the `may_act` allowlist) has
    // already run in the dispatch layer before this handler is reached, and by
    // this point `ctx.executor` carries the resolved effective identity — the
    // same triple the direct delegated-write path (ENCODE with `act_as`) runs
    // under. TXN_COMMIT arrives with no `act_as`, so we capture the identity
    // here and the commit reads it back rather than re-deriving one.
    let delegated = if req.act_as.is_some() {
        Some(DelegatedIdentity {
            space_id: ctx.executor.caller_space,
            namespace: ctx.executor.caller_namespace,
            space_string: ctx.executor.caller_space_string.clone(),
        })
    } else {
        None
    };

    let expires_at = now.saturating_add(u64::from(timeout_seconds) * 1_000_000_000);
    let entry = TxnEntry {
        state: TxnState::Active,
        started_at_unix_nanos: now,
        expires_at_unix_nanos: expires_at,
        timeout_seconds,
        final_response: None,
        buffer: Some(TxnBuffer::default()),
        delegated,
        scope: (ctx.executor.caller_namespace, ctx.executor.caller_space),
        connection_id,
    };
    entries.insert(req.txn_id, entry);

    Ok(TxnBeginResponse {
        txn_id: req.txn_id,
        timeout_seconds,
        started_at_unix_nanos: now,
    })
}

pub async fn handle_txn_commit(
    req: TxnCommitRequest,
    ctx: &OpsContext,
) -> Result<TxnCommitResponse, OpError> {
    let store = &*ctx.txn_store;

    let (buffer, started_at, delegated) =
        match store.claim_for_commit(req.txn_id, ctx.caller_connection_id)? {
            CommitClaim::Replay(resp) => return Ok(resp),
            CommitClaim::Claimed {
                buffer,
                started_at_unix_nanos,
                delegated,
            } => (*buffer, started_at_unix_nanos, delegated),
        };

    let ops_applied = buffer.ops_count();

    // Defense-in-depth: the append-time guard rejects any push that
    // would breach `MAX_TXN_OPS`, but a future code path that extends
    // the buffer through a different route would slip past it. Reject
    // an oversized buffer here too, before we touch the writer.
    if ops_applied > MAX_TXN_OPS {
        let mut entries = store.entries.lock();
        if let Some(entry) = entries.get_mut(&req.txn_id) {
            entry.state = TxnState::Aborted;
            entry.final_response = Some(TxnFinalResponse::Abort(TxnFinalAbort {
                operations_discarded: ops_applied,
            }));
        }
        return Err(OpError::TransactionTooLarge {
            ops: ops_applied,
            cap: MAX_TXN_OPS,
        });
    }

    // Build a single multi-phase Write from the buffer. The WAL
    // envelope (TxnBegin/Phase×N/TxnCommit) makes the whole commit
    // atomic; recovery's existing TXN state machine replays the
    // batch or discards it.
    let phases = build_phases(&buffer);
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
    let real_writer = crate::handlers::writer_handle::real_writer_handle(ctx)?;
    match real_writer.submit(write).await {
        Ok(_ack) => {}
        Err(err) => {
            let mut entries = store.entries.lock();
            if let Some(entry) = entries.get_mut(&req.txn_id) {
                entry.state = TxnState::Aborted;
                entry.final_response = Some(TxnFinalResponse::Abort(TxnFinalAbort {
                    operations_discarded: ops_applied,
                }));
            }
            return Err(OpError::ExecError(brain_planner::ExecError::WriterFailed(
                err,
            )));
        }
    }

    // Post-commit index cleanup for the txn's tombstones, mirroring the
    // direct FORGET handler. The writer's Tombstone phase updates redb,
    // which every memory probe reads, but the lexical (tantivy) row and the HyPE
    // question-vectors are maintained outside the write path — without
    // this, an in-txn FORGET would leave the memory searchable via the
    // lexical lane and keep its hypothetical-question vectors live.
    // `buffer.tombstoned` holds exactly the ids an in-txn FORGET
    // tombstoned; both cleanups are idempotent and best-effort, so a
    // memory that was encoded-then-forgotten in the same txn (never
    // indexed) is a harmless no-op.
    // Which tombstoned ids were hard-forgotten — the lexical indexer must
    // physically purge their text, not just tombstone the doc. An id
    // forgotten more than once in the txn counts as hard if any of its
    // forgets was Hard.
    let hard_forgotten: HashSet<MemoryId> = buffer
        .forgets
        .iter()
        .filter(|f| matches!(f.mode, ForgetMode::Hard))
        .map(|f| f.memory_id)
        .collect();
    for memory_id in &buffer.tombstoned {
        if let Some(dispatcher) = ctx.memory_text_dispatcher.as_ref() {
            dispatcher
                .dispatch(crate::index::text_indexer::MemoryTextOp::Forget {
                    id: *memory_id,
                    hard: hard_forgotten.contains(memory_id),
                })
                .await;
        }
        crate::handlers::hype_vectors::delete_hype_vectors(ctx, *memory_id);
    }

    let committed_at = now_unix_nanos();
    {
        let mut entries = store.entries.lock();
        if let Some(entry) = entries.get_mut(&req.txn_id) {
            entry.state = TxnState::Committed;
            entry.final_response = Some(TxnFinalResponse::Commit(TxnFinalCommit {
                committed_at_unix_nanos: committed_at,
                operations_applied: ops_applied,
            }));
        }
    }
    let _ = started_at; // reserved for future logging

    Ok(TxnCommitResponse {
        txn_id: req.txn_id,
        committed_at_unix_nanos: committed_at,
        operations_applied: ops_applied,
    })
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

/// Convert a `TxnBuffer` into a `Vec<Phase>` for the unified write
/// path. Phase ordering:
///
///   per encode: UpsertMemory + N × Link (encode-inline edges) for
///                Inserted outcomes only — TargetMissing edges drop
///                at buffer-time so they don't reach this point.
///   then       : standalone Link phases (TXN LINK ops)
///   then       : standalone Unlink phases (TXN UNLINK ops)
///   then       : Tombstone(Memory) phases (TXN FORGET ops)
///
/// The encode-first ordering matters: a TXN containing
/// ENCODE-A + LINK(A → B) needs A's row to land before the
/// LINK touches the edge table (the LINK doesn't read MEMORIES, but
/// the EDGES table key uses A's MemoryId — only valid if A was
/// minted).
pub(crate) fn build_phases(buffer: &TxnBuffer) -> Vec<crate::write::Phase> {
    use crate::write::phase::TombstoneMode as PhaseTombstoneMode;
    use crate::write::{Phase, TombstoneTarget};
    use brain_core::{EdgeKindRef, NodeRef, Salience};
    use brain_metadata::tables::edge::{derived_by, origin, zero_disambiguator};

    let mut phases: Vec<Phase> = Vec::with_capacity(
        buffer.encodes.len() * 2 + buffer.links.len() + buffer.unlinks.len() + buffer.forgets.len(),
    );

    for e in &buffer.encodes {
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

    for l in &buffer.links {
        phases.push(Phase::Link {
            from: NodeRef::Memory(l.source),
            to: NodeRef::Memory(l.target),
            kind: EdgeKindRef::Builtin(l.kind),
            weight: l.weight,
            origin: origin::EXPLICIT,
            derived_by: derived_by::CLIENT,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: l.created_at_unix_nanos,
        });
    }

    for u in &buffer.unlinks {
        phases.push(Phase::Unlink {
            from: NodeRef::Memory(u.source),
            to: NodeRef::Memory(u.target),
            kind: EdgeKindRef::Builtin(u.kind),
            disambiguator: zero_disambiguator(),
        });
    }

    for f in &buffer.forgets {
        phases.push(Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id: f.memory_id,
                mode: match f.mode {
                    brain_protocol::envelope::request::ForgetMode::Soft => PhaseTombstoneMode::Soft,
                    brain_protocol::envelope::request::ForgetMode::Hard => PhaseTombstoneMode::Hard,
                },
            },
            reason: 1, // ClientRequest
            at_unix_nanos: f.created_at_unix_nanos,
        });
    }

    phases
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

    #[test]
    fn abort_during_commit_refuses_and_leaves_the_txn_committing() {
        let store = TxnStore::new();
        let id = [1u8; 16];
        let mut buffer = TxnBuffer::default();
        fill_buffer(&mut buffer, 2);
        store.entries.lock().insert(
            id,
            TxnEntry {
                state: TxnState::Active,
                started_at_unix_nanos: 1,
                expires_at_unix_nanos: u64::MAX,
                timeout_seconds: DEFAULT_TIMEOUT_SECONDS,
                final_response: None,
                buffer: Some(buffer),
                delegated: None,
                scope: (brain_core::NamespaceId::SYSTEM, brain_core::SpaceId::NIL),
                connection_id: [0u8; 16],
            },
        );

        match store
            .claim_for_commit(id, [0u8; 16])
            .expect("active txn must be claimable")
        {
            CommitClaim::Claimed { buffer, .. } => assert_eq!(buffer.ops_count(), 2),
            CommitClaim::Replay(_) => panic!("active txn must not replay a commit"),
        }

        assert!(matches!(
            store.abort(id, [0u8; 16]),
            Err(OpError::TxnExpired)
        ));

        let entries = store.entries.lock();
        let entry = entries.get(&id).expect("claimed txn must remain present");
        assert_eq!(entry.state, TxnState::Committing);
        assert!(entry.final_response.is_none());
    }

    #[test]
    fn abort_active_txn_succeeds_and_reports_buffered_ops() {
        let store = TxnStore::new();
        let id = [2u8; 16];
        let mut buffer = TxnBuffer::default();
        fill_buffer(&mut buffer, 2);
        store.entries.lock().insert(
            id,
            TxnEntry {
                state: TxnState::Active,
                started_at_unix_nanos: 1,
                expires_at_unix_nanos: u64::MAX,
                timeout_seconds: DEFAULT_TIMEOUT_SECONDS,
                final_response: None,
                buffer: Some(buffer),
                delegated: None,
                scope: (brain_core::NamespaceId::SYSTEM, brain_core::SpaceId::NIL),
                connection_id: [0u8; 16],
            },
        );

        let response = store
            .abort(id, [0u8; 16])
            .expect("active txn must be abortable");
        assert_eq!(response.txn_id, id);
        assert_eq!(response.operations_discarded, 2);
    }

    /// A txn is open for the scope it began in until it commits or aborts:
    /// what keeps a space with one from being evicted (§8c).
    #[test]
    fn an_open_txn_is_reported_for_its_own_scope_only() {
        let store = TxnStore::new();
        let ns = brain_core::NamespaceId::from(3u32);
        let space = brain_core::SpaceId::from([5u8; 16]);
        store.entries.lock().insert(
            [1u8; 16],
            TxnEntry {
                state: TxnState::Active,
                started_at_unix_nanos: 1,
                expires_at_unix_nanos: u64::MAX,
                timeout_seconds: DEFAULT_TIMEOUT_SECONDS,
                final_response: None,
                buffer: Some(TxnBuffer::default()),
                delegated: None,
                scope: (ns, space),
                connection_id: [0u8; 16],
            },
        );
        assert!(store.has_open_txn(ns, space));
        assert!(!store.has_open_txn(ns, brain_core::SpaceId::from([6u8; 16])));
        store.entries.lock().get_mut(&[1u8; 16]).unwrap().state = TxnState::Committed;
        assert!(!store.has_open_txn(ns, space));
    }
}
