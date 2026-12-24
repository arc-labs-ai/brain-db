use std::time::{Duration, Instant};

use super::{
    OpError, TxnAuthority, TxnBuffer, TxnFinalAbort, TxnFinalCommit, TxnFinalRefusal,
    TxnFinalResponse, TxnState,
};

const TERMINAL_RETENTION: Duration = Duration::from_secs(30);

pub struct TxnEntry {
    state: TxnState,
    started_at_unix_nanos: u64,
    deadline: Instant,
    timeout_seconds: u32,
    final_response: Option<TxnFinalResponse>,
    buffer: Option<TxnBuffer>,
    authority: TxnAuthority,
    /// Session that opened the transaction. All-zero denotes an in-process caller.
    connection_id: [u8; 16],
}

impl TxnEntry {
    /// Deadlines end at the platform horizon when the requested interval cannot fit.
    fn deadline_after(base: Instant, interval: Duration) -> Instant {
        if let Some(deadline) = base.checked_add(interval) {
            return deadline;
        }
        let mut low = 0u128;
        let mut high = interval.as_nanos();
        let mut best = base;
        for _ in 0..u128::BITS {
            if low == high {
                break;
            }
            let middle = low + (high - low).div_ceil(2);
            // Every candidate is bounded by the input Duration's seconds and nanos.
            let candidate = Duration::new(
                (middle / 1_000_000_000) as u64,
                (middle % 1_000_000_000) as u32,
            );
            match base.checked_add(candidate) {
                Some(deadline) => {
                    best = deadline;
                    low = middle;
                }
                None => high = middle - 1,
            }
        }
        best
    }

    pub fn begin(
        now: Instant,
        started_at_unix_nanos: u64,
        timeout_seconds: u32,
        connection_id: [u8; 16],
        authority: TxnAuthority,
    ) -> Self {
        let deadline = Self::deadline_after(now, Duration::from_secs(u64::from(timeout_seconds)));
        Self {
            state: TxnState::Active,
            started_at_unix_nanos,
            deadline,
            timeout_seconds,
            final_response: None,
            buffer: Some(TxnBuffer::default()),
            authority,
            connection_id,
        }
    }

    pub fn state(&self) -> TxnState {
        self.state
    }

    pub fn started_at_unix_nanos(&self) -> u64 {
        self.started_at_unix_nanos
    }

    pub fn scheduled_deadline(&self) -> Option<Instant> {
        (self.state != TxnState::Committing).then_some(self.deadline)
    }

    pub fn timeout_seconds(&self) -> u32 {
        self.timeout_seconds
    }

    pub fn final_response(&self) -> Option<TxnFinalResponse> {
        self.final_response
    }

    pub fn authority(&self) -> &TxnAuthority {
        &self.authority
    }

    pub fn connection_id(&self) -> [u8; 16] {
        self.connection_id
    }

    pub fn touch_active(&mut self, now: Instant) -> Result<Instant, OpError> {
        self.require_state(TxnState::Active)?;
        let deadline =
            Self::deadline_after(now, Duration::from_secs(u64::from(self.timeout_seconds)));
        self.deadline = deadline;
        Ok(self.deadline)
    }

    pub fn with_active_buffer<R>(
        &mut self,
        now: Instant,
        f: impl FnOnce(&mut TxnBuffer) -> Result<R, OpError>,
    ) -> Result<R, OpError> {
        self.require_state(TxnState::Active)?;
        let deadline =
            Self::deadline_after(now, Duration::from_secs(u64::from(self.timeout_seconds)));
        let result = f(self.buffer.as_mut().ok_or(OpError::TxnExpired)?)?;
        self.deadline = deadline;
        Ok(result)
    }

    fn require_state(&self, expected: TxnState) -> Result<(), OpError> {
        if self.state == expected {
            Ok(())
        } else {
            Err(match self.final_response {
                Some(TxnFinalResponse::Refused(final_refusal)) => final_refusal.refusal.error(),
                _ => OpError::TxnExpired,
            })
        }
    }

    pub fn mark_committing(&mut self) -> Result<TxnBuffer, OpError> {
        self.require_state(TxnState::Active)?;
        let buffer = self.buffer.take().ok_or(OpError::TxnExpired)?;
        self.state = TxnState::Committing;
        Ok(buffer)
    }

    pub fn abort(&mut self, now: Instant) -> Result<u32, OpError> {
        self.require_state(TxnState::Active)?;
        let ops = self.buffer.as_ref().map(TxnBuffer::ops_count).unwrap_or(0);
        let deadline = Self::deadline_after(now, TERMINAL_RETENTION);
        self.record_abort(
            TxnFinalResponse::Abort(TxnFinalAbort {
                operations_discarded: ops,
            }),
            deadline,
        );
        Ok(ops)
    }

    pub fn expire(&mut self) -> Result<(), OpError> {
        self.require_state(TxnState::Active)?;
        let deadline = Self::deadline_after(self.deadline, TERMINAL_RETENTION);
        self.state = TxnState::Expired;
        self.buffer = None;
        self.deadline = deadline;
        Ok(())
    }

    pub fn refuse_commit(&mut self, refusal: TxnFinalRefusal, now: Instant) -> Result<(), OpError> {
        self.require_state(TxnState::Committing)?;
        let deadline = Self::deadline_after(now, TERMINAL_RETENTION);
        self.record_abort(TxnFinalResponse::Refused(refusal), deadline);
        Ok(())
    }

    fn record_abort(&mut self, response: TxnFinalResponse, deadline: Instant) {
        self.state = TxnState::Aborted;
        self.buffer = None;
        self.final_response = Some(response);
        self.deadline = deadline;
    }

    pub fn restore_active_after_refusal(&mut self, buffer: TxnBuffer) -> Result<(), OpError> {
        self.require_state(TxnState::Committing)?;
        self.buffer = Some(buffer);
        self.state = TxnState::Active;
        Ok(())
    }

    pub fn mark_committed(
        &mut self,
        response: TxnFinalCommit,
        now: Instant,
    ) -> Result<(), OpError> {
        self.require_state(TxnState::Committing)?;
        let deadline = Self::deadline_after(now, TERMINAL_RETENTION);
        self.state = TxnState::Committed;
        self.final_response = Some(TxnFinalResponse::Commit(response));
        self.deadline = deadline;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BufferedForget, BufferedReplay, BufferedUnlink, ForgetMode, PendingEdge};
    use super::*;

    fn authority() -> TxnAuthority {
        let space = SpaceId::from([1; 16]);
        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([2; 16]),
            space,
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        TxnAuthority::new(
            identity,
            brain_core::NamespaceId::from(1),
            space,
            "space".into(),
            None,
            brain_core::TrustTier::Asserted,
            [1; 16],
        )
        .unwrap()
    }
    use brain_core::{EdgeKind, MemoryId, SpaceId};
    use brain_protocol::envelope::response::ForgetResponse;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn txn_deadline_saturates_exactly_and_preserves_normal_intervals() {
        let horizon = super::super::tests::injected_horizon();
        let before = horizon.checked_sub(Duration::from_nanos(1)).unwrap();
        assert_eq!(
            TxnEntry::deadline_after(before, Duration::from_nanos(2)),
            horizon
        );
        assert_eq!(TxnEntry::deadline_after(horizon, Duration::MAX), horizon);
        assert_eq!(TxnEntry::deadline_after(horizon, Duration::ZERO), horizon);
        let now = Instant::now();
        for interval in [
            Duration::ZERO,
            Duration::from_nanos(1),
            Duration::from_secs(30),
            Duration::from_secs(300),
        ] {
            assert_eq!(
                TxnEntry::deadline_after(now, interval),
                now.checked_add(interval).unwrap()
            );
        }
    }

    #[test]
    fn txn_deadline_horizon_keeps_buffer_and_terminal_transitions_total() {
        let horizon = super::super::tests::injected_horizon();
        let start = horizon.checked_sub(Duration::from_secs(1)).unwrap();
        let mut entry = TxnEntry::begin(start, 7, 300, [1; 16], authority());
        assert_eq!(entry.scheduled_deadline(), Some(horizon));
        let calls = std::cell::Cell::new(0);
        entry
            .with_active_buffer(horizon, |buffer| {
                calls.set(calls.get() + 1);
                *buffer = populated_buffer(10);
                Ok(())
            })
            .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(entry.scheduled_deadline(), Some(horizon));
        let buffer = entry.mark_committing().unwrap();
        assert_eq!(buffer.ops_count(), 2);
        let response = TxnFinalCommit {
            committed_at_unix_nanos: 8,
            operations_applied: 2,
        };
        entry.mark_committed(response, horizon).unwrap();
        assert_eq!(entry.state(), TxnState::Committed);
        assert_eq!(
            entry.final_response(),
            Some(TxnFinalResponse::Commit(response))
        );
        assert_eq!(entry.scheduled_deadline(), Some(horizon));
        assert!(entry
            .with_active_buffer(horizon, |_| {
                calls.set(99);
                Ok(())
            })
            .is_err());
        assert_eq!(calls.get(), 1);
        for committing in [false, true] {
            let mut entry = TxnEntry::begin(start, 7, 300, [1; 16], authority());
            if committing {
                entry.mark_committing().unwrap();
                entry.refuse_commit(size_refusal(0), horizon).unwrap();
            } else {
                entry.abort(horizon).unwrap();
            }
            assert_eq!(entry.state(), TxnState::Aborted);
            assert_eq!(entry.scheduled_deadline(), Some(horizon));
        }
        let mut entry = TxnEntry::begin(start, 7, 300, [1; 16], authority());
        entry.expire().unwrap();
        assert_eq!(entry.state(), TxnState::Expired);
        assert_eq!(entry.scheduled_deadline(), Some(horizon));
    }

    fn populated_buffer(seed: u8) -> TxnBuffer {
        let forget = BufferedForget {
            memory_id: MemoryId::from(u128::from(seed)),
            mode: ForgetMode::Soft,
            request_id: [seed; 16],
            request_hash: [seed + 1; 32],
            created_at_unix_nanos: 11,
            space_id: SpaceId(uuid::Uuid::nil()),
        };
        let unlink = BufferedUnlink {
            source: MemoryId::from(u128::from(seed + 2)),
            target: MemoryId::from(u128::from(seed + 3)),
            kind: EdgeKind::Caused,
            request_id: [seed + 4; 16],
            request_hash: [seed + 5; 32],
            created_at_unix_nanos: 12,
            space_id: forget.space_id,
        };
        let mut buffer = TxnBuffer {
            forgets: vec![forget],
            unlinks: vec![unlink],
            tombstoned: HashSet::from([forget.memory_id]),
            request_id_cache: HashMap::from([
                (
                    forget.request_id,
                    BufferedReplay::Forget(ForgetResponse {
                        memory_id: forget.memory_id.raw(),
                        was_already_forgotten: false,
                        edges_removed: 1,
                        restore_until: None,
                    }),
                ),
                (
                    unlink.request_id,
                    BufferedReplay::Unlink {
                        source: unlink.source,
                        target: unlink.target,
                        kind: unlink.kind,
                        removed: true,
                    },
                ),
            ]),
            request_hashes: HashMap::from([
                (forget.request_id, forget.request_hash),
                (unlink.request_id, unlink.request_hash),
            ]),
            ..TxnBuffer::default()
        };
        buffer.mark_edge_unlinked(unlink.source, unlink.kind, unlink.target);
        buffer
    }

    type ForgetSnapshot = (MemoryId, ForgetMode, [u8; 16], [u8; 32], u64, SpaceId);
    type UnlinkSnapshot = (
        MemoryId,
        MemoryId,
        EdgeKind,
        [u8; 16],
        [u8; 32],
        u64,
        SpaceId,
    );

    #[derive(Debug, PartialEq)]
    enum ReplaySnapshot {
        Forget(ForgetResponse),
        Unlink(MemoryId, MemoryId, EdgeKind, bool),
    }

    #[derive(Debug, PartialEq)]
    struct BufferSnapshot {
        forgets: Vec<ForgetSnapshot>,
        unlinks: Vec<UnlinkSnapshot>,
        replay: HashMap<[u8; 16], ReplaySnapshot>,
        request_hashes: HashMap<[u8; 16], [u8; 32]>,
        tombstoned: HashSet<MemoryId>,
        pending_edges: Vec<PendingEdge>,
    }

    #[derive(Debug, PartialEq)]
    struct EntrySnapshot {
        state: TxnState,
        buffer: Option<BufferSnapshot>,
        final_response: Option<TxnFinalResponse>,
        deadline: Instant,
    }

    impl EntrySnapshot {
        fn capture(entry: &TxnEntry, name: &str, source_state: TxnState) -> Self {
            let buffer = entry.buffer.as_ref().map(|buffer| {
                assert!(
                    buffer.encodes.is_empty() && buffer.links.is_empty(),
                    "{name} from {source_state:?}: unexpected encode or link operations"
                );
                BufferSnapshot {
                    forgets: buffer
                        .forgets
                        .iter()
                        .map(|op| {
                            (
                                op.memory_id,
                                op.mode,
                                op.request_id,
                                op.request_hash,
                                op.created_at_unix_nanos,
                                op.space_id,
                            )
                        })
                        .collect(),
                    unlinks: buffer
                        .unlinks
                        .iter()
                        .map(|op| {
                            (
                                op.source,
                                op.target,
                                op.kind,
                                op.request_id,
                                op.request_hash,
                                op.created_at_unix_nanos,
                                op.space_id,
                            )
                        })
                        .collect(),
                    replay: buffer
                        .request_id_cache
                        .iter()
                        .map(|(&id, replay)| {
                            let replay = match *replay {
                                BufferedReplay::Forget(response) => {
                                    ReplaySnapshot::Forget(response)
                                }
                                BufferedReplay::Unlink {
                                    source,
                                    target,
                                    kind,
                                    removed,
                                } => ReplaySnapshot::Unlink(source, target, kind, removed),
                                BufferedReplay::Encode { .. } | BufferedReplay::Link { .. } => {
                                    panic!(
                                        "{name} from {source_state:?}: unexpected replay for {id:?}"
                                    )
                                }
                            };
                            (id, replay)
                        })
                        .collect(),
                    request_hashes: buffer.request_hashes.clone(),
                    tombstoned: buffer.tombstoned.clone(),
                    pending_edges: buffer.pending_edges().copied().collect(),
                }
            });
            Self {
                state: entry.state(),
                buffer,
                final_response: entry.final_response,
                deadline: entry.deadline,
            }
        }
    }

    fn entry_in(state: TxnState) -> TxnEntry {
        let mut entry = TxnEntry::begin(Instant::now(), 10, 60, [1; 16], authority());
        match state {
            TxnState::Active => entry.buffer = Some(populated_buffer(1)),
            TxnState::Committing => {
                entry.mark_committing().unwrap();
            }
            TxnState::Committed => {
                entry.mark_committing().unwrap();
                entry
                    .mark_committed(
                        TxnFinalCommit {
                            committed_at_unix_nanos: 20,
                            operations_applied: 2,
                        },
                        Instant::now(),
                    )
                    .unwrap();
            }
            TxnState::Aborted => {
                entry.mark_committing().unwrap();
                entry
                    .refuse_commit(size_refusal(3), Instant::now())
                    .unwrap();
            }
            TxnState::Expired => entry.expire().unwrap(),
        }
        assert_eq!(entry.state(), state);
        entry
    }

    fn size_refusal(operations_discarded: u32) -> TxnFinalRefusal {
        TxnFinalRefusal {
            operations_discarded,
            refusal: super::super::TxnSizeRefusal::WalPayloadTooLarge { bytes: 2, limit: 1 },
        }
    }

    type Transition = fn(&mut TxnEntry) -> Result<(), OpError>;

    #[test]
    fn every_illegal_state_transition_leaves_entry_unchanged() {
        let states = [
            TxnState::Active,
            TxnState::Committing,
            TxnState::Committed,
            TxnState::Aborted,
            TxnState::Expired,
        ];
        let transitions: [(&str, TxnState, Transition); 6] = [
            ("mark_committing", TxnState::Active, |entry| {
                entry.mark_committing().map(drop)
            }),
            ("abort", TxnState::Active, |entry| {
                entry.abort(Instant::now()).map(drop)
            }),
            ("expire", TxnState::Active, TxnEntry::expire),
            ("refuse_commit", TxnState::Committing, |entry| {
                entry.refuse_commit(size_refusal(7), Instant::now())
            }),
            (
                "restore_active_after_refusal",
                TxnState::Committing,
                |entry| entry.restore_active_after_refusal(populated_buffer(20)),
            ),
            ("mark_committed", TxnState::Committing, |entry| {
                entry.mark_committed(
                    TxnFinalCommit {
                        committed_at_unix_nanos: 30,
                        operations_applied: 9,
                    },
                    Instant::now(),
                )
            }),
        ];

        for (name, allowed, transition) in transitions {
            for state in states {
                if state == allowed {
                    continue;
                }
                let mut entry = entry_in(state);
                let before = EntrySnapshot::capture(&entry, name, state);
                let error = transition(&mut entry).unwrap_err();
                assert!(
                    matches!(
                        (state, &error),
                        (
                            TxnState::Aborted,
                            OpError::TransactionWalPayloadTooLarge { bytes: 2, limit: 1 }
                        ) | (
                            TxnState::Active
                                | TxnState::Committing
                                | TxnState::Committed
                                | TxnState::Expired,
                            OpError::TxnExpired
                        )
                    ),
                    "{name} from {state:?}: {error:?}"
                );
                assert_eq!(
                    EntrySnapshot::capture(&entry, name, state),
                    before,
                    "{name} from {state:?}"
                );
            }
        }
    }
}
