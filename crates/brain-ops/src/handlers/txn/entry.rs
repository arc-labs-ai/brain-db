use super::{
    DelegatedIdentity, OpError, TxnBuffer, TxnFinalAbort, TxnFinalCommit, TxnFinalResponse,
    TxnState,
};

pub struct TxnEntry {
    state: TxnState,
    pub started_at_unix_nanos: u64,
    pub expires_at_unix_nanos: u64,
    pub timeout_seconds: u32,
    pub final_response: Option<TxnFinalResponse>,
    pub buffer: Option<TxnBuffer>,
    pub delegated: Option<DelegatedIdentity>,
    /// Session that opened the transaction. All-zero denotes an in-process caller.
    pub connection_id: [u8; 16],
}

impl TxnEntry {
    pub fn begin(
        started_at_unix_nanos: u64,
        timeout_seconds: u32,
        delegated: Option<DelegatedIdentity>,
        connection_id: [u8; 16],
    ) -> Self {
        Self {
            state: TxnState::Active,
            started_at_unix_nanos,
            expires_at_unix_nanos: started_at_unix_nanos
                .saturating_add(u64::from(timeout_seconds) * 1_000_000_000),
            timeout_seconds,
            final_response: None,
            buffer: Some(TxnBuffer::default()),
            delegated,
            connection_id,
        }
    }

    pub fn state(&self) -> TxnState {
        self.state
    }

    fn require_state(&self, expected: TxnState) -> Result<(), OpError> {
        if self.state == expected {
            Ok(())
        } else {
            Err(OpError::TxnExpired)
        }
    }

    pub fn mark_committing(&mut self) -> Result<TxnBuffer, OpError> {
        self.require_state(TxnState::Active)?;
        let buffer = self.buffer.take().ok_or(OpError::TxnExpired)?;
        self.state = TxnState::Committing;
        Ok(buffer)
    }

    pub fn abort(&mut self) -> Result<u32, OpError> {
        self.require_state(TxnState::Active)?;
        let ops = self.buffer.as_ref().map(TxnBuffer::ops_count).unwrap_or(0);
        self.record_abort(ops);
        Ok(ops)
    }

    pub fn expire(&mut self) -> Result<(), OpError> {
        self.require_state(TxnState::Active)?;
        self.state = TxnState::Expired;
        self.buffer = None;
        Ok(())
    }

    pub fn abort_commit(&mut self, operations_discarded: u32) -> Result<(), OpError> {
        self.require_state(TxnState::Committing)?;
        self.record_abort(operations_discarded);
        Ok(())
    }

    fn record_abort(&mut self, operations_discarded: u32) {
        self.state = TxnState::Aborted;
        self.buffer = None;
        self.final_response = Some(TxnFinalResponse::Abort(TxnFinalAbort {
            operations_discarded,
        }));
    }

    pub fn restore_active_after_refusal(&mut self, buffer: TxnBuffer) -> Result<(), OpError> {
        self.require_state(TxnState::Committing)?;
        self.buffer = Some(buffer);
        self.state = TxnState::Active;
        Ok(())
    }

    pub fn mark_committed(&mut self, response: TxnFinalCommit) -> Result<(), OpError> {
        self.require_state(TxnState::Committing)?;
        self.state = TxnState::Committed;
        self.final_response = Some(TxnFinalResponse::Commit(response));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BufferedForget, BufferedReplay, BufferedUnlink, ForgetMode};
    use super::*;
    use brain_core::{EdgeKind, MemoryId, SpaceId};
    use brain_planner::ForgetOutcome;
    use std::collections::{HashMap, HashSet};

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
        TxnBuffer {
            forgets: vec![forget],
            unlinks: vec![unlink],
            tombstoned: HashSet::from([forget.memory_id]),
            unlinked_edges: HashSet::from([(unlink.source, unlink.kind, unlink.target)]),
            request_id_cache: HashMap::from([
                (
                    forget.request_id,
                    BufferedReplay::Forget {
                        memory_id: forget.memory_id,
                        outcome: ForgetOutcome::Tombstoned,
                    },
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
        }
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
        Forget(MemoryId, ForgetOutcome),
        Unlink(MemoryId, MemoryId, EdgeKind, bool),
    }

    #[derive(Debug, PartialEq)]
    struct BufferSnapshot {
        forgets: Vec<ForgetSnapshot>,
        unlinks: Vec<UnlinkSnapshot>,
        replay: HashMap<[u8; 16], ReplaySnapshot>,
        request_hashes: HashMap<[u8; 16], [u8; 32]>,
        tombstoned: HashSet<MemoryId>,
        unlinked_edges: HashSet<(MemoryId, EdgeKind, MemoryId)>,
    }

    #[derive(Debug, PartialEq)]
    struct EntrySnapshot {
        state: TxnState,
        buffer: Option<BufferSnapshot>,
        final_response: Option<TxnFinalResponse>,
        expires_at_unix_nanos: u64,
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
                                BufferedReplay::Forget { memory_id, outcome } => {
                                    ReplaySnapshot::Forget(memory_id, outcome)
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
                    unlinked_edges: buffer.unlinked_edges.clone(),
                }
            });
            Self {
                state: entry.state(),
                buffer,
                final_response: entry.final_response,
                expires_at_unix_nanos: entry.expires_at_unix_nanos,
            }
        }
    }

    fn entry_in(state: TxnState) -> TxnEntry {
        let mut entry = TxnEntry::begin(10, 60, None, [1; 16]);
        match state {
            TxnState::Active => entry.buffer = Some(populated_buffer(1)),
            TxnState::Committing => {
                entry.mark_committing().unwrap();
            }
            TxnState::Committed => {
                entry.mark_committing().unwrap();
                entry
                    .mark_committed(TxnFinalCommit {
                        committed_at_unix_nanos: 20,
                        operations_applied: 2,
                    })
                    .unwrap();
            }
            TxnState::Aborted => {
                entry.mark_committing().unwrap();
                entry.abort_commit(3).unwrap();
            }
            TxnState::Expired => entry.expire().unwrap(),
        }
        assert_eq!(entry.state(), state);
        entry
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
            ("abort", TxnState::Active, |entry| entry.abort().map(drop)),
            ("expire", TxnState::Active, TxnEntry::expire),
            ("abort_commit", TxnState::Committing, |entry| {
                entry.abort_commit(7)
            }),
            (
                "restore_active_after_refusal",
                TxnState::Committing,
                |entry| entry.restore_active_after_refusal(populated_buffer(20)),
            ),
            ("mark_committed", TxnState::Committing, |entry| {
                entry.mark_committed(TxnFinalCommit {
                    committed_at_unix_nanos: 30,
                    operations_applied: 9,
                })
            }),
        ];

        for (name, allowed, transition) in transitions {
            for state in states {
                if state == allowed {
                    continue;
                }
                let mut entry = entry_in(state);
                let before = EntrySnapshot::capture(&entry, name, state);
                assert!(
                    matches!(transition(&mut entry), Err(OpError::TxnExpired)),
                    "{name} from {state:?}"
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
