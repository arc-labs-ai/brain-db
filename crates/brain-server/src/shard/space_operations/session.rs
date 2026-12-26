//! Exact-space session lifecycle. The owner commits the session registry and
//! request receipts in the generation transaction after WAL sync. DELETE
//! drains the active-memory index in batches. ENCODE and RESTORE may add
//! memories between batches; the terminal batch removes the drained row.

use std::sync::Arc;

use brain_core::{NamespaceId, RequestId, SessionId, SpaceId, TxnId};
use brain_metadata::legal_hold::legal_holds_in_space_in_write;
use brain_metadata::registry::{
    read_session_create_receipt, read_session_delete_receipt, session_delete_incarnation,
};
use brain_metadata::session_get;
use brain_metadata::session_memories_first_n;
use brain_metadata::RowScope;
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::writer::WalSinkError;
use brain_ops::{OpError, RequestCaller};
use brain_protocol::{
    SessionCreateRequest, SessionCreateResponse, SessionDeleteRequest, SessionDeleteResponse,
};
use brain_storage::wal::payload::{
    ForgetMode, SessionDeleteState, SpaceTransactionOperation, SpaceTransactionPayload,
    MAX_SPACE_TRANSACTION_OPS, SESSION_TITLE_MAX_BYTES,
};
use brain_storage::wal::Lsn;
use uuid::Uuid;

use super::registry::JobClass;
use super::transaction::{PendingTransaction, SettledTransaction};
use super::writes::{Effect, LaneCtx, Stage, StageError};
use super::{now_unix_nanos, unavailable, SpaceOperations};

const SESSION_FORGET_DOMAIN: &[u8] = b"brain:space-session-forget";

/// Explicit provisioning for a session in the owner generation.
pub struct SessionCreateWrite {
    session: SessionId,
    title: Option<String>,
    request: RequestId,
}

pub struct PendingSessionCreate {
    transaction: PendingTransaction,
    response: SessionCreateResponse,
}

impl SpaceOperations {
    pub async fn create_session(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SessionCreateRequest,
    ) -> Result<SessionCreateResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "SESSION_CREATE")?;
        if SessionId(request.session_id) == SessionId::NONE {
            return Err(OpError::InvalidField {
                field: "session_id".into(),
                expected: Some("a nonzero session id".into()),
                actual: Some("0".into()),
                reason: "session_id 0 names no session".into(),
            });
        }
        if let Some(title) = &request.title {
            if title.len() > SESSION_TITLE_MAX_BYTES {
                return Err(OpError::InvalidField {
                    field: "title".into(),
                    expected: Some(format!("at most {SESSION_TITLE_MAX_BYTES} UTF-8 bytes")),
                    actual: Some(title.len().to_string()),
                    reason: "session title exceeds the byte limit".into(),
                });
            }
        }
        let key = self.slot_key(&caller).await?;
        let job = SessionCreateWrite {
            session: SessionId(request.session_id),
            title: request.title,
            request: RequestId::from(caller.operation_key()?),
        };
        self.submit(key, job, JobClass::Foreground, None).await
    }
}

impl SessionCreateWrite {
    pub fn stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Stage<SessionCreateResponse, PendingSessionCreate> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &LaneCtx<'_>,
    ) -> Result<Stage<SessionCreateResponse, PendingSessionCreate>, StageError> {
        let namespace = ctx.namespace();
        let space = ctx.identity().space();
        let session_id = self.session.raw();
        let now = now_unix_nanos()?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"brain:space-session-create");
        hasher.update(&session_id.to_le_bytes());
        hasher.update(&[u8::from(self.title.is_some())]);
        if let Some(title) = &self.title {
            hasher.update(title.as_bytes());
        }
        let digest = *hasher.finalize().as_bytes();
        let (receipt, row) = ctx.records().with_scoped_snapshot(unavailable, |txn, _| {
            let receipt =
                read_session_create_receipt(txn, self.request, now).map_err(unavailable)?;
            let row = if receipt.is_none() {
                session_get(txn, namespace.raw(), space.into(), session_id).map_err(unavailable)?
            } else {
                None
            };
            Ok((receipt, row))
        })?;
        let response = |created, (created_at_unix_nanos, last_active_unix_nanos, memory_count)| {
            SessionCreateResponse {
                space_id: space.into(),
                session_id,
                created,
                created_at_unix_nanos,
                last_active_unix_nanos,
                memory_count,
            }
        };
        if let Some(receipt) = receipt {
            if !receipt.matches(digest) {
                return Err(OpError::Conflict(
                    "request id already used with different session inputs".into(),
                )
                .into());
            }
            return Ok(Stage::Answer(Ok(response(
                false,
                receipt.original_fields(),
            ))));
        }
        let answer = match row {
            Some(row) => response(
                false,
                (
                    row.created_at_unix_nanos,
                    row.last_active_unix_nanos,
                    row.memory_count,
                ),
            ),
            None => response(true, (now, now, 0)),
        };
        let member = SpaceTransactionOperation::create_session(
            namespace,
            space,
            self.session,
            self.title,
            self.request,
            digest,
            now,
        )
        .map_err(unavailable)?;
        let transaction = SpaceTransactionPayload::new_group(
            ctx.identity(),
            TxnId(Uuid::now_v7()),
            now,
            vec![member],
        )
        .map_err(unavailable)?;
        Ok(Stage::Append {
            record: transaction.wal_record(),
            pending: PendingSessionCreate {
                transaction: PendingTransaction::admin(transaction),
                response: answer,
            },
        })
    }
}

impl PendingSessionCreate {
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<SessionCreateResponse, OpError>) {
        let (effect, settled) = self.transaction.finish(ctx, outcome);
        let answer = settled.and_then(|settled| match settled {
            SettledTransaction::Admin => Ok(self.response),
            SettledTransaction::Scoped(_) | SettledTransaction::Single(_) => Err(
                OpError::Internal("session CREATE settled as a client operation".into()),
            ),
        });
        (effect, answer)
    }
}

/// One lane job of a SESSION_DELETE: forget the session's next batch of
/// active memories.
pub struct SessionForgetWrite {
    session: SessionId,
    mode: ForgetMode,
    request_id: [u8; 16],
}

/// A committed terminal result or a request to submit the next batch.
pub enum SessionForgetBatch {
    Continue,
    Complete { existed: bool, forgotten: u64 },
}

/// A staged session DELETE batch and its answer.
pub struct PendingSessionForget {
    transaction: PendingTransaction,
    answer: SessionForgetBatch,
}

impl SpaceOperations {
    /// Drain and remove a session of the caller's exact generation.
    /// Requires FORGET. Session `0` is no session and is refused.
    pub async fn delete_session(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SessionDeleteRequest,
    ) -> Result<SessionDeleteResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::FORGET, "SESSION_DELETE")?;
        let session = SessionId(request.session_id);
        if session == SessionId::NONE {
            return Err(OpError::InvalidRequest(
                "session_id 0 names no session".into(),
            ));
        }
        let key = self.slot_key(&caller).await?;
        let mode = if request.hard {
            ForgetMode::Hard
        } else {
            ForgetMode::Soft
        };
        let request_id = caller.operation_key()?;
        loop {
            let job = SessionForgetWrite {
                session,
                mode,
                request_id,
            };
            let result = self.submit(key, job, JobClass::Foreground, None).await?;
            if let SessionForgetBatch::Complete { existed, forgotten } = result {
                return Ok(SessionDeleteResponse {
                    space_id: caller.space_id.into(),
                    session_id: request.session_id,
                    existed,
                    memories_forgotten: forgotten,
                });
            }
        }
    }
}

impl SessionForgetWrite {
    /// Return a bound result or stage the next batch of a session deletion.
    /// A new hard batch requires the space to be free of legal holds.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<SessionForgetBatch, PendingSessionForget> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &LaneCtx<'_>,
    ) -> Result<Stage<SessionForgetBatch, PendingSessionForget>, StageError> {
        let namespace = ctx.namespace();
        let space = ctx.identity().space();
        let hard = self.mode == ForgetMode::Hard;
        let now = now_unix_nanos()?;
        let request_id = RequestId::from(self.request_id);
        let digest = request_hash(namespace, space, &self);
        let (receipt, incarnation, row_exists, mut memories) =
            ctx.records().with_scoped_snapshot(unavailable, |txn, _| {
                let receipt =
                    read_session_delete_receipt(txn, request_id, now).map_err(unavailable)?;
                let incarnation =
                    session_delete_incarnation(txn, self.session).map_err(unavailable)?;
                let row = session_get(txn, namespace.raw(), space.into(), self.session.raw())
                    .map_err(unavailable)?;
                let memories =
                    session_memories_first_n(txn, self.session, MAX_SPACE_TRANSACTION_OPS + 1)
                        .map_err(unavailable)?;
                Ok((receipt, incarnation, row.is_some(), memories))
            })?;
        let prior_forgotten = if let Some(receipt) = receipt {
            if !receipt.matches(digest) {
                return Err(OpError::Conflict(
                    "request id already used with different session inputs".into(),
                )
                .into());
            }
            match receipt.state() {
                SessionDeleteState::Absent => {
                    return Ok(Stage::Answer(Ok(SessionForgetBatch::Complete {
                        existed: false,
                        forgotten: 0,
                    })));
                }
                SessionDeleteState::Removed { forgotten } => {
                    return Ok(Stage::Answer(Ok(SessionForgetBatch::Complete {
                        existed: true,
                        forgotten,
                    })));
                }
                SessionDeleteState::Draining {
                    incarnation: original,
                    forgotten,
                } => {
                    if incarnation != Some(original) {
                        return Ok(Stage::Answer(Ok(SessionForgetBatch::Complete {
                            existed: true,
                            forgotten,
                        })));
                    }
                    forgotten
                }
            }
        } else {
            0
        };
        if hard {
            refuse_held_space(ctx, namespace, space)?;
        }
        let more = memories.len() > MAX_SPACE_TRANSACTION_OPS;
        memories.truncate(MAX_SPACE_TRANSACTION_OPS);
        let forgotten = prior_forgotten
            .checked_add(memories.len() as u64)
            .ok_or_else(|| OpError::Internal("session DELETE count overflow".into()))?;
        let tx_id = TxnId(Uuid::now_v7());
        let (state, answer) = if more {
            (
                SessionDeleteState::Draining {
                    incarnation: incarnation.unwrap_or(tx_id),
                    forgotten,
                },
                SessionForgetBatch::Continue,
            )
        } else if row_exists {
            (
                SessionDeleteState::Removed { forgotten },
                SessionForgetBatch::Complete {
                    existed: true,
                    forgotten,
                },
            )
        } else {
            (
                SessionDeleteState::Absent,
                SessionForgetBatch::Complete {
                    existed: false,
                    forgotten: 0,
                },
            )
        };
        let lexical = memories
            .iter()
            .map(|&id| LexicalChange::MemoryForgotten { id, space, hard })
            .collect();
        let mut members = Vec::with_capacity(2);
        if !memories.is_empty() {
            members.push(
                SpaceTransactionOperation::forget_session(
                    namespace,
                    space,
                    self.session,
                    self.mode,
                    memories,
                    RequestId(Uuid::now_v7()),
                    digest,
                    now,
                )
                .map_err(unavailable)?,
            );
        }
        members.push(
            SpaceTransactionOperation::delete_session(
                namespace,
                space,
                self.session,
                state,
                request_id,
                digest,
                now,
            )
            .map_err(unavailable)?,
        );
        let transaction = SpaceTransactionPayload::new_group(ctx.identity(), tx_id, now, members)
            .map_err(unavailable)?;
        Ok(Stage::Append {
            record: transaction.wal_record(),
            pending: PendingSessionForget {
                transaction: PendingTransaction::admin_with_lexical(transaction, lexical),
                answer,
            },
        })
    }
}

impl PendingSessionForget {
    /// Whether the staged transaction retires any memory.
    pub fn retires_memories(&self) -> bool {
        self.transaction.retires_memories()
    }

    /// Apply the batch at its synced LSN and return its lexical removals.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<SessionForgetBatch, OpError>) {
        let (effect, settled) = self.transaction.finish(ctx, outcome);
        let answer = settled.and_then(|settled| match settled {
            SettledTransaction::Admin => Ok(self.answer),
            SettledTransaction::Scoped(_) | SettledTransaction::Single(_) => Err(
                OpError::Internal("session FORGET settled as a client operation".into()),
            ),
        });
        (effect, answer)
    }
}

/// Refuse with a conflict when any legal hold names the space, read in a
/// write transaction of the namespace control store so it is ordered with
/// every hold set or release.
fn refuse_held_space(
    ctx: &LaneCtx<'_>,
    namespace: NamespaceId,
    space: SpaceId,
) -> Result<(), OpError> {
    let control = ctx.stores().get(namespace).map_err(unavailable)?;
    let txn = control.write_txn().map_err(unavailable)?;
    let holds = legal_holds_in_space_in_write(&txn, RowScope::new(namespace, space))
        .map_err(unavailable)?;
    txn.abort().map_err(unavailable)?;
    if holds.is_empty() {
        Ok(())
    } else {
        Err(OpError::Conflict(
            "a hard SESSION_DELETE is refused while the space is under legal hold".into(),
        ))
    }
}

fn request_hash(namespace: NamespaceId, space: SpaceId, write: &SessionForgetWrite) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(SESSION_FORGET_DOMAIN);
    hasher.update(&namespace.raw().to_le_bytes());
    hasher.update(&<[u8; 16]>::from(space));
    hasher.update(&write.session.raw().to_le_bytes());
    hasher.update(&[write.mode as u8]);
    hasher.update(&write.request_id);
    *hasher.finalize().as_bytes()
}
