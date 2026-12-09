//! SESSION_DELETE on an exact space: forget every active memory of one
//! session of the caller's generation.
//!
//! The delete runs as a sequence of lane jobs on the space. Each job selects
//! up to [`SESSION_FORGET_BATCH`] of the session's active memories, lowest
//! memory id first, and commits them as one session FORGET member of a space
//! transaction, synced to the WAL before it applies; replay forgets exactly
//! the memories the record lists. The delete ends with the first job that
//! selects fewer than a full batch. A delete interrupted between records
//! leaves the remaining memories active, and a retry of the request forgets
//! them.
//!
//! A soft delete keeps each memory restorable for the FORGET grace; a hard
//! delete is final, and is refused while any legal hold names the space,
//! space-wide or for one subject. The default session is never deleted. The
//! namespace store's session registry row is not touched.

use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, RequestId, SessionId, SpaceId, TxnId};
use brain_metadata::legal_hold::legal_holds_in_space_in_write;
use brain_metadata::{select_session_forget, RowScope};
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::writer::WalSinkError;
use brain_ops::{OpError, RequestCaller};
use brain_protocol::{SessionDeleteRequest, SessionDeleteResponse};
use brain_storage::wal::payload::{
    ForgetMode, SpaceTransactionOperation, SpaceTransactionPayload, MAX_SPACE_TRANSACTION_OPS,
};
use brain_storage::wal::Lsn;
use uuid::Uuid;

use super::registry::JobClass;
use super::transaction::{PendingTransaction, SettledTransaction};
use super::writes::{Effect, LaneCtx, Stage, StageError};
use super::{now_unix_nanos, unavailable, SpaceOperations};

/// The most memories one session FORGET record lists.
const SESSION_FORGET_BATCH: u16 = {
    assert!(MAX_SPACE_TRANSACTION_OPS <= u16::MAX as usize);
    MAX_SPACE_TRANSACTION_OPS as u16
};

const SESSION_FORGET_DOMAIN: &[u8] = b"brain:space-session-forget:v1";

/// One lane job of a SESSION_DELETE: forget the session's next batch of
/// active memories.
pub struct SessionForgetWrite {
    session: SessionId,
    mode: ForgetMode,
    request_id: [u8; 16],
}

/// What one job of a SESSION_DELETE forgot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionForgetBatch {
    forgotten: u16,
}

impl SessionForgetBatch {
    /// A full batch may leave more of the session's memories active.
    fn full(self) -> bool {
        self.forgotten == SESSION_FORGET_BATCH
    }
}

/// A staged session FORGET: its one-member transaction, the memories it
/// lists and the batch it answers once applied.
pub struct PendingSessionForget {
    transaction: PendingTransaction,
    memories: Vec<MemoryId>,
    hard: bool,
    answer: SessionForgetBatch,
}

impl SpaceOperations {
    /// Forget every active memory of the caller's session `request.session_id`
    /// in the caller's exact generation, as a soft FORGET or, with
    /// `request.hard`, a hard one. Answers how many memories were forgotten;
    /// `existed` is false when the session had no active memory. A hard
    /// delete in a space under legal hold is refused with a conflict before
    /// any memory is forgotten. Requires the FORGET permission.
    pub async fn delete_session(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SessionDeleteRequest,
    ) -> Result<SessionDeleteResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::FORGET, "SESSION_DELETE")?;
        let session = SessionId(request.session_id);
        if session == SessionId::DEFAULT {
            return Err(OpError::InvalidRequest(
                "the default session (session_id = 0) is non-deletable".into(),
            ));
        }
        let key = self.slot_key(&caller).await?;
        let mode = if request.hard {
            ForgetMode::Hard
        } else {
            ForgetMode::Soft
        };
        let mut memories_forgotten = 0u64;
        loop {
            let job = SessionForgetWrite {
                session,
                mode,
                request_id: request.request_id,
            };
            let batch = self.submit(key, job, JobClass::Foreground, None).await?;
            memories_forgotten += u64::from(batch.forgotten);
            if !batch.full() {
                break;
            }
        }
        Ok(SessionDeleteResponse {
            space_id: caller.space_id.into(),
            session_id: request.session_id,
            existed: memories_forgotten > 0,
            memories_forgotten,
        })
    }
}

impl SessionForgetWrite {
    /// Answer a session with no active memory, refuse a hard delete under
    /// legal hold, or yield the batch's one-member transaction.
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
        if hard {
            refuse_held_space(ctx, namespace, space)?;
        }
        let memories = ctx.records().with_scoped_snapshot(unavailable, |txn, _| {
            select_session_forget(txn, self.session, SESSION_FORGET_BATCH).map_err(unavailable)
        })?;
        if memories.is_empty() {
            return Ok(Stage::Answer(Ok(SessionForgetBatch::default())));
        }
        let answer = SessionForgetBatch {
            forgotten: u16::try_from(memories.len()).map_err(unavailable)?,
        };
        let now = now_unix_nanos()?;
        let member = SpaceTransactionOperation::forget_session(
            namespace,
            space,
            self.session,
            self.mode,
            memories.clone(),
            RequestId(Uuid::now_v7()),
            request_hash(namespace, space, &self),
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
            pending: PendingSessionForget {
                transaction: PendingTransaction::admin(transaction),
                memories,
                hard,
                answer,
            },
        })
    }
}

impl PendingSessionForget {
    /// Apply the batch at its synced LSN, then remove each forgotten memory
    /// from the keyword indexes.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<SessionForgetBatch, OpError>) {
        let (mut effect, settled) = self.transaction.finish(ctx, outcome);
        let answer = settled.and_then(|settled| match settled {
            SettledTransaction::Admin => Ok(self.answer),
            SettledTransaction::Scoped(_) | SettledTransaction::Single(_) => Err(
                OpError::Internal("session FORGET settled as a client operation".into()),
            ),
        });
        if let Effect::Applied { lexical, .. } = &mut effect {
            let space = ctx.identity().space();
            lexical.extend(
                self.memories
                    .iter()
                    .map(|&id| LexicalChange::MemoryForgotten {
                        id,
                        space,
                        hard: self.hard,
                    }),
            );
        }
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
