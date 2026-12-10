use brain_core::RequestId;
#[cfg(target_os = "linux")]
use redb::WriteTransaction;
use redb::{ReadTransaction, ReadableTable, TableDefinition};

use super::RegistryError;
#[cfg(target_os = "linux")]
use crate::tables::session::SessionMetadata;

use crate::tables::idempotency::DEFAULT_TTL_NANOS;
type CreateValue = (u64, [u8; 32], u64, u64, u32);
const CREATES: TableDefinition<[u8; 16], CreateValue> =
    TableDefinition::new("__session_create_receipts");
#[cfg(target_os = "linux")]
const CREATE_ORDER: TableDefinition<(u64, [u8; 16]), ()> =
    TableDefinition::new("__session_create_receipt_order");

/// Original response fields for a committed SESSION_CREATE request.
pub struct SessionCreateReceipt(CreateValue);

impl SessionCreateReceipt {
    pub fn matches(&self, digest: [u8; 32]) -> bool {
        self.0 .1 == digest
    }

    pub fn original_fields(&self) -> (u64, u64, u32) {
        (self.0 .2, self.0 .3, self.0 .4)
    }
}

pub fn read_session_create_receipt(
    txn: &ReadTransaction,
    request_id: RequestId,
    now: u64,
) -> Result<Option<SessionCreateReceipt>, RegistryError> {
    let table = match txn.open_table(CREATES) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let value = table
        .get(<[u8; 16]>::from(request_id))?
        .map(|guard| guard.value())
        .filter(|value| now.saturating_sub(value.0) < DEFAULT_TTL_NANOS)
        .map(SessionCreateReceipt);
    Ok(value)
}

#[cfg(target_os = "linux")]
pub fn record_session_create(
    txn: &WriteTransaction,
    request_id: RequestId,
    digest: [u8; 32],
    at: u64,
    row: &SessionMetadata,
) -> Result<(), RegistryError> {
    let key = <[u8; 16]>::from(request_id);
    let mut table = txn.open_table(CREATES)?;
    let mut order = txn.open_table(CREATE_ORDER)?;
    let expired = order
        .first()?
        .map(|(oldest, _)| oldest.value())
        .filter(|(time, _)| at.saturating_sub(*time) >= DEFAULT_TTL_NANOS);
    if let Some(oldest) = expired {
        table.remove(oldest.1)?;
        order.remove(oldest)?;
    }
    let value = (
        at,
        digest,
        row.created_at_unix_nanos,
        row.last_active_unix_nanos,
        row.memory_count,
    );
    if let Some(previous) = table.insert(key, value)? {
        order.remove((previous.value().0, key))?;
    }
    order.insert((at, key), ())?;
    Ok(())
}

use brain_core::{SessionId, TxnId};
use brain_storage::wal::payload::SessionDeleteState;
#[cfg(target_os = "linux")]
use brain_storage::wal::payload::SpaceTransactionOperation;
use uuid::Uuid;

#[derive(Debug, thiserror::Error)]
pub enum SessionDeleteError {
    #[error(transparent)]
    Registry(#[from] RegistryError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Index(#[from] redb::Error),
    #[error("invalid session DELETE receipt")]
    InvalidReceipt,
    #[error("session still has active memories")]
    ActiveMemories,
    #[error("session disappeared before its terminal delete applied")]
    MissingSession,
}

type DeleteValue = (u64, [u8; 32], u8, [u8; 16], u64);
const DELETES: TableDefinition<[u8; 16], DeleteValue> =
    TableDefinition::new("__session_delete_receipts");
#[cfg(target_os = "linux")]
const DELETE_ORDER: TableDefinition<(u64, [u8; 16]), ()> =
    TableDefinition::new("__session_delete_receipt_order");
const INCARNATIONS: TableDefinition<u64, [u8; 16]> =
    TableDefinition::new("__session_delete_incarnations");

pub struct SessionDeleteReceipt {
    digest: [u8; 32],
    state: SessionDeleteState,
}

impl SessionDeleteReceipt {
    pub fn matches(&self, digest: [u8; 32]) -> bool {
        self.digest == digest
    }

    pub fn state(&self) -> SessionDeleteState {
        self.state
    }
}

/// The shared marker for a session currently being drained.
pub fn session_delete_incarnation(
    txn: &ReadTransaction,
    session: SessionId,
) -> Result<Option<TxnId>, RegistryError> {
    let table = match txn.open_table(INCARNATIONS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let value = table
        .get(session.raw())?
        .map(|row| TxnId(Uuid::from_bytes(row.value())));
    Ok(value)
}

pub fn read_session_delete_receipt(
    txn: &ReadTransaction,
    request: RequestId,
    now: u64,
) -> Result<Option<SessionDeleteReceipt>, SessionDeleteError> {
    let table = match txn.open_table(DELETES) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let Some((at, digest, kind, incarnation, forgotten)) =
        table.get(<[u8; 16]>::from(request))?.map(|row| row.value())
    else {
        return Ok(None);
    };
    if now.saturating_sub(at) >= DEFAULT_TTL_NANOS {
        return Ok(None);
    }
    let state = match kind {
        0 => SessionDeleteState::Absent,
        1 => SessionDeleteState::Draining {
            incarnation: TxnId(Uuid::from_bytes(incarnation)),
            forgotten,
        },
        2 => SessionDeleteState::Removed { forgotten },
        _ => return Err(SessionDeleteError::InvalidReceipt),
    };
    Ok(Some(SessionDeleteReceipt { digest, state }))
}

#[cfg(target_os = "linux")]
pub fn record_session_delete(
    txn: &WriteTransaction,
    scope: crate::RowScope,
    session: SessionId,
    member: &SpaceTransactionOperation,
    state: SessionDeleteState,
) -> Result<(), SessionDeleteError> {
    let mut incarnations = txn.open_table(INCARNATIONS)?;
    let (kind, incarnation, forgotten) = match state {
        SessionDeleteState::Absent => (0, [0; 16], 0),
        SessionDeleteState::Draining {
            incarnation,
            forgotten,
        } => {
            let incarnation = *incarnation.0.as_bytes();
            incarnations.insert(session.raw(), incarnation)?;
            (1, incarnation, forgotten)
        }
        SessionDeleteState::Removed { forgotten } => {
            if !super::remove_drained_session(txn, scope, session)? {
                return Err(SessionDeleteError::MissingSession);
            }
            incarnations.remove(session.raw())?;
            (2, [0; 16], forgotten)
        }
    };
    let at = member.created_at_unix_nanos();
    let key = <[u8; 16]>::from(member.request_id());
    let mut table = txn.open_table(DELETES)?;
    let mut order = txn.open_table(DELETE_ORDER)?;
    let expired = order
        .first()?
        .map(|(oldest, _)| oldest.value())
        .filter(|(time, _)| at.saturating_sub(*time) >= DEFAULT_TTL_NANOS);
    if let Some(oldest) = expired {
        table.remove(oldest.1)?;
        order.remove(oldest)?;
    }
    if let Some(previous) = table.insert(
        key,
        (at, member.request_hash(), kind, incarnation, forgotten),
    )? {
        order.remove((previous.value().0, key))?;
    }
    order.insert((at, key), ())?;
    Ok(())
}
