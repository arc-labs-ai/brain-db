//! Session reads for exact spaces.

use brain_protocol::envelope::request::SessionListRequest;
use brain_protocol::envelope::response::{SessionListResponse, SessionView};

use crate::error::OpError;
use crate::handlers::limits::SESSION_LIST_MAX_LIMIT;

/// List `scope`'s sessions newest-first from one read transaction. A limit of
/// 0 or above [`SESSION_LIST_MAX_LIMIT`] returns at most that many; rows of
/// any other scope are never read.
///
/// # Errors
/// `Internal` when the session registry cannot be read.
pub fn session_list_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    req: SessionListRequest,
) -> Result<SessionListResponse, OpError> {
    let limit = match req.limit as usize {
        0 => SESSION_LIST_MAX_LIMIT,
        limit => limit.min(SESSION_LIST_MAX_LIMIT),
    };
    let rows = brain_metadata::session_list(rtxn, scope.namespace_id, scope.space_id_bytes, limit)
        .map_err(|e| OpError::Internal(format!("session_list: {e}")))?;
    Ok(session_list_response(scope.space_id_bytes, rows))
}

fn session_list_response(
    space_id: [u8; 16],
    rows: Vec<brain_metadata::SessionListEntry>,
) -> SessionListResponse {
    SessionListResponse {
        space_id,
        sessions: rows
            .into_iter()
            .map(|e| SessionView {
                session_id: e.session_id,
                created_at_unix_nanos: e.meta.created_at_unix_nanos,
                last_active_unix_nanos: e.meta.last_active_unix_nanos,
                title: e.meta.title,
                memory_count: e.meta.memory_count,
            })
            .collect(),
    }
}
