//! Session reads for exact spaces.

use brain_core::SessionId;
use brain_metadata::tables::session::SessionMetadata;
use brain_metadata::SessionCursor;
use brain_protocol::envelope::request::SessionListRequest;
use brain_protocol::envelope::response::{SessionListResponse, SessionView};
use brain_protocol::SESSION_LIST_MAX_LIMIT;

use crate::error::OpError;
use crate::handlers::list_page::{page_limit, session_cursor};

/// Read one session in the caller's exact scope by its registry key.
///
/// # Errors
/// Returns `NotFound` if the key is absent in this scope, or `Internal` if
/// the registry cannot be read.
pub fn session_get_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    session: SessionId,
) -> Result<SessionView, OpError> {
    let session_id = session.raw();
    let row =
        brain_metadata::session_get(rtxn, scope.namespace_id, scope.space_id_bytes, session_id)
            .map_err(|e| OpError::Internal(format!("session_get: {e}")))?
            .ok_or_else(|| OpError::NotFound {
                what: "session",
                detail: format!("session {session_id} does not exist"),
            })?;
    Ok(session_view(session_id, row))
}

/// One page of `scope`'s sessions newest-first from one read transaction;
/// rows of any other scope are never read.
///
/// # Errors
/// `InvalidField` naming `limit` outside `1..=SESSION_LIST_MAX_LIMIT` or
/// naming a `cursor` that is not a session list cursor; `Internal` when the
/// session registry cannot be read.
pub fn session_list_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    req: SessionListRequest,
) -> Result<SessionListResponse, OpError> {
    let limit = page_limit(req.limit, SESSION_LIST_MAX_LIMIT)?;
    let after = session_cursor(&req.cursor)?;
    let page =
        brain_metadata::session_list(rtxn, scope.namespace_id, scope.space_id_bytes, after, limit)
            .map_err(|e| OpError::Internal(format!("session_list: {e}")))?;
    let (rows, next) = page.into_parts();
    Ok(SessionListResponse {
        space_id: scope.space_id_bytes,
        sessions: rows
            .into_iter()
            .map(|entry| session_view(entry.session_id, entry.meta))
            .collect(),
        next_cursor: next.map(SessionCursor::to_wire).unwrap_or_default(),
    })
}

fn session_view(session_id: u64, row: SessionMetadata) -> SessionView {
    SessionView {
        session_id,
        created_at_unix_nanos: row.created_at_unix_nanos,
        last_active_unix_nanos: row.last_active_unix_nanos,
        title: row.title,
        memory_count: row.memory_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_metadata::tables::session::{session_key, SESSIONS_TABLE};
    use brain_metadata::RowScope;
    use redb::ReadableDatabase;

    #[test]
    fn memories_session_point_read_is_scoped() {
        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("sessions.redb")).unwrap();
        let space = [1; 16];
        let scope = RowScope::from_bytes(4, space);
        let session_id = 17;

        {
            let rtxn = db.begin_read().unwrap();
            assert!(matches!(
                session_get_in(&rtxn, scope, SessionId(session_id)),
                Err(OpError::Internal(_))
            ));
        }

        let wtxn = db.begin_write().unwrap();
        {
            let mut sessions = wtxn.open_table(SESSIONS_TABLE).unwrap();
            let key = session_key(4, space, session_id);
            let row = SessionMetadata {
                created_at_unix_nanos: 100,
                last_active_unix_nanos: 200,
                title: Some("Planning".into()),
                memory_count: 12,
            };
            sessions.insert(&key, &row).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            session_get_in(&rtxn, scope, SessionId(session_id)).unwrap(),
            SessionView {
                session_id,
                created_at_unix_nanos: 100,
                last_active_unix_nanos: 200,
                title: Some("Planning".into()),
                memory_count: 12,
            }
        );

        let mut errors = Vec::new();
        for lookup_scope in [
            RowScope::from_bytes(4, [2; 16]),
            RowScope::from_bytes(5, space),
        ] {
            let error = session_get_in(&rtxn, lookup_scope, SessionId(session_id)).unwrap_err();
            assert!(matches!(
                error,
                OpError::NotFound {
                    what: "session",
                    ..
                }
            ));
            errors.push(error.to_string());
        }

        let wtxn = db.begin_write().unwrap();
        {
            let mut sessions = wtxn.open_table(SESSIONS_TABLE).unwrap();
            sessions.remove(&session_key(4, space, session_id)).unwrap();
        }
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        let absent = session_get_in(&rtxn, scope, SessionId(session_id)).unwrap_err();
        assert!(matches!(
            absent,
            OpError::NotFound {
                what: "session",
                ..
            }
        ));
        assert!(errors.iter().all(|error| error == &absent.to_string()));
    }
}
