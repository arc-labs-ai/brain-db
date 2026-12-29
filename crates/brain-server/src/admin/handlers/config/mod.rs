//! Admin HTTP handlers for `config`.
//!
//! Routes:
//! - `GET /v1/config[?key=a.b.c]` reads the effective config or one subtree.
//! - `POST /v1/config/reload` applies live values from the file and reports
//!   boot-fixed changes under `requires_restart`.
//! - `POST /v1/config?key=…&value=…` applies a live override. Boot-fixed keys
//!   return 501 with instructions to restart.

use std::sync::Arc;
use std::time::Duration;

use brain_http::body::ResponseBody;
use http::{Response, StatusCode};
use tokio::sync::oneshot;
use tokio::time::{timeout_at, Instant};

use crate::admin::util::{error_response, not_implemented};
use crate::config::{LiveConfig, LiveConfigEdit, LiveConfigError};

mod get;
mod reload;
mod set;

pub use get::get;
pub use reload::reload;
pub use set::set;

const EDIT_START_TIMEOUT: Duration = Duration::from_secs(1);

enum EditFailure {
    Refused(LiveConfigError),
    NotReady,
    Failed,
}

impl EditFailure {
    fn into_response(self) -> Response<ResponseBody> {
        match self {
            Self::Refused(error) => edit_error(error),
            Self::NotReady => error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "config edit worker did not become ready in time",
            ),
            Self::Failed => error_response(StatusCode::INTERNAL_SERVER_ERROR, "config edit failed"),
        }
    }
}

/// Walk a serialized config tree by dotted path. Used by
/// `GET /v1/config?key=...` to scope the response to a subtree.
fn walk<'a>(root: &'a serde_json::Value, dotted: &str) -> Option<&'a serde_json::Value> {
    let mut cursor = root;
    for segment in dotted.split('.') {
        cursor = cursor.get(segment)?;
    }
    Some(cursor)
}

async fn run_edit<T: Send + 'static>(
    live: &Arc<LiveConfig>,
    apply: impl FnOnce(LiveConfigEdit) -> Result<T, LiveConfigError> + Send + 'static,
) -> Result<T, EditFailure> {
    let edit = live.try_edit().map_err(EditFailure::Refused)?;
    let deadline = Instant::now() + EDIT_START_TIMEOUT;
    let (ready, worker_ready) = oneshot::channel();
    let (authorize, request_authorization) = oneshot::channel();
    let worker = tokio::task::spawn_blocking(move || {
        // Hold the edit slot while queued. A ready worker edits only after
        // the waiting request authorizes it and then finishes the edit.
        ready.send(()).ok()?;
        request_authorization.blocking_recv().ok()?;
        Some(apply(edit))
    });
    let ready_in_time =
        matches!(timeout_at(deadline, worker_ready).await, Ok(Ok(()))) && Instant::now() < deadline;
    if !ready_in_time || authorize.send(()).is_err() {
        worker.abort();
        return Err(EditFailure::NotReady);
    }

    match worker.await {
        Ok(Some(result)) => result.map_err(EditFailure::Refused),
        Ok(None) | Err(_) => Err(EditFailure::Failed),
    }
}

fn edit_error(error: LiveConfigError) -> Response<ResponseBody> {
    let status = match error {
        LiveConfigError::Busy => StatusCode::CONFLICT,
        LiveConfigError::InvalidValue(_) | LiveConfigError::InvalidFile => StatusCode::BAD_REQUEST,
        LiveConfigError::LoggingUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        LiveConfigError::Serialization(_) => StatusCode::INTERNAL_SERVER_ERROR,
        LiveConfigError::RestartRequired => {
            return not_implemented("restart-required", "the setting is fixed at boot");
        }
    };
    error_response(status, &error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_failure_preserves_response_status() {
        let cases = [
            (
                EditFailure::Refused(LiveConfigError::Busy),
                StatusCode::CONFLICT,
            ),
            (
                EditFailure::Refused(LiveConfigError::InvalidValue("monitoring.logging.level")),
                StatusCode::BAD_REQUEST,
            ),
            (EditFailure::NotReady, StatusCode::SERVICE_UNAVAILABLE),
            (EditFailure::Failed, StatusCode::INTERNAL_SERVER_ERROR),
        ];
        for (failure, status) in cases {
            assert_eq!(failure.into_response().status(), status);
        }
    }

    #[test]
    fn walk_steps_segments() {
        let v: serde_json::Value = serde_json::from_str(r#"{"a":{"b":{"c":42}},"x":1}"#).unwrap();
        assert_eq!(walk(&v, "a.b.c").unwrap(), &serde_json::json!(42));
        assert_eq!(walk(&v, "x").unwrap(), &serde_json::json!(1));
        assert!(walk(&v, "missing.path").is_none());
    }
}
