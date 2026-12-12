//! Apply live settings from the config file and report boot-fixed key changes.

use std::sync::Arc;

use brain_http::body::ResponseBody;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;

use crate::admin::util::{error_response, json_response};
use crate::admin::AdminState;

use super::run_edit;

pub async fn reload(
    _req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let Some(live) = state.live_config() else {
        return Ok(error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "config reload unavailable: server started without a live config file path\n",
        ));
    };

    let boot = state.config.clone();
    let report = match run_edit(live, move |edit| edit.reload(&boot)).await {
        Ok(report) => report,
        Err(failure) => return Ok(failure.into_response()),
    };
    let body = serde_json::json!({
        "status": if report.is_unchanged() { "unchanged" } else { "reloaded" },
        "reloaded": report.reloaded(),
        "requires_restart": report.requires_restart(),
        "detail": "Live changes are applied immediately. Boot-fixed changes require a restart",
    });
    Ok(json_response(StatusCode::OK, format!("{body}\n")))
}
