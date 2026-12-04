//! Apply a single live override from `POST /v1/config?key=…&value=…`.

use std::sync::Arc;

use brain_http::body::ResponseBody;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;

use crate::admin::query;
use crate::admin::util::{error_response, json_response, not_implemented};
use crate::admin::AdminState;
use crate::config::LiveConfig;

use super::run_edit;

pub async fn set(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let query_str = req.uri().query().unwrap_or("");
    let Some(key) = query::config_key(query_str) else {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "missing ?key=<dotted.path>\n",
        ));
    };

    if !LiveConfig::is_live_key(key) {
        return Ok(not_implemented(
            "restart-required",
            &format!("`{key}` is fixed at boot; change it in the config file and restart"),
        ));
    }

    let Some(value) = query::config_value(query_str) else {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "missing ?value=<value>\n",
        ));
    };

    let Some(live) = state.live_config() else {
        return Ok(error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "config set unavailable: live config controller not wired\n",
        ));
    };

    let key = key.to_owned();
    let value = value.to_owned();
    let key = match run_edit(live, move |edit| {
        edit.set(&key, &value)?;
        Ok(key)
    })
    .await
    {
        Ok(key) => key,
        Err(failure) => return Ok(failure.into_response()),
    };

    let body = serde_json::json!({
        "status": "applied",
        "key": key,
        "detail": "live override. A reload or restart restores the file value",
    });
    Ok(json_response(StatusCode::OK, format!("{body}\n")))
}
