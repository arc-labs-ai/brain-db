//! `POST /v1/space-residency?op=offload|restore&namespace=<u32>&space=<uuid>&shard=<n>`
//!
//! Moves one space between Inactive and Offloaded (§8c). `offload` archives
//! an Inactive space's rows into its `archive/`; `restore` brings an
//! Offloaded space's rows back as Inactive, and the next read activates it.
//! Any other transition is refused with `409`, naming it.

use std::sync::Arc;

use brain_http::body::ResponseBody;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;
use tracing::warn;

use crate::admin::query;
use crate::admin::util::{json_response, text_response};
use crate::admin::AdminState;

fn param<'a>(query: &'a str, name: &str) -> Option<&'a str> {
    query
        .split('&')
        .find_map(|kv| kv.strip_prefix(name)?.strip_prefix('='))
        .filter(|v| !v.is_empty())
}

pub async fn handle(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let q = req.uri().query().unwrap_or("").to_owned();
    let offload = match param(&q, "op") {
        Some("offload") => true,
        Some("restore") => false,
        _ => {
            return Ok(text_response(
                StatusCode::BAD_REQUEST,
                "op must be offload or restore\n",
            ))
        }
    };
    let Some(namespace) = param(&q, "namespace").and_then(|v| v.parse::<u32>().ok()) else {
        return Ok(text_response(
            StatusCode::BAD_REQUEST,
            "namespace must be a u32 id\n",
        ));
    };
    let Some(space) = param(&q, "space").and_then(|v| uuid::Uuid::parse_str(v).ok()) else {
        return Ok(text_response(
            StatusCode::BAD_REQUEST,
            "space must be a uuid\n",
        ));
    };
    let shard_id = match query::shard_required(&q) {
        Ok(id) => id,
        Err(msg) => return Ok(text_response(StatusCode::BAD_REQUEST, &format!("{msg}\n"))),
    };
    let Some(shard) = state.shards.get(shard_id) else {
        return Ok(text_response(StatusCode::NOT_FOUND, "shard out of range\n"));
    };
    match shard
        .space_residency(
            brain_core::NamespaceId::from(namespace),
            *space.as_bytes(),
            offload,
        )
        .await
    {
        Ok(state) => Ok(json_response(
            StatusCode::OK,
            format!("{{\"space\":\"{space}\",\"activity\":\"{state:?}\",\"shard\":{shard_id}}}\n"),
        )),
        Err(e) => {
            let message = e.to_string();
            warn!(error = %message, %space, "space residency change failed");
            let status = if message.contains("refused") {
                StatusCode::CONFLICT
            } else if message.contains("unknown space") {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            Ok(text_response(status, &format!("{message}\n")))
        }
    }
}
