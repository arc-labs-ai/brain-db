//! `GET /v1/space-archive?namespace=<u32>&space=<uuid>&shard=<n>[&table=<name>|&dataset=<name>][&limit=<n>]`
//!
//! Reads an Offloaded space's archive in place (§8c: "queryable in place by
//! the operator plane"), without restoring the space. Without `dataset`,
//! each row is its table, its key in hex and its value's size (a memory row
//! also carries its decoded scope columns). With `dataset=<memories|
//! statements|entities|relations|sessions|edges>`, rows are that typed
//! dataset's columns; a `*_ciphertext` column is returned as its size only.
//! Payloads are never returned. Every read — served or refused — lands in
//! the namespace's read log (§12) under the caller's token identity.

use std::sync::Arc;

use brain_http::body::ResponseBody;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;

use crate::admin::query;
use crate::admin::util::{json_response, text_response};
use crate::admin::AdminState;

/// Rows returned when no `limit` is given.
const DEFAULT_LIMIT: usize = 100;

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
    let limit = match param(&q, "limit").map(str::parse::<usize>) {
        None => DEFAULT_LIMIT,
        Some(Ok(n)) => n,
        Some(Err(_)) => {
            return Ok(text_response(
                StatusCode::BAD_REQUEST,
                "limit must be a number\n",
            ))
        }
    };
    let shard_id = match query::shard_required(&q) {
        Ok(id) => id,
        Err(msg) => return Ok(text_response(StatusCode::BAD_REQUEST, &format!("{msg}\n"))),
    };
    let Some(shard) = state.shards.get(shard_id) else {
        return Ok(text_response(StatusCode::NOT_FOUND, "shard out of range\n"));
    };
    let table = param(&q, "table").map(str::to_owned);
    let dataset = param(&q, "dataset").map(str::to_owned);
    // Who read, for the read log: a digest of the presented admin token,
    // never the token itself.
    let token = req
        .headers()
        .get(http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or_default();
    let principal = format!("admin:{}", &blake3::hash(token.as_bytes()).to_hex()[..16]);
    match shard
        .read_archive(
            brain_core::NamespaceId::from(namespace),
            *space.as_bytes(),
            table,
            dataset,
            limit,
            principal,
        )
        .await
    {
        Ok(rows) => match serde_json::to_string(&rows) {
            Ok(body) => Ok(json_response(StatusCode::OK, body)),
            Err(e) => Ok(text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("encode: {e}\n"),
            )),
        },
        Err(e) => {
            let message = e.to_string();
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
