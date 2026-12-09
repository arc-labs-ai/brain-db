//! Admin HTTP handlers for derived-index rebuild.
//!
//! Routes:
//! - `POST /v1/rebuild-ann[?shard=N]` → 201 +
//!   `{"entries":N,"elapsed_ms":N,"shard":N}` — rebuilds the memory
//!   HNSW; the same work as `?index=memory_hnsw`.
//! - `POST /v1/rebuild?index=<target>[&shard=N]` → 201 +
//!   `{"index":"<target>","entries":N,"elapsed_ms":N,"shard":N}` —
//!   rebuild any derived index from authoritative redb state. Unknown
//!   `index` → 400. All targets rebuild live: the HNSW targets
//!   `memory_hnsw`, `entity_hnsw`, `hype_hnsw`, `statement_question_hnsw`,
//!   `all`, and the tantivy (lexical) targets `tantivy_memory` /
//!   `tantivy_statement`, which rebuild via the shard's quiesce → rebuild
//!   → swap dance (both lexical indexes are reconstructed to keep the
//!   reopen + retriever swap atomic).

use std::sync::Arc;

use brain_http::body::ResponseBody;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;
use tracing::warn;

use crate::admin::query;
use crate::admin::util::{error_response, json_response};
use crate::admin::AdminState;
use crate::shard::RebuildTarget;

/// `POST /v1/rebuild-ann` — rebuild the memory HNSW. Same work as
/// `POST /v1/rebuild?index=memory_hnsw`.
pub async fn handle(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let query_str = req.uri().query().unwrap_or("").to_owned();
    let shard_id = match query::shard_required(&query_str) {
        Ok(id) => id,
        Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &format!("{msg}\n"))),
    };
    let Some(shard) = state.shards.get(shard_id) else {
        return Ok(error_response(
            StatusCode::NOT_FOUND,
            "shard out of range\n",
        ));
    };
    match shard.rebuild_hnsw().await {
        Ok(report) => {
            let body = format!(
                "{{\"entries\":{e},\"elapsed_ms\":{ms},\"shard\":{shard_id}}}\n",
                e = report.entries,
                ms = report.elapsed_ms
            );
            Ok(json_response(StatusCode::CREATED, body))
        }
        Err(e) => {
            // Log the internal detail; return a generic client-safe message.
            warn!(error = %e, "rebuild-ann failed");
            Ok(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "index rebuild failed\n",
            ))
        }
    }
}

/// Parse `?index=` from a URI query string. Returns `None` when absent
/// or empty so the route can answer `400`.
fn index_param(query: &str) -> Option<&str> {
    for kv in query.split('&') {
        if let Some(rest) = kv.strip_prefix("index=") {
            if rest.is_empty() {
                return None;
            }
            return Some(rest);
        }
    }
    None
}

/// Parse the `?index=` admin query value. Returns `None` for an
/// unknown target so the route can answer `400`.
fn target_from_query(s: &str) -> Option<RebuildTarget> {
    match s {
        "memory_hnsw" | "memory" | "ann" => Some(RebuildTarget::MemoryHnsw),
        "entity_hnsw" | "entity" => Some(RebuildTarget::EntityHnsw),
        "hype_hnsw" | "hype" => Some(RebuildTarget::HypeHnsw),
        "statement_question_hnsw" | "statement_question" | "question_bridge" => {
            Some(RebuildTarget::StatementQuestionHnsw)
        }
        "all" => Some(RebuildTarget::All),
        "tantivy_memory" | "memory_text" | "lexical_memory" => Some(RebuildTarget::TantivyMemory),
        "tantivy_statement" | "statement_text" | "lexical_statement" => {
            Some(RebuildTarget::TantivyStatement)
        }
        _ => None,
    }
}

/// `POST /v1/rebuild?index=<target>[&shard=N]` — rebuild any derived
/// index from authoritative state.
pub async fn handle_index(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let query_str = req.uri().query().unwrap_or("").to_owned();
    let Some(index_raw) = index_param(&query_str) else {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "missing required ?index= parameter\n",
        ));
    };
    let Some(target) = target_from_query(index_raw) else {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "unknown index: expected one of memory_hnsw, entity_hnsw, \
             hype_hnsw, statement_question_hnsw, all, tantivy_memory, \
             tantivy_statement\n",
        ));
    };
    let shard_id = match query::shard_required(&query_str) {
        Ok(id) => id,
        Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &format!("{msg}\n"))),
    };
    let Some(shard) = state.shards.get(shard_id) else {
        return Ok(error_response(
            StatusCode::NOT_FOUND,
            "shard out of range\n",
        ));
    };
    match shard.rebuild_index(target).await {
        Ok(report) => {
            let body = format!(
                "{{\"index\":\"{idx}\",\"entries\":{e},\"elapsed_ms\":{ms},\"shard\":{shard_id}}}\n",
                idx = index_raw,
                e = report.entries,
                ms = report.elapsed_ms
            );
            Ok(json_response(StatusCode::CREATED, body))
        }
        Err(e) => {
            warn!(error = %e, index = index_raw, "rebuild failed");
            Ok(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "index rebuild failed\n",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebuild_target_from_query_parses_known_and_rejects_unknown() {
        assert_eq!(
            target_from_query("memory_hnsw"),
            Some(RebuildTarget::MemoryHnsw)
        );
        assert_eq!(
            target_from_query("entity_hnsw"),
            Some(RebuildTarget::EntityHnsw)
        );
        assert_eq!(
            target_from_query("hype_hnsw"),
            Some(RebuildTarget::HypeHnsw)
        );
        assert_eq!(
            target_from_query("statement_question_hnsw"),
            Some(RebuildTarget::StatementQuestionHnsw)
        );
        assert_eq!(target_from_query("all"), Some(RebuildTarget::All));
        assert_eq!(
            target_from_query("tantivy_memory"),
            Some(RebuildTarget::TantivyMemory)
        );
        assert_eq!(
            target_from_query("memory_text"),
            Some(RebuildTarget::TantivyMemory)
        );
        assert_eq!(
            target_from_query("tantivy_statement"),
            Some(RebuildTarget::TantivyStatement)
        );
        assert_eq!(
            target_from_query("statement_text"),
            Some(RebuildTarget::TantivyStatement)
        );
        // Bare "tantivy" is ambiguous (which lexical index?) → unknown.
        assert_eq!(target_from_query("tantivy"), None);
        assert_eq!(target_from_query(""), None);
    }
}
