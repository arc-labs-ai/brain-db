//! `GET /v1/bounds` — the sizing values this process resolved at boot.
//!
//! Every field of the resolved table, as JSON: the machine facts that were
//! sensed and each bound derived from them. An operator reading this can tell
//! at a glance whether a bound responded to the box — whether an in-flight
//! bound left a thread idle, whether a batch width forked across a build edge,
//! whether a per-shard request bound was ever assigned, and whether a clamp
//! can only ever return its ceiling. None of those four defects was visible
//! anywhere before this endpoint existed.
//!
//! Derived, not configured: nothing here is settable through this surface, and
//! the one operator input it depends on (`shard.wal_batch_bytes`) is served by
//! `GET /v1/config`. A value that was clamped is reported at the figure in
//! force, so the two surfaces disagreeing is itself the answer.
//!
//! Carries no secrets, so it needs no redaction pass of its own.

use std::sync::Arc;

use brain_http::body::ResponseBody;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;

use crate::admin::util::{error_response, json_response};
use crate::admin::AdminState;

pub async fn get(
    _req: Request<Incoming>,
    _state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    match serde_json::to_string(brain_core::bounds::active()) {
        Ok(body) => Ok(json_response(StatusCode::OK, body + "\n")),
        Err(e) => {
            tracing::warn!(error = %e, "machine bounds serialize failed");
            Ok(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "bounds serialize failed\n",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    /// The endpoint serves every field of the resolved table. A sizing value
    /// the admin surface does not report is one an operator cannot tell is
    /// wrong, which is how every bound this module exists to expose survived.
    #[test]
    fn the_served_body_names_every_resolved_bound() {
        let served = serde_json::to_value(brain_core::bounds::active()).expect("bounds serialize");
        for field in [
            "cores",
            "available_memory_bytes",
            "derivation_share_bytes",
            "derivation_budget_bytes",
            "shards",
            "cores_per_shard",
            "blocking_pool_width",
            "text_writers_per_shard",
            "embed_passes_per_shard",
            "wal_batch_bytes",
            "requests_per_shard",
            "max_requests_in_flight",
            "classifier_batch",
            "llm_fanout",
            "inflight_memories",
            "provider_transports_max",
            "tenant_llm_calls",
            "tenant_llm_budget_bytes",
            "metadata_page_cache_bytes",
            "llm_page_cache_bytes",
            "text_writer_heap_bytes",
            "conn_worker_threads",
            "provider_worker_threads",
            "bridge_worker_threads",
            "runtime_threads_total",
            "blocking_threads_total",
        ] {
            assert!(
                served.get(field).is_some(),
                "{field} is resolved but not served"
            );
        }
    }
}
