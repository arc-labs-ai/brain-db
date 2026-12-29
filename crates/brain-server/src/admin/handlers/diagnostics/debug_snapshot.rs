//! Per-shard operator diagnostics. Unavailable sources are represented by null.

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use brain_http::body::ResponseBody;
use brain_workers::workers::space_consolidation::{ConsolidationFailure, ConsolidationMetrics};
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;
use serde_json::json;
use tokio::time::{timeout_at, Instant};
use tracing::warn;

use crate::admin::query;
use crate::admin::util::{error_response, json_response};
use crate::admin::AdminState;
use crate::shard::ShardError;

const COLLECTION_TIMEOUT: Duration = Duration::from_millis(250);

pub async fn debug_snapshot(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let query_str = req.uri().query().unwrap_or("");
    let shard_id = match query::shard_required(query_str) {
        Ok(id) => id,
        Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &format!("{msg}\n"))),
    };
    let Some(shard) = state.shards.get(shard_id) else {
        return Ok(error_response(
            StatusCode::NOT_FOUND,
            "shard out of range\n",
        ));
    };

    let captured_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    let deadline = Instant::now() + COLLECTION_TIMEOUT;
    let pending_requests = shard.queue_depth();
    let active_tasks = shard.active_tasks();
    let recent_errors = state.recent_errors(shard.shard_id());

    let (derivation, hnsw, storage, workers) = tokio::join!(
        collect(
            shard_id,
            "derivation_queue",
            deadline,
            shard.extraction_backlog()
        ),
        collect(shard_id, "hnsw", deadline, shard.hnsw_snapshot()),
        collect(shard_id, "storage", deadline, shard.storage_stats()),
        collect(shard_id, "workers", deadline, shard.scheduler_snapshot()),
    );

    let derivation_queue = derivation
        .flatten()
        .filter(|backlog| backlog.is_complete())
        .map(|backlog| {
            json!({
                "depth": backlog.depth,
                "oldest_age_seconds": backlog.oldest_age_secs,
            })
        });
    let in_memory_state_summary = hnsw.zip(storage).map(|(hnsw, storage)| {
        json!({
            "hnsw": {
                "node_count": hnsw.node_count,
                "tombstone_count": hnsw.tombstone_count,
            },
            "arena": {
                "capacity_bytes": storage.arena_capacity_bytes,
                "used_bytes": storage.arena_used_bytes,
                "slots_used": storage.arena_slots_used,
                "slots_free": storage.arena_slots_free,
            },
            "wal": {
                "size_bytes": storage.wal_size_bytes,
                "segments": storage.wal_segments,
            },
            "metadata": { "size_bytes": storage.metadata_size_bytes },
        })
    });
    let workers = workers.map(|mut snapshots| {
        snapshots.sort_by_key(|(name, _, _)| *name);
        snapshots
            .into_iter()
            .map(|(name, _, snapshot)| {
                json!({
                    "name": name,
                    "cycles": snapshot.cycles_total,
                    "processed": snapshot.processed_total,
                    "errors": snapshot.errors_total,
                    "last_run_unix": snapshot.last_run_unix_secs,
                })
            })
            .collect::<Vec<_>>()
    });
    let space_consolidation = consolidation_summary(shard.space_consolidation_metrics());
    let partial = derivation_queue.is_none()
        || in_memory_state_summary.is_none()
        || workers.is_none()
        || recent_errors.is_none();
    let body = json!({
        "shard": shard_id,
        "captured_at_unix": captured_at,
        "partial": partial,
        "pending_requests": pending_requests,
        "active_tasks": active_tasks,
        "derivation_queue": derivation_queue,
        "in_memory_state_summary": in_memory_state_summary,
        "workers": workers,
        "space_consolidation": space_consolidation,
        "recent_errors": recent_errors,
    });
    Ok(json_response(StatusCode::OK, format!("{body}\n")))
}

/// Failed consolidation attempts and given-up clusters by reason (reasons
/// with a zero count are left out), and the last failure.
fn consolidation_summary(metrics: &ConsolidationMetrics) -> serde_json::Value {
    let snapshot = metrics.snapshot();
    let by_reason = |count: &dyn Fn(ConsolidationFailure) -> u64| {
        ConsolidationFailure::ALL
            .into_iter()
            .filter_map(|reason| {
                let n = count(reason);
                (n > 0).then(|| (reason.as_str().to_owned(), json!(n)))
            })
            .collect::<serde_json::Map<_, _>>()
    };
    json!({
        "failures": snapshot.total_failures(),
        "failures_by_reason": by_reason(&|reason| snapshot.failures(reason)),
        "abandoned_by_reason": by_reason(&|reason| snapshot.abandoned(reason)),
        "last_failure": snapshot.last_failure().map(|(reason, at)| json!({
            "reason": reason.as_str(),
            "at_unix": at,
        })),
    })
}

async fn collect<T>(
    shard_id: usize,
    source: &'static str,
    deadline: Instant,
    read: impl Future<Output = Result<T, ShardError>>,
) -> Option<T> {
    match timeout_at(deadline, read).await {
        Ok(Ok(value)) => Some(value),
        Ok(Err(error)) => {
            warn!(shard_id, source, error = %error, "debug snapshot read failed");
            None
        }
        Err(_) => {
            warn!(shard_id, source, "debug snapshot read timed out");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consolidation_summary_reports_failures_by_reason_and_the_last_failure() {
        let metrics = ConsolidationMetrics::new();
        assert_eq!(
            consolidation_summary(&metrics),
            json!({
                "failures": 0,
                "failures_by_reason": {},
                "abandoned_by_reason": {},
                "last_failure": null,
            })
        );
        metrics.record_failure(ConsolidationFailure::Truncated, 10);
        metrics.record_failure(ConsolidationFailure::Truncated, 11);
        metrics.record_failure(ConsolidationFailure::ProviderRejected, 12);
        metrics.record_abandoned(ConsolidationFailure::ProviderRejected);
        assert_eq!(
            consolidation_summary(&metrics),
            json!({
                "failures": 3,
                "failures_by_reason": {"provider_rejected": 1, "truncated": 2},
                "abandoned_by_reason": {"provider_rejected": 1},
                "last_failure": {"reason": "provider_rejected", "at_unix": 12},
            })
        );
    }
}
