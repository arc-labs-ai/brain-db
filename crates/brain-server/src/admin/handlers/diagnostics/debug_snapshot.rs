//! `GET /v1/diagnostics/debug-snapshot?shard=N` — partial snapshot of
//! per-shard runtime state.
//!
//! Populated:
//! - `workers` from `scheduler_snapshot()`,
//! - `pending_requests` from the shard's dispatch-queue depth
//!   (`ShardHandle::queue_depth`),
//! - `derivation_queue` from `extraction_backlog()`, and
//! - `in_memory_state_summary` from `hnsw_snapshot()` + `storage_stats()`.
//!
//! `pending_requests` and `derivation_queue` are different queues and
//! must stay apart: the first is requests waiting milliseconds for the
//! executor, the second is memories waiting minutes-to-hours to be
//! turned into graph. Summing or conflating them hides both.
//!
//! `active_tasks` and `recent_errors` are not populated; they are
//! reported in `deferred[]` — see the module doc for what each needs.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_http::body::ResponseBody;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;
use tracing::warn;

use crate::admin::handlers::diagnostics::DEFERRED_FIELDS;
use crate::admin::query;
use crate::admin::util::{error_response, json_response};
use crate::admin::AdminState;

pub async fn debug_snapshot(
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
    let captured_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let mut body = String::with_capacity(512);
    write!(
        &mut body,
        "{{\"shard\":{shard_id},\"captured_at_unix\":{captured_at},\"partial\":true,\"deferred\":["
    )
    .expect("string write");
    for (i, field) in DEFERRED_FIELDS.iter().enumerate() {
        if i > 0 {
            body.push(',');
        }
        write!(&mut body, "\"{field}\"").expect("string write");
    }
    body.push(']');

    // pending_requests: dispatch-queue depth (requests queued on the
    // shard's request channel, not yet drained by the executor).
    write!(&mut body, ",\"pending_requests\":{}", shard.queue_depth()).expect("string write");

    // derivation_queue: the durable extraction queue — memories written
    // but not yet turned into statements / entities / relations. Depth
    // outruns the extractor's drain rate by orders of magnitude under
    // sustained writes, so this is where a degrading workspace shows
    // first. A failed read emits `null`, never a zero.
    body.push_str(",\"derivation_queue\":");
    match shard.extraction_backlog().await {
        Ok(Some(backlog)) => {
            write!(
                &mut body,
                "{{\"depth\":{d},\"oldest_age_seconds\":{a}}}",
                d = backlog.depth,
                a = backlog.oldest_age_secs,
            )
            .expect("string write");
        }
        Ok(None) => {
            warn!(shard = shard_id, "extraction backlog unavailable");
            body.push_str("null");
        }
        Err(e) => {
            warn!(shard = shard_id, error = %e, "extraction_backlog failed");
            body.push_str("null");
        }
    }

    // in_memory_state_summary: HNSW node/tombstone counts + arena / WAL /
    // metadata footprint. Both reads round-trip through the executor; on
    // failure (shard disconnected mid-scrape) we emit `null` and warn,
    // rather than fail the whole snapshot.
    body.push_str(",\"in_memory_state_summary\":");
    let hnsw = shard.hnsw_snapshot().await;
    let storage = shard.storage_stats().await;
    match (hnsw, storage) {
        (Ok(h), Ok(s)) => {
            write!(
                &mut body,
                "{{\"hnsw\":{{\"node_count\":{hn},\"tombstone_count\":{ht}}},\
                 \"arena\":{{\"capacity_bytes\":{ac},\"used_bytes\":{au},\
                 \"slots_used\":{asu},\"slots_free\":{asf}}},\
                 \"wal\":{{\"size_bytes\":{ws},\"segments\":{wg}}},\
                 \"metadata\":{{\"size_bytes\":{ms}}}}}",
                hn = h.node_count,
                ht = h.tombstone_count,
                ac = s.arena_capacity_bytes,
                au = s.arena_used_bytes,
                asu = s.arena_slots_used,
                asf = s.arena_slots_free,
                ws = s.wal_size_bytes,
                wg = s.wal_segments,
                ms = s.metadata_size_bytes,
            )
            .expect("string write");
        }
        (hnsw_res, storage_res) => {
            if let Err(e) = hnsw_res {
                warn!(shard = shard_id, error = %e, "hnsw_snapshot failed");
            }
            if let Err(e) = storage_res {
                warn!(shard = shard_id, error = %e, "storage_stats failed");
            }
            body.push_str("null");
        }
    }

    body.push_str(",\"workers\":[");

    match shard.scheduler_snapshot().await {
        Ok(mut snaps) => {
            snaps.sort_by_key(|(name, _, _)| *name);
            for (i, (name, _kind, snap)) in snaps.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                write!(
                    &mut body,
                    "{{\"name\":\"{name}\",\"cycles\":{c},\"processed\":{p},\"errors\":{e},\"last_run_unix\":{lr}}}",
                    c = snap.cycles_total,
                    p = snap.processed_total,
                    e = snap.errors_total,
                    lr = snap.last_run_unix_secs,
                )
                .expect("string write");
            }
        }
        Err(e) => {
            warn!(shard = shard_id, error = %e, "scheduler_snapshot failed");
        }
    }
    body.push_str("]}\n");
    Ok(json_response(StatusCode::OK, body))
}
