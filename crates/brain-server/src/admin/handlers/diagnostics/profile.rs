//! `POST /v1/diagnostics/profile` captures userspace CPU samples on one shard.

use std::convert::Infallible;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use brain_http::body::ResponseBody;
use http::{header, HeaderValue, Request, Response, StatusCode};
use hyper::body::Incoming;
use serde::Serialize;
use tokio::sync::{oneshot, OwnedSemaphorePermit};
use tracing::warn;

use crate::admin::util::{error_response, json_response};
use crate::admin::AdminState;
use crate::shard::{CpuProfile, CpuProfileError, PendingCpuProfile, ShardHandle};

const DEFAULT_DURATION_SECS: u64 = 5;
const MAX_DURATION_SECS: u64 = 10;
const SETUP_TIMEOUT: Duration = Duration::from_secs(1);

struct ProfileQuery {
    shard: usize,
    duration_secs: u64,
}

impl ProfileQuery {
    fn parse(query: &str) -> Result<Self, &'static str> {
        let mut shard = None;
        let mut duration_secs = None;
        if !query.is_empty() {
            for parameter in query.split('&') {
                let (key, value) = parameter
                    .split_once('=')
                    .ok_or("invalid profile parameter")?;
                if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Err("profile parameters must be unsigned decimal integers");
                }
                match key {
                    "shard" if shard.is_none() => {
                        shard = Some(value.parse().map_err(|_| "invalid shard index")?);
                    }
                    "duration_secs" if duration_secs.is_none() => {
                        let duration = value.parse().map_err(|_| "invalid duration_secs")?;
                        if !(1..=MAX_DURATION_SECS).contains(&duration) {
                            return Err("duration_secs must be between 1 and 10");
                        }
                        duration_secs = Some(duration);
                    }
                    // protocol-token: admin query parameter
                    "shard" | "duration_secs" => return Err("duplicate profile parameter"),
                    _ => return Err("unknown profile parameter"),
                }
            }
        }
        Ok(Self {
            shard: shard.unwrap_or(0),
            duration_secs: duration_secs.unwrap_or(DEFAULT_DURATION_SECS),
        })
    }
}

#[derive(Serialize)]
struct ProfileReply {
    shard: usize,
    duration_secs: u64,
    #[serde(flatten)]
    profile: CpuProfile,
}

#[derive(Debug, thiserror::Error)]
enum CaptureError {
    #[error("shard did not respond to profile setup")]
    ShardTimeout(#[source] tokio::time::error::Elapsed),
    #[error("CPU profile worker did not respond to profile setup")]
    WorkerTimeout(#[source] tokio::time::error::Elapsed),
    #[error(transparent)]
    Capture(#[from] CpuProfileError),
    #[error("CPU profile worker failed: {0}")]
    Worker(#[from] tokio::task::JoinError),
    #[error("CPU profile request ended")]
    Canceled,
    #[error("CPU profile serialization failed: {0}")]
    Serialize(#[from] serde_json::Error),
}

async fn capture(
    shard: &ShardHandle,
    query: ProfileQuery,
    slot: OwnedSemaphorePermit,
    worker_slot: OwnedSemaphorePermit,
) -> Result<String, CaptureError> {
    let deadline = tokio::time::Instant::now() + SETUP_TIMEOUT;
    let pending = tokio::time::timeout_at(deadline, shard.open_cpu_profile())
        .await
        .map_err(CaptureError::ShardTimeout)??;
    let (ready, worker_ready) = oneshot::channel();
    // A queued worker holds only its reservation. The request keeps the
    // pending event and admission slot until the worker can take them.
    let (setup, worker_setup) = oneshot::channel::<(PendingCpuProfile, OwnedSemaphorePermit)>();
    let (activated, worker_activated) = oneshot::channel();
    // Dropping the request wakes the worker and closes the perf event.
    let (request_open, canceled) = mpsc::channel::<Infallible>();
    let worker = tokio::task::spawn_blocking(move || {
        let _worker_slot = worker_slot;
        ready.send(()).map_err(|_| CaptureError::Canceled)?;
        let setup = worker_setup
            .blocking_recv()
            .map_err(|_| CaptureError::Canceled)?;
        if matches!(canceled.try_recv(), Err(mpsc::TryRecvError::Disconnected)) {
            return Err(CaptureError::Canceled);
        }
        let (pending, _slot) = setup;
        let profile = pending.start()?;
        activated.send(()).map_err(|_| CaptureError::Canceled)?;
        let duration = Duration::from_secs(query.duration_secs);
        if !matches!(
            canceled.recv_timeout(duration),
            Err(mpsc::RecvTimeoutError::Timeout)
        ) {
            return Err(CaptureError::Canceled);
        }
        let body = ProfileReply {
            shard: query.shard,
            duration_secs: query.duration_secs,
            profile: profile.finish()?,
        };
        Ok(serde_json::to_string(&body)?)
    });
    match tokio::time::timeout_at(deadline, worker_ready).await {
        Ok(Ok(())) => {
            let _ = setup.send((pending, slot));
            // A closed activation channel leaves the worker's error intact.
            if let Err(error) = tokio::time::timeout_at(deadline, worker_activated).await {
                return Err(CaptureError::WorkerTimeout(error));
            }
        }
        // Join a worker that exited before it signaled readiness.
        Ok(Err(_)) => {}
        Err(error) => {
            worker.abort();
            return Err(CaptureError::WorkerTimeout(error));
        }
    }
    let result = worker.await?;
    drop(request_open);
    result
}

pub async fn profile(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let query = match ProfileQuery::parse(req.uri().query().unwrap_or_default()) {
        Ok(query) => query,
        Err(message) => return Ok(error_response(StatusCode::BAD_REQUEST, message)),
    };
    let shard_index = query.shard;
    let Some(shard) = state.shards.get(shard_index) else {
        return Ok(error_response(StatusCode::NOT_FOUND, "shard out of range"));
    };
    let Some(slot) = state.try_begin_profile() else {
        return Ok(error_response(
            StatusCode::CONFLICT,
            "a CPU profile is already in progress",
        ));
    };
    let Some(worker_slot) = state.try_reserve_profile_worker() else {
        return Ok(error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "CPU profile worker is unavailable",
        ));
    };
    let mut response = match capture(shard, query, slot, worker_slot).await {
        Ok(body) => json_response(StatusCode::OK, body),
        Err(
            CaptureError::ShardTimeout(_)
            | CaptureError::Capture(CpuProfileError::ShardUnavailable),
        ) => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "shard unavailable for CPU profiling",
        ),
        Err(CaptureError::WorkerTimeout(_)) => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "CPU profile worker did not become ready in time",
        ),
        Err(CaptureError::Capture(error)) if error.is_unavailable() => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "CPU profiling requires Linux perf event access",
        ),
        Err(error) => {
            warn!(shard = shard_index, %error, "CPU profile failed");
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "CPU profile failed")
        }
    };
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(response)
}
