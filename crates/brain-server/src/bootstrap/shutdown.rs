//! Graceful shutdown helpers.
//!
//! After the native listener closes, its connections drain within the Tokio
//! runtime while shards are still serving requests. After the runtime exits:
//!
//! 1. Drop every `ShardHandle` clone so each shard's
//!    `flume::Receiver<ShardRequest>` returns `Err` → the shard's
//!    `shard_main_loop` exits → in-shard drain runs (scheduler →
//!    WAL → arena msync).
//! 2. `join()` every `ShardJoiner` with a per-shard timeout so a
//!    stuck Glommio executor can't block process exit.
//!
//! Returning `ExitCode::FAILURE` on timeout surfaces the problem
//! through the process's exit status — observability friendly.

#![cfg(target_os = "linux")]

use std::process::ExitCode;
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tracing::{debug, error, info, warn};

use crate::network::connection::gate::ConnectionGate;

use crate::shard::{ShardHandle, ShardJoiner};

/// Default upper bound on the shard-drain phase. The scheduler's own
/// `SHUTDOWN_DRAIN_BUDGET` is 5s; WAL flush is ~100 µs;
/// arena msync is best-effort. 30s is comfortable for a clean exit
/// and forgiving on a heavily-loaded shard.
pub const DEFAULT_SHARD_DRAIN_BUDGET: Duration = Duration::from_secs(30);

/// Process-wide native connection drain counts and elapsed time.
pub struct ConnectionDrainReport {
    at_signal: usize,
    remaining: usize,
    elapsed_ms: u64,
}

impl ConnectionDrainReport {
    pub fn at_signal(&self) -> usize {
        self.at_signal
    }

    pub fn remaining(&self) -> usize {
        self.remaining
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.elapsed_ms
    }

    fn log(&self) {
        let Self {
            at_signal,
            remaining,
            elapsed_ms,
        } = *self;
        if remaining == 0 {
            info!(at_signal, remaining, elapsed_ms, "connections drained");
        } else {
            warn!(
                at_signal,
                remaining, elapsed_ms, "connection drain budget exhausted"
            );
        }
    }
}

/// Waits for admitted connections after the native listener stops accepting.
pub async fn drain_connections(gate: &ConnectionGate, budget: Duration) -> ConnectionDrainReport {
    let started = Instant::now();
    let at_signal = gate.live_total();
    let remaining = match tokio::time::timeout(budget, gate.drained()).await {
        Ok(()) => 0,
        Err(_) => gate.live_total(),
    };
    let report = ConnectionDrainReport {
        at_signal,
        remaining,
        elapsed_ms: started.elapsed().as_millis() as u64,
    };
    report.log();
    report
}

/// Drop every `ShardHandle` clone, then `join()` each
/// `ShardJoiner` with a per-shard timeout. The total wall-clock
/// budget is `drain_budget`; if it runs out, the remaining joiners
/// are leaked (`std::mem::forget`) and the function returns
/// `ExitCode::FAILURE`.
///
/// `shards` is the `Arc<Vec<ShardHandle>>` that
/// `Topology`/`AdminState`/the event-hub bridge tasks all share.
/// By the time this function runs, those consumers have already
/// dropped their clones (their futures completed when the runtime's
/// block_on returned). The `Arc` we hold is therefore the last
/// strong ref — dropping it closes every shard's request channel.
///
/// Caller must run this outside any async runtime (it uses
/// `std::thread::spawn` + `mpsc::recv_timeout`).
pub fn graceful_shutdown_shards(
    shards: Arc<Vec<ShardHandle>>,
    joiners: Vec<ShardJoiner>,
    drain_budget: Duration,
) -> ExitCode {
    let shard_count = joiners.len();
    debug!(
        shard_count,
        budget_secs = drain_budget.as_secs(),
        "shard drain starting",
    );

    // Step 1: close every shard's request channel.
    let outstanding = Arc::strong_count(&shards);
    drop(shards);
    if outstanding > 1 {
        // Other clones live somewhere — shard_main_loop's
        // `rx.recv_async()` won't return until those drop. The
        // per-shard timeout below catches this case.
        debug!(
            outstanding,
            "shard handle Arc had outstanding clones at drain start"
        );
    }

    // Step 2: per-shard timed join.
    let deadline = Instant::now() + drain_budget;
    let mut rc = ExitCode::SUCCESS;
    for joiner in joiners {
        let shard_id = joiner.shard_id();
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            error!(
                shard_id,
                "shard drain budget exhausted; leaking joiner thread"
            );
            rc = ExitCode::FAILURE;
            std::mem::forget(joiner); // suppress Drop's secondary WARN
            continue;
        }
        match join_with_timeout(joiner, remaining) {
            JoinOutcome::Clean => {}
            JoinOutcome::Failed(e) => {
                error!(shard_id, error = %e, "shard join failed");
                rc = ExitCode::FAILURE;
            }
            JoinOutcome::TimedOut => {
                error!(
                    shard_id,
                    timeout_ms = remaining.as_millis() as u64,
                    "shard join timed out; leaking thread"
                );
                rc = ExitCode::FAILURE;
            }
        }
    }
    rc
}

enum JoinOutcome {
    Clean,
    Failed(String),
    TimedOut,
}

fn join_with_timeout(joiner: ShardJoiner, timeout: Duration) -> JoinOutcome {
    let (tx, rx) = mpsc::sync_channel::<Result<(), String>>(1);
    std::thread::spawn(move || {
        let res = joiner.join().map_err(|e| e.to_string());
        let _ = tx.send(res);
    });
    match rx.recv_timeout(timeout) {
        Ok(Ok(())) => JoinOutcome::Clean,
        Ok(Err(e)) => JoinOutcome::Failed(e),
        Err(_) => JoinOutcome::TimedOut,
    }
}

#[cfg(test)]
mod tests {
    // Module-level tests live in `tests/shutdown.rs` because they need
    // a Tokio runtime + real shards. This module exists for the
    // `#[cfg(test)]` build to find unit-test imports.
}
