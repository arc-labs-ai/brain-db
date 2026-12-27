mod connection;
mod socket;

use std::sync::Arc;

use anyhow::{Context, Result};
use tokio::task::JoinSet;
use tracing::Instrument;

use crate::batching::Scheduler;
use crate::config::Config;
use crate::runtime::{AdmissionMetrics, MemoryBudget};

use connection::connection;
use socket::Socket;

pub async fn serve(config: Config, boot_started: std::time::Instant) -> Result<()> {
    let memory_limit_mb = config.memory_limit_mb();
    let max_inflight_batches = config.max_inflight_batches();
    // A connection can retain one frame per window slot and one codec buffer.
    let window_bytes = (max_inflight_batches + 1).saturating_mul(crate::protocol::MAX_FRAME);
    let max_connections = memory_limit_mb.saturating_mul(1024 * 1024) / window_bytes;
    anyhow::ensure!(
        max_connections > 0,
        "extraction intake window exceeds worker memory"
    );
    let socket = Socket::bind(config.data_dir())?;
    let metrics = AdmissionMetrics::open(&config.data_dir().join("run/extraction-admission.bin"))
        .context("opening extraction admission metrics")?;
    let rss = MemoryBudget::new(memory_limit_mb)?.with_metrics(metrics);
    let threads = config.threads();
    let idle_timeout = config.idle_timeout();
    let scheduler = Arc::new(Scheduler::new(config, rss));
    let boot_ms = u64::try_from(boot_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    tracing::info!(
        boot_ms,
        threads,
        memory_limit_mb,
        max_connections,
        "extraction worker ready"
    );

    let idle = scheduler.wait_until_idle(idle_timeout);
    tokio::pin!(idle);
    let mut connections = JoinSet::new();
    loop {
        tokio::select! {
            biased;
            () = &mut idle => {
                tracing::info!("extraction worker idle exit");
                return Ok(());
            }
            Some(result) = connections.join_next() => {
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => tracing::debug!(%error, "extraction worker connection closed"),
                    Err(error) => tracing::warn!(%error, "extraction worker connection task failed"),
                }
            }
            stream = socket.accept(), if connections.len() < max_connections => {
                connections.spawn(
                    connection(stream?, Arc::clone(&scheduler), max_inflight_batches).in_current_span()
                );
            }
        }
    }
}
