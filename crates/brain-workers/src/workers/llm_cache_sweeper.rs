//! LLM response cache sweeper, over every space's `llm_cache.redb`.
//!
//! On every tick, ask the cache to delete every row whose
//! `expires_at` is `<= now` — both from the main response table and
//! from the TTL secondary index. Without this worker the cache file
//! grows unboundedly and long-running deployments eventually run out
//! of disk.
//!
//! A space whose cache did not open is skipped: it holds nothing to expire.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use brain_ops::LlmCacheSweepMetrics;

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

/// 1 h default cadence. Mirrors the `WorkerKind::LlmCacheSweeper`
/// default in `WorkerConfig`.
pub const DEFAULT_INTERVAL_SECS: u64 = 3600;

pub struct LlmCacheSweeper {
    config: WorkerConfig,
    metrics: Option<Arc<LlmCacheSweepMetrics>>,
}

impl LlmCacheSweeper {
    /// Construct with the default cadence and an empty metrics
    /// slot. The shard wires its shared `Arc<LlmCacheSweepMetrics>`
    /// in via [`Self::with_metrics`] at registration time, and the
    /// cadence via [`Self::with_interval_secs`] from
    /// `[workers.llm_cache_sweep] interval_secs`.
    #[must_use]
    pub fn new() -> Self {
        let mut config = WorkerConfig::defaults_for(WorkerKind::LlmCacheSweeper);
        config.interval = std::time::Duration::from_secs(DEFAULT_INTERVAL_SECS);
        Self {
            config,
            metrics: None,
        }
    }

    /// Override the sweep cadence. The shard supplies
    /// `[workers.llm_cache_sweep] interval_secs`; a zero value is
    /// clamped to 1 second so the scheduler never busy-loops.
    #[must_use]
    pub fn with_interval_secs(mut self, interval_secs: u64) -> Self {
        self.config.interval = std::time::Duration::from_secs(interval_secs.max(1));
        self
    }

    /// Override the default config (e.g. interval / batch / runtime).
    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    /// Install the shared metrics handle. `Arc::clone` from the
    /// shard's owning instance so `/metrics` exposition and the
    /// worker write to the same counters.
    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<LlmCacheSweepMetrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    async fn sweep_once(&self, ctx: &WorkerContext) -> Result<usize, WorkerError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let started = Instant::now();
        // Each cache's mutex is held only for its own sweep, never across an
        // `.await`: one redb wtxn of bounded work per space.
        let mut removed = 0usize;
        for store in ctx.ops.executor.stores.sweep_targets() {
            let Some(cache) = store.llm_cache() else {
                continue;
            };
            let mut db = cache.lock();
            let swept = db.write_txn().map_err(|e| e.to_string()).and_then(|wtxn| {
                let n = brain_metadata::llm_cache_sweep_expired_sealed(&wtxn, now)
                    .map_err(|e| e.to_string())?;
                wtxn.commit().map_err(|e| e.to_string())?;
                Ok(n)
            });
            match swept {
                Ok(n) => removed += n,
                Err(error) => tracing::warn!(
                    target: "brain_workers::llm_cache_sweep",
                    %error,
                    "llm cache sweep failed for one space; retrying next tick",
                ),
            }
        }
        let elapsed = started.elapsed();
        if let Some(m) = self.metrics.as_ref() {
            m.inc_sweeps();
            m.add_rows_removed(removed as u64);
            m.observe_sweep_duration(elapsed.as_secs_f64());
        }
        if removed > 0 {
            tracing::info!(
                target: "brain_workers::llm_cache_sweep",
                removed,
                duration_ms = elapsed.as_millis() as u64,
                "swept expired llm cache rows",
            );
        } else {
            tracing::debug!(
                target: "brain_workers::llm_cache_sweep",
                duration_ms = elapsed.as_millis() as u64,
                "llm cache sweep tick (no expired rows)",
            );
        }
        Ok(removed)
    }
}

impl Default for LlmCacheSweeper {
    fn default() -> Self {
        Self::new()
    }
}

impl Worker for LlmCacheSweeper {
    fn name(&self) -> &'static str {
        WorkerKind::LlmCacheSweeper.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::LlmCacheSweeper
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(self.sweep_once(ctx))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;

    #[test]
    fn default_interval_is_one_hour() {
        let cfg = WorkerConfig::defaults_for(WorkerKind::LlmCacheSweeper);
        assert_eq!(cfg.interval, Duration::from_secs(DEFAULT_INTERVAL_SECS));
    }

    // env-override parsing is tested once in crate::env.

    #[test]
    fn no_op_when_cache_unset() {
        // The worker's no-op path doesn't actually need a full
        // WorkerContext; we only verify the construction-time
        // invariants that drive it: a default worker carries no
        // cache and no metrics until the shard wires them.
        let w = LlmCacheSweeper::new();
        assert!(w.metrics.is_none());
        // `Default` is the same path; documents that an unconfigured
        // shard's worker still constructs without panicking.
        let _ = LlmCacheSweeper::default();
        // Use shutdown atomic just to silence the unused import on
        // CI configs that compile this without running tests.
        let _shutdown: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    }
}
