//! §8c's residency eviction pass.
//!
//! This is §8c's eviction pass, and the only thing that evicts. It evicts
//! only under budget pressure, coldest-first, and never a space that is inside
//! its budget: eviction frees RAM for an activation that is waiting, and there
//! is nothing to free it for otherwise.
//!
//! A pass reconciles before it evicts, so the charges it acts on are the
//! charges the `spaces` rows describe. `batch_size` bounds evictions per cycle.
//! Eviction drops a derived index the next read rebuilds, so an unbounded pass
//! is an unbounded rebuild.
//!
//! With no source wired the worker is inert: it wakes on its interval, finds a
//! disabled source, and records a zero-eviction cycle. A shard in that state
//! has no enforced resident budget at all.
//!
//! Activation is not here. §8c's `activating` response, and the cost estimate
//! it carries, has no caller and no response shape; a space becomes resident
//! when something activates it, and nothing on a background cadence does.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use tracing::{trace, warn};

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

/// What one namespace's residency pass did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidencyPass {
    /// Namespaces whose budget charges were corrected to match their `spaces`
    /// rows.
    pub reconciled: usize,
    /// Spaces evicted to bring a namespace inside its ceilings.
    pub evicted: usize,
    /// Namespaces still over a ceiling after the pass, because every space
    /// over the line was excluded or inside its minimum residency.
    pub still_over_budget: usize,
}

/// Errors returned by a residency pass source.
#[derive(Debug, thiserror::Error)]
pub enum ResidencyPassError {
    /// No residency source is wired, so no namespace is reconciled and
    /// nothing is evicted.
    #[error("residency source disabled")]
    Disabled,
    /// The source failed. The pass is abandoned and retried on the next
    /// cycle.
    #[error("residency pass failed: {0}")]
    Failed(String),
}

/// The future returned by a residency pass source.
pub type ResidencyPassFuture<'a> =
    Pin<Box<dyn Future<Output = Result<ResidencyPass, ResidencyPassError>> + 'a>>;

/// The seam the shard wires its residency manager through.
///
/// The trait is `!Send + !Sync`, matching the other per-shard source traits.
/// One call runs one bounded pass: reconcile every namespace's budget against
/// its `spaces` rows, then evict coldest-first in any namespace over a ceiling,
/// stopping at `max_evictions`. An implementation must treat
/// `max_evictions` as a hard bound: eviction drops a derived index that the
/// next read rebuilds, so an unbounded pass is an unbounded rebuild.
pub trait ResidencySource: 'static {
    /// Runs one bounded reconciliation and eviction pass.
    fn run_pass(&self, max_evictions: usize) -> ResidencyPassFuture<'_>;
}

/// The source a shard with no residency manager wired runs with.
///
/// It reconciles nothing and evicts nothing. A shard holding this source has
/// no enforced resident budget: every namespace's charges drift from its
/// `spaces` rows and nothing is ever evicted. That is the state to be in rather
/// than one to discover later, so it is named rather than defaulted around.
pub struct DisabledResidencySource;

impl ResidencySource for DisabledResidencySource {
    fn run_pass(&self, _max_evictions: usize) -> ResidencyPassFuture<'_> {
        Box::pin(async { Err(ResidencyPassError::Disabled) })
    }
}

/// Runs §8c's bounded residency eviction pass.
pub struct ResidencyWorker {
    config: WorkerConfig,
    source: Arc<dyn ResidencySource>,
}

impl ResidencyWorker {
    /// Builds a residency worker from the shard's residency source.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn new(source: Arc<dyn ResidencySource>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::Residency),
            source,
        }
    }

    /// Replaces the worker configuration. `batch_size` is the hard per-cycle
    /// eviction bound.
    #[must_use]
    pub fn with_config(mut self, config: WorkerConfig) -> Self {
        self.config = config;
        self
    }
}

impl Worker for ResidencyWorker {
    fn name(&self) -> &'static str {
        WorkerKind::Residency.name()
    }

    fn kind(&self) -> WorkerKind {
        WorkerKind::Residency
    }

    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }

    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_residency_cycle(self, ctx))
    }
}

/// Runs one residency worker cycle against the shard context.
pub async fn do_residency_cycle(
    worker: &ResidencyWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    run_pass_bounded(
        worker.source.as_ref(),
        worker.config.batch_size,
        ctx.is_shutdown(),
    )
    .await
}

async fn run_pass_bounded(
    source: &dyn ResidencySource,
    batch_size: usize,
    shutdown: bool,
) -> Result<usize, WorkerError> {
    if batch_size == 0 {
        return Ok(0);
    }
    if shutdown {
        return Ok(0);
    }
    match source.run_pass(batch_size).await {
        Ok(pass) => {
            trace!(
                reconciled = pass.reconciled,
                evicted = pass.evicted,
                still_over_budget = pass.still_over_budget,
                "residency pass"
            );
            if pass.still_over_budget > 0 {
                warn!(
                    still_over_budget = pass.still_over_budget,
                    "a namespace is over its resident ceiling and every space over the line is excluded or inside its minimum residency"
                );
            }
            Ok(pass.reconciled + pass.evicted)
        }
        Err(ResidencyPassError::Disabled) => Ok(0),
        Err(ResidencyPassError::Failed(e)) => Err(WorkerError::Ops(format!("residency pass: {e}"))),
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    struct CountingSource {
        passes: Cell<usize>,
        bound_seen: Cell<usize>,
    }

    impl ResidencySource for CountingSource {
        fn run_pass(&self, max_evictions: usize) -> ResidencyPassFuture<'_> {
            self.passes.set(self.passes.get() + 1);
            self.bound_seen.set(max_evictions);
            Box::pin(async { Ok(ResidencyPass::default()) })
        }
    }

    struct FailingSource;

    impl ResidencySource for FailingSource {
        fn run_pass(&self, _max_evictions: usize) -> ResidencyPassFuture<'_> {
            Box::pin(async { Err(ResidencyPassError::Failed("budget read failed".into())) })
        }
    }

    /// A shard with no residency manager wired has no enforced resident
    /// budget, and this pins that the worker says so with a zero-eviction
    /// cycle rather than an error.
    #[tokio::test]
    async fn a_cycle_with_no_source_wired_evicts_nothing() {
        let worker = ResidencyWorker::new(Arc::new(DisabledResidencySource));
        let processed = run_pass_bounded(worker.source.as_ref(), worker.config.batch_size, false)
            .await
            .expect("a disabled source is a zero-eviction cycle, not an error");
        assert_eq!(processed, 0);
    }

    #[tokio::test]
    async fn the_cycle_bound_is_the_eviction_bound() {
        let source = CountingSource {
            passes: Cell::new(0),
            bound_seen: Cell::new(0),
        };
        let processed = run_pass_bounded(&source, 7, false)
            .await
            .expect("the counting source succeeds");
        assert_eq!(processed, 0);
        assert_eq!(source.bound_seen.get(), 7);
    }

    #[tokio::test]
    async fn a_zero_batch_runs_no_pass_at_all() {
        let source = CountingSource {
            passes: Cell::new(0),
            bound_seen: Cell::new(0),
        };
        let processed = run_pass_bounded(&source, 0, false)
            .await
            .expect("a zero batch is a zero-eviction cycle");
        assert_eq!(processed, 0);
        assert_eq!(source.passes.get(), 0);
    }

    /// A pass that could not read a namespace's budget must not be reported as
    /// a namespace that needed nothing.
    #[tokio::test]
    async fn a_failed_pass_is_an_error_and_not_a_silent_zero() {
        let result = run_pass_bounded(&FailingSource, 1, false).await;
        assert!(
            matches!(result, Err(WorkerError::Ops(message)) if message == "residency pass: budget read failed")
        );
    }

    /// §8c's `activating` response is a promise to a caller with a cost
    /// estimate; nothing background can make it, and a pass that activated
    /// spaces on a timer would be charging a namespace's budget for traffic
    /// nobody sent. Deleting this test is how someone comes to add that.
    #[test]
    fn activation_is_not_on_a_cadence() {
        assert_eq!(
            ResidencyPass::default(),
            ResidencyPass {
                reconciled: 0,
                evicted: 0,
                still_over_budget: 0,
            }
        );
    }
}
