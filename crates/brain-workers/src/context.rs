//! Worker runtime context — the handle
//! bag every worker reads from while a cycle is in flight.
//!
//! Shutdown is `Arc<AtomicBool>` instead of `tokio::sync::watch` — removes
//! the tokio runtime dependency and works under either Tokio (tests) or
//! Glommio (production scheduler).
//!
//! `ops` is an `Rc`: `OpsContext` is `!Send` (its `WriterHandle` is neither
//! `Send` nor `Sync`), so it never leaves the shard thread that built it, and
//! a context is only ever shared within that one thread.

use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use brain_ops::OpsContext;

/// Per-cycle handle bag. Cloned cheaply: cloning bumps reference counts.
#[derive(Clone)]
pub struct WorkerContext {
    /// Substrate handles — embedder, index, metadata, writer, txn
    /// store, subscribe bus. Workers borrow into this for everything.
    pub ops: Rc<OpsContext>,
    /// Shutdown signal. The scheduler sets `shutdown.store(true)` to
    /// signal shutdown; workers consult it between units of work and
    /// the scheduler loop consults it between cycles.
    pub shutdown: Arc<AtomicBool>,
}

impl WorkerContext {
    /// `true` iff shutdown has been requested.
    #[must_use]
    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Relaxed)
    }

    /// Wait for the scheduler to request shutdown on a Glommio executor.
    pub async fn wait_for_shutdown(&self) {
        while !self.is_shutdown() {
            glommio::timer::sleep(std::time::Duration::from_millis(25)).await;
        }
    }

    /// Interrupt a retryable wait on a Glommio executor. Shutdown is polled first.
    pub async fn until_shutdown<F: std::future::Future>(&self, work: F) -> Option<F::Output> {
        use futures_lite::FutureExt;

        async {
            self.wait_for_shutdown().await;
            None
        }
        .or(async { Some(work.await) })
        .await
    }
}
