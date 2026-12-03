//! The runtime provider HTTP runs on.
//!
//! `reqwest` is hyper-based, and `tokio::time::timeout` needs a timer. Both
//! panic with "there is no reactor running, must be called from the context of
//! a Tokio 1.x runtime" unless polled inside a Tokio runtime. A provider's
//! `complete()` is awaited from the LLM extractor tier and the HyPE generator,
//! which run on a **glommio** shard executor, so there is no such runtime at
//! the call site.
//!
//! A namespace with no stored credential never reaches this far: resolution
//! answers `Missing` and the write degrades before any provider client is
//! built. The first namespace to register a key is therefore the first to
//! exercise this path, which is why it carries every extraction and HyPE
//! generation on the shard rather than a trickle.
//!
//! Multi-threaded rather than current-thread on purpose: a current-thread
//! runtime only advances inside `block_on`, and nothing here calls that, so
//! work spawned onto it from a glommio thread would never run.
//!
//! Built once and leaked for the process lifetime. Dropping a Tokio runtime
//! blocks on its workers and panics if done from async context; a client
//! dropped on a shard thread would hit exactly that.
//!
//! How wide it is belongs to the machine, not to this file —
//! `brain_core::bounds` resolves this tier's width alongside the shard
//! executors, the connection runtime and the glommio-to-tokio bridge, and
//! refuses to start a process whose tiers together exceed its cores while any
//! tier is above its floor.

use std::sync::OnceLock;
use std::time::Duration;

use tokio::task::JoinHandle;
use tokio::time::{self, Instant};

/// The process-wide runtime for provider HTTP, or `None` when it could not be
/// built. The outcome is cached for the process lifetime, failure included:
/// once this answers `None`, it answers `None` for every later call in the
/// process, which is why callers treat that as permanent rather than
/// retryable.
fn provider_runtime() -> Option<&'static tokio::runtime::Runtime> {
    static RUNTIME: OnceLock<Option<tokio::runtime::Runtime>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            // This is the width the resolved sizing table carries for this
            // tier; the runtime is built at it on the first provider call in
            // the process.
            let worker_threads = brain_core::bounds::active().provider_worker_threads;
            match tokio::runtime::Builder::new_multi_thread()
                .worker_threads(worker_threads)
                .thread_name("brain-llm-provider")
                .enable_all()
                .build()
            {
                Ok(rt) => {
                    tracing::info!(
                        target: "brain_llm::providers",
                        worker_threads,
                        "provider HTTP runtime started",
                    );
                    Some(rt)
                }
                Err(e) => {
                    tracing::error!(
                        target: "brain_llm::providers",
                        error = %e,
                        "could not build the provider runtime; LLM completions are disabled",
                    );
                    None
                }
            }
        })
        .as_ref()
}

struct ProviderTask<T>(JoinHandle<T>);

impl<T> Drop for ProviderTask<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Run `fut` on [`provider_runtime`] and await it from the caller's executor.
///
/// One deadline covers runtime scheduling, admission, retries, and body reads.
/// Expiry drops the request future on the provider runtime. Dropping the
/// caller's future cancels the task and releases its resources on that runtime.
/// Only the finished, owned response may cross back to the caller.
///
/// The caller's executor may be a glommio shard thread with no Tokio reactor.
/// `on_timeout` runs when the deadline passes, `on_unavailable` runs when
/// there is no provider runtime, and `on_join_failure` runs when the task
/// panics. A provider fault surfaces as an error and leaves the shard running.
pub(crate) async fn run_on_provider_runtime<T, E, F>(
    timeout: Duration,
    fut: F,
    on_timeout: impl FnOnce() -> E + Send + 'static,
    on_unavailable: impl FnOnce() -> E,
    on_join_failure: impl FnOnce(tokio::task::JoinError) -> E,
) -> Result<T, E>
where
    F: std::future::Future<Output = Result<T, E>> + Send + 'static,
    T: Send + 'static,
    E: Send + 'static,
{
    let deadline = Instant::now().checked_add(timeout);
    let Some(runtime) = provider_runtime() else {
        return Err(on_unavailable());
    };
    let mut task = ProviderTask(runtime.spawn(async move {
        let Some(deadline) = deadline else {
            return fut.await;
        };
        if deadline <= Instant::now() {
            return Err(on_timeout());
        }
        tokio::select! {
            biased;
            _ = time::sleep_until(deadline) => Err(on_timeout()),
            result = fut => result,
        }
    }));
    match (&mut task.0).await {
        Ok(result) => result,
        Err(e) => Err(on_join_failure(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dropping_the_caller_cancels_the_provider_task() {
        let (started, wait_for_start) = tokio::sync::oneshot::channel();
        let (held, wait_for_drop) = tokio::sync::oneshot::channel::<()>();
        let caller = tokio::spawn(run_on_provider_runtime(
            Duration::from_secs(30),
            async move {
                let _held = held;
                started.send(()).expect("caller waiting for start");
                std::future::pending::<Result<(), ()>>().await
            },
            || (),
            || (),
            |_| (),
        ));

        time::timeout(Duration::from_secs(2), wait_for_start)
            .await
            .expect("provider task starts")
            .expect("provider signaled start");
        caller.abort();
        let dropped = time::timeout(Duration::from_secs(2), wait_for_drop)
            .await
            .expect("provider resources released on cancellation");
        assert!(dropped.is_err());
    }

    #[test]
    fn the_runtime_is_built_at_the_size_the_machine_was_given() {
        // The decision and the thing built must be the same number: this is
        // what makes the sizing observable on a real machine, including inside
        // a cgroup with fewer cpus than the host.
        let Some(runtime) = provider_runtime() else {
            // Preserved behaviour: a runtime that will not build disables
            // completions rather than failing the process.
            return;
        };
        assert_eq!(
            runtime.metrics().num_workers(),
            brain_core::bounds::active().provider_worker_threads
        );
    }
}
