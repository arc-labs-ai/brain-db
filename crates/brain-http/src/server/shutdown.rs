//! Graceful shutdown wiring.
//!
//! [`ShutdownSignal`] is observed by the accept loop and by long-
//! running handlers. It wraps [`tokio::sync::Notify`] so multiple
//! awaiters are notified at once and later waiters observe shutdown.
//!
//! The signal only stops the accept loop. Draining in-flight
//! connections is [`crate::server::accept::run`]'s own
//! [`tokio::task::JoinSet`]; nothing here tracks connections.
//!
//! Callers obtain a `(handle, signal)` pair from [`channel`]. The
//! handle triggers shutdown; the signal is cloned into the accept
//! loop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tokio::sync::Notify;

/// Create a paired shutdown handle and signal. Drop the handle to
/// cancel the shutdown (it's never triggered); call
/// [`ShutdownHandle::shutdown`] to fire it.
#[must_use]
pub fn channel() -> (ShutdownHandle, ShutdownSignal) {
    let state = Arc::new(ShutdownState::default());
    (
        ShutdownHandle {
            state: Arc::clone(&state),
        },
        ShutdownSignal { state },
    )
}

#[derive(Default)]
struct ShutdownState {
    fired: AtomicBool,
    notify: Notify,
}

/// Trigger graceful shutdown. Constructed by [`channel`]; passed to
/// whoever owns the lifecycle (typically `main` or a test).
pub struct ShutdownHandle {
    state: Arc<ShutdownState>,
}

impl ShutdownHandle {
    /// Signal the accept loop to stop and queued connections to drain.
    pub fn shutdown(self) {
        self.state.fired.store(true, Ordering::Release);
        self.state.notify.notify_waiters();
    }
}

/// Awaitable shutdown signal. Cloned into the accept loop and into
/// any handler that wants to react to shutdown (e.g. an SSE stream
/// closing its event sender). Cheap to clone.
#[derive(Clone)]
pub struct ShutdownSignal {
    state: Arc<ShutdownState>,
}

impl ShutdownSignal {
    /// Returns once `ShutdownHandle::shutdown()` is called, including
    /// when shutdown precedes the wait.
    ///
    /// Cancel-safe — drops cleanly if the surrounding future is
    /// aborted.
    pub async fn wait(&self) {
        let notified = self.state.notify.notified();
        tokio::pin!(notified);
        if !notified.as_mut().enable() && !self.state.fired.load(Ordering::Acquire) {
            notified.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Waker};
    use std::time::Duration;

    #[test]
    fn shutdown_before_first_wait_is_ready() {
        let (handle, signal) = channel();
        handle.shutdown();
        let mut cx = Context::from_waker(Waker::noop());
        assert!(pin!(signal.wait()).poll(&mut cx).is_ready());
    }

    #[test]
    fn shutdown_between_waits_is_ready() {
        let (handle, signal) = channel();
        let mut cx = Context::from_waker(Waker::noop());
        assert!(pin!(signal.wait()).poll(&mut cx).is_pending());
        handle.shutdown();
        assert!(pin!(signal.wait()).poll(&mut cx).is_ready());
    }

    #[tokio::test]
    async fn signal_fires_on_handle_shutdown() {
        let (handle, signal) = channel();
        let s = signal.clone();
        let waiter = tokio::spawn(async move { s.wait().await });
        // Give the waiter a chance to register.
        tokio::time::sleep(Duration::from_millis(10)).await;
        handle.shutdown();
        tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("did not timeout")
            .expect("waiter did not panic");
    }

    #[tokio::test]
    async fn multiple_signals_all_fire() {
        let (handle, signal) = channel();
        let a = signal.clone();
        let b = signal.clone();
        let c = signal;
        let wa = tokio::spawn(async move { a.wait().await });
        let wb = tokio::spawn(async move { b.wait().await });
        let wc = tokio::spawn(async move { c.wait().await });
        tokio::time::sleep(Duration::from_millis(10)).await;
        handle.shutdown();
        let joined = async {
            wa.await.expect("a");
            wb.await.expect("b");
            wc.await.expect("c");
        };
        tokio::time::timeout(Duration::from_secs(1), joined)
            .await
            .expect("all signaled in time");
    }
}
