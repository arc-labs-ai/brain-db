//! Every task the native listener runs on a connection's behalf.
//!
//! A connection's own task, its frame writer, its admitted requests and its
//! subscription tasks all run as members of the listener's [`ConnectionTasks`].
//! Each member holds a lease for as long as its future exists, so the set knows
//! exactly when the last one has ended — whether it finished, was aborted by
//! its owner, or was cancelled by the set.
//!
//! [`ConnectionTasks::drain`] waits for the members until a deadline and then
//! cancels the rest. A cancelled member's future is dropped at its next poll,
//! which releases everything it holds — shard handles, space stores, sockets.
//! When `drain` returns, no member is left. A member spawned after
//! cancellation is cancelled before it does any work.

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::{watch, Notify};
use tokio::task::JoinHandle;
use tokio::time::{timeout_at, Instant};

/// The tasks running on behalf of one listener's connections. Cheap to
/// clone; every clone is the same set.
#[derive(Clone)]
pub struct ConnectionTasks {
    inner: Arc<TasksInner>,
}

struct TasksInner {
    live: AtomicUsize,
    ended: Notify,
    cancel: watch::Sender<bool>,
}

/// One member's claim on the set, released when the member's future drops.
struct Lease(Arc<TasksInner>);

impl Drop for Lease {
    fn drop(&mut self) {
        if self.0.live.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.ended.notify_waiters();
        }
    }
}

/// How a drain ended: members live when it began, members cancelled at its
/// deadline, and how long it took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskDrain {
    pub live_at_stop: usize,
    pub cancelled: usize,
    pub elapsed_ms: u64,
}

impl Default for ConnectionTasks {
    fn default() -> Self {
        Self::new()
    }
}

impl ConnectionTasks {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(TasksInner {
                live: AtomicUsize::new(0),
                ended: Notify::new(),
                cancel: watch::Sender::new(false),
            }),
        }
    }

    /// Runs `task` on the Tokio runtime as a member of this set. Resolves to
    /// `None` when the set cancelled it before it finished.
    pub fn spawn<F>(&self, task: F) -> JoinHandle<Option<F::Output>>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        tokio::spawn(self.track(task))
    }

    /// `task` as a member of this set, for an owner that decides where it
    /// runs. The membership lasts until the returned future is dropped.
    pub fn track<F: Future>(&self, task: F) -> impl Future<Output = Option<F::Output>> {
        self.inner.live.fetch_add(1, Ordering::AcqRel);
        let lease = Lease(Arc::clone(&self.inner));
        let mut cancel = self.inner.cancel.subscribe();
        async move {
            let _lease = lease;
            tokio::select! {
                biased;
                _ = cancel.wait_for(|cancelled| *cancelled) => None,
                output = task => Some(output),
            }
        }
    }

    /// Members whose futures still exist.
    #[must_use]
    pub fn live(&self) -> usize {
        self.inner.live.load(Ordering::Acquire)
    }

    /// Waits for every member to end until `deadline`, then cancels the
    /// remaining members and waits for their futures to drop. Calling it
    /// again after it returned finds nothing left to wait for.
    pub async fn drain(&self, deadline: Instant) -> TaskDrain {
        let started = Instant::now();
        let live_at_stop = self.live();
        let cancelled = match timeout_at(deadline, self.ended()).await {
            Ok(()) => 0,
            Err(_elapsed) => {
                let cancelled = self.live();
                self.inner.cancel.send_replace(true);
                self.ended().await;
                cancelled
            }
        };
        TaskDrain {
            live_at_stop,
            cancelled,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        }
    }

    async fn ended(&self) {
        loop {
            let mut wake = std::pin::pin!(self.inner.ended.notified());
            wake.as_mut().enable();
            if self.live() == 0 {
                return;
            }
            wake.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::future::pending;
    use std::time::Duration;

    use super::*;

    #[tokio::test]
    async fn a_set_with_no_members_drains_at_once() {
        let tasks = ConnectionTasks::new();
        let drain = tokio::time::timeout(
            Duration::from_secs(1),
            tasks.drain(Instant::now() + Duration::from_secs(30)),
        )
        .await
        .expect("an empty set drains without waiting for its deadline");
        assert_eq!((drain.live_at_stop, drain.cancelled), (0, 0));
    }

    #[tokio::test]
    async fn drain_waits_for_a_member_that_finishes_before_the_deadline() {
        let tasks = ConnectionTasks::new();
        let (finish, finished) = tokio::sync::oneshot::channel::<()>();
        let member = tasks.spawn(async move {
            let _ = finished.await;
            7
        });
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let _ = finish.send(());
        });
        let drain = tasks.drain(Instant::now() + Duration::from_secs(30)).await;
        assert_eq!((drain.live_at_stop, drain.cancelled), (1, 0));
        assert_eq!(member.await.unwrap(), Some(7));
        assert_eq!(tasks.live(), 0);
    }

    #[tokio::test]
    async fn a_member_stuck_past_the_deadline_is_cancelled_and_releases_what_it_holds() {
        let tasks = ConnectionTasks::new();
        let held = Arc::new(());
        let member_holds = Arc::clone(&held);
        let member = tasks.spawn(async move {
            let _holds = member_holds;
            pending::<()>().await;
        });
        let started = Instant::now();
        let drain = tokio::time::timeout(
            Duration::from_secs(5),
            tasks.drain(Instant::now() + Duration::from_millis(100)),
        )
        .await
        .expect("a stuck member never holds the drain past its deadline");
        assert!(started.elapsed() >= Duration::from_millis(100));
        assert_eq!((drain.live_at_stop, drain.cancelled), (1, 1));
        assert_eq!(
            Arc::strong_count(&held),
            1,
            "the cancelled member dropped its state"
        );
        assert_eq!(member.await.unwrap(), None);
    }

    #[tokio::test]
    async fn an_aborted_member_ends_its_membership() {
        let tasks = ConnectionTasks::new();
        let mut owner = tokio::task::JoinSet::new();
        owner.spawn(tasks.track(pending::<()>()));
        assert_eq!(tasks.live(), 1);
        owner.shutdown().await;
        assert_eq!(tasks.live(), 0);
    }

    #[tokio::test]
    async fn a_second_drain_and_a_late_member_find_the_set_already_stopped() {
        let tasks = ConnectionTasks::new();
        let _stuck = tasks.spawn(pending::<()>());
        let first = tasks
            .drain(Instant::now() + Duration::from_millis(20))
            .await;
        assert_eq!(first.cancelled, 1);
        let second = tasks.drain(Instant::now() + Duration::from_secs(30)).await;
        assert_eq!((second.live_at_stop, second.cancelled), (0, 0));
        let late = tasks.spawn(pending::<()>());
        assert_eq!(
            late.await.unwrap(),
            None,
            "a member spawned after stop never runs"
        );
        assert_eq!(tasks.live(), 0);
    }
}
