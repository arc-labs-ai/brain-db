//! One offloaded job and the future that resolves to its result.

use std::future::Future;
use std::panic;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};

use brain_core::forward_panics;

use crate::pool::{Job, Shared, Submitted};

/// Where a job's result waits for its future.
pub struct Slot<R> {
    state: Mutex<SlotState<R>>,
}

enum SlotState<R> {
    Running(Option<Waker>),
    Done(std::thread::Result<R>),
    Taken,
}

impl<R> Slot<R> {
    fn new() -> Self {
        Self {
            state: Mutex::new(SlotState::Running(None)),
        }
    }

    fn finish(&self, result: std::thread::Result<R>) {
        let waker = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            match std::mem::replace(&mut *state, SlotState::Done(result)) {
                SlotState::Running(waker) => waker,
                SlotState::Done(_) | SlotState::Taken => None,
            }
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    fn poll(&self, cx: &Context<'_>) -> Poll<R> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match std::mem::replace(&mut *state, SlotState::Taken) {
            SlotState::Done(Ok(value)) => Poll::Ready(value),
            SlotState::Done(Err(payload)) => {
                drop(state);
                panic::resume_unwind(payload)
            }
            SlotState::Running(waker) => {
                let waker = match waker {
                    Some(waker) if waker.will_wake(cx.waker()) => waker,
                    _ => cx.waker().clone(),
                };
                *state = SlotState::Running(Some(waker));
                Poll::Pending
            }
            SlotState::Taken => panic!("a blocking job's result was awaited after it was taken"),
        }
    }
}

/// A job offloaded to a shard's blocking pool, resolving to what it returned.
///
/// A job that panicked re-raises its panic here.
#[must_use = "a blocking job's result is only observed by awaiting it"]
pub struct Blocking<R> {
    shared: Arc<Shared>,
    slot: Arc<Slot<R>>,
    unsent: Option<Job>,
    waiter: Option<u64>,
}

impl<R: Send + 'static> Blocking<R> {
    /// Offload `job` to `shared`, at once if its queue has room.
    pub fn start<F>(shared: Arc<Shared>, job: F) -> Self
    where
        F: FnOnce() -> R + Send + 'static,
    {
        let slot = Arc::new(Slot::new());
        let finished = Arc::clone(&slot);
        let job: Job = Box::new(move || {
            finished.finish(forward_panics(job));
        });
        let mut blocking = Self {
            shared,
            slot,
            unsent: None,
            waiter: None,
        };
        blocking.send(job, None);
        blocking
    }
}

impl<R> Blocking<R> {
    fn send(&mut self, job: Job, waker: Option<&Waker>) {
        match self.shared.submit(job, waker, &mut self.waiter) {
            Submitted::Queued => {}
            Submitted::Full(job) => self.unsent = Some(job),
        }
    }
}

impl<R> Future for Blocking<R> {
    type Output = R;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<R> {
        if let Some(job) = self.unsent.take() {
            self.send(job, Some(cx.waker()));
            if self.unsent.is_some() {
                return Poll::Pending;
            }
        }
        self.slot.poll(cx)
    }
}

impl<R> Drop for Blocking<R> {
    fn drop(&mut self) {
        if let Some(waiter) = self.waiter.take() {
            self.shared.abandon(waiter);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Pool;
    use brain_core::bounds::BlockingLanes;
    use std::panic::AssertUnwindSafe;
    use std::process::Command;
    use std::task::Wake;
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn a_blocking_panic_is_reported_once_and_re_raised_with_its_payload() {
        const CHILD_CASE: &str = "BRAIN_BLOCKING_TASK_CHILD_CASE";
        const CASE: &str = concat!(
            module_path!(),
            "::a_blocking_panic_is_reported_once_and_re_raised_with_its_payload"
        );
        const MESSAGE: &str = "blocking job payload";

        if std::env::var(CHILD_CASE).is_ok_and(|case| case == CASE) {
            struct Unpark(thread::Thread);

            impl Wake for Unpark {
                fn wake(self: Arc<Self>) {
                    self.0.unpark();
                }
            }

            brain_core::abort_on_uncontained_panics();
            let pool = Pool::new(BlockingLanes::for_machine(Some(2), 1), "blk-payload");
            let payload = panic::catch_unwind(AssertUnwindSafe(|| {
                let mut job = pool.spawn::<_, ()>(|| panic::panic_any(MESSAGE));
                let waker = Waker::from(Arc::new(Unpark(thread::current())));
                let mut cx = Context::from_waker(&waker);
                let deadline = Instant::now() + Duration::from_secs(10);
                loop {
                    if let Poll::Ready(()) = Pin::new(&mut job).poll(&mut cx) {
                        break;
                    }
                    assert!(Instant::now() < deadline, "the blocking job never finished");
                    thread::park_timeout(deadline.saturating_duration_since(Instant::now()));
                }
            }))
            .expect_err("the awaiter re-raises the job's panic");
            assert_eq!(payload.downcast_ref::<&str>(), Some(&MESSAGE));
            return;
        }

        let test = CASE.split_once("::").expect("the test has a crate path").1;
        let output = Command::new(std::env::current_exe().expect("the test binary's path"))
            .args([test, "--exact", "--nocapture", "--test-threads=1"])
            .env(CHILD_CASE, CASE)
            .output()
            .expect("the child test process starts");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{}\n{stderr}", output.status);
        assert_eq!(stderr.matches(MESSAGE).count(), 1, "{stderr}");
        assert!(stderr.contains("task.rs:"), "{stderr}");
    }
}
