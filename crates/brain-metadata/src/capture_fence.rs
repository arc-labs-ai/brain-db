//! Excludes removal of a shard's durable files while a backup copies them.
//!
//! A backup images each store, then copies the files the images name
//! (vector segments, generation directories). A file removed between the two
//! leaves a bundle whose stores reference bytes it does not hold. A capture
//! holds this fence from before its first image until its copy ends; a
//! removal runs only under a permit, which is refused or waited for while a
//! capture holds the fence. A capture that asks for the fence waits for
//! removals already running and admits no new one.

use std::sync::Arc;

use parking_lot::{Condvar, Mutex};

/// One shard's capture fence, shared by every store of the shard.
#[derive(Debug, Default)]
pub struct CaptureFence {
    state: Mutex<FenceState>,
    changed: Condvar,
}

#[derive(Debug, Default)]
struct FenceState {
    /// Captures holding or waiting for the fence. Any nonzero count refuses
    /// new removals.
    captures: usize,
    /// Removals holding a permit.
    removals: usize,
}

impl CaptureFence {
    /// Hold the fence for one capture. Blocks until every removal already
    /// running has finished; call from a blocking-pool thread.
    #[must_use]
    pub fn hold(self: &Arc<Self>) -> CaptureHold {
        let mut state = self.state.lock();
        state.captures += 1;
        while state.removals != 0 {
            self.changed.wait(&mut state);
        }
        CaptureHold {
            fence: Arc::clone(self),
        }
    }

    /// A removal permit, or `None` while a capture holds or waits for the
    /// fence. A caller that gets `None` keeps the files and retries later.
    #[must_use]
    pub fn try_remove(self: &Arc<Self>) -> Option<RemovalPermit> {
        let mut state = self.state.lock();
        if state.captures != 0 {
            return None;
        }
        state.removals += 1;
        Some(RemovalPermit {
            fence: Arc::clone(self),
        })
    }

    /// A removal permit once no capture holds the fence. Blocks for at most
    /// the captures in progress; call from a blocking-pool thread.
    #[must_use]
    pub fn remove(self: &Arc<Self>) -> RemovalPermit {
        let mut state = self.state.lock();
        while state.captures != 0 {
            self.changed.wait(&mut state);
        }
        state.removals += 1;
        RemovalPermit {
            fence: Arc::clone(self),
        }
    }
}

/// A capture's hold on the fence; dropping it admits removals again.
#[derive(Debug)]
pub struct CaptureHold {
    fence: Arc<CaptureFence>,
}

impl Drop for CaptureHold {
    fn drop(&mut self) {
        let mut state = self.fence.state.lock();
        state.captures -= 1;
        if state.captures == 0 {
            self.fence.changed.notify_all();
        }
    }
}

/// A removal's permit; while it lives no capture starts copying.
#[derive(Debug)]
pub struct RemovalPermit {
    fence: Arc<CaptureFence>,
}

impl Drop for RemovalPermit {
    fn drop(&mut self) {
        let mut state = self.fence.state.lock();
        state.removals -= 1;
        if state.removals == 0 {
            self.fence.changed.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    // Long enough that a blocked thread has had every chance to run.
    const SETTLE: Duration = Duration::from_millis(100);
    const TIMEOUT: Duration = Duration::from_secs(10);

    #[test]
    fn a_removal_is_refused_while_a_capture_holds_the_fence_and_admitted_after() {
        let fence = Arc::new(CaptureFence::default());
        let hold = fence.hold();
        assert!(fence.try_remove().is_none());
        drop(hold);
        assert!(fence.try_remove().is_some());
    }

    #[test]
    fn a_waiting_removal_starts_only_after_the_capture_drops_its_hold() {
        let fence = Arc::new(CaptureFence::default());
        let hold = fence.hold();
        let (sent, received) = mpsc::channel();
        let waiter = {
            let fence = Arc::clone(&fence);
            thread::spawn(move || {
                let permit = fence.remove();
                sent.send(()).unwrap();
                drop(permit);
            })
        };
        assert!(received.recv_timeout(SETTLE).is_err());
        drop(hold);
        received.recv_timeout(TIMEOUT).unwrap();
        waiter.join().unwrap();
    }

    #[test]
    fn a_capture_waits_for_a_running_removal_and_refuses_new_ones_meanwhile() {
        let fence = Arc::new(CaptureFence::default());
        let permit = fence.try_remove().unwrap();
        let (sent, received) = mpsc::channel();
        let capture = {
            let fence = Arc::clone(&fence);
            thread::spawn(move || {
                let hold = fence.hold();
                sent.send(()).unwrap();
                drop(hold);
            })
        };
        // Once the capture is waiting, no new removal is admitted.
        let started = std::time::Instant::now();
        while let Some(admitted) = fence.try_remove() {
            drop(admitted);
            assert!(started.elapsed() < TIMEOUT, "the capture never asked");
            thread::sleep(Duration::from_millis(1));
        }
        assert!(received.recv_timeout(SETTLE).is_err());
        drop(permit);
        received.recv_timeout(TIMEOUT).unwrap();
        capture.join().unwrap();
        assert!(fence.try_remove().is_some());
    }
}
