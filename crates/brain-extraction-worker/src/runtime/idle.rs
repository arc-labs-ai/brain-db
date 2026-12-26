use std::time::Duration;

use tokio::sync::watch;
use tokio::time::{sleep_until, Instant};

#[derive(Clone)]
pub struct Activity(watch::Sender<State>);

#[derive(Clone, Copy)]
struct State {
    active: usize,
    idle_since: Instant,
}

impl State {
    fn deadline(self, timeout: Duration) -> Option<Instant> {
        (self.active == 0).then(|| self.idle_since + timeout)
    }
}

impl Activity {
    pub fn new() -> Self {
        Self(watch::Sender::new(State {
            active: 0,
            idle_since: Instant::now(),
        }))
    }

    pub fn begin(&self) -> BatchGuard {
        self.0.send_modify(|state| state.active += 1);
        BatchGuard {
            activity: self.clone(),
        }
    }

    pub async fn wait_until_idle(&self, timeout: Duration) {
        let mut updates = self.0.subscribe();
        loop {
            let deadline = updates.borrow_and_update().deadline(timeout);
            match deadline {
                Some(deadline) => {
                    tokio::select! {
                        biased;
                        update = updates.changed() => update.expect("activity sender is alive"),
                        () = sleep_until(deadline) => return,
                    }
                }
                None => updates.changed().await.expect("activity sender is alive"),
            }
        }
    }
}

pub struct BatchGuard {
    activity: Activity,
}

impl Drop for BatchGuard {
    fn drop(&mut self) {
        self.activity.0.send_modify(|state| {
            state.active -= 1;
            if state.active == 0 {
                state.idle_since = Instant::now();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn idle_exit_timer() {
        let activity = Activity::new();
        let idle = activity.begin();
        let timeout = Duration::from_millis(10);
        assert!(
            tokio::time::timeout(timeout, activity.wait_until_idle(timeout))
                .await
                .is_err()
        );
        drop(idle);
        assert!(
            tokio::time::timeout(timeout / 2, activity.wait_until_idle(timeout))
                .await
                .is_err()
        );
        assert!(
            tokio::time::timeout(Duration::from_secs(1), activity.wait_until_idle(timeout))
                .await
                .is_ok()
        );
    }
}
