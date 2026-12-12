//! Bounded, independent worker-status collection for one shard.

use std::cell::Cell;
use std::rc::Rc;

use brain_workers::{MetricsSnapshot, WorkerKind};
use flume::{Receiver, Sender};
use tracing::Instrument as _;

use super::ShardError;

pub type Snapshot = Vec<(&'static str, WorkerKind, MetricsSnapshot)>;
pub type PendingRead = Box<dyn FnOnce() -> u64 + Send>;
pub type Reply = Sender<Result<Snapshot, ShardError>>;

#[derive(Clone, Copy, Default)]
struct LastDepths {
    extractor: u64,
    hnsw: u64,
}

impl LastDepths {
    fn apply(self, snapshot: &mut Snapshot) {
        for (_, kind, metrics) in snapshot {
            match kind {
                WorkerKind::Extractor => *metrics = metrics.with_pending_work(self.extractor),
                WorkerKind::HnswMaintenance => *metrics = metrics.with_pending_work(self.hnsw),
                _ => {}
            }
        }
    }
}

pub struct WorkerStatus {
    last_depths: Rc<Cell<LastDepths>>,
    available: Receiver<()>,
    returned: Sender<()>,
}

impl Default for WorkerStatus {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerStatus {
    pub fn new() -> Self {
        let (returned, available) = flume::bounded(1);
        returned
            .send(())
            .expect("new status admission has capacity");
        Self {
            last_depths: Rc::default(),
            available,
            returned,
        }
    }

    fn try_admit(&self) -> Option<Permit> {
        self.available
            .try_recv()
            .ok()
            .map(|()| Permit::new(self.returned.clone()))
    }

    /// Always return current counters with current or last-collected depths.
    /// Depths are zero while the first collection is in flight.
    pub fn dispatch(
        &self,
        mut snapshot: Snapshot,
        hnsw_depth: u64,
        read: PendingRead,
        reply: Reply,
    ) {
        let Some(permit) = self.try_admit() else {
            self.last_depths.get().apply(&mut snapshot);
            let _ = reply.try_send(Ok(snapshot));
            return;
        };
        let work = Work::new(snapshot, hnsw_depth, read, permit);
        let last_depths = Rc::clone(&self.last_depths);
        let span = tracing::Span::current();
        glommio::spawn_local(
            async move {
                let ready = glommio::executor()
                    .spawn_blocking(move || span.in_scope(|| work.collect()))
                    .await;
                ready.reply(&last_depths, reply).await;
            }
            .in_current_span(),
        )
        .detach();
    }
}

struct Permit {
    returned: Sender<()>,
}

impl Permit {
    fn new(returned: Sender<()>) -> Self {
        Self { returned }
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let _ = self.returned.try_send(());
    }
}

struct Work {
    snapshot: Snapshot,
    hnsw_depth: u64,
    read: PendingRead,
    permit: Permit,
}

impl Work {
    fn new(snapshot: Snapshot, hnsw_depth: u64, read: PendingRead, permit: Permit) -> Self {
        Self {
            snapshot,
            hnsw_depth,
            read,
            permit,
        }
    }

    fn collect(self) -> Ready {
        let Self {
            mut snapshot,
            hnsw_depth,
            read,
            permit,
        } = self;
        let extractor = snapshot
            .iter()
            .any(|(_, kind, _)| *kind == WorkerKind::Extractor)
            .then(read)
            .unwrap_or_default();
        let depths = LastDepths {
            extractor,
            hnsw: hnsw_depth,
        };
        depths.apply(&mut snapshot);
        Ready {
            snapshot,
            depths,
            permit,
        }
    }
}

struct Ready {
    snapshot: Snapshot,
    depths: LastDepths,
    permit: Permit,
}

impl Ready {
    async fn reply(self, last_depths: &Cell<LastDepths>, reply: Reply) {
        let Self {
            snapshot,
            depths,
            permit,
        } = self;
        last_depths.set(depths);
        let _ = reply.send_async(Ok(snapshot)).await;
        drop(permit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_collection_owns_admission_until_its_work_finishes() {
        let status = WorkerStatus::new();
        let permit = status.try_admit().unwrap();
        assert!(status.try_admit().is_none());
        let (release_tx, release_rx) = flume::bounded(1);
        let (entered_tx, entered_rx) = flume::bounded(1);
        let job = std::thread::spawn(move || {
            let _permit = permit;
            entered_tx.send(()).unwrap();
            release_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(status.try_admit().is_none());
        release_tx.send(()).unwrap();
        job.join().unwrap();
        assert!(status.try_admit().is_some());
    }

    #[test]
    fn collection_preserves_other_metrics_and_keeps_its_permit_with_the_result() {
        let status = WorkerStatus::new();
        let metrics = MetricsSnapshot::default().with_pending_work(7);
        let ready = Work::new(
            vec![
                ("extractor", WorkerKind::Extractor, metrics),
                ("hnsw", WorkerKind::HnswMaintenance, metrics),
                ("decay", WorkerKind::Decay, metrics),
            ],
            13,
            Box::new(|| 11),
            status.try_admit().unwrap(),
        )
        .collect();
        assert_eq!(ready.snapshot[0].2.pending_work_estimate, 11);
        assert_eq!(ready.snapshot[1].2.pending_work_estimate, 13);
        assert_eq!(ready.snapshot[2].2, metrics);
        assert!(status.try_admit().is_none());
        drop(ready);
        assert!(status.try_admit().is_some());
    }

    #[tokio::test]
    async fn busy_replies_apply_completed_depths_to_current_counters() {
        let status = WorkerStatus::new();
        let workers = |cycles_total| {
            let metrics = MetricsSnapshot {
                cycles_total,
                ..MetricsSnapshot::default()
            };
            vec![
                ("extractor", WorkerKind::Extractor, metrics),
                ("hnsw", WorkerKind::HnswMaintenance, metrics),
            ]
        };
        let busy = |cycles_total, expected_depths: [u64; 2]| {
            let (reply, receiver) = flume::bounded(1);
            status.dispatch(
                workers(cycles_total),
                97,
                Box::new(|| panic!("busy collections must not read durable depth")),
                reply,
            );
            let snapshot = receiver.try_recv().unwrap().unwrap();
            assert_eq!(snapshot.len(), expected_depths.len());
            for ((_, _, metrics), depth) in snapshot.into_iter().zip(expected_depths) {
                assert_eq!(metrics.cycles_total, cycles_total);
                assert_eq!(metrics.pending_work_estimate, depth);
            }
        };

        let ready =
            Work::new(workers(1), 13, Box::new(|| 11), status.try_admit().unwrap()).collect();
        busy(2, [0, 0]);

        let (reply, receiver) = flume::bounded(1);
        ready.reply(&status.last_depths, reply).await;
        assert!(receiver.try_recv().unwrap().is_ok());

        let permit = status.try_admit().unwrap();
        busy(3, [11, 13]);
        drop(permit);
    }

    #[test]
    fn reader_is_not_called_without_an_extractor_worker() {
        let status = WorkerStatus::new();
        let ready = Work::new(
            Vec::new(),
            0,
            Box::new(|| panic!("no extractor queue to read")),
            status.try_admit().unwrap(),
        )
        .collect();
        assert!(ready.snapshot.is_empty());
    }
}
