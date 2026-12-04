//! Bounded, independent worker-status collection for one shard.

use brain_workers::{MetricsSnapshot, WorkerKind};
use flume::{Receiver, Sender};
use tracing::Instrument as _;

use super::ShardError;

pub type Snapshot = Vec<(&'static str, WorkerKind, MetricsSnapshot)>;
pub type PendingRead = Box<dyn FnOnce() -> u64 + Send>;
pub type Reply = Sender<Result<Snapshot, ShardError>>;

pub struct WorkerStatus {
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

    /// Admit one collection without consuming ordinary request capacity.
    pub fn dispatch(&self, snapshot: Snapshot, hnsw_depth: u64, read: PendingRead, reply: Reply) {
        let Some(permit) = self.try_admit() else {
            let _ = reply.try_send(Err(ShardError::WorkerStatusBusy));
            return;
        };
        let work = Work::new(snapshot, hnsw_depth, read, permit);
        let span = tracing::Span::current();
        glommio::spawn_local(
            async move {
                let ready = glommio::executor()
                    .spawn_blocking(move || span.in_scope(|| work.collect()))
                    .await;
                ready.reply(reply).await;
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
        let extractor_depth = snapshot
            .iter()
            .any(|(_, kind, _)| *kind == WorkerKind::Extractor)
            .then(read);
        for (_, kind, metrics) in &mut snapshot {
            let depth = match kind {
                WorkerKind::Extractor => extractor_depth,
                WorkerKind::HnswMaintenance => Some(hnsw_depth),
                _ => None,
            };
            if let Some(depth) = depth {
                *metrics = metrics.with_pending_work(depth);
            }
        }
        Ready::new(snapshot, permit)
    }
}

struct Ready {
    snapshot: Snapshot,
    permit: Permit,
}

impl Ready {
    fn new(snapshot: Snapshot, permit: Permit) -> Self {
        Self { snapshot, permit }
    }

    async fn reply(self, reply: Reply) {
        let Self { snapshot, permit } = self;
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
