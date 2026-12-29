//! The checkpoint progress a metadata store holds in memory: the durable
//! point recovery resumes above, and the start times of checkpoints whose
//! `CheckpointEnd` has not arrived.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

/// The durable point and the in-flight checkpoints of one store.
///
/// The durable point is atomic so readers (snapshot durability lookups,
/// retention workers) observe it through `Arc<MetadataDb>` without a lock.
/// In-flight checkpoints map `checkpoint_id → started_at_unix_nanos` and do
/// not survive a restart: a checkpoint incomplete at a crash is ignored.
pub struct CheckpointProgress {
    durable_lsn: AtomicU64,
    pending: Mutex<HashMap<u64, u64>>,
}

impl CheckpointProgress {
    /// Progress resuming at `durable_lsn` with no checkpoint in flight.
    pub fn new(durable_lsn: u64) -> Self {
        Self {
            durable_lsn: AtomicU64::new(durable_lsn),
            pending: Mutex::new(HashMap::new()),
        }
    }

    /// The highest LSN a recorded checkpoint makes durable.
    pub fn durable_lsn(&self) -> u64 {
        self.durable_lsn.load(Ordering::Acquire)
    }

    /// Hold `started_at_unix_nanos` until checkpoint `checkpoint_id` ends.
    pub fn note_begin(&self, checkpoint_id: u64, started_at_unix_nanos: u64) {
        self.pending
            .lock()
            .insert(checkpoint_id, started_at_unix_nanos);
    }

    /// The start time held for `checkpoint_id`, released; zero when this
    /// process never saw its `CheckpointBegin`.
    pub fn take_started_at(&self, checkpoint_id: u64) -> u64 {
        self.pending.lock().remove(&checkpoint_id).unwrap_or(0)
    }

    /// Raise the durable point to `durable_lsn`. It never moves backwards.
    pub fn advance(&self, durable_lsn: u64) {
        self.durable_lsn.fetch_max(durable_lsn, Ordering::AcqRel);
    }
}

/// Reach to a store's checkpoint progress for the recovery and checkpoint
/// apply paths.
pub trait CheckpointState {
    fn checkpoints(&self) -> &CheckpointProgress;
}
