//! Test-only seams for the request clock, processing lag, commit timing and
//! request panics. Compiled only under the `deterministic-test-hooks`
//! feature; without it none of these exist and no call site reads them.
//!
//! The lag, commit and panic seams are driven by marker files in a shard's root
//! directory, so each test's server is steered independently. The request
//! clock is process-wide: a test that pins it owns every shard in the process
//! until it releases the pin.

/// The shard request clock: the Unix-nanosecond instant every space operation
/// of every shard in the process stamps and judges with (write and FORGET
/// timestamps, RESTORE windows, restorable-forgotten counts). Unpinned, it is
/// the system clock.
pub mod request_clock {
    use std::sync::atomic::{AtomicU64, Ordering};

    static PINNED: AtomicU64 = AtomicU64::new(0);

    /// Every later request reads `unix_nanos` until the pin moves or is
    /// released. Zero releases the pin.
    pub fn pin(unix_nanos: u64) {
        PINNED.store(unix_nanos, Ordering::SeqCst);
    }

    /// Requests read the system clock again.
    pub fn release() {
        pin(0);
    }

    /// The pinned instant, when one is pinned.
    #[must_use]
    pub fn pinned() -> Option<u64> {
        match PINNED.load(Ordering::SeqCst) {
            0 => None,
            unix_nanos => Some(unix_nanos),
        }
    }
}

/// A held processing lag: while a shard's root holds [`HOLD`], every space of
/// that shard lags at least one entry above its budget, and an ENCODE waits
/// for it to drain at most the decimal milliseconds the file names before it
/// is refused for processing lag.
pub mod processing_lag {
    use std::path::Path;
    use std::time::Duration;

    pub const HOLD: &str = "processing-lag-hold";

    /// The longest a write waits while the hold stands; `None` without one.
    /// Panics on a hold that does not name whole milliseconds.
    #[must_use]
    pub fn held(shard_root: &Path) -> Option<Duration> {
        match std::fs::read_to_string(shard_root.join(HOLD)) {
            Ok(content) => Some(Duration::from_millis(
                content
                    .trim()
                    .parse()
                    .expect("a processing lag hold names whole milliseconds"),
            )),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => panic!("read processing lag hold: {error}"),
        }
    }
}

/// A held commit: while a shard's root holds [`REQUEST`], the next
/// transaction COMMIT that claims its buffer consumes the request, records
/// [`HELD`] and stays Committing until [`RESUME`] appears (at most
/// [`LONGEST_HOLD`]). Every orphan sweep that runs while a commit is held
/// records the transactions it aborted in [`SWEPT`].
pub mod commit_hold {
    use std::path::Path;
    use std::time::{Duration, Instant};

    pub const REQUEST: &str = "commit-hold-request";
    pub const HELD: &str = "commit-held";
    pub const RESUME: &str = "commit-resume";
    pub const SWEPT: &str = "orphans-swept";
    pub const LONGEST_HOLD: Duration = Duration::from_secs(60);

    /// Blocking pool only: holds a claimed commit while a hold is requested.
    pub fn hold_if_requested(shard_root: &Path) {
        let request = shard_root.join(REQUEST);
        match std::fs::remove_file(&request) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => panic!("consume commit hold request: {error}"),
        }
        std::fs::write(shard_root.join(HELD), b"").expect("record the held commit");
        let resume = shard_root.join(RESUME);
        let until = Instant::now() + LONGEST_HOLD;
        while !resume.exists() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Records an orphan sweep that ran while a commit was held, with the
    /// number of transactions it aborted.
    pub fn record_sweep(shard_root: &Path, aborted: usize) {
        if shard_root.join(HELD).exists() {
            std::fs::write(shard_root.join(SWEPT), aborted.to_string())
                .expect("record the orphan sweep");
        }
    }
}

/// A one-shot panic scoped to a request kind and shard root.
pub mod request_panic {
    use std::path::{Path, PathBuf};

    #[derive(Clone, Copy)]
    pub enum Request {
        DispatchOp,
        RebuildHnsw,
        RebuildIndex,
        LiftQuarantine,
        PredicateReview,
        AuditQuery,
        ExtractBackfill,
        RestoreMemory,
    }

    impl Request {
        fn marker(self, shard_root: &Path) -> PathBuf {
            shard_root.join(match self {
                Self::DispatchOp => "panic-dispatch-op",
                Self::RebuildHnsw => "panic-rebuild-hnsw",
                Self::RebuildIndex => "panic-rebuild-index",
                Self::LiftQuarantine => "panic-lift-quarantine",
                Self::PredicateReview => "panic-predicate-review",
                Self::AuditQuery => "panic-audit-query",
                Self::ExtractBackfill => "panic-extract-backfill",
                Self::RestoreMemory => "panic-restore-memory",
            })
        }

        /// Arms a one-shot panic for this request kind in the given shard.
        pub fn arm(self, shard_root: &Path) -> std::io::Result<()> {
            std::fs::write(self.marker(shard_root), b"")
        }

        /// Consumes the shard marker and panics when this request kind is armed.
        pub fn panic_if_armed(self, shard_root: &Path) {
            match std::fs::remove_file(self.marker(shard_root)) {
                Ok(()) => panic!("injected shard request panic"),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => panic!("consume shard request panic marker: {error}"),
            }
        }
    }
}
