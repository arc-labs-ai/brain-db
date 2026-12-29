//! Process-wide counts of how derivation results reach a commit: every
//! derivation group commit, and every prepared result a group held back for a
//! later group.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static GROUP_COMMITS: AtomicU64 = AtomicU64::new(0);
static HELD_BACK: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Counts one derivation group commit.
pub fn group_committed() {
    GROUP_COMMITS.fetch_add(1, Relaxed);
}

/// Derivation group commits so far.
#[must_use]
pub fn group_commits() -> u64 {
    GROUP_COMMITS.load(Relaxed)
}

/// Why a prepared result waits for a later commit group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeldBack {
    /// It reads a key an earlier result of its space writes, or writes a key
    /// an earlier result reads or writes, and that result has not committed.
    Conflict,
    /// Its resolution took an order-sensitive identity path while an earlier
    /// write of its space was still uncommitted.
    Order,
    /// Its group's WAL record had no room left for it.
    RecordBytes,
}

impl HeldBack {
    pub const ALL: [Self; 3] = [Self::Conflict, Self::Order, Self::RecordBytes];

    /// The metric label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Conflict => "conflict",
            Self::Order => "order",
            Self::RecordBytes => "record_bytes",
        }
    }
}

/// Counts one prepared result held back for a later group.
pub fn held_back(cause: HeldBack) {
    HELD_BACK[cause as usize].fetch_add(1, Relaxed);
}

/// Prepared results held back for `cause` so far.
#[must_use]
pub fn held_back_results(cause: HeldBack) -> u64 {
    HELD_BACK[cause as usize].load(Relaxed)
}
