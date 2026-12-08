//! Recall feedback and read-time salience for a space's memories.
//!
//! The only durable usage state is one row per memory: how often a recall
//! returned it and how often the caller reported it used, not used or wrong.
//! Feedback arrives as one `SpaceUsage` WAL record and is applied by the
//! space owner's write lane; a request is counted once, by its receipt.
//!
//! Salience is computed when a memory is read, from its kind's half-life and
//! the later of its creation and its last reported use. Nothing decays in the
//! background, so a reported use and the passage of time never overwrite each
//! other.

/// The usage row for one memory of a space.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpaceMemoryUsage {
    /// Reports that the memory was used.
    pub used: u32,
    /// Reports that the memory was returned and not used.
    pub not_used: u32,
    /// Reports that the memory was wrong. A ranking signal only: it changes
    /// no claim the memory evidences.
    pub wrong: u32,
    /// Recalls that returned the memory.
    pub recalled: u32,
    /// The latest reported use, `0` when none was reported.
    pub last_used_at_unix_nanos: u64,
    /// The latest recall that returned the memory, `0` when none did.
    pub last_recalled_at_unix_nanos: u64,
    /// The LSN of the last usage record applied to this row.
    pub applied_lsn: u64,
}

/// What produced a usage record, which decides how a repeat is recognised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageOrigin {
    /// Explicit feedback. A repeat of the request id is answered from its
    /// receipt.
    Request {
        request_id: [u8; 16],
        request_digest: [u8; 32],
    },
    /// A batch of recall hits. A row whose `applied_lsn` already covers the
    /// record is skipped.
    Implicit { batch: u64 },
}
