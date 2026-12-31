//! The position of a record the WAL has appended and synced.

use crate::wal::record::Lsn;

/// The position of a record the WAL has appended and synced.
///
/// An operation logged ahead of its effect applies at one of these, never at
/// a bare [`Lsn`], which names a position whether or not a record is durable
/// there. Only the WAL produces one: for a live record once the sync covering
/// it has completed, and for a replayed record as the log is read back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DurableLsn(Lsn);

impl DurableLsn {
    /// The position.
    #[must_use]
    pub const fn lsn(self) -> Lsn {
        self.0
    }
}

#[cfg(any(test, feature = "test-support"))]
impl DurableLsn {
    /// A position a fixture stands in for the WAL at.
    #[must_use]
    pub const fn fixture(lsn: Lsn) -> Self {
        Self(lsn)
    }
}

/// The receipt for `lsn`, once the WAL holds the record there durably.
pub fn durable(lsn: Lsn) -> DurableLsn {
    DurableLsn(lsn)
}
