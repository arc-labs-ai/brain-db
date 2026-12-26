//! Temporal coordinates evaluated against a pinned storage transaction.

use brain_core::nodes::relation::ValidityInterval;

/// An effective transaction instant with its durable order within a write stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RecordStamp {
    recorded_at: u64,
    wal_position: u64,
    ordinal: u32,
}

impl RecordStamp {
    #[must_use]
    pub const fn new(recorded_at: u64, wal_position: u64, ordinal: u32) -> Self {
        Self {
            recorded_at,
            wal_position,
            ordinal,
        }
    }

    #[must_use]
    pub const fn recorded_at(self) -> u64 {
        self.recorded_at
    }

    /// Only a later WAL position can advance the clock. Its effective instant
    /// cannot precede the previous instant even if the observed clock regressed.
    #[must_use]
    pub fn followed_by(self, next: Self) -> Option<Self> {
        if (next.wal_position, next.ordinal) <= (self.wal_position, self.ordinal) {
            return None;
        }
        Some(Self::new(
            next.recorded_at.max(self.recorded_at),
            next.wal_position,
            next.ordinal,
        ))
    }
}

/// The transaction and valid intervals of one stored row image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VersionWindow {
    recorded: ValidityInterval,
    valid: ValidityInterval,
}

impl VersionWindow {
    /// Both intervals include their start and exclude their end.
    #[must_use]
    pub fn new(written_at: u64, recorded_until: Option<u64>, valid: ValidityInterval) -> Self {
        Self {
            recorded: ValidityInterval::stored(Some(written_at), recorded_until),
            valid,
        }
    }
}

/// Selects a recorded image, optionally requiring it to hold at a valid instant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    recorded_at: u64,
    valid_at: Option<u64>,
}

impl Snapshot {
    #[must_use]
    pub const fn at(recorded_at: u64, valid_at: u64) -> Self {
        Self {
            recorded_at,
            valid_at: Some(valid_at),
        }
    }

    /// A record-only read can retrieve a claim outside its business validity.
    #[must_use]
    pub const fn recorded_at(recorded_at: u64) -> Self {
        Self {
            recorded_at,
            valid_at: None,
        }
    }

    #[must_use]
    pub fn sees(self, version: VersionWindow) -> bool {
        version.recorded.holds_at(self.recorded_at)
            && self.valid_at.is_none_or(|at| version.valid.holds_at(at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_requires_both_time_coordinates() {
        let original = VersionWindow::new(2, Some(5), ValidityInterval::open_from(Some(7)));
        let corrected =
            VersionWindow::new(5, None, ValidityInterval::new(Some(7), Some(9)).unwrap());
        for recorded_at in 0..=6 {
            for valid_at in 0..=10 {
                let snapshot = Snapshot::at(recorded_at, valid_at);
                assert_eq!(
                    snapshot.sees(original),
                    (2..5).contains(&recorded_at) && valid_at >= 7,
                    "original at record {recorded_at}, valid {valid_at}"
                );
                assert_eq!(
                    snapshot.sees(corrected),
                    recorded_at >= 5 && (7..9).contains(&valid_at),
                    "corrected at record {recorded_at}, valid {valid_at}"
                );
            }
        }
        assert!(Snapshot::recorded_at(5).sees(corrected));
        assert!(!Snapshot::recorded_at(5).sees(original));
    }
}
