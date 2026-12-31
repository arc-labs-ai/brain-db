use brain_index::tantivy_shard::LexicalCoverage;

use super::MemoryLexicalBatch;

/// Batch admission outcome, with gaps logged at DEBUG for first replay or WARN for faults.
pub enum Admission {
    Covered,
    Extends {
        already_applied: u64,
    },
    /// The batch starts past the coverage in effect: `previous` is the LSN it
    /// expected to follow, and `base` decides whether the gap is a fault.
    Gap {
        previous: u64,
        base: CoverageBase,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Coverage in effect for admission, with gaps logged at DEBUG for first replay or WARN for faults.
pub enum CoverageBase {
    /// Neither the index nor this flush has established coverage, so gaps log at DEBUG.
    Uncommitted,
    /// A commit or this flush supplied the coverage state, so gaps log at WARN.
    Committed(LexicalCoverage),
}

impl CoverageBase {
    /// Logs the gap at `previous`, the LSN the batch expected to follow, at DEBUG
    /// for first replay or WARN with the effective coverage LSN when available.
    pub fn log_gap(self, previous: u64, batch: &MemoryLexicalBatch) {
        match self {
            Self::Uncommitted => tracing::debug!(
                target: "brain_ops::text_indexer",
                space = %batch.space,
                previous_wal_lsn = previous,
                through_wal_lsn = batch.through,
                "memory text index establishes its replay base",
            ),
            Self::Committed(coverage) => {
                let covered_wal_lsn = match coverage {
                    LexicalCoverage::Complete(lsn) => Some(lsn),
                    LexicalCoverage::Unavailable => None,
                };
                tracing::warn!(
                    target: "brain_ops::text_indexer",
                    space = %batch.space,
                    previous_wal_lsn = previous,
                    through_wal_lsn = batch.through,
                    covered_wal_lsn,
                    "memory text coverage gap requires a rebuild",
                );
            }
        }
    }
}

/// The durable coverage base plus any coverage owed by this flush.
pub struct MemoryTextCoverage {
    base: CoverageBase,
    pending: Option<LexicalCoverage>,
}

impl MemoryTextCoverage {
    pub fn new(committed: Option<LexicalCoverage>) -> Self {
        Self {
            base: committed.map_or(CoverageBase::Uncommitted, CoverageBase::Committed),
            pending: None,
        }
    }

    pub fn admit(&mut self, batch: &MemoryLexicalBatch) -> Admission {
        let base = self.pending.map_or(self.base, CoverageBase::Committed);
        let already_applied = match base {
            CoverageBase::Committed(LexicalCoverage::Complete(lsn)) if batch.through <= lsn => {
                return Admission::Covered;
            }
            CoverageBase::Committed(LexicalCoverage::Complete(lsn)) if batch.previous <= lsn => lsn,
            CoverageBase::Uncommitted | CoverageBase::Committed(LexicalCoverage::Unavailable)
                if batch.previous == 0 =>
            {
                0
            }
            _ => {
                return Admission::Gap {
                    previous: batch.previous,
                    base,
                };
            }
        };
        self.pending = Some(LexicalCoverage::Complete(batch.through));
        Admission::Extends { already_applied }
    }

    pub fn unstamped(&mut self) {
        self.pending = Some(LexicalCoverage::Unavailable);
    }

    pub fn failed(&mut self) {
        self.pending = Some(LexicalCoverage::Unavailable);
    }

    pub fn owed(&self) -> Option<LexicalCoverage> {
        self.pending
    }
}

#[cfg(test)]
mod tests;
