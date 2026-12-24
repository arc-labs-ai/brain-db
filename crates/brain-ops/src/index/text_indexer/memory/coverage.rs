use brain_index::tantivy_shard::LexicalCoverage;

use super::MemoryLexicalBatch;

pub enum Admission {
    Covered,
    Extends { already_applied: u64 },
    Gap { previous: u64 },
}

/// The durable coverage stamp plus any coverage owed by this flush.
pub struct MemoryTextCoverage {
    committed: LexicalCoverage,
    pending: Option<LexicalCoverage>,
}

impl MemoryTextCoverage {
    pub fn new(committed: LexicalCoverage) -> Self {
        Self {
            committed,
            pending: None,
        }
    }

    pub fn admit(&mut self, batch: &MemoryLexicalBatch) -> Admission {
        let already_applied = match self.pending.unwrap_or(self.committed) {
            LexicalCoverage::Complete(lsn) if batch.through <= lsn => return Admission::Covered,
            LexicalCoverage::Complete(lsn) if batch.previous <= lsn => lsn,
            LexicalCoverage::Unavailable if batch.previous == 0 => 0,
            _ => {
                return Admission::Gap {
                    previous: batch.previous,
                }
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
