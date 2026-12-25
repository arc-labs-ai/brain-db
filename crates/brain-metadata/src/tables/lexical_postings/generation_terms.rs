use std::collections::BTreeMap;

use brain_core::MemoryId;
use brain_storage::wal::Lsn;
use redb::{
    MultimapTable, MultimapTableDefinition, ReadTransaction, ReadableTable, Table, TableDefinition,
    TableError, WriteTransaction,
};

use super::TermDigest;

type MemoryKey = [u8; 16];
type TermKey = [u8; 32];
type PointKey = (MemoryKey, TermKey);
type PointValue = (bool, u32);

const POINTS: TableDefinition<PointKey, PointValue> =
    TableDefinition::new("lexical_generation_term_counts");
const FORWARD: MultimapTableDefinition<MemoryKey, TermKey> =
    MultimapTableDefinition::new("lexical_generation_term_forward");
const INVERTED: MultimapTableDefinition<TermKey, MemoryKey> =
    MultimapTableDefinition::new("lexical_generation_term_inverted");
const FREQUENCIES: TableDefinition<TermKey, u64> =
    TableDefinition::new("lexical_generation_term_document_frequencies");
const FRONTIER: TableDefinition<(), u64> = TableDefinition::new("lexical_generation_term_frontier");

/// One memory's net change for an analyzed term over a records commit.
#[derive(Clone, Copy, Debug)]
pub struct GenerationTermDelta {
    base_membership: Option<bool>,
    facts: i64,
}

impl GenerationTermDelta {
    /// `Some` sets the base membership, while `None` keeps it. `facts` is
    /// the signed change in the number of live facts contributing the term.
    pub const fn new(base_membership: Option<bool>, facts: i64) -> Self {
        Self {
            base_membership,
            facts,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenerationTermApply {
    Applied,
    AlreadyCovered,
}

#[derive(Debug, thiserror::Error)]
pub enum GenerationTermError {
    #[error("lexical generation fact count overflow")]
    FactCountOverflow,
    #[error("lexical generation fact count underflow")]
    FactCountUnderflow,
    #[error("lexical generation document frequency overflow")]
    DocumentFrequencyOverflow,
    #[error("lexical generation document frequency underflow")]
    DocumentFrequencyUnderflow,
    #[error("lexical generation term memberships disagree with the point row")]
    MembershipMismatch,
    #[error(transparent)]
    Table(#[from] TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
}

/// The latest WAL frontier covered by the generation's term rows.
pub fn generation_term_frontier(txn: &ReadTransaction) -> Result<Lsn, GenerationTermError> {
    match txn.open_table(FRONTIER) {
        Ok(frontier) => Ok(frontier.get(())?.map_or(Lsn::ZERO, |row| Lsn(row.value()))),
        Err(TableError::TableDoesNotExist(_)) => Ok(Lsn::ZERO),
        Err(error) => Err(error.into()),
    }
}

/// Stage a complete ordered WAL advance, using the generation's analyzed
/// term digests and coalescing each point to one net delta. An already
/// covered frontier leaves the term rows untouched. An empty advance still
/// records its frontier. The caller aborts the transaction on any error.
pub fn apply_generation_term_deltas(
    txn: &WriteTransaction,
    through: Lsn,
    deltas: &BTreeMap<(MemoryId, TermDigest), GenerationTermDelta>,
) -> Result<GenerationTermApply, GenerationTermError> {
    let mut frontier = txn.open_table(FRONTIER)?;
    let covered = frontier.get(())?.map_or(Lsn::ZERO, |row| Lsn(row.value()));
    if through <= covered {
        return Ok(GenerationTermApply::AlreadyCovered);
    }
    let mut rows = GenerationTermRows::open(txn)?;
    for (&(memory, term), &delta) in deltas {
        rows.apply(memory.to_be_bytes(), *term.as_bytes(), delta)?;
    }
    frontier.insert((), through.raw())?;
    Ok(GenerationTermApply::Applied)
}

#[derive(Clone, Copy, Default, Eq, PartialEq)]
struct TermCount {
    base: bool,
    facts: u32,
}

impl TermCount {
    fn from_row((base, facts): PointValue) -> Self {
        Self { base, facts }
    }

    fn contains(self) -> bool {
        self.base || self.facts != 0
    }

    fn apply(self, delta: GenerationTermDelta) -> Result<Self, GenerationTermError> {
        let updated = i128::from(self.facts) + i128::from(delta.facts);
        let facts = u32::try_from(updated).map_err(|_| {
            if updated < 0 {
                GenerationTermError::FactCountUnderflow
            } else {
                GenerationTermError::FactCountOverflow
            }
        })?;
        Ok(Self {
            base: delta.base_membership.unwrap_or(self.base),
            facts,
        })
    }
}

struct GenerationTermRows<'txn> {
    points: Table<'txn, PointKey, PointValue>,
    forward: MultimapTable<'txn, MemoryKey, TermKey>,
    inverted: MultimapTable<'txn, TermKey, MemoryKey>,
    frequencies: Table<'txn, TermKey, u64>,
}

impl<'txn> GenerationTermRows<'txn> {
    fn open(txn: &'txn WriteTransaction) -> Result<Self, GenerationTermError> {
        Ok(Self {
            points: txn.open_table(POINTS)?,
            forward: txn.open_multimap_table(FORWARD)?,
            inverted: txn.open_multimap_table(INVERTED)?,
            frequencies: txn.open_table(FREQUENCIES)?,
        })
    }

    fn apply(
        &mut self,
        memory: MemoryKey,
        term: TermKey,
        delta: GenerationTermDelta,
    ) -> Result<(), GenerationTermError> {
        let key = (memory, term);
        let before = self
            .points
            .get(key)?
            .map_or_else(TermCount::default, |row| TermCount::from_row(row.value()));
        let after = before.apply(delta)?;
        if before == after {
            return Ok(());
        }
        if before.contains() != after.contains() {
            self.change_membership(memory, term, after.contains())?;
        }
        if after.contains() {
            self.points.insert(key, (after.base, after.facts))?;
        } else {
            self.points.remove(key)?;
        }
        Ok(())
    }

    fn change_membership(
        &mut self,
        memory: MemoryKey,
        term: TermKey,
        held: bool,
    ) -> Result<(), GenerationTermError> {
        let count = self.frequencies.get(term)?.map_or(0, |row| row.value());
        let (frequency, forward_changed, inverted_changed) = if held {
            (
                count
                    .checked_add(1)
                    .ok_or(GenerationTermError::DocumentFrequencyOverflow)?,
                !self.forward.insert(memory, term)?,
                !self.inverted.insert(term, memory)?,
            )
        } else {
            (
                count
                    .checked_sub(1)
                    .ok_or(GenerationTermError::DocumentFrequencyUnderflow)?,
                self.forward.remove(memory, term)?,
                self.inverted.remove(term, memory)?,
            )
        };
        if !forward_changed || !inverted_changed {
            return Err(GenerationTermError::MembershipMismatch);
        }
        if frequency == 0 {
            self.frequencies.remove(term)?;
        } else {
            self.frequencies.insert(term, frequency)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
