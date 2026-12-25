use std::collections::{BTreeMap, BTreeSet};

use brain_core::MemoryId;
use brain_storage::wal::Lsn;
use redb::{
    MultimapTable, MultimapTableDefinition, ReadOnlyMultimapTable, ReadOnlyTable, ReadTransaction,
    ReadableMultimapTable, ReadableTable, ReadableTableMetadata, Table, TableDefinition,
    TableError, WriteTransaction,
};

use crate::{AnalyzerFingerprint, RowScope, SubjectDataKeys};

use super::{analyzer_fingerprint, lexical_key, LexicalPostingsError, LexicalTermKey, TermDigest};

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
    #[error("generation term rows disagree with the membership recount")]
    RecountMismatch,
    #[error("generation term rows have no covered WAL frontier in this snapshot")]
    UncoveredFrontier,
    #[error("the snapshot does not have the requested lexical analyzer fingerprint")]
    AnalyzerMismatch,
    #[error(transparent)]
    Postings(#[from] LexicalPostingsError),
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

/// Body memberships admitted by an independent recount of the pinned records frontier.
pub struct GenerationTermReader<'txn> {
    key: LexicalTermKey,
    forward: ReadOnlyMultimapTable<MemoryKey, TermKey>,
    inverted: ReadOnlyMultimapTable<TermKey, MemoryKey>,
    frequencies: ReadOnlyTable<TermKey, u64>,
    through: Lsn,
    _records: &'txn ReadTransaction,
}

impl<'txn> GenerationTermReader<'txn> {
    /// Admit the term rows only if both posting directions and document
    /// frequencies agree with every analyzed body membership at `through`.
    /// The recount can cover records past the term frontier when the corpus
    /// has stayed the same. Speaker memberships belong to their own index.
    pub fn after_recount<'term>(
        txn: &'txn ReadTransaction,
        scope: RowScope,
        keys: &dyn SubjectDataKeys,
        fingerprint: AnalyzerFingerprint,
        through: Lsn,
        memberships: impl IntoIterator<Item = (MemoryId, &'term str)>,
    ) -> Result<Self, GenerationTermError> {
        let term_frontier = generation_term_frontier(txn)?;
        if term_frontier == Lsn::ZERO || term_frontier > through {
            return Err(GenerationTermError::UncoveredFrontier);
        }
        if analyzer_fingerprint(txn)? != Some(fingerprint) {
            return Err(GenerationTermError::AnalyzerMismatch);
        }
        let reader = Self {
            key: lexical_key(txn, Some(keys), scope.namespace_id, scope.space())?,
            forward: txn.open_multimap_table(FORWARD)?,
            inverted: txn.open_multimap_table(INVERTED)?,
            frequencies: txn.open_table(FREQUENCIES)?,
            through,
            _records: txn,
        };
        reader.verify_recount(memberships)?;
        Ok(reader)
    }

    pub const fn through(&self) -> Lsn {
        self.through
    }

    /// Memories holding an analyzed body term in ascending ID order.
    pub fn memories(
        &self,
        term: &str,
    ) -> Result<impl Iterator<Item = Result<MemoryId, GenerationTermError>> + '_, GenerationTermError>
    {
        let rows = self.inverted.get(self.key.digest(term).as_bytes())?;
        Ok(rows.map(|row| Ok(MemoryId::from_be_bytes(row?.value()))))
    }

    /// Whether the memory's forward membership contains this analyzed body term.
    pub fn memory_holds(&self, memory: MemoryId, term: &str) -> Result<bool, GenerationTermError> {
        let wanted = self.key.digest(term);
        for row in self.forward.get(memory.to_be_bytes())? {
            match row?.value().cmp(wanted.as_bytes()) {
                std::cmp::Ordering::Less => continue,
                std::cmp::Ordering::Equal => return Ok(true),
                std::cmp::Ordering::Greater => break,
            }
        }
        Ok(false)
    }

    /// Number of logical memory documents holding this analyzed body term.
    pub fn document_frequency(&self, term: &str) -> Result<u64, GenerationTermError> {
        self.frequency(self.key.digest(term).as_bytes())
    }

    fn frequency(&self, key: &TermKey) -> Result<u64, GenerationTermError> {
        Ok(self.frequencies.get(key)?.map_or(0, |row| row.value()))
    }

    fn verify_recount<'term>(
        &self,
        memberships: impl IntoIterator<Item = (MemoryId, &'term str)>,
    ) -> Result<(), GenerationTermError> {
        use GenerationTermError::RecountMismatch;

        let mut expected = BTreeMap::<TermKey, BTreeSet<MemoryKey>>::new();
        for (memory, term) in memberships {
            expected
                .entry(*self.key.digest(term).as_bytes())
                .or_default()
                .insert(memory.to_be_bytes());
        }
        let pairs: u64 = expected.values().map(|rows| rows.len() as u64).sum();
        if self.forward.len()? != pairs
            || self.inverted.len()? != pairs
            || self.frequencies.len()? != expected.len() as u64
        {
            return Err(RecountMismatch);
        }
        for (term, memories) in &expected {
            if self.frequency(term)? != memories.len() as u64 {
                return Err(RecountMismatch);
            }
            let actual = self.inverted.get(term)?;
            if actual.len() != memories.len() as u64 {
                return Err(RecountMismatch);
            }
            for (row, memory) in actual.zip(memories) {
                if row?.value() != *memory {
                    return Err(RecountMismatch);
                }
            }
        }
        for row in self.forward.iter()? {
            let (memory, terms) = row?;
            for term in terms {
                if !expected
                    .get(&term?.value())
                    .is_some_and(|memories| memories.contains(&memory.value()))
                {
                    return Err(RecountMismatch);
                }
            }
        }
        Ok(())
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
