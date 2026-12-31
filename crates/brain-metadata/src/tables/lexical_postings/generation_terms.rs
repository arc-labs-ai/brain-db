use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use brain_core::{MemoryId, StatementId};
use brain_storage::wal::Lsn;
use redb::{
    MultimapTable, MultimapTableDefinition, ReadOnlyMultimapTable, ReadOnlyTable, ReadTransaction,
    ReadableMultimapTable, ReadableTable, ReadableTableMetadata, Table, TableDefinition,
    TableError, TableHandle, WriteTransaction,
};

use crate::tables::next_lsn::NEXT_LSN_TABLE;
use crate::{AnalyzerFingerprint, MetadataDb, RowScope, SubjectDataKeys};

use super::{
    analyzer_fingerprint, lexical_key, lexical_key_id, LexicalPostingsError, LexicalTermKey,
    TermDigest,
};

type MemoryKey = [u8; 16];
type TermKey = [u8; 32];
type PointKey = (MemoryKey, TermKey);
type PointValue = (bool, u32);

const FRONTIER: TableDefinition<(), u64> = TableDefinition::new("lexical_generation_term_frontier");
type TermBasis = (Option<[u8; 16]>, [u8; 32]);
const BASIS: TableDefinition<(), TermBasis> = TableDefinition::new("lexical_generation_term_basis");
const LAST_FACT: TableDefinition<PointKey, [u8; 16]> =
    TableDefinition::new("lexical_generation_term_rebuild_last_fact");

struct TermTables {
    points: TableDefinition<'static, PointKey, PointValue>,
    forward: MultimapTableDefinition<'static, MemoryKey, TermKey>,
    inverted: MultimapTableDefinition<'static, TermKey, MemoryKey>,
    frequencies: TableDefinition<'static, TermKey, u64>,
    /// The analyzed terms of each memory's stored answered questions, held
    /// while the memory is forgotten softly so a restore counts them again.
    questions: MultimapTableDefinition<'static, MemoryKey, TermKey>,
}

const LIVE: TermTables = TermTables {
    points: TableDefinition::new("lexical_generation_term_counts"),
    forward: MultimapTableDefinition::new("lexical_generation_term_forward"),
    inverted: MultimapTableDefinition::new("lexical_generation_term_inverted"),
    frequencies: TableDefinition::new("lexical_generation_term_document_frequencies"),
    questions: MultimapTableDefinition::new("lexical_generation_term_question_forward"),
};
const STAGED: TermTables = TermTables {
    points: TableDefinition::new("lexical_generation_term_rebuild_counts"),
    forward: MultimapTableDefinition::new("lexical_generation_term_rebuild_forward"),
    inverted: MultimapTableDefinition::new("lexical_generation_term_rebuild_inverted"),
    frequencies: TableDefinition::new("lexical_generation_term_rebuild_frequencies"),
    questions: MultimapTableDefinition::new("lexical_generation_term_rebuild_question_forward"),
};
const RETIRED: TermTables = TermTables {
    points: TableDefinition::new("lexical_generation_term_retired_counts"),
    forward: MultimapTableDefinition::new("lexical_generation_term_retired_forward"),
    inverted: MultimapTableDefinition::new("lexical_generation_term_retired_inverted"),
    frequencies: TableDefinition::new("lexical_generation_term_retired_frequencies"),
    questions: MultimapTableDefinition::new("lexical_generation_term_retired_question_forward"),
};

#[cfg(test)]
const POINTS: TableDefinition<PointKey, PointValue> = LIVE.points;
#[cfg(test)]
const FORWARD: MultimapTableDefinition<MemoryKey, TermKey> = LIVE.forward;
#[cfg(test)]
const INVERTED: MultimapTableDefinition<TermKey, MemoryKey> = LIVE.inverted;
#[cfg(test)]
const FREQUENCIES: TableDefinition<TermKey, u64> = LIVE.frequencies;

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
    #[error("the rebuild source is no longer the records frontier")]
    SourceFrontier,
    #[error(transparent)]
    Transaction(#[from] redb::TransactionError),
    #[error(transparent)]
    Commit(#[from] redb::CommitError),
    #[error(transparent)]
    Postings(#[from] LexicalPostingsError),
    #[error(transparent)]
    Table(#[from] TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
}

/// The latest WAL frontier covered by the generation's term rows.
pub fn generation_term_frontier(txn: &ReadTransaction) -> Result<Lsn, GenerationTermError> {
    Ok(covered_frontier(txn)?.unwrap_or(Lsn::ZERO))
}

fn covered_frontier(txn: &ReadTransaction) -> Result<Option<Lsn>, GenerationTermError> {
    match txn.open_table(FRONTIER) {
        Ok(frontier) => Ok(frontier.get(())?.map(|row| Lsn(row.value()))),
        Err(TableError::TableDoesNotExist(_)) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Memberships of memory documents (body, attachment descriptions and
/// answered questions) and of their live facts' derived texts, as one
/// records snapshot holds them.
pub struct GenerationTermReader<'txn> {
    key: Option<LexicalTermKey>,
    forward: ReadOnlyMultimapTable<MemoryKey, TermKey>,
    inverted: ReadOnlyMultimapTable<TermKey, MemoryKey>,
    frequencies: ReadOnlyTable<TermKey, u64>,
    through: Lsn,
    _records: &'txn ReadTransaction,
}

impl<'txn> GenerationTermReader<'txn> {
    /// Admit the term rows only if both posting directions and document
    /// frequencies agree with every analyzed membership at `through`.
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
        if covered_frontier(txn)?.is_none_or(|frontier| frontier > through) {
            return Err(GenerationTermError::UncoveredFrontier);
        }
        if analyzer_fingerprint(txn)? != Some(fingerprint) {
            return Err(GenerationTermError::AnalyzerMismatch);
        }
        let stamped = basis(txn)?;
        let key = match lexical_key(txn, Some(keys), scope.namespace_id, scope.space()) {
            Ok(key) => Some(key),
            Err(LexicalPostingsError::KeyAbsent)
                if stamped == Some((None, *fingerprint.as_bytes())) =>
            {
                None
            }
            Err(error) => return Err(error.into()),
        };
        if stamped.is_some_and(|basis| {
            basis
                != (
                    key.as_ref().map(LexicalTermKey::id),
                    *fingerprint.as_bytes(),
                )
        }) {
            return Err(GenerationTermError::AnalyzerMismatch);
        }
        let reader = Self {
            key,
            forward: txn.open_multimap_table(LIVE.forward)?,
            inverted: txn.open_multimap_table(LIVE.inverted)?,
            frequencies: txn.open_table(LIVE.frequencies)?,
            through,
            _records: txn,
        };
        reader.verify_recount(memberships)?;
        Ok(reader)
    }

    /// The term rows of exactly the records `txn` holds, or `None` when they
    /// do not cover them: their frontier is not the records frontier, their
    /// basis is not the space's term key and `fingerprint`, or a rebuild is
    /// staged. Covered rows are maintained in the records' own commits, so
    /// every count they answer is the count of `txn`'s records.
    pub fn at_records_frontier(
        txn: &'txn ReadTransaction,
        scope: RowScope,
        keys: &dyn SubjectDataKeys,
        fingerprint: AnalyzerFingerprint,
    ) -> Result<Option<Self>, GenerationTermError> {
        let next = match txn.open_table(NEXT_LSN_TABLE) {
            Ok(table) => table.get(())?.map(|row| row.value()),
            Err(TableError::TableDoesNotExist(_)) => None,
            Err(error) => return Err(error.into()),
        };
        let through = Lsn(next.unwrap_or(1).saturating_sub(1));
        if !generation_terms_cover(txn, fingerprint, through)? {
            return Ok(None);
        }
        let key = match lexical_key(txn, Some(keys), scope.namespace_id, scope.space()) {
            Ok(key) => Some(key),
            Err(LexicalPostingsError::KeyAbsent) => None,
            Err(error) => return Err(error.into()),
        };
        Ok(Some(Self {
            key,
            forward: txn.open_multimap_table(LIVE.forward)?,
            inverted: txn.open_multimap_table(LIVE.inverted)?,
            frequencies: txn.open_table(LIVE.frequencies)?,
            through,
            _records: txn,
        }))
    }

    pub const fn through(&self) -> Lsn {
        self.through
    }

    /// Memories holding an analyzed term in ascending ID order.
    pub fn memories(
        &self,
        term: &str,
    ) -> Result<impl Iterator<Item = Result<MemoryId, GenerationTermError>> + '_, GenerationTermError>
    {
        let rows = self
            .key
            .as_ref()
            .map(|key| self.inverted.get(key.digest(term).as_bytes()))
            .transpose()?;
        Ok(rows
            .into_iter()
            .flatten()
            .map(|row| Ok(MemoryId::from_be_bytes(row?.value()))))
    }

    /// Whether the memory's forward membership contains this analyzed term.
    pub fn memory_holds(&self, memory: MemoryId, term: &str) -> Result<bool, GenerationTermError> {
        let Some(key) = &self.key else {
            return Ok(false);
        };
        let wanted = key.digest(term);
        for row in self.forward.get(memory.to_be_bytes())? {
            match row?.value().cmp(wanted.as_bytes()) {
                std::cmp::Ordering::Less => continue,
                std::cmp::Ordering::Equal => return Ok(true),
                std::cmp::Ordering::Greater => break,
            }
        }
        Ok(false)
    }

    /// Number of logical memory documents holding this analyzed term.
    pub fn document_frequency(&self, term: &str) -> Result<u64, GenerationTermError> {
        match &self.key {
            Some(key) => self.frequency(key.digest(term).as_bytes()),
            None => Ok(0),
        }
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
            let key = self.key.as_ref().ok_or(RecountMismatch)?;
            expected
                .entry(*key.digest(term).as_bytes())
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
    let mut rows = GenerationTermRows::open(txn, &LIVE)?;
    for (&(memory, term), &delta) in deltas {
        rows.apply(memory.to_be_bytes(), *term.as_bytes(), delta)?;
    }
    frontier.insert((), through.raw())?;
    Ok(GenerationTermApply::Applied)
}

/// Replaces the analyzed term digests of `memory`'s stored answered
/// questions. A records commit that files them is enrolled in a term advance,
/// which counts them as the memory's own memberships while it is active.
pub fn file_answered_question_terms(
    txn: &WriteTransaction,
    memory: MemoryId,
    terms: &BTreeSet<TermDigest>,
) -> Result<(), TableError> {
    let mut questions = txn.open_multimap_table(LIVE.questions)?;
    questions.remove_all(memory.to_be_bytes())?;
    for term in terms {
        questions.insert(memory.to_be_bytes(), term.as_bytes())?;
    }
    Ok(())
}

/// Removes the analyzed terms of `memory`'s answered questions with the
/// questions themselves.
pub fn erase_answered_question_terms(
    txn: &WriteTransaction,
    memory: MemoryId,
) -> Result<(), TableError> {
    txn.open_multimap_table(LIVE.questions)?
        .remove_all(memory.to_be_bytes())?;
    Ok(())
}

/// The analyzed terms of `memory`'s stored answered questions in a records
/// snapshot.
pub fn answered_question_terms(
    txn: &ReadTransaction,
    memory: MemoryId,
) -> Result<BTreeSet<TermDigest>, TableError> {
    match txn.open_multimap_table(LIVE.questions) {
        Ok(table) => collect_terms(&table, memory),
        Err(TableError::TableDoesNotExist(_)) => Ok(BTreeSet::new()),
        Err(error) => Err(error),
    }
}

/// The analyzed terms of `memory`'s stored answered questions as a records
/// commit leaves them.
pub fn written_answered_question_terms(
    txn: &WriteTransaction,
    memory: MemoryId,
) -> Result<BTreeSet<TermDigest>, TableError> {
    collect_terms(&txn.open_multimap_table(LIVE.questions)?, memory)
}

fn collect_terms(
    table: &impl ReadableMultimapTable<MemoryKey, TermKey>,
    memory: MemoryId,
) -> Result<BTreeSet<TermDigest>, TableError> {
    let mut terms = BTreeSet::new();
    for row in table.get(memory.to_be_bytes())? {
        terms.insert(TermDigest(row?.value()));
    }
    Ok(terms)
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
    fn open(txn: &'txn WriteTransaction, tables: &TermTables) -> Result<Self, GenerationTermError> {
        Ok(Self {
            points: txn.open_table(tables.points)?,
            forward: txn.open_multimap_table(tables.forward)?,
            inverted: txn.open_multimap_table(tables.inverted)?,
            frequencies: txn.open_table(tables.frequencies)?,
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

#[cfg(target_os = "linux")]
pub fn record_generation_term_basis(
    before: &ReadTransaction,
    after: &WriteTransaction,
    key: &LexicalTermKey,
    fingerprint: AnalyzerFingerprint,
) -> Result<(), GenerationTermError> {
    let existing = basis(before)?;
    if existing == Some((None, *fingerprint.as_bytes()))
        || (existing.is_none()
            && covered_frontier(before)?.is_none()
            && before
                .open_table(crate::tables::memory::MEMORIES_TABLE)?
                .is_empty()?)
    {
        after
            .open_table(BASIS)?
            .insert((), (Some(key.id()), *fingerprint.as_bytes()))?;
    }
    Ok(())
}

fn basis(txn: &ReadTransaction) -> Result<Option<TermBasis>, GenerationTermError> {
    match txn.open_table(BASIS) {
        Ok(table) => Ok(table.get(())?.map(|row| row.value())),
        Err(TableError::TableDoesNotExist(_)) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Inclusive records WAL coverage for a lexical projection of this snapshot.
pub fn records_lexical_frontier(
    txn: &ReadTransaction,
    documents: u64,
) -> Result<Option<Lsn>, GenerationTermError> {
    let next = txn
        .open_table(NEXT_LSN_TABLE)?
        .get(())?
        .map(|row| row.value());
    Ok(match next {
        Some(next) if next > 1 => Some(Lsn(next - 1)),
        Some(1) | None if documents == 0 => Some(Lsn::ZERO),
        _ => None,
    })
}

/// Incremental writes need an empty corpus or existing rows under their own basis.
#[cfg(target_os = "linux")]
pub fn generation_terms_can_advance(
    txn: &ReadTransaction,
    key: &LexicalTermKey,
    fingerprint: AnalyzerFingerprint,
) -> Result<bool, GenerationTermError> {
    let empty = || {
        txn.open_table(crate::tables::memory::MEMORIES_TABLE)?
            .is_empty()
            .map_err(GenerationTermError::from)
    };
    let frontier = covered_frontier(txn)?;
    match basis(txn)? {
        Some((Some(id), analyzer)) => {
            Ok(frontier.is_some() && id == key.id() && &analyzer == fingerprint.as_bytes())
        }
        Some((None, analyzer)) => {
            Ok(frontier.is_some() && &analyzer == fingerprint.as_bytes() && empty()?)
        }
        None => Ok(frontier.is_none() && empty()?),
    }
}

/// A records commit on an incompatible basis makes the term corpus unavailable until rebuild.
#[cfg(target_os = "linux")]
pub fn invalidate_generation_term_coverage(
    txn: &WriteTransaction,
) -> Result<(), GenerationTermError> {
    txn.open_table(FRONTIER)?.remove(())?;
    Ok(())
}

/// An already published term corpus binds the native index to the same key.
pub fn generation_term_key_changed(txn: &ReadTransaction) -> Result<bool, GenerationTermError> {
    let current = lexical_key_id(txn)?;
    Ok(basis(txn)?.is_some_and(|(key, _)| key.is_some() && key != current))
}

/// A records commit that changes no term source (it is not enrolled in a term
/// advance and writes no memory, fact or class tag outside one) keeps the term
/// rows covering the records: when they covered every record applied before
/// it, they also cover the record at `lsn`. The records frontier owner calls
/// it before it moves the next LSN past `lsn`.
pub fn carry_generation_term_frontier(txn: &WriteTransaction, lsn: Lsn) -> Result<(), TableError> {
    #[cfg(target_os = "linux")]
    if !crate::tables::entity_class::GenerationTermSources::settle_unchanged(txn)? {
        return Ok(());
    }
    let applied = match txn.open_table(NEXT_LSN_TABLE) {
        Ok(table) => table.get(())?.map(|row| row.value().saturating_sub(1)),
        Err(TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error),
    };
    let Some(applied) = applied else {
        return Ok(());
    };
    let staged = txn
        .list_tables()?
        .any(|table| table.name() == STAGED.points.name());
    let mut frontier = match txn.open_table(FRONTIER) {
        Ok(table) => table,
        Err(TableError::TableDoesNotExist(_)) => return Ok(()),
        Err(error) => return Err(error),
    };
    let covered = frontier.get(())?.map(|row| row.value());
    if !staged && covered == Some(applied) && lsn.raw() > applied {
        frontier.insert((), lsn.raw())?;
    }
    Ok(())
}

/// Whether the term tables have a complete publication under the current lexical basis.
pub fn generation_terms_cover(
    txn: &ReadTransaction,
    fingerprint: AnalyzerFingerprint,
    through: Lsn,
) -> Result<bool, GenerationTermError> {
    Ok(covered_frontier(txn)? == Some(through)
        && basis(txn)? == Some((lexical_key_id(txn)?, *fingerprint.as_bytes()))
        && !staging_exists(txn)?)
}

#[derive(Clone, Copy)]
pub enum GenerationTermContribution {
    Body,
    Fact(StatementId),
    /// A term of one of the memory's stored answered questions: filed for
    /// every memory that stores it, and `counted` as a membership while the
    /// memory is active.
    AnsweredQuestion {
        counted: bool,
    },
}

/// A replacement built in bounded transactions on the exclusive records owner.
pub struct GenerationTermRebuild<'db> {
    db: &'db MetadataDb,
    capacity: NonZeroUsize,
    pending: Vec<(MemoryId, TermDigest, GenerationTermContribution)>,
}

impl<'db> GenerationTermRebuild<'db> {
    pub fn batch_capacity(cache_bytes: NonZeroUsize) -> NonZeroUsize {
        // One entry can touch a leaf in each of the four term tables and the fact marker table.
        // redb's default page size is 4 KiB.
        let entries = cache_bytes.get() / (4096 * 5);
        NonZeroUsize::new(entries).unwrap_or(NonZeroUsize::MIN)
    }

    pub fn begin(db: &'db MetadataDb, capacity: NonZeroUsize) -> Result<Self, GenerationTermError> {
        Self::clear_staging(db, capacity)?;
        Ok(Self {
            db,
            capacity,
            pending: Vec::new(),
        })
    }

    pub fn contribute(
        &mut self,
        memory: MemoryId,
        term: TermDigest,
        contribution: GenerationTermContribution,
    ) -> Result<(), GenerationTermError> {
        self.pending.push((memory, term, contribution));
        if self.pending.len() == self.capacity.get() {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), GenerationTermError> {
        let txn = self.db.statement_write_txn()?;
        {
            let mut rows = GenerationTermRows::open(&txn, &STAGED)?;
            let mut last_fact = txn.open_table(LAST_FACT)?;
            let mut questions = txn.open_multimap_table(STAGED.questions)?;
            for (memory, term, contribution) in self.pending.drain(..) {
                let point = (memory.to_be_bytes(), *term.as_bytes());
                let delta = match contribution {
                    GenerationTermContribution::Body => GenerationTermDelta::new(Some(true), 0),
                    GenerationTermContribution::AnsweredQuestion { counted } => {
                        questions.insert(point.0, point.1)?;
                        if !counted {
                            continue;
                        }
                        GenerationTermDelta::new(Some(true), 0)
                    }
                    GenerationTermContribution::Fact(fact) => {
                        // All contributions by one fact to one memory are consecutive.
                        let fact = fact.to_bytes();
                        if last_fact.get(point)?.is_some_and(|row| row.value() == fact) {
                            continue;
                        }
                        last_fact.insert(point, fact)?;
                        GenerationTermDelta::new(None, 1)
                    }
                };
                rows.apply(point.0, point.1, delta)?;
            }
        }
        // Persist each batch so redb can retire its deferred allocation journal.
        txn.commit_durable()?;
        Ok(())
    }

    /// Publish the rebuilt corpus and its coverage in one commit.
    pub fn publish(
        mut self,
        through: Lsn,
        key: Option<&LexicalTermKey>,
        fingerprint: AnalyzerFingerprint,
        documents: u64,
    ) -> Result<(), GenerationTermError> {
        self.flush()?;
        let txn = self.db.statement_write_txn()?;
        let candidate = self.db.read_txn()?;
        let key_id = key.map(LexicalTermKey::id);
        if records_lexical_frontier(&candidate, documents)? != Some(through)
            || lexical_key_id(&candidate)? != key_id
            || analyzer_fingerprint(&candidate)? != Some(fingerprint)
        {
            return Err(GenerationTermError::SourceFrontier);
        }
        verify_staged(&candidate)?;
        drop(candidate);
        drop(GenerationTermRows::open(&txn, &LIVE)?);
        drop(txn.open_multimap_table(LIVE.questions)?);
        LIVE.rename(&txn, &RETIRED)?;
        STAGED.rename(&txn, &LIVE)?;
        RETIRED.rename(&txn, &STAGED)?;
        txn.open_table(FRONTIER)?.insert((), through.raw())?;
        txn.open_table(BASIS)?
            .insert((), (key.map(LexicalTermKey::id), *fingerprint.as_bytes()))?;
        txn.commit_durable()?;
        Self::clear_staging(self.db, self.capacity)
    }

    /// Retire unpublished or replaced rows without collecting a table in memory.
    pub fn clear_staging(
        db: &MetadataDb,
        capacity: NonZeroUsize,
    ) -> Result<(), GenerationTermError> {
        let read = db.read_txn()?;
        let exists = staging_exists(&read)?;
        drop(read);
        if !exists {
            return Ok(());
        }
        loop {
            let txn = db.statement_write_txn()?;
            let empty = {
                let mut rows = GenerationTermRows::open(&txn, &STAGED)?;
                let mut last_fact = txn.open_table(LAST_FACT)?;
                let mut questions = txn.open_multimap_table(STAGED.questions)?;
                drain_table(&mut rows.points, capacity)?;
                drain_table(&mut rows.frequencies, capacity)?;
                drain_table(&mut last_fact, capacity)?;
                drain_multimap(&mut rows.forward, capacity)?;
                drain_multimap(&mut rows.inverted, capacity)?;
                drain_multimap(&mut questions, capacity)?;
                rows.points.is_empty()?
                    && rows.forward.is_empty()?
                    && rows.inverted.is_empty()?
                    && rows.frequencies.is_empty()?
                    && last_fact.is_empty()?
                    && questions.is_empty()?
            };
            if empty {
                txn.delete_table(STAGED.points)?;
                txn.delete_table(STAGED.frequencies)?;
                txn.delete_table(LAST_FACT)?;
                txn.delete_multimap_table(STAGED.forward)?;
                txn.delete_multimap_table(STAGED.inverted)?;
                txn.delete_multimap_table(STAGED.questions)?;
                txn.commit_durable()?;
                return Ok(());
            }
            txn.commit_durable()?;
        }
    }
}

fn staging_exists(txn: &ReadTransaction) -> Result<bool, redb::StorageError> {
    Ok(txn
        .list_tables()?
        .any(|table| table.name() == STAGED.points.name()))
}

impl TermTables {
    fn rename(&self, txn: &WriteTransaction, to: &Self) -> Result<(), TableError> {
        txn.rename_table(self.points, to.points)?;
        txn.rename_table(self.frequencies, to.frequencies)?;
        txn.rename_multimap_table(self.forward, to.forward)?;
        txn.rename_multimap_table(self.inverted, to.inverted)?;
        txn.rename_multimap_table(self.questions, to.questions)
    }
}

fn drain_table<K: redb::Key + 'static, V: redb::Value + 'static>(
    table: &mut Table<K, V>,
    capacity: NonZeroUsize,
) -> Result<(), redb::StorageError> {
    for _ in 0..capacity.get() {
        if table.pop_first()?.is_none() {
            break;
        }
    }
    Ok(())
}

fn drain_multimap<const K: usize, const V: usize>(
    table: &mut MultimapTable<[u8; K], [u8; V]>,
    capacity: NonZeroUsize,
) -> Result<(), redb::StorageError> {
    for _ in 0..capacity.get() {
        let pair = {
            let Some((key, mut values)) = table.iter()?.next().transpose()? else {
                break;
            };
            let value = values.next().transpose()?.ok_or_else(|| {
                redb::StorageError::Corrupted("empty generation term multimap entry".to_owned())
            })?;
            (key.value(), value.value())
        };
        table.remove(pair.0, pair.1)?;
    }
    Ok(())
}

fn verify_staged(txn: &ReadTransaction) -> Result<(), GenerationTermError> {
    use GenerationTermError::RecountMismatch;

    let points = txn.open_table(STAGED.points)?;
    let forward = txn.open_multimap_table(STAGED.forward)?;
    let inverted = txn.open_multimap_table(STAGED.inverted)?;
    let frequencies = txn.open_table(STAGED.frequencies)?;
    if points.len()? != forward.len()? || points.len()? != inverted.len()? {
        return Err(RecountMismatch);
    }
    let require_point = |memory, term| {
        if points
            .get((memory, term))?
            .is_some_and(|row| TermCount::from_row(row.value()).contains())
        {
            Ok(())
        } else {
            Err(RecountMismatch)
        }
    };
    for row in forward.iter()? {
        let (memory, terms) = row?;
        for term in terms {
            require_point(memory.value(), term?.value())?;
        }
    }
    let mut terms = 0;
    for row in inverted.iter()? {
        let (term, memories) = row?;
        let term = term.value();
        if frequencies
            .get(term)?
            .is_none_or(|row| row.value() != memories.len())
        {
            return Err(RecountMismatch);
        }
        for memory in memories {
            require_point(memory?.value(), term)?;
        }
        terms += 1;
    }
    if frequencies.len()? != terms {
        return Err(RecountMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
