use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashSet};
use std::ops::Deref;
use std::sync::Arc;

use parking_lot::Mutex;
use redb::{
    AccessGuard, CommitError, Database, ReadOnlyTable, ReadTransaction, ReadableTable,
    StorageError, Table, TableDefinition, TableError, TransactionError, WriteTransaction,
};

use super::{
    graph_versions::publish_graph_versions, maintain_put, maintain_remove, records_identity,
};

use brain_core::{MemoryId, StatementId};
use brain_storage::{wal::Lsn, SpaceIdentity};

use crate::checkpoint_durability::CommitMode;
use crate::snapshot::{publish_record, GraphVersionEdits, RecordStamp, VersionWriter};
use crate::tables::{
    apply_memory_count_delta,
    entity_mention::SubjectDataKeys,
    scope::RowScope,
    space::{space_key, SPACES_TABLE},
    statement::{
        decode_object, evidence_overflow_key, statement_evidence_key, StatementMetadata,
        StatementVersion, EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_EVIDENCE_TABLE,
    },
    MemoryCountDelta,
};
use crate::HistoryRetention;

#[cfg(target_os = "linux")]
use {
    crate::{
        db::{MetadataDb, StoreRead},
        space_derivation::SourceDerivedTexts,
        tables::{
            entity_class::GenerationTermSources,
            lexical_postings::{
                ensure_lexical_key, generation_term_frontier, lexical_key, LexicalPostingsError,
                LexicalTermKey,
            },
        },
        LexicalAnalyzer,
    },
    std::collections::BTreeMap,
};

type PublicationPosition = (u64, u64, u32);
type EmptyFramePosition = (u64, u64);
type StoredRecordFrontier = (Option<PublicationPosition>, Option<EmptyFramePosition>);
const RECORD_PUBLICATIONS: TableDefinition<[u8; 20], StoredRecordFrontier> =
    TableDefinition::new("__space_record_publications");
const PENDING_STATEMENT_VERSIONS: TableDefinition<[u8; 16], ()> =
    TableDefinition::new("__pending_statement_versions");

fn frontier_stamp((published, empty_frame): StoredRecordFrontier) -> Option<RecordStamp> {
    if let Some((at, lsn)) = empty_frame {
        // Every member of this frame settled without a logical publication.
        Some(RecordStamp::new(at, lsn, u32::MAX))
    } else {
        published.map(|(at, lsn, ordinal)| RecordStamp::new(at, lsn, ordinal))
    }
}

/// `frontier` after a record at `lsn`, committed at `committed_at`, settles
/// without a logical publication, or `None` when the frontier already covers
/// `lsn`. The clock takes the later of its time and the record's.
fn clock_frame(
    frontier: StoredRecordFrontier,
    lsn: Lsn,
    committed_at: u64,
) -> Option<StoredRecordFrontier> {
    let wal = lsn.raw();
    let incoming = RecordStamp::new(committed_at, wal, 0);
    let effective = match frontier_stamp(frontier) {
        Some(previous) => previous.followed_by(incoming)?,
        None => incoming,
    };
    Some((frontier.0, Some((effective.recorded_at(), wal))))
}

/// The commit time of the newest record `txn`'s snapshot of `scope` covers,
/// in Unix nanoseconds: the published head's clock, carried by every record
/// that publishes or settles a clock-only frame. Zero before any record.
/// Never earlier than the head of any older snapshot.
pub fn published_head_time(txn: &ReadTransaction, scope: RowScope) -> Result<u64, StorageError> {
    let table = match txn.open_table(RECORD_PUBLICATIONS) {
        Ok(table) => table,
        Err(TableError::TableDoesNotExist(_)) => return Ok(0),
        Err(error) => return Err(storage_error(error)),
    };
    let stored = table.get(space_key(scope.namespace_id, scope.space_id_bytes))?;
    Ok(stored
        .and_then(|value| frontier_stamp(value.value()))
        .map_or(0, RecordStamp::recorded_at))
}

/// Settles the record at `lsn`, committed at `committed_at`, as a clock-only
/// frame of `scope` in `txn`: it changes no versioned row, and moves the
/// published head's clock to the record's commit time. A position the
/// frontier already covers changes nothing, so replay is idempotent.
pub fn publish_clock_frame(
    txn: &WriteTransaction,
    scope: RowScope,
    lsn: Lsn,
    committed_at: u64,
) -> Result<(), StorageError> {
    let mut table = txn.open_table(RECORD_PUBLICATIONS).map_err(storage_error)?;
    let key = space_key(scope.namespace_id, scope.space_id_bytes);
    let stored = table
        .get(key)?
        .map(|value| value.value())
        .unwrap_or_default();
    if let Some(frontier) = clock_frame(stored, lsn, committed_at) {
        table.insert(key, frontier)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct RecordPublication {
    scope: RowScope,
    position: PublicationPosition,
}

#[derive(Debug, thiserror::Error)]
enum RecordPublicationError {
    #[error("record publication transaction spans more than one space")]
    MixedScope,
    #[error("physical maintenance cannot publish a logical record")]
    PhysicalMaintenance,
    #[error("an empty frame cannot commit staged logical publications")]
    NonemptyFrame,
    #[error(
        "record publication at WAL position {lsn}:{ordinal} does not advance the space frontier"
    )]
    OutOfOrder { lsn: u64, ordinal: u32 },
    #[error("statement version has no custody key source")]
    MissingVersionKeys,
    #[error("statement version is missing its primary row")]
    MissingStatement,
    #[error("statement row identity does not match its key")]
    StatementIdentity,
    #[error("physical statement removal requires a maintenance write")]
    TrackedRemoval,
}

/// The row images for a single statement write, in transaction write order.
pub struct StatementChange {
    before: Option<StatementMetadata>,
    after: Option<StatementMetadata>,
}

impl StatementChange {
    pub fn before(&self) -> Option<&StatementMetadata> {
        self.before.as_ref()
    }

    pub fn after(&self) -> Option<&StatementMetadata> {
        self.after.as_ref()
    }
}

pub trait StatementIndexMaintainer: Send + Sync {
    /// Apply the transition in the supplied transaction. Repeated puts during
    /// replay must leave the same index entries. Readers check full liveness
    /// even when the index uses row-only eligibility.
    fn maintain(
        &self,
        txn: &WriteTransaction,
        change: &StatementChange,
    ) -> Result<(), StorageError>;
}

pub trait ResidentStatementIndexMaintainer: Send + Sync {
    /// Apply a committed batch, in write order, or invalidate the indicated
    /// resident state so future reads rebuild it from durable rows.
    fn committed(&self, changes: &ResidentStatementChanges);
}

/// A transaction's resident work. Overflow can invalidate every resident
/// scope when the distinct affected scopes themselves exceed the bound.
pub enum ResidentStatementChanges {
    Changes(Vec<StatementChange>),
    InvalidateScopes(HashSet<RowScope>),
    InvalidateAll,
}

pub struct StatementMaintainers {
    transactional: Vec<Arc<dyn StatementIndexMaintainer>>,
    resident: Vec<Arc<dyn ResidentStatementIndexMaintainer>>,
    change_limit: usize,
}

impl std::fmt::Debug for StatementMaintainers {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt.debug_struct("StatementMaintainers")
            .field("transactional_count", &self.transactional.len())
            .field("resident_count", &self.resident.len())
            .field("change_limit", &self.change_limit)
            .finish()
    }
}

impl StatementMaintainers {
    pub fn new(
        transactional: Vec<Arc<dyn StatementIndexMaintainer>>,
        resident: Vec<Arc<dyn ResidentStatementIndexMaintainer>>,
        change_limit: usize,
    ) -> Self {
        Self {
            transactional,
            resident,
            change_limit,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.transactional.is_empty() && self.resident.is_empty()
    }
}

#[derive(Debug, thiserror::Error)]
enum StatementCountError {
    #[error("statement {:032x} evidence overflow is missing", u128::from_be_bytes(*statement))]
    MissingOverflow { statement: [u8; 16] },
    #[error("statement scope does not match the registered records owner")]
    Scope,
}

/// A statement row whose object bytes do not decode.
/// Such a row is never written, so reading one back indicates corruption.
#[derive(Debug, thiserror::Error)]
#[error("statement {:032x} holds an object that does not decode", u128::from_be_bytes(*statement))]
pub struct UndecodableObject {
    statement: [u8; 16],
}

impl UndecodableObject {
    pub fn storage_error(statement: [u8; 16]) -> StorageError {
        storage_error(Self { statement })
    }
}

struct StatementTouches {
    committed: Arc<Mutex<Vec<StatementId>>>,
    touched: RefCell<BTreeSet<StatementId>>,
}

#[cfg(target_os = "linux")]
struct GenerationTermAdvance {
    before: StoreRead,
    scope: RowScope,
    through: Lsn,
    analyzer: Arc<dyn LexicalAnalyzer>,
    key: LexicalTermKey,
    bootstrap: Option<redb::Savepoint>,
    facts: RefCell<BTreeMap<StatementId, BTreeSet<MemoryId>>>,
}

#[cfg(target_os = "linux")]
#[derive(Debug, thiserror::Error)]
#[error("generation term advancement requires a generation records store")]
struct GenerationTermStoreRequired;

#[cfg(target_os = "linux")]
impl MetadataDb {
    /// Begin a records write that advances generation terms through the final
    /// inclusive WAL LSN. Enroll before editing records and pass the matching
    /// analyzer and generation custody used to file native body postings.
    /// Each commit must include the complete ordered advance from the frontier.
    /// Enrollment starts on an empty corpus or a corpus counted through that frontier.
    pub fn statement_write_txn_with_generation_terms(
        &self,
        scope: RowScope,
        through: Lsn,
        analyzer: Arc<dyn LexicalAnalyzer>,
        keys: &dyn SubjectDataKeys,
    ) -> Result<StatementWriteTransaction, StorageError> {
        let mut write = self.statement_write_txn().map_err(storage_error)?;
        let before = self.read_txn().map_err(storage_error)?;
        let stored_key = (through > generation_term_frontier(&before).map_err(storage_error)?)
            .then(|| lexical_key(&before, Some(keys), scope.namespace_id, scope.space()));
        let bootstrap = if matches!(stored_key, Some(Err(LexicalPostingsError::KeyAbsent))) {
            Some(write.txn.ephemeral_savepoint().map_err(storage_error)?)
        } else {
            None
        };
        write
            .count_identity(scope)?
            .ok_or_else(|| storage_error(GenerationTermStoreRequired))?;
        if let Some(stored_key) = stored_key {
            let key = match stored_key {
                Ok(key) => key,
                Err(LexicalPostingsError::KeyAbsent) => {
                    ensure_lexical_key(&write, Some(keys), scope.namespace_id, scope.space())
                        .map_err(storage_error)?
                }
                Err(error) => return Err(storage_error(error)),
            };
            drop(GenerationTermSources::pending(&write).map_err(storage_error)?);
            write.generation_terms = Some(Box::new(GenerationTermAdvance {
                before,
                scope,
                through,
                analyzer,
                key,
                bootstrap,
                facts: RefCell::default(),
            }));
        }
        Ok(write)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WritePurpose {
    Publication,
    StatementVersion,
    PhysicalMaintenance,
}

struct WritePurposeGuard<'a> {
    purpose: &'a Cell<WritePurpose>,
    previous: WritePurpose,
}

impl Drop for WritePurposeGuard<'_> {
    fn drop(&mut self) {
        self.purpose.set(self.previous);
    }
}

pub struct StatementWriteTransaction {
    txn: WriteTransaction,
    commit_mode: CommitMode,
    publication: Cell<Option<RecordPublication>>,
    purpose: Cell<WritePurpose>,
    pending_statement_versions: Cell<bool>,
    graph_enrolled: Cell<bool>,
    history_retention: HistoryRetention,
    maintainers: Option<Arc<StatementMaintainers>>,
    resident: RefCell<Option<ResidentStatementChanges>>,
    failed: Cell<bool>,
    changed_statements: Option<StatementTouches>,
    #[cfg(target_os = "linux")]
    generation_terms: Option<Box<GenerationTermAdvance>>,
    entity_keys: Option<Arc<dyn crate::tables::entity_mention::EntityKeySource>>,
}

impl StatementWriteTransaction {
    pub fn begin(
        db: &Database,
        maintainers: Option<&Arc<StatementMaintainers>>,
    ) -> Result<Self, TransactionError> {
        Self::begin_with_history_retention(
            db,
            maintainers,
            HistoryRetention::default(),
            &CommitMode::Immediate,
        )
    }

    pub fn begin_with_history_retention(
        db: &Database,
        maintainers: Option<&Arc<StatementMaintainers>>,
        history_retention: HistoryRetention,
        commit_mode: &CommitMode,
    ) -> Result<Self, TransactionError> {
        Ok(Self {
            txn: commit_mode.begin(db)?,
            commit_mode: commit_mode.clone(),
            publication: Cell::new(None),
            purpose: Cell::new(WritePurpose::Publication),
            pending_statement_versions: Cell::new(false),
            graph_enrolled: Cell::new(false),
            history_retention,
            maintainers: maintainers.cloned(),
            resident: RefCell::new(None),
            failed: Cell::new(false),
            changed_statements: None,
            #[cfg(target_os = "linux")]
            generation_terms: None,
            entity_keys: None,
        })
    }

    /// This transaction able to compute and open the entity graph's keyed
    /// tags under the keys `source` hands each space.
    #[must_use]
    pub fn with_entity_keys(
        mut self,
        source: Option<Arc<dyn crate::tables::entity_mention::EntityKeySource>>,
    ) -> Self {
        self.entity_keys = source;
        self
    }

    /// The entity keys of the space `scope` names, in the store this
    /// transaction writes.
    ///
    /// # Errors
    /// [`crate::entity::ops::EntityOpError::Key`] when the store has no key
    /// source attached or the space has no live key.
    pub fn entity_keys(
        &self,
        scope: RowScope,
    ) -> Result<crate::tables::entity_mention::SpaceEntityKeys, crate::entity::ops::EntityOpError>
    {
        self.entity_keys
            .as_deref()
            .ok_or(crate::entity::ops::EntityOpError::Key(
                crate::tables::entity_mention::MentionKeyError::NoSpaceKey,
            ))?
            .space_keys(scope)
            .map_err(crate::entity::ops::EntityOpError::Key)
    }

    /// Deliver the identities of touched statements when this transaction commits.
    #[must_use]
    pub fn record_statement_changes(mut self, committed: Arc<Mutex<Vec<StatementId>>>) -> Self {
        self.changed_statements = Some(StatementTouches {
            committed,
            touched: RefCell::new(BTreeSet::new()),
        });
        self
    }

    /// Files `memory`'s stored answered questions as a term source of this
    /// records commit: their analyzed terms replace the memory's question
    /// terms and count in its document while it is active. A commit not
    /// enrolled in a term advance leaves the term rows behind the records
    /// until a rebuild counts them.
    #[cfg(target_os = "linux")]
    pub fn file_answered_questions<'q>(
        &self,
        scope: RowScope,
        memory: MemoryId,
        questions: impl IntoIterator<Item = &'q str>,
    ) -> Result<(), StorageError> {
        let result = (|| {
            if let Some(advance) = self.generation_terms.as_deref() {
                let mut analyzed = Vec::new();
                let mut terms = BTreeSet::new();
                for question in questions {
                    analyzed.clear();
                    advance.analyzer.terms(question, &mut analyzed);
                    terms.extend(analyzed.iter().map(|term| advance.key.digest(term)));
                }
                crate::tables::lexical_postings::file_answered_question_terms(
                    &self.txn, memory, &terms,
                )?;
            }
            GenerationTermSources::touch_memory(&self.txn, scope, memory)
        })();
        result
            .map_err(storage_error)
            .inspect_err(|_| self.failed.set(true))
    }

    fn record_statement_change(&self, row: &StatementMetadata) {
        if let Some(changes) = &self.changed_statements {
            changes
                .touched
                .borrow_mut()
                .insert(StatementId::from_bytes(row.statement_id_bytes));
        }
        #[cfg(target_os = "linux")]
        match &self.generation_terms {
            Some(advance) => {
                if row.scope() == advance.scope {
                    advance
                        .facts
                        .borrow_mut()
                        .entry(row.statement_id())
                        .or_default();
                }
            }
            None => {
                if GenerationTermSources::record_untracked(&self.txn).is_err() {
                    self.failed.set(true);
                }
            }
        }
    }

    #[must_use]
    pub fn history_retention(&self) -> HistoryRetention {
        self.history_retention
    }

    /// Reclaim and retention work may rewrite physical rows and indexes
    /// without creating logical versions.
    pub fn with_physical_maintenance<T>(&self, apply: impl FnOnce(&Self) -> T) -> T {
        self.with_purpose(WritePurpose::PhysicalMaintenance, apply)
    }

    /// Collect the primary rows changed by one applied WAL member.
    pub fn with_statement_versions<T>(&self, apply: impl FnOnce(&Self) -> T) -> T {
        self.with_purpose(WritePurpose::StatementVersion, apply)
    }

    /// Collect graph and statement changes made by one applied WAL member.
    pub fn with_graph_versions<T, E>(
        &self,
        scope: RowScope,
        map_storage: impl Fn(StorageError) -> E,
        apply: impl FnOnce(&Self) -> Result<T, E>,
    ) -> Result<T, E> {
        let result = (|| {
            if self.purpose.get() == WritePurpose::PhysicalMaintenance {
                return Err(map_storage(storage_error(
                    RecordPublicationError::PhysicalMaintenance,
                )));
            }
            GraphVersionEdits::begin(&self.txn, scope)
                .map_err(|error| map_storage(storage_error(error)))?;
            self.graph_enrolled.set(true);
            let applied = self.with_statement_versions(apply)?;
            GraphVersionEdits::end(&self.txn).map_err(|error| map_storage(storage_error(error)))?;
            Ok(applied)
        })();
        result.inspect_err(|_| self.failed.set(true))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn begin_fixture_graph(&self, scope: RowScope) {
        GraphVersionEdits::begin(&self.txn, scope).expect("begin fixture graph edits");
        self.graph_enrolled.set(true);
        self.purpose.set(WritePurpose::StatementVersion);
    }

    /// Publish a fixture's graph edits as one WAL member at the next
    /// position a logged record would take, and move the store's next LSN
    /// past it, as a replayed graph member does.
    #[cfg(any(test, feature = "test-support"))]
    pub fn commit_fixture_graph(self, scope: RowScope, at: u64, keys: &dyn SubjectDataKeys) {
        GraphVersionEdits::end(&self.txn).expect("end fixture graph edits");
        let lsn = self.take_fixture_position(scope);
        self.stage_statement_publication(scope, lsn, 0, at, Some(keys))
            .expect("publish fixture graph edits");
        self.commit().expect("commit fixture graph edits");
    }

    /// Take the WAL position a fixture's record takes, as
    /// [`Self::next_fixture_position`] answers it, and move the store's next
    /// LSN past it, as a logged record does.
    #[cfg(any(test, feature = "test-support"))]
    pub fn take_fixture_position(&self, scope: RowScope) -> Lsn {
        let lsn = self
            .next_fixture_position(scope)
            .expect("fixture WAL position");
        crate::records_frontier::advance_next_lsn(&self.txn, lsn).expect("advance next LSN");
        lsn
    }

    /// The WAL position a fixture's record takes: the first after both the
    /// store's next-LSN watermark and the space's committed frontier,
    /// including a frame that settled empty.
    #[cfg(any(test, feature = "test-support"))]
    pub fn next_fixture_position(&self, scope: RowScope) -> Result<Lsn, StorageError> {
        let after_frontier = frontier_stamp(self.stored_record_frontier(scope)?)
            .map_or(0, |stamp| stamp.wal_order().0.saturating_add(1));
        let next = self
            .txn
            .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
            .map_err(storage_error)?
            .get(&())?
            .map_or(0, |value| value.value());
        Ok(Lsn(next.max(after_frontier).max(1)))
    }

    fn pending_graph_versions(&self) -> Result<bool, StorageError> {
        if !self.graph_enrolled.get() {
            return Ok(false);
        }
        GraphVersionEdits::pending(&self.txn).map_err(storage_error)
    }

    fn with_purpose<T>(&self, purpose: WritePurpose, apply: impl FnOnce(&Self) -> T) -> T {
        let _restore = WritePurposeGuard {
            purpose: &self.purpose,
            previous: self.purpose.replace(purpose),
        };
        apply(self)
    }

    #[must_use]
    pub fn has_statement_version_changes(&self) -> bool {
        self.pending_statement_versions.get()
    }

    fn track_statement_version(&self, key: &[u8; 16]) -> Result<(), StorageError> {
        // Only the final row image of a WAL member is visible. The transaction
        // keeps its changed keys on disk, and drains them at the member boundary.
        self.txn
            .open_table(PENDING_STATEMENT_VERSIONS)
            .map_err(storage_error)?
            .insert(key, ())?;
        self.pending_statement_versions.set(true);
        Ok(())
    }

    fn publish_statement_versions(
        &self,
        scope: RowScope,
        record: RecordStamp,
        keys: Option<&dyn SubjectDataKeys>,
        writer: &mut VersionWriter<'_>,
    ) -> Result<(), StorageError> {
        if !self.has_statement_version_changes() {
            return Ok(());
        }
        let keys = keys.ok_or_else(|| storage_error(RecordPublicationError::MissingVersionKeys))?;
        let rows = self
            .txn
            .open_table(STATEMENTS_TABLE)
            .map_err(storage_error)?;
        let mut pending = self
            .txn
            .open_table(PENDING_STATEMENT_VERSIONS)
            .map_err(storage_error)?;
        let mut changes = pending.extract_if([u8::MIN; 16]..=[u8::MAX; 16], |_, _| true)?;
        for change in changes.by_ref() {
            let (key, _) = change?;
            let row = rows
                .get(key.value())?
                .ok_or_else(|| storage_error(RecordPublicationError::MissingStatement))?
                .value();
            if row.scope() != scope {
                return Err(storage_error(RecordPublicationError::MixedScope));
            }
            StatementVersion::publish(&self.txn, writer, record, row, keys)
                .map_err(storage_error)?;
        }
        changes.close()?;
        self.pending_statement_versions.set(false);
        Ok(())
    }

    /// Remove an erased scope's record progress: its publication and
    /// clock-only progress, and the tag generation its key rotations reached.
    pub fn purge_record_frontier(
        txn: &WriteTransaction,
        scope: RowScope,
    ) -> Result<(), StorageError> {
        txn.open_table(RECORD_PUBLICATIONS)
            .map_err(storage_error)?
            .remove(space_key(scope.namespace_id, scope.space_id_bytes))?;
        crate::entity::rotation::purge_tag_generation(txn, scope).map_err(storage_error)?;
        Ok(())
    }

    fn stored_record_frontier(
        &self,
        scope: RowScope,
    ) -> Result<StoredRecordFrontier, StorageError> {
        let table = self
            .txn
            .open_table(RECORD_PUBLICATIONS)
            .map_err(storage_error)?;
        let key = space_key(scope.namespace_id, scope.space_id_bytes);
        let stored = table.get(key)?;
        Ok(stored.map(|value| value.value()).unwrap_or_default())
    }

    fn write_record_frontier(
        &self,
        scope: RowScope,
        frontier: StoredRecordFrontier,
    ) -> Result<(), StorageError> {
        self.txn
            .open_table(RECORD_PUBLICATIONS)
            .map_err(storage_error)?
            .insert(
                space_key(scope.namespace_id, scope.space_id_bytes),
                frontier,
            )?;
        Ok(())
    }

    /// Preserve the prepared clock of a settled frame with no applied members.
    /// An exact repeat or an older frame leaves the committed clock in place.
    pub fn commit_empty_record_frame(
        mut self,
        scope: RowScope,
        lsn: Lsn,
        prepared_at: u64,
    ) -> Result<(), CommitError> {
        if self.failed.get() {
            return Err(CommitError::TransactionPoisoned);
        }
        if self.purpose.get() == WritePurpose::PhysicalMaintenance {
            return Err(storage_error(RecordPublicationError::PhysicalMaintenance).into());
        }
        if self.publication.get().is_some()
            || self.has_statement_version_changes()
            || self.pending_graph_versions()?
        {
            return Err(storage_error(RecordPublicationError::NonemptyFrame).into());
        }
        let Some(frontier) = clock_frame(self.stored_record_frontier(scope)?, lsn, prepared_at)
        else {
            return Ok(());
        };
        #[cfg(target_os = "linux")]
        if let Some(advance) = self.generation_terms.take() {
            if let Some(bootstrap) = advance.bootstrap {
                self.txn
                    .restore_savepoint(&bootstrap)
                    .map_err(storage_error)?;
            } else {
                GenerationTermSources::finish(&self.txn).map_err(storage_error)?;
            }
        }
        self.write_record_frontier(scope, frontier)?;
        self.txn.commit()
    }

    /// A replayed single-operation phase is covered by the committed frontier.
    pub fn covers_replayed_phase(&self, scope: RowScope, lsn: Lsn) -> Result<bool, StorageError> {
        Ok(self
            .stored_record_frontier(scope)?
            .0
            .is_some_and(|(_, wal, _)| wal >= lsn.raw()))
    }

    /// Stage one applied member at its prepared WAL coordinate. Returns the
    /// effective recorded instant for history published by that record.
    pub fn stage_record_publication(
        &self,
        scope: RowScope,
        lsn: Lsn,
        ordinal: u32,
        prepared_at: u64,
    ) -> Result<u64, StorageError> {
        self.stage_statement_publication(scope, lsn, ordinal, prepared_at, None)
    }

    /// Stage an applied member and its statement images at the prepared coordinate.
    pub fn stage_statement_publication(
        &self,
        scope: RowScope,
        lsn: Lsn,
        ordinal: u32,
        prepared_at: u64,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<u64, StorageError> {
        let result = (|| {
            if self.purpose.get() == WritePurpose::PhysicalMaintenance {
                return Err(storage_error(RecordPublicationError::PhysicalMaintenance));
            }
            let previous = match self.publication.get() {
                Some(staged) if staged.scope == scope => {
                    let (at, wal, ordinal) = staged.position;
                    Some(RecordStamp::new(at, wal, ordinal))
                }
                Some(_) => return Err(storage_error(RecordPublicationError::MixedScope)),
                None => frontier_stamp(self.stored_record_frontier(scope)?),
            };
            let lsn = lsn.raw();
            let incoming = RecordStamp::new(prepared_at, lsn, ordinal);
            let effective = match previous {
                Some(previous) => previous.followed_by(incoming).ok_or_else(|| {
                    storage_error(RecordPublicationError::OutOfOrder { lsn, ordinal })
                })?,
                None => incoming,
            };
            let at = effective.recorded_at();
            let retain_from = at.saturating_sub(self.history_retention.max_age_nanos().get());
            publish_record(&self.txn, scope, effective, retain_from).map_err(storage_error)?;
            let graph_pending = self.pending_graph_versions()?;
            if self.has_statement_version_changes() || graph_pending {
                let mut writer = VersionWriter::at_publication(&self.txn, scope, effective)
                    .map_err(storage_error)?;
                self.publish_statement_versions(scope, effective, keys, &mut writer)?;
                if graph_pending {
                    publish_graph_versions(&self.txn, scope, effective, &mut writer)?;
                }
            }
            self.publication.set(Some(RecordPublication {
                scope,
                position: (at, lsn, ordinal),
            }));
            Ok(at)
        })();
        result.inspect_err(|_| self.failed.set(true))
    }

    #[cfg(test)]
    pub fn published_record(
        txn: &ReadTransaction,
        scope: RowScope,
    ) -> Result<Option<PublicationPosition>, TableError> {
        let table = match txn.open_table(RECORD_PUBLICATIONS) {
            Ok(table) => table,
            Err(TableError::TableDoesNotExist(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let key = space_key(scope.namespace_id, scope.space_id_bytes);
        let stored = table.get(key)?;
        Ok(stored.and_then(|value| value.value().0))
    }

    pub fn commit(self) -> Result<(), CommitError> {
        self.finish(|_, txn| txn.commit())
    }

    /// Commit changes that must survive independently of WAL replay. Also
    /// persists earlier commits of this store.
    pub fn commit_durable(self) -> Result<(), CommitError> {
        self.finish(CommitMode::commit_durable)
    }

    fn finish(
        self,
        commit: impl FnOnce(&CommitMode, WriteTransaction) -> Result<(), CommitError>,
    ) -> Result<(), CommitError> {
        if self.failed.get()
            || self.has_statement_version_changes()
            || self.pending_graph_versions()?
        {
            return Err(CommitError::TransactionPoisoned);
        }
        if let Some(publication) = self.publication.get() {
            self.write_record_frontier(publication.scope, (Some(publication.position), None))?;
        }
        #[cfg(target_os = "linux")]
        if let Some(advance) = self.generation_terms {
            SourceDerivedTexts::stage_generation_term_advance(
                &advance.before,
                &self.txn,
                advance.scope,
                advance.through,
                advance.analyzer.as_ref(),
                &advance.key,
                advance.facts.into_inner(),
            )?;
            GenerationTermSources::finish(&self.txn).map_err(storage_error)?;
        }
        commit(&self.commit_mode, self.txn)?;
        if let Some(changes) = self.changed_statements {
            changes
                .committed
                .lock()
                .extend(changes.touched.into_inner());
        }
        if let (Some(maintainers), Some(changes)) = (self.maintainers, self.resident.into_inner()) {
            for maintainer in &maintainers.resident {
                maintainer.committed(&changes);
            }
        }
        Ok(())
    }

    pub fn abort(self) -> Result<(), StorageError> {
        self.txn.abort()
    }

    /// Set a posting using the statement's readability at the time of the edit.
    ///
    /// `row` must be the statement row currently stored in this transaction.
    /// For posting cleanup after physical removal, supply its key fields in
    /// an unreadable row image.
    pub fn set_statement_evidence(
        &self,
        row: &StatementMetadata,
        memory: [u8; 16],
        present: bool,
    ) -> Result<(), StorageError> {
        let result = (|| {
            let mut index = self
                .txn
                .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                .map_err(storage_error)?;
            let key = statement_evidence_key(row, memory);
            if index.get(key)?.is_some() == present {
                return Ok(());
            }
            if row.is_readable() {
                if let Some(identity) = self.count_identity(row.scope())? {
                    self.adjust_statement_count(
                        row.scope(),
                        identity,
                        memory,
                        if present { 1 } else { -1 },
                    )?;
                }
            }
            if present {
                index.insert(key, ())?;
            } else {
                index.remove(key)?;
            }
            self.record_statement_change(row);
            #[cfg(target_os = "linux")]
            if let Some(advance) = &self.generation_terms {
                if row.scope() == advance.scope {
                    advance
                        .facts
                        .borrow_mut()
                        .entry(row.statement_id())
                        .or_default()
                        .insert(MemoryId::from_be_bytes(memory));
                }
            }
            Ok(())
        })();
        result.inspect_err(|_| self.failed.set(true))
    }

    fn count_identity(&self, scope: RowScope) -> Result<Option<SpaceIdentity>, StorageError> {
        let Some(identity) = records_identity(&self.txn)? else {
            return Ok(None);
        };
        let spaces = self.txn.open_table(SPACES_TABLE).map_err(storage_error)?;
        if identity.space() != scope.space()
            || spaces
                .get(space_key(scope.namespace_id, scope.space_id_bytes))?
                .is_none()
        {
            return Err(storage_error(StatementCountError::Scope));
        }
        Ok(Some(identity))
    }

    fn adjust_statement_count(
        &self,
        scope: RowScope,
        identity: SpaceIdentity,
        memory: [u8; 16],
        delta: i64,
    ) -> Result<(), StorageError> {
        apply_memory_count_delta(
            &self.txn,
            scope,
            identity,
            MemoryId::from_be_bytes(memory),
            MemoryCountDelta::new(delta, 0, 0, 0, 0),
        )
        .map_err(storage_error)
    }

    // Posting edits precede the row's readability transition.
    fn maintain_evidence(
        &self,
        before: Option<&StatementMetadata>,
        after: Option<&StatementMetadata>,
    ) -> Result<(), StorageError> {
        let was_readable = before.is_some_and(StatementMetadata::is_readable);
        let is_readable = after.is_some_and(StatementMetadata::is_readable);
        if was_readable == is_readable {
            return Ok(());
        }
        let Some(row) = after.or(before) else {
            return Ok(());
        };
        if row.evidence_inline.is_empty() && row.evidence_overflow_id_bytes.is_none() {
            return Ok(());
        }
        let Some(identity) = self.count_identity(row.scope())? else {
            return Ok(());
        };
        let memories: BTreeSet<_> = if let Some(id) = row.evidence_overflow_id_bytes {
            let overflow = self
                .txn
                .open_table(EVIDENCE_OVERFLOW_TABLE)
                .map_err(storage_error)?;
            let entry = overflow
                .get(evidence_overflow_key(row.scope(), id))?
                .ok_or_else(|| {
                    storage_error(StatementCountError::MissingOverflow {
                        statement: row.statement_id_bytes,
                    })
                })?;
            entry.value().memory_ids.into_iter().collect()
        } else {
            row.evidence_inline
                .iter()
                .map(|entry| entry.memory_id_bytes)
                .collect()
        };
        let index = self
            .txn
            .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
            .map_err(storage_error)?;
        for memory in memories {
            if index.get(statement_evidence_key(row, memory))?.is_none() {
                continue;
            }
            self.adjust_statement_count(
                row.scope(),
                identity,
                memory,
                if is_readable { 1 } else { -1 },
            )?;
        }
        Ok(())
    }

    fn maintain(
        &self,
        before: Option<StatementMetadata>,
        after: Option<&StatementMetadata>,
    ) -> Result<(), StorageError> {
        let Some(maintainers) = &self.maintainers else {
            return Ok(());
        };
        let change = StatementChange {
            before,
            after: after.cloned(),
        };
        for maintainer in &maintainers.transactional {
            maintainer.maintain(&self.txn, &change)?;
        }
        if !maintainers.resident.is_empty() {
            let mut pending = self.resident.borrow_mut();
            pending
                .get_or_insert_with(|| ResidentStatementChanges::Changes(Vec::new()))
                .push(change, maintainers.change_limit);
        }
        Ok(())
    }
}

fn storage_error(error: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> StorageError {
    StorageError::Io(std::io::Error::other(error))
}

impl Deref for StatementWriteTransaction {
    type Target = WriteTransaction;

    fn deref(&self) -> &Self::Target {
        &self.txn
    }
}

impl ResidentStatementChanges {
    fn push(&mut self, change: StatementChange, limit: usize) {
        if let Self::Changes(changes) = self {
            if changes.len() < limit {
                changes.push(change);
                return;
            }
            let changes = std::mem::take(changes);
            *self = Self::InvalidateScopes(HashSet::new());
            for prior in &changes {
                self.add_scopes(prior, limit);
            }
        }
        self.add_scopes(&change, limit);
    }

    fn add_scopes(&mut self, change: &StatementChange, limit: usize) {
        let Self::InvalidateScopes(scopes) = self else {
            return;
        };
        for row in [change.before(), change.after()].into_iter().flatten() {
            let scope = row.scope();
            if !scopes.contains(&scope) {
                if scopes.len() == limit.max(1) {
                    *self = Self::InvalidateAll;
                    return;
                }
                scopes.insert(scope);
            }
        }
    }
}

const STATEMENTS_TABLE: TableDefinition<'static, [u8; 16], StatementMetadata> =
    TableDefinition::new("statements");

pub fn statement_snapshot(
    txn: &ReadTransaction,
) -> Result<ReadOnlyTable<[u8; 16], StatementMetadata>, TableError> {
    txn.open_table(STATEMENTS_TABLE)
}

pub trait OpenStatementRows {
    fn open_statement_rows(
        &self,
    ) -> Result<impl ReadableTable<[u8; 16], StatementMetadata>, TableError>;
}

impl OpenStatementRows for ReadTransaction {
    fn open_statement_rows(
        &self,
    ) -> Result<impl ReadableTable<[u8; 16], StatementMetadata>, TableError> {
        statement_snapshot(self)
    }
}

impl OpenStatementRows for WriteTransaction {
    fn open_statement_rows(
        &self,
    ) -> Result<impl ReadableTable<[u8; 16], StatementMetadata>, TableError> {
        self.open_table(STATEMENTS_TABLE)
    }
}

pub fn materialize_statement_rows(txn: &WriteTransaction) -> Result<(), TableError> {
    txn.open_table(STATEMENTS_TABLE).map(drop)
}

pub struct StatementRowWriter<'txn> {
    txn: &'txn StatementWriteTransaction,
    rows: Table<'txn, [u8; 16], StatementMetadata>,
}

impl StatementWriteTransaction {
    pub fn open_statement_rows_mut(&self) -> Result<StatementRowWriter<'_>, TableError> {
        Ok(StatementRowWriter {
            txn: self,
            rows: self.open_table(STATEMENTS_TABLE)?,
        })
    }
}

impl StatementRowWriter<'_> {
    pub fn get(
        &self,
        key: impl std::borrow::Borrow<[u8; 16]>,
    ) -> Result<Option<AccessGuard<'_, StatementMetadata>>, StorageError> {
        self.rows.get(key)
    }

    pub fn put_graph_row(
        &mut self,
        key: &[u8; 16],
        row: &StatementMetadata,
    ) -> Result<(), StorageError> {
        let result = (|| {
            if decode_object(&row.object_blob).is_none() {
                return Err(UndecodableObject::storage_error(row.statement_id_bytes));
            }
            if row.statement_id_bytes != *key {
                return Err(storage_error(RecordPublicationError::StatementIdentity));
            }
            let before = self.rows.insert(key, row)?.map(|previous| previous.value());
            if self.txn.purpose.get() == WritePurpose::StatementVersion
                && before.as_ref() != Some(row)
            {
                if before
                    .as_ref()
                    .is_some_and(|previous| previous.scope() != row.scope())
                {
                    return Err(storage_error(RecordPublicationError::MixedScope));
                }
                self.txn.track_statement_version(key)?;
            }
            self.txn.record_statement_change(row);
            self.txn.maintain_evidence(before.as_ref(), Some(row))?;
            crate::set_members::refile_statement(self.txn, before.as_ref(), Some(row))?;
            crate::tables::statement::refile_stated_by(self.txn, before.as_ref(), Some(row))?;
            maintain_put(self.txn, before.as_ref(), row)?;
            self.txn.maintain(before, Some(row))
        })();
        result.inspect_err(|_| self.txn.failed.set(true))
    }

    pub fn remove_graph_row(&mut self, key: &[u8; 16]) -> Result<(), StorageError> {
        let result = (|| {
            let before = self.rows.get(key)?.map(|previous| previous.value());
            if let Some(before) = before {
                if self.txn.purpose.get() == WritePurpose::StatementVersion {
                    return Err(storage_error(RecordPublicationError::TrackedRemoval));
                }
                self.txn.maintain_evidence(Some(&before), None)?;
                self.rows.remove(key)?;
                self.txn.record_statement_change(&before);
                crate::set_members::refile_statement(self.txn, Some(&before), None)?;
                crate::tables::statement::refile_stated_by(self.txn, Some(&before), None)?;
                maintain_remove(self.txn, Some(&before))?;
                self.txn.maintain(Some(before), None)?;
            }
            Ok(())
        })();
        result.inspect_err(|_| self.txn.failed.set(true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::statement::resolve::polarity_to_byte;
    use crate::tables::statement::metadata_from_statement;
    use crate::MetadataDb;
    use brain_core::{
        EvidenceRef, ExtractorId, MemoryId, Polarity, PredicateId, Statement, StatementId,
        StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
    };
    use redb::ReadableTableMetadata;
    use std::sync::Mutex;

    #[test]
    fn record_cutoff_includes_publications_without_row_images() {
        use crate::VersionRead;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.redb");
        let db = MetadataDb::open(&path).unwrap();
        let scope = RowScope::from_bytes(1, [1; 16]);
        let neighbors = [
            RowScope::from_bytes(2, scope.space_id_bytes),
            RowScope::from_bytes(scope.namespace_id, [2; 16]),
        ];
        let first = db.statement_write_txn().unwrap();
        first
            .stage_record_publication(scope, Lsn(4), 0, 10)
            .unwrap();
        first.commit().unwrap();
        let pinned = db.read_txn().unwrap();

        let batch = db.statement_write_txn().unwrap();
        batch
            .stage_record_publication(scope, Lsn(5), 0, 20)
            .unwrap();
        batch
            .stage_record_publication(scope, Lsn(5), 2, 20)
            .unwrap();
        batch.commit().unwrap();
        for neighbor in neighbors {
            let txn = db.statement_write_txn().unwrap();
            txn.stage_record_publication(neighbor, Lsn(6), 0, 19)
                .unwrap();
            txn.commit().unwrap();
        }

        let pinned_head = VersionRead::open(&pinned, scope, None).unwrap().record();
        drop(pinned);
        drop(db);
        let reopened = MetadataDb::open(&path).unwrap();
        let read = reopened.read_txn().unwrap();
        let cutoff = |scope, at| VersionRead::open(&read, scope, Some(at)).unwrap().record();
        assert_eq!(cutoff(scope, 9), None);
        assert_eq!(cutoff(scope, 10), Some(RecordStamp::new(10, 4, 0)));
        assert_eq!(cutoff(scope, 19), pinned_head);
        assert_eq!(cutoff(scope, 20), Some(RecordStamp::new(20, 5, 2)));
        assert_eq!(pinned_head, Some(RecordStamp::new(10, 4, 0)));
        for neighbor in neighbors {
            assert_eq!(cutoff(neighbor, 18), None);
            assert_eq!(cutoff(neighbor, 20), Some(RecordStamp::new(19, 6, 0)));
        }
    }

    #[test]
    fn record_cutoff_excludes_aborted_and_clock_only_frames() {
        use crate::VersionRead;

        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let scope = RowScope::from_bytes(1, [1; 16]);
        let first = db.statement_write_txn().unwrap();
        first
            .stage_record_publication(scope, Lsn(1), 0, 10)
            .unwrap();
        first.commit().unwrap();
        let aborted = db.statement_write_txn().unwrap();
        aborted
            .stage_record_publication(scope, Lsn(2), 0, 40)
            .unwrap();
        aborted.abort().unwrap();
        db.statement_write_txn()
            .unwrap()
            .commit_empty_record_frame(scope, Lsn(3), 30)
            .unwrap();

        let read = db.read_txn().unwrap();
        let version = VersionRead::open(&read, scope, None).unwrap();
        assert_eq!(version.record(), Some(RecordStamp::new(10, 1, 0)));

        let next = db.statement_write_txn().unwrap();
        assert_eq!(
            next.stage_record_publication(scope, Lsn(4), 0, 20).unwrap(),
            30
        );
        next.commit().unwrap();
        let read = db.read_txn().unwrap();
        let cutoff = |at| VersionRead::open(&read, scope, Some(at)).unwrap().record();
        assert_eq!(cutoff(29), Some(RecordStamp::new(10, 1, 0)));
        assert_eq!(cutoff(30), Some(RecordStamp::new(30, 4, 0)));
        assert_eq!(cutoff(40), Some(RecordStamp::new(30, 4, 0)));
    }

    #[test]
    fn publication_retention_keeps_the_cutoff_anchor() {
        use std::num::{NonZeroU32, NonZeroU64};

        use crate::{VersionRead, VersionStoreError};

        let dir = tempfile::tempdir().unwrap();
        let retention = HistoryRetention::new(NonZeroU32::MIN, NonZeroU64::new(10).unwrap());
        let db = MetadataDb::open(dir.path().join("records.redb"))
            .unwrap()
            .with_history_retention(retention);
        let scope = RowScope::from_bytes(1, [1; 16]);
        for (lsn, at) in [8, 9, 12, 30].into_iter().enumerate() {
            let txn = db.statement_write_txn().unwrap();
            txn.stage_record_publication(scope, Lsn(lsn as u64 + 1), 0, at)
                .unwrap();
            txn.commit().unwrap();
        }
        let longer = HistoryRetention::new(NonZeroU32::MIN, NonZeroU64::new(18).unwrap());
        let db = db.with_history_retention(longer);
        let txn = db.statement_write_txn().unwrap();
        txn.stage_record_publication(scope, Lsn(5), 0, 31).unwrap();
        txn.commit().unwrap();

        let read = db.read_txn().unwrap();
        assert!(matches!(
            VersionRead::open(&read, scope, Some(19)),
            Err(VersionStoreError::BeforeFloor {
                cutoff: 19,
                floor: 20
            })
        ));
        let anchor = VersionRead::open(&read, scope, Some(20)).unwrap();
        assert_eq!(anchor.record(), Some(RecordStamp::new(12, 3, 0)));
        let head = VersionRead::open(&read, scope, None).unwrap();
        assert_eq!(head.record(), Some(RecordStamp::new(31, 5, 0)));
    }

    const POSTINGS: TableDefinition<'static, [u8; 16], u32> =
        TableDefinition::new("statement_maintenance_test_postings");

    const REFUSED_PREDICATE: u32 = 2;

    struct Postings;

    impl StatementIndexMaintainer for Postings {
        fn maintain(
            &self,
            txn: &WriteTransaction,
            change: &StatementChange,
        ) -> Result<(), StorageError> {
            let mut postings = txn
                .open_table(POSTINGS)
                .map_err(|error| StorageError::Io(std::io::Error::other(error)))?;
            if let Some(before) = change.before() {
                postings.remove(before.statement_id_bytes)?;
            }
            if let Some(after) = change.after() {
                postings.insert(after.statement_id_bytes, after.predicate_id)?;
                if after.predicate_id == REFUSED_PREDICATE {
                    return Err(StorageError::Io(std::io::Error::other("posting refused")));
                }
            }
            Ok(())
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Publication {
        Rows(Vec<[u8; 16]>),
        Invalidated(HashSet<RowScope>),
        InvalidatedAll,
    }

    struct ObserveCommit {
        db: std::sync::Weak<MetadataDb>,
        publications: Arc<Mutex<Vec<Publication>>>,
    }

    impl ResidentStatementIndexMaintainer for ObserveCommit {
        fn committed(&self, changes: &ResidentStatementChanges) {
            let db = self.db.upgrade().unwrap();
            let snapshot = db.read_txn().unwrap();
            let postings = snapshot.open_table(POSTINGS).unwrap();
            let publication = match changes {
                ResidentStatementChanges::Changes(changes) => Publication::Rows(
                    changes
                        .iter()
                        .map(|change| {
                            let row = change.after().unwrap();
                            assert_eq!(
                                postings
                                    .get(row.statement_id_bytes)
                                    .unwrap()
                                    .unwrap()
                                    .value(),
                                row.predicate_id
                            );
                            row.statement_id_bytes
                        })
                        .collect(),
                ),
                ResidentStatementChanges::InvalidateScopes(scopes) => {
                    assert!(!postings.is_empty().unwrap());
                    Publication::Invalidated(scopes.clone())
                }
                ResidentStatementChanges::InvalidateAll => Publication::InvalidatedAll,
            };
            self.publications.lock().unwrap().push(publication);
        }
    }

    fn fixture(
        limit: usize,
    ) -> (
        tempfile::TempDir,
        Arc<MetadataDb>,
        Arc<Mutex<Vec<Publication>>>,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let publications = Arc::new(Mutex::new(Vec::new()));
        let db = Arc::new_cyclic(|db_ref| {
            db.with_statement_maintainers(Arc::new(StatementMaintainers::new(
                vec![Arc::new(Postings)],
                vec![Arc::new(ObserveCommit {
                    db: db_ref.clone(),
                    publications: publications.clone(),
                })],
                limit,
            )))
        });
        (dir, db, publications)
    }

    fn row() -> StatementMetadata {
        let row = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Memory(MemoryId::from_raw(1)),
            PredicateId::from(1),
            StatementObject::Value(StatementValue::Text("claim".into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1,
            1,
        );
        metadata_from_statement(&row, RowScope::from_bytes(0, [2; 16]))
    }

    fn put(txn: &StatementWriteTransaction, row: &StatementMetadata) {
        txn.open_statement_rows_mut()
            .unwrap()
            .put_graph_row(&row.statement_id_bytes, row)
            .unwrap();
    }

    #[test]
    fn a_statement_row_whose_object_does_not_decode_is_never_written() {
        let (_dir, db, _) = fixture(2);
        let mut row = row();
        row.polarity = polarity_to_byte(Polarity::Denied);
        row.object_blob = b"garbage".to_vec();
        let id = row.statement_id_bytes;

        let txn = db.statement_write_txn().unwrap();
        {
            let mut rows = txn.open_statement_rows_mut().unwrap();
            let error = rows.put_graph_row(&id, &row).unwrap_err();
            let StorageError::Io(cause) = error else {
                panic!("expected storage I/O error, got {error:?}");
            };
            let undecodable = cause
                .get_ref()
                .and_then(|source| source.downcast_ref::<UndecodableObject>())
                .unwrap();
            assert_eq!(undecodable.statement, id);
            assert!(rows.get(id).unwrap().is_none());
        }
        assert!(matches!(
            txn.commit(),
            Err(CommitError::TransactionPoisoned)
        ));
        let snapshot = db.read_txn().unwrap();
        assert!(statement_snapshot(&snapshot)
            .unwrap()
            .get(id)
            .unwrap()
            .is_none());
    }

    #[cfg(not(miri))]
    #[test]
    fn memories_count_statements_missing_overflow_refuses() {
        use crate::cascade::statement_cascade_overflow_tests::{
            assert_statement_counts, count_fixture, statement_row,
        };
        use crate::statement::{statement_retract, StatementOpError};
        use brain_core::TombstoneReason;

        let (_dir, db, identity, memories, id) = count_fixture(12);
        let row = statement_row(&db, id);
        let overflow = row.evidence_overflow_id_bytes.unwrap();
        assert_statement_counts(&db, identity, &memories, |_| 1);

        let txn = db.write_txn().unwrap();
        assert!(txn
            .open_table(EVIDENCE_OVERFLOW_TABLE)
            .unwrap()
            .remove(evidence_overflow_key(row.scope(), overflow))
            .unwrap()
            .is_some());
        txn.commit().unwrap();

        let txn = db.statement_write_txn().unwrap();
        let error = statement_retract(&txn, id, TombstoneReason::Retract, 2).unwrap_err();
        let StatementOpError::Storage(StorageError::Io(cause)) = error else {
            panic!("expected storage I/O error, got {error:?}");
        };
        assert!(matches!(
            cause.get_ref().and_then(|source| source.downcast_ref::<StatementCountError>()),
            Some(StatementCountError::MissingOverflow { statement }) if *statement == id.to_bytes()
        ));
        assert!(matches!(
            txn.commit(),
            Err(CommitError::TransactionPoisoned)
        ));
        assert!(statement_row(&db, id).is_readable());
        assert_statement_counts(&db, identity, &memories, |_| 1);
    }

    #[test]
    fn resident_statement_changes_follow_commit_not_abort() {
        let (_dir, db, publications) = fixture(2);
        let first = row();
        let second = row();
        let txn = db.statement_write_txn().unwrap();
        put(&txn, &first);
        put(&txn, &second);
        assert!(publications.lock().unwrap().is_empty());
        txn.commit().unwrap();
        let aborted = row();
        let txn = db.statement_write_txn().unwrap();
        put(&txn, &aborted);
        txn.abort().unwrap();

        let mut refused = row();
        refused.predicate_id = REFUSED_PREDICATE;
        let txn = db.statement_write_txn().unwrap();
        assert!(txn
            .open_statement_rows_mut()
            .unwrap()
            .put_graph_row(&refused.statement_id_bytes, &refused)
            .is_err());
        assert!(matches!(
            txn.commit(),
            Err(CommitError::TransactionPoisoned)
        ));

        assert_eq!(
            *publications.lock().unwrap(),
            [Publication::Rows(vec![
                first.statement_id_bytes,
                second.statement_id_bytes
            ])]
        );
        let snapshot = db.read_txn().unwrap();
        let postings = snapshot.open_table(POSTINGS).unwrap();
        assert!(postings.get(aborted.statement_id_bytes).unwrap().is_none());
        assert!(postings.get(refused.statement_id_bytes).unwrap().is_none());
        let rows = statement_snapshot(&snapshot).unwrap();
        assert!(rows.get(refused.statement_id_bytes).unwrap().is_none());
    }

    #[test]
    fn oversized_statement_change_set_invalidates_instead_of_refusing() {
        for size in [2, 8] {
            let (_dir, db, publications) = fixture(1);
            let inserted: Vec<_> = (0..size).map(|_| row()).collect();
            let txn = db.statement_write_txn().unwrap();
            for row in &inserted {
                put(&txn, row);
            }
            txn.commit().unwrap();

            assert_eq!(
                *publications.lock().unwrap(),
                [Publication::Invalidated(HashSet::from([
                    inserted[0].scope()
                ]))]
            );
            let snapshot = db.read_txn().unwrap();
            let rows = statement_snapshot(&snapshot).unwrap();
            for row in &inserted {
                assert!(rows.get(row.statement_id_bytes).unwrap().is_some());
            }
        }
    }
}
