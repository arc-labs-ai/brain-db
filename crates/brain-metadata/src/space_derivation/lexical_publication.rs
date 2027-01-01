//! A space's pending lexical changes: every committed change its statement
//! documents must follow, from the change's commit until the documents match
//! the records.
//!
//! A change names its subject — a source memory or a fact — and the LSN that
//! changed it, and is recorded in the transaction that commits the change, so
//! a change the statement indexer never received outlives a crash. Changes
//! are keyed by LSN and subject, so a generation's pending changes are read
//! in commit order without reading any other row.
//!
//! A change is published by projecting its subject's documents from the
//! records as they stand at publication: every document the subject still
//! projects is written and every one it no longer projects is removed.
//! Publishing a change twice, or an older change after a newer one, leaves
//! exactly the documents the records project.
//!
//! A derivation's change carries its write's LexicalPublication obligation:
//! publishing it completes the obligation, and after
//! [`MAX_LEXICAL_PUBLICATION_ATTEMPTS`] failed attempts the obligation fails
//! and the write halts. A change whose obligation the write closed another way
//! is removed when it is next touched. A change with no obligation — a FORGET
//! or a restore — is removed once published; after the same number of failed
//! attempts it is abandoned, and the space's statement index lags its records
//! until a rebuild reconstructs it.
//!
//! A source's memory document carries its derived texts
//! ([`source_derived_texts`]) beside its own words: the questions it answers,
//! the classes of the entities its live facts bind and the words of those
//! facts' relations. A forgotten source has none.

use brain_core::{
    EntityId, EntityTypeId, MemoryId, PredicateId, Statement, StatementId, StatementObject,
    SubjectRef,
};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{
    ReadTransaction, ReadableTable, ReadableTableMetadata, TableDefinition, WriteTransaction,
};

use super::SpaceDerivationError;
use crate::schema::predicate::predicate_surface;
use crate::space_settlement::{
    apply_transition, obligation_is_open, FailureCause, Obligation, OperationKey, OperationKind,
    ProgressChange, ReportedStage, SettlementError, SpaceSettlement, Stage, Transition, WriteKey,
};
use crate::tables::entity::ENTITIES_TABLE;
use crate::tables::entity_class::{entity_classes_bounds, CLASSES_BY_ENTITY_TABLE};
use crate::tables::entity_mention::SubjectDataKeys;
use crate::tables::entity_type::ENTITY_TYPES_TABLE;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::predicate::PREDICATES_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    statement_from_metadata, OpenStatementRows, StatementMetadata, STATEMENTS_BY_EVIDENCE_TABLE,
};

#[cfg(target_os = "linux")]
use {
    crate::{
        tables::{
            entity_class::GenerationTermSources,
            lexical_postings::{
                answered_question_terms, apply_generation_term_deltas,
                generation_terms_can_advance, invalidate_generation_term_coverage,
                native_body_terms, record_generation_term_basis, written_answered_question_terms,
                GenerationTermContribution, GenerationTermDelta, GenerationTermRebuild,
                LexicalTermKey, TermDigest, LEXICAL_FORWARD_TABLE,
            },
            memory::{decode_memory_row, RAW_MEMORIES_TABLE},
            memory_payload::TextReader,
            statement::{
                statement_evidence_key, STATEMENTS_BY_OBJECT_ENTITY_TABLE,
                STATEMENTS_BY_SUBJECT_TABLE,
            },
        },
        LexicalAnalyzer,
    },
    std::collections::{BTreeMap, BTreeSet},
};

/// `(lsn, subject kind, subject id)`.
type ChangeKey = (u64, u8, [u8; 16]);
/// `(obligation, failed attempts)`; the obligation is `(root lsn, root
/// member, derivation progress member)`.
type ChangeRow = (Option<(u64, u32, u32)>, u32);

const PENDING_CHANGES: TableDefinition<ChangeKey, ChangeRow> =
    TableDefinition::new("__space_lexical_changes");

const SOURCE: u8 = 0;
const FACT: u8 = 1;

/// Failed attempts a lexical change gets: the number of apply attempts
/// extraction gives a memory.
pub const MAX_LEXICAL_PUBLICATION_ATTEMPTS: u32 = super::MAX_BACKFILL_ATTEMPTS;

/// What a lexical change makes match the records.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LexicalSubject {
    /// Every statement document of one source memory: its derived documents
    /// and the facts it evidences.
    Source(MemoryId),
    /// One fact's document.
    Fact(StatementId),
}

impl LexicalSubject {
    fn parts(self) -> (u8, [u8; 16]) {
        match self {
            Self::Source(memory) => (SOURCE, memory.to_be_bytes()),
            Self::Fact(statement) => (FACT, statement.to_bytes()),
        }
    }

    fn from_parts(kind: u8, id: [u8; 16]) -> Result<Self, SettlementError> {
        match kind {
            SOURCE => Ok(Self::Source(MemoryId::from_be_bytes(id))),
            FACT => Ok(Self::Fact(StatementId::from_bytes(id))),
            _ => Err(SettlementError::Inconsistent),
        }
    }
}

/// One pending lexical change: `subject` as the commit at `lsn` left it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PendingLexicalChange {
    lsn: Lsn,
    subject: LexicalSubject,
}

impl PendingLexicalChange {
    pub fn new(lsn: Lsn, subject: LexicalSubject) -> Self {
        Self { lsn, subject }
    }

    pub fn lsn(self) -> Lsn {
        self.lsn
    }

    pub fn subject(self) -> LexicalSubject {
        self.subject
    }

    fn key(self) -> ChangeKey {
        let (kind, id) = self.subject.parts();
        (self.lsn.raw(), kind, id)
    }

    fn from_key((lsn, kind, id): ChangeKey) -> Result<Self, SettlementError> {
        Ok(Self {
            lsn: Lsn(lsn),
            subject: LexicalSubject::from_parts(kind, id)?,
        })
    }
}

/// What a failed lexical change attempt left behind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LexicalChangeFailure {
    /// The change is queued again; `attempt` attempts have failed.
    Retrying { attempt: u32 },
    /// The attempts are exhausted: the change's LexicalPublication obligation
    /// failed and its write halts once its other stages drain.
    Failed,
    /// The attempts are exhausted and the change has no obligation: it is
    /// dropped, and the space's statement index lags its records until a
    /// rebuild.
    Abandoned,
    /// The change was already published or closed; nothing changed.
    Closed,
}

/// The LexicalPublication obligation a derivation's change closes.
#[derive(Clone, Copy)]
struct Publication {
    memory: MemoryId,
    root: WriteKey,
    progress_member: u32,
}

impl Publication {
    fn obligation(self, lsn: Lsn) -> Obligation {
        Obligation::new(
            Stage::LexicalPublication,
            self.memory.to_be_bytes(),
            lsn.raw(),
        )
    }

    /// Start attempt `attempts + 1` of the obligation and end it with
    /// `outcome`.
    fn attempt(
        self,
        txn: &WriteTransaction,
        lsn: Lsn,
        attempts: u32,
        outcome: ProgressChange,
        at_unix_nanos: u64,
    ) -> Result<(), SettlementError> {
        // Two steps per attempt: its start and its outcome.
        let first = attempts.checked_mul(2).ok_or(SettlementError::Overflow)?;
        let operation = OperationKey::new(
            lsn.raw(),
            OperationKind::LexicalPublication,
            self.progress_member,
        );
        for (step, change) in [
            (first, ProgressChange::Start(self.obligation(lsn))),
            (first + 1, outcome),
        ] {
            apply_transition(
                txn,
                Transition::new(operation.step(step), self.root, change)
                    .with_event_time(at_unix_nanos),
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Pending {
    change: PendingLexicalChange,
    publication: Option<Publication>,
    attempts: u32,
}

impl Pending {
    fn row(self) -> ChangeRow {
        (
            self.publication.map(|publication| {
                (
                    publication.root.lsn(),
                    publication.root.member(),
                    publication.progress_member,
                )
            }),
            self.attempts,
        )
    }
}

/// Records the lexical publication the derivation progress member `operation`
/// left open for `memory`'s write `root`. Called in the derivation's commit;
/// replaying that commit keeps the attempts already recorded.
pub fn track(
    txn: &WriteTransaction,
    root: WriteKey,
    memory: MemoryId,
    operation: OperationKey,
) -> Result<(), SettlementError> {
    let lsn = Lsn(operation.record_lsn());
    let publication = Publication {
        memory,
        root,
        progress_member: operation.member(),
    };
    if obligation_is_open(txn, root, publication.obligation(lsn))? {
        insert_absent(
            txn,
            Pending {
                change: PendingLexicalChange::new(lsn, LexicalSubject::Source(memory)),
                publication: Some(publication),
                attempts: 0,
            },
        )?;
    }
    Ok(())
}

/// Records `change`, which no obligation waits on. Called in the transaction
/// that commits the change; replaying that commit keeps the attempts already
/// recorded.
pub fn track_lexical_change(
    txn: &WriteTransaction,
    change: PendingLexicalChange,
) -> Result<(), SettlementError> {
    insert_absent(
        txn,
        Pending {
            change,
            publication: None,
            attempts: 0,
        },
    )
}

fn insert_absent(txn: &WriteTransaction, pending: Pending) -> Result<(), SettlementError> {
    let mut table = txn.open_table(PENDING_CHANGES)?;
    if table.get(pending.change.key())?.is_none() {
        table.insert(pending.change.key(), pending.row())?;
    }
    Ok(())
}

/// The pending `change`, if it is still owed. A change whose obligation
/// closed is removed.
fn pending(
    txn: &WriteTransaction,
    change: PendingLexicalChange,
) -> Result<Option<Pending>, SettlementError> {
    let mut table = txn.open_table(PENDING_CHANGES)?;
    let Some((obligation, attempts)) = table.get(change.key())?.map(|row| row.value()) else {
        return Ok(None);
    };
    let publication = match (obligation, change.subject) {
        (None, _) => None,
        (Some((root_lsn, root_member, progress_member)), LexicalSubject::Source(memory)) => {
            Some(Publication {
                memory,
                root: WriteKey::new(root_lsn, root_member),
                progress_member,
            })
        }
        (Some(_), LexicalSubject::Fact(_)) => return Err(SettlementError::Inconsistent),
    };
    if let Some(publication) = publication {
        if !obligation_is_open(txn, publication.root, publication.obligation(change.lsn))? {
            table.remove(change.key())?;
            return Ok(None);
        }
    }
    Ok(Some(Pending {
        change,
        publication,
        attempts,
    }))
}

/// Completes `change`, its subject's `count` documents now matching the
/// records. A change no longer owed — already completed, failed, or never
/// tracked, as when a settled memory is re-derived — is no change.
pub fn complete_lexical_change(
    txn: &WriteTransaction,
    change: PendingLexicalChange,
    count: u64,
    at_unix_nanos: u64,
) -> Result<(), SettlementError> {
    let Some(pending) = pending(txn, change)? else {
        return Ok(());
    };
    txn.open_table(PENDING_CHANGES)?.remove(change.key())?;
    match pending.publication {
        Some(publication) => publication.attempt(
            txn,
            change.lsn,
            pending.attempts,
            ProgressChange::Complete {
                obligation: publication.obligation(change.lsn),
                count,
                extracted: None,
                successors: Vec::new(),
            },
            at_unix_nanos,
        ),
        None => Ok(()),
    }
}

/// Records one failed attempt to publish `change`. The change is queued again
/// (`Retrying`) until [`MAX_LEXICAL_PUBLICATION_ATTEMPTS`] attempts have
/// failed; the last one fails its obligation with
/// [`FailureCause::PublicationFailed`], or abandons a change with none.
pub fn fail_lexical_change(
    txn: &WriteTransaction,
    change: PendingLexicalChange,
    at_unix_nanos: u64,
) -> Result<LexicalChangeFailure, SettlementError> {
    let Some(pending) = pending(txn, change)? else {
        return Ok(LexicalChangeFailure::Closed);
    };
    let attempt = pending
        .attempts
        .checked_add(1)
        .ok_or(SettlementError::Overflow)?;
    let mut table = txn.open_table(PENDING_CHANGES)?;
    if attempt >= MAX_LEXICAL_PUBLICATION_ATTEMPTS {
        table.remove(change.key())?;
        drop(table);
        let Some(publication) = pending.publication else {
            return Ok(LexicalChangeFailure::Abandoned);
        };
        publication.attempt(
            txn,
            change.lsn,
            pending.attempts,
            ProgressChange::Fail {
                obligation: publication.obligation(change.lsn),
                cause: FailureCause::PublicationFailed,
            },
            at_unix_nanos,
        )?;
        return Ok(LexicalChangeFailure::Failed);
    }
    table.insert(
        change.key(),
        Pending {
            attempts: attempt,
            ..pending
        }
        .row(),
    )?;
    drop(table);
    if let Some(publication) = pending.publication {
        publication.attempt(
            txn,
            change.lsn,
            pending.attempts,
            ProgressChange::Retry(publication.obligation(change.lsn)),
            at_unix_nanos,
        )?;
    }
    Ok(LexicalChangeFailure::Retrying { attempt })
}

/// Count the space's pending changes from table metadata without visiting rows.
pub fn pending_lexical_change_count(txn: &ReadTransaction) -> Result<u64, SettlementError> {
    match txn.open_table(PENDING_CHANGES) {
        Ok(table) => Ok(table.len()?),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(0),
        Err(error) => Err(error.into()),
    }
}

/// The lexical publication the space still owes: every pending change, whether
/// a write's obligation waits on it or not — an authored fact, an edit, a
/// FORGET or a restore is owed as much as a derivation — and never fewer than
/// the writes whose lexical publication obligation `settlement` holds open.
/// Zero means no change is left for this process or a later boot to publish
/// into the space's statement index. Counted from table metadata.
pub fn lexical_publication_pending(
    txn: &ReadTransaction,
    settlement: &SpaceSettlement,
) -> Result<u64, SettlementError> {
    let obligations = settlement
        .counts(ReportedStage::LexicalPublication)
        .pending();
    Ok(obligations.max(pending_lexical_change_count(txn)?))
}

/// Up to `limit` pending lexical changes committed before `before`, in commit
/// order, starting after `after`.
pub fn pending_lexical_changes(
    txn: &ReadTransaction,
    after: Option<PendingLexicalChange>,
    before: Lsn,
    limit: usize,
) -> Result<Vec<PendingLexicalChange>, SettlementError> {
    let table = match txn.open_table(PENDING_CHANGES) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let end = (before.raw(), 0, [0; 16]);
    let rows = match after {
        Some(after) => table.range((
            std::ops::Bound::Excluded(after.key()),
            std::ops::Bound::Excluded(end),
        ))?,
        None => table.range(..end)?,
    };
    let mut pending = Vec::new();
    for row in rows.take(limit) {
        pending.push(PendingLexicalChange::from_key(row?.0.value())?);
    }
    Ok(pending)
}

/// The statements `memory` evidences in `scope`: the facts a lexical
/// publication of `memory` makes searchable.
pub fn memory_evidenced_statements(
    txn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<Vec<StatementId>, SettlementError> {
    evidenced_statements(txn, scope, memory)
}

fn evidenced_statements(
    txn: &impl LexicalSnapshot,
    scope: RowScope,
    memory: MemoryId,
) -> Result<Vec<StatementId>, SettlementError> {
    let Some(table) = txn.table(STATEMENTS_BY_EVIDENCE_TABLE)? else {
        return Ok(Vec::new());
    };
    let (lo, hi) = evidence_range(scope, memory);
    let mut statements = Vec::new();
    for row in table.range(lo..=hi)? {
        statements.push(StatementId::from_bytes(row?.0.value().3));
    }
    Ok(statements)
}

fn evidence_range(
    scope: RowScope,
    memory: MemoryId,
) -> (
    crate::tables::statement::StatementEvidenceKey,
    crate::tables::statement::StatementEvidenceKey,
) {
    let key = |id| {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            memory.to_be_bytes(),
            id,
        )
    };
    (key([0; 16]), key([u8::MAX; 16]))
}

impl StatementMetadata {
    /// Whether this fact can supply words to the memories it evidences.
    #[must_use]
    pub fn contributes_to_memory_document(&self) -> bool {
        self.is_current() && self.is_readable()
    }
}

/// What a source's derivation states about it beyond its own words, in the
/// order it is read: the text of each answered question, then the class of
/// each entity its live facts bind and the words of each of their relations,
/// once each.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SourceDerivedTexts {
    texts: Vec<String>,
}

#[cfg(feature = "lexical-projection-work")]
static FACT_ROWS_VISITED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl SourceDerivedTexts {
    /// Process-wide fact row lookups attempted by the full memory projection.
    #[cfg(feature = "lexical-projection-work")]
    pub fn diagnostic_fact_rows_visited() -> u64 {
        FACT_ROWS_VISITED.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn texts(&self) -> &[String] {
        &self.texts
    }

    pub fn into_texts(self) -> Vec<String> {
        self.texts
    }

    fn push(&mut self, text: String) {
        if !text.is_empty() && !self.texts.contains(&text) {
            self.texts.push(text);
        }
    }
}

/// The derived texts of `memory` as `txn` holds the records. A source that
/// is not live in `scope` has none; a question whose keys are gone is left
/// out.
pub fn source_derived_texts(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    keys: &dyn SubjectDataKeys,
    memory: MemoryId,
) -> Result<SourceDerivedTexts, SpaceDerivationError> {
    let mut derived = SourceDerivedTexts::default();
    if memory.namespace() != scope.namespace() {
        return Ok(derived);
    }
    let source = match txn.open_table(MEMORIES_TABLE) {
        Ok(table) => table.get(memory.to_be_bytes())?.map(|row| row.value()),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error.into()),
    };
    let Some(source) = source.filter(|row| active_source(row, scope, memory)) else {
        return Ok(derived);
    };
    for question in
        super::source_hype_questions(txn, identity, scope, memory, source.subject(), keys)?
    {
        derived.push(question.text().to_owned());
    }
    let statements = memory_evidenced_statements(txn, scope, memory)
        .map_err(super::derivation_settlement_error)?;
    if statements.is_empty() {
        return Ok(derived);
    }
    let rows = txn.open_statement_rows()?;
    let mut bound: Vec<EntityId> = Vec::new();
    let mut relations = Vec::new();
    for id in statements {
        #[cfg(feature = "lexical-projection-work")]
        FACT_ROWS_VISITED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let Some(row) = rows.get(id.to_bytes())?.map(|row| row.value()) else {
            continue;
        };
        if row.scope() != scope || !row.contributes_to_memory_document() {
            continue;
        }
        let Some(statement) = statement_from_metadata(&row) else {
            continue;
        };
        if !relations.contains(&statement.predicate) {
            relations.push(statement.predicate);
        }
        for entity in bound_entities(&statement) {
            if !bound.contains(&entity) {
                bound.push(entity);
            }
        }
    }
    let mut add = |text| {
        derived.push(text);
        Ok(())
    };
    visit_class_texts(txn, scope, bound, &mut add)?;
    visit_relation_texts(txn, relations, add)?;
    Ok(derived)
}

trait LexicalSnapshot: OpenStatementRows {
    fn table<K: redb::Key + 'static, V: redb::Value + 'static>(
        &self,
        definition: TableDefinition<'static, K, V>,
    ) -> Result<Option<impl ReadableTable<K, V>>, redb::TableError>;

    #[cfg(target_os = "linux")]
    fn evidence_ids(
        &self,
        scope: RowScope,
        evidence: &brain_core::EvidenceRef,
    ) -> Result<Vec<MemoryId>, crate::statement::StatementOpError>;
}

impl LexicalSnapshot for ReadTransaction {
    fn table<K: redb::Key + 'static, V: redb::Value + 'static>(
        &self,
        definition: TableDefinition<'static, K, V>,
    ) -> Result<Option<impl ReadableTable<K, V>>, redb::TableError> {
        match self.open_table(definition) {
            Ok(table) => Ok(Some(table)),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    #[cfg(target_os = "linux")]
    fn evidence_ids(
        &self,
        scope: RowScope,
        evidence: &brain_core::EvidenceRef,
    ) -> Result<Vec<MemoryId>, crate::statement::StatementOpError> {
        crate::statement::read_evidence_ids(self, scope, evidence)
    }
}

#[cfg(target_os = "linux")]
impl LexicalSnapshot for WriteTransaction {
    fn table<K: redb::Key + 'static, V: redb::Value + 'static>(
        &self,
        definition: TableDefinition<'static, K, V>,
    ) -> Result<Option<impl ReadableTable<K, V>>, redb::TableError> {
        self.open_table(definition).map(Some)
    }

    fn evidence_ids(
        &self,
        scope: RowScope,
        evidence: &brain_core::EvidenceRef,
    ) -> Result<Vec<MemoryId>, crate::statement::StatementOpError> {
        crate::statement::read_evidence_ids_w(self, scope, evidence)
    }
}

fn bound_entities(statement: &Statement) -> impl Iterator<Item = EntityId> {
    let subject = match statement.subject {
        SubjectRef::Entity(entity) => Some(entity),
        _ => None,
    };
    let object = match statement.object {
        StatementObject::Entity(entity) => Some(entity),
        _ => None,
    };
    subject
        .into_iter()
        .chain(object.filter(|entity| Some(*entity) != subject))
}

fn active_source(row: &MemoryMetadata, scope: RowScope, memory: MemoryId) -> bool {
    memory.namespace() == scope.namespace()
        && row.memory_id_bytes == memory.to_be_bytes()
        && scope.owns(row.namespace_id, row.space_id_bytes)
        && row.is_active()
}

fn visit_class_texts(
    txn: &impl LexicalSnapshot,
    scope: RowScope,
    entities: impl IntoIterator<Item = EntityId>,
    mut visit: impl FnMut(String) -> Result<(), redb::StorageError>,
) -> Result<(), redb::StorageError> {
    let Some(classes) = txn
        .table(CLASSES_BY_ENTITY_TABLE)
        .map_err(projection_storage)?
    else {
        return Ok(());
    };
    let Some(types) = txn.table(ENTITY_TYPES_TABLE).map_err(projection_storage)? else {
        return Ok(());
    };
    let Some(identities) = txn.table(ENTITIES_TABLE).map_err(projection_storage)? else {
        return Ok(());
    };
    for entity in entities {
        let live = identities.get(entity.to_bytes())?.is_some_and(|entry| {
            let row = entry.value();
            row.scope() == scope && !row.is_tombstoned()
        });
        if live {
            let (lo, hi) = entity_classes_bounds(scope, entity);
            for class in classes.range(lo..=hi)? {
                let class = EntityTypeId::from(class?.0.value().3);
                if let Some(definition) = types.get(class.raw())? {
                    visit(definition.value().name)?;
                }
            }
        }
    }
    Ok(())
}

fn visit_relation_texts(
    txn: &impl LexicalSnapshot,
    relations: impl IntoIterator<Item = PredicateId>,
    mut visit: impl FnMut(String) -> Result<(), redb::StorageError>,
) -> Result<(), redb::StorageError> {
    let Some(predicates) = txn.table(PREDICATES_TABLE).map_err(projection_storage)? else {
        return Ok(());
    };
    for predicate in relations {
        if let Some(definition) = predicates.get(predicate.raw())? {
            visit(predicate_surface(&definition.value().name).replace('_', " "))?;
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn visit_fact_texts(
    txn: &impl LexicalSnapshot,
    scope: RowScope,
    statement: &Statement,
    mut visit: impl FnMut(String) -> Result<(), redb::StorageError>,
) -> Result<(), redb::StorageError> {
    visit_class_texts(txn, scope, bound_entities(statement), &mut visit)?;
    visit_relation_texts(txn, [statement.predicate], visit)
}

fn projection_storage(
    error: impl Into<Box<dyn std::error::Error + Send + Sync>>,
) -> redb::StorageError {
    redb::StorageError::Io(std::io::Error::other(error))
}

#[cfg(target_os = "linux")]
const RECOUNT_STATEMENTS: TableDefinition<
    [u8; 16],
    crate::tables::ArchiveBytes<StatementMetadata>,
> = TableDefinition::new("statements");

#[cfg(target_os = "linux")]
type FactTouches = BTreeMap<StatementId, BTreeSet<MemoryId>>;

#[cfg(target_os = "linux")]
type TermChanges = BTreeMap<(MemoryId, TermDigest), (Option<bool>, i64)>;

#[cfg(target_os = "linux")]
impl SourceDerivedTexts {
    /// Stream the counted surfaces of the pinned records into a fresh term corpus.
    pub fn recount_generation_terms(
        txn: &ReadTransaction,
        scope: RowScope,
        keys: &dyn SubjectDataKeys,
        analyzer: &dyn LexicalAnalyzer,
        key: Option<&LexicalTermKey>,
        rebuild: &mut GenerationTermRebuild<'_>,
    ) -> Result<u64, redb::StorageError> {
        let Some(memories) = txn.table(RAW_MEMORIES_TABLE).map_err(projection_storage)? else {
            return Ok(0);
        };
        let texts = TextReader::open(txn, Some(keys), scope).map_err(projection_storage)?;
        let evidence = txn
            .table(STATEMENTS_BY_EVIDENCE_TABLE)
            .map_err(projection_storage)?;
        let statements = txn.table(RECOUNT_STATEMENTS).map_err(projection_storage)?;
        let identity =
            crate::PublishedSpaceRecords::read_snapshot_owner(txn).map_err(projection_storage)?;
        let mut terms = Vec::new();
        let mut documents = 0;
        for row in memories.iter()? {
            let (id, row) = row?;
            let row = decode_memory_row(id.value(), row.value()).map_err(projection_storage)?;
            if !scope.owns(row.namespace_id, row.space_id_bytes) {
                continue;
            }
            let memory = row.memory_id();
            let questions = match identity {
                Some(identity) => super::hype::stored_hype_question_texts(
                    txn,
                    identity,
                    scope,
                    memory,
                    row.subject(),
                    keys,
                )
                .map_err(projection_storage)?,
                None => Vec::new(),
            };
            if !questions.is_empty() {
                let key = key.ok_or_else(|| {
                    projection_storage(
                        crate::tables::lexical_postings::LexicalPostingsError::KeyAbsent,
                    )
                })?;
                let contribution = GenerationTermContribution::AnsweredQuestion {
                    counted: row.is_active(),
                };
                let mut digests = BTreeSet::new();
                for question in &questions {
                    terms.clear();
                    analyzer.terms(question, &mut terms);
                    digests.extend(terms.iter().map(|term| key.digest(term)));
                }
                for term in digests {
                    rebuild
                        .contribute(memory, term, contribution)
                        .map_err(projection_storage)?;
                }
            }
            if !row.is_active() {
                continue;
            }
            if id.value() != memory.to_be_bytes() || memory.namespace() != scope.namespace() {
                return Err(projection_storage(
                    crate::SpaceRecordsError::LexicalDocumentScope(memory),
                ));
            }
            let key = key.ok_or_else(|| {
                projection_storage(crate::tables::lexical_postings::LexicalPostingsError::KeyAbsent)
            })?;
            let text = texts
                .get_string_of_row(&row)
                .map_err(projection_storage)?
                .ok_or_else(|| {
                    projection_storage(crate::SpaceRecordsError::MissingLexicalText(memory))
                })?;
            let source = row
                .open_source_context(Some(keys), &text)
                .map_err(projection_storage)?;
            let mut emit = |text: &str, contribution| {
                terms.clear();
                analyzer.terms(text, &mut terms);
                for term in &terms {
                    rebuild
                        .contribute(memory, key.digest(term), contribution)
                        .map_err(projection_storage)?;
                }
                Ok::<_, redb::StorageError>(())
            };
            emit(&text, GenerationTermContribution::Body)?;
            for caption in source
                .iter()
                .flat_map(brain_core::nodes::SourceContext::described_attachments)
            {
                emit(caption, GenerationTermContribution::Body)?;
            }
            if let (Some(evidence), Some(statements)) = (&evidence, &statements) {
                let (lo, hi) = evidence_range(scope, memory);
                for entry in evidence.range(lo..=hi)? {
                    let fact = entry?.0.value().3;
                    let Some(row) = statements.get(fact)? else {
                        continue;
                    };
                    let mut aligned =
                        rkyv::util::AlignedVec::<16>::with_capacity(row.value().len());
                    aligned.extend_from_slice(row.value());
                    let row = rkyv::from_bytes::<StatementMetadata, rkyv::rancor::Error>(&aligned)
                        .map_err(projection_storage)?;
                    if row.scope() != scope
                        || row.statement_id().to_bytes() != fact
                        || !row.contributes_to_memory_document()
                    {
                        continue;
                    }
                    let Some(statement) = statement_from_metadata(&row) else {
                        continue;
                    };
                    let contribution =
                        GenerationTermContribution::Fact(StatementId::from_bytes(fact));
                    visit_fact_texts(txn, scope, &statement, |text| emit(&text, contribution))?;
                }
            }
            documents += 1;
        }
        Ok(documents)
    }

    /// Stage the memberships of each touched memory's document (its native
    /// body postings and, while it is active, its answered questions' terms)
    /// and of distinct live facts with the records.
    pub fn stage_generation_term_advance(
        before: &ReadTransaction,
        after: &WriteTransaction,
        scope: RowScope,
        through: Lsn,
        analyzer: &dyn LexicalAnalyzer,
        key: &LexicalTermKey,
        mut facts: FactTouches,
    ) -> Result<(), redb::StorageError> {
        if !generation_terms_can_advance(before, key, analyzer.fingerprint())
            .map_err(projection_storage)?
        {
            return invalidate_generation_term_coverage(after).map_err(projection_storage);
        }
        let (memories, retags) = GenerationTermSources::pending(after)
            .map_err(projection_storage)?
            .in_scope(scope)?;
        if !retags.is_empty() {
            collect_retagged_facts(before, scope, &retags, &mut facts)?;
            collect_retagged_facts(after, scope, &retags, &mut facts)?;
        }

        let mut changes = TermChanges::new();
        if !memories.is_empty() {
            let old_forward = match before.open_multimap_table(LEXICAL_FORWARD_TABLE) {
                Ok(table) => Some(table),
                Err(redb::TableError::TableDoesNotExist(_)) => None,
                Err(error) => return Err(projection_storage(error)),
            };
            let new_forward = after
                .open_multimap_table(LEXICAL_FORWARD_TABLE)
                .map_err(projection_storage)?;
            for memory in memories {
                let mut old_terms = old_forward
                    .as_ref()
                    .map(|table| native_body_terms(table, memory))
                    .transpose()
                    .map_err(projection_storage)?
                    .unwrap_or_default();
                if counts_documents(before, scope, memory)? {
                    old_terms.extend(
                        answered_question_terms(before, memory).map_err(projection_storage)?,
                    );
                }
                let mut new_terms =
                    native_body_terms(&new_forward, memory).map_err(projection_storage)?;
                if counts_documents(after, scope, memory)? {
                    new_terms.extend(
                        written_answered_question_terms(after, memory)
                            .map_err(projection_storage)?,
                    );
                }
                for &term in old_terms.difference(&new_terms) {
                    changes.entry((memory, term)).or_default().0 = Some(false);
                }
                for &term in new_terms.difference(&old_terms) {
                    changes.entry((memory, term)).or_default().0 = Some(true);
                }
                for id in memory_evidenced_statements(before, scope, memory)
                    .map_err(projection_storage)?
                    .into_iter()
                    .chain(evidenced_statements(after, scope, memory).map_err(projection_storage)?)
                {
                    facts.entry(id).or_default().insert(memory);
                }
            }
        }

        let projection = FactTermProjection {
            scope,
            analyzer,
            key,
        };
        projection.collect(before, &facts, -1, &mut changes)?;
        projection.collect(after, &facts, 1, &mut changes)?;
        let deltas = changes
            .into_iter()
            .filter(|(_, (base, facts))| base.is_some() || *facts != 0)
            .map(|(point, (base, facts))| (point, GenerationTermDelta::new(base, facts)))
            .collect();
        apply_generation_term_deltas(after, through, &deltas).map_err(projection_storage)?;
        record_generation_term_basis(before, after, key, analyzer.fingerprint())
            .map_err(projection_storage)
    }
}

/// Whether `memory` is an active source of `scope` in `txn`: only an active
/// memory's document holds its answered questions' terms.
#[cfg(target_os = "linux")]
fn counts_documents(
    txn: &impl LexicalSnapshot,
    scope: RowScope,
    memory: MemoryId,
) -> Result<bool, redb::StorageError> {
    let Some(memories) = txn.table(MEMORIES_TABLE).map_err(projection_storage)? else {
        return Ok(false);
    };
    let active = memories
        .get(memory.to_be_bytes())?
        .is_some_and(|row| active_source(&row.value(), scope, memory));
    Ok(active)
}

#[cfg(target_os = "linux")]
fn collect_retagged_facts(
    txn: &impl LexicalSnapshot,
    scope: RowScope,
    entities: &BTreeSet<EntityId>,
    touched: &mut FactTouches,
) -> Result<(), redb::StorageError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    if let Some(subjects) = txn
        .table(STATEMENTS_BY_SUBJECT_TABLE)
        .map_err(projection_storage)?
    {
        for entity in entities {
            let prefix = entity.to_bytes();
            for row in subjects.range(
                (ns, space, prefix, u8::MIN, u32::MIN, u8::MIN, [0; 16])
                    ..=(ns, space, prefix, u8::MAX, u32::MAX, u8::MAX, [u8::MAX; 16]),
            )? {
                touched
                    .entry(StatementId::from_bytes(row?.1.value()))
                    .or_default();
            }
        }
    }
    if let Some(objects) = txn
        .table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)
        .map_err(projection_storage)?
    {
        for entity in entities {
            let prefix = entity.to_bytes();
            for row in objects.range(
                (ns, space, prefix, u32::MIN, u8::MIN, [0; 16])
                    ..=(ns, space, prefix, u32::MAX, u8::MAX, [u8::MAX; 16]),
            )? {
                touched
                    .entry(StatementId::from_bytes(row?.1.value()))
                    .or_default();
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
struct FactTermProjection<'a> {
    scope: RowScope,
    analyzer: &'a dyn LexicalAnalyzer,
    key: &'a LexicalTermKey,
}

#[cfg(target_os = "linux")]
impl FactTermProjection<'_> {
    fn collect(
        &self,
        txn: &impl LexicalSnapshot,
        touched: &FactTouches,
        sign: i64,
        changes: &mut TermChanges,
    ) -> Result<(), redb::StorageError> {
        if touched.is_empty() {
            return Ok(());
        }
        let Some(evidence) = txn
            .table(STATEMENTS_BY_EVIDENCE_TABLE)
            .map_err(projection_storage)?
        else {
            return Ok(());
        };
        let Some(memories) = txn.table(MEMORIES_TABLE).map_err(projection_storage)? else {
            return Ok(());
        };
        let rows = txn.open_statement_rows().map_err(projection_storage)?;
        let mut analyzed = Vec::new();
        for (id, evidence_touches) in touched {
            let Some(row) = rows.get(id.to_bytes())?.map(|guard| guard.value()) else {
                continue;
            };
            if row.scope() != self.scope || !row.contributes_to_memory_document() {
                continue;
            }
            let Some(statement) = statement_from_metadata(&row) else {
                continue;
            };
            let mut cited: BTreeSet<_> = txn
                .evidence_ids(self.scope, &statement.evidence)
                .map_err(projection_storage)?
                .into_iter()
                .collect();
            cited.extend(evidence_touches);
            analyzed.clear();
            visit_fact_texts(txn, self.scope, &statement, |text| {
                self.analyzer.terms(&text, &mut analyzed);
                Ok(())
            })?;
            let digests: BTreeSet<_> = analyzed.iter().map(|term| self.key.digest(term)).collect();
            for memory in cited {
                if evidence
                    .get(statement_evidence_key(&row, memory.to_be_bytes()))?
                    .is_none()
                    || !memories
                        .get(memory.to_be_bytes())?
                        .is_some_and(|source| active_source(&source.value(), self.scope, memory))
                {
                    continue;
                }
                for &term in &digests {
                    changes.entry((memory, term)).or_default().1 += sign;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use redb::ReadableDatabase;

    use super::*;
    use crate::space_settlement::{
        initialize_settlement, read_pipeline, read_status, MemoryPipeline, PipelineStageState,
        PipelineSummary,
    };

    fn root() -> WriteKey {
        WriteKey::new(1, 0)
    }

    struct Ledger {
        _dir: tempfile::TempDir,
        db: redb::Database,
    }

    impl Ledger {
        /// A write at `root()` whose only obligation is the lexical publication
        /// of `memory` by the derivation at `lsn`, tracked as the derivation
        /// commit tracks it.
        fn with_open_publications(publications: &[(MemoryId, u64)]) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = redb::Database::create(dir.path().join("records.redb")).unwrap();
            let txn = db.begin_write().unwrap();
            initialize_settlement(&txn).unwrap();
            let obligations = publications
                .iter()
                .map(|(memory, lsn)| {
                    Obligation::new(Stage::LexicalPublication, memory.to_be_bytes(), *lsn)
                })
                .collect();
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(root()),
                    root(),
                    ProgressChange::Accept { obligations },
                )
                .with_event_time(1),
            )
            .unwrap();
            for (memory, lsn) in publications {
                track(
                    &txn,
                    root(),
                    *memory,
                    OperationKey::new(*lsn, OperationKind::GraphProgress, 0),
                )
                .unwrap();
            }
            txn.commit().unwrap();
            Self { _dir: dir, db }
        }

        fn write<T>(&self, change: impl FnOnce(&WriteTransaction) -> T) -> T {
            let txn = self.db.begin_write().unwrap();
            let result = change(&txn);
            txn.commit().unwrap();
            result
        }

        fn pipeline(&self) -> MemoryPipeline {
            read_pipeline(&self.db.begin_read().unwrap(), root())
                .unwrap()
                .unwrap()
        }

        fn event_tail(&self) -> u64 {
            read_status(&self.db.begin_read().unwrap())
                .unwrap()
                .event_tail()
        }

        fn pending(
            &self,
            after: Option<PendingLexicalChange>,
            before: u64,
        ) -> Vec<PendingLexicalChange> {
            pending_lexical_changes(&self.db.begin_read().unwrap(), after, Lsn(before), 16).unwrap()
        }
    }

    fn memory(id: u128) -> MemoryId {
        MemoryId::from(id)
    }

    fn source(lsn: u64, id: u128) -> PendingLexicalChange {
        PendingLexicalChange::new(Lsn(lsn), LexicalSubject::Source(memory(id)))
    }

    fn fact(lsn: u64, id: u8) -> PendingLexicalChange {
        PendingLexicalChange::new(
            Lsn(lsn),
            LexicalSubject::Fact(StatementId::from_bytes([id; 16])),
        )
    }

    #[test]
    fn completed_publication_settles_its_write_at_the_operation_time() {
        let ledger = Ledger::with_open_publications(&[(memory(1), 2)]);
        ledger.write(|txn| complete_lexical_change(txn, source(2, 1), 1, 123).unwrap());

        let pipeline = ledger.pipeline();
        let stage = pipeline.stage(Stage::LexicalPublication).unwrap();
        assert_eq!(stage.state(), PipelineStageState::Completed);
        assert_eq!(stage.at_unix_nanos(), Some(123));
        assert!(pipeline.settled());
        assert!(ledger.pending(None, u64::MAX).is_empty());
    }

    #[test]
    fn completing_an_already_completed_publication_changes_nothing() {
        let ledger = Ledger::with_open_publications(&[(memory(1), 2)]);
        ledger.write(|txn| complete_lexical_change(txn, source(2, 1), 1, 123).unwrap());
        let tail = ledger.event_tail();

        ledger.write(|txn| {
            complete_lexical_change(txn, source(2, 1), 1, 456).unwrap();
            assert_eq!(
                fail_lexical_change(txn, source(2, 1), 789).unwrap(),
                LexicalChangeFailure::Closed
            );
        });

        assert_eq!(ledger.event_tail(), tail);
        let stage = ledger.pipeline().stage(Stage::LexicalPublication).unwrap();
        assert_eq!(stage.at_unix_nanos(), Some(123));
    }

    #[test]
    fn failed_publication_is_retried_and_settles_once_it_completes() {
        let ledger = Ledger::with_open_publications(&[(memory(1), 2)]);
        let failure = ledger.write(|txn| fail_lexical_change(txn, source(2, 1), 10).unwrap());
        assert_eq!(failure, LexicalChangeFailure::Retrying { attempt: 1 });
        let pipeline = ledger.pipeline();
        assert_eq!(
            pipeline.stage(Stage::LexicalPublication).unwrap().state(),
            PipelineStageState::Retrying
        );
        assert_eq!(pipeline.summary(), PipelineSummary::Processing);
        assert_eq!(ledger.pending(None, u64::MAX), vec![source(2, 1)]);

        ledger.write(|txn| complete_lexical_change(txn, source(2, 1), 1, 20).unwrap());
        assert!(ledger.pipeline().settled());
        assert!(ledger.pending(None, u64::MAX).is_empty());
    }

    #[test]
    fn publication_that_keeps_failing_halts_its_write_with_a_publication_failure() {
        let ledger = Ledger::with_open_publications(&[(memory(1), 2)]);
        let mut failures = Vec::new();
        for at in 1..=u64::from(MAX_LEXICAL_PUBLICATION_ATTEMPTS) {
            failures.push(ledger.write(|txn| fail_lexical_change(txn, source(2, 1), at).unwrap()));
        }

        let mut expected: Vec<_> = (1..MAX_LEXICAL_PUBLICATION_ATTEMPTS)
            .map(|attempt| LexicalChangeFailure::Retrying { attempt })
            .collect();
        expected.push(LexicalChangeFailure::Failed);
        assert_eq!(failures, expected);
        let pipeline = ledger.pipeline();
        let PipelineSummary::Halted(failure) = pipeline.summary() else {
            panic!("the write halts: {:?}", pipeline.summary());
        };
        assert_eq!(failure.stage(), Stage::LexicalPublication.reported());
        assert_eq!(failure.cause(), FailureCause::PublicationFailed);
        assert_eq!(failure.write(), root());
        assert!(ledger.pending(None, u64::MAX).is_empty());
    }

    #[test]
    fn the_pending_count_tracks_unique_changes_until_they_complete() {
        let ledger = Ledger::with_open_publications(&[]);
        let count = || pending_lexical_change_count(&ledger.db.begin_read().unwrap()).unwrap();
        assert_eq!(count(), 0);

        let changes = [source(2, 1), fact(2, 3)];
        ledger.write(|txn| {
            for change in changes.into_iter().chain([changes[0]]) {
                track_lexical_change(txn, change).unwrap();
            }
        });
        assert_eq!(count(), 2);

        ledger.write(|txn| {
            complete_lexical_change(txn, changes[0], 1, 3).unwrap();
        });
        assert_eq!(count(), 1);
    }

    #[test]
    fn publication_stays_owed_until_every_change_is_published_with_or_without_an_obligation() {
        let ledger = Ledger::with_open_publications(&[(memory(1), 2)]);
        let owed = || {
            let txn = ledger.db.begin_read().unwrap();
            lexical_publication_pending(&txn, &read_status(&txn).unwrap()).unwrap()
        };
        assert_eq!(owed(), 1);

        ledger.write(|txn| track_lexical_change(txn, fact(3, 9)).unwrap());
        ledger.write(|txn| complete_lexical_change(txn, source(2, 1), 1, 4).unwrap());
        assert!(ledger.pipeline().settled());
        assert_eq!(
            owed(),
            1,
            "an authored fact's change is owed after its write settles"
        );

        ledger.write(|txn| complete_lexical_change(txn, fact(3, 9), 1, 5).unwrap());
        assert_eq!(owed(), 0);
    }

    #[test]
    fn open_publications_are_read_in_commit_order_before_a_bound() {
        let ledger =
            Ledger::with_open_publications(&[(memory(7), 5), (memory(9), 3), (memory(8), 5)]);

        assert_eq!(
            ledger.pending(None, u64::MAX),
            vec![source(3, 9), source(5, 7), source(5, 8)]
        );
        assert_eq!(ledger.pending(None, 5), vec![source(3, 9)]);
        assert_eq!(
            ledger.pending(Some(source(5, 7)), u64::MAX),
            vec![source(5, 8)]
        );
    }

    #[test]
    fn forget_and_restore_changes_are_read_in_commit_order_with_publications() {
        let ledger = Ledger::with_open_publications(&[(memory(1), 4)]);
        ledger.write(|txn| {
            for change in [source(6, 1), fact(6, 3), source(2, 1), source(6, 1)] {
                track_lexical_change(txn, change).unwrap();
            }
        });

        assert_eq!(
            ledger.pending(None, u64::MAX),
            vec![source(2, 1), source(4, 1), source(6, 1), fact(6, 3)]
        );
    }

    #[test]
    fn a_change_with_no_obligation_is_removed_once_published_and_touches_no_write() {
        let ledger = Ledger::with_open_publications(&[]);
        ledger.write(|txn| track_lexical_change(txn, fact(3, 9)).unwrap());
        let tail = ledger.event_tail();

        ledger.write(|txn| complete_lexical_change(txn, fact(3, 9), 0, 5).unwrap());

        assert!(ledger.pending(None, u64::MAX).is_empty());
        assert_eq!(ledger.event_tail(), tail);
    }

    #[test]
    fn a_change_with_no_obligation_that_keeps_failing_is_abandoned() {
        let ledger = Ledger::with_open_publications(&[]);
        ledger.write(|txn| track_lexical_change(txn, source(3, 4)).unwrap());
        let tail = ledger.event_tail();

        let failures: Vec<_> = (1..=u64::from(MAX_LEXICAL_PUBLICATION_ATTEMPTS))
            .map(|at| ledger.write(|txn| fail_lexical_change(txn, source(3, 4), at).unwrap()))
            .collect();

        let mut expected: Vec<_> = (1..MAX_LEXICAL_PUBLICATION_ATTEMPTS)
            .map(|attempt| LexicalChangeFailure::Retrying { attempt })
            .collect();
        expected.push(LexicalChangeFailure::Abandoned);
        assert_eq!(failures, expected);
        assert!(ledger.pending(None, u64::MAX).is_empty());
        assert_eq!(ledger.event_tail(), tail);
    }
}
