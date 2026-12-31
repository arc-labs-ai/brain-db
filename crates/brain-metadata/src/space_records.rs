//! Space records construction on a blocking owner. Publication, key custody,
//! and the lifecycle lease are supplied by the coordinator.

use brain_core::{
    MemoryId, NamespaceId, PredicateId, RelationTypeId, SessionId, SpaceId, SubjectId,
};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{SchemaActivationRecordError, SchemaScanStart};
use brain_storage::wal::Lsn;
use brain_storage::{
    GenerationFileIdentity, GenerationIoError, NamespaceUuid, NewSpaceRecords,
    PinnedSpaceGeneration, SpaceGenerationPaths, SpaceIdentity, SpaceLayoutError,
};
use redb::{
    Database, ReadTransaction, ReadableDatabase, ReadableTable, TableDefinition, TableHandle,
    WriteTransaction,
};
use std::num::NonZeroUsize;
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::{load_durable_lsn, MetadataDb, MetadataDbError};
use crate::cascade::ForgetGrace;
use crate::schema::declared::{ActiveVocabulary, DeclaredSchemaIds, VocabularyError};
use crate::space_schema::{
    read_active_schema_snapshot, ActiveSchemaError, ActiveSchemaSnapshot, SchemaSnapshotLimits,
    SpaceSchemaError,
};
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use crate::tables::entity_mention::{EntityKeys, ScopedRecallInventory, SubjectDataKeys};
use crate::tables::entity_type::{ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE};
use crate::tables::lexical_postings::{
    self as postings, ensure_lexical_key, insert_speaker, insert_terms, GenerationTermError,
    GenerationTermRebuild, LexicalPostingsError, TermDigest,
};
use crate::tables::memory::{
    memory_scope_upper, MemoryMetadata, MemoryScopeIndexError, MemoryVersion, MEMORIES_TABLE,
};
use crate::tables::memory_payload::{MemoryPayloadError, TextReader};
use crate::tables::predicate::PREDICATES_BY_SCOPE_TABLE;
use crate::tables::relation_type::RELATION_TYPES_BY_SCOPE_TABLE;
use crate::tables::scope::{RowScope, SPACE_BASE};
use crate::tables::space::{space_key, SpaceActivity, SpaceMetadata, SPACES_TABLE};
use crate::{
    CheckpointDurability, GenerationKeySnapshot, HistoryRetention, PlacementState,
    SpaceCreateReceipt, SpacePlacement, SpaceRegistrationError, TermSummary, VersionReclaim,
    VersionStoreError,
};

pub const OWNER_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("__space_records_owner");
pub const OWNER_KEY: &str = "generation";
/// The durable identity of the records file, equal to the one its generation
/// manifest and placement evidence name.
const RECORDS_FILE_TABLE: TableDefinition<(), [u8; 16]> =
    TableDefinition::new("__space_records_file");

const SPACE_RECORDS_OWNER_LENGTH: usize = 64;

#[derive(Debug, thiserror::Error)]
pub enum SpaceRecordsOwnerRecordError {
    #[error(
        "space records owner record has length {0}; expected {}",
        SPACE_RECORDS_OWNER_LENGTH
    )]
    Length(usize),
    #[error("space records owner record disagrees with authenticated scope or binding")]
    Mismatch,
    #[error(transparent)]
    Identity(#[from] SpaceLayoutError),
}

/// Records ownership bound to an authenticated generation key snapshot.
#[derive(Debug)]
pub struct SpaceRecordsOwnerRecord {
    snapshot: crate::GenerationKeySnapshot,
    file: GenerationFileIdentity,
}

impl SpaceRecordsOwnerRecord {
    /// The owner of the records file whose durable identity is `file`.
    #[must_use]
    pub fn from_snapshot(
        snapshot: crate::GenerationKeySnapshot,
        file: GenerationFileIdentity,
    ) -> Self {
        Self { snapshot, file }
    }

    #[must_use]
    pub fn identity(&self) -> brain_storage::SpaceIdentity {
        self.snapshot.identity()
    }

    #[must_use]
    pub fn binding(&self) -> brain_crypto::GenerationBindingId {
        self.snapshot.binding()
    }

    #[must_use]
    pub fn to_bytes(&self) -> [u8; SPACE_RECORDS_OWNER_LENGTH] {
        let identity = self.identity();
        let mut bytes = [0; SPACE_RECORDS_OWNER_LENGTH];
        bytes[..16].copy_from_slice(identity.namespace().as_bytes());
        bytes[16..32].copy_from_slice(identity.space().0.as_bytes());
        bytes[32..48].copy_from_slice(identity.generation().as_bytes());
        bytes[48..].copy_from_slice(self.binding().as_bytes());
        bytes
    }

    pub fn require_exact(&self, bytes: &[u8]) -> Result<(), SpaceRecordsOwnerRecordError> {
        if bytes.len() != SPACE_RECORDS_OWNER_LENGTH {
            return Err(SpaceRecordsOwnerRecordError::Length(bytes.len()));
        }
        if bytes != self.to_bytes().as_slice() {
            return Err(SpaceRecordsOwnerRecordError::Mismatch);
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceRecordsError {
    #[error(transparent)]
    Generation(#[from] GenerationIoError),
    #[error("space records require an Active placement")]
    InactivePlacement,
    #[error("space records authority belongs to a different generation")]
    WrongGeneration,
    #[error("space records placement has a different custody binding")]
    KeyBindingMismatch,
    #[error("space records placement names a different records file identity")]
    FileEvidenceMismatch,
    #[error("space records initialization requires an exclusive empty file")]
    InvalidNewFile,
    #[error("existing space records have no owner record")]
    MissingOwnerRecord,
    #[error("existing space records have a different owner record")]
    OwnerRecordMismatch,
    #[error("existing space records belong to a different records file of the generation")]
    RecordsFileMismatch,
    #[error("space records owner record format: {0}")]
    OwnerRecordFormat(#[source] SpaceRecordsOwnerRecordError),
    #[error("existing space records require an authorized repair before opening")]
    RepairRequired,
    #[error("space records I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("redb space records: {0}")]
    Database(#[source] redb::DatabaseError),
    #[error(transparent)]
    Metadata(#[from] MetadataDbError),
    #[error("initial effective schema: {0}")]
    InitialSchema(#[from] ActiveSchemaError),
    #[error("active effective schema: {0}")]
    ActiveSchema(#[from] SpaceSchemaError),
    #[error("exact-space schema generation differs from its effective declarations")]
    SchemaGenerationMismatch,
    #[error("exact-space declaration {0} has no stored ID")]
    SchemaDeclarationMissing(String),
    #[error(transparent)]
    Namespace(#[from] crate::namespace::NamespaceOpError),
    #[error(transparent)]
    Predicate(#[from] crate::schema::predicate::PredicateOpError),
    #[error(transparent)]
    RelationType(#[from] crate::relation::types::RelationTypeOpError),
    #[error(transparent)]
    Vocabulary(#[from] VocabularyError),
    #[error("schema rebuild memory index: {0}")]
    SchemaMemoryIndex(#[from] MemoryScopeIndexError),
    #[error("schema rebuild scan bound: {0}")]
    SchemaScanStart(#[from] SchemaActivationRecordError),
    #[error(transparent)]
    History(#[from] crate::HistoryStoreError),
    #[error(transparent)]
    Versions(#[from] VersionStoreError),
    #[error("space history expiry commit: {0}")]
    HistoryCommit(#[source] redb::CommitError),
    #[error(transparent)]
    LexicalPostings(#[from] LexicalPostingsError),
    #[error(transparent)]
    GenerationTerms(#[from] GenerationTermError),
    #[error(transparent)]
    LexicalPayload(#[from] MemoryPayloadError),
    #[error("missing text for lexical document {0:?}")]
    MissingLexicalText(MemoryId),
    #[error("lexical document {0:?} does not belong to the generation")]
    LexicalDocumentScope(MemoryId),
}

/// The identity of the analyzer used to build lexical postings.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AnalyzerFingerprint([u8; 32]);

impl AnalyzerFingerprint {
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl std::fmt::Display for AnalyzerFingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// The text analyzer lexical postings are built with: the port brain-metadata
/// defines and the tokenizer's owner implements.
pub trait LexicalAnalyzer: Send + Sync {
    fn fingerprint(&self) -> AnalyzerFingerprint;

    /// Append the analyzed terms of `text` to `out`. Repeats are allowed.
    fn terms(&self, text: &str, out: &mut Vec<String>);
}

/// What a committing write needs to keep a generation's lexical postings
/// current: the analyzer, and the key source that holds the space payload
/// ring the term key is sealed under.
pub struct LexicalIndexing<'a> {
    analyzer: &'a dyn LexicalAnalyzer,
    keys: &'a dyn SubjectDataKeys,
    summary: Option<&'a TermSummary>,
    filed: AtomicU64,
}

impl<'a> LexicalIndexing<'a> {
    /// Index with `analyzer`, minting or opening the term key through `keys`.
    #[must_use]
    pub fn new(analyzer: &'a dyn LexicalAnalyzer, keys: &'a dyn SubjectDataKeys) -> Self {
        Self {
            analyzer,
            keys,
            summary: None,
            // A new transaction's indexer has observed no filings.
            filed: AtomicU64::new(0),
        }
    }

    /// Count new term postings in the generation's resident summary before commit.
    #[must_use]
    pub fn with_term_summary(mut self, summary: &'a TermSummary) -> Self {
        self.summary = Some(summary);
        self
    }

    /// Calls that added a new term posting. Count this only after the write commits.
    #[must_use]
    pub fn filed(&self) -> u64 {
        self.filed.load(Ordering::Relaxed)
    }

    /// File the analyzed terms of the memory's text and of its attachment
    /// descriptions as one document, and its source's creator as its
    /// speaker, with the generation's authenticated term key.
    ///
    /// The caller aborts the transaction on key or storage failure.
    pub fn file(
        &self,
        wtxn: &WriteTransaction,
        namespace_id: u32,
        space_id: SpaceId,
        memory_id: MemoryId,
        text: &str,
        source: Option<&brain_core::nodes::SourceContext>,
    ) -> Result<(), LexicalPostingsError> {
        let key = ensure_lexical_key(wtxn, Some(self.keys), namespace_id, space_id)?;
        if self
            .summary
            .is_some_and(|summary| summary.key_id() != key.id())
        {
            return Err(LexicalPostingsError::KeyIdentityMismatch);
        }
        postings::record_analyzer(wtxn, self.analyzer.fingerprint())?;
        let mut terms = Vec::new();
        self.analyzer.terms(text, &mut terms);
        for description in source
            .into_iter()
            .flat_map(brain_core::nodes::SourceContext::described_attachments)
        {
            self.analyzer.terms(description, &mut terms);
        }
        let digests: Vec<TermDigest> = terms.iter().map(|t| key.digest(t)).collect();
        let new_postings = insert_terms(wtxn, memory_id, &digests)?;
        if !new_postings.is_empty() {
            // One filing per call, regardless of the number of distinct digests.
            self.filed.fetch_add(1, Ordering::Relaxed);
            if let Some(summary) = self.summary {
                summary.file(&new_postings);
            }
        }
        if let Some(creator) = source.and_then(brain_core::nodes::SourceContext::creator) {
            insert_speaker(
                wtxn,
                self.keys,
                namespace_id,
                space_id,
                memory_id,
                &key.speaker(creator),
            )?;
        }
        Ok(())
    }

    /// Refile the generation's live documents and retained forget archives
    /// before admitting readers. Publish the complete corpus and stamp together.
    pub fn refile_on_open(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        space: SpaceId,
    ) -> Result<Option<LexicalRefile>, SpaceRecordsError> {
        let fingerprint = self.analyzer.fingerprint();
        let read = db.read_txn().map_err(MetadataDbError::from)?;
        if postings::analyzer_fingerprint(&read)? == Some(fingerprint)
            && !postings::generation_term_key_changed(&read)?
        {
            return Ok(None);
        }
        let write = db.statement_write_txn().map_err(MetadataDbError::from)?;
        let read = db.read_txn().map_err(MetadataDbError::from)?;
        let previous = postings::analyzer_fingerprint(&read)?;
        if previous == Some(fingerprint) && !postings::generation_term_key_changed(&read)? {
            return Ok(None);
        }
        postings::clear_corpus(&write)?;
        let indexer = Self::new(self.analyzer, self.keys);
        let scope = RowScope::new(namespace, space);
        let mut documents = 0;
        let memories = match read.open_table(crate::tables::memory::MEMORIES_TABLE) {
            Ok(table) => Some(table),
            Err(redb::TableError::TableDoesNotExist(_)) => None,
            Err(error) => return Err(MetadataDbError::from(error).into()),
        };
        if let Some(memories) = memories {
            let texts = TextReader::open(&read, Some(self.keys), scope)?;
            for row in memories.iter().map_err(MetadataDbError::from)? {
                let (key, row) = row.map_err(MetadataDbError::from)?;
                let memory = row.value();
                let id = memory.memory_id();
                if key.value() != id.to_be_bytes()
                    || !scope.owns(memory.namespace_id, memory.space_id_bytes)
                {
                    return Err(SpaceRecordsError::LexicalDocumentScope(id));
                }
                if memory.is_hard_forgotten()
                    || (!memory.is_active() && !postings::archived_memory(&read, id)?)
                {
                    continue;
                }
                let bytes = texts
                    .get_of_row(&memory)?
                    .ok_or(SpaceRecordsError::MissingLexicalText(id))?;
                let text =
                    std::str::from_utf8(&bytes).map_err(|_| MemoryPayloadError::Unreadable)?;
                let source = memory.open_source_context(Some(self.keys), text)?;
                indexer.file(&write, namespace.raw(), space, id, text, source.as_ref())?;
                if !memory.is_active() {
                    postings::soft_forget_memory(&write, id, memory.encoded_at_lsn)?;
                }
                documents += 1;
            }
        }
        postings::stamp_analyzer(&write, fingerprint)?;
        write.commit_durable().map_err(MetadataDbError::from)?;
        Ok(Some(LexicalRefile {
            previous,
            documents,
        }))
    }

    /// Rebuild the term corpus on the exclusive records owner before admitting readers.
    pub fn reconcile_generation_terms(
        &self,
        db: &MetadataDb,
        scope: RowScope,
        cache_bytes: NonZeroUsize,
    ) -> Result<Option<u64>, SpaceRecordsError> {
        let read = db.read_txn().map_err(MetadataDbError::from)?;
        let fingerprint = self.analyzer.fingerprint();
        if lexical_records_coverage(&read, fingerprint)?
            .is_some_and(|coverage| coverage.terms == coverage.applied)
        {
            return Ok(None);
        }
        let key = match postings::lexical_key(
            &read,
            Some(self.keys),
            scope.namespace_id,
            scope.space(),
        ) {
            Ok(key) => Some(key),
            Err(LexicalPostingsError::KeyAbsent) => None,
            Err(error) => return Err(error.into()),
        };
        let mut rebuild =
            GenerationTermRebuild::begin(db, GenerationTermRebuild::batch_capacity(cache_bytes))?;
        let documents = crate::SourceDerivedTexts::recount_generation_terms(
            &read,
            scope,
            self.keys,
            self.analyzer,
            key.as_ref(),
            &mut rebuild,
        )
        .map_err(MetadataDbError::from)?;
        let through = postings::records_lexical_frontier(&read, documents)?
            .ok_or(GenerationTermError::SourceFrontier)?;
        drop(read);
        rebuild.publish(through, key.as_ref(), fingerprint, documents)?;
        Ok(Some(documents))
    }
}

struct LexicalRecordsCoverage {
    terms: Lsn,
    applied: Lsn,
}

fn lexical_records_coverage(
    read: &ReadTransaction,
    fingerprint: AnalyzerFingerprint,
) -> Result<Option<LexicalRecordsCoverage>, SpaceRecordsError> {
    if postings::analyzer_fingerprint(read)? != Some(fingerprint) {
        return Ok(None);
    }
    let memories = read
        .open_table(MEMORIES_TABLE)
        .map_err(MetadataDbError::from)?;
    let documents = redb::ReadableTableMetadata::len(&memories).map_err(MetadataDbError::from)?;
    let Some(applied) = postings::records_lexical_frontier(read, documents)? else {
        return Ok(None);
    };
    let terms = postings::generation_term_frontier(read)?;
    if terms > applied || !postings::generation_terms_cover(read, fingerprint, terms)? {
        return Ok(None);
    }
    Ok(Some(LexicalRecordsCoverage { terms, applied }))
}

/// The corpus published by an analyzer reconciliation.
pub struct LexicalRefile {
    previous: Option<AnalyzerFingerprint>,
    documents: u64,
}

impl LexicalRefile {
    pub fn previous(&self) -> Option<AnalyzerFingerprint> {
        self.previous
    }

    pub fn documents(&self) -> u64 {
        self.documents
    }
}

impl MetadataDb {
    /// Effective schema epoch and generation ID of the exact-space owner.
    pub const SPACE_SCHEMA_GENERATION_TABLE: TableDefinition<'static, (), (u64, [u8; 32])> =
        TableDefinition::new("__space_schema_generation");

    /// Borrow the already admitted recall snapshot and its exact row scope.
    #[must_use]
    pub fn generation_records(txn: &ReadTransaction, scope: RowScope) -> GenerationRecords<'_> {
        GenerationRecords { txn, scope }
    }

    /// Initialize the single new descriptor supplied by the exclusive stage.
    /// Close the returned database on its blocking owner before syncing the stage.
    pub fn create_staged_space_records(
        paths: &SpaceGenerationPaths,
        new_records: NewSpaceRecords,
        snapshot: GenerationKeySnapshot,
        cache_bytes: NonZeroUsize,
    ) -> Result<Self, SpaceRecordsError> {
        let identity = new_records.identity();
        if identity != paths.identity() || snapshot.identity() != identity {
            return Err(SpaceRecordsError::WrongGeneration);
        }
        let system = crate::system_schema::system_declarations()
            .map_err(crate::system_schema::SystemSchemaError::from)
            .map_err(MetadataDbError::from)?;
        let schema = system.baseline().initial(identity)?;
        let owner = SpaceRecordsOwnerRecord::from_snapshot(snapshot, new_records.file_identity());
        let file = new_records.into_file(paths)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.nlink() != 1 || metadata.len() != 0 {
            return Err(SpaceRecordsError::InvalidNewFile);
        }
        let checkpoint: Arc<CheckpointDurability> = Arc::default();
        let mut builder = Database::builder();
        builder.set_cache_size(cache_bytes.get());
        let db = checkpoint
            .open_store_file(file, &builder, true, std::convert::identity)
            .map_err(engine_error)?;
        initialize_space_schema(&db, &owner, &schema)?;
        Ok(Self::from_opened(db, paths.staged_records(), 0, checkpoint))
    }
}

/// The records of one admitted generation during a pinned read.
pub struct GenerationRecords<'a> {
    txn: &'a ReadTransaction,
    scope: RowScope,
}

impl<'a> GenerationRecords<'a> {
    /// Resolve only declarations in the owner's checked effective snapshot.
    pub fn assertion_vocabulary(
        &self,
        identity: SpaceIdentity,
    ) -> Result<ActiveVocabulary, SpaceRecordsError> {
        use std::collections::BTreeMap;

        use brain_protocol::schema::SchemaItem;

        if identity.space() != self.scope.space() {
            return Err(SpaceRecordsError::WrongGeneration);
        }
        let limits = SchemaSnapshotLimits::EMBEDDED;
        let snapshot = read_active_schema_snapshot(self.txn, identity, self.scope, limits)?;
        let (mut has_entities, mut has_predicates, mut has_relations) = (false, false, false);
        for declaration in snapshot.declarations() {
            match declaration {
                SchemaItem::EntityType(_) => has_entities = true,
                SchemaItem::Predicate(_) => has_predicates = true,
                SchemaItem::RelationType(_) => has_relations = true,
                _ => {}
            }
        }
        let entity_bindings = has_entities
            .then(|| self.txn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE))
            .transpose()
            .map_err(MetadataDbError::from)?;
        let entity_rows = has_entities
            .then(|| self.txn.open_table(ENTITY_TYPES_TABLE))
            .transpose()
            .map_err(MetadataDbError::from)?;
        let predicate_bindings = has_predicates
            .then(|| self.txn.open_table(PREDICATES_BY_SCOPE_TABLE))
            .transpose()
            .map_err(MetadataDbError::from)?;
        let relation_bindings = has_relations
            .then(|| self.txn.open_table(RELATION_TYPES_BY_SCOPE_TABLE))
            .transpose()
            .map_err(MetadataDbError::from)?;
        let mut entities = BTreeMap::new();
        let mut predicates = BTreeMap::new();
        let mut relations = BTreeMap::new();
        for declaration in snapshot.declarations() {
            let name = match declaration {
                SchemaItem::EntityType(entity) => &entity.name,
                SchemaItem::Predicate(predicate) => &predicate.name,
                SchemaItem::RelationType(relation) => &relation.name,
                _ => continue,
            };
            let missing = || SpaceRecordsError::SchemaDeclarationMissing(name.clone());
            let (owner, local) = name.split_once(':').ok_or_else(missing)?;
            let space = if owner == SYSTEM_SCHEMA_NAMESPACE {
                SPACE_BASE
            } else {
                self.scope.space_id_bytes
            };
            match declaration {
                SchemaItem::EntityType(_) => {
                    let namespace = crate::namespace::namespace_lookup_by_name(self.txn, owner)?
                        .ok_or_else(missing)?
                        .raw();
                    let id = entity_bindings
                        .as_ref()
                        .ok_or_else(missing)?
                        .get((namespace, space, local))
                        .map_err(MetadataDbError::from)?
                        .ok_or_else(missing)?
                        .value();
                    let entity = entity_rows
                        .as_ref()
                        .ok_or_else(missing)?
                        .get(id)
                        .map_err(MetadataDbError::from)?
                        .map(|row| row.value())
                        .filter(|row| row.namespace_id == namespace && row.name == local)
                        .ok_or_else(missing)?;
                    entities.insert(name.clone(), entity.id());
                }
                SchemaItem::Predicate(_) => {
                    let id = predicate_bindings
                        .as_ref()
                        .ok_or_else(missing)?
                        .get((space, name.as_str()))
                        .map_err(MetadataDbError::from)?
                        .ok_or_else(missing)?
                        .value();
                    let predicate =
                        crate::schema::predicate::predicate_get(self.txn, PredicateId::from(id))?
                            .filter(|row| row.namespace == owner && row.name == local)
                            .ok_or_else(missing)?;
                    predicates.insert(name.clone(), predicate.id);
                }
                SchemaItem::RelationType(_) => {
                    let id = relation_bindings
                        .as_ref()
                        .ok_or_else(missing)?
                        .get((space, name.as_str()))
                        .map_err(MetadataDbError::from)?
                        .ok_or_else(missing)?
                        .value();
                    let relation = crate::relation::types::relation_type_get(
                        self.txn,
                        RelationTypeId::from(id),
                    )?
                    .filter(|row| row.namespace == owner && row.name == local)
                    .ok_or_else(missing)?;
                    relations.insert(name.clone(), relation.id);
                }
                _ => {}
            }
        }
        Ok(ActiveVocabulary::from_snapshot(
            &snapshot,
            &DeclaredSchemaIds::new(entities, predicates, relations),
            limits.view,
        )?)
    }

    /// Bound the rebuild population by the scoped index and the owner's accepted frontier.
    pub fn schema_scan_start(
        &self,
        accepted_frontier: Lsn,
    ) -> Result<Option<SchemaScanStart>, SpaceRecordsError> {
        Ok(memory_scope_upper(self.txn, self.scope)?
            .map(|upper| SchemaScanStart::new(upper, accepted_frontier))
            .transpose()?)
    }

    /// Read a retained memory at the pinned cutoff under current custody and admission.
    pub fn memory_version(
        &self,
        memory: MemoryId,
        recorded_at: Option<u64>,
        keys: &dyn crate::tables::entity_mention::SubjectDataKeys,
        admits: impl FnOnce(&MemoryMetadata) -> bool,
    ) -> Result<Option<MemoryMetadata>, SpaceRecordsError> {
        let rows = self
            .txn
            .open_table(MEMORIES_TABLE)
            .map_err(MetadataDbError::from)?;
        let current = rows
            .get(memory.to_be_bytes())
            .map_err(MetadataDbError::from)?;
        let Some(current) = current.map(|entry| entry.value()).filter(|row| {
            row.memory_id() == memory
                && self.scope.owns(row.namespace_id, row.space_id_bytes)
                && !row.is_hard_forgotten()
        }) else {
            return Ok(None);
        };
        let read = crate::VersionRead::open(self.txn, self.scope, recorded_at)?;
        let Some(image) = read.visible(crate::VersionRow::Memory(memory), None)? else {
            return Ok(None);
        };
        let row = MemoryVersion::decode(&image)?;
        if current.subject() != row.subject()
            || !row.subject().map_or_else(
                || keys.holds_space_payload_key(),
                |id| keys.holds_subject(id),
            )
            || !admits(&row)
        {
            return Ok(None);
        }
        Ok(Some(row))
    }

    /// The mention and source gates use the caller's authorization and overlay.
    #[must_use]
    pub fn recall_inventory(
        &self,
        keys: &'a dyn EntityKeys,
        admits_mention: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
        admits_source: &'a dyn Fn(&MemoryMetadata) -> bool,
    ) -> ScopedRecallInventory<'a> {
        ScopedRecallInventory::new(self.txn, self.scope, keys, admits_mention, admits_source)
    }
}

/// Pins the final file that matches the exact Active placement. It has no
/// key custody, lifecycle or repair authority of its own.
#[derive(Debug)]
pub struct PublishedSpaceRecords {
    generation: PinnedSpaceGeneration,
    diagnostic_path: PathBuf,
    owner: SpaceRecordsOwnerRecord,
    statement_maintainers: Option<std::sync::Arc<crate::StatementMaintainers>>,
    checkpoint_durability: Option<Arc<CheckpointDurability>>,
    forget_grace: ForgetGrace,
    history_retention: HistoryRetention,
}

impl PublishedSpaceRecords {
    /// Oldest history stamp eligible for age-based cleanup in this generation.
    pub fn oldest_history_stamp(
        txn: &ReadTransaction,
        scope: RowScope,
    ) -> Result<Option<u64>, SpaceRecordsError> {
        let memory_history = crate::oldest_history_stamp(txn)?;
        let version_history = VersionReclaim::oldest_reclaimable_stamp(txn, scope)?;
        Ok(memory_history.into_iter().chain(version_history).min())
    }

    /// Commit one age-index page in the generation owner's write transaction.
    /// The owner must retain its active placement and exclusive write permit
    /// through this call. An error drops the entire page transaction.
    pub fn expire_history(
        txn: crate::StatementWriteTransaction,
        namespace: NamespaceId,
        now: u64,
        budget: NonZeroUsize,
    ) -> Result<usize, SpaceRecordsError> {
        let owner = Self::read_records_owner(&txn)?.ok_or(SpaceRecordsError::MissingOwnerRecord)?;
        let scope = RowScope::new(namespace, owner.space());
        let removed = txn.with_physical_maintenance(|txn| -> Result<_, SpaceRecordsError> {
            let retention = txn.history_retention();
            let memory_history = crate::prune_history(txn, retention, now, budget)?;
            let Some(remaining) = NonZeroUsize::new(budget.get() - memory_history) else {
                return Ok(memory_history);
            };
            let versions = VersionReclaim::expire(txn, scope, retention, now, remaining)?;
            Ok(memory_history + versions)
        })?;
        if removed != 0 {
            txn.commit().map_err(SpaceRecordsError::HistoryCommit)?;
        }
        Ok(removed)
    }

    /// Read the generation identity within the caller's write transaction.
    /// Shared metadata stores have no owner table.
    pub fn read_records_owner(
        txn: &WriteTransaction,
    ) -> Result<Option<SpaceIdentity>, SpaceRecordsError> {
        if !txn
            .list_tables()
            .map_err(MetadataDbError::from)?
            .any(|table| table.name() == OWNER_TABLE.name())
        {
            return Ok(None);
        }
        let owners = txn.open_table(OWNER_TABLE).map_err(MetadataDbError::from)?;
        owner_identity(&owners).map(Some)
    }

    /// Read the owner from the same snapshot as the rows.
    /// Shared metadata stores have no generation owner and return `None`.
    pub fn read_snapshot_owner(
        txn: &ReadTransaction,
    ) -> Result<Option<SpaceIdentity>, SpaceRecordsError> {
        let owners = match txn.open_table(OWNER_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
            Err(error) => return Err(MetadataDbError::from(error).into()),
        };
        owner_identity(&owners).map(Some)
    }

    /// List rows and keys must belong to the admitted generation.
    pub fn require_snapshot_owner(
        txn: &ReadTransaction,
        pinned: SpaceIdentity,
    ) -> Result<(), SpaceRecordsError> {
        match Self::read_snapshot_owner(txn)? {
            Some(owner) if owner == pinned => Ok(()),
            Some(_) => Err(SpaceRecordsError::OwnerRecordMismatch),
            None => Err(SpaceRecordsError::MissingOwnerRecord),
        }
    }

    pub fn with_statement_maintainers(
        mut self,
        maintainers: Option<&std::sync::Arc<crate::StatementMaintainers>>,
    ) -> Self {
        self.statement_maintainers = maintainers.cloned();
        self
    }

    /// Defer this generation's transaction durability to its shard checkpoint.
    #[must_use]
    pub fn with_checkpoint_durability(mut self, checkpoint: Arc<CheckpointDurability>) -> Self {
        self.checkpoint_durability = Some(checkpoint);
        self
    }

    pub fn with_forget_grace(mut self, forget_grace: ForgetGrace) -> Self {
        self.forget_grace = forget_grace;
        self
    }

    /// Set the history retention for stores opened by this pin.
    #[must_use]
    pub fn with_history_retention(mut self, history_retention: HistoryRetention) -> Self {
        self.history_retention = history_retention;
        self
    }

    fn configure_store(&self, db: MetadataDb) -> MetadataDb {
        let db = db
            .with_forget_grace(self.forget_grace)
            .with_history_retention(self.history_retention);
        let db = if self.checkpoint_durability.is_some() {
            db.with_deferred_commits(&self.diagnostic_path)
        } else {
            db
        };
        match &self.statement_maintainers {
            Some(maintainers) => db.with_statement_maintainers(maintainers.clone()),
            None => db,
        }
    }

    /// Caller retains the matching resident lifecycle and counted use. The
    /// engine must be the one opened with this pin by open_clean_pinned.
    /// All identity checks precede the single scoped receipt/row transaction.
    pub fn read_active_creation(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
    ) -> Result<(SpaceCreateReceipt, SpaceMetadata), SpaceRegistrationError> {
        self.require_active_engine(db, active)?;
        let txn = db.read_txn()?;
        super::space_registration::read_active_registration_transaction(
            &txn,
            &self.owner,
            active.intent(),
            namespace,
        )
    }

    fn require_active_engine(
        &self,
        db: &MetadataDb,
        active: SpacePlacement,
    ) -> Result<(), SpaceRecordsError> {
        if active.intent().identity() != self.identity()
            || db.path() != self.generation.records_path()
        {
            return Err(SpaceRecordsError::WrongGeneration);
        }
        let PlacementState::Active(evidence) = active.state() else {
            return Err(SpaceRecordsError::InactivePlacement);
        };
        if evidence.key_binding() != *self.owner.binding().as_bytes() {
            return Err(SpaceRecordsError::KeyBindingMismatch);
        }
        let file = self
            .generation
            .records_file()
            .metadata()
            .map_err(SpaceRecordsError::from)?;
        if !file.is_file() || file.nlink() != 1 || self.file_identity() != evidence.file() {
            return Err(SpaceRecordsError::FileEvidenceMismatch);
        }
        Ok(())
    }

    /// Validate the opened owner record and existing scoped registry row in
    /// the transaction about to commit an ENCODE.
    pub fn require_encode_owner(
        &self,
        db: &MetadataDb,
        txn: &WriteTransaction,
        namespace: NamespaceId,
        active: SpacePlacement,
    ) -> Result<(), MetadataSinkError> {
        self.require_active_engine(db, active)
            .map_err(|error| MetadataSinkError::ScopeMismatch(error.to_string()))?;
        let owners = txn.open_table(OWNER_TABLE).map_err(encode_owner_storage)?;
        let stored = owners
            .get(OWNER_KEY)
            .map_err(encode_owner_storage)?
            .ok_or_else(|| {
                MetadataSinkError::Corruption("space records owner record is missing".into())
            })?;
        self.owner
            .require_exact(stored.value())
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let key = space_key(namespace.raw(), self.identity().space().into());
        let spaces = txn.open_table(SPACES_TABLE).map_err(encode_owner_storage)?;
        let row = spaces
            .get(key)
            .map_err(encode_owner_storage)?
            .ok_or_else(|| {
                MetadataSinkError::ScopeMismatch("local space registry row is missing".into())
            })?;
        let row = row.value();
        if row.created_at_unix_nanos != active.intent().created_at_unix_nanos()
            || row.activity != SpaceActivity::Active
        {
            return Err(MetadataSinkError::ScopeMismatch(
                "local space registry row is not the active placement's creation".into(),
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.generation.identity()
    }

    /// Borrow the generation descriptor pin for scoped frame I/O.
    #[must_use]
    pub fn generation(&self) -> &PinnedSpaceGeneration {
        &self.generation
    }

    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.generation.file_identity()
    }

    /// Compare the immutable physical locator before installing a local owner.
    #[must_use]
    pub fn matches_paths(&self, paths: &SpaceGenerationPaths) -> bool {
        self.identity() == paths.identity() && self.diagnostic_path == paths.records()
    }

    /// The caller must hold its matching live lifecycle and key leases.
    pub fn pin(
        paths: &SpaceGenerationPaths,
        placement: SpacePlacement,
        snapshot: GenerationKeySnapshot,
    ) -> Result<Self, SpaceRecordsError> {
        if placement.intent().identity() != paths.identity()
            || snapshot.identity() != paths.identity()
        {
            return Err(SpaceRecordsError::WrongGeneration);
        }
        let PlacementState::Active(evidence) = placement.state() else {
            return Err(SpaceRecordsError::InactivePlacement);
        };
        if evidence.key_binding() != *snapshot.binding().as_bytes() {
            return Err(SpaceRecordsError::KeyBindingMismatch);
        }
        let generation = PinnedSpaceGeneration::open_published(paths, evidence.file())?;
        Ok(Self {
            owner: SpaceRecordsOwnerRecord::from_snapshot(snapshot, generation.file_identity()),
            generation,
            diagnostic_path: paths.records(),
            statement_maintainers: None,
            checkpoint_durability: None,
            forget_grace: ForgetGrace::DEFAULT,
            history_retention: HistoryRetention::default(),
        })
    }

    /// Validate the clean pinned inode using a read-only engine before any
    /// writable open. The probe releases its lock before the existing-only
    /// opener takes it, under the caller's uninterrupted lifecycle lease.
    /// A dirty inode must be reconciled by the authorized recovery owner.
    pub fn open_clean(self, cache_bytes: NonZeroUsize) -> Result<MetadataDb, SpaceRecordsError> {
        let (mut db, pin) = self.open_clean_pinned(cache_bytes)?;
        db.path = pin.diagnostic_path;
        Ok(db)
    }

    /// Retain the exact descriptor pin with the engine owner. The caller must
    /// keep both private and close the database before releasing this pin.
    pub fn open_clean_pinned(
        self,
        cache_bytes: NonZeroUsize,
    ) -> Result<(MetadataDb, Self), SpaceRecordsError> {
        let durable_lsn = self.probe_clean(cache_bytes)?;
        let descriptor_path = self.generation.records_path();
        let checkpoint = self.checkpoint_durability.clone().unwrap_or_default();
        let mut builder = Database::builder();
        builder
            .set_cache_size(cache_bytes.get())
            .set_repair_callback(|repair| repair.abort());
        let db = checkpoint
            .open_store(&descriptor_path, &builder, false, std::convert::identity)
            .map_err(engine_error)?;
        validate_space_owner(&db, &self.owner)?;
        let db = MetadataDb::from_opened(db, descriptor_path, durable_lsn, checkpoint);
        Ok((self.configure_store(db), self))
    }

    /// Check for a term baseline under the current native analysis and within the records frontier.
    pub fn probe_lexical_corpus(
        &self,
        cache_bytes: NonZeroUsize,
        fingerprint: AnalyzerFingerprint,
    ) -> Result<bool, SpaceRecordsError> {
        let reader = self.clean_reader(cache_bytes)?;
        load_durable_lsn(&reader)?;
        let txn = reader.begin_read().map_err(MetadataDbError::from)?;
        Ok(lexical_records_coverage(&txn, fingerprint)?.is_some())
    }

    /// Check the attested records without opening a writable engine.
    pub fn probe_clean(&self, cache_bytes: NonZeroUsize) -> Result<u64, SpaceRecordsError> {
        Ok(load_durable_lsn(&self.clean_reader(cache_bytes)?)?)
    }

    fn clean_reader(
        &self,
        cache_bytes: NonZeroUsize,
    ) -> Result<redb::ReadOnlyDatabase, SpaceRecordsError> {
        let reader = Database::builder()
            .set_cache_size(cache_bytes.get())
            .set_repair_callback(|repair| repair.abort())
            .open_read_only(self.generation.records_path())
            .map_err(engine_error)?;
        validate_space_owner(&reader, &self.owner)?;
        Ok(reader)
    }

    /// Open the attested Active inode during exclusive replay. redb may
    /// repair its committed pages before the owner record is read.
    pub fn open_for_replay(
        self,
        cache_bytes: NonZeroUsize,
    ) -> Result<(MetadataDb, Self), SpaceRecordsError> {
        self.open_for_replay_with_repair(cache_bytes, Arc::default)
            .map(|(db, pin, _)| (db, pin))
    }

    /// Report whether redb performed a full allocator repair.
    pub fn open_for_replay_with_repair(
        self,
        cache_bytes: NonZeroUsize,
        shard_checkpoint: impl FnOnce() -> Arc<CheckpointDurability>,
    ) -> Result<(MetadataDb, Self, bool), SpaceRecordsError> {
        let checkpoint = self
            .checkpoint_durability
            .clone()
            .unwrap_or_else(shard_checkpoint);
        let repaired = std::rc::Rc::new(std::cell::Cell::new(false));
        let observed = std::rc::Rc::clone(&repaired);
        let descriptor_path = self.generation.records_path();
        let mut builder = Database::builder();
        builder
            .set_cache_size(cache_bytes.get())
            .set_repair_callback(move |_| observed.set(true));
        let db = checkpoint
            .open_store(&descriptor_path, &builder, false, std::convert::identity)
            .map_err(engine_error)?;
        validate_space_owner(&db, &self.owner)?;
        let durable_lsn = load_durable_lsn(&db)?;
        let db = MetadataDb::from_opened(db, descriptor_path, durable_lsn, checkpoint);
        Ok((self.configure_store(db), self, repaired.get()))
    }
}

fn encode_owner_storage(error: impl std::fmt::Display) -> MetadataSinkError {
    MetadataSinkError::Transient(error.to_string())
}

pub fn engine_error(error: redb::DatabaseError) -> SpaceRecordsError {
    match error {
        redb::DatabaseError::RepairAborted => SpaceRecordsError::RepairRequired,
        other => SpaceRecordsError::Database(other),
    }
}

/// The time every space's built-in schema rows carry. A space's records hold
/// the same built-in schema bytes on every replica, in every space, and after
/// every rebuild, so the seed time is fixed rather than read from the clock.
const SPACE_SYSTEM_SCHEMA_SEEDED_AT_UNIX_NANOS: u64 = 0;

/// Materialize the owner record, tables and built-in schema atomically.
fn initialize_space_schema(
    db: &Database,
    owner: &SpaceRecordsOwnerRecord,
    schema: &ActiveSchemaSnapshot,
) -> Result<(), SpaceRecordsError> {
    let txn = db.begin_write().map_err(MetadataDbError::from)?;
    txn.open_table(OWNER_TABLE)
        .map_err(MetadataDbError::from)?
        .insert(OWNER_KEY, owner.to_bytes().as_slice())
        .map_err(MetadataDbError::from)?;
    txn.open_table(RECORDS_FILE_TABLE)
        .map_err(MetadataDbError::from)?
        .insert((), owner.file.as_bytes())
        .map_err(MetadataDbError::from)?;
    crate::tables::materialize_all_tables(&txn).map_err(MetadataDbError::from)?;
    crate::space_history::initialize_history(&txn).map_err(MetadataDbError::from)?;
    crate::system_schema::seed_system_schema_in(&txn, SPACE_SYSTEM_SCHEMA_SEEDED_AT_UNIX_NANOS)
        .map_err(MetadataDbError::from)?;
    txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
        .map_err(MetadataDbError::from)?
        .insert(
            (),
            (schema.effective_epoch(), *schema.generation_id().as_bytes()),
        )
        .map_err(MetadataDbError::from)?;
    txn.commit().map_err(MetadataDbError::from)?;
    Ok(())
}

fn validate_space_owner(
    db: &impl ReadableDatabase,
    owner_record: &SpaceRecordsOwnerRecord,
) -> Result<(), SpaceRecordsError> {
    let txn = db.begin_read().map_err(MetadataDbError::from)?;
    validate_space_records_transaction(&txn, owner_record)
}

/// Internal sibling seam: no database or transaction is returned by the facade.
pub fn validate_space_records_transaction(
    txn: &ReadTransaction,
    owner_record: &SpaceRecordsOwnerRecord,
) -> Result<(), SpaceRecordsError> {
    let owners = match txn.open_table(OWNER_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => {
            return Err(SpaceRecordsError::MissingOwnerRecord);
        }
        Err(error) => return Err(MetadataDbError::from(error).into()),
    };
    let owner = owners
        .get(OWNER_KEY)
        .map_err(MetadataDbError::from)?
        .ok_or(SpaceRecordsError::MissingOwnerRecord)?;
    owner_record
        .require_exact(owner.value())
        .map_err(|error| match error {
            SpaceRecordsOwnerRecordError::Mismatch => SpaceRecordsError::OwnerRecordMismatch,
            other => SpaceRecordsError::OwnerRecordFormat(other),
        })?;
    let file = match txn.open_table(RECORDS_FILE_TABLE) {
        Ok(table) => table
            .get(())
            .map_err(MetadataDbError::from)?
            .map(|row| row.value()),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(MetadataDbError::from(error).into()),
    };
    if file != Some(owner_record.file.as_bytes()) {
        return Err(SpaceRecordsError::RecordsFileMismatch);
    }
    crate::space_stats::require_index_count_layout(txn).map_err(MetadataDbError::from)?;
    crate::claim_version_postings::require_layout(txn).map_err(MetadataDbError::from)?;
    crate::tables::entity_mention::validate_entity_facet_tables(txn)
        .map_err(MetadataDbError::from)?;
    Ok(())
}

/// Private module-tree owner for one explicitly attested staged inode. Caller
/// holds current control and custody exclusivity; this never admits Active data.
pub struct AttestedStageRecords {
    pin: PinnedSpaceGeneration,
    owner: SpaceRecordsOwnerRecord,
    initializing: SpacePlacement,
    namespace: brain_core::NamespaceId,
}

pub enum StageClassification {
    Clean(crate::SpaceCreateReceipt),
    RepairRequired(Box<AttestedStageRepair>),
}

/// Only an actual read-only RepairRequired result constructs this capability.
/// No raw database or generic callback is returned to the provisioning caller.
pub struct AttestedStageRepair {
    stage: AttestedStageRecords,
}

impl AttestedStageRecords {
    pub fn new(
        pin: PinnedSpaceGeneration,
        snapshot: GenerationKeySnapshot,
        initializing: SpacePlacement,
        namespace: brain_core::NamespaceId,
    ) -> Result<Self, crate::SpaceRegistrationError> {
        let stage = Self {
            owner: SpaceRecordsOwnerRecord::from_snapshot(snapshot, pin.file_identity()),
            pin,
            initializing,
            namespace,
        };
        stage.require_attestation(initializing, stage.owner.identity(), stage.owner.binding())?;
        Ok(stage)
    }

    fn require_attestation(
        &self,
        current: SpacePlacement,
        identity: SpaceIdentity,
        binding: brain_crypto::GenerationBindingId,
    ) -> Result<(), crate::SpaceRegistrationError> {
        use crate::SpaceRegistrationError;
        let PlacementState::Initializing(evidence) = current.state() else {
            return Err(SpaceRegistrationError::NotInitializing);
        };
        if current != self.initializing {
            return Err(SpaceRegistrationError::AttestationNotCurrent);
        }
        if identity != current.intent().identity() || self.pin.identity() != identity {
            return Err(SpaceRegistrationError::WrongGeneration);
        }
        let metadata = self
            .pin
            .records_file()
            .metadata()
            .map_err(SpaceRecordsError::from)?;
        let actual = self.pin.file_identity();
        if binding != self.owner.binding()
            || evidence.key_binding() != *binding.as_bytes()
            || !metadata.is_file()
            || metadata.nlink() != 1
            || metadata.len() == 0
            || actual != evidence.file()
        {
            return Err(SpaceRegistrationError::AttestationEvidenceMismatch);
        }
        Ok(())
    }

    pub fn classify(
        self,
        cache_bytes: NonZeroUsize,
    ) -> Result<StageClassification, crate::SpaceRegistrationError> {
        use super::space_registration::verify_registration_read_only;
        use crate::SpaceRegistrationError;
        self.require_attestation(
            self.initializing,
            self.owner.identity(),
            self.owner.binding(),
        )?;
        match verify_registration_read_only(
            &self.pin,
            &self.owner,
            self.initializing.intent(),
            self.namespace,
            cache_bytes,
        ) {
            Ok(receipt) => Ok(StageClassification::Clean(receipt)),
            Err(SpaceRegistrationError::Records(SpaceRecordsError::RepairRequired)) => Ok(
                StageClassification::RepairRequired(Box::new(AttestedStageRepair { stage: self })),
            ),
            Err(error) => Err(error),
        }
    }
}

impl AttestedStageRepair {
    /// Existing-only repair through the same pin retained by classification.
    /// Close and sync happen even when the repaired own receipt is invalid.
    pub fn repair(
        self,
        current: SpacePlacement,
        snapshot: GenerationKeySnapshot,
        cache_bytes: NonZeroUsize,
    ) -> Result<crate::SpaceCreateReceipt, crate::SpaceRegistrationError> {
        use super::space_registration::validate_registration_transaction;
        self.stage
            .require_attestation(current, snapshot.identity(), snapshot.binding())?;
        let mut builder = Database::builder();
        builder.set_cache_size(cache_bytes.get());
        // This is the sole permitted existing-only repairing open. There is no
        // creating API or fallback and no writable handle leaves this method.
        let result = match CheckpointDurability::default().open_store(
            &self.stage.pin.records_path(),
            &builder,
            false,
            std::convert::identity,
        ) {
            Ok(db) => {
                let result = (|| {
                    let txn = db.begin_read()?;
                    validate_registration_transaction(
                        &txn,
                        &self.stage.owner,
                        current.intent(),
                        self.stage.namespace,
                    )
                })();
                drop(db);
                result
            }
            Err(error) => Err(engine_error(error).into()),
        };
        // Repair may change bytes even on a failed own-receipt check. Keep the
        // original inode pinned through owning Drop and the durability boundary.
        self.stage
            .pin
            .records_file()
            .sync_all()
            .map_err(SpaceRecordsError::from)?;
        result
    }
}

fn owner_identity(
    table: &impl ReadableTable<&'static str, &'static [u8]>,
) -> Result<SpaceIdentity, SpaceRecordsError> {
    let owner = table
        .get(OWNER_KEY)
        .map_err(MetadataDbError::from)?
        .ok_or(SpaceRecordsError::MissingOwnerRecord)?;
    let bytes = owner.value();
    let ([namespace, space, generation, _binding], []) = bytes.as_chunks::<16>() else {
        return Err(SpaceRecordsError::OwnerRecordFormat(
            SpaceRecordsOwnerRecordError::Length(bytes.len()),
        ));
    };
    SpaceIdentity::new(
        NamespaceUuid::from_bytes(*namespace),
        SpaceId::from(*space),
        uuid::Uuid::from_bytes(*generation),
    )
    .map_err(SpaceRecordsOwnerRecordError::from)
    .map_err(SpaceRecordsError::OwnerRecordFormat)
}

#[cfg(test)]
mod records_owner_tests {
    use super::*;

    #[test]
    fn memories_read_row_ports_snapshot_owner_format() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        txn.open_table(OWNER_TABLE)
            .unwrap()
            .insert(OWNER_KEY, &[1; 63][..])
            .unwrap();
        txn.commit().unwrap();

        assert!(matches!(
            PublishedSpaceRecords::read_snapshot_owner(&db.begin_read().unwrap()),
            Err(SpaceRecordsError::OwnerRecordFormat(
                SpaceRecordsOwnerRecordError::Length(63)
            ))
        ));
    }

    #[test]
    fn memories_records_owner_parse() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        let read_owner = || PublishedSpaceRecords::read_records_owner(&txn);

        assert_eq!(read_owner().unwrap(), None);
        drop(txn.open_table(OWNER_TABLE).unwrap());
        assert!(matches!(
            read_owner(),
            Err(SpaceRecordsError::MissingOwnerRecord)
        ));

        let namespace = [1; 16];
        let space = [2; 16];
        let generation = [3; 16];
        let binding = [4; 16];
        let bytes = [namespace, space, generation, binding].concat();
        let insert_owner = |bytes: &[u8]| {
            txn.open_table(OWNER_TABLE)
                .unwrap()
                .insert(OWNER_KEY, bytes)
                .unwrap();
        };
        insert_owner(&bytes);
        let expected = SpaceIdentity::new(
            NamespaceUuid::from_bytes(namespace),
            SpaceId::from(space),
            uuid::Uuid::from_bytes(generation),
        )
        .unwrap();
        assert_eq!(read_owner().unwrap(), Some(expected));

        insert_owner(&bytes[..63]);
        assert!(matches!(
            read_owner(),
            Err(SpaceRecordsError::OwnerRecordFormat(
                SpaceRecordsOwnerRecordError::Length(63)
            ))
        ));

        let mut long_row = bytes;
        long_row.push(0);
        insert_owner(&long_row);
        assert!(matches!(
            read_owner(),
            Err(SpaceRecordsError::OwnerRecordFormat(
                SpaceRecordsOwnerRecordError::Length(65)
            ))
        ));

        insert_owner(&[namespace, space, [0; 16], binding].concat());
        assert!(matches!(
            read_owner(),
            Err(SpaceRecordsError::OwnerRecordFormat(
                SpaceRecordsOwnerRecordError::Identity(SpaceLayoutError::NilIdentity("generation"))
            ))
        ));
    }
}

#[cfg(test)]
mod space_encode_commit {
    use std::fs;
    use std::num::{NonZeroU32, NonZeroU64};
    use std::sync::Arc;

    use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
    use brain_core::time::{TimePoint, TimePrecision};
    use brain_core::{
        EdgeKind, EdgeKindRef, EdgeOrigin, MemoryId, MemoryKind, NodeRef, RequestId, SessionId,
        SpaceId, TxnId, VECTOR_DIM,
    };
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_storage::wal::payload::{
        EncodePayload, ForgetMode, ForgetPayload, ForgetReason, LinkPayload, SpaceEncodeEffects,
        SpaceEncodePayload, SpaceEncodePayloadError, SpaceEncodeStage, SpaceTransactionOperation,
        SpaceTransactionPayload, UnlinkPayload,
    };
    use brain_storage::wal::Lsn;
    use brain_storage::NamespaceCatalog;

    use super::*;
    use crate::recovery::memory::{seal_encode_payloads, seal_encode_source_context};
    use crate::tables::entity_mention::InMemoryEntityKeys;
    use crate::tables::memory::MEMORIES_TABLE;
    use crate::{
        read_space_encode_receipt, GenerationKeyState, GenerationRootKeys, RowScope,
        SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation,
        StagedSpaceRegistration,
    };

    const NAMESPACE: NamespaceId = NamespaceId(7);
    const TEXT: &str = "owned café";
    const LSN: Lsn = Lsn(41);
    const CREATED: u64 = 217;
    const CACHE: NonZeroUsize = NonZeroUsize::new(1024 * 1024).unwrap();

    #[test]
    fn records_admission_refuses_missing_entity_facet_tables() {
        for table in ["entity_facet_members", "entity_facet_totals"] {
            let Fixture { db, pin, _root, .. } = Fixture::new();
            let txn = db.write_txn().unwrap();
            assert!(txn
                .delete_table(TableDefinition::<(), ()>::new(table))
                .unwrap());
            txn.commit().unwrap();
            drop(db);

            assert!(matches!(
                pin.open_clean(CACHE),
                Err(SpaceRecordsError::Metadata(MetadataDbError::Table(
                    redb::TableError::TableDoesNotExist(ref name)
                ))) if name == table
            ));
        }
    }

    #[test]
    fn memories_history_retention_reaches_writers() {
        fn assert_retention(db: &MetadataDb, expected: HistoryRetention) {
            assert_eq!(db.history_retention(), expected);
            let txn = db.statement_write_txn().unwrap();
            assert_eq!(txn.history_retention(), expected);
            txn.abort().unwrap();
        }

        let Fixture { db, pin, _root, .. } = Fixture::new();
        let boot_default = HistoryRetention::new(
            NonZeroU32::new(5_000).unwrap(),
            NonZeroU64::new(30 * 24 * 60 * 60 * 1_000_000_000).unwrap(),
        );
        assert_retention(&db, boot_default);
        drop(db);

        let retention = HistoryRetention::new(
            NonZeroU32::new(7).unwrap(),
            NonZeroU64::new(1_000_000_000).unwrap(),
        );
        let (db, pin) = pin
            .with_history_retention(retention)
            .open_clean_pinned(CACHE)
            .unwrap();
        assert_retention(&db, retention);
        drop(db);

        let (db, pin) = pin.open_for_replay(CACHE).unwrap();
        assert_retention(&db, retention);
        drop(db);

        let (db, pin, _) = pin
            .open_for_replay_with_repair(CACHE, Arc::default)
            .unwrap();
        assert_retention(&db, retention);
        drop(db);

        let db = pin.open_clean(CACHE).unwrap();
        assert_retention(&db, retention);
    }

    #[test]
    fn memories_history_store_owner_expiry() {
        use crate::{
            append_history, HistoryChange, HistoryEvent, HistoryPosition, HistorySnapshot,
        };
        use redb::ReadableTableMetadata;

        const ENTRIES: TableDefinition<&[u8], &[u8]> = TableDefinition::new("__memory_history");
        type AgeKey = ((u64, u64, u16, u16), u128);
        const AGE: TableDefinition<AgeKey, ()> = TableDefinition::new("__memory_history_by_age");
        let retention =
            HistoryRetention::new(NonZeroU32::new(100).unwrap(), NonZeroU64::new(10).unwrap());
        let budget = NonZeroUsize::new(2).unwrap();
        let restored = HistoryEvent {
            change: HistoryChange::Restored,
            by_memory: None,
            actor: None,
        };

        for rows in [10, 25] {
            let fixture = Fixture::new();
            let body = fixture.body();
            let memory = body.memory_id;
            let stored_at = fixture.commit(body).unwrap().ingested_at();
            let Fixture {
                db,
                pin,
                active,
                _root,
                ..
            } = fixture;
            let txn = db.write_txn().unwrap();
            for index in 1..rows {
                let at = stored_at + if index <= 2 { index } else { 20 };
                append_history(
                    &txn,
                    memory,
                    at,
                    LSN.raw() + index,
                    std::slice::from_ref(&restored),
                    db.history_retention(),
                )
                .unwrap();
            }
            txn.commit().unwrap();
            drop(db);
            let (db, pin) = pin
                .with_history_retention(retention)
                .open_clean_pinned(CACHE)
                .unwrap();
            assert!(pin.read_active_creation(&db, NAMESPACE, active).is_ok());
            let now = stored_at + 20;
            let page = || {
                let read = db.read_txn().unwrap();
                HistorySnapshot::open(&read, retention, 0)
                    .unwrap()
                    .page(memory, None, NonZeroUsize::new(25).unwrap())
                    .unwrap()
            };
            let physical_counts = || {
                let read = db.read_txn().unwrap();
                (
                    read.open_table(ENTRIES).unwrap().len().unwrap(),
                    read.open_table(AGE).unwrap().len().unwrap(),
                )
            };
            let txn = db.write_txn().unwrap();
            let (second_key, second_value) = {
                let mut table = txn.open_table(ENTRIES).unwrap();
                let key = table
                    .iter()
                    .unwrap()
                    .nth(1)
                    .unwrap()
                    .unwrap()
                    .0
                    .value()
                    .to_vec();
                let value = table
                    .remove(key.as_slice())
                    .unwrap()
                    .unwrap()
                    .value()
                    .to_vec();
                (key, value)
            };
            txn.commit().unwrap();

            // The second expired age key has no entry. Refusal must undo the
            // first deletion and its watermark update.
            assert!(matches!(
                PublishedSpaceRecords::expire_history(
                    db.statement_write_txn().unwrap(),
                    NAMESPACE,
                    now,
                    budget
                ),
                Err(SpaceRecordsError::History(
                    crate::HistoryStoreError::InconsistentIndex
                ))
            ));
            assert_eq!(physical_counts(), (rows - 1, rows));
            let txn = db.write_txn().unwrap();
            txn.open_table(ENTRIES)
                .unwrap()
                .insert(second_key.as_slice(), second_value.as_slice())
                .unwrap();
            txn.commit().unwrap();
            assert!(page().truncated_before.is_none());

            let expire = || {
                PublishedSpaceRecords::expire_history(
                    db.statement_write_txn().unwrap(),
                    NAMESPACE,
                    now,
                    budget,
                )
                .unwrap()
            };
            assert_eq!(expire(), 2);
            assert_eq!(physical_counts(), (rows - 2, rows - 2));
            assert_eq!(
                page().truncated_before,
                Some(HistoryPosition::new(stored_at + 1, LSN.raw() + 1, 0))
            );
            assert_eq!(expire(), 1);
            assert_eq!(physical_counts(), (rows - 3, rows - 3));
            let retained = page();
            assert_eq!(
                retained.truncated_before,
                Some(HistoryPosition::new(stored_at + 2, LSN.raw() + 2, 0))
            );
            assert_eq!(retained.items.len() as u64, rows - 3);
            assert_eq!(
                retained.items[0].position,
                HistoryPosition::new(now, LSN.raw() + 3, 0)
            );
            assert_eq!(expire(), 0);
            drop(db);
            drop(pin);
        }
    }

    #[test]
    fn retained_versions_expire_within_the_owner_grant() {
        use brain_core::nodes::relation::ValidityInterval;
        use brain_core::{EntityId, EntityTypeId, RelationId, StatementId};

        use crate::{
            append_history, HistoryChange, HistoryEvent, RecordStamp, VersionDisposition,
            VersionRead, VersionRow, VersionWriter,
        };

        let fixture = Fixture::new();
        let retention = HistoryRetention::new(NonZeroU32::MIN, NonZeroU64::new(10).unwrap());
        let db = fixture.db.with_history_retention(retention);
        let scope = RowScope::new(NAMESPACE, fixture.pin.identity().space());
        let statement = VersionRow::Statement(StatementId::from_bytes([1; 16]));
        let relation = VersionRow::Relation(RelationId::from_bytes([2; 16]));
        let alias = VersionRow::Alias {
            entity_type: EntityTypeId::from(1),
            name_tag: [3; crate::tables::entity_mention::NAME_TAG_LEN],
            entity: EntityId::from_bytes([3; 16]),
        };
        let sibling_scopes = [
            RowScope::new(NAMESPACE, SpaceId::from([8; 16])),
            RowScope::from_bytes(NAMESPACE.raw() + 1, scope.space_id_bytes),
        ];
        let write = db.write_txn().unwrap();
        for scope in [scope, sibling_scopes[0], sibling_scopes[1]] {
            let mut writer = VersionWriter::open(&write, scope).unwrap();
            for (position, at) in (1..).zip([2, 4, 6, 10]) {
                for row in [statement, relation, alias] {
                    writer
                        .put(
                            RecordStamp::new(at, position, 0),
                            row,
                            ValidityInterval::stored(None, None),
                            VersionDisposition::Value,
                            &at.to_be_bytes(),
                        )
                        .unwrap();
                }
            }
        }
        append_history(
            &write,
            MemoryId::pack(NAMESPACE.raw(), 1, 1),
            1,
            1,
            &[HistoryEvent {
                change: HistoryChange::Stored,
                by_memory: None,
                actor: None,
            }],
            retention,
        )
        .unwrap();
        write.commit().unwrap();

        let pinned = db.read_txn().unwrap();
        let original = VersionRead::open(&pinned, scope, Some(2)).unwrap();
        let expire = |now| {
            PublishedSpaceRecords::expire_history(
                db.statement_write_txn().unwrap(),
                NAMESPACE,
                now,
                NonZeroUsize::new(2).unwrap(),
            )
            .unwrap()
        };
        for expected in [2, 2, 2, 2, 1, 0] {
            assert_eq!(expire(20), expected, "one grant covers both history stores");
        }

        let read = db.read_txn().unwrap();
        assert!(matches!(
            VersionRead::open(&read, scope, Some(8)),
            Err(VersionStoreError::BeforeFloor {
                cutoff: 8,
                floor: 9
            })
        ));
        let anchor = VersionRead::open(&read, scope, Some(9)).unwrap();
        assert_eq!(anchor.record(), Some(RecordStamp::new(6, 3, 0)));
        for row in [statement, relation, alias] {
            assert_eq!(
                anchor.image(row).unwrap().unwrap().payload(),
                &6u64.to_be_bytes()
            );
        }

        for expected in [2, 2, 0] {
            assert_eq!(expire(21), expected);
        }
        assert_eq!(expire(19), 0);
        let read = db.read_txn().unwrap();
        assert!(matches!(
            VersionRead::open(&read, scope, Some(9)),
            Err(VersionStoreError::BeforeFloor {
                cutoff: 9,
                floor: 10
            })
        ));
        let head = VersionRead::open(&read, scope, Some(10)).unwrap();
        assert_eq!(head.record(), Some(RecordStamp::new(10, 4, 0)));
        assert_eq!(
            PublishedSpaceRecords::oldest_history_stamp(&read, scope).unwrap(),
            None
        );
        assert_eq!(
            original.image(statement).unwrap().unwrap().payload(),
            &2u64.to_be_bytes()
        );
        for sibling in sibling_scopes {
            let sibling = VersionRead::open(&read, sibling, Some(2)).unwrap();
            assert_eq!(
                sibling.image(statement).unwrap().unwrap().payload(),
                &2u64.to_be_bytes()
            );
        }
    }

    struct Fixture {
        db: MetadataDb,
        pin: PublishedSpaceRecords,
        active: SpacePlacement,
        paths: SpaceGenerationPaths,
        custody: GenerationKeystore<Arc<MemoryReplica>>,
        ring: KeyRing,
        _root: tempfile::TempDir,
    }

    impl Fixture {
        fn scope(&self) -> RowScope {
            RowScope::new(NAMESPACE, self.pin.identity().space())
        }

        fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            let catalog =
                NamespaceCatalog::reconcile(root.path(), &[(NAMESPACE.raw(), "fixture".into())])
                    .unwrap();
            let namespace_paths = catalog.lookup(NAMESPACE).unwrap();
            fs::create_dir_all(namespace_paths.root()).unwrap();
            let control = MetadataDb::open(namespace_paths.metadata_db()).unwrap();
            let limit = NonZeroU64::MIN;
            SpacePlacements::new(control.db(), namespace_paths.uuid(), limit)
                .unwrap()
                .initialize()
                .unwrap();
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            let signer = LogSigner::generate().unwrap();
            let mut custody = GenerationKeystore::create(
                &root.path().join("custody"),
                Arc::new(MemoryReplica::new()),
                signer.verifier(),
            )
            .unwrap();
            let active = {
                let mut continuation = SpacePublicationContinuation::new(
                    &control,
                    &catalog,
                    NAMESPACE,
                    &mut custody,
                    &ring,
                    CACHE,
                    limit,
                )
                .unwrap();
                let registration = StagedSpaceRegistration::new(
                    namespace_paths.uuid(),
                    SpaceId::from([7; 16]),
                    [4; 16],
                    19,
                    "fixture".into(),
                    None,
                )
                .unwrap();
                let SpaceProvisionOutcome::Published(receipt) =
                    continuation.provision_first(registration).unwrap()
                else {
                    panic!("fresh fixture did not publish its generation");
                };
                continuation
                    .active_after_publication(receipt)
                    .unwrap()
                    .placement()
            };
            let identity = active.intent().identity();
            let paths = SpaceGenerationPaths::new(root.path(), &namespace_paths, identity).unwrap();
            let (db, pin) = Self::open(&paths, active, &mut custody, &ring);
            Self {
                db,
                pin,
                active,
                paths,
                custody,
                ring,
                _root: root,
            }
        }

        fn open(
            paths: &SpaceGenerationPaths,
            active: SpacePlacement,
            custody: &mut GenerationKeystore<Arc<MemoryReplica>>,
            ring: &KeyRing,
        ) -> (MetadataDb, PublishedSpaceRecords) {
            let identity = active.intent().identity();
            let GenerationKeyState::Live(snapshot) =
                GenerationRootKeys::new(identity, custody, ring)
                    .unwrap()
                    .lookup_existing()
                    .unwrap()
            else {
                panic!("fresh fixture did not retain the generation root key");
            };
            let (db, pin) = PublishedSpaceRecords::pin(paths, active, snapshot)
                .unwrap()
                .open_clean_pinned(CACHE)
                .unwrap();
            assert!(pin.read_active_creation(&db, NAMESPACE, active).is_ok());
            let db = db.with_entity_keys(Arc::new(InMemoryEntityKeys::new([9; 32])));
            (db, pin)
        }

        fn reopen(self) -> Self {
            let Self {
                db,
                pin,
                active,
                paths,
                mut custody,
                ring,
                _root,
            } = self;
            drop(db);
            drop(pin);
            let (db, pin) = Self::open(&paths, active, &mut custody, &ring);
            Self {
                db,
                pin,
                active,
                paths,
                custody,
                ring,
                _root,
            }
        }

        fn body(&self) -> EncodePayload {
            self.body_at(0, 11, TEXT)
        }

        fn body_at(&self, slot: u64, request_byte: u8, text: &str) -> EncodePayload {
            let space = self.pin.identity().space();
            let id = MemoryId::pack(NAMESPACE.raw(), slot, 1);
            let scope = RowScope::new(NAMESPACE, space);
            let keys = self.db.subject_keys(scope);
            let keys = keys
                .as_deref()
                .map(|keys| keys as &dyn crate::SubjectDataKeys);
            let sealed =
                seal_encode_payloads(keys, scope, id, None, text, &[0.25; VECTOR_DIM]).unwrap();
            let source = SourceContext::new(
                SourceContextParts {
                    created_at: Some(
                        CreatedAt::new(TimePoint::Instant(193), TimePrecision::Nanos, None)
                            .unwrap(),
                    ),
                    creator: None,
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    attachments: Vec::new(),
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                text,
            )
            .unwrap();
            EncodePayload {
                sealed_source_context: seal_encode_source_context(
                    keys,
                    scope,
                    id,
                    None,
                    Some(&source),
                )
                .unwrap(),
                memory_id: id,
                request_id: RequestId::from([request_byte; 16]),
                space_id: space,
                namespace_id: NAMESPACE,
                session_id: SessionId(3),
                kind: MemoryKind::Episodic,
                salience_initial: 0.3,
                embedding_model_fp: [0; 16],
                sealed_text: sealed.sealed_text,
                text_len: sealed.text_len,
                sealed_vector: sealed.sealed_vector,
                vector_dims: sealed.vector_dims,
                edges: Vec::new(),
                request_hash: [6; 32],
                response_payload: Vec::new(),
                content_hash: None,
                created_at_unix_nanos: CREATED + slot,
                subject: None,
                tier: 2,
            }
        }

        fn commit(
            &self,
            body: EncodePayload,
        ) -> Result<crate::SpaceEncodeReceipt, MetadataSinkError> {
            let record = SpaceEncodePayload::new(self.pin.identity(), request(), body).unwrap();
            self.pin
                .commit_space_encode(&self.db, NAMESPACE, self.active, LSN, &record)
        }

        fn commit_transaction(
            &self,
            lsn: Lsn,
            transaction: &SpaceTransactionPayload,
        ) -> Result<Vec<crate::SpaceEncodeReceipt>, MetadataSinkError> {
            let keys = self.db.subject_keys(self.scope()).unwrap();
            self.pin.commit_space_transaction_with_keys(
                &self.db,
                NAMESPACE,
                self.active,
                lsn,
                transaction,
                &*keys,
            )
        }

        fn assert_absent(&self, id: MemoryId) {
            let txn = self.db.read_txn().unwrap();
            assert!(
                read_space_encode_receipt(&txn, self.pin.identity(), NAMESPACE, request())
                    .unwrap()
                    .is_none()
            );
            assert!(txn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(id.to_be_bytes())
                .unwrap()
                .is_none());
            assert!(crate::memory_vector_pointer_get(&txn, id)
                .unwrap()
                .is_none());
            assert_eq!(crate::extraction_queue_len(&txn).unwrap(), 0);
            assert!(crate::link_queue(&txn, 1).unwrap().is_empty());
        }
    }

    fn request() -> RequestId {
        RequestId::from([10; 16])
    }

    fn content_hit_fixture() -> (Fixture, EncodePayload) {
        let fixture = Fixture::new();
        let mut body = fixture.body();
        body.content_hash = Some(*blake3::hash(TEXT.as_bytes()).as_bytes());
        fixture.commit(body.clone()).unwrap();
        (fixture, body)
    }

    fn content_request(
        fixture: &Fixture,
        request_byte: u8,
        digest_byte: u8,
        hash: [u8; 32],
    ) -> crate::ContentHitRequest {
        crate::ContentHitRequest::new(
            fixture.pin.identity(),
            NAMESPACE,
            RequestId::from([request_byte; 16]),
            [digest_byte; 32],
            hash,
            SessionId(99),
            None,
        )
        .unwrap()
    }

    fn bind_hit(
        fixture: &Fixture,
        request: &crate::ContentHitRequest,
        schema: bool,
    ) -> Result<Option<crate::SpaceEncodeReceipt>, crate::SpaceEncodeReceiptError> {
        fixture
            .pin
            .commit_content_hit_with_keys(
                &fixture.db,
                NAMESPACE,
                fixture.active,
                request,
                schema,
                fixture
                    .db
                    .subject_keys(fixture.scope())
                    .as_deref()
                    .map(|keys| keys as _),
            )
            .map(|hit| hit.map(|hit| *hit.receipt()))
    }

    #[derive(Debug, PartialEq)]
    struct ContentDataSnapshot {
        rows: Vec<([u8; 16], crate::tables::memory::MemoryMetadata)>,
        fingerprints: Vec<([u8; 64], crate::tables::fingerprint::FingerprintEntry)>,
        macs: Vec<([u8; 32], crate::tables::memory_payload::MemoryPayload)>,
        queue: Vec<(MemoryId, u64)>,
        links: Vec<MemoryId>,
        next_lsn: u64,
        frame: Vec<u8>,
    }

    fn content_snapshot(fixture: &Fixture, id: MemoryId) -> ContentDataSnapshot {
        let txn = fixture.db.read_txn().unwrap();
        let rows = txn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .map(|entry| {
                let (key, value) = entry.unwrap();
                (key.value(), value.value())
            })
            .collect();
        let fingerprints = txn
            .open_table(crate::tables::fingerprint::FINGERPRINTS_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .map(|entry| {
                let (key, value) = entry.unwrap();
                (key.value(), value.value())
            })
            .collect();
        let macs = txn
            .open_table(crate::tables::fingerprint::DEDUP_MAC_KEYS_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .map(|entry| {
                let (key, value) = entry.unwrap();
                (key.value(), value.value())
            })
            .collect();
        let queue = crate::extraction_queue_drain(&txn, 10).unwrap();
        let links = crate::link_queue(&txn, 10).unwrap();
        let next_lsn = txn
            .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap()
            .get(())
            .unwrap()
            .unwrap()
            .value();
        let pointer = crate::memory_vector_pointer_get(&txn, id).unwrap().unwrap();
        let frame = fs::read(
            fixture
                .pin
                .generation()
                .frame_paths()
                .unwrap()
                .vector_segment(pointer.segment),
        )
        .unwrap();
        ContentDataSnapshot {
            rows,
            fingerprints,
            macs,
            queue,
            links,
            next_lsn,
            frame,
        }
    }

    #[test]
    fn content_hit_binding_existing_key_option_preserves_receipt_first_and_empty_miss() {
        let fixture = Fixture::new();
        let request = content_request(&fixture, 30, 31, [5; 32]);
        assert!(fixture
            .pin
            .commit_content_hit_with_keys(
                &fixture.db,
                NAMESPACE,
                fixture.active,
                &request,
                false,
                None
            )
            .unwrap()
            .is_none());
        let (fixture, body) = content_hit_fixture();
        let request = content_request(&fixture, 30, 31, body.content_hash.unwrap());
        let before = content_snapshot(&fixture, body.memory_id);
        assert!(matches!(
            fixture.pin.commit_content_hit_with_keys(
                &fixture.db,
                NAMESPACE,
                fixture.active,
                &request,
                false,
                None
            ),
            Err(crate::SpaceEncodeReceiptError::DedupKey(_))
        ));
        assert_eq!(content_snapshot(&fixture, body.memory_id), before);
        let receipt = bind_hit(&fixture, &request, true).unwrap().unwrap();
        assert_eq!(
            fixture
                .pin
                .commit_content_hit_with_keys(
                    &fixture.db,
                    NAMESPACE,
                    fixture.active,
                    &request,
                    false,
                    None
                )
                .unwrap()
                .map(|hit| *hit.receipt()),
            Some(receipt)
        );
        assert_eq!(content_snapshot(&fixture, body.memory_id), before);
    }

    #[test]
    fn content_hit_binding_keeps_data_unchanged_and_survives_source_deletion() {
        let (fixture, body) = content_hit_fixture();
        let before = content_snapshot(&fixture, body.memory_id);
        let request = content_request(&fixture, 30, 31, body.content_hash.unwrap());
        let receipt = bind_hit(&fixture, &request, true).unwrap().unwrap();
        assert!(receipt.was_deduplicated());
        assert_eq!(receipt.lsn(), Lsn::ZERO);
        assert_eq!(receipt.source_lsn(), LSN);
        assert_eq!(receipt.session_id(), SessionId(99));
        assert_eq!(receipt.salience(), 0.5);
        assert_eq!(receipt.ingested_at(), body.created_at_unix_nanos);
        assert!(receipt.has_active_schema());
        assert!(receipt.queued_stages().next().is_none());
        assert_eq!(content_snapshot(&fixture, body.memory_id), before);
        let fixture = fixture.reopen();
        assert_eq!(bind_hit(&fixture, &request, false).unwrap(), Some(receipt));
        let txn = fixture.db.write_txn().unwrap();
        {
            let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
            let row = rows
                .get(body.memory_id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            rows.insert(
                body.memory_id.to_be_bytes(),
                row.with_encoded_at_lsn(LSN.raw() + 1),
            )
            .unwrap();
        }
        txn.commit().unwrap();
        assert_eq!(bind_hit(&fixture, &request, false).unwrap(), Some(receipt));
        let txn = fixture.db.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .remove(body.memory_id.to_be_bytes())
            .unwrap();
        txn.commit().unwrap();
        let fixture = fixture.reopen();
        assert_eq!(bind_hit(&fixture, &request, false).unwrap(), Some(receipt));
        let conflicting = content_request(&fixture, 30, 32, body.content_hash.unwrap());
        assert!(matches!(
            bind_hit(&fixture, &conflicting, false),
            Err(crate::SpaceEncodeReceiptError::Conflict)
        ));
        assert_eq!(bind_hit(&fixture, &request, false).unwrap(), Some(receipt));
    }

    #[test]
    fn content_hit_binding_misses_and_foreign_requests_do_not_publish() {
        let fixture = Fixture::new();
        let empty = content_request(&fixture, 30, 31, [5; 32]);
        assert!(bind_hit(&fixture, &empty, false).unwrap().is_none());
        let txn = fixture.db.read_txn().unwrap();
        assert!(read_space_encode_receipt(
            &txn,
            fixture.pin.identity(),
            NAMESPACE,
            RequestId::from([30; 16])
        )
        .unwrap()
        .is_none());
        drop(txn);
        let (fixture, body) = content_hit_fixture();
        let before = content_snapshot(&fixture, body.memory_id);
        let miss = content_request(&fixture, 30, 31, [5; 32]);
        assert!(bind_hit(&fixture, &miss, false).unwrap().is_none());
        let other = Fixture::new();
        let foreign = content_request(&other, 30, 31, body.content_hash.unwrap());
        assert!(matches!(
            bind_hit(&fixture, &foreign, false),
            Err(crate::SpaceEncodeReceiptError::WrongOwner)
        ));
        assert_eq!(content_snapshot(&fixture, body.memory_id), before);
    }

    #[test]
    fn content_hit_binding_refuses_dangling_and_orphaned_index_evidence() {
        for missing_mac in [false, true] {
            let (fixture, body) = content_hit_fixture();
            let request = content_request(&fixture, 30, 31, body.content_hash.unwrap());
            let txn = fixture.db.write_txn().unwrap();
            if missing_mac {
                crate::tables::fingerprint::remove_dedup_mac_key(
                    &txn,
                    fixture.pin.identity().space(),
                    None,
                )
                .unwrap();
            } else {
                txn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .remove(body.memory_id.to_be_bytes())
                    .unwrap();
            }
            txn.commit().unwrap();
            assert!(matches!(
                bind_hit(&fixture, &request, false),
                Err(crate::SpaceEncodeReceiptError::InvalidDedupEvidence)
            ));
            let txn = fixture.db.read_txn().unwrap();
            assert!(read_space_encode_receipt(
                &txn,
                fixture.pin.identity(),
                NAMESPACE,
                RequestId::from([30; 16])
            )
            .unwrap()
            .is_none());
        }
    }

    #[test]
    fn content_hit_binding_refuses_unreadable_keys_and_unproven_source_lsn() {
        let (fixture, body) = content_hit_fixture();
        let request = content_request(&fixture, 30, 31, body.content_hash.unwrap());
        let before = content_snapshot(&fixture, body.memory_id);
        let wrong_keys = InMemoryEntityKeys::new([8; 32]);
        assert!(matches!(
            fixture.pin.commit_content_hit_with_keys(
                &fixture.db,
                NAMESPACE,
                fixture.active,
                &request,
                false,
                Some(&wrong_keys)
            ),
            Err(crate::SpaceEncodeReceiptError::DedupKey(_))
        ));
        assert_eq!(content_snapshot(&fixture, body.memory_id), before);
        let txn = fixture.db.write_txn().unwrap();
        {
            let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
            let row = rows
                .get(body.memory_id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            rows.insert(body.memory_id.to_be_bytes(), row.with_encoded_at_lsn(0))
                .unwrap();
        }
        txn.commit().unwrap();
        let before = content_snapshot(&fixture, body.memory_id);
        assert!(matches!(
            bind_hit(&fixture, &request, false),
            Err(crate::SpaceEncodeReceiptError::InvalidDedupEvidence)
        ));
        assert_eq!(content_snapshot(&fixture, body.memory_id), before);
        let txn = fixture.db.read_txn().unwrap();
        assert!(read_space_encode_receipt(
            &txn,
            fixture.pin.identity(),
            NAMESPACE,
            RequestId::from([30; 16])
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn content_hit_binding_returns_original_insert_and_preserves_sibling_requests() {
        let (fixture, body) = content_hit_fixture();
        let same_insert = crate::ContentHitRequest::new(
            fixture.pin.identity(),
            NAMESPACE,
            request(),
            body.request_hash,
            body.content_hash.unwrap(),
            SessionId(99),
            None,
        )
        .unwrap();
        let original = bind_hit(&fixture, &same_insert, true).unwrap().unwrap();
        assert!(!original.was_deduplicated());
        assert_eq!(original.lsn(), LSN);
        let first = content_request(&fixture, 30, 31, body.content_hash.unwrap());
        let first_receipt = bind_hit(&fixture, &first, false).unwrap().unwrap();
        let (sibling, sibling_body) = content_hit_fixture();
        let second = content_request(&sibling, 30, 32, sibling_body.content_hash.unwrap());
        let second_receipt = bind_hit(&sibling, &second, true).unwrap().unwrap();
        assert_ne!(first_receipt.identity(), second_receipt.identity());
        assert_ne!(
            first_receipt.request_digest(),
            second_receipt.request_digest()
        );
        assert_eq!(
            bind_hit(&fixture, &first, true).unwrap(),
            Some(first_receipt)
        );
    }

    #[test]
    fn insert_refuses_existing_content_hit_before_row_or_frame_mutation() {
        let fixture = Fixture::new();
        let body = fixture.body();
        let original = fixture.commit(body.clone()).unwrap();
        let txn = fixture.db.read_txn().unwrap();
        let row = txn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(body.memory_id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let pointer = crate::memory_vector_pointer_get(&txn, body.memory_id)
            .unwrap()
            .unwrap();
        drop(txn);
        let frame_path = fixture
            .pin
            .generation()
            .frame_paths()
            .unwrap()
            .vector_segment(pointer.segment);
        let frame = fs::read(&frame_path).unwrap();
        let table_definition: redb::TableDefinition<&[u8; 16], &[u8]> =
            redb::TableDefinition::new("__space_encode_receipts");
        let txn = fixture.db.write_txn().unwrap();
        {
            let mut table = txn.open_table(table_definition).unwrap();
            let key: [u8; 16] = request().into();
            let mut encoded = table.get(&key).unwrap().unwrap().value().to_vec();
            assert_eq!(encoded.len(), 168);
            encoded[104..112].fill(0);
            encoded[145..149].copy_from_slice(&0.5f32.to_bits().to_le_bytes());
            encoded[166] = 0;
            encoded[167] = 1;
            table.insert(&key, encoded.as_slice()).unwrap();
        }
        txn.commit().unwrap();
        assert!(
            matches!(fixture.commit(body.clone()), Err(MetadataSinkError::Corruption(ref error)) if error.contains("conflicts"))
        );
        let txn = fixture.db.read_txn().unwrap();
        let loaded = read_space_encode_receipt(&txn, fixture.pin.identity(), NAMESPACE, request())
            .unwrap()
            .unwrap();
        assert!(loaded.was_deduplicated());
        assert_eq!(loaded.lsn(), Lsn::ZERO);
        assert_eq!(loaded.source_lsn(), original.lsn());
        assert_eq!(
            txn.open_table(MEMORIES_TABLE)
                .unwrap()
                .get(body.memory_id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value(),
            row
        );
        assert_eq!(
            crate::memory_vector_pointer_get(&txn, body.memory_id).unwrap(),
            Some(pointer)
        );
        assert_eq!(
            crate::extraction_queue_drain(&txn, 2).unwrap(),
            [(body.memory_id, CREATED)]
        );
        assert_eq!(fs::read(frame_path).unwrap(), frame);
    }

    #[test]
    fn commits_receipt_row_and_frame_once() {
        let fixture = Fixture::new();
        let body = fixture.body();
        let id = body.memory_id;
        let receipt = fixture.commit(body.clone()).unwrap();
        assert_eq!(receipt.request_id(), request());
        assert_eq!(receipt.lsn(), LSN);
        assert_eq!(receipt.ingested_at(), CREATED);
        assert_eq!(receipt.memory_id(), id);
        assert_eq!(receipt.request_digest(), &body.request_hash);
        assert_eq!(
            receipt.queued_stages().collect::<Vec<_>>(),
            [
                SpaceEncodeStage::AutoEdge,
                SpaceEncodeStage::TemporalEdge,
                SpaceEncodeStage::Extractor
            ]
        );
        let segment = {
            let txn = fixture.db.read_txn().unwrap();
            assert_eq!(
                read_space_encode_receipt(&txn, fixture.pin.identity(), NAMESPACE, request())
                    .unwrap(),
                Some(receipt),
            );
            assert_eq!(
                crate::extraction_queue_drain(&txn, 2).unwrap(),
                [(receipt.memory_id(), CREATED)]
            );
            assert_eq!(crate::link_queue(&txn, 2).unwrap(), [receipt.memory_id()]);
            let rows = txn.open_table(MEMORIES_TABLE).unwrap();
            let row = rows.get(id.to_be_bytes()).unwrap().unwrap().value();
            assert_eq!(row.encoded_at_lsn, LSN.raw());
            assert_eq!(row.ingested_at, CREATED);
            assert_eq!(
                crate::memory_frames::read_generation_memory_frame(
                    fixture.pin.generation(),
                    &txn,
                    NAMESPACE,
                    &row,
                    &*fixture.db.subject_keys(fixture.scope()).unwrap(),
                )
                .unwrap(),
                Some([0.25; VECTOR_DIM])
            );
            crate::memory_vector_pointer_get(&txn, id)
                .unwrap()
                .unwrap()
                .segment
        };
        let frame = fs::read(
            fixture
                .pin
                .generation()
                .frame_paths()
                .unwrap()
                .vector_segment(segment),
        )
        .unwrap();
        let fixture = fixture.reopen();
        let frame_path = fixture
            .pin
            .generation()
            .frame_paths()
            .unwrap()
            .vector_segment(segment);
        {
            let txn = fixture.db.read_txn().unwrap();
            assert_eq!(
                read_space_encode_receipt(&txn, fixture.pin.identity(), NAMESPACE, request())
                    .unwrap(),
                Some(receipt)
            );
            assert_eq!(
                crate::extraction_queue_drain(&txn, 2).unwrap(),
                [(id, CREATED)]
            );
            assert_eq!(crate::link_queue(&txn, 2).unwrap(), [id]);
        }
        assert_eq!(fixture.commit(body.clone()).unwrap(), receipt);
        assert_eq!(fixture.commit(body.clone()).unwrap(), receipt);
        let mut conflicting = body.clone();
        conflicting.request_hash[0] ^= 1;
        assert!(matches!(
            fixture.commit(conflicting),
            Err(MetadataSinkError::Corruption(_))
        ));
        {
            let txn = fixture.db.read_txn().unwrap();
            assert_eq!(
                crate::extraction_queue_drain(&txn, 2).unwrap(),
                [(id, CREATED)]
            );
            assert_eq!(crate::link_queue(&txn, 2).unwrap(), [id]);
        }
        let (_, row) = fixture
            .pin
            .read_active_creation(&fixture.db, NAMESPACE, fixture.active)
            .unwrap();
        assert_eq!(row.memory_count, 1);
        assert_eq!(row.session_count, 1);

        // A replay after settlement does not recreate the durable work.
        let txn = fixture.db.write_txn().unwrap();
        crate::extraction_queue_remove(&txn, id).unwrap();
        txn.open_table(redb::TableDefinition::<[u8; 16], u64>::new(
            "__space_link_queue",
        ))
        .unwrap()
        .remove(id.to_be_bytes())
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(fixture.commit(body).unwrap(), receipt);
        let txn = fixture.db.read_txn().unwrap();
        assert_eq!(crate::extraction_queue_len(&txn).unwrap(), 0);
        assert!(crate::link_queue(&txn, 2).unwrap().is_empty());
        drop(txn);
        assert_eq!(fs::read(frame_path).unwrap(), frame);
    }

    #[test]
    fn refuses_missing_or_unsupported_effects_before_commit() {
        use SpaceEncodeStage::{AutoEdge, Extractor, TemporalEdge};

        let fixture = Fixture::new();
        let body = fixture.body();
        let id = body.memory_id;
        let payload = SpaceEncodePayload::new(fixture.pin.identity(), request(), body).unwrap();
        let original = payload.encode_to_bytes();
        // After the marker come namespace, space, generation, and native request ID.
        let effects = b"space-native-encode\0".len() + 4 * 16;
        assert_eq!(original[effects..effects + 2], payload.effects().encoded());
        let invalid_stages: &[&[SpaceEncodeStage]] = &[
            &[],
            &[Extractor],
            &[Extractor, AutoEdge],
            &[Extractor, TemporalEdge],
            &[AutoEdge, TemporalEdge],
        ];
        for stages in invalid_stages {
            assert!(matches!(
                SpaceEncodeEffects::new(false, stages.iter().copied()),
                Err(SpaceEncodePayloadError::InvalidEffects),
            ));
            let mut bytes = original.clone();
            bytes[effects + 1] = stages
                .iter()
                .fold(0, |mask, stage| mask | (1 << *stage as u8));
            assert!(matches!(
                SpaceEncodePayload::decode(&bytes),
                Err(SpaceEncodePayloadError::InvalidEffects),
            ));
            fixture.assert_absent(id);
        }
    }

    #[test]
    fn refuses_unproven_row_and_refuses_changed_owner_record() {
        let fixture = Fixture::new();
        let body = fixture.body();
        let txn = fixture.db.write_txn().unwrap();
        crate::test_support::write_memory(
            &txn,
            RowScope::new(NAMESPACE, body.space_id),
            body.memory_id,
        )
        .unwrap();
        txn.commit().unwrap();
        assert!(matches!(
            fixture.commit(body.clone()),
            Err(MetadataSinkError::Corruption(_))
        ));
        let txn = fixture.db.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .remove(body.memory_id.to_be_bytes())
            .unwrap();
        txn.open_table(OWNER_TABLE)
            .unwrap()
            .remove(OWNER_KEY)
            .unwrap();
        txn.commit().unwrap();
        assert!(matches!(
            fixture.commit(body.clone()),
            Err(MetadataSinkError::Corruption(_))
        ));
        fixture.assert_absent(body.memory_id);
        assert_eq!(
            fs::read_dir(fixture.pin.generation().frame_paths().unwrap().vectors())
                .unwrap()
                .count(),
            0
        );
    }

    #[test]
    fn missing_key_and_frame_location_failure_abort_the_transaction() {
        let mut fixture = Fixture::new();
        let body = fixture.body();
        let mut destroyed = InMemoryEntityKeys::new([9; 32]);
        destroyed.destroy_space();
        fixture.db.set_entity_keys(Arc::new(destroyed));
        assert!(matches!(
            fixture.commit(body.clone()),
            Err(MetadataSinkError::Corruption(_))
        ));
        fixture.assert_absent(body.memory_id);

        fixture
            .db
            .set_entity_keys(Arc::new(InMemoryEntityKeys::new([9; 32])));
        let paths = fixture.pin.generation().frame_paths().unwrap();
        fs::rename(
            paths.vectors(),
            fixture.paths.root().join("detached-vectors"),
        )
        .unwrap();
        fs::create_dir(paths.vectors()).unwrap();
        assert!(matches!(
            fixture.commit(body.clone()),
            Err(MetadataSinkError::Transient(_))
        ));
        fixture.assert_absent(body.memory_id);
        assert_eq!(fs::read_dir(paths.vectors()).unwrap().count(), 0);
    }

    fn stats_members(fixture: &Fixture, dimension: crate::space_stats::StatsDimension) -> u64 {
        use crate::space_stats::{RedbSpaceStats, StatsAnswer, StatsProvider};
        let scope = RowScope::new(NAMESPACE, fixture.pin.identity().space());
        let txn = fixture.db.read_txn().unwrap();
        let StatsAnswer::Exact(members) = RedbSpaceStats::new(&txn, scope)
            .cardinality(dimension)
            .unwrap()
        else {
            panic!("{dimension:?} is indexed");
        };
        members
    }

    type StatsRows = Vec<((u32, [u8; 16], u8, u64, u32), Vec<u8>)>;

    fn stats_rows(fixture: &Fixture) -> StatsRows {
        let txn = fixture.db.read_txn().unwrap();
        let rows = txn
            .open_table(crate::space_stats::SPACE_STATS_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .map(|entry| {
                let (key, value) = entry.unwrap();
                (key.value(), value.value().to_vec())
            })
            .collect();
        rows
    }

    fn stats_row_image(fixture: &Fixture, id: MemoryId) -> crate::space_stats::StatsImage {
        let txn = fixture.db.read_txn().unwrap();
        let row = txn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        crate::space_stats::StatsImage::of(&row)
    }

    fn stats_lifecycle_op(
        fixture: &Fixture,
        memory: MemoryId,
        request_byte: u8,
        mode: Option<ForgetMode>,
    ) -> SpaceTransactionOperation {
        let space = fixture.pin.identity().space();
        match mode {
            Some(mode) => SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id: memory,
                    request_id: RequestId::from([request_byte; 16]),
                    space_id: space,
                    namespace_id: NAMESPACE,
                    mode,
                    reason: ForgetReason::ClientRequest,
                },
                [request_byte; 32],
                1_000 + u64::from(request_byte),
            )
            .unwrap(),
            None => SpaceTransactionOperation::restore(
                brain_storage::wal::payload::RestorePayload {
                    memory_id: memory,
                    request_id: RequestId::from([request_byte; 16]),
                    space_id: space,
                    namespace_id: NAMESPACE,
                },
                [request_byte; 32],
                1_000 + u64::from(request_byte),
            )
            .unwrap(),
        }
    }

    fn stats_group(
        fixture: &Fixture,
        txn_byte: u8,
        members: Vec<SpaceTransactionOperation>,
    ) -> SpaceTransactionPayload {
        SpaceTransactionPayload::new_group(
            fixture.pin.identity(),
            TxnId(uuid::Uuid::from_bytes([txn_byte; 16])),
            2_000 + u64::from(txn_byte),
            members,
        )
        .unwrap()
    }

    fn stats_enabled_fixture() -> Fixture {
        let fixture = Fixture::new();
        use crate::space_stats::StatsRebuildProgress;
        use brain_core::{CacheConsumer, MemoryBudget};

        let mut rebuild = fixture
            .pin
            .begin_stats_rebuild(&fixture.db, NAMESPACE, NonZeroU64::MIN)
            .unwrap();
        while !rebuild.clear_batch(&fixture.pin, &fixture.db).unwrap() {}
        let scan = rebuild.start_scan().unwrap();
        let file = tempfile::tempfile_in(fixture._root.path()).unwrap();
        let grant = MemoryBudget::from_sensed(Some(CACHE.get() as u64))
            .reserve(CacheConsumer::StatsRebuildScans, CACHE.get() as u64)
            .unwrap();
        let span = tracing::Span::current();
        std::thread::scope(|scope| {
            let mut rebuild = rebuild;
            let worker =
                scope.spawn(|| span.in_scope(|| scan.run(&fixture.pin, &fixture.db, file, grant)));
            loop {
                match rebuild.advance(&fixture.pin, &fixture.db).unwrap() {
                    StatsRebuildProgress::WaitingForScan => std::thread::yield_now(),
                    StatsRebuildProgress::More => {}
                    StatsRebuildProgress::Published => break,
                }
            }
            worker.join().unwrap().unwrap();
        });
        fixture
    }

    /// Two encoded memories in one committed transaction.
    fn stats_fixture() -> (Fixture, MemoryId, MemoryId, SpaceTransactionPayload) {
        let fixture = stats_enabled_fixture();
        let first = fixture.body_at(0, 81, "first stats row");
        let second = fixture.body_at(1, 82, "second stats row");
        let identity = fixture.pin.identity();
        let encode = SpaceTransactionPayload::new(
            identity,
            TxnId(uuid::Uuid::from_bytes([83; 16])),
            vec![
                SpaceEncodePayload::new(identity, RequestId::from([84; 16]), first.clone())
                    .unwrap(),
                SpaceEncodePayload::new(identity, RequestId::from([85; 16]), second.clone())
                    .unwrap(),
            ],
        )
        .unwrap();
        fixture.commit_transaction(Lsn(42), &encode).unwrap();
        (fixture, first.memory_id, second.memory_id, encode)
    }

    #[test]
    fn stats_encode_admits_slots_on_exact_space() {
        use crate::space_stats::StatsDimension;
        let (fixture, first, second) = {
            let (fixture, first, second, _) = stats_fixture();
            (fixture, first, second)
        };
        let image = stats_row_image(&fixture, first);
        assert_eq!(image.entries().iter().count(), 3);
        for dimension in image.entries().iter() {
            assert_eq!(stats_members(&fixture, dimension), 2, "{dimension:?}");
        }
        assert_eq!(stats_members(&fixture, StatsDimension::Tombstoned), 0);
        assert_eq!(stats_row_image(&fixture, second).slot(), 1);

        let single = stats_enabled_fixture();
        single.commit(single.body()).unwrap();
        let image = stats_row_image(&single, single.body().memory_id);
        for dimension in image.entries().iter() {
            assert_eq!(stats_members(&single, dimension), 1, "{dimension:?}");
        }
    }

    #[test]
    fn stats_forget_moves_slot_to_tombstoned() {
        use crate::space_stats::StatsDimension;
        let (fixture, first, second, _) = stats_fixture();
        let live = stats_row_image(&fixture, first);
        let forget = stats_group(
            &fixture,
            86,
            vec![
                stats_lifecycle_op(&fixture, first, 87, Some(ForgetMode::Soft)),
                stats_lifecycle_op(&fixture, second, 88, Some(ForgetMode::Hard)),
            ],
        );
        fixture.commit_transaction(Lsn(43), &forget).unwrap();
        for dimension in live.entries().iter() {
            assert_eq!(stats_members(&fixture, dimension), 0, "{dimension:?}");
        }
        assert_eq!(stats_members(&fixture, StatsDimension::Tombstoned), 2);

        let restore = stats_group(
            &fixture,
            89,
            vec![
                stats_lifecycle_op(&fixture, first, 90, None),
                stats_lifecycle_op(&fixture, second, 91, None),
            ],
        );
        fixture.commit_transaction(Lsn(44), &restore).unwrap();
        // The soft-forgotten memory comes back; the hard-forgotten one stays.
        for dimension in live.entries().iter() {
            assert_eq!(stats_members(&fixture, dimension), 1, "{dimension:?}");
        }
        assert_eq!(stats_members(&fixture, StatsDimension::Tombstoned), 1);
    }

    #[test]
    fn stats_replay_is_idempotent() {
        let (fixture, first, _, encode) = stats_fixture();
        let after_encode = stats_rows(&fixture);
        assert!(!after_encode.is_empty());
        fixture.commit_transaction(Lsn(42), &encode).unwrap();
        assert_eq!(stats_rows(&fixture), after_encode);

        let forget = stats_group(
            &fixture,
            92,
            vec![stats_lifecycle_op(
                &fixture,
                first,
                93,
                Some(ForgetMode::Soft),
            )],
        );
        fixture.commit_transaction(Lsn(43), &forget).unwrap();
        let after_forget = stats_rows(&fixture);
        fixture.commit_transaction(Lsn(43), &forget).unwrap();
        assert_eq!(stats_rows(&fixture), after_forget);
        let fixture = fixture.reopen();
        assert_eq!(stats_rows(&fixture), after_forget);
    }

    #[test]
    fn stats_reconcile_reports_lost_rows_need_rebuild() {
        use crate::space_stats::StatsReconcile;
        let (fixture, first, _, _) = stats_fixture();
        let forget = stats_group(
            &fixture,
            96,
            vec![stats_lifecycle_op(
                &fixture,
                first,
                97,
                Some(ForgetMode::Soft),
            )],
        );
        fixture.commit_transaction(Lsn(43), &forget).unwrap();
        assert_eq!(
            fixture
                .pin
                .reconcile_space_stats(&fixture.db, NAMESPACE)
                .unwrap(),
            StatsReconcile::Exact
        );

        // The rows committed; their index entries are lost.
        let scope = RowScope::new(NAMESPACE, fixture.pin.identity().space());
        let txn = fixture.db.write_txn().unwrap();
        crate::space_stats::purge_space_stats(&txn, scope).unwrap();
        txn.commit().unwrap();
        assert!(stats_rows(&fixture).is_empty());

        let fixture = fixture.reopen();
        assert_eq!(
            fixture
                .pin
                .reconcile_space_stats(&fixture.db, NAMESPACE)
                .unwrap(),
            StatsReconcile::NeedsRebuild
        );
        assert_eq!(
            fixture
                .pin
                .reconcile_space_stats(&fixture.db, NAMESPACE)
                .unwrap(),
            StatsReconcile::NeedsRebuild
        );
        assert!(stats_rows(&fixture).is_empty());
    }

    #[test]
    fn stats_reclaim_drops_tombstone() {
        use crate::space_stats::StatsDimension;
        let (fixture, first, second, _) = stats_fixture();
        let forget = stats_group(
            &fixture,
            94,
            vec![stats_lifecycle_op(
                &fixture,
                first,
                95,
                Some(ForgetMode::Hard),
            )],
        );
        fixture.commit_transaction(Lsn(43), &forget).unwrap();
        assert_eq!(stats_members(&fixture, StatsDimension::Tombstoned), 1);
        fixture
            .db
            .apply_reclaim(
                44,
                &brain_storage::wal::payload::ReclaimPayload {
                    slot_id: first.slot(),
                    old_version: first.version(),
                    new_version: first.version() + 1,
                    memory_id: first,
                    at_unix_nanos: 3_000,
                },
            )
            .unwrap();
        assert_eq!(stats_members(&fixture, StatsDimension::Tombstoned), 0);
        let live = stats_row_image(&fixture, second);
        for dimension in live.entries().iter() {
            assert_eq!(stats_members(&fixture, dimension), 1, "{dimension:?}");
        }
    }

    #[test]
    fn exact_txn_redb_apply_commits_and_replays_the_whole_group() {
        let fixture = Fixture::new();
        let first = fixture.body_at(0, 41, "first transactional row");
        let second = fixture.body_at(1, 42, "second transactional row");
        let identity = fixture.pin.identity();
        let transaction = SpaceTransactionPayload::new(
            identity,
            brain_core::TxnId(uuid::Uuid::from_bytes([43; 16])),
            vec![
                SpaceEncodePayload::new(identity, RequestId::from([51; 16]), first.clone())
                    .unwrap(),
                SpaceEncodePayload::new(identity, RequestId::from([52; 16]), second.clone())
                    .unwrap(),
            ],
        )
        .unwrap();

        let receipts = fixture.commit_transaction(Lsn(42), &transaction).unwrap();
        assert_eq!(receipts.len(), 2);
        let txn = fixture.db.read_txn().unwrap();
        let rows = txn.open_table(MEMORIES_TABLE).unwrap();
        assert!(rows.get(first.memory_id.to_be_bytes()).unwrap().is_some());
        assert!(rows.get(second.memory_id.to_be_bytes()).unwrap().is_some());
        drop(rows);
        for (request_id, receipt) in [
            (RequestId::from([51; 16]), &receipts[0]),
            (RequestId::from([52; 16]), &receipts[1]),
        ] {
            assert_eq!(
                read_space_encode_receipt(&txn, identity, NAMESPACE, request_id)
                    .unwrap()
                    .as_ref(),
                Some(receipt)
            );
        }
        let first_pointer = crate::memory_vector_pointer_get(&txn, first.memory_id)
            .unwrap()
            .unwrap();
        let second_pointer = crate::memory_vector_pointer_get(&txn, second.memory_id)
            .unwrap()
            .unwrap();
        let next_lsn = txn
            .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap()
            .get(())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(next_lsn, 43);
        let mut members = [first.memory_id, second.memory_id];
        members.sort();
        assert_eq!(crate::link_queue(&txn, 4).unwrap(), members);
        drop(txn);

        assert_eq!(
            fixture.commit_transaction(Lsn(42), &transaction).unwrap(),
            receipts
        );
        let replay = fixture.db.read_txn().unwrap();
        assert_eq!(crate::link_queue(&replay, 4).unwrap(), members);
        assert_eq!(
            crate::memory_vector_pointer_get(&replay, first.memory_id)
                .unwrap()
                .unwrap(),
            first_pointer
        );
        assert_eq!(
            crate::memory_vector_pointer_get(&replay, second.memory_id)
                .unwrap()
                .unwrap(),
            second_pointer
        );
    }

    #[test]
    fn exact_txn_redb_apply_rolls_back_earlier_members_on_conflict() {
        let fixture = Fixture::new();
        let first = fixture.body_at(0, 61, "new transactional row");
        let existing = fixture.body_at(1, 62, "existing conflicting row");
        fixture.commit(existing.clone()).unwrap();
        let old_pointer = {
            let txn = fixture.db.read_txn().unwrap();
            crate::memory_vector_pointer_get(&txn, existing.memory_id)
                .unwrap()
                .unwrap()
        };
        let identity = fixture.pin.identity();
        let transaction = SpaceTransactionPayload::new(
            identity,
            brain_core::TxnId(uuid::Uuid::from_bytes([63; 16])),
            vec![
                SpaceEncodePayload::new(identity, RequestId::from([64; 16]), first.clone())
                    .unwrap(),
                SpaceEncodePayload::new(identity, RequestId::from([65; 16]), existing.clone())
                    .unwrap(),
            ],
        )
        .unwrap();
        assert!(matches!(
            fixture.commit_transaction(Lsn(42), &transaction),
            Err(MetadataSinkError::Corruption(_))
        ));

        let txn = fixture.db.read_txn().unwrap();
        assert!(txn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(first.memory_id.to_be_bytes())
            .unwrap()
            .is_none());
        assert!(
            read_space_encode_receipt(&txn, identity, NAMESPACE, RequestId::from([64; 16]))
                .unwrap()
                .is_none()
        );
        assert!(crate::memory_vector_pointer_get(&txn, first.memory_id)
            .unwrap()
            .is_none());
        assert_eq!(
            crate::memory_vector_pointer_get(&txn, existing.memory_id)
                .unwrap()
                .unwrap(),
            old_pointer
        );
        assert!(
            read_space_encode_receipt(&txn, identity, NAMESPACE, RequestId::from([65; 16]))
                .unwrap()
                .is_none()
        );
        assert!(
            crate::read_space_txn_receipt(&txn, identity, transaction.transaction_id())
                .unwrap()
                .is_none()
        );
        assert_eq!(
            txn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
                .unwrap()
                .get(())
                .unwrap()
                .unwrap()
                .value(),
            42
        );
    }

    #[test]
    fn exact_txn_redb_apply_commits_mixed_members_and_receipt_together() {
        let fixture = Fixture::new();
        let first = fixture.body_at(2, 71, "first mixed row");
        let second = fixture.body_at(3, 72, "second mixed row");
        let identity = fixture.pin.identity();
        let first_memory = first.memory_id;
        let second_memory = second.memory_id;
        {
            let write = fixture.db.write_txn().unwrap();
            let data = crate::tables::edge::EdgeData::new(
                0.2,
                EdgeOrigin::Explicit as u8,
                crate::tables::edge::derived_by::CLIENT,
                1,
            );
            crate::tables::edge::ScopedEdgeWriter::new(
                &write,
                RowScope::new(NAMESPACE, identity.space()),
                identity,
            )
            .unwrap()
            .link(
                NodeRef::Memory(second_memory),
                EdgeKindRef::Builtin(EdgeKind::Supports),
                NodeRef::Memory(first_memory),
                crate::tables::edge::zero_disambiguator(),
                &data,
            )
            .unwrap();
            write.commit().unwrap();
        }
        let members = vec![
            SpaceTransactionOperation::encode(
                SpaceEncodePayload::new(identity, RequestId::from([73; 16]), first.clone())
                    .unwrap(),
            )
            .unwrap(),
            SpaceTransactionOperation::encode(
                SpaceEncodePayload::new(identity, RequestId::from([74; 16]), second.clone())
                    .unwrap(),
            )
            .unwrap(),
            SpaceTransactionOperation::link(
                LinkPayload {
                    source: NodeRef::Memory(first_memory),
                    target: NodeRef::Memory(second_memory),
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    weight: 0.7,
                    origin: EdgeOrigin::Explicit,
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                },
                RequestId::from([75; 16]),
                [0xA5; 32],
                975,
            )
            .unwrap(),
            SpaceTransactionOperation::unlink(
                UnlinkPayload {
                    source: NodeRef::Memory(second_memory),
                    target: NodeRef::Memory(first_memory),
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Supports),
                    edge_seq: 0,
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                },
                RequestId::from([76; 16]),
                [0xA6; 32],
                976,
            )
            .unwrap(),
            SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id: second_memory,
                    request_id: RequestId::from([77; 16]),
                    space_id: identity.space(),
                    namespace_id: NAMESPACE,
                    mode: ForgetMode::Soft,
                    reason: ForgetReason::ClientRequest,
                },
                [0xA7; 32],
                977,
            )
            .unwrap(),
        ];
        let transaction = SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([78; 16])),
            987_654,
            members,
        )
        .unwrap();

        let receipts = fixture.commit_transaction(Lsn(42), &transaction).unwrap();
        assert_eq!(receipts.len(), 2);
        let txn = fixture.db.read_txn().unwrap();
        let rows = txn.open_table(MEMORIES_TABLE).unwrap();
        let first_row = rows
            .get(first_memory.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let second_row = rows
            .get(second_memory.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_ne!(first_row.flags & crate::tables::memory::flags::ACTIVE, 0);
        assert_eq!(second_row.flags & crate::tables::memory::flags::ACTIVE, 0);
        drop(rows);
        assert!(
            crate::read_space_txn_receipt(&txn, identity, transaction.transaction_id())
                .unwrap()
                .is_some()
        );
        let edges = txn.open_table(crate::tables::edge::EDGES_TABLE).unwrap();
        let key = crate::tables::edge::EdgeKey {
            from: NodeRef::Memory(first_memory),
            kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            to: NodeRef::Memory(second_memory),
            disambiguator: crate::tables::edge::zero_disambiguator(),
        };
        assert!(edges.get(key.encode().as_slice()).unwrap().is_some());
        let removed_key = crate::tables::edge::EdgeKey {
            from: NodeRef::Memory(second_memory),
            kind: EdgeKindRef::Builtin(EdgeKind::Supports),
            to: NodeRef::Memory(first_memory),
            disambiguator: crate::tables::edge::zero_disambiguator(),
        };
        assert!(edges
            .get(removed_key.encode().as_slice())
            .unwrap()
            .is_none());
        assert_eq!(
            txn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
                .unwrap()
                .get(())
                .unwrap()
                .unwrap()
                .value(),
            43
        );
        drop(txn);
        assert_eq!(
            fixture.commit_transaction(Lsn(42), &transaction).unwrap(),
            receipts
        );
    }

    mod system_schema_seed {
        use redb::{Key, TableHandle, Value};

        use super::*;
        use crate::entity::types::{entity_type_list_scoped, entity_type_lookup_rtxn};
        use crate::relation::types::relation_type_lookup_by_qname;
        use crate::schema::store::schema_active;
        use crate::system_schema::{seed_system_schema_in, SYSTEM_SCHEMA_NAMESPACE};
        use crate::tables::{
            entity_type::{ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE},
            extractor::{
                EXTRACTORS_BY_SCOPE_TABLE, EXTRACTORS_TABLE, EXTRACTOR_ID_HIGH_WATER_TABLE,
            },
            id_cursor::{ENTITY_TYPE_ID_CURSOR_TABLE, KIND_BYTE_CURSOR_TABLE},
            kind::{KINDS_BY_BYTE_TABLE, KINDS_TABLE},
            predicate::{
                PREDICATES_BY_SCOPE_TABLE, PREDICATES_TABLE, PREDICATE_ID_HIGH_WATER_TABLE,
            },
            relation_type::{
                RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE,
                RELATION_TYPE_ID_HIGH_WATER_TABLE,
            },
            schema_version::{SCHEMA_ACTIVE_VERSIONS_TABLE, SCHEMA_VERSIONS_TABLE},
        };
        use crate::{DeclScope, TypeScope};

        const SPACE: [u8; 16] = [7; 16];
        type Rows = Vec<(Vec<u8>, Vec<u8>)>;

        fn rows<K: Key + 'static, V: Value + 'static>(
            txn: &ReadTransaction,
            table: TableDefinition<K, V>,
        ) -> (String, Rows) {
            let name = table.name().to_owned();
            let table = match txn.open_table(table) {
                Ok(table) => table,
                Err(redb::TableError::TableDoesNotExist(_)) => return (name, Vec::new()),
                Err(error) => panic!("{error}"),
            };
            let rows = table
                .iter()
                .unwrap()
                .map(|row| {
                    let (key, value) = row.unwrap();
                    let key = K::as_bytes(&key.value()).as_ref().to_vec();
                    let value = V::as_bytes(&value.value()).as_ref().to_vec();
                    (key, value)
                })
                .collect();
            (name, rows)
        }

        /// Every row the built-in schema writes, as stored bytes.
        fn schema_rows(db: &MetadataDb) -> Vec<(String, Rows)> {
            let txn = db.read_txn().unwrap();
            vec![
                rows(&txn, SCHEMA_VERSIONS_TABLE),
                rows(&txn, SCHEMA_ACTIVE_VERSIONS_TABLE),
                rows(&txn, ENTITY_TYPES_TABLE),
                rows(&txn, ENTITY_TYPES_BY_SCOPE_TABLE),
                rows(&txn, ENTITY_TYPE_ID_CURSOR_TABLE),
                rows(&txn, PREDICATES_TABLE),
                rows(&txn, PREDICATES_BY_SCOPE_TABLE),
                rows(&txn, PREDICATE_ID_HIGH_WATER_TABLE),
                rows(&txn, RELATION_TYPES_TABLE),
                rows(&txn, RELATION_TYPES_BY_SCOPE_TABLE),
                rows(&txn, RELATION_TYPE_ID_HIGH_WATER_TABLE),
                rows(&txn, EXTRACTORS_TABLE),
                rows(&txn, EXTRACTORS_BY_SCOPE_TABLE),
                rows(&txn, EXTRACTOR_ID_HIGH_WATER_TABLE),
                rows(&txn, KINDS_TABLE),
                rows(&txn, KINDS_BY_BYTE_TABLE),
                rows(&txn, KIND_BYTE_CURSOR_TABLE),
            ]
        }

        /// The built-in schema creates no entity type or custom kind rows,
        /// and exactly one predicate: `holds`, with its scope binding and id
        /// high water.
        fn assert_seeded(rows: &[(String, Rows)]) {
            let empty: Vec<&str> = rows
                .iter()
                .filter(|(_, rows)| rows.is_empty())
                .map(|(name, _)| name.as_str())
                .collect();
            assert_eq!(
                empty,
                [
                    ENTITY_TYPES_TABLE.name(),
                    ENTITY_TYPES_BY_SCOPE_TABLE.name(),
                    ENTITY_TYPE_ID_CURSOR_TABLE.name(),
                    KINDS_TABLE.name(),
                    KINDS_BY_BYTE_TABLE.name(),
                    KIND_BYTE_CURSOR_TABLE.name()
                ]
            );
            let predicate_rows: Vec<(&str, usize)> = rows
                .iter()
                .filter(|(name, _)| {
                    [
                        PREDICATES_TABLE.name(),
                        PREDICATES_BY_SCOPE_TABLE.name(),
                        PREDICATE_ID_HIGH_WATER_TABLE.name(),
                    ]
                    .contains(&name.as_str())
                })
                .map(|(name, rows)| (name.as_str(), rows.len()))
                .collect();
            assert_eq!(
                predicate_rows,
                [
                    (PREDICATES_TABLE.name(), 1),
                    (PREDICATES_BY_SCOPE_TABLE.name(), 1),
                    (PREDICATE_ID_HIGH_WATER_TABLE.name(), 1)
                ]
            );
        }

        fn assert_holds_seeded(db: &MetadataDb) {
            let txn = db.read_txn().unwrap();
            let holds = crate::schema::predicate::predicate_lookup_by_qname(
                &txn,
                DeclScope::space(SYSTEM_SCHEMA_NAMESPACE, SPACE),
                "holds",
            )
            .unwrap();
            assert!(holds.is_some(), "the built-in schema declares holds");
        }

        fn type_ids(txn: &ReadTransaction, scope: TypeScope) -> Vec<(u32, String)> {
            let mut types: Vec<_> =
                entity_type_list_scoped(txn, scope, None, usize::MAX, usize::MAX)
                    .unwrap()
                    .into_parts()
                    .0
                    .into_iter()
                    .map(|row| (row.entity_type_id, row.name))
                    .collect();
            types.sort();
            types
        }

        #[test]
        fn a_created_space_lists_and_resolves_the_built_in_schema() {
            let fixture = Fixture::new();
            let txn = fixture.db.read_txn().unwrap();
            let scope = TypeScope::space(NAMESPACE.raw(), SPACE);

            let listed = type_ids(&txn, scope);
            assert!(listed.is_empty());
            assert!(entity_type_lookup_rtxn(&txn, scope, "Person")
                .unwrap()
                .is_none());

            let brain = DeclScope::space(SYSTEM_SCHEMA_NAMESPACE, SPACE);
            assert_eq!(schema_active(&txn, brain).unwrap(), Some(1));
            assert!(relation_type_lookup_by_qname(&txn, brain, "related_to")
                .unwrap()
                .is_some());
        }

        #[test]
        fn seeding_a_seeded_space_again_changes_nothing() {
            let fixture = Fixture::new();
            let before = schema_rows(&fixture.db);
            assert_seeded(&before);
            assert_holds_seeded(&fixture.db);

            let txn = fixture.db.write_txn().unwrap();
            seed_system_schema_in(&txn, SPACE_SYSTEM_SCHEMA_SEEDED_AT_UNIX_NANOS).unwrap();
            txn.commit().unwrap();
            assert_eq!(schema_rows(&fixture.db), before);

            let fixture = fixture.reopen();
            assert_eq!(schema_rows(&fixture.db), before);
        }

        #[test]
        fn independently_created_spaces_hold_byte_identical_schema_rows() {
            let first = Fixture::new();
            let second = Fixture::new();
            let rows = schema_rows(&first.db);
            assert_seeded(&rows);
            assert_eq!(schema_rows(&second.db), rows);
        }
    }

    /// Every (term digest, memory) postings pair, then every (memory, term
    /// digest) forward pair.
    type PostingsSnapshot = (Vec<PostingRow>, Vec<ForwardRow>);
    type PostingRow = ([u8; 32], ([u8; 16], u32));
    type ForwardRow = ([u8; 16], ([u8; 32], u32));

    struct WordAnalyzer;

    impl LexicalAnalyzer for WordAnalyzer {
        fn fingerprint(&self) -> AnalyzerFingerprint {
            AnalyzerFingerprint::new([0x11; 32])
        }

        fn terms(&self, text: &str, out: &mut Vec<String>) {
            out.extend(text.split_whitespace().map(str::to_lowercase));
        }
    }

    impl Fixture {
        fn commit_indexed_transaction(
            &self,
            lsn: Lsn,
            transaction: &SpaceTransactionPayload,
            analyzer: &dyn LexicalAnalyzer,
        ) -> Result<Vec<crate::SpaceEncodeReceipt>, MetadataSinkError> {
            let keys = self.db.subject_keys(self.scope()).unwrap();
            let lexical = LexicalIndexing::new(analyzer, &*keys);
            self.pin.commit_space_transaction_indexed(
                &self.db,
                NAMESPACE,
                self.active,
                lsn,
                transaction,
                &*keys,
                Some(&lexical),
            )
        }

        fn encode_group(&self, txn_byte: u8, bodies: &[EncodePayload]) -> SpaceTransactionPayload {
            let identity = self.pin.identity();
            SpaceTransactionPayload::new(
                identity,
                TxnId(uuid::Uuid::from_bytes([txn_byte; 16])),
                bodies
                    .iter()
                    .enumerate()
                    .map(|(i, b)| {
                        SpaceEncodePayload::new(
                            identity,
                            RequestId::from([txn_byte.wrapping_add(i as u8 + 1); 16]),
                            b.clone(),
                        )
                        .unwrap()
                    })
                    .collect(),
            )
            .unwrap()
        }

        fn forget_group(
            &self,
            txn_byte: u8,
            id: MemoryId,
            mode: ForgetMode,
        ) -> SpaceTransactionPayload {
            let identity = self.pin.identity();
            SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([txn_byte; 16])),
                987_654,
                vec![SpaceTransactionOperation::forget(
                    ForgetPayload {
                        memory_id: id,
                        request_id: RequestId::from([txn_byte.wrapping_add(1); 16]),
                        space_id: identity.space(),
                        namespace_id: NAMESPACE,
                        mode,
                        reason: ForgetReason::ClientRequest,
                    },
                    [0xB1; 32],
                    977,
                )
                .unwrap()],
            )
            .unwrap()
        }

        /// Every (term digest, memory) pair in the postings table, and every
        /// (memory, term digest) pair in the forward table.
        fn postings_snapshot(&self) -> PostingsSnapshot {
            use redb::ReadableMultimapTable;
            let txn = self.db.read_txn().unwrap();
            let mut postings = Vec::new();
            let mut forward = Vec::new();
            if let Ok(t) =
                txn.open_multimap_table(crate::tables::lexical_postings::LEXICAL_POSTINGS_TABLE)
            {
                for entry in t.iter().unwrap() {
                    let (k, values) = entry.unwrap();
                    for v in values {
                        postings.push((k.value(), v.unwrap().value()));
                    }
                }
            }
            if let Ok(t) =
                txn.open_multimap_table(crate::tables::lexical_postings::LEXICAL_FORWARD_TABLE)
            {
                for entry in t.iter().unwrap() {
                    let (k, values) = entry.unwrap();
                    for v in values {
                        forward.push((k.value(), v.unwrap().value()));
                    }
                }
            }
            (postings, forward)
        }

        fn memories_for(&self, term: &str) -> Vec<MemoryId> {
            let txn = self.db.read_txn().unwrap();
            let key = crate::lexical_key(
                &txn,
                self.db
                    .subject_keys(self.scope())
                    .as_deref()
                    .map(|keys| keys as _),
                NAMESPACE.raw(),
                self.pin.identity().space(),
            )
            .unwrap();
            crate::PostingsReader::open(&txn)
                .unwrap()
                .memories(&key.digest(term))
                .unwrap()
                .map(|m| m.unwrap())
                .collect()
        }
    }

    #[test]
    fn empty_space_opens_ready_and_accepts_its_first_write_after_a_restart() {
        let fixture = Fixture::new().reopen();
        let analyzer = WordAnalyzer;
        let stamp = || postings::analyzer_fingerprint(&fixture.db.read_txn().unwrap()).unwrap();
        assert_eq!(stamp(), None);

        let refile = LexicalIndexing::new(
            &analyzer,
            &*fixture.db.subject_keys(fixture.scope()).unwrap(),
        )
        .refile_on_open(&fixture.db, NAMESPACE, fixture.pin.identity().space())
        .unwrap()
        .unwrap();
        assert_eq!(refile.documents(), 0);
        assert_eq!(stamp(), Some(analyzer.fingerprint()));

        let body = fixture.body_at(0, 81, "Alpha beta");
        let memory = body.memory_id;
        let group = fixture.encode_group(90, &[body]);
        let receipts = fixture
            .commit_indexed_transaction(LSN, &group, &analyzer)
            .unwrap();
        assert_eq!(receipts.len(), 1);
        assert_eq!(fixture.memories_for("alpha"), vec![memory]);
        assert_eq!(stamp(), Some(analyzer.fingerprint()));
    }

    #[test]
    fn a_certified_generation_term_prefix_survives_a_corpus_neutral_records_advance() {
        let fixture = Fixture::new();
        let analyzer = WordAnalyzer;
        let body = fixture.body_at(0, 81, "Alpha beta");
        fixture
            .commit_indexed_transaction(LSN, &fixture.encode_group(90, &[body]), &analyzer)
            .unwrap();
        let scope = RowScope::new(NAMESPACE, fixture.pin.identity().space());
        let keys = fixture.db.subject_keys(fixture.scope()).unwrap();
        let lexical = LexicalIndexing::new(&analyzer, &*keys);
        lexical
            .reconcile_generation_terms(&fixture.db, scope, CACHE)
            .unwrap();

        let advanced = LSN.next();
        let write = fixture.db.statement_write_txn().unwrap();
        write
            .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap()
            .insert((), advanced.next().raw())
            .unwrap();
        write.commit_durable().unwrap();
        let read = fixture.db.read_txn().unwrap();
        assert!(postings::generation_terms_cover(&read, analyzer.fingerprint(), LSN).unwrap());
        assert!(
            !postings::generation_terms_cover(&read, analyzer.fingerprint(), advanced).unwrap()
        );
        drop(read);
        drop(fixture.db);

        assert!(fixture
            .pin
            .probe_lexical_corpus(CACHE, analyzer.fingerprint())
            .unwrap());
    }

    #[test]
    fn postings_encode_inserts_and_replay_is_a_noop() {
        let fixture = Fixture::new();
        let analyzer = WordAnalyzer;
        let a = fixture.body_at(0, 81, "Alpha beta alpha");
        let b = fixture.body_at(1, 82, "beta gamma");
        let group = fixture.encode_group(90, &[a.clone(), b.clone()]);
        let receipts = fixture
            .commit_indexed_transaction(Lsn(50), &group, &analyzer)
            .unwrap();
        assert_eq!(receipts.len(), 2);
        assert_eq!(fixture.memories_for("alpha"), vec![a.memory_id]);
        assert_eq!(fixture.memories_for("beta"), vec![a.memory_id, b.memory_id]);
        assert_eq!(fixture.memories_for("gamma"), vec![b.memory_id]);
        let (postings, forward) = fixture.postings_snapshot();
        assert_eq!(postings.len(), 4, "alpha, beta, beta, gamma");
        assert_eq!(forward.len(), 4);
        let txn = fixture.db.read_txn().unwrap();
        crate::tables::lexical_postings::require_lexical_key(&txn).unwrap();
    }

    struct WholeTextAnalyzer(AtomicU64);

    impl LexicalAnalyzer for WholeTextAnalyzer {
        fn fingerprint(&self) -> AnalyzerFingerprint {
            AnalyzerFingerprint::new([0x22; 32])
        }

        fn terms(&self, text: &str, out: &mut Vec<String>) {
            self.0.fetch_add(1, Ordering::Relaxed);
            out.push(
                text.split_once(':')
                    .map_or(text, |(body, _)| body)
                    .to_lowercase(),
            );
        }
    }

    #[test]
    fn a_filing_under_another_analyzer_leaves_the_corpus_unstamped() {
        let fixture = Fixture::new();
        let first = fixture.body_at(0, 81, "Alpha Beta");
        let second = fixture.body_at(1, 82, "Alpha Gamma");
        let stamp = || postings::analyzer_fingerprint(&fixture.db.read_txn().unwrap()).unwrap();
        fixture
            .commit_indexed_transaction(LSN, &fixture.encode_group(90, &[first]), &WordAnalyzer)
            .unwrap();
        assert_eq!(stamp(), Some(WordAnalyzer.fingerprint()));

        let analyzer = WholeTextAnalyzer(AtomicU64::new(0));
        fixture
            .commit_indexed_transaction(LSN.next(), &fixture.encode_group(91, &[second]), &analyzer)
            .unwrap();
        assert_eq!(stamp(), None);

        let summary = LexicalIndexing::new(
            &WordAnalyzer,
            &*fixture.db.subject_keys(fixture.scope()).unwrap(),
        )
        .refile_on_open(&fixture.db, NAMESPACE, fixture.pin.identity().space())
        .unwrap()
        .unwrap();
        assert_eq!(summary.previous(), None);
        assert_eq!(summary.documents(), 2);
        assert_eq!(stamp(), Some(WordAnalyzer.fingerprint()));
        assert_eq!(fixture.memories_for("alpha").len(), 2);
    }

    #[test]
    fn postings_filed_under_another_analyzer_are_refiled_on_open() {
        for documents in [1, 3] {
            let fixture = Fixture::new();
            let bodies: Vec<_> = (0..documents)
                .map(|slot| fixture.body_at(slot, 81 + slot as u8, &format!("Alpha Beta:{slot}")))
                .collect();
            let ids: Vec<_> = bodies.iter().map(|body| body.memory_id).collect();
            let group = fixture.encode_group(90, &bodies);
            fixture
                .commit_indexed_transaction(LSN, &group, &WordAnalyzer)
                .unwrap();
            let fixture = fixture.reopen();
            let stamp = |fixture: &Fixture| {
                postings::analyzer_fingerprint(&fixture.db.read_txn().unwrap()).unwrap()
            };
            assert_eq!(stamp(&fixture), Some(WordAnalyzer.fingerprint()));
            assert_eq!(fixture.memories_for("alpha"), ids);

            let analyzer = WholeTextAnalyzer(AtomicU64::new(0));
            let reconcile = |fixture: &Fixture| {
                LexicalIndexing::new(
                    &analyzer,
                    &*fixture.db.subject_keys(fixture.scope()).unwrap(),
                )
                .refile_on_open(&fixture.db, NAMESPACE, fixture.pin.identity().space())
                .unwrap();
            };
            reconcile(&fixture);
            assert_eq!(analyzer.0.load(Ordering::Relaxed), documents);
            assert_eq!(stamp(&fixture), Some(analyzer.fingerprint()));
            let mut query = Vec::new();
            analyzer.terms("ALPHA BETA", &mut query);
            assert_eq!(fixture.memories_for(&query[0]), ids);
            assert!(fixture.memories_for("alpha").is_empty());

            let fixture = fixture.reopen();
            let before = fixture.postings_snapshot();
            analyzer.0.store(0, Ordering::Relaxed);
            reconcile(&fixture);
            assert_eq!(analyzer.0.load(Ordering::Relaxed), 0);
            assert_eq!(fixture.postings_snapshot(), before);
        }
    }

    #[test]
    fn postings_replay_matches_live() {
        let fixture = Fixture::new();
        let analyzer = WordAnalyzer;
        let a = fixture.body_at(0, 83, "one one two three");
        let b = fixture.body_at(1, 84, "three two");
        let ids = [a.memory_id, b.memory_id];
        let group = fixture.encode_group(91, &[a, b]);
        fixture
            .commit_indexed_transaction(Lsn(51), &group, &analyzer)
            .unwrap();
        let live = fixture.postings_snapshot();
        fixture
            .commit_indexed_transaction(Lsn(51), &group, &analyzer)
            .unwrap();
        assert_eq!(fixture.postings_snapshot(), live);
        let fixture = fixture.reopen();
        assert_eq!(fixture.postings_snapshot(), live);
        let txn = fixture.db.read_txn().unwrap();
        let postings = crate::PostingsReader::open(&txn).unwrap();
        let corpus = postings.corpus(&txn).unwrap();
        let lengths = ids.map(|id| corpus.length(id).unwrap());
        let recount = ids.map(|id| {
            live.1
                .iter()
                .filter(|(memory, _)| *memory == id.to_be_bytes())
                .map(|(_, (_, count))| count)
                .sum::<u32>()
        });
        assert_eq!(lengths, recount);
        assert_eq!(lengths, [4, 2]);
        assert_eq!(corpus.stats().documents(), ids.len() as u64);
        assert_eq!(
            corpus.stats().average_length(),
            f64::from(recount.iter().sum::<u32>()) / ids.len() as f64
        );
    }

    #[test]
    fn postings_single_encode_indexed_then_repeat_is_a_noop() {
        let fixture = Fixture::new();
        let analyzer = WordAnalyzer;
        let body = fixture.body_at(0, 84, "solo term");
        let record =
            SpaceEncodePayload::new(fixture.pin.identity(), request(), body.clone()).unwrap();
        let keys = fixture.db.subject_keys(fixture.scope()).unwrap();
        let lexical = LexicalIndexing::new(&analyzer, &*keys);
        for _ in 0..2 {
            fixture
                .pin
                .commit_space_encode_indexed(
                    &fixture.db,
                    NAMESPACE,
                    fixture.active,
                    LSN,
                    &record,
                    &*keys,
                    Some(&lexical),
                )
                .unwrap();
        }
        assert_eq!(fixture.memories_for("solo"), vec![body.memory_id]);
        assert_eq!(fixture.postings_snapshot().0.len(), 2);
    }

    #[test]
    fn postings_forget_without_keys_removes_entries() {
        for mode in [ForgetMode::Soft, ForgetMode::Hard] {
            let fixture = Fixture::new();
            let analyzer = WordAnalyzer;
            let a = fixture.body_at(0, 85, "keep shared");
            let b = fixture.body_at(1, 86, "drop shared");
            let group = fixture.encode_group(92, &[a.clone(), b.clone()]);
            fixture
                .commit_indexed_transaction(Lsn(52), &group, &analyzer)
                .unwrap();
            let forget = fixture.forget_group(94, b.memory_id, mode);
            fixture
                .pin
                .commit_space_transaction_without_keys(
                    &fixture.db,
                    NAMESPACE,
                    fixture.active,
                    Lsn(53),
                    &forget,
                )
                .unwrap();
            assert_eq!(fixture.memories_for("shared"), vec![a.memory_id]);
            assert!(fixture.memories_for("drop").is_empty());
            assert_eq!(fixture.memories_for("keep"), vec![a.memory_id]);
            let (postings, forward) = fixture.postings_snapshot();
            assert_eq!(postings.len(), 2);
            assert_eq!(forward.len(), 2);
            assert!(forward.iter().all(|(m, _)| *m == a.memory_id.to_be_bytes()));
        }
    }

    #[test]
    fn foreign_postings_key_identity_refuses_and_writes_nothing() {
        let fixture = Fixture::new();
        let first = fixture.body_at(0, 87, "first");
        fixture
            .commit_indexed_transaction(Lsn(54), &fixture.encode_group(95, &[first]), &WordAnalyzer)
            .unwrap();
        let txn = fixture.db.write_txn().unwrap();
        {
            let mut ids = txn
                .open_table(crate::tables::lexical_postings::LEXICAL_KEY_ID_TABLE)
                .unwrap();
            let mut id = ids.get(0).unwrap().unwrap().value();
            id[0] ^= 1;
            ids.insert(0, id).unwrap();
        }
        txn.commit().unwrap();
        let before = fixture.postings_snapshot();
        let second = fixture.body_at(1, 88, "second");
        let group = fixture.encode_group(96, std::slice::from_ref(&second));
        let error = fixture
            .commit_indexed_transaction(Lsn(55), &group, &WordAnalyzer)
            .unwrap_err();
        assert!(
            matches!(error, MetadataSinkError::Corruption(_)),
            "{error:?}"
        );
        assert_eq!(fixture.postings_snapshot(), before);
        let txn = fixture.db.read_txn().unwrap();
        assert!(txn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(second.memory_id.to_be_bytes())
            .unwrap()
            .is_none());
    }

    #[test]
    fn unindexed_write_leaves_no_postings_key() {
        let fixture = Fixture::new();
        let a = fixture.body_at(0, 89, "unindexed text");
        fixture
            .commit_transaction(Lsn(56), &fixture.encode_group(97, &[a]))
            .unwrap();
        assert!(fixture.postings_snapshot().0.is_empty());
        let txn = fixture.db.read_txn().unwrap();
        assert_eq!(
            crate::tables::lexical_postings::require_lexical_key(&txn),
            Err(LexicalPostingsError::KeyAbsent)
        );
    }

    #[test]
    fn forgetting_and_restoring_preserve_version_boundaries() {
        let fixture = Fixture::new();
        let encoded = fixture.body();
        let memory = encoded.memory_id;
        let encode = fixture.encode_group(90, &[encoded]);
        let forget = fixture.forget_group(92, memory, ForgetMode::Soft);
        let restore = fixture.restore_group(94, memory);
        for (lsn, group) in [
            (LSN, &encode),
            (LSN.next(), &forget),
            (LSN.next().next(), &restore),
        ] {
            fixture.commit_transaction(lsn, group).unwrap();
            fixture.commit_transaction(lsn, group).unwrap();
        }
        let fixture = fixture.reopen();
        let read = fixture.db.read_txn().unwrap();
        let scope = RowScope::new(NAMESPACE, fixture.pin.identity().space());
        let records = MetadataDb::generation_records(&read, scope);
        let keys = fixture.db.subject_keys(scope).unwrap();
        let initial_at = encode.committed_at_unix_nanos();
        let forgotten_at = forget.committed_at_unix_nanos();
        let restored_at = restore.committed_at_unix_nanos();
        for (cutoff, visible) in [
            (initial_at - 1, false),
            (initial_at, true),
            (forgotten_at - 1, true),
            (forgotten_at, false),
            (restored_at - 1, false),
            (restored_at, true),
        ] {
            assert_eq!(
                records
                    .memory_version(memory, Some(cutoff), &*keys, |_| true)
                    .unwrap()
                    .is_some(),
                visible
            );
        }
        let versions = crate::VersionRead::open(&read, scope, Some(forgotten_at)).unwrap();
        let image = versions
            .image(crate::VersionRow::Memory(memory))
            .unwrap()
            .unwrap();
        assert!(matches!(
            image.header().disposition(),
            crate::VersionDisposition::Tombstone { .. }
        ));
        assert_eq!(
            image.header().id().recorded_from().wal_order(),
            (LSN.next().raw(), 0)
        );
        assert!(records
            .memory_version(memory, Some(initial_at), &*keys, |_| false)
            .unwrap()
            .is_none());
    }

    /// Memory ids by session, each list in memory-id order.
    type SessionView = std::collections::BTreeMap<u64, Vec<MemoryId>>;

    impl Fixture {
        fn restore_group(&self, txn_byte: u8, id: MemoryId) -> SpaceTransactionPayload {
            let identity = self.pin.identity();
            SpaceTransactionPayload::new_group(
                identity,
                TxnId(uuid::Uuid::from_bytes([txn_byte; 16])),
                987_700,
                vec![SpaceTransactionOperation::restore(
                    brain_storage::wal::payload::RestorePayload {
                        memory_id: id,
                        request_id: RequestId::from([txn_byte.wrapping_add(1); 16]),
                        space_id: identity.space(),
                        namespace_id: NAMESPACE,
                    },
                    [0xB2; 32],
                    978,
                )
                .unwrap()],
            )
            .unwrap()
        }
    }

    /// One generation's log records in order, and the index each must leave.
    struct SessionScript {
        records: Vec<(Lsn, SessionRecord)>,
        expected: Vec<SessionView>,
    }

    enum SessionRecord {
        Transaction(SpaceTransactionPayload),
        Encode(EncodePayload),
    }

    impl Fixture {
        fn session_script(&self) -> SessionScript {
            let mut other_session = self.body_at(2, 103, "c");
            other_session.session_id = SessionId(5);
            let bodies = [
                self.body_at(0, 101, "a"),
                self.body_at(1, 102, "b"),
                other_session,
            ];
            let single = self.body_at(3, 104, "d");
            let [a, b, c] = bodies.each_ref().map(|body| body.memory_id);
            let d = single.memory_id;
            let transaction = SessionRecord::Transaction;
            let records = vec![
                (Lsn(35), transaction(self.encode_group(110, &bodies))),
                (
                    Lsn(36),
                    transaction(self.forget_group(112, b, ForgetMode::Soft)),
                ),
                (
                    Lsn(37),
                    transaction(self.forget_group(114, c, ForgetMode::Hard)),
                ),
                (Lsn(38), transaction(self.restore_group(116, b))),
                (Lsn(39), transaction(self.restore_group(118, c))),
                (
                    Lsn(40),
                    transaction(self.forget_group(120, a, ForgetMode::Soft)),
                ),
                (LSN, SessionRecord::Encode(single)),
            ];
            let view = |sessions: &[(u64, &[MemoryId])]| -> SessionView {
                sessions
                    .iter()
                    .map(|(session, ids)| (*session, ids.to_vec()))
                    .collect()
            };
            let expected = vec![
                view(&[(3, &[a, b]), (5, &[c])]),
                view(&[(3, &[a]), (5, &[c])]),
                view(&[(3, &[a])]),
                view(&[(3, &[a, b])]),
                view(&[(3, &[a, b])]),
                view(&[(3, &[b])]),
                view(&[(3, &[b, d])]),
            ];
            SessionScript { records, expected }
        }

        fn apply(&self, (lsn, record): &(Lsn, SessionRecord)) {
            match record {
                SessionRecord::Transaction(transaction) => {
                    self.commit_transaction(*lsn, transaction).unwrap();
                }
                SessionRecord::Encode(body) => {
                    assert_eq!(*lsn, LSN);
                    self.commit(body.clone()).unwrap();
                }
            }
        }

        /// The session index as `first_n` reads it, and the active rows it
        /// must equal, over every session any row names.
        fn session_views(&self) -> (SessionView, SessionView) {
            let txn = self.db.write_txn().unwrap();
            let mut active = SessionView::new();
            let mut sessions = std::collections::BTreeSet::new();
            for entry in txn.open_table(MEMORIES_TABLE).unwrap().iter().unwrap() {
                let (key, row) = entry.unwrap();
                let row = row.value();
                sessions.insert(row.session_id);
                if row.is_active() {
                    active
                        .entry(row.session_id)
                        .or_default()
                        .push(MemoryId::from_be_bytes(key.value()));
                }
            }
            let mut indexed = SessionView::new();
            for session in sessions {
                let ids =
                    crate::session_memories_first_n(&txn, SessionId(session), usize::MAX).unwrap();
                if !ids.is_empty() {
                    indexed.insert(session, ids);
                }
            }
            (indexed, active)
        }

        fn assert_session_index(&self, expected: &SessionView) {
            let (indexed, active) = self.session_views();
            assert_eq!(indexed, active, "the index equals the active memories");
            assert_eq!(&indexed, expected);
        }
    }

    #[test]
    fn session_index_follows_encode_forget_and_restore() {
        let live = Fixture::new();
        let script = live.session_script();
        for (record, expected) in script.records.iter().zip(&script.expected) {
            live.apply(record);
            live.assert_session_index(expected);
        }
        let end = script.expected.last().unwrap();
        let live = live.reopen();
        live.assert_session_index(end);
    }

    #[test]
    fn session_index_replay_from_any_durable_prefix_matches_live() {
        let records = Fixture::new().session_script().records.len();
        for durable in 0..=records {
            let fixture = Fixture::new();
            let script = fixture.session_script();
            for record in &script.records[..durable] {
                fixture.apply(record);
            }
            for record in &script.records {
                fixture.apply(record);
            }
            fixture.assert_session_index(script.expected.last().unwrap());
        }
    }

    mod refile_archive_tests;
}
