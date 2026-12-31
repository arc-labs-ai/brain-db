//! This module owns one space's two lexical indexes and the shard's registry of
//! them. A space is addressed by `(namespace, space)`; its documents are in its
//! own index and in no other, so a read never walks a sibling space's postings
//! and a sibling's commit never advances this space's reader generation.
//! Indexes are opened lazily and stay resident under a cap; writers are
//! borrowed from a bounded pool because their heap has a hard floor.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::sync::RwLock;

use serde::{Deserialize, Serialize};
use tantivy::directory::{error::OpenReadError, Directory, META_LOCK};
use tantivy::index::SegmentComponent;
use tantivy::schema::{Schema, FAST, INDEXED, STORED, STRING, TEXT};
use tantivy::{Index, IndexMeta, TantivyError};
use thiserror::Error;

use crate::{LexicalCipher, LexicalCipherError, LexicalGenerationIdentity};

mod encrypted_directory;
pub mod retriever;
mod sealed_file;
mod sealed_writer;
mod tail;
pub mod tokenizer;

pub use encrypted_directory::EncryptedDirectory;
pub use retriever::{
    LexicalError, LexicalFilters, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig,
    MemoryLexicalResult, RankedItem, RankedItemId, TantivyLexicalRetriever, MAX_CONTENT_TERMS,
    MAX_CONTENT_TERM_BYTES,
};
pub use tail::{PinnedStatementTail, PublishedStatements, StatementTail, StatementTailError};
pub use tokenizer::{
    active_lexical_language, build_analyzer, is_unsegmented_script, lexical_terms, BrainTokenizer,
    BRAIN_TOKENIZER_NAME,
};

/// Suffix for the directory holding the replacement index during a rebuild.
pub const REBUILD_SUFFIX: &str = ".rebuild";
/// Suffix for the directory holding the live index during a rebuild swap.
pub const BACKUP_SUFFIX: &str = ".backup";

const META_FILE: &str = "meta.json";
const MANAGED_FILE: &str = ".managed.json";

/// Scope tag carried alongside each [`IndexHandle`] so retrievers
/// can dispatch without an extra lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LexicalScope {
    /// The space's memory-text index directory — `RankedItem.id` is a `MemoryId`.
    MemoryText,
    /// The space's statement index directory — `RankedItem.id` is a `StatementId`.
    StatementText,
}

/// The `(namespace, space)` pair that owns one pair of lexical indexes.
///
/// A space id alone names no namespace, so every index is addressed by both:
/// two namespaces never share an index, and neither do two spaces of one
/// namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpaceAddress {
    namespace: brain_core::NamespaceId,
    space: brain_core::SpaceId,
}

impl SpaceAddress {
    #[must_use]
    pub fn new(namespace: brain_core::NamespaceId, space: brain_core::SpaceId) -> Self {
        Self { namespace, space }
    }

    #[must_use]
    pub fn namespace(self) -> brain_core::NamespaceId {
        self.namespace
    }

    #[must_use]
    pub fn space(self) -> brain_core::SpaceId {
        self.space
    }
}

impl std::fmt::Display for SpaceAddress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.namespace.raw(), self.space.0)
    }
}

/// Resolves the physical generation from the owning records and admits its index scopes.
pub trait LexicalDirs: std::fmt::Debug + Send + Sync {
    /// Raw placement of the current generation's index: where an index is
    /// disposed of once quiesced, and probed for presence before admission.
    fn dir(&self, space: SpaceAddress, scope: LexicalScope) -> Result<PathBuf, LexicalOpenError>;

    /// The current owning generation, if the logical address has active records.
    fn generation(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<LexicalGenerationIdentity>, LexicalOpenError>;

    /// Admit the requested scope only while the records and custody match the owner.
    fn admit(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<KeyedLexicalDirectory, LexicalOpenError>;
}

/// Filesystem placement and counted custody for one admitted generation and scope.
#[derive(Clone)]
pub struct KeyedLexicalDirectory {
    path: PathBuf,
    space: SpaceAddress,
    identity: LexicalGenerationIdentity,
    scope: LexicalScope,
    cipher: Arc<dyn LexicalCipher>,
}

impl KeyedLexicalDirectory {
    pub fn new(
        path: PathBuf,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
        cipher: Arc<dyn LexicalCipher>,
    ) -> Result<Self, LexicalOpenError> {
        if identity.space() != space.space().0.as_bytes()
            || cipher.identity() != identity
            || cipher.scope() != scope
        {
            return Err(LexicalOpenError::Key {
                space,
                scope,
                source: LexicalCipherError::ScopeMismatch,
            });
        }
        Ok(Self {
            path,
            space,
            identity,
            scope,
            cipher,
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub const fn identity(&self) -> LexicalGenerationIdentity {
        self.identity
    }

    #[must_use]
    pub const fn scope(&self) -> LexicalScope {
        self.scope
    }

    #[must_use]
    pub fn rebuild(&self) -> Self {
        self.sibling(REBUILD_SUFFIX)
    }

    fn sibling(&self, suffix: &str) -> Self {
        let mut name = self.path.as_os_str().to_owned();
        name.push(suffix);
        Self {
            path: PathBuf::from(name),
            ..self.clone()
        }
    }

    fn cipher(&self) -> Arc<dyn LexicalCipher> {
        Arc::clone(&self.cipher)
    }

    fn open_error(&self, source: impl Into<TantivyError>) -> LexicalOpenError {
        LexicalOpenError::Open {
            space: self.space,
            scope: self.scope,
            path: self.path.clone(),
            source: source.into(),
        }
    }
}

impl std::fmt::Debug for KeyedLexicalDirectory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeyedLexicalDirectory")
            .field("path", &self.path)
            .field("identity", &self.identity)
            .field("scope", &self.scope)
            .finish_non_exhaustive()
    }
}

/// An open tantivy `Index` plus the scope and space it serves.
///
/// `tantivy::Index` is internally `Arc`-backed, so cloning is
/// cheap and shares the same underlying tokenizer / directory
/// references — required for the indexer worker
/// and the retriever to hold independent handles.
///
/// `commit_generation` is a monotonic counter the indexer bumps after every
/// successful tantivy commit; because it is an `Arc`, every clone of a handle
/// shares the same counter. The retriever reads it to decide whether the
/// writer has committed since its last `IndexReader::reload()` — reloading
/// only when the generation advanced instead of on every query, while still
/// serving every committed write (read-your-commits, invariant #7). The
/// counter is per space per scope: a sibling space's commit cannot advance
/// this space's generation, so it cannot force this space's reader to reload.
#[derive(Clone)]
pub struct IndexHandle {
    pub index: Index,
    pub scope: LexicalScope,
    pub space: SpaceAddress,
    admission: KeyedLexicalDirectory,
    commit_generation: Arc<AtomicU64>,
    commit_state: Arc<AtomicU8>,
    /// Held shared while a records snapshot opens against this index's
    /// published documents, and exclusively before a publication is
    /// acknowledged.
    publication_gate: Arc<RwLock<()>>,
    /// Publications waiting in [`Self::await_held_publications`].
    awaiting_publications: Arc<AtomicUsize>,
}

/// Determines whether a reader may certify memory coverage or must retry.
#[repr(u8)]
enum MemoryCommitState {
    /// A reader may certify coverage after a reload.
    Published,
    /// A commit is being written, so a reader retries.
    InFlight,
    /// The last commit failed, so a reader cannot certify coverage until a commit succeeds.
    Failed,
}

impl IndexHandle {
    /// Build a handle with a fresh commit-generation counter (starts at 0).
    #[must_use]
    fn new(index: Index, admission: KeyedLexicalDirectory) -> Self {
        Self {
            index,
            scope: admission.scope,
            space: admission.space,
            admission,
            commit_generation: Arc::new(AtomicU64::new(0)),
            commit_state: Arc::new(AtomicU8::new(MemoryCommitState::Published as u8)),
            publication_gate: Arc::new(RwLock::new(())),
            awaiting_publications: Arc::new(AtomicUsize::new(0)),
        }
    }

    #[must_use]
    pub const fn identity(&self) -> LexicalGenerationIdentity {
        self.admission.identity
    }

    /// Current commit generation. Advances by one on every successful commit
    /// against this index (see [`bump_commit_generation`](Self::bump_commit_generation)).
    #[must_use]
    pub fn commit_generation(&self) -> u64 {
        self.commit_generation.load(Ordering::Acquire)
    }

    /// Whether a memory commit is in progress.
    #[must_use]
    pub fn commit_in_flight(&self) -> bool {
        self.commit_state.load(Ordering::Acquire) == MemoryCommitState::InFlight as u8
    }

    /// A shared reference to this handle's commit-generation counter, so the
    /// indexer's drain loop can bump it without holding the whole handle.
    #[must_use]
    pub fn commit_generation_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.commit_generation)
    }

    /// Record that a commit has landed: advance the generation so readers
    /// sharing this counter know to reload. `Release` pairs with the
    /// retriever's `Acquire` read so the committed segments are visible once
    /// the new generation is.
    pub fn bump_commit_generation(&self) {
        self.commit_generation.fetch_add(1, Ordering::Release);
    }

    /// Hold every publication of this index unacknowledged until the guard
    /// drops. A searcher taken under the guard holds every publication
    /// acknowledged before it was taken.
    pub fn hold_publications(&self) -> std::sync::RwLockReadGuard<'_, ()> {
        self.publication_gate
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Wait until no guard from [`Self::hold_publications`] is held. A
    /// publication committed before this call is acknowledged only after it
    /// returns, so a records snapshot opened under a guard never holds the
    /// acknowledgement of a commit its searcher lacks.
    pub fn await_held_publications(&self) {
        self.awaiting_publications.fetch_add(1, Ordering::SeqCst);
        let released = self
            .publication_gate
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.awaiting_publications.fetch_sub(1, Ordering::SeqCst);
        drop(released);
    }

    /// How many publications are waiting in [`Self::await_held_publications`]
    /// for held guards to drop. A publication counted here is not yet
    /// acknowledged.
    #[must_use]
    pub fn awaiting_publications(&self) -> usize {
        self.awaiting_publications.load(Ordering::SeqCst)
    }
}

impl std::fmt::Debug for IndexHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexHandle")
            .field("scope", &self.scope)
            .field("space", &self.space)
            .field("identity", &self.identity())
            .field("commit_generation", &self.commit_generation())
            .finish()
    }
}

/// One space's lexical handle bundle. Always carries both indexes.
#[derive(Debug)]
pub struct SpaceLexical {
    pub space: SpaceAddress,
    pub memory_text: IndexHandle,
    pub statements: IndexHandle,
}

/// Result of [`SpaceLexical::open`]. The caller must act on the status
/// arms itself: an index reporting `NeedsRebuild` serves reads from whatever
/// it holds, and nothing in this crate schedules the rebuild.
#[derive(Debug)]
pub struct SpaceLexicalStartup {
    pub lexical: Arc<SpaceLexical>,
    pub memory_status: IndexStatus,
    pub statements_status: IndexStatus,
}

/// Per-index readiness reported by [`SpaceLexical::open`].
#[derive(Debug)]
pub enum IndexStatus {
    /// The committed index uses the expected schema, language and analyzer.
    Ready,
    /// Caller must rebuild before reads are valid.
    NeedsRebuild { reason: RebuildReason },
}

/// Why an index needs to be rebuilt.
#[derive(Debug)]
pub enum RebuildReason {
    /// The space's index directory held no committed index.
    ///
    /// A lexical index is derived from rows, so an absent directory means
    /// "rebuild me from this space's rows", never "this space has no
    /// documents". Reporting it `Ready` would leave a space holding rows and
    /// an empty index, with nothing scheduled to notice. For a space that
    /// genuinely holds no rows the rebuild reads nothing and costs a committed,
    /// empty index — which is the state the open path could not otherwise produce.
    FreshDirectory,
    /// The directory existed but tantivy could not open it.
    OpenFailed(String),
    /// The index schema differs from the schema for this lexical scope.
    SchemaMismatch,
    /// The index holds terms stemmed in a different language than this
    /// process queries with.
    LexicalLanguageMismatch {
        found: String,
        expected: &'static str,
    },
    /// The index terms were produced by a different analyzer.
    AnalyzerChanged,
    /// `meta.json` payload was non-empty but could not be parsed as
    /// the brain-side wrapper. Treated as corruption.
    PayloadCorrupt(String),
}

#[derive(Debug, Error)]
pub enum LexicalOpenError {
    #[error("create lexical index directory for space `{space}` at `{path}`: {source}")]
    Mkdir {
        space: SpaceAddress,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("create lexical index for space `{space}` at `{path}`: {source}")]
    Create {
        space: SpaceAddress,
        path: PathBuf,
        #[source]
        source: tantivy::TantivyError,
    },
    #[error("lexical custody for {scope:?} in space `{space}`: {source}")]
    Key {
        space: SpaceAddress,
        scope: LexicalScope,
        #[source]
        source: LexicalCipherError,
    },
    #[error("open {scope:?} index for space `{space}` at `{path}`: {source}")]
    Open {
        space: SpaceAddress,
        scope: LexicalScope,
        path: PathBuf,
        #[source]
        source: TantivyError,
    },
    #[error("reconcile lexical index for space `{space}` at `{path}`: {source}")]
    Reconcile {
        space: SpaceAddress,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the lexical index directory for space `{space}` cannot be named: {reason}")]
    Unaddressed { space: SpaceAddress, reason: String },
    /// The generation this open admitted was withdrawn from readers while the
    /// open was in flight. A withdrawal of any other generation never refuses
    /// an open. The directory is intact; the same open may be retried.
    #[error("lexical admission for space `{space}` was withdrawn while its index was opening")]
    Withdrawn { space: SpaceAddress },
}

impl LexicalOpenError {
    pub fn is_authentication_failure(&self) -> bool {
        use tantivy::directory::error::OpenReadError;

        let source = match self {
            Self::Open { source, .. } | Self::Create { source, .. } => source,
            _ => return false,
        };
        let io_error = match source {
            TantivyError::OpenReadError(OpenReadError::IoError { io_error, .. })
            | TantivyError::IoError(io_error) => io_error,
            _ => return false,
        };
        io_error
            .get_ref()
            .and_then(|source| source.downcast_ref::<LexicalCipherError>())
            == Some(&LexicalCipherError::AuthenticationFailed)
    }
}

/// Schema for a space's memory-text index, whose `text` field holds the memory
/// text followed by its attachment descriptions and its derived texts. The index's location names its space, so
/// no document carries one.
#[must_use]
pub fn memory_text_schema() -> Schema {
    let mut sb = Schema::builder();
    // MemoryId is u128 (16 bytes big-endian);
    // bytes field, INDEXED so the indexer worker can
    // delete_term by id on FORGET / re-Upsert, STORED so the
    // retriever surfaces it in `RankedItem.id`.
    sb.add_bytes_field("memory_id", INDEXED | STORED);
    // The field holds memory text, its attachment descriptions and its derived
    // texts so BM25 uses one length-normalisation population; tantivy
    // exposes no per-field K1/B.
    sb.add_text_field("text", TEXT);
    sb.add_text_field("speaker", STRING);
    sb.add_u64_field("kind", INDEXED);
    sb.add_u64_field("ingested_at", INDEXED | FAST);
    // Context (session/conversation) id — the read-path scope tag that
    // lets the front filter narrow a query to a single context before
    // any expensive stage runs. INDEXED for exact term filter, FAST
    // for selectivity-driven set ops.
    sb.add_u64_field("session", INDEXED | FAST);
    sb.add_u64_field("record_time_ns", INDEXED | FAST);
    sb.add_u64_field("event_time_ns", INDEXED | FAST);
    sb.add_bytes_field("entity_id", INDEXED);
    sb.build()
}

use brain_core::nodes::source_context::fold_speaker_text;
pub use brain_core::nodes::source_context::{normalize_speaker_name, MAX_SPEAKER_BYTES};

/// A cue with its original word order, folded for exact speaker lookup.
#[derive(Default)]
pub struct SpeakerCue {
    text: String,
    words: Vec<(usize, usize)>,
}

impl SpeakerCue {
    pub fn new(cue: &str) -> Self {
        let text = fold_speaker_text(cue);
        let mut start = 0;
        let words = text
            .split_terminator(' ')
            .filter(|word| !word.is_empty())
            .map(|word| {
                let end = start + word.len();
                let word = (start, end);
                start = end + 1;
                word
            })
            .collect();
        Self { text, words }
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Enumerate whole-name spans without materializing a list of aliases.
    pub fn aliases(&self) -> impl Iterator<Item = &str> {
        use unicode_normalization::char::is_combining_mark;

        self.words
            .iter()
            .enumerate()
            .flat_map(move |(i, &(start, _))| {
                self.words[i..]
                    .iter()
                    .take_while(move |&&(_, end)| end - start <= MAX_SPEAKER_BYTES)
                    .flat_map(move |&(_, end)| {
                        let span = &self.text[start..end];
                        let trimmed = span.trim_matches(|ch: char| {
                            !ch.is_alphanumeric() && !is_combining_mark(ch)
                        });
                        std::iter::once(span)
                            .chain((!trimmed.is_empty() && trimmed != span).then_some(trimmed))
                    })
            })
    }

    pub fn names(&self, speaker: &str) -> bool {
        self.text.contains(speaker) && self.aliases().any(|alias| alias == speaker)
    }
}

/// The lexical body indexed for one memory: its text, then the descriptions
/// of what is attached to it, then its derived texts (the questions it
/// answers, its facts' classes and relation words), each nonblank addition on
/// its own line. All of them occupy the single
/// `text` field of [`memory_text_schema`] so BM25 length normalisation
/// treats them as one population; tantivy exposes no per-field `K1`/`B`.
#[must_use]
pub fn expanded_memory_body(text: &str, described: &[String], derived: &[String]) -> String {
    let additions = described
        .iter()
        .chain(derived)
        .map(|addition| addition.trim())
        .filter(|addition| !addition.is_empty());
    let mut body = text.to_owned();
    for addition in additions {
        body.push('\n');
        body.push_str(addition);
    }
    body
}

/// Schema for a space's canonical facts and derived search documents.
#[must_use]
pub fn statements_schema() -> Schema {
    let mut sb = Schema::builder();
    // 16-byte u128 statement id; INDEXED so the indexer worker
    // can delete_term by id on tombstone / supersede,
    // STORED so retrieval surfaces it in `RankedItem.id`.
    sb.add_bytes_field("statement_id", INDEXED | STORED);
    sb.add_text_field("subject_name", TEXT);
    // predicate_name is a human-readable identifier (e.g.
    // "lives_in"); tantivy's STRING text option indexes the
    // whole value as one untokenised term, giving exact-match
    // semantics without leaving the text-field analyzer path.
    sb.add_text_field("predicate_name", STRING);
    // The predicate's local name as words (`lives_in` → "lives in"); recall
    // counts the memories whose facts name a cue word through it.
    sb.add_text_field("predicate_label", TEXT);
    sb.add_u64_field("predicate_id", INDEXED);
    sb.add_text_field("object_text", TEXT);
    sb.add_u64_field("kind", INDEXED);
    sb.add_u64_field("confidence_bucket", INDEXED | FAST);
    sb.add_u64_field("extracted_at", INDEXED | FAST);
    // Per-utterance session/conversation id for lexical filtering. A value of
    // 0 means the statement carries no session and is never admitted by a
    // filter naming a session.
    sb.add_u64_field("session", INDEXED | FAST);
    sb.add_u64_field("document_kind", INDEXED | STORED);
    sb.add_bytes_field("fact_source", INDEXED | STORED);
    sb.add_bytes_field("derived_document_id", INDEXED | STORED);
    sb.add_bytes_field("derived_source", INDEXED | STORED);
    sb.add_text_field("derived_text", TEXT);
    sb.add_u64_field("derived_session", INDEXED | FAST);
    sb.add_u64_field("derived_recorded_at_unix_nanos", INDEXED | FAST);
    sb.build()
}

/// JSON payload written into the tantivy `IndexMeta::payload` field
/// by the indexer worker on first commit. The open path only reads it.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BrainSchemaPayload {
    /// Stemming language whose terms this index holds, from
    /// [`active_lexical_language`].
    /// An index built under one language answers queries stemmed by another
    /// with terms it never stored, so a mismatch on open → `NeedsRebuild`.
    pub lexical_language: String,
    /// Digest of the probe tokens emitted by the commit's analyzer.
    pub analyzer_fingerprint: [u8; 32],
}

/// The complete source WAL prefix represented by an admitted searcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LexicalFrontier {
    identity: LexicalGenerationIdentity,
    through_lsn: u64,
}

impl LexicalFrontier {
    #[must_use]
    pub const fn identity(self) -> LexicalGenerationIdentity {
        self.identity
    }

    #[must_use]
    pub const fn through_lsn(self) -> u64 {
        self.through_lsn
    }

    /// A reader may cover only its own generation and a prefix of the pinned records.
    #[must_use]
    pub fn through_for(self, identity: LexicalGenerationIdentity, pinned_lsn: u64) -> Option<u64> {
        (self.identity == identity && self.through_lsn <= pinned_lsn).then_some(self.through_lsn)
    }
}

/// Source progress committed in the authenticated lexical index metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LexicalCoverage {
    Complete(u64),
    /// A complete rebuild is required to establish a replay base.
    Unavailable,
}

impl LexicalCoverage {
    /// Read the writer's committed base under its exclusive writer lock.
    pub fn load(
        index: &Index,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> tantivy::Result<Self> {
        Ok(Self::committed(index, identity, scope)?.unwrap_or(Self::Unavailable))
    }

    /// Read committed coverage, with no value for an index without a commit payload.
    pub fn committed(
        index: &Index,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> tantivy::Result<Option<Self>> {
        let meta = index.load_metas()?;
        Ok(meta
            .payload
            .as_ref()
            .map(|_| Self::from_meta(&meta, identity, scope)))
    }

    fn from_meta(
        meta: &IndexMeta,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Self {
        let commit = meta
            .payload
            .as_deref()
            .and_then(|payload| serde_json::from_str::<LexicalCommitPayload>(payload).ok());
        match commit {
            Some(commit)
                if commit.lexical_language == active_lexical_language()
                    && commit.analyzer_fingerprint == tokenizer::active_analyzer_fingerprint() =>
            {
                commit
                    .source
                    .filter(|stamp| stamp.owner == commit_owner(identity) && stamp.scope == scope)
                    .map_or(Self::Unavailable, |stamp| stamp.coverage)
            }
            _ => Self::Unavailable,
        }
    }

    #[must_use]
    pub fn payload(self, identity: LexicalGenerationIdentity, scope: LexicalScope) -> String {
        serde_json::to_string(&LexicalCommitPayload {
            lexical_language: active_lexical_language().to_owned(),
            analyzer_fingerprint: tokenizer::active_analyzer_fingerprint(),
            source: Some(LexicalCommitStamp {
                owner: commit_owner(identity),
                scope,
                coverage: self,
            }),
        })
        .expect("lexical commit payload serializes")
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LexicalCommitPayload {
    lexical_language: String,
    analyzer_fingerprint: [u8; 32],
    source: Option<LexicalCommitStamp>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LexicalCommitStamp {
    owner: [[u8; 16]; 3],
    scope: LexicalScope,
    coverage: LexicalCoverage,
}

fn commit_owner(identity: LexicalGenerationIdentity) -> [[u8; 16]; 3] {
    [
        *identity.namespace(),
        *identity.space(),
        *identity.generation(),
    ]
}

impl IndexHandle {
    /// Publish memory documents and coverage together before signalling reload.
    pub fn commit_memory(
        &self,
        writer: &mut tantivy::IndexWriter,
        coverage: LexicalCoverage,
    ) -> tantivy::Result<()> {
        if self.scope != LexicalScope::MemoryText {
            return Err(TantivyError::InvalidArgument(
                "memory coverage requires a memory text writer".into(),
            ));
        }
        self.commit_state
            .store(MemoryCommitState::InFlight as u8, Ordering::Release);
        let result = writer.prepare_commit().and_then(|mut prepared| {
            prepared.set_payload(&coverage.payload(self.identity(), self.scope));
            prepared.commit().map(|_| ())
        });
        let state = if result.is_ok() {
            self.bump_commit_generation();
            MemoryCommitState::Published
        } else {
            MemoryCommitState::Failed
        };
        self.commit_state.store(state as u8, Ordering::Release);
        result
    }

    fn reload_covered_searcher(
        &self,
        reader: &tantivy::IndexReader,
    ) -> tantivy::Result<Option<(tantivy::Searcher, Option<LexicalFrontier>)>> {
        if self.commit_state.load(Ordering::Acquire) != MemoryCommitState::Published as u8 {
            return Ok(None);
        }
        let before = self.index.load_metas()?;
        reader.reload()?;
        let searcher = reader.searcher();
        let after = self.index.load_metas()?;
        let segments = searcher.generation().segments();
        // Match the commit and delete generations that the searcher actually opened.
        let matched = before.opstamp == after.opstamp
            && before.payload == after.payload
            && segments.len() == after.segments.len()
            && after
                .segments
                .iter()
                .all(|segment| segments.get(&segment.id()) == Some(&segment.delete_opstamp()));
        if !matched
            || self.commit_state.load(Ordering::Acquire) != MemoryCommitState::Published as u8
        {
            return Ok(None);
        }
        let frontier = match LexicalCoverage::from_meta(&after, self.identity(), self.scope) {
            LexicalCoverage::Complete(through_lsn) => Some(LexicalFrontier {
                identity: self.identity(),
                through_lsn,
            }),
            _ => None,
        };
        Ok(Some((searcher, frontier)))
    }
}

impl SpaceLexical {
    #[must_use]
    pub const fn identity(&self) -> LexicalGenerationIdentity {
        self.memory_text.identity()
    }

    /// Open or create both scopes of the owning generation.
    pub fn open(
        dirs: &dyn LexicalDirs,
        space: SpaceAddress,
    ) -> Result<SpaceLexicalStartup, LexicalOpenError> {
        let identity = require_generation(dirs, space)?;
        Self::open_generation(dirs, space, identity)
    }

    /// Open or create both scopes for the caller's checked owning generation.
    pub fn open_generation(
        dirs: &dyn LexicalDirs,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
    ) -> Result<SpaceLexicalStartup, LexicalOpenError> {
        let (memory, statements) = admit_scopes(dirs, space, identity)?;
        let memory_schema = memory_text_schema();
        let statements_schema = statements_schema();
        let memory_swap = recover_interrupted_swap(&memory, &memory_schema)?;
        let statements_swap = recover_interrupted_swap(&statements, &statements_schema)?;
        confirm_generation(dirs, space, identity)?;
        let opened_memory = memory_swap.apply(&memory_schema)?;
        let opened_statements = statements_swap.apply(&statements_schema)?;
        let memory = open_or_create(memory, memory_schema, opened_memory)?;
        let statements = open_or_create(statements, statements_schema, opened_statements)?;
        Ok(Self::startup(space, memory, statements))
    }

    /// Open both indexes without creating directories or applying swap recovery.
    pub fn open_existing(
        dirs: &dyn LexicalDirs,
        space: SpaceAddress,
    ) -> Result<Option<SpaceLexicalStartup>, LexicalOpenError> {
        let Some(identity) = dirs.generation(space)? else {
            return Ok(None);
        };
        Self::open_existing_generation(dirs, space, identity)
    }

    /// Open existing indexes for the caller's checked owning generation.
    pub fn open_existing_generation(
        dirs: &dyn LexicalDirs,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
    ) -> Result<Option<SpaceLexicalStartup>, LexicalOpenError> {
        // A generation whose indexes were never created has nothing to open
        // and needs no custody: a generation with no admitted payload has no
        // lexical key, and its absent indexes answer `None`, not a key fault.
        for scope in [LexicalScope::MemoryText, LexicalScope::StatementText] {
            let path = dirs.dir(space, scope)?;
            if matches!(fs::symlink_metadata(&path), Err(error) if error.kind() == io::ErrorKind::NotFound)
            {
                confirm_generation(dirs, space, identity)?;
                return Ok(None);
            }
        }
        let (memory, statements) = admit_scopes(dirs, space, identity)?;
        let memory = open_present(&memory, &memory_text_schema(), IndexProbe::Live)?
            .map(|(index, status)| (IndexHandle::new(index, memory), status));
        let statements = open_present(&statements, &statements_schema(), IndexProbe::Live)?
            .map(|(index, status)| (IndexHandle::new(index, statements), status));
        confirm_generation(dirs, space, identity)?;
        Ok(match (memory, statements) {
            (Some(memory), Some(statements)) => Some(Self::startup(space, memory, statements)),
            _ => None,
        })
    }

    fn startup(
        space: SpaceAddress,
        (memory_text, memory_status): (IndexHandle, IndexStatus),
        (statements, statements_status): (IndexHandle, IndexStatus),
    ) -> SpaceLexicalStartup {
        for handle in [&memory_text, &statements] {
            handle
                .index
                .tokenizers()
                .register(BRAIN_TOKENIZER_NAME, build_analyzer());
        }
        SpaceLexicalStartup {
            lexical: Arc::new(Self {
                space,
                memory_text,
                statements,
            }),
            memory_status,
            statements_status,
        }
    }
}

fn require_generation(
    dirs: &dyn LexicalDirs,
    space: SpaceAddress,
) -> Result<LexicalGenerationIdentity, LexicalOpenError> {
    dirs.generation(space)?
        .ok_or_else(|| LexicalOpenError::Unaddressed {
            space,
            reason: "space has no active generation".to_owned(),
        })
}

fn confirm_generation(
    dirs: &dyn LexicalDirs,
    space: SpaceAddress,
    identity: LexicalGenerationIdentity,
) -> Result<(), LexicalOpenError> {
    if dirs.generation(space)? != Some(identity) {
        return Err(LexicalOpenError::Unaddressed {
            space,
            reason: "space generation changed during lexical open".to_owned(),
        });
    }
    Ok(())
}

fn admit_scopes(
    dirs: &dyn LexicalDirs,
    space: SpaceAddress,
    identity: LexicalGenerationIdentity,
) -> Result<(KeyedLexicalDirectory, KeyedLexicalDirectory), LexicalOpenError> {
    let admit = |scope| {
        let directory = dirs.admit(space, identity, scope)?;
        if directory.space != space || directory.identity != identity || directory.scope != scope {
            return Err(LexicalOpenError::Key {
                space,
                scope,
                source: LexicalCipherError::ScopeMismatch,
            });
        }
        Ok(directory)
    };
    let memory = admit(LexicalScope::MemoryText)?;
    let statements = admit(LexicalScope::StatementText)?;
    if memory.path == statements.path {
        return Err(LexicalOpenError::Unaddressed {
            space,
            reason: "lexical scopes share a directory".to_owned(),
        });
    }
    Ok((memory, statements))
}

#[derive(Clone, Copy)]
enum IndexProbe {
    Live,
    SwapCandidate,
}

fn open_present(
    admission: &KeyedLexicalDirectory,
    schema: &Schema,
    probe: IndexProbe,
) -> Result<Option<(Index, IndexStatus)>, LexicalOpenError> {
    let directory = match EncryptedDirectory::open(admission.clone()) {
        Ok(directory) => directory,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(admission.open_error(error)),
    };
    if !directory
        .exists(Path::new(META_FILE))
        .map_err(|error| admission.open_error(error))?
    {
        // Interrupted creation can publish the manifest before the first commit metadata.
        match directory.atomic_read(Path::new(MANAGED_FILE)) {
            Ok(_) | Err(OpenReadError::FileDoesNotExist(_)) => return Ok(None),
            Err(error) => return Err(admission.open_error(error)),
        }
    }
    let has_manifest = directory
        .exists(Path::new(MANAGED_FILE))
        .map_err(|error| admission.open_error(error))?;
    let index = match Index::open(directory.clone()) {
        Ok(index) => index,
        Err(error @ TantivyError::DataCorruption(_)) => {
            directory
                .atomic_read(Path::new(META_FILE))
                .map_err(|error| admission.open_error(error))?;
            return Ok(Some((
                Index::create_in_ram(schema.clone()),
                IndexStatus::NeedsRebuild {
                    reason: RebuildReason::OpenFailed(error.to_string()),
                },
            )));
        }
        Err(error) => return Err(admission.open_error(error)),
    };
    let meta = index
        .load_metas()
        .map_err(|error| admission.open_error(error))?;
    let complete_components = has_committed_components(admission, &index, &meta, probe)?;
    let status = if !has_manifest {
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::OpenFailed("managed file manifest is missing".to_owned()),
        }
    } else if !complete_components {
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::OpenFailed("committed segment component is missing".to_owned()),
        }
    } else {
        inspect_index(&meta, schema)
    };
    let index = if matches!(
        status,
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::SchemaMismatch
        }
    ) {
        Index::create_in_ram(schema.clone())
    } else {
        index
    };
    Ok(Some((index, status)))
}

fn open_or_create(
    admission: KeyedLexicalDirectory,
    schema: Schema,
    opened: Option<(Index, IndexStatus)>,
) -> Result<(IndexHandle, IndexStatus), LexicalOpenError> {
    let (index, status) = match opened {
        Some(opened) => opened,
        None => match create_fresh(admission.clone(), schema.clone()) {
            Ok(index) => (
                index,
                IndexStatus::NeedsRebuild {
                    reason: RebuildReason::FreshDirectory,
                },
            ),
            Err(
                error @ LexicalOpenError::Create {
                    source: TantivyError::IndexAlreadyExists,
                    ..
                },
            ) => open_present(&admission, &schema, IndexProbe::Live)?.ok_or(error)?,
            Err(error) => return Err(error),
        },
    };
    Ok((IndexHandle::new(index, admission), status))
}

#[derive(Clone, Copy)]
enum SwapWinner {
    Live,
    Rebuild,
    Backup,
}

struct SwapRecovery<'a> {
    live: &'a KeyedLexicalDirectory,
    rebuild: KeyedLexicalDirectory,
    backup: KeyedLexicalDirectory,
    winner: Option<SwapWinner>,
    opened_live: Option<(Index, IndexStatus)>,
}

impl SwapRecovery<'_> {
    fn apply(self, schema: &Schema) -> Result<Option<(Index, IndexStatus)>, LexicalOpenError> {
        let Some(winner) = self.winner else {
            return Ok(self.opened_live);
        };
        let live = self.live.path();
        let backup = self.backup.path();
        let rebuild = self.rebuild.path();
        let failure = |source| LexicalOpenError::Reconcile {
            space: self.live.space,
            path: live.to_path_buf(),
            source,
        };
        let parent = File::open(parent_directory(live).map_err(failure)?).map_err(failure)?;
        let promoted = match winner {
            SwapWinner::Live => None,
            SwapWinner::Rebuild => Some(rebuild),
            SwapWinner::Backup => Some(backup),
        };
        if let Some(source) = promoted {
            remove_swap_dir(live).map_err(failure)?;
            fs::rename(source, live).map_err(failure)?;
        }
        parent.sync_all().map_err(failure)?;
        let opened = if promoted.is_some() {
            let opened = open_present(self.live, schema, IndexProbe::Live)?;
            if !is_completed_index(&opened) {
                return Err(self.live.open_error(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "promoted lexical index is no longer complete",
                )));
            }
            opened
        } else {
            self.opened_live
        };
        remove_swap_dir(rebuild).map_err(failure)?;
        remove_swap_dir(backup).map_err(failure)?;
        parent.sync_all().map_err(failure)?;
        Ok(opened)
    }
}

/// Check all swap candidates before authorizing any rename or removal.
fn recover_interrupted_swap<'a>(
    live: &'a KeyedLexicalDirectory,
    schema: &Schema,
) -> Result<SwapRecovery<'a>, LexicalOpenError> {
    let rebuild = live.rebuild();
    let backup = live.sibling(BACKUP_SUFFIX);
    let has_rebuild = swap_dir_exists(&rebuild)?;
    let has_backup = swap_dir_exists(&backup)?;
    let probe = if has_rebuild || has_backup {
        IndexProbe::SwapCandidate
    } else {
        IndexProbe::Live
    };
    let opened_live = open_present(live, schema, probe)?;
    let winner = if matches!(probe, IndexProbe::SwapCandidate) {
        let rebuild_complete = is_completed_index(&open_present(&rebuild, schema, probe)?);
        let backup_complete = is_completed_index(&open_present(&backup, schema, probe)?);
        // A completed rebuild awaits publication. Once published, live supersedes backup.
        if rebuild_complete {
            Some(SwapWinner::Rebuild)
        } else if is_completed_index(&opened_live) {
            Some(SwapWinner::Live)
        } else if backup_complete {
            Some(SwapWinner::Backup)
        } else {
            None
        }
    } else {
        None
    };
    Ok(SwapRecovery {
        live,
        rebuild,
        backup,
        winner,
        opened_live,
    })
}

fn swap_dir_exists(admission: &KeyedLexicalDirectory) -> Result<bool, LexicalOpenError> {
    match fs::symlink_metadata(admission.path()) {
        Ok(metadata) if metadata.is_dir() => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Ok(_) => Err(admission.open_error(io::Error::new(
            io::ErrorKind::NotADirectory,
            "lexical swap path is not a directory",
        ))),
        Err(error) => Err(admission.open_error(error)),
    }
}

fn remove_swap_dir(path: &Path) -> io::Result<()> {
    match fs::remove_dir_all(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

fn parent_directory(path: &Path) -> io::Result<&Path> {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "index path has no parent"))
}

fn is_completed_index(opened: &Option<(Index, IndexStatus)>) -> bool {
    // The directory authenticates the owning generation on every metadata record.
    matches!(opened, Some((_, IndexStatus::Ready)))
}

fn has_committed_components(
    admission: &KeyedLexicalDirectory,
    index: &Index,
    meta: &IndexMeta,
    probe: IndexProbe,
) -> Result<bool, LexicalOpenError> {
    let mut complete = true;
    for segment in &meta.segments {
        let components = [
            SegmentComponent::Terms,
            SegmentComponent::Store,
            SegmentComponent::Postings,
            SegmentComponent::Positions,
            SegmentComponent::FastFields,
            SegmentComponent::FieldNorms,
        ];
        for component in components
            .into_iter()
            .chain(segment.has_deletes().then_some(SegmentComponent::Delete))
        {
            let path = segment.relative_path(component);
            let directory = index.directory();
            let present = match probe {
                IndexProbe::Live => directory.exists(&path),
                IndexProbe::SwapCandidate => match directory.open_read(&path) {
                    Ok(_) => Ok(true),
                    Err(OpenReadError::FileDoesNotExist(_)) => Ok(false),
                    Err(error) => Err(error),
                },
            }
            .map_err(|error| admission.open_error(error))?;
            complete &= present;
        }
    }
    Ok(complete)
}

/// Check the schema and the analyzer that produced the committed terms.
fn inspect_index(meta: &IndexMeta, schema: &Schema) -> IndexStatus {
    if &meta.schema != schema {
        return IndexStatus::NeedsRebuild {
            reason: RebuildReason::SchemaMismatch,
        };
    }
    let Some(raw) = meta.payload.as_ref() else {
        return IndexStatus::NeedsRebuild {
            reason: RebuildReason::FreshDirectory,
        };
    };
    let parsed: Result<LexicalCommitPayload, _> = serde_json::from_str(raw);
    match parsed {
        Ok(payload) if payload.lexical_language != tokenizer::active_lexical_language() => {
            IndexStatus::NeedsRebuild {
                reason: RebuildReason::LexicalLanguageMismatch {
                    found: payload.lexical_language,
                    expected: tokenizer::active_lexical_language(),
                },
            }
        }
        Ok(payload) if payload.analyzer_fingerprint != tokenizer::active_analyzer_fingerprint() => {
            IndexStatus::NeedsRebuild {
                reason: RebuildReason::AnalyzerChanged,
            }
        }
        Ok(_) => IndexStatus::Ready,
        Err(err) => IndexStatus::NeedsRebuild {
            reason: RebuildReason::PayloadCorrupt(err.to_string()),
        },
    }
}

/// Create an index in an admitted live or rebuild directory.
pub fn create_fresh(
    admission: KeyedLexicalDirectory,
    schema: Schema,
) -> Result<Index, LexicalOpenError> {
    let space = admission.space;
    let path = admission.path.clone();
    fs::create_dir_all(&path).map_err(|source| LexicalOpenError::Mkdir {
        space,
        path: path.clone(),
        source,
    })?;
    let create = || -> tantivy::Result<Index> {
        let directory = EncryptedDirectory::open(admission)?;
        if Index::exists(&directory)? {
            return Err(TantivyError::IndexAlreadyExists);
        }
        match directory.atomic_read(Path::new(MANAGED_FILE)) {
            Ok(_) | Err(OpenReadError::FileDoesNotExist(_)) => {}
            Err(error) => return Err(error.into()),
        }
        let _lock = directory.acquire_lock(&META_LOCK)?;
        if Index::exists(&directory)? {
            return Err(TantivyError::IndexAlreadyExists);
        }
        let index = Index::create(directory, schema, Default::default())?;
        File::open(parent_directory(&path)?)?.sync_all()?;
        Ok(index)
    };
    create().map_err(|source| LexicalOpenError::Create {
        space,
        path,
        source,
    })
}

/// A shared checkout pool for lexical writers. A tantivy writer's heap has a
/// hard floor ([`brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES`]), so writers
/// are borrowed: the whole lexical writer heap is `total()` floors regardless
/// of space count, idle spaces hold no writer, and a single-space deployment
/// pays one or two floors rather than `total()`.
///
/// A holder of an idle writer gives it back at its next wake when a waiter has
/// asked, and every holder wakes at least once per `release_bound()`, so a
/// waiter that has seen no permit for that long faces writers that are all
/// busy rather than idle.
#[derive(Clone, Debug)]
pub struct WriterPermits {
    total: usize,
    pool: Arc<PermitPool>,
    release_requested: Arc<AtomicBool>,
    release_bound: std::time::Duration,
}

/// The free permit count, and the signal a returned permit raises for a
/// waiter.
#[derive(Debug)]
struct PermitPool {
    available: AtomicUsize,
    returned: std::sync::Mutex<()>,
    wake: std::sync::Condvar,
}

impl WriterPermits {
    /// A pool of `total` permits whose holders wake at least once per
    /// `release_bound`.
    #[must_use]
    pub fn new(total: usize, release_bound: std::time::Duration) -> Self {
        let total = total.max(1);
        Self {
            total,
            pool: Arc::new(PermitPool {
                available: AtomicUsize::new(total),
                returned: std::sync::Mutex::new(()),
                wake: std::sync::Condvar::new(),
            }),
            release_requested: Arc::new(AtomicBool::new(false)),
            release_bound,
        }
    }

    /// Record that a caller found no permit free. Every holder of an idle
    /// writer sharing this pool sees the request and may give one back.
    pub fn request_release(&self) {
        self.release_requested.store(true, Ordering::Release);
    }

    /// Whether a caller is waiting for a permit that no one has released yet.
    #[must_use]
    pub fn release_requested(&self) -> bool {
        self.release_requested.load(Ordering::Acquire)
    }

    /// Mark the outstanding request served. Called by the holder that gave a
    /// permit back.
    pub fn clear_release_request(&self) {
        self.release_requested.store(false, Ordering::Release);
    }

    #[must_use]
    pub fn total(&self) -> usize {
        self.total
    }

    #[must_use]
    pub fn available(&self) -> usize {
        self.pool.available.load(Ordering::Acquire)
    }

    /// The longest a holder of an idle writer takes to see a release request.
    #[must_use]
    pub fn release_bound(&self) -> std::time::Duration {
        self.release_bound
    }

    #[must_use]
    pub fn try_acquire(&self) -> Option<WriterPermit> {
        let mut current = self.pool.available.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return None;
            }
            match self.pool.available.compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(WriterPermit {
                        pool: Arc::clone(&self.pool),
                    })
                }
                Err(next) => current = next,
            }
        }
    }

    /// A permit, asking holders to give an idle writer back and blocking the
    /// calling thread until one is returned. `None` once `release_bound()`
    /// passes with none free: every writer is then busy, not idle. Never call
    /// this on an async executor thread.
    #[must_use]
    pub fn acquire_blocking(&self) -> Option<WriterPermit> {
        let deadline = std::time::Instant::now() + self.release_bound;
        let mut returned = self
            .pool
            .returned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(permit) = self.try_acquire() {
                return Some(permit);
            }
            self.request_release();
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return None;
            }
            returned = self
                .pool
                .wake
                .wait_timeout(returned, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
    }
}

/// A borrowed lexical writer slot. Callers defer a batch when no slot is
/// available; acquiring never creates capacity.
#[must_use]
pub struct WriterPermit {
    pool: Arc<PermitPool>,
}

impl std::fmt::Debug for WriterPermit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WriterPermit")
    }
}

impl Drop for WriterPermit {
    fn drop(&mut self) {
        self.pool.available.fetch_add(1, Ordering::Release);
        let _returned = self
            .pool
            .returned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.pool.wake.notify_all();
    }
}

/// How many spaces' lexical indexes stay open at once.
///
/// Each resident space holds two open tantivy indexes — their segment files
/// mapped and their file handles open — so this count, not the number of
/// spaces on the shard, bounds the descriptors and mappings lexical search
/// holds.
pub const DEFAULT_RESIDENT_SPACES: usize = 64;

/// Space lexical index registry. One open space costs one entry. A shard with
/// a thousand spaces holds at most `resident_cap` open at once and reopens the
/// rest on next touch; it never allocates a thousand of anything. Nothing is
/// opened eagerly: an unused space costs nothing here, and a space with rows
/// but no traffic costs nothing after it falls out of the cap. `resident_cap`
/// is a stated limit in this crate; the shard-wide resident budget in
/// architecture.md section 8c is unimplemented. When that residency manager
/// lands, this cap must become one of its inputs rather than remain a constant
/// here.
pub struct LexicalIndexes {
    dirs: Arc<dyn LexicalDirs>,
    resident_cap: usize,
    writers: WriterPermits,
    resident: RwLock<Resident>,
    clock: AtomicU64,
}

struct Resident {
    open: HashMap<SpaceAddress, Entry>,
    /// Generations with an open in flight. An entry lives while at least one
    /// open of that generation holds an [`OpenTicket`], so the map holds at
    /// most one entry per concurrent open.
    opening: HashMap<LexicalGenerationIdentity, Opening>,
}

/// The opens in flight for one generation and how many times that generation
/// has been withdrawn since the oldest of them began.
struct Opening {
    openers: usize,
    withdrawals: u64,
}

/// One open in flight of one generation. Its insert is refused when that
/// generation is withdrawn after the ticket was taken; withdrawals of other
/// generations leave it alone. Dropping the ticket ends the open.
struct OpenTicket<'a> {
    indexes: &'a LexicalIndexes,
    identity: LexicalGenerationIdentity,
    withdrawals: u64,
}

impl OpenTicket<'_> {
    fn withdrawn(&self, resident: &Resident) -> bool {
        resident
            .opening
            .get(&self.identity)
            .is_none_or(|opening| opening.withdrawals != self.withdrawals)
    }
}

impl Drop for OpenTicket<'_> {
    fn drop(&mut self) {
        let mut resident = self
            .indexes
            .resident
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(opening) = resident.opening.get_mut(&self.identity) {
            opening.openers -= 1;
            if opening.openers == 0 {
                resident.opening.remove(&self.identity);
            }
        }
    }
}

struct Entry {
    lexical: Arc<SpaceLexical>,
    last_used: AtomicU64,
}

impl LexicalIndexes {
    #[must_use]
    pub fn new(dirs: Arc<dyn LexicalDirs>, resident_cap: usize, writers: WriterPermits) -> Self {
        Self {
            dirs,
            resident_cap: resident_cap.max(1),
            writers,
            resident: RwLock::new(Resident {
                open: HashMap::new(),
                opening: HashMap::new(),
            }),
            clock: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn dirs(&self) -> &Arc<dyn LexicalDirs> {
        &self.dirs
    }

    #[must_use]
    pub fn writers(&self) -> &WriterPermits {
        &self.writers
    }

    #[must_use]
    pub fn resident_cap(&self) -> usize {
        self.resident_cap
    }

    #[must_use]
    pub fn resident(&self) -> usize {
        let resident = self
            .resident
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        resident.open.len()
    }

    #[must_use]
    pub fn is_resident(&self, space: SpaceAddress) -> bool {
        let resident = self
            .resident
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        resident.open.contains_key(&space)
    }

    /// Check that the cache still owns the specific admitted bundle.
    pub fn owns(&self, bundle: &Arc<SpaceLexical>) -> bool {
        self.resident
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .open
            .get(&bundle.space)
            .is_some_and(|entry| Arc::ptr_eq(&entry.lexical, bundle))
    }

    /// The current generation's indexes, opened on first touch.
    pub fn get(&self, space: SpaceAddress) -> Result<Arc<SpaceLexical>, LexicalOpenError> {
        let identity = require_generation(self.dirs.as_ref(), space)?;
        if let Some(lexical) = self.cached(space, identity) {
            return Ok(lexical);
        }
        let ticket = self.begin_open(identity);
        let startup = SpaceLexical::open_generation(self.dirs.as_ref(), space, identity)?;
        self.record_startup(&startup);
        self.insert(startup.lexical, false, Some(&ticket))
    }

    /// Return only an existing resident or on-disk index for the current generation.
    pub fn get_existing(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<Arc<SpaceLexical>>, LexicalOpenError> {
        let Some(identity) = self.dirs.generation(space)? else {
            return Ok(None);
        };
        self.get_existing_generation(space, identity)
    }

    /// Return a reader bundle only for the caller's pinned physical generation.
    pub fn get_existing_generation(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
    ) -> Result<Option<Arc<SpaceLexical>>, LexicalOpenError> {
        if self.dirs.generation(space)? != Some(identity) {
            return Ok(None);
        }
        if let Some(lexical) = self.cached(space, identity) {
            return Ok(Some(lexical));
        }
        let ticket = self.begin_open(identity);
        let Some(startup) =
            SpaceLexical::open_existing_generation(self.dirs.as_ref(), space, identity)?
        else {
            return Ok(None);
        };
        self.record_startup(&startup);
        self.insert(startup.lexical, false, Some(&ticket)).map(Some)
    }

    pub fn open_with_status(
        &self,
        space: SpaceAddress,
    ) -> Result<SpaceLexicalStartup, LexicalOpenError> {
        let startup = SpaceLexical::open(self.dirs.as_ref(), space)?;
        self.replace(Arc::clone(&startup.lexical))?;
        self.record_startup(&startup);
        Ok(startup)
    }

    pub fn replace(&self, lexical: Arc<SpaceLexical>) -> Result<(), LexicalOpenError> {
        self.insert(lexical, true, None).map(drop)
    }

    /// Register an open of `identity` so a withdrawal of that generation
    /// before the open is inserted refuses it.
    fn begin_open(&self, identity: LexicalGenerationIdentity) -> OpenTicket<'_> {
        let mut resident = self
            .resident
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let opening = resident.opening.entry(identity).or_insert(Opening {
            openers: 0,
            withdrawals: 0,
        });
        opening.openers += 1;
        OpenTicket {
            indexes: self,
            identity,
            withdrawals: opening.withdrawals,
        }
    }

    fn cached(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
    ) -> Option<Arc<SpaceLexical>> {
        let resident = self
            .resident
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = resident.open.get(&space)?;
        if entry.lexical.identity() != identity {
            return None;
        }
        entry.last_used.store(self.tick(), Ordering::Relaxed);
        Some(Arc::clone(&entry.lexical))
    }

    fn record_startup(&self, startup: &SpaceLexicalStartup) {
        let space = startup.lexical.space;
        self.record_status(space, LexicalScope::MemoryText, &startup.memory_status);
        self.record_status(
            space,
            LexicalScope::StatementText,
            &startup.statements_status,
        );
    }

    /// Drop the space's resident entry. A holder that already took the `Arc`
    /// keeps serving it until it drops it; the next `get` reopens from disk.
    pub fn release(&self, space: SpaceAddress) -> bool {
        let mut resident = self
            .resident
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        resident.open.remove(&space).is_some()
    }

    /// Invalidate an admitted generation and the opens of that generation
    /// already in flight. Opens of every other generation are unaffected.
    pub fn withdraw_generation(&self, space: SpaceAddress, identity: LexicalGenerationIdentity) {
        let mut resident = self
            .resident
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(opening) = resident.opening.get_mut(&identity) {
            opening.withdrawals += 1;
        }
        if resident
            .open
            .get(&space)
            .is_some_and(|entry| entry.lexical.identity() == identity)
        {
            resident.open.remove(&space);
        }
    }

    pub fn contains_generation(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
    ) -> bool {
        self.resident
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .open
            .get(&space)
            .is_some_and(|entry| entry.lexical.identity() == identity)
    }

    fn insert(
        &self,
        lexical: Arc<SpaceLexical>,
        replace: bool,
        ticket: Option<&OpenTicket<'_>>,
    ) -> Result<Arc<SpaceLexical>, LexicalOpenError> {
        let space = lexical.space;
        confirm_generation(self.dirs.as_ref(), space, lexical.identity())?;
        let mut resident = self
            .resident
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if ticket.is_some_and(|ticket| ticket.withdrawn(&resident)) {
            return Err(LexicalOpenError::Withdrawn { space });
        }
        let last_used = self.tick();
        if let Some(entry) = resident.open.get(&space) {
            if !replace && entry.lexical.identity() == lexical.identity() {
                entry.last_used.store(last_used, Ordering::Relaxed);
                return Ok(Arc::clone(&entry.lexical));
            }
        }
        resident.open.insert(
            space,
            Entry {
                lexical: Arc::clone(&lexical),
                last_used: AtomicU64::new(last_used),
            },
        );
        while resident.open.len() > self.resident_cap {
            let evict = resident
                .open
                .iter()
                .min_by_key(|(_, entry)| entry.last_used.load(Ordering::Relaxed))
                .map(|(space, _)| *space)
                .expect("resident is non-empty while over its cap");
            // A holder that already took the Arc continues serving it until it
            // drops it; the resident set is the cap plus in-flight holders.
            resident.open.remove(&evict);
        }
        Ok(lexical)
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Log a space's index as incomplete. This REPORTS and schedules nothing:
    /// no rebuild is queued and the handle the caller already holds still
    /// answers reads from whatever the index contains, which for a fresh
    /// directory is nothing.
    ///
    /// The incompleteness a running process can produce is already covered
    /// elsewhere, which is why no queue is kept here. A fresh directory is the
    /// first open of a space and records completion in the indexer's first
    /// commit; it is logged at DEBUG because a new space is not a fault. An
    /// schema or stemming-language mismatch is fixed for the life of the
    /// process, so it can only be found at the first open of a space and is
    /// rebuilt by boot recovery. A failed rebuild swap returns its own error to
    /// the operator who asked for the rebuild.
    fn record_status(&self, space: SpaceAddress, scope: LexicalScope, status: &IndexStatus) {
        let IndexStatus::NeedsRebuild { reason } = status else {
            return;
        };
        if matches!(reason, RebuildReason::FreshDirectory) {
            tracing::debug!(
                target: "brain_index::lexical",
                namespace = space.namespace().raw(),
                space = %space.space().0,
                ?scope,
                "space lexical index created"
            );
            return;
        }
        tracing::warn!(
            target: "brain_index::lexical",
            namespace = space.namespace().raw(),
            space = %space.space().0,
            ?scope,
            ?reason,
            "space lexical index needs rebuild before its reads are complete"
        );
    }
}

/// Serialise the commit payload recording the stemming language.
#[must_use]
pub fn schema_payload_json() -> String {
    serde_json::to_string(&BrainSchemaPayload {
        lexical_language: tokenizer::active_lexical_language().to_string(),
        analyzer_fingerprint: tokenizer::active_analyzer_fingerprint(),
    })
    .expect("invariant: BrainSchemaPayload always serialises")
}

#[cfg(test)]
mod tests;

#[cfg(test)]
use crate as brain_index;
#[cfg(test)]
#[path = "../../tests/support/lexical.rs"]
mod fixture;
#[cfg(test)]
use fixture::{admission as lexical_test_admission, TestDirs};

/// Measured per-unit storage floor for the lexical indexes: what the two
/// tantivy directories cost EMPTY, before a single document. Multiplied by the
/// unit count, this is the number that decides how finely physical storage can
/// be split. The per-unit floor is paid per SPACE, which is what the resident
/// cap in `LexicalIndexes` bounds.
#[cfg(all(test, not(miri)))]
mod tantivy_floor {
    use super::*;

    fn dir_bytes(p: &std::path::Path) -> u64 {
        let mut total = 0;
        if let Ok(rd) = std::fs::read_dir(p) {
            for e in rd.flatten() {
                if let Ok(m) = e.metadata() {
                    total += if m.is_dir() {
                        dir_bytes(&e.path())
                    } else {
                        m.len()
                    };
                }
            }
        }
        total
    }

    struct FloorCipher(LexicalGenerationIdentity);

    impl LexicalCipher for FloorCipher {
        fn identity(&self) -> LexicalGenerationIdentity {
            self.0
        }

        fn scope(&self) -> LexicalScope {
            LexicalScope::StatementText
        }

        fn new_file_id(&self) -> Result<[u8; 16], LexicalCipherError> {
            Ok(*brain_core::SpaceId::new().0.as_bytes())
        }

        fn seal(
            &self,
            _: &crate::LexicalFileRecord<'_>,
            plaintext: &[u8],
        ) -> Result<Vec<u8>, LexicalCipherError> {
            let mut file_bytes = vec![0; self.sealed_overhead()];
            file_bytes.extend_from_slice(plaintext);
            Ok(file_bytes)
        }

        fn open(
            &self,
            _: &crate::LexicalFileRecord<'_>,
            sealed: &[u8],
        ) -> Result<Vec<u8>, LexicalCipherError> {
            sealed
                .get(self.sealed_overhead()..)
                .map(<[u8]>::to_vec)
                .ok_or(LexicalCipherError::MalformedEnvelope)
        }
    }

    #[test]
    fn an_empty_lexical_index_floor() {
        let dir = tempfile::tempdir().unwrap();
        let stmts = dir.path().join("statements");
        let space = SpaceAddress::new(1.into(), brain_core::SpaceId::new());
        let identity =
            LexicalGenerationIdentity::new([1; 16], *space.space().0.as_bytes(), [2; 16])
                .expect("fixture generation");
        let admission = KeyedLexicalDirectory::new(
            stmts.clone(),
            space,
            identity,
            LexicalScope::StatementText,
            Arc::new(FloorCipher(identity)),
        )
        .expect("fixture admission");
        let idx = create_fresh(admission, statements_schema()).expect("create");
        // A writer is what a live shard holds open; its heap is the real
        // per-unit RAM cost, separate from the bytes on disk.
        let writer = idx.writer::<tantivy::TantivyDocument>(15_000_000);
        let heap_ok = writer.is_ok();
        drop(writer);
        println!(
            "FLOOR tantivy statements empty = {} bytes on disk, writer_heap_15MB_ok={heap_ok}",
            dir_bytes(&stmts)
        );
    }
}
