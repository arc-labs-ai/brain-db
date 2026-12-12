//! This module owns one space's two lexical indexes and the shard's registry of
//! them. A space is addressed by `(namespace, space)`; its documents are in its
//! own index and in no other, so a read never walks a sibling space's postings
//! and a sibling's commit never advances this space's reader generation.
//! Indexes are opened lazily and stay resident under a cap; writers are
//! borrowed from a bounded pool because their heap has a hard floor.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::sync::{OnceLock, RwLock};

use serde::{Deserialize, Serialize};
use tantivy::schema::{Schema, FAST, INDEXED, STORED, STRING, TEXT};
use tantivy::Index;
use thiserror::Error;

pub mod retriever;
pub mod tokenizer;

pub use retriever::{
    LexicalError, LexicalFilters, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig,
    RankedItem, RankedItemId, TantivyLexicalRetriever,
};
pub use tokenizer::{
    active_lexical_language, build_analyzer, is_unsegmented_script, lexical_terms, BrainTokenizer,
    BRAIN_TOKENIZER_NAME,
};

const PROBES: &[&str] = &[
    // Word inflections are stemmed in the active language.
    "running runners jumped",
    // Case folding applies to Unicode letters.
    "MiXeD ÄÖÜ",
    // Decomposed accents are normalized to NFC before tokenization.
    "cafe\u{301}",
    // URLs remain whole terms, including their path and query.
    "https://example.com/path?q=running",
    // Ticket IDs and dotted or underscored identifiers remain whole terms.
    "ACME-1247 brain_storage module.fn",
    // Punctuation separates ordinary words.
    "hello,world! isn't",
    // Digits survive in numeric and alphanumeric runs.
    "12345 abc123",
    // Unsegmented CJK runs emit overlapping character bigrams.
    "中文搜索",
    // Stop words remain indexed.
    "the and or",
];

/// Fingerprint of the indexed form: both schemas' field shape, the
/// analyzer's registered name, and the terms the analyzer actually emits.
/// Stamped on `IndexMeta::payload` and compared on open; a mismatch means
/// the index holds terms this build cannot query, so it must be rebuilt.
#[must_use]
pub fn indexed_form_fingerprint() -> &'static str {
    static FINGERPRINT: OnceLock<String> = OnceLock::new();
    FINGERPRINT.get_or_init(|| {
        let terms: Vec<String> = PROBES
            .iter()
            .map(|probe| lexical_terms(probe).join("\0"))
            .collect();
        fingerprint_inputs(&memory_text_schema(), &statements_schema(), &terms)
    })
}

fn fingerprint_inputs(memory: &Schema, statements: &Schema, terms: &[String]) -> String {
    let memory = serde_json::to_string(memory).expect("invariant: memory schema always serialises");
    let statements =
        serde_json::to_string(statements).expect("invariant: statements schema always serialises");
    let terms = serde_json::to_string(terms).expect("invariant: analyzer terms always serialise");
    let mut hasher = blake3::Hasher::new();
    // Domain tags and NUL separators keep the JSON inputs and tokenizer name distinct.
    for (tag, value) in [
        ("memory-schema", memory.as_str()),
        ("statements-schema", statements.as_str()),
        ("tokenizer-name", BRAIN_TOKENIZER_NAME),
        ("analyzer-terms", terms.as_str()),
    ] {
        hasher.update(tag.as_bytes());
        hasher.update(b"\0");
        hasher.update(value.as_bytes());
        hasher.update(b"\0");
    }
    hasher.finalize().to_hex()[..16].to_string()
}

/// Suffix for the scratch directory the rebuild worker builds the new
/// index into before the atomic swap (`<live>.rebuild`). Public so the
/// rebuild worker and the crash-recovery path agree on one spelling.
pub const REBUILD_SUFFIX: &str = ".rebuild";
/// Suffix for the previous live index, renamed aside during the swap
/// (`<live>.old`) so a crash mid-swap can fall back to it.
pub const OLD_SUFFIX: &str = ".old";

/// Scope tag carried alongside each [`IndexHandle`] so retrievers
/// can dispatch without an extra lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

/// The one directory question this crate cannot answer about itself. A lexical
/// index directory belongs to one space and its name is defined in the storage
/// layout, which sits below this crate in the dependency graph; an implementor
/// resolves `(space, scope)` to that directory and is the only thing that knows
/// the spelling. Two spaces must never resolve to one directory.
///
/// An implementor either names the space's own directory or refuses; it never
/// names a stand-in. The registry caches the index it opens under the space and
/// will not notice the directory was a placeholder, so a stand-in returned
/// during a transient fault would stay in service after the fault cleared.
pub trait LexicalDirs: std::fmt::Debug + Send + Sync {
    /// # Errors
    /// [`LexicalOpenError::Unaddressed`] when the space's directory cannot be
    /// named right now.
    fn dir(&self, space: SpaceAddress, scope: LexicalScope) -> Result<PathBuf, LexicalOpenError>;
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
    commit_generation: Arc<AtomicU64>,
}

impl IndexHandle {
    /// Build a handle with a fresh commit-generation counter (starts at 0).
    #[must_use]
    pub fn new(index: Index, scope: LexicalScope, space: SpaceAddress) -> Self {
        Self {
            index,
            scope,
            space,
            commit_generation: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Current commit generation. Advances by one on every successful commit
    /// against this index (see [`bump_commit_generation`](Self::bump_commit_generation)).
    #[must_use]
    pub fn commit_generation(&self) -> u64 {
        self.commit_generation.load(Ordering::Acquire)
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
}

impl std::fmt::Debug for IndexHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexHandle")
            .field("scope", &self.scope)
            .field("space", &self.space)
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
    /// Index opened cleanly; indexed form and language match.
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
    /// genuinely holds no rows the rebuild reads nothing and costs a stamped,
    /// empty index — which is the state the open path could not otherwise produce.
    FreshDirectory,
    /// The directory existed but tantivy could not open it.
    OpenFailed(String),
    /// `meta.json` payload mismatched [`indexed_form_fingerprint`].
    IndexedFormMismatch {
        found: String,
        expected: &'static str,
    },
    /// The index holds terms stemmed in a different language than this
    /// process queries with.
    LexicalLanguageMismatch {
        found: String,
        expected: &'static str,
    },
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
    /// The space's directory could not be named, so nothing was opened and
    /// nothing is cached. A later call retries.
    #[error("the lexical index directory for space `{space}` cannot be named: {reason}")]
    Unaddressed { space: SpaceAddress, reason: String },
}

#[derive(Debug)]
enum OpenError {
    Mkdir {
        path: PathBuf,
        source: std::io::Error,
    },
    Create {
        path: PathBuf,
        source: tantivy::TantivyError,
    },
}

impl OpenError {
    fn into_public(self, space: SpaceAddress) -> LexicalOpenError {
        match self {
            Self::Mkdir { path, source } => LexicalOpenError::Mkdir {
                space,
                path,
                source,
            },
            Self::Create { path, source } => LexicalOpenError::Create {
                space,
                path,
                source,
            },
        }
    }
}

/// Schema for a space's memory-text index, whose `text` field holds the memory
/// text followed by its HyPE questions. The index's location names its space, so
/// no document carries one.
#[must_use]
pub fn memory_text_schema() -> Schema {
    let mut sb = Schema::builder();
    // MemoryId is u128 (16 bytes big-endian);
    // bytes field, INDEXED so the indexer worker can
    // delete_term by id on FORGET / re-Upsert, STORED so the
    // retriever surfaces it in `RankedItem.id`.
    sb.add_bytes_field("memory_id", INDEXED | STORED);
    // The field holds memory text followed by HyPE questions so BM25 uses one
    // length-normalisation population; tantivy exposes no per-field K1/B.
    sb.add_text_field("text", TEXT);
    sb.add_u64_field("kind", INDEXED);
    sb.add_u64_field("created_at", INDEXED | FAST);
    // Context (session/conversation) id — the read-path scope tag that
    // lets the front filter narrow a query to a single context before
    // any expensive stage runs. INDEXED for exact term filter, FAST
    // for selectivity-driven set ops.
    sb.add_u64_field("session", INDEXED | FAST);
    sb.build()
}

/// The lexical body indexed for one memory: its text, followed by the
/// HyPE questions the write generated for it. Both occupy the single
/// `text` field of [`memory_text_schema`] so BM25 length normalisation
/// treats them as one population; tantivy exposes no per-field `K1`/`B`.
#[must_use]
pub fn expanded_memory_body(text: &str, questions: &[String]) -> String {
    let questions = questions
        .iter()
        .map(|question| question.trim())
        .filter(|question| !question.is_empty());
    let mut body = text.to_owned();
    for question in questions {
        body.push('\n');
        body.push_str(question);
    }
    body
}

/// Schema for a space's statement-text index. The index's location names its
/// space, so no document carries one.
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
    sb.add_u64_field("predicate_id", INDEXED);
    sb.add_text_field("object_text", TEXT);
    sb.add_u64_field("kind", INDEXED);
    sb.add_u64_field("confidence_bucket", INDEXED | FAST);
    sb.add_u64_field("extracted_at", INDEXED | FAST);
    // Per-utterance session/conversation id for lexical filtering. A value of
    // 0 means the statement carries no session and is never admitted by a
    // filter naming a session.
    sb.add_u64_field("session", INDEXED | FAST);
    sb.build()
}

/// JSON payload written into the tantivy `IndexMeta::payload` field
/// by the indexer worker on first commit. The open path only reads it.
#[derive(Debug, Serialize, Deserialize)]
pub struct BrainSchemaPayload {
    pub indexed_form: String,
    /// Stemming language whose terms this index holds, from
    /// [`active_lexical_language`].
    /// An index built under one language answers queries stemmed by another
    /// with terms it never stored, so a mismatch on open → `NeedsRebuild`.
    pub lexical_language: String,
}

impl SpaceLexical {
    /// Open (or create) the space's two index directories.
    ///
    /// * If a directory is absent: create a fresh `Index` with the
    ///   bound schema. Payload stays empty until the first commit
    ///   by the indexer worker — status reports `NeedsRebuild`.
    /// * If a directory exists and opens cleanly: parse the
    ///   `meta.json` payload. Match → `Ready`. Mismatch / corrupt
    ///   → `NeedsRebuild`.
    /// * If `tantivy::Index::open_in_dir` fails: `NeedsRebuild` with
    ///   the `tantivy::TantivyError` message attached.
    pub fn open(
        dirs: &dyn LexicalDirs,
        space: SpaceAddress,
    ) -> Result<SpaceLexicalStartup, LexicalOpenError> {
        let memory_dir = dirs.dir(space, LexicalScope::MemoryText)?;
        let statement_dir = dirs.dir(space, LexicalScope::StatementText)?;
        let (memory_index, memory_status) = open_or_create(&memory_dir, memory_text_schema())
            .map_err(|error| error.into_public(space))?;
        let (statements_index, statements_status) =
            open_or_create(&statement_dir, statements_schema())
                .map_err(|error| error.into_public(space))?;

        // Both indexes' TEXT fields use the brain analyzer registered as `"default"`.
        memory_index
            .tokenizers()
            .register(BRAIN_TOKENIZER_NAME, build_analyzer());
        statements_index
            .tokenizers()
            .register(BRAIN_TOKENIZER_NAME, build_analyzer());

        let lexical = Arc::new(SpaceLexical {
            space,
            memory_text: IndexHandle::new(memory_index, LexicalScope::MemoryText, space),
            statements: IndexHandle::new(statements_index, LexicalScope::StatementText, space),
        });

        Ok(SpaceLexicalStartup {
            lexical,
            memory_status,
            statements_status,
        })
    }

    /// Open the space's two index directories for reading only.
    ///
    /// Creates, renames and removes nothing. A space whose index directories
    /// do not both hold an index has no lexical documents to read, so the
    /// answer is `None` and the caller answers an empty result. Only a write or
    /// a rebuild brings a space's index directories into existence.
    pub fn open_existing(
        dirs: &dyn LexicalDirs,
        space: SpaceAddress,
    ) -> Result<Option<SpaceLexicalStartup>, LexicalOpenError> {
        let memory_dir = dirs.dir(space, LexicalScope::MemoryText)?;
        let statement_dir = dirs.dir(space, LexicalScope::StatementText)?;
        let (Some((memory_index, memory_status)), Some((statements_index, statements_status))) = (
            open_present(&memory_dir, memory_text_schema()),
            open_present(&statement_dir, statements_schema()),
        ) else {
            return Ok(None);
        };
        memory_index
            .tokenizers()
            .register(BRAIN_TOKENIZER_NAME, build_analyzer());
        statements_index
            .tokenizers()
            .register(BRAIN_TOKENIZER_NAME, build_analyzer());
        Ok(Some(SpaceLexicalStartup {
            lexical: Arc::new(SpaceLexical {
                space,
                memory_text: IndexHandle::new(memory_index, LexicalScope::MemoryText, space),
                statements: IndexHandle::new(statements_index, LexicalScope::StatementText, space),
            }),
            memory_status,
            statements_status,
        }))
    }
}

/// Open the index held in `dir` without creating anything. `None` when the
/// directory holds no index. An index that is present and will not open
/// answers reads from an empty in-memory placeholder and reports
/// `NeedsRebuild`, as [`open_or_create`] does.
fn open_present(dir: &Path, schema: Schema) -> Option<(Index, IndexStatus)> {
    if !dir.join("meta.json").is_file() {
        return None;
    }
    Some(match Index::open_in_dir(dir) {
        Ok(index) => {
            let status = inspect_payload(&index);
            (index, status)
        }
        Err(err) => (
            Index::create_in_ram(schema),
            IndexStatus::NeedsRebuild {
                reason: RebuildReason::OpenFailed(err.to_string()),
            },
        ),
    })
}

/// Returns `(Index, IndexStatus)`. The `Index` value is always returned
/// (created fresh on `OpenFailed` so the rebuild worker can rebuild into
/// the live dir without re-creating it); the status drives whether reads
/// are allowed.
fn open_or_create(dir: &Path, schema: Schema) -> Result<(Index, IndexStatus), OpenError> {
    // Crash recovery: the rebuild worker swaps a freshly-built index over
    // the live directory with two non-atomic renames (live→`.old`, then
    // `.rebuild`→live). A crash between them leaves the live directory
    // absent while a complete replacement sits in `.rebuild` (or the prior
    // data in `.old`). Reconcile *before* the create-or-open decision below,
    // otherwise this open would mistake the missing live dir for a fresh
    // shard and create an empty index — silently discarding the completed
    // rebuild (invariant #7). This is a no-op unless a leftover swap dir is
    // present.
    recover_interrupted_swap(dir).map_err(|source| OpenError::Mkdir {
        path: dir.to_path_buf(),
        source,
    })?;

    fs::create_dir_all(dir).map_err(|source| OpenError::Mkdir {
        path: dir.to_path_buf(),
        source,
    })?;

    // A bare mkdir leaves the directory
    // empty, and an empty directory has no index to open. `meta.json` decides
    // only whether tantivy can open this directory; whether the index inside
    // it was ever committed against is the payload stamp's answer, in
    // `inspect_payload` below.
    let needs_create = !dir.join("meta.json").exists();

    if needs_create {
        let index = create_fresh(dir, schema)?;
        return Ok((
            index,
            IndexStatus::NeedsRebuild {
                reason: RebuildReason::FreshDirectory,
            },
        ));
    }

    match Index::open_in_dir(dir) {
        Ok(index) => {
            let status = inspect_payload(&index);
            Ok((index, status))
        }
        Err(err) => {
            // Existing directory is unopenable (DataCorruption,
            // missing segments, schema deserialise failure …).
            // Return an empty RAM-backed placeholder index that
            // satisfies the type contract: reads against it are not
            // refused, they match nothing, and the corrupt directory
            // is left untouched on disk. `NeedsRebuild` is reported
            // to the caller, which must act on it; the rebuild worker
            // rebuilds into `<live>.rebuild/` and atomic-swaps over
            // the corrupt directory.
            let placeholder = Index::create_in_ram(schema);
            Ok((
                placeholder,
                IndexStatus::NeedsRebuild {
                    reason: RebuildReason::OpenFailed(err.to_string()),
                },
            ))
        }
    }
}

/// Complete or roll back an interrupted rebuild swap for a single
/// index directory.
///
/// The rebuild worker replaces `live` with two non-atomic renames:
/// `live`→`<live>.old`, then `<live>.rebuild`→`live`, then it removes
/// `<live>.old`. A crash anywhere in that sequence can leave the `live`
/// directory missing (or present-but-empty) with the real data stranded
/// in a sibling. This resolves that state deterministically to the
/// newest *complete* index:
///
/// - If `live` is not a completed index and `<live>.rebuild` is complete,
///   promote `.rebuild` → `live` (the swap had reached the point where the
///   new index was fully committed).
/// - Else if `live` is not complete and `<live>.old` is complete, restore
///   `.old` → `live` (the swap failed before the new index committed).
/// - Any leftover `.rebuild` / `.old` directories are removed afterward.
///
/// "Complete" means the directory opens as a tantivy index *and* carries a
/// stamped indexed-form payload — an in-progress rebuild has a
/// `meta.json` (tantivy writes one at creation) but no payload until its
/// final commit, so a half-built rebuild is never mistaken for a finished
/// one. A no-op when neither sibling exists.
fn recover_interrupted_swap(live: &Path) -> std::io::Result<()> {
    let rebuild = path_with_suffix(live, REBUILD_SUFFIX);
    let old = path_with_suffix(live, OLD_SUFFIX);

    // Nothing to reconcile unless a swap sibling is lying around.
    if !rebuild.exists() && !old.exists() {
        return Ok(());
    }

    if !is_completed_index(live) {
        if is_completed_index(&rebuild) {
            promote_swap_dir(&rebuild, live)?;
        } else if is_completed_index(&old) {
            promote_swap_dir(&old, live)?;
        }
    }

    // Clean up whatever remains so a later run starts from a clean slate.
    if rebuild.exists() {
        fs::remove_dir_all(&rebuild)?;
    }
    if old.exists() {
        fs::remove_dir_all(&old)?;
    }
    Ok(())
}

/// Move `src` onto `live`, replacing any incomplete `live` directory.
fn promote_swap_dir(src: &Path, live: &Path) -> std::io::Result<()> {
    if live.exists() {
        fs::remove_dir_all(live)?;
    }
    fs::rename(src, live)
}

/// Append `suffix` to a path's final component (e.g. `foo` → `foo.rebuild`).
fn path_with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut buf = p.as_os_str().to_owned();
    buf.push(suffix);
    PathBuf::from(buf)
}

/// True iff `dir` is a fully-committed brain index: it opens as a tantivy
/// index and its `meta.json` carries a payload this build can query.
/// A freshly-created-but-never-committed index (no payload) reads as
/// incomplete, which is exactly what keeps a half-built `.rebuild` from
/// being promoted over live data.
fn is_completed_index(dir: &Path) -> bool {
    if !dir.join("meta.json").exists() {
        return false;
    }
    let Ok(index) = Index::open_in_dir(dir) else {
        return false;
    };
    let Ok(meta) = index.load_metas() else {
        return false;
    };
    let Some(raw) = meta.payload.as_ref() else {
        return false;
    };
    matches!(
        serde_json::from_str::<BrainSchemaPayload>(raw),
        Ok(payload)
            if payload.indexed_form == indexed_form_fingerprint()
                && payload.lexical_language == tokenizer::active_lexical_language()
    )
}

/// Inspect a freshly opened `Index`'s metadata payload for the indexed form
/// this build queries: the indexed-form fingerprint and the stemming language. `Ready`
/// requires a stamped payload whose fingerprint and language both match. An index
/// carrying no payload has never been committed against, which is
/// [`RebuildReason::FreshDirectory`] however many times it is re-opened: the
/// stamp is the only thing that distinguishes a space whose rows are
/// indexed and empty from one whose rows were never indexed, and only a
/// rebuild writes it.
fn inspect_payload(index: &Index) -> IndexStatus {
    let meta = match index.load_metas() {
        Ok(m) => m,
        Err(err) => {
            return IndexStatus::NeedsRebuild {
                reason: RebuildReason::OpenFailed(err.to_string()),
            };
        }
    };

    let Some(raw) = meta.payload.as_ref() else {
        // Created and never committed against. Reads are not refused — they
        // match nothing — but the space's rows are not in this index and
        // nothing but a rebuild can put them there.
        return IndexStatus::NeedsRebuild {
            reason: RebuildReason::FreshDirectory,
        };
    };

    let parsed: Result<BrainSchemaPayload, _> = serde_json::from_str(raw);
    match parsed {
        Ok(payload) if payload.lexical_language != tokenizer::active_lexical_language() => {
            IndexStatus::NeedsRebuild {
                reason: RebuildReason::LexicalLanguageMismatch {
                    found: payload.lexical_language,
                    expected: tokenizer::active_lexical_language(),
                },
            }
        }
        Ok(payload) if payload.indexed_form != indexed_form_fingerprint() => {
            IndexStatus::NeedsRebuild {
                reason: RebuildReason::IndexedFormMismatch {
                    found: payload.indexed_form,
                    expected: indexed_form_fingerprint(),
                },
            }
        }
        Ok(_) => IndexStatus::Ready,
        Err(err) => IndexStatus::NeedsRebuild {
            reason: RebuildReason::PayloadCorrupt(err.to_string()),
        },
    }
}

fn create_fresh(dir: &Path, schema: Schema) -> Result<Index, OpenError> {
    Index::create_in_dir(dir, schema).map_err(|source| OpenError::Create {
        path: dir.to_path_buf(),
        source,
    })
}

/// How many lexical writers this shard holds open at once, across every
/// space and both scopes.
///
/// A writer's heap will not go below
/// [`brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES`], so this count times the
/// heap in force is the whole lexical writer footprint of the shard, whatever
/// its space count.
pub const DEFAULT_WRITER_PERMITS: usize = 4;

/// A shared, non-blocking checkout pool for lexical writers. A tantivy
/// writer's heap has a hard floor
/// ([`brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES`]), so writers are
/// borrowed: the whole lexical writer heap is `total()` floors regardless of
/// space count, idle spaces hold no writer, and a single-space deployment pays
/// one or two floors rather than `total()`.
#[derive(Clone, Debug)]
pub struct WriterPermits {
    total: usize,
    available: Arc<AtomicUsize>,
    release_requested: Arc<AtomicBool>,
}

impl WriterPermits {
    #[must_use]
    pub fn new(total: usize) -> Self {
        let total = total.max(1);
        Self {
            total,
            available: Arc::new(AtomicUsize::new(total)),
            release_requested: Arc::new(AtomicBool::new(false)),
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
        self.available.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn try_acquire(&self) -> Option<WriterPermit> {
        let mut current = self.available.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return None;
            }
            match self.available.compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(WriterPermit {
                        available: Arc::clone(&self.available),
                    })
                }
                Err(next) => current = next,
            }
        }
    }
}

/// A borrowed lexical writer slot. Callers defer a batch when no slot is
/// available; acquiring never blocks and never creates capacity.
#[must_use]
pub struct WriterPermit {
    available: Arc<AtomicUsize>,
}

impl std::fmt::Debug for WriterPermit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WriterPermit")
    }
}

impl Drop for WriterPermit {
    fn drop(&mut self) {
        self.available.fetch_add(1, Ordering::Release);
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

    /// The space's indexes, opened on first touch.
    ///
    /// A cached hit takes a read guard and touches one atomic, so a read in
    /// one space is never serialised behind a read in another.
    pub fn get(&self, space: SpaceAddress) -> Result<Arc<SpaceLexical>, LexicalOpenError> {
        {
            let resident = self
                .resident
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = resident.open.get(&space) {
                let lexical = Arc::clone(&entry.lexical);
                entry.last_used.store(self.tick(), Ordering::Relaxed);
                return Ok(lexical);
            }
        }

        let startup = SpaceLexical::open(self.dirs.as_ref(), space)?;
        self.record_status(space, LexicalScope::MemoryText, &startup.memory_status);
        self.record_status(
            space,
            LexicalScope::StatementText,
            &startup.statements_status,
        );
        let lexical = startup.lexical;
        self.insert(Arc::clone(&lexical));
        Ok(lexical)
    }

    /// The space's indexes for a read: the resident entry, or the indexes
    /// already on disk. Creates nothing. `None` when the space has no index
    /// directories, which a reader answers as no lexical documents.
    pub fn get_existing(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<Arc<SpaceLexical>>, LexicalOpenError> {
        {
            let resident = self
                .resident
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = resident.open.get(&space) {
                let lexical = Arc::clone(&entry.lexical);
                entry.last_used.store(self.tick(), Ordering::Relaxed);
                return Ok(Some(lexical));
            }
        }

        let Some(startup) = SpaceLexical::open_existing(self.dirs.as_ref(), space)? else {
            return Ok(None);
        };
        self.record_status(space, LexicalScope::MemoryText, &startup.memory_status);
        self.record_status(
            space,
            LexicalScope::StatementText,
            &startup.statements_status,
        );
        let lexical = startup.lexical;
        self.insert(Arc::clone(&lexical));
        Ok(Some(lexical))
    }

    pub fn open_with_status(
        &self,
        space: SpaceAddress,
    ) -> Result<SpaceLexicalStartup, LexicalOpenError> {
        let startup = SpaceLexical::open(self.dirs.as_ref(), space)?;
        self.record_status(space, LexicalScope::MemoryText, &startup.memory_status);
        self.record_status(
            space,
            LexicalScope::StatementText,
            &startup.statements_status,
        );
        self.replace(Arc::clone(&startup.lexical));
        Ok(startup)
    }

    pub fn replace(&self, lexical: Arc<SpaceLexical>) {
        self.insert(lexical);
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

    fn insert(&self, lexical: Arc<SpaceLexical>) {
        let mut resident = self
            .resident
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let space = lexical.space;
        let last_used = self.tick();
        resident.open.insert(
            space,
            Entry {
                lexical,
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
    /// first open of a space and is stamped complete by the indexer's first
    /// commit; it is logged at DEBUG because a new space is not a fault. An
    /// indexed-form or stemming-language mismatch is fixed for the life of the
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

/// Serialise the payload for writers to stamp on first commit: the indexed-form
/// fingerprint and the stemming language the terms were produced under. Exposed
/// here so the writer side doesn't re-define the JSON shape.
#[must_use]
pub fn schema_payload_json() -> String {
    serde_json::to_string(&BrainSchemaPayload {
        indexed_form: indexed_form_fingerprint().to_string(),
        lexical_language: tokenizer::active_lexical_language().to_string(),
    })
    .expect("invariant: BrainSchemaPayload always serialises")
}

#[cfg(test)]
mod tests;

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

    #[test]
    fn an_empty_lexical_index_floor() {
        let dir = tempfile::tempdir().unwrap();
        let stmts = dir.path().join("statements");
        std::fs::create_dir_all(&stmts).unwrap();
        let idx = create_fresh(&stmts, statements_schema()).expect("create");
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
