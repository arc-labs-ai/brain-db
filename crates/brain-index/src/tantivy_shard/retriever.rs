//! LexicalRetriever — the read side of the tantivy pipeline.
//!
//! Consumers (retrieval query, RECALL paths) hold an
//! `Arc<dyn LexicalRetriever>` and call [`LexicalRetriever::retrieve`].
//! Per-shard wiring is the server's responsibility (see
//! `brain-server::shard::spawn`).

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::ops::{Bound, RangeInclusive};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use brain_core::StatementKind;
use brain_core::{EntityId, MemoryId, MemoryKind, RelationId, SpaceId, StatementId};
use tantivy::collector::TopDocs;
use tantivy::directory::{Directory, WatchCallback, WatchHandle};
use tantivy::query::{
    BooleanQuery, BoostQuery, ConstScoreQuery, EmptyQuery, Occur, PhraseQuery, Query, QueryParser,
    RangeQuery, TermQuery,
};
use tantivy::schema::document::CompactDocValue;
use tantivy::schema::{Field, IndexRecordOption, Schema, Value};
use tantivy::tokenizer::{TokenStream, Tokenizer};
use tantivy::{
    DocAddress, DocSet, IndexReader, ReloadPolicy, Searcher, TantivyDocument, Term, TERMINATED,
};
use thiserror::Error;

use super::tail::{statement_query_searcher, StatementSearch};
use super::{
    BrainTokenizer, IndexHandle, LexicalFrontier, LexicalIndexes, LexicalOpenError, LexicalScope,
    SpaceAddress, SpaceLexical, StatementTail,
};
use crate::LexicalGenerationIdentity;

// ---------------------------------------------------------------------------
// Trait + value types.
// ---------------------------------------------------------------------------

/// The lexical-retrieval trait. Object-safe; consumers hold an
/// `Arc<dyn LexicalRetriever>`. The namespace is the caller's authenticated
/// namespace, never anything read out of the query, and `spaces` are the
/// spaces of that namespace the read covers. Each space's documents are in its
/// own index, so the probe opens exactly those indexes and no other space's
/// postings are on its path. An empty `spaces` reads nothing.
///
/// The result is the best `top_k` across the named spaces, ordered by BM25
/// score; equal scores keep the order the spaces were named in, so the
/// caller's most specific space wins a tie.
pub trait LexicalRetriever: Send + Sync {
    fn retrieve(
        &self,
        namespace: brain_core::NamespaceId,
        spaces: &[SpaceId],
        query: &LexicalQuery,
        scope: LexicalScope,
        config: &LexicalRetrieverConfig,
    ) -> Result<Vec<RankedItem>, LexicalError>;

    /// Search an exact space and return any coverage authenticated by that searcher.
    fn retrieve_memory(
        &self,
        space: SpaceAddress,
        _identity: LexicalGenerationIdentity,
        query: &LexicalQuery,
        config: &LexicalRetrieverConfig,
    ) -> Result<MemoryLexicalResult, LexicalError> {
        let hits = self.retrieve(
            space.namespace(),
            &[space.space()],
            query,
            LexicalScope::MemoryText,
            config,
        )?;
        Ok(MemoryLexicalResult {
            hits,
            frontier: None,
        })
    }

    /// Highest admitted memory coverage still resident for this physical generation.
    fn previous_memory_frontier(
        &self,
        _identity: LexicalGenerationIdentity,
    ) -> Option<LexicalFrontier> {
        None
    }

    /// Record coverage accepted by the pinned-record merge. A false result requires native fallback.
    #[must_use]
    fn admit_memory_frontier(&self, _space: SpaceAddress, _frontier: LexicalFrontier) -> bool {
        true
    }

    /// Search facts in one statement generation. A tail projected from that generation's
    /// pending subjects before this call answers for the corpus after publication. Each
    /// subject is supplied by exactly one side, including removals from the published side.
    fn retrieve_facts(
        &self,
        space: SpaceAddress,
        _identity: LexicalGenerationIdentity,
        query: &LexicalQuery,
        tail: &StatementTail,
        config: &LexicalRetrieverConfig,
    ) -> Result<Vec<RankedItem>, LexicalError> {
        if !tail.is_empty() {
            return Err(LexicalError::Internal(
                "this retriever does not support a statement tail".into(),
            ));
        }
        self.retrieve(
            space.namespace(),
            &[space.space()],
            query,
            LexicalScope::StatementText,
            config,
        )
    }

    fn withdraw_generation(&self, _space: SpaceAddress, _identity: LexicalGenerationIdentity) {}

    fn inspect_source(
        &self,
        _space: SpaceAddress,
        _identity: LexicalGenerationIdentity,
        _id: MemoryId,
        _scope: LexicalScope,
    ) -> Result<Option<LexicalSourceView>, LexicalError> {
        Ok(None)
    }

    /// Search derived documents in one statement generation with a kind filter.
    /// A tail projected from that generation's pending subjects before this call answers
    /// for the corpus after publication. Every source's documents are supplied by
    /// exactly one side, including sources whose documents were all removed.
    fn retrieve_derived_statements(
        &self,
        _space: SpaceAddress,
        _identity: LexicalGenerationIdentity,
        _query: &LexicalQuery,
        _kinds: &[LexicalDocumentKind],
        tail: &StatementTail,
        _config: &LexicalRetrieverConfig,
    ) -> Result<Vec<DerivedLexicalHit>, LexicalError> {
        if !tail.is_empty() {
            return Err(LexicalError::Internal(
                "this retriever does not support a statement tail".into(),
            ));
        }
        Ok(Vec::new())
    }

    /// For each analyzed index term, the number of distinct memories whose
    /// facts (subject, predicate label, object) or derived documents
    /// (answered questions, occurrences, relationships) in one admitted
    /// statement generation hold it, counted up to `cap`. A generation with
    /// no statement index holds no term.
    fn derived_term_holders(
        &self,
        _space: SpaceAddress,
        _identity: LexicalGenerationIdentity,
        terms: &[String],
        _cap: NonZeroU64,
    ) -> Result<Vec<u64>, LexicalError> {
        Ok(vec![0; terms.len()])
    }
}

#[derive(Debug, Clone, Default)]
pub struct LexicalQuery {
    /// Pass unstemmed surface terms from `tokenizer::lexical_query_terms`.
    /// The field analyzer stems each term. Terms are combined with OR,
    /// and BM25 ranks by overall match.
    /// Every scope treats each term as literal text. Operators such as
    /// `AND` and patterns such as `>5` or `/usr/` carry no query syntax.
    pub terms: Vec<String>,
    /// Original cue for exact speaker-name matching in the memory scope.
    pub speaker_cue: Option<String>,
    /// Each clause is an exact-adjacency phrase; AND-ed against
    /// the `terms` set.
    pub phrase_clauses: Vec<Vec<String>>,
    /// Inferred content in cue order. Matches and adjacent terms add graded evidence.
    pub content_terms: Vec<String>,
    pub filters: LexicalFilters,
}

#[derive(Debug, Clone, Default)]
pub struct LexicalFilters {
    pub memory_kind: Option<MemoryKind>,
    pub statement_kind: Option<StatementKind>,
    pub predicate_id: Option<u32>,
    pub confidence_bucket: Option<RangeInclusive<u8>>,
    /// Inclusive Unix-millisecond buckets over the memory's ingestion stamp.
    pub created_at_ms: Option<RangeInclusive<u64>>,
    pub extracted_at_ms: Option<RangeInclusive<u64>>,
    /// An explicit normalized speaker name in memory text.
    pub speaker: Option<String>,
    pub record_time_ns: Option<RangeInclusive<u64>>,
    pub event_time_ns: Option<RangeInclusive<u64>>,
    /// Every supplied canonical entity must occur in the memory's indexed bindings.
    pub entity_ids: Vec<EntityId>,
    /// Front-gate scope tag for memory and statement text. When non-empty,
    /// the boolean query adds a MUST clause matching any session in the list
    /// — BM25 ranks within that universe only.
    pub session_ids: Vec<u64>,
}

#[derive(Debug, Clone, Copy)]
pub struct LexicalRetrieverConfig {
    pub top_k: usize,
    pub bm25_k1: f32,
    pub bm25_b: f32,
    pub min_score: Option<f32>,
}

impl Default for LexicalRetrieverConfig {
    fn default() -> Self {
        Self {
            top_k: 64,
            bm25_k1: 1.2,
            bm25_b: 0.75,
            min_score: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RankedItem {
    pub id: RankedItemId,
    pub rank: u32,
    pub score: f32,
    pub snippet: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct LexicalSourceView {
    pub present: bool,
    pub frontier: Option<LexicalFrontier>,
}

/// One memory shortlist and the coverage of the searcher that produced it.
#[derive(Debug)]
pub struct MemoryLexicalResult {
    hits: Vec<RankedItem>,
    frontier: Option<LexicalFrontier>,
}

impl MemoryLexicalResult {
    #[must_use]
    pub fn into_parts(self) -> (Vec<RankedItem>, Option<LexicalFrontier>) {
        (self.hits, self.frontier)
    }
}

const FACT_DOCUMENT_KIND: u64 = 0;

/// The derived statement index's document kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LexicalDocumentKind {
    Occurrence = 1,
    Relationship = 2,
    GeneratedQuestion = 3,
}

impl LexicalDocumentKind {
    /// Every kind of derived document; a document holding derived text is of
    /// exactly one of them.
    pub const ALL: [Self; 3] = [
        Self::Occurrence,
        Self::Relationship,
        Self::GeneratedQuestion,
    ];
}

#[derive(Clone, Copy, Debug)]
pub struct DerivedLexicalHit {
    source: MemoryId,
    id: StatementId,
    kind: LexicalDocumentKind,
    rank: u32,
    score: f32,
}

impl DerivedLexicalHit {
    #[must_use]
    pub fn into_parts(self) -> (MemoryId, StatementId, LexicalDocumentKind, u32, f32) {
        (self.source, self.id, self.kind, self.rank, self.score)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RankedItemId {
    Memory(MemoryId),
    Statement(StatementId),
    /// Graph retrieval emits entities.
    Entity(EntityId),
    /// Graph retrieval emits relations.
    Relation(RelationId),
}

#[derive(Debug, Error)]
pub enum LexicalError {
    #[error("query parse failed: {0}")]
    QueryParseFailed(String),
    /// Never constructed: the timeout is soft, so this retriever runs the
    /// tantivy query to completion rather than discard the hits it has.
    #[error("query timed out after {0} ms")]
    Timeout(u32),
    #[error("internal: {0}")]
    Internal(String),
    /// The space's generation was withdrawn from readers on every attempt to
    /// open it for this read. Nothing was read; the same read may be retried.
    #[error("lexical index for space `{space}` was withdrawn on each of {attempts} opens")]
    Withdrawn { space: SpaceAddress, attempts: u32 },
}

// ---------------------------------------------------------------------------
// TantivyLexicalRetriever — production impl.
// ---------------------------------------------------------------------------

/// One space's open indexes and the readers held over them.
struct SpaceReaders {
    lexical: Arc<SpaceLexical>,
    memory_reader: Arc<MemoryReader>,
    _memory_watch: WatchHandle,
    statements_reader: IndexReader,
    /// The `IndexHandle::commit_generation` each cached reader was last
    /// `reload()`ed at. `u64::MAX` is the "never reloaded" sentinel — no real
    /// generation reaches it, so the first query on this bundle always
    /// reloads. Bumped only forward, matching the writer's monotonic counter.
    statements_reloaded_gen: AtomicU64,
    last_used: AtomicU64,
}

struct MemoryReader {
    handle: IndexHandle,
    reader: IndexReader,
    view: Mutex<Option<MemorySearcher>>,
}

struct MemorySearcher {
    reload_generation: u64,
    searcher: Searcher,
    frontier: Option<LexicalFrontier>,
}

impl SpaceReaders {
    fn build(lexical: Arc<SpaceLexical>, last_used: u64) -> Result<Self, LexicalError> {
        let reader = lexical
            .memory_text
            .index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .map_err(|e| LexicalError::Internal(format!("memory reader: {e}")))?;
        let memory_reader = Arc::new(MemoryReader {
            handle: lexical.memory_text.clone(),
            reader,
            view: Mutex::new(None),
        });
        let watched = Arc::downgrade(&memory_reader);
        let memory_watch = lexical
            .memory_text
            .index
            .directory()
            .watch(WatchCallback::new(move || {
                if let Some(reader) = watched.upgrade() {
                    reader.release_old_segments();
                }
            }))
            .map_err(|error| LexicalError::Internal(format!("memory reader watch: {error}")))?;
        let statements_reader = lexical
            .statements
            .index
            .reader()
            .map_err(|e| LexicalError::Internal(format!("statements reader: {e}")))?;
        Ok(Self {
            lexical,
            memory_reader,
            _memory_watch: memory_watch,
            statements_reader,
            statements_reloaded_gen: AtomicU64::new(u64::MAX),
            last_used: AtomicU64::new(last_used),
        })
    }

    fn statements_searcher(&self) -> Result<Searcher, LexicalError> {
        let current = self.lexical.statements.commit_generation();
        if self.statements_reloaded_gen.load(Ordering::Acquire) != current {
            self.statements_reader.reload().map_err(|error| {
                LexicalError::Internal(format!("statement reader reload: {error}"))
            })?;
            self.statements_reloaded_gen
                .store(current, Ordering::Release);
        }
        Ok(self.statements_reader.searcher())
    }
}

impl MemoryReader {
    /// A searcher covers at least the commit generation observed by the read.
    /// Retries yield only for an active or newly published commit. Commit
    /// progress is independent of the reader's view lock.
    fn searcher(&self) -> Result<(Searcher, Option<LexicalFrontier>), LexicalError> {
        let mut view = self
            .view
            .lock()
            .map_err(|_| LexicalError::Internal("memory reader state unavailable".into()))?;
        loop {
            let current = self.handle.commit_generation();
            if let Some(view) = view
                .as_ref()
                .filter(|view| view.reload_generation == current)
            {
                return Ok((view.searcher.clone(), view.frontier));
            }
            if self.handle.commit_in_flight() {
                std::thread::yield_now();
                continue;
            }
            if let Some((searcher, frontier)) = self
                .handle
                .reload_covered_searcher(&self.reader)
                .map_err(|error| LexicalError::Internal(format!("memory reader reload: {error}")))?
            {
                *view = Some(MemorySearcher {
                    reload_generation: current,
                    searcher: searcher.clone(),
                    frontier,
                });
                return Ok((searcher, frontier));
            }
            if !self.handle.commit_in_flight() && self.handle.commit_generation() == current {
                return Err(LexicalError::Internal(
                    "memory commit changed during reload".into(),
                ));
            }
            std::thread::yield_now();
        }
    }

    /// A commit or merge releases cached deleted segments even without a search request.
    fn release_old_segments(&self) {
        if let Ok(mut view) = self.view.lock() {
            *view = None;
            if let Err(error) = self.reader.reload() {
                tracing::warn!(%error, "memory lexical reader reload failed");
            }
        }
    }
}

/// How many times one read opens a space's index when each open is refused
/// because that generation was withdrawn while it opened. A withdrawal
/// completes before the refused open returns, so a reopen succeeds unless the
/// same generation is withdrawn again; the bound keeps a read that races
/// repeated withdrawals to a few synchronous opens.
const WITHDRAWN_OPEN_ATTEMPTS: u32 = 3;

/// Production `LexicalRetriever` implementation. Each space's readers are its
/// own; rebuilding one space replaces only that space's bundle. A cached reader
/// reloads only when that space's own commit generation has advanced,
/// preserving read-your-commits (invariant #7). Cached readers are bounded by
/// the registry's resident cap.
pub struct TantivyLexicalRetriever {
    indexes: Arc<LexicalIndexes>,
    readers: RwLock<HashMap<SpaceAddress, Arc<SpaceReaders>>>,
    /// Admitted coverage survives reader replacement within the resident frontier cap.
    admitted_frontiers: RwLock<HashMap<LexicalGenerationIdentity, AdmittedFrontier>>,
    clock: AtomicU64,
}

struct AdmittedFrontier {
    frontier: LexicalFrontier,
    last_used: AtomicU64,
}

impl TantivyLexicalRetriever {
    #[must_use]
    pub fn new(indexes: Arc<LexicalIndexes>) -> Self {
        Self {
            indexes,
            readers: RwLock::new(HashMap::new()),
            admitted_frontiers: RwLock::new(HashMap::new()),
            clock: AtomicU64::new(0),
        }
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// The space's readers, or `None` when the space has no lexical index on
    /// disk. A read never creates a space's index directories. An open refused
    /// because its own generation was withdrawn meanwhile is reopened, at most
    /// [`WITHDRAWN_OPEN_ATTEMPTS`] times in all, and then answers
    /// [`LexicalError::Withdrawn`].
    fn readers_for(
        &self,
        space: SpaceAddress,
        expected: Option<LexicalGenerationIdentity>,
    ) -> Result<Option<Arc<SpaceReaders>>, LexicalError> {
        let mut attempts = 1;
        let opened = loop {
            let opened = match expected {
                Some(identity) => self.indexes.get_existing_generation(space, identity),
                None => self.indexes.get_existing(space),
            };
            match opened {
                Err(LexicalOpenError::Withdrawn { .. }) if attempts < WITHDRAWN_OPEN_ATTEMPTS => {
                    attempts += 1;
                }
                Err(LexicalOpenError::Withdrawn { space }) => {
                    return Err(LexicalError::Withdrawn { space, attempts });
                }
                opened => break opened,
            }
        };
        let Some(lexical) = opened.map_err(|error| LexicalError::Internal(error.to_string()))?
        else {
            return Ok(None);
        };
        {
            let readers = self
                .readers
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = readers.get(&space) {
                if Arc::ptr_eq(&entry.lexical, &lexical) {
                    entry.last_used.store(self.tick(), Ordering::Relaxed);
                    return Ok(Some(Arc::clone(entry)));
                }
            }
        }
        let fresh = Arc::new(SpaceReaders::build(lexical, self.tick())?);
        let mut readers = self
            .readers
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.indexes.owns(&fresh.lexical) {
            return Ok(None);
        }
        readers.insert(space, Arc::clone(&fresh));
        while readers.len() > self.indexes.resident_cap() {
            let evict = readers
                .iter()
                .min_by_key(|(_, entry)| entry.last_used.load(Ordering::Relaxed))
                .map(|(space, _)| *space)
                .expect("readers is non-empty while over its cap");
            readers.remove(&evict);
        }
        Ok(Some(fresh))
    }
}

impl TantivyLexicalRetriever {
    fn statement_searcher_for(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
    ) -> Result<Option<Searcher>, LexicalError> {
        self.readers_for(space, Some(identity))?
            .filter(|readers| readers.lexical.statements.identity() == identity)
            .map(|readers| readers.statements_searcher())
            .transpose()
    }

    /// Probe one space's index, returning `(score, id)` pairs best-first.
    fn search_space(
        &self,
        space: SpaceAddress,
        expected: Option<LexicalGenerationIdentity>,
        query: &LexicalQuery,
        scope: LexicalScope,
        config: &LexicalRetrieverConfig,
    ) -> Result<SpaceSearch, LexicalError> {
        let Some(readers) = self.readers_for(space, expected)? else {
            return Ok(SpaceSearch::default());
        };
        let (searcher, frontier) = match scope {
            LexicalScope::MemoryText => readers.memory_reader.searcher()?,
            LexicalScope::StatementText => {
                if expected
                    .is_some_and(|identity| readers.lexical.statements.identity() != identity)
                {
                    return Ok(SpaceSearch::default());
                }
                (readers.statements_searcher()?, None)
            }
        };
        let query = build_query(query, &searcher, scope)?;

        Ok(SpaceSearch {
            hits: search_projected(&searcher, query.as_ref(), scope, config)?,
            frontier,
        })
    }
}

#[derive(Default)]
struct SpaceSearch {
    hits: Vec<(f32, RankedItemId)>,
    frontier: Option<LexicalFrontier>,
}

impl LexicalRetriever for TantivyLexicalRetriever {
    fn retrieve(
        &self,
        namespace: brain_core::NamespaceId,
        spaces: &[SpaceId],
        query: &LexicalQuery,
        scope: LexicalScope,
        config: &LexicalRetrieverConfig,
    ) -> Result<Vec<RankedItem>, LexicalError> {
        validate_filters_for_scope(&query.filters, scope)?;

        let top_k = config.top_k.max(1);
        let mut merged: Vec<(f32, usize, RankedItemId)> = Vec::new();
        let mut probed = std::collections::HashSet::with_capacity(spaces.len());
        for (order, space) in spaces.iter().enumerate() {
            if !probed.insert(*space) {
                continue;
            }
            let hits = self.search_space(
                SpaceAddress::new(namespace, *space),
                None,
                query,
                scope,
                config,
            )?;
            merged.extend(hits.hits.into_iter().map(|(score, id)| (score, order, id)));
        }
        merged.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        merged.truncate(top_k);
        Ok(merged
            .into_iter()
            .zip(1u32..)
            .map(|((score, _, id), rank)| RankedItem {
                id,
                rank,
                score,
                snippet: None,
            })
            .collect())
    }

    fn retrieve_memory(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        query: &LexicalQuery,
        config: &LexicalRetrieverConfig,
    ) -> Result<MemoryLexicalResult, LexicalError> {
        validate_filters_for_scope(&query.filters, LexicalScope::MemoryText)?;
        let SpaceSearch { hits, frontier } = self.search_space(
            space,
            Some(identity),
            query,
            LexicalScope::MemoryText,
            config,
        )?;
        let hits = hits
            .into_iter()
            .zip(1u32..)
            .map(|((score, id), rank)| RankedItem {
                id,
                rank,
                score,
                snippet: None,
            })
            .collect();
        Ok(MemoryLexicalResult { hits, frontier })
    }

    fn previous_memory_frontier(
        &self,
        identity: LexicalGenerationIdentity,
    ) -> Option<LexicalFrontier> {
        let admitted = self
            .admitted_frontiers
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = admitted.get(&identity)?;
        entry.last_used.fetch_max(self.tick(), Ordering::Relaxed);
        Some(entry.frontier)
    }

    fn admit_memory_frontier(&self, space: SpaceAddress, frontier: LexicalFrontier) -> bool {
        let mut admitted = self
            .admitted_frontiers
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.indexes.contains_generation(space, frontier.identity()) {
            return false;
        }
        let entry = admitted
            .entry(frontier.identity())
            .or_insert_with(|| AdmittedFrontier {
                frontier,
                last_used: AtomicU64::new(0),
            });
        entry.last_used.store(self.tick(), Ordering::Relaxed);
        if frontier.through_lsn() < entry.frontier.through_lsn() {
            return false;
        }
        entry.frontier = frontier;
        if admitted.len() > self.indexes.resident_cap() {
            let evict = admitted
                .iter()
                .min_by_key(|(_, entry)| entry.last_used.load(Ordering::Relaxed))
                .map(|(identity, _)| *identity)
                .expect("frontier cache is non-empty while over its cap");
            admitted.remove(&evict);
        }
        true
    }

    fn retrieve_facts(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        query: &LexicalQuery,
        tail: &StatementTail,
        config: &LexicalRetrieverConfig,
    ) -> Result<Vec<RankedItem>, LexicalError> {
        validate_tail_identity(tail, identity)?;
        let scope = LexicalScope::StatementText;
        validate_filters_for_scope(&query.filters, scope)?;
        let hits = if tail.is_empty() {
            self.search_space(space, Some(identity), query, scope, config)?
                .hits
        } else {
            if config.top_k == 0 {
                return Ok(Vec::new());
            }
            let live = self.statement_searcher_for(space, identity)?;
            let Some(searcher) =
                statement_query_searcher(live.as_ref(), tail).map_err(tail_search_error)?
            else {
                return Ok(Vec::new());
            };
            let query = build_query(query, searcher, scope)?;
            if let Some(live) = live.as_ref() {
                let search = StatementSearch::new(live, tail).map_err(tail_search_error)?;
                let schema = searcher.schema();
                let hits = search
                    .search(query, field(schema, "statement_id")?, config.top_k)
                    .map_err(tail_search_error)?;
                project(hits, schema, scope, config)?
            } else {
                search_projected(searcher, query.as_ref(), scope, config)?
            }
        };
        Ok(hits
            .into_iter()
            .zip(1u32..)
            .map(|((score, id), rank)| RankedItem {
                score,
                id,
                rank,
                snippet: None,
            })
            .collect())
    }

    fn withdraw_generation(&self, space: SpaceAddress, identity: LexicalGenerationIdentity) {
        self.indexes.withdraw_generation(space, identity);
        let mut readers = self
            .readers
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if readers
            .get(&space)
            .is_some_and(|entry| entry.lexical.identity() == identity)
        {
            readers.remove(&space);
        }
        self.admitted_frontiers
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&identity);
    }

    fn inspect_source(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        id: MemoryId,
        scope: LexicalScope,
    ) -> Result<Option<LexicalSourceView>, LexicalError> {
        if id.namespace() != space.namespace() {
            return Ok(None);
        }
        let Some(readers) = self.readers_for(space, Some(identity))? else {
            return Ok(None);
        };
        let raw = id.to_be_bytes();
        let (searcher, query, frontier) = match scope {
            LexicalScope::MemoryText => {
                let (searcher, frontier) = readers.memory_reader.searcher()?;
                let field = field(&readers.lexical.memory_text.index.schema(), "memory_id")?;
                let query = TermQuery::new(
                    Term::from_field_bytes(field, &raw),
                    IndexRecordOption::Basic,
                );
                (searcher, Box::new(query) as Box<dyn Query>, frontier)
            }
            LexicalScope::StatementText => {
                let schema = readers.lexical.statements.index.schema();
                let fields = [
                    field(&schema, "fact_source")?,
                    field(&schema, "derived_source")?,
                ];
                let clauses = fields
                    .into_iter()
                    .map(|field| {
                        let term = Term::from_field_bytes(field, &raw);
                        (
                            Occur::Should,
                            Box::new(TermQuery::new(term, IndexRecordOption::Basic))
                                as Box<dyn Query>,
                        )
                    })
                    .collect();
                let Some((searcher, frontier)) = readers
                    .lexical
                    .statements
                    .reload_covered_searcher(&readers.statements_reader)
                    .map_err(|error| {
                        LexicalError::Internal(format!("statement reader reload: {error}"))
                    })?
                else {
                    return Ok(None);
                };
                (
                    searcher,
                    Box::new(BooleanQuery::new(clauses)) as Box<dyn Query>,
                    frontier,
                )
            }
        };
        let hits = searcher
            .search(&query, &TopDocs::with_limit(1).order_by_score())
            .map_err(|error| LexicalError::Internal(error.to_string()))?;
        Ok(Some(LexicalSourceView {
            present: !hits.is_empty(),
            frontier,
        }))
    }

    fn retrieve_derived_statements(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        query: &LexicalQuery,
        kinds: &[LexicalDocumentKind],
        tail: &StatementTail,
        config: &LexicalRetrieverConfig,
    ) -> Result<Vec<DerivedLexicalHit>, LexicalError> {
        validate_tail_identity(tail, identity)?;
        if config.top_k == 0 || kinds.is_empty() {
            return Ok(Vec::new());
        }
        let text = compose_text_input(&query.terms, &query.phrase_clauses);
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let live = self.statement_searcher_for(space, identity)?;
        let Some(searcher) =
            statement_query_searcher(live.as_ref(), tail).map_err(tail_search_error)?
        else {
            return Ok(Vec::new());
        };
        let Some(fields) = DerivedSearchFields::resolve(searcher.schema()) else {
            return Ok(Vec::new());
        };
        let query = fields.query(searcher, &text, kinds, &query.filters.session_ids)?;
        if let Some(live) = live.as_ref().filter(|_| !tail.is_empty()) {
            let search = StatementSearch::new(live, tail).map_err(tail_search_error)?;
            let hits = search
                .search(Box::new(query), fields.id, config.top_k)
                .map_err(tail_search_error)?;
            let mut projected = fields.project_hits(hits, space, kinds, config)?;
            for (hit, rank) in projected.iter_mut().zip(1u32..) {
                hit.rank = rank;
            }
            Ok(projected)
        } else {
            let collector = TopDocs::with_limit(config.top_k).order_by_score();
            let hits = searcher.search(&query, &collector).map_err(|error| {
                LexicalError::Internal(format!("derived statement search: {error}"))
            })?;
            fields.project_hits(on_searcher(hits, searcher), space, kinds, config)
        }
    }

    fn derived_term_holders(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        terms: &[String],
        cap: NonZeroU64,
    ) -> Result<Vec<u64>, LexicalError> {
        let mut held = vec![0; terms.len()];
        if terms.is_empty() {
            return Ok(held);
        }
        let Some(readers) = self.readers_for(space, Some(identity))? else {
            return Ok(held);
        };
        let handle = &readers.lexical.statements;
        if handle.identity() != identity {
            return Ok(held);
        }
        let Some(fields) = DerivedSearchFields::resolve(&handle.index.schema()) else {
            return Ok(held);
        };
        let searcher = readers.statements_searcher()?;
        for (term, held) in terms.iter().zip(&mut held) {
            *held = fields.holders(&searcher, term, cap)?;
        }
        Ok(held)
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

fn tail_search_error(error: tantivy::TantivyError) -> LexicalError {
    LexicalError::Internal(format!("statement tail search: {error}"))
}

fn validate_tail_identity(
    tail: &StatementTail,
    identity: LexicalGenerationIdentity,
) -> Result<(), LexicalError> {
    if tail.identity().is_some_and(|owner| owner != identity) {
        return Err(LexicalError::Internal(
            "statement tail belongs to a different generation".into(),
        ));
    }
    Ok(())
}

fn validate_filters_for_scope(
    filters: &LexicalFilters,
    scope: LexicalScope,
) -> Result<(), LexicalError> {
    match scope {
        LexicalScope::MemoryText => {
            if filters.statement_kind.is_some() {
                return Err(LexicalError::QueryParseFailed(
                    "statement_kind filter applies only to StatementText".into(),
                ));
            }
            if filters.predicate_id.is_some() {
                return Err(LexicalError::QueryParseFailed(
                    "predicate_id filter applies only to StatementText".into(),
                ));
            }
            if filters.confidence_bucket.is_some() {
                return Err(LexicalError::QueryParseFailed(
                    "confidence_bucket filter applies only to StatementText".into(),
                ));
            }
            if filters.extracted_at_ms.is_some() {
                return Err(LexicalError::QueryParseFailed(
                    "extracted_at_ms filter applies only to StatementText".into(),
                ));
            }
        }
        LexicalScope::StatementText => {
            if filters.memory_kind.is_some() {
                return Err(LexicalError::QueryParseFailed(
                    "memory_kind filter applies only to MemoryText".into(),
                ));
            }
            if filters.created_at_ms.is_some() {
                return Err(LexicalError::QueryParseFailed(
                    "created_at_ms filter applies only to MemoryText".into(),
                ));
            }
            if filters.speaker.is_some()
                || filters.event_time_ns.is_some()
                || filters.record_time_ns.is_some()
                || !filters.entity_ids.is_empty()
            {
                return Err(LexicalError::QueryParseFailed(
                    "speaker, record time, event time and entity filters apply only to MemoryText"
                        .into(),
                ));
            }
        }
    }
    Ok(())
}

fn build_query(
    query: &LexicalQuery,
    searcher: &Searcher,
    scope: LexicalScope,
) -> Result<Box<dyn Query>, LexicalError> {
    let schema = searcher.index().schema();
    let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();

    // ----- Text part (terms + phrases) --------------------------------------
    let text_fields = match scope {
        LexicalScope::MemoryText => vec![schema
            .get_field("text")
            .map_err(|e| LexicalError::Internal(format!("text field: {e}")))?],
        LexicalScope::StatementText => vec![
            schema
                .get_field("subject_name")
                .map_err(|e| LexicalError::Internal(format!("subject_name: {e}")))?,
            schema
                .get_field("object_text")
                .map_err(|e| LexicalError::Internal(format!("object_text: {e}")))?,
        ],
    };

    let qp = QueryParser::for_index(searcher.index(), text_fields);
    let text_input = compose_text_input(&query.terms, &query.phrase_clauses);
    let mut matches = Vec::new();
    if !text_input.is_empty() {
        let parsed = qp
            .parse_query(&text_input)
            .map_err(|e| LexicalError::QueryParseFailed(e.to_string()))?;
        matches.push((Occur::Should, parsed));
    }
    if matches!(scope, LexicalScope::MemoryText) && query.phrase_clauses.is_empty() {
        if let Some(cue) = &query.speaker_cue {
            let field = schema
                .get_field("speaker")
                .map_err(|e| LexicalError::Internal(format!("speaker field: {e}")))?;
            let cue = super::SpeakerCue::new(cue);
            let mut known = HashSet::new();
            for alias in cue.aliases() {
                if known.contains(alias) {
                    continue;
                }
                let term = Term::from_field_text(field, alias);
                let frequency = searcher
                    .doc_freq(&term)
                    .map_err(|error| LexicalError::Internal(format!("speaker term: {error}")))?;
                if frequency > 0 {
                    known.insert(alias);
                    matches.push((
                        Occur::Should,
                        Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
                    ));
                }
            }
        }
    }
    if !matches.is_empty() {
        clauses.push((Occur::Must, Box::new(BooleanQuery::new(matches))));
    }

    // ----- Filters ----------------------------------------------------------
    let f = &query.filters;
    match scope {
        LexicalScope::MemoryText => {
            if let Some(kind) = f.memory_kind {
                let field = schema
                    .get_field("kind")
                    .map_err(|e| LexicalError::Internal(format!("kind field: {e}")))?;
                let term = Term::from_field_u64(field, memory_kind_to_u64(kind));
                clauses.push(filter_clause(Box::new(TermQuery::new(
                    term,
                    IndexRecordOption::Basic,
                ))));
            }
            if let Some(range) = f.created_at_ms.as_ref() {
                let field = schema
                    .get_field("ingested_at")
                    .map_err(|e| LexicalError::Internal(format!("ingested_at field: {e}")))?;
                clauses.push(filter_clause(ingested_at_range_query(field, range)));
            }
            if !f.session_ids.is_empty() {
                let field = schema
                    .get_field("session")
                    .map_err(|e| LexicalError::Internal(format!("context field: {e}")))?;
                clauses.push(filter_clause(any_term(
                    f.session_ids
                        .iter()
                        .map(|session| Term::from_field_u64(field, *session)),
                )));
            }
            memory_filters(f, &schema, &mut clauses)?;
        }
        LexicalScope::StatementText => {
            if !f.session_ids.is_empty() {
                let field = schema
                    .get_field("session")
                    .map_err(|e| LexicalError::Internal(format!("session field: {e}")))?;
                // `session IN [..]` = OR-group of TermQuery, wrapped as
                // a single MUST so the BM25 scoring stays inside the
                // requested session universe.
                let inner: Vec<(Occur, Box<dyn tantivy::query::Query>)> = f
                    .session_ids
                    .iter()
                    .map(|session| -> (Occur, Box<dyn tantivy::query::Query>) {
                        let term = Term::from_field_u64(field, *session);
                        (
                            Occur::Should,
                            Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
                        )
                    })
                    .collect();
                clauses.push((Occur::Must, Box::new(BooleanQuery::new(inner))));
            }
            if let Some(kind) = f.statement_kind {
                let field = schema
                    .get_field("kind")
                    .map_err(|e| LexicalError::Internal(format!("kind field: {e}")))?;
                let term = Term::from_field_u64(field, u64::from(kind.as_u8()));
                clauses.push((
                    Occur::Must,
                    Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
                ));
            }
            if let Some(pid) = f.predicate_id {
                let field = schema
                    .get_field("predicate_id")
                    .map_err(|e| LexicalError::Internal(format!("predicate_id field: {e}")))?;
                let term = Term::from_field_u64(field, u64::from(pid));
                clauses.push((
                    Occur::Must,
                    Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
                ));
            }
            if let Some(range) = f.confidence_bucket.as_ref() {
                let field = schema
                    .get_field("confidence_bucket")
                    .map_err(|e| LexicalError::Internal(format!("bucket field: {e}")))?;
                let lower = u64::from(*range.start());
                let upper = u64::from(*range.end());
                clauses.push((Occur::Must, range_query_u64(field, &(lower..=upper))));
            }
            if let Some(range) = f.extracted_at_ms.as_ref() {
                let field = schema
                    .get_field("extracted_at")
                    .map_err(|e| LexicalError::Internal(format!("extracted_at field: {e}")))?;
                clauses.push((Occur::Must, range_query_u64(field, range)));
            }
        }
    }

    // ----- Empty query handling --------------------------------------------
    if clauses.is_empty() {
        return Ok(Box::new(EmptyQuery));
    }
    match scope {
        LexicalScope::MemoryText if !query.content_terms.is_empty() => {
            add_content_clauses(field(&schema, "text")?, &query.content_terms, &mut clauses);
        }
        LexicalScope::StatementText => {
            let kind = field(&schema, "document_kind")?;
            let term = Term::from_field_u64(kind, FACT_DOCUMENT_KIND);
            clauses.push(filter_clause(Box::new(TermQuery::new(
                term,
                IndexRecordOption::Basic,
            ))));
        }
        LexicalScope::MemoryText => {}
    }

    Ok(Box::new(BooleanQuery::new(clauses)))
}

fn field(schema: &Schema, name: &str) -> Result<Field, LexicalError> {
    schema
        .get_field(name)
        .map_err(|error| LexicalError::Internal(format!("{name} field: {error}")))
}

/// Matches the documents that hold any of `terms`. Each term's postings are
/// read as its scorer advances, so a conjunction with a more selective
/// clause seeks into them and reads nothing for the documents that clause
/// rejects; no scorer gathers every document holding a term up front.
fn any_term(terms: impl IntoIterator<Item = Term>) -> Box<dyn Query> {
    Box::new(BooleanQuery::new(
        terms
            .into_iter()
            .map(|term| {
                (
                    Occur::Should,
                    Box::new(TermQuery::new(term, IndexRecordOption::Basic)) as Box<dyn Query>,
                )
            })
            .collect(),
    ))
}

fn filter_clause(query: Box<dyn Query>) -> (Occur, Box<dyn Query>) {
    (Occur::Must, Box::new(ConstScoreQuery::new(query, 0.0)))
}

struct DerivedSearchFields {
    kind: Field,
    id: Field,
    source: Field,
    text: Field,
    session: Field,
    /// The fact fields that name a term: subject, predicate label and object.
    fact_text: [Field; 3],
}

impl DerivedSearchFields {
    fn resolve(schema: &Schema) -> Option<Self> {
        Some(Self {
            kind: schema.get_field("document_kind").ok()?,
            id: schema.get_field("derived_document_id").ok()?,
            source: schema.get_field("derived_source").ok()?,
            text: schema.get_field("derived_text").ok()?,
            session: schema.get_field("derived_session").ok()?,
            fact_text: [
                schema.get_field("subject_name").ok()?,
                schema.get_field("predicate_label").ok()?,
                schema.get_field("object_text").ok()?,
            ],
        })
    }

    fn query(
        &self,
        searcher: &Searcher,
        text: &str,
        kinds: &[LexicalDocumentKind],
        sessions: &[u64],
    ) -> Result<BooleanQuery, LexicalError> {
        let text = QueryParser::for_index(searcher.index(), vec![self.text])
            .parse_query(text)
            .map_err(|error| LexicalError::QueryParseFailed(error.to_string()))?;
        let mut clauses = vec![(Occur::Must, text)];
        clauses.extend(self.kind_clause(kinds));
        if !sessions.is_empty() {
            clauses.push(filter_clause(any_term(
                sessions
                    .iter()
                    .map(|&session| Term::from_field_u64(self.session, session)),
            )));
        }
        Ok(BooleanQuery::new(clauses))
    }

    /// The clause admitting only documents of `kinds`. Every document the
    /// text clause matches holds derived text, so it is of exactly one
    /// [`LexicalDocumentKind`]: the clause names whichever side is smaller,
    /// requiring one of the asked kinds or excluding the others, and reads
    /// the postings of that side alone. None when every kind is asked.
    fn kind_clause(&self, kinds: &[LexicalDocumentKind]) -> Option<(Occur, Box<dyn Query>)> {
        let (asked, others): (Vec<_>, Vec<_>) = LexicalDocumentKind::ALL
            .into_iter()
            .partition(|kind| kinds.contains(kind));
        let terms = |kinds: &[LexicalDocumentKind]| {
            kinds
                .iter()
                .map(|&kind| Term::from_field_u64(self.kind, kind as u64))
                .collect::<Vec<_>>()
        };
        if others.is_empty() {
            None
        } else if asked.len() <= others.len() {
            Some(filter_clause(any_term(terms(&asked))))
        } else {
            Some((Occur::MustNot, any_term(terms(&others))))
        }
    }

    /// The number of distinct source memories whose live facts or derived
    /// documents hold the analyzed `term`, counted up to `cap`. A fact holds a
    /// term in its subject, predicate label or object, and every memory it
    /// cites holds it. Each segment's sources are gathered as dictionary
    /// ordinals and decoded once each, in one ordered pass over the source
    /// dictionary, however many of the term's documents cite them.
    fn holders(
        &self,
        searcher: &Searcher,
        term: &str,
        cap: NonZeroU64,
    ) -> Result<u64, LexicalError> {
        let internal = |error: &dyn std::fmt::Display| {
            LexicalError::Internal(format!("derived term holders: {error}"))
        };
        let mut sources: HashSet<[u8; 16]> = HashSet::new();
        let mut ords = Vec::new();
        let readings = std::iter::once((self.text, "derived_source"))
            .chain(self.fact_text.iter().map(|&field| (field, "fact_source")));
        for (field, source_column) in readings {
            let term = Term::from_field_text(field, term);
            for segment in searcher.segment_readers() {
                let Some(column) = segment
                    .fast_fields()
                    .bytes(source_column)
                    .map_err(|e| internal(&e))?
                else {
                    continue;
                };
                let Some(mut postings) = segment
                    .inverted_index(field)
                    .map_err(|e| internal(&e))?
                    .read_postings(&term, IndexRecordOption::Basic)
                    .map_err(|e| internal(&e))?
                else {
                    continue;
                };
                ords.clear();
                let mut doc = postings.doc();
                while doc != TERMINATED {
                    if !segment.is_deleted(doc) {
                        ords.extend(column.term_ords(doc));
                    }
                    doc = postings.advance();
                }
                ords.sort_unstable();
                ords.dedup();
                column
                    .dictionary()
                    .sorted_ords_to_term_cb(&ords, |source| {
                        if let Ok(id) = <[u8; 16]>::try_from(source) {
                            sources.insert(id);
                        }
                    })
                    .map_err(|e| internal(&e))?;
                if sources.len() as u64 >= cap.get() {
                    return Ok(cap.get());
                }
            }
        }
        Ok(sources.len() as u64)
    }

    fn project_hits<'a>(
        &self,
        hits: impl IntoIterator<Item = (f32, DocAddress, &'a Searcher)>,
        space: SpaceAddress,
        kinds: &[LexicalDocumentKind],
        config: &LexicalRetrieverConfig,
    ) -> Result<Vec<DerivedLexicalHit>, LexicalError> {
        let hits = hits.into_iter();
        let mut projected = Vec::with_capacity(hits.size_hint().0);
        for ((score, address, searcher), rank) in hits.zip(1u32..) {
            if !score.is_finite() || config.min_score.is_some_and(|min| score < min) {
                continue;
            }
            let doc = searcher.doc(address).map_err(|error| {
                LexicalError::Internal(format!("derived statement document: {error}"))
            })?;
            if let Some((source, id, kind)) = self.project(&doc, space, kinds) {
                projected.push(DerivedLexicalHit {
                    source,
                    id,
                    kind,
                    rank,
                    score,
                });
            }
        }
        Ok(projected)
    }

    fn project(
        &self,
        doc: &TantivyDocument,
        space: SpaceAddress,
        kinds: &[LexicalDocumentKind],
    ) -> Option<(MemoryId, StatementId, LexicalDocumentKind)> {
        let kind_code = single_stored_value(doc, self.kind)?.as_u64()?;
        let kind = kinds
            .iter()
            .copied()
            .find(|&kind| kind as u64 == kind_code)?;
        let key: &[u8; 33] = single_stored_value(doc, self.id)?
            .as_bytes()?
            .try_into()
            .ok()?;
        let source_bytes: [u8; 16] = single_stored_value(doc, self.source)?
            .as_bytes()?
            .try_into()
            .ok()?;
        let source = MemoryId::from_be_bytes(source_bytes);
        let id = StatementId::from_bytes(key[17..].try_into().ok()?);
        if u64::from(key[0]) != kind_code
            || key[1..17] != source_bytes
            || source.namespace() != space.namespace()
            || source.is_null()
            || source.reserved() != 0
            || id.0.is_nil()
        {
            return None;
        }
        Some((source, id, kind))
    }
}

fn single_stored_value(doc: &TantivyDocument, field: Field) -> Option<CompactDocValue<'_>> {
    let mut values = doc.get_all(field);
    let value = values.next()?;
    values.next().is_none().then_some(value)
}

fn memory_filters(
    filters: &LexicalFilters,
    schema: &Schema,
    clauses: &mut Vec<(Occur, Box<dyn Query>)>,
) -> Result<(), LexicalError> {
    if let Some(speaker) = &filters.speaker {
        let name = super::normalize_speaker_name(speaker);
        let term = Term::from_field_text(field(schema, "speaker")?, &name);
        clauses.push(filter_clause(Box::new(TermQuery::new(
            term,
            IndexRecordOption::Basic,
        ))));
    }
    for (name, range) in [
        ("record_time_ns", &filters.record_time_ns),
        ("event_time_ns", &filters.event_time_ns),
    ] {
        if let Some(range) = range {
            clauses.push(filter_clause(range_query_u64(field(schema, name)?, range)));
        }
    }
    if !filters.entity_ids.is_empty() {
        let field = field(schema, "entity_id")?;
        for entity in &filters.entity_ids {
            let term = Term::from_field_bytes(field, &entity.to_bytes());
            clauses.push(filter_clause(Box::new(TermQuery::new(
                term,
                IndexRecordOption::Basic,
            ))));
        }
    }
    Ok(())
}

/// The most distinct analyzed terms one query adds as body clauses; a
/// recall trace that replays the clauses applies the same bound.
pub const MAX_CONTENT_TERMS: usize = 16;
/// Content surfaces longer than this add no clause.
pub const MAX_CONTENT_TERM_BYTES: usize = 256;

fn add_content_clauses(
    field: Field,
    content: &[String],
    clauses: &mut Vec<(Occur, Box<dyn Query>)>,
) {
    let mut analyzer = BrainTokenizer::new();
    let mut seen_terms = HashSet::new();
    let mut seen_pairs = HashSet::new();
    let mut previous = None;
    for surface in content.iter().take(MAX_CONTENT_TERMS) {
        if surface.len() > MAX_CONTENT_TERM_BYTES {
            previous = None;
            continue;
        }
        let mut stream = analyzer.token_stream(surface);
        while stream.advance() {
            let term = Term::from_field_text(field, &stream.token().text);
            if seen_terms.len() == MAX_CONTENT_TERMS {
                return;
            }
            if seen_terms.insert(term.clone()) {
                let query = TermQuery::new(term.clone(), IndexRecordOption::WithFreqs);
                clauses.push((
                    Occur::Should,
                    Box::new(BoostQuery::new(Box::new(query), 0.25)),
                ));
            }
            if let Some(left) = previous.replace(term.clone()) {
                if seen_pairs.insert((left.clone(), term.clone())) {
                    let mut phrase = PhraseQuery::new(vec![left, term]);
                    phrase.set_slop(2);
                    clauses.push((
                        Occur::Should,
                        Box::new(BoostQuery::new(Box::new(phrase), 0.5)),
                    ));
                }
            }
        }
    }
}

fn ingested_at_range_query(
    field: tantivy::schema::Field,
    millis: &RangeInclusive<u64>,
) -> Box<dyn Query> {
    const NANOS_PER_MILLI: u64 = 1_000_000;
    let Some(start) = millis.start().checked_mul(NANOS_PER_MILLI) else {
        return Box::new(EmptyQuery);
    };
    let end = millis
        .end()
        .saturating_mul(NANOS_PER_MILLI)
        .saturating_add(NANOS_PER_MILLI - 1);
    range_query_u64(field, &(start..=end))
}

fn range_query_u64(field: tantivy::schema::Field, range: &RangeInclusive<u64>) -> Box<dyn Query> {
    if range.is_empty() {
        return Box::new(EmptyQuery);
    }
    Box::new(RangeQuery::new(
        Bound::Included(Term::from_field_u64(field, *range.start())),
        Bound::Included(Term::from_field_u64(field, *range.end())),
    ))
}

fn compose_text_input(terms: &[String], phrases: &[Vec<String>]) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(terms.len() + phrases.len());
    for t in terms {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            parts.push(format!(
                "\"{}\"",
                trimmed.replace('\\', "\\\\").replace('"', "\\\"")
            ));
        }
    }
    for ph in phrases {
        if ph.is_empty() {
            continue;
        }
        let inner = ph
            .iter()
            .map(|w| w.trim())
            .filter(|w| !w.is_empty())
            .map(escape_query_token)
            .collect::<Vec<_>>()
            .join(" ");
        if !inner.is_empty() {
            parts.push(format!("+\"{inner}\""));
        }
    }
    parts.join(" ")
}

/// Escape tantivy `QueryParser` syntax characters so the token is
/// matched literally inside a quoted phrase. An
/// apostrophe stays in the word it joins: the analyzer indexes "Joanna's"
/// as one word, so the query reaches the same term and adds no stray "s".
fn escape_query_token(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' | '"' | '\'' | '`' | '+' | '-' | '!' | '(' | ')' | '^' | '{' | '}' | '[' | ']'
            | ':' | '~' | '*' | '?' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

fn memory_kind_to_u64(kind: MemoryKind) -> u64 {
    match kind {
        MemoryKind::Episodic => 0,
        MemoryKind::Semantic => 1,
        MemoryKind::Consolidated => 2,
    }
}

fn on_searcher(
    hits: Vec<(f32, DocAddress)>,
    searcher: &Searcher,
) -> impl ExactSizeIterator<Item = (f32, DocAddress, &Searcher)> {
    hits.into_iter()
        .map(move |(score, address)| (score, address, searcher))
}

fn search_projected(
    searcher: &Searcher,
    query: &dyn Query,
    scope: LexicalScope,
    config: &LexicalRetrieverConfig,
) -> Result<Vec<(f32, RankedItemId)>, LexicalError> {
    let collector = TopDocs::with_limit(config.top_k.max(1)).order_by_score();
    let hits = searcher
        .search(query, &collector)
        .map_err(|e| LexicalError::Internal(format!("search: {e}")))?;
    project(
        on_searcher(hits, searcher),
        searcher.schema(),
        scope,
        config,
    )
}

fn project<'a>(
    hits: impl IntoIterator<Item = (f32, DocAddress, &'a Searcher)>,
    schema: &Schema,
    scope: LexicalScope,
    config: &LexicalRetrieverConfig,
) -> Result<Vec<(f32, RankedItemId)>, LexicalError> {
    let id_field = match scope {
        LexicalScope::MemoryText => schema
            .get_field("memory_id")
            .map_err(|e| LexicalError::Internal(format!("memory_id field: {e}")))?,
        LexicalScope::StatementText => schema
            .get_field("statement_id")
            .map_err(|e| LexicalError::Internal(format!("statement_id field: {e}")))?,
    };

    let hits = hits.into_iter();
    let mut out = Vec::with_capacity(hits.size_hint().0);
    for (score, addr, searcher) in hits {
        if let Some(min) = config.min_score {
            if score < min {
                continue;
            }
        }
        let doc: TantivyDocument = searcher
            .doc(addr)
            .map_err(|e| LexicalError::Internal(format!("doc fetch: {e}")))?;
        let bytes = doc
            .get_first(id_field)
            .and_then(|v| v.as_bytes())
            .ok_or_else(|| LexicalError::Internal("doc missing id field".into()))?;
        let id_arr: [u8; 16] = bytes
            .try_into()
            .map_err(|_| LexicalError::Internal("id field not 16 bytes".into()))?;
        let id = match scope {
            LexicalScope::MemoryText => {
                RankedItemId::Memory(MemoryId::from_raw(u128::from_be_bytes(id_arr)))
            }
            LexicalScope::StatementText => RankedItemId::Statement(StatementId::from(id_arr)),
        };
        out.push((score, id));
    }
    Ok(out)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod commit_race_tests {
    use std::sync::{Arc, Barrier};
    use std::thread;

    use brain_core::{NamespaceId, SpaceId};
    use tantivy::{merge_policy::NoMergePolicy, TantivyDocument};
    use tempfile::TempDir;

    use super::SpaceReaders;
    use crate::tantivy_shard::{LexicalCoverage, SpaceAddress, SpaceLexical, TestDirs};

    #[test]
    fn a_searcher_requested_while_commits_land_covers_a_finished_commit() {
        // Two readers share one cached view across a bounded series of commits.
        const READERS: usize = 2;
        const COMMITS: u64 = 16;

        let dir = TempDir::new().expect("tempdir");
        let space = SpaceAddress::new(NamespaceId::SYSTEM, SpaceId::from([1; 16]));
        let lexical = SpaceLexical::open(&TestDirs::at(dir.path()), space)
            .expect("open lexical indexes")
            .lexical;
        let readers = SpaceReaders::build(Arc::clone(&lexical), 0).expect("open readers");
        let handle = &lexical.memory_text;
        let mut writer = handle
            .index
            .writer_with_num_threads(
                1,
                usize::try_from(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES).unwrap(),
            )
            .expect("open writer");
        writer.set_merge_policy(Box::new(NoMergePolicy));
        handle
            .commit_memory(&mut writer, LexicalCoverage::Complete(1))
            .expect("commit initial coverage");

        let text = handle.index.schema().get_field("text").expect("text field");
        let start = Barrier::new(READERS + 1);
        thread::scope(|scope| {
            let committer = scope.spawn(|| {
                start.wait();
                for generation in 2..=COMMITS {
                    let mut doc = TantivyDocument::default();
                    doc.add_text(text, generation.to_string());
                    writer.add_document(doc).expect("add memory");
                    handle
                        .commit_memory(&mut writer, LexicalCoverage::Complete(generation))
                        .expect("commit memory");
                }
            });

            thread::scope(|scope| {
                for _ in 0..READERS {
                    scope.spawn(|| {
                        start.wait();
                        loop {
                            let finished = committer.is_finished();
                            let before = handle.commit_generation();
                            let (searcher, frontier) =
                                readers.memory_reader.searcher().expect("searcher");
                            let covered = frontier.expect("covered searcher").through_lsn();
                            assert!(covered >= before, "covered {covered}, required {before}");
                            assert_eq!(searcher.num_docs(), covered - 1);
                            if finished {
                                break;
                            }
                            thread::yield_now();
                        }
                    });
                }
            });
        });
    }
}
