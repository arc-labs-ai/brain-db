//! LexicalRetriever — the read side of the tantivy pipeline.
//!
//! Consumers (retrieval query, RECALL paths) hold an
//! `Arc<dyn LexicalRetriever>` and call [`LexicalRetriever::retrieve`].
//! Per-shard wiring is the server's responsibility (see
//! `brain-server::shard::spawn`).

use std::collections::{HashMap, HashSet};
use std::ops::{Bound, RangeInclusive};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use brain_core::StatementKind;
use brain_core::{EntityId, MemoryId, MemoryKind, RelationId, SpaceId, StatementId};
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, Query, QueryParser, RangeQuery, TermQuery};
use tantivy::schema::{IndexRecordOption, Value};
use tantivy::{DocAddress, IndexReader, Searcher, TantivyDocument, Term};
use thiserror::Error;

use super::{IndexHandle, LexicalIndexes, LexicalScope, SpaceAddress, SpaceLexical};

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
}

#[derive(Debug, Clone, Default)]
pub struct LexicalQuery {
    /// Pass unstemmed surface terms from `tokenizer::lexical_query_terms`.
    /// The field analyzer stems each term. Terms are combined with OR,
    /// and BM25 ranks by overall match.
    /// `LexicalScope::StatementText` treats each term as literal text.
    /// `LexicalScope::MemoryText` escapes query syntax and splits words at apostrophes.
    pub terms: Vec<String>,
    /// Original cue for exact speaker-name matching in the memory scope.
    pub speaker_cue: Option<String>,
    /// Each clause is an exact-adjacency phrase; AND-ed against
    /// the `terms` set.
    pub phrase_clauses: Vec<Vec<String>>,
    pub filters: LexicalFilters,
}

#[derive(Debug, Clone, Default)]
pub struct LexicalFilters {
    pub memory_kind: Option<MemoryKind>,
    pub statement_kind: Option<StatementKind>,
    pub predicate_id: Option<u32>,
    pub confidence_bucket: Option<RangeInclusive<u8>>,
    pub created_at_ms: Option<RangeInclusive<u64>>,
    pub extracted_at_ms: Option<RangeInclusive<u64>>,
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
    /// The planner's soft budget, carried for completeness and NOT read by
    /// this retriever. Enforcement is deliberately caller-side: the executor
    /// compares elapsed time against it, warns, and labels the lane
    /// `RetrieverStatus::Timeout` while still passing the results to fusion
    /// (`brain-planner/src/retrieval/executor/logic.rs`). A retriever that
    /// cancelled on this value would contradict
    /// `spec/13_retrievers/02_lexical_retriever.md` §7, which requires the
    /// budget to be soft and a late result to still reach fusion.
    pub timeout_ms: u32,
}

impl Default for LexicalRetrieverConfig {
    fn default() -> Self {
        Self {
            top_k: 64,
            bm25_k1: 1.2,
            bm25_b: 0.75,
            min_score: None,
            timeout_ms: 50,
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
    /// Declared by `spec/13_retrievers/02_lexical_retriever.md` §6 and
    /// **never constructed**, which is correct rather than an oversight: the
    /// timeout is soft, so this retriever runs the tantivy query to
    /// completion and the executor labels the lane instead.
    ///
    /// Returning it would make things worse twice over. The executor maps
    /// every `LexicalError` to `RetrieverInvocationError::Failure`, so a
    /// timeout would be reported on the wire as a failure rather than a
    /// timeout; and the statement probe's `?` would discard the memory
    /// probe's already-collected hits, turning a slow lane into an empty one.
    #[error("query timed out after {0} ms")]
    Timeout(u32),
    #[error("internal: {0}")]
    Internal(String),
}

// ---------------------------------------------------------------------------
// TantivyLexicalRetriever — production impl.
// ---------------------------------------------------------------------------

/// One space's open indexes and the readers held over them.
struct SpaceReaders {
    lexical: Arc<SpaceLexical>,
    memory_reader: IndexReader,
    statements_reader: IndexReader,
    /// The `IndexHandle::commit_generation` each cached reader was last
    /// `reload()`ed at. `u64::MAX` is the "never reloaded" sentinel — no real
    /// generation reaches it, so the first query on this bundle always
    /// reloads. Bumped only forward, matching the writer's monotonic counter.
    memory_reloaded_gen: AtomicU64,
    statements_reloaded_gen: AtomicU64,
    last_used: AtomicU64,
}

impl SpaceReaders {
    fn build(lexical: Arc<SpaceLexical>, last_used: u64) -> Result<Self, LexicalError> {
        let memory_reader = lexical
            .memory_text
            .index
            .reader()
            .map_err(|e| LexicalError::Internal(format!("memory reader: {e}")))?;
        let statements_reader = lexical
            .statements
            .index
            .reader()
            .map_err(|e| LexicalError::Internal(format!("statements reader: {e}")))?;
        Ok(Self {
            lexical,
            memory_reader,
            statements_reader,
            memory_reloaded_gen: AtomicU64::new(u64::MAX),
            statements_reloaded_gen: AtomicU64::new(u64::MAX),
            last_used: AtomicU64::new(last_used),
        })
    }
}

/// Production `LexicalRetriever` implementation. Each space's readers are its
/// own; rebuilding one space replaces only that space's bundle. A cached reader
/// reloads only when that space's own commit generation has advanced,
/// preserving read-your-commits (invariant #7). Cached readers are bounded by
/// the registry's resident cap.
pub struct TantivyLexicalRetriever {
    indexes: Arc<LexicalIndexes>,
    readers: RwLock<HashMap<SpaceAddress, Arc<SpaceReaders>>>,
    clock: AtomicU64,
}

impl TantivyLexicalRetriever {
    #[must_use]
    pub fn new(indexes: Arc<LexicalIndexes>) -> Self {
        Self {
            indexes,
            readers: RwLock::new(HashMap::new()),
            clock: AtomicU64::new(0),
        }
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// The space's readers, or `None` when the space has no lexical index on
    /// disk. A read never creates a space's index directories.
    fn readers_for(&self, space: SpaceAddress) -> Result<Option<Arc<SpaceReaders>>, LexicalError> {
        let Some(lexical) = self
            .indexes
            .get_existing(space)
            .map_err(|e| LexicalError::Internal(e.to_string()))?
        else {
            self.readers
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&space);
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
    /// Probe one space's index, returning `(score, id)` pairs best-first.
    fn search_space(
        &self,
        space: SpaceAddress,
        query: &LexicalQuery,
        scope: LexicalScope,
        config: &LexicalRetrieverConfig,
    ) -> Result<Vec<(f32, RankedItemId)>, LexicalError> {
        let Some(readers) = self.readers_for(space)? else {
            return Ok(Vec::new());
        };
        let (handle, reader, reloaded_gen) = match scope {
            LexicalScope::MemoryText => (
                &readers.lexical.memory_text,
                &readers.memory_reader,
                &readers.memory_reloaded_gen,
            ),
            LexicalScope::StatementText => (
                &readers.lexical.statements,
                &readers.statements_reader,
                &readers.statements_reloaded_gen,
            ),
        };
        // Tantivy's default `ReloadPolicy::OnCommitWithDelay` may lag behind
        // the writer's commits by up to ~50 ms. The indexer bumps this
        // space's `commit_generation` after each commit; reload only when the
        // generation this reader watches has advanced, then record the new
        // value. Only this space's writer can cause this reader to reload, and
        // the cached searcher reflects every committed write (invariant #7).
        let current_gen = handle.commit_generation();
        if reloaded_gen.load(Ordering::Acquire) != current_gen {
            reader
                .reload()
                .map_err(|e| LexicalError::Internal(format!("reader reload: {e}")))?;
            reloaded_gen.store(current_gen, Ordering::Release);
        }
        let searcher = reader.searcher();
        let q = build_query(query, handle, &searcher, scope)?;
        let collector = TopDocs::with_limit(config.top_k.max(1)).order_by_score();

        let hits = searcher
            .search(&q, &collector)
            .map_err(|e| LexicalError::Internal(format!("search: {e}")))?;

        project(hits, &searcher, handle, scope, config)
    }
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
            let hits =
                self.search_space(SpaceAddress::new(namespace, *space), query, scope, config)?;
            merged.extend(hits.into_iter().map(|(score, id)| (score, order, id)));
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
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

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
        }
    }
    Ok(())
}

fn build_query(
    query: &LexicalQuery,
    handle: &IndexHandle,
    searcher: &Searcher,
    scope: LexicalScope,
) -> Result<Box<dyn Query>, LexicalError> {
    let schema = handle.index.schema();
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

    let qp = QueryParser::for_index(&handle.index, text_fields);
    let text_input = compose_text_input(
        &query.terms,
        &query.phrase_clauses,
        matches!(scope, LexicalScope::StatementText),
    );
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
                clauses.push((
                    Occur::Must,
                    Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
                ));
            }
            if let Some(range) = f.created_at_ms.as_ref() {
                let field = schema
                    .get_field("created_at")
                    .map_err(|e| LexicalError::Internal(format!("created_at field: {e}")))?;
                clauses.push((Occur::Must, range_query_u64(field, range)));
            }
            if !f.session_ids.is_empty() {
                let field = schema
                    .get_field("session")
                    .map_err(|e| LexicalError::Internal(format!("context field: {e}")))?;
                // `context IN [..]` = OR-group of TermQuery, wrapped as
                // a single MUST so the BM25 scoring stays inside the
                // requested context universe.
                let inner: Vec<(Occur, Box<dyn tantivy::query::Query>)> = f
                    .session_ids
                    .iter()
                    .map(|cid| -> (Occur, Box<dyn tantivy::query::Query>) {
                        let term = Term::from_field_u64(field, *cid);
                        (
                            Occur::Should,
                            Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
                        )
                    })
                    .collect();
                clauses.push((Occur::Must, Box::new(BooleanQuery::new(inner))));
            }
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
        // Neither text nor filters → return zero results; build a
        // boolean query with `Occur::MustNot` over the all-docs
        // query so the searcher cleanly returns nothing without
        // erroring.
        return Ok(Box::new(BooleanQuery::new(vec![(
            Occur::MustNot,
            Box::new(tantivy::query::AllQuery) as Box<dyn Query>,
        )])));
    }

    Ok(Box::new(BooleanQuery::new(clauses)))
}

fn range_query_u64(field: tantivy::schema::Field, range: &RangeInclusive<u64>) -> Box<dyn Query> {
    Box::new(RangeQuery::new(
        Bound::Included(Term::from_field_u64(field, *range.start())),
        Bound::Included(Term::from_field_u64(field, *range.end())),
    ))
}

fn compose_text_input(terms: &[String], phrases: &[Vec<String>], quote_terms: bool) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(terms.len() + phrases.len());
    for t in terms {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            if quote_terms {
                parts.push(format!(
                    "\"{}\"",
                    trimmed.replace('\\', "\\\\").replace('"', "\\\"")
                ));
            } else {
                parts.push(escape_query_token(trimmed));
            }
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
/// matched literally. Phrase tokens are already wrapped in quotes
/// so we only need to escape backslashes + quotes inside.
///
/// Apostrophes (and the curly/back variants) are mapped to a space rather
/// than escaped: the indexing tokenizer splits on them, so "Niraj's" is stored
/// as the token "niraj", and a raw apostrophe in the query string makes the
/// `QueryParser` grammar fail outright ("Syntax Error: niraj's …"). Mapping to
/// a space yields "niraj s", which tokenizes to the same indexed terms and
/// parses cleanly — so possessive cues ("Niraj's manager") match instead of
/// dropping the whole lexical lane.
fn escape_query_token(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\'' | '\u{2019}' | '\u{2018}' | '`' => out.push(' '),
            '\\' | '"' | '+' | '-' | '!' | '(' | ')' | '^' | '{' | '}' | '[' | ']' | ':' | '~'
            | '*' | '?' => {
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

fn project(
    hits: Vec<(f32, DocAddress)>,
    searcher: &Searcher,
    handle: &IndexHandle,
    scope: LexicalScope,
    config: &LexicalRetrieverConfig,
) -> Result<Vec<(f32, RankedItemId)>, LexicalError> {
    let schema = handle.index.schema();
    let id_field = match scope {
        LexicalScope::MemoryText => schema
            .get_field("memory_id")
            .map_err(|e| LexicalError::Internal(format!("memory_id field: {e}")))?,
        LexicalScope::StatementText => schema
            .get_field("statement_id")
            .map_err(|e| LexicalError::Internal(format!("statement_id field: {e}")))?,
    };

    let mut out = Vec::with_capacity(hits.len());
    for (score, addr) in hits {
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
