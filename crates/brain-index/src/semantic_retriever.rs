//! Semantic retriever trait + value types.
//!
//! The
//! production impl (`BrainSemanticRetriever`) lives in
//! `brain-ops::ops::retrievers::semantic` because it needs
//! both the HNSW handles defined here and the `MetadataDb`
//! read paths exposed by `brain-metadata` — and we keep
//! `brain-index` free of the `brain-metadata` → `brain-storage`
//! → `glommio` Linux-only transitive dep so this crate stays
//! buildable on a developer's macOS host.

use std::collections::HashMap;
use std::ops::RangeInclusive;

use brain_core::StatementKind;
use brain_core::{MemoryId, MemoryKind, PredicateId, SpaceId};

use crate::hype_hnsw::HypeQuestionId;
use crate::params::VECTOR_DIM;
use crate::tantivy_shard::{RankedItem, RankedItemId};

/// Substrate HNSW default `ef_search`.
pub const DEFAULT_EF_SEARCH: usize = 64;

/// Hard cap on `ef_search`.
pub const EF_SEARCH_MAX: usize = 500;

/// Default top-k.
pub const DEFAULT_TOP_K: usize = 64;

/// Default timeout.
pub const DEFAULT_TIMEOUT_MS: u32 = 50;

/// Ranked semantic hits and the question identities that contributed to them.
#[derive(Debug, Default)]
pub struct SemanticRetrieval {
    items: Vec<RankedItem>,
    matches: HashMap<MemoryId, HypeQuestionId>,
}

impl SemanticRetrieval {
    /// Pair ranked hits with their contributing question IDs, keyed by memory ID.
    pub fn new(items: Vec<RankedItem>, matches: HashMap<MemoryId, HypeQuestionId>) -> Self {
        Self { items, matches }
    }

    /// Return the ranked hits and their contributing question IDs.
    pub fn into_parts(self) -> (Vec<RankedItem>, HashMap<MemoryId, HypeQuestionId>) {
        (self.items, self.matches)
    }

    /// Borrow the hits in rank order.
    pub fn items(&self) -> &[RankedItem] {
        &self.items
    }

    /// Return the contributing question ID if the memory has a question match.
    pub fn matched_question(&self, memory: MemoryId) -> Option<HypeQuestionId> {
        self.matches.get(&memory).copied()
    }

    /// Return the hits in rank order and discard their question matches.
    pub fn into_items(self) -> Vec<RankedItem> {
        self.items
    }

    /// Transform the ranked hits and retain question matches only for memory IDs in the result.
    pub fn map_items(mut self, map: impl FnOnce(Vec<RankedItem>) -> Vec<RankedItem>) -> Self {
        self.items = map(self.items);
        if !self.matches.is_empty() {
            self.matches = self
                .items
                .iter()
                .filter_map(|item| match item.id {
                    RankedItemId::Memory(id) => {
                        self.matched_question(id).map(|question| (id, question))
                    }
                    _ => None,
                })
                .collect();
        }
        self
    }
}

/// The semantic-retrieval trait. Object-safe; consumers hold
/// an `Arc<dyn SemanticRetriever>`.
pub trait SemanticRetriever: Send + Sync {
    /// Run the semantic lane.
    ///
    /// `arena` is the borrowed arena handle (see
    /// [`crate::SpaceVectorSource`]). It is `Some` only on the shard read
    /// path, and its presence is what enables the single-space
    /// brute-force lane, in which the memory lane exact-scans one small
    /// tenant's vectors instead of walking the shared HNSW graph. The
    /// handle is the signal, not the data: the lane sources its vectors
    /// from the redb artifact store, not through this trait object. It
    /// is borrowed and never stored, which is why the retriever stays
    /// `Send + Sync` while the arena itself is `!Send`. Pass `None` from
    /// tests, mocks, and non-shard callers — the retriever then always
    /// uses the shared HNSW path.
    fn retrieve(
        &self,
        query: &SemanticQuery,
        scope: SemanticScope,
        config: &SemanticRetrieverConfig,
        arena: Option<&dyn crate::SpaceVectorSource>,
    ) -> Result<SemanticRetrieval, SemanticError>;

    /// Fold vectors into the per-space graphs the read path asked for, and
    /// report how many were folded. Called by a background driver until it
    /// reports `0`, which means nothing is left to fold.
    ///
    /// A space's own graph holds only that space's vectors, so a read scoped
    /// to one large tenant walks its own graph instead of a shared one. No
    /// query builds that graph: a query over a space whose graph does not yet
    /// cover it is served by the shared path and marks the space for this
    /// pass, so index construction never costs a caller latency. `budget`
    /// bounds the vectors one call folds, so the driver can hand the
    /// executor back between chunks.
    ///
    /// Default `0`: a retriever with no per-space graphs has nothing to fold.
    fn warm_space_graphs(&self, _budget: usize) -> usize {
        0
    }

    /// Return a memory's stored embedding by id. Used to cue-condition
    /// graph-walk candidates — a structurally-walked node's score is
    /// multiplied by its cosine to the query — so the always-on entity-graph
    /// lane surfaces relationship-connected memories that are ALSO on-topic,
    /// never flooding the top-K with the anchor's whole neighbourhood.
    ///
    /// **Three answers, not two.** `Ok(Some(v))` is the embedding.
    /// `Ok(None)` means this memory has none and none can be reconstructed:
    /// nothing is there. `Err` means a stored payload IS there and did not
    /// open, which is what a destroyed subject key looks like from a reader.
    /// A row with no content and content that will not open are different
    /// answers, and a caller that maps the second onto the first demotes the
    /// candidate on evidence it cannot see.
    ///
    /// Default `Ok(None)`: a retriever with no by-id vector source (mocks,
    /// test doubles) holds no embedding, which is an absence and never a
    /// refusal — so it contributes no relevance signal and the caller decides
    /// what an unscored candidate is worth.
    ///
    /// # Errors
    /// [`SemanticError::PayloadUnreadable`] when a stored vector, or the text
    /// an embedding would be reconstructed from, is present and will not
    /// open.
    /// The fingerprint of the embedding model the indexed vectors were
    /// produced by. A query vector from any other model scores as noise
    /// against them and must be refused.
    ///
    /// Default `None`: the retriever is bound to no model, so it cannot tell
    /// one cue's model from another's.
    fn index_model_fingerprint(&self) -> Option<[u8; 16]> {
        None
    }

    fn vector_for(
        &self,
        _id: brain_core::MemoryId,
    ) -> Result<Option<[f32; VECTOR_DIM]>, SemanticError> {
        Ok(None)
    }

    /// Best HyPE (hypothetical-question) cosine per memory for `query`.
    ///
    /// Each returned `(MemoryId, cosine)` is the strongest match between the
    /// query vector and any hypothetical question generated *from* that memory
    /// at write time — i.e. how well the memory ANSWERS the query, independent
    /// of the passage↔query topical cosine that governs the direct semantic
    /// lane. The read path uses this as a deterministic, no-LLM answer-lead
    /// signal: a memory whose stored question closely matches the cue is, by
    /// construction, an answering memory and should lead the result even when a
    /// topically-adjacent memory has a higher raw passage cosine.
    ///
    /// This is scope-agnostic (no namespace / space push-down): callers use it
    /// only to look up scores for candidates *already* admitted by the filtered
    /// membership set, so a hit for an out-of-scope memory is simply never read.
    /// Default empty: retrievers without a HyPE pool contribute no answer-lead
    /// signal and the caller leaves the existing order unchanged.
    fn hype_scores_for_query(
        &self,
        _query: &[f32; VECTOR_DIM],
        _k: usize,
    ) -> Vec<(brain_core::MemoryId, f32)> {
        Vec::new()
    }

    /// Best per-statement question-bridge hits for `query`, each carrying the
    /// reified-fact [`Slot`](brain_core::Slot) it leaves unbound.
    ///
    /// Each returned `(StatementId, Slot, cosine)` is the strongest match
    /// between the query vector and any bridge question generated *from* that
    /// statement's slot at write time. Because the omitted slot is known by
    /// construction, the tag names EXACTLY which slot the question asked for —
    /// the read path projects that slot's value (object / event time / subject)
    /// rather than always returning the object. Returned descending by cosine.
    ///
    /// Scope-agnostic (no namespace / space push-down): callers project only
    /// statements they can already see, so an out-of-scope hit is never read.
    /// Default empty: retrievers without a statement-question pool contribute no
    /// slot-projection signal and the caller leaves the grounded path unchanged.
    fn statement_slot_hits_for_query(
        &self,
        _query: &[f32; VECTOR_DIM],
        _k: usize,
    ) -> Vec<(brain_core::StatementId, brain_core::Slot, f32)> {
        Vec::new()
    }
}

/// Query input — either a pre-embedded 1024-d vector or raw
/// text that the retriever embeds on demand.
#[derive(Debug, Clone)]
pub enum SemanticQuery {
    /// Caller-provided 1024-d L2-normalised vector.
    Vector(Box<[f32; VECTOR_DIM]>),
    /// Text input; the retriever calls into `brain-embed`'s
    /// `Dispatcher` to encode it before searching.
    Text(String),
}

/// Which corpus to search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemanticScope {
    /// Substrate memory HNSW. Returns `RankedItemId::Memory`.
    Memory,
    /// Statement HNSW. Returns `RankedItemId::Statement`.
    Statement,
    /// Both corpora; results merged by descending cosine.
    Both,
}

/// Filters applied either as HNSW push-down (memory scope)
/// or post-search.
#[derive(Debug, Clone, Default)]
pub struct SemanticFilters {
    /// Tenant data boundary. The caller's namespace; the vector lane admits
    /// only rows whose `namespace_id` equals this value. Unlike space scoping
    /// (a soft, optionally-empty filter), the namespace wall is unconditional:
    /// there is no escape that widens recall across tenants.
    pub namespace_id: u32,
    pub space_ids: Vec<SpaceId>,
    pub memory_kind: Option<MemoryKind>,
    pub statement_kind: Option<StatementKind>,
    pub predicate_id: Option<PredicateId>,
    pub confidence_bucket: Option<RangeInclusive<u8>>,
    /// Inclusive Unix-millisecond buckets over the memory's ingestion stamp.
    pub created_at_ms: Option<RangeInclusive<u64>>,
    pub extracted_at_ms: Option<RangeInclusive<u64>>,
    /// Front-gate scope tag: when non-empty, the closure restricts
    /// HNSW visits to memories whose `session_id` is in this set. The
    /// closure already reads `MemoryMetadata` per visit (for space /
    /// kind / created_at), so checking context costs nothing extra and
    /// stays bounded by HNSW visits — sublinear in the corpus size.
    pub session_ids: Vec<u64>,
    /// Whether tombstoned (soft-forgotten) rows may surface in the vector
    /// lane. A soft-FORGET flips a row's `ACTIVE` flag but leaves its HNSW
    /// node in place until the next index rebuild, so without this gate the
    /// HNSW would fill its top-k with tombstoned candidates and the live
    /// matches sitting just below them in the `ef` window would never enter
    /// the fused set — a silent recall-completeness loss. `false` (the
    /// RECALL default) excludes tombstoned at the source, matching the
    /// graph and lexical lanes; `true` is the admin/debug path that wants
    /// tombstoned rows returned.
    pub include_tombstoned: bool,
}

/// HNSW search config + post-search cuts.
#[derive(Debug, Clone)]
pub struct SemanticRetrieverConfig {
    pub top_k: usize,
    pub ef_search: usize,
    pub similarity_threshold: f32,
    pub timeout_ms: u32,
    pub filters: SemanticFiltersConfigSlot,
}

/// Inline-friendly wrapper. We pass filters through the
/// config (not the query) so callers can hold a single value
/// across multiple retrieve calls while varying the query
/// text. `Default` is filter-free.
#[derive(Debug, Clone, Default)]
pub struct SemanticFiltersConfigSlot(pub SemanticFilters);

impl Default for SemanticRetrieverConfig {
    fn default() -> Self {
        Self {
            top_k: DEFAULT_TOP_K,
            ef_search: DEFAULT_EF_SEARCH,
            similarity_threshold: 0.0,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            filters: SemanticFiltersConfigSlot::default(),
        }
    }
}

/// Error taxonomy.
#[derive(Debug, thiserror::Error)]
pub enum SemanticError {
    #[error("query parse failed: {0}")]
    QueryParseFailed(String),
    #[error("query timed out after {0} ms")]
    Timeout(u32),
    /// The cue was embedded by a different model than the one the
    /// index's vectors were produced by. Cosine between two models'
    /// vectors is not a similarity, so the lane refuses the query
    /// instead of returning scores that rank noise as signal.
    /// Constructed by [`ensure_embedder_match`], which a search path
    /// calls before it reads any index.
    #[error("embedder fingerprint mismatch: query {query:02x?}, index {index:02x?}")]
    EmbedderFingerprintMismatch {
        /// Fingerprint of the model that embedded the cue.
        query: [u8; 16],
        /// Fingerprint the index's vectors were produced by.
        index: [u8; 16],
    },
    #[error("embedder failure: {0}")]
    EmbedderFailure(String),
    /// A stored payload this lane needed is present and will not open.
    ///
    /// Coarse, exactly as the sealing stores' own open failures are: a wrong
    /// key, a destroyed key, a tampered row and a seal made for another row
    /// are one value, because distinguishing them answers questions about
    /// data the caller is not entitled to. What a caller learns is that the
    /// content exists and did not open — which is a different answer from
    /// its being absent, and the only one that lets a downgrade be seen
    /// rather than inferred from a missing value.
    #[error("a stored payload did not open")]
    PayloadUnreadable,
    #[error("internal: {0}")]
    Internal(String),
}

/// Refuse a cue whose embedding model is not the one the index holds.
///
/// `index` is the fingerprint the index's vectors were produced by —
/// one embedding model per shard. `query` is the fingerprint of the
/// model that embedded the cue. A cue from another model scores as
/// noise against these vectors, so the lane returns
/// [`SemanticError::EmbedderFingerprintMismatch`] instead of ranking
/// it.
///
/// A search path calls this before it reads any index.
pub fn ensure_embedder_match(query: [u8; 16], index: [u8; 16]) -> Result<(), SemanticError> {
    if query == index {
        return Ok(());
    }
    Err(SemanticError::EmbedderFingerprintMismatch { query, index })
}

/// Validate scope + filter compatibility.
/// Wrong-scope filter (e.g. `predicate_id` with `Memory` scope)
/// returns `QueryParseFailed`.
pub fn validate_filters_for_scope(
    filters: &SemanticFilters,
    scope: SemanticScope,
) -> Result<(), SemanticError> {
    match scope {
        SemanticScope::Memory => {
            if filters.statement_kind.is_some() {
                return Err(SemanticError::QueryParseFailed(
                    "statement_kind filter applies only to Statement / Both".into(),
                ));
            }
            if filters.predicate_id.is_some() {
                return Err(SemanticError::QueryParseFailed(
                    "predicate_id filter applies only to Statement / Both".into(),
                ));
            }
            if filters.confidence_bucket.is_some() {
                return Err(SemanticError::QueryParseFailed(
                    "confidence_bucket filter applies only to Statement / Both".into(),
                ));
            }
            if filters.extracted_at_ms.is_some() {
                return Err(SemanticError::QueryParseFailed(
                    "extracted_at_ms filter applies only to Statement / Both".into(),
                ));
            }
        }
        SemanticScope::Statement => {
            if filters.memory_kind.is_some() {
                return Err(SemanticError::QueryParseFailed(
                    "memory_kind filter applies only to Memory / Both".into(),
                ));
            }
            if filters.created_at_ms.is_some() {
                return Err(SemanticError::QueryParseFailed(
                    "created_at_ms filter applies only to Memory / Both".into(),
                ));
            }
        }
        SemanticScope::Both => {
            // Filters apply per-scope inside Both — no
            // cross-scope rejection.
        }
    }
    Ok(())
}

/// Reusable: project HNSW `(MemoryId, similarity)` hits to
/// `RankedItem` with a similarity-threshold filter + dense
/// 1-based ranks. Used by the Memory impl in `brain-ops`.
#[must_use]
pub fn project_memory_hits(
    hits: Vec<(brain_core::MemoryId, f32)>,
    similarity_threshold: f32,
) -> Vec<RankedItem> {
    let mut out = Vec::with_capacity(hits.len());
    let mut rank: u32 = 0;
    for (id, score) in hits {
        if score < similarity_threshold {
            continue;
        }
        rank += 1;
        out.push(RankedItem {
            id: RankedItemId::Memory(id),
            rank,
            score,
            snippet: None,
        });
    }
    out
}

/// Same shape for statement scope.
#[must_use]
pub fn project_statement_hits(
    hits: Vec<(brain_core::StatementId, f32)>,
    similarity_threshold: f32,
) -> Vec<RankedItem> {
    let mut out = Vec::with_capacity(hits.len());
    let mut rank: u32 = 0;
    for (id, score) in hits {
        if score < similarity_threshold {
            continue;
        }
        rank += 1;
        out.push(RankedItem {
            id: RankedItemId::Statement(id),
            rank,
            score,
            snippet: None,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_rejects_wrong_scope_filter() {
        let f = SemanticFilters {
            statement_kind: Some(StatementKind::Fact),
            ..Default::default()
        };
        let err = validate_filters_for_scope(&f, SemanticScope::Memory).expect_err("rejects");
        assert!(matches!(err, SemanticError::QueryParseFailed(_)));
    }

    #[test]
    fn validate_allows_compatible_filter() {
        let f = SemanticFilters {
            memory_kind: Some(MemoryKind::Episodic),
            ..Default::default()
        };
        validate_filters_for_scope(&f, SemanticScope::Memory).expect("ok");
        validate_filters_for_scope(&f, SemanticScope::Both).expect("ok");
    }

    #[test]
    fn matching_embedder_fingerprints_pass() {
        ensure_embedder_match([0xAB; 16], [0xAB; 16]).expect("same model is comparable");
    }

    #[test]
    fn cross_model_cue_is_refused() {
        let query = [0xAB; 16];
        let mut index = query;
        index[15] = 0xAC;
        let err = ensure_embedder_match(query, index)
            .expect_err("a cue from another model must not be scored against this index");
        match err {
            SemanticError::EmbedderFingerprintMismatch { query: q, index: i } => {
                assert_eq!(q, query);
                assert_eq!(i, index);
            }
            other => panic!("expected EmbedderFingerprintMismatch, got {other:?}"),
        }
        assert!(
            err_display(&ensure_embedder_match(query, index).unwrap_err())
                .contains("embedder fingerprint mismatch"),
            "operator-facing message must name the mismatch",
        );
    }

    fn err_display(e: &SemanticError) -> String {
        e.to_string()
    }

    /// The default `vector_for` answers ABSENT, never REFUSED.
    ///
    /// A retriever with no by-id vector source holds no embedding. That is a
    /// row with no content, which is a different answer from content that
    /// will not open — and the default must be the first, or every mock would
    /// read as a destroyed key.
    #[test]
    fn a_retriever_with_no_vector_source_answers_absent_not_refused() {
        struct NoVectors;
        impl SemanticRetriever for NoVectors {
            fn retrieve(
                &self,
                _query: &SemanticQuery,
                _scope: SemanticScope,
                _config: &SemanticRetrieverConfig,
                _arena: Option<&dyn crate::SpaceVectorSource>,
            ) -> Result<SemanticRetrieval, SemanticError> {
                Ok(SemanticRetrieval::default())
            }
        }
        assert!(
            matches!(
                NoVectors.vector_for(brain_core::MemoryId::pack(0, 1, 0)),
                Ok(None)
            ),
            "no vector source is an absence, not a refusal",
        );
    }

    /// An unopenable payload is a refusal the caller can see, and an absent
    /// one still answers absent.
    ///
    /// The two are asserted together because the property is the
    /// DISTINCTION, not either answer alone: a retriever that returned the
    /// same value for both would satisfy each half separately.
    #[test]
    fn an_unopenable_vector_refuses_while_an_absent_one_answers_absent() {
        struct SealedThenGone;
        impl SemanticRetriever for SealedThenGone {
            fn retrieve(
                &self,
                _query: &SemanticQuery,
                _scope: SemanticScope,
                _config: &SemanticRetrieverConfig,
                _arena: Option<&dyn crate::SpaceVectorSource>,
            ) -> Result<SemanticRetrieval, SemanticError> {
                Ok(SemanticRetrieval::default())
            }
            fn vector_for(
                &self,
                id: brain_core::MemoryId,
            ) -> Result<Option<[f32; VECTOR_DIM]>, SemanticError> {
                if id.slot() == 1 {
                    return Err(SemanticError::PayloadUnreadable);
                }
                Ok(None)
            }
        }
        let sealed = SealedThenGone.vector_for(brain_core::MemoryId::pack(0, 1, 0));
        let absent = SealedThenGone.vector_for(brain_core::MemoryId::pack(0, 2, 0));
        assert!(
            matches!(sealed, Err(SemanticError::PayloadUnreadable)),
            "a payload that is there and will not open is a refusal",
        );
        assert!(matches!(absent, Ok(None)), "nothing there is an absence");
        // And the refusal names nothing about why, which is the coarse rule.
        assert_eq!(
            SemanticError::PayloadUnreadable.to_string(),
            "a stored payload did not open",
        );
    }

    #[test]
    fn project_memory_hits_assigns_dense_ranks() {
        let hits = vec![
            (brain_core::MemoryId::pack(0, 1, 0), 0.95),
            (brain_core::MemoryId::pack(0, 2, 0), 0.80),
            (brain_core::MemoryId::pack(0, 3, 0), 0.50),
        ];
        let out = project_memory_hits(hits, 0.0);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].rank, 1);
        assert_eq!(out[1].rank, 2);
        assert_eq!(out[2].rank, 3);
    }

    #[test]
    fn project_memory_hits_drops_below_threshold() {
        let hits = vec![
            (brain_core::MemoryId::pack(0, 1, 0), 0.95),
            (brain_core::MemoryId::pack(0, 2, 0), 0.60),
        ];
        let out = project_memory_hits(hits, 0.7);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].rank, 1);
    }
}
