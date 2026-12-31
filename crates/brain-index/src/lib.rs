//! # brain-index
//!
//! Approximate-nearest-neighbour index for Brain, wrapping `hnsw_rs::Hnsw`
//! with the parameters and lifecycle (build, search, snapshot, rebuild).
//!
//! This crate is a **closed leaf**: vectors in, candidates out. It has
//! no dependency on `brain-storage` or `brain-metadata`; the cross-crate
//! composition (rebuilding the HNSW from arena slots + active-memory
//! scans) lives in a higher-layer crate.
//!
//! The lexical half is per namespace. A namespace's two tantivy indexes are
//! its own, so no read walks another namespace's postings and no commit
//! advances another namespace's reader generation. Because this crate cannot
//! name the storage layout, the directory each index lives in arrives through
//! [`LexicalDirs`], which a higher-layer crate implements over that layout.
//!
//! - [`IndexParams`] — HNSW knobs with defaults
//!   (`M=16, ef_construction=200, ef_search=64, ef_search_max=500`).
//! - [`HnswIndex`] — full-precision HNSW over the [`VECTOR_DIM`]-dim
//!   (= `VECTOR_DIM`) memory embeddings, scoring exact cosine.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![deny(unsafe_code)]

pub mod adjacency;
pub mod compact_hnsw;
pub mod entity_hnsw;
pub mod flat;
pub mod graph_frontier;
pub mod graph_retriever;
mod hnsw;
pub mod hype_hnsw;
pub mod idmap;
pub mod ivf;
mod lexical_cipher;
pub mod params;
pub mod persistence;
pub mod rabitq;
pub mod rebuild;
mod seeded;
pub use seeded::SeededStream;
pub mod semantic_retriever;
pub mod shared;
pub mod space_vector_source;
pub mod statement_hnsw;
pub mod statement_question_hnsw;
pub mod tantivy_shard;
pub mod tombstones;

pub use compact_hnsw::{CompactHnsw, CompactHnswError};
pub use entity_hnsw::{
    EntityHnswError, EntityHnswIndex, EntityHnswParams, EntityVectorIndex,
    RebuildReport as EntityRebuildReport,
};
pub use flat::{cosine, FlatIndexFull, FlatVectorIndex, SpaceVectorIndex, VectorTag};
pub use graph_retriever::{
    proximity_score, validate_depth as validate_graph_depth, Direction, GraphAnchor, GraphError,
    GraphQuery, GraphRetriever, GraphRetrieverConfig, GraphScope,
    DEFAULT_DEPTH as GRAPH_DEFAULT_DEPTH, DEFAULT_MAX_BRANCHING as GRAPH_DEFAULT_MAX_BRANCHING,
    DEFAULT_TOP_K as GRAPH_DEFAULT_TOP_K, MAX_DEPTH_HARD_CAP as GRAPH_MAX_DEPTH_HARD_CAP,
};
pub use hnsw::{HnswError, HnswIndex};
pub use hype_hnsw::{
    hype_default_params, HypeHnswError, HypeHnswIndex, RebuildReport as HypeRebuildReport,
};
pub use idmap::{IdMap, IdMapError};
pub use ivf::{
    lists_for,
    maintain::{Band, Boundary, ListSummary, Recentred, SplitPlan},
    squared_distance, Centroids, IvfError, ListId, Move,
};
pub use lexical_cipher::{
    LexicalCipher, LexicalCipherError, LexicalFileBinding, LexicalFileRecord,
    LexicalGenerationIdentity, LexicalRecordKind,
};
pub use params::{IndexParams, IndexParamsError, MAX_LAYER, VECTOR_DIM};
pub use persistence::{
    load_derived_snapshot, save_derived_snapshot, DerivedBody, LoadedDerived, ParamsFingerprint,
    ParsedDerivedBody, SnapshotError, SourceDigest,
};
pub use rabitq::{
    CodeBits, CodeBlock, CodeFactors, CodeView, DistanceBounds, ListQuery, RabitqCode,
    RabitqEncoder, RabitqError, RabitqQuery, RerankSet, RotatedCentroid, Rotation, BLOCK_CODES,
};
pub use rebuild::RebuildReport;
pub use semantic_retriever::{
    ensure_embedder_match, project_memory_hits, project_statement_hits,
    validate_filters_for_scope as validate_semantic_filters, SemanticError, SemanticFilters,
    SemanticFiltersConfigSlot, SemanticQuery, SemanticRetrieval, SemanticRetriever,
    SemanticRetrieverConfig, SemanticScope, DEFAULT_EF_SEARCH as SEMANTIC_DEFAULT_EF_SEARCH,
    DEFAULT_TOP_K as SEMANTIC_DEFAULT_TOP_K, EF_SEARCH_MAX as SEMANTIC_EF_SEARCH_MAX,
};
pub use shared::{
    EraseReport, FlushReport, PendingAdmissionError, PendingCapacity, PendingMutation,
    PendingPublication, PendingReservation, SharedHnsw, Writer,
};
pub use space_vector_source::SpaceVectorSource;
pub use statement_hnsw::{
    RebuildReport as StatementRebuildReport, StatementHnswError, StatementHnswIndex,
    StatementHnswParams,
};
pub use statement_question_hnsw::{
    statement_question_default_params, RebuildReport as StatementQuestionRebuildReport,
    StatementQuestionHnswError, StatementQuestionHnswIndex,
};
pub use tantivy_shard::{
    active_lexical_language, build_analyzer, expanded_memory_body, is_unsegmented_script,
    lexical_terms, memory_text_schema, schema_payload_json, statements_schema, BrainSchemaPayload,
    BrainTokenizer, IndexHandle, IndexStatus, LexicalDirs, LexicalError, LexicalFilters,
    LexicalIndexes, LexicalOpenError, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig,
    LexicalScope, PinnedStatementTail, PublishedStatements, RankedItem, RankedItemId,
    RebuildReason as TantivyRebuildReason, SpaceAddress, SpaceLexical, SpaceLexicalStartup,
    StatementTail, StatementTailError, TantivyLexicalRetriever, WriterPermit, WriterPermits,
    BACKUP_SUFFIX as TANTIVY_BACKUP_SUFFIX, BRAIN_TOKENIZER_NAME, DEFAULT_RESIDENT_SPACES,
    REBUILD_SUFFIX as TANTIVY_REBUILD_SUFFIX,
};
pub use tombstones::TombstoneBitmap;
