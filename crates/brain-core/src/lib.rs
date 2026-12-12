//! # brain-core
//!
//! Foundational types for the Brain cognitive substrate, shared across the
//! workspace: pure value types with no I/O, no async and no runtime
//! dependency. The exceptions are [`RetrievalTuning`] and [`bounds`], which
//! each hold one process-global `OnceLock` installed at server boot.
//! [`bounds`] additionally resolves that value with a pure function, so the
//! whole sizing table is testable without installing it.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![forbid(unsafe_code)]

/// Lanes in every embedding vector the engine stores, indexes and compares.
///
/// One value for the whole workspace, so the arena's slot stride, the HNSW
/// graph geometry, the `memory_vectors` row width and the
/// `ENCODE_VECTOR_DIRECT` wire contract agree by construction. A vector of any
/// other width is refused where it enters rather than stored at a stride that
/// cannot represent it.
pub const VECTOR_DIM: usize = 1024;

pub mod bounds;
pub mod edges;
pub mod error;
pub mod ids;
mod memory_budget;
pub mod migration;
mod namespace_name;
pub mod nodes;
pub mod resolution;
pub mod retrieval_config;
pub mod truth;
pub mod worker_state;

pub use memory_budget::{CacheConsumer, CacheGrant, CacheRefusal, Ceiling, MemoryBudget};
pub use retrieval_config::{Bm25Config, RetrievalTuning};

pub use edges::{
    edge::{Edge, EdgeKind, EdgeOrigin},
    edge_kind_ref::{EdgeKindRef, EdgeKindRefError},
    node_ref::{NodeRef, NodeRefError},
};
pub use error::{Error, Result};
pub use ids::{
    AuditId, EntityId, EntityTypeId, EvidenceOverflowId, ExtractorId, MemoryId, MergeId,
    NamespaceId, PredicateId, RelationId, RelationTypeId, RequestId, SessionId, ShardId, SlotIndex,
    SlotVersion, SpaceId, StatementId, SubjectId, SubjectNameError, TxnId, MAX_SLOT_INDEX,
};
pub use migration::{
    MigrationByReason, MigrationId, MigrationItem, MigrationPlan, MigrationReason, MigrationSummary,
};
pub use namespace_name::{
    validate_namespace_name, InvalidNamespaceName, NamespaceName, NAMESPACE_NAME_MAX_LEN,
};
pub use nodes::{
    entity::{Entity, EntityAttributes, EntityType},
    kinds::{
        Cardinality, ExtractorKind, KindBehavior, KindCardinality, StatementKind, TemporalModel,
    },
    memory::{Memory, MemoryKind, Salience},
    relation::{canonical_pair, Relation, RelationType},
    statement::{
        EvidenceEntry, EvidenceRef, Predicate, Slot, Statement, StatementObject, StatementValue,
        SubjectRef, TombstoneReason, INLINE_EVIDENCE_CAP,
    },
};
pub use resolution::{
    confidence::{aggregate_confidence, ConfidenceConfig},
    referential::is_non_referential_surface,
    trigrams::{extract_trigrams, jaccard},
};
pub use truth::{
    highest_tier, resolve as resolve_claims, resolve_set as resolve_claim_set, CellMember, Claim,
    ContestScope, Currency, NoHierarchy, Outcome, Polarity, PredicateFacts, Refinement, Rung,
    SetVerdict, Side, SourceGroup, Standing, TrustTier, Verdict, WriterChannel, WriterIdentity,
};
pub use worker_state::{
    BackfillId, BackfillProgress, BackfillRange, BackfillRequest, WorkerPriority,
};
