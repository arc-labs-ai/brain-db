//! # brain-core
//!
//! Foundational types for the Brain cognitive substrate, shared across the
//! workspace: pure value types with no I/O, no async and no runtime
//! dependency. The exceptions are [`PrecisionTuning`], [`RetrievalTuning`] and
//! [`bounds`], which each hold one process-global `OnceLock` installed at
//! server boot. [`bounds`] additionally resolves that value with a pure
//! function, so the whole sizing table is testable without installing it.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![forbid(unsafe_code)]

pub mod bounds;
pub mod edges;
pub mod error;
pub mod ids;
pub mod migration;
pub mod nodes;
pub mod precision_config;
pub mod resolution;
pub mod retrieval_config;
pub mod worker_state;

pub use precision_config::{PrecisionTuning, MAX_SUPPORT};
pub use retrieval_config::RetrievalTuning;

pub use edges::{
    edge::{Edge, EdgeKind, EdgeOrigin},
    edge_kind_ref::{EdgeKindRef, EdgeKindRefError},
    node_ref::{NodeRef, NodeRefError},
};
pub use error::{Error, Result};
pub use ids::{
    AuditId, EntityId, EntityTypeId, EvidenceOverflowId, ExtractorId, MemoryId, MergeId,
    NamespaceId, PredicateId, RelationId, RelationTypeId, RequestId, SessionId, ShardId, SlotIndex,
    SlotVersion, SpaceId, StatementId, TxnId, MAX_SLOT_INDEX,
};
pub use migration::{
    MigrationByReason, MigrationId, MigrationItem, MigrationPlan, MigrationReason, MigrationSummary,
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
pub use worker_state::{
    BackfillId, BackfillProgress, BackfillRange, BackfillRequest, WorkerPriority,
};
