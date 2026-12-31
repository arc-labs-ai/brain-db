//! # brain-core
//!
//! Foundational types for the Brain cognitive substrate, shared across the
//! workspace: pure value types with no I/O, no async and no runtime
//! dependency. The exceptions are [`RetrievalTuning`] and [`bounds`], which
//! each hold one process-global `OnceLock` installed at server boot.
//! [`bounds`] additionally resolves that value with a pure function, so the
//! whole sizing table is testable without installing it. [`contain`] scopes a
//! panic to one computation over untrusted input; it installs the process's
//! panic hook once.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![forbid(unsafe_code)]

use std::num::{NonZeroU32, NonZeroU64};

/// Lanes in every embedding vector the engine stores, indexes and compares.
///
/// One value for the whole workspace, so the arena's slot stride, the HNSW
/// graph geometry, the `memory_vectors` row width and the
/// `ENCODE_VECTOR_DIRECT` wire contract agree by construction. A vector of any
/// other width is refused where it enters rather than stored at a stride that
/// cannot represent it.
pub const VECTOR_DIM: usize = 1024;

/// Default maximum number of history entries retained per memory.
pub const DEFAULT_HISTORY_MAX_ENTRIES_PER_MEMORY: NonZeroU32 = NonZeroU32::new(5_000).unwrap();

/// Default maximum age of a history entry, in nanoseconds.
pub const DEFAULT_HISTORY_MAX_AGE_NANOS: NonZeroU64 =
    NonZeroU64::new(30 * 24 * 60 * 60 * 1_000_000_000).unwrap();

pub mod bounds;
pub mod commit_counts;
pub mod conflict_key;
pub mod deadline;
pub mod derivation_order;
pub mod derivation_timing;
pub mod edges;
pub mod error;
pub mod extraction_worker;
mod fault_containment;
pub mod ids;
mod leading_zero_lanes;
mod memory_budget;
mod namespace_name;
pub mod nodes;
pub mod provider_status;
pub mod resolution;
pub mod retrieval_config;
pub mod retry_backoff;
pub mod similarity_calibration;
mod text;
pub mod time;
pub mod truth;
pub mod wire_field_caps;
pub mod worker_defaults;
pub mod worker_state;

pub use fault_containment::{
    abort_on_uncontained_panics, contain, forward_panics, ContainedPanic, PanicSite,
};
pub use leading_zero_lanes::LeadingZeroLanes;
pub use memory_budget::{
    CacheConsumer, CacheGrant, CacheRefusal, Ceiling, MemoryBudget, QueueRefusal, QueuedReservation,
};
pub use retrieval_config::{Bm25Config, RetrievalTuning};
pub use text::{
    is_default_ignorable, on_grapheme_boundaries, stands_as_words, stands_as_words_by, word_ranges,
    word_set,
};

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
pub use namespace_name::{
    validate_namespace_name, InvalidNamespaceName, NamespaceName, NAMESPACE_NAME_MAX_LEN,
};
pub use nodes::{
    entity::{Entity, EntityAttributes, EntityKind, EntityType},
    kinds::{
        Cardinality, ExtractorKind, KindBehavior, KindCardinality, StatementKind, TemporalModel,
    },
    memory::{Memory, MemoryKind, Salience},
    relation::{canonical_pair, Relation, RelationType},
    statement::{
        EvidenceEntry, EvidenceRef, LiteralId, LiteralSubject, OccurredTime, Predicate, Slot,
        StatedTime, Statement, StatementObject, StatementValue, SubjectRef, TombstoneReason,
        INLINE_EVIDENCE_CAP,
    },
};
pub use resolution::{
    confidence::{aggregate_confidence, ConfidenceConfig},
    trigrams::{extract_trigrams, jaccard},
};
pub use truth::{
    highest_tier, resolve as resolve_claims, resolve_set as resolve_claim_set, CellMember, Claim,
    ClaimModality, ContestScope, Currency, NoHierarchy, Outcome, Polarity, PredicateFacts,
    Refinement, Rung, SetVerdict, Side, SourceGroup, Standing, TrustTier, Verdict, WriterChannel,
    WriterIdentity,
};
pub use worker_state::{
    BackfillId, BackfillProgress, BackfillRange, BackfillRequest, WorkerPriority,
};
