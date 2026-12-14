//! Domain records for memories, assertions, entities, statements, events, and relations.
//!
//! These are pure value types. Storage, resolution, and extraction live
//! elsewhere in the workspace; this module just defines the data shapes.

pub mod assertion;
pub mod assertion_derivation;
pub mod entity;
mod event;
pub mod kinds;
pub mod memory;
pub mod relation;
pub mod source_context;
pub mod statement;

pub use entity::{Entity, EntityAttributes, EntityType};
pub use event::{
    EpisodeId, EventContribution, EventDistinctKey, EventId, EventIdentity, EventInterval,
    EventParticipant, EventRecord, EventRole, EventSourceKey, EventTime, EventTimeAnchor,
    EventTimeBasis, EventTimePrecision, EventTimes, EventValidationError,
    UnresolvedEventTimeReason,
};
pub use kinds::{
    Cardinality, ExtractorKind, KindBehavior, KindCardinality, StatementKind, TemporalModel,
};
pub use memory::{Memory, MemoryKind, Salience};
pub use relation::{canonical_pair, Relation, RelationType};
pub use statement::{
    EvidenceEntry, EvidenceRef, Predicate, Slot, Statement, StatementObject, StatementValue,
    SubjectRef, TombstoneReason, INLINE_EVIDENCE_CAP,
};
