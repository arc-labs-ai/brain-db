//! Domain records for memories, assertions, entities, statements, events, and relations.
//!
//! These are pure value types. Storage, resolution, and extraction live
//! elsewhere in the workspace; this module just defines the data shapes.

pub mod assertion;
pub mod assertion_derivation;
mod default_assertion;
pub mod entity;
mod event;
pub mod kinds;
pub mod memory;
pub mod relation;
pub mod source_context;
pub mod statement;

pub use default_assertion::{
    derivation_text, names_calendar_point, weekday_from_reference, year_from_reference,
};
pub use default_assertion::{AgentKind, SourceKind, Utterance, UtteranceParts, MAX_PARTICIPANTS};
pub use default_assertion::{
    Alias, AnchorOffset, AnchorRelation, Assertion, AssertionError, AssertionKind, AssertionParts,
    AssertionTime, AssertionTimeAnchor, AssertionTimeAxis, AssertionTimeBound, AssertionTimeBounds,
    AssertionTimeError, Attachment, Attribution, AttributionAgent, AttributionBasis,
    AudienceMember, Circumstance, Citation, CitationOrigin, CitedValue, CreatedAt, DeclaredAgent,
    Determination, Entity as AssertionEntity, EntityType as AssertionEntityType,
    EntityTypeResolution, Fallback, IdentityRule, IngestedAt, KnownEntities, KnownEntity,
    KnownProperties, KnownProperty, KnownRelation, KnownRelations, Link, LinkKind, Modality,
    Polarity, PrecedingTurn, PrecedingTurns, Predicate as AssertionPredicate, PredicateResolution,
    ProjectedAssertionTime, PropertyError, PropertyValues, Quantity, QuantityBound, QuantityOf,
    QuantityParts, QuantityRef, QuantitySpans, QuantityUnit, QuantityValue, Question, Recurrence,
    ReferenceBasis, ReferenceLabel, ReferenceResolution, ReferenceTime, ReferentNumber, Role,
    RoleReference, SegmentSource, Source, SourceContext, SourceContextError, SourceContextParts,
    StateProperty, StructuralSlot, TimeAnchor, TimeExplanationRef, Value, ValueError, YearSide,
    Zone, STATED_TIME_VALUE, UNNAMED_QUANTITY_KINDS,
};
pub use entity::{Entity, EntityAttributes, EntityKind, EntityType};
pub use event::{
    EpisodeId, EventContribution, EventDistinctKey, EventId, EventIdentity, EventInterval,
    EventParticipant, EventRecord, EventRole, EventSourceKey, EventTime, EventTimeAnchor,
    EventTimeBasis, EventTimePrecision, EventTimes, EventValidationError, MentionParticipant,
    OccurrenceMatch, OccurrenceMention, OccurrenceStanding, StatedInterval,
    UnresolvedEventTimeReason,
};
pub use kinds::{
    Cardinality, ExtractorKind, KindBehavior, KindCardinality, StatementKind, TemporalModel,
};
pub use memory::{Memory, MemoryKind, Salience};
pub use relation::{canonical_pair, Relation, RelationType};
pub use source_context::SourceIdentity;
pub use statement::{
    EvidenceEntry, EvidenceRef, LiteralId, LiteralSubject, OccurredTime, Predicate, Slot,
    StatedTime, Statement, StatementObject, StatementValue, SubjectRef, TombstoneReason,
    INLINE_EVIDENCE_CAP,
};
