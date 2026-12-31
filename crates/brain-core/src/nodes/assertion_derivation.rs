mod answered_questions;
mod candidates;
mod field_path;
mod group;
mod nesting;
mod opening;
mod receipt_bounds;
mod time_path;

use std::num::NonZeroU64;
use std::sync::Arc;

use thiserror::Error;

use super::assertion::SlotRole;
use super::{Assertion, AssertionKind, IngestedAt, ReferenceTime, SourceContext, StructuralSlot};
use crate::{EntityTypeId, MemoryId, PredicateId, RelationTypeId};

pub use answered_questions::{
    AnsweredQuestion, AnsweredQuestionError, AnsweredQuestions, ContrastQuestions,
    MAX_ANSWERED_QUESTIONS, MAX_CONTRAST_QUESTIONS, MAX_QUESTION_BYTES,
};
pub use candidates::{
    AssertionCandidate, AssertionCandidateParts, CandidateAttribution, CandidateAttributionAgent,
    CandidateCitation, CandidateEntity, CandidateEntityRef, CandidateHolder, CandidateIdentity,
    CandidateLink, CandidateOutcome, CandidatePredicate, CandidateQuantity, CandidateQuantityOf,
    CandidateQuantityParts, CandidateQuantityRef, CandidateQuantitySpans, CandidateRef,
    CandidateReference, CandidateRole, CandidateSlot, CandidateSourceRole, CitationError,
    CitationRef, ComposeLimits, ComposeReason, ComposedAssertions, ComposedCandidate,
    DetectFindings, DetectedMatch, DetectedSpan, DetectedSpans, EntityClass, FactLinkKind,
    IdentityTarget, NamedMention, NounPhraseArguments, ProposedTime, SpanId, VerifiedCitation,
};
pub use field_path::{
    ComposeRefusal, DesignationFailure, FactField, FactFieldPath, FactPathSegment,
    InvalidFactFieldPath, LinkFailure, PlacementFailure, RefusalCause, RefusalDetail, RefusedFact,
    RefusedLink, RefusedRole, RefusedWords, MAX_FACT_PATH_BYTES,
};
pub use group::{GroupMember, GroupReferent, MAX_GROUP_MEMBERS};
pub use nesting::{nested_ordinals, ContentHolder, PropositionLink};
pub use opening::{
    DescribedReferent, OpenReferent, OpenedRole, ReferentKey, ReferentKeyKind, RoleOpening,
};
pub use receipt_bounds::{
    Listed, MAX_DERIVATION_RECORD_BYTES, MAX_RECEIPT_BYTES, MAX_RECEIPT_LISTED_ROWS,
    MAX_REFUSED_WORDS, WORST_CASE_RECEIPT_BYTES,
};
pub use time_path::ProposedTimeUse;

pub const MAX_DERIVATION_CANDIDATES: usize = 512;
pub const MAX_DETECTED_SPANS: usize = 4096;
pub const MAX_SLOT_DOWNGRADES: usize = 4096;
pub const MAX_COMPOSE_WINDOWS: usize = MAX_DERIVATION_CANDIDATES;
/// Ordinals of a merged composition: fact `i` (from zero) of compose window
/// `w`'s response is ordinal `w * COMPOSE_ORDINAL_STRIDE + i + 1`.
pub const COMPOSE_ORDINAL_STRIDE: u32 = MAX_DERIVATION_CANDIDATES as u32;
/// Receipt index for the whole-memory recall follow-up.
pub const FOLLOWUP_COMPOSE_WINDOW: u32 = MAX_COMPOSE_WINDOWS as u32;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SchemaGenerationId([u8; 32]);

impl SchemaGenerationId {
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct DerivationGeneration(NonZeroU64);

impl DerivationGeneration {
    pub fn new(value: u64) -> Result<Self, DerivationError> {
        NonZeroU64::new(value)
            .map(Self)
            .ok_or(DerivationError::ZeroGeneration)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }

    pub fn next(self) -> Result<Self, DerivationError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(DerivationError::GenerationExhausted)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct DerivationKey {
    memory_id: MemoryId,
    generation: DerivationGeneration,
}

impl DerivationKey {
    pub fn new(
        memory_id: MemoryId,
        generation: DerivationGeneration,
    ) -> Result<Self, DerivationError> {
        if memory_id == MemoryId::NULL || memory_id.reserved() != 0 {
            return Err(DerivationError::InvalidMemory);
        }
        Ok(Self {
            memory_id,
            generation,
        })
    }

    #[must_use]
    pub const fn memory_id(self) -> MemoryId {
        self.memory_id
    }

    #[must_use]
    pub const fn generation(self) -> DerivationGeneration {
        self.generation
    }

    #[must_use]
    pub const fn assertion_id(self, ordinal: u32) -> AssertionId {
        AssertionId { key: self, ordinal }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct AssertionId {
    key: DerivationKey,
    ordinal: u32,
}

impl AssertionId {
    #[must_use]
    pub const fn key(self) -> DerivationKey {
        self.key
    }

    #[must_use]
    pub const fn memory_id(self) -> MemoryId {
        self.key.memory_id()
    }

    #[must_use]
    pub const fn generation(self) -> DerivationGeneration {
        self.key.generation()
    }

    #[must_use]
    pub const fn ordinal(self) -> u32 {
        self.ordinal
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct DetectionLabelId(pub u16);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LabelGroupKind {
    Entity,
    TimeExpression,
    Quantity,
    ActionState,
    Qualifier,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DetectionLabel {
    pub id: DetectionLabelId,
    pub key: Box<str>,
    pub prompt: Box<str>,
    pub entity_type: Option<EntityTypeId>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DetectionLabelGroup {
    pub key: Box<str>,
    pub kind: LabelGroupKind,
    pub labels: Box<[DetectionLabel]>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DetectionLabels {
    groups: Box<[DetectionLabelGroup]>,
    by_ordinal: Box<[(usize, usize)]>,
}

impl DetectionLabels {
    #[must_use]
    pub fn groups(&self) -> &[DetectionLabelGroup] {
        &self.groups
    }

    #[must_use]
    pub fn get(&self, id: DetectionLabelId) -> Option<&DetectionLabel> {
        let &(group, label) = self.by_ordinal.get(usize::from(id.0))?;
        Some(&self.groups[group].labels[label])
    }

    #[must_use]
    pub fn kind(&self, id: DetectionLabelId) -> Option<LabelGroupKind> {
        let &(group, _) = self.by_ordinal.get(usize::from(id.0))?;
        Some(self.groups[group].kind)
    }

    /// The referent label whose key, without its schema namespace, is the
    /// key `key` names: `brain:person` and `person` find the same label.
    #[must_use]
    pub fn referent_keyed(&self, key: &str) -> Option<DetectionLabelId> {
        let key = key.rsplit(':').next().unwrap_or(key);
        self.groups
            .iter()
            .filter(|group| group.kind == LabelGroupKind::Entity)
            .flat_map(|group| group.labels.iter())
            .find(|label| label.key.rsplit(':').next() == Some(key))
            .map(|label| label.id)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarKind {
    Text,
    Number,
    Bool,
    Date,
    Timestamp,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RoleValueKind {
    Entity(EntityTypeId),
    Scalar(ScalarKind),
    Enum(Box<[Box<str>]>),
    Quantity,
    Time,
    Assertion,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoleMultiplicity {
    Required,
    Optional,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssertionRole {
    pub name: Box<str>,
    pub multiplicity: RoleMultiplicity,
    pub value_kinds: Box<[RoleValueKind]>,
    pub binding: Option<AssertionRoleBinding>,
}

impl AssertionRole {
    #[must_use]
    pub fn structural_slot(&self) -> StructuralSlot {
        self.binding
            .map_or(StructuralSlot::Qualifiers, |binding| binding.slot)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AssertionRoleBinding {
    pub slot: StructuralSlot,
    pub quantity_of: Option<SlotRole>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RelationProjection {
    pub relation_type: RelationTypeId,
    pub from_role: SlotRole,
    pub to_role: SlotRole,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssertionPredicateDef {
    pub id: PredicateId,
    pub key: Box<str>,
    pub description: Option<Box<str>>,
    pub aliases: Box<[Box<str>]>,
    pub roles: Box<[AssertionRole]>,
    pub kinds: Box<[AssertionKind]>,
    pub relation: Option<RelationProjection>,
}

/// Caps supplied by the effective-schema reservation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SchemaViewLimits {
    pub max_entries: usize,
    pub max_text_bytes: usize,
}

impl SchemaViewLimits {
    fn charge_entries(&mut self, count: usize) -> Result<(), DerivationError> {
        self.max_entries = self
            .max_entries
            .checked_sub(count)
            .ok_or(DerivationError::SchemaLimit)?;
        Ok(())
    }

    fn charge_text(&mut self, text: &str) -> Result<(), DerivationError> {
        self.max_text_bytes = self
            .max_text_bytes
            .checked_sub(text.len())
            .ok_or(DerivationError::SchemaLimit)?;
        if text.trim().is_empty() {
            return Err(DerivationError::SchemaShape);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssertionSchema {
    generation: SchemaGenerationId,
    labels: DetectionLabels,
    predicates: Box<[AssertionPredicateDef]>,
}

impl AssertionSchema {
    pub fn new(
        generation: SchemaGenerationId,
        groups: Box<[DetectionLabelGroup]>,
        mut predicates: Box<[AssertionPredicateDef]>,
        mut limits: SchemaViewLimits,
    ) -> Result<Self, DerivationError> {
        limits.charge_entries(groups.len())?;
        limits.charge_entries(predicates.len())?;
        let mut by_ordinal = Vec::new();
        for (group_index, group) in groups.iter().enumerate() {
            limits.charge_text(&group.key)?;
            limits.charge_entries(group.labels.len())?;
            if group.labels.is_empty() {
                return Err(DerivationError::SchemaShape);
            }
            for (label_index, label) in group.labels.iter().enumerate() {
                limits.charge_text(&label.key)?;
                limits.charge_text(&label.prompt)?;
                if usize::from(label.id.0) != by_ordinal.len()
                    || (label.entity_type.is_some() && group.kind != LabelGroupKind::Entity)
                {
                    return Err(DerivationError::SchemaShape);
                }
                by_ordinal.push((group_index, label_index));
            }
        }
        predicates.sort_unstable_by_key(|predicate| predicate.id);
        if predicates.windows(2).any(|pair| pair[0].id == pair[1].id) {
            return Err(DerivationError::SchemaShape);
        }
        for predicate in &predicates {
            predicate.check_view(&mut limits)?;
        }
        Ok(Self {
            generation,
            labels: DetectionLabels {
                groups,
                by_ordinal: by_ordinal.into_boxed_slice(),
            },
            predicates,
        })
    }

    #[must_use]
    pub const fn schema_generation_id(&self) -> SchemaGenerationId {
        self.generation
    }

    #[must_use]
    pub const fn detection_labels(&self) -> &DetectionLabels {
        &self.labels
    }

    #[must_use]
    pub fn predicates(&self) -> &[AssertionPredicateDef] {
        &self.predicates
    }

    #[must_use]
    pub fn predicate(&self, id: PredicateId) -> Option<&AssertionPredicateDef> {
        let index = self
            .predicates
            .binary_search_by_key(&id, |predicate| predicate.id)
            .ok()?;
        self.predicates.get(index)
    }
}

impl AssertionPredicateDef {
    #[must_use]
    pub fn role(&self, ordinal: SlotRole) -> Option<&AssertionRole> {
        self.roles.get(usize::from(ordinal.ordinal()))
    }

    fn check_view(&self, limits: &mut SchemaViewLimits) -> Result<(), DerivationError> {
        limits.charge_text(&self.key)?;
        if let Some(description) = &self.description {
            limits.charge_text(description)?;
        }
        limits.charge_entries(self.aliases.len())?;
        for alias in &self.aliases {
            limits.charge_text(alias)?;
        }
        limits.charge_entries(self.roles.len())?;
        limits.charge_entries(self.kinds.len())?;
        if self.roles.is_empty() || self.roles.len() > usize::from(u16::MAX) + 1 {
            return Err(DerivationError::SchemaShape);
        }
        if let Some(relation) = self.relation {
            if relation.from_role == relation.to_role
                || usize::from(relation.from_role.ordinal()) >= self.roles.len()
                || usize::from(relation.to_role.ordinal()) >= self.roles.len()
            {
                return Err(DerivationError::SchemaShape);
            }
        }
        for (index, role) in self.roles.iter().enumerate() {
            limits.charge_text(&role.name)?;
            limits.charge_entries(role.value_kinds.len())?;
            if role.value_kinds.is_empty()
                || role.binding.is_some_and(|binding| {
                    binding.slot == StructuralSlot::About
                        || binding.quantity_of.is_some_and(|of| {
                            binding.slot != StructuralSlot::Quantity
                                || usize::from(of.ordinal()) == index
                                || self.role(of).is_none()
                        })
                })
            {
                return Err(DerivationError::SchemaShape);
            }
            for kind in &role.value_kinds {
                if let RoleValueKind::Enum(variants) = kind {
                    limits.charge_entries(variants.len())?;
                    for variant in variants {
                        limits.charge_text(variant)?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct DerivationAttemptContext {
    key: DerivationKey,
    source_revision: NonZeroU64,
    source: Option<SourceContext>,
    ingested_at: IngestedAt,
    schema: Arc<AssertionSchema>,
    known: crate::nodes::KnownProperties,
    relations: crate::nodes::KnownRelations,
    entities: crate::nodes::KnownEntities,
    preceding: crate::nodes::PrecedingTurns,
}

impl DerivationAttemptContext {
    pub fn new(
        key: DerivationKey,
        source_revision: u64,
        source: Option<SourceContext>,
        ingested_at: IngestedAt,
        schema: Arc<AssertionSchema>,
    ) -> Result<Self, DerivationError> {
        Ok(Self {
            key,
            source_revision: check_source_revision(source_revision)?,
            source,
            ingested_at,
            schema,
            known: crate::nodes::KnownProperties::default(),
            relations: crate::nodes::KnownRelations::default(),
            entities: crate::nodes::KnownEntities::default(),
            preceding: crate::nodes::PrecedingTurns::default(),
        })
    }

    /// The attempt with the single-valued properties the space records for
    /// the referents the memory names, offered to its composition.
    #[must_use]
    pub fn with_known_properties(mut self, known: crate::nodes::KnownProperties) -> Self {
        self.known = known;
        self
    }

    /// The single-valued properties offered to the memory's composition.
    #[must_use]
    pub const fn known_properties(&self) -> &crate::nodes::KnownProperties {
        &self.known
    }

    /// The attempt with the open relations the space records for the
    /// referents the memory names, offered to its composition.
    #[must_use]
    pub fn with_known_relations(mut self, relations: crate::nodes::KnownRelations) -> Self {
        self.relations = relations;
        self
    }

    /// The open relations offered to the memory's composition.
    #[must_use]
    pub const fn known_relations(&self) -> &crate::nodes::KnownRelations {
        &self.relations
    }

    /// The attempt with the entities the space records that the memory may
    /// name, offered to its composition.
    #[must_use]
    pub fn with_known_entities(mut self, entities: crate::nodes::KnownEntities) -> Self {
        self.entities = entities;
        self
    }

    /// The entities offered to the memory's composition.
    #[must_use]
    pub const fn known_entities(&self) -> &crate::nodes::KnownEntities {
        &self.entities
    }

    /// The attempt with the earlier turns of the memory's session, offered
    /// to its composition as context for its references.
    #[must_use]
    pub fn with_preceding_turns(mut self, preceding: crate::nodes::PrecedingTurns) -> Self {
        self.preceding = preceding;
        self
    }

    /// The earlier turns of the memory's session offered to its composition.
    #[must_use]
    pub const fn preceding_turns(&self) -> &crate::nodes::PrecedingTurns {
        &self.preceding
    }

    /// The memory's recorded ingestion time, identical on every replay of its write.
    #[must_use]
    pub const fn ingested_at(&self) -> IngestedAt {
        self.ingested_at
    }

    /// The time a cited span's relative expressions resolve against.
    #[must_use]
    pub fn reference_time_for(&self, citation: crate::time::Span) -> Option<ReferenceTime> {
        ReferenceTime::for_citation(self.source.as_ref(), self.ingested_at, citation)
    }

    #[must_use]
    pub const fn key(&self) -> DerivationKey {
        self.key
    }

    #[must_use]
    pub const fn source_revision(&self) -> u64 {
        self.source_revision.get()
    }

    #[must_use]
    pub const fn source_context(&self) -> Option<&SourceContext> {
        self.source.as_ref()
    }

    #[must_use]
    pub fn schema(&self) -> &AssertionSchema {
        &self.schema
    }

    #[must_use]
    pub fn schema_generation_id(&self) -> SchemaGenerationId {
        self.schema().schema_generation_id()
    }
}

fn check_source_revision(source_revision: u64) -> Result<NonZeroU64, DerivationError> {
    NonZeroU64::new(source_revision).ok_or(DerivationError::ZeroSourceRevision)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum DerivationError {
    #[error("derivation generations start at one")]
    ZeroGeneration,
    #[error("derivation generation exhausted")]
    GenerationExhausted,
    #[error("derivation requires a live memory ID")]
    InvalidMemory,
    #[error("derivation requires a recorded source revision")]
    ZeroSourceRevision,
    #[error("active schema view exceeds its reservation")]
    SchemaLimit,
    #[error("invalid active schema view shape")]
    SchemaShape,
    #[error("{rows} has {count} rows, above the limit of {limit}")]
    Limit {
        rows: &'static str,
        count: usize,
        limit: usize,
    },
    #[error("{0} lists rows its stored total disagrees with")]
    ListedTotal(&'static str),
    #[error("opened roles are not in ordinal and path order")]
    OpenedOrder,
    #[error("duplicate candidate ordinal {0}")]
    DuplicateOrdinal(u32),
    #[error("finding {0:?} has a nonfinite score")]
    InvalidScore(SpanId),
    #[error("finding IDs must follow distinct spans in source and label order")]
    FindingOrder,
    #[error("finding {0:?} uses an undeclared label")]
    UnknownLabel(SpanId),
    #[error("finding {id:?} has an invalid citation")]
    FindingCitation {
        id: SpanId,
        #[source]
        cause: crate::time::SpanError,
    },
    #[error("a later derivation stage ran before its prerequisite completed")]
    StageOrder,
    #[error("compose receipt must partition all detection findings into used and unused IDs")]
    FindingPartition,
    #[error("compose window failures must be distinct and in source order")]
    ComposeWindowOrder,
    #[error("admission disposition disagrees with compose outcome at ordinal {0}")]
    CandidateDisposition(u32),
    #[error("admission does not account for every composed ordinal")]
    CandidateCount,
    #[error("slot downgrade has no decoded candidate at ordinal {0} or repeats a filler")]
    SlotDowngrade(u32),
    #[error("an assertion set requires three completed stages")]
    IncompleteReceipt,
    #[error("admission diagnostic does not match an admitted candidate at ordinal {0}")]
    AdmissionDiagnostic(u32),
    #[error("assertion rows do not match the admitted dispositions")]
    AssertionCount,
    #[error("assertion at ordinal {0} does not match its admitted ID and set scope")]
    AssertionMembership(u32),
}

fn check_count(rows: &'static str, count: usize, limit: usize) -> Result<(), DerivationError> {
    if count > limit {
        return Err(DerivationError::Limit { rows, count, limit });
    }
    Ok(())
}

fn sort_ordinals<T>(rows: &mut [T], ordinal: impl Fn(&T) -> u32) -> Result<(), DerivationError> {
    rows.sort_unstable_by_key(&ordinal);
    if let Some(pair) = rows
        .windows(2)
        .find(|pair| ordinal(&pair[0]) == ordinal(&pair[1]))
    {
        return Err(DerivationError::DuplicateOrdinal(ordinal(&pair[0])));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DetectFailure {
    Deferred,
    Deadline,
    /// No detector could run: none is configured for the shard, or the
    /// classifier failed in a way another attempt may not repeat.
    Unavailable,
    InvalidOutput,
    LimitExceeded,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ComposeFailure {
    Deferred,
    Deadline,
    /// The provider refused the request in a way no retry can change: a
    /// rejected or absent key, no balance, or a request it will not serve.
    ProviderRefused,
    /// The provider failed transiently: a server error, a transport fault or
    /// an interrupted stream. Another attempt may succeed.
    Unavailable,
    /// The provider served a reply that cannot be read as a composition: it
    /// is not a document of the response shape. The window is a pipeline
    /// failure, distinct from a readable composition whose roles stay open.
    InvalidOutput,
    LimitExceeded,
    /// The provider served the call, but the model declined the text or
    /// answered with nothing. The window is answered with no facts and
    /// recorded as declined; its memory settles.
    Declined,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ComposeWindowFailure {
    pub window: u32,
    pub span: crate::time::Span,
    pub reason: ComposeFailure,
}

fn check_window_failures(failures: &[ComposeWindowFailure]) -> Result<(), DerivationError> {
    check_count(
        "compose window failures",
        failures.len(),
        MAX_COMPOSE_WINDOWS + 1,
    )?;
    if failures
        .last()
        .is_some_and(|row| row.window > FOLLOWUP_COMPOSE_WINDOW)
        || failures.windows(2).any(|rows| {
            rows[0].window >= rows[1].window
                || (rows[1].window != FOLLOWUP_COMPOSE_WINDOW
                    && rows[0].span.end() > rows[1].span.start())
        })
    {
        return Err(DerivationError::ComposeWindowOrder);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmitFailure {
    Deferred,
    Deadline,
    StaleAttempt,
    OwnerRefused,
}

/// What another attempt can do about a failed derivation stage. Every stage
/// failure has exactly one class; the extraction worker retries by it and the
/// owner names a settled failure's cause by it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FailureClass {
    /// The stage did not run to a verdict under backpressure; the attempt is
    /// not spent.
    Deferred,
    /// Another attempt may succeed; it spends one attempt of the budget.
    Retryable,
    /// The provider refused the call; every attempt would be refused.
    ProviderRefused,
    /// The input cannot be derived as given; every attempt would fail.
    InvalidInput,
}

impl FailureClass {
    /// Whether another attempt would repeat the failure.
    pub fn is_terminal(self) -> bool {
        match self {
            Self::Deferred | Self::Retryable => false,
            Self::ProviderRefused | Self::InvalidInput => true,
        }
    }
}

impl DetectFailure {
    pub fn class(self) -> FailureClass {
        match self {
            Self::Deferred => FailureClass::Deferred,
            Self::Deadline | Self::Unavailable | Self::InvalidOutput => FailureClass::Retryable,
            Self::LimitExceeded => FailureClass::InvalidInput,
        }
    }
}

impl ComposeFailure {
    pub fn class(self) -> FailureClass {
        match self {
            Self::Deferred => FailureClass::Deferred,
            Self::Deadline | Self::Unavailable | Self::InvalidOutput => FailureClass::Retryable,
            Self::ProviderRefused => FailureClass::ProviderRefused,
            Self::LimitExceeded | Self::Declined => FailureClass::InvalidInput,
        }
    }
}

impl AdmitFailure {
    pub fn class(self) -> FailureClass {
        match self {
            Self::Deferred => FailureClass::Deferred,
            Self::Deadline => FailureClass::Retryable,
            Self::StaleAttempt | Self::OwnerRefused => FailureClass::InvalidInput,
        }
    }
}

#[cfg(test)]
mod failure_class_tests {
    use super::{AdmitFailure, ComposeFailure, DetectFailure, FailureClass};

    /// Each table names every variant through an exhaustive match, so a new
    /// variant does not compile until it is classified here.
    #[test]
    fn every_stage_failure_has_its_class() {
        use FailureClass::{Deferred, InvalidInput, ProviderRefused, Retryable};

        for failure in [
            DetectFailure::Deferred,
            DetectFailure::Deadline,
            DetectFailure::Unavailable,
            DetectFailure::InvalidOutput,
            DetectFailure::LimitExceeded,
        ] {
            let expected = match failure {
                DetectFailure::Deferred => Deferred,
                DetectFailure::Deadline => Retryable,
                DetectFailure::Unavailable => Retryable,
                DetectFailure::InvalidOutput => Retryable,
                DetectFailure::LimitExceeded => InvalidInput,
            };
            assert_eq!(failure.class(), expected, "{failure:?}");
        }
        for failure in [
            ComposeFailure::Deferred,
            ComposeFailure::Deadline,
            ComposeFailure::ProviderRefused,
            ComposeFailure::Unavailable,
            ComposeFailure::InvalidOutput,
            ComposeFailure::LimitExceeded,
            ComposeFailure::Declined,
        ] {
            let expected = match failure {
                ComposeFailure::Deferred => Deferred,
                ComposeFailure::Deadline => Retryable,
                ComposeFailure::ProviderRefused => ProviderRefused,
                ComposeFailure::Unavailable => Retryable,
                ComposeFailure::InvalidOutput => Retryable,
                ComposeFailure::LimitExceeded => InvalidInput,
                ComposeFailure::Declined => InvalidInput,
            };
            assert_eq!(failure.class(), expected, "{failure:?}");
        }
        for failure in [
            AdmitFailure::Deferred,
            AdmitFailure::Deadline,
            AdmitFailure::StaleAttempt,
            AdmitFailure::OwnerRefused,
        ] {
            let expected = match failure {
                AdmitFailure::Deferred => Deferred,
                AdmitFailure::Deadline => Retryable,
                AdmitFailure::StaleAttempt => InvalidInput,
                AdmitFailure::OwnerRefused => InvalidInput,
            };
            assert_eq!(failure.class(), expected, "{failure:?}");
        }
        for (class, terminal) in [
            (Deferred, false),
            (Retryable, false),
            (ProviderRefused, true),
            (InvalidInput, true),
        ] {
            assert_eq!(class.is_terminal(), terminal, "{class:?}");
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmissionReason {
    ComposeRejected(ComposeReason),
    InvalidCitation,
    InvalidReference,
    CyclicReference,
    InvalidRoleShape,
    IncompatibleValue,
    InvalidAssertion,
    DuplicateIdentity,
    OutOfScopeReference,
    StaleReference,
    InvalidLink,
    InvalidTimeAnchor,
    InvalidQuantityReference,
    /// Two entity-valued roles of the fact bind the same entity from the
    /// same cited words: the fact relates a mention to itself and states
    /// nothing, so it is refused and never stored. Distinct mentions of one
    /// entity are a reflexive fact and are kept.
    /// - Ledger "Halvorsen Freight invoiced Halvorsen Freight", subject and
    ///   recipient both citing the first "Halvorsen Freight" → refused; each
    ///   citing its own mention → kept.
    /// - Ward note "Okafor blamed herself", subject and object both citing
    ///   "Okafor" → refused; the object citing "herself" → kept.
    SelfRelation,
}

impl AdmissionReason {
    /// Whether the refusal is of a well-formed fact that states nothing; such
    /// a fact counts with the facts refused when composed.
    #[must_use]
    pub const fn refuses_fact(self) -> bool {
        matches!(self, Self::SelfRelation)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum AdmissionDiagnosticKind {
    StringifiedFieldRepaired,
    QuoteNormalized,
    MissingFactLink,
    AmbiguousFactLink,
    SelfFactLink,
    InvalidFactLink,
    DeclaredRoleMismatch,
    DeclaredValueMismatch,
    MissingTimeAnchor,
    UnresolvedTimeAnchor,
    SlotQuoteNotFound,
    SlotQuoteAmbiguous,
    /// The proposed time value is not EDTF this time model accepts; the fact keeps its
    /// time as cited text with an unknown value.
    TimeInvalidEdtf,
    /// The proposed precision or anchor explanation contradicts the value; the fact keeps
    /// its time as cited text with an unknown value.
    TimePrecisionMismatch,
    /// A stated duration disagrees with the proposed range; the fact keeps its time as
    /// cited text with an unknown value.
    TimeDurationMismatch,
    /// An actual fact is dated after the source reference time; the fact keeps its time
    /// as cited text with an unknown value.
    TimeActualAfterCreatedAt,
    /// A planned range crosses the source reference time; the fact keeps its time as
    /// cited text with an unknown value.
    TimeUnsplitRange,
    /// A date stated without a year took its year from the source reference time, as the
    /// nearest occurrence on the side the fact's modality allows.
    TimeYearFromReference,
    /// A participant value the composer supplied without a quote names nothing
    /// the memory or its source says (a placeholder or a note such as
    /// "unknown", "unspecified" or "(inferred)"); the fact keeps its other
    /// fillers and omits this one.
    /// - Clinical note "Blood pressure 150/95." with subject value
    ///   `Patient (inferred)` → the reading is kept without a subject.
    /// - Ticket "Rolled back at 10:05." with subject value `unspecified
    ///   initiator` → the rollback is kept without a subject.
    UngroundedValue,
    /// The fact is the value or alternative another fact of the memory
    /// replaces or corrects (the target of its `instead_of` or `corrects`
    /// link), yet it was composed as affirmed; it is kept as denied, so it
    /// never stands as a value the subject holds.
    /// - Clinical note "Give 5 mg instead of 10 mg." with `10 mg` affirmed →
    ///   `10 mg` is kept with negative polarity.
    /// - Ticket "Deploy from main, not from the release branch." with the
    ///   release branch affirmed → the release branch is kept denied.
    ReplacedValueDenied,
    /// A role's designation carried a field that canonicalization dropped
    /// and the fact is kept: a blank field, one spelled nowhere the role may
    /// cite it from, or one the role's label does not keep (a name or a
    /// description on an agent of the utterance, a name on a description).
    /// - Chat "I moved to Lisbon" by Velk, `I` labelled speaker and named
    ///   `Velk` → the creator moved; the name is ignored.
    /// - Manual "You must reset the valve", `You` labelled reader and
    ///   described as `operator` → the declared audience group; the
    ///   description is ignored.
    /// - Chat "Priya booked it", `Priya` named `Priya Raman`, spelled
    ///   nowhere → the role is named `Priya`; the name is ignored.
    AgentDesignationIgnored,
    /// The proposed recurrence rule is not an RFC 5545 rule; the fact's time
    /// keeps its cited text and value without a rule.
    TimeInvalidRecurrence,
    /// A repeating fact's time named one calendar date; the date is dropped,
    /// since a repeating time is never one of its occurrences, and the time
    /// keeps its cited text and its rule.
    /// - Team calendar "Design review is on the first Monday of each month"
    ///   dated 2026-12-21 → the time keeps `FREQ=MONTHLY;BYDAY=1MO` and no date.
    /// - Ward note "Physio every Monday" dated with one Monday → the time
    ///   keeps `FREQ=WEEKLY;BYDAY=MO` and no date.
    TimeRecurringPoint,
    /// A role's claim that its words name another filler of its fact names
    /// no single filler (no role of that label, several, the role itself or
    /// a plural one), or its words are not quoted or not name-sized; the
    /// claim is dropped and the fact kept.
    /// - Ops ticket "db-7, which ops call Bluebird", claim naming a role the
    ///   fact does not have → dropped.
    SameAsMalformed,
    /// A role's claim that its words name another filler of its fact names
    /// a filler that bound no entity (a value, an amount, words kept open);
    /// the claim is dropped and the fact kept.
    /// - Lab note "the reading, logged as R-4, was high", claim naming the
    ///   reading's value → dropped.
    SameAsNoEntity,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdmissionDiagnostic {
    pub ordinal: u32,
    pub kind: AdmissionDiagnosticKind,
    pub path: Option<FactFieldPath>,
}

impl AdmissionDiagnosticKind {
    pub const fn is_repair(self) -> bool {
        matches!(
            self,
            Self::StringifiedFieldRepaired
                | Self::QuoteNormalized
                | Self::SlotQuoteNotFound
                | Self::SlotQuoteAmbiguous
                | Self::TimeInvalidEdtf
                | Self::TimePrecisionMismatch
                | Self::TimeDurationMismatch
                | Self::TimeActualAfterCreatedAt
                | Self::TimeUnsplitRange
                | Self::TimeYearFromReference
                | Self::UngroundedValue
                | Self::ReplacedValueDenied
                | Self::AgentDesignationIgnored
                | Self::TimeInvalidRecurrence
                | Self::TimeRecurringPoint
                | Self::SameAsMalformed
                | Self::SameAsNoEntity
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DowngradeReason {
    MissingEntityEvidence,
    IncompatibleEntityEvidence,
    UnresolvedEntity,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlotDowngrade {
    pub ordinal: u32,
    pub slot: StructuralSlot,
    pub filler: u16,
    pub reason: DowngradeReason,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StageState<T, E> {
    NotRun,
    Failed(E),
    Completed(T),
}

pub type DetectReceipt = StageState<DetectFindings, DetectFailure>;
pub type ComposeReceipt = StageState<ComposeRows, ComposeFailure>;
pub type AdmitReceipt = StageState<AdmitRows, AdmitFailure>;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ComposeDisposition {
    Decoded,
    Rejected(ComposeReason),
    Refused(ComposeRefusal),
}

impl ComposeDisposition {
    pub const fn refusal(&self) -> Option<&ComposeRefusal> {
        match self {
            Self::Refused(refusal) => Some(refusal),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComposeReceiptRow {
    pub ordinal: u32,
    pub outcome: ComposeDisposition,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComposeRows {
    used: Box<[SpanId]>,
    unused: Box<[SpanId]>,
    outcomes: Box<[ComposeReceiptRow]>,
    window_failures: Box<[ComposeWindowFailure]>,
    opened: Listed<OpenedRole>,
}

impl ComposeRows {
    /// The compose rows: every finding partitioned into used and unused, and
    /// one outcome per composed ordinal. The first
    /// [`MAX_RECEIPT_LISTED_ROWS`] refusals that keep words keep them; every
    /// later refusal keeps its reason, path and detail without words.
    ///
    /// # Errors
    ///
    /// [`DerivationError::Limit`] above [`MAX_DETECTED_SPANS`] findings or
    /// [`MAX_DERIVATION_CANDIDATES`] outcomes, and the partition, ordinal or
    /// disposition error the rows break.
    pub fn new(
        mut used: Vec<SpanId>,
        mut unused: Vec<SpanId>,
        mut outcomes: Vec<ComposeReceiptRow>,
    ) -> Result<Self, DerivationError> {
        check_count(
            "finding uses",
            used.len().saturating_add(unused.len()),
            MAX_DETECTED_SPANS,
        )?;
        check_count(
            "compose outcomes",
            outcomes.len(),
            MAX_DERIVATION_CANDIDATES,
        )?;
        used.sort_unstable();
        unused.sort_unstable();
        sort_ordinals(&mut outcomes, |row| row.ordinal)?;
        check_finding_partition(&used, &unused)?;
        if let Some(row) = outcomes
            .iter()
            .find(|row| matches!(row.outcome, ComposeDisposition::Rejected(_)))
        {
            return Err(DerivationError::CandidateDisposition(row.ordinal));
        }
        let mut worded = 0;
        for row in &mut outcomes {
            if let ComposeDisposition::Refused(refusal) = &mut row.outcome {
                if refusal.has_words() {
                    if worded < MAX_RECEIPT_LISTED_ROWS {
                        worded += 1;
                    } else {
                        *refusal = refusal.clone().without_words();
                    }
                }
            }
        }
        Ok(Self {
            used: used.into_boxed_slice(),
            unused: unused.into_boxed_slice(),
            outcomes: outcomes.into_boxed_slice(),
            window_failures: Box::default(),
            opened: Listed::default(),
        })
    }

    fn check_findings(&self, findings: &DetectFindings) -> Result<(), DerivationError> {
        if self.used.len() + self.unused.len() != findings.as_slice().len() {
            return Err(DerivationError::FindingPartition);
        }
        Ok(())
    }

    #[must_use]
    pub fn used(&self) -> &[SpanId] {
        &self.used
    }

    #[must_use]
    pub fn unused(&self) -> &[SpanId] {
        &self.unused
    }

    #[must_use]
    pub fn outcomes(&self) -> &[ComposeReceiptRow] {
        &self.outcomes
    }

    pub fn with_window_failures(
        mut self,
        failures: Box<[ComposeWindowFailure]>,
    ) -> Result<Self, DerivationError> {
        check_window_failures(&failures)?;
        self.window_failures = failures;
        Ok(self)
    }

    #[must_use]
    pub fn window_failures(&self) -> &[ComposeWindowFailure] {
        &self.window_failures
    }

    /// These rows with the referring roles their decoded facts kept open,
    /// ordered by ordinal and role path: the first
    /// [`MAX_RECEIPT_LISTED_ROWS`] listed, every one counted. Only a decoded
    /// row keeps a role open, and each role is opened once.
    ///
    /// # Errors
    ///
    /// [`DerivationError::CandidateDisposition`] for a role of a row that is
    /// not decoded, [`DerivationError::DuplicateOrdinal`] for a role opened
    /// twice.
    pub fn with_opened(mut self, mut opened: Vec<OpenedRole>) -> Result<Self, DerivationError> {
        opened.sort_unstable_by_key(|role| (role.ordinal, role.opening.path()));
        self.check_opened(&opened)?;
        self.opened = Listed::keep(opened, "opened roles")?;
        Ok(self)
    }

    /// These rows with the opened roles and their total exactly as a receipt
    /// stored them.
    ///
    /// # Errors
    ///
    /// The error [`Self::with_opened`] reports for the listed roles, and the
    /// error [`Listed::stored`] reports for their total.
    pub fn with_stored_opened(
        mut self,
        opened: Vec<OpenedRole>,
        total: u32,
    ) -> Result<Self, DerivationError> {
        if opened.windows(2).any(|pair| {
            (pair[0].ordinal, pair[0].opening.path()) > (pair[1].ordinal, pair[1].opening.path())
        }) {
            return Err(DerivationError::OpenedOrder);
        }
        self.check_opened(&opened)?;
        self.opened = Listed::stored(opened, total, "opened roles")?;
        Ok(self)
    }

    fn check_opened(&self, opened: &[OpenedRole]) -> Result<(), DerivationError> {
        for pair in opened.windows(2) {
            if pair[0].ordinal == pair[1].ordinal
                && pair[0].opening.path() == pair[1].opening.path()
            {
                return Err(DerivationError::DuplicateOrdinal(pair[0].ordinal));
            }
        }
        if let Some(role) = opened.iter().find(|role| {
            !self.outcomes.iter().any(|row| {
                row.ordinal == role.ordinal && row.outcome == ComposeDisposition::Decoded
            })
        }) {
            return Err(DerivationError::CandidateDisposition(role.ordinal));
        }
        Ok(())
    }

    /// The referring roles decoded facts kept open, by ordinal and path: the
    /// listed ones and the count of all of them.
    #[must_use]
    pub fn opened(&self) -> &Listed<OpenedRole> {
        &self.opened
    }
}

fn check_finding_partition(used: &[SpanId], unused: &[SpanId]) -> Result<(), DerivationError> {
    let mut used_ids = used.iter().copied().peekable();
    let mut unused_ids = unused.iter().copied().peekable();
    for ordinal in 0..used.len() + unused.len() {
        if used_ids.peek().is_some_and(|id| id.0 as usize == ordinal) {
            used_ids.next();
        } else if unused_ids.peek().is_some_and(|id| id.0 as usize == ordinal) {
            unused_ids.next();
        } else {
            return Err(DerivationError::FindingPartition);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmissionDisposition {
    Admitted(AssertionId),
    Dropped(AdmissionReason),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdmitReceiptRow {
    pub ordinal: u32,
    pub disposition: AdmissionDisposition,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AdmitRows {
    outcomes: Box<[AdmitReceiptRow]>,
    downgrades: Box<[SlotDowngrade]>,
    diagnostics: Listed<AdmissionDiagnostic>,
}

impl AdmitRows {
    /// The admission rows: one outcome per composed ordinal, its slot
    /// downgrades, and its diagnostics ordered by ordinal, kind and path, the
    /// first [`MAX_RECEIPT_LISTED_ROWS`] listed and every one counted.
    ///
    /// # Errors
    ///
    /// [`DerivationError::Limit`] above [`MAX_DERIVATION_CANDIDATES`]
    /// outcomes or [`MAX_SLOT_DOWNGRADES`] downgrades, and the ordinal,
    /// downgrade or diagnostic error the rows break.
    pub fn new(
        mut outcomes: Vec<AdmitReceiptRow>,
        mut downgrades: Vec<SlotDowngrade>,
        mut diagnostics: Vec<AdmissionDiagnostic>,
    ) -> Result<Self, DerivationError> {
        diagnostics.sort_by_key(|row| (row.ordinal, row.kind, row.path));
        Self::check(&mut outcomes, &mut downgrades, &diagnostics)?;
        Ok(Self {
            outcomes: outcomes.into_boxed_slice(),
            downgrades: downgrades.into_boxed_slice(),
            diagnostics: Listed::keep(diagnostics, "admission diagnostics")?,
        })
    }

    /// The admission rows with the diagnostics and their total exactly as a
    /// receipt stored them.
    ///
    /// # Errors
    ///
    /// The error [`Self::new`] reports for the rows, the error
    /// [`Listed::stored`] reports for the diagnostics' total, and
    /// [`DerivationError::AdmissionDiagnostic`] for diagnostics out of order.
    pub fn stored(
        mut outcomes: Vec<AdmitReceiptRow>,
        mut downgrades: Vec<SlotDowngrade>,
        diagnostics: Vec<AdmissionDiagnostic>,
        diagnostics_total: u32,
    ) -> Result<Self, DerivationError> {
        let key = |row: &AdmissionDiagnostic| (row.ordinal, row.kind, row.path);
        if let Some(pair) = diagnostics
            .windows(2)
            .find(|pair| key(&pair[0]) > key(&pair[1]))
        {
            return Err(DerivationError::AdmissionDiagnostic(pair[1].ordinal));
        }
        Self::check(&mut outcomes, &mut downgrades, &diagnostics)?;
        Ok(Self {
            outcomes: outcomes.into_boxed_slice(),
            downgrades: downgrades.into_boxed_slice(),
            diagnostics: Listed::stored(diagnostics, diagnostics_total, "admission diagnostics")?,
        })
    }

    /// Sorts `outcomes` and `downgrades` and checks them and `diagnostics`
    /// against each other.
    fn check(
        outcomes: &mut [AdmitReceiptRow],
        downgrades: &mut [SlotDowngrade],
        diagnostics: &[AdmissionDiagnostic],
    ) -> Result<(), DerivationError> {
        check_count(
            "admission outcomes",
            outcomes.len(),
            MAX_DERIVATION_CANDIDATES,
        )?;
        check_count("slot downgrades", downgrades.len(), MAX_SLOT_DOWNGRADES)?;
        sort_ordinals(outcomes, |row| row.ordinal)?;
        downgrades.sort_unstable_by_key(|row| (row.ordinal, row.filler));
        for pair in downgrades.windows(2) {
            if pair[0].ordinal == pair[1].ordinal && pair[0].filler == pair[1].filler {
                return Err(DerivationError::SlotDowngrade(pair[0].ordinal));
            }
        }
        for row in outcomes.iter() {
            if let AdmissionDisposition::Admitted(id) = row.disposition {
                if id.ordinal() != row.ordinal {
                    return Err(DerivationError::CandidateDisposition(row.ordinal));
                }
            }
        }
        for row in diagnostics {
            if row.kind.is_repair() && row.path.is_none() {
                return Err(DerivationError::AdmissionDiagnostic(row.ordinal));
            }
            let index = outcomes.binary_search_by_key(&row.ordinal, |outcome| outcome.ordinal);
            if !index.is_ok_and(|index| {
                row.kind.is_repair()
                    || (row.kind == AdmissionDiagnosticKind::InvalidFactLink
                        && row.path.is_some()
                        && matches!(
                            outcomes[index].disposition,
                            AdmissionDisposition::Dropped(
                                AdmissionReason::InvalidLink
                                    | AdmissionReason::InvalidReference
                                    | AdmissionReason::CyclicReference
                                    | AdmissionReason::StaleReference
                                    | AdmissionReason::OutOfScopeReference
                                    | AdmissionReason::InvalidQuantityReference
                            )
                        ))
                    || matches!(
                        outcomes[index].disposition,
                        AdmissionDisposition::Admitted(_)
                    )
            }) {
                return Err(DerivationError::AdmissionDiagnostic(row.ordinal));
            }
        }
        Ok(())
    }

    fn check_compose(&self, compose: &ComposeRows) -> Result<(), DerivationError> {
        if self.outcomes.len() != compose.outcomes.len() {
            return Err(DerivationError::CandidateCount);
        }
        for (composed, admitted) in compose.outcomes.iter().zip(&self.outcomes) {
            let disposition_matches = match (&composed.outcome, admitted.disposition) {
                (
                    ComposeDisposition::Refused(expected),
                    AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(actual)),
                ) => expected.reason() == actual,
                (
                    ComposeDisposition::Decoded,
                    AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(_)),
                )
                | (ComposeDisposition::Rejected(_) | ComposeDisposition::Refused(_), _) => false,
                (ComposeDisposition::Decoded, _) => true,
            };
            if composed.ordinal != admitted.ordinal || !disposition_matches {
                return Err(DerivationError::CandidateDisposition(composed.ordinal));
            }
        }
        let mut composed = compose.outcomes.iter().peekable();
        for downgrade in &self.downgrades {
            while composed
                .peek()
                .is_some_and(|row| row.ordinal < downgrade.ordinal)
            {
                composed.next();
            }
            if !composed.peek().is_some_and(|row| {
                row.ordinal == downgrade.ordinal && row.outcome == ComposeDisposition::Decoded
            }) {
                return Err(DerivationError::SlotDowngrade(downgrade.ordinal));
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn outcomes(&self) -> &[AdmitReceiptRow] {
        &self.outcomes
    }

    #[must_use]
    pub fn downgrades(&self) -> &[SlotDowngrade] {
        &self.downgrades
    }

    /// The admission diagnostics: the listed ones and the count of all of
    /// them.
    #[must_use]
    pub fn diagnostics(&self) -> &Listed<AdmissionDiagnostic> {
        &self.diagnostics
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DerivationReceipt {
    detect: DetectReceipt,
    compose: ComposeReceipt,
    admit: AdmitReceipt,
    failed_compose_windows: Box<[ComposeWindowFailure]>,
}

impl DerivationReceipt {
    pub fn new(
        detect: DetectReceipt,
        compose: ComposeReceipt,
        admit: AdmitReceipt,
    ) -> Result<Self, DerivationError> {
        match (&compose, &admit) {
            (StageState::Completed(outcomes), admit) => {
                match &detect {
                    StageState::Completed(findings) => outcomes.check_findings(findings)?,
                    _ if !outcomes.used().is_empty() || !outcomes.unused().is_empty() => {
                        return Err(DerivationError::StageOrder);
                    }
                    _ => {}
                }
                if let StageState::Completed(dispositions) = admit {
                    dispositions.check_compose(outcomes)?;
                }
            }
            (_, StageState::NotRun) => {}
            _ => return Err(DerivationError::StageOrder),
        }
        Ok(Self {
            detect,
            compose,
            admit,
            failed_compose_windows: Box::default(),
        })
    }

    #[must_use]
    pub const fn detect(&self) -> &DetectReceipt {
        &self.detect
    }

    #[must_use]
    pub const fn compose(&self) -> &ComposeReceipt {
        &self.compose
    }

    #[must_use]
    pub const fn admit(&self) -> &AdmitReceipt {
        &self.admit
    }

    pub fn with_failed_compose_windows(
        mut self,
        failures: Box<[ComposeWindowFailure]>,
    ) -> Result<Self, DerivationError> {
        if !matches!(self.compose, StageState::Failed(_)) {
            return Err(DerivationError::StageOrder);
        }
        check_window_failures(&failures)?;
        self.failed_compose_windows = failures;
        Ok(self)
    }

    #[must_use]
    pub fn compose_window_failures(&self) -> &[ComposeWindowFailure] {
        match &self.compose {
            StageState::Completed(rows) => rows.window_failures(),
            _ => &self.failed_compose_windows,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AdmittedAssertions(Box<[Assertion]>);

impl AdmittedAssertions {
    fn new(
        key: DerivationKey,
        schema_generation_id: SchemaGenerationId,
        mut assertions: Vec<Assertion>,
        admission: &AdmitRows,
    ) -> Result<Self, DerivationError> {
        check_count("assertions", assertions.len(), MAX_DERIVATION_CANDIDATES)?;
        sort_ordinals(&mut assertions, Assertion::id)?;
        let mut expected = assertions.iter();
        for row in admission.outcomes() {
            if let AdmissionDisposition::Admitted(id) = row.disposition {
                let assertion = expected.next().ok_or(DerivationError::AssertionCount)?;
                if id != key.assertion_id(assertion.id())
                    || assertion.schema_generation() != schema_generation_id
                {
                    return Err(DerivationError::AssertionMembership(row.ordinal));
                }
            }
        }
        if expected.next().is_some() {
            return Err(DerivationError::AssertionCount);
        }
        Ok(Self(assertions.into_boxed_slice()))
    }

    #[must_use]
    pub fn as_slice(&self) -> &[Assertion] {
        &self.0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AssertionSetRows {
    key: DerivationKey,
    source_revision: NonZeroU64,
    schema_generation_id: SchemaGenerationId,
    assertions: AdmittedAssertions,
    receipt: DerivationReceipt,
}

impl AssertionSetRows {
    pub fn new(
        key: DerivationKey,
        source_revision: u64,
        schema_generation_id: SchemaGenerationId,
        assertions: Vec<Assertion>,
        receipt: DerivationReceipt,
    ) -> Result<Self, DerivationError> {
        let source_revision = check_source_revision(source_revision)?;
        let StageState::Completed(admission) = receipt.admit() else {
            return Err(DerivationError::IncompleteReceipt);
        };
        let assertions = AdmittedAssertions::new(key, schema_generation_id, assertions, admission)?;
        Ok(Self {
            key,
            source_revision,
            schema_generation_id,
            assertions,
            receipt,
        })
    }

    #[must_use]
    pub const fn key(&self) -> DerivationKey {
        self.key
    }

    #[must_use]
    pub const fn source_revision(&self) -> u64 {
        self.source_revision.get()
    }

    #[must_use]
    pub const fn schema_generation_id(&self) -> SchemaGenerationId {
        self.schema_generation_id
    }

    #[must_use]
    pub fn assertions(&self) -> &[Assertion] {
        self.assertions.as_slice()
    }

    pub fn rows(&self) -> impl ExactSizeIterator<Item = AssertionRowRef<'_>> + '_ {
        self.assertions().iter().map(|assertion| AssertionRowRef {
            id: self.key.assertion_id(assertion.id()),
            schema_generation_id: self.schema_generation_id,
            assertion,
        })
    }

    #[must_use]
    pub const fn receipt(&self) -> &DerivationReceipt {
        &self.receipt
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AssertionRowRef<'a> {
    id: AssertionId,
    schema_generation_id: SchemaGenerationId,
    assertion: &'a Assertion,
}

impl<'a> AssertionRowRef<'a> {
    #[must_use]
    pub const fn id(self) -> AssertionId {
        self.id
    }

    #[must_use]
    pub const fn schema_generation_id(self) -> SchemaGenerationId {
        self.schema_generation_id
    }

    #[must_use]
    pub const fn assertion(self) -> &'a Assertion {
        self.assertion
    }
}
