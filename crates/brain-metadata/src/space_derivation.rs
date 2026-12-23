//! Exact-space publication of assertion sets and authored graph writes.

use crate::facet::HoldsPredicate;
use crate::StatementWriteTransaction;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use brain_core::derivation_timing::{commit_stage, CommitStage};
use brain_core::nodes::assertion::MAX_SLOT_SPAN_BYTES;
use brain_core::nodes::assertion_derivation::{
    nested_ordinals, AdmissionDiagnostic, AdmissionDiagnosticKind, AdmissionDisposition,
    AdmitReceiptRow, AssertionCandidate, AssertionId, AssertionSetRows, CandidateOutcome,
    CandidateRef, CandidateSourceRole, ComposeReason, ComposeRefusal, DerivationAttemptContext,
    DerivationError, DerivationGeneration, DerivationKey, DerivationReceipt, DetectionLabelId,
    FactField, FactFieldPath, FactLinkKind, FactPathSegment, LabelGroupKind, SchemaGenerationId,
    StageState, MAX_ANSWERED_QUESTIONS,
};
use brain_core::nodes::relation::{GenericRelationSlot, OpenRelationLabel, RelationQualification};
use brain_core::nodes::{
    statement::{CanonicalFact, EvidenceSpan},
    AssertionEntityType, AssertionKind, AssertionTimeBound, AssertionTimeBounds, AttributionAgent,
    EntityKind, EventContribution, EventId, EventIdentity, EventParticipant, EventRecord,
    EventRole, EventSourceKey, EventTime, EventTimes, Polarity as AssertionPolarity,
    PredicateResolution, UnresolvedEventTimeReason, Value,
};
use brain_core::truth::{ClaimModality, Polarity, WriterChannel};
#[cfg(test)]
use brain_core::{EdgeKindRef, NodeRef};
use brain_core::{
    EntityId, EntityTypeId, ExtractorId, MemoryId, NamespaceId, PredicateId, Relation, RelationId,
    RelationTypeId, RequestId, SessionId, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef,
};
use brain_storage::wal::payload::{
    decode_assertion_set_rows, decode_failed_derivation_receipt, encode_assertion_set_rows,
    encode_failed_derivation_receipt, AssertionSetCodecLimits, SpaceDerivationBody,
    SpaceDerivationEntry, SpaceDerivationOrigin, MAX_DERIVATION_RECORD_BYTES,
};
use brain_storage::{wal::Lsn, SpaceIdentity};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::assertion_ports::{prepare_set, AdmissionInput, OwnerRefusal, PreparedAssertionSet};
use crate::entity::duplicates::{
    merge_proposal_put, FuzzyVerdict, MergeProposal, ProposalRule, MAX_PROPOSALS_PER_ENTITY,
    SCORE_SCALE,
};
use crate::entity::ops::{
    entity_get_inside_wtxn, entity_identity_get_inside_wtxn, entity_mention_record,
    entity_record_resolved_alias, entity_resolve_or_create, entity_settle_kind, name_tag_of,
    normalize_name, put_assertion_entity, resolve_assertion_entity, resolve_assertion_spelling,
    spelling_names_a_person_and_another_kind, AssertionEntityEvidence, AssertionEntityResolution,
    EntityOpError, MentionWrite, OPEN_ASSERTION_ENTITY_TYPE,
};
use crate::entity::partial_names::{entity_named_in_part, PartialName};
use crate::entity::types::declared_entity_type_lookup;
use crate::extraction::queue::{extraction_queue_remove, ExtractionQueueError};
use crate::relation::ops::{
    relation_create_with_supersession, RelationOpError, RelationPredecessor,
};
use crate::relation::types::{
    relation_type_space_declared, relation_type_system_declared, RelationTypeOpError,
};
use crate::row_aad::push_hex;
use crate::schema::declared::{ActiveVocabulary, PredicateMatch};
use crate::schema::predicate::PredicateOpError;
use crate::space_assertion::{self, AssertionProjection, AssertionTableError, SpaceAssertionTable};
use crate::space_edit::{EntitySpelling, ENTITY_SPELLINGS_MAX, ENTITY_SPELLING_MAX_BYTES};
use crate::space_encode_receipt::DerivationSummary;
use crate::space_entity_vectors::entity_embed_enqueue;
use crate::space_forget_cascade::{
    AssertionMentionWrites, AssertionProjectionSource, RelationWithdrawal, StatementWithdrawal,
};
use crate::space_history::{
    append_history, HistoryChange, HistoryEvent, HistoryEvidence, HistoryStoreError,
};
use crate::space_related::{
    refresh_relation_pair_membership, set_related_membership, RelatedAnchor, RelatedIndexError,
    RelatedPairError,
};
use crate::space_schema::{
    SchemaRebuildError, SchemaRebuildState, SchemaRebuildTicket, SchemaTicketOutcome,
};
use crate::space_settlement::{
    apply_transition, obligation_is_open, DerivationUsage, ExtractionYield, FailureCause,
    Obligation, ProgressChange, SettlementError, Stage, Transition, WriteKey,
};
use crate::statement::{pack_evidence_ids, StatementOpError};
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use crate::tables::edge::EdgeOpError;
#[cfg(test)]
use crate::tables::edge::{EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::entity::{ENTITIES_TABLE, ENTITY_BY_NAME_TAG_TABLE, ENTITY_BY_TYPE_TABLE};
use crate::tables::entity_mention::NameTag;
use crate::tables::entity_mention::{
    AttributeIntent, EntityKeys, MentionKeyError, MentionPayload, MentionSeal, RowAad,
    SubjectDataKeys, SubjectId,
};
use crate::tables::entity_type::{ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE};
use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::predicate::PREDICATES_TABLE;
use crate::tables::relation::{RelationAttribution, RELATION_METADATA_TABLE};
use crate::tables::scope::{DeclScope, RowScope, TypeScope};
use crate::tables::statement::OpenStatementRows;
use admission_bind::{
    names_known_entity, AdmissionBindings, AdmissionResolver, EntityEvidence, ResolvedEntity,
};
use admission_graph::ValidatedCandidateGraph;
use assertion_projection::{
    decode_assertion_effects, project_assertions, value_is_cited_time, ClassEffect, EntityCreation,
    MentionEffect, ParticipantMention, ProjectedPredicate, ProjectedRelation,
    ReplayAssertionEffects, StagedEntities,
};
use edge_ends::EdgeEnds;
use own_ends::OwnEnds;

mod admission_bind;
mod admission_graph;
mod assertion_projection;
mod batch;
mod committed;
mod documents;
mod edge_ends;
mod edge_plan;
mod hype;
mod hype_graph;
mod known_properties;
mod lexical_publication;
mod memory_links;
mod own_ends;
mod receipts;
mod requeue;
mod restatement;
pub use batch::{
    check_space_derivations, commit_space_derivations, prepare_space_derivations_restarting,
    PreparedSpaceDerivations, MAX_DERIVATIONS_PER_RECORD,
};
pub use brain_core::nodes::assertion_derivation::MAX_DERIVATION_CANDIDATES;
pub use committed::{CommittedObject, CommittedObjects};
pub use documents::{
    bounded_source_documents, discard_document, erase_derived_search_documents,
    read_derived_search_document, read_space_search_documents, DerivedDocumentKind,
    DerivedDocumentPath, DerivedSearchDocument,
};
pub use hype::{
    hype_question_count, hype_vector_page, source_hype_question, source_hype_questions, HypeCursor,
    HypeQuestion, HypeVector, HypeVectorPage, HypeVectorRow,
};
pub use hype_graph::{
    cited_entity_names, entity_questions, source_question_entities, QuestionPosting,
    MAX_QUESTIONS_PER_ENTITY, MAX_QUESTION_ENTITIES,
};
pub use known_properties::{
    known_properties, KnownPropertiesError, MAX_KNOWN_HOLDERS, MAX_KNOWN_ROWS_PER_HOLDER,
    MAX_KNOWN_SCAN_WORDS,
};
pub use lexical_publication::{
    complete_lexical_change, fail_lexical_change, memory_evidenced_statements,
    pending_lexical_changes, source_derived_texts, track_lexical_change, LexicalChangeFailure,
    LexicalSubject, PendingLexicalChange, SourceDerivedTexts, MAX_LEXICAL_PUBLICATION_ATTEMPTS,
};
pub use receipts::{project_derivation_receipt, project_receipt, ReceiptProjection};
pub use requeue::{
    apply_schema_page, apply_space_derivation_requeue, preview_schema_page,
    preview_space_derivation_requeue, BackfillPairs, BackfillVisit, DerivationRequeue,
    DerivationRequeueError, DerivationRequeueOutcome, BACKFILL_DRY_RUN_WORKER_ID,
    BACKFILL_WORKER_ID, MAX_BACKFILL_ATTEMPTS,
};

pub const MAX_DERIVED_ENTITIES: usize = 64;
pub const MAX_DERIVED_STATEMENTS: usize = 64;
pub const MAX_DERIVED_RELATIONS: usize = 64;
pub const MAX_DERIVED_TEXT_BYTES: usize = 1024;
pub const MAX_DERIVED_RETRACTIONS: usize = 16;

/// Evidence a request-origin relation may cite.
const MAX_REQUEST_EVIDENCE: usize = 8;
const RECEIPTS: TableDefinition<[u8; 17], &[u8]> =
    TableDefinition::new("__space_derivation_receipts");
const SUPERSEDED_RECEIPTS: TableDefinition<([u8; 17], u64), &[u8]> =
    TableDefinition::new("__space_superseded_derivation_receipts");
/// Maximum question text length in UTF-8 bytes accepted by any stage.
pub const MAX_ARTIFACT_QUESTION_BYTES: usize = 256;
const RECEIPT_TAG: [u8; 4] = *b"BDRV";
const RECEIPT_BASE_LEN: usize = 4 + 16 + 16 + 16 + 4 + 17 + 32 + 32 + 8 + 32 + 2;
const BODY_PURPOSE: &str = "brain:space-derivation";
const DIGEST_DOMAIN: &[u8] = b"brain:space-derivation-digest";
/// The entity type no declared type uses; it separates receipt digests from
/// entity name tags under the same tag key.
const DIGEST_TAG_TYPE: EntityTypeId = EntityTypeId(0);
/// A directly asserted name cites no memory, so no FORGET archives it.
const NO_CITING_MEMORY: MemoryId = MemoryId::from_raw(0);
const ORIGIN_EXTRACTION: u8 = 1;
const ORIGIN_REQUEST: u8 = 2;

#[derive(Debug, thiserror::Error)]
pub enum SpaceDerivationInvalid {
    #[error("invalid source span")]
    SourceSpan,
    #[error("a derived float must be finite")]
    NonFiniteValue,
    #[error("the settlement body is invalid for its derivation origin")]
    SettlementOrigin,
    #[error("invalid typed event proposal")]
    Event,
    #[error("invalid normalized lexical terms")]
    LexicalTerms,
    #[error("invalid derived question")]
    Question,
    #[error("derivation requires a user namespace")]
    SystemNamespace,
    #[error("derivation time must be nonzero")]
    ZeroTime,
    #[error("derived ids must be non-nil")]
    NilId,
    #[error("derived ids must be distinct")]
    DuplicateId,
    #[error("derived node ordinal {ordinal} is out of range")]
    NodeOutOfRange { ordinal: u16 },
    #[error("a memory node is allowed only as the subject of an extracted statement")]
    MemoryNodeOutsideExtraction,
    #[error("a memory node cannot be a statement object or a relation endpoint")]
    MemoryObject,
    #[error("{0:?} is not a qualified name")]
    QualifiedName(String),
    #[error("derived text must be non-empty")]
    EmptyText,
    #[error("derived text of {len} bytes exceeds {MAX_DERIVED_TEXT_BYTES}")]
    TextTooLong { len: usize },
    #[error("confidence must be finite and in [0, 1]")]
    Confidence,
    #[error("statement kind Custom({byte}) aliases a built-in kind byte")]
    NonCanonicalKind { byte: u8 },
    #[error("only an Event statement carries an event time")]
    TimeOnNonEvent,
    #[error("more than {limit} derived {what}")]
    TooMany { what: &'static str, limit: usize },
    #[error("an abandoned derivation requires a reason")]
    EmptyReason,
    #[error("request id must be non-nil")]
    ZeroRequest,
    #[error("request digest must be nonzero")]
    ZeroDigest,
    #[error("extraction memory id must be non-nil")]
    NilMemory,
    #[error("extracted entities, relations and entity statements require a non-nil subject")]
    SubjectRequired,
    #[error(
        "aliases: at most {ENTITY_SPELLINGS_MAX}, each non-blank and at most \
         {ENTITY_SPELLING_MAX_BYTES} bytes"
    )]
    Aliases,
    #[error("evidence count is invalid for the derivation origin")]
    EvidenceCount,
    #[error("evidence memory {:032x} is not an active memory of this space", .0.raw())]
    ForeignEvidence(MemoryId),
    #[error("validity interval is empty")]
    Validity,
    #[error("entity type {0:?} is not declared")]
    UnknownEntityType(String),
    #[error("relation type {0:?} is not declared")]
    UnknownRelationType(String),
    #[error("invalid open relation label: {0}")]
    OpenRelationLabel(#[source] brain_core::nodes::ValueError),
    #[error("a derivation batch requires at least one member")]
    EmptyBatch,
    #[error("derivation batch members must share one space identity and namespace")]
    MixedOwners,
    #[error("a derivation batch names one origin more than once")]
    DuplicateOrigin,
    #[error("{what} are allowed only in an extraction record")]
    ExtractionOnly { what: &'static str },
    #[error("a retraction names an entity's cell, never a memory")]
    MemoryRetraction,
    #[error(
        "an entity resolution names a non-nil target, or 1..={MAX_PROPOSALS_PER_ENTITY} \
         distinct non-nil candidates scored at most {SCORE_SCALE}"
    )]
    Resolution,
}

/// Stored derivation data is corrupt or names another owner.
#[derive(Debug, thiserror::Error)]
pub enum SpaceDerivationCorruption {
    #[error("derivation origin was repeated with different content")]
    ConflictingRepeat,
    #[error("derivation receipt encoding is invalid")]
    ReceiptEncoding,
    #[error("derivation belongs to another owner")]
    WrongOwner,
    #[error("derivation body encoding is invalid")]
    BodyEncoding,
    #[error("a derived id is already in use")]
    IdTaken,
    #[error("the active assertion set is missing a projection")]
    MissingProjection,
    #[error("derived history: {0}")]
    History(#[source] HistoryStoreError),
    #[error("derived related evidence: {0}")]
    Related(#[source] RelatedIndexError),
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceDerivationError {
    #[error("assertion generation refused: {0}")]
    Assertion(#[from] OwnerRefusal),
    #[error("assertion table: {0}")]
    AssertionTable(#[from] AssertionTableError),
    #[error("assertion-set codec: {0}")]
    AssertionCodec(#[from] brain_storage::wal::payload::AssertionSetCodecError),
    #[error("invalid derivation: {0}")]
    Invalid(#[from] SpaceDerivationInvalid),
    #[error("space derivation requires the actual WAL sequence number")]
    MissingLsn,
    #[error("derivation seal: {0}")]
    Seal(MentionKeyError),
    #[error("space derivation corruption: {0}")]
    Corruption(#[from] SpaceDerivationCorruption),
    #[error("evidence memory is not active in this generation: {0:?}")]
    EvidenceNotFound(MemoryId),
    #[error("entity is not live in this generation: {0:?}")]
    EntityNotFound(EntityId),
    #[error("entity operation: {0}")]
    Entity(#[from] EntityOpError),
    #[error("agent kinds read: {0}")]
    Agency(#[from] crate::attribution::AgencyReadError),
    #[error("statement operation: {0}")]
    Statement(#[from] StatementOpError),
    #[error("relation operation: {0}")]
    Relation(#[from] RelationOpError),
    #[error("predicate operation: {0}")]
    Predicate(#[from] PredicateOpError),
    #[error("relation type operation: {0}")]
    RelationType(#[from] RelationTypeOpError),
    #[error("extraction queue: {0}")]
    Queue(#[from] ExtractionQueueError),
    #[error("derivation settlement: {0}")]
    Settlement(#[source] SettlementError),
    #[error("derivation statement vectors: {0}")]
    StatementVectors(#[source] crate::SpaceEntityVectorsError),
    #[error("edge operation: {0}")]
    Edge(#[from] EdgeOpError),
    #[error("memory link: {0}")]
    Links(#[from] crate::tables::edge::ScopedEdgeError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb commit: {0}")]
    Commit(#[from] redb::CommitError),
}

// ---------------------------------------------------------------------------
// Value types.
// ---------------------------------------------------------------------------

pub use crate::tables::memory_artifacts::SourceSpan;

impl SourceSpan {
    pub fn from_evidence(evidence: EvidenceSpan) -> Self {
        Self::new(evidence.start(), evidence.end()).expect("evidence spans are ordered")
    }

    pub fn in_memory(self, memory: MemoryId, text: &str) -> Option<EvidenceSpan> {
        let range = self.byte_range();
        EvidenceSpan::new(memory, text, range.start, range.end).ok()
    }

    pub fn locate(turn: &str, quote: &str) -> Result<Self, CandidateRefusal> {
        if quote.trim().is_empty() || quote.len() > MAX_DERIVED_TEXT_BYTES {
            return Err(CandidateRefusal::InvalidQuote);
        }
        let start = turn.find(quote).ok_or(CandidateRefusal::QuoteAbsent)?;
        let end = u32::try_from(start + quote.len()).map_err(|_| CandidateRefusal::InvalidQuote)?;
        let start = u32::try_from(start).map_err(|_| CandidateRefusal::InvalidQuote)?;
        Self::new(start, end).map_err(|_| CandidateRefusal::InvalidQuote)
    }

    pub fn shift(self, offset: usize) -> Result<Self, CandidateRefusal> {
        let offset = u32::try_from(offset).map_err(|_| CandidateRefusal::InvalidQuote)?;
        let range = self.byte_range();
        let start = range
            .start
            .checked_add(offset)
            .ok_or(CandidateRefusal::InvalidQuote)?;
        let end = range
            .end
            .checked_add(offset)
            .ok_or(CandidateRefusal::InvalidQuote)?;
        Self::new(start, end).map_err(|_| CandidateRefusal::InvalidQuote)
    }
}

#[derive(Clone, Copy, Debug, thiserror::Error, PartialEq, Eq)]
pub enum CandidateRefusal {
    #[error("candidate violates the extraction schema")]
    InvalidShape,
    #[error("missing or malformed role")]
    InvalidRole,
    #[error("quotation is empty or exceeds the byte limit")]
    InvalidQuote,
    #[error("quotation is absent from the source turn")]
    QuoteAbsent,
    #[error("invalid temporal precision")]
    InvalidPrecision,
    #[error("invalid question")]
    InvalidQuestion,
    #[error("candidate was refused by the extraction adapter")]
    Refused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum TimePrecision {
    Year,
    Month,
    Day,
    Instant,
    Relative,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ClaimRoles {
    actor: SourceSpan,
    predicate: SourceSpan,
    object: SourceSpan,
    place: Option<SourceSpan>,
    time: Option<(SourceSpan, TimePrecision)>,
    reporter: Option<SourceSpan>,
}

impl ClaimRoles {
    pub fn new(
        actor: SourceSpan,
        predicate: SourceSpan,
        object: SourceSpan,
        place: Option<SourceSpan>,
        time: Option<(SourceSpan, TimePrecision)>,
        reporter: Option<SourceSpan>,
    ) -> Self {
        Self {
            actor,
            predicate,
            object,
            place,
            time,
            reporter,
        }
    }

    pub fn actor(self) -> SourceSpan {
        self.actor
    }
    pub fn predicate(self) -> SourceSpan {
        self.predicate
    }
    pub fn object(self) -> SourceSpan {
        self.object
    }
    pub fn place(self) -> Option<SourceSpan> {
        self.place
    }
    pub fn time(self) -> Option<(SourceSpan, TimePrecision)> {
        self.time
    }
    pub fn reporter(self) -> Option<SourceSpan> {
        self.reporter
    }

    pub fn shift(self, offset: usize) -> Result<Self, CandidateRefusal> {
        Ok(Self::new(
            self.actor.shift(offset)?,
            self.predicate.shift(offset)?,
            self.object.shift(offset)?,
            self.place.map(|span| span.shift(offset)).transpose()?,
            self.time
                .map(|(span, precision)| span.shift(offset).map(|span| (span, precision)))
                .transpose()?,
            self.reporter.map(|span| span.shift(offset)).transpose()?,
        ))
    }

    pub fn validate(self, turn: &str) -> Result<(), CandidateRefusal> {
        [
            Some(self.actor),
            Some(self.predicate),
            Some(self.object),
            self.place,
            self.time.map(|(span, _)| span),
            self.reporter,
        ]
        .into_iter()
        .flatten()
        .try_for_each(|span| {
            span.text(turn)
                .filter(|text| !text.trim().is_empty() && text.len() <= MAX_DERIVED_TEXT_BYTES)
                .map(|_| ())
                .ok_or(CandidateRefusal::InvalidQuote)
        })
    }
}

pub const QUESTION_PREDICATE: &str = "answered_question";
pub const RELATION_DOCUMENT_PREDICATE: &str = "relationship_document";
pub const MAX_DERIVED_QUESTIONS: usize = MAX_ANSWERED_QUESTIONS;

/// `namespace:name`, both halves non-empty, at most `MAX_DERIVED_TEXT_BYTES`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QualifiedName {
    qname: String,
    split: usize,
}

impl QualifiedName {
    pub fn parse(qname: &str) -> Result<Self, SpaceDerivationInvalid> {
        let invalid = || SpaceDerivationInvalid::QualifiedName(qname.to_owned());
        if qname.len() > MAX_DERIVED_TEXT_BYTES {
            return Err(invalid());
        }
        let (namespace, name) = qname.split_once(':').ok_or_else(invalid)?;
        if namespace.is_empty() || name.is_empty() || name.contains(':') {
            return Err(invalid());
        }
        Ok(Self {
            qname: qname.to_owned(),
            split: namespace.len(),
        })
    }

    pub fn namespace(&self) -> &str {
        &self.qname[..self.split]
    }

    pub fn name(&self) -> &str {
        &self.qname[self.split + 1..]
    }

    pub fn as_str(&self) -> &str {
        &self.qname
    }
}

/// A graph node: an entity of this record by ordinal, an entity already in the
/// generation, or the record's extraction memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DerivedNode {
    Derived(u16),
    Existing(EntityId),
    Memory,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DerivedObject {
    Text(String),
    Value(StatementValue),
    Node(DerivedNode),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DerivedEntity {
    id: EntityId,
    entity_type: QualifiedName,
    spelling: String,
    aliases: Vec<String>,
    attributes: Vec<u8>,
    confidence: f32,
    resolution: FuzzyVerdict,
}

impl DerivedEntity {
    pub fn new(
        id: EntityId,
        entity_type: QualifiedName,
        spelling: String,
        attributes: Vec<u8>,
        confidence: f32,
    ) -> Result<Self, SpaceDerivationInvalid> {
        require_id(id.to_bytes())?;
        require_text(&spelling)?;
        let confidence = require_confidence(confidence)?;
        Ok(Self {
            id,
            entity_type,
            spelling,
            aliases: Vec::new(),
            attributes,
            confidence,
            resolution: FuzzyVerdict::None,
        })
    }

    /// What the planner's duplicate search decided for this entity; an
    /// entity without one resolves by its name tag.
    ///
    /// [`FuzzyVerdict::Attach`] names a non-nil entity. [`FuzzyVerdict::Propose`]
    /// names 1..=[`MAX_PROPOSALS_PER_ENTITY`] distinct non-nil candidates, each
    /// scored at most [`SCORE_SCALE`]. Only an extraction record carries one.
    pub fn with_resolution(
        mut self,
        resolution: FuzzyVerdict,
    ) -> Result<Self, SpaceDerivationInvalid> {
        if !valid_resolution(&resolution) {
            return Err(SpaceDerivationInvalid::Resolution);
        }
        self.resolution = resolution;
        Ok(self)
    }

    /// The entity's further spellings: at most [`ENTITY_SPELLINGS_MAX`], each
    /// non-blank and at most [`ENTITY_SPELLING_MAX_BYTES`]. Spellings equal once
    /// normalized, to each other or to the entity's own spelling, are kept once.
    pub fn with_aliases(mut self, aliases: Vec<String>) -> Result<Self, SpaceDerivationInvalid> {
        if aliases.len() > ENTITY_SPELLINGS_MAX {
            return Err(SpaceDerivationInvalid::Aliases);
        }
        let mut seen = HashSet::with_capacity(aliases.len() + 1);
        seen.insert(normalize_name(&self.spelling));
        let mut kept = Vec::with_capacity(aliases.len());
        for alias in aliases {
            let alias = EntitySpelling::new(alias)
                .map_err(|_| SpaceDerivationInvalid::Aliases)?
                .as_str()
                .to_owned();
            if seen.insert(normalize_name(&alias)) {
                kept.push(alias);
            }
        }
        self.aliases = kept;
        Ok(self)
    }

    pub fn id(&self) -> EntityId {
        self.id
    }
    pub fn entity_type(&self) -> &QualifiedName {
        &self.entity_type
    }
    pub fn spelling(&self) -> &str {
        &self.spelling
    }
    pub fn aliases(&self) -> &[String] {
        &self.aliases
    }
    pub fn attributes(&self) -> &[u8] {
        &self.attributes
    }
    pub fn confidence(&self) -> f32 {
        self.confidence
    }
    pub fn resolution(&self) -> &FuzzyVerdict {
        &self.resolution
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DerivedStatement {
    id: StatementId,
    kind: StatementKind,
    subject: DerivedNode,
    predicate: QualifiedName,
    object: DerivedObject,
    confidence: f32,
    extractor_id: ExtractorId,
    is_stateful: bool,
    event_at_unix_nanos: Option<u64>,
    roles: Option<ClaimRoles>,
    citation: Option<DerivedCitation>,
    answer: Option<SourceSpan>,
}

impl DerivedStatement {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: StatementId,
        kind: StatementKind,
        subject: DerivedNode,
        predicate: QualifiedName,
        object: DerivedObject,
        confidence: f32,
        extractor_id: ExtractorId,
        is_stateful: bool,
        event_at_unix_nanos: Option<u64>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        require_id(id.to_bytes())?;
        let confidence = require_confidence(confidence)?;
        if !kind.is_canonical() {
            return Err(SpaceDerivationInvalid::NonCanonicalKind { byte: kind.as_u8() });
        }
        if kind != StatementKind::Event && event_at_unix_nanos.is_some() {
            return Err(SpaceDerivationInvalid::TimeOnNonEvent);
        }
        require_node(subject)?;
        match &object {
            DerivedObject::Text(text) => require_text(text)?,
            DerivedObject::Value(value) => validate_value(value)?,
            DerivedObject::Node(DerivedNode::Memory) => {
                return Err(SpaceDerivationInvalid::MemoryObject);
            }
            DerivedObject::Node(node) => require_node(*node)?,
        }
        Ok(Self {
            id,
            kind,
            subject,
            predicate,
            object,
            confidence,
            extractor_id,
            is_stateful,
            event_at_unix_nanos,
            roles: None,
            citation: None,
            answer: None,
        })
    }

    pub fn with_roles(mut self, roles: ClaimRoles) -> Self {
        self.roles = Some(roles);
        self
    }

    pub fn with_evidence_span(mut self, evidence: EvidenceSpan) -> Self {
        self.citation = Some(evidence.into());
        self
    }

    pub fn roles(&self) -> Option<ClaimRoles> {
        self.roles
    }

    pub fn answer_span(&self) -> Option<SourceSpan> {
        self.answer
    }

    pub fn question(
        id: StatementId,
        question: String,
        answer: SourceSpan,
        extractor: ExtractorId,
    ) -> Result<Self, SpaceDerivationInvalid> {
        if question.len() <= 1 || question.len() > 256 || !question.ends_with('?') {
            return Err(SpaceDerivationInvalid::Question);
        }
        let mut statement = Self::new(
            id,
            StatementKind::Fact,
            DerivedNode::Memory,
            QualifiedName::parse("brain:answered_question")?,
            DerivedObject::Text(question),
            1.0,
            extractor,
            false,
            None,
        )?;
        statement.answer = Some(answer);
        Ok(statement)
    }

    pub fn id(&self) -> StatementId {
        self.id
    }
    pub fn kind(&self) -> StatementKind {
        self.kind
    }
    pub fn subject(&self) -> DerivedNode {
        self.subject
    }
    pub fn predicate(&self) -> &QualifiedName {
        &self.predicate
    }
    pub fn object(&self) -> &DerivedObject {
        &self.object
    }

    fn nodes(&self) -> impl Iterator<Item = DerivedNode> + '_ {
        let object = match &self.object {
            DerivedObject::Node(node) => Some(*node),
            DerivedObject::Text(_) | DerivedObject::Value(_) => None,
        };
        std::iter::once(self.subject).chain(object)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DerivedRelation {
    id: RelationId,
    relation_type: QualifiedName,
    open_label: Option<OpenRelationLabel>,
    from: DerivedNode,
    to: DerivedNode,
    confidence: f32,
    extractor_id: ExtractorId,
    evidence: Vec<MemoryId>,
    valid_from_unix_nanos: Option<u64>,
    valid_to_unix_nanos: Option<u64>,
}

impl DerivedRelation {
    /// Evidence is empty for an extracted relation, whose evidence is its
    /// origin memory, and 1..=8 distinct memories for a requested one.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: RelationId,
        relation_type: QualifiedName,
        from: DerivedNode,
        to: DerivedNode,
        confidence: f32,
        extractor_id: ExtractorId,
        evidence: Vec<MemoryId>,
        valid_from_unix_nanos: Option<u64>,
        valid_to_unix_nanos: Option<u64>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        require_id(id.to_bytes())?;
        let confidence = require_confidence(confidence)?;
        for node in [from, to] {
            if node == DerivedNode::Memory {
                return Err(SpaceDerivationInvalid::MemoryObject);
            }
            require_node(node)?;
        }
        let distinct: HashSet<_> = evidence.iter().copied().collect();
        if evidence.len() > MAX_REQUEST_EVIDENCE
            || distinct.len() != evidence.len()
            || evidence.iter().any(|id| id.raw() == 0)
        {
            return Err(SpaceDerivationInvalid::EvidenceCount);
        }
        if let (Some(from), Some(to)) = (valid_from_unix_nanos, valid_to_unix_nanos) {
            if from >= to {
                return Err(SpaceDerivationInvalid::Validity);
            }
        }
        Ok(Self {
            id,
            relation_type,
            open_label: None,
            from,
            to,
            confidence,
            extractor_id,
            evidence,
            valid_from_unix_nanos,
            valid_to_unix_nanos,
        })
    }

    pub fn with_open_label(
        mut self,
        text: String,
        definition: String,
    ) -> Result<Self, SpaceDerivationInvalid> {
        self.open_label = Some(
            OpenRelationLabel::new(text, definition)
                .map_err(SpaceDerivationInvalid::OpenRelationLabel)?,
        );
        Ok(self)
    }

    pub fn id(&self) -> RelationId {
        self.id
    }
    pub fn relation_type(&self) -> &QualifiedName {
        &self.relation_type
    }
    pub fn from(&self) -> DerivedNode {
        self.from
    }
    pub fn to(&self) -> DerivedNode {
        self.to
    }
    pub fn evidence(&self) -> &[MemoryId] {
        &self.evidence
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
struct DerivedCitation {
    source: MemoryId,
    span: SourceSpan,
}

impl From<EvidenceSpan> for DerivedCitation {
    fn from(span: EvidenceSpan) -> Self {
        Self {
            source: span.memory_id(),
            span: SourceSpan::from_evidence(span),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DerivedRetraction {
    subject: DerivedNode,
    predicate: QualifiedName,
    object: DerivedObject,
}

impl DerivedRetraction {
    pub fn new(
        subject: DerivedNode,
        predicate: QualifiedName,
        object: DerivedObject,
    ) -> Result<Self, SpaceDerivationInvalid> {
        if subject == DerivedNode::Memory {
            return Err(SpaceDerivationInvalid::MemoryRetraction);
        }
        require_node(subject)?;
        match &object {
            DerivedObject::Text(text) => require_text(text)?,
            DerivedObject::Value(value) => validate_value(value)?,
            DerivedObject::Node(DerivedNode::Memory) => {
                return Err(SpaceDerivationInvalid::MemoryObject);
            }
            DerivedObject::Node(node) => require_node(*node)?,
        }
        Ok(Self {
            subject,
            predicate,
            object,
        })
    }

    pub fn subject(&self) -> DerivedNode {
        self.subject
    }
    pub fn predicate(&self) -> &QualifiedName {
        &self.predicate
    }
    pub fn object(&self) -> &DerivedObject {
        &self.object
    }

    fn nodes(&self) -> impl Iterator<Item = DerivedNode> + '_ {
        let object = match &self.object {
            DerivedObject::Node(node) => Some(*node),
            DerivedObject::Text(_) | DerivedObject::Value(_) => None,
        };
        std::iter::once(self.subject).chain(object)
    }
}

/// Entities, statements, relations and retractions of one record. Ordinals
/// name entities of this graph, and every id in it is distinct.
#[derive(Clone, Debug, PartialEq)]
pub struct DerivedGraph {
    entities: Vec<DerivedEntity>,
    statements: Vec<DerivedStatement>,
    relations: Vec<DerivedRelation>,
    retractions: Vec<DerivedRetraction>,
    additions: DerivationAdditions,
}

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
struct DerivationAdditions {
    documents: Vec<DerivedSearchDocument>,
}

impl DerivedGraph {
    pub fn new(
        entities: Vec<DerivedEntity>,
        statements: Vec<DerivedStatement>,
        relations: Vec<DerivedRelation>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        for (what, len, limit) in [
            ("entities", entities.len(), MAX_DERIVED_ENTITIES),
            (
                "statements",
                statements.iter().filter(|s| s.answer.is_none()).count(),
                MAX_DERIVED_STATEMENTS,
            ),
            (
                "questions",
                statements.iter().filter(|s| s.answer.is_some()).count(),
                MAX_DERIVED_QUESTIONS,
            ),
            ("relations", relations.len(), MAX_DERIVED_RELATIONS),
        ] {
            if len > limit {
                return Err(SpaceDerivationInvalid::TooMany { what, limit });
            }
        }
        let mut ids = HashSet::new();
        let unique = entities.iter().all(|e| ids.insert(e.id.to_bytes()))
            && statements.iter().all(|s| ids.insert(s.id.to_bytes()))
            && relations.iter().all(|r| ids.insert(r.id.to_bytes()));
        if !unique {
            return Err(SpaceDerivationInvalid::DuplicateId);
        }
        let nodes = statements
            .iter()
            .flat_map(DerivedStatement::nodes)
            .chain(relations.iter().flat_map(|r| [r.from, r.to]));
        for node in nodes {
            if let DerivedNode::Derived(ordinal) = node {
                if usize::from(ordinal) >= entities.len() {
                    return Err(SpaceDerivationInvalid::NodeOutOfRange { ordinal });
                }
            }
        }
        Ok(Self {
            entities,
            statements,
            relations,
            retractions: Vec::new(),
            additions: DerivationAdditions::default(),
        })
    }

    /// At most [`MAX_DERIVED_RETRACTIONS`], each naming only ordinals of this
    /// graph. Only an extraction record carries retractions.
    pub fn with_retractions(
        mut self,
        retractions: Vec<DerivedRetraction>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        if retractions.len() > MAX_DERIVED_RETRACTIONS {
            return Err(SpaceDerivationInvalid::TooMany {
                what: "retractions",
                limit: MAX_DERIVED_RETRACTIONS,
            });
        }
        for node in retractions.iter().flat_map(DerivedRetraction::nodes) {
            if let DerivedNode::Derived(ordinal) = node {
                if usize::from(ordinal) >= self.entities.len() {
                    return Err(SpaceDerivationInvalid::NodeOutOfRange { ordinal });
                }
            }
        }
        self.retractions = retractions;
        Ok(self)
    }

    /// Gives each entity, in ordinal order, its verdict from the planner's
    /// duplicate search: exactly one verdict per entity, each valid for
    /// [`DerivedEntity::with_resolution`]. A refused set leaves the graph
    /// unchanged.
    pub fn resolve_entities(
        &mut self,
        verdicts: Vec<FuzzyVerdict>,
    ) -> Result<(), SpaceDerivationInvalid> {
        if verdicts.len() != self.entities.len() || !verdicts.iter().all(valid_resolution) {
            return Err(SpaceDerivationInvalid::Resolution);
        }
        for (entity, verdict) in self.entities.iter_mut().zip(verdicts) {
            entity.resolution = verdict;
        }
        Ok(())
    }

    pub fn with_documents(
        mut self,
        documents: Vec<DerivedSearchDocument>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        let mut ids = HashSet::with_capacity(documents.len());
        let limits = [
            (
                DerivedDocumentKind::Occurrence,
                crate::MAX_OCCURRENCE_RECORDS,
            ),
            (DerivedDocumentKind::Relationship, MAX_DERIVED_RELATIONS),
            (
                DerivedDocumentKind::GeneratedQuestion,
                MAX_DERIVED_QUESTIONS,
            ),
        ];
        for (kind, limit) in limits {
            if documents.iter().filter(|doc| doc.kind() == kind).count() > limit {
                return Err(SpaceDerivationInvalid::TooMany {
                    what: "search documents of one kind",
                    limit,
                });
            }
        }
        for document in &documents {
            document.validate()?;
            if !ids.insert(document.id()) {
                return Err(SpaceDerivationInvalid::DuplicateId);
            }
        }
        self.additions.documents = documents;
        Ok(self)
    }

    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
            && self.statements.is_empty()
            && self.relations.is_empty()
            && self.retractions.is_empty()
            && self.additions.documents.is_empty()
    }

    pub fn entities(&self) -> &[DerivedEntity] {
        &self.entities
    }
    pub fn statements(&self) -> &[DerivedStatement] {
        &self.statements
    }
    pub fn relations(&self) -> &[DerivedRelation] {
        &self.relations
    }
    pub fn retractions(&self) -> &[DerivedRetraction] {
        &self.retractions
    }
}

pub enum DerivationSettlement {
    Graph(DerivedGraph),
    Assertions(PreparedAssertionSet),
    Failed {
        attempt: DerivationAttemptContext,
        receipt: DerivationReceipt,
    },
    Abandoned {
        cause: FailureCause,
        reason: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
enum DerivationBody {
    Graph(DerivedGraph),
    Assertions(Arc<RecordedAssertionSet>),
    Failed(Arc<FailedDerivation>),
    Abandoned { cause: FailureCause, reason: String },
}

#[derive(Debug, PartialEq)]
struct RecordedAssertionSet {
    rows: AssertionSetRows,
    effects: Box<[u8]>,
    ticket: Option<SchemaRebuildTicket>,
    questions: Vec<HypeQuestion>,
}

#[derive(Debug, PartialEq)]
struct FailedDerivation {
    key: DerivationKey,
    source_revision: u64,
    schema_generation_id: SchemaGenerationId,
    receipt: DerivationReceipt,
}

impl FailedDerivation {
    /// The settlement cause the failed stage reports: provider refusals are
    /// permanent, unusable output is invalid data, and a stage that ran out of
    /// time or deferred past its last attempt exhausted its retries.
    fn failure_cause(&self) -> FailureCause {
        use brain_core::nodes::assertion_derivation::{
            AdmitFailure, ComposeFailure, DetectFailure,
        };

        if let StageState::Failed(failure) = self.receipt.compose() {
            return match failure {
                ComposeFailure::Provider => FailureCause::PermanentProviderFailure,
                ComposeFailure::InvalidOutput | ComposeFailure::LimitExceeded => {
                    FailureCause::InvalidData
                }
                ComposeFailure::Deferred
                | ComposeFailure::Deadline
                | ComposeFailure::Unavailable => FailureCause::RetryExhausted,
            };
        }
        if let StageState::Failed(failure) = self.receipt.admit() {
            return match failure {
                AdmitFailure::StaleAttempt | AdmitFailure::OwnerRefused => {
                    FailureCause::InvalidData
                }
                AdmitFailure::Deferred | AdmitFailure::Deadline => FailureCause::RetryExhausted,
            };
        }
        match self.receipt.detect() {
            StageState::Failed(DetectFailure::Provider) => FailureCause::PermanentProviderFailure,
            StageState::Failed(DetectFailure::InvalidOutput | DetectFailure::LimitExceeded) => {
                FailureCause::InvalidData
            }
            _ => FailureCause::RetryExhausted,
        }
    }
}

const FAILED_RECEIPTS: TableDefinition<[u8; 16], (u64, u64, &[u8])> =
    TableDefinition::new("__space_failed_derivation_receipts");

pub const ASSERTION_LIMITS: AssertionSetCodecLimits = AssertionSetCodecLimits {
    max_assertions: MAX_DERIVATION_CANDIDATES,
    max_receipt_rows: 2 * brain_core::nodes::assertion_derivation::MAX_DETECTED_SPANS
        + 2 * MAX_DERIVATION_CANDIDATES
        + brain_core::nodes::assertion_derivation::MAX_SLOT_DOWNGRADES
        + brain_core::nodes::assertion_derivation::MAX_COMPOSE_WINDOWS,
    max_bytes: MAX_DERIVATION_RECORD_BYTES,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivationOrigin {
    Extraction {
        memory_id: MemoryId,
    },
    Request {
        request_id: RequestId,
        request_digest: [u8; 32],
    },
}

impl DerivationOrigin {
    fn key(self) -> [u8; 17] {
        let mut key = [0; 17];
        let (tag, id) = match self {
            Self::Extraction { memory_id } => (ORIGIN_EXTRACTION, memory_id.to_be_bytes()),
            Self::Request { request_id, .. } => (ORIGIN_REQUEST, request_id.into()),
        };
        key[0] = tag;
        key[1..].copy_from_slice(&id);
        key
    }

    fn request_digest(self) -> [u8; 32] {
        match self {
            Self::Extraction { .. } => [0; 32],
            Self::Request { request_digest, .. } => request_digest,
        }
    }

    fn from_parts(key: [u8; 17], digest: [u8; 32]) -> Option<Self> {
        let id: [u8; 16] = key[1..].try_into().ok()?;
        match key[0] {
            ORIGIN_EXTRACTION if digest == [0; 32] => Some(Self::Extraction {
                memory_id: MemoryId::from_be_bytes(id),
            }),
            ORIGIN_REQUEST => Some(Self::Request {
                request_id: RequestId(uuid::Uuid::from_bytes(id)),
                request_digest: digest,
            }),
            _ => None,
        }
    }
}

/// One memory's derivation or one graph create request, owned by one
/// generation. Every id is minted before the WAL; `derived_at` is the only clock.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceDerivation {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    origin: DerivationOrigin,
    subject: Option<SubjectId>,
    session: SessionId,
    derived_at_unix_nanos: u64,
    body: DerivationBody,
    /// Model tokens the attempt that produced this derivation spent. Known only
    /// to the process that ran the attempt; a derivation read back from the
    /// WAL reports none.
    usage: Option<DerivationUsage>,
}

impl SpaceDerivation {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        subject: Option<SubjectId>,
        session: SessionId,
        derived_at_unix_nanos: u64,
        settlement: DerivationSettlement,
    ) -> Result<Self, SpaceDerivationInvalid> {
        let body = match settlement {
            DerivationSettlement::Graph(graph) => DerivationBody::Graph(graph),
            DerivationSettlement::Abandoned { cause, reason } => {
                DerivationBody::Abandoned { cause, reason }
            }
            DerivationSettlement::Failed { attempt, receipt } => {
                DerivationBody::Failed(Arc::new(FailedDerivation {
                    key: attempt.key(),
                    source_revision: attempt.source_revision(),
                    schema_generation_id: attempt.schema_generation_id(),
                    receipt,
                }))
            }
            DerivationSettlement::Assertions(prepared) => {
                if prepared.identity() != identity {
                    return Err(SpaceDerivationInvalid::SettlementOrigin);
                }
                let effects = prepared.effects().encoded().into();
                let (rows, _, ticket) = prepared.into_parts();
                DerivationBody::Assertions(Arc::new(RecordedAssertionSet {
                    rows,
                    effects,
                    ticket,
                    questions: Vec::new(),
                }))
            }
        };
        Self::from_body(
            identity,
            namespace,
            origin,
            subject,
            session,
            derived_at_unix_nanos,
            body,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_body(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        subject: Option<SubjectId>,
        session: SessionId,
        derived_at_unix_nanos: u64,
        body: DerivationBody,
    ) -> Result<Self, SpaceDerivationInvalid> {
        if namespace.is_system() {
            return Err(SpaceDerivationInvalid::SystemNamespace);
        }
        if derived_at_unix_nanos == 0 {
            return Err(SpaceDerivationInvalid::ZeroTime);
        }
        if subject.is_some_and(SubjectId::is_knowledge_base) {
            return Err(SpaceDerivationInvalid::SubjectRequired);
        }
        match (origin, &body) {
            (DerivationOrigin::Extraction { memory_id }, body) => {
                if memory_id.raw() == 0 {
                    return Err(SpaceDerivationInvalid::NilMemory);
                }
                if memory_id.namespace() != namespace || memory_id.reserved() != 0 {
                    return Err(SpaceDerivationInvalid::ForeignEvidence(memory_id));
                }
                match body {
                    DerivationBody::Assertions(set) if set.rows.key().memory_id() == memory_id => {}
                    DerivationBody::Failed(failed) if failed.key.memory_id() == memory_id => {
                        if failed.source_revision == 0
                            || !(matches!(failed.receipt.detect(), StageState::Failed(_))
                                || matches!(failed.receipt.compose(), StageState::Failed(_))
                                || matches!(failed.receipt.admit(), StageState::Failed(_)))
                        {
                            return Err(SpaceDerivationInvalid::SettlementOrigin);
                        }
                    }
                    DerivationBody::Abandoned { reason, .. } => require_text(reason)?,
                    _ => return Err(SpaceDerivationInvalid::SettlementOrigin),
                }
            }
            (
                DerivationOrigin::Request {
                    request_id,
                    request_digest,
                },
                DerivationBody::Graph(graph),
            ) => {
                if request_id.0.is_nil() {
                    return Err(SpaceDerivationInvalid::ZeroRequest);
                }
                if request_digest == [0; 32] {
                    return Err(SpaceDerivationInvalid::ZeroDigest);
                }
                if !graph.relations.is_empty() && subject.is_none() {
                    return Err(SpaceDerivationInvalid::SubjectRequired);
                }
                if !graph.statements.is_empty()
                    || !graph.retractions.is_empty()
                    || graph.additions != DerivationAdditions::default()
                    || graph
                        .entities
                        .iter()
                        .any(|entity| entity.resolution != FuzzyVerdict::None)
                {
                    return Err(SpaceDerivationInvalid::SettlementOrigin);
                }
                for relation in &graph.relations {
                    if relation.evidence.is_empty() {
                        return Err(SpaceDerivationInvalid::EvidenceCount);
                    }
                    if let Some(&foreign) = relation
                        .evidence
                        .iter()
                        .find(|m| m.namespace() != namespace)
                    {
                        return Err(SpaceDerivationInvalid::ForeignEvidence(foreign));
                    }
                }
            }
            _ => return Err(SpaceDerivationInvalid::SettlementOrigin),
        }
        Ok(Self {
            identity,
            namespace,
            origin,
            subject,
            session,
            derived_at_unix_nanos,
            body,
            usage: None,
        })
    }

    /// Seals the body under the record subject's data key, or under the space
    /// payload key when the record names no subject.
    pub fn seal_body(&self, keys: &dyn SubjectDataKeys) -> Result<Vec<u8>, SpaceDerivationError> {
        let aad = body_aad(self.identity, self.origin);
        let plain = encode_body(self.session, &self.body)?;
        let seal = match self.subject {
            Some(subject) => MentionSeal::Subject(
                keys.seal_subject_payload(subject, &aad, &plain)
                    .map_err(SpaceDerivationError::Seal)?,
            ),
            None => MentionSeal::Space(
                keys.seal_space_payload(&aad, &plain)
                    .map_err(SpaceDerivationError::Seal)?,
            ),
        };
        Ok(rkyv::to_bytes::<rkyv::rancor::Error>(&seal)
            .map_err(|_| SpaceDerivationCorruption::BodyEncoding)?
            .into_vec())
    }

    pub fn seal_wal_body(
        &self,
        keys: &dyn SubjectDataKeys,
    ) -> Result<SpaceDerivationBody, SpaceDerivationError> {
        let seal = self.seal_body(keys)?;
        Ok(match self.body {
            DerivationBody::Assertions(_) => SpaceDerivationBody::AssertionSet(seal),
            DerivationBody::Abandoned { .. } | DerivationBody::Failed(_) => {
                SpaceDerivationBody::TerminalSettlement(seal)
            }
            DerivationBody::Graph(_) => SpaceDerivationBody::AuthoredGraph(seal),
        })
    }

    pub fn open_wal_entry(
        txn: &ReadTransaction,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        derived_at_unix_nanos: u64,
        entry: &SpaceDerivationEntry,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Self, SpaceDerivationError> {
        let origin = match entry.origin() {
            SpaceDerivationOrigin::Extraction { memory_id } => {
                DerivationOrigin::Extraction { memory_id }
            }
            SpaceDerivationOrigin::Request {
                request_id,
                request_hash,
            } => DerivationOrigin::Request {
                request_id,
                request_digest: request_hash,
            },
        };
        let entry_body = entry.body();
        let subject = entry.subject().map(SubjectId::from_bytes);
        let plain = open_derivation_seal(identity, origin, subject, entry_body.as_bytes(), keys)?;
        let text = if let (
            SpaceDerivationBody::AssertionSet(_),
            DerivationOrigin::Extraction { memory_id },
        ) = (entry_body, origin)
        {
            crate::tables::memory_payload::TextReader::open(
                txn,
                Some(keys),
                RowScope::new(namespace, identity.space()),
            )
            .and_then(|reader| reader.get(memory_id))
            .map_err(citation_text_error)?
        } else {
            None
        };
        let text = text.as_deref().map(|bytes| source_str(bytes)).transpose()?;
        let (session, body) = decode_body(&plain, text)?;
        let opened = Self::from_body(
            identity,
            namespace,
            origin,
            subject,
            session,
            derived_at_unix_nanos,
            body,
        )?;
        if !matches!(
            (&opened.body, entry_body),
            (
                DerivationBody::Assertions(_),
                SpaceDerivationBody::AssertionSet(_)
            ) | (
                DerivationBody::Abandoned { .. } | DerivationBody::Failed(_),
                SpaceDerivationBody::TerminalSettlement(_)
            ) | (
                DerivationBody::Graph(_),
                SpaceDerivationBody::AuthoredGraph(_)
            )
        ) {
            return Err(SpaceDerivationCorruption::BodyEncoding.into());
        }
        Ok(opened)
    }

    /// Opens a sealed body and re-validates the record it carries.
    pub fn open(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        subject: Option<SubjectId>,
        derived_at_unix_nanos: u64,
        sealed: DerivationSeal<'_>,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Self, SpaceDerivationError> {
        let plain = open_derivation_seal(identity, origin, subject, sealed.bytes, keys)?;
        let (session, body) = decode_body(&plain, sealed.source_text)?;
        Ok(Self::from_body(
            identity,
            namespace,
            origin,
            subject,
            session,
            derived_at_unix_nanos,
            body,
        )?)
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }
    pub fn origin(&self) -> DerivationOrigin {
        self.origin
    }
    pub fn subject(&self) -> Option<SubjectId> {
        self.subject
    }
    pub fn session(&self) -> SessionId {
        self.session
    }
    pub fn derived_at_unix_nanos(&self) -> u64 {
        self.derived_at_unix_nanos
    }
    /// Attaches the model tokens the attempt behind this derivation spent.
    #[must_use]
    pub fn with_usage(mut self, usage: Option<DerivationUsage>) -> Self {
        self.usage = usage;
        self
    }

    /// Attaches the questions an extracted memory answers (HyPE); refused for
    /// any other body.
    pub fn with_questions(
        mut self,
        questions: Vec<HypeQuestion>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        hype::check_hype_questions(&questions)?;
        let DerivationBody::Assertions(set) = &mut self.body else {
            return Err(SpaceDerivationInvalid::SettlementOrigin);
        };
        Arc::get_mut(set)
            .ok_or(SpaceDerivationInvalid::SettlementOrigin)?
            .questions = questions;
        Ok(self)
    }

    /// The questions the extracted memory answers.
    pub fn questions(&self) -> &[HypeQuestion] {
        match &self.body {
            DerivationBody::Assertions(set) => &set.questions,
            _ => &[],
        }
    }

    pub fn authored_graph(&self) -> Option<&DerivedGraph> {
        match &self.body {
            DerivationBody::Graph(graph) => Some(graph),
            _ => None,
        }
    }

    /// Verify an assertion WAL entry whose original source has a committed withdrawal.
    pub fn verify_withdrawn_wal_entry(
        txn: &ReadTransaction,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        derived_at_unix_nanos: u64,
        entry: &SpaceDerivationEntry,
        keys: &dyn EntityKeys,
        lsn: Lsn,
    ) -> Result<bool, SpaceDerivationError> {
        let (
            SpaceDerivationOrigin::Extraction { memory_id },
            SpaceDerivationBody::AssertionSet(sealed),
        ) = (entry.origin(), entry.body())
        else {
            return Err(SpaceDerivationCorruption::BodyEncoding.into());
        };
        let origin = DerivationOrigin::Extraction { memory_id };
        let subject = entry.subject().map(SubjectId::from_bytes);
        let plain = open_derivation_seal(identity, origin, subject, sealed, keys)?;
        let mut reader = Reader::new(&plain);
        let session = reader
            .u64()
            .map(SessionId)
            .ok_or(SpaceDerivationCorruption::BodyEncoding)?;
        if reader.u8() != Some(SETTLE_ASSERTIONS) {
            return Err(SpaceDerivationCorruption::BodyEncoding.into());
        }
        let sources = txn.open_table(MEMORIES_TABLE)?;
        if sources.get(memory_id.to_be_bytes())?.is_some_and(|row| {
            let row = row.value();
            row.subject() != subject || row.session() != session
        }) {
            return Err(OwnerRefusal::WrongScope.into());
        }

        let key = origin.key();
        let current = read_space_derivation_receipt(txn, identity, origin)?;
        let receipt = if let Some(current) = current.filter(|current| current.lsn == lsn) {
            current
        } else {
            let history = match txn.open_table(SUPERSEDED_RECEIPTS) {
                Ok(table) => table,
                Err(redb::TableError::TableDoesNotExist(_)) => return Ok(false),
                Err(error) => return Err(error.into()),
            };
            let Some(stored) = history.get((key, lsn.raw()))? else {
                return Ok(false);
            };
            decode_receipt(stored.value(), identity, key)?
        };
        let digest = sealed_body_digest(
            identity,
            namespace,
            origin,
            subject,
            derived_at_unix_nanos,
            &plain,
            keys,
        )?;
        if receipt.lsn != lsn || receipt.namespace != namespace || receipt.body_digest != digest {
            return Err(SpaceDerivationCorruption::ConflictingRepeat.into());
        }
        Ok(true)
    }

    pub fn may_queue_entities(&self) -> bool {
        match &self.body {
            DerivationBody::Graph(graph) => !graph.entities().is_empty(),
            DerivationBody::Assertions(set) => set.rows.rows().any(|row| {
                space_assertion::fillers(row.assertion())
                    .any(|(_, filler)| matches!(filler.value, Value::Entity { .. }))
                    || row
                        .assertion()
                        .attribution()
                        .iter()
                        .any(|step| matches!(step.agent, AttributionAgent::Entity(_)))
            }),
            DerivationBody::Abandoned { .. } | DerivationBody::Failed(_) => false,
        }
    }

    fn scope(&self) -> RowScope {
        RowScope::new(self.namespace, self.identity.space())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DerivedCounts {
    pub entities: u32,
    pub mentions: u32,
    pub statements: u32,
    pub relations: u32,
    /// Current claims the record's retractions tombstoned.
    pub retracted: u32,
    /// Merge proposals the record stored.
    pub proposals: u32,
    /// Extracted statements and relations left out: a statement of a kind the
    /// space's schema does not admit for its predicate, and a statement or
    /// relation naming an entity whose merge ends at a deleted entity.
    pub dropped: u32,
    /// Facts the source asserts under a predicate that filed no claim because
    /// no entity subject is bound.
    pub claims_unbound: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpaceStatementDocument {
    pub space: SpaceId,
    pub id: StatementId,
    pub subject_name: String,
    pub predicate_id: u64,
    pub predicate_name: String,
    pub object_text: String,
    pub kind: StatementKind,
    pub confidence: f32,
    pub extracted_at_unix_ms: u64,
    pub session_id: u64,
}

impl SpaceStatementDocument {
    /// Project the subject and object fields of an exact-space lexical document.
    /// Memory subjects have no subject name.
    pub fn project_text<E>(
        subject: SubjectRef,
        object: Option<&StatementObject>,
        subject_name: impl FnOnce(EntityId) -> Result<Option<String>, E>,
        object_name: impl FnOnce(EntityId) -> Result<Option<String>, E>,
    ) -> Result<Option<(String, String)>, E> {
        let subject_name = match subject {
            SubjectRef::Entity(id) => match subject_name(id)? {
                Some(name) => name,
                None => return Ok(None),
            },
            SubjectRef::Memory(_) => String::new(),
            SubjectRef::Pending(_) => return Ok(None),
        };
        let object_text = match object {
            Some(StatementObject::Entity(id)) => object_name(*id)?.unwrap_or_default(),
            Some(StatementObject::Value(value)) => match value {
                StatementValue::Text(text) => text.clone(),
                StatementValue::Integer(n) => n.to_string(),
                StatementValue::Float(n) => n.to_string(),
                StatementValue::Bool(b) => b.to_string(),
                StatementValue::UnixNanos(n) => n.to_string(),
                StatementValue::Blob(_) => String::new(),
                StatementValue::Time(time) => time.to_string(),
            },
            _ => String::new(),
        };
        Ok(Some((subject_name, object_text)))
    }
}

/// Durable binding between a derivation origin and what its record applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceDerivationReceipt {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    origin: DerivationOrigin,
    body_digest: [u8; 32],
    lsn: Lsn,
    counts: DerivedCounts,
    stale: bool,
    extraction_revision: Option<u64>,
}

impl SpaceDerivationReceipt {
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }
    pub fn counts(&self) -> DerivedCounts {
        self.counts
    }
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    pub fn origin(&self) -> DerivationOrigin {
        self.origin
    }
    pub fn extraction_revision(&self) -> Option<u64> {
        self.extraction_revision
    }

    /// True when the extraction memory was gone and only the queue row was settled.
    pub fn is_stale(&self) -> bool {
        self.stale
    }
}

/// `Applied` wrote rows; `Stale` settled the queue row of a memory that is no
/// longer active; `ExactRepeat` found the same record already applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceDerivationOutcome {
    Applied(SpaceDerivationReceipt),
    Stale(SpaceDerivationReceipt),
    ExactRepeat(SpaceDerivationReceipt),
}

impl SpaceDerivationOutcome {
    pub fn receipt(&self) -> &SpaceDerivationReceipt {
        match self {
            Self::Applied(r) | Self::Stale(r) | Self::ExactRepeat(r) => r,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpaceDerivationApplied {
    outcome: SpaceDerivationOutcome,
    entities: Vec<EntityId>,
    relations: Vec<RelationId>,
    retracted: Vec<StatementId>,
    documents: Vec<SpaceStatementDocument>,
    search_documents: Vec<DerivedSearchDocument>,
    extraction_receipt: Option<DerivationReceipt>,
    committed: CommittedObjects,
}

impl SpaceDerivationApplied {
    pub fn outcome(&self) -> &SpaceDerivationOutcome {
        &self.outcome
    }
    /// The resolved id of each derived entity, in record order; empty unless applied.
    pub fn entities(&self) -> &[EntityId] {
        &self.entities
    }
    /// The stored id of each derived relation, in record order; empty unless applied.
    pub fn relations(&self) -> &[RelationId] {
        &self.relations
    }
    /// The claims the record's retractions tombstoned; their lexical
    /// documents leave the space's statement index. Empty unless applied.
    pub fn retracted(&self) -> &[StatementId] {
        &self.retracted
    }
    /// Lexical documents for statements whose subject is a named entity.
    pub fn into_documents(self) -> Vec<SpaceStatementDocument> {
        self.documents
    }

    pub fn search_documents(&self) -> &[DerivedSearchDocument] {
        &self.search_documents
    }

    pub fn extraction_receipt(&self) -> Option<&DerivationReceipt> {
        self.extraction_receipt.as_ref()
    }

    /// Takes the graph objects the derivation committed; empty unless applied.
    pub fn take_committed(&mut self) -> CommittedObjects {
        std::mem::take(&mut self.committed)
    }

    fn settled(outcome: SpaceDerivationOutcome) -> Self {
        Self {
            outcome,
            entities: Vec::new(),
            relations: Vec::new(),
            retracted: Vec::new(),
            documents: Vec::new(),
            search_documents: Vec::new(),
            extraction_receipt: None,
            committed: CommittedObjects::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Apply.
// ---------------------------------------------------------------------------

const FAILED_MEMORY_WRITES: TableDefinition<[u8; 16], (u64, u32)> =
    TableDefinition::new("__space_settlement_failed_memory_writes");
const MEMORY_WRITES: TableDefinition<[u8; 16], (u64, u32)> =
    TableDefinition::new("__space_settlement_memory_writes");
const WRITE_MEMORIES: TableDefinition<(u64, u32), [u8; 16]> =
    TableDefinition::new("__space_settlement_write_memories");

/// Accept a memory's write into the settlement ledger with its stage
/// obligations. A memory written without its vector (`embedding`) also waits
/// for its embedding before its write settles.
#[cfg(target_os = "linux")]
pub fn admit_memory_write(
    txn: &WriteTransaction,
    memory_id: MemoryId,
    lsn: Lsn,
    member: u32,
    at_unix_nanos: u64,
    embedding: bool,
) -> Result<(), SettlementError> {
    use redb::ReadableTableMetadata;

    let first_lsn = txn
        .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)?
        .get(())?
        .is_none_or(|next| next.value() <= 1);
    if first_lsn && txn.open_table(MEMORIES_TABLE)?.is_empty()? {
        crate::space_settlement::initialize_settlement(txn)?;
    }
    let root = WriteKey::new(lsn.raw(), member);
    let obligations = embedding
        .then_some(Stage::Embedding)
        .into_iter()
        .chain([Stage::Extraction, Stage::AutoEdges, Stage::TemporalEdges])
        .map(|stage| memory_obligation(root, memory_id, stage))
        .collect();
    apply_transition(
        txn,
        Transition::new(root, root, ProgressChange::Accept { obligations })
            .with_event_time(at_unix_nanos),
    )?;
    txn.open_table(MEMORY_WRITES)?
        .insert(memory_id.to_be_bytes(), (root.lsn(), root.member()))?;
    txn.open_table(WRITE_MEMORIES)?
        .insert((root.lsn(), root.member()), memory_id.to_be_bytes())?;
    Ok(())
}

/// Removes the write-to-memory index rows of a memory leaving the space.
pub fn remove_memory_write_identity(
    txn: &WriteTransaction,
    memory_id: MemoryId,
) -> Result<(), SettlementError> {
    let id = memory_id.to_be_bytes();
    let active = txn
        .open_table(MEMORY_WRITES)?
        .get(id)?
        .map(|row| row.value());
    let failed = txn
        .open_table(FAILED_MEMORY_WRITES)?
        .get(id)?
        .map(|row| row.value());
    let mut writes = txn.open_table(WRITE_MEMORIES)?;
    for key in active.into_iter().chain(failed) {
        writes.remove(key)?;
    }
    Ok(())
}

/// The write that admitted this memory, whether its processing is still
/// running or one of its stages failed: a failed stage leaves the write's
/// independent stages to settle against it.
pub fn memory_write_root(
    txn: &WriteTransaction,
    memory_id: MemoryId,
) -> Result<Option<WriteKey>, SettlementError> {
    if let Some(root) = active_memory_write_root(txn, memory_id)? {
        return Ok(Some(root));
    }
    memory_write_key(&txn.open_table(FAILED_MEMORY_WRITES)?, memory_id)
}

/// The write that admitted this memory while none of its stages has failed.
fn active_memory_write_root(
    txn: &WriteTransaction,
    memory_id: MemoryId,
) -> Result<Option<WriteKey>, SettlementError> {
    memory_write_key(&txn.open_table(MEMORY_WRITES)?, memory_id)
}

/// Settles extraction and its dependent stages as skipped in the admission transaction.
pub fn skip_memory_extraction(
    txn: &WriteTransaction,
    memory_id: MemoryId,
    at_unix_nanos: u64,
) -> Result<(), SettlementError> {
    let root = memory_write_root(txn, memory_id)?.ok_or(SettlementError::Inconsistent)?;
    crate::space_settlement::skip_extraction_on_admission(
        txn,
        root,
        memory_obligation(root, memory_id, Stage::Extraction),
        at_unix_nanos,
    )
}

impl WriteKey {
    /// Look up the memory admitted by this write in the caller's snapshot.
    pub fn memory_id(self, txn: &ReadTransaction) -> Result<Option<MemoryId>, SettlementError> {
        let table = match txn.open_table(WRITE_MEMORIES) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let memory_id = table
            .get((self.lsn(), self.member()))?
            .map(|row| MemoryId::from_be_bytes(row.value()));
        Ok(memory_id)
    }

    /// Look up the write that admitted this memory in the caller's snapshot.
    pub fn for_memory(
        txn: &ReadTransaction,
        memory_id: MemoryId,
    ) -> Result<Option<Self>, SettlementError> {
        for definition in [MEMORY_WRITES, FAILED_MEMORY_WRITES] {
            match txn.open_table(definition) {
                Ok(table) => {
                    if let Some(root) = memory_write_key(&table, memory_id)? {
                        return Ok(Some(root));
                    }
                }
                Err(redb::TableError::TableDoesNotExist(_)) => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(None)
    }
}

fn memory_write_key(
    table: &impl ReadableTable<[u8; 16], (u64, u32)>,
    memory_id: MemoryId,
) -> Result<Option<WriteKey>, SettlementError> {
    Ok(table.get(memory_id.to_be_bytes())?.map(|row| {
        let (lsn, member) = row.value();
        WriteKey::new(lsn, member)
    }))
}

pub fn memory_obligation(root: WriteKey, memory_id: MemoryId, stage: Stage) -> Obligation {
    Obligation::new(stage, memory_id.to_be_bytes(), root.lsn())
}

fn failure_cause_code(cause: FailureCause) -> u8 {
    match cause {
        FailureCause::PermanentProviderFailure => 1,
        FailureCause::RetryExhausted => 2,
        FailureCause::PublicationFailed => 3,
        FailureCause::InvalidData => 4,
    }
}

fn record_failed_memory_write(
    txn: &WriteTransaction,
    memory: MemoryId,
    root: WriteKey,
) -> Result<(), SpaceDerivationError> {
    let item = memory.to_be_bytes();
    txn.open_table(FAILED_MEMORY_WRITES)?
        .insert(item, (root.lsn(), root.member()))?;
    txn.open_table(MEMORY_WRITES)?.remove(item)?;
    Ok(())
}

pub fn outstanding_extraction_write(
    txn: &WriteTransaction,
    memory: MemoryId,
) -> Result<Option<WriteKey>, SettlementError> {
    let Some(root) = memory_write_root(txn, memory)? else {
        return Ok(None);
    };
    let obligation = memory_obligation(root, memory, Stage::Extraction);
    Ok(obligation_is_open(txn, root, obligation)?.then_some(root))
}

fn derivation_settlement_error(error: SettlementError) -> SpaceDerivationError {
    match error {
        SettlementError::Table(error) => error.into(),
        SettlementError::Storage(error) => error.into(),
        other => SpaceDerivationError::Settlement(other),
    }
}

/// Applies the record, advances the generation's next LSN past `lsn`, and
/// commits `txn` as one atomic step. A refusal commits nothing.
pub fn commit_space_derivation(
    txn: StatementWriteTransaction,
    derivation: &SpaceDerivation,
    keys: &dyn EntityKeys,
    lsn: Lsn,
) -> Result<SpaceDerivationApplied, SpaceDerivationError> {
    let mut applied = commit_space_derivations(txn, std::slice::from_ref(derivation), keys, lsn)?;
    Ok(applied.pop().expect("one derivation was committed"))
}

/// Moves the generation's next LSN past `lsn`; it never moves back.
fn advance_next_lsn(txn: &WriteTransaction, lsn: Lsn) -> Result<(), SpaceDerivationError> {
    let mut table = txn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)?;
    let current = table.get(&())?.map_or(0, |value| value.value());
    table.insert(&(), &lsn.raw().saturating_add(1).max(current))?;
    Ok(())
}

/// Writes the derived graph, the extraction queue row removal and the receipt
/// in `txn`. A refusal leaves the caller's transaction unusable for commit:
/// the caller drops it. Repeating a recorded origin with the same content
/// writes nothing; with different content it is corruption.
pub fn apply_space_derivation_in_txn(
    txn: &StatementWriteTransaction,
    derivation: &SpaceDerivation,
    keys: &dyn EntityKeys,
    lsn: Lsn,
) -> Result<SpaceDerivationApplied, SpaceDerivationError> {
    // The planner's speculative apply uses CHECK_LSN and aborts its transaction.
    let member = (lsn != batch::CHECK_LSN).then_some(0);
    let (applied, history) = apply_space_derivation_member(txn, derivation, keys, lsn, member)?;
    if member.is_some() {
        history.append(txn, derivation.derived_at_unix_nanos, lsn)?;
    }
    Ok(applied)
}

/// History events a derivation records, grouped by the memory whose log they join.
#[derive(Default)]
struct DerivationHistory(BTreeMap<MemoryId, Vec<HistoryEvent>>);

impl DerivationHistory {
    fn record(&mut self, memory: MemoryId, change: HistoryChange, by_memory: Option<MemoryId>) {
        self.0.entry(memory).or_default().push(HistoryEvent {
            change,
            by_memory,
            actor: None,
        });
    }

    fn extend(&mut self, member: Self) {
        for (memory, events) in member.0 {
            self.0.entry(memory).or_default().extend(events);
        }
    }

    fn append(
        self,
        txn: &StatementWriteTransaction,
        at: u64,
        lsn: Lsn,
    ) -> Result<(), SpaceDerivationError> {
        for (memory, events) in self.0 {
            append_history(txn, memory, at, lsn.raw(), &events, txn.history_retention()).map_err(
                |error| match error {
                    HistoryStoreError::Table(error) => SpaceDerivationError::Table(error),
                    HistoryStoreError::Storage(error) => SpaceDerivationError::Storage(error),
                    other => SpaceDerivationCorruption::History(other).into(),
                },
            )?;
        }
        Ok(())
    }
}

pub fn related_error(error: RelatedIndexError) -> SpaceDerivationError {
    match error {
        RelatedIndexError::Table(error) => error.into(),
        RelatedIndexError::Storage(error) => error.into(),
        other => SpaceDerivationCorruption::Related(other).into(),
    }
}

/// Refreshes `memory`'s membership in the relation-pair group of `relation`.
pub fn refresh_relation_pair(
    txn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    relation: [u8; 16],
) -> Result<(), SpaceDerivationError> {
    refresh_relation_pair_membership(txn, scope, memory, relation).map_err(|error| match error {
        RelatedPairError::Index(error) => related_error(error),
        RelatedPairError::Edge(error) => error.into(),
    })
}

/// Related-memory strength of a confidence in thousandths.
fn confidence_strength(confidence: f32) -> u32 {
    (confidence * 1_000.0).round() as u32
}

/// Records the history and related-memory membership of what an assertion set
/// changed for `memory`, net of the source's previous set:
/// - a fact statement the memory newly evidences is added, and one its
///   previous set alone kept live is retracted;
/// - a relation the memory newly evidences is added; one it no longer
///   evidences is tombstoned when it held the last evidence, otherwise loses
///   the memory's evidence, and the memory leaves its related group;
/// - each mentioned entity joins the memory's related groups, and an entity
///   the memory no longer mentions leaves them.
///
/// A fact or relation both sets publish under one id is unchanged.
fn record_published_assertions(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    rows: &GraphRows,
    history: &mut DerivationHistory,
) -> Result<(), SpaceDerivationError> {
    let previous = &rows.previous;
    let published_facts: HashSet<StatementId> = rows.statements.iter().copied().collect();
    let published_relations: HashSet<RelationId> = rows.relations.iter().copied().collect();
    let statements = txn.open_statement_rows()?;
    let is_fact = |id: StatementId| -> Result<bool, SpaceDerivationError> {
        let Some(row) = statements.get(&id.to_bytes())? else {
            return Ok(false);
        };
        let statement = crate::tables::statement::statement_from_metadata(&row.value())
            .ok_or(StatementOpError::DecodeFailed)?;
        Ok(statement.kind == StatementKind::Fact)
    };
    let mut cited_before = HashSet::with_capacity(previous.facts.len());
    for (id, withdrawal) in &previous.facts {
        if matches!(withdrawal, StatementWithdrawal::Untouched) {
            continue;
        }
        cited_before.insert(*id);
        if let StatementWithdrawal::Retired(before) = withdrawal {
            if !published_facts.contains(id) && is_fact(*id)? {
                history.record(
                    memory,
                    HistoryChange::FactRetracted(Arc::new(before.clone())),
                    Some(memory),
                );
            }
        }
    }
    let mut seen = HashSet::with_capacity(rows.statements.len());
    for &id in &rows.statements {
        if seen.insert(id) && !cited_before.contains(&id) && is_fact(id)? {
            history.record(
                memory,
                HistoryChange::FactAdded(id.to_bytes()),
                Some(memory),
            );
        }
    }
    drop(statements);
    let mut evidenced_before = HashSet::with_capacity(previous.relations.len());
    for withdrawal in &previous.relations {
        let (before, change) = match withdrawal {
            RelationWithdrawal::Tombstoned(before) => {
                (before, HistoryChange::RelationTombstoned(*before))
            }
            RelationWithdrawal::EvidenceDropped(before) => (
                before,
                HistoryChange::EvidenceDropped(HistoryEvidence::Relation {
                    before: *before,
                    evidence: memory,
                }),
            ),
        };
        let id = RelationId::from_bytes(before.id);
        evidenced_before.insert(id);
        if published_relations.contains(&id) {
            continue;
        }
        history.record(memory, change, Some(memory));
        refresh_relation_pair(txn, scope, memory, before.id)?;
    }
    let mentioned: HashSet<EntityId> = rows.entities.iter().copied().collect();
    for entity in previous
        .entities
        .iter()
        .filter(|entity| !mentioned.contains(entity))
    {
        set_related_membership(
            txn,
            scope,
            RelatedAnchor::Entity(u128::from_be_bytes(entity.to_bytes())),
            memory,
            None,
        )
        .map_err(related_error)?;
    }
    for entity in &rows.entities {
        set_related_membership(
            txn,
            scope,
            RelatedAnchor::Entity(u128::from_be_bytes(entity.to_bytes())),
            memory,
            Some(confidence_strength(1.0)),
        )
        .map_err(related_error)?;
    }
    for relation in &rows.relations {
        if txn
            .open_table(RELATION_METADATA_TABLE)?
            .get(&relation.to_bytes())?
            .is_none()
        {
            return Err(RelationOpError::NotFound(*relation).into());
        }
        if !evidenced_before.contains(relation) {
            history.record(
                memory,
                HistoryChange::RelationAdded(relation.to_bytes()),
                Some(memory),
            );
        }
        refresh_relation_pair(txn, scope, memory, relation.to_bytes())?;
    }
    Ok(())
}

/// The statement objects a claim stored as `stored` committed, by how its
/// cell ended: a claim folded into one on record committed none.
fn statement_objects(
    ending: &crate::statement::CellEnding,
    stored: StatementId,
    kind: StatementKind,
    subject: EntityId,
    predicate: String,
    polarity: AssertionPolarity,
) -> Vec<CommittedObject> {
    use crate::statement::CellEnding;
    match ending {
        CellEnding::Folded { .. } => Vec::new(),
        CellEnding::Won {
            superseded,
            chain_root,
        } if !superseded.is_empty() => superseded
            .iter()
            .map(|&old| CommittedObject::StatementSuperseded {
                old,
                new: stored,
                chain_root: *chain_root,
            })
            .collect(),
        CellEnding::Admitted
        | CellEnding::Scheduled { .. }
        | CellEnding::Won { .. }
        | CellEnding::Lost { .. }
        | CellEnding::Contested { .. } => vec![CommittedObject::StatementCreated {
            id: stored,
            kind,
            subject,
            predicate,
            confidence: 1.0,
            polarity,
        }],
    }
}

/// A relation a derivation asks to store, with the name its committed
/// object reports: its open label's wording, else its type's name.
struct RelationRequest {
    id: RelationId,
    label: String,
    from: EntityId,
    to: EntityId,
}

fn relation_request(
    txn: &WriteTransaction,
    relation: &Relation,
) -> Result<RelationRequest, SpaceDerivationError> {
    let label = match &relation.open_label {
        Some(label) => label.text.clone(),
        None => txn
            .open_table(crate::tables::relation_type::RELATION_TYPES_TABLE)?
            .get(&relation.relation_type.raw())?
            .map(|row| row.value().name)
            .unwrap_or_default(),
    };
    Ok(RelationRequest {
        id: relation.id,
        label,
        from: relation.from_entity,
        to: relation.to_entity,
    })
}

impl RelationRequest {
    /// The object storing this request as `stored` committed: none when it
    /// folded into a relation already on record.
    fn committed(
        self,
        stored: RelationId,
        predecessor: Option<&RelationPredecessor>,
    ) -> Option<CommittedObject> {
        match predecessor {
            Some(predecessor) => Some(CommittedObject::RelationSuperseded {
                old: predecessor.superseded(),
                new: stored,
            }),
            None if stored == self.id => Some(CommittedObject::RelationCreated {
                id: stored,
                relation_type: self.label,
                from: self.from,
                to: self.to,
            }),
            None => None,
        }
    }
}

/// Records a relation `predecessor` superseded by a new one: each memory that
/// evidenced it logs the supersession and leaves the relation's related group,
/// and `newer`, the memory whose relation superseded it, supersedes it.
fn record_relation_supersession(
    txn: &WriteTransaction,
    scope: RowScope,
    predecessor: RelationPredecessor,
    history: &mut DerivationHistory,
    newer: Option<(MemoryId, &mut memory_links::Supersessions)>,
) -> Result<(), SpaceDerivationError> {
    let (before, evidence) = predecessor.into_parts();
    let mut seen = HashSet::new();
    let mut newer = newer;
    for memory in evidence.into_iter().map(MemoryId::from_be_bytes) {
        if seen.insert(memory) {
            history.record(memory, HistoryChange::RelationSuperseded(before), None);
            refresh_relation_pair(txn, scope, memory, before.id)?;
            if let Some((by, supersessions)) = newer.as_mut() {
                supersessions.record(*by, memory);
            }
        }
    }
    Ok(())
}

enum AssertionGeneration {
    Ready(AssertionPredecessor),
    AlreadyPublished(SpaceDerivationApplied),
}

struct AssertionPredecessor {
    source: MemoryMetadata,
    previous: Option<AssertionSetRows>,
    ticket: Option<SchemaRebuildTicket>,
    times: BTreeMap<u32, Option<AssertionTimeBounds>>,
}

impl SpaceDerivation {
    /// Fence a prepared result against the owner that is about to append it.
    pub fn check_assertion_generation(
        &self,
        txn: &StatementWriteTransaction,
        keys: &dyn EntityKeys,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        active_schema: SchemaGenerationId,
    ) -> Result<Option<SpaceDerivationApplied>, SpaceDerivationError> {
        if (self.identity, self.namespace) != (identity, namespace) {
            return Err(OwnerRefusal::WrongScope.into());
        }
        let DerivationBody::Assertions(set) = &self.body else {
            return Ok(None);
        };
        match check_assertion_generation(txn, self, set, keys)? {
            AssertionGeneration::AlreadyPublished(applied) => Ok(Some(applied)),
            AssertionGeneration::Ready(_) if set.rows.schema_generation_id() != active_schema => {
                Err(OwnerRefusal::StaleSchemaGeneration.into())
            }
            AssertionGeneration::Ready(_) => Ok(None),
        }
    }
}

fn check_assertion_generation(
    txn: &StatementWriteTransaction,
    derivation: &SpaceDerivation,
    set: &RecordedAssertionSet,
    keys: &dyn EntityKeys,
) -> Result<AssertionGeneration, SpaceDerivationError> {
    let memory = set.rows.key().memory_id();
    let scope = derivation.scope();
    let source = active_memory(txn, scope, memory)?.ok_or(OwnerRefusal::SourceNotActive)?;
    if source.subject() != derivation.subject || source.session() != derivation.session {
        return Err(OwnerRefusal::WrongScope.into());
    }
    if source.encoded_at_lsn != set.rows.source_revision() {
        return Err(OwnerRefusal::StaleSourceRevision.into());
    }
    let bytes = open_source_text(txn, keys, memory)?.ok_or(OwnerRefusal::SourceNotActive)?;
    let text = source_str(&bytes)?;
    let generation = set.rows.key().generation();
    let table = SpaceAssertionTable::new(
        derivation.identity,
        derivation.namespace,
        keys,
        ASSERTION_LIMITS,
    );
    let stored = table.read_in_txn(txn, memory, derivation.subject, text)?;
    let previous = if let Some((lsn, previous)) = stored {
        let active = previous.key().generation();
        if generation == active {
            let receipt = stored_derivation_receipt(txn, derivation)?
                .filter(|receipt| receipt.lsn == lsn)
                .ok_or(SpaceDerivationCorruption::ReceiptEncoding)?;
            let mut applied =
                SpaceDerivationApplied::settled(SpaceDerivationOutcome::ExactRepeat(receipt));
            applied.extraction_receipt = Some(previous.receipt().clone());
            return Ok(AssertionGeneration::AlreadyPublished(applied));
        }
        if generation < active {
            return Err(OwnerRefusal::StaleDerivationGeneration.into());
        }
        if active.next().map_err(OwnerRefusal::from)? != generation {
            return Err(OwnerRefusal::ReservationExpired.into());
        }
        Some(previous)
    } else {
        if generation.get() != 1 {
            return Err(OwnerRefusal::ReservationExpired.into());
        }
        None
    };
    if txn
        .open_table(EXTRACTION_QUEUE_TABLE)?
        .get(memory.to_be_bytes())?
        .is_none()
    {
        return Err(OwnerRefusal::ReservationExpired.into());
    }
    check_active_schema(txn, set.rows.schema_generation_id())?;
    let ticket = assertion_ticket(txn, derivation, set)?;
    let times = ValidatedCandidateGraph::new(
        set.rows.key(),
        set.rows.schema_generation_id(),
        set.rows.assertions().iter(),
    )
    .map_err(OwnerRefusal::from)?
    .resolve_times()
    .into_iter()
    .map(|(ordinal, time)| {
        time.map(|time| (ordinal, time))
            .map_err(|fault| OwnerRefusal::Projection {
                ordinal,
                reason: fault.reason(),
            })
    })
    .collect::<Result<_, _>>()?;
    for assertion in set.rows.assertions() {
        admission_graph::validate_source(assertion, text).map_err(|reason| {
            OwnerRefusal::Projection {
                ordinal: assertion.id(),
                reason,
            }
        })?;
    }
    if let StageState::Completed(findings) = set.rows.receipt().detect() {
        for finding in findings.as_slice() {
            finding
                .span
                .slice(text)
                .map_err(AssertionTableError::from)?;
        }
    }
    Ok(AssertionGeneration::Ready(AssertionPredecessor {
        source,
        previous,
        ticket,
        times,
    }))
}

fn stored_derivation_receipt(
    txn: &WriteTransaction,
    derivation: &SpaceDerivation,
) -> Result<Option<SpaceDerivationReceipt>, SpaceDerivationError> {
    let key = derivation.origin.key();
    let table = txn.open_table(RECEIPTS)?;
    let stored = table
        .get(key)?
        .map(|row| decode_receipt(row.value(), derivation.identity, key))
        .transpose()?;
    if stored.is_some_and(|receipt| receipt.namespace != derivation.namespace) {
        return Err(SpaceDerivationCorruption::WrongOwner.into());
    }
    Ok(stored)
}

fn apply_space_derivation_member(
    txn: &StatementWriteTransaction,
    derivation: &SpaceDerivation,
    keys: &dyn EntityKeys,
    lsn: Lsn,
    member: Option<u32>,
) -> Result<(SpaceDerivationApplied, DerivationHistory), SpaceDerivationError> {
    let settled = |outcome| {
        Ok((
            SpaceDerivationApplied::settled(outcome),
            DerivationHistory::default(),
        ))
    };
    if lsn == Lsn::ZERO {
        return Err(SpaceDerivationError::MissingLsn);
    }
    let scope = derivation.scope();
    let digest = body_digest(derivation, keys)?;
    let mut receipt = SpaceDerivationReceipt {
        identity: derivation.identity,
        namespace: derivation.namespace,
        origin: derivation.origin,
        body_digest: digest,
        lsn,
        counts: DerivedCounts::default(),
        stale: false,
        extraction_revision: None,
    };
    let mut extraction_receipt = None;
    let rows = match &derivation.body {
        DerivationBody::Assertions(set) => {
            let predecessor = match check_assertion_generation(txn, derivation, set, keys) {
                Ok(AssertionGeneration::Ready(predecessor)) => predecessor,
                Ok(AssertionGeneration::AlreadyPublished(applied)) => {
                    return Ok((applied, DerivationHistory::default()))
                }
                Err(SpaceDerivationError::Assertion(OwnerRefusal::StaleDerivationGeneration))
                    if member.is_some() =>
                {
                    let key = derivation.origin.key();
                    let history = txn.open_table(SUPERSEDED_RECEIPTS)?;
                    let Some(stored) = history.get((key, lsn.raw()))? else {
                        return Err(OwnerRefusal::StaleDerivationGeneration.into());
                    };
                    let stored = decode_receipt(stored.value(), derivation.identity, key)?;
                    if stored.lsn != lsn
                        || stored.namespace != derivation.namespace
                        || stored.body_digest != digest
                    {
                        return Err(SpaceDerivationCorruption::ConflictingRepeat.into());
                    }
                    return settled(SpaceDerivationOutcome::ExactRepeat(stored));
                }
                Err(error) => return Err(error),
            };
            let mut rows = crate::space_settlement::observations::measure(
                set.rows.key().memory_id(),
                set.rows.source_revision(),
                brain_core::derivation_timing::Stage::StatementIndexing,
                || {
                    commit_stage(CommitStage::StatementIndexing, || {
                        apply_prepared_assertion_set(txn, derivation, set, keys, lsn, predecessor)
                    })
                },
            )?;
            txn.open_table(FAILED_RECEIPTS)?
                .remove(set.rows.key().memory_id().to_be_bytes())?;
            if member.is_some() {
                let mut published = rows;
                let mut history = std::mem::take(&mut published.history);
                commit_stage(
                    CommitStage::MemoryLinks,
                    || -> Result<(), SpaceDerivationError> {
                        record_published_assertions(
                            txn,
                            scope,
                            set.rows.key().memory_id(),
                            &published,
                            &mut history,
                        )?;
                        memory_links::publish_memory_links(
                            txn,
                            derivation.identity,
                            scope,
                            set.rows.key().memory_id(),
                            &published,
                            derivation.derived_at_unix_nanos,
                        )?;
                        Ok(())
                    },
                )?;
                published.history = history;
                rows = published;
            }
            receipt.extraction_revision = Some(set.rows.source_revision());
            extraction_receipt = Some(set.rows.receipt().clone());
            rows
        }
        DerivationBody::Failed(failed) => {
            let memory = failed.key.memory_id();
            // A failure already recorded at this LSN is an exact repeat
            // whatever has happened to its source since: replay recognises
            // its own record before judging the source.
            let mut failed_receipts = txn.open_table(FAILED_RECEIPTS)?;
            if let Some(prior) = failed_receipts.get(memory.to_be_bytes())? {
                let (previous_lsn, derived_at, sealed) = prior.value();
                if Lsn(previous_lsn) == lsn {
                    let previous = SpaceDerivation::open(
                        derivation.identity,
                        derivation.namespace,
                        derivation.origin,
                        derivation.subject,
                        derived_at,
                        DerivationSeal {
                            bytes: sealed,
                            source_text: None,
                        },
                        keys,
                    )?;
                    if previous != *derivation {
                        return Err(SpaceDerivationCorruption::ConflictingRepeat.into());
                    }
                    receipt.extraction_revision = Some(failed.source_revision);
                    let mut applied = SpaceDerivationApplied::settled(
                        SpaceDerivationOutcome::ExactRepeat(receipt),
                    );
                    applied.extraction_receipt = Some(failed.receipt.clone());
                    return Ok((applied, DerivationHistory::default()));
                }
            }
            let source = active_memory(txn, scope, memory)?.ok_or(OwnerRefusal::SourceNotActive)?;
            if source.subject() != derivation.subject || source.session() != derivation.session {
                return Err(OwnerRefusal::WrongScope.into());
            }
            if source.encoded_at_lsn != failed.source_revision {
                return Err(OwnerRefusal::StaleSourceRevision.into());
            }
            let text = open_source_text(txn, keys, memory)?.ok_or(OwnerRefusal::SourceNotActive)?;
            let text = source_str(&text)?;
            let active = SpaceAssertionTable::for_generation(
                derivation.identity,
                derivation.namespace,
                keys,
            )
            .read_in_txn(txn, memory, derivation.subject, text)?;
            let expected = match active {
                Some((_, set)) => set.key().generation().next(),
                None => DerivationGeneration::new(1),
            }
            .map_err(OwnerRefusal::from)?;
            if expected != failed.key.generation()
                || txn
                    .open_table(EXTRACTION_QUEUE_TABLE)?
                    .get(memory.to_be_bytes())?
                    .is_none()
            {
                return Err(OwnerRefusal::ReservationExpired.into());
            }
            check_active_schema(txn, failed.schema_generation_id)?;
            if let StageState::Completed(findings) = failed.receipt.detect() {
                for finding in findings.as_slice() {
                    finding
                        .span
                        .slice(text)
                        .map_err(AssertionTableError::from)?;
                }
            }
            let sealed = derivation.seal_body(keys)?;
            failed_receipts.insert(
                memory.to_be_bytes(),
                (
                    lsn.raw(),
                    derivation.derived_at_unix_nanos,
                    sealed.as_slice(),
                ),
            )?;
            if let Some(ticket) = schema_ticket_for_attempt(
                txn,
                derivation.identity,
                derivation.namespace,
                memory,
                failed.schema_generation_id,
                failed.source_revision,
            )? {
                SchemaRebuildState::account_ticket(
                    txn,
                    derivation.identity,
                    derivation.namespace,
                    &ticket,
                    SchemaTicketOutcome::Failed,
                )
                .map_err(schema_rebuild_error)?;
            }
            receipt.extraction_revision = Some(failed.source_revision);
            extraction_receipt = Some(failed.receipt.clone());
            GraphRows::default()
        }
        DerivationBody::Graph(graph) => {
            if let Some(stored) = stored_derivation_receipt(txn, derivation)? {
                if stored.body_digest != digest || stored.origin != derivation.origin {
                    return Err(SpaceDerivationCorruption::ConflictingRepeat.into());
                }
                return settled(SpaceDerivationOutcome::ExactRepeat(stored));
            }
            apply_graph(txn, derivation, graph, keys, scope, member.is_some())?
        }
        DerivationBody::Abandoned { .. } => {
            let DerivationOrigin::Extraction { memory_id } = derivation.origin else {
                return Err(SpaceDerivationInvalid::SettlementOrigin.into());
            };
            let source = active_memory(txn, scope, memory_id)?;
            if source.as_ref().is_some_and(|row| {
                row.subject() != derivation.subject || row.session() != derivation.session
            }) {
                return Err(OwnerRefusal::WrongScope.into());
            }
            receipt.stale = source.is_none();
            if let Some(stored) = stored_derivation_receipt(txn, derivation)? {
                if stored.body_digest == digest {
                    return settled(SpaceDerivationOutcome::ExactRepeat(stored));
                }
            }
            GraphRows::default()
        }
    };
    for entity in rows.entities.iter().chain(&rows.actors) {
        entity_embed_enqueue(txn, *entity, derivation.derived_at_unix_nanos)?;
    }
    let mut obliged = false;
    if let DerivationOrigin::Extraction { memory_id } = derivation.origin {
        extraction_queue_remove(txn, memory_id)?;
        if let Some(member) = member {
            if let Some(root) =
                outstanding_extraction_write(txn, memory_id).map_err(derivation_settlement_error)?
            {
                let progress = DerivationProgress {
                    root,
                    memory_id,
                    operation: batch::graph_progress_key(lsn, member),
                    at: derivation.derived_at_unix_nanos,
                };
                if receipt.stale {
                    progress.record(
                        txn,
                        0,
                        ProgressChange::Skip(memory_obligation(root, memory_id, Stage::Extraction)),
                    )?;
                } else {
                    progress.apply(txn, &derivation.body, &rows, derivation.usage)?;
                }
                obliged = true;
            }
        }
    }
    if member.is_some() && !obliged && !receipt.stale {
        for subject in rows.unobliged_lexical_subjects(derivation.origin) {
            lexical_publication::track_lexical_change(
                txn,
                lexical_publication::PendingLexicalChange::new(lsn, subject),
            )
            .map_err(derivation_settlement_error)?;
        }
    }
    receipt.counts = rows.counts;
    let previous = stored_derivation_receipt(txn, derivation)?;
    if !matches!(
        derivation.body,
        DerivationBody::Abandoned { .. } | DerivationBody::Failed(_)
    ) || previous.is_none_or(|prior| prior.extraction_revision.is_none())
    {
        let key = derivation.origin.key();
        if let Some(previous) = previous.filter(|prior| prior.extraction_revision.is_some()) {
            txn.open_table(SUPERSEDED_RECEIPTS)?.insert(
                (key, previous.lsn.raw()),
                encode_receipt(previous).as_slice(),
            )?;
        }
        write_receipt(txn, key, receipt)?;
    }
    if let (Some(_), Some(stage_receipt)) = (member, &extraction_receipt) {
        let (key, schema) = match &derivation.body {
            DerivationBody::Assertions(set) => (set.rows.key(), set.rows.schema_generation_id()),
            DerivationBody::Failed(failed) => (failed.key, failed.schema_generation_id),
            _ => unreachable!("stage receipts belong to assertion attempts"),
        };
        DerivationSummary::new(key, schema, Some(stage_receipt)).render(None);
    }
    let committed = if receipt.stale {
        CommittedObjects::default()
    } else {
        let source = match derivation.origin {
            DerivationOrigin::Extraction { memory_id } => Some(memory_id),
            DerivationOrigin::Request { .. } => None,
        };
        CommittedObjects::new(source, derivation.derived_at_unix_nanos, rows.objects)
    };
    Ok((
        SpaceDerivationApplied {
            outcome: if receipt.stale {
                SpaceDerivationOutcome::Stale(receipt)
            } else {
                SpaceDerivationOutcome::Applied(receipt)
            },
            entities: rows.entities,
            relations: rows.relations,
            retracted: rows.retracted,
            documents: rows.documents,
            search_documents: rows.search_documents,
            extraction_receipt,
            committed,
        },
        rows.history,
    ))
}

struct DerivationProgress {
    root: WriteKey,
    memory_id: MemoryId,
    operation: WriteKey,
    at: u64,
}

impl DerivationProgress {
    fn record(
        &self,
        txn: &WriteTransaction,
        step: u32,
        change: ProgressChange,
    ) -> Result<(), SpaceDerivationError> {
        let operation = WriteKey::new(self.operation.lsn(), self.operation.member() + step);
        apply_transition(
            txn,
            Transition::new(operation, self.root, change).with_event_time(self.at),
        )
        .map_err(derivation_settlement_error)
    }

    fn complete(
        &self,
        txn: &WriteTransaction,
        stage: Stage,
        step: u32,
        count: u64,
        extracted: Option<ExtractionYield>,
        successors: Vec<Obligation>,
    ) -> Result<(), SpaceDerivationError> {
        let obligation = memory_obligation(self.root, self.memory_id, stage);
        self.record(txn, step, ProgressChange::Start(obligation))?;
        self.record(
            txn,
            step + 1,
            ProgressChange::Complete {
                obligation,
                count,
                extracted,
                successors,
            },
        )
    }

    fn apply(
        &self,
        txn: &WriteTransaction,
        body: &DerivationBody,
        rows: &GraphRows,
        usage: Option<DerivationUsage>,
    ) -> Result<(), SpaceDerivationError> {
        let failure = match body {
            DerivationBody::Abandoned { cause, .. } => Some(*cause),
            DerivationBody::Failed(failed) => Some(failed.failure_cause()),
            DerivationBody::Graph(_) | DerivationBody::Assertions(_) => None,
        };
        if let Some(cause) = failure {
            let obligation = memory_obligation(self.root, self.memory_id, Stage::Extraction);
            self.record(txn, 0, ProgressChange::Start(obligation))?;
            self.record(txn, 1, ProgressChange::Fail { obligation, cause })?;
            return record_failed_memory_write(txn, self.memory_id, self.root);
        }

        let mut publications = Vec::new();
        let publishes = rows.publishes();
        if publishes {
            publications.push(Obligation::new(
                Stage::LexicalPublication,
                self.memory_id.to_be_bytes(),
                self.operation.lsn(),
            ));
        }
        let mut running_vectors = Vec::new();
        let mut seen = HashSet::with_capacity(rows.statements.len());
        for id in rows.statements.iter().filter(|id| seen.insert(**id)) {
            let token = crate::space_statement_vectors::statement_embed_token(txn, *id)
                .map_err(derivation_statement_vector_error)?;
            if let Some(token) = token {
                let entry = Obligation::new(Stage::StatementVectors, id.to_bytes(), token);
                if crate::space_statement_vectors::associate_write(txn, self.root, entry)
                    .map_err(derivation_statement_vector_error)?
                {
                    running_vectors.push(entry);
                }
                publications.push(entry);
            }
        }
        let extracted = ExtractionYield {
            entities: rows.counts.entities,
            statements: rows.counts.statements,
            relations: rows.counts.relations,
            dropped: rows.counts.dropped,
            usage,
        };
        self.complete(
            txn,
            Stage::Extraction,
            0,
            1,
            Some(extracted),
            vec![memory_obligation(
                self.root,
                self.memory_id,
                Stage::EntityResolution,
            )],
        )?;
        self.complete(
            txn,
            Stage::EntityResolution,
            2,
            u64::from(rows.counts.entities),
            None,
            vec![memory_obligation(
                self.root,
                self.memory_id,
                Stage::StatementIndexing,
            )],
        )?;
        self.complete(
            txn,
            Stage::StatementIndexing,
            4,
            u64::from(rows.counts.statements),
            None,
            publications,
        )?;
        if publishes {
            lexical_publication::track(txn, self.root, self.memory_id, self.operation)
                .map_err(derivation_settlement_error)?;
        }
        for entry in running_vectors {
            crate::space_statement_vectors::start_associated_write(txn, self.root, entry, self.at)
                .map_err(derivation_statement_vector_error)?;
        }
        Ok(())
    }
}

fn derivation_statement_vector_error(
    error: crate::SpaceEntityVectorsError,
) -> SpaceDerivationError {
    match error {
        crate::SpaceEntityVectorsError::Table(error) => error.into(),
        crate::SpaceEntityVectorsError::Storage(error) => error.into(),
        other => SpaceDerivationError::StatementVectors(other),
    }
}

/// Reads a derivation receipt only when its owner matches `identity`.
pub fn read_space_derivation_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    origin: DerivationOrigin,
) -> Result<Option<SpaceDerivationReceipt>, SpaceDerivationError> {
    let key = origin.key();
    match txn.open_table(RECEIPTS) {
        Ok(table) => table
            .get(key)?
            .map(|v| decode_receipt(v.value(), identity, key))
            .transpose(),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Project the last terminal failed attempt for an authorized live revision.
pub fn read_failed_derivation_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    row: &MemoryMetadata,
    keys: &dyn SubjectDataKeys,
    limit: usize,
) -> Result<Option<brain_protocol::ops::assertion_read::DerivationReceiptView>, SpaceDerivationError>
{
    read_failed_derivation(txn, identity, scope, row, keys)?
        .map(|failed| {
            receipts::project_stage_receipt(failed.schema_generation(), failed.receipt(), limit)
        })
        .transpose()
        .map_err(|_| SpaceDerivationCorruption::ReceiptEncoding.into())
}

/// A terminal failed derivation for the memory's current source revision.
pub struct FailedDerivationRead {
    publication: Lsn,
    failed: Arc<FailedDerivation>,
}

impl FailedDerivationRead {
    pub const fn publication(&self) -> Lsn {
        self.publication
    }

    pub fn schema_generation(&self) -> SchemaGenerationId {
        self.failed.schema_generation_id
    }

    pub fn generation(&self) -> DerivationGeneration {
        self.failed.key.generation()
    }

    pub fn receipt(&self) -> &DerivationReceipt {
        &self.failed.receipt
    }
}

pub fn read_failed_derivation(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    scope: RowScope,
    row: &MemoryMetadata,
    keys: &dyn SubjectDataKeys,
) -> Result<Option<FailedDerivationRead>, SpaceDerivationError> {
    if identity.space() != scope.space()
        || !row.is_active()
        || !scope.owns(row.namespace_id, row.space_id_bytes)
    {
        return Ok(None);
    }
    let table = match txn.open_table(FAILED_RECEIPTS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let memory_id = row.memory_id();
    let Some(stored) = table.get(memory_id.to_be_bytes())? else {
        return Ok(None);
    };
    let (publication, derived_at, sealed) = stored.value();
    let derivation = SpaceDerivation::open(
        identity,
        scope.namespace(),
        DerivationOrigin::Extraction { memory_id },
        row.subject(),
        derived_at,
        DerivationSeal {
            bytes: sealed,
            source_text: None,
        },
        keys,
    )?;
    let DerivationBody::Failed(failed) = derivation.body else {
        return Err(SpaceDerivationCorruption::BodyEncoding.into());
    };
    if failed.source_revision != row.encoded_at_lsn {
        return Ok(None);
    }
    Ok(Some(FailedDerivationRead {
        publication: Lsn(publication),
        failed,
    }))
}

pub fn discard_failed_derivation_receipt(
    txn: &WriteTransaction,
    memory: MemoryId,
) -> Result<(), SpaceDerivationError> {
    txn.open_table(FAILED_RECEIPTS)?
        .remove(memory.to_be_bytes())?;
    Ok(())
}

/// Read the terminal publication position without opening the source's seal.
pub fn read_failed_derivation_lsn(
    txn: &ReadTransaction,
    memory: MemoryId,
) -> Result<Option<Lsn>, SpaceDerivationError> {
    let table = match txn.open_table(FAILED_RECEIPTS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let lsn = table
        .get(memory.to_be_bytes())?
        .map(|row| Lsn(row.value().0));
    Ok(lsn)
}

#[derive(Default)]
struct GraphRows {
    history: DerivationHistory,
    previous: PreviousProjection,
    statements: Vec<StatementId>,
    entities: Vec<EntityId>,
    /// Entities created for the memory's declared actors that it does not
    /// mention.
    actors: Vec<EntityId>,
    relations: Vec<RelationId>,
    retracted: Vec<StatementId>,
    documents: Vec<SpaceStatementDocument>,
    counts: DerivedCounts,
    search_documents: Vec<DerivedSearchDocument>,
    supersessions: memory_links::Supersessions,
    objects: Vec<CommittedObject>,
}

impl GraphRows {
    /// Whether the rows change a statement document: the derivation's source
    /// has a lexical publication to make.
    fn publishes(&self) -> bool {
        !self.documents.is_empty()
            || !self.search_documents.is_empty()
            || !self.retracted.is_empty()
    }

    /// The statement documents a committed derivation of `origin` changed
    /// when no write's lexical publication follows them: a re-derived source,
    /// or each fact and evidence source a graph write wrote.
    fn unobliged_lexical_subjects(&self, origin: DerivationOrigin) -> Vec<LexicalSubject> {
        match origin {
            DerivationOrigin::Extraction { memory_id } => {
                if self.publishes() {
                    vec![LexicalSubject::Source(memory_id)]
                } else {
                    Vec::new()
                }
            }
            DerivationOrigin::Request { .. } => self
                .documents
                .iter()
                .map(|document| LexicalSubject::Fact(document.id))
                .chain(self.retracted.iter().map(|&id| LexicalSubject::Fact(id)))
                .chain(
                    self.search_documents
                        .iter()
                        .map(|document| LexicalSubject::Source(document.source())),
                )
                .collect(),
        }
    }
}

/// What a re-derivation withdrew from its source's previous assertion set,
/// held until the new set is published so history records the net change.
#[derive(Default)]
struct PreviousProjection {
    facts: Vec<(StatementId, StatementWithdrawal)>,
    relations: Vec<RelationWithdrawal>,
    entities: Vec<EntityId>,
}

fn apply_graph(
    txn: &StatementWriteTransaction,
    derivation: &SpaceDerivation,
    graph: &DerivedGraph,
    keys: &dyn EntityKeys,
    scope: RowScope,
    commit: bool,
) -> Result<GraphRows, SpaceDerivationError> {
    require_unused_ids(txn, graph)?;
    for relation in &graph.relations {
        for node in [relation.from, relation.to] {
            if let DerivedNode::Existing(id) = node {
                if !live_entity_in(txn, scope, id)? {
                    return Err(SpaceDerivationError::EntityNotFound(id));
                }
            }
        }
        for &id in &relation.evidence {
            if active_memory(txn, scope, id)?.is_none() {
                return Err(SpaceDerivationError::EvidenceNotFound(id));
            }
        }
    }
    let at = derivation.derived_at_unix_nanos;
    // The declared types an entity's spelling may already be held under. An
    // open class tags entities and holds none by name.
    let mut scope_types = Vec::new();
    if !graph.entities.is_empty() {
        let table = txn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?;
        let rows = txn.open_table(ENTITY_TYPES_TABLE)?;
        for (namespace, space) in TypeScope::space(scope.namespace_id, scope.space_id_bytes).chain()
        {
            for entry in table.range((namespace, space, "")..=(namespace, space, "\u{10FFFF}"))? {
                let id = entry?.1.value();
                let declared = rows.get(id)?.is_some_and(|row| row.value().is_declared());
                if declared {
                    scope_types.push(EntityTypeId::from(id));
                }
            }
        }
        scope_types.sort_unstable_by_key(|id| id.raw());
        scope_types.dedup();
    }
    let mut rows = GraphRows::default();
    for entity in &graph.entities {
        let entity_type = entity_type_id(txn, scope, &entity.entity_type)?;
        let payload = if entity.attributes.is_empty() {
            MentionPayload::named(entity.spelling.clone())
        } else {
            MentionPayload::new(
                entity.spelling.clone(),
                AttributeIntent::Set(entity.attributes.clone()),
            )
        };
        let mention = |payload, recorded_at_unix_nanos| MentionWrite {
            subject: derivation.subject,
            session: derivation.session,
            memory_id: NO_CITING_MEMORY,
            recorded_at_unix_nanos,
            payload,
        };
        let mut held = None;
        for &candidate_type in &scope_types {
            match tag_holder(txn, keys, scope, candidate_type, &entity.spelling)? {
                TagHolder::Direct(id) => {
                    held = Some(id);
                    break;
                }
                TagHolder::Merged { id, into } => {
                    return Err(EntityOpError::Merged { id, into }.into())
                }
                TagHolder::Vacant | TagHolder::Deleted => {}
            }
        }
        let id = if let Some(id) = held {
            entity_mention_record(txn, keys, id, &mention(payload, at))?;
            id
        } else {
            let id = entity_resolve_or_create(
                txn,
                keys,
                scope,
                entity.id,
                entity_type,
                &mention(payload, at),
            )?;
            if id == entity.id {
                rows.objects.push(CommittedObject::EntityCreated {
                    id,
                    entity_type,
                    name: entity.spelling.clone(),
                });
            }
            id
        };
        txn.open_table(ENTITY_BY_TYPE_TABLE)?.insert(
            (
                scope.namespace_id,
                scope.space_id_bytes,
                entity_type.raw(),
                id.to_bytes(),
            ),
            (),
        )?;
        for (alias, after) in entity.aliases.iter().zip(1u64..) {
            entity_mention_record(
                txn,
                keys,
                id,
                &mention(
                    MentionPayload::named(alias.clone()),
                    at.saturating_add(after),
                ),
            )?;
        }
        rows.entities.push(id);
        rows.counts.entities += 1;
        rows.counts.mentions += 1 + entity.aliases.len() as u32;
    }
    if let Some(subject) = derivation.subject {
        let held = |node: DerivedNode| match node {
            DerivedNode::Derived(ordinal) => rows.entities[usize::from(ordinal)],
            DerivedNode::Existing(id) => id,
            DerivedNode::Memory => unreachable!("an authored relation endpoint is an entity"),
        };
        for derived in &graph.relations {
            let (from, to) = (held(derived.from), held(derived.to));
            if from == to {
                rows.counts.dropped += 1;
                continue;
            }
            let (relation_type, open_label) = authored_relation_type(txn, scope, derived)?;
            let relation = Relation {
                open_label,
                valid_from_unix_nanos: derived.valid_from_unix_nanos,
                valid_to_unix_nanos: derived.valid_to_unix_nanos,
                ..Relation::new_root(
                    derived.id,
                    relation_type,
                    from,
                    to,
                    derived.confidence,
                    derived.evidence.clone(),
                    derived.extractor_id,
                    at,
                    false,
                )
            };
            let attribution = RelationAttribution::Subject { subject, keys };
            let requested = relation_request(txn, &relation)?;
            let (id, predecessor) = relation_create_with_supersession(
                txn,
                scope,
                &attribution,
                derivation.session,
                &relation,
                at,
            )?;
            if commit {
                rows.objects
                    .extend(requested.committed(id, predecessor.as_ref()));
            }
            if let (true, Some(predecessor)) = (commit, predecessor) {
                record_relation_supersession(txn, scope, predecessor, &mut rows.history, None)?;
            }
            if commit {
                for &memory in &relation.evidence {
                    rows.history
                        .record(memory, HistoryChange::RelationAdded(id.to_bytes()), None);
                    refresh_relation_pair(txn, scope, memory, id.to_bytes())?;
                }
            }
            let from_name = entity_name(txn, keys, from)?.unwrap_or_default();
            let to_name = entity_name(txn, keys, to)?.unwrap_or_default();
            let surface = relation.open_label.as_ref().map_or_else(
                || std::borrow::Cow::Owned(derived.relation_type.name().replace('_', " ")),
                |label| std::borrow::Cow::Borrowed(label.text.as_str()),
            );
            let mut text = format!("{from_name} {surface} {to_name}");
            text.truncate(text.floor_char_boundary(text.len().min(MAX_DERIVED_TEXT_BYTES)));
            for &memory in &relation.evidence {
                let row = active_memory(txn, scope, memory)?
                    .ok_or(SpaceDerivationError::EvidenceNotFound(memory))?;
                let Some(source_text) = open_source_text(txn, keys, memory)? else {
                    continue;
                };
                let Ok(evidence) = EvidenceSpan::whole(memory, source_str(&source_text)?) else {
                    continue;
                };
                let mut hash = blake3::Hasher::new_derive_key("brain:relation-search-document");
                hash.update(&derived.id.to_bytes());
                hash.update(&memory.to_be_bytes());
                let mut bytes = [0; 16];
                hash.finalize_xof().fill(&mut bytes);
                let document = DerivedSearchDocument::new(
                    StatementId::from_bytes(bytes),
                    evidence,
                    DerivedDocumentPath::Relationship { relation: id },
                    Vec::new(),
                    text.clone(),
                )?;
                documents::publish_document(
                    txn,
                    derivation.identity,
                    scope,
                    &document,
                    row.subject(),
                    keys,
                )?;
                rows.search_documents.push(document);
            }
            rows.relations.push(id);
            rows.counts.relations += 1;
        }
    }
    Ok(rows)
}

fn check_active_schema(
    txn: &WriteTransaction,
    generation: SchemaGenerationId,
) -> Result<(), SpaceDerivationError> {
    let table = txn.open_table(crate::MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?;
    if table
        .get(())?
        .is_some_and(|row| row.value().1 != *generation.as_bytes())
    {
        return Err(OwnerRefusal::StaleSchemaGeneration.into());
    }
    Ok(())
}

fn schema_rebuild_error(error: SchemaRebuildError) -> SpaceDerivationError {
    match error {
        SchemaRebuildError::Table(error) => error.into(),
        SchemaRebuildError::Storage(error) => error.into(),
        SchemaRebuildError::Queue(error) => error.into(),
        error => OwnerRefusal::Publication(Box::new(error)).into(),
    }
}

fn schema_ticket_for_attempt(
    txn: &WriteTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    memory: MemoryId,
    generation: SchemaGenerationId,
    source_revision: u64,
) -> Result<Option<SchemaRebuildTicket>, SpaceDerivationError> {
    let ticket = SchemaRebuildState::load_ticket_in_txn(txn, identity, namespace, memory)
        .map_err(schema_rebuild_error)?;
    if ticket.as_ref().is_some_and(|ticket| {
        ticket.target() == generation && ticket.source_revision() != source_revision
    }) {
        return Err(OwnerRefusal::TicketMismatch.into());
    }
    Ok(ticket)
}

fn assertion_ticket(
    txn: &WriteTransaction,
    derivation: &SpaceDerivation,
    set: &RecordedAssertionSet,
) -> Result<Option<SchemaRebuildTicket>, SpaceDerivationError> {
    let ticket = schema_ticket_for_attempt(
        txn,
        derivation.identity,
        derivation.namespace,
        set.rows.key().memory_id(),
        set.rows.schema_generation_id(),
        set.rows.source_revision(),
    )?;
    let current = ticket
        .as_ref()
        .filter(|ticket| ticket.target() == set.rows.schema_generation_id());
    if set.ticket.as_ref() != current {
        return Err(OwnerRefusal::TicketMismatch.into());
    }
    Ok(ticket)
}

const ASSERTION_WRITER: WriterChannel = WriterChannel::first_party(0);

fn apply_prepared_assertion_set(
    txn: &StatementWriteTransaction,
    derivation: &SpaceDerivation,
    set: &RecordedAssertionSet,
    keys: &dyn EntityKeys,
    lsn: Lsn,
    predecessor: AssertionPredecessor,
) -> Result<GraphRows, SpaceDerivationError> {
    let AssertionPredecessor {
        source,
        previous,
        ticket,
        times,
    } = predecessor;
    let scope = derivation.scope();
    let memory = set.rows.key().memory_id();
    let source_bytes = open_source_text(txn, keys, memory)?.ok_or(OwnerRefusal::SourceNotActive)?;
    let text = source_str(&source_bytes)?;
    let source_context = source
        .open_source_context(Some(keys), text)
        .map_err(citation_text_error)?;
    let tier = source
        .tier()
        .map_err(|_| StatementOpError::InvalidArgument("assertion memory tier is unreadable"))?;
    let effects = decode_assertion_effects(&set.rows, &set.effects, ASSERTION_LIMITS.max_bytes)?;
    let at = derivation.derived_at_unix_nanos;
    let mut rows = GraphRows::default();
    let projections = AssertionProjectionSource::new(scope, memory);
    AssertionProjection::remove_for_source(txn, memory)?;
    let source_claims = restatement::SourceClaims::load(txn, scope, memory, &source)?;
    if let Some(previous) = previous {
        let mut facts = HashSet::new();
        for row in previous.rows() {
            if row.assertion().nested() {
                continue;
            }
            // A retracted fact already withdrew its assertion's document
            // with everything else the assertion projected.
            let document = match documents::withdraw_document(
                txn,
                derivation.identity,
                scope,
                memory,
                assertion_document_id(row.id()),
                derivation.subject,
                keys,
            ) {
                Ok(document) => document,
                Err(SpaceDerivationError::Corruption(
                    SpaceDerivationCorruption::MissingProjection,
                )) => continue,
                Err(error) => return Err(error),
            };
            for &fact in document.facts() {
                if !facts.insert(fact) {
                    continue;
                }
                let withdrawal = projections.withdraw_statement(txn, fact, ASSERTION_WRITER, at)?;
                if matches!(withdrawal, StatementWithdrawal::Retired(_)) {
                    rows.retracted.push(fact);
                    rows.counts.retracted += 1;
                    rows.objects
                        .push(CommittedObject::StatementRetracted { id: fact });
                }
                rows.previous.facts.push((fact, withdrawal));
            }
        }
        let withdrawal = projections.withdraw(txn, at)?;
        rows.previous.relations = withdrawal.relations;
        rows.previous.entities = withdrawal.entities;
    }
    let mut ownership = AssertionMentionWrites::new(projections);
    let mut entities = HashSet::new();
    let writer = ASSERTION_WRITER;
    let extractor = ExtractorId::from(0_u32);
    if let StageState::Completed(receipt) = set.rows.receipt().admit() {
        rows.counts.dropped = receipt
            .outcomes()
            .iter()
            .filter(|row| matches!(row.disposition, AdmissionDisposition::Dropped(_)))
            .count() as u32;
    }
    // An entity this derivation creates is named by its creation spelling:
    // that spelling is its first sighting, and every other spelling the
    // memory cites for it is seen one instant later, so it renders as an alias.
    let mut created_here = HashSet::new();
    // A mention the memory makes (`mentioned`) links the memory to the
    // entity; a declared actor's mention only names the entity.
    let mut write_mention = |rows: &mut GraphRows, mention: &MentionEffect<'_>, mentioned: bool| {
        ownership.before_mention(txn, mention.entity)?;
        let mention_at = |spelling: &str, recorded_at_unix_nanos| MentionWrite {
            subject: derivation.subject,
            session: derivation.session,
            memory_id: memory,
            recorded_at_unix_nanos,
            payload: MentionPayload::named(spelling.to_owned()),
        };
        let mention_write = |spelling: &str| mention_at(spelling, at);
        let other_spelling = |entity: EntityId, spelling: &str, created: &HashSet<EntityId>| {
            mention_at(
                spelling,
                if created.contains(&entity) {
                    at.saturating_add(1)
                } else {
                    at
                },
            )
        };
        if let Some(creation) = &mention.creation {
            created_here.insert(mention.entity);
            match put_assertion_entity(
                txn,
                keys,
                scope,
                mention.entity,
                creation.entity_type,
                creation.kind.as_ref(),
                &mention_write(&creation.spelling),
            ) {
                Ok(()) => {
                    rows.objects.push(CommittedObject::EntityCreated {
                        id: mention.entity,
                        entity_type: creation.entity_type,
                        name: creation.spelling.clone(),
                    });
                    if !mentioned {
                        rows.actors.push(mention.entity);
                    }
                }
                Err(EntityOpError::DuplicateNameTag { existing, .. })
                    if existing == mention.entity && live_entity_in(txn, scope, existing)? =>
                {
                    entity_mention_record(txn, keys, existing, &mention_write(&creation.spelling))?;
                }
                Err(error) => return Err(error.into()),
            }
            for &candidate in &creation.candidates {
                merge_proposal_put(
                    txn,
                    mention.entity,
                    MergeProposal {
                        candidate,
                        score: SCORE_SCALE,
                        rule: ProposalRule::Extraction,
                        at_unix_nanos: at,
                    },
                )
                .map_err(EntityOpError::from)?;
            }
            if creation.spelling != mention.text {
                entity_mention_record(
                    txn,
                    keys,
                    mention.entity,
                    &other_spelling(mention.entity, &mention.text, &created_here),
                )?;
            }
        } else {
            if !live_entity_in(txn, scope, mention.entity)? {
                return Err(SpaceDerivationError::EntityNotFound(mention.entity));
            }
            if let Some(kind) = &mention.kind {
                entity_settle_kind(txn, mention.entity, kind)?;
            }
            entity_mention_record(
                txn,
                keys,
                mention.entity,
                &other_spelling(mention.entity, &mention.text, &created_here),
            )?;
        }
        if !mentioned {
            return Ok(());
        }
        if entities.insert(mention.entity) {
            ownership.link_mention(txn, mention.entity, at)?;
            rows.entities.push(mention.entity);
            rows.counts.entities += 1;
        }
        rows.counts.mentions += 1;
        Ok::<(), SpaceDerivationError>(())
    };
    let mut aliases = Vec::new();
    let mut open_vocabulary = OpenVocabulary::default();
    let edges = LabelledEdges::of(
        txn,
        derivation,
        &open_vocabulary,
        &effects.assertions,
        lsn,
        at,
    )?;
    let holds = crate::facet::HoldsPredicate::resolve_for_write(txn)?.map(|holds| holds.id());
    let mut holding_range = None;
    let dated_starts = DatedStarts::of(&effects.assertions, &times);
    let stated_ends = StatedEnds::of(&effects.assertions, &times, &dated_starts);
    let own_ends = OwnEnds::of(&effects.assertions, &times, &dated_starts, text);
    let tellers: HashMap<u32, &brain_core::nodes::Assertion> = effects
        .assertions
        .iter()
        .map(|projected| (projected.row.id().ordinal(), projected.row.assertion()))
        .collect();
    // Every mention is written in fact order before any fact projects: an
    // entity is created at its first mention, whichever fact uses it first.
    for projected in &effects.assertions {
        for mention in &projected.effects.mentions {
            write_mention(&mut rows, mention, true)?;
        }
    }
    tag_entity_classes(
        txn,
        scope,
        effects
            .assertions
            .iter()
            .flat_map(|projected| &projected.effects.classes),
        at,
    )?;
    // A memory's affirmations are applied before its denials, so a denial
    // meets the cell as the memory's own account leaves it: never a value the
    // same memory replaces in another of its facts.
    let mut edge_ends = EdgeEnds::default();
    let mut assertions = effects.assertions;
    assertions.sort_by_key(|projected| {
        projected.row.assertion().polarity() == AssertionPolarity::Negative
    });
    for projected in assertions {
        let row = projected.row;
        let assertion = row.assertion();
        let search_document = projected.search_document();
        let effects = projected.effects;
        let id = row.id();
        let span = assertion.span();
        let first = EvidenceSpan::new(memory, text, span.start(), span.end())
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
        aliases.extend(effects.aliases.into_owned());
        // Nested content projects only the claim of a self-report.
        if assertion.nested() && effects.statement.is_none() {
            continue;
        }
        rows.counts.claims_unbound += u32::from(effects.unbound);
        let resolved_time = times[&id.ordinal()];
        let posting_time = crate::space_occurrence::EventPostingTime::new(row, resolved_time)?;
        AssertionProjection::Occurrence(id).record(txn, memory, posting_time, at)?;
        let kind = assertion.kind();
        let property = states_open_property(assertion);
        // A told fact citing no time of its own is dated by its telling.
        let (dated_by, dated_time) = match effects.told_by.and_then(|teller| tellers.get(&teller)) {
            Some(&teller) if assertion.time().is_none_or(|time| time.span().is_none()) => {
                (teller, times[&teller.id()])
            }
            _ => (assertion, resolved_time),
        };
        let mut validity = FactValidity::of(
            assertion,
            dated_by,
            effects.statement.as_ref(),
            dated_time,
            effects.reference_unix_nanos,
            &dated_starts,
        );
        if let (true, None, Some(from), Some(statement)) = (
            property,
            validity.to,
            validity.from,
            effects.statement.as_ref(),
        ) {
            validity.to = StatedPiece::of(assertion, &statement.object)
                .and_then(|piece| stated_ends.continuation(&piece, from));
        }
        // A value this memory itself denies or reports a change away from
        // held until the memory's own end of it.
        if let (true, false, Some(piece)) = (
            property,
            assertion.nested(),
            effects
                .statement
                .as_ref()
                .and_then(|statement| StatedPiece::of(assertion, &statement.object)),
        ) {
            own_ends.close(&piece, cites_start(dated_by, dated_time), &mut validity);
        }
        // The canonical predicate the fact states, the one identity its
        // statement is filed under and its edges are keyed by.
        let canonical = if effects.statement.is_some() || !effects.edges.is_empty() {
            open_vocabulary.canonical(txn, derivation, assertion, lsn, at)?
        } else {
            None
        };

        let mut fact_ids = Vec::new();
        let mut event_id = None;
        // The fact's own statement, then the one each co-subject files
        // beside it.
        let filed = effects.statement.into_iter().chain(effects.shared);
        'statement: for (index, effect) in filed.enumerate() {
            let primary = index == 0;
            let statement_id = StatementId::from_bytes(match index {
                0 => projection_id(id, "brain:assertion-statement"),
                index => shared_projection_id(id, index),
            });
            let predicate_id = match effect.predicate {
                ProjectedPredicate::Declared(id) => id,
                ProjectedPredicate::Open | ProjectedPredicate::Property => {
                    canonical.ok_or(OwnerRefusal::EffectsMismatch)?
                }
            };
            if canonical != Some(predicate_id)
                || property != (effect.predicate == ProjectedPredicate::Property)
            {
                return Err(OwnerRefusal::EffectsMismatch.into());
            }
            if holds == Some(predicate_id)
                && violates_holding_range(
                    txn,
                    scope,
                    &mut holding_range,
                    effect.subject,
                    &effect.object,
                )?
            {
                record_holding_range_violation(memory, id.ordinal());
                continue 'statement;
            }
            let predicate_name = match effect.predicate {
                ProjectedPredicate::Declared(_) => None,
                ProjectedPredicate::Open => assertion
                    .predicate()
                    .map(|sense| sense.base_form().to_owned()),
                ProjectedPredicate::Property => assertion
                    .property()
                    .map(|property| property.name().to_owned()),
            };
            let predicate = {
                let predicates = txn.open_table(PREDICATES_TABLE)?;
                let row = predicates
                    .get(predicate_id.raw())?
                    .ok_or(OwnerRefusal::EffectsMismatch)?;
                row.value()
            };
            // A stated property value is a standing claim whatever verb stated
            // it: it holds from when it was stated until a later value of the
            // same property replaces it.
            let statement_kind =
                crate::tables::predicate::decode_kind_constraint(predicate.kind_constraint)
                    .unwrap_or(match kind {
                        AssertionKind::Event if !property => StatementKind::Event,
                        _ => StatementKind::Fact,
                    });
            let polarity = match assertion.polarity() {
                AssertionPolarity::Positive => Polarity::Affirmed,
                AssertionPolarity::Negative => Polarity::Denied,
            };
            let evidence = pack_evidence_ids(
                txn,
                scope,
                vec![memory],
                writer.source_group(),
                1.0,
                at,
                extractor,
            )?;
            let fact = CanonicalFact::new(
                effect.subject,
                predicate_id,
                effect.object.clone(),
                vec![first],
            )
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
            let mut statement = Statement::new_root(
                statement_id,
                statement_kind,
                SubjectRef::Entity(effect.subject),
                predicate_id,
                effect.object,
                polarity,
                tier,
                writer,
                1.0,
                evidence,
                extractor,
                at,
                1,
            );
            statement.asserted_by = derivation.subject;
            statement.modality =
                ClaimModality::of(assertion.modality()).ok_or(OwnerRefusal::EffectsMismatch)?;
            statement.valid_from_unix_nanos = validity.from;
            statement.valid_to_unix_nanos = validity.to;
            statement.event_at_unix_nanos = validity.event_at;
            if statement_kind == StatementKind::Event {
                statement.event_time = assertion.time().and_then(brain_core::StatedTime::of);
            }
            let ending = match &source_claims {
                None => txn.create_canonical_statement(
                    scope,
                    derivation.session,
                    &statement,
                    &fact,
                    keys,
                    at,
                )?,
                Some(claims) => {
                    let Some(restated) = claims.restated(&statement) else {
                        continue 'statement;
                    };
                    txn.restate_canonical_statement(scope, restated, &statement, &fact, keys, at)?
                }
            };
            let stored = ending.stored_id(statement.id);
            let shown_predicate = predicate_name
                .clone()
                .unwrap_or_else(|| predicate.name.clone());
            rows.objects.extend(statement_objects(
                &ending,
                stored,
                statement_kind,
                effect.subject,
                shown_predicate,
                assertion.polarity(),
            ));
            record_cell_ending(
                txn,
                scope,
                memory,
                stored,
                &ending,
                &mut rows.history,
                &mut rows.supersessions,
            )?;
            edge_ends.record(stored, &ending);
            fact_ids.push(stored);
            AssertionProjection::Statement(stored).record(txn, memory, posting_time, at)?;
            rows.statements.push(stored);
            rows.counts.statements += 1;
            if let Some((subject_name, object_text)) = SpaceStatementDocument::project_text(
                statement.subject,
                Some(&statement.object),
                |entity| entity_name(txn, keys, entity),
                |entity| entity_name(txn, keys, entity),
            )? {
                rows.documents.push(SpaceStatementDocument {
                    space: derivation.identity.space(),
                    id: stored,
                    subject_name,
                    predicate_id: u64::from(predicate_id.raw()),
                    predicate_name: predicate_name.unwrap_or(predicate.name),
                    object_text,
                    kind: statement_kind,
                    confidence: 1.0,
                    extracted_at_unix_ms: at / 1_000_000,
                    session_id: derivation.session.raw(),
                });
            }
            // A self-report's event is posted by the fact that tells it; one
            // event holds every participant of the fact.
            if primary && kind == AssertionKind::Event && !assertion.nested() {
                let event = EventId::from_source(
                    derivation.identity.generation(),
                    EventSourceKey::new(first, id.generation().get(), id.ordinal()),
                );
                let participants = effects
                    .mentions
                    .iter()
                    .filter(|mention| mention.role.is_some())
                    .map(|mention| EventParticipant::new(mention.entity, EventRole::Participant))
                    .collect();
                let contributions = vec![EventContribution::new(
                    EventSourceKey::new(first, id.generation().get(), id.ordinal()),
                    writer.source_group(),
                    stored,
                )];
                let times = EventTimes::new(
                    EventTime::Unresolved {
                        reason: UnresolvedEventTimeReason::Absent,
                    },
                    source_context
                        .as_ref()
                        .and_then(|source| source.created_at_for(span))
                        .and_then(|time| instant_nanos(time.value())),
                    at,
                );
                let record = EventRecord::new(
                    EventIdentity::Canonical(event),
                    None,
                    predicate_id,
                    times,
                    participants,
                    contributions,
                )
                .map_err(|_| SpaceDerivationInvalid::Event)?;
                crate::space_occurrence::EventPosting::publish_assertion(
                    txn,
                    scope,
                    &record,
                    row,
                    resolved_time,
                )?;
                event_id = Some(event);
            }
        }
        // Each stated amount beside the fact's value holds as the value of
        // the property it measures, from when the fact holds.
        let amount_validity = FactValidity::standing(
            dated_by,
            true,
            validity_bounds(dated_time),
            effects.reference_unix_nanos,
        );
        for (index, amount) in effects.amounts.into_iter().enumerate() {
            let property = brain_core::nodes::StateProperty::new(
                &amount.property,
                brain_core::nodes::PropertyValues::One,
            )
            .map_err(|_| OwnerRefusal::EffectsMismatch)?;
            let predicate_id = open_vocabulary.property(txn, derivation, &property, lsn, at)?;
            let polarity = match assertion.polarity() {
                AssertionPolarity::Positive => Polarity::Affirmed,
                AssertionPolarity::Negative => Polarity::Denied,
            };
            let evidence = pack_evidence_ids(
                txn,
                scope,
                vec![memory],
                writer.source_group(),
                1.0,
                at,
                extractor,
            )?;
            let fact = CanonicalFact::new(
                amount.holder,
                predicate_id,
                amount.object.clone(),
                vec![first],
            )
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
            let mut statement = Statement::new_root(
                StatementId::from_bytes(amount_projection_id(id, index)),
                StatementKind::Fact,
                SubjectRef::Entity(amount.holder),
                predicate_id,
                amount.object,
                polarity,
                tier,
                writer,
                1.0,
                evidence,
                extractor,
                at,
                1,
            );
            statement.asserted_by = derivation.subject;
            statement.modality =
                ClaimModality::of(assertion.modality()).ok_or(OwnerRefusal::EffectsMismatch)?;
            statement.valid_from_unix_nanos = amount_validity.from;
            statement.valid_to_unix_nanos = amount_validity.to;
            let ending = match &source_claims {
                None => txn.create_canonical_statement(
                    scope,
                    derivation.session,
                    &statement,
                    &fact,
                    keys,
                    at,
                )?,
                Some(claims) => {
                    let Some(restated) = claims.restated(&statement) else {
                        continue;
                    };
                    txn.restate_canonical_statement(scope, restated, &statement, &fact, keys, at)?
                }
            };
            let stored = ending.stored_id(statement.id);
            record_cell_ending(
                txn,
                scope,
                memory,
                stored,
                &ending,
                &mut rows.history,
                &mut rows.supersessions,
            )?;
            AssertionProjection::Statement(stored).record(txn, memory, posting_time, at)?;
            rows.statements.push(stored);
            rows.counts.statements += 1;
            if let Some((subject_name, object_text)) = SpaceStatementDocument::project_text(
                statement.subject,
                Some(&statement.object),
                |entity| entity_name(txn, keys, entity),
                |entity| entity_name(txn, keys, entity),
            )? {
                rows.documents.push(SpaceStatementDocument {
                    space: derivation.identity.space(),
                    id: stored,
                    subject_name,
                    predicate_id: u64::from(predicate_id.raw()),
                    predicate_name: amount.property,
                    object_text,
                    kind: StatementKind::Fact,
                    confidence: 1.0,
                    extracted_at_unix_ms: at / 1_000_000,
                    session_id: derivation.session.raw(),
                });
            }
        }

        // Each holding the fact states or marks is a standing claim of its
        // holder under the system `holds` predicate, from when the fact holds.
        // A holding that violates the range `brain:holds` declares is not
        // filed; the assertion stays stored.
        for (index, holding) in effects.holdings.into_iter().enumerate() {
            if violates_holding_range(
                txn,
                scope,
                &mut holding_range,
                holding.holder,
                &holding.object,
            )? {
                record_holding_range_violation(memory, id.ordinal());
                continue;
            }
            let predicate = {
                let predicates = txn.open_table(PREDICATES_TABLE)?;
                let row = predicates
                    .get(holding.predicate.raw())?
                    .ok_or(OwnerRefusal::EffectsMismatch)?;
                row.value()
            };
            let statement_kind =
                crate::tables::predicate::decode_kind_constraint(predicate.kind_constraint)
                    .unwrap_or(StatementKind::Attribute);
            let polarity = if holding.denied {
                Polarity::Denied
            } else {
                Polarity::Affirmed
            };
            let evidence = pack_evidence_ids(
                txn,
                scope,
                vec![memory],
                writer.source_group(),
                1.0,
                at,
                extractor,
            )?;
            let fact = CanonicalFact::new(
                holding.holder,
                holding.predicate,
                holding.object.clone(),
                vec![first],
            )
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
            let mut statement = Statement::new_root(
                StatementId::from_bytes(holding_projection_id(id, index)),
                statement_kind,
                SubjectRef::Entity(holding.holder),
                holding.predicate,
                holding.object,
                polarity,
                tier,
                writer,
                1.0,
                evidence,
                extractor,
                at,
                1,
            );
            statement.asserted_by = derivation.subject;
            statement.modality =
                ClaimModality::of(assertion.modality()).ok_or(OwnerRefusal::EffectsMismatch)?;
            statement.valid_from_unix_nanos = amount_validity.from;
            statement.valid_to_unix_nanos = amount_validity.to;
            let ending = match &source_claims {
                None => txn.create_canonical_statement(
                    scope,
                    derivation.session,
                    &statement,
                    &fact,
                    keys,
                    at,
                )?,
                Some(claims) => {
                    let Some(restated) = claims.restated(&statement) else {
                        continue;
                    };
                    txn.restate_canonical_statement(scope, restated, &statement, &fact, keys, at)?
                }
            };
            let stored = ending.stored_id(statement.id);
            record_cell_ending(
                txn,
                scope,
                memory,
                stored,
                &ending,
                &mut rows.history,
                &mut rows.supersessions,
            )?;
            AssertionProjection::Statement(stored).record(txn, memory, posting_time, at)?;
            rows.statements.push(stored);
            rows.counts.statements += 1;
            if let Some((subject_name, object_text)) = SpaceStatementDocument::project_text(
                statement.subject,
                Some(&statement.object),
                |entity| entity_name(txn, keys, entity),
                |entity| entity_name(txn, keys, entity),
            )? {
                rows.documents.push(SpaceStatementDocument {
                    space: derivation.identity.space(),
                    id: stored,
                    subject_name,
                    predicate_id: u64::from(holding.predicate.raw()),
                    predicate_name: predicate.name,
                    object_text,
                    kind: statement_kind,
                    confidence: 1.0,
                    extracted_at_unix_ms: at / 1_000_000,
                    session_id: derivation.session.raw(),
                });
            }
        }

        let mut primary = None;
        for edge in effects.edges {
            let stated = edges.stated(id, edge.holder, edge.ordinal);
            let id = RelationId::from_bytes(relation_projection_id(id, edge.holder, edge.ordinal));
            let (relation_type, open_label, is_primary, qualification, symmetric) =
                match edge.relation {
                    ProjectedRelation::Declared(relation_type) => (
                        relation_type,
                        None,
                        true,
                        RelationQualification {
                            polarity: assertion.polarity(),
                            modality: assertion.modality(),
                            recurrence: assertion.recurrence(),
                        },
                        false,
                    ),
                    ProjectedRelation::Related(role) => {
                        // An edge another fact of the memory already states
                        // is not projected again (see `edge_plan`).
                        let Some(stated) = stated.ok_or(OwnerRefusal::EffectsMismatch)? else {
                            continue;
                        };
                        let label = OpenRelationLabel::projected(
                            stated.text.clone(),
                            stated.definition.clone(),
                            stated.edge.role.clone(),
                            stated.edge.canonical,
                        )
                        .map_err(|_| OwnerRefusal::EffectsMismatch)?;
                        (
                            open_vocabulary.related_to(txn)?,
                            Some(label),
                            role.slot() == GenericRelationSlot::Object,
                            stated.edge.qualification,
                            stated.edge.symmetric,
                        )
                    }
                };
            let mut relation = Relation::new_root(
                id,
                relation_type,
                edge.from,
                edge.to,
                1.0,
                vec![memory],
                extractor,
                at,
                symmetric,
            )
            .with_assertion_qualification(qualification)
            .ok_or(OwnerRefusal::EffectsMismatch)?;
            relation.open_label = open_label;
            (relation.valid_from_unix_nanos, relation.valid_to_unix_nanos) = validity.edge_window();
            if source_claims
                .as_ref()
                .is_some_and(|claims| !claims.restates(&relation))
            {
                continue;
            }
            let attribution = match derivation.subject {
                Some(subject) => RelationAttribution::Subject { subject, keys },
                None => RelationAttribution::Unattributed,
            };
            let requested = relation_request(txn, &relation)?;
            let (relation, predecessor) = relation_create_with_supersession(
                txn,
                scope,
                &attribution,
                derivation.session,
                &relation,
                at,
            )?;
            rows.objects
                .extend(requested.committed(relation, predecessor.as_ref()));
            if let Some(predecessor) = predecessor {
                record_relation_supersession(
                    txn,
                    scope,
                    predecessor,
                    &mut rows.history,
                    Some((memory, &mut rows.supersessions)),
                )?;
            }
            projections.record_relation(txn, id, relation)?;
            AssertionProjection::Relation(relation).record(txn, memory, posting_time, at)?;
            // Two edges of one memory that fold into one stored relation are
            // one relation of its derivation.
            if !rows.relations.contains(&relation) {
                rows.relations.push(relation);
                rows.counts.relations += 1;
            }
            if is_primary && primary.is_none() {
                primary = Some(relation);
            }
        }
        let path = match primary {
            Some(relation) => DerivedDocumentPath::Relationship { relation },
            None => DerivedDocumentPath::Occurrence { event: event_id },
        };
        // A self-report's claim is searched through the fact that tells it.
        let (Some((restatement, proof)), false) = (search_document, assertion.nested()) else {
            continue;
        };
        let proof = EvidenceSpan::new(memory, text, proof.start(), proof.end())
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
        let document = DerivedSearchDocument::new(
            assertion_document_id(id),
            proof,
            path,
            fact_ids,
            restatement.to_owned(),
        )?;
        documents::publish_document(
            txn,
            derivation.identity,
            scope,
            &document,
            derivation.subject,
            keys,
        )?;
        AssertionProjection::Document(document.id()).record(txn, memory, posting_time, at)?;
        rows.search_documents.push(document);
    }
    // Every edge stating a value this memory's claims filed or ended holds
    // as long as the cell holds that value.
    if !edge_ends.is_empty() {
        edge_ends.apply(txn, scope, open_vocabulary.related_to(txn)?)?;
    }
    for mention in &effects.participants {
        write_mention(&mut rows, mention, false)?;
    }
    rows.search_documents.extend(hype::replace_hype_questions(
        txn,
        derivation.identity,
        scope,
        memory,
        text,
        derivation.subject,
        keys,
        &set.questions,
    )?);
    for alias in aliases {
        let span = alias.span();
        span.slice(text)
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
        let mention = MentionWrite {
            subject: derivation.subject,
            session: derivation.session,
            memory_id: memory,
            recorded_at_unix_nanos: at,
            payload: MentionPayload::named(alias.spelling()).with_resolved_from(span),
        };
        if entity_record_resolved_alias(txn, keys, alias.entity(), &mention)? {
            rows.counts.mentions += 1;
        }
    }
    ownership.record_mentions(txn)?;
    SpaceAssertionTable::new(
        derivation.identity,
        derivation.namespace,
        keys,
        ASSERTION_LIMITS,
    )
    .put(txn, &set.rows, derivation.subject, lsn)?;
    if let Some(ticket) = ticket {
        SchemaRebuildState::account_ticket(
            txn,
            derivation.identity,
            derivation.namespace,
            &ticket,
            SchemaTicketOutcome::Replaced,
        )
        .map_err(schema_rebuild_error)?;
    }
    if rows.counts.claims_unbound > 0 {
        brain_core::derivation_timing::claims_unbound(rows.counts.claims_unbound);
        tracing::debug!(
            target: "brain_ops::write_trace",
            memory_id = %format_args!("{:032x}", u128::from(memory)),
            claims_unbound = rows.counts.claims_unbound,
            "write: asserted facts filed no claim for want of a bound subject"
        );
    }
    Ok(rows)
}

/// Counts and traces one `brain:holds` claim the fact at `ordinal` of
/// `memory` states and does not file, because it violates the range the
/// schema declares for `brain:holds`. The assertion stays stored.
fn record_holding_range_violation(memory: MemoryId, ordinal: u32) {
    brain_core::derivation_timing::binding_repair(
        brain_core::derivation_timing::BindingRepair::HoldingRangeViolated,
    );
    tracing::debug!(
        target: "brain_ops::write_trace",
        memory_id = %format_args!("{:032x}", u128::from(memory)),
        ordinal,
        constraint = "holding_range",
        "write: holding violates the declared range of brain:holds; not filed"
    );
}

/// Whether `holder` holding `object` under `brain:holds` violates the range
/// the schema in force in `scope` declares: an entity recorded as an agent
/// kind held by one recorded as a non-agent kind ("Writing holds Joanna").
/// A held value that is no entity, or a side with no recorded kind, never
/// violates it, and every other holding keeps its declared part semantics
/// ("the tart holds raspberries"). `range` is read once, when first needed.
fn violates_holding_range(
    txn: &WriteTransaction,
    scope: RowScope,
    range: &mut Option<crate::attribution::HoldingRange>,
    holder: EntityId,
    object: &StatementObject,
) -> Result<bool, SpaceDerivationError> {
    let StatementObject::Entity(held) = *object else {
        return Ok(false);
    };
    let kind = |entity| -> Result<Option<String>, SpaceDerivationError> {
        Ok(entity_identity_get_inside_wtxn(txn, entity)?.and_then(|row| row.kind))
    };
    let (Some(holder), Some(held)) = (kind(holder)?, kind(held)?) else {
        return Ok(false);
    };
    let range = match range {
        Some(range) => range,
        unread => unread.insert(crate::attribution::HoldingRange::of_space_inside_wtxn(
            txn, scope,
        )?),
    };
    Ok(!range.admits(Some(&holder), Some(&held)))
}

/// When one projected fact holds and happened. Its statement and every edge
/// it projects carry this one validity, so a relation reads the same time as
/// the statement of the assertion that projected it; only an intended or
/// scheduled event's edges add the time it comes to pass.
///
/// - A standing claim — a state, or a stated property value whatever its
///   kind — holds from one start ([`standing_valid_from`]). A state's
///   window ends only where its time states an end ("until Friday",
///   "2024-01-01/2024-12-31"), never because the time names a day ("as of
///   today"); a property value holds until a later value of the property
///   replaces it.
/// - An event happened at its resolved start and is no standing claim, so it
///   has no validity ("Mia moved to Quito last month" → event_at only).
/// - An intended or scheduled event comes to pass at its resolved start: its
///   statement stays an event, and the edges it projects hold from that start
///   ("the standup moves to room 4 on Monday" → edges valid from Monday). One
///   with no resolved start projects edges with no validity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FactValidity {
    from: Option<u64>,
    to: Option<u64>,
    event_at: Option<u64>,
    /// The resolved start of an intended or scheduled event.
    comes_to_pass_at: Option<u64>,
}

impl FactValidity {
    /// An event happened at its resolved start and holds no window; an
    /// intended or scheduled one comes to pass at that start.
    fn event(
        modality: brain_core::nodes::Modality,
        (start, end): (Option<u64>, Option<u64>),
    ) -> Self {
        let event_at = end.and(start);
        let planned = matches!(
            modality,
            brain_core::nodes::Modality::Intended | brain_core::nodes::Modality::Scheduled
        );
        Self {
            from: None,
            to: None,
            event_at,
            comes_to_pass_at: event_at.filter(|_| planned),
        }
    }

    /// The window the fact's edges hold over: the claim's own window, else
    /// from the time an intended or scheduled event comes to pass.
    fn edge_window(self) -> (Option<u64>, Option<u64>) {
        (self.from.or(self.comes_to_pass_at), self.to)
    }

    /// A standing claim holds from [`standing_valid_from`] and ends where its
    /// cited time states an end ("until Friday"). A period that only bounds
    /// when a property value held ("during the June window") states no end
    /// of that value, nor does a period that ends in the unit its source was
    /// said in ("since Tuesday" through the day of writing).
    fn standing(
        assertion: &brain_core::nodes::Assertion,
        property: bool,
        (start, end): (Option<u64>, Option<u64>),
        reference: Option<u64>,
    ) -> Self {
        let time = assertion.time();
        let states_end = time.is_some_and(|time| time.states_end());
        let bounding = time.is_some_and(|time| {
            time.precision() == brain_core::time::TimePrecision::UnknownWithinRange
        });
        let start_unit_end = time.and_then(|time| match time.start_unit_end() {
            AssertionTimeBound::Known(point) | AssertionTimeBound::Uncertain(point) => {
                instant_nanos(point)
            }
            _ => None,
        });
        // A period whose last unit holds the reference instant ends where the
        // source was said: "chest pain since Tuesday", resolved through the
        // day of writing, says the state held then, never that it ended.
        let end_unit_start = time.and_then(|time| match time.end_unit_start() {
            AssertionTimeBound::Known(point) | AssertionTimeBound::Uncertain(point) => {
                instant_nanos(point)
            }
            _ => None,
        });
        let ends_when_said = matches!(
            (end_unit_start, reference, end),
            (Some(unit), Some(said), Some(end)) if unit <= said && said < end
        );
        // A time the fact only inherits from its memory, citing no words,
        // does not date the claim; the reference instant does.
        let cited = time
            .is_some_and(|time| time.span().is_some())
            .then_some(CitedPeriod {
                start,
                start_unit_end,
            });
        Self {
            from: standing_valid_from(cited, reference),
            to: end.filter(|_| states_end && (!property || !bounding) && !ends_when_said),
            event_at: None,
            comes_to_pass_at: None,
        }
    }

    /// The validity of one projected fact. A fact whose cited time is the
    /// value its statement states ("the filing deadline is March 3") is never
    /// dated by that time: it holds from the earliest dated start the
    /// memory's other facts give the same subject ("starting Monday the
    /// standup moves to 10:00"), else from the reference instant.
    fn of(
        assertion: &brain_core::nodes::Assertion,
        dated_by: &brain_core::nodes::Assertion,
        statement: Option<&assertion_projection::StatementEffect>,
        resolved_time: Option<AssertionTimeBounds>,
        reference: Option<u64>,
        dated_starts: &DatedStarts,
    ) -> Self {
        let property = states_open_property(assertion);
        if !property && assertion.kind() == AssertionKind::Event {
            return Self::event(assertion.modality(), validity_bounds(resolved_time));
        }
        if statement.is_some_and(|statement| value_is_cited_time(assertion, &statement.object)) {
            return Self {
                from: dated_starts.of_subject(assertion).or(reference),
                to: None,
                event_at: None,
                comes_to_pass_at: None,
            };
        }
        Self::standing(
            dated_by,
            property,
            validity_bounds(resolved_time),
            reference,
        )
    }
}

/// Whether a fact states a value of a property under an open predicate.
fn states_open_property(assertion: &brain_core::nodes::Assertion) -> bool {
    assertion.property().is_some()
        && assertion
            .predicate()
            .is_some_and(|sense| sense.resolution() == PredicateResolution::Open)
}

/// One stated value of one property of one subject, affirmed or denied.
#[derive(Clone, Debug, PartialEq)]
struct StatedPiece {
    subject: EntityId,
    property: String,
    object: StatementObject,
    affirmed: bool,
}

impl StatedPiece {
    fn of(assertion: &brain_core::nodes::Assertion, object: &StatementObject) -> Option<Self> {
        Some(Self {
            subject: crate::space_assertion::subject_entity(assertion)?,
            property: assertion.property()?.name().to_lowercase(),
            object: object.clone(),
            affirmed: assertion.polarity() == AssertionPolarity::Positive,
        })
    }
}

/// The stated ends of a memory's property values. The compose contract splits
/// a fact that spans its said-at into the part already holding (actual, from
/// the said-at) and the part to come (scheduled, from the next day to where
/// the source says it ends): "until Friday the pool closes at 18:00", said on
/// Thursday, is 18:00 today and 18:00 Friday to Friday. The pieces are one
/// value, so a piece holding with no end ends where a piece of the same value
/// that continues it does: one starting no later than a day after it and
/// ending after its start.
#[derive(Debug, Default)]
struct StatedEnds(Vec<(StatedPiece, u64, u64)>);

impl StatedEnds {
    const CONTINUATION_GAP_NANOS: u64 = 86_400_000_000_000;

    fn of(
        assertions: &[ReplayAssertionEffects<'_>],
        times: &BTreeMap<u32, Option<AssertionTimeBounds>>,
        dated_starts: &DatedStarts,
    ) -> Self {
        let mut ends = Self::default();
        for projected in assertions {
            let assertion = projected.row.assertion();
            let Some(statement) = projected.effects.statement.as_ref() else {
                continue;
            };
            if assertion.nested() {
                continue;
            }
            let Some(piece) = StatedPiece::of(assertion, &statement.object) else {
                continue;
            };
            let validity = FactValidity::of(
                assertion,
                assertion,
                Some(statement),
                times.get(&projected.row.id().ordinal()).copied().flatten(),
                projected.effects.reference_unix_nanos,
                dated_starts,
            );
            if let (Some(from), Some(to)) = (validity.from, validity.to) {
                ends.record(piece, from, to);
            }
        }
        ends
    }

    fn record(&mut self, piece: StatedPiece, from: u64, to: u64) {
        self.0.push((piece, from, to));
    }

    /// The end of the latest-ending piece that continues `piece` held from
    /// `from`.
    fn continuation(&self, piece: &StatedPiece, from: u64) -> Option<u64> {
        let reach = from.saturating_add(Self::CONTINUATION_GAP_NANOS);
        self.0
            .iter()
            .filter(|(other, start, end)| other == piece && *start <= reach && *end > from)
            .map(|(_, _, end)| *end)
            .max()
    }
}

/// The earliest dated start each subject's facts in one memory cite, read
/// from every fact whose cited time says when it holds rather than what its
/// value is.
struct DatedStarts(HashMap<EntityId, u64>);

impl DatedStarts {
    fn of(
        assertions: &[ReplayAssertionEffects<'_>],
        times: &BTreeMap<u32, Option<AssertionTimeBounds>>,
    ) -> Self {
        let mut starts: HashMap<EntityId, u64> = HashMap::new();
        for projected in assertions {
            let assertion = projected.row.assertion();
            if assertion.nested() || assertion.time().is_none_or(|time| time.span().is_none()) {
                continue;
            }
            // A property value whose value is its own cited time says what the
            // value is, not when anything holds; any other fact's cited time
            // dates it ("moves ... starting the 21st").
            if assertion.property().is_some()
                && projected
                    .effects
                    .statement
                    .as_ref()
                    .is_some_and(|statement| value_is_cited_time(assertion, &statement.object))
            {
                continue;
            }
            let (Some(subject), Some(Some(bounds))) = (
                crate::space_assertion::subject_entity(assertion),
                times.get(&projected.row.id().ordinal()),
            ) else {
                continue;
            };
            if let (Some(start), _) = validity_bounds(Some(*bounds)) {
                starts
                    .entry(subject)
                    .and_modify(|earliest| *earliest = (*earliest).min(start))
                    .or_insert(start);
            }
        }
        Self(starts)
    }

    fn of_subject(&self, assertion: &brain_core::nodes::Assertion) -> Option<u64> {
        crate::space_assertion::subject_entity(assertion)
            .and_then(|subject| self.0.get(&subject).copied())
    }
}

/// The resolved period a standing claim's time cites in its memory's words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CitedPeriod {
    start: Option<u64>,
    /// The end of the calendar unit the stated start names ("since Monday" →
    /// the end of that Monday).
    start_unit_end: Option<u64>,
}

/// When a standing claim — a present-tense state or a stated property value
/// — starts to hold, one rule for both:
/// - no cited time ("Priya manages Warehouse B", "Maria is the procurement
///   lead"): the reference instant (the covering said-at, else the memory's
///   recorded ingestion time), since the claim is stated as holding now;
/// - a cited period whose start names the calendar unit holding the
///   reference instant ("as of today", "this month", "from today until
///   Friday"): the reference instant, the finer of the two;
/// - any other cited period ("since Monday" said on Thursday, "since March",
///   "starting next Monday"): its start, the year of a yearless date as the
///   time inferred it ("as of March 1" → the coming March 1).
///
/// A later write of the same claim therefore supersedes an earlier one even
/// when neither states a time, whatever verb or kind stated it.
/// Whether a fact's start is one its own words state: a time it cites that
/// resolves to a start. Words with no date ("no longer", "before the move")
/// state no start, so the fact is dated by its reference instant exactly as
/// when it cites no time at all.
fn cites_start(
    dated_by: &brain_core::nodes::Assertion,
    dated_time: Option<AssertionTimeBounds>,
) -> bool {
    dated_by.time().is_some_and(|time| time.span().is_some())
        && validity_bounds(dated_time).0.is_some()
}

fn standing_valid_from(cited: Option<CitedPeriod>, reference: Option<u64>) -> Option<u64> {
    let Some(CitedPeriod {
        start,
        start_unit_end,
    }) = cited
    else {
        return reference;
    };
    match (start, reference) {
        (Some(start), Some(reference))
            if start <= reference
                && start_unit_end.is_some_and(|unit_end| reference < unit_end) =>
        {
            Some(reference)
        }
        (Some(start), _) => Some(start),
        (None, reference) => reference,
    }
}

/// Records what a projected claim did to its `(subject, predicate)` cell in
/// the history of every memory it changed:
/// - each claim it superseded logs `FactSuperseded` in the memories that
///   evidence that claim, naming `memory` as the memory that superseded it;
/// - a claim superseded on arrival logs `FactSuperseded` in `memory`, naming
///   a memory evidencing the claim that holds the cell.
///
/// Admitted, folded and contested claims change no other memory's facts; a
/// contest stays on record as the cell's open dispute.
fn record_cell_ending(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    stored: StatementId,
    ending: &crate::statement::CellEnding,
    history: &mut DerivationHistory,
    supersessions: &mut memory_links::Supersessions,
) -> Result<(), SpaceDerivationError> {
    use crate::statement::CellEnding;
    let evidence = |id: StatementId| -> Result<Vec<MemoryId>, SpaceDerivationError> {
        let rows = txn.open_statement_rows()?;
        let Some(row) = rows.get(&id.to_bytes())? else {
            return Ok(Vec::new());
        };
        let row = row.value();
        if row.scope() != scope {
            return Ok(Vec::new());
        }
        let statement = crate::tables::statement::statement_from_metadata(&row)
            .ok_or(StatementOpError::DecodeFailed)?;
        let mut memories = crate::statement::read_evidence_ids_w(txn, scope, &statement.evidence)?;
        let mut seen = HashSet::new();
        memories.retain(|evidenced| seen.insert(*evidenced));
        Ok(memories)
    };
    match ending {
        CellEnding::Won { superseded, .. } => {
            for &old in superseded {
                for evidenced in evidence(old)? {
                    if evidenced != memory {
                        history.record(
                            evidenced,
                            HistoryChange::FactSuperseded(old.to_bytes()),
                            Some(memory),
                        );
                        supersessions.record(memory, evidenced);
                    }
                }
            }
        }
        CellEnding::Lost { winner } => {
            let winners: Vec<MemoryId> = evidence(*winner)?
                .into_iter()
                .filter(|evidenced| *evidenced != memory)
                .collect();
            for &newer in &winners {
                supersessions.record(newer, memory);
            }
            history.record(
                memory,
                HistoryChange::FactSuperseded(stored.to_bytes()),
                winners.first().copied(),
            );
        }
        CellEnding::Scheduled { succeeds } => {
            for &earlier in succeeds {
                for evidenced in evidence(earlier)? {
                    supersessions.record(memory, evidenced);
                }
            }
        }
        CellEnding::Admitted | CellEnding::Folded { .. } | CellEnding::Contested { .. } => {}
    }
    Ok(())
}

/// The open vocabulary one assertion set projects into: the space's open
/// predicates and the system `related_to` type, looked up once per set.
#[derive(Default)]
struct OpenVocabulary {
    related_to: Option<RelationTypeId>,
}

impl OpenVocabulary {
    /// The space's predicate for this open sense, coined on first use.
    fn predicate(
        &self,
        txn: &WriteTransaction,
        derivation: &SpaceDerivation,
        sense: &brain_core::nodes::AssertionPredicate,
        lsn: Lsn,
        at: u64,
    ) -> Result<PredicateId, SpaceDerivationError> {
        Ok(crate::schema::predicate::predicate_intern_open(
            txn,
            derivation.scope().space_id_bytes,
            sense.base_form(),
            sense.definition(),
            lsn.raw(),
            at,
        )?)
    }

    /// The space's predicate for a stated property, coined on first use with
    /// the cardinality that first use declares.
    fn property(
        &self,
        txn: &WriteTransaction,
        derivation: &SpaceDerivation,
        property: &brain_core::nodes::StateProperty,
        lsn: Lsn,
        at: u64,
    ) -> Result<PredicateId, SpaceDerivationError> {
        Ok(crate::schema::predicate::predicate_intern_property(
            txn,
            derivation.scope().space_id_bytes,
            property,
            lsn.raw(),
            at,
        )?)
    }

    /// The canonical predicate an assertion states: its declared predicate,
    /// else the space's predicate for the property it states a value of, else
    /// the space's open predicate for its sense; none without a predicate.
    fn canonical(
        &self,
        txn: &WriteTransaction,
        derivation: &SpaceDerivation,
        assertion: &brain_core::nodes::Assertion,
        lsn: Lsn,
        at: u64,
    ) -> Result<Option<PredicateId>, SpaceDerivationError> {
        let Some(sense) = assertion.predicate() else {
            return Ok(None);
        };
        Ok(Some(match sense.resolution() {
            PredicateResolution::Declared(id) => id,
            PredicateResolution::Open => match assertion.property() {
                Some(property) => self.property(txn, derivation, property, lsn, at)?,
                None => self.predicate(txn, derivation, sense, lsn, at)?,
            },
        }))
    }

    /// The system `related_to` relation type.
    fn related_to(
        &mut self,
        txn: &WriteTransaction,
    ) -> Result<RelationTypeId, SpaceDerivationError> {
        if let Some(id) = self.related_to {
            return Ok(id);
        }
        let id = relation_type_system_declared(txn, GENERIC_RELATION_TYPE)?.ok_or_else(|| {
            SpaceDerivationInvalid::UnknownRelationType("brain:related_to".to_owned())
        })?;
        Ok(*self.related_to.insert(id))
    }
}

/// A labelled edge as the memory states it: the plan's reading and the label
/// words it projects under.
struct StatedEdge {
    edge: edge_plan::LabelledEdge,
    text: String,
    definition: String,
}

/// The labelled edges of one memory's facts and the relation each projects
/// ([`edge_plan`]).
struct LabelledEdges {
    edges: Vec<StatedEdge>,
    positions: HashMap<(u32, Option<u32>, Option<u32>), usize>,
    plan: Vec<Option<usize>>,
}

impl LabelledEdges {
    fn of(
        txn: &WriteTransaction,
        derivation: &SpaceDerivation,
        vocabulary: &OpenVocabulary,
        assertions: &[ReplayAssertionEffects<'_>],
        lsn: Lsn,
        at: u64,
    ) -> Result<Self, SpaceDerivationError> {
        let association = brain_core::nodes::AssertionPredicate::association();
        let mut association_id = None;
        let mut edges = Vec::new();
        let mut positions = HashMap::new();
        let replaced = ReplacedRoles::of(assertions);
        let mut unstated = Vec::new();
        for projected in assertions {
            let assertion = projected.row.assertion();
            let related = projected
                .effects
                .edges
                .iter()
                .filter_map(|edge| match &edge.relation {
                    ProjectedRelation::Related(role) => Some((edge, role)),
                    ProjectedRelation::Declared(_) => None,
                });
            let (Some(sense), false) = (assertion.predicate(), assertion.nested()) else {
                continue;
            };
            let mut canonical = None;
            for (edge, role) in related {
                let circumstance = edge_plan::LabelledEdge::is_circumstance(
                    role,
                    filler_kind(txn, assertions, edge.to)?.as_ref(),
                );
                let (stated_sense, predicate) = if circumstance {
                    let id = match association_id {
                        Some(id) => id,
                        None => *association_id.insert(vocabulary.predicate(
                            txn,
                            derivation,
                            &association,
                            lsn,
                            at,
                        )?),
                    };
                    (&association, id)
                } else {
                    let id = match canonical {
                        Some(id) => id,
                        None => *canonical.insert(
                            vocabulary
                                .canonical(txn, derivation, assertion, lsn, at)?
                                .ok_or(OwnerRefusal::EffectsMismatch)?,
                        ),
                    };
                    (sense, id)
                };
                let text = if circumstance {
                    circumstance_name(role).to_owned()
                } else {
                    sense.text().unwrap_or(sense.base_form()).to_owned()
                };
                let symmetric = role.slot() == GenericRelationSlot::Participant
                    || (role.slot() == GenericRelationSlot::Object && sense.is_symmetric());
                if replaced.shares(assertion, projected.row.id().ordinal(), role, edge.to) {
                    unstated.push(edges.len());
                }
                positions.insert(
                    (projected.row.id().ordinal(), edge.holder, edge.ordinal),
                    edges.len(),
                );
                edges.push(StatedEdge {
                    edge: edge_plan::LabelledEdge {
                        from: edge.from,
                        to: edge.to,
                        role: role.clone(),
                        sense: (
                            normalize_name(stated_sense.base_form()),
                            normalize_name(stated_sense.definition()),
                        ),
                        association: stated_sense.is_association()
                            || normalize_name(stated_sense.base_form())
                                == normalize_name(association.base_form()),
                        canonical: predicate,
                        symmetric,
                        qualification: RelationQualification {
                            polarity: assertion.polarity(),
                            modality: assertion.modality(),
                            recurrence: assertion.recurrence(),
                        },
                        quote: assertion.span(),
                        circumstance,
                    },
                    text,
                    definition: stated_sense.definition().to_owned(),
                });
            }
        }
        let mut plan = edge_plan::plan(
            &edges
                .iter()
                .map(|stated| stated.edge.clone())
                .collect::<Vec<_>>(),
        );
        for index in unstated {
            plan[index] = None;
        }
        Ok(Self {
            edges,
            positions,
            plan,
        })
    }

    /// The edge whose label and qualification the assertion's labelled edge
    /// projects: `Some(None)` when it projects none, `None` when the edge is
    /// unknown to the plan.
    fn stated(
        &self,
        assertion: AssertionId,
        holder: Option<u32>,
        edge: Option<u32>,
    ) -> Option<Option<&StatedEdge>> {
        let position = *self.positions.get(&(assertion.ordinal(), holder, edge))?;
        Some(self.plan[position].map(|winner| &self.edges[winner]))
    }
}

/// What a denied fact that an affirmed fact of the same memory replaces
/// (`corrects`, `instead_of`) does not deny: every role filler the replacing
/// fact holds for the same subject. "The landlord accepts 30 days notice from
/// the tenant instead of 60" denies the 60 days, never that the landlord
/// accepts notice from the tenant; a replaced subject ("the truck from
/// Fresno, not the one from Reno") shares no subject, so its whole fact stays
/// denied, and a plain denial ("never gave notice to the landlord") is
/// replaced by nothing.
struct ReplacedRoles(HashMap<u32, Replacement>);

/// The subject a replacing fact states and every (role, entity) filler it
/// holds.
struct Replacement {
    subject: EntityId,
    held: Vec<(brain_core::nodes::relation::RelationRole, EntityId)>,
}

impl ReplacedRoles {
    fn of(assertions: &[ReplayAssertionEffects<'_>]) -> Self {
        let mut replaced: HashMap<u32, Replacement> = HashMap::new();
        for projected in assertions {
            let replacer = projected.row.assertion();
            if replacer.nested() || replacer.polarity() != AssertionPolarity::Positive {
                continue;
            }
            let Some(subject) = crate::space_assertion::subject_entity(replacer) else {
                continue;
            };
            let memory = projected.row.id().memory_id();
            let Ok(links) = crate::space_assertion::entity_links(replacer, subject) else {
                continue;
            };
            for link in replacer.links() {
                if !link.kind.replaces_target() || link.target.memory_id() != memory {
                    continue;
                }
                let replacement =
                    replaced
                        .entry(link.target.ordinal())
                        .or_insert_with(|| Replacement {
                            subject,
                            held: Vec::new(),
                        });
                if replacement.subject != subject {
                    continue;
                }
                for link in &links {
                    let pair = (link.role.clone(), link.entity);
                    if !replacement.held.contains(&pair) {
                        replacement.held.push(pair);
                    }
                }
            }
        }
        Self(replaced)
    }

    /// Whether a denied fact's edge in `role` to `to` is a filler its
    /// replacer holds too, so the denial does not reach it.
    fn shares(
        &self,
        assertion: &brain_core::nodes::Assertion,
        ordinal: u32,
        role: &brain_core::nodes::relation::RelationRole,
        to: EntityId,
    ) -> bool {
        if assertion.polarity() != AssertionPolarity::Negative {
            return false;
        }
        let Some(replacement) = self.0.get(&ordinal) else {
            return false;
        };
        crate::space_assertion::subject_entity(assertion) == Some(replacement.subject)
            && replacement
                .held
                .iter()
                .any(|(held_role, entity)| held_role == role && *entity == to)
    }
}

/// The name of the circumstance a circumstance edge's filler is: the
/// qualifier's label, else its slot's name.
/// The kind of `entity` as the memory's effects create or settle it, else
/// as the space holds it.
fn filler_kind(
    txn: &WriteTransaction,
    assertions: &[ReplayAssertionEffects<'_>],
    entity: EntityId,
) -> Result<Option<EntityKind>, SpaceDerivationError> {
    let stated = assertions
        .iter()
        .flat_map(|projected| &projected.effects.mentions)
        .filter(|mention| mention.entity == entity)
        .find_map(|mention| {
            mention
                .creation
                .as_ref()
                .and_then(|creation| creation.kind.clone())
                .or_else(|| mention.kind.as_deref().cloned())
        });
    if stated.is_some() {
        return Ok(stated);
    }
    Ok(entity_identity_get_inside_wtxn(txn, entity)?
        .and_then(|row| row.kind)
        .and_then(|kind| EntityKind::new(&kind)))
}

fn circumstance_name(role: &brain_core::nodes::relation::RelationRole) -> &str {
    role.name().unwrap_or(match role.slot() {
        GenericRelationSlot::Location => "location",
        GenericRelationSlot::Qualifier => "qualifier",
        GenericRelationSlot::Object => "object",
        GenericRelationSlot::Recipient => "recipient",
        GenericRelationSlot::Participant => "participant",
        GenericRelationSlot::Destination => "destination",
        GenericRelationSlot::Origin => "origin",
    })
}

/// Each edge an assertion projects has its own identity: the declared
/// relation, or the link keyed by its filler's position and, for an edge
/// leaving a co-subject, that co-subject's filler position.
fn relation_projection_id(id: AssertionId, holder: Option<u32>, link: Option<u32>) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key("brain:assertion-relation");
    hash.update(&id.memory_id().to_be_bytes());
    hash.update(&id.generation().get().to_le_bytes());
    hash.update(&id.ordinal().to_le_bytes());
    if let Some(link) = link {
        hash.update(&link.to_le_bytes());
    }
    if let Some(holder) = holder {
        hash.update(b"holder");
        hash.update(&holder.to_le_bytes());
    }
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

fn assertion_document_id(id: AssertionId) -> StatementId {
    StatementId::from_bytes(projection_id(id, "brain:assertion-document"))
}

/// The id of the claim one stated amount of an assertion files: one per
/// amount, in the order the assertion states them.
fn amount_projection_id(id: AssertionId, index: usize) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key("brain:assertion-amount");
    hash.update(&id.memory_id().to_be_bytes());
    hash.update(&id.generation().get().to_le_bytes());
    hash.update(&id.ordinal().to_le_bytes());
    hash.update(&(index as u64).to_le_bytes());
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

/// The id of the `index`-th holding an assertion files.
fn holding_projection_id(id: AssertionId, index: usize) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key("brain:assertion-holding");
    hash.update(&id.memory_id().to_be_bytes());
    hash.update(&id.generation().get().to_le_bytes());
    hash.update(&id.ordinal().to_le_bytes());
    hash.update(&(index as u64).to_le_bytes());
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

/// Records each entity's class in the space's class indexes, interning the
/// class noun as the space's open class type. A noun that cannot name a type
/// and a derivation at the namespace base record nothing.
fn tag_entity_classes<'a>(
    txn: &WriteTransaction,
    scope: RowScope,
    classes: impl Iterator<Item = &'a ClassEffect>,
    at: u64,
) -> Result<(), SpaceDerivationError> {
    use crate::tables::entity_class::{
        tag_entity_class, CLASSES_BY_ENTITY_TABLE, ENTITIES_BY_CLASS_TABLE,
    };
    use crate::tables::entity_type::{intern_open_class_type, OpenClassName, OpenClassTypeError};

    let mut classes = classes.peekable();
    if classes.peek().is_none() {
        return Ok(());
    }
    let mut by_class = txn.open_table(ENTITIES_BY_CLASS_TABLE)?;
    let mut by_entity = txn.open_table(CLASSES_BY_ENTITY_TABLE)?;
    for effect in classes {
        let Ok(name) = OpenClassName::parse(&effect.class) else {
            continue;
        };
        let class = match intern_open_class_type(txn, scope, &name, at) {
            Ok(class) => class,
            Err(OpenClassTypeError::BaseScope) => return Ok(()),
            Err(OpenClassTypeError::Registry(error)) => {
                return Err(EntityOpError::Table(table_error(error)).into())
            }
        };
        let Some(entity) = class_holder(txn, scope, effect.entity)? else {
            continue;
        };
        tag_entity_class(&mut by_class, &mut by_entity, scope, entity, class)?;
    }
    Ok(())
}

/// The entity a class of `id` is recorded on: the live end of its merge
/// redirect chain in `scope`, since a merged entity holds no class. None
/// when the chain ends outside `scope`, at a tombstone, or exceeds
/// [`crate::entity::ops::MERGE_REDIRECT_MAX_HOPS`].
fn class_holder(
    txn: &WriteTransaction,
    scope: RowScope,
    id: EntityId,
) -> Result<Option<EntityId>, SpaceDerivationError> {
    let mut current = id;
    for _ in 0..=crate::entity::ops::MERGE_REDIRECT_MAX_HOPS {
        let Some(row) = entity_identity_get_inside_wtxn(txn, current)? else {
            return Ok(None);
        };
        if row.scope() != scope || row.is_tombstoned() {
            return Ok(None);
        }
        match row.merged_into() {
            Some(next) => current = next,
            None => return Ok(Some(current)),
        }
    }
    Ok(None)
}

/// The id of the statement the `index`-th co-subject of an assertion files
/// beside the assertion's own statement (index 0).
fn shared_projection_id(id: AssertionId, index: usize) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key("brain:assertion-shared-statement");
    hash.update(&id.memory_id().to_be_bytes());
    hash.update(&id.generation().get().to_le_bytes());
    hash.update(&id.ordinal().to_le_bytes());
    hash.update(&(index as u64).to_le_bytes());
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

fn projection_id(id: AssertionId, domain: &'static str) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key(domain);
    hash.update(&id.memory_id().to_be_bytes());
    hash.update(&id.generation().get().to_le_bytes());
    hash.update(&id.ordinal().to_le_bytes());
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

fn instant_nanos(point: brain_core::time::TimePoint) -> Option<u64> {
    match point {
        brain_core::time::TimePoint::Instant(nanos) => u64::try_from(nanos).ok(),
        brain_core::time::TimePoint::Civil(_) => None,
    }
}

/// The bounds a claim's validity or an event's time reads: a known point, or
/// a point whose year the time inferred ("As of March 1" → the coming March
/// 1; "Maria signed it on March 3" → the past March 3).
fn validity_bounds(bounds: Option<AssertionTimeBounds>) -> (Option<u64>, Option<u64>) {
    let instant = |bound| match bound {
        AssertionTimeBound::Known(point) | AssertionTimeBound::Uncertain(point) => {
            instant_nanos(point)
        }
        _ => None,
    };
    bounds.map_or((None, None), |bounds| {
        (instant(bounds.start()), instant(bounds.end()))
    })
}

/// A known name's entity and its declared type, when it has one.
type KnownEntity = (EntityId, Option<EntityTypeId>);

/// What a spelling names among the space's live entities and the ones this
/// admission staged, across every entity type.
#[derive(Clone, Copy)]
enum KnownName {
    Absent,
    One(KnownEntity),
    Several,
}

/// Entities an admission staged per name, each with the kind it was staged
/// under.
type StagedNames = BTreeMap<(EntityTypeId, NameTag), Vec<(Option<EntityKind>, EntityId)>>;

struct OwnerAdmission<'a> {
    txn: &'a StatementWriteTransaction,
    keys: &'a dyn EntityKeys,
    input: &'a AdmissionInput<'a>,
    vocabulary: &'a ActiveVocabulary,
    source_types: &'a dyn Fn(CandidateSourceRole) -> Option<EntityTypeId>,
    subject: Option<SubjectId>,
    finding_types: BTreeMap<(u32, u32), Option<EntityTypeId>>,
    creations: RefCell<BTreeMap<EntityId, EntityCreation>>,
    /// The kind each existing entity the space holds without one takes from
    /// this memory's evidence: the first kind resolution gave it.
    settled: RefCell<BTreeMap<EntityId, EntityKind>>,
    /// Entities staged per name, each with the kind it was staged under.
    names: RefCell<StagedNames>,
    /// Known-name lookups by normalised spelling; cleared when a name is staged.
    known: RefCell<HashMap<String, KnownName>>,
    /// For a derived memory, the entities its sources bound: it refers to
    /// these alone and creates none.
    restating: Option<restatement::RestatedEntities>,
    error: Cell<Option<SpaceDerivationError>>,
}

impl AdmissionResolver for OwnerAdmission<'_> {
    fn resolve_predicate(&self, surface: &str) -> Option<PredicateId> {
        match self.vocabulary.resolve_predicate(surface) {
            PredicateMatch::Declared { definition, .. } => Some(definition.id),
            PredicateMatch::Unresolved => None,
        }
    }

    fn resolve_entity(
        &self,
        input: &AdmissionInput<'_>,
        evidence: EntityEvidence<'_>,
        proposed_type: Option<&AssertionEntityType>,
    ) -> Option<ResolvedEntity> {
        let proposed_declaration = || {
            self.vocabulary
                .resolve_entity_type(proposed_type?.base_form())
        };
        let labels = input.schema().detection_labels();
        let kind_of = |label: DetectionLabelId| {
            (labels.kind(label) == Some(LabelGroupKind::Entity))
                .then(|| labels.get(label))
                .flatten()
                .and_then(|label| EntityKind::of_label(&label.key))
        };
        let kind = match &evidence {
            EntityEvidence::Finding(finding) => kind_of(finding.label),
            EntityEvidence::Named { label, .. } => label.and_then(kind_of),
            // The creator takes the kind its source declares; a source agent
            // otherwise takes the kind every referent finding spelling its
            // name agrees on.
            EntityEvidence::Source { role, identity } => {
                let declared = (*role == CandidateSourceRole::Creator)
                    .then(|| input.source_context()?.utterance().creator_kind())
                    .flatten()
                    .and_then(|kind| EntityKind::new(kind.as_str()));
                declared.or_else(|| {
                    let mut kinds = input.findings().as_slice().iter().filter_map(|finding| {
                        (finding.span.slice(input.text()).ok()? == *identity)
                            .then(|| kind_of(finding.label))
                            .flatten()
                    });
                    kinds
                        .next()
                        .filter(|first| kinds.all(|other| other == *first))
                })
            }
        };
        let (id, entity_type) = match evidence {
            EntityEvidence::Named { span, label, name } => {
                let entity_type = label
                    .and_then(|label| labels.get(label))
                    .and_then(|label| label.entity_type)
                    .or_else(|| {
                        self.finding_types
                            .get(&(span.start(), span.end()))
                            .copied()
                            .flatten()
                    })
                    .or_else(|| match proposed_type?.resolution() {
                        brain_core::nodes::EntityTypeResolution::Declared(id)
                            if self.vocabulary.declares_entity_type(id) =>
                        {
                            Some(id)
                        }
                        _ => None,
                    })
                    .or_else(proposed_declaration)
                    .unwrap_or(OPEN_ASSERTION_ENTITY_TYPE);
                let id = match name {
                    // A role's referent resolves by the composer's name.
                    Some(name) => self.resolve_spelling(entity_type, name, kind.clone(), false),
                    None => self.resolve_identity(
                        entity_type,
                        AssertionEntityEvidence::Text(span),
                        kind.clone(),
                        false,
                    ),
                };
                (id, entity_type)
            }
            EntityEvidence::Finding(finding) => {
                let label = input.schema().detection_labels().get(finding.label)?;
                if let Some(declared) = label.entity_type {
                    (
                        self.resolve_identity(
                            declared,
                            AssertionEntityEvidence::Finding(finding.id),
                            kind.clone(),
                            false,
                        ),
                        declared,
                    )
                } else {
                    let entity_type = self
                        .finding_types
                        .get(&(finding.span.start(), finding.span.end()))
                        .copied()
                        .flatten()
                        .or_else(proposed_declaration)
                        .unwrap_or(OPEN_ASSERTION_ENTITY_TYPE);
                    (
                        self.resolve_identity(
                            entity_type,
                            AssertionEntityEvidence::Finding(finding.id),
                            kind.clone(),
                            false,
                        ),
                        entity_type,
                    )
                }
            }
            EntityEvidence::Source { role, identity } => {
                let entity_type = (self.source_types)(role)
                    .or_else(|| {
                        let labels = input.schema().detection_labels();
                        let mut types = input.findings().as_slice().iter().filter_map(|finding| {
                            (finding.span.slice(input.text()).ok()? == identity)
                                .then(|| labels.get(finding.label)?.entity_type)
                                .flatten()
                        });
                        let entity_type = types.next()?;
                        types
                            .all(|other| other == entity_type)
                            .then_some(entity_type)
                    })
                    .or_else(|| match proposed_type?.resolution() {
                        brain_core::nodes::EntityTypeResolution::Declared(id)
                            if self.vocabulary.declares_entity_type(id) =>
                        {
                            Some(id)
                        }
                        _ => None,
                    })
                    .or_else(proposed_declaration)
                    .or_else(|| proposed_type.map(|_| OPEN_ASSERTION_ENTITY_TYPE))?;
                (
                    self.resolve_spelling(entity_type, identity, kind, true),
                    entity_type,
                )
            }
        };
        Some(ResolvedEntity {
            id: id?,
            declared_type: (entity_type != OPEN_ASSERTION_ENTITY_TYPE).then_some(entity_type),
        })
    }

    /// The entity `spelling` names. A derived memory names only an entity
    /// its sources bound: by a name or alias of the space, else by the words
    /// of one bound entity's name in order ("T-12" → "Sensor T-12").
    fn known_entity(&self, spelling: &str) -> Option<ResolvedEntity> {
        let Some(bound) = &self.restating else {
            return self.known_spelling(spelling);
        };
        if let Some(known) = self
            .known_spelling(spelling)
            .filter(|known| bound.contains(known.id))
        {
            return Some(known);
        }
        self.subject?;
        match bound.by_words(self.txn, self.keys, spelling) {
            Ok(found) => found.map(|(id, entity_type)| ResolvedEntity {
                id,
                declared_type: (entity_type != OPEN_ASSERTION_ENTITY_TYPE).then_some(entity_type),
            }),
            Err(error) => {
                self.error.set(Some(error));
                None
            }
        }
    }
}

impl OwnerAdmission<'_> {
    /// The live entity of the space, or one this admission already
    /// resolved, whose name or alias is `spelling`.
    fn known_spelling(&self, spelling: &str) -> Option<ResolvedEntity> {
        match self.known_name(spelling)? {
            KnownName::One((id, declared_type)) => Some(ResolvedEntity { id, declared_type }),
            KnownName::Absent | KnownName::Several => None,
        }
    }

    /// What `spelling` names as a name or alias among the space's live
    /// entities and the ones this admission staged. `None` for a memory
    /// without a subject, a blank or over-long spelling, or a store fault,
    /// which is kept for the admission to return.
    fn known_name(&self, spelling: &str) -> Option<KnownName> {
        self.subject?;
        let key = normalize_name(spelling);
        if key.is_empty() || spelling.len() > MAX_SLOT_SPAN_BYTES {
            return None;
        }
        if let Some(known) = self.known.borrow().get(&key) {
            return Some(*known);
        }
        let scope = self.input.scope();
        let mut found = None;
        let mut ambiguous = false;
        for entity_type in std::iter::once(OPEN_ASSERTION_ENTITY_TYPE)
            .chain(self.vocabulary.declared_entity_types())
        {
            let staged: Vec<EntityId> = match name_tag_of(self.keys, entity_type, spelling) {
                Ok(tag) => self
                    .names
                    .borrow()
                    .get(&(entity_type, tag))
                    .map(|staged| staged.iter().map(|&(_, id)| id).collect())
                    .unwrap_or_default(),
                Err(error) => {
                    self.error.set(Some(error.into()));
                    return None;
                }
            };
            let committed = match resolve_assertion_spelling(
                self.txn,
                self.keys,
                scope,
                entity_type,
                spelling,
                None,
            ) {
                Ok(AssertionEntityResolution::Existing(id)) => Some(id),
                Ok(AssertionEntityResolution::Unresolved) => {
                    ambiguous = true;
                    None
                }
                Ok(AssertionEntityResolution::Vacant { .. }) => None,
                Err(error) => {
                    self.error.set(Some(error.into()));
                    return None;
                }
            };
            for id in staged.into_iter().chain(committed) {
                ambiguous |= found.is_some_and(|(other, _)| other != id);
                found = Some((
                    id,
                    (entity_type != OPEN_ASSERTION_ENTITY_TYPE).then_some(entity_type),
                ));
            }
        }
        let known = match found {
            _ if ambiguous => KnownName::Several,
            Some(found) => KnownName::One(found),
            None => KnownName::Absent,
        };
        self.known.borrow_mut().insert(key, known);
        Some(known)
    }

    /// The entities of the individuals the memory's source context declares
    /// as taking part ([`brain_core::nodes::SourceContext::declared_actors`]),
    /// each with its declared spelling. An actor resolves by that spelling: to
    /// the one entity of any type already holding it as a name or alias whose
    /// kind may be the same individual, else through the open type's
    /// resolution (an entity of its kind the name is a part of, or a new one
    /// staged with the declared agent kind). A spelling several entities hold
    /// names none, and a derived memory registers none.
    fn declared_actors(&self) -> Vec<ParticipantMention> {
        let Some(context) = self.input.source_context() else {
            return Vec::new();
        };
        if self.restating.is_some() {
            return Vec::new();
        }
        let mut mentions: Vec<ParticipantMention> = Vec::new();
        for (identity, agent_kind) in context.declared_actors() {
            let spelling = identity.name();
            let kind = agent_kind.and_then(|kind| EntityKind::new(kind.as_str()));
            let held = match self.known_name(spelling) {
                Some(KnownName::One((id, _))) => match kinds_agree(self.txn, kind.as_ref(), id) {
                    Ok(agree) => Some(agree.then_some(id)),
                    Err(error) => {
                        self.error.set(Some(error));
                        return Vec::new();
                    }
                },
                Some(KnownName::Absent) => Some(None),
                Some(KnownName::Several) | None => None,
            };
            let entity = match held {
                Some(Some(id)) => {
                    self.settle_kind(id, kind.as_ref());
                    Some(id)
                }
                Some(None) => {
                    self.resolve_spelling(OPEN_ASSERTION_ENTITY_TYPE, spelling, kind, true)
                }
                None => None,
            };
            if let Some(entity) = entity {
                if !mentions.iter().any(|mention| mention.entity == entity) {
                    mentions.push(ParticipantMention {
                        entity,
                        spelling: spelling.to_owned(),
                    });
                }
            }
        }
        mentions
    }
}

impl OwnerAdmission<'_> {
    /// The space's entity of `entity_type` holding `spelling` as its name, else
    /// the one live entity a memory recorded `spelling` for as another
    /// spelling ("T-12" for the entity named "Sensor T-12"), or a new one
    /// staged under it with `kind`. An entity of a kind a mention of `kind`
    /// may not name ([`EntityKind::may_be_same_individual`]) is never bound.
    /// Records that the existing entity `id` takes `kind` when the space
    /// holds it without one; the first kind this memory gives it stands.
    fn settle_kind(&self, id: EntityId, kind: Option<&EntityKind>) {
        let Some(kind) = kind else {
            return;
        };
        if self.settled.borrow().contains_key(&id) {
            return;
        }
        match entity_identity_get_inside_wtxn(self.txn, id) {
            Ok(Some(row)) if row.kind.is_none() && row.merged_into_bytes.is_none() => {
                self.settled.borrow_mut().insert(id, kind.clone());
            }
            Ok(_) => {}
            Err(error) => self.error.set(Some(error.into())),
        }
    }

    fn resolve_spelling(
        &self,
        entity_type: EntityTypeId,
        spelling: &str,
        kind: Option<EntityKind>,
        sourced: bool,
    ) -> Option<EntityId> {
        self.subject?;
        let scope = self.input.scope();
        let by_names = || {
            resolve_assertion_spelling(
                self.txn,
                self.keys,
                scope,
                entity_type,
                spelling,
                kind.as_ref(),
            )
            .map_err(SpaceDerivationError::from)
        };
        let resolved =
            tag_holder(self.txn, self.keys, scope, entity_type, spelling).and_then(|holder| {
                let holder = match holder {
                    TagHolder::Vacant => return by_names(),
                    TagHolder::Direct(id) => id,
                    TagHolder::Merged { into, .. } if live_entity_in(self.txn, scope, into)? => {
                        into
                    }
                    _ => return Ok(AssertionEntityResolution::Unresolved),
                };
                if kind.is_none()
                    && spelling_names_a_person_and_another_kind(
                        self.txn,
                        self.keys,
                        scope,
                        entity_type,
                        spelling,
                    )?
                {
                    return Ok(AssertionEntityResolution::Unresolved);
                }
                if kinds_agree(self.txn, kind.as_ref(), holder)? {
                    Ok(AssertionEntityResolution::Existing(holder))
                } else {
                    by_names()
                }
            });
        self.stage_identity(entity_type, resolved, kind, sourced)
    }

    fn resolve_identity(
        &self,
        entity_type: EntityTypeId,
        evidence: AssertionEntityEvidence,
        kind: Option<EntityKind>,
        sourced: bool,
    ) -> Option<EntityId> {
        self.subject?;
        let resolved = resolve_assertion_entity(
            self.txn,
            self.keys,
            self.input,
            entity_type,
            evidence,
            kind.as_ref(),
        )
        .map_err(SpaceDerivationError::from);
        self.stage_identity(entity_type, resolved, kind, sourced)
    }

    /// The entity the evidence resolved to, or, when the name is vacant, the
    /// one entity of `kind` the spelling names a part of
    /// ([`entity_named_in_part`]), else a new one staged under the evidence's
    /// spelling and `kind`. A new entity a part of several names could
    /// designate carries those entities as merge candidates.
    ///
    /// A new entity needs typed evidence: a kind, a declared entity type, or
    /// a source agent the envelope names. A derived memory creates none and
    /// refers only to the entities its sources bound. Otherwise the referent
    /// stays unresolved and admission keeps its cited words. One name staged
    /// under kinds that may not be one individual stages one entity each.
    fn stage_identity(
        &self,
        entity_type: EntityTypeId,
        evidence: Result<AssertionEntityResolution<'_>, SpaceDerivationError>,
        kind: Option<EntityKind>,
        sourced: bool,
    ) -> Option<EntityId> {
        match evidence {
            Ok(AssertionEntityResolution::Existing(id)) => {
                let bound = self
                    .restating
                    .as_ref()
                    .is_none_or(|bound| bound.contains(id))
                    .then_some(id);
                if bound.is_some() {
                    self.settle_kind(id, kind.as_ref());
                }
                bound
            }
            Ok(AssertionEntityResolution::Unresolved) => None,
            Ok(AssertionEntityResolution::Vacant { .. })
                if self.restating.is_some()
                    || !(sourced
                        || kind.is_some()
                        || entity_type != OPEN_ASSERTION_ENTITY_TYPE) =>
            {
                None
            }
            Ok(AssertionEntityResolution::Vacant { tag, spelling }) => {
                let staged = self
                    .names
                    .borrow()
                    .get(&(entity_type, tag))
                    .and_then(|staged| {
                        staged
                            .iter()
                            .find(|(held, _)| match (held, &kind) {
                                (Some(held), Some(kind)) => held.may_be_same_individual(kind),
                                _ => true,
                            })
                            .map(|&(_, id)| id)
                    });
                if let Some(id) = staged {
                    if let Some(kind) = &kind {
                        if let Some(creation) = self.creations.borrow_mut().get_mut(&id) {
                            creation.kind.get_or_insert_with(|| kind.clone());
                        }
                        if let Some(held) = self
                            .names
                            .borrow_mut()
                            .get_mut(&(entity_type, tag))
                            .and_then(|staged| staged.iter_mut().find(|(_, held)| *held == id))
                        {
                            held.0.get_or_insert_with(|| kind.clone());
                        }
                    }
                    return Some(id);
                }
                let candidates = match &kind {
                    Some(kind) => match entity_named_in_part(
                        self.txn,
                        self.keys,
                        self.input.scope(),
                        entity_type,
                        kind,
                        spelling,
                    ) {
                        Ok(PartialName::One(id)) => return Some(id),
                        Ok(PartialName::Several(candidates)) => candidates,
                        Ok(PartialName::None) => Vec::new(),
                        Err(error) => {
                            self.error.set(Some(error.into()));
                            return None;
                        }
                    },
                    None => Vec::new(),
                };
                let mut hash = blake3::Hasher::new_derive_key("brain:assertion-entity");
                hash.update(self.input.identity().generation().as_bytes());
                hash.update(&entity_type.raw().to_le_bytes());
                hash.update(&tag);
                if let Some(kind) = &kind {
                    hash.update(&[u8::from(kind.is_person())]);
                }
                let mut bytes = [0; 16];
                hash.finalize_xof().fill(&mut bytes);
                let id = EntityId::from_bytes(bytes);
                self.known.borrow_mut().clear();
                self.creations.borrow_mut().insert(
                    id,
                    EntityCreation {
                        entity_type,
                        spelling: spelling.to_owned(),
                        kind: kind.clone(),
                        candidates,
                    },
                );
                self.names
                    .borrow_mut()
                    .entry((entity_type, tag))
                    .or_default()
                    .push((kind, id));
                Some(id)
            }
            Err(error) => {
                self.error.set(Some(error));
                None
            }
        }
    }
}

fn discard_fact_links(
    candidate: &mut AssertionCandidate,
    faults: Vec<(FactLinkKind, CandidateRef)>,
    diagnostics: &mut Vec<AdmissionDiagnostic>,
) {
    let ordinal = candidate.id();
    for (kind, target) in faults {
        let previous = diagnostics.len();
        diagnostics.extend(
            candidate
                .fact_link_paths(kind, target)
                .map(|(author, path)| AdmissionDiagnostic {
                    ordinal: link_author(ordinal, author),
                    kind: AdmissionDiagnosticKind::InvalidFactLink,
                    path: Some(path),
                }),
        );
        if diagnostics.len() == previous {
            diagnostics.push(AdmissionDiagnostic {
                ordinal,
                kind: AdmissionDiagnosticKind::InvalidFactLink,
                path: None,
            });
        }
        candidate.discard_fact_link(kind, target);
    }
}

fn link_author(parent: u32, author: Option<CandidateRef>) -> u32 {
    match author {
        Some(CandidateRef::Local(child)) => child,
        _ => parent,
    }
}

/// Whether `assertion`, a fact of a derived memory, denies values none of
/// which a source statement denies. A fact denying no value is not judged.
fn denies_unsourced(
    claims: &restatement::SourceClaims,
    assertion: &brain_core::nodes::Assertion,
    text: &str,
) -> bool {
    if assertion.polarity() != brain_core::nodes::Polarity::Negative {
        return false;
    }
    let values = assertion_projection::value_forms(assertion, text);
    !values.is_empty() && !claims.denies_any(&values)
}

impl SpaceDerivation {
    /// Prepare the canonical rows and resolved effects against the owner's pinned vocabulary.
    pub fn prepare_assertions(
        txn: &StatementWriteTransaction,
        keys: &dyn EntityKeys,
        vocabulary: &ActiveVocabulary,
        input: AdmissionInput<'_>,
        source_types: &dyn Fn(CandidateSourceRole) -> Option<EntityTypeId>,
    ) -> Result<PreparedAssertionSet, SpaceDerivationError> {
        let scope = input.scope();
        let source = active_memory(txn, scope, input.key().memory_id())?
            .ok_or(OwnerRefusal::SourceNotActive)?;
        if source.encoded_at_lsn != input.source_revision() {
            return Err(OwnerRefusal::StaleSourceRevision.into());
        }
        let source_bytes = open_source_text(txn, keys, input.key().memory_id())?
            .ok_or(OwnerRefusal::SourceNotActive)?;
        let text = source_str(&source_bytes)?;
        let source_context = source
            .open_source_context(Some(keys), text)
            .map_err(citation_text_error)?;
        if text != input.text() || source_context.as_ref() != input.source_context() {
            return Err(OwnerRefusal::StaleSourceRevision.into());
        }
        if vocabulary.schema().schema_generation_id() != input.schema_generation_id() {
            return Err(OwnerRefusal::StaleSchemaGeneration.into());
        }
        check_active_schema(txn, input.schema().schema_generation_id())?;
        let source_claims =
            restatement::SourceClaims::load(txn, scope, input.key().memory_id(), &source)?;
        let mut resolver = OwnerAdmission {
            txn,
            keys,
            input: &input,
            vocabulary,
            source_types,
            subject: source.subject(),
            finding_types: BTreeMap::new(),
            creations: RefCell::default(),
            settled: RefCell::default(),
            names: RefCell::default(),
            known: RefCell::default(),
            restating: source_claims
                .as_ref()
                .map(restatement::SourceClaims::entities),
            error: Cell::default(),
        };
        let labels = input.schema().detection_labels();
        for finding in input.findings().as_slice() {
            let Some(entity_type) = labels
                .get(finding.label)
                .and_then(|label| label.entity_type)
            else {
                continue;
            };
            resolver
                .finding_types
                .entry((finding.span.start(), finding.span.end()))
                .and_modify(|current| {
                    if *current != Some(entity_type) {
                        *current = None;
                    }
                })
                .or_insert(Some(entity_type));
        }
        let bindings = AdmissionBindings::new(&input, &resolver);
        let candidates = input.composed().as_slice();
        let key = input.key();
        let schema = input.schema().schema_generation_id();
        let mut bound = BTreeMap::new();
        let mut outcomes = Vec::with_capacity(candidates.len());
        let mut diagnostics = Vec::new();
        let mut repaired = BTreeMap::new();
        let mut link_diagnostics = Vec::new();
        let mut admission_refusals = Vec::new();
        for row in candidates {
            let CandidateOutcome::Decoded(candidate) = &row.outcome else {
                continue;
            };
            if candidate.noun_phrase().is_some_and(|arguments| {
                !arguments.joins_named_referents(|argument| {
                    names_known_entity(input.text(), argument, &resolver)
                })
            }) {
                let path = FactFieldPath::of_ordinal(
                    row.ordinal,
                    &[FactPathSegment::Field(FactField::Quote)],
                )
                .map_err(|_| {
                    OwnerRefusal::from(DerivationError::AssertionMembership(row.ordinal))
                })?;
                admission_refusals.push((
                    row.ordinal,
                    ComposeRefusal::new(ComposeReason::NounPhraseDecomposition, path),
                ));
                continue;
            }
            let mut faults: Vec<_> = candidate
                .fact_link_targets()
                .filter(|&(_, target)| bindings.reference(target).is_err())
                .collect();
            faults.sort_unstable();
            faults.dedup();
            let mut repair_diagnostics = Vec::new();
            let candidate = if faults.is_empty() {
                candidate
            } else {
                let mut copy = candidate.clone();
                discard_fact_links(&mut copy, faults, &mut repair_diagnostics);
                repaired.entry(row.ordinal).or_insert(copy)
            };
            match bindings.bind_candidate(row.ordinal, candidate) {
                Ok(candidate)
                    if source_claims.as_ref().is_some_and(|claims| {
                        denies_unsourced(claims, candidate.assertion(), input.text())
                    }) =>
                {
                    let path = FactFieldPath::of_ordinal(
                        row.ordinal,
                        &[FactPathSegment::Field(FactField::Polarity)],
                    )
                    .map_err(|_| {
                        OwnerRefusal::from(DerivationError::AssertionMembership(row.ordinal))
                    })?;
                    admission_refusals.push((
                        row.ordinal,
                        ComposeRefusal::new(ComposeReason::UnsourcedDenial, path),
                    ));
                }
                Ok(candidate) => {
                    link_diagnostics.extend(repair_diagnostics);
                    if candidate.assertion().id() != row.ordinal {
                        return Err(OwnerRefusal::from(DerivationError::AssertionMembership(
                            row.ordinal,
                        ))
                        .into());
                    }
                    if bound.insert(row.ordinal, candidate).is_some() {
                        return Err(OwnerRefusal::from(DerivationError::DuplicateOrdinal(
                            row.ordinal,
                        ))
                        .into());
                    }
                }
                Err(reason) => {
                    if let Some(path) = candidate.references().find_map(|target| {
                        (bindings.reference(target) == Err(reason))
                            .then(|| candidate.reference_path(target))
                            .flatten()
                    }) {
                        diagnostics.push(AdmissionDiagnostic {
                            ordinal: row.ordinal,
                            kind: AdmissionDiagnosticKind::InvalidFactLink,
                            path: Some(path),
                        });
                    }
                    outcomes.push(AdmitReceiptRow {
                        ordinal: row.ordinal,
                        disposition: AdmissionDisposition::Dropped(reason),
                    });
                }
            }
        }
        if let Some(error) = resolver.error.take() {
            return Err(error);
        }
        let times = ValidatedCandidateGraph::for_admission(
            key,
            schema,
            bound.values().map(|row| row.assertion()),
        )
        .map_err(OwnerRefusal::from)?
        .resolve_times();
        for (ordinal, time) in times {
            let disposition = match time {
                Ok(time) => {
                    if let Some(kind) = unresolved_anchor(bound[&ordinal].assertion(), time) {
                        diagnostics.push(AdmissionDiagnostic {
                            ordinal,
                            kind,
                            path: None,
                        });
                    }
                    AdmissionDisposition::Admitted(key.assertion_id(ordinal))
                }
                Err(fault) => {
                    let index = candidates
                        .binary_search_by_key(&ordinal, |row| row.ordinal)
                        .expect("bound assertion has a candidate");
                    let CandidateOutcome::Decoded(candidate) = &candidates[index].outcome else {
                        unreachable!("bound candidate was decoded")
                    };
                    if let Some(path) = candidate.references().find_map(|target| {
                        (bindings.reference(target) == Ok(fault.target()))
                            .then(|| candidate.reference_path(target))
                            .flatten()
                    }) {
                        diagnostics.push(AdmissionDiagnostic {
                            ordinal,
                            kind: AdmissionDiagnosticKind::InvalidFactLink,
                            path: Some(path),
                        });
                    }
                    bound.remove(&ordinal);
                    AdmissionDisposition::Dropped(fault.reason())
                }
            };
            outcomes.push(AdmitReceiptRow {
                ordinal,
                disposition,
            });
        }
        let invalid =
            admission_graph::invalid_fact_links(key, bound.values().map(|row| row.assertion()));
        for chunk in invalid.chunk_by(|left, right| left.0 == right.0) {
            let ordinal = chunk[0].0;
            let index = candidates
                .binary_search_by_key(&ordinal, |row| row.ordinal)
                .expect("bound assertion has a candidate");
            let CandidateOutcome::Decoded(original) = &candidates[index].outcome else {
                unreachable!("bound candidate was decoded");
            };
            let mut candidate = repaired
                .remove(&ordinal)
                .unwrap_or_else(|| original.clone());
            let mut faults: Vec<_> = candidate
                .fact_link_targets()
                .filter(|&(kind, target)| {
                    bindings
                        .reference(target)
                        .is_ok_and(|id| chunk.binary_search(&(ordinal, kind, id)).is_ok())
                })
                .collect();
            faults.sort_unstable();
            faults.dedup();
            discard_fact_links(&mut candidate, faults, &mut link_diagnostics);
            let replacement = bindings
                .bind_candidate(ordinal, &candidate)
                .map_err(|reason| OwnerRefusal::Projection { ordinal, reason })?;
            bound.insert(ordinal, replacement);
        }
        if let Some(error) = resolver.error.take() {
            return Err(error);
        }
        let mut nested = nested_ordinals(
            candidates
                .iter()
                .filter(|row| {
                    matches!(&row.outcome, CandidateOutcome::Decoded(candidate) if candidate.explicitly_nested())
                })
                .map(|row| row.ordinal),
            bound.iter().flat_map(|(&ordinal, row)| {
                admission_graph::proposition_links(ordinal, row.assertion(), |child| {
                    bound.get(&child).map(|child| child.assertion().modality())
                })
            }),
        );
        for row in candidates {
            let CandidateOutcome::Decoded(candidate) = &row.outcome else {
                continue;
            };
            if let Some(admitted) = bound.get_mut(&row.ordinal) {
                // An independently supported fact is published on its own when its embedding link is lost.
                admitted.set_nested(nested.remove(&row.ordinal));
            } else {
                // An inverse link belongs to the child that authored it.
                for (kind, target) in candidate.fact_link_targets() {
                    for (author, path) in candidate.fact_link_paths(kind, target) {
                        if let Some(CandidateRef::Local(ordinal)) = author {
                            link_diagnostics.push(AdmissionDiagnostic {
                                ordinal,
                                kind: AdmissionDiagnosticKind::InvalidFactLink,
                                path: Some(path),
                            });
                        }
                    }
                }
            }
        }
        diagnostics.extend(
            link_diagnostics
                .into_iter()
                .filter(|row| bound.contains_key(&row.ordinal)),
        );
        let candidates: Vec<_> = bound.into_values().collect();
        let participants = resolver.declared_actors();
        if let Some(error) = resolver.error.take() {
            return Err(error);
        }
        let effects = project_assertions(
            &input,
            HoldsPredicate::resolve_for_write(txn)?,
            &candidates,
            &participants,
            StagedEntities::new(&resolver.creations.borrow(), &resolver.settled.borrow()),
            ASSERTION_LIMITS.max_bytes,
        )?;
        let mut assertions = Vec::with_capacity(candidates.len());
        let mut downgrades = Vec::new();
        for candidate in candidates {
            let (assertion, slots, binding_diagnostics) = candidate.into_parts();
            assertions.push(assertion);
            downgrades.extend(slots);
            diagnostics.extend(binding_diagnostics);
        }
        let receipt = receipts::complete_admission(
            input.findings(),
            input.composed(),
            &admission_refusals,
            outcomes,
            downgrades,
            diagnostics,
        )
        .map_err(OwnerRefusal::from)?;
        let rows = AssertionSetRows::new(
            key,
            input.source_revision(),
            input.schema().schema_generation_id(),
            assertions,
            receipt,
        )
        .map_err(OwnerRefusal::from)?;
        let ticket = schema_ticket_for_attempt(
            txn,
            input.identity(),
            input.namespace(),
            key.memory_id(),
            rows.schema_generation_id(),
            rows.source_revision(),
        )?
        .filter(|ticket| ticket.target() == rows.schema_generation_id());
        Ok(prepare_set(rows, effects, ticket)?)
    }
}

fn unresolved_anchor(
    assertion: &brain_core::nodes::Assertion,
    bounds: Option<AssertionTimeBounds>,
) -> Option<AdmissionDiagnosticKind> {
    assertion.time()?.anchor()?;
    let bounds = bounds?;
    matches!(
        (bounds.start(), bounds.end()),
        (
            AssertionTimeBound::Unknown | AssertionTimeBound::Unresolved,
            _
        ) | (
            _,
            AssertionTimeBound::Unknown | AssertionTimeBound::Unresolved
        )
    )
    .then_some(AdmissionDiagnosticKind::UnresolvedTimeAnchor)
}

#[cfg(test)]
fn prepare_assertion_set(
    txn: &StatementWriteTransaction,
    keys: &dyn EntityKeys,
    vocabulary: &ActiveVocabulary,
    input: AdmissionInput<'_>,
) -> Result<PreparedAssertionSet, SpaceDerivationError> {
    SpaceDerivation::prepare_assertions(txn, keys, vocabulary, input, &|_| None)
}

/// What `spelling`'s name tag under `entity_type` holds in `scope`.
enum TagHolder {
    Vacant,
    Direct(EntityId),
    Merged { id: EntityId, into: EntityId },
    Deleted,
}

fn tag_holder(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_type: EntityTypeId,
    spelling: &str,
) -> Result<TagHolder, SpaceDerivationError> {
    let tag = name_tag_of(keys, entity_type, spelling)?;
    let found = txn
        .open_table(ENTITY_BY_NAME_TAG_TABLE)?
        .get(&(
            scope.namespace_id,
            scope.space_id_bytes,
            entity_type.raw(),
            tag,
        ))?
        .map(|g| EntityId::from(g.value()));
    let Some(id) = found else {
        return Ok(TagHolder::Vacant);
    };
    let Some(row) = entity_identity_get_inside_wtxn(txn, id)? else {
        return Ok(TagHolder::Deleted);
    };
    if row.scope() != scope || row.is_tombstoned() {
        return Ok(TagHolder::Deleted);
    }
    Ok(match row.merged_into() {
        Some(into) => TagHolder::Merged { id, into },
        None => TagHolder::Direct(id),
    })
}

/// Whether `id` is a live, unmerged entity of `scope`.
fn live_entity_in(
    txn: &WriteTransaction,
    scope: RowScope,
    id: EntityId,
) -> Result<bool, SpaceDerivationError> {
    Ok(
        entity_identity_get_inside_wtxn(txn, id)?.is_some_and(|row| {
            row.scope() == scope && !row.is_tombstoned() && row.merged_into().is_none()
        }),
    )
}

/// Whether a mention of `kind` may name the entity `id`: an unknown kind on
/// either side may ([`EntityKind::may_be_same_individual`]).
fn kinds_agree(
    txn: &WriteTransaction,
    kind: Option<&EntityKind>,
    id: EntityId,
) -> Result<bool, SpaceDerivationError> {
    let Some(kind) = kind else {
        return Ok(true);
    };
    let held = entity_identity_get_inside_wtxn(txn, id)?
        .and_then(|row| row.kind)
        .and_then(|held| EntityKind::new(&held));
    Ok(held.is_none_or(|held| held.may_be_same_individual(kind)))
}

/// Whether `id` is a live, unmerged entity of `entity_type` in `scope`.
/// An attach names a non-nil entity; a proposal names
/// 1..=[`MAX_PROPOSALS_PER_ENTITY`] distinct non-nil candidates, each scored
/// at most [`SCORE_SCALE`].
fn valid_resolution(resolution: &FuzzyVerdict) -> bool {
    match resolution {
        FuzzyVerdict::None => true,
        FuzzyVerdict::Attach(target) => target.to_bytes() != [0; 16],
        FuzzyVerdict::Propose(candidates) => {
            let mut seen = HashSet::with_capacity(candidates.len());
            (1..=MAX_PROPOSALS_PER_ENTITY).contains(&candidates.len())
                && candidates.iter().all(|(candidate, score)| {
                    candidate.to_bytes() != [0; 16]
                        && *score <= SCORE_SCALE
                        && seen.insert(*candidate)
                })
        }
    }
}

/// Whether a retraction's object names a stored claim's object: equal
/// objects match, and two texts match when the normalized word set of one
/// holds every word of the other. Entity objects match only the same entity.
pub fn retraction_matches(stored: &StatementObject, retracted: &StatementObject) -> bool {
    if stored == retracted {
        return true;
    }
    let text = |o: &StatementObject| match o {
        StatementObject::Value(StatementValue::Text(t)) => Some(words(t)),
        _ => None,
    };
    let (Some(a), Some(b)) = (text(stored), text(retracted)) else {
        return false;
    };
    !a.is_empty() && !b.is_empty() && (a.is_subset(&b) || b.is_subset(&a))
}

fn words(text: &str) -> HashSet<String> {
    normalize_name(text)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

/// An active memory row of this scope, or `None` when it is absent, inactive
/// or owned by another scope.
fn active_memory(
    txn: &WriteTransaction,
    scope: RowScope,
    id: MemoryId,
) -> Result<Option<MemoryMetadata>, SpaceDerivationError> {
    if id.namespace() != scope.namespace() {
        return Ok(None);
    }
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let row = memories.get(&id.to_be_bytes())?.map(|r| r.value());
    Ok(row.filter(|r| {
        r.memory_id_bytes == id.to_be_bytes()
            && r.namespace_id == scope.namespace_id
            && r.space_id_bytes == scope.space_id_bytes
            && r.is_active()
    }))
}

fn scoped_live_source(
    txn: &ReadTransaction,
    scope: RowScope,
    id: MemoryId,
    subject: Option<SubjectId>,
) -> Result<bool, SpaceDerivationError> {
    if id.namespace() != scope.namespace() {
        return Ok(false);
    }
    let memories = match txn.open_table(MEMORIES_TABLE) {
        Ok(memories) => memories,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    let memory = memories.get(id.to_be_bytes())?;
    Ok(memory.is_some_and(|row| {
        let row = row.value();
        row.memory_id_bytes == id.to_be_bytes()
            && row.namespace_id == scope.namespace_id
            && row.space_id_bytes == scope.space_id_bytes
            && row.is_active()
            && row.subject() == subject
    }))
}

fn open_source_text(
    txn: &WriteTransaction,
    keys: &dyn SubjectDataKeys,
    memory: MemoryId,
) -> Result<Option<zeroize::Zeroizing<Vec<u8>>>, SpaceDerivationError> {
    crate::tables::memory_payload::open_text_in_write(txn, Some(keys), memory)
        .map_err(citation_text_error)
}

fn source_str(bytes: &[u8]) -> Result<&str, SpaceDerivationError> {
    std::str::from_utf8(bytes).map_err(|_| SpaceDerivationCorruption::BodyEncoding.into())
}

fn citation_text_error(
    error: crate::tables::memory_payload::MemoryPayloadError,
) -> SpaceDerivationError {
    use crate::tables::memory_payload::MemoryPayloadError;

    match error {
        MemoryPayloadError::Storage(_) => {
            redb::StorageError::Io(std::io::Error::other(error)).into()
        }
        MemoryPayloadError::NoSubjectKey => {
            SpaceDerivationError::Seal(MentionKeyError::NoSubjectKey)
        }
        MemoryPayloadError::NoSpaceKey => SpaceDerivationError::Seal(MentionKeyError::NoSpaceKey),
        MemoryPayloadError::VariantMismatch | MemoryPayloadError::SubjectUnnamed => {
            SpaceDerivationError::Seal(MentionKeyError::VariantMismatch)
        }
        _ => SpaceDerivationError::Seal(MentionKeyError::Unreadable),
    }
}

fn require_unused_ids(
    txn: &WriteTransaction,
    graph: &DerivedGraph,
) -> Result<(), SpaceDerivationError> {
    let taken = || SpaceDerivationError::Corruption(SpaceDerivationCorruption::IdTaken);
    let entities = txn.open_table(ENTITIES_TABLE)?;
    for e in &graph.entities {
        if entities.get(&e.id.to_bytes())?.is_some() {
            return Err(taken());
        }
    }
    let statements = txn.open_statement_rows()?;
    for s in &graph.statements {
        if statements.get(&s.id.to_bytes())?.is_some() {
            return Err(taken());
        }
    }
    let relations = txn.open_table(RELATION_METADATA_TABLE)?;
    for r in &graph.relations {
        if relations.get(&r.id.to_bytes())?.is_some() {
            return Err(taken());
        }
    }
    Ok(())
}

fn entity_type_id(
    txn: &WriteTransaction,
    scope: RowScope,
    qname: &QualifiedName,
) -> Result<EntityTypeId, SpaceDerivationError> {
    let types = TypeScope::space(scope.namespace_id, scope.space_id_bytes);
    declared_entity_type_lookup(txn, types, qname.name())
        .map_err(|error| EntityOpError::Table(table_error(error)))?
        .map(|definition| definition.id())
        .ok_or_else(|| SpaceDerivationInvalid::UnknownEntityType(qname.as_str().to_owned()).into())
}

const GENERIC_RELATION_TYPE: &str = "related_to";

fn authored_relation_type(
    txn: &WriteTransaction,
    scope: RowScope,
    relation: &DerivedRelation,
) -> Result<(RelationTypeId, Option<OpenRelationLabel>), SpaceDerivationError> {
    let qname = &relation.relation_type;
    if qname.namespace() != SYSTEM_SCHEMA_NAMESPACE {
        let declarations = DeclScope::space(qname.namespace(), scope.space_id_bytes);
        if let Some(id) = relation_type_space_declared(txn, declarations, qname.name())? {
            return Ok((id, None));
        }
    }
    if relation.open_label.is_none()
        && (qname.namespace() != SYSTEM_SCHEMA_NAMESPACE || qname.name() != GENERIC_RELATION_TYPE)
    {
        return Err(SpaceDerivationInvalid::UnknownRelationType(qname.as_str().to_owned()).into());
    }
    let id = relation_type_system_declared(txn, GENERIC_RELATION_TYPE)?.ok_or_else(|| {
        SpaceDerivationInvalid::UnknownRelationType("brain:related_to".to_owned())
    })?;
    Ok((id, relation.open_label.clone()))
}

fn table_error(error: crate::entity::types::EntityTypeOpError) -> redb::TableError {
    use crate::entity::types::EntityTypeOpError as E;
    match error {
        E::Table(e) => e,
        E::Storage(e) => redb::TableError::Storage(e),
        E::AlreadyExists { .. } => {
            redb::TableError::Storage(redb::StorageError::Corrupted("entity type registry".into()))
        }
    }
}

fn entity_name(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<String>, SpaceDerivationError> {
    Ok(entity_get_inside_wtxn(txn, keys, id)?.and_then(|e| e.canonical_name))
}

// ---------------------------------------------------------------------------
// Body codec, digest and receipts.
// ---------------------------------------------------------------------------

fn source_row_aad(
    identity: SpaceIdentity,
    source: MemoryId,
    id: &[u8],
    purpose: &'static str,
) -> RowAad {
    let mut row = format!(
        "{}/{}/{:032x}/",
        identity.space().0,
        identity.generation(),
        source.raw()
    );
    push_hex(&mut row, id);
    RowAad::new(identity.namespace().to_string(), row, purpose)
}

fn seal_source_row(
    identity: SpaceIdentity,
    source: MemoryId,
    id: &[u8],
    purpose: &'static str,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
    row: &impl serde::Serialize,
) -> Result<Vec<u8>, SpaceDerivationError> {
    let plain = zeroize::Zeroizing::new(
        serde_json::to_vec(row).map_err(|_| SpaceDerivationCorruption::BodyEncoding)?,
    );
    seal_source_bytes(identity, source, id, purpose, subject, keys, &plain)
}

/// Seals a source row's encoded plaintext under the subject's key, or the
/// space's when the row has no subject, bound to its source, id and purpose.
fn seal_source_bytes(
    identity: SpaceIdentity,
    source: MemoryId,
    id: &[u8],
    purpose: &'static str,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
    plain: &[u8],
) -> Result<Vec<u8>, SpaceDerivationError> {
    let aad = source_row_aad(identity, source, id, purpose);
    let seal = match subject {
        Some(subject) => keys
            .seal_subject_payload(subject, &aad, plain)
            .map(MentionSeal::Subject),
        None => keys.seal_space_payload(&aad, plain).map(MentionSeal::Space),
    }
    .map_err(SpaceDerivationError::Seal)?;
    Ok(rkyv::to_bytes::<rkyv::rancor::Error>(&seal)
        .map_err(|_| SpaceDerivationCorruption::BodyEncoding)?
        .into_vec())
}

fn open_source_row<T: serde::de::DeserializeOwned>(
    identity: SpaceIdentity,
    source: MemoryId,
    id: &[u8],
    purpose: &'static str,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
    row: &[u8],
) -> Result<T, SpaceDerivationError> {
    let plain = open_source_bytes(identity, source, id, purpose, subject, keys, row)?;
    serde_json::from_slice(&plain).map_err(|_| SpaceDerivationCorruption::BodyEncoding.into())
}

/// Opens a sealed source row to its encoded plaintext; refuses a row sealed
/// for another source, id, purpose or key.
fn open_source_bytes(
    identity: SpaceIdentity,
    source: MemoryId,
    id: &[u8],
    purpose: &'static str,
    subject: Option<SubjectId>,
    keys: &dyn SubjectDataKeys,
    row: &[u8],
) -> Result<zeroize::Zeroizing<Vec<u8>>, SpaceDerivationError> {
    let aad = source_row_aad(identity, source, id, purpose);
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(row.len());
    aligned.extend_from_slice(row);
    let seal = rkyv::from_bytes::<MentionSeal, rkyv::rancor::Error>(&aligned)
        .map_err(|_| SpaceDerivationCorruption::BodyEncoding)?;
    match (subject, &seal) {
        (Some(subject), MentionSeal::Subject(sealed)) => {
            keys.open_subject_payload(subject, &aad, sealed)
        }
        (None, MentionSeal::Space(sealed)) => keys.open_space_payload(&aad, sealed),
        _ => Err(MentionKeyError::VariantMismatch),
    }
    .map_err(SpaceDerivationError::Seal)
}

fn body_aad(identity: SpaceIdentity, origin: DerivationOrigin) -> RowAad {
    let mut row = format!(
        "space-derivation/{}/{}/",
        identity.space().0,
        identity.generation()
    );
    push_hex(&mut row, &origin.key());
    RowAad::new(identity.namespace().to_string(), row, BODY_PURPOSE)
}

/// A digest of the whole record keyed by the generation's name-tag key, so it
/// confirms no guessed content to a reader without that key.
fn body_digest(
    derivation: &SpaceDerivation,
    keys: &dyn EntityKeys,
) -> Result<[u8; 32], SpaceDerivationError> {
    sealed_body_digest(
        derivation.identity,
        derivation.namespace,
        derivation.origin,
        derivation.subject,
        derivation.derived_at_unix_nanos,
        &encode_body(derivation.session, &derivation.body)?,
        keys,
    )
}

fn sealed_body_digest(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    origin: DerivationOrigin,
    subject: Option<SubjectId>,
    derived_at_unix_nanos: u64,
    body: &[u8],
    keys: &dyn EntityKeys,
) -> Result<[u8; 32], SpaceDerivationError> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DIGEST_DOMAIN);
    hasher.update(identity.namespace().as_bytes());
    hasher.update(identity.space().0.as_bytes());
    hasher.update(identity.generation().as_bytes());
    hasher.update(&namespace.raw().to_be_bytes());
    hasher.update(&origin.key());
    hasher.update(&origin.request_digest());
    match subject {
        Some(subject) => {
            hasher.update(&[1]);
            hasher.update(&subject.to_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }
    hasher.update(&derived_at_unix_nanos.to_be_bytes());
    hasher.update(body);
    let mut preimage = String::from("space-derivation:");
    push_hex(&mut preimage, hasher.finalize().as_bytes());
    keys.name_tag(DIGEST_TAG_TYPE, &preimage)
        .map_err(SpaceDerivationError::Seal)
}

fn write_receipt(
    txn: &WriteTransaction,
    key: [u8; 17],
    receipt: SpaceDerivationReceipt,
) -> Result<(), SpaceDerivationError> {
    let mut table = txn.open_table(RECEIPTS)?;
    table.insert(key, encode_receipt(receipt).as_slice())?;
    Ok(())
}

fn encode_receipt(receipt: SpaceDerivationReceipt) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(
        RECEIPT_BASE_LEN + 8 * usize::from(receipt.extraction_revision.is_some()),
    );
    bytes.extend_from_slice(&RECEIPT_TAG);
    bytes.extend_from_slice(receipt.identity.namespace().as_bytes());
    bytes.extend_from_slice(receipt.identity.space().0.as_bytes());
    bytes.extend_from_slice(receipt.identity.generation().as_bytes());
    bytes.extend_from_slice(&receipt.namespace.raw().to_be_bytes());
    bytes.extend_from_slice(&receipt.origin.key());
    bytes.extend_from_slice(&receipt.origin.request_digest());
    bytes.extend_from_slice(&receipt.body_digest);
    bytes.extend_from_slice(&receipt.lsn.raw().to_be_bytes());
    for count in [
        receipt.counts.entities,
        receipt.counts.mentions,
        receipt.counts.statements,
        receipt.counts.relations,
        receipt.counts.retracted,
        receipt.counts.proposals,
        receipt.counts.dropped,
        receipt.counts.claims_unbound,
    ] {
        bytes.extend_from_slice(&count.to_be_bytes());
    }
    bytes.push(u8::from(receipt.stale));
    put_opt(&mut bytes, receipt.extraction_revision);
    bytes
}

fn decode_receipt(
    bytes: &[u8],
    identity: SpaceIdentity,
    key: [u8; 17],
) -> Result<SpaceDerivationReceipt, SpaceDerivationError> {
    let corrupt = || SpaceDerivationError::from(SpaceDerivationCorruption::ReceiptEncoding);
    if bytes.len() < RECEIPT_BASE_LEN || bytes[..4] != RECEIPT_TAG {
        return Err(corrupt());
    }
    let mut reader = Reader::new(&bytes[4..]);
    let mut read = || reader.array::<16>().ok_or_else(corrupt);
    let owner = SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes(read()?),
        SpaceId(uuid::Uuid::from_bytes(read()?)),
        uuid::Uuid::from_bytes(read()?),
    )
    .map_err(|_| corrupt())?;
    if owner != identity {
        return Err(SpaceDerivationCorruption::WrongOwner.into());
    }
    let namespace = NamespaceId::from(reader.u32().ok_or_else(corrupt)?);
    let stored_key = reader.array::<17>().ok_or_else(corrupt)?;
    if stored_key != key {
        return Err(corrupt());
    }
    let request_digest = reader.array::<32>().ok_or_else(corrupt)?;
    let origin = DerivationOrigin::from_parts(stored_key, request_digest).ok_or_else(corrupt)?;
    let body_digest = reader.array::<32>().ok_or_else(corrupt)?;
    let lsn = Lsn(reader.u64().ok_or_else(corrupt)?);
    let mut count = || reader.u32().ok_or_else(corrupt);
    let counts = DerivedCounts {
        entities: count()?,
        mentions: count()?,
        statements: count()?,
        relations: count()?,
        retracted: count()?,
        proposals: count()?,
        dropped: count()?,
        claims_unbound: count()?,
    };
    let stale = match reader.u8() {
        Some(0) => false,
        Some(1) => true,
        _ => return Err(corrupt()),
    };
    let extraction_revision = reader.opt().ok_or_else(corrupt)?;
    if lsn.raw() == 0
        || !reader.is_done()
        || (extraction_revision.is_some()
            && (stale || !matches!(origin, DerivationOrigin::Extraction { .. })))
    {
        return Err(corrupt());
    }
    Ok(SpaceDerivationReceipt {
        identity: owner,
        namespace,
        origin,
        body_digest,
        lsn,
        counts,
        stale,
        extraction_revision,
    })
}

const NODE_DERIVED: u8 = 0;
const NODE_EXISTING: u8 = 1;
const NODE_MEMORY: u8 = 2;
const SETTLE_GRAPH: u8 = 5;
const SETTLE_ASSERTIONS: u8 = 3;
const SETTLE_ABANDONED: u8 = 1;
const SETTLE_FAILED: u8 = 4;

fn encode_body(session: SessionId, body: &DerivationBody) -> Result<Vec<u8>, SpaceDerivationError> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(&session.raw().to_be_bytes());
    match body {
        DerivationBody::Abandoned { cause, reason } => {
            out.push(SETTLE_ABANDONED);
            out.push(failure_cause_code(*cause));
            put_bytes(&mut out, reason.as_bytes());
        }
        DerivationBody::Failed(failed) => {
            out.push(SETTLE_FAILED);
            out.extend_from_slice(&failed.key.memory_id().to_be_bytes());
            out.extend_from_slice(&failed.key.generation().get().to_be_bytes());
            out.extend_from_slice(&failed.source_revision.to_be_bytes());
            out.extend_from_slice(failed.schema_generation_id.as_bytes());
            put_bytes(
                &mut out,
                &encode_failed_derivation_receipt(&failed.receipt, ASSERTION_LIMITS)?,
            );
        }
        DerivationBody::Assertions(set) => {
            out.push(SETTLE_ASSERTIONS);
            put_bytes(
                &mut out,
                &encode_assertion_set_rows(&set.rows, ASSERTION_LIMITS)?,
            );
            put_bytes(&mut out, &set.effects);
            out.push(u8::from(set.ticket.is_some()));
            put_bytes(&mut out, &hype::encode_hype_questions(&set.questions));
        }
        DerivationBody::Graph(graph) => {
            out.push(SETTLE_GRAPH);
            put_len(&mut out, graph.entities.len());
            for e in &graph.entities {
                out.extend_from_slice(&e.id.to_bytes());
                put_bytes(&mut out, e.entity_type.as_str().as_bytes());
                put_bytes(&mut out, e.spelling.as_bytes());
                put_len(&mut out, e.aliases.len());
                for alias in &e.aliases {
                    put_bytes(&mut out, alias.as_bytes());
                }
                put_bytes(&mut out, &e.attributes);
                out.extend_from_slice(&e.confidence.to_bits().to_be_bytes());
            }
            put_len(&mut out, graph.relations.len());
            for r in &graph.relations {
                out.extend_from_slice(&r.id.to_bytes());
                put_bytes(&mut out, r.relation_type.as_str().as_bytes());
                match &r.open_label {
                    Some(label) => {
                        out.push(1);
                        put_bytes(&mut out, label.text.as_bytes());
                        put_bytes(&mut out, label.definition.as_bytes());
                    }
                    None => out.push(0),
                }
                put_node(&mut out, r.from);
                put_node(&mut out, r.to);
                out.extend_from_slice(&r.confidence.to_bits().to_be_bytes());
                out.extend_from_slice(&r.extractor_id.raw().to_be_bytes());
                put_len(&mut out, r.evidence.len());
                for id in &r.evidence {
                    out.extend_from_slice(&id.to_be_bytes());
                }
                put_opt(&mut out, r.valid_from_unix_nanos);
                put_opt(&mut out, r.valid_to_unix_nanos);
            }
        }
    }
    if out.len() > MAX_DERIVATION_RECORD_BYTES {
        return Err(OwnerRefusal::EffectsLimit.into());
    }
    Ok(out)
}

fn put_len(out: &mut Vec<u8>, len: usize) {
    out.extend_from_slice(&u16::try_from(len).unwrap_or(u16::MAX).to_be_bytes());
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&u32::try_from(bytes.len()).unwrap_or(u32::MAX).to_be_bytes());
    out.extend_from_slice(bytes);
}

fn put_opt(out: &mut Vec<u8>, value: Option<u64>) {
    match value {
        Some(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_be_bytes());
        }
        None => out.push(0),
    }
}

fn put_node(out: &mut Vec<u8>, node: DerivedNode) {
    match node {
        DerivedNode::Derived(ordinal) => {
            out.push(NODE_DERIVED);
            out.extend_from_slice(&ordinal.to_be_bytes());
        }
        DerivedNode::Existing(id) => {
            out.push(NODE_EXISTING);
            out.extend_from_slice(&id.to_bytes());
        }
        DerivedNode::Memory => out.push(NODE_MEMORY),
    }
}

pub struct DerivationSeal<'a> {
    pub bytes: &'a [u8],
    pub source_text: Option<&'a str>,
}

fn open_derivation_seal(
    identity: SpaceIdentity,
    origin: DerivationOrigin,
    subject: Option<SubjectId>,
    sealed_body: &[u8],
    keys: &dyn SubjectDataKeys,
) -> Result<zeroize::Zeroizing<Vec<u8>>, SpaceDerivationError> {
    let mut buf = rkyv::util::AlignedVec::<16>::with_capacity(sealed_body.len());
    buf.extend_from_slice(sealed_body);
    let seal = rkyv::from_bytes::<MentionSeal, rkyv::rancor::Error>(&buf)
        .map_err(|_| SpaceDerivationCorruption::BodyEncoding)?;
    let aad = body_aad(identity, origin);
    match (subject, &seal) {
        (Some(subject), MentionSeal::Subject(sealed)) => {
            keys.open_subject_payload(subject, &aad, sealed)
        }
        (None, MentionSeal::Space(sealed)) => keys.open_space_payload(&aad, sealed),
        _ => Err(MentionKeyError::VariantMismatch),
    }
    .map_err(SpaceDerivationError::Seal)
}

fn decode_body(
    bytes: &[u8],
    source_text: Option<&str>,
) -> Result<(SessionId, DerivationBody), SpaceDerivationError> {
    let corrupt = || SpaceDerivationError::from(SpaceDerivationCorruption::BodyEncoding);
    if bytes.len() > MAX_DERIVATION_RECORD_BYTES {
        return Err(corrupt());
    }
    let mut r = Reader::new(bytes);
    let session = SessionId(r.u64().ok_or_else(corrupt)?);
    let body = match r.u8().ok_or_else(corrupt)? {
        SETTLE_ABANDONED => DerivationBody::Abandoned {
            cause: match r.u8().ok_or_else(corrupt)? {
                1 => FailureCause::PermanentProviderFailure,
                2 => FailureCause::RetryExhausted,
                3 => FailureCause::PublicationFailed,
                4 => FailureCause::InvalidData,
                _ => return Err(corrupt()),
            },
            reason: r.string().ok_or_else(corrupt)?,
        },
        SETTLE_FAILED => {
            let memory = MemoryId::from_be_bytes(r.array().ok_or_else(corrupt)?);
            let generation = DerivationGeneration::new(r.u64().ok_or_else(corrupt)?)
                .map_err(OwnerRefusal::from)?;
            let key = DerivationKey::new(memory, generation).map_err(OwnerRefusal::from)?;
            let source_revision = r.u64().ok_or_else(corrupt)?;
            let schema_generation_id =
                SchemaGenerationId::from_bytes(r.array().ok_or_else(corrupt)?);
            let receipt =
                decode_failed_derivation_receipt(r.bytes().ok_or_else(corrupt)?, ASSERTION_LIMITS)?;
            DerivationBody::Failed(Arc::new(FailedDerivation {
                key,
                source_revision,
                schema_generation_id,
                receipt,
            }))
        }
        SETTLE_ASSERTIONS => {
            let text = source_text.ok_or(OwnerRefusal::SourceNotActive)?;
            let rows =
                decode_assertion_set_rows(r.bytes().ok_or_else(corrupt)?, ASSERTION_LIMITS, text)?;
            let effects = r.bytes().ok_or_else(corrupt)?;
            decode_assertion_effects(&rows, effects, ASSERTION_LIMITS.max_bytes)?;
            let ticket = match r.u8() {
                Some(0) => None,
                Some(1) => Some(
                    SchemaRebuildTicket::new(
                        rows.schema_generation_id(),
                        rows.key().memory_id(),
                        rows.source_revision(),
                    )
                    .map_err(|_| OwnerRefusal::TicketMismatch)?,
                ),
                _ => return Err(corrupt()),
            };
            let questions = hype::decode_hype_questions(r.bytes().ok_or_else(corrupt)?)?;
            DerivationBody::Assertions(Arc::new(RecordedAssertionSet {
                rows,
                effects: effects.into(),
                ticket,
                questions,
            }))
        }
        SETTLE_GRAPH => {
            let mut entities = Vec::new();
            for _ in 0..r.len().ok_or_else(corrupt)? {
                let id = EntityId::from_bytes(r.array().ok_or_else(corrupt)?);
                let entity_type = QualifiedName::parse(&r.string().ok_or_else(corrupt)?)?;
                let spelling = r.string().ok_or_else(corrupt)?;
                let mut aliases = Vec::new();
                for _ in 0..r.len().ok_or_else(corrupt)? {
                    aliases.push(r.string().ok_or_else(corrupt)?);
                }
                let attributes = r.bytes().ok_or_else(corrupt)?.to_vec();
                let confidence = r.f32().ok_or_else(corrupt)?;
                entities.push(
                    DerivedEntity::new(id, entity_type, spelling, attributes, confidence)?
                        .with_aliases(aliases)?,
                );
            }
            let mut relations = Vec::new();
            for _ in 0..r.len().ok_or_else(corrupt)? {
                let id = RelationId::from_bytes(r.array().ok_or_else(corrupt)?);
                let relation_type = QualifiedName::parse(&r.string().ok_or_else(corrupt)?)?;
                let open_label = match r.u8() {
                    Some(0) => None,
                    Some(1) => Some((
                        r.string().ok_or_else(corrupt)?,
                        r.string().ok_or_else(corrupt)?,
                    )),
                    _ => return Err(corrupt()),
                };
                let from = r.node().ok_or_else(corrupt)?;
                let to = r.node().ok_or_else(corrupt)?;
                let confidence = r.f32().ok_or_else(corrupt)?;
                let extractor_id = ExtractorId::from(r.u32().ok_or_else(corrupt)?);
                let mut evidence = Vec::new();
                for _ in 0..r.len().ok_or_else(corrupt)? {
                    evidence.push(MemoryId::from_be_bytes(r.array().ok_or_else(corrupt)?));
                }
                let valid_from = r.opt().ok_or_else(corrupt)?;
                let valid_to = r.opt().ok_or_else(corrupt)?;
                let relation = DerivedRelation::new(
                    id,
                    relation_type,
                    from,
                    to,
                    confidence,
                    extractor_id,
                    evidence,
                    valid_from,
                    valid_to,
                )?;
                relations.push(match open_label {
                    Some((text, definition)) => relation.with_open_label(text, definition)?,
                    None => relation,
                });
            }
            DerivationBody::Graph(DerivedGraph::new(entities, Vec::new(), relations)?)
        }
        _ => return Err(corrupt()),
    };
    if !r.is_done() {
        return Err(corrupt());
    }
    Ok((session, body))
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.bytes.len() < n {
            return None;
        }
        let (head, tail) = self.bytes.split_at(n);
        self.bytes = tail;
        Some(head)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_be_bytes(self.array()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_be_bytes(self.array()?))
    }

    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.u32()?))
    }

    fn len(&mut self) -> Option<usize> {
        Some(usize::from(u16::from_be_bytes(self.array()?)))
    }

    fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = usize::try_from(self.u32()?).ok()?;
        self.take(len)
    }

    fn string(&mut self) -> Option<String> {
        String::from_utf8(self.bytes()?.to_vec()).ok()
    }

    fn opt(&mut self) -> Option<Option<u64>> {
        match self.u8()? {
            0 => Some(None),
            1 => Some(Some(self.u64()?)),
            _ => None,
        }
    }

    fn node(&mut self) -> Option<DerivedNode> {
        match self.u8()? {
            NODE_DERIVED => Some(DerivedNode::Derived(u16::from_be_bytes(self.array()?))),
            NODE_EXISTING => Some(DerivedNode::Existing(EntityId::from_bytes(self.array()?))),
            NODE_MEMORY => Some(DerivedNode::Memory),
            _ => None,
        }
    }

    fn is_done(&self) -> bool {
        self.bytes.is_empty()
    }
}

fn require_id(bytes: [u8; 16]) -> Result<(), SpaceDerivationInvalid> {
    if bytes == [0; 16] {
        Err(SpaceDerivationInvalid::NilId)
    } else {
        Ok(())
    }
}

fn require_node(node: DerivedNode) -> Result<(), SpaceDerivationInvalid> {
    match node {
        DerivedNode::Existing(id) => require_id(id.to_bytes()),
        DerivedNode::Derived(_) | DerivedNode::Memory => Ok(()),
    }
}

fn require_text(text: &str) -> Result<(), SpaceDerivationInvalid> {
    if text.trim().is_empty() {
        return Err(SpaceDerivationInvalid::EmptyText);
    }
    if text.len() > MAX_DERIVED_TEXT_BYTES {
        return Err(SpaceDerivationInvalid::TextTooLong { len: text.len() });
    }
    Ok(())
}

fn validate_value(value: &StatementValue) -> Result<(), SpaceDerivationInvalid> {
    match value {
        StatementValue::Text(text) => require_text(text),
        StatementValue::Float(value) if !value.is_finite() => {
            Err(SpaceDerivationInvalid::NonFiniteValue)
        }
        StatementValue::Blob(bytes) if bytes.len() > MAX_DERIVED_TEXT_BYTES => {
            Err(SpaceDerivationInvalid::TooMany {
                what: "bytes in derived value",
                limit: MAX_DERIVED_TEXT_BYTES,
            })
        }
        _ => Ok(()),
    }
}

/// A confidence is finite and in [0, 1]; -0.0 is returned as 0.0, so equal
/// confidences seal to the same bytes and digest.
fn require_confidence(confidence: f32) -> Result<f32, SpaceDerivationInvalid> {
    if confidence.is_finite() && (0.0..=1.0).contains(&confidence) {
        Ok(confidence + 0.0)
    } else {
        Err(SpaceDerivationInvalid::Confidence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::entity::{
        ENTITY_ALIAS_TAGS_TABLE, ENTITY_BY_NAME_TAG_TABLE, ENTITY_BY_TYPE_TABLE,
        ENTITY_TRIGRAMS_TABLE,
    };
    use crate::tables::entity_mention::{
        InMemoryEntityKeys, ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_BY_SUBJECT_TABLE,
        ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE,
        ENTITY_MENTION_CITATIONS_TABLE,
    };
    use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
    use crate::tables::memory::{memory_scope_index_put, MemorySubject};
    use crate::tables::predicate::{PREDICATES_BY_SCOPE_TABLE, PREDICATES_TABLE};
    use crate::tables::relation::{RELATIONS_BY_SESSION_TABLE, RELATION_BY_EVIDENCE_TABLE};
    use crate::tables::relation_type::{RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE};
    use crate::tables::statement::{
        STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_BY_SUBJECT_TABLE,
        STATEMENT_CHAIN_TABLE,
    };
    use brain_core::{MemoryKind, TrustTier};
    use brain_storage::NamespaceUuid;

    const NAMESPACE: NamespaceId = NamespaceId(7);
    const SUBJECT: SubjectId = SubjectId::from_bytes([0x22; 16]);
    const AT: u64 = 1_700_000_000_000_000_000;

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([0x17; 16]),
        )
        .unwrap()
    }

    fn scope() -> RowScope {
        RowScope::new(NAMESPACE, identity().space())
    }

    fn keys() -> InMemoryEntityKeys {
        let mut keys = InMemoryEntityKeys::new([0x5A; 32]);
        keys.admit_subject(SUBJECT, [0x33; 32]);
        keys
    }

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(NAMESPACE.raw(), slot, 1)
    }

    fn seed_memory(db: &crate::MetadataDb, id: MemoryId, subject: Option<SubjectId>) {
        let txn = db.write_txn().unwrap();
        {
            let row = MemoryMetadata::new_active(
                id,
                NAMESPACE,
                identity().space(),
                SessionId(4),
                id.slot(),
                id.version(),
                subject.map(|s| MemorySubject::new(s).unwrap()),
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                AT,
            );
            txn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(&id.to_be_bytes(), row)
                .unwrap();
        }
        memory_scope_index_put(
            &txn,
            scope().namespace_id,
            scope().space_id_bytes,
            id.to_be_bytes(),
        )
        .unwrap();
        crate::extraction_queue_enqueue(&txn, id, AT).unwrap();
        txn.commit().unwrap();
    }

    fn fixture() -> (tempfile::TempDir, crate::MetadataDb, MemoryId) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let txn = db.write_txn().unwrap();
        for name in ["Person", "Organization", "Concept"] {
            crate::test_support::fixture_entity_type(&txn, NAMESPACE.raw(), name);
        }
        txn.commit().unwrap();
        let id = memory(1);
        seed_memory(&db, id, Some(SUBJECT));
        (dir, db, id)
    }

    fn qn(s: &str) -> QualifiedName {
        QualifiedName::parse(s).unwrap()
    }

    fn entity(id: u8, ty: &str, name: &str) -> DerivedEntity {
        DerivedEntity::new(
            EntityId::from_bytes([id; 16]),
            qn(ty),
            name.into(),
            Vec::new(),
            0.9,
        )
        .unwrap()
    }

    fn request(graph: DerivedGraph, digest: u8) -> SpaceDerivation {
        request_with_id(graph, 0x71, digest)
    }

    fn request_with_id(graph: DerivedGraph, request: u8, digest: u8) -> SpaceDerivation {
        SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Request {
                request_id: RequestId(uuid::Uuid::from_bytes([request; 16])),
                request_digest: [digest; 32],
            },
            Some(SUBJECT),
            SessionId(5),
            AT,
            DerivationSettlement::Graph(graph),
        )
        .unwrap()
    }

    fn abandoned(memory_id: MemoryId) -> SpaceDerivation {
        SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction { memory_id },
            Some(SUBJECT),
            SessionId(4),
            AT,
            DerivationSettlement::Abandoned {
                cause: FailureCause::RetryExhausted,
                reason: "provider stopped".into(),
            },
        )
        .unwrap()
    }

    const EMPLOYMENT: &str = "Alice Johnson works_at Acme Corporation.";

    fn employment(vocabulary: &ActiveVocabulary) -> liveness::FixtureExtraction<'_> {
        employment_in(vocabulary, EMPLOYMENT)
    }

    fn employment_in<'a>(
        vocabulary: &'a ActiveVocabulary,
        text: &'a str,
    ) -> liveness::FixtureExtraction<'a> {
        let mut input = liveness::FixtureExtraction::new(
            vocabulary,
            text,
            &[
                ("Alice Johnson", "individual"),
                ("Acme Corporation", "employer"),
            ],
        );
        input.candidate(
            AssertionKind::State,
            "works_at",
            &["Alice Johnson", "Acme Corporation"],
        );
        input
    }

    fn preference<'a>(
        vocabulary: &'a ActiveVocabulary,
        text: &'a str,
        person: &str,
        object: &str,
    ) -> liveness::FixtureExtraction<'a> {
        let mut input =
            liveness::FixtureExtraction::new(vocabulary, text, &[(person, "individual")]);
        input.candidate(AssertionKind::State, "likes", &[person, object]);
        input
    }

    fn commit(
        db: &crate::MetadataDb,
        derivation: &SpaceDerivation,
        lsn: u64,
    ) -> Result<SpaceDerivationApplied, SpaceDerivationError> {
        commit_space_derivation(
            db.statement_write_txn().unwrap(),
            derivation,
            &keys(),
            Lsn(lsn),
        )
    }

    fn len<K: redb::Key + 'static, V: redb::Value + 'static>(
        db: &crate::MetadataDb,
        table: TableDefinition<K, V>,
    ) -> u64 {
        len_open_table(db.read_txn().unwrap().open_table(table))
    }

    fn len_open_table<K: redb::Key + 'static, V: redb::Value + 'static>(
        table: Result<impl redb::ReadableTable<K, V>, redb::TableError>,
    ) -> u64 {
        match table {
            Ok(t) => t.len().unwrap(),
            Err(redb::TableError::TableDoesNotExist(_)) => 0,
            Err(e) => panic!("{e}"),
        }
    }

    fn statement_len(db: &crate::MetadataDb) -> u64 {
        len_open_table(crate::space_stats::statement_snapshot(
            &db.read_txn().unwrap(),
        ))
    }

    #[test]
    fn memories_settlement_producer_extraction_failed_or_skipped() {
        use crate::space_settlement::{initialize_settlement, read_pipeline, PipelineStageState};

        let (_dir, db, live) = fixture();
        let missing = memory(2);
        let cases = [
            (
                live,
                PipelineStageState::Failed(FailureCause::RetryExhausted),
            ),
            (missing, PipelineStageState::Skipped),
        ];
        let txn = db.write_txn().unwrap();
        initialize_settlement(&txn).unwrap();
        crate::extraction_queue_enqueue(&txn, missing, AT).unwrap();
        for (member, (id, _)) in (0u32..).zip(cases) {
            let root = WriteKey::new(1, member);
            apply_transition(
                &txn,
                Transition::new(
                    root,
                    root,
                    ProgressChange::Accept {
                        obligations: vec![memory_obligation(root, id, Stage::Extraction)],
                    },
                )
                .with_event_time(AT - 1),
            )
            .unwrap();
            txn.open_table(MEMORY_WRITES)
                .unwrap()
                .insert(id.to_be_bytes(), (root.lsn(), root.member()))
                .unwrap();
        }
        txn.commit().unwrap();

        for (member, (id, expected)) in (0u32..).zip(cases) {
            let derivation = abandoned(id);
            commit(&db, &derivation, 2 + u64::from(member)).unwrap();
            let read = db.read_txn().unwrap();
            let pipeline = read_pipeline(&read, WriteKey::new(1, member))
                .unwrap()
                .unwrap();
            let stage = pipeline.stage(Stage::Extraction).unwrap();
            assert_eq!(stage.state(), expected);
            assert_eq!(
                stage.at_unix_nanos(),
                Some(derivation.derived_at_unix_nanos())
            );
        }
    }

    #[test]
    fn an_extraction_completion_carries_its_yield_and_the_attempts_usage() {
        use crate::space_settlement::{initialize_settlement, read_events, WriteEvent};

        let (_dir, db, memory_id) = fixture();
        let vocabulary = liveness::vocabulary(&db);
        let root = WriteKey::new(1, 0);
        let txn = db.write_txn().unwrap();
        initialize_settlement(&txn).unwrap();
        apply_transition(
            &txn,
            Transition::new(
                root,
                root,
                ProgressChange::Accept {
                    obligations: vec![memory_obligation(root, memory_id, Stage::Extraction)],
                },
            )
            .with_event_time(AT - 1),
        )
        .unwrap();
        txn.open_table(MEMORY_WRITES)
            .unwrap()
            .insert(memory_id.to_be_bytes(), (root.lsn(), root.member()))
            .unwrap();
        txn.commit().unwrap();

        let usage = DerivationUsage {
            prompt_tokens: 1200,
            cached_tokens: 800,
            completion_tokens: 90,
            reasoning_tokens: 0,
        };
        let derivation = employment(&vocabulary)
            .prepare(&db, memory_id, AT)
            .with_usage(Some(usage));
        let applied = commit(&db, &derivation, 9).unwrap();
        let SpaceDerivationOutcome::Applied(receipt) = *applied.outcome() else {
            panic!("first apply writes rows");
        };
        let counts = receipt.counts();
        assert!(counts.statements > 0, "{counts:?}");

        let read = db.read_txn().unwrap();
        let (_, events) = read_events(&read, 0, 64).unwrap().into_parts();
        let extracted = events
            .iter()
            .find_map(|item| match item.event() {
                WriteEvent::Completed {
                    obligation,
                    extracted,
                    ..
                } if obligation.stage() == Stage::Extraction => Some(extracted),
                _ => None,
            })
            .expect("the extraction obligation completed");
        assert_eq!(
            extracted,
            Some(ExtractionYield {
                entities: counts.entities,
                statements: counts.statements,
                relations: counts.relations,
                dropped: counts.dropped,
                usage: Some(usage),
            })
        );
        let other_yields = events
            .iter()
            .filter(|item| {
                matches!(item.event(), WriteEvent::Completed { obligation, extracted: Some(_), .. }
                    if obligation.stage() != Stage::Extraction)
            })
            .count();
        assert_eq!(other_yields, 0, "only extraction carries a yield");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_read_row_ports() {
        use crate::db::SPACE_RECORDS_OWNER_TABLE;
        use crate::{PublishedSpaceRecords, SpaceRecordsError};

        let (_dir, db, id) = fixture();
        let missing = memory(2);
        let before_write = db.read_txn().unwrap();
        assert_eq!(WriteKey::for_memory(&before_write, id).unwrap(), None);

        let pinned = identity();
        assert!(matches!(
            PublishedSpaceRecords::require_snapshot_owner(&before_write, pinned),
            Err(SpaceRecordsError::MissingOwnerRecord)
        ));
        let next_generation = [0x28; 16];
        let mut owner = [0; 64];
        owner[..16].copy_from_slice(pinned.namespace().as_bytes());
        owner[16..32].copy_from_slice(pinned.space().0.as_bytes());
        owner[32..48].copy_from_slice(pinned.generation().as_bytes());

        let txn = db.write_txn().unwrap();
        txn.open_table(MEMORY_WRITES)
            .unwrap()
            .insert(id.to_be_bytes(), (51, 3))
            .unwrap();
        txn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        let write_root = memory_write_root(&txn, id).unwrap();
        assert_eq!(write_root, Some(WriteKey::new(51, 3)));
        txn.commit().unwrap();

        let snapshot = db.read_txn().unwrap();
        owner[32..48].copy_from_slice(&next_generation);
        let txn = db.write_txn().unwrap();
        txn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        txn.commit().unwrap();

        assert_eq!(WriteKey::for_memory(&snapshot, id).unwrap(), write_root);
        assert_eq!(WriteKey::for_memory(&snapshot, missing).unwrap(), None);
        PublishedSpaceRecords::require_snapshot_owner(&snapshot, pinned).unwrap();
        assert!(matches!(
            PublishedSpaceRecords::require_snapshot_owner(&db.read_txn().unwrap(), pinned),
            Err(SpaceRecordsError::OwnerRecordMismatch)
        ));
    }

    #[test]
    fn space_derivation_abandoned_body_rejects_unknown_cause() {
        let origin = DerivationOrigin::Extraction {
            memory_id: memory(1),
        };
        let keys = keys();
        let mut body = encode_body(
            SessionId(1),
            &DerivationBody::Abandoned {
                cause: FailureCause::PermanentProviderFailure,
                reason: "provider refused".into(),
            },
        )
        .unwrap();
        body[size_of::<u64>() + 1] = u8::MAX;
        let seal = MentionSeal::Subject(
            keys.seal_subject_payload(SUBJECT, &body_aad(identity(), origin), &body)
                .unwrap(),
        );
        let sealed = rkyv::to_bytes::<rkyv::rancor::Error>(&seal).unwrap();
        assert!(matches!(
            SpaceDerivation::open(
                identity(),
                NAMESPACE,
                origin,
                Some(SUBJECT),
                AT,
                DerivationSeal {
                    bytes: &sealed,
                    source_text: None,
                },
                &keys
            ),
            Err(SpaceDerivationError::Corruption(
                SpaceDerivationCorruption::BodyEncoding
            ))
        ));
    }

    #[test]
    fn space_derivation_record_refuses_duplicate_origins() {
        use brain_storage::wal::payload::{
            SpaceDerivationEntry, SpaceDerivationOrigin, SpaceDerivationPayload,
        };

        let (_dir, db, id) = fixture();
        let keys = keys();
        let txn = db.write_txn().unwrap();
        crate::extraction_queue_enqueue(&txn, id, AT).unwrap();
        txn.commit().unwrap();
        let derivation = abandoned(id);
        let duplicates = [abandoned(id), abandoned(id)];
        assert!(matches!(
            commit_space_derivations(
                db.statement_write_txn().unwrap(),
                &duplicates,
                &keys,
                Lsn(2)
            ),
            Err(SpaceDerivationError::Invalid(
                SpaceDerivationInvalid::DuplicateOrigin
            ))
        ));
        assert_eq!(len(&db, RECEIPTS), 0);

        let record = SpaceDerivationPayload::new(
            identity(),
            NAMESPACE,
            AT,
            vec![SpaceDerivationEntry::new(
                SpaceDerivationOrigin::Extraction { memory_id: id },
                Some(SUBJECT.to_bytes()),
                derivation.seal_wal_body(&keys).unwrap(),
            )
            .unwrap()],
        )
        .unwrap();
        let applied =
            commit_space_derivations(db.statement_write_txn().unwrap(), &record, &keys, Lsn(2))
                .unwrap();
        assert_eq!(applied.len(), 1);
        assert_eq!(len(&db, RECEIPTS), 1);
    }

    #[test]
    fn space_derivation_body_round_trips_under_the_subject_key() {
        let (_dir, db, memory_id) = fixture();
        let vocabulary = liveness::vocabulary(&db);
        let derivation = employment(&vocabulary).prepare(&db, memory_id, AT);
        let sealed = derivation.seal_body(&keys()).unwrap();
        let opened = SpaceDerivation::open(
            identity(),
            NAMESPACE,
            derivation.origin(),
            Some(SUBJECT),
            AT,
            DerivationSeal {
                bytes: &sealed,
                source_text: Some(EMPLOYMENT),
            },
            &keys(),
        )
        .unwrap();
        assert_eq!(opened, derivation);
        let body = encode_body(
            SessionId(1),
            &DerivationBody::Abandoned {
                cause: FailureCause::RetryExhausted,
                reason: "unavailable".into(),
            },
        )
        .unwrap();
        assert!(matches!(
            decode_body(&body[..body.len() - 1], None),
            Err(SpaceDerivationError::Corruption(
                SpaceDerivationCorruption::BodyEncoding
            ))
        ));

        let mut erased = keys();
        erased.destroy_subject(SUBJECT);
        assert!(matches!(
            SpaceDerivation::open(
                identity(),
                NAMESPACE,
                derivation.origin(),
                Some(SUBJECT),
                AT,
                DerivationSeal {
                    bytes: &sealed,
                    source_text: Some(EMPLOYMENT)
                },
                &erased
            ),
            Err(SpaceDerivationError::Seal(MentionKeyError::NoSubjectKey))
        ));
        let other_origin = DerivationOrigin::Extraction {
            memory_id: memory(2),
        };
        assert!(matches!(
            SpaceDerivation::open(
                identity(),
                NAMESPACE,
                other_origin,
                Some(SUBJECT),
                AT,
                DerivationSeal {
                    bytes: &sealed,
                    source_text: Some(EMPLOYMENT)
                },
                &keys()
            ),
            Err(SpaceDerivationError::Seal(_))
        ));
        assert!(SpaceDerivation::open(
            identity(),
            NAMESPACE,
            derivation.origin(),
            Some(SUBJECT),
            AT,
            DerivationSeal {
                bytes: &sealed[..sealed.len() - 3],
                source_text: Some(EMPLOYMENT)
            },
            &keys()
        )
        .is_err());
    }

    #[test]
    fn space_derivation_abandoned_body_seals_under_space_key_without_subject() {
        let derivation = SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction {
                memory_id: memory(1),
            },
            None,
            SessionId(1),
            AT,
            DerivationSettlement::Abandoned {
                cause: FailureCause::RetryExhausted,
                reason: "provider refused".into(),
            },
        )
        .unwrap();
        let sealed = derivation.seal_body(&keys()).unwrap();
        let opened = SpaceDerivation::open(
            identity(),
            NAMESPACE,
            derivation.origin(),
            None,
            AT,
            DerivationSeal {
                bytes: &sealed,
                source_text: None,
            },
            &keys(),
        )
        .unwrap();
        assert_eq!(opened, derivation);
        assert!(matches!(
            SpaceDerivation::open(
                identity(),
                NAMESPACE,
                derivation.origin(),
                Some(SUBJECT),
                AT,
                DerivationSeal {
                    bytes: &sealed,
                    source_text: None
                },
                &keys()
            ),
            Err(SpaceDerivationError::Seal(MentionKeyError::VariantMismatch))
        ));
    }

    #[test]
    fn space_derivation_constructors_refuse_invalid_records() {
        use SpaceDerivationInvalid as I;
        assert!(matches!(
            QualifiedName::parse("nocolon"),
            Err(I::QualifiedName(_))
        ));
        assert!(matches!(
            QualifiedName::parse(":x"),
            Err(I::QualifiedName(_))
        ));
        assert!(matches!(
            QualifiedName::parse("x:"),
            Err(I::QualifiedName(_))
        ));
        assert_eq!(qn("acme:works_at").namespace(), "acme");
        assert_eq!(qn("acme:works_at").name(), "works_at");
        let ty = || qn("fixture:Person");
        assert!(matches!(
            DerivedEntity::new(EntityId::from_bytes([0; 16]), ty(), "a".into(), vec![], 0.5),
            Err(I::NilId)
        ));
        assert!(matches!(
            DerivedEntity::new(EntityId::from_bytes([1; 16]), ty(), " ".into(), vec![], 0.5),
            Err(I::EmptyText)
        ));
        assert!(matches!(
            DerivedEntity::new(
                EntityId::from_bytes([1; 16]),
                ty(),
                "a".repeat(MAX_DERIVED_TEXT_BYTES + 1),
                vec![],
                0.5
            ),
            Err(I::TextTooLong { .. })
        ));
        assert!(matches!(
            DerivedEntity::new(
                EntityId::from_bytes([1; 16]),
                ty(),
                "a".into(),
                vec![],
                f32::NAN
            ),
            Err(I::Confidence)
        ));
        let statement = |kind, subject, object, at| {
            DerivedStatement::new(
                StatementId::from_bytes([9; 16]),
                kind,
                subject,
                qn("acme:p"),
                object,
                0.5,
                ExtractorId::default(),
                false,
                at,
            )
        };
        let text = || DerivedObject::Text("x".into());
        assert!(statement(StatementKind::Event, DerivedNode::Memory, text(), None).is_ok());
        assert!(matches!(
            statement(StatementKind::Fact, DerivedNode::Memory, text(), Some(1)),
            Err(I::TimeOnNonEvent)
        ));
        assert!(matches!(
            statement(
                StatementKind::Fact,
                DerivedNode::Derived(0),
                DerivedObject::Node(DerivedNode::Memory),
                None
            ),
            Err(I::MemoryObject)
        ));
        let relation = |from, evidence: Vec<MemoryId>, valid: (Option<u64>, Option<u64>)| {
            DerivedRelation::new(
                RelationId::from_bytes([7; 16]),
                qn("acme:r"),
                from,
                DerivedNode::Derived(0),
                0.5,
                ExtractorId::default(),
                evidence,
                valid.0,
                valid.1,
            )
        };
        assert!(matches!(
            relation(DerivedNode::Memory, vec![], (None, None)),
            Err(I::MemoryObject)
        ));
        assert!(matches!(
            relation(
                DerivedNode::Derived(0),
                vec![memory(1), memory(1)],
                (None, None)
            ),
            Err(I::EvidenceCount)
        ));
        assert!(matches!(
            relation(DerivedNode::Derived(0), vec![], (Some(5), Some(5))),
            Err(I::Validity)
        ));
        let out_of_range =
            statement(StatementKind::Fact, DerivedNode::Derived(2), text(), None).unwrap();
        assert!(matches!(
            DerivedGraph::new(
                vec![entity(1, "fixture:Person", "a")],
                vec![out_of_range],
                vec![]
            ),
            Err(I::NodeOutOfRange { ordinal: 2 })
        ));
        assert!(matches!(
            DerivedGraph::new(
                vec![
                    entity(1, "fixture:Person", "a"),
                    entity(1, "fixture:Person", "b")
                ],
                vec![],
                vec![]
            ),
            Err(I::DuplicateId)
        ));
        let many: Vec<_> = (0..=MAX_DERIVED_ENTITIES)
            .map(|i| {
                let mut id = [1; 16];
                id[0] = i as u8;
                DerivedEntity::new(EntityId::from_bytes(id), ty(), "a".into(), vec![], 0.5).unwrap()
            })
            .collect();
        assert!(matches!(
            DerivedGraph::new(many, vec![], vec![]),
            Err(I::TooMany {
                what: "entities",
                ..
            })
        ));

        let make = |namespace, origin, subject, at, settlement| {
            SpaceDerivation::new(
                identity(),
                namespace,
                origin,
                subject,
                SessionId(1),
                at,
                settlement,
            )
        };
        let ex = DerivationOrigin::Extraction {
            memory_id: memory(1),
        };
        let g = || {
            DerivationSettlement::Graph(reserved_relation(
                0x41,
                "brain:related_to",
                vec![memory(1)],
            ))
        };
        assert!(matches!(
            make(NamespaceId::SYSTEM, ex, Some(SUBJECT), AT, g()),
            Err(I::SystemNamespace)
        ));
        assert!(matches!(
            make(NAMESPACE, ex, Some(SUBJECT), 0, g()),
            Err(I::ZeroTime)
        ));
        assert!(matches!(
            make(
                NAMESPACE,
                DerivationOrigin::Extraction {
                    memory_id: MemoryId::from_raw(0)
                },
                Some(SUBJECT),
                AT,
                g()
            ),
            Err(I::NilMemory)
        ));
        assert!(matches!(
            make(
                NAMESPACE,
                DerivationOrigin::Extraction {
                    memory_id: MemoryId::pack(8, 1, 1)
                },
                Some(SUBJECT),
                AT,
                g()
            ),
            Err(I::ForeignEvidence(id)) if id == MemoryId::pack(8, 1, 1)
        ));
        let req = |id: [u8; 16], digest| DerivationOrigin::Request {
            request_id: RequestId(uuid::Uuid::from_bytes(id)),
            request_digest: digest,
        };
        assert!(matches!(
            make(NAMESPACE, req([0; 16], [1; 32]), Some(SUBJECT), AT, g()),
            Err(I::ZeroRequest)
        ));
        assert!(matches!(
            make(NAMESPACE, req([1; 16], [0; 32]), Some(SUBJECT), AT, g()),
            Err(I::ZeroDigest)
        ));
        assert!(matches!(
            make(NAMESPACE, ex, None, AT, g()),
            Err(I::SettlementOrigin)
        ));
        assert!(matches!(
            make(NAMESPACE, ex, Some(SubjectId::KNOWLEDGE_BASE), AT, g()),
            Err(I::SubjectRequired)
        ));
        assert!(matches!(
            make(
                NAMESPACE,
                ex,
                Some(SUBJECT),
                AT,
                DerivationSettlement::Abandoned {
                    cause: FailureCause::RetryExhausted,
                    reason: String::new()
                }
            ),
            Err(I::EmptyText)
        ));
        let memory_statement = DerivedGraph::new(
            vec![],
            vec![statement(StatementKind::Event, DerivedNode::Memory, text(), Some(1)).unwrap()],
            vec![],
        )
        .unwrap();
        assert!(matches!(
            make(
                NAMESPACE,
                ex,
                None,
                AT,
                DerivationSettlement::Graph(memory_statement.clone())
            ),
            Err(I::SettlementOrigin)
        ));
        assert!(matches!(
            make(
                NAMESPACE,
                req([1; 16], [1; 32]),
                Some(SUBJECT),
                AT,
                DerivationSettlement::Graph(memory_statement)
            ),
            Err(I::SettlementOrigin)
        ));
        let requested = |evidence| {
            DerivationSettlement::Graph(
                DerivedGraph::new(
                    vec![
                        entity(1, "fixture:Person", "a"),
                        entity(2, "fixture:Person", "b"),
                    ],
                    vec![],
                    vec![DerivedRelation::new(
                        RelationId::from_bytes([7; 16]),
                        qn("acme:r"),
                        DerivedNode::Derived(0),
                        DerivedNode::Derived(1),
                        0.5,
                        ExtractorId::default(),
                        evidence,
                        None,
                        None,
                    )
                    .unwrap()],
                )
                .unwrap(),
            )
        };
        assert!(matches!(
            make(
                NAMESPACE,
                req([1; 16], [1; 32]),
                Some(SUBJECT),
                AT,
                requested(vec![])
            ),
            Err(I::EvidenceCount)
        ));
        assert!(matches!(
            make(NAMESPACE, ex, Some(SUBJECT), AT, requested(vec![memory(1)])),
            Err(I::SettlementOrigin)
        ));
        assert!(matches!(
            make(
                NAMESPACE,
                req([1; 16], [1; 32]),
                Some(SUBJECT),
                AT,
                requested(vec![MemoryId::pack(8, 1, 1)])
            ),
            Err(I::ForeignEvidence(id)) if id == MemoryId::pack(8, 1, 1)
        ));
    }

    #[test]
    fn space_derivation_assertions_and_queue_settlement_commit_atomically() {
        let (_dir, db, memory_id) = fixture();
        let vocabulary = liveness::vocabulary(&db);
        let timestamp = "2023-11-14T22:13:20Z";
        let text = format!("{EMPLOYMENT} Alice Johnson attended a meeting at {timestamp}.");
        let mut input = employment_in(&vocabulary, &text);
        input.candidate_with_timestamp(
            AssertionKind::Event,
            "attended",
            &["Alice Johnson", "a meeting"],
            Some(timestamp),
        );
        let derivation = input.prepare(&db, memory_id, AT);
        let applied = commit(&db, &derivation, 9).unwrap();
        let SpaceDerivationOutcome::Applied(receipt) = *applied.outcome() else {
            panic!("first apply writes rows");
        };
        // The meeting fact's quote names the employer the employment fact
        // resolved, so it holds the employer as a referent: one more mention,
        // and no relation beside the declared employment edge.
        assert_eq!(
            receipt.counts(),
            DerivedCounts {
                entities: 2,
                mentions: 4,
                statements: 2,
                relations: 1,
                ..DerivedCounts::default()
            }
        );
        assert_eq!(receipt.lsn(), Lsn(9));
        assert_eq!(applied.entities().len(), 2);
        let [alice, employer] = applied.entities() else {
            panic!("the two grounded roles have entity ids");
        };
        let [relation] = applied.relations() else {
            panic!("the declared relationship has one edge");
        };
        let (alice, employer, relation) = (*alice, *employer, *relation);
        assert_eq!(applied.search_documents().len(), 2);
        assert!(applied.search_documents().iter().any(|document| matches!(
            document.path(),
            DerivedDocumentPath::Occurrence { event: Some(_) }
        ) && document.source()
            == memory_id));
        let documents = applied.into_documents();
        let [document, event_document] = documents.as_slice() else {
            panic!("each declared predicate has a statement document");
        };
        assert_eq!(document.kind, StatementKind::Relation);
        assert_eq!(document.subject_name, "Alice Johnson");
        assert_eq!(document.object_text, "Acme Corporation");
        assert_eq!(document.predicate_name, "works_at");
        assert_eq!(document.session_id, 4);
        assert_eq!(document.space, identity().space());
        assert_eq!(event_document.kind, StatementKind::Event);
        assert_eq!(event_document.object_text, "a meeting");
        assert_eq!(event_document.predicate_name, "attended");
        assert_eq!(len(&db, ENTITIES_TABLE), 2);
        assert_eq!(len(&db, ENTITY_MENTIONS_TABLE), 2);
        assert_eq!(statement_len(&db), 2);
        assert_eq!(len(&db, RELATION_METADATA_TABLE), 1);
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);

        let rtxn = db.read_txn().unwrap();
        let mentioned: HashSet<_> = crate::tables::edge::walk_outgoing(
            &rtxn,
            NodeRef::Memory(memory_id),
            Some(EdgeKindRef::Mentions),
        )
        .unwrap()
        .into_iter()
        .map(|row| row.1)
        .collect();
        assert_eq!(
            mentioned,
            HashSet::from([NodeRef::Entity(alice), NodeRef::Entity(employer)])
        );
        let fact = crate::statement::statement_get(&rtxn, document.id)
            .unwrap()
            .unwrap();
        assert_eq!(fact.subject, SubjectRef::Entity(alice));
        assert_eq!(fact.asserted_by, Some(SUBJECT));
        let event = crate::statement::statement_get(&rtxn, event_document.id)
            .unwrap()
            .unwrap();
        assert_eq!(event.subject, SubjectRef::Entity(alice));
        assert_eq!(event.asserted_by, Some(SUBJECT));
        assert_eq!(event.event_at_unix_nanos, Some(AT));
        let edge = crate::relation::ops::relation_get(&rtxn, relation)
            .unwrap()
            .unwrap();
        assert!(edge.open_label.is_none(), "the declared edge: {edge:?}");
        assert_eq!(edge.evidence, vec![memory_id]);
        assert_eq!(
            read_space_derivation_receipt(&rtxn, identity(), derivation.origin()).unwrap(),
            Some(receipt)
        );
        let assertion = SpaceAssertionTable::for_generation(identity(), NAMESPACE, &keys())
            .read(&rtxn, memory_id, Some(SUBJECT), &text)
            .unwrap()
            .unwrap();
        assert_eq!(assertion.1.assertions().len(), 2);
        assert_eq!(batch::next_lsn(&db), Some(10));
    }

    #[test]
    fn space_derivation_repeated_assertion_generation_returns_recorded_result() {
        let (_dir, db, memory_id) = fixture();
        let vocabulary = liveness::vocabulary(&db);
        let record = employment(&vocabulary).prepare(&db, memory_id, AT);
        let first = commit(&db, &record, 9).unwrap();

        let txn = db.statement_write_txn().unwrap();
        let (different, _) = liveness::FixtureExtraction::new(&vocabulary, EMPLOYMENT, &[])
            .record(&txn, memory_id, 1, AT);
        drop(txn);
        assert_ne!(record, different);
        for delivery in [&record, &different] {
            let repeat = commit(&db, delivery, 12).unwrap();
            assert_eq!(
                repeat.outcome(),
                &SpaceDerivationOutcome::ExactRepeat(*first.outcome().receipt())
            );
            assert_eq!(repeat.extraction_receipt(), first.extraction_receipt());
            assert!(repeat.entities().is_empty());
            assert!(repeat.into_documents().is_empty());
        }
        assert_eq!(len(&db, ENTITIES_TABLE), 2);
        assert_eq!(statement_len(&db), 1);
        assert_eq!(len(&db, RELATION_METADATA_TABLE), 1);
    }

    fn graph_with_confidence(confidence: f32, memory: MemoryId) -> DerivedGraph {
        DerivedGraph::new(
            vec![
                DerivedEntity::new(
                    EntityId::from_bytes([0x41; 16]),
                    qn("fixture:Person"),
                    "Alice".into(),
                    Vec::new(),
                    confidence,
                )
                .unwrap(),
                entity(0x42, "fixture:Person", "Bob"),
            ],
            Vec::new(),
            vec![DerivedRelation::new(
                RelationId::from_bytes([0x61; 16]),
                qn("brain:related_to"),
                DerivedNode::Derived(0),
                DerivedNode::Derived(1),
                confidence,
                ExtractorId::default(),
                vec![memory],
                None,
                None,
            )
            .unwrap()],
        )
        .unwrap()
    }

    #[test]
    fn space_derivation_negative_zero_confidence_repeats_zero_exactly() {
        for (first, second) in [(0.0f32, -0.0f32), (-0.0, 0.0)] {
            let (_dir, db, memory_id) = fixture();
            let applied =
                commit(&db, &request(graph_with_confidence(first, memory_id), 1), 9).unwrap();
            let repeat = commit(
                &db,
                &request(graph_with_confidence(second, memory_id), 1),
                10,
            )
            .unwrap();
            assert_eq!(
                repeat.outcome(),
                &SpaceDerivationOutcome::ExactRepeat(*applied.outcome().receipt()),
                "{first} then {second}"
            );
        }
    }

    fn deactivate(db: &crate::MetadataDb, memory: MemoryId, forgotten: bool) {
        let txn = db.write_txn().unwrap();
        {
            use crate::tables::memory::flags;
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories.get(memory.to_be_bytes()).unwrap().unwrap().value();
            row.set_flag(flags::ACTIVE, false);
            row.set_flag(flags::HARD_FORGOTTEN, forgotten);
            memories.insert(memory.to_be_bytes(), row).unwrap();
        }
        txn.commit().unwrap();
    }

    #[test]
    fn space_derivation_inactive_memory_refuses_assertions_and_settles_stale() {
        let (_dir, db, memory_id) = fixture();
        let vocabulary = liveness::vocabulary(&db);
        let record = employment(&vocabulary).prepare(&db, memory_id, AT);
        deactivate(&db, memory_id, false);
        assert!(matches!(
            commit(&db, &record, 3),
            Err(SpaceDerivationError::Assertion(
                OwnerRefusal::SourceNotActive
            ))
        ));
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 1);
        assert_eq!(len(&db, RECEIPTS), 0);
        assert_eq!(len(&db, ENTITIES_TABLE), 0);
        assert_eq!(statement_len(&db), 0);

        for (missing, lsn) in [(memory_id, 3), (memory(9), 4)] {
            let applied = commit(&db, &abandoned(missing), lsn).unwrap();
            let SpaceDerivationOutcome::Stale(receipt) = *applied.outcome() else {
                panic!("an inactive or absent source settles stale");
            };
            assert!(receipt.is_stale());
            assert_eq!(receipt.counts(), DerivedCounts::default());
        }
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);
    }

    #[test]
    fn space_derivation_abandoned_settles_queue_row_only() {
        let (_dir, db, memory_id) = fixture();
        let derivation = SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction { memory_id },
            Some(SUBJECT),
            SessionId(4),
            AT,
            DerivationSettlement::Abandoned {
                cause: FailureCause::RetryExhausted,
                reason: "permanent provider failure".into(),
            },
        )
        .unwrap();
        let applied = commit(&db, &derivation, 2).unwrap();
        assert!(
            matches!(applied.outcome(), SpaceDerivationOutcome::Applied(r) if r.counts() == DerivedCounts::default())
        );
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);
        assert_eq!(len(&db, ENTITIES_TABLE), 0);
    }

    #[test]
    fn space_derivation_tags_converge_for_spellings_that_normalise_alike() {
        let (_dir, db, first) = fixture();
        let vocabulary = liveness::vocabulary(&db);
        let mut alice = None;
        for (slot, spelling) in [
            (1, "Alice Johnson"),
            (2, "alice   JOHNSON"),
            (3, "Alice JOHNSON"),
        ] {
            let id = memory(slot);
            if id != first {
                seed_memory(&db, id, Some(SUBJECT));
            }
            let text = format!("{spelling} likes tea.");
            let (applied, _) =
                preference(&vocabulary, &text, spelling, "tea").publish(&db, id, slot + 1);
            let expected = *alice.get_or_insert(applied.entities()[0]);
            assert_eq!(applied.entities(), &[expected]);
        }
        assert_eq!(len(&db, ENTITIES_TABLE), 1);
    }

    fn alice_mention(
        db: &crate::MetadataDb,
        vocabulary: &ActiveVocabulary,
        memory_id: MemoryId,
        at: u64,
    ) -> SpaceDerivation {
        preference(
            vocabulary,
            "Alice Johnson likes tea.",
            "Alice Johnson",
            "tea",
        )
        .prepare(db, memory_id, at)
    }

    /// Per-mention aggregates of one entity: citing memories, memory→entity
    /// mention edges, and the rendered name's count and last sighting.
    fn mention_aggregates(db: &crate::MetadataDb, id: EntityId) -> (u64, usize, u32, u64) {
        let rtxn = db.read_txn().unwrap();
        let edges = crate::tables::edge::walk_incoming(
            &rtxn,
            NodeRef::Entity(id),
            Some(EdgeKindRef::Mentions),
        )
        .unwrap()
        .len();
        let name = crate::entity::ops::entity_rendered_name(&rtxn, &keys(), id)
            .unwrap()
            .unwrap();
        (
            len(db, ENTITY_MENTION_CITATIONS_TABLE),
            edges,
            name.mention_count,
            name.last_recorded_at_unix_nanos,
        )
    }

    #[test]
    fn space_derivation_mentions_accumulate_once_per_memory() {
        let (_dir, db, first) = fixture();
        let vocabulary = liveness::vocabulary(&db);
        let record = alice_mention(&db, &vocabulary, first, AT);
        let alice = commit(&db, &record, 2).unwrap().entities()[0];
        for slot in [2, 3] {
            let memory_id = memory(slot);
            seed_memory(&db, memory_id, Some(SUBJECT));
            let record = alice_mention(&db, &vocabulary, memory_id, AT + slot);
            let applied = commit(&db, &record, slot + 1).unwrap();
            assert_eq!(applied.entities(), &[alice], "memory {slot} converges");
        }
        assert_eq!(len(&db, ENTITIES_TABLE), 1);
        let (citations, edges, count, last_seen) = mention_aggregates(&db, alice);
        assert_eq!(citations, 3, "one citation per citing memory");
        assert_eq!(edges, 3, "one mention edge per citing memory");
        assert_eq!(count, 3, "the mention count is the citing memories");
        assert_eq!(
            last_seen,
            AT + 3,
            "the latest memory's sighting is the last seen"
        );
        assert_eq!(len(&db, ENTITY_MENTIONS_BY_MEMORY_TABLE), 3);
    }

    #[test]
    fn space_derivation_replay_adds_no_mention() {
        let (_dir, db, first) = fixture();
        let vocabulary = liveness::vocabulary(&db);
        let record = alice_mention(&db, &vocabulary, first, AT);
        let alice = commit(&db, &record, 2).unwrap().entities()[0];
        let second = memory(2);
        seed_memory(&db, second, Some(SUBJECT));
        let record = alice_mention(&db, &vocabulary, second, AT + 5);
        commit(&db, &record, 3).unwrap();
        let graph_rows = |db: &crate::MetadataDb| {
            let mut all = rows(db);
            all.pop().expect("the last table is the next-LSN watermark");
            all
        };
        let before = (mention_aggregates(&db, alice), graph_rows(&db));
        let replay = commit(&db, &record, 4).unwrap();
        assert!(matches!(
            replay.outcome(),
            SpaceDerivationOutcome::ExactRepeat(_)
        ));
        assert!(replay.entities().is_empty());
        assert_eq!(
            (mention_aggregates(&db, alice), graph_rows(&db)),
            before,
            "an exact repeat writes no graph row"
        );
    }

    #[test]
    fn space_derivation_stale_record_adds_no_mention() {
        let (_dir, db, first) = fixture();
        let vocabulary = liveness::vocabulary(&db);
        let record = alice_mention(&db, &vocabulary, first, AT);
        let alice = commit(&db, &record, 2).unwrap().entities()[0];
        let forgotten = memory(2);
        seed_memory(&db, forgotten, Some(SUBJECT));
        let record = alice_mention(&db, &vocabulary, forgotten, AT + 5);
        deactivate(&db, forgotten, true);

        let before = mention_aggregates(&db, alice);
        assert!(matches!(
            commit(&db, &record, 3),
            Err(SpaceDerivationError::Assertion(
                OwnerRefusal::SourceNotActive
            ))
        ));
        let settled = commit(&db, &abandoned(forgotten), 3).unwrap();
        assert!(matches!(
            settled.outcome(),
            SpaceDerivationOutcome::Stale(_)
        ));
        assert_eq!(mention_aggregates(&db, alice), before);
        assert_eq!(before.0, 1, "only the live memory cites the entity");
        assert_eq!(before.1, 1);
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);
    }

    #[test]
    fn space_derivation_request_creates_entity_and_refuses_unknown_type() {
        let (_dir, db, _memory_id) = fixture();
        let created = request(
            DerivedGraph::new(
                vec![entity(0x45, "acme:Person", "Bob Smith")],
                vec![],
                vec![],
            )
            .unwrap(),
            1,
        );
        let applied = commit(&db, &created, 2).unwrap();
        assert_eq!(applied.entities(), &[EntityId::from_bytes([0x45; 16])]);
        assert_eq!(len(&db, ENTITY_MENTIONS_TABLE), 1);
        assert_eq!(
            len(&db, EXTRACTION_QUEUE_TABLE),
            1,
            "a request settles no queue row"
        );
        let rtxn = db.read_txn().unwrap();
        let receipt = read_space_derivation_receipt(&rtxn, identity(), created.origin())
            .unwrap()
            .unwrap();
        assert_eq!(receipt.origin(), created.origin());
        drop(rtxn);

        let unknown = SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Request {
                request_id: RequestId(uuid::Uuid::from_bytes([0x72; 16])),
                request_digest: [2; 32],
            },
            Some(SUBJECT),
            SessionId(5),
            AT,
            DerivationSettlement::Graph(
                DerivedGraph::new(
                    vec![entity(0x46, "acme:Spaceship", "Rocinante")],
                    vec![],
                    vec![],
                )
                .unwrap(),
            ),
        )
        .unwrap();
        assert!(matches!(
            commit(&db, &unknown, 3),
            Err(SpaceDerivationError::Invalid(
                SpaceDerivationInvalid::UnknownEntityType(_)
            ))
        ));
        let extracted = SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction {
                memory_id: memory(1),
            },
            Some(SUBJECT),
            SessionId(4),
            AT,
            DerivationSettlement::Graph(
                DerivedGraph::new(
                    vec![entity(0x47, "acme:Spaceship", "Rocinante")],
                    vec![],
                    vec![],
                )
                .unwrap(),
            ),
        );
        assert!(matches!(
            extracted,
            Err(SpaceDerivationInvalid::SettlementOrigin)
        ));
        assert_eq!(len(&db, ENTITY_MENTIONS_TABLE), 1);
    }

    fn reserved_relation(id: u8, relation_type: &str, evidence: Vec<MemoryId>) -> DerivedGraph {
        DerivedGraph::new(
            vec![
                entity(id, "fixture:Person", "Alice"),
                entity(id + 1, "fixture:Person", "Bob"),
            ],
            vec![],
            vec![DerivedRelation::new(
                RelationId::from_bytes([id + 2; 16]),
                qn(relation_type),
                DerivedNode::Derived(0),
                DerivedNode::Derived(1),
                0.6,
                ExtractorId::default(),
                evidence,
                None,
                None,
            )
            .unwrap()],
        )
        .unwrap()
    }

    fn relation_type_of(db: &crate::MetadataDb, id: RelationId) -> RelationTypeId {
        let rtxn = db.read_txn().unwrap();
        let row = rtxn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(&id.to_bytes())
            .unwrap()
            .unwrap()
            .value();
        RelationTypeId::from(row.relation_type_id)
    }

    #[test]
    fn space_derivation_request_refuses_an_undeclared_reserved_relation_type() {
        let (_dir, db, memory_id) = fixture();
        let types_before = len(&db, RELATION_TYPES_TABLE);
        let undeclared = request(
            reserved_relation(0x81, "brain:does_not_exist", vec![memory_id]),
            1,
        );
        assert!(matches!(
            commit(&db, &undeclared, 2),
            Err(SpaceDerivationError::Invalid(
                SpaceDerivationInvalid::UnknownRelationType(name)
            )) if name == "brain:does_not_exist"
        ));
        assert_eq!(len(&db, RELATION_TYPES_TABLE), types_before);
        assert_eq!(len(&db, RELATION_METADATA_TABLE), 0);
        assert_eq!(len(&db, ENTITIES_TABLE), 0);
        assert_eq!(len(&db, RECEIPTS), 0);

        let declared = request(
            reserved_relation(0x84, "brain:related_to", vec![memory_id]),
            2,
        );
        let applied = commit(&db, &declared, 3).unwrap();
        assert_eq!(len(&db, RELATION_TYPES_TABLE), types_before);
        let wtxn = db.write_txn().unwrap();
        let system = crate::relation::types::relation_type_system_declared(&wtxn, "related_to")
            .unwrap()
            .unwrap();
        drop(wtxn);
        assert_eq!(relation_type_of(&db, applied.relations()[0]), system);
    }

    #[test]
    fn space_derivation_undeclared_relationship_projects_a_labelled_related_to_edge() {
        let (_dir, db, memory_id) = fixture();
        let vocabulary = liveness::vocabulary(&db);
        let types_before = len(&db, RELATION_TYPES_TABLE);
        let text = "Alice mentored_by Bob.";
        let mut input = liveness::FixtureExtraction::new(
            &vocabulary,
            text,
            &[("Alice", "individual"), ("Bob", "individual")],
        );
        input.candidate(AssertionKind::State, "mentored_by", &["Alice", "Bob"]);
        let (applied, rows) = input.publish(&db, memory_id, 2);
        assert_eq!(applied.entities().len(), 2);
        assert_eq!(applied.relations().len(), 1);
        assert_eq!(applied.search_documents().len(), 1);
        assert_eq!(len(&db, RELATION_TYPES_TABLE), types_before);
        let wtxn = db.write_txn().unwrap();
        let related_to = crate::relation::types::relation_type_system_declared(&wtxn, "related_to")
            .unwrap()
            .unwrap();
        drop(wtxn);
        assert_eq!(relation_type_of(&db, applied.relations()[0]), related_to);
        let label = db
            .read_txn()
            .unwrap()
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(&applied.relations()[0].to_bytes())
            .unwrap()
            .unwrap()
            .value()
            .open_label()
            .unwrap();
        assert_eq!(
            (label.text.as_str(), label.definition.as_str()),
            ("mentored_by", "fixture predicate")
        );
        let predicate = rows.assertions()[0].predicate().unwrap();
        assert_eq!(
            predicate.resolution(),
            brain_core::nodes::PredicateResolution::Open
        );
        assert_eq!(predicate.text(), Some("mentored_by"));
    }

    #[test]
    fn space_derivation_missing_evidence_commits_nothing() {
        let (_dir, db, _memory_id) = fixture();
        let missing = memory(40);
        let relation_graph = DerivedGraph::new(
            vec![
                entity(0x41, "fixture:Person", "Alice"),
                entity(0x42, "fixture:Person", "Bob"),
            ],
            vec![],
            vec![DerivedRelation::new(
                RelationId::from_bytes([0x61; 16]),
                qn("acme:knows"),
                DerivedNode::Derived(0),
                DerivedNode::Derived(1),
                0.6,
                ExtractorId::default(),
                vec![missing],
                None,
                None,
            )
            .unwrap()],
        )
        .unwrap();
        let derivation = request(relation_graph, 3);
        assert!(matches!(
            commit(&db, &derivation, 5),
            Err(SpaceDerivationError::EvidenceNotFound(id)) if id == missing
        ));
        assert_eq!(len(&db, ENTITIES_TABLE), 0);
        assert_eq!(len(&db, RELATION_METADATA_TABLE), 0);
        assert_eq!(len(&db, RECEIPTS), 0);

        let existing = request(
            DerivedGraph::new(
                vec![],
                vec![],
                vec![DerivedRelation::new(
                    RelationId::from_bytes([0x62; 16]),
                    qn("acme:knows"),
                    DerivedNode::Existing(EntityId::from_bytes([0x99; 16])),
                    DerivedNode::Existing(EntityId::from_bytes([0x98; 16])),
                    0.6,
                    ExtractorId::default(),
                    vec![memory(1)],
                    None,
                    None,
                )
                .unwrap()],
            )
            .unwrap(),
            4,
        );
        assert!(matches!(
            commit(&db, &existing, 6),
            Err(SpaceDerivationError::EntityNotFound(_))
        ));
    }

    #[test]
    fn space_derivation_zero_lsn_and_taken_id_are_refused() {
        let (_dir, db, memory_id) = fixture();
        let graph = || reserved_relation(0x41, "brain:related_to", vec![memory_id]);
        let derivation = request_with_id(graph(), 0x71, 1);
        assert!(matches!(
            commit(&db, &derivation, 0),
            Err(SpaceDerivationError::MissingLsn)
        ));
        seed_memory(&db, memory(2), Some(SUBJECT));
        commit(&db, &derivation, 2).unwrap();
        let reused = request_with_id(graph(), 0x72, 2);
        assert!(matches!(
            commit(&db, &reused, 3),
            Err(SpaceDerivationError::Corruption(
                SpaceDerivationCorruption::IdTaken
            ))
        ));
        let foreign = SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction {
                memory_id: memory(2),
            },
            Some(SubjectId::from_bytes([0x23; 16])),
            SessionId(4),
            AT,
            DerivationSettlement::Abandoned {
                cause: FailureCause::RetryExhausted,
                reason: "x".into(),
            },
        )
        .unwrap();
        assert!(matches!(
            commit(&db, &foreign, 4),
            Err(SpaceDerivationError::Assertion(OwnerRefusal::WrongScope))
        ));
    }

    fn dump<K, V>(rtxn: &ReadTransaction, table: TableDefinition<K, V>) -> Vec<String>
    where
        K: redb::Key + 'static,
        V: redb::Value + 'static,
        for<'a> K::SelfType<'a>: std::fmt::Debug,
        for<'a> V::SelfType<'a>: std::fmt::Debug,
    {
        dump_open_table(rtxn.open_table(table))
    }

    fn dump_open_table<K: redb::Key + 'static, V: redb::Value + 'static>(
        table: Result<impl redb::ReadableTable<K, V>, redb::TableError>,
    ) -> Vec<String>
    where
        for<'a> K::SelfType<'a>: std::fmt::Debug,
        for<'a> V::SelfType<'a>: std::fmt::Debug,
    {
        let table = match table {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Vec::new(),
            Err(e) => panic!("{e}"),
        };
        table
            .iter()
            .unwrap()
            .map(|entry| {
                let (k, v) = entry.unwrap();
                format!("{:?} => {:?}", k.value(), v.value())
            })
            .collect()
    }

    fn rows(db: &crate::MetadataDb) -> Vec<Vec<String>> {
        let r = db.read_txn().unwrap();
        vec![
            dump(&r, ENTITIES_TABLE),
            dump(&r, ENTITY_BY_NAME_TAG_TABLE),
            dump(&r, ENTITY_BY_TYPE_TABLE),
            dump(&r, ENTITY_ALIAS_TAGS_TABLE),
            dump(&r, ENTITY_TRIGRAMS_TABLE),
            dump(&r, ENTITY_MENTIONS_TABLE),
            dump(&r, ENTITY_MENTION_CITATIONS_TABLE),
            dump(&r, ENTITY_MENTIONS_BY_SUBJECT_TABLE),
            dump(&r, ENTITY_MENTIONS_BY_MEMORY_TABLE),
            dump(&r, ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE),
            dump_open_table(r.open_statement_rows()),
            dump(&r, STATEMENTS_BY_SUBJECT_TABLE),
            dump(&r, STATEMENTS_BY_CELL_TABLE),
            dump(&r, STATEMENTS_BY_EVIDENCE_TABLE),
            dump(&r, STATEMENT_CHAIN_TABLE),
            dump(&r, PREDICATES_TABLE),
            dump(&r, PREDICATES_BY_SCOPE_TABLE),
            dump(&r, RELATION_TYPES_TABLE),
            dump(&r, RELATION_TYPES_BY_SCOPE_TABLE),
            dump(&r, RELATION_METADATA_TABLE),
            dump(&r, RELATION_BY_EVIDENCE_TABLE),
            dump(&r, RELATIONS_BY_SESSION_TABLE),
            dump(&r, EDGES_TABLE),
            dump(&r, EDGES_REVERSE_TABLE),
            dump(&r, EXTRACTION_QUEUE_TABLE),
            dump(&r, RECEIPTS),
            dump(&r, crate::tables::next_lsn::NEXT_LSN_TABLE),
        ]
    }

    /// Sealed columns differ only by their AEAD nonce, which the row's Debug
    /// form omits; every other byte of every row must agree.
    #[test]
    fn space_derivation_apply_is_deterministic_across_copies() {
        let dir = tempfile::tempdir().unwrap();
        let first_path = dir.path().join("first.redb");
        let second_path = dir.path().join("second.redb");
        let derivation = {
            let db = crate::MetadataDb::open(&first_path).unwrap();
            seed_memory(&db, memory(1), Some(SUBJECT));
            let vocabulary = liveness::vocabulary(&db);
            employment(&vocabulary).prepare(&db, memory(1), AT)
        };
        std::fs::copy(&first_path, &second_path).unwrap();
        let first = crate::MetadataDb::open(&first_path).unwrap();
        let second = crate::MetadataDb::open(&second_path).unwrap();
        assert_eq!(rows(&first), rows(&second));
        let a = commit(&first, &derivation, 21).unwrap();
        let b = commit(&second, &derivation, 21).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.search_documents().len(), 1);
        let (left, right) = (rows(&first), rows(&second));
        assert!(left[0].len() == 2 && left[10].len() == 1 && left[19].len() == 1);
        assert_eq!(left, right);
    }

    mod hardening {
        use super::*;
        use SpaceDerivationInvalid as I;

        const MAX_TEXT: usize = MAX_DERIVED_TEXT_BYTES;
        /// `rows()` indices of the tables a settlement may change.
        const QUEUE_ROWS: usize = 24;
        const RECEIPT_ROWS: usize = 25;
        const NEXT_LSN_ROWS: usize = 26;

        fn id16(tag: u8, i: usize) -> [u8; 16] {
            let mut b = [tag; 16];
            b[1] = (i >> 8) as u8;
            b[2] = i as u8;
            b
        }

        fn entity_n(i: usize) -> DerivedEntity {
            DerivedEntity::new(
                EntityId::from_bytes(id16(1, i)),
                qn("fixture:Person"),
                format!("person {i}"),
                Vec::new(),
                0.5,
            )
            .unwrap()
        }

        fn memory_statement(id: [u8; 16], object: DerivedObject) -> DerivedStatement {
            DerivedStatement::new(
                StatementId::from_bytes(id),
                StatementKind::Fact,
                DerivedNode::Memory,
                qn("acme:p"),
                object,
                0.5,
                ExtractorId::default(),
                false,
                None,
            )
            .unwrap()
        }

        fn text(s: &str) -> DerivedObject {
            DerivedObject::Text(s.into())
        }

        fn node_statement(
            id: [u8; 16],
            subject: DerivedNode,
            object: DerivedObject,
        ) -> DerivedStatement {
            DerivedStatement::new(
                StatementId::from_bytes(id),
                StatementKind::Fact,
                subject,
                qn("acme:p"),
                object,
                0.5,
                ExtractorId::default(),
                false,
                None,
            )
            .unwrap()
        }

        fn relation_between(id: [u8; 16], from: DerivedNode, to: DerivedNode) -> DerivedRelation {
            DerivedRelation::new(
                RelationId::from_bytes(id),
                qn("acme:r"),
                from,
                to,
                0.5,
                ExtractorId::default(),
                Vec::new(),
                None,
                None,
            )
            .unwrap()
        }

        fn existing(b: u8) -> DerivedNode {
            DerivedNode::Existing(EntityId::from_bytes([b; 16]))
        }

        fn derivation(
            origin: DerivationOrigin,
            subject: Option<SubjectId>,
            session: SessionId,
            at: u64,
            settlement: DerivationSettlement,
        ) -> Result<SpaceDerivation, SpaceDerivationInvalid> {
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                origin,
                subject,
                session,
                at,
                settlement,
            )
        }

        fn seal_open(derivation: &SpaceDerivation) -> SpaceDerivation {
            let sealed = derivation.seal_body(&keys()).unwrap();
            SpaceDerivation::open(
                identity(),
                NAMESPACE,
                derivation.origin(),
                derivation.subject(),
                derivation.derived_at_unix_nanos(),
                DerivationSeal {
                    bytes: &sealed,
                    source_text: None,
                },
                &keys(),
            )
            .unwrap()
        }

        fn abandoned(memory_id: MemoryId, reason: &str) -> SpaceDerivation {
            derivation(
                DerivationOrigin::Extraction { memory_id },
                Some(SUBJECT),
                SessionId(4),
                AT,
                DerivationSettlement::Abandoned {
                    cause: FailureCause::RetryExhausted,
                    reason: reason.into(),
                },
            )
            .unwrap()
        }

        // -------------------------------------------------------------------
        // Domain invariants.
        // -------------------------------------------------------------------

        #[test]
        fn space_derivation_counts_accept_max_and_refuse_one_more() {
            let entities = |n: usize| (0..n).map(entity_n).collect::<Vec<_>>();
            let statements = |n: usize| {
                (0..n)
                    .map(|i| memory_statement(id16(2, i), text("x")))
                    .collect::<Vec<_>>()
            };
            let relations = |n: usize| {
                (0..n)
                    .map(|i| {
                        relation_between(
                            id16(3, i),
                            DerivedNode::Derived((i % 2) as u16),
                            existing(9),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let full = DerivedGraph::new(
                entities(MAX_DERIVED_ENTITIES),
                statements(MAX_DERIVED_STATEMENTS),
                relations(MAX_DERIVED_RELATIONS),
            )
            .unwrap();
            assert_eq!(full.entities().len(), MAX_DERIVED_ENTITIES);
            assert_eq!(full.statements().len(), MAX_DERIVED_STATEMENTS);
            assert_eq!(full.relations().len(), MAX_DERIVED_RELATIONS);
            let authored_relations = (0..MAX_DERIVED_RELATIONS)
                .map(|i| {
                    DerivedRelation::new(
                        RelationId::from_bytes(id16(3, i)),
                        qn("brain:related_to"),
                        DerivedNode::Derived(0),
                        existing(9),
                        0.5,
                        ExtractorId::default(),
                        vec![memory(1)],
                        None,
                        None,
                    )
                    .unwrap()
                })
                .collect();
            let authored =
                DerivedGraph::new(entities(MAX_DERIVED_ENTITIES), vec![], authored_relations)
                    .unwrap();
            let record = request(authored, 1);
            assert_eq!(seal_open(&record), record);

            assert!(matches!(
                DerivedGraph::new(entities(MAX_DERIVED_ENTITIES + 1), vec![], vec![]),
                Err(I::TooMany { what: "entities", limit }) if limit == MAX_DERIVED_ENTITIES
            ));
            assert!(matches!(
                DerivedGraph::new(vec![], statements(MAX_DERIVED_STATEMENTS + 1), vec![]),
                Err(I::TooMany { what: "statements", limit }) if limit == MAX_DERIVED_STATEMENTS
            ));
            assert!(matches!(
                DerivedGraph::new(
                    entities(2),
                    vec![],
                    relations(MAX_DERIVED_RELATIONS + 1)
                ),
                Err(I::TooMany { what: "relations", limit }) if limit == MAX_DERIVED_RELATIONS
            ));
        }

        /// Strings of exactly `MAX_DERIVED_TEXT_BYTES` and one byte over,
        /// including multi-byte characters that end on or straddle the limit.
        fn text_boundaries() -> (Vec<String>, Vec<String>) {
            let a = |n: usize| "a".repeat(n);
            let at_limit = vec![
                a(MAX_TEXT),
                format!("{}é", a(MAX_TEXT - 2)),
                format!("{}€", a(MAX_TEXT - 3)),
                format!("{}🦀", a(MAX_TEXT - 4)),
                "é".repeat(MAX_TEXT / 2),
            ];
            let over = vec![
                a(MAX_TEXT + 1),
                format!("{}é", a(MAX_TEXT - 1)),
                format!("{}€", a(MAX_TEXT - 2)),
                format!("{}€", a(MAX_TEXT - 1)),
                format!("{}🦀", a(MAX_TEXT - 3)),
            ];
            for s in &at_limit {
                assert_eq!(s.len(), MAX_TEXT);
            }
            for s in &over {
                assert!(s.len() > MAX_TEXT && s.len() <= MAX_TEXT + 3);
            }
            (at_limit, over)
        }

        #[test]
        fn space_derivation_text_limit_is_in_bytes_at_every_text_field() {
            let (at_limit, over) = text_boundaries();
            let spelling = |s: &str| {
                DerivedEntity::new(
                    EntityId::from_bytes([1; 16]),
                    qn("fixture:Person"),
                    s.into(),
                    vec![],
                    0.5,
                )
            };
            let object = |s: &str| {
                DerivedStatement::new(
                    StatementId::from_bytes([2; 16]),
                    StatementKind::Fact,
                    DerivedNode::Memory,
                    qn("acme:p"),
                    text(s),
                    0.5,
                    ExtractorId::default(),
                    false,
                    None,
                )
            };
            let reason = |s: &str| {
                derivation(
                    DerivationOrigin::Extraction {
                        memory_id: memory(1),
                    },
                    None,
                    SessionId(1),
                    AT,
                    DerivationSettlement::Abandoned {
                        cause: FailureCause::RetryExhausted,
                        reason: s.into(),
                    },
                )
            };
            for s in &at_limit {
                assert!(spelling(s).is_ok());
                assert!(object(s).is_ok());
                let record = reason(s).unwrap();
                assert_eq!(seal_open(&record), record);
            }
            for s in &over {
                let n = s.len();
                assert!(matches!(spelling(s), Err(I::TextTooLong { len }) if len == n));
                assert!(matches!(object(s), Err(I::TextTooLong { len }) if len == n));
                assert!(matches!(reason(s), Err(I::TextTooLong { len }) if len == n));
            }
            for blank in ["", " ", "\t\n", "\u{3000}"] {
                assert!(matches!(spelling(blank), Err(I::EmptyText)));
                assert!(matches!(object(blank), Err(I::EmptyText)));
            }
            for blank in ["", "  "] {
                assert!(matches!(reason(blank), Err(I::EmptyText)));
            }
        }

        #[test]
        fn space_derivation_confidence_bounds() {
            let entity = |c: f32| {
                DerivedEntity::new(
                    EntityId::from_bytes([1; 16]),
                    qn("fixture:Person"),
                    "a".into(),
                    vec![],
                    c,
                )
            };
            let statement = |c: f32| {
                DerivedStatement::new(
                    StatementId::from_bytes([2; 16]),
                    StatementKind::Fact,
                    DerivedNode::Memory,
                    qn("acme:p"),
                    text("x"),
                    c,
                    ExtractorId::default(),
                    false,
                    None,
                )
            };
            let relation = |c: f32| {
                DerivedRelation::new(
                    RelationId::from_bytes([3; 16]),
                    qn("acme:r"),
                    existing(4),
                    existing(5),
                    c,
                    ExtractorId::default(),
                    vec![],
                    None,
                    None,
                )
            };
            let just_above_one = f32::from_bits(1.0f32.to_bits() + 1);
            let smallest_negative = f32::from_bits(0x8000_0001);
            for c in [0.0, 1.0, -0.0, f32::MIN_POSITIVE, 0.5, 1.0 - f32::EPSILON] {
                assert!(entity(c).is_ok(), "{c}");
                assert!(statement(c).is_ok(), "{c}");
                assert!(relation(c).is_ok(), "{c}");
            }
            for c in [
                f32::NAN,
                -f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                just_above_one,
                smallest_negative,
                -1.0,
                f32::MAX,
            ] {
                assert!(matches!(entity(c), Err(I::Confidence)), "{c}");
                assert!(matches!(statement(c), Err(I::Confidence)), "{c}");
                assert!(matches!(relation(c), Err(I::Confidence)), "{c}");
            }

            // A negative zero is stored as 0.0, through the constructors and
            // the sealed body.
            for c in [
                entity(-0.0).unwrap().confidence,
                statement(-0.0).unwrap().confidence,
            ] {
                assert_eq!(c.to_bits(), 0.0f32.to_bits());
            }
            assert_eq!(
                relation(-0.0).unwrap().confidence.to_bits(),
                0.0f32.to_bits()
            );
            let graph = DerivedGraph::new(vec![entity(-0.0).unwrap()], vec![], vec![]).unwrap();
            let opened = seal_open(&request(graph, 1));
            let Some(graph) = opened.authored_graph() else {
                panic!("graph settlement");
            };
            assert_eq!(graph.entities()[0].confidence().to_bits(), 0.0f32.to_bits());
        }

        #[test]
        fn space_derivation_qualified_name_shapes() {
            for bad in ["", ":", "a:", ":b", "a:b:c", "a::b", "::", "nocolon"] {
                assert!(
                    matches!(QualifiedName::parse(bad), Err(I::QualifiedName(ref s)) if s == bad),
                    "{bad:?}"
                );
            }
            for (good, namespace, name) in [
                ("a:b", "a", "b"),
                ("名前:値", "名前", "値"),
                ("é:ü", "é", "ü"),
                ("🦀:crab", "🦀", "crab"),
            ] {
                let q = qn(good);
                assert_eq!(
                    (q.namespace(), q.name(), q.as_str()),
                    (namespace, name, good)
                );
            }
            let a = |n: usize| "a".repeat(n);
            let at_limit = format!("{}:é", a(MAX_TEXT - 3));
            assert_eq!(at_limit.len(), MAX_TEXT);
            assert_eq!(qn(&at_limit).name(), "é");
            let straddles = format!("{}:é", a(MAX_TEXT - 2));
            assert_eq!(straddles.len(), MAX_TEXT + 1);
            assert!(matches!(
                QualifiedName::parse(&straddles),
                Err(I::QualifiedName(ref s)) if *s == straddles
            ));
            let over = format!("{}:b", a(MAX_TEXT - 1));
            assert!(matches!(
                QualifiedName::parse(&over),
                Err(I::QualifiedName(_))
            ));
        }

        #[test]
        fn space_derivation_ids_are_distinct_across_entities_statements_and_relations() {
            let shared = [5; 16];
            let e = || {
                DerivedEntity::new(
                    EntityId::from_bytes(shared),
                    qn("fixture:Person"),
                    "a".into(),
                    vec![],
                    0.5,
                )
                .unwrap()
            };
            let s = |id| memory_statement(id, text("x"));
            let r = |id| relation_between(id, existing(8), existing(9));
            let cases: Vec<(
                Vec<DerivedEntity>,
                Vec<DerivedStatement>,
                Vec<DerivedRelation>,
            )> = vec![
                (vec![e()], vec![s(shared)], vec![]),
                (vec![], vec![s(shared)], vec![r(shared)]),
                (vec![e()], vec![], vec![r(shared)]),
                (vec![], vec![s(shared), s(shared)], vec![]),
                (vec![], vec![], vec![r(shared), r(shared)]),
                (vec![e(), e()], vec![], vec![]),
                (vec![e()], vec![s([6; 16])], vec![r(shared)]),
            ];
            for (entities, statements, relations) in cases {
                assert!(matches!(
                    DerivedGraph::new(entities, statements, relations),
                    Err(I::DuplicateId)
                ));
            }
            assert!(DerivedGraph::new(vec![e()], vec![s([6; 16])], vec![r([7; 16])]).is_ok());
        }

        #[test]
        fn space_derivation_node_ordinals_must_name_an_entity() {
            let two = || vec![entity_n(0), entity_n(1)];
            let last = DerivedNode::Derived(1);
            assert!(DerivedGraph::new(
                two(),
                vec![node_statement(
                    [2; 16],
                    last,
                    DerivedObject::Node(DerivedNode::Derived(0))
                )],
                vec![relation_between([3; 16], last, DerivedNode::Derived(0))],
            )
            .is_ok());
            for ordinal in [2u16, 3, u16::MAX] {
                let out = DerivedNode::Derived(ordinal);
                let refused = |g: Result<DerivedGraph, SpaceDerivationInvalid>| matches!(g, Err(I::NodeOutOfRange { ordinal: o }) if o == ordinal);
                assert!(refused(DerivedGraph::new(
                    two(),
                    vec![node_statement([2; 16], out, text("x"))],
                    vec![]
                )));
                assert!(refused(DerivedGraph::new(
                    two(),
                    vec![node_statement([2; 16], last, DerivedObject::Node(out))],
                    vec![]
                )));
                assert!(refused(DerivedGraph::new(
                    two(),
                    vec![],
                    vec![relation_between([3; 16], out, last)]
                )));
                assert!(refused(DerivedGraph::new(
                    two(),
                    vec![],
                    vec![relation_between([3; 16], last, out)]
                )));
            }
            assert!(matches!(
                DerivedGraph::new(
                    vec![],
                    vec![node_statement([2; 16], DerivedNode::Derived(0), text("x"))],
                    vec![]
                ),
                Err(I::NodeOutOfRange { ordinal: 0 })
            ));
            assert!(matches!(
                DerivedStatement::new(
                    StatementId::from_bytes([2; 16]),
                    StatementKind::Fact,
                    DerivedNode::Existing(EntityId::from_bytes([0; 16])),
                    qn("acme:p"),
                    text("x"),
                    0.5,
                    ExtractorId::default(),
                    false,
                    None,
                ),
                Err(I::NilId)
            ));
            assert!(matches!(
                DerivedRelation::new(
                    RelationId::from_bytes([3; 16]),
                    qn("acme:r"),
                    existing(4),
                    DerivedNode::Existing(EntityId::from_bytes([0; 16])),
                    0.5,
                    ExtractorId::default(),
                    vec![],
                    None,
                    None,
                ),
                Err(I::NilId)
            ));
        }

        #[test]
        fn space_derivation_event_time_belongs_only_to_events() {
            let statement = |kind, at| {
                DerivedStatement::new(
                    StatementId::from_bytes([2; 16]),
                    kind,
                    DerivedNode::Memory,
                    qn("acme:p"),
                    text("x"),
                    0.5,
                    ExtractorId::default(),
                    false,
                    at,
                )
            };
            assert!(statement(StatementKind::Event, None).is_ok());
            for at in [1, AT, u64::MAX] {
                assert!(statement(StatementKind::Event, Some(at)).is_ok());
            }
            for kind in [
                StatementKind::Fact,
                StatementKind::Preference,
                StatementKind::Attribute,
                StatementKind::Relation,
                StatementKind::Directive,
                StatementKind::Custom(StatementKind::FIRST_CUSTOM_BYTE),
                StatementKind::Custom(u8::MAX),
            ] {
                assert!(statement(kind, None).is_ok(), "{kind:?}");
                for at in [1, AT, u64::MAX] {
                    assert!(
                        matches!(statement(kind, Some(at)), Err(I::TimeOnNonEvent)),
                        "{kind:?}"
                    );
                }
            }
        }

        #[test]
        fn space_derivation_every_canonical_statement_kind_round_trips() {
            use crate::tables::statement::{metadata_from_statement, statement_from_metadata};

            for byte in 0..=u8::MAX {
                let kind = StatementKind::from_u8(byte);
                let event_time = (kind == StatementKind::Event).then_some(AT - 1);
                let derived = DerivedStatement::new(
                    StatementId::from_bytes([2; 16]),
                    kind,
                    DerivedNode::Memory,
                    qn("acme:p"),
                    text("x"),
                    0.5,
                    ExtractorId::default(),
                    false,
                    event_time,
                )
                .unwrap();
                let statement = Statement {
                    event_at_unix_nanos: event_time,
                    ..Statement::new_root(
                        derived.id(),
                        derived.kind(),
                        SubjectRef::Memory(memory(1)),
                        PredicateId::from(1_u32),
                        StatementObject::Value(StatementValue::Text("x".into())),
                        Polarity::Affirmed,
                        TrustTier::Observed,
                        ASSERTION_WRITER,
                        0.5,
                        brain_core::EvidenceRef::default(),
                        ExtractorId::default(),
                        AT,
                        1,
                    )
                };
                let row = metadata_from_statement(&statement, scope());
                let opened = statement_from_metadata(&row).unwrap();
                assert_eq!(opened.kind, kind);
                assert_eq!(opened.kind.as_u8(), byte);
                assert_eq!(opened.event_at_unix_nanos, event_time);
            }
        }

        /// `Custom(0..=5)` carries a built-in kind byte and would reopen as
        /// that built-in kind, so the constructor refuses it.
        #[test]
        fn space_derivation_non_canonical_custom_kind_is_refused() {
            for byte in 0..StatementKind::FIRST_CUSTOM_BYTE {
                for at in [None, Some(AT - 1)] {
                    let refused = DerivedStatement::new(
                        StatementId::from_bytes([2; 16]),
                        StatementKind::Custom(byte),
                        DerivedNode::Memory,
                        qn("acme:p"),
                        text("x"),
                        0.5,
                        ExtractorId::default(),
                        false,
                        at,
                    );
                    assert!(
                        matches!(refused, Err(I::NonCanonicalKind { byte: b }) if b == byte),
                        "Custom({byte}) with {at:?} gave {refused:?}"
                    );
                }
            }
        }

        #[test]
        fn space_derivation_requires_subject_for_authored_relations_and_matches_assertion_owner() {
            let request = DerivationOrigin::Request {
                request_id: RequestId(uuid::Uuid::from_bytes([0x73; 16])),
                request_digest: [0x73; 32],
            };
            let requested = |graph| {
                derivation(
                    request,
                    None,
                    SessionId(1),
                    AT,
                    DerivationSettlement::Graph(graph),
                )
            };
            assert!(
                requested(DerivedGraph::new(vec![entity_n(0)], vec![], vec![]).unwrap()).is_ok()
            );
            assert!(matches!(
                requested(reserved_relation(0x41, "brain:related_to", vec![memory(1)])),
                Err(I::SubjectRequired)
            ));

            let (_dir, db, memory_id) = fixture();
            let vocabulary = liveness::vocabulary(&db);
            let prepared = employment(&vocabulary).prepare(&db, memory_id, AT);
            let wrong_subject = SpaceDerivation::from_body(
                identity(),
                NAMESPACE,
                prepared.origin(),
                None,
                prepared.session(),
                AT,
                prepared.body,
            )
            .unwrap();
            assert!(matches!(
                commit(&db, &wrong_subject, 2),
                Err(SpaceDerivationError::Assertion(OwnerRefusal::WrongScope))
            ));
            assert_eq!(len(&db, ENTITIES_TABLE), 0);
            assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 1);
        }

        #[test]
        fn derived_entity_aliases_are_bounded_and_kept_once() {
            let entity = entity_n(0)
                .with_aliases(vec![
                    "Ada".into(),
                    " ada ".into(),
                    "PERSON 0".into(),
                    "Countess".into(),
                ])
                .unwrap();
            assert_eq!(entity.aliases(), ["Ada", "Countess"]);

            let at_bound: Vec<String> = (0..ENTITY_SPELLINGS_MAX)
                .map(|i| format!("alias {i}"))
                .collect();
            assert_eq!(
                entity_n(0)
                    .with_aliases(at_bound.clone())
                    .unwrap()
                    .aliases(),
                at_bound.as_slice()
            );
            let mut over = at_bound;
            over.push("one more".into());
            for aliases in [
                over,
                vec!["   ".into()],
                vec!["a".repeat(ENTITY_SPELLING_MAX_BYTES + 1)],
            ] {
                assert!(matches!(entity_n(0).with_aliases(aliases), Err(I::Aliases)));
            }
            assert!(entity_n(0)
                .with_aliases(vec!["a".repeat(ENTITY_SPELLING_MAX_BYTES)])
                .is_ok());
        }

        // -------------------------------------------------------------------
        // Apply.
        // -------------------------------------------------------------------

        #[test]
        fn space_derivation_exact_repeat_writes_nothing_but_the_lsn() {
            let (_dir, db, memory_id) = fixture();
            let vocabulary = liveness::vocabulary(&db);
            let record = employment(&vocabulary).prepare(&db, memory_id, AT);
            let first = commit(&db, &record, 9).unwrap();
            let before = rows(&db);
            for lsn in [9, 10, 30] {
                let repeat = commit(&db, &record, lsn).unwrap();
                assert_eq!(
                    repeat.outcome(),
                    &SpaceDerivationOutcome::ExactRepeat(*first.outcome().receipt())
                );
                assert_eq!(repeat.outcome().receipt().lsn(), Lsn(9));
                assert!(repeat.entities().is_empty() && repeat.relations().is_empty());
                assert!(repeat.into_documents().is_empty());
                let after = rows(&db);
                assert_eq!(before[..NEXT_LSN_ROWS], after[..NEXT_LSN_ROWS]);
            }
        }

        #[test]
        fn space_derivation_same_authored_request_with_another_body_is_conflicting() {
            let (_dir, db, memory_id) = fixture();
            let graph = || reserved_relation(0x41, "brain:related_to", vec![memory_id]);
            let request = request(graph(), 1);
            commit(&db, &request, 9).unwrap();
            let before = rows(&db);
            let record = |origin, session, at, graph| {
                derivation(
                    origin,
                    Some(SUBJECT),
                    session,
                    at,
                    DerivationSettlement::Graph(graph),
                )
                .unwrap()
            };
            let conflicting = [
                record(request.origin(), SessionId(6), AT, graph()),
                record(request.origin(), request.session(), AT + 1, graph()),
                request_with_id(graph(), 0x71, 2),
                record(
                    request.origin(),
                    request.session(),
                    AT,
                    DerivedGraph::new(vec![], vec![], vec![]).unwrap(),
                ),
            ];
            for other in &conflicting {
                assert!(matches!(
                    commit(&db, other, 11),
                    Err(SpaceDerivationError::Corruption(
                        SpaceDerivationCorruption::ConflictingRepeat
                    ))
                ));
                assert_eq!(rows(&db), before);
            }
        }

        #[test]
        fn space_derivation_forgotten_memory_is_stale_and_settles_its_queue_row() {
            let (_dir, db, memory_id) = fixture();
            deactivate(&db, memory_id, true);
            assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 1);
            let before = rows(&db);
            let record = abandoned(memory_id, "source unavailable");
            let applied = commit(&db, &record, 3).unwrap();
            let SpaceDerivationOutcome::Stale(receipt) = *applied.outcome() else {
                panic!("a forgotten memory settles stale");
            };
            assert!(receipt.is_stale());
            assert_eq!(receipt.counts(), DerivedCounts::default());
            assert!(applied.entities().is_empty());
            let after = rows(&db);
            assert_eq!(before[..QUEUE_ROWS], after[..QUEUE_ROWS]);
            assert!(after[QUEUE_ROWS].is_empty());
            assert_eq!(after[RECEIPT_ROWS].len(), 1);
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                read_space_derivation_receipt(&rtxn, identity(), record.origin()).unwrap(),
                Some(receipt)
            );
            drop(rtxn);
            assert_eq!(
                commit(&db, &record, 4).unwrap().outcome(),
                &SpaceDerivationOutcome::ExactRepeat(receipt)
            );

            let orphan = memory(30);
            let txn = db.write_txn().unwrap();
            crate::extraction_queue_enqueue(&txn, orphan, AT).unwrap();
            txn.commit().unwrap();
            assert!(matches!(
                commit(&db, &abandoned(orphan, "source unavailable"), 5).unwrap().outcome(),
                SpaceDerivationOutcome::Stale(r) if r.is_stale()
            ));
            assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);
        }

        #[test]
        fn space_derivation_abandoned_removes_only_the_queue_row() {
            let (_dir, db, memory_id) = fixture();
            let before = rows(&db);
            assert_eq!(before[QUEUE_ROWS].len(), 1);
            let record = abandoned(memory_id, "permanent provider failure");
            let applied = commit(&db, &record, 2).unwrap();
            let SpaceDerivationOutcome::Applied(receipt) = *applied.outcome() else {
                panic!("an abandoned settlement applies");
            };
            assert!(!receipt.is_stale());
            assert_eq!(receipt.counts(), DerivedCounts::default());
            let after = rows(&db);
            assert_eq!(before[..QUEUE_ROWS], after[..QUEUE_ROWS]);
            assert!(after[QUEUE_ROWS].is_empty());
            assert_eq!(after[RECEIPT_ROWS].len(), 1);
            assert_eq!(
                commit(&db, &record, 3).unwrap().outcome(),
                &SpaceDerivationOutcome::ExactRepeat(receipt)
            );
        }

        #[test]
        fn space_derivation_taken_statement_and_relation_ids_are_refused() {
            let (_dir, db, first) = fixture();
            let vocabulary = liveness::vocabulary(&db);
            let record = employment(&vocabulary).prepare(&db, first, AT);
            let applied = commit(&db, &record, 2).unwrap();
            let document = applied.into_documents().pop().unwrap();
            let second = memory(2);
            seed_memory(&db, second, Some(SUBJECT));
            let next =
                preference(&vocabulary, "Bob likes tea.", "Bob", "tea").prepare(&db, second, AT);
            let DerivationBody::Assertions(set) = &next.body else {
                panic!("prepared assertion set");
            };
            let proposed = StatementId::from_bytes(projection_id(
                set.rows.rows().next().unwrap().id(),
                "brain:assertion-statement",
            ));
            let taken = Statement {
                id: proposed,
                polarity: Polarity::Denied,
                ..crate::statement::statement_get(&db.read_txn().unwrap(), document.id)
                    .unwrap()
                    .unwrap()
            };
            let txn = db.statement_write_txn().unwrap();
            crate::statement::statement_create(&txn, scope(), SessionId(4), &taken, AT).unwrap();
            txn.commit().unwrap();
            let before = rows(&db);
            assert!(matches!(
                commit(&db, &next, 3),
                Err(SpaceDerivationError::Statement(StatementOpError::AlreadyExists(id))) if id == proposed
            ));
            assert_eq!(rows(&db), before);

            let graph = reserved_relation(0x71, "brain:related_to", vec![first]);
            let relation = graph.relations()[0].id();
            let first_request = request(graph, 1);
            commit(&db, &first_request, 4).unwrap();
            let graph = DerivedGraph::new(
                vec![],
                vec![],
                vec![DerivedRelation::new(
                    relation,
                    qn("brain:related_to"),
                    existing(0x71),
                    existing(0x72),
                    0.5,
                    ExtractorId::default(),
                    vec![first],
                    None,
                    None,
                )
                .unwrap()],
            )
            .unwrap();
            let before = rows(&db);
            assert!(matches!(
                commit(&db, &request_with_id(graph, 0x72, 2), 5),
                Err(SpaceDerivationError::Corruption(
                    SpaceDerivationCorruption::IdTaken
                ))
            ));
            assert_eq!(rows(&db), before);
        }

        #[test]
        fn space_derivation_failed_apply_commits_nothing() {
            let (_dir, db, memory_id) = fixture();
            let vocabulary = liveness::vocabulary(&db);
            let record = employment(&vocabulary).prepare(&db, memory_id, AT);
            let before = rows(&db);
            let refuse = |record: &SpaceDerivation, lsn| {
                let error = commit(&db, record, lsn).unwrap_err();
                assert_eq!(rows(&db), before, "{error}");
                error
            };

            let partial = request(
                DerivedGraph::new(
                    vec![
                        entity(0x45, "acme:Person", "Bob Smith"),
                        entity(0x46, "acme:Spaceship", "Rocinante"),
                    ],
                    vec![],
                    vec![],
                )
                .unwrap(),
                1,
            );
            assert!(matches!(
                refuse(&partial, 2),
                SpaceDerivationError::Invalid(I::UnknownEntityType(ref t)) if t == "acme:Spaceship"
            ));
            assert!(matches!(
                refuse(&record, 0),
                SpaceDerivationError::MissingLsn
            ));
            let foreign = SpaceDerivation::from_body(
                identity(),
                NAMESPACE,
                record.origin(),
                Some(SubjectId::from_bytes([0x23; 16])),
                record.session(),
                AT,
                record.body,
            )
            .unwrap();
            assert!(matches!(
                refuse(&foreign, 3),
                SpaceDerivationError::Assertion(OwnerRefusal::WrongScope)
            ));
            let absent = DerivedRelation::new(
                RelationId::from_bytes([3; 16]),
                qn("brain:related_to"),
                DerivedNode::Derived(0),
                existing(0x77),
                0.5,
                ExtractorId::default(),
                vec![memory_id],
                None,
                None,
            )
            .unwrap();
            let missing_entity = request(
                DerivedGraph::new(vec![entity_n(0)], vec![], vec![absent]).unwrap(),
                2,
            );
            assert!(matches!(
                refuse(&missing_entity, 4),
                SpaceDerivationError::EntityNotFound(id) if id == EntityId::from_bytes([0x77; 16])
            ));
            assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 1);
        }

        #[test]
        fn space_derivation_receipt_survives_reopen() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("records.redb");
            let record = SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Extraction {
                    memory_id: memory(1),
                },
                Some(SUBJECT),
                SessionId(4),
                AT,
                DerivationSettlement::Abandoned {
                    cause: FailureCause::RetryExhausted,
                    reason: "provider exhausted".into(),
                },
            )
            .unwrap();
            let (receipt, before) = {
                let db = crate::MetadataDb::open(&path).unwrap();
                seed_memory(&db, memory(1), Some(SUBJECT));
                let applied = commit(&db, &record, 9).unwrap();
                (*applied.outcome().receipt(), rows(&db))
            };
            let db = crate::MetadataDb::open(&path).unwrap();
            assert_eq!(rows(&db), before);
            let rtxn = db.read_txn().unwrap();
            let read = read_space_derivation_receipt(&rtxn, identity(), record.origin())
                .unwrap()
                .unwrap();
            assert_eq!(read, receipt);
            assert_eq!(read.lsn(), Lsn(9));
            let other_generation = SpaceIdentity::new(
                NamespaceUuid::from_bytes([1; 16]),
                SpaceId::from([8; 16]),
                uuid::Uuid::from_bytes([0x18; 16]),
            )
            .unwrap();
            assert!(matches!(
                read_space_derivation_receipt(&rtxn, other_generation, record.origin()),
                Err(SpaceDerivationError::Corruption(
                    SpaceDerivationCorruption::WrongOwner
                ))
            ));
            assert_eq!(
                read_space_derivation_receipt(
                    &rtxn,
                    identity(),
                    DerivationOrigin::Extraction {
                        memory_id: memory(2)
                    }
                )
                .unwrap(),
                None
            );
            drop(rtxn);
            assert_eq!(
                commit(&db, &record, 40).unwrap().outcome(),
                &SpaceDerivationOutcome::ExactRepeat(receipt)
            );
        }
    }

    mod asked_and_unbound;
    mod batch;
    mod batch_identity;
    mod composed_move;
    mod consolidation_time;
    mod corrections;
    mod denial_in_time;
    mod described_subjects;
    mod followup_window;
    mod kinded_identity;
    mod known_properties;
    mod liveness;
    mod memory_links;
    mod naming;
    mod one_fact_one_edge;
    mod own_account;
    mod primary_type;
    mod question_rows;
    mod shared_subjects;
    mod supersession;
}
