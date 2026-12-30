//! Exact-space publication of assertion sets and authored graph writes.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use brain_core::derivation_order::DerivationStamp;
use brain_core::derivation_timing::{commit_stage, CommitStage};
use brain_core::nodes::assertion_derivation::{
    AssertionSetRows, DerivationAttemptContext, DerivationGeneration, DerivationKey,
    DerivationReceipt, SchemaGenerationId, StageState, MAX_ANSWERED_QUESTIONS,
};
use brain_core::nodes::relation::OpenRelationLabel;
use brain_core::nodes::statement::EvidenceSpan;
use brain_core::nodes::{
    AssertionTimeBounds, AttributionAgent, Polarity as AssertionPolarity, Value,
};
#[cfg(test)]
use brain_core::{EdgeKindRef, NodeRef};
use brain_core::{
    EntityId, EntityTypeId, ExtractorId, MemoryId, NamespaceId, Relation, RelationId,
    RelationTypeId, RequestId, SessionId, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef,
};
use brain_storage::wal::payload::{
    decode_assertion_set_rows, decode_failed_derivation_receipt, encode_assertion_set_rows,
    encode_failed_derivation_receipt, AssertionSetCodecLimits, SpaceDerivationBody,
    SpaceDerivationEntry, SpaceDerivationOrigin, MAX_DERIVATION_RECORD_BYTES,
};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

#[cfg(test)]
use crate::assertion_ports::AdmissionInput;
use crate::assertion_ports::{OwnerRefusal, PreparedAssertionSet};
use crate::entity::duplicates::{FuzzyVerdict, MAX_PROPOSALS_PER_ENTITY, SCORE_SCALE};
use crate::entity::ops::{
    entity_canonical_name_inside_wtxn, entity_identity_get_inside_wtxn, entity_mention_record,
    entity_resolve_or_create, name_tag_of, normalize_name, EntityOpError, MentionWrite,
};
use crate::entity::rotation::TagSnapshot;
use crate::entity::types::declared_entity_type_lookup;
use crate::extraction::queue::{
    detection_catch_up_pending_in_txn, extraction_queue_remove, mark_detection_catch_up,
    ExtractionQueueError,
};
use crate::relation::ops::{
    relation_create_with_supersession, RelationOpError, RelationPredecessor,
};
use crate::relation::types::{
    relation_type_space_declared, relation_type_system_declared, RelationTypeOpError,
};
use crate::row_aad::push_hex;
#[cfg(test)]
use crate::schema::declared::ActiveVocabulary;
use crate::schema::predicate::PredicateOpError;
use crate::space_assertion::{self, AssertionTableError, SpaceAssertionTable};
use crate::space_edit::{EntitySpelling, ENTITY_SPELLINGS_MAX, ENTITY_SPELLING_MAX_BYTES};
use crate::space_encode_receipt::DerivationSummary;
use crate::space_entity_vectors::entity_embed_enqueue;
use crate::space_forget_cascade::{RelationWithdrawal, StatementWithdrawal};
use crate::space_history::{
    append_history, HistoryActor, HistoryChange, HistoryEvent, HistoryEvidence, HistoryStoreError,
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
    Obligation, OperationKey, OperationKind, ProgressChange, SettlementError, Stage, Transition,
    WriteKey,
};
use crate::statement::StatementOpError;
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use crate::tables::edge::EdgeOpError;
#[cfg(test)]
use crate::tables::edge::{EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::entity::{ENTITIES_TABLE, ENTITY_BY_NAME_TAG_TABLE, ENTITY_BY_TYPE_TABLE};
use crate::tables::entity_mention::{
    AttributeIntent, EntityKeys, MentionKeyError, MentionPayload, MentionSeal, NameTag, RowAad,
    SubjectDataKeys, SubjectId, TagGeneration,
};
use crate::tables::entity_type::{ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE};
use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::relation::{RelationAttribution, RELATION_METADATA_TABLE};
use crate::tables::scope::{DeclScope, RowScope, TypeScope};
use crate::tables::statement::OpenStatementRows;
use crate::StatementWriteTransaction;

use admission_graph::ValidatedCandidateGraph;
use apply_assertions::apply_prepared_assertion_set;
use assertion_projection::decode_assertion_effects;

mod admission;
mod admission_bind;
mod admission_graph;
mod apply_assertions;
mod assertion_projection;
mod batch;
mod committed;
mod conflict_keys;
mod documents;
mod edge_ends;
mod hype;
mod hype_graph;
mod known_properties;
mod lexical_publication;
mod memory_links;
mod name_fold;
mod receipts;
mod requeue;
mod restatement;
pub use batch::{commit_space_derivations, commit_space_derivations_settling, MemberCommit};
pub use brain_core::nodes::assertion_derivation::MAX_DERIVATION_CANDIDATES;
pub use committed::{CommittedObject, CommittedObjects};
pub use conflict_keys::{result_keys, MAX_RESULT_KEYS};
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
    known_entities, known_properties, known_relations, KnownPropertiesError,
    MAX_KNOWN_FOLD_CANDIDATES, MAX_KNOWN_HOLDERS, MAX_KNOWN_RANKED,
    MAX_KNOWN_RELATION_ROWS_PER_HOLDER, MAX_KNOWN_ROWS_PER_HOLDER, MAX_KNOWN_SCAN_WORDS,
    MAX_KNOWN_TURN_MENTIONS,
};
pub use lexical_publication::{
    complete_lexical_change, fail_lexical_change, memory_evidenced_statements,
    pending_lexical_change_count, pending_lexical_changes, source_derived_texts,
    track_lexical_change, LexicalChangeFailure, LexicalSubject, PendingLexicalChange,
    SourceDerivedTexts, MAX_LEXICAL_PUBLICATION_ATTEMPTS,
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
    #[error("an extracted derivation's origin must be its source revision")]
    OriginMismatch,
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
        let mut search_from = 0;
        let (start, end) = loop {
            let offset = turn[search_from..]
                .find(quote)
                .ok_or(CandidateRefusal::QuoteAbsent)?;
            let start = search_from + offset;
            let end = start + quote.len();
            if brain_core::on_grapheme_boundaries(turn, start, end) {
                break (start, end);
            }
            search_from = turn.ceil_char_boundary(start + 1);
        };
        let end = u32::try_from(end).map_err(|_| CandidateRefusal::InvalidQuote)?;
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
    DetectionCatchUp {
        attempt: DerivationAttemptContext,
        receipt: DerivationReceipt,
    },
    Abandoned {
        cause: FailureCause,
        reason: String,
    },
}

impl DerivationSettlement {
    /// The source revision an extracted settlement derives from: its origin.
    /// `None` for a settlement that names no source write.
    pub fn source_revision(&self) -> Option<u64> {
        match self {
            Self::Assertions(prepared) => Some(prepared.rows().source_revision()),
            Self::Failed { attempt, .. } | Self::DetectionCatchUp { attempt, .. } => {
                Some(attempt.source_revision())
            }
            Self::Graph(_) | Self::Abandoned { .. } => None,
        }
    }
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
    disposition: FailureDisposition,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FailureDisposition {
    Terminal,
    DetectionCatchUp,
}

impl FailedDerivation {
    /// The settlement cause the failed stage reports: a provider that refused
    /// to serve the call is a permanent provider failure, unusable output is
    /// invalid data, and a stage that ran out of time or deferred past its
    /// last attempt exhausted its retries.
    fn failure_cause(&self) -> FailureCause {
        use brain_core::nodes::assertion_derivation::{
            AdmitFailure, ComposeFailure, DetectFailure,
        };

        if let StageState::Failed(failure) = self.receipt.compose() {
            return match failure {
                ComposeFailure::Provider => FailureCause::PermanentProviderFailure,
                ComposeFailure::InvalidOutput
                | ComposeFailure::LimitExceeded
                | ComposeFailure::Declined => FailureCause::InvalidData,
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

const FAILED_RECEIPTS: TableDefinition<[u8; 16], (u64, u64, u64, &[u8])> =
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
/// generation. Every id is minted before the WAL; its stamp's record time is
/// the only clock, and its stamp's origin is its place in write order: the
/// source revision of an extraction that names one.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceDerivation {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    origin: DerivationOrigin,
    subject: Option<SubjectId>,
    session: SessionId,
    stamp: DerivationStamp,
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
        stamp: DerivationStamp,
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
                    disposition: FailureDisposition::Terminal,
                }))
            }
            DerivationSettlement::DetectionCatchUp { attempt, receipt } => {
                DerivationBody::Failed(Arc::new(FailedDerivation {
                    key: attempt.key(),
                    source_revision: attempt.source_revision(),
                    schema_generation_id: attempt.schema_generation_id(),
                    receipt,
                    disposition: FailureDisposition::DetectionCatchUp,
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
        Self::from_body(identity, namespace, origin, subject, session, stamp, body)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_body(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        subject: Option<SubjectId>,
        session: SessionId,
        stamp: DerivationStamp,
        body: DerivationBody,
    ) -> Result<Self, SpaceDerivationInvalid> {
        if namespace.is_system() {
            return Err(SpaceDerivationInvalid::SystemNamespace);
        }
        let source_revision = match &body {
            DerivationBody::Assertions(set) => Some(set.rows.source_revision()),
            DerivationBody::Failed(failed) => Some(failed.source_revision),
            DerivationBody::Abandoned { .. } | DerivationBody::Graph(_) => None,
        };
        if source_revision.is_some_and(|revision| revision != stamp.origin().lsn()) {
            return Err(SpaceDerivationInvalid::OriginMismatch);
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
                        if failed.disposition == FailureDisposition::DetectionCatchUp
                            && !matches!(failed.receipt.detect(), StageState::Failed(_))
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
            stamp,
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
            DerivationBody::Failed(ref failed)
                if failed.disposition == FailureDisposition::DetectionCatchUp =>
            {
                SpaceDerivationBody::DetectionCatchUp(seal)
            }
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
            entry.stamp(),
            body,
        )?;
        opened.check_wal_body(entry_body)?;
        Ok(opened)
    }

    fn check_wal_body(&self, wal: &SpaceDerivationBody) -> Result<(), SpaceDerivationError> {
        let matches = match (&self.body, wal) {
            (DerivationBody::Failed(failed), SpaceDerivationBody::DetectionCatchUp(_)) => {
                failed.disposition == FailureDisposition::DetectionCatchUp
            }
            (DerivationBody::Failed(failed), SpaceDerivationBody::TerminalSettlement(_)) => {
                failed.disposition == FailureDisposition::Terminal
            }
            (DerivationBody::Assertions(_), SpaceDerivationBody::AssertionSet(_))
            | (DerivationBody::Abandoned { .. }, SpaceDerivationBody::TerminalSettlement(_))
            | (DerivationBody::Graph(_), SpaceDerivationBody::AuthoredGraph(_)) => true,
            _ => false,
        };
        if !matches {
            return Err(SpaceDerivationCorruption::BodyEncoding.into());
        }
        Ok(())
    }

    /// Opens a sealed body and re-validates the record it carries.
    pub fn open(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        subject: Option<SubjectId>,
        stamp: DerivationStamp,
        sealed: DerivationSeal<'_>,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Self, SpaceDerivationError> {
        let plain = open_derivation_seal(identity, origin, subject, sealed.bytes, keys)?;
        let (session, body) = decode_body(&plain, sealed.source_text)?;
        Ok(Self::from_body(
            identity, namespace, origin, subject, session, stamp, body,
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
    /// The derivation's place in write order and its record time.
    pub fn stamp(&self) -> DerivationStamp {
        self.stamp
    }
    pub fn at_unix_nanos(&self) -> u64 {
        self.stamp.at_unix_nanos()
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

    pub fn is_detection_catch_up(&self) -> bool {
        matches!(&self.body, DerivationBody::Failed(failed)
            if failed.disposition == FailureDisposition::DetectionCatchUp)
    }

    /// Verify an assertion WAL entry whose original source has a committed withdrawal.
    pub fn verify_withdrawn_wal_entry(
        txn: &ReadTransaction,
        identity: SpaceIdentity,
        namespace: NamespaceId,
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
        let generation = txn
            .tag_generation(RowScope::new(namespace, identity.space()))
            .map_err(EntityOpError::from)?;
        let digest = keyed_digest(
            &body_preimage(identity, namespace, origin, subject, entry.stamp(), &plain),
            keys,
            generation,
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
    /// Memory subjects have no subject name; a literal subject is named by its
    /// words.
    pub fn project_text<E>(
        statement: &Statement,
        subject_name: impl FnOnce(EntityId) -> Result<Option<String>, E>,
        object_name: impl FnOnce(EntityId) -> Result<Option<String>, E>,
    ) -> Result<Option<(String, String)>, E> {
        let subject_name = match statement.subject {
            SubjectRef::Entity(id) => match subject_name(id)? {
                Some(name) => name,
                None => return Ok(None),
            },
            SubjectRef::Memory(_) => String::new(),
            SubjectRef::Literal(_) => match &statement.literal_subject {
                Some(literal) => literal.words().to_owned(),
                None => return Ok(None),
            },
            SubjectRef::Pending(_) => return Ok(None),
        };
        let object_text = match &statement.object {
            StatementObject::Entity(id) => object_name(*id)?.unwrap_or_default(),
            StatementObject::Value(value) => match value {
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
        Transition::new(
            OperationKey::wal_member(root),
            root,
            ProgressChange::Accept { obligations },
        )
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
        history.append(txn, derivation.stamp.at_unix_nanos(), lsn)?;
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
            actor: Some(HistoryActor::Extraction),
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
    let text = open_derivation_text(txn, keys, memory)?.ok_or(OwnerRefusal::SourceNotActive)?;
    let text = text.as_str();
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
    if !matches!(set.rows.receipt().detect(), StageState::Completed(_))
        && detection_catch_up_pending_in_txn(txn, memory)?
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
    let generation = txn.tag_generation(scope).map_err(EntityOpError::from)?;
    let digest = body_digest(derivation, keys, generation)?;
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
                            derivation.stamp.at_unix_nanos(),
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
                let (previous_lsn, origin, at, sealed) = prior.value();
                if Lsn(previous_lsn) == lsn {
                    let previous = SpaceDerivation::open(
                        derivation.identity,
                        derivation.namespace,
                        derivation.origin,
                        derivation.subject,
                        recorded_stamp(origin, at)?,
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
            let text =
                open_derivation_text(txn, keys, memory)?.ok_or(OwnerRefusal::SourceNotActive)?;
            let text = text.as_str();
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
            if failed.disposition == FailureDisposition::DetectionCatchUp {
                receipt.extraction_revision = Some(failed.source_revision);
                let outcome = if mark_detection_catch_up(txn, memory, lsn)? {
                    SpaceDerivationOutcome::Applied(receipt)
                } else {
                    SpaceDerivationOutcome::ExactRepeat(receipt)
                };
                return settled(outcome);
            }
            if detection_catch_up_pending_in_txn(txn, memory)? {
                return Err(OwnerRefusal::ReservationExpired.into());
            }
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
                    derivation.stamp.origin().lsn(),
                    derivation.stamp.at_unix_nanos(),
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
            if !receipt.stale && detection_catch_up_pending_in_txn(txn, memory_id)? {
                return Err(OwnerRefusal::ReservationExpired.into());
            }
            if let Some(stored) = stored_derivation_receipt(txn, derivation)? {
                if stored.body_digest == digest {
                    return settled(SpaceDerivationOutcome::ExactRepeat(stored));
                }
            }
            GraphRows::default()
        }
    };
    for entity in rows.entities.iter().chain(&rows.actors) {
        entity_embed_enqueue(txn, *entity, derivation.stamp.at_unix_nanos())?;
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
                    operation: OperationKey::new(lsn.raw(), OperationKind::GraphProgress, member),
                    at: derivation.stamp.at_unix_nanos(),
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
        CommittedObjects::new(source, derivation.stamp.at_unix_nanos(), rows.objects)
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
    operation: OperationKey,
    at: u64,
}

impl DerivationProgress {
    fn record(
        &self,
        txn: &WriteTransaction,
        step: u32,
        change: ProgressChange,
    ) -> Result<(), SpaceDerivationError> {
        apply_transition(
            txn,
            Transition::new(self.operation.step(step), self.root, change).with_event_time(self.at),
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
                self.operation.record_lsn(),
            ));
        }
        let mut running_vectors = Vec::new();
        let mut awaits_vectors = false;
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
                awaits_vectors = true;
            }
        }
        // A write none of whose statements waits for a vector (it filed none,
        // or each one it filed is embedded already or cannot be embedded)
        // still records its statement-vector stage: queued after statement
        // indexing and skipped in this transaction.
        let skipped_vectors = (!awaits_vectors)
            .then(|| memory_obligation(self.root, self.memory_id, Stage::StatementVectors));
        publications.extend(skipped_vectors);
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
        if let Some(obligation) = skipped_vectors {
            self.record(txn, 6, ProgressChange::Skip(obligation))?;
        }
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
    let (publication, origin, at, sealed) = stored.value();
    let derivation = SpaceDerivation::open(
        identity,
        scope.namespace(),
        DerivationOrigin::Extraction { memory_id },
        row.subject(),
        recorded_stamp(origin, at)?,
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

/// The stamp a stored failure receipt recorded.
fn recorded_stamp(origin: u64, at: u64) -> Result<DerivationStamp, SpaceDerivationError> {
    brain_core::derivation_order::OriginKey::new(origin)
        .and_then(|origin| DerivationStamp::new(origin, at))
        .ok_or_else(|| SpaceDerivationCorruption::BodyEncoding.into())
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
    let at = derivation.stamp.at_unix_nanos();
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
    holder_of_tag(
        txn,
        scope,
        entity_type,
        name_tag_of(
            keys,
            txn.tag_generation(scope).map_err(EntityOpError::from)?,
            entity_type,
            spelling,
        )?,
    )
}

/// What holds the identity tag `tag` of `entity_type` in `scope`.
fn holder_of_tag(
    txn: &WriteTransaction,
    scope: RowScope,
    entity_type: EntityTypeId,
    tag: NameTag,
) -> Result<TagHolder, SpaceDerivationError> {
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

/// The text `memory`'s assertion sets cite: its stored text followed by its
/// attachment descriptions; see [`brain_core::nodes::derivation_text`].
fn open_derivation_text(
    txn: &WriteTransaction,
    keys: &dyn SubjectDataKeys,
    memory: MemoryId,
) -> Result<Option<zeroize::Zeroizing<String>>, SpaceDerivationError> {
    let Some(bytes) = open_source_text(txn, keys, memory)? else {
        return Ok(None);
    };
    let text = source_str(&bytes)?;
    let row = txn
        .open_table(MEMORIES_TABLE)?
        .get(&memory.to_be_bytes())?
        .map(|row| row.value());
    let source = match row {
        Some(row) => row
            .open_source_context(Some(keys), text)
            .map_err(citation_text_error)?,
        None => None,
    };
    Ok(Some(zeroize::Zeroizing::new(
        brain_core::nodes::derivation_text(text, source.as_ref()).into_owned(),
    )))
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
        E::IdMarkLost => {
            redb::TableError::Storage(redb::StorageError::Corrupted("entity type id mark".into()))
        }
    }
}

fn entity_name(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<String>, SpaceDerivationError> {
    Ok(entity_canonical_name_inside_wtxn(txn, keys, id)?)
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

/// A digest of the whole record keyed by the space's name-tag key in tag
/// generation `generation`, so it confirms no guessed content to a reader
/// without that key.
fn body_digest(
    derivation: &SpaceDerivation,
    keys: &dyn EntityKeys,
    generation: TagGeneration,
) -> Result<[u8; 32], SpaceDerivationError> {
    keyed_digest(
        &body_preimage(
            derivation.identity,
            derivation.namespace,
            derivation.origin,
            derivation.subject,
            derivation.stamp,
            &encode_body(derivation.session, &derivation.body)?,
        ),
        keys,
        generation,
    )
}

/// The record's digest preimage: everything a receipt vouches for.
fn body_preimage(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    origin: DerivationOrigin,
    subject: Option<SubjectId>,
    stamp: DerivationStamp,
    body: &[u8],
) -> String {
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
    hasher.update(&stamp.origin().lsn().to_be_bytes());
    hasher.update(&stamp.at_unix_nanos().to_be_bytes());
    hasher.update(body);
    let mut preimage = String::from("space-derivation:");
    push_hex(&mut preimage, hasher.finalize().as_bytes());
    preimage
}

/// `preimage` keyed by the space's name-tag key in tag generation
/// `generation`.
fn keyed_digest(
    preimage: &str,
    keys: &dyn EntityKeys,
    generation: TagGeneration,
) -> Result<[u8; 32], SpaceDerivationError> {
    keys.name_tag(generation, DIGEST_TAG_TYPE, preimage)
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
const SETTLE_DETECTION_CATCH_UP: u8 = 6;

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
            out.push(match failed.disposition {
                FailureDisposition::Terminal => SETTLE_FAILED,
                FailureDisposition::DetectionCatchUp => SETTLE_DETECTION_CATCH_UP,
            });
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
        tag @ (SETTLE_FAILED | SETTLE_DETECTION_CATCH_UP) => {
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
                disposition: if tag == SETTLE_DETECTION_CATCH_UP {
                    FailureDisposition::DetectionCatchUp
                } else {
                    FailureDisposition::Terminal
                },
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
    use super::apply_assertions::{
        projection_id, standing_valid_from, tag_entity_classes, CitedPeriod, StatedEnds,
        StatedPiece, ASSERTION_WRITER,
    };
    use super::assertion_projection::ClassEffect;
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
    use brain_core::nodes::assertion_derivation::{AdmissionDisposition, ComposeReason};
    use brain_core::nodes::{AssertionKind, EntityKind};
    use brain_core::truth::Polarity;
    use brain_core::{MemoryKind, PredicateId, TrustTier};
    use brain_storage::NamespaceUuid;

    const NAMESPACE: NamespaceId = NamespaceId(7);
    const SUBJECT: SubjectId = SubjectId::from_bytes([0x22; 16]);
    const AT: u64 = 1_700_000_000_000_000_000;

    #[test]
    fn only_a_composition_the_provider_would_not_serve_fails_its_memory_as_a_provider_failure() {
        use brain_core::nodes::assertion_derivation::{ComposeFailure, DerivationGeneration};

        let failed = |compose| FailedDerivation {
            key: DerivationKey::new(memory(1), DerivationGeneration::new(1).unwrap()).unwrap(),
            source_revision: 1,
            schema_generation_id: SchemaGenerationId::from_bytes([1; 32]),
            receipt: DerivationReceipt::new(
                StageState::NotRun,
                StageState::Failed(compose),
                StageState::NotRun,
            )
            .unwrap(),
            disposition: FailureDisposition::Terminal,
        };
        assert_eq!(
            failed(ComposeFailure::Provider).failure_cause(),
            FailureCause::PermanentProviderFailure
        );
        for unusable in [
            ComposeFailure::InvalidOutput,
            ComposeFailure::LimitExceeded,
            ComposeFailure::Declined,
        ] {
            assert_eq!(failed(unusable).failure_cause(), FailureCause::InvalidData);
        }
        for unfinished in [
            ComposeFailure::Deferred,
            ComposeFailure::Deadline,
            ComposeFailure::Unavailable,
        ] {
            assert_eq!(
                failed(unfinished).failure_cause(),
                FailureCause::RetryExhausted
            );
        }
    }

    #[test]
    fn locate_accepts_partial_words_on_grapheme_boundaries() {
        let name = SourceSpan::locate("마리아는 메트포르민을 시작했다", "마리아").unwrap();
        assert_eq!(name.byte_range(), 0..9);
        assert!(SourceSpan::locate("Ana started metformin", "start").is_ok());
        assert!(SourceSpan::locate("قرأت الكتاب", "كتاب").is_ok());
    }

    #[test]
    fn locate_rejects_a_quote_ending_before_a_combining_mark() {
        assert_eq!(
            SourceSpan::locate("Jose\u{301}", "Jose"),
            Err(CandidateRefusal::QuoteAbsent)
        );
        let span = SourceSpan::locate("Jose\u{301} met Jose.", "Jose").unwrap();
        assert_eq!(span.byte_range(), 11..15);
    }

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
        {
            let settlement = DerivationSettlement::Graph(graph);
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Request {
                    request_id: RequestId(uuid::Uuid::from_bytes([request; 16])),
                    request_digest: [digest; 32],
                },
                Some(SUBJECT),
                SessionId(5),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    AT,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap()
    }

    fn abandoned(memory_id: MemoryId) -> SpaceDerivation {
        {
            let settlement = DerivationSettlement::Abandoned {
                cause: FailureCause::RetryExhausted,
                reason: "provider stopped".into(),
            };
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Extraction { memory_id },
                Some(SUBJECT),
                SessionId(4),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    AT,
                )
                .unwrap(),
                settlement,
            )
        }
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
                    OperationKey::wal_member(root),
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
            assert_eq!(stage.at_unix_nanos(), Some(derivation.at_unix_nanos()));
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
                OperationKey::wal_member(root),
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
                DerivationStamp::new(brain_core::derivation_order::OriginKey::new(1).unwrap(), AT)
                    .unwrap(),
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
            vec![SpaceDerivationEntry::new(
                SpaceDerivationOrigin::Extraction { memory_id: id },
                derivation.stamp(),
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
            derivation.stamp(),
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
                derivation.stamp(),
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
                derivation.stamp(),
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
            derivation.stamp(),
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
        let derivation = {
            let settlement = DerivationSettlement::Abandoned {
                cause: FailureCause::RetryExhausted,
                reason: "provider refused".into(),
            };
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Extraction {
                    memory_id: memory(1),
                },
                None,
                SessionId(1),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    AT,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap();
        let sealed = derivation.seal_body(&keys()).unwrap();
        let opened = SpaceDerivation::open(
            identity(),
            NAMESPACE,
            derivation.origin(),
            None,
            derivation.stamp(),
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
                derivation.stamp(),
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

        let make = |namespace, origin, subject, at, settlement: DerivationSettlement| {
            SpaceDerivation::new(
                identity(),
                namespace,
                origin,
                subject,
                SessionId(1),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    at,
                )
                .unwrap(),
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
        assert!(
            edge.open_label
                .as_ref()
                .is_some_and(|label| label.predicate.is_some() && label.source_role.is_some()),
            "the declared edge: {edge:?}"
        );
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
        let derivation = {
            let settlement = DerivationSettlement::Abandoned {
                cause: FailureCause::RetryExhausted,
                reason: "permanent provider failure".into(),
            };
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Extraction { memory_id },
                Some(SUBJECT),
                SessionId(4),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    AT,
                )
                .unwrap(),
                settlement,
            )
        }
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

        let unknown = {
            let settlement = DerivationSettlement::Graph(
                DerivedGraph::new(
                    vec![entity(0x46, "acme:Spaceship", "Rocinante")],
                    vec![],
                    vec![],
                )
                .unwrap(),
            );
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Request {
                    request_id: RequestId(uuid::Uuid::from_bytes([0x72; 16])),
                    request_digest: [2; 32],
                },
                Some(SUBJECT),
                SessionId(5),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    AT,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap();
        assert!(matches!(
            commit(&db, &unknown, 3),
            Err(SpaceDerivationError::Invalid(
                SpaceDerivationInvalid::UnknownEntityType(_)
            ))
        ));
        let extracted = {
            let settlement = DerivationSettlement::Graph(
                DerivedGraph::new(
                    vec![entity(0x47, "acme:Spaceship", "Rocinante")],
                    vec![],
                    vec![],
                )
                .unwrap(),
            );
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Extraction {
                    memory_id: memory(1),
                },
                Some(SUBJECT),
                SessionId(4),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    AT,
                )
                .unwrap(),
                settlement,
            )
        };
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
    fn an_open_assertion_relation_names_its_stored_predicate_sense_and_roles() {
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
        assert_eq!(len(&db, RELATION_TYPES_TABLE), types_before + 1);
        let wtxn = db.write_txn().unwrap();
        let related_to = crate::relation::types::relation_type_system_declared(&wtxn, "related_to")
            .unwrap()
            .unwrap();
        drop(wtxn);
        assert_ne!(relation_type_of(&db, applied.relations()[0]), related_to);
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
        assert!(label.predicate.is_some());
        assert!(label.source_role.is_some());
        assert!(label.role.is_some());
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
        let foreign = {
            let settlement = DerivationSettlement::Abandoned {
                cause: FailureCause::RetryExhausted,
                reason: "x".into(),
            };
            SpaceDerivation::new(
                identity(),
                NAMESPACE,
                DerivationOrigin::Extraction {
                    memory_id: memory(2),
                },
                Some(SubjectId::from_bytes([0x23; 16])),
                SessionId(4),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    AT,
                )
                .unwrap(),
                settlement,
            )
        }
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
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    at,
                )
                .unwrap(),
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
                derivation.stamp(),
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
                prepared.stamp(),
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
                record.stamp(),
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
            let record = {
                let settlement = DerivationSettlement::Abandoned {
                    cause: FailureCause::RetryExhausted,
                    reason: "provider exhausted".into(),
                };
                SpaceDerivation::new(
                    identity(),
                    NAMESPACE,
                    DerivationOrigin::Extraction {
                        memory_id: memory(1),
                    },
                    Some(SUBJECT),
                    SessionId(4),
                    brain_core::derivation_order::DerivationStamp::new(
                        brain_core::derivation_order::OriginKey::new(
                            settlement.source_revision().unwrap_or(1),
                        )
                        .unwrap(),
                        AT,
                    )
                    .unwrap(),
                    settlement,
                )
            }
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
    mod context_ownership;
    mod corrections;
    mod denial_in_time;
    mod derived_texts;
    mod described_subjects;
    mod description_identity;
    mod entity_support;
    mod event_occurrences;
    mod followup_window;
    mod kind_evidence;
    mod kinded_identity;
    mod known_properties;
    mod literal_subject;
    mod liveness;
    mod lossless_projection;
    mod meaning_record;
    mod memory_links;
    mod naming;
    mod occurred_time;
    mod one_fact_one_edge;
    mod open_references;
    mod own_account;
    mod primary_type;
    mod question_rows;
    mod same_as;
    mod self_relation;
    mod shared_subjects;
    mod stated_aliases;
    mod supersession;
}
