//! Generation-local derived graph: one record per memory's extraction or per
//! graph create request, applied deterministically with an idempotency receipt.
//!
//! An extraction record also carries what the planner decided against the
//! slot's snapshot, so replay re-executes it without searching again:
//!
//! - each entity's [`FuzzyVerdict`]: propose merging the tag-resolved
//!   entity with candidates, or resolve by surface alone;
//! - claim role spans and question answer spans in the source turn;
//! - [`DerivedRetraction`]s: cells whose matching current claims the memory
//!   withdraws, tombstoned as [`TombstoneReason::ExtractorRetraction`].

use crate::StatementWriteTransaction;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use brain_core::truth::{Currency, Polarity, TrustTier, WriterChannel};
use brain_core::{
    EdgeKindRef, EntityId, EntityTypeId, ExtractorId, MemoryId, NamespaceId, NodeRef, Relation,
    RelationId, RelationTypeId, RequestId, SessionId, SpaceId, Statement, StatementId,
    StatementKind, StatementObject, StatementValue, SubjectRef, TombstoneReason,
};
use brain_storage::{
    wal::{
        payload::{QuestionPublicationFailureCode, QuestionPublicationSettlementOutcome},
        Lsn,
    },
    SpaceIdentity,
};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::entity::duplicates::{
    entity_fuzzy_candidates, merge_proposal_put, FuzzyBounds, FuzzyVerdict, MergeProposal,
    MergeProposalError, ProposalPut, ProposalRule, MAX_PROPOSALS_PER_ENTITY, SCORE_SCALE,
};
use crate::entity::ops::{
    entity_get_inside_wtxn, entity_identity_get_inside_wtxn, entity_mention_record,
    entity_resolve_or_create, name_tag_of, normalize_name, require_live, EntityOpError,
    MentionWrite, MERGE_REDIRECT_MAX_HOPS,
};
use crate::entity::types::{entity_type_lookup, entity_type_lookup_rtxn};
use crate::extraction::queue::{extraction_queue_remove, ExtractionQueueError};
use crate::relation::ops::{relation_create_with_supersession, RelationOpError};
use crate::relation::types::{
    relation_type_intern_or_get, relation_type_system_declared, RelationTypeOpError,
};
use crate::row_aad::push_hex;
use crate::schema::predicate::{predicate_id_by_qname, predicate_intern_or_get, PredicateOpError};
use crate::space_edit::{EntitySpelling, ENTITY_SPELLINGS_MAX, ENTITY_SPELLING_MAX_BYTES};
use crate::space_entity_vectors::entity_embed_enqueue;
use crate::space_history::{
    append_history, HistoryChange, HistoryEvent, HistoryStatement, HistoryStoreError,
};
use crate::space_related::{set_related_membership, RelatedAnchor, RelatedIndexError};
use crate::space_schema::{space_predicate_rule, SpacePredicateRule};
use crate::space_settlement::{
    apply_transition, FailureCause, Obligation, ProgressChange, SettlementError, Stage, Transition,
    WriteKey,
};
use crate::statement::{
    pack_evidence_ids, statement_create_resolved, statement_tombstone, write_statement_rows,
    CellEnding, StatementOpError,
};
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use crate::tables::edge::{
    derived_by, link, origin as edge_origin, zero_disambiguator, EdgeData, EdgeOpError,
    EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use crate::tables::entity::{ENTITIES_TABLE, ENTITY_BY_NAME_TAG_TABLE, ENTITY_BY_TYPE_TABLE};
use crate::tables::entity_mention::{
    AttributeIntent, EntityKeys, MentionKeyError, MentionPayload, MentionSeal, RowAad,
    SubjectDataKeys, SubjectId,
};
use crate::tables::entity_type::ENTITY_TYPES_BY_SCOPE_TABLE;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::memory_artifacts::{
    ArtifactQuestion, ArtifactQuestionAnswer, ArtifactQuestionSource,
};
use crate::tables::memory_payload::{open_text_in_write, put_artifact_questions, MemoryKeying};
use crate::tables::relation::{RelationAttribution, RELATION_METADATA_TABLE};
use crate::tables::scope::{DeclScope, RowScope, TypeScope};
use crate::tables::statement::{
    cell_index_key, statement_from_metadata, OpenStatementRows, STATEMENTS_BY_CELL_TABLE,
};

mod batch;
mod requeue;
pub use batch::{
    check_space_derivations, check_space_derivations_restarting, commit_space_derivations,
    SpaceDerivationBatchCheck, MAX_DERIVATIONS_PER_RECORD,
};
pub use requeue::{
    apply_space_derivation_requeue, preview_space_derivation_requeue, BackfillPairs, BackfillVisit,
    DerivationRequeue, DerivationRequeueError, DerivationRequeueOutcome,
    BACKFILL_DRY_RUN_WORKER_ID, BACKFILL_WORKER_ID, MAX_BACKFILL_ATTEMPTS,
};

pub const MAX_DERIVED_ENTITIES: usize = 64;
pub const MAX_DERIVED_STATEMENTS: usize = 64;
pub const MAX_DERIVED_RELATIONS: usize = 64;
pub const MAX_DERIVED_TEXT_BYTES: usize = 1024;
pub const MAX_DERIVED_RETRACTIONS: usize = 16;
/// Current claims one retraction reads from its cell.
const RETRACTION_CELL_ROWS: usize = 512;

/// Evidence a request-origin relation may cite.
const MAX_REQUEST_EVIDENCE: usize = 8;
const RECEIPTS: TableDefinition<[u8; 17], &[u8]> =
    TableDefinition::new("__space_derivation_receipts");
type QuestionPublicationKey = ([u8; 16], u64);
const PENDING_QUESTION_PUBLICATIONS: TableDefinition<QuestionPublicationKey, ()> =
    TableDefinition::new("__pending_question_publications");
const QUESTION_PUBLICATION_REVISIONS: TableDefinition<[u8; 16], (u64, Option<u8>)> =
    TableDefinition::new("__question_publication_revisions");
const QUESTION_PUBLICATION_PAGE_MAX: usize = 64;
type DerivationSourceKey = (u32, [u8; 16], [u8; 16], [u8; 16]);
const DERIVED_SOURCES: TableDefinition<DerivationSourceKey, &[u8]> =
    TableDefinition::new("__space_derivation_sources");
const RELATION_SOURCE: u8 = 0;
const QUESTION_SOURCE: u8 = 1;
const CLAIM_SOURCE: u8 = 2;
const RECEIPT_TAG: [u8; 4] = *b"BDRV";
const RECEIPT_LEN: usize = 4 + 16 + 16 + 16 + 4 + 17 + 32 + 32 + 8 + 28 + 1;
const BODY_PURPOSE: &str = "brain:space-derivation";
const DIGEST_DOMAIN: &[u8] = b"brain:space-derivation-digest";
/// The entity type no declared type uses; it separates receipt digests from
/// entity name tags under the same tag key.
const DIGEST_TAG_TYPE: EntityTypeId = EntityTypeId(0);
/// A directly asserted name cites no memory, so no FORGET archives it.
const NO_CITING_MEMORY: MemoryId = MemoryId::from_raw(0);
const FALLBACK_ENTITY_TYPE: &str = "Concept";
const ORIGIN_EXTRACTION: u8 = 1;
const ORIGIN_REQUEST: u8 = 2;

#[derive(Debug, thiserror::Error)]
pub enum SpaceDerivationInvalid {
    #[error("invalid occurrence projection")]
    Occurrence,
    #[error("invalid derived question")]
    Question,
    #[error("invalid artifact question at ordinal {ordinal}")]
    ArtifactQuestion { ordinal: u32 },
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
    #[error("an Event statement requires an event time")]
    EventWithoutTime,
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
    #[error("occurrence assertion for statement {0:?} is unreadable")]
    OccurrenceStatement(StatementId),
    #[error("a derived id is already in use")]
    IdTaken,
    #[error("derived history: {0}")]
    History(#[source] HistoryStoreError),
    #[error("derived related evidence: {0}")]
    Related(#[source] RelatedIndexError),
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceDerivationError {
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

/// Bind first-person singular citations to the author of their turn.
pub fn bind_turn_speaker<'a>(quote: &'a str, speaker: Option<&'a str>) -> &'a str {
    if speaker.is_some()
        && ["i", "me", "my", "mine", "myself"]
            .iter()
            .any(|pronoun| quote.trim().eq_ignore_ascii_case(pronoun))
    {
        speaker.unwrap_or(quote)
    } else {
        quote
    }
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

    pub fn actor_name<'a>(self, turn: &'a str, speaker: Option<&'a str>) -> Option<&'a str> {
        self.actor
            .text(turn)
            .map(|quote| bind_turn_speaker(quote, speaker))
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

pub const OCCURRENCE_DOCUMENT_PREDICATE: &str = "occurrence_record";
pub const QUESTION_PREDICATE: &str = "answered_question";
pub const RELATION_DOCUMENT_PREDICATE: &str = "relationship_document";
pub const MAX_DERIVED_QUESTIONS: usize = 3;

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivedNode {
    Derived(u16),
    Existing(EntityId),
    Memory,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DerivedObject {
    Text(String),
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
        match (kind == StatementKind::Event, event_at_unix_nanos.is_some()) {
            (true, false) => return Err(SpaceDerivationInvalid::EventWithoutTime),
            (false, true) => return Err(SpaceDerivationInvalid::TimeOnNonEvent),
            _ => {}
        }
        require_node(subject)?;
        match &object {
            DerivedObject::Text(text) => require_text(text)?,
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
            answer: None,
        })
    }

    pub fn with_roles(mut self, roles: ClaimRoles) -> Self {
        self.roles = Some(roles);
        self
    }

    pub fn roles(&self) -> Option<ClaimRoles> {
        self.roles
    }

    pub fn answer_span(&self) -> Option<SourceSpan> {
        self.answer
    }

    pub fn occurrence_document(
        id: StatementId,
        assertion: &crate::OccurrenceAssertion,
        turn: &str,
        extractor: ExtractorId,
    ) -> Result<Self, SpaceDerivationInvalid> {
        let evidence = assertion
            .evidence()
            .text(turn)
            .ok_or(SpaceDerivationInvalid::Occurrence)?;
        let predicate = QualifiedName::parse("brain:occurrence_record")?;
        let mut text = assertion.questions().join(" ");
        if !text.is_empty() {
            text.push(' ');
        }
        let summary = format!("{}: {evidence}", assertion.predicate());
        let carry = MAX_DERIVED_TEXT_BYTES.saturating_sub(text.len());
        text.push_str(&summary[..summary.floor_char_boundary(summary.len().min(carry))]);
        Self::new(
            id,
            StatementKind::Fact,
            DerivedNode::Memory,
            predicate,
            DerivedObject::Text(text),
            1.0,
            extractor,
            false,
            None,
        )
    }

    fn is_occurrence_document(&self) -> bool {
        self.subject == DerivedNode::Memory
            && self.predicate.namespace() == SYSTEM_SCHEMA_NAMESPACE
            && self.predicate.name() == OCCURRENCE_DOCUMENT_PREDICATE
    }

    pub fn question(
        id: StatementId,
        question: String,
        answer: SourceSpan,
        extractor: ExtractorId,
    ) -> Result<Self, SpaceDerivationInvalid> {
        if question.len() <= 1
            || question.len() > MAX_ARTIFACT_QUESTION_BYTES
            || !question.ends_with('?')
        {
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
            DerivedObject::Text(_) => None,
        };
        std::iter::once(self.subject).chain(object)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DerivedRelation {
    id: RelationId,
    relation_type: QualifiedName,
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
            from,
            to,
            confidence,
            extractor_id,
            evidence,
            valid_from_unix_nanos,
            valid_to_unix_nanos,
        })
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

/// A claim the extraction memory withdraws: every current claim of the cell
/// `(subject, predicate)` whose object matches `object` and whose tier is not
/// above the memory's is tombstoned.
///
/// Objects match when they are equal, or when both are text and the word set
/// of one, normalized like an entity name, holds every word of the other.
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
            DerivedObject::Text(_) => None,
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
    occurrences: Vec<Vec<u8>>,
    questions: Vec<DerivedArtifactQuestion>,
}

const MAX_ARTIFACT_QUESTIONS: usize = 64;
/// Maximum question text length in UTF-8 bytes accepted by any stage.
pub const MAX_ARTIFACT_QUESTION_BYTES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DerivedQuestionSource {
    Hyde,
    Turn(StatementId),
}

#[derive(Clone, Debug, PartialEq)]
struct DerivedArtifactQuestion {
    ordinal: u32,
    source: DerivedQuestionSource,
    text: String,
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
                statements
                    .iter()
                    .filter(|s| s.answer.is_none() && !s.is_occurrence_document())
                    .count(),
                MAX_DERIVED_STATEMENTS,
            ),
            (
                "questions",
                statements.iter().filter(|s| s.answer.is_some()).count(),
                MAX_DERIVED_QUESTIONS,
            ),
            (
                "occurrence documents",
                statements
                    .iter()
                    .filter(|s| s.is_occurrence_document())
                    .count(),
                crate::MAX_OCCURRENCE_RECORDS,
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
            occurrences: Vec::new(),
            questions: Vec::new(),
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

    pub fn with_occurrences(
        mut self,
        projections: Vec<crate::OccurrenceProjection>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        if projections.len() > crate::MAX_OCCURRENCE_RECORDS {
            return Err(SpaceDerivationInvalid::TooMany {
                what: "occurrence assertions",
                limit: crate::MAX_OCCURRENCE_RECORDS,
            });
        }
        let mut ids = HashSet::new();
        for projection in projections {
            if !ids.insert(projection.assertion().local_id()) {
                return Err(SpaceDerivationInvalid::DuplicateId);
            }
            for &(_, ordinal) in projection.bindings() {
                if usize::from(ordinal) >= self.entities.len() {
                    return Err(SpaceDerivationInvalid::NodeOutOfRange { ordinal });
                }
            }
            self.occurrences.push(
                serde_json::to_vec(&projection).map_err(|_| SpaceDerivationInvalid::Occurrence)?,
            );
        }
        Ok(self)
    }

    pub fn with_questions(
        self,
        questions: Vec<ArtifactQuestion>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        let questions = questions
            .into_iter()
            .map(|question| {
                let source = match question.source {
                    ArtifactQuestionSource::Hyde => DerivedQuestionSource::Hyde,
                    ArtifactQuestionSource::Turn => DerivedQuestionSource::Turn(
                        question
                            .answer
                            .ok_or(SpaceDerivationInvalid::ArtifactQuestion {
                                ordinal: question.ordinal,
                            })?
                            .statement_id(),
                    ),
                    ArtifactQuestionSource::Templated => {
                        return Err(SpaceDerivationInvalid::ArtifactQuestion {
                            ordinal: question.ordinal,
                        });
                    }
                };
                Ok(DerivedArtifactQuestion {
                    ordinal: question.ordinal,
                    source,
                    text: question.text,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.with_derived_questions(questions)
    }

    fn with_derived_questions(
        mut self,
        mut questions: Vec<DerivedArtifactQuestion>,
    ) -> Result<Self, SpaceDerivationInvalid> {
        if questions.len() > MAX_ARTIFACT_QUESTIONS {
            return Err(SpaceDerivationInvalid::TooMany {
                what: "artifact questions",
                limit: MAX_ARTIFACT_QUESTIONS,
            });
        }
        questions.sort_unstable_by_key(|question| question.ordinal);
        for (index, question) in questions.iter().enumerate() {
            if question.text.trim().is_empty()
                || question.text.len() > MAX_ARTIFACT_QUESTION_BYTES
                || (index > 0 && questions[index - 1].ordinal == question.ordinal)
            {
                return Err(SpaceDerivationInvalid::ArtifactQuestion {
                    ordinal: question.ordinal,
                });
            }
        }
        self.questions = questions;
        Ok(self)
    }

    fn artifact_questions(
        &self,
        txn: &WriteTransaction,
        keys: &dyn EntityKeys,
        memory: MemoryId,
    ) -> Result<Vec<ArtifactQuestion>, SpaceDerivationError> {
        let text = if self
            .questions
            .iter()
            .any(|question| matches!(question.source, DerivedQuestionSource::Turn(_)))
        {
            open_text_in_write(txn, Some(keys), memory).map_err(payload_error)?
        } else {
            None
        };
        let text = text
            .as_deref()
            .map(|bytes| std::str::from_utf8(bytes))
            .transpose()
            .map_err(|_| SpaceDerivationCorruption::BodyEncoding)?;
        self.questions
            .iter()
            .map(|question| {
                let (source, answer) = match question.source {
                    DerivedQuestionSource::Hyde => (ArtifactQuestionSource::Hyde, None),
                    DerivedQuestionSource::Turn(statement_id) => (
                        ArtifactQuestionSource::Turn,
                        Some(self.artifact_question_answer(
                            question.ordinal,
                            statement_id,
                            text,
                        )?),
                    ),
                };
                Ok(ArtifactQuestion {
                    ordinal: question.ordinal,
                    source,
                    text: question.text.clone(),
                    answer,
                })
            })
            .collect()
    }

    fn artifact_question_answer(
        &self,
        ordinal: u32,
        statement_id: StatementId,
        text: Option<&str>,
    ) -> Result<ArtifactQuestionAnswer, SpaceDerivationInvalid> {
        let span = self
            .statements
            .iter()
            .find(|statement| statement.id == statement_id)
            .and_then(|statement| statement.answer)
            .filter(|span| text.and_then(|text| span.text(text)).is_some())
            .ok_or(SpaceDerivationInvalid::ArtifactQuestion { ordinal })?;
        Ok(ArtifactQuestionAnswer::new(span, statement_id))
    }

    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
            && self.statements.is_empty()
            && self.relations.is_empty()
            && self.retractions.is_empty()
            && self.occurrences.is_empty()
            && self.questions.is_empty()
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

    fn has_entity_nodes(&self) -> bool {
        !self.entities.is_empty()
            || !self.relations.is_empty()
            || !self.retractions.is_empty()
            || self
                .statements
                .iter()
                .flat_map(DerivedStatement::nodes)
                .any(|node| node != DerivedNode::Memory)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DerivationSettlement {
    Graph(DerivedGraph),
    Abandoned { cause: FailureCause, reason: String },
}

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
    settlement: DerivationSettlement,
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
        if namespace.is_system() {
            return Err(SpaceDerivationInvalid::SystemNamespace);
        }
        if derived_at_unix_nanos == 0 {
            return Err(SpaceDerivationInvalid::ZeroTime);
        }
        let extraction = match origin {
            DerivationOrigin::Extraction { memory_id } => {
                if memory_id.raw() == 0 {
                    return Err(SpaceDerivationInvalid::NilMemory);
                }
                if memory_id.namespace() != namespace {
                    return Err(SpaceDerivationInvalid::ForeignEvidence(memory_id));
                }
                true
            }
            DerivationOrigin::Request {
                request_id,
                request_digest,
            } => {
                if request_id.0.is_nil() {
                    return Err(SpaceDerivationInvalid::ZeroRequest);
                }
                if request_digest == [0; 32] {
                    return Err(SpaceDerivationInvalid::ZeroDigest);
                }
                false
            }
        };
        if subject.is_some_and(SubjectId::is_knowledge_base) {
            return Err(SpaceDerivationInvalid::SubjectRequired);
        }
        match &settlement {
            DerivationSettlement::Abandoned { reason, .. } => {
                if reason.is_empty() {
                    return Err(SpaceDerivationInvalid::EmptyReason);
                }
                require_text(reason)?;
            }
            DerivationSettlement::Graph(graph) => {
                // A requested entity without a subject is the space's own name,
                // sealed under the space payload key; every other entity node
                // belongs to the subject whose data it came from.
                if subject.is_none()
                    && graph.has_entity_nodes()
                    && (extraction || !graph.relations.is_empty())
                {
                    return Err(SpaceDerivationInvalid::SubjectRequired);
                }
                let memory_node = graph
                    .statements
                    .iter()
                    .any(|s| s.subject == DerivedNode::Memory);
                if memory_node && !extraction {
                    return Err(SpaceDerivationInvalid::MemoryNodeOutsideExtraction);
                }
                if !extraction && !graph.statements.is_empty() {
                    return Err(SpaceDerivationInvalid::EvidenceCount);
                }
                if !extraction && !graph.questions.is_empty() {
                    return Err(SpaceDerivationInvalid::ExtractionOnly { what: "questions" });
                }
                if !extraction && !graph.occurrences.is_empty() {
                    return Err(SpaceDerivationInvalid::ExtractionOnly {
                        what: "occurrences",
                    });
                }
                if !extraction && !graph.retractions.is_empty() {
                    return Err(SpaceDerivationInvalid::ExtractionOnly {
                        what: "retractions",
                    });
                }
                if !extraction
                    && graph
                        .entities
                        .iter()
                        .any(|e| e.resolution != FuzzyVerdict::None)
                {
                    return Err(SpaceDerivationInvalid::ExtractionOnly {
                        what: "entity resolutions",
                    });
                }
                for relation in &graph.relations {
                    if extraction != relation.evidence.is_empty() {
                        return Err(SpaceDerivationInvalid::EvidenceCount);
                    }
                    if let Some(foreign) = relation
                        .evidence
                        .iter()
                        .find(|m| m.namespace() != namespace)
                    {
                        return Err(SpaceDerivationInvalid::ForeignEvidence(*foreign));
                    }
                }
            }
        }
        Ok(Self {
            identity,
            namespace,
            origin,
            subject,
            session,
            derived_at_unix_nanos,
            settlement,
        })
    }

    /// Seals the body under the record subject's data key, or under the space
    /// payload key when the record names no subject.
    pub fn seal_body(&self, keys: &dyn SubjectDataKeys) -> Result<Vec<u8>, SpaceDerivationError> {
        let aad = body_aad(self.identity, self.origin);
        let plain = encode_body(self.session, &self.settlement);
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

    /// Opens a sealed body and re-validates the record it carries.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        subject: Option<SubjectId>,
        derived_at_unix_nanos: u64,
        sealed_body: &[u8],
        keys: &dyn SubjectDataKeys,
    ) -> Result<Self, SpaceDerivationError> {
        let mut buf = rkyv::util::AlignedVec::<16>::with_capacity(sealed_body.len());
        buf.extend_from_slice(sealed_body);
        let seal = rkyv::from_bytes::<MentionSeal, rkyv::rancor::Error>(&buf)
            .map_err(|_| SpaceDerivationCorruption::BodyEncoding)?;
        let aad = body_aad(identity, origin);
        let plain = match (subject, &seal) {
            (Some(subject), MentionSeal::Subject(sealed)) => {
                keys.open_subject_payload(subject, &aad, sealed)
            }
            (None, MentionSeal::Space(sealed)) => keys.open_space_payload(&aad, sealed),
            _ => Err(MentionKeyError::VariantMismatch),
        }
        .map_err(SpaceDerivationError::Seal)?;
        let (session, settlement) = decode_body(&plain)?;
        Ok(Self::new(
            identity,
            namespace,
            origin,
            subject,
            session,
            derived_at_unix_nanos,
            settlement,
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
    pub fn settlement(&self) -> &DerivationSettlement {
        &self.settlement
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

    fn settled(outcome: SpaceDerivationOutcome) -> Self {
        Self {
            outcome,
            entities: Vec::new(),
            relations: Vec::new(),
            retracted: Vec::new(),
            documents: Vec::new(),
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

#[cfg(target_os = "linux")]
pub fn admit_memory_write(
    txn: &WriteTransaction,
    memory_id: MemoryId,
    lsn: Lsn,
    member: u32,
    at_unix_nanos: u64,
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
    let obligations = [Stage::Extraction, Stage::AutoEdges, Stage::TemporalEdges]
        .map(|stage| memory_obligation(root, memory_id, stage));
    apply_transition(
        txn,
        Transition::new(
            root,
            root,
            ProgressChange::Accept {
                obligations: obligations.into(),
            },
        )
        .with_event_time(at_unix_nanos),
    )?;
    txn.open_table(MEMORY_WRITES)?
        .insert(memory_id.to_be_bytes(), (root.lsn(), root.member()))?;
    txn.open_table(WRITE_MEMORIES)?
        .insert((root.lsn(), root.member()), memory_id.to_be_bytes())?;
    Ok(())
}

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

pub fn memory_write_root(
    txn: &WriteTransaction,
    memory_id: MemoryId,
) -> Result<Option<WriteKey>, SettlementError> {
    memory_write_key(&txn.open_table(MEMORY_WRITES)?, memory_id)
}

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
    Ok(applied.pop().expect("one graph derivation was committed"))
}

/// Moves the generation's next LSN past `lsn`; it never moves back.
fn advance_next_lsn(txn: &WriteTransaction, lsn: Lsn) -> Result<(), SpaceDerivationError> {
    let mut table = txn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)?;
    let current = table.get(&())?.map_or(0, |value| value.value());
    table.insert(&(), &lsn.raw().saturating_add(1).max(current))?;
    Ok(())
}

/// Writes the derived graph, the extraction queue row removal and the receipt
/// in `txn`. A speculative check writes no history or related evidence.
/// On refusal the caller drops the transaction. Repeating a recorded origin
/// with the same content writes nothing; different content is corruption.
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

fn related_error(error: RelatedIndexError) -> SpaceDerivationError {
    match error {
        RelatedIndexError::Table(error) => error.into(),
        RelatedIndexError::Storage(error) => error.into(),
        other => SpaceDerivationCorruption::Related(other).into(),
    }
}

fn apply_space_derivation_member(
    txn: &StatementWriteTransaction,
    derivation: &SpaceDerivation,
    keys: &dyn EntityKeys,
    lsn: Lsn,
    member: Option<u32>,
) -> Result<(SpaceDerivationApplied, DerivationHistory), SpaceDerivationError> {
    if lsn.raw() == 0 {
        return Err(SpaceDerivationError::MissingLsn);
    }
    let digest = body_digest(derivation, keys)?;
    let key = derivation.origin.key();
    let stored = {
        let table = txn.open_table(RECEIPTS)?;
        let stored = table
            .get(key)?
            .map(|v| decode_receipt(v.value(), derivation.identity, key))
            .transpose()?;
        stored
    };
    if let Some(receipt) = stored {
        if receipt.namespace != derivation.namespace {
            return Err(SpaceDerivationCorruption::WrongOwner.into());
        }
        if receipt.body_digest == digest && receipt.origin == derivation.origin {
            return Ok((
                SpaceDerivationApplied::settled(SpaceDerivationOutcome::ExactRepeat(receipt)),
                DerivationHistory::default(),
            ));
        }
        return Err(SpaceDerivationCorruption::ConflictingRepeat.into());
    }

    let scope = derivation.scope();
    let mut receipt = SpaceDerivationReceipt {
        identity: derivation.identity,
        namespace: derivation.namespace,
        origin: derivation.origin,
        body_digest: digest,
        lsn,
        counts: DerivedCounts::default(),
        stale: false,
    };
    let progress = match (member, derivation.origin) {
        (Some(member), DerivationOrigin::Extraction { memory_id }) => {
            memory_write_root(txn, memory_id)
                .map_err(derivation_settlement_error)?
                .map(|root| DerivationProgress {
                    root,
                    memory_id,
                    operation: batch::graph_progress_key(lsn, member),
                    at: derivation.derived_at_unix_nanos,
                })
        }
        _ => None,
    };
    let source = match derivation.origin {
        DerivationOrigin::Extraction { memory_id } => {
            let row = active_memory(txn, scope, memory_id)?;
            let Some(row) = row else {
                extraction_queue_remove(txn, memory_id)?;
                if let Some(progress) = progress {
                    progress.record(
                        txn,
                        0,
                        ProgressChange::Skip(memory_obligation(
                            progress.root,
                            memory_id,
                            Stage::Extraction,
                        )),
                    )?;
                }
                receipt.stale = true;
                write_receipt(txn, key, receipt)?;
                return Ok((
                    SpaceDerivationApplied::settled(SpaceDerivationOutcome::Stale(receipt)),
                    DerivationHistory::default(),
                ));
            };
            if row.subject() != derivation.subject {
                return Err(SpaceDerivationCorruption::WrongOwner.into());
            }
            Some((memory_id, row))
        }
        DerivationOrigin::Request { .. } => None,
    };

    let mut has_questions = false;
    let rows = match &derivation.settlement {
        DerivationSettlement::Abandoned { .. } => GraphRows::default(),
        DerivationSettlement::Graph(graph) => {
            let source = source.as_ref().map(|(id, row)| (*id, row));
            if let Some((memory, row)) = source {
                let keying = MemoryKeying::of_row(scope, row).map_err(payload_error)?;
                let questions = graph.artifact_questions(txn, keys, memory)?;
                has_questions = !questions.is_empty();
                put_artifact_questions(txn, Some(keys), &keying, lsn, questions)
                    .map_err(payload_error)?;
                record_question_publication(txn, memory, lsn.raw(), has_questions)?;
            }
            apply_graph(
                txn,
                derivation,
                graph,
                keys,
                lsn,
                source,
                match member {
                    None => GraphApply::SpeculativeCheck,
                    Some(_) => GraphApply::Commit,
                },
            )?
        }
    };
    // Every resolved entity without a vector waits for one; a merged or
    // tombstoned entity never does.
    for entity in &rows.entities {
        entity_embed_enqueue(txn, *entity, derivation.derived_at_unix_nanos)?;
    }
    if let Some((memory_id, _)) = source {
        extraction_queue_remove(txn, memory_id)?;
    }
    if let Some(progress) = progress {
        progress.apply(txn, &derivation.settlement, &rows, has_questions)?;
    }
    receipt.counts = rows.counts;
    write_receipt(txn, key, receipt)?;
    Ok((
        SpaceDerivationApplied {
            outcome: SpaceDerivationOutcome::Applied(receipt),
            entities: rows.entities,
            relations: rows.relations,
            retracted: rows.retracted,
            documents: rows.documents,
        },
        rows.history,
    ))
}

/// The outcome of settling a committed question publication revision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuestionPublicationOutcome {
    Settled,
    StaleRevision,
    AlreadySettled,
}

fn publication_failure(outcome: QuestionPublicationSettlementOutcome) -> Option<FailureCause> {
    use QuestionPublicationFailureCode as Code;
    match outcome {
        QuestionPublicationSettlementOutcome::Published => None,
        QuestionPublicationSettlementOutcome::Failed(code) => Some(match code {
            Code::PermanentProviderFailure => FailureCause::PermanentProviderFailure,
            Code::RetryExhausted => FailureCause::RetryExhausted,
            Code::PublicationFailed => FailureCause::PublicationFailed,
            Code::InvalidData => FailureCause::InvalidData,
        }),
    }
}

fn failure_cause_code(cause: FailureCause) -> u8 {
    match cause {
        FailureCause::PermanentProviderFailure => 1,
        FailureCause::RetryExhausted => 2,
        FailureCause::PublicationFailed => 3,
        FailureCause::InvalidData => 4,
    }
}

/// Remove the publication and withdraw its exact revision's open progress.
pub fn remove_question_publication(
    txn: &WriteTransaction,
    memory: MemoryId,
) -> Result<(), SpaceDerivationError> {
    let key = memory.to_be_bytes();
    let mut revisions = txn.open_table(QUESTION_PUBLICATION_REVISIONS)?;
    if let Some(previous) = revisions.remove(key)? {
        let (revision, _) = previous.value();
        txn.open_table(PENDING_QUESTION_PUBLICATIONS)?
            .remove((key, revision))?;
        if let Some(root) = memory_write_root(txn, memory).map_err(derivation_settlement_error)? {
            crate::space_settlement::withdraw_question_vectors(
                txn,
                root,
                question_vector_obligation(memory, revision),
            )
            .map_err(derivation_settlement_error)?;
        }
    }
    Ok(())
}

fn record_question_publication(
    txn: &WriteTransaction,
    memory: MemoryId,
    revision: u64,
    has_questions: bool,
) -> Result<(), SpaceDerivationError> {
    remove_question_publication(txn, memory)?;
    let key = memory.to_be_bytes();
    txn.open_table(QUESTION_PUBLICATION_REVISIONS)?
        .insert(key, (revision, None))?;
    if has_questions {
        txn.open_table(PENDING_QUESTION_PUBLICATIONS)?
            .insert((key, revision), ())?;
    }
    Ok(())
}

impl crate::MetadataDb {
    /// Page pending publications in (memory, revision) order within this space.
    /// Pass the last returned pair as the exclusive cursor for the next page.
    pub fn pending_question_publications(
        txn: &ReadTransaction,
        after: Option<(MemoryId, u64)>,
        limit: usize,
    ) -> Result<Vec<(MemoryId, u64)>, SpaceDerivationError> {
        use std::ops::Bound::{Excluded, Unbounded};

        let table = match txn.open_table(PENDING_QUESTION_PUBLICATIONS) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let lower = after.map_or(Unbounded, |(memory, revision)| {
            Excluded((memory.to_be_bytes(), revision))
        });
        let entries = table.range((lower, Unbounded))?;
        entries
            .take(limit.min(QUESTION_PUBLICATION_PAGE_MAX))
            .map(|entry| {
                let (key, _) = entry?;
                let (memory, revision) = key.value();
                Ok((MemoryId::from_be_bytes(memory), revision))
            })
            .collect()
    }

    /// Read whether the exact committed revision still awaits publication.
    pub fn question_publication_pending(
        txn: &ReadTransaction,
        memory: MemoryId,
        revision: u64,
    ) -> Result<bool, SpaceDerivationError> {
        match txn.open_table(PENDING_QUESTION_PUBLICATIONS) {
            Ok(table) => Ok(table.get((memory.to_be_bytes(), revision))?.is_some()),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    /// Settle work only for the current revision. The caller rolls back on error.
    pub fn settle_question_publication(
        txn: &WriteTransaction,
        memory: MemoryId,
        revision: u64,
        failure: Option<FailureCause>,
    ) -> Result<QuestionPublicationOutcome, SpaceDerivationError> {
        let memory = memory.to_be_bytes();
        let mut revisions = txn.open_table(QUESTION_PUBLICATION_REVISIONS)?;
        let current = revisions.get(memory)?.map(|entry| entry.value().0);
        if current != Some(revision) {
            return Ok(QuestionPublicationOutcome::StaleRevision);
        }
        let mut pending = txn.open_table(PENDING_QUESTION_PUBLICATIONS)?;
        if pending.remove((memory, revision))?.is_none() {
            return Ok(QuestionPublicationOutcome::AlreadySettled);
        }
        if let Some(cause) = failure {
            revisions.insert(memory, (revision, Some(failure_cause_code(cause))))?;
        }
        Ok(QuestionPublicationOutcome::Settled)
    }
}

fn settle_question_publication_with_progress(
    txn: &WriteTransaction,
    memory: MemoryId,
    revision: u64,
    failure: Option<FailureCause>,
    operation: WriteKey,
    at: u64,
) -> Result<(), SpaceDerivationError> {
    if crate::MetadataDb::settle_question_publication(txn, memory, revision, failure)?
        != QuestionPublicationOutcome::Settled
    {
        return Ok(());
    }
    let Some(root) = memory_write_root(txn, memory).map_err(derivation_settlement_error)? else {
        return Ok(());
    };
    let obligation = question_vector_obligation(memory, revision);
    if !crate::space_settlement::obligation_is_open(txn, root, obligation)
        .map_err(derivation_settlement_error)?
    {
        return Ok(());
    }
    let change = match failure {
        None => ProgressChange::Complete {
            obligation,
            count: 1,
            successors: vec![],
        },
        Some(cause) => ProgressChange::Fail { obligation, cause },
    };
    let start = batch::publication_start_key(operation);
    apply_transition(
        txn,
        Transition::new(start, root, ProgressChange::Start(obligation)).with_event_time(at),
    )
    .map_err(derivation_settlement_error)?;
    apply_transition(
        txn,
        Transition::new(operation, root, change).with_event_time(at),
    )
    .map_err(derivation_settlement_error)?;
    if failure.is_some() {
        record_failed_memory_write(txn, memory, root)?;
    }
    Ok(())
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

fn question_vector_obligation(memory: MemoryId, revision: u64) -> Obligation {
    Obligation::new(Stage::QuestionVectors, memory.to_be_bytes(), revision)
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
                successors,
            },
        )
    }

    fn apply(
        &self,
        txn: &WriteTransaction,
        settlement: &DerivationSettlement,
        rows: &GraphRows,
        has_questions: bool,
    ) -> Result<(), SpaceDerivationError> {
        if let DerivationSettlement::Abandoned { cause, .. } = settlement {
            let obligation = memory_obligation(self.root, self.memory_id, Stage::Extraction);
            self.record(txn, 0, ProgressChange::Start(obligation))?;
            self.record(
                txn,
                1,
                ProgressChange::Fail {
                    obligation,
                    cause: *cause,
                },
            )?;
            return record_failed_memory_write(txn, self.memory_id, self.root);
        }

        let mut publications = Vec::new();
        if !rows.documents.is_empty() || !rows.retracted.is_empty() {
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
        let mut successors = vec![memory_obligation(
            self.root,
            self.memory_id,
            Stage::EntityResolution,
        )];
        if has_questions {
            successors.push(question_vector_obligation(
                self.memory_id,
                self.operation.lsn(),
            ));
        }
        self.complete(txn, Stage::Extraction, 0, 1, successors)?;
        self.complete(
            txn,
            Stage::EntityResolution,
            2,
            u64::from(rows.counts.entities),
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
            publications,
        )?;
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

#[derive(Default)]
struct GraphRows {
    history: DerivationHistory,
    statements: Vec<StatementId>,
    entities: Vec<EntityId>,
    relations: Vec<RelationId>,
    retracted: Vec<StatementId>,
    documents: Vec<SpaceStatementDocument>,
    counts: DerivedCounts,
}

/// Search record IDs derived from this source, including withdrawn records.
pub fn read_space_search_documents(
    txn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<Vec<StatementId>, SpaceDerivationError> {
    if memory.namespace().raw() != scope.namespace_id {
        return Ok(Vec::new());
    }
    let table = match txn.open_table(DERIVED_SOURCES) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let memory = memory.to_be_bytes();
    let start = (scope.namespace_id, scope.space_id_bytes, memory, [0; 16]);
    let end = (
        scope.namespace_id,
        scope.space_id_bytes,
        memory,
        [u8::MAX; 16],
    );
    let mut ids = Vec::new();
    for entry in table.range(start..=end)? {
        let (key, value) = entry?;
        match value.value().first().copied() {
            Some(RELATION_SOURCE | QUESTION_SOURCE) => {
                ids.push(StatementId::from_bytes(key.value().3));
            }
            Some(CLAIM_SOURCE) => {}
            _ => return Err(SpaceDerivationCorruption::BodyEncoding.into()),
        }
    }
    Ok(ids)
}

fn write_derivation_source(
    txn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    statement: StatementId,
    record: &[u8],
) -> Result<(), SpaceDerivationError> {
    txn.open_table(DERIVED_SOURCES)?.insert(
        (
            scope.namespace_id,
            scope.space_id_bytes,
            memory.to_be_bytes(),
            statement.to_bytes(),
        ),
        record,
    )?;
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GraphApply {
    SpeculativeCheck,
    Commit,
}

fn apply_graph(
    txn: &StatementWriteTransaction,
    derivation: &SpaceDerivation,
    graph: &DerivedGraph,
    keys: &dyn EntityKeys,
    lsn: Lsn,
    source: Option<(MemoryId, &MemoryMetadata)>,
    mode: GraphApply,
) -> Result<GraphRows, SpaceDerivationError> {
    let scope = derivation.scope();
    require_unused_ids(txn, graph)?;
    require_existing_entities(txn, scope, graph, source.is_none())?;
    for relation in &graph.relations {
        for id in &relation.evidence {
            if active_memory(txn, scope, *id)?.is_none() {
                return Err(SpaceDerivationError::EvidenceNotFound(*id));
            }
        }
    }
    let at = derivation.derived_at_unix_nanos;
    let space_bytes: [u8; 16] = derivation.identity.space().into();
    let mut counts = DerivedCounts::default();
    let mut history = DerivationHistory::default();
    let by_memory = source.map(|(id, _)| id);
    let source_tier = source
        .map(|(_, row)| row.tier())
        .transpose()
        .map_err(|_| StatementOpError::InvalidArgument("evidence memory tier is unreadable"))?;
    let scope_types = if !graph.entities.is_empty() {
        let mut ids = Vec::new();
        let table = txn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?;
        for (namespace, space) in TypeScope::space(scope.namespace_id, scope.space_id_bytes).chain()
        {
            for entry in table.range((namespace, space, "")..=(namespace, space, "\u{10FFFF}"))? {
                ids.push(EntityTypeId::from(entry?.1.value()));
            }
        }
        ids.sort_unstable_by_key(|id| id.raw());
        ids.dedup();
        ids
    } else {
        Vec::new()
    };

    let untyped = if graph
        .entities
        .iter()
        .any(|entity| matches!(entity.resolution, FuzzyVerdict::Attach(_)))
    {
        entity_type_lookup(
            txn,
            TypeScope::space(scope.namespace_id, scope.space_id_bytes),
            FALLBACK_ENTITY_TYPE,
        )
        .map_err(|e| EntityOpError::Table(table_error(e)))?
        .map(|definition| definition.id())
    } else {
        None
    };

    let retraction_only = retraction_only_entities(graph);
    let mut entities = Vec::with_capacity(graph.entities.len());
    let extraction = source.is_some();
    for (entity, retraction_only) in graph.entities.iter().zip(retraction_only) {
        let entity_type = entity_type_id(txn, scope, &entity.entity_type, extraction)?;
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
            memory_id: source.map_or(NO_CITING_MEMORY, |(id, _)| id),
            recorded_at_unix_nanos,
            payload,
        };
        let mut held = match entity.resolution {
            FuzzyVerdict::Attach(target)
                if Some(entity_type) != untyped
                    && live_entity_of_type(txn, scope, entity_type, target)? =>
            {
                Some(target)
            }
            _ => None,
        };
        if held.is_none() {
            let mut deleted = false;
            for &candidate_type in &scope_types {
                let holder = tag_holder(txn, keys, scope, candidate_type, &entity.spelling)?;
                let target = match (holder, extraction) {
                    (TagHolder::Direct(id), _) => Some(id),
                    (TagHolder::Merged { id, into }, false) => {
                        return Err(EntityOpError::Merged { id, into }.into());
                    }
                    (TagHolder::Merged { id, into }, true) => merge_survivor(txn, scope, id, into)?,
                    (TagHolder::Deleted, true) => None,
                    (TagHolder::Vacant | TagHolder::Deleted, _) => continue,
                };
                if let Some(id) = target {
                    held = Some(id);
                    break;
                }
                deleted = true;
            }
            if held.is_none() && (deleted || retraction_only) {
                entities.push(None);
                continue;
            }
        }
        let id = match held {
            Some(target) => {
                entity_mention_record(txn, keys, target, &mention(payload, at))?;
                target
            }
            None => entity_resolve_or_create(
                txn,
                keys,
                scope,
                entity.id,
                entity_type,
                &mention(payload, at),
            )?,
        };
        if !retraction_only {
            txn.open_table(ENTITY_BY_TYPE_TABLE)?.insert(
                (
                    scope.namespace_id,
                    scope.space_id_bytes,
                    entity_type.raw(),
                    id.to_bytes(),
                ),
                (),
            )?;
        }
        // Each alias is recorded after the name it aliases, so a new entity
        // renders that name as its canonical one.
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
        if let Some((memory_id, _)) = source {
            link_mention(txn, memory_id, id, entity.confidence, at)?;
            if mode == GraphApply::Commit {
                set_related_membership(
                    txn,
                    scope,
                    RelatedAnchor::Entity(u128::from_be_bytes(id.to_bytes())),
                    memory_id,
                    Some(confidence_strength(entity.confidence)),
                )
                .map_err(related_error)?;
            }
        }
        if let FuzzyVerdict::Propose(candidates) = &entity.resolution {
            counts.proposals += record_proposals(txn, scope, entity_type, id, candidates, at)?;
        }
        entities.push(Some(id));
        counts.entities += 1;
        counts.mentions += 1 + u32::try_from(entity.aliases.len()).unwrap_or(u32::MAX);
    }
    let held = |node: DerivedNode| match node {
        DerivedNode::Derived(ordinal) => entities[usize::from(ordinal)],
        DerivedNode::Existing(id) => Some(id),
        DerivedNode::Memory => unreachable!("a memory node is not an entity"),
    };

    if let Some((memory, row)) = source {
        for encoded in &graph.occurrences {
            let projection: crate::OccurrenceProjection = serde_json::from_slice(encoded)
                .map_err(|_| SpaceDerivationCorruption::BodyEncoding)?;
            let assertion = projection.assertion();
            let aad = crate::space_occurrence::occurrence_aad(
                derivation.identity,
                memory,
                assertion.local_id(),
            );
            let seal = match derivation.subject {
                Some(subject) => MentionSeal::Subject(
                    keys.seal_subject_payload(subject, &aad, encoded)
                        .map_err(SpaceDerivationError::Seal)?,
                ),
                None => MentionSeal::Space(
                    keys.seal_space_payload(&aad, encoded)
                        .map_err(SpaceDerivationError::Seal)?,
                ),
            };
            let sealed = rkyv::to_bytes::<rkyv::rancor::Error>(&seal)
                .map_err(|_| SpaceDerivationCorruption::BodyEncoding)?;
            let roles = projection.bindings().iter().filter_map(|&(role, ordinal)| {
                let entity = held(DerivedNode::Derived(ordinal))?;
                let mut entity_types: Vec<_> = graph
                    .entities
                    .iter()
                    .zip(&entities)
                    .filter(|(_, resolved)| **resolved == Some(entity))
                    .map(|(extracted, _)| extracted.entity_type().name().to_owned())
                    .collect();
                entity_types.sort_unstable();
                entity_types.dedup();
                Some(crate::space_occurrence::ResolvedOccurrenceRole {
                    role,
                    entity,
                    entity_types,
                })
            });
            let mut resolved = None;
            if let Some(citation) = assertion.link() {
                let target = MemoryId::from_be_bytes(citation.source);
                if target != memory
                    && active_memory(txn, scope, target)?.is_some_and(|row| {
                        row.subject() == derivation.subject
                            && (citation.kind == crate::OccurrenceLinkKind::Revises
                                || row.session() != derivation.session)
                    })
                {
                    if let Some(bytes) =
                        crate::tables::memory_payload::open_text_in_write(txn, Some(keys), target)
                            .map_err(payload_error)?
                    {
                        let turn = std::str::from_utf8(&bytes)
                            .map_err(|_| SpaceDerivationCorruption::BodyEncoding)?;
                        match citation.resolve(turn) {
                            Ok(citation) => resolved = Some(citation),
                            Err(reason) => tracing::debug!(%reason, "occurrence link refused"),
                        }
                    }
                }
            }
            crate::space_occurrence::publish(
                txn,
                memory,
                &projection,
                &sealed,
                row.occurred_at_unix_nanos
                    .unwrap_or(row.created_at_unix_nanos),
                roles,
                resolved,
            )?;
        }
    }

    // Retractions run before the record's own statements, so a claim the
    // memory states is never withdrawn by the same memory.
    let mut retracted = Vec::new();
    if let Some(tier) = source_tier {
        for retraction in &graph.retractions {
            let subject = match retraction.subject {
                DerivedNode::Existing(id) if !live_entity_in(txn, scope, id)? => continue,
                other => match held(other) {
                    Some(id) => id,
                    None => continue,
                },
            };
            let Some(predicate) = predicate_id_by_qname(
                txn,
                DeclScope::space(retraction.predicate.namespace(), space_bytes),
                retraction.predicate.name(),
            )?
            else {
                continue;
            };
            let object = match &retraction.object {
                DerivedObject::Text(text) => {
                    StatementObject::Value(StatementValue::Text(text.clone()))
                }
                DerivedObject::Node(other) => match held(*other) {
                    Some(id) => StatementObject::Entity(id),
                    None => continue,
                },
            };
            for claim in matching_current_claims(txn, scope, subject, predicate, &object, tier)? {
                let id = claim.id;
                if mode == GraphApply::Commit && claim.kind == StatementKind::Fact {
                    let image = Arc::new(HistoryStatement::capture(txn, scope, &claim)?);
                    let mut seen = HashSet::new();
                    for entry in &image.evidence {
                        if seen.insert(entry.memory_id) {
                            history.record(
                                entry.memory_id,
                                HistoryChange::FactRetracted(Arc::clone(&image)),
                                by_memory,
                            );
                        }
                    }
                }
                statement_tombstone(txn, id, TombstoneReason::ExtractorRetraction, at)?;
                retracted.push(id);
                counts.retracted += 1;
            }
        }
    }

    let mut statements = Vec::new();
    let mut documents = Vec::new();
    if let (Some((memory_id, _)), Some(tier)) = (source, source_tier) {
        let writer = WriterChannel::first_party(0);
        for derived in &graph.statements {
            if !kind_admitted(txn, scope, &derived.predicate, derived.kind)? {
                counts.dropped += 1;
                continue;
            }
            let subject = match derived.subject {
                DerivedNode::Memory => SubjectRef::Memory(memory_id),
                other => match held(other) {
                    Some(id) => SubjectRef::Entity(id),
                    None => {
                        counts.dropped += 1;
                        continue;
                    }
                },
            };
            let object = match &derived.object {
                DerivedObject::Text(text) => {
                    StatementObject::Value(StatementValue::Text(text.clone()))
                }
                DerivedObject::Node(other) => match held(*other) {
                    Some(id) => StatementObject::Entity(id),
                    None => {
                        counts.dropped += 1;
                        continue;
                    }
                },
            };
            let predicate = predicate_intern_or_get(
                txn,
                DeclScope::space(derived.predicate.namespace(), space_bytes),
                derived.predicate.name(),
                lsn.raw(),
                at,
            )?;
            let evidence = pack_evidence_ids(
                txn,
                scope,
                vec![memory_id],
                writer.source_group(),
                derived.confidence,
                at,
                derived.extractor_id,
            )?;
            let mut statement = Statement::new_root(
                derived.id,
                derived.kind,
                subject,
                predicate,
                object,
                Polarity::Affirmed,
                tier,
                writer,
                derived.confidence,
                evidence,
                derived.extractor_id,
                at,
                1,
            );
            statement.is_stateful = derived.is_stateful;
            statement.asserted_by = derivation.subject;
            statement.currency = Currency::Current;
            if derived.kind == StatementKind::Event {
                statement.event_at_unix_nanos = derived.event_at_unix_nanos;
            } else {
                statement.valid_from_unix_nanos = Some(at);
            }
            let occurrence_document = derived.is_occurrence_document();
            let ending = if derived.answer.is_some() || occurrence_document {
                write_statement_rows(txn, scope, derivation.session, &statement)?;
                CellEnding::Admitted
            } else {
                statement_create_resolved(txn, scope, derivation.session, &statement, at)?
            };
            let id = ending.stored_id(statement.id);
            if mode == GraphApply::Commit && derived.kind == StatementKind::Fact {
                history.record(
                    memory_id,
                    HistoryChange::FactAdded(id.to_bytes()),
                    by_memory,
                );
                if let CellEnding::Won { superseded, .. } = ending {
                    for old in superseded {
                        record_fact_change(
                            txn,
                            scope,
                            old,
                            &mut history,
                            HistoryChange::FactSuperseded(old.to_bytes()),
                            by_memory,
                        )?;
                    }
                }
            }
            if derived.roles.is_some() || derived.answer.is_some() || occurrence_document {
                let kind = if derived.answer.is_some() || occurrence_document {
                    QUESTION_SOURCE
                } else {
                    CLAIM_SOURCE
                };
                let mut record = vec![kind];
                put_claim_sources(&mut record, derived);
                write_derivation_source(txn, scope, memory_id, id, &record)?;
            }
            statements.push(id);
            counts.statements += 1;
            if let Some((subject_name, object_text)) = SpaceStatementDocument::project_text(
                statement.subject,
                Some(&statement.object),
                |entity| entity_name(txn, keys, entity),
                |entity| entity_name(txn, keys, entity),
            )? {
                documents.push(SpaceStatementDocument {
                    space: derivation.identity.space(),
                    id,
                    subject_name,
                    predicate_id: u64::from(predicate.raw()),
                    predicate_name: derived.predicate.name().to_owned(),
                    object_text,
                    kind: derived.kind,
                    confidence: derived.confidence,
                    extracted_at_unix_ms: at / 1_000_000,
                    session_id: derivation.session.raw(),
                });
            }
        }
    }

    let mut relations = Vec::with_capacity(graph.relations.len());
    if let Some(subject) = derivation.subject {
        for derived in &graph.relations {
            let (Some(from), Some(to)) = (held(derived.from), held(derived.to)) else {
                counts.dropped += 1;
                continue;
            };
            if from == to {
                counts.dropped += 1;
                continue;
            }
            let relation_type = relation_type_id(
                txn,
                &derived.relation_type,
                space_bytes,
                source.is_some(),
                lsn,
                at,
            )?;
            let evidence = match source {
                Some((memory_id, _)) => vec![memory_id],
                None => derived.evidence.clone(),
            };
            let mut relation = Relation::new_root(
                derived.id,
                relation_type,
                from,
                to,
                derived.confidence,
                evidence,
                derived.extractor_id,
                at,
                false,
            );
            relation.valid_from_unix_nanos = derived.valid_from_unix_nanos;
            relation.valid_to_unix_nanos = derived.valid_to_unix_nanos;
            let attribution = RelationAttribution::Subject { subject, keys };
            let (id, predecessor) = relation_create_with_supersession(
                txn,
                scope,
                &attribution,
                derivation.session,
                &relation,
                at,
            )?;
            if let (GraphApply::Commit, Some(predecessor)) = (mode, predecessor) {
                let (before, evidence) = predecessor.into_parts();
                let anchor = RelatedAnchor::Relation(u128::from_be_bytes(before.id));
                let mut seen = HashSet::new();
                for memory in evidence.into_iter().map(MemoryId::from_be_bytes) {
                    if seen.insert(memory) {
                        history.record(
                            memory,
                            HistoryChange::RelationSuperseded(before),
                            by_memory,
                        );
                        set_related_membership(txn, scope, anchor, memory, None)
                            .map_err(related_error)?;
                    }
                }
            }
            let from_name = entity_name(txn, keys, from)?.unwrap_or_default();
            let to_name = entity_name(txn, keys, to)?.unwrap_or_default();
            let predicate = predicate_intern_or_get(
                txn,
                DeclScope::space(SYSTEM_SCHEMA_NAMESPACE, space_bytes),
                RELATION_DOCUMENT_PREDICATE,
                lsn.raw(),
                at,
            )?;
            let text = format!(
                "{from_name} {} {to_name}",
                derived.relation_type.name().replace('_', " "),
            );
            let related_strength = if mode == GraphApply::Commit {
                let table = txn.open_table(RELATION_METADATA_TABLE)?;
                let row = table
                    .get(&id.to_bytes())?
                    .ok_or(RelationOpError::NotFound(id))?;
                Some(confidence_strength(row.value().confidence))
            } else {
                None
            };
            for &memory in &relation.evidence {
                if let Some(strength) = related_strength {
                    history.record(
                        memory,
                        HistoryChange::RelationAdded(id.to_bytes()),
                        by_memory,
                    );
                    set_related_membership(
                        txn,
                        scope,
                        RelatedAnchor::Relation(u128::from_be_bytes(id.to_bytes())),
                        memory,
                        Some(strength),
                    )
                    .map_err(related_error)?;
                }
                let row = active_memory(txn, scope, memory)?
                    .ok_or(SpaceDerivationError::EvidenceNotFound(memory))?;
                let tier = row.tier().map_err(|_| {
                    StatementOpError::InvalidArgument("evidence memory tier is unreadable")
                })?;
                let session = row.session();
                let writer = WriterChannel::first_party(0);
                let evidence = pack_evidence_ids(
                    txn,
                    scope,
                    vec![memory],
                    writer.source_group(),
                    derived.confidence,
                    at,
                    derived.extractor_id,
                )?;
                let mut document_id = [0; 16];
                let mut hash = blake3::Hasher::new_derive_key("brain:relation-search-document");
                hash.update(&derived.id.to_bytes());
                hash.update(&memory.to_be_bytes());
                hash.finalize_xof().fill(&mut document_id);
                if txn.open_statement_rows()?.get(&document_id)?.is_some() {
                    return Err(SpaceDerivationCorruption::IdTaken.into());
                }
                let mut document = Statement::new_root(
                    StatementId::from_bytes(document_id),
                    StatementKind::Relation,
                    SubjectRef::Memory(memory),
                    predicate,
                    StatementObject::Value(StatementValue::Text(text.clone())),
                    Polarity::Affirmed,
                    tier,
                    writer,
                    derived.confidence,
                    evidence,
                    derived.extractor_id,
                    at,
                    1,
                );
                document.asserted_by = derivation.subject;
                document.currency = Currency::Current;
                document.valid_from_unix_nanos = Some(at);
                write_statement_rows(txn, scope, session, &document)?;
                let document_id = document.id;
                write_derivation_source(txn, scope, memory, document_id, &[RELATION_SOURCE])?;
                documents.push(SpaceStatementDocument {
                    space: derivation.identity.space(),
                    id: document_id,
                    subject_name: String::new(),
                    predicate_id: u64::from(predicate.raw()),
                    predicate_name: RELATION_DOCUMENT_PREDICATE.to_owned(),
                    object_text: text.clone(),
                    kind: StatementKind::Relation,
                    confidence: derived.confidence,
                    extracted_at_unix_ms: at / 1_000_000,
                    session_id: session.raw(),
                });
            }
            relations.push(id);
            counts.relations += 1;
        }
    }

    Ok(GraphRows {
        history,
        statements,
        entities: entities.into_iter().flatten().collect(),
        relations,
        retracted,
        documents,
        counts,
    })
}

fn confidence_strength(confidence: f32) -> u32 {
    (confidence * 1_000.0).round() as u32
}

fn record_fact_change(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    id: StatementId,
    history: &mut DerivationHistory,
    change: HistoryChange,
    by_memory: Option<MemoryId>,
) -> Result<(), SpaceDerivationError> {
    let table = txn.open_statement_rows()?;
    let row = table
        .get(&id.to_bytes())?
        .ok_or(StatementOpError::NotFound(id))?
        .value();
    let statement = statement_from_metadata(&row).ok_or(StatementOpError::DecodeFailed)?;
    if statement.kind == StatementKind::Fact {
        for memory in
            crate::statement::evidence::related_evidence_strengths(txn, scope, &statement.evidence)?
                .into_keys()
        {
            history.record(memory, change.clone(), by_memory);
        }
    }
    Ok(())
}

/// Per derived entity, whether retractions name it and no statement or
/// relation does.
fn retraction_only_entities(graph: &DerivedGraph) -> Vec<bool> {
    let mut only = vec![false; graph.entities.len()];
    for node in graph.retractions.iter().flat_map(DerivedRetraction::nodes) {
        if let DerivedNode::Derived(ordinal) = node {
            only[usize::from(ordinal)] = true;
        }
    }
    let stated = graph
        .statements
        .iter()
        .flat_map(DerivedStatement::nodes)
        .chain(graph.relations.iter().flat_map(|r| [r.from, r.to]));
    for node in stated {
        if let DerivedNode::Derived(ordinal) = node {
            only[usize::from(ordinal)] = false;
        }
    }
    only
}

/// What `spelling`'s name tag under `entity_type` holds in `scope`.
enum TagHolder {
    Vacant,
    Direct(EntityId),
    Merged { id: EntityId, into: EntityId },
    Deleted,
}

/// Resolves `spelling`'s name tag in `candidate_type`: the entity holding it,
/// whether that entity was merged away, or that the tag is vacant or deleted.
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

/// Follows the first redirect to a live survivor in the same space.
fn merge_survivor(
    txn: &WriteTransaction,
    scope: RowScope,
    start: EntityId,
    mut current: EntityId,
) -> Result<Option<EntityId>, SpaceDerivationError> {
    for _ in 0..MERGE_REDIRECT_MAX_HOPS {
        let Some(row) = entity_identity_get_inside_wtxn(txn, current)? else {
            return Ok(None);
        };
        if row.scope() != scope || row.is_tombstoned() {
            return Ok(None);
        }
        match row.merged_into() {
            Some(into) => current = into,
            None => return Ok(Some(current)),
        }
    }
    Err(EntityOpError::MergeRedirectCycle(start).into())
}

/// Whether the space's active schema admits a `kind` claim on `predicate`.
/// A reserved predicate, an undeclared one and one declared without a kind
/// admit every kind.
fn kind_admitted(
    txn: &WriteTransaction,
    scope: RowScope,
    predicate: &QualifiedName,
    kind: StatementKind,
) -> Result<bool, SpaceDerivationError> {
    if predicate.namespace() == SYSTEM_SCHEMA_NAMESPACE {
        return Ok(true);
    }
    Ok(
        match space_predicate_rule(txn, scope, predicate.as_str())? {
            SpacePredicateRule::Declared {
                kind: Some(declared),
            } => declared == kind,
            SpacePredicateRule::Declared { kind: None }
            | SpacePredicateRule::Open
            | SpacePredicateRule::Undeclared => true,
        },
    )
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
fn live_entity_of_type(
    txn: &WriteTransaction,
    scope: RowScope,
    entity_type: EntityTypeId,
    id: EntityId,
) -> Result<bool, SpaceDerivationError> {
    Ok(
        entity_identity_get_inside_wtxn(txn, id)?.is_some_and(|row| {
            row.scope() == scope
                && row.entity_type() == entity_type
                && !row.is_tombstoned()
                && row.merged_into().is_none()
        }),
    )
}

/// Stores a proposal from `entity` to each candidate that is still a live
/// entity of the same type in this space and is not `entity` itself. Returns
/// how many were stored.
fn record_proposals(
    txn: &WriteTransaction,
    scope: RowScope,
    entity_type: EntityTypeId,
    entity: EntityId,
    candidates: &[(EntityId, u16)],
    at: u64,
) -> Result<u32, SpaceDerivationError> {
    let mut stored = 0;
    for &(candidate, score) in candidates {
        if candidate == entity || !live_entity_of_type(txn, scope, entity_type, candidate)? {
            continue;
        }
        let proposal = MergeProposal {
            candidate,
            score,
            rule: ProposalRule::Extraction,
            at_unix_nanos: at,
        };
        if merge_proposal_put(txn, entity, proposal).map_err(proposal_error)?
            != ProposalPut::Declined
        {
            stored += 1;
        }
    }
    Ok(stored)
}

fn proposal_error(error: MergeProposalError) -> SpaceDerivationError {
    match error {
        MergeProposalError::Storage(e) => SpaceDerivationError::Storage(e),
        MergeProposalError::Table(e) => SpaceDerivationError::Table(e),
        MergeProposalError::UnknownRule(_) => SpaceDerivationError::Table(
            redb::TableError::Storage(redb::StorageError::Corrupted("merge proposal".into())),
        ),
    }
}

/// The current claims of the cell `(subject, predicate)`, at most
/// [`RETRACTION_CELL_ROWS`] read, whose object matches `object` and whose tier
/// is at most `tier`.
fn matching_current_claims(
    txn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
    object: &StatementObject,
    tier: TrustTier,
) -> Result<Vec<Statement>, SpaceDerivationError> {
    let subject_bytes = subject.to_bytes();
    let lo = cell_index_key(scope, subject_bytes, predicate.raw(), 1, [0; 16]);
    let hi = cell_index_key(scope, subject_bytes, predicate.raw(), 1, [0xff; 16]);
    let ids = {
        let by_cell = txn.open_table(STATEMENTS_BY_CELL_TABLE)?;
        let mut ids = Vec::new();
        for entry in by_cell.range(lo..=hi)?.take(RETRACTION_CELL_ROWS) {
            ids.push(entry?.1.value());
        }
        ids
    };
    let statements = txn.open_statement_rows()?;
    let mut matched = Vec::new();
    for id in ids {
        let row = statements
            .get(&id)?
            .ok_or(StatementOpError::NotFound(StatementId::from(id)))?
            .value();
        if row.scope() != scope
            || row.subject_entity_bytes != subject_bytes
            || row.predicate_id != predicate.raw()
            || !row.is_current()
            || row.is_tombstoned()
        {
            continue;
        }
        let claim = statement_from_metadata(&row).ok_or(StatementOpError::DecodeFailed)?;
        if claim.tier <= tier && retraction_matches(&claim.object, object) {
            matched.push(claim);
        }
    }
    Ok(matched)
}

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
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let row = memories.get(&id.to_be_bytes())?.map(|r| r.value());
    Ok(row.filter(|r| {
        r.namespace_id == scope.namespace_id
            && r.space_id_bytes == scope.space_id_bytes
            && r.is_active()
    }))
}

fn payload_error(error: crate::tables::memory_payload::MemoryPayloadError) -> SpaceDerivationError {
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

fn require_existing_entities(
    txn: &WriteTransaction,
    scope: RowScope,
    graph: &DerivedGraph,
    request: bool,
) -> Result<(), SpaceDerivationError> {
    let nodes = graph
        .statements
        .iter()
        .flat_map(DerivedStatement::nodes)
        .chain(graph.relations.iter().flat_map(|r| [r.from, r.to]));
    for node in nodes {
        if let DerivedNode::Existing(id) = node {
            let Some(row) = entity_identity_get_inside_wtxn(txn, id)?
                .filter(|row| row.scope() == scope && !row.is_tombstoned())
            else {
                return Err(SpaceDerivationError::EntityNotFound(id));
            };
            if row.merged_into().is_some() {
                if request {
                    require_live(&row)?;
                }
                return Err(SpaceDerivationError::EntityNotFound(id));
            }
        }
    }
    Ok(())
}

/// The declared type a qname names in this space. An undeclared type is the
/// generic `Concept` for an extraction and a refusal for a request.
fn entity_type_id(
    txn: &WriteTransaction,
    scope: RowScope,
    qname: &QualifiedName,
    extraction: bool,
) -> Result<EntityTypeId, SpaceDerivationError> {
    let types = TypeScope::space(scope.namespace_id, scope.space_id_bytes);
    let lookup = |name: &str| {
        entity_type_lookup(txn, types, name)
            .map(|found| found.map(|def| def.id()))
            .map_err(|e| SpaceDerivationError::Entity(EntityOpError::Table(table_error(e))))
    };
    if let Some(id) = lookup(qname.name())? {
        return Ok(id);
    }
    if !extraction {
        return Err(SpaceDerivationInvalid::UnknownEntityType(qname.as_str().to_owned()).into());
    }
    lookup(FALLBACK_ENTITY_TYPE)?
        .ok_or_else(|| SpaceDerivationInvalid::UnknownEntityType(qname.as_str().to_owned()).into())
}

/// What the duplicate search decides for each `(type, surface)` an
/// extraction by `subject` is about to record, read from one snapshot of the
/// space, one verdict per lookup in order.
///
/// Each surface is searched under the type apply gives its entity: the
/// space's type of that name, else the fallback type. A lookup whose type
/// resolves to neither is [`FuzzyVerdict::None`].
pub fn extraction_entity_verdicts(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    subject: Option<SubjectId>,
    lookups: &[(QualifiedName, String)],
) -> Result<Vec<FuzzyVerdict>, EntityOpError> {
    let types = TypeScope::space(scope.namespace_id, scope.space_id_bytes);
    let lookup = |name: &str| {
        entity_type_lookup_rtxn(rtxn, types, name)
            .map(|found| found.map(|def| def.id()))
            .map_err(|e| EntityOpError::Table(table_error(e)))
    };
    let fallback = lookup(FALLBACK_ENTITY_TYPE)?;
    lookups
        .iter()
        .map(
            |(entity_type, surface)| match lookup(entity_type.name())?.or(fallback) {
                Some(type_id) => entity_fuzzy_candidates(
                    rtxn,
                    keys,
                    scope,
                    type_id,
                    surface,
                    subject,
                    FuzzyBounds::DEFAULT,
                ),
                None => Ok(FuzzyVerdict::None),
            },
        )
        .collect()
}

/// The relation type a qname names in this space. A reserved `brain:` type
/// the system schema does not declare is coined for an extraction and refused
/// for a request; any other namespace is open vocabulary.
fn relation_type_id(
    txn: &WriteTransaction,
    qname: &QualifiedName,
    space: [u8; 16],
    extraction: bool,
    lsn: Lsn,
    at: u64,
) -> Result<RelationTypeId, SpaceDerivationError> {
    if !extraction && qname.namespace() == SYSTEM_SCHEMA_NAMESPACE {
        return relation_type_system_declared(txn, qname.name())?.ok_or_else(|| {
            SpaceDerivationInvalid::UnknownRelationType(qname.as_str().to_owned()).into()
        });
    }
    Ok(relation_type_intern_or_get(
        txn,
        DeclScope::space(qname.namespace(), space),
        qname.name(),
        lsn.raw(),
        at,
    )?)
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

fn link_mention(
    txn: &WriteTransaction,
    memory_id: MemoryId,
    entity_id: EntityId,
    confidence: f32,
    at: u64,
) -> Result<(), SpaceDerivationError> {
    let mut edges = txn.open_table(EDGES_TABLE)?;
    let mut reverse = txn.open_table(EDGES_REVERSE_TABLE)?;
    let data = EdgeData {
        weight: confidence.clamp(0.0, 1.0),
        origin: edge_origin::AUTO_DERIVED,
        derived_by: derived_by::EXTRACTOR_WORKER,
        created_at_unix_nanos: at,
        annotation: None,
    };
    link(
        &mut edges,
        &mut reverse,
        NodeRef::Memory(memory_id),
        EdgeKindRef::Mentions,
        NodeRef::Entity(entity_id),
        zero_disambiguator(),
        &data,
    )?;
    Ok(())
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
    let mut hasher = blake3::Hasher::new();
    hasher.update(DIGEST_DOMAIN);
    hasher.update(derivation.identity.namespace().as_bytes());
    hasher.update(derivation.identity.space().0.as_bytes());
    hasher.update(derivation.identity.generation().as_bytes());
    hasher.update(&derivation.namespace.raw().to_be_bytes());
    hasher.update(&derivation.origin.key());
    hasher.update(&derivation.origin.request_digest());
    match derivation.subject {
        Some(subject) => {
            hasher.update(&[1]);
            hasher.update(&subject.to_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }
    hasher.update(&derivation.derived_at_unix_nanos.to_be_bytes());
    hasher.update(&encode_body(derivation.session, &derivation.settlement));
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
    let mut bytes = Vec::with_capacity(RECEIPT_LEN);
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
    ] {
        bytes.extend_from_slice(&count.to_be_bytes());
    }
    bytes.push(u8::from(receipt.stale));
    bytes
}

fn decode_receipt(
    bytes: &[u8],
    identity: SpaceIdentity,
    key: [u8; 17],
) -> Result<SpaceDerivationReceipt, SpaceDerivationError> {
    let corrupt = || SpaceDerivationError::from(SpaceDerivationCorruption::ReceiptEncoding);
    if bytes.len() != RECEIPT_LEN || bytes[..4] != RECEIPT_TAG {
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
    };
    let stale = match reader.u8() {
        Some(0) => false,
        Some(1) => true,
        _ => return Err(corrupt()),
    };
    if lsn.raw() == 0 {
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
    })
}

const NODE_DERIVED: u8 = 0;
const NODE_EXISTING: u8 = 1;
const NODE_MEMORY: u8 = 2;
const SETTLE_GRAPH: u8 = 2;
const SETTLE_OCCURRENCE_GRAPH: u8 = 3;
const SETTLE_ABANDONED: u8 = 1;
const OBJECT_TEXT: u8 = 0;
const OBJECT_NODE: u8 = 1;
const RESOLVE_BY_TAG: u8 = 0;
const RESOLVE_ATTACH: u8 = 1;
const RESOLVE_PROPOSE: u8 = 2;

fn encode_body(session: SessionId, settlement: &DerivationSettlement) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(&session.raw().to_be_bytes());
    match settlement {
        DerivationSettlement::Abandoned { cause, reason } => {
            out.push(SETTLE_ABANDONED);
            out.push(failure_cause_code(*cause));
            put_bytes(&mut out, reason.as_bytes());
        }
        DerivationSettlement::Graph(graph) => {
            out.push(if graph.occurrences.is_empty() {
                SETTLE_GRAPH
            } else {
                SETTLE_OCCURRENCE_GRAPH
            });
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
                put_resolution(&mut out, &e.resolution);
            }
            put_len(&mut out, graph.statements.len());
            for s in &graph.statements {
                out.extend_from_slice(&s.id.to_bytes());
                out.push(s.kind.as_u8());
                put_node(&mut out, s.subject);
                put_bytes(&mut out, s.predicate.as_str().as_bytes());
                put_object(&mut out, &s.object);
                out.extend_from_slice(&s.confidence.to_bits().to_be_bytes());
                out.extend_from_slice(&s.extractor_id.raw().to_be_bytes());
                out.push(u8::from(s.is_stateful));
                put_opt(&mut out, s.event_at_unix_nanos);
                put_claim_sources(&mut out, s);
            }
            put_len(&mut out, graph.relations.len());
            for r in &graph.relations {
                out.extend_from_slice(&r.id.to_bytes());
                put_bytes(&mut out, r.relation_type.as_str().as_bytes());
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
            put_len(&mut out, graph.retractions.len());
            for r in &graph.retractions {
                put_node(&mut out, r.subject);
                put_bytes(&mut out, r.predicate.as_str().as_bytes());
                put_object(&mut out, &r.object);
            }
            put_len(&mut out, graph.questions.len());
            for question in &graph.questions {
                out.extend_from_slice(&question.ordinal.to_be_bytes());
                match question.source {
                    DerivedQuestionSource::Hyde => out.push(0),
                    DerivedQuestionSource::Turn(statement_id) => {
                        out.push(1);
                        out.extend_from_slice(&statement_id.to_bytes());
                    }
                }
                put_bytes(&mut out, question.text.as_bytes());
            }
            if !graph.occurrences.is_empty() {
                put_len(&mut out, graph.occurrences.len());
                for occurrence in &graph.occurrences {
                    put_bytes(&mut out, occurrence);
                }
            }
        }
    }
    out
}

fn put_claim_sources(out: &mut Vec<u8>, statement: &DerivedStatement) {
    let put_span = |out: &mut Vec<u8>, span: Option<SourceSpan>| {
        if let Some(span) = span {
            let range = span.byte_range();
            out.extend_from_slice(&range.start.to_be_bytes());
            out.extend_from_slice(&range.end.to_be_bytes());
        } else {
            out.extend_from_slice(&[0; 8]);
        }
    };
    out.push(u8::from(statement.roles.is_some()));
    if let Some(roles) = statement.roles {
        put_span(out, Some(roles.actor));
        put_span(out, Some(roles.predicate));
        put_span(out, Some(roles.object));
        put_span(out, roles.place);
        put_span(out, roles.reporter);
        put_span(out, roles.time.map(|(span, _)| span));
        if let Some((_, precision)) = roles.time {
            out.push(precision as u8);
        }
    }
    put_span(out, statement.answer);
}

fn put_object(out: &mut Vec<u8>, object: &DerivedObject) {
    match object {
        DerivedObject::Text(text) => {
            out.push(OBJECT_TEXT);
            put_bytes(out, text.as_bytes());
        }
        DerivedObject::Node(node) => {
            out.push(OBJECT_NODE);
            put_node(out, *node);
        }
    }
}

fn put_resolution(out: &mut Vec<u8>, resolution: &FuzzyVerdict) {
    match resolution {
        FuzzyVerdict::None => out.push(RESOLVE_BY_TAG),
        FuzzyVerdict::Attach(target) => {
            out.push(RESOLVE_ATTACH);
            out.extend_from_slice(&target.to_bytes());
        }
        FuzzyVerdict::Propose(candidates) => {
            out.push(RESOLVE_PROPOSE);
            put_len(out, candidates.len());
            for (candidate, score) in candidates {
                out.extend_from_slice(&candidate.to_bytes());
                out.extend_from_slice(&score.to_be_bytes());
            }
        }
    }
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

fn decode_body(bytes: &[u8]) -> Result<(SessionId, DerivationSettlement), SpaceDerivationError> {
    let corrupt = || SpaceDerivationError::from(SpaceDerivationCorruption::BodyEncoding);
    let mut r = Reader::new(bytes);
    let session = SessionId(r.u64().ok_or_else(corrupt)?);
    let settlement = match r.u8().ok_or_else(corrupt)? {
        SETTLE_ABANDONED => DerivationSettlement::Abandoned {
            cause: match r.u8().ok_or_else(corrupt)? {
                1 => FailureCause::PermanentProviderFailure,
                2 => FailureCause::RetryExhausted,
                3 => FailureCause::PublicationFailed,
                4 => FailureCause::InvalidData,
                _ => return Err(corrupt()),
            },
            reason: r.string().ok_or_else(corrupt)?,
        },
        tag @ (SETTLE_GRAPH | SETTLE_OCCURRENCE_GRAPH) => {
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
                let resolution = r.resolution().ok_or_else(corrupt)?;
                entities.push(
                    DerivedEntity::new(id, entity_type, spelling, attributes, confidence)?
                        .with_aliases(aliases)?
                        .with_resolution(resolution)?,
                );
            }
            let mut statements = Vec::new();
            for _ in 0..r.len().ok_or_else(corrupt)? {
                let id = StatementId::from_bytes(r.array().ok_or_else(corrupt)?);
                let kind = StatementKind::from_u8(r.u8().ok_or_else(corrupt)?);
                let subject = r.node().ok_or_else(corrupt)?;
                let predicate = QualifiedName::parse(&r.string().ok_or_else(corrupt)?)?;
                let object = r.object().ok_or_else(corrupt)?;
                let confidence = r.f32().ok_or_else(corrupt)?;
                let extractor_id = ExtractorId::from(r.u32().ok_or_else(corrupt)?);
                let is_stateful = match r.u8() {
                    Some(0) => false,
                    Some(1) => true,
                    _ => return Err(corrupt()),
                };
                let event_at = r.opt().ok_or_else(corrupt)?;
                let mut statement = DerivedStatement::new(
                    id,
                    kind,
                    subject,
                    predicate,
                    object,
                    confidence,
                    extractor_id,
                    is_stateful,
                    event_at,
                )?;
                let span =
                    |r: &mut Reader<'_>| -> Result<Option<SourceSpan>, SpaceDerivationError> {
                        let start = r.u32().ok_or_else(corrupt)?;
                        let end = r.u32().ok_or_else(corrupt)?;
                        match (start, end) {
                            (0, 0) => Ok(None),
                            (start, end) if start < end => {
                                SourceSpan::new(start, end).map(Some).map_err(|_| corrupt())
                            }
                            _ => Err(corrupt()),
                        }
                    };
                match r.u8() {
                    Some(0) => {}
                    Some(1) => {
                        let actor = span(&mut r)?.ok_or_else(corrupt)?;
                        let predicate = span(&mut r)?.ok_or_else(corrupt)?;
                        let object = span(&mut r)?.ok_or_else(corrupt)?;
                        let place = span(&mut r)?;
                        let reporter = span(&mut r)?;
                        let time = match span(&mut r)? {
                            Some(span) => {
                                let precision = match r.u8() {
                                    Some(0) => TimePrecision::Year,
                                    Some(1) => TimePrecision::Month,
                                    Some(2) => TimePrecision::Day,
                                    Some(3) => TimePrecision::Instant,
                                    Some(4) => TimePrecision::Relative,
                                    _ => return Err(corrupt()),
                                };
                                Some((span, precision))
                            }
                            None => None,
                        };
                        statement = statement.with_roles(ClaimRoles::new(
                            actor, predicate, object, place, time, reporter,
                        ));
                    }
                    _ => return Err(corrupt()),
                }
                if let Some(answer) = span(&mut r)? {
                    let DerivedObject::Text(text) = statement.object else {
                        return Err(corrupt());
                    };
                    let question = DerivedStatement::question(id, text, answer, extractor_id)?;
                    if statement.roles.is_some()
                        || subject != DerivedNode::Memory
                        || statement.predicate != question.predicate
                        || kind != question.kind
                        || is_stateful
                        || event_at.is_some()
                        || confidence != question.confidence
                    {
                        return Err(corrupt());
                    }
                    statement = question;
                }
                statements.push(statement);
            }
            let mut relations = Vec::new();
            for _ in 0..r.len().ok_or_else(corrupt)? {
                let id = RelationId::from_bytes(r.array().ok_or_else(corrupt)?);
                let relation_type = QualifiedName::parse(&r.string().ok_or_else(corrupt)?)?;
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
                relations.push(DerivedRelation::new(
                    id,
                    relation_type,
                    from,
                    to,
                    confidence,
                    extractor_id,
                    evidence,
                    valid_from,
                    valid_to,
                )?);
            }
            let mut retractions = Vec::new();
            for _ in 0..r.len().ok_or_else(corrupt)? {
                let subject = r.node().ok_or_else(corrupt)?;
                let predicate = QualifiedName::parse(&r.string().ok_or_else(corrupt)?)?;
                let object = r.object().ok_or_else(corrupt)?;
                retractions.push(DerivedRetraction::new(subject, predicate, object)?);
            }
            let count = r.len().ok_or_else(corrupt)?;
            if count > MAX_ARTIFACT_QUESTIONS {
                return Err(corrupt());
            }
            let mut questions = Vec::with_capacity(count);
            for _ in 0..count {
                let ordinal = r.u32().ok_or_else(corrupt)?;
                let source = match r.u8().ok_or_else(corrupt)? {
                    0 => DerivedQuestionSource::Hyde,
                    1 => DerivedQuestionSource::Turn(StatementId::from_bytes(
                        r.array().ok_or_else(corrupt)?,
                    )),
                    _ => return Err(corrupt()),
                };
                questions.push(DerivedArtifactQuestion {
                    ordinal,
                    source,
                    text: r.string().ok_or_else(corrupt)?,
                });
            }
            let mut occurrences = Vec::new();
            if tag == SETTLE_OCCURRENCE_GRAPH {
                let count = r.len().ok_or_else(corrupt)?;
                if !(1..=crate::MAX_OCCURRENCE_RECORDS).contains(&count) {
                    return Err(corrupt());
                }
                occurrences.reserve(count);
                for _ in 0..count {
                    let bytes = r.bytes().ok_or_else(corrupt)?;
                    occurrences.push(serde_json::from_slice(bytes).map_err(|_| corrupt())?);
                }
            }
            DerivationSettlement::Graph(
                DerivedGraph::new(entities, statements, relations)?
                    .with_retractions(retractions)?
                    .with_occurrences(occurrences)?
                    .with_derived_questions(questions)?,
            )
        }
        _ => return Err(corrupt()),
    };
    if !r.is_done() {
        return Err(corrupt());
    }
    Ok((session, settlement))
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

    fn object(&mut self) -> Option<DerivedObject> {
        match self.u8()? {
            OBJECT_TEXT => Some(DerivedObject::Text(self.string()?)),
            OBJECT_NODE => Some(DerivedObject::Node(self.node()?)),
            _ => None,
        }
    }

    fn resolution(&mut self) -> Option<FuzzyVerdict> {
        match self.u8()? {
            RESOLVE_BY_TAG => Some(FuzzyVerdict::None),
            RESOLVE_ATTACH => Some(FuzzyVerdict::Attach(EntityId::from_bytes(self.array()?))),
            RESOLVE_PROPOSE => {
                let len = self.len()?;
                if len > MAX_PROPOSALS_PER_ENTITY {
                    return None;
                }
                let mut candidates = Vec::with_capacity(len);
                for _ in 0..len {
                    let candidate = EntityId::from_bytes(self.array()?);
                    candidates.push((candidate, u16::from_be_bytes(self.array()?)));
                }
                Some(FuzzyVerdict::Propose(candidates))
            }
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
    const GRAPH_RELATION_ID: RelationId = RelationId::from_bytes([0x61; 16]);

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
        let id = memory(1);
        seed_memory(&db, id, Some(SUBJECT));
        (dir, db, id)
    }

    #[test]
    fn memories_settlement_producer_extraction_completed_or_skipped() {
        use crate::space_settlement::{initialize_settlement, read_pipeline, PipelineStageState};

        let (_dir, db, live) = fixture();
        let missing = memory(2);
        let cases = [
            (live, PipelineStageState::Completed),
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
            let derivation = extraction(id, DerivedGraph::new(vec![], vec![], vec![]).unwrap());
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
            assert!(pipeline.settled());
        }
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

    fn graph() -> DerivedGraph {
        DerivedGraph::new(
            vec![
                entity(0x41, "brain:Person", "Alice Johnson"),
                entity(0x42, "brain:Organization", "Acme Corporation"),
            ],
            vec![
                DerivedStatement::new(
                    StatementId::from_bytes([0x51; 16]),
                    StatementKind::Fact,
                    DerivedNode::Derived(0),
                    qn("acme:works_at"),
                    DerivedObject::Node(DerivedNode::Derived(1)),
                    0.8,
                    ExtractorId::from(3),
                    false,
                    None,
                )
                .unwrap(),
                DerivedStatement::new(
                    StatementId::from_bytes([0x52; 16]),
                    StatementKind::Event,
                    DerivedNode::Memory,
                    qn("acme:met"),
                    DerivedObject::Text("a meeting".into()),
                    0.7,
                    ExtractorId::from(3),
                    false,
                    Some(AT - 10),
                )
                .unwrap(),
            ],
            vec![DerivedRelation::new(
                GRAPH_RELATION_ID,
                qn("acme:employed_by"),
                DerivedNode::Derived(0),
                DerivedNode::Derived(1),
                0.6,
                ExtractorId::from(3),
                Vec::new(),
                None,
                None,
            )
            .unwrap()],
        )
        .unwrap()
    }

    fn extraction(memory_id: MemoryId, graph: DerivedGraph) -> SpaceDerivation {
        SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction { memory_id },
            Some(SUBJECT),
            SessionId(4),
            AT,
            DerivationSettlement::Graph(graph),
        )
        .unwrap()
    }

    fn request(graph: DerivedGraph, digest: u8) -> SpaceDerivation {
        SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Request {
                request_id: RequestId(uuid::Uuid::from_bytes([0x71; 16])),
                request_digest: [digest; 32],
            },
            Some(SUBJECT),
            SessionId(5),
            AT,
            DerivationSettlement::Graph(graph),
        )
        .unwrap()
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

    fn assert_relation_document_row(rtxn: &ReadTransaction, source: MemoryId) -> Statement {
        let mut hash = blake3::Hasher::new_derive_key("brain:relation-search-document");
        hash.update(&GRAPH_RELATION_ID.to_bytes());
        hash.update(&source.to_be_bytes());
        let mut id = [0; 16];
        hash.finalize_xof().fill(&mut id);
        let id = StatementId::from_bytes(id);

        let row = crate::statement::statement_get(rtxn, id).unwrap().unwrap();
        assert_eq!(row.id, id);
        assert_eq!(row.kind, StatementKind::Relation);
        assert_eq!(row.subject, SubjectRef::Memory(source));
        let predicate = crate::predicate_get(rtxn, row.predicate).unwrap().unwrap();
        assert_eq!(predicate.name, "relationship_document");
        assert_eq!(
            read_space_search_documents(rtxn, scope(), source).unwrap(),
            [id]
        );
        row
    }

    #[test]
    fn space_derivation_body_round_trips_under_the_subject_key() {
        let derivation = extraction(memory(1), graph());
        let sealed = derivation.seal_body(&keys()).unwrap();
        let opened = SpaceDerivation::open(
            identity(),
            NAMESPACE,
            derivation.origin(),
            Some(SUBJECT),
            AT,
            &sealed,
            &keys(),
        )
        .unwrap();
        assert_eq!(opened, derivation);
        let body = encode_body(
            SessionId(1),
            &DerivationSettlement::Abandoned {
                cause: FailureCause::PermanentProviderFailure,
                reason: "unavailable".into(),
            },
        );
        assert!(matches!(
            decode_body(&body[..body.len() - 1]),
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
                &sealed,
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
                &sealed,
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
            &sealed[..sealed.len() - 3],
            &keys()
        )
        .is_err());
    }

    #[test]
    fn space_derivation_abandoned_body_rejects_unknown_cause() {
        let origin = DerivationOrigin::Extraction {
            memory_id: memory(1),
        };
        let keys = keys();
        let mut body = encode_body(
            SessionId(1),
            &DerivationSettlement::Abandoned {
                cause: FailureCause::PermanentProviderFailure,
                reason: "provider refused".into(),
            },
        );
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
                &sealed,
                &keys
            ),
            Err(SpaceDerivationError::Corruption(
                SpaceDerivationCorruption::BodyEncoding
            ))
        ));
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
                cause: FailureCause::PermanentProviderFailure,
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
            &sealed,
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
                &sealed,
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
        let ty = || qn("brain:Person");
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
        assert!(matches!(
            statement(StatementKind::Event, DerivedNode::Memory, text(), None),
            Err(I::EventWithoutTime)
        ));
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
                vec![entity(1, "brain:Person", "a")],
                vec![out_of_range],
                vec![]
            ),
            Err(I::NodeOutOfRange { ordinal: 2 })
        ));
        assert!(matches!(
            DerivedGraph::new(
                vec![
                    entity(1, "brain:Person", "a"),
                    entity(1, "brain:Person", "b")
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
        let g = || DerivationSettlement::Graph(graph());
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
            Err(I::SubjectRequired)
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
                    cause: FailureCause::InvalidData,
                    reason: String::new()
                }
            ),
            Err(I::EmptyReason)
        ));
        let memory_statement = DerivedGraph::new(
            vec![],
            vec![statement(StatementKind::Event, DerivedNode::Memory, text(), Some(1)).unwrap()],
            vec![],
        )
        .unwrap();
        assert!(make(
            NAMESPACE,
            ex,
            None,
            AT,
            DerivationSettlement::Graph(memory_statement.clone())
        )
        .is_ok());
        assert!(matches!(
            make(
                NAMESPACE,
                req([1; 16], [1; 32]),
                Some(SUBJECT),
                AT,
                DerivationSettlement::Graph(memory_statement)
            ),
            Err(I::MemoryNodeOutsideExtraction)
        ));
        let requested = |evidence| {
            DerivationSettlement::Graph(
                DerivedGraph::new(
                    vec![
                        entity(1, "brain:Person", "a"),
                        entity(2, "brain:Person", "b"),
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
            Err(I::EvidenceCount)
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
    fn space_derivation_apply_writes_graph_and_removes_queue_row_in_one_txn() {
        let (_dir, db, memory_id) = fixture();
        let derivation = extraction(memory_id, graph());
        let applied = commit(&db, &derivation, 9).unwrap();
        let SpaceDerivationOutcome::Applied(receipt) = *applied.outcome() else {
            panic!("first apply writes rows");
        };
        assert_eq!(
            receipt.counts(),
            DerivedCounts {
                entities: 2,
                mentions: 2,
                statements: 2,
                relations: 1,
                retracted: 0,
                proposals: 0,
                dropped: 0,
            }
        );
        assert_eq!(receipt.lsn(), Lsn(9));
        assert_eq!(
            applied.entities(),
            &[
                EntityId::from_bytes([0x41; 16]),
                EntityId::from_bytes([0x42; 16])
            ]
        );
        assert_eq!(applied.relations(), &[GRAPH_RELATION_ID]);
        let documents = applied.into_documents();
        assert_eq!(documents.len(), 3);
        let entity_document = &documents[0];
        assert_eq!(entity_document.id, StatementId::from_bytes([0x51; 16]));
        assert_eq!(entity_document.kind, StatementKind::Fact);
        assert_eq!(entity_document.subject_name, "Alice Johnson");
        assert_eq!(entity_document.object_text, "Acme Corporation");
        assert_eq!(entity_document.predicate_name, "works_at");
        assert_eq!(entity_document.session_id, 4);
        assert_eq!(entity_document.space, identity().space());
        let memory_document = &documents[1];
        assert_eq!(memory_document.id, StatementId::from_bytes([0x52; 16]));
        assert_eq!(memory_document.kind, StatementKind::Event);
        assert!(memory_document.subject_name.is_empty());
        assert_eq!(memory_document.object_text, "a meeting");
        assert_eq!(memory_document.predicate_name, "met");
        assert_eq!(memory_document.session_id, 4);
        assert_eq!(memory_document.space, identity().space());
        let relation_document = documents
            .iter()
            .find(|document| document.predicate_name == RELATION_DOCUMENT_PREDICATE)
            .expect("derived relation has a search document");
        assert_eq!(
            relation_document.object_text,
            "Alice Johnson employed by Acme Corporation"
        );

        assert_eq!(len(&db, ENTITIES_TABLE), 2);
        assert_eq!(len(&db, ENTITY_MENTIONS_TABLE), 2);
        assert_eq!(statement_len(&db), 3);
        assert_eq!(len(&db, RELATION_METADATA_TABLE), 1);
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);
        let rtxn = db.read_txn().unwrap();
        let relation_row = assert_relation_document_row(&rtxn, memory_id);
        let relation_document = &documents[2];
        assert_eq!(relation_document.id, relation_row.id);
        assert_eq!(relation_document.kind, StatementKind::Relation);
        assert_eq!(
            relation_document.predicate_name,
            RELATION_DOCUMENT_PREDICATE
        );
        assert_eq!(
            relation_document.predicate_id,
            u64::from(relation_row.predicate.raw())
        );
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
            HashSet::from([
                NodeRef::Entity(EntityId::from_bytes([0x41; 16])),
                NodeRef::Entity(EntityId::from_bytes([0x42; 16]))
            ])
        );
        let alice =
            crate::entity::ops::entity_get(&rtxn, &keys(), EntityId::from_bytes([0x41; 16]))
                .unwrap()
                .unwrap();
        assert_eq!(alice.canonical_name.as_deref(), Some("Alice Johnson"));
        let event = crate::statement::statement_get(&rtxn, StatementId::from_bytes([0x52; 16]))
            .unwrap()
            .unwrap();
        assert_eq!(event.subject, SubjectRef::Memory(memory_id));
        assert_eq!(event.event_at_unix_nanos, Some(AT - 10));
        assert_eq!(event.asserted_by, Some(SUBJECT));
        let relation = crate::relation::ops::relation_get(&rtxn, GRAPH_RELATION_ID)
            .unwrap()
            .unwrap();
        assert_eq!(relation.evidence, vec![memory_id]);
        assert_eq!(
            read_space_derivation_receipt(&rtxn, identity(), derivation.origin()).unwrap(),
            Some(receipt)
        );
        let next = rtxn
            .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap()
            .get(())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(next, 10);
    }

    #[test]
    fn space_derivation_repeat_is_exact_and_different_digest_is_corruption() {
        let (_dir, db, memory_id) = fixture();
        let derivation = extraction(memory_id, graph());
        let first = commit(&db, &derivation, 9).unwrap();
        let repeat = commit(&db, &derivation, 12).unwrap();
        assert_eq!(
            repeat.outcome(),
            &SpaceDerivationOutcome::ExactRepeat(*first.outcome().receipt())
        );
        assert!(repeat.entities().is_empty());
        assert!(repeat.into_documents().is_empty());
        let mut other = graph();
        other.entities[0].confidence = 0.5;
        let conflicting = extraction(memory_id, other);
        assert!(matches!(
            commit(&db, &conflicting, 13),
            Err(SpaceDerivationError::Corruption(
                SpaceDerivationCorruption::ConflictingRepeat
            ))
        ));
        assert_eq!(len(&db, ENTITIES_TABLE), 2);
        assert_eq!(statement_len(&db), 3);
        assert_relation_document_row(&db.read_txn().unwrap(), memory_id);
    }

    /// A graph whose every confidence is `confidence`, built through the
    /// constructors.
    fn graph_with_confidence(confidence: f32) -> DerivedGraph {
        let g = graph();
        let entities = g
            .entities
            .iter()
            .map(|e| {
                DerivedEntity::new(
                    e.id,
                    e.entity_type.clone(),
                    e.spelling.clone(),
                    e.attributes.clone(),
                    confidence,
                )
                .unwrap()
            })
            .collect();
        let statements = g
            .statements
            .iter()
            .map(|s| {
                DerivedStatement::new(
                    s.id,
                    s.kind,
                    s.subject,
                    s.predicate.clone(),
                    s.object.clone(),
                    confidence,
                    s.extractor_id,
                    s.is_stateful,
                    s.event_at_unix_nanos,
                )
                .unwrap()
            })
            .collect();
        let relations = g
            .relations
            .iter()
            .map(|r| {
                DerivedRelation::new(
                    r.id,
                    r.relation_type.clone(),
                    r.from,
                    r.to,
                    confidence,
                    r.extractor_id,
                    r.evidence.clone(),
                    r.valid_from_unix_nanos,
                    r.valid_to_unix_nanos,
                )
                .unwrap()
            })
            .collect();
        DerivedGraph::new(entities, statements, relations).unwrap()
    }

    #[test]
    fn space_derivation_negative_zero_confidence_repeats_zero_exactly() {
        for (first, second) in [(0.0f32, -0.0f32), (-0.0, 0.0)] {
            let (_dir, db, memory_id) = fixture();
            let applied =
                commit(&db, &extraction(memory_id, graph_with_confidence(first)), 9).unwrap();
            let repeat = commit(
                &db,
                &extraction(memory_id, graph_with_confidence(second)),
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

    #[test]
    fn space_derivation_inactive_memory_is_stale() {
        let (_dir, db, memory_id) = fixture();
        let txn = db.write_txn().unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories
                .get(&memory_id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            row.set_flag(crate::tables::memory::flags::ACTIVE, false);
            memories.insert(&memory_id.to_be_bytes(), row).unwrap();
        }
        txn.commit().unwrap();
        let applied = commit(&db, &extraction(memory_id, graph()), 3).unwrap();
        let SpaceDerivationOutcome::Stale(receipt) = *applied.outcome() else {
            panic!("an inactive memory settles stale");
        };
        assert!(receipt.is_stale());
        assert_eq!(receipt.counts(), DerivedCounts::default());
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);
        assert_eq!(len(&db, ENTITIES_TABLE), 0);
        assert_eq!(statement_len(&db), 0);

        let absent = extraction(memory(9), graph());
        assert!(matches!(
            commit(&db, &absent, 4).unwrap().outcome(),
            SpaceDerivationOutcome::Stale(_)
        ));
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
                cause: FailureCause::PermanentProviderFailure,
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
        let (_dir, db, memory_id) = fixture();
        let graph = DerivedGraph::new(
            vec![
                entity(0x41, "brain:Person", "Alice Johnson"),
                entity(0x43, "brain:Person", "  alice   JOHNSON "),
            ],
            vec![],
            vec![],
        )
        .unwrap();
        let applied = commit(&db, &extraction(memory_id, graph), 2).unwrap();
        let first = EntityId::from_bytes([0x41; 16]);
        assert_eq!(applied.entities(), &[first, first]);
        assert_eq!(len(&db, ENTITIES_TABLE), 1);

        let second_memory = memory(2);
        seed_memory(&db, second_memory, Some(SUBJECT));
        let again = DerivedGraph::new(
            vec![entity(0x44, "brain:Person", "The Alice Johnson")],
            vec![],
            vec![],
        )
        .unwrap();
        let applied = commit(&db, &extraction(second_memory, again), 3).unwrap();
        assert_eq!(applied.entities(), &[first]);
        assert_eq!(len(&db, ENTITIES_TABLE), 1);
    }

    /// One memory's extraction naming `Alice Johnson` under a fresh id, derived at `at`.
    fn alice_mention(memory_id: MemoryId, id: u8, at: u64) -> SpaceDerivation {
        SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction { memory_id },
            Some(SUBJECT),
            SessionId(4),
            at,
            DerivationSettlement::Graph(
                DerivedGraph::new(
                    vec![entity(id, "brain:Person", "Alice Johnson")],
                    vec![],
                    vec![],
                )
                .unwrap(),
            ),
        )
        .unwrap()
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
        let alice = EntityId::from_bytes([0x41; 16]);
        commit(&db, &alice_mention(first, 0x41, AT), 2).unwrap();
        let mut memories = vec![first];
        for (slot, id) in [(2, 0x44), (3, 0x46)] {
            let memory_id = memory(slot);
            seed_memory(&db, memory_id, Some(SUBJECT));
            let applied = commit(&db, &alice_mention(memory_id, id, AT + slot), slot + 1).unwrap();
            assert_eq!(applied.entities(), &[alice], "memory {slot} converges");
            memories.push(memory_id);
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
    fn memories_occurrence_statement_reader() {
        use crate::{
            memory_occurrence_assertions, OccurrenceAssertion, OccurrenceCandidate, OccurrenceKind,
            OccurrenceModality, OccurrenceNumber, OccurrencePolarity, OccurrenceProjection,
            OccurrenceRole, OccurrenceTime, TemporalKind, TimePrecision,
        };

        let (_dir, db, first) = fixture();
        let keys = keys();
        for slot in 2..=10 {
            seed_memory(&db, memory(slot), Some(SUBJECT));
        }
        let other_space = SpaceIdentity::new(
            identity().namespace(),
            SpaceId::from([9; 16]),
            identity().generation(),
        )
        .unwrap();
        let turn = "Zoe reports Alice catalogued 2 gems in Lyon yesterday.";
        for (memory, count, lsn) in [(first, 2u16, 2), (memory(2), 8, 3)] {
            let mut projections = Vec::new();
            let mut statements = Vec::new();
            let mut expected = Vec::new();
            for local_id in 0..count {
                let statement = StatementId::from_bytes(
                    (u128::from(memory) + (u128::from(local_id) << 64)).to_be_bytes(),
                );
                let assertion = OccurrenceAssertion::cite(
                    OccurrenceCandidate {
                        local_id,
                        kind: OccurrenceKind::Occurrence,
                        predicate: "archive:catalogued".into(),
                        modality: OccurrenceModality::Asserted,
                        polarity: OccurrencePolarity::Affirmed,
                        reporter: Some("Zoe".into()),
                        evidence: turn.into(),
                        time: Some(OccurrenceTime {
                            kind: TemporalKind::Point,
                            precision: TimePrecision::Day,
                            raw: "yesterday".into(),
                            reference_turn: None,
                            reference_unix_nanos: Some(AT),
                            start_unix_nanos: Some(AT - 86_400_000_000_000),
                            end_unix_nanos: None,
                        }),
                        numbers: vec![OccurrenceNumber {
                            value: "2".into(),
                            unit: Some("gems".into()),
                            raw: "2 gems".into(),
                        }],
                        questions: vec!["Where did Alice catalogue gems?".into()],
                        plan_status: None,
                    },
                    turn,
                    vec![
                        (
                            OccurrenceRole::Actor,
                            SourceSpan::locate(turn, "Alice").unwrap(),
                        ),
                        (
                            OccurrenceRole::Theme,
                            SourceSpan::locate(turn, "gems").unwrap(),
                        ),
                    ],
                )
                .unwrap();
                statements.push(
                    DerivedStatement::occurrence_document(
                        statement,
                        &assertion,
                        turn,
                        ExtractorId::default(),
                    )
                    .unwrap(),
                );
                projections.push(OccurrenceProjection::new(
                    statement,
                    assertion.clone(),
                    turn,
                    |_| None,
                ));
                expected.push((statement, assertion));
            }
            let graph = DerivedGraph::new(vec![], statements, vec![])
                .unwrap()
                .with_occurrences(projections)
                .unwrap();
            commit(&db, &extraction(memory, graph), lsn).unwrap();

            let read = |space, limit| {
                let txn = db.read_txn().unwrap();
                memory_occurrence_assertions(&txn, NAMESPACE, space, memory, limit, &keys)
            };
            assert_eq!(read(identity(), usize::MAX).unwrap(), expected);
            assert!(read(other_space, usize::MAX).unwrap().is_empty());
            assert!(read(identity(), 0).unwrap().is_empty());

            let txn = db.statement_write_txn().unwrap();
            crate::space_occurrence::replace_sealed_assertion(&txn, memory, 1, b"invalid").unwrap();
            txn.commit().unwrap();
            assert_eq!(read(identity(), 1).unwrap(), expected[..1]);
            assert!(matches!(
                read(identity(), 2),
                Err(SpaceDerivationError::Corruption(
                    SpaceDerivationCorruption::OccurrenceStatement(id)
                )) if id == expected[1].0
            ));

            let txn = db.statement_write_txn().unwrap();
            crate::space_occurrence::forget(&txn, memory).unwrap();
            txn.commit().unwrap();
            assert!(read(identity(), usize::MAX).unwrap().is_empty());
        }
    }

    #[test]
    fn memories_space_derivation_commit_unified() {
        use brain_storage::wal::payload::{
            SpaceDerivationEntry, SpaceDerivationOrigin, SpaceDerivationPayload,
        };

        let (_dir, db, id) = fixture();
        let keys = keys();
        let derivation = extraction(
            id,
            DerivedGraph::new(vec![], vec![], vec![])
                .unwrap()
                .with_questions(vec![ArtifactQuestion {
                    ordinal: 0,
                    source: ArtifactQuestionSource::Hyde,
                    text: "When did Alice return?".into(),
                    answer: None,
                }])
                .unwrap(),
        );
        let duplicates = [derivation.clone(), derivation.clone()];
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
        assert_eq!(len(&db, QUESTION_PUBLICATION_REVISIONS), 0);

        let record = SpaceDerivationPayload::new(
            identity(),
            NAMESPACE,
            AT,
            vec![
                SpaceDerivationEntry::new(
                    SpaceDerivationOrigin::Extraction { memory_id: id },
                    Some(SUBJECT.to_bytes()),
                    derivation.seal_body(&keys).unwrap(),
                )
                .unwrap(),
                SpaceDerivationEntry::question_publication_settlement(
                    id,
                    2,
                    QuestionPublicationSettlementOutcome::Failed(
                        QuestionPublicationFailureCode::RetryExhausted,
                    ),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let applied =
            commit_space_derivations(db.statement_write_txn().unwrap(), &record, &keys, Lsn(2))
                .unwrap();
        assert_eq!(applied.len(), 1);
        assert_eq!(len(&db, RECEIPTS), 1);
        let snapshot = db.read_txn().unwrap();
        assert!(!crate::MetadataDb::question_publication_pending(&snapshot, id, 2).unwrap());
        let revisions = snapshot.open_table(QUESTION_PUBLICATION_REVISIONS).unwrap();
        assert_eq!(
            revisions.get(id.to_be_bytes()).unwrap().unwrap().value(),
            (2, Some(2))
        );
    }

    #[test]
    fn memories_question_publication_settle_replay() {
        use brain_storage::wal::payload::{SpaceDerivationEntry, SpaceDerivationPayload};

        let (_dir, db, id) = fixture();
        let txn = db.write_txn().unwrap();
        record_question_publication(&txn, id, 2, true).unwrap();
        txn.commit().unwrap();

        let apply = |revision, outcome, lsn| {
            let record = SpaceDerivationPayload::new(
                identity(),
                NAMESPACE,
                AT,
                vec![
                    SpaceDerivationEntry::question_publication_settlement(id, revision, outcome)
                        .unwrap(),
                ],
            )
            .unwrap();
            let record = SpaceDerivationPayload::decode(&record.encode()).unwrap();
            commit_space_derivations(
                db.statement_write_txn().unwrap(),
                &record,
                &keys(),
                Lsn(lsn),
            )
            .unwrap();
        };
        let check = |revision, pending, cause| {
            let txn = db.read_txn().unwrap();
            assert_eq!(
                crate::MetadataDb::question_publication_pending(&txn, id, revision).unwrap(),
                pending
            );
            let revisions = txn.open_table(QUESTION_PUBLICATION_REVISIONS).unwrap();
            assert_eq!(
                revisions.get(id.to_be_bytes()).unwrap().unwrap().value(),
                (revision, cause)
            );
        };

        use QuestionPublicationSettlementOutcome::{Failed, Published};
        let failure = Failed(QuestionPublicationFailureCode::RetryExhausted);
        apply(2, failure, 3);
        check(2, false, Some(2));
        apply(2, failure, 3);
        apply(2, Failed(QuestionPublicationFailureCode::InvalidData), 4);
        check(2, false, Some(2));

        let txn = db.write_txn().unwrap();
        record_question_publication(&txn, id, 5, true).unwrap();
        txn.commit().unwrap();
        apply(2, failure, 3);
        check(5, true, None);
        apply(5, Published, 6);
        check(5, false, None);
    }

    #[test]
    fn memories_question_vector_progress_durable() {
        use crate::space_settlement::{initialize_settlement, read_pipeline, PipelineStageState};
        use crate::MetadataDb;
        use brain_storage::wal::payload::{
            SpaceDerivationEntry, SpaceDerivationOrigin, SpaceDerivationPayload,
        };

        let (dir, db, published) = fixture();
        let failed = memory(2);
        let empty = memory(3);
        seed_memory(&db, failed, Some(SUBJECT));
        seed_memory(&db, empty, Some(SUBJECT));

        let txn = db.write_txn().unwrap();
        initialize_settlement(&txn).unwrap();
        for (member, id) in (0u32..).zip([published, failed, empty]) {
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

        let with_question = |id| {
            extraction(
                id,
                DerivedGraph::new(vec![], vec![], vec![])
                    .unwrap()
                    .with_questions(vec![ArtifactQuestion {
                        ordinal: 0,
                        source: ArtifactQuestionSource::Hyde,
                        text: "When did Alice return?".into(),
                        answer: None,
                    }])
                    .unwrap(),
            )
        };
        commit_space_derivations(
            db.statement_write_txn().unwrap(),
            &[with_question(published), with_question(failed)],
            &keys(),
            Lsn(2),
        )
        .unwrap();

        let read_progress = |db: &MetadataDb, id| {
            let txn = db.read_txn().unwrap();
            let root = WriteKey::for_memory(&txn, id).unwrap().unwrap();
            read_pipeline(&txn, root).unwrap().unwrap()
        };
        let assert_pending = |db: &MetadataDb| {
            let txn = db.read_txn().unwrap();
            assert_eq!(
                MetadataDb::pending_question_publications(&txn, None, 5).unwrap(),
                vec![(published, 2), (failed, 2)]
            );
            for id in [published, failed] {
                let pipeline = read_progress(db, id);
                assert!(!pipeline.settled());
                assert_eq!(
                    pipeline.stage(Stage::Extraction).unwrap().state(),
                    PipelineStageState::Queued
                );
            }
        };
        assert_pending(&db);
        drop(db);
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        assert_pending(&db);

        let at = AT + 10;
        let empty_derivation =
            extraction(empty, DerivedGraph::new(vec![], vec![], vec![]).unwrap());
        let record = SpaceDerivationPayload::new(
            identity(),
            NAMESPACE,
            at,
            vec![
                SpaceDerivationEntry::new(
                    SpaceDerivationOrigin::Extraction { memory_id: empty },
                    Some(SUBJECT.to_bytes()),
                    empty_derivation.seal_body(&keys()).unwrap(),
                )
                .unwrap(),
                SpaceDerivationEntry::question_publication_settlement(
                    published,
                    2,
                    QuestionPublicationSettlementOutcome::Published,
                )
                .unwrap(),
                SpaceDerivationEntry::question_publication_settlement(
                    failed,
                    2,
                    QuestionPublicationSettlementOutcome::Failed(
                        QuestionPublicationFailureCode::RetryExhausted,
                    ),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let record = SpaceDerivationPayload::decode(&record.encode()).unwrap();
        for _ in 0..2 {
            commit_space_derivations(db.statement_write_txn().unwrap(), &record, &keys(), Lsn(3))
                .unwrap();
        }

        drop(db);
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let published = read_progress(&db, published);
        assert!(published.settled());
        let stage = published.stage(Stage::Extraction).unwrap();
        assert_eq!(stage.state(), PipelineStageState::Completed);
        assert_eq!(stage.at_unix_nanos(), Some(at));

        let failed = read_progress(&db, failed);
        let failure = failed.failure().unwrap();
        assert_eq!(failure.stage(), Stage::Extraction.reported());
        assert_eq!(failure.cause(), FailureCause::RetryExhausted);
        let stage = failed.stage(Stage::Extraction).unwrap();
        assert_eq!(
            stage.state(),
            PipelineStageState::Failed(FailureCause::RetryExhausted)
        );
        assert_eq!(stage.at_unix_nanos(), Some(at));

        let empty = read_progress(&db, empty);
        assert!(empty.settled());
        assert!(empty.stage(Stage::QuestionVectors).is_none());
        let txn = db.read_txn().unwrap();
        assert!(MetadataDb::pending_question_publications(&txn, None, 5)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn memories_question_vector_progress_closed_on_forget() {
        use crate::space_settlement::{
            initialize_settlement, obligation_is_open, read_events, read_pipeline, read_status,
            PipelineStageState, WriteEvent,
        };
        use crate::MetadataDb;
        use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};

        let (dir, db, id) = fixture();
        for slot in 2..=10 {
            seed_memory(&db, memory(slot), Some(SUBJECT));
        }
        let root = WriteKey::new(1, 0);
        let txn = db.write_txn().unwrap();
        initialize_settlement(&txn).unwrap();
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
        txn.commit().unwrap();

        let graph = DerivedGraph::new(vec![], vec![], vec![])
            .unwrap()
            .with_questions(vec![ArtifactQuestion {
                ordinal: 0,
                source: ArtifactQuestionSource::Hyde,
                text: "When did Alice return?".into(),
                answer: None,
            }])
            .unwrap();
        commit(&db, &extraction(id, graph), 2).unwrap();

        let assert_publication = |db: &MetadataDb, pending| {
            let txn = db.read_txn().unwrap();
            assert_eq!(
                MetadataDb::question_publication_pending(&txn, id, 2).unwrap(),
                pending
            );
        };
        let vectors = question_vector_obligation(id, 2);
        let assert_progress = |db: &MetadataDb, open| {
            let txn = db.write_txn().unwrap();
            assert_eq!(obligation_is_open(&txn, root, vectors).unwrap(), open);
            drop(txn);
            let txn = db.read_txn().unwrap();
            let status = read_status(&txn).unwrap();
            let counts = status.counts(Stage::Extraction.reported());
            assert_eq!((counts.queued(), counts.running()), (u64::from(open), 0));
            assert_eq!(status.failed_writes(), 0);
            let pipeline = read_pipeline(&txn, root).unwrap().unwrap();
            assert_eq!(
                pipeline.stage(Stage::QuestionVectors).unwrap().state(),
                if open {
                    PipelineStageState::Queued
                } else {
                    PipelineStageState::Skipped
                }
            );
            assert!(!root.extraction_was_skipped(&txn).unwrap());
            let (_, events) = read_events(&txn, 0, 32).unwrap().into_parts();
            assert_eq!(
                events
                    .into_iter()
                    .filter(
                        |item| item.write() == root && item.event() == WriteEvent::Skipped(vectors)
                    )
                    .count(),
                usize::from(!open)
            );
        };
        assert_publication(&db, true);
        assert_progress(&db, true);

        let forget = ForgetPayload {
            memory_id: id,
            request_id: RequestId(uuid::Uuid::from_bytes(id.to_be_bytes())),
            space_id: identity().space(),
            namespace_id: NAMESPACE,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        };
        let txn = db.write_txn().unwrap();
        db.forget_memory_in_txn(&txn, 3, AT + 1, &forget).unwrap();
        txn.commit().unwrap();
        assert_publication(&db, false);
        assert_progress(&db, false);

        drop(db);
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        assert_publication(&db, false);
        assert_progress(&db, false);
    }

    #[test]
    fn memories_question_publication_ledger() {
        use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};

        let (dir, db, first) = fixture();
        let with_question = |id| {
            extraction(
                id,
                DerivedGraph::new(vec![], vec![], vec![])
                    .unwrap()
                    .with_questions(vec![ArtifactQuestion {
                        ordinal: 0,
                        source: ArtifactQuestionSource::Hyde,
                        text: "When did Alice return?".into(),
                        answer: None,
                    }])
                    .unwrap(),
            )
        };
        let first_derivation = with_question(first);
        commit(&db, &first_derivation, 2).unwrap();
        drop(db);
        let db = crate::MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let page = |after, limit| {
            let txn = db.read_txn().unwrap();
            crate::MetadataDb::pending_question_publications(&txn, after, limit).unwrap()
        };
        assert_eq!(page(None, 1), vec![(first, 2)]);
        assert!(page(Some((first, 2)), 1).is_empty());
        let batch: Vec<_> = (2..=10)
            .map(|slot| {
                let id = memory(slot);
                seed_memory(&db, id, Some(SUBJECT));
                with_question(id)
            })
            .collect();
        commit_space_derivations(
            db.statement_write_txn().unwrap(),
            batch.as_slice(),
            &keys(),
            Lsn(3),
        )
        .unwrap();
        assert_eq!(page(None, 1), vec![(first, 2)]);
        assert_eq!(page(Some((first, 2)), 1), vec![(memory(2), 3)]);
        assert_eq!(page(None, 64).len(), 10);

        use QuestionPublicationOutcome::{AlreadySettled, Settled, StaleRevision};

        let txn = db.write_txn().unwrap();
        let settle = |id, revision, failure| {
            crate::MetadataDb::settle_question_publication(&txn, id, revision, failure).unwrap()
        };
        assert_eq!(settle(first, 1, None), StaleRevision);
        assert_eq!(settle(first, 2, None), Settled);
        assert_eq!(settle(first, 2, None), AlreadySettled);
        assert_eq!(settle(first, 1, None), StaleRevision);
        for id in [memory(2), memory(4)] {
            assert_eq!(settle(id, 3, Some(FailureCause::RetryExhausted)), Settled);
        }
        txn.commit().unwrap();

        let replay = commit(&db, &first_derivation, 2).unwrap();
        assert!(matches!(
            replay.outcome(),
            SpaceDerivationOutcome::ExactRepeat(_)
        ));
        let replay = commit_space_derivations(
            db.statement_write_txn().unwrap(),
            batch.as_slice(),
            &keys(),
            Lsn(3),
        )
        .unwrap();
        assert!(replay
            .iter()
            .all(|member| matches!(member.outcome(), SpaceDerivationOutcome::ExactRepeat(_))));
        assert_eq!(page(None, 64).len(), 7);
        assert_eq!(page(None, 1), vec![(memory(3), 3)]);
        let state = |id: MemoryId| {
            let txn = db.read_txn().unwrap();
            let revisions = txn.open_table(QUESTION_PUBLICATION_REVISIONS).unwrap();
            revisions
                .get(id.to_be_bytes())
                .unwrap()
                .map(|row| row.value())
        };
        assert_eq!(state(memory(2)), Some((3, Some(2))));

        // Allow a new extraction commit for this fixture memory.
        let txn = db.write_txn().unwrap();
        txn.open_table(RECEIPTS)
            .unwrap()
            .remove(
                DerivationOrigin::Extraction {
                    memory_id: memory(2),
                }
                .key(),
            )
            .unwrap();
        txn.commit().unwrap();
        let applied = commit(&db, &with_question(memory(2)), 4).unwrap();
        assert!(matches!(
            applied.outcome(),
            SpaceDerivationOutcome::Applied(_)
        ));
        assert_eq!(state(memory(2)), Some((4, None)));
        let txn = db.write_txn().unwrap();
        assert_eq!(
            crate::MetadataDb::settle_question_publication(&txn, memory(2), 3, None).unwrap(),
            StaleRevision,
        );
        txn.commit().unwrap();
        assert_eq!(page(None, 1), vec![(memory(2), 4)]);

        let txn = db.write_txn().unwrap();
        for (id, mode) in [(memory(3), ForgetMode::Soft), (memory(4), ForgetMode::Hard)] {
            let forget = ForgetPayload {
                memory_id: id,
                request_id: RequestId(uuid::Uuid::from_bytes(id.to_be_bytes())),
                space_id: identity().space(),
                namespace_id: NAMESPACE,
                mode,
                reason: ForgetReason::ClientRequest,
            };
            db.forget_memory_in_txn(&txn, 5, AT + 1, &forget).unwrap();
        }
        txn.commit().unwrap();
        assert_eq!(state(memory(3)), None);
        assert_eq!(state(memory(4)), None);
        let txn = db.read_txn().unwrap();
        assert!(!crate::MetadataDb::question_publication_pending(&txn, memory(3), 3).unwrap());
        assert!(crate::MetadataDb::question_publication_pending(&txn, memory(2), 4).unwrap());
    }

    #[test]
    fn memories_question_section() {
        use crate::tables::memory_artifacts::{ArtifactSection, ArtifactSectionData};
        use crate::tables::memory_payload::{put_text, ArtifactReader};

        let (_dir, db, id) = fixture();
        let keys = keys();
        let graph = || DerivedGraph::new(vec![], vec![], vec![]).unwrap();
        let question = |ordinal, source, text: &str| ArtifactQuestion {
            ordinal,
            source,
            text: text.to_owned(),
            answer: None,
        };
        let read = || {
            let txn = db.read_txn().unwrap();
            let reader = ArtifactReader::open(&txn, Some(&keys), scope()).unwrap();
            let revision = reader.questions_revision(id).unwrap();
            let page = reader.section(id, ArtifactSection::Questions, 64).unwrap();
            let questions = page.map(|page| {
                let ArtifactSectionData::Questions(questions) = page.data else {
                    panic!("expected Questions section");
                };
                assert_eq!(page.total, questions.len());
                serde_json::to_value(questions).unwrap()
            });
            (revision, questions)
        };

        let oversized = "x".repeat(MAX_ARTIFACT_QUESTION_BYTES + 1);
        for text in ["", "   ", oversized.as_str()] {
            assert!(matches!(
                graph().with_questions(vec![question(9, ArtifactQuestionSource::Hyde, text)]),
                Err(SpaceDerivationInvalid::ArtifactQuestion { ordinal: 9 })
            ));
        }
        assert_eq!(read(), (None, None));
        assert_eq!(len(&db, RECEIPTS), 0);
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 1);

        let prior = db.write_txn().unwrap();
        let keying = crate::tables::memory_payload::keying_in_write(&prior, scope(), id).unwrap();
        put_artifact_questions(
            &prior,
            Some(&keys),
            &keying,
            Lsn(1),
            vec![question(3, ArtifactQuestionSource::Hyde, "Old question?")],
        )
        .unwrap();
        let text = "She returned on Monday.";
        put_text(&prior, Some(&keys), scope(), id, text.as_bytes()).unwrap();
        prior.commit().unwrap();

        let turn_question = "When did she return?";
        let span = SourceSpan::locate(text, "Monday").unwrap();
        let statement_id = StatementId::from_bytes([0x65; 16]);
        let statement = DerivedStatement::question(
            statement_id,
            turn_question.into(),
            span,
            ExtractorId::default(),
        )
        .unwrap();
        let questions = vec![
            question(0, ArtifactQuestionSource::Hyde, "Where did Alice go?"),
            ArtifactQuestion {
                answer: Some(ArtifactQuestionAnswer::new(span, statement_id)),
                ..question(1, ArtifactQuestionSource::Turn, turn_question)
            },
            question(2, ArtifactQuestionSource::Hyde, "Who met Alice?"),
        ];
        let expected = serde_json::to_value(&questions).unwrap();
        let derivation = extraction(
            id,
            DerivedGraph::new(vec![], vec![statement], vec![])
                .unwrap()
                .with_questions(questions)
                .unwrap(),
        );
        let sealed = derivation.seal_body(&keys).unwrap();
        let decoded = SpaceDerivation::open(
            derivation.identity(),
            derivation.namespace(),
            derivation.origin(),
            derivation.subject(),
            derivation.derived_at_unix_nanos(),
            &sealed,
            &keys,
        )
        .unwrap();
        assert_eq!(decoded, derivation);
        commit(&db, &decoded, 2).unwrap();
        assert_eq!(read(), (Some(2), Some(expected.clone())));

        let replay = commit(&db, &derivation, 3).unwrap();
        assert!(matches!(
            replay.outcome(),
            SpaceDerivationOutcome::ExactRepeat(_)
        ));
        assert_eq!(read(), (Some(2), Some(expected)));
        assert_eq!(len(&db, RECEIPTS), 1);
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);
    }

    #[test]
    fn memories_question_answer_range() {
        use crate::tables::memory_artifacts::{ArtifactSection, ArtifactSectionData};
        use crate::tables::memory_payload::{put_text, ArtifactReader};

        let (_dir, db, id) = fixture();
        let keys = keys();
        let text = "Alice visited Zürich and Paris.";
        let txn = db.write_txn().unwrap();
        put_text(&txn, Some(&keys), scope(), id, text.as_bytes()).unwrap();
        txn.commit().unwrap();
        let span = SourceSpan::locate(text, "Zürich").unwrap();
        let statement_id = StatementId::from_bytes([0x65; 16]);
        let question = "Where did Alice go?";
        let other_span = SourceSpan::locate(text, "Paris").unwrap();
        let other_id = StatementId::from_bytes([0x66; 16]);
        let make_derivation = |span, linked_id| {
            let statements = [(statement_id, span), (other_id, other_span)]
                .into_iter()
                .map(|(id, span)| {
                    DerivedStatement::question(id, question.into(), span, ExtractorId::default())
                        .unwrap()
                })
                .collect();
            let graph = DerivedGraph::new(vec![], statements, vec![])
                .unwrap()
                .with_questions(vec![
                    ArtifactQuestion {
                        ordinal: 0,
                        source: ArtifactQuestionSource::Hyde,
                        text: "Who travelled?".into(),
                        answer: None,
                    },
                    ArtifactQuestion {
                        ordinal: 1,
                        source: ArtifactQuestionSource::Turn,
                        text: question.into(),
                        answer: Some(ArtifactQuestionAnswer::new(span, linked_id)),
                    },
                    ArtifactQuestion {
                        ordinal: 2,
                        source: ArtifactQuestionSource::Turn,
                        text: question.into(),
                        answer: Some(ArtifactQuestionAnswer::new(other_span, other_id)),
                    },
                ])
                .unwrap();
            let derivation = extraction(id, graph);
            let sealed = derivation.seal_body(&keys).unwrap();
            SpaceDerivation::open(
                derivation.identity(),
                derivation.namespace(),
                derivation.origin(),
                derivation.subject(),
                derivation.derived_at_unix_nanos(),
                &sealed,
                &keys,
            )
            .unwrap()
        };

        let read = || {
            let txn = db.read_txn().unwrap();
            let reader = ArtifactReader::open(&txn, Some(&keys), scope()).unwrap();
            let revision = reader.questions_revision(id).unwrap();
            let page = reader.section(id, ArtifactSection::Questions, 64).unwrap();
            (revision, page)
        };
        for invalid in [
            make_derivation(span.shift(text.len()).unwrap(), statement_id),
            make_derivation(span, StatementId::from_bytes([0x67; 16])),
        ] {
            assert!(matches!(
                commit(&db, &invalid, 2),
                Err(SpaceDerivationError::Invalid(
                    SpaceDerivationInvalid::ArtifactQuestion { ordinal: 1 }
                ))
            ));
            assert!(matches!(read(), (None, None)));
            assert_eq!(len(&db, DERIVED_SOURCES), 0);
            assert_eq!(statement_len(&db), 0);
            assert_eq!(len(&db, RECEIPTS), 0);
            assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 1);
        }

        let valid = make_derivation(span, statement_id);
        let committed = commit(&db, &valid, 3).unwrap();
        assert!(matches!(
            committed.outcome(),
            SpaceDerivationOutcome::Applied(_)
        ));
        let assert_committed = || {
            let (revision, page) = read();
            assert_eq!(revision, Some(3));
            let page = page.unwrap();
            assert_eq!(page.total, 3);
            let ArtifactSectionData::Questions(questions) = page.data else {
                panic!("expected Questions section");
            };
            assert_eq!(questions.len(), 3);
            assert!(matches!(questions[0].source, ArtifactQuestionSource::Hyde));
            assert_eq!(questions[0].answer, None);
            assert_eq!(questions[1].ordinal, 1);
            assert_eq!(questions[1].text, question);
            assert!(matches!(questions[1].source, ArtifactQuestionSource::Turn));
            let answer = questions[1].answer.unwrap();
            assert_eq!(answer.span().byte_range(), 14..21);
            assert_eq!(answer.span().text(text), Some("Zürich"));
            assert_eq!(answer.statement_id(), statement_id);
            assert_eq!(questions[2].ordinal, 2);
            assert_eq!(questions[2].text, question);
            assert!(matches!(questions[2].source, ArtifactQuestionSource::Turn));
            let other_answer = questions[2].answer.unwrap();
            assert_eq!(other_answer.span().text(text), Some("Paris"));
            assert_eq!(other_answer.statement_id(), other_id);
            let txn = db.read_txn().unwrap();
            assert_eq!(
                read_space_search_documents(&txn, scope(), id).unwrap(),
                vec![statement_id, other_id]
            );
            assert_eq!(statement_len(&db), 2);
            assert_eq!(len(&db, RECEIPTS), 1);
            assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);
        };
        assert_committed();
        let replay = commit(&db, &valid, 4).unwrap();
        assert!(matches!(
            replay.outcome(),
            SpaceDerivationOutcome::ExactRepeat(_)
        ));
        assert_committed();

        let (_, page) = read();
        let mut stored = serde_json::to_value(page.unwrap().data).unwrap();
        stored["Questions"][1]["answer"]["span"] = serde_json::json!({"start": 21, "end": 14});
        let error = serde_json::from_value::<ArtifactSectionData>(stored).unwrap_err();
        assert!(error
            .to_string()
            .contains("source span starts at 21 after its end at 14"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_question_settlement() {
        use crate::tables::memory_artifacts::{ArtifactSection, ArtifactSectionData};
        use crate::tables::memory_payload::ArtifactReader;
        use crate::{hype_has_vectors, hype_vector_put, AidsCache, MetadataDb};

        let (dir, db, first) = fixture();
        let retry = memory(2);
        seed_memory(&db, retry, Some(SUBJECT));
        let txn = db.write_txn().unwrap();
        crate::space_settlement::initialize_settlement(&txn).unwrap();
        admit_memory_write(&txn, retry, Lsn(1), 0, AT).unwrap();
        txn.commit().unwrap();

        let keys = keys();
        let read_questions = |db: &MetadataDb, id| {
            let txn = db.read_txn().unwrap();
            let reader = ArtifactReader::open(&txn, Some(&keys), scope()).unwrap();
            let revision = reader.questions_revision(id).unwrap();
            let questions = reader
                .section(id, ArtifactSection::Questions, 64)
                .unwrap()
                .map(|page| {
                    let ArtifactSectionData::Questions(questions) = page.data else {
                        panic!("expected Questions section");
                    };
                    assert_eq!(page.total, questions.len());
                    serde_json::to_value(questions).unwrap()
                });
            (revision, questions)
        };
        let with_question = |id, text: &str| {
            let questions = vec![ArtifactQuestion {
                ordinal: 0,
                source: ArtifactQuestionSource::Hyde,
                text: text.into(),
                answer: None,
            }];
            let expected = serde_json::to_value(&questions).unwrap();
            let graph = DerivedGraph::new(vec![], vec![], vec![])
                .unwrap()
                .with_questions(questions)
                .unwrap();
            (extraction(id, graph), expected)
        };

        let (original, original_questions) = with_question(first, "Where did Alice go?");
        let applied = commit(&db, &original, 2).unwrap();
        assert!(matches!(
            applied.outcome(),
            SpaceDerivationOutcome::Applied(_)
        ));
        assert_eq!(
            read_questions(&db, first),
            (Some(2), Some(original_questions.clone()))
        );
        let replay = commit(&db, &original, 3).unwrap();
        assert_eq!(
            replay.outcome(),
            &SpaceDerivationOutcome::ExactRepeat(*applied.outcome().receipt())
        );
        assert_eq!(
            read_questions(&db, first),
            (Some(2), Some(original_questions))
        );
        assert_eq!(len(&db, RECEIPTS), 1);

        let abandoned = SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction { memory_id: retry },
            Some(SUBJECT),
            SessionId(4),
            AT,
            DerivationSettlement::Abandoned {
                cause: FailureCause::PermanentProviderFailure,
                reason: "permanent provider failure".into(),
            },
        )
        .unwrap();
        let applied = commit(&db, &abandoned, 4).unwrap();
        assert!(matches!(
            applied.outcome(),
            SpaceDerivationOutcome::Applied(_)
        ));
        assert_eq!(read_questions(&db, retry), (None, None));
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);

        let txn = db.write_txn().unwrap();
        let queued =
            MetadataDb::apply_positioned_reextract(&txn, scope(), retry, WriteKey::new(5, 0), AT)
                .unwrap();
        let DerivationRequeueOutcome::Selected(queued) = queued else {
            panic!("expected the failed memory to be queued");
        };
        assert_eq!(queued.newly_queued, vec![retry]);
        txn.commit().unwrap();

        let aids_path = dir.path().join(crate::AIDS_CACHE_FILE);
        let aids = AidsCache::open(&aids_path).unwrap();
        let mut vector = [0.0; brain_core::VECTOR_DIM];
        vector[0] = 1.0;
        let txn = aids.write_txn().unwrap();
        hype_vector_put(&txn, retry, 4, 0, &vector).unwrap();
        txn.commit().unwrap();

        let (rerun, retry_questions) = with_question(retry, "When did Alice return?");
        let applied = commit(&db, &rerun, 6).unwrap();
        assert!(matches!(
            applied.outcome(),
            SpaceDerivationOutcome::Applied(_)
        ));
        assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);

        // Recovery opens the committed section before its vectors are published.
        drop(db);
        drop(aids);
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let aids = AidsCache::open(&aids_path).unwrap();
        let (revision, questions) = read_questions(&db, retry);
        assert_eq!(revision, Some(6));
        assert_eq!(questions, Some(retry_questions));
        let revision = revision.unwrap();
        let txn = aids.read_txn().unwrap();
        assert!(hype_has_vectors(&txn, retry, 4).unwrap());
        assert!(!hype_has_vectors(&txn, retry, revision).unwrap());
        drop(txn);

        let txn = aids.write_txn().unwrap();
        hype_vector_put(&txn, retry, revision, 0, &vector).unwrap();
        txn.commit().unwrap();
        let txn = aids.read_txn().unwrap();
        assert!(hype_has_vectors(&txn, retry, revision).unwrap());
        assert!(!hype_has_vectors(&txn, retry, 4).unwrap());
    }

    #[test]
    fn space_derivation_replay_adds_no_mention() {
        let (_dir, db, first) = fixture();
        let alice = EntityId::from_bytes([0x41; 16]);
        commit(&db, &alice_mention(first, 0x41, AT), 2).unwrap();
        let second = memory(2);
        seed_memory(&db, second, Some(SUBJECT));
        let record = alice_mention(second, 0x44, AT + 5);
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
        let alice = EntityId::from_bytes([0x41; 16]);
        commit(&db, &alice_mention(first, 0x41, AT), 2).unwrap();
        let forgotten = memory(2);
        seed_memory(&db, forgotten, Some(SUBJECT));
        let txn = db.write_txn().unwrap();
        {
            let mut table = txn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = table
                .get(&forgotten.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            row.set_flag(crate::tables::memory::flags::ACTIVE, false);
            table.insert(&forgotten.to_be_bytes(), row).unwrap();
        }
        txn.commit().unwrap();
        let before = mention_aggregates(&db, alice);
        let applied = commit(&db, &alice_mention(forgotten, 0x44, AT + 5), 3).unwrap();
        assert!(matches!(
            applied.outcome(),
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
        let extracted = extraction(
            memory(1),
            DerivedGraph::new(
                vec![entity(0x47, "acme:Spaceship", "Rocinante")],
                vec![],
                vec![],
            )
            .unwrap(),
        );
        let applied = commit(&db, &extracted, 4).unwrap();
        let rtxn = db.read_txn().unwrap();
        let concept = crate::entity::ops::entity_identity_get(&rtxn, applied.entities()[0])
            .unwrap()
            .unwrap();
        let concept_id = crate::entity::types::entity_type_lookup_rtxn(
            &rtxn,
            TypeScope::base(NAMESPACE.raw()),
            FALLBACK_ENTITY_TYPE,
        )
        .unwrap()
        .unwrap()
        .id();
        assert_eq!(concept.entity_type(), concept_id);
    }

    fn reserved_relation(id: u8, relation_type: &str, evidence: Vec<MemoryId>) -> DerivedGraph {
        DerivedGraph::new(
            vec![
                entity(id, "brain:Person", "Alice"),
                entity(id + 1, "brain:Person", "Bob"),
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
    fn space_derivation_extraction_coins_an_undeclared_reserved_relation_type() {
        let (_dir, db, memory_id) = fixture();
        let types_before = len(&db, RELATION_TYPES_TABLE);
        let extracted = extraction(
            memory_id,
            reserved_relation(0x91, "brain:mentored_by", Vec::new()),
        );
        let applied = commit(&db, &extracted, 2).unwrap();
        assert_eq!(len(&db, RELATION_TYPES_TABLE), types_before + 1);
        let wtxn = db.write_txn().unwrap();
        let coined = crate::relation::types::relation_type_id_by_qname(
            &wtxn,
            DeclScope::space(SYSTEM_SCHEMA_NAMESPACE, identity().space().into()),
            "mentored_by",
        )
        .unwrap()
        .unwrap();
        assert!(
            crate::relation::types::relation_type_system_declared(&wtxn, "mentored_by")
                .unwrap()
                .is_none(),
            "a coined type is not a system declaration"
        );
        drop(wtxn);
        assert_eq!(relation_type_of(&db, applied.relations()[0]), coined);
    }

    #[cfg(not(miri))]
    #[test]
    fn memories_history_apply_derivation() {
        use crate::relation::ops::relation_before_image;
        use crate::relation::types::relation_type_intern;
        use crate::schema::predicate::{predicate_intern, ObjectConstraint};
        use crate::space_history::{initialize_history, HistorySnapshot};
        use crate::space_related::{related_page, RelatedGroup};
        use std::num::NonZeroUsize;

        let (dir, db, memory_id) = fixture();
        for slot in 2..=10 {
            seed_memory(&db, memory(slot), Some(SUBJECT));
        }
        let txn = db.write_txn().unwrap();
        initialize_history(&txn).unwrap();
        crate::space_related::initialize_related(&txn).unwrap();
        let declaration = DeclScope::space("acme", identity().space().into());
        predicate_intern(
            &txn,
            declaration,
            "works_at",
            Some(StatementKind::Fact),
            ObjectConstraint::entity(0),
            1,
            "",
            true,
            AT,
        )
        .unwrap();
        relation_type_intern(
            &txn,
            declaration,
            "mentors",
            None,
            None,
            brain_core::Cardinality::ManyToOne,
            false,
            1,
            "",
            AT,
        )
        .unwrap();
        txn.commit().unwrap();

        let read = |db: &crate::MetadataDb, memory| {
            let snapshot = db.read_txn().unwrap();
            HistorySnapshot::open(&snapshot, db.history_retention(), AT + 3)
                .unwrap()
                .page(memory, None, NonZeroUsize::new(10).unwrap())
                .unwrap()
                .items
        };
        let commit = |db: &crate::MetadataDb, members: &[SpaceDerivation], lsn| {
            commit_space_derivations(
                db.statement_write_txn().unwrap(),
                members,
                &keys(),
                Lsn(lsn),
            )
        };
        let missing = memory(11);
        let refused = [
            extraction(memory_id, graph()),
            request(reserved_relation(0x84, "acme:mentors", vec![missing]), 2),
        ];
        assert!(matches!(
            commit(&db, &refused, 8),
            Err(SpaceDerivationError::EvidenceNotFound(id)) if id == missing
        ));
        assert!(read(&db, memory_id).is_empty());
        assert_eq!(len(&db, RECEIPTS), 0);
        assert!(
            crate::space_related::purge_fixture::row_counts(&db.read_txn().unwrap())
                .iter()
                .all(|(_, count)| *count == 0)
        );

        let batch = [
            extraction(memory_id, graph()),
            request(
                reserved_relation(0x84, "acme:mentors", vec![memory_id, memory(2)]),
                2,
            ),
        ];
        let applied = commit(&db, &batch, 9).unwrap();
        let expected = [
            HistoryChange::FactAdded([0x51; 16]),
            HistoryChange::RelationAdded(applied[0].relations()[0].to_bytes()),
            HistoryChange::RelationAdded(applied[1].relations()[0].to_bytes()),
        ];
        let path = dir.path().join("records.redb");
        drop(db);
        let db = crate::MetadataDb::open(path).unwrap();
        let entries = read(&db, memory_id);
        assert_eq!(entries.len(), expected.len());
        for (ordinal, (entry, change)) in entries.iter().zip(expected).enumerate() {
            assert_eq!(entry.position.parts(), (AT, 9, ordinal as u32));
            assert_eq!(entry.event.change, change);
        }
        let snapshot = db.read_txn().unwrap();
        let related = related_page(
            &snapshot,
            scope(),
            memory_id,
            RelatedGroup::SharedRelation,
            5,
            None,
        )
        .unwrap();
        assert_eq!(related.count, 1);
        assert_eq!(related.items[0].memory, memory(2));

        let repeat = commit(&db, &batch, 12).unwrap();
        assert!(repeat
            .iter()
            .all(|member| matches!(member.outcome(), SpaceDerivationOutcome::ExactRepeat(_))));
        assert_eq!(read(&db, memory_id), entries);

        let old_relation = applied[1].relations()[0];
        let before = relation_before_image(
            old_relation,
            &snapshot
                .open_table(RELATION_METADATA_TABLE)
                .unwrap()
                .get(&old_relation.to_bytes())
                .unwrap()
                .unwrap()
                .value(),
        )
        .unwrap();
        assert_eq!(before.valid_to, None);
        assert_eq!(before.superseded_by, None);
        drop(snapshot);

        let employee = DerivedNode::Existing(applied[0].entities()[0]);
        let employer = DerivedNode::Existing(applied[0].entities()[1]);
        let mentor = DerivedNode::Existing(applied[1].entities()[0]);
        let prior_mentee = DerivedNode::Existing(applied[1].entities()[1]);
        let relation = |id, target| {
            DerivedRelation::new(
                RelationId::from_bytes([id; 16]),
                qn("acme:mentors"),
                mentor,
                target,
                0.7,
                ExtractorId::default(),
                Vec::new(),
                Some(AT + 1),
                None,
            )
            .unwrap()
        };
        let new_fact = StatementId::from_bytes([0x53; 16]);
        let new_employer = DerivedObject::Node(prior_mentee);
        let replacement = DerivedGraph::new(
            vec![],
            vec![DerivedStatement::new(
                new_fact,
                StatementKind::Fact,
                employee,
                qn("acme:works_at"),
                new_employer.clone(),
                0.8,
                ExtractorId::from(3),
                true,
                None,
            )
            .unwrap()],
            vec![relation(0x87, employer)],
        )
        .unwrap();
        let mut replacement = extraction(memory(3), replacement);
        replacement.derived_at_unix_nanos = AT + 1;
        let applied = commit(&db, &[replacement], 13).unwrap();
        let successor = applied[0].relations()[0];
        let expected = [
            HistoryChange::FactSuperseded([0x51; 16]),
            HistoryChange::RelationSuperseded(before),
        ];
        let history = read(&db, memory_id);
        assert_eq!(&history[..entries.len()], entries.as_slice());
        assert_eq!(history.len(), entries.len() + expected.len());
        for (ordinal, (entry, change)) in history[entries.len()..].iter().zip(expected).enumerate()
        {
            assert_eq!(entry.position.parts(), (AT + 1, 13, ordinal as u32));
            assert_eq!(entry.event.change, change);
            assert_eq!(entry.event.by_memory, Some(memory(3)));
        }
        assert_eq!(
            read(&db, memory(2)).last().unwrap().event.change,
            HistoryChange::RelationSuperseded(before),
        );
        let snapshot = db.read_txn().unwrap();
        for memory in [memory_id, memory(2)] {
            assert_eq!(
                related_page(
                    &snapshot,
                    scope(),
                    memory,
                    RelatedGroup::SharedRelation,
                    5,
                    None
                )
                .unwrap()
                .count,
                0,
            );
        }
        drop(snapshot);

        let retract = DerivedGraph::new(vec![], vec![], vec![])
            .unwrap()
            .with_retractions(vec![DerivedRetraction::new(
                employee,
                qn("acme:works_at"),
                new_employer,
            )
            .unwrap()])
            .unwrap();
        let mut retract = extraction(memory(4), retract);
        retract.derived_at_unix_nanos = AT + 2;
        commit(&db, &[retract], 14).unwrap();
        let replacement_history = read(&db, memory(3));
        assert_eq!(replacement_history.len(), 3);
        let retracted = &replacement_history[2];
        assert_eq!(retracted.position.parts(), (AT + 2, 14, 0));
        assert_eq!(retracted.event.by_memory, Some(memory(4)));
        assert!(matches!(
            &retracted.event.change,
            HistoryChange::FactRetracted(image) if image.id == new_fact.to_bytes()
        ));

        let txn = db.write_txn().unwrap();
        txn.open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .remove(&successor.to_bytes())
            .unwrap()
            .expect("successor sidecar");
        txn.commit().unwrap();

        let refused = [
            extraction(
                memory(5),
                DerivedGraph::new(
                    vec![],
                    vec![DerivedStatement::new(
                        StatementId::from_bytes([0x54; 16]),
                        StatementKind::Fact,
                        employee,
                        qn("acme:works_at"),
                        DerivedObject::Node(employer),
                        0.8,
                        ExtractorId::from(3),
                        true,
                        None,
                    )
                    .unwrap()],
                    vec![],
                )
                .unwrap(),
            ),
            extraction(
                memory(6),
                DerivedGraph::new(vec![], vec![], vec![relation(0x88, prior_mentee)]).unwrap(),
            ),
        ];
        let receipts = len(&db, RECEIPTS);
        let relations = len(&db, RELATION_METADATA_TABLE);
        assert!(matches!(
            commit(&db, &refused, 15),
            Err(SpaceDerivationError::Relation(RelationOpError::NotFound(id))) if id == successor
        ));
        assert_eq!(read(&db, memory(3)), replacement_history);
        assert!(read(&db, memory(5)).is_empty());
        assert!(read(&db, memory(6)).is_empty());
        assert_eq!(len(&db, RECEIPTS), receipts);
        assert_eq!(len(&db, RELATION_METADATA_TABLE), relations);
    }

    #[test]
    fn space_derivation_missing_evidence_commits_nothing() {
        let (_dir, db, _memory_id) = fixture();
        let missing = memory(40);
        let relation_graph = DerivedGraph::new(
            vec![
                entity(0x41, "brain:Person", "Alice"),
                entity(0x42, "brain:Person", "Bob"),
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
        let derivation = extraction(memory_id, graph());
        assert!(matches!(
            commit(&db, &derivation, 0),
            Err(SpaceDerivationError::MissingLsn)
        ));
        seed_memory(&db, memory(2), Some(SUBJECT));
        commit(&db, &derivation, 2).unwrap();
        let reused = extraction(memory(2), graph());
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
                cause: FailureCause::InvalidData,
                reason: "x".into(),
            },
        )
        .unwrap();
        assert!(matches!(
            commit(&db, &foreign, 4),
            Err(SpaceDerivationError::Corruption(
                SpaceDerivationCorruption::WrongOwner
            ))
        ));
    }

    fn dump<K, V>(rtxn: &ReadTransaction, table: TableDefinition<K, V>) -> (String, Vec<String>)
    where
        K: redb::Key + 'static,
        V: redb::Value + 'static,
        for<'a> K::SelfType<'a>: std::fmt::Debug,
        for<'a> V::SelfType<'a>: std::fmt::Debug,
    {
        use redb::TableHandle as _;
        (
            table.name().to_owned(),
            dump_open_table(rtxn.open_table(table)),
        )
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

    fn rows(db: &crate::MetadataDb) -> Vec<(String, Vec<String>)> {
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
            (
                "statements".to_owned(),
                dump_open_table(r.open_statement_rows()),
            ),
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
        {
            let db = crate::MetadataDb::open(&first_path).unwrap();
            seed_memory(&db, memory(1), Some(SUBJECT));
        }
        std::fs::copy(&first_path, &second_path).unwrap();
        let first = crate::MetadataDb::open(&first_path).unwrap();
        let second = crate::MetadataDb::open(&second_path).unwrap();
        assert_eq!(rows(&first), rows(&second));
        let derivation = extraction(memory(1), graph());
        let a = commit(&first, &derivation, 21).unwrap();
        let b = commit(&second, &derivation, 21).unwrap();
        assert_eq!(a, b);
        assert_relation_document_row(&first.read_txn().unwrap(), memory(1));
        assert_relation_document_row(&second.read_txn().unwrap(), memory(1));
        let (left, right) = (rows(&first), rows(&second));
        use redb::TableHandle as _;
        for (name, expected) in [
            (ENTITIES_TABLE.name(), 2),
            ("statements", 3),
            (RELATION_METADATA_TABLE.name(), 1),
        ] {
            let (_, table_rows) = left
                .iter()
                .find(|(table_name, _)| table_name == name)
                .unwrap_or_else(|| panic!("missing snapshot for {name}"));
            assert_eq!(table_rows.len(), expected, "{name}");
        }
        assert_eq!(left, right);
    }

    mod hardening {
        use super::*;

        fn rows(db: &crate::MetadataDb) -> Vec<Vec<String>> {
            super::rows(db).into_iter().map(|(_, rows)| rows).collect()
        }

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
                qn("brain:Person"),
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
                &sealed,
                &keys(),
            )
            .unwrap()
        }

        fn forget(db: &crate::MetadataDb, id: MemoryId) {
            let txn = db.write_txn().unwrap();
            {
                let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
                let mut row = memories.get(&id.to_be_bytes()).unwrap().unwrap().value();
                row.set_flag(crate::tables::memory::flags::ACTIVE, false);
                row.set_flag(crate::tables::memory::flags::HARD_FORGOTTEN, true);
                memories.insert(&id.to_be_bytes(), row).unwrap();
            }
            txn.commit().unwrap();
        }

        fn abandoned(memory_id: MemoryId, reason: &str) -> SpaceDerivation {
            derivation(
                DerivationOrigin::Extraction { memory_id },
                Some(SUBJECT),
                SessionId(4),
                AT,
                DerivationSettlement::Abandoned {
                    cause: FailureCause::InvalidData,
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
            let record = extraction(memory(1), full);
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
                    qn("brain:Person"),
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
                        cause: FailureCause::InvalidData,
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
            assert!(matches!(reason(""), Err(I::EmptyReason)));
            assert!(matches!(reason("  "), Err(I::EmptyText)));
        }

        #[test]
        fn space_derivation_confidence_bounds() {
            let entity = |c: f32| {
                DerivedEntity::new(
                    EntityId::from_bytes([1; 16]),
                    qn("brain:Person"),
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
            let opened = seal_open(&extraction(memory(1), graph));
            let DerivationSettlement::Graph(graph) = opened.settlement() else {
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
                    qn("brain:Person"),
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
            assert!(matches!(
                statement(StatementKind::Event, None),
                Err(I::EventWithoutTime)
            ));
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

        /// Seals a one-statement extraction record of `kind` and opens it again.
        fn kind_round_trip(
            kind: StatementKind,
        ) -> Option<(
            SpaceDerivation,
            Result<SpaceDerivation, SpaceDerivationError>,
        )> {
            let at = (kind == StatementKind::Event).then_some(AT - 1);
            let statement = DerivedStatement::new(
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
            .ok()?;
            let record = extraction(
                memory(1),
                DerivedGraph::new(vec![], vec![statement], vec![]).unwrap(),
            );
            let sealed = record.seal_body(&keys()).unwrap();
            let opened = SpaceDerivation::open(
                identity(),
                NAMESPACE,
                record.origin(),
                record.subject(),
                AT,
                &sealed,
                &keys(),
            );
            Some((record, opened))
        }

        #[test]
        fn space_derivation_every_canonical_statement_kind_round_trips() {
            for byte in 0..=u8::MAX {
                let kind = StatementKind::from_u8(byte);
                let (record, opened) = kind_round_trip(kind).unwrap();
                assert!(
                    matches!(&opened, Ok(o) if *o == record),
                    "{kind:?} reopened as {opened:?}"
                );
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
                assert!(kind_round_trip(StatementKind::Custom(byte)).is_none());
            }
        }

        #[test]
        fn space_derivation_entity_nodes_require_a_subject() {
            let ex = DerivationOrigin::Extraction {
                memory_id: memory(1),
            };
            let without_subject = |graph: DerivedGraph| {
                derivation(
                    ex,
                    None,
                    SessionId(1),
                    AT,
                    DerivationSettlement::Graph(graph),
                )
            };
            let refused = [
                DerivedGraph::new(vec![entity_n(0)], vec![], vec![]).unwrap(),
                DerivedGraph::new(
                    vec![],
                    vec![],
                    vec![relation_between([3; 16], existing(4), existing(5))],
                )
                .unwrap(),
                DerivedGraph::new(
                    vec![],
                    vec![node_statement([2; 16], existing(4), text("x"))],
                    vec![],
                )
                .unwrap(),
                DerivedGraph::new(
                    vec![],
                    vec![memory_statement([2; 16], DerivedObject::Node(existing(4)))],
                    vec![],
                )
                .unwrap(),
            ];
            for graph in refused {
                assert!(matches!(without_subject(graph), Err(I::SubjectRequired)));
            }
            assert!(without_subject(DerivedGraph::new(vec![], vec![], vec![]).unwrap()).is_ok());
            assert!(without_subject(
                DerivedGraph::new(vec![], vec![memory_statement([2; 16], text("x"))], vec![])
                    .unwrap()
            )
            .is_ok());

            let request = DerivationOrigin::Request {
                request_id: RequestId(uuid::Uuid::from_bytes([0x73; 16])),
                request_digest: [0x73; 32],
            };
            let requested = |graph: DerivedGraph| {
                derivation(
                    request,
                    None,
                    SessionId(1),
                    AT,
                    DerivationSettlement::Graph(graph),
                )
            };
            assert!(
                requested(DerivedGraph::new(vec![entity_n(0)], vec![], vec![]).unwrap()).is_ok(),
                "a requested entity is the space's own name and needs no subject"
            );
            assert!(matches!(
                requested(
                    DerivedGraph::new(
                        vec![],
                        vec![],
                        vec![relation_between([3; 16], existing(4), existing(5))],
                    )
                    .unwrap()
                ),
                Err(I::SubjectRequired)
            ));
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
            let record = extraction(memory_id, graph());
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
        fn space_derivation_same_origin_with_another_body_is_conflicting() {
            let (_dir, db, memory_id) = fixture();
            let ex = DerivationOrigin::Extraction { memory_id };
            let record = extraction(memory_id, graph());
            commit(&db, &record, 9).unwrap();
            let before = rows(&db);
            let g = || DerivationSettlement::Graph(graph());
            let conflicting = [
                derivation(ex, Some(SUBJECT), SessionId(5), AT, g()).unwrap(),
                derivation(ex, Some(SUBJECT), SessionId(4), AT + 1, g()).unwrap(),
                abandoned(memory_id, "late failure"),
                derivation(
                    ex,
                    Some(SUBJECT),
                    SessionId(4),
                    AT,
                    DerivationSettlement::Graph(DerivedGraph::new(vec![], vec![], vec![]).unwrap()),
                )
                .unwrap(),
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

            let entity_only = || {
                DerivedGraph::new(
                    vec![entity(0x45, "acme:Person", "Bob Smith")],
                    vec![],
                    vec![],
                )
                .unwrap()
            };
            commit(&db, &request(entity_only(), 1), 12).unwrap();
            let before = rows(&db);
            assert!(matches!(
                commit(&db, &request(entity_only(), 2), 13),
                Err(SpaceDerivationError::Corruption(
                    SpaceDerivationCorruption::ConflictingRepeat
                ))
            ));
            assert_eq!(rows(&db), before);
        }

        #[test]
        fn space_derivation_forgotten_memory_is_stale_and_settles_its_queue_row() {
            let (_dir, db, memory_id) = fixture();
            forget(&db, memory_id);
            assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 1);
            let before = rows(&db);
            let record = extraction(memory_id, graph());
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
                commit(&db, &extraction(orphan, graph()), 5).unwrap().outcome(),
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
            let (_dir, db, memory_id) = fixture();
            commit(&db, &extraction(memory_id, graph()), 2).unwrap();
            seed_memory(&db, memory(2), Some(SUBJECT));
            let before = rows(&db);
            let carol = || entity(0x49, "brain:Person", "Carol Danvers");
            let taken_statement = DerivedGraph::new(
                vec![carol()],
                vec![node_statement(
                    [0x51; 16],
                    DerivedNode::Derived(0),
                    text("pilot"),
                )],
                vec![],
            )
            .unwrap();
            let taken_relation = DerivedGraph::new(
                vec![carol()],
                vec![],
                vec![relation_between(
                    [0x61; 16],
                    DerivedNode::Derived(0),
                    DerivedNode::Existing(EntityId::from_bytes([0x41; 16])),
                )],
            )
            .unwrap();
            for graph in [taken_statement, taken_relation] {
                assert!(matches!(
                    commit(&db, &extraction(memory(2), graph), 3),
                    Err(SpaceDerivationError::Corruption(
                        SpaceDerivationCorruption::IdTaken
                    ))
                ));
                assert_eq!(rows(&db), before);
            }
        }

        #[test]
        fn space_derivation_failed_apply_commits_nothing() {
            let (_dir, db, memory_id) = fixture();
            let before = rows(&db);
            let refuse = |record: &SpaceDerivation, lsn| {
                let error = commit(&db, record, lsn).unwrap_err();
                assert_eq!(rows(&db), before, "{error}");
                error
            };

            // The first entity is written inside the transaction before the
            // second one's undeclared type refuses the record.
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
                refuse(&extraction(memory_id, graph()), 0),
                SpaceDerivationError::MissingLsn
            ));
            let foreign = derivation(
                DerivationOrigin::Extraction { memory_id },
                Some(SubjectId::from_bytes([0x23; 16])),
                SessionId(4),
                AT,
                DerivationSettlement::Graph(graph()),
            )
            .unwrap();
            assert!(matches!(
                refuse(&foreign, 3),
                SpaceDerivationError::Corruption(SpaceDerivationCorruption::WrongOwner)
            ));
            let missing_entity = extraction(
                memory_id,
                DerivedGraph::new(
                    vec![entity_n(0)],
                    vec![],
                    vec![relation_between(
                        [3; 16],
                        DerivedNode::Derived(0),
                        existing(0x77),
                    )],
                )
                .unwrap(),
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
            let record = extraction(memory(1), graph());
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

    mod batch;
    mod corrections;
    mod liveness;
}
