//! The extractor's port to the exact-space owner, and the mapping from one
//! memory's extracted items to the graph its derivation record carries.
//!
//! The owner reads the pending queue of a space generation, and commits the
//! derivations of up to [`MAX_DERIVATIONS_PER_RECORD`] memories per batch.
//! Every LLM and pipeline step runs between those calls, so the owner is
//! never held while a model or classifier works.
//!
//! Before a commit, the planned entities of a memory are searched against
//! the space's snapshot through [`SpaceDerivationPort::candidates`], so the
//! record carries each entity's attach or merge-proposal decision.
//!
//! [`MAX_DERIVATIONS_PER_RECORD`]: brain_metadata::MAX_DERIVATIONS_PER_RECORD

use std::collections::HashMap;

use brain_storage::wal::payload::QuestionPublicationSettlementOutcome;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;

use brain_core::{
    EntityId, ExtractorId, MemoryId, MemoryKind, NamespaceId, RelationId, SessionId, SpaceId,
    StatementId, StatementKind, SubjectId,
};
use brain_extractors::llm::LlmExtractor;
use brain_extractors::{ExtractedItem, RelationMention, StatementMention};
use brain_metadata::entity::FuzzyVerdict;
use brain_metadata::space_schema::{PredicateDecl, SpaceSchemaDecls};
use brain_metadata::tables::memory_artifacts::{
    ArtifactQuestion, ArtifactQuestionAnswer, ArtifactQuestionSource,
};
use brain_metadata::{
    normalize_name, ClaimRoles, DerivationSettlement, DerivedCounts, DerivedEntity, DerivedGraph,
    DerivedNode, DerivedObject, DerivedRelation, DerivedRetraction, DerivedStatement,
    QualifiedName, SpaceStatementDocument, MAX_ARTIFACT_QUESTION_BYTES, MAX_DERIVED_ENTITIES,
    MAX_DERIVED_QUESTIONS, MAX_DERIVED_RELATIONS, MAX_DERIVED_RETRACTIONS, MAX_DERIVED_STATEMENTS,
    MAX_DERIVED_TEXT_BYTES,
};

use super::extractor::{statement_subject_mintable, RETRACT_MIN_CONFIDENCE};

pub type PortFuture<'a, T> =
    Pin<Box<dyn Future<Output = Result<T, SpaceDerivationPortError>> + 'a>>;

/// Maximum cached hint targets per call, with up to one additional durable target.
pub const SPACE_TARGETS_PER_CYCLE: usize = 2;

/// The entity type a statement or relation endpoint takes when no extracted
/// entity mention names it.
const CONCEPT_TYPE: &str = "brain:Concept";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpaceDerivationTarget {
    namespace: NamespaceId,
    space: SpaceId,
}

impl SpaceDerivationTarget {
    pub const fn new(namespace: NamespaceId, space: SpaceId) -> Self {
        Self { namespace, space }
    }

    pub const fn namespace(self) -> NamespaceId {
        self.namespace
    }

    pub const fn space(self) -> SpaceId {
        self.space
    }
}

/// One queued memory of a space generation. Only active memories carry pipeline input.
/// A stale entry can supply its memory ID and cannot be planned for extraction.
#[derive(Clone, Debug)]
pub struct SpaceDerivationInput {
    memory_id: MemoryId,
    active: Option<ActiveDerivationInput>,
}

#[derive(Clone, Debug)]
struct ActiveDerivationInput {
    speaker: Option<String>,
    text: Arc<str>,
    namespace_name: String,
    session_id: SessionId,
    kind: MemoryKind,
    subject: Option<SubjectId>,
    created_at_unix_nanos: u64,
    occurred_at_unix_nanos: Option<u64>,
}

impl SpaceDerivationInput {
    /// Maximum number of memory IDs in one tracked load.
    pub const MAX_TRACKED_IDS: usize = 1_024;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        memory_id: MemoryId,
        text: Arc<str>,
        namespace_name: String,
        session_id: SessionId,
        kind: MemoryKind,
        subject: Option<SubjectId>,
        created_at_unix_nanos: u64,
        occurred_at_unix_nanos: Option<u64>,
    ) -> Self {
        Self {
            memory_id,
            active: Some(ActiveDerivationInput {
                speaker: None,
                text,
                namespace_name,
                session_id,
                kind,
                subject,
                created_at_unix_nanos,
                occurred_at_unix_nanos,
            }),
        }
    }

    pub fn stale(memory_id: MemoryId) -> Self {
        Self {
            memory_id,
            active: None,
        }
    }

    pub fn is_stale(&self) -> bool {
        self.active.is_none()
    }

    pub fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    fn active(&self) -> &ActiveDerivationInput {
        self.active.as_ref().expect("pipeline input is active")
    }

    pub fn with_speaker(mut self, speaker: Option<String>) -> Self {
        self.active
            .as_mut()
            .expect("pipeline input is active")
            .speaker = speaker;
        self
    }

    pub fn speaker(&self) -> Option<&str> {
        self.active().speaker.as_deref()
    }

    pub fn text(&self) -> &Arc<str> {
        &self.active().text
    }

    pub fn namespace_name(&self) -> &str {
        &self.active().namespace_name
    }

    pub fn session_id(&self) -> SessionId {
        self.active().session_id
    }

    pub fn kind(&self) -> MemoryKind {
        self.active().kind
    }

    pub fn subject(&self) -> Option<SubjectId> {
        self.active().subject
    }

    pub fn require_contributor(&self) -> Result<SubjectId, SpaceDerivationPortError> {
        if self.is_stale() {
            return Err(SpaceDerivationPortError::Refused(
                "stale memory has no extraction input".into(),
            ));
        }
        self.subject()
            .ok_or(SpaceDerivationPortError::MissingContributor {
                memory_id: u128::from(self.memory_id()),
            })
    }

    pub fn created_at_unix_nanos(&self) -> u64 {
        self.active().created_at_unix_nanos
    }

    pub fn occurred_at_unix_nanos(&self) -> Option<u64> {
        self.active().occurred_at_unix_nanos
    }
}

/// What the owner committed for one memory: the row counts and the lexical
/// documents of its statements.
#[derive(Clone, Debug)]
pub struct SpaceDerivationCommitted {
    counts: DerivedCounts,
    documents: Vec<SpaceStatementDocument>,
}

impl SpaceDerivationCommitted {
    pub fn new(counts: DerivedCounts, documents: Vec<SpaceStatementDocument>) -> Self {
        Self { counts, documents }
    }

    pub fn counts(&self) -> DerivedCounts {
        self.counts
    }

    pub fn into_documents(self) -> Vec<SpaceStatementDocument> {
        self.documents
    }
}

/// What extraction in one space reads from that space's generation: the
/// entity-type labels its classifier may assign, the statement-kind taxonomy,
/// and the space's own schema.
///
/// A predicate or relation type the extractor names by the local name of a
/// declaration resolves to that declaration, whatever namespace it was
/// emitted under, and a declared predicate's statements carry its
/// single-valuedness. Every other name stays as emitted.
#[derive(Clone, Debug, Default)]
pub struct SpaceVocabulary {
    entity_labels: Vec<String>,
    kinds_block: String,
    schema: Option<SpaceSchemaDecls>,
}

impl SpaceVocabulary {
    /// `entity_labels` are the generation's `brain:<Name>` labels; each entity
    /// type `schema` declares joins them as `brain:<local name>`.
    pub fn new(
        mut entity_labels: Vec<String>,
        kinds_block: String,
        schema: Option<SpaceSchemaDecls>,
    ) -> Self {
        let mut known: std::collections::HashSet<String> = entity_labels.iter().cloned().collect();
        for name in schema.iter().flat_map(SpaceSchemaDecls::entity_types) {
            let label = format!("{SYSTEM_PREFIX}{}", name.local_name());
            if known.insert(label.clone()) {
                entity_labels.push(label);
            }
        }
        Self {
            entity_labels,
            kinds_block,
            schema: schema.filter(|schema| !schema.is_empty()),
        }
    }

    pub fn entity_labels(&self) -> &[String] {
        &self.entity_labels
    }

    pub fn kinds_block(&self) -> &str {
        &self.kinds_block
    }

    /// Whether the space declares a schema with at least one declaration.
    pub fn has_schema(&self) -> bool {
        self.schema.is_some()
    }

    /// The prompt block naming the space's declarations, in name order:
    /// entity types, then predicates with their kind and cardinality, then
    /// relation types with their endpoints. Empty when the space declares
    /// nothing.
    pub fn declared_block(&self) -> String {
        let Some(schema) = &self.schema else {
            return String::new();
        };
        let mut out = String::from(
            "Schema-declared vocabulary for this space — when a fact means one of these, \
             emit its EXACT qname below (it takes precedence over any `brain:` name), and \
             follow its declared kind. When the memory says a declared fact STOPPED holding, \
             emit that SAME declared predicate with the old object and \"retract\": true:\n",
        );
        let mut entity_types: Vec<&str> = schema.entity_types().map(|n| n.local_name()).collect();
        entity_types.sort_unstable();
        if !entity_types.is_empty() {
            out.push_str(
                "Entity types this space declares — type a mention with one of these labels \
                 whenever it fits, in preference to a generic built-in type:\n",
            );
            for name in entity_types {
                out.push_str("- ");
                out.push_str(SYSTEM_PREFIX);
                out.push_str(name);
                out.push('\n');
            }
        }
        let mut predicates: Vec<&PredicateDecl> = schema.predicates().collect();
        predicates.sort_unstable_by(|a, b| a.name().cmp(b.name()));
        if !predicates.is_empty() {
            out.push_str("Predicates (`qname (kind)`):\n");
            for predicate in predicates {
                out.push_str("- ");
                out.push_str(predicate.name().as_str());
                out.push_str(" (");
                out.push_str(kind_label(predicate.kind()));
                if predicate.is_stateful() {
                    out.push_str(
                        ", single-valued: a newer value replaces the old — use it for changes \
                         and updates too, e.g. \"switched to X\", \"is now X\"",
                    );
                }
                out.push_str(")\n");
            }
        }
        let mut relation_types: Vec<_> = schema.relation_types().collect();
        relation_types.sort_unstable_by(|a, b| a.name().cmp(b.name()));
        if !relation_types.is_empty() {
            out.push_str(
                "Relation types — entity-to-entity links; emit with kind \"Relation\" and \
                 object_is_entity true (`qname (from -> to)`):\n",
            );
            for relation in relation_types {
                out.push_str("- ");
                out.push_str(relation.name().as_str());
                out.push_str(" (");
                out.push_str(endpoint_label(relation.from()));
                out.push_str(" -> ");
                out.push_str(endpoint_label(relation.to()));
                out.push_str(")\n");
            }
        }
        out
    }

    /// The declared predicate whose local name `emitted` carries, if any.
    fn predicate(&self, emitted: &QualifiedName) -> Option<&PredicateDecl> {
        self.schema
            .as_ref()?
            .predicates()
            .find(|decl| decl.name().local_name() == emitted.name())
    }

    /// `emitted`, or the declared predicate its local name names.
    fn resolve_predicate(&self, emitted: QualifiedName) -> QualifiedName {
        self.predicate(&emitted)
            .and_then(|decl| QualifiedName::parse(decl.name().as_str()).ok())
            .unwrap_or(emitted)
    }

    /// `emitted`, or the declared relation type its local name names.
    fn resolve_relation_type(&self, emitted: QualifiedName) -> QualifiedName {
        self.schema
            .as_ref()
            .and_then(|schema| {
                schema
                    .relation_types()
                    .find(|decl| decl.name().local_name() == emitted.name())
            })
            .and_then(|decl| QualifiedName::parse(decl.name().as_str()).ok())
            .unwrap_or(emitted)
    }
}

/// The prefix of a system entity-type label.
const SYSTEM_PREFIX: &str = "brain:";

fn kind_label(kind: Option<StatementKind>) -> &'static str {
    match kind {
        None | Some(StatementKind::Custom(_)) => "Any",
        Some(StatementKind::Fact) => "Fact",
        Some(StatementKind::Preference) => "Preference",
        Some(StatementKind::Event) => "Event",
        Some(StatementKind::Attribute) => "Attribute",
        Some(StatementKind::Relation) => "Relation",
        Some(StatementKind::Directive) => "Directive",
    }
}

/// A relation endpoint as a prompt names it: the type's local name, or `Any`.
fn endpoint_label(endpoint: Option<&str>) -> &str {
    endpoint.map_or("Any", |name| {
        name.split_once(':').map_or(name, |(_, local)| local)
    })
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceDerivationPortError {
    /// The space's write queue admits no more work now; nothing was read or
    /// written, and the same call can be admitted after `retry_after_ms`.
    #[error("space write queue is full; retry after {retry_after_ms} ms")]
    QueueFull { retry_after_ms: u32 },
    #[error("space no longer exists")]
    SpaceGone,
    #[error("memory {memory_id:032x} is missing a derivation contributor subject")]
    MissingContributor { memory_id: u128 },
    #[error("space derivation refused: {0}")]
    Refused(String),
    #[error("space derivation unavailable: {0}")]
    Unavailable(String),
    /// The namespace has registered no credential the work needs; nothing
    /// was read or written, and the same call is refused until one is.
    #[error("space derivation needs a credential: {0}")]
    NoCredential(String),
}

/// What the owner did with one member of a derivation batch.
#[derive(Debug)]
pub enum DerivationMemberOutcome {
    Committed(SpaceDerivationCommitted),
    /// The member's derivation was refused and nothing of it was written;
    /// the other members are unaffected.
    Refused(String),
}

/// The owner settled the revision, or it no longer awaits publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuestionPublicationSettled {
    Settled,
    Stale,
}

/// The exact-space owner as the extractor sees it.
///
/// - `QueueFull` from any call means the space's write queue is full; the
///   caller ends its space work and does not reach that space again before
///   `retry_after_ms` has passed.
/// - `load` returning no input means the space's queue is drained and its
///   pending hint is cleared.
/// - `load_tracked` takes up to [`SpaceDerivationInput::MAX_TRACKED_IDS`]
///   distinct IDs, returns only those still queued in the target generation,
///   and never clears the pending hint on an empty answer.
/// - `vocabulary` answers the space's [`SpaceVocabulary`] from its published
///   generation, without holding its writer.
/// - `candidates` takes 1..=[`MAX_DERIVED_ENTITIES`] `(type, spelling)`
///   lookups of one memory by `subject`, and answers one duplicate-search
///   verdict per lookup, in order, read from one snapshot of the space
///   without holding its writer.
/// - `commit_batch` takes 1..=[`MAX_DERIVATIONS_PER_RECORD`] distinct memories
///   of one space and answers one outcome per member, in input order, for a
///   prefix of the batch. An answered member is committed or refused; the
///   unanswered members stay queued. An error commits no member.
///
/// [`MAX_DERIVATIONS_PER_RECORD`]: brain_metadata::MAX_DERIVATIONS_PER_RECORD
pub trait SpaceDerivationPort {
    /// Read up to `limit` cached hints and take one durable sweep step.
    /// The step can add one uncached target and advance the cursor on an empty
    /// page. `None` starts a sweep, `Some((namespace, Some(space)))` resumes
    /// strictly after that raw row, and `Some((namespace, None))` resumes at
    /// the next namespace.
    fn pending_spaces<'a>(
        &'a self,
        limit: NonZeroUsize,
        cursor: &'a mut Option<(NamespaceId, Option<SpaceId>)>,
    ) -> PortFuture<'a, Vec<SpaceDerivationTarget>>;
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>>;
    fn load_tracked(
        &self,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>>;
    fn vocabulary(&self, target: SpaceDerivationTarget) -> PortFuture<'_, SpaceVocabulary>;
    fn candidates(
        &self,
        target: SpaceDerivationTarget,
        subject: SubjectId,
        lookups: Vec<(QualifiedName, String)>,
    ) -> PortFuture<'_, Vec<FuzzyVerdict>>;
    /// Read the questions and their revision from one committed snapshot.
    fn committed_questions(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
    ) -> PortFuture<'_, Option<(u64, Vec<ArtifactQuestion>)>>;
    /// Page the target's pending publications after an exclusive cursor.
    fn pending_question_publications(
        &self,
        target: SpaceDerivationTarget,
        after: Option<(MemoryId, u64)>,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<(MemoryId, u64)>>;
    /// Settle a publication only while its exact revision is pending.
    fn settle_question_publication(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        revision: u64,
        outcome: QuestionPublicationSettlementOutcome,
    ) -> PortFuture<'_, QuestionPublicationSettled>;
    fn commit_batch(
        &self,
        target: SpaceDerivationTarget,
        settlements: Vec<(MemoryId, DerivationSettlement)>,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>>;
    /// Settle the still-inactive prefix of a stale batch, subject to the same
    /// bounds as a derivation batch. The first reactivated memory and the
    /// suffix stay queued for another load.
    fn commit_stale(
        &self,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>>;
}

/// A derivation graph planned from extracted items, and how many items it left out.
pub struct PlannedSpaceGraph {
    graph: DerivedGraph,
    dropped: u32,
}

impl PlannedSpaceGraph {
    pub fn into_graph(self) -> DerivedGraph {
        self.graph
    }

    /// Items left out: first-person statements and retractions, retractions
    /// below [`RETRACT_MIN_CONFIDENCE`] or of a memory-anchored subject,
    /// statements, retractions and relations with an invalid name, items with
    /// an invalid text or confidence, endpoints that name no mintable
    /// referent, entity items when the memory has no subject, and items
    /// beyond the per-record caps.
    pub fn dropped(&self) -> u32 {
        self.dropped
    }
}

/// Maps one memory's extracted items to its derivation graph; its entities
/// carry no duplicate-search verdict until [`resolve_planned_entities`].
///
/// - Entity mentions dedupe on (type, normalised surface), keeping the most
///   confident spelling. A mention with no parsable type is a
///   `brain:Concept`, unless a typed mention names the same surface.
/// - A statement or relation endpoint resolves by normalised surface to the
///   most confident mention of that surface. An unmatched endpoint becomes a
///   `brain:Concept` entity when its surface names a mintable referent, and
///   its item is dropped otherwise (a pronoun, a date, a quantity).
/// - A memory-anchored statement takes the memory as its subject.
/// - A retraction at or above [`RETRACT_MIN_CONFIDENCE`] whose subject is an
///   entity surface withdraws that cell's matching claims; its endpoints
///   resolve like a statement's. Retractions take entity slots before
///   statements and relations, at most [`MAX_DERIVED_RETRACTIONS`] by
///   descending confidence, and a repeated retraction is kept once.
/// - An Event without a time is a Fact; a time on a non-Event is ignored.
/// - Statements and relations are kept by descending confidence up to their
///   caps; their endpoints take entity slots first, and the remaining slots
///   go to the most confident unreferenced mentions.
/// - A memory requires a contributor subject.
/// - A predicate or relation type resolves through `vocabulary` to the
///   space's declaration of its local name; a declared predicate's
///   statements are single-valued exactly when the declaration is.
pub fn plan_space_graph(
    input: &SpaceDerivationInput,
    items: &[ExtractedItem],
    vocabulary: &SpaceVocabulary,
) -> Result<PlannedSpaceGraph, SpaceDerivationPortError> {
    input.require_contributor()?;
    let mut planner = Planner::new(vocabulary);
    for item in items {
        planner.offer(input.text(), input.speaker(), item);
    }
    Ok(planner.finish(input.text()))
}

struct MentionCandidate {
    entity_type: QualifiedName,
    spelling: String,
    surface: String,
    confidence: f32,
    /// False when the extractor named no parsable type and the mention took
    /// `brain:Concept`.
    typed: bool,
    order: usize,
}

enum Endpoint {
    Memory,
    Surface { spelling: String, surface: String },
}

enum ObjectCandidate {
    Text(String),
    Surface { spelling: String, surface: String },
}

struct StatementCandidate {
    kind: StatementKind,
    subject: Endpoint,
    predicate: QualifiedName,
    object: ObjectCandidate,
    confidence: f32,
    extractor_id: ExtractorId,
    is_stateful: bool,
    event_at_unix_nanos: Option<u64>,
    roles: Option<ClaimRoles>,
    order: usize,
}

struct RetractionCandidate {
    spelling: String,
    surface: String,
    predicate: QualifiedName,
    object: ObjectCandidate,
    confidence: f32,
    order: usize,
}

struct RelationCandidate {
    relation_type: QualifiedName,
    from_spelling: String,
    from_surface: String,
    to_spelling: String,
    to_surface: String,
    confidence: f32,
    extractor_id: ExtractorId,
    order: usize,
}

struct Planner<'v> {
    vocabulary: &'v SpaceVocabulary,
    mentions: Vec<MentionCandidate>,
    mention_index: HashMap<(String, String), usize>,
    statements: Vec<StatementCandidate>,
    questions: Vec<(DerivedStatement, ArtifactQuestion)>,
    hyde_questions: Vec<String>,
    occurrences: Vec<(brain_metadata::OccurrenceAssertion, ExtractorId)>,
    retractions: Vec<RetractionCandidate>,
    relations: Vec<RelationCandidate>,
    dropped: u32,
    order: usize,
}

impl<'v> Planner<'v> {
    fn new(vocabulary: &'v SpaceVocabulary) -> Self {
        Self {
            vocabulary,
            mentions: Vec::new(),
            mention_index: HashMap::new(),
            statements: Vec::new(),
            questions: Vec::new(),
            hyde_questions: Vec::new(),
            occurrences: Vec::new(),
            retractions: Vec::new(),
            relations: Vec::new(),
            dropped: 0,
            order: 0,
        }
    }

    fn offer(&mut self, turn: &str, speaker: Option<&str>, item: &ExtractedItem) {
        self.order += 1;
        let kept = match item {
            ExtractedItem::EntityMention(m) => {
                self.offer_entity(&m.entity_type_qname, &m.text, m.confidence)
            }
            ExtractedItem::StatementMention(m) => self.offer_statement(m, None),
            ExtractedItem::RoleClaim(claim) => match claim.1.validate(turn).and_then(|()| {
                if claim.1.actor_name(turn, speaker) == claim.0.subject_text.as_deref()
                    && claim.1.object().text(turn) == claim.0.object_text.as_deref()
                {
                    Ok(())
                } else {
                    Err(brain_metadata::CandidateRefusal::InvalidRole)
                }
            }) {
                Ok(()) => self.offer_statement(&claim.0, Some(claim.1)),
                Err(reason) => {
                    tracing::debug!(%reason, "extracted claim refused");
                    false
                }
            },
            ExtractedItem::Occurrence {
                assertion,
                extractor_id,
            } => {
                if self.occurrences.len() == brain_metadata::MAX_OCCURRENCE_RECORDS
                    || self
                        .occurrences
                        .iter()
                        .any(|(prior, _)| prior.local_id() == assertion.local_id())
                {
                    false
                } else {
                    self.occurrences
                        .push(((**assertion).clone(), ExtractorId::from(*extractor_id)));
                    true
                }
            }
            ExtractedItem::AnsweredQuestion {
                text,
                answer,
                extractor_id,
            } => self.offer_question(turn, text, *answer, *extractor_id),
            ExtractedItem::HypotheticalQuestion { text, .. } => {
                let text = text.trim();
                if self.hyde_questions.len() < LlmExtractor::MAX_HYDE_QUESTIONS
                    && !text.is_empty()
                    && text.len() <= MAX_ARTIFACT_QUESTION_BYTES
                {
                    self.hyde_questions.push(text.to_owned());
                }
                true
            }
            ExtractedItem::RelationMention(m) => self.offer_relation(m),
        };
        if !kept {
            self.dropped += 1;
        }
    }

    fn offer_question(
        &mut self,
        turn: &str,
        text: &str,
        answer: brain_metadata::SourceSpan,
        extractor: u32,
    ) -> bool {
        let text = text.trim();
        if self.questions.len() >= MAX_DERIVED_QUESTIONS
            || text.is_empty()
            || text.len() > MAX_ARTIFACT_QUESTION_BYTES
            || answer.text(turn).is_none()
        {
            return false;
        }
        match DerivedStatement::question(
            StatementId::new(),
            text.to_owned(),
            answer,
            ExtractorId::from(extractor),
        ) {
            Ok(statement) => {
                let question = ArtifactQuestion {
                    ordinal: self.questions.len() as u32,
                    text: text.to_owned(),
                    source: ArtifactQuestionSource::Turn,
                    answer: Some(ArtifactQuestionAnswer::new(answer, statement.id())),
                };
                self.questions.push((statement, question));
                true
            }
            Err(reason) => {
                tracing::debug!(%reason, "extracted question refused");
                false
            }
        }
    }

    fn offer_entity(&mut self, qname: &str, text: &str, confidence: f32) -> bool {
        if !valid_confidence(confidence) {
            return false;
        }
        let Some((spelling, surface)) = surface_of(text) else {
            return false;
        };
        let (entity_type, typed) = match QualifiedName::parse(qname) {
            Ok(entity_type) => (entity_type, true),
            Err(_) => match QualifiedName::parse(CONCEPT_TYPE) {
                Ok(concept) => (concept, false),
                Err(_) => return false,
            },
        };
        let key = (entity_type.as_str().to_owned(), surface.clone());
        match self.mention_index.get(&key) {
            Some(&at) => {
                let existing = &mut self.mentions[at];
                if confidence > existing.confidence {
                    existing.spelling = spelling;
                    existing.confidence = confidence;
                }
            }
            None => {
                self.mention_index.insert(key, self.mentions.len());
                self.mentions.push(MentionCandidate {
                    entity_type,
                    spelling,
                    surface,
                    confidence,
                    typed,
                    order: self.order,
                });
            }
        }
        true
    }

    fn offer_statement(&mut self, m: &StatementMention, roles: Option<ClaimRoles>) -> bool {
        if m.retract {
            return self.offer_retraction(m);
        }
        if m.subject_is_self || !valid_confidence(m.confidence) {
            return false;
        }
        let Ok(emitted) = QualifiedName::parse(&m.predicate_qname) else {
            return false;
        };
        let is_stateful = self
            .vocabulary
            .predicate(&emitted)
            .map_or(m.is_stateful, PredicateDecl::is_stateful);
        let predicate = self.vocabulary.resolve_predicate(emitted);
        let subject = if m.subject_is_memory {
            Endpoint::Memory
        } else {
            match m.subject_text.as_deref().and_then(surface_of) {
                Some((spelling, surface)) => Endpoint::Surface { spelling, surface },
                _ => return false,
            }
        };
        let Some(object_text) = m.object_text.as_deref() else {
            return false;
        };
        let Some(object) = self.object_of(m, object_text) else {
            return false;
        };
        let declared = StatementKind::from_u8(m.kind.saturating_sub(1));
        let (kind, event_at_unix_nanos) = match (declared, m.event_at_unix_nanos) {
            (StatementKind::Event, Some(at)) if at > 0 => (StatementKind::Event, Some(at)),
            (StatementKind::Event, _) => (StatementKind::Fact, None),
            (kind, _) => (kind, None),
        };
        self.statements.push(StatementCandidate {
            kind,
            subject,
            predicate,
            object,
            confidence: m.confidence,
            extractor_id: ExtractorId::from(m.extractor_id),
            is_stateful,
            event_at_unix_nanos,
            roles,
            order: self.order,
        });
        true
    }

    fn offer_retraction(&mut self, m: &StatementMention) -> bool {
        if m.subject_is_self
            || m.subject_is_memory
            || !valid_confidence(m.confidence)
            || m.confidence < RETRACT_MIN_CONFIDENCE
        {
            return false;
        }
        let (Ok(emitted), Some((spelling, surface)), Some(object_text)) = (
            QualifiedName::parse(&m.predicate_qname),
            m.subject_text.as_deref().and_then(surface_of),
            m.object_text.as_deref(),
        ) else {
            return false;
        };
        let predicate = self.vocabulary.resolve_predicate(emitted);
        let Some(object) = self.object_of(m, object_text) else {
            return false;
        };
        self.retractions.push(RetractionCandidate {
            spelling,
            surface,
            predicate,
            object,
            confidence: m.confidence,
            order: self.order,
        });
        true
    }

    /// An entity surface when the mention names an entity object, else its trimmed text.
    fn object_of(&self, m: &StatementMention, object_text: &str) -> Option<ObjectCandidate> {
        if m.object_is_entity {
            let (spelling, surface) = surface_of(object_text)?;
            return Some(ObjectCandidate::Surface { spelling, surface });
        }
        let text = object_text.trim();
        if text.is_empty() || text.len() > MAX_DERIVED_TEXT_BYTES {
            return None;
        }
        Some(ObjectCandidate::Text(text.to_owned()))
    }

    fn offer_relation(&mut self, m: &RelationMention) -> bool {
        if !valid_confidence(m.confidence) {
            return false;
        }
        let (Ok(emitted), Some((from_spelling, from_surface)), Some((to_spelling, to_surface))) = (
            QualifiedName::parse(&m.relation_type_qname),
            surface_of(&m.subject_text),
            surface_of(&m.object_text),
        ) else {
            return false;
        };
        if from_surface == to_surface {
            return false;
        }
        let relation_type = self.vocabulary.resolve_relation_type(emitted);
        self.relations.push(RelationCandidate {
            relation_type,
            from_spelling,
            from_surface,
            to_spelling,
            to_surface,
            confidence: m.confidence,
            extractor_id: ExtractorId::from(m.extractor_id),
            order: self.order,
        });
        true
    }

    fn finish(mut self, turn: &str) -> PlannedSpaceGraph {
        // An untyped mention of a surface some typed mention names is that
        // typed entity, not a second Concept.
        let typed_surfaces: std::collections::HashSet<String> = self
            .mentions
            .iter()
            .filter(|m| m.typed)
            .map(|m| m.surface.clone())
            .collect();
        self.mentions
            .retain(|m| m.typed || !typed_surfaces.contains(&m.surface));
        let mut statements = std::mem::take(&mut self.statements);
        let mut retractions = std::mem::take(&mut self.retractions);
        let mut relations = std::mem::take(&mut self.relations);
        statements.sort_by(|a, b| by_confidence(a.confidence, a.order, b.confidence, b.order));
        retractions.sort_by(|a, b| by_confidence(a.confidence, a.order, b.confidence, b.order));
        relations.sort_by(|a, b| by_confidence(a.confidence, a.order, b.confidence, b.order));

        let mut slots = EntitySlots::new(&self.mentions);
        let mut derived_retractions: Vec<DerivedRetraction> = Vec::new();
        for candidate in retractions {
            if derived_retractions.len() == MAX_DERIVED_RETRACTIONS {
                self.dropped += 1;
                continue;
            }
            match build_retraction(&mut slots, candidate) {
                Some(retraction) if derived_retractions.contains(&retraction) => {}
                Some(retraction) => derived_retractions.push(retraction),
                None => self.dropped += 1,
            }
        }
        let mut derived_statements = Vec::new();
        for candidate in statements {
            if derived_statements.len() == MAX_DERIVED_STATEMENTS {
                self.dropped += 1;
                continue;
            }
            match build_statement(&mut slots, candidate) {
                Some(statement) => derived_statements.push(statement),
                None => self.dropped += 1,
            }
        }
        let mut derived_relations = Vec::new();
        for candidate in relations {
            if derived_relations.len() == MAX_DERIVED_RELATIONS {
                self.dropped += 1;
                continue;
            }
            match build_relation(&mut slots, candidate) {
                Some(relation) => derived_relations.push(relation),
                None => self.dropped += 1,
            }
        }
        self.dropped += slots.fill_with_unreferenced();
        let entities = slots.into_entities();

        let mut occurrences = Vec::with_capacity(self.occurrences.len());
        for (assertion, extractor) in self.occurrences {
            let statement = StatementId::new();
            match DerivedStatement::occurrence_document(statement, &assertion, turn, extractor) {
                Ok(document) => derived_statements.push(document),
                Err(reason) => {
                    tracing::debug!(%reason, "occurrence search record refused");
                    self.dropped += 1;
                    continue;
                }
            }
            occurrences.push(brain_metadata::OccurrenceProjection::new(
                statement,
                assertion,
                turn,
                |quote| {
                    let normalized = normalize_name(quote);
                    let mut matches = entities.iter().enumerate().filter(|(_, entity)| {
                        normalize_name(entity.spelling()) == normalized
                            || entity
                                .aliases()
                                .iter()
                                .any(|alias| normalize_name(alias) == normalized)
                    });
                    let (index, first) = matches.next()?;
                    let spelling = normalize_name(first.spelling());
                    if matches
                        .any(|(_, candidate)| normalize_name(candidate.spelling()) != spelling)
                    {
                        return None;
                    }
                    u16::try_from(index).ok()
                },
            ));
        }
        let mut questions = Vec::with_capacity(self.questions.len() + self.hyde_questions.len());
        for (statement, question) in self.questions {
            derived_statements.push(statement);
            questions.push(question);
        }
        for text in self.hyde_questions {
            questions.push(ArtifactQuestion {
                ordinal: questions.len() as u32,
                source: ArtifactQuestionSource::Hyde,
                text,
                answer: None,
            });
        }
        let graph = DerivedGraph::new(entities, derived_statements, derived_relations)
            .and_then(|graph| graph.with_retractions(derived_retractions))
            .and_then(|graph| graph.with_occurrences(occurrences))
            .and_then(|graph| graph.with_questions(questions));
        match graph {
            Ok(graph) => PlannedSpaceGraph {
                graph,
                dropped: self.dropped,
            },
            Err(_) => PlannedSpaceGraph {
                graph: empty_graph(),
                dropped: u32::try_from(self.order).unwrap_or(u32::MAX),
            },
        }
    }
}

/// Entity ordinals of one record. A surface takes the slot of its most
/// confident mention, or a `brain:Concept` slot when no mention names it.
struct EntitySlots<'m> {
    mentions: &'m [MentionCandidate],
    by_surface: HashMap<&'m str, usize>,
    mention_slot: HashMap<usize, u16>,
    concept_slot: HashMap<String, u16>,
    entities: Vec<DerivedEntity>,
}

impl<'m> EntitySlots<'m> {
    fn new(mentions: &'m [MentionCandidate]) -> Self {
        let mut by_surface: HashMap<&str, usize> = HashMap::new();
        for (at, mention) in mentions.iter().enumerate() {
            by_surface
                .entry(mention.surface.as_str())
                .and_modify(|best| {
                    let current = &mentions[*best];
                    if by_confidence(
                        mention.confidence,
                        mention.order,
                        current.confidence,
                        current.order,
                    )
                    .is_lt()
                    {
                        *best = at;
                    }
                })
                .or_insert(at);
        }
        Self {
            mentions,
            by_surface,
            mention_slot: HashMap::new(),
            concept_slot: HashMap::new(),
            entities: Vec::new(),
        }
    }

    fn resolve(&mut self, spelling: &str, surface: &str, confidence: f32) -> Option<u16> {
        if let Some(&at) = self.by_surface.get(surface) {
            return self.mention(at);
        }
        if let Some(&slot) = self.concept_slot.get(surface) {
            return Some(slot);
        }
        if !statement_subject_mintable(spelling) {
            return None;
        }
        let entity = DerivedEntity::new(
            EntityId::new(),
            QualifiedName::parse(CONCEPT_TYPE).ok()?,
            spelling.to_owned(),
            Vec::new(),
            confidence,
        )
        .ok()?;
        let slot = self.push(entity)?;
        self.concept_slot.insert(surface.to_owned(), slot);
        Some(slot)
    }

    fn mention(&mut self, at: usize) -> Option<u16> {
        if let Some(&slot) = self.mention_slot.get(&at) {
            return Some(slot);
        }
        let mention = &self.mentions[at];
        let entity = DerivedEntity::new(
            EntityId::new(),
            mention.entity_type.clone(),
            mention.spelling.clone(),
            Vec::new(),
            mention.confidence,
        )
        .ok()?;
        let slot = self.push(entity)?;
        self.mention_slot.insert(at, slot);
        Some(slot)
    }

    fn push(&mut self, entity: DerivedEntity) -> Option<u16> {
        if self.entities.len() >= MAX_DERIVED_ENTITIES {
            return None;
        }
        let slot = u16::try_from(self.entities.len()).ok()?;
        self.entities.push(entity);
        Some(slot)
    }

    /// Gives the remaining slots to unreferenced mentions by confidence and
    /// returns how many mentions found no slot.
    fn fill_with_unreferenced(&mut self) -> u32 {
        let mut rest: Vec<usize> = (0..self.mentions.len())
            .filter(|at| !self.mention_slot.contains_key(at))
            .collect();
        rest.sort_by(|&a, &b| {
            let (a, b) = (&self.mentions[a], &self.mentions[b]);
            by_confidence(a.confidence, a.order, b.confidence, b.order)
        });
        let mut dropped = 0;
        for at in rest {
            if self.mention(at).is_none() {
                dropped += 1;
            }
        }
        dropped
    }

    fn into_entities(self) -> Vec<DerivedEntity> {
        self.entities
    }
}

fn build_statement(slots: &mut EntitySlots<'_>, c: StatementCandidate) -> Option<DerivedStatement> {
    let subject = match &c.subject {
        Endpoint::Memory => DerivedNode::Memory,
        Endpoint::Surface { spelling, surface } => {
            DerivedNode::Derived(slots.resolve(spelling, surface, c.confidence)?)
        }
    };
    let object = match c.object {
        ObjectCandidate::Text(text) => DerivedObject::Text(text),
        ObjectCandidate::Surface { spelling, surface } => DerivedObject::Node(
            DerivedNode::Derived(slots.resolve(&spelling, &surface, c.confidence)?),
        ),
    };
    let statement = DerivedStatement::new(
        StatementId::new(),
        c.kind,
        subject,
        c.predicate,
        object,
        c.confidence,
        c.extractor_id,
        c.is_stateful,
        c.event_at_unix_nanos,
    )
    .ok()?;
    Some(match c.roles {
        Some(roles) => statement.with_roles(roles),
        None => statement,
    })
}

fn build_retraction(
    slots: &mut EntitySlots<'_>,
    c: RetractionCandidate,
) -> Option<DerivedRetraction> {
    let subject = DerivedNode::Derived(slots.resolve(&c.spelling, &c.surface, c.confidence)?);
    let object = match c.object {
        ObjectCandidate::Text(text) => DerivedObject::Text(text),
        ObjectCandidate::Surface { spelling, surface } => DerivedObject::Node(
            DerivedNode::Derived(slots.resolve(&spelling, &surface, c.confidence)?),
        ),
    };
    DerivedRetraction::new(subject, c.predicate, object).ok()
}

fn build_relation(slots: &mut EntitySlots<'_>, c: RelationCandidate) -> Option<DerivedRelation> {
    let from = slots.resolve(&c.from_spelling, &c.from_surface, c.confidence)?;
    let to = slots.resolve(&c.to_spelling, &c.to_surface, c.confidence)?;
    if from == to {
        return None;
    }
    DerivedRelation::new(
        RelationId::new(),
        c.relation_type,
        DerivedNode::Derived(from),
        DerivedNode::Derived(to),
        c.confidence,
        c.extractor_id,
        Vec::new(),
        None,
        None,
    )
    .ok()
}

/// The trimmed spelling and its normalised surface, or `None` when the text
/// is empty or longer than a derived text may be.
fn surface_of(text: &str) -> Option<(String, String)> {
    let spelling = text.trim();
    if spelling.is_empty() || spelling.len() > MAX_DERIVED_TEXT_BYTES {
        return None;
    }
    let surface = normalize_name(spelling);
    if surface.is_empty() {
        return None;
    }
    Some((spelling.to_owned(), surface))
}

/// Gives the planned entities of one memory by `subject` the verdicts of the
/// space's duplicate search, read through `port`. Near matches can propose
/// a merge. Surface identity is resolved by the generation writer.
///
/// A graph without entities is not searched.
/// When the search fails or answers other than one valid verdict per entity,
/// the entities stay unresolved and resolve by name tag; the error is
/// returned for the caller to report.
pub async fn resolve_planned_entities(
    port: &dyn SpaceDerivationPort,
    target: SpaceDerivationTarget,
    subject: SubjectId,
    graph: &mut DerivedGraph,
) -> Result<(), SpaceDerivationPortError> {
    if graph.entities().is_empty() {
        return Ok(());
    }
    let lookups = graph
        .entities()
        .iter()
        .map(|entity| (entity.entity_type().clone(), entity.spelling().to_owned()))
        .collect();
    let verdicts = port.candidates(target, subject, lookups).await?;
    graph.resolve_entities(verdicts).map_err(|error| {
        SpaceDerivationPortError::Unavailable(format!("duplicate search answer refused: {error}"))
    })
}

fn valid_confidence(confidence: f32) -> bool {
    confidence.is_finite() && (0.0..=1.0).contains(&confidence)
}

/// Higher confidence first; equal confidence keeps extraction order.
fn by_confidence(a: f32, a_order: usize, b: f32, b_order: usize) -> std::cmp::Ordering {
    b.total_cmp(&a).then(a_order.cmp(&b_order))
}

fn empty_graph() -> DerivedGraph {
    match DerivedGraph::new(Vec::new(), Vec::new(), Vec::new()) {
        Ok(graph) => graph,
        Err(_) => unreachable!("an empty graph satisfies every invariant"),
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use brain_core::{
        EntityId, MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, StatementKind, SubjectId,
    };
    use brain_extractors::{EntityMention, ExtractedItem, RelationMention, StatementMention};
    use brain_metadata::entity::FuzzyVerdict;
    use brain_metadata::{
        DerivationSettlement, DerivedGraph, DerivedNode, DerivedObject, QualifiedName,
        MAX_DERIVED_RETRACTIONS, MAX_DERIVED_STATEMENTS,
    };

    use super::{
        plan_space_graph, resolve_planned_entities, DerivationMemberOutcome, PortFuture,
        SpaceDerivationInput, SpaceDerivationPort, SpaceDerivationPortError, SpaceDerivationTarget,
        SpaceVocabulary, RETRACT_MIN_CONFIDENCE,
    };

    fn input(subject: Option<SubjectId>) -> SpaceDerivationInput {
        SpaceDerivationInput::new(
            MemoryId::pack(7, 1, 1),
            "Alice Johnson met Bob Smith at Acme Corporation.".into(),
            "acme".into(),
            SessionId::from(3),
            MemoryKind::Episodic,
            subject,
            1_700_000_000_000_000_000,
            None,
        )
    }

    fn subject() -> Option<SubjectId> {
        Some(SubjectId::from_bytes([0x5B; 16]))
    }

    fn entity(qname: &str, text: &str, confidence: f32) -> ExtractedItem {
        ExtractedItem::EntityMention(EntityMention {
            entity_type_qname: qname.into(),
            text: text.into(),
            start: 0,
            end: text.len(),
            confidence,
            extractor_id: 1,
        })
    }

    fn statement(
        subject: &str,
        predicate: &str,
        object: &str,
        confidence: f32,
    ) -> StatementMention {
        StatementMention {
            kind: 1,
            subject_text: Some(subject.into()),
            predicate_qname: predicate.into(),
            object_text: Some(object.into()),
            confidence,
            extractor_id: 2,

            is_stateful: false,
            subject_is_memory: false,
            object_is_entity: false,
            event_at_unix_nanos: None,
            subject_is_self: false,
            retract: false,
        }
    }

    fn spellings(graph: &brain_metadata::DerivedGraph) -> Vec<(String, String)> {
        graph
            .entities()
            .iter()
            .map(|e| (e.entity_type().as_str().to_owned(), e.spelling().to_owned()))
            .collect()
    }

    #[test]
    fn entities_dedupe_on_type_and_surface_keeping_the_most_confident_spelling() {
        let items = [
            entity("brain:Person", "alice johnson", 0.6),
            entity("brain:Person", "Alice  Johnson", 0.9),
            entity("brain:Organization", "Alice Johnson", 0.5),
            entity("brain:Organization", "The Acme Corporation", 0.8),
            entity("brain:Organization", "Acme Corporation", 0.7),
        ];
        let planned =
            plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default()).unwrap();
        assert_eq!(planned.dropped(), 0);
        let mut names = spellings(&planned.into_graph());
        names.sort();
        assert_eq!(
            names,
            vec![
                ("brain:Organization".into(), "Alice Johnson".into()),
                ("brain:Organization".into(), "The Acme Corporation".into()),
                ("brain:Person".into(), "Alice  Johnson".into()),
            ],
        );
    }

    #[test]
    fn statement_endpoints_resolve_by_surface_or_become_concepts() {
        let mut works_at = statement("alice johnson", "brain:works_at", "Acme Corporation", 0.9);
        works_at.object_is_entity = true;
        let items = [
            entity("brain:Person", "Alice Johnson", 0.95),
            ExtractedItem::StatementMention(works_at),
            ExtractedItem::StatementMention(statement(
                "Project Phoenix",
                "brain:status",
                "green",
                0.8,
            )),
            ExtractedItem::StatementMention(statement("she", "brain:likes", "tea", 0.8)),
            ExtractedItem::RelationMention(RelationMention {
                relation_type_qname: "brain:knows".into(),
                subject_text: "Alice Johnson".into(),
                object_text: "Bob Smith".into(),
                confidence: 0.7,
                extractor_id: 3,
            }),
        ];
        let planned =
            plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default()).unwrap();
        assert_eq!(
            planned.dropped(),
            1,
            "the pronoun subject names no referent"
        );
        let graph = planned.into_graph();
        let names = spellings(&graph);
        assert_eq!(
            names,
            vec![
                ("brain:Person".into(), "Alice Johnson".into()),
                ("brain:Concept".into(), "Acme Corporation".into()),
                ("brain:Concept".into(), "Project Phoenix".into()),
                ("brain:Concept".into(), "Bob Smith".into()),
            ],
        );
        let statements = graph.statements();
        assert_eq!(statements.len(), 2);
        assert_eq!(statements[0].subject(), DerivedNode::Derived(0));
        assert_eq!(
            statements[0].object(),
            &DerivedObject::Node(DerivedNode::Derived(1))
        );
        assert_eq!(statements[1].subject(), DerivedNode::Derived(2));
        assert_eq!(statements[1].object(), &DerivedObject::Text("green".into()));
        let relations = graph.relations();
        assert_eq!(relations.len(), 1);
        assert_eq!(relations[0].from(), DerivedNode::Derived(0));
        assert_eq!(relations[0].to(), DerivedNode::Derived(3));
        assert!(relations[0].evidence().is_empty());
    }

    fn retraction(
        subject: &str,
        predicate: &str,
        object: &str,
        confidence: f32,
    ) -> StatementMention {
        StatementMention {
            retract: true,
            ..statement(subject, predicate, object, confidence)
        }
    }

    #[test]
    fn first_person_statements_and_weak_or_memory_retractions_are_dropped_and_counted() {
        let mut first_person = statement("I", "brain:prefers", "dark roast", 0.9);
        first_person.subject_is_self = true;
        let mut first_person_retraction = retraction("I", "brain:prefers", "tea", 0.9);
        first_person_retraction.subject_is_self = true;
        let mut memory_retraction = retraction("it", "brain:status", "open", 0.9);
        memory_retraction.subject_is_memory = true;
        let weak = retraction(
            "Alice",
            "brain:works_at",
            "Google",
            RETRACT_MIN_CONFIDENCE - 0.01,
        );
        let items = [
            ExtractedItem::StatementMention(first_person),
            ExtractedItem::StatementMention(first_person_retraction),
            ExtractedItem::StatementMention(memory_retraction),
            ExtractedItem::StatementMention(weak),
        ];
        let planned =
            plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default()).unwrap();
        assert_eq!(planned.dropped(), 4);
        assert!(planned.into_graph().is_empty());
    }

    #[test]
    fn confident_retractions_withdraw_entity_cells_once_by_confidence() {
        let mut entity_object = retraction("Alice Johnson", "brain:works_at", "Bob Smith", 0.95);
        entity_object.object_is_entity = true;
        let items = [
            entity("brain:Person", "Alice Johnson", 0.8),
            ExtractedItem::StatementMention(retraction(
                "Alice Johnson",
                "brain:works_at",
                "Google",
                RETRACT_MIN_CONFIDENCE,
            )),
            ExtractedItem::StatementMention(retraction(
                "alice  johnson",
                "brain:works_at",
                " Google ",
                0.9,
            )),
            ExtractedItem::StatementMention(entity_object),
        ];
        let planned =
            plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default()).unwrap();
        assert_eq!(planned.dropped(), 0);
        let graph = planned.into_graph();
        assert_eq!(
            spellings(&graph),
            [
                ("brain:Person".to_owned(), "Alice Johnson".to_owned()),
                ("brain:Concept".to_owned(), "Bob Smith".to_owned()),
            ]
        );
        let retractions: Vec<_> = graph
            .retractions()
            .iter()
            .map(|r| {
                (
                    r.subject(),
                    r.predicate().as_str().to_owned(),
                    r.object().clone(),
                )
            })
            .collect();
        assert_eq!(
            retractions,
            [
                (
                    DerivedNode::Derived(0),
                    "brain:works_at".to_owned(),
                    DerivedObject::Node(DerivedNode::Derived(1)),
                ),
                (
                    DerivedNode::Derived(0),
                    "brain:works_at".to_owned(),
                    DerivedObject::Text("Google".into()),
                ),
            ]
        );
        assert!(graph.statements().is_empty());
    }

    #[test]
    fn retractions_beyond_the_cap_drop_the_least_confident() {
        let items: Vec<ExtractedItem> = (0..MAX_DERIVED_RETRACTIONS + 4)
            .map(|n| {
                let confidence = 0.75 + n as f32 / 100.0;
                ExtractedItem::StatementMention(retraction(
                    "Alice",
                    "brain:visited",
                    &format!("city {n}"),
                    confidence,
                ))
            })
            .collect();
        let planned =
            plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default()).unwrap();
        assert_eq!(planned.dropped(), 4);
        let graph = planned.into_graph();
        let objects: Vec<_> = graph
            .retractions()
            .iter()
            .map(|r| r.object().clone())
            .collect();
        let expected: Vec<_> = (4..MAX_DERIVED_RETRACTIONS + 4)
            .rev()
            .map(|n| DerivedObject::Text(format!("city {n}")))
            .collect();
        assert_eq!(objects, expected);
    }

    /// A duplicate-search port that answers `verdicts` and counts its calls.
    struct Search {
        verdicts: Vec<FuzzyVerdict>,
        calls: std::cell::Cell<usize>,
    }

    impl SpaceDerivationPort for Search {
        fn pending_spaces<'a>(
            &'a self,
            _: NonZeroUsize,
            _: &'a mut Option<(NamespaceId, Option<SpaceId>)>,
        ) -> PortFuture<'a, Vec<SpaceDerivationTarget>> {
            unreachable!("resolution only searches")
        }
        fn load(
            &self,
            _: SpaceDerivationTarget,
            _: NonZeroUsize,
        ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
            unreachable!("resolution only searches")
        }
        fn load_tracked(
            &self,
            _: SpaceDerivationTarget,
            _: Vec<MemoryId>,
        ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
            unreachable!("resolution only searches")
        }
        fn vocabulary(&self, _: SpaceDerivationTarget) -> PortFuture<'_, SpaceVocabulary> {
            unreachable!("resolution only searches")
        }
        fn candidates(
            &self,
            _: SpaceDerivationTarget,
            _: SubjectId,
            lookups: Vec<(QualifiedName, String)>,
        ) -> PortFuture<'_, Vec<FuzzyVerdict>> {
            self.calls.set(self.calls.get() + 1);
            let spellings: Vec<_> = lookups.into_iter().map(|(_, s)| s).collect();
            assert_eq!(spellings, ["Alice Johnson", "Bob Smith"]);
            Box::pin(std::future::ready(Ok(self.verdicts.clone())))
        }
        fn committed_questions(
            &self,
            _: SpaceDerivationTarget,
            _: MemoryId,
        ) -> PortFuture<'_, Option<(u64, Vec<super::ArtifactQuestion>)>> {
            unreachable!("duplicate search test does not commit")
        }

        fn pending_question_publications(
            &self,
            _: SpaceDerivationTarget,
            _: Option<(MemoryId, u64)>,
            _: NonZeroUsize,
        ) -> PortFuture<'_, Vec<(MemoryId, u64)>> {
            unreachable!("resolution only searches")
        }

        fn settle_question_publication(
            &self,
            _: SpaceDerivationTarget,
            _: MemoryId,
            _: u64,
            _: super::QuestionPublicationSettlementOutcome,
        ) -> PortFuture<'_, super::QuestionPublicationSettled> {
            unreachable!("resolution only searches")
        }

        fn commit_batch(
            &self,
            _: SpaceDerivationTarget,
            _: Vec<(MemoryId, DerivationSettlement)>,
        ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
            unreachable!("resolution only searches")
        }
        fn commit_stale(
            &self,
            _: SpaceDerivationTarget,
            _: Vec<MemoryId>,
        ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
            unreachable!("resolution only searches")
        }
    }

    fn two_people() -> DerivedGraph {
        let items = [
            entity("brain:Person", "Alice Johnson", 0.9),
            entity("brain:Person", "Bob Smith", 0.8),
        ];
        plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default())
            .unwrap()
            .into_graph()
    }

    fn resolutions(graph: &DerivedGraph) -> Vec<FuzzyVerdict> {
        graph
            .entities()
            .iter()
            .map(|e| e.resolution().clone())
            .collect()
    }

    #[test]
    fn planned_entities_take_the_search_verdicts_in_ordinal_order() {
        let target = SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from([0x5A; 16]));
        let (alice, bob) = (EntityId::new(), EntityId::new());
        let verdicts = vec![
            FuzzyVerdict::Attach(alice),
            FuzzyVerdict::Propose(vec![(bob, 6_000)]),
        ];
        let port = Search {
            verdicts: verdicts.clone(),
            calls: std::cell::Cell::new(0),
        };
        let mut graph = two_people();
        futures_lite::future::block_on(resolve_planned_entities(
            &port,
            target,
            subject().unwrap(),
            &mut graph,
        ))
        .unwrap();
        assert_eq!(resolutions(&graph), verdicts);

        assert_eq!(port.calls.get(), 1);
    }

    #[test]
    fn a_search_answer_of_the_wrong_length_leaves_the_entities_unresolved() {
        let target = SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from([0x5A; 16]));
        let port = Search {
            verdicts: vec![FuzzyVerdict::Attach(EntityId::new())],
            calls: std::cell::Cell::new(0),
        };
        let mut graph = two_people();
        let resolved = futures_lite::future::block_on(resolve_planned_entities(
            &port,
            target,
            subject().unwrap(),
            &mut graph,
        ));
        assert!(matches!(
            resolved,
            Err(SpaceDerivationPortError::Unavailable(_))
        ));
        assert_eq!(
            resolutions(&graph),
            [FuzzyVerdict::None, FuzzyVerdict::None]
        );
    }

    #[test]
    fn events_keep_their_time_and_an_untimed_event_is_a_fact() {
        let mut timed = statement("Alice", "brain:met", "Bob", 0.9);
        timed.kind = StatementKind::Event.as_u8() + 1;
        timed.event_at_unix_nanos = Some(42);
        let mut untimed = statement("Alice", "brain:visited", "Paris", 0.8);
        untimed.kind = StatementKind::Event.as_u8() + 1;
        let mut memory_event = statement("", "brain:occurred_at", "2024-03-01", 0.7);
        memory_event.subject_text = None;
        memory_event.subject_is_memory = true;
        memory_event.kind = StatementKind::Event.as_u8() + 1;
        memory_event.event_at_unix_nanos = Some(1_709_251_200_000_000_000);
        let items = [
            ExtractedItem::StatementMention(timed),
            ExtractedItem::StatementMention(untimed),
            ExtractedItem::StatementMention(memory_event),
        ];
        let graph = plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default())
            .unwrap()
            .into_graph();
        let kinds: Vec<_> = graph
            .statements()
            .iter()
            .map(|s| (s.predicate().as_str().to_owned(), s.kind(), s.subject()))
            .collect();
        assert_eq!(
            kinds,
            vec![
                (
                    "brain:met".into(),
                    StatementKind::Event,
                    DerivedNode::Derived(0)
                ),
                (
                    "brain:visited".into(),
                    StatementKind::Fact,
                    DerivedNode::Derived(0)
                ),
                (
                    "brain:occurred_at".into(),
                    StatementKind::Event,
                    DerivedNode::Memory
                ),
            ],
        );
    }

    #[test]
    fn caps_keep_the_most_confident_statements() {
        let extra = 6;
        let items: Vec<ExtractedItem> = (0..MAX_DERIVED_STATEMENTS + extra)
            .map(|i| {
                let confidence = (i as f32 + 1.0) / 100.0;
                ExtractedItem::StatementMention(statement(
                    "Alice",
                    &format!("brain:p{i}"),
                    "x",
                    confidence,
                ))
            })
            .collect();
        let planned =
            plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default()).unwrap();
        assert_eq!(planned.dropped(), extra as u32);
        let graph = planned.into_graph();
        assert_eq!(graph.statements().len(), MAX_DERIVED_STATEMENTS);
        let kept: Vec<_> = graph
            .statements()
            .iter()
            .map(|s| s.predicate().as_str().to_owned())
            .collect();
        for i in 0..extra {
            assert!(
                !kept.contains(&format!("brain:p{i}")),
                "p{i} is least confident"
            );
        }
        assert_eq!(
            kept[0],
            format!("brain:p{}", MAX_DERIVED_STATEMENTS + extra - 1)
        );
    }

    #[test]
    fn invalid_names_and_confidences_are_dropped() {
        let items = [
            entity("brain:Person", "Alice", f32::NAN),
            entity("brain:Person", "Alice", 1.5),
            ExtractedItem::StatementMention(statement("Alice", "works_at", "Acme", 0.9)),
        ];
        let planned =
            plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default()).unwrap();
        assert_eq!(planned.dropped(), 3);
        assert!(planned.into_graph().is_empty());
    }

    /// The pattern tier files mentions with no type; they become Concepts,
    /// and fold into a typed mention of the same surface.
    #[test]
    fn untyped_mentions_become_concepts_unless_a_typed_mention_names_them() {
        let items = [
            entity("", "A. Johnson", 0.6),
            entity("Person", "B. Smith", 0.6),
            entity("", "C. Brown", 0.6),
            entity("brain:Person", "C. Brown", 0.9),
        ];
        let planned =
            plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default()).unwrap();
        assert_eq!(planned.dropped(), 0);
        let mut names = spellings(&planned.into_graph());
        names.sort();
        assert_eq!(
            names,
            vec![
                ("brain:Concept".into(), "A. Johnson".into()),
                ("brain:Concept".into(), "B. Smith".into()),
                ("brain:Person".into(), "C. Brown".into()),
            ],
        );
    }

    mod vocabulary {
        use brain_core::StatementKind;
        use brain_extractors::{ExtractedItem, RelationMention};
        use brain_metadata::space_schema::{
            PredicateCardinality, PredicateDecl, QualifiedName, RelationTypeDecl, SpaceSchemaDecls,
        };

        use super::{input, statement, subject};
        use crate::workers::space_derivation::{plan_space_graph, SpaceVocabulary};

        fn name(qualified: &str) -> QualifiedName {
            QualifiedName::new(qualified).unwrap()
        }

        /// `acme` declares `Team`, a single-valued volatile `role`, a
        /// multi-valued `likes` and the relation type `member_of`.
        fn roles() -> SpaceVocabulary {
            let schema = SpaceSchemaDecls::new(
                vec![name("acme:Team")],
                vec![
                    PredicateDecl::new(
                        name("acme:role"),
                        PredicateCardinality::Single,
                        true,
                        Some(StatementKind::Attribute),
                    )
                    .unwrap(),
                    PredicateDecl::new(
                        name("acme:likes"),
                        PredicateCardinality::Multi,
                        false,
                        None,
                    )
                    .unwrap(),
                ],
                vec![RelationTypeDecl::new(
                    name("acme:member_of"),
                    Some("brain:Person"),
                    Some("acme:Team"),
                )
                .unwrap()],
            )
            .unwrap();
            SpaceVocabulary::new(
                vec!["brain:Person".into(), "brain:Team".into()],
                "- Fact\n".into(),
                Some(schema),
            )
        }

        #[test]
        fn declared_names_resolve_to_the_space_declaration() {
            let items = [
                ExtractedItem::StatementMention(statement("Alice", "brain:role", "engineer", 0.9)),
                ExtractedItem::StatementMention(statement("Alice", "brain:hobby", "chess", 0.8)),
                ExtractedItem::RelationMention(RelationMention {
                    relation_type_qname: "brain:member_of".into(),
                    subject_text: "Alice".into(),
                    object_text: "Platform".into(),
                    confidence: 0.7,
                    extractor_id: 3,
                }),
            ];
            let graph = plan_space_graph(&input(subject()), &items, &roles())
                .unwrap()
                .into_graph();
            let predicates: Vec<&str> = graph
                .statements()
                .iter()
                .map(|s| s.predicate().as_str())
                .collect();
            assert_eq!(predicates, ["acme:role", "brain:hobby"]);
            let relations: Vec<&str> = graph
                .relations()
                .iter()
                .map(|r| r.relation_type().as_str())
                .collect();
            assert_eq!(relations, ["acme:member_of"]);

            let undeclared =
                plan_space_graph(&input(subject()), &items, &SpaceVocabulary::default())
                    .unwrap()
                    .into_graph();
            assert_eq!(
                undeclared.statements()[0].predicate().as_str(),
                "brain:role"
            );
        }

        #[test]
        fn the_prompt_names_every_declaration_and_each_type_is_a_label() {
            let vocabulary = roles();
            assert_eq!(
                vocabulary.entity_labels(),
                ["brain:Person", "brain:Team"],
                "a declared type already labelled is listed once"
            );
            let block = vocabulary.declared_block();
            for expected in [
                "- brain:Team\n",
                "- acme:likes (Any)\n",
                "- acme:role (Attribute, single-valued",
                "- acme:member_of (Person -> Team)\n",
            ] {
                assert!(block.contains(expected), "{expected:?} in {block}");
            }
            assert!(vocabulary.has_schema());
            assert!(SpaceVocabulary::default().declared_block().is_empty());
        }
    }
}
