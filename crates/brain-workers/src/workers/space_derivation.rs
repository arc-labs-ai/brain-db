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
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;

use brain_core::nodes::{
    statement::{EvidenceSpan, FactObjectKey},
    EventId, EventIdentity, EventInterval, EventRole, EventSourceKey, EventTime, EventTimeBasis,
    EventTimePrecision, UnresolvedEventTimeReason,
};
use brain_core::{
    EntityId, ExtractorId, MemoryId, MemoryKind, NamespaceId, RelationId, SessionId, SpaceId,
    StatementId, StatementKind, StatementObject, StatementValue, SubjectId,
};
use brain_extractors::{ExtractedItem, RelationMention, StatementMention};
use brain_metadata::entity::FuzzyVerdict;
use brain_metadata::space_schema::{PredicateDecl, SpaceSchemaDecls};
use brain_metadata::{
    normalize_name, ClaimRoles, DerivationCandidateKey, DerivationSettlement, DerivedCounts,
    DerivedDocumentPath, DerivedEntity, DerivedEvent, DerivedGraph, DerivedNode, DerivedObject,
    DerivedRelation, DerivedRetraction, DerivedSearchDocument, DerivedStatement, ExtractionAttempt,
    ExtractionAttemptStatus, ExtractionCandidateProposal, ExtractionDropReason,
    ExtractionDropStage, ExtractionOverflow, ExtractionTarget, OccurrenceAssertion,
    OccurrenceProjection, OccurrenceRole, QualifiedName, SourceSpan, SpaceStatementDocument,
    MAX_DERIVATION_CANDIDATES, MAX_DERIVED_ENTITIES, MAX_DERIVED_QUESTIONS, MAX_DERIVED_RELATIONS,
    MAX_DERIVED_RETRACTIONS, MAX_DERIVED_STATEMENTS, MAX_DERIVED_TEXT_BYTES,
    MAX_OCCURRENCE_RECORDS,
};
use uuid::Uuid;

use super::extractor::{statement_subject_mintable, RETRACT_MIN_CONFIDENCE};

pub type PortFuture<'a, T> =
    Pin<Box<dyn Future<Output = Result<T, SpaceDerivationPortError>> + 'a>>;

/// Maximum cached hint targets per call, with up to one additional durable target.
pub const SPACE_TARGETS_PER_CYCLE: usize = 2;

/// The entity type a statement or relation endpoint takes when no extracted
/// entity mention names it.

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
    extraction_scope: Option<(Uuid, u64)>,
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
            extraction_scope: None,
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
            extraction_scope: None,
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

    pub fn with_extraction_scope(mut self, generation: Uuid, revision: u64) -> Self {
        self.extraction_scope = Some((generation, revision));
        self
    }

    pub fn source_revision(&self) -> Option<u64> {
        self.extraction_scope.map(|(_, revision)| revision)
    }

    fn candidate_key(&self, position: u32) -> DerivationCandidateKey {
        let (generation, revision) = self.extraction_scope.unwrap_or((Uuid::nil(), 0));
        DerivationCandidateKey::new(generation, self.memory_id, revision, position)
    }

    pub const MAX_PROVIDER_POSITION: u32 = u32::MAX / EFFECTS_PER_CANDIDATE;

    pub fn provider_candidate_key(&self, position: u32) -> DerivationCandidateKey {
        self.candidate_key(position * EFFECTS_PER_CANDIDATE)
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
    search_documents: Vec<(MemoryId, StatementId)>,
}

impl SpaceDerivationCommitted {
    pub fn new(counts: DerivedCounts, documents: Vec<SpaceStatementDocument>) -> Self {
        Self {
            counts,
            documents,
            search_documents: Vec::new(),
        }
    }

    pub fn with_search_documents(
        mut self,
        documents: impl IntoIterator<Item = (MemoryId, StatementId)>,
    ) -> Self {
        self.search_documents.extend(documents);
        self
    }

    pub fn counts(&self) -> DerivedCounts {
        self.counts
    }

    pub fn fact_documents(&self) -> &[SpaceStatementDocument] {
        &self.documents
    }

    pub fn search_documents(&self) -> &[(MemoryId, StatementId)] {
        &self.search_documents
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

    fn resolve_entity_type(&self, emitted: &str) -> CandidateResult<QualifiedName> {
        let name = QualifiedName::parse(emitted.trim())
            .map_err(|_| normalize(ExtractionDropReason::InvalidShape))?;
        if let Some(declared) = self
            .entity_labels
            .iter()
            .find(|label| label.as_str() == name.as_str())
        {
            return QualifiedName::parse(declared)
                .map_err(|_| normalize(ExtractionDropReason::InvalidShape));
        }
        let mut labels = self.entity_labels.iter().filter(|label| {
            label
                .rsplit_once(':')
                .is_some_and(|(_, local)| local == name.name())
        });
        if let Some(declared) = labels.next() {
            if labels.next().is_some() {
                return Err(resolve(ExtractionDropReason::AmbiguousEntity));
            }
            return QualifiedName::parse(declared)
                .map_err(|_| normalize(ExtractionDropReason::InvalidShape));
        }
        brain_core::validate_namespace_name(name.namespace())
            .map_err(|_| normalize(ExtractionDropReason::InvalidShape))?;
        brain_protocol::schema::validator::validate_schema_name(name.name())
            .map_err(|_| normalize(ExtractionDropReason::InvalidShape))?;
        Ok(name)
    }

    /// The declared predicate whose local name `emitted` carries, if any.
    fn predicate(&self, emitted: &QualifiedName) -> Option<&PredicateDecl> {
        self.schema.as_ref()?.predicates().find(|decl| {
            decl.name()
                .local_name()
                .eq_ignore_ascii_case(emitted.name())
        })
    }

    fn resolve_predicate(&self, emitted: QualifiedName) -> QualifiedName {
        self.predicate(&emitted)
            .and_then(|decl| QualifiedName::parse(decl.name().as_str()).ok())
            .or_else(|| QualifiedName::parse(&emitted.as_str().to_ascii_lowercase()).ok())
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
const EFFECTS_PER_CANDIDATE: u32 = 8;
const CONCEPT_TYPE: &str = "brain:Concept";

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

/// One source settlement and the dispositions committed with it.
pub struct SpaceDerivationMember {
    memory_id: MemoryId,
    settlement: DerivationSettlement,
    attempt: ExtractionAttempt,
    overflow: ExtractionOverflow,
}

impl SpaceDerivationMember {
    pub fn new(
        memory_id: MemoryId,
        settlement: DerivationSettlement,
        attempt: ExtractionAttempt,
        overflow: ExtractionOverflow,
    ) -> Self {
        Self {
            memory_id,
            settlement,
            attempt,
            overflow,
        }
    }

    pub fn settlement(&self) -> &DerivationSettlement {
        &self.settlement
    }

    pub fn attempt(&self) -> &ExtractionAttempt {
        &self.attempt
    }

    pub fn overflow(&self) -> ExtractionOverflow {
        self.overflow
    }

    pub fn into_parts(self) -> (MemoryId, DerivationSettlement, ExtractionAttempt) {
        (self.memory_id, self.settlement, self.attempt)
    }

    pub fn graph_mut(&mut self) -> Option<&mut DerivedGraph> {
        match &mut self.settlement {
            DerivationSettlement::Graph(graph) => Some(graph),
            DerivationSettlement::Abandoned { .. } => None,
        }
    }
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
    fn commit_batch(
        &self,
        target: SpaceDerivationTarget,
        settlements: Vec<(MemoryId, DerivationSettlement, ExtractionAttempt)>,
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

/// A source's generation graph and every admitted candidate disposition.
pub struct PlannedSpaceGraph {
    graph: DerivedGraph,
    attempt: ExtractionAttempt,
    overflow: ExtractionOverflow,
}

impl PlannedSpaceGraph {
    pub fn into_graph(self) -> DerivedGraph {
        self.graph
    }

    pub fn into_parts(self) -> (DerivedGraph, ExtractionAttempt, ExtractionOverflow) {
        (self.graph, self.attempt, self.overflow)
    }

    pub fn dropped(&self) -> u32 {
        self.attempt
            .candidates()
            .iter()
            .filter(|(_, proposal)| matches!(proposal, ExtractionCandidateProposal::Dropped { .. }))
            .count() as u32
    }
}

type CandidateDrop = (ExtractionDropStage, ExtractionDropReason);
type CandidateResult<T> = Result<T, CandidateDrop>;
pub type CandidateProjection<'a> =
    Result<&'a ExtractedItem, (ExtractionDropStage, ExtractionDropReason)>;
type CandidateInput<'a> = (u32, CandidateProjection<'a>);

fn resolve(reason: ExtractionDropReason) -> CandidateDrop {
    (ExtractionDropStage::Resolve, reason)
}

fn normalize(reason: ExtractionDropReason) -> CandidateDrop {
    (ExtractionDropStage::Normalize, reason)
}

fn duplicate() -> CandidateDrop {
    (ExtractionDropStage::Dedup, ExtractionDropReason::Duplicate)
}

fn limit() -> CandidateDrop {
    normalize(ExtractionDropReason::Refused)
}

fn proposal(result: CandidateResult<ExtractionTarget>) -> ExtractionCandidateProposal {
    match result {
        Ok(target) => ExtractionCandidateProposal::Apply(target),
        Err((stage, reason)) => ExtractionCandidateProposal::Dropped { stage, reason },
    }
}

/// Plans source-bound proposals in candidate order within each confidence tier.
pub fn plan_space_graph(
    input: &SpaceDerivationInput,
    items: &[ExtractedItem],
    vocabulary: &SpaceVocabulary,
) -> Result<PlannedSpaceGraph, SpaceDerivationPortError> {
    let overflow = match items.len().saturating_sub(MAX_DERIVATION_CANDIDATES) {
        0 => ExtractionOverflow::None,
        count => ExtractionOverflow::Counted(count as u64),
    };
    plan_tracked_space_graph(
        input,
        items
            .iter()
            .take(MAX_DERIVATION_CANDIDATES)
            .enumerate()
            .map(|(index, item)| (index as u32, Ok(item))),
        vocabulary,
        ExtractionAttemptStatus::Complete,
        overflow,
    )
}

pub fn plan_tracked_space_graph<'a>(
    input: &'a SpaceDerivationInput,
    items: impl ExactSizeIterator<Item = CandidateInput<'a>>,
    vocabulary: &'a SpaceVocabulary,
    status: ExtractionAttemptStatus,
    overflow: ExtractionOverflow,
) -> Result<PlannedSpaceGraph, SpaceDerivationPortError> {
    input.require_contributor()?;
    let mut planner = Planner::new(input, vocabulary, items.len());
    for (position, item) in items {
        planner.offer(position, item);
    }
    planner.finish(status, overflow)
}

type OccurrenceIdentity = (EvidenceSpan, String, Vec<(u8, EvidenceSpan)>);

struct Planner<'a> {
    input: &'a SpaceDerivationInput,
    vocabulary: &'a SpaceVocabulary,
    remaining: usize,
    candidates: Vec<(DerivationCandidateKey, ExtractionCandidateProposal)>,
    items: Vec<(DerivationCandidateKey, &'a ExtractedItem)>,
    entities: Vec<DerivedEntity>,
    entity_slots: HashMap<(String, String), u16>,
    surfaces: HashMap<String, Option<u16>>,
    statements: Vec<DerivedStatement>,
    fact_keys:
        std::collections::HashSet<(EntityId, String, FactObjectKey, EvidenceSpan, StatementKind)>,
    relations: Vec<DerivedRelation>,
    retractions: Vec<DerivedRetraction>,
    occurrences: Vec<OccurrenceProjection>,
    occurrence_spans: Vec<OccurrenceIdentity>,
    documents: Vec<DerivedSearchDocument>,
    events: Vec<DerivedEvent>,
    questions: usize,
    overflow: u64,
}

impl<'a> Planner<'a> {
    fn new(
        input: &'a SpaceDerivationInput,
        vocabulary: &'a SpaceVocabulary,
        admitted: usize,
    ) -> Self {
        Self {
            input,
            vocabulary,
            remaining: MAX_DERIVATION_CANDIDATES.saturating_sub(admitted),
            candidates: Vec::with_capacity(admitted.min(MAX_DERIVATION_CANDIDATES)),
            items: Vec::with_capacity(admitted.min(MAX_DERIVATION_CANDIDATES)),
            entities: Vec::new(),
            entity_slots: HashMap::new(),
            surfaces: HashMap::new(),
            statements: Vec::new(),
            fact_keys: std::collections::HashSet::new(),
            relations: Vec::new(),
            retractions: Vec::new(),
            occurrences: Vec::new(),
            occurrence_spans: Vec::new(),
            documents: Vec::new(),
            events: Vec::new(),
            questions: 0,
            overflow: 0,
        }
    }

    fn offer(&mut self, position: u32, item: CandidateProjection<'a>) {
        if position > SpaceDerivationInput::MAX_PROVIDER_POSITION {
            self.overflow += 1;
            return;
        }
        if self.items.len() + self.candidates.len() >= MAX_DERIVATION_CANDIDATES {
            self.overflow += 1;
            return;
        }
        let key = self.input.provider_candidate_key(position);
        match item {
            Ok(item) => self.items.push((key, item)),
            Err(drop) => self.record(key, Err(drop)),
        }
    }

    fn record(&mut self, key: DerivationCandidateKey, result: CandidateResult<ExtractionTarget>) {
        self.candidates.push((key, proposal(result)));
    }

    fn child(
        &mut self,
        parent: DerivationCandidateKey,
        position: u32,
    ) -> Option<DerivationCandidateKey> {
        if self.remaining == 0 {
            self.overflow += 1;
            return None;
        }
        self.remaining -= 1;
        Some(self.input.candidate_key(parent.candidate() + position))
    }

    fn finish(
        mut self,
        status: ExtractionAttemptStatus,
        overflow: ExtractionOverflow,
    ) -> Result<PlannedSpaceGraph, SpaceDerivationPortError> {
        let mut items = std::mem::take(&mut self.items);
        items.sort_by(|(a_key, a), (b_key, b)| {
            planning_order(a)
                .cmp(&planning_order(b))
                .then_with(|| b.confidence().total_cmp(&a.confidence()))
                .then_with(|| a_key.cmp(b_key))
        });
        for (key, item) in items {
            let result = if !valid_confidence(item.confidence()) {
                Err(normalize(ExtractionDropReason::InvalidValue))
            } else {
                match item {
                    ExtractedItem::EntityMention(mention) => self.offer_entity(key, mention),
                    ExtractedItem::StatementMention(mention) => {
                        self.offer_statement(key, mention, None)
                    }
                    ExtractedItem::RoleClaim(claim) => {
                        self.offer_statement(key, &claim.0, Some(claim.1))
                    }
                    ExtractedItem::RelationMention(mention) => self.offer_relation(key, mention),
                    ExtractedItem::Occurrence {
                        assertion,
                        extractor_id,
                    } => self.offer_occurrence(key, assertion, ExtractorId::from(*extractor_id)),
                    ExtractedItem::AnsweredQuestion { text, answer, .. } => {
                        self.offer_question(key, text, *answer)
                    }
                }
            };
            self.record(key, result);
        }
        let graph = DerivedGraph::new(self.entities, self.statements, self.relations)
            .and_then(|graph| graph.with_retractions(self.retractions))
            .and_then(|graph| graph.with_occurrences(self.occurrences))
            .and_then(|graph| graph.with_documents(self.documents))
            .and_then(|graph| graph.with_events(self.events))
            .map_err(invalid_graph)?;
        let overflow = match (overflow, self.overflow) {
            (prior, 0) => prior,
            (ExtractionOverflow::None, count) => ExtractionOverflow::Counted(count),
            (ExtractionOverflow::Counted(prior), count) => {
                ExtractionOverflow::Counted(prior.saturating_add(count))
            }
            (ExtractionOverflow::Uncounted, _) => ExtractionOverflow::Uncounted,
        };
        let attempt = ExtractionAttempt::new(
            self.input.candidate_key(0).revision(),
            status,
            overflow,
            self.candidates,
        )
        .map_err(invalid_graph)?;
        Ok(PlannedSpaceGraph {
            graph,
            attempt,
            overflow,
        })
    }

    fn offer_entity(
        &mut self,
        key: DerivationCandidateKey,
        mention: &brain_extractors::EntityMention,
    ) -> CandidateResult<ExtractionTarget> {
        let turn = self.input.text();
        if mention.start != mention.end
            && turn.get(mention.start..mention.end) != Some(mention.text.as_str())
        {
            return Err(normalize(ExtractionDropReason::InvalidQuote));
        }
        if mention.start == mention.end {
            self.quote(&mention.text)?;
        }
        let (spelling, surface) = surface_of(&mention.text)
            .ok_or_else(|| normalize(ExtractionDropReason::InvalidValue))?;
        let entity_type = self
            .vocabulary
            .resolve_entity_type(&mention.entity_type_qname)?;
        if self
            .entity_slots
            .contains_key(&(entity_type.as_str().to_owned(), surface.clone()))
        {
            return Err(duplicate());
        }
        let slot = self.add_entity(key, entity_type, spelling, surface, mention.confidence)?;
        Ok(ExtractionTarget::Entity(
            self.entities[usize::from(slot)].id(),
        ))
    }

    fn add_entity(
        &mut self,
        key: DerivationCandidateKey,
        entity_type: QualifiedName,
        spelling: String,
        surface: String,
        confidence: f32,
    ) -> CandidateResult<u16> {
        if self.entities.len() == MAX_DERIVED_ENTITIES {
            return Err(limit());
        }
        let identity = (entity_type.as_str().to_owned(), surface.clone());
        let entity = DerivedEntity::new(
            EntityId::from_bytes(key.stable_id()),
            entity_type,
            spelling,
            Vec::new(),
            confidence,
        )
        .map_err(|_| normalize(ExtractionDropReason::InvalidValue))?;
        let slot = self.entities.len() as u16;
        self.entities.push(entity);
        self.entity_slots.insert(identity, slot);
        self.surfaces
            .entry(surface)
            .and_modify(|entry| *entry = None)
            .or_insert(Some(slot));
        Ok(slot)
    }

    fn entity(&self, spelling: &str) -> CandidateResult<u16> {
        let (_, surface) =
            surface_of(spelling).ok_or_else(|| resolve(ExtractionDropReason::UnknownEntity))?;
        match self.surfaces.get(&surface) {
            Some(Some(slot)) => Ok(*slot),
            Some(None) => Err(resolve(ExtractionDropReason::AmbiguousEntity)),
            None => Err(resolve(ExtractionDropReason::UnknownEntity)),
        }
    }

    fn resolve_entity_slot(
        &mut self,
        parent: DerivationCandidateKey,
        position: u32,
        spelling: &str,
        confidence: f32,
    ) -> CandidateResult<u16> {
        match self.entity(spelling) {
            Ok(slot) => return Ok(slot),
            Err((_, ExtractionDropReason::UnknownEntity)) => {}
            Err(drop) => return Err(drop),
        }
        let (spelling, surface) =
            surface_of(spelling).ok_or_else(|| resolve(ExtractionDropReason::UnknownEntity))?;
        let key = self.child(parent, position).ok_or_else(limit)?;
        let entity_type = QualifiedName::parse(CONCEPT_TYPE)
            .map_err(|_| normalize(ExtractionDropReason::InvalidShape))?;
        let result = self.add_entity(key, entity_type, spelling, surface, confidence);
        self.record(
            key,
            result.map(|slot| ExtractionTarget::Entity(self.entities[usize::from(slot)].id())),
        );
        result
    }

    fn evidence(&self, span: SourceSpan) -> CandidateResult<EvidenceSpan> {
        span.in_memory(self.input.memory_id(), self.input.text())
            .ok_or_else(|| normalize(ExtractionDropReason::InvalidQuote))
    }

    fn quote(&self, quote: &str) -> CandidateResult<EvidenceSpan> {
        let turn = self.input.text();
        let span = SourceSpan::locate(turn, quote)
            .map_err(|_| normalize(ExtractionDropReason::QuoteAbsent))?;
        self.evidence(span)
    }

    fn covering(&self, spans: &[EvidenceSpan]) -> CandidateResult<EvidenceSpan> {
        let start = spans
            .iter()
            .map(EvidenceSpan::start)
            .min()
            .ok_or_else(|| normalize(ExtractionDropReason::InvalidQuote))?;
        let end = spans.iter().map(EvidenceSpan::end).max().unwrap_or(start);
        EvidenceSpan::new(self.input.memory_id(), self.input.text(), start, end)
            .map_err(|_| normalize(ExtractionDropReason::InvalidQuote))
    }

    fn offer_statement(
        &mut self,
        key: DerivationCandidateKey,
        mention: &StatementMention,
        roles: Option<ClaimRoles>,
    ) -> CandidateResult<ExtractionTarget> {
        if mention.subject_is_memory || mention.subject_is_self {
            return Err(resolve(ExtractionDropReason::UnknownEntity));
        }
        let subject = mention
            .subject_text
            .as_deref()
            .ok_or_else(|| resolve(ExtractionDropReason::UnknownEntity))?;
        let value = mention
            .object_text
            .as_deref()
            .ok_or_else(|| normalize(ExtractionDropReason::InvalidValue))?;
        let evidence = if let Some(roles) = roles {
            let text = self.input.text();
            roles
                .validate(text)
                .map_err(|_| normalize(ExtractionDropReason::InvalidRole))?;
            if roles.actor_name(text, self.input.speaker()) != Some(subject)
                || roles.object().text(text) != Some(value)
            {
                return Err(normalize(ExtractionDropReason::InvalidRole));
            }
            self.covering(&[
                self.evidence(roles.actor())?,
                self.evidence(roles.predicate())?,
                self.evidence(roles.object())?,
            ])?
        } else {
            self.covering(&[self.quote(subject)?, self.quote(value)?])?
        };
        let subject = self.resolve_entity_slot(key, 4, subject, mention.confidence)?;
        let object = if mention.object_is_entity {
            let object = self.resolve_entity_slot(key, 5, value, mention.confidence)?;
            DerivedObject::Node(DerivedNode::Derived(object))
        } else {
            self.object(value)?
        };
        let emitted = predicate_name(&mention.predicate_qname)?;
        let declared = self.vocabulary.predicate(&emitted);
        let kind = declared
            .and_then(PredicateDecl::kind)
            .unwrap_or_else(|| StatementKind::from_u8(mention.kind.saturating_sub(1)));
        let stateful = declared.map_or(mention.is_stateful, PredicateDecl::is_stateful);
        let predicate = self.vocabulary.resolve_predicate(emitted);
        if mention.retract {
            return self.retract(mention.confidence, subject, predicate, object);
        }
        let time = if kind == StatementKind::Event {
            Some(self.event_time(roles.and_then(ClaimRoles::time), None))
        } else {
            None
        };
        self.build_statement(
            key,
            kind,
            subject,
            predicate,
            object,
            evidence,
            (
                ExtractorId::from(mention.extractor_id),
                mention.confidence,
                stateful,
            ),
            roles,
            time,
        )
    }

    fn object(&self, text: &str) -> CandidateResult<DerivedObject> {
        let text = text.trim();
        if text.is_empty() || text.len() > MAX_DERIVED_TEXT_BYTES {
            return Err(normalize(ExtractionDropReason::InvalidValue));
        }
        let scalar = match text {
            "true" => StatementValue::Bool(true),
            "false" => StatementValue::Bool(false),
            _ => match text.parse::<i64>() {
                Ok(integer) => StatementValue::Integer(integer),
                Err(_) => match text.parse::<f64>() {
                    Ok(float) if float.is_finite() => StatementValue::Float(float),
                    Ok(_) => return Err(normalize(ExtractionDropReason::InvalidValue)),
                    Err(_) => StatementValue::Text(text.to_owned()),
                },
            },
        };
        Ok(DerivedObject::Value(scalar))
    }

    fn retract(
        &mut self,
        confidence: f32,
        subject: u16,
        predicate: QualifiedName,
        object: DerivedObject,
    ) -> CandidateResult<ExtractionTarget> {
        if confidence < RETRACT_MIN_CONFIDENCE || self.retractions.len() >= MAX_DERIVED_RETRACTIONS
        {
            return Err(limit());
        }
        let retraction = DerivedRetraction::new(DerivedNode::Derived(subject), predicate, object)
            .map_err(|_| normalize(ExtractionDropReason::InvalidShape))?;
        if self.retractions.contains(&retraction) {
            return Err(duplicate());
        }
        let ordinal = self.retractions.len() as u16;
        self.retractions.push(retraction);
        Ok(ExtractionTarget::Retraction(ordinal))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_statement(
        &mut self,
        key: DerivationCandidateKey,
        kind: StatementKind,
        subject: u16,
        predicate: QualifiedName,
        object: DerivedObject,
        evidence: EvidenceSpan,
        (extractor, confidence, stateful): (ExtractorId, f32, bool),
        roles: Option<ClaimRoles>,
        time: Option<EventTime>,
    ) -> CandidateResult<ExtractionTarget> {
        if self.statements.len() == MAX_DERIVED_STATEMENTS {
            return Err(limit());
        }
        let statement_object = match &object {
            DerivedObject::Node(DerivedNode::Derived(slot)) => {
                StatementObject::Entity(self.entities[usize::from(*slot)].id())
            }
            DerivedObject::Value(value) => StatementObject::Value(value.clone()),
            _ => return Err(normalize(ExtractionDropReason::InvalidValue)),
        };
        let object_key = FactObjectKey::try_from(&statement_object)
            .map_err(|_| normalize(ExtractionDropReason::InvalidValue))?;
        let identity = (
            self.entities[usize::from(subject)].id(),
            predicate.as_str().to_owned(),
            object_key,
            evidence,
            kind,
        );
        if self.fact_keys.contains(&identity) {
            return Err(duplicate());
        }
        let id = StatementId::from_bytes(key.stable_id());
        let node = DerivedNode::Derived(subject);
        let mut participants = vec![(node, EventRole::Actor)];
        if let DerivedObject::Node(object) = &object {
            participants.push((*object, EventRole::Theme));
        }
        let event_at = time.and_then(|time| {
            time.resolved_interval()
                .map(|interval| interval.start_unix_nanos())
        });
        let mut statement = DerivedStatement::new(
            id, kind, node, predicate, object, confidence, extractor, stateful, event_at,
        )
        .map_err(|_| normalize(ExtractionDropReason::InvalidValue))?
        .with_evidence_span(evidence);
        if let Some(roles) = roles {
            statement = statement.with_roles(roles);
        }
        self.fact_keys.insert(identity);
        self.statements.push(statement);
        if let Some(time) = time {
            if let Some(event_key) = self.child(key, 1) {
                let event = self.offer_event(event_key, id, evidence, participants, time);
                self.record(event_key, event);
            }
        }
        Ok(ExtractionTarget::Fact(id))
    }

    fn offer_event(
        &mut self,
        key: DerivationCandidateKey,
        fact: StatementId,
        span: EvidenceSpan,
        participants: Vec<(DerivedNode, EventRole)>,
        time: EventTime,
    ) -> CandidateResult<ExtractionTarget> {
        if self.events.len() == MAX_OCCURRENCE_RECORDS {
            return Err(limit());
        }
        let source = EventSourceKey::new(span, key.revision(), key.candidate());
        let id = EventId::from_source(key.generation(), source);
        let event = DerivedEvent::new(
            key,
            EventIdentity::Canonical(id),
            None,
            fact,
            participants,
            time,
            Some(self.input.created_at_unix_nanos()).filter(|at| *at > 0),
        )
        .map_err(|_| normalize(ExtractionDropReason::InvalidPrecision))?;
        self.events.push(event);
        Ok(ExtractionTarget::Event(id))
    }

    fn event_time(
        &self,
        role: Option<(SourceSpan, brain_metadata::TimePrecision)>,
        occurrence: Option<&brain_metadata::OccurrenceTime>,
    ) -> EventTime {
        use brain_core::nodes::EventTimeAnchor;
        use brain_metadata::TimePrecision;
        let unresolved = |reason| EventTime::Unresolved { reason };
        if let Some(start) = self.input.occurred_at_unix_nanos() {
            return start
                .checked_add(1)
                .and_then(|end| EventInterval::new(start, end).ok())
                .map_or_else(
                    || unresolved(UnresolvedEventTimeReason::Contradictory),
                    |interval| EventTime::Resolved {
                        interval,
                        precision: EventTimePrecision::Instant,
                        basis: EventTimeBasis::DeclaredTimestamp {
                            source: self.input.memory_id(),
                        },
                    },
                );
        }
        let (span, precision) = match (role, occurrence) {
            (Some((span, precision)), _) => (span, precision),
            (None, Some(time)) => {
                if matches!((time.start_unix_nanos, time.end_unix_nanos), (Some(start), Some(end)) if end < start)
                {
                    return unresolved(UnresolvedEventTimeReason::Contradictory);
                }
                let Ok(span) = SourceSpan::locate(self.input.text(), &time.raw) else {
                    return unresolved(UnresolvedEventTimeReason::MissingAnchor);
                };
                (span, time.precision)
            }
            (None, None) => return unresolved(UnresolvedEventTimeReason::Absent),
        };
        let Some(expression) = span.text(self.input.text()) else {
            return unresolved(UnresolvedEventTimeReason::MissingAnchor);
        };
        if self.input.text().match_indices(expression).count() != 1 {
            return unresolved(UnresolvedEventTimeReason::Ambiguous);
        }
        if precision != TimePrecision::Instant {
            return unresolved(UnresolvedEventTimeReason::MissingTimezone);
        }
        let timestamp = brain_extractors::llm::LlmExtractor::cited_timestamp(expression);
        let relative = occurrence
            .filter(|time| time.reference_turn == Some(self.input.memory_id().to_be_bytes()));
        let (start, end, anchor, offset) = if let Some((start, offset)) = timestamp {
            (start, start.checked_add(1), start, offset)
        } else if let Some(relative) = relative {
            let Some((anchor, offset)) =
                brain_extractors::llm::LlmExtractor::unique_time_anchor(self.input.text())
            else {
                return unresolved(UnresolvedEventTimeReason::MissingTimezone);
            };
            if relative.reference_unix_nanos != Some(anchor) {
                return unresolved(UnresolvedEventTimeReason::MissingAnchor);
            }
            let Some(start) = relative.start_unix_nanos else {
                return unresolved(UnresolvedEventTimeReason::Ambiguous);
            };
            let end = match relative.kind {
                brain_metadata::TemporalKind::Point if relative.end_unix_nanos.is_none() => {
                    start.checked_add(1)
                }
                brain_metadata::TemporalKind::Interval => relative.end_unix_nanos,
                _ => None,
            };
            if end.is_none() {
                return unresolved(UnresolvedEventTimeReason::Ambiguous);
            }
            (start, end, anchor, offset)
        } else {
            return unresolved(UnresolvedEventTimeReason::MissingTimezone);
        };
        let (Ok(expression), Some(end)) = (self.evidence(span), end) else {
            return unresolved(UnresolvedEventTimeReason::Contradictory);
        };
        let Ok(interval) = EventInterval::new(start, end) else {
            return unresolved(UnresolvedEventTimeReason::Contradictory);
        };
        EventTime::Resolved {
            interval,
            precision: EventTimePrecision::Instant,
            basis: EventTimeBasis::SourceExpression {
                expression,
                anchor: EventTimeAnchor::new(self.input.memory_id(), anchor, offset),
            },
        }
    }

    fn offer_relation(
        &mut self,
        key: DerivationCandidateKey,
        mention: &RelationMention,
    ) -> CandidateResult<ExtractionTarget> {
        if self.relations.len() == MAX_DERIVED_RELATIONS {
            return Err(limit());
        }
        let evidence = self.covering(&[
            self.quote(&mention.subject_text)?,
            self.quote(&mention.object_text)?,
        ])?;
        let from = DerivedNode::Derived(self.resolve_entity_slot(
            key,
            4,
            &mention.subject_text,
            mention.confidence,
        )?);
        let to = DerivedNode::Derived(self.resolve_entity_slot(
            key,
            5,
            &mention.object_text,
            mention.confidence,
        )?);
        let relation_type = self
            .vocabulary
            .resolve_relation_type(predicate_name(&mention.relation_type_qname)?);
        brain_protocol::schema::validator::validate_relation_type_name(relation_type.name())
            .map_err(|_| normalize(ExtractionDropReason::UnknownPredicate))?;
        if from == to {
            return Err(resolve(ExtractionDropReason::InvalidRole));
        }
        if self
            .relations
            .iter()
            .any(|r| r.from() == from && r.to() == to && r.relation_type() == &relation_type)
        {
            return Err(duplicate());
        }
        let id = RelationId::from_bytes(key.stable_id());
        let text = format!(
            "{} {} {}",
            mention.subject_text,
            relation_type.name(),
            mention.object_text
        );
        let relation = DerivedRelation::new(
            id,
            relation_type,
            from,
            to,
            mention.confidence,
            ExtractorId::from(mention.extractor_id),
            Vec::new(),
            None,
            None,
        )
        .map_err(|_| normalize(ExtractionDropReason::InvalidShape))?;
        self.relations.push(relation);
        if let Some(document_key) = self.child(key, 1) {
            let document = self.add_document(
                document_key,
                evidence,
                DerivedDocumentPath::Relationship { relation: id },
                Vec::new(),
                text,
            );
            self.record(document_key, document);
        }
        Ok(ExtractionTarget::Relation(id))
    }

    fn offer_occurrence(
        &mut self,
        key: DerivationCandidateKey,
        assertion: &OccurrenceAssertion,
        extractor: ExtractorId,
    ) -> CandidateResult<ExtractionTarget> {
        if self.occurrences.len() == MAX_OCCURRENCE_RECORDS {
            return Err(limit());
        }
        let evidence = self.evidence(assertion.evidence())?;
        let predicate = self
            .vocabulary
            .resolve_predicate(predicate_name(assertion.predicate())?);
        let mut roles = assertion
            .roles()
            .iter()
            .map(|(role, span)| self.evidence(*span).map(|span| (*role as u8, span)))
            .collect::<CandidateResult<Vec<_>>>()?;
        roles.sort_unstable();
        roles.dedup();
        let identity = (evidence, predicate.as_str().to_owned(), roles);
        if self.occurrence_spans.contains(&identity) {
            return Err(duplicate());
        }
        let turn = self.input.text();
        let text = assertion
            .evidence()
            .text(turn)
            .ok_or_else(|| normalize(ExtractionDropReason::InvalidQuote))?;
        let mut projection = assertion.clone();
        if self
            .occurrences
            .iter()
            .any(|prior| prior.assertion().local_id() == assertion.local_id())
        {
            let delta =
                u16::try_from(key.candidate() / EFFECTS_PER_CANDIDATE + 1).map_err(|_| limit())?;
            projection = projection.in_batch(0, delta).map_err(|_| limit())?;
            if self
                .occurrences
                .iter()
                .any(|prior| prior.assertion().local_id() == projection.local_id())
            {
                return Err(duplicate());
            }
        }
        let local_id = projection.local_id();
        let projection =
            OccurrenceProjection::new(projection, turn, |quote| self.entity(quote).ok());
        self.occurrences.push(projection);
        self.occurrence_spans.push(identity);
        let document_key = self.child(key, 1);
        let mut facts = Vec::new();
        let mut event = None;
        if assertion.is_asserted_occurrence() {
            if let Some(fact_key) = self.child(key, 2) {
                let event_count = self.events.len();
                let result =
                    self.occurrence_fact(fact_key, assertion, predicate, evidence, extractor);
                if let Ok(ExtractionTarget::Fact(id)) = result {
                    facts.push(id);
                    event = self.events.get(event_count).map(DerivedEvent::id);
                }
                self.record(fact_key, result);
            }
        }
        if let Some(document_key) = document_key {
            let text = format!("{} {}", assertion.questions().join(" "), text)
                .trim()
                .to_owned();
            let result = self.add_document(
                document_key,
                evidence,
                DerivedDocumentPath::Occurrence { event },
                facts,
                text,
            );
            self.record(document_key, result);
        }
        Ok(ExtractionTarget::Occurrence(u32::from(local_id)))
    }

    fn occurrence_fact(
        &mut self,
        key: DerivationCandidateKey,
        assertion: &OccurrenceAssertion,
        predicate: QualifiedName,
        evidence: EvidenceSpan,
        extractor: ExtractorId,
    ) -> CandidateResult<ExtractionTarget> {
        let turn = self.input.text();
        let mut actors = assertion
            .roles()
            .iter()
            .filter(|(role, _)| *role == OccurrenceRole::Actor);
        let actor = actors
            .next()
            .and_then(|(_, span)| assertion.role_name(turn, *span))
            .ok_or_else(|| resolve(ExtractionDropReason::UnknownEntity))?;
        if actors.next().is_some() {
            return Err(resolve(ExtractionDropReason::AmbiguousEntity));
        }
        let subject = self.resolve_entity_slot(key, 4, actor, 1.0)?;
        let mut objects = assertion.roles().iter().filter(|(role, _)| {
            matches!(
                role,
                OccurrenceRole::Theme | OccurrenceRole::Patient | OccurrenceRole::Destination
            )
        });
        let Some((_, object)) = objects.next() else {
            return Err(normalize(ExtractionDropReason::InvalidValue));
        };
        if objects.next().is_some() {
            return Err(resolve(ExtractionDropReason::InvalidRole));
        }
        let object = assertion
            .role_name(turn, *object)
            .ok_or_else(|| normalize(ExtractionDropReason::InvalidQuote))?;
        let object = match self.entity(object) {
            Ok(slot) => DerivedObject::Node(DerivedNode::Derived(slot)),
            Err((_, ExtractionDropReason::UnknownEntity)) => self.object(object)?,
            Err(error) => return Err(error),
        };
        let time = self.event_time(None, assertion.time());
        self.build_statement(
            key,
            StatementKind::Event,
            subject,
            predicate,
            object,
            evidence,
            (extractor, 1.0, false),
            None,
            Some(time),
        )
    }

    fn offer_question(
        &mut self,
        key: DerivationCandidateKey,
        text: &str,
        answer: SourceSpan,
    ) -> CandidateResult<ExtractionTarget> {
        if self.questions == MAX_DERIVED_QUESTIONS {
            return Err(limit());
        }
        let evidence = self.evidence(answer)?;
        if self.documents.iter().any(|doc| {
            doc.path() == DerivedDocumentPath::GeneratedQuestion
                && doc.text() == text
                && doc.span() == answer
        }) {
            return Err(duplicate());
        }
        let result = self.add_document(
            key,
            evidence,
            DerivedDocumentPath::GeneratedQuestion,
            Vec::new(),
            text.to_owned(),
        )?;
        self.questions += 1;
        Ok(result)
    }

    fn add_document(
        &mut self,
        key: DerivationCandidateKey,
        evidence: EvidenceSpan,
        path: DerivedDocumentPath,
        facts: Vec<StatementId>,
        mut text: String,
    ) -> CandidateResult<ExtractionTarget> {
        text.truncate(text.floor_char_boundary(text.len().min(MAX_DERIVED_TEXT_BYTES)));
        let document = DerivedSearchDocument::from_candidate(key, evidence, path, facts, text)
            .map_err(|_| normalize(ExtractionDropReason::InvalidValue))?;
        let id = document.id();
        self.documents.push(document);
        Ok(ExtractionTarget::Document(id))
    }
}

fn invalid_graph(error: brain_metadata::SpaceDerivationInvalid) -> SpaceDerivationPortError {
    SpaceDerivationPortError::Refused(error.to_string())
}

fn predicate_name(text: &str) -> CandidateResult<QualifiedName> {
    let name = QualifiedName::parse(text.trim())
        .map_err(|_| normalize(ExtractionDropReason::UnknownPredicate))?;
    brain_core::validate_namespace_name(name.namespace())
        .map_err(|_| normalize(ExtractionDropReason::UnknownPredicate))?;
    brain_protocol::schema::validator::validate_predicate_name(name.name())
        .map_err(|_| normalize(ExtractionDropReason::UnknownPredicate))?;
    Ok(name)
}

fn planning_order(item: &ExtractedItem) -> u8 {
    match item {
        ExtractedItem::EntityMention(_) => 0,
        ExtractedItem::StatementMention(mention) if mention.retract => 1,
        ExtractedItem::RoleClaim(claim) if claim.0.retract => 1,
        ExtractedItem::StatementMention(_) | ExtractedItem::RoleClaim(_) => 2,
        ExtractedItem::RelationMention(_) => 3,
        ExtractedItem::Occurrence { .. } => 4,
        ExtractedItem::AnsweredQuestion { .. } => 5,
    }
}

fn surface_of(text: &str) -> Option<(String, String)> {
    let spelling = text.trim();
    if spelling.is_empty()
        || spelling.len() > MAX_DERIVED_TEXT_BYTES
        || !statement_subject_mintable(spelling)
    {
        return None;
    }
    let surface = normalize_name(spelling);
    (!surface.is_empty()).then(|| (spelling.to_owned(), surface))
}

/// Carries merge proposals for exact typed name slots.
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
    let verdicts = verdicts
        .into_iter()
        .map(|verdict| match verdict {
            FuzzyVerdict::Attach(_) => FuzzyVerdict::None,
            verdict => verdict,
        })
        .collect();
    graph.resolve_entities(verdicts).map_err(|error| {
        SpaceDerivationPortError::Unavailable(format!("duplicate search answer refused: {error}"))
    })
}

fn valid_confidence(confidence: f32) -> bool {
    confidence.is_finite() && (0.0..=1.0).contains(&confidence)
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
        fn commit_batch(
            &self,
            _: SpaceDerivationTarget,
            _: Vec<(
                MemoryId,
                DerivationSettlement,
                brain_metadata::ExtractionAttempt,
            )>,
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
