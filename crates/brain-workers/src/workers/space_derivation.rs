//! The extractor's port to the exact-space owner, and the mapping from one
//! memory's extracted items to the graph its derivation record carries.
//!
//! The owner reads the pending queue of a space generation, and commits the
//! derivations of up to [`MAX_DERIVATIONS_PER_RECORD`] memories per batch.
//! Every LLM and pipeline step runs between those calls, so the owner is
//! never held while a model or classifier works.
//!
//! [`MAX_DERIVATIONS_PER_RECORD`]: brain_metadata::MAX_DERIVATIONS_PER_RECORD

use std::collections::HashMap;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;

use brain_core::{
    EntityId, ExtractorId, MemoryId, MemoryKind, NamespaceId, RelationId, SessionId, SpaceId,
    StatementId, StatementKind, SubjectId,
};
use brain_extractors::{ExtractedItem, RelationMention, StatementMention};
use brain_metadata::{
    normalize_name, DerivationSettlement, DerivedCounts, DerivedEntity, DerivedGraph, DerivedNode,
    DerivedObject, DerivedRelation, DerivedStatement, QualifiedName, SpaceStatementDocument,
    MAX_DERIVED_ENTITIES, MAX_DERIVED_RELATIONS, MAX_DERIVED_STATEMENTS, MAX_DERIVED_TEXT_BYTES,
};

use super::extractor::statement_subject_mintable;

pub type PortFuture<'a, T> =
    Pin<Box<dyn Future<Output = Result<T, SpaceDerivationPortError>> + 'a>>;

/// Spaces the extractor drains per cycle; the resident space is listed first.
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

/// One queued memory of a space generation, with the plaintext the pipeline reads.
#[derive(Clone, Debug)]
pub struct SpaceDerivationInput {
    memory_id: MemoryId,
    text: Arc<str>,
    namespace_name: String,
    session_id: SessionId,
    kind: MemoryKind,
    subject: Option<SubjectId>,
    created_at_unix_nanos: u64,
    occurred_at_unix_nanos: Option<u64>,
}

impl SpaceDerivationInput {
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
            text,
            namespace_name,
            session_id,
            kind,
            subject,
            created_at_unix_nanos,
            occurred_at_unix_nanos,
        }
    }

    pub fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    pub fn text(&self) -> &Arc<str> {
        &self.text
    }

    pub fn namespace_name(&self) -> &str {
        &self.namespace_name
    }

    pub fn session_id(&self) -> SessionId {
        self.session_id
    }

    pub fn kind(&self) -> MemoryKind {
        self.kind
    }

    pub fn subject(&self) -> Option<SubjectId> {
        self.subject
    }

    pub fn created_at_unix_nanos(&self) -> u64 {
        self.created_at_unix_nanos
    }

    pub fn occurred_at_unix_nanos(&self) -> Option<u64> {
        self.occurred_at_unix_nanos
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

#[derive(Debug, thiserror::Error)]
pub enum SpaceDerivationPortError {
    /// The space's write queue admits no more work now; nothing was read or
    /// written, and the same call can be admitted after `retry_after_ms`.
    #[error("space write queue is full; retry after {retry_after_ms} ms")]
    QueueFull { retry_after_ms: u32 },
    #[error("space no longer exists")]
    SpaceGone,
    #[error("space derivation refused: {0}")]
    Refused(String),
    #[error("space derivation unavailable: {0}")]
    Unavailable(String),
}

/// What the owner did with one member of a derivation batch.
#[derive(Debug)]
pub enum DerivationMemberOutcome {
    Committed(SpaceDerivationCommitted),
    /// The member's derivation was refused and nothing of it was written;
    /// the other members are unaffected.
    Refused(String),
}

/// The exact-space owner as the extractor sees it.
///
/// - `QueueFull` from any call means the space's write queue is full; the
///   caller ends its space work and does not reach that space again before
///   `retry_after_ms` has passed.
/// - `load` returning no input means the space's queue is drained and its
///   pending hint is cleared.
/// - `commit_batch` takes 1..=[`MAX_DERIVATIONS_PER_RECORD`] distinct memories
///   of one space and answers one outcome per member, in input order, for a
///   prefix of the batch. An answered member is committed or refused; the
///   unanswered members stay queued. An error commits no member.
///
/// [`MAX_DERIVATIONS_PER_RECORD`]: brain_metadata::MAX_DERIVATIONS_PER_RECORD
pub trait SpaceDerivationPort {
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>>;
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>>;
    fn commit_batch(
        &self,
        target: SpaceDerivationTarget,
        settlements: Vec<(MemoryId, DerivationSettlement)>,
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

    /// Items left out: retractions, first-person statements, statements and
    /// relations with an invalid name, items with an invalid text or confidence, endpoints that name no mintable
    /// referent, entity items when the memory has no subject, and items
    /// beyond the per-record caps.
    pub fn dropped(&self) -> u32 {
        self.dropped
    }
}

/// Maps one memory's extracted items to its derivation graph.
///
/// - Entity mentions dedupe on (type, normalised surface), keeping the most
///   confident spelling. A mention with no parsable type is a
///   `brain:Concept`, unless a typed mention names the same surface.
/// - A statement or relation endpoint resolves by normalised surface to the
///   most confident mention of that surface. An unmatched endpoint becomes a
///   `brain:Concept` entity when its surface names a mintable referent, and
///   its item is dropped otherwise (a pronoun, a date, a quantity).
/// - A memory-anchored statement takes the memory as its subject.
/// - An Event without a time is a Fact; a time on a non-Event is ignored.
/// - Statements and relations are kept by descending confidence up to their
///   caps; their endpoints take entity slots first, and the remaining slots
///   go to the most confident unreferenced mentions.
/// - A memory without a subject keeps only memory-anchored statements with
///   text objects; the graph then names no entity.
pub fn plan_space_graph(
    input: &SpaceDerivationInput,
    items: &[ExtractedItem],
) -> PlannedSpaceGraph {
    let mut planner = Planner::new(input.subject().is_some());
    for item in items {
        planner.offer(item);
    }
    planner.finish()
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

struct Planner {
    has_subject: bool,
    mentions: Vec<MentionCandidate>,
    mention_index: HashMap<(String, String), usize>,
    statements: Vec<StatementCandidate>,
    relations: Vec<RelationCandidate>,
    dropped: u32,
    order: usize,
}

impl Planner {
    fn new(has_subject: bool) -> Self {
        Self {
            has_subject,
            mentions: Vec::new(),
            mention_index: HashMap::new(),
            statements: Vec::new(),
            relations: Vec::new(),
            dropped: 0,
            order: 0,
        }
    }

    fn offer(&mut self, item: &ExtractedItem) {
        self.order += 1;
        let kept = match item {
            ExtractedItem::EntityMention(m) => {
                self.offer_entity(&m.entity_type_qname, &m.text, m.confidence)
            }
            ExtractedItem::StatementMention(m) => self.offer_statement(m),
            ExtractedItem::RelationMention(m) => self.offer_relation(m),
        };
        if !kept {
            self.dropped += 1;
        }
    }

    fn offer_entity(&mut self, qname: &str, text: &str, confidence: f32) -> bool {
        if !self.has_subject || !valid_confidence(confidence) {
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

    fn offer_statement(&mut self, m: &StatementMention) -> bool {
        if m.retract || m.subject_is_self || !valid_confidence(m.confidence) {
            return false;
        }
        let Ok(predicate) = QualifiedName::parse(&m.predicate_qname) else {
            return false;
        };
        let subject = if m.subject_is_memory {
            Endpoint::Memory
        } else {
            match m.subject_text.as_deref().and_then(surface_of) {
                Some((spelling, surface)) if self.has_subject => {
                    Endpoint::Surface { spelling, surface }
                }
                _ => return false,
            }
        };
        let Some(object_text) = m.object_text.as_deref() else {
            return false;
        };
        let object = if m.object_is_entity && self.has_subject {
            match surface_of(object_text) {
                Some((spelling, surface)) => ObjectCandidate::Surface { spelling, surface },
                None => return false,
            }
        } else {
            let text = object_text.trim();
            if text.is_empty() || text.len() > MAX_DERIVED_TEXT_BYTES {
                return false;
            }
            ObjectCandidate::Text(text.to_owned())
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
            is_stateful: m.is_stateful,
            event_at_unix_nanos,
            order: self.order,
        });
        true
    }

    fn offer_relation(&mut self, m: &RelationMention) -> bool {
        if !self.has_subject || !valid_confidence(m.confidence) {
            return false;
        }
        let (
            Ok(relation_type),
            Some((from_spelling, from_surface)),
            Some((to_spelling, to_surface)),
        ) = (
            QualifiedName::parse(&m.relation_type_qname),
            surface_of(&m.subject_text),
            surface_of(&m.object_text),
        )
        else {
            return false;
        };
        if from_surface == to_surface {
            return false;
        }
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

    fn finish(mut self) -> PlannedSpaceGraph {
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
        let mut relations = std::mem::take(&mut self.relations);
        statements.sort_by(|a, b| by_confidence(a.confidence, a.order, b.confidence, b.order));
        relations.sort_by(|a, b| by_confidence(a.confidence, a.order, b.confidence, b.order));

        let mut slots = EntitySlots::new(&self.mentions);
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

        match DerivedGraph::new(entities, derived_statements, derived_relations) {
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
    DerivedStatement::new(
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
    .ok()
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
    use brain_core::{MemoryId, MemoryKind, SessionId, StatementKind, SubjectId};
    use brain_extractors::{EntityMention, ExtractedItem, RelationMention, StatementMention};
    use brain_metadata::{DerivedNode, DerivedObject, MAX_DERIVED_STATEMENTS};

    use super::{plan_space_graph, SpaceDerivationInput};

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
            extractor_version: 1,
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
            extractor_version: 1,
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
        let planned = plan_space_graph(&input(subject()), &items);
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
                extractor_version: 1,
            }),
        ];
        let planned = plan_space_graph(&input(subject()), &items);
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

    #[test]
    fn retractions_and_first_person_statements_are_dropped_and_counted() {
        let mut retract = statement("Alice", "brain:works_at", "Google", 0.9);
        retract.retract = true;
        let mut first_person = statement("I", "brain:prefers", "dark roast", 0.9);
        first_person.subject_is_self = true;
        let items = [
            ExtractedItem::StatementMention(retract),
            ExtractedItem::StatementMention(first_person),
        ];
        let planned = plan_space_graph(&input(subject()), &items);
        assert_eq!(planned.dropped(), 2);
        assert!(planned.into_graph().is_empty());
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
        let graph = plan_space_graph(&input(subject()), &items).into_graph();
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
    fn a_memory_without_a_subject_keeps_only_memory_statements_with_text_objects() {
        let mut memory_event = statement("", "brain:occurred_at", "Acme Corporation", 0.7);
        memory_event.subject_text = None;
        memory_event.subject_is_memory = true;
        memory_event.object_is_entity = true;
        let items = [
            entity("brain:Person", "Alice Johnson", 0.9),
            ExtractedItem::StatementMention(statement("Alice", "brain:works_at", "Acme", 0.9)),
            ExtractedItem::StatementMention(memory_event),
        ];
        let planned = plan_space_graph(&input(None), &items);
        assert_eq!(planned.dropped(), 2);
        let graph = planned.into_graph();
        assert!(graph.entities().is_empty());
        assert_eq!(graph.statements().len(), 1);
        assert_eq!(graph.statements()[0].subject(), DerivedNode::Memory);
        assert_eq!(
            graph.statements()[0].object(),
            &DerivedObject::Text("Acme Corporation".into())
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
        let planned = plan_space_graph(&input(subject()), &items);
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
        let planned = plan_space_graph(&input(subject()), &items);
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
        let planned = plan_space_graph(&input(subject()), &items);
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
}
