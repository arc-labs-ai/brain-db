//! Who a stored claim binds.
//!
//! A claim is evidence about an entity only when its subject is that resolved
//! entity. A claim whose subject the resolver left pending, or a claim about
//! its own source memory, binds nobody: it is read and kept as
//! [`BoundSubject::Unbound`] so a caller can count it, and it is never
//! evidence for or against anyone. Mentions bind nobody either and are not
//! read here: naming someone in a turn is not a claim about them.
//!
//! A memory's evidence also says whether its extraction has settled, because
//! "no claim binds the subject" is evidence only once extraction has ended.

use brain_core::nodes::assertion_derivation::{DerivationReceipt, StageState};
use brain_core::nodes::relation::ValidityInterval;
use brain_core::nodes::statement::{Statement, StatementObject, StatementValue, SubjectRef};
use brain_core::nodes::{
    Assertion, DeclaredAgent, Modality, Polarity as AssertionPolarity, PredicateResolution,
    ReferenceLabel, ReferenceResolution, Role, StructuralSlot,
};
use brain_core::{
    ClaimModality, EntityId, MemoryId, Polarity, PredicateId, StatedTime, StatementId,
};
use brain_storage::wal::payload::SpaceEncodeStage;
use redb::ReadableTable;

use super::agency::{AgencyReadError, AgentKinds};
use crate::entity::ops::{entity_identity_get, EntityOpError};
use crate::query_access::{
    ClaimEnd, CursorBudget, CursorItem, IndexKey, ScopedRead, ScopedReadError,
};
use crate::space_assertion::{
    entity, fillers, subject_entity, AssertionProjection, AssertionTableError, SpaceAssertionTable,
};
use crate::statement::{statement_get, StatementOpError};
use crate::tables::memory::MemoryMetadata;
use crate::tables::statement::{
    object_index_bounds, STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_BY_OBJECT_ENTITY_TABLE,
};
use crate::{
    read_pipeline, MemoryPipeline, PipelineStageState, ReadInstant, RowScope, SettlementError,
    Stage, WriteKey,
};

/// One live claim and whom it binds: its statement, its subject, the relation
/// it states, its value, whether it affirms or denies, whether it states what
/// holds or a commitment, and the world-time instant it holds from (its
/// `valid_from`, else its event time, else the start of its occurred time).
#[derive(Clone, Debug, PartialEq)]
pub struct ClaimBinding {
    statement: StatementId,
    subject: BoundSubject,
    relation: PredicateId,
    value: ClaimValue,
    polarity: Polarity,
    modality: ClaimModality,
    since: Option<u64>,
}

impl ClaimBinding {
    #[must_use]
    pub const fn new(
        statement: StatementId,
        subject: BoundSubject,
        relation: PredicateId,
        value: ClaimValue,
        polarity: Polarity,
        modality: ClaimModality,
        since: Option<u64>,
    ) -> Self {
        Self {
            statement,
            subject,
            relation,
            value,
            polarity,
            modality,
            since,
        }
    }

    #[must_use]
    pub const fn statement(&self) -> StatementId {
        self.statement
    }

    #[must_use]
    pub const fn subject(&self) -> BoundSubject {
        self.subject
    }

    /// The entity the claim binds, when its subject is a resolved entity.
    #[must_use]
    pub const fn bound_entity(&self) -> Option<EntityId> {
        match self.subject {
            BoundSubject::Entity { id, .. } => Some(id),
            BoundSubject::Unbound(_) => None,
        }
    }

    #[must_use]
    pub const fn relation(&self) -> PredicateId {
        self.relation
    }

    #[must_use]
    pub const fn value(&self) -> &ClaimValue {
        &self.value
    }

    /// Takes the claimed value from this evidence row.
    #[must_use]
    pub fn into_value(self) -> ClaimValue {
        self.value
    }

    #[must_use]
    pub const fn polarity(&self) -> Polarity {
        self.polarity
    }

    #[must_use]
    pub const fn denied(&self) -> bool {
        self.polarity.is_denied()
    }

    #[must_use]
    pub const fn modality(&self) -> ClaimModality {
        self.modality
    }

    #[must_use]
    pub const fn since(&self) -> Option<u64> {
        self.since
    }
}

/// The subject a claim binds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoundSubject {
    /// A resolved entity; `agent` when the schema in force marks its recorded
    /// kind as an agent's ([`AgentKinds`]). An entity with no recorded kind is
    /// not an agent.
    Entity { id: EntityId, agent: bool },
    /// No entity: kept and counted, never evidence about anyone.
    Unbound(UnboundReason),
}

/// Why a claim binds no entity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnboundReason {
    /// The resolver left the subject pending (several candidates, or none),
    /// or the subject is words no entity is bound to.
    Unresolved,
    /// The claim is about its own source memory, not an entity.
    SourceMemory,
}

/// The value a claim states.
#[derive(Clone, Debug, PartialEq)]
pub enum ClaimValue {
    /// An entity, compared by id.
    Entity(EntityId),
    /// Words, compared after folding.
    Literal(Literal),
    /// A count or measure, compared by number.
    Quantity(Quantity),
    /// A point or a stated time, compared by its normalized form.
    Time(ClaimTime),
    /// A yes-or-no property value.
    Flag(bool),
    /// No comparable value: no object, opaque bytes, a memory or a statement.
    None,
}

impl ClaimValue {
    /// The value of a statement whose object is `object`.
    #[must_use]
    pub fn of(object: &StatementObject) -> Self {
        match object {
            StatementObject::Entity(id) => Self::Entity(*id),
            StatementObject::Value(value) => match value {
                StatementValue::Text(text) => {
                    Literal::normalized(text).map_or(Self::None, Self::Literal)
                }
                StatementValue::Integer(count) => Self::Quantity(Quantity::Integer(*count)),
                StatementValue::Float(measure) => Self::Quantity(Quantity::Decimal(*measure)),
                StatementValue::Bool(flag) => Self::Flag(*flag),
                StatementValue::UnixNanos(at) => Self::Time(ClaimTime::Instant(*at)),
                StatementValue::Time(stated) => Self::Time(ClaimTime::Stated(stated.clone())),
                StatementValue::Blob(_) => Self::None,
            },
            StatementObject::Memory(_) | StatementObject::Statement(_) => Self::None,
        }
    }

    /// The entity the value names, when it names one.
    #[must_use]
    pub const fn entity(&self) -> Option<EntityId> {
        match self {
            Self::Entity(id) => Some(*id),
            _ => None,
        }
    }
}

/// A literal value's text: lower-cased, trimmed, with each whitespace run
/// as one space. Never empty.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Literal(Box<str>);

impl Literal {
    /// The normalized form of `text`; `None` when it holds no word.
    #[must_use]
    pub fn normalized(text: &str) -> Option<Self> {
        let mut folded = String::with_capacity(text.len());
        for word in text.split_whitespace() {
            if !folded.is_empty() {
                folded.push(' ');
            }
            folded.extend(word.chars().flat_map(char::to_lowercase));
        }
        (!folded.is_empty()).then(|| Self(folded.into_boxed_str()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A numeric value. Two integers compare exactly; any other pair compares as
/// numbers, so `3` equals `3.0`.
#[derive(Clone, Copy, Debug)]
pub enum Quantity {
    Integer(i64),
    Decimal(f64),
}

impl Quantity {
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub const fn as_f64(self) -> f64 {
        match self {
            Self::Integer(count) => count as f64,
            Self::Decimal(measure) => measure,
        }
    }
}

impl PartialEq for Quantity {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Integer(left), Self::Integer(right)) => left == right,
            _ => self.as_f64() == other.as_f64(),
        }
    }
}

/// A time value: an instant on the timeline, or a time as its source states
/// it (a date, a time of day, a period).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ClaimTime {
    Instant(u64),
    Stated(StatedTime),
}

/// Whether a memory's extraction has ended, so that the absence of a claim
/// in it says something.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExtractionState {
    /// Extraction and the stages that index its claims have ended, or
    /// extraction was skipped: the memory's claims are all stored.
    Settled,
    /// Extraction has not ended, or no pipeline is recorded for the memory.
    Pending,
    /// Extraction or a stage indexing its claims failed terminally: the
    /// memory's claims may be missing.
    Failed,
}

impl ExtractionState {
    /// The extraction state a memory's recorded `pipeline` shows.
    #[must_use]
    pub fn of(pipeline: Option<&MemoryPipeline>) -> Self {
        let Some(pipeline) = pipeline else {
            return Self::Pending;
        };
        if pipeline.settled() {
            return Self::Settled;
        }
        if pipeline.holds(SpaceEncodeStage::Extractor) {
            return Self::Pending;
        }
        if pipeline.extraction_failed() {
            return Self::Failed;
        }
        match pipeline.stage(Stage::Extraction).map(|entry| entry.state()) {
            Some(PipelineStageState::Completed | PipelineStageState::Skipped) => Self::Settled,
            _ => Self::Pending,
        }
    }

    /// Whether every claim of the memory is stored.
    #[must_use]
    pub const fn is_settled(self) -> bool {
        matches!(self, Self::Settled)
    }
}

/// One memory's evidence: its extraction state and the live claims it is
/// evidence for, bound or not.
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryEvidence {
    memory: MemoryId,
    extraction: ExtractionState,
    claims: Vec<ClaimBinding>,
    references: SubjectReferences,
}

impl MemoryEvidence {
    #[must_use]
    pub const fn new(
        memory: MemoryId,
        extraction: ExtractionState,
        claims: Vec<ClaimBinding>,
    ) -> Self {
        Self {
            memory,
            extraction,
            claims,
            references: SubjectReferences {
                bases: Vec::new(),
                unresolved: Vec::new(),
            },
        }
    }

    /// This evidence with the subject references its memory's assertions
    /// record.
    #[must_use]
    pub fn with_references(mut self, references: SubjectReferences) -> Self {
        self.references = references;
        self
    }

    /// How the subject of the claim `statement` was decided in this memory;
    /// [`SubjectBasis::Unrecorded`] when no assertion of the memory records it.
    #[must_use]
    pub fn basis(&self, statement: StatementId) -> SubjectBasis {
        self.references
            .bases
            .iter()
            .find(|(id, _)| *id == statement)
            .map_or(SubjectBasis::Unrecorded, |(_, basis)| *basis)
    }

    /// The facts the memory states whose subject no reference resolved.
    #[must_use]
    pub fn unresolved(&self) -> &[UnresolvedFact] {
        &self.references.unresolved
    }

    #[must_use]
    pub const fn memory(&self) -> MemoryId {
        self.memory
    }

    #[must_use]
    pub const fn extraction(&self) -> ExtractionState {
        self.extraction
    }

    #[must_use]
    pub fn claims(&self) -> &[ClaimBinding] {
        &self.claims
    }

    /// Takes the claims while keeping the memory's extraction state and references.
    pub fn take_claims(&mut self) -> Vec<ClaimBinding> {
        std::mem::take(&mut self.claims)
    }

    /// The claims whose subject is a resolved entity.
    pub fn bound(&self) -> impl Iterator<Item = &ClaimBinding> {
        self.claims
            .iter()
            .filter(|claim| claim.bound_entity().is_some())
    }

    /// How many claims bind no entity.
    #[must_use]
    pub fn unbound(&self) -> usize {
        self.claims
            .iter()
            .filter(|claim| claim.bound_entity().is_none())
            .count()
    }
}

/// A fault reading claims or extraction state. Never reads as "no claim".
#[derive(Debug, thiserror::Error)]
pub enum ClaimReadError {
    #[error(transparent)]
    Scoped(#[from] ScopedReadError),

    #[error("claim index storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("claim index table: {0}")]
    Table(#[from] redb::TableError),
    #[error("statement read: {0}")]
    Statement(#[from] StatementOpError),
    #[error("subject entity read: {0}")]
    Entity(#[from] EntityOpError),
    #[error("extraction state read: {0}")]
    Settlement(#[from] SettlementError),
    #[error("agent kinds read: {0}")]
    Agency(#[from] AgencyReadError),
    #[error("assertion set read: {0}")]
    Assertion(#[from] AssertionTableError),
}

/// The evidence `memory` holds in the space `scope`: its extraction state and
/// each live claim it evidences in force at `at`, reading at most `limit`
/// index rows. Tombstoned, superseded and out-of-window statements carry
/// no evidence at that instant.
///
/// - "I enrolled in a weaving class" by Veyrana, extracted → settled,
///   claims `[(Veyrana, agent, sign_up_for, weaving class)]`.
/// - The same turn before its extractor ran → pending, no claim.
///
/// # Errors
///
/// [`ClaimReadError`] when an index, statement, entity or pipeline row cannot
/// be read.
pub fn memory_evidence(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    at: ReadInstant,
    limit: usize,
) -> Result<MemoryEvidence, ClaimReadError> {
    let pipeline = match WriteKey::for_memory(rtxn, memory)? {
        Some(write) => read_pipeline(rtxn, write)?,
        None => None,
    };
    let extraction = ExtractionState::of(pipeline.as_ref());
    let mut claims = Vec::new();
    let table = match rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => {
            return Ok(MemoryEvidence::new(memory, extraction, claims));
        }
        Err(error) => return Err(error.into()),
    };
    let mid = memory.to_be_bytes();
    let lo = (scope.namespace_id, scope.space_id_bytes, mid, [0u8; 16]);
    let hi = (scope.namespace_id, scope.space_id_bytes, mid, [0xFFu8; 16]);
    let mut subjects = SubjectKinds::new(scope);
    for entry in table.range(lo..=hi)?.take(limit) {
        let (key, _) = entry?;
        let (_, _, _, id) = key.value();
        if let Some(claim) = live_binding(rtxn, StatementId::from_bytes(id), at, &mut subjects)? {
            claims.push(claim);
        }
    }
    Ok(MemoryEvidence::new(memory, extraction, claims))
}

/// Each live claim of `scope` in force at `at` whose value is the entity `thing`,
/// reading at most `limit` index rows.
///
/// - Chat "Velk keeps two ferrets as pets", "Jivara loves the ferrets" →
///   for the ferrets `[(Velk, pets, ferrets), (Jivara, love, ferrets)]`.
///
/// # Errors
///
/// [`ClaimReadError`] when an index, statement or entity row cannot be read.
pub fn object_claims(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    thing: EntityId,
    at: ReadInstant,
    limit: usize,
) -> Result<Vec<ClaimBinding>, ClaimReadError> {
    let mut claims = Vec::new();
    let table = match rtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(claims),
        Err(error) => return Err(error.into()),
    };
    let (lo, hi) = object_index_bounds(scope, thing.to_bytes(), None);
    let mut subjects = SubjectKinds::new(scope);
    for entry in table.range(lo..=hi)?.take(limit) {
        let (_, id) = entry?;
        if let Some(claim) =
            live_binding(rtxn, StatementId::from_bytes(id.value()), at, &mut subjects)?
        {
            claims.push(claim);
        }
    }
    Ok(claims)
}

impl ScopedRead<'_> {
    /// Read the pinned claim versions citing a memory and its extraction state.
    pub fn memory_evidence(
        &self,
        memory: MemoryId,
        budget: &mut CursorBudget,
    ) -> Result<MemoryEvidence, ClaimReadError> {
        let txn = self.transaction();
        let pipeline = match WriteKey::for_memory(txn, memory)? {
            Some(write) => read_pipeline(txn, write)?,
            None => None,
        };
        Ok(MemoryEvidence::new(
            memory,
            ExtractionState::of(pipeline.as_ref()),
            self.claim_bindings(IndexKey::Source(memory), budget)?,
        ))
    }

    pub fn claims_about(
        &self,
        thing: EntityId,
        predicate: Option<PredicateId>,
        budget: &mut CursorBudget,
    ) -> Result<Vec<ClaimBinding>, ClaimReadError> {
        self.claim_bindings(
            IndexKey::Endpoint {
                end: ClaimEnd::Object,
                entity: thing,
                predicate,
            },
            budget,
        )
    }

    fn claim_bindings(
        &self,
        key: IndexKey,
        budget: &mut CursorBudget,
    ) -> Result<Vec<ClaimBinding>, ClaimReadError> {
        let mut subjects = SubjectKinds::new(self.scope());
        let mut cursor = self.cursor(key, budget)?;
        let mut bindings = Vec::new();
        loop {
            match cursor.next(budget)? {
                CursorItem::Claim(claim) => {
                    let statement = claim.statement()?;
                    let subject = subjects.subject(self.transaction(), statement.subject)?;
                    bindings.push(bind(&statement, subject));
                }
                CursorItem::Refused(_) | CursorItem::Entity(_) => {}
                CursorItem::Exhausted => return Ok(bindings),
                CursorItem::Stopped(stop) => return Err(ScopedReadError::Stopped(stop).into()),
            }
        }
    }
}

/// Whether each subject entity read so far is an agent, read once per entity
/// against the agent kinds of the space `scope`, read once when first needed.
struct SubjectKinds {
    scope: RowScope,
    agents: Option<AgentKinds>,
    seen: Vec<(EntityId, bool)>,
}

impl SubjectKinds {
    const fn new(scope: RowScope) -> Self {
        Self {
            scope,
            agents: None,
            seen: Vec::new(),
        }
    }

    fn subject(
        &mut self,
        rtxn: &redb::ReadTransaction,
        subject: SubjectRef,
    ) -> Result<BoundSubject, ClaimReadError> {
        let id = match subject {
            SubjectRef::Entity(id) => id,
            SubjectRef::Pending(_) | SubjectRef::Literal(_) => {
                return Ok(BoundSubject::Unbound(UnboundReason::Unresolved));
            }
            SubjectRef::Memory(_) => {
                return Ok(BoundSubject::Unbound(UnboundReason::SourceMemory));
            }
        };
        if let Some((_, agent)) = self.seen.iter().find(|(known, _)| *known == id) {
            return Ok(BoundSubject::Entity { id, agent: *agent });
        }
        let agent = match entity_identity_get(rtxn, id)?.and_then(|row| row.kind) {
            Some(kind) => {
                let agents = match &mut self.agents {
                    Some(agents) => agents,
                    agents => agents.insert(AgentKinds::of_space(rtxn, self.scope)?),
                };
                agents.names_agent(&kind)
            }
            None => false,
        };
        self.seen.push((id, agent));
        Ok(BoundSubject::Entity { id, agent })
    }
}

/// The binding of the statement `id`, when it is live and in force at `at`.
fn live_binding(
    rtxn: &redb::ReadTransaction,
    id: StatementId,
    at: ReadInstant,
    subjects: &mut SubjectKinds,
) -> Result<Option<ClaimBinding>, ClaimReadError> {
    let Some(statement) = statement_get(rtxn, id)? else {
        return Ok(None);
    };
    if statement.tombstoned
        || statement.superseded_by.is_some()
        || !ValidityInterval::stored(
            statement.valid_from_unix_nanos,
            statement.valid_to_unix_nanos,
        )
        .holds_at(at.unix_nanos())
    {
        return Ok(None);
    }
    let subject = subjects.subject(rtxn, statement.subject)?;
    Ok(Some(bind(&statement, subject)))
}

fn bind(statement: &Statement, subject: BoundSubject) -> ClaimBinding {
    ClaimBinding::new(
        statement.id,
        subject,
        statement.predicate,
        ClaimValue::of(&statement.object),
        statement.polarity,
        statement.modality,
        statement
            .valid_from_unix_nanos
            .or(statement.event_at_unix_nanos)
            .or_else(|| {
                statement
                    .occurred
                    .and_then(brain_core::OccurredTime::start_after_epoch)
            }),
    )
}

/// How the subject of a claim was decided, as the assertion of the memory
/// that projected the claim records it.
///
/// - Chat "I adopted a dog" by Alice → `declared(creator)`.
/// - Code review "it leaks connections", it → payments-api → `composer(pro_form)`.
/// - A claim written directly, with no assertion of the memory → `unrecorded`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubjectBasis {
    /// The source context declares the agent the subject's words denote.
    Declared(DeclaredAgent),
    /// The composer named or resolved the referent: model-derived. `None`
    /// when the subject's role carries no reference label.
    Composer(Option<ReferenceLabel>),
    /// The subject's words bind no individual: the composer declared them
    /// generic.
    Unresolved,
    /// No assertion of the memory records how the subject was decided.
    Unrecorded,
}

impl SubjectBasis {
    /// The basis the reference record `reference` gives a bound subject.
    pub fn of(reference: Option<&brain_core::nodes::RoleReference>) -> Self {
        match reference {
            None => Self::Composer(None),
            Some(reference) => match reference.resolution() {
                ReferenceResolution::Declared(agent) => Self::Declared(agent),
                // An identity rule joined words to a name the composer gave:
                // the name, and so the binding, is model-derived.
                ReferenceResolution::Composer | ReferenceResolution::Identity(_) => {
                    Self::Composer(Some(reference.label()))
                }
                ReferenceResolution::Generic => Self::Unresolved,
            },
        }
    }

    /// Whether a claim with this basis binds its subject: every basis but
    /// [`Self::Unresolved`].
    #[must_use]
    pub const fn binds(self) -> bool {
        !matches!(self, Self::Unresolved)
    }
}

/// The relation of a fact whose subject no reference resolved.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UnresolvedRelation {
    /// A predicate the schema declares.
    Declared(PredicateId),
    /// An open predicate, by the base form the composer gave it.
    Open(Box<str>),
}

/// An actual, unnested fact a memory states whose subject is cited words no
/// reference resolved ("she adopted the dog", nothing naming her). It files
/// no claim and is never evidence about anyone; it only shows that the memory
/// says something its claims cannot attribute.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnresolvedFact {
    relation: UnresolvedRelation,
    record: UnresolvedRecord,
}

/// How a memory keeps a fact whose subject no reference resolved.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UnresolvedRecord {
    /// A stored assertion, with the entity its object names and its polarity.
    Stored {
        object: Option<EntityId>,
        denied: bool,
    },
    /// A refusal on the memory's receipt: the write gate refused the fact for
    /// its subject and kept only its relation and the subject's words.
    Refused,
}

impl UnresolvedFact {
    #[must_use]
    pub const fn new(relation: UnresolvedRelation, object: Option<EntityId>, denied: bool) -> Self {
        Self {
            relation,
            record: UnresolvedRecord::Stored { object, denied },
        }
    }

    /// A fact of `relation` the write gate refused for its subject: whom it
    /// concerns and what it is about are unknown.
    #[must_use]
    pub const fn refused(relation: UnresolvedRelation) -> Self {
        Self {
            relation,
            record: UnresolvedRecord::Refused,
        }
    }

    #[must_use]
    pub const fn relation(&self) -> &UnresolvedRelation {
        &self.relation
    }

    /// The entity the fact's object names, when it names one; `None` for a
    /// refused fact, whose object is not on record.
    #[must_use]
    pub const fn object(&self) -> Option<EntityId> {
        match self.record {
            UnresolvedRecord::Stored { object, .. } => object,
            UnresolvedRecord::Refused => None,
        }
    }

    #[must_use]
    pub const fn denied(&self) -> bool {
        matches!(self.record, UnresolvedRecord::Stored { denied: true, .. })
    }

    /// Whether the write gate refused the fact, so only its relation is on
    /// record.
    #[must_use]
    pub const fn is_refused(&self) -> bool {
        matches!(self.record, UnresolvedRecord::Refused)
    }

    /// The unresolved fact `assertion` states, when it is an actual, unnested
    /// fact with a predicate whose subject role holds no entity.
    fn of(assertion: &Assertion) -> Option<Self> {
        if assertion.nested()
            || assertion.modality() != Modality::Actual
            || subject_entity(assertion).is_some()
            || !assertion
                .roles()
                .iter()
                .any(|role| matches!(role, Role::Subject(_)))
        {
            return None;
        }
        let relation = match assertion.predicate()?.resolution() {
            PredicateResolution::Declared(id) => UnresolvedRelation::Declared(id),
            PredicateResolution::Open => {
                UnresolvedRelation::Open(assertion.predicate()?.base_form().into())
            }
        };
        let object = fillers(assertion)
            .find(|(slot, _)| *slot == StructuralSlot::Object)
            .and_then(|(_, filler)| entity(filler));
        Some(Self::new(
            relation,
            object,
            assertion.polarity() == AssertionPolarity::Negative,
        ))
    }
}

/// What a memory's assertions record about its claims' subjects: how each
/// claim's subject was decided, and the facts whose subject nothing resolved.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SubjectReferences {
    bases: Vec<(StatementId, SubjectBasis)>,
    unresolved: Vec<UnresolvedFact>,
}

impl SubjectReferences {
    #[must_use]
    pub const fn new(
        bases: Vec<(StatementId, SubjectBasis)>,
        unresolved: Vec<UnresolvedFact>,
    ) -> Self {
        Self { bases, unresolved }
    }
}

/// The subject references the assertion set of `source` records for
/// `claims`, its live claims, read through `assertions` with the memory's
/// `text`. A claim's basis is the reference record of the first role of its
/// projecting assertion that the claim's subject fills; a claim no assertion
/// of the memory projects is unrecorded. A memory with no stored assertion
/// set records nothing.
///
/// - Chat "I adopted a dog" by Alice → `[(adopt, declared(creator))]`.
/// - Chat "she adopted the dog", nothing naming her → no basis, one
///   unresolved fact `adopt · dog`.
/// - Note "She started metformin", refused because nothing names her → one
///   refused unresolved fact `start`, about nothing on record.
///
/// # Errors
///
/// [`ClaimReadError`] when the assertion set or a projection row cannot be
/// read or opened.
pub fn subject_references(
    rtxn: &redb::ReadTransaction,
    assertions: &SpaceAssertionTable<'_>,
    source: &MemoryMetadata,
    text: &str,
    claims: &[ClaimBinding],
) -> Result<SubjectReferences, ClaimReadError> {
    let memory = source.memory_id();
    let Some((_, rows)) = assertions.read(rtxn, memory, source.subject(), text)? else {
        return Ok(SubjectReferences::default());
    };
    let mut bases = Vec::with_capacity(claims.len());
    let mut projecting: Vec<u32> = Vec::new();
    for claim in claims {
        let Some(subject) = claim.bound_entity() else {
            continue;
        };
        for (_, origin) in AssertionProjection::Statement(claim.statement()).sources(
            rtxn,
            &[memory],
            rows.assertions().len().max(1),
        )? {
            if !projecting.contains(&origin.ordinal()) {
                projecting.push(origin.ordinal());
            }
            let Some(row) = rows.rows().find(|row| row.id() == origin) else {
                continue;
            };
            if bases.iter().any(|(id, _)| *id == claim.statement()) {
                continue;
            }
            if let Some((_, filler)) =
                fillers(row.assertion()).find(|(_, filler)| entity(filler) == Some(subject))
            {
                bases.push((
                    claim.statement(),
                    SubjectBasis::of(filler.reference.as_ref()),
                ));
            }
        }
    }
    let mut unresolved: Vec<UnresolvedFact> = rows
        .rows()
        .filter(|row| !projecting.contains(&row.id().ordinal()))
        .filter_map(|row| UnresolvedFact::of(row.assertion()))
        .collect();
    unresolved.extend(refused_facts(rows.receipt()));
    Ok(SubjectReferences::new(bases, unresolved))
}

/// The facts `receipt`'s compose stage refused for their subjects, each by
/// the relation it kept, at most one per composed fact.
fn refused_facts(receipt: &DerivationReceipt) -> impl Iterator<Item = UnresolvedFact> + '_ {
    let outcomes = match receipt.compose() {
        StageState::Completed(compose) => compose.outcomes(),
        StageState::NotRun | StageState::Failed(_) => &[],
    };
    outcomes.iter().filter_map(|row| {
        let fact = row.outcome.refusal()?.fact()?;
        Some(UnresolvedFact::refused(UnresolvedRelation::Open(
            fact.relation().into(),
        )))
    })
}

#[cfg(test)]
mod tests;
