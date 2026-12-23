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

use brain_core::nodes::statement::{Statement, StatementObject, StatementValue, SubjectRef};
use brain_core::{
    ClaimModality, EntityId, MemoryId, Polarity, PredicateId, StatedTime, StatementId,
};
use brain_storage::wal::payload::SpaceEncodeStage;
use redb::ReadableTable;

use super::agency::{AgencyReadError, AgentKinds};
use crate::entity::ops::{entity_identity_get, EntityOpError};
use crate::statement::{statement_get, StatementOpError};
use crate::tables::statement::{STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_BY_OBJECT_ENTITY_TABLE};
use crate::{
    read_pipeline, MemoryPipeline, PipelineStageState, RowScope, SettlementError, Stage, WriteKey,
};

/// One live claim and whom it binds: its statement, its subject, the relation
/// it states, its value, whether it affirms or denies, whether it states what
/// holds or a commitment, and the world-time instant it holds from (its
/// `valid_from`, else its event time).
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
    /// The resolver left the subject pending: several candidates, or none.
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
        }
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
}

/// The evidence `memory` holds in the space `scope`: its extraction state and
/// each live claim it is evidence for, reading at most `limit` index rows. A
/// tombstoned or superseded statement is no claim, and neither is an index
/// row whose statement is gone.
///
/// - "I signed up for a pottery class" by Melanie, extracted → settled,
///   claims `[(Melanie, agent, sign_up_for, pottery class)]`.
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
        if let Some(claim) = live_binding(rtxn, StatementId::from_bytes(id), &mut subjects)? {
            claims.push(claim);
        }
    }
    Ok(MemoryEvidence::new(memory, extraction, claims))
}

/// Each live claim of the space `scope` whose value is the entity `thing`,
/// reading at most `limit` index rows.
///
/// - Chat "Nate keeps two turtles as pets", "Joanna loves the turtles" →
///   for the turtles `[(Nate, pets, turtles), (Joanna, love, turtles)]`.
///
/// # Errors
///
/// [`ClaimReadError`] when an index, statement or entity row cannot be read.
pub fn object_claims(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    thing: EntityId,
    limit: usize,
) -> Result<Vec<ClaimBinding>, ClaimReadError> {
    let mut claims = Vec::new();
    let table = match rtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(claims),
        Err(error) => return Err(error.into()),
    };
    let entity = thing.to_bytes();
    let lo = (
        scope.namespace_id,
        scope.space_id_bytes,
        entity,
        0u8,
        [0u8; 16],
    );
    let hi = (
        scope.namespace_id,
        scope.space_id_bytes,
        entity,
        u8::MAX,
        [0xFFu8; 16],
    );
    let mut subjects = SubjectKinds::new(scope);
    for entry in table.range(lo..=hi)?.take(limit) {
        let (_, id) = entry?;
        if let Some(claim) = live_binding(rtxn, StatementId::from_bytes(id.value()), &mut subjects)?
        {
            claims.push(claim);
        }
    }
    Ok(claims)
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
            SubjectRef::Pending(_) => return Ok(BoundSubject::Unbound(UnboundReason::Unresolved)),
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

/// The binding of the statement `id`, when it is live.
fn live_binding(
    rtxn: &redb::ReadTransaction,
    id: StatementId,
    subjects: &mut SubjectKinds,
) -> Result<Option<ClaimBinding>, ClaimReadError> {
    let Some(statement) = statement_get(rtxn, id)? else {
        return Ok(None);
    };
    if statement.tombstoned || statement.superseded_by.is_some() {
        return Ok(None);
    }
    Ok(Some(bind(
        &statement,
        subjects.subject(rtxn, statement.subject)?,
    )))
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
            .or(statement.event_at_unix_nanos),
    )
}

#[cfg(test)]
mod tests;
