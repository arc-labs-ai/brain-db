//! Graph projections over scoped claim access.

use brain_core::nodes::statement::StatementObject;
use brain_core::{EntityId, MemoryId, PredicateId, StatementId};
use redb::ReadTransaction;
use smallvec::SmallVec;

use crate::query_access::{
    CandidateRefusal, ClaimEnd, CursorBudget, CursorItem, IndexKey, ReadAdmission, ScopedRead,
    ScopedReadError, VisibleClaim,
};
use crate::statement::resolve::{modality_byte, polarity_byte};
use crate::tables::entity_mention::StoredValue;
use crate::tables::scope::RowScope;

/// Most admitted evidence memories one edge carries, in source order.
pub const STEP_EVIDENCE: usize = 2;

/// The world-time instant a read judges validity windows at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReadInstant(u64);

impl ReadInstant {
    #[must_use]
    pub const fn at_unix_nanos(unix_nanos: u64) -> Self {
        Self(unix_nanos)
    }

    #[must_use]
    pub const fn unix_nanos(self) -> u64 {
        self.0
    }
}

/// Which end of a step's claims the walking entity holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepEnd {
    /// The entity is each claim's subject; the step reaches objects.
    Subject,
    /// The entity is each claim's object; the step reaches subjects.
    Object,
}

/// What a step reaches at the far end of a claim.
#[derive(Clone, Debug, PartialEq)]
pub enum StepFar {
    Entity(EntityId),
    /// A literal, time or amount; the claim's value is the answer.
    Value(StoredValue),
}

/// One live claim a step crossed.
#[derive(Clone, Debug, PartialEq)]
pub struct StepEdge {
    statement: StatementId,
    predicate: PredicateId,
    far: StepFar,
    confidence: f32,
    sources: u32,
    evidence: SmallVec<[MemoryId; STEP_EVIDENCE]>,
    event_at_unix_nanos: Option<u64>,
}

impl StepEdge {
    /// An edge over `statement`: its first [`STEP_EVIDENCE`] admitted
    /// `evidence` memories are kept, and `sources` counts them all.
    #[must_use]
    pub fn new(
        statement: StatementId,
        predicate: PredicateId,
        far: StepFar,
        (confidence, sources): (f32, u32),
        evidence: &[MemoryId],
        event_at_unix_nanos: Option<u64>,
    ) -> Self {
        Self {
            statement,
            predicate,
            far,
            confidence,
            sources,
            evidence: evidence.iter().take(STEP_EVIDENCE).copied().collect(),
            event_at_unix_nanos,
        }
    }

    #[must_use]
    pub const fn statement(&self) -> StatementId {
        self.statement
    }

    #[must_use]
    pub const fn predicate(&self) -> PredicateId {
        self.predicate
    }

    #[must_use]
    pub const fn far(&self) -> &StepFar {
        &self.far
    }

    #[must_use]
    pub const fn confidence(&self) -> f32 {
        self.confidence
    }

    /// Distinct admitted memories the claim cites; zero for a claim stated
    /// directly.
    #[must_use]
    pub const fn sources(&self) -> u32 {
        self.sources
    }

    /// The first admitted memories the claim cites, in source order.
    #[must_use]
    pub fn evidence(&self) -> &[MemoryId] {
        &self.evidence
    }

    /// When the claim's event happened, for an event claim.
    #[must_use]
    pub const fn event_at_unix_nanos(&self) -> Option<u64> {
        self.event_at_unix_nanos
    }
}

/// One current claim under a sense that states the relation, whatever it
/// affirms or how it holds: a denial, a plan or a permission names the
/// relation between its ends as an actual claim does.
#[derive(Clone, Debug, PartialEq)]
pub struct StatedClaim {
    subject: EntityId,
    object: StatementObject,
    event_at_unix_nanos: Option<u64>,
}

impl StatedClaim {
    #[must_use]
    pub const fn subject(&self) -> EntityId {
        self.subject
    }

    #[must_use]
    pub const fn object(&self) -> &StatementObject {
        &self.object
    }

    /// When the claim's event happened, for an event claim.
    #[must_use]
    pub const fn event_at_unix_nanos(&self) -> Option<u64> {
        self.event_at_unix_nanos
    }
}

/// Rows a step read and refused, by reason.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefusalCounts {
    /// Displaced, withdrawn, or outside its validity window at the read instant.
    pub superseded: u32,
    pub denied: u32,
    /// States an intention, plan, obligation or possibility rather than what holds.
    pub modality: u32,
    /// The subject is not a resolved entity.
    pub unbound: u32,
    /// Cites only memories the reader may not read.
    pub not_admitted: u32,
}

impl RefusalCounts {
    pub fn add(&mut self, other: Self) {
        self.superseded += other.superseded;
        self.denied += other.denied;
        self.modality += other.modality;
        self.unbound += other.unbound;
        self.not_admitted += other.not_admitted;
    }

    #[must_use]
    pub const fn total(&self) -> u32 {
        self.superseded + self.denied + self.modality + self.unbound + self.not_admitted
    }
}

/// What one step read: index rows read, rows refused, and whether the
/// range held rows past the allowance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepOutcome {
    /// Index rows read; never more than the step's allowance.
    pub rows: u32,
    /// Point reads behind those rows: claims and their cited memories.
    pub lookups: u32,
    pub refused: RefusalCounts,
    /// The range held at least one row the allowance left unread.
    pub more: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum StepError {
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    Read(#[from] ScopedReadError),
}

/// Why a claim is not an edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    Superseded,
    Denied,
    Modality,
    Unbound,
    NotAdmitted,
}

impl RefusalCounts {
    fn count(&mut self, refusal: Refusal) {
        let counter = match refusal {
            Refusal::Superseded => &mut self.superseded,
            Refusal::Denied => &mut self.denied,
            Refusal::Modality => &mut self.modality,
            Refusal::Unbound => &mut self.unbound,
            Refusal::NotAdmitted => &mut self.not_admitted,
        };
        *counter += 1;
    }
}

/// Graph reads share the port's version and source admission under one pin.
pub struct StepRead<'t> {
    read: ScopedRead<'t>,
    at: ReadInstant,
}

impl<'t> StepRead<'t> {
    pub fn new(
        txn: &'t ReadTransaction,
        scope: RowScope,
        at: ReadInstant,
        admission: ReadAdmission<'t>,
    ) -> Result<Self, StepError> {
        Ok(Self {
            read: ScopedRead::open(
                txn,
                scope,
                None,
                Some(at.unix_nanos()),
                admission.with_evidence_limit(STEP_EVIDENCE),
            )?,
            at,
        })
    }

    #[must_use]
    pub fn with_source_cache(mut self, capacity: usize) -> Self {
        self.read = self.read.with_source_cache(capacity);
        self
    }

    #[must_use]
    pub const fn scope(&self) -> RowScope {
        self.read.scope()
    }

    #[must_use]
    pub const fn at(&self) -> ReadInstant {
        self.at
    }

    /// Append affirmed, actual claims binding the requested endpoint.
    pub fn edges(
        &self,
        entity: EntityId,
        sense: PredicateId,
        end: StepEnd,
        take: u32,
        out: &mut Vec<StepEdge>,
    ) -> Result<StepOutcome, StepError> {
        let key = IndexKey::Endpoint {
            end: match end {
                StepEnd::Subject => ClaimEnd::Subject,
                StepEnd::Object => ClaimEnd::Object,
            },
            entity,
            predicate: Some(sense),
        };
        self.scan(key, take, |claim| Self::edge(claim, end, out))
    }

    /// Append claims with entity subjects regardless of polarity or modality.
    pub fn stated(
        &self,
        sense: PredicateId,
        take: u32,
        out: &mut Vec<StatedClaim>,
    ) -> Result<StepOutcome, StepError> {
        self.scan(IndexKey::Predicate(sense), take, |claim| {
            let Some(subject) = claim.subject().as_entity() else {
                return Some(Refusal::Unbound);
            };
            out.push(StatedClaim {
                subject,
                object: claim.object().clone(),
                event_at_unix_nanos: claim.row().event_at_unix_nanos,
            });
            None
        })
    }

    fn edge(claim: &VisibleClaim, end: StepEnd, out: &mut Vec<StepEdge>) -> Option<Refusal> {
        let Some(subject) = claim.subject().as_entity() else {
            return Some(Refusal::Unbound);
        };
        let row = claim.row();
        if row.polarity != polarity_byte::AFFIRMED {
            return Some(Refusal::Denied);
        }
        if row.modality != modality_byte::ACTUAL {
            return Some(Refusal::Modality);
        }
        let far = match end {
            StepEnd::Object => StepFar::Entity(subject),
            StepEnd::Subject => match claim.object() {
                StatementObject::Entity(entity) => StepFar::Entity(*entity),
                StatementObject::Value(value) => StepFar::Value(StoredValue::of(value)),
                StatementObject::Memory(_) | StatementObject::Statement(_) => return None,
            },
        };
        out.push(StepEdge::new(
            row.statement_id(),
            PredicateId::from(row.predicate_id),
            far,
            (row.confidence, claim.evidence().count()),
            claim.evidence().sample(),
            row.event_at_unix_nanos,
        ));
        None
    }

    fn scan(
        &self,
        key: IndexKey,
        take: u32,
        mut project: impl FnMut(&VisibleClaim) -> Option<Refusal>,
    ) -> Result<StepOutcome, StepError> {
        let mut budget = CursorBudget::new(take as usize, usize::MAX, None);
        let mut cursor = self.read.cursor(key, &mut budget)?;
        let mut refused = RefusalCounts::default();
        let more = loop {
            let reason = match cursor.next(&mut budget)? {
                CursorItem::Claim(claim) => project(&claim),
                CursorItem::Refused(CandidateRefusal::Invisible) => Some(Refusal::Superseded),
                CursorItem::Refused(
                    CandidateRefusal::NotAdmitted | CandidateRefusal::UnavailableSources,
                ) => Some(Refusal::NotAdmitted),
                CursorItem::Refused(CandidateRefusal::DifferentVersion) => None,
                CursorItem::Exhausted => break false,
                CursorItem::Stopped(_) => break true,
                CursorItem::Entity(_) => unreachable!("graph steps seek claims"),
            };
            if let Some(reason) = reason {
                refused.count(reason);
            }
        };
        Ok(StepOutcome {
            rows: u32::try_from(budget.visited()).unwrap_or(u32::MAX),
            lookups: u32::try_from(budget.lookups()).unwrap_or(u32::MAX),
            refused,
            more,
        })
    }
}

#[cfg(test)]
#[path = "graph_step_tests.rs"]
mod tests;
