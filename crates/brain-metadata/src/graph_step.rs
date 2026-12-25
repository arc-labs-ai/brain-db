//! One step of a graph walk: the live claims under one relation sense that
//! hold an entity at one end, read as one index range.
//!
//! This is the single place a read decides whether a stored claim is a live
//! edge. A claim is an edge only when it is current at the read instant
//! (neither displaced, withdrawn nor outside its validity window), affirms
//! its object, states what actually holds, binds a resolved subject, and
//! cites a source memory the reader is admitted to or was stated directly.
//! The planner's relation join and the executor's walk both read through
//! [`StepRead::edges`], so they never disagree about which claims are live.

use std::cell::RefCell;
use std::collections::{hash_map::Entry, HashMap};

use brain_core::nodes::relation::ValidityInterval;
use brain_core::nodes::statement::StatementObject;
use brain_core::{EntityId, MemoryId, PredicateId, StatementId};
use redb::{ReadOnlyTable, ReadTransaction, ReadableTable};
use smallvec::SmallVec;

use crate::statement::resolve::{modality_byte, polarity_byte};
use crate::tables::entity_mention::StoredValue;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    cell_index_bounds, decode_object, object_index_bounds, subject_kind_byte, OpenStatementRows,
    StatementMetadata, STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_OBJECT_ENTITY_TABLE,
    STATEMENTS_BY_PREDICATE_ID_TABLE,
};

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

/// A live claim's admitted source count and first admitted sources.
type Admitted = (u32, SmallVec<[MemoryId; STEP_EVIDENCE]>);

/// Step reads over one space's pinned snapshot, as of one instant, for one
/// reader.
pub struct StepRead<'t> {
    txn: &'t ReadTransaction,
    scope: RowScope,
    at: ReadInstant,
    admits: &'t dyn Fn(&MemoryMetadata) -> bool,
    // Admission is fixed for this snapshot and reader. Each entry consumes
    // one lookup from the caller's inventory or walk budget.
    admitted: RefCell<HashMap<MemoryId, bool>>,
}

impl<'t> StepRead<'t> {
    #[must_use]
    pub fn new(
        txn: &'t ReadTransaction,
        scope: RowScope,
        at: ReadInstant,
        admits: &'t dyn Fn(&MemoryMetadata) -> bool,
    ) -> Self {
        Self {
            txn,
            scope,
            at,
            admits,
            admitted: RefCell::new(HashMap::new()),
        }
    }

    #[must_use]
    pub const fn scope(&self) -> RowScope {
        self.scope
    }

    #[must_use]
    pub const fn at(&self) -> ReadInstant {
        self.at
    }

    /// The live claims under `sense` holding `entity` at `end`, appended to
    /// `out`: one key range of the cell index (`Subject`) or of the
    /// `(object, relation)` object index (`Object`), reading at most `take`
    /// index rows. A step never reads memory text.
    ///
    /// # Errors
    /// Storage errors.
    pub fn edges(
        &self,
        entity: EntityId,
        sense: PredicateId,
        end: StepEnd,
        take: u32,
        out: &mut Vec<StepEdge>,
    ) -> Result<StepOutcome, StepError> {
        let claims = self.txn.open_statement_rows()?;
        let memories = self.txn.open_table(MEMORIES_TABLE)?;
        let mut outcome = StepOutcome::default();
        match end {
            StepEnd::Subject => {
                let cells = self.txn.open_table(STATEMENTS_BY_CELL_TABLE)?;
                let (lo, hi) = cell_index_bounds(self.scope, entity.to_bytes(), sense.raw());
                let ids = cells
                    .range(lo..=hi)?
                    .map(|row| row.map(|(_, id)| id.value()));
                self.read(
                    ids,
                    (entity, sense, end),
                    take,
                    (&claims, &memories),
                    out,
                    &mut outcome,
                )?;
            }
            StepEnd::Object => {
                let objects = self.txn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?;
                let (lo, hi) =
                    object_index_bounds(self.scope, entity.to_bytes(), Some(sense.raw()));
                let ids = objects
                    .range(lo..=hi)?
                    .map(|row| row.map(|(_, id)| id.value()));
                self.read(
                    ids,
                    (entity, sense, end),
                    take,
                    (&claims, &memories),
                    out,
                    &mut outcome,
                )?;
            }
        }
        Ok(outcome)
    }

    /// The current claims under `sense` that bind a resolved subject and cite
    /// a source the reader is admitted to, whatever their polarity or
    /// modality, appended to `out`: one key range of the predicate index,
    /// reading at most `take` index rows.
    ///
    /// # Errors
    /// Storage errors.
    pub fn stated(
        &self,
        sense: PredicateId,
        take: u32,
        out: &mut Vec<StatedClaim>,
    ) -> Result<StepOutcome, StepError> {
        let claims = self.txn.open_statement_rows()?;
        let memories = self.txn.open_table(MEMORIES_TABLE)?;
        let index = self.txn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?;
        let (namespace, space) = (self.scope.namespace_id, self.scope.space_id_bytes);
        let mut ids = index.range(
            (namespace, space, sense.raw(), [0u8; 16])
                ..=(namespace, space, sense.raw(), [0xff; 16]),
        )?;
        let mut outcome = StepOutcome::default();
        loop {
            if outcome.rows == take {
                outcome.more = ids.next().transpose()?.is_some();
                return Ok(outcome);
            }
            let Some((key, _)) = ids.next().transpose()? else {
                return Ok(outcome);
            };
            outcome.rows += 1;
            outcome.lookups += 1;
            let Some(claim) = claims.get(key.value().3)?.map(|row| row.value()) else {
                continue;
            };
            if claim.scope() != self.scope || claim.predicate_id != sense.raw() {
                continue;
            }
            let Some(object) = decode_object(&claim.object_blob) else {
                continue;
            };
            if !self.is_current(&claim) {
                outcome.refused.count(Refusal::Superseded);
                continue;
            }
            match self.sources(&claim, &memories, &mut outcome.lookups)? {
                Ok(_) => out.push(StatedClaim {
                    subject: EntityId::from_bytes(claim.subject_entity_bytes),
                    object,
                    event_at_unix_nanos: claim.event_at_unix_nanos,
                }),
                Err(refusal) => outcome.refused.count(refusal),
            }
        }
    }

    fn read<I>(
        &self,
        mut ids: I,
        (entity, sense, end): (EntityId, PredicateId, StepEnd),
        take: u32,
        (claims, memories): (
            &impl ReadableTable<[u8; 16], StatementMetadata>,
            &ReadOnlyTable<[u8; 16], MemoryMetadata>,
        ),
        out: &mut Vec<StepEdge>,
        outcome: &mut StepOutcome,
    ) -> Result<(), StepError>
    where
        I: Iterator<Item = Result<[u8; 16], redb::StorageError>>,
    {
        loop {
            if outcome.rows == take {
                outcome.more = ids.next().transpose()?.is_some();
                return Ok(());
            }
            let Some(id) = ids.next().transpose()? else {
                return Ok(());
            };
            outcome.rows += 1;
            outcome.lookups += 1;
            let Some(claim) = claims.get(id)?.map(|row| row.value()) else {
                continue;
            };
            let Some(far) = self.far(&claim, entity, sense, end) else {
                continue;
            };
            match self.admit(&claim, memories, &mut outcome.lookups)? {
                Ok((sources, evidence)) => out.push(StepEdge {
                    statement: claim.statement_id(),
                    predicate: sense,
                    far,
                    confidence: claim.confidence,
                    sources,
                    evidence,
                    event_at_unix_nanos: claim.event_at_unix_nanos,
                }),
                Err(refusal) => outcome.refused.count(refusal),
            }
        }
    }

    /// The far end of a claim the range listed under `(entity, sense, end)`;
    /// `None` for a row that does not hold that entity at that end, which a
    /// stale index entry can list and which is no refusal.
    fn far(
        &self,
        claim: &StatementMetadata,
        entity: EntityId,
        sense: PredicateId,
        end: StepEnd,
    ) -> Option<StepFar> {
        if claim.scope() != self.scope || claim.predicate_id != sense.raw() {
            return None;
        }
        let object = decode_object(&claim.object_blob);
        match end {
            StepEnd::Subject => {
                if claim.subject_kind != subject_kind_byte::ENTITY
                    || claim.subject_entity_bytes != entity.to_bytes()
                {
                    return None;
                }
                match object? {
                    StatementObject::Entity(far) => Some(StepFar::Entity(far)),
                    StatementObject::Value(value) => Some(StepFar::Value(StoredValue::of(&value))),
                    StatementObject::Memory(_) | StatementObject::Statement(_) => None,
                }
            }
            StepEnd::Object => {
                if object?.as_entity() != Some(entity) {
                    return None;
                }
                Some(StepFar::Entity(EntityId::from_bytes(
                    claim.subject_entity_bytes,
                )))
            }
        }
    }

    /// The claim's admitted sources, or why it is not an edge.
    fn admit(
        &self,
        claim: &StatementMetadata,
        memories: &ReadOnlyTable<[u8; 16], MemoryMetadata>,
        lookups: &mut u32,
    ) -> Result<Result<Admitted, Refusal>, StepError> {
        if !self.is_current(claim) {
            return Ok(Err(Refusal::Superseded));
        }
        if claim.polarity != polarity_byte::AFFIRMED {
            return Ok(Err(Refusal::Denied));
        }
        if claim.modality != modality_byte::ACTUAL {
            return Ok(Err(Refusal::Modality));
        }
        self.sources(claim, memories, lookups)
    }

    /// Readable, neither displaced nor withdrawn, and in force at the read
    /// instant.
    fn is_current(&self, claim: &StatementMetadata) -> bool {
        claim.is_readable() && claim.is_current() && self.in_force(claim)
    }

    /// The admitted sources of a claim binding a resolved subject, or why it
    /// is refused: an unbound subject, or only sources the reader may not
    /// read.
    fn sources(
        &self,
        claim: &StatementMetadata,
        memories: &ReadOnlyTable<[u8; 16], MemoryMetadata>,
        lookups: &mut u32,
    ) -> Result<Result<Admitted, Refusal>, StepError> {
        if claim.subject_kind != subject_kind_byte::ENTITY {
            return Ok(Err(Refusal::Unbound));
        }
        let mut sources = 0_u32;
        let mut evidence = SmallVec::new();
        let mut cited: SmallVec<[MemoryId; 8]> = SmallVec::new();
        let mut admitted = self.admitted.borrow_mut();
        for entry in &claim.evidence_inline {
            let source = MemoryId::from_be_bytes(entry.memory_id_bytes);
            if cited.contains(&source) {
                continue;
            }
            cited.push(source);
            let is_admitted = match admitted.entry(source) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    *lookups += 1;
                    *entry.insert(self.admitted(source, memories)?)
                }
            };
            if is_admitted {
                sources += 1;
                if evidence.len() < STEP_EVIDENCE {
                    evidence.push(source);
                }
            }
        }
        if !cited.is_empty() && sources == 0 {
            return Ok(Err(Refusal::NotAdmitted));
        }
        Ok(Ok((sources, evidence)))
    }

    fn in_force(&self, claim: &StatementMetadata) -> bool {
        ValidityInterval::stored(claim.valid_from_unix_nanos, claim.valid_to_unix_nanos)
            .holds_at(self.at.unix_nanos())
    }

    /// Whether `source` is an active memory of this exact space the reader
    /// may read.
    fn admitted(
        &self,
        source: MemoryId,
        memories: &ReadOnlyTable<[u8; 16], MemoryMetadata>,
    ) -> Result<bool, StepError> {
        if source.namespace() != self.scope.namespace() {
            return Ok(false);
        }
        let Some(memory) = memories.get(source.to_be_bytes())?.map(|row| row.value()) else {
            return Ok(false);
        };
        Ok(memory.memory_id() == source
            && memory.namespace() == self.scope.namespace()
            && memory.space_id() == self.scope.space()
            && memory.is_active()
            && (self.admits)(&memory))
    }
}

#[cfg(test)]
#[path = "graph_step_tests.rs"]
mod tests;
