//! Facets — what one holder has under one key, read past a recall's top-k.
//!
//! A facet is a view over indexes the statement lifecycle already maintains,
//! never a stored collection: restatement merges evidence into one row,
//! supersession and FORGET keep currency and tombstones, and the cell, subject,
//! object and class indexes are scoped to one `(namespace, space)`. Reading a
//! facet therefore needs no maintenance of its own.
//!
//! A facet is read for one **holder** entity under one [`FacetKey`]:
//!
//! - [`FacetKey::Relation`] — the holder's claims under a group of relation
//!   senses (a stem bound to one or more predicates), read cell by cell;
//! - [`FacetKey::Class`] — the holder's claims whose object entity is tagged
//!   with one class ("tournament", "dog"), read from whichever side is cheaper;
//! - [`FacetKey::Holds`] — the holder's `brain:holds` claims.
//!
//! A **member** is one distinct value the holder has under the key: the value
//! entity, followed to the end of its merge chain, or the literal with case and
//! spacing folded. Every affirming, non-tombstoned claim of the holder about
//! that value the source asserts (a modal claim — possible, advised, wanted —
//! never is) is grouped under it, so a turtle the holder holds and also fed is
//! one member, and [`FacetView::total`] counts members, never claims. A member
//! carries its most current claim's currency and modality, returned rather than
//! filtered on, so a claim that ended or an intended one is marked rather than
//! counted silently. A claim the store withdrew, voided, left unsupported or
//! holds as stale is not grouped, and neither is one whose validity window has
//! not opened yet.
//!
//! An **occurrence** is one telling of a member: per claim, the event day, or,
//! for a claim with no event time, the day a citing memory happened — the time
//! its source says it happened or was said, read through
//! [`MemoryOccurredTimes`]. A citing memory whose source names no time is an
//! undated occurrence of its own: when it was ingested is never taken for when
//! it happened. A memory citing several of a member's claims is one occurrence
//! of it. A win retold twice on one day is one occurrence; wins on nine days
//! are nine, however close together the memories telling them were ingested.
//!
//! Every read is bounded. [`FacetBudget`] meters row reads, listed occurrences
//! and an optional deadline across every facet of one request; a facet lists at
//! most [`MAX_FACET_MEMBERS`] members and each member at most
//! [`MAX_MEMBER_OCCURRENCES`] occurrences. A facet that stopped early says why
//! in [`FacetView::truncation`] and keeps the count it scanned. Work is
//! proportional to the rows touched, never to the size of the space.

use std::collections::HashMap;
use std::time::Instant;

use brain_core::{
    ClaimModality, Currency, EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, MemoryId,
    PredicateId, Statement, StatementId, StatementKind, StatementObject, StatementValue,
};
use brain_protocol::schema::{PredicateDef, Schema, SchemaItem};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};
use smallvec::SmallVec;

use crate::entity::ops::{entity_identity_get, EntityOpError};
use crate::schema::predicate::{
    predicate_id_by_qname, predicate_lookup_by_qname, PredicateOpError,
};
use crate::statement::{evidence_overflow_load, statement_get, StatementOpError};
use crate::tables::entity_class::{
    class_members_bounds, ClassesByEntityKey, CLASSES_BY_ENTITY_TABLE, ENTITIES_BY_CLASS_TABLE,
};
use crate::tables::scope::{DeclScope, RowScope};
use crate::tables::statement::{
    cell_index_bounds, STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_OBJECT_ENTITY_TABLE,
    STATEMENTS_BY_SUBJECT_ID_TABLE,
};

/// Most members one facet lists.
pub const MAX_FACET_MEMBERS: usize = 32;
/// Most occurrences one member lists.
pub const MAX_MEMBER_OCCURRENCES: usize = 8;
/// Most occurrences every facet of one request lists together.
pub const MAX_REQUEST_OCCURRENCES: u32 = 64;
/// Most index and primary rows every facet of one request reads together.
pub const MAX_REQUEST_ROW_READS: u32 = 2048;
/// Most relation senses one [`FacetKey::Relation`] groups.
pub const MAX_RELATION_SENSES: usize = 8;

const NANOS_PER_DAY: u64 = 86_400 * 1_000_000_000;
/// Rows read between two deadline checks.
const DEADLINE_STRIDE: u32 = 32;
/// Estimated rows the subject side reads per subject index row: the index row,
/// the primary row and one class point read.
const SUBJECT_SIDE_ROWS: u32 = 3;
/// Estimated rows the class side reads per class member: the class row, an
/// object-index range holding about two claims, and their primary rows.
const CLASS_SIDE_ROWS: u32 = 5;
/// The side choice of a class read spends at most one in this many of the
/// rows left to the read, so a read whose both sides exceed its budget still
/// has rows to list members with.
const CLASS_PROBE_SHARE: u32 = 4;

/// The system predicate holdings are filed under, `brain:holds`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HoldsPredicate(PredicateId);

/// The namespace and name the system schema declares holdings under.
const HOLDS: (&str, &str) = ("brain", "holds");

impl HoldsPredicate {
    /// `brain:holds` as the system schema declares it; `None` when the store
    /// was never seeded with it.
    pub fn resolve(rtxn: &ReadTransaction) -> Result<Option<Self>, PredicateOpError> {
        Ok(
            predicate_lookup_by_qname(rtxn, DeclScope::base(HOLDS.0), HOLDS.1)?
                .map(|predicate| Self(predicate.id)),
        )
    }

    /// `brain:holds` as the system schema declares it, read in the write
    /// transaction that files holdings; `None` when the store was never
    /// seeded with it.
    pub fn resolve_for_write(wtxn: &WriteTransaction) -> Result<Option<Self>, PredicateOpError> {
        Ok(predicate_id_by_qname(wtxn, DeclScope::base(HOLDS.0), HOLDS.1)?.map(Self))
    }

    #[must_use]
    pub const fn id(self) -> PredicateId {
        self.0
    }

    /// The declaration of `brain:holds` in the system schema `schema`.
    #[must_use]
    pub fn declaration(schema: &Schema) -> Option<&PredicateDef> {
        if schema.namespace != HOLDS.0 {
            return None;
        }
        schema.items.iter().find_map(|item| match item {
            SchemaItem::Predicate(predicate) if predicate.name == HOLDS.1 => Some(predicate),
            _ => None,
        })
    }
}

/// The predicates one relation stem is bound to: at least one, at most
/// [`MAX_RELATION_SENSES`], each once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationSenses(SmallVec<[PredicateId; MAX_RELATION_SENSES]>);

/// Why a relation sense group was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RelationSensesError {
    #[error("a relation facet needs at least one sense")]
    Empty,
    #[error("a relation facet groups at most {MAX_RELATION_SENSES} senses, got {0}")]
    TooMany(usize),
}

impl RelationSenses {
    /// The distinct predicates of `senses`, in first-seen order.
    pub fn new(senses: &[PredicateId]) -> Result<Self, RelationSensesError> {
        let mut distinct = SmallVec::new();
        for sense in senses {
            if !distinct.contains(sense) {
                if distinct.len() == MAX_RELATION_SENSES {
                    return Err(RelationSensesError::TooMany(senses.len()));
                }
                distinct.push(*sense);
            }
        }
        if distinct.is_empty() {
            return Err(RelationSensesError::Empty);
        }
        Ok(Self(distinct))
    }

    #[must_use]
    pub fn senses(&self) -> &[PredicateId] {
        &self.0
    }
}

/// What a facet groups a holder's claims by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FacetKey {
    /// The holder's claims under any of these predicates.
    Relation(RelationSenses),
    /// The holder's claims whose object entity is of this class.
    Class(EntityTypeId),
    /// The holder's holdings.
    Holds(HoldsPredicate),
}

/// Whether a member is in force when the facet is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberCurrency {
    /// Believed and in force now.
    Current,
    /// Believed, but its validity window closed.
    Ended,
    /// A later claim in its cell displaced it.
    Superseded,
    /// Its cell is disputed and no claim in it is current.
    Contested,
}

impl MemberCurrency {
    /// The currency `statement` is reported with at `now`, or `None` when it is
    /// not a member: tombstoned, withdrawn, voided, unsupported, stale, or not
    /// yet in force.
    #[must_use]
    pub fn of(statement: &Statement, now_unix_nanos: u64) -> Option<Self> {
        if statement.tombstoned {
            return None;
        }
        if statement.superseded_by.is_some() {
            return Some(Self::Superseded);
        }
        match statement.currency {
            Currency::Current => {
                if statement.in_force(now_unix_nanos) {
                    Some(Self::Current)
                } else if statement
                    .valid_to_unix_nanos
                    .is_some_and(|end| now_unix_nanos >= end)
                {
                    Some(Self::Ended)
                } else {
                    None
                }
            }
            Currency::Superseded => Some(Self::Superseded),
            Currency::Contested => Some(Self::Contested),
            Currency::Stale | Currency::Unsupported | Currency::Retracted | Currency::Voided => {
                None
            }
        }
    }
}

/// One telling of a member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Occurrence {
    /// The earliest memory citing the member on this day.
    pub memory: MemoryId,
    /// The member's event time, or, when the member has none, when the citing
    /// memory happened; `None` when neither is known.
    pub at_unix_nanos: Option<u64>,
    /// Citations of the member that fall on this occurrence.
    pub citations: u32,
}

/// One memory's citation of a claim, dated by when the memory happened when
/// its source says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DatedCitation {
    pub memory: MemoryId,
    pub at_unix_nanos: Option<u64>,
}

/// When the memories a facet cites happened.
pub trait MemoryOccurredTimes {
    /// The time `memory`'s source says it happened or was said; `None` when
    /// its source names no time, or the reader may not open it.
    fn occurred_at(&mut self, memory: MemoryId) -> Result<Option<u64>, OccurredTimeError>;
}

/// A memory's occurred time could not be read.
#[derive(Debug, thiserror::Error)]
#[error("memory occurred time: {0}")]
pub struct OccurredTimeError(#[source] Box<dyn std::error::Error + Send + Sync>);

impl OccurredTimeError {
    pub fn new(cause: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self(Box::new(cause))
    }
}

/// Most merge redirects a member's value entity is followed through.
const MAX_VALUE_HOPS: usize = 8;

/// One distinct value of the holder under the facet's key, with every claim
/// about it grouped. `statement` and the claim fields are the most current
/// grouped claim's.
#[derive(Clone, Debug, PartialEq)]
pub struct FacetMember {
    pub statement: StatementId,
    /// Every grouped claim, `statement` first.
    pub claims: Vec<StatementId>,
    pub predicate: PredicateId,
    pub value: StatementObject,
    pub kind: StatementKind,
    pub modality: ClaimModality,
    pub currency: MemberCurrency,
    pub event_at_unix_nanos: Option<u64>,
    /// At most [`MAX_MEMBER_OCCURRENCES`], earliest first, one per memory.
    pub occurrences: Vec<Occurrence>,
    /// Distinct occurrences of this member over its claims, listed or not.
    pub occurrence_total: u32,
    /// The other holder of a two-holder read holds the same value entity.
    pub shared: bool,
}

/// Why a facet stopped before it had scanned every member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Truncation {
    /// Every member was scanned; more than [`MAX_FACET_MEMBERS`] qualified, so
    /// `total` is exact.
    Members,
    /// The request's row budget ran out; `total` is a lower bound.
    Budget,
    /// The request's deadline passed; `total` is a lower bound.
    Deadline,
}

/// The members one holder has under one key.
#[derive(Clone, Debug, PartialEq)]
pub struct FacetView {
    holder: EntityId,
    key: FacetKey,
    members: Vec<FacetMember>,
    total: u32,
    truncation: Option<Truncation>,
}

impl FacetView {
    #[must_use]
    pub const fn holder(&self) -> EntityId {
        self.holder
    }

    #[must_use]
    pub const fn key(&self) -> &FacetKey {
        &self.key
    }

    /// Listed members in index order, at most [`MAX_FACET_MEMBERS`].
    #[must_use]
    pub fn members(&self) -> &[FacetMember] {
        &self.members
    }

    /// Members scanned. Equal to the listed count unless truncated, and never
    /// below it.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.total
    }

    #[must_use]
    pub const fn truncation(&self) -> Option<Truncation> {
        self.truncation
    }

    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncation.is_some()
    }

    /// Listed occurrences over every member.
    #[must_use]
    pub fn occurrence_count(&self) -> usize {
        self.members.iter().map(|m| m.occurrences.len()).sum()
    }
}

/// Mark the members of two holders' facets under one key whose value entity
/// both hold. Facets of one holder, or under different keys, are left as read.
pub fn mark_shared(a: &mut FacetView, b: &mut FacetView) {
    if a.holder == b.holder || a.key != b.key {
        return;
    }
    for left in &mut a.members {
        let Some(value) = left.value.as_entity() else {
            continue;
        };
        for right in &mut b.members {
            if right.value.as_entity() == Some(value) {
                left.shared = true;
                right.shared = true;
            }
        }
    }
}

/// The work every facet of one request may spend together.
#[derive(Debug)]
pub struct FacetBudget {
    rows_left: u32,
    occurrences_left: u32,
    deadline: Option<Instant>,
    since_check: u32,
    stop: Option<Truncation>,
}

impl FacetBudget {
    /// The request-wide bounds: [`MAX_REQUEST_ROW_READS`] rows,
    /// [`MAX_REQUEST_OCCURRENCES`] occurrences, and `deadline`.
    #[must_use]
    pub const fn for_request(deadline: Option<Instant>) -> Self {
        Self::new(MAX_REQUEST_ROW_READS, MAX_REQUEST_OCCURRENCES, deadline)
    }

    #[must_use]
    pub const fn new(row_reads: u32, occurrences: u32, deadline: Option<Instant>) -> Self {
        Self {
            rows_left: row_reads,
            occurrences_left: occurrences,
            deadline,
            since_check: DEADLINE_STRIDE - 1,
            stop: None,
        }
    }

    #[must_use]
    pub const fn rows_left(&self) -> u32 {
        self.rows_left
    }

    #[must_use]
    pub const fn occurrences_left(&self) -> u32 {
        self.occurrences_left
    }

    /// Why no further row may be read, once one may not.
    #[must_use]
    pub const fn exhausted(&self) -> Option<Truncation> {
        self.stop
    }

    /// Spend one row read; `false` once the budget or the deadline stops the
    /// request.
    fn charge(&mut self) -> bool {
        if self.stop.is_some() {
            return false;
        }
        if self.rows_left == 0 {
            self.stop = Some(Truncation::Budget);
            return false;
        }
        self.since_check += 1;
        if self.since_check >= DEADLINE_STRIDE {
            self.since_check = 0;
            if self.deadline.is_some_and(|at| Instant::now() >= at) {
                self.stop = Some(Truncation::Deadline);
                return false;
            }
        }
        self.rows_left -= 1;
        true
    }

    /// Reserve up to `wanted` occurrences to list.
    fn take_occurrences(&mut self, wanted: usize) -> usize {
        let granted = wanted.min(self.occurrences_left as usize);
        self.occurrences_left -= u32::try_from(granted).unwrap_or(self.occurrences_left);
        granted
    }

    /// Return `unused` reserved occurrences.
    fn refund_occurrences(&mut self, unused: usize) {
        self.occurrences_left = self
            .occurrences_left
            .saturating_add(u32::try_from(unused).unwrap_or(u32::MAX));
    }
}

/// A facet read failed on storage.
#[derive(Debug, thiserror::Error)]
pub enum FacetReadError {
    #[error("facet table: {0}")]
    Table(#[from] redb::TableError),
    #[error("facet storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("facet statement: {0}")]
    Statement(#[from] StatementOpError),
    #[error("facet value entity: {0}")]
    Entity(#[from] EntityOpError),
    #[error(transparent)]
    OccurredTime(#[from] OccurredTimeError),
}

/// Read the facet of `holder` under `key` in `scope` at `now`, spending from
/// the request's `budget`, dating occurrences by when their memories happened
/// as `occurred` reads it.
///
/// Members are the holder's own claims only; another holder's claims are never
/// members. The read touches O(members + occurrences) rows, or, for a class
/// key, the cheaper of the holder's claims and the class's entities; each
/// distinct memory dated through `occurred` is charged one row.
pub fn read_facet(
    rtxn: &ReadTransaction,
    scope: RowScope,
    holder: EntityId,
    key: &FacetKey,
    now_unix_nanos: u64,
    budget: &mut FacetBudget,
    occurred: &mut dyn MemoryOccurredTimes,
) -> Result<FacetView, FacetReadError> {
    let mut scan = Scan {
        rtxn,
        scope,
        holder,
        now_unix_nanos,
        members: Vec::new(),
        total: 0,
        budget,
        occurred,
        grouping: Grouping::default(),
    };
    match key {
        FacetKey::Relation(senses) => {
            for sense in senses.senses() {
                scan.cell(*sense)?;
            }
        }
        FacetKey::Holds(holds) => scan.cell(holds.id())?,
        FacetKey::Class(class) => match scan.cheaper_class_side(*class)? {
            ClassSide::Subject => scan.subject_side(*class)?,
            ClassSide::Class => scan.class_side(*class)?,
        },
    }
    scan.list_occurrences();
    let truncation = scan
        .budget
        .exhausted()
        .or_else(|| (scan.total as usize > scan.members.len()).then_some(Truncation::Members));
    Ok(FacetView {
        holder,
        key: key.clone(),
        members: scan.members,
        total: scan.total,
        truncation,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClassSide {
    /// Walk the holder's claims and keep those whose object is of the class.
    Subject,
    /// Walk the class's entities and keep the holder's claims about them.
    Class,
}

struct Scan<'a, 'b> {
    rtxn: &'a ReadTransaction,
    scope: RowScope,
    holder: EntityId,
    now_unix_nanos: u64,
    members: Vec<FacetMember>,
    total: u32,
    budget: &'b mut FacetBudget,
    occurred: &'b mut dyn MemoryOccurredTimes,
    grouping: Grouping,
}

/// What a scan knows of the values it met.
#[derive(Default)]
struct Grouping {
    /// The value of each listed member, by index.
    listed: Vec<MemberValue>,
    /// Every distinct occurrence of each listed member, by index.
    told: Vec<Vec<Occurrence>>,
    /// Values counted past the member cap.
    unlisted: Vec<MemberValue>,
    /// Each value entity met, resolved to the end of its merge chain.
    survivors: HashMap<EntityId, EntityId>,
    /// When each cited memory read so far happened, `None` when its source
    /// names no time.
    occurred: HashMap<MemoryId, Option<u64>>,
}

/// The identity of a member.
#[derive(Clone, Debug, PartialEq)]
enum MemberValue {
    Entity(EntityId),
    /// A text literal with case folded and runs of whitespace collapsed.
    Text(String),
    Other(StatementObject),
}

/// How current a grouped claim is; the member shows its most current claim.
const fn currency_rank(currency: MemberCurrency) -> u8 {
    match currency {
        MemberCurrency::Current => 4,
        MemberCurrency::Contested => 3,
        MemberCurrency::Ended => 2,
        MemberCurrency::Superseded => 1,
    }
}

impl Scan<'_, '_> {
    /// Every claim in the holder's `(holder, predicate)` cell, both currency
    /// halves.
    fn cell(&mut self, predicate: PredicateId) -> Result<(), FacetReadError> {
        let table = self.rtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
        let (lo, hi) = cell_index_bounds(self.scope, self.holder.to_bytes(), predicate.raw());
        for row in table.range(lo..=hi)? {
            if !self.budget.charge() {
                return Ok(());
            }
            let id = StatementId::from_bytes(row?.1.value());
            let Some(statement) = self.load(id)? else {
                continue;
            };
            self.consider(statement)?;
        }
        Ok(())
    }

    /// The holder's claims whose object entity is tagged `class`.
    fn subject_side(&mut self, class: EntityTypeId) -> Result<(), FacetReadError> {
        let by_subject = self.rtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
        let classes = self.rtxn.open_table(CLASSES_BY_ENTITY_TABLE)?;
        let (lo, hi) = subject_bounds(self.scope, self.holder);
        for row in by_subject.range(lo..=hi)? {
            if !self.budget.charge() {
                return Ok(());
            }
            let id = StatementId::from_bytes(row?.0.value().3);
            let Some(statement) = self.load(id)? else {
                continue;
            };
            let Some(object) = statement.object.as_entity() else {
                continue;
            };
            if !self.budget.charge() {
                return Ok(());
            }
            let tagged: ClassesByEntityKey = (
                self.scope.namespace_id,
                self.scope.space_id_bytes,
                object.to_bytes(),
                class.raw(),
            );
            if classes.get(&tagged)?.is_some() {
                self.consider(statement)?;
            }
        }
        Ok(())
    }

    /// The holder's claims about each entity tagged `class`.
    fn class_side(&mut self, class: EntityTypeId) -> Result<(), FacetReadError> {
        let by_class = self.rtxn.open_table(ENTITIES_BY_CLASS_TABLE)?;
        let by_object = self.rtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?;
        let (lo, hi) = class_members_bounds(self.scope, class);
        for row in by_class.range(lo..=hi)? {
            if !self.budget.charge() {
                return Ok(());
            }
            let entity = row?.0.value().3;
            let (from, to) = object_bounds(self.scope, entity);
            for claim in by_object.range(from..=to)? {
                if !self.budget.charge() {
                    return Ok(());
                }
                let id = StatementId::from_bytes(claim?.1.value());
                let Some(statement) = self.load(id)? else {
                    continue;
                };
                if statement.subject.as_entity() == Some(self.holder) {
                    self.consider(statement)?;
                }
            }
        }
        Ok(())
    }

    /// Choose the side of a class read by walking the holder's claim index and
    /// the class's entity index in step, weighted by the rows each side reads
    /// per index row, until one side ends no dearer than the other has already
    /// cost. The probe reads at most twice the cheaper side's index rows and
    /// at most [`CLASS_PROBE_SHARE`]'s share of the rows left; a probe that
    /// reaches its share takes the side that has cost less so far.
    fn cheaper_class_side(&mut self, class: EntityTypeId) -> Result<ClassSide, FacetReadError> {
        let by_subject = self.rtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
        let by_class = self.rtxn.open_table(ENTITIES_BY_CLASS_TABLE)?;
        let (s_lo, s_hi) = subject_bounds(self.scope, self.holder);
        let (c_lo, c_hi) = class_members_bounds(self.scope, class);
        let mut subject_rows = by_subject.range(s_lo..=s_hi)?;
        let mut class_rows = by_class.range(c_lo..=c_hi)?;
        let (mut subject_cost, mut class_cost) = (0u32, 0u32);
        let (mut subject_done, mut class_done) = (false, false);
        let mut probe_left = (self.budget.rows_left() / CLASS_PROBE_SHARE).max(1);
        loop {
            if subject_done && subject_cost <= class_cost {
                return Ok(ClassSide::Subject);
            }
            if class_done && class_cost <= subject_cost {
                return Ok(ClassSide::Class);
            }
            if probe_left == 0 || !self.budget.charge() {
                return Ok(if class_cost < subject_cost {
                    ClassSide::Class
                } else {
                    ClassSide::Subject
                });
            }
            probe_left -= 1;
            let advance_subject = !subject_done && (class_done || subject_cost <= class_cost);
            if advance_subject {
                match subject_rows.next() {
                    Some(row) => {
                        row?;
                        subject_cost = subject_cost.saturating_add(SUBJECT_SIDE_ROWS);
                    }
                    None => subject_done = true,
                }
            } else {
                match class_rows.next() {
                    Some(row) => {
                        row?;
                        class_cost = class_cost.saturating_add(CLASS_SIDE_ROWS);
                    }
                    None => class_done = true,
                }
            }
        }
    }

    fn load(&mut self, id: StatementId) -> Result<Option<Statement>, FacetReadError> {
        if !self.budget.charge() {
            return Ok(None);
        }
        Ok(statement_get(self.rtxn, id)?)
    }

    /// Group `statement` under its value when it qualifies: a new value is
    /// counted and listed while the facet has room; a value already met keeps
    /// one member. A value past the cap is counted without reading evidence.
    fn consider(&mut self, statement: Statement) -> Result<(), FacetReadError> {
        if statement.polarity.is_denied() || !statement.modality.is_asserted() {
            return Ok(());
        }
        let Some(currency) = MemberCurrency::of(&statement, self.now_unix_nanos) else {
            return Ok(());
        };
        let Some(value) = self.member_value(&statement.object)? else {
            return Ok(());
        };
        let listed = self
            .grouping
            .listed
            .iter()
            .position(|known| *known == value);
        if listed.is_none() {
            if self.grouping.unlisted.contains(&value) {
                return Ok(());
            }
            self.total = self.total.saturating_add(1);
            if self.members.len() == MAX_FACET_MEMBERS {
                self.grouping.unlisted.push(value);
                return Ok(());
            }
        }
        let Some(told) = self.told(&statement)? else {
            return Ok(());
        };
        let Statement {
            id,
            kind,
            predicate,
            object,
            modality,
            event_at_unix_nanos,
            ..
        } = statement;
        let object = match &value {
            MemberValue::Entity(survivor) => StatementObject::Entity(*survivor),
            MemberValue::Text(_) | MemberValue::Other(_) => object,
        };
        let Some(at) = listed else {
            self.grouping.listed.push(value);
            self.grouping.told.push(told);
            self.members.push(FacetMember {
                statement: id,
                claims: vec![id],
                predicate,
                value: object,
                kind,
                modality,
                currency,
                event_at_unix_nanos,
                occurrences: Vec::new(),
                occurrence_total: 0,
                shared: false,
            });
            return Ok(());
        };
        let member = &mut self.members[at];
        if currency_rank(currency) > currency_rank(member.currency) {
            member.statement = id;
            member.claims.insert(0, id);
            member.predicate = predicate;
            member.kind = kind;
            member.modality = modality;
            member.currency = currency;
            member.event_at_unix_nanos = event_at_unix_nanos;
        } else {
            member.claims.push(id);
        }
        let known = &mut self.grouping.told[at];
        for occurrence in told {
            match known
                .iter_mut()
                .find(|seen| seen.memory == occurrence.memory)
            {
                Some(seen) => {
                    seen.at_unix_nanos = earliest(seen.at_unix_nanos, occurrence.at_unix_nanos);
                    seen.citations = seen.citations.max(occurrence.citations);
                }
                None => known.push(occurrence),
            }
        }
        Ok(())
    }

    /// The member `object` belongs to; `None` once the budget stops the
    /// read of its merge chain.
    fn member_value(
        &mut self,
        object: &StatementObject,
    ) -> Result<Option<MemberValue>, FacetReadError> {
        Ok(Some(match object {
            StatementObject::Entity(entity) => match self.survivor(*entity)? {
                Some(survivor) => MemberValue::Entity(survivor),
                None => return Ok(None),
            },
            StatementObject::Value(StatementValue::Text(text)) => MemberValue::Text(
                text.split_whitespace()
                    .map(str::to_lowercase)
                    .collect::<Vec<_>>()
                    .join(" "),
            ),
            other => MemberValue::Other(other.clone()),
        }))
    }

    /// `entity` at the end of its merge chain, one row per hop, read once per
    /// scan. An entity without a row is its own end.
    fn survivor(&mut self, entity: EntityId) -> Result<Option<EntityId>, FacetReadError> {
        if let Some(survivor) = self.grouping.survivors.get(&entity) {
            return Ok(Some(*survivor));
        }
        let mut current = entity;
        for _ in 0..MAX_VALUE_HOPS {
            if !self.budget.charge() {
                return Ok(None);
            }
            match entity_identity_get(self.rtxn, current)?.and_then(|row| row.merged_into()) {
                Some(next) => current = next,
                None => break,
            }
        }
        self.grouping.survivors.insert(entity, current);
        Ok(Some(current))
    }

    /// Every distinct occurrence `statement`'s evidence tells; `None` once
    /// the budget stops the read of overflowed evidence or of a citing
    /// memory's occurred time.
    fn told(&mut self, statement: &Statement) -> Result<Option<Vec<Occurrence>>, FacetReadError> {
        let overflowed;
        let entries: &[EvidenceEntry] = match &statement.evidence {
            EvidenceRef::Inline(entries) => entries,
            EvidenceRef::Overflow(overflow) => {
                if !self.budget.charge() {
                    return Ok(None);
                }
                overflowed =
                    evidence_overflow_load(self.rtxn, self.scope, *overflow)?.unwrap_or_default();
                &overflowed
            }
        };
        let mut citations = Vec::with_capacity(entries.len());
        for entry in entries {
            let at_unix_nanos = if statement.event_at_unix_nanos.is_some() {
                None
            } else {
                match self.occurred_at(entry.memory_id)? {
                    MemoryTime::Read(at) => at,
                    MemoryTime::OutOfBudget => return Ok(None),
                }
            };
            citations.push((
                entry.timestamp_unix_nanos,
                DatedCitation {
                    memory: entry.memory_id,
                    at_unix_nanos,
                },
            ));
        }
        citations.sort_unstable_by_key(|(recorded_at, citation)| (*recorded_at, citation.memory));
        let mut citations: Vec<DatedCitation> = citations
            .into_iter()
            .map(|(_, citation)| citation)
            .collect();
        let mut told = Vec::new();
        occurrences_of(
            &mut citations,
            statement.event_at_unix_nanos,
            &mut |occurrence| {
                told.push(occurrence);
            },
        );
        Ok(Some(told))
    }

    /// When `memory` happened, read once per memory per scan.
    fn occurred_at(&mut self, memory: MemoryId) -> Result<MemoryTime, FacetReadError> {
        if let Some(at) = self.grouping.occurred.get(&memory) {
            return Ok(MemoryTime::Read(*at));
        }
        if !self.budget.charge() {
            return Ok(MemoryTime::OutOfBudget);
        }
        let at = self.occurred.occurred_at(memory)?;
        self.grouping.occurred.insert(memory, at);
        Ok(MemoryTime::Read(at))
    }

    /// List each member's earliest occurrences, member by member, from the
    /// request's occurrence pool, and count every distinct one.
    fn list_occurrences(&mut self) {
        for (member, told) in self.members.iter_mut().zip(&mut self.grouping.told) {
            told.sort_unstable_by_key(|occurrence| {
                (
                    occurrence.at_unix_nanos.is_none(),
                    occurrence.at_unix_nanos,
                    occurrence.memory,
                )
            });
            member.occurrence_total = u32::try_from(told.len()).unwrap_or(u32::MAX);
            let reserved = self.budget.take_occurrences(MAX_MEMBER_OCCURRENCES);
            member.occurrences = told.iter().take(reserved).copied().collect();
            self.budget
                .refund_occurrences(reserved - member.occurrences.len());
        }
    }
}

/// What a scan read of when a memory happened.
enum MemoryTime {
    /// When its source says it happened; `None` when it names no time.
    Read(Option<u64>),
    /// The budget stopped the read.
    OutOfBudget,
}

/// Which occurrence a citation of a claim with no event time tells.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Telling {
    /// The UTC day its memory happened on.
    Day(u64),
    /// Its memory names no time, so it is an occurrence of its own.
    Undated(MemoryId),
}

impl Telling {
    const fn of(citation: &DatedCitation) -> Self {
        match citation.at_unix_nanos {
            Some(at) => Self::Day(at / NANOS_PER_DAY),
            None => Self::Undated(citation.memory),
        }
    }
}

/// The earlier of two occurrence times; a known time is earlier than none.
fn earliest(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (known, None) | (None, known) => known,
    }
}

/// The distinct occurrences of a claim cited by `citations`, earliest first,
/// passed to `emit`; returns how many there are.
///
/// With an event time every citation tells the same occurrence, which the
/// first citation represents. Without one, citations whose memories happened
/// on one UTC day are one occurrence, dated by the earliest, and each undated
/// memory is an undated occurrence of its own, after every dated one. Sorts
/// `citations` by time in place, keeping the given order among equals.
pub fn occurrences_of(
    citations: &mut [DatedCitation],
    event_at_unix_nanos: Option<u64>,
    emit: &mut impl FnMut(Occurrence),
) -> u32 {
    let Some(first) = citations.first() else {
        return 0;
    };
    if let Some(at) = event_at_unix_nanos {
        emit(Occurrence {
            memory: first.memory,
            at_unix_nanos: Some(at),
            citations: u32::try_from(citations.len()).unwrap_or(u32::MAX),
        });
        return 1;
    }
    citations.sort_by_key(|citation| {
        (
            citation.at_unix_nanos.is_none(),
            citation.at_unix_nanos,
            citation.memory,
        )
    });
    let mut total = 0u32;
    let mut start = 0usize;
    while start < citations.len() {
        let telling = Telling::of(&citations[start]);
        let end = citations[start..]
            .iter()
            .position(|citation| Telling::of(citation) != telling)
            .map_or(citations.len(), |offset| start + offset);
        emit(Occurrence {
            memory: citations[start].memory,
            at_unix_nanos: citations[start].at_unix_nanos,
            citations: u32::try_from(end - start).unwrap_or(u32::MAX),
        });
        total = total.saturating_add(1);
        start = end;
    }
    total
}

type SubjectKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

fn subject_bounds(scope: RowScope, holder: EntityId) -> (SubjectKey, SubjectKey) {
    let holder = holder.to_bytes();
    (
        (scope.namespace_id, scope.space_id_bytes, holder, [0u8; 16]),
        (
            scope.namespace_id,
            scope.space_id_bytes,
            holder,
            [0xffu8; 16],
        ),
    )
}

type ObjectKey = (u32, [u8; 16], [u8; 16], u8, [u8; 16]);

fn object_bounds(scope: RowScope, entity: [u8; 16]) -> (ObjectKey, ObjectKey) {
    (
        (
            scope.namespace_id,
            scope.space_id_bytes,
            entity,
            0,
            [0u8; 16],
        ),
        (
            scope.namespace_id,
            scope.space_id_bytes,
            entity,
            u8::MAX,
            [0xffu8; 16],
        ),
    )
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::attribution::{holds_claims, HoldingClaim};
    use crate::tables::entity_class::tag_entity_class;
    use brain_core::{
        ExtractorId, Polarity, SessionId, SourceGroup, StatementValue, SubjectRef, TrustTier,
        WriterChannel,
    };

    const NOW: u64 = 1_700_000_000_000_000_000;
    const DAY: u64 = NANOS_PER_DAY;

    fn scope() -> RowScope {
        RowScope::from_bytes(7, [0xA1; 16])
    }

    fn other_space() -> RowScope {
        RowScope::from_bytes(7, [0xB2; 16])
    }

    fn entity(byte: u8) -> EntityId {
        EntityId::from_bytes([byte; 16])
    }

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(7, slot, 1)
    }

    fn open() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("facet.redb")).unwrap();
        (dir, db)
    }

    fn entry(slot: u64, at: u64) -> EvidenceEntry {
        EvidenceEntry {
            memory_id: memory(slot),
            source_group: SourceGroup::from_group_id(1),
            confidence_milli: 900,
            timestamp_unix_nanos: at,
            extractor_id: ExtractorId::from(0),
        }
    }

    fn cite(memories: &[(u64, u64)]) -> EvidenceRef {
        EvidenceRef::inline(
            memories
                .iter()
                .map(|(slot, at)| entry(*slot, *at))
                .collect(),
        )
    }

    fn claim(subject: EntityId, predicate: u32, object: StatementObject) -> Statement {
        let mut statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            PredicateId::from(predicate),
            object,
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            cite(&[(1, NOW)]),
            ExtractorId::from(0),
            NOW,
            1,
        );
        statement.valid_from_unix_nanos = Some(NOW - DAY);
        statement
    }

    fn put(db: &crate::MetadataDb, scope: RowScope, statements: &[Statement]) {
        let wtxn = db.statement_write_txn().unwrap();
        for statement in statements {
            crate::statement::write_statement_rows(&wtxn, scope, SessionId::DEFAULT, statement)
                .unwrap();
        }
        wtxn.commit().unwrap();
    }

    fn tag(db: &crate::MetadataDb, scope: RowScope, entity: EntityId, class: u32) {
        let wtxn = db.write_txn().unwrap();
        {
            let mut by_class = wtxn.open_table(ENTITIES_BY_CLASS_TABLE).unwrap();
            let mut by_entity = wtxn.open_table(CLASSES_BY_ENTITY_TABLE).unwrap();
            tag_entity_class(
                &mut by_class,
                &mut by_entity,
                scope,
                entity,
                EntityTypeId::from(class),
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
    }

    fn relation(predicates: &[u32]) -> FacetKey {
        let senses: Vec<PredicateId> = predicates.iter().copied().map(PredicateId::from).collect();
        FacetKey::Relation(RelationSenses::new(&senses).unwrap())
    }

    /// Memories whose sources name no time.
    struct Undated;

    impl MemoryOccurredTimes for Undated {
        fn occurred_at(&mut self, _: MemoryId) -> Result<Option<u64>, OccurredTimeError> {
            Ok(None)
        }
    }

    /// Memories whose sources say when each happened.
    struct Happened(HashMap<MemoryId, u64>);

    impl MemoryOccurredTimes for Happened {
        fn occurred_at(&mut self, memory: MemoryId) -> Result<Option<u64>, OccurredTimeError> {
            Ok(self.0.get(&memory).copied())
        }
    }

    fn read(db: &crate::MetadataDb, holder: EntityId, key: &FacetKey) -> FacetView {
        let rtxn = db.read_txn().unwrap();
        read_facet(
            &rtxn,
            scope(),
            holder,
            key,
            NOW,
            &mut FacetBudget::for_request(None),
            &mut Undated,
        )
        .unwrap()
    }

    fn scan_side(
        rtxn: &ReadTransaction,
        holder: EntityId,
        class: u32,
        side: Option<ClassSide>,
    ) -> (Option<ClassSide>, Vec<FacetMember>) {
        let mut budget = FacetBudget::for_request(None);
        let mut scan = Scan {
            rtxn,
            scope: scope(),
            holder,
            now_unix_nanos: NOW,
            members: Vec::new(),
            total: 0,
            budget: &mut budget,
            occurred: &mut Undated,
            grouping: Grouping::default(),
        };
        let class = EntityTypeId::from(class);
        match side {
            None => (Some(scan.cheaper_class_side(class).unwrap()), Vec::new()),
            Some(ClassSide::Subject) => {
                scan.subject_side(class).unwrap();
                (None, scan.members)
            }
            Some(ClassSide::Class) => {
                scan.class_side(class).unwrap();
                (None, scan.members)
            }
        }
    }

    #[test]
    fn a_relation_facet_lists_only_the_holders_affirmed_claims_in_its_space_across_its_senses() {
        let (_dir, db) = open();
        let (nate, joanna) = (entity(1), entity(2));
        let mut denied = claim(nate, 10, StatementObject::Entity(entity(9)));
        denied.polarity = Polarity::Denied;
        put(
            &db,
            scope(),
            &[
                claim(nate, 10, StatementObject::Entity(entity(3))),
                claim(nate, 11, StatementObject::Entity(entity(4))),
                claim(nate, 12, StatementObject::Entity(entity(5))),
                claim(joanna, 10, StatementObject::Entity(entity(6))),
                denied,
            ],
        );
        put(
            &db,
            other_space(),
            &[claim(nate, 10, StatementObject::Entity(entity(7)))],
        );

        let view = read(&db, nate, &relation(&[10, 11]));
        let mut values: Vec<_> = view.members().iter().map(|m| m.value.as_entity()).collect();
        values.sort();
        assert_eq!(values, vec![Some(entity(3)), Some(entity(4))]);
        assert_eq!(view.total(), 2);
        assert_eq!(view.truncation(), None);
        assert_eq!(view.holder(), nate);
    }

    #[test]
    fn a_member_carries_its_currency_and_a_withdrawn_or_future_claim_is_no_member() {
        let (_dir, db) = open();
        let nate = entity(1);
        let current = claim(nate, 10, StatementObject::Entity(entity(3)));
        let mut ended = claim(nate, 10, StatementObject::Entity(entity(4)));
        ended.valid_to_unix_nanos = Some(NOW - 1);
        let mut superseded = claim(nate, 10, StatementObject::Entity(entity(5)));
        superseded.superseded_by = Some(current.id);
        superseded.currency = Currency::Superseded;
        let mut contested = claim(nate, 10, StatementObject::Entity(entity(6)));
        contested.currency = Currency::Contested;
        let mut retracted = claim(nate, 10, StatementObject::Entity(entity(7)));
        retracted.currency = Currency::Retracted;
        let mut future = claim(nate, 10, StatementObject::Entity(entity(8)));
        future.valid_from_unix_nanos = Some(NOW + DAY);
        let mut intended = claim(nate, 10, StatementObject::Entity(entity(9)));
        intended.modality = ClaimModality::Intended;
        put(
            &db,
            scope(),
            &[
                current.clone(),
                ended.clone(),
                superseded.clone(),
                contested.clone(),
                retracted,
                future,
                intended.clone(),
            ],
        );

        let view = read(&db, nate, &relation(&[10]));
        let of = |id: StatementId| {
            view.members()
                .iter()
                .find(|m| m.statement == id)
                .map(|m| (m.currency, m.modality))
        };
        assert_eq!(view.members().len(), 5);
        assert_eq!(view.total(), 5);
        let actual = ClaimModality::Actual;
        assert_eq!(of(current.id), Some((MemberCurrency::Current, actual)));
        assert_eq!(of(ended.id), Some((MemberCurrency::Ended, actual)));
        assert_eq!(
            of(superseded.id),
            Some((MemberCurrency::Superseded, actual))
        );
        assert_eq!(of(contested.id), Some((MemberCurrency::Contested, actual)));
        assert_eq!(
            of(intended.id),
            Some((MemberCurrency::Current, ClaimModality::Intended))
        );
    }

    #[test]
    fn more_members_than_the_cap_list_the_cap_and_count_them_all() {
        let (_dir, db) = open();
        let nate = entity(1);
        let claims: Vec<Statement> = (0..40u8)
            .map(|i| claim(nate, 10, StatementObject::Entity(entity(100 + i))))
            .collect();
        put(&db, scope(), &claims);

        let view = read(&db, nate, &relation(&[10]));
        assert_eq!(view.members().len(), MAX_FACET_MEMBERS);
        assert_eq!(view.total(), 40);
        assert_eq!(view.truncation(), Some(Truncation::Members));
    }

    #[test]
    fn a_spent_row_budget_truncates_with_a_lower_bound_and_stops_the_requests_later_facets() {
        let (_dir, db) = open();
        let nate = entity(1);
        let claims: Vec<Statement> = (0..10u8)
            .map(|i| claim(nate, 10, StatementObject::Entity(entity(100 + i))))
            .collect();
        put(&db, scope(), &claims);

        let rtxn = db.read_txn().unwrap();
        let key = relation(&[10]);
        // Each member reads its cell row, its primary row and its value entity.
        let mut budget = FacetBudget::new(10, MAX_REQUEST_OCCURRENCES, None);
        let view = read_facet(&rtxn, scope(), nate, &key, NOW, &mut budget, &mut Undated).unwrap();
        assert_eq!(view.truncation(), Some(Truncation::Budget));
        assert_eq!(view.members().len(), 3);
        assert_eq!(view.total(), 3);
        assert_eq!(budget.rows_left(), 0);

        let next = read_facet(&rtxn, scope(), nate, &key, NOW, &mut budget, &mut Undated).unwrap();
        assert!(next.members().is_empty());
        assert_eq!(next.truncation(), Some(Truncation::Budget));
    }

    #[test]
    fn a_class_read_larger_than_the_budget_on_both_sides_still_lists_members() {
        const GAME: u32 = 901;
        let (_dir, db) = open();
        let nate = entity(1);
        let games: Vec<EntityId> = (0..300u32)
            .map(|i| {
                let mut bytes = [0x40; 16];
                bytes[12..].copy_from_slice(&i.to_be_bytes());
                EntityId::from_bytes(bytes)
            })
            .collect();
        for game in &games {
            tag(&db, scope(), *game, GAME);
        }
        let claims: Vec<Statement> = games
            .iter()
            .map(|game| claim(nate, 10, StatementObject::Entity(*game)))
            .collect();
        put(&db, scope(), &claims);

        let rtxn = db.read_txn().unwrap();
        let mut budget = FacetBudget::new(200, MAX_REQUEST_OCCURRENCES, None);
        let view = read_facet(
            &rtxn,
            scope(),
            nate,
            &FacetKey::Class(EntityTypeId::from(GAME)),
            NOW,
            &mut budget,
            &mut Undated,
        )
        .unwrap();
        assert_eq!(view.truncation(), Some(Truncation::Budget));
        assert!(
            !view.members().is_empty(),
            "choosing a side leaves rows to read members with"
        );
        assert!(view.total() as usize >= view.members().len());
    }

    #[test]
    fn a_passed_deadline_stops_the_read_before_any_row() {
        let (_dir, db) = open();
        let nate = entity(1);
        put(
            &db,
            scope(),
            &[claim(nate, 10, StatementObject::Entity(entity(3)))],
        );
        let rtxn = db.read_txn().unwrap();
        let mut budget = FacetBudget::for_request(Some(Instant::now()));
        let view = read_facet(
            &rtxn,
            scope(),
            nate,
            &relation(&[10]),
            NOW,
            &mut budget,
            &mut Undated,
        )
        .unwrap();
        assert!(view.members().is_empty());
        assert_eq!(view.truncation(), Some(Truncation::Deadline));
    }

    fn dated(slot: u64, at_unix_nanos: Option<u64>) -> DatedCitation {
        DatedCitation {
            memory: memory(slot),
            at_unix_nanos,
        }
    }

    #[test]
    fn citations_on_one_day_are_one_occurrence_and_days_apart_are_separate() {
        let mut entries = vec![
            dated(3, Some(NOW + 2 * DAY)),
            dated(1, Some(NOW)),
            dated(6, None),
            dated(2, Some(NOW + 60_000_000_000)),
            dated(5, None),
            dated(4, Some(NOW + 5 * DAY)),
        ];
        let mut seen = Vec::new();
        let total = occurrences_of(&mut entries, None, &mut |o| seen.push(o));
        assert_eq!(total, 5);
        let occurrence = |slot, at_unix_nanos, citations| Occurrence {
            memory: memory(slot),
            at_unix_nanos,
            citations,
        };
        assert_eq!(
            seen,
            vec![
                occurrence(1, Some(NOW), 2),
                occurrence(3, Some(NOW + 2 * DAY), 1),
                occurrence(4, Some(NOW + 5 * DAY), 1),
                occurrence(5, None, 1),
                occurrence(6, None, 1),
            ],
            "each memory naming no time is an undated occurrence of its own, after the dated"
        );

        let mut seen = Vec::new();
        let total = occurrences_of(&mut entries, Some(NOW - DAY), &mut |o| seen.push(o));
        assert_eq!(total, 1);
        assert_eq!(seen, vec![occurrence(1, Some(NOW - DAY), 6)]);

        assert_eq!(occurrences_of(&mut [], None, &mut |_| {}), 0);
    }

    #[test]
    fn a_facet_occurrence_is_dated_by_when_its_memory_happened_not_when_it_was_ingested() {
        let (_dir, db) = open();
        let nate = entity(1);
        let mut hiking = claim(nate, 10, StatementObject::Entity(entity(3)));
        hiking.evidence = cite(&[(1, NOW), (2, NOW + 1), (3, NOW + 2)]);
        put(&db, scope(), &[hiking]);
        let happened = |slot: u64| NOW - 400 * DAY + slot * 7 * DAY;
        let mut sources = Happened((1..=3).map(|slot| (memory(slot), happened(slot))).collect());

        let rtxn = db.read_txn().unwrap();
        let view = read_facet(
            &rtxn,
            scope(),
            nate,
            &relation(&[10]),
            NOW,
            &mut FacetBudget::for_request(None),
            &mut sources,
        )
        .unwrap();

        let [member] = view.members() else {
            panic!("one value is one member: {:?}", view.members());
        };
        let told: Vec<(MemoryId, Option<u64>)> = member
            .occurrences
            .iter()
            .map(|occurrence| (occurrence.memory, occurrence.at_unix_nanos))
            .collect();
        assert_eq!(
            told,
            (1..=3)
                .map(|slot| (memory(slot), Some(happened(slot))))
                .collect::<Vec<_>>(),
            "three memories ingested together but told a week apart are three occurrences, \
             each dated by when its memory happened"
        );
        assert_eq!(member.occurrence_total, 3);

        let undated = read(&db, nate, &relation(&[10]));
        assert_eq!(
            undated.members()[0]
                .occurrences
                .iter()
                .map(|occurrence| (occurrence.memory, occurrence.at_unix_nanos))
                .collect::<Vec<_>>(),
            (1..=3).map(|slot| (memory(slot), None)).collect::<Vec<_>>(),
            "a memory whose source names no time is undated, never dated by its ingest"
        );
    }

    #[test]
    fn a_member_with_an_event_time_is_dated_by_the_event_without_reading_when_memories_happened() {
        struct Refuses;
        impl MemoryOccurredTimes for Refuses {
            fn occurred_at(&mut self, memory: MemoryId) -> Result<Option<u64>, OccurredTimeError> {
                panic!("an event's occurrence never dates {memory:?} by its memory")
            }
        }
        let (_dir, db) = open();
        let nate = entity(1);
        let mut won = claim(nate, 10, StatementObject::Entity(entity(3)));
        won.event_at_unix_nanos = Some(NOW - 30 * DAY);
        won.evidence = cite(&[(1, NOW), (2, NOW + DAY)]);
        put(&db, scope(), &[won]);

        let rtxn = db.read_txn().unwrap();
        let view = read_facet(
            &rtxn,
            scope(),
            nate,
            &relation(&[10]),
            NOW,
            &mut FacetBudget::for_request(None),
            &mut Refuses,
        )
        .unwrap();
        let occurrences = &view.members()[0].occurrences;
        assert_eq!(occurrences.len(), 1);
        assert_eq!(occurrences[0].at_unix_nanos, Some(NOW - 30 * DAY));
    }

    #[test]
    fn a_member_lists_at_most_its_cap_of_occurrences_and_the_request_shares_one_pool() {
        let (_dir, db) = open();
        let nate = entity(1);
        let days: Vec<(u64, u64)> = (0..12u64).map(|d| (d + 1, NOW + d * DAY)).collect();
        let mut many = claim(nate, 10, StatementObject::Entity(entity(3)));
        many.evidence = cite(&days);
        let mut other = claim(nate, 10, StatementObject::Entity(entity(4)));
        other.evidence = cite(&days);
        put(&db, scope(), &[many, other]);

        let view = read(&db, nate, &relation(&[10]));
        for member in view.members() {
            assert_eq!(member.occurrence_total, 12);
            assert_eq!(member.occurrences.len(), MAX_MEMBER_OCCURRENCES);
        }

        let rtxn = db.read_txn().unwrap();
        let mut budget = FacetBudget::new(MAX_REQUEST_ROW_READS, 3, None);
        let view = read_facet(
            &rtxn,
            scope(),
            nate,
            &relation(&[10]),
            NOW,
            &mut budget,
            &mut Undated,
        )
        .unwrap();
        assert_eq!(view.occurrence_count(), 3);
        assert_eq!(budget.occurrences_left(), 0);
        assert!(view.members().iter().all(|m| m.occurrence_total == 12));
        assert_eq!(view.truncation(), None);
    }

    #[test]
    fn a_class_facet_keeps_the_holders_claims_about_entities_of_that_class_from_either_side() {
        const TOURNAMENT: u32 = 900;
        let (_dir, db) = open();
        let (nate, joanna) = (entity(1), entity(2));
        let (tournament_a, tournament_b, dog) = (entity(3), entity(4), entity(5));
        tag(&db, scope(), tournament_a, TOURNAMENT);
        tag(&db, scope(), tournament_b, TOURNAMENT);
        tag(&db, other_space(), dog, TOURNAMENT);
        put(
            &db,
            scope(),
            &[
                claim(nate, 10, StatementObject::Entity(tournament_a)),
                claim(nate, 11, StatementObject::Entity(tournament_b)),
                claim(nate, 12, StatementObject::Entity(dog)),
                claim(
                    nate,
                    13,
                    StatementObject::Value(StatementValue::Text("chess".into())),
                ),
                claim(joanna, 10, StatementObject::Entity(tournament_a)),
            ],
        );
        let rtxn = db.read_txn().unwrap();
        for side in [ClassSide::Subject, ClassSide::Class] {
            let (_, members) = scan_side(&rtxn, nate, TOURNAMENT, Some(side));
            let mut values: Vec<_> = members.iter().map(|m| m.value.as_entity()).collect();
            values.sort();
            assert_eq!(
                values,
                vec![Some(tournament_a), Some(tournament_b)],
                "{side:?}"
            );
        }
        let view = read(&db, nate, &FacetKey::Class(EntityTypeId::from(TOURNAMENT)));
        assert_eq!(view.total(), 2);
        let view = read(
            &db,
            joanna,
            &FacetKey::Class(EntityTypeId::from(TOURNAMENT)),
        );
        assert_eq!(view.total(), 1);
    }

    #[test]
    fn a_class_read_walks_the_side_with_fewer_rows_to_touch() {
        const GAME: u32 = 901;
        const PERSON_CLASS: u32 = 902;
        let (_dir, db) = open();
        let (nate, joanna) = (entity(1), entity(2));
        let mut claims = Vec::new();
        for i in 0..30u8 {
            tag(&db, scope(), entity(100 + i), GAME);
            claims.push(claim(joanna, 10, StatementObject::Entity(entity(100 + i))));
            claims.push(claim(joanna, 11, StatementObject::Entity(entity(200 + i))));
        }
        claims.push(claim(nate, 10, StatementObject::Entity(entity(100))));
        put(&db, scope(), &claims);
        tag(&db, scope(), nate, PERSON_CLASS);

        let rtxn = db.read_txn().unwrap();
        // Nate has one claim; the class has thirty entities.
        assert_eq!(
            scan_side(&rtxn, nate, GAME, None).0,
            Some(ClassSide::Subject)
        );
        // Joanna has sixty claims; the class has one entity.
        assert_eq!(
            scan_side(&rtxn, joanna, PERSON_CLASS, None).0,
            Some(ClassSide::Class)
        );
    }

    #[test]
    fn a_holds_facet_and_the_holdings_of_a_thing_read_only_current_holds_claims() {
        let (_dir, db) = open();
        let holds = {
            let rtxn = db.read_txn().unwrap();
            HoldsPredicate::resolve(&rtxn)
                .unwrap()
                .expect("brain:holds seeded")
        };
        let (nate, joanna, turtles) = (entity(1), entity(2), entity(3));
        let mut held = claim(nate, holds.id().raw(), StatementObject::Entity(turtles));
        held.evidence = cite(&[(1, NOW), (2, NOW + DAY), (2, NOW + DAY)]);
        let loves = claim(joanna, 10, StatementObject::Entity(turtles));
        let mut ended = claim(joanna, holds.id().raw(), StatementObject::Entity(turtles));
        ended.valid_to_unix_nanos = Some(NOW - 1);
        put(&db, scope(), &[held, loves, ended]);

        let view = read(&db, nate, &FacetKey::Holds(holds));
        assert_eq!(view.members().len(), 1);
        assert_eq!(view.members()[0].occurrence_total, 2);

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            holds_claims(&rtxn, scope(), turtles, holds, NOW, 16),
            vec![HoldingClaim {
                holder: nate,
                denied: false,
                modality: ClaimModality::Actual,
                sources: 2,
            }]
        );
        assert!(holds_claims(&rtxn, other_space(), turtles, holds, NOW, 16).is_empty());
        assert!(holds_claims(&rtxn, scope(), turtles, holds, NOW, 0).is_empty());
    }

    #[test]
    fn a_thing_the_holder_holds_and_acts_on_is_one_member_with_every_claims_occurrences() {
        const TURTLE: u32 = 903;
        let (_dir, db) = open();
        let holds = {
            let rtxn = db.read_txn().unwrap();
            HoldsPredicate::resolve(&rtxn)
                .unwrap()
                .expect("brain:holds seeded")
        };
        let (nate, shell0, shell1) = (entity(1), entity(30), entity(31));
        tag(&db, scope(), shell0, TURTLE);
        tag(&db, scope(), shell1, TURTLE);
        // "I fed my turtle Shell0": one memory files the feeding and the holding.
        let mut held0 = claim(nate, holds.id().raw(), StatementObject::Entity(shell0));
        held0.evidence = cite(&[(1, NOW)]);
        let mut fed0 = claim(nate, 10, StatementObject::Entity(shell0));
        fed0.evidence = cite(&[(1, NOW)]);
        // Shell1 is held as told one day and fed as told the next.
        let mut held1 = claim(nate, holds.id().raw(), StatementObject::Entity(shell1));
        held1.evidence = cite(&[(3, NOW + DAY)]);
        let mut fed1 = claim(nate, 10, StatementObject::Entity(shell1));
        fed1.evidence = cite(&[(4, NOW + 2 * DAY)]);
        let claims = [held0.id, fed0.id, held1.id, fed1.id];
        put(&db, scope(), &[held0, fed0, held1, fed1]);

        let view = read(&db, nate, &FacetKey::Class(EntityTypeId::from(TURTLE)));
        assert_eq!(view.total(), 2, "two turtles, four claims");
        assert_eq!(view.truncation(), None);
        let member = |turtle: EntityId| {
            view.members()
                .iter()
                .find(|member| member.value.as_entity() == Some(turtle))
                .expect("each turtle is a member")
        };
        let (first, second) = (member(shell0), member(shell1));
        let mut grouped = first.claims.clone();
        grouped.sort_unstable();
        let mut expected = vec![claims[0], claims[1]];
        expected.sort_unstable();
        assert_eq!(grouped, expected);
        assert_eq!(first.occurrence_total, 1, "one memory telling both claims");
        assert_eq!(first.occurrences[0].memory, memory(1));
        assert_eq!(second.claims.len(), 2);
        assert_eq!(second.occurrence_total, 2);
        assert_eq!(
            second
                .occurrences
                .iter()
                .map(|occurrence| occurrence.memory)
                .collect::<Vec<_>>(),
            [memory(3), memory(4)]
        );
    }

    #[test]
    fn literals_differing_only_in_case_and_spacing_are_one_member() {
        let (_dir, db) = open();
        let nate = entity(1);
        let text = |value: &str| StatementObject::Value(StatementValue::Text(value.into()));
        let mut first = claim(nate, 10, text("Rock  climbing"));
        first.evidence = cite(&[(1, NOW)]);
        let mut second = claim(nate, 10, text("rock climbing"));
        second.evidence = cite(&[(2, NOW + DAY)]);
        put(
            &db,
            scope(),
            &[first, second, claim(nate, 10, text("chess"))],
        );

        let view = read(&db, nate, &relation(&[10]));
        assert_eq!(view.total(), 2);
        let climbing = view
            .members()
            .iter()
            .find(|member| member.claims.len() == 2)
            .expect("both spellings grouped");
        assert_eq!(climbing.occurrence_total, 2);
    }

    #[test]
    fn two_holders_of_one_value_under_one_key_mark_it_shared() {
        let (_dir, db) = open();
        let (nate, joanna, other) = (entity(1), entity(2), entity(3));
        let (board_game, chess) = (entity(4), entity(5));
        put(
            &db,
            scope(),
            &[
                claim(nate, 10, StatementObject::Entity(board_game)),
                claim(nate, 10, StatementObject::Entity(chess)),
                claim(joanna, 10, StatementObject::Entity(board_game)),
                claim(other, 11, StatementObject::Entity(chess)),
            ],
        );
        let key = relation(&[10]);
        let shared = |view: &FacetView, value: EntityId| {
            view.members()
                .iter()
                .find(|m| m.value.as_entity() == Some(value))
                .map(|m| m.shared)
        };
        let mut a = read(&db, nate, &key);
        let mut b = read(&db, joanna, &key);
        mark_shared(&mut a, &mut b);
        assert_eq!(shared(&a, board_game), Some(true));
        assert_eq!(shared(&a, chess), Some(false));
        assert_eq!(shared(&b, board_game), Some(true));

        let mut a = read(&db, nate, &key);
        let mut c = read(&db, other, &relation(&[11]));
        mark_shared(&mut a, &mut c);
        assert!(a.members().iter().all(|m| !m.shared));
    }

    #[test]
    fn a_relation_sense_group_is_non_empty_bounded_and_distinct() {
        let p = PredicateId::from;
        assert_eq!(RelationSenses::new(&[]), Err(RelationSensesError::Empty));
        assert_eq!(
            RelationSenses::new(&[p(1), p(2), p(1)]).unwrap().senses(),
            &[p(1), p(2)]
        );
        let nine: Vec<_> = (0..9).map(p).collect();
        assert_eq!(
            RelationSenses::new(&nine),
            Err(RelationSensesError::TooMany(9))
        );
        let eight_twice: Vec<_> = (0..8).chain(0..8).map(p).collect();
        assert_eq!(RelationSenses::new(&eight_twice).unwrap().senses().len(), 8);
    }
}
