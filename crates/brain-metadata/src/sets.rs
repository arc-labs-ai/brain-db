//! Set reads — what one holder has under the spans a cue binds, read past a
//! recall's top-k.
//!
//! A set read is a view over the holder's stored sets
//! ([`crate::tables::set_members`]), which the statement lifecycle keeps
//! exact: restatement merges evidence into one row, supersession, FORGET,
//! merge and purge refile the claims they change, and every set is scoped to
//! one `(namespace, space)`. Reading a set therefore needs no maintenance of
//! its own.
//!
//! A read is one [`SetQuery`]: one **holder** entity and one or more
//! [`SetSpan`]s, one per cue span. A span holds one or more
//! [`SetReading`]s — the ways the span's words bind:
//!
//! - [`SetReading::Relation`] — the holder's claims under a group of relation
//!   senses, the holder as their subject;
//! - [`SetReading::RelationOf`] — the claims under a group of relation senses
//!   whose object is the holder, the holder in the object role;
//! - [`SetReading::Class`] — the holder's values tagged with one class;
//! - [`SetReading::Holds`] — the holder's `brain:holds` set.
//!
//! **Members satisfy every span**: AND across spans, OR within one span's
//! readings. Each span is one or more member-ordered ranges, so the members
//! of several spans are found by a merge-join that reads each range once; a
//! span of classes only is checked per candidate member by one point lookup of
//! the member's class tags. A read costs O(log n + k) rows per range for k
//! members, never the holder's other claims or the size of the space.
//!
//! **Least relaxation.** When fewer than [`SET_SHAPE_MEMBERS`] members satisfy
//! every span, the read keeps the largest subset of spans that still yields
//! that many, the one with the fewest members among subsets of that size, and
//! reports the dropped spans in [`SetView::relaxed`]. When no non-empty subset
//! yields a set, nothing is relaxed and the full conjunction is returned.
//!
//! A **member** is one distinct value: the value entity, or the literal with
//! case and spacing folded. Every affirming, non-tombstoned claim of the holder
//! about that value the source asserts (a modal claim — possible, advised,
//! wanted — never is) is grouped under it, so [`SetView::total`] counts
//! members, never claims. A member carries its most current claim's currency
//! and modality, returned rather than filtered on, so a claim that ended or an
//! intended one is marked rather than counted silently. A claim the store
//! withdrew, voided, left unsupported or holds as stale is not grouped, and
//! neither is one whose validity window has not opened yet.
//!
//! An **occurrence** is one telling of a member: per claim, the event day, or,
//! for a claim with no event time, the day a citing memory happened — the time
//! its source says it happened or was said, read through
//! [`MemoryOccurredTimes`]. A citing memory whose source names no time is an
//! undated occurrence of its own: when it was ingested is never taken for when
//! it happened. A memory citing several of a member's claims is one occurrence
//! of it.
//!
//! **Bounds.** The read lists every member and every occurrence; how many of
//! them a response carries is the response's byte budget, applied where the
//! response is encoded. The only bound here is the request deadline in
//! [`SetReadBudget`]: a read it stops is marked [`SetView::stopped`] and its
//! total is then a lower bound.

use std::collections::HashMap;
use std::time::Instant;

use brain_core::{
    ClaimModality, Currency, EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, MemoryId,
    PredicateId, Statement, StatementId, StatementKind, StatementObject,
};
use brain_protocol::schema::{PredicateDef, Schema, SchemaItem};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};
use smallvec::SmallVec;

use crate::schema::predicate::{
    predicate_id_by_qname, predicate_lookup_by_qname, PredicateOpError,
};
use crate::statement::{evidence_overflow_load, statement_get, StatementOpError};
use crate::tables::entity_class::{ClassesByEntityKey, CLASSES_BY_ENTITY_TABLE};
use crate::tables::scope::{DeclScope, RowScope};
pub use crate::tables::set_members::OccurrenceCounts;
use crate::tables::set_members::{
    member_claim_bounds, occurrence_counts, MemberKindMismatch, SetCursor, SetEntry, SetKey,
    SetMember, SetMemberKey, SetReadError, SET_MEMBERS_TABLE, SET_MEMBER_CLAIMS_TABLE,
};

/// The fewest members a set answer has: one member is a single claim, the
/// claim lane's answer, not a collection. Relaxation looks for this many.
pub const SET_SHAPE_MEMBERS: u32 = 2;

const NANOS_PER_DAY: u64 = 86_400 * 1_000_000_000;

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

/// The predicates one relation span is bound to: at least one, each once.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RelationSenses(Vec<PredicateId>);

/// A relation sense group with no sense.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("a relation reading needs at least one sense")]
pub struct NoSenses;

impl RelationSenses {
    /// The distinct predicates of `senses`, in first-seen order.
    pub fn new(senses: &[PredicateId]) -> Result<Self, NoSenses> {
        let mut distinct = Vec::with_capacity(senses.len());
        for sense in senses {
            if !distinct.contains(sense) {
                distinct.push(*sense);
            }
        }
        if distinct.is_empty() {
            return Err(NoSenses);
        }
        Ok(Self(distinct))
    }

    #[must_use]
    pub fn senses(&self) -> &[PredicateId] {
        &self.0
    }
}

/// One way a cue span binds: the stored sets it reads.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SetReading {
    /// The holder's claims under any of these senses, the holder as subject.
    Relation(RelationSenses),
    /// The claims under any of these senses whose object is the holder; the
    /// members are their subjects.
    RelationOf(RelationSenses),
    /// The holder's values tagged with this class.
    Class(EntityTypeId),
    /// The holder's holdings.
    Holds(HoldsPredicate),
}

impl SetReading {
    /// The stored sets this reading reads, each one range.
    fn keys(&self) -> SmallVec<[SetKey; 4]> {
        match self {
            Self::Relation(senses) => senses
                .senses()
                .iter()
                .map(|s| SetKey::Relation(*s))
                .collect(),
            Self::RelationOf(senses) => senses
                .senses()
                .iter()
                .map(|s| SetKey::RelationOf(*s))
                .collect(),
            Self::Class(class) => smallvec::smallvec![SetKey::Class(*class)],
            Self::Holds(holds) => smallvec::smallvec![SetKey::Relation(holds.id())],
        }
    }

    /// The holder's occurrence sets under this reading: one per relation
    /// sense, whichever end the holder reads, and the class's set for a
    /// class; none for holdings.
    fn occurrence_keys(&self) -> SmallVec<[SetKey; 4]> {
        match self {
            Self::Relation(senses) | Self::RelationOf(senses) => senses
                .senses()
                .iter()
                .map(|s| SetKey::Occurrences(*s))
                .collect(),
            Self::Class(class) => smallvec::smallvec![SetKey::OccurrencesOfClass(*class)],
            Self::Holds(_) => SmallVec::new(),
        }
    }
}

/// One cue span's readings: a member satisfies the span when any reading
/// holds it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SetSpan(Vec<SetReading>);

/// A span or query with nothing to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EmptySetQuery {
    #[error("a set span needs at least one reading")]
    Span,
    #[error("a set query needs at least one span")]
    Query,
}

impl SetSpan {
    /// The distinct readings of `readings`, in first-seen order.
    pub fn new(readings: Vec<SetReading>) -> Result<Self, EmptySetQuery> {
        let mut distinct: Vec<SetReading> = Vec::with_capacity(readings.len());
        for reading in readings {
            if !distinct.contains(&reading) {
                distinct.push(reading);
            }
        }
        if distinct.is_empty() {
            return Err(EmptySetQuery::Span);
        }
        Ok(Self(distinct))
    }

    #[must_use]
    pub fn readings(&self) -> &[SetReading] {
        &self.0
    }

    /// Whether every reading is a class: the span constrains a member's
    /// class and is checked per member rather than read as a range.
    fn classes_only(&self) -> bool {
        self.0.iter().all(|r| matches!(r, SetReading::Class(_)))
    }
}

/// One holder and the spans its members must satisfy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetQuery {
    holder: EntityId,
    spans: Vec<SetSpan>,
}

impl SetQuery {
    pub fn new(holder: EntityId, spans: Vec<SetSpan>) -> Result<Self, EmptySetQuery> {
        if spans.is_empty() {
            return Err(EmptySetQuery::Query);
        }
        Ok(Self { holder, spans })
    }

    #[must_use]
    pub const fn holder(&self) -> EntityId {
        self.holder
    }

    #[must_use]
    pub fn spans(&self) -> &[SetSpan] {
        &self.spans
    }
}

/// Whether a member is in force when the set is read.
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

    /// How current a grouped claim is; a member shows its most current claim.
    const fn rank(self) -> u8 {
        match self {
            Self::Current => 4,
            Self::Contested => 3,
            Self::Ended => 2,
            Self::Superseded => 1,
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

/// When the memories a set read cites happened.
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

/// Which end of its claims a member holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberRole {
    /// The member is the claims' object: what the holder has.
    Object,
    /// The member is the claims' subject: who or what has the holder.
    Subject,
}

/// One distinct value of the holder under the query's spans, with every claim
/// about it grouped. `statement` and the claim fields are the most current
/// grouped claim's.
#[derive(Clone, Debug, PartialEq)]
pub struct ListedMember {
    pub statement: StatementId,
    /// Every grouped claim, `statement` first.
    pub claims: Vec<StatementId>,
    pub predicate: PredicateId,
    /// The member: the claim's object, or, for a member holding the claim's
    /// subject end, that subject entity.
    pub value: StatementObject,
    pub role: MemberRole,
    pub kind: StatementKind,
    pub modality: ClaimModality,
    pub currency: MemberCurrency,
    pub event_at_unix_nanos: Option<u64>,
    /// Every distinct occurrence, earliest first, undated last.
    pub occurrences: Vec<Occurrence>,
    /// Another holder's set under the same spans holds the same value entity.
    pub shared: bool,
}

/// The members one holder has under one query.
#[derive(Clone, Debug, PartialEq)]
pub struct SetView {
    query: SetQuery,
    relaxed: Vec<usize>,
    occurrences: Vec<Option<OccurrenceCounts>>,
    members: Vec<ListedMember>,
    total: u32,
    stopped: bool,
}

impl SetView {
    #[must_use]
    pub const fn holder(&self) -> EntityId {
        self.query.holder
    }

    #[must_use]
    pub const fn query(&self) -> &SetQuery {
        &self.query
    }

    /// The indexes of the query's spans the read dropped, ascending; empty
    /// when every span holds of every member.
    #[must_use]
    pub fn relaxed(&self) -> &[usize] {
        &self.relaxed
    }

    /// The holder's occurrences under each of the query's spans, in span
    /// order: each occurrence counted once however often it was told, summed
    /// over the span's distinct occurrence sets; `None` for a span no event
    /// the holder took part in was told under (holdings and facts).
    #[must_use]
    pub fn occurrences(&self) -> &[Option<OccurrenceCounts>] {
        &self.occurrences
    }

    /// Every member, in member-index order.
    #[must_use]
    pub fn members(&self) -> &[ListedMember] {
        &self.members
    }

    /// Members found: exact unless [`Self::stopped`], then a lower bound.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.total
    }

    /// Whether the deadline stopped the read before its last member.
    #[must_use]
    pub const fn stopped(&self) -> bool {
        self.stopped
    }
}

/// Mark the members two holders' sets hold in common: the same value entity
/// in the same role, under spans naming the same relations and classes
/// (whichever end of a relation each holder reads). Sets of one holder, or
/// under spans naming different relations or classes, are left as read.
pub fn mark_shared(a: &mut SetView, b: &mut SetView) {
    if a.query.holder == b.query.holder || !same_names(&a.query.spans, &b.query.spans) {
        return;
    }
    for left in &mut a.members {
        let Some(value) = left.value.as_entity() else {
            continue;
        };
        for right in &mut b.members {
            if right.value.as_entity() == Some(value) && right.role == left.role {
                left.shared = true;
                right.shared = true;
            }
        }
    }
}

/// Whether two span lists name the same relations, classes and holdings,
/// span by span, whichever end of each relation they read.
fn same_names(a: &[SetSpan], b: &[SetSpan]) -> bool {
    fn names(span: &SetSpan) -> Vec<SetReading> {
        let mut names: Vec<SetReading> = span
            .readings()
            .iter()
            .map(|reading| match reading {
                SetReading::RelationOf(senses) => SetReading::Relation(senses.clone()),
                other => other.clone(),
            })
            .collect();
        names.dedup();
        names
    }
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| names(a) == names(b))
}

/// The work every set read of one request spends together: bounded by the
/// request deadline, with every row read counted.
#[derive(Debug)]
pub struct SetReadBudget {
    deadline: Option<Instant>,
    rows_read: u64,
    stopped: bool,
}

impl SetReadBudget {
    #[must_use]
    pub const fn new(deadline: Option<Instant>) -> Self {
        Self {
            deadline,
            rows_read: 0,
            stopped: false,
        }
    }

    /// Index and primary rows every read of this budget has read.
    #[must_use]
    pub const fn rows_read(&self) -> u64 {
        self.rows_read
    }

    /// Whether the deadline stopped the request's reads.
    #[must_use]
    pub const fn stopped(&self) -> bool {
        self.stopped
    }

    /// Spend one row read; `false` once the deadline has passed.
    fn charge(&mut self) -> bool {
        if self.stopped {
            return false;
        }
        if self.deadline.is_some_and(|at| Instant::now() >= at) {
            self.stopped = true;
            return false;
        }
        self.rows_read += 1;
        true
    }
}

/// A set read failed on storage.
#[derive(Debug, thiserror::Error)]
pub enum SetsReadError {
    #[error("set table: {0}")]
    Table(#[from] redb::TableError),
    #[error("set storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("set statement: {0}")]
    Statement(#[from] StatementOpError),
    #[error(transparent)]
    OccurredTime(#[from] OccurredTimeError),
    #[error("set row: {0}")]
    Set(#[from] SetReadError),
    #[error("set row: {0}")]
    SetMember(#[from] MemberKindMismatch),
}

/// Read `query` in `scope` at `now`, spending from the request's `budget`,
/// dating occurrences by when their memories happened as `occurred` reads it.
///
/// Members are the holder's own claims only; another holder's claims are never
/// members. Spans conjoin, with the least relaxation the module doc states.
/// Each listed member reads its own supporting claims and nothing else; the
/// rows read are the spans' set rows, one class probe per candidate for a
/// class-only span, the members' claim rows and their primary rows, each
/// distinct memory dated through `occurred`, and one range per distinct
/// occurrence set of each span — never the holder's other claims.
pub fn read_set(
    rtxn: &ReadTransaction,
    scope: RowScope,
    query: &SetQuery,
    now_unix_nanos: u64,
    budget: &mut SetReadBudget,
    occurred: &mut dyn MemoryOccurredTimes,
) -> Result<SetView, SetsReadError> {
    let set_rows = rtxn.open_table(SET_MEMBERS_TABLE)?;
    let class_tags = rtxn.open_table(CLASSES_BY_ENTITY_TABLE)?;
    let join = Join {
        set_rows: &set_rows,
        class_tags: &class_tags,
        scope,
        holder: query.holder,
    };
    let kept = join.least_relaxation(&query.spans, budget)?;
    let relaxed = (0..query.spans.len())
        .filter(|index| !kept.contains(index))
        .collect();
    let spans: Vec<&SetSpan> = kept.iter().map(|index| &query.spans[*index]).collect();
    let mut scan = Scan {
        rtxn,
        scope,
        holder: query.holder,
        now_unix_nanos,
        members: Vec::new(),
        budget,
        occurred,
        occurred_at: HashMap::new(),
    };
    let mut plan = join.open(&spans)?;
    while let Some((member, holding)) = plan.next(&join, scan.budget)? {
        if !scan.member(member, &holding)? {
            break;
        }
    }
    let stopped = scan.budget.stopped();
    let members = scan.members;
    let occurrences = query
        .spans
        .iter()
        .map(|span| span_occurrences(&set_rows, scope, query.holder, span))
        .collect::<Result<_, _>>()?;
    Ok(SetView {
        query: query.clone(),
        relaxed,
        occurrences,
        total: u32::try_from(members.len()).unwrap_or(u32::MAX),
        members,
        stopped,
    })
}

/// What `holder`'s occurrence sets under `span` count, each distinct set
/// read once in one range; `None` when they hold no occurrence and no
/// open-ended happening.
fn span_occurrences(
    set_rows: &impl ReadableTable<SetMemberKey, u32>,
    scope: RowScope,
    holder: EntityId,
    span: &SetSpan,
) -> Result<Option<OccurrenceCounts>, SetsReadError> {
    let mut keys: SmallVec<[SetKey; 4]> = SmallVec::new();
    for key in span.readings().iter().flat_map(SetReading::occurrence_keys) {
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    let mut counts = OccurrenceCounts::default();
    for key in keys {
        counts = counts.plus(occurrence_counts(set_rows, scope, holder, key)?);
    }
    Ok((!counts.is_empty()).then_some(counts))
}

/// The ranges and tags one holder's spans are read from.
struct Join<'a, 't> {
    set_rows: &'t redb::ReadOnlyTable<SetMemberKey, u32>,
    class_tags: &'a redb::ReadOnlyTable<ClassesByEntityKey, ()>,
    scope: RowScope,
    holder: EntityId,
}

/// One span read as ranges: the union of its readings' sets, in member order.
struct SpanCursor<'t> {
    cursors: SmallVec<[SetCursor<'t>; 4]>,
}

impl SpanCursor<'_> {
    /// The least member any range holds; `None` past every range's end or
    /// once the budget stopped the read.
    fn head(&mut self, budget: &mut SetReadBudget) -> Result<Option<SetMember>, SetsReadError> {
        let mut least: Option<SetMember> = None;
        for cursor in &mut self.cursors {
            if !cursor.is_read() && !budget.charge() {
                return Ok(None);
            }
            if let Some(row) = cursor.peek()? {
                if least.is_none_or(|least| row.member < least) {
                    least = Some(row.member);
                }
            }
        }
        Ok(least)
    }

    /// Move every range past each member below `target`; `false` once the
    /// budget stopped the read.
    fn skip_below(
        &mut self,
        target: SetMember,
        budget: &mut SetReadBudget,
    ) -> Result<bool, SetsReadError> {
        for cursor in &mut self.cursors {
            loop {
                if !cursor.is_read() && !budget.charge() {
                    return Ok(false);
                }
                match cursor.peek()? {
                    Some(row) if row.member < target => cursor.advance(),
                    _ => break,
                }
            }
        }
        Ok(true)
    }

    /// Take `member` from every range holding it, recording each set entry.
    fn take(
        &mut self,
        member: SetMember,
        holding: &mut HoldingEntries,
    ) -> Result<(), SetsReadError> {
        for cursor in &mut self.cursors {
            if cursor.peek()?.is_some_and(|row| row.member == member) {
                holding.push(SetEntry::new(cursor.key(), member)?);
                cursor.advance();
            }
        }
        Ok(())
    }
}

/// One conjunction of spans, opened: the ranged spans merge-joined and the
/// class-only spans checked per candidate.
struct OpenJoin<'t, 's> {
    ranged: Vec<SpanCursor<'t>>,
    checked: Vec<&'s SetSpan>,
}

impl<'a, 't> Join<'a, 't> {
    /// Open the conjunction of `spans`. Spans of classes only are checked
    /// per member unless every span is, when the first is read as ranges.
    fn open<'s>(&self, spans: &[&'s SetSpan]) -> Result<OpenJoin<'t, 's>, SetsReadError> {
        let mut ranged_spans: Vec<&SetSpan> = Vec::new();
        let mut checked: Vec<&'s SetSpan> = Vec::new();
        for span in spans {
            if span.classes_only() {
                checked.push(span);
            } else {
                ranged_spans.push(span);
            }
        }
        if ranged_spans.is_empty() && !checked.is_empty() {
            ranged_spans.push(checked.remove(0));
        }
        let mut ranged = Vec::with_capacity(ranged_spans.len());
        for span in ranged_spans {
            let mut cursors = SmallVec::new();
            for reading in span.readings() {
                for key in reading.keys() {
                    cursors.push(SetCursor::open(
                        self.set_rows,
                        self.scope,
                        self.holder,
                        key,
                    )?);
                }
            }
            ranged.push(SpanCursor { cursors });
        }
        Ok(OpenJoin { ranged, checked })
    }

    /// Whether `member` carries a class of every checked span; one point
    /// lookup per class tried. A literal carries no class.
    fn classed(
        &self,
        member: SetMember,
        checked: &[&SetSpan],
        budget: &mut SetReadBudget,
    ) -> Result<Option<bool>, SetsReadError> {
        let SetMember::Entity(entity) = member else {
            return Ok(Some(checked.is_empty()));
        };
        for span in checked {
            let mut any = false;
            for reading in span.readings() {
                let SetReading::Class(class) = reading else {
                    continue;
                };
                if !budget.charge() {
                    return Ok(None);
                }
                let key = (
                    self.scope.namespace_id,
                    self.scope.space_id_bytes,
                    entity.to_bytes(),
                    class.raw(),
                );
                if self.class_tags.get(key)?.is_some() {
                    any = true;
                    break;
                }
            }
            if !any {
                return Ok(Some(false));
            }
        }
        Ok(Some(true))
    }

    /// How many members satisfy every span of `spans`: exact, or `None` once
    /// the budget stopped the count.
    fn count(
        &self,
        spans: &[&SetSpan],
        budget: &mut SetReadBudget,
    ) -> Result<Option<u32>, SetsReadError> {
        let mut open = self.open(spans)?;
        let mut count = 0u32;
        while open.next(self, budget)?.is_some() {
            count = count.saturating_add(1);
        }
        Ok((!budget.stopped()).then_some(count))
    }

    /// The indexes of `spans` the read keeps, ascending: every span when
    /// their conjunction holds a set, else the largest subset that does,
    /// fewest members first on a tie, earliest spans first after that. Every
    /// span when no subset holds a set or the budget stops the search.
    fn least_relaxation(
        &self,
        spans: &[SetSpan],
        budget: &mut SetReadBudget,
    ) -> Result<Vec<usize>, SetsReadError> {
        let all: Vec<usize> = (0..spans.len()).collect();
        let pick = |indexes: &[usize]| -> Vec<&SetSpan> {
            indexes.iter().map(|index| &spans[*index]).collect()
        };
        if spans.len() == 1 {
            return Ok(all);
        }
        match self.count(&pick(&all), budget)? {
            Some(count) if count >= SET_SHAPE_MEMBERS => return Ok(all),
            None => return Ok(all),
            Some(_) => {}
        }
        for size in (1..spans.len()).rev() {
            let mut best: Option<(u32, Vec<usize>)> = None;
            let mut subset: Vec<usize> = (0..size).collect();
            loop {
                let Some(count) = self.count(&pick(&subset), budget)? else {
                    return Ok(all);
                };
                if count >= SET_SHAPE_MEMBERS
                    && best.as_ref().is_none_or(|(least, _)| count < *least)
                {
                    best = Some((count, subset.clone()));
                }
                if !next_subset(&mut subset, spans.len()) {
                    break;
                }
            }
            if let Some((_, kept)) = best {
                return Ok(kept);
            }
        }
        Ok(all)
    }
}

/// Advance `subset`, ascending indexes below `of`, to the next subset of its
/// size in lexicographic order; `false` after the last.
fn next_subset(subset: &mut [usize], of: usize) -> bool {
    let size = subset.len();
    for position in (0..size).rev() {
        if subset[position] < of - size + position {
            subset[position] += 1;
            for after in position + 1..size {
                subset[after] = subset[after - 1] + 1;
            }
            return true;
        }
    }
    false
}

/// The set entries of the ranged spans holding one member. The inline
/// capacity is layout only: any number of entries is held.
type HoldingEntries = SmallVec<[SetEntry; 4]>;

impl OpenJoin<'_, '_> {
    /// The next member every span holds, with the set entries of the ranged
    /// spans that hold it; `None` at the end or once the budget stopped.
    fn next(
        &mut self,
        join: &Join<'_, '_>,
        budget: &mut SetReadBudget,
    ) -> Result<Option<(SetMember, HoldingEntries)>, SetsReadError> {
        loop {
            let mut greatest: Option<SetMember> = None;
            for span in &mut self.ranged {
                match span.head(budget)? {
                    Some(member) => {
                        if greatest.is_none_or(|greatest| member > greatest) {
                            greatest = Some(member);
                        }
                    }
                    None => return Ok(None),
                }
            }
            let Some(greatest) = greatest else {
                return Ok(None);
            };
            let mut all = true;
            for span in &mut self.ranged {
                if !span.skip_below(greatest, budget)? {
                    return Ok(None);
                }
                if span.head(budget)? != Some(greatest) {
                    all = false;
                }
            }
            if budget.stopped() {
                return Ok(None);
            }
            if !all {
                continue;
            }
            let mut holding = SmallVec::new();
            for span in &mut self.ranged {
                span.take(greatest, &mut holding)?;
            }
            match join.classed(greatest, &self.checked, budget)? {
                Some(true) => return Ok(Some((greatest, holding))),
                Some(false) => {}
                None => return Ok(None),
            }
        }
    }
}

struct Scan<'a, 'b> {
    rtxn: &'a ReadTransaction,
    scope: RowScope,
    holder: EntityId,
    now_unix_nanos: u64,
    members: Vec<ListedMember>,
    budget: &'b mut SetReadBudget,
    occurred: &'b mut dyn MemoryOccurredTimes,
    /// When each cited memory read so far happened, `None` when its source
    /// names no time.
    occurred_at: HashMap<MemoryId, Option<u64>>,
}

impl Scan<'_, '_> {
    /// Read the claims of `member` under every entry holding it and list it
    /// when one of them qualifies; `false` once the budget stops the read.
    fn member(&mut self, member: SetMember, holding: &[SetEntry]) -> Result<bool, SetsReadError> {
        let claim_rows = self.rtxn.open_table(SET_MEMBER_CLAIMS_TABLE)?;
        let mut listed: Option<ListedMember> = None;
        let mut told: Vec<Occurrence> = Vec::new();
        for entry in holding {
            let role = match entry.key() {
                SetKey::RelationOf(_) => MemberRole::Subject,
                _ => MemberRole::Object,
            };
            let (low, high) = member_claim_bounds(self.scope, self.holder, *entry);
            for row in claim_rows.range(low..=high)? {
                if !self.budget.charge() {
                    return Ok(false);
                }
                let id = StatementId::from_bytes(row?.0.value().5);
                if !self.budget.charge() {
                    return Ok(false);
                }
                let Some(statement) = statement_get(self.rtxn, id)? else {
                    continue;
                };
                if !self.consider(&mut listed, &mut told, member, role, statement)? {
                    return Ok(false);
                }
            }
        }
        if let Some(mut listed) = listed {
            told.sort_unstable_by_key(|occurrence| {
                (
                    occurrence.at_unix_nanos.is_none(),
                    occurrence.at_unix_nanos,
                    occurrence.memory,
                )
            });
            listed.occurrences = told;
            self.members.push(listed);
        }
        Ok(true)
    }

    /// Group `statement` under `listed` when it qualifies; `false` once the
    /// budget stops the read of its evidence.
    fn consider(
        &mut self,
        listed: &mut Option<ListedMember>,
        known: &mut Vec<Occurrence>,
        member: SetMember,
        role: MemberRole,
        statement: Statement,
    ) -> Result<bool, SetsReadError> {
        if statement.polarity.is_denied()
            || !statement.modality.is_asserted()
            || listed
                .as_ref()
                .is_some_and(|listed| listed.claims.contains(&statement.id))
        {
            return Ok(true);
        }
        let Some(currency) = MemberCurrency::of(&statement, self.now_unix_nanos) else {
            return Ok(true);
        };
        let Some(told) = self.told(&statement)? else {
            return Ok(false);
        };
        let event_at_unix_nanos = dated_at(&statement);
        let Statement {
            id,
            kind,
            predicate,
            object,
            modality,
            ..
        } = statement;
        let value = match (role, member) {
            (MemberRole::Subject, SetMember::Entity(subject)) => StatementObject::Entity(subject),
            _ => object,
        };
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
        match listed {
            None => {
                *listed = Some(ListedMember {
                    statement: id,
                    claims: vec![id],
                    predicate,
                    value,
                    role,
                    kind,
                    modality,
                    currency,
                    event_at_unix_nanos,
                    occurrences: Vec::new(),
                    shared: false,
                });
            }
            Some(member) if currency.rank() > member.currency.rank() => {
                member.statement = id;
                member.claims.insert(0, id);
                member.predicate = predicate;
                member.value = value;
                member.role = role;
                member.kind = kind;
                member.modality = modality;
                member.currency = currency;
                member.event_at_unix_nanos = event_at_unix_nanos;
            }
            Some(member) => member.claims.push(id),
        }
        Ok(true)
    }

    /// Every distinct occurrence `statement`'s evidence tells; `None` once
    /// the budget stops the read of overflowed evidence or of a citing
    /// memory's occurred time.
    fn told(&mut self, statement: &Statement) -> Result<Option<Vec<Occurrence>>, SetsReadError> {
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
            let at_unix_nanos = if dated_at(statement).is_some() {
                None
            } else {
                match self.occurred_at(entry.memory_id)? {
                    Some(at) => at,
                    None => return Ok(None),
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
        occurrences_of(&mut citations, dated_at(statement), &mut |occurrence| {
            told.push(occurrence);
        });
        Ok(Some(told))
    }

    /// When `memory` happened, read once per memory per read; `None` once
    /// the budget stopped the read.
    fn occurred_at(&mut self, memory: MemoryId) -> Result<Option<Option<u64>>, SetsReadError> {
        if let Some(at) = self.occurred_at.get(&memory) {
            return Ok(Some(*at));
        }
        if !self.budget.charge() {
            return Ok(None);
        }
        let at = self.occurred.occurred_at(memory)?;
        self.occurred_at.insert(memory, at);
        Ok(Some(at))
    }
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

/// When a claim's own words date what it states: its event time, else the
/// start of its occurred time. None for a claim its words do not date.
fn dated_at(statement: &Statement) -> Option<u64> {
    statement.event_at_unix_nanos.or_else(|| {
        statement
            .occurred
            .and_then(brain_core::OccurredTime::start_after_epoch)
    })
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

#[cfg(all(test, not(miri)))]
#[path = "sets_tests.rs"]
mod tests;
