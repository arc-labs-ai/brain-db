//! Scoped set posting ranges and recall member evidence types.
//!
//! Each posting identifies a holder, a typed member, and a claim candidate.
//! The query engine admits the claim and its source before joining span
//! bindings or counting distinct members.

use brain_core::{
    ClaimModality, Currency, EntityId, EntityTypeId, MemoryId, PredicateId, Statement, StatementId,
    StatementKind, StatementObject,
};
use brain_protocol::schema::{PredicateDef, Schema, SchemaItem};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};
use smallvec::SmallVec;

use crate::schema::predicate::{
    predicate_id_by_qname, predicate_lookup_by_qname, PredicateOpError,
};

use crate::tables::entity_class::{ClassesByEntityKey, CLASSES_BY_ENTITY_TABLE};
use crate::tables::scope::{DeclScope, RowScope};
pub use crate::tables::set_members::OccurrenceCounts;
use crate::tables::set_members::{
    set_bounds, SetClaimKey, SetCursor, SetEntry, SetKey, SetMember, SetMemberKey, SetReadError,
    SET_MEMBERS_TABLE, SET_MEMBER_CLAIMS_TABLE,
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
    pub fn keys(&self) -> SmallVec<[SetKey; 4]> {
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
    pub fn occurrence_keys(&self) -> SmallVec<[SetKey; 4]> {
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
/// holds it. A relation span also records its breadth: how many relations of
/// the space the cue's words for it name before any is joined to a holder.
/// A broader span is a weaker key — words a source writes for many relations
/// ("is", "have") name many — and a relaxed read drops broader spans before
/// narrower ones.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SetSpan {
    readings: Vec<SetReading>,
    breadth: Option<usize>,
}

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
        Ok(Self {
            readings: distinct,
            breadth: None,
        })
    }

    /// The span as a relation span whose words name `breadth` relations of
    /// the space.
    #[must_use]
    pub fn with_breadth(mut self, breadth: usize) -> Self {
        self.breadth = Some(breadth);
        self
    }

    #[must_use]
    pub fn readings(&self) -> &[SetReading] {
        &self.readings
    }

    /// How many relations of the space the span's words name; `None` for a
    /// span whose breadth is not recorded, which no relaxation orders.
    #[must_use]
    pub const fn breadth(&self) -> Option<usize> {
        self.breadth
    }

    /// Whether every reading is a class: the span constrains a member's
    /// class and is checked per member rather than read as a range.
    pub fn classes_only(&self) -> bool {
        self.readings
            .iter()
            .all(|r| matches!(r, SetReading::Class(_)))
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
                } else if statement.validity().has_ended_by(now_unix_nanos) {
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
    pub const fn rank(self) -> u8 {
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

/// Whether two span lists name the same relations, classes and holdings,
/// span by span, whichever end of each relation they read.
pub fn same_names(a: &[SetSpan], b: &[SetSpan]) -> bool {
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

/// Storage ranges provide candidate member/claim pairs. The query engine
/// checks each claim against its pinned publication and folds admitted rows.
pub struct SetPostings {
    claims: redb::ReadOnlyTable<SetClaimKey, ()>,
    members: redb::ReadOnlyTable<SetMemberKey, u32>,
    classes: redb::ReadOnlyTable<ClassesByEntityKey, ()>,
    scope: RowScope,
}

impl SetPostings {
    pub fn open(txn: &ReadTransaction, scope: RowScope) -> Result<Self, SetsReadError> {
        Ok(Self {
            claims: txn.open_table(SET_MEMBER_CLAIMS_TABLE)?,
            members: txn.open_table(SET_MEMBERS_TABLE)?,
            classes: txn.open_table(CLASSES_BY_ENTITY_TABLE)?,
            scope,
        })
    }

    pub fn claims(
        &self,
        holder: EntityId,
        key: SetKey,
    ) -> Result<
        impl Iterator<Item = Result<(SetMember, StatementId), SetsReadError>> + '_,
        SetsReadError,
    > {
        let (low, high) = set_bounds(self.scope, holder, key);
        let low = (low.0, low.1, low.2, low.3, low.4, [u8::MIN; 16]);
        let high = (high.0, high.1, high.2, high.3, high.4, [u8::MAX; 16]);
        Ok(self.claims.range(low..=high)?.map(move |entry| {
            let (_, _, _, _, tail, id) = entry?.0.value();
            let member = SetEntry::decode_member(key, &tail)?;
            Ok((member, StatementId::from_bytes(id)))
        }))
    }

    pub fn classed(&self, entity: EntityId, class: EntityTypeId) -> Result<bool, SetsReadError> {
        Ok(self
            .classes
            .get((
                self.scope.namespace_id,
                self.scope.space_id_bytes,
                entity.to_bytes(),
                class.raw(),
            ))?
            .is_some())
    }

    pub fn members(&self, holder: EntityId, key: SetKey) -> Result<SetCursor<'_>, SetsReadError> {
        Ok(SetCursor::open(&self.members, self.scope, holder, key)?)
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
    Statement(#[from] crate::statement::StatementOpError),
    #[cfg(test)]
    #[error(transparent)]
    OccurredTime(#[from] OccurredTimeError),
    #[error("set row: {0}")]
    Set(#[from] SetReadError),
    #[error("set row: {0}")]
    SetMember(#[from] crate::tables::set_members::MemberKindMismatch),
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

/// When a claim's own words date what it states: its event time, else the
/// start of its occurred time. None for a claim its words do not date.
pub fn dated_at(statement: &Statement) -> Option<u64> {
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

#[cfg(test)]
#[path = "sets_reference.rs"]
mod reference;
#[cfg(test)]
pub use reference::{
    mark_shared, read_set, MemoryOccurredTimes, OccurredTimeError, SetReadBudget, SetView,
};
