//! Reference traversal for storage and lifecycle fixtures.

use std::collections::HashMap;
use std::time::Instant;

use crate::statement::{evidence_overflow_load, statement_get};
use crate::tables::set_members::{member_claim_bounds, occurrence_counts};
use brain_core::{EvidenceEntry, EvidenceRef};

use super::*;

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

/// The earlier of two occurrence times; a known time is earlier than none.
fn earliest(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (known, None) | (None, known) => known,
    }
}
