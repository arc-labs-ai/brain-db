//! Scoped member queries and recall evidence projection.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::mem::{size_of, size_of_val};
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::time::Instant;

use brain_core::{
    EntityId, EvidenceRef, MemoryId, Statement, StatementId, StatementObject, StatementValue,
};
use brain_metadata::query_access::{ClaimEnd, CursorItem, IndexKey, ScopedRead, VisibleClaim};
use brain_metadata::sets::{
    dated_at, occurrences_of, same_names, DatedCitation, HoldsPredicate, ListedMember,
    MemberCurrency, MemberRole, Occurrence, OccurrenceCounts, RelationSenses, SetPostings,
    SetQuery, SetReading, SetSpan, SetsReadError, SET_SHAPE_MEMBERS,
};
use brain_metadata::tables::set_members::{SetKey, SetMember};
use brain_metadata::{PredicateOpError, RecordStamp, RowScope, TextReader, VersionRow};
use brain_protocol::ops::memory::{OccurrenceQuote, MAX_OCCURRENCE_QUOTE_BYTES};
use redb::ReadTransaction;

use crate::executor::{QueryDeadline, ResidentRecallRead, ResidentSpaceRecordsError};
use crate::plan::recall::{
    bind_members, member_field, AggregateOperator, RankedRecallWork, MEMBER_TOTAL,
};
use crate::query::{
    present_row_plan, read_error, FrontierReservation, IdentityType, ProjectedRow, PullError,
    PulledRow, QueryFault, QueryScope, QueryStop, ReadFailure, ReadGrant, ReadRequest,
    RelationOccurrence, RowConsumption, RowContract, RowIdentity, RowLoweringError, RowPlanError,
    RowPull, RowSource, RowStep, Scalar, VersionedRow, Witness, WorkBudget, EXACT_RECALL_BUDGET,
};

/// An exact set publishes rows only after its checked root and every reading exhaust.
pub struct ExactSetRows {
    outcome: crate::query::ReadOutcome,
    rows: VecDeque<PulledRow>,
    _memory: Option<FrontierReservation>,
}

impl ExactSetRows {
    pub fn outcome(&self) -> &crate::query::ReadOutcome {
        &self.outcome
    }

    pub fn rows(&self) -> &VecDeque<PulledRow> {
        &self.rows
    }

    pub fn pop_front(&mut self) -> Option<PulledRow> {
        self.rows.pop_front()
    }

    pub fn into_outcome(self) -> crate::query::ReadOutcome {
        self.outcome
    }
}

/// The union inside the root streams every reading under the same required grant.
pub fn execute_exact_set(
    plan: &crate::query::PhysicalRowPlan,
    domain: crate::query::ReadDomain,
    source: impl crate::query::RequiredRowSource,
    budget: &mut WorkBudget,
) -> ExactSetRows {
    use crate::query::{execute_required_rows, BranchId, ReadDeclaration, RequiredBranch};

    let branch = BranchId(0);
    let declaration = ReadDeclaration::new(
        domain,
        Box::new([RequiredBranch::new(
            branch,
            plan.contract().occurrences().into(),
        )]),
    );
    collect_exact_rows(budget, |budget, consume| {
        execute_required_rows(
            declaration,
            budget,
            |_| Ok(source),
            |_, _| Ok(plan),
            consume,
        )
    })
}

type ExactRowSink<'a> = dyn FnMut(
        crate::query::BranchId,
        PulledRow,
        &mut WorkBudget,
    ) -> Result<crate::query::RowConsumption, crate::query::ReadFailure>
    + 'a;

/// Keep reduced rows only after every declared reading is exhausted.
pub fn collect_exact_rows(
    budget: &mut WorkBudget,
    execute: impl FnOnce(&mut WorkBudget, &mut ExactRowSink<'_>) -> crate::query::ReadOutcome,
) -> ExactSetRows {
    use crate::query::{ReadStatus, RowConsumption};
    let mut rows = VecDeque::new();
    let mut memory = None;
    let outcome = execute(budget, &mut |_, row, budget| {
        if rows.len() == rows.capacity() {
            let grow = rows.capacity().max(1);
            let bytes = rows
                .capacity()
                .checked_add(grow)
                .and_then(|slots| slots.checked_mul(size_of::<PulledRow>()))
                .ok_or(QueryStop::Frontier)?;
            let reservation = budget.reserve(bytes)?;
            rows.reserve_exact(grow);
            memory = Some(reservation);
        }
        rows.push_back(row);
        Ok(RowConsumption::Continue)
    });
    if !matches!(outcome.status(), ReadStatus::ExhaustedExact(_)) {
        rows = VecDeque::new();
        memory = None;
    }
    ExactSetRows {
        outcome,
        rows,
        _memory: memory,
    }
}

impl ResidentRecallRead<'_> {
    pub fn execute_bound_set(
        &self,
        scope: QueryScope,
        bound: &crate::plan::recall::BoundRecall,
        coverage: crate::executor::RequiredCoverage,
        budget: &mut WorkBudget,
    ) -> ExactSetRows {
        collect_exact_rows(budget, |budget, consume| {
            self.execute_bound_recall(scope, bound, coverage, budget, consume)
        })
    }
}

/// The sets of one recall, in plan order, with the quote of each member.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecallSets {
    sets: Vec<RecalledSet>,
    quotes: HashMap<MemoryId, OccurrenceQuote>,
}

impl RecallSets {
    #[must_use]
    pub fn sets(&self) -> &[RecalledSet] {
        &self.sets
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }

    /// The quote of a memory telling a member; present for each member's
    /// first listed occurrence.
    #[must_use]
    pub fn quote(&self, memory: MemoryId) -> Option<&OccurrenceQuote> {
        self.quotes.get(&memory)
    }

    /// These sets followed by `other`'s, keeping the first quote of each
    /// memory.
    pub fn absorb(&mut self, other: Self) {
        self.sets.extend(other.sets);
        for (memory, quote) in other.quotes {
            self.quotes.entry(memory).or_insert(quote);
        }
    }
}

/// One bound entity's members as a recall's membership admitted them:
/// `members` lists at most the listing bound of the `total` distinct
/// members found; `truncated` when the read left the entity's claims partly
/// unread, so `total` is a lower bound.
#[derive(Clone, Debug, PartialEq)]
pub struct MemberListing {
    holder: EntityId,
    members: Vec<ListedMember>,
    total: u32,
    truncated: bool,
}

impl MemberListing {
    #[must_use]
    pub fn new(holder: EntityId, members: Vec<ListedMember>, total: u32, truncated: bool) -> Self {
        let listed = u32::try_from(members.len()).unwrap_or(u32::MAX);
        Self {
            holder,
            members,
            total: total.max(listed),
            truncated,
        }
    }

    #[must_use]
    pub const fn holder(&self) -> EntityId {
        self.holder
    }

    #[must_use]
    pub fn members(&self) -> &[ListedMember] {
        &self.members
    }

    #[must_use]
    pub const fn total(&self) -> u32 {
        self.total
    }

    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }
}

/// The sets of a recall's member listings, each member's first occurrence
/// quoted while the recall's deadline allows.
pub fn member_sets(
    read: &ResidentRecallRead<'_>,
    listings: Vec<MemberListing>,
) -> Result<RecallSets, RecallSetsError> {
    let mut sets: Vec<RecalledSet> = listings.into_iter().filter_map(membership_set).collect();
    if sets.is_empty() {
        return Ok(RecallSets::default());
    }
    for set in &mut sets {
        for member in &set.members {
            if open_entity(read.transaction(), &member.value)? {
                set.open_member = true;
                break;
            }
        }
    }
    let mut sources = AdmittedSources::open(read)?;
    let mut quotes = HashMap::new();
    for member in sets.iter().flat_map(|set| &set.members) {
        let Some(first) = member.occurrences.first() else {
            continue;
        };
        if quotes.contains_key(&first.memory) {
            continue;
        }
        if read.deadline().check().is_err() {
            break;
        }
        if let Some(text) = sources.admitted_text(first.memory)? {
            quotes.insert(first.memory, quote_of(&text, value_anchor(&member.value)));
        }
    }
    Ok(RecallSets { sets, quotes })
}

/// A listing as a set of its holder under one span: the relations its
/// members hold the holder by, read from the holder for object members and
/// towards it for subject members. `None` for a listing below the set shape.
fn membership_set(listing: MemberListing) -> Option<RecalledSet> {
    let MemberListing {
        holder,
        members,
        total,
        truncated,
    } = listing;
    let senses = |role: MemberRole| -> Vec<_> {
        members
            .iter()
            .filter(|member| member.role == role)
            .map(|member| member.predicate)
            .collect()
    };
    let mut readings = Vec::with_capacity(2);
    if let Ok(senses) = RelationSenses::new(&senses(MemberRole::Object)) {
        readings.push(SetReading::Relation(senses));
    }
    if let Ok(senses) = RelationSenses::new(&senses(MemberRole::Subject)) {
        readings.push(SetReading::RelationOf(senses));
    }
    let query = SetQuery::new(holder, vec![SetSpan::new(readings).ok()?]).ok()?;
    let set = RecalledSet {
        query,
        relaxed: Vec::new(),
        candidate_window: None,
        occurrences: vec![None],
        members,
        total,
        stopped: truncated,
        open_member: false,
    };
    (set.total >= SET_SHAPE_MEMBERS || set.occurrences() >= SET_SHAPE_MEMBERS as usize)
        .then_some(set)
}

/// What one holder has under its spans, as the reader may see it.
#[derive(Clone, Debug, PartialEq)]
pub struct RecalledSet {
    query: SetQuery,
    relaxed: Vec<usize>,
    candidate_window: Option<NonZeroUsize>,
    occurrences: Vec<Option<OccurrenceCounts>>,
    members: Vec<ListedMember>,
    total: u32,
    stopped: bool,
    open_member: bool,
}

impl RecalledSet {
    /// The candidate grant for the approximate suggestion after dropping conjuncts.
    pub fn candidate_window(&self) -> Option<NonZeroUsize> {
        self.candidate_window
    }

    #[must_use]
    pub const fn holder(&self) -> EntityId {
        self.query.holder()
    }

    /// Every span the cue bound for the holder, kept or relaxed.
    #[must_use]
    pub fn spans(&self) -> &[SetSpan] {
        self.query.spans()
    }

    /// The indexes of the spans the read dropped, ascending.
    #[must_use]
    pub fn relaxed(&self) -> &[usize] {
        &self.relaxed
    }

    /// The holder's occurrences under each span, in span order, each counted
    /// once however often it was told; `None` for holdings and facts, and
    /// for every span when the reader is refused, or could not be checked
    /// for, a memory the set cites.
    #[must_use]
    pub fn occurrence_counts(&self) -> &[Option<OccurrenceCounts>] {
        &self.occurrences
    }

    /// Every member the reader may see, each with at least one occurrence.
    #[must_use]
    pub fn members(&self) -> &[ListedMember] {
        &self.members
    }

    /// Members found less those the reader is refused: exact unless
    /// [`Self::stopped`], then a lower bound; never below the listed count.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.total
    }

    /// Whether the deadline stopped the read or the check of what the reader
    /// may see.
    #[must_use]
    pub const fn stopped(&self) -> bool {
        self.stopped
    }

    /// Whether a member is an open entity: found, its identity not yet known.
    /// It may be another member or one no claim has named yet, so the set's
    /// completeness is unknown.
    #[must_use]
    pub const fn has_open_member(&self) -> bool {
        self.open_member
    }

    fn occurrences(&self) -> usize {
        self.members
            .iter()
            .map(|member| member.occurrences.len())
            .sum()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RecallSetsError {
    #[error(transparent)]
    Set(#[from] SetsReadError),
    #[error("set holds predicate: {0}")]
    Holds(#[from] PredicateOpError),
    #[error(transparent)]
    Records(#[from] ResidentSpaceRecordsError),
    #[error(transparent)]
    Plan(#[from] RowPlanError),
    #[error(transparent)]
    Lower(#[from] RowLoweringError),
    #[error(transparent)]
    Fault(Rc<QueryFault>),
    #[error(transparent)]
    Stopped(#[from] QueryStop),
    #[error("member binding input is incomplete")]
    IncompleteBinding,
}

impl From<PullError> for RecallSetsError {
    fn from(error: PullError) -> Self {
        match error {
            PullError::Fault(fault) => Self::Fault(Rc::new(fault)),
            PullError::Stopped(stop) => Self::Stopped(stop),
        }
    }
}

pub fn recall_sets(
    read: &ResidentRecallRead<'_>,
    scope: QueryScope,
    work: &RankedRecallWork,
) -> Result<RecallSets, RecallSetsError> {
    let Some(aggregate) = work.aggregate() else {
        return Ok(RecallSets::default());
    };
    let mut sources = AdmittedSources::open(read)?;
    read_sets(
        SetScope {
            rtxn: read.transaction(),
            scope: read.scope(),
            query: scope,
            now_unix_nanos: read.read_at(),
        },
        aggregate,
        read.deadline(),
        &mut sources,
    )
}

pub fn admitted_quotes<'s>(
    read: &ResidentRecallRead<'_>,
    sources: impl IntoIterator<Item = (VersionedRow, Option<&'s str>)>,
    deadline: Instant,
) -> Result<HashMap<MemoryId, OccurrenceQuote>, RecallSetsError> {
    let text = read.source_text_reader()?;
    let mut quotes = HashMap::new();
    for (version, anchor) in sources {
        let memory = MemoryId::from_be_bytes(version.id);
        if quotes.contains_key(&memory) {
            continue;
        }
        if Instant::now() >= deadline {
            break;
        }
        let Some(row) = crate::query::source_at_version(
            read.scoped(),
            version,
            &mut read.cursor_budget(0, usize::MAX),
        )?
        else {
            continue;
        };
        let source = text
            .get_string_of_row(&row)
            .map_err(ResidentSpaceRecordsError::from)?;
        quotes.insert(
            memory,
            quote_of(source.as_deref().unwrap_or_default(), anchor),
        );
    }
    Ok(quotes)
}

#[derive(Clone, Copy)]
struct SetScope<'a> {
    rtxn: &'a ReadTransaction,
    scope: RowScope,
    query: QueryScope,
    now_unix_nanos: u64,
}

struct SetClaim {
    statement: Statement,
    stamp: RecordStamp,
    witness: MemoryId,
    witness_stamp: RecordStamp,
}

trait OccurrenceSources {
    fn historical(&self) -> Option<&ScopedRead<'_>> {
        None
    }

    fn claim(
        &self,
        id: StatementId,
        budget: &mut WorkBudget,
    ) -> Result<Option<SetClaim>, PullError>;

    fn said_at(
        &self,
        memory: MemoryId,
        budget: &mut WorkBudget,
    ) -> Result<Option<Option<u64>>, PullError>;

    fn admitted_text(&mut self, memory: MemoryId) -> Result<Option<String>, RecallSetsError>;
}

struct AdmittedSources<'r, 'a> {
    read: &'r ResidentRecallRead<'a>,
    text: TextReader<'a>,
}

impl<'r, 'a> AdmittedSources<'r, 'a> {
    fn open(read: &'r ResidentRecallRead<'a>) -> Result<Self, ResidentSpaceRecordsError> {
        Ok(Self {
            read,
            text: read.source_text_reader()?,
        })
    }
}

impl OccurrenceSources for AdmittedSources<'_, '_> {
    fn historical(&self) -> Option<&ScopedRead<'_>> {
        self.read.record_cutoff().map(|_| self.read.scoped())
    }

    fn claim(
        &self,
        id: StatementId,
        budget: &mut WorkBudget,
    ) -> Result<Option<SetClaim>, PullError> {
        let read = self.read.scoped();
        let mut grant = ReadGrant::new(budget)?;
        let CursorItem::Claim(claim) = read
            .recorded_claim(IndexKey::Claim(id), id, None, &mut grant)
            .map_err(read_error)?
        else {
            return Ok(None);
        };
        admitted_claim(read, &claim, &mut grant)
    }

    fn said_at(
        &self,
        memory: MemoryId,
        budget: &mut WorkBudget,
    ) -> Result<Option<Option<u64>>, PullError> {
        Ok(self
            .read
            .scoped()
            .source(memory, &mut ReadGrant::new(budget)?)
            .map_err(read_error)?
            .map(|row| {
                row.said_at_unix_nanos()
                    .and_then(|nanos| u64::try_from(nanos).ok())
            }))
    }

    fn admitted_text(&mut self, memory: MemoryId) -> Result<Option<String>, RecallSetsError> {
        let row = self
            .read
            .scoped()
            .source(memory, &mut self.read.cursor_budget(0, usize::MAX))
            .map_err(ResidentSpaceRecordsError::from)?;
        row.map(|row| {
            self.text
                .get_string_of_row(&row)
                .map(Option::unwrap_or_default)
                .map_err(ResidentSpaceRecordsError::from)
        })
        .transpose()
        .map_err(Into::into)
    }
}

fn admitted_claim(
    read: &ScopedRead<'_>,
    claim: &VisibleClaim,
    grant: &mut ReadGrant<'_>,
) -> Result<Option<SetClaim>, PullError> {
    let Some(&witness) = claim.evidence().sample().first() else {
        return Ok(None);
    };
    let Some(source) = read
        .visible_version(VersionRow::Memory(witness), grant)
        .map_err(read_error)?
    else {
        return Ok(None);
    };
    Ok(Some(SetClaim {
        statement: claim.statement().map_err(read_error)?,
        stamp: claim.id().recorded_from(),
        witness,
        witness_stamp: source.recorded_from(),
    }))
}

struct MemberSource<'a> {
    at: SetScope<'a>,
    query: &'a SetQuery,
    store: &'a SetPostings,
    sources: &'a dyn OccurrenceSources,
    checked: Vec<usize>,
    refused: Cell<bool>,
}

impl RowSource for MemberSource<'_> {
    fn scope(&self) -> QueryScope {
        self.at.query
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        let occurrence = request.source().occurrence();
        let span = &self.query.spans()[occurrence.0 as usize];
        let holder = self.query.holder();
        let mut keys: Vec<_> = span.readings().iter().flat_map(SetReading::keys).collect();
        let mut seen = std::collections::HashSet::new();
        keys.retain(|&key| seen.insert(key));
        if let Some(read) = self.sources.historical() {
            return self.historical_members(
                read,
                (holder, occurrence, request.contract()),
                keys,
                budget,
            );
        }
        let mut prefixes = Vec::with_capacity(keys.len());
        for key in keys {
            budget.charge(1)?;
            let rows = self.store.claims(holder, key).map_err(QueryFault::from)?;
            prefixes.push((key, rows, None, false));
        }
        let memory = budget.reserve(size_of_val(prefixes.as_slice()))?;
        let contract = request.contract();
        Ok(Box::new(move |budget: &mut WorkBudget| loop {
            let _keep = &memory;
            budget.charge(prefixes.len())?;
            for (_, rows, head, exhausted) in &mut prefixes {
                if head.is_none() && !*exhausted {
                    budget.charge(1)?;
                    *head = rows.next().transpose().map_err(QueryFault::from)?;
                    if head.is_some() {
                        budget.candidate()?;
                    }
                    *exhausted = head.is_none();
                }
            }
            let Some(index) = prefixes
                .iter()
                .enumerate()
                .filter_map(|(index, (_, _, head, _))| head.map(|head| (index, head)))
                .min_by_key(|&(_, head)| head)
                .map(|(index, _)| index)
            else {
                return Ok(RowStep::Exhausted);
            };
            let (key, _, head, _) = &mut prefixes[index];
            let (member, id) = head.take().expect("selected prefix has a head");
            if !self.check_classes(member, budget)? {
                continue;
            }
            let Some(claim) = self.sources.claim(id, budget)? else {
                self.refused.set(true);
                continue;
            };
            if !admitted_member(&claim.statement, self.at.now_unix_nanos)
                || claim_member(&claim.statement, holder, *key) != Some(member)
            {
                continue;
            }
            return self.project_row(contract, occurrence, member, claim, budget);
        }))
    }
}

impl MemberSource<'_> {
    fn historical_members<'a>(
        &'a self,
        read: &'a ScopedRead<'_>,
        (holder, occurrence, contract): (EntityId, RelationOccurrence, &'a RowContract),
        keys: Vec<SetKey>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        let mut bounds = Vec::with_capacity(keys.len());
        for key in keys {
            let (end, predicate) = match key {
                SetKey::Relation(predicate) => (ClaimEnd::Subject, Some(predicate)),
                SetKey::RelationOf(predicate) => (ClaimEnd::Object, Some(predicate)),
                SetKey::Class(_) => (ClaimEnd::Subject, None),
                _ => return Err(QueryFault::SourceContract.into()),
            };
            let cursor = read
                .cursor(
                    IndexKey::Endpoint {
                        end,
                        entity: holder,
                        predicate,
                    },
                    &mut ReadGrant::new(budget)?,
                )
                .map_err(read_error)?
                .recorded();
            bounds.push((key, cursor));
        }
        let memory = budget.reserve(size_of_val(bounds.as_slice()))?;
        let mut bounds = bounds.into_iter().peekable();
        Ok(Box::new(move |budget: &mut WorkBudget| loop {
            let _keep = &memory;
            let Some((key, cursor)) = bounds.peek_mut() else {
                return Ok(RowStep::Exhausted);
            };
            let mut grant = ReadGrant::new(budget)?;
            let claim = match cursor.next(&mut grant).map_err(read_error)? {
                CursorItem::Claim(claim) => claim,
                CursorItem::Refused(_) => continue,
                CursorItem::Exhausted => {
                    bounds.next();
                    continue;
                }
                CursorItem::Stopped(stop) => return Ok(RowStep::Stopped(stop)),
                CursorItem::Entity(_) => return Err(QueryFault::SourceContract.into()),
            };
            let Some(claim) = admitted_claim(read, &claim, &mut grant)? else {
                continue;
            };
            let Some(member) = claim_member(&claim.statement, holder, *key) else {
                continue;
            };
            if !admitted_member(&claim.statement, self.at.now_unix_nanos)
                || !self.check_classes(member, budget)?
            {
                continue;
            }
            if let SetKey::Class(class) = *key {
                let SetMember::Entity(entity) = member else {
                    continue;
                };
                budget.charge(1)?;
                if !self
                    .store
                    .classed(entity, class)
                    .map_err(QueryFault::from)?
                {
                    continue;
                }
            }
            return self.project_row(contract, occurrence, member, claim, budget);
        }))
    }

    fn project_row(
        &self,
        contract: &RowContract,
        occurrence: RelationOccurrence,
        member: SetMember,
        claim: SetClaim,
        budget: &mut WorkBudget,
    ) -> Result<RowStep, PullError> {
        let row = VersionedRow {
            scope: self.at.query,
            kind: IdentityType::Claim,
            id: claim.statement.id.to_bytes(),
            recorded_from: claim.stamp,
        };
        let source = VersionedRow {
            scope: self.at.query,
            kind: IdentityType::Memory,
            id: claim.witness.to_be_bytes(),
            recorded_from: claim.witness_stamp,
        };
        let mut projected = ProjectedRow::new(contract, budget)?;
        projected.bytes(&member_key(member).ok_or(QueryFault::SourceContract)?)?;
        projected.witness(
            Witness::reference(occurrence, row, source).map_err(QueryFault::from)?,
            budget,
        )?;
        Ok(RowStep::Row(projected.finish(RowIdentity::Stored(row))?))
    }

    fn check_classes(&self, member: SetMember, budget: &mut WorkBudget) -> Result<bool, PullError> {
        if self.checked.is_empty() {
            return Ok(true);
        }
        let SetMember::Entity(entity) = member else {
            return Ok(false);
        };
        for &index in &self.checked {
            let mut matched = false;
            for reading in self.query.spans()[index].readings() {
                let SetReading::Class(class) = reading else {
                    continue;
                };
                budget.charge(1)?;
                if self
                    .store
                    .classed(entity, *class)
                    .map_err(QueryFault::from)?
                {
                    matched = true;
                    break;
                }
            }
            if !matched {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn member_key(member: SetMember) -> Option<[u8; 17]> {
    let (tag, id) = match member {
        SetMember::Entity(id) => (0, id.to_bytes()),
        SetMember::Value(id) => (1, id.to_bytes()),
        _ => return None,
    };
    let mut key = [tag; 17];
    key[1..].copy_from_slice(&id);
    Some(key)
}

fn claim_member(statement: &Statement, holder: EntityId, key: SetKey) -> Option<SetMember> {
    match key {
        SetKey::RelationOf(predicate)
            if statement.predicate == predicate && statement.object.as_entity() == Some(holder) =>
        {
            statement.subject.as_entity().map(SetMember::Entity)
        }
        SetKey::Relation(predicate) if statement.predicate != predicate => None,
        _ if statement.subject.as_entity() == Some(holder) => {
            Some(SetMember::of_object(&statement.object))
        }
        _ => None,
    }
}

fn admitted_member(statement: &Statement, now: u64) -> bool {
    !statement.polarity.is_denied()
        && statement.modality.is_asserted()
        && MemberCurrency::of(statement, now).is_some()
}

fn member_grant(deadline: &QueryDeadline) -> Result<WorkBudget, QueryStop> {
    let grant = EXACT_RECALL_BUDGET.ceiling();
    WorkBudget::new(
        grant.rows() as usize,
        grant.candidates() as usize,
        grant.bytes() as usize,
        deadline.clone(),
    )
}

enum Members {
    Count(u64),
    Rows(Vec<PulledRow>, bool, FrontierReservation),
}

struct MemberRead<'a> {
    at: SetScope<'a>,
    query: &'a SetQuery,
    store: &'a SetPostings,
    sources: &'a dyn OccurrenceSources,
    refused: Cell<bool>,
}

impl MemberRead<'_> {
    fn execute(
        &self,
        spans: &[usize],
        count: bool,
        budget: &mut WorkBudget,
    ) -> Result<Members, RecallSetsError> {
        let (mut checked, mut ranged): (Vec<_>, Vec<_>) = spans
            .iter()
            .copied()
            .partition(|&index| self.query.spans()[index].classes_only());
        if ranged.is_empty() {
            ranged.push(checked.remove(0));
        }
        let plan = bind_members(
            self.at.query,
            &ranged,
            self.sources.historical().is_none(),
            count,
        )?;
        let source = MemberSource {
            at: self.at,
            query: self.query,
            store: self.store,
            sources: self.sources,
            checked,
            refused: Cell::new(false),
        };
        let mut reservation = budget.reserve(0)?;
        let mut result = Vec::new();
        let mut total = None;
        let execution = present_row_plan(&plan, EXACT_RECALL_BUDGET, &source, budget, |row, _| {
            if count {
                let Some(Scalar::Unsigned(value)) = row.row().value(MEMBER_TOTAL) else {
                    return Err(QueryFault::SourceContract.into());
                };
                total = Some(*value);
            } else {
                if result.len() == result.capacity() {
                    let grow = result.capacity().max(1);
                    reservation.grow(grow * size_of::<PulledRow>())?;
                    result.reserve_exact(grow);
                }
                result.push(row);
            }
            Ok(RowConsumption::Continue)
        });
        self.refused.set(self.refused.get() || source.refused.get());
        let stopped = match execution {
            Ok(()) => !budget.incomplete().is_empty(),
            Err(ReadFailure::Stopped(stop)) if count => return Err(stop.into()),
            Err(ReadFailure::Stopped(_)) => true,
            Err(ReadFailure::Faulted(fault)) => return Err(RecallSetsError::Fault(fault)),
            Err(_) => return Err(RecallSetsError::IncompleteBinding),
        };
        if count {
            if stopped {
                return Err(RecallSetsError::IncompleteBinding);
            }
            total.map(Members::Count).ok_or(QueryStop::Work.into())
        } else {
            Ok(Members::Rows(result, stopped, reservation))
        }
    }

    fn retained_spans(&self, budget: &mut WorkBudget) -> Result<Vec<usize>, RecallSetsError> {
        let all: Vec<usize> = (0..self.query.spans().len()).collect();
        if all.len() == 1 {
            return Ok(all);
        }
        for len in (1..=all.len()).rev() {
            let mut best = None;
            let mut subset: Vec<_> = (0..len).collect();
            loop {
                if !keeps_narrower(self.query.spans(), &subset) {
                    if !next_subset(&mut subset, all.len()) {
                        break;
                    }
                    continue;
                }
                let Members::Count(count) = self.execute(&subset, true, budget)? else {
                    unreachable!("count plan produces a scalar");
                };
                if count != 0 && best.as_ref().is_none_or(|(least, _)| count < *least) {
                    best = Some((count, subset.clone()));
                }
                if !next_subset(&mut subset, all.len()) {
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

/// Whether `kept` drops no relation span narrower than one it keeps: a
/// relaxed read gives up the broadest keys first, so a span whose words name
/// many relations never displaces one whose words name few. Spans with no
/// recorded breadth are kept or dropped freely.
fn keeps_narrower(spans: &[SetSpan], kept: &[usize]) -> bool {
    let widest_kept = kept
        .iter()
        .filter_map(|&index| spans[index].breadth())
        .max();
    let narrowest_dropped = (0..spans.len())
        .filter(|index| !kept.contains(index))
        .filter_map(|index| spans[index].breadth())
        .min();
    match (widest_kept, narrowest_dropped) {
        (Some(kept), Some(dropped)) => kept <= dropped,
        _ => true,
    }
}

fn member_binding(query: &SetQuery, spans: &[usize]) -> usize {
    spans
        .iter()
        .copied()
        .find(|&index| !query.spans()[index].classes_only())
        .unwrap_or(spans[0])
}

fn next_subset(subset: &mut [usize], len: usize) -> bool {
    for index in (0..subset.len()).rev() {
        if subset[index] < len - subset.len() + index {
            subset[index] += 1;
            for following in index + 1..subset.len() {
                subset[following] = subset[following - 1] + 1;
            }
            return true;
        }
    }
    false
}

fn read_sets(
    at: SetScope<'_>,
    aggregate: &AggregateOperator,
    deadline: &QueryDeadline,
    sources: &mut dyn OccurrenceSources,
) -> Result<RecallSets, RecallSetsError> {
    let holds = HoldsPredicate::resolve(at.rtxn)?;
    let store = SetPostings::open(at.rtxn, at.scope)?;
    let mut budget = member_grant(deadline)?;
    let mut sets = Vec::new();
    let mut response_memory = budget.reserve(0)?;
    for planned in aggregate.reads() {
        let query = with_holds(planned, holds);
        let reader = MemberRead {
            at,
            query: &query,
            store: &store,
            sources,
            refused: Cell::new(false),
        };
        let candidate_window = NonZeroUsize::new(budget.remaining_rows());
        let kept = match reader.retained_spans(&mut budget) {
            Ok(kept) => kept,
            Err(
                RecallSetsError::Stopped(_)
                | RecallSetsError::IncompleteBinding
                | RecallSetsError::Lower(RowLoweringError::Deadline),
            ) => break,
            Err(error) => return Err(error),
        };
        let (rows, stopped, _memory) = match reader.execute(&kept, false, &mut budget) {
            Ok(Members::Rows(rows, stopped, memory)) => (rows, stopped, memory),
            Ok(Members::Count(_)) => unreachable!("member plan produces rows"),
            Err(
                RecallSetsError::Stopped(_) | RecallSetsError::Lower(RowLoweringError::Deadline),
            ) => break,
            Err(error) => return Err(error),
        };
        let total = u32::try_from(rows.len()).unwrap_or(u32::MAX);
        if total == 0 {
            continue;
        }
        let binding = member_binding(&query, &kept);
        let mut members = Vec::new();
        let mut refused = reader.refused.get();
        let mut open_member = false;
        for row in rows {
            match project_member(&reader, row, binding, &mut budget, &mut response_memory) {
                Ok(projection) => {
                    refused |= projection.withheld || projection.proof_incomplete;
                    open_member |= projection.open;
                    if let Some(member) = projection.member {
                        members.push(member);
                    }
                }
                Err(PullError::Stopped(_)) => {
                    refused = true;
                    break;
                }
                Err(error) => return Err(error.into()),
            }
        }
        let occurrences = if refused || stopped || sources.historical().is_some() {
            vec![None; query.spans().len()]
        } else {
            query
                .spans()
                .iter()
                .map(|span| span_counts(&store, &query, span, &mut budget))
                .collect::<Result<Vec<_>, _>>()
                .or_else(|error| match error {
                    PullError::Stopped(_) => Ok(vec![None; query.spans().len()]),
                    error => Err(error),
                })?
        };
        let set = RecalledSet {
            total,
            stopped,
            open_member,
            members,
            occurrences,
            candidate_window: candidate_window.filter(|_| kept.len() < query.spans().len()),
            relaxed: (0..query.spans().len())
                .filter(|index| !kept.contains(index))
                .collect(),
            query,
        };
        if set.total >= SET_SHAPE_MEMBERS || set.occurrences() >= SET_SHAPE_MEMBERS as usize {
            sets.push(set);
        }
    }
    mark_shared_pairs(&mut sets);
    let mut quotes = HashMap::new();
    for member in sets.iter().flat_map(|set| &set.members) {
        let Some(first) = member.occurrences.first() else {
            continue;
        };
        if quotes.contains_key(&first.memory) || deadline.check().is_err() {
            continue;
        }
        if let Some(text) = sources.admitted_text(first.memory)? {
            let quote = quote_of(&text, value_anchor(&member.value));
            if response_memory
                .grow(size_of::<OccurrenceQuote>() + MAX_OCCURRENCE_QUOTE_BYTES)
                .is_err()
            {
                break;
            }
            quotes.insert(first.memory, quote);
        }
    }
    Ok(RecallSets { sets, quotes })
}

fn span_counts(
    store: &SetPostings,
    query: &SetQuery,
    span: &SetSpan,
    budget: &mut WorkBudget,
) -> Result<Option<OccurrenceCounts>, PullError> {
    let mut counts = OccurrenceCounts::default();
    let mut keys = Vec::new();
    for key in span.readings().iter().flat_map(SetReading::occurrence_keys) {
        if keys.contains(&key) {
            continue;
        }
        keys.push(key);
        budget.charge(1)?;
        let mut rows = store
            .members(query.holder(), key)
            .map_err(QueryFault::from)?;
        loop {
            budget.charge(1)?;
            let Some(row) = rows
                .peek()
                .map_err(SetsReadError::from)
                .map_err(QueryFault::from)?
            else {
                break;
            };
            budget.candidate()?;
            let tally = match row.member {
                SetMember::Event(_) => &mut counts.occurrences,
                SetMember::OpenEnded(_) => &mut counts.open_ended,
                SetMember::PossiblyRestated(_) => &mut counts.possibly_restated,
                _ => return Err(QueryFault::SourceContract.into()),
            };
            *tally = tally.saturating_add(1);
            rows.advance();
        }
    }
    Ok((!counts.is_empty()).then_some(counts))
}

struct MemberProjection {
    member: Option<ListedMember>,
    withheld: bool,
    proof_incomplete: bool,
    /// The member is an open entity.
    open: bool,
}

fn project_member(
    reader: &MemberRead<'_>,
    row: PulledRow,
    binding: usize,
    budget: &mut WorkBudget,
    retained: &mut FrontierReservation,
) -> Result<MemberProjection, PullError> {
    let Some(Scalar::Bytes(key)) = row.row().value(member_field(binding)) else {
        return Err(QueryFault::SourceContract.into());
    };
    let mut claims = Vec::new();
    let mut scratch = budget.reserve(0)?;
    let mut scratch_exhausted = false;
    let omitted = row.visit_witnesses(budget, |witness| {
        let id = StatementId::from_bytes(witness.row().id);
        if !claims.contains(&id) {
            if scratch.grow(size_of::<StatementId>()).is_ok() {
                claims.push(id);
            } else {
                scratch_exhausted = true;
            }
        }
    });
    let mut listed: Option<ListedMember> = None;
    let mut occurrences = BTreeMap::<MemoryId, Occurrence>::new();
    let mut withheld = false;
    for id in claims {
        let Some(claim) = reader.sources.claim(id, budget)? else {
            withheld = true;
            continue;
        };
        let statement = claim.statement;
        let Some(currency) = MemberCurrency::of(&statement, reader.at.now_unix_nanos) else {
            continue;
        };
        let (role, value) = if statement.subject.as_entity() == Some(reader.query.holder())
            && member_key(SetMember::of_object(&statement.object))
                .is_some_and(|member| member.as_slice() == key.as_ref())
        {
            (MemberRole::Object, statement.object.clone())
        } else {
            let Some(entity) = statement.subject.as_entity() else {
                continue;
            };
            (MemberRole::Subject, StatementObject::Entity(entity))
        };
        let event_at_unix_nanos = dated_at(&statement);
        let overflow;
        let evidence = match &statement.evidence {
            EvidenceRef::Inline(evidence) => evidence.as_slice(),
            EvidenceRef::Overflow(id) => {
                budget.charge(1)?;
                overflow = brain_metadata::statement::evidence_overflow_load(
                    reader.at.rtxn,
                    reader.at.scope,
                    *id,
                )
                .map_err(SetsReadError::from)
                .map_err(QueryFault::from)?
                .unwrap_or_default();
                &overflow
            }
        };
        let mut citations = Vec::new();
        for entry in evidence {
            let said_at = reader.sources.said_at(entry.memory_id, budget)?;
            let Some(said_at) = said_at else {
                withheld = true;
                continue;
            };
            scratch.grow(size_of::<(u64, DatedCitation)>())?;
            citations.push((
                entry.timestamp_unix_nanos,
                DatedCitation {
                    memory: entry.memory_id,
                    at_unix_nanos: said_at,
                },
            ));
        }
        citations.sort_unstable_by_key(|&(recorded, source)| (recorded, source.memory));
        let mut citations: Vec<_> = citations.into_iter().map(|(_, source)| source).collect();
        let mut stopped = None;
        occurrences_of(&mut citations, event_at_unix_nanos, &mut |told| {
            if stopped.is_some() {
                return;
            }
            if let Some(existing) = occurrences.get_mut(&told.memory) {
                if let Some(at) = told.at_unix_nanos {
                    existing.at_unix_nanos =
                        Some(existing.at_unix_nanos.map_or(at, |current| current.min(at)));
                }
                existing.citations = existing.citations.max(told.citations);
            } else if let Err(stop) = retained.grow(size_of::<Occurrence>()) {
                stopped = Some(stop);
            } else {
                occurrences.insert(told.memory, told);
            }
        });
        if let Some(stop) = stopped {
            return Err(stop.into());
        }
        if citations.is_empty() {
            continue;
        }
        retained.grow(size_of::<StatementId>())?;
        if let Some(member) = &mut listed {
            if currency.rank() <= member.currency.rank() {
                member.claims.push(id);
                continue;
            }
        } else {
            retained.grow(size_of::<ListedMember>())?;
        }
        retained.grow(brain_metadata::tables::statement::encode_object(&value).len())?;
        let mut ordered = listed.take().map_or_else(Vec::new, |member| member.claims);
        ordered.insert(0, id);
        listed = Some(ListedMember {
            statement: id,
            claims: ordered,
            predicate: statement.predicate,
            value,
            role,
            kind: statement.kind,
            modality: statement.modality,
            currency,
            event_at_unix_nanos,
            occurrences: Vec::new(),
            shared: false,
        });
    }
    if let Some(member) = &mut listed {
        member.occurrences = occurrences.into_values().collect();
        member.occurrences.sort_unstable_by_key(|item| {
            (
                item.at_unix_nanos.is_none(),
                item.at_unix_nanos,
                item.memory,
            )
        });
    }
    let open = match listed.as_ref() {
        Some(member) => {
            budget.charge(1)?;
            open_entity(reader.at.rtxn, &member.value).map_err(QueryFault::from)?
        }
        None => false,
    };
    Ok(MemberProjection {
        member: listed,
        withheld,
        proof_incomplete: omitted || scratch_exhausted,
        open,
    })
}

/// Whether `value` is an entity whose identity is not known: open, or a row
/// the reader cannot read.
fn open_entity(rtxn: &ReadTransaction, value: &StatementObject) -> Result<bool, SetsReadError> {
    use redb::ReadableTable as _;
    let StatementObject::Entity(entity) = value else {
        return Ok(false);
    };
    let entities = rtxn.open_table(brain_metadata::tables::entity::ENTITIES_TABLE)?;
    let row = entities.get(&entity.to_bytes())?.map(|row| row.value());
    Ok(
        brain_metadata::EntityStanding::of_row(row.as_ref())
            == brain_metadata::EntityStanding::Open,
    )
}

fn with_holds(planned: &SetQuery, holds: Option<HoldsPredicate>) -> SetQuery {
    let Some(holds) = holds else {
        return planned.clone();
    };
    let spans = planned
        .spans()
        .iter()
        .map(|span| {
            let readings = span
                .readings()
                .iter()
                .map(|reading| match reading {
                    SetReading::Relation(senses) if senses.senses() == [holds.id()] => {
                        SetReading::Holds(holds)
                    }
                    other => other.clone(),
                })
                .collect();
            SetSpan::new(readings).unwrap_or_else(|_| span.clone())
        })
        .collect();
    SetQuery::new(planned.holder(), spans).unwrap_or_else(|_| planned.clone())
}

fn mark_shared_pairs(sets: &mut [RecalledSet]) {
    for split in 1..sets.len() {
        let (earlier, later) = sets.split_at_mut(split);
        let current = &mut later[0];
        for other in earlier {
            if other.holder() == current.holder() || !same_names(other.spans(), current.spans()) {
                continue;
            }
            let mut positions = HashMap::new();
            for (index, member) in other.members.iter().enumerate() {
                if let Some(id) = member.value.as_entity() {
                    positions.insert((id, member.role == MemberRole::Subject), index);
                }
            }
            for member in &mut current.members {
                if let Some(&index) = member
                    .value
                    .as_entity()
                    .and_then(|id| positions.get(&(id, member.role == MemberRole::Subject)))
                {
                    member.shared = true;
                    other.members[index].shared = true;
                }
            }
        }
    }
}

/// The text a member's value is spelled with in its memory, when it is a
/// literal.
fn value_anchor(value: &StatementObject) -> Option<&str> {
    match value {
        StatementObject::Value(StatementValue::Text(text)) => {
            Some(text.trim()).filter(|text| !text.is_empty())
        }
        _ => None,
    }
}

/// At most [`MAX_OCCURRENCE_QUOTE_BYTES`] of `text`, cut on character
/// boundaries: from the start of the sentence that spells `anchor` when the
/// anchor ends within the quote from there, else ending just past the anchor,
/// else from the start of the text.
fn quote_of(text: &str, anchor: Option<&str>) -> OccurrenceQuote {
    let start = anchor
        .and_then(|anchor| {
            let at = text
                .to_ascii_lowercase()
                .find(&anchor.to_ascii_lowercase())?;
            Some((at, at + anchor.len()))
        })
        .map_or(0, |(at, end)| {
            let sentence = text[..at]
                .rfind(['.', '!', '?', '\n'])
                .map_or(0, |stop| stop + 1);
            if end - sentence <= MAX_OCCURRENCE_QUOTE_BYTES {
                sentence
            } else {
                text.ceil_char_boundary(
                    end.saturating_sub(MAX_OCCURRENCE_QUOTE_BYTES).max(sentence),
                )
                .min(at)
            }
        });
    OccurrenceQuote::clipped(text[start..].trim_start())
}

#[cfg(test)]
#[path = "resident_exact_recall_sets_tests.rs"]
mod tests;
