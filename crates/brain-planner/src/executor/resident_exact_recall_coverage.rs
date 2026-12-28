use std::collections::{HashMap, HashSet};

use brain_core::nodes::{assertion_derivation::AssertionId, statement::EvidenceSpan};
use brain_core::nodes::{AssertionTimeBound, AssertionTimeBounds, EpisodeId, EventId};
use brain_core::time::TimePrecision;
use brain_core::SessionId;
use brain_metadata::{
    event_postings, EventLookup, EventPostingStart, EventProjection, SpaceAssertionTable,
};
use brain_protocol::ops::memory::{
    RecallTraceCoverageDecision, RecallTraceCoverageRow, RecallTraceHydration,
    RecallTraceHydrationOutcome, TraceEvidenceId, TraceSection, TRACE_MAX_ROW_WITNESSES,
};

use crate::executor::{RecallTraceSink, RecallTraceStage, TraceRow};
use crate::recall_limits::{MAX_RECALL_RESULTS, STATEMENT_EVIDENCE_LOOKUPS};

use super::gate::{EvidenceView, VoteRefusal};
use super::restatement::{Restatements, Utterance};
use super::*;

const FACTS_PER_HIT: usize = 4;
const EVENT_VISITS_PER_FACT: usize = 8;

type WindowKey = (
    RowScope,
    SessionId,
    Option<SubjectId>,
    [Option<MemoryId>; 3],
);
type HydrationOutcome = RecallTraceHydrationOutcome;
type CoverageDecision = RecallTraceCoverageDecision;

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum EvidenceKey {
    Memory(MemoryId),
    Fact(StatementId),
    Event(EventId),
    Episode(EpisodeId),
}

impl From<EvidenceKey> for TraceEvidenceId {
    fn from(key: EvidenceKey) -> Self {
        match key {
            EvidenceKey::Memory(id) => Self::Memory(id.raw()),
            EvidenceKey::Fact(id) => Self::Fact(id.to_bytes()),
            EvidenceKey::Event(id) => Self::Event(id.to_bytes()),
            EvidenceKey::Episode(id) => Self::Episode(id.to_bytes()),
        }
    }
}

struct ProjectedFact {
    id: StatementId,
    rendered: MatchedStatement,
    time: Option<AssertionTimeBounds>,
    events: FactEvents,
}

#[derive(Default)]
struct FactEvents {
    keys: Vec<(EventId, Option<EpisodeId>)>,
    time: AssertionTimes,
}

#[derive(Clone, Default)]
enum AssertionTimes {
    #[default]
    Missing,
    Agreed(Box<AgreedTime>),
    Conflicting,
}

/// A verified assertion and the event time it proves; two assertions agree
/// when their `time` is equal.
#[derive(Clone)]
struct AgreedTime {
    assertion: PromotedAssertion,
    time: (AssertionTimeBounds, TimePrecision, bool),
}

impl AssertionTimes {
    fn verified(assertion: PromotedAssertion) -> RecallResult<Self> {
        Ok(assertion
            .time()
            .event_time()
            .map_err(records_error)?
            .map_or(Self::Missing, |time| {
                Self::Agreed(Box::new(AgreedTime {
                    assertion,
                    time: (time.bounds, time.precision, time.approximate),
                }))
            }))
    }

    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Missing, time) | (time, Self::Missing) => time,
            (Self::Agreed(left), Self::Agreed(right)) if left.time == right.time => {
                let (l, r) = (left.assertion, right.assertion);
                if (l.id(), l.time().as_bytes()) <= (r.id(), r.time().as_bytes()) {
                    Self::Agreed(left)
                } else {
                    Self::Agreed(right)
                }
            }
            _ => Self::Conflicting,
        }
    }

    fn agreed(self) -> Option<PromotedAssertion> {
        match self {
            Self::Agreed(agreed) => Some(agreed.assertion),
            Self::Missing | Self::Conflicting => None,
        }
    }
}

struct CoveragePayload {
    text: String,
    speaker: Option<String>,
    said_at: Option<CreatedAt>,
}

impl ProjectedFact {
    fn bytes(&self) -> u64 {
        (self.rendered.text.len() + self.rendered.subject.len()) as u64
    }

    fn keys(&self) -> impl Iterator<Item = EvidenceKey> + '_ {
        std::iter::once(EvidenceKey::Fact(self.id)).chain(self.events.keys.iter().flat_map(
            |&(event, episode)| {
                std::iter::once(EvidenceKey::Event(event)).chain(episode.map(EvidenceKey::Episode))
            },
        ))
    }
}

/// The resolver reads the same pinned view as ranking. It retains the response
/// payloads and their eligible evidence through the final hit cut.
pub struct CoverageRead<'a, 'snapshot> {
    space: &'a ResidentSpaceUse,
    read: RecallRead<'snapshot>,
    inputs: &'a ExactRecallInputs<'a>,
    evidence: EvidenceView<'a, 'snapshot>,
    accepts: &'a dyn Fn(&MemoryMetadata) -> bool,
    weigher: &'a RecallWeigher<'a>,
    statements: &'a HashMap<MemoryId, Vec<StatementId>>,
    projector: Option<StatementProjection<'snapshot>>,
    expansion_bytes: u64,
    fact_probes: usize,
    event_probes: usize,
    restatements: Restatements,
}

impl<'a, 'snapshot> CoverageRead<'a, 'snapshot> {
    pub fn new(
        space: &'a ResidentSpaceUse,
        read: RecallRead<'snapshot>,
        inputs: &'a ExactRecallInputs<'a>,
        accepts: &'a dyn Fn(&MemoryMetadata) -> bool,
        weigher: &'a RecallWeigher<'a>,
        statements: &'a HashMap<MemoryId, Vec<StatementId>>,
    ) -> Self {
        Self {
            space,
            read,
            inputs,
            evidence: EvidenceView::new(space, read, accepts),
            accepts,
            weigher,
            statements,
            projector: None,
            expansion_bytes: TEXT_BYTES,
            fact_probes: STATEMENT_EVIDENCE_LOOKUPS,
            event_probes: STATEMENT_EVIDENCE_LOOKUPS,
            restatements: Restatements::new(inputs.record_as_of.unwrap_or(
                match inputs.read_at_unix_nanos {
                    0 => u64::MAX,
                    at => at,
                },
            )),
        }
    }

    /// The row of the ranked memory `id` as this read may show it: a pending
    /// row the read sees and accepts, else the committed row the ranking
    /// gate admits. `None` when the read may not show it.
    fn visible_row(&mut self, id: MemoryId) -> RecallResult<Option<MemoryMetadata>> {
        let pending = self
            .inputs
            .overlay
            .as_ref()
            .filter(|overlay| !overlay.is_tombstoned(id))
            .and_then(|overlay| overlay.pending(id))
            .map(|(row, _)| row.clone());
        Ok(match pending {
            Some(row) if self.read.pending(&row)? && (self.accepts)(&row) => Some(row),
            Some(_) => None,
            None => self.evidence.ranked_source(id)?.ok(),
        })
    }

    /// The row and text of the admitted memory `id` as the recall's
    /// question-level judgements read it, whether or not the page holds it:
    /// the text a page hit of it carries (empty when the recall returns no
    /// text), charged to this read's own text allowance, never to a page's.
    /// `None` when the read may not show it, or when its text no longer fits
    /// the allowance, in which case its payload is never opened.
    pub fn judged<K, F>(
        &mut self,
        id: MemoryId,
        keys: &mut RecallKeys<'_, K, F>,
    ) -> RecallResult<Option<(MemoryMetadata, String)>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        self.read.context.check()?;
        let Some(row) = self.visible_row(id)? else {
            return Ok(None);
        };
        if !self.inputs.include_text {
            return Ok(Some((row, String::new())));
        }
        let pending = self
            .inputs
            .overlay
            .as_ref()
            .and_then(|overlay| overlay.pending(id))
            .map(|(_, text)| text.to_owned());
        let size = pending
            .as_ref()
            .map_or(u64::from(row.text_size), |text| text.len() as u64);
        let Some(left) = self.expansion_bytes.checked_sub(size) else {
            return Ok(None);
        };
        self.expansion_bytes = left;
        let text = match pending {
            Some(text) => text,
            None => {
                let keys = keys.for_subject(self.read.context, row.subject())?;
                self.space
                    .read_text(self.read.snapshot.txn, &row, keys)?
                    .unwrap_or_default()
            }
        };
        Ok(Some((row, text)))
    }

    /// Whether `candidate` restates a hit already on the page.
    fn restates(&mut self, candidate: &Candidate, page: &[Utterance]) -> RecallResult<bool> {
        self.restatements.restates(
            self.read.snapshot.txn,
            self.inputs.overlay.as_ref(),
            &candidate.utterance(),
            page,
        )
    }

    /// Read a row's text and creator, charging the expansion budget for the
    /// `returned` text bytes the caller places in the answer.
    fn payload<K, F>(
        &mut self,
        row: &MemoryMetadata,
        returned: u64,
        keys: &mut RecallKeys<'_, K, F>,
        source_time_filter: Option<&SourceTimeFilter<'_>>,
    ) -> RecallResult<Result<CoveragePayload, HydrationOutcome>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let pending = self
            .inputs
            .overlay
            .as_ref()
            .and_then(|overlay| overlay.pending(row.memory_id()));
        if self.inputs.include_text {
            let Some(left) = self.expansion_bytes.checked_sub(returned) else {
                return Ok(Err(HydrationOutcome::TrimmedForBudget));
            };
            self.expansion_bytes = left;
        }
        if let Some((_, text)) = pending {
            let speaker = self
                .inputs
                .overlay
                .as_ref()
                .and_then(|overlay| overlay.pending_speaker(row.memory_id()));
            return Ok(Ok(CoveragePayload {
                text: if self.inputs.include_text {
                    text.to_owned()
                } else {
                    String::new()
                },
                speaker,
                said_at: None,
            }));
        }
        let keys = keys.for_subject(self.read.context, row.subject())?;
        let text = if self.inputs.include_text || !row.sealed_source_context().is_empty() {
            self.space
                .read_text(self.read.snapshot.txn, row, keys)?
                .unwrap_or_default()
        } else {
            String::new()
        };
        let source = row
            .open_source_context(Some(keys), &text)
            .map_err(ResidentSpaceRecordsError::from)?;
        // An undated turn can supply context for a matched, dated anchor.
        if source_time_filter
            .zip(source.as_ref().and_then(SourceContext::created_at))
            .is_some_and(|(filter, created_at)| !filter(Some(created_at)))
        {
            return Ok(Err(HydrationOutcome::NotVisible));
        }
        let speaker = source
            .as_ref()
            .and_then(SourceContext::creator)
            .map(|creator| creator.name().to_owned());
        let said_at = source.as_ref().and_then(SourceContext::created_at).cloned();
        let text = if self.inputs.include_text {
            text
        } else {
            String::new()
        };
        Ok(Ok(CoveragePayload {
            text,
            speaker,
            said_at,
        }))
    }

    fn resolve<K, F>(
        &mut self,
        ranking: FusedItem,
        byte_ceiling: u64,
        keys: &mut RecallKeys<'_, K, F>,
        mut trace: Option<&mut RecallTraceSink>,
    ) -> RecallResult<Option<Candidate>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        self.read.context.check()?;
        let id = memory_id_for_hydration(ranking.id)?;
        let Some(row) = self.visible_row(id)? else {
            note_hidden_anchor(trace);
            return Ok(None);
        };

        let anchor_bytes = if self.inputs.include_text {
            u64::from(row.text_size)
        } else {
            0
        };
        if anchor_bytes > byte_ceiling {
            trimmed_anchor(trace, id);
            return Ok(None);
        }
        let Ok(CoveragePayload {
            text,
            speaker,
            said_at,
        }) = self.payload(&row, u64::from(row.text_size), keys, None)?
        else {
            trimmed_anchor(trace, id);
            return Ok(None);
        };
        let anchor_len = text.floor_char_boundary(text.len().min(MAX_EXCHANGE_TEXT_BYTES));
        let mut exchange_bytes = MAX_EXCHANGE_TEXT_BYTES - anchor_len;
        let mut neighbours = [None, None];
        let mut context_only = [false; 2];
        if let Some(exchange) = row.exchange() {
            let linked = exchange.neighbours();
            let mut outcomes = [None, None];
            let window = exchange.resolve_window(&row, |memory| -> RecallResult<_> {
                let index = usize::from(linked[0] != Some(memory));
                tracing::trace!(
                    target: "brain_planner::exchange_lookup",
                    anchor_slot = id.slot(),
                    "read exchange neighbour"
                );
                match self.evidence.source(memory)? {
                    Ok(neighbour) => Ok(Some(neighbour)),
                    Err(refusal) => {
                        outcomes[index] = Some(hydration_refusal(refusal));
                        Ok(None)
                    }
                }
            })?;
            let resolved = window.map_or([None, None], |window| {
                let (before, _, after) = window.into_ordered();
                [before, after]
            });
            for (index, neighbour) in resolved.into_iter().enumerate() {
                let Some(neighbour) = neighbour else {
                    if linked[index].is_some() {
                        note_hydration(
                            trace.as_deref_mut(),
                            id,
                            outcomes[index].unwrap_or(HydrationOutcome::NotVisible),
                            0,
                        );
                    }
                    continue;
                };
                if self.inputs.salience_floor > 0.0
                    && self.weigher.weigh(&neighbour, false)?.is_none()
                {
                    note_hydration(trace.as_deref_mut(), id, HydrationOutcome::NotVisible, 0);
                    continue;
                }
                let returned = u64::from(neighbour.text_size).min(exchange_bytes as u64);
                let CoveragePayload {
                    text: body,
                    speaker: name,
                    ..
                } = match self.payload(
                    &neighbour,
                    returned,
                    keys,
                    self.inputs.source_time_filter,
                )? {
                    Ok(payload) => payload,
                    Err(outcome) => {
                        note_hydration(trace.as_deref_mut(), id, outcome, 0);
                        continue;
                    }
                };
                let member = exchange_member(&neighbour, &body, name, false, &mut exchange_bytes);
                if member.text.len() < body.len() {
                    note_hydration(
                        trace.as_deref_mut(),
                        id,
                        HydrationOutcome::TrimmedForBudget,
                        0,
                    );
                }
                context_only[index] = member.text.len() < body.len();
                neighbours[index] = Some(member);
            }
        }
        let facts = self.project_facts(&row, &text, keys, trace)?;
        Ok(Some(Candidate {
            ranking,
            row,
            text,
            speaker,
            said_at,
            anchor_len,
            neighbours,
            context_only,
            facts,
        }))
    }

    fn project_facts<K, F>(
        &mut self,
        row: &MemoryMetadata,
        text: &str,
        keys: &mut RecallKeys<'_, K, F>,
        mut trace: Option<&mut RecallTraceSink>,
    ) -> RecallResult<Vec<ProjectedFact>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let id = row.memory_id();
        let statements = self.statements;
        let Some(ids) = statements.get(&id) else {
            return Ok(Vec::new());
        };
        // Facts cite the memory's derivation text: its stored text and its
        // attachment descriptions.
        let source_text: std::borrow::Cow<'_, str> = if text.is_empty() && row.text_size != 0 {
            let Some(left) = self.expansion_bytes.checked_sub(u64::from(row.text_size)) else {
                note_hydration(trace, id, HydrationOutcome::TrimmedForBudget, 0);
                return Ok(Vec::new());
            };
            self.expansion_bytes = left;
            match self.evidence.text(row, keys)? {
                Ok(text) => text.into(),
                Err(reason) => {
                    note_hydration(trace, id, hydration_refusal(reason), 0);
                    return Ok(Vec::new());
                }
            }
        } else {
            let keys = keys.for_subject(self.read.context, row.subject())?;
            match row.derivation_text(Some(keys), text) {
                Ok(text) => text,
                Err(_) => {
                    note_hydration(trace, id, HydrationOutcome::NotVisible, 0);
                    return Ok(Vec::new());
                }
            }
        };
        let text: &str = &source_text;
        let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
        let mut projected = Vec::new();
        let mut seen = HashSet::new();
        for &fact in ids {
            if projected.len() == FACTS_PER_HIT {
                break;
            }
            if self.fact_probes == 0 || self.expansion_bytes == 0 {
                note_hydration(
                    trace.as_deref_mut(),
                    id,
                    HydrationOutcome::TrimmedForBudget,
                    0,
                );
                break;
            }
            self.fact_probes -= 1;
            if !seen.insert(fact) {
                continue;
            }
            if self.projector.is_none() {
                let Some(read) = self.read.admitted else {
                    break;
                };
                self.projector = Some(StatementProjection::open(read)?);
            }
            let projector = self
                .projector
                .as_ref()
                .expect("statement projection is open");
            let keys = keys.for_subject(self.read.context, row.subject())?;
            let assertions =
                SpaceAssertionTable::for_generation(self.space.identity(), scope.namespace(), keys);
            let (mut rendered, trimmed) = projector.project(
                self.read.context,
                &assertions,
                (row, text),
                keys,
                &[fact],
                &mut self.expansion_bytes,
            )?;
            if trimmed {
                note_hydration(
                    trace.as_deref_mut(),
                    id,
                    HydrationOutcome::TrimmedForBudget,
                    0,
                );
                break;
            }
            if let Some(rendered) = rendered.pop() {
                let events = self.fact_events(row, text, fact, rendered.proof)?;
                projected.push(ProjectedFact {
                    id: fact,
                    rendered: rendered.matched,
                    time: rendered.time,
                    events,
                });
            } else {
                note_hydration(trace.as_deref_mut(), id, HydrationOutcome::NotVisible, 0);
            }
        }
        Ok(projected)
    }

    fn fact_events(
        &mut self,
        row: &MemoryMetadata,
        text: &str,
        fact: StatementId,
        proof: Option<(AssertionId, EvidenceSpan)>,
    ) -> RecallResult<FactEvents> {
        if text.is_empty() || self.event_probes < 2 {
            return Ok(FactEvents::default());
        }
        self.read.context.check()?;
        let txn = self.read.snapshot.txn;
        let page = event_postings(
            txn,
            &EventLookup::Fact(fact),
            EventProjection::Event,
            None,
            EventPostingStart::First,
            self.event_probes.min(EVENT_VISITS_PER_FACT),
        )
        .map_err(records_error)?;
        self.event_probes -= page.visited;
        let mut events = FactEvents::default();
        let mut matching = page
            .postings
            .into_iter()
            .filter(|posting| {
                let witness = posting.witness();
                witness.memory() == row.memory_id()
                    && proof.is_none_or(|(_, proof)| {
                        (witness.start(), witness.end()) == (proof.start(), proof.end())
                    })
            })
            .peekable();
        if matching.peek().is_none() {
            return Ok(events);
        }
        let at = self
            .inputs
            .record_as_of
            .unwrap_or(match self.inputs.read_at_unix_nanos {
                0 => u64::MAX,
                at => at,
            });
        for posting in matching {
            self.read.context.check()?;
            let promotion = if let Some((assertion, _)) = proof {
                let Some(time) = posting.assertion_time() else {
                    continue;
                };
                if time.assertion_id(row.memory_id()).map_err(records_error)? != assertion {
                    continue;
                }
                Some(PromotedAssertion {
                    id: assertion,
                    time,
                })
            } else {
                None
            };
            if self
                .evidence
                .event_path(&posting, row, text, None, at, None, || {
                    let Some(left) = self.event_probes.checked_sub(1) else {
                        return false;
                    };
                    self.event_probes = left;
                    true
                })?
                .is_ok()
            {
                events.keys.push((posting.event_id(), posting.episode()));
                if let Some(promotion) = promotion {
                    events.time = events.time.merge(AssertionTimes::verified(promotion)?);
                }
            }
        }
        Ok(events)
    }
}

fn records_error(error: impl std::fmt::Display) -> QueryExecutionError {
    ResidentSpaceRecordsError::SearchIndex(error.to_string()).into()
}

/// Candidates arrive in weighted order from the admitted fusion pool.
pub struct CoveragePool<'a, 'snapshot, 'fetch, K, F> {
    ranks: Vec<FusedItem>,
    reader: CoverageRead<'a, 'snapshot>,
    keys: &'a mut RecallKeys<'fetch, K, F>,
}

impl<'a, 'snapshot, 'fetch, K, F> CoveragePool<'a, 'snapshot, 'fetch, K, F> {
    pub fn new(
        ranks: Vec<FusedItem>,
        reader: CoverageRead<'a, 'snapshot>,
        keys: &'a mut RecallKeys<'fetch, K, F>,
    ) -> Self {
        Self {
            ranks,
            reader,
            keys,
        }
    }
}

struct Candidate {
    ranking: FusedItem,
    row: MemoryMetadata,
    text: String,
    speaker: Option<String>,
    said_at: Option<CreatedAt>,
    anchor_len: usize,
    neighbours: [Option<ExchangeMember>; 2],
    /// A member whose text the allowance cuts short, down to metadata only,
    /// is context of its window, not renderable evidence.
    context_only: [bool; 2],
    facts: Vec<ProjectedFact>,
}

#[derive(Default)]
struct TemporalCoverage {
    closed: usize,
    open: usize,
    unknown: usize,
}

impl TemporalCoverage {
    fn count(&mut self, time: Option<AssertionTimeBounds>) {
        match time.map(|time| (time.start(), time.end())) {
            Some((AssertionTimeBound::Known(_), AssertionTimeBound::Known(_))) => self.closed += 1,
            Some(
                (AssertionTimeBound::Open, AssertionTimeBound::Known(_))
                | (AssertionTimeBound::Known(_), AssertionTimeBound::Open),
            ) => self.open += 1,
            _ => self.unknown += 1,
        }
    }

    fn total(&self) -> usize {
        self.closed + self.open + self.unknown
    }
}

struct Fit {
    anchor_bytes: usize,
    neighbours: [bool; 2],
    coverage: TemporalCoverage,
    bytes: u64,
}

impl Candidate {
    fn id(&self) -> MemoryId {
        self.row.memory_id()
    }

    fn utterance(&self) -> Utterance {
        Utterance::new(
            self.id(),
            RowScope::from_bytes(self.row.namespace_id, self.row.space_id_bytes),
            self.speaker.clone(),
            self.said_at.clone(),
        )
    }

    fn fit(&self, available: u64) -> Option<Fit> {
        let mut remaining = available.checked_sub(self.text.len() as u64)?;
        let anchor_bytes = self
            .text
            .floor_char_boundary(self.anchor_len.min(remaining as usize));
        remaining -= anchor_bytes as u64;
        let neighbours = self.neighbours.each_ref().map(|member| {
            let Some(member) = member else { return false };
            let Some(left) = remaining.checked_sub(member.text.len() as u64) else {
                return false;
            };
            remaining = left;
            true
        });
        let mut coverage = TemporalCoverage::default();
        for fact in &self.facts {
            let Some(left) = remaining.checked_sub(fact.bytes()) else {
                break;
            };
            remaining = left;
            coverage.count(fact.time);
        }
        Some(Fit {
            anchor_bytes,
            neighbours,
            coverage,
            bytes: available - remaining,
        })
    }

    fn window(&self, fit: &Fit) -> WindowKey {
        self.row.exchange_coverage_key(std::array::from_fn(|index| {
            self.neighbours[index]
                .as_ref()
                .filter(|_| fit.neighbours[index] && !self.context_only[index])
                .map(ExchangeMember::memory_id)
        }))
    }

    fn keys(&self, window: WindowKey, facts: usize) -> impl Iterator<Item = EvidenceKey> + '_ {
        window
            .3
            .into_iter()
            .flatten()
            .map(EvidenceKey::Memory)
            .chain(self.facts[..facts].iter().flat_map(ProjectedFact::keys))
    }

    fn into_hit(self, fit: Fit) -> CoverageHit {
        let fitted = fit.coverage.total();
        let mut facts = Vec::with_capacity(fitted);
        let mut times = AssertionTimes::Missing;
        for fact in self.facts.into_iter().take(fitted) {
            times = times.merge(fact.events.time);
            facts.push(fact.rendered);
        }
        let assertion = times.agreed();
        let [before, after] = self.neighbours;
        let [keep_before, keep_after] = fit.neighbours;
        let mut anchor_bytes = fit.anchor_bytes;
        let anchor = exchange_member(
            &self.row,
            &self.text,
            self.speaker.clone(),
            true,
            &mut anchor_bytes,
        );
        let exchange = [
            before.filter(|_| keep_before),
            Some(anchor),
            after.filter(|_| keep_after),
        ]
        .into_iter()
        .flatten()
        .collect();
        CoverageHit {
            ranking: self.ranking,
            row: self.row,
            text: self.text,
            speaker: self.speaker,
            assertion,
            exchange,
            facts,
            statement_supported: fitted != 0,
        }
    }
}

pub struct CoverageHit {
    ranking: FusedItem,
    row: MemoryMetadata,
    text: String,
    speaker: Option<String>,
    assertion: Option<PromotedAssertion>,
    exchange: Vec<ExchangeMember>,
    facts: Vec<MatchedStatement>,
    statement_supported: bool,
}

impl CoverageHit {
    pub fn id(&self) -> MemoryId {
        self.row.memory_id()
    }

    pub fn ranking(&self) -> &FusedItem {
        &self.ranking
    }

    pub fn hydrate(self, edges: Option<MemoryEdgePage>, weight: RecallWeight) -> ResidentMemoryHit {
        ResidentMemoryHit {
            row_source: HitRowSource::Committed,
            assertion: self.assertion,
            created_at: None,
            row: self.row,
            text: self.text,
            ranking: self.ranking,
            edges,
            weight,
            exchange: self.exchange,
            speaker: self.speaker,
            attachments: Vec::new(),
            matched_statements: self.facts,
            matched_question: None,
            statement_supported: self.statement_supported,
            confidence: 0.0,
        }
    }
}

pub struct CoverageSelection {
    hits: Vec<CoverageHit>,
    bytes_used: u64,
    remaining_expansion: u64,
}

impl CoverageSelection {
    pub fn hits(&self) -> &[CoverageHit] {
        &self.hits
    }

    pub fn bytes_used(&self) -> u64 {
        self.bytes_used
    }

    pub fn remaining_expansion(&self) -> u64 {
        self.remaining_expansion
    }

    pub fn into_hits(self) -> Vec<CoverageHit> {
        self.hits
    }
}

/// The deepest weighted rank coverage selection reads: one recall's most
/// results, however many candidates it passes over to fill its page.
pub const COVERAGE_POOL: usize = MAX_RECALL_RESULTS as usize;

pub fn select_coverage<K, F>(
    pool: CoveragePool<'_, '_, '_, K, F>,
    response_limit: usize,
    hydration_budget: OperatorBudget,
    mut trace: Option<&mut RecallTraceSink>,
) -> RecallResult<CoverageSelection>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    let CoveragePool {
        mut ranks,
        mut reader,
        keys,
    } = pool;
    let limit = (response_limit as u64)
        .min(hydration_budget.rows())
        .min(hydration_budget.candidates())
        .min(u64::from(MAX_RECALL_RESULTS)) as usize;
    let pool_limit = ranks.len().min(COVERAGE_POOL);
    let mut candidates = Vec::with_capacity(pool_limit);
    let mut state = SelectionState::new(limit, hydration_budget.bytes());
    if let Some(trace) = trace.as_deref_mut() {
        trace.record(TraceRow::Executed(RecallTraceStage::Coverage));
        trace.record(TraceRow::Executed(RecallTraceStage::Hydration));
        let omitted = if limit == 0 {
            ranks.len()
        } else {
            ranks.len() - pool_limit
        };
        if omitted > 0 {
            trace.record(TraceRow::Omitted {
                stage: RecallTraceStage::Coverage,
                observed: omitted as u64,
            });
        }
    }
    if limit != 0 {
        for tied in ranks[..pool_limit]
            .chunk_by_mut(|left, right| left.fused_score.total_cmp(&right.fused_score).is_eq())
        {
            tied.sort_unstable_by(|left, right| ranked_id_order(left.id, right.id));
        }
    }
    let pool_limit = if limit == 0 { 0 } else { pool_limit };
    let mut pending = ranks.into_iter().take(pool_limit);
    let context = reader.read.context;
    // Candidates are resolved in rank order only as far as selection reads
    // them; a traced read resolves the rest of the pool to explain omissions.
    let mut index = 0;
    while state.hits.len() < limit {
        if index == candidates.len() {
            let Some(ranking) = pending.next() else { break };
            match reader.resolve(
                ranking,
                hydration_budget.bytes(),
                keys,
                trace.as_deref_mut(),
            )? {
                Some(candidate) => candidates.push(Some(candidate)),
                None => continue,
            }
        }
        if index.is_multiple_of(CHECKPOINT_INTERVAL) {
            context.check()?;
        }
        let slot = &mut candidates[index];
        index += 1;
        let Some(candidate) = slot.as_ref() else {
            continue;
        };
        let Some(fit) = candidate.fit(state.remaining) else {
            continue;
        };
        if !state.adds_evidence(candidate, candidate.window(&fit), fit.coverage.total()) {
            continue;
        }
        if reader.restates(candidate, &state.page)? {
            let candidate = slot
                .take()
                .expect("restating candidate remains in the pool");
            state.omit_restatement(&candidate, trace.as_deref_mut());
            continue;
        }
        let candidate = slot.take().expect("selected candidate remains in the pool");
        state.select(
            candidate,
            fit,
            CoverageDecision::AddsEvidence,
            trace.as_deref_mut(),
        );
    }
    if trace.is_some() {
        for ranking in pending {
            if let Some(candidate) = reader.resolve(
                ranking,
                hydration_budget.bytes(),
                keys,
                trace.as_deref_mut(),
            )? {
                candidates.push(Some(candidate));
            }
        }
    }
    for (index, candidate) in candidates.into_iter().enumerate() {
        if index.is_multiple_of(CHECKPOINT_INTERVAL) {
            context.check()?;
        }
        let Some(candidate) = candidate else { continue };
        match candidate.fit(state.remaining) {
            Some(_) if state.hits.len() < limit && reader.restates(&candidate, &state.page)? => {
                state.omit_restatement(&candidate, trace.as_deref_mut());
            }
            Some(fit) if state.hits.len() < limit => {
                state.select(
                    candidate,
                    fit,
                    CoverageDecision::FillsRemainingSlot,
                    trace.as_deref_mut(),
                );
            }
            _ => state.omit(&candidate, trace.as_deref_mut()),
        }
    }
    Ok(CoverageSelection {
        hits: state.hits,
        bytes_used: hydration_budget.bytes() - state.remaining,
        remaining_expansion: reader.expansion_bytes,
    })
}

struct SelectionState {
    hits: Vec<CoverageHit>,
    /// Who said each hit and when, in hit order.
    page: Vec<Utterance>,
    remaining: u64,
    windows: HashSet<WindowKey>,
    evidence: HashSet<EvidenceKey>,
}

impl SelectionState {
    fn new(limit: usize, bytes: u64) -> Self {
        Self {
            hits: Vec::with_capacity(limit),
            page: Vec::with_capacity(limit),
            remaining: bytes,
            windows: HashSet::new(),
            evidence: HashSet::new(),
        }
    }

    fn adds_evidence(&self, candidate: &Candidate, window: WindowKey, facts: usize) -> bool {
        candidate
            .keys(window, facts)
            .any(|key| !self.evidence.contains(&key))
    }

    fn select(
        &mut self,
        candidate: Candidate,
        fit: Fit,
        decision: CoverageDecision,
        trace: Option<&mut RecallTraceSink>,
    ) {
        let id = candidate.id();
        let window = candidate.window(&fit);
        self.windows.insert(window);
        let mut witnessed = trace.as_ref().map(|_| TraceSection::default());
        for key in candidate.keys(window, fit.coverage.total()) {
            if self.evidence.insert(key) {
                if let Some(section) = &mut witnessed {
                    section.observed += 1;
                    if section.rows.len() < TRACE_MAX_ROW_WITNESSES {
                        section.rows.push(key.into());
                    } else {
                        section.truncated = true;
                    }
                }
            }
        }
        if let Some(trace) = trace {
            note_coverage(
                trace,
                id,
                decision,
                witnessed.filter(|section| section.observed > 0),
            );
            note_hydration(Some(trace), id, HydrationOutcome::Returned, fit.bytes);
            if fit.anchor_bytes < candidate.text.len() {
                note_hydration(Some(trace), id, HydrationOutcome::TrimmedForBudget, 0);
            }
            for (kept, member) in fit.neighbours.into_iter().zip(&candidate.neighbours) {
                if !kept && member.is_some() {
                    note_hydration(Some(trace), id, HydrationOutcome::TrimmedForBudget, 0);
                }
            }
            for _ in fit.coverage.total()..candidate.facts.len() {
                note_hydration(Some(trace), id, HydrationOutcome::TrimmedForBudget, 0);
            }
        }
        self.remaining -= fit.bytes;
        self.page.push(candidate.utterance());
        self.hits.push(candidate.into_hit(fit));
    }

    /// A restatement of a page hit adds no evidence and takes no slot.
    fn omit_restatement(&self, candidate: &Candidate, trace: Option<&mut RecallTraceSink>) {
        let Some(trace) = trace else { return };
        let id = candidate.id();
        note_coverage(trace, id, CoverageDecision::NoNewEvidence, None);
        note_hydration(Some(trace), id, HydrationOutcome::Duplicate, 0);
    }

    fn omit(&self, candidate: &Candidate, trace: Option<&mut RecallTraceSink>) {
        let Some(trace) = trace else { return };
        let id = candidate.id();
        if let Some(fit) = candidate.fit(self.remaining) {
            let window = candidate.window(&fit);
            let decision = if self.adds_evidence(candidate, window, fit.coverage.total()) {
                CoverageDecision::OutsideLimit
            } else if self.windows.contains(&window) {
                note_hydration(Some(trace), id, HydrationOutcome::Duplicate, 0);
                CoverageDecision::RepeatedWindow
            } else {
                CoverageDecision::NoNewEvidence
            };
            note_coverage(trace, id, decision, None);
        } else {
            trimmed_anchor(Some(trace), id);
        }
    }
}

fn hydration_refusal(reason: VoteRefusal) -> HydrationOutcome {
    match reason {
        VoteRefusal::NotLive => HydrationOutcome::NotLive,
        VoteRefusal::MissingEvidence => HydrationOutcome::Missing,
        _ => HydrationOutcome::NotVisible,
    }
}

fn note_hidden_anchor(trace: Option<&mut RecallTraceSink>) {
    if let Some(trace) = trace {
        for stage in [RecallTraceStage::Coverage, RecallTraceStage::Hydration] {
            trace.record(TraceRow::Omitted { stage, observed: 1 });
        }
    }
}

fn trimmed_anchor(trace: Option<&mut RecallTraceSink>, id: MemoryId) {
    if let Some(trace) = trace {
        note_coverage(trace, id, CoverageDecision::Unrenderable, None);
        note_hydration(Some(trace), id, HydrationOutcome::TrimmedForBudget, 0);
    }
}

fn note_coverage(
    trace: &mut RecallTraceSink,
    id: MemoryId,
    decision: CoverageDecision,
    new_evidence: Option<TraceSection<TraceEvidenceId>>,
) {
    trace.record(TraceRow::Coverage(RecallTraceCoverageRow {
        memory_id: id.raw(),
        window_anchor_id: id.raw(),
        decision,
        new_evidence,
    }));
}

fn note_hydration(
    trace: Option<&mut RecallTraceSink>,
    id: MemoryId,
    outcome: HydrationOutcome,
    bytes: u64,
) {
    if let Some(trace) = trace {
        trace.record(TraceRow::Hydration(RecallTraceHydration {
            window_anchor_id: id.raw(),
            outcome,
            tokens_used: bytes,
            witnesses: None,
        }));
    }
}

#[cfg(test)]
mod tests {
    use brain_core::nodes::assertion_derivation::{
        AdmissionDisposition, AdmitReceiptRow, AdmitRows, AssertionSetRows, ComposeDisposition,
        ComposeReceiptRow, ComposeRows, DerivationGeneration, DerivationKey, DerivationReceipt,
        SchemaGenerationId, StageState,
    };
    use brain_core::nodes::{
        Assertion, AssertionKind, AssertionParts, AssertionPredicate, AssertionTime, Circumstance,
        Citation, CitedValue, EventContribution, EventIdentity, EventRecord, EventSourceKey,
        EventTime, EventTimes, Fallback, Modality, Polarity, PredicateResolution, Recurrence,
        UnresolvedEventTimeReason, Value, Zone,
    };
    use brain_core::time::{Span, TimePoint};
    use brain_core::{
        EvidenceEntry, EvidenceRef, ExtractorId, SourceGroup, Statement, StatementKind,
        StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
    };
    use brain_metadata::tables::statement::{metadata_from_statement, StatementVersion};
    use brain_metadata::{EventPosting, RecordStamp, VersionWriter};

    use crate::executor::resident_space_vectors::fixture::{
        id, keys, space, Generation, Memory, AT, MODEL, NAMESPACE,
    };

    use super::*;

    const SOURCE_TEXT: &str = "2023";

    fn time_posting(
        ordinal: u32,
        precision: TimePrecision,
        approximate: bool,
        bounds: AssertionTimeBounds,
    ) -> PromotedAssertion {
        let rows = timed_assertion_rows(ordinal, precision, approximate);
        let row = rows.rows().next().unwrap();
        PromotedAssertion {
            id: row.id(),
            time: EventPostingTime::new(row, Some(bounds)).unwrap(),
        }
    }

    fn timed_assertion_rows(
        ordinal: u32,
        precision: TimePrecision,
        approximate: bool,
    ) -> AssertionSetRows {
        let key = DerivationKey::new(id(1), DerivationGeneration::new(1).unwrap()).unwrap();
        let assertion_id = key.assertion_id(ordinal);
        let schema = SchemaGenerationId::from_bytes([1; 32]);
        let text = SOURCE_TEXT;
        let span = Span::new(0, 4).unwrap();
        let time = AssertionTime::new(
            Some(text.into()),
            Some(span),
            Some(text.into()),
            precision,
            Zone::Floating,
            approximate,
            None,
        )
        .unwrap();
        let predicate = AssertionPredicate::new(
            "record".into(),
            "write a record".into(),
            None,
            None,
            "en".into(),
            PredicateResolution::Open,
            text,
        )
        .unwrap();
        let assertion = Assertion::new(
            AssertionParts {
                id: ordinal,
                text: text.into(),
                span,
                kind: AssertionKind::Event,
                predicate: Some(predicate),
                roles: Vec::new(),
                circumstances: vec![Circumstance::Time(CitedValue {
                    value: Value::Time(Box::new(time)),
                    citation: Citation::Span(span),
                    schema_role: None,
                    reference: None,
                })],
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                recurrence: Recurrence::Single,
                property: None,
                attribution: Vec::new(),
                links: Vec::new(),
                nested: false,
                schema_generation: schema,
                fallback: Fallback::Open,
            },
            text,
        )
        .unwrap();
        let compose = ComposeRows::new(
            Vec::new(),
            Vec::new(),
            vec![ComposeReceiptRow {
                ordinal,
                outcome: ComposeDisposition::Decoded,
            }],
        )
        .unwrap();
        let admit = AdmitRows::new(
            vec![AdmitReceiptRow {
                ordinal,
                disposition: AdmissionDisposition::Admitted(assertion_id),
            }],
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let receipt = DerivationReceipt::new(
            StageState::NotRun,
            StageState::Completed(compose),
            StageState::Completed(admit),
        )
        .unwrap();
        AssertionSetRows::new(key, 1, schema, vec![assertion], receipt).unwrap()
    }

    fn answer_time(
        times: impl IntoIterator<Item = AssertionTimes>,
        fit_bytes: u64,
    ) -> Option<PromotedAssertion> {
        let events = times.into_iter().map(|time| FactEvents {
            keys: Vec::new(),
            time,
        });
        selected_hit(events, fit_bytes).assertion
    }

    fn selected_hit(events: impl IntoIterator<Item = FactEvents>, fit_bytes: u64) -> CoverageHit {
        let memory = id(1);
        let row = MemoryMetadata::new_active(
            memory,
            NAMESPACE,
            space(),
            SessionId::NONE,
            1,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            MODEL,
            0.0,
            0,
            0,
        );
        let facts = events
            .into_iter()
            .enumerate()
            .map(|(ordinal, events)| {
                let statement = StatementId::from([ordinal as u8 + 1; 16]);
                ProjectedFact {
                    id: statement,
                    rendered: MatchedStatement {
                        statement,
                        text: "x".into(),
                        subject: "y".into(),
                        event_at_unix_nanos: None,
                        polarity: Polarity::Positive,
                    },
                    time: None,
                    events,
                }
            })
            .collect();
        let candidate = Candidate {
            ranking: FusedItem {
                id: RankedItemId::Memory(memory),
                fused_score: 1.0,
                contributing: Vec::new(),
                rerank_score: None,
            },
            row,
            text: String::new(),
            speaker: None,
            said_at: None,
            anchor_len: 0,
            neighbours: [None, None],
            context_only: [false; 2],
            facts,
        };
        let fit = candidate.fit(fit_bytes).unwrap();
        candidate.into_hit(fit)
    }

    #[test]
    fn coverage_delivers_assertion_time() {
        let bound = |nanos| AssertionTimeBound::Known(TimePoint::Instant(nanos));
        let interval = AssertionTimeBounds::new(bound(10), bound(20)).unwrap();
        let shifted = AssertionTimeBounds::new(bound(10), bound(30)).unwrap();
        let first = time_posting(1, TimePrecision::Year, true, interval);
        let verified = |posting| AssertionTimes::verified(posting).unwrap();
        let original = verified(first);
        let agreeing = verified(time_posting(2, TimePrecision::Year, true, interval));
        let conflicting = [
            verified(time_posting(3, TimePrecision::Year, true, shifted)),
            verified(time_posting(4, TimePrecision::Month, true, interval)),
            verified(time_posting(5, TimePrecision::Year, false, interval)),
        ];

        let delivered = answer_time([agreeing, original.clone()], 4).unwrap();
        assert_eq!(delivered.id(), first.id());
        let time = delivered.time().event_time().unwrap().unwrap();
        assert_eq!(time.bounds, interval);
        assert_eq!(time.precision, TimePrecision::Year);
        assert!(time.approximate);
        assert_eq!(time.span, Some(Span::new(0, 4).unwrap()));
        for other in conflicting {
            assert!(answer_time([original.clone(), other.clone()], 4).is_none());
            assert_eq!(
                answer_time([original.clone(), other], 2).unwrap().id(),
                first.id()
            );
        }
        assert!(answer_time([AssertionTimes::Missing, original.clone()], 2).is_none());
        assert_eq!(
            answer_time([AssertionTimes::Missing, original], 4)
                .unwrap()
                .id(),
            first.id()
        );
    }

    #[test]
    fn coverage_delivers_assertion_time_only_from_admitted_postings() {
        let bound = |nanos| AssertionTimeBound::Known(TimePoint::Instant(nanos));
        let bounds = AssertionTimeBounds::new(bound(10), bound(20)).unwrap();
        let rows = timed_assertion_rows(1, TimePrecision::Year, true);
        let assertion = rows.rows().next().unwrap();
        let source = id(1);
        let witness = EvidenceSpan::whole(source, SOURCE_TEXT).unwrap();
        let (space, _files) = Generation::resident(
            &[Memory::new(1, [0.0; brain_core::VECTOR_DIM])],
            SOURCE_TEXT,
        );
        let identity = space.identity();
        let scope = RowScope::new(NAMESPACE, identity.space());
        let keys = keys();
        let writer = space.try_write(identity).unwrap();
        let txn = writer.resident().records.db.statement_write_txn().unwrap();
        let fact = Statement::new_root(
            StatementId::from([7; 16]),
            StatementKind::Event,
            SubjectRef::Entity(EntityId::from_bytes([3; 16])),
            PredicateId::from(11),
            StatementObject::Value(StatementValue::Text(SOURCE_TEXT.into())),
            brain_core::Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            1.0,
            EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                source,
                SourceGroup::from_group_id(1),
                1.0,
                AT,
                ExtractorId::from(0),
            )]),
            ExtractorId::from(0),
            AT,
            1,
        );
        brain_metadata::statement::write_statement_rows(&txn, scope, SessionId::NONE, &fact)
            .unwrap();
        let mut metadata = metadata_from_statement(&fact, scope);
        metadata.extend_canonical_citations(&[witness]);
        {
            let mut versions = VersionWriter::open(&txn, scope).unwrap();
            StatementVersion::publish(
                &txn,
                &mut versions,
                RecordStamp::new(AT + 1, 10, 0),
                metadata,
                &keys,
            )
            .unwrap();
        }
        let event = EventRecord::new(
            EventIdentity::Canonical(EventId::from_bytes([8; 16])),
            None,
            fact.predicate,
            EventTimes::new(
                EventTime::Unresolved {
                    reason: UnresolvedEventTimeReason::Absent,
                },
                None,
                AT + 2,
            ),
            Vec::new(),
            vec![EventContribution::new(
                EventSourceKey::new(witness, 1, 1),
                SourceGroup::from_group_id(1),
                fact.id,
            )],
        )
        .unwrap();
        EventPosting::publish_assertion(
            &txn,
            scope,
            &event,
            assertion,
            EventPostingTime::new(assertion, Some(bounds)).unwrap(),
        )
        .unwrap();
        txn.commit().unwrap();
        drop(writer);

        let handle = space.try_read(identity).unwrap();
        let resident = &handle.resident;
        let deadline =
            QueryDeadline::new(Instant::now() + Duration::from_secs(10), Default::default());
        let context = ExecutionContext::new(
            QueryScope::from_authorized(identity),
            resident,
            deadline.clone(),
            exact_recall_budget(),
        )
        .unwrap();
        let event_at = |permitted: bool, at, proof| {
            let accepts = |_: &MemoryMetadata| permitted;
            let mut inputs = ExactRecallInputs::new(SOURCE_TEXT, None, 0.0);
            inputs.inventory_keys = Some(&keys);
            inputs.read_at_unix_nanos = at;
            context
                .with_snapshot(|snapshot| {
                    let table = snapshot.txn.open_table(MEMORIES_TABLE).unwrap();
                    let row = table.get(source.to_be_bytes()).unwrap().unwrap().value();
                    let admitted = resident
                        .admitted_recall_read(snapshot, &inputs, &accepts, &deadline)?
                        .unwrap();
                    let read = RecallRead {
                        context: &context,
                        snapshot,
                        table: &table,
                        memories: admitted.scoped().memories(),
                        admitted: Some(&admitted),
                        overlay: None,
                        restorable_tombstones: false,
                    };
                    let weigher = RecallWeigher::open(snapshot.txn, scope, &inputs)?;
                    CoverageRead::new(resident, read, &inputs, &accepts, &weigher, &HashMap::new())
                        .fact_events(&row, SOURCE_TEXT, fact.id, proof)
                })
                .unwrap()
        };
        let proof = Some((assertion.id(), witness));
        assert!(event_at(false, AT + 2, proof).time.agreed().is_none());
        assert!(event_at(true, AT + 1, proof).time.agreed().is_none());
        assert!(event_at(true, AT + 2, None).time.agreed().is_none());
        let wrong_witness = EvidenceSpan::new(source, SOURCE_TEXT, 0, 3).unwrap();
        assert!(
            event_at(true, AT + 2, Some((assertion.id(), wrong_witness)))
                .time
                .agreed()
                .is_none()
        );

        let admitted = event_at(true, AT + 2, proof);
        assert_eq!(admitted.keys.len(), 1);
        let weight = RecallWeight {
            salience_now: 1.0,
            usage: SpaceMemoryUsage::default(),
            withdrawn: 0.0,
            contested: false,
        };
        let mut hit = selected_hit([admitted], 2).hydrate(None, weight);
        let occurrence = time_posting(2, TimePrecision::Month, false, bounds);
        for (promotion, expected) in [(None, assertion.id()), (Some(occurrence), occurrence.id())] {
            hit.publish_assertion(promotion);
            let published = hit.assertion().unwrap();
            assert_eq!(published.id(), expected);
            assert_eq!(
                published.time().event_time().unwrap().unwrap().bounds,
                bounds
            );
            let [anchor] = hit.exchange.as_slice() else {
                panic!("expected one matched exchange member");
            };
            assert!(anchor.matched());
            assert_eq!(anchor.memory_id(), source);
            assert_eq!(anchor.assertion().unwrap().id(), published.id());
            assert_eq!(anchor.assertion().unwrap().time(), published.time());
        }
    }
}
