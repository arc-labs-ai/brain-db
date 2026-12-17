use brain_core::nodes::EventId;
use brain_core::time::TimePoint;
use brain_metadata::{
    event_postings, AssertionProjection, EventLookup, EventPosting, EventPostingStart,
    EventProjection, EventWitness, OccurrenceProjection, SpaceAssertionTable,
};
use brain_protocol::ops::memory::{
    RecallTraceLane, RecallTraceLaneBudget, RecallTraceOccurrence as OccurrenceRecallTrace,
    RecallTraceOccurrenceCap as OccurrenceRecallCap, RecallTraceStop, RecallTraceWork,
};

use crate::executor::{RecallTraceSink, TraceRow};
use crate::plan::recall::RecallSlots;
use crate::recall_limits::GRAPH_DEPTH;
use crate::retrieval::filters::{assertion_time_matches, posted_time_matches};

use super::cue_terms::WeightedCue;
use super::gate::{
    match_evidence_path, record_vote, EvidenceView, LiveEvidencePath, MatchedOperands,
    VoteAdmission, VoteRefusal,
};
use super::statements::{record_relevance_mode, PassageVote};
use super::*;
use crate::executor::stance::default_graph_vote;

/// Postings of one seed memory the walk reads; a longer memory's later
/// postings are passed over and the walk goes on to the next seed.
const RECORD_SEEDS: usize = 4;
const JOIN_SEEDS: usize = 4;
const PEERS: usize = 8;
const VISITS: usize = 64;
const OCCURRENCE_CANDIDATES: usize = 256;
const HYDRATION_BYTES: usize = 16 * 1024;
const DEADLINE_RESERVE: Duration = Duration::from_millis(1);
const EXCHANGE_MEMBER_BYTES: usize = 96;

const LANE: RecallTraceLane = RecallTraceLane::OccurrenceWalk;

/// One posting a seed's walk has judged: its event, fact, witness and
/// promoted assertion.
type JudgedPosting = (EventId, StatementId, EventWitness, Option<AssertionId>);

fn storage(error: impl std::fmt::Display) -> ResidentSpaceRecordsError {
    ResidentSpaceRecordsError::SearchIndex(error.to_string())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OccurrenceStop {
    GraphDisabled,
    FilteredOut,
    Limit(OccurrenceRecallCap),
}

struct OccurrenceVote {
    passage: PassageVote,
    score: f64,
    promotion: Option<AssertionPromotion>,
}

#[derive(Clone, Copy)]
pub struct AssertionPromotion {
    assertion: PromotedAssertion,
    fact: Option<StatementId>,
}

impl AssertionPromotion {
    fn from_posting(posting: &EventPosting) -> RecallResult<Option<Self>> {
        let Some(time) = posting.assertion_time() else {
            return Ok(None);
        };
        Ok(Some(Self {
            assertion: PromotedAssertion {
                id: time
                    .assertion_id(posting.witness().memory())
                    .map_err(storage)?,
                time,
            },
            fact: Some(posting.fact_id()),
        }))
    }

    pub fn assertion(&self) -> PromotedAssertion {
        self.assertion
    }

    pub fn fact(&self) -> Option<StatementId> {
        self.fact
    }
}

#[derive(Default)]
pub struct OccurrenceWalk {
    votes: HashMap<MemoryId, OccurrenceVote>,
    lexical_promotions: HashMap<MemoryId, AssertionPromotion>,
    trace: OccurrenceRecallTrace,
    first_stop: Option<OccurrenceStop>,
    entry_limit: usize,
    seed_memories: Vec<MemoryId>,
}

impl OccurrenceWalk {
    pub fn visited(&self) -> usize {
        self.trace.visited
    }

    pub fn first_stop(&self) -> Option<OccurrenceStop> {
        self.first_stop
    }

    /// The ranked memories whose events the graph walk followed, in rank order.
    pub fn seed_memories(&self) -> &[MemoryId] {
        &self.seed_memories
    }

    fn stop(&mut self, cap: OccurrenceRecallCap) {
        self.trace.cap.get_or_insert(cap);
        self.first_stop.get_or_insert(OccurrenceStop::Limit(cap));
    }

    pub fn merge(
        mut self,
        ranks: &mut Vec<FusedItem>,
        candidate_limit: usize,
        mut trace: Option<&mut RecallTraceSink>,
    ) -> (OccurrenceRecallTrace, HashMap<MemoryId, AssertionPromotion>) {
        if !self.votes.is_empty() {
            let mut votes: Vec<_> = std::mem::take(&mut self.votes).into_iter().collect();
            votes.sort_unstable_by(|(left_id, left), (right_id, right)| {
                right
                    .score
                    .total_cmp(&left.score)
                    .then_with(|| left_id.cmp(right_id))
            });
            let mut ranked: HashMap<MemoryId, usize> = ranks
                .iter()
                .enumerate()
                .filter_map(|(at, item)| match item.id {
                    RankedItemId::Memory(id) => Some((id, at)),
                    _ => None,
                })
                .collect();
            let mut capacity = candidate_limit
                .saturating_sub(ranks.len())
                .min(OCCURRENCE_CANDIDATES);
            for (index, (id, vote)) in votes.into_iter().enumerate() {
                let contribution = RetrieverContribution {
                    retriever: Retriever::Graph,
                    rank: index as u32 + 1,
                    raw_score: vote.score as f32,
                };
                if let Some(&at) = ranked.get(&id) {
                    let item = &mut ranks[at];
                    item.fused_score += vote.score;
                    item.contributing.push(contribution);
                } else if capacity == 0 {
                    self.stop(OccurrenceRecallCap::Candidates);
                    record_vote(trace.as_deref_mut(), LANE, Err(VoteRefusal::WorkLimit));
                    continue;
                } else {
                    capacity -= 1;
                    self.trace.admissions += 1;
                    ranked.insert(id, ranks.len());
                    ranks.push(FusedItem {
                        id: RankedItemId::Memory(id),
                        fused_score: vote.score,
                        contributing: vec![contribution],
                        rerank_score: None,
                    });
                }
                vote.passage.record(trace.as_deref_mut(), LANE);
                if let Some(promotion) = vote.promotion {
                    self.lexical_promotions.insert(id, promotion);
                }
            }
            sort_by_fused_score(ranks);
        }
        if let Some(trace) = trace.filter(|_| {
            !matches!(
                self.first_stop(),
                Some(OccurrenceStop::GraphDisabled | OccurrenceStop::FilteredOut)
            )
        }) {
            let first_stop = match self.first_stop() {
                Some(OccurrenceStop::Limit(OccurrenceRecallCap::Deadline)) => {
                    Some(RecallTraceStop::Deadline)
                }
                Some(OccurrenceStop::Limit(OccurrenceRecallCap::Candidates)) => {
                    Some(RecallTraceStop::CandidateLimit)
                }
                Some(OccurrenceStop::Limit(_)) => Some(RecallTraceStop::WorkLimit),
                _ => None,
            };
            trace.record(TraceRow::Lane(RecallTraceLaneBudget {
                lexical_fallback: None,
                lane: LANE,
                statement_bucket: None,
                backend: None,
                work: RecallTraceWork::EdgeVisits,
                ceiling: self.entry_limit as u64,
                consumed: self.visited() as u64,
                first_stop,
            }));
        }
        (self.trace, self.lexical_promotions)
    }
}

#[derive(Clone, Copy)]
enum WalkSeed {
    Entity {
        operand: usize,
        entity: EntityId,
    },
    Memory {
        source: MemoryId,
        event: EventId,
    },
    /// A participant of a strong hit's events that the cue does not name:
    /// the hop from that hit to the other memories about the participant.
    Bridge {
        source: MemoryId,
        entity: EntityId,
    },
}

impl WalkSeed {
    fn lookup(self) -> EventLookup {
        match self {
            Self::Entity { entity, .. } | Self::Bridge { entity, .. } => {
                EventLookup::Participant(entity, None)
            }
            Self::Memory { event, .. } => EventLookup::Event(event),
        }
    }

    fn check(self, posting: &EventPosting) -> Result<(), VoteRefusal> {
        match self {
            Self::Entity { entity, .. } | Self::Bridge { entity, .. }
                if !posting.participants().iter().any(|&(id, _)| id == entity) =>
            {
                Err(VoteRefusal::SubjectMismatch)
            }
            Self::Memory { event, .. } if event != posting.event_id() => {
                Err(VoteRefusal::MissingEvidence)
            }
            Self::Memory { source, .. } | Self::Bridge { source, .. }
                if source == posting.witness().memory() =>
            {
                Err(VoteRefusal::Duplicate)
            }
            _ => Ok(()),
        }
    }

    fn admits(self, operands: MatchedOperands) -> bool {
        match self {
            Self::Entity { operand, .. } => operands.contains(operand),
            Self::Memory { .. } | Self::Bridge { .. } => true,
        }
    }

    /// A bridge admits a neighbour on the shared participant alone: the
    /// neighbour is the next hop, so it need not restate the cue.
    fn bridges(self) -> bool {
        matches!(self, Self::Bridge { .. })
    }
}

enum WalkMode {
    Structured,
    RelevanceOnly(WeightedCue),
}

enum PostingAdmission {
    Structured {
        path: LiveEvidencePath,
        operands: MatchedOperands,
    },
    RelevanceOnly(MemoryId),
    Bridged(MemoryId),
}

impl PostingAdmission {
    fn into_vote(self, seed: WalkSeed) -> Result<PassageVote, VoteRefusal> {
        match self {
            Self::Structured { path, operands } if seed.admits(operands) => {
                Ok(PassageVote::Structured(path))
            }
            Self::Structured { .. } => Err(VoteRefusal::SubjectMismatch),
            Self::RelevanceOnly(source) | Self::Bridged(source) => {
                Ok(PassageVote::RelevanceOnly(source))
            }
        }
    }
}

/// A posting whose evidence path is live and visible to this recall.
struct LivePosting {
    path: LiveEvidencePath,
    source: MemoryMetadata,
    names_cue_term: bool,
}

struct Walker<'a, 'snapshot, 'trace> {
    view: EvidenceView<'a, 'snapshot>,
    identity: brain_storage::SpaceIdentity,
    scope: RowScope,
    read: RecallRead<'snapshot>,
    rows: redb::ReadOnlyTable<[u8; 16], StatementMetadata>,
    inputs: &'a ExactRecallInputs<'a>,
    slots: &'a RecallSlots,
    mode: WalkMode,
    deadline: Instant,
    at: u64,
    fanout: usize,
    candidate_limit: usize,
    walk: OccurrenceWalk,
    bytes: usize,
    diagnostics: Option<&'trace mut RecallTraceSink>,
}

impl Walker<'_, '_, '_> {
    fn ready(&mut self) -> RecallResult<bool> {
        self.read.context.check()?;
        if self.walk.first_stop.is_none()
            && self.deadline.saturating_duration_since(Instant::now()) <= DEADLINE_RESERVE
        {
            self.walk.stop(OccurrenceRecallCap::Deadline);
            record_vote(
                self.diagnostics.as_deref_mut(),
                LANE,
                Err(VoteRefusal::Deadline),
            );
        }
        Ok(self.walk.first_stop.is_none())
    }

    fn charge(&mut self, amount: usize) -> bool {
        if amount > self.walk.entry_limit - self.walk.trace.visited {
            self.walk.stop(OccurrenceRecallCap::Visited);
            return false;
        }
        self.walk.trace.visited += amount;
        true
    }

    fn check_posting<K, F>(
        &mut self,
        posting: &EventPosting,
        bridged: bool,
        keys: &mut RecallKeys<'_, K, F>,
        weigher: &RecallWeigher,
    ) -> RecallResult<Result<(PostingAdmission, MemoryMetadata), VoteRefusal>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let live = match self.live_posting(posting, keys, weigher)? {
            Ok(live) => live,
            Err(reason) => return Ok(Err(reason)),
        };
        if bridged {
            let source = live.path.witness().memory_id();
            return Ok(Ok((PostingAdmission::Bridged(source), live.source)));
        }
        Ok(self.cue_admission(live))
    }

    /// Reads the posting's live, visible evidence path within the walk's
    /// time and visit bounds.
    fn live_posting<K, F>(
        &mut self,
        posting: &EventPosting,
        keys: &mut RecallKeys<'_, K, F>,
        weigher: &RecallWeigher,
    ) -> RecallResult<Result<LivePosting, VoteRefusal>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        if !self.charge(1) {
            return Ok(Err(VoteRefusal::WorkLimit));
        }
        let source = match self.view.source(posting.witness().memory())? {
            Ok(source) => source,
            Err(reason) => return Ok(Err(reason)),
        };
        if source.ingested_at > self.at || weigher.weigh(&source, false)?.is_none() {
            return Ok(Err(VoteRefusal::OutsideTime));
        }
        if !self.matches_time(posting.assertion_time())? {
            return Ok(Err(VoteRefusal::OutsideTime));
        }
        if !self.charge(1) {
            return Ok(Err(VoteRefusal::WorkLimit));
        }
        let Some(statement) = self
            .rows
            .get(posting.fact_id().to_bytes())
            .map_err(storage)?
            .map(|row| row.value())
        else {
            return Ok(Err(VoteRefusal::MissingEvidence));
        };
        if !self.charge(1) {
            return Ok(Err(VoteRefusal::WorkLimit));
        }
        let text = match self.view.text(&source, keys)? {
            Ok(text) => text,
            Err(reason) => return Ok(Err(reason)),
        };
        let mut citation_visits = 0;
        let remaining = self.walk.entry_limit - self.walk.trace.visited;
        let path = self.view.event_path(
            posting,
            &statement,
            &source,
            &text,
            None,
            self.at,
            None,
            || {
                if citation_visits == remaining {
                    return false;
                }
                citation_visits += 1;
                true
            },
        )?;
        self.charge(citation_visits);
        match path {
            Ok(path) => {
                let names_cue_term = match &self.mode {
                    WalkMode::Structured => false,
                    WalkMode::RelevanceOnly(terms) => {
                        let witness = path.witness();
                        terms.matches(&text[witness.start() as usize..witness.end() as usize])
                    }
                };
                Ok(Ok(LivePosting {
                    path,
                    source,
                    names_cue_term,
                }))
            }
            Err(reason) => {
                if reason == VoteRefusal::WorkLimit {
                    self.walk.stop(OccurrenceRecallCap::Visited);
                }
                Ok(Err(reason))
            }
        }
    }

    /// Admits a live posting only on the cue's own evidence: the cue's slots
    /// when they resolve, otherwise a cue term in the posting's witness.
    fn cue_admission(
        &self,
        live: LivePosting,
    ) -> Result<(PostingAdmission, MemoryMetadata), VoteRefusal> {
        match &self.mode {
            WalkMode::Structured => match match_evidence_path(self.slots, &live.path) {
                VoteAdmission::Admitted(operands) => Ok((
                    PostingAdmission::Structured {
                        path: live.path,
                        operands,
                    },
                    live.source,
                )),
                VoteAdmission::Refused(reason) => Err(reason),
            },
            WalkMode::RelevanceOnly(_) if live.names_cue_term => Ok((
                PostingAdmission::RelevanceOnly(live.path.witness().memory_id()),
                live.source,
            )),
            WalkMode::RelevanceOnly(_) => Err(VoteRefusal::MissingEvidence),
        }
    }

    fn matches_time(&self, time: Option<EventPostingTime>) -> RecallResult<bool> {
        let Some(from) = self
            .slots
            .time()
            .resolved()
            .and_then(|time| time.event_from_unix_nanos)
        else {
            return Ok(true);
        };
        Ok(
            posted_time_matches(time, Some(TimePoint::Instant(i128::from(from))), None)
                .map_err(storage)?,
        )
    }

    fn stage(
        &mut self,
        passage: PassageVote,
        row: &MemoryMetadata,
        score: f64,
        promotion: Option<AssertionPromotion>,
    ) -> RecallResult<bool> {
        let id = row.memory_id();
        if let Some(prior) = self.walk.votes.get_mut(&id) {
            if score > prior.score {
                *prior = OccurrenceVote {
                    passage,
                    score,
                    promotion,
                };
            }
            return Ok(true);
        }
        if self.walk.votes.len() == self.candidate_limit {
            self.walk.stop(OccurrenceRecallCap::Candidates);
            return Ok(false);
        }
        let mut bytes = row.text_size as usize + EXCHANGE_MEMBER_BYTES;
        let mut exchange_text = if self.inputs.include_text {
            row.text_size as usize
        } else {
            0
        };
        for id in row.exchange_neighbours().into_iter().flatten() {
            if !self.charge(1) {
                return Ok(false);
            }
            if let Ok(neighbour) = self.view.source(id)? {
                if neighbour.subject() == row.subject() && neighbour.session_id == row.session_id {
                    bytes += EXCHANGE_MEMBER_BYTES;
                    if self.inputs.include_text {
                        bytes += neighbour.text_size as usize;
                        exchange_text += neighbour.text_size as usize;
                    }
                }
            }
        }
        bytes += exchange_text.min(MAX_EXCHANGE_TEXT_BYTES);
        if self.bytes + bytes > HYDRATION_BYTES {
            self.walk.stop(OccurrenceRecallCap::Hydration);
            return Ok(false);
        }
        self.bytes += bytes;
        self.walk.votes.insert(
            id,
            OccurrenceVote {
                passage,
                score,
                promotion,
            },
        );
        Ok(true)
    }

    fn scan(
        &mut self,
        lookup: EventLookup,
        mut visit: impl FnMut(&mut Self, EventPosting) -> RecallResult<bool>,
    ) -> RecallResult<()> {
        let mut resume = None;
        while self.ready()? {
            if self.walk.entry_limit - self.walk.trace.visited < 2 {
                self.walk.stop(OccurrenceRecallCap::Visited);
                break;
            }
            let page = event_postings(
                self.read.snapshot.txn,
                &lookup,
                EventProjection::Event,
                None,
                resume
                    .as_ref()
                    .map_or(EventPostingStart::First, EventPostingStart::Resume),
                2,
            )
            .map_err(storage)?;
            self.charge(page.visited);
            for posting in page.postings {
                if !visit(self, posting)? {
                    return Ok(());
                }
            }
            if page.complete {
                break;
            }
            let Some(next) = page.resume else {
                self.walk.stop(OccurrenceRecallCap::Visited);
                break;
            };
            resume = Some(next);
        }
        Ok(())
    }

    fn follow<K, F>(
        &mut self,
        seed: WalkSeed,
        score: f64,
        keys: &mut RecallKeys<'_, K, F>,
        weigher: &RecallWeigher,
    ) -> RecallResult<usize>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let mut entries = 0;
        let mut seen = HashSet::new();
        self.scan(seed.lookup(), |walk, posting| {
            if entries == walk.fanout {
                walk.walk.stop(OccurrenceRecallCap::Peers);
                return Ok(false);
            }
            entries += 1;
            walk.visit(seed, posting, score, &mut seen, keys, weigher)
        })?;
        Ok(entries)
    }

    /// Follows a bridge participant to the other memories about it. A
    /// participant with more postings than the walk's fanout cannot single
    /// out a neighbour, so it is passed over and the walk goes on.
    fn follow_bridge<K, F>(
        &mut self,
        seed: WalkSeed,
        score: f64,
        keys: &mut RecallKeys<'_, K, F>,
        weigher: &RecallWeigher,
    ) -> RecallResult<()>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let mut postings = Vec::with_capacity(self.fanout);
        let mut selective = true;
        self.scan(seed.lookup(), |walk, posting| {
            if postings.len() == walk.fanout {
                selective = false;
                return Ok(false);
            }
            postings.push(posting);
            Ok(true)
        })?;
        if !selective {
            record_vote(
                self.diagnostics.as_deref_mut(),
                LANE,
                Err(VoteRefusal::WorkLimit),
            );
            return Ok(());
        }
        let mut seen = HashSet::new();
        for posting in postings {
            if !self.ready()? || !self.visit(seed, posting, score, &mut seen, keys, weigher)? {
                break;
            }
        }
        Ok(())
    }

    /// Judges one posting reached from `seed` and stages its vote; reports
    /// whether the walk may go on.
    fn visit<K, F>(
        &mut self,
        seed: WalkSeed,
        posting: EventPosting,
        score: f64,
        seen: &mut HashSet<JudgedPosting>,
        keys: &mut RecallKeys<'_, K, F>,
        weigher: &RecallWeigher,
    ) -> RecallResult<bool>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        if !default_graph_vote(posting.qualifications()) {
            record_vote(
                self.diagnostics.as_deref_mut(),
                LANE,
                Err(VoteRefusal::NotLive),
            );
            return Ok(true);
        }
        let promotion = AssertionPromotion::from_posting(&posting)?;
        let assertion = promotion.map(|promotion| promotion.assertion.id());
        let key = (
            posting.event_id(),
            posting.fact_id(),
            posting.witness(),
            assertion,
        );
        let outcome = match seed.check(&posting) {
            Err(reason) => Err(reason),
            Ok(()) if !seen.insert(key) => Err(VoteRefusal::Duplicate),
            Ok(()) => self.check_posting(&posting, seed.bridges(), keys, weigher)?,
        };
        match outcome.and_then(|(admission, row)| admission.into_vote(seed).map(|vote| (vote, row)))
        {
            Ok((passage, row)) => {
                if !self.stage(passage, &row, score, promotion)? {
                    record_vote(
                        self.diagnostics.as_deref_mut(),
                        LANE,
                        Err(VoteRefusal::WorkLimit),
                    );
                }
            }
            Err(reason) => record_vote(self.diagnostics.as_deref_mut(), LANE, Err(reason)),
        }
        Ok(self.walk.first_stop.is_none())
    }

    fn follow_generic<K, F>(
        &mut self,
        entity: EntityId,
        peers_left: usize,
        score: f64,
        keys: &mut RecallKeys<'_, K, F>,
        weigher: &RecallWeigher,
    ) -> RecallResult<()>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        if !matches!(self.mode, WalkMode::RelevanceOnly(_)) || !self.ready()? {
            return Ok(());
        }
        let limit = peers_left.min(self.walk.entry_limit - self.walk.trace.visited);
        let rows = OccurrenceProjection::lookup(self.read.snapshot.txn, self.scope, entity, limit)
            .map_err(storage)?;
        let mut seen = HashSet::new();
        for (id, _) in rows {
            if !self.ready()? || !self.charge(1) {
                break;
            }
            if !seen.insert(id) {
                continue;
            }
            let source_id = id.memory_id();
            let Ok(source) = self.view.source(source_id)? else {
                continue;
            };
            if source.ingested_at > self.at || weigher.weigh(&source, false)?.is_none() {
                continue;
            }
            if !self.charge(1) {
                break;
            }
            let Ok(text) = self.view.text(&source, keys)? else {
                continue;
            };
            let subject_keys = keys.for_subject(self.read.context, source.subject())?;
            let table = SpaceAssertionTable::for_generation(
                self.identity,
                self.scope.namespace(),
                subject_keys,
            );
            let Some((assertion, time, recorded_at)) = table
                .read_for_occurrence(self.read.snapshot.txn, &source, id, &text)
                .map_err(storage)?
            else {
                continue;
            };
            let qualification = brain_core::nodes::relation::RelationQualification {
                polarity: assertion.polarity(),
                modality: assertion.modality(),
                recurrence: assertion.recurrence(),
            };
            if recorded_at > self.at
                || assertion.nested()
                || !qualification.is_default_traversable()
                || !self.matches_time(Some(time))?
            {
                continue;
            }
            let WalkMode::RelevanceOnly(terms) = &self.mode else {
                break;
            };
            if !terms.matches(assertion.text()) {
                continue;
            }
            let promotion = AssertionPromotion {
                assertion: PromotedAssertion { id, time },
                fact: None,
            };
            if !self.stage(
                PassageVote::RelevanceOnly(source_id),
                &source,
                score,
                Some(promotion),
            )? {
                break;
            }
        }
        Ok(())
    }

    fn seed_events<K, F>(
        &mut self,
        item: &FusedItem,
        matched_facts: &[StatementId],
        expand: bool,
        keys: &mut RecallKeys<'_, K, F>,
        weigher: &RecallWeigher,
    ) -> RecallResult<SeedReach>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let memory = memory_id_for_hydration(item.id)?;
        let named = self.cue_entities();
        let select_posting =
            !matched_facts.is_empty() || lexical::selects_assertion_posting(item, self.slots);
        let lower = self
            .slots
            .time()
            .resolved()
            .and_then(|time| time.event_from_unix_nanos)
            .map(|from| TimePoint::Instant(i128::from(from)));
        let mut reach = SeedReach::default();
        for &fact in matched_facts {
            if !self.ready()? || !self.charge(1) {
                return Ok(reach);
            }
            let Some((id, time)) = AssertionProjection::Statement(fact)
                .time_for_source(self.read.snapshot.txn, memory, |bounds| {
                    lower.is_none_or(|from| {
                        bounds
                            .is_some_and(|bounds| assertion_time_matches(bounds, Some(from), None))
                    })
                })
                .map_err(storage)?
            else {
                continue;
            };
            self.walk
                .lexical_promotions
                .entry(memory)
                .or_insert(AssertionPromotion {
                    assertion: PromotedAssertion { id, time },
                    fact: Some(fact),
                });
            if !expand {
                return Ok(reach);
            }
            break;
        }
        let mut read = 0;
        self.scan(EventLookup::Source(memory), |walk, posting| {
            if expand && read == RECORD_SEEDS {
                walk.walk
                    .trace
                    .cap
                    .get_or_insert(OccurrenceRecallCap::RecordSeeds);
                return Ok(false);
            }
            read += 1;
            walk.walk.trace.seeds += 1;
            let live = walk.live_posting(&posting, keys, weigher)?;
            if let (true, Ok(_)) = (
                expand && default_graph_vote(posting.qualifications()),
                &live,
            ) {
                for &(entity, _) in posting.participants() {
                    if !named.contains(&entity) && !reach.bridges.contains(&entity) {
                        reach.bridges.push(entity);
                    }
                }
            }
            match live.and_then(|live| walk.cue_admission(live)) {
                Ok(_) => {
                    if select_posting
                        && (matched_facts.is_empty() || matched_facts.contains(&posting.fact_id()))
                    {
                        if let Some(promotion) = AssertionPromotion::from_posting(&posting)? {
                            walk.walk
                                .lexical_promotions
                                .entry(memory)
                                .or_insert(promotion);
                            if !expand {
                                return Ok(false);
                            }
                        }
                    }
                    if expand
                        && default_graph_vote(posting.qualifications())
                        && !reach.events.contains(&posting.event_id())
                    {
                        reach.events.push(posting.event_id());
                    }
                }
                Err(reason) => record_vote(walk.diagnostics.as_deref_mut(), LANE, Err(reason)),
            }
            Ok(walk.walk.first_stop.is_none())
        })?;
        Ok(reach)
    }

    /// The entities the cue's subjects resolve to.
    fn cue_entities(&self) -> Vec<EntityId> {
        self.slots
            .subjects()
            .iter()
            .filter_map(|operand| operand.entity().resolved().copied())
            .collect()
    }
}

/// What a seed memory's own postings reach: the events it witnesses, and the
/// participants of those events the cue does not name, in posting order.
#[derive(Default)]
struct SeedReach {
    events: Vec<EventId>,
    bridges: Vec<EntityId>,
}

/// Whether `memory` is the source of an event assertion. An event-time bound
/// judges such a memory by its events; a memory without one is judged by when
/// it was said alone.
pub fn sources_events(txn: &redb::ReadTransaction, memory: MemoryId) -> RecallResult<bool> {
    let page = event_postings(
        txn,
        &EventLookup::Source(memory),
        EventProjection::Event,
        None,
        EventPostingStart::First,
        2,
    )
    .map_err(storage)?;
    Ok(!page.postings.is_empty())
}

pub struct OccurrenceRead<'a, 'snapshot> {
    view: EvidenceView<'a, 'snapshot>,
    identity: brain_storage::SpaceIdentity,
    scope: RowScope,
    read: RecallRead<'snapshot>,
    inputs: &'a ExactRecallInputs<'a>,
    cue: &'a WeightedCue,
    slots: &'a RecallSlots,
    deadline: Instant,
    graph_budget: Option<OperatorBudget>,
}

impl<'a, 'snapshot> OccurrenceRead<'a, 'snapshot> {
    pub fn new(
        resident: &'a ResidentSpaceUse,
        read: RecallRead<'snapshot>,
        (inputs, cue): (&'a ExactRecallInputs<'a>, &'a WeightedCue),
        slots: &'a RecallSlots,
        accepts: &'a dyn Fn(&MemoryMetadata) -> bool,
        deadline: Instant,
        graph_budget: Option<OperatorBudget>,
    ) -> Self {
        Self {
            view: EvidenceView::new(resident, read, inputs, accepts),
            identity: resident.identity(),
            scope: RowScope::new(resident.records.namespace, resident.identity().space()),
            read,
            inputs,
            cue,
            slots,
            deadline,
            graph_budget,
        }
    }
}

pub fn occurrence_walk<K, F>(
    input: OccurrenceRead<'_, '_>,
    seeds: &[FusedItem],
    matched_facts: &HashMap<MemoryId, Vec<StatementId>>,
    weigher: &RecallWeigher,
    keys: &mut RecallKeys<'_, K, F>,
    mut trace: Option<&mut RecallTraceSink>,
) -> RecallResult<OccurrenceWalk>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    let mut walk = OccurrenceWalk::default();
    let graph_budget = input.graph_budget.filter(|_| GRAPH_DEPTH != 0);
    let event_constrained = input
        .slots
        .time()
        .resolved()
        .is_some_and(|time| time.event_from_unix_nanos.is_some());
    if graph_budget.is_none() && !event_constrained && matched_facts.is_empty() {
        walk.first_stop = Some(OccurrenceStop::GraphDisabled);
        return Ok(walk);
    }
    if input.slots.filter() == RowPredicateSummary::Contradictory {
        walk.first_stop = Some(OccurrenceStop::FilteredOut);
        return Ok(walk);
    }
    let limits = graph_budget.map(|budget| GraphWalkLimits::new(budget, input.inputs.limits));
    let entry_limit = limits
        .as_ref()
        .map_or(input.inputs.limits.graph_edge_entries, |limits| {
            limits.edge_entries
        });
    walk.entry_limit = entry_limit.min(VISITS);
    let mode = if input.slots.has_structured_match() {
        WalkMode::Structured
    } else {
        record_relevance_mode(trace.as_deref_mut(), LANE, input.slots);
        if input.cue.is_empty() {
            return Ok(walk);
        }
        WalkMode::RelevanceOnly(input.cue.clone())
    };
    let fanout = limits.as_ref().map_or(0, |limits| limits.fanout.min(PEERS));
    if (graph_budget.is_some() && fanout == 0) || walk.entry_limit < 2 {
        walk.stop(if fanout == 0 {
            OccurrenceRecallCap::Peers
        } else {
            OccurrenceRecallCap::Visited
        });
        return Ok(walk);
    }
    let at = input
        .slots
        .time()
        .resolved()
        .and_then(|time| time.record_as_of_unix_nanos)
        .or(input.inputs.occurrence_as_of)
        .unwrap_or(if input.inputs.read_at_unix_nanos == 0 {
            u64::MAX
        } else {
            input.inputs.read_at_unix_nanos
        });
    let rows = brain_metadata::space_stats::statement_snapshot(input.read.snapshot.txn)
        .map_err(storage)?;
    let mut walker = Walker {
        view: input.view,
        identity: input.identity,
        scope: input.scope,
        read: input.read,
        rows,
        inputs: input.inputs,
        slots: input.slots,
        mode,
        deadline: input.deadline,
        at,
        fanout,
        candidate_limit: graph_budget.map_or(0, |budget| {
            (budget.candidates() as usize).min(OCCURRENCE_CANDIDATES)
        }),
        walk,
        bytes: 0,
        diagnostics: trace,
    };
    if graph_budget.is_none() {
        for item in seeds {
            if !walker.ready()? {
                break;
            }
            let memory = memory_id_for_hydration(item.id)?;
            let facts = matched_facts.get(&memory).map_or(&[][..], Vec::as_slice);
            if event_constrained || !facts.is_empty() {
                walker.seed_events(item, facts, false, keys, weigher)?;
            }
        }
        return Ok(walker.walk);
    }
    let max_seeds = GRAPH_SEEDS.min(JOIN_SEEDS);
    let memory_seeds = seeds.len().min(max_seeds.saturating_sub(1));
    let score = seeds.first().map_or_else(
        || 1.0 / (f64::from(crate::retrieval::fusion::DEFAULT_K) + 1.0),
        |item| item.fused_score,
    ) * 0.5;
    let mut entities = Vec::new();
    for (position, operand) in input.slots.subjects().iter().enumerate() {
        if !walker.ready()? || entities.len() == max_seeds - memory_seeds {
            break;
        }
        let entity = match &walker.mode {
            WalkMode::Structured => input
                .slots
                .resolved_operand(position)
                .map(|(entity, _, direction)| (entity, Some(direction))),
            WalkMode::RelevanceOnly(_) => operand.entity().resolved().map(|&entity| (entity, None)),
        };
        if let Some(key @ (entity, _)) = entity.filter(|key| !entities.contains(key)) {
            entities.push(key);
            let visited = walker.follow(
                WalkSeed::Entity {
                    operand: position,
                    entity,
                },
                score,
                keys,
                weigher,
            )?;
            walker.follow_generic(entity, walker.fanout - visited, score, keys, weigher)?;
        }
    }
    for item in seeds.iter().take(memory_seeds) {
        if !walker.ready()? {
            break;
        }
        let memory = memory_id_for_hydration(item.id)?;
        walker.walk.seed_memories.push(memory);
        let facts = matched_facts.get(&memory).map_or(&[][..], Vec::as_slice);
        let reach = walker.seed_events(item, facts, true, keys, weigher)?;
        for event in reach.events {
            walker.follow(
                WalkSeed::Memory {
                    source: memory,
                    event,
                },
                item.fused_score * 0.5,
                keys,
                weigher,
            )?;
        }
        for entity in reach.bridges {
            if !walker.ready()? {
                break;
            }
            walker.follow_bridge(
                WalkSeed::Bridge {
                    source: memory,
                    entity,
                },
                item.fused_score * 0.5,
                keys,
                weigher,
            )?;
        }
    }
    Ok(walker.walk)
}
