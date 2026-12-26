use brain_core::nodes::EventId;
use brain_core::time::TimePoint;
use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_metadata::statement::statement_get;
use brain_metadata::tables::entity_mention::{
    citations_of_entity_bounds, mentions_of_entity_bounds, mentions_of_memory_bounds,
    ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
};
use brain_metadata::tables::statement::STATEMENTS_BY_EVIDENCE_TABLE;
use brain_metadata::{
    event_postings, AssertionProjection, EventLookup, EventPosting, EventPostingStart,
    EventProjection, EventWitness, OccurrenceProjection, SpaceAssertionTable,
};
use brain_metadata::{EntityKeys, MentionPayload, MAX_OCCURRENCE_LOOKUP};
use brain_protocol::ops::memory::{
    RecallTraceHop, RecallTraceHopPath, RecallTraceLane, RecallTraceLaneBudget,
    RecallTraceOccurrence as OccurrenceRecallTrace,
    RecallTraceOccurrenceCap as OccurrenceRecallCap, RecallTraceStop, RecallTraceWork,
};

use crate::executor::{RecallTraceSink, TraceRow};
use crate::plan::recall::RecallSlots;
use crate::recall_limits::{GRAPH_DEPTH, HOP_SEEDS};
use crate::retrieval::filters::{assertion_time_matches, posted_time_matches};

use super::cue_terms::WeightedCue;
use super::gate::{
    match_evidence_path, record_vote, EvidenceView, LiveEvidencePath, MatchedOperands,
    VoteAdmission, VoteRefusal,
};
use super::hop::{hop, HopBinding, HopGraph, HopMemory, HopReach, HopSpelled, HOP_DEPTH};
use super::postings::LexicalTraversal;
use super::statements::{record_relevance_mode, PassageVote};
use super::*;
use crate::executor::stance::default_graph_vote;
use crate::executor::{statement_vector_cue, QuantizedVector, ResidentStatementVectors};

/// Postings of one seed memory the walk reads; a longer memory's later
/// postings are passed over and the walk goes on to the next seed.
const RECORD_SEEDS: usize = 4;
const JOIN_SEEDS: usize = 4;
const PEERS: usize = 8;
const VISITS: usize = 64;
const OCCURRENCE_CANDIDATES: usize = 256;
/// Entities one memory's bindings list for the hop, and spellings read per bridge.
const HOP_BINDINGS: usize = 64;
const HOP_SPELLINGS: usize = 8;
const HYDRATION_BYTES: usize = 16 * 1024;
/// The time kept before the deadline for one more graph read, until a read
/// has been measured.
pub const DEADLINE_RESERVE: Duration = Duration::from_millis(1);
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
    hop: HopReach,
}

/// One memory graph reach found: its strongest reach, the walk's vote and
/// the index of the hop path that reached it.
struct Reached {
    score: f64,
    vote: Option<OccurrenceVote>,
    path: Option<usize>,
}

/// Where a memory only graph reach found is placed: strictly below the
/// lowest lane candidate, so it can never reorder lane evidence.
#[derive(Clone, Copy)]
struct LanePlacement {
    floor: f64,
    top: f64,
}

impl LanePlacement {
    fn of(ranks: &[FusedItem]) -> Self {
        let unranked = 1.0 / (f64::from(crate::retrieval::fusion::DEFAULT_K) + 1.0);
        let scores = ranks.iter().map(|item| item.fused_score);
        Self {
            floor: scores.clone().reduce(f64::min).unwrap_or(unranked),
            top: scores.reduce(f64::max).unwrap_or(unranked),
        }
    }

    /// `reach` as a share of the strongest lane score, placed in the band
    /// below the floor.
    fn below_lanes(self, reach: f64) -> f64 {
        let share = if self.top > 0.0 {
            (reach / self.top).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.floor.next_down() * share
    }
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

    /// Folds what the walk and the hop reached into `ranks`. Reach never
    /// changes the score of a memory a lane found; it only records a `graph`
    /// contribution. A memory only reach found is admitted strictly below
    /// the lowest lane candidate, ordered among such memories by its reach.
    pub fn merge(
        mut self,
        ranks: &mut Vec<FusedItem>,
        candidate_limit: usize,
        mut trace: Option<&mut RecallTraceSink>,
    ) -> (OccurrenceRecallTrace, HashMap<MemoryId, AssertionPromotion>) {
        let hop = std::mem::take(&mut self.hop);
        let mut reached: HashMap<MemoryId, Reached> = HashMap::new();
        for (id, vote) in std::mem::take(&mut self.votes) {
            reached.insert(
                id,
                Reached {
                    score: vote.score,
                    vote: Some(vote),
                    path: None,
                },
            );
        }
        for (at, path) in hop.paths().iter().enumerate() {
            let entry = reached.entry(path.target).or_insert(Reached {
                score: path.path_score,
                vote: None,
                path: None,
            });
            entry.score = entry.score.max(path.path_score);
            entry.path.get_or_insert(at);
        }
        let mut admitted = vec![false; hop.paths().len()];
        if !reached.is_empty() {
            let mut reached: Vec<_> = reached.into_iter().collect();
            reached.sort_unstable_by(|(left_id, left), (right_id, right)| {
                right
                    .score
                    .total_cmp(&left.score)
                    .then_with(|| left_id.cmp(right_id))
            });
            let mut lane_found: HashMap<MemoryId, usize> = ranks
                .iter()
                .enumerate()
                .filter_map(|(at, item)| match item.id {
                    RankedItemId::Memory(id) => Some((id, at)),
                    _ => None,
                })
                .collect();
            let placement = LanePlacement::of(ranks);
            let mut capacity = candidate_limit
                .saturating_sub(ranks.len())
                .min(OCCURRENCE_CANDIDATES);
            self.trace.reached = reached.len();
            for (index, (id, reach)) in reached.into_iter().enumerate() {
                let contribution = RetrieverContribution {
                    retriever: Retriever::Graph,
                    rank: index as u32 + 1,
                    raw_score: reach.score as f32,
                };
                if let Some(&at) = lane_found.get(&id) {
                    ranks[at].contributing.push(contribution);
                } else if capacity == 0 {
                    self.stop(OccurrenceRecallCap::Candidates);
                    record_vote(trace.as_deref_mut(), LANE, Err(VoteRefusal::WorkLimit));
                    continue;
                } else {
                    capacity -= 1;
                    self.trace.admissions += 1;
                    if let Some(at) = reach.path {
                        admitted[at] = true;
                    }
                    lane_found.insert(id, ranks.len());
                    ranks.push(FusedItem {
                        id: RankedItemId::Memory(id),
                        fused_score: placement.below_lanes(reach.score),
                        contributing: vec![contribution],
                        rerank_score: None,
                    });
                }
                if let Some(vote) = reach.vote {
                    vote.passage.record(trace.as_deref_mut(), LANE);
                    if let Some(promotion) = vote.promotion {
                        self.lexical_promotions.insert(id, promotion);
                    }
                }
            }
            sort_by_fused_score(ranks);
        }
        self.trace.hop = RecallTraceHop {
            reads: hop.reads(),
            hubs_skipped: hop.hubs_skipped(),
            steps_rejected_by_witness: hop.witness_rejects(),
            paths: hop
                .paths()
                .iter()
                .zip(admitted)
                .map(|(path, admitted)| RecallTraceHopPath {
                    seed: path.seed.raw(),
                    r1: path.r1.statement().map(StatementId::to_bytes),
                    entity: path.entity.to_bytes(),
                    r2: path.r2.statement().map(StatementId::to_bytes),
                    target: path.target.raw(),
                    path_score: path.path_score,
                    depth: HOP_DEPTH,
                    admitted,
                })
                .collect(),
        };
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
    Entity { operand: usize, entity: EntityId },
    Memory { source: MemoryId, event: EventId },
}

impl WalkSeed {
    fn lookup(self) -> EventLookup {
        match self {
            Self::Entity { entity, .. } => EventLookup::Participant(entity, None),
            Self::Memory { event, .. } => EventLookup::Event(event),
        }
    }

    fn check(self, posting: &EventPosting) -> Result<(), VoteRefusal> {
        match self {
            Self::Entity { entity, .. }
                if !posting.participants().iter().any(|&(id, _)| id == entity) =>
            {
                Err(VoteRefusal::SubjectMismatch)
            }
            Self::Memory { event, .. } if event != posting.event_id() => {
                Err(VoteRefusal::MissingEvidence)
            }
            Self::Memory { source, .. } if source == posting.witness().memory() => {
                Err(VoteRefusal::Duplicate)
            }
            _ => Ok(()),
        }
    }

    fn admits(self, operands: MatchedOperands) -> bool {
        match self {
            Self::Entity { operand, .. } => operands.contains(operand),
            Self::Memory { .. } => true,
        }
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
}

impl PostingAdmission {
    fn into_vote(self, seed: WalkSeed) -> Result<PassageVote, VoteRefusal> {
        match self {
            Self::Structured { path, operands } if seed.admits(operands) => {
                Ok(PassageVote::Structured(path))
            }
            Self::Structured { .. } => Err(VoteRefusal::SubjectMismatch),
            Self::RelevanceOnly(source) => Ok(PassageVote::RelevanceOnly(source)),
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
    resident: &'a ResidentSpaceUse,
    accepts: &'a dyn Fn(&MemoryMetadata) -> bool,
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
            Ok(()) => self.check_posting(&posting, keys, weigher)?,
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

/// What a seed memory's own postings reach: the events it witnesses, in
/// posting order.
#[derive(Default)]
struct SeedReach {
    events: Vec<EventId>,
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
    resident: &'a ResidentSpaceUse,
    accepts: &'a dyn Fn(&MemoryMetadata) -> bool,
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
            resident,
            accepts,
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
        .or(input.inputs.record_as_of)
        .unwrap_or(if input.inputs.read_at_unix_nanos == 0 {
            u64::MAX
        } else {
            input.inputs.read_at_unix_nanos
        });
    let rows = brain_metadata::space_stats::statement_snapshot(input.read.snapshot.txn)
        .map_err(storage)?;
    let mut walker = Walker {
        view: input.view,
        resident: input.resident,
        accepts: input.accepts,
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
    let top = seeds.first().map_or_else(
        || 1.0 / (f64::from(crate::retrieval::fusion::DEFAULT_K) + 1.0),
        |item| item.fused_score,
    );
    let mut entities = Vec::new();
    for (position, operand) in input.slots.subjects().iter().enumerate() {
        if !walker.ready()? || entities.len() == max_seeds - memory_seeds {
            break;
        }
        let entity = match &walker.mode {
            WalkMode::Structured => input
                .slots
                .structured_operand(position)
                .map(|(entity, direction)| (entity, Some(direction))),
            WalkMode::RelevanceOnly(_) => operand.entity().resolved().map(|&entity| (entity, None)),
        };
        if let Some(key @ (entity, _)) = entity.filter(|key| !entities.contains(key)) {
            entities.push(key);
            let visited = walker.follow(
                WalkSeed::Entity {
                    operand: position,
                    entity,
                },
                top,
                keys,
                weigher,
            )?;
            walker.follow_generic(entity, walker.fanout - visited, top, keys, weigher)?;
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
                item.fused_score,
                keys,
                weigher,
            )?;
        }
    }
    let hop_seeds = seeds
        .iter()
        .take(HOP_SEEDS)
        .map(|item| Ok((memory_id_for_hydration(item.id)?, item.fused_score)))
        .collect::<RecallResult<Vec<_>>>()?;
    let cue_entities = walker.cue_entities();
    let similarity = input
        .inputs
        .statement_vectors
        .zip(input.inputs.vector)
        .and_then(|((vectors, width), (model, vector))| {
            Some(StatementSimilarity {
                vectors,
                cue: statement_vector_cue(vector, width)?,
                model,
            })
        });
    let mut graph = HopRead {
        names: input.inputs.inventory_keys,
        similarity,
        walker: &mut walker,
        keys,
        weigher,
    };
    // A cue with a relation chain is answered by the chain walk instead.
    if input.slots.chain().is_none() {
        walker.walk.hop = hop(&mut graph, &hop_seeds, &cue_entities)?;
    }
    Ok(walker.walk)
}

/// The cue's similarity to resident statement vectors.
struct StatementSimilarity<'a> {
    vectors: &'a ResidentStatementVectors,
    cue: QuantizedVector,
    model: [u8; 16],
}

/// The hop's reads over this recall's pinned snapshot: only memories the
/// recall may see, as of its read time.
struct HopRead<'w, 'a, 'snapshot, 'trace, 'k, K, F> {
    walker: &'w mut Walker<'a, 'snapshot, 'trace>,
    keys: &'w mut RecallKeys<'k, K, F>,
    weigher: &'w RecallWeigher,
    names: Option<&'a dyn EntityKeys>,
    similarity: Option<StatementSimilarity<'a>>,
}

impl<K, F> HopRead<'_, '_, '_, '_, '_, K, F>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    fn txn(&self) -> &redb::ReadTransaction {
        self.walker.read.snapshot.txn
    }

    /// The entities the memory's statements name, then the ones its mention
    /// index lists, at most [`HOP_BINDINGS`].
    fn bindings(&self, memory: MemoryId) -> RecallResult<Vec<(EntityId, HopBinding)>> {
        let scope = self.walker.scope;
        let mut statements = Vec::new();
        match self.txn().open_table(STATEMENTS_BY_EVIDENCE_TABLE) {
            Ok(table) => {
                let id = memory.to_be_bytes();
                let low = (scope.namespace_id, scope.space_id_bytes, id, [0; 16]);
                let high = (scope.namespace_id, scope.space_id_bytes, id, [0xff; 16]);
                for entry in table.range(low..=high).map_err(storage)? {
                    if statements.len() == HOP_BINDINGS {
                        break;
                    }
                    let (key, _) = entry.map_err(storage)?;
                    let Some(statement) =
                        statement_get(self.txn(), StatementId::from_bytes(key.value().3))
                            .map_err(storage)?
                            .filter(|statement| !statement.tombstoned)
                    else {
                        continue;
                    };
                    let subject = match statement.subject {
                        brain_core::SubjectRef::Entity(entity) => Some(entity),
                        _ => None,
                    };
                    let object = match statement.object {
                        brain_core::StatementObject::Entity(entity) => Some(entity),
                        _ => None,
                    };
                    statements.extend(
                        [subject, object]
                            .into_iter()
                            .flatten()
                            .map(|entity| (entity, statement.id)),
                    );
                }
            }
            Err(redb::TableError::TableDoesNotExist(_)) => {}
            Err(error) => return Err(storage(error).into()),
        }
        let ids: Vec<_> = statements.iter().map(|&(_, id)| id).collect();
        let similarities = self.similarity.as_ref().map_or_else(
            || vec![None; ids.len()],
            |cue| cue.vectors.similarities(&cue.cue, cue.model, &ids),
        );
        let mut bindings: Vec<_> = statements
            .into_iter()
            .zip(similarities)
            .map(|((entity, statement), similarity)| {
                (
                    entity,
                    HopBinding::Statement {
                        statement,
                        similarity,
                    },
                )
            })
            .collect();
        let index = self
            .txn()
            .open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)
            .map_err(storage)?;
        let (low, high) = mentions_of_memory_bounds(scope, memory);
        for entry in index.range(low..=high).map_err(storage)? {
            if bindings.len() >= HOP_BINDINGS {
                break;
            }
            let (key, _) = entry.map_err(storage)?;
            bindings.push((EntityId::from_bytes(key.value().3), HopBinding::Mention));
        }
        Ok(bindings)
    }

    /// The entity's stored spellings this recall can open, at most [`HOP_SPELLINGS`].
    fn spellings(&self, entity: EntityId) -> RecallResult<Vec<String>> {
        let Some(names) = self.names else {
            return Ok(Vec::new());
        };
        let table = self
            .txn()
            .open_table(ENTITY_MENTIONS_TABLE)
            .map_err(storage)?;
        let (low, high) = mentions_of_entity_bounds(self.walker.scope, entity);
        let mut spellings = Vec::new();
        for entry in table.range(low..=high).map_err(storage)? {
            if spellings.len() == HOP_SPELLINGS {
                break;
            }
            let (_, row) = entry.map_err(storage)?;
            let row = row.value();
            let Ok(plain) = names.open_mention(row.subject(), &row.aad(), row.sealed()) else {
                continue;
            };
            if let Ok(payload) = MentionPayload::decode(&plain) {
                if !spellings.contains(&payload.spelling) {
                    spellings.push(payload.spelling);
                }
            }
        }
        Ok(spellings)
    }
}

impl<K, F> HopGraph for HopRead<'_, '_, '_, '_, '_, K, F>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    type Error = QueryExecutionError;

    fn memory(&mut self, memory: MemoryId) -> RecallResult<Option<HopMemory>> {
        if !self.walker.ready()? {
            return Ok(None);
        }
        let Ok(source) = self.walker.view.source(memory)? else {
            return Ok(None);
        };
        if source.ingested_at > self.walker.at || self.weigher.weigh(&source, false)?.is_none() {
            return Ok(None);
        }
        let Ok(text) = self.walker.view.text(&source, self.keys)? else {
            return Ok(None);
        };
        Ok(Some(HopMemory::new(text, self.bindings(memory)?)))
    }

    fn mentions(&mut self, entity: EntityId, limit: usize) -> RecallResult<Vec<MemoryId>> {
        let mut found = Vec::new();
        if !self.walker.ready()? {
            return Ok(found);
        }
        let citations = self
            .txn()
            .open_table(ENTITY_MENTION_CITATIONS_TABLE)
            .map_err(storage)?;
        let (low, high) = citations_of_entity_bounds(self.walker.scope, entity);
        for entry in citations
            .range(low..=high)
            .map_err(storage)?
            .take(MAX_OCCURRENCE_LOOKUP)
        {
            if found.len() == limit {
                return Ok(found);
            }
            let (_, row) = entry.map_err(storage)?;
            let row = row.value();
            if !row.is_archived() && !found.contains(&row.memory_id()) {
                found.push(row.memory_id());
            }
        }
        let occurrences = OccurrenceProjection::lookup(
            self.txn(),
            self.walker.scope,
            entity,
            MAX_OCCURRENCE_LOOKUP,
        )
        .map_err(storage)?;
        for (assertion, _) in occurrences {
            if found.len() == limit {
                break;
            }
            if !found.contains(&assertion.memory_id()) {
                found.push(assertion.memory_id());
            }
        }
        Ok(found)
    }

    fn spelled(&mut self, entity: EntityId, limit: usize) -> RecallResult<HopSpelled> {
        if !self.walker.ready()? {
            return Ok(HopSpelled::default());
        }
        let spellings = self.spellings(entity)?;
        let terms: HashSet<String> = spellings
            .iter()
            .flat_map(|spelling| lexical_terms(spelling))
            .collect();
        if terms.is_empty() {
            return Ok(HopSpelled::new(spellings, Vec::new()));
        }
        let context = self.walker.read.context;
        let hits = self.walker.resident.lexical_candidates_checked(
            self.walker.read.snapshot.txn,
            self.walker.read.table,
            &terms,
            &self.walker.accepts,
            &mut *self.keys.fetch,
            LexicalTraversal::new(limit, || context.check().map_err(QueryExecutionError::from)),
        )?;
        let memories = hits
            .into_iter()
            .filter_map(|hit| match hit.id {
                RankedItemId::Memory(id) => Some(id),
                _ => None,
            })
            .collect();
        Ok(HopSpelled::new(spellings, memories))
    }
}

#[cfg(test)]
mod tests {
    use super::super::hop::HopPath;
    use super::*;

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(9, slot, 1)
    }

    fn lane(slot: u64, score: f64) -> FusedItem {
        FusedItem {
            id: RankedItemId::Memory(memory(slot)),
            fused_score: score,
            contributing: Vec::new(),
            rerank_score: None,
        }
    }

    fn vote(walk: &mut OccurrenceWalk, id: MemoryId, score: f64) {
        walk.votes.insert(
            id,
            OccurrenceVote {
                passage: PassageVote::RelevanceOnly(id),
                score,
                promotion: None,
            },
        );
    }

    fn path(seed: MemoryId, target: MemoryId, path_score: f64) -> HopPath {
        HopPath {
            seed,
            r1: HopBinding::Mention,
            entity: EntityId::from_bytes([7; 16]),
            r2: HopBinding::Mention,
            target,
            path_score,
        }
    }

    fn scores(ranks: &[FusedItem]) -> Vec<(MemoryId, f64)> {
        ranks
            .iter()
            .map(|item| (memory_id_for_hydration(item.id).unwrap(), item.fused_score))
            .collect()
    }

    /// Lane rankings of three unrelated spaces: clinic notes, depot logs,
    /// incident reports.
    fn domains() -> [Vec<FusedItem>; 3] {
        [
            vec![lane(1, 0.0952), lane(2, 0.0645), lane(3, 0.0323)],
            vec![
                lane(11, 0.0645),
                lane(12, 0.0640),
                lane(13, 0.0313),
                lane(14, 0.0303),
            ],
            vec![lane(21, 0.0323), lane(22, 0.0161)],
        ]
    }

    #[test]
    fn a_graph_reach_never_raises_a_candidate_another_lane_found() {
        for mut ranks in domains() {
            let before = scores(&ranks);
            let (top, last) = (before[0].0, before[before.len() - 1].0);
            let mut walk = OccurrenceWalk::default();
            vote(&mut walk, last, ranks[0].fused_score);
            walk.hop = HopReach::of_paths(vec![path(top, last, 0.09)]);
            let (trace, _) = walk.merge(&mut ranks, 100, None);
            assert_eq!(
                scores(&ranks),
                before,
                "lane scores and order are unchanged"
            );
            assert!(ranks
                .iter()
                .find(|item| item.id == RankedItemId::Memory(last))
                .unwrap()
                .contributing
                .iter()
                .any(|vote| vote.retriever == Retriever::Graph));
            assert_eq!(trace.admissions, 0);
            assert!(!trace.hop.paths[0].admitted);
        }
    }

    #[test]
    fn a_memory_only_the_graph_reaches_ranks_below_every_lane_candidate() {
        for mut ranks in domains() {
            let lanes = scores(&ranks);
            let floor = lanes
                .iter()
                .map(|&(_, score)| score)
                .fold(f64::MAX, f64::min);
            let seed = lanes[0];
            let mut walk = OccurrenceWalk::default();
            vote(&mut walk, memory(500), seed.1);
            walk.hop = HopReach::of_paths(vec![path(seed.0, memory(501), seed.1 * 0.9)]);
            let (trace, _) = walk.merge(&mut ranks, 100, None);
            let merged = scores(&ranks);
            assert_eq!(
                &merged[..lanes.len()],
                &lanes[..],
                "lane candidates keep the top"
            );
            for &(id, score) in &merged[lanes.len()..] {
                assert!(
                    score < floor && score < seed.1,
                    "{id:?} {score} below {floor}"
                );
                assert!(score > 0.0);
            }
            assert_eq!(trace.admissions, 2);
            assert!(trace.hop.paths[0].admitted);
        }
    }

    #[test]
    fn graph_lane_reports_its_candidates_in_candidate_count() {
        for mut ranks in domains() {
            let lanes = scores(&ranks);
            let mut walk = OccurrenceWalk::default();
            vote(&mut walk, lanes[1].0, lanes[0].1);
            walk.hop = HopReach::of_paths(vec![
                path(lanes[0].0, memory(700), 0.02),
                path(lanes[0].0, lanes[1].0, 0.01),
            ]);
            let (trace, _) = walk.merge(&mut ranks, 100, None);
            assert_eq!(
                trace.reached, 2,
                "one lane-found and one admitted memory reached"
            );
            assert_eq!(trace.admissions, 1);
        }
    }

    #[test]
    fn reach_never_inverts_lane_evidence() {
        for mut ranks in domains() {
            let lanes = scores(&ranks);
            let seeds: Vec<_> = lanes.iter().take(HOP_SEEDS).collect();
            let mut paths = Vec::new();
            for (n, &&(seed, score)) in seeds.iter().enumerate() {
                for k in 0..3_u64 {
                    let similarity = 1.0 - 0.3 * k as f64;
                    paths.push(path(
                        seed,
                        memory(900 + 10 * n as u64 + k),
                        score * similarity,
                    ));
                }
                paths.push(path(seed, lanes[lanes.len() - 1].0, score));
            }
            paths.sort_by(|left, right| right.path_score.total_cmp(&left.path_score));
            let walk = OccurrenceWalk {
                hop: HopReach::of_paths(paths.clone()),
                ..OccurrenceWalk::default()
            };
            walk.merge(&mut ranks, 100, None);
            let merged = scores(&ranks);
            assert_eq!(&merged[..lanes.len()], &lanes[..]);
            let admitted: Vec<_> = merged[lanes.len()..].iter().map(|&(id, _)| id).collect();
            let mut by_path: Vec<_> = paths
                .iter()
                .filter(|path| admitted.contains(&path.target))
                .map(|path| (path.path_score, path.target))
                .collect();
            by_path.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
            by_path.dedup_by_key(|(_, target)| *target);
            assert_eq!(
                admitted,
                by_path
                    .into_iter()
                    .map(|(_, target)| target)
                    .collect::<Vec<_>>(),
                "admitted memories follow their path scores"
            );
        }
    }
}
