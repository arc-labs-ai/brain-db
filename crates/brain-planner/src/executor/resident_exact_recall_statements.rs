use std::collections::VecDeque;

use std::collections::HashMap;

use crate::executor::claim_text::{
    authored_fact_text, claim_object_display, CitedClaim, ClaimLabels, EntityLabel,
    MatchedStatement, RelationClass, RelationLabel, StatedClaim, MAX_LABEL_CLASSES,
    MAX_LISTED_SOURCES,
};
use crate::executor::resident_exact_recall_sets::admitted_quotes;
use crate::executor::{member_sets, recall_sets, MemberListing, RecallSets, ResidentRecallRead};
use brain_metadata::{StepEnd, StepFar};
use brain_protocol::ops::memory::OccurrenceQuote;

use super::paths::WalkReport;
use crate::executor::{RecallTraceSink, TraceRow};
use crate::plan::recall::{
    AnswerRole, RecallSlots, RequiredProjection, StatementBucket, StatementKindBudgets,
    StatementWork,
};
use crate::query::{
    AnswerAtom, AnswerDisposition, CompleteAnswer, IdentityType, Scalar, ScalarType, Witness,
};
use brain_core::nodes::PropertyValues;
use brain_core::PredicateId;
use brain_core::{
    nodes::{
        assertion_derivation::AssertionId, statement::EvidenceSpan, Assertion, AssertionTimeBound,
        AssertionTimeBounds, Fallback,
    },
    time::TimePoint,
    StatementId, StatementObject, StatementValue,
};
use brain_index::tantivy_shard::retriever::LexicalDocumentKind;
use brain_index::{
    LexicalError, LexicalFilters, LexicalGenerationIdentity, LexicalQuery, LexicalRetrieverConfig,
    PinnedStatementTail, SpaceAddress,
};
use brain_metadata::entity::ops::entity_identity_get;
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::schema::predicate::{files_property, predicate_surface};
use brain_metadata::sets::{HoldsPredicate, MemberCurrency, SetReading};
use brain_metadata::statement::embed_text::bound_embed_text;
use brain_metadata::statement::resolve::polarity_from_byte;
use brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use brain_metadata::tables::entity_class::{
    classes_of_entity, ClassesByEntityKey, CLASSES_BY_ENTITY_TABLE,
};
use brain_metadata::tables::entity_mention::{
    citation_key_of_by_memory, mention_key_of_by_memory, MentionKeyError, MentionPayload,
    ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
};
use brain_metadata::tables::entity_type::{EntityTypeDefinition, ENTITY_TYPES_TABLE};
use brain_metadata::tables::statement::decode_object;
use brain_metadata::{
    event_postings, read_derived_search_document, AssertionProjection, DerivedDocumentKind,
    DerivedDocumentPath, EventLookup, EventPostingStart, EventProjection, SpaceAssertionTable,
    SpaceDerivationError,
};
use brain_protocol::ops::memory::{
    RecallTraceAdmission, RecallTraceClause, RecallTraceClauseKind, RecallTraceClauseOccurrence,
    RecallTraceDisposition, RecallTraceLane, RecallTraceLaneBudget, RecallTraceStatementBucket,
    RecallTraceStop, RecallTraceWork, TraceDocumentKind, TracePostingField,
};
use brain_protocol::ops::statement::CitedAssertionTime;

use super::cue_terms::WeightedCue;
use super::gate::{
    match_evidence_path, record_vote, EvidenceRoute, EvidenceView, LiveEvidencePath, VoteAdmission,
    VoteRefusal,
};

use super::*;

pub type StatementEvidencePair = (StatementId, MemoryId);

/// The tag of the lane that matches the cue against answered-question vectors.
pub const HYPE_LANE: &str = "hype";

pub enum PassageVote {
    Structured(LiveEvidencePath),
    RelevanceOnly(MemoryId),
}

impl PassageVote {
    pub fn record(&self, trace: Option<&mut RecallTraceSink>, lane: RecallTraceLane) {
        match self {
            Self::Structured(path) => record_vote(trace, lane, Ok(path)),
            Self::RelevanceOnly(source) => {
                if let Some(trace) = trace {
                    trace.record(TraceRow::Disposition(RecallTraceDisposition {
                        lane,
                        admission: RecallTraceAdmission::Admitted,
                        count: 1,
                        source_memory_id: Some(source.raw()),
                        document_id: None,
                        document_kind: None,
                        evidence: None,
                    }));
                }
            }
        }
    }
}

pub fn record_relevance_mode(
    trace: Option<&mut RecallTraceSink>,
    lane: RecallTraceLane,
    slots: &RecallSlots,
) {
    let Some(trace) = trace else {
        return;
    };
    let Some(unresolved) = slots.unresolved_slots() else {
        return;
    };
    for (missing, field) in [
        (unresolved.subject(), TracePostingField::Subject),
        (unresolved.relation(), TracePostingField::Predicate),
        (unresolved.direction(), TracePostingField::Role),
    ] {
        if missing {
            trace.record(TraceRow::Clause(RecallTraceClause {
                lane,
                field,
                occurrence: RecallTraceClauseOccurrence::Optional,
                kind: RecallTraceClauseKind::Filter,
                label: Some("relevance_only".into()),
            }));
        }
    }
}

/// The answered question that matched each source memory of a recall: the
/// best-ranked question of the most specific lane that matched it. The
/// answered-question vector lane (`hype`) comes first, then the
/// question-subject lane, then lexical matches on question text.
#[derive(Default)]
pub struct MatchedQuestions {
    by_memory: HashMap<MemoryId, (u8, StatementId)>,
}

impl MatchedQuestions {
    /// Adds the questions the lane tagged `tag` matched.
    pub fn add(&mut self, tag: &str, questions: HashMap<MemoryId, StatementId>) {
        let priority = match tag {
            HYPE_LANE => 0,
            crate::executor::QUESTION_SUBJECT_LANE => 1,
            _ => 2,
        };
        for (memory, question) in questions {
            let entry = self.by_memory.entry(memory).or_insert((priority, question));
            if priority < entry.0 {
                *entry = (priority, question);
            }
        }
    }

    /// The question document that matched `memory`, if any did.
    pub fn get(&self, memory: MemoryId) -> Option<StatementId> {
        self.by_memory.get(&memory).map(|&(_, question)| question)
    }
}

/// One fusion ranking over the source memories the statement scorers rank: a
/// memory holds one place, at the best rank any scorer gives it, however many
/// scorers or claims rank it. Equal ranks put the memory more scorers rank
/// first, then the lower id.
#[derive(Default)]
pub struct StatementRanking {
    sources: HashMap<MemoryId, StatementSourceRank>,
}

struct StatementSourceRank {
    best_rank: u32,
    scorers: usize,
    score: f32,
}

impl StatementRanking {
    /// Adds one scorer's ranking. A scorer ranks source memories only, at most
    /// once each, in rank order.
    pub fn add(&mut self, matches: Vec<RankedItem>) -> RecallResult<()> {
        if matches
            .iter()
            .any(|item| !matches!(item.id, RankedItemId::Memory(_)))
        {
            return Err(QueryExecutionError::InvalidRecallPlan);
        }
        for item in matches {
            let RankedItemId::Memory(memory) = item.id else {
                continue;
            };
            let source = self.sources.entry(memory).or_insert(StatementSourceRank {
                best_rank: item.rank,
                scorers: 0,
                score: item.score,
            });
            source.scorers += 1;
            if item.rank < source.best_rank {
                source.best_rank = item.rank;
                source.score = item.score;
            }
        }
        Ok(())
    }

    /// The merged ranking, one item per source memory, best first.
    pub fn into_ranked(self) -> Vec<RankedItem> {
        let mut sources: Vec<_> = self.sources.into_iter().collect();
        sources.sort_unstable_by_key(|(id, source)| {
            (source.best_rank, std::cmp::Reverse(source.scorers), *id)
        });
        sources
            .into_iter()
            .map(|(id, source)| RankedItem {
                id: RankedItemId::Memory(id),
                rank: source.best_rank,
                score: source.score,
                snippet: None,
            })
            .collect()
    }
}

#[derive(Default)]
pub struct StatementMatches {
    pub candidates_read: u64,
    pub ranked: Vec<RankedItem>,
    pub exhaustion: Option<StatementExhaustion>,
    by_memory: HashMap<MemoryId, Vec<StatementId>>,
    questions: HashMap<MemoryId, StatementId>,
    promotions: Vec<StatementEvidencePair>,
    support: Vec<StatementEvidencePair>,
}

impl StatementMatches {
    /// Takes the best-ranked answered question this lane matched per source memory.
    pub fn take_questions(&mut self) -> HashMap<MemoryId, StatementId> {
        std::mem::take(&mut self.questions)
    }

    /// Takes promotion and support pairs captured only when tracing is enabled.
    pub fn take_trace_pairs(&mut self) -> (Vec<StatementEvidencePair>, Vec<StatementEvidencePair>) {
        (
            std::mem::take(&mut self.promotions),
            std::mem::take(&mut self.support),
        )
    }

    /// Takes eligible statement IDs per cited memory in lane rank order.
    pub fn take_support(&mut self) -> HashMap<MemoryId, Vec<StatementId>> {
        std::mem::take(&mut self.by_memory)
    }

    fn record_support(&mut self, memory: MemoryId, fact: StatementId, capture_trace: bool) {
        let facts = self.by_memory.entry(memory).or_default();
        if !facts.contains(&fact) {
            facts.push(fact);
            if capture_trace && self.support.len() < TRACE_SAMPLE {
                self.support.push((fact, memory));
            }
        }
    }
}

fn index_error(error: impl std::fmt::Display) -> ResidentSpaceRecordsError {
    ResidentSpaceRecordsError::SearchIndex(error.to_string())
}

fn lexical_error(error: LexicalError) -> ResidentSpaceRecordsError {
    match error {
        LexicalError::Withdrawn { .. } => ResidentSpaceRecordsError::SearchWithdrawn(error),
        other => index_error(other),
    }
}

struct MentionReads {
    by_memory: redb::ReadOnlyTable<brain_metadata::tables::entity_mention::MentionByMemoryKey, ()>,
    rows: redb::ReadOnlyTable<
        brain_metadata::tables::entity_mention::MentionKey,
        brain_metadata::tables::entity_mention::EntityMentionRow,
    >,
    citations: redb::ReadOnlyTable<
        brain_metadata::tables::entity_mention::MentionCitationKey,
        brain_metadata::tables::entity_mention::MentionCitationRow,
    >,
}

impl MentionReads {
    fn open(txn: &redb::ReadTransaction) -> RecallResult<Self> {
        Ok(Self {
            by_memory: txn
                .open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)
                .map_err(index_error)?,
            rows: txn.open_table(ENTITY_MENTIONS_TABLE).map_err(index_error)?,
            citations: txn
                .open_table(ENTITY_MENTION_CITATIONS_TABLE)
                .map_err(index_error)?,
        })
    }

    fn name(
        &self,
        scope: RowScope,
        memory: MemoryId,
        entity: [u8; 16],
        keys: &(impl SubjectDataKeys + ?Sized),
    ) -> RecallResult<Option<String>> {
        let ns = scope.namespace_id;
        let space = scope.space_id_bytes;
        let memory = memory.to_be_bytes();
        let range = (ns, space, memory, entity, 0, [0; 16])
            ..=(ns, space, memory, entity, u64::MAX, [u8::MAX; 16]);
        let Some(entry) = self.by_memory.range(range).map_err(index_error)?.next() else {
            return Ok(None);
        };
        let (key, _) = entry.map_err(index_error)?;
        let key = key.value();
        let citation_key = citation_key_of_by_memory(key);
        let citation = self
            .citations
            .get(citation_key)
            .map_err(index_error)?
            .ok_or_else(|| index_error("statement mention citation missing"))?
            .value();
        if citation.key() != citation_key {
            return Err(index_error("statement mention citation key mismatch").into());
        }
        if citation.is_archived() {
            return Ok(None);
        }
        let key = mention_key_of_by_memory(key);
        let row = self
            .rows
            .get(key)
            .map_err(index_error)?
            .ok_or_else(|| index_error("statement mention missing"))?
            .value();
        if row.key() != key {
            return Err(index_error("statement mention key mismatch").into());
        }
        let plaintext = match keys.open_mention(row.subject(), &row.aad(), row.sealed()) {
            Ok(plaintext) => plaintext,
            // A mention the caller cannot open with its subject or space key supplies no authorized label, so omit the fact.
            Err(MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey) => return Ok(None),
            Err(error) => return Err(index_error(error).into()),
        };
        let payload = MentionPayload::decode(&plaintext).map_err(index_error)?;
        let (spelling, _) = payload.into_parts(row.first_seen_at());
        Ok(Some(spelling))
    }
}

#[derive(Clone, Copy)]
struct LexicalStatementScorer<'a> {
    retriever: &'a dyn LexicalRetriever,
    tail: &'a PinnedStatementTail,
    sessions: &'a [u64],
}

impl LexicalStatementScorer<'_> {
    fn lexical_query(&self, cue: &WeightedCue) -> Option<LexicalQuery> {
        if cue.is_empty() {
            return None;
        }
        Some(LexicalQuery {
            terms: cue.query_terms().to_vec(),
            filters: LexicalFilters {
                session_ids: self.sessions.to_vec(),
                ..LexicalFilters::default()
            },
            ..LexicalQuery::default()
        })
    }
}

/// The snapshot and key access shared by all statement scorers in this recall.
pub struct StatementScoreQuery<'a, 'snapshot> {
    cue: &'a str,
    terms: &'a WeightedCue,
    slots: &'a RecallSlots,
    record_time: u64,
    scope: RowScope,
    space: brain_core::SpaceId,
    budget: OperatorBudget,
    read: RecallRead<'snapshot>,
    keys: &'a mut dyn StatementKeys,
}

impl StatementScoreQuery<'_, '_> {
    pub fn cue(&self) -> &str {
        self.cue
    }
    /// The cue's slots, with the entities its subjects resolved to.
    pub fn slots(&self) -> &RecallSlots {
        self.slots
    }
    pub fn record_time(&self) -> u64 {
        self.record_time
    }
    pub fn scope(&self) -> RowScope {
        self.scope
    }
    pub fn budget(&self) -> OperatorBudget {
        self.budget
    }
    pub fn snapshot(&self) -> &redb::ReadTransaction {
        self.read.snapshot.txn
    }
    pub fn check(&self) -> Result<(), QueryExecutionError> {
        self.read.context.check().map_err(Into::into)
    }
    pub fn keys(
        &mut self,
        subject: Option<SubjectId>,
    ) -> Result<&dyn SubjectDataKeys, QueryExecutionError> {
        self.keys.for_statement_subject(self.read.context, subject)
    }
}

trait StatementKeys {
    fn for_statement_subject(
        &mut self,
        context: &ExecutionContext<'_>,
        subject: Option<SubjectId>,
    ) -> RecallResult<&dyn SubjectDataKeys>;
}

impl<K, F> StatementKeys for RecallKeys<'_, K, F>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    fn for_statement_subject(
        &mut self,
        context: &ExecutionContext<'_>,
        subject: Option<SubjectId>,
    ) -> RecallResult<&dyn SubjectDataKeys> {
        Ok(self.for_subject(context, subject)?)
    }
}

/// A derived document the statement search admitted: the durable document, the
/// source that owns it, its kind, and its rank and score among the documents of
/// the recall's snapshot.
#[derive(Clone, Copy, Debug)]
pub struct DerivedStatementHit {
    source: MemoryId,
    id: StatementId,
    kind: DerivedDocumentKind,
    rank: u32,
    score: f32,
}

impl DerivedStatementHit {
    pub fn new(
        source: MemoryId,
        id: StatementId,
        kind: DerivedDocumentKind,
        rank: u32,
        score: f32,
    ) -> Self {
        Self {
            source,
            id,
            kind,
            rank,
            score,
        }
    }
}

/// What a statement lane sees when a recall decides whether to admit it:
/// the cue's resolved slots and, when the recall reads a generation, that
/// generation's snapshot.
pub struct StatementLaneProbe<'a> {
    slots: &'a RecallSlots,
    generation: Option<(&'a redb::ReadTransaction, RowScope)>,
}

impl<'a> StatementLaneProbe<'a> {
    pub fn new(
        slots: &'a RecallSlots,
        generation: Option<(&'a redb::ReadTransaction, RowScope)>,
    ) -> Self {
        Self { slots, generation }
    }

    /// The cue's slots, with the entities its subjects resolved to.
    pub fn slots(&self) -> &RecallSlots {
        self.slots
    }

    /// The snapshot and scope of the generation the recall reads.
    pub fn generation(&self) -> Option<(&'a redb::ReadTransaction, RowScope)> {
        self.generation
    }
}

/// What kind of evidence binds a statement lane's candidates to the cue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionEvidence {
    /// A structural binding: the candidate is reached from an entity, alias,
    /// key or claim the cue resolves to, so it answers the cue's subject as
    /// exactly as a member claim does.
    Exact,
    /// An approximate match (vector closeness, term overlap): it ranks how
    /// alike the candidate is to the cue, never that it answers it.
    Similarity,
}

pub trait StatementScorer: Send + Sync {
    /// What binds this scorer's candidates to the cue. Approximate unless the
    /// scorer reaches its candidates only through a structural binding.
    fn evidence(&self) -> AdmissionEvidence {
        AdmissionEvidence::Similarity
    }

    fn score(
        &self,
        query: &mut StatementScoreQuery<'_, '_>,
    ) -> Result<Vec<RankedItem>, QueryExecutionError>;

    /// Whether the lane can contribute candidates to this recall. A lane that
    /// cannot takes no share of the statement allowance and runs no work.
    fn admits(&self, _probe: &StatementLaneProbe<'_>) -> Result<bool, QueryExecutionError> {
        Ok(true)
    }

    fn supports_facts(&self) -> bool {
        true
    }

    fn supports_documents(&self, _bucket: StatementBucket) -> bool {
        false
    }

    fn score_documents(
        &self,
        _bucket: StatementBucket,
        _query: &mut StatementScoreQuery<'_, '_>,
    ) -> Result<Vec<DerivedStatementHit>, QueryExecutionError> {
        Ok(Vec::new())
    }
}

impl StatementScorer for LexicalStatementScorer<'_> {
    fn score(&self, query: &mut StatementScoreQuery<'_, '_>) -> RecallResult<Vec<RankedItem>> {
        let Some(lexical) = self.lexical_query(query.terms) else {
            return Ok(Vec::new());
        };
        let owner = query.read.context.scope().identity();
        let identity = LexicalGenerationIdentity::new(
            *owner.namespace().as_bytes(),
            *owner.space().0.as_bytes(),
            *owner.generation().as_bytes(),
        )
        .map_err(index_error)?;
        let candidates = self
            .retriever
            .retrieve_facts(
                SpaceAddress::new(query.scope.namespace(), query.space),
                identity,
                &lexical,
                self.tail,
                &LexicalRetrieverConfig {
                    top_k: query.budget.candidates() as usize,
                    ..LexicalRetrieverConfig::default()
                },
            )
            .map_err(lexical_error)?;
        query.check()?;
        Ok(candidates)
    }

    fn supports_documents(&self, bucket: StatementBucket) -> bool {
        matches!(
            bucket,
            StatementBucket::OccurrencesAndRelationships | StatementBucket::GeneratedQuestions
        )
    }

    fn score_documents(
        &self,
        bucket: StatementBucket,
        query: &mut StatementScoreQuery<'_, '_>,
    ) -> RecallResult<Vec<DerivedStatementHit>> {
        let kinds: &[LexicalDocumentKind] = match bucket {
            StatementBucket::OccurrencesAndRelationships => &[
                LexicalDocumentKind::Occurrence,
                LexicalDocumentKind::Relationship,
            ],
            StatementBucket::GeneratedQuestions => &[LexicalDocumentKind::GeneratedQuestion],
            StatementBucket::Facts => return Ok(Vec::new()),
        };
        let Some(lexical) = self.lexical_query(query.terms) else {
            return Ok(Vec::new());
        };
        let owner = query.read.context.scope().identity();
        let identity = LexicalGenerationIdentity::new(
            *owner.namespace().as_bytes(),
            *owner.space().0.as_bytes(),
            *owner.generation().as_bytes(),
        )
        .map_err(index_error)?;
        query.check()?;
        let candidates = self
            .retriever
            .retrieve_derived_statements(
                SpaceAddress::new(query.scope.namespace(), query.space),
                identity,
                &lexical,
                kinds,
                self.tail,
                &LexicalRetrieverConfig {
                    top_k: query.budget.candidates() as usize,
                    ..LexicalRetrieverConfig::default()
                },
            )
            .map_err(lexical_error)?;
        query.check()?;
        Ok(candidates
            .into_iter()
            .map(|candidate| {
                let (source, id, kind, rank, score) = candidate.into_parts();
                let kind = match kind {
                    LexicalDocumentKind::Occurrence => DerivedDocumentKind::Occurrence,
                    LexicalDocumentKind::Relationship => DerivedDocumentKind::Relationship,
                    LexicalDocumentKind::GeneratedQuestion => {
                        DerivedDocumentKind::GeneratedQuestion
                    }
                };
                DerivedStatementHit::new(source, id, kind, rank, score)
            })
            .collect())
    }
}

enum Scorer<'a> {
    Lexical(LexicalStatementScorer<'a>),
    Custom(&'a dyn StatementScorer),
    Owned(std::sync::Arc<dyn StatementScorer>),
}

impl Scorer<'_> {
    fn scorer(&self) -> &dyn StatementScorer {
        match self {
            Self::Lexical(scorer) => scorer,
            Self::Custom(scorer) => *scorer,
            Self::Owned(scorer) => scorer.as_ref(),
        }
    }
}

pub struct StatementLane<'a> {
    scorer: Scorer<'a>,
    tag: &'static str,
    record_time: Option<u64>,
}

impl<'a> StatementLane<'a> {
    pub fn new(
        scorer: &'a dyn StatementScorer,
        tag: &'static str,
        record_time: Option<u64>,
    ) -> Self {
        Self {
            scorer: Scorer::Custom(scorer),
            tag,
            record_time,
        }
    }

    pub fn owned(
        scorer: std::sync::Arc<dyn StatementScorer>,
        tag: &'static str,
        record_time: Option<u64>,
    ) -> StatementLane<'static> {
        StatementLane {
            scorer: Scorer::Owned(scorer),
            tag,
            record_time,
        }
    }

    pub fn lexical(
        retriever: &'a dyn LexicalRetriever,
        tail: &'a PinnedStatementTail,
        sessions: &'a [u64],
        record_time: Option<u64>,
    ) -> Self {
        Self {
            scorer: Scorer::Lexical(LexicalStatementScorer {
                retriever,
                tail,
                sessions,
            }),
            tag: "lexical",
            record_time,
        }
    }

    pub fn tag(&self) -> &'static str {
        self.tag
    }
}

#[derive(Default)]
pub struct StatementLanes<'a> {
    lanes: Vec<StatementLane<'a>>,
}

impl<'a> StatementLanes<'a> {
    pub fn set_lexical(
        &mut self,
        retriever: &'a dyn LexicalRetriever,
        tail: &'a PinnedStatementTail,
        sessions: &'a [u64],
        record_time: Option<u64>,
    ) {
        let lane = StatementLane::lexical(retriever, tail, sessions, record_time);
        if let Some(existing) = self
            .lanes
            .iter_mut()
            .find(|existing| existing.tag() == lane.tag())
        {
            *existing = lane;
        } else {
            self.lanes.insert(0, lane);
        }
    }

    pub fn add(&mut self, lane: StatementLane<'a>) -> RecallResult<()> {
        if self
            .lanes
            .iter()
            .any(|existing| existing.tag() == lane.tag())
        {
            return Err(QueryExecutionError::InvalidRecallPlan);
        }
        enforce_ceiling(self.lanes.len() as u64 + 1, STATEMENT_CANDIDATES)?;
        self.lanes.push(lane);
        Ok(())
    }

    /// Shares the statement allowance among the lanes `probe` shows can
    /// contribute; every other lane is left out of the recall.
    pub fn admit(
        &self,
        budgets: StatementKindBudgets,
        probe: &StatementLaneProbe<'_>,
    ) -> RecallResult<Vec<AdmittedStatementLane<'_, 'a>>> {
        if self.lanes.is_empty() {
            return Err(QueryExecutionError::InvalidRecallPlan);
        }
        enforce_ceiling(self.lanes.len() as u64, STATEMENT_CANDIDATES)?;
        let mut eligible = Vec::with_capacity(self.lanes.len());
        for lane in &self.lanes {
            if lane.scorer.scorer().admits(probe)? {
                eligible.push(lane);
            }
        }
        let counts = BUCKETS
            .map(|bucket| eligible.iter().filter(|lane| lane.supports(bucket)).count() as u64);
        let demand = counts.map(|count| {
            if count == 0 {
                StatementWork::default()
            } else {
                budgets.total()
            }
        });
        let budgets = budgets.redistribute(demand[0], demand[1], demand[2]);
        let mut assigned = [0; BUCKETS.len()];
        Ok(eligible
            .into_iter()
            .filter_map(|lane| {
                let shares = std::array::from_fn(|index| {
                    let kind = BUCKETS[index];
                    if !lane.supports(kind) {
                        return 0;
                    }
                    let position = assigned[index];
                    assigned[index] += 1;
                    let count = counts[index];
                    let total = budgets.allowance(kind).candidates();
                    total / count + u64::from(position < total % count)
                });
                shares
                    .iter()
                    .any(|&share| share != 0)
                    .then_some(AdmittedStatementLane {
                        lane,
                        shares,
                        kinds: budgets,
                    })
            })
            .collect())
    }
}

const BUCKETS: [StatementBucket; 3] = [
    StatementBucket::Facts,
    StatementBucket::OccurrencesAndRelationships,
    StatementBucket::GeneratedQuestions,
];

impl StatementLane<'_> {
    fn supports(&self, bucket: StatementBucket) -> bool {
        let scorer = self.scorer.scorer();
        match bucket {
            StatementBucket::Facts => scorer.supports_facts(),
            _ => scorer.supports_documents(bucket),
        }
    }

    fn trace_lane(&self) -> RecallTraceLane {
        statement_trace_lane(self.tag)
    }
}

/// The trace lane that reports the statement lane tagged `tag`.
pub fn statement_trace_lane(tag: &str) -> RecallTraceLane {
    match tag {
        "statement_vector" => RecallTraceLane::StatementVector,
        HYPE_LANE | crate::executor::QUESTION_SUBJECT_LANE => RecallTraceLane::Hype,
        "subject" => RecallTraceLane::StatementSubject,
        _ => RecallTraceLane::StatementLexical,
    }
}

pub struct AdmittedStatementLane<'a, 'inputs> {
    lane: &'a StatementLane<'inputs>,
    shares: [u64; BUCKETS.len()],
    kinds: StatementKindBudgets,
}

impl AdmittedStatementLane<'_, '_> {
    pub fn budget(&self) -> OperatorBudget {
        let total = self.shares.iter().sum();
        OperatorBudget::new(total, total, 0, 0)
    }

    pub fn tag(&self) -> &'static str {
        self.lane.tag()
    }

    pub fn evidence(&self) -> AdmissionEvidence {
        self.lane.scorer.scorer().evidence()
    }
}

/// The first allowance that stopped statement retrieval or fact projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatementExhaustion {
    Candidates,
    EvidenceLookups,
    DecodedCitations,
    TextBytes,
}

impl StatementExhaustion {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Candidates => "candidates",
            Self::EvidenceLookups => "evidence_lookups",
            Self::DecodedCitations => "decoded_citations",
            Self::TextBytes => "text_bytes",
        }
    }
}

#[derive(Clone, Copy)]
enum Candidate {
    Fact(StatementId),
    Document(DerivedStatementHit),
}

impl Candidate {
    fn id(self) -> StatementId {
        match self {
            Self::Fact(id) => id,
            Self::Document(hit) => hit.id,
        }
    }

    fn source(self) -> Option<MemoryId> {
        match self {
            Self::Fact(_) => None,
            Self::Document(hit) => Some(hit.source),
        }
    }
}

struct PendingCandidate {
    address: Candidate,
    lane: usize,
    rank: u32,
    score: f32,
}

#[derive(Default)]
struct EvidenceAllowance {
    lookups: u64,
    citations: u64,
    first_stop: Option<StatementExhaustion>,
}

impl EvidenceAllowance {
    fn from_work(work: StatementWork) -> Self {
        Self {
            lookups: work.evidence_lookups(),
            citations: work.decoded_citations(),
            first_stop: None,
        }
    }

    fn charge_lookup(&mut self) -> bool {
        Self::charge(
            &mut self.lookups,
            &mut self.first_stop,
            StatementExhaustion::EvidenceLookups,
        )
    }

    fn charge_citation(&mut self) -> bool {
        Self::charge(
            &mut self.citations,
            &mut self.first_stop,
            StatementExhaustion::DecodedCitations,
        )
    }

    fn charge(
        remaining: &mut u64,
        first_stop: &mut Option<StatementExhaustion>,
        reason: StatementExhaustion,
    ) -> bool {
        let Some(next) = remaining.checked_sub(1) else {
            first_stop.get_or_insert(reason);
            return false;
        };
        *remaining = next;
        true
    }

    fn drain_to(&mut self, destination: &mut Self) {
        destination.lookups += std::mem::take(&mut self.lookups);
        destination.citations += std::mem::take(&mut self.citations);
    }
}

struct FactCitationScan<V> {
    first: Option<V>,
    refusal: VoteRefusal,
}

impl<V> FactCitationScan<V> {
    fn charge_lookup(&mut self, allowance: &mut EvidenceAllowance) -> bool {
        let admitted = allowance.charge_lookup();
        if !admitted {
            self.refusal = VoteRefusal::WorkLimit;
        }
        admitted
    }

    fn finish(self) -> Result<V, VoteRefusal> {
        self.first.ok_or(self.refusal)
    }
}

struct BucketRun {
    pending: VecDeque<PendingCandidate>,
    promoted: HashSet<(usize, MemoryId)>,
    seen: HashSet<(usize, Option<MemoryId>, StatementId)>,
    remaining: EvidenceAllowance,
    ceiling: StatementWork,
    charged_lookups: u64,
    charged_citations: u64,
    trace_lane: Option<RecallTraceLane>,
}

impl BucketRun {
    fn new(work: StatementWork) -> Self {
        Self {
            pending: VecDeque::new(),
            promoted: HashSet::new(),
            seen: HashSet::new(),
            remaining: EvidenceAllowance::from_work(work),
            ceiling: work,
            charged_lookups: 0,
            charged_citations: 0,
            trace_lane: None,
        }
    }

    fn run(
        &mut self,
        mut check: impl FnMut(
            &PendingCandidate,
            &mut EvidenceAllowance,
            bool,
            &mut HashSet<(usize, MemoryId)>,
        ) -> RecallResult<()>,
    ) -> RecallResult<()> {
        let before = (self.remaining.lookups, self.remaining.citations);
        while self.remaining.lookups != 0 && self.remaining.citations != 0 {
            let Some(candidate) = self.pending.pop_front() else {
                break;
            };
            let fresh = self.seen.insert((
                candidate.lane,
                candidate.address.source(),
                candidate.address.id(),
            ));
            check(&candidate, &mut self.remaining, fresh, &mut self.promoted)?;
        }
        if !self.pending.is_empty() {
            let stop = if self.remaining.lookups == 0 {
                StatementExhaustion::EvidenceLookups
            } else {
                StatementExhaustion::DecodedCitations
            };
            self.remaining.first_stop.get_or_insert(stop);
        }
        self.charged_lookups += before.0 - self.remaining.lookups;
        self.charged_citations += before.1 - self.remaining.citations;
        Ok(())
    }
}

/// Slots and evidence are read from the same admitted generation and overlay.
pub struct StatementMatchRead<'a, 'snapshot> {
    space: &'a ResidentSpaceUse,
    read: RecallRead<'snapshot>,
    inputs: &'a ExactRecallInputs<'a>,
    cue: &'a WeightedCue,
    slots: &'a RecallSlots,
    evidence: EvidenceView<'a, 'snapshot>,
    scope: RowScope,
}

struct CandidateRead<'a> {
    at: u64,
    admission: CandidateAdmission<'a>,
}

#[derive(Clone, Copy)]
enum CandidateAdmission<'a> {
    Structured(&'a RecallSlots),
    RelevanceOnly { terms: Option<&'a WeightedCue> },
}

impl CandidateAdmission<'_> {
    fn admit(self, path: LiveEvidencePath, text: &str) -> Result<PassageVote, VoteRefusal> {
        match self {
            Self::Structured(slots) => match match_evidence_path(slots, &path) {
                VoteAdmission::Admitted(_) => Ok(PassageVote::Structured(path)),
                VoteAdmission::Refused(reason) => Err(reason),
            },
            Self::RelevanceOnly { .. } => self.relevance(path.witness().memory_id(), text),
        }
    }

    fn relevance(self, source: MemoryId, text: &str) -> Result<PassageVote, VoteRefusal> {
        match self {
            Self::RelevanceOnly { terms } if terms.is_none_or(|terms| terms.matches(text)) => {
                Ok(PassageVote::RelevanceOnly(source))
            }
            _ => Err(VoteRefusal::MissingEvidence),
        }
    }
}

impl<'a, 'snapshot> StatementMatchRead<'a, 'snapshot> {
    pub fn new(
        space: &'a ResidentSpaceUse,
        read: RecallRead<'snapshot>,
        (inputs, cue): (&'a ExactRecallInputs<'a>, &'a WeightedCue),
        slots: &'a RecallSlots,
        accepts: &'a dyn Fn(&MemoryMetadata) -> bool,
    ) -> Self {
        Self {
            space,
            read,
            inputs,
            cue,
            slots,
            evidence: EvidenceView::new(space, read, accepts),
            scope: RowScope::new(space.records.namespace, space.identity().space()),
        }
    }

    fn record_time(&self, lane: &StatementLane<'_>) -> u64 {
        self.slots
            .time()
            .resolved()
            .and_then(|time| time.record_as_of_unix_nanos)
            .or(lane.record_time)
            .unwrap_or(if self.inputs.read_at_unix_nanos == 0 {
                u64::MAX
            } else {
                self.inputs.read_at_unix_nanos
            })
    }

    fn event_from(&self) -> Option<u64> {
        self.slots
            .time()
            .resolved()
            .and_then(|time| time.event_from_unix_nanos)
    }
}

pub fn statement_matches<K, F>(
    view: &StatementMatchRead<'_, '_>,
    admitted: &[AdmittedStatementLane<'_, '_>],
    keys: &mut RecallKeys<'_, K, F>,
    capture_trace: bool,
    mut trace: Option<&mut RecallTraceSink>,
) -> RecallResult<Vec<StatementMatches>>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    let mut results: Vec<_> = admitted
        .iter()
        .map(|_| StatementMatches::default())
        .collect();
    let Some(first) = admitted.first() else {
        return Ok(results);
    };
    if view.slots.filter() == RowPredicateSummary::Contradictory {
        return Ok(results);
    }
    let cue_terms = (!view.slots.has_structured_match()).then_some(view.cue);
    if let Some(terms) = &cue_terms {
        for lane in admitted {
            record_relevance_mode(trace.as_deref_mut(), lane.lane.trace_lane(), view.slots);
        }
        if terms.is_empty() {
            return Ok(results);
        }
    }
    let mut runs = BUCKETS.map(|bucket| BucketRun::new(first.kinds.allowance(bucket)));
    for (lane_at, admitted) in admitted.iter().enumerate() {
        let lane = admitted.lane;
        for ((kind, run), &share) in BUCKETS.into_iter().zip(&mut runs).zip(&admitted.shares) {
            if share == 0 {
                continue;
            }
            view.read.context.check()?;
            let trace_lane = lane.trace_lane();
            run.trace_lane.get_or_insert(trace_lane);
            let before = results[lane_at].candidates_read;
            let mut query = StatementScoreQuery {
                cue: view.inputs.cue,
                terms: view.cue,
                slots: view.slots,
                record_time: view.record_time(lane),
                scope: view.scope,
                space: view.space.identity().space(),
                budget: OperatorBudget::new(share, share, 0, 0),
                read: view.read,
                keys,
            };
            let mut add = |address, rank, score| {
                run.pending.push_back(PendingCandidate {
                    address,
                    lane: lane_at,
                    rank,
                    score,
                });
                results[lane_at].candidates_read += 1;
            };
            let scorer = lane.scorer.scorer();
            let limit = share as usize;
            let over = if kind == StatementBucket::Facts {
                let hits = scorer.score(&mut query)?;
                let over = hits.len() > limit;
                for hit in hits.into_iter().take(limit) {
                    let RankedItemId::Statement(id) = hit.id else {
                        return Err(QueryExecutionError::InvalidRecallPlan);
                    };
                    add(Candidate::Fact(id), hit.rank, hit.score);
                }
                over
            } else {
                let hits = scorer.score_documents(kind, &mut query)?;
                let over = hits.len() > limit;
                for hit in hits.into_iter().take(limit) {
                    if document_bucket(hit.kind) != kind {
                        return Err(QueryExecutionError::InvalidRecallPlan);
                    }
                    add(Candidate::Document(hit), hit.rank, hit.score);
                }
                over
            };
            if let Some(trace) = trace.as_deref_mut() {
                trace.record(TraceRow::Lane(RecallTraceLaneBudget {
                    lexical_fallback: None,
                    lane: trace_lane,
                    statement_bucket: Some(trace_bucket(kind)),
                    backend: None,
                    work: RecallTraceWork::Candidates,
                    ceiling: share,
                    consumed: results[lane_at].candidates_read - before,
                    first_stop: over.then_some(RecallTraceStop::CandidateLimit),
                }));
            }
            if over {
                results[lane_at]
                    .exhaustion
                    .get_or_insert(StatementExhaustion::Candidates);
            }
        }
    }
    if runs.iter().all(|run| run.pending.is_empty()) {
        return Ok(results);
    }
    for run in &mut runs {
        interleave_lanes(&mut run.pending);
    }
    let mut rankings = vec![Vec::new(); admitted.len()];
    let mut spare = EvidenceAllowance::default();
    for run in &mut runs {
        if run.pending.is_empty() {
            run.remaining.drain_to(&mut spare);
        }
    }
    for redistribute in [false, true] {
        for run in &mut runs {
            if run.pending.is_empty() {
                continue;
            }
            if redistribute {
                spare.drain_to(&mut run.remaining);
            }
            run.run(|candidate, allowance, fresh, promoted| {
                let lane = admitted[candidate.lane].lane;
                let trace_lane = lane.trace_lane();
                let result = &mut results[candidate.lane];
                let prior_stop = allowance.first_stop;
                let outcome = if fresh {
                    let admission = match cue_terms {
                        None => CandidateAdmission::Structured(view.slots),
                        Some(terms) => CandidateAdmission::RelevanceOnly {
                            terms: match (&lane.scorer, lane.trace_lane()) {
                                (Scorer::Lexical(_), _)
                                | (_, RecallTraceLane::StatementVector | RecallTraceLane::Hype) => {
                                    None
                                }
                                _ => Some(terms),
                            },
                        },
                    };
                    resolve_candidate(
                        view,
                        candidate.address,
                        CandidateRead {
                            at: view.record_time(lane),
                            admission,
                        },
                        keys,
                        allowance,
                        |memory, fact| result.record_support(memory, fact, capture_trace),
                    )?
                } else {
                    Err(VoteRefusal::Duplicate)
                };
                if allowance.first_stop != prior_stop {
                    result.exhaustion = result.exhaustion.or(allowance.first_stop);
                }
                let vote = match outcome {
                    Ok(vote) => vote,
                    Err(refusal) => {
                        if refusal == VoteRefusal::WorkLimit {
                            result.exhaustion = result.exhaustion.or(allowance.first_stop);
                        }
                        record_vote(trace.as_deref_mut(), trace_lane, Err(refusal));
                        return Ok(());
                    }
                };
                let memory = match &vote {
                    PassageVote::Structured(path) => {
                        let memory = path.witness().memory_id();
                        if let EvidenceRoute::Document { fact, .. }
                        | EvidenceRoute::Occurrence { fact, .. } = path.route()
                        {
                            result.record_support(memory, fact, capture_trace);
                        }
                        memory
                    }
                    PassageVote::RelevanceOnly(memory) => *memory,
                };
                if let Candidate::Document(hit) = candidate.address {
                    if hit.kind == DerivedDocumentKind::GeneratedQuestion {
                        result.questions.entry(memory).or_insert(hit.id);
                    }
                }
                if !promoted.insert((candidate.lane, memory)) {
                    record_vote(
                        trace.as_deref_mut(),
                        trace_lane,
                        Err(VoteRefusal::Duplicate),
                    );
                    return Ok(());
                }
                vote.record(trace.as_deref_mut(), trace_lane);
                if let (true, PassageVote::Structured(path)) = (
                    capture_trace && result.promotions.len() < TRACE_SAMPLE,
                    vote,
                ) {
                    if let EvidenceRoute::Fact(id) = path.route() {
                        result.promotions.push((id, memory));
                    }
                }
                rankings[candidate.lane].push((candidate.rank, memory, candidate.score));
                Ok(())
            })?;
            if let Some(stop) = run.remaining.first_stop {
                for candidate in &run.pending {
                    results[candidate.lane].exhaustion.get_or_insert(stop);
                }
            }
            if run.pending.is_empty() || redistribute {
                run.remaining.drain_to(&mut spare);
            }
        }
    }
    for (kind, run) in BUCKETS.into_iter().zip(&runs) {
        for candidate in &run.pending {
            record_vote(
                trace.as_deref_mut(),
                admitted[candidate.lane].lane.trace_lane(),
                Err(VoteRefusal::WorkLimit),
            );
        }
        if let (Some(trace), Some(lane)) = (trace.as_deref_mut(), run.trace_lane) {
            let statement_bucket = Some(trace_bucket(kind));
            for (work, ceiling, consumed, stop) in [
                (
                    RecallTraceWork::EvidenceLookups,
                    run.ceiling.evidence_lookups(),
                    run.charged_lookups,
                    StatementExhaustion::EvidenceLookups,
                ),
                (
                    RecallTraceWork::DecodedCitations,
                    run.ceiling.decoded_citations(),
                    run.charged_citations,
                    StatementExhaustion::DecodedCitations,
                ),
            ] {
                trace.record(TraceRow::Lane(RecallTraceLaneBudget {
                    lexical_fallback: None,
                    lane,
                    statement_bucket,
                    backend: None,
                    work,
                    ceiling: ceiling.max(consumed),
                    consumed,
                    first_stop: (run.remaining.first_stop == Some(stop))
                        .then_some(RecallTraceStop::EvidenceLimit),
                }));
            }
        }
    }
    for (result, mut ranking) in results.iter_mut().zip(rankings) {
        ranking.sort_by_key(|&(rank, id, _)| (rank, id));
        let mut seen = HashSet::new();
        for (_, memory, score) in ranking {
            if seen.insert(memory) {
                result.ranked.push(RankedItem {
                    id: RankedItemId::Memory(memory),
                    rank: result.ranked.len() as u32 + 1,
                    score,
                    snippet: None,
                });
            }
        }
    }
    Ok(results)
}

/// Orders a bucket's candidates by rank across its lanes: every lane's first
/// candidate is checked before any lane's second, so the bucket's shared
/// evidence allowance reaches each lane's best candidates however many
/// candidates another lane returned.
fn interleave_lanes(pending: &mut VecDeque<PendingCandidate>) {
    pending
        .make_contiguous()
        .sort_by_key(|candidate| (candidate.rank, candidate.lane));
}

fn trace_bucket(kind: StatementBucket) -> RecallTraceStatementBucket {
    match kind {
        StatementBucket::Facts => RecallTraceStatementBucket::Facts,
        StatementBucket::OccurrencesAndRelationships => {
            RecallTraceStatementBucket::OccurrenceAndRelationshipDocuments
        }
        StatementBucket::GeneratedQuestions => RecallTraceStatementBucket::GeneratedQuestions,
    }
}

fn document_bucket(kind: DerivedDocumentKind) -> StatementBucket {
    match kind {
        DerivedDocumentKind::GeneratedQuestion => StatementBucket::GeneratedQuestions,
        DerivedDocumentKind::Occurrence | DerivedDocumentKind::Relationship => {
            StatementBucket::OccurrencesAndRelationships
        }
    }
}

type AssertionProjectionRow = (AssertionId, Assertion, Option<AssertionTimeBounds>);

fn assertion_time_matches(bounds: Option<AssertionTimeBounds>, from: Option<u64>) -> bool {
    let Some(from) = from.map(i128::from) else {
        return true;
    };
    let Some(bounds) = bounds else {
        return false;
    };
    match bounds.end() {
        AssertionTimeBound::Known(TimePoint::Instant(end)) => end > from,
        AssertionTimeBound::Open => matches!(
            bounds.start(),
            AssertionTimeBound::Known(TimePoint::Instant(_))
        ),
        _ => false,
    }
}

fn check_projection(
    assertion: &Assertion,
    bounds: Option<AssertionTimeBounds>,
    from: Option<u64>,
) -> Result<(), VoteRefusal> {
    if assertion.nested() {
        return Err(VoteRefusal::NotVisible);
    }
    if !assertion_time_matches(bounds, from) {
        return Err(VoteRefusal::OutsideTime);
    }
    Ok(())
}

impl StatementMatchRead<'_, '_> {
    fn assertion_table<'a>(&self, keys: &'a dyn SubjectDataKeys) -> SpaceAssertionTable<'a> {
        SpaceAssertionTable::for_generation(self.space.identity(), self.scope.namespace(), keys)
    }
}

fn resolve_candidate<K, F>(
    view: &StatementMatchRead<'_, '_>,
    candidate: Candidate,
    read: CandidateRead<'_>,
    keys: &mut RecallKeys<'_, K, F>,
    allowance: &mut EvidenceAllowance,
    mut support: impl FnMut(MemoryId, StatementId),
) -> RecallResult<Result<PassageVote, VoteRefusal>>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    view.read.context.check()?;
    if !allowance.charge_lookup() {
        return Ok(Err(VoteRefusal::WorkLimit));
    }
    let CandidateRead { at, admission } = read;
    let Candidate::Document(hit) = candidate else {
        let id = candidate.id();
        let fact = match view.evidence.fact(id)? {
            Ok(fact) => fact,
            Err(reason) => return Ok(Err(reason)),
        };
        let mut scan = FactCitationScan {
            first: None,
            refusal: VoteRefusal::MissingEvidence,
        };
        let mut cited = HashSet::new();
        for citation in fact.citations() {
            if !allowance.charge_citation() {
                scan.refusal = VoteRefusal::WorkLimit;
                break;
            }
            if cited.contains(&citation.memory_id()) {
                continue;
            }
            let source = match view.evidence.source(citation.memory_id())? {
                Ok(source) => source,
                Err(reason) => {
                    scan.refusal = reason;
                    continue;
                }
            };
            let text = match view.evidence.text(&source, keys)? {
                Ok(text) => text,
                Err(reason) => {
                    scan.refusal = reason;
                    continue;
                }
            };
            if !scan.charge_lookup(allowance) {
                break;
            }
            let subject_keys = keys.for_subject(view.read.context, source.subject())?;
            let assertion: Option<AssertionProjectionRow> = view
                .assertion_table(subject_keys)
                .read_for_statement(view.read.snapshot.txn, &source, id, &text)
                .map_err(index_error)?;
            let claim = if let Some((_, assertion, bounds)) = &assertion {
                if let Err(reason) = check_projection(assertion, *bounds, view.event_from()) {
                    scan.refusal = reason;
                    continue;
                }
                let Some(claim) = CitedClaim::new(assertion, source.memory_id(), &text) else {
                    scan.refusal = VoteRefusal::MissingEvidence;
                    continue;
                };
                if (citation.start(), citation.end())
                    != (claim.witness().start(), claim.witness().end())
                {
                    continue;
                }
                claim.text()
            } else {
                if view.event_from().is_some() {
                    scan.refusal = VoteRefusal::OutsideTime;
                    continue;
                }
                let Some(quote) = text.get(citation.start() as usize..citation.end() as usize)
                else {
                    scan.refusal = VoteRefusal::MissingEvidence;
                    continue;
                };
                quote
            };
            match view
                .evidence
                .fact_path(&fact, citation, &source, &text, EvidenceRoute::Fact(id))?
                .and_then(|path| admission.admit(path, claim))
            {
                Ok(PassageVote::Structured(path)) => {
                    let memory = path.witness().memory_id();
                    cited.insert(memory);
                    support(memory, id);
                    scan.first.get_or_insert(PassageVote::Structured(path));
                }
                Ok(PassageVote::RelevanceOnly(memory)) => {
                    support(memory, id);
                    return Ok(Ok(PassageVote::RelevanceOnly(memory)));
                }
                Err(reason) => scan.refusal = reason,
            }
        }
        return Ok(scan.finish());
    };
    let source = match view.evidence.source(hit.source)? {
        Ok(source) => source,
        Err(reason) => return Ok(Err(reason)),
    };
    let source_keys = keys.for_subject(view.read.context, source.subject())?;
    let txn = view.read.snapshot.txn;
    let document = match read_derived_search_document(
        txn,
        view.space.identity(),
        view.scope,
        hit.source,
        hit.id,
        source.subject(),
        source_keys,
    ) {
        Ok(Some(document)) if document.kind() == hit.kind => document,
        Ok(_) => return Ok(Err(VoteRefusal::MissingEvidence)),
        Err(SpaceDerivationError::Seal(
            MentionKeyError::NoSubjectKey
            | MentionKeyError::NoSpaceKey
            | MentionKeyError::Unreadable
            | MentionKeyError::VariantMismatch,
        )) => {
            return Ok(Err(VoteRefusal::NotVisible));
        }
        Err(error) => return Err(index_error(error).into()),
    };
    if !allowance.charge_citation() {
        return Ok(Err(VoteRefusal::WorkLimit));
    }
    let text = match view.evidence.text(&source, keys)? {
        Ok(text) => text,
        Err(reason) => return Ok(Err(reason)),
    };
    let Some(witness) = document.span().in_memory(hit.source, &text) else {
        return Ok(Err(VoteRefusal::MissingEvidence));
    };
    if !allowance.charge_lookup() {
        return Ok(Err(VoteRefusal::WorkLimit));
    }
    let source_keys = keys.for_subject(view.read.context, source.subject())?;
    let assertion: Option<AssertionProjectionRow> = view
        .assertion_table(source_keys)
        .read_for_document(txn, &source, hit.id, &text)
        .map_err(index_error)?;
    let claim = if let Some((_, assertion, bounds)) = &assertion {
        if let Err(reason) = check_projection(assertion, *bounds, view.event_from()) {
            return Ok(Err(reason));
        }
        let Some(claim) = CitedClaim::new(assertion, hit.source, &text) else {
            return Ok(Err(VoteRefusal::MissingEvidence));
        };
        if claim.witness() != witness {
            return Ok(Err(VoteRefusal::MissingEvidence));
        }
        if matches!(
            assertion.fallback(),
            Fallback::Open | Fallback::Unstructured { .. }
        ) {
            return match admission {
                CandidateAdmission::Structured(_) => Ok(Ok(PassageVote::RelevanceOnly(hit.source))),
                CandidateAdmission::RelevanceOnly { .. } => {
                    Ok(admission.relevance(hit.source, claim.text()))
                }
            };
        }
        claim.text()
    } else {
        if view.event_from().is_some() {
            return Ok(Err(VoteRefusal::OutsideTime));
        }
        document.text()
    };
    if let DerivedDocumentPath::Relationship { relation } = document.path() {
        if !allowance.charge_lookup() {
            return Ok(Err(VoteRefusal::WorkLimit));
        }
        return match admission {
            CandidateAdmission::Structured(slots) => Ok(view
                .evidence
                .relationship_path(slots, &source, witness, relation, Some(hit.id))?
                .and_then(|path| admission.admit(path, claim))),
            CandidateAdmission::RelevanceOnly { .. } => Ok(view
                .evidence
                .relation_for_source(&source, witness, relation)?
                .map(|_| ())
                .and_then(|()| admission.relevance(hit.source, claim))),
        };
    }
    if let DerivedDocumentPath::Occurrence { event: Some(event) } = document.path() {
        let mut resume = None;
        let mut refusal = VoteRefusal::MissingEvidence;
        loop {
            if allowance.lookups < 2 {
                allowance
                    .first_stop
                    .get_or_insert(StatementExhaustion::EvidenceLookups);
                return Ok(Err(VoteRefusal::WorkLimit));
            }
            view.read.context.check()?;
            let page = event_postings(
                txn,
                &EventLookup::Event(event),
                EventProjection::Event,
                None,
                resume
                    .as_ref()
                    .map_or(EventPostingStart::First, EventPostingStart::Resume),
                2,
            )
            .map_err(index_error)?;
            allowance.lookups -= page.visited as u64;
            for posting in page.postings {
                let candidate = posting.witness();
                if candidate.memory() != hit.source
                    || candidate.start() >= witness.end()
                    || witness.start() >= candidate.end()
                    || (!document.facts().is_empty()
                        && !document.facts().contains(&posting.fact_id()))
                {
                    continue;
                }
                if !allowance.charge_lookup() {
                    return Ok(Err(VoteRefusal::WorkLimit));
                }
                match view
                    .evidence
                    .event_path(&posting, &source, &text, Some(hit.id), at, None, || {
                        allowance.charge_citation()
                    })?
                    .and_then(|path| admission.admit(path, claim))
                {
                    Ok(vote) => return Ok(Ok(vote)),
                    Err(reason) => refusal = reason,
                }
            }
            if page.complete {
                return Ok(Err(refusal));
            }
            let Some(next) = page.resume else {
                return Ok(Err(VoteRefusal::MissingEvidence));
            };
            resume = Some(next);
        }
    }
    if document.facts().is_empty() {
        // A generated question is relevance evidence for its source: the cue
        // matched a question the source answers, whatever slots the cue binds.
        return Ok(match (document.kind(), admission) {
            (DerivedDocumentKind::GeneratedQuestion, CandidateAdmission::Structured(_)) => {
                Ok(PassageVote::RelevanceOnly(hit.source))
            }
            _ => admission.relevance(hit.source, claim),
        });
    }
    let kind = match document.kind() {
        DerivedDocumentKind::Occurrence => TraceDocumentKind::Occurrence,
        DerivedDocumentKind::GeneratedQuestion => TraceDocumentKind::GeneratedQuestion,
        DerivedDocumentKind::Relationship => unreachable!("relationship path handled above"),
    };
    let mut refusal = VoteRefusal::MissingEvidence;
    for &id in document.facts() {
        if !allowance.charge_lookup() {
            return Ok(Err(VoteRefusal::WorkLimit));
        }
        let fact = match view.evidence.fact(id)? {
            Ok(fact) => fact,
            Err(reason) => {
                refusal = reason;
                continue;
            }
        };
        for citation in fact.citations() {
            if !allowance.charge_citation() {
                return Ok(Err(VoteRefusal::WorkLimit));
            }
            if citation.memory_id() != hit.source
                || citation.start() >= witness.end()
                || witness.start() >= citation.end()
            {
                continue;
            }
            let route = EvidenceRoute::Document {
                id: hit.id,
                kind,
                fact: id,
            };
            match view
                .evidence
                .fact_path(&fact, citation, &source, &text, route)?
                .and_then(|path| admission.admit(path, claim))
            {
                Ok(vote) => return Ok(Ok(vote)),
                Err(reason) => refusal = reason,
            }
        }
    }
    Ok(Err(refusal))
}

const MAX_MATCHED_STATEMENTS_PER_MEMORY: usize = 4;

/// Projects up to four distinct facts per memory in the supplied statement ID order.
pub struct StatementProjection<'a> {
    txn: &'a redb::ReadTransaction,
    read: &'a ResidentRecallRead<'a>,
    mentions: MentionReads,
}

impl<'a> StatementProjection<'a> {
    /// Opens the statement and mention tables in the recall snapshot.
    pub fn open(read: &'a ResidentRecallRead<'a>) -> RecallResult<Self> {
        let txn = read.transaction();
        Ok(Self {
            txn,
            read,
            mentions: MentionReads::open(txn)?,
        })
    }

    /// Checks capacity before rendering and charges accepted facts against the shared text allowance.
    /// The returned flag is true when that allowance stopped projection.
    pub fn project(
        &self,
        context: &ExecutionContext<'_>,
        assertions: &SpaceAssertionTable<'_>,
        source: (&MemoryMetadata, &str),
        keys: &impl SubjectDataKeys,
        ids: &[StatementId],
        text_allowance: &mut u64,
    ) -> RecallResult<(Vec<RenderedStatement>, bool)> {
        let (source, text) = source;
        project_facts(ids, text_allowance, |id| {
            context.check()?;
            let mut budget = self.read.cursor_budget(0, usize::MAX);
            let CursorItem::Claim(statement) = self
                .read
                .scoped()
                .claim(IndexKey::Source(source.memory_id()), id, None, &mut budget)
                .map_err(ResidentSpaceRecordsError::from)?
            else {
                return Ok(None);
            };
            let assertion = assertions
                .read_for_statement(self.txn, source, id, text)
                .map_err(index_error)?;
            render(
                self.txn,
                &self.mentions,
                source,
                text,
                statement.row(),
                keys,
                assertion,
            )
        })
    }
}

pub struct RenderedStatement {
    pub matched: MatchedStatement,
    pub time: Option<AssertionTimeBounds>,
    pub proof: Option<(AssertionId, EvidenceSpan)>,
}

fn project_facts(
    ids: &[StatementId],
    text_allowance: &mut u64,
    mut render: impl FnMut(StatementId) -> RecallResult<Option<RenderedStatement>>,
) -> RecallResult<(Vec<RenderedStatement>, bool)> {
    let mut seen = HashSet::new();
    let mut facts = Vec::new();
    for &id in ids {
        if facts.len() == MAX_MATCHED_STATEMENTS_PER_MEMORY {
            break;
        }
        if *text_allowance == 0 {
            return Ok((facts, true));
        }
        if !seen.insert(id) {
            continue;
        }
        if let Some(fact) = render(id)? {
            let bytes = (fact.matched.text.len() + fact.matched.subject.len()) as u64;
            let Some(remaining) = text_allowance.checked_sub(bytes) else {
                return Ok((facts, true));
            };
            *text_allowance = remaining;
            facts.push(fact);
        }
    }
    Ok((facts, false))
}

fn render(
    txn: &redb::ReadTransaction,
    mentions: &MentionReads,
    source: &MemoryMetadata,
    source_text: &str,
    statement: &StatementMetadata,
    keys: &impl SubjectDataKeys,
    assertion: Option<AssertionProjectionRow>,
) -> RecallResult<Option<RenderedStatement>> {
    let scope = RowScope::from_bytes(source.namespace_id, source.space_id_bytes);
    let memory = source.memory_id();
    if statement.subject_kind != 0 {
        return Ok(None);
    }
    let Some(subject) = mentions.name(scope, memory, statement.subject_entity_bytes, keys)? else {
        return Ok(None);
    };
    let polarity = polarity_from_byte(statement.polarity)
        .ok_or_else(|| index_error("invalid statement polarity"))?;
    let wire_polarity = brain_protocol::ops::statement::polarity_to_wire(polarity);
    if let Some((id, assertion, time)) = assertion {
        if assertion.nested() || matches!(assertion.fallback(), Fallback::Unstructured { .. }) {
            return Ok(None);
        }
        let Some(claim) = CitedClaim::new(&assertion, memory, source_text) else {
            return Ok(None);
        };
        let event_at_unix_nanos = time.and_then(|time| match (time.start(), time.end()) {
            (
                AssertionTimeBound::Known(TimePoint::Instant(start)),
                AssertionTimeBound::Known(TimePoint::Instant(end)),
            ) if start.checked_add(1) == Some(end) => u64::try_from(start).ok(),
            _ => None,
        });
        return Ok(Some(RenderedStatement {
            matched: MatchedStatement {
                statement: StatementId::from_bytes(statement.statement_id_bytes),
                text: bound_embed_text(claim.text(), claim.text().len()).to_owned(),
                subject,
                event_at_unix_nanos,
                polarity: wire_polarity,
            },
            time,
            proof: Some((id, claim.witness())),
        }));
    }
    let predicate = predicate_get(txn, PredicateId::from(statement.predicate_id))
        .map_err(index_error)?
        .ok_or_else(|| index_error("statement predicate missing"))?;
    let object = decode_object(&statement.object_blob)
        .ok_or_else(|| index_error("invalid statement object"))?;
    let (mut object_label, entity) = claim_object_display(&object);
    if let Some(entity) = entity {
        let Some(name) = mentions.name(scope, memory, entity.to_bytes(), keys)? else {
            return Ok(None);
        };
        object_label = name;
    }
    let name = predicate
        .name
        .rsplit_once(':')
        .map_or(predicate.name.as_str(), |(_, name)| name);
    let predicate_label = name.replace('_', " ");
    let mut text = authored_fact_text(&subject, &predicate_label, &object_label, polarity);
    text.truncate(bound_embed_text(&text, text.len()).len());
    Ok(Some(RenderedStatement {
        matched: MatchedStatement {
            statement: StatementId::from_bytes(statement.statement_id_bytes),
            text,
            subject,
            event_at_unix_nanos: statement.event_at_unix_nanos,
            polarity: wire_polarity,
        },
        time: None,
        proof: None,
    }))
}

/// What the claims and sets of one recall state, read over the recall's
/// pinned snapshot as its reader may see them.
///
/// Reading them never fails a recall: a storage fault while describing the
/// hits' claims leaves every claim out, and one while reading sets leaves
/// every set out; [`RecallEvidence::omitted`] says which.
#[derive(Debug, Default)]
pub struct RecallEvidence {
    claims: HashMap<StatementId, StatedClaim>,
    sets: RecallSets,
    walk: Option<RecalledWalk>,
    checked_path: Option<CheckedRecallPath>,
    labels: ClaimLabels,
    omitted: EvidenceOmissions,
}

/// A complete, typed recall path whose claims and sources were delivered.
#[derive(Debug)]
pub struct CheckedRecallPath {
    edges: Vec<CheckedRecallEdge>,
}

impl CheckedRecallPath {
    #[must_use]
    pub fn edges(&self) -> &[CheckedRecallEdge] {
        &self.edges
    }

    fn from_answer(
        disposition: ResidentProofDisposition<'_>,
        evidence: &RecallEvidence,
    ) -> Option<Self> {
        let ResidentProofDisposition::Answer(AnswerDisposition::Complete(
            CompleteAnswer::Single([answer]),
            certified,
        )) = disposition
        else {
            return None;
        };
        if certified.intent().projection() != RequiredProjection::Path {
            return None;
        }
        let proof = certified.proofs().first()?;
        let derivation = proof.derivation();
        if !derivation.reductions().is_empty() {
            return None;
        }
        let edges = derivation.occurrences().iter().filter_map(|occurrence| {
            let roles = occurrence.roles();
            let witnesses = || {
                occurrence
                    .witnesses()
                    .iter()
                    .map(|witness| witness.coordinate())
            };
            if Self::is_qualifier(roles, witnesses()) {
                return None;
            }
            Some(evidence.checked_edge(roles, witnesses()))
        });
        Self::from_edges(edges, answer, evidence)
    }

    /// Class membership contributes entity witnesses and no declared edge roles.
    fn is_qualifier(
        roles: &[(AnswerRole, Scalar)],
        mut witnesses: impl Iterator<Item = Witness>,
    ) -> bool {
        roles
            .iter()
            .all(|(role, _)| matches!(role, AnswerRole::Field(_)))
            && witnesses
                .next()
                .is_some_and(|witness| witness.row().kind == IdentityType::Entity)
            && witnesses.all(|witness| witness.row().kind == IdentityType::Entity)
    }

    fn from_edges(
        edges: impl IntoIterator<Item = Option<CheckedRecallEdge>>,
        answer: &AnswerAtom,
        evidence: &RecallEvidence,
    ) -> Option<Self> {
        let mut path = Vec::<CheckedRecallEdge>::new();
        for edge in edges {
            let edge = edge?;
            if path.len() == brain_protocol::MAX_PATH_EDGES
                || path
                    .last()
                    .is_some_and(|prior| prior.to_entity != Some(edge.from))
            {
                return None;
            }
            path.push(edge);
        }
        let terminal = path.last()?;
        let matches = match (terminal.to_entity, answer) {
            (Some(to), AnswerAtom::Scalar(Scalar::Identity(IdentityType::Entity, entity))) => {
                to.to_bytes() == *entity
            }
            (Some(to), AnswerAtom::Object(StatementObject::Entity(entity))) => to == *entity,
            (None, AnswerAtom::Object(value)) => evidence
                .claim(terminal.statement)
                .is_some_and(|claim| &claim.value == value),
            _ => false,
        };
        matches.then_some(Self { edges: path })
    }
}

/// A checked path occurrence, oriented by its bound entry and exit roles.
#[derive(Clone, Copy, Debug)]
pub struct CheckedRecallEdge {
    statement: StatementId,
    from: EntityId,
    to_entity: Option<EntityId>,
    end: StepEnd,
    memory: MemoryId,
}

impl CheckedRecallEdge {
    pub const fn statement(&self) -> StatementId {
        self.statement
    }

    pub const fn from(&self) -> EntityId {
        self.from
    }

    /// No entity for a terminal literal stated by the forward claim.
    pub const fn to_entity(self) -> Option<EntityId> {
        self.to_entity
    }

    pub const fn end(&self) -> StepEnd {
        self.end
    }

    pub const fn memory(&self) -> MemoryId {
        self.memory
    }
}

/// A recall's graph walk with what its paths state: each edge's claim in
/// [`RecallEvidence::claim`], its relation and entities in
/// [`RecallEvidence::labels`], and a quote of each evidence memory the
/// reader may read.
#[derive(Debug)]
pub struct RecalledWalk {
    report: WalkReport,
    on_page: usize,
    quotes: HashMap<MemoryId, OccurrenceQuote>,
}

impl RecalledWalk {
    /// `report`, whose answer path placed `on_page` of its reserved
    /// memories on the page.
    #[must_use]
    pub fn new(report: WalkReport, on_page: usize) -> Self {
        Self {
            report,
            on_page,
            quotes: HashMap::new(),
        }
    }

    #[must_use]
    pub fn report(&self) -> &WalkReport {
        &self.report
    }

    /// How many of the answer path's reserved memories the page holds.
    #[must_use]
    pub const fn on_page(&self) -> usize {
        self.on_page
    }

    /// The quote of an edge's evidence memory; `None` when the reader may not
    /// read it or the deadline left it unread.
    #[must_use]
    pub fn quote(&self, memory: MemoryId) -> Option<&OccurrenceQuote> {
        self.quotes.get(&memory)
    }
}

/// Which parts of a recall's evidence a fault left out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvidenceOmissions {
    pub claims: bool,
    pub sets: bool,
}

impl RecallEvidence {
    #[must_use]
    pub fn checked_path(&self) -> Option<&CheckedRecallPath> {
        self.checked_path.as_ref()
    }

    /// Withhold certification when the selected proof relies on a contested claim.
    /// Call before merging optional discovery claims.
    pub fn withhold_contested_proof(&mut self) -> bool {
        let contested = self
            .claims
            .values()
            .any(|claim| claim.currency == MemberCurrency::Contested);
        if contested {
            self.checked_path = None;
        }
        contested
    }

    fn checked_edge(
        &self,
        roles: &[(AnswerRole, Scalar)],
        witnesses: impl IntoIterator<Item = Witness>,
    ) -> Option<CheckedRecallEdge> {
        let role = |wanted| {
            roles
                .iter()
                .find_map(|(role, value)| (*role == wanted).then_some(value))
        };
        let entity = |role: &Scalar| match role {
            Scalar::Identity(IdentityType::Entity, id) => Some(Some(EntityId::from_bytes(*id))),
            Scalar::Null(ScalarType::Identity(IdentityType::Entity)) => Some(None),
            _ => None,
        };
        let from = entity(role(AnswerRole::Entry)?)??;
        let to_entity = entity(role(AnswerRole::Exit)?)?;
        let subject = entity(role(AnswerRole::Subject)?)??;
        let object = entity(role(AnswerRole::Object)?)?;
        let Scalar::Unsigned(predicate) = role(AnswerRole::Predicate)? else {
            return None;
        };
        let predicate = PredicateId::from(u32::try_from(*predicate).ok()?);
        let end = if from == subject && to_entity == object {
            StepEnd::Subject
        } else if Some(from) == object && to_entity == Some(subject) {
            StepEnd::Object
        } else {
            return None;
        };
        self.labels.relation(predicate)?;
        self.labels.entity(from)?;
        if let Some(to) = to_entity {
            self.labels.entity(to)?;
        }
        let mut best = None;
        for witness in witnesses {
            if witness.row().kind != IdentityType::Claim {
                continue;
            }
            let Some(source) = witness.source() else {
                continue;
            };
            let memory = MemoryId::from_be_bytes(source.id);
            let statement = StatementId::from_bytes(witness.row().id);
            let Some(claim) = self.claim(statement) else {
                continue;
            };
            let object_matches = match (&claim.value, object) {
                (StatementObject::Entity(value), Some(object)) => *value == object,
                (StatementObject::Value(StatementValue::Blob(_)), None) => false,
                (StatementObject::Value(_), None) => true,
                _ => false,
            };
            if claim.holder == Some(subject)
                && claim.predicate == predicate
                && object_matches
                && claim.sources.contains(&memory)
                && best
                    .as_ref()
                    .is_none_or(|(prior, _)| witness.compare_at_pin(*prior).is_lt())
            {
                best = Some((
                    witness,
                    CheckedRecallEdge {
                        statement,
                        from,
                        to_entity,
                        end,
                        memory,
                    },
                ));
            }
        }
        best.map(|(_, edge)| edge)
    }

    /// Describe each hit's matched statements, execute the aggregate `work`
    /// planned, list the recall's `members` and describe the paths of
    /// `walk`, over `read`. A walk whose claims a fault left unreadable is
    /// left out whole.
    pub fn read<'h>(
        read: &ResidentRecallRead<'_>,
        work: Option<(&RankedRecallWork, crate::query::QueryScope)>,
        hits: impl IntoIterator<Item = (&'h MemoryMetadata, &'h [MatchedStatement])>,
        walk: Option<RecalledWalk>,
        members: Vec<MemberListing>,
    ) -> Self {
        Self::default().with_optional(read, work, hits, walk, members)
    }

    pub fn with_optional<'h>(
        self,
        read: &ResidentRecallRead<'_>,
        work: Option<(&RankedRecallWork, crate::query::QueryScope)>,
        hits: impl IntoIterator<Item = (&'h MemoryMetadata, &'h [MatchedStatement])>,
        walk: Option<RecalledWalk>,
        members: Vec<MemberListing>,
    ) -> Self {
        let mut evidence = self;
        let mut reader = match EvidenceReader::open(read) {
            Ok(reader) => reader,
            Err(error) => {
                tracing::warn!(error = %error, "recall evidence unreadable; claims and sets omitted");
                evidence.omitted = EvidenceOmissions {
                    claims: true,
                    sets: !members.is_empty()
                        || work.is_some_and(|(work, _)| work.aggregate().is_some()),
                };
                return evidence;
            }
        };
        reader.labels = std::mem::take(&mut evidence.labels);
        let mut claims = HashMap::new();
        match reader.hit_claims(hits, &mut claims) {
            Ok(()) => {
                for (statement, claim) in claims {
                    evidence.claims.entry(statement).or_insert(claim);
                }
            }
            Err(error) => {
                tracing::warn!(error = %error, "recall claims unreadable; claims omitted");
                evidence.omitted.claims = true;
            }
        }
        if let Some((work, scope)) = work {
            match recall_sets(read, scope, work)
                .map_err(|error| QueryExecutionError::from(index_error(error)))
                .and_then(|sets| reader.set_labels(&sets).map(|()| sets))
            {
                Ok(sets) => evidence.sets = sets,
                Err(error) => {
                    tracing::warn!(error = %error, "recall sets unreadable; sets omitted");
                    evidence.omitted.sets = true;
                }
            }
        }
        if !members.is_empty() {
            match member_sets(read, members)
                .map_err(|error| QueryExecutionError::from(index_error(error)))
                .and_then(|sets| reader.set_labels(&sets).map(|()| sets))
            {
                Ok(sets) => evidence.sets.absorb(sets),
                Err(error) => {
                    tracing::warn!(error = %error, "recall member sets unreadable; sets omitted");
                    evidence.omitted.sets = true;
                }
            }
        }
        if let Some(mut walk) = walk {
            match reader.walk_claims(walk.report(), &mut evidence.claims) {
                Ok(quoted) => {
                    let anchors = quoted.iter().map(|&(memory, far)| {
                        (
                            memory,
                            far.and_then(|far| reader.labels.entity(far)?.name.as_deref()),
                        )
                    });
                    match admitted_quotes(read, anchors, read.deadline().expires_at()) {
                        Ok(quotes) => walk.quotes = quotes,
                        Err(error) => {
                            tracing::warn!(error = %error, "recall path quotes unreadable; quotes omitted");
                        }
                    }
                    evidence.walk = Some(walk);
                }
                Err(error) => {
                    tracing::warn!(error = %error, "recall paths unreadable; paths omitted");
                }
            }
        }
        evidence.labels = reader.labels;
        evidence
    }

    pub fn required(
        read: &ResidentRecallRead<'_>,
        hits: &mut [super::ResidentMemoryHit],
        proof: &ResidentProofRead<'_, '_, '_, ()>,
    ) -> RecallResult<Self> {
        let mut reader = EvidenceReader::open(read)?;
        let mut evidence = Self::default();
        let by_id: HashMap<_, _> = hits
            .iter()
            .enumerate()
            .map(|(at, hit)| (hit.row.memory_id(), at))
            .collect();
        let witnesses = proof
            .page_proofs()
            .flat_map(|proof| proof.coordinates().iter().copied())
            .filter(|witness| {
                witness.row().kind == IdentityType::Claim && witness.source().is_some()
            });
        for witness in witnesses {
            let source = witness
                .source()
                .ok_or(QueryExecutionError::InvalidRecallPlan)?;
            let memory = MemoryId::from_be_bytes(source.id);
            let index = *by_id
                .get(&memory)
                .ok_or(QueryExecutionError::InvalidRecallPlan)?;
            let hit = &mut hits[index];
            reader
                .labels
                .ordinals
                .insert(memory, hit.row.session_ordinal());
            let statement = StatementId::from_bytes(witness.row().id);
            if hit
                .matched_statements
                .iter()
                .any(|matched| matched.statement == statement)
            {
                continue;
            }
            if hit.matched_statements.len() >= brain_protocol::ops::memory::MAX_HIT_CLAIMS {
                return Err(QueryExecutionError::InvalidRecallPlan);
            }
            let claim = reopen_proof_claim(
                read.scoped(),
                witness.row(),
                Some(memory),
                &mut read.cursor_budget(0, usize::MAX),
            )
            .map_err(index_error)?;
            let mut claim = reader
                .describe_claim(claim, memory)?
                .ok_or(QueryExecutionError::InvalidRecallPlan)?;
            let subject = claim
                .holder
                .and_then(|holder| reader.labels.entity(holder))
                .and_then(|entity| entity.name.clone())
                .ok_or(QueryExecutionError::InvalidRecallPlan)?;
            let relation = reader
                .labels
                .relation(claim.predicate)
                .ok_or(QueryExecutionError::InvalidRecallPlan)?;
            let (mut object_label, object) = claim_object_display(&claim.value);
            if let Some(name) = object
                .and_then(|id| reader.labels.entity(id))
                .and_then(|entity| entity.name.as_ref())
            {
                object_label.clone_from(name);
            }
            let text = authored_fact_text(&subject, &relation.label, &object_label, claim.polarity);
            hit.matched_statements.push(MatchedStatement {
                statement,
                text,
                subject,
                event_at_unix_nanos: claim.event_at_unix_nanos,
                polarity: brain_protocol::ops::statement::polarity_to_wire(claim.polarity),
            });
            hit.statement_supported = true;
            // The displayed claim names the exact source selected by the proof.
            claim.sources.clear();
            claim.sources.push(memory);
            claim.source_count = 1;
            claim.assertion_times = reader.assertion_times(statement, [memory])?;
            if !claim.assertion_times.is_empty() {
                claim.event_at_unix_nanos = None;
            }
            evidence
                .claims
                .entry(statement)
                .and_modify(|held| {
                    if !held.sources.contains(&memory) {
                        held.sources.push(memory);
                        held.source_count += 1;
                        held.assertion_times.extend(
                            claim.assertion_times.iter().copied().take(
                                MAX_LISTED_SOURCES.saturating_sub(held.assertion_times.len()),
                            ),
                        );
                    }
                })
                .or_insert(claim);
        }
        evidence.labels = reader.labels;
        evidence.checked_path = CheckedRecallPath::from_answer(proof.disposition(), &evidence);
        Ok(evidence)
    }

    /// The recall's graph walk; `None` when it walked none.
    #[must_use]
    pub fn walk(&self) -> Option<&RecalledWalk> {
        self.walk.as_ref()
    }

    /// The structured claim of a matched statement; `None` when it was not
    /// described or is not in force at the read time.
    #[must_use]
    pub fn claim(&self, statement: StatementId) -> Option<&StatedClaim> {
        self.claims.get(&statement)
    }

    #[must_use]
    pub fn sets(&self) -> &RecallSets {
        &self.sets
    }

    #[must_use]
    pub fn labels(&self) -> &ClaimLabels {
        &self.labels
    }

    #[must_use]
    pub const fn omitted(&self) -> EvidenceOmissions {
        self.omitted
    }
}

/// Reads statements, labels and source admission for one recall, each label
/// and each memory's admission once.
/// The projector accepts the admitted coordinate carried by the row proof.
pub fn reopen_proof_claim(
    read: &brain_metadata::query_access::ScopedRead<'_>,
    row: crate::query::VersionedRow,
    citing: Option<MemoryId>,
    grant: &mut impl brain_metadata::query_access::ReadBudget,
) -> Result<brain_metadata::query_access::VisibleClaim, crate::query::PullError> {
    crate::query::claim_at_version(read, row, citing, grant)
}

struct EvidenceReader<'r, 'a> {
    read: &'r ResidentRecallRead<'a>,
    mentions: MentionReads,
    classes: redb::ReadOnlyTable<ClassesByEntityKey, ()>,
    types: redb::ReadOnlyTable<u32, EntityTypeDefinition>,
    holds: Option<HoldsPredicate>,
    labels: ClaimLabels,
    admitted: HashMap<MemoryId, bool>,
}

impl<'r, 'a> EvidenceReader<'r, 'a> {
    fn open(read: &'r ResidentRecallRead<'a>) -> RecallResult<Self> {
        let txn = read.transaction();
        Ok(Self {
            read,
            mentions: MentionReads::open(txn)?,
            classes: txn
                .open_table(CLASSES_BY_ENTITY_TABLE)
                .map_err(index_error)?,
            types: txn.open_table(ENTITY_TYPES_TABLE).map_err(index_error)?,
            holds: HoldsPredicate::resolve(txn).map_err(index_error)?,
            labels: ClaimLabels::default(),
            admitted: HashMap::new(),
        })
    }

    fn hit_claims<'h>(
        &mut self,
        hits: impl IntoIterator<Item = (&'h MemoryMetadata, &'h [MatchedStatement])>,
        claims: &mut HashMap<StatementId, StatedClaim>,
    ) -> RecallResult<()> {
        for (row, matched) in hits {
            if matched.is_empty() {
                continue;
            }
            self.read.deadline().check()?;
            let memory = row.memory_id();
            self.admitted.insert(memory, true);
            self.labels.ordinals.insert(memory, row.session_ordinal());
            for statement in matched {
                if claims.contains_key(&statement.statement) {
                    continue;
                }
                if let Some(claim) = self.claim(statement.statement, memory)? {
                    claims.insert(statement.statement, claim);
                }
            }
        }
        Ok(())
    }

    /// Describe every edge of `report`'s paths, labelling each edge's
    /// entities as its first evidence memory, or else the path's first,
    /// spells them. Returns each evidence memory with the entity the edge
    /// reaches, in path order.
    fn walk_claims(
        &mut self,
        report: &WalkReport,
        claims: &mut HashMap<StatementId, StatedClaim>,
    ) -> RecallResult<Vec<(crate::query::VersionedRow, Option<EntityId>)>> {
        let mut quoted = Vec::new();
        for path in report.paths() {
            self.read.deadline().check()?;
            let cited = path
                .edges()
                .iter()
                .find_map(|edge| edge.evidence().first().copied());
            if let (Some(cited), true) = (cited, path.edges().is_empty()) {
                self.entity(path.anchor().entity(), cited)?;
            }
            for edge in path.edges() {
                self.relation(edge.predicate())?;
                let citing = edge.evidence().first().copied().or(cited);
                if let Some(citing) = citing {
                    self.entity(edge.from(), citing)?;
                    if let StepFar::Entity(entity) = edge.to() {
                        self.entity(*entity, citing)?;
                    }
                }
                if let (Some(citing), Some(statement)) = (
                    citing,
                    edge.statement().filter(|id| !claims.contains_key(id)),
                ) {
                    let proof = edge.proof().iter().find(|witness| {
                        witness
                            .source()
                            .is_some_and(|source| source.id == citing.to_be_bytes())
                    });
                    let claim = match proof {
                        Some(proof) => {
                            let visible = reopen_proof_claim(
                                self.read.scoped(),
                                proof.row(),
                                Some(citing),
                                &mut self.read.cursor_budget(0, usize::MAX),
                            )
                            .map_err(index_error)?;
                            self.describe_claim(visible, citing)?
                        }
                        None => self.claim(statement, citing)?,
                    };
                    if let Some(claim) = claim {
                        claims.insert(statement, claim);
                    }
                }
                let far = match edge.to() {
                    StepFar::Entity(entity) => Some(*entity),
                    StepFar::Value(_) => None,
                };
                quoted.extend(
                    edge.proof()
                        .iter()
                        .filter_map(|witness| witness.source().map(|source| (source, far))),
                );
            }
        }
        Ok(quoted)
    }

    /// `id` as stored, its labels named as `citing` spells them; `None` when
    /// it is gone or not in force at the read time.
    fn claim(&mut self, id: StatementId, citing: MemoryId) -> RecallResult<Option<StatedClaim>> {
        let mut budget = self.read.cursor_budget(0, usize::MAX);
        let CursorItem::Claim(visible) = self
            .read
            .scoped()
            .recorded_claim(IndexKey::Source(citing), id, None, &mut budget)
            .map_err(ResidentSpaceRecordsError::from)?
        else {
            return Ok(None);
        };
        self.describe_claim(visible, citing)
    }

    fn describe_claim(
        &mut self,
        visible: brain_metadata::query_access::VisibleClaim,
        citing: MemoryId,
    ) -> RecallResult<Option<StatedClaim>> {
        let brain_metadata::VersionRow::Statement(id) = visible.id().row() else {
            return Err(QueryExecutionError::InvalidRecallPlan);
        };
        let statement = visible
            .statement()
            .map_err(ResidentSpaceRecordsError::from)?;
        let Some(currency) = MemberCurrency::of(&statement, self.read.read_at()) else {
            return Ok(None);
        };
        let source_count = visible.evidence().count();
        let sources: Vec<_> = visible
            .evidence()
            .sample()
            .iter()
            .copied()
            .take(MAX_LISTED_SOURCES)
            .collect();
        for &source in visible.evidence().sample() {
            self.admits(source)?;
        }
        let assertion_times = self.assertion_times(id, sources.iter().copied())?;
        let event_at_unix_nanos = assertion_times
            .is_empty()
            .then_some(statement.event_at_unix_nanos)
            .flatten();
        let holder = statement.subject.as_entity();
        if let Some(holder) = holder {
            self.entity(holder, citing)?;
        }
        if let Some(value) = statement.object.as_entity() {
            self.entity(value, citing)?;
        }
        self.relation(statement.predicate)?;
        Ok(Some(StatedClaim {
            statement: id,
            holder,
            predicate: statement.predicate,
            value: statement.object,
            kind: statement.kind,
            polarity: statement.polarity,
            modality: statement.modality,
            stated_by: statement.stated_by,
            event_at_unix_nanos,
            assertion_times,
            currency,
            source_count,
            sources,
        }))
    }

    fn assertion_times(
        &self,
        id: StatementId,
        sources: impl IntoIterator<Item = MemoryId>,
    ) -> RecallResult<Vec<CitedAssertionTime>> {
        Ok(AssertionProjection::Statement(id)
            .cited_times(self.read.transaction(), sources, MAX_LISTED_SOURCES)
            .map_err(index_error)?
            .into_iter()
            .map(|witness| CitedAssertionTime {
                assertion_id: witness.assertion,
                citation: witness.citation,
                time: witness.time,
                recorded_at_unix_nanos: witness.recorded_at_unix_nanos,
            })
            .collect())
    }

    /// Label every holder, relation and value entity `sets` lists, each
    /// entity named as the first occurrence that cites it spells it, and read
    /// the session ordinal of every listed occurrence.
    fn set_labels(&mut self, sets: &RecallSets) -> RecallResult<()> {
        for set in sets.sets() {
            for reading in set.spans().iter().flat_map(|span| span.readings()) {
                match reading {
                    SetReading::Relation(senses) | SetReading::RelationOf(senses) => {
                        for sense in senses.senses() {
                            self.relation(*sense)?;
                        }
                    }
                    SetReading::Holds(holds) => self.relation(holds.id())?,
                    SetReading::Class(class) => {
                        if let Some(definition) =
                            self.types.get(class.raw()).map_err(index_error)?
                        {
                            self.labels.classes.insert(*class, definition.value().name);
                        }
                    }
                }
            }
            for member in set.members() {
                let Some(first) = member.occurrences.first().map(|o| o.memory) else {
                    continue;
                };
                self.entity(set.holder(), first)?;
                self.relation(member.predicate)?;
                if let Some(value) = member.value.as_entity() {
                    self.entity(value, first)?;
                }
                for occurrence in &member.occurrences {
                    self.admits(occurrence.memory)?;
                }
            }
        }
        Ok(())
    }

    /// Whether the reader is admitted to `memory`, recording its session
    /// ordinal when it is.
    fn admits(&mut self, memory: MemoryId) -> RecallResult<bool> {
        if let Some(&admitted) = self.admitted.get(&memory) {
            return Ok(admitted);
        }
        let row = self
            .read
            .source(memory)
            .map_err(ResidentSpaceRecordsError::from)?;
        if let Some(row) = &row {
            self.labels.ordinals.insert(memory, row.session_ordinal());
        }
        self.admitted.insert(memory, row.is_some());
        Ok(row.is_some())
    }

    /// Label `entity` once: its coarse kind, its first classes, and the
    /// spelling `memory` cites it by, read again from a later memory while no
    /// spelling was found.
    fn entity(&mut self, entity: EntityId, memory: MemoryId) -> RecallResult<()> {
        if self
            .labels
            .entities
            .get(&entity)
            .is_some_and(|label| label.name.is_some())
        {
            return Ok(());
        }
        let name = self.mentions.name(
            self.read.scope(),
            memory,
            entity.to_bytes(),
            self.read.entity_keys(),
        )?;
        if let Some(label) = self.labels.entities.get_mut(&entity) {
            label.name = name;
            return Ok(());
        }
        let txn = self.read.transaction();
        let kind = entity_identity_get(txn, entity)
            .map_err(index_error)?
            .and_then(|row| row.kind);
        let mut classes = Vec::new();
        for class in classes_of_entity(&self.classes, self.read.scope(), entity, MAX_LABEL_CLASSES)
            .map_err(index_error)?
        {
            if let Some(definition) = self.types.get(class.raw()).map_err(index_error)? {
                classes.push(definition.value().name);
            }
        }
        self.labels.entities.insert(
            entity,
            EntityLabel {
                name,
                kind,
                classes,
            },
        );
        Ok(())
    }

    fn relation(&mut self, predicate: PredicateId) -> RecallResult<()> {
        if self.labels.relations.contains_key(&predicate) {
            return Ok(());
        }
        let Some(stored) =
            predicate_get(self.read.transaction(), predicate).map_err(index_error)?
        else {
            return Ok(());
        };
        let class = if self.holds.is_some_and(|holds| holds.id() == predicate) {
            RelationClass::Holding
        } else if files_property(&stored) {
            RelationClass::Property(if stored.is_stateful {
                PropertyValues::One
            } else {
                PropertyValues::Many
            })
        } else if stored.namespace == SYSTEM_SCHEMA_NAMESPACE {
            RelationClass::Sense
        } else {
            RelationClass::Declared
        };
        self.labels.relations.insert(
            predicate,
            RelationLabel {
                label: predicate_surface(&stored.name).replace('_', " "),
                class,
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::fusion::{fuse_recall_rrf, FusedItem, DEFAULT_K};

    #[test]
    fn checked_recall_path_requires_delivered_claims_and_the_selected_terminal() {
        use crate::query::{QueryScope, RelationOccurrence, Var, VersionedRow};

        let space = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(1),
        )
        .unwrap();
        let scope = QueryScope::from_authorized(space);
        let row = |kind, id| VersionedRow {
            scope,
            kind,
            id,
            recorded_from: brain_metadata::RecordStamp::new(1, 1, 0),
        };
        let anchor = EntityId::from_bytes([1; 16]);
        let middle = EntityId::from_bytes([2; 16]);
        let first = StatementId::from_bytes([3; 16]);
        let second = StatementId::from_bytes([4; 16]);
        let first_source = MemoryId::pack(1, 7, 1);
        let second_source = MemoryId::pack(1, 8, 1);
        let predicate = PredicateId::from(5);
        let value = StatementObject::Value(StatementValue::Integer(17));
        let witness = |statement: StatementId, memory: MemoryId| {
            Witness::reference(
                RelationOccurrence(1),
                row(IdentityType::Claim, statement.to_bytes()),
                row(IdentityType::Memory, memory.to_be_bytes()),
            )
            .unwrap()
        };
        let claim = |statement, value, source| StatedClaim {
            statement,
            holder: Some(middle),
            predicate,
            value,
            kind: brain_core::StatementKind::Fact,
            polarity: brain_core::Polarity::Affirmed,
            modality: brain_core::ClaimModality::Actual,
            stated_by: None,
            event_at_unix_nanos: None,
            assertion_times: Vec::new(),
            currency: MemberCurrency::Current,
            source_count: 1,
            sources: vec![source],
        };
        let mut evidence = RecallEvidence::default();
        evidence
            .labels
            .entities
            .insert(anchor, EntityLabel::default());
        evidence
            .labels
            .entities
            .insert(middle, EntityLabel::default());
        evidence.labels.relations.insert(
            predicate,
            RelationLabel {
                label: "r".into(),
                class: RelationClass::Declared,
            },
        );
        evidence.claims.insert(
            first,
            claim(first, StatementObject::Entity(anchor), first_source),
        );
        evidence
            .claims
            .insert(second, claim(second, value.clone(), second_source));
        let entity = |id: EntityId| Scalar::Identity(IdentityType::Entity, id.to_bytes());
        let null = Scalar::Null(ScalarType::Identity(IdentityType::Entity));
        let predicate_value = Scalar::Unsigned(u64::from(predicate.raw()));
        let reverse = [
            (AnswerRole::Entry, entity(anchor)),
            (AnswerRole::Exit, entity(middle)),
            (AnswerRole::Subject, entity(middle)),
            (AnswerRole::Object, entity(anchor)),
            (AnswerRole::Predicate, predicate_value.clone()),
        ];
        let literal = [
            (AnswerRole::Entry, entity(middle)),
            (AnswerRole::Exit, null.clone()),
            (AnswerRole::Subject, entity(middle)),
            (AnswerRole::Object, null),
            (AnswerRole::Predicate, predicate_value),
        ];

        let qualifier = [(AnswerRole::Field(Var(9)), entity(middle))];
        let membership = Witness::stored(
            RelationOccurrence(3),
            row(IdentityType::Entity, middle.to_bytes()),
        );
        assert!(CheckedRecallPath::is_qualifier(
            &qualifier,
            [membership].into_iter()
        ));
        assert!(!CheckedRecallPath::is_qualifier(
            &qualifier,
            [witness(first, first_source)].into_iter()
        ));
        assert!(!CheckedRecallPath::is_qualifier(
            &qualifier,
            std::iter::empty()
        ));

        let first_edge = evidence
            .checked_edge(&reverse, [witness(first, first_source)])
            .unwrap();
        let last_edge = evidence
            .checked_edge(&literal, [witness(second, second_source)])
            .unwrap();
        let answer = AnswerAtom::Object(value);
        let path =
            CheckedRecallPath::from_edges([Some(first_edge), Some(last_edge)], &answer, &evidence)
                .unwrap();
        let [first_edge, last_edge] = path.edges() else {
            panic!("expected two checked edges");
        };
        assert_eq!(first_edge.end(), StepEnd::Object);
        assert_eq!(first_edge.from(), anchor);
        assert_eq!(first_edge.to_entity(), Some(middle));
        assert_eq!(first_edge.memory(), first_source);
        assert_eq!(last_edge.end(), StepEnd::Subject);
        assert_eq!(last_edge.to_entity(), None);
        assert_eq!(last_edge.memory(), second_source);
        assert!(evidence
            .checked_edge(&literal, [witness(second, first_source)])
            .is_none());
        assert!(
            CheckedRecallPath::from_edges([Some(*first_edge), None], &answer, &evidence).is_none()
        );
        assert!(CheckedRecallPath::from_edges(
            [Some(*last_edge), Some(*first_edge)],
            &answer,
            &evidence
        )
        .is_none());
        let wrong = AnswerAtom::Object(StatementObject::Value(StatementValue::Integer(18)));
        assert!(CheckedRecallPath::from_edges(
            [Some(*first_edge), Some(*last_edge)],
            &wrong,
            &evidence
        )
        .is_none());
        assert!(CheckedRecallPath::from_answer(
            ResidentProofDisposition::Answer(AnswerDisposition::Ambiguous(
                crate::query::AnswerAmbiguity::Values
            ),),
            &evidence,
        )
        .is_none());
    }

    #[test]
    fn checked_answer_projection_preserves_disputed_evidence_without_certification() {
        let entity = EntityId::from_bytes([1; 16]);
        let member = EntityId::from_bytes([2; 16]);
        let statement = StatementId::from_bytes([3; 16]);
        let source = MemoryId::pack(1, 4, 1);
        let mut evidence = RecallEvidence {
            checked_path: Some(CheckedRecallPath {
                edges: vec![CheckedRecallEdge {
                    statement,
                    from: entity,
                    to_entity: Some(member),
                    end: StepEnd::Subject,
                    memory: source,
                }],
            }),
            ..RecallEvidence::default()
        };
        let mut claim = StatedClaim {
            statement,
            holder: Some(entity),
            predicate: PredicateId::from(5),
            value: StatementObject::Entity(member),
            kind: brain_core::StatementKind::Fact,
            polarity: brain_core::Polarity::Affirmed,
            modality: brain_core::ClaimModality::Actual,
            stated_by: None,
            event_at_unix_nanos: None,
            assertion_times: Vec::new(),
            currency: MemberCurrency::Current,
            source_count: 1,
            sources: vec![source],
        };
        evidence.claims.insert(statement, claim.clone());
        assert!(!evidence.withhold_contested_proof());
        assert!(evidence.checked_path().is_some());

        claim.currency = MemberCurrency::Contested;
        evidence.claims.insert(statement, claim);
        assert!(evidence.withhold_contested_proof());
        assert!(evidence.checked_path().is_none());
        assert_eq!(
            evidence.claim(statement).unwrap().currency,
            MemberCurrency::Contested
        );
    }

    fn at_rank(memory: u64, rank: u32) -> RankedItem {
        RankedItem {
            id: RankedItemId::Memory(MemoryId::pack(1, memory, 1)),
            rank,
            score: 1.0,
            snippet: None,
        }
    }

    fn fused_of(fused: &[FusedItem], memory: u64) -> &FusedItem {
        let id = RankedItemId::Memory(MemoryId::pack(1, memory, 1));
        fused
            .iter()
            .find(|item| item.id == id)
            .expect("the memory is fused")
    }

    fn statement_votes(item: &FusedItem) -> usize {
        item.contributing
            .iter()
            .filter(|vote| vote.retriever == Retriever::Statement)
            .count()
    }

    #[test]
    fn a_memory_many_statement_scorers_rank_holds_one_vote_at_its_best_rank() {
        const CORROBORATED: u64 = 1;
        const SINGLE: u64 = 2;
        let mut ranking = StatementRanking::default();
        ranking
            .add(vec![at_rank(SINGLE, 1), at_rank(CORROBORATED, 2)])
            .unwrap();
        for _ in 0..3 {
            ranking.add(vec![at_rank(CORROBORATED, 2)]).unwrap();
        }

        let fused = fuse_recall_rrf(&[], &[], &ranking.into_ranked(), &[], DEFAULT_K);

        let corroborated = fused_of(&fused, CORROBORATED);
        let single = fused_of(&fused, SINGLE);
        assert_eq!(
            statement_votes(corroborated),
            1,
            "one vote however many scorers"
        );
        assert_eq!(statement_votes(single), 1);
        assert!((corroborated.fused_score - 1.0 / 32.0).abs() < f64::EPSILON);
        assert!((single.fused_score - 1.0 / 31.0).abs() < f64::EPSILON);
        assert_eq!(
            fused[0].id, single.id,
            "a scorer's first place outranks many scorers' second place"
        );
    }

    #[test]
    fn equal_best_ranks_put_the_memory_more_scorers_rank_first() {
        let mut ranking = StatementRanking::default();
        ranking.add(vec![at_rank(2, 1)]).unwrap();
        ranking.add(vec![at_rank(1, 1), at_rank(2, 3)]).unwrap();
        ranking.add(vec![at_rank(3, 4)]).unwrap();
        ranking.add(Vec::new()).unwrap();

        let ranked = ranking.into_ranked();

        let order: Vec<_> = ranked.iter().map(|item| (item.id, item.rank)).collect();
        let memory = |n| RankedItemId::Memory(MemoryId::pack(1, n, 1));
        assert_eq!(order, [(memory(2), 1), (memory(1), 1), (memory(3), 4)]);
    }

    #[test]
    fn a_memory_no_statement_scorer_ranks_keeps_its_passage_votes_unchanged() {
        const UNRELATED: u64 = 3;
        const CLAIMED: u64 = 4;
        let semantic = [at_rank(UNRELATED, 1), at_rank(CLAIMED, 5)];
        let lexical = [at_rank(UNRELATED, 2)];
        let mut ranking = StatementRanking::default();
        for _ in 0..4 {
            ranking.add(vec![at_rank(CLAIMED, 1)]).unwrap();
        }

        let fused = fuse_recall_rrf(&semantic, &lexical, &ranking.into_ranked(), &[], DEFAULT_K);

        let unrelated = fused_of(&fused, UNRELATED);
        assert_eq!(statement_votes(unrelated), 0);
        assert_eq!(
            unrelated
                .contributing
                .iter()
                .map(|vote| vote.retriever)
                .collect::<Vec<_>>(),
            [Retriever::Semantic, Retriever::Lexical]
        );
        assert!((unrelated.fused_score - (1.0 / 31.0 + 1.0 / 32.0)).abs() < f64::EPSILON);
        let claimed = fused_of(&fused, CLAIMED);
        assert_eq!(statement_votes(claimed), 1);
    }

    #[test]
    fn a_statement_scorer_ranking_anything_but_source_memories_is_refused() {
        let statement = RankedItem {
            id: RankedItemId::Statement(StatementId::from([7; 16])),
            rank: 1,
            score: 1.0,
            snippet: None,
        };
        let mut ranking = StatementRanking::default();
        assert!(ranking.add(vec![at_rank(1, 1), statement]).is_err());
        assert!(ranking.into_ranked().is_empty());
    }

    mod claim_count {
        use super::*;
        use proptest::prelude::*;

        fn scorer() -> impl Strategy<Value = Vec<(u64, u32)>> {
            proptest::collection::vec((0_u64..6, 1_u32..40), 0..8)
        }

        /// One scorer's ranking: each memory once, at its first rank.
        fn ranking(entries: &[(u64, u32)]) -> Vec<RankedItem> {
            let mut seen = Vec::new();
            let mut sorted = entries.to_vec();
            sorted.sort_unstable_by_key(|&(_, rank)| rank);
            sorted
                .into_iter()
                .filter(|(memory, _)| {
                    let fresh = !seen.contains(memory);
                    seen.push(*memory);
                    fresh
                })
                .map(|(memory, rank)| at_rank(memory, rank))
                .collect()
        }

        fn scores(
            scorers: &[Vec<(u64, u32)>],
            passages: &[RankedItem],
        ) -> Vec<(RankedItemId, f64, usize)> {
            let mut statements = StatementRanking::default();
            for entries in scorers {
                statements.add(ranking(entries)).unwrap();
            }
            let mut fused: Vec<_> =
                fuse_recall_rrf(passages, &[], &statements.into_ranked(), &[], DEFAULT_K)
                    .into_iter()
                    .map(|item| (item.id, item.fused_score, statement_votes(&item)))
                    .collect();
            fused.sort_by_key(|(id, _, _)| format!("{id:?}"));
            fused
        }

        proptest! {
            /// A memory's fused score, and so its rank, does not grow with
            /// how many claims or scorers rank it: more rankings of a memory
            /// no better than its best leave every score unchanged, and a
            /// memory holds at most one statement vote.
            #[test]
            fn a_memorys_rank_does_not_grow_with_the_claims_it_holds(
                scorers in proptest::collection::vec(scorer(), 1..5),
                passages in scorer(),
                memory in 0_u64..6,
                extra in proptest::collection::vec(0_u32..40, 1..6),
            ) {
                let passages = ranking(&passages);
                let before = scores(&scorers, &passages);
                prop_assert!(before.iter().all(|(_, _, votes)| *votes <= 1));
                let best = scorers
                    .iter()
                    .flat_map(|entries| ranking(entries))
                    .filter(|item| item.id == at_rank(memory, 1).id)
                    .map(|item| item.rank)
                    .min();
                let Some(best) = best else {
                    return Ok(());
                };
                let mut more = scorers.clone();
                for offset in extra {
                    more.push(vec![(memory, best + offset)]);
                }
                let after = scores(&more, &passages);
                prop_assert_eq!(before.len(), after.len());
                for ((id, score, _), (other, again, votes)) in before.iter().zip(&after) {
                    prop_assert_eq!(id, other);
                    prop_assert!((score - again).abs() < 1e-12, "{id:?}: {score} -> {again}");
                    prop_assert!(*votes <= 1);
                }
            }
        }
    }

    struct UnusedScorer;

    impl StatementScorer for UnusedScorer {
        fn score(&self, _: &mut StatementScoreQuery<'_, '_>) -> RecallResult<Vec<RankedItem>> {
            unreachable!("admission does not score candidates")
        }
    }

    #[test]
    fn statement_evidence_allowance_is_shared_and_bounded() {
        let budgets = StatementKindBudgets::new(STATEMENT_CANDIDATES);
        let mut runs =
            BUCKETS.map(|bucket| EvidenceAllowance::from_work(budgets.allowance(bucket)));
        let mut spare = EvidenceAllowance::default();
        for run in &mut runs[1..] {
            run.drain_to(&mut spare);
        }
        let facts = &mut runs[0];
        spare.drain_to(facts);
        for _ in 0..budgets.total().evidence_lookups() {
            assert!(facts.charge_lookup());
        }
        assert!(!facts.charge_lookup());
        for _ in 0..budgets.total().decoded_citations() {
            assert!(facts.charge_citation());
        }
        assert!(!facts.charge_citation());
        assert_eq!(facts.first_stop, Some(StatementExhaustion::EvidenceLookups));
    }

    #[test]
    fn citation_budget_keeps_admitted_vote() {
        let memory = MemoryId::pack(1, 2, 1);
        let witness = EvidenceSpan::new(memory, "abc", 0, 3).unwrap();
        for (lookups, expected) in [(2, Ok(witness)), (1, Err(VoteRefusal::WorkLimit))] {
            let mut allowance = EvidenceAllowance {
                lookups,
                citations: 2,
                first_stop: None,
            };
            let mut scan = FactCitationScan {
                first: None,
                refusal: VoteRefusal::MissingEvidence,
            };
            assert!(allowance.charge_lookup());
            assert!(allowance.charge_citation());
            if scan.charge_lookup(&mut allowance) {
                scan.first = Some(witness);
                assert!(allowance.charge_citation());
                assert!(!scan.charge_lookup(&mut allowance));
            }

            assert_eq!(scan.finish(), expected);
            assert_eq!(
                allowance.first_stop,
                Some(StatementExhaustion::EvidenceLookups)
            );
            assert_eq!(allowance.lookups, 0);
        }
    }

    /// Lexical question documents match any shared word, so the lexical lane
    /// can return far more question candidates than the bucket may check;
    /// the answered-question vector lane's best candidates are still checked.
    #[test]
    fn a_long_lane_cannot_starve_another_lanes_best_question_candidates() {
        let budgets = StatementKindBudgets::new(STATEMENT_CANDIDATES);
        let allowance = budgets.allowance(StatementBucket::GeneratedQuestions);
        let mut run = BucketRun::new(allowance);
        let lexical = allowance.evidence_lookups() * 4;
        let pending = |lane: usize, rank: u32| PendingCandidate {
            address: Candidate::Fact(StatementId::from([lane as u8 * 100 + rank as u8; 16])),
            lane,
            rank,
            score: 1.0,
        };
        for rank in 1..=lexical as u32 {
            run.pending.push_back(pending(0, rank));
        }
        for rank in 1..=3 {
            run.pending.push_back(pending(1, rank));
        }
        interleave_lanes(&mut run.pending);
        let mut checked = [0_u64; 2];
        run.run(|candidate, allowance, _, _| {
            assert!(allowance.charge_lookup());
            checked[candidate.lane] += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(checked[1], 3, "every vector-lane candidate is checked");
        assert_eq!(checked[0], allowance.evidence_lookups() - 3);
        assert_eq!(
            run.remaining.first_stop,
            Some(StatementExhaustion::EvidenceLookups)
        );
    }

    #[test]
    fn matched_statements_render_stops_at_four() {
        for count in [8, 32] {
            let ids: Vec<_> = (1..=count)
                .map(|index| StatementId::from([index; 16]))
                .collect();
            let mut candidates = vec![ids[0]];
            candidates.extend_from_slice(&ids);
            let mut calls = Vec::new();
            let (facts, exhausted) = project_facts(&candidates, &mut 1_024, |id| {
                calls.push(id);
                Ok(Some(RenderedStatement {
                    matched: MatchedStatement {
                        statement: id,
                        text: id.to_bytes()[0].to_string(),
                        subject: "Ana".to_owned(),
                        event_at_unix_nanos: None,
                        polarity: brain_core::nodes::Polarity::Positive,
                    },
                    time: None,
                    proof: None,
                }))
            })
            .unwrap();
            assert!(!exhausted);
            assert_eq!(calls, ids[..4]);
            assert_eq!(
                facts
                    .iter()
                    .map(|fact| fact.matched.text.as_str())
                    .collect::<Vec<_>>(),
                ["1", "2", "3", "4"],
            );
        }
    }

    #[test]
    fn statement_lane_budget_is_shared_and_bounded() {
        let mut lanes = StatementLanes::default();
        let slots = RecallSlots::unbound(RowPredicateSummary::Unfiltered);
        let probe = StatementLaneProbe::new(&slots, None);
        for (index, tag) in ["first", "second", "third"].into_iter().enumerate() {
            lanes
                .add(StatementLane::new(&UnusedScorer, tag, None))
                .unwrap();
            let count = index as u64 + 1;
            for total in [0, 1, 2, 7, STATEMENT_CANDIDATES] {
                let admitted = lanes
                    .admit(StatementKindBudgets::new(total), &probe)
                    .unwrap();
                assert_eq!(admitted.len() as u64, count.min(total));
                assert_eq!(
                    admitted
                        .iter()
                        .map(|lane| lane.budget().candidates())
                        .sum::<u64>(),
                    total
                );
                for (position, lane) in admitted.iter().enumerate() {
                    let expected = match (count, total) {
                        (3, 7) => [3, 2, 2][position],
                        _ => total / count + u64::from((position as u64) < total % count),
                    };
                    assert_eq!(lane.budget().candidates(), expected);
                    assert_eq!(lane.budget().rows(), expected);
                }
            }
        }
    }
}
