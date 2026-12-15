use std::{cell::Cell, rc::Rc};

use brain_core::{EvidenceOverflowId, EvidenceRef, StatementId};
use brain_index::{LexicalFilters, LexicalQuery, LexicalRetrieverConfig, LexicalScope};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::embed_text::bound_embed_text;
use brain_metadata::statement::resolve::polarity_from_byte;
use brain_metadata::statement::{read_evidence_ids, StatementEligibility};
use brain_metadata::tables::entity_mention::{
    citation_key_of_by_memory, mention_key_of_by_memory, MentionKeyError, MentionPayload,
    ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
};
use brain_metadata::tables::statement::{
    decode_object, subject_kind_byte, EvidenceEntryRow, OpenStatementRows,
};
use brain_metadata::{
    OCCURRENCE_DOCUMENT_PREDICATE, QUESTION_PREDICATE, RELATION_DOCUMENT_PREDICATE,
};
use brain_protocol::MatchedStatement;

use crate::executor::claim_text::{claim_object_display, fact_text};
use crate::recall_limits::{STATEMENT_DECODED_CITATIONS, STATEMENT_EVIDENCE_LOOKUPS};

use super::*;

pub type StatementEvidencePair = (StatementId, MemoryId);

/// One fusion ranking over the source memories promoted by statement scorers.
#[derive(Default)]
pub struct ClaimEvidenceRanking {
    sources: HashMap<MemoryId, ClaimSourceRank>,
}

struct ClaimSourceRank {
    best_rank: u32,
    scorers: usize,
    score: f32,
}

impl ClaimEvidenceRanking {
    /// Each scorer supplies at most one promotion per memory, in rank order.
    pub fn add(&mut self, matches: Vec<RankedItem>) -> RecallResult<()> {
        for item in matches {
            let RankedItemId::Memory(memory) = item.id else {
                return Err(QueryExecutionError::InvalidRecallPlan);
            };
            let source = self.sources.entry(memory).or_insert(ClaimSourceRank {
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
    by_memory: HashMap<MemoryId, Vec<StatementId>>,
    promotions: Vec<StatementEvidencePair>,
    support: Vec<StatementEvidencePair>,
}

impl StatementMatches {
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
}

fn index_error(error: impl std::fmt::Display) -> ResidentSpaceRecordsError {
    ResidentSpaceRecordsError::SearchIndex(error.to_string())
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
        keys: &impl SubjectDataKeys,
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
    pub retriever: &'a dyn LexicalRetriever,
    pub sessions: &'a [u64],
}

/// The snapshot and key access shared by all statement scorers in this recall.
pub struct StatementScoreQuery<'a, 'snapshot> {
    cue: &'a str,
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

pub trait StatementScorer: Send + Sync {
    fn score(
        &self,
        query: &mut StatementScoreQuery<'_, '_>,
    ) -> Result<Vec<RankedItem>, QueryExecutionError>;
}

impl StatementScorer for LexicalStatementScorer<'_> {
    fn score(&self, query: &mut StatementScoreQuery<'_, '_>) -> RecallResult<Vec<RankedItem>> {
        let terms = brain_index::tantivy_shard::tokenizer::lexical_query_terms(query.cue);
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let top_k = query.budget.candidates() as usize;
        let candidates = self
            .retriever
            .retrieve(
                brain_core::NamespaceId::from(query.scope.namespace_id),
                &[query.space],
                &LexicalQuery {
                    terms,
                    filters: LexicalFilters {
                        session_ids: self.sessions.to_vec(),
                        ..LexicalFilters::default()
                    },
                    ..LexicalQuery::default()
                },
                LexicalScope::StatementText,
                &LexicalRetrieverConfig {
                    top_k,
                    ..LexicalRetrieverConfig::default()
                },
            )
            .map_err(index_error)?;
        query.check()?;
        Ok(candidates)
    }
}

enum Scorer<'a> {
    Lexical(LexicalStatementScorer<'a>),
    Custom(&'a dyn StatementScorer),
    Owned(std::sync::Arc<dyn StatementScorer>),
}

impl StatementScorer for Scorer<'_> {
    fn score(&self, query: &mut StatementScoreQuery<'_, '_>) -> RecallResult<Vec<RankedItem>> {
        match self {
            Self::Lexical(scorer) => scorer.score(query),
            Self::Custom(scorer) => scorer.score(query),
            Self::Owned(scorer) => scorer.score(query),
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
        sessions: &'a [u64],
        record_time: Option<u64>,
    ) -> Self {
        Self {
            scorer: Scorer::Lexical(LexicalStatementScorer {
                retriever,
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
        sessions: &'a [u64],
        record_time: Option<u64>,
    ) {
        let lane = StatementLane::lexical(retriever, sessions, record_time);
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

    pub fn admit(&self, total: u64) -> RecallResult<Vec<AdmittedStatementLane<'_, 'a>>> {
        let count = self.lanes.len() as u64;
        if count == 0 {
            return Err(QueryExecutionError::InvalidRecallPlan);
        }
        enforce_ceiling(count, STATEMENT_CANDIDATES)?;
        let evidence = Rc::new(Cell::new(StatementEvidenceAllowance::new()));
        Ok(self
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(index, lane)| {
                let budget = statement_lane_budget(total, count, index as u64);
                (budget.candidates() > 0).then(|| AdmittedStatementLane {
                    lane,
                    budget,
                    evidence: Rc::clone(&evidence),
                })
            })
            .collect())
    }
}

/// Split the statement allowance evenly. Earlier lanes receive the remainder;
/// lanes with a zero share do no work.
fn statement_lane_budget(total: u64, count: u64, index: u64) -> OperatorBudget {
    let share = total / count + u64::from(index < total % count);
    OperatorBudget::new(share, share, 0, 0)
}

pub struct AdmittedStatementLane<'a, 'inputs> {
    lane: &'a StatementLane<'inputs>,
    budget: OperatorBudget,
    evidence: Rc<Cell<StatementEvidenceAllowance>>,
}

impl AdmittedStatementLane<'_, '_> {
    pub fn budget(&self) -> OperatorBudget {
        self.budget
    }

    pub fn tag(&self) -> &'static str {
        self.lane.tag()
    }

    /// Returns the exhausted evidence allowance shared across admitted statement lanes.
    pub fn exhaustion(&self) -> Option<StatementExhaustion> {
        self.evidence.get().stopped
    }
}

/// The allowance that stopped statement retrieval or fact projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatementExhaustion {
    EvidenceLookups,
    DecodedCitations,
    TextBytes,
}

impl StatementExhaustion {
    /// Returns the reason used in recall trace status detail.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EvidenceLookups => "evidence_lookups",
            Self::DecodedCitations => "decoded_citations",
            Self::TextBytes => "text_bytes",
        }
    }
}

#[derive(Clone, Copy)]
struct StatementEvidenceAllowance {
    lookups: usize,
    citations: usize,
    stopped: Option<StatementExhaustion>,
}

impl StatementEvidenceAllowance {
    fn new() -> Self {
        Self {
            lookups: STATEMENT_EVIDENCE_LOOKUPS,
            citations: STATEMENT_DECODED_CITATIONS,
            stopped: None,
        }
    }

    fn ready(shared: &Cell<Self>) -> bool {
        let mut allowance = shared.get();
        if allowance.stopped.is_none() {
            allowance.stopped = if allowance.lookups == 0 {
                Some(StatementExhaustion::EvidenceLookups)
            } else if allowance.citations == 0 {
                Some(StatementExhaustion::DecodedCitations)
            } else {
                None
            };
            shared.set(allowance);
        }
        allowance.stopped.is_none()
    }

    fn first_source<T>(
        shared: &Cell<Self>,
        inline: &[EvidenceEntryRow],
        load_overflow: impl FnOnce() -> RecallResult<Vec<MemoryId>>,
        mut source: impl FnMut(MemoryId) -> RecallResult<Option<T>>,
    ) -> RecallResult<Option<T>> {
        if !Self::ready(shared) {
            return Ok(None);
        }
        let mut allowance = shared.get();
        allowance.lookups -= 1;
        shared.set(allowance);
        let overflow = load_overflow()?;
        let decoded = inline.len() + overflow.len();
        if decoded > allowance.citations {
            allowance.stopped = Some(StatementExhaustion::DecodedCitations);
            shared.set(allowance);
            return Ok(None);
        }
        allowance.citations -= decoded;
        shared.set(allowance);
        let mut first = None;
        for memory in inline
            .iter()
            .map(|entry| MemoryId::from_be_bytes(entry.memory_id_bytes))
            .chain(overflow)
        {
            let eligible = source(memory)?;
            if first.is_none() {
                first = eligible;
            }
        }
        Ok(first)
    }
}

pub fn statement_matches<K, F>(
    space: &ResidentSpaceUse,
    read: RecallRead<'_>,
    inputs: &ExactRecallInputs<'_>,
    admitted: &AdmittedStatementLane<'_, '_>,
    accepts: &impl Fn(&MemoryMetadata) -> RecallResult<bool>,
    keys: &mut RecallKeys<'_, K, F>,
    capture_trace: bool,
) -> RecallResult<StatementMatches>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    let mut result = StatementMatches::default();
    if !StatementEvidenceAllowance::ready(&admitted.evidence) {
        return Ok(result);
    }
    let scope = RowScope::new(space.records.namespace, space.identity().space());
    let lane = admitted.lane;
    let effective_record_time = lane.record_time.unwrap_or(inputs.read_at_unix_nanos);
    let top_k = admitted.budget.candidates() as usize;
    let mut query = StatementScoreQuery {
        cue: inputs.cue,
        record_time: effective_record_time,
        scope,
        space: space.identity().space(),
        budget: admitted.budget,
        read,
        keys,
    };
    let candidates = lane.scorer.score(&mut query)?;
    if candidates.is_empty() {
        return Ok(result);
    }
    let txn = read.snapshot.txn;
    let statements = txn.open_statement_rows().map_err(index_error)?;
    let mut seen = HashSet::new();
    let mut promoted = HashSet::new();
    let mut cited = HashSet::new();
    for candidate in candidates.into_iter().take(top_k) {
        read.context.check()?;
        if !StatementEvidenceAllowance::ready(&admitted.evidence) {
            break;
        }
        result.candidates_read += 1;
        let RankedItemId::Statement(id) = candidate.id else {
            return Err(QueryExecutionError::InvalidRecallPlan);
        };
        if !seen.insert(id) {
            continue;
        }
        let Some(statement) = statements.get(id.to_bytes()).map_err(index_error)? else {
            continue;
        };
        let statement = statement.value();
        let Some(eligible) = StatementEligibility::at(&statement, scope, effective_record_time)
        else {
            continue;
        };
        let search_document = if statement.subject_kind == subject_kind_byte::MEMORY {
            let predicate = predicate_get(txn, PredicateId::from(statement.predicate_id))
                .map_err(index_error)?
                .ok_or_else(|| index_error("statement predicate missing"))?;
            predicate.namespace == "brain"
                && matches!(
                    predicate.name.as_str(),
                    QUESTION_PREDICATE
                        | RELATION_DOCUMENT_PREDICATE
                        | OCCURRENCE_DOCUMENT_PREDICATE
                )
        } else {
            false
        };
        cited.clear();
        let Some(memory) = StatementEvidenceAllowance::first_source(
            &admitted.evidence,
            &statement.evidence_inline,
            || {
                let Some(bytes) = statement.evidence_overflow_id_bytes else {
                    return Ok(Vec::new());
                };
                let reference = EvidenceRef::Overflow(EvidenceOverflowId::from(bytes));
                Ok(read_evidence_ids(txn, scope, &reference).map_err(index_error)?)
            },
            |memory| {
                read.context.check()?;
                if !cited.insert(memory)
                    || inputs
                        .overlay
                        .as_ref()
                        .is_some_and(|overlay| overlay.is_tombstoned(memory))
                {
                    return Ok(None);
                }
                let row = match space.read_memory_row_from(read.table, memory) {
                    Ok(row) => row,
                    // A citation into another space is ineligible.
                    Err(ResidentSpaceRecordsError::MemoryOwnerMismatch) => return Ok(None),
                    Err(error) => return Err(error.into()),
                };
                if let Some(row) = row {
                    if !eligible.accepts_source(&row, memory, scope) || !accepts(&row)? {
                        return Ok(None);
                    }
                    if !search_document {
                        result.by_memory.entry(memory).or_default().push(id);
                        if capture_trace {
                            result.support.push((id, memory));
                        }
                    }
                    Ok(Some(memory))
                } else {
                    Ok(None)
                }
            },
        )?
        else {
            continue;
        };
        if capture_trace {
            result.promotions.push((id, memory));
        }
        if promoted.insert(memory) {
            result.ranked.push(RankedItem {
                id: RankedItemId::Memory(memory),
                rank: result.ranked.len() as u32 + 1,
                score: candidate.score,
                snippet: None,
            });
        }
    }
    Ok(result)
}

const MAX_MATCHED_STATEMENTS_PER_MEMORY: usize = 4;

/// Projects up to four distinct facts per memory in the supplied statement ID order.
pub struct StatementProjection<'a> {
    txn: &'a redb::ReadTransaction,
    rows: redb::ReadOnlyTable<[u8; 16], StatementMetadata>,
    mentions: MentionReads,
}

impl<'a> StatementProjection<'a> {
    /// Opens the statement and mention tables in the recall snapshot.
    pub fn open(txn: &'a redb::ReadTransaction) -> RecallResult<Self> {
        Ok(Self {
            txn,
            rows: brain_metadata::space_stats::statement_snapshot(txn).map_err(index_error)?,
            mentions: MentionReads::open(txn)?,
        })
    }

    /// Checks capacity before rendering and charges accepted facts against the shared text allowance.
    /// The returned flag is true when that allowance stopped projection.
    pub fn project(
        &self,
        context: &ExecutionContext<'_>,
        scope: RowScope,
        memory: MemoryId,
        keys: &impl SubjectDataKeys,
        ids: &[StatementId],
        text_allowance: &mut u64,
    ) -> RecallResult<(Vec<MatchedStatement>, bool)> {
        project_facts(ids, text_allowance, |id| {
            context.check()?;
            let statement = self
                .rows
                .get(id.to_bytes())
                .map_err(index_error)?
                .ok_or_else(|| index_error("matched statement missing from snapshot"))?;
            render(
                self.txn,
                &self.mentions,
                scope,
                memory,
                &statement.value(),
                keys,
            )
        })
    }
}

fn project_facts(
    ids: &[StatementId],
    text_allowance: &mut u64,
    mut render: impl FnMut(StatementId) -> RecallResult<Option<MatchedStatement>>,
) -> RecallResult<(Vec<MatchedStatement>, bool)> {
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
            let bytes = (fact.text.len() + fact.subject.len()) as u64;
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
    scope: RowScope,
    memory: MemoryId,
    statement: &StatementMetadata,
    keys: &impl SubjectDataKeys,
) -> RecallResult<Option<MatchedStatement>> {
    if statement.subject_kind != 0 {
        return Ok(None);
    }
    let Some(subject) = mentions.name(scope, memory, statement.subject_entity_bytes, keys)? else {
        return Ok(None);
    };
    let predicate = predicate_get(txn, PredicateId::from(statement.predicate_id))
        .map_err(index_error)?
        .ok_or_else(|| index_error("statement predicate missing"))?;
    let polarity = polarity_from_byte(statement.polarity)
        .ok_or_else(|| index_error("invalid statement polarity"))?;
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
    let mut text = fact_text(&subject, &predicate_label, &object_label, polarity);
    text.truncate(bound_embed_text(&text, text.len()).len());
    Ok(Some(MatchedStatement {
        text,
        subject,
        event_at_unix_nanos: statement.event_at_unix_nanos,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_claim_scorers_give_one_vote_and_preserve_claim_only_recall() {
        let claim = RankedItemId::Memory(MemoryId::pack(1, 1, 1));
        let direct = RankedItemId::Memory(MemoryId::pack(1, 2, 1));
        let rank_one = |id| RankedItem {
            id,
            rank: 1,
            score: 1.0,
            snippet: None,
        };
        let mut evidence = ClaimEvidenceRanking::default();
        for _ in 0..3 {
            evidence.add(vec![rank_one(claim)]).unwrap();
        }

        let fused = fuse_rrf(
            &[
                (Retriever::Semantic, vec![rank_one(direct)]),
                (Retriever::Lexical, vec![rank_one(direct)]),
                (Retriever::Statement, evidence.into_ranked()),
            ],
            30,
            &PerRetrieverWeights::default(),
        );
        let claim_hit = fused
            .iter()
            .find(|item| item.id == claim)
            .expect("claim-only hit");
        assert_eq!(claim_hit.contributing.len(), 1);
        assert!((claim_hit.fused_score - 1.0 / 31.0).abs() < f64::EPSILON);
        assert_eq!(fused[0].id, direct);
    }

    struct UnusedScorer;

    impl StatementScorer for UnusedScorer {
        fn score(&self, _: &mut StatementScoreQuery<'_, '_>) -> RecallResult<Vec<RankedItem>> {
            unreachable!("admission does not score candidates")
        }
    }

    #[test]
    fn statement_evidence_allowance_is_shared_and_bounded() {
        use brain_core::{EvidenceEntry, ExtractorId, SourceGroup};
        use brain_metadata::statement::evidence_overflow_put;
        use redb::ReadableDatabase;

        let mut lanes = StatementLanes::default();
        for tag in ["first", "second", "third"] {
            lanes
                .add(StatementLane::new(&UnusedScorer, tag, None))
                .unwrap();
        }

        let memory = MemoryId::pack(1, 1, 1);
        let hidden = MemoryId::pack(1, 2, 1);
        let entry = |id| {
            EvidenceEntry::from_parts(
                id,
                SourceGroup::from_group_id(1),
                1.0,
                1,
                ExtractorId::from(1),
            )
        };
        let scope = RowScope::new(memory.namespace(), SpaceId::new());
        let db = redb::Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let write = db.begin_write().unwrap();
        let rows = [1, 4_095, 4_096, 4_097, 8_192].map(|size| {
            let id = EvidenceOverflowId::new();
            evidence_overflow_put(&write, scope, id, &vec![entry(memory); size], 1).unwrap();
            (size, EvidenceRef::Overflow(id))
        });
        write.commit().unwrap();
        let read = db.begin_read().unwrap();

        for count in [65, 129] {
            let admitted = lanes.admit(count).unwrap();
            let mut lookups = 0;
            let mut visited = 0;
            let mut lane_offset = 0;
            for lane in &admitted {
                for position in 0..lane.budget().candidates() {
                    let source = StatementEvidenceAllowance::first_source(
                        &lane.evidence,
                        &[],
                        || {
                            lookups += 1;
                            Ok(read_evidence_ids(&read, scope, &rows[0].1).unwrap())
                        },
                        |id| {
                            visited += 1;
                            Ok(Some(id))
                        },
                    )
                    .unwrap();
                    assert_eq!(source, (lane_offset + position < 64).then_some(memory));
                }
                lane_offset += lane.budget().candidates();
            }
            assert_eq!((lookups, visited), (64, 64));
            assert_eq!(
                admitted[2].evidence.get().stopped,
                Some(StatementExhaustion::EvidenceLookups)
            );
            println!("{count} candidates: {lookups} typed lookups, {visited} admitted entries");
        }

        for (size, oversized) in &rows[3..] {
            let admitted = lanes.admit(3).unwrap();
            let mut visited = 0;
            for (lane, reference) in admitted.iter().zip([&rows[2].1, oversized]) {
                StatementEvidenceAllowance::first_source(
                    &lane.evidence,
                    &[],
                    || Ok(read_evidence_ids(&read, scope, reference).unwrap()),
                    |_| {
                        visited += 1;
                        Ok(None::<MemoryId>)
                    },
                )
                .unwrap();
            }
            assert_eq!(visited, 4_096);
            assert_eq!(
                admitted[2].evidence.get().stopped,
                Some(StatementExhaustion::DecodedCitations)
            );
            println!("{size} additional entries available: {visited} admitted entries");

            let admitted = lanes.admit(3).unwrap();
            let mut decoded = 0;
            let mut lookups = 0;
            let mut visited = 0;
            for (lane, reference) in admitted.iter().zip([&rows[1].1, oversized, &rows[0].1]) {
                let source = StatementEvidenceAllowance::first_source(
                    &lane.evidence,
                    &[],
                    || {
                        lookups += 1;
                        let ids = read_evidence_ids(&read, scope, reference).unwrap();
                        decoded += ids.len();
                        Ok(ids)
                    },
                    |_| {
                        visited += 1;
                        Ok(None::<MemoryId>)
                    },
                )
                .unwrap();
                assert_eq!(source, None);
            }
            assert_eq!((lookups, visited, decoded), (2, 4_095, 4_095 + size));
            assert_eq!(admitted[2].evidence.get().citations, 1);
            assert_eq!(
                admitted[2].evidence.get().stopped,
                Some(StatementExhaustion::DecodedCitations)
            );
            println!("oversized row: {size} entries decoded whole, zero visited");
        }

        let admitted = lanes.admit(3).unwrap();
        let inline = [EvidenceEntryRow::from_entry(&entry(hidden))];
        let mut visited = Vec::new();
        let selected = StatementEvidenceAllowance::first_source(
            &admitted[0].evidence,
            &inline,
            || Ok(read_evidence_ids(&read, scope, &rows[1].1).unwrap()),
            |id| {
                visited.push(id);
                Ok((id != hidden).then_some(id))
            },
        )
        .unwrap();
        assert_eq!(selected, Some(memory));
        assert_eq!(visited.len(), 4_096);
        assert_eq!(visited[0], hidden);
        assert!(visited[1..].iter().all(|id| *id == memory));
        assert_eq!(admitted[1].evidence.get().citations, 0);
        assert!(admitted[1].evidence.get().stopped.is_none());
        assert!(!StatementEvidenceAllowance::ready(&admitted[1].evidence));
        assert_eq!(
            admitted[2].evidence.get().stopped,
            Some(StatementExhaustion::DecodedCitations)
        );
        println!("exact fit: 4096 admitted entries before the next lane stops");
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
                Ok(Some(MatchedStatement {
                    text: id.to_bytes()[0].to_string(),
                    subject: "Ana".to_owned(),
                    event_at_unix_nanos: None,
                }))
            })
            .unwrap();
            assert!(!exhausted);
            assert_eq!(calls, ids[..4]);
            assert_eq!(
                facts
                    .iter()
                    .map(|fact| fact.text.as_str())
                    .collect::<Vec<_>>(),
                ["1", "2", "3", "4"],
            );
        }
    }

    #[test]
    fn statement_lane_budget_is_shared_and_bounded() {
        let mut lanes = StatementLanes::default();
        for (index, tag) in ["first", "second", "third"].into_iter().enumerate() {
            lanes
                .add(StatementLane::new(&UnusedScorer, tag, None))
                .unwrap();
            let count = index as u64 + 1;
            for total in [0, 1, 2, 7, STATEMENT_CANDIDATES] {
                let admitted = lanes.admit(total).unwrap();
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
