use brain_core::{StatementObject, StatementValue};
use brain_index::{LexicalFilters, LexicalQuery, LexicalRetrieverConfig, LexicalScope};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::embed_text::{bound_embed_text, render_statement_value};
use brain_metadata::statement::LiveStatement;
use brain_metadata::tables::entity_mention::{
    citation_key_of_by_memory, mention_key_of_by_memory, MentionPayload,
    ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
};
use brain_metadata::tables::statement::decode_object;
use brain_metadata::tables::statement::OpenStatementRows;
use brain_protocol::MatchedStatement;

use super::*;

#[derive(Default)]
pub struct StatementMatches {
    pub candidates_read: u64,
    pub ranked: Vec<RankedItem>,
    pub by_memory: HashMap<MemoryId, Vec<MatchedStatement>>,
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
        let plaintext = keys
            .open_mention(row.subject(), &row.aad(), row.sealed())
            .map_err(index_error)?;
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
        Ok(self
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(index, lane)| {
                let budget = statement_lane_budget(total, count, index as u64);
                (budget.candidates() > 0).then_some(AdmittedStatementLane { lane, budget })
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
}

impl AdmittedStatementLane<'_, '_> {
    pub fn budget(&self) -> OperatorBudget {
        self.budget
    }

    pub fn tag(&self) -> &'static str {
        self.lane.tag()
    }
}

pub fn statement_matches<K, F>(
    space: &ResidentSpaceUse,
    read: RecallRead<'_>,
    inputs: &ExactRecallInputs<'_>,
    admitted: &AdmittedStatementLane<'_, '_>,
    accepts: &impl Fn(&MemoryMetadata) -> bool,
    keys: &mut RecallKeys<'_, K, F>,
) -> RecallResult<StatementMatches>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    let scope = RowScope::new(space.records.namespace, space.identity().space());
    let lane = admitted.lane;
    let top_k = admitted.budget.candidates() as usize;
    let mut query = StatementScoreQuery {
        cue: inputs.cue,
        scope,
        space: space.identity().space(),
        budget: admitted.budget,
        read,
        keys,
    };
    let candidates = lane.scorer.score(&mut query)?;
    let mut result = StatementMatches::default();
    if candidates.is_empty() {
        return Ok(result);
    }
    let txn = read.snapshot.txn;
    let statements = txn.open_statement_rows().map_err(index_error)?;
    let mentions = MentionReads::open(txn)?;
    let mut seen = HashSet::new();
    for candidate in candidates.into_iter().take(top_k) {
        read.context.check()?;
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
        if lane
            .record_time
            .is_some_and(|at| statement.extracted_at_unix_nanos > at)
        {
            continue;
        }
        let Some(live) = LiveStatement::resolve(&statement, scope, |memory| {
            if inputs
                .overlay
                .as_ref()
                .is_some_and(|overlay| overlay.is_tombstoned(memory))
            {
                return Ok(None);
            }
            space.read_memory_row_from(read.table, memory)
        })?
        else {
            continue;
        };
        let row = live.source();
        let memory = MemoryId::from_be_bytes(row.memory_id_bytes);
        if !accepts(row) {
            continue;
        }
        let row_keys = keys.for_subject(read.context, row.subject())?;
        let Some(view) = render(txn, &mentions, scope, memory, live.statement(), row_keys)? else {
            continue;
        };
        let matches = result.by_memory.entry(memory).or_insert_with(|| {
            result.ranked.push(RankedItem {
                id: RankedItemId::Memory(memory),
                rank: result.ranked.len() as u32 + 1,
                score: candidate.score,
                snippet: None,
            });
            Vec::new()
        });
        matches.push(view);
    }
    Ok(result)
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
    let object = match decode_object(&statement.object_blob)
        .ok_or_else(|| index_error("invalid statement object"))?
    {
        StatementObject::Entity(entity) => {
            let Some(name) = mentions.name(scope, memory, entity.to_bytes(), keys)? else {
                return Ok(None);
            };
            name
        }
        StatementObject::Value(StatementValue::Text(text)) => text,
        StatementObject::Value(value) => render_statement_value(&value),
        StatementObject::Memory(id) => format!("memory:{}", id.raw()),
        StatementObject::Statement(id) => format!("statement:{}", id.0),
    };
    let mut text = format!("{} {} {}", subject, predicate.name, object);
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

    struct UnusedScorer;

    impl StatementScorer for UnusedScorer {
        fn score(&self, _: &mut StatementScoreQuery<'_, '_>) -> RecallResult<Vec<RankedItem>> {
            unreachable!("admission does not score candidates")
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
