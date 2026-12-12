use brain_core::{StatementObject, StatementValue};
use brain_index::{LexicalFilters, LexicalQuery, LexicalRetrieverConfig, LexicalScope};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::embed_text::{bound_embed_text, render_statement_value};
use brain_metadata::tables::entity_mention::{
    citation_key_of_by_memory, mention_key_of_by_memory, MentionPayload,
    ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
};
use brain_metadata::tables::statement::decode_object;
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

fn live_source(statement: &StatementMetadata, scope: RowScope) -> Option<MemoryId> {
    if statement.namespace_id != scope.namespace_id
        || statement.space_id_bytes != scope.space_id_bytes
        || statement.tombstoned != 0
        || statement.superseded_by_bytes.is_some()
        || withdrawn_by_operation(statement.currency)
        || statement.evidence_overflow_id_bytes.is_some()
    {
        return None;
    }
    let [source] = statement.evidence_inline.as_slice() else {
        return None;
    };
    Some(MemoryId::from_be_bytes(source.memory_id_bytes))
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

pub struct StatementSearch<'a> {
    pub retriever: &'a dyn LexicalRetriever,
    pub sessions: &'a [u64],
    pub record_time: Option<u64>,
}

pub fn statement_matches<K, F>(
    space: &ResidentSpaceUse,
    read: RecallRead<'_>,
    inputs: &ExactRecallInputs<'_>,
    budget: OperatorBudget,
    accepts: &impl Fn(&MemoryMetadata) -> bool,
    keys: &mut RecallKeys<'_, K, F>,
) -> RecallResult<StatementMatches>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    let search = inputs
        .statements
        .as_ref()
        .ok_or(QueryExecutionError::InvalidRecallPlan)?;
    let terms = lexical_terms(inputs.cue);
    if terms.is_empty() {
        return Ok(StatementMatches::default());
    }
    let scope = RowScope::new(space.records.namespace, space.identity().space());
    let top_k = budget.candidates() as usize;
    let candidates = search
        .retriever
        .retrieve(
            space.records.namespace,
            &[space.identity().space()],
            &LexicalQuery {
                terms,
                filters: LexicalFilters {
                    session_ids: search.sessions.to_vec(),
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
    read.context.check()?;
    let mut result = StatementMatches::default();
    if candidates.is_empty() {
        return Ok(result);
    }
    let txn = read.snapshot.txn;
    let statements = txn.open_table(STATEMENTS_TABLE).map_err(index_error)?;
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
        if search
            .record_time
            .is_some_and(|at| statement.extracted_at_unix_nanos > at)
        {
            continue;
        }
        let Some(memory) = live_source(&statement, scope) else {
            continue;
        };
        if inputs
            .overlay
            .as_ref()
            .is_some_and(|overlay| overlay.is_tombstoned(memory))
        {
            continue;
        }
        let Some(row) = space.read_memory_from(read.table, memory)? else {
            continue;
        };
        if !accepts(&row) {
            continue;
        }
        let row_keys = keys.for_subject(read.context, row.subject())?;
        let Some(view) = render(txn, &mentions, scope, memory, &statement, row_keys)? else {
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
