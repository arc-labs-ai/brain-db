use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use brain_core::{EntityId, MemoryId, PredicateId, StatementObject, StatementValue};
use brain_index::{lexical_terms, RankedItem, RankedItemId};
use brain_metadata::entity::ops::{entity_identity_get, EntityOpError, MERGE_REDIRECT_MAX_HOPS};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::embed_text::render_statement_value;
use brain_metadata::statement::{StatementEligibility, SubjectPosting, SubjectPostings};
use brain_metadata::tables::entity_mention::EntityKeys;
use brain_metadata::tables::scope::RowScope;
use brain_metadata::tables::statement::{
    decode_object, subject_kind_byte, OpenStatementRows, StatementMetadata,
};
use brain_planner::executor::statement_lanes::{StatementScoreQuery, StatementScorer};
use brain_planner::executor::{QueryExecutionError, ResidentSpaceRecordsError};
use redb::{ReadTransaction, ReadableTable};

use super::{SubjectCandidates, SubjectRecallLimits};

pub const SUBJECT_LANE_TAG: &str = "subject";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubjectWork {
    windows: u64,
    name_entries: u64,
    entity_reads: u64,
    cursors: u64,
    postings: u64,
    scored: u64,
    rendered_entities: u64,
}

pub enum WorkUnit {
    Window,
    NameEntry,
    EntityRead,
    Cursor,
    Posting,
    Scored,
    RenderedEntity,
}

impl SubjectWork {
    pub fn windows(&self) -> u64 {
        self.windows
    }

    pub fn name_entries(&self) -> u64 {
        self.name_entries
    }

    pub fn entity_reads(&self) -> u64 {
        self.entity_reads
    }

    pub fn cursors(&self) -> u64 {
        self.cursors
    }

    pub fn postings(&self) -> u64 {
        self.postings
    }

    pub fn scored(&self) -> u64 {
        self.scored
    }

    pub fn rendered_entities(&self) -> u64 {
        self.rendered_entities
    }

    pub fn probes(&self) -> u64 {
        self.windows
            + self.name_entries
            + self.entity_reads
            + self.cursors
            + self.postings
            + self.scored
            + self.rendered_entities
    }

    pub fn charge(&mut self, unit: WorkUnit) {
        let counter = match unit {
            WorkUnit::Window => &mut self.windows,
            WorkUnit::NameEntry => &mut self.name_entries,
            WorkUnit::EntityRead => &mut self.entity_reads,
            WorkUnit::Cursor => &mut self.cursors,
            WorkUnit::Posting => &mut self.postings,
            WorkUnit::Scored => &mut self.scored,
            WorkUnit::RenderedEntity => &mut self.rendered_entities,
        };
        *counter += 1;
    }
}

pub struct SubjectRecall {
    candidates: SubjectCandidates,
    _keys: Arc<dyn EntityKeys + Send + Sync>,
    limits: SubjectRecallLimits,
}

impl SubjectRecall {
    pub fn new(
        candidates: SubjectCandidates,
        keys: Arc<dyn EntityKeys + Send + Sync>,
        limits: SubjectRecallLimits,
    ) -> Self {
        Self {
            candidates,
            _keys: keys,
            limits,
        }
    }

    pub fn rank(
        &self,
        snapshot: &ReadTransaction,
        scope: RowScope,
        cue: &str,
        record_time: u64,
        candidates: usize,
        check: &dyn Fn() -> Result<(), QueryExecutionError>,
    ) -> Result<SubjectRanking, QueryExecutionError> {
        let mut work = self.candidates.work();
        if self.candidates.is_empty() || candidates == 0 || !self.limits.enabled() {
            return Ok(SubjectRanking {
                ranked: Vec::new(),
                work,
            });
        }
        check()?;
        let postings = SubjectPostings::open(snapshot).map_err(records_error)?;
        let rows = snapshot.open_statement_rows().map_err(records_error)?;
        let request_window = self.limits.request_window();
        let slot_limit = self.limits.max_subjects().min(request_window);
        let mut subjects = Vec::with_capacity(slot_limit);
        let mut resolved = HashMap::with_capacity(self.candidates.len());

        for candidate in self.candidates.entities() {
            let Some(entity) = resolve_subject(snapshot, scope, candidate, &mut work, check)?
            else {
                continue;
            };
            if let std::collections::hash_map::Entry::Vacant(entry) = resolved.entry(entity) {
                entry.insert(candidate);
            } else {
                continue;
            }
            check()?;
            work.charge(WorkUnit::Cursor);
            let mut cursor = postings
                .newest_first(scope, entity)
                .map_err(records_error)?;
            check()?;
            if let Some(first) = cursor.next() {
                work.charge(WorkUnit::Posting);
                subjects.push((entity, Some(first.map_err(records_error)?), Some(cursor)));
                if subjects.len() == slot_limit {
                    break;
                }
            }
        }

        let mut relevance = Relevance {
            snapshot,
            cue: lexical_terms(cue).into_iter().collect(),
            candidates: &self.candidates,
            resolved,
            rendered: HashMap::with_capacity(request_window),
            check,
        };
        let mut scored = Vec::with_capacity(request_window);
        let mut walked = 0;
        for _ in 0..self.limits.per_subject_window() {
            let before = walked;
            for (entity, first, cursor) in &mut subjects {
                if walked == request_window {
                    break;
                }
                check()?;
                let posting = match first.take() {
                    Some(posting) => posting,
                    None => {
                        let Some(entries) = cursor else { continue };
                        let Some(posting) = entries.next() else {
                            *cursor = None;
                            continue;
                        };
                        work.charge(WorkUnit::Posting);
                        posting.map_err(records_error)?
                    }
                };
                walked += 1;
                let statement = read_posting(&rows, scope, *entity, &posting)?;
                if StatementEligibility::at(&statement, scope, record_time).is_none() {
                    continue;
                }
                let score = relevance.score(&statement, &mut work)?;
                work.charge(WorkUnit::Scored);
                scored.push((score, posting));
            }
            if walked == before || walked == request_window {
                break;
            }
        }

        scored.sort_unstable_by_key(|(score, posting)| {
            (
                Reverse(*score),
                Reverse(posting.extracted_at()),
                posting.statement().to_bytes(),
            )
        });
        let mut seen: HashSet<MemoryId> = HashSet::with_capacity(scored.len());
        let ranked = scored
            .into_iter()
            .filter(|(_, posting)| seen.insert(posting.source()))
            .take(candidates)
            .enumerate()
            .map(|(index, (score, posting))| RankedItem {
                id: RankedItemId::Statement(posting.statement()),
                rank: index as u32 + 1,
                score: score as f32,
                snippet: None,
            })
            .collect();
        Ok(SubjectRanking { ranked, work })
    }
}

fn resolve_subject(
    snapshot: &ReadTransaction,
    scope: RowScope,
    candidate: EntityId,
    work: &mut SubjectWork,
    check: &dyn Fn() -> Result<(), QueryExecutionError>,
) -> Result<Option<EntityId>, QueryExecutionError> {
    let mut entity = candidate;
    for _ in 0..=MERGE_REDIRECT_MAX_HOPS {
        check()?;
        work.charge(WorkUnit::EntityRead);
        let Some(row) = entity_identity_get(snapshot, entity).map_err(records_error)? else {
            return Ok(None);
        };
        if row.scope() != scope || row.is_tombstoned() || row.is_orphaned() {
            return Ok(None);
        }
        let Some(next) = row.merged_into() else {
            return Ok(Some(entity));
        };
        entity = next;
    }
    Err(records_error(EntityOpError::MergeRedirectCycle(candidate)))
}

fn read_posting(
    rows: &impl ReadableTable<[u8; 16], StatementMetadata>,
    scope: RowScope,
    entity: EntityId,
    posting: &SubjectPosting,
) -> Result<StatementMetadata, QueryExecutionError> {
    let id = posting.statement().to_bytes();
    let row = rows
        .get(id)
        .map_err(records_error)?
        .ok_or_else(|| records_error("subject posting statement missing"))?
        .value();
    if row.statement_id_bytes != id
        || row.namespace_id != scope.namespace_id
        || row.space_id_bytes != scope.space_id_bytes
        || row.subject_kind != subject_kind_byte::ENTITY
        || row.subject_entity_bytes != entity.to_bytes()
        || row.extracted_at_unix_nanos != posting.extracted_at()
        || matches!(row.evidence_inline.as_slice(), [source] if source.memory_id_bytes != posting.source().to_be_bytes())
    {
        return Err(records_error(
            "subject posting statement coordinates disagree",
        ));
    }
    Ok(row)
}

struct Relevance<'a> {
    snapshot: &'a ReadTransaction,
    cue: HashSet<String>,
    candidates: &'a SubjectCandidates,
    resolved: HashMap<EntityId, EntityId>,
    rendered: HashMap<EntityId, String>,
    check: &'a dyn Fn() -> Result<(), QueryExecutionError>,
}

impl Relevance<'_> {
    fn score(
        &mut self,
        statement: &StatementMetadata,
        work: &mut SubjectWork,
    ) -> Result<usize, QueryExecutionError> {
        (self.check)()?;
        let predicate = predicate_get(self.snapshot, PredicateId::from(statement.predicate_id))
            .map_err(records_error)?
            .ok_or_else(|| records_error("statement predicate missing"))?;
        let object = decode_object(&statement.object_blob)
            .ok_or_else(|| records_error("invalid statement object"))?;
        let object_terms = match object {
            StatementObject::Entity(entity) => {
                let rendering = self.rendered.entry(entity).or_insert_with(|| {
                    work.charge(WorkUnit::RenderedEntity);
                    self.candidates
                        .spelling(entity)
                        .or_else(|| {
                            self.resolved
                                .get(&entity)
                                .and_then(|id| self.candidates.spelling(*id))
                        })
                        .map_or_else(|| format!("entity:{}", entity.0), str::to_owned)
                });
                lexical_terms(rendering)
            }
            StatementObject::Value(StatementValue::Text(text)) => lexical_terms(&text),
            StatementObject::Value(value) => lexical_terms(&render_statement_value(&value)),
            StatementObject::Memory(id) => lexical_terms(&format!("memory:{}", id.raw())),
            StatementObject::Statement(id) => lexical_terms(&format!("statement:{}", id.0)),
        };
        let shared: HashSet<_> = lexical_terms(&predicate.name)
            .into_iter()
            .chain(object_terms)
            .filter(|term| self.cue.contains(term))
            .collect();
        Ok(shared.len())
    }
}

pub struct SubjectRanking {
    ranked: Vec<RankedItem>,
    work: SubjectWork,
}

impl SubjectRanking {
    pub fn ranked(&self) -> &[RankedItem] {
        &self.ranked
    }

    pub fn work(&self) -> SubjectWork {
        self.work
    }

    pub fn into_ranked(self) -> Vec<RankedItem> {
        self.ranked
    }
}

impl StatementScorer for SubjectRecall {
    fn score(
        &self,
        query: &mut StatementScoreQuery<'_, '_>,
    ) -> Result<Vec<RankedItem>, QueryExecutionError> {
        self.rank(
            query.snapshot(),
            query.scope(),
            query.cue(),
            query.record_time(),
            query.budget().candidates() as usize,
            &|| query.check(),
        )
        .map(SubjectRanking::into_ranked)
    }
}

pub fn records_error(error: impl std::fmt::Display) -> QueryExecutionError {
    ResidentSpaceRecordsError::SearchIndex(error.to_string()).into()
}
