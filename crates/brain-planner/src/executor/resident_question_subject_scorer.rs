//! Walks the answered-question graph from the cue's subject entities: each
//! entity the cue names reaches the questions that ask about it, and each
//! question reaches the memory that answers it. A question that asks about
//! more of the cue's entities ranks first. The projection reads each question
//! document and validates its live source before the source is promoted.

use std::collections::HashMap;

use brain_core::{EntityId, MemoryId, StatementId};
use brain_index::RankedItem;
use brain_metadata::{entity_questions, DerivedDocumentKind};

use super::statement_lanes::{
    AdmissionEvidence, DerivedStatementHit, StatementLaneProbe, StatementScoreQuery,
    StatementScorer,
};
use super::{QueryExecutionError, ResidentSpaceRecordsError};
use crate::plan::recall::{RecallSlots, SlotResolution, StatementBucket};

/// The tag of the lane that reaches answered questions from the cue's subject
/// entities. Its trace rows use the `hype` lane with the generated-question
/// bucket, like every answered-question contribution.
pub const QUESTION_SUBJECT_LANE: &str = "hype_subject";

/// Scores generated questions by the cue entities they ask about.
pub struct QuestionSubjectScorer;

impl StatementScorer for QuestionSubjectScorer {
    /// Each candidate answers a question that asks about an entity the cue's
    /// subjects resolve to.
    fn evidence(&self) -> AdmissionEvidence {
        AdmissionEvidence::Exact
    }

    fn score(
        &self,
        _query: &mut StatementScoreQuery<'_, '_>,
    ) -> Result<Vec<RankedItem>, QueryExecutionError> {
        Ok(Vec::new())
    }

    /// Admitted only when an entity the cue's subjects resolve to is asked
    /// about by an answered question of the generation.
    fn admits(&self, probe: &StatementLaneProbe<'_>) -> Result<bool, QueryExecutionError> {
        let Some((snapshot, scope)) = probe.generation() else {
            return Ok(false);
        };
        for entity in cue_entities(probe.slots()) {
            let asked = entity_questions(snapshot, scope, entity, 1)
                .map_err(|error| ResidentSpaceRecordsError::SearchIndex(error.to_string()))?;
            if !asked.is_empty() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn supports_facts(&self) -> bool {
        false
    }

    fn supports_documents(&self, bucket: StatementBucket) -> bool {
        bucket == StatementBucket::GeneratedQuestions
    }

    fn score_documents(
        &self,
        bucket: StatementBucket,
        query: &mut StatementScoreQuery<'_, '_>,
    ) -> Result<Vec<DerivedStatementHit>, QueryExecutionError> {
        if bucket != StatementBucket::GeneratedQuestions {
            return Ok(Vec::new());
        }
        let entities = cue_entities(query.slots());
        if entities.is_empty() {
            return Ok(Vec::new());
        }
        let limit = usize::try_from(query.budget().candidates()).unwrap_or(usize::MAX);
        let mut asked: HashMap<(MemoryId, StatementId), (u32, usize)> = HashMap::new();
        for entity in &entities {
            query.check()?;
            let postings = entity_questions(query.snapshot(), query.scope(), *entity, limit)
                .map_err(|error| ResidentSpaceRecordsError::SearchIndex(error.to_string()))?;
            for posting in postings {
                let order = asked.len();
                asked
                    .entry((posting.source, posting.question))
                    .or_insert((0, order))
                    .0 += 1;
            }
        }
        let mut ranked: Vec<_> = asked.into_iter().collect();
        ranked.sort_unstable_by_key(|&(_, (matched, order))| (std::cmp::Reverse(matched), order));
        let total = entities.len() as f32;
        Ok((1u32..)
            .zip(ranked)
            .map(|(rank, ((source, question), (matched, _)))| {
                DerivedStatementHit::new(
                    source,
                    question,
                    DerivedDocumentKind::GeneratedQuestion,
                    rank,
                    matched as f32 / total,
                )
            })
            .collect())
    }
}

/// The distinct entities the cue's subjects resolved to.
fn cue_entities(slots: &RecallSlots) -> Vec<EntityId> {
    let mut entities = Vec::new();
    for subject in slots.subjects() {
        if let SlotResolution::Resolved(entity) = subject.entity() {
            if !entities.contains(entity) {
                entities.push(*entity);
            }
        }
    }
    entities
}
