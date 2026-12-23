//! The entities each answered question asks about, resolved before the
//! derivation record is written so replay reads them from the record.
//!
//! A question is resolved as a recall cue's subjects are, over the space's
//! live entity names visible to the source memory's subject, plus the entity
//! mentions the memory's own assertion set cites (entities the set creates are
//! not in the inventory until the record applies).

use std::num::NonZeroUsize;
use std::time::Instant;

use brain_core::deadline::{RequestDeadline, StageShare};
use brain_core::{SessionId, SubjectId};
use brain_metadata::tables::entity_mention::InventoryLookupError;
use brain_metadata::tables::memory::MemoryMetadata;
use brain_metadata::{
    cited_entity_names, EntityKeys, HypeQuestion, MetadataDb, PreparedAssertionSet,
};
use brain_ops::OpError;
use brain_planner::executor::ResidentSpaceUse;
use brain_planner::plan::recall::text_subjects;

use super::errors::{invalid_field, unavailable};

/// `questions` with the entities each asks about. The questions share the
/// service deadline from the start of resolution equally, each taking an
/// equal part of what remains when it starts; a question whose lookup
/// exhausts its part, or its inventory work budget, asks about none.
pub fn resolve_question_entities(
    records: &ResidentSpaceUse,
    keys: &dyn EntityKeys,
    subject: Option<SubjectId>,
    prepared: &PreparedAssertionSet,
    text: &str,
    questions: Vec<HypeQuestion>,
) -> Result<Vec<HypeQuestion>, OpError> {
    if questions.is_empty() {
        return Ok(questions);
    }
    let deadline = RequestDeadline::from_service(Instant::now());
    let count = questions.len();
    let local = cited_entity_names(prepared, text);
    let admits_mention = |mention: Option<SubjectId>, _: SessionId| mention == subject;
    let admits_source = |row: &MemoryMetadata| row.subject() == subject;
    records.with_scoped_snapshot(unavailable, |txn, scope| {
        let inventory = MetadataDb::generation_records(txn, scope).recall_inventory(
            keys,
            &admits_mention,
            &admits_source,
        );
        questions
            .into_iter()
            .enumerate()
            .map(|(index, question)| {
                let left = NonZeroUsize::new(count - index).unwrap_or(NonZeroUsize::MIN);
                let until = deadline.stage_until(Instant::now(), StageShare::equal(left));
                let entities = match text_subjects(&inventory, question.text(), &local, until) {
                    Ok(entities) => entities,
                    Err(InventoryLookupError::Exhausted) => Vec::new(),
                    Err(error) => return Err(unavailable(error)),
                };
                question
                    .with_entities(entities)
                    .map_err(|error| invalid_field("questions", &error))
            })
            .collect()
    })
}
