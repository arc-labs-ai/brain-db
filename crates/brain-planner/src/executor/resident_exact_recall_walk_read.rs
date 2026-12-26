//! A walk's reads over one recall's pinned snapshot: relation steps through
//! [`StepRead`], classes from the entity row and its class tags, and the
//! spelling a memory gives a bridge entity from the mention indexes. Nothing
//! here reads memory text.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use brain_core::{EntityId, MemoryId, PredicateId};
use brain_metadata::tables::entity::ENTITIES_TABLE;
use brain_metadata::tables::entity_class::{ClassesByEntityKey, CLASSES_BY_ENTITY_TABLE};
use brain_metadata::tables::entity_mention::{
    mentions_of_memory_bounds, ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_TABLE,
};
use brain_metadata::tables::memory::MemoryMetadata;
use brain_metadata::{
    query_access::ReadAdmission, MentionPayload, ReadInstant, StepEdge, StepEnd, StepError,
    StepOutcome, StepRead,
};
use redb::ReadableTable;

use super::walk::WalkGraph;
use crate::executor::ResidentRecallRead;
use crate::plan::recall::AnswerTypeCandidate;

/// The words of the spelling one memory gives one entity, `None` when it
/// gives none the reader may open.
type Spelled = Option<HashSet<String>>;

/// The walk's port over a recall read. Each memory's spelling of a bridge is
/// read and unsealed once per walk; the walk's row allowance bounds how many.
pub struct WalkRead<'r, 'a> {
    read: &'r ResidentRecallRead<'a>,
    admits: &'r dyn Fn(&MemoryMetadata) -> bool,
    deadline: Instant,
    spelled: HashMap<(EntityId, MemoryId), Spelled>,
}

impl<'r, 'a> WalkRead<'r, 'a> {
    pub fn new(
        read: &'r ResidentRecallRead<'a>,
        admits: &'r dyn Fn(&MemoryMetadata) -> bool,
    ) -> Self {
        Self {
            read,
            admits,
            deadline: read.deadline().expires_at(),
            spelled: HashMap::new(),
        }
    }

    /// Reads the words of the spelling `memory` gives `entity`, once.
    fn words(&mut self, entity: EntityId, memory: MemoryId) -> Result<(), StepError> {
        if !self.spelled.contains_key(&(entity, memory)) {
            let words = self
                .spelling(entity, memory)?
                .map(|spelling| brain_core::word_set(&spelling));
            self.spelled.insert((entity, memory), words);
        }
        Ok(())
    }

    /// The first spelling `memory` gives `entity`, as the reader may open it.
    fn spelling(&self, entity: EntityId, memory: MemoryId) -> Result<Option<String>, StepError> {
        let txn = self.read.transaction();
        let scope = self.read.scope();
        let by_memory = txn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
        let (low, high) = mentions_of_memory_bounds(scope, memory);
        let entity_bytes = entity.to_bytes();
        let low = (low.0, low.1, low.2, entity_bytes, 0, [0x00; 16]);
        let high = (high.0, high.1, high.2, entity_bytes, u64::MAX, [0xFF; 16]);
        let Some(first) = by_memory.range(low..=high)?.next() else {
            return Ok(None);
        };
        let (key, _) = first?;
        let (namespace, space, _, entity, first_seen, sequence) = key.value();
        let mentions = txn.open_table(ENTITY_MENTIONS_TABLE)?;
        let Some(row) = mentions.get((namespace, space, entity, first_seen, sequence))? else {
            return Ok(None);
        };
        let row = row.value();
        let Ok(plain) =
            self.read
                .entity_keys()
                .open_mention(row.subject(), &row.aad(), row.sealed())
        else {
            return Ok(None);
        };
        Ok(MentionPayload::decode(&plain)
            .ok()
            .map(|payload| payload.spelling))
    }
}

impl WalkGraph for WalkRead<'_, '_> {
    type Error = StepError;

    fn step(
        &mut self,
        entity: EntityId,
        sense: PredicateId,
        end: StepEnd,
        take: u32,
        out: &mut Vec<StepEdge>,
    ) -> Result<StepOutcome, StepError> {
        let admits_contributor = |subject, session| self.read.admits_contributor(subject, session);
        StepRead::new(
            self.read.transaction(),
            self.read.scope(),
            ReadInstant::at_unix_nanos(self.read.read_at()),
            ReadAdmission::new(self.read.entity_keys(), &admits_contributor, self.admits),
        )?
        .with_source_cache(take as usize)
        .edges(entity, sense, end, take, out)
    }

    /// An entity type is the entity's own type or a class it is tagged with;
    /// a hierarchy class is not read by the walk and admits every entity.
    fn of_class(
        &mut self,
        entity: EntityId,
        classes: &[AnswerTypeCandidate],
    ) -> Result<bool, StepError> {
        let txn = self.read.transaction();
        let scope = self.read.scope();
        let own = txn
            .open_table(ENTITIES_TABLE)?
            .get(entity.to_bytes())?
            .map(|row| row.value())
            .filter(|row| row.scope() == scope)
            .map(|row| row.entity_type());
        let tags = txn.open_table(CLASSES_BY_ENTITY_TABLE)?;
        for class in classes {
            match class {
                AnswerTypeCandidate::Hierarchy(_) => return Ok(true),
                AnswerTypeCandidate::EntityType(class) => {
                    let tagged: ClassesByEntityKey = (
                        scope.namespace_id,
                        scope.space_id_bytes,
                        entity.to_bytes(),
                        class.raw(),
                    );
                    if own == Some(*class) || tags.get(&tagged)?.is_some() {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    fn bridge_agrees(
        &mut self,
        bridge: EntityId,
        before: MemoryId,
        after: MemoryId,
    ) -> Result<Option<bool>, StepError> {
        self.words(bridge, before)?;
        self.words(bridge, after)?;
        let (Some(left), Some(right)) = (
            self.spelled[&(bridge, before)].as_ref(),
            self.spelled[&(bridge, after)].as_ref(),
        ) else {
            return Ok(None);
        };
        Ok(Some(left.is_subset(right) || right.is_subset(left)))
    }

    fn time_left(&mut self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }
}
