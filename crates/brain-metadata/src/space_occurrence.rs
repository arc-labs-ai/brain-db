//! Entity occurrence projections of canonical assertions and their event postings.

mod events;

pub use events::{
    discourse_window, event_postings, event_time_postings, forget_event_fact, forget_event_source,
    publish_event, refile_theme_class, restore_event_source, withdraw_event_source, EventLookup,
    EventPosting, EventPostingCursor, EventPostingPage, EventPostingStart, EventPostingTime,
    EventProjection, EventTimeSource, EventWitness, OccurrenceTelling,
};

use brain_core::nodes::assertion_derivation::{AssertionId, DerivationGeneration, DerivationKey};
use brain_core::nodes::{
    Assertion, AttributionAgent, Citation, EventParticipant, EventRole, ReferenceLabel,
    StructuralSlot, Value,
};
use brain_core::time::Span;
use brain_core::{EntityId, MemoryId};
use redb::{ReadTransaction, ReadableTable, TableDefinition, TableError};

use crate::relation::ops::{assertion_source_is_live, relation_endpoint_is_live};
use crate::space_stats::{IndexPrefix, PrefixWriter};
use crate::tables::entity::ENTITIES_TABLE;
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::scope::RowScope;
use crate::StatementWriteTransaction;

pub const MAX_OCCURRENCE_RECORDS: usize = 8;
pub const MAX_OCCURRENCE_LOOKUP: usize = 64;

/// The entities taking part in an asserted event, each in the role its slot
/// gives it, marked named when a proper name in the telling bound it.
///
/// - Chat "Mia sent Ana the key" → Mia actor, Ana recipient.
/// - Clinical note "Ana Ruiz was moved to ward 4" → Ana Ruiz actor, ward 4
///   destination.
#[must_use]
pub fn event_participants(assertion: &Assertion) -> Vec<EventParticipant> {
    let roles = assertion
        .roles()
        .iter()
        .map(|role| (role.slot(), role.filler()));
    let circumstances = assertion
        .circumstances()
        .iter()
        .map(|item| (item.slot(), item.filler()));
    roles
        .chain(circumstances)
        .filter_map(|(slot, filler)| {
            let Value::Entity { id, .. } = &filler.value else {
                return None;
            };
            let role = EventRole::of_slot(slot);
            let named = filler
                .reference
                .as_ref()
                .is_some_and(|reference| reference.label() == ReferenceLabel::Named);
            Some(if named {
                EventParticipant::named(*id, role)
            } else {
                EventParticipant::new(*id, role)
            })
        })
        .collect()
}

/// Entity witnesses inherit the assertion's ordered slots and citations.
#[derive(Clone, Copy, Debug)]
pub struct OccurrenceProjection<'a> {
    assertion: &'a Assertion,
}

impl<'a> OccurrenceProjection<'a> {
    pub const fn new(assertion: &'a Assertion) -> Self {
        Self { assertion }
    }

    pub const fn assertion(&self) -> &'a Assertion {
        self.assertion
    }

    pub fn witnesses(&self) -> impl Iterator<Item = OccurrenceWitness> + 'a {
        let roles = self
            .assertion
            .roles()
            .iter()
            .map(|role| (role.slot(), role.filler()));
        let circumstances = self
            .assertion
            .circumstances()
            .iter()
            .map(|item| (item.slot(), item.filler()));
        let slots = roles.chain(circumstances).filter_map(|(slot, filler)| {
            let Value::Entity { id, .. } = &filler.value else {
                return None;
            };
            Some(OccurrenceWitness {
                entity: *id,
                slot: Some(slot),
                citation: filler.citation,
            })
        });
        let attribution = self.assertion.attribution().iter().filter_map(|step| {
            let (AttributionAgent::Entity(entity), Some(span)) = (&step.agent, step.span) else {
                return None;
            };
            Some(OccurrenceWitness {
                entity: *entity,
                slot: None,
                citation: Citation::Span(span),
            })
        });
        slots.chain(attribution)
    }

    pub fn publish(
        &self,
        txn: &StatementWriteTransaction,
        scope: RowScope,
        origin: AssertionId,
    ) -> StorageResult<()> {
        if origin.ordinal() != self.assertion.id()
            || !assertion_source_is_live(
                &txn.open_table(MEMORIES_TABLE)?,
                scope,
                origin.memory_id(),
            )?
        {
            return Err(crate::SpaceDerivationCorruption::WrongOwner.into());
        }
        let owner = (scope.namespace_id, scope.space_id_bytes);
        let origin = (
            origin.memory_id().to_be_bytes(),
            origin.generation().get(),
            origin.ordinal(),
        );
        let entities = txn.open_table(ENTITIES_TABLE)?;
        let mut by_origin = txn.open_table(ASSERTION_OCCURRENCES_BY_ORIGIN)?;
        let mut by_entity = txn.open_table(ASSERTION_OCCURRENCES_BY_ENTITY)?;
        for (position, witness) in self.witnesses().enumerate() {
            if !relation_endpoint_is_live(&entities, scope, witness.entity)? {
                return Err(crate::SpaceDerivationError::EntityNotFound(witness.entity));
            }
            let entity = witness.entity.to_bytes();
            let position = u32::try_from(position).map_err(|_| corruption())?;
            let value = encode_occurrence(witness)?;
            if let Some(previous) = by_origin.get((owner, origin, position))? {
                if previous.value() != entity
                    || !by_entity
                        .get((owner, entity, origin, position))?
                        .is_some_and(|row| row.value() == value)
                {
                    return Err(corruption());
                }
                continue;
            }
            by_origin.insert((owner, origin, position), entity)?;
            if by_entity
                .insert((owner, entity, origin, position), value)?
                .is_some()
            {
                return Err(corruption());
            }
            PrefixWriter::open(txn)?.change(
                scope,
                IndexPrefix::EntityOccurrence(Some(witness.entity)),
                true,
            )?;
        }
        Ok(())
    }

    /// Withdraw a memory's entity witnesses when its assertion set is replaced or removed.
    pub fn withdraw(
        txn: &StatementWriteTransaction,
        scope: RowScope,
        source: MemoryId,
    ) -> StorageResult<()> {
        let owner = (scope.namespace_id, scope.space_id_bytes);
        let source = source.to_be_bytes();
        let mut by_origin = txn.open_table(ASSERTION_OCCURRENCES_BY_ORIGIN)?;
        let mut by_entity = txn.open_table(ASSERTION_OCCURRENCES_BY_ENTITY)?;
        let first = (owner, (source, 0, 0), 0);
        let last = (owner, (source, u64::MAX, u32::MAX), u32::MAX);
        for row in by_origin.extract_if(first..=last, |_, _| true)? {
            let (key, entity) = row?;
            let (_, origin, position) = key.value();
            let entity = entity.value();
            if by_entity
                .remove((owner, entity, origin, position))?
                .is_none()
            {
                return Err(corruption());
            }
            PrefixWriter::open(txn)?.change(
                scope,
                IndexPrefix::EntityOccurrence(Some(EntityId::from_bytes(entity))),
                false,
            )?;
        }
        Ok(())
    }

    /// Read source-cited occurrences of a live entity in this exact space.
    pub fn lookup(
        txn: &ReadTransaction,
        scope: RowScope,
        entity: EntityId,
        limit: usize,
    ) -> StorageResult<Vec<(AssertionId, OccurrenceWitness)>> {
        Self::lookup_bounded(txn, scope, entity, limit, usize::MAX).map(|page| page.rows)
    }

    /// Visit at most `visits` scoped postings, including rejected source rows.
    pub fn lookup_bounded(
        txn: &ReadTransaction,
        scope: RowScope,
        entity: EntityId,
        limit: usize,
        visits: usize,
    ) -> StorageResult<OccurrencePage> {
        let limit = limit.min(MAX_OCCURRENCE_LOOKUP);
        let mut result = OccurrencePage::default();
        if limit == 0 {
            return Ok(result);
        }
        let by_entity = match txn.open_table(ASSERTION_OCCURRENCES_BY_ENTITY) {
            Ok(table) => table,
            Err(TableError::TableDoesNotExist(_)) => return Ok(result),
            Err(error) => return Err(error.into()),
        };
        if !relation_endpoint_is_live(&txn.open_table(ENTITIES_TABLE)?, scope, entity)? {
            return Ok(result);
        }
        let memories = txn.open_table(MEMORIES_TABLE)?;
        let owner = (scope.namespace_id, scope.space_id_bytes);
        let id = entity.to_bytes();
        let first = (owner, id, ([0; 16], 0, 0), 0);
        let last = (owner, id, ([255; 16], u64::MAX, u32::MAX), u32::MAX);
        for row in by_entity.range(first..=last)?.take(visits) {
            result.visited += 1;
            let (key, value) = row?;
            let (_, _, (memory, generation, ordinal), _) = key.value();
            let memory = MemoryId::from_be_bytes(memory);
            if !assertion_source_is_live(&memories, scope, memory)? {
                continue;
            }
            let origin = DerivationGeneration::new(generation)
                .and_then(|generation| DerivationKey::new(memory, generation))
                .map_err(|_| corruption())?
                .assertion_id(ordinal);
            result
                .rows
                .push((origin, decode_occurrence(entity, value.value())?));
            if result.rows.len() == limit {
                break;
            }
        }
        Ok(result)
    }
}

#[derive(Default)]
pub struct OccurrencePage {
    pub rows: Vec<(AssertionId, OccurrenceWitness)>,
    pub visited: usize,
}

/// A grounded entity occurrence. Attribution witnesses have no structural slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OccurrenceWitness {
    pub entity: EntityId,
    pub slot: Option<StructuralSlot>,
    pub citation: Citation,
}

type OccurrenceOwner = (u32, [u8; 16]);
type OccurrenceOrigin = ([u8; 16], u64, u32);
type OccurrenceOriginKey = (OccurrenceOwner, OccurrenceOrigin, u32);
type OccurrenceEntityKey = (OccurrenceOwner, [u8; 16], OccurrenceOrigin, u32);
type OccurrenceValue = (Option<u8>, u8, u32, u32);

const ASSERTION_OCCURRENCES_BY_ORIGIN: TableDefinition<OccurrenceOriginKey, [u8; 16]> =
    TableDefinition::new("assertion_occurrences_by_origin");
const ASSERTION_OCCURRENCES_BY_ENTITY: TableDefinition<OccurrenceEntityKey, OccurrenceValue> =
    TableDefinition::new("assertion_occurrences_by_entity");

fn encode_occurrence(witness: OccurrenceWitness) -> StorageResult<OccurrenceValue> {
    let slot = witness.slot.map(|slot| slot as u8);
    match witness.citation {
        Citation::Span(span) => Ok((slot, 0, span.start(), span.end())),
        Citation::Creator => Ok((slot, 1, 0, 0)),
        Citation::PrimaryAudience => Ok((slot, 2, 0, 0)),
        Citation::Inferred => Err(corruption()),
    }
}

fn decode_occurrence(
    entity: EntityId,
    (slot, citation, start, end): OccurrenceValue,
) -> StorageResult<OccurrenceWitness> {
    use StructuralSlot::*;
    let slots = [
        Subject,
        Object,
        Recipient,
        Participant,
        Content,
        Origin,
        Destination,
        Qualifiers,
        About,
        Location,
        Time,
        Reason,
        Manner,
        Condition,
        Quantity,
    ];
    let slot = slot
        .map(|tag| slots.get(usize::from(tag)).copied().ok_or_else(corruption))
        .transpose()?;
    let citation = match (citation, start, end) {
        (0, start, end) => Citation::Span(Span::new(start, end).map_err(|_| corruption())?),
        (1, 0, 0) => Citation::Creator,
        (2, 0, 0) => Citation::PrimaryAudience,
        _ => return Err(corruption()),
    };
    Ok(OccurrenceWitness {
        entity,
        slot,
        citation,
    })
}

type StorageResult<T> = Result<T, crate::SpaceDerivationError>;

fn corruption() -> crate::SpaceDerivationError {
    crate::SpaceDerivationCorruption::BodyEncoding.into()
}

/// Withdraw every occurrence and event witness a source contributes.
pub fn forget(txn: &StatementWriteTransaction, source: MemoryId, hard: bool) -> StorageResult<()> {
    withdraw_event_source(txn, source, hard)?;
    if let Some(memory) = txn.open_table(MEMORIES_TABLE)?.get(source.to_be_bytes())? {
        let memory = memory.value();
        let scope = RowScope::from_bytes(memory.namespace_id, memory.space_id_bytes);
        OccurrenceProjection::withdraw(txn, scope, source)?;
    }
    Ok(())
}
