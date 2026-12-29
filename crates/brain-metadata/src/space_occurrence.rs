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
    Assertion, AttributionAgent, Citation, EventParticipant, EventRole, ReferenceLabel, Role,
    StructuralSlot, Value,
};
use brain_core::time::Span;
use brain_core::{EntityId, MemoryId};
use redb::{ReadTransaction, ReadableTable, TableDefinition, TableError};

use crate::relation::ops::{assertion_source_is_live, relation_endpoint_is_live};
use crate::space_assertion::AssertionProjection;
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
        let roles = self.assertion.roles().iter().map(|role| {
            let qualifier = match role {
                Role::Qualifier { label, .. } => Some(label.as_ref()),
                _ => None,
            };
            (role.slot(), role.filler(), qualifier)
        });
        let circumstances = self
            .assertion
            .circumstances()
            .iter()
            .map(|item| (item.slot(), item.filler(), None));
        let slots = roles
            .chain(circumstances)
            .filter_map(|(slot, filler, qualifier)| {
                let Value::Entity { id, .. } = &filler.value else {
                    return None;
                };
                let bound = qualifier != Some(crate::space_assertion::REFERENT_QUALIFIER);
                Some(OccurrenceWitness {
                    entity: *id,
                    slot: bound.then_some(slot),
                    role_name: filler
                        .schema_role
                        .as_deref()
                        .or(qualifier)
                        .filter(|_| bound)
                        .map(Into::into),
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
                role_name: None,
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
            let value = encode_occurrence(&witness)?;
            let role = (value.0, witness.role_name.as_deref().unwrap_or_default());
            if let Some(previous) = by_origin.get((owner, origin, position))? {
                if previous.value() != (entity, role)
                    || !by_entity
                        .get((owner, entity, role, origin, position))?
                        .is_some_and(|row| row.value() == value)
                {
                    return Err(corruption());
                }
                continue;
            }
            by_origin.insert((owner, origin, position), (entity, role))?;
            if by_entity
                .insert((owner, entity, role, origin, position), value)?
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
            let (entity, slot) = entity.value();
            if by_entity
                .remove((owner, entity, slot, origin, position))?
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
        Self::lookup_prefix(txn, scope, entity, None, limit, visits)
    }

    /// Seek the occurrences where an entity filled exactly this structural role.
    pub fn lookup_role(
        txn: &ReadTransaction,
        scope: RowScope,
        entity: EntityId,
        role: StructuralSlot,
        limit: usize,
        visits: usize,
    ) -> StorageResult<OccurrencePage> {
        Self::lookup_prefix(txn, scope, entity, Some((role, None)), limit, visits)
    }

    /// Seek a named schema or qualifier role within its structural slot.
    pub fn lookup_named_role(
        txn: &ReadTransaction,
        scope: RowScope,
        entity: EntityId,
        role: StructuralSlot,
        name: &str,
        limit: usize,
        visits: usize,
    ) -> StorageResult<OccurrencePage> {
        Self::lookup_prefix(txn, scope, entity, Some((role, Some(name))), limit, visits)
    }

    fn lookup_prefix(
        txn: &ReadTransaction,
        scope: RowScope,
        entity: EntityId,
        role: Option<(StructuralSlot, Option<&str>)>,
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
        use std::ops::Bound::{Excluded, Included};
        let low = ([0; 16], 0, 0);
        let high = ([255; 16], u64::MAX, u32::MAX);
        let (first, last) = match role {
            Some((role, Some(name))) => {
                let key = (Some(role as u8), name);
                (
                    Included((owner, id, key, low, 0)),
                    Included((owner, id, key, high, u32::MAX)),
                )
            }
            Some((role, None)) => (
                Included((owner, id, (Some(role as u8), ""), low, 0)),
                Excluded((owner, id, (Some(role as u8 + 1), ""), low, 0)),
            ),
            None => (
                Included((owner, id, (None, ""), low, 0)),
                Excluded((owner, id, (Some(u8::MAX), ""), low, 0)),
            ),
        };
        for row in by_entity.range((first, last))?.take(visits) {
            result.visited += 1;
            let (key, value) = row?;
            let (_, _, (_, role_name), (memory, generation, ordinal), _) = key.value();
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
                .push((origin, decode_occurrence(entity, role_name, value.value())?));
            if result.rows.len() == limit {
                break;
            }
        }
        Ok(result)
    }
    /// Read each role binding of this occurrence and its shared typed time.
    pub fn participants(
        txn: &ReadTransaction,
        scope: RowScope,
        occurrence: AssertionId,
    ) -> StorageResult<Option<OccurrenceParticipants>> {
        let source = occurrence.memory_id();
        if !assertion_source_is_live(&txn.open_table(MEMORIES_TABLE)?, scope, source)? {
            return Ok(None);
        }
        let by_origin = match txn.open_table(ASSERTION_OCCURRENCES_BY_ORIGIN) {
            Ok(table) => table,
            Err(TableError::TableDoesNotExist(_)) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let by_entity = txn.open_table(ASSERTION_OCCURRENCES_BY_ENTITY)?;
        let owner = (scope.namespace_id, scope.space_id_bytes);
        let key = (
            source.to_be_bytes(),
            occurrence.generation().get(),
            occurrence.ordinal(),
        );
        let entities = txn.open_table(ENTITIES_TABLE)?;
        let mut rows = Vec::new();
        for row in by_origin.range((owner, key, 0)..=(owner, key, u32::MAX))? {
            let (binding, entity_slot) = row?;
            let (entity, slot) = entity_slot.value();
            if slot.0.is_none() {
                continue;
            }
            let position = binding.value().2;
            let id = EntityId::from_bytes(entity);
            if !relation_endpoint_is_live(&entities, scope, id)? {
                continue;
            }
            let record = by_entity
                .get((owner, entity, slot, key, position))?
                .ok_or_else(corruption)?;
            rows.push(decode_occurrence(id, slot.1, record.value())?);
        }
        let Some((id, time)) =
            AssertionProjection::Occurrence(occurrence).time_for_source(txn, source, |_| true)?
        else {
            return Ok(None);
        };
        if id != occurrence {
            return Ok(None);
        }
        Ok(Some(OccurrenceParticipants {
            time: time.projected()?,
            rows,
        }))
    }
}

pub struct OccurrenceParticipants {
    pub time: brain_core::nodes::ProjectedAssertionTime,
    pub rows: Vec<OccurrenceWitness>,
}

#[derive(Default)]
pub struct OccurrencePage {
    pub rows: Vec<(AssertionId, OccurrenceWitness)>,
    pub visited: usize,
}

/// A grounded entity occurrence. Attribution witnesses have no structural slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OccurrenceWitness {
    pub entity: EntityId,
    pub slot: Option<StructuralSlot>,
    pub role_name: Option<Box<str>>,
    pub citation: Citation,
}

type OccurrenceOwner = (u32, [u8; 16]);
type OccurrenceOrigin = ([u8; 16], u64, u32);
type OccurrenceOriginKey = (OccurrenceOwner, OccurrenceOrigin, u32);
type OccurrenceRole<'a> = (Option<u8>, &'a str);
type OccurrenceEntityKey<'a> = (
    OccurrenceOwner,
    [u8; 16],
    OccurrenceRole<'a>,
    OccurrenceOrigin,
    u32,
);
type OccurrenceValue = (Option<u8>, u8, u32, u32);

const ASSERTION_OCCURRENCES_BY_ORIGIN: TableDefinition<
    OccurrenceOriginKey,
    ([u8; 16], OccurrenceRole<'_>),
> = TableDefinition::new("assertion_occurrences_by_origin");
const ASSERTION_OCCURRENCES_BY_ENTITY: TableDefinition<OccurrenceEntityKey<'_>, OccurrenceValue> =
    TableDefinition::new("assertion_occurrences_by_entity");

fn encode_occurrence(witness: &OccurrenceWitness) -> StorageResult<OccurrenceValue> {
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
    role_name: &str,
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
        role_name: (!role_name.is_empty()).then(|| role_name.into()),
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
