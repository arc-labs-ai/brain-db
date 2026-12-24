//! The recent distinct occurrences of one agent under one sense.

use redb::{ReadableTable, Table, TableDefinition};

use super::{table_error, EntityId, EventId, OccurrenceStanding, OccurrenceWitness, PredicateId};
use super::{RowScope, StorageError, WriteTransaction};

type Id = [u8; 16];
type AgentSense = (u32, Id, Id, u32);
type TimeOrder = (u8, u64);
type WitnessTimeKey = (AgentSense, Id, TimeOrder);
type RecentKey = (AgentSense, TimeOrder, Id);

const FIRST_TIME: TimeOrder = (0, u64::MIN);
const LAST_TIME: TimeOrder = (1, u64::MAX);

/// The number of live member witnesses supporting the same occurrence time.
const WITNESS_TIMES: TableDefinition<WitnessTimeKey, u64> =
    TableDefinition::new("agent_occurrence_witness_times");
/// One entry per occurrence in an agent's set under a sense.
const RECENT: TableDefinition<RecentKey, ()> = TableDefinition::new("agent_recent_occurrences");

fn agent_sense(scope: RowScope, agent: EntityId, sense: PredicateId) -> AgentSense {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        agent.to_bytes(),
        sense.raw(),
    )
}

pub struct RecentOccurrences<'txn>(Table<'txn, RecentKey, ()>);

impl<'txn> RecentOccurrences<'txn> {
    pub fn open(txn: &'txn WriteTransaction) -> Result<Self, StorageError> {
        Ok(Self(txn.open_table(RECENT).map_err(table_error)?))
    }

    /// Event time is the greatest indexed interval start among the live member
    /// witnesses that file the occurrence for this agent and sense. The interval
    /// is the one used by `event_resolved_times`: resolved authored time or the
    /// known instant bounds of an assertion. Source and recording times play no
    /// part. An occurrence without an indexed interval follows all timed ones.
    ///
    /// When the set exceeds `limit`, returns the most recent `limit` events,
    /// breaking ties (including untimed events) by ascending event ID. A set
    /// that fits within the limit keeps event-ID match order.
    pub fn candidates(
        &self,
        scope: RowScope,
        agent: EntityId,
        sense: PredicateId,
        limit: usize,
    ) -> Result<Vec<EventId>, StorageError> {
        let prefix = agent_sense(scope, agent, sense);
        let mut rows = self
            .0
            .range((prefix, FIRST_TIME, [0; 16])..=(prefix, LAST_TIME, [u8::MAX; 16]))?;
        let mut events = Vec::new();
        for row in rows.by_ref().take(limit) {
            events.push(EventId::from_bytes(row?.0.value().2));
        }
        if rows.next().transpose()?.is_none() {
            events.sort_unstable();
        }
        Ok(events)
    }
}

fn best_time(
    times: &Table<'_, WitnessTimeKey, u64>,
    prefix: AgentSense,
    event: Id,
) -> Result<Option<TimeOrder>, StorageError> {
    Ok(times
        .range((prefix, event, FIRST_TIME)..=(prefix, event, LAST_TIME))?
        .next()
        .transpose()?
        .map(|(key, _)| key.value().2))
}

/// File or withdraw one live witness's contribution to its agents' event times.
pub fn refile_occurrence_time(
    txn: &WriteTransaction,
    witness: &OccurrenceWitness<'_>,
    start: Option<u64>,
    filed: bool,
) -> Result<(), StorageError> {
    let mut holders = witness.holders().peekable();
    if witness.standing != OccurrenceStanding::Member || holders.peek().is_none() {
        return Ok(());
    }
    let mut times = txn.open_table(WITNESS_TIMES).map_err(table_error)?;
    let mut recent = txn.open_table(RECENT).map_err(table_error)?;
    let event = witness.event.to_bytes();
    let time = start.map_or((1, 0), |start| (0, !start));
    for holder in holders {
        let prefix = agent_sense(witness.scope, holder, witness.sense);
        let previous = best_time(&times, prefix, event)?;
        let key = (prefix, event, time);
        let count = times.get(key)?.map_or(0, |row| row.value());
        let count = if filed {
            count.checked_add(1)
        } else {
            count.checked_sub(1)
        }
        .ok_or_else(|| StorageError::Corrupted("invalid occurrence time witness count".into()))?;
        if count == 0 {
            times.remove(key)?;
        } else {
            times.insert(key, count)?;
        }
        let next = if filed {
            Some(previous.map_or(time, |previous| previous.min(time)))
        } else if count == 0 && previous == Some(time) {
            best_time(&times, prefix, event)?
        } else {
            previous
        };
        if previous != next {
            if let Some(previous) = previous {
                recent.remove((prefix, previous, event))?;
            }
            if let Some(next) = next {
                recent.insert((prefix, next, event), ())?;
            }
        }
    }
    Ok(())
}

pub fn purge(txn: &WriteTransaction, scope: RowScope) -> Result<(), StorageError> {
    let low = (scope.namespace_id, scope.space_id_bytes, [0; 16], u32::MIN);
    let high = (
        scope.namespace_id,
        scope.space_id_bytes,
        [u8::MAX; 16],
        u32::MAX,
    );
    let mut times = txn.open_table(WITNESS_TIMES).map_err(table_error)?;
    for row in times.extract_if(
        (low, [0; 16], FIRST_TIME)..=(high, [u8::MAX; 16], LAST_TIME),
        |_, _| true,
    )? {
        row?;
    }
    let mut recent = txn.open_table(RECENT).map_err(table_error)?;
    for row in recent.extract_if(
        (low, FIRST_TIME, [0; 16])..=(high, LAST_TIME, [u8::MAX; 16]),
        |_, _| true,
    )? {
        row?;
    }
    Ok(())
}

#[cfg(all(test, not(miri)))]
mod tests {
    use brain_core::{nodes::EventRole, StatementId};
    use redb::ReadableTableMetadata;

    use super::*;

    #[test]
    fn recent_occurrences_fall_back_when_the_last_newer_witness_leaves() {
        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("occurrences.redb")).unwrap();
        let txn = db.begin_write().unwrap();
        let scope = RowScope::from_bytes(1, [1; 16]);
        let other_scope = RowScope::from_bytes(1, [2; 16]);
        let agent = EntityId::from_bytes([1; 16]);
        let sense = PredicateId::from(1);
        let occurrence = OccurrenceWitness {
            scope,
            event: EventId::from_bytes([1; 16]),
            sense,
            claim: StatementId::from_bytes([1; 16]),
            participants: &[(agent, EventRole::Actor), (agent, EventRole::Recipient)],
            standing: OccurrenceStanding::Member,
            possibly_restated: false,
        };
        let rival = OccurrenceWitness {
            event: EventId::from_bytes([2; 16]),
            ..occurrence
        };
        let other = OccurrenceWitness {
            scope: other_scope,
            ..occurrence
        };
        let top = |scope| {
            RecentOccurrences::open(&txn)
                .unwrap()
                .candidates(scope, agent, sense, 1)
                .unwrap()
        };
        refile_occurrence_time(&txn, &occurrence, None, true).unwrap();
        refile_occurrence_time(&txn, &rival, Some(1), true).unwrap();
        refile_occurrence_time(&txn, &other, None, true).unwrap();
        refile_occurrence_time(&txn, &occurrence, Some(2), true).unwrap();
        refile_occurrence_time(&txn, &occurrence, Some(2), true).unwrap();
        assert_eq!(top(scope), [occurrence.event]);
        refile_occurrence_time(&txn, &occurrence, Some(2), false).unwrap();
        assert_eq!(top(scope), [occurrence.event]);
        refile_occurrence_time(&txn, &occurrence, Some(2), false).unwrap();
        assert_eq!(top(scope), [rival.event]);
        refile_occurrence_time(&txn, &rival, Some(1), false).unwrap();
        assert_eq!(top(scope), [occurrence.event]);

        super::super::purge_sets(&txn, scope).unwrap();
        assert!(top(scope).is_empty());
        assert_eq!(top(other_scope), [other.event]);
        assert_eq!(txn.open_table(WITNESS_TIMES).unwrap().len().unwrap(), 1);
        assert_eq!(txn.open_table(RECENT).unwrap().len().unwrap(), 1);
    }
}
