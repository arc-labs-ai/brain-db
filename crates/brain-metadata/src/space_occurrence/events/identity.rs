//! The occurrence a telling of an event joins, or the one it starts.
//!
//! A telling is compared only with witnesses already stored that could be
//! the same occurrence: those told in its discourse window, those whose
//! indexed time overlaps the day or finer time it states, and one witness of
//! each occurrence its agents already hold under its sense. Each source is
//! one range read bounded by [`MAX_OCCURRENCE_LOOKUP`], the event store's
//! visit bound for any one posting lookup; the window is the composer's own
//! configured context ([`PrecedingTurns::MAX`]), not a bound of its own.
//! The first match in that order names the
//! occurrence, so the earliest telling in the window keeps its identity
//! whichever witness is told again.

use brain_core::nodes::statement::EvidenceSpan;
use brain_core::nodes::{MentionParticipant, OccurrenceMatch, OccurrenceMention};
use redb::StorageError;

use super::{
    corruption, participant_key, EventId, EventIdentity, EventMember, EventMemberTime,
    EventProjection, EventRole, MemberKey, PostingDimension, ReadableTable, RowScope,
    StorageResult, WriteTransaction, FIRST_MEMBER, MAX_OCCURRENCE_LOOKUP, MEMBERS, POSTINGS, TIMES,
};
use crate::set_members::refile_occurrence_class;
use crate::tables::memory::{
    session_neighbours, SessionSide, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
};
use crate::tables::set_members::{set_rows, SetKey, SetMember, SET_MEMBERS_TABLE};
use brain_core::nodes::PrecedingTurns;
use brain_core::{EntityTypeId, MemoryId};
use std::collections::HashSet;
use std::ops::Bound::{Excluded, Included};

/// How one telling of an event is identified.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OccurrenceTelling {
    identity: EventIdentity<EventId>,
    possibly_restated: bool,
}

impl OccurrenceTelling {
    /// The identity of `mention`, told at `citation`: the first candidate
    /// occurrence one of whose witnesses it matches and none of whose
    /// witnesses it is distinct from, corroborated by `citation`; else a new
    /// occurrence `own`. Every witness of an occurrence is compared, so a
    /// telling never joins an occurrence through an untimed restatement of
    /// it when another of its tellings states a time that separates them. A
    /// telling that is not one actual happening never joins, and nothing
    /// joins it.
    pub fn resolve(
        txn: &WriteTransaction,
        scope: RowScope,
        mention: &OccurrenceMention,
        own: EventId,
        citation: EvidenceSpan,
    ) -> StorageResult<Self> {
        let mut telling = Self {
            identity: EventIdentity::Canonical(own),
            possibly_restated: false,
        };
        if mention.standing() != brain_core::nodes::OccurrenceStanding::Member
            || mention.agents().next().is_none()
        {
            return Ok(telling);
        }
        let mut events: Vec<EventId> = Vec::new();
        for (event, _) in candidates(txn, scope, mention)? {
            if !events.contains(&event) {
                events.push(event);
            }
        }
        for event in events {
            let matches: Vec<OccurrenceMatch> = witnesses_of(txn, scope, mention, event)?
                .iter()
                .map(|witness| OccurrenceMatch::of(witness, mention))
                .collect();
            if matches.contains(&OccurrenceMatch::Distinct) {
                continue;
            }
            if matches.contains(&OccurrenceMatch::Same) {
                telling.identity = EventIdentity::Corroborated {
                    id: event,
                    citation,
                };
                telling.possibly_restated = false;
                return Ok(telling);
            }
            telling.possibly_restated |= matches.contains(&OccurrenceMatch::DistinctByTelling);
        }
        Ok(telling)
    }

    #[must_use]
    pub const fn identity(&self) -> EventIdentity<EventId> {
        self.identity
    }

    /// Only its telling keeps this occurrence apart from an earlier one.
    #[must_use]
    pub const fn possibly_restated(&self) -> bool {
        self.possibly_restated
    }
}

/// The discourse window of `memory`, oldest first, itself included: the
/// memory and the earlier turns of its session its composition is offered
/// beside it ([`PrecedingTurns::MAX`], of the same subject and still live),
/// and the later turns whose compositions are offered it. A memory outside
/// any session is its own window.
pub fn discourse_window(txn: &WriteTransaction, memory: MemoryId) -> StorageResult<Vec<MemoryId>> {
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let Some(row) = memories.get(memory.to_be_bytes())?.map(|row| row.value()) else {
        return Ok(vec![memory]);
    };
    let timeline = txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)?;
    let side = |side| {
        session_neighbours(&timeline, memory, &row, PrecedingTurns::MAX, side)
            .map_err(|_| corruption())
    };
    let (before, after) = (side(SessionSide::Before)?, side(SessionSide::After)?);
    let mut window = Vec::with_capacity(before.len() + after.len() + 1);
    let told_beside = |other: MemoryId| -> StorageResult<bool> {
        Ok(memories.get(other.to_be_bytes())?.is_some_and(|other| {
            let other = other.value();
            other.is_active()
                && other.namespace_id == row.namespace_id
                && other.space_id_bytes == row.space_id_bytes
                && other.subject() == row.subject()
        }))
    };
    for other in before.into_iter().rev() {
        if told_beside(other)? {
            window.push(other);
        }
    }
    window.push(memory);
    for other in after {
        if told_beside(other)? {
            window.push(other);
        }
    }
    Ok(window)
}

/// The stored witness under `key` as the occurrence match reads it; `None`
/// for an authored event, which no telling joins.
fn mention_of(key: MemberKey, member: &EventMember) -> StorageResult<Option<OccurrenceMention>> {
    let EventMemberTime::Assertion { packed, .. } = member.time else {
        return Ok(None);
    };
    let witness = member.occurrence(key);
    let participants = member
        .body
        .participants
        .iter()
        .map(|&(entity, role)| MentionParticipant {
            role,
            entity,
            named: member.body.named.contains(&entity),
        });
    Ok(Some(OccurrenceMention::new(
        member.body.predicate,
        MemoryId::from_be_bytes((key.0).0),
        participants,
        packed.stated_interval()?,
        [],
        witness.standing,
    )))
}

/// The stored witnesses of `event` under the telling's sense, at most
/// [`MAX_OCCURRENCE_LOOKUP`]: one range of the event's postings.
fn witnesses_of(
    txn: &WriteTransaction,
    scope: RowScope,
    mention: &OccurrenceMention,
    event: EventId,
) -> StorageResult<Vec<OccurrenceMention>> {
    let members = txn.open_table(MEMBERS)?;
    let postings = txn.open_table(POSTINGS)?;
    let bytes = event.to_bytes();
    let lookup = PostingDimension::Event.key(&bytes);
    let tag = EventProjection::Event.tag();
    let lower = Included((lookup, tag, &[][..], FIRST_MEMBER));
    let upper = Excluded((lookup, tag + 1, &[][..], FIRST_MEMBER));
    let mut witnesses = Vec::new();
    for row in postings.range((lower, upper))?.take(MAX_OCCURRENCE_LOOKUP) {
        let key = row?.0.value().3;
        let Some(stored) = members.get(key)? else {
            continue;
        };
        let member = EventMember::decode(stored.value())?;
        if member.body.predicate != mention.sense()
            || (member.body.namespace, member.body.space)
                != (scope.namespace_id, scope.space_id_bytes)
        {
            continue;
        }
        witnesses.extend(mention_of(key, &member)?);
    }
    Ok(witnesses)
}

/// Every stored witness a telling could join, each read once, in the order
/// the match takes them: the discourse window as given, then witnesses whose
/// indexed time overlaps a day or finer time the telling states, then one
/// witness of each occurrence its agents hold under its sense.
fn candidates(
    txn: &WriteTransaction,
    scope: RowScope,
    mention: &OccurrenceMention,
) -> StorageResult<Vec<(EventId, OccurrenceMention)>> {
    let members = txn.open_table(MEMBERS)?;
    let postings = txn.open_table(POSTINGS)?;
    let mut seen: HashSet<MemberKey> = HashSet::new();
    let mut found = Vec::new();
    let mut take = |key: MemberKey, found: &mut Vec<(EventId, OccurrenceMention)>| {
        if !seen.insert(key) {
            return Ok::<(), crate::SpaceDerivationError>(());
        }
        let Some(row) = members.get(key)? else {
            return Ok(());
        };
        let member = EventMember::decode(row.value())?;
        if member.body.predicate != mention.sense()
            || (member.body.namespace, member.body.space)
                != (scope.namespace_id, scope.space_id_bytes)
        {
            return Ok(());
        }
        if let Some(candidate) = mention_of(key, &member)? {
            found.push((EventId::from_bytes(key.1), candidate));
        }
        Ok(())
    };
    let event = EventProjection::Event.tag();
    let prefixed = |dimension: PostingDimension, bytes: &[u8]| -> StorageResult<Vec<MemberKey>> {
        let lookup = dimension.key(bytes);
        let lower = Included((lookup, event, &[][..], FIRST_MEMBER));
        let upper = Excluded((lookup, event + 1, &[][..], FIRST_MEMBER));
        let mut keys = Vec::new();
        for row in postings.range((lower, upper))?.take(MAX_OCCURRENCE_LOOKUP) {
            keys.push(row?.0.value().3);
        }
        Ok(keys)
    };
    for memory in mention.window() {
        for key in prefixed(PostingDimension::Source, &memory.to_be_bytes())? {
            take(key, &mut found)?;
        }
    }
    if let Some(stated) = mention.stated().filter(|stated| stated.is_day_or_finer()) {
        let interval = stated.interval();
        let times = txn.open_table(TIMES)?;
        let upper = Excluded((interval.end_unix_nanos(), FIRST_MEMBER));
        for row in times
            .range((Included((0, FIRST_MEMBER)), upper))?
            .rev()
            .take(MAX_OCCURRENCE_LOOKUP)
        {
            let (key, end) = row?;
            if end.value() > interval.start_unix_nanos() {
                take(key.value().1, &mut found)?;
            }
        }
    }
    let sets = txn.open_table(SET_MEMBERS_TABLE)?;
    for agent in mention.agents() {
        let rows = set_rows(
            &sets,
            scope,
            agent,
            SetKey::Occurrences(mention.sense()),
            None,
            MAX_OCCURRENCE_LOOKUP,
        )
        .map_err(|_| corruption())?;
        for row in rows {
            let SetMember::Event(event) = row.member else {
                continue;
            };
            if let Some(&key) = prefixed(PostingDimension::Event, &event.to_bytes())?.first() {
                take(key, &mut found)?;
            }
        }
    }
    Ok(found)
}

/// Refile every stored occurrence whose theme is `entity` in `scope` into or
/// out of its holders' occurrence sets under `class`, after `class` was
/// tagged on `entity` (`tagged`) or removed from it.
pub fn refile_theme_class(
    txn: &WriteTransaction,
    scope: RowScope,
    entity: brain_core::EntityId,
    class: EntityTypeId,
    tagged: bool,
) -> Result<(), StorageError> {
    let storage =
        |error: crate::SpaceDerivationError| StorageError::Io(std::io::Error::other(error));
    let keys: Vec<MemberKey> = {
        let postings = txn
            .open_table(POSTINGS)
            .map_err(|error| storage(error.into()))?;
        let theme = participant_key(entity, EventRole::Theme);
        let lookup = PostingDimension::Role.key(&theme);
        let event = EventProjection::Event.tag();
        let lower = Included((lookup, event, &[][..], FIRST_MEMBER));
        let upper = Excluded((lookup, event + 1, &[][..], FIRST_MEMBER));
        let mut keys = Vec::new();
        for row in postings.range((lower, upper))? {
            keys.push(row?.0.value().3);
        }
        keys
    };
    if keys.is_empty() {
        return Ok(());
    }
    let members = txn
        .open_table(MEMBERS)
        .map_err(|error| storage(error.into()))?;
    for key in keys {
        let Some(row) = members.get(key)? else {
            continue;
        };
        let member = EventMember::decode(row.value()).map_err(storage)?;
        drop(row);
        if (member.body.namespace, member.body.space) == (scope.namespace_id, scope.space_id_bytes)
        {
            refile_occurrence_class(txn, &member.occurrence(key), class, tagged)?;
        }
    }
    Ok(())
}
