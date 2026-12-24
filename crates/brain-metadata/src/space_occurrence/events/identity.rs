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
    EventProjection, EventRole, MemberKey, PostingDimension, PostingKey, ReadableTable, RowScope,
    StorageResult, WriteTransaction, FIRST_MEMBER, MAX_OCCURRENCE_LOOKUP, MEMBERS, POSTINGS, TIMES,
};
use crate::set_members::{refile_occurrence_class, RecentOccurrences};
use crate::tables::memory::{
    session_neighbours, SessionSide, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
};
use brain_core::nodes::PrecedingTurns;
use brain_core::{EntityTypeId, MemoryId, PredicateId};
use std::collections::{hash_map::Entry, HashMap, HashSet};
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
        let members = txn.open_table(MEMBERS)?;
        let postings = txn.open_table(POSTINGS)?;
        let mut cache = HashMap::new();
        let events = candidates(txn, &members, &postings, scope, mention, &mut cache)?;
        for event in events {
            let mut matches = Vec::new();
            witnesses_of(
                &members,
                &postings,
                scope,
                mention.sense(),
                event,
                &mut cache,
                |witness| matches.push(OccurrenceMatch::of(witness, mention)),
            )?;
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

fn load_mention(
    members: &impl ReadableTable<MemberKey, &'static [u8]>,
    scope: RowScope,
    sense: PredicateId,
    key: MemberKey,
) -> StorageResult<Option<OccurrenceMention>> {
    let Some(row) = members.get(key)? else {
        return Ok(None);
    };
    let member = EventMember::decode(row.value())?;
    if member.body.predicate != sense || !scope.owns(member.body.namespace, member.body.space) {
        return Ok(None);
    }
    mention_of(key, &member)
}

/// The stored witnesses of `event` under the telling's sense, at most
/// [`MAX_OCCURRENCE_LOOKUP`]: one range of the event's postings.
fn witnesses_of(
    members: &impl ReadableTable<MemberKey, &'static [u8]>,
    postings: &impl ReadableTable<PostingKey<'static>, ()>,
    scope: RowScope,
    sense: PredicateId,
    event: EventId,
    cache: &mut HashMap<MemberKey, Option<OccurrenceMention>>,
    mut visit: impl FnMut(&OccurrenceMention),
) -> StorageResult<()> {
    let bytes = event.to_bytes();
    let lookup = PostingDimension::Event.key(&bytes);
    let tag = EventProjection::Event.tag();
    let lower = Included((lookup, tag, &[][..], FIRST_MEMBER));
    let upper = Excluded((lookup, tag + 1, &[][..], FIRST_MEMBER));
    for row in postings.range((lower, upper))?.take(MAX_OCCURRENCE_LOOKUP) {
        let key = row?.0.value().3;
        let witness = match cache.entry(key) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => slot.insert(load_mention(members, scope, sense, key)?),
        };
        if let Some(witness) = witness {
            visit(witness);
        }
    }
    Ok(())
}

/// Every stored witness a telling could join, each read once, in the order
/// the match takes them: the discourse window as given, then witnesses whose
/// indexed time overlaps a day or finer time the telling states, then one
/// witness of each occurrence its agents hold under its sense.
fn candidates(
    txn: &WriteTransaction,
    members: &impl ReadableTable<MemberKey, &'static [u8]>,
    postings: &impl ReadableTable<PostingKey<'static>, ()>,
    scope: RowScope,
    mention: &OccurrenceMention,
    cache: &mut HashMap<MemberKey, Option<OccurrenceMention>>,
) -> StorageResult<Vec<EventId>> {
    let mut seen = HashSet::new();
    let mut found = Vec::new();
    let mut take = |key: MemberKey| -> StorageResult<()> {
        if let Entry::Vacant(slot) = cache.entry(key) {
            let candidate = load_mention(members, scope, mention.sense(), key)?;
            let event = EventId::from_bytes(key.1);
            if candidate.is_some() && seen.insert(event) {
                found.push(event);
            }
            slot.insert(candidate);
        }
        Ok(())
    };
    let event = EventProjection::Event.tag();
    let prefixed =
        |dimension: PostingDimension, bytes: &[u8], limit| -> StorageResult<Vec<MemberKey>> {
            let lookup = dimension.key(bytes);
            let lower = Included((lookup, event, &[][..], FIRST_MEMBER));
            let upper = Excluded((lookup, event + 1, &[][..], FIRST_MEMBER));
            let mut keys = Vec::new();
            for row in postings.range((lower, upper))?.take(limit) {
                keys.push(row?.0.value().3);
            }
            Ok(keys)
        };
    for memory in mention.window() {
        for key in prefixed(
            PostingDimension::Source,
            &memory.to_be_bytes(),
            MAX_OCCURRENCE_LOOKUP,
        )? {
            take(key)?;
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
                take(key.value().1)?;
            }
        }
    }
    let recent = RecentOccurrences::open(txn)?;
    for agent in mention.agents() {
        for event in recent.candidates(scope, agent, mention.sense(), MAX_OCCURRENCE_LOOKUP)? {
            if let Some(&key) = prefixed(PostingDimension::Event, &event.to_bytes(), 1)?.first() {
                take(key)?;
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

#[cfg(all(test, not(miri)))]
mod tests {
    use std::cmp::Reverse;

    use brain_core::nodes::{AssertionTimeBound, Modality, Polarity, Recurrence};
    use brain_core::time::{TimePoint, TimePrecision};
    use brain_core::{EntityId, StatementObject};

    use super::super::{
        update_postings, EventMemberBody, EventPostingTime, RelationQualification, PRECISIONS,
    };
    use super::*;

    fn assertion_time(start: Option<u64>) -> EventMemberTime {
        let mut bytes = EventPostingTime::ABSENT;
        bytes[..8].copy_from_slice(&1u64.to_le_bytes());
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        if let Some(start) = start {
            let pack = |time| {
                let point = TimePoint::Instant(i128::from(time));
                let (tag, _) = EventPostingTime::encode_bound(AssertionTimeBound::Known(point));
                (tag, EventPostingTime::pack_bound(point).unwrap())
            };
            let (start_tag, start_bytes) = pack(start);
            let (end_tag, end_bytes) = pack(start + 1);
            bytes[12..24].copy_from_slice(&start_bytes);
            bytes[24..36].copy_from_slice(&end_bytes);
            bytes[52] = PRECISIONS
                .iter()
                .position(|&p| p == TimePrecision::Nanos)
                .unwrap() as u8;
            bytes[53] = start_tag | (end_tag << 3);
        }
        EventMemberTime::Assertion {
            packed: EventPostingTime::from_bytes(bytes).unwrap(),
            qualifications: RelationQualification {
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                recurrence: Recurrence::Single,
            },
        }
    }

    #[test]
    fn agent_occurrence_candidates_are_the_most_recent_bounded_set_whatever_the_write_order() {
        let scope = RowScope::from_bytes(1, [1; 16]);
        let agent = EntityId::from_bytes([2; 16]);
        let sense = PredicateId::from(1);
        let limit = MAX_OCCURRENCE_LOOKUP;
        let count = limit + 4;
        let mut primary: Vec<_> = (0..count)
            .map(|index| {
                let event = EventId::from_bytes((index as u128).to_be_bytes());
                let start = (index >= 8).then_some((index / 2) as u64);
                (event, start)
            })
            .collect();
        let newest = count as u64;
        let mut witnesses = primary.clone();
        witnesses.push((primary[0].0, Some(newest)));
        witnesses.push((primary[count - 1].0, Some(0)));
        primary[0].1 = Some(newest);
        primary.sort_unstable_by_key(|&(event, start)| (Reverse(start), event));
        let expected: Vec<_> = primary
            .iter()
            .take(limit)
            .map(|&(event, _)| event)
            .collect();

        let mention = OccurrenceMention::new(
            sense,
            MemoryId::from_be_bytes([0; 16]),
            [MentionParticipant {
                role: EventRole::Actor,
                entity: agent,
                named: true,
            }],
            None,
            [],
            brain_core::nodes::OccurrenceStanding::Member,
        );
        for reverse in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db = redb::Database::create(dir.path().join("occurrences.redb")).unwrap();
            let txn = db.begin_write().unwrap();
            let mut members = txn.open_table(MEMBERS).unwrap();
            for ordinal in 0..witnesses.len() {
                let index = if reverse {
                    witnesses.len() - 1 - ordinal
                } else {
                    ordinal
                };
                let (event, start) = witnesses[index];
                let memory = ((index + 1) as u128).to_be_bytes();
                let key = ((memory, 0, 1), event.to_bytes(), memory, 1, 1, 0);
                let member = EventMember {
                    body: EventMemberBody {
                        namespace: scope.namespace_id,
                        space: scope.space_id_bytes,
                        episode: None,
                        predicate: sense,
                        participants: vec![(agent, EventRole::Actor)],
                        named: vec![agent],
                        object: StatementObject::Entity(agent),
                        created_at: None,
                        recorded_at: (witnesses.len() - index) as u64,
                        possibly_restated: false,
                    },
                    time: assertion_time(start),
                };
                members
                    .insert(key, member.encode().unwrap().as_slice())
                    .unwrap();
                update_postings(&txn, key, &member, true).unwrap();
            }
            drop(members);
            txn.commit().unwrap();
            let txn = db.begin_write().unwrap();
            let members = txn.open_table(MEMBERS).unwrap();
            let postings = txn.open_table(POSTINGS).unwrap();
            let actual = candidates(
                &txn,
                &members,
                &postings,
                scope,
                &mention,
                &mut HashMap::new(),
            )
            .unwrap();
            assert_eq!(actual, expected);
        }
    }
}
