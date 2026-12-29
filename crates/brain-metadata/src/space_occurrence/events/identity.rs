//! The occurrence a telling of an event joins, or the one it starts.
//!
//! A telling is compared only with witnesses already stored that could be
//! the same occurrence: those told in its discourse window, those whose
//! indexed time overlaps the day or finer time it states, and one witness of
//! each occurrence its agents already hold under its sense. Each source is
//! one range read bounded by [`MAX_OCCURRENCE_LOOKUP`], the event store's
//! visit bound for any one posting lookup; the window is the composer's own
//! configured context ([`PrecedingTurns::MAX`]), not a bound of its own.
//! Candidates are compared from the event store's compared witnesses, the
//! match's fields stored inline by event, so a resolve reads one range per
//! candidate occurrence and decodes no stored witness.
//! The first match in that order names the
//! occurrence, so the earliest telling in the window keeps its identity
//! whichever witness is told again.

use brain_core::nodes::statement::EvidenceSpan;
use brain_core::nodes::{OccurrenceMatch, OccurrenceMention};
use redb::StorageError;

use super::occurrence_witnesses::ComparedWitnesses;
use super::{
    corruption, participant_key, EventId, EventIdentity, EventMember, EventProjection, EventRole,
    Id, MemberKey, PostingDimension, PostingKey, ReadableTable, RowScope, StorageResult,
    WriteTransaction, FIRST_MEMBER, MAX_OCCURRENCE_LOOKUP, MEMBERS, POSTINGS, TIMES,
};
use crate::set_members::{refile_occurrence_class, RecentOccurrences};
use crate::tables::memory::{
    session_neighbours, SessionSide, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
};
use brain_core::nodes::PrecedingTurns;
use brain_core::{EntityTypeId, MemoryId};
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
        let postings = txn.open_table(POSTINGS)?;
        let witnesses = ComparedWitnesses::open(txn, scope, mention.sense())?;
        let mut cache = HashMap::new();
        let events = candidates(txn, &witnesses, &postings, scope, mention, &mut cache)?;
        for event in events {
            let mut matches = Vec::new();
            witnesses_of(&witnesses, event, &mut cache, |witness| {
                matches.push(OccurrenceMatch::of(witness, mention));
            })?;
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

/// The stored witnesses of `event` under the telling's sense, at most
/// [`MAX_OCCURRENCE_LOOKUP`]: one range read of the event's compared
/// witnesses, each decoded once per resolve.
fn witnesses_of(
    witnesses: &ComparedWitnesses<impl ReadableTable<(Id, MemberKey), &'static [u8]>>,
    event: EventId,
    cache: &mut HashMap<MemberKey, Option<OccurrenceMention>>,
    mut visit: impl FnMut(&OccurrenceMention),
) -> StorageResult<()> {
    witnesses.of_event(event, MAX_OCCURRENCE_LOOKUP, |key, decode| {
        let witness = match cache.entry(key) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => slot.insert(decode()?),
        };
        if let Some(witness) = witness {
            visit(witness);
        }
        Ok(())
    })
}

/// Every stored witness a telling could join, each read once, in the order
/// the match takes them: the discourse window as given, then witnesses whose
/// indexed time overlaps a day or finer time the telling states, then one
/// witness of each occurrence its agents hold under its sense.
fn candidates(
    txn: &WriteTransaction,
    witnesses: &ComparedWitnesses<impl ReadableTable<(Id, MemberKey), &'static [u8]>>,
    postings: &impl ReadableTable<PostingKey<'static>, ()>,
    scope: RowScope,
    mention: &OccurrenceMention,
    cache: &mut HashMap<MemberKey, Option<OccurrenceMention>>,
) -> StorageResult<Vec<EventId>> {
    let mut seen = HashSet::new();
    let mut found = Vec::new();
    let mut take = |key: MemberKey,
                    load: &mut dyn FnMut() -> StorageResult<Option<OccurrenceMention>>|
     -> StorageResult<()> {
        if let Entry::Vacant(slot) = cache.entry(key) {
            let candidate = load()?;
            let event = EventId::from_bytes(key.1);
            if candidate.is_some() && seen.insert(event) {
                found.push(event);
            }
            slot.insert(candidate);
        }
        Ok(())
    };
    let event = EventProjection::Event.tag();
    for memory in mention.window() {
        let bytes = memory.to_be_bytes();
        let lookup = PostingDimension::Source.key(&bytes);
        let lower = Included((lookup, event, &[][..], FIRST_MEMBER));
        let upper = Excluded((lookup, event + 1, &[][..], FIRST_MEMBER));
        for row in postings.range((lower, upper))?.take(MAX_OCCURRENCE_LOOKUP) {
            let key = row?.0.value().3;
            take(key, &mut || witnesses.get(key))?;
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
                let key = key.value().1;
                take(key, &mut || witnesses.get(key))?;
            }
        }
    }
    let recent = RecentOccurrences::open(txn)?;
    for agent in mention.agents() {
        for event in recent.candidates(scope, agent, mention.sense(), MAX_OCCURRENCE_LOOKUP)? {
            witnesses.of_event(event, 1, |key, decode| take(key, decode))?;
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

    use brain_core::nodes::{
        AssertionTimeBound, EventInterval, Modality, OccurrenceStanding, Polarity, Recurrence,
        StatedInterval,
    };
    use brain_core::time::{TimePoint, TimePrecision};
    use brain_core::{EntityId, StatementObject};

    use brain_core::nodes::MentionParticipant;
    use brain_core::PredicateId;

    use super::super::{
        update_postings, EventMemberBody, EventMemberTime, EventPostingTime, RelationQualification,
        PRECISIONS,
    };
    use super::*;

    fn assertion_time(start: Option<u64>, modality: Modality) -> EventMemberTime {
        let mut bytes = EventPostingTime::ABSENT;
        bytes[..8].copy_from_slice(&1u64.to_le_bytes());
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        bytes[72..76].copy_from_slice(&1u32.to_le_bytes());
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
            bytes[40..44].copy_from_slice(&1u32.to_le_bytes());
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
                modality,
                recurrence: Recurrence::Single,
            },
        }
    }

    #[test]
    fn event_confirmation_requires_a_bound_antecedent() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Antecedent {
            Named,
            ResolvedReference,
            ConflictingRole,
            UnboundActor,
            Intended,
            OtherSpace,
            OtherNamespace,
            DisjointTime,
            Absent,
        }
        use Antecedent::*;

        for (variant, fanout, role) in [
            (Named, 1, EventRole::Theme),
            (ResolvedReference, 7, EventRole::Recipient),
            (ConflictingRole, 4, EventRole::Destination),
            (UnboundActor, 2, EventRole::Instrument),
            (Intended, 1, EventRole::Place),
            (OtherSpace, 6, EventRole::Origin),
            (OtherNamespace, 3, EventRole::Theme),
            (DisjointTime, 5, EventRole::Participant),
            (Absent, 0, EventRole::Theme),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let db = redb::Database::create(dir.path().join("witnesses.redb")).unwrap();
            let scope = RowScope::from_bytes(1, [1; 16]);
            let source_scope = match variant {
                OtherSpace => RowScope::from_bytes(1, [2; 16]),
                OtherNamespace => RowScope::from_bytes(2, [1; 16]),
                _ => scope,
            };
            let actor = EntityId::from_bytes([1; 16]);
            let object = EntityId::from_bytes([2; 16]);
            let sense = PredicateId::from(100 + fanout);
            let event = EventId::from_bytes([3; 16]);
            let fresh = EventId::from_bytes([4; 16]);
            let as_memory = |ordinal| MemoryId::pack(1, ordinal, 1);
            let txn = db.begin_write().unwrap();
            {
                let mut members = txn.open_table(MEMBERS).unwrap();
                for ordinal in 1..=u64::from(fanout) {
                    let source = as_memory(ordinal).to_be_bytes();
                    let prior = if ordinal == 1 {
                        event
                    } else {
                        EventId::from_bytes((u128::from(ordinal) << 64).to_be_bytes())
                    };
                    let member = EventMember {
                        body: EventMemberBody {
                            namespace: source_scope.namespace_id,
                            space: source_scope.space_id_bytes,
                            episode: None,
                            predicate: if ordinal == 1 {
                                sense
                            } else {
                                PredicateId::from(ordinal as u32)
                            },
                            participants: vec![(actor, EventRole::Actor), (object, role)],
                            named: vec![actor, object],
                            object: StatementObject::Entity(object),
                            created_at: None,
                            recorded_at: ordinal,
                            possibly_restated: false,
                        },
                        time: assertion_time(
                            (variant == DisjointTime).then_some(100),
                            if variant == Intended {
                                Modality::Intended
                            } else {
                                Modality::Actual
                            },
                        ),
                    };
                    let key = ((source, 0, 1), prior.to_bytes(), source, 1, 1, 0);
                    members
                        .insert(key, member.encode().unwrap().as_slice())
                        .unwrap();
                    update_postings(&txn, key, &member, true).unwrap();
                }
            }
            txn.commit().unwrap();

            let memory = as_memory(u64::from(fanout) + 1);
            let citation = EvidenceSpan::whole(memory, "observation").unwrap();
            let participants = (variant != UnboundActor)
                .then_some(MentionParticipant {
                    role: EventRole::Actor,
                    entity: actor,
                    named: variant != ResolvedReference,
                })
                .into_iter()
                .chain([MentionParticipant {
                    role,
                    entity: if variant == ConflictingRole {
                        EntityId::from_bytes([5; 16])
                    } else {
                        object
                    },
                    named: true,
                }]);
            let time = (variant == DisjointTime).then(|| {
                StatedInterval::new(EventInterval::new(101, 102).unwrap(), TimePrecision::Nanos)
            });
            let mention = OccurrenceMention::new(
                sense,
                memory,
                participants,
                time,
                (1..=u64::from(fanout)).map(as_memory),
                OccurrenceStanding::Member,
            );
            let txn = db.begin_write().unwrap();
            let telling =
                OccurrenceTelling::resolve(&txn, scope, &mention, fresh, citation).unwrap();
            let expected = match variant {
                Named | ResolvedReference => EventIdentity::Corroborated {
                    id: event,
                    citation,
                },
                _ => EventIdentity::Canonical(fresh),
            };
            assert_eq!(telling.identity(), expected, "{variant:?}");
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
                    time: assertion_time(start, Modality::Actual),
                };
                members
                    .insert(key, member.encode().unwrap().as_slice())
                    .unwrap();
                update_postings(&txn, key, &member, true).unwrap();
            }
            drop(members);
            txn.commit().unwrap();
            let txn = db.begin_write().unwrap();
            let witnesses = ComparedWitnesses::open(&txn, scope, sense).unwrap();
            let postings = txn.open_table(POSTINGS).unwrap();
            let actual = candidates(
                &txn,
                &witnesses,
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
