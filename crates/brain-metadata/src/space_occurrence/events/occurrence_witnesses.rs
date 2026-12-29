//! The event witnesses occurrence identity compares, by event.
//!
//! One row per live event witness, written and removed with its postings,
//! keyed by the event first so an event's witnesses are one range read in
//! witness-key order, the order of the event's own posting range. The value
//! holds every field the occurrence match reads, at fixed offsets, so a
//! candidate is compared without reading or decoding the stored witness.
//!
//! Bytes per row: the key is 92 (the event id, 16, then the witness key: span
//! 24, event 16, fact 16, revision 8, candidate 4, contributor 8);
//! the value is empty for an authored witness, which no telling joins, and
//! otherwise [`HEADER_LEN`] + [`PARTICIPANT_LEN`] per participant:
//!
//! | bytes | field |
//! |---|---|
//! | 0..4 | namespace, u32 LE |
//! | 4..20 | space id |
//! | 20..24 | sense (predicate id), u32 LE |
//! | 24 | standing: member, open-ended, none |
//! | 25 | stated time: 0 none, else 1 + precision index |
//! | 26..34, 34..42 | stated interval start, end: unix nanos, u64 LE (0 when none) |
//! | 42 + 18i .. | participant i: entity id (16), role (1), named (1) |

use brain_core::nodes::{
    EventId, EventInterval, EventRole, MentionParticipant, OccurrenceMention, OccurrenceStanding,
    StatedInterval,
};
use brain_core::{EntityId, MemoryId, PredicateId};
use redb::{ReadableTable, TableDefinition, WriteTransaction};

use super::{
    corruption, EventMember, EventMemberTime, Id, MemberKey, RowScope, StorageResult, FIRST_MEMBER,
    LAST_MEMBER, MAX_OCCURRENCE_LOOKUP, PRECISIONS,
};

const WITNESSES: TableDefinition<(Id, MemberKey), &[u8]> =
    TableDefinition::new("event_occurrence_witnesses");

/// The fixed fields of a joinable witness's value.
const HEADER_LEN: usize = 42;
/// One participant: entity id, role, named.
const PARTICIPANT_LEN: usize = 18;

/// Every [`EventRole`], at the index its discriminant stores.
const ROLES: [EventRole; 12] = [
    EventRole::Actor,
    EventRole::Participant,
    EventRole::Experiencer,
    EventRole::Recipient,
    EventRole::Patient,
    EventRole::Theme,
    EventRole::Origin,
    EventRole::Destination,
    EventRole::Beneficiary,
    EventRole::Instrument,
    EventRole::Place,
    EventRole::Occasion,
];

/// Every [`OccurrenceStanding`], at the index its byte stores.
const STANDINGS: [OccurrenceStanding; 3] = [
    OccurrenceStanding::Member,
    OccurrenceStanding::OpenEnded,
    OccurrenceStanding::None,
];

/// The value stored for the witness `member`: empty when authored.
fn encode(member: &EventMember) -> StorageResult<Vec<u8>> {
    let EventMemberTime::Assertion {
        packed,
        qualifications,
    } = member.time
    else {
        return Ok(Vec::new());
    };
    let body = &member.body;
    let standing = OccurrenceStanding::of(
        qualifications.polarity,
        qualifications.modality,
        qualifications.recurrence,
    );
    let mut bytes = Vec::with_capacity(HEADER_LEN + PARTICIPANT_LEN * body.participants.len());
    bytes.extend_from_slice(&body.namespace.to_le_bytes());
    bytes.extend_from_slice(&body.space);
    bytes.extend_from_slice(&body.predicate.raw().to_le_bytes());
    bytes.push(
        STANDINGS
            .iter()
            .position(|&known| known == standing)
            .ok_or_else(corruption)? as u8,
    );
    match packed.stated_interval()? {
        Some(stated) => {
            let precision = PRECISIONS
                .iter()
                .position(|&known| known == stated.precision())
                .ok_or_else(corruption)?;
            bytes.push(1 + precision as u8);
            bytes.extend_from_slice(&stated.interval().start_unix_nanos().to_le_bytes());
            bytes.extend_from_slice(&stated.interval().end_unix_nanos().to_le_bytes());
        }
        None => bytes.extend_from_slice(&[0; 17]),
    }
    for &(entity, role) in &body.participants {
        bytes.extend_from_slice(&entity.to_bytes());
        bytes.push(role as u8);
        bytes.push(u8::from(body.named.contains(&entity)));
    }
    Ok(bytes)
}

fn u32_at(raw: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(raw[at..at + 4].try_into().unwrap())
}

fn u64_at(raw: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(raw[at..at + 8].try_into().unwrap())
}

/// The witness under `key` as a telling in `scope` under `sense` compares
/// it; `None` when it is authored, of another scope or of another sense.
fn decode(
    key: MemberKey,
    raw: &[u8],
    scope: RowScope,
    sense: PredicateId,
) -> StorageResult<Option<OccurrenceMention>> {
    if raw.is_empty() {
        return Ok(None);
    }
    if raw.len() < HEADER_LEN || !(raw.len() - HEADER_LEN).is_multiple_of(PARTICIPANT_LEN) {
        return Err(corruption());
    }
    let space: Id = raw[4..20].try_into().unwrap();
    if PredicateId::from(u32_at(raw, 20)) != sense || !scope.owns(u32_at(raw, 0), space) {
        return Ok(None);
    }
    let standing = *STANDINGS.get(usize::from(raw[24])).ok_or_else(corruption)?;
    let stated = match raw[25] {
        0 => None,
        tag => {
            let precision = *PRECISIONS
                .get(usize::from(tag - 1))
                .ok_or_else(corruption)?;
            let interval =
                EventInterval::new(u64_at(raw, 26), u64_at(raw, 34)).map_err(|_| corruption())?;
            Some(StatedInterval::new(interval, precision))
        }
    };
    let mut participants = Vec::with_capacity((raw.len() - HEADER_LEN) / PARTICIPANT_LEN);
    for slot in raw[HEADER_LEN..].as_chunks::<PARTICIPANT_LEN>().0 {
        participants.push(MentionParticipant {
            entity: EntityId::from_bytes(slot[..16].try_into().unwrap()),
            role: *ROLES.get(usize::from(slot[16])).ok_or_else(corruption)?,
            named: match slot[17] {
                0 => false,
                1 => true,
                _ => return Err(corruption()),
            },
        });
    }
    Ok(Some(OccurrenceMention::new(
        sense,
        MemoryId::from_be_bytes((key.0).0),
        participants,
        stated,
        [],
        standing,
    )))
}

/// File the witness `member` under `key` (`insert`), or remove it.
pub fn update(
    txn: &WriteTransaction,
    key: MemberKey,
    member: &EventMember,
    insert: bool,
) -> StorageResult<()> {
    let mut witnesses = txn.open_table(WITNESSES)?;
    if insert {
        witnesses.insert((key.1, key), encode(member)?.as_slice())?;
    } else {
        witnesses.remove((key.1, key))?;
    }
    Ok(())
}

/// The compared witnesses a telling in one scope under one sense reads.
pub struct ComparedWitnesses<T> {
    table: T,
    scope: RowScope,
    sense: PredicateId,
}

impl<'txn> ComparedWitnesses<redb::Table<'txn, (Id, MemberKey), &'static [u8]>> {
    pub fn open(
        txn: &'txn WriteTransaction,
        scope: RowScope,
        sense: PredicateId,
    ) -> StorageResult<Self> {
        Ok(Self {
            table: txn.open_table(WITNESSES)?,
            scope,
            sense,
        })
    }
}

impl<T: ReadableTable<(Id, MemberKey), &'static [u8]>> ComparedWitnesses<T> {
    /// The witness under `key`, `None` when absent or not comparable.
    pub fn get(&self, key: MemberKey) -> StorageResult<Option<OccurrenceMention>> {
        let Some(row) = self.table.get((key.1, key))? else {
            return Ok(None);
        };
        decode(key, row.value(), self.scope, self.sense)
    }

    /// The first `limit` witnesses of `event` in witness-key order, never
    /// more than [`MAX_OCCURRENCE_LOOKUP`]. `visit` receives each key and a
    /// decoder it calls only for a witness it has not read yet; the decoder
    /// gives `None` for a witness that is not comparable.
    pub fn of_event(
        &self,
        event: EventId,
        limit: usize,
        mut visit: impl FnMut(
            MemberKey,
            &mut dyn FnMut() -> StorageResult<Option<OccurrenceMention>>,
        ) -> StorageResult<()>,
    ) -> StorageResult<()> {
        let event = event.to_bytes();
        let rows = self
            .table
            .range((event, FIRST_MEMBER)..=(event, LAST_MEMBER))?
            .take(limit.min(MAX_OCCURRENCE_LOOKUP));
        for row in rows {
            let (key, value) = row?;
            let key = key.value().1;
            visit(key, &mut || {
                decode(key, value.value(), self.scope, self.sense)
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use brain_core::nodes::{Modality, Polarity, Recurrence};
    use brain_core::StatementObject;
    use proptest::prelude::*;

    use super::super::{EventMemberBody, EventPostingTime, RelationQualification};
    use super::*;

    #[test]
    fn every_role_and_standing_has_its_own_stored_byte_and_the_key_is_its_documented_size() {
        for (index, role) in ROLES.iter().enumerate() {
            assert_eq!(*role as usize, index);
        }
        for (index, standing) in STANDINGS.iter().enumerate() {
            assert_eq!(
                STANDINGS.iter().position(|known| known == standing),
                Some(index)
            );
        }
        let key: (Id, MemberKey) = ([0; 16], FIRST_MEMBER);
        let bytes = <(Id, MemberKey) as redb::Value>::as_bytes(&key);
        assert_eq!(AsRef::<[u8]>::as_ref(&bytes).len(), 92);
    }

    fn assertion_time(stated: Option<(u64, u64, usize)>) -> StorageResult<EventMemberTime> {
        let mut bytes = [0; EventPostingTime::ENCODED_LEN];
        bytes[..8].copy_from_slice(&1u64.to_le_bytes());
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        bytes[72..76].copy_from_slice(&2u32.to_le_bytes());
        if let Some((start, length, precision)) = stated {
            let pack = |time: u64| {
                let point = brain_core::time::TimePoint::Instant(i128::from(time));
                let (tag, _) = EventPostingTime::encode_bound(
                    brain_core::nodes::AssertionTimeBound::Known(point),
                );
                (tag, EventPostingTime::pack_bound(point).unwrap())
            };
            let (start_tag, start_bytes) = pack(start);
            let (end_tag, end_bytes) = pack(start + length);
            bytes[12..24].copy_from_slice(&start_bytes);
            bytes[24..36].copy_from_slice(&end_bytes);
            bytes[36..40].copy_from_slice(&1u32.to_le_bytes());
            bytes[40..44].copy_from_slice(&2u32.to_le_bytes());
            bytes[52] = precision as u8;
            bytes[53] = start_tag | (end_tag << 3);
        }
        Ok(EventMemberTime::Assertion {
            packed: EventPostingTime::from_bytes(bytes)?,
            qualifications: RelationQualification {
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                recurrence: Recurrence::Single,
            },
        })
    }

    fn member(
        participants: Vec<(EntityId, EventRole)>,
        named: Vec<EntityId>,
        time: EventMemberTime,
    ) -> EventMember {
        EventMember {
            body: EventMemberBody {
                namespace: 3,
                space: [4; 16],
                episode: None,
                predicate: PredicateId::from(7),
                object: StatementObject::Entity(participants[0].0),
                participants,
                named,
                created_at: None,
                recorded_at: 1,
                possibly_restated: false,
            },
            time,
        }
    }

    proptest! {
        /// The stored value is the documented size, and it compares exactly as
        /// the witness it was written from.
        #[test]
        fn a_compared_witness_is_its_documented_size_and_compares_as_the_stored_witness(
            roles in prop::collection::vec((0u8..16, 0usize..ROLES.len(), any::<bool>()), 1..6),
            stated in prop::option::of((0u64..1 << 60, 1u64..1 << 40, 0usize..PRECISIONS.len())),
            memory in any::<[u8; 16]>(),
        ) {
            let participants: Vec<_> = roles
                .iter()
                .map(|&(entity, role, _)| (EntityId::from_bytes([entity; 16]), ROLES[role]))
                .collect();
            let named: Vec<_> = roles
                .iter()
                .filter(|&&(_, _, named)| named)
                .map(|&(entity, _, _)| EntityId::from_bytes([entity; 16]))
                .collect();
            let witness = member(participants.clone(), named.clone(), assertion_time(stated).unwrap());
            let key = ((memory, 0, 1), [9; 16], [8; 16], 1, 1, 0);
            let raw = encode(&witness).unwrap();
            prop_assert_eq!(raw.len(), HEADER_LEN + PARTICIPANT_LEN * participants.len());

            let EventMemberTime::Assertion { packed, .. } = witness.time else { unreachable!() };
            let expected = OccurrenceMention::new(
                PredicateId::from(7),
                MemoryId::from_be_bytes(memory),
                participants.iter().map(|&(entity, role)| MentionParticipant {
                    role,
                    entity,
                    named: named.contains(&entity),
                }),
                packed.stated_interval().unwrap(),
                [],
                OccurrenceStanding::Member,
            );
            let scope = RowScope::from_bytes(3, [4; 16]);
            prop_assert_eq!(decode(key, &raw, scope, PredicateId::from(7)).unwrap(), Some(expected));
            prop_assert_eq!(decode(key, &raw, scope, PredicateId::from(8)).unwrap(), None);
            prop_assert_eq!(
                decode(key, &raw, RowScope::from_bytes(3, [5; 16]), PredicateId::from(7)).unwrap(),
                None
            );
        }
    }

    #[test]
    fn an_authored_witness_stores_no_compared_fields_and_never_compares() {
        let authored = EventMember {
            time: EventMemberTime::Authored(super::super::StoredTime::Unresolved(
                brain_core::nodes::UnresolvedEventTimeReason::Absent,
            )),
            ..member(
                vec![(EntityId::from_bytes([1; 16]), EventRole::Actor)],
                vec![],
                assertion_time(None).unwrap(),
            )
        };
        let raw = encode(&authored).unwrap();
        assert!(raw.is_empty());
        let scope = RowScope::from_bytes(3, [4; 16]);
        assert_eq!(
            decode(FIRST_MEMBER, &raw, scope, PredicateId::from(7)).unwrap(),
            None
        );
    }
}
