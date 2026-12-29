//! Event-time succession: adjacency follows when each memory's event
//! happened, never the order memories were written, linked or replayed in.

use std::time::{Duration, Instant};

use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
use brain_core::time::{TimePoint, TimePrecision};
use brain_core::{
    EdgeKind, EdgeKindRef, MemoryId, MemoryKind, NamespaceId, NodeRef, SessionId, SpaceId,
    TrustTier,
};
use brain_storage::{wal::Lsn, NamespaceUuid, SpaceIdentity};
use redb::{ReadableTable, WriteTransaction};

use super::{
    record_succession_policy, splice, withdraw_from_succession, FollowedLink, FollowedOrdering,
    SuccessionMember, SuccessionWithdrawal, INDEX_ROWS_READ, MEMORY_SUCCESSION_TABLE,
};
use crate::space_link::{
    commit_space_link, link_queue_enqueue, LinkStageOutcome, SourceLinks, SpaceLinkBatch,
    SpaceLinkOutcome, SuccessionPolicy,
};
use crate::tables::edge::{
    client_edge_data, origin as edge_origin, zero_disambiguator, EdgeData, EdgeKey,
    ScopedEdgeWriter, EDGES_TABLE,
};
use crate::tables::entity_mention::SubjectId;
use crate::tables::memory::{flags, MemoryMetadata, MemorySubject, MEMORIES_TABLE};
use crate::tables::scope::RowScope;
use crate::MetadataDb;

const NAMESPACE: NamespaceId = NamespaceId(7);
const PATIENT: SubjectId = SubjectId::from_bytes([0x31; 16]);
const DEPOT: SubjectId = SubjectId::from_bytes([0x32; 16]);
const HIKER: SubjectId = SubjectId::from_bytes([0x33; 16]);
const SECOND: u64 = 1_000_000_000;
const HOUR: u64 = 3_600 * SECOND;
const DAY: u64 = 24 * HOUR;
/// 2026-03-01T00:00Z.
const MARCH_1: u64 = 1_772_323_200 * SECOND;
/// 2026-03-09T00:00Z.
const MARCH_9: u64 = 1_773_014_400 * SECOND;
/// 2026-03-20T00:00Z.
const MARCH_20: u64 = 1_773_964_800 * SECOND;
/// Every memory arrives after the events its source states.
const ARRIVAL: u64 = 1_780_000_000 * SECOND;
const DERIVED_AT: u64 = ARRIVAL + 365 * DAY;

fn identity() -> SpaceIdentity {
    SpaceIdentity::new(
        NamespaceUuid::from_bytes([1; 16]),
        SpaceId::from([8; 16]),
        uuid::Uuid::from_bytes([0x17; 16]),
    )
    .unwrap()
}

fn scope() -> RowScope {
    RowScope::new(NAMESPACE, identity().space())
}

fn mem(slot: u64) -> MemoryId {
    MemoryId::pack(NAMESPACE.raw(), slot, 1)
}

/// Links neighbours up to `window_days` apart, within one session unless
/// `cross_session`.
fn policy(window_days: u64, cross_session: bool) -> SuccessionPolicy {
    SuccessionPolicy::new(window_days * 24 * 3_600, 0.1, cross_session).unwrap()
}

/// One memory of the fixture: its subject, session, arrival and the time its
/// source states, if any. Its encode LSN is its slot.
#[derive(Clone, Copy)]
struct Entry {
    slot: u64,
    subject: Option<SubjectId>,
    session: u64,
    arrived: u64,
    stated: Option<(u64, TimePrecision)>,
}

impl Entry {
    /// A memory whose source states no time, arriving at `arrived`.
    fn arriving(slot: u64, subject: SubjectId, arrived: u64) -> Self {
        Self {
            slot,
            subject: Some(subject),
            session: 1,
            arrived,
            stated: None,
        }
    }

    /// A memory whose source states it was said at `at` to `precision`.
    fn stated(slot: u64, subject: SubjectId, at: u64, precision: TimePrecision) -> Self {
        Self {
            slot,
            subject: Some(subject),
            session: 1,
            arrived: ARRIVAL + slot * SECOND,
            stated: Some((at, precision)),
        }
    }

    fn in_session(self, session: u64) -> Self {
        Self { session, ..self }
    }

    fn source(&self) -> Option<SourceContext> {
        let (at, precision) = self.stated?;
        let created_at =
            CreatedAt::new(TimePoint::Instant(i128::from(at)), precision, None).unwrap();
        Some(
            SourceContext::new(
                SourceContextParts {
                    created_at: Some(created_at),
                    creator: None,
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    attachments: Vec::new(),
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                "note",
            )
            .unwrap(),
        )
    }

    fn row(&self) -> MemoryMetadata {
        let mut row = MemoryMetadata::new_active(
            mem(self.slot),
            NAMESPACE,
            identity().space(),
            SessionId(self.session),
            self.slot,
            1,
            self.subject
                .map(|subject| MemorySubject::new(subject).unwrap()),
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            self.arrived,
        )
        .with_said_at(self.source().as_ref());
        row.encoded_at_lsn = self.slot;
        row
    }
}

/// A space's records store driven through the link pipeline.
struct Store {
    dir: tempfile::TempDir,
    db: MetadataDb,
    slots: Vec<u64>,
    batches: u8,
}

impl Store {
    fn new(entries: &[Entry]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let txn = db.write_txn().unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for entry in entries {
                memories
                    .insert(&mem(entry.slot).to_be_bytes(), entry.row())
                    .unwrap();
            }
        }
        txn.commit().unwrap();
        Self {
            dir,
            db,
            slots: entries.iter().map(|entry| entry.slot).collect(),
            batches: 0,
        }
    }

    fn reopen(self) -> Self {
        let Self {
            dir,
            db,
            slots,
            batches,
        } = self;
        drop(db);
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        Self {
            dir,
            db,
            slots,
            batches,
        }
    }

    /// The record that places `slots`, in that order, under `policy`.
    fn record(&mut self, policy: SuccessionPolicy, slots: &[u64]) -> SpaceLinkBatch {
        self.batches += 1;
        let sources = slots
            .iter()
            .map(|slot| {
                SourceLinks::new(
                    mem(*slot),
                    LinkStageOutcome::Empty,
                    Vec::new(),
                    LinkStageOutcome::Linked,
                )
                .unwrap()
            })
            .collect();
        SpaceLinkBatch::planned(
            identity(),
            NAMESPACE,
            [self.batches; 16],
            DERIVED_AT,
            Some(policy),
            sources,
        )
        .unwrap()
    }

    /// Queues `record`'s sources and commits it at `lsn`; the outcome and
    /// the succession links each source wrote.
    fn commit(&self, record: &SpaceLinkBatch, lsn: u64) -> (SpaceLinkOutcome, Vec<u32>) {
        let txn = self.db.write_txn().unwrap();
        for source in record.sources() {
            link_queue_enqueue(&txn, source.source(), DERIVED_AT).unwrap();
        }
        let applied =
            commit_space_link(txn, record, Lsn(lsn), self.db.history_retention()).unwrap();
        let written = applied
            .settlements()
            .iter()
            .map(|settled| settled.followed_written())
            .collect();
        (*applied.outcome(), written)
    }

    /// Places `slots`, in that order, in one record of their own.
    fn place(&mut self, policy: SuccessionPolicy, slots: &[u64]) -> Vec<u32> {
        let record = self.record(policy, slots);
        let lsn = 100 + u64::from(self.batches);
        self.commit(&record, lsn).1
    }

    fn slot_of(&self, memory: MemoryId) -> u64 {
        *self
            .slots
            .iter()
            .find(|slot| mem(**slot) == memory)
            .expect("an edge endpoint of the fixture")
    }

    /// Every `FollowedBy` edge of the store as `(from, to)` slots, sorted.
    fn followed(&self) -> Vec<(u64, u64)> {
        let rtxn = self.db.read_txn().unwrap();
        let edges = rtxn.open_table(EDGES_TABLE).unwrap();
        let mut out = Vec::new();
        for entry in edges.iter().unwrap() {
            let (key, _) = entry.unwrap();
            let key = EdgeKey::decode(key.value()).unwrap();
            if key.kind != EdgeKindRef::Builtin(EdgeKind::FollowedBy) {
                continue;
            }
            let (NodeRef::Memory(from), NodeRef::Memory(to)) = (key.from, key.to) else {
                continue;
            };
            out.push((self.slot_of(from), self.slot_of(to)));
        }
        out.sort_unstable();
        out
    }

    fn edge(&self, from: u64, to: u64) -> Option<EdgeData> {
        let key = EdgeKey {
            from: NodeRef::Memory(mem(from)),
            kind: EdgeKindRef::Builtin(EdgeKind::FollowedBy),
            to: NodeRef::Memory(mem(to)),
            disambiguator: zero_disambiguator(),
        };
        let rtxn = self.db.read_txn().unwrap();
        let edges = rtxn.open_table(EDGES_TABLE).unwrap();
        let data = edges
            .get(key.encode().as_slice())
            .unwrap()
            .map(|data| data.value());
        data
    }

    /// The succession link from `from` to `to`, if the link pipeline holds
    /// one.
    fn link(&self, from: u64, to: u64) -> Option<FollowedLink> {
        FollowedLink::from_edge(mem(from), mem(to), &self.edge(from, to)?)
    }

    /// Succession index rows naming `slot`.
    fn index_rows(&self, slot: u64) -> usize {
        let rtxn = self.db.read_txn().unwrap();
        let index = rtxn.open_table(MEMORY_SUCCESSION_TABLE).unwrap();
        let rows = index
            .iter()
            .unwrap()
            .filter(|entry| {
                let (key, _) = entry.as_ref().unwrap();
                key.value().ends_with(&mem(slot).to_be_bytes())
            })
            .count();
        rows
    }

    /// Every succession index row, in key order.
    fn index(&self) -> Vec<(Vec<u8>, [u8; 16])> {
        let rtxn = self.db.read_txn().unwrap();
        let index = rtxn.open_table(MEMORY_SUCCESSION_TABLE).unwrap();
        let rows = index
            .iter()
            .unwrap()
            .map(|entry| {
                let (key, span) = entry.unwrap();
                (key.value().to_vec(), span.value())
            })
            .collect();
        rows
    }

    /// Every edge row, forward and reverse.
    fn edges(&self) -> Vec<(Vec<u8>, EdgeData)> {
        let rtxn = self.db.read_txn().unwrap();
        let mut rows = Vec::new();
        for table in [EDGES_TABLE, crate::tables::edge::EDGES_REVERSE_TABLE] {
            let table = rtxn.open_table(table).unwrap();
            for entry in table.iter().unwrap() {
                let (key, data) = entry.unwrap();
                rows.push((key.value().to_vec(), data.value()));
            }
        }
        rows
    }

    /// Tombstones `slot` and takes it off its timelines in one transaction,
    /// as a FORGET does.
    fn forget(&self, slot: u64) -> SuccessionWithdrawal {
        let txn = self.db.write_txn().unwrap();
        let member = {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories
                .get(&mem(slot).to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            let member = SuccessionMember::of(&row);
            row.flags &= !flags::ACTIVE;
            memories.insert(&mem(slot).to_be_bytes(), row).unwrap();
            member
        };
        let withdrawal = {
            let writer = ScopedEdgeWriter::new(&txn, scope(), identity()).unwrap();
            withdraw_from_succession(&txn, Some(&writer), &member, DERIVED_AT + 1).unwrap()
        };
        txn.commit().unwrap();
        withdrawal
    }

    /// A client's own `FollowedBy` edge.
    fn client_link(&self, from: u64, to: u64) {
        let txn = self.db.write_txn().unwrap();
        ScopedEdgeWriter::new(&txn, scope(), identity())
            .unwrap()
            .link(
                NodeRef::Memory(mem(from)),
                EdgeKindRef::Builtin(EdgeKind::FollowedBy),
                NodeRef::Memory(mem(to)),
                zero_disambiguator(),
                &client_edge_data(0.5, edge_origin::EXPLICIT, ARRIVAL),
            )
            .unwrap();
        txn.commit().unwrap();
    }
}

/// Clinic visit notes written out of order: the note of the 9 March visit,
/// written after those of 1 and 20 March, sits between them; the link the two
/// held to each other is retired.
#[test]
fn a_memory_written_after_a_later_event_splices_between_its_neighbours_and_retires_their_link() {
    let mut store = Store::new(&[
        Entry::stated(1, PATIENT, MARCH_1, TimePrecision::Nanos),
        Entry::stated(2, PATIENT, MARCH_20, TimePrecision::Nanos),
        Entry::stated(3, PATIENT, MARCH_9, TimePrecision::Nanos),
    ]);
    let policy = policy(60, false);
    assert_eq!(store.place(policy, &[1]), [0]);
    assert_eq!(store.place(policy, &[2]), [1]);
    assert_eq!(store.followed(), [(1, 2)]);

    assert_eq!(
        store.place(policy, &[3]),
        [2],
        "linked from 1 March and to 20 March"
    );
    assert_eq!(store.followed(), [(1, 3), (3, 2)]);
    let before = store.link(1, 3).unwrap();
    let after = store.link(3, 2).unwrap();
    assert_eq!(before.ordering(), FollowedOrdering::Known);
    assert_eq!(after.ordering(), FollowedOrdering::Known);
    assert_eq!(
        before.weight(),
        policy.weight_at(MARCH_9 - MARCH_1).unwrap(),
        "the weight decays with the event-time gap, not the arrival gap"
    );
    assert_eq!(
        after.weight(),
        policy.weight_at(MARCH_20 - MARCH_9).unwrap()
    );
    assert!(
        after.weight() < before.weight(),
        "eleven days weigh less than eight"
    );
}

/// Warehouse shipment log: a shipment earlier than every placed one gains
/// only a successor, one later than every placed one only a predecessor.
#[test]
fn a_memory_before_the_first_or_after_the_last_links_its_one_neighbour() {
    let dispatched = MARCH_9 + 6 * HOUR;
    let mut store = Store::new(&[
        Entry::stated(1, DEPOT, dispatched, TimePrecision::Second),
        Entry::stated(2, DEPOT, dispatched - 2 * HOUR, TimePrecision::Second),
        Entry::stated(3, DEPOT, dispatched + 5 * HOUR, TimePrecision::Second),
    ]);
    let policy = policy(1, false);
    assert_eq!(store.place(policy, &[1]), [0]);
    assert_eq!(
        store.place(policy, &[2]),
        [1],
        "the earliest shipment precedes the first"
    );
    assert_eq!(
        store.place(policy, &[3]),
        [1],
        "the latest shipment follows the last"
    );
    assert_eq!(store.followed(), [(1, 3), (2, 1)]);
    for (from, to) in [(2, 1), (1, 3)] {
        assert_eq!(
            store.link(from, to).unwrap().ordering(),
            FollowedOrdering::Known
        );
    }
}

/// Hiking chat: two messages stamped with the same instant are ordered by
/// their encode LSN whichever is placed first, and the link records that
/// neither happened before the other.
#[test]
fn neighbours_at_the_same_instant_are_ordered_by_lsn_and_marked_as_a_tie() {
    let summit = MARCH_20 + 11 * HOUR;
    for order in [[4, 9], [9, 4]] {
        let mut store = Store::new(&[
            Entry::stated(4, HIKER, summit, TimePrecision::Nanos),
            Entry::stated(9, HIKER, summit, TimePrecision::Nanos),
        ]);
        let policy = policy(1, false);
        store.place(policy, &order[..1]);
        store.place(policy, &order[1..]);
        assert_eq!(store.followed(), [(4, 9)], "placed {order:?}");
        let link = store.link(4, 9).unwrap();
        assert_eq!(link.ordering(), FollowedOrdering::WithinPrecision);
        assert_eq!(link.weight(), 1.0, "no gap at all");
    }
}

/// Clinic notes stated only to the day: two visits on 9 March are
/// neighbours within precision, the next day's visit follows in known order.
#[test]
fn day_precision_neighbours_on_the_same_day_are_marked_within_precision() {
    let mut store = Store::new(&[
        Entry::stated(1, PATIENT, MARCH_9 + 17 * HOUR, TimePrecision::Day),
        Entry::stated(2, PATIENT, MARCH_9 + 9 * HOUR, TimePrecision::Day),
        Entry::stated(3, PATIENT, MARCH_9 + DAY + 9 * HOUR, TimePrecision::Day),
    ]);
    let policy = policy(7, false);
    store.place(policy, &[3]);
    store.place(policy, &[1]);
    store.place(policy, &[2]);
    assert_eq!(store.followed(), [(1, 3), (2, 1)]);
    assert_eq!(
        store.link(2, 1).unwrap().ordering(),
        FollowedOrdering::WithinPrecision,
        "both lie in 9 March"
    );
    assert_eq!(
        store.link(1, 3).unwrap().ordering(),
        FollowedOrdering::Known,
        "9 March is over before 10 March begins"
    );
    let row = Entry::stated(1, PATIENT, MARCH_9 + 17 * HOUR, TimePrecision::Day).row();
    let time = row.event_time();
    assert_eq!(
        (time.from(), time.at(), time.until()),
        (
            MARCH_9 as i64,
            (MARCH_9 + 17 * HOUR) as i64,
            (MARCH_9 + DAY) as i64
        )
    );
}

/// Warehouse notes: a note whose source states no time happened when it
/// arrived, and sits on the timeline among stated times by that instant.
#[test]
fn a_memory_without_a_stated_time_is_ordered_by_its_arrival() {
    let stated = ARRIVAL + 100 * SECOND;
    let mut store = Store::new(&[
        Entry {
            arrived: ARRIVAL + 500 * SECOND,
            ..Entry::stated(1, DEPOT, stated, TimePrecision::Nanos)
        },
        Entry::arriving(2, DEPOT, ARRIVAL + 50 * SECOND),
        Entry::arriving(3, DEPOT, ARRIVAL + 200 * SECOND),
    ]);
    let arrived = Entry::arriving(2, DEPOT, ARRIVAL + 50 * SECOND)
        .row()
        .event_time();
    assert_eq!(
        (arrived.from(), arrived.at(), arrived.until()),
        (
            (ARRIVAL + 50 * SECOND) as i64,
            (ARRIVAL + 50 * SECOND) as i64,
            (ARRIVAL + 50 * SECOND + 1) as i64
        )
    );
    let policy = policy(1, false);
    store.place(policy, &[3]);
    store.place(policy, &[1]);
    store.place(policy, &[2]);
    assert_eq!(
        store.followed(),
        [(1, 3), (2, 1)],
        "arrived 50 s, stated 100 s, arrived 200 s"
    );
}

/// Hiking chat over two conversations: within-session succession never
/// joins them; across sessions the two interleave on one timeline.
#[test]
fn different_sessions_are_linked_only_when_the_policy_crosses_sessions() {
    let entries = [
        Entry::arriving(1, HIKER, ARRIVAL + 10 * SECOND),
        Entry::arriving(2, HIKER, ARRIVAL + 20 * SECOND).in_session(2),
        Entry::arriving(3, HIKER, ARRIVAL + 30 * SECOND),
        Entry::arriving(4, HIKER, ARRIVAL + 40 * SECOND).in_session(2),
    ];
    let mut within = Store::new(&entries);
    within.place(policy(1, false), &[4, 3, 2, 1]);
    assert_eq!(within.followed(), [(1, 3), (2, 4)]);

    let mut across = Store::new(&entries);
    across.place(policy(1, true), &[4, 3, 2, 1]);
    assert_eq!(across.followed(), [(1, 2), (2, 3), (3, 4)]);
}

/// Memories of other subjects, or of no subject, sit on timelines of their
/// own.
#[test]
fn memories_of_other_subjects_are_never_neighbours() {
    let mut store = Store::new(&[
        Entry::arriving(1, PATIENT, ARRIVAL + 10 * SECOND),
        Entry::arriving(2, DEPOT, ARRIVAL + 20 * SECOND),
        Entry {
            subject: None,
            ..Entry::arriving(3, PATIENT, ARRIVAL + 30 * SECOND)
        },
        Entry::arriving(4, PATIENT, ARRIVAL + 40 * SECOND),
    ]);
    store.place(policy(1, true), &[1, 2, 3, 4]);
    assert_eq!(store.followed(), [(1, 4)]);
}

/// Shipment log: forgetting the middle shipment removes its index rows and
/// its succession links, and links its neighbours; a client's edge stays.
#[test]
fn forget_relinks_the_neighbours_and_removes_the_index_rows() {
    let mut store = Store::new(&[
        Entry::arriving(1, DEPOT, ARRIVAL + 10 * SECOND),
        Entry::arriving(2, DEPOT, ARRIVAL + 20 * SECOND),
        Entry::arriving(3, DEPOT, ARRIVAL + 30 * SECOND),
        Entry::arriving(4, DEPOT, ARRIVAL + 40 * SECOND),
        Entry::arriving(5, DEPOT, ARRIVAL + 50 * SECOND),
    ]);
    let policy = policy(1, false);
    store.place(policy, &[1, 2, 3]);
    store.client_link(2, 5);
    assert_eq!(store.index_rows(2), 2, "a space row and a session row");

    let withdrawal = store.forget(2);
    assert_eq!(
        (
            withdrawal.rows(),
            withdrawal.unlinked(),
            withdrawal.relinked()
        ),
        (2, 2, true)
    );
    assert_eq!(store.index_rows(2), 0);
    assert_eq!(
        store.followed(),
        [(1, 3), (2, 5)],
        "the client's edge stays"
    );
    assert_eq!(
        store.link(1, 3).unwrap().weight(),
        policy.weight_at(20 * SECOND).unwrap()
    );

    // A memory never placed changes nothing.
    assert_eq!(store.forget(4), SuccessionWithdrawal::default());
    assert_eq!(store.followed(), [(1, 3), (2, 5)]);
    // Forgetting an end leaves one neighbour with nothing to relink.
    let withdrawal = store.forget(3);
    assert_eq!(
        (
            withdrawal.rows(),
            withdrawal.unlinked(),
            withdrawal.relinked()
        ),
        (2, 1, false)
    );
    assert_eq!(store.followed(), [(2, 5)]);
}

/// Clinic notes: committing the same link record twice, as WAL replay does,
/// is an exact repeat that changes no index row and no edge; placing an
/// already placed memory again rewrites the same links.
#[test]
fn replaying_a_link_record_changes_nothing() {
    let mut store = Store::new(&[
        Entry::stated(1, PATIENT, MARCH_1, TimePrecision::Day),
        Entry::stated(2, PATIENT, MARCH_20, TimePrecision::Day),
        Entry::stated(3, PATIENT, MARCH_9, TimePrecision::Day),
    ]);
    let policy = policy(60, false);
    let record = store.record(policy, &[2, 1, 3]);
    let (outcome, written) = store.commit(&record, 40);
    assert!(matches!(outcome, SpaceLinkOutcome::Applied(_)));
    assert_eq!(written, [0, 1, 2]);
    let (index, edges) = (store.index(), store.edges());
    assert_eq!(store.followed(), [(1, 3), (3, 2)]);

    let (outcome, written) = store.commit(&record, 40);
    assert!(matches!(outcome, SpaceLinkOutcome::ExactRepeat(_)));
    assert!(written.is_empty());
    assert_eq!(
        (store.index(), store.edges()),
        (index.clone(), edges.clone())
    );

    // Placing 9 March again under a new record finds the same neighbours
    // and rewrites the same links.
    store.place(policy, &[3]);
    assert_eq!((store.index(), store.edges()), (index, edges));
}

/// Hiking chat: the index, the links and the policy a FORGET relinks under
/// all survive a reopen.
#[test]
fn a_reopen_keeps_the_index_the_links_and_the_policy() {
    let mut store = Store::new(&[
        Entry::arriving(1, HIKER, ARRIVAL + 10 * SECOND).in_session(3),
        Entry::arriving(2, HIKER, ARRIVAL + 20 * SECOND).in_session(4),
        Entry::arriving(3, HIKER, ARRIVAL + 30 * SECOND).in_session(3),
    ]);
    store.place(policy(1, true), &[3, 1, 2]);
    let (index, followed) = (store.index(), store.followed());
    assert_eq!(followed, [(1, 2), (2, 3)]);

    let store = store.reopen();
    assert_eq!(store.index(), index);
    assert_eq!(store.followed(), followed);
    // The stored policy links across sessions: forgetting the session-4
    // message joins the two session-3 messages.
    assert!(store.forget(2).relinked());
    assert_eq!(store.followed(), [(1, 3)]);
}

/// Placing a memory reads two index rows, its two neighbours, whatever the
/// timeline holds: 100 and 10,000 placed memories cost the same reads.
#[test]
fn placing_a_memory_reads_two_index_rows_at_any_timeline_length() {
    const PROBES: u64 = 100;
    let policy = policy(1, false);
    let mut reads = Vec::new();
    for placed in [100u64, 10_000] {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        // Placed memories arrive two seconds apart; each probe lands between
        // two of them, spread along the whole timeline.
        let entry = |slot: u64| Entry::arriving(slot, DEPOT, ARRIVAL + slot * 2 * SECOND);
        let probe = |index: u64| Entry {
            arrived: ARRIVAL + (1 + index * (placed - 1) / PROBES) * 2 * SECOND + SECOND,
            ..entry(placed + 1 + index)
        };
        let txn = db.write_txn().unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for slot in 1..=placed {
                memories
                    .insert(&mem(slot).to_be_bytes(), entry(slot).row())
                    .unwrap();
            }
            for index in 0..PROBES {
                let row = probe(index);
                memories
                    .insert(&mem(row.slot).to_be_bytes(), row.row())
                    .unwrap();
            }
        }
        let place = |txn: &WriteTransaction, slot: u64| -> u32 {
            let memories = txn.open_table(MEMORIES_TABLE).unwrap();
            let row = memories
                .get(&mem(slot).to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            let writer = ScopedEdgeWriter::new(txn, scope(), identity()).unwrap();
            splice(
                txn,
                &writer,
                &memories,
                scope(),
                &policy,
                &row,
                DERIVED_AT,
                None,
            )
            .unwrap()
        };
        record_succession_policy(&txn, &policy).unwrap();
        // A fixed permutation, so the timeline is not built in event order.
        let stride = 7_919 % placed;
        for index in 0..placed {
            place(&txn, 1 + (index * stride) % placed);
        }
        let mut rows = Vec::new();
        let mut times = Vec::new();
        for index in 0..PROBES {
            INDEX_ROWS_READ.with(|read| read.set(0));
            let started = Instant::now();
            place(&txn, placed + 1 + index);
            times.push(started.elapsed());
            rows.push(INDEX_ROWS_READ.with(std::cell::Cell::get));
        }
        txn.commit().unwrap();
        times.sort_unstable();
        let p99 = times[(times.len() * 99 / 100).min(times.len() - 1)];
        println!(
            "succession placement over {placed} memories: index rows read per placement \
             max {} min {}, p99 {:?}",
            rows.iter().max().unwrap(),
            rows.iter().min().unwrap(),
            p99
        );
        assert!(rows.iter().all(|read| *read == 2), "{rows:?}");
        assert!(p99 < Duration::from_secs(1), "{p99:?}");
        reads.push(rows);
    }
    assert_eq!(reads[0], reads[1]);
}

/// Succession links have one writer: the link pipeline's succession stage.
/// No other non-test source in the workspace names the succession
/// provenance, and the retired background worker is gone.
#[test]
fn only_the_link_pipeline_writes_succession_links() {
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf();
    let mut writers = Vec::new();
    let mut pending = vec![crates.clone()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if path.is_dir() {
                if !matches!(name.as_str(), "target" | "tests" | "benches") {
                    pending.push(path);
                }
                continue;
            }
            if !name.ends_with(".rs") || name == "tests.rs" || name.ends_with("_tests.rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            let source = text.split("#[cfg(test)]\nmod tests").next().unwrap();
            if source.contains("TEMPORAL_LINKS") {
                writers.push(
                    path.strip_prefix(&crates)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    writers.sort_unstable();
    assert_eq!(
        writers,
        [
            "brain-metadata/src/space_link/succession.rs",
            "brain-metadata/src/tables/edge.rs"
        ]
    );
}
