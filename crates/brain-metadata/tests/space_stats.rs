use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
use brain_metadata::space_stats::{
    purge_space_stats, read_space_state, record_transition, RedbSpaceStats, SpaceStatsError,
    SpaceStatsHeader, StatsAnswer, StatsBudget, StatsDimension, StatsImage, StatsProvider,
    StatsWork, SPACE_STATS_TABLE,
};
use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{
    memory_vector_pointer_put, memory_vector_pointer_remove, MetadataDb, RowScope, SealedUnder,
    VectorPointer,
};
use brain_protocol::ops::space_state::{Known, UnknownReason};
use brain_storage::recovery::MetadataSink;
use brain_storage::wal::payload::{UpdateKindPayload, WalPayload};
use proptest::prelude::*;
use redb::{Database, ReadTransaction, ReadableDatabase, ReadableTable, WriteTransaction};
use roaring::RoaringTreemap;

const NAMESPACE: u32 = 7;
const SPACE: [u8; 16] = [4; 16];
const DAY: u64 = 86_400_000_000_000;
const MAX_SLOT: u64 = (1 << 48) - 1;

fn scope() -> RowScope {
    RowScope::from_bytes(NAMESPACE, SPACE)
}

fn seed_ready(txn: &WriteTransaction) {
    let key = (NAMESPACE, SPACE, 0xff, 0, 0);
    let ready = SpaceStatsHeader::ready(Default::default());
    txn.open_table(SPACE_STATS_TABLE)
        .unwrap()
        .insert(key, ready.encode_for(&key).as_slice())
        .unwrap();
    txn.open_table(MEMORIES_TABLE).unwrap();
}

fn database() -> Database {
    let db = Database::builder()
        .create_with_backend(redb::backends::InMemoryBackend::new())
        .unwrap();
    let txn = db.begin_write().unwrap();
    seed_ready(&txn);
    txn.commit().unwrap();
    db
}

#[derive(Clone, Debug)]
struct Facets {
    kind: u8,
    session: u64,
    day: u32,
    active: bool,
}

fn row(slot: u64, facets: &Facets) -> MemoryMetadata {
    let created = DAY * u64::from(facets.day);
    let mut row = MemoryMetadata::new_active(
        MemoryId::pack(NAMESPACE, slot, 1),
        NamespaceId::from(NAMESPACE),
        SpaceId::from(SPACE),
        SessionId(facets.session),
        slot,
        1,
        None,
        TrustTier::Observed,
        MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        created,
    );
    row.kind = facets.kind;
    if !facets.active {
        row.flags &= !flags::ACTIVE;
        row.tombstoned_at_unix_nanos = Some(created + 1);
    }
    row
}

fn write_row(
    txn: &WriteTransaction,
    id: MemoryId,
    after: Option<&MemoryMetadata>,
) -> Result<StatsWork, SpaceStatsError> {
    let mut rows = txn.open_table(MEMORIES_TABLE)?;
    let before = rows.get(id.to_be_bytes())?.map(|row| row.value());
    match after {
        Some(row) => {
            rows.insert(id.to_be_bytes(), row)?;
        }
        None => {
            rows.remove(id.to_be_bytes())?;
        }
    }
    record_transition(
        txn,
        &StatsBudget::PER_SPACE,
        before.as_ref().map(StatsImage::of),
        after.map(StatsImage::of),
    )
}

fn recount(txn: &ReadTransaction, dimension: StatsDimension) -> RoaringTreemap {
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| entry.unwrap().1.value())
        .filter(|row| {
            if row.flags & flags::ACTIVE == 0 {
                return dimension == StatsDimension::Tombstoned;
            }
            match dimension {
                StatsDimension::Kind(kind) => row.kind == kind,
                StatsDimension::Session(session) => row.session_id == session,
                StatsDimension::Day(day) => row.created_at_unix_nanos / DAY == u64::from(day),
                StatsDimension::Tombstoned => false,
            }
        })
        .map(|row| row.slot_id)
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 48,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn stats_match_exact_counts(
        mutations in prop::collection::vec(
            (
                prop::sample::select(vec![0, 1, 65_535, 65_536, MAX_SLOT - 1, MAX_SLOT]),
                prop::option::of((0..3u8, 0..3u64, 0..3u32, any::<bool>())),
            ),
            1..48,
        )
    ) {
        let db = database();
        for (slot, facets) in mutations {
            let after = facets.map(|(kind, session, day, active)| row(slot, &Facets {
                kind, session, day, active,
            }));
            let txn = db.begin_write().unwrap();
            let _work = write_row(&txn, MemoryId::pack(NAMESPACE, slot, 1), after.as_ref()).unwrap();
            txn.commit().unwrap();

            let txn = db.begin_read().unwrap();
            let stats = RedbSpaceStats::new(&txn, scope());
            let dimensions = (0..3).map(StatsDimension::Kind)
                .chain((0..3).map(StatsDimension::Session))
                .chain((0..3).map(StatsDimension::Day))
                .chain([StatsDimension::Tombstoned]);
            for dimension in dimensions {
                let expected = recount(&txn, dimension);
                prop_assert_eq!(stats.cardinality(dimension).unwrap(), StatsAnswer::Exact(expected.len()), "slot {} dimension {:?}", slot, dimension);
                prop_assert_eq!(stats.members(dimension).unwrap(), StatsAnswer::Exact(expected), "slot {} dimension {:?}", slot, dimension);
            }
        }
    }
}

#[test]
fn stats_match_exact_counts_packed_slot_endpoints_and_replay() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("records.redb");
    let db = MetadataDb::open(&path).unwrap();
    let facets = Facets {
        kind: 0,
        session: 0,
        day: 0,
        active: true,
    };
    let txn = db.write_txn().unwrap();
    seed_ready(&txn);
    for slot in [0, MAX_SLOT] {
        let _work = write_row(
            &txn,
            MemoryId::pack(NAMESPACE, slot, 1),
            Some(&row(slot, &facets)),
        )
        .unwrap();
    }
    txn.commit().unwrap();

    let overflow = MAX_SLOT + 1;
    let mut outside = row(1, &facets);
    outside.slot_id = overflow;
    let txn = db.write_txn().unwrap();
    assert!(matches!(
        write_row(&txn, MemoryId::pack(NAMESPACE, 1, 1), Some(&outside)),
        Err(SpaceStatsError::SlotOutOfRange(slot)) if slot == overflow
    ));
    txn.abort().unwrap();

    let txn = db.read_txn().unwrap();
    let endpoints: RoaringTreemap = [0, MAX_SLOT].into_iter().collect();
    assert_eq!(recount(&txn, StatsDimension::Kind(0)), endpoints);
    assert_eq!(
        RedbSpaceStats::new(&txn, scope())
            .members(StatsDimension::Kind(0))
            .unwrap(),
        StatsAnswer::Exact(endpoints)
    );
    drop(txn);

    let payload = WalPayload::UpdateKind(UpdateKindPayload {
        memory_id: MemoryId::pack(NAMESPACE, MAX_SLOT, 1),
        new_kind: MemoryKind::Semantic,
    });
    db.apply(1, DAY, &payload).unwrap();
    assert_replayed_endpoints(&db);
    drop(db);

    let db = MetadataDb::open(path).unwrap();
    db.apply(1, DAY, &payload).unwrap();
    assert_replayed_endpoints(&db);
}

fn assert_replayed_endpoints(db: &MetadataDb) {
    let txn = db.read_txn().unwrap();
    let stats = RedbSpaceStats::new(&txn, scope());
    for (kind, slot) in [(0, 0), (1, MAX_SLOT)] {
        let dimension = StatsDimension::Kind(kind);
        let expected: RoaringTreemap = [slot].into_iter().collect();
        assert_eq!(recount(&txn, dimension), expected);
        assert_eq!(
            stats.members(dimension).unwrap(),
            StatsAnswer::Exact(expected)
        );
        assert_eq!(stats.cardinality(dimension).unwrap(), StatsAnswer::Exact(1));
    }
}

#[test]
fn space_state_vector_bytes_follow_committed_placements() {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let memory = row(
        1,
        &Facets {
            kind: 0,
            session: 0,
            day: 0,
            active: true,
        },
    );
    let id = MemoryId::pack(NAMESPACE, 1, 1);
    let txn = db.write_txn().unwrap();
    seed_ready(&txn);
    write_row(&txn, id, Some(&memory)).unwrap();
    txn.commit().unwrap();

    let check = |expected| {
        let state = read_space_state(&db.read_txn().unwrap(), scope()).unwrap();
        assert!(matches!(state.counts, Known::Exact { value } if value.memories == 1));
        assert!(matches!(state.stored_bytes, Known::Exact { value } if value.vectors == expected));
    };
    check(0);
    for offset in [0, 8192] {
        let txn = db.write_txn().unwrap();
        let pointer = VectorPointer::new(1, offset, 0, SealedUnder::Space).unwrap();
        memory_vector_pointer_put(&txn, id, pointer).unwrap();
        txn.commit().unwrap();
        check(brain_storage::frames::VECTOR_BYTES as u64);
    }
    let txn = db.write_txn().unwrap();
    memory_vector_pointer_remove(&txn, id).unwrap();
    txn.abort().unwrap();
    check(brain_storage::frames::VECTOR_BYTES as u64);
    let txn = db.write_txn().unwrap();
    memory_vector_pointer_remove(&txn, id).unwrap();
    txn.commit().unwrap();
    check(0);

    let txn = db.write_txn().unwrap();
    purge_space_stats(&txn, scope()).unwrap();
    txn.commit().unwrap();
    let state = read_space_state(&db.read_txn().unwrap(), scope()).unwrap();
    assert_eq!(
        state.counts,
        Known::Unknown {
            reason: UnknownReason::Unavailable,
        }
    );
}

mod write_cost {
    use super::*;

    fn point_update_cost(population: u64) -> [(usize, usize); 3] {
        let db = database();
        let live = Facets {
            kind: 0,
            session: 0,
            day: 0,
            active: true,
        };
        let txn = db.begin_write().unwrap();
        for slot in 0..population {
            let _work = write_row(
                &txn,
                MemoryId::pack(NAMESPACE, slot, 1),
                Some(&row(slot, &live)),
            )
            .unwrap();
        }
        txn.commit().unwrap();
        let txn = db.begin_read().unwrap();
        assert_eq!(
            RedbSpaceStats::new(&txn, scope())
                .cardinality(StatsDimension::Kind(0))
                .unwrap(),
            StatsAnswer::Exact(population)
        );
        drop(txn);

        let slot = 100_000;
        let id = MemoryId::pack(NAMESPACE, slot, 1);
        let live_row = row(slot, &live);
        let tombstone = row(
            slot,
            &Facets {
                active: false,
                ..live
            },
        );
        [Some(&live_row), Some(&tombstone), None].map(|after| {
            let txn = db.begin_write().unwrap();
            let work = write_row(&txn, id, after).unwrap();
            txn.commit().unwrap();
            (work.bitmap_rows(), work.cardinality_rows())
        })
    }

    #[test]
    fn stats_write_work_is_constant() {
        let small = point_update_cost(1_000);
        let large = point_update_cost(100_000);
        assert_eq!(small, large);
        assert_eq!(small, [(6, 6), (8, 8), (2, 2)]);
    }
}

#[test]
fn space_state_read_work_is_constant() {
    use brain_core::{EntityId, EntityTypeId};
    use brain_metadata::space_stats::GraphRowTable;
    use brain_metadata::tables::entity::{EntityMetadata, ENTITIES_TABLE};
    use redb::{BackendError, StorageBackend};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[derive(Debug)]
    struct CountedBackend {
        storage: redb::backends::InMemoryBackend,
        reads: Arc<AtomicUsize>,
    }

    impl StorageBackend for CountedBackend {
        fn len(&self) -> Result<u64, BackendError> {
            self.storage.len()
        }

        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.storage.read(offset, out)
        }

        fn set_len(&self, len: u64) -> Result<(), BackendError> {
            self.storage.set_len(len)
        }

        fn sync_data(&self) -> Result<(), BackendError> {
            self.storage.sync_data()
        }

        fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
            self.storage.write(offset, data)
        }
    }

    fn read_work(population: u64) -> (usize, usize) {
        let reads = Arc::new(AtomicUsize::new(0));
        let db = Database::builder()
            .set_cache_size(0)
            .create_with_backend(CountedBackend {
                storage: redb::backends::InMemoryBackend::new(),
                reads: reads.clone(),
            })
            .unwrap();
        let txn = db.begin_write().unwrap();
        seed_ready(&txn);
        let live = Facets {
            kind: 0,
            session: 0,
            day: 0,
            active: true,
        };
        let mut entities = txn.open_table(ENTITIES_TABLE).unwrap();
        for slot in 0..population {
            write_row(
                &txn,
                MemoryId::pack(NAMESPACE, slot, 1),
                Some(&row(slot, &live)),
            )
            .unwrap();
            let id = EntityId::from(u128::from(slot).to_be_bytes());
            let entity = EntityMetadata::new_identity(id, scope(), EntityTypeId::from(1), [0; 32]);
            entities
                .put_graph_row(&txn, &id.to_bytes(), &entity)
                .unwrap();
        }
        drop(entities);
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        let before = reads.load(Ordering::Relaxed);
        SpaceStatsHeader::read_scoped(&read, scope())
            .unwrap()
            .unwrap();
        let after_header = reads.load(Ordering::Relaxed);
        let state = read_space_state(&read, scope()).unwrap();
        let after_state = reads.load(Ordering::Relaxed);
        assert!(
            matches!(state.counts, Known::Exact { value } if value.memories == population && value.entities == population)
        );
        (after_header - before, after_state - after_header)
    }

    for population in [100, 10_000] {
        let (header_reads, state_reads) = read_work(population);
        assert!(header_reads > 0, "reads must reach the counted backend");
        assert_eq!(
            state_reads, header_reads,
            "one header lookup at {population} rows"
        );
    }
}
