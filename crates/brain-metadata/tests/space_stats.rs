use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
use brain_metadata::space_stats::{
    publish_derived_readiness, purge_space_stats, read_space_state, record_transition,
    RedbSpaceStats, SpaceStatsError, SpaceStatsHeader, StatsAnswer, StatsBudget, StatsDimension,
    StatsFacet, StatsImage, StatsProvider, StatsWork, SPACE_STATS_TABLE,
};
use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
use brain_metadata::{
    memory_vector_pointer_put, memory_vector_pointer_remove, MetadataDb, RowScope, SealedUnder,
    VectorPointer,
};
use brain_protocol::ops::space_state::{Count, Known, UnknownReason};
use brain_storage::recovery::MetadataSink;
use brain_storage::{NamespaceUuid, SpaceIdentity};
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

fn seed_published_generation(txn: &WriteTransaction) {
    let identity = SpaceIdentity::new(
        NamespaceUuid::from_bytes([1; 16]),
        scope().space(),
        uuid::Uuid::from_bytes([2; 16]),
    )
    .unwrap();
    let mut owner = [0; 64];
    owner[..16].copy_from_slice(identity.namespace().as_bytes());
    owner[16..32].copy_from_slice(identity.space().0.as_bytes());
    owner[32..48].copy_from_slice(identity.generation().as_bytes());
    txn.open_table(SPACE_RECORDS_OWNER_TABLE)
        .unwrap()
        .insert("generation", owner.as_slice())
        .unwrap();
    txn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            space_key(NAMESPACE, SPACE),
            &SpaceMetadata::new(0, "space".into(), None),
        )
        .unwrap();
    seed_ready(txn);
    publish_derived_readiness(txn, scope(), identity, 0).unwrap();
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
                StatsDimension::Day(day) => row.ingested_at / DAY == u64::from(day),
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
fn stats_match_exact_counts_at_packed_slot_endpoints_across_a_reopen() {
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

    let semantic = Facets { kind: 1, ..facets };
    let txn = db.write_txn().unwrap();
    let _work = write_row(
        &txn,
        MemoryId::pack(NAMESPACE, MAX_SLOT, 1),
        Some(&row(MAX_SLOT, &semantic)),
    )
    .unwrap();
    txn.commit().unwrap();
    assert_moved_endpoints(&db);
    drop(db);

    let db = MetadataDb::open(path).unwrap();
    assert_moved_endpoints(&db);
}

fn assert_moved_endpoints(db: &MetadataDb) {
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
    seed_published_generation(&txn);
    write_row(&txn, id, Some(&memory)).unwrap();
    txn.commit().unwrap();

    let check = |expected| {
        let state =
            read_space_state(&db.read_txn().unwrap(), scope(), DAY, ForgetGrace::DEFAULT).unwrap();
        assert!(matches!(state.counts, Known::Exact { value }
            if value.memories == (Count::Exact { value: 1 })
                && value.forgotten == (Count::Exact { value: 0 })));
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

    let read = db.read_txn().unwrap();
    let mut header = SpaceStatsHeader::read_scoped(&read, scope())
        .unwrap()
        .unwrap();
    drop(read);
    header.saturate(StatsFacet::Restorable);
    let txn = db.write_txn().unwrap();
    let key = (NAMESPACE, SPACE, 0xff, 0, 0);
    txn.open_table(SPACE_STATS_TABLE)
        .unwrap()
        .insert(key, header.encode_for(&key).as_slice())
        .unwrap();
    txn.commit().unwrap();
    let state =
        read_space_state(&db.read_txn().unwrap(), scope(), DAY, ForgetGrace::DEFAULT).unwrap();
    assert!(matches!(state.counts, Known::Exact { value }
        if value.memories == (Count::Exact { value: 1 }) && value.forgotten == Count::Unindexed));

    let txn = db.write_txn().unwrap();
    purge_space_stats(&txn, scope()).unwrap();
    txn.commit().unwrap();
    let state =
        read_space_state(&db.read_txn().unwrap(), scope(), DAY, ForgetGrace::DEFAULT).unwrap();
    assert_eq!(
        state.counts,
        Known::Unknown {
            reason: UnknownReason::Rebuilding,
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
        let small = point_update_cost(10);
        let large = point_update_cost(24);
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

    fn read_work(population: u64) -> usize {
        let reads = Arc::new(AtomicUsize::new(0));
        let db = Database::builder()
            .set_cache_size(0)
            .create_with_backend(CountedBackend {
                storage: redb::backends::InMemoryBackend::new(),
                reads: reads.clone(),
            })
            .unwrap();
        let txn = db.begin_write().unwrap();
        seed_published_generation(&txn);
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
        let state = read_space_state(&read, scope(), DAY, ForgetGrace::DEFAULT).unwrap();
        let after_state = reads.load(Ordering::Relaxed);
        assert!(matches!(state.counts, Known::Exact { value }
                if value.memories == (Count::Exact { value: population })
                    && value.entities == (Count::Exact { value: population })));
        after_state - before
    }

    let small = read_work(10);
    assert!(small > 0, "reads must reach the counted backend");
    assert_eq!(small, read_work(25));
}

#[test]
fn memories_stats_contributions_saturate_and_replay() {
    use std::num::{NonZeroU32, NonZeroU64};

    use brain_core::{
        EntityId, EvidenceRef, ExtractorId, Polarity, PredicateId, Statement, StatementId,
        StatementKind, StatementObject, StatementValue, SubjectRef, WriterChannel,
    };
    use brain_metadata::space_stats::{record_graph_transition, ControlState, GraphCensus};
    use brain_metadata::tables::statement::metadata_from_statement;

    let live = Facets {
        kind: 0,
        session: 1,
        day: 0,
        active: true,
    };
    let forgotten = Facets {
        active: false,
        ..live.clone()
    };
    let mut rows: Vec<_> = (0..12)
        .map(|slot| {
            let mut memory = row(slot, if slot < 6 { &live } else { &forgotten });
            if !memory.is_active() {
                memory.tombstoned_at_unix_nanos = Some(10 + (slot - 6) / 2);
            }
            memory
        })
        .collect();
    rows[11].tombstoned_at_unix_nanos = Some(u64::MAX);
    let mut revised = rows[6].clone();
    revised.tombstoned_at_unix_nanos = Some(14);
    let mut hard = rows[7].clone();
    hard.flags |= flags::HARD_FORGOTTEN;

    let statement = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(EntityId::new()),
        PredicateId::from(7u32),
        StatementObject::Value(StatementValue::Text("blue".into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(0),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        1,
        1,
    );
    let graph = GraphCensus::statement(&metadata_from_statement(&statement, scope()));
    assert_eq!(graph.statements(), 1);

    let db = database();
    let small = StatsBudget::new(NonZeroU64::new(1024).unwrap(), NonZeroU32::new(1).unwrap());
    let txn = db.begin_write().unwrap();
    for memory in &rows {
        record_transition(&txn, &small, None, Some(StatsImage::of(memory))).unwrap();
    }
    record_graph_transition(&txn, scope(), GraphCensus::default(), graph).unwrap();
    txn.commit().unwrap();

    let read = db.begin_read().unwrap();
    let stats = RedbSpaceStats::new(&read, scope());
    assert_eq!(
        stats.restorable_forgotten(12, 2).unwrap(),
        StatsAnswer::Unindexed
    );
    assert_eq!(
        stats.cardinality(StatsDimension::Kind(0)).unwrap(),
        StatsAnswer::Exact(6)
    );
    assert_eq!(stats.statements().unwrap(), StatsAnswer::Exact(1));

    let db = database();
    let header_key = (NAMESPACE, SPACE, 0xff, 0, 0);
    let txn = db.begin_write().unwrap();
    let rebuilding = SpaceStatsHeader::default()
        .with_control(
            Default::default(),
            ControlState::Rebuilding {
                attempt: 1,
                next: 0,
                bytes: 0,
            },
        )
        .unwrap();
    txn.open_table(SPACE_STATS_TABLE)
        .unwrap()
        .insert(header_key, rebuilding.encode_for(&header_key).as_slice())
        .unwrap();
    for memory in &rows {
        write_row(&txn, memory.memory_id(), Some(memory)).unwrap();
    }
    for memory in [&revised, &hard] {
        write_row(&txn, memory.memory_id(), Some(memory)).unwrap();
    }
    record_graph_transition(&txn, scope(), GraphCensus::default(), graph).unwrap();
    txn.commit().unwrap();

    let read = db.begin_read().unwrap();
    let rebuilding = SpaceStatsHeader::read_scoped(&read, scope())
        .unwrap()
        .unwrap();
    let ControlState::Rebuilding { next, .. } = rebuilding.control().1 else {
        panic!("expected an unpublished journal");
    };
    assert_eq!(next, 15);
    assert_eq!(
        RedbSpaceStats::new(&read, scope())
            .restorable_forgotten(12, 2)
            .unwrap(),
        StatsAnswer::Unindexed
    );

    let budget = StatsBudget::PER_SPACE;
    let txn = db.begin_write().unwrap();
    let candidate = SpaceStatsHeader::ready(rebuilding.inactive_bank())
        .replay_candidate(&txn, &budget, scope(), 1, 0..next)
        .unwrap();
    txn.open_table(SPACE_STATS_TABLE)
        .unwrap()
        .insert(header_key, candidate.encode_for(&header_key).as_slice())
        .unwrap();
    txn.commit().unwrap();

    let txn = db.begin_write().unwrap();
    let first = write_row(&txn, rows[8].memory_id(), None).unwrap();
    let second = write_row(&txn, rows[10].memory_id(), None).unwrap();
    assert!((1..=2 * (u64::BITS as usize + 1)).contains(&first.rank_rows()));
    assert_eq!(first.rank_rows(), second.rank_rows());
    assert_eq!(
        write_row(&txn, rows[10].memory_id(), None)
            .unwrap()
            .rank_rows(),
        0
    );
    txn.commit().unwrap();

    let snapshot = db.begin_read().unwrap();
    let stats = RedbSpaceStats::new(&snapshot, scope());
    let memories = snapshot.open_table(MEMORIES_TABLE).unwrap();
    for now in [0, 12, 13, 14, 16, u64::MAX - 1, u64::MAX] {
        let expected = memories
            .iter()
            .unwrap()
            .map(|entry| entry.unwrap().1.value())
            .filter(|memory| {
                memory.is_tombstoned()
                    && !memory.is_hard_forgotten()
                    && memory
                        .tombstoned_at_unix_nanos
                        .is_some_and(|t| t.saturating_add(2) > now)
            })
            .count() as u64;
        assert_eq!(
            stats.restorable_forgotten(now, 2).unwrap(),
            StatsAnswer::Exact(expected),
            "now={now}"
        );
    }

    assert_eq!(stats.statements().unwrap(), StatsAnswer::Exact(1));
    assert_eq!(
        stats.cardinality(StatsDimension::Kind(0)).unwrap(),
        StatsAnswer::Exact(recount(&snapshot, StatsDimension::Kind(0)).len())
    );

    let (bank, _) = candidate.control();
    let rank_root_child = (NAMESPACE, SPACE, bank.flag() | 4, 0, 1);
    let txn = db.begin_write().unwrap();
    assert!(txn
        .open_table(SPACE_STATS_TABLE)
        .unwrap()
        .remove(rank_root_child)
        .unwrap()
        .is_some());
    txn.commit().unwrap();
    let read = db.begin_read().unwrap();
    assert_eq!(
        RedbSpaceStats::new(&read, scope())
            .restorable_forgotten(12, 2)
            .unwrap(),
        StatsAnswer::Unindexed
    );

    let txn = db.begin_write().unwrap();
    write_row(&txn, revised.memory_id(), None).unwrap();
    txn.commit().unwrap();
    let read = db.begin_read().unwrap();
    let stats = RedbSpaceStats::new(&read, scope());
    assert_eq!(
        stats.restorable_forgotten(12, 2).unwrap(),
        StatsAnswer::Unindexed
    );
    assert_eq!(stats.statements().unwrap(), StatsAnswer::Unindexed);
    assert_eq!(
        stats.cardinality(StatsDimension::Kind(0)).unwrap(),
        StatsAnswer::Unindexed
    );
}

fn census_statement() -> brain_core::Statement {
    use brain_core::{
        EntityId, EvidenceRef, ExtractorId, Polarity, PredicateId, Statement, StatementId,
        StatementKind, StatementObject, StatementValue, SubjectRef, WriterChannel,
    };

    Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(EntityId::new()),
        PredicateId::from(7u32),
        StatementObject::Value(StatementValue::Text("blue".into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(0),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        1,
        1,
    )
}

#[cfg(target_os = "linux")]
const CENSUS_CACHE: std::num::NonZeroUsize = std::num::NonZeroUsize::new(1024 * 1024).unwrap();

#[cfg(target_os = "linux")]
fn open_census_records(
    root: &std::path::Path,
) -> (
    MetadataDb,
    brain_metadata::PublishedSpaceRecords,
    brain_metadata::SpacePlacement,
) {
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_metadata::{
        GenerationKeyState, GenerationRootKeys, PublishedSpaceRecords, SpacePlacements,
        SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
    };
    use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
    use std::{num::NonZeroU64, sync::Arc};

    let namespace = NamespaceId::from(NAMESPACE);
    let catalog = NamespaceCatalog::reconcile(root, &[(NAMESPACE, "census".into())]).unwrap();
    let paths = catalog.lookup(namespace).unwrap();
    std::fs::create_dir_all(paths.root()).unwrap();
    let control = MetadataDb::open(paths.metadata_db()).unwrap();
    let limit = NonZeroU64::MIN;
    SpacePlacements::new(control.db(), paths.uuid(), limit)
        .unwrap()
        .initialize()
        .unwrap();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    let signer = LogSigner::generate().unwrap();
    let mut custody = GenerationKeystore::create(
        &root.join("custody"),
        Arc::new(MemoryReplica::new()),
        signer.verifier(),
    )
    .unwrap();

    let mut publication = SpacePublicationContinuation::new(
        &control,
        &catalog,
        namespace,
        &mut custody,
        &ring,
        CENSUS_CACHE,
        limit,
    )
    .unwrap();
    let registration = StagedSpaceRegistration::new(
        paths.uuid(),
        SpaceId::from(SPACE),
        [4; 16],
        19,
        "census".into(),
        None,
    )
    .unwrap();
    let SpaceProvisionOutcome::Published(receipt) =
        publication.provision_first(registration).unwrap()
    else {
        panic!("SPACE_CREATE must publish the fixture space");
    };
    let active = publication
        .active_after_publication(receipt)
        .unwrap()
        .placement();
    let identity = active.intent().identity();
    let generation = SpaceGenerationPaths::new(root, &paths, identity).unwrap();
    let GenerationKeyState::Live(snapshot) = GenerationRootKeys::new(identity, &mut custody, &ring)
        .unwrap()
        .lookup_existing()
        .unwrap()
    else {
        panic!("published space must have a live generation key");
    };

    let pin = PublishedSpaceRecords::pin(&generation, active, snapshot).unwrap();
    let (db, pin) = pin.open_clean_pinned(CENSUS_CACHE).unwrap();
    (db, pin, active)
}

#[cfg(target_os = "linux")]
#[test]
fn memories_stats_census_and_restore_transitions() {
    use brain_core::RequestId;
    use brain_metadata::recovery::memory::seal_encode_payloads;
    use brain_metadata::tables::entity_mention::fixture_entity_keys;
    use brain_metadata::tables::statement::{metadata_from_statement, StatementMetadata};
    use brain_storage::wal::payload::{
        EncodePayload, ForgetMode, ForgetPayload, ForgetReason, ReclaimPayload, RestorePayload,
        SpaceTransactionOperation, SpaceTransactionPayload, WalPayload,
    };
    use brain_storage::wal::record::Lsn;

    let dir = tempfile::tempdir().unwrap();
    let (db, pin, active) = open_census_records(dir.path());
    let txn = db.write_txn().unwrap();
    seed_ready(&txn);
    txn.commit().unwrap();

    let ns = NamespaceId::from(NAMESPACE);
    let space = SpaceId::from(SPACE);
    let check = |now, episodic, semantic, forgotten, statements| {
        let read = db.read_txn().unwrap();
        let stats = RedbSpaceStats::new(&read, scope());
        for (kind, count) in [(0, episodic), (1, semantic)] {
            assert_eq!(
                stats.cardinality(StatsDimension::Kind(kind)).unwrap(),
                StatsAnswer::Exact(count)
            );
        }
        assert_eq!(
            stats.restorable_forgotten(now, 5).unwrap(),
            StatsAnswer::Exact(forgotten)
        );
        assert_eq!(stats.statements().unwrap(), StatsAnswer::Exact(statements));
    };
    let ids = [1, 2, 3].map(|slot| MemoryId::pack(NAMESPACE, slot, 1));
    let keys = fixture_entity_keys();
    for (index, memory_id) in ids.into_iter().enumerate() {
        let sealed =
            seal_encode_payloads(Some(&keys), scope(), memory_id, None, "text", &[]).unwrap();
        let payload = WalPayload::Encode(EncodePayload {
            sealed_source_context: Vec::new(),
            memory_id,
            request_id: RequestId::from([index as u8; 16]),
            space_id: space,
            namespace_id: ns,
            session_id: SessionId(1),
            kind: if index == 0 {
                MemoryKind::Episodic
            } else {
                MemoryKind::Semantic
            },
            salience_initial: 0.5,
            embedding_model_fp: [0; 16],
            sealed_text: sealed.sealed_text,
            text_len: sealed.text_len,
            sealed_vector: sealed.sealed_vector,
            vector_dims: sealed.vector_dims,
            edges: Vec::new(),
            request_hash: [0; 32],
            response_payload: Vec::new(),
            content_hash: None,
            created_at_unix_nanos: 1,
            subject: None,
            tier: TrustTier::Observed as u8,
        });
        let lsn = index as u64 + 1;
        db.apply(lsn, 1, &payload).unwrap();
        db.apply(lsn, 1, &payload).unwrap();
    }
    check(1, 1, 2, 0, 0);

    let mut statement = metadata_from_statement(&census_statement(), scope());
    let statement_key = statement.statement_id_bytes;
    let put_statement = |row: &StatementMetadata| {
        let txn = db.statement_write_txn().unwrap();
        txn.open_statement_rows_mut()
            .unwrap()
            .put_graph_row(&statement_key, row)
            .unwrap();
        txn.commit().unwrap();
    };
    put_statement(&statement);
    put_statement(&statement);
    check(1, 1, 2, 0, 1);
    statement.is_current = 0;
    put_statement(&statement);
    put_statement(&statement);
    check(1, 1, 2, 0, 0);

    let replay_twice = |lsn, at, member| {
        let group = SpaceTransactionPayload::new_group(
            pin.identity(),
            brain_core::TxnId(uuid::Uuid::from_u128(u128::from(lsn))),
            at,
            vec![member],
        )
        .unwrap();
        let group = SpaceTransactionPayload::decode(&group.encode_to_bytes()).unwrap();
        for _ in 0..2 {
            pin.commit_space_transaction_without_keys(&db, ns, active, Lsn(lsn), &group)
                .unwrap();
        }
    };
    let forget = |lsn: u64, at, memory_id, mode| {
        let payload = ForgetPayload {
            memory_id,
            request_id: RequestId::from([lsn as u8; 16]),
            space_id: space,
            namespace_id: ns,
            mode,
            reason: ForgetReason::ClientRequest,
        };
        replay_twice(
            lsn,
            at,
            SpaceTransactionOperation::forget(payload, [lsn as u8; 32], at).unwrap(),
        );
    };
    forget(4, 10, ids[0], ForgetMode::Soft);
    forget(5, 10, ids[1], ForgetMode::Soft);
    forget(6, 11, ids[2], ForgetMode::Soft);
    check(14, 0, 0, 3, 0);
    check(15, 0, 0, 1, 0);

    let restore = RestorePayload {
        memory_id: ids[0],
        request_id: RequestId::from([7; 16]),
        space_id: space,
        namespace_id: ns,
    };
    replay_twice(
        7,
        14,
        SpaceTransactionOperation::restore(restore, [7; 32], 14).unwrap(),
    );
    check(14, 1, 0, 2, 0);
    forget(8, 14, ids[1], ForgetMode::Hard);
    check(14, 1, 0, 1, 0);
    check(16, 1, 0, 0, 0);

    let reclaim = ReclaimPayload {
        slot_id: ids[2].slot(),
        old_version: ids[2].version(),
        new_version: ids[2].version() + 1,
        memory_id: ids[2],
        at_unix_nanos: 16,
    };
    db.apply_reclaim(9, &reclaim).unwrap();
    db.apply_reclaim(9, &reclaim).unwrap();
    check(15, 1, 0, 0, 0);

    let rank_write_work = |population| {
        let db = database();
        let forgotten = Facets {
            kind: 0,
            session: 1,
            day: 0,
            active: false,
        };
        let txn = db.begin_write().unwrap();
        for slot in 1..=population {
            let memory = row(slot, &forgotten);
            write_row(&txn, memory.memory_id(), Some(&memory)).unwrap();
        }
        let id = MemoryId::pack(NAMESPACE, 1, 1);
        let removal = write_row(&txn, id, None).unwrap().rank_rows();
        txn.commit().unwrap();
        let read = db.begin_read().unwrap();
        let stats = RedbSpaceStats::new(&read, scope());
        assert_eq!(
            stats.restorable_forgotten(1, 5).unwrap(),
            StatsAnswer::Exact(population - 1)
        );
        removal
    };
    let small = rank_write_work(4);
    assert!((1..=2 * (u64::BITS as usize + 1)).contains(&small));
    assert_eq!(small, rank_write_work(15));
}

#[cfg(target_os = "linux")]
#[test]
fn memories_stats_rebuild_matches_census_recount() {
    use std::num::NonZeroU64;

    use brain_core::{CacheConsumer, Ceiling, MemoryBudget};
    use brain_metadata::space_stats::{DerivedReadiness, StatsRebuildError, StatsRebuildProgress};
    use brain_metadata::tables::memory::memory_scope_index_put;
    use brain_metadata::{
        apply_memory_count_delta, apply_transition, read_events, read_memory_counts_with_dirty,
        read_pipeline, recount_memory_counts, MemoryCountDelta, Obligation, OperationKey,
        ProgressChange, Stage, Transition, WriteKey,
    };

    let namespace = NamespaceId::from(NAMESPACE);
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let (db, pin, active) = open_census_records(root);
    let identity = active.intent().identity();
    let txn = db.write_txn().unwrap();
    purge_space_stats(&txn, scope()).unwrap();
    for slot in 1..=12 {
        let memory = row(
            slot,
            &Facets {
                kind: (slot % 2) as u8,
                session: 1,
                day: 0,
                active: slot <= 8,
            },
        );
        memory_scope_index_put(&txn, NAMESPACE, SPACE, memory.memory_id_bytes).unwrap();
        write_row(&txn, memory.memory_id(), Some(&memory)).unwrap();
    }
    let dirty = MemoryId::pack(NAMESPACE, 1, 1);
    apply_memory_count_delta(
        &txn,
        scope(),
        identity,
        dirty,
        MemoryCountDelta::new(1, 0, 0, -1, 0),
    )
    .unwrap();
    let stale_count = MemoryId::pack(NAMESPACE, 2, 1);
    apply_memory_count_delta(
        &txn,
        scope(),
        identity,
        stale_count,
        MemoryCountDelta::new(0, 0, 0, 0, 1),
    )
    .unwrap();
    txn.commit().unwrap();

    let old_read = db.read_txn().unwrap();
    let mut stale = pin
        .begin_stats_rebuild(&db, namespace, NonZeroU64::MIN)
        .unwrap();
    let mut candidate = pin
        .begin_stats_rebuild(&db, namespace, NonZeroU64::new(2).unwrap())
        .unwrap();
    assert!(matches!(
        stale.clear_batch(&pin, &db),
        Err(StatsRebuildError::Stale)
    ));
    while !candidate.clear_batch(&pin, &db).unwrap() {}
    let scan = candidate.start_scan().unwrap();
    let file = tempfile::tempfile_in(root).unwrap();
    let grant = MemoryBudget::new(Ceiling::Unsensed)
        .reserve(CacheConsumer::StatsRebuildScans, CENSUS_CACHE.get() as u64)
        .unwrap();
    let write = WriteKey::new(1, 0);
    std::thread::scope(|threads| {
        let worker = threads.spawn(|| scan.run(&pin, &db, file, grant));
        let mut raced = false;
        loop {
            match candidate.advance(&pin, &db).unwrap() {
                StatsRebuildProgress::WaitingForScan => std::thread::yield_now(),
                StatsRebuildProgress::More if !raced => {
                    // The imported page came from the snapshot before this commit.
                    let txn = db.write_txn().unwrap();
                    let memory = row(
                        2,
                        &Facets {
                            kind: 1,
                            session: 2,
                            day: 0,
                            active: false,
                        },
                    );
                    write_row(&txn, memory.memory_id(), Some(&memory)).unwrap();
                    apply_transition(
                        &txn,
                        Transition::new(
                            OperationKey::wal_member(write),
                            write,
                            ProgressChange::Accept {
                                obligations: vec![Obligation::new(Stage::Extraction, [0; 16], 1)],
                            },
                        ),
                    )
                    .unwrap();
                    let pipelines: redb::TableDefinition<(u64, u32), &[u8]> =
                        redb::TableDefinition::new("__settlement_pipelines");
                    assert!(txn
                        .open_table(pipelines)
                        .unwrap()
                        .remove((1, 0))
                        .unwrap()
                        .is_some());
                    txn.commit().unwrap();

                    let metadata = brain_metadata::tables::statement::metadata_from_statement(
                        &census_statement(),
                        scope(),
                    );
                    let txn = db.statement_write_txn().unwrap();
                    txn.open_statement_rows_mut()
                        .unwrap()
                        .put_graph_row(&metadata.statement_id_bytes, &metadata)
                        .unwrap();
                    txn.commit().unwrap();
                    let interim = db.read_txn().unwrap();
                    assert_eq!(
                        RedbSpaceStats::new(&interim, scope())
                            .derived_readiness(identity.generation())
                            .unwrap(),
                        DerivedReadiness::Unpublished,
                    );
                    assert!(
                        read_memory_counts_with_dirty(&interim, scope(), identity, identity, dirty)
                            .unwrap()
                            .1
                    );
                    assert!(read_pipeline(&interim, write).unwrap().is_none());
                    raced = true;
                }
                StatsRebuildProgress::More => {}
                StatsRebuildProgress::Published => break,
            }
        }
        worker.join().unwrap().unwrap();
        assert!(raced);
    });

    assert_eq!(
        RedbSpaceStats::new(&old_read, scope())
            .derived_readiness(identity.generation())
            .unwrap(),
        DerivedReadiness::Unpublished,
    );
    let read = db.read_txn().unwrap();
    let stats = RedbSpaceStats::new(&read, scope());
    let (missed, events) = read_events(&read, 0, 3).unwrap().into_parts();
    assert!(missed.is_none());
    assert_eq!(events.len(), 2);
    assert_eq!(
        stats.derived_readiness(identity.generation()).unwrap(),
        DerivedReadiness::Published {
            watermark: events.last().unwrap().position(),
        },
    );
    for dimension in [
        StatsDimension::Kind(0),
        StatsDimension::Kind(1),
        StatsDimension::Session(1),
        StatsDimension::Day(0),
        StatsDimension::Tombstoned,
    ] {
        assert_eq!(
            stats.cardinality(dimension).unwrap(),
            StatsAnswer::Exact(recount(&read, dimension).len())
        );
    }
    use brain_metadata::tables::statement::OpenStatementRows;
    let statements = read
        .open_statement_rows()
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| entry.unwrap().1.value())
        .filter(|row| row.is_current != 0)
        .count();
    assert_eq!(
        stats.statements().unwrap(),
        StatsAnswer::Exact(statements as u64)
    );
    assert_eq!(statements, 1);
    let rows = read.open_table(MEMORIES_TABLE).unwrap();
    for now in [5_u64, 6] {
        let restorable = rows
            .iter()
            .unwrap()
            .map(|entry| entry.unwrap().1.value())
            .filter(|row| {
                row.is_tombstoned()
                    && !row.is_hard_forgotten()
                    && row.tombstoned_at_unix_nanos.is_some_and(|at| now < at + 5)
            })
            .count();
        assert_eq!(
            stats.restorable_forgotten(now, 5).unwrap(),
            StatsAnswer::Exact(restorable as u64)
        );
    }
    assert_eq!(
        read_memory_counts_with_dirty(&read, scope(), identity, identity, dirty).unwrap(),
        (recount_memory_counts(&read, scope(), dirty).unwrap(), false),
    );
    assert_eq!(
        read_memory_counts_with_dirty(&read, scope(), identity, identity, stale_count).unwrap(),
        (
            recount_memory_counts(&read, scope(), stale_count).unwrap(),
            false
        ),
    );
    assert!(read_pipeline(&read, write).unwrap().is_some());
}

#[test]
fn retained_prefix_observations_match_physical_membership() {
    use brain_core::nodes::relation::ValidityInterval;
    use brain_core::{
        EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, Polarity, PredicateId,
        SourceGroup, Statement, StatementId, StatementKind, StatementObject, StatementValue,
        SubjectRef, WriterChannel,
    };
    use brain_metadata::query_access::{
        ClaimEnd, CursorBudget, CursorStop, EntityBinding, IndexKey, ReadAdmission, ScopedRead,
    };
    use brain_metadata::space_stats::{
        CountPopulation, IndexPrefix, ObservedPrefixCount, PhysicalPrefix, PrefixCount,
        PrefixReader, PrefixWriter,
    };
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, NAME_TAG_LEN};
    use brain_metadata::tables::statement::{metadata_from_statement, StatementVersion};
    use brain_metadata::{
        RecordStamp, VersionDisposition, VersionReclaim, VersionRow, VersionWriter,
    };

    for width in [0u8, 1, 2, 5, 16, 33] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.redb");
        let db = MetadataDb::open(&path).unwrap();
        let own = scope();
        let sibling = RowScope::from_bytes(NAMESPACE, [9; 16]);
        let keys = fixture_entity_keys();
        let first = RecordStamp::new(10, 1, 0);
        let second = RecordStamp::new(20, 2, 0);
        let hub = EntityId::from_bytes([1; 16]);
        let peer = EntityId::from_bytes([2; 16]);
        let common = PredicateId::from(1);
        let rare = PredicateId::from(2);
        let source = MemoryId::pack(NAMESPACE, 1, 1);
        let alternate = MemoryId::pack(NAMESPACE, 2, 1);
        let claim_id = |slot: u8| StatementId::from_bytes([slot; 16]);
        let claim = |scope, slot: u8| {
            let evidence = [
                source,
                if slot.is_multiple_of(2) {
                    source
                } else {
                    alternate
                },
            ]
            .into_iter()
            .enumerate()
            .map(|(index, memory_id)| EvidenceEntry {
                memory_id,
                source_group: SourceGroup::from_group_id(index as u64),
                confidence_milli: 900,
                timestamp_unix_nanos: 10,
                extractor_id: ExtractorId::from(0),
            })
            .collect::<Vec<_>>();
            let statement = Statement::new_root(
                claim_id(slot),
                StatementKind::Fact,
                SubjectRef::Entity(hub),
                if slot == 0 { rare } else { common },
                if slot.is_multiple_of(2) {
                    StatementObject::Entity(peer)
                } else {
                    StatementObject::Value(StatementValue::Text(format!("値 {slot}")))
                },
                Polarity::Affirmed,
                TrustTier::Observed,
                WriterChannel::first_party(0),
                0.9,
                EvidenceRef::inline_from_slice(&evidence),
                ExtractorId::from(0),
                1,
                10,
            );
            metadata_from_statement(&statement, scope)
        };

        let tag = [3; NAME_TAG_LEN];
        let kind = EntityTypeId::from(1u32);
        let write = db.write_txn().unwrap();
        let mut versions = VersionWriter::open(&write, own).unwrap();
        for slot in 0..width {
            StatementVersion::publish(&write, &mut versions, first, claim(own, slot), &keys)
                .unwrap();
        }
        for row in [
            VersionRow::Entity(hub),
            VersionRow::Alias {
                entity_type: kind,
                name_tag: tag,
                entity: hub,
            },
        ] {
            versions
                .put(
                    first,
                    row,
                    ValidityInterval::open_from(Some(0)),
                    VersionDisposition::Value,
                    &[],
                )
                .unwrap();
        }
        drop(versions);
        let mut versions = VersionWriter::open(&write, sibling).unwrap();
        StatementVersion::publish(&write, &mut versions, first, claim(sibling, 0), &keys).unwrap();
        drop(versions);
        let mut materialized = PrefixWriter::open(&write).unwrap();
        if width > 0 {
            materialized
                .change(own, IndexPrefix::Predicate(Some(rare)), true)
                .unwrap();
        }
        drop(materialized);
        write.commit().unwrap();

        let observe = |reader: &PrefixReader<'_>, key, count, children| {
            let population = if matches!(key, IndexKey::Claim(_) | IndexKey::Entity(_)) {
                CountPopulation::PointProbes
            } else {
                CountPopulation::RetainedCandidates
            };
            let count_for = |grant: usize| {
                let mut budget = CursorBudget::new(0, grant, None);
                let observed = reader.observe(key, &mut budget).unwrap();
                assert_eq!(budget.spent(), grant);
                observed
                    .count_for(reader.pin(), PhysicalPrefix::Storage(key), population)
                    .unwrap()
            };
            assert_eq!(
                count_for(count as usize + 2),
                ObservedPrefixCount::Exact(PrefixCount {
                    postings: count,
                    nonempty_children: children
                })
            );
            assert_eq!(
                count_for(count as usize + 1),
                ObservedPrefixCount::Partial {
                    lower: PrefixCount {
                        postings: count,
                        nonempty_children: children
                    },
                    upper: (population == CountPopulation::PointProbes).then_some(1),
                    stop: CursorStop::Work,
                },
            );
        };
        let endpoint = |end, entity, predicate| IndexKey::Endpoint {
            end,
            entity,
            predicate,
        };
        let ranges = [
            (
                IndexKey::Claims,
                width,
                u8::from(width > 0) + u8::from(width > 1),
            ),
            (
                IndexKey::Predicate(rare),
                u8::from(width > 0),
                u8::from(width > 0),
            ),
            (
                endpoint(ClaimEnd::Subject, hub, Some(common)),
                width.saturating_sub(1),
                width.saturating_sub(1),
            ),
            (
                endpoint(ClaimEnd::Object, peer, Some(rare)),
                u8::from(width > 0),
                u8::from(width > 0),
            ),
            (endpoint(ClaimEnd::Subject, peer, None), 0, 0),
            (IndexKey::Source(alternate), width / 2, width / 2),
            (IndexKey::Source(source), width, width),
        ];
        {
            let read = db.read_txn().unwrap();
            let scoped = ScopedRead::open(
                &read,
                own,
                None,
                None,
                ReadAdmission::new(&keys, &|_, _| false, &|_| false),
            )
            .unwrap();
            let reader = PrefixReader::open(&read, own, None).unwrap();
            for (key, count, children) in ranges {
                assert_eq!(
                    scoped
                        .claim_candidates(key)
                        .unwrap()
                        .collect::<Result<Vec<_>, _>>()
                        .unwrap()
                        .len(),
                    count as usize
                );
                observe(&reader, key, u64::from(count), u64::from(children));
            }
            for key in [
                IndexKey::Entity(peer),
                IndexKey::Entities,
                IndexKey::Binding(EntityBinding::Alias(kind, tag)),
            ] {
                observe(&reader, key, 1, 1);
            }
            let other = PrefixReader::open(&read, sibling, None).unwrap();
            observe(&other, IndexKey::Claims, 1, 1);
        }

        if width > 0 {
            let write = db.write_txn().unwrap();
            let mut versions = VersionWriter::at_publication(&write, own, first).unwrap();
            assert!(
                StatementVersion::publish(&write, &mut versions, first, claim(own, 0), &keys)
                    .is_err()
            );
            drop(versions);
            write.abort().unwrap();
            for commit in [false, true] {
                let write = db.write_txn().unwrap();
                let mut versions = VersionWriter::open(&write, own).unwrap();
                let mut retired = claim(own, 0);
                retired.currency = brain_metadata::statement::resolve::currency_byte::RETRACTED;
                StatementVersion::publish(&write, &mut versions, second, retired, &keys).unwrap();
                drop(versions);
                if commit {
                    write.commit().unwrap();
                } else {
                    write.abort().unwrap();
                    let read = db.read_txn().unwrap();
                    let reader = PrefixReader::open(&read, own, None).unwrap();
                    observe(
                        &reader,
                        IndexKey::Source(source),
                        u64::from(width),
                        u64::from(width),
                    );
                }
            }

            let pinned = db.read_txn().unwrap();
            let history = PrefixReader::open(&pinned, own, Some(15)).unwrap();
            let current = PrefixReader::open(&pinned, own, None).unwrap();
            assert_eq!(history.pin().publication().selected, Some(first));
            assert_eq!(history.pin().publication().applied, Some(second));
            let predicate = IndexPrefix::Predicate(Some(rare));
            assert!(history
                .materialized(predicate, &mut CursorBudget::new(0, 1, None))
                .unwrap()
                .is_none());
            let observed = current
                .materialized(predicate, &mut CursorBudget::new(0, 1, None))
                .unwrap()
                .unwrap();
            assert_eq!(
                observed.count_for(
                    current.pin(),
                    PhysicalPrefix::Materialized(predicate),
                    CountPopulation::CurrentCandidates
                ),
                Some(ObservedPrefixCount::Exact(PrefixCount {
                    postings: 1,
                    nonempty_children: 0
                })),
            );
            assert!(observed
                .count_for(
                    current.pin(),
                    PhysicalPrefix::Storage(IndexKey::Predicate(rare)),
                    CountPopulation::RetainedCandidates
                )
                .is_none());
            observe(
                &history,
                IndexKey::Source(source),
                u64::from(width) + 1,
                u64::from(width),
            );
            let before_reclaim = current
                .observe(
                    IndexKey::Predicate(rare),
                    &mut CursorBudget::new(0, 4, None),
                )
                .unwrap();

            let write = db.write_txn().unwrap();
            VersionReclaim::through(&write, own, second.recorded_at(), 2).unwrap();
            write.commit().unwrap();
            observe(&current, IndexKey::Predicate(rare), 2, 1);
            let read = db.read_txn().unwrap();
            let after_reclaim = PrefixReader::open(&read, own, None).unwrap();
            assert_eq!(
                current.pin().publication(),
                after_reclaim.pin().publication()
            );
            assert!(before_reclaim
                .count_for(
                    after_reclaim.pin(),
                    PhysicalPrefix::Storage(IndexKey::Predicate(rare)),
                    CountPopulation::RetainedCandidates
                )
                .is_none());
            assert!(PrefixReader::open(&read, own, Some(15)).is_err());
        }

        drop(db);
        let db = MetadataDb::open(&path).unwrap();
        let read = db.read_txn().unwrap();
        let reader = PrefixReader::open(&read, own, None).unwrap();
        observe(
            &reader,
            IndexKey::Source(source),
            u64::from(width),
            u64::from(width),
        );
    }
}
