//! Space stats cost on the write path and on reads.
//!
//! - `apply/{without,with}_stats/N`: one memory row insert inside a write
//!   transaction that is then aborted, without and with the stats update, in
//!   a space already holding N memories.
//! - `commit/{without,with}_stats/N`: the same row write committed with
//!   redb's default durable commit.
//! - `read/*/N`: `StatsProvider` counts, cardinality and members.
//!
//! Run: `cargo bench -p brain-metadata --bench space_stats`.

use std::fs;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;
use std::time::Duration;

use brain_core::{
    CacheConsumer, MemoryBudget, MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier,
};
use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
use brain_metadata::space_stats::{
    record_transition, RedbSpaceStats, StatsBudget, StatsDimension, StatsImage, StatsProvider,
    StatsRebuildProgress, StatsReconcile,
};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
use brain_metadata::{
    GenerationKeyState, GenerationRootKeys, MetadataDb, PublishedSpaceRecords, RowScope,
    SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
};
use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
use criterion::{black_box, criterion_group, BenchmarkId, Criterion};
use tempfile::TempDir;

const NAMESPACE: u32 = 3;
const SPACE: [u8; 16] = [7; 16];
const SESSIONS: u64 = 64;
const DAY: u64 = 86_400 * 1_000_000_000;

fn row(slot: u64) -> MemoryMetadata {
    let mut row = MemoryMetadata::new_active(
        MemoryId::pack(NAMESPACE, slot, 1),
        NamespaceId::from(NAMESPACE),
        SpaceId::from(SPACE),
        SessionId(slot % SESSIONS),
        slot,
        1,
        None,
        TrustTier::Observed,
        MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        (slot % 30) * DAY,
    );
    row.kind = (slot % 3) as u8;
    row
}

fn published_records(dir: &TempDir) -> (MetadataDb, PublishedSpaceRecords) {
    let namespace = NamespaceId::from(NAMESPACE);
    let catalog = NamespaceCatalog::reconcile(dir.path(), &[(NAMESPACE, "bench".into())])
        .expect("namespace catalog");
    let paths = catalog.lookup(namespace).expect("namespace paths");
    fs::create_dir_all(paths.root()).expect("namespace directory");
    let control = MetadataDb::open(paths.metadata_db()).expect("namespace metadata");
    let limit = NonZeroU64::MIN;
    SpacePlacements::new(control.db(), paths.uuid(), limit)
        .expect("placements")
        .initialize()
        .expect("initialize placements");
    let ring = KeyRing::new(1, generate_kek().expect("kek").as_ref()).expect("key ring");
    let signer = LogSigner::generate().expect("signer");
    let mut custody = GenerationKeystore::create(
        &dir.path().join("custody"),
        Arc::new(MemoryReplica::new()),
        signer.verifier(),
    )
    .expect("keystore");
    let cache = NonZeroUsize::new(1024 * 1024).expect("records cache size");
    let mut publication = SpacePublicationContinuation::new(
        &control,
        &catalog,
        namespace,
        &mut custody,
        &ring,
        cache,
        limit,
    )
    .expect("publication");
    let registration = StagedSpaceRegistration::new(
        paths.uuid(),
        SpaceId::from(SPACE),
        [4; 16],
        19,
        "bench".into(),
        None,
    )
    .expect("registration");
    let SpaceProvisionOutcome::Published(receipt) = publication
        .provision_first(registration)
        .expect("publish records")
    else {
        panic!("fresh benchmark space must publish its generation");
    };
    let active = publication
        .active_after_publication(receipt)
        .expect("active generation")
        .placement();
    let identity = active.intent().identity();
    let generation = SpaceGenerationPaths::new(dir.path(), &paths, identity).expect("generation");
    let GenerationKeyState::Live(snapshot) = GenerationRootKeys::new(identity, &mut custody, &ring)
        .expect("root key owner")
        .lookup_existing()
        .expect("read root key")
    else {
        panic!("published benchmark generation must have a live root key");
    };
    PublishedSpaceRecords::pin(&generation, active, snapshot)
        .expect("pin records")
        .open_clean_pinned(cache)
        .expect("open records")
}

fn rebuild_stats(dir: &TempDir, db: &MetadataDb, pin: &PublishedSpaceRecords) {
    let namespace = NamespaceId::from(NAMESPACE);
    let mut rebuild = pin
        .begin_stats_rebuild(db, namespace, NonZeroU64::MIN)
        .expect("begin stats rebuild");
    while !rebuild.clear_batch(pin, db).expect("clear inactive bank") {}
    let scan = rebuild.start_scan().expect("start scan");
    let file = tempfile::tempfile_in(dir.path()).expect("scan scratch file");
    let cache_bytes = 1024 * 1024;
    let grant = MemoryBudget::from_sensed(Some(cache_bytes))
        .reserve(CacheConsumer::StatsRebuildScans, cache_bytes)
        .expect("scan cache grant");
    let span = tracing::Span::current();
    std::thread::scope(|scope| {
        let mut rebuild = rebuild;
        let worker = scope.spawn(|| span.in_scope(|| scan.run(pin, db, file, grant)));
        loop {
            match rebuild.advance(pin, db).expect("advance stats rebuild") {
                StatsRebuildProgress::WaitingForScan => std::thread::yield_now(),
                StatsRebuildProgress::More => {}
                StatsRebuildProgress::Published => break,
            }
        }
        worker.join().expect("scan worker").expect("scan records");
    });
    assert_eq!(
        pin.reconcile_space_stats(db, namespace)
            .expect("stats readiness"),
        StatsReconcile::Exact
    );
}

fn seeded(memories: u64) -> (TempDir, MetadataDb) {
    let dir = TempDir::new().expect("tmp");
    let (db, pin) = published_records(&dir);
    let wtxn = db.write_txn().expect("wtxn");
    {
        let mut rows = wtxn.open_table(MEMORIES_TABLE).expect("memories");
        for slot in 0..memories {
            let row = row(slot);
            rows.insert(&row.memory_id_bytes, &row).expect("row");
            memory_scope_index_put(&wtxn, NAMESPACE, SPACE, row.memory_id_bytes)
                .expect("membership");
        }
    }
    let mut space = SpaceMetadata::new(0, "bench".into(), None);
    space.memory_count = memories;
    space.session_count = SESSIONS as u32;
    wtxn.open_table(SPACES_TABLE)
        .expect("spaces")
        .insert(&space_key(NAMESPACE, SPACE), &space)
        .expect("space");
    wtxn.commit().expect("commit seed");
    rebuild_stats(&dir, &db, &pin);
    (dir, db)
}

fn write_row(db: &MetadataDb, slot: u64, with_stats: bool, commit: bool) {
    let wtxn = db.write_txn().expect("wtxn");
    let row = row(slot);
    wtxn.open_table(MEMORIES_TABLE)
        .expect("memories")
        .insert(&row.memory_id_bytes, &row)
        .expect("row");
    if with_stats {
        let _work = record_transition(
            &wtxn,
            &StatsBudget::PER_SPACE,
            None,
            Some(StatsImage::of(&row)),
        )
        .expect("stats");
    }
    if commit {
        wtxn.commit().expect("commit");
    } else {
        wtxn.abort().expect("abort");
    }
}

fn bench(c: &mut Criterion) {
    for memories in [10_000u64, 100_000] {
        let (_dir, db) = seeded(memories);
        let mut next = memories;

        let mut group = c.benchmark_group("apply");
        for (name, with_stats) in [("without_stats", false), ("with_stats", true)] {
            group.bench_function(BenchmarkId::new(name, memories), |b| {
                b.iter(|| write_row(&db, black_box(memories), with_stats, false));
            });
        }
        group.finish();

        let mut group = c.benchmark_group("commit");
        for (name, with_stats) in [("without_stats", false), ("with_stats", true)] {
            group.bench_function(BenchmarkId::new(name, memories), |b| {
                b.iter(|| {
                    write_row(&db, next, with_stats, true);
                    next += 1;
                });
            });
        }
        group.finish();

        let rtxn = db.read_txn().expect("rtxn");
        let stats = RedbSpaceStats::new(&rtxn, RowScope::from_bytes(NAMESPACE, SPACE));
        let mut group = c.benchmark_group("read");
        group.bench_function(BenchmarkId::new("counts", memories), |b| {
            b.iter(|| black_box(stats.counts().expect("counts")));
        });
        group.bench_function(BenchmarkId::new("cardinality_kind", memories), |b| {
            b.iter(|| {
                black_box(
                    stats
                        .cardinality(StatsDimension::Kind(1))
                        .expect("cardinality"),
                )
            });
        });
        group.bench_function(BenchmarkId::new("members_session", memories), |b| {
            b.iter(|| black_box(stats.members(StatsDimension::Session(5)).expect("members")));
        });
        group.finish();
        let bytes = stats.bitmap_bytes().expect("bytes");
        println!(
            "space_stats: memories={} bitmap_bytes={bytes} bytes_per_memory={:.2}",
            next,
            bytes as f64 / next as f64
        );
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(30)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(3));
    targets = bench
}

fn main() {
    benches();
    Criterion::default().configure_from_args().final_summary();
}
