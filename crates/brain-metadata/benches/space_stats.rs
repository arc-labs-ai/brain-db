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

use std::time::Duration;

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
use brain_metadata::space_stats::{
    reconcile_space_stats, record_transition, RedbSpaceStats, StatsBudget, StatsDimension,
    StatsImage, StatsProvider, StatsReconcile,
};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
use brain_metadata::{MetadataDb, RowScope};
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

fn seeded(memories: u64) -> (TempDir, MetadataDb) {
    let dir = TempDir::new().expect("tmp");
    let db = MetadataDb::open(dir.path().join("stats.redb")).expect("open");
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
    assert_eq!(
        reconcile_space_stats(
            &wtxn,
            &StatsBudget::PER_SPACE,
            RowScope::from_bytes(NAMESPACE, SPACE),
        )
        .expect("build stats"),
        StatsReconcile::Rebuilt
    );
    let mut space = SpaceMetadata::new(0, "bench".into(), None);
    space.memory_count = memories;
    space.session_count = SESSIONS as u32;
    wtxn.open_table(SPACES_TABLE)
        .expect("spaces")
        .insert(&space_key(NAMESPACE, SPACE), &space)
        .expect("space");
    wtxn.commit().expect("commit seed");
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
        record_transition(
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
