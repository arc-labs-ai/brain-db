//! Cross-tenant read-timing spread — §15's `cross-tenant read-timing spread`
//! row, and the residual §12b claim 2 cannot make structural.
//!
//! §15's named experiment is "the same read measured against a loaded
//! neighbour and an idle one". This harness runs it on the **lexical lane**.
//! That lane's index is now per namespace: a tenant's documents are in that
//! tenant's own index, so a read walks no neighbour's postings and a
//! neighbour's commit advances no other namespace's reader generation.
//!
//! The arms, the row counts and the thread counts are unchanged so a run is
//! comparable with the numbers already recorded against the shard-wide
//! arrangement. The prediction is that the `solo`/`idle` spread goes to zero
//! inside `idle_again`'s drift band; the `write` arm's maximum goes down to
//! the idle maximum, because the victim reloads only when its own generation
//! advances; and the `read` arm's residual does not reach zero, because four
//! neighbour threads still contend for CPU, page cache and the device. That
//! residual is contention, not content, and it is the only thing
//! "bounded rather than absent" should still claim for this lane.
//!
//! Five arms, all on the same victim query (one term, `space_ids` filtered
//! to the victim's space):
//!
//! | arm | neighbour |
//! |---|---|
//! | `solo`      | absent — the neighbour has no index |
//! | `idle`      | present in its own index, issuing nothing |
//! | `read`      | N threads looping a neighbour-scoped query |
//! | `write`     | 1 thread adding docs, committing, bumping the generation |
//! | `idle_again`| as `idle` — drift control, run last |
//!
//! `idle_again` is the control: without it a spread is indistinguishable
//! from warm-up or from the index having grown under the write arm.
//!
//! Run (release profile — a debug latency is not a latency):
//!
//! ```bash
//! cargo test --release -p brain-index --bench cross_tenant_timing \
//!   -- --ignored --nocapture --test-threads=1
//! ```

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{MemoryId, SpaceId};
use brain_index::{
    LexicalDirs, LexicalFilters, LexicalIndexes, LexicalQuery, LexicalRetriever,
    LexicalRetrieverConfig, LexicalScope, SpaceLexical, TantivyLexicalRetriever, WriterPermits,
    DEFAULT_RESIDENT_SPACES, DEFAULT_WRITER_PERMITS,
};
use tantivy::TantivyDocument;
use tempfile::TempDir;

/// Rows per tenant. 10K matches `lexical_retrieve`'s corpus so the two
/// benches are read against each other.
const ROWS_PER_TENANT: usize = 10_000;
/// Samples per arm. 2000 puts ~20 samples above p99, which is the fewest
/// that makes a p99 more than a single observation.
const SAMPLES: usize = 2_000;
const WARMUP: usize = 200;
/// Neighbour reader threads in the `read` arm.
const NEIGHBOUR_READERS: usize = 4;
/// Rows the `write` arm's neighbour adds between commits.
const WRITE_BATCH: usize = 50;

const VICTIM_NS: u32 = 1;
const NEIGHBOUR_NS: u32 = 2;

/// Resolves each namespace's index directories under one root.
///
/// The leaf names are this resolver's own choice. The engine's directory names
/// belong to the storage layout, which sits below this crate, and nothing here
/// may spell them.
#[derive(Debug)]
struct BenchDirs {
    root: std::path::PathBuf,
}

impl LexicalDirs for BenchDirs {
    fn dir(&self, key: brain_index::LexicalKey, scope: LexicalScope) -> std::path::PathBuf {
        let leaf = match scope {
            LexicalScope::MemoryText => "memory-text",
            LexicalScope::StatementText => "statement-text",
        };
        self.root
            .join(key.namespace.raw().to_string())
            .join(key.space_ord.to_string())
            .join(leaf)
    }
}

fn victim_ns() -> brain_core::NamespaceId {
    brain_core::NamespaceId::from(VICTIM_NS)
}

fn neighbour_ns() -> brain_core::NamespaceId {
    brain_core::NamespaceId::from(NEIGHBOUR_NS)
}

/// A registry at production's own caps.
///
/// The resident cap is far above the two namespaces this harness touches, so
/// neither is ever closed mid-run: a reopen would hand the retriever a
/// different set of readers and show up as a latency step that is this
/// harness's own doing. Nothing here checks out a writer permit — the arms
/// open a writer on an index directly, because what is being measured is the
/// read path and not the pool.
fn registry(root: &std::path::Path) -> Arc<LexicalIndexes> {
    Arc::new(LexicalIndexes::new(
        Arc::new(BenchDirs {
            root: root.to_path_buf(),
        }),
        DEFAULT_RESIDENT_SPACES,
        WriterPermits::new(DEFAULT_WRITER_PERMITS),
    ))
}

// ---------------------------------------------------------------------------
// Corpus
// ---------------------------------------------------------------------------

struct Corpus {
    _dir: TempDir,
    indexes: Arc<LexicalIndexes>,
    /// Held, not read: the victim is reached through `indexes`, and this
    /// handle keeps its index open for the whole run so no arm measures a
    /// reopen the recorded numbers never paid for.
    _victim: Arc<SpaceLexical>,
    /// `None` in the `solo` arm: a neighbour with no rows has no index, which
    /// is what "absent" now means.
    neighbour: Option<Arc<SpaceLexical>>,
    victim_space: SpaceId,
    neighbour_space: SpaceId,
}

/// Build each tenant's own memory-text index, `ROWS_PER_TENANT` rows apiece.
///
/// The documents are still written in alternating order, so the two writers
/// flush on the same interleaved cadence a single writer did and the victim's
/// own segment structure stays comparable with the recorded runs.
///
/// What the old shared index needed and this one cannot have: interleaved
/// DOCIDS. A docid range is per index, so the victim's rows are contiguous
/// within the victim's index by construction. That interleaving existed to
/// stop segment-level skipping from understating a leak, and there is no
/// longer a shared posting list for it to understate: in `solo` and in `idle`
/// the victim's index holds the same 10,000 rows and nothing else.
fn build(tenants: usize) -> Corpus {
    let dir = TempDir::new().expect("tempdir");
    let indexes = registry(dir.path());
    let victim = indexes
        .get(brain_index::LexicalKey::new(victim_ns(), 1))
        .expect("open victim");
    let neighbour = (tenants > 1).then(|| {
        indexes
            .get(brain_index::LexicalKey::new(neighbour_ns(), 1))
            .expect("open neighbour")
    });

    let victim_schema = victim.memory_text.index.schema();
    let victim_fields = (
        victim_schema.get_field("memory_id").unwrap(),
        victim_schema.get_field("text").unwrap(),
        victim_schema.get_field("space_id").unwrap(),
        victim_schema.get_field("kind").unwrap(),
        victim_schema.get_field("created_at").unwrap(),
    );
    let neighbour_fields = neighbour.as_ref().map(|n| {
        let schema = n.memory_text.index.schema();
        (
            schema.get_field("memory_id").unwrap(),
            schema.get_field("text").unwrap(),
            schema.get_field("space_id").unwrap(),
            schema.get_field("kind").unwrap(),
            schema.get_field("created_at").unwrap(),
        )
    });

    let victim_space = SpaceId::new();
    let neighbour_space = SpaceId::new();
    let victim_bytes: [u8; 16] = victim_space.into();
    let neighbour_bytes: [u8; 16] = neighbour_space.into();

    let mut victim_writer = victim
        .memory_text
        .index
        .writer_with_num_threads(1, 200_000_000)
        .expect("writer");
    let mut neighbour_writer = neighbour.as_ref().map(|n| {
        n.memory_text
            .index
            .writer_with_num_threads(1, 200_000_000)
            .expect("writer")
    });

    for i in 0..ROWS_PER_TENANT {
        for t in 0..tenants {
            let (writer, fields, ns, bytes) = if t == 0 {
                (&mut victim_writer, victim_fields, VICTIM_NS, &victim_bytes)
            } else {
                (
                    neighbour_writer.as_mut().expect("neighbour writer"),
                    neighbour_fields.expect("neighbour fields"),
                    NEIGHBOUR_NS,
                    &neighbour_bytes,
                )
            };
            let (mem_id, text, space, kind, created) = fields;
            let mut doc = TantivyDocument::default();
            let id = MemoryId::pack(ns, (i + 1) as u64, 0);
            doc.add_bytes(mem_id, &id.raw().to_be_bytes());
            doc.add_text(
                text,
                format!("the quick brown fox jumps over slot{i} alpha beta gamma delta"),
            );
            doc.add_bytes(space, bytes);
            doc.add_u64(kind, 0);
            doc.add_u64(created, (i as u64) * 1000);
            writer.add_document(doc).expect("add");
        }
    }
    victim_writer.commit().expect("commit");
    victim.memory_text.bump_commit_generation();
    if let Some(writer) = neighbour_writer.as_mut() {
        writer.commit().expect("commit");
        neighbour
            .as_ref()
            .expect("neighbour")
            .memory_text
            .bump_commit_generation();
    }

    Corpus {
        _dir: dir,
        indexes,
        _victim: victim,
        neighbour,
        victim_space,
        neighbour_space,
    }
}

fn query_for(space: SpaceId) -> LexicalQuery {
    LexicalQuery {
        terms: vec!["quick".into()],
        filters: LexicalFilters {
            space_ids: vec![space],
            ..Default::default()
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

struct Stats {
    n: usize,
    p50: f64,
    p90: f64,
    p99: f64,
    max: f64,
    mean: f64,
}

fn summarise(mut us: Vec<f64>) -> Stats {
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pick = |p: f64| {
        let idx = ((us.len() as f64 - 1.0) * p).round() as usize;
        us[idx]
    };
    Stats {
        n: us.len(),
        p50: pick(0.50),
        p90: pick(0.90),
        p99: pick(0.99),
        max: *us.last().unwrap(),
        mean: us.iter().sum::<f64>() / us.len() as f64,
    }
}

fn report(arm: &str, s: &Stats) {
    println!(
        "ARM {arm:<11} n={:<5} p50={:>8.1}us p90={:>8.1}us p99={:>9.1}us max={:>9.1}us \
         mean={:>8.1}us",
        s.n, s.p50, s.p90, s.p99, s.max, s.mean
    );
}

fn sample(
    retriever: &TantivyLexicalRetriever,
    namespace: brain_core::NamespaceId,
    q: &LexicalQuery,
) -> Stats {
    let cfg = LexicalRetrieverConfig::default();
    for _ in 0..WARMUP {
        let _ = retriever.retrieve(namespace, &[1], q, LexicalScope::MemoryText, &cfg);
    }
    let mut out = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        let hits = retriever
            .retrieve(namespace, &[1], q, LexicalScope::MemoryText, &cfg)
            .expect("retrieve");
        let dt = t0.elapsed();
        assert!(!hits.is_empty(), "victim query must return rows");
        out.push(dt.as_secs_f64() * 1e6);
    }
    summarise(out)
}

// ---------------------------------------------------------------------------
// The measurement
// ---------------------------------------------------------------------------

#[test]
#[ignore = "measurement harness; minutes, release-only"]
fn cross_tenant_read_timing_spread() {
    println!(
        "corpus: {ROWS_PER_TENANT} rows/tenant, {SAMPLES} samples/arm, \
         {NEIGHBOUR_READERS} neighbour reader threads, write batch {WRITE_BATCH}"
    );

    // ---- solo: the victim alone in the index ----
    {
        let c = build(1);
        let r = TantivyLexicalRetriever::new(Arc::clone(&c.indexes));
        let s = sample(&r, victim_ns(), &query_for(c.victim_space));
        report("solo", &s);
    }

    // ---- victim + neighbour in separate namespace indexes ----
    let c = build(2);
    let retriever = Arc::new(TantivyLexicalRetriever::new(Arc::clone(&c.indexes)));
    let victim_q = query_for(c.victim_space);
    let neighbour_q = query_for(c.neighbour_space);

    let idle = sample(&retriever, victim_ns(), &victim_q);
    report("idle", &idle);

    // ---- neighbour read load ----
    let read_arm = {
        let stop = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::new();
        for _ in 0..NEIGHBOUR_READERS {
            let r = Arc::clone(&retriever);
            let q = neighbour_q.clone();
            let stop = Arc::clone(&stop);
            let done = Arc::clone(&done);
            handles.push(std::thread::spawn(move || {
                let cfg = LexicalRetrieverConfig::default();
                while !stop.load(Ordering::Relaxed) {
                    let _ = r.retrieve(neighbour_ns(), &[1], &q, LexicalScope::MemoryText, &cfg);
                    done.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        std::thread::sleep(Duration::from_millis(200));
        let s = sample(&retriever, victim_ns(), &victim_q);
        stop.store(true, Ordering::Relaxed);
        for h in handles {
            h.join().expect("neighbour reader");
        }
        println!(
            "  (neighbour completed {} reads)",
            done.load(Ordering::Relaxed)
        );
        s
    };
    report("read", &read_arm);

    // ---- neighbour write load: add, commit, bump the neighbour generation ----
    let write_arm = {
        let stop = Arc::new(AtomicBool::new(false));
        let commits = Arc::new(AtomicU64::new(0));
        let neighbour = Arc::clone(
            c.neighbour
                .as_ref()
                .expect("the write arm needs a neighbour"),
        );
        let neighbour_bytes: [u8; 16] = c.neighbour_space.into();
        let stop_w = Arc::clone(&stop);
        let commits_w = Arc::clone(&commits);
        let writer_thread = std::thread::spawn(move || {
            let schema = neighbour.memory_text.index.schema();
            let mem_id = schema.get_field("memory_id").unwrap();
            let text = schema.get_field("text").unwrap();
            let space = schema.get_field("space_id").unwrap();
            let kind = schema.get_field("kind").unwrap();
            let created = schema.get_field("created_at").unwrap();
            let mut writer = neighbour
                .memory_text
                .index
                .writer_with_num_threads(1, 100_000_000)
                .expect("neighbour writer");
            let mut slot = ROWS_PER_TENANT as u64;
            while !stop_w.load(Ordering::Relaxed) {
                for _ in 0..WRITE_BATCH {
                    slot += 1;
                    let mut doc = TantivyDocument::default();
                    let id = MemoryId::pack(NEIGHBOUR_NS, slot, 0);
                    doc.add_bytes(mem_id, &id.raw().to_be_bytes());
                    doc.add_text(
                        text,
                        format!("the quick brown fox jumps over slot{slot} alpha beta gamma delta"),
                    );
                    doc.add_bytes(space, &neighbour_bytes);
                    doc.add_u64(kind, 0);
                    doc.add_u64(created, slot * 1000);
                    writer.add_document(doc).expect("add");
                }
                writer.commit().expect("neighbour commit");
                // Only the neighbour generation advances; a neighbour's commit must not reload the victim's reader.
                neighbour.memory_text.bump_commit_generation();
                commits_w.fetch_add(1, Ordering::Relaxed);
            }
            let _ = writer.wait_merging_threads();
        });
        std::thread::sleep(Duration::from_millis(200));
        let s = sample(&retriever, victim_ns(), &victim_q);
        stop.store(true, Ordering::Relaxed);
        writer_thread.join().expect("neighbour writer");
        println!(
            "  (neighbour completed {} commits, {} rows)",
            commits.load(Ordering::Relaxed),
            commits.load(Ordering::Relaxed) * WRITE_BATCH as u64
        );
        s
    };
    report("write", &write_arm);

    // ---- drift control ----
    let again = sample(&retriever, victim_ns(), &victim_q);
    report("idle_again", &again);

    println!(
        "SPREAD p99  read-vs-idle = {:+.1}us   write-vs-idle = {:+.1}us   \
         drift(idle_again-idle) = {:+.1}us",
        read_arm.p99 - idle.p99,
        write_arm.p99 - idle.p99,
        again.p99 - idle.p99
    );
    println!(
        "SPREAD p50  read-vs-idle = {:+.1}us   write-vs-idle = {:+.1}us   \
         drift(idle_again-idle) = {:+.1}us",
        read_arm.p50 - idle.p50,
        write_arm.p50 - idle.p50,
        again.p50 - idle.p50
    );
    println!("MEASUREMENT-COMPLETE cross_tenant_read_timing_spread");
}

/// The volume half of the same question: does the victim's read cost scale
/// with a neighbour's row count, with no neighbour traffic at all? A yes
/// here is a side channel that no rate bound closes, because it is paid on
/// an idle neighbour. The victim's index now holds the same rows at every
/// multiple, so a cost that still rises with the neighbour's row count would
/// mean the victim's read is reaching something outside its own index.
#[test]
#[ignore = "measurement harness; minutes, release-only"]
fn victim_read_cost_versus_neighbour_volume() {
    println!("neighbour-volume sweep: victim holds {ROWS_PER_TENANT} rows, neighbour varies");
    for multiple in [0usize, 1, 4] {
        let dir = TempDir::new().expect("tempdir");
        let indexes = registry(dir.path());
        let victim = indexes
            .get(brain_index::LexicalKey::new(victim_ns(), 1))
            .expect("open victim");
        let neighbour = (multiple > 0).then(|| {
            indexes
                .get(brain_index::LexicalKey::new(neighbour_ns(), 1))
                .expect("open neighbour")
        });
        let victim_schema = victim.memory_text.index.schema();
        let victim_fields = (
            victim_schema.get_field("memory_id").unwrap(),
            victim_schema.get_field("text").unwrap(),
            victim_schema.get_field("space_id").unwrap(),
            victim_schema.get_field("kind").unwrap(),
            victim_schema.get_field("created_at").unwrap(),
        );
        let neighbour_fields = neighbour.as_ref().map(|n| {
            let schema = n.memory_text.index.schema();
            (
                schema.get_field("memory_id").unwrap(),
                schema.get_field("text").unwrap(),
                schema.get_field("space_id").unwrap(),
                schema.get_field("kind").unwrap(),
                schema.get_field("created_at").unwrap(),
            )
        });
        let victim_space = SpaceId::new();
        let neighbour_space = SpaceId::new();
        let victim_bytes: [u8; 16] = victim_space.into();
        let neighbour_bytes: [u8; 16] = neighbour_space.into();

        let mut victim_writer = victim
            .memory_text
            .index
            .writer_with_num_threads(1, 200_000_000)
            .expect("writer");
        let mut neighbour_writer = neighbour.as_ref().map(|n| {
            n.memory_text
                .index
                .writer_with_num_threads(1, 200_000_000)
                .expect("writer")
        });
        let neighbour_rows = ROWS_PER_TENANT * multiple;
        let total = ROWS_PER_TENANT + neighbour_rows;
        for i in 0..total {
            let victim_turn = i % (multiple + 1) == 0 && i / (multiple + 1) < ROWS_PER_TENANT;
            let (writer, fields, ns, bytes) = if victim_turn {
                (&mut victim_writer, victim_fields, VICTIM_NS, &victim_bytes)
            } else {
                (
                    neighbour_writer.as_mut().expect("neighbour writer"),
                    neighbour_fields.expect("neighbour fields"),
                    NEIGHBOUR_NS,
                    &neighbour_bytes,
                )
            };
            let (mem_id, text, space, kind, created) = fields;
            let mut doc = TantivyDocument::default();
            let id = MemoryId::pack(ns, (i + 1) as u64, 0);
            doc.add_bytes(mem_id, &id.raw().to_be_bytes());
            doc.add_text(
                text,
                format!("the quick brown fox jumps over slot{i} alpha beta gamma delta"),
            );
            doc.add_bytes(space, bytes);
            doc.add_u64(kind, 0);
            doc.add_u64(created, (i as u64) * 1000);
            writer.add_document(doc).expect("add");
        }
        victim_writer.commit().expect("commit");
        victim.memory_text.bump_commit_generation();
        if let Some(writer) = neighbour_writer.as_mut() {
            writer.commit().expect("commit");
            neighbour
                .as_ref()
                .expect("neighbour")
                .memory_text
                .bump_commit_generation();
        }

        let r = TantivyLexicalRetriever::new(Arc::clone(&indexes));
        let s = sample(&r, victim_ns(), &query_for(victim_space));
        report(&format!("nbr x{multiple}"), &s);
        let _ = neighbour_space;
        let _ = neighbour;
    }
    println!("MEASUREMENT-COMPLETE victim_read_cost_versus_neighbour_volume");
}
