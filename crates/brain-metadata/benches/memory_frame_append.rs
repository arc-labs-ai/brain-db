//! Memory-embedding append cost as a space's vector segment grows.
//!
//! A space is prefilled with N one-row frames, then batches of B memories
//! are sealed two ways, each in a write transaction that is then aborted:
//!
//! - `reopen`: one appender opened per memory, the way every embedding was
//!   written before the space held its appender (`append_memory_frame_at`).
//! - `held`: one `MemoryFrameSink` held across batches, every batch sealed
//!   together.
//!
//! Prints memories per second for each (N, B, variant). An append through a
//! held sink costs the same at every N; a reopen reads every frame header of
//! the segment first.
//!
//! Run: `cargo bench -p brain-metadata --bench memory_frame_append`.

use std::time::{Duration, Instant};

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier, VECTOR_DIM};
use brain_metadata::memory_frames::{append_memory_frame_at, MemoryFrameSink};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
use brain_metadata::{MetadataDb, RowScope};
use brain_storage::layout::SpacePaths;

const SPACE: [u8; 16] = [7; 16];
const PREFILLS: [u64; 2] = [64, 8192];
const BATCHES: [usize; 2] = [1, 16];
const ROUNDS: usize = 12;

fn row(slot: u64) -> MemoryMetadata {
    let id = MemoryId::pack(0, slot, 0);
    MemoryMetadata::new_active(
        id,
        NamespaceId::SYSTEM,
        SpaceId::from(SPACE),
        SessionId::DEFAULT,
        id.slot(),
        id.version(),
        Some(MemorySubject::new(FIXTURE_SUBJECT).expect("fixture subject")),
        TrustTier::Observed,
        MemoryKind::Episodic,
        [0; 16],
        0.5,
        4,
        1,
    )
}

struct Space {
    _dir: tempfile::TempDir,
    db: MetadataDb,
    paths: SpacePaths,
    scope: RowScope,
    measured: Vec<MemoryId>,
}

/// A space whose segment holds `frames` one-row frames, with `measured`
/// further rows that hold no vector yet.
fn prefilled(frames: u64, measured: usize) -> Space {
    let dir = tempfile::tempdir().expect("space directory");
    let db = MetadataDb::open(dir.path().join("metadata.redb")).expect("metadata");
    let paths = SpacePaths::at(dir.path(), SpaceId::from(SPACE));
    let scope = RowScope::from_bytes(0, SPACE);
    let keys = fixture_entity_keys();
    let sink = MemoryFrameSink::new(paths.clone(), SpaceId::from(SPACE));
    let total = frames + measured as u64;
    let txn = db.write_txn().expect("prefill transaction");
    {
        let mut memories = txn.open_table(MEMORIES_TABLE).expect("memories");
        for slot in 1..=total {
            let row = row(slot);
            memories
                .insert(row.memory_id().to_be_bytes(), row)
                .expect("memory row");
        }
    }
    let vector = [0.25; VECTOR_DIM];
    for slot in 1..=frames {
        sink.append(&txn, scope, &keys, &[(row(slot).memory_id(), &vector)])
            .expect("prefill frame");
    }
    txn.commit().expect("prefill commit");
    let measured = (frames + 1..=total)
        .map(|slot| row(slot).memory_id())
        .collect();
    Space {
        _dir: dir,
        db,
        paths,
        scope,
        measured,
    }
}

/// Seal `batch` memories per round for one unmeasured round, which opens a
/// held sink, then [`ROUNDS`] measured rounds; their elapsed time.
fn run(space: &Space, batch: usize, held: Option<&MemoryFrameSink>) -> Duration {
    let keys = fixture_entity_keys();
    let vector = [0.5; VECTOR_DIM];
    let mut elapsed = Duration::ZERO;
    for (at, round) in space.measured.chunks(batch).enumerate() {
        let txn = space.db.write_txn().expect("batch transaction");
        let started = Instant::now();
        match held {
            Some(sink) => {
                let vectors: Vec<_> = round.iter().map(|id| (*id, &vector)).collect();
                sink.append(&txn, space.scope, &keys, &vectors)
                    .expect("held append");
            }
            None => {
                for id in round {
                    append_memory_frame_at(&txn, &space.paths, space.scope, &keys, *id, &vector)
                        .expect("reopened append");
                }
            }
        }
        if at > 0 {
            elapsed += started.elapsed();
        }
        txn.abort().expect("abort batch");
    }
    elapsed
}

fn main() {
    println!("frames_before\tbatch\tvariant\tmemories\tms\tmemories_per_s");
    for frames in PREFILLS {
        for batch in BATCHES {
            for variant in ["reopen", "held"] {
                let space = prefilled(frames, batch * (ROUNDS + 1));
                let sink = MemoryFrameSink::new(space.paths.clone(), SpaceId::from(SPACE));
                let elapsed = run(&space, batch, (variant == "held").then_some(&sink));
                let memories = batch * ROUNDS;
                println!(
                    "{frames}\t{batch}\t{variant}\t{memories}\t{:.1}\t{:.0}",
                    elapsed.as_secs_f64() * 1e3,
                    memories as f64 / elapsed.as_secs_f64()
                );
            }
        }
    }
}
