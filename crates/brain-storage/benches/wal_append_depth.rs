//! WAL append latency against concurrent in-flight depth — the experiment
//! behind §15's `WAL fsync share, per namespace` row and the depth half of
//! `background IO bucket depth`.
//!
//! §15 sets the share by "the depth at which one namespace's append burst
//! first moves another's write p99". **There is no per-namespace share in
//! this engine to measure**: `wal.rs` says so of itself — "One log serves
//! every namespace a shard owns" — and nothing in the append path reads a
//! namespace. So this harness measures the un-partitioned form of the same
//! question: a *victim* appender issuing one record at a time, against a
//! *neighbour* holding D appends in flight on the same shard log.
//!
//! D is the row's unit (appends in flight). The depth at which the victim's
//! p99 leaves its D=0 floor is the number the row wants; that it carries no
//! namespace label is the finding.
//!
//! Records are full `Encode` payloads with a 1024-lane vector, so one record
//! is ~4 KiB — `brain_core::bounds::WAL_RECORD_BUDGET_BYTES`, one page, and
//! the group committer's 60 KiB batch budget holds about fifteen of them.
//!
//! Run (release; a debug fsync latency is not a latency). `TMPDIR` must name
//! a real filesystem — the container's overlay root is not one:
//!
//! ```bash
//! TMPDIR=/workspaces/brain/data/tmp \
//!   cargo test --release -p brain-storage --bench wal_append_depth \
//!   -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(target_os = "linux")]
#![allow(clippy::cast_possible_truncation)]

use std::cell::Cell;
use std::rc::Rc;
use std::time::Instant;

use brain_core::{MemoryId, MemoryKind, RequestId, SessionId, SpaceId, VECTOR_DIM};
use brain_storage::wal::{EncodePayload, Lsn, Wal, WalPayload, WalRecord};
use tempfile::TempDir;

/// Victim samples per depth. 1000 puts ten samples above p99.
const SAMPLES: usize = 1_000;
const WARMUP: usize = 100;
/// Hard cap on neighbour records, so no arm rolls the 256 MiB segment and
/// pays a rollover fsync the other arms did not.
const NEIGHBOUR_CAP: u64 = 24_000;
const DEPTHS: [usize; 7] = [0, 1, 2, 4, 8, 16, 32];

const VICTIM_NS: u32 = 1;
const NEIGHBOUR_NS: u32 = 2;

fn shard_uuid() -> [u8; 16] {
    let mut u = [0u8; 16];
    u[0] = 0xDE;
    u[15] = 0x11;
    u
}

fn bytes16(seed: u64) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&seed.to_le_bytes());
    out[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
    out
}

fn record(ns: u32, slot: u64) -> WalRecord {
    let payload = EncodePayload {
        sealed_speaker: Vec::new(),
        memory_id: MemoryId::pack(ns, slot, 1),
        request_id: RequestId::from(bytes16(slot * 7 + u64::from(ns))),
        space_id: SpaceId::from(bytes16(u64::from(ns) * 1_000_003)),
        namespace_id: brain_core::NamespaceId::from(ns),
        session_id: SessionId(slot * 13 + 3),
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: bytes16(4),
        // Opaque bytes at the sealed size, so the appended record measures what
        // production appends: an AEAD envelope, not the plaintext it covers.
        // THE BASELINES MOVED WITH THIS — an encode record is ~100 bytes larger.
        sealed_text: vec![0u8; format!("ns {ns} slot {slot}").len() + 28],
        text_len: format!("ns {ns} slot {slot}").len() as u32,
        sealed_vector: vec![0u8; VECTOR_DIM * 4 + 28],
        vector_dims: VECTOR_DIM as u16,
        edges: vec![],
        request_hash: [0; 32],
        response_payload: vec![],
        deduplicate: false,
        content_hash: None,
        occurred_at_unix_nanos: None,
        created_at_unix_nanos: 1_700_000_000_000_000_000,
        subject: None,
        tier: brain_core::TrustTier::Observed as u8,
    };
    WalRecord::from_typed(
        Lsn(0),
        0,
        1_700_000_000_000_000_000,
        slot,
        &WalPayload::Encode(payload),
    )
}

fn summarise(mut us: Vec<f64>) -> (f64, f64, f64, f64, f64) {
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pick = |p: f64| us[((us.len() as f64 - 1.0) * p).round() as usize];
    let mean = us.iter().sum::<f64>() / us.len() as f64;
    (
        pick(0.50),
        pick(0.90),
        pick(0.99),
        *us.last().unwrap(),
        mean,
    )
}

/// One arm: neighbour holds `depth` appends in flight while the victim
/// appends `SAMPLES` records one at a time. Returns the victim's latencies
/// in microseconds and how many records the neighbour landed.
fn arm(depth: usize) -> (Vec<f64>, u64) {
    let dir = TempDir::new().expect("tempdir");
    let path = dir.path().join("wal");
    glommio::LocalExecutorBuilder::default()
        .name("wal-depth")
        .spawn(move || async move {
            let wal = Rc::new(Wal::create(&path, shard_uuid()).await.expect("create"));
            let stop = Rc::new(Cell::new(false));
            let landed = Rc::new(Cell::new(0u64));

            let mut neighbours = Vec::new();
            for lane in 0..depth {
                let wal = Rc::clone(&wal);
                let stop = Rc::clone(&stop);
                let landed = Rc::clone(&landed);
                neighbours.push(glommio::spawn_local(async move {
                    let mut slot = (lane as u64 + 1) * 1_000_000;
                    while !stop.get() && landed.get() < NEIGHBOUR_CAP {
                        slot += 1;
                        if wal.append(record(NEIGHBOUR_NS, slot)).await.is_err() {
                            break;
                        }
                        landed.set(landed.get() + 1);
                    }
                }));
            }

            let mut slot = 1u64;
            for _ in 0..WARMUP {
                slot += 1;
                wal.append(record(VICTIM_NS, slot)).await.expect("warmup");
            }
            let mut out = Vec::with_capacity(SAMPLES);
            for _ in 0..SAMPLES {
                slot += 1;
                let r = record(VICTIM_NS, slot);
                let t0 = Instant::now();
                wal.append(r).await.expect("victim append");
                out.push(t0.elapsed().as_secs_f64() * 1e6);
            }

            stop.set(true);
            for n in neighbours {
                n.await;
            }
            let count = landed.get();
            match Rc::try_unwrap(wal) {
                Ok(owned) => owned.shutdown().await.expect("shutdown"),
                Err(_) => panic!("a neighbour task still holds the WAL"),
            }
            (out, count)
        })
        .expect("spawn")
        .join()
        .expect("join")
}

#[test]
#[ignore = "measurement harness; release-only, writes a few hundred MiB"]
fn wal_append_latency_versus_inflight_depth() {
    println!(
        "victim: 1 append in flight, {SAMPLES} samples. neighbour: D appends in flight, \
         ~4 KiB Encode records, fresh WAL per arm."
    );
    let mut floor_p99 = f64::NAN;
    for depth in DEPTHS {
        let (us, landed) = arm(depth);
        let (p50, p90, p99, max, mean) = summarise(us);
        if depth == 0 {
            floor_p99 = p99;
        }
        println!(
            "DEPTH {depth:<3} p50={p50:>8.1}us p90={p90:>8.1}us p99={p99:>9.1}us \
             max={max:>9.1}us mean={mean:>8.1}us  p99-over-floor={:+.1}us  nbr_records={landed}",
            p99 - floor_p99
        );
    }
    println!("MEASUREMENT-COMPLETE wal_append_latency_versus_inflight_depth");
}
