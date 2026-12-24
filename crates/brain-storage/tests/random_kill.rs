//! Random-kill recovery property test.
//!
//! For 1000 deterministically-seeded iterations:
//!
//! 1. Create a fresh shard (arena + WAL).
//! 2. Append N records, each ack'd by `write_at` + `fdatasync`.
//! 3. Clean-shutdown the WAL.
//! 4. Simulate a crash by truncating the segment file at a random byte
//!    offset (covers the "last write was partial" case as well as any
//!    cleanly-flushed prefix).
//! 5. Reopen and call `recover`.
//! 6. Assert that the set of recovered records is exactly the prefix that
//!    physically survived the truncation — no extras, no gaps.
//!
//! ## Why file truncation, not `kill -9`
//!
//! The contract is purely about *file state after a crash*: the kernel
//! may have written any prefix of the last batch. Truncation at a random
//! byte simulates that prefix space exactly — deterministically, fast,
//! and without OS-coupling.
//!
//! ## Reproducing a failure
//!
//! Failure messages include the iteration number and the LCG seed:
//!
//!   iter 437 seed=0x9B3D08F2E12A4901: <reason>
//!
//! Add a one-shot test against that exact seed to reproduce.

#![allow(clippy::cast_possible_truncation)]

use brain_core::{MemoryId, MemoryKind, RequestId, SessionId, SpaceId};
use brain_storage::arena::ArenaFile;
use brain_storage::recovery::{recover, RoutedInMemorySinks};
use brain_storage::wal::{EncodePayload, Lsn, Wal, WalPayload, WalRecord, WAL_SEGMENT_HEADER_LEN};
use std::fs;
use std::path::Path;

const N_RECORDS: u64 = 100;

/// Stand-in length for one sealed payload. The codec requires only that
/// `sealed_text` be non-empty — a record with no sealed text is one no
/// encode path can write — so the value is free and the length is not.
const SEALED_TEXT_LEN: usize = 64;

/// The plaintext byte length the record states. It rides the record because
/// replay stamps it on the row it rebuilds and cannot measure a ciphertext.
const PLAINTEXT_LEN: u32 = 24;

/// The tenant every record here is written under. Named in both places a
/// record states a namespace — the payload field and the memory id — because
/// replay refuses a record whose two statements disagree, and routed to its own
/// store because that is the store a tenant read of it resolves through.
const FIXTURE_NAMESPACE: u32 = 1;
/// Default smoke-test iteration count. Runs every `cargo test`.
const SMOKE_ITERATIONS: u64 = 100;
/// Full-sweep iteration count. Gated behind `#[ignore]`
/// because the full sweep takes ~3 minutes in the dev container. Run via
/// `cargo test --test random_kill -- --ignored` (or in CI).
const FULL_ITERATIONS: u64 = 1000;

/// Arbitrary 64-bit seed; the test loops `BASE_SEED + iter * GOLDEN`.
const BASE_SEED: u64 = 0xBADC_0FFE_E0DD_F00D;
/// Golden-ratio mixer for spreading iteration indices across the seed space.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

// ---------------------------------------------------------------------------
// RNG.
// ---------------------------------------------------------------------------

/// Hand-rolled LCG (Numerical Recipes constants). Deterministic per seed;
/// quality sufficient for the property under test.
fn rng_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

// ---------------------------------------------------------------------------
// Fixture helpers.
// ---------------------------------------------------------------------------

fn shard_uuid_from_seed(seed: u64) -> [u8; 16] {
    // Take 16 bytes from the seed's low half + high half; force the first
    // byte non-zero so the UUID isn't all-zero (the reserved "null"
    // pattern).
    let lo = seed.to_le_bytes();
    let hi = seed.wrapping_mul(GOLDEN).to_le_bytes();
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&lo);
    out[8..].copy_from_slice(&hi);
    if out[0] == 0 {
        out[0] = 1;
    }
    out
}

fn bytes16_from(seed: u64) -> [u8; 16] {
    let lo = seed.to_le_bytes();
    let hi = seed.wrapping_mul(GOLDEN).to_le_bytes();
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&lo);
    out[8..].copy_from_slice(&hi);
    out
}

fn gen_record(rng: &mut u64, slot: u64) -> WalRecord {
    let r1 = rng_next(rng);
    let r2 = rng_next(rng);
    let r3 = rng_next(rng);
    let r4 = rng_next(rng);

    let payload = EncodePayload {
        sealed_source_context: Vec::new(),
        memory_id: MemoryId::pack(FIXTURE_NAMESPACE, slot, 1),
        request_id: RequestId::from(bytes16_from(r1)),
        space_id: SpaceId::from(bytes16_from(r2)),
        namespace_id: brain_core::NamespaceId::from(FIXTURE_NAMESPACE),
        session_id: SessionId(r3),
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: bytes16_from(r4),
        // Opaque bytes, and deliberately not a ciphertext. The encode path
        // seals the text and the embedding before the record is appended;
        // this layer links no cryptographic implementation and never
        // interprets either field, so a fixture here is a byte container.
        // What the test needs of these bytes is that a torn tail is never
        // returned as a valid record, which needs no key.
        sealed_text: vec![slot as u8 | 0x80; SEALED_TEXT_LEN],
        text_len: PLAINTEXT_LEN,
        sealed_vector: vec![slot as u8 | 0x40; brain_core::VECTOR_DIM * 4],
        vector_dims: brain_core::VECTOR_DIM as u16,
        edges: vec![],
        request_hash: [0; 32],
        response_payload: vec![],
        deduplicate: false,
        // No dedup opt-in, so no preimage: the BLAKE3 of the text rides the
        // record only for a write that asked to deduplicate, because replay
        // can no longer compute one from a sealed text.
        content_hash: None,
        created_at_unix_nanos: 1_700_000_000_000_000_000,
        subject: None,
        tier: brain_core::TrustTier::Observed as u8,
    };
    WalRecord::from_typed(
        Lsn(0),
        0,
        1_700_000_000_000_000_000,
        r2 ^ r3,
        &WalPayload::Encode(payload),
    )
}

/// Pre-create the arena file so `recover` can reopen it after the WAL is
/// torn. Capacity sized for N_RECORDS plus headroom.
fn pre_create_arena(arena_path: &Path, shard_uuid: [u8; 16]) {
    let _arena =
        ArenaFile::open(arena_path, shard_uuid, 256).expect("arena pre-create should succeed");
    // Drop closes the file via munmap.
}

/// Write N records via `Wal::append`. Returns each record's encoded size and
/// the updated RNG state.
///
/// `Wal::*` are async and live on Glommio. We host them
/// on a fresh `LocalExecutor` per call — short-lived, no pinning needed for
/// correctness (the executor stays on the spawning thread's lifetime).
fn write_records(
    wal_dir: &Path,
    shard_uuid: [u8; 16],
    rng: &mut u64,
) -> Result<Vec<usize>, String> {
    let mut rng_state = *rng;
    let wal_dir_buf = wal_dir.to_path_buf();
    let (lens, new_rng) = glommio::LocalExecutorBuilder::default()
        .name("random-kill-wal")
        .spawn(move || async move {
            let wal = Wal::create(&wal_dir_buf, shard_uuid)
                .await
                .map_err(|e| format!("Wal::create: {e}"))?;
            let mut lens = Vec::with_capacity(N_RECORDS as usize);
            for slot in 0..N_RECORDS {
                let r = gen_record(&mut rng_state, slot);
                lens.push(r.encoded_len());
                wal.append(r)
                    .await
                    .map_err(|e| format!("Wal::append: {e}"))?;
            }
            wal.shutdown()
                .await
                .map_err(|e| format!("Wal::shutdown: {e}"))?;
            Ok::<_, String>((lens, rng_state))
        })
        .map_err(|e| format!("LocalExecutorBuilder::spawn: {e}"))?
        .join()
        .map_err(|e| format!("executor join: {e}"))??;
    *rng = new_rng;
    Ok(lens)
}

fn truncate_segment(seg_path: &Path, new_len: u64) -> Result<(), String> {
    fs::OpenOptions::new()
        .write(true)
        .open(seg_path)
        .map_err(|e| format!("open: {e}"))?
        .set_len(new_len)
        .map_err(|e| format!("set_len: {e}"))
}

fn expected_count_for_truncation(record_lens: &[usize], trunc_offset: u64) -> u64 {
    let mut cursor = WAL_SEGMENT_HEADER_LEN as u64;
    let mut count = 0u64;
    for &len in record_lens {
        let next = cursor + len as u64;
        if next <= trunc_offset {
            count += 1;
            cursor = next;
        } else {
            break;
        }
    }
    count
}

// ---------------------------------------------------------------------------
// The core invariant check.
// ---------------------------------------------------------------------------

fn run_iteration(seed: u64, trunc_strategy: TruncStrategy) -> Result<(), String> {
    let mut rng = seed;
    let shard_uuid = shard_uuid_from_seed(seed);

    let tmp = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let arena_path = tmp.path().join("arena.bin");
    let wal_dir = tmp.path().join("wal");

    pre_create_arena(&arena_path, shard_uuid);

    let record_lens = write_records(&wal_dir, shard_uuid, &mut rng)?;

    let seg_path = wal_dir.join("0000000000.wal");
    let file_size = fs::metadata(&seg_path)
        .map_err(|e| format!("metadata: {e}"))?
        .len();

    let trunc_offset = match trunc_strategy {
        TruncStrategy::HeaderOnly => WAL_SEGMENT_HEADER_LEN as u64,
        TruncStrategy::ExactMidBoundary => {
            // Truncate exactly at the boundary between records[49] and records[50].
            let mut cursor = WAL_SEGMENT_HEADER_LEN as u64;
            for &len in &record_lens[..50] {
                cursor += len as u64;
            }
            cursor
        }
        TruncStrategy::None => file_size,
        TruncStrategy::Random => {
            // Pick a uniformly-random offset in [HEADER_LEN, file_size].
            let range = file_size - WAL_SEGMENT_HEADER_LEN as u64 + 1;
            let pick = rng_next(&mut rng);
            WAL_SEGMENT_HEADER_LEN as u64 + (pick % range)
        }
    };

    truncate_segment(&seg_path, trunc_offset)?;
    let expected = expected_count_for_truncation(&record_lens, trunc_offset);

    let mut arena =
        ArenaFile::open(&arena_path, shard_uuid, 256).map_err(|e| format!("arena reopen: {e}"))?;
    let sink = RoutedInMemorySinks::for_namespace(FIXTURE_NAMESPACE);
    let (report, _allocator) =
        recover(&mut arena, &wal_dir, shard_uuid, &sink).map_err(|e| format!("recover: {e}"))?;

    // -- Assertions. --

    if report.records_replayed != expected {
        return Err(format!(
            "records_replayed: expected {expected}, got {} (trunc_offset={trunc_offset}, file_size={file_size})",
            report.records_replayed,
        ));
    }
    if report.records_skipped != 0 {
        return Err(format!(
            "records_skipped should be 0 (fresh sink), got {}",
            report.records_skipped
        ));
    }
    if report.records_discarded != 0 {
        return Err(format!(
            "records_discarded should be 0 (no TXN markers), got {}",
            report.records_discarded
        ));
    }
    // Across every sink: the assertion is which LSNs replayed, not which store
    // each one landed in.
    let sink_lsns: Vec<u64> = sink.applied_everywhere().keys().copied().collect();
    let expected_lsns: Vec<u64> = (1..=expected).collect();
    if sink_lsns != expected_lsns {
        return Err(format!(
            "sink LSN set mismatch (trunc_offset={trunc_offset}): expected {expected_lsns:?}, got {sink_lsns:?}",
        ));
    }
    if expected > 0 && report.next_lsn != expected + 1 {
        // After replay, next_lsn is one past the last applied LSN.
        return Err(format!(
            "next_lsn: expected {}, got {} (trunc_offset={trunc_offset})",
            expected + 1,
            report.next_lsn,
        ));
    }

    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum TruncStrategy {
    /// Truncate to exactly the segment header — no records survive.
    HeaderOnly,
    /// Truncate exactly at the boundary between record 50 and record 51.
    ExactMidBoundary,
    /// No truncation — all records survive.
    None,
    /// Random offset in `[HEADER_LEN, file_size]`.
    Random,
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[test]
fn sentinel_header_only_truncation() {
    // Seed picked deterministically; not the LCG-derived per-iter seed.
    run_iteration(0xC0FF_EE00_DEC0_DE01, TruncStrategy::HeaderOnly)
        .expect("header-only truncation case");
}

#[test]
fn sentinel_mid_boundary_truncation() {
    run_iteration(0xC0FF_EE00_DEC0_DE02, TruncStrategy::ExactMidBoundary)
        .expect("exact mid-boundary truncation case");
}

#[test]
fn sentinel_no_truncation() {
    run_iteration(0xC0FF_EE00_DEC0_DE03, TruncStrategy::None)
        .expect("no-truncation case (file intact)");
}

fn run_seeded_sweep(iterations: u64) -> Result<(), String> {
    let mut failures: Vec<String> = Vec::new();
    for iter in 0..iterations {
        let seed = BASE_SEED.wrapping_add(iter.wrapping_mul(GOLDEN));
        if let Err(e) = run_iteration(seed, TruncStrategy::Random) {
            failures.push(format!("iter {iter} seed={seed:#018x}: {e}"));
            // Bail after the first 5 so the panic message stays readable.
            if failures.len() >= 5 {
                break;
            }
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} failure(s) observed (first 5 shown):\n{}",
            failures.len(),
            failures.join("\n")
        ))
    }
}

/// Smoke version of the property test. Runs on every `cargo test`.
///
/// 100 iterations × 100 records ≈ 20 seconds in the dev container.
#[test]
fn random_kill_recovery_smoke() {
    run_seeded_sweep(SMOKE_ITERATIONS).unwrap();
}

/// Full-sweep version ("Run 1000 iterations; expect
/// 100% success"). Gated behind `#[ignore]` because the full sweep is
/// slow (~3 minutes in the dev container).
///
/// Run with: `cargo test -p brain-storage --test random_kill -- --ignored`
#[test]
#[ignore = "slow; full 1000-iteration sweep — invoke with --ignored in CI"]
fn random_kill_recovery_1000_iterations() {
    run_seeded_sweep(FULL_ITERATIONS).unwrap();
}

/// Crash a sink with a generated durable checkpoint and volatile applied tail.
#[test]
fn checkpointed_state_and_log_replay_restore_the_acked_prefix_once() {
    for iteration in 0..SMOKE_ITERATIONS {
        let seed = BASE_SEED.wrapping_add(iteration.wrapping_mul(GOLDEN));
        checkpointed_crash(seed).unwrap_or_else(|error| panic!("seed={seed:#018x}: {error}"));
    }
}

fn checkpointed_crash(seed: u64) -> Result<(), String> {
    let mut rng = seed;
    let shard_uuid = shard_uuid_from_seed(seed);
    let tmp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let arena_path = tmp.path().join("arena.bin");
    let wal_dir = tmp.path().join("wal");
    pre_create_arena(&arena_path, shard_uuid);
    let lengths = write_records(&wal_dir, shard_uuid, &mut rng)?;

    // Complete records before the torn suffix model the WAL-acknowledged
    // prefix. Only the generated checkpoint survives on the sink side.
    let acked = rng_next(&mut rng) % N_RECORDS;
    let applied = rng_next(&mut rng) % (acked + 1);
    let mut durable = Vec::new();
    let mut volatile = Vec::new();
    for lsn in 1..=applied {
        volatile.push(lsn);
        if rng_next(&mut rng) >> 62 == 0 {
            durable.clone_from(&volatile);
        }
    }
    let durable_lsn = durable.last().copied().unwrap_or(0);
    let (complete, tail) = lengths.split_at(acked as usize);
    let torn_bytes = rng_next(&mut rng) % tail[0] as u64;
    let offset = WAL_SEGMENT_HEADER_LEN as u64 + complete.iter().sum::<usize>() as u64 + torn_bytes;
    truncate_segment(&wal_dir.join("0000000000.wal"), offset)?;

    let sink = RoutedInMemorySinks::for_namespace(FIXTURE_NAMESPACE);
    sink.set_durable_lsn(durable_lsn);
    let mut arena = ArenaFile::open(&arena_path, shard_uuid, 256).map_err(|e| e.to_string())?;
    let (report, _) =
        recover(&mut arena, &wal_dir, shard_uuid, &sink).map_err(|e| e.to_string())?;
    let expected = (1..=acked).collect::<Vec<_>>();
    durable.extend(sink.applied_everywhere().keys().copied());
    if durable != expected
        || report.records_replayed != acked - durable_lsn
        || report.records_skipped != durable_lsn
        || report.records_discarded != 0
    {
        return Err(format!(
            "checkpoint={durable_lsn}, acked={acked}, recovered={durable:?}, report={report:?}"
        ));
    }
    Ok(())
}
