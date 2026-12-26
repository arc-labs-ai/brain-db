//! The memory state machine of a created space, read back after every step
//! and after every way a server can stop.
//!
//! Each test drives ENCODE, SUPERSEDE, FORGET (soft and hard), RESTORE and
//! SESSION_DELETE against a real-keystore shard and against a model of the
//! state they must leave, then reads the space back: MEMORY_LIST in each
//! lifecycle state and both directions, MEMORY_INSPECT and MEMORY_GET of
//! every memory, SPACE_LIST's `memory_count` and SESSION_GET's. The file
//! proves:
//!
//! - **encode**: one row per write, identical text collapsing into one memory
//!   (BLAKE3 dedup), timeline order `(ingested_at, memory_id)` with ties
//!   broken by id, and paging that neither skips nor repeats a row;
//! - **replay**: a server killed after its writes are acknowledged recovers
//!   each one exactly once from the write-ahead log — no row listed twice, no
//!   inflated `memory_count`, no rewritten ingestion time — with or without a
//!   checkpoint in between, and however many times the log replays;
//! - **supersede**, **forget**, **restore**: every transition and every
//!   refusal leaves the listings, the counts and the reads in agreement;
//! - **grace**: a soft-forgotten memory leaves every read once its window
//!   closes and cannot be restored;
//! - **reclaim**: slot reclamation removes an expired memory row and never
//!   re-issues its id;
//! - **session**: deleting a session forgets exactly its live memories.
//!
//! Each module runs alone: `cargo test -p brain-server --test
//! deep_memory_lifecycle -- <module>::`.
//!
//! Linux-only because the shard runtime uses Glommio.

#![cfg(target_os = "linux")]

use brain_server::config;

mod support_derived;
mod support_harness;

#[path = "deep_memory_lifecycle/fixture.rs"]
mod fixture;

#[path = "deep_memory_lifecycle/crash.rs"]
mod crash;
#[path = "deep_memory_lifecycle/encode.rs"]
mod encode;
#[path = "deep_memory_lifecycle/forget.rs"]
mod forget;
#[path = "deep_memory_lifecycle/grace.rs"]
mod grace;
#[path = "deep_memory_lifecycle/reclaim.rs"]
mod reclaim;
#[path = "deep_memory_lifecycle/replay.rs"]
mod replay;
#[path = "deep_memory_lifecycle/restore.rs"]
mod restore;
#[path = "deep_memory_lifecycle/session.rs"]
mod session;
#[path = "deep_memory_lifecycle/supersede.rs"]
mod supersede;
