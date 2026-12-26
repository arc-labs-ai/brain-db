//! Transactions, sessions and the SUBSCRIBE feeds of a created space, read
//! back after every transition and after every way a server can stop.
//!
//! Each test drives a real-keystore shard over the wire as a service
//! principal acting for one subject, then reads the space back — MEMORY_GET,
//! MEMORY_LIST, SPACE_LIST and SESSION_GET/LIST counts, and the settlement
//! journal replayed from position 0 — rather than trusting the answer of the
//! step under test. The file proves:
//!
//! - **txn**: a transaction applies all of its members or none; work buffered
//!   in an open transaction leaves nothing behind a restart or a kill; a
//!   commit, an abort and their retries answer the same receipt; a BEGIN
//!   never reports an open transaction that is dead; a transaction too large
//!   for one log record is refused once, not on every retried commit; and
//!   read-your-writes and deduplication stop exactly at the transaction
//!   boundary;
//! - **session**: a recreated session starts empty and its counts agree on
//!   every surface across a kill, and a repeated SESSION_CREATE never
//!   rewrites the first incarnation;
//! - **events**: the journal resumes at exactly the next position across a
//!   restart and a kill, honours every filter a subscriber names, never
//!   carries another space's or another generation's events, reports a
//!   commit, an abort, a session delete and a hard forget exactly, and a
//!   slow consumer is told what it missed.
//!
//! Each module runs alone: `cargo test -p brain-server --test
//! deep_txn_sessions_events -- <module>::`. Tests marked
//! `#[ignore = "bug: …"]` assert the correct behaviour of a known defect;
//! run them with `-- --ignored`.
//!
//! Linux-only because the shard runtime uses Glommio.

#![cfg(target_os = "linux")]

use brain_server::config;

mod support_derived;
mod support_harness;

#[path = "deep_txn_sessions_events/fixture.rs"]
mod fixture;

#[path = "deep_txn_sessions_events/crash.rs"]
mod crash;
#[path = "deep_txn_sessions_events/events.rs"]
mod events;
#[path = "deep_txn_sessions_events/forget_obligations.rs"]
mod forget_obligations;
#[path = "deep_txn_sessions_events/session.rs"]
mod session;
#[path = "deep_txn_sessions_events/txn.rs"]
mod txn;
