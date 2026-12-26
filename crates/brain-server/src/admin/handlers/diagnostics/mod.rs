//! Admin HTTP handlers for shard diagnostics.
//!
//! `POST /v1/diagnostics/profile?shard=N[&duration_secs=D]` captures a
//! bounded userspace CPU profile on one shard executor.
//!
//! `GET /v1/diagnostics/debug-snapshot?shard=N` reports active dispatches,
//! pending requests, the durable extraction backlog, index/storage counters,
//! workers, and recent error callsites.

mod debug_snapshot;
mod profile;

pub use debug_snapshot::debug_snapshot;
pub use profile::profile;
