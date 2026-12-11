//! Admin route handlers.
//!
//! One module per route family. Multi-action families (snapshot,
//! worker, config, audit, shard, diagnostics, health) are folders with
//! one file per action. Single-action handlers (metrics, rebuild) are flat
//! files inside `handlers/`.
//!
//! Each handler module is internal to `crate::admin` and consumed
//! from the `crate::admin::router` family of `build_*` functions.

pub mod api_keys;
pub mod audit;
pub mod backfill;
pub mod bounds;
pub mod config;
pub mod custody;
pub mod diagnostics;
pub mod erasure;
pub mod extract;
pub mod health;
pub mod memory;
pub mod metrics;
pub mod rebuild;
pub mod schema;
pub mod shard;
pub mod snapshot;
pub mod telemetry;
pub mod worker;
