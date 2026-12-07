//! Prometheus metrics for the server.
//!
//! [`mod@format`] assembles the scrape from server and shard snapshots.
//! [`request`] records request telemetry, [`otel`] tracks trace export,
//! and [`process`] samples process resources.
//!
//! `brain_telemetry` owns metric primitives, and its `prometheus` module
//! renders family descriptors and samples to Prometheus text.

#![cfg(target_os = "linux")]

pub mod format;
pub mod otel;
pub mod process;
pub mod request;
