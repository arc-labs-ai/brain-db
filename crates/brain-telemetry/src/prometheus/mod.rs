//! Prometheus text exposition from metric descriptors and snapshots.
//!
//! The `prometheus` feature exposes formatting independently of the
//! `enabled` recording feature. Formatting grows a single output buffer.

mod exposition;
mod family;

pub use exposition::Exposition;
pub use family::{Family, Kind};
