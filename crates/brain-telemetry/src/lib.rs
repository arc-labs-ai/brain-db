//! Dependency-free telemetry primitives.
//!
//! The opt-in `enabled` feature collects metrics. [Level] controls the
//! runtime cost tier, from counters through timers to detailed instrumentation.
//! Without the feature, recording is a no-op, snapshots are empty or zero, and
//! telemetry allocates no per-thread slots and reads no clocks.

#![forbid(unsafe_code)]

mod level;
mod metric;
mod per_thread;
mod timing;

#[cfg(feature = "prometheus")]
pub mod prometheus;

pub use level::{
    at_least, install_level, level, Level, LevelAlreadyInstalled, LevelParseError, ENABLED,
};
pub use metric::{
    Buckets, Counter, CounterVec, Gauge, Histogram, HistogramSnapshot, HistogramVec, Labels,
    LocalCounter, Padded, Unit,
};
pub use timing::{PollSink, PollTimer, StageTimer};
