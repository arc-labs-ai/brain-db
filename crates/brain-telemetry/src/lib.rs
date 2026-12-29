//! Engine telemetry for shard-local request recording and span collection.
//!
//! Without the `telemetry` feature, recorder folds and span pushes are no-ops.
//! The stage clock and I/O tally remain available for request receipts.

#![forbid(unsafe_code)]

mod io_tally;
mod recorder;
mod resources;
mod ring;
mod sampler;
mod span;
mod stage_clock;
mod switches;

pub use io_tally::IoTally;
pub use recorder::{Recorder, RecorderSnapshot};
pub use resources::{MemoryFootprint, ResourceMetrics, ResourceShard, Structure, Work};
pub use ring::SpanRing;
pub use sampler::Sampler;
pub use span::SpanRecord;
pub use stage_clock::StageClock;
pub use switches::TelemetrySwitches;
