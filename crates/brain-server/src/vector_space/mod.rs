//! The vector space this deployment's vectors live in, and the probe that
//! holds the operator's embedding endpoint to it.
//!
//! - its record — the space as the data directory stores it: crash-safe,
//!   checksummed, refused rather than replaced when corrupt.
//! - its probe — the background task that measures the endpoint and settles
//!   the process's [`brain_embed::EmbedderGate`].

mod probe;
mod record;

pub use probe::{ProbeBackoff, Settlement, UnavailableCause, VectorSpaceProbe};
pub use record::{RecordError, VectorSpaceRecord, RECORD_FILE};
