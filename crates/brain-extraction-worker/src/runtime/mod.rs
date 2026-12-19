mod admission_metrics;
mod idle;
mod rss;

pub use admission_metrics::AdmissionMetrics;
pub use idle::Activity;
pub use rss::MemoryBudget;

use std::time::Instant;

use anyhow::Result;

use crate::{config::Config, server};

pub fn run(config: Config, started: Instant) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(config.threads())
        .build_global()?;
    tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()?
        .block_on(server::serve(config, started))
}
