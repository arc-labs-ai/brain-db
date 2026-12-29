mod admission_metrics;
mod idle;
mod rss;

pub use admission_metrics::AdmissionMetrics;
pub use idle::Activity;
pub use rss::MemoryBudget;

use std::time::Instant;

use anyhow::Result;

use crate::{config::Config, server};

pub fn rayon_pool_builder(threads: usize) -> rayon::ThreadPoolBuilder {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .panic_handler(|payload| {
            // Outside batch containment, the job's reply sender drops and the
            // worker logs the panic and keeps serving.
            let message = if let Some(message) = payload.downcast_ref::<&'static str>() {
                *message
            } else if let Some(message) = payload.downcast_ref::<String>() {
                message.as_str()
            } else {
                "non-string panic payload"
            };
            tracing::error!(panic_message = message, "extraction worker job panicked");
        })
}

pub fn run(config: Config, started: Instant) -> Result<()> {
    rayon_pool_builder(config.threads()).build_global()?;
    tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()?
        .block_on(server::serve(config, started))
}
