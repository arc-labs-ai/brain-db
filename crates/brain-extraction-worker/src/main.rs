mod config;
mod gguf;
mod idle;
mod ipc;
mod model;
mod rss;
mod server;

use std::process::ExitCode;
use std::time::Instant;

use anyhow::Result;

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .json()
        .with_writer(std::io::stderr)
        .init();
    let started = Instant::now();
    match run(started) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            tracing::error!(error = %format_args!("{error:#}"), "extraction worker failed");
            ExitCode::FAILURE
        }
    }
}

fn run(started: Instant) -> Result<()> {
    let config = config::Config::parse(std::env::args_os().skip(1))?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(config.threads)
        .build_global()?;
    tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()?
        .block_on(server::serve(config, started))
}
