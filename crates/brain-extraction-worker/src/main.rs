mod batching;
mod config;
mod model;
mod protocol;
mod runtime;
mod server;
mod weights;

use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    let started = Instant::now();
    let config = config::Config::parse(std::env::args_os().skip(1));
    if config.is_ok() {
        // SAFETY: startup has not started Tokio, Rayon, or Candle worker threads.
        unsafe {
            std::env::set_var("RAYON_NUM_THREADS", "1");
            std::env::set_var("CANDLE_NUM_THREADS", "1");
        }
    }
    tracing_subscriber::fmt()
        .json()
        .with_writer(std::io::stderr)
        .init();
    match config.and_then(|config| runtime::run(config, started)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            tracing::error!(error = %format_args!("{error:#}"), "extraction worker failed");
            ExitCode::FAILURE
        }
    }
}
