//! Startup orchestration for TLS setup, boot phase tracking, shutdown signal
//! handling, and graceful shard drain. `main::run` wires these pieces together.

#[cfg(target_os = "linux")]
pub mod logging;
#[cfg(target_os = "linux")]
pub mod shutdown;
#[cfg(target_os = "linux")]
pub mod signals;
#[cfg(target_os = "linux")]
pub mod tls;
#[cfg(target_os = "linux")]
pub mod tracing;
