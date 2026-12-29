//! Startup dependency activation, TLS setup, boot phase tracking, shutdown
//! signals, and graceful shard drain.

#[cfg(target_os = "linux")]
mod dependencies;
#[cfg(target_os = "linux")]
pub mod logging;
#[cfg(target_os = "linux")]
mod recent_errors;
#[cfg(target_os = "linux")]
pub mod shutdown;
#[cfg(target_os = "linux")]
pub mod signals;
#[cfg(target_os = "linux")]
pub mod tls;
#[cfg(target_os = "linux")]
mod trace_export_health;
#[cfg(target_os = "linux")]
pub mod tracing;

#[cfg(target_os = "linux")]
pub use dependencies::{DependencyActivation, DependencyError, PendingDependencies};
#[cfg(target_os = "linux")]
pub use recent_errors::{ConfigureRecentErrorsError, RecentError, RecentErrorLayer, RecentErrors};
#[cfg(target_os = "linux")]
pub use trace_export_health::{TraceExportHealth, TraceExportReport};
