//! # brain-plugins
//!
//! Plugin surface for the Brain write pipeline.
//!
//! **Nothing in the workspace depends on this crate.** No shard builds a
//! [`PluginRegistry`], no plugin ships, and the
//! `brain_extractors::enricher_hook::EnricherHook` seam this registry
//! implements is invoked only from that module's own tests. Every
//! sentence below about "the pipeline" or "the host" describes the
//! contract an implementor would get once a shard wires the registry in,
//! not a path a write currently takes.
//!
//! Two plugin kinds, each anchored on the shared lifecycle trait
//! [`RecallPlugin`]:
//!
//! - [`EnricherPlugin`] — mutate candidate items between extraction
//!   and persistence. Adds, mutates, or drops [`brain_extractors::framework::item::ExtractedItem`]s.
//! - [`ConnectorPlugin`] — pull raw memories from external sources. No
//!   connector implementation exists, and nothing polls one.
//!
//! Plugins must be sync: they would run on the writer's Glommio
//! executor, so they MUST NOT spawn threads, await on tokio futures, or
//! perform synchronous IO that exceeds a few microseconds. Use
//! plugin-side caches and pre-built indexes for any non-trivial work.
//!
//! Plugins are registered at compile time via
//! [`PluginRegistry::register_enricher`] / [`PluginRegistry::register_connector`].
//! Dynamic loading is not supported.
//!
//! # Failure isolation
//!
//! The registry runs every plugin hook (`initialize`, `shutdown`, `enrich`,
//! and `fetch`) inside [`brain_core::contain`]. A panic becomes
//! [`PluginError::Panicked`] even under the server's abort hook. A panicking
//! initializer leaves the plugin unregistered. A shutdown panic is logged
//! and every remaining plugin is still shut down. Enricher failures are
//! logged and reported in the outcome row, and the chain continues with the
//! items as the failing plugin left them.
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//! use brain_plugins::{
//!     EnricherInput, EnricherOutput, EnricherPlugin, PluginRegistry,
//!     PluginResult, RecallPlugin,
//! };
//!
//! struct Tagger;
//! impl RecallPlugin for Tagger {
//!     fn plugin_id(&self) -> &'static str { "example:tagger" }
//!     fn plugin_name(&self) -> &'static str { "Tagger" }
//!     fn initialize(&self, _: &serde_json::Value) -> PluginResult<()> { Ok(()) }
//! }
//! impl EnricherPlugin for Tagger {
//!     fn enrich(&self, _input: EnricherInput<'_>) -> PluginResult<EnricherOutput> {
//!         Ok(EnricherOutput::zero())
//!     }
//! }
//!
//! let mut reg = PluginRegistry::new();
//! reg.register_enricher(Arc::new(Tagger), &serde_json::Value::Null).unwrap();
//! assert_eq!(reg.enricher_ids(), vec!["example:tagger"]);
//! ```

#![forbid(unsafe_code)]

pub mod connector;
pub mod enricher;
pub mod errors;
pub mod recall;
pub mod registry;

pub use connector::{ConnectorItem, ConnectorPlugin, ConnectorRequest, ConnectorResponse};
pub use enricher::{EnricherInput, EnricherOutput, EnricherPlugin};
pub use errors::{PluginError, PluginResult};
pub use recall::RecallPlugin;
pub use registry::{EnricherOutcome, PluginRegistry};
