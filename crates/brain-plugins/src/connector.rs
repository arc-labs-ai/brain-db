//! Connector plugins — pull from external sources before encode.
//!
//! A connector would be a polled source of raw memories: it receives a
//! `since` watermark, returns items newer than it, and reports the next
//! watermark to persist. There is no connector scheduler anywhere in the
//! tree, so nothing polls a connector and nothing persists a watermark.
//! The trait below is the contract a scheduler would hold to.

use crate::errors::PluginResult;
use crate::recall::RecallPlugin;

/// Per-fetch request handed to the connector.
#[derive(Debug, Clone)]
pub struct ConnectorRequest {
    /// Free-text filter the connector applies upstream (the empty
    /// string means "everything").
    pub query: String,
    /// Watermark from the prior successful fetch. `None` for the very
    /// first call (the connector should choose a sensible default, e.g.
    /// "the past 24 hours").
    pub since_unix_nanos: Option<u64>,
    /// Hard cap on items returned. More than this is a contract
    /// violation: `fetch_from_connector` truncates the excess itself
    /// (fail-open) rather than trusting the connector.
    pub max_items: u32,
}

/// One item returned by a connector.
#[derive(Debug, Clone)]
pub struct ConnectorItem {
    /// Upstream-stable id (e.g. message id, file id), for a caller to
    /// deduplicate on across fetches.
    pub external_id: String,
    /// Raw text the encode pipeline will index and extract from.
    pub text: String,
    /// Wall-clock at which the upstream source reports the item was
    /// created.
    pub created_at_unix_nanos: u64,
    /// Optional source URL (e.g. permalink in the upstream system).
    pub source_url: Option<String>,
    /// Plugin-supplied tags applied verbatim to the encoded memory.
    pub tags: Vec<String>,
}

/// Response shape every connector returns.
#[derive(Debug, Clone, Default)]
pub struct ConnectorResponse {
    /// Items pulled from upstream, ordered however the connector
    /// chooses; the order is preserved as returned.
    pub items: Vec<ConnectorItem>,
    /// New watermark to hand back on the next fetch, to be persisted
    /// verbatim and passed as `since_unix_nanos` on the next call.
    pub next_since_unix_nanos: u64,
}

/// Plugin trait for upstream connectors.
///
/// Implementors must also implement [`RecallPlugin`] for the lifecycle
/// hooks.
pub trait ConnectorPlugin: RecallPlugin {
    /// Fetch new items from the upstream source.
    ///
    /// The connector must respect `req.max_items` and emit
    /// monotonically non-decreasing `next_since_unix_nanos` values so a
    /// caller's watermark never goes backward.
    ///
    /// Errors propagate to the caller. Nothing schedules, retries or
    /// pauses a connector today.
    fn fetch(&self, req: ConnectorRequest) -> PluginResult<ConnectorResponse>;
}
