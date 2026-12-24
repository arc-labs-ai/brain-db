//! Per-server request and connection limits.
//!
//! The HTTP/1 parser enforces the request head size and the deadline from
//! [`ServerLimits::connection_head_timeout`]. The Brain dispatch path enforces
//! body size and handler timeouts.

use std::time::Duration;

/// Default 16 KiB limit for the full request head (request line and headers)
/// and for chunked trailers. An oversized request head receives HTTP 431.
pub const DEFAULT_MAX_HEADER_BYTES: usize = 16 * 1024;

/// Default per-request body ceiling. 16 MiB matches
/// [`crate::body::MAX_BODY_BYTES`].
pub const DEFAULT_MAX_BODY_BYTES: u64 = crate::body::MAX_BODY_BYTES;

/// Default per-request wall-clock timeout (head + body + handler).
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Default idle limit. The next request head must arrive within the smaller
/// of this limit and [`DEFAULT_REQUEST_TIMEOUT`], which is 30 seconds by default.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Request and connection limits for the brain-http server.
/// Hyper applies `max_header_bytes` through `max_header_size` to the full
/// request head and to chunked trailers. It returns HTTP 431 for an oversized
/// request head and uses [`Self::connection_head_timeout`] for the head deadline.
#[derive(Debug, Clone)]
pub struct ServerLimits {
    /// Maximum bytes for the request head (request line and headers) and for
    /// chunked trailers.
    pub max_header_bytes: usize,
    /// Maximum inbound body size.
    pub max_body_bytes: u64,
    /// Per-request wall-clock timeout (head + body + handler).
    pub request_timeout: Duration,
    /// The wait for the next request head on a keep-alive connection is bounded
    /// by the smaller of this limit and `request_timeout`.
    pub idle_timeout: Duration,
}

impl Default for ServerLimits {
    fn default() -> Self {
        Self {
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
        }
    }
}

impl ServerLimits {
    /// The wait for a complete request head is subject to both the request
    /// deadline and the connection idle limit.
    #[must_use]
    pub fn connection_head_timeout(&self) -> Duration {
        self.request_timeout.min(self.idle_timeout)
    }

    /// The documented defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Override `max_header_bytes`.
    #[must_use]
    pub fn with_max_header_bytes(mut self, bytes: usize) -> Self {
        self.max_header_bytes = bytes;
        self
    }

    /// Override `max_body_bytes`.
    #[must_use]
    pub fn with_max_body_bytes(mut self, bytes: u64) -> Self {
        self.max_body_bytes = bytes;
        self
    }

    /// Override `request_timeout`.
    #[must_use]
    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// Override `idle_timeout`.
    #[must_use]
    pub fn with_idle_timeout(mut self, timeout: Duration) -> Self {
        self.idle_timeout = timeout;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_chain_overrides() {
        let l = ServerLimits::new()
            .with_max_header_bytes(1024)
            .with_max_body_bytes(2048)
            .with_request_timeout(Duration::from_millis(500))
            .with_idle_timeout(Duration::from_secs(5));
        assert_eq!(l.max_header_bytes, 1024);
        assert_eq!(l.max_body_bytes, 2048);
        assert_eq!(l.request_timeout, Duration::from_millis(500));
        assert_eq!(l.idle_timeout, Duration::from_secs(5));
    }
}
