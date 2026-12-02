//! # brain-http
//!
//! HTTP/1.1, WebSocket, and Server-Sent Events transport for the
//! Brain cognitive substrate.
//!
//! Built on [`hyper`] 1.x as the wire substrate. The crate is
//! **HTTP-version-neutral by construction**: hyper's `Service` trait,
//! `Body` trait, and `Request<B>` / `Response<B>` types all live above
//! the version. HTTP/2 is one feature flag (`hyper/http2`) away when
//! there is a concrete client that needs it.
//!
//! ## What this crate owns
//!
//! - **Routing** — [`Router`](router), a linear scan over registered
//!   exact and prefix specs.
//! - **Error mapping** — Brain-specific [`Error`] taxonomy and its
//!   status table.
//! - **SSE flush discipline** — one event per [`http_body::Frame`], so
//!   each event is its own chunk and its own flush.
//! - **WebSocket upgrade** — request validation,
//!   `Sec-WebSocket-Accept` derivation, the `101` response, and the
//!   bridge from hyper's `Upgraded` to a `WebSocketStream`.
//! - **Bounded body reads** and per-request / per-connection limits.
//!
//! ## What hyper owns (so we don't)
//!
//! - HTTP/1.1 wire parsing + encoding.
//! - Keep-alive state machine.
//! - Chunked transfer encoding.
//! - Body backpressure.
//! - Body trait ([`http_body::Body`]) and standard combinators.
//!
//! ## What tokio-tungstenite owns
//!
//! Everything below the upgrade: frame parsing and masking, control
//! frames, the close handshake, and per-message size limits.
//!
//! ## Feature flags
//!
//! - `server` (default) — server accept loop, router, connection
//!   handling.
//! - `ws` — WebSocket via `tokio-tungstenite`.
//! - `sse` — Server-Sent Events.
//! - `tls` — rustls termination at the server. Implies `server`.
//!
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::missing_errors_doc)]

pub mod body;
pub mod error;
pub mod observability;
pub mod problem;
pub mod service;

#[cfg(feature = "server")]
pub mod router;
#[cfg(feature = "server")]
pub mod server;
#[cfg(feature = "sse")]
pub mod sse;
#[cfg(feature = "server")]
pub mod tcp;
#[cfg(feature = "ws")]
pub mod ws;

// Re-exports — the surface every handler uses.
pub use error::{Error, Result};
pub use http::{
    HeaderMap, HeaderName, HeaderValue, Method, Request, Response, StatusCode, Uri, Version,
};
pub use service::{service_fn, AsyncHandler};
