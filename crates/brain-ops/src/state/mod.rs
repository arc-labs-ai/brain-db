//! Shared per-shard state primitives consumed across the ops crate.
//!
//! These modules hold small, focused state holders that don't fit
//! neatly inside a single handler or worker but are referenced from
//! several:
//!
//! - [`access_buffer`] — RECALL → boost-worker hand-off buffer.
//! - [`ack_codec`] — binary codec for the `WriteAck` the durable
//!   idempotency row stores.
//! - [`idempotency`] — request-hash helpers for the unified write path.
//! - [`txn_lens`] — `ExecutorContext` lens that layers an active txn's
//!   buffered writes on committed state.

pub mod access_buffer;
pub mod ack_codec;
pub mod idempotency;
pub mod txn_lens;
