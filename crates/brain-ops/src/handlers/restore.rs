//! The answer to an admin memory restore, `POST /v1/memories/{id}/restore`.
//!
//! A restore re-activates a soft-forgotten memory of one `(namespace,
//! space)` and reverts the cascade its FORGET applied. It is refused when it
//! cannot be honored:
//! - **hard-forgotten** — hard FORGET is the irreversible privacy escape
//!   hatch (invariant #6); its plaintext and artifacts are already purged.
//! - **past grace** — once `tombstoned_at + grace` passes, slot
//!   reclamation reaps the memory and its undo journal, so the forget is
//!   no longer reversible.

/// What a restore resolved the request to. The HTTP layer maps each variant
/// to a status code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdminRestoreOutcome {
    /// No such memory in the named `(namespace, space)`. Maps to `404`.
    NotFound,
    /// The memory was soft-forgotten within grace and has been
    /// re-activated with its cascade reverted. Maps to `200`.
    Restored,
    /// The memory was already active. Idempotent no-op success. Maps to
    /// `200`.
    AlreadyActive,
    /// The memory was hard-forgotten — irreversible. Maps to `409`.
    HardForgotten,
    /// The soft-forget grace window has passed, or the memory carries no
    /// tombstone time to measure it from — irreversible. Maps to `409`.
    PastGrace,
}
