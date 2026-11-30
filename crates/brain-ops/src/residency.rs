//! The read path's residency gate (§8c).
//!
//! An op on a space's data — read or write — is served only while the space
//! is Active. The
//! gate is the shard's residency manager behind a trait, because the manager
//! (budgets, eviction, the state machine) lives with the shard, above this
//! crate. A context with no gate treats every space as resident — the state
//! of a fixture or of a deployment with no resident budget configured.

use crate::error::OpError;

/// Admits or turns away an op on one space.
pub trait ResidencyGate: Send + Sync {
    /// `Ok` when `space` is Active; a `read` is then counted toward its
    /// recency. An Inactive space is activated and the op answered with
    /// [`OpError::SpaceActivating`]; a space that cannot be made resident —
    /// over the namespace's budget floor, or Offloaded — is answered with
    /// [`OpError::ActivationRefused`].
    ///
    /// # Errors
    /// As above, or the residency state could not be read.
    fn admit(
        &self,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
        read: bool,
    ) -> Result<(), OpError>;

    /// Bring `space`'s rows up to date without making it resident: apply the
    /// WAL records a lazy boot deferred for it (§4b) to its rows on disk and
    /// clear its pending marker. No activation, no budget charge, no RAM
    /// structure. A namespace-wide read calls this for every space it fans
    /// out to, so it never reads a deferred space's stale rows — and never
    /// makes every space it touches resident. A no-op when nothing is pending.
    ///
    /// # Errors
    /// The pending marker or the replay failed.
    fn catch_up(
        &self,
        _namespace: brain_core::NamespaceId,
        _space: brain_core::SpaceId,
    ) -> Result<(), OpError> {
        Ok(())
    }
}
