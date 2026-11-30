//! The read path's residency gate (§8c).
//!
//! A read of a space's data is served only while the space is Active. The
//! gate is the shard's residency manager behind a trait, because the manager
//! (budgets, eviction, the state machine) lives with the shard, above this
//! crate. A context with no gate treats every space as resident — the state
//! of a fixture or of a deployment with no resident budget configured.

use crate::error::OpError;

/// Admits or turns away a read of one space.
pub trait ResidencyGate: Send + Sync {
    /// `Ok` when `space` is Active, and the read is counted toward its
    /// recency. An Inactive space is activated and the read answered with
    /// [`OpError::SpaceActivating`]; a space that cannot be made resident —
    /// over the namespace's budget floor, or Offloaded — is answered with
    /// [`OpError::ActivationRefused`].
    ///
    /// # Errors
    /// As above, or the residency state could not be read.
    fn admit_read(
        &self,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
    ) -> Result<(), OpError>;
}
