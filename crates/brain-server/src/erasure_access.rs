//! What subject erasure reaches inside the shard that the public shard types
//! do not offer: the signer every destruction record and erasure receipt is
//! signed with, and a shard's namespace stores. Neither leaves this crate.

use brain_crypto::{LogError, LogSigner};
use brain_planner::executor::context::NamespaceStores;

/// Signs destruction records and erasure receipts with the deployment's
/// signing key.
pub trait DestructionSigner {
    fn signer(&self) -> Result<LogSigner, LogError>;
}

/// The namespace registry and tenant row stores a shard serves. `None` on a
/// handle with no stores behind it.
pub trait ShardNamespaceStores {
    fn namespace_stores(&self) -> Option<&NamespaceStores>;
}
