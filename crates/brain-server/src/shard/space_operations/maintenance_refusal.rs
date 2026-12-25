//! How background maintenance answers a space whose storage refused it.

use std::num::NonZeroU64;
use std::sync::Arc;

use brain_core::{NamespaceId, SpaceId};
use brain_metadata::{PlacementState, SpacePlacements};
use brain_ops::OpError;

use super::errors::unavailable;
use super::SpaceOperations;

impl SpaceOperations {
    /// Whether a maintenance pass finds no work in `space` after its storage
    /// answered `refusal` as unavailable. A space with no placement was never
    /// created or is already deleted, and a retiring placement belongs to a
    /// delete under way: neither holds work, so the pass answers `Ok(())` and
    /// counts nothing done. Any other placement, and a namespace with no
    /// address, answers `refusal`, so a live space whose storage is
    /// unavailable is reported, never skipped. Reclaim, backfill and history
    /// expiry all decide through this one rule.
    pub async fn unavailable_space_holds_no_work(
        self: &Arc<Self>,
        namespace: NamespaceId,
        space: SpaceId,
        refusal: OpError,
    ) -> Result<(), OpError> {
        let stores = self.stores.clone();
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                let Some(paths) = stores.catalog().lookup(namespace) else {
                    return Err(refusal);
                };
                let control = stores.get(namespace).map_err(unavailable)?;
                let placement = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
                    .and_then(|placements| placements.lookup(space))
                    .map_err(unavailable)?;
                match placement.map(|placement| placement.state()) {
                    None | Some(PlacementState::Retiring { .. }) => Ok(()),
                    Some(_) => Err(refusal),
                }
            })
        })
        .await
    }
}
