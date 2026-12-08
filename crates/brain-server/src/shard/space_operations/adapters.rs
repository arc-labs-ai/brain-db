//! The extractor's port onto a shard's space owner.

use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::MemoryId;
use brain_metadata::{DerivationSettlement, MAX_DERIVATIONS_PER_RECORD};
use brain_workers::workers::{
    DerivationMemberOutcome, PortFuture, SpaceDerivationInput, SpaceDerivationPort,
    SpaceDerivationPortError, SpaceDerivationTarget,
};

use super::SpaceOperations;

/// The extractor's port onto this shard's space owner.
pub struct SpaceDerivationAdapter {
    owner: Arc<SpaceOperations>,
}

impl SpaceDerivationAdapter {
    pub fn new(owner: Arc<SpaceOperations>) -> Self {
        Self { owner }
    }
}

impl SpaceDerivationPort for SpaceDerivationAdapter {
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
        Box::pin(Arc::clone(&self.owner).derivation_targets(limit))
    }

    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
        Box::pin(Arc::clone(&self.owner).derivation_inputs(target, limit))
    }

    /// Commits the members one derivation record each, in input order.
    ///
    /// A refused member is answered `Refused` and the next member follows. Any
    /// other failure on the first member is the batch's error; on a later
    /// member it ends the answer there, so the members already committed are
    /// answered and the rest stay queued.
    fn commit_batch(
        &self,
        target: SpaceDerivationTarget,
        settlements: Vec<(MemoryId, DerivationSettlement)>,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
        Box::pin(async move {
            if settlements.is_empty() || settlements.len() > MAX_DERIVATIONS_PER_RECORD {
                return Err(SpaceDerivationPortError::Refused(format!(
                    "a derivation batch holds 1..={MAX_DERIVATIONS_PER_RECORD} memories, not {}",
                    settlements.len()
                )));
            }
            let mut outcomes = Vec::with_capacity(settlements.len());
            for (memory_id, settlement) in settlements {
                let committed = Arc::clone(&self.owner)
                    .commit_derivation(target, memory_id, settlement)
                    .await;
                match committed {
                    Ok(committed) => outcomes.push(DerivationMemberOutcome::Committed(committed)),
                    Err(SpaceDerivationPortError::Refused(reason)) => {
                        outcomes.push(DerivationMemberOutcome::Refused(reason));
                    }
                    Err(error) if outcomes.is_empty() => return Err(error),
                    Err(error) => {
                        tracing::debug!(
                            %error,
                            answered = outcomes.len(),
                            space = %target.space().0,
                            "derivation batch ended early; its remaining members stay queued",
                        );
                        break;
                    }
                }
            }
            Ok(outcomes)
        })
    }
}
