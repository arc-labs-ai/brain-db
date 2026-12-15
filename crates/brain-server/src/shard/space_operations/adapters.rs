//! The extractor's port onto a shard's space owner.

use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, SpaceId};
use brain_workers::workers::{
    DerivationMemberOutcome, PortFuture, SpaceDerivationInput, SpaceDerivationMember,
    SpaceDerivationPort, SpaceDerivationPortError, SpaceDerivationTarget,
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
    fn collect_post_timings(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        source_revision: u64,
        cycle: &brain_core::derivation_timing::Cycle,
    ) {
        if let Ok(key) = super::SlotKey::new(target.namespace(), target.space()) {
            self.owner
                .derivation_timing
                .post_stages((key, memory, source_revision), cycle);
        }
    }

    fn observe_pipeline(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        source_revision: u64,
        attempt: &brain_core::derivation_timing::Attempt,
        usage: [u64; 4],
    ) {
        if let Ok(key) = super::SlotKey::new(target.namespace(), target.space()) {
            self.owner
                .derivation_timing
                .pipeline((key, memory, source_revision), attempt, usage);
        }
    }

    fn observe_stage(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        source_revision: u64,
        stage: brain_core::derivation_timing::Stage,
        sample: brain_core::derivation_timing::Sample,
    ) {
        if let Ok(key) = super::SlotKey::new(target.namespace(), target.space()) {
            self.owner
                .derivation_timing
                .save((key, memory, source_revision), stage, sample);
        }
    }

    fn pending_spaces<'a>(
        &'a self,
        limit: NonZeroUsize,
        cursor: &'a mut Option<(NamespaceId, Option<SpaceId>)>,
    ) -> PortFuture<'a, Vec<SpaceDerivationTarget>> {
        Box::pin(Arc::clone(&self.owner).derivation_targets(limit, cursor))
    }

    /// Reads queued memories and admits at most one rebuild page on a drained queue.
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
        Box::pin(Arc::clone(&self.owner).derivation_inputs(target, limit))
    }

    fn load_tracked(
        &self,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
        if ids.len() > SpaceDerivationInput::MAX_TRACKED_IDS {
            return Box::pin(async {
                Err(SpaceDerivationPortError::Refused(format!(
                    "a tracked derivation read holds at most {} memory IDs",
                    SpaceDerivationInput::MAX_TRACKED_IDS
                )))
            });
        }
        Box::pin(Arc::clone(&self.owner).derivation_tracked_inputs(target, ids))
    }

    /// Commits the members as one derivation record of the target's
    /// generation, a background write of the space, answered in input order.
    fn commit_batch(
        &self,
        target: SpaceDerivationTarget,
        members: Vec<SpaceDerivationMember>,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
        Box::pin(Arc::clone(&self.owner).commit_derivations(target, members))
    }

    fn commit_stale(
        &self,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
        Box::pin(Arc::clone(&self.owner).commit_stale_derivations(target, ids))
    }
}
