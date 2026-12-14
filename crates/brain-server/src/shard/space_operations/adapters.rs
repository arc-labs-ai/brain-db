//! The extractor's port onto a shard's space owner.

use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, SpaceId, SubjectId};
use brain_metadata::entity::FuzzyVerdict;
use brain_metadata::{DerivationSettlement, QualifiedName};
use brain_workers::workers::{
    DerivationMemberOutcome, PortFuture, SpaceDerivationInput, SpaceDerivationPort,
    SpaceDerivationPortError, SpaceDerivationTarget, SpaceVocabulary,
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
    fn pending_spaces<'a>(
        &'a self,
        limit: NonZeroUsize,
        cursor: &'a mut Option<(NamespaceId, Option<SpaceId>)>,
    ) -> PortFuture<'a, Vec<SpaceDerivationTarget>> {
        Box::pin(Arc::clone(&self.owner).derivation_targets(limit, cursor))
    }

    /// Reads the target's queued memories from its generation; a drained
    /// queue clears the target's hint through a write of the space.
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

    /// Reads the target's labels, kinds and schema from its published
    /// generation, off its write lane.
    fn vocabulary(&self, target: SpaceDerivationTarget) -> PortFuture<'_, SpaceVocabulary> {
        Box::pin(Arc::clone(&self.owner).derivation_vocabulary(target))
    }

    /// Searches the target's published generation for duplicates of the
    /// lookups, off its write lane.
    fn candidates(
        &self,
        target: SpaceDerivationTarget,
        subject: SubjectId,
        lookups: Vec<(QualifiedName, String)>,
    ) -> PortFuture<'_, Vec<FuzzyVerdict>> {
        Box::pin(Arc::clone(&self.owner).derivation_candidates(target, subject, lookups))
    }

    /// Commits the members as one derivation record of the target's
    /// generation, a background write of the space, answered in input order.
    fn commit_batch(
        &self,
        target: SpaceDerivationTarget,
        settlements: Vec<(
            MemoryId,
            DerivationSettlement,
            brain_metadata::ExtractionAttempt,
        )>,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
        Box::pin(Arc::clone(&self.owner).commit_derivations(target, settlements))
    }

    fn commit_stale(
        &self,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
        Box::pin(Arc::clone(&self.owner).commit_stale_derivations(target, ids))
    }
}
