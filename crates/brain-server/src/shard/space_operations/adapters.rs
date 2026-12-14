//! The extractor's port onto a shard's space owner.

use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, SpaceId};
use brain_metadata::{extraction_queue_len, preview_schema_page, ExtractionQueueError};
use brain_workers::workers::{
    DerivationMemberOutcome, PortFuture, SpaceDerivationInput, SpaceDerivationMember,
    SpaceDerivationPort, SpaceDerivationPortError, SpaceDerivationTarget,
};

use super::admin::SchemaPageWrite;
use super::errors::{port_error, unavailable, use_refusal};
use super::registry::{JobClass, SlotKey};
use super::SpaceOperations;

/// The extractor's port onto this shard's space owner.
pub struct SpaceDerivationAdapter {
    owner: Arc<SpaceOperations>,
}

impl SpaceDerivationAdapter {
    pub fn new(owner: Arc<SpaceOperations>) -> Self {
        Self { owner }
    }

    async fn stage_schema_page(
        &self,
        target: SpaceDerivationTarget,
    ) -> Result<(), SpaceDerivationPortError> {
        let Some(admission) = &self.owner.schema_admission else {
            return Ok(());
        };
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let deadline = self.owner.wait_until(None);
        let read = match self.owner.registry.acquire_read(key, deadline, None).await {
            Ok((_published, read)) => read,
            Err(error) => return Err(self.owner.port_refusal(target, error).await),
        };
        let worker_admits = brain_core::bounds::active().inflight_memories;
        let (page, reservation) = admission
            .prepare(deadline, move |limits, _, _| {
                let records = read.records();
                let identity = records.identity();
                records.with_scoped_snapshot(use_refusal, |txn, scope| {
                    // Fresh derivations can use the queue before a rebuild admits a page.
                    match extraction_queue_len(txn) {
                        Ok(0)
                        | Err(ExtractionQueueError::Table(redb::TableError::TableDoesNotExist(
                            _,
                        ))) => {}
                        Ok(_) => return Ok(None),
                        Err(error) => return Err(unavailable(error)),
                    }
                    let Some(limit) = limits.page_rows(
                        worker_admits,
                        limits.snapshot().max_preparation_bytes,
                        worker_admits,
                    ) else {
                        return Ok(None);
                    };
                    preview_schema_page(txn, scope, identity, limit).map_err(unavailable)
                })
            })
            .await
            .map_err(port_error)?;
        let Some(page) = page else {
            return Ok(());
        };
        let write = SchemaPageWrite::new(page, deadline, reservation);
        self.owner
            .submit(key, write, JobClass::Background, Some(deadline))
            .await
            .map_err(port_error)
    }
}

impl SpaceDerivationPort for SpaceDerivationAdapter {
    fn pending_spaces<'a>(
        &'a self,
        limit: NonZeroUsize,
        cursor: &'a mut Option<(NamespaceId, Option<SpaceId>)>,
    ) -> PortFuture<'a, Vec<SpaceDerivationTarget>> {
        Box::pin(async move {
            let targets = Arc::clone(&self.owner)
                .derivation_targets(limit, cursor)
                .await?;
            if let Some((namespace, Some(space))) = *cursor {
                let target = SpaceDerivationTarget::new(namespace, space);
                if targets.contains(&target) {
                    match self.stage_schema_page(target).await {
                        Ok(())
                        | Err(SpaceDerivationPortError::QueueFull { .. })
                        | Err(SpaceDerivationPortError::SpaceGone) => {}
                        Err(error) => return Err(error),
                    }
                }
            }
            Ok(targets)
        })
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
