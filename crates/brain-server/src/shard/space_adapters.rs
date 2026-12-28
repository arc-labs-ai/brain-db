//! The space link worker's and the entity-vector phase's ports onto the
//! shard's space operations, and the embedding tier of a space
//! ENTITY_RESOLVE.
//!
//! Every call names one (namespace, space) and reaches only that space's
//! slot: its published read for planning and lookups, its write lane for
//! commits.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use brain_core::{MemoryId, StatementId};
use brain_metadata::{SpaceLinkApplied, SpaceLinkPolicy};
use brain_ops::{NativeSpaceRead, OpError, OpsContext, RequestCaller};
use brain_planner::executor::PlannedSpaceLinks;
use brain_protocol::envelope::response::ResponseBody;
use brain_workers::workers::space_entity_index::{
    EntityEmbedLoad, EntityVector, SpaceEntityIndexPort,
};
use brain_workers::workers::space_link::LinkCommit;
use brain_workers::workers::space_memory_vectors::{
    EmbeddedMemory, MemoryEmbedLoad, SpaceMemoryVectorPort,
};
use brain_workers::workers::space_statement_vectors::{
    EmbeddedStatement, SpaceStatementVectorPort, StatementEmbedLoad,
};
use brain_workers::workers::{PortFuture, SpaceDerivationPortError, SpaceDerivationTarget};
use brain_workers::{SpaceLinkPort, SpaceLinkProposal};

use super::space_operations::SpaceOperations;

/// The link worker's port onto this shard's spaces, planning every space's
/// links under the one policy the server's configuration resolved.
pub struct SpaceLinkAdapter {
    owner: Arc<SpaceOperations>,
    policy: SpaceLinkPolicy,
}

impl SpaceLinkAdapter {
    pub fn new(owner: Arc<SpaceOperations>, policy: SpaceLinkPolicy) -> Self {
        Self { owner, policy }
    }
}

impl SpaceLinkPort for SpaceLinkAdapter {
    /// The spaces whose `Links` hint is set, resident spaces first.
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
        Box::pin(Arc::clone(&self.owner).link_targets(limit))
    }

    /// At most `limit` queued memories of the target's published generation,
    /// oldest first.
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<MemoryId>> {
        Box::pin(Arc::clone(&self.owner).link_sources(target, limit))
    }

    /// Plans the sources' links against the target's published generation
    /// without its write lane.
    fn propose<'a>(
        &'a self,
        target: SpaceDerivationTarget,
        sources: &'a [MemoryId],
    ) -> PortFuture<'a, SpaceLinkProposal> {
        Box::pin(Arc::clone(&self.owner).propose_links(target, sources.to_vec(), self.policy))
    }

    /// Commits a current proposal and answers the settled sources in record order.
    /// A stale proposal receives a retry.
    fn commit(
        &self,
        target: SpaceDerivationTarget,
        planned: PlannedSpaceLinks,
    ) -> PortFuture<'_, LinkCommit<Vec<MemoryId>>> {
        Box::pin(async move {
            let sources: Vec<MemoryId> = planned
                .batch()
                .sources()
                .iter()
                .map(|source| source.source())
                .collect();
            match Arc::clone(&self.owner)
                .commit_link_proposal(target, planned)
                .await?
            {
                LinkCommit::Committed(applied) => {
                    settled_in_record_order(&sources, &applied).map(LinkCommit::Committed)
                }
                LinkCommit::Retry => Ok(LinkCommit::Retry),
            }
        })
    }

    /// Clears the target's `Links` hint when its queue is still empty.
    fn clear_pending(&self, target: SpaceDerivationTarget) -> PortFuture<'_, bool> {
        Box::pin(Arc::clone(&self.owner).clear_link_hint(target))
    }
}

/// The settled sources of a committed batch, in record order. An answer of
/// other sources, or in another order, settled memories the worker did not
/// commit; it is refused.
fn settled_in_record_order(
    sources: &[MemoryId],
    applied: &SpaceLinkApplied,
) -> Result<Vec<MemoryId>, SpaceDerivationPortError> {
    let settlements = applied.settlements();
    let in_order = settlements.len() == sources.len()
        && settlements
            .iter()
            .zip(sources)
            .all(|(settlement, source)| settlement.source() == *source);
    if !in_order {
        return Err(SpaceDerivationPortError::Unavailable(format!(
            "a link commit of {} sources answered {} settlements out of record order",
            sources.len(),
            settlements.len()
        )));
    }
    Ok(settlements
        .iter()
        .map(|settlement| settlement.source())
        .collect())
}

/// The entity-vector phase's port onto this shard's spaces.
pub struct SpaceEntityIndexAdapter {
    owner: Arc<SpaceOperations>,
}

impl SpaceEntityIndexAdapter {
    pub fn new(owner: Arc<SpaceOperations>) -> Self {
        Self { owner }
    }
}

impl SpaceEntityIndexPort for SpaceEntityIndexAdapter {
    /// The spaces whose `EntityVectors` hint is set, resident spaces first.
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
        Box::pin(Arc::clone(&self.owner).entity_vector_targets(limit))
    }

    /// At most `limit` queued entities of the target's published generation
    /// with their rendered names.
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, EntityEmbedLoad> {
        Box::pin(Arc::clone(&self.owner).entity_embed_load(target, limit))
    }

    /// Seals and commits the vectors of one embedding model as one record on
    /// the target's write lane, and answers how many it stored.
    fn commit(
        &self,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        vectors: Vec<EntityVector>,
    ) -> PortFuture<'_, usize> {
        Box::pin(Arc::clone(&self.owner).store_entity_vectors(target, model_fp, vectors))
    }
}

/// The statement-vector worker's port onto this shard's spaces.
pub struct SpaceStatementVectorAdapter {
    owner: Arc<SpaceOperations>,
}

impl SpaceStatementVectorAdapter {
    /// Connects the statement-vector worker to the shard's space operations.
    pub fn new(owner: Arc<SpaceOperations>) -> Self {
        Self { owner }
    }
}

impl SpaceStatementVectorPort for SpaceStatementVectorAdapter {
    /// Lists up to `limit` spaces with pending statement vector work.
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
        Box::pin(Arc::clone(&self.owner).statement_vector_targets(limit))
    }

    /// Returns token-fenced claims for the target from its space owner.
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, StatementEmbedLoad> {
        Box::pin(Arc::clone(&self.owner).statement_embed_load(target, limit))
    }

    /// Applies the claimed tokens through their space owner and returns the number stored.
    fn commit(
        &self,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        vectors: Vec<EmbeddedStatement>,
        withdrawn: Vec<(StatementId, u64)>,
    ) -> PortFuture<'_, usize> {
        Box::pin(
            Arc::clone(&self.owner).store_statement_vectors(target, model_fp, vectors, withdrawn),
        )
    }

    /// Stores the class vectors through their space owner and returns the number stored.
    fn commit_classes(
        &self,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        classes: Vec<brain_metadata::EmbeddedClassVector>,
    ) -> PortFuture<'_, usize> {
        Box::pin(Arc::clone(&self.owner).store_class_vectors(target, model_fp, classes))
    }

    /// Lists up to `limit` spaces that need their resident statement vectors warmed.
    fn warm_requests(&self, limit: NonZeroUsize) -> Vec<SpaceDerivationTarget> {
        self.owner
            .statement_warm_requests(limit)
            .into_iter()
            .map(|key| SpaceDerivationTarget::new(key.namespace(), key.space()))
            .collect()
    }

    /// Warms the target's resident statement vectors.
    fn warm(&self, target: SpaceDerivationTarget) -> PortFuture<'_, ()> {
        Box::pin(Arc::clone(&self.owner).warm_statement_vectors(target))
    }
}

/// The memory embedding task's port onto this shard's spaces.
pub struct SpaceMemoryVectorAdapter {
    owner: Arc<SpaceOperations>,
}

impl SpaceMemoryVectorAdapter {
    /// Connects the memory embedding task to the shard's space operations.
    pub fn new(owner: Arc<SpaceOperations>) -> Self {
        Self { owner }
    }
}

impl SpaceMemoryVectorPort for SpaceMemoryVectorAdapter {
    /// Lists up to `limit` spaces with memories awaiting their embedding.
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
        Box::pin(Arc::clone(&self.owner).memory_vector_targets(limit))
    }

    /// At most `limit` queued memories of the target with their texts.
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
        deadline: Instant,
    ) -> PortFuture<'_, MemoryEmbedLoad> {
        Box::pin(Arc::clone(&self.owner).memory_embed_load(target, limit, deadline))
    }

    /// Commits the vectors and withdrawals as one record; answers how many
    /// vectors were stored.
    fn commit(
        &self,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        vectors: Vec<EmbeddedMemory>,
        withdrawn: Vec<MemoryId>,
        deadline: Instant,
    ) -> PortFuture<'_, usize> {
        Box::pin(
            Arc::clone(&self.owner)
                .store_memory_vectors(target, model_fp, vectors, withdrawn, deadline),
        )
    }
}

/// Serves a read of the caller's exact generation.
///
/// A type-hinted ENTITY_RESOLVE that the lexical tiers answer NotFound
/// continues with the embedding tier: when the space holds entity vectors,
/// the candidate and its context are embedded on the caller's embedding
/// credential, outside any space lock, and decided against the space's
/// entity vectors of that embedding's model alone. A space with no entity
/// vectors answers the lexical NotFound without an embedding.
///
/// # Errors
/// As the space's read, an embedding that fails, and the embedding tier's
/// decision.
pub async fn read_space(
    owner: Arc<SpaceOperations>,
    ops: &OpsContext,
    caller: RequestCaller,
    read: NativeSpaceRead,
) -> Result<ResponseBody, OpError> {
    let vector_tier = read.vector_resolve();
    let lexical = Arc::clone(&owner).read_space(caller.clone(), read).await?;
    let Some(vector_tier) = vector_tier else {
        return Ok(lexical);
    };
    let ResponseBody::EntityResolve(answer) = &lexical else {
        return Ok(lexical);
    };
    if !vector_tier.runs_after(answer)
        || !Arc::clone(&owner)
            .holds_entity_vectors(caller.clone())
            .await?
    {
        return Ok(lexical);
    }
    let embedder = brain_ops::handlers::embed_credential::embedder_for(
        ops,
        &caller.namespace,
        caller.space_id.into(),
        brain_ops::handlers::embed_credential::EmbedUse::Write,
    )
    .await?;
    let query = brain_ops::embedding::embed_reactor_safe(&embedder, &vector_tier.embed_text())
        .await
        .map_err(|error| OpError::Internal(format!("resolver embed: {error}")))?;
    owner
        .resolve_entity_by_vector(caller, vector_tier, embedder.fingerprint(), Box::new(query))
        .await
        .map(ResponseBody::EntityResolve)
}

#[cfg(test)]
mod tests {
    use brain_core::{NamespaceId, SpaceId};
    use brain_metadata::{
        apply_space_link_in_txn, link_queue_enqueue, MetadataDb, SourceLinks, SpaceLinkBatch,
    };
    use brain_storage::wal::Lsn;
    use brain_storage::{NamespaceUuid, SpaceIdentity};

    use super::*;

    const NAMESPACE: NamespaceId = NamespaceId(7);

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(NAMESPACE.raw(), slot, 1)
    }

    /// Applies a batch of queued `sources` that are not active memories to an
    /// empty generation: each settles stale, in record order.
    fn applied(sources: &[MemoryId]) -> SpaceLinkApplied {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let wtxn = db.write_txn().unwrap();
        for source in sources {
            link_queue_enqueue(&wtxn, *source, 1).unwrap();
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([0x17; 16]),
        )
        .unwrap();
        let batch = SpaceLinkBatch::new(
            identity,
            NAMESPACE,
            [9; 16],
            1,
            sources
                .iter()
                .map(|source| SourceLinks::empty(*source).unwrap())
                .collect(),
        )
        .unwrap();
        apply_space_link_in_txn(&wtxn, &batch, Lsn(1), db.history_retention()).unwrap()
    }

    #[test]
    fn link_commit_settles_each_source_in_record_order() {
        let sources = [memory(1), memory(2), memory(3)];
        let settled = settled_in_record_order(&sources, &applied(&sources)).unwrap();
        assert_eq!(settled, sources);
    }

    #[test]
    fn link_commit_refuses_settlements_of_other_sources_or_order() {
        let sources = [memory(1), memory(2)];
        let applied = applied(&sources);
        for expected in [
            vec![memory(2), memory(1)],
            vec![memory(1)],
            vec![memory(1), memory(2), memory(3)],
        ] {
            assert!(matches!(
                settled_in_record_order(&expected, &applied),
                Err(SpaceDerivationPortError::Unavailable(_))
            ));
        }
    }
}
