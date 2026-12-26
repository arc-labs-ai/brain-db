//! The derived-index writes of a space: a planned link batch, which writes
//! similarity and temporal edges, and a batch of entity vectors. Each is
//! background work of the space's lane and commits as one WAL record.

use std::sync::Arc;
use std::time::Instant;

use brain_core::{EntityId, RequestId};
use brain_metadata::{
    check_space_entity_vectors, check_space_link, commit_space_entity_vectors, commit_space_link,
    EntityVectorEntry, EntityVectorSettlement, SealedSpaceEntityVectors, SpaceEntityVectors,
    SpaceEntityVectorsApplied, SpaceEntityVectorsCorruption, SpaceEntityVectorsError,
    SpaceEntityVectorsOutcome, SpaceLinkApplied, SpaceLinkBatch, SpaceLinkCorruption,
    SpaceLinkError, SpaceLinkOutcome,
};
use brain_ops::writer::WalSinkError;
use brain_ops::OpError;
use brain_planner::executor::{PlannedSpaceLinks, WarmVector};
use brain_storage::layout::SpacePaths;
use brain_storage::wal::payload::{SpaceEntityVectorsPayload, SpaceLinkPayload};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use brain_workers::workers::space_link::LinkCommit;
use brain_workers::workers::{SpaceDerivationPortError, SpaceDerivationTarget};

use super::errors::{port_error, unavailable};
use super::registry::{JobClass, SlotKey};
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError};
use super::{now_unix_nanos, SpaceOperations};

/// A link batch planned against a published read of its generation.
pub struct LinkWrite {
    planned: PlannedSpaceLinks,
}

/// A checked link batch waiting for its WAL record's disposition.
pub struct PendingLinks {
    batch: SpaceLinkBatch,
}

/// 1..=[`brain_metadata::MAX_ENTITY_VECTORS_PER_RECORD`] queued entities'
/// vectors, each built from the queue entry it embeds.
pub struct EntityVectorsWrite {
    entries: Vec<EntityVectorEntry>,
}

/// A sealed entity-vector record waiting for its WAL record's disposition,
/// with the generation's frame directory it seals vectors into.
pub struct PendingEntityVectors {
    record: SealedSpaceEntityVectors,
    frames: SpacePaths,
}

impl SpaceOperations {
    /// Commit a proposal whose memory revision is current on the write lane.
    /// A stale revision asks for a fresh proposal before any WAL record is staged.
    pub async fn commit_link_proposal(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        planned: PlannedSpaceLinks,
    ) -> Result<LinkCommit<SpaceLinkApplied>, SpaceDerivationPortError> {
        self.submit_link_proposal(target, planned, None).await
    }

    /// [`Self::commit_link_proposal`] waiting for the lane's background seat
    /// until `deadline` at most, or the service deadline when it is `None`.
    async fn submit_link_proposal(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        planned: PlannedSpaceLinks,
        deadline: Option<Instant>,
    ) -> Result<LinkCommit<SpaceLinkApplied>, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        self.submit(key, LinkWrite { planned }, JobClass::Background, deadline)
            .await
            .map_err(port_error)
    }

    /// Submit a synthetic batch from an owner fixture through the guarded lane.
    #[cfg(test)]
    pub async fn commit_links(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        batch: SpaceLinkBatch,
    ) -> Result<SpaceLinkApplied, SpaceDerivationPortError> {
        self.commit_links_by(target, batch, None).await
    }

    /// [`Self::commit_links`] by a caller that waits for the lane's
    /// background seat until `deadline` at most.
    #[cfg(test)]
    pub async fn commit_links_by(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        batch: SpaceLinkBatch,
        deadline: Option<Instant>,
    ) -> Result<SpaceLinkApplied, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let published = self
            .published(key, JobClass::Background, None)
            .await
            .map_err(port_error)?;
        let revision = published
            .vectors()
            .memory_revision()
            .expect("fixture transition");
        let planned = PlannedSpaceLinks::new(batch, revision);
        drop(published);
        match self.submit_link_proposal(target, planned, deadline).await? {
            LinkCommit::Committed(applied) => Ok(applied),
            LinkCommit::Retry => panic!("synthetic batch invalidated in fixture"),
        }
    }

    /// Commit queued entities' vectors to the target's generation as one WAL
    /// record, a background write of the space.
    ///
    /// Each vector is sealed under the key of the mention whose spelling it
    /// embeds; the record carries only ciphertext. Apply stores a vector only
    /// while its entity is still queued, live and spelled as embedded, and
    /// answers each entry's settlement in input order. A sealing key that
    /// was destroyed refuses the batch.
    pub async fn commit_entity_vectors(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        entries: Vec<EntityVectorEntry>,
    ) -> Result<SpaceEntityVectorsApplied, SpaceDerivationPortError> {
        self.submit_entity_vectors(target, entries, None).await
    }

    /// [`Self::commit_entity_vectors`] by a caller that waits for the lane's
    /// background seat until `deadline` at most.
    #[cfg(test)]
    pub async fn commit_entity_vectors_by(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        entries: Vec<EntityVectorEntry>,
        deadline: Option<Instant>,
    ) -> Result<SpaceEntityVectorsApplied, SpaceDerivationPortError> {
        self.submit_entity_vectors(target, entries, deadline).await
    }

    /// [`Self::commit_entity_vectors`] waiting for the lane's background seat
    /// until `deadline` at most, or the service deadline when it is `None`.
    async fn submit_entity_vectors(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        entries: Vec<EntityVectorEntry>,
        deadline: Option<Instant>,
    ) -> Result<SpaceEntityVectorsApplied, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        self.submit(
            key,
            EntityVectorsWrite { entries },
            JobClass::Background,
            deadline,
        )
        .await
        .map_err(port_error)
    }
}

impl LinkWrite {
    /// Check the batch against the generation in a transaction that is
    /// rolled back, and yield its WAL record. A batch already applied is
    /// answered without one. A batch that can queue memories for
    /// consolidation marks the space's `Consolidation` hint first.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<LinkCommit<SpaceLinkApplied>, PendingLinks> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<LinkCommit<SpaceLinkApplied>, PendingLinks>, StageError> {
        let (batch, revision) = self.planned.into_parts();
        if batch.identity() != ctx.identity() || batch.namespace() != ctx.namespace() {
            return Err(OpError::InvalidRequest(
                "a link batch names another generation than its space's".into(),
            )
            .into());
        }
        if !ctx.vectors().memory_revision_is_current(&revision) {
            return Ok(Stage::Answer(Ok(LinkCommit::Retry)));
        }
        let checked = ctx.records().check_usage(unavailable, |txn| {
            check_space_link(txn, &batch).map_err(link_error)
        })?;
        if matches!(checked.outcome(), SpaceLinkOutcome::ExactRepeat(_)) {
            return Ok(Stage::Answer(Ok(LinkCommit::Committed(checked))));
        }
        let payload = SpaceLinkPayload::new(
            batch.identity(),
            batch.namespace(),
            batch.batch(),
            batch.derived_at_unix_nanos(),
            batch.encode_body(),
        )
        .map_err(|error| OpError::InvalidRequest(format!("link record: {error}")))?;
        if batch.queues_consolidation() {
            ctx.mark_consolidation()?;
        }
        Ok(Stage::Append {
            record: payload.wal_record(),
            pending: PendingLinks { batch },
        })
    }
}

impl PendingLinks {
    /// Apply the batch at its synced LSN. An unresolved append or a failed
    /// apply faults the space. Edge lifecycle transitions commit with the
    /// edge rows and source queue settlement.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<LinkCommit<SpaceLinkApplied>, OpError>) {
        let request_id = batch_request_id(self.batch.batch());
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space link", request_id, error),
        };
        let retention = ctx.stores().shared().history_retention();
        let committed = ctx
            .records()
            .commit_usage(ctx.placement(), unavailable, |txn| {
                commit_space_link(txn, &self.batch, lsn, retention).map_err(link_error)
            });
        match committed {
            Ok(applied) => (
                Effect::Applied {
                    lsn,
                    lexical: Vec::new(),
                },
                Ok(LinkCommit::Committed(applied)),
            ),
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space link needs replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

impl EntityVectorsWrite {
    /// Seal the entries under their keys as one record of the generation,
    /// check it in a transaction that is rolled back, and yield its WAL
    /// record.
    pub fn stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Stage<SpaceEntityVectorsApplied, PendingEntityVectors> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &LaneCtx<'_>,
    ) -> Result<Stage<SpaceEntityVectorsApplied, PendingEntityVectors>, StageError> {
        let identity = ctx.identity();
        let derived_at = now_unix_nanos()?;
        let batch = entity_batch_id(identity, derived_at, &self.entries);
        let record =
            SpaceEntityVectors::new(identity, ctx.namespace(), batch, derived_at, self.entries)
                .map_err(|invalid| OpError::InvalidRequest(invalid.to_string()))?;
        let keys = ctx.keys();
        let sealed = record.seal(keys).map_err(entity_vectors_error)?;
        let checked = ctx.records().check_usage(unavailable, |txn| {
            check_space_entity_vectors(txn, &sealed, keys).map_err(entity_vectors_error)
        })?;
        if matches!(checked.outcome(), SpaceEntityVectorsOutcome::ExactRepeat(_)) {
            return Ok(Stage::Answer(Ok(checked)));
        }
        let payload = SpaceEntityVectorsPayload::new(
            identity,
            ctx.namespace(),
            batch,
            derived_at,
            sealed.body().to_vec(),
        )
        .map_err(|error| OpError::InvalidRequest(format!("entity vector record: {error}")))?;
        Ok(Stage::Append {
            record: payload.wal_record(),
            pending: PendingEntityVectors {
                record: sealed,
                frames: ctx.frame_paths()?,
            },
        })
    }
}

impl PendingEntityVectors {
    /// Seal the record's vectors into the generation's frames and apply it at
    /// its synced LSN, then admit every stored vector to the generation's
    /// warm entity index. An unresolved append or a failed apply faults the
    /// space.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<SpaceEntityVectorsApplied, OpError>) {
        let request_id = batch_request_id(self.record.record().batch());
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space entity vectors", request_id, error),
        };
        let committed = ctx
            .records()
            .commit_usage(ctx.placement(), unavailable, |txn| {
                commit_space_entity_vectors(txn, &self.record, ctx.keys(), &self.frames, lsn)
                    .map_err(entity_vectors_error)
            });
        match committed {
            Ok(applied) => {
                admit_stored(ctx, self.record.record(), &applied);
                (
                    Effect::Applied {
                        lsn,
                        lexical: Vec::new(),
                    },
                    Ok(applied),
                )
            }
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space entity vectors need replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

/// Admit the vectors `applied` stored to the generation's warm entity index,
/// each filed under the subject that seals it and the model that made it.
fn admit_stored(
    ctx: &LaneCtx<'_>,
    record: &SpaceEntityVectors,
    applied: &SpaceEntityVectorsApplied,
) {
    let rows: Vec<WarmVector<EntityId>> = record
        .entries()
        .iter()
        .zip(applied.settlements())
        .filter(|(entry, (entity, settlement))| {
            entry.entity() == *entity && *settlement == EntityVectorSettlement::Stored
        })
        .filter_map(|(entry, _)| {
            Some(WarmVector::new(
                entry.entity(),
                entry.sealed_under(),
                entry.model_fp()?,
                *entry.vector()?,
            ))
        })
        .collect();
    if rows.is_empty() {
        return;
    }
    if let Err(error) = ctx.vectors().admit_entities(ctx.identity(), &rows) {
        tracing::error!(error = %error, "stored entity vectors were not admitted to their generation's warm index");
    }
}

/// The batch id of one entity-vector submission: the generation, the
/// derivation instant and the entities, in input order.
fn entity_batch_id(
    identity: SpaceIdentity,
    derived_at: u64,
    entries: &[EntityVectorEntry],
) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"space-entity-vectors-batch");
    hasher.update(identity.namespace().as_bytes());
    hasher.update(identity.space().0.as_bytes());
    hasher.update(identity.generation().as_bytes());
    hasher.update(&derived_at.to_be_bytes());
    for entry in entries {
        hasher.update(&entry.entity().to_bytes());
    }
    let mut id = [0; 16];
    id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    id
}

/// The request a faulted derived-index write is reported under: its batch id.
fn batch_request_id(batch: [u8; 16]) -> RequestId {
    RequestId(uuid::Uuid::from_bytes(batch))
}

/// A batch the generation refuses as written is the caller's; a reused
/// batch id with other content is a conflict; anything else is storage.
fn link_error(error: SpaceLinkError) -> OpError {
    match error {
        SpaceLinkError::Invalid(invalid) => OpError::InvalidRequest(invalid.to_string()),
        SpaceLinkError::Corruption(SpaceLinkCorruption::ConflictingRepeat) => {
            OpError::Conflict("link batch id was used with different content".into())
        }
        other => unavailable(other),
    }
}

/// A record the generation refuses as written, or one whose sealing key is
/// gone, is the caller's; a reused batch id with other content is a
/// conflict; anything else is storage.
fn entity_vectors_error(error: SpaceEntityVectorsError) -> OpError {
    match error {
        SpaceEntityVectorsError::Invalid(invalid) => OpError::InvalidRequest(invalid.to_string()),
        SpaceEntityVectorsError::Seal(refusal) => {
            OpError::InvalidRequest(format!("entity vector sealing key: {refusal}"))
        }
        SpaceEntityVectorsError::Corruption(SpaceEntityVectorsCorruption::ConflictingRepeat) => {
            OpError::Conflict("entity vector batch id was used with different content".into())
        }
        other => unavailable(other),
    }
}
