//! The read side of a space's derived indexes: which spaces hold queued
//! link, entity-vector or consolidation work, the queued work of one space,
//! link plans over its warm memory index, the similarity neighbourhood its
//! consolidation plans read, and entity resolution by vector over its warm
//! entity index.
//!
//! Every call names one (namespace, space) and reads only that space's
//! published generation; commits go through the space's write lane.

use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::nodes::CreatedAt;
use brain_core::{MemoryId, VECTOR_DIM};
use brain_metadata::{
    consolidation_queue, entity_embed_queue, entity_vector_rows, link_queue, EmbedCandidate,
    EmbedRequest, EntityVectorEntry, EntityVectorSettlement, SpaceLinkPolicy, SpaceWork,
    MAX_LINK_SOURCES,
};
use brain_ops::handlers::entity::{EntityVectorResolve, ENTITY_RESOLVE_VECTOR_HITS};
use brain_ops::{OpError, RequestCaller};
use brain_planner::executor::{
    propose_space_links, with_vector_snapshot, EntityHits, SpaceLinkPlan, SpaceVectorsError,
};
use brain_protocol::EntityResolveResponse;
use brain_storage::SpaceIdentity;
use brain_workers::workers::space_consolidation::{
    ConsolidationGraph, ConsolidationReader, MAX_CONSOLIDATION_LOAD,
};
use brain_workers::workers::space_entity_index::{
    EntityEmbedCandidate, EntityEmbedLoad, EntityVector,
};
use brain_workers::workers::{SpaceDerivationPortError, SpaceDerivationTarget};
use brain_workers::SpaceLinkProposal;

use super::derivation::HintClear;
use super::errors::{port_error, port_unavailable, unavailable};
use super::registry::{JobClass, SlotKey};
use super::{now_unix_nanos, SpaceOperations};

/// Queue reads one entity load makes at most when every entity it reads has
/// no readable name; each settles the unnamed entities it read.
const UNNAMED_SETTLE_ROUNDS: usize = 8;

/// The sources a consolidation summarises: each source's text, in order, and
/// the latest said-at any of them states, which the consolidated memory
/// inherits.
pub struct ConsolidationSourceTexts {
    pub texts: Vec<String>,
    pub said_at: Option<CreatedAt>,
}

impl SpaceOperations {
    /// The spaces whose `kind` hint is set, resident spaces first.
    pub async fn hinted_targets(
        self: Arc<Self>,
        kind: SpaceWork,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationTarget>, SpaceDerivationPortError> {
        if !self.hints.list(kind).loaded() {
            let operations = Arc::clone(&self);
            glommio::executor()
                .spawn_blocking(move || operations.hints.load(&operations.stores, kind))
                .await
                .map_err(port_error)?;
        }
        let marked = self.hints.list(kind);
        let (resident, cold): (Vec<SlotKey>, Vec<SlotKey>) = marked
            .spaces()
            .iter()
            .partition(|key| self.registry.resident(**key).is_some());
        Ok(resident
            .into_iter()
            .chain(cold)
            .take(limit.get())
            .map(|key| SpaceDerivationTarget::new(key.namespace(), key.space()))
            .collect())
    }

    /// The spaces with memories awaiting links, resident spaces first.
    pub async fn link_targets(
        self: Arc<Self>,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationTarget>, SpaceDerivationPortError> {
        self.hinted_targets(SpaceWork::Links, limit).await
    }

    /// The spaces with entities awaiting a vector, resident spaces first.
    pub async fn entity_vector_targets(
        self: Arc<Self>,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationTarget>, SpaceDerivationPortError> {
        self.hinted_targets(SpaceWork::EntityVectors, limit).await
    }

    /// The spaces with memories queued for consolidation, resident spaces
    /// first.
    pub async fn consolidation_targets(
        self: Arc<Self>,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationTarget>, SpaceDerivationPortError> {
        self.hinted_targets(SpaceWork::Consolidation, limit).await
    }

    /// At most `limit` (and at most [`MAX_CONSOLIDATION_LOAD`]) memories
    /// queued for consolidation in the target's published generation, in
    /// memory-id order, with their similarity neighbourhood, all read from
    /// one snapshot without the space's write lane.
    pub async fn consolidation_graph(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> Result<ConsolidationGraph, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let (published, read) = match self
            .registry
            .acquire_read(key, JobClass::Background, self.wait_until(None), None)
            .await
        {
            Ok(admitted) => admitted,
            Err(error) => return Err(self.port_refusal(target, error).await),
        };
        let identity = published.identity();
        let limit = limit.get().min(MAX_CONSOLIDATION_LOAD);
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    read.records()
                        .with_scoped_snapshot(port_unavailable, |txn, scope| {
                            let loaded = consolidation_queue(txn, limit)
                                .map_err(port_unavailable)?
                                .into_iter()
                                .map(|(memory, _)| memory)
                                .collect();
                            let reader =
                                ConsolidationReader::open(txn, scope).map_err(port_unavailable)?;
                            ConsolidationGraph::read(identity, loaded, |memory| {
                                reader.facts(memory)
                            })
                            .map_err(port_unavailable)
                        })
                })
            })
            .await
    }

    /// The namespace's name and the plaintext of each of `sources`, in
    /// order, with the latest said-at among them, read from one published
    /// generation of the target without its write lane. The texts are `None`
    /// when a source is no longer an active memory with text.
    pub async fn consolidation_texts(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        sources: Vec<MemoryId>,
    ) -> Result<(String, Option<ConsolidationSourceTexts>), SpaceDerivationPortError> {
        let read = self.target_read(target).await?;
        let operations = Arc::clone(&self);
        glommio::executor()
            .spawn_blocking(move || {
                let namespace = operations
                    .namespace_name(target.namespace())
                    .map_err(port_error)?;
                let mut texts = Vec::with_capacity(sources.len());
                let mut said_at: Option<CreatedAt> = None;
                for source in sources {
                    let content = read
                        .records()
                        .memory_content_get(source, read.keys())
                        .map_err(port_unavailable)?;
                    let Some((row, Some(text), _)) = content else {
                        return Ok((namespace, None));
                    };
                    let stated = row
                        .open_source_context(Some(read.keys()), &text)
                        .map_err(port_unavailable)?
                        .and_then(|context| context.created_at().cloned());
                    if let Some(stated) = stated {
                        if said_at
                            .as_ref()
                            .is_none_or(|latest| stated.timeline_nanos() > latest.timeline_nanos())
                        {
                            said_at = Some(stated);
                        }
                    }
                    texts.push(text);
                }
                Ok((namespace, Some(ConsolidationSourceTexts { texts, said_at })))
            })
            .await
    }

    /// Clear the target's `Consolidation` hint when its queue, read on its
    /// write lane, is still empty. Answers whether it was cleared.
    pub async fn clear_consolidation_hint(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
    ) -> Result<bool, SpaceDerivationPortError> {
        self.clear_target_hint(target, SpaceWork::Consolidation)
            .await
    }

    /// At most `limit` (and at most [`MAX_LINK_SOURCES`]) memories of the
    /// target's published generation awaiting links, in memory-id order.
    pub async fn link_sources(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> Result<Vec<MemoryId>, SpaceDerivationPortError> {
        let read = self.target_read(target).await?;
        let limit = limit.get().min(MAX_LINK_SOURCES);
        glommio::executor()
            .spawn_blocking(move || {
                read.records()
                    .with_scoped_snapshot(port_unavailable, |txn, _| {
                        link_queue(txn, limit).map_err(port_unavailable)
                    })
            })
            .await
    }

    /// Plan the links of `sources` against one snapshot of the target's
    /// published generation and its warm memory index, without its write
    /// lane. While the index warms, one warming step runs and nothing is
    /// planned.
    pub async fn propose_links(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        sources: Vec<MemoryId>,
        policy: SpaceLinkPolicy,
    ) -> Result<SpaceLinkProposal, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let (published, read) = match self
            .registry
            .acquire_read(key, JobClass::Background, self.wait_until(None), None)
            .await
        {
            Ok(admitted) => admitted,
            Err(error) => return Err(self.port_refusal(target, error).await),
        };
        let derived_at = now_unix_nanos().map_err(port_error)?;
        let batch = link_batch_id(published.identity(), derived_at, &sources);
        let span = tracing::Span::current();
        let plan = glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    propose_space_links(
                        read.records(),
                        read.keys(),
                        published.vectors(),
                        &policy,
                        &sources,
                        batch,
                        derived_at,
                    )
                    .map_err(port_unavailable)
                })
            })
            .await?;
        Ok(match plan {
            SpaceLinkPlan::Warming { rows } => SpaceLinkProposal::Warming { rows },
            SpaceLinkPlan::Planned(planned) => SpaceLinkProposal::Planned(planned),
        })
    }

    /// Clear the target's `Links` hint when its link queue, read on its
    /// write lane, is still empty. Answers whether it was cleared.
    pub async fn clear_link_hint(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
    ) -> Result<bool, SpaceDerivationPortError> {
        self.clear_target_hint(target, SpaceWork::Links).await
    }

    /// At most `limit` (and at most [`MAX_ENTITY_VECTORS_PER_RECORD`])
    /// entities of the target's published generation awaiting a vector, each
    /// with its canonical spelling and the subject its vector is sealed
    /// under.
    ///
    /// Queued entities with no readable name settle with no vector on the
    /// target's write lane before the answer. An empty answer means the
    /// queue was read empty, and the target's `EntityVectors` hint is then
    /// cleared on its write lane unless an entity was queued since; or that
    /// [`UNNAMED_SETTLE_ROUNDS`] reads each found only unnamed entities, and
    /// the hint stays for the next load.
    ///
    /// [`MAX_ENTITY_VECTORS_PER_RECORD`]: brain_metadata::MAX_ENTITY_VECTORS_PER_RECORD
    pub async fn entity_embed_load(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> Result<EntityEmbedLoad, SpaceDerivationPortError> {
        let limit = limit
            .get()
            .min(brain_metadata::MAX_ENTITY_VECTORS_PER_RECORD);
        for _ in 0..UNNAMED_SETTLE_ROUNDS {
            let read = self.target_read(target).await?;
            let operations = Arc::clone(&self);
            let (namespace_name, queued) = glommio::executor()
                .spawn_blocking(move || {
                    let queued =
                        read.records()
                            .with_scoped_snapshot(port_unavailable, |txn, _| {
                                entity_embed_queue(txn, read.keys(), limit)
                                    .map_err(port_unavailable)
                            })?;
                    let name = operations
                        .namespace_name(target.namespace())
                        .map_err(port_error)?;
                    Ok::<_, SpaceDerivationPortError>((Arc::<str>::from(name), queued))
                })
                .await?;
            if queued.is_empty() {
                self.clear_target_hint(target, SpaceWork::EntityVectors)
                    .await?;
                return Ok(EntityEmbedLoad::new(namespace_name, Vec::new()));
            }
            let (candidates, unnamed) = split_queued(queued)?;
            if !unnamed.is_empty() {
                Arc::clone(&self)
                    .commit_entity_vectors(target, unnamed)
                    .await?;
            }
            if !candidates.is_empty() {
                return Ok(EntityEmbedLoad::new(namespace_name, candidates));
            }
        }
        Ok(EntityEmbedLoad::new(Arc::from(""), Vec::new()))
    }

    /// Seal and commit 1..=[`MAX_ENTITY_VECTORS_PER_RECORD`] vectors of
    /// distinct entities, all made by embedding model `model_fp`, as one
    /// record on the target's write lane, and answer how many were stored.
    ///
    /// Each vector is stored only while its entity is still queued, live and
    /// spelled as the vector's spelling, with that spelling still coming from
    /// the mention of the subject it is sealed under; any other entity is
    /// left queued or settled without a vector.
    ///
    /// [`MAX_ENTITY_VECTORS_PER_RECORD`]: brain_metadata::MAX_ENTITY_VECTORS_PER_RECORD
    pub async fn store_entity_vectors(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        vectors: Vec<EntityVector>,
    ) -> Result<usize, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let published = match self.published(key, JobClass::Background, None).await {
            Ok(published) => published,
            Err(error) => return Err(self.port_refusal(target, error).await),
        };
        let keys = Arc::clone(published.keys());
        drop(published);
        let entries = glommio::executor()
            .spawn_blocking(move || {
                vectors
                    .iter()
                    .map(|vector| vector_entry(&keys, model_fp, vector))
                    .collect::<Result<Vec<_>, _>>()
            })
            .await?;
        let applied = self.commit_entity_vectors(target, entries).await?;
        Ok(applied
            .settlements()
            .iter()
            .filter(|(_, settlement)| *settlement == EntityVectorSettlement::Stored)
            .count())
    }

    /// Whether the caller's space holds any stored entity vector.
    pub async fn holds_entity_vectors(
        self: Arc<Self>,
        caller: RequestCaller,
    ) -> Result<bool, OpError> {
        let key = self.slot_key(&caller).await?;
        let published = self.published(key, JobClass::Foreground, None).await?;
        glommio::executor()
            .spawn_blocking(move || {
                let read = published.read()?;
                let frames = read.records().frame_paths().map_err(unavailable)?;
                read.records()
                    .with_scoped_snapshot(unavailable, |txn, scope| {
                        entity_vector_rows(txn, &frames, scope, read.keys(), None, 1)
                            .map(|page| !page.rows.is_empty() || page.resume_after.is_some())
                            .map_err(unavailable)
                    })
            })
            .await
    }

    /// The embedding tier of a type-hinted ENTITY_RESOLVE in the caller's
    /// space: the [`ENTITY_RESOLVE_VECTOR_HITS`] entity vectors of model
    /// `model_fp` nearest to `query`, from the space's warm entity index,
    /// decided by `resolve` against the same snapshot the index was read
    /// from. An index still warming after its call's steps, or holding more
    /// vectors than it admits, answers NotFound.
    pub async fn resolve_entity_by_vector(
        self: Arc<Self>,
        caller: RequestCaller,
        resolve: EntityVectorResolve,
        model_fp: [u8; 16],
        query: Box<[f32; VECTOR_DIM]>,
    ) -> Result<EntityResolveResponse, OpError> {
        let key = self.slot_key(&caller).await?;
        let (published, read) = self
            .registry
            .acquire_read(key, JobClass::Foreground, self.wait_until(None), None)
            .await?;
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    let vectors = published.vectors();
                    with_vector_snapshot(read.records(), read.keys(), |snapshot| {
                        let hits = match vectors.entity_hits(
                            snapshot,
                            model_fp,
                            &query,
                            ENTITY_RESOLVE_VECTOR_HITS,
                        )? {
                            EntityHits::Hits(hits) => hits,
                            EntityHits::Warming => {
                                tracing::debug!(
                                    index = "warming",
                                    "entity vector index cannot answer; resolved NotFound"
                                );
                                Vec::new()
                            }
                            EntityHits::OverCapacity => {
                                tracing::debug!(
                                    index = "over_capacity",
                                    "entity vector index cannot answer; resolved NotFound"
                                );
                                Vec::new()
                            }
                        };
                        resolve
                            .resolve_in(snapshot.txn(), snapshot.scope(), read.keys(), &hits)
                            .map_err(VectorReadError::Op)
                    })
                    .map_err(VectorReadError::into_op_error)
                })
            })
            .await
    }

    /// An admitted reader of the target's published generation. A target
    /// that no longer exists answers `SpaceGone` and loses its hints.
    async fn target_read(
        self: &Arc<Self>,
        target: SpaceDerivationTarget,
    ) -> Result<super::registry::SlotRead, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        match self
            .registry
            .acquire_read(key, JobClass::Background, self.wait_until(None), None)
            .await
        {
            Ok((_, read)) => Ok(read),
            Err(error) => Err(self.port_refusal(target, error).await),
        }
    }

    /// Clear the target's `kind` hint on its write lane when that work's
    /// queue is still empty there.
    async fn clear_target_hint(
        self: &Arc<Self>,
        target: SpaceDerivationTarget,
        kind: SpaceWork,
    ) -> Result<bool, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        match self
            .submit(key, HintClear::of(kind), JobClass::Background, None)
            .await
        {
            Ok(cleared) => Ok(cleared),
            Err(error) => Err(self.port_refusal(target, error).await),
        }
    }
}

/// The named entities of one queue read, to embed, and the entries settling
/// its entities with no readable name.
fn split_queued(
    queued: Vec<EmbedCandidate>,
) -> Result<(Vec<EntityEmbedCandidate>, Vec<EntityVectorEntry>), SpaceDerivationPortError> {
    let mut candidates = Vec::with_capacity(queued.len());
    let mut unnamed = Vec::new();
    for candidate in queued {
        match candidate {
            EmbedCandidate::Embed(request) => candidates.push(EntityEmbedCandidate::new(
                request.entity(),
                request.spelling().to_owned(),
                request.sealed_under(),
            )),
            EmbedCandidate::Unnamed(entity) => unnamed.push(
                EntityVectorEntry::unnamed(entity)
                    .map_err(|invalid| SpaceDerivationPortError::Refused(invalid.to_string()))?,
            ),
        }
    }
    Ok((candidates, unnamed))
}

/// The record entry of one embedded entity: its vector under the tag of the
/// spelling it embeds.
fn vector_entry(
    keys: &brain_metadata::GenerationReadKeys,
    model_fp: [u8; 16],
    vector: &EntityVector,
) -> Result<EntityVectorEntry, SpaceDerivationPortError> {
    let request = EmbedRequest::new(
        keys,
        vector.entity(),
        vector.spelling().to_owned(),
        vector.sealed_under(),
    )
    .map_err(port_unavailable)?;
    request
        .into_entry(model_fp, vector.vector())
        .map_err(|invalid| SpaceDerivationPortError::Refused(invalid.to_string()))
}

/// The batch id of one link plan: the generation, the planning instant and
/// the sources, in order.
fn link_batch_id(identity: SpaceIdentity, derived_at: u64, sources: &[MemoryId]) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"space-link-batch");
    hasher.update(identity.namespace().as_bytes());
    hasher.update(identity.space().0.as_bytes());
    hasher.update(identity.generation().as_bytes());
    hasher.update(&derived_at.to_be_bytes());
    for source in sources {
        hasher.update(&source.to_be_bytes());
    }
    let mut id = [0; 16];
    id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    id
}

/// A failure of one vector-tier read: the snapshot or warm index, or the
/// resolve deciding over it.
enum VectorReadError {
    Vectors(SpaceVectorsError),
    Op(OpError),
}

impl From<SpaceVectorsError> for VectorReadError {
    fn from(error: SpaceVectorsError) -> Self {
        Self::Vectors(error)
    }
}

impl VectorReadError {
    fn into_op_error(self) -> OpError {
        match self {
            Self::Vectors(error) => unavailable(error),
            Self::Op(error) => error,
        }
    }
}
