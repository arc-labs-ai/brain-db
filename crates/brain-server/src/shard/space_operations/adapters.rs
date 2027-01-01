//! The extractor's port onto a shard's space owner.

use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, SpaceId};
use brain_ops::embedding::embed_batch_reactor_safe;
use brain_ops::handlers::embed_credential::{embedder_for, EmbedUse};
use brain_ops::OpsContext;
use brain_workers::workers::{
    CommitFuture, CommitGate, DerivationMemberOutcome, PortFuture, QuestionEmbeddings,
    SpaceDerivationInput, SpaceDerivationMember, SpaceDerivationPort, SpaceDerivationPortError,
    SpaceDerivationTarget,
};

use super::SpaceOperations;

/// The extractor's port onto this shard's space owner.
pub struct SpaceDerivationAdapter {
    owner: Arc<SpaceOperations>,
    question_embedder: Option<Rc<OpsContext>>,
}

impl SpaceDerivationAdapter {
    pub fn new(owner: Arc<SpaceOperations>) -> Self {
        Self {
            owner,
            question_embedder: None,
        }
    }

    /// Embeds each batch's answered and contrast questions with the space's
    /// read embedder before the batch commits, so recall can match a cue
    /// against the answered ones and judge relevance against both.
    pub fn with_question_embedder(mut self, ops: Rc<OpsContext>) -> Self {
        self.question_embedder = Some(ops);
        self
    }
}

/// One embedding call per batch for every member's answered and contrast
/// questions. A failed call leaves the questions without vectors: the answered
/// ones stay lexically searchable.
async fn embed_questions(
    ops: &OpsContext,
    owner: &SpaceOperations,
    target: SpaceDerivationTarget,
    members: &mut [SpaceDerivationMember],
) {
    let texts: Vec<String> = members
        .iter()
        .flat_map(|member| {
            member
                .questions()
                .iter()
                .map(|question| question.text().to_owned())
                .chain(
                    member
                        .contrast_questions()
                        .iter()
                        .map(|text| text.to_string()),
                )
        })
        .collect();
    if texts.is_empty() {
        return;
    }
    let count = texts.len();
    let embedded = async {
        let namespace = owner
            .namespace_name(target.namespace())
            .map_err(|error| error.to_string())?;
        let embedder = embedder_for(ops, &namespace, target.space().into(), EmbedUse::Read)
            .await
            .map_err(|error| error.to_string())?;
        let model = embedder.fingerprint();
        embed_batch_reactor_safe(&embedder, texts)
            .await
            .map(|vectors| (model, vectors))
            .map_err(|error| error.to_string())
    }
    .await;
    let (model, vectors) = match embedded {
        Ok((model, vectors)) if vectors.len() == count => (model, vectors),
        Ok((_, vectors)) => {
            tracing::warn!(
                questions = count,
                vectors = vectors.len(),
                "question embedding returned the wrong number of vectors"
            );
            return;
        }
        Err(error) => {
            tracing::warn!(questions = count, %error, "question embedding failed");
            return;
        }
    };
    let mut vectors = vectors.into_iter();
    for member in members {
        let answered: Vec<_> = vectors.by_ref().take(member.questions().len()).collect();
        let contrast: Vec<_> = vectors
            .by_ref()
            .take(member.contrast_questions().len())
            .collect();
        if answered.is_empty() && contrast.is_empty() {
            continue;
        }
        if let Err(error) =
            member.embed_questions(QuestionEmbeddings::new(model, answered, contrast))
        {
            tracing::warn!(%error, "question embeddings refused");
        }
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
    /// A batch refused before staging took its members hands them back.
    fn commit_batch(
        &self,
        target: SpaceDerivationTarget,
        mut members: Vec<SpaceDerivationMember>,
        gate: CommitGate,
    ) -> CommitFuture<'_> {
        Box::pin(async move {
            if let Some(ops) = &self.question_embedder {
                embed_questions(ops, &self.owner, target, &mut members).await;
            }
            Arc::clone(&self.owner)
                .commit_derivations(target, members, gate)
                .await
        })
    }

    fn commit_stale(
        &self,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
        Box::pin(Arc::clone(&self.owner).commit_stale_derivations(target, ids))
    }
}
