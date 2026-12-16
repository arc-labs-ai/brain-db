//! The extractor's port onto a shard's space owner.

use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, SpaceId, VECTOR_DIM};
use brain_index::hype_hnsw::HypeHnswIndex;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::memory_artifacts::{
    ArtifactQuestion, ArtifactSection, ArtifactSectionData,
};
use brain_metadata::tables::memory_payload::ArtifactReader;
use brain_metadata::{MetadataDb, RowScope, SubjectDataKeys};
use brain_ops::handlers::{HypeCleanup, HypeWorkerError};
use brain_ops::OpError;
use brain_storage::wal::payload::QuestionPublicationSettlementOutcome;
use brain_workers::workers::extractor::{QuestionPublicationSettled, QuestionVectorPublisher};
use brain_workers::workers::{
    DerivationMemberOutcome, PortFuture, SpaceDerivationInput, SpaceDerivationMember,
    SpaceDerivationPort, SpaceDerivationPortError, SpaceDerivationTarget,
};
use parking_lot::RwLock;
use redb::ReadableTable;

use super::derivation::QuestionPublicationWrite;
use super::errors::{port_error, port_unavailable};
use super::registry::JobClass;
use super::{SlotKey, SpaceOperations};

/// The extractor's port onto this shard's space owner.
pub struct SpaceDerivationAdapter {
    owner: Arc<SpaceOperations>,
}

impl SpaceDerivationAdapter {
    pub fn new(owner: Arc<SpaceOperations>) -> Self {
        Self { owner }
    }

    pub fn question_publisher(
        &self,
        cleanup: Arc<HypeCleanup>,
        index: Arc<RwLock<HypeHnswIndex>>,
    ) -> impl QuestionVectorPublisher {
        SpaceQuestionPublisher {
            owner: Arc::clone(&self.owner),
            cleanup,
            index,
        }
    }

    /// Read the target's pending revisions in cursor order, capped by the metadata page limit.
    pub async fn pending_question_publications(
        &self,
        target: SpaceDerivationTarget,
        after: Option<(MemoryId, u64)>,
        limit: NonZeroUsize,
    ) -> Result<Vec<(MemoryId, u64)>, SpaceDerivationPortError> {
        self.publication_snapshot(target, move |txn| {
            MetadataDb::pending_question_publications(txn, after, limit.get())
                .map_err(port_unavailable)
        })
        .await
    }

    fn publication_snapshot<T: Send + 'static>(
        &self,
        target: SpaceDerivationTarget,
        read_publication: impl FnOnce(&redb::ReadTransaction) -> Result<T, SpaceDerivationPortError>
            + Send
            + 'static,
    ) -> PortFuture<'_, T> {
        Box::pin(async move {
            let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
            let (_, read) = match self
                .owner
                .registry
                .acquire_read(key, self.owner.wait_until(None), None)
                .await
            {
                Ok(read) => read,
                Err(error) => return Err(self.owner.port_refusal(target, error).await),
            };
            let span = tracing::Span::current();
            glommio::executor()
                .spawn_blocking(move || {
                    span.in_scope(|| {
                        read.records()
                            .with_scoped_snapshot(port_unavailable, |txn, _| read_publication(txn))
                    })
                })
                .await
        })
    }

    async fn submit_question_publication(
        &self,
        target: SpaceDerivationTarget,
        write: QuestionPublicationWrite,
    ) -> Result<(), OpError> {
        let key = SlotKey::new(target.namespace(), target.space())?;
        self.owner
            .submit(key, write, JobClass::Background, None)
            .await
    }

    #[cfg(test)]
    pub async fn settle_question_publication(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        revision: u64,
        outcome: QuestionPublicationSettlementOutcome,
    ) -> Result<(), SpaceDerivationPortError> {
        let write = QuestionPublicationWrite::new(memory, revision, outcome).map_err(port_error)?;
        match self.submit_question_publication(target, write).await {
            Ok(()) => Ok(()),
            Err(error) => Err(self.owner.port_refusal(target, error).await),
        }
    }
}

struct SpaceQuestionPublisher {
    owner: Arc<SpaceOperations>,
    cleanup: Arc<HypeCleanup>,
    index: Arc<RwLock<HypeHnswIndex>>,
}

impl QuestionVectorPublisher for SpaceQuestionPublisher {
    fn publish_question_vectors(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        revision: u64,
        vectors: Vec<(u8, [f32; VECTOR_DIM])>,
    ) -> Pin<Box<dyn Future<Output = Result<bool, HypeWorkerError>> + '_>> {
        Box::pin(async move {
            let key = SlotKey::new(target.namespace(), target.space()).map_err(question_storage)?;
            let (_, read) = self
                .owner
                .registry
                .acquire_read(key, self.owner.wait_until(None), None)
                .await
                .map_err(question_storage)?;
            let stores = self.owner.stores.clone();
            self.cleanup
                .publish_questions(
                    move || stores.get(target.namespace()).map_err(question_storage),
                    move || {
                        read.records()
                            .with_scoped_snapshot(question_storage, |txn, scope| {
                                current_questions(txn, scope, Some(read.keys()), memory, revision)
                            })
                    },
                    Arc::clone(&self.index),
                    memory,
                    revision,
                    vectors,
                )
                .await
        })
    }
}

fn question_storage(error: impl std::fmt::Display) -> HypeWorkerError {
    HypeWorkerError::Storage(error.to_string())
}

fn current_questions(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    keys: Option<&dyn SubjectDataKeys>,
    memory: MemoryId,
    revision: u64,
) -> Result<bool, HypeWorkerError> {
    let memories = txn.open_table(MEMORIES_TABLE).map_err(question_storage)?;
    let Some(row) = memories
        .get(memory.to_be_bytes())
        .map_err(question_storage)?
    else {
        return Ok(false);
    };
    let row = row.value();
    if !row.is_active()
        || row.namespace_id != scope.namespace_id
        || row.space_id_bytes != scope.space_id_bytes
    {
        return Ok(false);
    }
    let artifacts = ArtifactReader::open(txn, keys, scope).map_err(question_storage)?;
    Ok(artifacts
        .questions_revision(memory)
        .map_err(question_storage)?
        == Some(revision))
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

    fn pending_question_publications(
        &self,
        target: SpaceDerivationTarget,
        after: Option<(MemoryId, u64)>,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<(MemoryId, u64)>> {
        Box::pin(SpaceDerivationAdapter::pending_question_publications(
            self, target, after, limit,
        ))
    }

    fn settle_question_publication(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        revision: u64,
        outcome: QuestionPublicationSettlementOutcome,
    ) -> PortFuture<'_, QuestionPublicationSettled> {
        Box::pin(async move {
            let write =
                QuestionPublicationWrite::new(memory, revision, outcome).map_err(port_error)?;
            match self.submit_question_publication(target, write).await {
                Ok(()) => Ok(QuestionPublicationSettled::Settled),
                Err(error) => {
                    if matches!(error, OpError::InvalidRequest(_))
                        && !self
                            .publication_snapshot(target, move |txn| {
                                MetadataDb::question_publication_pending(txn, memory, revision)
                                    .map_err(port_unavailable)
                            })
                            .await?
                    {
                        return Ok(QuestionPublicationSettled::Stale);
                    }
                    Err(self.owner.port_refusal(target, error).await)
                }
            }
        })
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

    fn committed_questions(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
    ) -> PortFuture<'_, Option<(u64, Vec<ArtifactQuestion>)>> {
        Box::pin(async move {
            let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
            let (_, read) = match self
                .owner
                .registry
                .acquire_read(key, self.owner.wait_until(None), None)
                .await
            {
                Ok(read) => read,
                Err(error) => return Err(self.owner.port_refusal(target, error).await),
            };
            let span = tracing::Span::current();
            glommio::executor()
                .spawn_blocking(move || {
                    span.in_scope(|| {
                        let records = read.records();
                        if !records
                            .memory_get(memory)
                            .map_err(port_unavailable)?
                            .is_some_and(|row| row.is_active())
                        {
                            return Ok(None);
                        }
                        records.with_scoped_snapshot(port_unavailable, |txn, scope| {
                            let reader = ArtifactReader::open(txn, Some(read.keys()), scope)
                                .map_err(port_unavailable)?;
                            let Some(revision) = reader
                                .questions_revision(memory)
                                .map_err(port_unavailable)?
                            else {
                                return Ok(None);
                            };
                            let page = reader
                                .section(memory, ArtifactSection::Questions, u8::MAX as usize + 1)
                                .map_err(port_unavailable)?;
                            match page {
                                Some(page) => match page.data {
                                    ArtifactSectionData::Questions(questions) => {
                                        Ok(Some((revision, questions)))
                                    }
                                    _ => Err(SpaceDerivationPortError::Unavailable(
                                        "unexpected artifact section in Questions read".into(),
                                    )),
                                },
                                None => Err(SpaceDerivationPortError::Unavailable(
                                    "committed Questions revision has no section".into(),
                                )),
                            }
                        })
                    })
                })
                .await
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{MemoryKind, SessionId, TrustTier};
    use brain_index::hype_hnsw::{hype_default_params, HypeQuestionId};
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::tables::memory_payload::{put_artifact_questions, MemoryKeying};
    use brain_planner::executor::context::{FixtureKeySources, NamespaceStores};
    use brain_storage::wal::Lsn;
    use brain_storage::ShardPaths;

    #[test]
    fn memories_hype_index_live_refresh() {
        let (dir, _, caller) = super::super::published_encode_fixture();
        let root = dir.path().join("0");
        let shared = Arc::new(MetadataDb::open(ShardPaths::at(&root).metadata_db()).unwrap());
        let namespace = {
            let write = shared.write_txn().unwrap();
            let namespace =
                brain_metadata::namespace::namespace_intern_or_get(&write, &caller.namespace, 1)
                    .unwrap();
            write.commit().unwrap();
            namespace
        };
        let stores =
            NamespaceStores::new(shared, root).with_key_sources(Arc::new(FixtureKeySources));
        let store = stores.get(namespace).unwrap();
        let target = SpaceDerivationTarget::new(namespace, caller.space_id);
        let now = 1_700_000_000_000_000_000;
        let session = SessionId(1);
        let memory = MemoryId::pack(namespace.raw(), 1, 1);
        let write = store.write_txn().unwrap();
        for slot in 1..=10 {
            let id = MemoryId::pack(namespace.raw(), slot, 1);
            let row = MemoryMetadata::new_active(
                id,
                namespace,
                target.space(),
                session,
                id.slot(),
                id.version(),
                None,
                TrustTier::Asserted,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                now,
            );
            write
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(id.to_be_bytes(), row)
                .unwrap();
        }
        write.commit().unwrap();

        let index = Arc::new(RwLock::new(
            HypeHnswIndex::new(hype_default_params()).unwrap(),
        ));
        let cleanup = HypeCleanup::new();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let mut cue = [0.0; VECTOR_DIM];
        cue[0] = 1.0;
        let mut old_vector = [0.0; VECTOR_DIM];
        old_vector[1] = 1.0;
        let seed_questions = |revision, questions| {
            let write = store.write_txn().unwrap();
            let keying = {
                let table = write.open_table(MEMORIES_TABLE).unwrap();
                let row = table.get(memory.to_be_bytes()).unwrap().unwrap().value();
                MemoryKeying::of_row(RowScope::new(namespace, target.space()), &row).unwrap()
            };
            put_artifact_questions(
                &write,
                store.subject_keys(),
                &keying,
                Lsn(revision),
                questions,
            )
            .unwrap();
            write.commit().unwrap();
        };
        // Exact-space extraction publishes assertion sets, which carry no
        // questions; a committed question revision is seeded directly.
        let commit_revision = |revision: u64, questions| {
            seed_questions(revision, questions);
            let write = store.write_txn().unwrap();
            write
                .open_table(redb::TableDefinition::<[u8; 16], (u64, Option<u8>)>::new(
                    "__question_publication_revisions",
                ))
                .unwrap()
                .insert(memory.to_be_bytes(), (revision, None))
                .unwrap();
            write
                .open_table(redb::TableDefinition::<([u8; 16], u64), ()>::new(
                    "__pending_question_publications",
                ))
                .unwrap()
                .insert((memory.to_be_bytes(), revision), ())
                .unwrap();
            write.commit().unwrap();
        };
        let question = |text: &str| ArtifactQuestion {
            ordinal: 0,
            source: brain_metadata::tables::memory_artifacts::ArtifactQuestionSource::Hyde,
            text: text.into(),
            answer: None,
        };
        let publish = |revision, vectors| {
            let durable = Arc::clone(&store);
            let records = Arc::clone(&store);
            let scope = RowScope::new(namespace, target.space());
            runtime.block_on(cleanup.publish_questions(
                move || Ok(durable),
                move || {
                    let txn = records.read_txn().map_err(question_storage)?;
                    current_questions(&txn, scope, records.subject_keys(), memory, revision)
                },
                Arc::clone(&index),
                memory,
                revision,
                vectors,
            ))
        };
        let assert_visible = |revision| {
            let index = index.read();
            assert_eq!(index.live_keys().len(), 1);
            let hits = index
                .search(&cue, 2, |id| (id == memory).then_some(revision))
                .unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].0, HypeQuestionId::new(memory, revision, 0));
        };

        seed_questions(9, vec![question("What was the original question?")]);
        assert!(publish(9, vec![(0, old_vector)]).unwrap());
        assert_visible(9);

        commit_revision(10, vec![question("What is the current question?")]);
        {
            let recall_read = index.read();
            let failure = publish(10, vec![(0, cue)]).unwrap_err();
            assert!(matches!(failure, HypeWorkerError::RefreshPending(_)));
            assert_eq!(recall_read.live_keys().len(), 1);
        }
        assert_visible(9);
        let aids = store.aids().unwrap().read_txn().unwrap();
        assert!(brain_metadata::hype_has_vectors(&aids, memory, 10).unwrap());
        assert!(!brain_metadata::hype_has_vectors(&aids, memory, 9).unwrap());
        let records = store.read_txn().unwrap();
        assert!(MetadataDb::question_publication_pending(&records, memory, 10).unwrap());
        drop((aids, records));

        assert!(publish(10, vec![(0, cue)]).unwrap());
        assert_visible(10);
        assert!(!publish(9, vec![(0, old_vector)]).unwrap());
        assert_visible(10);
        let aids = store.aids().unwrap().read_txn().unwrap();
        assert!(brain_metadata::hype_has_vectors(&aids, memory, 10).unwrap());
        assert!(!brain_metadata::hype_has_vectors(&aids, memory, 9).unwrap());
        drop(aids);

        let settlement = store.write_txn().unwrap();
        assert_eq!(
            MetadataDb::settle_question_publication(&settlement, memory, 10, None).unwrap(),
            brain_metadata::QuestionPublicationOutcome::Settled,
        );
        settlement.commit().unwrap();

        seed_questions(11, Vec::new());
        assert!(publish(11, Vec::new()).unwrap());
        assert!(index.read().live_keys().is_empty());
        let aids = store.aids().unwrap().read_txn().unwrap();
        assert!(!brain_metadata::hype_has_vectors(&aids, memory, 10).unwrap());
    }

    #[test]
    fn memories_question_index_wiring() {
        use crate::shard::{spawn_shard, tests::stub_dispatcher, ShardError, ShardSpawnConfig};
        use brain_metadata::aids::tables::{
            HYPE_QUESTION_KEY_BYTES, HYPE_QUESTION_VECTORS_TABLE, HYPE_VECTOR_BYTES,
        };
        use brain_metadata::HypeOpError;

        let (dir, keys, caller) = super::super::published_encode_fixture();
        let shard_id = 0;
        let root = dir.path().join(shard_id.to_string());
        let malformed_key = [0; HYPE_QUESTION_KEY_BYTES - 1];
        {
            let shared = Arc::new(MetadataDb::open(ShardPaths::at(&root).metadata_db()).unwrap());
            let write = shared.write_txn().unwrap();
            let namespace =
                brain_metadata::namespace::namespace_intern_or_get(&write, &caller.namespace, 1)
                    .unwrap();
            write.commit().unwrap();
            let stores =
                NamespaceStores::new(shared, root).with_key_sources(Arc::new(FixtureKeySources));
            let store = stores.get(namespace).unwrap();
            let write = store.aids().unwrap().write_txn().unwrap();
            write
                .inner()
                .open_table(HYPE_QUESTION_VECTORS_TABLE)
                .unwrap()
                .insert(malformed_key.as_slice(), &[0; HYPE_VECTOR_BYTES])
                .unwrap();
            write.commit().unwrap();
        }

        let mut config = ShardSpawnConfig::new(dir.path(), stub_dispatcher())
            .with_fixture_key_sources()
            .with_generation_custody(Some(keys));
        config.rerank.enabled = false;
        let error = match spawn_shard(shard_id, config) {
            Err(error) => error,
            Ok((handle, joiner)) => {
                drop(handle);
                joiner.join().unwrap();
                panic!("shard boot accepted a malformed HyPE question vector key");
            }
        };
        assert!(
            matches!(
                &error,
                ShardError::QuestionIndexRecovery { shard_id: failed_shard, source }
                    if *failed_shard == shard_id
                        && matches!(source.downcast_ref::<HypeOpError>(),
                            Some(HypeOpError::CorruptKey { len, .. }) if *len == malformed_key.len())
            ),
            "unexpected startup error: {error}"
        );
        assert!(error.to_string().contains(&format!("shard {shard_id}")));
    }
}
