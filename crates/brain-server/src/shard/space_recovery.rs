//! Exclusive startup owner for exact-generation WAL replay.

use std::cell::RefCell;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::{NamespaceId, SubjectId};
use brain_crypto::GenerationBindingId;
use brain_metadata::{
    select_active_space, GenerationRootKeys, MetadataDb, PlacementState, PublishedSpaceRecords,
    SpacePlacement,
};
use brain_planner::executor::context::NamespaceStores;
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::{payload::SpaceEncodePayload, record::Lsn};

use super::keys::{KeystoreKeySources, NamespaceGenerationCustody};

/// The startup replay driver is synchronous and visits records in LSN order.
/// Retain one generation engine, closing it before admitting another one.
pub struct SpaceRecovery {
    custody: Arc<KeystoreKeySources>,
    current: RefCell<Option<ReplayGeneration>>,
    cache_bytes: NonZeroUsize,
}

struct ReplayGeneration {
    db: MetadataDb,
    pin: PublishedSpaceRecords,
    custody: NamespaceGenerationCustody,
    placement: SpacePlacement,
    namespace: NamespaceId,
    binding: GenerationBindingId,
}

impl SpaceRecovery {
    pub fn new(custody: Arc<KeystoreKeySources>) -> Self {
        Self {
            custody,
            current: RefCell::new(None),
            cache_bytes: NonZeroUsize::new(brain_metadata::page_cache::metadata_bytes())
                .unwrap_or(NonZeroUsize::MIN),
        }
    }

    pub fn apply(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceEncodePayload,
    ) -> Result<(), MetadataSinkError> {
        let mut current = self.current.borrow_mut();
        if let Some(owner) = current.as_mut() {
            if owner.pin.identity() == record.identity()
                && owner.namespace == record.local_namespace()
            {
                return owner.apply(lsn, record);
            }
        }
        drop(current.take());

        let identity = record.identity();
        let namespace = record.local_namespace();
        if namespace.is_system() {
            return Err(scope("the system namespace cannot own a space ENCODE"));
        }
        let catalog = stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .filter(|paths| paths.uuid() == identity.namespace())
            .ok_or_else(|| scope("WAL namespace differs from the shard catalog address"))?;
        if !std::fs::symlink_metadata(paths.metadata_db())
            .map_err(unavailable)?
            .is_file()
        {
            return Err(scope("namespace control is not an existing file"));
        }
        let control = stores.get(namespace).map_err(unavailable)?;
        let mut custody = self
            .custody
            .open_generation_custody_existing(&paths)
            .map_err(unavailable)?;
        let (keystore, ring) = custody.parts_mut();
        // Selection only reads placement. Its creation admission limit is unused.
        let selected = select_active_space(
            &control,
            catalog,
            namespace,
            identity.space(),
            keystore,
            ring,
            NonZeroU64::MIN,
        )
        .map_err(scope)?;
        if selected.identity() != identity {
            return Err(scope(
                "WAL names a generation other than the active placement",
            ));
        }
        let placement = selected.placement();
        let PlacementState::Active(active) = placement.state() else {
            return Err(scope("WAL space placement is not active"));
        };
        let binding = GenerationBindingId::from_bytes(active.key_binding()).map_err(scope)?;
        let body = record.body_for(identity, namespace).map_err(scope)?;
        let keys = GenerationRootKeys::new(identity, keystore, ring)
            .and_then(|keys| {
                keys.replay_payload_key(binding, body.subject.map(SubjectId::from_bytes))
            })
            .map_err(scope)?;
        let (db, pin) = selected
            .pin()
            .map_err(scope)?
            .open_for_replay(self.cache_bytes)
            .map_err(unavailable)?;
        pin.commit_space_encode_with_keys(&db, namespace, placement, lsn, record, &keys)?;
        *current = Some(ReplayGeneration {
            db,
            pin,
            custody,
            placement,
            namespace,
            binding,
        });
        Ok(())
    }
}

impl ReplayGeneration {
    fn apply(&mut self, lsn: Lsn, record: &SpaceEncodePayload) -> Result<(), MetadataSinkError> {
        let identity = self.pin.identity();
        let body = record.body_for(identity, self.namespace).map_err(scope)?;
        let (keystore, ring) = self.custody.parts_mut();
        let keys = GenerationRootKeys::new(identity, keystore, ring)
            .and_then(|keys| {
                keys.replay_payload_key(self.binding, body.subject.map(SubjectId::from_bytes))
            })
            .map_err(scope)?;
        self.pin.commit_space_encode_with_keys(
            &self.db,
            self.namespace,
            self.placement,
            lsn,
            record,
            &keys,
        )?;
        Ok(())
    }
}

fn scope(error: impl std::fmt::Display) -> MetadataSinkError {
    MetadataSinkError::ScopeMismatch(error.to_string())
}

fn unavailable(error: impl std::fmt::Display) -> MetadataSinkError {
    MetadataSinkError::Transient(error.to_string())
}

#[cfg(test)]
mod tests {
    use brain_core::{MemoryId, MemoryKind, RequestId, Salience, SessionId, SpaceId, TrustTier};
    use brain_crypto::{FileReplica, KeyId, Keystore};
    use brain_metadata::{
        GenerationKeyScope, RowScope, SpacePlacements, SpaceProvisionOutcome,
        SpacePublicationContinuation, StagedSpaceRegistration, TextReader,
    };
    use brain_ops::write::{Phase, SpaceEncodeIntent, Write, WriteId};
    use brain_ops::{DispatchOutcome, OpError, RequestCaller};
    use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
    use brain_protocol::ops::memory::{RecallRequest, RecallScopeWire};
    use brain_protocol::MemoryInspectRequest;
    use brain_storage::recovery::{MetadataSink, RecoveryError};
    use brain_storage::wal::{Wal, WalRecord};
    use brain_storage::{NamespaceCatalog, NamespacePaths, ShardPaths, SpaceIdentity};
    use redb::ReadableTable;

    use super::*;
    use crate::shard::{spawn_shard, DispatchError, ShardError, ShardSpawnConfig};

    const SHARD: [u8; 16] = [1; 16];
    const MODEL: [u8; 16] = [9; 16];
    const LIMIT: NonZeroU64 = NonZeroU64::new(2).unwrap();
    const CACHE: NonZeroUsize = NonZeroUsize::new(4 * 1024 * 1024).unwrap();

    struct Fixture {
        root: tempfile::TempDir,
        layout: ShardPaths,
        catalog: Arc<NamespaceCatalog>,
        paths: NamespacePaths,
        namespace: NamespaceId,
        custody: Arc<KeystoreKeySources>,
    }

    impl Fixture {
        fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            let shard_root = root.path().join("0");
            brain_storage::ensure_dirs(&shard_root).unwrap();
            let layout = ShardPaths::at(&shard_root);
            let config = crate::config::KeystoreConfig {
                dir: Some(root.path().join("deployment-keys")),
                replica_dir: Some(root.path().join("replica")),
                signing_seed: None,
            };
            let custody = Arc::new(super::super::keys::open(&config, root.path(), None).unwrap());
            let shared = Arc::new(MetadataDb::open(layout.metadata_db()).unwrap());
            let write = shared.write_txn().unwrap();
            let namespace =
                brain_metadata::namespace::namespace_intern_or_get(&write, "replay", 1).unwrap();
            write.commit().unwrap();
            let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
            let catalog = stores.catalog().clone();
            let paths = catalog.lookup(namespace).unwrap();
            std::fs::create_dir_all(paths.root()).unwrap();
            let control = MetadataDb::open(paths.metadata_db()).unwrap();
            SpacePlacements::new(control.db(), paths.uuid(), LIMIT)
                .unwrap()
                .initialize()
                .unwrap();
            std::fs::write(layout.shard_uuid(), SHARD).unwrap();
            Self {
                root,
                layout,
                catalog,
                paths,
                namespace,
                custody,
            }
        }

        fn payload(&self, number: u8, text: &str) -> SpaceEncodePayload {
            let space = SpaceId::from([number; 16]);
            let request = RequestId::from([4; 16]);
            let memory = self.memory();
            let mut control = MetadataDb::open(self.paths.metadata_db()).unwrap();
            let mut generation = if self.paths.spaces_keystore().is_file() {
                self.custody.open_generation_custody_existing(&self.paths)
            } else {
                self.custody.initialize_generation_custody(&self.paths)
            }
            .unwrap();
            let (keystore, ring) = generation.parts_mut();
            let mut publication = SpacePublicationContinuation::new(
                &mut control,
                &self.catalog,
                self.namespace,
                keystore,
                ring,
                CACHE,
                LIMIT,
            )
            .unwrap();
            let registration = StagedSpaceRegistration::new(
                self.paths.uuid(),
                space,
                [5; 16],
                10,
                "replay target".into(),
                None,
            )
            .unwrap();
            let SpaceProvisionOutcome::Published(receipt) =
                publication.provision_first(registration).unwrap()
            else {
                panic!("fresh generation should publish");
            };
            let active = publication
                .active_after_publication(receipt)
                .unwrap()
                .placement();
            let identity = active.intent().identity();
            let PlacementState::Active(evidence) = active.state() else {
                panic!("placement should be active");
            };
            let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
            assert!(GenerationRootKeys::new(identity, keystore, ring)
                .unwrap()
                .replay_payload_key(binding, None)
                .is_err());
            drop(control);

            let scope = GenerationKeyScope::new(identity).unwrap();
            let names = scope.names();
            let replica_path = self
                .root
                .path()
                .join("replica")
                .join(self.paths.uuid().to_string())
                .join("spaces");
            let replica = Arc::new(FileReplica::open_existing(&replica_path).unwrap());
            let mut key_store = Keystore::open_existing_generation(
                &self.paths.spaces_keystore(),
                replica,
                self.custody.verifier(),
            )
            .unwrap();
            let key_id = KeyId::space_payload_key(names.namespace(), names.space());
            let material = brain_crypto::generate_data_key().unwrap();
            key_store
                .wrap_data_key(
                    ring,
                    names.namespace(),
                    names.space(),
                    key_id,
                    material.as_slice(),
                )
                .unwrap();
            drop(key_store);
            drop(generation);

            let mut generation = self
                .custody
                .open_generation_custody_existing(&self.paths)
                .unwrap();
            let (keystore, ring) = generation.parts_mut();
            let keys = GenerationRootKeys::new(identity, keystore, ring)
                .unwrap()
                .replay_payload_key(binding, None)
                .unwrap();
            let write = Write::single(
                WriteId::from_request(request, space),
                space,
                Phase::UpsertMemory {
                    id: memory,
                    text: text.into(),
                    vector: Box::new([0.25; brain_core::VECTOR_DIM]),
                    kind: MemoryKind::Episodic,
                    salience: Salience::default(),
                    session_id: SessionId(2),
                    subject: None,
                    tier: TrustTier::Observed,
                    created_at_unix_nanos: 11,
                    occurred_at_unix_nanos: None,
                    arena_slot: memory.slot(),
                    embedding_model_fp: MODEL,
                    content_hash: None,
                    deduplicate: false,
                },
            )
            .with_namespace(self.namespace)
            .with_request_hash([6; 32]);
            let intent = SpaceEncodeIntent::new(identity, &self.catalog, request, write).unwrap();
            brain_ops::writer::wal_map::space_encode_to_wal_payload(&intent, &keys).unwrap()
        }

        fn memory(&self) -> MemoryId {
            MemoryId::pack(self.namespace.raw(), 40, 1)
        }

        fn write_wal(&self, records: Vec<WalRecord>) {
            let wal_root = self.layout.wal_dir();
            glommio::LocalExecutorBuilder::default()
                .spawn(move || async move {
                    let wal = Wal::create(wal_root, SHARD).await.unwrap();
                    for (index, record) in records.into_iter().enumerate() {
                        assert_eq!(wal.append(record).await.unwrap(), Lsn(index as u64 + 1));
                    }
                    wal.shutdown().await.unwrap();
                })
                .unwrap()
                .join()
                .unwrap();
        }

        fn spawn_config(&self, dispatcher: Arc<dyn brain_embed::Dispatcher>) -> ShardSpawnConfig {
            ShardSpawnConfig::new(self.root.path(), dispatcher)
                .with_key_sources(self.custody.clone())
                .with_generation_custody(Some(self.custody.clone()))
        }
    }

    #[test]
    fn exact_space_startup_recovery_commits_then_refuses_a_stale_generation() {
        let fixture = Fixture::new();
        let expected = "durable exact-space replay";
        let payload = fixture.payload(3, expected);
        let identity = payload.identity();
        let request = payload.native_request_id();
        let memory = fixture.memory();
        let stale =
            SpaceIdentity::new(identity.namespace(), identity.space(), SpaceId::new().0).unwrap();
        let stale_record = SpaceEncodePayload::new(
            stale,
            request,
            payload
                .body_for(identity, fixture.namespace)
                .unwrap()
                .clone(),
        )
        .unwrap()
        .wal_record();
        fixture.write_wal(vec![payload.wal_record(), stale_record]);

        for _ in 0..2 {
            match spawn_shard(
                0,
                fixture.spawn_config(crate::shard::tests::stub_dispatcher()),
            ) {
                Err(ShardError::Recovery(RecoveryError::SinkError {
                    lsn: 2,
                    source: MetadataSinkError::ScopeMismatch(_),
                })) => {}
                Err(error) => panic!("unexpected startup refusal: {error}"),
                Ok(_) => panic!("startup accepted a stale generation"),
            }
            let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
            assert_eq!(MetadataSink::durable_lsn(&shared), 0);
        }

        let control = MetadataDb::open(fixture.paths.metadata_db()).unwrap();
        let mut generation = fixture
            .custody
            .open_generation_custody_existing(&fixture.paths)
            .unwrap();
        let (keystore, ring) = generation.parts_mut();
        let selected = select_active_space(
            &control,
            &fixture.catalog,
            fixture.namespace,
            identity.space(),
            keystore,
            ring,
            LIMIT,
        )
        .unwrap();
        let PlacementState::Active(evidence) = selected.placement().state() else {
            panic!("placement should be active");
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
        let keys = GenerationRootKeys::new(identity, keystore, ring)
            .unwrap()
            .replay_payload_key(binding, None)
            .unwrap();
        let (db, pin) = selected.pin().unwrap().open_clean_pinned(CACHE).unwrap();
        let txn = db.read_txn().unwrap();
        let receipt =
            brain_metadata::read_space_encode_receipt(&txn, identity, fixture.namespace, request)
                .unwrap()
                .unwrap();
        assert_eq!(receipt.lsn(), Lsn(1));
        assert_eq!(receipt.memory_id(), memory);
        let memories = txn
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .unwrap();
        let row = memories.get(memory.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.encoded_at_lsn, 1);
        let reader = TextReader::open(
            &txn,
            Some(&keys),
            RowScope::new(fixture.namespace, identity.space()),
        )
        .unwrap();
        assert_eq!(
            reader.get_string_of_row(&row).unwrap().as_deref(),
            Some(expected)
        );
        assert_eq!(
            brain_metadata::memory_frames::read_generation_memory_frame(
                pin.generation(),
                &txn,
                fixture.namespace,
                &row,
                &keys,
            )
            .unwrap(),
            Some([0.25; brain_core::VECTOR_DIM]),
        );
    }

    struct ReadEmbedder;

    impl brain_embed::Dispatcher for ReadEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async { Ok([0.25; brain_core::VECTOR_DIM]) })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.25; brain_core::VECTOR_DIM]; texts.len()]) })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            MODEL
        }
    }

    fn cue(text: &str) -> RecallRequest {
        RecallRequest {
            cue_text: text.into(),
            subject_name: String::new(),
            max_results: 4,
            confidence_threshold: 0.1,
            session_filter: Some(vec![2]),
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kind_filter: None,
            salience_floor: 0.0,
            include_edges: true,
            include_graph: false,
            include_text: true,
            request_id: None,
            txn_id: None,
            trace: false,
            act_as: None,
            scope: RecallScopeWire::Space,
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
        }
    }

    #[tokio::test]
    async fn exact_space_native_read_keeps_equal_ids_isolated_across_siblings() {
        let fixture = Fixture::new();
        let apple = fixture.payload(3, "orchard apple");
        let walnut = fixture.payload(7, "orchard walnut");
        fixture.write_wal(vec![apple.wal_record(), walnut.wal_record()]);
        let (handle, joiner) =
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
        let permission = brain_metadata::api_keys::bits::RECALL;
        let memory_id = fixture.memory().raw();

        let mut reads = tokio::spawn(async move {
            for (number, expected, lsn) in [
                (3, "orchard apple", 1),
                (7, "orchard walnut", 2),
                (3, "orchard apple", 1),
            ] {
                let caller = RequestCaller::from_scope(
                    SpaceId::from([number; 16]),
                    [0; 16],
                    [0; 16],
                    "replay".into(),
                    permission,
                );
                let inspect = handle
                    .dispatch_op(
                        RequestBody::MemoryInspect(MemoryInspectRequest {
                            memory_id,
                            act_as: None,
                        }),
                        caller.clone(),
                        tracing::Span::none(),
                    )
                    .await?;
                let DispatchOutcome::Single(ResponseBody::MemoryInspect(inspect)) = inspect else {
                    panic!("expected inspection response");
                };
                assert_eq!(inspect.text, expected);
                assert_eq!(inspect.artifact.vector, vec![0.25; brain_core::VECTOR_DIM]);
                let mut traced = cue("orchard");
                traced.trace = true;
                let recall = handle
                    .dispatch_op(RequestBody::Recall(traced), caller, tracing::Span::none())
                    .await?;
                let DispatchOutcome::Single(ResponseBody::Recall(recall)) = recall else {
                    panic!("expected recall response");
                };
                assert_eq!(recall.memories.len(), 1);
                let hit = &recall.memories[0];
                assert_eq!(hit.memory_id, memory_id);
                assert_eq!(hit.space_id, [number; 16]);
                assert_eq!(hit.text, expected);
                assert_eq!(hit.lsn, lsn);
                assert_eq!(hit.contributing_retrievers.len(), 2);
                let trace = recall.trace.expect("native trace should be present");
                assert_eq!(trace.assembly.order_into_resolution, [memory_id]);
                assert_eq!(trace.retrievers.len(), 2);
                assert!(trace.retrievers.iter().all(|lane| {
                    lane.candidate_count == 1 && lane.candidates[0].item_id == memory_id
                }));
            }
            let caller = RequestCaller::from_scope(
                SpaceId::from([3; 16]),
                [0; 16],
                [0; 16],
                "replay".into(),
                permission,
            );
            let mut filtered = cue("orchard");
            filtered.session_filter = Some(vec![99]);
            let filtered = handle
                .dispatch_op(RequestBody::Recall(filtered), caller, tracing::Span::none())
                .await?;
            assert!(matches!(
                filtered,
                DispatchOutcome::Single(ResponseBody::Recall(frame)) if frame.memories.is_empty()
            ));
            let denied = RequestCaller::from_scope(
                SpaceId::from([3; 16]),
                [0; 16],
                [0; 16],
                "replay".into(),
                0,
            );
            let result = handle
                .dispatch_op(
                    RequestBody::Recall(cue("orchard")),
                    denied,
                    tracing::Span::none(),
                )
                .await;
            assert!(matches!(
                result,
                Err(DispatchError::Op(OpError::Unauthorized(_)))
            ));
            Ok::<(), DispatchError>(())
        });
        let result = tokio::time::timeout(std::time::Duration::from_secs(10), &mut reads).await;
        if result.is_err() {
            reads.abort();
            let _ = reads.await;
        }
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        result.expect("native reads must finish").unwrap().unwrap();
    }
}
