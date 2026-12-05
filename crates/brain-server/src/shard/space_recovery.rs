//! Exclusive startup owner for exact-generation WAL replay.

use std::cell::RefCell;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::{NamespaceId, SubjectId};
use brain_crypto::GenerationBindingId;
use brain_metadata::{
    read_space_encode_receipt, select_active_space, tables::memory::MEMORIES_TABLE,
    GenerationRootKeys, MetadataDb, PlacementState, PublishedSpaceRecords, SpaceEncodeReceipt,
    SpacePlacement, SpaceRepairIntent, SpaceRepairJournal, SpaceRepairJournalError,
    SpaceRepairTarget,
};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::ResidentSpaceRecords;
use brain_storage::arena::{ArenaFile, SlotAllocator};
use brain_storage::recovery::{
    recover, MetadataSink, MetadataSinkError, RecoveryError, RecoveryReport,
};
use brain_storage::wal::{
    payload::{SpaceEncodePayload, SpaceTransactionOperationPayload, SpaceTransactionPayload},
    record::Lsn,
    WalReader,
};
use brain_storage::{NamespaceCatalog, ShardPaths};
use redb::ReadableTable;

use super::keys::{KeystoreKeySources, NamespaceGenerationCustody};
use super::{ShardError, ShardRecoverySinks};

/// Startup proof bound to the exact catalog and shared metadata owner used by replay.
pub struct ReconciledSpaceWal {
    catalog: Arc<NamespaceCatalog>,
    shared: Arc<MetadataDb>,
    paths: ShardPaths,
    shard_uuid: [u8; 16],
    through: Lsn,
}

impl ReconciledSpaceWal {
    pub fn reconcile(
        arena: &mut ArenaFile,
        paths: ShardPaths,
        shard_uuid: [u8; 16],
        stores: &NamespaceStores,
        custody: Option<Arc<KeystoreKeySources>>,
    ) -> Result<(Option<RecoveryReport>, SlotAllocator, Self), ShardError> {
        let shared = stores.shared();
        let pending = SpaceRepairJournal::new(shared, &paths, shard_uuid)?.pending()?;
        let wal_dir = paths.wal_dir();
        let durable = MetadataSink::durable_lsn(shared.as_ref());
        let (report, allocator) = if super::wal_segments_present(&wal_dir)? {
            if let Some(intent) = pending.filter(|intent| intent.resolved_through().raw() > durable)
            {
                let mut reader =
                    WalReader::open(&wal_dir, shard_uuid).map_err(RecoveryError::from)?;
                let mut found = durable;
                for record in &mut reader {
                    found = record.map_err(RecoveryError::from)?.lsn.raw();
                    if found >= intent.resolved_through().raw() {
                        break;
                    }
                }
                require_repair_prefix(Some(intent), Lsn(found))?;
            }
            let sinks =
                ShardRecoverySinks::new(stores.clone()).with_space_custody(custody, pending);
            let (report, allocator) = recover(arena, &wal_dir, shard_uuid, &sinks)?;
            (Some(report), allocator)
        } else {
            if durable != 0 {
                return Err(RecoveryError::MissingWalAfterCheckpoint {
                    durable_lsn: durable,
                }
                .into());
            }
            (None, SlotAllocator::rebuild_from_arena(arena))
        };
        let through = Lsn(report.as_ref().map_or(0, |report| report.next_lsn - 1));
        require_repair_prefix(pending, through)?;
        let proof = Self {
            catalog: Arc::clone(stores.catalog()),
            shared: Arc::clone(shared),
            paths,
            shard_uuid,
            through,
        };
        Ok((report, allocator, proof))
    }

    pub fn through(&self) -> Lsn {
        self.through
    }

    pub fn journal<'a>(
        &self,
        stores: &'a NamespaceStores,
    ) -> Result<SpaceRepairJournal<'a>, SpaceRepairJournalError> {
        if !Arc::ptr_eq(&self.catalog, stores.catalog())
            || !Arc::ptr_eq(&self.shared, stores.shared())
        {
            return Err(SpaceRepairJournalError::WrongStore);
        }
        SpaceRepairJournal::new(stores.shared(), &self.paths, self.shard_uuid)
    }
}

fn require_repair_prefix(pending: Option<SpaceRepairIntent>, found: Lsn) -> Result<(), ShardError> {
    if let Some(intent) = pending {
        if found.raw() < intent.resolved_through().raw() {
            return Err(ShardError::SpaceRepairPrefix {
                required: intent.resolved_through().raw(),
                found: found.raw(),
            });
        }
    }
    Ok(())
}

/// The startup replay driver is synchronous and visits records in LSN order.
/// Retain one generation engine, closing it before admitting another one.
pub struct SpaceRecovery {
    custody: Arc<KeystoreKeySources>,
    current: RefCell<Option<ReplayGeneration>>,
    cache_bytes: NonZeroUsize,
    pending_repair: Option<SpaceRepairIntent>,
}

struct ReplayGeneration {
    db: MetadataDb,
    pin: PublishedSpaceRecords,
    custody: NamespaceGenerationCustody,
    placement: SpacePlacement,
    namespace: NamespaceId,
    binding: GenerationBindingId,
    verify_through: Option<Lsn>,
}

impl SpaceRecovery {
    pub fn new(
        custody: Arc<KeystoreKeySources>,
        pending_repair: Option<SpaceRepairIntent>,
    ) -> Self {
        Self {
            custody,
            current: RefCell::new(None),
            cache_bytes: NonZeroUsize::new(brain_metadata::page_cache::metadata_bytes())
                .unwrap_or(NonZeroUsize::MIN),
            pending_repair,
        }
    }

    pub fn apply(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        record: &SpaceEncodePayload,
    ) -> Result<(), MetadataSinkError> {
        let identity = record.identity();
        let namespace = record.local_namespace();
        record.body_for(identity, namespace).map_err(scope)?;
        self.ensure_owner(stores, identity, namespace, lsn)?;
        let mut current = self.current.borrow_mut();
        current
            .as_mut()
            .expect("ensure_owner installs the exact generation")
            .apply(lsn, record)
    }

    pub fn apply_transaction(
        &self,
        stores: &NamespaceStores,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
    ) -> Result<(), MetadataSinkError> {
        let identity = transaction.identity();
        let namespace = transaction.local_namespace();
        let mut expected_subject = None;
        for member in transaction.members() {
            let SpaceTransactionOperationPayload::Encode(record) = member.payload() else {
                continue;
            };
            let body = record.body_for(identity, namespace).map_err(scope)?;
            match expected_subject {
                Some(expected) if expected != body.subject => {
                    return Err(scope("transaction ENCODE subjects do not match"));
                }
                None => expected_subject = Some(body.subject),
                _ => {}
            }
        }
        self.ensure_owner(stores, identity, namespace, lsn)?;
        let mut current = self.current.borrow_mut();
        current
            .as_mut()
            .expect("ensure_owner installs the exact generation")
            .apply_transaction(lsn, transaction)
    }

    fn ensure_owner(
        &self,
        stores: &NamespaceStores,
        identity: brain_storage::SpaceIdentity,
        namespace: NamespaceId,
        lsn: Lsn,
    ) -> Result<(), MetadataSinkError> {
        let mut current = self.current.borrow_mut();
        if current
            .as_ref()
            .is_some_and(|owner| owner.pin.identity() == identity && owner.namespace == namespace)
        {
            return Ok(());
        }
        drop(current.take());

        let pending = self.pending_repair.filter(|intent| {
            let target = intent.target();
            target.identity().space() == identity.space()
                && (target.namespace() == namespace
                    || target.identity().namespace() == identity.namespace())
        });
        if let Some(intent) = pending {
            if intent.target().identity() != identity || lsn.raw() > intent.resolved_through().raw()
            {
                return Err(scope("WAL conflicts with a pending exact space repair"));
            }
        }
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
        if let Some(intent) = pending {
            if SpaceRepairTarget::from_active(namespace, placement).map_err(scope)?
                != intent.target()
            {
                return Err(scope("WAL space placement differs from its pending repair"));
            }
        }
        let (db, pin) = selected
            .pin()
            .map_err(scope)?
            .open_for_replay(self.cache_bytes)
            .map_err(unavailable)?;
        let verify_through = pending.map(SpaceRepairIntent::resolved_through);
        if let Some(through) = verify_through {
            ResidentSpaceRecords::require_engine_resolved_through(&db, through).map_err(scope)?;
        }
        let owner = ReplayGeneration {
            db,
            pin,
            custody,
            placement,
            namespace,
            binding,
            verify_through,
        };
        *current = Some(owner);
        Ok(())
    }
}

impl ReplayGeneration {
    fn apply(&mut self, lsn: Lsn, record: &SpaceEncodePayload) -> Result<(), MetadataSinkError> {
        if let Some(ceiling) = self.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
            return self.verify_committed(lsn, record);
        }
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

    fn apply_transaction(
        &mut self,
        lsn: Lsn,
        transaction: &SpaceTransactionPayload,
    ) -> Result<(), MetadataSinkError> {
        if let Some(ceiling) = self.verify_through {
            if lsn.raw() > ceiling.raw() {
                return Err(scope("WAL record exceeds its pending space repair ceiling"));
            }
            self.pin
                .verify_space_transaction(&self.db, self.namespace, lsn, transaction)?;
            return Ok(());
        }
        let encode_subject = transaction.members().iter().find_map(|member| {
            if let SpaceTransactionOperationPayload::Encode(record) = member.payload() {
                Some(record)
            } else {
                None
            }
        });
        let keys = if let Some(record) = encode_subject {
            let body = record
                .body_for(self.pin.identity(), self.namespace)
                .map_err(scope)?;
            let (keystore, ring) = self.custody.parts_mut();
            Some(
                GenerationRootKeys::new(self.pin.identity(), keystore, ring)
                    .and_then(|keys| {
                        keys.replay_payload_key(
                            self.binding,
                            body.subject.map(SubjectId::from_bytes),
                        )
                    })
                    .map_err(scope)?,
            )
        } else {
            None
        };
        match keys.as_ref() {
            Some(keys) => self.pin.commit_space_transaction_with_keys(
                &self.db,
                self.namespace,
                self.placement,
                lsn,
                transaction,
                keys,
            )?,
            None => self.pin.commit_space_transaction_without_keys(
                &self.db,
                self.namespace,
                self.placement,
                lsn,
                transaction,
            )?,
        };
        Ok(())
    }

    fn verify_committed(
        &self,
        lsn: Lsn,
        record: &SpaceEncodePayload,
    ) -> Result<(), MetadataSinkError> {
        let identity = self.pin.identity();
        let body = record.body_for(identity, self.namespace).map_err(scope)?;
        let expected =
            SpaceEncodeReceipt::from_payload(self.namespace, lsn, record).map_err(scope)?;
        let txn = self.db.read_txn().map_err(unavailable)?;
        let receipt =
            read_space_encode_receipt(&txn, identity, self.namespace, record.native_request_id())
                .map_err(unavailable)?;
        let rows = txn.open_table(MEMORIES_TABLE).map_err(unavailable)?;
        let memory_id = body.memory_id.to_be_bytes();
        let row = rows
            .get(memory_id)
            .map_err(unavailable)?
            .map(|row| row.value());
        let row_matches = row.is_some_and(|row| {
            row.memory_id_bytes == memory_id
                && row.namespace_id == self.namespace.raw()
                && row.space_id_bytes == <[u8; 16]>::from(identity.space())
                && row.slot_id == body.memory_id.slot()
                && row.slot_version == body.memory_id.version()
                && row.encoded_at_lsn == lsn.raw()
                && row.created_at_unix_nanos == body.created_at_unix_nanos
                && row.occurred_at_unix_nanos == body.occurred_at_unix_nanos
                && row.subject_bytes == body.subject
                && row.embedding_model_fp == body.embedding_model_fp
        });
        if receipt != Some(expected) || !row_matches {
            return Err(scope(
                "pending repair requires exact committed ENCODE evidence",
            ));
        }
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
    use std::io::{self, Read, Write as _};
    use std::os::unix::{
        net::{UnixListener, UnixStream},
        process::ExitStatusExt,
    };
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command};
    use std::time::{Duration, Instant};

    use brain_core::{
        EdgeKind, EdgeKindRef, EdgeOrigin, MemoryId, MemoryKind, NodeRef, RequestId, Salience,
        SessionId, SpaceId, TrustTier, TxnId,
    };
    use brain_crypto::{FileReplica, KeyId, Keystore};
    use brain_metadata::{
        tables::{edge, fingerprint::content_hash},
        ContentHitRequest, GenerationKeyScope, GenerationPayloadKey, RowScope, SpacePlacements,
        SpaceProvisionOutcome, SpacePublicationContinuation, SpaceRecordsError,
        StagedSpaceRegistration, TextReader,
    };
    use brain_ops::write::{Phase, SpaceEncodeIntent, Write, WriteId};
    use brain_ops::{DispatchOutcome, OpError, RequestCaller};
    use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
    use brain_protocol::ops::memory::{RecallRequest, RecallScopeWire};
    use brain_protocol::MemoryInspectRequest;
    use brain_storage::recovery::{MetadataSink, RecoveryError};
    use brain_storage::wal::payload::{
        ForgetMode, ForgetPayload, ForgetReason, LinkPayload, SpaceTransactionOperation,
        SpaceTransactionPayload, TxnAbortPayload, UnlinkPayload,
    };
    use brain_storage::wal::{
        CheckpointBeginPayload, CheckpointEndPayload, Wal, WalPayload, WalRecord,
    };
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
            let custody = Arc::new(fixture_custody(root.path()));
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
            self.payload_with_dedup(number, text, false)
        }

        fn payload_with_dedup(
            &self,
            number: u8,
            text: &str,
            deduplicate: bool,
        ) -> SpaceEncodePayload {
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
                    content_hash: deduplicate.then(|| content_hash(text)),
                    deduplicate,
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

    fn fixture_custody(root: &Path) -> KeystoreKeySources {
        let config = crate::config::KeystoreConfig {
            dir: Some(root.join("deployment-keys")),
            replica_dir: Some(root.join("replica")),
            signing_seed: None,
        };
        super::super::keys::open(&config, root, None).unwrap()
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

    const DIRTY_CHILD_ROOT: &str = "BRAIN_TEST_DIRTY_SPACE_ROOT";
    const DIRTY_CHILD_NAMESPACE: &str = "BRAIN_TEST_DIRTY_SPACE_NAMESPACE";
    const DIRTY_CHILD_BIND: &str = "BRAIN_TEST_DIRTY_SPACE_BIND";
    const DIRTY_SOCKET: &str = "dirty-space.sock";
    const DIRTY_TARGET: u8 = 3;
    const DIRTY_SIBLING: u8 = 7;
    const DIRTY_TEXT: &str = "the checkpointed target retains its content";
    const SIBLING_TEXT: &str = "the equal-ID sibling retains distinct content";
    const HIT_REQUEST: RequestId = RequestId(uuid::Uuid::from_bytes([8; 16]));
    const HIT_DIGEST: [u8; 32] = [9; 32];
    const CHILD_TIMEOUT: Duration = Duration::from_secs(15);
    const SIGKILL: i32 = 9;

    fn checkpoint_records() -> [WalRecord; 2] {
        let begin = WalPayload::CheckpointBegin(CheckpointBeginPayload {
            checkpoint_id: 1,
            started_at_unix_nanos: 20,
        });
        let end = WalPayload::CheckpointEnd(CheckpointEndPayload {
            checkpoint_id: 1,
            durable_lsn: 2,
            arena_capacity: crate::shard::DEFAULT_INITIAL_CAPACITY_SLOTS,
        });
        [
            WalRecord::from_typed(Lsn::ZERO, 0, 20, 0, &begin),
            WalRecord::from_typed(Lsn::ZERO, 0, 21, 0, &end),
        ]
    }

    fn select_fixture_generation(
        root: &Path,
        namespace: NamespaceId,
        number: u8,
    ) -> (PublishedSpaceRecords, SpacePlacement, GenerationPayloadKey) {
        let catalog =
            NamespaceCatalog::reconcile(&root.join("0"), &[(namespace.raw(), "replay".into())])
                .unwrap();
        let paths = catalog.lookup(namespace).unwrap();
        let control = MetadataDb::open(paths.metadata_db()).unwrap();
        let custody = fixture_custody(root);
        let mut generation = custody.open_generation_custody_existing(&paths).unwrap();
        let (keystore, ring) = generation.parts_mut();
        let selected = select_active_space(
            &control,
            &catalog,
            namespace,
            SpaceId::from([number; 16]),
            keystore,
            ring,
            LIMIT,
        )
        .unwrap();
        let placement = selected.placement();
        let PlacementState::Active(evidence) = placement.state() else {
            panic!("published fixture must have active placement");
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
        let keys = GenerationRootKeys::new(placement.intent().identity(), keystore, ring)
            .unwrap()
            .replay_payload_key(binding, None)
            .unwrap();
        (selected.pin().unwrap(), placement, keys)
    }

    #[test]
    #[ignore = "run only as the owned dirty-space fixture child"]
    fn open_dirty_space_child() {
        let root = PathBuf::from(std::env::var_os(DIRTY_CHILD_ROOT).expect("owned fixture root"));
        let namespace = NamespaceId::from(
            std::env::var(DIRTY_CHILD_NAMESPACE)
                .unwrap()
                .parse::<u32>()
                .unwrap(),
        );
        let mut stream = UnixStream::connect(root.join(DIRTY_SOCKET)).unwrap();
        stream.set_read_timeout(Some(CHILD_TIMEOUT * 3)).unwrap();
        stream.set_write_timeout(Some(CHILD_TIMEOUT)).unwrap();
        let (pin, placement, keys) = select_fixture_generation(&root, namespace, DIRTY_TARGET);
        let (db, pin) = pin.open_clean_pinned(CACHE).unwrap();
        let source = if std::env::var_os(DIRTY_CHILD_BIND).is_some_and(|bind| bind == "yes") {
            let request = ContentHitRequest::new(
                pin.identity(),
                namespace,
                HIT_REQUEST,
                HIT_DIGEST,
                content_hash(DIRTY_TEXT),
                SessionId(5),
                None,
            )
            .unwrap();
            let receipt = pin
                .commit_content_hit_with_keys(
                    &db,
                    namespace,
                    placement,
                    &request,
                    true,
                    Some(&keys),
                )
                .unwrap()
                .unwrap();
            assert!(receipt.was_deduplicated());
            receipt.source_lsn()
        } else {
            Lsn::ZERO
        };
        stream.write_all(&source.raw().to_le_bytes()).unwrap();
        let outcome = stream.read_exact(&mut [0]);
        drop(db);
        panic!("dirty-space child left the crash boundary: {outcome:?}");
    }

    struct DirtySpaceChild(Child);

    impl Drop for DirtySpaceChild {
        fn drop(&mut self) {
            if !matches!(self.0.try_wait(), Ok(Some(_))) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
    }

    fn kill_with_open_records(fixture: &Fixture, receipt_source: Option<Lsn>) {
        let listener = UnixListener::bind(fixture.root.path().join(DIRTY_SOCKET)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let mut child = DirtySpaceChild(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "shard::space_recovery::tests::open_dirty_space_child",
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(DIRTY_CHILD_ROOT, fixture.root.path())
                .env(DIRTY_CHILD_NAMESPACE, fixture.namespace.raw().to_string())
                .env(
                    DIRTY_CHILD_BIND,
                    if receipt_source.is_some() {
                        "yes"
                    } else {
                        "no"
                    },
                )
                .spawn()
                .unwrap(),
        );
        let deadline = Instant::now() + CHILD_TIMEOUT;
        let mut stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                Err(error) => panic!("accept dirty-space child: {error}"),
            }
            assert!(
                child.0.try_wait().unwrap().is_none(),
                "dirty-space child exited before connecting"
            );
            assert!(
                Instant::now() < deadline,
                "dirty-space child did not connect"
            );
            std::thread::sleep(Duration::from_millis(5));
        };
        stream.set_read_timeout(Some(CHILD_TIMEOUT)).unwrap();
        let mut source_lsn = [0; 8];
        stream
            .read_exact(&mut source_lsn)
            .expect("open child records acknowledgment");
        assert_eq!(
            Lsn(u64::from_le_bytes(source_lsn)),
            receipt_source.unwrap_or(Lsn::ZERO)
        );
        child.0.kill().unwrap();
        assert_eq!(child.0.wait().unwrap().signal(), Some(SIGKILL));
    }

    async fn checkpointed_space_reads(fixture: &Fixture, stage: &str) {
        let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder)))
            .unwrap_or_else(|error| panic!("{stage}: normal shard startup failed: {error}"));
        let memory_id = fixture.memory().raw();
        let mut reads = tokio::spawn(async move {
            for (number, text, lsn) in [
                (DIRTY_SIBLING, SIBLING_TEXT, 2),
                (DIRTY_TARGET, DIRTY_TEXT, 1),
            ] {
                let caller = RequestCaller::from_scope(
                    SpaceId::from([number; 16]),
                    [0; 16],
                    [0; 16],
                    "replay".into(),
                    brain_metadata::api_keys::bits::RECALL,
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
                    .await
                    .map_err(|error| format!("MEMORY_INSPECT space {number}: {error:?}"))?;
                let DispatchOutcome::Single(ResponseBody::MemoryInspect(inspect)) = inspect else {
                    panic!("expected scoped inspection");
                };
                assert_eq!(inspect.text, text);
                let recalled = handle
                    .dispatch_op(
                        RequestBody::Recall(cue("checkpoint")),
                        caller,
                        tracing::Span::none(),
                    )
                    .await
                    .map_err(|error| format!("RECALL space {number}: {error:?}"))?;
                let DispatchOutcome::Single(ResponseBody::Recall(recalled)) = recalled else {
                    panic!("expected scoped recall");
                };
                let [hit] = recalled.memories.as_slice() else {
                    panic!("expected exactly one scoped result")
                };
                assert_eq!(
                    (hit.memory_id, hit.space_id, hit.lsn),
                    (memory_id, [number; 16], lsn)
                );
                assert_eq!(hit.text, text);
            }
            Ok::<(), String>(())
        });
        let result = tokio::time::timeout(Duration::from_secs(10), &mut reads).await;
        if result.is_err() {
            reads.abort();
            let _ = reads.await;
        }
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        result
            .unwrap_or_else(|_| panic!("{stage}: scoped reads must finish"))
            .unwrap()
            .unwrap_or_else(|error| panic!("{stage}: {error}"));
    }

    #[tokio::test]
    async fn checkpointed_dirty_space_recovers_on_normal_restart() {
        let fixture = Fixture::new();
        let target = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let sibling = fixture.payload(DIRTY_SIBLING, SIBLING_TEXT);
        let mut wal = vec![target.wal_record(), sibling.wal_record()];
        wal.extend(checkpoint_records());
        fixture.write_wal(wal);
        checkpointed_space_reads(&fixture, "first boot with WAL replay").await;
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        assert_eq!(MetadataSink::durable_lsn(&shared), 2);
        drop(shared);

        kill_with_open_records(&fixture, Some(Lsn(1)));
        let (pin, _, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        assert!(matches!(
            pin.open_clean_pinned(CACHE),
            Err(SpaceRecordsError::RepairRequired)
        ));

        for stage in [
            "first restart after SIGKILL",
            "second restart after SIGKILL",
        ] {
            checkpointed_space_reads(&fixture, stage).await;
            let (pin, _, _) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
            let (db, pin) = pin.open_clean_pinned(CACHE).unwrap();
            let txn = db.read_txn().unwrap();
            let receipt = brain_metadata::read_space_encode_receipt(
                &txn,
                pin.identity(),
                fixture.namespace,
                HIT_REQUEST,
            )
            .unwrap()
            .unwrap();
            assert!(receipt.was_deduplicated());
            assert!(receipt.has_active_schema());
            assert_eq!(receipt.source_lsn(), Lsn(1));
            assert_eq!(receipt.lsn(), Lsn::ZERO);
            assert_eq!(receipt.request_digest(), &HIT_DIGEST);
            assert_eq!(receipt.memory_id(), fixture.memory());
            assert_eq!(receipt.session_id(), SessionId(5));
        }
    }

    fn pending_intent(fixture: &Fixture) -> Option<SpaceRepairIntent> {
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        SpaceRepairJournal::new(&shared, &fixture.layout, SHARD)
            .unwrap()
            .pending()
            .unwrap()
    }

    fn record_intent(fixture: &Fixture, through: Lsn) -> SpaceRepairIntent {
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        let (_, placement, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let target = SpaceRepairTarget::from_active(fixture.namespace, placement).unwrap();
        SpaceRepairJournal::new(&shared, &fixture.layout, SHARD)
            .unwrap()
            .begin(target, through)
            .unwrap()
    }

    fn mixed_transaction(fixture: &Fixture) -> SpaceTransactionPayload {
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let identity = encode.identity();
        let memory = NodeRef::Memory(fixture.memory());
        let namespace = fixture.namespace;
        let space = SpaceId::from([DIRTY_TARGET; 16]);
        let members = vec![
            SpaceTransactionOperation::encode(encode).unwrap(),
            SpaceTransactionOperation::link(
                LinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    weight: 0.7,
                    origin: EdgeOrigin::Explicit,
                    space_id: space,
                    namespace_id: namespace,
                },
                RequestId::from([10; 16]),
                [10; 32],
                20,
            )
            .unwrap(),
            SpaceTransactionOperation::unlink(
                UnlinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    edge_seq: 0,
                    space_id: space,
                    namespace_id: namespace,
                },
                RequestId::from([11; 16]),
                [11; 32],
                21,
            )
            .unwrap(),
            SpaceTransactionOperation::link(
                LinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                    weight: 0.8,
                    origin: EdgeOrigin::Explicit,
                    space_id: space,
                    namespace_id: namespace,
                },
                RequestId::from([12; 16]),
                [12; 32],
                22,
            )
            .unwrap(),
            SpaceTransactionOperation::unlink(
                UnlinkPayload {
                    source: memory,
                    target: memory,
                    edge_kind: EdgeKindRef::Builtin(EdgeKind::Supports),
                    edge_seq: 0,
                    space_id: space,
                    namespace_id: namespace,
                },
                RequestId::from([13; 16]),
                [13; 32],
                23,
            )
            .unwrap(),
            SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id: fixture.memory(),
                    request_id: RequestId::from([14; 16]),
                    space_id: space,
                    namespace_id: namespace,
                    mode: ForgetMode::Hard,
                    reason: ForgetReason::ClientRequest,
                },
                [14; 32],
                24,
            )
            .unwrap(),
        ];
        SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([20; 16])),
            25,
            members,
        )
        .unwrap()
    }

    fn seed_mixed_transaction(
        fixture: &Fixture,
        transaction: &SpaceTransactionPayload,
    ) -> (MetadataDb, PublishedSpaceRecords) {
        let (selected, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        pin.commit_space_transaction_with_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(2),
            transaction,
            &keys,
        )
        .unwrap();
        (db, pin)
    }

    fn forget_only_transaction(
        fixture: &Fixture,
        identity: SpaceIdentity,
    ) -> SpaceTransactionPayload {
        let member = SpaceTransactionOperation::forget(
            ForgetPayload {
                memory_id: fixture.memory(),
                request_id: RequestId::from([14; 16]),
                space_id: SpaceId::from([DIRTY_TARGET; 16]),
                namespace_id: fixture.namespace,
                mode: ForgetMode::Hard,
                reason: ForgetReason::ClientRequest,
            },
            [14; 32],
            30,
        )
        .unwrap();
        SpaceTransactionPayload::new_group(
            identity,
            TxnId(uuid::Uuid::from_bytes([15; 16])),
            31,
            vec![member],
        )
        .unwrap()
    }

    fn preceding_abort() -> WalRecord {
        WalRecord::from_typed(
            Lsn::ZERO,
            0,
            10,
            0,
            &WalPayload::TxnAbort(TxnAbortPayload {
                txn_id: TxnId(uuid::Uuid::from_bytes([16; 16])),
                reason_code: 0,
            }),
        )
    }

    fn assert_pending_transaction_refused(fixture: &Fixture, intent: SpaceRepairIntent) {
        assert!(matches!(
            spawn_shard(
                0,
                fixture.spawn_config(crate::shard::tests::stub_dispatcher())
            ),
            Err(ShardError::Recovery(RecoveryError::SinkError {
                lsn: 2,
                source: MetadataSinkError::Corruption(_),
            }))
        ));
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        assert_eq!(MetadataSink::durable_lsn(&shared), 0);
        assert_eq!(
            SpaceRepairJournal::new(&shared, &fixture.layout, SHARD)
                .unwrap()
                .pending()
                .unwrap(),
            Some(intent)
        );
    }

    async fn assert_pending_transaction_resolved(fixture: &Fixture) {
        let (handle, joiner) =
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
        let opened = handle
            .dispatch_op(
                RequestBody::Recall(cue("repair")),
                fixture_caller(DIRTY_TARGET),
                tracing::Span::none(),
            )
            .await
            .unwrap();
        assert!(matches!(
            opened,
            DispatchOutcome::Single(ResponseBody::Recall(frame)) if frame.memories.is_empty()
        ));
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        let shared = MetadataDb::open(fixture.layout.metadata_db()).unwrap();
        assert_eq!(MetadataSink::durable_lsn(&shared), 0);
        assert_eq!(
            SpaceRepairJournal::new(&shared, &fixture.layout, SHARD)
                .unwrap()
                .pending()
                .unwrap(),
            None
        );
    }

    fn fixture_caller(number: u8) -> RequestCaller {
        RequestCaller::from_scope(
            SpaceId::from([number; 16]),
            [0; 16],
            [0; 16],
            "replay".into(),
            brain_metadata::api_keys::bits::RECALL,
        )
    }

    #[tokio::test]
    async fn checkpointed_dirty_space_repairs_an_empty_generation_without_wal() {
        let fixture = Fixture::new();
        fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        assert!(!super::super::wal_segments_present(&fixture.layout.wal_dir()).unwrap());
        kill_with_open_records(&fixture, None);
        let (handle, joiner) =
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
        let result = handle
            .dispatch_op(
                RequestBody::Recall(cue("empty")),
                fixture_caller(DIRTY_TARGET),
                tracing::Span::none(),
            )
            .await;
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(result.unwrap(), DispatchOutcome::Single(ResponseBody::Recall(frame)) if frame.memories.is_empty())
        );
        assert_eq!(pending_intent(&fixture), None);
    }

    async fn refuse_dirty_target(fixture: &Fixture, expected: &str) {
        let (handle, joiner) =
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
        let target = RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id: fixture.memory().raw(),
            act_as: None,
        });
        let first = handle
            .dispatch_op(
                target.clone(),
                fixture_caller(DIRTY_TARGET),
                tracing::Span::none(),
            )
            .await;
        let retry = handle
            .dispatch_op(target, fixture_caller(DIRTY_TARGET), tracing::Span::none())
            .await;
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(&first, Err(DispatchError::Op(OpError::NamespaceStorageUnavailable { detail })) if detail.contains(expected)),
            "{first:?}"
        );
        assert!(matches!(
            retry,
            Err(DispatchError::Op(OpError::PermanentFault(_)))
        ));
    }

    fn append_unrelated_wal(fixture: &Fixture, record: WalRecord) {
        use brain_storage::recovery::WalTail;
        use brain_storage::wal::{WalConfig, WAL_SEGMENT_HEADER_LEN};
        let dir = fixture.layout.wal_dir();
        let mut reader = WalReader::open(&dir, SHARD).unwrap();
        for record in &mut reader {
            record.unwrap();
        }
        let next = reader.next_expected_lsn();
        let tail = WalTail {
            segment_seq: reader
                .last_record_segment_seq()
                .unwrap_or_else(|| reader.active_segment_seq().unwrap()),
            offset: reader
                .last_record_end_offset()
                .unwrap_or(WAL_SEGMENT_HEADER_LEN) as u64,
        };
        drop(reader);
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                let wal = Wal::open_existing(dir, SHARD, next, tail, WalConfig::default())
                    .await
                    .unwrap();
                assert_eq!(wal.append(record).await.unwrap(), Lsn(next));
                wal.shutdown().await.unwrap();
            })
            .unwrap()
            .join()
            .unwrap();
    }

    fn seed_fixture_target(
        fixture: &Fixture,
        payload: &SpaceEncodePayload,
    ) -> (MetadataDb, PublishedSpaceRecords) {
        let (pin, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = pin.open_clean_pinned(CACHE).unwrap();
        pin.commit_space_encode_with_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(1),
            payload,
            &keys,
        )
        .unwrap();
        (db, pin)
    }

    #[tokio::test]
    async fn checkpointed_dirty_space_keeps_original_bound_across_restart() {
        let fixture = Fixture::new();
        let target = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let sibling = fixture.payload(DIRTY_SIBLING, SIBLING_TEXT);
        drop(seed_fixture_target(&fixture, &target));
        kill_with_open_records(&fixture, None);
        refuse_dirty_target(&fixture, "exceeds reconciled WAL LSN 0").await;
        let original = pending_intent(&fixture).unwrap();
        assert_eq!(original.resolved_through(), Lsn::ZERO);
        let (pin, _, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        drop(pin.open_clean_pinned(CACHE).unwrap());

        append_unrelated_wal(&fixture, sibling.wal_record());
        refuse_dirty_target(&fixture, "exceeds reconciled WAL LSN 0").await;
        assert_eq!(pending_intent(&fixture), Some(original));
    }

    #[tokio::test]
    async fn checkpointed_dirty_space_refuses_missing_cursor_with_populated_rows() {
        let fixture = Fixture::new();
        let target = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let sibling = fixture.payload(DIRTY_SIBLING, SIBLING_TEXT);
        let (db, pin) = seed_fixture_target(&fixture, &target);
        let txn = db.write_txn().unwrap();
        txn.open_table(brain_metadata::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap()
            .remove(())
            .unwrap();
        txn.commit().unwrap();
        drop(db);
        drop(pin);
        fixture.write_wal(vec![sibling.wal_record()]);
        kill_with_open_records(&fixture, None);
        refuse_dirty_target(&fixture, "invalid scoped WAL cursor").await;
        assert_eq!(pending_intent(&fixture).unwrap().resolved_through(), Lsn(1));
    }

    #[tokio::test]
    async fn checkpointed_dirty_space_verifies_uncheckpointed_receipt_under_saved_intent() {
        let fixture = Fixture::new();
        let target = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let sibling = fixture.payload(DIRTY_SIBLING, SIBLING_TEXT);
        drop(seed_fixture_target(&fixture, &target));
        fixture.write_wal(vec![target.wal_record(), sibling.wal_record()]);
        record_intent(&fixture, Lsn(1));
        kill_with_open_records(&fixture, Some(Lsn(1)));
        checkpointed_space_reads(&fixture, "restart with an uncheckpointed repaired receipt").await;
        assert_eq!(pending_intent(&fixture), None);
    }

    #[tokio::test]
    async fn pending_repair_transaction_accepts_exact_mixed_effects() {
        let fixture = Fixture::new();
        let transaction = mixed_transaction(&fixture);
        fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
        drop(seed_mixed_transaction(&fixture, &transaction));
        record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture).await;
    }

    #[tokio::test]
    async fn pending_repair_forget_only_transaction_accepts_exact_effect_without_payload_key() {
        let fixture = Fixture::new();
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let transaction = forget_only_transaction(&fixture, encode.identity());
        fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
        let (selected, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        pin.commit_space_encode_with_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(1),
            &encode,
            &keys,
        )
        .unwrap();
        pin.commit_space_transaction_without_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(2),
            &transaction,
        )
        .unwrap();
        drop(db);
        drop(pin);
        record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_resolved(&fixture).await;
    }

    #[test]
    fn pending_repair_transaction_refuses_a_mismatched_mixed_edge_effect() {
        let fixture = Fixture::new();
        let transaction = mixed_transaction(&fixture);
        fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
        let (db, pin) = seed_mixed_transaction(&fixture, &transaction);
        let write = db.write_txn().unwrap();
        let key = edge::EdgeKey {
            from: NodeRef::Memory(fixture.memory()),
            kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            to: NodeRef::Memory(fixture.memory()),
            disambiguator: edge::zero_disambiguator(),
        };
        let mut forward = write.open_table(edge::EDGES_TABLE).unwrap();
        let mut forward_data = forward
            .get(key.encode().as_slice())
            .unwrap()
            .unwrap()
            .value();
        forward_data.weight = 0.9;
        forward
            .insert(key.encode().as_slice(), forward_data.clone())
            .unwrap();
        drop(forward);
        let reverse_key = edge::EdgeKey {
            from: key.to,
            kind: key.kind,
            to: key.from,
            disambiguator: key.disambiguator,
        };
        write
            .open_table(edge::EDGES_REVERSE_TABLE)
            .unwrap()
            .insert(reverse_key.encode().as_slice(), forward_data)
            .unwrap();
        write.commit().unwrap();
        drop(db);
        drop(pin);

        let intent = record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_refused(&fixture, intent);
    }

    #[test]
    fn pending_repair_transaction_refuses_a_missing_receipt() {
        let fixture = Fixture::new();
        let transaction = mixed_transaction(&fixture);
        fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
        let (db, pin) = seed_mixed_transaction(&fixture, &transaction);
        let write = db.write_txn().unwrap();
        let receipts: redb::TableDefinition<[u8; 16], &[u8]> =
            redb::TableDefinition::new("__space_txn_receipts");
        write
            .open_table(receipts)
            .unwrap()
            .remove(transaction.transaction_id().0.as_bytes())
            .unwrap();
        write.commit().unwrap();
        drop(db);
        drop(pin);

        let intent = record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_refused(&fixture, intent);
    }

    #[test]
    fn pending_repair_forget_only_transaction_refuses_a_mismatched_tombstone() {
        let fixture = Fixture::new();
        let encode = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
        let transaction = forget_only_transaction(&fixture, encode.identity());
        fixture.write_wal(vec![preceding_abort(), transaction.wal_record()]);
        let (selected, placement, keys) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        let (db, pin) = selected.open_clean_pinned(CACHE).unwrap();
        pin.commit_space_encode_with_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(1),
            &encode,
            &keys,
        )
        .unwrap();
        pin.commit_space_transaction_without_keys(
            &db,
            fixture.namespace,
            placement,
            Lsn(2),
            &transaction,
        )
        .unwrap();
        let write = db.write_txn().unwrap();
        let mut memories = write.open_table(MEMORIES_TABLE).unwrap();
        let mut row = memories
            .get(fixture.memory().to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        row.flags |= brain_metadata::tables::memory::flags::ACTIVE;
        memories
            .insert(fixture.memory().to_be_bytes(), row)
            .unwrap();
        drop(memories);
        write.commit().unwrap();
        drop(db);
        drop(pin);

        let intent = record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);
        assert_pending_transaction_refused(&fixture, intent);
    }

    #[test]
    fn checkpointed_dirty_space_refuses_a_shorter_boot_prefix() {
        let fixture = Fixture::new();
        fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
        let original = record_intent(&fixture, Lsn(2));
        kill_with_open_records(&fixture, None);
        assert!(matches!(
            spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))),
            Err(ShardError::SpaceRepairPrefix {
                required: 2,
                found: 0
            })
        ));
        assert_eq!(pending_intent(&fixture), Some(original));
        let (pin, _, _) =
            select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
        assert!(matches!(
            pin.open_clean_pinned(CACHE),
            Err(SpaceRecordsError::RepairRequired)
        ));
    }
}
