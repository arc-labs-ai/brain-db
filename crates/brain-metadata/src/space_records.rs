//! Space records construction on a blocking owner. Publication, key custody,
//! and the lifecycle lease are supplied by the coordinator.

use std::num::NonZeroUsize;
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;

use brain_core::NamespaceId;
use brain_storage::recovery::MetadataSinkError;
use brain_storage::{
    GenerationFileIdentity, GenerationIoError, NewSpaceRecords, PinnedSpaceGeneration,
    SpaceGenerationPaths, SpaceIdentity,
};
use redb::{
    Database, ReadTransaction, ReadableDatabase, ReadableTable, TableDefinition, WriteTransaction,
};

use super::{load_durable_lsn, MetadataDb, MetadataDbError};
use crate::storage_version::{
    require_existing_space_stamps, SchemaError, SpaceRecordsOwnerStamp,
    SpaceRecordsOwnerStampError, CURRENT_SCHEMA_VERSION, CURRENT_SEALED_FORMAT, SCHEMA_META_TABLE,
    SCHEMA_VERSION_KEY, SEALED_FORMAT_KEY,
};
use crate::tables::space::{space_key, SpaceActivity, SpaceMetadata, SPACES_TABLE};
use crate::{
    GenerationKeySnapshot, PlacementState, SpaceCreateReceipt, SpacePlacement,
    SpaceRegistrationError,
};

pub const OWNER_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("__space_records_owner");
pub const OWNER_KEY: &str = "generation";

#[derive(Debug, thiserror::Error)]
pub enum SpaceRecordsError {
    #[error(transparent)]
    Generation(#[from] GenerationIoError),
    #[error("space records require an Active placement")]
    InactivePlacement,
    #[error("space records authority belongs to a different generation")]
    WrongGeneration,
    #[error("space records placement has a different custody binding")]
    KeyBindingMismatch,
    #[error("space records placement differs from the pinned records inode")]
    FileEvidenceMismatch,
    #[error("space records initialization requires an exclusive empty file")]
    InvalidNewFile,
    #[error("existing space records have no owner stamp")]
    MissingOwnerStamp,
    #[error("existing space records have a different owner stamp")]
    OwnerStampMismatch,
    #[error("space records owner stamp format: {0}")]
    OwnerStampFormat(#[source] SpaceRecordsOwnerStampError),
    #[error("existing space records require an authorized repair before opening")]
    RepairRequired,
    #[error("space records I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("redb space records: {0}")]
    Database(#[source] redb::DatabaseError),
    #[error(transparent)]
    Schema(#[from] SchemaError),
    #[error(transparent)]
    Metadata(#[from] MetadataDbError),
}

impl MetadataDb {
    /// Initialize the single new descriptor supplied by the exclusive stage.
    /// Close the returned database on its blocking owner before syncing the stage.
    pub fn create_staged_space_records(
        paths: &SpaceGenerationPaths,
        new_records: NewSpaceRecords,
        snapshot: GenerationKeySnapshot,
        cache_bytes: NonZeroUsize,
    ) -> Result<Self, SpaceRecordsError> {
        let identity = new_records.identity();
        if identity != paths.identity() || snapshot.identity() != identity {
            return Err(SpaceRecordsError::WrongGeneration);
        }
        let owner = SpaceRecordsOwnerStamp::from_snapshot(snapshot);
        let expected = new_records.file_identity();
        let file = new_records.into_file(paths)?;
        let metadata = file.metadata()?;
        if !metadata.is_file()
            || metadata.nlink() != 1
            || metadata.len() != 0
            || metadata.dev() != expected.device()
            || metadata.ino() != expected.inode()
        {
            return Err(SpaceRecordsError::InvalidNewFile);
        }
        let db = Database::builder()
            .set_cache_size(cache_bytes.get())
            .create_with_backend(redb::backends::FileBackend::new(file))
            .map_err(engine_error)?;
        initialize_space_schema(&db, &owner)?;
        Ok(Self::from_opened(
            db,
            paths.staged_records(),
            CURRENT_SCHEMA_VERSION,
            0,
        ))
    }
}

/// Pins the final file that matches the exact Active placement. It has no
/// key custody, lifecycle or repair authority of its own.
#[derive(Debug)]
pub struct PublishedSpaceRecords {
    generation: PinnedSpaceGeneration,
    diagnostic_path: PathBuf,
    owner: SpaceRecordsOwnerStamp,
}

impl PublishedSpaceRecords {
    /// Caller retains the matching resident lifecycle and counted use. The
    /// engine must be the one opened with this pin by open_clean_pinned.
    /// All identity checks precede the single scoped receipt/row transaction.
    pub fn read_active_creation(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        active: SpacePlacement,
    ) -> Result<(SpaceCreateReceipt, SpaceMetadata), SpaceRegistrationError> {
        self.require_active_engine(db, active)?;
        let txn = db.read_txn()?;
        super::space_registration::read_active_registration_transaction(
            &txn,
            &self.owner,
            active.intent(),
            namespace,
        )
    }

    fn require_active_engine(
        &self,
        db: &MetadataDb,
        active: SpacePlacement,
    ) -> Result<(), SpaceRecordsError> {
        if active.intent().identity() != self.identity()
            || db.path() != self.generation.records_path()
        {
            return Err(SpaceRecordsError::WrongGeneration);
        }
        let PlacementState::Active(evidence) = active.state() else {
            return Err(SpaceRecordsError::InactivePlacement);
        };
        if evidence.key_binding() != *self.owner.binding().as_bytes() {
            return Err(SpaceRecordsError::KeyBindingMismatch);
        }
        let file = self
            .generation
            .records_file()
            .metadata()
            .map_err(SpaceRecordsError::from)?;
        if !file.is_file()
            || file.nlink() != 1
            || file.dev() != evidence.device()
            || file.ino() != evidence.inode()
            || self.file_identity().device() != evidence.device()
            || self.file_identity().inode() != evidence.inode()
        {
            return Err(SpaceRecordsError::FileEvidenceMismatch);
        }
        Ok(())
    }

    /// Validate the opened owner stamp and existing scoped registry row in
    /// the transaction about to commit an ENCODE.
    pub fn require_encode_owner(
        &self,
        db: &MetadataDb,
        txn: &WriteTransaction,
        namespace: NamespaceId,
        active: SpacePlacement,
    ) -> Result<(), MetadataSinkError> {
        self.require_active_engine(db, active)
            .map_err(|error| MetadataSinkError::ScopeMismatch(error.to_string()))?;
        let owners = txn.open_table(OWNER_TABLE).map_err(encode_owner_storage)?;
        let stored = owners
            .get(OWNER_KEY)
            .map_err(encode_owner_storage)?
            .ok_or_else(|| {
                MetadataSinkError::Corruption("space records owner stamp is missing".into())
            })?;
        self.owner
            .require_exact(stored.value())
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        let key = space_key(namespace.raw(), self.identity().space().into());
        let spaces = txn.open_table(SPACES_TABLE).map_err(encode_owner_storage)?;
        let row = spaces
            .get(key)
            .map_err(encode_owner_storage)?
            .ok_or_else(|| {
                MetadataSinkError::ScopeMismatch("local space registry row is missing".into())
            })?;
        let row = row.value();
        if row.created_at_unix_nanos != active.intent().created_at_unix_nanos()
            || row.activity != SpaceActivity::Active
        {
            return Err(MetadataSinkError::ScopeMismatch(
                "local space registry row is not the active placement's creation".into(),
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.generation.identity()
    }

    /// Borrow the generation descriptor pin for scoped frame I/O.
    #[must_use]
    pub fn generation(&self) -> &PinnedSpaceGeneration {
        &self.generation
    }

    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.generation.file_identity()
    }

    /// Compare the immutable physical locator before installing a local owner.
    #[must_use]
    pub fn matches_paths(&self, paths: &SpaceGenerationPaths) -> bool {
        self.identity() == paths.identity() && self.diagnostic_path == paths.records()
    }

    /// The caller must hold its matching live lifecycle and key leases.
    pub fn pin(
        paths: &SpaceGenerationPaths,
        placement: SpacePlacement,
        snapshot: GenerationKeySnapshot,
    ) -> Result<Self, SpaceRecordsError> {
        if placement.intent().identity() != paths.identity()
            || snapshot.identity() != paths.identity()
        {
            return Err(SpaceRecordsError::WrongGeneration);
        }
        let PlacementState::Active(evidence) = placement.state() else {
            return Err(SpaceRecordsError::InactivePlacement);
        };
        if evidence.key_binding() != *snapshot.binding().as_bytes() {
            return Err(SpaceRecordsError::KeyBindingMismatch);
        }
        let expected = GenerationFileIdentity::new(evidence.device(), evidence.inode())?;
        let generation = PinnedSpaceGeneration::open_published(paths, expected)?;
        Ok(Self {
            generation,
            diagnostic_path: paths.records(),
            owner: SpaceRecordsOwnerStamp::from_snapshot(snapshot),
        })
    }

    /// Validate the clean pinned inode using a read-only engine before any
    /// writable open. The probe releases its lock before the existing-only
    /// opener takes it, under the caller's uninterrupted lifecycle lease.
    /// A dirty inode must be reconciled by the authorized recovery owner.
    pub fn open_clean(self, cache_bytes: NonZeroUsize) -> Result<MetadataDb, SpaceRecordsError> {
        let (mut db, pin) = self.open_clean_pinned(cache_bytes)?;
        db.path = pin.diagnostic_path;
        Ok(db)
    }

    /// Retain the exact descriptor pin with the engine owner. The caller must
    /// keep both private and close the database before releasing this pin.
    pub fn open_clean_pinned(
        self,
        cache_bytes: NonZeroUsize,
    ) -> Result<(MetadataDb, Self), SpaceRecordsError> {
        let descriptor_path = self.generation.records_path();
        let mut builder = Database::builder();
        builder
            .set_cache_size(cache_bytes.get())
            .set_repair_callback(|repair| repair.abort());
        let durable_lsn = {
            let reader = builder
                .open_read_only(&descriptor_path)
                .map_err(engine_error)?;
            validate_space_schema(&reader, &self.owner)?;
            load_durable_lsn(&reader)?
        };
        let db = builder.open(&descriptor_path).map_err(engine_error)?;
        let schema_version = validate_space_schema(&db, &self.owner)?;
        let db = MetadataDb::from_opened(db, descriptor_path, schema_version, durable_lsn);
        Ok((db, self))
    }

    /// Open the attested Active inode during exclusive replay. redb may
    /// repair its committed pages before the owner stamp is read.
    pub fn open_for_replay(
        self,
        cache_bytes: NonZeroUsize,
    ) -> Result<(MetadataDb, Self), SpaceRecordsError> {
        let descriptor_path = self.generation.records_path();
        let db = Database::builder()
            .set_cache_size(cache_bytes.get())
            .open(&descriptor_path)
            .map_err(engine_error)?;
        let schema_version = validate_space_schema(&db, &self.owner)?;
        let durable_lsn = load_durable_lsn(&db)?;
        let db = MetadataDb::from_opened(db, descriptor_path, schema_version, durable_lsn);
        Ok((db, self))
    }
}

fn encode_owner_storage(error: impl std::fmt::Display) -> MetadataSinkError {
    MetadataSinkError::Transient(error.to_string())
}

#[cfg(test)]
mod space_encode_commit {
    use std::fs;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use brain_core::{MemoryId, MemoryKind, RequestId, SessionId, SpaceId, VECTOR_DIM};
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_storage::wal::payload::{EncodePayload, SpaceEncodePayload};
    use brain_storage::wal::Lsn;
    use brain_storage::NamespaceCatalog;

    use super::*;
    use crate::recovery::memory::seal_encode_payloads;
    use crate::tables::entity_mention::InMemoryEntityKeys;
    use crate::tables::memory::MEMORIES_TABLE;
    use crate::{
        read_space_encode_receipt, GenerationKeyState, GenerationRootKeys, RowScope,
        SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation,
        StagedSpaceRegistration,
    };

    const NAMESPACE: NamespaceId = NamespaceId(7);
    const TEXT: &str = "owned café";
    const LSN: Lsn = Lsn(41);
    const CREATED: u64 = 217;

    struct Fixture {
        db: MetadataDb,
        pin: PublishedSpaceRecords,
        active: SpacePlacement,
        paths: SpaceGenerationPaths,
        _root: tempfile::TempDir,
    }

    impl Fixture {
        fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            let catalog =
                NamespaceCatalog::reconcile(root.path(), &[(NAMESPACE.raw(), "fixture".into())])
                    .unwrap();
            let namespace_paths = catalog.lookup(NAMESPACE).unwrap();
            fs::create_dir_all(namespace_paths.root()).unwrap();
            let mut control = MetadataDb::open(namespace_paths.metadata_db()).unwrap();
            let limit = NonZeroU64::MIN;
            SpacePlacements::new(control.db(), namespace_paths.uuid(), limit)
                .unwrap()
                .initialize()
                .unwrap();
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            let signer = LogSigner::generate().unwrap();
            let mut custody = GenerationKeystore::create(
                &root.path().join("custody"),
                Arc::new(MemoryReplica::new()),
                signer.verifier(),
            )
            .unwrap();
            let cache = NonZeroUsize::new(1024 * 1024).unwrap();
            let active = {
                let mut continuation = SpacePublicationContinuation::new(
                    &mut control,
                    &catalog,
                    NAMESPACE,
                    &mut custody,
                    &ring,
                    cache,
                    limit,
                )
                .unwrap();
                let registration = StagedSpaceRegistration::new(
                    namespace_paths.uuid(),
                    SpaceId::from([7; 16]),
                    [4; 16],
                    19,
                    "fixture".into(),
                    None,
                )
                .unwrap();
                let SpaceProvisionOutcome::Published(receipt) =
                    continuation.provision_first(registration).unwrap()
                else {
                    panic!("fresh fixture did not publish its generation");
                };
                continuation
                    .active_after_publication(receipt)
                    .unwrap()
                    .placement()
            };
            let identity = active.intent().identity();
            let paths = SpaceGenerationPaths::new(root.path(), &namespace_paths, identity).unwrap();
            let GenerationKeyState::Live(snapshot) =
                GenerationRootKeys::new(identity, &mut custody, &ring)
                    .unwrap()
                    .lookup_existing()
                    .unwrap()
            else {
                panic!("fresh fixture did not retain the generation root key");
            };
            let (db, pin) = PublishedSpaceRecords::pin(&paths, active, snapshot)
                .unwrap()
                .open_clean_pinned(cache)
                .unwrap();
            assert!(pin.read_active_creation(&db, NAMESPACE, active).is_ok());
            let db = db.with_entity_keys(Arc::new(InMemoryEntityKeys::new([9; 32])));
            Self {
                db,
                pin,
                active,
                paths,
                _root: root,
            }
        }

        fn body(&self) -> EncodePayload {
            let space = self.pin.identity().space();
            let id = MemoryId::pack(NAMESPACE.raw(), 0, 1);
            let sealed = seal_encode_payloads(
                self.db.subject_keys(),
                RowScope::new(NAMESPACE, space),
                id,
                None,
                TEXT,
                &[0.25; VECTOR_DIM],
            )
            .unwrap();
            EncodePayload {
                memory_id: id,
                request_id: RequestId::from([11; 16]),
                space_id: space,
                namespace_id: NAMESPACE,
                session_id: SessionId(3),
                kind: MemoryKind::Episodic,
                salience_initial: 0.3,
                embedding_model_fp: [0; 16],
                sealed_text: sealed.sealed_text,
                text_len: sealed.text_len,
                sealed_vector: sealed.sealed_vector,
                vector_dims: sealed.vector_dims,
                edges: Vec::new(),
                request_hash: [6; 32],
                response_payload: Vec::new(),
                deduplicate: false,
                content_hash: None,
                occurred_at_unix_nanos: Some(193),
                created_at_unix_nanos: CREATED,
                subject: None,
                tier: 2,
            }
        }

        fn commit(
            &self,
            body: EncodePayload,
        ) -> Result<crate::SpaceEncodeReceipt, MetadataSinkError> {
            let record = SpaceEncodePayload::new(self.pin.identity(), request(), body).unwrap();
            self.pin
                .commit_space_encode(&self.db, NAMESPACE, self.active, LSN, &record)
        }

        fn assert_absent(&self, id: MemoryId) {
            let txn = self.db.read_txn().unwrap();
            assert!(
                read_space_encode_receipt(&txn, self.pin.identity(), NAMESPACE, request())
                    .unwrap()
                    .is_none()
            );
            assert!(txn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(id.to_be_bytes())
                .unwrap()
                .is_none());
            assert!(crate::memory_vector_pointer_get(&txn, id)
                .unwrap()
                .is_none());
        }
    }

    fn request() -> RequestId {
        RequestId::from([10; 16])
    }

    #[test]
    fn commits_receipt_row_and_frame_once() {
        let fixture = Fixture::new();
        let body = fixture.body();
        let id = body.memory_id;
        let receipt = fixture.commit(body.clone()).unwrap();
        assert_eq!(receipt.request_id(), request());
        assert_eq!(receipt.lsn(), LSN);
        assert_eq!(receipt.operation_time_unix_nanos(), CREATED);
        assert_eq!(receipt.memory_id(), id);
        assert_eq!(receipt.request_digest(), &body.request_hash);
        let paths = fixture.pin.generation().frame_paths().unwrap();
        let segment = {
            let txn = fixture.db.read_txn().unwrap();
            assert_eq!(
                read_space_encode_receipt(&txn, fixture.pin.identity(), NAMESPACE, request())
                    .unwrap(),
                Some(receipt),
            );
            let rows = txn.open_table(MEMORIES_TABLE).unwrap();
            let row = rows.get(id.to_be_bytes()).unwrap().unwrap().value();
            assert_eq!(row.encoded_at_lsn, LSN.raw());
            assert_eq!(row.created_at_unix_nanos, CREATED);
            assert_eq!(
                crate::memory_frames::read_generation_memory_frame(
                    fixture.pin.generation(),
                    &txn,
                    NAMESPACE,
                    &row,
                    fixture.db.subject_keys().unwrap(),
                )
                .unwrap(),
                Some([0.25; VECTOR_DIM])
            );
            crate::memory_vector_pointer_get(&txn, id)
                .unwrap()
                .unwrap()
                .segment
        };
        let frame_path = paths.vector_segment(segment);
        let frame = fs::read(&frame_path).unwrap();
        assert_eq!(fixture.commit(body.clone()).unwrap(), receipt);
        let mut conflicting = body;
        conflicting.request_hash[0] ^= 1;
        assert!(matches!(
            fixture.commit(conflicting),
            Err(MetadataSinkError::Corruption(_))
        ));
        assert_eq!(fs::read(frame_path).unwrap(), frame);
        let (_, row) = fixture
            .pin
            .read_active_creation(&fixture.db, NAMESPACE, fixture.active)
            .unwrap();
        assert_eq!(row.memory_count, 1);
        assert_eq!(row.session_count, 1);
    }

    #[test]
    fn refuses_unproven_row_and_refuses_changed_owner_stamp() {
        let fixture = Fixture::new();
        let body = fixture.body();
        let txn = fixture.db.write_txn().unwrap();
        crate::test_support::write_memory(
            &txn,
            RowScope::new(NAMESPACE, body.space_id),
            body.memory_id,
        )
        .unwrap();
        txn.commit().unwrap();
        assert!(matches!(
            fixture.commit(body.clone()),
            Err(MetadataSinkError::Corruption(_))
        ));
        let txn = fixture.db.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .remove(body.memory_id.to_be_bytes())
            .unwrap();
        txn.open_table(OWNER_TABLE)
            .unwrap()
            .remove(OWNER_KEY)
            .unwrap();
        txn.commit().unwrap();
        assert!(matches!(
            fixture.commit(body.clone()),
            Err(MetadataSinkError::Corruption(_))
        ));
        fixture.assert_absent(body.memory_id);
        assert_eq!(
            fs::read_dir(fixture.pin.generation().frame_paths().unwrap().vectors())
                .unwrap()
                .count(),
            0
        );
    }

    #[test]
    fn missing_key_and_frame_location_failure_abort_the_transaction() {
        let mut fixture = Fixture::new();
        let body = fixture.body();
        let mut destroyed = InMemoryEntityKeys::new([9; 32]);
        destroyed.destroy_space();
        fixture.db.set_entity_keys(Arc::new(destroyed));
        assert!(matches!(
            fixture.commit(body.clone()),
            Err(MetadataSinkError::Corruption(_))
        ));
        fixture.assert_absent(body.memory_id);

        fixture
            .db
            .set_entity_keys(Arc::new(InMemoryEntityKeys::new([9; 32])));
        let paths = fixture.pin.generation().frame_paths().unwrap();
        fs::rename(
            paths.vectors(),
            fixture.paths.root().join("detached-vectors"),
        )
        .unwrap();
        fs::create_dir(paths.vectors()).unwrap();
        assert!(matches!(
            fixture.commit(body.clone()),
            Err(MetadataSinkError::Transient(_))
        ));
        fixture.assert_absent(body.memory_id);
        assert_eq!(fs::read_dir(paths.vectors()).unwrap().count(), 0);
    }
}

pub fn engine_error(error: redb::DatabaseError) -> SpaceRecordsError {
    match error {
        redb::DatabaseError::RepairAborted => SpaceRecordsError::RepairRequired,
        other => SpaceRecordsError::Database(other),
    }
}

fn initialize_space_schema(
    db: &Database,
    owner: &SpaceRecordsOwnerStamp,
) -> Result<(), SchemaError> {
    // New write transactions use Immediate durability in redb 4.1.
    let txn = db.begin_write()?;
    {
        let mut meta = txn.open_table(SCHEMA_META_TABLE)?;
        meta.insert(SCHEMA_VERSION_KEY, CURRENT_SCHEMA_VERSION)?;
        meta.insert(SEALED_FORMAT_KEY, CURRENT_SEALED_FORMAT)?;
    }
    txn.open_table(OWNER_TABLE)?
        .insert(OWNER_KEY, owner.to_bytes().as_slice())?;
    crate::tables::materialize_all_tables(&txn)?;
    txn.commit()?;
    Ok(())
}

fn validate_space_schema(
    db: &impl ReadableDatabase,
    owner_stamp: &SpaceRecordsOwnerStamp,
) -> Result<u32, SpaceRecordsError> {
    let txn = db.begin_read().map_err(SchemaError::from)?;
    validate_space_records_transaction(&txn, owner_stamp)
}

/// Internal sibling seam: no database or transaction is returned by the facade.
pub fn validate_space_records_transaction(
    txn: &ReadTransaction,
    owner_stamp: &SpaceRecordsOwnerStamp,
) -> Result<u32, SpaceRecordsError> {
    let schema = require_existing_space_stamps(txn)?;
    let owners = match txn.open_table(OWNER_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => {
            return Err(SpaceRecordsError::MissingOwnerStamp);
        }
        Err(error) => return Err(SchemaError::from(error).into()),
    };
    let owner = owners
        .get(OWNER_KEY)
        .map_err(SchemaError::from)?
        .ok_or(SpaceRecordsError::MissingOwnerStamp)?;
    owner_stamp
        .require_exact(owner.value())
        .map_err(|error| match error {
            SpaceRecordsOwnerStampError::Mismatch => SpaceRecordsError::OwnerStampMismatch,
            other => SpaceRecordsError::OwnerStampFormat(other),
        })?;
    Ok(schema)
}

/// Private module-tree owner for one explicitly attested staged inode. Caller
/// holds current control and custody exclusivity; this never admits Active data.
pub struct AttestedStageRecords {
    pin: PinnedSpaceGeneration,
    owner: SpaceRecordsOwnerStamp,
    initializing: SpacePlacement,
    namespace: brain_core::NamespaceId,
}

pub enum StageClassification {
    Clean(crate::SpaceCreateReceipt),
    RepairRequired(AttestedStageRepair),
}

/// Only an actual read-only RepairRequired result constructs this capability.
/// No raw database or generic callback is returned to the provisioning caller.
pub struct AttestedStageRepair {
    stage: AttestedStageRecords,
}

impl AttestedStageRecords {
    pub fn new(
        pin: PinnedSpaceGeneration,
        snapshot: GenerationKeySnapshot,
        initializing: SpacePlacement,
        namespace: brain_core::NamespaceId,
    ) -> Result<Self, crate::SpaceRegistrationError> {
        let stage = Self {
            pin,
            owner: SpaceRecordsOwnerStamp::from_snapshot(snapshot),
            initializing,
            namespace,
        };
        stage.require_attestation(initializing, stage.owner.identity(), stage.owner.binding())?;
        Ok(stage)
    }

    fn require_attestation(
        &self,
        current: SpacePlacement,
        identity: SpaceIdentity,
        binding: brain_crypto::GenerationBindingId,
    ) -> Result<(), crate::SpaceRegistrationError> {
        use crate::SpaceRegistrationError;
        let PlacementState::Initializing(evidence) = current.state() else {
            return Err(SpaceRegistrationError::NotInitializing);
        };
        if current != self.initializing {
            return Err(SpaceRegistrationError::AttestationNotCurrent);
        }
        if identity != current.intent().identity() || self.pin.identity() != identity {
            return Err(SpaceRegistrationError::WrongGeneration);
        }
        let metadata = self
            .pin
            .records_file()
            .metadata()
            .map_err(SpaceRecordsError::from)?;
        let actual = self.pin.file_identity();
        if binding != self.owner.binding()
            || evidence.key_binding() != *binding.as_bytes()
            || !metadata.is_file()
            || metadata.nlink() != 1
            || metadata.len() == 0
            || metadata.dev() != evidence.device()
            || metadata.ino() != evidence.inode()
            || actual.device() != evidence.device()
            || actual.inode() != evidence.inode()
        {
            return Err(SpaceRegistrationError::AttestationEvidenceMismatch);
        }
        Ok(())
    }

    pub fn classify(
        self,
        cache_bytes: NonZeroUsize,
    ) -> Result<StageClassification, crate::SpaceRegistrationError> {
        use super::space_registration::verify_registration_read_only;
        use crate::SpaceRegistrationError;
        self.require_attestation(
            self.initializing,
            self.owner.identity(),
            self.owner.binding(),
        )?;
        match verify_registration_read_only(
            &self.pin,
            &self.owner,
            self.initializing.intent(),
            self.namespace,
            cache_bytes,
        ) {
            Ok(receipt) => Ok(StageClassification::Clean(receipt)),
            Err(SpaceRegistrationError::Records(SpaceRecordsError::RepairRequired)) => {
                Ok(StageClassification::RepairRequired(AttestedStageRepair {
                    stage: self,
                }))
            }
            Err(error) => Err(error),
        }
    }
}

impl AttestedStageRepair {
    /// Existing-only repair through the same pin retained by classification.
    /// Close and sync happen even when the repaired own receipt is invalid.
    pub fn repair(
        self,
        current: SpacePlacement,
        snapshot: GenerationKeySnapshot,
        cache_bytes: NonZeroUsize,
    ) -> Result<crate::SpaceCreateReceipt, crate::SpaceRegistrationError> {
        use super::space_registration::validate_registration_transaction;
        self.stage
            .require_attestation(current, snapshot.identity(), snapshot.binding())?;
        let mut builder = Database::builder();
        builder.set_cache_size(cache_bytes.get());
        // This is the sole permitted existing-only repairing open. There is no
        // creating API or fallback and no writable handle leaves this method.
        let result = match builder.open(self.stage.pin.records_path()) {
            Ok(db) => {
                let result = (|| {
                    let txn = db.begin_read()?;
                    validate_registration_transaction(
                        &txn,
                        &self.stage.owner,
                        current.intent(),
                        self.stage.namespace,
                    )
                })();
                drop(db);
                result
            }
            Err(error) => Err(engine_error(error).into()),
        };
        // Repair may change bytes even on a failed own-receipt check. Keep the
        // original inode pinned through owning Drop and the durability boundary.
        self.stage
            .pin
            .records_file()
            .sync_all()
            .map_err(SpaceRecordsError::from)?;
        result
    }
}
