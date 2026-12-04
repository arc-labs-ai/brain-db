//! Space records construction on a blocking owner. Publication, key custody,
//! and the lifecycle lease are supplied by the coordinator.

use std::num::NonZeroUsize;
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;

use brain_core::NamespaceId;
use brain_storage::{
    GenerationFileIdentity, GenerationIoError, NewSpaceRecords, PinnedSpaceGeneration,
    SpaceGenerationPaths, SpaceIdentity,
};
use redb::{Database, ReadTransaction, ReadableDatabase, ReadableTable, TableDefinition};

use super::{load_durable_lsn, MetadataDb, MetadataDbError};
use crate::storage_version::{
    require_existing_space_stamps, SchemaError, SpaceRecordsOwnerStamp,
    SpaceRecordsOwnerStampError, CURRENT_SCHEMA_VERSION, CURRENT_SEALED_FORMAT, SCHEMA_META_TABLE,
    SCHEMA_VERSION_KEY, SEALED_FORMAT_KEY,
};
use crate::tables::space::SpaceMetadata;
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
        if active.intent().identity() != self.identity() || db.path() != self.diagnostic_path {
            return Err(SpaceRecordsError::WrongGeneration.into());
        }
        let PlacementState::Active(evidence) = active.state() else {
            return Err(SpaceRecordsError::InactivePlacement.into());
        };
        if evidence.key_binding() != *self.owner.binding().as_bytes() {
            return Err(SpaceRecordsError::KeyBindingMismatch.into());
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
            return Err(SpaceRecordsError::FileEvidenceMismatch.into());
        }
        let txn = db.read_txn()?;
        super::space_registration::read_active_registration_transaction(
            &txn,
            &self.owner,
            active.intent(),
            namespace,
        )
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.generation.identity()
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
        self.open_clean_pinned(cache_bytes).map(|(db, _pin)| db)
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
        let db = MetadataDb::from_opened(
            db,
            self.diagnostic_path.clone(),
            schema_version,
            durable_lsn,
        );
        Ok((db, self))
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
