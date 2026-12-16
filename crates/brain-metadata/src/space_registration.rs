//! First-create input and result in an exclusively owned staged records file.
//! No control publication, retry adoption, authentication or key minting lives here.
//! The low-level MetadataDb fixture constructor is not an admitted first-create entry.

use std::num::NonZeroUsize;

use brain_core::{NamespaceId, SpaceId};
use brain_protocol::ExtractionMode;
use brain_storage::{
    GenerationFileIdentity, NamespaceCatalog, NamespaceUuid, NewSpaceRecords,
    PinnedSpaceGeneration, SpaceGenerationPaths, SpaceIdentity,
};
use redb::{
    Database, Durability, ReadableDatabase, ReadableTable, TableDefinition, WriteTransaction,
};

use super::space_records::{
    engine_error, validate_space_records_transaction, SpaceRecordsOwnerRecord,
};

use crate::{
    registry,
    space_stats::{initialize_empty_derived_stats, DerivedReadinessError},
    tables::scope::RowScope,
    tables::space::{space_key, SpaceActivity, SpaceMetadata, SPACES_TABLE},
    CreatePlacement, GenerationKeySnapshot, MetadataDb, PlacementError, PlacementState,
    RecordsEvidence, SpacePlacement, SpacePlacements, SpaceRecordsError,
};

/// One row per staged records file: the first-create result, keyed by the
/// request id the control reservation holds. Registration refuses a second
/// row, so the table never holds more than the file's own space.
const RECEIPTS: TableDefinition<&[u8; 16], &[u8]> = TableDefinition::new("__space_create_receipts");
const RECEIPT_LENGTH: usize = 105;
const DIGEST_DOMAIN: &[u8] = b"brain/space-registration/input\0";

#[derive(Debug, thiserror::Error)]
pub enum SpaceRegistrationError {
    #[error("staged registration requires a nonnil durable namespace and space")]
    InvalidScope,
    #[error("aggregate effective label and metadata exceed the native payload byte limit")]
    InputTooLarge,
    #[error("first registration requires the original Initializing attestation")]
    NotInitializing,
    #[error("initialization attestation is no longer exact current control state")]
    AttestationNotCurrent,
    #[error("initialization attestation differs from the descriptor or custody binding")]
    AttestationEvidenceMismatch,
    #[error(transparent)]
    Placement(#[from] PlacementError),
    #[error("registration scope differs from its generation or custody")]
    WrongGeneration,
    #[error("registration input differs from the originally reserved request")]
    RequestMismatch,
    #[error("registration local catalog locator differs from its staged generation")]
    LocatorMismatch,
    #[error("new staged records already contain a registration result")]
    AlreadyRegistered,
    #[error("first registration receipt has an invalid length")]
    ReceiptFormat,
    #[error("first registration receipt differs from its exact committed result")]
    ReceiptMismatch,
    #[error("first registration row or receipt is missing")]
    MissingResult,
    #[error("registry row differs from the required creation invariants")]
    RowMismatch,
    #[error(transparent)]
    Records(#[from] SpaceRecordsError),
    #[error(transparent)]
    Registry(#[from] registry::RegistryError),
    #[error(transparent)]
    Settlement(#[from] crate::space_settlement::SettlementError),
    #[error(transparent)]
    DerivedStats(#[from] DerivedReadinessError),
    #[error("registration transaction: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("registration table: {0}")]
    Table(#[from] redb::TableError),
    #[error("registration storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("registration durability: {0}")]
    Durability(#[from] redb::SetDurabilityError),
    #[error("registration commit outcome requires reconciliation: {0}")]
    Commit(#[from] redb::CommitError),
    #[cfg(test)]
    #[error("owned fixture aborted immediately before commit")]
    InjectedAbort,
}

/// Effective authenticated input. The caller owns authentication and the
/// provisioning lease; a constructor does not authenticate these values.
#[derive(Debug)]
pub struct StagedSpaceRegistration {
    namespace: NamespaceUuid,
    space: SpaceId,
    request_id: [u8; 16],
    created_at_unix_nanos: u64,
    digest: [u8; 32],
    label: String,
    metadata: Option<Vec<u8>>,
    extraction: ExtractionMode,
}

impl StagedSpaceRegistration {
    pub fn new(
        namespace: NamespaceUuid,
        space: SpaceId,
        request_id: [u8; 16],
        created_at_unix_nanos: u64,
        label: String,
        metadata: Option<Vec<u8>>,
    ) -> Result<Self, SpaceRegistrationError> {
        if namespace.as_bytes() == &[0; 16] || space.0.is_nil() {
            return Err(SpaceRegistrationError::InvalidScope);
        }
        let extraction = ExtractionMode::Enabled;
        let digest = canonical_digest(namespace, space, &label, metadata.as_deref(), extraction)?;
        Ok(Self {
            namespace,
            space,
            request_id,
            created_at_unix_nanos,
            digest,
            label,
            metadata,
            extraction,
        })
    }

    pub fn with_extraction(
        mut self,
        extraction: ExtractionMode,
    ) -> Result<Self, SpaceRegistrationError> {
        self.digest = canonical_digest(
            self.namespace,
            self.space,
            &self.label,
            self.metadata.as_deref(),
            extraction,
        )?;
        self.extraction = extraction;
        Ok(self)
    }

    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    #[must_use]
    pub fn namespace(&self) -> NamespaceUuid {
        self.namespace
    }

    #[must_use]
    pub fn space(&self) -> SpaceId {
        self.space
    }

    /// Supply the canonical digest to the separate control reservation owner.
    pub fn reservation(
        &self,
        identity: SpaceIdentity,
    ) -> Result<CreatePlacement, SpaceRegistrationError> {
        if identity.namespace() != self.namespace || identity.space() != self.space {
            return Err(SpaceRegistrationError::WrongGeneration);
        }
        Ok(CreatePlacement::new(
            identity,
            self.request_id,
            self.digest,
            self.created_at_unix_nanos,
        ))
    }

    /// Runs entirely on the provisioning blocking owner. On any error the
    /// consumed new-file authority is not reusable; partial files are retained.
    /// No receipt is returned for an uncertain commit or failed readback.
    pub fn initialize(
        self,
        staged: StagedGeneration<'_>,
        namespace: NamespaceId,
        catalog: &NamespaceCatalog,
        cache_bytes: NonZeroUsize,
        control: &SpacePlacements<'_>,
    ) -> Result<SpaceCreateReceipt, SpaceRegistrationError> {
        initialize(
            self,
            staged,
            namespace,
            catalog,
            cache_bytes,
            control,
            |_| Ok(()),
        )
    }
}

/// The four owners of one staged generation, each consumed from a different
/// holder and proven here to name the same generation: the file paths, the
/// exclusively created records, the key snapshot and the control reservation.
///
/// A set that does not name one generation describes no space that can be
/// created, so it is refused at construction rather than carried into
/// initialization. Holding one is the proof; initialization does not re-check.
pub struct StagedGeneration<'paths> {
    paths: &'paths SpaceGenerationPaths,
    records: NewSpaceRecords,
    snapshot: GenerationKeySnapshot,
    reserved: SpacePlacement,
}

impl<'paths> StagedGeneration<'paths> {
    /// # Errors
    /// `WrongGeneration` unless all four name the same generation. The
    /// consumed records and snapshot are dropped with the refusal; neither is
    /// reusable.
    pub fn new(
        paths: &'paths SpaceGenerationPaths,
        records: NewSpaceRecords,
        snapshot: GenerationKeySnapshot,
        reserved: SpacePlacement,
    ) -> Result<Self, SpaceRegistrationError> {
        if reserved.intent().identity() != paths.identity()
            || records.identity() != paths.identity()
            || snapshot.identity() != paths.identity()
        {
            return Err(SpaceRegistrationError::WrongGeneration);
        }
        Ok(Self {
            paths,
            records,
            snapshot,
            reserved,
        })
    }
}

fn canonical_digest(
    namespace: NamespaceUuid,
    space: SpaceId,
    label: &str,
    metadata: Option<&[u8]>,
    extraction: ExtractionMode,
) -> Result<[u8; 32], SpaceRegistrationError> {
    let bytes = label.len().checked_add(metadata.map_or(0, <[u8]>::len));
    if !bytes.is_some_and(|bytes| bytes <= brain_protocol::MAX_PAYLOAD_BYTES) {
        return Err(SpaceRegistrationError::InputTooLarge);
    }
    let mut hash = blake3::Hasher::new();
    hash.update(DIGEST_DOMAIN);
    hash.update(namespace.as_bytes());
    hash.update(space.0.as_bytes());
    hash.update(&(label.len() as u64).to_le_bytes());
    hash.update(label.as_bytes());
    match metadata {
        None => {
            hash.update(&[0]);
        }
        Some(bytes) => {
            hash.update(&[1]);
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
    }
    hash.update(&[match extraction {
        ExtractionMode::Enabled => 0,
        ExtractionMode::Disabled => 1,
    }]);
    Ok(*hash.finalize().as_bytes())
}

/// Positive owned first-create result. Constructed only after the registration
/// transaction commits and its exact row and receipt read back successfully.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceCreateReceipt {
    identity: SpaceIdentity,
    request_id: [u8; 16],
    digest: [u8; 32],
    created_at_unix_nanos: u64,
}

impl SpaceCreateReceipt {
    fn from_intent(intent: CreatePlacement) -> Self {
        Self {
            identity: intent.identity(),
            request_id: intent.request_id(),
            digest: intent.request_digest(),
            created_at_unix_nanos: intent.created_at_unix_nanos(),
        }
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    #[must_use]
    pub fn request_id(&self) -> [u8; 16] {
        self.request_id
    }
    #[must_use]
    pub fn request_digest(&self) -> [u8; 32] {
        self.digest
    }
    #[must_use]
    pub fn created_at_unix_nanos(&self) -> u64 {
        self.created_at_unix_nanos
    }
    #[must_use]
    pub fn created(&self) -> bool {
        true
    }

    #[must_use]
    pub fn to_bytes(self) -> [u8; RECEIPT_LENGTH] {
        let mut bytes = [0; RECEIPT_LENGTH];
        bytes[0] = 1; // first-create result, never an existing-space retry
        bytes[1..17].copy_from_slice(self.identity.namespace().as_bytes());
        bytes[17..33].copy_from_slice(self.identity.space().0.as_bytes());
        bytes[33..49].copy_from_slice(self.identity.generation().as_bytes());
        bytes[49..65].copy_from_slice(&self.request_id);
        bytes[65..97].copy_from_slice(&self.digest);
        bytes[97..].copy_from_slice(&self.created_at_unix_nanos.to_le_bytes());
        bytes
    }

    /// Creates the receipt table, so a read transaction finds it in records
    /// that hold no registration yet.
    pub fn materialize_table(txn: &WriteTransaction) -> Result<(), redb::TableError> {
        txn.open_table(RECEIPTS)?;
        Ok(())
    }

    pub fn require_exact(&self, bytes: &[u8]) -> Result<(), SpaceRegistrationError> {
        if bytes.len() != RECEIPT_LENGTH {
            return Err(SpaceRegistrationError::ReceiptFormat);
        }
        if bytes != self.to_bytes().as_slice() {
            return Err(SpaceRegistrationError::ReceiptMismatch);
        }
        Ok(())
    }
}

fn initialize(
    request: StagedSpaceRegistration,
    staged: StagedGeneration<'_>,
    namespace: NamespaceId,
    catalog: &NamespaceCatalog,
    cache_bytes: NonZeroUsize,
    control: &SpacePlacements<'_>,
    before_commit: impl FnOnce(&WriteTransaction) -> Result<(), SpaceRegistrationError>,
) -> Result<SpaceCreateReceipt, SpaceRegistrationError> {
    let StagedGeneration {
        paths,
        records,
        snapshot,
        reserved,
    } = staged;
    let evidence = require_initializing(reserved, control)?;
    if request.reservation(paths.identity())? != reserved.intent() {
        return Err(SpaceRegistrationError::RequestMismatch);
    }
    require_locator(paths, namespace, catalog)?;
    require_evidence(evidence, records.file_identity(), snapshot.binding())?;
    let db = MetadataDb::create_staged_space_records(paths, records, snapshot, cache_bytes)?;
    let result = register(&db, request, reserved.intent(), namespace, before_commit);
    drop(db); // all engine close work precedes any owned successful receipt
    result
}

fn require_initializing(
    initializing: SpacePlacement,
    control: &SpacePlacements<'_>,
) -> Result<RecordsEvidence, SpaceRegistrationError> {
    let PlacementState::Initializing(evidence) = initializing.state() else {
        return Err(SpaceRegistrationError::NotInitializing);
    };
    if control.lookup(initializing.intent().identity().space())? != Some(initializing) {
        return Err(SpaceRegistrationError::AttestationNotCurrent);
    }
    Ok(evidence)
}

fn require_evidence(
    evidence: RecordsEvidence,
    file: GenerationFileIdentity,
    binding: brain_crypto::GenerationBindingId,
) -> Result<(), SpaceRegistrationError> {
    if evidence.key_binding() != *binding.as_bytes()
        || evidence.device() != file.device()
        || evidence.inode() != file.inode()
    {
        return Err(SpaceRegistrationError::AttestationEvidenceMismatch);
    }
    Ok(())
}

fn require_locator(
    paths: &SpaceGenerationPaths,
    namespace: NamespaceId,
    catalog: &NamespaceCatalog,
) -> Result<(), SpaceRegistrationError> {
    let locator_matches = catalog.lookup(namespace).is_some_and(|namespace_paths| {
        SpaceGenerationPaths::new(catalog.shard_root(), &namespace_paths, paths.identity())
            .is_ok_and(|expected| expected.staged_root() == paths.staged_root())
    });
    if !locator_matches {
        return Err(SpaceRegistrationError::LocatorMismatch);
    }
    Ok(())
}

fn register(
    db: &MetadataDb,
    request: StagedSpaceRegistration,
    intent: CreatePlacement,
    namespace: NamespaceId,
    before_commit: impl FnOnce(&WriteTransaction) -> Result<(), SpaceRegistrationError>,
) -> Result<SpaceCreateReceipt, SpaceRegistrationError> {
    let receipt = SpaceCreateReceipt::from_intent(intent);
    let row = SpaceMetadata::new(
        request.created_at_unix_nanos,
        request.label,
        request.metadata,
    )
    .with_extraction(request.extraction);
    let identity = intent.identity();
    let space_bytes = *identity.space().0.as_bytes();
    let key = space_key(namespace.raw(), space_bytes);
    let mut txn = db.write_txn()?;
    txn.set_durability(Durability::Immediate)?;
    {
        let mut spaces = txn.open_table(SPACES_TABLE)?;
        let mut receipts = txn.open_table(RECEIPTS)?;
        if spaces.get(&key)?.is_some() || receipts.get(&receipt.request_id)?.is_some() {
            return Err(SpaceRegistrationError::AlreadyRegistered);
        }
        spaces.insert(&key, &row)?;
        receipts.insert(&receipt.request_id, receipt.to_bytes().as_slice())?;
    }
    crate::space_settlement::initialize_settlement(&txn)?;
    initialize_empty_derived_stats(
        &txn,
        RowScope::from_bytes(namespace.raw(), space_bytes),
        identity,
    )?;
    before_commit(&txn)?;
    txn.commit()?;
    {
        let txn = db.read_txn()?;
        if registry::space_get(
            &txn,
            namespace.raw(),
            *receipt.identity.space().0.as_bytes(),
        )? != Some(row)
        {
            return Err(SpaceRegistrationError::MissingResult);
        }
        let receipts = txn.open_table(RECEIPTS)?;
        let stored = receipts
            .get(&receipt.request_id)?
            .ok_or(SpaceRegistrationError::MissingResult)?;
        receipt.require_exact(stored.value())?;
    }
    Ok(receipt)
}

/// Internal read-only registration evidence for one exact generation inode.
/// The pin preserves the verified inode; it is not an ongoing placement/key
/// lease or protection against in-place mutation. The coordinator must retain
/// exclusive lifecycle/custody ownership through any later publication.
#[derive(Debug)]
pub struct VerifiedRegistration {
    intent: CreatePlacement,
    paths: SpaceGenerationPaths,
    pin: PinnedSpaceGeneration,
    binding: brain_crypto::GenerationBindingId,
    receipt: SpaceCreateReceipt,
}

impl VerifiedRegistration {
    #[must_use]
    pub fn intent(&self) -> CreatePlacement {
        self.intent
    }
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.pin.identity()
    }
    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.pin.file_identity()
    }
    #[must_use]
    pub fn binding(&self) -> brain_crypto::GenerationBindingId {
        self.binding
    }
    #[must_use]
    pub fn receipt(&self) -> SpaceCreateReceipt {
        self.receipt
    }
    #[must_use]
    pub fn matches_paths(&self, paths: &SpaceGenerationPaths) -> bool {
        self.identity() == paths.identity() && self.paths.staged_root() == paths.staged_root()
    }
}

/// Phase-specific staged proof; the common verifier is private to this module tree.
#[derive(Debug)]
pub struct VerifiedStagedRegistration {
    checked: VerifiedRegistration,
}

impl VerifiedStagedRegistration {
    #[must_use]
    pub fn intent(&self) -> CreatePlacement {
        self.checked.intent()
    }
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.checked.identity()
    }
    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.checked.file_identity()
    }
    #[must_use]
    pub fn binding(&self) -> brain_crypto::GenerationBindingId {
        self.checked.binding()
    }
    #[must_use]
    pub fn receipt(&self) -> SpaceCreateReceipt {
        self.checked.receipt()
    }
    #[must_use]
    pub fn matches_paths(&self, paths: &SpaceGenerationPaths) -> bool {
        self.checked.matches_paths(paths)
    }
}

/// Inspect only the exact attested staged inode, without repair, create or final-location
/// fallback. Caller supplies its uninterrupted exclusive lifecycle/custody lease;
/// even the Initializing and key snapshots alone do not confer that authority.
pub fn verify_staged_registration(
    paths: &SpaceGenerationPaths,
    reserved: SpacePlacement,
    namespace: NamespaceId,
    catalog: &NamespaceCatalog,
    snapshot: GenerationKeySnapshot,
    cache_bytes: NonZeroUsize,
    control: &SpacePlacements<'_>,
) -> Result<VerifiedStagedRegistration, SpaceRegistrationError> {
    let evidence = require_initializing(reserved, control)?;
    if reserved.intent().identity() != paths.identity() || snapshot.identity() != paths.identity() {
        return Err(SpaceRegistrationError::WrongGeneration);
    }
    if evidence.key_binding() != *snapshot.binding().as_bytes() {
        return Err(SpaceRegistrationError::AttestationEvidenceMismatch);
    }
    require_locator(paths, namespace, catalog)?;
    let pin = PinnedSpaceGeneration::open_staged(paths).map_err(SpaceRecordsError::from)?;
    require_evidence(evidence, pin.file_identity(), snapshot.binding())?;
    let checked = verify_pinned_registration(
        paths,
        reserved.intent(),
        namespace,
        catalog,
        snapshot,
        pin,
        cache_bytes,
    )?;
    Ok(VerifiedStagedRegistration { checked })
}

/// Internal shared staged/final proof. Its caller selects the exact location
/// using typed descriptor operations and validates any persisted inode first.
pub fn verify_pinned_registration(
    paths: &SpaceGenerationPaths,
    intent: CreatePlacement,
    namespace: NamespaceId,
    catalog: &NamespaceCatalog,
    snapshot: GenerationKeySnapshot,
    pin: PinnedSpaceGeneration,
    cache_bytes: NonZeroUsize,
) -> Result<VerifiedRegistration, SpaceRegistrationError> {
    if intent.identity() != paths.identity()
        || snapshot.identity() != paths.identity()
        || pin.identity() != paths.identity()
    {
        return Err(SpaceRegistrationError::WrongGeneration);
    }
    require_locator(paths, namespace, catalog)?;
    let binding = snapshot.binding();
    let owner = SpaceRecordsOwnerRecord::from_snapshot(snapshot);
    let receipt = verify_registration_read_only(&pin, &owner, intent, namespace, cache_bytes)?;
    // Construct the positive type only after all checks and engine guards close.
    Ok(VerifiedRegistration {
        intent,
        paths: paths.clone(),
        pin,
        binding,
        receipt,
    })
}

/// Internal concrete read boundary; every engine guard closes before return.
pub fn verify_registration_read_only(
    pin: &PinnedSpaceGeneration,
    owner: &SpaceRecordsOwnerRecord,
    intent: CreatePlacement,
    namespace: NamespaceId,
    cache_bytes: NonZeroUsize,
) -> Result<SpaceCreateReceipt, SpaceRegistrationError> {
    let mut builder = Database::builder();
    builder
        .set_cache_size(cache_bytes.get())
        .set_repair_callback(|repair| repair.abort());
    let reader = builder
        .open_read_only(pin.records_path())
        .map_err(engine_error)?;
    let result = {
        let txn = reader.begin_read()?;
        validate_registration_transaction(&txn, owner, intent, namespace)
    };
    drop(reader);
    result
}

/// One policy for exact owner, initial receipt and fresh scoped row.
/// Private module-tree seam; no transaction is exposed through the facade.
pub fn validate_registration_transaction(
    txn: &redb::ReadTransaction,
    owner: &SpaceRecordsOwnerRecord,
    intent: CreatePlacement,
    namespace: NamespaceId,
) -> Result<SpaceCreateReceipt, SpaceRegistrationError> {
    let (receipt, row) = read_active_registration_transaction(txn, owner, intent, namespace)?;
    let digest = canonical_digest(
        intent.identity().namespace(),
        intent.identity().space(),
        &row.space_string,
        row.metadata.as_deref(),
        row.extraction,
    )?;
    if digest != intent.request_digest()
        || row.last_active_unix_nanos != intent.created_at_unix_nanos()
        || row.memory_count != 0
        || row.tombstone_count != 0
        || row.session_count != 0
        || row.activity != SpaceActivity::Active
    {
        return Err(SpaceRegistrationError::RowMismatch);
    }
    Ok(receipt)
}

/// The receipt remains immutable while the scoped registry row may evolve.
/// Owner, receipt and row are read from the same snapshot.
pub fn read_active_registration_transaction(
    txn: &redb::ReadTransaction,
    owner: &SpaceRecordsOwnerRecord,
    intent: CreatePlacement,
    namespace: NamespaceId,
) -> Result<(SpaceCreateReceipt, SpaceMetadata), SpaceRegistrationError> {
    let receipt = SpaceCreateReceipt::from_intent(intent);
    validate_space_records_transaction(txn, owner)?;
    let receipts = txn.open_table(RECEIPTS)?;
    let stored = receipts
        .get(&intent.request_id())?
        .ok_or(SpaceRegistrationError::MissingResult)?;
    receipt.require_exact(stored.value())?;
    let row = registry::space_get(
        txn,
        namespace.raw(),
        *intent.identity().space().0.as_bytes(),
    )?
    .ok_or(SpaceRegistrationError::MissingResult)?;
    if row.created_at_unix_nanos != intent.created_at_unix_nanos() {
        return Err(SpaceRegistrationError::RowMismatch);
    }
    Ok((receipt, row))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space_stats::{
        DerivedReadiness, RedbSpaceStats, SpaceCounts, StatsAnswer, StatsProvider,
        SPACE_STATS_TABLE,
    };
    use crate::{GenerationRootKeys, ReservePlacement, SpacePlacements};
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_storage::{NewSpaceStage, SpaceStage};
    use redb::{Database, ReadableDatabase, ReadableTableMetadata};
    use std::{fs, num::NonZeroU64, sync::Arc};
    use tempfile::TempDir;
    use uuid::Uuid;

    const LOCAL: u32 = 7;

    struct Fixture {
        _root: TempDir,
        catalog: Arc<NamespaceCatalog>,
        paths: SpaceGenerationPaths,
        control: Database,
        reserved: SpacePlacement,
        records: NewSpaceRecords,
        snapshot: GenerationKeySnapshot,
        stage: SpaceStage,
        ring: KeyRing,
        signer: LogSigner,
        replica: Arc<MemoryReplica>,
    }

    impl Fixture {
        fn new() -> Self {
            Self::new_with_metadata(Some(vec![0, 255]))
        }

        fn new_with_metadata(metadata: Option<Vec<u8>>) -> Self {
            Self::new_with_options(metadata, ExtractionMode::Enabled)
        }

        fn new_with_options(metadata: Option<Vec<u8>>, extraction: ExtractionMode) -> Self {
            let root = tempfile::tempdir().unwrap();
            let catalog =
                NamespaceCatalog::reconcile(root.path(), &[(LOCAL, "fixture".into())]).unwrap();
            let namespace = catalog.lookup(NamespaceId::from(LOCAL)).unwrap();
            let identity = SpaceIdentity::new(
                namespace.uuid(),
                SpaceId(Uuid::from_bytes([2; 16])),
                Uuid::from_bytes([3; 16]),
            )
            .unwrap();
            let paths = SpaceGenerationPaths::new(root.path(), &namespace, identity).unwrap();
            fs::create_dir_all(paths.namespace_root()).unwrap();
            let control = Database::create(root.path().join("control.redb")).unwrap();
            let repo =
                SpacePlacements::new(&control, namespace.uuid(), NonZeroU64::new(1).unwrap())
                    .unwrap();
            repo.initialize().unwrap();
            let intent = StagedSpaceRegistration::new(
                identity.namespace(),
                identity.space(),
                [4; 16],
                55,
                "first".into(),
                metadata,
            )
            .unwrap()
            .with_extraction(extraction)
            .unwrap()
            .reservation(identity)
            .unwrap();
            let ReservePlacement::Reserved(reserved) = repo.reserve(intent).unwrap() else {
                panic!("fresh fixture")
            };
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            let signer = LogSigner::generate().unwrap();
            let replica = Arc::new(MemoryReplica::new());
            let mut custody = GenerationKeystore::create(
                &root.path().join("custody"),
                Arc::clone(&replica),
                signer.verifier(),
            )
            .unwrap();
            let snapshot = GenerationRootKeys::new(identity, &mut custody, &ring)
                .unwrap()
                .mint_root()
                .unwrap();
            drop(custody);
            let (stage, records) = NewSpaceStage::create(&paths).unwrap().into_parts().unwrap();
            let file = records.file_identity();
            let evidence =
                RecordsEvidence::new(*snapshot.binding().as_bytes(), file.device(), file.inode())
                    .unwrap();
            let reserved = repo
                .attest_initializing(reserved.intent(), evidence)
                .unwrap();
            Self {
                _root: root,
                catalog,
                paths,
                control,
                reserved,
                records,
                snapshot,
                stage,
                ring,
                signer,
                replica,
            }
        }

        fn snapshot(&self) -> GenerationKeySnapshot {
            let mut custody = GenerationKeystore::open_existing(
                &self._root.path().join("custody"),
                Arc::clone(&self.replica),
                self.signer.verifier(),
            )
            .unwrap();
            match crate::GenerationRootKeys::new(self.paths.identity(), &mut custody, &self.ring)
                .unwrap()
                .lookup_existing()
                .unwrap()
            {
                crate::GenerationKeyState::Live(snapshot) => snapshot,
                _ => panic!("fixture root must stay live"),
            }
        }
    }

    fn request(identity: SpaceIdentity) -> StagedSpaceRegistration {
        StagedSpaceRegistration::new(
            identity.namespace(),
            identity.space(),
            [4; 16],
            55,
            "first".into(),
            Some(vec![0, 255]),
        )
        .unwrap()
    }

    fn cache() -> NonZeroUsize {
        NonZeroUsize::new(1024 * 1024).unwrap()
    }

    fn assert_absent(paths: &SpaceGenerationPaths) {
        let reader = Database::builder()
            .open_read_only(paths.staged_records())
            .unwrap();
        let txn = reader.begin_read().unwrap();
        assert!(
            registry::space_get(&txn, LOCAL, *paths.identity().space().0.as_bytes())
                .unwrap()
                .is_none()
        );
        assert!(txn
            .open_table(RECEIPTS)
            .unwrap()
            .get(&[4; 16])
            .unwrap()
            .is_none());
    }

    #[test]
    fn staged_registration_digest_covers_extraction_mode() {
        let fixture = Fixture::new_with_options(Some(vec![0, 255]), ExtractionMode::Disabled);
        let identity = fixture.paths.identity();
        let enabled = request(identity);
        let enabled_digest = enabled.digest();
        let disabled = enabled.with_extraction(ExtractionMode::Disabled).unwrap();
        assert_ne!(enabled_digest, disabled.digest());
        let control = SpacePlacements::new(
            &fixture.control,
            identity.namespace(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        let snapshot = fixture.snapshot();
        disabled
            .initialize(
                StagedGeneration::new(
                    &fixture.paths,
                    fixture.records,
                    fixture.snapshot,
                    fixture.reserved,
                )
                .unwrap(),
                NamespaceId::from(LOCAL),
                &fixture.catalog,
                cache(),
                &control,
            )
            .unwrap();
        drop(fixture.stage);

        verify_staged_registration(
            &fixture.paths,
            fixture.reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            snapshot,
            cache(),
            &control,
        )
        .unwrap();
        let reader = Database::builder()
            .open_read_only(fixture.paths.staged_records())
            .unwrap();
        let txn = reader.begin_read().unwrap();
        let row = registry::space_get(&txn, LOCAL, *identity.space().0.as_bytes())
            .unwrap()
            .unwrap();
        assert_eq!(row.extraction, ExtractionMode::Disabled);
    }

    #[test]
    fn precommit_abort_closes_engine_and_publishes_neither_row_nor_receipt() {
        let fixture = Fixture::new();
        let identity = fixture.paths.identity();
        let outcome = initialize(
            request(identity),
            StagedGeneration::new(
                &fixture.paths,
                fixture.records,
                fixture.snapshot,
                fixture.reserved,
            )
            .unwrap(),
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            cache(),
            &SpacePlacements::new(
                &fixture.control,
                fixture.paths.identity().namespace(),
                NonZeroU64::new(1).unwrap(),
            )
            .unwrap(),
            |txn| {
                let row = txn
                    .open_table(SPACES_TABLE)?
                    .get(&space_key(LOCAL, *identity.space().0.as_bytes()))?
                    .unwrap()
                    .value();
                assert_eq!(
                    row,
                    SpaceMetadata::new(55, "first".into(), Some(vec![0, 255]))
                );
                assert!(txn.open_table(RECEIPTS)?.get(&[4; 16])?.is_some());
                Err(SpaceRegistrationError::InjectedAbort)
            },
        );
        assert!(matches!(
            outcome,
            Err(SpaceRegistrationError::InjectedAbort)
        ));
        assert_absent(&fixture.paths);
        let repo = SpacePlacements::new(
            &fixture.control,
            identity.namespace(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        assert_eq!(
            repo.lookup(identity.space()).unwrap(),
            Some(fixture.reserved)
        );
        assert!(!fixture.paths.root().exists());
        assert!(matches!(
            NewSpaceStage::create(&fixture.paths),
            Err(brain_storage::GenerationIoError::Conflict)
        ));
        drop(fixture.stage.sync_and_pin().unwrap());
    }

    #[test]
    fn memories_space_init_derived_stats_ready() {
        for abort in [false, true] {
            let fixture = Fixture::new();
            let identity = fixture.paths.identity();
            let scope = RowScope::from_bytes(LOCAL, *identity.space().0.as_bytes());
            let control = SpacePlacements::new(
                &fixture.control,
                identity.namespace(),
                NonZeroU64::new(1).unwrap(),
            )
            .unwrap();
            let result = initialize(
                request(identity),
                StagedGeneration::new(
                    &fixture.paths,
                    fixture.records,
                    fixture.snapshot,
                    fixture.reserved,
                )
                .unwrap(),
                NamespaceId::from(LOCAL),
                &fixture.catalog,
                cache(),
                &control,
                |txn| {
                    if abort {
                        assert_eq!(txn.open_table(SPACE_STATS_TABLE)?.len()?, 1);
                        return Err(SpaceRegistrationError::InjectedAbort);
                    }
                    Ok(())
                },
            );
            let reader = Database::builder()
                .open_read_only(fixture.paths.staged_records())
                .unwrap();
            let txn = reader.begin_read().unwrap();
            let stats = RedbSpaceStats::new(&txn, scope);
            let readiness = stats.derived_readiness(identity.generation()).unwrap();
            if abort {
                assert!(matches!(result, Err(SpaceRegistrationError::InjectedAbort)));
                assert_eq!(readiness, DerivedReadiness::Unpublished);
                assert!(txn
                    .open_table(SPACE_STATS_TABLE)
                    .unwrap()
                    .is_empty()
                    .unwrap());
                drop(txn);
                drop(reader);
                assert_absent(&fixture.paths);
            } else {
                result.unwrap();
                assert_eq!(readiness, DerivedReadiness::Published { watermark: 0 });
                assert_eq!(stats.counts().unwrap(), SpaceCounts::default());
                assert_eq!(stats.statements().unwrap(), StatsAnswer::Exact(0));
            }
        }
    }

    #[test]
    fn a_private_second_registration_never_overwrites_the_initial_result() {
        let fixture = Fixture::new();
        let identity = fixture.paths.identity();
        let db = MetadataDb::create_staged_space_records(
            &fixture.paths,
            fixture.records,
            fixture.snapshot,
            cache(),
        )
        .unwrap();
        let first = register(
            &db,
            request(identity),
            fixture.reserved.intent(),
            NamespaceId::from(LOCAL),
            |_| Ok(()),
        )
        .unwrap();
        assert!(matches!(
            register(
                &db,
                request(identity),
                fixture.reserved.intent(),
                NamespaceId::from(LOCAL),
                |_| Ok(())
            ),
            Err(SpaceRegistrationError::AlreadyRegistered)
        ));
        let txn = db.read_txn().unwrap();
        assert_eq!(
            registry::space_get(&txn, LOCAL, *identity.space().0.as_bytes()).unwrap(),
            Some(SpaceMetadata::new(55, "first".into(), Some(vec![0, 255])))
        );
        first
            .require_exact(
                txn.open_table(RECEIPTS)
                    .unwrap()
                    .get(&[4; 16])
                    .unwrap()
                    .unwrap()
                    .value(),
            )
            .unwrap();
        drop(txn);
        drop(db);
        drop(fixture.stage);
    }

    // Sole mutation seam: owned unit fixtures only, no public fault controls.
    fn mutate_closed_stage(
        paths: &SpaceGenerationPaths,
        change: impl FnOnce(&WriteTransaction) -> Result<(), SpaceRegistrationError>,
    ) {
        let db = Database::builder()
            .set_cache_size(cache().get())
            .open(paths.staged_records())
            .unwrap();
        let txn = db.begin_write().unwrap();
        change(&txn).unwrap();
        txn.commit().unwrap();
        drop(db);
    }

    #[derive(Clone, Copy, Debug)]
    enum Fault {
        MissingOwner,
        OwnerChanged,
        MissingReceipt,
        ReceiptShort,
        ReceiptScope,
        ReceiptDigest,
        ReceiptCreated,
        MissingRow,
        Label,
        Metadata,
        NoneToEmpty,
        CreatedAt,
        LastActive,
        Memory,
        Tombstones,
        Sessions,
        Activity,
    }

    #[test]
    fn staged_verifier_refuses_changed_owner_receipt_or_row_without_mutating_files() {
        use super::super::space_records::{OWNER_KEY, OWNER_TABLE};
        for fault in [
            Fault::MissingOwner,
            Fault::OwnerChanged,
            Fault::MissingReceipt,
            Fault::ReceiptShort,
            Fault::ReceiptScope,
            Fault::ReceiptDigest,
            Fault::ReceiptCreated,
            Fault::MissingRow,
            Fault::Label,
            Fault::Metadata,
            Fault::NoneToEmpty,
            Fault::CreatedAt,
            Fault::LastActive,
            Fault::Memory,
            Fault::Tombstones,
            Fault::Sessions,
            Fault::Activity,
        ] {
            let fixture = if matches!(fault, Fault::NoneToEmpty) {
                Fixture::new_with_metadata(None)
            } else {
                Fixture::new()
            };
            let snapshot = fixture.snapshot();
            let identity = fixture.paths.identity();
            let input = StagedSpaceRegistration::new(
                identity.namespace(),
                identity.space(),
                [4; 16],
                55,
                "first".into(),
                if matches!(fault, Fault::NoneToEmpty) {
                    None
                } else {
                    Some(vec![0, 255])
                },
            )
            .unwrap();
            input
                .initialize(
                    StagedGeneration::new(
                        &fixture.paths,
                        fixture.records,
                        fixture.snapshot,
                        fixture.reserved,
                    )
                    .unwrap(),
                    NamespaceId::from(LOCAL),
                    &fixture.catalog,
                    cache(),
                    &SpacePlacements::new(
                        &fixture.control,
                        fixture.paths.identity().namespace(),
                        NonZeroU64::new(1).unwrap(),
                    )
                    .unwrap(),
                )
                .unwrap();
            drop(fixture.stage);
            mutate_closed_stage(&fixture.paths, |txn| {
                match fault {
                    Fault::MissingOwner => {
                        txn.open_table(OWNER_TABLE)?.remove(OWNER_KEY)?;
                    }
                    Fault::OwnerChanged => {
                        let mut table = txn.open_table(OWNER_TABLE)?;
                        let mut bytes = table.get(OWNER_KEY)?.unwrap().value().to_vec();
                        bytes[48] ^= 1;
                        table.insert(OWNER_KEY, bytes.as_slice())?;
                    }
                    Fault::MissingReceipt => {
                        txn.open_table(RECEIPTS)?.remove(&[4; 16])?;
                    }
                    Fault::ReceiptShort
                    | Fault::ReceiptScope
                    | Fault::ReceiptDigest
                    | Fault::ReceiptCreated => {
                        let mut table = txn.open_table(RECEIPTS)?;
                        let mut bytes = table.get(&[4; 16])?.unwrap().value().to_vec();
                        match fault {
                            Fault::ReceiptShort => {
                                bytes.pop();
                            }
                            Fault::ReceiptScope => bytes[1] ^= 1,
                            Fault::ReceiptDigest => bytes[65] ^= 1,
                            Fault::ReceiptCreated => bytes[0] = 0,
                            _ => unreachable!(),
                        }
                        table.insert(&[4; 16], bytes.as_slice())?;
                    }
                    _ => {
                        let mut table = txn.open_table(SPACES_TABLE)?;
                        let key = space_key(LOCAL, *identity.space().0.as_bytes());
                        if matches!(fault, Fault::MissingRow) {
                            table.remove(&key)?;
                        } else {
                            let mut row = table.get(&key)?.unwrap().value();
                            match fault {
                                Fault::Label => row.space_string.push('x'),
                                Fault::Metadata => row.metadata = Some(vec![255]),
                                Fault::NoneToEmpty => row.metadata = Some(vec![]),
                                Fault::CreatedAt => row.created_at_unix_nanos += 1,
                                Fault::LastActive => row.last_active_unix_nanos += 1,
                                Fault::Memory => row.memory_count = 1,
                                Fault::Tombstones => row.tombstone_count = 1,
                                Fault::Sessions => row.session_count = 1,
                                Fault::Activity => row.activity = SpaceActivity::Inactive,
                                _ => unreachable!(),
                            }
                            table.insert(&key, &row)?;
                        }
                    }
                }
                Ok(())
            });
            let before = [
                fs::read(fixture.paths.staged_records()).unwrap(),
                fs::read(fixture.paths.staged_publication_record()).unwrap(),
                fs::read(fixture._root.path().join("control.redb")).unwrap(),
            ];
            let result = verify_staged_registration(
                &fixture.paths,
                fixture.reserved,
                NamespaceId::from(LOCAL),
                &fixture.catalog,
                snapshot,
                cache(),
                &SpacePlacements::new(
                    &fixture.control,
                    fixture.paths.identity().namespace(),
                    NonZeroU64::new(1).unwrap(),
                )
                .unwrap(),
            );
            match fault {
                Fault::MissingOwner => assert!(matches!(
                    result,
                    Err(SpaceRegistrationError::Records(
                        SpaceRecordsError::MissingOwnerRecord
                    ))
                )),
                Fault::OwnerChanged => assert!(matches!(
                    result,
                    Err(SpaceRegistrationError::Records(
                        SpaceRecordsError::OwnerRecordMismatch
                    ))
                )),
                Fault::MissingReceipt | Fault::MissingRow => {
                    assert!(matches!(result, Err(SpaceRegistrationError::MissingResult)))
                }
                Fault::ReceiptShort => {
                    assert!(matches!(result, Err(SpaceRegistrationError::ReceiptFormat)))
                }
                Fault::ReceiptScope | Fault::ReceiptDigest | Fault::ReceiptCreated => assert!(
                    matches!(result, Err(SpaceRegistrationError::ReceiptMismatch))
                ),
                _ => assert!(matches!(result, Err(SpaceRegistrationError::RowMismatch))),
            }
            assert_eq!(
                fs::read(fixture.paths.staged_records()).unwrap(),
                before[0],
                "{fault:?}"
            );
            assert_eq!(
                fs::read(fixture.paths.staged_publication_record()).unwrap(),
                before[1],
                "{fault:?}"
            );
            assert_eq!(
                fs::read(fixture._root.path().join("control.redb")).unwrap(),
                before[2],
                "{fault:?}"
            );
            assert!(!fixture.paths.root().exists());
        }
    }

    #[test]
    fn dirty_staged_file_is_refused_after_exited_child_without_repair() {
        const CHILD_PATH: &str = "BRAIN_TEST_STAGED_REGISTRATION_DIRTY_PATH";
        if let Some(path) = std::env::var_os(CHILD_PATH) {
            let db = Database::builder()
                .set_cache_size(cache().get())
                .open(path)
                .unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(RECEIPTS).unwrap();
                let mut bytes = table.get(&[4; 16]).unwrap().unwrap().value().to_vec();
                bytes[1] ^= 1;
                table.insert(&[4; 16], bytes.as_slice()).unwrap();
            }
            txn.commit().unwrap();
            std::process::exit(42); // keep writer alive: deliberately skip clean Drop
        }
        let fixture = Fixture::new();
        let snapshot = fixture.snapshot();
        request(fixture.paths.identity())
            .initialize(
                StagedGeneration::new(
                    &fixture.paths,
                    fixture.records,
                    fixture.snapshot,
                    fixture.reserved,
                )
                .unwrap(),
                NamespaceId::from(LOCAL),
                &fixture.catalog,
                cache(),
                &SpacePlacements::new(
                    &fixture.control,
                    fixture.paths.identity().namespace(),
                    NonZeroU64::new(1).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        drop(fixture.stage);
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact","db::space_registration::tests::dirty_staged_file_is_refused_after_exited_child_without_repair"])
            .env(CHILD_PATH,fixture.paths.staged_records()).status().unwrap();
        assert_eq!(child.code(), Some(42));
        let before = [
            fs::read(fixture.paths.staged_records()).unwrap(),
            fs::read(fixture.paths.staged_publication_record()).unwrap(),
            fs::read(fixture._root.path().join("control.redb")).unwrap(),
        ];
        assert!(matches!(
            verify_staged_registration(
                &fixture.paths,
                fixture.reserved,
                NamespaceId::from(LOCAL),
                &fixture.catalog,
                snapshot,
                cache(),
                &SpacePlacements::new(
                    &fixture.control,
                    fixture.paths.identity().namespace(),
                    NonZeroU64::new(1).unwrap()
                )
                .unwrap(),
            ),
            Err(SpaceRegistrationError::Records(
                SpaceRecordsError::RepairRequired
            ))
        ));
        assert_eq!(fs::read(fixture.paths.staged_records()).unwrap(), before[0]);
        assert_eq!(
            fs::read(fixture.paths.staged_publication_record()).unwrap(),
            before[1]
        );
        assert_eq!(
            fs::read(fixture._root.path().join("control.redb")).unwrap(),
            before[2]
        );
        assert!(!fixture.paths.root().exists());
    }

    #[test]
    fn space_registration_receipt_table_is_empty_on_a_fresh_store() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let txn = db.read_txn().unwrap();
        let receipts = txn.open_table(RECEIPTS).unwrap();
        assert!(receipts.get(&[4; 16]).unwrap().is_none());
    }
}
