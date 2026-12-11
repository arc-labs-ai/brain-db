//! Blocking first-create and pending publication on one admitted control/custody
//! owner. No active data hydration, incomplete-stage adoption or runtime wiring.

use std::num::{NonZeroU64, NonZeroUsize};

use brain_core::{NamespaceId, SpaceId};
use brain_crypto::{
    GenerationBindingId, GenerationInputError, GenerationKeystore, KeyRing, WriteOnceReplica,
};
use brain_storage::{
    publish_space_generation, GenerationFileIdentity, GenerationIoError, GenerationPublication,
    NamespaceCatalog, NamespacePaths, NewSpaceStage, PinnedSpaceGeneration, SpaceGenerationPaths,
    SpaceIdentity,
};

use super::space_records::{AttestedStageRecords, StageClassification};
use super::space_registration::{
    verify_pinned_registration, StagedGeneration, VerifiedRegistration,
};
use crate::{
    CreatePlacement, GenerationKeyError, GenerationKeySnapshot, GenerationKeyState,
    GenerationRootKeys, MetadataDb, PlacementError, PlacementState, RecordsEvidence,
    ReservePlacement, SpaceCreateReceipt, SpacePlacement, SpacePlacements, SpaceRegistrationError,
    StagedSpaceRegistration,
};

#[derive(Debug, thiserror::Error)]
pub enum SpacePublicationError {
    #[error("control owner is not at the catalog-bound local namespace locator")]
    ControlLocatorMismatch,
    #[error("effective create request belongs to another durable namespace")]
    RequestNamespaceMismatch,
    #[error("pending placement differs from the exact expected create intent")]
    StalePlacement,
    #[error("publication continuation requires a pending placement")]
    NotPending,
    #[error("bare reservation has no durable initialization evidence")]
    InitializationNotAttested,
    #[error("explicit staged recovery requires current exact Initializing evidence")]
    RecoveryRequiresInitializing,
    #[error("published or staged inode differs from persisted Prepared evidence")]
    FileEvidenceMismatch,
    #[error("the exact pending generation has no existing custody root")]
    KeyAbsent,
    #[error("the exact pending generation custody root was destroyed")]
    KeyDestroyed,
    #[error(transparent)]
    Registration(#[from] SpaceRegistrationError),
    #[error(transparent)]
    Placement(#[from] PlacementError),
    #[error(transparent)]
    Custody(#[from] GenerationKeyError),
    #[error(transparent)]
    Binding(#[from] GenerationInputError),
    #[error(transparent)]
    Generation(#[from] GenerationIoError),
}

/// No active row or receipt hydration is implied by an immutable control result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActiveSpaceRequest {
    OriginalRequest,
    /// An identical request whose Active publication completed previously.
    ReplayedRequest,
    ExistingSpace,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ActiveSpaceProvision {
    placement: SpacePlacement,
    request: ActiveSpaceRequest,
}

impl ActiveSpaceProvision {
    #[must_use]
    pub fn placement(&self) -> SpacePlacement {
        self.placement
    }
    #[must_use]
    pub fn request(&self) -> ActiveSpaceRequest {
        self.request
    }
}

#[derive(Debug)]
pub enum SpaceProvisionOutcome {
    Published(SpaceCreateReceipt),
    /// Another request owns this exact pending generation; no work was started.
    Pending(SpacePlacement),
    /// Current immutable control data only; a separate resident owner must
    /// validate its live generation/receipt and hydrate current registry fields.
    Active(ActiveSpaceProvision),
}

/// Borrows the already-admitted control engine and exclusive custody for this
/// blocking continuation. The caller holds lifecycle admission against other
/// file actors throughout the operation.
/// Construction performs no file open or initialization. Production admission
/// and queue/budget ownership remain later wiring responsibilities.
pub struct SpacePublicationContinuation<'a, R: WriteOnceReplica> {
    placements: SpacePlacements<'a>,
    namespace_paths: NamespacePaths,
    namespace: NamespaceId,
    catalog: &'a NamespaceCatalog,
    custody: &'a mut GenerationKeystore<R>,
    ring: &'a KeyRing,
    cache_bytes: NonZeroUsize,
}

impl<'a, R: WriteOnceReplica> SpacePublicationContinuation<'a, R> {
    pub fn new(
        control: &'a MetadataDb,
        catalog: &'a NamespaceCatalog,
        namespace: NamespaceId,
        custody: &'a mut GenerationKeystore<R>,
        ring: &'a KeyRing,
        cache_bytes: NonZeroUsize,
        pending_limit: NonZeroU64,
    ) -> Result<Self, SpacePublicationError> {
        let namespace_paths = catalog
            .lookup(namespace)
            .filter(|paths| paths.metadata_db() == control.path())
            .ok_or(SpacePublicationError::ControlLocatorMismatch)?;
        let placements = SpacePlacements::new(control.db(), namespace_paths.uuid(), pending_limit)?;
        Ok(Self {
            placements,
            namespace_paths,
            namespace,
            catalog,
            custody,
            ring,
            cache_bytes,
        })
    }

    /// Reserve and initialize only a new winning request. Same-input pending
    /// retries use the durable original generation/time and never gain fresh
    /// descriptor or mint authority, even if a prior attempt never initialized.
    pub fn provision_first(
        &mut self,
        request: StagedSpaceRegistration,
    ) -> Result<SpaceProvisionOutcome, SpacePublicationError> {
        if request.namespace() != self.namespace_paths.uuid() {
            return Err(SpacePublicationError::RequestNamespaceMismatch);
        }
        // Reuse the core's UUIDv7 allocator (also used for owned reclaim tokens).
        // A proposal has no authority until the durable Reserved disposition.
        let identity = SpaceIdentity::new(request.namespace(), request.space(), SpaceId::new().0)
            .map_err(|_| {
            SpacePublicationError::Registration(SpaceRegistrationError::InvalidScope)
        })?;
        let proposed = request.reservation(identity)?;
        match self.placements.reserve(proposed)? {
            ReservePlacement::Reserved(reserved) => {
                let paths = SpaceGenerationPaths::new(
                    self.catalog.shard_root(),
                    &self.namespace_paths,
                    reserved.intent().identity(),
                )
                .map_err(|_| SpacePublicationError::StalePlacement)?;
                // create completes directory/manifest/parent syncs before mint.
                // Any fault leaves Reserved/artifacts, without a retry permit.
                let stage = NewSpaceStage::create(&paths)?;
                let (stage, records) = stage.into_parts()?;
                let snapshot =
                    GenerationRootKeys::new(identity, self.custody, self.ring)?.mint_root()?;
                let file = records.file_identity();
                let evidence = RecordsEvidence::new(
                    *snapshot.binding().as_bytes(),
                    file.device(),
                    file.inode(),
                )?;
                let initializing = self
                    .placements
                    .attest_initializing(reserved.intent(), evidence)?;
                let staged = StagedGeneration::new(&paths, records, snapshot, initializing)?;
                request.initialize(
                    staged,
                    self.namespace,
                    self.catalog,
                    self.cache_bytes,
                    &self.placements,
                )?;
                // Initializer closes its DB; only now sync the owned stage.
                drop(stage.sync_and_pin()?);
                Ok(SpaceProvisionOutcome::Published(
                    self.complete_pending(reserved.intent())?,
                ))
            }
            ReservePlacement::Retry(existing) => match existing.state() {
                PlacementState::Reserved
                | PlacementState::Initializing(_)
                | PlacementState::Prepared(_) => Ok(SpaceProvisionOutcome::Published(
                    self.complete_pending(existing.intent())?,
                )),
                PlacementState::Active(_) => {
                    Self::active(existing, ActiveSpaceRequest::ReplayedRequest)
                }
                PlacementState::Retiring { .. } => Ok(SpaceProvisionOutcome::Pending(existing)),
            },
            ReservePlacement::Pending(existing) => Ok(SpaceProvisionOutcome::Pending(existing)),
            ReservePlacement::ExistingActive(existing) => {
                Self::active(existing, ActiveSpaceRequest::ExistingSpace)
            }
        }
    }

    fn active(
        placement: SpacePlacement,
        request: ActiveSpaceRequest,
    ) -> Result<SpaceProvisionOutcome, SpacePublicationError> {
        if !matches!(placement.state(), PlacementState::Active(_)) {
            return Err(SpacePublicationError::StalePlacement);
        }
        Ok(SpaceProvisionOutcome::Active(ActiveSpaceProvision {
            placement,
            request,
        }))
    }

    /// Bind an already verified publication receipt to its complete current
    /// Active intent under this uninterrupted provisioning authority. This
    /// produces only a control disposition; the resident still verifies data.
    pub fn active_after_publication(
        &self,
        receipt: SpaceCreateReceipt,
    ) -> Result<ActiveSpaceProvision, SpacePublicationError> {
        let expected = CreatePlacement::new(
            receipt.identity(),
            receipt.request_id(),
            receipt.request_digest(),
            receipt.created_at_unix_nanos(),
        );
        let current = self.current(expected)?;
        let SpaceProvisionOutcome::Active(active) =
            Self::active(current, ActiveSpaceRequest::OriginalRequest)?
        else {
            unreachable!("active constructor returns an Active disposition")
        };
        Ok(active)
    }

    /// Completes only the exact current pending intent. Any uncertain boundary
    /// returns no receipt. Files are never removed/replaced as recovery policy.
    /// The caller retains one uninterrupted exclusive provisioning/key authority
    /// across verification, control commits, rename and the final Active commit.
    pub fn complete_pending(
        &mut self,
        expected: CreatePlacement,
    ) -> Result<SpaceCreateReceipt, SpacePublicationError> {
        let current = self.current(expected)?;
        if matches!(
            current.state(),
            PlacementState::Active(_) | PlacementState::Retiring { .. }
        ) {
            return Err(SpacePublicationError::NotPending);
        }
        let paths = SpaceGenerationPaths::new(
            self.catalog.shard_root(),
            &self.namespace_paths,
            expected.identity(),
        )
        .map_err(|_| SpacePublicationError::StalePlacement)?;
        let evidence = match current.state() {
            PlacementState::Reserved => {
                return Err(SpacePublicationError::InitializationNotAttested);
            }
            PlacementState::Initializing(evidence) | PlacementState::Prepared(evidence) => evidence,
            PlacementState::Active(_) | PlacementState::Retiring { .. } => {
                unreachable!("pending checked before filesystem work")
            }
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding())?;
        let expected_file = GenerationFileIdentity::new(evidence.device(), evidence.inode())?;
        let snapshot = self.snapshot(expected, Some(binding))?;
        let pin = match current.state() {
            PlacementState::Initializing(_) => PinnedSpaceGeneration::open_staged(&paths)?,
            PlacementState::Prepared(_) => match PinnedSpaceGeneration::open_staged(&paths) {
                Ok(pin) => pin,
                Err(GenerationIoError::Missing) => {
                    PinnedSpaceGeneration::open_published(&paths, expected_file)?
                }
                Err(error) => return Err(error.into()),
            },
            _ => unreachable!("initialization or preparation evidence required"),
        };
        Self::require_file(&pin, expected_file)?;
        let checked = verify_pinned_registration(
            &paths,
            expected,
            self.namespace,
            self.catalog,
            snapshot,
            pin,
            self.cache_bytes,
        )?;
        let prepared = match current.state() {
            PlacementState::Initializing(_) => self.placements.prepare(expected, evidence)?,
            PlacementState::Prepared(_) => current,
            _ => unreachable!("initialization or preparation evidence required"),
        };
        if prepared.state() != PlacementState::Prepared(evidence) {
            return Err(SpacePublicationError::NotPending);
        }
        self.publish_and_activate(&paths, prepared, evidence, checked)
    }

    /// Explicit recovery only. Normal first-create/retry and complete_pending
    /// remain clean-only. Caller supplies the same sole blocking lifecycle and
    /// custody authority, cache budget and original intent as normal publication.
    pub fn recover_attested_stage(
        &mut self,
        expected: CreatePlacement,
    ) -> Result<SpaceCreateReceipt, SpacePublicationError> {
        let current = self.current(expected)?;
        let PlacementState::Initializing(evidence) = current.state() else {
            return Err(SpacePublicationError::RecoveryRequiresInitializing);
        };
        let paths = SpaceGenerationPaths::new(
            self.catalog.shard_root(),
            &self.namespace_paths,
            expected.identity(),
        )
        .map_err(|_| SpacePublicationError::StalePlacement)?;
        let binding = GenerationBindingId::from_bytes(evidence.key_binding())?;
        let expected_file = GenerationFileIdentity::new(evidence.device(), evidence.inode())?;
        let snapshot = self.snapshot(expected, Some(binding))?;
        let pin = PinnedSpaceGeneration::open_staged(&paths)?;
        Self::require_file(&pin, expected_file)?;
        let stage = AttestedStageRecords::new(pin, snapshot, current, self.namespace)?;
        let receipt = match stage.classify(self.cache_bytes)? {
            StageClassification::Clean(receipt) => receipt,
            StageClassification::RepairRequired(repair) => {
                // Re-read current control and custody immediately before the
                // only possible repairing open; the original FD remains held.
                let latest = self.current(expected)?;
                if latest != current {
                    return Err(SpacePublicationError::StalePlacement);
                }
                let snapshot = self.snapshot(expected, Some(binding))?;
                repair.repair(latest, snapshot, self.cache_bytes)?
            }
        };
        // A fresh normal read-only verification follows close/sync before any
        // Prepare/publication; no recovery handle escapes to the caller.
        let published = self.complete_pending(expected)?;
        debug_assert_eq!(receipt, published);
        Ok(published)
    }

    fn current(&self, expected: CreatePlacement) -> Result<SpacePlacement, SpacePublicationError> {
        self.placements
            .lookup(expected.identity().space())?
            .filter(|placement| placement.intent() == expected)
            .ok_or(SpacePublicationError::StalePlacement)
    }

    fn snapshot(
        &mut self,
        intent: CreatePlacement,
        binding: Option<GenerationBindingId>,
    ) -> Result<GenerationKeySnapshot, SpacePublicationError> {
        let keys = GenerationRootKeys::new(intent.identity(), self.custody, self.ring)?;
        let state = match binding {
            Some(binding) => keys.probe_exact(binding)?,
            None => keys.lookup_existing()?,
        };
        match state {
            GenerationKeyState::Live(snapshot) => Ok(snapshot),
            GenerationKeyState::Absent => Err(SpacePublicationError::KeyAbsent),
            GenerationKeyState::Destroyed(_) => Err(SpacePublicationError::KeyDestroyed),
        }
    }

    fn require_file(
        pin: &PinnedSpaceGeneration,
        expected: GenerationFileIdentity,
    ) -> Result<(), SpacePublicationError> {
        if pin.file_identity() != expected {
            return Err(SpacePublicationError::FileEvidenceMismatch);
        }
        Ok(())
    }

    fn publish_and_activate(
        &mut self,
        paths: &SpaceGenerationPaths,
        prepared: crate::SpacePlacement,
        evidence: RecordsEvidence,
        checked: VerifiedRegistration,
    ) -> Result<SpaceCreateReceipt, SpacePublicationError> {
        let expected = checked.file_identity();
        // Both outcomes return the exact final pin only after file/directory and
        // both parents have synced. A publication error never reaches activate.
        let publication = publish_space_generation(paths, expected)?;
        let pin = match publication {
            GenerationPublication::Published(pin)
            | GenerationPublication::AlreadyPublished(pin) => pin,
        };
        Self::require_file(&pin, expected)?;
        let binding = GenerationBindingId::from_bytes(evidence.key_binding())?;
        let snapshot = self.snapshot(prepared.intent(), Some(binding))?;
        let final_proof = verify_pinned_registration(
            paths,
            prepared.intent(),
            self.namespace,
            self.catalog,
            snapshot,
            pin,
            self.cache_bytes,
        )?;
        let active = self.placements.activate(prepared)?;
        debug_assert!(matches!(active.state(), PlacementState::Active(_)));
        Ok(final_proof.receipt())
    }
}
