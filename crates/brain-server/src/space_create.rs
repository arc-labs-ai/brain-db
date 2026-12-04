//! Blocking V2 create producer for a future authenticated TCP dispatcher.
//! The caller holds sole namespace/lifecycle/custody authority and a separately
//! accounted bounded provisioning slot through the entire synchronous operation.

use std::convert::Infallible;
use std::num::{NonZeroU64, NonZeroUsize};

use brain_core::{NamespaceId, SpaceId};
use brain_crypto::{GenerationKeystore, KeyRing, WriteOnceReplica};
use brain_metadata::{
    select_active_space, ActiveSpaceSelectionError, MetadataDb, SpaceProvisionOutcome,
    SpacePublicationContinuation, SpacePublicationError, SpaceRegistrationError,
    StagedSpaceRegistration,
};
use brain_planner::executor::{
    FailedSpaceOpenCleanup, ResidentSpaceAdmission, ResidentSpaceDirectory,
    ResidentSpaceDirectoryError, ResidentSpaceRecords, ResidentSpaceRecordsError,
    SpaceStoreAdmissionClass, SpaceStoreBudgetError, SpaceStoreCharge, SpaceStoreOpenAttempt,
};
use brain_protocol::{SpaceCreateRequest, SpaceCreateResponse};
use brain_storage::{NamespaceCatalog, NamespaceUuid, SpaceIdentity};

/// The charged cache is derived from exactly the cache used by resident redb.
/// Provisioning cache and its separately held slot are caller-accounted.
#[derive(Clone, Copy, Debug)]
pub struct SpaceCreateResources {
    provisioning_cache: NonZeroUsize,
    resident_cache: NonZeroUsize,
    operation_capacity: NonZeroUsize,
    pending_limit: NonZeroU64,
    charge: SpaceStoreCharge,
}

impl SpaceCreateResources {
    pub fn new(
        provisioning_cache: NonZeroUsize,
        resident_cache: NonZeroUsize,
        operation_capacity: NonZeroUsize,
        pending_limit: NonZeroU64,
        descriptors: NonZeroU64,
    ) -> Result<Self, SpaceStoreBudgetError> {
        let bytes = u64::try_from(resident_cache.get())
            .map_err(|_| SpaceStoreBudgetError::InvalidCharge)?;
        Ok(Self {
            provisioning_cache,
            resident_cache,
            operation_capacity,
            pending_limit,
            charge: SpaceStoreCharge::new(bytes, descriptors.get())?,
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceCreateError {
    #[error("effective local namespace has no admitted catalog mapping")]
    UnknownNamespace,
    #[error("another create intent is pending for this exact space generation")]
    Pending(SpaceIdentity),
    #[error("the exact resident generation is already opening")]
    Opening(SpaceIdentity),
    #[error("current Active placement changed during the create operation")]
    ActiveChanged,
    #[error(transparent)]
    Registration(#[from] SpaceRegistrationError),
    #[error(transparent)]
    Publication(#[from] SpacePublicationError),
    #[error(transparent)]
    Selection(#[from] ActiveSpaceSelectionError),
    #[error(transparent)]
    Directory(#[from] ResidentSpaceDirectoryError),
    #[error(transparent)]
    Records(#[from] ResidentSpaceRecordsError),
    #[error("{origin}; failed-opening cleanup acknowledgment: {source}")]
    Cleanup {
        origin: Box<SpaceCreateError>,
        #[source]
        source: SpaceStoreBudgetError,
    },
}

/// Borrow the already admitted namespace owners. Construction resolves only
/// the catalog value and performs no filesystem operation. It creates no slot
/// or lease: the blocking scheduler must retain those external prerequisites.
pub struct SpaceCreateOwner<'a, R: WriteOnceReplica> {
    control: &'a mut MetadataDb,
    catalog: &'a NamespaceCatalog,
    namespace: NamespaceId,
    address: NamespaceUuid,
    custody: &'a mut GenerationKeystore<R>,
    ring: &'a KeyRing,
    directory: &'a mut ResidentSpaceDirectory,
    resources: SpaceCreateResources,
}

impl<'a, R: WriteOnceReplica> SpaceCreateOwner<'a, R> {
    pub fn new(
        control: &'a mut MetadataDb,
        catalog: &'a NamespaceCatalog,
        namespace: NamespaceId,
        custody: &'a mut GenerationKeystore<R>,
        ring: &'a KeyRing,
        directory: &'a mut ResidentSpaceDirectory,
        resources: SpaceCreateResources,
    ) -> Result<Self, SpaceCreateError> {
        let address = catalog
            .lookup(namespace)
            .ok_or(SpaceCreateError::UnknownNamespace)?
            .uuid();
        Ok(Self {
            control,
            catalog,
            namespace,
            address,
            custody,
            ring,
            directory,
            resources,
        })
    }

    /// The dispatcher has already authenticated and resolved act_as into this
    /// namespace, exact space and effective label. Wire metadata moves once
    /// into canonical registration; no request clone or second provision runs.
    pub fn create(
        &mut self,
        space: SpaceId,
        effective_label: String,
        request: SpaceCreateRequest,
        now_unix_nanos: u64,
    ) -> Result<SpaceCreateResponse, SpaceCreateError> {
        let registration = StagedSpaceRegistration::new(
            self.address,
            space,
            request.request_id,
            now_unix_nanos,
            effective_label,
            request.metadata,
        )?;
        let active = {
            let mut publication = SpacePublicationContinuation::new(
                self.control,
                self.catalog,
                self.namespace,
                self.custody,
                self.ring,
                self.resources.provisioning_cache,
                self.resources.pending_limit,
            )?;
            match publication.provision_first(registration)? {
                SpaceProvisionOutcome::Published(receipt) => {
                    publication.active_after_publication(receipt)?
                }
                SpaceProvisionOutcome::Active(active) => active,
                SpaceProvisionOutcome::Pending(placement) => {
                    return Err(SpaceCreateError::Pending(placement.intent().identity()))
                }
            }
        };
        let selected = select_active_space(
            self.control,
            self.catalog,
            self.namespace,
            space,
            self.custody,
            self.ring,
            self.resources.pending_limit,
        )?;
        if selected.placement() != active.placement() {
            return Err(SpaceCreateError::ActiveChanged);
        }
        let identity = selected.identity();
        let operation = match self.directory.acquire(
            identity,
            SpaceStoreAdmissionClass::Ordinary,
            self.resources.charge,
        )? {
            ResidentSpaceAdmission::Use(operation) => operation,
            ResidentSpaceAdmission::JoinPending => return Err(SpaceCreateError::Opening(identity)),
            ResidentSpaceAdmission::Start(attempt) => {
                let opened = selected
                    .pin()
                    .map_err(SpaceCreateError::from)
                    .and_then(|pin| {
                        ResidentSpaceRecords::open(
                            pin,
                            self.namespace,
                            self.catalog,
                            self.resources.resident_cache,
                            self.resources.operation_capacity.get(),
                        )
                        .map_err(Into::into)
                    });
                let resident = match opened {
                    Ok(resident) => resident,
                    // The failed constructors have already dropped all their
                    // private file/engine owners before their error returns.
                    Err(origin) => return Err(self.cleanup_open(&attempt, origin, || Ok(()))),
                };
                if let Err(refused) = self.directory.complete_open(&attempt, resident) {
                    let (origin, resident) = refused.into_parts();
                    // This new owner has never emitted a use. Its blocking
                    // drop closes the engine before cleanup returns credit.
                    return Err(self.cleanup_open(&attempt, origin.into(), move || {
                        drop(resident);
                        Ok(())
                    }));
                }
                let ResidentSpaceAdmission::Use(operation) = self.directory.acquire(
                    identity,
                    SpaceStoreAdmissionClass::Ordinary,
                    self.resources.charge,
                )?
                else {
                    unreachable!(
                        "installed exact resident remains owned by this exclusive directory"
                    )
                };
                operation
            }
        };
        let (created, row) = operation.read_active_creation(active)?;
        Ok(SpaceCreateResponse {
            space: row.space_string,
            created,
            created_at_unix_nanos: row.created_at_unix_nanos,
            last_active_unix_nanos: row.last_active_unix_nanos,
            memory_count: row.memory_count,
            session_count: row.session_count,
        })
    }

    fn cleanup_open<F: FnOnce() -> Result<(), Infallible>>(
        &mut self,
        attempt: &SpaceStoreOpenAttempt,
        origin: SpaceCreateError,
        cleanup: F,
    ) -> SpaceCreateError {
        match self.directory.cleanup_failed_open(attempt, cleanup) {
            Ok(()) => origin,
            Err(FailedSpaceOpenCleanup::Refused { error, cleanup }) => {
                drop(cleanup); // any refused new physical owner closes on this blocking caller
                SpaceCreateError::Cleanup {
                    origin: Box::new(origin),
                    source: error,
                }
            }
            Err(FailedSpaceOpenCleanup::Cleanup(never)) => match never {},
        }
    }
}
