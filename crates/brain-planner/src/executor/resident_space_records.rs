//! Blocking-only physical record ownership. Caller authentication, placement
//! and crypto leases remain external prerequisites; these handles confer none.

use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::NamespaceId;
use brain_metadata::{
    registry::{self, RegistryError},
    tables::space::SpaceMetadata,
    ActiveSpaceProvision, ActiveSpaceRequest, MetadataDb, MetadataDbError, PublishedSpaceRecords,
    SpaceRecordsError, SpaceRegistrationError,
};
use brain_storage::{
    GenerationFileIdentity, NamespaceCatalog, SpaceGenerationPaths, SpaceIdentity,
};

use super::{SpaceUseDrain, SpaceUseGate, SpaceUsePermit, SpaceUsePermitError};

#[derive(Debug, thiserror::Error)]
pub enum ResidentSpaceRecordsError {
    #[error("local namespace locator does not match the published generation")]
    NamespaceLocatorMismatch,
    #[error(transparent)]
    Records(#[from] SpaceRecordsError),
    #[error(transparent)]
    Admission(#[from] SpaceUsePermitError),
    #[error(transparent)]
    Metadata(#[from] MetadataDbError),
    #[error(transparent)]
    Registry(#[from] RegistryError),
    #[error(transparent)]
    Registration(#[from] SpaceRegistrationError),
}

// Declaration order closes the engine before its independent descriptor pin.
struct Records {
    db: MetadataDb,
    pin: PublishedSpaceRecords,
    namespace: NamespaceId,
}

/// Unique resident authority, used only on an owning blocking worker. A future
/// resolver must ensure only one such owner is admitted for each generation.
pub struct ResidentSpaceRecords {
    records: Arc<Records>,
    gate: SpaceUseGate,
}

impl ResidentSpaceRecords {
    pub fn open(
        published: PublishedSpaceRecords,
        namespace: NamespaceId,
        catalog: &NamespaceCatalog,
        cache_bytes: NonZeroUsize,
        operation_capacity: usize,
    ) -> Result<Self, ResidentSpaceRecordsError> {
        let identity = published.identity();
        let locator_matches = catalog.lookup(namespace).is_some_and(|namespace_paths| {
            SpaceGenerationPaths::new(catalog.shard_root(), &namespace_paths, identity)
                .is_ok_and(|paths| published.matches_paths(&paths))
        });
        if !locator_matches {
            return Err(ResidentSpaceRecordsError::NamespaceLocatorMismatch);
        }
        let gate = SpaceUseGate::new(identity, operation_capacity)?;
        let (db, pin) = published.open_clean_pinned(cache_bytes)?;
        Ok(Self {
            records: Arc::new(Records { db, pin, namespace }),
            gate,
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.gate.identity()
    }

    pub fn try_acquire(
        &self,
        identity: SpaceIdentity,
    ) -> Result<ResidentSpaceUse, ResidentSpaceRecordsError> {
        let permit = self.gate.admission().try_acquire(identity)?;
        Ok(ResidentSpaceUse {
            records: Arc::clone(&self.records),
            permit,
        })
    }

    #[must_use]
    pub fn begin_close(self) -> DrainingSpaceRecords {
        DrainingSpaceRecords {
            records: self.records,
            drain: self.gate.begin_drain(),
        }
    }
}

/// Move-only operation ownership, including file lifetime. Keep this on the
/// blocking worker through the real operation even when its observer cancels.
/// The Arc MUST drop before the permit: zero counts then imply no read owner.
pub struct ResidentSpaceUse {
    records: Arc<Records>,
    permit: SpaceUsePermit,
}

impl ResidentSpaceUse {
    /// Hydrate an immutable provisioning decision under this exact counted
    /// resident generation. Caller keeps its placement and key leases current.
    pub fn read_active_creation(
        &self,
        active: ActiveSpaceProvision,
    ) -> Result<(bool, SpaceMetadata), ResidentSpaceRecordsError> {
        let (receipt, row) = self.records.pin.read_active_creation(
            &self.records.db,
            self.records.namespace,
            active.placement(),
        )?;
        let created = match active.request() {
            ActiveSpaceRequest::OriginalRequest => receipt.created(),
            ActiveSpaceRequest::ExistingSpace => false,
        };
        Ok((created, row))
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.permit.identity()
    }

    /// Owns all redb guards locally; the result cannot retain an MVCC/file guard.
    pub fn registry_read(&self) -> Result<Option<SpaceMetadata>, ResidentSpaceRecordsError> {
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        Ok(registry::space_get(
            &txn,
            self.records.namespace.raw(),
            *self.identity().space().0.as_bytes(),
        )?)
    }
}

/// Pending close retains the database and its reservation obligation. Dropping
/// this observer never revokes an accepted use; that use still owns the file.
/// All owners must be dropped on a blocking worker, including cancellation.
pub struct DrainingSpaceRecords {
    records: Arc<Records>,
    drain: SpaceUseDrain,
}

impl DrainingSpaceRecords {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.drain.identity()
    }

    #[must_use]
    pub fn active(&self) -> usize {
        self.drain.active()
    }

    /// A pending result returns this same owner for bounded later observation.
    /// Only a completed result permits the caller to release its reservation.
    pub fn try_close(self) -> Result<ClosedSpaceRecords, Self> {
        if self.drain.active() != 0 {
            return Err(self);
        }
        let Self { records, drain } = self;
        // Admission is closed; operation Arcs drop before their final count.
        let drained = drain.try_finish().expect("closed admission has zero uses");
        let records = match Arc::try_unwrap(records) {
            Ok(records) => records,
            Err(_) => unreachable!("only counted operations share resident records"),
        };
        let closed = ClosedSpaceRecords {
            identity: drained.identity(),
            file_identity: records.pin.file_identity(),
        };
        drop(records); // redb close work finishes before publishing this proof.
        Ok(closed)
    }
}

/// Physical close completed. This is neither placement nor key revocation.
#[derive(Debug)]
pub struct ClosedSpaceRecords {
    identity: SpaceIdentity,
    file_identity: GenerationFileIdentity,
}

impl ClosedSpaceRecords {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.file_identity
    }
}
