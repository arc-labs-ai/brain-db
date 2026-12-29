//! Blocking selection from admitted namespace control and generation custody.
//! The caller holds current lifecycle and custody authority through actual use.

use std::num::NonZeroU64;

use brain_core::{NamespaceId, SpaceId};
use brain_crypto::{
    GenerationBindingId, GenerationInputError, GenerationKeystore, KeyRing, WriteOnceReplica,
};
use brain_storage::{NamespaceCatalog, SpaceGenerationPaths, SpaceIdentity, SpaceLayoutError};

use crate::{
    GenerationKeyError, GenerationKeySnapshot, GenerationKeyState, GenerationRootKeys, MetadataDb,
    PlacementError, PlacementState, PublishedSpaceRecords, SpacePlacement, SpacePlacements,
    SpaceRecordsError,
};

#[derive(Debug, thiserror::Error)]
pub enum ActiveSpaceSelectionError {
    #[error("control locator does not match the requested local namespace")]
    ControlLocatorMismatch,
    #[error("space has no current placement")]
    MissingPlacement,
    #[error("space placement is pending")]
    PendingPlacement,
    #[error("selected generation key is absent")]
    KeyAbsent,
    #[error("selected generation key was destroyed")]
    KeyDestroyed,
    #[error(transparent)]
    Placement(#[from] PlacementError),
    #[error(transparent)]
    Key(#[from] GenerationKeyError),
    #[error(transparent)]
    Binding(#[from] GenerationInputError),
    #[error(transparent)]
    Layout(#[from] SpaceLayoutError),
    #[error(transparent)]
    Records(#[from] SpaceRecordsError),
}

/// A move-only authenticated observation, not a lifecycle or revocable key
/// lease. Records are not opened or pinned until the consuming pin operation.
pub struct SelectedActiveSpace {
    placement: SpacePlacement,
    snapshot: GenerationKeySnapshot,
    namespace: NamespaceId,
    paths: SpaceGenerationPaths,
}

impl SelectedActiveSpace {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.placement.intent().identity()
    }

    #[must_use]
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    #[must_use]
    pub fn placement(&self) -> SpacePlacement {
        self.placement
    }

    /// Consume only after cold-open admission under the same uninterrupted
    /// lifecycle/custody authority. This pins existing records without an
    /// engine open, creation, repair or alternate locator.
    pub fn pin(self) -> Result<PublishedSpaceRecords, ActiveSpaceSelectionError> {
        Ok(PublishedSpaceRecords::pin(
            &self.paths,
            self.placement,
            self.snapshot,
        )?)
    }
}

/// Resolve only the exact current Active placement in the admitted namespace
/// control. Existing custody authenticates its persisted binding. Selection
/// computes paths but performs no records filesystem or engine operation.
pub fn select_active_space<R: WriteOnceReplica>(
    control: &MetadataDb,
    catalog: &NamespaceCatalog,
    namespace: NamespaceId,
    space: SpaceId,
    custody: &mut GenerationKeystore<R>,
    ring: &KeyRing,
    pending_limit: NonZeroU64,
) -> Result<SelectedActiveSpace, ActiveSpaceSelectionError> {
    let namespace_paths = catalog
        .lookup(namespace)
        .filter(|paths| paths.metadata_db() == control.path())
        .ok_or(ActiveSpaceSelectionError::ControlLocatorMismatch)?;
    let placements = SpacePlacements::new(control.db(), namespace_paths.uuid(), pending_limit)?;
    let placement = placements
        .lookup(space)?
        .ok_or(ActiveSpaceSelectionError::MissingPlacement)?;
    let PlacementState::Active(evidence) = placement.state() else {
        return Err(ActiveSpaceSelectionError::PendingPlacement);
    };
    let binding = GenerationBindingId::from_bytes(evidence.key_binding())?;
    let keys = GenerationRootKeys::new(placement.intent().identity(), custody, ring)?;
    let snapshot = match keys.probe_exact(binding)? {
        GenerationKeyState::Live(snapshot) => snapshot,
        GenerationKeyState::Absent => return Err(ActiveSpaceSelectionError::KeyAbsent),
        GenerationKeyState::Destroyed(_) => return Err(ActiveSpaceSelectionError::KeyDestroyed),
    };
    let paths =
        SpaceGenerationPaths::new(catalog.shard_root(), &namespace_paths, snapshot.identity())?;
    Ok(SelectedActiveSpace {
        placement,
        snapshot,
        namespace,
        paths,
    })
}
