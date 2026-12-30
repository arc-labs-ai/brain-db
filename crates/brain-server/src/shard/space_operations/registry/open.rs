//! Cold open of one space slot, on the blocking pool.
//!
//! An open first returns a delete's claim on the space's placement to
//! `Active`: a claim found at open time belongs to a delete that was never
//! logged before a restart, because a live delete keeps its slot retiring
//! until it finishes and every logged delete completes in the startup replay.
//! An open then selects the space's active placement under its namespace custody,
//! has the caller charge the generation against the shard's budget, removes
//! the space's summary, then opens the generation's records with this slot's
//! store bounds and read lane.
//! A generation the WAL reconciliation left unresolved is repaired through
//! the shard's repair journal exactly once before it serves; each slot has its
//! own repair intent, so slots repair independently. Nothing an open fails on
//! stays open: its records and custody handle drop with it.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use brain_core::bounds::SlotStoreBounds;
use brain_crypto::GenerationBindingId;
use brain_metadata::{
    select_active_space, HistoryRetention, PlacementState, PublishedSpaceRecords, SpacePlacement,
    SpaceRecordsError, SpaceRepairJournal, SpaceRepairJournalError, SpaceRepairTarget,
    SpaceSummaries,
};
use brain_ops::{OpError, RedbCommittedWatermark};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::{ResidentSpaceRecords, ResidentSpaceRecordsError, SpaceReadCapacity};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;

use super::super::custody::{CustodyCache, NamespaceCustody};
use super::super::errors::{custody_refusal, selection_failure, unavailable};
use super::super::{settle_opened_generation, SpaceOperations};
use super::residency::RegistryBounds;
use super::slot::{PublishedRead, ReadySlot, SlotRead};
use super::write_lane::JobClass;
use super::SlotKey;
#[cfg(feature = "wal-crash-test-hooks")]
use crate::erasure_access::DestructionSigner as _;
use crate::shard::space_recovery::{
    recover_settlement_claims, revert_unlogged_retirement, ReconciledSpaceWal,
};

/// Where slots open their generations from: the shard's namespace stores, its
/// committed WAL frontier, and the startup reconciliation proof when replay
/// produced one.
pub struct SlotSource {
    stores: NamespaceStores,
    watermark: RedbCommittedWatermark,
    reconciled: Option<ReconciledSpaceWal>,
    lexical_repair_faults: HashMap<SpaceIdentity, String>,
}

impl SlotSource {
    pub fn new(stores: NamespaceStores, watermark: RedbCommittedWatermark) -> Self {
        Self {
            stores,
            watermark,
            reconciled: None,
            lexical_repair_faults: HashMap::new(),
        }
    }

    pub fn stores(&self) -> &NamespaceStores {
        &self.stores
    }

    /// Generations opened from here are checked against, and repaired up to,
    /// the WAL prefix `proof` reconciled.
    pub fn with_reconciled_wal(mut self, proof: ReconciledSpaceWal) -> Self {
        self.reconciled = Some(proof);
        self
    }

    /// Generations startup recovery could not admit, each with the failed
    /// check that refuses it until the shard restarts.
    pub fn with_lexical_repair_faults(
        mut self,
        generations: HashMap<SpaceIdentity, String>,
    ) -> Self {
        self.lexical_repair_faults = generations;
        self
    }

    pub fn replay_retired_skipped(&self) -> u64 {
        self.reconciled
            .as_ref()
            .map_or(0, ReconciledSpaceWal::replay_retired_skipped)
    }

    /// The shard's repair journal. `None` when no startup reconciliation
    /// produced one, so no repair intent can exist.
    pub fn repair_journal(
        &self,
    ) -> Result<Option<SpaceRepairJournal<'_>>, SpaceRepairJournalError> {
        self.reconciled
            .as_ref()
            .map(|proof| proof.journal(&self.stores))
            .transpose()
    }
}

/// Why a cold open did not produce a ready slot.
#[derive(Debug)]
pub enum OpenFailure {
    /// The shard has no room for the generation now; it can be opened once a
    /// resident space is evicted or a draining one closes.
    Exhausted,
    /// The repair journal refused the generation's reopen. The slot refuses
    /// every operation until the shard restarts. A journal with no room for
    /// another intent is a retryable refusal instead.
    RepairFault(String),
    /// The open was refused; the same open may succeed later only if the
    /// refusal says so.
    Refused(OpError),
}

impl From<OpError> for OpenFailure {
    fn from(error: OpError) -> Self {
        Self::Refused(error)
    }
}

/// A freshly opened slot: what the slot holds, and its first published read.
pub struct OpenedSlot {
    ready: ReadySlot,
    published: PublishedRead,
}

impl OpenedSlot {
    pub fn into_parts(self) -> (ReadySlot, PublishedRead) {
        (self.ready, self.published)
    }
}

impl SpaceOperations {
    /// Pin the enumerated active placement and its custody for a lexical rebuild.
    pub async fn lexical_rebuild_read(
        self: &Arc<Self>,
        key: SlotKey,
        placement: SpacePlacement,
    ) -> Result<SlotRead, OpError> {
        let expected = placement.intent().identity();
        if !matches!(placement.state(), PlacementState::Active(_))
            || expected.space() != key.space()
        {
            return Err(unavailable(
                "lexical rebuild requires an active space placement",
            ));
        }
        let (_, published, acquisition) = self
            .registry
            .resolve(
                key,
                self.wait_until(None),
                Some(expected),
                JobClass::Background,
            )
            .await?;
        if published.placement() != placement {
            return Err(unavailable(
                "space placement changed before lexical rebuild",
            ));
        }
        let read = self.registry.admit_read(&published, Some(acquisition))?;
        if read.records().identity() != expected
            || read.keys().identity() != expected
            || read.keys().binding() != published.binding()
        {
            return Err(unavailable("lexical rebuild records and custody disagree"));
        }
        Ok(read)
    }
}

/// Open the active generation of `key`. `admit` charges the selected
/// generation before its records open; its refusal ends the open with
/// nothing opened. Blocking pool only.
/// The namespace store opens first; a lost custody replica is refused there
/// and quarantines the namespace.
pub fn open_slot(
    source: &SlotSource,
    custody: &CustodyCache,
    key: SlotKey,
    bounds: &RegistryBounds,
    read_capacity: SpaceReadCapacity,
    history_retention: HistoryRetention,
    admit: impl FnOnce(SpaceIdentity) -> Result<(), OpenFailure>,
) -> Result<OpenedSlot, OpenFailure> {
    custody
        .sources()
        .ok_or_else(|| unavailable("generation custody is unavailable"))?;
    let namespace = key.namespace();
    let paths = source
        .stores
        .catalog()
        .lookup(namespace)
        .ok_or_else(|| unavailable("namespace address is unavailable"))?;
    if !std::fs::symlink_metadata(paths.metadata_db())
        .map_err(unavailable)?
        .is_file()
    {
        return Err(unavailable("namespace has no existing control store").into());
    }
    let control = source.stores.get(namespace).map_err(OpError::from)?;
    #[cfg(feature = "wal-crash-test-hooks")]
    let signer = custody
        .sources()
        .ok_or_else(|| unavailable("generation custody is unavailable"))?
        .signer()
        .map_err(unavailable)?;
    let custody = custody.existing(namespace, &paths).map_err(OpError::from)?;
    #[cfg(feature = "wal-crash-test-hooks")]
    fixtures::retire_marked_root(source, &custody, &signer, key)?;
    revert_unlogged_retirement(&control, paths.uuid(), key.space()).map_err(unavailable)?;
    let selected = select(source, &custody, key)?;
    let identity = selected.pin.identity();
    if let Some(detail) = source.lexical_repair_faults.get(&identity) {
        return Err(OpenFailure::RepairFault(detail.clone()));
    }
    let (placement, binding) = (selected.placement, selected.binding);
    admit(identity)?;
    SpaceSummaries::new(control.db())
        .invalidate(identity)
        .map_err(unavailable)?;
    let store = bounds.slot_store();
    let records = open_records(
        source,
        &custody,
        key,
        selected,
        read_capacity,
        store,
        history_retention,
    )?;
    let opened_identity = records.identity();
    if opened_identity != identity {
        return Err(unavailable("opened records have a different generation").into());
    }
    recover_settlement_claims(&records, placement)?;
    drop(control);
    settle_opened_generation(&custody, &records, placement, binding)?;
    let keys = custody
        .read_keys(opened_identity, binding, store.read_keys())
        .map_err(|error| custody_refusal(custody.refusal(error)))?;
    let applied_lsn = applied_lsn(&records, opened_identity)?;
    let records = Arc::new(records);
    Ok(OpenedSlot {
        ready: ReadySlot::new(Arc::clone(&records), custody),
        published: PublishedRead::new(
            opened_identity,
            namespace,
            placement,
            binding,
            records,
            Arc::new(keys),
            store,
            applied_lsn,
        ),
    })
}

/// The space's active placement, its key binding and the pinned generation.
struct Selected {
    placement: SpacePlacement,
    binding: GenerationBindingId,
    pin: PublishedSpaceRecords,
}

/// Select the active generation of `key` under its namespace custody. A
/// space with no placement was never created.
fn select(
    source: &SlotSource,
    custody: &NamespaceCustody,
    key: SlotKey,
) -> Result<Selected, OpError> {
    let control = source.stores.get(key.namespace()).map_err(OpError::from)?;
    custody
        .write(|keystore, ring| {
            Ok(select_active_space(
                &control,
                source.stores.catalog(),
                key.namespace(),
                key.space(),
                keystore,
                ring,
                NonZeroU64::MIN,
            ))
        })
        .map_err(custody_refusal)?
        .map_err(selection_failure)
        .and_then(|selected| {
            let placement = selected.placement();
            let PlacementState::Active(evidence) = placement.state() else {
                return Err(unavailable("space placement is no longer active"));
            };
            let binding =
                GenerationBindingId::from_bytes(evidence.key_binding()).map_err(unavailable)?;
            Ok(Selected {
                placement,
                binding,
                pin: selected.pin().map_err(unavailable)?,
            })
        })
}

/// Open the selected generation's records. With a reconciliation proof, a
/// generation that needs repair is reopened for replay under its slot's
/// persisted repair intent, and every generation must have resolved the WAL
/// through the reconciled prefix (or its intent's) before it serves. The
/// records run on `store`'s page cache and segment bounds.
fn open_records(
    source: &SlotSource,
    custody: &NamespaceCustody,
    key: SlotKey,
    selected: Selected,
    readers: SpaceReadCapacity,
    store: SlotStoreBounds,
    history_retention: HistoryRetention,
) -> Result<ResidentSpaceRecords, OpenFailure> {
    let namespace = key.namespace();
    let catalog = source.stores.catalog();
    let Selected { placement, pin, .. } = selected;
    let shared = source.stores.shared();
    let maintainers = shared.statement_maintainers();
    let forget_grace = shared.forget_grace();
    let configure = |pin: PublishedSpaceRecords| {
        pin.with_statement_maintainers(maintainers)
            .with_checkpoint_durability(shared.checkpoint_durability().clone())
            .with_forget_grace(forget_grace)
            .with_history_retention(history_retention)
    };
    let pin = configure(pin);
    let Some(proof) = &source.reconciled else {
        return ResidentSpaceRecords::open_with_readers(pin, namespace, catalog, store, readers)
            .map_err(|error| unavailable(error).into());
    };
    let journal = proof.journal(&source.stores).map_err(repair_fault)?;
    let target = SpaceRepairTarget::from_active(namespace, placement).map_err(unavailable)?;
    let mut intent = journal.pending_for(target).map_err(repair_fault)?;
    if let Some(existing) = intent {
        if existing.target() != target || existing.resolved_through().raw() > proof.through().raw()
        {
            return Err(repair_fault(
                "pending repair does not match the current owner or WAL prefix",
            ));
        }
    }
    let records =
        match ResidentSpaceRecords::open_with_readers(pin, namespace, catalog, store, readers) {
            Ok(records) => records,
            Err(ResidentSpaceRecordsError::Records(SpaceRecordsError::RepairRequired)) => {
                let persisted = journal
                    .begin(target, proof.through())
                    .map_err(begin_refusal)?;
                intent = Some(persisted);
                let reselected = select(source, custody, key).map_err(repair_fault)?;
                if reselected.placement != placement {
                    return Err(repair_fault("space placement changed before repair"));
                }
                ResidentSpaceRecords::open_after_wal_reconciliation_with_readers(
                    configure(reselected.pin),
                    namespace,
                    catalog,
                    store,
                    readers,
                )
                .map_err(repair_fault)?
            }
            Err(error) => return Err(unavailable(error).into()),
        };
    let through = intent.map_or_else(
        || Lsn(source.watermark.logged_through()),
        |intent| intent.resolved_through(),
    );
    records
        .require_resolved_through(through)
        .map_err(repair_fault)?;
    if let Some(verified) = intent {
        journal.complete(verified).map_err(repair_fault)?;
        tracing::info!(
            namespace_id = namespace.raw(),
            space_id = %target.identity().space().0,
            resolved_lsn = through.raw(),
            "space records repair reconciled"
        );
    }
    Ok(records)
}

/// The last LSN the opened generation applied.
fn applied_lsn(
    records: &ResidentSpaceRecords,
    identity: SpaceIdentity,
) -> Result<Lsn, OpenFailure> {
    let next = records
        .try_read(identity)
        .and_then(|read| read.with_phase_snapshot(|error| error, |snapshot| snapshot.frontier()))
        .map_err(unavailable)?
        .next_lsn();
    Ok(Lsn(next.saturating_sub(1)))
}

/// A journal with no room for another intent refuses this open for now;
/// any other refusal faults the slot.
fn begin_refusal(error: SpaceRepairJournalError) -> OpenFailure {
    match error {
        SpaceRepairJournalError::Occupied => unavailable(error).into(),
        error => repair_fault(error),
    }
}

fn repair_fault(error: impl std::fmt::Display) -> OpenFailure {
    tracing::error!(error = %error, "space records repair admission failed");
    OpenFailure::RepairFault(error.to_string())
}

/// Crash-test fixtures that change a space's generation under a running
/// shard. Each takes effect when the slot opens: a resident slot they
/// concern is withdrawn first, so the next request reopens it.
#[cfg(feature = "wal-crash-test-hooks")]
pub mod fixtures {
    use std::num::NonZeroU64;

    use brain_metadata::SpacePlacements;
    use brain_ops::OpError;
    use brain_planner::executor::context::NamespaceStores;
    use brain_storage::{NamespacePaths, SpaceGenerationPaths, SpaceIdentity};

    use super::super::super::custody::NamespaceCustody;
    use super::super::super::errors::{custody_refusal, unavailable};
    use super::super::SlotKey;
    use super::SlotSource;

    /// The marker that asks the next open of a space to destroy its
    /// generation root first.
    fn retirement_marker(paths: &NamespacePaths, key: SlotKey) -> std::path::PathBuf {
        paths
            .root()
            .join(format!("retire-generation-{}", key.space().0))
    }

    /// Destroy the generation root of `key`'s placement when its retirement
    /// marker exists, then remove the marker.
    pub fn retire_marked_root(
        source: &SlotSource,
        custody: &NamespaceCustody,
        signer: &brain_crypto::LogSigner,
        key: SlotKey,
    ) -> Result<(), OpError> {
        let catalog = source.stores.catalog();
        let paths = catalog
            .lookup(key.namespace())
            .ok_or_else(|| unavailable("namespace address is unavailable"))?;
        let marker = retirement_marker(&paths, key);
        match std::fs::metadata(&marker) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(unavailable(error)),
        }
        let control = source.stores.get(key.namespace()).map_err(OpError::from)?;
        let placement = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .and_then(|placements| placements.lookup(key.space()))
            .map_err(unavailable)?
            .ok_or_else(|| unavailable("retirement fixture requires a placement"))?;
        let scope = brain_metadata::GenerationKeyScope::new(placement.intent().identity())
            .map_err(unavailable)?;
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(unavailable)?
            .as_millis();
        let now_ms = u64::try_from(now_ms).map_err(unavailable)?;
        custody
            .write(|keystore, _ring| Ok(keystore.destroy_root(signer, scope.names(), now_ms)))
            .map_err(custody_refusal)?
            .map_err(unavailable)?;
        std::fs::remove_file(marker).map_err(unavailable)
    }

    /// Whether a resident generation must reopen: its retirement marker
    /// exists or its records file is gone.
    pub fn reopens(stores: &NamespaceStores, key: SlotKey, identity: SpaceIdentity) -> bool {
        let catalog = stores.catalog();
        let Some(paths) = catalog.lookup(key.namespace()) else {
            return true;
        };
        if retirement_marker(&paths, key).exists() {
            return true;
        }
        SpaceGenerationPaths::new(catalog.shard_root(), &paths, identity)
            .map_or(true, |generation| !generation.records().is_file())
    }

    /// The generation a test substituted for `selected` with a replacement
    /// marker, or `selected` itself.
    pub fn selected_identity(
        stores: &NamespaceStores,
        selected: SpaceIdentity,
    ) -> Result<SpaceIdentity, OpError> {
        let paths = NamespacePaths::at(stores.catalog().shard_root(), selected.namespace());
        let marker = paths
            .root()
            .join(format!("replace-generation-{}", selected.space().0));
        let bytes = match std::fs::read(marker) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(selected),
            Err(error) => return Err(unavailable(error)),
        };
        let generation = uuid::Uuid::from_slice(&bytes).map_err(unavailable)?;
        SpaceIdentity::new(selected.namespace(), selected.space(), generation).map_err(unavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shard::space_recovery::check_configured_space_grace;

    #[test]
    fn memories_space_store_carries_configured_grace() {
        check_configured_space_grace(
            |stores, custody, key, proof, expected_grace, expected_retention| {
                let stage = if proof.is_some() {
                    "repair reopen"
                } else {
                    "normal open"
                };
                let mut source = SlotSource::new(stores.clone(), RedbCommittedWatermark::new());
                if let Some(proof) = proof {
                    source = source.with_reconciled_wal(proof);
                }
                let bounds = RegistryBounds::for_shard(brain_core::bounds::active(), 1);
                let (ready, published) = open_slot(
                    &source,
                    &custody,
                    key,
                    &bounds,
                    SpaceReadCapacity::new(1).unwrap(),
                    expected_retention,
                    |_| Ok(()),
                )
                .unwrap()
                .into_parts();
                let writer = ready.records().try_write(published.identity()).unwrap();
                let grace = writer
                    .resident()
                    .commit_with_records(
                        published.placement(),
                        std::convert::identity,
                        |db, _txn| Ok(db.forget_grace()),
                    )
                    .unwrap();
                assert_eq!(grace, expected_grace, "{stage}");
            },
        );
    }
}
