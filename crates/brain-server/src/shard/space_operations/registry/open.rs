//! Cold open of one space slot, on the blocking pool.
//!
//! An open selects the space's active placement under its namespace custody,
//! has the caller charge the generation against the shard's budget, then
//! opens the generation's records with this slot's store bounds and read lane.
//! A generation the WAL reconciliation left unresolved is repaired through
//! the shard's repair journal exactly once before it serves. Nothing an open
//! fails on stays open: its records and custody handle drop with it.

use std::num::NonZeroU64;
use std::sync::Arc;

use brain_core::bounds::SlotStoreBounds;
use brain_crypto::GenerationBindingId;
use brain_metadata::{
    select_active_space, PlacementState, PublishedSpaceRecords, SpacePlacement, SpaceRecordsError,
    SpaceRepairJournalError, SpaceRepairTarget,
};
use brain_ops::{OpError, RedbCommittedWatermark};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::{ResidentSpaceRecords, ResidentSpaceRecordsError, SpaceReadCapacity};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;

use super::super::custody::{CustodyCache, NamespaceCustody};
use super::super::errors::{custody_refusal, selection_failure, unavailable};
use super::residency::RegistryBounds;
use super::slot::{PublishedRead, ReadySlot};
use super::SlotKey;
use crate::shard::space_recovery::ReconciledSpaceWal;

/// Where slots open their generations from: the shard's namespace stores, its
/// committed WAL frontier, and the startup reconciliation proof when replay
/// produced one.
pub struct SlotSource {
    stores: NamespaceStores,
    watermark: RedbCommittedWatermark,
    reconciled: Option<ReconciledSpaceWal>,
}

#[cfg_attr(not(test), expect(dead_code))]
impl SlotSource {
    pub fn new(stores: NamespaceStores, watermark: RedbCommittedWatermark) -> Self {
        Self {
            stores,
            watermark,
            reconciled: None,
        }
    }

    /// Generations opened from here are checked against, and repaired up to,
    /// the WAL prefix `proof` reconciled.
    #[expect(dead_code)]
    pub fn with_reconciled_wal(mut self, proof: ReconciledSpaceWal) -> Self {
        self.reconciled = Some(proof);
        self
    }
}

/// Why a cold open did not produce a ready slot.
#[derive(Debug)]
pub enum OpenFailure {
    /// The shard has no room for the generation now; it can be opened once a
    /// resident space is evicted or a draining one closes.
    Exhausted,
    /// The repair journal refused the generation's reopen. The slot refuses
    /// every operation until the shard restarts.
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

/// Open the active generation of `key`. `admit` charges the selected
/// generation before its records open; its refusal ends the open with
/// nothing opened. Blocking pool only.
pub fn open_slot(
    source: &SlotSource,
    custody: &CustodyCache,
    key: SlotKey,
    bounds: &RegistryBounds,
    read_capacity: SpaceReadCapacity,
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
    let custody = custody.existing(&paths)?;
    let selected = select(source, &custody, key)?;
    let identity = selected.pin.identity();
    let (placement, binding) = (selected.placement, selected.binding);
    admit(identity)?;
    let store = bounds.slot_store();
    let records = open_records(source, &custody, key, selected, read_capacity, store)?;
    let keys = custody
        .read_keys(identity, binding, store.read_keys())
        .map_err(unavailable)?;
    let applied_lsn = applied_lsn(&records, identity)?;
    let records = Arc::new(records);
    Ok(OpenedSlot {
        ready: ReadySlot::new(Arc::clone(&records), custody),
        published: PublishedRead::new(
            identity,
            namespace,
            placement,
            binding,
            records,
            Arc::new(keys),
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
    let control = source.stores.get(key.namespace()).map_err(unavailable)?;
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
/// generation that needs repair is reopened for replay under a persisted
/// repair intent, and every generation must have resolved the WAL through
/// the reconciled prefix (or its intent's) before it serves. The records run
/// on `store`'s page cache and segment bounds.
fn open_records(
    source: &SlotSource,
    custody: &NamespaceCustody,
    key: SlotKey,
    selected: Selected,
    readers: SpaceReadCapacity,
    store: SlotStoreBounds,
) -> Result<ResidentSpaceRecords, OpenFailure> {
    let namespace = key.namespace();
    let catalog = source.stores.catalog();
    let Selected { placement, pin, .. } = selected;
    let Some(proof) = &source.reconciled else {
        return ResidentSpaceRecords::open_with_readers(pin, namespace, catalog, store, 1, readers)
            .map_err(|error| unavailable(error).into());
    };
    let journal = proof.journal(&source.stores).map_err(repair_fault)?;
    let pending = journal.pending().map_err(repair_fault)?;
    let target = SpaceRepairTarget::from_active(namespace, placement).map_err(unavailable)?;
    let mut intent = pending.filter(|intent| {
        let original = intent.target();
        original.namespace() == namespace
            && original.identity().space() == target.identity().space()
    });
    if let Some(existing) = intent {
        if existing.target() != target || existing.resolved_through().raw() > proof.through().raw()
        {
            return Err(repair_fault(
                "pending repair does not match the current owner or WAL prefix",
            ));
        }
    }
    let records =
        match ResidentSpaceRecords::open_with_readers(pin, namespace, catalog, store, 1, readers) {
            Ok(records) => records,
            Err(ResidentSpaceRecordsError::Records(SpaceRecordsError::RepairRequired)) => {
                if pending.is_some() && intent.is_none() {
                    return Err(unavailable(SpaceRepairJournalError::Occupied).into());
                }
                let persisted = journal
                    .begin(target, proof.through())
                    .map_err(repair_fault)?;
                intent = Some(persisted);
                let reselected = select(source, custody, key).map_err(repair_fault)?;
                if reselected.placement != placement {
                    return Err(repair_fault("space placement changed before repair"));
                }
                ResidentSpaceRecords::open_after_wal_reconciliation_with_readers(
                    reselected.pin,
                    namespace,
                    catalog,
                    store,
                    1,
                    readers,
                )
                .map_err(repair_fault)?
            }
            Err(error) => return Err(unavailable(error).into()),
        };
    let through = intent.map_or_else(
        || Lsn(source.watermark.load()),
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

fn repair_fault(error: impl std::fmt::Display) -> OpenFailure {
    tracing::error!(error = %error, "space records repair admission failed");
    OpenFailure::RepairFault(error.to_string())
}
