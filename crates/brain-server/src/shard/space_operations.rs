//! Shard-owned blocking access to an authenticated space generation.

#![deny(clippy::await_holding_lock)]

use std::num::{NonZeroU64, NonZeroUsize};
#[cfg(feature = "wal-crash-test-hooks")]
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use brain_core::bounds::SlotStoreBounds;
use brain_core::{NamespaceId, RequestId, SessionId, SpaceId, TrustTier};
use brain_crypto::{FileReplica, GenerationBindingId, GenerationKeystore, KeyRing};
#[cfg(feature = "wal-crash-test-hooks")]
use brain_metadata::SpacePlacements;
use brain_metadata::{
    select_active_space, tables::memory::MemorySubject, GenerationReadKeys, PlacementState,
    PublishedSpaceRecords, SpacePlacement, SpaceRecordsError, SpaceRepairJournalError,
    SpaceRepairTarget,
};
use brain_ops::handlers::txn::TxnAuthority;
use brain_ops::index::text_indexer::{LexicalChange, LexicalUpdates};
use brain_ops::writer::{ChannelWalSink, WalSink, WalSinkError};
use brain_ops::{OpError, RedbCommittedWatermark, RequestCaller};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::{
    ResidentSpaceRead, ResidentSpaceRecords, ResidentSpaceRecordsError, ResidentSpaceUse,
};
use brain_protocol::envelope::response::TxnAbortResponse;
use brain_protocol::{TxnBeginRequest, TxnBeginResponse};
use brain_storage::wal::{Lsn, WalRecord};
#[cfg(feature = "wal-crash-test-hooks")]
use brain_storage::SpaceIdentity;
use brain_workers::workers::SpaceDerivationTarget;
use parking_lot::Mutex;
#[cfg(test)]
use {
    brain_core::{EntityId, ExtractorId, MemoryId, StatementId, StatementKind, SubjectId},
    brain_metadata::{DerivationSettlement, DerivedGraph, DerivedNode, GenerationRootKeys},
    brain_ops::write::{Phase, SpaceEncodeIntent},
    brain_protocol::envelope::response::ResponseBody,
    brain_protocol::{EncodeRequest, MemoryInspectRequest, WaitMode},
    brain_storage::wal::payload::SpaceEncodePayload,
    std::sync::atomic::Ordering,
};

use super::keys::KeystoreKeySources;
use super::space_recovery::ReconciledSpaceWal;

mod adapters;
mod admin;
mod backlog;
mod create;
mod custody;
mod derivation;
mod encode;
mod errors;
mod payload_keys;
mod reads;
mod registry;
#[cfg(test)]
mod tests;
mod transaction;
mod usage;
mod writes;
#[cfg(test)]
pub use tests::published_encode_fixture;

pub use adapters::SpaceDerivationAdapter;
pub use admin::{SpaceRequeueOutcome, SpaceRequeueReport};
pub use backlog::SpaceDerivationBacklog;
use custody::{CustodyCache, NamespaceCustody};
use derivation::PendingSpaces;
use errors::{
    custody_refusal, owner_busy, owner_faulted, selection_failure, unavailable, use_refusal,
};
pub use payload_keys::PayloadKeys;
#[cfg(test)]
use reads::RecallCancellation;
use registry::{JobClass, LaneWork, PublishedRead, SlotKey};
#[cfg(test)]
use transaction::transaction_authority;
use transaction::{SettledTransaction, TransactionSettlement};
pub use usage::usage_batch_of_record;
use usage::PendingUsage;
use writes::{
    DerivationMarks, Effect, LaneCtx, LaneReply, PendingWrite, SlotJob, SlotWrite, Staged, WriteEnv,
};

/// One resident engine and its namespace custody per shard.
pub struct SpaceOperations {
    stores: NamespaceStores,
    custody: CustodyCache,
    wal: Arc<ChannelWalSink>,
    watermark: RedbCommittedWatermark,
    reconciled_wal: Option<ReconciledSpaceWal>,
    lexical: LexicalUpdates,
    derivation_backlog: SpaceDerivationBacklog,
    owner: Mutex<SpaceOwner>,
    #[cfg(feature = "wal-crash-test-hooks")]
    wal_sync_marker: Option<PathBuf>,
}

pub struct SpaceOwner {
    state: ResidentState,
    last_admission: u64,
    derivation: PendingSpaces,
}

enum ResidentState {
    Empty,
    Ready(ReadySpace),
    Writing(HeldWrite),
    PendingTransaction(Box<PendingSpaceTransaction>),
    PendingUsage(Box<PendingUsage>),
    Faulted(FaultedSpace),
    RepairFaulted,
}

struct ReadySpace {
    resident: Arc<ResidentSpaceRecords>,
    keys: Arc<GenerationReadKeys>,
    custody: NamespaceCustody,
    namespace: NamespaceId,
    placement: SpacePlacement,
    binding: GenerationBindingId,
}

/// A staged write whose WAL record is being appended: the space's writer
/// is held until the record's disposition is applied.
// Release the counted use before the resident engine and custody.
struct HeldWrite {
    operation: ResidentSpaceUse,
    ready: ReadySpace,
    admission: u64,
    write: &'static str,
}

struct PendingSpaceTransaction {
    operation: ResidentSpaceUse,
    keys: Option<PayloadKeys>,
    payload: brain_storage::wal::payload::SpaceTransactionPayload,
    ready: ReadySpace,
    admission: u64,
    transaction_id: [u8; 16],
    settlement: TransactionSettlement,
    lexical: Vec<LexicalChange>,
}

struct FaultedSpace {
    ready: ReadySpace,
    request_id: RequestId,
    lsn: Option<Lsn>,
}

/// Content facts prepared before embedding or memory identifier allocation.
#[derive(Clone, Copy)]
pub struct ContentHitQuery {
    identity: brain_storage::SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    content_hash: [u8; 32],
    session_id: SessionId,
    subject: Option<MemorySubject>,
    tier: TrustTier,
    has_active_schema: bool,
}

#[cfg(test)]
pub struct ContentHitQueryInput {
    pub identity: brain_storage::SpaceIdentity,
    pub namespace: NamespaceId,
    pub request_id: RequestId,
    pub request_digest: [u8; 32],
    pub content_hash: [u8; 32],
    pub session_id: SessionId,
    pub subject: Option<MemorySubject>,
    pub tier: TrustTier,
    pub has_active_schema: bool,
}

impl SpaceOperations {
    pub fn new(
        stores: NamespaceStores,
        custody: Option<Arc<KeystoreKeySources>>,
        wal: Arc<ChannelWalSink>,
        watermark: RedbCommittedWatermark,
    ) -> Self {
        Self {
            stores,
            custody: CustodyCache::new(custody),
            wal,
            watermark,
            reconciled_wal: None,
            lexical: LexicalUpdates::default(),
            derivation_backlog: SpaceDerivationBacklog::default(),
            owner: Mutex::new(SpaceOwner {
                state: ResidentState::Empty,
                last_admission: 0,
                derivation: PendingSpaces::default(),
            }),
            #[cfg(feature = "wal-crash-test-hooks")]
            wal_sync_marker: None,
        }
    }

    #[cfg(feature = "wal-crash-test-hooks")]
    pub fn with_wal_sync_marker(mut self, marker: Option<PathBuf>) -> Self {
        self.wal_sync_marker = marker;
        self
    }

    pub fn with_reconciled_wal(mut self, proof: ReconciledSpaceWal) -> Self {
        self.reconciled_wal = Some(proof);
        self
    }

    /// The shard's lexical indexers. Every ENCODE and transaction this owner
    /// commits is published to them after its records commit.
    pub fn with_lexical_updates(mut self, lexical: LexicalUpdates) -> Self {
        self.lexical = lexical;
        self
    }

    /// Pin a transaction to the authenticated caller's current Active exact
    /// generation, then admit it into the bounded transaction state machine.
    /// Begin-time authority comes from the active exact generation owner.
    pub async fn begin_transaction(
        self: Arc<Self>,
        caller: RequestCaller,
        request: TxnBeginRequest,
        store: &brain_ops::TxnStore,
    ) -> Result<TxnBeginResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "TXN")?;
        require_scope(&caller)?;
        let transaction_id = brain_core::TxnId(uuid::Uuid::from_bytes(request.txn_id));
        let authority = glommio::executor()
            .spawn_blocking(move || {
                let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
                let namespace = self.authenticated_namespace(&owner, &caller)?;
                let ready = self.ready_for(&mut owner, namespace, caller.space_id)?;
                let identity = ready.resident.identity();
                if ready
                    .resident
                    .transaction_receipt(transaction_id)
                    .map_err(use_refusal)?
                    .is_some()
                {
                    return Err(OpError::InvalidRequest(
                        "transaction ID has already committed in this space".into(),
                    ));
                }
                TxnAuthority::new(
                    identity,
                    namespace,
                    caller.space_id,
                    caller.space_string.clone(),
                    caller.mention_subject(),
                    caller.trust_tier(),
                    caller.connection_id,
                )
            })
            .await?;
        brain_ops::handlers::txn::begin_scoped(request, authority, store)
    }

    /// The identity a TXN_COMMIT or TXN_ABORT runs as. Neither request names
    /// an identity, so on the connection that began a delegated transaction
    /// it runs as the delegated space and subject pinned at TXN_BEGIN; only
    /// that connection, whose credential held the delegation at begin, finds
    /// the transaction. Every other caller runs as itself.
    async fn transaction_caller(
        self: Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<RequestCaller, OpError> {
        if caller.delegated {
            return Ok(caller);
        }
        let Ok(authority) = store.scoped_authority_for_connection(txn_id, caller.connection_id)
        else {
            return Ok(caller);
        };
        if authority.tier() != TrustTier::Observed {
            return Ok(caller);
        }
        let namespace = glommio::executor()
            .spawn_blocking(move || {
                self.namespace_name(authority.namespace())
                    .map(|name| (name, authority))
            })
            .await;
        let (namespace, authority) = namespace?;
        Ok(RequestCaller::from_scope(
            authority.space(),
            caller.org_id,
            caller.user_id,
            namespace,
            0,
        )
        .with_session_id(caller.connection_id)
        .with_space_string(authority.space_string().to_owned())
        .delegated(authority.subject()))
    }

    /// Revalidate a transaction request against its authenticated caller and
    /// the still-active physical generation pinned when it began.
    pub async fn authorize_transaction_request(
        self: Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<TxnAuthority, OpError> {
        self.authorize_transaction_request_with_reader(caller, txn_id, store)
            .await
            .map(|(authority, _reader)| authority)
    }

    /// Revalidate a native transaction and admit one reader of the same
    /// active exact generation, held for the request, before handlers
    /// inspect committed rows.
    pub async fn authorize_transaction_request_with_reader(
        self: Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<(TxnAuthority, ResidentSpaceRead), OpError> {
        let key = self.slot_key(&caller).await?;
        let published = self.published(key, None).await?;
        glommio::executor()
            .spawn_blocking(move || {
                let request = brain_ops::handlers::txn::TxnRequestScope::new(
                    key.namespace(),
                    caller.space_id,
                    caller.space_string.clone(),
                    caller.mention_subject(),
                    caller.trust_tier(),
                    caller.connection_id,
                )?;
                let authority = store.scoped_authority_for_request(txn_id, &request)?;
                let identity = published.identity();
                #[cfg(feature = "wal-crash-test-hooks")]
                let identity = self.fixture_selected_identity(identity)?;
                if authority.identity() != identity {
                    return Err(OpError::TxnNotFound);
                }
                let read = published.read()?;
                Ok((authority, read.records().clone()))
            })
            .await
    }

    pub async fn abort_transaction(
        self: Arc<Self>,
        caller: RequestCaller,
        transaction_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<TxnAbortResponse, OpError> {
        let caller = self
            .clone()
            .transaction_caller(caller, transaction_id, Arc::clone(&store))
            .await?;
        let authority = self
            .clone()
            .authorize_transaction_request(caller, transaction_id, Arc::clone(&store))
            .await?;
        store.abort_scoped(transaction_id, &authority)
    }

    /// Close resources on the blocking owner after dispatch admission drains.
    pub async fn close(self: Arc<Self>) {
        glommio::executor()
            .spawn_blocking(move || {
                let state = std::mem::replace(&mut self.owner.lock().state, ResidentState::Empty);
                match state {
                    ResidentState::Writing(held) => {
                        tracing::error!(
                            space = %held.ready.resident.identity().space().0,
                            write = held.write,
                            "space owner closed with an unresolved write"
                        );
                    }
                    ResidentState::PendingUsage(pending) => {
                        tracing::error!(
                            request_id = %pending.request_id().0,
                            "space owner closed with unresolved feedback"
                        );
                    }
                    ResidentState::PendingTransaction(pending) => {
                        tracing::error!(
                            space = %pending.payload.identity().space().0,
                            transaction_id = %uuid::Uuid::from_bytes(pending.transaction_id),
                            "space owner closed with an unresolved transaction"
                        );
                    }
                    ResidentState::Faulted(faulted) => {
                        tracing::debug!(
                            namespace = faulted.ready.namespace.raw(),
                            space = %faulted.ready.resident.identity().space().0,
                            request_id = %faulted.request_id.0,
                            wal_lsn = faulted.lsn.map(Lsn::raw),
                            "closing faulted space owner for startup reconciliation"
                        );
                    }
                    ResidentState::Empty
                    | ResidentState::Ready(_)
                    | ResidentState::RepairFaulted => {}
                }
            })
            .await;
    }

    /// Refuse a statement edit addressed to a claim by id. A claim lives in its generation, which
    /// serves STATEMENT_GET, STATEMENT_LIST, STATEMENT_HISTORY and RECALL; no statement-store edit
    /// reaches it.
    #[must_use]
    pub fn refuse_statement_operation(operation: &'static str) -> OpError {
        OpError::InvalidRequest(format!(
            "{operation} is not supported on an exact space: its claims are read through STATEMENT_GET, STATEMENT_LIST, STATEMENT_HISTORY and RECALL"
        ))
    }

    /// Refuse a request whose namespace-store effect would leave the exact
    /// generation untouched while reporting success.
    #[must_use]
    pub fn refuse_exact_space_operation(operation: &'static str) -> OpError {
        OpError::InvalidRequest(format!("{operation} is not supported on an exact space"))
    }

    /// Refuse a graph edit no exact generation records. A space's graph is
    /// written by extraction, ENTITY_CREATE and RELATION_CREATE only.
    #[must_use]
    pub fn refuse_graph_operation(operation: &'static str) -> OpError {
        OpError::InvalidRequest(format!(
            "{operation} is not supported on an exact space: its graph is written by extraction, ENTITY_CREATE and RELATION_CREATE"
        ))
    }

    fn namespace_name(&self, namespace: NamespaceId) -> Result<String, OpError> {
        let txn = self.stores.shared().read_txn().map_err(unavailable)?;
        brain_metadata::namespace::namespace_name(&txn, namespace)
            .map_err(unavailable)?
            .ok_or_else(|| unavailable("namespace has no registered name"))
    }

    fn authenticated_namespace(
        &self,
        owner: &SpaceOwner,
        caller: &RequestCaller,
    ) -> Result<NamespaceId, OpError> {
        owner_serves(owner)?;
        self.resolve_authenticated_namespace(caller)
    }

    fn resolve_authenticated_namespace(
        &self,
        caller: &RequestCaller,
    ) -> Result<NamespaceId, OpError> {
        let txn = self.stores.shared().read_txn().map_err(unavailable)?;
        brain_metadata::namespace::namespace_lookup_by_name(&txn, &caller.namespace)
            .map_err(unavailable)?
            .filter(|id| !id.is_system())
            .ok_or_else(|| OpError::NotFound {
                what: "space",
                detail: "no active space for this authenticated scope".into(),
            })
    }

    fn ready_for<'a>(
        &self,
        owner: &'a mut SpaceOwner,
        namespace: NamespaceId,
        space: SpaceId,
    ) -> Result<&'a mut ReadySpace, OpError> {
        self.custody
            .sources()
            .ok_or_else(|| unavailable("generation custody is unavailable"))?;

        let catalog = self.stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .ok_or_else(|| unavailable("namespace address is unavailable"))?;
        if !std::fs::symlink_metadata(paths.metadata_db())
            .map_err(unavailable)?
            .is_file()
        {
            return Err(unavailable("namespace has no existing control store"));
        }
        let control = self.stores.get(namespace).map_err(unavailable)?;
        // A generation stays resident while a read of it holds its published
        // read; until that read ends the owner serves no other space.
        if let ResidentState::Ready(ready) = &owner.state {
            let serving = (ready.namespace, ready.resident.identity().space());
            if serving != (namespace, space) && Arc::strong_count(&ready.resident) > 1 {
                return Err(owner_busy());
            }
        }
        let previous = std::mem::replace(&mut owner.state, ResidentState::Empty);
        let (custody, cached) = match previous {
            ResidentState::Ready(ready) if ready.namespace == namespace => (
                ready.custody,
                Some((ready.resident, ready.keys, ready.placement, ready.binding)),
            ),
            other => {
                drop(other);
                let custody = self.custody.existing(&paths)?;
                self.custody.release_idle();
                (custody, None)
            }
        };
        let select_with = |keystore: &mut GenerationKeystore<Arc<FileReplica>>,
                           ring: &KeyRing|
         -> Result<_, OpError> {
            #[cfg(feature = "wal-crash-test-hooks")]
            {
                let marker = paths.root().join(format!("retire-generation-{}", space.0));
                match std::fs::metadata(&marker) {
                    Ok(_) => {
                        let placement =
                            SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
                                .and_then(|placements| placements.lookup(space))
                                .map_err(unavailable)?
                                .ok_or_else(|| {
                                    unavailable("retirement fixture requires a placement")
                                })?;
                        let scope =
                            brain_metadata::GenerationKeyScope::new(placement.intent().identity())
                                .map_err(unavailable)?;
                        let signer = self
                            .custody
                            .sources()
                            .ok_or_else(|| unavailable("generation custody is unavailable"))?
                            .signer()
                            .map_err(unavailable)?;
                        keystore
                            .destroy_root(&signer, scope.names(), now_unix_nanos()? / 1_000_000)
                            .map_err(unavailable)?;
                        std::fs::remove_file(marker).map_err(unavailable)?;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(unavailable(error)),
                }
            }
            let selected = select_active_space(
                &control,
                catalog,
                namespace,
                space,
                keystore,
                ring,
                NonZeroU64::MIN,
            )
            .map_err(selection_failure)?;
            let placement = selected.placement();
            let PlacementState::Active(evidence) = placement.state() else {
                return Err(unavailable("space placement is no longer active"));
            };
            let binding =
                GenerationBindingId::from_bytes(evidence.key_binding()).map_err(unavailable)?;
            Ok((placement, binding, selected.pin().map_err(unavailable)?))
        };
        let select = || -> Result<_, OpError> {
            custody
                .write(|keystore, ring| Ok(select_with(keystore, ring)))
                .map_err(custody_refusal)?
        };
        let selection = select();
        let (placement, binding, pin) = match selection {
            Ok(selection) => selection,
            Err(error) => {
                if let Some((resident, keys, placement, binding)) = cached {
                    // Failure to select a different space does not revoke this resident.
                    if resident.identity().space() != space {
                        owner.state = ResidentState::Ready(ReadySpace {
                            resident,
                            keys,
                            custody,
                            namespace,
                            placement,
                            binding,
                        });
                    }
                }
                return Err(error);
            }
        };
        let (resident, keys) = match cached {
            Some((resident, keys, previous, _)) if previous == placement => (resident, keys),
            other => {
                drop(other);
                let resident = self.open_cold_space(owner, namespace, placement, pin, || {
                    let (reselected, _, pin) = select()?;
                    if reselected != placement {
                        return Err(unavailable("space placement changed before repair"));
                    }
                    Ok(pin)
                })?;
                let cache = SlotStoreBounds::for_machine(brain_core::bounds::active()).read_keys();
                let keys = custody
                    .read_keys(resident.identity(), binding, cache)
                    .map_err(unavailable)?;
                (Arc::new(resident), Arc::new(keys))
            }
        };
        owner.state = ResidentState::Ready(ReadySpace {
            resident,
            keys,
            custody,
            namespace,
            placement,
            binding,
        });
        Ok(ready_state(&mut owner.state))
    }

    #[cfg(feature = "wal-crash-test-hooks")]
    fn fixture_selected_identity(&self, selected: SpaceIdentity) -> Result<SpaceIdentity, OpError> {
        fixture_selected_identity(&self.stores, selected)
    }

    fn open_cold_space(
        &self,
        owner: &mut SpaceOwner,
        namespace: NamespaceId,
        placement: SpacePlacement,
        pin: PublishedSpaceRecords,
        repin: impl FnOnce() -> Result<PublishedSpaceRecords, OpError>,
    ) -> Result<ResidentSpaceRecords, OpError> {
        let cache = NonZeroUsize::new(brain_metadata::page_cache::metadata_bytes())
            .unwrap_or(NonZeroUsize::MIN);
        let catalog = self.stores.catalog();
        let Some(proof) = &self.reconciled_wal else {
            return ResidentSpaceRecords::open(pin, namespace, catalog, cache, 1)
                .map_err(unavailable);
        };
        let journal = proof
            .journal(&self.stores)
            .map_err(|error| repair_fault(owner, error))?;
        let pending = journal
            .pending()
            .map_err(|error| repair_fault(owner, error))?;
        let target = SpaceRepairTarget::from_active(namespace, placement).map_err(unavailable)?;
        let mut intent = pending.filter(|intent| {
            let original = intent.target();
            original.namespace() == namespace
                && original.identity().space() == target.identity().space()
        });
        if let Some(existing) = intent {
            if existing.target() != target
                || existing.resolved_through().raw() > proof.through().raw()
            {
                return Err(repair_fault(
                    owner,
                    "pending repair does not match the current owner or WAL prefix",
                ));
            }
        }
        let resident = match ResidentSpaceRecords::open(pin, namespace, catalog, cache, 1) {
            Ok(resident) => resident,
            Err(ResidentSpaceRecordsError::Records(SpaceRecordsError::RepairRequired)) => {
                if pending.is_some() && intent.is_none() {
                    return Err(unavailable(SpaceRepairJournalError::Occupied));
                }
                let persisted = journal
                    .begin(target, proof.through())
                    .map_err(|error| repair_fault(owner, error))?;
                intent = Some(persisted);
                let pin = repin().map_err(|error| repair_fault(owner, error))?;
                ResidentSpaceRecords::open_after_wal_reconciliation(
                    pin, namespace, catalog, cache, 1,
                )
                .map_err(|error| repair_fault(owner, error))?
            }
            Err(error) => return Err(unavailable(error)),
        };
        let through = intent.map_or_else(
            || Lsn(self.watermark.load()),
            |intent| intent.resolved_through(),
        );
        resident
            .require_resolved_through(through)
            .map_err(|error| repair_fault(owner, error))?;
        if let Some(verified) = intent {
            journal
                .complete(verified)
                .map_err(|error| repair_fault(owner, error))?;
            tracing::info!(namespace_id = namespace.raw(), space_id = %target.identity().space().0,
                resolved_lsn = through.raw(), "space records repair reconciled");
        }
        Ok(resident)
    }
}

/// The read seam over the shard's one space owner.
impl SpaceOperations {
    /// The published read of the space `key` names: its Active exact
    /// generation, that generation's read keys, and the last LSN it applied.
    ///
    /// A reader admits itself with [`PublishedRead::read`] and does its
    /// blocking work on the blocking pool, holding the published read until
    /// that work ends; each read runs on its own snapshot of the generation
    /// beside the space's writer and sees every write answered before the
    /// read was admitted. Over this owner, a request for another space is
    /// refused `Overloaded` while a published read is held. A space that was never created is
    /// refused NotFound, and a space whose generation cannot be opened or
    /// keyed is refused Unavailable. After a fault, every read of the space
    /// is refused `PermanentFault` until restart replays it.
    ///
    /// `deadline` is the request's deadline, if it has one. Over this owner,
    /// which serves one space at a time, it is not used: a read that finds
    /// the owner mid-write or resolving another request is refused
    /// `Overloaded`.
    async fn published(
        self: &Arc<Self>,
        key: SlotKey,
        _deadline: Option<Instant>,
    ) -> Result<Arc<PublishedRead>, OpError> {
        let owner = Arc::clone(self);
        glommio::executor()
            .spawn_blocking(move || owner.published_on_owner(key))
            .await
    }

    /// The owner's published read of `key`, opening its generation if the
    /// owner holds another.
    fn published_on_owner(&self, key: SlotKey) -> Result<Arc<PublishedRead>, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        owner_serves(&owner)?;
        let ready = self.ready_for(&mut owner, key.namespace(), key.space())?;
        let identity = ready.resident.identity();
        let applied = ready
            .resident
            .try_read(identity)
            .and_then(|read| {
                read.with_phase_snapshot(|error| error, |snapshot| snapshot.frontier())
            })
            .map_err(unavailable)?
            .next_lsn()
            .saturating_sub(1);
        Ok(Arc::new(PublishedRead::new(
            identity,
            ready.namespace,
            ready.placement,
            ready.binding,
            Arc::clone(&ready.resident),
            Arc::clone(&ready.keys),
            Lsn(applied),
        )))
    }
}

/// The write seam over the shard's one space owner.
impl SpaceOperations {
    /// Run one write `job` on the space `key` names and answer its result.
    ///
    /// The job is staged, its WAL record (if any) appended and synced, then
    /// applied, all while the space's writer is held; writes to one space
    /// are applied in the order they are admitted. The answer comes after
    /// the space's committed watermark and lexical indexes reflect the
    /// write. A refusal before staging leaves the space unchanged, and a
    /// refused transaction commit leaves its transaction open. After a
    /// fault, every later write to the space is refused `PermanentFault`
    /// until restart replays it.
    ///
    /// `class` picks the write's seat and `deadline` is the request's
    /// deadline, if it has one. Over this owner, which admits one write at a
    /// time, neither is used: a write that finds the owner mid-write or the
    /// shard serving another space's write is refused `Overloaded`.
    async fn submit<J: SlotJob>(
        self: &Arc<Self>,
        key: SlotKey,
        job: J,
        _class: JobClass,
        _deadline: Option<Instant>,
    ) -> Result<J::Output, OpError> {
        let (reply, answer) = LaneReply::channel();
        let write = job.into_write(reply);
        let owner = Arc::clone(self);
        let staged = glommio::executor()
            .spawn_blocking(move || owner.stage_on_owner(key, write))
            .await;
        if let Some((record, pending, admission)) = staged {
            let outcome = self.wal.append(record).await;
            self.hold_after_sync(&outcome).await;
            let owner = Arc::clone(self);
            let (lexical, finished) = glommio::executor()
                .spawn_blocking(move || owner.finish_on_owner(admission, pending, outcome))
                .await;
            self.lexical.publish_all(lexical, None).await;
            if let Some(finished) = finished {
                finished.send();
            }
        }
        answer
            .recv_async()
            .await
            .unwrap_or_else(|_| Err(OpError::Internal("space write ended unanswered".into())))
    }

    /// The space an authenticated caller addresses: its namespace by name and
    /// its space.
    async fn slot_key(self: &Arc<Self>, caller: &RequestCaller) -> Result<SlotKey, OpError> {
        require_scope(caller)?;
        let operations = Arc::clone(self);
        let resolving = caller.clone();
        let namespace = glommio::executor()
            .spawn_blocking(move || operations.resolve_authenticated_namespace(&resolving))
            .await?;
        SlotKey::new(namespace, caller.space_id)
    }

    /// Stage `write` on the owner. A write that yields a WAL record leaves
    /// the owner holding it, and is returned with its admission; every other
    /// write is answered here.
    fn stage_on_owner(
        &self,
        key: SlotKey,
        write: SlotWrite,
    ) -> Option<(WalRecord, PendingWrite, u64)> {
        let Some(mut guard) = self.owner.try_lock() else {
            write.refuse(owner_busy());
            return None;
        };
        let owner = &mut *guard;
        if let Err(refusal) = owner_serves(owner) {
            write.refuse(refusal);
            return None;
        }
        let Some(admission) = owner.last_admission.checked_add(1) else {
            write.refuse(OpError::PermanentFault(
                "space admission sequence exhausted".into(),
            ));
            return None;
        };
        let operation = match self
            .ready_for(owner, key.namespace(), key.space())
            .and_then(|ready| {
                ready
                    .resident
                    .try_acquire(ready.resident.identity())
                    .map_err(use_refusal)
            }) {
            Ok(operation) => operation,
            Err(refusal) => {
                write.refuse(refusal);
                return None;
            }
        };
        let staged = {
            let mut marks = OwnerMarks::new(self, &mut owner.derivation);
            let ready = ready_state(&mut owner.state);
            let mut ctx = LaneCtx::new(
                &operation,
                &ready.custody,
                ready.namespace,
                ready.placement,
                ready.binding,
                WriteEnv::new(&self.stores, &self.derivation_backlog, &mut marks),
            );
            writes::stage(&mut ctx, write)
        };
        match staged {
            Staged::Answered(answer) => {
                drop(operation);
                answer.send();
                None
            }
            Staged::Faulted { fault, answer } => {
                drop(operation);
                let ready = take_ready(&mut owner.state);
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id: fault.request_id(),
                    lsn: fault.lsn(),
                });
                answer.send();
                None
            }
            Staged::Append { record, pending } => {
                let ready = take_ready(&mut owner.state);
                owner.last_admission = admission;
                owner.state = ResidentState::Writing(HeldWrite {
                    operation,
                    ready,
                    admission,
                    write: pending.operation(),
                });
                Some((record, pending, admission))
            }
        }
    }

    /// Apply the owner's held write given its WAL record's disposition.
    /// Returns the lexical changes to publish and the answer to send after.
    fn finish_on_owner(
        &self,
        admission: u64,
        pending: PendingWrite,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Vec<LexicalChange>, Option<writes::Answer>) {
        let mut guard = self.owner.lock();
        let owner = &mut *guard;
        if !matches!(&owner.state, ResidentState::Writing(held) if held.admission == admission) {
            pending.refuse(OpError::Internal(
                "space write completion does not match the pending admission".into(),
            ));
            return (Vec::new(), None);
        }
        let ResidentState::Writing(held) =
            std::mem::replace(&mut owner.state, ResidentState::Empty)
        else {
            unreachable!("verified the held write while holding its lock");
        };
        let HeldWrite {
            operation, ready, ..
        } = held;
        let (effect, answer) = {
            let mut marks = OwnerMarks::new(self, &mut owner.derivation);
            let ctx = LaneCtx::new(
                &operation,
                &ready.custody,
                ready.namespace,
                ready.placement,
                ready.binding,
                WriteEnv::new(&self.stores, &self.derivation_backlog, &mut marks),
            );
            writes::finish(&ctx, pending, outcome).into_parts()
        };
        drop(operation);
        let lexical = self.settle_owner(owner, ready, effect);
        (lexical, Some(answer))
    }

    /// Return the owner to serving after a write's effect, or fault it.
    /// Advances the committed watermark through every LSN the generation
    /// applied, and answers the lexical changes to publish.
    fn settle_owner(
        &self,
        owner: &mut SpaceOwner,
        ready: ReadySpace,
        effect: Effect,
    ) -> Vec<LexicalChange> {
        match effect {
            Effect::Applied { lsn, lexical } => {
                self.watermark.commit(lsn.raw(), lsn.raw());
                owner.state = ResidentState::Ready(ready);
                lexical
            }
            Effect::Faulted { fault, applied } => {
                if let Some(lsn) = applied {
                    self.watermark.commit(lsn.raw(), lsn.raw());
                }
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id: fault.request_id(),
                    lsn: fault.lsn(),
                });
                Vec::new()
            }
        }
    }

    /// Under the crash-test hooks, a configured marker records a synced
    /// LSN and the write never settles, as if the process died after sync.
    async fn hold_after_sync(&self, outcome: &Result<Lsn, WalSinkError>) {
        #[cfg(feature = "wal-crash-test-hooks")]
        if let (Some(marker), Ok(lsn)) = (&self.wal_sync_marker, outcome) {
            std::fs::write(marker, lsn.raw().to_string())
                .expect("write post-sync crash-test marker");
            loop {
                glommio::timer::sleep(std::time::Duration::from_secs(60)).await;
            }
        }
        #[cfg(not(feature = "wal-crash-test-hooks"))]
        let _ = outcome;
    }
}

/// The owner's derivation marks: a durable hint per marked space, and the
/// in-memory set that spares a repeat mark its write.
struct OwnerMarks<'a> {
    operations: &'a SpaceOperations,
    pending: &'a mut PendingSpaces,
}

impl<'a> OwnerMarks<'a> {
    fn new(operations: &'a SpaceOperations, pending: &'a mut PendingSpaces) -> Self {
        Self {
            operations,
            pending,
        }
    }
}

impl DerivationMarks for OwnerMarks<'_> {
    fn mark(&mut self, namespace: NamespaceId, space: SpaceId) -> Result<(), OpError> {
        self.operations
            .mark_derivation_pending(self.pending, namespace, space)
    }

    fn clear(&mut self, target: SpaceDerivationTarget) -> Result<(), OpError> {
        self.operations.clear_pending_space(self.pending, target)
    }
}

#[cfg(feature = "wal-crash-test-hooks")]
fn fixture_selected_identity(
    stores: &NamespaceStores,
    selected: SpaceIdentity,
) -> Result<SpaceIdentity, OpError> {
    let paths =
        brain_storage::NamespacePaths::at(stores.catalog().shard_root(), selected.namespace());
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

fn repair_fault(owner: &mut SpaceOwner, error: impl std::fmt::Display) -> OpError {
    owner.state = ResidentState::RepairFaulted;
    tracing::error!(error = %error, "space records repair admission failed");
    unavailable(error)
}

fn ready_state(state: &mut ResidentState) -> &mut ReadySpace {
    let ResidentState::Ready(ready) = state else {
        unreachable!("admission holds the ready space");
    };
    ready
}

fn take_ready(state: &mut ResidentState) -> ReadySpace {
    let ResidentState::Ready(ready) = std::mem::replace(state, ResidentState::Empty) else {
        unreachable!("admission holds the ready space");
    };
    ready
}

fn require_scope(caller: &RequestCaller) -> Result<(), OpError> {
    if caller.space_id == SpaceId::NIL || caller.namespace.is_empty() {
        return Err(OpError::Unauthorized(
            "operation requires an authenticated namespace and space".into(),
        ));
    }
    Ok(())
}

fn now_unix_nanos() -> Result<u64, OpError> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(unavailable)?
        .as_nanos();
    u64::try_from(nanos)
        .map_err(|_| OpError::PermanentFault("transaction clock exceeds u64".into()))
}

/// An owner that is mid-operation or faulted serves no new request.
fn owner_serves(owner: &SpaceOwner) -> Result<(), OpError> {
    match &owner.state {
        ResidentState::Writing(_)
        | ResidentState::PendingTransaction(_)
        | ResidentState::PendingUsage(_) => Err(owner_busy()),
        ResidentState::Faulted(_) | ResidentState::RepairFaulted => Err(owner_faulted()),
        ResidentState::Empty | ResidentState::Ready(_) => Ok(()),
    }
}
