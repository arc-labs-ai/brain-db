//! Namespace control rows for durable physical space placement.
//!
//! The repository commits control state only. Its values do not authorize
//! file opens, key minting, rename, or native replies. Provisioning verifies
//! staged and published artifacts under the lifecycle lease before asking for
//! the corresponding transition.

use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::Bound;

use brain_core::SpaceId;
use brain_storage::{GenerationFileIdentity, NamespaceUuid, SpaceIdentity};
use redb::{
    Database, Durability, ReadableDatabase, ReadableTable, ReadableTableMetadata, TableDefinition,
    TableHandle, WriteTransaction,
};

type Key = [u8; 32];
type PlacementTable = TableDefinition<'static, &'static Key, &'static [u8]>;
type PendingTable = TableDefinition<'static, &'static Key, &'static [u8; 16]>;

const PLACEMENTS: PlacementTable = TableDefinition::new("space_placements");
const PENDING: PendingTable = TableDefinition::new("space_pending");
const INTENT_LEN: usize = 73;
const EVIDENCE_LEN: usize = 32;
const RETIRE_REQUEST_LEN: usize = 16;
const MAX_PAGE_ROWS: usize = 256;

/// An authenticated create reserves this exact generation and request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CreatePlacement {
    identity: SpaceIdentity,
    request_id: [u8; 16],
    request_digest: [u8; 32],
    created_at_unix_nanos: u64,
}

impl CreatePlacement {
    #[must_use]
    pub fn new(
        identity: SpaceIdentity,
        request_id: [u8; 16],
        request_digest: [u8; 32],
        created_at_unix_nanos: u64,
    ) -> Self {
        Self {
            identity,
            request_id,
            request_digest,
            created_at_unix_nanos,
        }
    }

    #[must_use]
    pub fn identity(self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn request_id(self) -> [u8; 16] {
        self.request_id
    }

    #[must_use]
    pub fn request_digest(self) -> [u8; 32] {
        self.request_digest
    }

    #[must_use]
    pub fn created_at_unix_nanos(self) -> u64 {
        self.created_at_unix_nanos
    }
}

/// Persisted custody binding and the durable identity of the generation's
/// records file. This is data, distinct from a verified descriptor or
/// permission to open it, and it names no filesystem location.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecordsEvidence {
    key_binding: [u8; 16],
    file: GenerationFileIdentity,
}

impl RecordsEvidence {
    pub fn new(
        key_binding: [u8; 16],
        file: GenerationFileIdentity,
    ) -> Result<Self, PlacementError> {
        if key_binding == [0; 16] {
            return Err(PlacementError::InvalidEvidence);
        }
        Ok(Self { key_binding, file })
    }

    #[must_use]
    pub fn key_binding(self) -> [u8; 16] {
        self.key_binding
    }

    #[must_use]
    pub fn file(self) -> GenerationFileIdentity {
        self.file
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlacementState {
    Reserved,
    /// Exact staged inode/custody attested before the first writable engine open.
    /// This record is pending evidence, not an engine repair capability.
    Initializing(RecordsEvidence),
    Prepared(RecordsEvidence),
    Active(RecordsEvidence),
    /// A delete request has claimed the active generation. Readers and
    /// writers are refused and a create of the same space waits; the row is
    /// removed when the generation is erased, or returns to `Active` when the
    /// delete was never logged.
    Retiring {
        evidence: RecordsEvidence,
        request_id: [u8; 16],
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpacePlacement {
    intent: CreatePlacement,
    state: PlacementState,
}

impl SpacePlacement {
    #[must_use]
    pub fn intent(self) -> CreatePlacement {
        self.intent
    }

    #[must_use]
    pub fn state(self) -> PlacementState {
        self.state
    }
}

/// What removing one exact generation's placement row found.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlacementRemoval {
    /// The generation's active or retiring row was removed.
    Removed(SpacePlacement),
    /// The space has no placement row.
    Absent,
    /// The row names another generation of the space, which stays.
    OtherGeneration(SpacePlacement),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReservePlacement {
    Reserved(SpacePlacement),
    Retry(SpacePlacement),
    Pending(SpacePlacement),
    ExistingActive(SpacePlacement),
}

#[derive(Debug, Eq, PartialEq)]
pub struct SpacePlacementPage {
    records: Vec<SpacePlacement>,
    next_after: Option<SpaceId>,
}

impl SpacePlacementPage {
    #[must_use]
    pub fn into_parts(self) -> (Vec<SpacePlacement>, Option<SpaceId>) {
        (self.records, self.next_after)
    }
}

#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum PlacementCorruption {
    #[error("placement table and pending index must both exist")]
    MissingTables,
    #[error("invalid stored placement row length")]
    Length,
    #[error("unknown placement state {0}")]
    State(u8),
    #[error("invalid stored placement identity")]
    Identity,
    #[error("invalid stored records evidence")]
    Evidence,
    #[error("placement and pending index disagree")]
    PendingIndex,
}

#[derive(Debug, thiserror::Error)]
pub enum PlacementError {
    #[error("placement is outside the admitted namespace or has a nil selector")]
    Scope,
    #[error("records evidence requires a nonnil key binding and records file identity")]
    InvalidEvidence,
    #[error("request ID already names a different create input")]
    RequestConflict,
    #[error("placement changed before the requested transition")]
    StalePlacement,
    #[error("placement must have matching initialization attestation before preparation")]
    NotInitializing,
    #[error("placement must be prepared before activation")]
    NotPrepared,
    #[error("prepared or active placement already has different evidence")]
    EvidenceConflict,
    #[error("space has no placement")]
    Missing,
    #[error("placement is still being created")]
    CreationPending,
    #[error("placement is retiring under another delete request")]
    RetiringElsewhere,
    #[error("placement is not retiring under this delete request")]
    NotRetiring,
    #[error("namespace control pending placement capacity is exhausted")]
    PendingCapacity,
    #[error("placement page exceeds {0} rows")]
    PageLimit(usize),
    #[error(transparent)]
    Summary(#[from] crate::space_summary::SpaceSummaryError),
    #[error(transparent)]
    Corruption(#[from] PlacementCorruption),
    #[error("placement read/write transaction: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("placement table: {0}")]
    Table(#[from] redb::TableError),
    #[error("placement storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("placement durability: {0}")]
    Durability(#[from] redb::SetDurabilityError),
    #[error("placement commit outcome requires reconciliation: {0}")]
    Commit(#[from] redb::CommitError),
}

/// Transactions for one admitted namespace control database. The caller
/// supplies its durable namespace and executes writes off the reactor.
pub struct SpacePlacements<'db> {
    db: &'db Database,
    namespace: NamespaceUuid,
    pending_limit: NonZeroU64,
}

impl<'db> SpacePlacements<'db> {
    pub fn new(
        db: &'db Database,
        namespace: NamespaceUuid,
        pending_limit: NonZeroU64,
    ) -> Result<Self, PlacementError> {
        if namespace.as_bytes() == &[0; 16] {
            return Err(PlacementError::Scope);
        }
        Ok(Self {
            db,
            namespace,
            pending_limit,
        })
    }

    /// Create the tables together during admitted control-store initialization.
    /// Normal operations refuse missing tables instead of recreating an index.
    pub fn initialize(&self) -> Result<(), PlacementError> {
        let mut txn = self.db.begin_write()?;
        txn.set_durability(Durability::Immediate)?;
        match table_presence(&txn)? {
            (true, true) => {
                txn.open_table(PLACEMENTS)?;
                txn.open_table(PENDING)?;
                return Ok(());
            }
            (false, false) => {
                txn.open_table(PLACEMENTS)?;
                txn.open_table(PENDING)?;
            }
            _ => return Err(PlacementCorruption::MissingTables.into()),
        }
        txn.commit()?;
        Ok(())
    }

    pub fn lookup(&self, space: SpaceId) -> Result<Option<SpacePlacement>, PlacementError> {
        let key = self.checked_key(space)?;
        let txn = self.db.begin_read()?;
        let placements = txn.open_table(PLACEMENTS)?;
        let pending = txn.open_table(PENDING)?;
        read_placement(&placements, &pending, &key)
    }

    /// Serializes contenders for the same logical space. A retry supplies the
    /// same request and digest and receives the original generation and time.
    pub fn reserve(&self, intent: CreatePlacement) -> Result<ReservePlacement, PlacementError> {
        let key = self.intent_key(intent)?;
        self.change(|txn| {
            let mut placements = txn.open_table(PLACEMENTS)?;
            let mut pending = txn.open_table(PENDING)?;
            if let Some(existing) = read_placement(&placements, &pending, &key)? {
                let result = if matches!(existing.state, PlacementState::Retiring { .. }) {
                    ReservePlacement::Pending(existing)
                } else if existing.intent.request_id == intent.request_id {
                    if existing.intent.request_digest != intent.request_digest {
                        return Err(PlacementError::RequestConflict);
                    }
                    ReservePlacement::Retry(existing)
                } else if matches!(existing.state, PlacementState::Active(_)) {
                    ReservePlacement::ExistingActive(existing)
                } else {
                    ReservePlacement::Pending(existing)
                };
                return Ok(Change::Unchanged(result));
            }
            // This bound is on the exact namespace control file passed to the owner.
            if pending.len()? >= self.pending_limit.get() {
                return Err(PlacementError::PendingCapacity);
            }
            let placement = SpacePlacement {
                intent,
                state: PlacementState::Reserved,
            };
            placements.insert(&key, encode(placement).as_slice())?;
            pending.insert(&key, intent.identity.generation().as_bytes())?;
            Ok(Change::Commit(ReservePlacement::Reserved(placement)))
        })
    }

    /// Attest the synced exclusive stage and custody binding before the first
    /// writable engine open. This commits facts, not a repair/open capability.
    pub fn attest_initializing(
        &self,
        intent: CreatePlacement,
        evidence: RecordsEvidence,
    ) -> Result<SpacePlacement, PlacementError> {
        let key = self.intent_key(intent)?;
        self.change(|txn| {
            let mut placements = txn.open_table(PLACEMENTS)?;
            let pending = txn.open_table(PENDING)?;
            let existing = read_placement(&placements, &pending, &key)?
                .filter(|placement| placement.intent == intent)
                .ok_or(PlacementError::StalePlacement)?;
            match existing.state {
                PlacementState::Reserved => {
                    let initializing = SpacePlacement {
                        intent,
                        state: PlacementState::Initializing(evidence),
                    };
                    placements.insert(&key, encode(initializing).as_slice())?;
                    Ok(Change::Commit(initializing))
                }
                PlacementState::Initializing(stored)
                | PlacementState::Prepared(stored)
                | PlacementState::Active(stored)
                    if stored == evidence =>
                {
                    Ok(Change::Unchanged(existing))
                }
                PlacementState::Retiring { .. } => Err(PlacementError::StalePlacement),
                _ => Err(PlacementError::EvidenceConflict),
            }
        })
    }

    /// Record evidence supplied by the staged-generation verifier.
    pub fn prepare(
        &self,
        intent: CreatePlacement,
        evidence: RecordsEvidence,
    ) -> Result<SpacePlacement, PlacementError> {
        let key = self.intent_key(intent)?;
        self.change(|txn| {
            let mut placements = txn.open_table(PLACEMENTS)?;
            let pending = txn.open_table(PENDING)?;
            let existing = read_placement(&placements, &pending, &key)?
                .filter(|placement| placement.intent == intent)
                .ok_or(PlacementError::StalePlacement)?;
            match existing.state {
                PlacementState::Initializing(stored) if stored == evidence => {
                    let prepared = SpacePlacement {
                        intent,
                        state: PlacementState::Prepared(evidence),
                    };
                    placements.insert(&key, encode(prepared).as_slice())?;
                    Ok(Change::Commit(prepared))
                }
                PlacementState::Prepared(stored) | PlacementState::Active(stored)
                    if stored == evidence =>
                {
                    Ok(Change::Unchanged(existing))
                }
                PlacementState::Initializing(_)
                | PlacementState::Prepared(_)
                | PlacementState::Active(_) => Err(PlacementError::EvidenceConflict),
                PlacementState::Reserved => Err(PlacementError::NotInitializing),
                PlacementState::Retiring { .. } => Err(PlacementError::StalePlacement),
            }
        })
    }

    /// Activate only an exact Prepared value after the publication owner
    /// has verified the final generation and synced its parent directory.
    pub fn activate(&self, prepared: SpacePlacement) -> Result<SpacePlacement, PlacementError> {
        let PlacementState::Prepared(evidence) = prepared.state else {
            return Err(PlacementError::NotPrepared);
        };
        let key = self.intent_key(prepared.intent)?;
        let active = SpacePlacement {
            state: PlacementState::Active(evidence),
            ..prepared
        };
        self.change(|txn| {
            let mut placements = txn.open_table(PLACEMENTS)?;
            let mut pending = txn.open_table(PENDING)?;
            let existing = read_placement(&placements, &pending, &key)?;
            if existing == Some(active) {
                return Ok(Change::Unchanged(active));
            }
            if existing != Some(prepared) {
                return Err(PlacementError::StalePlacement);
            }
            placements.insert(&key, encode(active).as_slice())?;
            pending.remove(&key)?;
            Ok(Change::Commit(active))
        })
    }

    /// Read a bounded space-ID-ordered batch of pending intents for recovery.
    pub fn pending_page(
        &self,
        after: Option<SpaceId>,
        limit: NonZeroUsize,
    ) -> Result<SpacePlacementPage, PlacementError> {
        self.page(after, limit, PageKind::Pending)
    }

    /// Maximum number of placements returned in a page.
    pub const MAX_PAGE_SIZE: NonZeroUsize = NonZeroUsize::new(MAX_PAGE_ROWS).unwrap();

    /// Read a bounded placement batch. Callers decide which states to expose.
    pub fn placement_page(
        &self,
        after: Option<SpaceId>,
        limit: NonZeroUsize,
    ) -> Result<SpacePlacementPage, PlacementError> {
        self.page(after, limit, PageKind::All)
    }

    /// Read a placement batch for a namespace that may have no catalog yet.
    pub fn catalog_page(
        &self,
        after: Option<SpaceId>,
        limit: NonZeroUsize,
    ) -> Result<SpacePlacementPage, PlacementError> {
        self.page(after, limit, PageKind::Catalog)
    }

    fn page(
        &self,
        after: Option<SpaceId>,
        limit: NonZeroUsize,
        kind: PageKind,
    ) -> Result<SpacePlacementPage, PlacementError> {
        let limit = limit.get();
        if limit > MAX_PAGE_ROWS {
            return Err(PlacementError::PageLimit(MAX_PAGE_ROWS));
        }
        let lower = match after {
            Some(space) => Bound::Excluded(self.checked_key(space)?),
            None => Bound::Included(key(self.namespace, [0; 16])),
        };
        let upper = key(self.namespace, [u8::MAX; 16]);
        let range = (lower.as_ref(), Bound::Included(&upper));
        let txn = self.db.begin_read()?;
        let placements = txn.open_table(PLACEMENTS);
        let pending = txn.open_table(PENDING);
        let (placements, pending) = match (placements, pending, &kind) {
            (
                Err(redb::TableError::TableDoesNotExist(_)),
                Err(redb::TableError::TableDoesNotExist(_)),
                PageKind::Catalog,
            ) => {
                return Ok(SpacePlacementPage {
                    records: Vec::new(),
                    next_after: None,
                });
            }
            (placements, pending, _) => (placements?, pending?),
        };
        let mut records = Vec::with_capacity(limit);
        match kind {
            PageKind::Pending => {
                for entry in pending.range(range)?.take(limit) {
                    let (key, _) = entry?;
                    let placement = read_placement(&placements, &pending, key.value())?
                        .ok_or(PlacementCorruption::PendingIndex)?;
                    records.push(placement);
                }
            }
            PageKind::All | PageKind::Catalog => {
                for entry in placements.range(range)?.take(limit) {
                    let (key, value) = entry?;
                    let placement = decode(key.value(), value.value())?;
                    check_pending(&pending, key.value(), Some(placement))?;
                    records.push(placement);
                }
            }
        }
        // A full batch has a cursor. The next batch may be empty.
        let next_after = records
            .last()
            .filter(|_| records.len() == limit)
            .map(|record| record.intent.identity.space());
        Ok(SpacePlacementPage {
            records,
            next_after,
        })
    }

    fn checked_key(&self, space: SpaceId) -> Result<Key, PlacementError> {
        if space.0.is_nil() {
            return Err(PlacementError::Scope);
        }
        Ok(key(self.namespace, *space.0.as_bytes()))
    }

    fn intent_key(&self, intent: CreatePlacement) -> Result<Key, PlacementError> {
        if intent.identity.namespace() != self.namespace {
            return Err(PlacementError::Scope);
        }
        self.checked_key(intent.identity.space())
    }

    fn change<T>(
        &self,
        action: impl FnOnce(&WriteTransaction) -> Result<Change<T>, PlacementError>,
    ) -> Result<T, PlacementError> {
        let mut txn = self.db.begin_write()?;
        txn.set_durability(Durability::Immediate)?;
        if table_presence(&txn)? != (true, true) {
            return Err(PlacementCorruption::MissingTables.into());
        }
        match action(&txn)? {
            Change::Commit(result) => {
                txn.commit()?;
                Ok(result)
            }
            Change::Unchanged(result) => Ok(result),
        }
    }
}

/// Claim the active generation `identity` for the delete `request_id` inside
/// the caller's transaction. A repeat of the same request finds its own claim
/// unchanged. A pending create, another delete's claim, another generation and
/// a missing row are refused with nothing written.
pub fn mark_retiring(
    txn: &WriteTransaction,
    identity: SpaceIdentity,
    request_id: [u8; 16],
) -> Result<SpacePlacement, PlacementError> {
    let key = identity_key(identity)?;
    let (mut placements, pending) = open_checked(txn)?;
    let existing = exact(read_placement(&placements, &pending, &key)?, identity)?;
    match existing.state {
        PlacementState::Active(evidence) => {
            let retiring = SpacePlacement {
                state: PlacementState::Retiring {
                    evidence,
                    request_id,
                },
                ..existing
            };
            placements.insert(&key, encode(retiring).as_slice())?;
            Ok(retiring)
        }
        PlacementState::Retiring {
            request_id: claimed,
            ..
        } if claimed == request_id => Ok(existing),
        PlacementState::Retiring { .. } => Err(PlacementError::RetiringElsewhere),
        PlacementState::Reserved
        | PlacementState::Initializing(_)
        | PlacementState::Prepared(_) => Err(PlacementError::CreationPending),
    }
}

/// Return the generation claimed by the delete `request_id` to `Active`
/// inside the caller's transaction. An already active generation is
/// unchanged; any other state is refused with nothing written.
pub fn revert_retiring(
    txn: &WriteTransaction,
    identity: SpaceIdentity,
    request_id: [u8; 16],
) -> Result<SpacePlacement, PlacementError> {
    let key = identity_key(identity)?;
    let (mut placements, pending) = open_checked(txn)?;
    let existing = exact(read_placement(&placements, &pending, &key)?, identity)?;
    match existing.state {
        PlacementState::Retiring {
            evidence,
            request_id: claimed,
        } if claimed == request_id => {
            let active = SpacePlacement {
                state: PlacementState::Active(evidence),
                ..existing
            };
            placements.insert(&key, encode(active).as_slice())?;
            Ok(active)
        }
        PlacementState::Active(_) => Ok(existing),
        _ => Err(PlacementError::NotRetiring),
    }
}

/// Remove the active or retiring row of exactly `identity`, and its space
/// summary, inside the caller's transaction. A missing row and another
/// generation's row are left as found; a generation still being created is
/// refused.
pub fn remove_exact(
    txn: &WriteTransaction,
    identity: SpaceIdentity,
) -> Result<PlacementRemoval, PlacementError> {
    let key = identity_key(identity)?;
    let (mut placements, pending) = open_checked(txn)?;
    let Some(existing) = read_placement(&placements, &pending, &key)? else {
        return Ok(PlacementRemoval::Absent);
    };
    if existing.intent.identity != identity {
        return Ok(PlacementRemoval::OtherGeneration(existing));
    }
    match existing.state {
        PlacementState::Active(_) | PlacementState::Retiring { .. } => {
            placements.remove(&key)?;
            crate::space_summary::remove(txn, identity)?;
            Ok(PlacementRemoval::Removed(existing))
        }
        PlacementState::Reserved
        | PlacementState::Initializing(_)
        | PlacementState::Prepared(_) => Err(PlacementError::CreationPending),
    }
}

/// Whether the placement of `space` in `namespace` is retiring, read inside
/// the caller's transaction. A control store without placement tables holds
/// no placement.
pub fn is_retiring(
    txn: &WriteTransaction,
    namespace: NamespaceUuid,
    space: SpaceId,
) -> Result<bool, PlacementError> {
    if namespace.as_bytes() == &[0; 16] || space.0.is_nil() {
        return Err(PlacementError::Scope);
    }
    match table_presence(txn)? {
        (false, false) => return Ok(false),
        (true, true) => {}
        _ => return Err(PlacementCorruption::MissingTables.into()),
    }
    let placements = txn.open_table(PLACEMENTS)?;
    let pending = txn.open_table(PENDING)?;
    let placement = read_placement(&placements, &pending, &key(namespace, *space.0.as_bytes()))?;
    Ok(matches!(
        placement.map(SpacePlacement::state),
        Some(PlacementState::Retiring { .. })
    ))
}

type CheckedTables<'txn> = (
    redb::Table<'txn, &'static Key, &'static [u8]>,
    redb::Table<'txn, &'static Key, &'static [u8; 16]>,
);

fn open_checked(txn: &WriteTransaction) -> Result<CheckedTables<'_>, PlacementError> {
    if table_presence(txn)? != (true, true) {
        return Err(PlacementCorruption::MissingTables.into());
    }
    Ok((txn.open_table(PLACEMENTS)?, txn.open_table(PENDING)?))
}

fn identity_key(identity: SpaceIdentity) -> Result<Key, PlacementError> {
    if identity.namespace().as_bytes() == &[0; 16] || identity.space().0.is_nil() {
        return Err(PlacementError::Scope);
    }
    Ok(key(identity.namespace(), *identity.space().0.as_bytes()))
}

fn exact(
    placement: Option<SpacePlacement>,
    identity: SpaceIdentity,
) -> Result<SpacePlacement, PlacementError> {
    let placement = placement.ok_or(PlacementError::Missing)?;
    if placement.intent.identity != identity {
        return Err(PlacementError::StalePlacement);
    }
    Ok(placement)
}

enum Change<T> {
    Commit(T),
    Unchanged(T),
}

enum PageKind {
    Pending,
    All,
    Catalog,
}

fn table_presence(txn: &WriteTransaction) -> Result<(bool, bool), PlacementError> {
    let mut placements = false;
    let mut pending = false;
    for table in txn.list_tables()? {
        placements |= table.name() == PLACEMENTS.name();
        pending |= table.name() == PENDING.name();
        if placements && pending {
            break;
        }
    }
    Ok((placements, pending))
}

fn key(namespace: NamespaceUuid, space: [u8; 16]) -> Key {
    let mut key = [0; 32];
    key[..16].copy_from_slice(namespace.as_bytes());
    key[16..].copy_from_slice(&space);
    key
}

fn read_placement(
    placements: &impl ReadableTable<&'static Key, &'static [u8]>,
    pending: &impl ReadableTable<&'static Key, &'static [u8; 16]>,
    key: &Key,
) -> Result<Option<SpacePlacement>, PlacementError> {
    let placement = placements
        .get(key)?
        .map(|value| decode(key, value.value()))
        .transpose()?;
    check_pending(pending, key, placement)?;
    Ok(placement)
}

fn check_pending(
    pending: &impl ReadableTable<&'static Key, &'static [u8; 16]>,
    key: &Key,
    placement: Option<SpacePlacement>,
) -> Result<(), PlacementError> {
    let expected = match placement {
        Some(SpacePlacement {
            intent,
            state:
                PlacementState::Reserved | PlacementState::Initializing(_) | PlacementState::Prepared(_),
        }) => Some(*intent.identity.generation().as_bytes()),
        _ => None,
    };
    let stored = pending.get(key)?.map(|value| *value.value());
    if stored != expected {
        return Err(PlacementCorruption::PendingIndex.into());
    }
    Ok(())
}

fn encode(placement: SpacePlacement) -> Vec<u8> {
    let (tag, evidence, retire_request) = match placement.state {
        PlacementState::Reserved => (0, None, None),
        PlacementState::Initializing(evidence) => (1, Some(evidence), None),
        PlacementState::Prepared(evidence) => (2, Some(evidence), None),
        PlacementState::Active(evidence) => (3, Some(evidence), None),
        PlacementState::Retiring {
            evidence,
            request_id,
        } => (4, Some(evidence), Some(request_id)),
    };
    let mut bytes = Vec::with_capacity(
        INTENT_LEN
            + evidence.map_or(0, |_| EVIDENCE_LEN)
            + retire_request.map_or(0, |_| RETIRE_REQUEST_LEN),
    );
    bytes.push(tag);
    let intent = placement.intent;
    bytes.extend(intent.identity.generation().as_bytes());
    bytes.extend(intent.request_id);
    bytes.extend(intent.request_digest);
    bytes.extend(intent.created_at_unix_nanos.to_be_bytes());
    if let Some(evidence) = evidence {
        bytes.extend(evidence.key_binding);
        bytes.extend(evidence.file.as_bytes());
    }
    if let Some(request_id) = retire_request {
        bytes.extend(request_id);
    }
    bytes
}

fn field<const N: usize>(bytes: &[u8], offset: usize) -> Result<[u8; N], PlacementCorruption> {
    bytes
        .get(offset..offset + N)
        .and_then(|field| field.try_into().ok())
        .ok_or(PlacementCorruption::Length)
}

fn decode(key: &Key, bytes: &[u8]) -> Result<SpacePlacement, PlacementCorruption> {
    let [tag] = field(bytes, 0)?;
    let expected_len = match tag {
        0 => INTENT_LEN,
        1..=3 => INTENT_LEN + EVIDENCE_LEN,
        4 => INTENT_LEN + EVIDENCE_LEN + RETIRE_REQUEST_LEN,
        _ => return Err(PlacementCorruption::State(tag)),
    };
    if bytes.len() != expected_len {
        return Err(PlacementCorruption::Length);
    }
    let identity = SpaceIdentity::new(
        NamespaceUuid::from_bytes(field(key, 0)?),
        SpaceId::from(field(key, 16)?),
        SpaceId::from(field(bytes, 1)?).0,
    )
    .map_err(|_| PlacementCorruption::Identity)?;
    let intent = CreatePlacement::new(
        identity,
        field(bytes, 17)?,
        field(bytes, 33)?,
        u64::from_be_bytes(field(bytes, 65)?),
    );
    let state = if tag == 0 {
        PlacementState::Reserved
    } else {
        let file = GenerationFileIdentity::new(field(bytes, INTENT_LEN + 16)?)
            .map_err(|_| PlacementCorruption::Evidence)?;
        let evidence = RecordsEvidence::new(field(bytes, INTENT_LEN)?, file)
            .map_err(|_| PlacementCorruption::Evidence)?;
        match tag {
            1 => PlacementState::Initializing(evidence),
            2 => PlacementState::Prepared(evidence),
            3 => PlacementState::Active(evidence),
            4 => PlacementState::Retiring {
                evidence,
                request_id: field(bytes, INTENT_LEN + EVIDENCE_LEN)?,
            },
            _ => unreachable!("state tag validated before evidence"),
        }
    };
    Ok(SpacePlacement { intent, state })
}

#[cfg(test)]
mod tests {
    use uuid::Uuid;

    use super::*;

    const NAMESPACE: [u8; 16] = [7; 16];
    const DELETE: [u8; 16] = [0xD1; 16];

    fn fixture() -> (tempfile::TempDir, Database) {
        let directory = tempfile::tempdir().unwrap();
        let db = Database::create(directory.path().join("control.redb")).unwrap();
        repo(&db).initialize().unwrap();
        (directory, db)
    }

    fn repo(db: &Database) -> SpacePlacements<'_> {
        SpacePlacements::new(
            db,
            NamespaceUuid::from_bytes(NAMESPACE),
            NonZeroU64::new(8).unwrap(),
        )
        .unwrap()
    }

    fn identity(space: u8, generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes(NAMESPACE),
            SpaceId(Uuid::from_bytes([space; 16])),
            Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn intent(identity: SpaceIdentity, request: u8) -> CreatePlacement {
        CreatePlacement::new(identity, [request; 16], [request; 32], 9)
    }

    fn evidence() -> RecordsEvidence {
        RecordsEvidence::new([5; 16], GenerationFileIdentity::new([42; 16]).unwrap()).unwrap()
    }

    fn activate(db: &Database, identity: SpaceIdentity) -> SpacePlacement {
        let repo = repo(db);
        let intent = intent(identity, 1);
        repo.reserve(intent).unwrap();
        repo.attest_initializing(intent, evidence()).unwrap();
        let prepared = repo.prepare(intent, evidence()).unwrap();
        repo.activate(prepared).unwrap()
    }

    fn in_txn<T>(db: &Database, action: impl FnOnce(&WriteTransaction) -> T) -> T {
        let txn = db.begin_write().unwrap();
        let result = action(&txn);
        txn.commit().unwrap();
        result
    }

    #[test]
    fn a_retiring_row_round_trips_outside_the_pending_index() {
        let (_directory, db) = fixture();
        let target = identity(1, 1);
        activate(&db, target);
        let retiring = in_txn(&db, |txn| mark_retiring(txn, target, DELETE)).unwrap();
        assert_eq!(
            retiring.state(),
            PlacementState::Retiring {
                evidence: evidence(),
                request_id: DELETE
            }
        );
        let repo = repo(&db);
        assert_eq!(repo.lookup(target.space()).unwrap(), Some(retiring));
        let all = NonZeroUsize::new(8).unwrap();
        let (pending, _) = repo.pending_page(None, all).unwrap().into_parts();
        assert!(pending.is_empty());
        let (rows, _) = repo.placement_page(None, all).unwrap().into_parts();
        assert_eq!(rows, vec![retiring]);
        let bytes = encode(retiring);
        assert_eq!(bytes[0], 4);
        assert_eq!(bytes.len(), INTENT_LEN + EVIDENCE_LEN + RETIRE_REQUEST_LEN);
        let key = key(target.namespace(), *target.space().0.as_bytes());
        assert_eq!(decode(&key, &bytes), Ok(retiring));
        assert_eq!(
            decode(&key, &bytes[..bytes.len() - 1]),
            Err(PlacementCorruption::Length)
        );
    }

    #[test]
    fn a_create_of_a_retiring_space_waits() {
        let (_directory, db) = fixture();
        let target = identity(1, 1);
        let active = activate(&db, target);
        let retiring = in_txn(&db, |txn| mark_retiring(txn, target, DELETE)).unwrap();
        let repo = repo(&db);
        assert_eq!(
            repo.reserve(intent(identity(1, 2), 2)).unwrap(),
            ReservePlacement::Pending(retiring)
        );
        assert_eq!(
            repo.reserve(active.intent()).unwrap(),
            ReservePlacement::Pending(retiring)
        );
        assert!(matches!(
            repo.prepare(active.intent(), evidence()),
            Err(PlacementError::StalePlacement)
        ));
        assert!(matches!(
            repo.attest_initializing(active.intent(), evidence()),
            Err(PlacementError::StalePlacement)
        ));
    }

    #[test]
    fn only_an_exact_active_generation_can_be_marked() {
        let (_directory, db) = fixture();
        let target = identity(1, 1);
        assert!(matches!(
            in_txn(&db, |txn| mark_retiring(txn, target, DELETE)),
            Err(PlacementError::Missing)
        ));
        repo(&db).reserve(intent(target, 1)).unwrap();
        assert!(matches!(
            in_txn(&db, |txn| mark_retiring(txn, target, DELETE)),
            Err(PlacementError::CreationPending)
        ));
        let (_other, db) = fixture();
        let active = activate(&db, target);
        assert!(matches!(
            in_txn(&db, |txn| mark_retiring(txn, identity(1, 2), DELETE)),
            Err(PlacementError::StalePlacement)
        ));
        let retiring = in_txn(&db, |txn| mark_retiring(txn, target, DELETE)).unwrap();
        assert_eq!(
            in_txn(&db, |txn| mark_retiring(txn, target, DELETE)).unwrap(),
            retiring
        );
        assert!(matches!(
            in_txn(&db, |txn| mark_retiring(txn, target, [0xD2; 16])),
            Err(PlacementError::RetiringElsewhere)
        ));
        assert!(matches!(
            in_txn(&db, |txn| revert_retiring(txn, target, [0xD2; 16])),
            Err(PlacementError::NotRetiring)
        ));
        assert_eq!(
            in_txn(&db, |txn| revert_retiring(txn, target, DELETE)).unwrap(),
            active
        );
        assert_eq!(repo(&db).lookup(target.space()).unwrap(), Some(active));
    }

    #[test]
    fn remove_exact_touches_only_the_named_generation() {
        let (_directory, db) = fixture();
        let target = identity(1, 1);
        let sibling = identity(2, 1);
        let active = activate(&db, target);
        let sibling_active = activate(&db, sibling);
        let summary = crate::SpaceSummary::new("listed".into(), 1, 2, 3, 4, None, None);
        let summaries = crate::SpaceSummaries::new(&db);
        summaries
            .record(&[(target, summary.clone()), (sibling, summary.clone())])
            .unwrap();
        assert_eq!(
            in_txn(&db, |txn| remove_exact(txn, identity(1, 2))).unwrap(),
            PlacementRemoval::OtherGeneration(active)
        );
        assert_eq!(
            summaries.read(&[target]).unwrap(),
            [Some(summary.clone())],
            "another generation's removal keeps the summary"
        );
        assert_eq!(
            in_txn(&db, |txn| remove_exact(txn, target)).unwrap(),
            PlacementRemoval::Removed(active)
        );
        assert_eq!(
            in_txn(&db, |txn| remove_exact(txn, target)).unwrap(),
            PlacementRemoval::Absent
        );
        let repo = repo(&db);
        assert_eq!(repo.lookup(target.space()).unwrap(), None);
        assert_eq!(repo.lookup(sibling.space()).unwrap(), Some(sibling_active));
        assert_eq!(
            summaries.read(&[target, sibling]).unwrap(),
            [None, Some(summary)],
            "the removed placement's summary goes with it, and only its"
        );

        let pending = identity(3, 1);
        repo.reserve(intent(pending, 3)).unwrap();
        assert!(matches!(
            in_txn(&db, |txn| remove_exact(txn, pending)),
            Err(PlacementError::CreationPending)
        ));
        assert!(repo.lookup(pending.space()).unwrap().is_some());
    }
}
