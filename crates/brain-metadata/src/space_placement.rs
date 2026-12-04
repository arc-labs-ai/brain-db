//! Namespace control rows for durable physical space placement.
//!
//! The repository commits control state only. Its values do not authorize
//! file opens, key minting, rename, or native replies. Provisioning verifies
//! staged and published artifacts under the lifecycle lease before asking for
//! the corresponding transition.

use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::Bound;

use brain_core::SpaceId;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use redb::{
    Database, Durability, ReadableDatabase, ReadableTable, ReadableTableMetadata, TableDefinition,
    TableHandle, WriteTransaction,
};

type Key = [u8; 32];
type PlacementTable = TableDefinition<'static, &'static Key, &'static [u8]>;
type PendingTable = TableDefinition<'static, &'static Key, &'static [u8; 16]>;

const PLACEMENTS: PlacementTable = TableDefinition::new("space_placements_v1");
const PENDING: PendingTable = TableDefinition::new("space_pending_v1");
const ROW_VERSION: u8 = 2;
const RECORDS_LAYOUT_EPOCH: u32 = 2;
const INTENT_LEN: usize = 74;
const EVIDENCE_LEN: usize = 36;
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

/// Persisted local file binding and opaque custody identity. This is data,
/// distinct from a verified descriptor or permission to open it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecordsEvidence {
    key_binding: [u8; 16],
    device: u64,
    inode: NonZeroU64,
}

impl RecordsEvidence {
    pub fn new(key_binding: [u8; 16], device: u64, inode: u64) -> Result<Self, PlacementError> {
        if key_binding == [0; 16] {
            return Err(PlacementError::InvalidEvidence);
        }
        let inode = NonZeroU64::new(inode).ok_or(PlacementError::InvalidEvidence)?;
        Ok(Self {
            key_binding,
            device,
            inode,
        })
    }

    #[must_use]
    pub fn key_binding(self) -> [u8; 16] {
        self.key_binding
    }

    #[must_use]
    pub fn device(self) -> u64 {
        self.device
    }

    #[must_use]
    pub fn inode(self) -> u64 {
        self.inode.get()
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
    #[error("unsupported placement row version {0}")]
    Version(u8),
    #[error("unknown placement state {0}")]
    State(u8),
    #[error("invalid stored placement identity")]
    Identity,
    #[error("invalid stored records evidence")]
    Evidence,
    #[error("unsupported records layout epoch {0}")]
    RecordsEpoch(u32),
    #[error("placement and pending index disagree")]
    PendingIndex,
}

#[derive(Debug, thiserror::Error)]
pub enum PlacementError {
    #[error("placement is outside the admitted namespace or has a nil selector")]
    Scope,
    #[error("records evidence requires a nonnil key binding and nonzero inode")]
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
    #[error("namespace control pending placement capacity is exhausted")]
    PendingCapacity,
    #[error("placement page exceeds {0} rows")]
    PageLimit(usize),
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
                let result = if existing.intent.request_id == intent.request_id {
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
            }
        })
    }

    /// Activate only an exact prior Prepared value after the publication owner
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

    /// Read a bounded placement batch. Callers decide which states to expose.
    pub fn placement_page(
        &self,
        after: Option<SpaceId>,
        limit: NonZeroUsize,
    ) -> Result<SpacePlacementPage, PlacementError> {
        self.page(after, limit, PageKind::All)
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
        let placements = txn.open_table(PLACEMENTS)?;
        let pending = txn.open_table(PENDING)?;
        let mut records = Vec::with_capacity(limit);
        match kind {
            PageKind::Pending => {
                for entry in pending.range::<&Key>(range)?.take(limit) {
                    let (key, _) = entry?;
                    let placement = read_placement(&placements, &pending, key.value())?
                        .ok_or(PlacementCorruption::PendingIndex)?;
                    records.push(placement);
                }
            }
            PageKind::All => {
                for entry in placements.range::<&Key>(range)?.take(limit) {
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

enum Change<T> {
    Commit(T),
    Unchanged(T),
}

enum PageKind {
    Pending,
    All,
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
    let (tag, evidence) = match placement.state {
        PlacementState::Reserved => (0, None),
        PlacementState::Initializing(evidence) => (1, Some(evidence)),
        PlacementState::Prepared(evidence) => (2, Some(evidence)),
        PlacementState::Active(evidence) => (3, Some(evidence)),
    };
    let mut bytes = Vec::with_capacity(INTENT_LEN + evidence.map_or(0, |_| EVIDENCE_LEN));
    bytes.extend([ROW_VERSION, tag]);
    let intent = placement.intent;
    bytes.extend(intent.identity.generation().as_bytes());
    bytes.extend(intent.request_id);
    bytes.extend(intent.request_digest);
    bytes.extend(intent.created_at_unix_nanos.to_be_bytes());
    if let Some(evidence) = evidence {
        bytes.extend(RECORDS_LAYOUT_EPOCH.to_be_bytes());
        bytes.extend(evidence.key_binding);
        bytes.extend(evidence.device.to_be_bytes());
        bytes.extend(evidence.inode.get().to_be_bytes());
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
    let [version, tag] = field(bytes, 0)?;
    if version != ROW_VERSION {
        return Err(PlacementCorruption::Version(version));
    }
    let expected_len = match tag {
        0 => INTENT_LEN,
        1 | 2 | 3 => INTENT_LEN + EVIDENCE_LEN,
        _ => return Err(PlacementCorruption::State(tag)),
    };
    if bytes.len() != expected_len {
        return Err(PlacementCorruption::Length);
    }
    let identity = SpaceIdentity::new(
        NamespaceUuid::from_bytes(field(key, 0)?),
        SpaceId::from(field(key, 16)?),
        SpaceId::from(field(bytes, 2)?).0,
    )
    .map_err(|_| PlacementCorruption::Identity)?;
    let intent = CreatePlacement::new(
        identity,
        field(bytes, 18)?,
        field(bytes, 34)?,
        u64::from_be_bytes(field(bytes, 66)?),
    );
    let state = if tag == 0 {
        PlacementState::Reserved
    } else {
        let epoch = u32::from_be_bytes(field(bytes, INTENT_LEN)?);
        if epoch != RECORDS_LAYOUT_EPOCH {
            return Err(PlacementCorruption::RecordsEpoch(epoch));
        }
        let evidence = RecordsEvidence::new(
            field(bytes, INTENT_LEN + 4)?,
            u64::from_be_bytes(field(bytes, INTENT_LEN + 20)?),
            u64::from_be_bytes(field(bytes, INTENT_LEN + 28)?),
        )
        .map_err(|_| PlacementCorruption::Evidence)?;
        match tag {
            1 => PlacementState::Initializing(evidence),
            2 => PlacementState::Prepared(evidence),
            3 => PlacementState::Active(evidence),
            _ => unreachable!("state tag validated before evidence"),
        }
    };
    Ok(SpacePlacement { intent, state })
}
