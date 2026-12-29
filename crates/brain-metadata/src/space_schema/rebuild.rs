use std::num::NonZeroU64;

use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::{MemoryId, NamespaceId};
use brain_storage::wal::payload::{SchemaPage, SchemaPageNext, SchemaPageSource};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::{
    ReadTransaction, ReadableTable, ReadableTableMetadata, Table, TableDefinition, WriteTransaction,
};

use crate::db::SPACE_RECORDS_OWNER_TABLE;
use crate::extraction::queue::ExtractionQueueError;
use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::space::{space_key, SpaceActivity, SpaceMetadata, SPACES_TABLE};
use crate::tables::SPACE_SCHEMA_REBUILD_STATE_TABLE;
use crate::MetadataDb;

type TicketKey = ([u8; 48], u32, [u8; 16], [u8; 32]);
const TICKETS: TableDefinition<TicketKey, u64> =
    TableDefinition::new("__space_schema_rebuild_tickets");
const STATE_BYTES: usize = 32 + 16 + 8 + 16 + 5 * 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaScan {
    Scanning {
        upper: MemoryId,
        cutoff_lsn: Lsn,
        after: Option<MemoryId>,
    },
    Exhausted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaRebuildState {
    target: SchemaGenerationId,
    scan: SchemaScan,
    examined: u64,
    replaced: u64,
    skipped: u64,
    pending: u64,
    failed: u64,
}

/// A pending source revision. Its stored key includes the exact space owner and target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaRebuildTicket {
    target: SchemaGenerationId,
    memory_id: MemoryId,
    source_revision: NonZeroU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaTicketOutcome {
    Replaced,
    Skipped,
    Failed,
}

#[derive(Debug, thiserror::Error)]
pub enum SchemaRebuildError {
    #[error("invalid schema rebuild memory id")]
    InvalidMemory,
    #[error("schema rebuild scan requires a WAL cutoff")]
    MissingCutoff,
    #[error("schema rebuild ticket requires a source revision")]
    MissingSourceRevision,
    #[error("schema rebuild target has changed")]
    StaleTarget,
    #[error("schema rebuild scan is exhausted")]
    ScanExhausted,
    #[error("schema rebuild page does not match the current scan bounds and cursor")]
    StaleCursor,
    #[error("schema rebuild cursor must advance within the scan bound")]
    InvalidCursor,
    #[error("schema rebuild counters exceed the examined candidate count")]
    InvalidCounts,
    #[error("schema rebuild counter overflow")]
    CounterOverflow,
    #[error("schema rebuild ticket is no longer pending")]
    TicketNotPending,
    #[error("schema rebuild memory already has a ticket for this target")]
    TicketAlreadyPending,
    #[error("schema rebuild belongs to a different records owner")]
    WrongOwner,
    #[error("invalid stored schema rebuild state")]
    InvalidState,
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("extraction queue: {0}")]
    Queue(#[from] ExtractionQueueError),
}

impl SchemaRebuildState {
    pub fn load(txn: &ReadTransaction) -> Result<Option<Self>, SchemaRebuildError> {
        let table = match txn.open_table(SPACE_SCHEMA_REBUILD_STATE_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let state = Self::read(&table)?;
        if let Some(state) = &state {
            state.require_active(&txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?)?;
        }
        Ok(state)
    }

    pub fn load_for_owner(
        txn: &ReadTransaction,
        identity: SpaceIdentity,
        scope: RowScope,
    ) -> Result<Option<Self>, SchemaRebuildError> {
        let owner = RebuildOwner::new(identity, scope.namespace());
        if scope.space() != identity.space() {
            return Err(SchemaRebuildError::WrongOwner);
        }
        owner.require(
            &txn.open_table(SPACE_RECORDS_OWNER_TABLE)?,
            &txn.open_table(SPACES_TABLE)?,
        )?;
        let state = Self::load(txn)?;
        if let Some(state) = &state {
            state.require_namespace(scope.namespace())?;
        }
        Ok(state)
    }

    pub fn start(
        &self,
        txn: &WriteTransaction,
        identity: SpaceIdentity,
        namespace: NamespaceId,
    ) -> Result<(), SchemaRebuildError> {
        let owner = RebuildOwner::new(identity, namespace);
        owner.require(
            &txn.open_table(SPACE_RECORDS_OWNER_TABLE)?,
            &txn.open_table(SPACES_TABLE)?,
        )?;
        self.require_namespace(namespace)?;
        self.require_active(&txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?)?;
        if *self != Self::new(self.target, self.scan)? {
            return Err(SchemaRebuildError::InvalidState);
        }
        self.write(txn)
    }

    /// Only the logged selection may create tickets; a withdrawn source settles as skipped.
    pub fn apply_page(
        txn: &WriteTransaction,
        page: &SchemaPage,
        now_unix_nanos: u64,
        mut eligible: impl FnMut(&SchemaPageSource) -> Result<bool, SchemaRebuildError>,
    ) -> Result<(), SchemaRebuildError> {
        let owner = RebuildOwner::new(page.identity(), page.namespace());
        owner.require(
            &txn.open_table(SPACE_RECORDS_OWNER_TABLE)?,
            &txn.open_table(SPACES_TABLE)?,
        )?;
        let mut state = Self::read(&txn.open_table(SPACE_SCHEMA_REBUILD_STATE_TABLE)?)?
            .ok_or(SchemaRebuildError::ScanExhausted)?;
        state.require_active(&txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?)?;
        let next = match page.next() {
            SchemaPageNext::After(after) => Some(after),
            SchemaPageNext::Exhausted => None,
        };
        state.advance_page(
            page.target(),
            SchemaScan::Scanning {
                upper: page.upper(),
                cutoff_lsn: page.cutoff_lsn(),
                after: page.expected_after(),
            },
            next,
            u64::from(page.examined()),
            page.selected().len() as u64,
        )?;

        let mut tickets = txn.open_table(TICKETS)?;
        let mut changes = Vec::with_capacity(page.selected().len());
        for source in page.selected() {
            let ticket =
                SchemaRebuildTicket::new(page.target(), source.memory_id, source.source_revision)?;
            let old = owner.find_ticket(&tickets, source.memory_id)?;
            if old
                .as_ref()
                .is_some_and(|old| old.target() == page.target())
            {
                return Err(SchemaRebuildError::TicketAlreadyPending);
            }
            let queued = eligible(source)?;
            if !queued {
                state.record_outcome(SchemaTicketOutcome::Skipped)?;
            }
            changes.push((ticket, old, queued));
        }

        let mut queue = txn.open_table(EXTRACTION_QUEUE_TABLE)?;
        for (ticket, old, queued) in changes {
            if let Some(old) = old {
                tickets.remove(owner.ticket_key(old.memory_id(), old.target()))?;
            }
            if queued {
                tickets.insert(
                    owner.ticket_key(ticket.memory_id(), ticket.target()),
                    ticket.source_revision(),
                )?;
                let memory = ticket.memory_id().to_be_bytes();
                if queue.get(memory)?.is_none() {
                    queue
                        .insert(memory, now_unix_nanos)
                        .map_err(ExtractionQueueError::from)?;
                }
            }
        }
        state.write(txn)
    }

    /// Reads the active ticket for one queued source from the owner's snapshot.
    pub fn load_ticket(
        txn: &ReadTransaction,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        memory: MemoryId,
    ) -> Result<Option<SchemaRebuildTicket>, SchemaRebuildError> {
        let Some(state) = Self::load(txn)? else {
            return Ok(None);
        };
        let table = match txn.open_table(TICKETS) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let owner = RebuildOwner::new(identity, namespace);
        Ok(owner
            .find_ticket(&table, memory)?
            .filter(|ticket| ticket.target() == state.target))
    }

    /// An obsolete queue seat inside the active scan must be claimed by a page
    /// before it can publish for the new target.
    pub fn scan_precedes(
        &self,
        txn: &ReadTransaction,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        memory: MemoryId,
    ) -> Result<bool, SchemaRebuildError> {
        let SchemaScan::Scanning { after, upper, .. } = self.scan else {
            return Ok(false);
        };
        if memory > upper || after.is_some_and(|after| memory <= after) {
            return Ok(false);
        }
        let tickets = match txn.open_table(TICKETS) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        let owner = RebuildOwner::new(identity, namespace);
        Ok(owner
            .find_ticket(&tickets, memory)?
            .is_some_and(|ticket| ticket.target() != self.target))
    }

    /// Settlement also visits obsolete tickets so they can release their queue seat.
    pub fn load_ticket_in_txn(
        txn: &WriteTransaction,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        memory: MemoryId,
    ) -> Result<Option<SchemaRebuildTicket>, SchemaRebuildError> {
        let owner = RebuildOwner::new(identity, namespace);
        owner.find_ticket(&txn.open_table(TICKETS)?, memory)
    }

    /// Withdraws the source's ticket and releases its schema work on forget or supersession.
    pub fn cancel_ticket(
        txn: &WriteTransaction,
        scope: RowScope,
        memory: MemoryId,
    ) -> Result<bool, SchemaRebuildError> {
        let mut tickets = txn.open_table(TICKETS)?;
        if tickets.is_empty()? {
            return Ok(false);
        }
        let owners = txn.open_table(SPACE_RECORDS_OWNER_TABLE)?;
        let row = owners
            .get(super::OWNER_KEY)?
            .ok_or(SchemaRebuildError::WrongOwner)?;
        let bytes = row.value();
        let owner = RebuildOwner::from_record(bytes, scope)?;
        let Some(ticket) = owner.find_ticket(&tickets, memory)? else {
            return Ok(false);
        };
        Self::finish_ticket(
            txn,
            &mut tickets,
            &owner,
            &ticket,
            SchemaTicketOutcome::Skipped,
        )?;
        Ok(true)
    }

    /// Consumes a matching ticket once. Obsolete tickets leave active counters untouched.
    pub fn account_ticket(
        txn: &WriteTransaction,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        ticket: &SchemaRebuildTicket,
        outcome: SchemaTicketOutcome,
    ) -> Result<bool, SchemaRebuildError> {
        let owner = RebuildOwner::new(identity, namespace);
        let mut table = txn.open_table(TICKETS)?;
        let key = owner.ticket_key(ticket.memory_id(), ticket.target());
        if table.get(key)?.map(|row| row.value()) != Some(ticket.source_revision()) {
            return Ok(false);
        }
        Self::finish_ticket(txn, &mut table, &owner, ticket, outcome)
    }

    fn finish_ticket(
        txn: &WriteTransaction,
        table: &mut Table<'_, TicketKey, u64>,
        owner: &RebuildOwner,
        ticket: &SchemaRebuildTicket,
        outcome: SchemaTicketOutcome,
    ) -> Result<bool, SchemaRebuildError> {
        let mut state = Self::read(&txn.open_table(SPACE_SCHEMA_REBUILD_STATE_TABLE)?)?
            .ok_or(SchemaRebuildError::InvalidState)?;
        state.require_active(&txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?)?;
        let active = ticket.target() == state.target;
        if active {
            state.record_outcome(outcome)?;
            state.write(txn)?;
        }
        table.remove(owner.ticket_key(ticket.memory_id(), ticket.target()))?;
        Ok(active)
    }

    fn require_active(
        &self,
        generations: &impl ReadableTable<(), (u64, [u8; 32])>,
    ) -> Result<(), SchemaRebuildError> {
        if generations.get(())?.map(|row| row.value().1) != Some(*self.target.as_bytes()) {
            return Err(SchemaRebuildError::StaleTarget);
        }
        Ok(())
    }

    fn require_namespace(&self, namespace: NamespaceId) -> Result<(), SchemaRebuildError> {
        if matches!(self.scan, SchemaScan::Scanning { upper, .. } if upper.namespace() != namespace)
        {
            return Err(SchemaRebuildError::WrongOwner);
        }
        Ok(())
    }

    fn read(
        table: &impl ReadableTable<(), &'static [u8]>,
    ) -> Result<Option<Self>, SchemaRebuildError> {
        table
            .get(())?
            .map(|row| Self::decode(row.value()))
            .transpose()
    }

    fn write(&self, txn: &WriteTransaction) -> Result<(), SchemaRebuildError> {
        txn.open_table(SPACE_SCHEMA_REBUILD_STATE_TABLE)?
            .insert((), self.encode().as_slice())?;
        Ok(())
    }

    fn encode(&self) -> [u8; STATE_BYTES] {
        let mut bytes = [0; STATE_BYTES];
        bytes[..32].copy_from_slice(self.target.as_bytes());
        if let SchemaScan::Scanning {
            upper,
            cutoff_lsn,
            after,
        } = self.scan
        {
            bytes[32..48].copy_from_slice(&upper.to_be_bytes());
            bytes[48..56].copy_from_slice(&cutoff_lsn.raw().to_le_bytes());
            bytes[56..72].copy_from_slice(&after.unwrap_or(MemoryId::NULL).to_be_bytes());
        }
        let (counts, _) = bytes[72..].as_chunks_mut::<8>();
        for (slot, count) in counts.iter_mut().zip([
            self.examined,
            self.replaced,
            self.skipped,
            self.pending,
            self.failed,
        ]) {
            slot.copy_from_slice(&count.to_le_bytes());
        }
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, SchemaRebuildError> {
        let bytes: &[u8; STATE_BYTES] = bytes
            .try_into()
            .map_err(|_| SchemaRebuildError::InvalidState)?;
        let (target, rest) = bytes.split_first_chunk::<32>().unwrap();
        let (upper, rest) = rest.split_first_chunk::<16>().unwrap();
        let (cutoff, rest) = rest.split_first_chunk::<8>().unwrap();
        let (after, counts) = rest.split_first_chunk::<16>().unwrap();
        let upper = MemoryId::from_be_bytes(*upper);
        let cutoff_lsn = Lsn(u64::from_le_bytes(*cutoff));
        let after = MemoryId::from_be_bytes(*after);
        let scan = if upper == MemoryId::NULL {
            if cutoff_lsn != Lsn::ZERO || after != MemoryId::NULL {
                return Err(SchemaRebuildError::InvalidState);
            }
            SchemaScan::Exhausted
        } else {
            SchemaScan::Scanning {
                upper,
                cutoff_lsn,
                after: (after != MemoryId::NULL).then_some(after),
            }
        };
        let [examined, replaced, skipped, pending, failed] =
            <&[[u8; 8]; 5]>::try_from(counts.as_chunks::<8>().0)
                .unwrap()
                .map(u64::from_le_bytes);
        Self::from_parts(
            SchemaGenerationId::from_bytes(*target),
            scan,
            examined,
            replaced,
            skipped,
            pending,
            failed,
        )
    }

    pub fn new(target: SchemaGenerationId, scan: SchemaScan) -> Result<Self, SchemaRebuildError> {
        if matches!(scan, SchemaScan::Scanning { after: Some(_), .. }) {
            return Err(SchemaRebuildError::InvalidCursor);
        }
        Self::from_parts(target, scan, 0, 0, 0, 0, 0)
    }

    pub fn from_parts(
        target: SchemaGenerationId,
        scan: SchemaScan,
        examined: u64,
        replaced: u64,
        skipped: u64,
        pending: u64,
        failed: u64,
    ) -> Result<Self, SchemaRebuildError> {
        if let SchemaScan::Scanning {
            upper,
            cutoff_lsn,
            after,
        } = scan
        {
            validate_memory_id(upper)?;
            if cutoff_lsn == Lsn::ZERO {
                return Err(SchemaRebuildError::MissingCutoff);
            }
            if let Some(after) = after {
                validate_cursor(upper, None, after)?;
            }
        }

        let accounted = replaced
            .checked_add(skipped)
            .and_then(|count| count.checked_add(pending))
            .and_then(|count| count.checked_add(failed))
            .ok_or(SchemaRebuildError::CounterOverflow)?;
        if accounted > examined {
            return Err(SchemaRebuildError::InvalidCounts);
        }

        Ok(Self {
            target,
            scan,
            examined,
            replaced,
            skipped,
            pending,
            failed,
        })
    }

    /// Advances a matching page. `None` for `next_after` exhausts the scan.
    pub fn advance_page(
        &mut self,
        target: SchemaGenerationId,
        expected_scan: SchemaScan,
        next_after: Option<MemoryId>,
        examined: u64,
        queued: u64,
    ) -> Result<(), SchemaRebuildError> {
        if target != self.target {
            return Err(SchemaRebuildError::StaleTarget);
        }
        let SchemaScan::Scanning {
            upper,
            cutoff_lsn,
            after,
        } = self.scan
        else {
            return Err(SchemaRebuildError::ScanExhausted);
        };
        if expected_scan != self.scan {
            return Err(SchemaRebuildError::StaleCursor);
        }
        let scan = if let Some(next) = next_after {
            validate_cursor(upper, after, next)?;
            SchemaScan::Scanning {
                upper,
                cutoff_lsn,
                after: Some(next),
            }
        } else {
            SchemaScan::Exhausted
        };
        if queued > examined {
            return Err(SchemaRebuildError::InvalidCounts);
        }
        let skipped = self
            .skipped
            .checked_add(examined - queued)
            .ok_or(SchemaRebuildError::CounterOverflow)?;
        let examined = self
            .examined
            .checked_add(examined)
            .ok_or(SchemaRebuildError::CounterOverflow)?;
        let pending = self
            .pending
            .checked_add(queued)
            .ok_or(SchemaRebuildError::CounterOverflow)?;

        self.scan = scan;
        self.examined = examined;
        self.skipped = skipped;
        self.pending = pending;
        Ok(())
    }

    /// Settles a live ticket loaded by its exact owner in the same transaction.
    /// On success the owner must remove that ticket when it persists the counters.
    pub fn settle_ticket(
        &mut self,
        pending_ticket: &mut Option<SchemaRebuildTicket>,
        outcome: SchemaTicketOutcome,
    ) -> Result<(), SchemaRebuildError> {
        let ticket = pending_ticket
            .as_ref()
            .ok_or(SchemaRebuildError::TicketNotPending)?;
        if ticket.target() != self.target {
            return Err(SchemaRebuildError::StaleTarget);
        }
        self.record_outcome(outcome)?;
        *pending_ticket = None;
        Ok(())
    }

    fn record_outcome(&mut self, outcome: SchemaTicketOutcome) -> Result<(), SchemaRebuildError> {
        let pending = self
            .pending
            .checked_sub(1)
            .ok_or(SchemaRebuildError::TicketNotPending)?;
        let settled = match outcome {
            SchemaTicketOutcome::Replaced => &mut self.replaced,
            SchemaTicketOutcome::Skipped => &mut self.skipped,
            SchemaTicketOutcome::Failed => &mut self.failed,
        };
        *settled = settled
            .checked_add(1)
            .ok_or(SchemaRebuildError::CounterOverflow)?;
        self.pending = pending;
        Ok(())
    }

    #[must_use]
    pub const fn target(&self) -> SchemaGenerationId {
        self.target
    }

    #[must_use]
    pub const fn scan(&self) -> SchemaScan {
        self.scan
    }

    #[must_use]
    pub const fn examined(&self) -> u64 {
        self.examined
    }

    #[must_use]
    pub const fn replaced(&self) -> u64 {
        self.replaced
    }

    #[must_use]
    pub const fn skipped(&self) -> u64 {
        self.skipped
    }

    #[must_use]
    pub const fn pending(&self) -> u64 {
        self.pending
    }

    #[must_use]
    pub const fn failed(&self) -> u64 {
        self.failed
    }
}

struct RebuildOwner {
    identity: [u8; 48],
    scope: RowScope,
}

impl RebuildOwner {
    fn new(identity: SpaceIdentity, namespace: NamespaceId) -> Self {
        let space = *identity.space().0.as_bytes();
        let mut bytes = [0; 48];
        bytes[..16].copy_from_slice(identity.namespace().as_bytes());
        bytes[16..32].copy_from_slice(&space);
        bytes[32..].copy_from_slice(identity.generation().as_bytes());
        Self {
            identity: bytes,
            scope: RowScope::from_bytes(namespace.raw(), space),
        }
    }

    fn from_record(bytes: &[u8], scope: RowScope) -> Result<Self, SchemaRebuildError> {
        let record: &[u8; 64] = bytes
            .try_into()
            .map_err(|_| SchemaRebuildError::WrongOwner)?;
        if scope.namespace().is_system() || record[16..32] != scope.space_id_bytes {
            return Err(SchemaRebuildError::WrongOwner);
        }
        let (identity, _) = record.split_first_chunk::<48>().unwrap();
        Ok(Self {
            identity: *identity,
            scope,
        })
    }

    fn require(
        &self,
        owners: &impl ReadableTable<&'static str, &'static [u8]>,
        spaces: &impl ReadableTable<[u8; 20], SpaceMetadata>,
    ) -> Result<(), SchemaRebuildError> {
        let owns_records = owners.get("generation")?.is_some_and(|row| {
            let bytes = row.value();
            bytes.len() == 64 && bytes.starts_with(&self.identity)
        });
        let space = space_key(self.scope.namespace_id, self.scope.space_id_bytes);
        if self.scope.namespace().is_system()
            || !owns_records
            || !spaces
                .get(space)?
                .is_some_and(|row| row.value().activity == SpaceActivity::Active)
        {
            return Err(SchemaRebuildError::WrongOwner);
        }
        Ok(())
    }

    fn ticket_key(&self, memory: MemoryId, target: SchemaGenerationId) -> TicketKey {
        (
            self.identity,
            self.scope.namespace_id,
            memory.to_be_bytes(),
            *target.as_bytes(),
        )
    }

    fn find_ticket(
        &self,
        tickets: &impl ReadableTable<TicketKey, u64>,
        memory: MemoryId,
    ) -> Result<Option<SchemaRebuildTicket>, SchemaRebuildError> {
        validate_memory_id(memory)?;
        if memory.namespace() != self.scope.namespace() {
            return Err(SchemaRebuildError::WrongOwner);
        }
        let first = self.ticket_key(memory, SchemaGenerationId::from_bytes([0; 32]));
        let last = self.ticket_key(memory, SchemaGenerationId::from_bytes([u8::MAX; 32]));
        let mut rows = tickets.range(first..=last)?;
        let Some((key, revision)) = rows.next().transpose()? else {
            return Ok(None);
        };
        if rows.next().transpose()?.is_some() {
            return Err(SchemaRebuildError::TicketAlreadyPending);
        }
        Ok(Some(SchemaRebuildTicket::new(
            SchemaGenerationId::from_bytes(key.value().3),
            memory,
            revision.value(),
        )?))
    }
}

impl SchemaRebuildTicket {
    pub fn new(
        target: SchemaGenerationId,
        memory_id: MemoryId,
        source_revision: u64,
    ) -> Result<Self, SchemaRebuildError> {
        validate_memory_id(memory_id)?;
        let source_revision =
            NonZeroU64::new(source_revision).ok_or(SchemaRebuildError::MissingSourceRevision)?;
        Ok(Self {
            target,
            memory_id,
            source_revision,
        })
    }

    #[must_use]
    pub const fn target(&self) -> SchemaGenerationId {
        self.target
    }

    #[must_use]
    pub const fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    #[must_use]
    pub const fn source_revision(&self) -> u64 {
        self.source_revision.get()
    }
}

fn validate_memory_id(memory_id: MemoryId) -> Result<(), SchemaRebuildError> {
    if memory_id == MemoryId::NULL || memory_id.reserved() != 0 || memory_id.namespace().is_system()
    {
        return Err(SchemaRebuildError::InvalidMemory);
    }
    Ok(())
}

fn validate_cursor(
    upper: MemoryId,
    after: Option<MemoryId>,
    next: MemoryId,
) -> Result<(), SchemaRebuildError> {
    validate_memory_id(next)?;
    if next.namespace() != upper.namespace() || next > upper || after.is_some_and(|key| next <= key)
    {
        return Err(SchemaRebuildError::InvalidCursor);
    }
    Ok(())
}
