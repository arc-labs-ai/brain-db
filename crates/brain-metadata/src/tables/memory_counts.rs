//! One anatomy count row per memory per records generation.
//! An absent row reads as zero, and an all-zero row is removed.

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::ops::Bound::{Excluded, Included};

use brain_core::{EntityId, EntityType, MemoryId};
use brain_storage::SpaceIdentity;
use redb::{
    Key, ReadTransaction, ReadableTable, TableDefinition, TableError, TableHandle, Value,
    WriteTransaction,
};
use uuid::Uuid;

use crate::{space_stats::OpenStatementRows, MERGE_REDIRECT_MAX_HOPS};

use super::{
    edge::{visit_memory_incident_edges, EdgeOpError},
    entity::ENTITIES_TABLE,
    entity_mention::{mentions_of_memory_bounds, ENTITY_MENTIONS_BY_MEMORY_TABLE},
    memory::{MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE},
    relation::{RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE},
    scope::RowScope,
    statement::STATEMENTS_BY_EVIDENCE_TABLE,
};

type CountKey = (u32, [u8; 16], [u8; 16], [u8; 16]);
type DirtyKey = (u32, [u8; 16], [u8; 16]);
type CountValues = (u64, u64, u64, u64, u64, u64);

const MEMORY_COUNTS: TableDefinition<'static, CountKey, CountValues> =
    TableDefinition::new("memory_counts");
const MEMORY_COUNTS_DIRTY: TableDefinition<DirtyKey, ()> =
    TableDefinition::new("memory_counts_dirty");

// Inspect totals count the active logical postings in each direction.
const INSPECT_LINK_COUNTS: TableDefinition<CountKey, (u64, u64)> =
    TableDefinition::new("memory_inspect_link_counts");

const CANDIDATE_COUNTS: TableDefinition<CountKey, CountValues> =
    TableDefinition::new("memory_counts_candidate");
type RebuildKey = (u32, [u8; 16], [u8; 16]);
const RECORDS_REVISIONS: TableDefinition<RebuildKey, u64> =
    TableDefinition::new("memory_counts_records_revisions");
type RebuildProgress = (u64, Option<[u8; 16]>, bool);
const REBUILD_PROGRESS: TableDefinition<RebuildKey, RebuildProgress> =
    TableDefinition::new("memory_counts_rebuild_progress");
const REBUILD_PAGE: usize = 256;

/// The revision of the count source rows in one records generation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RecordsRevision(u64);

impl RecordsRevision {
    fn read_from(
        table: &impl ReadableTable<RebuildKey, u64>,
        key: RebuildKey,
    ) -> Result<Self, MemoryCountError> {
        Ok(table
            .get(key)?
            .map_or_else(Self::default, |row| Self(row.value())))
    }

    fn advance(txn: &WriteTransaction, key: RebuildKey) -> Result<(), MemoryCountError> {
        let mut table = txn.open_table(RECORDS_REVISIONS)?;
        let next = Self::read_from(&table, key)?
            .0
            .checked_add(1)
            .ok_or(MemoryCountError::Overflow("records revision"))?;
        table.insert(key, next)?;
        Ok(())
    }
}

/// The anatomy counts for one memory in an exact records generation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MemoryCounts {
    statements: u64,
    entities: u64,
    people: u64,
    relations: u64,
    links_in: u64,
    links_out: u64,
}

impl MemoryCounts {
    /// Read the revision visible in a committed snapshot.
    pub fn records_revision(
        txn: &ReadTransaction,
        scope: RowScope,
        identity: SpaceIdentity,
    ) -> Result<RecordsRevision, MemoryCountError> {
        match txn.open_table(RECORDS_REVISIONS) {
            Ok(table) => RecordsRevision::read_from(&table, rebuild_key(scope, identity)),
            Err(TableError::TableDoesNotExist(_)) => Ok(RecordsRevision::default()),
            Err(error) => Err(error.into()),
        }
    }

    /// Read the revision including changes staged by this transaction.
    pub fn records_revision_in_write(
        txn: &WriteTransaction,
        scope: RowScope,
        identity: SpaceIdentity,
    ) -> Result<RecordsRevision, MemoryCountError> {
        RecordsRevision::read_from(
            &txn.open_table(RECORDS_REVISIONS)?,
            rebuild_key(scope, identity),
        )
    }

    /// Remove the generation's count rows, revision and rebuild progress, and the space's dirty markers.
    pub fn purge_memory_counts(
        txn: &WriteTransaction,
        scope: RowScope,
        identity: SpaceIdentity,
    ) -> Result<(), MemoryCountError> {
        let low = key(
            scope,
            identity.generation(),
            MemoryId::from_be_bytes([0; 16]),
        );
        let high = key(
            scope,
            identity.generation(),
            MemoryId::from_be_bytes([0xFF; 16]),
        );
        let mut table = txn.open_table(MEMORY_COUNTS)?;
        for entry in table.extract_if(low..=high, |_, _| true)? {
            entry?;
        }
        let low = dirty_key(scope, MemoryId::from_be_bytes([0; 16]));
        let high = dirty_key(scope, MemoryId::from_be_bytes([u8::MAX; 16]));
        let mut dirty = txn.open_table(MEMORY_COUNTS_DIRTY)?;
        for entry in dirty.extract_if(low..=high, |_, _| true)? {
            entry?;
        }
        let progress_key = rebuild_key(scope, identity);
        txn.open_table(RECORDS_REVISIONS)?.remove(progress_key)?;
        txn.open_table(REBUILD_PROGRESS)?.remove(progress_key)?;
        Ok(())
    }

    /// Recount one page at the pinned records snapshot's revision.
    /// Resume with the last returned memory ID and the same snapshot.
    /// A new rebuild starts with no cursor. Commit each successful step and
    /// abort the write transaction on error.
    pub fn rebuild_step(
        source: &ReadTransaction,
        txn: &WriteTransaction,
        scope: RowScope,
        identity: SpaceIdentity,
        after: Option<MemoryId>,
        limit: NonZeroUsize,
    ) -> Result<(Option<MemoryId>, bool), MemoryCountError> {
        require_rebuild_owner(txn, scope, identity)?;
        let progress_key = rebuild_key(scope, identity);
        let revision = Self::records_revision(source, scope, identity)?;
        let after = after.map(MemoryId::to_be_bytes);
        if after.is_some() {
            let (pinned, last, complete) = rebuild_progress(txn, progress_key)?;
            if RecordsRevision(pinned) != revision {
                return Err(MemoryCountError::RevisionMoved);
            }
            if (last, complete) != (after, false) {
                return Err(MemoryCountError::StaleRebuildCursor);
            }
        }

        let index = source.open_table(MEMORIES_BY_SCOPE_TABLE)?;
        let bound = |memory| (scope.namespace_id, scope.space_id_bytes, memory);
        let low = after.map_or(Included(bound([0; 16])), |id| Excluded(bound(id)));
        let mut entries = index.range((low, Included(bound([u8::MAX; 16]))))?;
        let mut page = Vec::new();
        let mut last = after;
        for entry in entries.by_ref().take(limit.get().min(REBUILD_PAGE)) {
            let (entry, _) = entry?;
            let id = entry.value().2;
            let memory = MemoryId::from_be_bytes(id);
            let counts = recount_memory_counts(source, scope, memory)?;
            page.push((key(scope, identity.generation(), memory), counts));
            last = Some(id);
        }
        let complete = entries.next().transpose()?.is_none();

        if after.is_none() {
            txn.delete_table(CANDIDATE_COUNTS)?;
        }
        let mut bank = txn.open_table(CANDIDATE_COUNTS)?;
        for (key, counts) in page {
            if counts != MemoryCounts::default() {
                bank.insert(key, counts.values())?;
            }
        }
        txn.open_table(REBUILD_PROGRESS)?
            .insert(progress_key, (revision.0, last, complete))?;
        Ok((last.map(MemoryId::from_be_bytes), complete))
    }

    /// Switch banks only when the completed rebuild matches the current records revision.
    /// Abort the transaction on error.
    pub fn publish_rebuilt(
        txn: &WriteTransaction,
        scope: RowScope,
        identity: SpaceIdentity,
        cursor: Option<MemoryId>,
    ) -> Result<(), MemoryCountError> {
        require_rebuild_owner(txn, scope, identity)?;
        let progress_key = rebuild_key(scope, identity);
        let (revision, last, complete) = rebuild_progress(txn, progress_key)?;
        if !complete || last != cursor.map(MemoryId::to_be_bytes) {
            return Err(MemoryCountError::StaleRebuildCursor);
        }
        if RecordsRevision(revision) != Self::records_revision_in_write(txn, scope, identity)? {
            return Err(MemoryCountError::RevisionMoved);
        }
        txn.delete_table(MEMORY_COUNTS)?;
        txn.rename_table(CANDIDATE_COUNTS, MEMORY_COUNTS)?;
        txn.open_table(REBUILD_PROGRESS)?.remove(progress_key)?;
        Ok(())
    }

    pub const fn statements(self) -> u64 {
        self.statements
    }

    pub const fn entities(self) -> u64 {
        self.entities
    }

    /// Count of entities whose resolved type is Person.
    pub const fn people(self) -> u64 {
        self.people
    }

    pub const fn relations(self) -> u64 {
        self.relations
    }

    pub const fn links_in(self) -> u64 {
        self.links_in
    }

    pub const fn links_out(self) -> u64 {
        self.links_out
    }

    /// Read up to limit dirty memory IDs in one exact space.
    pub fn dirty_memories(
        txn: &ReadTransaction,
        scope: RowScope,
        limit: usize,
    ) -> Result<Vec<MemoryId>, MemoryCountError> {
        dirty_batch(&txn.open_table(MEMORY_COUNTS_DIRTY)?, scope, limit)
    }

    /// Recount up to `limit` marked memories from this write transaction.
    /// Commit the corrected counts and marker removals together. Abort on error.
    pub fn drain_dirty(
        txn: &WriteTransaction,
        scope: RowScope,
        identity: SpaceIdentity,
        limit: NonZeroUsize,
    ) -> Result<usize, MemoryCountError> {
        require_rebuild_owner(txn, scope, identity)?;
        let memories = dirty_batch(&txn.open_table(MEMORY_COUNTS_DIRTY)?, scope, limit.get())?;
        let mut table = txn.open_table(MEMORY_COUNTS)?;
        for &memory in &memories {
            let counts = recount_from(txn, scope, memory)?;
            let key = key(scope, identity.generation(), memory);
            if counts == Self::default() {
                table.remove(key)?;
            } else {
                table.insert(key, counts.values())?;
            }
            Self::clear_dirty(txn, scope, memory)?;
        }
        Ok(memories.len())
    }

    /// Mark a memory for recount in the transaction that changes its source rows.
    pub fn mark_dirty(
        txn: &WriteTransaction,
        scope: RowScope,
        identity: SpaceIdentity,
        memory: MemoryId,
    ) -> Result<(), MemoryCountError> {
        RecordsRevision::advance(txn, rebuild_key(scope, identity))?;
        txn.open_table(MEMORY_COUNTS_DIRTY)?
            .insert(dirty_key(scope, memory), ())?;
        Ok(())
    }

    /// Acknowledge the recount in the transaction that stores its result.
    pub fn clear_dirty(
        txn: &WriteTransaction,
        scope: RowScope,
        memory: MemoryId,
    ) -> Result<(), MemoryCountError> {
        txn.open_table(MEMORY_COUNTS_DIRTY)?
            .remove(dirty_key(scope, memory))?;
        Ok(())
    }

    fn from_values(
        (statements, entities, relations, links_in, links_out, people): CountValues,
    ) -> Self {
        Self {
            statements,
            entities,
            people,
            relations,
            links_in,
            links_out,
        }
    }

    fn values(self) -> CountValues {
        (
            self.statements,
            self.entities,
            self.relations,
            self.links_in,
            self.links_out,
            self.people,
        )
    }
}

/// Changes to the anatomy counts, applied together or rejected in full.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MemoryCountDelta {
    statements: i64,
    entities: i64,
    people: i64,
    relations: i64,
    links_in: i64,
    links_out: i64,
}

impl MemoryCountDelta {
    pub const fn new(
        statements: i64,
        entities: i64,
        relations: i64,
        links_in: i64,
        links_out: i64,
    ) -> Self {
        Self {
            statements,
            entities,
            people: 0,
            relations,
            links_in,
            links_out,
        }
    }

    pub const fn entity_change(entities: i64, people: i64) -> Self {
        Self {
            people,
            ..Self::new(0, entities, 0, 0, 0)
        }
    }
}

/// A refused count operation. A rejected delta leaves the row untouched.
/// The caller must abort its write transaction when applying a delta fails.
#[derive(Debug, thiserror::Error)]
pub enum MemoryCountError {
    #[error("memory counts belong to another records generation")]
    ForeignGeneration,
    #[error("memory count {0} exceeds u64")]
    Overflow(&'static str),
    #[error("entity {0:?} exceeds the merge redirect limit")]
    MergeRedirectCycle(EntityId),
    #[error("memory {memory:?} refers to missing {kind} evidence row {row:?}")]
    DanglingEvidence {
        memory: MemoryId,
        kind: &'static str,
        row: [u8; 16],
    },
    #[error("memory count rebuild bank is missing")]
    MissingRebuildBank,
    #[error("memory count rebuild cursor is stale or incomplete")]
    StaleRebuildCursor,
    #[error("records changed since the memory count rebuild began; restart the rebuild")]
    RevisionMoved,
    #[error("could not read the records owner")]
    RecordsOwner(#[source] Box<crate::SpaceRecordsError>),
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    Edge(#[from] EdgeOpError),
}

fn adjust(value: u64, delta: i64, field: &'static str) -> Result<u64, MemoryCountError> {
    value
        .checked_add_signed(delta)
        .ok_or(MemoryCountError::Overflow(field))
}

fn dirty_batch(
    table: &impl ReadableTable<DirtyKey, ()>,
    scope: RowScope,
    limit: usize,
) -> Result<Vec<MemoryId>, MemoryCountError> {
    let low = dirty_key(scope, MemoryId::from_be_bytes([0; 16]));
    let high = dirty_key(scope, MemoryId::from_be_bytes([u8::MAX; 16]));
    table
        .range(low..=high)?
        .take(limit)
        .map(|entry| Ok(MemoryId::from_be_bytes(entry?.0.value().2)))
        .collect()
}

fn dirty_key(scope: RowScope, memory: MemoryId) -> DirtyKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        memory.to_be_bytes(),
    )
}

fn key(scope: RowScope, generation: Uuid, memory: MemoryId) -> CountKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        *generation.as_bytes(),
        memory.to_be_bytes(),
    )
}

fn rebuild_key(scope: RowScope, identity: SpaceIdentity) -> RebuildKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        *identity.generation().as_bytes(),
    )
}

fn require_rebuild_owner(
    txn: &WriteTransaction,
    scope: RowScope,
    identity: SpaceIdentity,
) -> Result<(), MemoryCountError> {
    let owner = crate::PublishedSpaceRecords::read_records_owner(txn)
        .map_err(|error| MemoryCountError::RecordsOwner(Box::new(error)))?;
    let spaces = txn.open_table(super::space::SPACES_TABLE)?;
    if owner != Some(identity)
        || scope.space() != identity.space()
        || spaces
            .get(super::space::space_key(
                scope.namespace_id,
                scope.space_id_bytes,
            ))?
            .is_none()
    {
        return Err(MemoryCountError::ForeignGeneration);
    }
    Ok(())
}

fn rebuild_progress(
    txn: &WriteTransaction,
    key: RebuildKey,
) -> Result<RebuildProgress, MemoryCountError> {
    if !txn
        .list_tables()?
        .any(|table| table.name() == CANDIDATE_COUNTS.name())
    {
        return Err(MemoryCountError::MissingRebuildBank);
    }
    txn.open_table(REBUILD_PROGRESS)?
        .get(key)?
        .map(|row| row.value())
        .ok_or(MemoryCountError::MissingRebuildBank)
}

pub fn materialize(txn: &WriteTransaction) -> Result<(), redb::TableError> {
    txn.open_table(MEMORY_COUNTS)?;
    txn.open_table(RECORDS_REVISIONS)?;
    txn.open_table(INSPECT_LINK_COUNTS)?;
    txn.open_table(MEMORY_COUNTS_DIRTY).map(drop)
}

pub fn purge_inspect_link_counts(
    txn: &WriteTransaction,
    scope: RowScope,
) -> Result<(), MemoryCountError> {
    let low = (scope.namespace_id, scope.space_id_bytes, [0; 16], [0; 16]);
    let high = (
        scope.namespace_id,
        scope.space_id_bytes,
        [u8::MAX; 16],
        [u8::MAX; 16],
    );
    let mut counts = txn.open_table(INSPECT_LINK_COUNTS)?;
    for entry in counts.extract_if(low..=high, |_, _| true)? {
        entry?;
    }
    Ok(())
}

pub fn adjust_inspect_link_count(
    txn: &WriteTransaction,
    scope: RowScope,
    identity: SpaceIdentity,
    memory: MemoryId,
    incoming: bool,
    delta: i64,
) -> Result<(), MemoryCountError> {
    let mut counts = txn.open_table(INSPECT_LINK_COUNTS)?;
    let key = key(scope, identity.generation(), memory);
    let (mut outgoing, mut inbound) = counts.get(key)?.map_or((0, 0), |row| row.value());
    let count = if incoming {
        &mut inbound
    } else {
        &mut outgoing
    };
    *count = adjust(*count, delta, "inspect links")?;
    if (outgoing, inbound) == (0, 0) {
        counts.remove(key)?;
    } else {
        counts.insert(key, (outgoing, inbound))?;
    }
    Ok(())
}

pub fn read_inspect_link_count(
    txn: &ReadTransaction,
    scope: RowScope,
    identity: SpaceIdentity,
    memory: MemoryId,
    incoming: bool,
) -> Result<Option<u64>, MemoryCountError> {
    if txn
        .open_table(MEMORY_COUNTS_DIRTY)?
        .get(dirty_key(scope, memory))?
        .is_some()
    {
        return Ok(None);
    }
    let counts = txn.open_table(INSPECT_LINK_COUNTS)?;
    let (outgoing, inbound) = counts
        .get(key(scope, identity.generation(), memory))?
        .map_or((0, 0), |row| row.value());
    Ok(Some(if incoming { inbound } else { outgoing }))
}

/// Apply the complete delta in the transaction that changes the source rows.
/// An underflow clamps the affected count to zero and marks the memory dirty.
/// A count change or clamp advances the revision in that transaction.
/// The caller must abort that transaction on error.
pub fn apply_memory_count_delta(
    txn: &WriteTransaction,
    scope: RowScope,
    identity: SpaceIdentity,
    memory: MemoryId,
    delta: MemoryCountDelta,
) -> Result<(), MemoryCountError> {
    let mut table = txn.open_table(MEMORY_COUNTS)?;
    let key = key(scope, identity.generation(), memory);
    let before = table.get(key)?.map_or_else(MemoryCounts::default, |row| {
        MemoryCounts::from_values(row.value())
    });
    let mut repairs = [None; 6];
    let mut repair_count = 0;
    let mut apply = |value, delta: i64, field| {
        if delta < 0 && delta.unsigned_abs() > value {
            repairs[repair_count] = Some((field, value, delta));
            repair_count += 1;
            Ok(0)
        } else {
            adjust(value, delta, field)
        }
    };
    let after = MemoryCounts {
        statements: apply(before.statements, delta.statements, "statements")?,
        entities: apply(before.entities, delta.entities, "entities")?,
        people: apply(before.people, delta.people, "people")?,
        relations: apply(before.relations, delta.relations, "relations")?,
        links_in: apply(before.links_in, delta.links_in, "links_in")?,
        links_out: apply(before.links_out, delta.links_out, "links_out")?,
    };
    if after != before || repair_count != 0 {
        RecordsRevision::advance(txn, rebuild_key(scope, identity))?;
    }
    if after != before {
        if after == MemoryCounts::default() {
            table.remove(key)?;
        } else {
            table.insert(key, after.values())?;
        }
    }
    if repair_count != 0 {
        txn.open_table(MEMORY_COUNTS_DIRTY)?
            .insert(dirty_key(scope, memory), ())?;
        for (field, stored_value, requested_delta) in repairs.into_iter().flatten() {
            tracing::warn!(
                memory_id = %Uuid::from_bytes(memory.to_be_bytes()).simple(),
                field,
                stored_value,
                requested_delta,
                "memory count clamped and marked for recount"
            );
        }
    }
    Ok(())
}

/// Read one count row for a reference owned by the pinned records identity.
/// An absent row in that generation reads as zero. Use
/// `read_memory_counts_with_dirty` when reporting an exact total.
pub fn read_memory_counts(
    txn: &ReadTransaction,
    scope: RowScope,
    pinned: SpaceIdentity,
    requested: SpaceIdentity,
    memory: MemoryId,
) -> Result<MemoryCounts, MemoryCountError> {
    if pinned != requested {
        return Err(MemoryCountError::ForeignGeneration);
    }
    let table = txn.open_table(MEMORY_COUNTS)?;
    let counts = table
        .get(key(scope, pinned.generation(), memory))?
        .map_or_else(MemoryCounts::default, |row| {
            MemoryCounts::from_values(row.value())
        });
    Ok(counts)
}

/// Read the stored counts and their dirty marker from one snapshot.
pub fn read_memory_counts_with_dirty(
    txn: &ReadTransaction,
    scope: RowScope,
    pinned: SpaceIdentity,
    requested: SpaceIdentity,
    memory: MemoryId,
) -> Result<(MemoryCounts, bool), MemoryCountError> {
    let counts = read_memory_counts(txn, scope, pinned, requested, memory)?;
    let dirty = txn
        .open_table(MEMORY_COUNTS_DIRTY)?
        .get(dirty_key(scope, memory))?
        .is_some();
    Ok((counts, dirty))
}

/// Recount readable statements, cited entities, current relations, and scoped
/// memory-to-memory links from one committed snapshot.
/// A memory counts each entity it cites once after following merge redirects.
/// Tombstoned and unknown entities still count while cited.
pub fn recount_memory_counts(
    txn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<MemoryCounts, MemoryCountError> {
    recount_from(txn, scope, memory)
}

trait RecountSource: OpenStatementRows {
    fn open_rows<K: Key + 'static, V: Value + 'static>(
        &self,
        table: TableDefinition<'static, K, V>,
    ) -> Result<impl ReadableTable<K, V>, TableError>;

    fn visit_links(
        &self,
        memory: MemoryId,
        visit: impl FnMut(bool, MemoryId) -> Result<(), MemoryCountError>,
    ) -> Result<(), MemoryCountError>;
}

impl RecountSource for ReadTransaction {
    fn open_rows<K: Key + 'static, V: Value + 'static>(
        &self,
        table: TableDefinition<'static, K, V>,
    ) -> Result<impl ReadableTable<K, V>, TableError> {
        self.open_table(table)
    }

    fn visit_links(
        &self,
        memory: MemoryId,
        mut visit: impl FnMut(bool, MemoryId) -> Result<(), MemoryCountError>,
    ) -> Result<(), MemoryCountError> {
        visit_memory_incident_edges(
            self,
            memory,
            count_edge_error,
            || Ok(()),
            |incoming, _, peer, _| visit(incoming, peer),
        )
    }
}

impl RecountSource for WriteTransaction {
    fn open_rows<K: Key + 'static, V: Value + 'static>(
        &self,
        table: TableDefinition<'static, K, V>,
    ) -> Result<impl ReadableTable<K, V>, TableError> {
        self.open_table(table)
    }

    fn visit_links(
        &self,
        memory: MemoryId,
        mut visit: impl FnMut(bool, MemoryId) -> Result<(), MemoryCountError>,
    ) -> Result<(), MemoryCountError> {
        visit_memory_incident_edges(
            self,
            memory,
            count_edge_error,
            || Ok(()),
            |incoming, _, peer, _| visit(incoming, peer),
        )
    }
}

fn count_edge_error(error: EdgeOpError) -> MemoryCountError {
    match error {
        EdgeOpError::Table(error) => error.into(),
        EdgeOpError::Storage(error) => error.into(),
        EdgeOpError::KeyDecode(_) => error.into(),
    }
}

fn recount_from(
    txn: &impl RecountSource,
    scope: RowScope,
    memory: MemoryId,
) -> Result<MemoryCounts, MemoryCountError> {
    let mut counts = MemoryCounts::default();
    let memories = txn.open_rows(MEMORIES_TABLE)?;
    let in_scope = |id: MemoryId| {
        Ok::<_, redb::StorageError>(memories.get(id.to_be_bytes())?.is_some_and(|row| {
            let row = row.value();
            scope.owns(row.namespace_id, row.space_id_bytes)
        }))
    };
    if !in_scope(memory)? {
        return Ok(counts);
    }

    let prefix = |id| {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            memory.to_be_bytes(),
            id,
        )
    };
    let statements = txn.open_statement_rows()?;
    let evidence = txn.open_rows(STATEMENTS_BY_EVIDENCE_TABLE)?;
    for entry in evidence.range(prefix([0; 16])..=prefix([u8::MAX; 16]))? {
        let (entry, _) = entry?;
        let row = entry.value().3;
        let evidence = statements
            .get(row)?
            .ok_or(MemoryCountError::DanglingEvidence {
                memory,
                kind: "statement",
                row,
            })?;
        let row = evidence.value();
        if row.scope() == scope && row.is_readable() {
            counts.statements = adjust(counts.statements, 1, "statements")?;
        }
    }

    let relations = txn.open_rows(RELATION_METADATA_TABLE)?;
    let evidence = txn.open_rows(RELATION_BY_EVIDENCE_TABLE)?;
    for entry in evidence.range(prefix([0; 16])..=prefix([u8::MAX; 16]))? {
        let (entry, _) = entry?;
        let row = entry.value().3;
        let evidence = relations
            .get(row)?
            .ok_or(MemoryCountError::DanglingEvidence {
                memory,
                kind: "relation",
                row,
            })?;
        let row = evidence.value();
        if row.scope() == scope && row.is_current() && !row.is_tombstoned() {
            counts.relations = adjust(counts.relations, 1, "relations")?;
        }
    }

    let entities = txn.open_rows(ENTITIES_TABLE)?;
    let mentions = txn.open_rows(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    let (lo, hi) = mentions_of_memory_bounds(scope, memory);
    let mut previous_mention = None;
    let mut survivors = HashSet::new();
    for entry in mentions.range(lo..=hi)? {
        let (entry, _) = entry?;
        let entity = entry.value().3;
        // Multiple mentions of the same entity count once.
        if previous_mention == Some(entity) {
            continue;
        }
        previous_mention = Some(entity);
        let mut current = EntityId::from(entity);
        let mut hops = 0;
        let is_person = loop {
            let Some(row) = entities.get(current.to_bytes())? else {
                break false;
            };
            let row = row.value();
            let Some(next) = row.merged_into() else {
                break row.entity_type() == EntityType::PERSON_ID;
            };
            if hops == MERGE_REDIRECT_MAX_HOPS {
                return Err(MemoryCountError::MergeRedirectCycle(EntityId::from(entity)));
            }
            current = next;
            hops += 1;
        };
        if survivors.insert(current) {
            counts.entities = adjust(counts.entities, 1, "entities")?;
            if is_person {
                counts.people = adjust(counts.people, 1, "people")?;
            }
        }
    }

    txn.visit_links(memory, |incoming, peer| {
        if in_scope(peer)? {
            let (count, field) = if incoming {
                (&mut counts.links_in, "links_in")
            } else {
                (&mut counts.links_out, "links_out")
            };
            *count = adjust(*count, 1, field)?;
        }
        Ok(())
    })?;
    Ok(counts)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::{
        EdgeKind, EdgeKindRef, EntityTypeId, MemoryKind, NamespaceId, NodeRef, SessionId, SpaceId,
        TrustTier,
    };
    use brain_storage::NamespaceUuid;
    use redb::ReadableDatabase;

    use super::super::{
        edge::{
            derived_by, link, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE,
            EDGES_TABLE,
        },
        entity::{flags, EntityMetadata},
        entity_mention::NO_NAME_TAG,
        memory::MemoryMetadata,
    };

    const SCOPE: RowScope = RowScope {
        namespace_id: 7,
        space_id_bytes: [1; 16],
    };
    const GENERATION: Uuid = Uuid::from_bytes([2; 16]);

    fn space_identity(scope: RowScope, generation: Uuid) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes(u128::from(scope.namespace_id).to_be_bytes()),
            SpaceId::from(scope.space_id_bytes),
            generation,
        )
        .unwrap()
    }

    #[test]
    fn memories_records_revision_advances() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let identity = space_identity(SCOPE, GENERATION);
        let other_generation = space_identity(SCOPE, Uuid::from_bytes([3; 16]));
        let memory = MemoryId::from_raw(1);
        let read_revision = || {
            let txn = db.begin_read().unwrap();
            MemoryCounts::records_revision(&txn, SCOPE, identity).unwrap()
        };

        assert_eq!(read_revision(), RecordsRevision::default());
        let txn = db.begin_write().unwrap();
        apply_memory_count_delta(
            &txn,
            SCOPE,
            identity,
            memory,
            MemoryCountDelta::new(0, 1, 0, 0, 0),
        )
        .unwrap();
        txn.commit().unwrap();

        let mut previous = read_revision();
        for delta in [
            MemoryCountDelta::new(0, 0, 0, 0, 1),  // Edge.
            MemoryCountDelta::new(0, -1, 0, 0, 0), // Merge.
            MemoryCountDelta::new(1, 0, 0, 0, 0),  // Statement.
            MemoryCountDelta::new(0, -1, 0, 0, 0), // Clamp with no count-row change.
        ] {
            let txn = db.begin_write().unwrap();
            assert_eq!(
                MemoryCounts::records_revision_in_write(&txn, SCOPE, identity).unwrap(),
                previous
            );
            apply_memory_count_delta(&txn, SCOPE, identity, memory, delta).unwrap();
            let staged = MemoryCounts::records_revision_in_write(&txn, SCOPE, identity).unwrap();
            assert!(staged > previous);
            txn.commit().unwrap();
            assert_eq!(read_revision(), staged);
            previous = staged;
        }
        let read = db.begin_read().unwrap();
        assert_eq!(
            MemoryCounts::records_revision(&read, SCOPE, identity).unwrap(),
            previous
        );
        assert_eq!(
            MemoryCounts::records_revision(&read, SCOPE, other_generation).unwrap(),
            RecordsRevision::default()
        );
        drop(read);
        assert_eq!(read_revision(), previous);

        let txn = db.begin_write().unwrap();
        apply_memory_count_delta(
            &txn,
            SCOPE,
            identity,
            memory,
            MemoryCountDelta::new(1, 0, 0, 0, 0),
        )
        .unwrap();
        assert!(MemoryCounts::records_revision_in_write(&txn, SCOPE, identity).unwrap() > previous);
        txn.abort().unwrap();
        assert_eq!(read_revision(), previous);

        let txn = db.begin_write().unwrap();
        txn.open_table(RECORDS_REVISIONS)
            .unwrap()
            .insert(rebuild_key(SCOPE, identity), u64::MAX)
            .unwrap();
        assert!(matches!(
            apply_memory_count_delta(
                &txn,
                SCOPE,
                identity,
                memory,
                MemoryCountDelta::new(1, 0, 0, 0, 0),
            ),
            Err(MemoryCountError::Overflow("records revision"))
        ));
        let counts = txn.open_table(MEMORY_COUNTS).unwrap();
        assert_eq!(
            counts
                .get(key(SCOPE, GENERATION, memory))
                .unwrap()
                .unwrap()
                .value(),
            (1, 0, 0, 0, 1, 0)
        );
        drop(counts);
        txn.abort().unwrap();
        assert_eq!(read_revision(), previous);
    }

    #[test]
    fn memories_counts_dirty_read() {
        use super::super::{
            edge::{page_memory_links, MemoryLinkDirection},
            space::{space_key, SpaceMetadata, SPACES_TABLE},
        };

        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let identity = space_identity(SCOPE, GENERATION);
        let memory = MemoryId::from_raw(1);
        let peer = MemoryId::from_raw(2);
        let limit = NonZeroUsize::new(1).unwrap();
        let txn = db.begin_write().unwrap();
        let mut owner = [4; 64];
        owner[..16].copy_from_slice(&u128::from(SCOPE.namespace_id).to_be_bytes());
        owner[16..32].copy_from_slice(&SCOPE.space_id_bytes);
        owner[32..48].copy_from_slice(GENERATION.as_bytes());
        txn.open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        txn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(SCOPE.namespace_id, SCOPE.space_id_bytes),
                SpaceMetadata::new(1, String::new(), None),
            )
            .unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for slot in 1_u64..=10 {
                let id = MemoryId::from_raw(u128::from(slot));
                let row = MemoryMetadata::new_active(
                    id,
                    NamespaceId::from(SCOPE.namespace_id),
                    SCOPE.space(),
                    SessionId::DEFAULT,
                    slot,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    1,
                );
                memories.insert(id.to_be_bytes(), row).unwrap();
            }
            let mut edges = txn.open_table(EDGES_TABLE).unwrap();
            let mut reverse = txn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut edges,
                &mut reverse,
                NodeRef::Memory(memory),
                EdgeKindRef::Builtin(EdgeKind::Caused),
                NodeRef::Memory(peer),
                zero_disambiguator(),
                &EdgeData::new(1.0, origin::EXPLICIT, derived_by::CLIENT, 1),
            )
            .unwrap();
        }
        apply_memory_count_delta(
            &txn,
            SCOPE,
            identity,
            memory,
            MemoryCountDelta::new(0, 0, 0, 0, -1),
        )
        .unwrap();
        txn.commit().unwrap();

        let assert_snapshot =
            |read: &ReadTransaction, expected_count, expected_dirty, expected_total| {
                let (counts, dirty) =
                    read_memory_counts_with_dirty(read, SCOPE, identity, identity, memory).unwrap();
                assert_eq!(counts.links_out(), expected_count);
                assert_eq!(dirty, expected_dirty);
                let (rows, total, next) = page_memory_links(
                    read,
                    SCOPE,
                    identity,
                    memory,
                    MemoryLinkDirection::Outgoing,
                    None,
                    limit,
                )
                .unwrap()
                .into_parts();
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0].1, peer);
                assert_eq!(total, expected_total);
                assert!(next.is_none());
            };
        let dirty_snapshot = db.begin_read().unwrap();
        assert_snapshot(&dirty_snapshot, 0, true, None);

        let txn = db.begin_write().unwrap();
        assert_eq!(
            MemoryCounts::drain_dirty(&txn, SCOPE, identity, limit).unwrap(),
            1
        );
        txn.commit().unwrap();

        assert_snapshot(&db.begin_read().unwrap(), 1, false, Some(1));
        assert_snapshot(&dirty_snapshot, 0, true, None);
    }

    #[test]
    fn memories_count_recount_follows_merge() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let memory = MemoryId::from_raw(1);
        let peer = MemoryId::from_raw(2);
        let first = EntityId::from(peer.to_be_bytes());
        let second = EntityId::from([2; 16]);
        let survivor = EntityId::from([3; 16]);
        let txn = db.begin_write().unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for slot in 1_u64..=10 {
                let id = MemoryId::from_raw(u128::from(slot));
                let row = MemoryMetadata::new_active(
                    id,
                    NamespaceId::from(SCOPE.namespace_id),
                    SCOPE.space(),
                    SessionId::DEFAULT,
                    slot,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    1,
                );
                memories.insert(id.to_be_bytes(), row).unwrap();
            }
            let mut entities = txn.open_table(ENTITIES_TABLE).unwrap();
            let mut mentions = txn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE).unwrap();
            for id in [first, second, survivor] {
                let row =
                    EntityMetadata::new_identity(id, SCOPE, EntityTypeId::from(1), NO_NAME_TAG);
                entities.insert(id.to_bytes(), &row).unwrap();
                mentions
                    .insert(
                        (
                            SCOPE.namespace_id,
                            SCOPE.space_id_bytes,
                            memory.to_be_bytes(),
                            id.to_bytes(),
                            1,
                            [0; 16],
                        ),
                        (),
                    )
                    .unwrap();
            }
            let unknown = EntityId::from([4; 16]);
            mentions
                .insert(
                    (
                        SCOPE.namespace_id,
                        SCOPE.space_id_bytes,
                        peer.to_be_bytes(),
                        unknown.to_bytes(),
                        1,
                        [0; 16],
                    ),
                    (),
                )
                .unwrap();
            let mut edges = txn.open_table(EDGES_TABLE).unwrap();
            let mut reverse = txn.open_table(EDGES_REVERSE_TABLE).unwrap();
            for (from, kind, to) in [
                (
                    NodeRef::Memory(memory),
                    EdgeKindRef::Builtin(EdgeKind::Caused),
                    NodeRef::Memory(peer),
                ),
                (
                    NodeRef::Memory(memory),
                    EdgeKindRef::Mentions,
                    NodeRef::Entity(first),
                ),
            ] {
                link(
                    &mut edges,
                    &mut reverse,
                    from,
                    kind,
                    to,
                    zero_disambiguator(),
                    &EdgeData::new(1.0, origin::EXPLICIT, derived_by::CLIENT, 1),
                )
                .unwrap();
            }
        }
        txn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        assert_eq!(
            recount_memory_counts(&txn, SCOPE, peer).unwrap().values(),
            (0, 1, 0, 1, 0, 0),
            "a cited entity without a row still counts"
        );
        drop(txn);

        let recount = |expected| {
            let txn = db.begin_read().unwrap();
            assert_eq!(
                recount_memory_counts(&txn, SCOPE, memory).unwrap().values(),
                expected
            );
            assert_eq!(
                recount_memory_counts(&txn, SCOPE, peer).unwrap().links_in(),
                1
            );
        };
        recount((0, 3, 0, 0, 1, 3));

        let tombstone = |id: EntityId| {
            let txn = db.begin_write().unwrap();
            {
                let mut entities = txn.open_table(ENTITIES_TABLE).unwrap();
                let mut row = entities.get(id.to_bytes()).unwrap().unwrap().value();
                row.flags |= flags::TOMBSTONED;
                entities.insert(id.to_bytes(), &row).unwrap();
            }
            txn.commit().unwrap();
        };
        tombstone(first);
        recount((0, 3, 0, 0, 1, 3));

        let redirect = |from: EntityId, into: EntityId| {
            let txn = db.begin_write().unwrap();
            {
                let mut entities = txn.open_table(ENTITIES_TABLE).unwrap();
                let mut row = entities.get(from.to_bytes()).unwrap().unwrap().value();
                row.merged_into_bytes = Some(into.to_bytes());
                row.flags |= flags::MERGED;
                entities.insert(from.to_bytes(), &row).unwrap();
            }
            txn.commit().unwrap();
        };
        redirect(first, second);
        recount((0, 2, 0, 0, 1, 2));
        redirect(second, survivor);
        recount((0, 1, 0, 0, 1, 1));
        tombstone(survivor);
        recount((0, 1, 0, 0, 1, 1));

        redirect(survivor, first);
        let txn = db.begin_read().unwrap();
        assert!(matches!(
            recount_memory_counts(&txn, SCOPE, memory),
            Err(MemoryCountError::MergeRedirectCycle(id)) if id == first
        ));
    }

    #[test]
    fn memories_count_store_delta_and_point_read() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let memory = MemoryId::from_raw(41);
        let identity = space_identity(SCOPE, GENERATION);
        let txn = db.begin_write().unwrap();
        apply_memory_count_delta(
            &txn,
            SCOPE,
            identity,
            memory,
            MemoryCountDelta::new(8, 7, 6, 5, 4),
        )
        .unwrap();
        apply_memory_count_delta(
            &txn,
            SCOPE,
            identity,
            memory,
            MemoryCountDelta::new(-1, -2, 3, -4, 5),
        )
        .unwrap();
        txn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        let counts = read_memory_counts(&txn, SCOPE, identity, identity, memory).unwrap();
        let other_generation = space_identity(SCOPE, Uuid::from_bytes([3; 16]));
        assert_eq!(
            read_memory_counts(&txn, SCOPE, other_generation, other_generation, memory).unwrap(),
            MemoryCounts::default(),
        );
        assert_eq!(counts.values(), (7, 5, 9, 1, 9, 0));
        for scope in [
            RowScope::from_bytes(8, [1; 16]),
            RowScope::from_bytes(7, [9; 16]),
        ] {
            let other = space_identity(scope, GENERATION);
            assert_eq!(
                read_memory_counts(&txn, scope, other, other, memory).unwrap(),
                MemoryCounts::default()
            );
        }
        assert_eq!(
            read_memory_counts(&txn, SCOPE, identity, identity, MemoryId::from_raw(42)).unwrap(),
            MemoryCounts::default()
        );
    }

    #[test]
    fn memories_count_store_foreign_generation() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let txn = db.begin_read().unwrap();
        let pinned = space_identity(SCOPE, GENERATION);
        let memory = MemoryId::from_raw(41);
        let foreign_space = space_identity(RowScope::from_bytes(7, [9; 16]), GENERATION);
        assert!(matches!(
            read_memory_counts(&txn, SCOPE, pinned, foreign_space, memory),
            Err(MemoryCountError::ForeignGeneration)
        ));
        let foreign_generation = space_identity(SCOPE, Uuid::from_bytes([3; 16]));
        assert!(matches!(
            read_memory_counts(&txn, SCOPE, pinned, foreign_generation, memory),
            Err(MemoryCountError::ForeignGeneration)
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_count_underflow_repairs() {
        use crate::cascade::cascade_forget_to_edges;
        use crate::tables::edge::ScopedEdgeWriter;

        const NOW: u64 = 1_700_000_000_000_000_000;
        const OWNER_TABLE: TableDefinition<&str, &[u8]> =
            TableDefinition::new("__space_records_owner");
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let scope = SCOPE;
        let identity = space_identity(scope, GENERATION);
        let memories: [MemoryId; 10] = std::array::from_fn(|i| MemoryId::pack(1, i as u64 + 10, 1));
        let [forgotten, counted, uncounted, symmetric, ..] = memories;
        let owner = [
            *identity.namespace().as_bytes(),
            scope.space_id_bytes,
            *GENERATION.as_bytes(),
            [3; 16],
        ]
        .concat();
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        {
            let mut rows = wtxn.open_table(MEMORIES_TABLE).unwrap();
            for memory in memories {
                let row = MemoryMetadata::new_active(
                    memory,
                    scope.namespace(),
                    scope.space(),
                    brain_core::SessionId::DEFAULT,
                    memory.slot(),
                    memory.version(),
                    None,
                    brain_core::TrustTier::Observed,
                    brain_core::MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    NOW,
                );
                rows.insert(&memory.to_be_bytes(), &row).unwrap();
            }
        }
        {
            let writer = ScopedEdgeWriter::new(&wtxn, scope, identity).unwrap();
            writer
                .link(
                    NodeRef::Memory(forgotten),
                    EdgeKindRef::Builtin(brain_core::EdgeKind::Caused),
                    NodeRef::Memory(counted),
                    zero_disambiguator(),
                    &EdgeData::new(0.5, origin::EXPLICIT, derived_by::CLIENT, NOW),
                )
                .unwrap();
        }
        {
            let mut out_t = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut rev_t = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            for (kind, to) in [
                (brain_core::EdgeKind::Caused, uncounted),
                (brain_core::EdgeKind::SimilarTo, symmetric),
            ] {
                link(
                    &mut out_t,
                    &mut rev_t,
                    NodeRef::Memory(forgotten),
                    EdgeKindRef::Builtin(kind),
                    NodeRef::Memory(to),
                    zero_disambiguator(),
                    &EdgeData::new(0.5, origin::EXPLICIT, derived_by::CLIENT, NOW),
                )
                .unwrap();
            }
        }
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        let summary = cascade_forget_to_edges(&wtxn, scope, forgotten, NOW, None).unwrap();
        assert_eq!(summary.substrate_unlinked, 3);
        wtxn.commit().unwrap();

        let txn = db.read_txn().unwrap();
        for memory in memories {
            let stored = read_memory_counts(&txn, scope, identity, identity, memory).unwrap();
            assert_eq!(stored, MemoryCounts::default(), "memory {memory:?}");
            assert_eq!(stored, recount_memory_counts(&txn, scope, memory).unwrap());
        }
        let dirty = [forgotten, uncounted, symmetric];
        assert_eq!(
            MemoryCounts::dirty_memories(&txn, scope, 10).unwrap(),
            dirty
        );
        assert_eq!(
            MemoryCounts::dirty_memories(&txn, scope, 1).unwrap(),
            dirty[..1]
        );
        assert!(
            MemoryCounts::dirty_memories(&txn, RowScope::from_bytes(7, [9; 16]), 10)
                .unwrap()
                .is_empty()
        );

        let wtxn = db.write_txn().unwrap();
        MemoryCounts::clear_dirty(&wtxn, scope, forgotten).unwrap();
        wtxn.commit().unwrap();
        let txn = db.read_txn().unwrap();
        assert_eq!(
            MemoryCounts::dirty_memories(&txn, scope, 10).unwrap(),
            dirty[1..]
        );
    }

    #[test]
    fn memories_count_dirty_drain_repairs() {
        use super::super::space::{space_key, SpaceMetadata, SPACES_TABLE};

        for size in [10_u64, 15] {
            let dir = tempfile::tempdir().unwrap();
            let db = super::super::fresh_db(&dir);
            let identity = space_identity(SCOPE, GENERATION);
            let ids: Vec<_> = (1..=size)
                .map(|slot| MemoryId::from_raw(u128::from(slot)))
                .collect();
            let first = ids[0];
            let foreign_peer = MemoryId::from_raw(u128::from(size + 1));
            let limit = NonZeroUsize::new(3).unwrap();
            let stale = (1, 0, 0, 0, 0, 0);
            let repaired = [Some((0, 0, 0, 0, 1, 0)), Some((0, 0, 0, 1, 0, 0)), None];

            let txn = db.begin_write().unwrap();
            let mut owner = [4; 64];
            owner[..16].copy_from_slice(&u128::from(SCOPE.namespace_id).to_be_bytes());
            owner[16..32].copy_from_slice(&SCOPE.space_id_bytes);
            owner[32..48].copy_from_slice(GENERATION.as_bytes());
            txn.open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
                .unwrap()
                .insert("generation", owner.as_slice())
                .unwrap();
            txn.open_table(SPACES_TABLE)
                .unwrap()
                .insert(
                    space_key(SCOPE.namespace_id, SCOPE.space_id_bytes),
                    SpaceMetadata::new(1, String::new(), None),
                )
                .unwrap();
            let foreign_scope = RowScope::from_bytes(SCOPE.namespace_id, [9; 16]);
            for (slot, (memory, scope)) in (1..=size + 1).zip(
                ids.iter()
                    .map(|&memory| (memory, SCOPE))
                    .chain([(foreign_peer, foreign_scope)]),
            ) {
                let row = MemoryMetadata::new_active(
                    memory,
                    NamespaceId::from(SCOPE.namespace_id),
                    scope.space(),
                    SessionId::DEFAULT,
                    slot,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    1,
                );
                txn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(memory.to_be_bytes(), row)
                    .unwrap();
            }
            for &memory in &ids {
                apply_memory_count_delta(
                    &txn,
                    SCOPE,
                    identity,
                    memory,
                    MemoryCountDelta::new(1, -1, 0, 0, 0),
                )
                .unwrap();
            }
            txn.commit().unwrap();

            let verify = |dirty: &[MemoryId], repaired: &[Option<CountValues>]| {
                let read = db.begin_read().unwrap();
                assert_eq!(
                    MemoryCounts::dirty_memories(&read, SCOPE, 25).unwrap(),
                    dirty
                );
                let table = read.open_table(MEMORY_COUNTS).unwrap();
                for (index, &memory) in ids.iter().enumerate() {
                    assert_eq!(
                        table
                            .get(key(SCOPE, GENERATION, memory))
                            .unwrap()
                            .map(|row| row.value()),
                        repaired.get(index).copied().unwrap_or(Some(stale))
                    );
                }
            };
            let drain = |txn: &WriteTransaction| {
                {
                    let mut edges = txn.open_table(EDGES_TABLE).unwrap();
                    let mut reverse = txn.open_table(EDGES_REVERSE_TABLE).unwrap();
                    for (kind, peer) in [
                        (EdgeKindRef::Builtin(EdgeKind::Caused), ids[1]),
                        (EdgeKindRef::Builtin(EdgeKind::Caused), foreign_peer),
                        (
                            EdgeKindRef::Typed(brain_core::RelationTypeId::from(7)),
                            ids[1],
                        ),
                    ] {
                        link(
                            &mut edges,
                            &mut reverse,
                            NodeRef::Memory(first),
                            kind,
                            NodeRef::Memory(peer),
                            zero_disambiguator(),
                            &EdgeData::new(1.0, origin::EXPLICIT, derived_by::CLIENT, 1),
                        )
                        .unwrap();
                    }
                }
                assert_eq!(
                    MemoryCounts::drain_dirty(txn, SCOPE, identity, limit).unwrap(),
                    limit.get()
                );
                let table = txn.open_table(MEMORY_COUNTS).unwrap();
                for (&memory, expected) in ids.iter().zip(repaired) {
                    assert_eq!(
                        table
                            .get(key(SCOPE, GENERATION, memory))
                            .unwrap()
                            .map(|row| row.value()),
                        expected
                    );
                }
                assert_eq!(
                    dirty_batch(&txn.open_table(MEMORY_COUNTS_DIRTY).unwrap(), SCOPE, 25).unwrap(),
                    ids[limit.get()..]
                );
            };

            let txn = db.begin_write().unwrap();
            let foreign_identity = space_identity(SCOPE, Uuid::from_bytes([3; 16]));
            assert!(matches!(
                MemoryCounts::drain_dirty(&txn, SCOPE, foreign_identity, limit),
                Err(MemoryCountError::ForeignGeneration)
            ));
            txn.abort().unwrap();
            verify(&ids, &[]);

            let txn = db.begin_write().unwrap();
            drain(&txn);
            txn.abort().unwrap();
            verify(&ids, &[]);

            let txn = db.begin_write().unwrap();
            drain(&txn);
            txn.commit().unwrap();
            verify(&ids[limit.get()..], &repaired);
        }
    }

    #[test]
    fn memories_count_dirty_purged_with_space() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let other_scope = RowScope::from_bytes(7, [9; 16]);
        let identity = space_identity(SCOPE, GENERATION);
        let memory = MemoryId::from_raw(1);
        let other_memory = MemoryId::from_raw(2);
        let txn = db.begin_write().unwrap();
        for (scope, id) in [(SCOPE, memory), (other_scope, other_memory)] {
            apply_memory_count_delta(
                &txn,
                scope,
                space_identity(scope, GENERATION),
                id,
                MemoryCountDelta::new(-1, 0, 0, 0, 0),
            )
            .unwrap();
        }
        txn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        assert_eq!(
            MemoryCounts::dirty_memories(&txn, SCOPE, 2).unwrap(),
            [memory]
        );
        drop(txn);

        let txn = db.begin_write().unwrap();
        MemoryCounts::purge_memory_counts(&txn, SCOPE, identity).unwrap();
        txn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        assert!(MemoryCounts::dirty_memories(&txn, SCOPE, 2)
            .unwrap()
            .is_empty());
        assert_eq!(
            MemoryCounts::dirty_memories(&txn, other_scope, 2).unwrap(),
            [other_memory]
        );
    }

    #[test]
    fn memories_count_underflow_clamps_to_zero() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let memory = MemoryId::from_raw(1);
        let identity = space_identity(SCOPE, GENERATION);
        let txn = db.begin_write().unwrap();
        apply_memory_count_delta(
            &txn,
            SCOPE,
            identity,
            memory,
            MemoryCountDelta::new(1, 2, 0, 0, 0),
        )
        .unwrap();
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        apply_memory_count_delta(
            &txn,
            SCOPE,
            identity,
            memory,
            MemoryCountDelta::new(0, -3, 0, 0, 0),
        )
        .unwrap();
        txn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        assert_eq!(
            read_memory_counts(&txn, SCOPE, identity, identity, memory)
                .unwrap()
                .values(),
            (1, 0, 0, 0, 0, 0)
        );
        assert_eq!(
            MemoryCounts::dirty_memories(&txn, SCOPE, 1).unwrap(),
            [memory]
        );
        drop(txn);

        let txn = db.begin_write().unwrap();
        let count_key = key(SCOPE, GENERATION, memory);
        let before = (0, u64::MAX, 0, 0, 0, 0);
        txn.open_table(MEMORY_COUNTS)
            .unwrap()
            .insert(count_key, before)
            .unwrap();
        MemoryCounts::clear_dirty(&txn, SCOPE, memory).unwrap();
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        assert!(matches!(
            apply_memory_count_delta(
                &txn,
                SCOPE,
                identity,
                memory,
                MemoryCountDelta::new(-1, 1, 0, 0, 0),
            ),
            Err(MemoryCountError::Overflow("entities"))
        ));
        assert_eq!(
            txn.open_table(MEMORY_COUNTS)
                .unwrap()
                .get(count_key)
                .unwrap()
                .unwrap()
                .value(),
            before
        );
        assert!(txn
            .open_table(MEMORY_COUNTS_DIRTY)
            .unwrap()
            .get(dirty_key(SCOPE, memory))
            .unwrap()
            .is_none());
        txn.abort().unwrap();
    }

    #[test]
    fn memories_count_store_overflow_refused() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let memory = MemoryId::from_raw(41);
        let identity = space_identity(SCOPE, GENERATION);
        let txn = db.begin_write().unwrap();
        for entities in [i64::MAX, i64::MAX, 1] {
            apply_memory_count_delta(
                &txn,
                SCOPE,
                identity,
                memory,
                MemoryCountDelta::new(0, entities, 0, 0, 0),
            )
            .unwrap();
        }
        txn.commit().unwrap();

        let txn = db.begin_write().unwrap();
        let result = apply_memory_count_delta(
            &txn,
            SCOPE,
            identity,
            memory,
            MemoryCountDelta::new(1, 1, 0, 0, 0),
        );
        assert!(matches!(
            result,
            Err(MemoryCountError::Overflow("entities"))
        ));
        assert_eq!(
            txn.open_table(MEMORY_COUNTS)
                .unwrap()
                .get(key(SCOPE, identity.generation(), memory))
                .unwrap()
                .unwrap()
                .value(),
            (0, u64::MAX, 0, 0, 0, 0)
        );
        txn.abort().unwrap();
    }
}
