//! Snapshot rebuilds and atomic publication of a space's derived statistics.

use std::fs::File;
use std::num::NonZeroU64;
#[cfg(target_os = "linux")]
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::Arc;

use brain_core::{CacheGrant, NamespaceId};
use brain_storage::recovery::MetadataSinkError;
#[cfg(target_os = "linux")]
use brain_storage::SpaceIdentity;

#[cfg(target_os = "linux")]
use super::store::{publish_derived_readiness, read_derived_readiness, DerivedReadiness};
#[cfg(target_os = "linux")]
use crate::{read_events, MemoryCounts, SpaceSettlement};
use redb::{
    Database, ReadTransaction, ReadableDatabase, ReadableTable, ReadableTableMetadata,
    WriteTransaction,
};

use super::header::{ControlState, SpaceStatsError, SpaceStatsHeader, StatsBank, StatsBudget};
use super::image::{GraphCensus, StatsImage};
use super::store::{
    apply_candidate_transition, journal_key, load_control, replay_journal, write_control, StatsKey,
    CONTAINER_KEY_BYTES, SPACE_STATS_TABLE,
};
use crate::db::MetadataDb;
use crate::tables::{
    entity::ENTITIES_TABLE,
    memory::{MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE},
    relation::RELATION_METADATA_TABLE,
    scope::RowScope,
    statement::OpenStatementRows,
};
use crate::PublishedSpaceRecords;

const BATCH_ROWS: usize = 128;
const IMPORT_BYTES: usize = 64 * 1024;

/// Whether the persisted control row identifies a ready bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatsReconcile {
    Exact,
    NeedsRebuild,
}

fn readiness(
    control: Result<Option<SpaceStatsHeader>, SpaceStatsError>,
) -> Result<StatsReconcile, SpaceStatsError> {
    match control {
        Ok(Some(header)) if header.ready_bank().is_some() => Ok(StatsReconcile::Exact),
        Ok(_) | Err(SpaceStatsError::CorruptHeader) => Ok(StatsReconcile::NeedsRebuild),
        Err(error) => Err(error),
    }
}

/// Check readiness without visiting any memory or dimension rows.
pub fn reconcile_space_stats(
    wtxn: &WriteTransaction,
    _budget: &StatsBudget,
    scope: RowScope,
) -> Result<StatsReconcile, SpaceStatsError> {
    readiness(load_control(&wtxn.open_table(SPACE_STATS_TABLE)?, scope))
}

#[derive(Debug, thiserror::Error)]
pub enum StatsRebuildError {
    #[error(transparent)]
    Stats(#[from] SpaceStatsError),
    #[error("cannot open the temporary stats database: {0}")]
    TemporaryDatabase(#[from] redb::DatabaseError),
    #[error("cannot inspect the temporary stats file: {0}")]
    TemporaryFile(#[from] std::io::Error),
    #[error("temporary stats file must be a new empty file")]
    InvalidTemporaryFile,
    #[error("stats attempt is no longer current")]
    Stale,
    #[error("stats candidate stream closed")]
    Disconnected,
    #[error("stats rebuild operation is invalid in the current stage")]
    Stage,
    #[error("stats rebuild grant exceeds the addressable cache size")]
    InvalidGrant,
    #[error("memory membership does not match its scoped row")]
    InvalidMembership,
    #[error(transparent)]
    Readiness(#[from] super::store::DerivedReadinessError),
    #[error(transparent)]
    Counts(#[from] crate::MemoryCountError),
    #[error(transparent)]
    Settlement(#[from] crate::SettlementError),
    #[error("settlement rebuild requires journal history that is no longer available")]
    HistoricalSourceUnavailable,
}

#[derive(Clone, Copy)]
struct Attempt {
    scope: RowScope,
    generation: uuid::Uuid,
    active: StatsBank,
    id: NonZeroU64,
}

impl Attempt {
    fn inactive(self) -> StatsBank {
        match self.active {
            StatsBank::A => StatsBank::B,
            StatsBank::B => StatsBank::A,
        }
    }

    fn verify(self, pin: &PublishedSpaceRecords, db: &MetadataDb) -> Result<(), StatsRebuildError> {
        if self.generation != pin.identity().generation()
            || self.scope.space() != pin.identity().space()
            || db.path() != pin.generation().records_path()
        {
            return Err(StatsRebuildError::Stale);
        }
        Ok(())
    }

    fn frontier(
        self,
        table: &impl ReadableTable<StatsKey, &'static [u8]>,
    ) -> Result<u32, StatsRebuildError> {
        match load_control(table, self.scope)?.map(|header| header.control()) {
            Some((bank, ControlState::Rebuilding { attempt, next, .. }))
                if bank == self.active && attempt == self.id.get() =>
            {
                Ok(next)
            }
            _ => Err(StatsRebuildError::Stale),
        }
    }

    fn clear_batch(self, db: &MetadataDb) -> Result<bool, StatsRebuildError> {
        let write = db.write_txn().map_err(SpaceStatsError::from)?;
        let mut table = write
            .open_table(SPACE_STATS_TABLE)
            .map_err(SpaceStatsError::from)?;
        self.frontier(&table)?;
        let (ns, space) = (self.scope.namespace_id, self.scope.space_id_bytes);
        let bank = self.inactive().flag();
        let ranges = [
            (ns, space, bank, 0, 0)..=(ns, space, (bank | 0x7f).min(0xfd), u64::MAX, u32::MAX),
            journal_key(self.scope, 0, 0)..=journal_key(self.scope, self.id.get() - 1, u32::MAX),
        ];
        let mut remaining = BATCH_ROWS;
        for range in ranges {
            remove_batch(&mut table, range, &mut remaining)?;
        }
        if let Some(next_attempt) = self.id.get().checked_add(1) {
            remove_batch(
                &mut table,
                journal_key(self.scope, next_attempt, 0)
                    ..=journal_key(self.scope, u64::MAX, u32::MAX),
                &mut remaining,
            )?;
        }
        drop(table);
        write.commit().map_err(SpaceStatsError::from)?;
        Ok(remaining != 0)
    }
}

fn remove_batch(
    table: &mut redb::Table<'_, StatsKey, &'static [u8]>,
    range: std::ops::RangeInclusive<StatsKey>,
    remaining: &mut usize,
) -> Result<(), SpaceStatsError> {
    if *remaining > 0 {
        let mut entries = table.extract_if(range, |_, _| true)?;
        while *remaining > 0 {
            let Some(entry) = entries.next() else {
                break;
            };
            entry?;
            *remaining -= 1;
        }
        entries.close()?;
    }
    Ok(())
}

enum CandidateBatch {
    Rows(Vec<(StatsKey, Vec<u8>)>),
    End {
        header: SpaceStatsHeader,
        frontier: u32,
    },
}

enum WriterStage {
    Clearing,
    Cleared,
    Importing(Receiver<CandidateBatch>),
    CatchingUp { header: SpaceStatsHeader, next: u32 },
    Stopped,
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct DerivedBanks {
    identity: SpaceIdentity,
    count_cursor: Option<brain_core::MemoryId>,
    counts_complete: bool,
    settlement_cursor: Option<u64>,
}

#[cfg(target_os = "linux")]
impl DerivedBanks {
    const PAGE: NonZeroUsize = NonZeroUsize::new(BATCH_ROWS).unwrap();

    fn advance(
        &mut self,
        db: &MetadataDb,
        write: &WriteTransaction,
        scope: RowScope,
    ) -> Result<bool, StatsRebuildError> {
        let source = db.read_txn().map_err(SpaceStatsError::from)?;
        if !self.counts_complete {
            (self.count_cursor, self.counts_complete) = MemoryCounts::rebuild_step(
                &source,
                write,
                scope,
                self.identity,
                self.count_cursor,
                Self::PAGE,
            )?;
        }
        if self.settlement_cursor.is_none() && read_events(&source, 0, 1)?.into_parts().0.is_some()
        {
            return Err(StatsRebuildError::HistoricalSourceUnavailable);
        }
        let (tail, caught_up) = SpaceSettlement::rebuild_pipeline_step(
            &source,
            write,
            self.identity,
            self.settlement_cursor,
        )?;
        self.settlement_cursor = Some(tail);

        let drained = MemoryCounts::drain_dirty(write, scope, self.identity, Self::PAGE)?;
        Ok(self.counts_complete && caught_up && drained < Self::PAGE.get())
    }

    fn publish(self, write: &WriteTransaction, scope: RowScope) -> Result<(), StatsRebuildError> {
        let tail = self.settlement_cursor.ok_or(StatsRebuildError::Stage)?;
        MemoryCounts::publish_rebuilt(write, scope, self.identity, self.count_cursor)?;
        SpaceSettlement::publish_rebuilt_pipelines(write, tail)?;
        publish_derived_readiness(write, scope, self.identity, tail)?;
        Ok(())
    }
}

/// The writer's exclusive handle to one rebuild attempt.
pub struct StatsRebuildWriter {
    attempt: Attempt,
    budget: StatsBudget,
    stage: WriterStage,
    #[cfg(target_os = "linux")]
    derived: Option<DerivedBanks>,
    cancelled: Arc<AtomicBool>,
}

/// Progress made by one writer continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum StatsRebuildProgress {
    WaitingForScan,
    More,
    Published,
}

impl StatsRebuildWriter {
    fn begin(
        db: &MetadataDb,
        scope: RowScope,
        generation: uuid::Uuid,
        id: NonZeroU64,
    ) -> Result<Self, StatsRebuildError> {
        let write = db.write_txn().map_err(SpaceStatsError::from)?;
        let mut table = write
            .open_table(SPACE_STATS_TABLE)
            .map_err(SpaceStatsError::from)?;
        let active = match load_control(&table, scope) {
            Ok(Some(header)) => match header.control() {
                (_, ControlState::Rebuilding { attempt, .. } | ControlState::Ready { attempt })
                    if attempt == id.get() =>
                {
                    return Err(StatsRebuildError::Stale)
                }
                (bank, _) => bank,
            },
            Ok(None) | Err(SpaceStatsError::CorruptHeader) => StatsBank::A,
            Err(error) => return Err(error.into()),
        };
        let header = SpaceStatsHeader::default().with_control(
            active,
            ControlState::Rebuilding {
                attempt: id.get(),
                next: 0,
                bytes: 0,
            },
        )?;
        write_control(&mut table, scope, header)?;
        drop(table);
        write.commit().map_err(SpaceStatsError::from)?;
        Ok(Self {
            attempt: Attempt {
                scope,
                generation,
                active,
                id,
            },
            budget: StatsBudget::PER_SPACE,
            stage: WriterStage::Clearing,
            #[cfg(target_os = "linux")]
            derived: None,
            cancelled: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Clear at most one batch of stale rows. Returns true once the inactive
    /// bank and previous attempts' journals have been cleared.
    pub fn clear_batch(
        &mut self,
        pin: &PublishedSpaceRecords,
        db: &MetadataDb,
    ) -> Result<bool, StatsRebuildError> {
        self.attempt.verify(pin, db)?;
        self.clear(db)
    }

    fn clear(&mut self, db: &MetadataDb) -> Result<bool, StatsRebuildError> {
        if !matches!(self.stage, WriterStage::Clearing) {
            return Err(StatsRebuildError::Stage);
        }
        let done = self.attempt.clear_batch(db)?;
        if done {
            self.stage = WriterStage::Cleared;
        }
        Ok(done)
    }

    /// Hand the scan to a blocking worker after cleanup has completed.
    pub fn start_scan(&mut self) -> Result<StatsRebuildScan, StatsRebuildError> {
        if !matches!(self.stage, WriterStage::Cleared) {
            return Err(StatsRebuildError::Stage);
        }
        let (sender, receiver) = mpsc::sync_channel(1);
        self.stage = WriterStage::Importing(receiver);
        Ok(StatsRebuildScan {
            attempt: self.attempt,
            budget: self.budget,
            sender,
            cancelled: Arc::clone(&self.cancelled),
        })
    }

    /// Import, catch up, or publish in one bounded records transaction.
    /// The generation owner must hold the current writer lease.
    pub fn advance(
        &mut self,
        pin: &PublishedSpaceRecords,
        db: &MetadataDb,
    ) -> Result<StatsRebuildProgress, StatsRebuildError> {
        self.attempt.verify(pin, db)?;
        self.advance_writer(db)
    }

    fn advance_writer(
        &mut self,
        db: &MetadataDb,
    ) -> Result<StatsRebuildProgress, StatsRebuildError> {
        let stage = std::mem::replace(&mut self.stage, WriterStage::Stopped);
        match stage {
            WriterStage::Importing(receiver) => match receiver.try_recv() {
                Ok(CandidateBatch::Rows(rows)) => {
                    let write = db.write_txn().map_err(SpaceStatsError::from)?;
                    let mut table = write
                        .open_table(SPACE_STATS_TABLE)
                        .map_err(SpaceStatsError::from)?;
                    self.attempt.frontier(&table)?;
                    for (key, value) in rows {
                        table
                            .insert(key, value.as_slice())
                            .map_err(SpaceStatsError::from)?;
                    }
                    drop(table);
                    write.commit().map_err(SpaceStatsError::from)?;
                    self.stage = WriterStage::Importing(receiver);
                    Ok(StatsRebuildProgress::More)
                }
                Ok(CandidateBatch::End { header, frontier }) => self.catch_up(db, header, frontier),
                Err(TryRecvError::Empty) => {
                    self.stage = WriterStage::Importing(receiver);
                    Ok(StatsRebuildProgress::WaitingForScan)
                }
                Err(TryRecvError::Disconnected) => Err(StatsRebuildError::Disconnected),
            },
            WriterStage::CatchingUp { header, next } => self.catch_up(db, header, next),
            _ => Err(StatsRebuildError::Stage),
        }
    }

    fn catch_up(
        &mut self,
        db: &MetadataDb,
        header: SpaceStatsHeader,
        next: u32,
    ) -> Result<StatsRebuildProgress, StatsRebuildError> {
        let write = db.write_txn().map_err(SpaceStatsError::from)?;
        let mut table = write
            .open_table(SPACE_STATS_TABLE)
            .map_err(SpaceStatsError::from)?;
        let frontier = self.attempt.frontier(&table)?;
        if next > frontier {
            return Err(SpaceStatsError::CorruptJournal.into());
        }
        #[cfg(target_os = "linux")]
        let derived_complete = match &mut self.derived {
            Some(banks) => banks.advance(db, &write, self.attempt.scope)?,
            None => true,
        };
        #[cfg(not(target_os = "linux"))]
        let derived_complete = true;

        let end = frontier.min(next + BATCH_ROWS as u32);
        let header = replay_journal(
            &mut table,
            &self.budget,
            header,
            self.attempt.scope,
            self.attempt.id.get(),
            next..end,
        )?;
        let complete = end == frontier && derived_complete;
        if complete {
            #[cfg(target_os = "linux")]
            if let Some(banks) = self.derived {
                banks.publish(&write, self.attempt.scope)?;
            }

            use super::ResidentCardinality;
            use crate::tables::{
                session::SESSIONS_TABLE, vector_pointer::MEMORY_VECTOR_POINTERS_TABLE,
            };

            let mut header = header;
            header.set_cardinality(ResidentCardinality::Sessions(
                write
                    .open_table(SESSIONS_TABLE)
                    .map_err(SpaceStatsError::from)?
                    .len()
                    .map_err(SpaceStatsError::from)?,
            ));
            header.set_cardinality(ResidentCardinality::MemoryVectors(
                write
                    .open_table(MEMORY_VECTOR_POINTERS_TABLE)
                    .map_err(SpaceStatsError::from)?
                    .len()
                    .map_err(SpaceStatsError::from)?,
            ));
            header.set_cardinality(ResidentCardinality::EntityVectors(
                crate::space_entity_vectors::stored_entity_vector_count(&write)?,
            ));
            let header = header.with_control(
                self.attempt.inactive(),
                ControlState::Ready {
                    attempt: self.attempt.id.get(),
                },
            )?;
            write_control(&mut table, self.attempt.scope, header)?;
        }
        drop(table);
        write.commit().map_err(SpaceStatsError::from)?;
        if complete {
            Ok(StatsRebuildProgress::Published)
        } else {
            self.stage = WriterStage::CatchingUp { header, next: end };
            Ok(StatsRebuildProgress::More)
        }
    }
}

impl Drop for StatsRebuildWriter {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

/// One blocking scan of the source records, with a capacity-one output queue.
pub struct StatsRebuildScan {
    attempt: Attempt,
    budget: StatsBudget,
    sender: SyncSender<CandidateBatch>,
    cancelled: Arc<AtomicBool>,
}

impl StatsRebuildScan {
    /// Build in a new, empty temporary file owned by the job. The cache grant
    /// is held until the scratch database closes. The caller holds the
    /// counted generation read lease and runs this job on the blocking pool.
    pub fn run(
        self,
        pin: &PublishedSpaceRecords,
        db: &MetadataDb,
        file: File,
        grant: CacheGrant,
    ) -> Result<(), StatsRebuildError> {
        self.attempt.verify(pin, db)?;
        let cache = usize::try_from(grant.bytes()).map_err(|_| StatsRebuildError::InvalidGrant)?;
        self.scan(db, file, cache)
    }

    fn scan(self, db: &MetadataDb, file: File, cache: usize) -> Result<(), StatsRebuildError> {
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.len() != 0 {
            return Err(StatsRebuildError::InvalidTemporaryFile);
        }
        let scratch = Database::builder()
            .set_cache_size(cache)
            .create_with_backend(redb::backends::FileBackend::new(file))?;
        let snapshot = db.read_txn().map_err(SpaceStatsError::from)?;
        let frontier = self.attempt.frontier(
            &snapshot
                .open_table(SPACE_STATS_TABLE)
                .map_err(SpaceStatsError::from)?,
        )?;
        let header = self.build(&snapshot, &scratch)?;
        drop(snapshot);
        self.stream(&scratch)?;
        self.send(CandidateBatch::End { header, frontier })
    }

    fn build(
        &self,
        snapshot: &ReadTransaction,
        scratch: &Database,
    ) -> Result<SpaceStatsHeader, StatsRebuildError> {
        let members = snapshot
            .open_table(MEMORIES_BY_SCOPE_TABLE)
            .map_err(SpaceStatsError::from)?;
        let rows = snapshot
            .open_table(MEMORIES_TABLE)
            .map_err(SpaceStatsError::from)?;
        let scope = self.attempt.scope;
        let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
        let mut entries = members
            .range((ns, space, [0; 16])..=(ns, space, [0xff; 16]))
            .map_err(SpaceStatsError::from)?
            .peekable();
        let mut header = SpaceStatsHeader::ready(self.attempt.inactive());
        self.scan_graph(snapshot.open_table(ENTITIES_TABLE), &mut header, |row| {
            (row.scope(), GraphCensus::entity(&row))
        })?;
        self.scan_graph(
            snapshot.open_table(RELATION_METADATA_TABLE),
            &mut header,
            |row| (row.scope(), GraphCensus::relation(&row)),
        )?;
        self.scan_graph(snapshot.open_statement_rows(), &mut header, |row| {
            (row.scope(), GraphCensus::statement(&row))
        })?;
        loop {
            if self.cancelled.load(Ordering::Relaxed) {
                return Err(StatsRebuildError::Disconnected);
            }
            let write = scratch.begin_write().map_err(SpaceStatsError::from)?;
            let mut table = write
                .open_table(SPACE_STATS_TABLE)
                .map_err(SpaceStatsError::from)?;
            for entry in entries.by_ref().take(BATCH_ROWS) {
                let (key, _) = entry.map_err(SpaceStatsError::from)?;
                let memory = key.value().2;
                let row = rows
                    .get(memory)
                    .map_err(SpaceStatsError::from)?
                    .ok_or(StatsRebuildError::InvalidMembership)?;
                let row = row.value();
                let image = StatsImage::of(&row);
                if row.memory_id_bytes != memory || image.scope() != scope {
                    return Err(StatsRebuildError::InvalidMembership);
                }
                header = apply_candidate_transition(
                    &mut table,
                    &self.budget,
                    header,
                    None,
                    Some(&image),
                )?;
            }
            drop(table);
            write.commit().map_err(SpaceStatsError::from)?;
            if entries.peek().is_none() {
                return Ok(header);
            }
        }
    }

    fn scan_graph<V: redb::Value + 'static>(
        &self,
        table: Result<impl ReadableTable<[u8; 16], V>, redb::TableError>,
        header: &mut SpaceStatsHeader,
        project: impl for<'a> Fn(V::SelfType<'a>) -> (RowScope, GraphCensus),
    ) -> Result<(), StatsRebuildError> {
        let table = table.map_err(SpaceStatsError::from)?;
        for entry in table.iter().map_err(SpaceStatsError::from)? {
            if self.cancelled.load(Ordering::Relaxed) {
                return Err(StatsRebuildError::Disconnected);
            }
            let (_, row) = entry.map_err(SpaceStatsError::from)?;
            let (scope, contribution) = project(row.value());
            if scope == self.attempt.scope {
                header.apply_graph_transition(GraphCensus::default(), contribution)?;
            }
        }
        Ok(())
    }

    fn stream(&self, scratch: &Database) -> Result<(), StatsRebuildError> {
        let read = scratch.begin_read().map_err(SpaceStatsError::from)?;
        let table = read
            .open_table(SPACE_STATS_TABLE)
            .map_err(SpaceStatsError::from)?;
        let mut batch = Vec::with_capacity(BATCH_ROWS);
        let mut bytes = 0;
        for row in table.iter().map_err(SpaceStatsError::from)? {
            let (key, value) = row.map_err(SpaceStatsError::from)?;
            let size = CONTAINER_KEY_BYTES as usize + value.value().len();
            if batch.len() == BATCH_ROWS || bytes + size > IMPORT_BYTES {
                self.send(CandidateBatch::Rows(batch))?;
                batch = Vec::with_capacity(BATCH_ROWS);
                bytes = 0;
            }
            batch.push((key.value(), value.value().to_vec()));
            bytes += size;
        }
        if !batch.is_empty() {
            self.send(CandidateBatch::Rows(batch))?;
        }
        Ok(())
    }

    fn send(&self, batch: CandidateBatch) -> Result<(), StatsRebuildError> {
        self.sender
            .send(batch)
            .map_err(|_| StatsRebuildError::Disconnected)
    }
}

impl PublishedSpaceRecords {
    /// Read the pinned space's stats control row.
    pub fn reconcile_space_stats(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
    ) -> Result<StatsReconcile, MetadataSinkError> {
        if db.path() != self.generation().records_path() {
            return Err(MetadataSinkError::ScopeMismatch(
                "stats reconcile does not match the pinned space generation".into(),
            ));
        }
        let scope = RowScope::new(namespace, self.identity().space());
        let txn = db.read_txn().map_err(SpaceStatsError::from)?;
        let table = txn
            .open_table(SPACE_STATS_TABLE)
            .map_err(SpaceStatsError::from)?;
        Ok(readiness(load_control(&table, scope))?)
    }

    /// Commit a writer-owned attempt before any snapshot begins. The owner
    /// assigns an ID unique among all live callbacks of this generation.
    pub fn begin_stats_rebuild(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
        attempt: NonZeroU64,
    ) -> Result<StatsRebuildWriter, StatsRebuildError> {
        if db.path() != self.generation().records_path() {
            return Err(StatsRebuildError::Stale);
        }
        let identity = self.identity();
        let scope = RowScope::new(namespace, identity.space());
        #[cfg(target_os = "linux")]
        {
            let source = db.read_txn().map_err(SpaceStatsError::from)?;
            let readiness = read_derived_readiness(&source, scope, identity.generation())?;
            drop(source);
            let mut writer = StatsRebuildWriter::begin(db, scope, identity.generation(), attempt)?;
            if readiness == DerivedReadiness::Unpublished {
                writer.derived = Some(DerivedBanks {
                    identity,
                    count_cursor: None,
                    counts_complete: false,
                    settlement_cursor: None,
                });
            }
            Ok(writer)
        }
        #[cfg(not(target_os = "linux"))]
        StatsRebuildWriter::begin(db, scope, identity.generation(), attempt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space_stats::fixtures::{row, NAMESPACE, SPACE};
    use crate::space_stats::{
        record_transition, RedbSpaceStats, StatsAnswer, StatsDimension, StatsProvider,
    };
    use crate::tables::memory::{memory_scope_index_put, MemoryMetadata};

    const GENERATION: uuid::Uuid = uuid::Uuid::from_bytes([9; 16]);

    fn scope() -> RowScope {
        RowScope::from_bytes(NAMESPACE, SPACE)
    }

    fn database() -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        (dir, db)
    }

    fn start(db: &MetadataDb, id: u64) -> StatsRebuildWriter {
        StatsRebuildWriter::begin(db, scope(), GENERATION, NonZeroU64::new(id).unwrap()).unwrap()
    }

    fn write_rows(db: &MetadataDb, rows: impl IntoIterator<Item = MemoryMetadata>) {
        let write = db.write_txn().unwrap();
        for row in rows {
            let before = write
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(row.memory_id_bytes, &row)
                .unwrap()
                .map(|old| StatsImage::of(&old.value()));
            memory_scope_index_put(&write, NAMESPACE, SPACE, row.memory_id_bytes).unwrap();
            let _work = record_transition(
                &write,
                &StatsBudget::PER_SPACE,
                before,
                Some(StatsImage::of(&row)),
            )
            .unwrap();
        }
        write.commit().unwrap();
    }

    fn kind(db: &MetadataDb, kind: u8) -> StatsAnswer<u64> {
        let read = db.read_txn().unwrap();
        RedbSpaceStats::new(&read, scope())
            .cardinality(StatsDimension::Kind(kind))
            .unwrap()
    }

    fn control(db: &MetadataDb) -> SpaceStatsHeader {
        let read = db.read_txn().unwrap();
        load_control(&read.open_table(SPACE_STATS_TABLE).unwrap(), scope())
            .unwrap()
            .unwrap()
    }

    fn rebuild(
        dir: &tempfile::TempDir,
        db: &MetadataDb,
        mut writer: StatsRebuildWriter,
        after_snapshot: impl FnOnce(),
    ) -> usize {
        while !writer.clear(db).unwrap() {}
        let scan = writer.start_scan().unwrap();
        let file = tempfile::tempfile_in(dir.path()).unwrap();

        std::thread::scope(move |scope| {
            let worker = scope.spawn(|| scan.scan(db, file, 512 * 1024));
            let mut after_snapshot = Some(after_snapshot);
            let mut advances = 0;
            loop {
                match writer.advance_writer(db).unwrap() {
                    StatsRebuildProgress::WaitingForScan => std::thread::yield_now(),
                    StatsRebuildProgress::More => {
                        advances += 1;
                        if let Some(write) = after_snapshot.take() {
                            write();
                        }
                    }
                    StatsRebuildProgress::Published => break,
                }
            }
            worker.join().unwrap().unwrap();
            assert!(after_snapshot.is_none());
            advances
        })
    }

    fn recount_kind(db: &MetadataDb, kind: u8) -> u64 {
        let read = db.read_txn().unwrap();
        let rows = read.open_table(MEMORIES_TABLE).unwrap();
        rows.iter()
            .unwrap()
            .filter(|entry| {
                let (_, row) = entry.as_ref().unwrap();
                StatsImage::of(&row.value())
                    .entries()
                    .iter()
                    .any(|dimension| dimension == StatsDimension::Kind(kind))
            })
            .count() as u64
    }

    #[test]
    fn stats_rebuild_candidate_catches_up_to_recount() {
        for tail_size in [128u64, 384] {
            let (dir, db) = database();
            let writer = start(&db, 1);
            // These entries are visible to the snapshot and below its replay frontier.
            write_rows(&db, [row(1, 0, 1, 0, true)]);
            let advances = rebuild(&dir, &db, writer, || {
                assert_eq!(kind(&db, 0), StatsAnswer::Unindexed);
                write_rows(&db, (1..=tail_size).map(|slot| row(slot, 1, 2, 0, true)));
                assert_eq!(kind(&db, 1), StatsAnswer::Unindexed);
            });

            // One row import and one continuation per full batch before publication.
            assert_eq!(advances, 1 + (tail_size as usize - 1) / 128);
            assert_eq!(kind(&db, 0), StatsAnswer::Exact(0));
            assert_eq!(kind(&db, 1), StatsAnswer::Exact(recount_kind(&db, 1)));
            assert_eq!(
                control(&db).control(),
                (StatsBank::B, ControlState::Ready { attempt: 1 })
            );
        }
    }

    fn empty_candidate(dir: &tempfile::TempDir, db: &MetadataDb) -> StatsRebuildWriter {
        let mut writer = start(db, 1);
        assert!(writer.clear(db).unwrap());
        writer
            .start_scan()
            .unwrap()
            .scan(db, tempfile::tempfile_in(dir.path()).unwrap(), 512 * 1024)
            .unwrap();
        writer
    }

    #[test]
    fn stats_rebuild_candidate_rejects_stale_publish() {
        let (dir, db) = database();
        let mut stale = empty_candidate(&dir, &db);
        let _replacement = start(&db, 2);
        assert!(matches!(
            stale.advance_writer(&db),
            Err(StatsRebuildError::Stale)
        ));
        assert_eq!(
            control(&db).control(),
            (
                StatsBank::A,
                ControlState::Rebuilding {
                    attempt: 2,
                    next: 0,
                    bytes: 0,
                }
            )
        );
        assert_eq!(kind(&db, 0), StatsAnswer::Unindexed);
    }

    #[test]
    fn stats_rebuild_candidate_overflow_commits_and_retries() {
        use super::super::header::JOURNAL_MAX_ENTRIES;

        let (dir, db) = database();
        let mut candidate = empty_candidate(&dir, &db);
        let last = u64::from(JOURNAL_MAX_ENTRIES) + 1;
        write_rows(&db, (1..last).map(|slot| row(slot, 0, 1, 0, true)));
        assert!(matches!(
            control(&db).control(),
            (
                StatsBank::A,
                ControlState::Rebuilding {
                    attempt: 1,
                    next: JOURNAL_MAX_ENTRIES,
                    ..
                }
            )
        ));
        write_rows(&db, [row(last, 0, 1, 0, true)]);
        assert_eq!(recount_kind(&db, 0), last);
        assert_eq!(
            control(&db).control(),
            (StatsBank::A, ControlState::Unavailable)
        );
        assert_eq!(kind(&db, 0), StatsAnswer::Unindexed);
        assert!(matches!(
            candidate.advance_writer(&db),
            Err(StatsRebuildError::Stale)
        ));

        write_rows(&db, [row(last + 1, 0, 1, 0, true)]);
        assert_eq!(kind(&db, 0), StatsAnswer::Unindexed);

        let retry = start(&db, 2);
        assert_eq!(rebuild(&dir, &db, retry, || {}), 1);
        assert_eq!(kind(&db, 0), StatsAnswer::Exact(last + 1));
        let read = db.read_txn().unwrap();
        let table = read.open_table(SPACE_STATS_TABLE).unwrap();
        assert!(table
            .range(journal_key(scope(), 1, 0)..=journal_key(scope(), 1, u32::MAX))
            .unwrap()
            .next()
            .is_none());
    }

    #[test]
    fn stats_rebuild_candidate_cleanup_and_import_are_bounded() {
        use super::super::header::row_checksum;
        use super::super::store::{bank_container_key, decode_bitmap};

        for (size, dense) in [(129u32, false), (257, false), (129, true), (257, true)] {
            let (_dir, db) = database();
            let mut writer = start(&db, 1);
            let dimension = StatsDimension::Kind(0);
            let inactive_key = |hi| bank_container_key(scope(), StatsBank::B, dimension, hi);
            let sibling = bank_container_key(
                RowScope::from_bytes(NAMESPACE, [5; 16]),
                StatsBank::B,
                dimension,
                0,
            );
            let active = bank_container_key(scope(), StatsBank::A, dimension, 0);
            let row_range = inactive_key(0)..=inactive_key(u32::MAX);
            let count_rows = || {
                let read = db.read_txn().unwrap();
                let table = read.open_table(SPACE_STATS_TABLE).unwrap();
                let mut rows = table.range(row_range.clone()).unwrap();
                rows.try_fold(0, |count, row| row.map(|_| count + 1))
                    .unwrap()
            };
            let write = db.write_txn().unwrap();
            let mut table = write.open_table(SPACE_STATS_TABLE).unwrap();
            for key in (0..size).map(inactive_key).chain([sibling, active]) {
                table.insert(key, [0].as_slice()).unwrap();
            }
            drop(table);
            write.commit().unwrap();

            let mut remaining = size as usize;
            loop {
                let finished = writer.clear(&db).unwrap();
                assert_eq!(count_rows(), remaining.saturating_sub(128));
                if finished {
                    assert!(remaining < 128);
                    break;
                }
                remaining -= 128;
            }
            let read = db.read_txn().unwrap();
            let table = read.open_table(SPACE_STATS_TABLE).unwrap();
            assert!(table.get(active).unwrap().is_some());
            assert!(table.get(sibling).unwrap().is_some());
            drop(table);
            drop(read);

            let scratch = Database::builder()
                .create_with_backend(redb::backends::InMemoryBackend::new())
                .unwrap();
            let write = scratch.begin_write().unwrap();
            let mut table = write.open_table(SPACE_STATS_TABLE).unwrap();
            let bitmap: roaring::RoaringBitmap = if dense {
                (0..=u32::from(u16::MAX)).step_by(2).collect()
            } else {
                std::iter::once(1).collect()
            };
            let mut payload = Vec::new();
            bitmap.serialize_into(&mut payload).unwrap();
            for hi in 0..size {
                let key = inactive_key(hi);
                let mut encoded = payload.clone();
                encoded.extend_from_slice(&row_checksum(&key, &payload));
                assert_eq!(decode_bitmap(&key, &encoded).unwrap(), bitmap);
                table.insert(key, encoded.as_slice()).unwrap();
            }
            drop(table);
            write.commit().unwrap();
            let scan = writer.start_scan().unwrap();
            let rows_per_batch = 128.min((64 * 1024) / (payload.len() + 8 + 33));
            let db = &db;
            std::thread::scope(move |threads| {
                let worker = threads.spawn(move || scan.stream(&scratch));
                let mut imported = 0;
                while imported < size as usize {
                    match writer.advance_writer(db).unwrap() {
                        StatsRebuildProgress::WaitingForScan => std::thread::yield_now(),
                        StatsRebuildProgress::More => {
                            imported = (imported + rows_per_batch).min(size as usize);
                            assert_eq!(count_rows(), imported);
                        }
                        StatsRebuildProgress::Published => panic!("no publication marker was sent"),
                    }
                }
                worker.join().unwrap().unwrap();
            });
        }
    }
}
