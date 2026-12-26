//! Snapshot adapter for the resident facet summaries.

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::ops::Bound;

use brain_core::MemoryId;
use brain_metadata::db::StoreRead;
use brain_metadata::space_stats::{
    facet_change_position, read_lifecycle_count, visit_facet_changes, FacetChange,
    MemoryLifecycleState, RedbSpaceStats, StatsDimension,
};
use brain_metadata::tables::lexical_postings::{
    lexical_key_id, speaker_postings_total, SpeakerPostings, LEXICAL_KEY_ID_LEN,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{
    lexical_key, LexicalPostingsError, MetadataDb, MetadataDbError, RowScope, SubjectDataKeys,
};
use redb::{ReadTransaction, ReadableTable};

use super::planning::{CurrentFacets, FacetSet, FacetTotals};
use super::{FacetBuildTicket, ResidentSpaceRecordsError, ResidentSpaceWrite, SpacePlanning};

type Result<T> = std::result::Result<T, ResidentSpaceRecordsError>;

struct SnapshotFacets {
    totals: FacetTotals,
    key: Option<[u8; LEXICAL_KEY_ID_LEN]>,
    position: u64,
}

impl SnapshotFacets {
    fn read(txn: &ReadTransaction, scope: RowScope) -> Result<Self> {
        let active = RedbSpaceStats::new(txn, scope).live_memory_rows()?;
        let current = if let Some(active) = active {
            let superseded = read_lifecycle_count(txn, scope, MemoryLifecycleState::Superseded)
                .map_err(|error| ResidentSpaceRecordsError::SearchIndex(error.to_string()))?;
            active.checked_sub(superseded)
        } else {
            None
        };
        Ok(Self {
            totals: FacetTotals {
                current,
                speaker_postings: Some(speaker_postings_total(txn)?),
            },
            key: lexical_key_id(txn)?,
            position: facet_change_position(txn, scope)?,
        })
    }

    fn validate(&self, facets: &mut FacetSet) {
        facets.reconcile(self.totals, self.key);
    }
}

#[derive(Default)]
struct Contribution {
    active: bool,
    current: Option<CurrentFacets>,
}

impl Contribution {
    fn row(&mut self, row: &MemoryMetadata, scope: RowScope) {
        if row.namespace_id == scope.namespace_id && row.space_id_bytes == scope.space_id_bytes {
            self.active = row.is_active();
            if self.active && row.superseded_by().is_none() && !row.is_hard_forgotten() {
                let StatsDimension::Day(day) = StatsDimension::day_of(row.ingested_at) else {
                    unreachable!("day_of yields a day dimension");
                };
                self.current = Some(CurrentFacets::new(row.session_id, day));
            }
        }
    }
}

struct RowChange {
    before: Option<CurrentFacets>,
    after: Option<CurrentFacets>,
}

struct SpeakerChange {
    digest: [u8; 32],
    current: bool,
    added: bool,
}

struct Changes {
    snapshot: SnapshotFacets,
    rows: Vec<RowChange>,
    speakers: Vec<SpeakerChange>,
}

impl Changes {
    fn read(
        before: &ReadTransaction,
        after: &ReadTransaction,
        scope: RowScope,
        from: u64,
    ) -> Result<Option<Self>> {
        let snapshot = SnapshotFacets::read(after, scope)?;
        let mut seen = HashSet::new();
        let mut ids = Vec::new();
        if !visit_facet_changes(after, scope, from, snapshot.position, |change| {
            let FacetChange::Memory(id) = change else {
                return;
            };
            if seen.insert(id) {
                ids.push(id);
            }
        })? {
            return Ok(None);
        }
        let mut rows = Vec::with_capacity(ids.len());
        let mut speakers = Vec::new();
        if !ids.is_empty() {
            let old_rows = before.open_table(MEMORIES_TABLE)?;
            let new_rows = after.open_table(MEMORIES_TABLE)?;
            let old_speakers = SpeakerPostings::open(before)?;
            let new_speakers = SpeakerPostings::open(after)?;
            let mut removed = Vec::new();
            let mut added = Vec::new();
            for id in ids {
                let image = |rows: &redb::ReadOnlyTable<_, MemoryMetadata>| -> Result<_> {
                    let mut image = Contribution::default();
                    let row = rows.get(id.to_be_bytes())?;
                    if let Some(row) = &row {
                        image.row(&row.value(), scope);
                    }
                    Ok((row.is_some(), image))
                };
                let (existed, before) = image(&old_rows)?;
                let (_, after) = image(&new_rows)?;
                if existed && !before.active && after.active {
                    return Ok(None);
                }
                rows.push(RowChange {
                    before: before.current,
                    after: after.current,
                });

                removed.clear();
                added.clear();
                old_speakers.visit(id, |digest| removed.push(digest))?;
                new_speakers.visit(id, |digest| added.push(digest))?;
                let before_current = before.current.is_some();
                let after_current = after.current.is_some();
                for digest in &removed {
                    if before_current != after_current || added.binary_search(digest).is_err() {
                        speakers.push(SpeakerChange {
                            digest: *digest,
                            current: before_current,
                            added: false,
                        });
                    }
                }
                for digest in &added {
                    if before_current != after_current || removed.binary_search(digest).is_err() {
                        speakers.push(SpeakerChange {
                            digest: *digest,
                            current: after_current,
                            added: true,
                        });
                    }
                }
            }
        }
        Ok(Some(Self {
            snapshot,
            rows,
            speakers,
        }))
    }

    fn apply(self, counts: &mut FacetSet) {
        for row in self.rows {
            counts.row_change(row.before, row.after);
        }
        for speaker in self.speakers {
            counts.speaker_change(speaker.digest, speaker.current, speaker.added);
        }
        self.snapshot.validate(counts);
    }
}

pub fn commit_basis(db: &MetadataDb, planning: &SpacePlanning) -> Result<Option<StoreRead>> {
    planning
        .facet_position()
        .map(|_| {
            db.read_txn()
                .map_err(|error| MetadataDbError::from(error).into())
        })
        .transpose()
}

pub fn refresh(
    basis: Result<Option<StoreRead>>,
    snapshot: &ReadTransaction,
    scope: RowScope,
    planning: &SpacePlanning,
) -> Result<()> {
    let before = basis?;
    let Some(from) = planning.facet_position() else {
        return Ok(());
    };
    let Some(before) = before else {
        planning.discard_facets();
        return Ok(());
    };
    if facet_change_position(&before, scope)? != from {
        planning.discard_facets();
        return Ok(());
    }
    match Changes::read(&before, snapshot, scope, from)? {
        Some(changes) => {
            planning.advance_facets(changes.snapshot.position, |counts| changes.apply(counts))
        }
        None => planning.discard_facets(),
    }
    Ok(())
}

/// Resumable build pinned to one generation snapshot under the writer.
pub struct FacetBuildJob {
    snapshot: StoreRead,
    scope: RowScope,
    ticket: FacetBuildTicket,
    counts: FacetSet,
    position: u64,
    after: Option<[u8; 16]>,
    complete: bool,
}

impl FacetBuildJob {
    pub fn ticket(&self) -> FacetBuildTicket {
        self.ticket
    }

    /// Visit at most one batch of memory rows. True means the snapshot is exhausted.
    pub fn step(&mut self, rows: NonZeroUsize) -> Result<bool> {
        let table = self.snapshot.open_table(MEMORIES_TABLE)?;
        let speakers = SpeakerPostings::open(&self.snapshot)?;
        let lower = self.after.map_or(Bound::Unbounded, Bound::Excluded);
        let mut iter = table.range((lower, Bound::Unbounded))?;
        for _ in 0..rows.get() {
            let Some(entry) = iter.next() else {
                self.complete = true;
                return Ok(true);
            };
            let (key, row) = entry?;
            let mut current = Contribution::default();
            current.row(&row.value(), self.scope);
            self.counts.row_change(None, current.current);
            speakers.visit(MemoryId::from_be_bytes(key.value()), |digest| {
                self.counts
                    .speaker_change(digest, current.current.is_some(), true);
            })?;
            self.after = Some(key.value());
        }
        Ok(false)
    }
}

impl ResidentSpaceWrite {
    /// Pin one build under the generation writer. Scan steps use the blocking pool.
    pub fn begin_facet_build(&self, keys: &dyn SubjectDataKeys) -> Result<Option<FacetBuildJob>> {
        let records = &self.resident.records;
        if !records.planning.facets_wanted() {
            return Ok(None);
        }
        let snap = records.db.read_txn().map_err(MetadataDbError::from)?;
        let scope = RowScope::new(records.namespace, self.identity().space());
        let key = match lexical_key(&snap, Some(keys), scope.namespace_id, scope.space()) {
            Ok(key) => Some(key),
            Err(LexicalPostingsError::KeyAbsent) => None,
            Err(error) => return Err(error.into()),
        };
        let position = facet_change_position(&snap, scope)?;
        let Some(ticket) = records.planning.pin_facets() else {
            return Ok(None);
        };
        Ok(Some(FacetBuildJob {
            snapshot: snap,
            scope,
            ticket,
            counts: FacetSet::new(records.planning.facet_budget_bytes(), key),
            position,
            after: None,
            complete: false,
        }))
    }

    pub fn install_facet_build(&self, mut job: FacetBuildJob) -> Result<bool> {
        let planning = &self.resident.records.planning;
        let result = (|| {
            if !job.complete {
                return Ok(false);
            }
            let records = &self.resident.records;
            let after = records.db.read_txn().map_err(MetadataDbError::from)?;
            let Some(changes) = Changes::read(&job.snapshot, &after, job.scope, job.position)?
            else {
                return Ok(false);
            };
            let position = changes.snapshot.position;
            changes.apply(&mut job.counts);
            Ok(planning.install_facets(job.ticket, position, job.counts))
        })();
        if !matches!(result, Ok(true)) {
            planning.abandon_facets(job.ticket);
        }
        result
    }

    pub fn abandon_facet_build(&self, ticket: FacetBuildTicket) {
        self.resident.records.planning.abandon_facets(ticket);
    }
}

/// Advise the existing background scheduler while the resident is published.
impl super::ResidentSpaceRecords {
    pub fn facet_counts_wanted(&self) -> bool {
        self.records.planning.facets_wanted()
    }
}
