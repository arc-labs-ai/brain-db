//! Snapshot adapter for the resident facet summaries.

use std::collections::{BTreeSet, HashSet};
use std::num::NonZeroUsize;
use std::ops::Bound;

use brain_core::{EntityId, MemoryId};
use brain_metadata::db::StoreRead;
use brain_metadata::space_stats::{
    facet_change_position, read_lifecycle_count, visit_facet_changes, FacetChange,
    MemoryLifecycleState, RedbSpaceStats, StatsDimension,
};
use brain_metadata::tables::entity_mention::EntityFacetTotals;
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
    entities: Vec<(EntityId, u64)>,
}

impl Changes {
    fn read(
        before: &ReadTransaction,
        after: &ReadTransaction,
        scope: RowScope,
        from: u64,
    ) -> Result<Option<Self>> {
        let snapshot = SnapshotFacets::read(after, scope)?;
        let mut seen_memories = HashSet::new();
        let mut memories = Vec::new();
        let mut dirty_entities = BTreeSet::new();
        if !visit_facet_changes(
            after,
            scope,
            from,
            snapshot.position,
            |change| match change {
                FacetChange::Memory(id) => {
                    if seen_memories.insert(id) {
                        memories.push(id);
                    }
                }
                FacetChange::Entity(id) => {
                    dirty_entities.insert(id);
                }
            },
        )? {
            return Ok(None);
        }
        let mut rows = Vec::with_capacity(memories.len());
        let mut speakers = Vec::new();
        if !memories.is_empty() {
            let old_rows = before.open_table(MEMORIES_TABLE)?;
            let new_rows = after.open_table(MEMORIES_TABLE)?;
            let old_speakers = SpeakerPostings::open(before)?;
            let new_speakers = SpeakerPostings::open(after)?;
            let mut removed = Vec::new();
            let mut added = Vec::new();
            for id in memories {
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
        let mut entities = Vec::with_capacity(dirty_entities.len());
        if !dirty_entities.is_empty() {
            let totals = EntityFacetTotals::open(after, scope)?;
            for id in dirty_entities {
                entities.push((id, totals.total(id)?));
            }
        }
        Ok(Some(Self {
            snapshot,
            rows,
            speakers,
            entities,
        }))
    }

    fn apply(self, counts: &mut FacetSet) {
        for row in self.rows {
            counts.row_change(row.before, row.after);
        }
        for speaker in self.speakers {
            counts.speaker_change(speaker.digest, speaker.current, speaker.added);
        }
        for (entity, total) in self.entities {
            counts.set_entity_total(entity, total);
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
    cursor: BuildCursor,
}

enum BuildCursor {
    Memories(Option<[u8; 16]>),
    Entities(Option<EntityId>),
    Complete,
}

impl FacetBuildJob {
    pub fn ticket(&self) -> FacetBuildTicket {
        self.ticket
    }

    /// Visit at most one batch of rows or entity totals. True means both are exhausted.
    pub fn step(&mut self, rows: NonZeroUsize) -> Result<bool> {
        match self.cursor {
            BuildCursor::Memories(after) => {
                self.step_memories(after, rows)?;
                Ok(false)
            }
            BuildCursor::Entities(after) => self.step_entities(after, rows),
            BuildCursor::Complete => Ok(true),
        }
    }

    fn step_memories(&mut self, after: Option<[u8; 16]>, rows: NonZeroUsize) -> Result<()> {
        let table = self.snapshot.open_table(MEMORIES_TABLE)?;
        let speakers = SpeakerPostings::open(&self.snapshot)?;
        let lower = after.map_or(Bound::Unbounded, Bound::Excluded);
        let mut iter = table.range((lower, Bound::Unbounded))?;
        for _ in 0..rows.get() {
            let Some(entry) = iter.next() else {
                self.cursor = BuildCursor::Entities(None);
                break;
            };
            let (key, row) = entry?;
            let mut current = Contribution::default();
            current.row(&row.value(), self.scope);
            self.counts.row_change(None, current.current);
            speakers.visit(MemoryId::from_be_bytes(key.value()), |digest| {
                self.counts
                    .speaker_change(digest, current.current.is_some(), true);
            })?;
            self.cursor = BuildCursor::Memories(Some(key.value()));
        }
        Ok(())
    }

    fn step_entities(&mut self, after: Option<EntityId>, rows: NonZeroUsize) -> Result<bool> {
        let totals = EntityFacetTotals::open(&self.snapshot, self.scope)?;
        let mut iter = totals.totals_after(after)?;
        for _ in 0..rows.get() {
            let Some(entry) = iter.next() else {
                self.cursor = BuildCursor::Complete;
                return Ok(true);
            };
            let (entity, total) = entry?;
            self.counts.set_entity_total(entity, total);
            self.cursor = BuildCursor::Entities(Some(entity));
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
            cursor: BuildCursor::Memories(None),
        }))
    }

    pub fn install_facet_build(&self, mut job: FacetBuildJob) -> Result<bool> {
        let planning = &self.resident.records.planning;
        let result = (|| {
            if !matches!(job.cursor, BuildCursor::Complete) {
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

#[cfg(test)]
mod tests {
    use super::super::planning::predicate_matches_tests::{resident_with_facets, soft_forget};
    use super::super::ResidentSpaceRecords;
    use super::*;
    use crate::executor::resident_space_vectors::fixture::{
        axis, entity, id, keys, Memory, NAMESPACE,
    };
    use crate::query::PredicateMatches;
    use brain_core::{MemoryKind, SessionId};
    use brain_metadata::space_stats::purge_space_stats;
    use brain_metadata::tables::entity_mention::{
        put_mention_and_citation, remove_citation, EntityMentionRow, MentionAad, MentionCitation,
        MentionCitationKey, MentionCitationRow, MentionIdentity, MentionPayload, MentionSequence,
    };
    use brain_metadata::SpacePlacement;

    fn cite(
        records: &ResidentSpaceRecords,
        placement: SpacePlacement,
        entity: EntityId,
        memory: Memory,
    ) -> MentionCitationKey {
        let identity = records.identity();
        let scope = RowScope::new(NAMESPACE, identity.space());
        let keys = keys();
        let mention =
            || MentionIdentity::new(scope, entity, memory.at, MentionSequence::FIRST, None);
        let cited = || MentionCitation::new(id(memory.slot), SessionId(memory.session), memory.at);
        let aad = MentionAad::stable(scope, entity, None, memory.at, MentionSequence::FIRST);
        let spelling = MentionPayload::named("entity").encode();
        let spelling =
            EntityMentionRow::new(mention(), keys.seal_mention(None, &aad, &spelling).unwrap());
        let aad = MentionAad::citation(mention(), cited());
        let attributes = MentionPayload::named("").encode();
        let citation = MentionCitationRow::new(
            &spelling,
            cited(),
            keys.seal_mention(None, &aad, &attributes).unwrap(),
        );
        records
            .try_write(identity)
            .unwrap()
            .resident()
            .commit_with_records(placement, std::convert::identity, |_, txn| {
                put_mention_and_citation(&txn, scope, Some(identity), &spelling, &citation)
                    .unwrap();
                txn.commit().unwrap();
                Ok(citation.key())
            })
            .unwrap()
    }

    #[test]
    fn resident_entity_counts_follow_the_durable_facet_frontier() {
        let [first, second] = [1, 2].map(|slot| Memory::new(slot, axis(1)));
        let (records, _dir, placement) = resident_with_facets(
            &[
                (first, MemoryKind::Episodic),
                (second, MemoryKind::Episodic),
            ],
            "fixture",
        );
        let identity = records.identity();
        let scope = RowScope::new(NAMESPACE, identity.space());
        let planning = &records.records.planning;
        let (selected, unmodified) = (entity(1), entity(2));
        let first_citation = cite(&records, placement, selected, first);
        cite(&records, placement, unmodified, first);
        assert_eq!(
            planning.entity_matches(selected),
            PredicateMatches::unknown()
        );

        let mut job = records
            .try_write(identity)
            .unwrap()
            .begin_facet_build(&keys())
            .unwrap()
            .unwrap();
        let second_citation = cite(&records, placement, selected, second);
        while !job.step(NonZeroUsize::MIN).unwrap() {}
        assert!(records
            .try_write(identity)
            .unwrap()
            .install_facet_build(job)
            .unwrap());
        let check = |entity, upper| {
            assert_eq!(
                planning.entity_matches(entity),
                PredicateMatches::at_most(upper)
            );
        };
        check(selected, 2);
        check(unmodified, 1);
        check(entity(3), 0);

        soft_forget(&records, placement, id(second.slot), second.at + 1);
        check(selected, 2);
        for (citation, remaining) in [(first_citation, 1), (second_citation, 0)] {
            records
                .try_write(identity)
                .unwrap()
                .resident()
                .commit_with_records(placement, std::convert::identity, |_, txn| {
                    remove_citation(&txn, scope, Some(identity), citation).unwrap();
                    txn.commit().unwrap();
                    Ok(())
                })
                .unwrap();
            check(selected, remaining);
        }
        check(unmodified, 1);

        records
            .try_write(identity)
            .unwrap()
            .resident()
            .commit_with_records(placement, std::convert::identity, |_, txn| {
                purge_space_stats(&txn, scope).unwrap();
                txn.commit().unwrap();
                Ok(())
            })
            .unwrap();
        assert_eq!(
            planning.entity_matches(unmodified),
            PredicateMatches::unknown()
        );
    }
}
