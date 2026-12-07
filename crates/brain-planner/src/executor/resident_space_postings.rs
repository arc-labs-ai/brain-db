//! Durable lexical candidates under the pinned generation's derived directory.

use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::time::{Duration, Instant};

use brain_index::{tantivy_shard::tokenizer::lexical_terms, RankedItem};
use brain_metadata::CountingBackend;
use brain_storage::DiskClass;
use redb::{
    MultimapTableDefinition, ReadableDatabase, ReadableMultimapTable, ReadableTable,
    ReadableTableMetadata, TableDefinition,
};

use super::exact_recall::ranked;
use super::{
    GenerationKeyError, MemoryId, MemoryMetadata, ResidentSpaceRecordsError, ResidentSpaceUse,
    SubjectDataKeys, SubjectId,
};
use crate::recall_limits::TEXT_BYTES;

const COVERAGE: TableDefinition<(), [u8; 32]> = TableDefinition::new("coverage");
const TERMS: MultimapTableDefinition<[u8; 32], [u8; 16]> =
    MultimapTableDefinition::new("memory_terms");
const REBUILD_ROWS: u64 = 131_072;
const REBUILD_BYTES: u64 = 64 * 1024 * 1024;
const REBUILD_INSERTS: u64 = 1_048_576;
const LOOKUP_STEPS: u64 = 262_144;

#[derive(Default)]
pub struct LexicalCounters {
    source_rows: u64,
    posting_entries: u64,
    predicate: PredicateWork,
}

impl LexicalCounters {
    pub const fn source_rows(&self) -> u64 {
        self.source_rows
    }

    pub const fn posting_entries(&self) -> u64 {
        self.posting_entries
    }

    pub fn into_predicate(self) -> PredicateWork {
        self.predicate
    }
}

#[derive(Default)]
pub struct PredicateWork {
    evaluations: u64,
    rejections: u64,
    accepted: u64,
    elapsed: Duration,
}

impl PredicateWork {
    pub fn evaluate(&mut self, predicate: impl FnOnce() -> bool) -> bool {
        let started = Instant::now();
        let accepted = predicate();
        self.elapsed = self.elapsed.saturating_add(started.elapsed());
        self.evaluations = self.evaluations.saturating_add(1);
        self.rejections = self.rejections.saturating_add(u64::from(!accepted));
        self.accepted = self.accepted.saturating_add(u64::from(accepted));
        accepted
    }

    pub const fn evaluations(&self) -> u64 {
        self.evaluations
    }

    pub const fn rejections(&self) -> u64 {
        self.rejections
    }

    pub const fn accepted(&self) -> u64 {
        self.accepted
    }

    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn exact_recall_observation_counters_saturate_predicate() {
        let mut work = PredicateWork {
            evaluations: u64::MAX - 1,
            rejections: u64::MAX - 1,
            accepted: u64::MAX - 1,
            elapsed: Duration::MAX,
        };
        assert!(!work.evaluate(|| false));
        assert!(!work.evaluate(|| false));
        assert!(work.evaluate(|| true));
        assert!(work.evaluate(|| true));
        assert_eq!(work.accepted(), u64::MAX);
        assert_eq!(work.evaluations(), u64::MAX);
        assert_eq!(work.rejections(), u64::MAX);
        assert_eq!(work.elapsed(), Duration::MAX);
    }
}

pub struct LexicalTraversal<'a, C> {
    candidate_ceiling: usize,
    checkpoint: C,
    counters: Option<&'a mut LexicalCounters>,
}

impl<'a, C> LexicalTraversal<'a, C> {
    pub fn new(candidate_ceiling: usize, checkpoint: C) -> Self {
        Self {
            candidate_ceiling,
            checkpoint,
            counters: None,
        }
    }

    pub fn with_counters(self, counters: &'a mut LexicalCounters) -> Self {
        Self {
            counters: Some(counters),
            ..self
        }
    }
}

impl ResidentSpaceUse {
    pub fn lexical_candidates_checked<K: SubjectDataKeys, E: From<ResidentSpaceRecordsError>>(
        &self,
        source: &redb::ReadTransaction,
        memories: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        terms: &HashSet<String>,
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        traversal: LexicalTraversal<'_, impl FnMut() -> Result<(), E>>,
        postings_elapsed: &mut Duration,
        rebuild: &mut Option<(Duration, u64)>,
    ) -> Result<Vec<RankedItem>, E> {
        let LexicalTraversal {
            candidate_ceiling,
            mut checkpoint,
            mut counters,
        } = traversal;
        checkpoint()?;
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let postings_timing = Instant::now();
        let file = self
            .records
            .pin
            .generation()
            .open_recall_postings()
            .map_err(index_error)?;
        let index = redb::Database::builder()
            .set_cache_size(4 * 1024 * 1024)
            .create_with_backend(CountingBackend::new(
                redb::backends::FileBackend::new(file),
                DiskClass::Postings,
            ))
            .map_err(index_error)?;
        let rows = memories.len().map_err(ResidentSpaceRecordsError::from)?;
        let epoch = self.postings_epoch(source, rows)?;
        let covered = {
            let txn = index.begin_read().map_err(index_error)?;
            let result = match txn.open_table(COVERAGE) {
                Ok(coverage) => coverage
                    .get(())
                    .map_err(index_error)?
                    .is_some_and(|stamp| stamp.value() == epoch),
                Err(redb::TableError::TableDoesNotExist(_)) => false,
                Err(error) => return Err(index_error(error).into()),
            };
            result
        };
        if !covered {
            let rebuild_timing = Instant::now();
            checkpoint()?;
            if rows > REBUILD_ROWS {
                return Err(ResidentSpaceRecordsError::SearchBudget {
                    resource: "postings source row",
                    limit: REBUILD_ROWS,
                }
                .into());
            }
            let mut bytes_left = REBUILD_BYTES;
            let mut inserts_left = REBUILD_INSERTS;
            let write = index.begin_write().map_err(index_error)?;
            write.delete_multimap_table(TERMS).map_err(index_error)?;
            {
                let mut postings = write.open_multimap_table(TERMS).map_err(index_error)?;
                let mut last_key = None;
                for entry in memories.iter().map_err(ResidentSpaceRecordsError::from)? {
                    checkpoint()?;
                    let (id, stored) = entry.map_err(ResidentSpaceRecordsError::from)?;
                    if let Some(work) = counters.as_deref_mut() {
                        work.source_rows = work.source_rows.saturating_add(1);
                    }
                    let id = MemoryId::from_be_bytes(id.value());
                    let row = stored.value();
                    self.check_search_row(id, &row)?;
                    if !row.is_active() || row.text_size == 0 {
                        continue;
                    }
                    if u64::from(row.text_size) > TEXT_BYTES {
                        return Err(ResidentSpaceRecordsError::SearchBudget {
                            resource: "text byte",
                            limit: TEXT_BYTES,
                        }
                        .into());
                    }
                    charge(
                        &mut bytes_left,
                        u64::from(row.text_size),
                        REBUILD_BYTES,
                        "postings rebuild text byte",
                    )?;
                    let subject = row.subject();
                    if last_key
                        .as_ref()
                        .is_none_or(|(previous, _)| *previous != subject)
                    {
                        last_key = Some((
                            subject,
                            keys(subject).map_err(ResidentSpaceRecordsError::from)?,
                        ));
                    }
                    let (_, key) = last_key.as_ref().expect("key acquired above");
                    checkpoint()?;
                    let text = self.read_text(source, &row, key)?.unwrap_or_default();
                    checkpoint()?;
                    let tokens = lexical_terms(&text);
                    checkpoint()?;
                    let mut distinct = HashSet::new();
                    for term in &tokens {
                        checkpoint()?;
                        if distinct.insert(term) {
                            charge(
                                &mut inserts_left,
                                1,
                                REBUILD_INSERTS,
                                "postings rebuild insert",
                            )?;
                            postings
                                .insert(term_key(term), id.to_be_bytes())
                                .map_err(index_error)?;
                        }
                    }
                }
                write
                    .open_table(COVERAGE)
                    .map_err(index_error)?
                    .insert((), epoch)
                    .map_err(index_error)?;
            }
            checkpoint()?;
            write.commit().map_err(index_error)?;
            *rebuild = Some((rebuild_timing.elapsed(), rows));
        }

        *postings_elapsed = postings_timing.elapsed();
        let txn = index.begin_read().map_err(index_error)?;
        let postings = txn.open_multimap_table(TERMS).map_err(index_error)?;
        let mut matches = HashMap::new();
        let mut lookup_steps_left = LOOKUP_STEPS;
        for term in terms {
            checkpoint()?;
            charge(
                &mut lookup_steps_left,
                1,
                LOOKUP_STEPS,
                "postings lookup step",
            )?;
            for id in postings.get(term_key(term)).map_err(index_error)? {
                checkpoint()?;
                charge(
                    &mut lookup_steps_left,
                    1,
                    LOOKUP_STEPS,
                    "postings lookup step",
                )?;
                let id = MemoryId::from_be_bytes(id.map_err(index_error)?.value());
                if let Some(work) = counters.as_deref_mut() {
                    work.posting_entries = work.posting_entries.saturating_add(1);
                }
                let Some(row) = self.read_memory_from(memories, id)? else {
                    continue;
                };
                let accepted = match counters.as_deref_mut() {
                    Some(work) => work.predicate.evaluate(|| accepts(&row)),
                    None => accepts(&row),
                };
                if accepted {
                    let at_capacity = matches.len() >= candidate_ceiling;
                    let candidate = matches.entry(id);
                    if at_capacity && matches!(candidate, Entry::Vacant(_)) {
                        return Err(ResidentSpaceRecordsError::SearchBudget {
                            resource: "lexical candidate",
                            limit: candidate_ceiling as u64,
                        }
                        .into());
                    }
                    *candidate.or_insert(0_u32) += 1;
                }
            }
        }
        let ranked_matches = matches
            .into_iter()
            .map(|(id, count)| ranked(id, count as f32 / terms.len() as f32))
            .collect();
        checkpoint()?;
        Ok(ranked_matches)
    }

    fn postings_epoch(
        &self,
        source: &redb::ReadTransaction,
        rows: u64,
    ) -> Result<[u8; 32], ResidentSpaceRecordsError> {
        use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;

        let next_lsn = match source.open_table(NEXT_LSN_TABLE) {
            Ok(table) => table.get(())?.map_or(0, |lsn| lsn.value()),
            Err(redb::TableError::TableDoesNotExist(_)) => 0,
            Err(error) => return Err(error.into()),
        };
        let identity = self.identity();
        let mut epoch = blake3::Hasher::new_derive_key("brain recall lexical coverage");
        epoch.update(identity.namespace().as_bytes());
        epoch.update(identity.space().0.as_bytes());
        epoch.update(identity.generation().as_bytes());
        epoch.update(&next_lsn.to_le_bytes());
        epoch.update(&rows.to_le_bytes());
        epoch.update(brain_index::tantivy_shard::tokenizer::active_lexical_language().as_bytes());
        Ok(*epoch.finalize().as_bytes())
    }
}

fn charge(
    remaining: &mut u64,
    amount: u64,
    limit: u64,
    resource: &'static str,
) -> Result<(), ResidentSpaceRecordsError> {
    *remaining = remaining
        .checked_sub(amount)
        .ok_or(ResidentSpaceRecordsError::SearchBudget { resource, limit })?;
    Ok(())
}

fn term_key(term: &str) -> [u8; 32] {
    *blake3::hash(term.as_bytes()).as_bytes()
}

fn index_error(error: impl std::fmt::Display) -> ResidentSpaceRecordsError {
    ResidentSpaceRecordsError::SearchIndex(error.to_string())
}
