//! Durable lexical candidates under the pinned generation's derived directory.

use std::collections::hash_map::Entry;

use redb::{MultimapTableDefinition, ReadableDatabase, ReadableMultimapTable, TableDefinition};

use super::*;

const COVERAGE: TableDefinition<(), [u8; 32]> = TableDefinition::new("coverage");
const TERMS: MultimapTableDefinition<[u8; 32], [u8; 16]> =
    MultimapTableDefinition::new("memory_terms");
const MAX_LEXICAL_CANDIDATES: usize = 65_536;
const MAX_DOCUMENT_BYTES: u64 = 8 * 1024 * 1024;
const CHECKPOINT_INTERVAL: usize = 64;

#[derive(Default)]
pub struct LexicalCounters {
    source_rows: u64,
    posting_entries: u64,
    predicate_evaluations: u64,
    predicate_rejections: u64,
}

impl LexicalCounters {
    pub const fn source_rows(&self) -> u64 {
        self.source_rows
    }

    pub const fn posting_entries(&self) -> u64 {
        self.posting_entries
    }

    pub const fn predicate_evaluations(&self) -> u64 {
        self.predicate_evaluations
    }

    pub const fn predicate_rejections(&self) -> u64 {
        self.predicate_rejections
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
    pub fn lexical_candidates<K: SubjectDataKeys>(
        &self,
        source: &redb::ReadTransaction,
        memories: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        terms: &HashSet<String>,
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    ) -> Result<Vec<RankedItem>, ResidentSpaceRecordsError> {
        self.lexical_candidates_checked(
            source,
            memories,
            terms,
            accepts,
            keys,
            LexicalTraversal::new(MAX_LEXICAL_CANDIDATES, || Ok(())),
        )
    }

    pub fn lexical_candidates_checked<K: SubjectDataKeys, E: From<ResidentSpaceRecordsError>>(
        &self,
        source: &redb::ReadTransaction,
        memories: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        terms: &HashSet<String>,
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        traversal: LexicalTraversal<'_, impl FnMut() -> Result<(), E>>,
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
        let file = self
            .records
            .pin
            .generation()
            .open_recall_postings()
            .map_err(index_error)?;
        let index = redb::Database::builder()
            .set_cache_size(4 * 1024 * 1024)
            .create_with_backend(redb::backends::FileBackend::new(file))
            .map_err(index_error)?;
        let epoch = self.postings_epoch(
            source,
            memories.len().map_err(ResidentSpaceRecordsError::from)?,
        )?;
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
            let write = index.begin_write().map_err(index_error)?;
            write.delete_multimap_table(TERMS).map_err(index_error)?;
            {
                let mut postings = write.open_multimap_table(TERMS).map_err(index_error)?;
                let mut last_key = None;
                for (offset, entry) in memories
                    .iter()
                    .map_err(ResidentSpaceRecordsError::from)?
                    .enumerate()
                {
                    if offset % CHECKPOINT_INTERVAL == 0 {
                        checkpoint()?;
                    }
                    let (id, stored) = entry.map_err(ResidentSpaceRecordsError::from)?;
                    if let Some(work) = counters.as_deref_mut() {
                        work.source_rows += 1;
                    }
                    let id = MemoryId::from_be_bytes(id.value());
                    let row = stored.value();
                    self.check_search_row(id, &row)?;
                    if !row.is_active() || row.text_size == 0 {
                        continue;
                    }
                    if u64::from(row.text_size) > MAX_DOCUMENT_BYTES {
                        return Err(ResidentSpaceRecordsError::SearchBudget {
                            resource: "text byte",
                            limit: MAX_DOCUMENT_BYTES,
                        }
                        .into());
                    }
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
                    let text = self.read_text(source, &row, key)?.unwrap_or_default();
                    let terms: HashSet<_> = lexical_terms(&text).into_iter().collect();
                    for (offset, term) in terms.into_iter().enumerate() {
                        if offset % CHECKPOINT_INTERVAL == 0 {
                            checkpoint()?;
                        }
                        postings
                            .insert(term_key(&term), id.to_be_bytes())
                            .map_err(index_error)?;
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
        }

        let txn = index.begin_read().map_err(index_error)?;
        let postings = txn.open_multimap_table(TERMS).map_err(index_error)?;
        let mut matches = HashMap::new();
        let mut posting_offset = 0;
        for term in terms {
            for id in postings.get(term_key(term)).map_err(index_error)? {
                if posting_offset % CHECKPOINT_INTERVAL == 0 {
                    checkpoint()?;
                }
                posting_offset += 1;
                let id = MemoryId::from_be_bytes(id.map_err(index_error)?.value());
                if let Some(work) = counters.as_deref_mut() {
                    work.posting_entries += 1;
                }
                let Some(row) = self.read_memory_from(memories, id)? else {
                    continue;
                };
                let accepted = accepts(&row);
                if let Some(work) = counters.as_deref_mut() {
                    work.predicate_evaluations += 1;
                    work.predicate_rejections += u64::from(!accepted);
                }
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

fn term_key(term: &str) -> [u8; 32] {
    *blake3::hash(term.as_bytes()).as_bytes()
}

fn index_error(error: impl std::fmt::Display) -> ResidentSpaceRecordsError {
    ResidentSpaceRecordsError::SearchIndex(error.to_string())
}
