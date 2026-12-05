//! Durable lexical candidates under the pinned generation's derived directory.

use redb::{MultimapTableDefinition, ReadableDatabase, ReadableMultimapTable, TableDefinition};

use super::*;

const COVERAGE: TableDefinition<(), [u8; 32]> = TableDefinition::new("coverage");
const TERMS: MultimapTableDefinition<[u8; 32], [u8; 16]> =
    MultimapTableDefinition::new("memory_terms");
const MAX_LEXICAL_CANDIDATES: usize = 65_536;
const MAX_DOCUMENT_BYTES: u64 = 8 * 1024 * 1024;

impl ResidentSpaceUse {
    pub fn lexical_candidates<K: SubjectDataKeys>(
        &self,
        source: &redb::ReadTransaction,
        memories: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        terms: &HashSet<String>,
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    ) -> Result<Vec<RankedItem>, ResidentSpaceRecordsError> {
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
        let epoch = self.postings_epoch(source, memories.len()?)?;
        let covered = {
            let txn = index.begin_read().map_err(index_error)?;
            let result = match txn.open_table(COVERAGE) {
                Ok(coverage) => coverage
                    .get(())
                    .map_err(index_error)?
                    .is_some_and(|stamp| stamp.value() == epoch),
                Err(redb::TableError::TableDoesNotExist(_)) => false,
                Err(error) => return Err(index_error(error)),
            };
            result
        };
        if !covered {
            let write = index.begin_write().map_err(index_error)?;
            write.delete_multimap_table(TERMS).map_err(index_error)?;
            {
                let mut postings = write.open_multimap_table(TERMS).map_err(index_error)?;
                let mut last_key = None;
                for entry in memories.iter()? {
                    let (id, stored) = entry?;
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
                        });
                    }
                    let subject = row.subject();
                    if last_key
                        .as_ref()
                        .is_none_or(|(previous, _)| *previous != subject)
                    {
                        last_key = Some((subject, keys(subject)?));
                    }
                    let (_, key) = last_key.as_ref().expect("key acquired above");
                    let text = self.read_text(source, &row, key)?.unwrap_or_default();
                    let terms: HashSet<_> = lexical_terms(&text).into_iter().collect();
                    for term in terms {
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
            write.commit().map_err(index_error)?;
        }

        let txn = index.begin_read().map_err(index_error)?;
        let postings = txn.open_multimap_table(TERMS).map_err(index_error)?;
        let mut matches = HashMap::new();
        for term in terms {
            for id in postings.get(term_key(term)).map_err(index_error)? {
                let id = MemoryId::from_be_bytes(id.map_err(index_error)?.value());
                let Some(row) = self.read_memory_from(memories, id)? else {
                    continue;
                };
                if accepts(&row) {
                    *matches.entry(id).or_insert(0_u32) += 1;
                    if matches.len() > MAX_LEXICAL_CANDIDATES {
                        return Err(ResidentSpaceRecordsError::SearchBudget {
                            resource: "lexical candidate",
                            limit: MAX_LEXICAL_CANDIDATES as u64,
                        });
                    }
                }
            }
        }
        Ok(matches
            .into_iter()
            .map(|(id, count)| ranked(id, count as f32 / terms.len() as f32))
            .collect())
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
