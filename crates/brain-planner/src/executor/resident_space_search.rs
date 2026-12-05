//! Bounded exact search over the authoritative resident snapshot.

use std::collections::{HashMap, HashSet};

use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_index::{RankedItem, RankedItemId};
use redb::ReadableTableMetadata;

use crate::retrieval::fusion::{fuse_rrf, FusedItem, DEFAULT_K};
use crate::retrieval::router::{PerRetrieverWeights, Retriever};

use super::*;

const MAX_SCAN_ROWS: u64 = 4096;
const MAX_SCAN_TEXT_BYTES: u64 = 8 * 1024 * 1024;
const MAX_RETURNED_EDGES: u64 = 4096;

pub struct SpaceMemoryQuery<'a> {
    cue: &'a str,
    vector: Option<([u8; 16], &'a [f32; VECTOR_DIM])>,
    limit: NonZeroUsize,
    threshold: f32,
    include_edges: bool,
}

impl<'a> SpaceMemoryQuery<'a> {
    pub fn new(
        cue: &'a str,
        vector: Option<([u8; 16], &'a [f32; VECTOR_DIM])>,
        limit: NonZeroUsize,
        threshold: f32,
        include_edges: bool,
    ) -> Self {
        Self {
            cue,
            vector,
            limit,
            threshold,
            include_edges,
        }
    }
}

pub struct ResidentMemoryHit {
    row: MemoryMetadata,
    text: String,
    ranking: FusedItem,
    edges: Option<MemoryEdgePage>,
}

impl ResidentMemoryHit {
    pub fn into_parts(self) -> (MemoryMetadata, String, FusedItem, Option<MemoryEdgePage>) {
        (self.row, self.text, self.ranking, self.edges)
    }
}

impl ResidentSpaceUse {
    pub fn search_memories<K: SubjectDataKeys>(
        &self,
        query: SpaceMemoryQuery<'_>,
        accepts: impl Fn(&MemoryMetadata) -> bool,
        keys: impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    ) -> Result<Vec<ResidentMemoryHit>, ResidentSpaceRecordsError> {
        let mut keys = keys;
        let terms: HashSet<_> = lexical_terms(query.cue).into_iter().collect();
        if terms.is_empty() && query.vector.is_none() {
            return Ok(Vec::new());
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        if table.len()? > MAX_SCAN_ROWS {
            return Err(ResidentSpaceRecordsError::SearchBudget {
                resource: "row",
                limit: MAX_SCAN_ROWS,
            });
        }
        let mut text_bytes = 0;
        let mut last_key = None;
        let mut hits = HashMap::new();
        let mut lexical = Vec::new();
        let mut semantic = Vec::new();
        let scope = RowScope::new(self.records.namespace, self.identity().space());

        for entry in table.iter()? {
            let (id, value) = entry?;
            let row = value.value();
            if row.memory_id_bytes != id.value() {
                return Err(ResidentSpaceRecordsError::MemoryKeyMismatch);
            }
            if row.memory_id().namespace() != self.records.namespace
                || row.namespace_id != scope.namespace_id
                || row.space_id_bytes != scope.space_id_bytes
            {
                return Err(ResidentSpaceRecordsError::MemoryOwnerMismatch);
            }
            if !row.is_active() || !accepts(&row) {
                continue;
            }
            text_bytes += u64::from(row.text_size);
            if text_bytes > MAX_SCAN_TEXT_BYTES {
                return Err(ResidentSpaceRecordsError::SearchBudget {
                    resource: "text byte",
                    limit: MAX_SCAN_TEXT_BYTES,
                });
            }
            let id = row.memory_id();
            let subject = row.subject();
            if last_key
                .as_ref()
                .is_none_or(|(previous, _)| *previous != subject)
            {
                last_key = Some((subject, keys(subject)?));
            }
            let (_, row_keys) = last_key.as_ref().expect("payload key was acquired above");
            let text = self.read_text(&txn, &row, row_keys)?.unwrap_or_default();
            let term_matches: HashSet<_> = lexical_terms(&text)
                .into_iter()
                .filter(|term| terms.contains(term))
                .collect();
            let has_lexical = !term_matches.is_empty();
            if has_lexical {
                lexical.push(ranked(id, term_matches.len() as f32 / terms.len() as f32));
            }
            let mut has_semantic = false;
            if let Some((_, vector)) = query
                .vector
                .filter(|(model, _)| *model == row.embedding_model_fp)
            {
                if let Some(candidate) =
                    brain_metadata::memory_frames::read_generation_memory_frame(
                        self.records.pin.generation(),
                        &txn,
                        self.records.namespace,
                        &row,
                        row_keys,
                    )?
                {
                    let score = crate::vsa::cosine(vector, &candidate);
                    if score.is_finite() && score > 0.0 && score >= query.threshold {
                        semantic.push(ranked(id, score.min(1.0)));
                        has_semantic = true;
                    }
                }
            }
            if has_lexical || has_semantic {
                hits.insert(id, (row, text));
            }
        }

        order_lane(&mut semantic);
        order_lane(&mut lexical);
        let ranks = fuse_rrf(
            &[
                (Retriever::Semantic, semantic),
                (Retriever::Lexical, lexical),
            ],
            DEFAULT_K,
            &PerRetrieverWeights::default(),
        );
        let mut results = Vec::with_capacity(query.limit.get().min(ranks.len()));
        let mut edge_allowance = MAX_RETURNED_EDGES;
        for ranking in ranks.into_iter().take(query.limit.get()) {
            let RankedItemId::Memory(id) = ranking.id else {
                unreachable!("space memory search only ranks memory rows");
            };
            let (row, text) = hits
                .remove(&id)
                .expect("ranked memory belongs to this snapshot");
            let edges = if query.include_edges {
                let edges = list_memory_edges_from(&txn, id, None, edge_allowance.max(1) as usize)?;
                edge_allowance = edge_allowance.checked_sub(edges.total).ok_or(
                    ResidentSpaceRecordsError::SearchBudget {
                        resource: "response edge",
                        limit: MAX_RETURNED_EDGES,
                    },
                )?;
                self.check_edge_owners(&table, &edges)?;
                Some(edges)
            } else {
                None
            };
            results.push(ResidentMemoryHit {
                row,
                text,
                ranking,
                edges,
            });
        }
        Ok(results)
    }
}

fn ranked(id: MemoryId, score: f32) -> RankedItem {
    RankedItem {
        id: RankedItemId::Memory(id),
        rank: 0,
        score,
        snippet: None,
    }
}

fn order_lane(items: &mut [RankedItem]) {
    items.sort_unstable_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| match (left.id, right.id) {
                (RankedItemId::Memory(left), RankedItemId::Memory(right)) => left.cmp(&right),
                _ => unreachable!("space memory search only ranks memory rows"),
            })
    });
    for (index, item) in items.iter_mut().enumerate() {
        item.rank = index as u32 + 1;
    }
}
