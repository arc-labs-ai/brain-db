//! Bounded exact search over the authoritative resident snapshot.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_index::{RankedItem, RankedItemId};
use redb::ReadableTableMetadata;

use crate::retrieval::fusion::{fuse_rrf, FusedItem, DEFAULT_K};
use crate::retrieval::router::{PerRetrieverWeights, Retriever};

use super::*;

#[path = "resident_space_postings.rs"]
mod postings;

pub use postings::{LexicalCounters, LexicalTraversal};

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
    pub fn new(
        row: MemoryMetadata,
        text: String,
        ranking: FusedItem,
        edges: Option<MemoryEdgePage>,
    ) -> Self {
        Self {
            row,
            text,
            ranking,
            edges,
        }
    }

    pub fn into_parts(self) -> (MemoryMetadata, String, FusedItem, Option<MemoryEdgePage>) {
        (self.row, self.text, self.ranking, self.edges)
    }
}

#[derive(Default)]
pub struct SpaceSearchTrace {
    lexical: Duration,
    semantic: Duration,
    elapsed: Duration,
    lexical_candidates: Vec<RankedItem>,
    semantic_candidates: Vec<RankedItem>,
    lexical_count: usize,
    semantic_count: usize,
    fused_count: usize,
}

impl SpaceSearchTrace {
    pub fn lexical(&self) -> (Duration, usize, &[RankedItem]) {
        (self.lexical, self.lexical_count, &self.lexical_candidates)
    }

    pub fn semantic(&self) -> (Duration, usize, &[RankedItem]) {
        (
            self.semantic,
            self.semantic_count,
            &self.semantic_candidates,
        )
    }

    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    pub fn fused_count(&self) -> usize {
        self.fused_count
    }
}

impl ResidentSpaceUse {
    pub fn search_memories<K: SubjectDataKeys>(
        &self,
        query: SpaceMemoryQuery<'_>,
        accepts: impl Fn(&MemoryMetadata) -> bool,
        keys: impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    ) -> Result<Vec<ResidentMemoryHit>, ResidentSpaceRecordsError> {
        self.search_memories_with_trace(query, accepts, keys, false)
            .map(|(hits, _)| hits)
    }

    pub fn search_memories_with_trace<K: SubjectDataKeys>(
        &self,
        query: SpaceMemoryQuery<'_>,
        accepts: impl Fn(&MemoryMetadata) -> bool,
        keys: impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        capture_trace: bool,
    ) -> Result<(Vec<ResidentMemoryHit>, Option<SpaceSearchTrace>), ResidentSpaceRecordsError> {
        const MAX_TRACE_CANDIDATES: usize = 64;

        let started = capture_trace.then(Instant::now);
        let mut trace = capture_trace.then(SpaceSearchTrace::default);
        let mut keys = keys;
        let lexical_started = capture_trace.then(Instant::now);
        let terms: HashSet<_> = lexical_terms(query.cue).into_iter().collect();
        if let (Some(trace), Some(start)) = (&mut trace, lexical_started) {
            trace.lexical += start.elapsed();
        }
        if terms.is_empty() && query.vector.is_none() {
            let trace = trace.zip(started).map(|(mut trace, started)| {
                trace.elapsed = started.elapsed();
                trace
            });
            return Ok((Vec::new(), trace));
        }
        let txn = self.records.db.read_txn().map_err(MetadataDbError::from)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        if query.vector.is_some() && table.len()? > MAX_SCAN_ROWS {
            return Err(ResidentSpaceRecordsError::SearchBudget {
                resource: "row",
                limit: MAX_SCAN_ROWS,
            });
        }
        let lexical_started = capture_trace.then(Instant::now);
        let mut lexical = self.lexical_candidates(&txn, &table, &terms, &accepts, &mut keys)?;
        if let (Some(trace), Some(start)) = (&mut trace, lexical_started) {
            trace.lexical += start.elapsed();
        }
        let mut last_key = None;
        let mut semantic = Vec::new();
        if let Some((model, vector)) = query.vector {
            let semantic_started = capture_trace.then(Instant::now);
            for entry in table.iter()? {
                let (id, value) = entry?;
                let id = MemoryId::from_be_bytes(id.value());
                let row = value.value();
                self.check_search_row(id, &row)?;
                if !row.is_active() || row.embedding_model_fp != model || !accepts(&row) {
                    continue;
                }
                let subject = row.subject();
                if last_key
                    .as_ref()
                    .is_none_or(|(previous, _)| *previous != subject)
                {
                    last_key = Some((subject, keys(subject)?));
                }
                let (_, row_keys) = last_key.as_ref().expect("payload key was acquired above");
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
                    }
                }
            }
            if let (Some(trace), Some(start)) = (&mut trace, semantic_started) {
                trace.semantic += start.elapsed();
            }
        }

        order_lane(&mut semantic);
        order_lane(&mut lexical);
        if let Some(trace) = &mut trace {
            trace.lexical_count = lexical.len();
            trace.semantic_count = semantic.len();
            trace.lexical_candidates = lexical.iter().take(MAX_TRACE_CANDIDATES).cloned().collect();
            trace.semantic_candidates = semantic
                .iter()
                .take(MAX_TRACE_CANDIDATES)
                .cloned()
                .collect();
        }
        let ranks = fuse_rrf(
            &[
                (Retriever::Semantic, semantic),
                (Retriever::Lexical, lexical),
            ],
            DEFAULT_K,
            &PerRetrieverWeights::default(),
        );
        let mut results = Vec::with_capacity(query.limit.get().min(ranks.len()));
        if let Some(trace) = &mut trace {
            trace.fused_count = ranks.len();
        }
        let mut edge_allowance = MAX_RETURNED_EDGES;
        let mut text_allowance = MAX_SCAN_TEXT_BYTES;
        for ranking in ranks.into_iter().take(query.limit.get()) {
            let RankedItemId::Memory(id) = ranking.id else {
                unreachable!("space memory search only ranks memory rows");
            };
            let row = self
                .read_memory_from(&table, id)?
                .expect("ranked memory belongs to this snapshot");
            text_allowance = text_allowance.checked_sub(u64::from(row.text_size)).ok_or(
                ResidentSpaceRecordsError::SearchBudget {
                    resource: "response text byte",
                    limit: MAX_SCAN_TEXT_BYTES,
                },
            )?;
            let subject = row.subject();
            if last_key
                .as_ref()
                .is_none_or(|(previous, _)| *previous != subject)
            {
                last_key = Some((subject, keys(subject)?));
            }
            let (_, row_keys) = last_key.as_ref().expect("payload key was acquired above");
            let text = self.read_text(&txn, &row, row_keys)?.unwrap_or_default();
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
            results.push(ResidentMemoryHit::new(row, text, ranking, edges));
        }
        let trace = trace.zip(started).map(|(mut trace, started)| {
            trace.elapsed = started.elapsed();
            trace
        });
        Ok((results, trace))
    }
    pub fn check_search_row(
        &self,
        id: MemoryId,
        row: &MemoryMetadata,
    ) -> Result<(), ResidentSpaceRecordsError> {
        if row.memory_id() != id {
            return Err(ResidentSpaceRecordsError::MemoryKeyMismatch);
        }
        if id.namespace() != self.records.namespace
            || row.namespace() != self.records.namespace
            || row.space_id() != self.identity().space()
        {
            return Err(ResidentSpaceRecordsError::MemoryOwnerMismatch);
        }
        Ok(())
    }
}

pub fn ranked(id: MemoryId, score: f32) -> RankedItem {
    RankedItem {
        id: RankedItemId::Memory(id),
        rank: 0,
        score,
        snippet: None,
    }
}

pub fn order_lane(items: &mut [RankedItem]) {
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
