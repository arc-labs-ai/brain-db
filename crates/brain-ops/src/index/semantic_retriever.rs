//! Production `SemanticRetriever` impl.
//!
//! The trait + value types live in `brain-index::semantic_retriever`
//! (kept free of `brain-metadata` so brain-index stays
//! native-buildable on macOS). The impl ties together:
//!
//! - `brain-embed::Dispatcher` — for the `SemanticQuery::Text` path.
//! - `brain-index::SharedHnsw` — substrate memory HNSW
//!   reader handle.
//! - `brain-index::StatementHnswIndex` — statement HNSW, populated by
//!   the statement-embedding worker. A production shard wires it; it
//!   is `None` only in a fixture built without one.
//! - `brain-index::HypeHnswIndex` and
//!   `brain-index::StatementQuestionHnswIndex` — the two
//!   question-bridge pools, unioned into the memory and statement
//!   lanes respectively when wired.
//! - `brain-planner`'s `NamespaceStores` — for HNSW filter push-down over
//!   `MemoryMetadata` rows. Every row this retriever reads belongs to one
//!   namespace and lives in that namespace's own database, so each read
//!   resolves its store from the namespace the call already carries: a
//!   filter's `namespace_id` or a `MemoryId`'s namespace field.

use redb::ReadableTable;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use brain_core::MemoryId;
use brain_embed::Dispatcher;
use brain_index::hype_hnsw::{HypeHnswIndex, HypeQuestionId};
use brain_index::semantic_retriever::SemanticRetrieval;
use brain_index::statement_hnsw::StatementHnswIndex;
use brain_index::statement_question_hnsw::StatementQuestionHnswIndex;
use brain_index::{
    ensure_embedder_match, project_memory_hits, project_statement_hits, validate_semantic_filters,
    RankedItem, RankedItemId, SemanticError, SemanticFilters, SemanticQuery, SemanticRetriever,
    SemanticRetrieverConfig, SemanticScope, SharedHnsw, SpaceVectorSource, SEMANTIC_EF_SEARCH_MAX,
    VECTOR_DIM,
};
use brain_metadata::registry::{scope_bound, ScopeBound};
use brain_metadata::tables::memory::{
    space_timeline_memory_id, space_timeline_prefix_space, space_timeline_session_id,
    MemoryMetadata, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE, SPACE_TIMELINE_KEY_LEN,
};
use brain_metadata::tables::memory_payload::MemoryPayloadError;
use brain_metadata::tables::statement::OpenStatementRows;
use brain_metadata::tables::vector_pointer::{
    SealedUnder, VectorPointer, MEMORY_VECTOR_POINTERS_TABLE,
};
use brain_metadata::{ArtifactReader, FrameCrypto, RowScope, SubjectDataKeys};
use brain_planner::executor::context::{NamespaceStores, SharedMetadataDb};
use brain_storage::frames::writer::FrameKey;
use futures_lite::future::block_on;
use parking_lot::RwLock;

use super::frame_reader::FrameReader;
use super::similarity::FrameScoreTimer;
use super::space_scan::{Liveness, ScanError, ScanReport};

/// Live ids admitted from the same metadata snapshot as the frame pointers.
struct ExactScanLiveness(HashSet<u128>);

impl Liveness for ExactScanLiveness {
    fn is_live(&self, row_id: u128) -> bool {
        self.0.contains(&row_id)
    }
}

/// Refresh only rows whose segment was absent. A row still pointing to that
/// segment is a storage fault. Score each available row exactly once.
fn rescore_with_pointer_refresh<L: Liveness>(
    reader: &FrameReader<'_>,
    liveness: &L,
    pointers: &[(u128, VectorPointer, FrameKey)],
    query: &[f32; VECTOR_DIM],
    threshold: f32,
    top_k: usize,
    mut refresh: impl FnMut(
        &[(u128, u64)],
    ) -> Result<Vec<(u128, VectorPointer, FrameKey)>, MemoryPayloadError>,
) -> Result<(Vec<(u128, f32)>, ScanReport), ScanError> {
    use brain_metadata::memory_frames::VECTOR_RELOCATION_RETRIES;

    let (mut hits, mut report) = reader.rescore(liveness, pointers, query, threshold, top_k)?;
    if report.absent_segment_rows.is_empty() {
        return Ok((hits, report));
    }
    for attempt in 0..=VECTOR_RELOCATION_RETRIES {
        let absent = std::mem::take(&mut report.absent_segment_rows);
        let fresh = refresh(&absent)?;
        if fresh.is_empty() {
            break;
        }
        let missing: HashMap<_, _> = absent.into_iter().collect();
        for &(id, pointer, _) in &fresh {
            if missing.get(&id) == Some(&pointer.segment) {
                return Err(MemoryPayloadError::AbsentVectorSegment {
                    memory_id: MemoryId::from_raw(id),
                    segment: pointer.segment,
                }
                .into());
            }
        }
        if attempt == VECTOR_RELOCATION_RETRIES {
            return Err(MemoryPayloadError::VectorRelocationLimit {
                memory_id: MemoryId::from_raw(fresh[0].0),
            }
            .into());
        }

        let fresh_live = ExactScanLiveness(fresh.iter().map(|(id, _, _)| *id).collect());
        let (retry_hits, retry) = reader.rescore(&fresh_live, &fresh, query, threshold, top_k)?;
        report.absent_segment_rows = retry.absent_segment_rows;
        report.rows_retried_after_reclamation = report
            .rows_retried_after_reclamation
            .saturating_add(retry.rows_scored);
        report.frames_opened = report.frames_opened.saturating_add(retry.frames_opened);
        report.frames_refused = report.frames_refused.saturating_add(retry.frames_refused);
        report.rows_absent = report.rows_absent.saturating_add(retry.rows_absent);
        report.rows_scored = report.rows_scored.saturating_add(retry.rows_scored);
        report.rows_dropped_dead = report
            .rows_dropped_dead
            .saturating_add(retry.rows_dropped_dead);
        hits.extend(retry_hits);
        hits.sort_by(|a, b| {
            let order = if a.1 == b.1 {
                std::cmp::Ordering::Equal
            } else {
                b.1.total_cmp(&a.1)
            };
            order.then_with(|| a.0.cmp(&b.0))
        });
        hits.truncate(top_k);
        if report.absent_segment_rows.is_empty() {
            break;
        }
    }
    Ok((hits, report))
}

#[cfg(test)]
thread_local! {
    static BEFORE_EXACT_FRAME_SCAN: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    static AFTER_EXACT_POINTER_REFRESH: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

/// Cap on a space's scan cost (live rows plus unreclaimed tombstones) for
/// the exact brute-force lane. At or below this cap a single-space memory
/// query scans that space's stored vectors for exact cosine scores. Above
/// it the shard's shared HNSW graph serves the space.
pub const SPACE_BRUTEFORCE_MAX: u64 = 20_000;

enum SpaceLane {
    Empty,
    Exact,
    Shared,
}

impl SpaceLane {
    fn choose(bound: ScopeBound, space_rows: u64) -> Self {
        match bound {
            ScopeBound::Empty => Self::Empty,
            ScopeBound::AtMost(_) if space_rows <= SPACE_BRUTEFORCE_MAX => Self::Exact,
            ScopeBound::AtMost(_) => Self::Shared,
        }
    }
}

/// Bytes of one HNSW node at the shipped `m` of 16, including the
/// full-precision vector and its edge lists.
pub const SPACE_HNSW_BYTES_PER_NODE: usize = VECTOR_DIM * 4 + 1024;

fn committed_question_revision<'keys>(
    id: MemoryId,
    rtxn: &redb::ReadTransaction,
    memories: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
    keys: Option<&'keys dyn SubjectDataKeys>,
    readers: &mut HashMap<RowScope, Option<ArtifactReader<'keys>>>,
) -> Option<u64> {
    // A question with no readable committed revision is never a candidate.
    let Ok(Some(row)) = memories.get(id.to_be_bytes()) else {
        return None;
    };
    let row = row.value();
    let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    let reader = readers
        .entry(scope)
        .or_insert_with(|| ArtifactReader::open(rtxn, keys, scope).ok());
    reader.as_ref()?.questions_revision(id).ok().flatten()
}

/// Production `SemanticRetriever` impl.
///
/// Cheap to `Clone` — every field is `Arc`-like.
#[derive(Clone)]
pub struct BrainSemanticRetriever {
    embedder: Arc<dyn Dispatcher>,
    memory_index: SharedHnsw,
    statement_index: Option<Arc<RwLock<StatementHnswIndex>>>,
    /// Optional HyPE pool. When wired, a memory-scope search also probes
    /// the hypothetical-question embeddings with the same query vector and
    /// unions the best-per-memory hits into the direct cosine hits —
    /// surfacing memories the user's phrasing matches only via a generated
    /// question. `None` means the shard has no HyPE index (disabled, or no
    /// LLM tier to generate questions).
    hype_index: Option<Arc<RwLock<HypeHnswIndex>>>,
    /// Optional per-statement question-bridge pool. When wired, a
    /// statement-scope search also probes the templated-question embeddings
    /// and unions the best-per-statement hits into the direct statement
    /// cosine hits — the per-statement analogue of `hype_index`. A hit is a
    /// `StatementId`, which the RECALL projector maps back to its evidence
    /// memory. `None` when the bridge capability is off.
    statement_question_index: Option<Arc<RwLock<StatementQuestionHnswIndex>>>,
    /// Resolves a namespace to the database holding its rows. A tenant's
    /// memories, statements and space-registry rows are in that tenant's own
    /// file, never in the shard store, so every read below picks its store
    /// from the namespace the call carries.
    stores: NamespaceStores,
    /// The embedding model the shard's indexes were built with, read
    /// from the arena header at boot. A cue embedded by any other model
    /// scores as noise against these vectors and is refused before any
    /// index is read. `None` on a retriever with no shard behind it —
    /// test fixtures and mocks — which refuses nothing.
    active_model_fp: Option<[u8; 16]>,
}

impl BrainSemanticRetriever {
    #[must_use]
    pub fn new(
        embedder: Arc<dyn Dispatcher>,
        memory_index: SharedHnsw,
        statement_index: Option<Arc<RwLock<StatementHnswIndex>>>,
        stores: NamespaceStores,
    ) -> Self {
        Self {
            embedder,
            memory_index,
            statement_index,
            hype_index: None,
            statement_question_index: None,
            stores,
            active_model_fp: None,
        }
    }

    /// The database holding `namespace`'s rows.
    ///
    /// Resolution is fallible and never falls back: a namespace whose store
    /// cannot be opened yields an error rather than another namespace's
    /// store, so no read can answer out of a tenant it was not scoped to.
    fn store(&self, namespace: u32) -> Result<SharedMetadataDb, SemanticError> {
        self.stores
            .get(brain_core::NamespaceId::from(namespace))
            .map_err(|e| {
                SemanticError::Internal(format!("namespace store {namespace} unopenable: {e}"))
            })
    }

    /// Bind the retriever to the embedding model the shard's indexes
    /// hold. Production shards pass the model their arena holds;
    /// without it the retriever cannot tell a cue from another model
    /// apart and scores it anyway.
    #[must_use]
    pub fn with_active_model_fp(mut self, fp: [u8; 16]) -> Self {
        self.active_model_fp = Some(fp);
        self
    }

    /// Wire the per-statement question-bridge pool. Without this a statement
    /// search uses only direct statement cosine; with it, question-bridge
    /// hits are unioned in (recall-additive). Set by production shards when
    /// the bridge capability is enabled.
    #[must_use]
    pub fn with_statement_question_index(
        mut self,
        index: Arc<RwLock<StatementQuestionHnswIndex>>,
    ) -> Self {
        self.statement_question_index = Some(index);
        self
    }

    /// Wire the HyPE question-vector pool. Without this call a memory
    /// search uses only direct passage cosine; with it, HyPE hits are
    /// unioned in (recall-additive). Production shards set it when HyPE is
    /// enabled; tests and substrate-only deployments leave it unset.
    #[must_use]
    pub fn with_hype_index(mut self, hype_index: Arc<RwLock<HypeHnswIndex>>) -> Self {
        self.hype_index = Some(hype_index);
        self
    }

    fn embed(&self, query: &SemanticQuery) -> Result<Box<[f32; VECTOR_DIM]>, SemanticError> {
        match query {
            SemanticQuery::Vector(v) => Ok(v.clone()),
            // BGE asymmetric retrieval: the retrieval
            // SemanticRetriever's query path applies the retrieval prefix.
            // The cache keys on input text so this doesn't collide with
            // any stored passage embedding for the same surface.
            SemanticQuery::Text(text) => block_on(self.embedder.embed_query(text))
                .map(Box::new)
                .map_err(|e| SemanticError::EmbedderFailure(e.to_string())),
        }
    }

    /// On the shard read path, scan each nonempty named space exactly at or
    /// below the scan cap and use the filtered shard graph above it. The shared
    /// graph also serves namespace-wide reads and calls without space routing.
    fn search_memory(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
        arena: Option<&dyn SpaceVectorSource>,
    ) -> Result<SemanticRetrieval, SemanticError> {
        // The arena marks the shard read path and enables named-space routing.
        let mut lanes = Vec::new();
        let mut shared_spaces = Vec::new();
        if arena.is_some() && !filters.space_ids.is_empty() {
            for &space in &filters.space_ids {
                let (bound, rows) = self.space_scope(filters, space)?;
                let hits = match SpaceLane::choose(bound, rows) {
                    SpaceLane::Empty => continue,
                    SpaceLane::Exact => {
                        self.brute_force_memory(vector, config, &narrow_to_space(filters, space))?
                    }
                    SpaceLane::Shared => None,
                };
                match hits {
                    Some(hits) => lanes.push(hits),
                    None => shared_spaces.push(space),
                }
            }
            if shared_spaces.is_empty() {
                return Ok(merge_space_lanes(lanes, config.top_k));
            }
        } else {
            shared_spaces.clone_from(&filters.space_ids);
        }

        // The shared walk covers the spaces the exact scan did not serve. An empty
        // set here means the request named no space at all (a namespace-wide
        // read), which the walk reads as "any space in the namespace".
        let shared_filters = narrow_to_spaces(filters, shared_spaces);
        let filters = &shared_filters;
        let namespace_id = filters.namespace_id;
        let store = self.store(namespace_id)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let table = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open MEMORIES_TABLE: {e}")))?;

        let space_filter: HashSet<[u8; 16]> =
            filters.space_ids.iter().map(|a| (*a).into()).collect();
        let kind_filter = filters.memory_kind.map(memory_kind_to_u8);
        let created_range = filters.created_at_ms.clone();
        let session_filter = filters.session_ids.clone();
        let include_tombstoned = filters.include_tombstoned;

        let id_passes = |id: MemoryId| -> bool {
            let key = id.raw().to_be_bytes();
            let Some(row_guard) = table.get(&key).ok().flatten() else {
                return false;
            };
            memory_row_passes(
                &row_guard.value(),
                namespace_id,
                &space_filter,
                kind_filter,
                created_range.as_ref(),
                &session_filter,
                include_tombstoned,
            )
        };

        let ef = resolve_probe_ef(
            config.ef_search,
            config.top_k,
            self.memory_index.len(),
            self.memory_index.params().ef_factor,
        );
        let hits = self
            .memory_index
            .search(vector, config.top_k, Some(ef), id_passes);
        let mut direct = project_memory_hits(hits, config.similarity_threshold);

        // HyPE union: probe the question-vector pool with the same query
        // vector, keep only hits that pass the same metadata filters as
        // the direct lane, and merge best-per-memory. Recall-additive — a
        // direct hit is never dropped; a memory found only via HyPE joins
        // the lane. Done while the read txn + table are still open so the
        let matches = self.apply_hype_union(
            &mut direct,
            vector,
            config,
            filters,
            &table,
            (&rtxn, &store),
        );
        drop(rtxn);

        lanes.push(SemanticRetrieval::new(direct, matches));
        Ok(merge_space_lanes(lanes, config.top_k))
    }

    /// Read the live bound and total scan cost from one namespace snapshot.
    fn space_scope(
        &self,
        filters: &SemanticFilters,
        space: brain_core::SpaceId,
    ) -> Result<(ScopeBound, u64), SemanticError> {
        let namespace_id = filters.namespace_id;
        let space_bytes = space.into();
        let store = self.store(namespace_id)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let bound = scope_bound(&rtxn, namespace_id, space_bytes, &filters.session_ids)
            .map_err(|e| SemanticError::Internal(format!("scope_bound: {e}")))?;
        if bound == ScopeBound::Empty {
            return Ok((bound, 0));
        }
        let rows = brain_metadata::space_get(&rtxn, namespace_id, space_bytes)
            .map_err(|e| SemanticError::Internal(format!("space_get: {e}")))?
            .map_or(0, |meta| meta.rows_scanned());
        Ok((bound, rows))
    }

    /// Exact-cosine scan of one space's own vectors.
    ///
    /// Precondition: `filters.space_ids.len() == 1` and the caller has
    /// established the space's row count is at or below
    /// `SPACE_BRUTEFORCE_MAX`. It range-scans that space's timeline and reads
    /// each candidate's row once for liveness and sealing identity. Live rows
    /// with pointers are scored together, authenticating each frame once.
    /// Rows without pointers have no reachable vector and are skipped.
    /// The exact scan always excludes tombstoned rows.
    /// It scores exact cosine, keeps hits clearing the threshold, and applies the
    /// **same HyPE union** the shared path applies — the entire reason this
    /// lane lives in the retriever, so single-space paraphrase recall is
    /// never dropped.
    ///
    /// Rows whose segment is absent get a fresh row and pointer read and are
    /// rescored with up to `VECTOR_RELOCATION_RETRIES` replacement reads.
    /// A fresh pointer naming the same absent segment yields `AbsentVectorSegment`.
    /// A placement still changing after the budget yields `VectorRelocationLimit`.
    /// Either error fails this exact scan with no hits.
    fn brute_force_memory(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
    ) -> Result<Option<SemanticRetrieval>, SemanticError> {
        let namespace_id = filters.namespace_id;
        let space_bytes: [u8; 16] = Into::<[u8; 16]>::into(filters.space_ids[0]);

        let store = self.store(namespace_id)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;

        let timeline_t = rtxn
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open timeline table: {e}")))?;

        let prefix = space_timeline_prefix_space(namespace_id, space_bytes);
        let upper = prefix_successor(&prefix);
        let lower_bound: std::ops::Bound<&[u8]> = std::ops::Bound::Included(&prefix[..]);
        let upper_bound: std::ops::Bound<&[u8]> = match &upper {
            Some(u) => std::ops::Bound::Excluded(u.as_slice()),
            None => std::ops::Bound::Unbounded,
        };

        let range = timeline_t
            .range((lower_bound, upper_bound))
            .map_err(|e| SemanticError::Internal(format!("timeline range: {e}")))?;

        // The row supplies both liveness and the subject sealing identity.
        // Pointers and rows are read in this one metadata snapshot.
        let memories_t = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open MEMORIES_TABLE: {e}")))?;

        let pointers_t = rtxn
            .open_table(MEMORY_VECTOR_POINTERS_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open vector pointers: {e}")))?;
        let scope = brain_metadata::RowScope::from_bytes(namespace_id, space_bytes);
        let mut pointers = Vec::new();
        let mut live = ExactScanLiveness(HashSet::new());

        // Vector costs include pointer lookup, frame grouping, read, open,
        // decode and frame hit selection. Cosine arithmetic is timed inside
        // the shared scorer and excluded from those vector costs.
        let scan_started = std::time::Instant::now();
        let mut flag_nanos: u64 = 0;
        let mut vector_nanos: u64 = 0;
        let mut score_nanos: u64 = 0;
        let mut hits: Vec<(MemoryId, f32)> = Vec::new();
        // Report metadata candidates and frame placements independently.
        let mut candidates: usize = 0;
        let mut resolved: usize = 0;
        let mut rows_refused: usize = 0;
        for entry in range {
            let (k, _v) =
                entry.map_err(|e| SemanticError::Internal(format!("timeline entry: {e}")))?;
            let key = k.value();
            let Ok(key) = <&[u8; SPACE_TIMELINE_KEY_LEN]>::try_from(key) else {
                continue;
            };
            // The timeline key supplies session scope without a row lookup.
            if !filters.session_ids.is_empty()
                && !filters
                    .session_ids
                    .contains(&space_timeline_session_id(key))
            {
                continue;
            }
            let id = MemoryId::from_be_bytes(space_timeline_memory_id(key));

            // The exact scan admits only active memory rows.
            let flag_started = std::time::Instant::now();
            let row = memories_t
                .get(&id.to_be_bytes())
                .map(|guard| guard.map(|guard| guard.value()));
            flag_nanos = flag_nanos.saturating_add(
                u64::try_from(flag_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
            let row = match row {
                Ok(Some(row)) if row.is_active() => row,
                Ok(_) => continue,
                Err(e) => return Err(SemanticError::Internal(format!("memory row read: {e}"))),
            };
            candidates += 1;

            let vector_started = std::time::Instant::now();
            let pointer = match pointers_t.get(&id.to_be_bytes()) {
                Ok(Some(pointer)) => match VectorPointer::from_bytes(pointer.value()) {
                    Ok(pointer) => Some(pointer),
                    Err(error) => {
                        tracing::warn!(?id, %error, "invalid vector pointer; skipping row");
                        continue;
                    }
                },
                Ok(None) => None,
                Err(error) => {
                    tracing::warn!(?id, %error, "unreachable vector pointer; skipping row");
                    continue;
                }
            };
            if row.namespace_id != namespace_id || row.space_id_bytes != space_bytes {
                // A timeline entry cannot admit another space's payload.
                rows_refused += 1;
                resolved += 1;
                vector_nanos = vector_nanos.saturating_add(
                    u64::try_from(vector_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
                continue;
            }
            if let Some(pointer) = pointer {
                if (pointer.sealed_under == SealedUnder::Subject) != row.subject().is_some() {
                    // Erasure can remove the subject before reclaiming its
                    // pointer. Never substitute the space key for that subject.
                    rows_refused += 1;
                    resolved += 1;
                    vector_nanos = vector_nanos.saturating_add(
                        u64::try_from(vector_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                    continue;
                }
                let key = FrameKey {
                    space: scope.space(),
                    subject: row.subject(),
                };
                live.0.insert(id.raw());
                pointers.push((id.raw(), pointer, key));
                vector_nanos = vector_nanos.saturating_add(
                    u64::try_from(vector_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
                continue;
            }

            vector_nanos = vector_nanos.saturating_add(
                u64::try_from(vector_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        let mut frame_report = ScanReport::default();
        if !pointers.is_empty() {
            let vector_started = std::time::Instant::now();
            if let Some(keys) = store.subject_keys() {
                let paths = self
                    .stores
                    .namespace_paths(namespace_id.into())
                    .map_err(|e| SemanticError::Internal(format!("frame namespace paths: {e}")))?
                    .space(scope.space());
                let reader =
                    FrameReader::new(&paths, FrameCrypto::new(scope, keys), "memory_embedding");
                let timer = FrameScoreTimer::start();
                #[cfg(test)]
                BEFORE_EXACT_FRAME_SCAN.with(|hook| {
                    if let Some(hook) = hook.borrow_mut().take() {
                        hook();
                    }
                });
                let (frame_hits, report) = rescore_with_pointer_refresh(
                    &reader,
                    &live,
                    &pointers,
                    vector,
                    config.similarity_threshold,
                    config.top_k,
                    |absent| {
                        let fresh = store
                            .read_txn()
                            .map_err(|e| MemoryPayloadError::Storage(e.to_string()))?;
                        let memories = fresh
                            .open_table(MEMORIES_TABLE)
                            .map_err(|e| MemoryPayloadError::Storage(e.to_string()))?;
                        let mut refreshed = Vec::with_capacity(absent.len());
                        for &(raw, _) in absent {
                            let id = MemoryId::from_raw(raw);
                            let Some(row) = memories
                                .get(id.to_be_bytes())
                                .map_err(|e| MemoryPayloadError::Storage(e.to_string()))?
                            else {
                                continue;
                            };
                            let row = row.value();
                            if !row.is_active()
                                || row.namespace_id != namespace_id
                                || row.space_id_bytes != space_bytes
                            {
                                continue;
                            }
                            let Some(pointer) =
                                brain_metadata::memory_vector_pointer_get(&fresh, id)
                                    .map_err(|e| MemoryPayloadError::Storage(e.to_string()))?
                            else {
                                continue;
                            };
                            if (pointer.sealed_under == SealedUnder::Subject)
                                != row.subject().is_some()
                            {
                                continue;
                            }
                            refreshed.push((
                                raw,
                                pointer,
                                FrameKey {
                                    space: scope.space(),
                                    subject: row.subject(),
                                },
                            ));
                        }
                        #[cfg(test)]
                        AFTER_EXACT_POINTER_REFRESH.with(|hook| {
                            let callback = hook.borrow_mut().take();
                            if let Some(callback) = callback {
                                callback();
                            }
                        });
                        Ok(refreshed)
                    },
                )
                .map_err(|e| SemanticError::Internal(format!("single-space frame scan: {e}")))?;
                let frame_score_nanos = timer.nanos();
                drop(timer);
                score_nanos = score_nanos.saturating_add(frame_score_nanos);
                vector_nanos = vector_nanos.saturating_add(
                    u64::try_from(vector_started.elapsed().as_nanos())
                        .unwrap_or(u64::MAX)
                        .saturating_sub(frame_score_nanos),
                );
                hits.extend(
                    frame_hits
                        .into_iter()
                        .map(|(id, score)| (MemoryId::from_raw(id), score)),
                );
                frame_report = report;
            } else {
                // No key source refuses every requested frame, just as an
                // absent payload key refuses a sealed value. No graph fallback.
                frame_report.frames_refused = pointers
                    .iter()
                    .map(|(_, pointer, _)| (pointer.segment, pointer.frame_offset))
                    .collect::<HashSet<_>>()
                    .len() as u64;
                vector_nanos = vector_nanos.saturating_add(
                    u64::try_from(vector_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
            // A key refusal is covered: erasure must not send the query to
            // a shared graph that still holds the refused vectors.
            resolved += pointers.len();
            if frame_report.frames_refused > 0 {
                tracing::warn!(
                    target: "brain_ops::semantic_retriever",
                    namespace_id,
                    frames_refused = frame_report.frames_refused,
                    "single-space scan: frames did not open; their candidates dropped",
                );
            }
        }
        let scan_micros = scan_started.elapsed().as_micros();

        // Exact top-k: sort descending, break ties deterministically on id.
        hits.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.raw().cmp(&b.0.raw()))
        });
        hits.truncate(config.top_k);
        let mut direct = project_memory_hits(hits, config.similarity_threshold);

        let hype_started = std::time::Instant::now();
        let matches = self.apply_hype_union(
            &mut direct,
            vector,
            config,
            filters,
            &memories_t,
            (&rtxn, &store),
        );
        let hype_micros = hype_started.elapsed().as_micros();

        tracing::debug!(
            target: "brain_ops::semantic_retriever",
            namespace_id,
            candidates,
            resolved,
            rows_refused,
            rows_retried_after_reclamation = frame_report.rows_retried_after_reclamation,
            frames_opened = frame_report.frames_opened,
            frames_refused = frame_report.frames_refused,
            scan_micros,
            liveness_micros = flag_nanos / 1_000,
            vector_micros = vector_nanos / 1_000,
            score_micros = score_nanos / 1_000,
            hype_micros,
            "single-space scan stage costs",
        );
        drop(rtxn);

        Ok(Some(SemanticRetrieval::new(direct, matches)))
    }

    /// Union HyPE question-vector hits into a memory lane's direct hits.
    /// Probes the hypothetical-question pool with the same query vector,
    /// keeps only hits clearing the threshold and passing the same metadata
    /// filters the direct lane applied, and merges best-per-memory.
    /// Recall-additive: a direct hit is never dropped and never demoted.
    fn apply_hype_union(
        &self,
        direct: &mut Vec<RankedItem>,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
        memories: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        (rtxn, store): (&redb::ReadTransaction, &SharedMetadataDb),
    ) -> HashMap<MemoryId, HypeQuestionId> {
        let Some(hype) = self.hype_index.as_ref() else {
            return HashMap::new();
        };
        let measure = tracing::enabled!(
            target: "brain_ops::semantic_retriever",
            tracing::Level::DEBUG
        );
        // The probe includes the index read lock, one question-graph walk,
        // question-to-memory reduction, sorting, and the memory top-k cut.
        // The index returns distinct memories; raw question counts stay
        // inside the index and are not represented by this count.
        let probe_started = measure.then(std::time::Instant::now);
        // Thread the planner-escalated ef into the companion probe too —
        // otherwise it silently falls back to the index default (64) and
        // cannot widen its beam on large/low-selectivity shards the way the
        // sibling memory probe does.
        let mut readers = HashMap::new();
        let raw = hype
            .read()
            .search_with_ef(vector, config.top_k, Some(config.ef_search), |id| {
                committed_question_revision(id, rtxn, memories, store.subject_keys(), &mut readers)
            })
            .unwrap_or_default();
        let probe_nanos = probe_started
            .map(|started| u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let probe_memories = raw.len();
        let namespace_id = filters.namespace_id;
        let filter_started = measure.then(std::time::Instant::now);
        let space_filter: HashSet<[u8; 16]> =
            filters.space_ids.iter().map(|a| (*a).into()).collect();
        let kind_filter = filters.memory_kind.map(memory_kind_to_u8);
        let created_range = filters.created_at_ms.clone();
        let session_filter = filters.session_ids.clone();
        let filter_setup_nanos = filter_started
            .map(|started| u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        // Each returned memory is checked against its row's liveness and
        // the caller's metadata scope after clearing the score threshold.
        let mut resolve_nanos: u64 = 0;
        let filtered: Vec<_> = raw
            .into_iter()
            .filter(|(question, score)| {
                let id = question.memory_id();
                let resolve_started = measure.then(std::time::Instant::now);
                let passes = *score >= config.similarity_threshold
                    && memories
                        .get(&id.raw().to_be_bytes())
                        .ok()
                        .flatten()
                        .map(|g| {
                            memory_row_passes(
                                &g.value(),
                                namespace_id,
                                &space_filter,
                                kind_filter,
                                created_range.as_ref(),
                                &session_filter,
                                filters.include_tombstoned,
                            )
                        })
                        .unwrap_or(false);
                if let Some(started) = resolve_started {
                    resolve_nanos = resolve_nanos.saturating_add(
                        u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
                passes
            })
            .collect();
        // Merge time includes best-per-memory reduction, direct score
        // lifting, ordering bridge-only memories, and the final top-k cut.
        let merge_started = measure.then(std::time::Instant::now);
        let (contribution, matches) = merge_memory_hits(direct, filtered, config.top_k);
        if let (Some(probe_nanos), Some(filter_setup_nanos), Some(started)) =
            (probe_nanos, filter_setup_nanos, merge_started)
        {
            let merge_nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            tracing::debug!(
                target: "brain_ops::semantic_retriever",
                namespace_id,
                probe_memories = u64::try_from(probe_memories).unwrap_or(u64::MAX),
                distinct_memories = u64::try_from(contribution.distinct_memories)
                    .unwrap_or(u64::MAX),
                new_memories = u64::try_from(contribution.new_memories).unwrap_or(u64::MAX),
                added_memories = u64::try_from(contribution.added_memories).unwrap_or(u64::MAX),
                probe_micros = probe_nanos / 1_000,
                filter_setup_micros = filter_setup_nanos / 1_000,
                resolve_micros = resolve_nanos / 1_000,
                merge_micros = merge_nanos / 1_000,
                "hype union stage costs",
            );
        }
        matches
    }

    fn search_statement(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
    ) -> Result<Vec<RankedItem>, SemanticError> {
        let Some(handle) = self.statement_index.as_ref() else {
            // An absent statement index contributes no results.
            return Ok(Vec::new());
        };
        // Tenant wall, as the memory lane applies it: the statement HNSW is
        // shared by every tenant on the shard and has no filtered search, so
        // over-fetch and keep only live rows in the caller's namespace (and
        // space, when one is set). Without this a foreign tenant's statements
        // fill top-k; they were dropped later, but only after crowding out
        // the caller's own candidates.
        let fetch = config
            .top_k
            .saturating_mul(4)
            .clamp(config.top_k, SEMANTIC_EF_SEARCH_MAX);
        let ef = config.ef_search.max(fetch).min(SEMANTIC_EF_SEARCH_MAX);
        let store = self.store(filters.namespace_id)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let table = rtxn
            .open_statement_rows()
            .map_err(|e| SemanticError::Internal(format!("open STATEMENTS_TABLE: {e}")))?;
        let space_filter: HashSet<[u8; 16]> =
            filters.space_ids.iter().map(|a| (*a).into()).collect();
        let session_filter = filters.session_ids.clone();
        let passes = |id: brain_core::StatementId| -> bool {
            let Some(row) = table.get(&id.to_bytes()).ok().flatten() else {
                return false;
            };
            let row = row.value();
            row.namespace_id == filters.namespace_id
                && (filters.include_tombstoned || row.tombstoned == 0)
                && (space_filter.is_empty() || space_filter.contains(&row.space_id_bytes))
                // Session scope, as the memory lane applies it: an empty
                // filter admits every session, otherwise the statement must
                // carry one of the sessions named. Session `0` is the
                // selectable "carries no session" value, admitted only when a
                // filter names it.
                && (session_filter.is_empty() || session_filter.contains(&row.session_id))
        };

        let guard = handle.read();
        let hits: Vec<(brain_core::StatementId, f32)> = guard
            .search_with_ef(vector, fetch, Some(ef))
            .map_err(|e| SemanticError::Internal(format!("statement search: {e}")))?
            .into_iter()
            .filter(|(id, _)| passes(*id))
            .take(config.top_k)
            .collect();
        let mut direct = project_statement_hits(hits, config.similarity_threshold);

        // Question-bridge union: probe the templated-question pool with the
        // same query vector, keep hits clearing the threshold, and union
        // best-per-statement. A bridge-only statement (no direct cosine hit)
        // joins the lane — that is the phrasing-gap recall the bridge exists
        // for. Each hit's `StatementId` is mapped back to its evidence memory
        // by the RECALL projector.
        if let Some(bridge) = self.statement_question_index.as_ref() {
            // Thread the planner-escalated ef into the question-bridge probe
            // too, matching the primary statement probe above (which already
            // passes config.ef_search); the default-64 fallback would leave
            // the bridge unable to widen its beam. Clamped to ef_search_max
            // (500) = the planner cap, so it never errors.
            let raw = bridge
                .read()
                .search_with_ef(vector, fetch, Some(ef))
                .unwrap_or_default();
            // Retrieval boosting only needs "which statement is relevant", not
            // which slot — the slot is consumed by the separate slot-projection
            // grounded path (`statement_slot_hits_for_query`), not this
            // recall-additive statement union. Drop the slot here.
            let raw: Vec<(brain_core::StatementId, f32)> = raw
                .into_iter()
                .filter(|(id, _slot, _)| passes(*id))
                .map(|(id, _slot, score)| (id, score))
                .collect();
            merge_statement_hits(&mut direct, raw, config.similarity_threshold, config.top_k);
        }
        Ok(direct)
    }
}

impl SemanticRetriever for BrainSemanticRetriever {
    fn retrieve(
        &self,
        query: &SemanticQuery,
        scope: SemanticScope,
        config: &SemanticRetrieverConfig,
        arena: Option<&dyn SpaceVectorSource>,
    ) -> Result<SemanticRetrieval, SemanticError> {
        validate_semantic_filters(&config.filters.0, scope)?;
        // The cue must come from the model that produced the indexed
        // vectors. Checked before the embed and before any index read,
        // so a cross-model query contributes no scores to fusion at all.
        if let Some(active) = self.active_model_fp {
            ensure_embedder_match(self.embedder.fingerprint(), active)?;
        }
        if config.ef_search > SEMANTIC_EF_SEARCH_MAX {
            return Err(SemanticError::QueryParseFailed(format!(
                "ef_search {} exceeds cap {SEMANTIC_EF_SEARCH_MAX}",
                config.ef_search
            )));
        }
        let t_embed = std::time::Instant::now();
        let vector = self.embed(query)?;
        let embed_us = t_embed.elapsed().as_micros();

        let t_search = std::time::Instant::now();
        let result = match scope {
            // Brute-force is Memory-only: `Both` (typed-graph QUERY /
            // entity-anchored) keeps the shared-HNSW path, so it passes
            // `None` for the arena.
            SemanticScope::Memory => self.search_memory(&vector, config, &config.filters.0, arena),
            SemanticScope::Statement => self
                .search_statement(&vector, config, &config.filters.0)
                .map(|items| SemanticRetrieval::new(items, HashMap::new())),
            SemanticScope::Both => {
                let memory = self.search_memory(&vector, config, &config.filters.0, None)?;
                let statement = self.search_statement(&vector, config, &config.filters.0)?;
                Ok(memory.map_items(|items| merge_and_rerank(items, statement, config)))
            }
        };
        let search_us = t_search.elapsed().as_micros();

        // Surface the embed/search split. The 50→1000 ms budget bump
        // hides the embed cost from the WARN; this debug line lets an
        // operator confirm whether a slow recall is embedder-bound,
        // index-bound, or filter-bound.
        tracing::debug!(
            target: "brain_ops::semantic_retriever",
            ?scope,
            embed_us = embed_us as u64,
            search_us = search_us as u64,
            "semantic retrieve timing",
        );
        result
    }

    fn index_model_fingerprint(&self) -> Option<[u8; 16]> {
        self.active_model_fp
    }

    fn vector_for(
        &self,
        id: brain_core::MemoryId,
    ) -> Result<Option<[f32; VECTOR_DIM]>, SemanticError> {
        let store = self.store(id.namespace().raw())?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        brain_metadata::memory_frames::read_memory_frame(&store, &rtxn, id)
            .map_err(|_| SemanticError::PayloadUnreadable)
    }

    fn hype_scores_for_query(&self, query: &[f32; VECTOR_DIM], k: usize) -> Vec<(MemoryId, f32)> {
        // One HNSW probe of the hypothetical-question pool, collapsed to the
        // best cosine per memory. `None` (no HyPE index wired: disabled, or no
        // LLM tier) yields no answer-lead signal — the read path then keeps its
        // existing order untouched.
        let Some(hype) = self.hype_index.as_ref() else {
            return Vec::new();
        };
        // The score-only probe serves already-admitted candidates and has no caller snapshot.
        let stores: HashMap<_, _> = self.stores.sweep_namespaces().into_iter().collect();
        let mut snapshots = HashMap::new();
        let mut readers = HashMap::new();
        hype.read()
            .search(query, k, |id| {
                let namespace = id.namespace();
                let store = stores.get(&namespace)?;
                let snapshot = snapshots.entry(namespace).or_insert_with(|| {
                    let Ok(rtxn) = store.read_txn() else {
                        return None;
                    };
                    let Ok(memories) = rtxn.open_table(MEMORIES_TABLE) else {
                        return None;
                    };
                    Some((rtxn, memories))
                });
                let (rtxn, memories) = snapshot.as_ref()?;
                committed_question_revision(id, rtxn, memories, store.subject_keys(), &mut readers)
            })
            .unwrap_or_default()
            .into_iter()
            .map(|(question, score)| (question.memory_id(), score))
            .collect()
    }

    fn statement_slot_hits_for_query(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
    ) -> Vec<(brain_core::StatementId, brain_core::Slot, f32)> {
        // One probe of the per-statement question-bridge pool, collapsed to the
        // best cosine per (statement, slot). `None` (no bridge index wired)
        // yields no slot-projection signal, so the grounded read keeps its
        // existing predicate-embedding path.
        let Some(bridge) = self.statement_question_index.as_ref() else {
            return Vec::new();
        };
        bridge.read().search(query, k).unwrap_or_default()
    }
}

/// Whether a memory row clears the active semantic filters. Shared by the
/// direct HNSW visit closure and the HyPE-hit post-filter so both lanes
/// apply identical namespace / space / kind / created-range / context scoping.
fn memory_row_passes(
    row: &MemoryMetadata,
    namespace_id: u32,
    space_filter: &HashSet<[u8; 16]>,
    kind_filter: Option<u8>,
    created_range: Option<&std::ops::RangeInclusive<u64>>,
    session_filter: &[u64],
    include_tombstoned: bool,
) -> bool {
    // Tenant wall: unconditional. A row from a different namespace never
    // surfaces in the vector lane, regardless of any other filter.
    if row.namespace_id != namespace_id {
        return false;
    }
    // Tombstone gate: a soft-forgotten row's HNSW node lingers until the
    // next rebuild, so exclude it here (unless explicitly requested) to keep
    // the semantic lane consistent with the graph/lexical lanes and to stop
    // tombstoned candidates from crowding live matches out of the ef window.
    if !include_tombstoned && !row.is_active() {
        return false;
    }
    if !space_filter.is_empty() && !space_filter.contains(&row.space_id_bytes) {
        return false;
    }
    if let Some(kind) = kind_filter {
        if row.kind != kind {
            return false;
        }
    }
    if let Some(range) = created_range {
        let ms = row.ingested_at / 1_000_000;
        if !range.contains(&ms) {
            return false;
        }
    }
    // The session filter is the last predicate: an empty filter admits every
    // session, otherwise the row must belong to one of the sessions named.
    session_filter.is_empty() || session_filter.contains(&row.session_id)
}

/// Union HyPE hits into the direct cosine hits: recall-additive, and
/// non-displacing. A memory found only through the
/// hypothetical-question pool is appended behind every direct hit, in
/// HyPE-score order, and is never promoted above one; a memory both
/// lanes surfaced keeps its direct position and takes the stronger of
/// the two scores, so downstream fusion sees the better signal.
/// `direct` arrives sorted descending by cosine and that order survives
/// in the head. The result is truncated to `top_k`.
/// The same filter narrowed to one space.
fn narrow_to_space(filters: &SemanticFilters, space: brain_core::SpaceId) -> SemanticFilters {
    SemanticFilters {
        space_ids: vec![space],
        ..filters.clone()
    }
}

/// The same filter narrowed to a set of spaces. An empty set is the
/// namespace-wide scope the lanes read as "any space".
fn narrow_to_spaces(
    filters: &SemanticFilters,
    spaces: Vec<brain_core::SpaceId>,
) -> SemanticFilters {
    SemanticFilters {
        space_ids: spaces,
        ..filters.clone()
    }
}

/// Order the lane's two corpora into the one ranked list fusion consumes.
///
/// Each corpus arrives ranked among itself, and the two are interleaved
/// one for one with the memory taking the earlier slot. The merged list is
/// never ordered by score across the two corpora: a statement cosine and a
/// memory cosine are not comparable, because a statement is a single
/// clause and a memory a whole passage, so the same cue scores
/// systematically higher against the shorter text. Interleaving bounds
/// what a statement hit can cost a memory at one rank position, so the
/// best-matching memory reaches fusion at rank 1 or 2 whatever the
/// statement corpus scored.
///
/// `top_k` therefore takes about half its slots from each corpus, and a
/// memory is never crowded out of the pool by the statement corpus being
/// the larger of the two.
fn merge_and_rerank(
    memory: Vec<RankedItem>,
    statement: Vec<RankedItem>,
    config: &SemanticRetrieverConfig,
) -> Vec<RankedItem> {
    let mut combined: Vec<RankedItem> = Vec::with_capacity(memory.len() + statement.len());
    let mut memory = memory.into_iter();
    let mut statement = statement.into_iter();
    loop {
        let (m, s) = (memory.next(), statement.next());
        if m.is_none() && s.is_none() {
            break;
        }
        combined.extend(m);
        combined.extend(s);
    }
    combined.truncate(config.top_k);
    for (i, item) in combined.iter_mut().enumerate() {
        item.rank = (i as u32) + 1;
    }
    combined
}

/// Merge the hits several per-space lanes produced into one ranked list.
///
/// Each lane reserves `top_k / lanes.len()` answer slots for its best-scoring
/// distinct hits. A lane with fewer such hits contributes all of them.
/// Unfilled reservations and the division remainder go to the best scores
/// across all lanes. When the budget covers every lane, neither the caller's
/// own space nor the knowledge space can shut the other's distinct hits out.
/// With more lanes than slots, the reservation is zero and score decides the
/// entire answer.
///
/// An id seen twice keeps its best score and belongs to its first-seen lane
/// for reservations. The answer is ordered by descending score, with equal
/// scores keeping first-seen lane and hit order. Ranks are renumbered from 1
/// for rank fusion. Nothing depends on hash iteration order.
///
/// A single lane keeps its order, ranks, and payloads, truncated to `top_k`.
/// Its order carries the direct / question-bridge structure
/// [`merge_memory_hits`] built.
fn merge_space_lanes(mut lanes: Vec<SemanticRetrieval>, top_k: usize) -> SemanticRetrieval {
    if lanes.len() <= 1 {
        let only = lanes.pop().unwrap_or_default();
        if only.items().len() <= top_k {
            return only;
        }
        return only.map_items(|mut items| {
            items.truncate(top_k);
            items
        });
    }
    let lane_count = lanes.len();
    let lane_floor = top_k / lane_count;
    // Equal scores retain first-seen lane and hit order.
    let mut seen: HashMap<RankedItemId, usize> = HashMap::new();
    // Each distinct hit belongs to the first lane that produced it.
    let mut merged: Vec<(usize, RankedItem, Option<HypeQuestionId>)> = Vec::new();
    for (lane, hits) in lanes.into_iter().enumerate() {
        let (items, matches) = hits.into_parts();
        for mut item in items {
            let question = match item.id {
                RankedItemId::Memory(id) => matches.get(&id).copied(),
                _ => None,
            };
            match seen.get(&item.id) {
                Some(&at) => {
                    if item.score > merged[at].1.score {
                        merged[at].1.score = item.score;
                        merged[at].2 = question;
                    }
                }
                None => {
                    seen.insert(item.id, merged.len());
                    item.snippet = None;
                    merged.push((lane, item, question));
                }
            }
        }
    }
    merged.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    let mut lane_counts = vec![0; lane_count];
    let mut reserved = vec![false; merged.len()];
    let mut remaining = top_k;
    // Each lane reserves its best scores before the shared budget is spent.
    for (at, (lane, _, _)) in merged.iter().enumerate() {
        if lane_counts[*lane] < lane_floor {
            reserved[at] = true;
            lane_counts[*lane] += 1;
            remaining -= 1;
        }
    }
    let mut items = Vec::new();
    let mut matches = HashMap::new();
    for (at, (_, mut item, question)) in merged.into_iter().enumerate() {
        if !reserved[at] {
            if remaining == 0 {
                continue;
            }
            remaining -= 1;
        }
        if let Some(question) = question {
            matches.insert(question.memory_id(), question);
        }
        item.rank = u32::try_from(items.len() + 1).unwrap_or(u32::MAX);
        items.push(item);
    }
    SemanticRetrieval::new(items, matches)
}

#[derive(Debug, Default, PartialEq, Eq)]
struct HypeUnionContribution {
    /// Distinct memories surviving the HyPE score and metadata gates.
    distinct_memories: usize,
    /// Surviving HyPE memories absent from the direct head before its cut.
    new_memories: usize,
    /// HyPE-only memories retained by the final top-k cut.
    added_memories: usize,
}

fn merge_memory_hits(
    direct: &mut Vec<RankedItem>,
    hype: Vec<(HypeQuestionId, f32)>,
    top_k: usize,
) -> (HypeUnionContribution, HashMap<MemoryId, HypeQuestionId>) {
    if hype.is_empty() {
        direct.truncate(top_k);
        return (HypeUnionContribution::default(), HashMap::new());
    }
    // Best HyPE score per memory.
    let mut hype_by_id: HashMap<MemoryId, (HypeQuestionId, f32)> =
        HashMap::with_capacity(hype.len());
    for (question, score) in hype {
        hype_by_id
            .entry(question.memory_id())
            .and_modify(|cur| {
                if score > cur.1 {
                    *cur = (question, score);
                }
            })
            .or_insert((question, score));
    }
    let distinct_memories = hype_by_id.len();
    let mut matches = HashMap::with_capacity(top_k.min(distinct_memories));
    // A question contributes to a direct hit only when it lifts the score.
    for (index, item) in direct.iter_mut().enumerate() {
        if let RankedItemId::Memory(id) = item.id {
            if let Some((question, score)) = hype_by_id.remove(&id) {
                if score > item.score {
                    item.score = score;
                    if index < top_k {
                        matches.insert(id, question);
                    }
                }
            }
        }
    }
    direct.truncate(top_k);
    let new_memories = hype_by_id.len();
    let added_memories = new_memories.min(top_k.saturating_sub(direct.len()));
    let mut hype_only: Vec<_> = hype_by_id.into_values().collect();
    hype_only.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.memory_id().raw().cmp(&b.0.memory_id().raw()))
    });
    for (question, score) in hype_only.into_iter().take(added_memories) {
        let id = question.memory_id();
        matches.insert(id, question);
        direct.push(RankedItem {
            id: RankedItemId::Memory(id),
            rank: 0,
            score,
            snippet: None,
        });
    }
    // Dense 1-based ranks in the new direct-first order.
    for (i, item) in direct.iter_mut().enumerate() {
        item.rank = (i as u32) + 1;
    }
    (
        HypeUnionContribution {
            distinct_memories,
            new_memories,
            added_memories,
        },
        matches,
    )
}

/// Deploy-time gate for occupancy-scaled `ef_search`
/// (`[retrieval] ef_occupancy_scaling`). Default OFF — the planner's
/// configured ef is used verbatim. Sourced from the parsed config.
fn ef_occupancy_enabled() -> bool {
    brain_core::RetrievalTuning::active().ef_occupancy_scaling
}

/// Resolve the per-query `ef` for the memory probe.
///
/// Two inputs, answering different questions:
///
/// - `ef_factor` — *how many results are being asked for.* The floor is
///   `max(configured_ef, top_k * ef_factor)`. HNSW recall depends on the beam
///   being wider than the result set, and at the shipped defaults
///   `configured_ef` and `top_k` are both 64, so without this the beam equals
///   `k` exactly. Comes from the operator's `[hnsw] ef_factor`, read off the
///   index rather than re-declared here.
/// - occupancy scaling — *how large the haystack is.* Off by default
///   (`RetrievalTuning::ef_occupancy_scaling`). When on, ef rises toward live
///   occupancy so a small index is searched exhaustively (exact recall at tiny
///   N, no phantom neighbours), never below `top_k`, and capped at
///   `SEMANTIC_EF_SEARCH_MAX` so a huge index pays a bounded cost.
///
/// This function owns the whole decision. `HnswIndex::resolve_ef` applies
/// `ef_factor` only when `ef` is `None`, and this caller always passes
/// `Some(..)`, so the operator's `ef_factor` reaches the probe only here.
///
/// `ef_factor` defaults to 1, making the floor `max(configured_ef, top_k)`.
fn resolve_probe_ef(
    configured_ef: usize,
    top_k: usize,
    occupancy: usize,
    ef_factor: usize,
) -> usize {
    let floor = configured_ef.max(top_k.saturating_mul(ef_factor));
    if !ef_occupancy_enabled() {
        return floor.min(SEMANTIC_EF_SEARCH_MAX);
    }
    occupancy
        .min(SEMANTIC_EF_SEARCH_MAX)
        .max(floor)
        .max(top_k)
        .min(SEMANTIC_EF_SEARCH_MAX)
}

/// Union question-bridge statement hits into the direct statement-cosine
/// hits, recall-additively and non-displacingly — the statement analogue of
/// [`merge_memory_hits`]. Direct hits keep their head positions (so a
/// statement found by direct cosine is never demoted by a bridge-only hit);
/// statements found only via the question bridge are appended after, in
/// bridge-score order. A collision lifts the direct hit's score to the
/// stronger of the two. Filters bridge hits below `threshold`.
fn merge_statement_hits(
    direct: &mut Vec<RankedItem>,
    bridge: Vec<(brain_core::StatementId, f32)>,
    threshold: f32,
    top_k: usize,
) {
    use brain_core::StatementId;
    let mut bridge_by_id: HashMap<StatementId, f32> = HashMap::new();
    for (id, score) in bridge {
        if score < threshold {
            continue;
        }
        bridge_by_id
            .entry(id)
            .and_modify(|cur| {
                if score > *cur {
                    *cur = score;
                }
            })
            .or_insert(score);
    }
    if bridge_by_id.is_empty() {
        direct.truncate(top_k);
        return;
    }
    let mut direct_ids: HashSet<StatementId> = HashSet::new();
    for item in direct.iter_mut() {
        if let RankedItemId::Statement(s) = item.id {
            direct_ids.insert(s);
            if let Some(bs) = bridge_by_id.get(&s) {
                if *bs > item.score {
                    item.score = *bs;
                }
            }
        }
    }
    let mut bridge_only: Vec<(StatementId, f32)> = bridge_by_id
        .into_iter()
        .filter(|(id, _)| !direct_ids.contains(id))
        .collect();
    bridge_only.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.to_bytes().cmp(&b.0.to_bytes()))
    });
    for (id, score) in bridge_only {
        direct.push(RankedItem {
            id: RankedItemId::Statement(id),
            rank: 0,
            score,
            snippet: None,
        });
    }
    direct.truncate(top_k);
    for (i, item) in direct.iter_mut().enumerate() {
        item.rank = (i as u32) + 1;
    }
}

/// Lexicographic successor of `prefix`: the smallest byte string strictly
/// greater than every string starting with `prefix`. `None` when `prefix`
/// is all `0xFF` (unbounded above). Bounds the space-prefix timeline scan
/// without a trailing sentinel.
fn prefix_successor(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut out = prefix.to_vec();
    while let Some(last) = out.last_mut() {
        if *last != 0xFF {
            *last += 1;
            return Some(out);
        }
        out.pop();
    }
    None
}

fn memory_kind_to_u8(kind: brain_core::MemoryKind) -> u8 {
    // The same byte per kind as brain-metadata's memory table.
    match kind {
        brain_core::MemoryKind::Episodic => 0,
        brain_core::MemoryKind::Semantic => 1,
        brain_core::MemoryKind::Consolidated => 2,
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod hype_union_stage_cost_tests {
    use super::{HypeQuestionId, HypeUnionContribution, MemoryId, RankedItem, RankedItemId};

    fn merge_memory_hits(
        direct: &mut Vec<RankedItem>,
        hits: Vec<(MemoryId, f32)>,
        top_k: usize,
    ) -> HypeUnionContribution {
        let hits = hits
            .into_iter()
            .map(|(id, score)| (HypeQuestionId::new(id, 1, 0), score))
            .collect();
        super::merge_memory_hits(direct, hits, top_k).0
    }

    #[must_use]
    fn direct_memory(id: MemoryId, score: f32) -> RankedItem {
        RankedItem {
            id: RankedItemId::Memory(id),
            rank: 1,
            score,
            snippet: None,
        }
    }

    #[test]
    fn counts_distinct_novel_and_retained_memories_after_reduction() {
        let shared = MemoryId::from_raw(1);
        let stronger = MemoryId::from_raw(2);
        let weaker = MemoryId::from_raw(3);
        let mut direct = vec![direct_memory(shared, 0.5)];
        let contribution = merge_memory_hits(
            &mut direct,
            vec![
                (shared, 0.75),
                (stronger, 0.6),
                (stronger, 0.9),
                (weaker, 0.8),
            ],
            2,
        );

        assert_eq!(
            contribution,
            HypeUnionContribution {
                distinct_memories: 3,
                new_memories: 2,
                added_memories: 1,
            },
        );
        assert_eq!(direct.len(), 2);
        assert_eq!(direct[0].id, RankedItemId::Memory(shared));
        assert_eq!(direct[0].score, 0.75);
        assert_eq!(direct[0].rank, 1);
        assert_eq!(direct[1].id, RankedItemId::Memory(stronger));
        assert_eq!(direct[1].score, 0.9);
        assert_eq!(direct[1].rank, 2);
        assert!(direct
            .iter()
            .all(|hit| hit.id != RankedItemId::Memory(weaker)));
    }

    #[test]
    fn full_direct_head_refuses_novel_memories_but_lifts_shared_scores() {
        let shared = MemoryId::from_raw(1);
        let novel = MemoryId::from_raw(2);
        let mut direct = vec![direct_memory(shared, 0.5)];
        let contribution = merge_memory_hits(&mut direct, vec![(shared, 0.75), (novel, 0.9)], 1);

        assert_eq!(
            contribution,
            HypeUnionContribution {
                distinct_memories: 2,
                new_memories: 1,
                added_memories: 0,
            },
        );
        assert_eq!(direct.len(), 1);
        assert_eq!(direct[0].id, RankedItemId::Memory(shared));
        assert_eq!(direct[0].score, 0.75);
    }

    #[test]
    fn shared_memories_have_no_novel_contribution_and_are_never_demoted() {
        let shared = MemoryId::from_raw(1);
        let mut direct = vec![direct_memory(shared, 0.9)];
        let contribution = merge_memory_hits(&mut direct, vec![(shared, 0.5)], 2);

        assert_eq!(
            contribution,
            HypeUnionContribution {
                distinct_memories: 1,
                new_memories: 0,
                added_memories: 0,
            },
        );
        assert_eq!(direct.len(), 1);
        assert_eq!(direct[0].id, RankedItemId::Memory(shared));
        assert_eq!(direct[0].score, 0.9);
    }

    #[test]
    fn zero_budget_refuses_every_memory_without_underflow() {
        let mut direct = vec![direct_memory(MemoryId::from_raw(1), 0.5)];
        let contribution = merge_memory_hits(&mut direct, vec![(MemoryId::from_raw(2), 0.9)], 0);

        assert_eq!(
            contribution,
            HypeUnionContribution {
                distinct_memories: 1,
                new_memories: 1,
                added_memories: 0,
            },
        );
        assert!(direct.is_empty());
    }

    #[test]
    fn empty_hype_reports_no_contribution_and_preserves_the_direct_cut() {
        let mut direct = vec![direct_memory(MemoryId::from_raw(1), 0.5)];
        let contribution = merge_memory_hits(&mut direct, Vec::new(), 0);

        assert_eq!(contribution, HypeUnionContribution::default());
        assert!(direct.is_empty());
        assert_eq!(
            merge_memory_hits(&mut direct, Vec::new(), 2),
            HypeUnionContribution::default(),
        );
        assert!(direct.is_empty());
    }
}
