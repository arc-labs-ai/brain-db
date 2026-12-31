//! Planning of a space generation's derived memory links: similarity
//! (`SimilarTo`) and temporal succession (`FollowedBy`).
//!
//! Planning checks the revision of its snapshot against the resident memory
//! index. Apply rechecks edges against generation state. Only memories of
//! the same subject are ever linked.
//!
//! Succession is not searched here: the plan marks each active source for
//! placement and carries the temporal policy, and apply places the source on
//! its subject's event-time timeline in the transaction that commits the
//! record (`brain_metadata`'s succession index), so adjacency follows event
//! time whatever order memories were written or planned in.
//!
//! A similarity peer is linked only when the generation's
//! [`SimilarityPopulation::MemoryText`] calibration of the source's embedding
//! model judges its cosine related; while that calibration is cold no
//! similarity link is planned. Planning also measures each source's cosine to
//! stored memories chosen by id ([`unrelated_pairs`]), which apply folds into
//! that calibration.

use std::collections::{BTreeMap, BTreeSet};

use brain_core::similarity_calibration::{pair_key, SimilarityCalibration, SimilarityPopulation};
use brain_core::{MemoryId, VECTOR_DIM};
use brain_metadata::tables::memory::MemoryMetadata;
use brain_metadata::{read_calibration, tables::memory::MEMORIES_TABLE};
use brain_metadata::{
    AutoEdgePolicy, LinkFailure, LinkStageOutcome, SimilarLink, SourceLinks, SpaceLinkBatch,
    SpaceLinkPolicy, SubjectDataKeys,
};
use redb::ReadableTable;

use super::resident_space_vectors::{
    subject_partition, with_vector_snapshot_then_rows, MemoryRevision, ResidentSpaceVectors,
    SpaceRows, SpaceVectorSnapshot, SpaceVectorsError, WarmStep, WarmVector,
};
use super::ResidentSpaceRead;

/// Neighbour queries one source's similarity search makes at most; each
/// later query follows retired memories dropped from the index.
const SIMILAR_QUERIES: usize = 3;

/// A link plan for one batch of sources.
#[derive(Clone, Debug, PartialEq)]
pub enum SpaceLinkPlan {
    /// The memory index warmed `rows` more rows and nothing was planned; the
    /// same sources are planned again. A superseded snapshot returns zero rows.
    Warming { rows: u32 },
    /// The batch to commit.
    Planned(PlannedSpaceLinks),
}

/// One batch and the resident memory revision that its snapshot observed.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedSpaceLinks {
    batch: SpaceLinkBatch,
    revision: MemoryRevision,
}

impl PlannedSpaceLinks {
    pub fn new(batch: SpaceLinkBatch, revision: MemoryRevision) -> Self {
        Self { batch, revision }
    }

    pub fn batch(&self) -> &SpaceLinkBatch {
        &self.batch
    }

    pub fn into_parts(self) -> (SpaceLinkBatch, MemoryRevision) {
        (self.batch, self.revision)
    }
}

/// One queued source as the planning snapshot holds it.
struct Source {
    id: MemoryId,
    row: MemoryMetadata,
    vector: Option<[f32; VECTOR_DIM]>,
}

/// What planning reads of one active source under the frame reader: the
/// source, its unrelated-pair cosines and its temporal stage.
struct ReadSource {
    at: usize,
    source: Source,
    unrelated: Vec<f32>,
    temporal: LinkStageOutcome,
}

/// A batch's sources as read under the frame reader, before any warm index
/// search: everything planning needs from frames.
struct ReadBatch {
    sources: usize,
    live: Vec<ReadSource>,
    /// The memory-text similarity calibration of each live source's model.
    calibrations: BTreeMap<[u8; 16], SimilarityCalibration>,
    over_capacity: bool,
}

/// Plan both link stages for `sources`, at most
/// [`brain_metadata::MAX_LINK_SOURCES`] distinct queued memories of the
/// snapshot's generation, as batch `batch` derived at `derived_at`.
///
/// A source absent or inactive in the snapshot settles `Empty` for both
/// stages. For active sources, a disabled stage settles `Disabled`, and an
/// enabled temporal stage marks the source for placement on its subject's
/// timeline at apply.
/// Similarity needs the warm memory
/// index: while it warms, one warming step runs and the plan is
/// [`SpaceLinkPlan::Warming`]; a generation too large for it fails
/// similarity with [`LinkFailure::SpaceTooLarge`]. Every source is inserted
/// into the index before any is searched, so sources of one batch find each
/// other.
///
/// # Errors
/// A foreign snapshot, a row or frame that cannot be read, or a batch its
/// constructor refuses.
pub fn plan_space_links(
    snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
    vectors: &ResidentSpaceVectors,
    revision: &MemoryRevision,
    policy: &SpaceLinkPolicy,
    sources: &[MemoryId],
    batch: [u8; 16],
    derived_at_unix_nanos: u64,
) -> Result<SpaceLinkPlan, SpaceVectorsError> {
    if vectors.identity() != snapshot.identity() {
        return Err(SpaceVectorsError::ForeignGeneration);
    }
    let read = read_batch(snapshot, vectors, revision, policy, sources, batch);
    let result = read.and_then(|read| match read {
        Ok(read) => search_batch(
            &snapshot.rows(),
            vectors,
            revision,
            policy,
            sources,
            (read, batch, derived_at_unix_nanos),
        ),
        Err(warming) => Ok(warming),
    });
    settle_at_revision(vectors, revision, result)
}

/// A plan whose revision changed while it was made is planned again.
fn settle_at_revision(
    vectors: &ResidentSpaceVectors,
    revision: &MemoryRevision,
    result: Result<SpaceLinkPlan, SpaceVectorsError>,
) -> Result<SpaceLinkPlan, SpaceVectorsError> {
    if !vectors.memory_revision_is_current(revision)
        || matches!(&result, Err(SpaceVectorsError::MemoryRevisionChanged))
    {
        return Ok(SpaceLinkPlan::Warming { rows: 0 });
    }
    result
}

/// Read the batch's sources, vectors, calibrations and unrelated pairs, and
/// admit the sources into the warm index; the plan when the index is still
/// warming.
fn read_batch(
    snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
    vectors: &ResidentSpaceVectors,
    revision: &MemoryRevision,
    policy: &SpaceLinkPolicy,
    sources: &[MemoryId],
    batch: [u8; 16],
) -> Result<Result<ReadBatch, SpaceLinkPlan>, SpaceVectorsError> {
    let warm = match policy.auto() {
        None => WarmStep::Warm,
        Some(_) => match vectors.warm_memories(snapshot, revision)? {
            WarmStep::Warming { rows } => return Ok(Err(SpaceLinkPlan::Warming { rows })),
            step => step,
        },
    };

    let mut live = Vec::with_capacity(sources.len());
    for (at, id) in sources.iter().enumerate() {
        match snapshot.memory(*id)? {
            Some(row) if row.is_active() => {
                let vector = snapshot.memory_vector(&row)?;
                live.push((
                    at,
                    Source {
                        id: *id,
                        row,
                        vector,
                    },
                ));
            }
            _ => {}
        }
    }

    let mut calibrations: BTreeMap<[u8; 16], SimilarityCalibration> = BTreeMap::new();
    for (_, source) in &live {
        let model = source.row.embedding_model_fp;
        if let std::collections::btree_map::Entry::Vacant(slot) = calibrations.entry(model) {
            slot.insert(read_calibration(
                snapshot.txn(),
                model,
                SimilarityPopulation::MemoryText,
            )?);
        }
    }
    let with_vector = live.iter().filter(|(_, s)| s.vector.is_some()).count();

    let mut over_capacity = warm == WarmStep::OverCapacity;
    if policy.auto().is_some() && !over_capacity {
        let admitted: Vec<_> = live
            .iter()
            .filter_map(|(_, s)| {
                s.vector
                    .map(|v| WarmVector::new(s.id, s.row.subject(), s.row.embedding_model_fp, v))
            })
            .collect();
        over_capacity = !vectors.admit_memories(snapshot, revision, &admitted)?;
    }

    let mut read = Vec::with_capacity(live.len());
    for (at, source) in live {
        let calibration = &calibrations[&source.row.embedding_model_fp];
        let draws = if calibration.deficit() == 0 {
            1
        } else {
            calibration.deficit().div_ceil(with_vector.max(1))
        };
        let unrelated = unrelated_pairs(snapshot, &source, batch, draws)?;
        let temporal = match policy.temporal() {
            None => LinkStageOutcome::Failed(LinkFailure::Disabled),
            Some(_) => LinkStageOutcome::Linked,
        };
        read.push(ReadSource {
            at,
            source,
            unrelated,
            temporal,
        });
    }
    Ok(Ok(ReadBatch {
        sources: sources.len(),
        live: read,
        calibrations,
        over_capacity,
    }))
}

/// Search the warm index for each read source's similar memories over the
/// snapshot's rows and assemble the batch.
fn search_batch(
    rows: &SpaceRows<'_>,
    vectors: &ResidentSpaceVectors,
    revision: &MemoryRevision,
    policy: &SpaceLinkPolicy,
    sources: &[MemoryId],
    (read, batch, derived_at_unix_nanos): (ReadBatch, [u8; 16], u64),
) -> Result<SpaceLinkPlan, SpaceVectorsError> {
    #[cfg(test)]
    tests::before_search();
    let ReadBatch {
        sources: count,
        live: read,
        calibrations,
        over_capacity,
    } = read;
    let mut planned: Vec<Option<SourceLinks>> = (0..count).map(|_| None).collect();
    for live in read {
        let (auto, similar) = match policy.auto() {
            None => (LinkStageOutcome::Failed(LinkFailure::Disabled), Vec::new()),
            Some(_) if over_capacity => (
                LinkStageOutcome::Failed(LinkFailure::SpaceTooLarge),
                Vec::new(),
            ),
            Some(auto) => similar_links(
                rows,
                vectors,
                revision,
                auto,
                &calibrations[&live.source.row.embedding_model_fp],
                &live.source,
            )?,
        };
        planned[live.at] = Some(
            SourceLinks::new(live.source.id, auto, similar, live.temporal)?
                .with_unrelated(live.unrelated)?,
        );
    }

    let sources = sources
        .iter()
        .zip(planned)
        .map(|(id, links)| links.map_or_else(|| SourceLinks::empty(*id), Ok))
        .collect::<Result<Vec<_>, _>>()?;
    let batch = SpaceLinkBatch::planned(
        rows.identity(),
        rows.scope().namespace(),
        batch,
        derived_at_unix_nanos,
        policy.temporal().copied(),
        sources,
    )?;
    Ok(SpaceLinkPlan::Planned(PlannedSpaceLinks::new(
        batch,
        revision.clone(),
    )))
}

/// [`plan_space_links`] over one snapshot of `read`'s generation opened with
/// `keys`. The generation's segment handles are held only while the batch's
/// sources are read; the warm index searches run with them released.
///
/// # Errors
/// When the space's vector snapshot or rows cannot be read, and as
/// [`plan_space_links`].
pub fn propose_space_links(
    read: &ResidentSpaceRead,
    keys: &dyn SubjectDataKeys,
    vectors: &ResidentSpaceVectors,
    policy: &SpaceLinkPolicy,
    sources: &[MemoryId],
    batch: [u8; 16],
    derived_at_unix_nanos: u64,
) -> Result<SpaceLinkPlan, SpaceVectorsError> {
    if vectors.identity() != read.identity() {
        return Err(SpaceVectorsError::ForeignGeneration);
    }
    let Some(revision) = vectors.memory_revision() else {
        return Ok(SpaceLinkPlan::Warming { rows: 0 });
    };
    let result = with_vector_snapshot_then_rows(
        read,
        keys,
        |snapshot| read_batch(snapshot, vectors, &revision, policy, sources, batch),
        |read, rows| match read {
            Ok(read) => search_batch(
                rows,
                vectors,
                &revision,
                policy,
                sources,
                (read, batch, derived_at_unix_nanos),
            ),
            Err(warming) => Ok(warming),
        },
    );
    settle_at_revision(vectors, &revision, result)
}

/// The cosines between the source and up to `draws` distinct stored memories
/// of its embedding model. Each draw is the first row of the memory table at
/// or after a key spread uniformly over the table's stored key range by the
/// source and batch ids, so a draw reads one row and the choice never depends
/// on similarity. A drawn row that is the source, inactive, of another model
/// or without a vector measures nothing.
fn unrelated_pairs(
    snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
    source: &Source,
    batch: [u8; 16],
    draws: usize,
) -> Result<Vec<f32>, SpaceVectorsError> {
    let Some(vector) = source.vector else {
        return Ok(Vec::new());
    };
    let peers = {
        let table = snapshot.txn().open_table(MEMORIES_TABLE)?;
        let (Some(first), Some(last)) = (table.first()?, table.last()?) else {
            return Ok(Vec::new());
        };
        let low = u128::from_be_bytes(first.0.value());
        let span = u128::from_be_bytes(last.0.value()) - low;
        let mut peers = Vec::with_capacity(draws);
        for index in (0u32..).take(draws) {
            let drawn = u128::from_be_bytes(pair_key(source.id.to_be_bytes(), batch, index));
            let key = low + span.checked_add(1).map_or(drawn, |width| drawn % width);
            if let Some(entry) = table.range(key.to_be_bytes()..)?.next() {
                peers.push(MemoryId::from_be_bytes(entry?.0.value()));
            }
        }
        peers
    };
    let mut drawn = BTreeSet::new();
    let mut cosines = Vec::with_capacity(draws);
    for peer in peers {
        if peer == source.id || !drawn.insert(peer) {
            continue;
        }
        let Some(row) = snapshot.memory(peer)? else {
            continue;
        };
        if !row.is_active() || row.embedding_model_fp != source.row.embedding_model_fp {
            continue;
        }
        if let Some(other) = snapshot.memory_vector(&row)? {
            if let Some(cosine) = brain_index::cosine(&vector, &other) {
                cosines.push(cosine.clamp(-1.0, 1.0));
            }
        }
    }
    Ok(cosines)
}

/// The `top_k` nearest active memories of the source's subject and
/// embedding model whose cosine `calibration` judges related; none while it
/// is cold. Hits the snapshot shows retired leave the index.
fn similar_links(
    snapshot: &SpaceRows<'_>,
    vectors: &ResidentSpaceVectors,
    revision: &MemoryRevision,
    policy: &AutoEdgePolicy,
    calibration: &SimilarityCalibration,
    source: &Source,
) -> Result<(LinkStageOutcome, Vec<SimilarLink>), SpaceVectorsError> {
    let Some(vector) = source.vector else {
        return Ok((LinkStageOutcome::Failed(LinkFailure::NoVector), Vec::new()));
    };
    let partition = subject_partition(source.row.subject());
    let model = source.row.embedding_model_fp;
    let mut links = Vec::with_capacity(policy.top_k());
    let mut retired_total = 0;
    for _ in 0..SIMILAR_QUERIES {
        let k = policy.top_k() + 1 + retired_total;
        let Some(hits) = vectors.memory_neighbours(snapshot, &vector, partition, model, k)? else {
            return Ok((
                LinkStageOutcome::Failed(LinkFailure::SpaceTooLarge),
                Vec::new(),
            ));
        };
        links.clear();
        let mut retired = Vec::new();
        for (peer, score) in hits {
            if links.len() == policy.top_k() || !calibration.related(score) {
                break;
            }
            if peer == source.id {
                continue;
            }
            match snapshot.memory(peer)? {
                Some(row) if !row.is_active() => retired.push(peer),
                Some(row) if row.subject() == source.row.subject() => {
                    links.push(SimilarLink::new(peer, score.min(1.0))?);
                }
                _ => {}
            }
        }
        if retired.is_empty() {
            break;
        }
        retired_total += retired.len();
        vectors.forget_memories(snapshot, revision, &retired)?;
    }
    let outcome = if links.is_empty() {
        LinkStageOutcome::Empty
    } else {
        LinkStageOutcome::Linked
    };
    Ok((outcome, links))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use brain_core::bounds::{MachineBounds, SlotStoreBounds};
    use brain_metadata::{AutoEdgePolicy, LinkFailure, SourceLinks, SuccessionPolicy};

    use super::super::resident_space_vectors::fixture::*;
    use super::super::resident_space_vectors::{WarmState, WARM_ROWS_PER_STEP};
    use super::*;

    const BATCH: [u8; 16] = [0xB7; 16];

    thread_local! {
        static BEFORE_SEARCH: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Runs the hook a test installed for the next warm index search on this thread.
    pub fn before_search() {
        if let Some(hook) = BEFORE_SEARCH.with(|hook| hook.borrow_mut().take()) {
            hook();
        }
    }

    /// While link planning searches the warm memory index, the generation's segment handles
    /// are free: a recall reading frames then takes them at once instead of waiting for the
    /// batch's searches.
    #[test]
    fn a_recall_during_link_planning_takes_the_segment_handles_without_waiting() {
        use std::cell::Cell;
        use std::rc::Rc;
        use std::time::Instant;

        use crate::executor::ResidentSpaceRecordsError;

        let memories: Vec<_> = (1..=8)
            .map(|slot| Memory::new(slot, random(slot)))
            .collect();
        let (records, _dir) = Generation::resident(&memories, "fixture");
        let identity = records.identity();
        let read = records.try_read(identity).unwrap();
        let v = ResidentSpaceVectors::new(
            identity,
            SlotStoreBounds::for_machine(&MachineBounds {
                space_records_cache_share_bytes: 1 << 40,
                ..MachineBounds::default()
            }),
        );
        let handles_free = Rc::new(Cell::new(None));
        let seen = Rc::clone(&handles_free);
        let recall = read.clone();
        BEFORE_SEARCH.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                let taken = recall
                    .with_scoped_snapshot(
                        |error| error,
                        |txn, _| {
                            Ok::<_, ResidentSpaceRecordsError>(
                                recall
                                    .with_frame_reader_until(txn, 0, Instant::now(), |_| {
                                        Ok::<(), ResidentSpaceRecordsError>(())
                                    })
                                    .is_some(),
                            )
                        },
                    )
                    .unwrap();
                seen.set(Some(taken));
            }));
        });

        let sources = [id(1), id(2)];
        let planned = (0..16).find_map(|_| {
            match propose_space_links(&read, &keys(), &v, &both(), &sources, BATCH, AT).unwrap() {
                SpaceLinkPlan::Planned(planned) => Some(planned),
                SpaceLinkPlan::Warming { .. } => None,
            }
        });
        let planned = planned.expect("the index warmed");
        assert_eq!(planned.batch().sources().len(), sources.len());
        assert_eq!(
            handles_free.get(),
            Some(true),
            "the search ran with the segment handles released"
        );
    }

    fn vectors(g: &Generation) -> Arc<ResidentSpaceVectors> {
        ResidentSpaceVectors::new(
            g.identity,
            SlotStoreBounds::for_machine(&MachineBounds {
                space_records_cache_share_bytes: 1 << 40,
                ..MachineBounds::default()
            }),
        )
    }

    fn auto(top_k: usize) -> AutoEdgePolicy {
        AutoEdgePolicy::new(top_k).unwrap()
    }

    fn temporal(window_secs: u64, cross_session: bool) -> SuccessionPolicy {
        SuccessionPolicy::new(window_secs, 0.1, cross_session).unwrap()
    }

    fn both() -> SpaceLinkPolicy {
        SpaceLinkPolicy::new(Some(auto(4)), Some(temporal(1800, false)))
    }

    #[test]
    fn warm_index_revision_rejects_a_stale_temporal_plan() {
        let g = Generation::new(1);
        g.add(&[Memory::new(1, axis(0))]);
        let v = vectors(&g);
        let policy = SpaceLinkPolicy::new(None, Some(temporal(1800, false)));
        let revision = v.memory_revision().unwrap();

        let result = g.snapshot(|snapshot| {
            let change = v.begin_memory_change();
            g.forget(1);
            change.finish(std::iter::once(id(1)), false);
            plan_space_links(snapshot, &v, &revision, &policy, &[id(1)], BATCH, AT)
        });

        assert_eq!(result.unwrap(), SpaceLinkPlan::Warming { rows: 0 });
    }

    /// Plan until the index is warm; panics if warming never ends.
    fn plan(
        g: &Generation,
        v: &ResidentSpaceVectors,
        policy: &SpaceLinkPolicy,
        sources: &[MemoryId],
    ) -> SpaceLinkBatch {
        for _ in 0..16 {
            let revision = v.memory_revision().unwrap();
            match g
                .snapshot(|s| plan_space_links(s, v, &revision, policy, sources, BATCH, AT))
                .unwrap()
            {
                SpaceLinkPlan::Planned(planned) => return planned.into_parts().0,
                SpaceLinkPlan::Warming { .. } => {}
            }
        }
        panic!("the index never warmed");
    }

    fn source(batch: &SpaceLinkBatch, slot: u64) -> &SourceLinks {
        batch
            .sources()
            .iter()
            .find(|s| s.source() == id(slot))
            .unwrap()
    }

    fn peers(links: &SourceLinks) -> Vec<MemoryId> {
        links.similar().iter().map(|l| l.peer()).collect()
    }

    #[test]
    fn resident_space_links_sources_of_one_batch_find_each_other() {
        let g = Generation::new(1);
        g.calibrate(MODEL, 0.8);
        g.add(&[Memory::new(1, axis(5))]);
        let v = vectors(&g);
        // Both sources are committed after the index warmed.
        let revision = v.memory_revision().unwrap();
        g.snapshot(|s| v.warm_memories(s, &revision)).unwrap();
        g.add(&[Memory::new(2, axis(0)), Memory::new(3, toward(0, 1, 0.95))]);
        let batch = plan(&g, &v, &both(), &[id(2), id(3)]);
        assert_eq!(batch.identity(), g.identity);
        assert_eq!(batch.batch(), BATCH);
        assert_eq!(peers(source(&batch, 2)), [id(3)]);
        assert_eq!(peers(source(&batch, 3)), [id(2)]);
        assert_eq!(source(&batch, 2).auto(), LinkStageOutcome::Linked);
        let weight = source(&batch, 2).similar()[0].weight();
        assert!((weight - 0.95).abs() < 1e-4, "{weight}");
    }

    #[test]
    fn resident_space_links_similarity_keeps_related_top_k_subject_and_model() {
        let g = Generation::new(1);
        g.calibrate(MODEL, 0.8);
        let mut alice = Memory::new(5, toward(0, 1, 0.99));
        alice.subject = Some(ALICE);
        let mut other_model = Memory::new(6, toward(0, 1, 0.99));
        other_model.model = OTHER_MODEL;
        g.add(&[
            Memory::new(1, axis(0)),
            Memory::new(2, toward(0, 1, 0.97)),
            Memory::new(3, toward(0, 1, 0.9)),
            Memory::new(4, toward(0, 1, 0.5)),
            alice,
            other_model,
        ]);
        let v = vectors(&g);
        let policy = SpaceLinkPolicy::new(Some(auto(2)), None);
        let batch = plan(&g, &v, &policy, &[id(1)]);
        assert_eq!(peers(source(&batch, 1)), [id(2), id(3)]);
        let policy = SpaceLinkPolicy::new(Some(auto(8)), None);
        let batch = plan(&g, &v, &policy, &[id(1)]);
        assert_eq!(peers(source(&batch, 1)), [id(2), id(3)]);
        assert_eq!(
            source(&batch, 1).temporal(),
            LinkStageOutcome::Failed(LinkFailure::Disabled)
        );
    }

    #[test]
    fn resident_space_links_a_forgotten_peer_is_dropped_and_leaves_the_index() {
        let g = Generation::new(1);
        g.calibrate(MODEL, 0.8);
        g.add(&[
            Memory::new(1, axis(0)),
            Memory::new(2, toward(0, 1, 0.99)),
            Memory::new(3, toward(0, 1, 0.9)),
        ]);
        let v = vectors(&g);
        plan(&g, &v, &both(), &[id(1)]);
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 3 });
        g.forget(2);
        let batch = plan(&g, &v, &both(), &[id(1)]);
        assert_eq!(peers(source(&batch, 1)), [id(3)]);
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 2 });
    }

    #[test]
    fn resident_space_links_stale_and_vectorless_sources() {
        let g = Generation::new(1);
        let mut bare = Memory::new(3, axis(0));
        bare.vector = None;
        g.add(&[Memory::new(1, axis(0)), Memory::new(2, axis(0)), bare]);
        g.forget(2);
        let v = vectors(&g);
        let batch = plan(&g, &v, &both(), &[id(2), id(9), id(3)]);
        assert_eq!(source(&batch, 2), &SourceLinks::empty(id(2)).unwrap());
        assert_eq!(source(&batch, 9), &SourceLinks::empty(id(9)).unwrap());
        assert_eq!(
            source(&batch, 3).auto(),
            LinkStageOutcome::Failed(LinkFailure::NoVector)
        );
        assert_eq!(source(&batch, 3).temporal(), LinkStageOutcome::Linked);
    }

    #[test]
    fn memories_settlement_link_disabled_outcome() {
        let g = Generation::new(1);
        g.add(&[Memory::new(1, axis(0))]);
        let v = vectors(&g);
        let batch = plan(&g, &v, &SpaceLinkPolicy::new(None, None), &[id(1)]);
        let links = source(&batch, 1);
        assert_eq!(
            links.auto(),
            LinkStageOutcome::Failed(LinkFailure::Disabled)
        );
        assert_eq!(
            links.temporal(),
            LinkStageOutcome::Failed(LinkFailure::Disabled)
        );
        assert_eq!(v.memory_state(), WarmState::Cold);

        let batch = plan(&g, &v, &both(), &[id(1)]);
        assert_eq!(source(&batch, 1).auto(), LinkStageOutcome::Empty);
        assert_eq!(source(&batch, 1).temporal(), LinkStageOutcome::Linked);
    }

    #[test]
    fn resident_space_links_answer_warming_until_the_index_is_warm() {
        let g = Generation::new(1);
        let count = WARM_ROWS_PER_STEP as u64 + 10;
        let memories: Vec<_> = (1..=count).map(|s| Memory::new(s, random(s))).collect();
        g.add(&memories);
        let v = vectors(&g);
        let revision = v.memory_revision().unwrap();
        let first = g
            .snapshot(|s| plan_space_links(s, &v, &revision, &both(), &[id(1)], BATCH, AT))
            .unwrap();
        assert_eq!(first, SpaceLinkPlan::Warming { rows: 512 });
        let revision = v.memory_revision().unwrap();
        let second = g
            .snapshot(|s| plan_space_links(s, &v, &revision, &both(), &[id(1)], BATCH, AT))
            .unwrap();
        assert!(matches!(second, SpaceLinkPlan::Planned(_)), "{second:?}");
    }

    #[test]
    fn resident_space_links_over_capacity_fails_similarity_only() {
        let g = Generation::new(1);
        let count = WARM_ROWS_PER_STEP as u64 + 1;
        let memories: Vec<_> = (1..=count).map(|s| Memory::new(s, axis(0))).collect();
        g.add(&memories);
        let v = ResidentSpaceVectors::new(g.identity, SlotStoreBounds::default());
        let batch = plan(&g, &v, &both(), &[id(count)]);
        let links = source(&batch, count);
        assert_eq!(
            links.auto(),
            LinkStageOutcome::Failed(LinkFailure::SpaceTooLarge)
        );
        assert_eq!(links.temporal(), LinkStageOutcome::Linked);
    }

    /// Succession is placed at apply: the plan marks every active source of
    /// the batch for placement, whatever its subject, session or neighbours,
    /// and carries the policy apply places it under; a retired or unknown
    /// source is not placed.
    #[test]
    fn resident_space_links_mark_active_sources_for_placement_and_carry_the_policy() {
        let g = Generation::new(1);
        let mut other_session = Memory::new(3, axis(0));
        other_session.session = 2;
        let mut alice = Memory::new(4, axis(0));
        alice.subject = Some(ALICE);
        g.add(&[
            Memory::new(1, axis(0)),
            Memory::new(2, axis(0)),
            other_session,
            alice,
        ]);
        g.forget(2);
        let v = vectors(&g);
        for cross_session in [false, true] {
            let policy = SpaceLinkPolicy::new(None, Some(temporal(1800, cross_session)));
            let batch = plan(&g, &v, &policy, &[id(1), id(2), id(3), id(4), id(9)]);
            assert_eq!(batch.temporal(), policy.temporal());
            for slot in [1, 3, 4] {
                assert_eq!(source(&batch, slot).temporal(), LinkStageOutcome::Linked);
            }
            for slot in [2, 9] {
                assert_eq!(source(&batch, slot), &SourceLinks::empty(id(slot)).unwrap());
            }
        }
        let batch = plan(&g, &v, &SpaceLinkPolicy::new(None, None), &[id(1)]);
        assert_eq!(batch.temporal(), None);
    }

    #[test]
    fn resident_space_links_a_cold_calibration_never_links_on_similarity() {
        let g = Generation::new(1);
        let identical: Vec<_> = (1..=4).map(|s| Memory::new(s, axis(0))).collect();
        g.add(&identical);
        let v = vectors(&g);
        let batch = plan(&g, &v, &both(), &[id(4)]);
        assert!(source(&batch, 4).similar().is_empty());
        assert_eq!(source(&batch, 4).auto(), LinkStageOutcome::Empty);
        // Succession, structural evidence, is still placed.
        assert_eq!(source(&batch, 4).temporal(), LinkStageOutcome::Linked);
    }

    #[test]
    fn resident_space_links_measure_arbitrary_pairs_bounded_by_the_calibration_deficit() {
        use brain_core::similarity_calibration::SAMPLE;
        let g = Generation::new(1);
        let count = 2 * SAMPLE as u64;
        let memories: Vec<_> = (1..=count).map(|s| Memory::new(s, random(s))).collect();
        g.add(&memories);
        let v = vectors(&g);
        let cold = plan(&g, &v, &both(), &[id(1), id(2)]);
        for slot in [1, 2] {
            let pairs = source(&cold, slot).unrelated();
            assert!(
                !pairs.is_empty() && pairs.len() <= SAMPLE.div_ceil(2),
                "{}",
                pairs.len()
            );
            let expected: Vec<f32> = pairs.iter().map(|cosine| cosine.clamp(-1.0, 1.0)).collect();
            assert_eq!(pairs, expected.as_slice());
        }
        g.calibrate(MODEL, 0.8);
        let warm = plan(&g, &v, &both(), &[id(1), id(2)]);
        for slot in [1, 2] {
            assert!(source(&warm, slot).unrelated().len() <= 1);
        }
        // The same stored state and batch measure the same pairs.
        assert_eq!(plan(&g, &v, &both(), &[id(1), id(2)]), warm);
    }

    #[test]
    fn resident_space_links_a_sibling_generation_contributes_nothing() {
        let g = Generation::new(1);
        let sibling = Generation::new(2);
        g.add(&[Memory::new(1, axis(0))]);
        sibling.add(&[Memory::new(1, axis(0)), Memory::new(2, axis(0))]);
        let v = vectors(&g);
        let revision = v.memory_revision().unwrap();
        let refused =
            sibling.snapshot(|s| plan_space_links(s, &v, &revision, &both(), &[id(2)], BATCH, AT));
        assert!(matches!(refused, Err(SpaceVectorsError::ForeignGeneration)));
        let revision = v.memory_revision().unwrap();
        let refused = g.snapshot_as(sibling.identity, &keys(), |s| {
            plan_space_links(s, &v, &revision, &both(), &[id(1)], BATCH, AT)
        });
        assert!(matches!(refused, Err(SpaceVectorsError::ForeignGeneration)));
        let batch = plan(&g, &v, &both(), &[id(1)]);
        assert_eq!(source(&batch, 1).auto(), LinkStageOutcome::Empty);
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 1 });
    }
}
