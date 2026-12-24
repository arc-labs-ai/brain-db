//! Deep tests for the memory, entity, statement and HyPE HNSW indexes.
//!
//! Every test reads the index back after the transition it exercises and
//! checks what a search, `contains` or `is_tombstoned` reports against an exact
//! oracle computed in the test (brute-force cosine, [`FlatVectorIndex`]) or
//! the set of ids the test wrote. The guarantees proved here:
//!
//! - `tombstone_attrition`: forgetting the nodes nearest a query never starves
//!   a search of the live nodes behind them, in the memory index (both the bare
//!   graph and the published tier of [`SharedHnsw`]) and in the HyPE pool.
//! - `erasure`: a subject-erased memory stays hidden through a later pending
//!   upsert of the same id and through a publication that folds pending in.
//! - `exact_recall`: at full beam over a small graph the memory index returns
//!   the exact top-k ids and scores.
//! - `vector_domain`: zero, underflowing, non-unit, infinite and NaN vectors
//!   score the same in both tiers, never outrank a genuine match and never
//!   panic a read or a build.
//! - `boundaries`: one-node and fully tombstoned graphs, empty rebuilds, and the
//!   `ef`/`k` limits answer as their contracts state.
//! - `ties`: equal-score hits come back in ascending id order whatever the
//!   insertion order.
//!
//! Vectors are deterministic and distinct unless identical vectors are the
//! subject of the test.

use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};

use brain_core::{EntityId, MemoryId, StatementId};
use brain_index::rebuild::rebuild_impl;
use brain_index::{
    hype_default_params, EntityHnswError, EntityHnswIndex, EntityHnswParams, FlatVectorIndex,
    HnswIndex, HypeHnswIndex, IndexParams, SharedHnsw, SpaceVectorIndex, StatementHnswIndex,
    StatementHnswParams, VECTOR_DIM,
};

type Vector = [f32; VECTOR_DIM];

fn mid(n: u64) -> MemoryId {
    MemoryId::pack(1, n, 1)
}

fn eid(n: u8) -> EntityId {
    let mut bytes = [0_u8; 16];
    bytes[15] = n;
    EntityId::from_bytes(bytes)
}

fn sid(n: u8) -> StatementId {
    let mut bytes = [0_u8; 16];
    bytes[15] = n;
    StatementId::from_bytes(bytes)
}

/// Unit vector whose cosine to `graded(0)` is `sqrt(1 - (n/128)^2)`, strictly
/// decreasing in `n`, so every pair is distinguishable and the nearest-to-
/// `graded(0)` order is the order of `n`.
fn graded(n: usize) -> Vector {
    let mut v = [0.0; VECTOR_DIM];
    let t = n as f32 / 128.0;
    v[0] = (1.0 - t * t).sqrt();
    v[1 + (n % (VECTOR_DIM - 1))] = t;
    v
}

/// Deterministic pseudo-random unit vector (xorshift64*), distinct per seed.
fn random_unit(seed: u64) -> Vector {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v = [0.0_f32; VECTOR_DIM];
    for lane in &mut v {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        *lane = (bits >> 40) as f32 / (1_u64 << 24) as f32 - 0.5;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for lane in &mut v {
        *lane /= norm;
    }
    v
}

fn cosine(a: &Vector, b: &Vector) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na * nb).sqrt()
}

/// Memory params whose search ceiling is `ef_search_max = 10`.
fn narrow_params() -> IndexParams {
    IndexParams {
        ef_search: 10,
        ef_search_max: 10,
        ..IndexParams::default()
    }
}

fn graded_index(params: IndexParams, count: usize) -> HnswIndex {
    let mut idx = HnswIndex::new(params).unwrap();
    for n in 0..count {
        idx.insert(mid(n as u64), &graded(n)).unwrap();
    }
    idx
}

fn ids(hits: &[(MemoryId, f32)]) -> Vec<MemoryId> {
    hits.iter().map(|(id, _)| *id).collect()
}

/// Publish the reader's pending overlay over the given durable vectors.
fn publish(reader: &SharedHnsw, mut durable: Vec<(MemoryId, Vector)>) {
    let publication = reader
        .try_begin_publication()
        .expect("no other publication holds the lease");
    publication.fold_pending_into(&mut durable);
    durable.sort_unstable_by_key(|(id, _)| id.raw());
    let (index, _) = rebuild_impl(reader.params(), durable).unwrap();
    publication
        .prepare(index)
        .publish()
        .ok()
        .expect("an unfenced publication installs its graph");
}

mod tombstone_attrition {
    use super::*;

    /// 25 graded nodes, the 10 nearest `graded(0)` tombstoned, ceiling 10.
    #[test]
    fn forgetting_the_nearest_nodes_never_starves_a_memory_search_of_live_ones() {
        let mut idx = graded_index(narrow_params(), 25);
        for n in 0..10 {
            idx.mark_tombstoned(mid(n)).unwrap();
        }
        assert_eq!(idx.tombstone_count(), 10);

        let hits = idx.search_all(&graded(0), 5, None);
        let expected: Vec<_> = (10..15).map(mid).collect();
        assert_eq!(
            ids(&hits),
            expected,
            "15 live nodes exist behind the 10 forgotten ones"
        );
    }

    #[test]
    fn forgetting_the_nearest_published_nodes_never_starves_the_shared_index() {
        let (reader, mut writer) = SharedHnsw::from_index(graded_index(narrow_params(), 25));
        for n in 0..10 {
            writer.mark_tombstoned(mid(n)).unwrap();
        }
        for n in 0..10 {
            assert!(reader.is_tombstoned(mid(n)));
            assert!(!reader.contains(mid(n)));
        }

        let hits = reader.search_active(&graded(0), 5, None);
        let expected: Vec<_> = (10..15).map(mid).collect();
        assert_eq!(ids(&hits), expected);
    }

    /// The nearest memory was refreshed ten times, two questions each, so 18
    /// of the 20 points nearest the query are tombstoned; two other memories
    /// sit further away with one live point each.
    #[test]
    fn repeated_refreshes_never_starve_a_hype_search_of_distinct_memories() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        let near = mid(1);
        let mut point = 0;
        for revision in 1..=10_u64 {
            let vectors = [(0_u8, graded(point)), (1_u8, graded(point + 1))];
            point += 2;
            idx.refresh_memory(near, revision, &vectors);
        }
        let far_a = mid(2);
        let far_b = mid(3);
        idx.refresh_memory(far_a, 1, &[(0, graded(60))]);
        idx.refresh_memory(far_b, 1, &[(0, graded(70))]);
        assert_eq!(idx.len(), 22);
        assert_eq!(idx.tombstone_count(), 18);
        assert_eq!(idx.memory_count(), 3);

        let committed = |id: MemoryId| {
            if id == near {
                Some(10)
            } else if id == far_a || id == far_b {
                Some(1)
            } else {
                None
            }
        };
        let hits = idx.search(&graded(0), 2, committed).unwrap();
        let memories: Vec<_> = hits.iter().map(|(q, _)| q.memory_id()).collect();
        assert_eq!(memories, vec![near, far_a]);
        assert!(hits
            .iter()
            .all(|(q, _)| q.revision() == committed(q.memory_id()).unwrap()));
    }
}

mod erasure {
    use super::*;

    #[test]
    fn an_erased_memory_stays_hidden_through_a_pending_upsert_and_a_publication() {
        let (reader, mut writer) = SharedHnsw::from_index(graded_index(IndexParams::default(), 10));
        let erased = mid(3);
        assert!(reader.contains(erased));

        assert!(writer.erase(erased), "the published tier held the id");
        writer.insert(erased, &graded(3)).unwrap();
        assert_eq!(reader.pending_len(), 1);

        let hidden = |reader: &SharedHnsw| {
            assert!(!reader.contains(erased));
            let hits = reader.search_active(&graded(3), 10, None);
            assert!(
                !ids(&hits).contains(&erased),
                "an erased memory never resurfaces: {hits:?}"
            );
            hits
        };
        let before = hidden(&reader);
        assert!(
            reader.is_tombstoned(erased),
            "the published tier still holds the erased id, revoked"
        );
        assert_eq!(before.len(), 9, "every other memory stays searchable");

        // Durable rows that still list the erased id are folded with pending.
        let durable: Vec<_> = (0..10).map(|n| (mid(n), graded(n as usize))).collect();
        let epoch = reader.epoch();
        publish(&reader, durable);
        assert_eq!(reader.epoch(), epoch + 1);

        let after = hidden(&reader);
        assert_eq!(ids(&after), ids(&before));
        assert_eq!(reader.pending_mutation_count(), 0);
        assert_eq!(reader.len(), 9, "the rebuilt graph dropped the erased id");
        assert!(
            !reader.is_tombstoned(erased),
            "a dropped id is absent from the rebuilt graph, not tombstoned in it"
        );
    }

    #[test]
    fn a_publication_drops_an_erased_id_from_the_vectors_it_folds() {
        let (reader, mut writer) = SharedHnsw::from_index(graded_index(IndexParams::default(), 5));
        writer.erase(mid(2));
        writer.insert(mid(2), &graded(2)).unwrap();
        let publication = reader.try_begin_publication().unwrap();
        let mut vectors: Vec<_> = (0..5).map(|n| (mid(n), graded(n as usize))).collect();
        publication.fold_pending_into(&mut vectors);
        let folded: HashSet<_> = vectors.iter().map(|(id, _)| *id).collect();
        let expected: HashSet<_> = [0, 1, 3, 4].into_iter().map(mid).collect();
        assert_eq!(folded, expected);
    }
}

mod exact_recall {
    use super::*;

    #[test]
    fn a_full_beam_over_a_small_graph_returns_the_exact_top_k() {
        const N: u64 = 25;
        const K: usize = 10;
        let params = IndexParams::default();
        let corpus: Vec<_> = (1..=N).map(|n| (mid(n), random_unit(n))).collect();
        for (i, (_, a)) in corpus.iter().enumerate() {
            assert!(corpus[..i].iter().all(|(_, b)| a != b), "distinct corpus");
        }
        let (idx, _) = rebuild_impl(params, corpus.iter().copied()).unwrap();
        let mut flat = FlatVectorIndex::<u128>::with_capacity(corpus.len());
        for (id, v) in &corpus {
            flat.insert(id.raw(), [0; 16], [0; 16], v).unwrap();
        }

        for (_, query) in &corpus {
            let hnsw = idx.search_all(query, K, Some(params.ef_search_max));
            let exact = flat.top_k(query, K, |_, _| true);
            let hnsw_ids: Vec<u128> = hnsw.iter().map(|(id, _)| id.raw()).collect();
            let exact_ids: Vec<u128> = exact.iter().map(|(id, _)| *id).collect();
            assert_eq!(hnsw_ids, exact_ids);
            for ((_, got), (_, want)) in hnsw.iter().zip(&exact) {
                assert!((got - want).abs() < 1e-5, "score {got} vs exact {want}");
            }
        }
    }
}

mod vector_domain {
    use super::*;

    fn zero() -> Vector {
        [0.0; VECTOR_DIM]
    }

    /// Every lane squares to f32 zero; its direction is still the all-equal
    /// direction, which a norm taken in f64 finds.
    fn underflowing() -> Vector {
        [1e-30; VECTOR_DIM]
    }

    /// A vector of any finite non-zero scale scores as its direction does at
    /// an ordinary scale.
    fn assert_scores_as_its_direction(hits: &[(MemoryId, f32)], id: MemoryId, query: &Vector) {
        let want = brain_index::cosine(query, &[1.0; VECTOR_DIM]).unwrap();
        let got = hits
            .iter()
            .find(|(hit, _)| *hit == id)
            .map(|(_, score)| *score)
            .expect("a vector with a direction is found");
        assert!(
            (got - want).abs() < 1e-5,
            "score {got} vs its direction's {want}"
        );
    }

    fn assert_never_outranks_a_genuine_match(hits: &[(MemoryId, f32)], degenerate: &[MemoryId]) {
        let first_degenerate = hits.iter().position(|(id, _)| degenerate.contains(id));
        let last_genuine = hits.iter().rposition(|(id, _)| !degenerate.contains(id));
        if let (Some(d), Some(g)) = (first_degenerate, last_genuine) {
            assert!(
                d > g,
                "a degenerate vector outranked a genuine match: {hits:?}"
            );
        }
        for (id, score) in hits {
            if degenerate.contains(id) {
                assert!(*score <= 1e-6, "degenerate vector scored {score}");
            }
        }
    }

    #[test]
    fn a_pending_zero_vector_never_outranks_a_genuine_match_and_an_underflowing_one_scores_as_its_direction(
    ) {
        let (reader, mut writer) = SharedHnsw::from_index(graded_index(IndexParams::default(), 10));
        writer.insert(mid(100), &zero()).unwrap();
        writer.insert(mid(101), &underflowing()).unwrap();
        let hits = reader.search_active(&graded(0), 12, None);
        assert_never_outranks_a_genuine_match(&hits, &[mid(100)]);
        assert_scores_as_its_direction(&hits, mid(101), &graded(0));
    }

    #[test]
    fn a_published_zero_vector_never_outranks_a_genuine_match_and_an_underflowing_one_scores_as_its_direction(
    ) {
        let mut idx = graded_index(IndexParams::default(), 10);
        idx.insert(mid(100), &zero()).unwrap();
        idx.insert(mid(101), &underflowing()).unwrap();
        let hits = idx.search_all(&graded(0), 12, None);
        assert_never_outranks_a_genuine_match(&hits, &[mid(100)]);
        assert_scores_as_its_direction(&hits, mid(101), &graded(0));
    }

    #[test]
    fn a_zero_query_matches_nothing() {
        let (reader, _writer) = SharedHnsw::from_index(graded_index(IndexParams::default(), 10));
        let hits = reader.search_active(&zero(), 5, None);
        assert!(hits.is_empty(), "a zero query has no direction: {hits:?}");
    }

    #[test]
    fn a_zero_vector_scores_the_same_before_and_after_publication() {
        let (reader, mut writer) = SharedHnsw::from_index(graded_index(IndexParams::default(), 10));
        writer.insert(mid(100), &zero()).unwrap();
        let score_of = |reader: &SharedHnsw| {
            reader
                .search_active(&graded(0), 11, None)
                .into_iter()
                .find(|(id, _)| *id == mid(100))
                .map(|(_, s)| s)
        };
        let before = score_of(&reader);
        let durable: Vec<_> = (0..10).map(|n| (mid(n), graded(n as usize))).collect();
        publish(&reader, durable);
        assert_eq!(reader.pending_len(), 0);
        assert_eq!(score_of(&reader), before);
    }

    #[test]
    fn a_non_unit_vector_scores_the_same_before_and_after_publication() {
        let (reader, mut writer) = SharedHnsw::from_index(graded_index(IndexParams::default(), 5));
        let scaled = graded(40).map(|x| 3.0 * x);
        writer.insert(mid(50), &scaled).unwrap();
        let score_of = |reader: &SharedHnsw| {
            reader
                .search_active(&graded(40), 6, None)
                .into_iter()
                .find(|(id, _)| *id == mid(50))
                .map(|(_, s)| s)
                .expect("the scaled memory is live")
        };
        let before = score_of(&reader);
        let durable: Vec<_> = (0..5).map(|n| (mid(n), graded(n as usize))).collect();
        publish(&reader, durable);
        let after = score_of(&reader);
        assert!((before - after).abs() < 1e-5, "{before} became {after}");
        assert!(after <= 1.0 + 1e-5, "cosine is bounded by 1: {after}");
    }

    #[test]
    fn an_infinite_lane_never_panics_an_insert_or_a_search() {
        let mut idx = graded_index(IndexParams::default(), 3);
        let mut infinite = graded(5);
        infinite[7] = f32::INFINITY;
        let inserted = catch_unwind(AssertUnwindSafe(|| idx.insert(mid(9), &infinite)));
        assert!(inserted.is_ok(), "insert panicked on an infinite lane");
        let searched = catch_unwind(AssertUnwindSafe(|| idx.search_all(&graded(0), 4, None)));
        let hits = searched.expect("search panicked over an infinite-lane node");
        assert!(hits.iter().all(|(_, s)| s.is_finite()), "{hits:?}");
    }

    #[test]
    fn overflowing_lanes_never_panic_an_insert() {
        let mut idx = HnswIndex::new(IndexParams::default()).unwrap();
        let mut huge = [0.0_f32; VECTOR_DIM];
        huge[0] = 2e19;
        let mut other = huge;
        other[1] = 2e19;
        idx.insert(mid(1), &graded(1)).unwrap();
        let first = catch_unwind(AssertUnwindSafe(|| idx.insert(mid(2), &huge)));
        let second = catch_unwind(AssertUnwindSafe(|| idx.insert(mid(3), &other)));
        assert!(first.is_ok() && second.is_ok(), "insert panicked");
    }

    #[test]
    fn an_infinite_query_lane_never_panics_a_search() {
        let idx = graded_index(IndexParams::default(), 5);
        let mut query = graded(0);
        query[3] = f32::INFINITY;
        let searched = catch_unwind(AssertUnwindSafe(|| idx.search_all(&query, 3, None)));
        let hits = searched.expect("search panicked on an infinite query lane");
        assert!(hits.iter().all(|(_, s)| s.is_finite()), "{hits:?}");
    }

    #[test]
    fn a_nan_scored_pending_vector_is_never_returned() {
        let (reader, mut writer) = SharedHnsw::from_index(graded_index(IndexParams::default(), 5));
        let mut nan = graded(2);
        nan[0] = f32::NAN;
        writer.insert(mid(77), &nan).unwrap();
        writer.insert(mid(78), &graded(8)).unwrap();
        let hits = reader.search_active(&graded(0), 4, None);
        assert!(!ids(&hits).contains(&mid(77)), "{hits:?}");
        assert!(hits.iter().all(|(_, s)| s.is_finite()));
        assert_eq!(hits.len(), 4);
        assert_eq!(hits[0].0, mid(0));
    }
}

mod boundaries {
    use super::*;

    #[test]
    fn a_single_tombstoned_node_answers_empty_and_round_trips_through_a_snapshot() {
        let mut idx = HnswIndex::new(IndexParams::default()).unwrap();
        idx.insert(mid(1), &graded(1)).unwrap();
        assert_eq!(ids(&idx.search_all(&graded(1), 3, None)), vec![mid(1)]);
        idx.mark_tombstoned(mid(1)).unwrap();
        assert!(idx.search_all(&graded(1), 3, None).is_empty());
        assert!(idx.contains(mid(1)));
        assert!(idx.is_tombstoned(mid(1)));
        assert_eq!(idx.len(), 1);
        assert_eq!(idx.tombstone_count(), 1);

        let dir = tempfile::tempdir().unwrap();
        let uuid = [7_u8; 16];
        let (reader, _writer) = SharedHnsw::from_index(idx);
        assert!(reader
            .save_snapshot(dir.path(), "single", 11, uuid)
            .unwrap());
        let (mut loaded, lsn) = SharedHnsw::load_snapshot(dir.path(), "single", uuid).unwrap();
        assert_eq!(lsn, 11);
        assert_eq!(loaded.len(), 1);
        assert!(loaded.contains(mid(1)));
        assert!(loaded.is_tombstoned(mid(1)));
        assert_eq!(loaded.tombstone_count(), 1);
        assert!(loaded.search_all(&graded(1), 3, None).is_empty());

        loaded.insert(mid(2), &graded(2)).unwrap();
        assert_eq!(ids(&loaded.search_all(&graded(1), 3, None)), vec![mid(2)]);
        assert!(matches!(
            loaded.insert(mid(1), &graded(1)),
            Err(brain_index::HnswError::DuplicateMemoryId { .. })
        ));
    }

    #[test]
    fn an_empty_rebuild_answers_empty_and_writes_no_snapshot() {
        let (idx, report) = rebuild_impl(IndexParams::default(), Vec::new()).unwrap();
        assert_eq!(report.memories_inserted, 0);
        assert!(idx.is_empty());
        assert!(idx.search_all(&graded(0), 5, Some(500)).is_empty());
        let (reader, _writer) = SharedHnsw::from_index(idx);
        let dir = tempfile::tempdir().unwrap();
        assert!(!reader
            .save_snapshot(dir.path(), "empty", 1, [1; 16])
            .unwrap());
        assert!(std::fs::read_dir(dir.path()).unwrap().next().is_none());
    }

    #[test]
    fn a_single_tombstoned_entity_answers_empty_and_an_empty_rebuild_clears_it() {
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        idx.insert(eid(1), &graded(1)).unwrap();
        idx.mark_tombstoned(eid(1)).unwrap();
        assert!(idx.search(&graded(1), 3).unwrap().is_empty());
        assert!(idx.contains(eid(1)));
        assert!(idx.is_tombstoned(eid(1)));

        let report = idx.rebuild(Vec::new()).unwrap();
        assert_eq!(report.inserted, 0);
        assert!(idx.is_empty());
        assert!(!idx.contains(eid(1)));
        assert_eq!(idx.tombstone_count(), 0);
        assert!(idx.search(&graded(1), 3).unwrap().is_empty());

        idx.insert(eid(1), &graded(1)).unwrap();
        let hits = idx.search(&graded(1), 3).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, eid(1));
    }

    #[test]
    fn a_memory_search_returns_at_most_the_ef_search_max_ceiling() {
        let idx = graded_index(narrow_params(), 25);
        let hits = idx.search_all(&graded(0), 20, None);
        let expected: Vec<_> = (0..10).map(mid).collect();
        assert_eq!(ids(&hits), expected, "min(k, ef_search_max, live) = 10");
    }

    #[test]
    fn a_memory_search_clamps_an_oversized_or_zero_ef() {
        let idx = graded_index(narrow_params(), 25);
        let expected: Vec<_> = (0..5).map(mid).collect();
        assert_eq!(ids(&idx.search_all(&graded(0), 5, Some(11))), expected);
        assert_eq!(
            ids(&idx.search_all(&graded(0), 5, Some(usize::MAX))),
            expected
        );
        assert_eq!(ids(&idx.search_all(&graded(0), 5, Some(0))), expected);
        assert!(idx.search_all(&graded(0), 0, Some(10)).is_empty());
    }

    #[test]
    fn a_memory_search_for_more_than_it_holds_returns_every_live_node() {
        let mut idx = graded_index(IndexParams::default(), 5);
        idx.mark_tombstoned(mid(2)).unwrap();
        let hits = idx.search_all(&graded(0), 20, None);
        let expected: Vec<_> = [0, 1, 3, 4].into_iter().map(mid).collect();
        assert_eq!(ids(&hits), expected);
    }

    #[test]
    fn an_entity_search_refuses_an_ef_above_its_maximum_and_floors_a_zero_ef() {
        let params = EntityHnswParams {
            ef_search: 10,
            ef_search_max: 10,
            ..EntityHnswParams::default()
        };
        let mut idx = EntityHnswIndex::new(params).unwrap();
        for n in 0..25_u8 {
            idx.insert(eid(n), &graded(n as usize)).unwrap();
        }
        assert!(matches!(
            idx.search_with_ef(&graded(0), 5, Some(11)),
            Err(EntityHnswError::EfSearchTooLarge { ef: 11, max: 10 })
        ));
        let hits = idx.search_with_ef(&graded(0), 5, Some(0)).unwrap();
        let got: Vec<_> = hits.iter().map(|(id, _)| *id).collect();
        assert_eq!(got, (0..5).map(eid).collect::<Vec<_>>());
        let wide = idx.search(&graded(0), 40).unwrap();
        assert_eq!(wide.len(), 25, "k above the node count returns every node");
    }
}

mod ties {
    use super::*;

    const SHARED: usize = 3;

    fn entity_order(insert: &[u8]) -> Vec<EntityId> {
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        for &n in insert {
            idx.insert(eid(n), &graded(SHARED)).unwrap();
        }
        idx.search(&graded(SHARED), 8)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    fn statement_order(insert: &[u8]) -> Vec<StatementId> {
        let mut idx = StatementHnswIndex::new(StatementHnswParams::default()).unwrap();
        for &n in insert {
            idx.insert(sid(n), &graded(SHARED)).unwrap();
        }
        idx.search(&graded(SHARED), 8)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    fn assert_ascending<T: Ord + std::fmt::Debug>(order: &[T]) {
        assert!(
            order.windows(2).all(|w| w[0] < w[1]),
            "equal scores break ties by ascending id: {order:?}"
        );
    }

    #[test]
    fn equal_score_entities_come_back_in_id_order_whatever_the_insertion_order() {
        let forward: Vec<u8> = (1..=8).collect();
        let backward: Vec<u8> = (1..=8).rev().collect();
        let a = entity_order(&forward);
        let b = entity_order(&backward);
        assert_ascending(&a);
        assert_eq!(a, b);
    }

    #[test]
    fn equal_score_statements_come_back_in_id_order_whatever_the_insertion_order() {
        let forward: Vec<u8> = (1..=8).collect();
        let backward: Vec<u8> = (1..=8).rev().collect();
        let a = statement_order(&forward);
        let b = statement_order(&backward);
        assert_ascending(&a);
        assert_eq!(a, b);
    }

    /// Exact counts over identical vectors are unsafe (HNSW prunes at zero
    /// distance), so this asserts membership and order of what comes back.
    #[test]
    fn equal_score_memories_come_back_in_id_order_whatever_the_insertion_order() {
        let order = |insert: Vec<u64>| {
            let mut idx = HnswIndex::new(IndexParams::default()).unwrap();
            for n in insert {
                idx.insert(mid(n), &graded(SHARED)).unwrap();
            }
            let (reader, _writer) = SharedHnsw::from_index(idx);
            ids(&reader.search_active(&graded(SHARED), 8, Some(500)))
        };
        let a = order((1..=8).collect());
        let b = order((1..=8).rev().collect());
        let written: HashSet<_> = (1..=8).map(mid).collect();
        for list in [&a, &b] {
            assert!(!list.is_empty());
            assert!(list.iter().all(|id| written.contains(id)));
            assert!(list.windows(2).all(|w| w[0].raw() < w[1].raw()), "{list:?}");
        }
    }
}

/// Self-check of the fixtures the tests above depend on.
#[test]
fn graded_vectors_are_unit_and_strictly_ordered_from_the_query() {
    let query = graded(0);
    let mut previous = f64::INFINITY;
    for n in 0..80 {
        let v = graded(n);
        let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
        assert!((norm - 1.0).abs() < 1e-5);
        let c = cosine(&query, &v);
        assert!(c < previous);
        previous = c;
    }
    let a = random_unit(1);
    let b = random_unit(2);
    assert!(a != b);
    assert!((cosine(&a, &a) - 1.0).abs() < 1e-6);
}
