//! Model-bound answers for cue vectors supplied by the read path.
//!
//! Cue vectors live in `brain_embed::CachingDispatcher`'s byte-budgeted cache.
//! This tier stores ranked ids against authoritative space generations and holds only
//! the index's model binding. It neither caches vectors nor normalizes text.
//! A supplied vector can reach the result cache even when dispatcher caching
//! is disabled. Tombstones stale answers through their owning space state.

use brain_core::VECTOR_DIM;

use super::cue::{CueError, CueMemo, ModelFingerprint};
use super::result::{CueDigest, FilterDigest, ResultCache, ResultKey, SpaceState};

/// Ranked answers and the model binding of the index they were computed from.
pub struct CacheTier {
    results: ResultCache,
    cues: CueMemo,
    cold: u64,
}

/// What remains to be done after consulting the result cache.
#[derive(Debug, Clone, PartialEq)]
pub enum Lookup {
    /// These ids need no further search.
    Answered { ids: Vec<u128> },
    /// Search with the caller's vector.
    VectorOnly { vector: Box<[f32; VECTOR_DIM]> },
    /// No vector was supplied; obtain one from the dispatcher before search.
    Cold,
}

/// Lifetime lookup outcomes and stale-answer removals. Counters saturate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TierStats {
    pub answered: u64,
    pub vector_only: u64,
    pub cold: u64,
    /// Answers removed because their recorded space generations no longer match.
    pub stale: u64,
}

impl CacheTier {
    /// Zero result capacity disables answer storage, never model checks.
    #[must_use]
    pub fn new(result_entries: usize, fingerprint: ModelFingerprint) -> Self {
        Self {
            results: ResultCache::with_capacity(result_entries),
            cues: CueMemo::new(fingerprint),
            cold: 0,
        }
    }

    /// Checks the supplied vector's model before consulting ranked answers.
    ///
    /// Supply the producing dispatcher's fingerprint and exactly one current
    /// state for every touched space. A model mismatch refuses the lookup without
    /// changing answers or counters. `None` records a read still awaiting its
    /// dispatcher vector; it does not consult the result cache.
    pub fn lookup(
        &mut self,
        fingerprint: ModelFingerprint,
        vector: Option<&[f32; VECTOR_DIM]>,
        namespace_id: u32,
        states: &[([u8; 16], &SpaceState)],
        top_k: u32,
        filters: FilterDigest,
    ) -> Result<Lookup, CueError> {
        let Some(vector) = vector else {
            self.cold = self.cold.saturating_add(1);
            return Ok(Lookup::Cold);
        };
        let cue = self.cues.bind(fingerprint, vector)?;
        let key = ResultKey::new(
            Self::cue_hash(cue.vector()),
            namespace_id,
            states.iter().map(|(space, _)| *space).collect(),
            top_k,
            filters,
        );
        Ok(match self.results.get(&key, states) {
            Some(ids) => Lookup::Answered { ids },
            None => Lookup::VectorOnly {
                vector: Box::new(*cue.vector()),
            },
        })
    }

    /// Records an answer only for a cue produced by the bound index model.
    /// Supply exactly one stable state per touched space. Duplicate space states
    /// refuse storage and remove any previous answer for that result key.
    /// Model mismatches leave existing answers and counters unchanged.
    #[allow(
        clippy::too_many_arguments,
        reason = "every argument names a distinct part of the key an answer is \
                  stored under; grouping them would hide which of them a caller \
                  must vary to get a different entry"
    )]
    pub fn remember_answer(
        &mut self,
        fingerprint: ModelFingerprint,
        vector: &[f32; VECTOR_DIM],
        namespace_id: u32,
        states: Vec<([u8; 16], &SpaceState)>,
        top_k: u32,
        filters: FilterDigest,
        ids: Vec<u128>,
    ) -> Result<(), CueError> {
        let cue = self.cues.bind(fingerprint, vector)?;
        let key = ResultKey::new(
            Self::cue_hash(cue.vector()),
            namespace_id,
            states.iter().map(|(space, _)| *space).collect(),
            top_k,
            filters,
        );
        self.results.put(key, states, ids);
        Ok(())
    }

    #[must_use]
    pub fn stats(&self) -> TierStats {
        let results = self.results.stats();
        TierStats {
            answered: results.hits,
            vector_only: results.misses,
            cold: self.cold,
            stale: results.stale,
        }
    }

    /// BLAKE3 digest of the vector's little-endian lanes in lane order.
    /// Floating-point bit patterns, including signed zero, remain distinct.
    #[must_use]
    pub fn cue_hash(vector: &[f32; VECTOR_DIM]) -> CueDigest {
        let mut digest = blake3::Hasher::new();
        for lane in vector {
            digest.update(&lane.to_le_bytes());
        }
        CueDigest(*digest.finalize().as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::{CacheTier, Lookup, TierStats};
    use crate::cache::cue::{CueError, ModelFingerprint};
    use crate::cache::result::{CueDigest, FilterDigest, SpaceState};
    use brain_core::VECTOR_DIM;
    use brain_index::tombstones::TombstoneBitmap;
    use brain_storage::frames::Tip;

    const MODEL: ModelFingerprint = ModelFingerprint::new([1; 16]);
    const OTHER_MODEL: ModelFingerprint = ModelFingerprint::new([2; 16]);
    const A: [u8; 16] = [3; 16];
    const B: [u8; 16] = [4; 16];
    const NAMESPACE: u32 = 7;
    const TOP_K: u32 = 10;
    const FILTERS: FilterDigest = FilterDigest([5; 32]);
    const TIP: Tip = Tip {
        sequence: 0,
        frames: 2,
        rows: 8,
    };

    fn vector() -> [f32; VECTOR_DIM] {
        std::array::from_fn(|lane| lane as f32 * 0.25 - 128.0)
    }

    fn space() -> SpaceState {
        SpaceState::new(TIP, TombstoneBitmap::new())
    }

    fn populated() -> (CacheTier, [SpaceState; 2]) {
        let [a, b] = [space(), space()];
        let mut tier = CacheTier::new(4, MODEL);
        tier.remember_answer(
            MODEL,
            &vector(),
            NAMESPACE,
            vec![(A, &a), (B, &b)],
            TOP_K,
            FILTERS,
            vec![17, 0, u128::MAX],
        )
        .unwrap();
        (tier, [a, b])
    }

    #[test]
    fn missing_vector_requires_dispatcher_without_consulting_answers() {
        let (mut tier, [a, b]) = populated();
        assert_eq!(
            tier.lookup(MODEL, None, NAMESPACE, &[(A, &a), (B, &b)], TOP_K, FILTERS),
            Ok(Lookup::Cold),
        );
        assert_eq!(
            tier.stats(),
            TierStats {
                cold: 1,
                ..TierStats::default()
            },
        );
        assert_eq!(tier.results.stats().misses, 0);
        assert_eq!(tier.results.len(), 1);
    }

    #[test]
    fn supplied_vector_returns_every_lane_on_an_answer_miss() {
        let [a, b] = [space(), space()];
        let mut tier = CacheTier::new(4, MODEL);
        assert_eq!(
            tier.lookup(
                MODEL,
                Some(&vector()),
                NAMESPACE,
                &[(A, &a), (B, &b)],
                TOP_K,
                FILTERS
            ),
            Ok(Lookup::VectorOnly {
                vector: Box::new(vector())
            }),
        );
        assert_eq!(
            tier.stats(),
            TierStats {
                vector_only: 1,
                ..TierStats::default()
            },
        );
    }

    #[test]
    fn supplied_vector_reaches_answers_without_any_cue_memo_entry() {
        let (mut tier, [a, b]) = populated();
        assert_eq!(tier.stats(), TierStats::default());
        assert_eq!(
            tier.lookup(
                MODEL,
                Some(&vector()),
                NAMESPACE,
                &[(A, &a), (B, &b)],
                TOP_K,
                FILTERS
            ),
            Ok(Lookup::Answered {
                ids: vec![17, 0, u128::MAX]
            }),
        );
        assert_eq!(
            tier.stats(),
            TierStats {
                answered: 1,
                ..TierStats::default()
            },
        );
    }

    #[test]
    fn advancing_or_regressing_either_space_removes_the_answer() {
        for changed_space in [A, B] {
            for changed in [
                Tip {
                    sequence: 0,
                    frames: 3,
                    rows: 9,
                },
                Tip {
                    sequence: 0,
                    frames: 1,
                    rows: 4,
                },
            ] {
                let (mut tier, [mut a, mut b]) = populated();
                if changed_space == A {
                    a.set_tip(changed);
                } else {
                    b.set_tip(changed);
                }
                assert_eq!(
                    tier.lookup(
                        MODEL,
                        Some(&vector()),
                        NAMESPACE,
                        &[(A, &a), (B, &b)],
                        TOP_K,
                        FILTERS,
                    ),
                    Ok(Lookup::VectorOnly {
                        vector: Box::new(vector())
                    }),
                );
                assert_eq!(tier.stats().stale, 1);
                assert_eq!(tier.results.len(), 0);
                a.set_tip(TIP);
                b.set_tip(TIP);
                assert_eq!(
                    tier.lookup(
                        MODEL,
                        Some(&vector()),
                        NAMESPACE,
                        &[(A, &a), (B, &b)],
                        TOP_K,
                        FILTERS,
                    ),
                    Ok(Lookup::VectorOnly {
                        vector: Box::new(vector())
                    }),
                );
                assert_eq!(tier.stats().stale, 1);
            }
        }
    }

    #[test]
    fn answers_follow_vector_bytes_independently_of_cue_text() {
        let (mut tier, [a, b]) = populated();
        let identical = vector();
        assert_eq!(
            tier.lookup(
                MODEL,
                Some(&identical),
                NAMESPACE,
                &[(A, &a), (B, &b)],
                TOP_K,
                FILTERS
            ),
            Ok(Lookup::Answered {
                ids: vec![17, 0, u128::MAX]
            }),
        );
        let different = [9.0; VECTOR_DIM];
        assert_eq!(
            tier.lookup(
                MODEL,
                Some(&different),
                NAMESPACE,
                &[(A, &a), (B, &b)],
                TOP_K,
                FILTERS
            ),
            Ok(Lookup::VectorOnly {
                vector: Box::new(different)
            }),
        );
    }

    #[test]
    fn another_model_cannot_read_or_replace_an_answer_even_with_identical_lanes() {
        let (mut tier, [a, b]) = populated();
        let refusal = CueError::ModelMismatch {
            expected: MODEL,
            found: OTHER_MODEL,
        };
        assert_eq!(
            tier.lookup(
                OTHER_MODEL,
                Some(&vector()),
                NAMESPACE,
                &[(A, &a), (B, &b)],
                TOP_K,
                FILTERS
            ),
            Err(refusal),
        );
        assert_eq!(
            tier.remember_answer(
                OTHER_MODEL,
                &vector(),
                NAMESPACE,
                vec![(A, &a), (B, &b)],
                TOP_K,
                FILTERS,
                vec![99],
            ),
            Err(refusal),
        );
        assert_eq!(tier.stats(), TierStats::default());
        assert_eq!(tier.results.stats().rejected, 0);
        assert_eq!(tier.results.len(), 1);
        assert_eq!(
            tier.lookup(
                MODEL,
                Some(&vector()),
                NAMESPACE,
                &[(A, &a), (B, &b)],
                TOP_K,
                FILTERS
            ),
            Ok(Lookup::Answered {
                ids: vec![17, 0, u128::MAX]
            }),
        );
    }

    #[test]
    fn tombstone_mutation_removes_only_answers_touching_the_space() {
        let (mut tier, [mut a, b]) = populated();
        tier.remember_answer(
            MODEL,
            &vector(),
            NAMESPACE,
            vec![(B, &b)],
            TOP_K,
            FILTERS,
            vec![42],
        )
        .unwrap();
        a.tombstone(17);
        assert_eq!(a.tip(), TIP);
        assert_eq!(
            tier.lookup(
                MODEL,
                Some(&vector()),
                NAMESPACE,
                &[(A, &a), (B, &b)],
                TOP_K,
                FILTERS
            ),
            Ok(Lookup::VectorOnly {
                vector: Box::new(vector())
            }),
        );
        assert_eq!(
            tier.lookup(
                MODEL,
                Some(&vector()),
                NAMESPACE,
                &[(B, &b)],
                TOP_K,
                FILTERS
            ),
            Ok(Lookup::Answered { ids: vec![42] }),
        );
        assert_eq!(
            tier.stats(),
            TierStats {
                answered: 1,
                vector_only: 1,
                stale: 1,
                ..TierStats::default()
            },
        );
    }

    #[test]
    fn read_restrictions_isolate_answers_and_space_order_is_canonical() {
        let (mut tier, [a, b]) = populated();
        for (namespace, states, top_k, filters) in [
            (8, vec![(A, &a), (B, &b)], TOP_K, FILTERS),
            (NAMESPACE, vec![(A, &a)], TOP_K, FILTERS),
            (NAMESPACE, vec![(A, &a), (B, &b)], 11, FILTERS),
            (
                NAMESPACE,
                vec![(A, &a), (B, &b)],
                TOP_K,
                FilterDigest([9; 32]),
            ),
        ] {
            assert_eq!(
                tier.lookup(MODEL, Some(&vector()), namespace, &states, top_k, filters),
                Ok(Lookup::VectorOnly {
                    vector: Box::new(vector())
                }),
            );
        }
        assert_eq!(
            tier.lookup(
                MODEL,
                Some(&vector()),
                NAMESPACE,
                &[(B, &b), (A, &a)],
                TOP_K,
                FILTERS,
            ),
            Ok(Lookup::Answered {
                ids: vec![17, 0, u128::MAX]
            }),
        );
    }

    #[test]
    fn duplicate_space_states_refuse_storage_and_remove_the_previous_answer() {
        let (mut tier, [a, b]) = populated();
        tier.remember_answer(
            MODEL,
            &vector(),
            NAMESPACE,
            vec![(A, &a), (B, &b), (A, &a)],
            TOP_K,
            FILTERS,
            vec![99],
        )
        .unwrap();
        assert_eq!(tier.results.stats().rejected, 1);
        assert_eq!(tier.results.len(), 0);
        assert_eq!(
            tier.lookup(
                MODEL,
                Some(&vector()),
                NAMESPACE,
                &[(A, &a), (B, &b)],
                TOP_K,
                FILTERS
            ),
            Ok(Lookup::VectorOnly {
                vector: Box::new(vector())
            }),
        );
    }

    #[test]
    fn empty_space_sets_and_answers_are_cached() {
        let mut tier = CacheTier::new(1, MODEL);
        tier.remember_answer(MODEL, &vector(), NAMESPACE, vec![], 0, FILTERS, vec![])
            .unwrap();
        assert_eq!(
            tier.lookup(MODEL, Some(&vector()), NAMESPACE, &[], 0, FILTERS),
            Ok(Lookup::Answered { ids: vec![] }),
        );
    }

    #[test]
    fn disabled_result_storage_still_checks_models_and_returns_the_supplied_vector() {
        let [a, b] = [space(), space()];
        let mut tier = CacheTier::new(0, MODEL);
        tier.remember_answer(
            MODEL,
            &vector(),
            NAMESPACE,
            vec![(A, &a), (B, &b)],
            TOP_K,
            FILTERS,
            vec![1],
        )
        .unwrap();
        assert_eq!(tier.results.len(), 0);
        assert_eq!(
            tier.lookup(
                MODEL,
                Some(&vector()),
                NAMESPACE,
                &[(A, &a), (B, &b)],
                TOP_K,
                FILTERS
            ),
            Ok(Lookup::VectorOnly {
                vector: Box::new(vector())
            }),
        );
        assert_eq!(
            tier.lookup(
                OTHER_MODEL,
                Some(&vector()),
                NAMESPACE,
                &[(A, &a), (B, &b)],
                TOP_K,
                FILTERS
            ),
            Err(CueError::ModelMismatch {
                expected: MODEL,
                found: OTHER_MODEL
            }),
        );
        assert_eq!(
            tier.stats(),
            TierStats {
                vector_only: 1,
                ..TierStats::default()
            },
        );
    }

    #[test]
    fn cold_counter_saturates_without_recording_result_misses() {
        let mut tier = CacheTier::new(0, MODEL);
        tier.cold = u64::MAX;
        assert_eq!(
            tier.lookup(MODEL, None, NAMESPACE, &[], TOP_K, FILTERS),
            Ok(Lookup::Cold),
        );
        assert_eq!(
            tier.stats(),
            TierStats {
                cold: u64::MAX,
                ..TierStats::default()
            },
        );
    }

    #[test]
    fn cue_hash_is_stable_and_hashes_every_little_endian_lane() {
        let original = vector();
        let hash = CacheTier::cue_hash(&original);
        assert_eq!(hash, CacheTier::cue_hash(&original));
        let bytes: Vec<u8> = original
            .iter()
            .flat_map(|lane| lane.to_le_bytes())
            .collect();
        assert_eq!(hash, CueDigest(*blake3::hash(&bytes).as_bytes()));
        for lane in 0..VECTOR_DIM {
            let mut changed = original;
            changed[lane] = 2048.0;
            assert_ne!(hash, CacheTier::cue_hash(&changed));
        }
        let positive_zero = [0.0; VECTOR_DIM];
        let mut negative_zero = positive_zero;
        negative_zero[0] = -0.0;
        assert_ne!(
            CacheTier::cue_hash(&positive_zero),
            CacheTier::cue_hash(&negative_zero),
        );
    }
}
