//! Pure policy for reclaiming a metadata store's copy-on-write garbage.
//!
//! Open readers always refuse compaction. Missing live-byte ratios and
//! inconsistent accounting have distinct refusals before size, inflation,
//! and commit thresholds are considered. The caller must secure exclusive
//! access before acting on a compact verdict.

/// What a store looks like to the compaction policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreFootprint {
    /// Bytes the file occupies on disk.
    pub file_bytes: u64,
    /// Bytes the live rows account for, as the caller's own accounting says.
    pub live_bytes: u64,
    /// Commits since this store was last compacted.
    pub commits_since_compaction: u64,
    /// Whether any read transaction is open. Compaction requires exclusive access.
    pub readers_open: bool,
}

/// Whether to compact, and what a refusal is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionVerdict {
    /// Run it. The estimate never exceeds file bytes minus live bytes.
    Compact { expected_reclaim_bytes: u64 },
    /// A reader is open; compaction needs exclusive access.
    RefusedReadersOpen,
    /// Zero live bytes leave no denominator for the inflation ratio.
    RefusedNoLiveBytes,
    /// The caller's live-byte accounting exceeds the file's on-disk size.
    RefusedInconsistentAccounting { file_bytes: u64, live_bytes: u64 },
    /// File size or inflation does not justify the compaction stall.
    RefusedBelowThreshold { ratio_hundredths: u32 },
    /// Too few commits since the last pass for garbage to have accumulated.
    RefusedTooSoon { commits: u64 },
}

/// Thresholds the verdict is taken against. All thresholds are inclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionPolicy {
    /// File-to-live ratio in hundredths; 250 requires a file 2.5 times its live bytes.
    pub min_ratio_hundredths: u32,
    /// Commits that must have landed since the last pass.
    pub min_commits: u64,
    /// Floor on the file size: a small file's garbage is not worth the stall.
    pub min_file_bytes: u64,
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self {
            min_ratio_hundredths: 250,
            min_commits: 10_000,
            min_file_bytes: 67_108_864,
        }
    }
}

/// Decide whether exclusive access is justified, without acquiring it or doing I/O.
///
/// Refusal precedence is readers, zero live bytes, inconsistent accounting,
/// size or ratio thresholds, then commits. Zero live bytes and inconsistent
/// accounting refuse regardless of policy thresholds. Reaching each threshold
/// exactly is sufficient.
#[must_use]
pub fn verdict(footprint: StoreFootprint, policy: CompactionPolicy) -> CompactionVerdict {
    if footprint.readers_open {
        return CompactionVerdict::RefusedReadersOpen;
    }

    let Some(ratio_hundredths) = inflation_ratio_hundredths(footprint) else {
        return CompactionVerdict::RefusedNoLiveBytes;
    };

    if footprint.live_bytes > footprint.file_bytes {
        return CompactionVerdict::RefusedInconsistentAccounting {
            file_bytes: footprint.file_bytes,
            live_bytes: footprint.live_bytes,
        };
    }

    if footprint.file_bytes < policy.min_file_bytes
        || ratio_hundredths < policy.min_ratio_hundredths
    {
        return CompactionVerdict::RefusedBelowThreshold { ratio_hundredths };
    }

    if footprint.commits_since_compaction < policy.min_commits {
        return CompactionVerdict::RefusedTooSoon {
            commits: footprint.commits_since_compaction,
        };
    }

    CompactionVerdict::Compact {
        expected_reclaim_bytes: footprint.file_bytes.saturating_sub(footprint.live_bytes),
    }
}

/// The file-to-live ratio in hundredths, rounded down and saturated at `u32::MAX`.
/// Zero live bytes has no ratio and returns `None`.
#[must_use]
pub fn inflation_ratio_hundredths(footprint: StoreFootprint) -> Option<u32> {
    u128::from(footprint.file_bytes)
        .saturating_mul(100)
        .checked_div(u128::from(footprint.live_bytes))
        .map(|ratio| ratio.min(u128::from(u32::MAX)) as u32)
}

#[cfg(test)]
mod tests {
    use super::{
        inflation_ratio_hundredths, verdict, CompactionPolicy, CompactionVerdict, StoreFootprint,
    };

    fn eligible_store() -> StoreFootprint {
        StoreFootprint {
            file_bytes: 250,
            live_bytes: 100,
            commits_since_compaction: 10_000,
            readers_open: false,
        }
    }

    fn policy() -> CompactionPolicy {
        CompactionPolicy {
            min_ratio_hundredths: 250,
            min_commits: 10_000,
            min_file_bytes: 250,
        }
    }

    #[test]
    fn default_thresholds() {
        assert_eq!(
            CompactionPolicy::default(),
            CompactionPolicy {
                min_ratio_hundredths: 250,
                min_commits: 10_000,
                min_file_bytes: 67_108_864,
            }
        );
    }

    #[test]
    fn readers_override_an_otherwise_certain_compaction() {
        let f = StoreFootprint {
            file_bytes: u64::MAX,
            live_bytes: 1,
            commits_since_compaction: u64::MAX,
            readers_open: false,
        };
        assert_eq!(
            verdict(f, CompactionPolicy::default()),
            CompactionVerdict::Compact {
                expected_reclaim_bytes: u64::MAX.saturating_sub(1),
            }
        );
        assert_eq!(
            verdict(
                StoreFootprint {
                    readers_open: true,
                    ..f
                },
                CompactionPolicy::default()
            ),
            CompactionVerdict::RefusedReadersOpen
        );
    }

    #[test]
    fn readers_override_every_other_refusal() {
        for live_bytes in [0, 1, u64::MAX] {
            assert_eq!(
                verdict(
                    StoreFootprint {
                        file_bytes: 0,
                        live_bytes,
                        commits_since_compaction: 0,
                        readers_open: true,
                    },
                    CompactionPolicy::default(),
                ),
                CompactionVerdict::RefusedReadersOpen
            );
        }
    }

    #[test]
    fn refusal_precedence_for_every_coexisting_pair() {
        let no_live_bytes = StoreFootprint {
            live_bytes: 0,
            ..eligible_store()
        };
        let inconsistent = StoreFootprint {
            live_bytes: 251,
            ..eligible_store()
        };
        let too_small = StoreFootprint {
            file_bytes: 249,
            live_bytes: 1,
            ..eligible_store()
        };
        let low_ratio = StoreFootprint {
            live_bytes: 101,
            ..eligible_store()
        };
        let too_soon = StoreFootprint {
            commits_since_compaction: 9_999,
            ..eligible_store()
        };

        for (pair, footprint) in [
            ("readers and zero live bytes", no_live_bytes),
            ("readers and inconsistent accounting", inconsistent),
            ("readers and small file", too_small),
            ("readers and low ratio", low_ratio),
            ("readers and too few commits", too_soon),
        ] {
            assert_eq!(
                verdict(
                    StoreFootprint {
                        readers_open: true,
                        ..footprint
                    },
                    policy()
                ),
                CompactionVerdict::RefusedReadersOpen,
                "{pair}",
            );
        }

        // Zero live bytes cannot exceed file bytes and have no inflation ratio.
        for (pair, footprint, expected) in [
            (
                "zero live bytes and small file",
                StoreFootprint {
                    file_bytes: 249,
                    ..no_live_bytes
                },
                CompactionVerdict::RefusedNoLiveBytes,
            ),
            (
                "zero live bytes and too few commits",
                StoreFootprint {
                    commits_since_compaction: 9_999,
                    ..no_live_bytes
                },
                CompactionVerdict::RefusedNoLiveBytes,
            ),
            (
                "inconsistent accounting and small file",
                StoreFootprint {
                    file_bytes: 249,
                    ..inconsistent
                },
                CompactionVerdict::RefusedInconsistentAccounting {
                    file_bytes: 249,
                    live_bytes: 251,
                },
            ),
            (
                "inconsistent accounting and low ratio",
                inconsistent,
                CompactionVerdict::RefusedInconsistentAccounting {
                    file_bytes: 250,
                    live_bytes: 251,
                },
            ),
            (
                "inconsistent accounting and too few commits",
                StoreFootprint {
                    commits_since_compaction: 9_999,
                    ..inconsistent
                },
                CompactionVerdict::RefusedInconsistentAccounting {
                    file_bytes: 250,
                    live_bytes: 251,
                },
            ),
            (
                "small file and low ratio",
                StoreFootprint {
                    file_bytes: 249,
                    ..eligible_store()
                },
                CompactionVerdict::RefusedBelowThreshold {
                    ratio_hundredths: 249,
                },
            ),
            (
                "small file and too few commits",
                StoreFootprint {
                    commits_since_compaction: 9_999,
                    ..too_small
                },
                CompactionVerdict::RefusedBelowThreshold {
                    ratio_hundredths: 24_900,
                },
            ),
            (
                "low ratio and too few commits",
                StoreFootprint {
                    commits_since_compaction: 9_999,
                    ..low_ratio
                },
                CompactionVerdict::RefusedBelowThreshold {
                    ratio_hundredths: 247,
                },
            ),
        ] {
            assert_eq!(verdict(footprint, policy()), expected, "{pair}");
        }
    }

    #[test]
    fn small_files_refuse_even_at_a_huge_ratio() {
        let f = StoreFootprint {
            file_bytes: 67_108_863,
            live_bytes: 1,
            commits_since_compaction: u64::MAX,
            readers_open: false,
        };
        assert_eq!(inflation_ratio_hundredths(f), Some(u32::MAX));
        assert_eq!(
            verdict(f, CompactionPolicy::default()),
            CompactionVerdict::RefusedBelowThreshold {
                ratio_hundredths: u32::MAX
            }
        );
    }

    #[test]
    fn ratio_and_file_size_thresholds_are_inclusive() {
        assert_eq!(inflation_ratio_hundredths(eligible_store()), Some(250));
        assert_eq!(
            verdict(eligible_store(), policy()),
            CompactionVerdict::Compact {
                expected_reclaim_bytes: 150
            }
        );
        let below = StoreFootprint {
            file_bytes: 249,
            ..eligible_store()
        };
        assert_eq!(inflation_ratio_hundredths(below), Some(249));
        assert_eq!(
            verdict(
                below,
                CompactionPolicy {
                    min_file_bytes: 0,
                    ..policy()
                }
            ),
            CompactionVerdict::RefusedBelowThreshold {
                ratio_hundredths: 249
            }
        );
    }

    #[test]
    fn commit_threshold_is_inclusive() {
        assert_eq!(
            verdict(eligible_store(), policy()),
            CompactionVerdict::Compact {
                expected_reclaim_bytes: 150
            }
        );
        assert_eq!(
            verdict(
                StoreFootprint {
                    commits_since_compaction: 9_999,
                    ..eligible_store()
                },
                policy(),
            ),
            CompactionVerdict::RefusedTooSoon { commits: 9_999 }
        );
    }

    #[test]
    fn zero_live_bytes_refuse_even_with_zero_thresholds() {
        for file_bytes in [0, 1, u64::MAX] {
            let f = StoreFootprint {
                file_bytes,
                live_bytes: 0,
                ..eligible_store()
            };
            assert_eq!(inflation_ratio_hundredths(f), None);
            assert_eq!(
                verdict(
                    f,
                    CompactionPolicy {
                        min_ratio_hundredths: 0,
                        min_commits: 0,
                        min_file_bytes: 0,
                    }
                ),
                CompactionVerdict::RefusedNoLiveBytes
            );
        }
    }

    #[test]
    fn excess_live_accounting_refuses_without_wrapping() {
        let f = StoreFootprint {
            file_bytes: 99,
            live_bytes: 100,
            ..eligible_store()
        };
        assert_eq!(inflation_ratio_hundredths(f), Some(99));
        assert_eq!(
            verdict(
                f,
                CompactionPolicy {
                    min_ratio_hundredths: 0,
                    min_commits: 0,
                    min_file_bytes: 0,
                }
            ),
            CompactionVerdict::RefusedInconsistentAccounting {
                file_bytes: 99,
                live_bytes: 100,
            }
        );
        assert_eq!(f.file_bytes.saturating_sub(f.live_bytes), 0);
    }

    #[test]
    fn ratio_is_floored_and_saturates_only_after_division() {
        assert_eq!(
            inflation_ratio_hundredths(StoreFootprint {
                file_bytes: 10,
                live_bytes: 3,
                ..eligible_store()
            }),
            Some(333)
        );
        assert_eq!(
            inflation_ratio_hundredths(StoreFootprint {
                file_bytes: u64::MAX,
                live_bytes: u64::MAX,
                ..eligible_store()
            }),
            Some(100)
        );
        assert_eq!(
            inflation_ratio_hundredths(StoreFootprint {
                file_bytes: u64::MAX,
                live_bytes: 1,
                ..eligible_store()
            }),
            Some(u32::MAX)
        );
    }

    #[test]
    fn reclaim_estimate_is_bounded_and_can_be_zero() {
        let permissive = CompactionPolicy {
            min_ratio_hundredths: 0,
            min_commits: 0,
            min_file_bytes: 0,
        };
        for (file_bytes, live_bytes) in [(1, 1), (250, 100), (u64::MAX, 1)] {
            let f = StoreFootprint {
                file_bytes,
                live_bytes,
                ..eligible_store()
            };
            let CompactionVerdict::Compact {
                expected_reclaim_bytes,
            } = verdict(f, permissive)
            else {
                panic!("a qualifying store must compact");
            };
            assert_eq!(
                expected_reclaim_bytes,
                file_bytes.saturating_sub(live_bytes)
            );
            assert!(expected_reclaim_bytes <= file_bytes);
        }
        assert_eq!(
            verdict(
                StoreFootprint {
                    file_bytes: 1,
                    live_bytes: 1,
                    ..eligible_store()
                },
                permissive
            ),
            CompactionVerdict::Compact {
                expected_reclaim_bytes: 0
            }
        );
    }

    /// redb's published benchmark: 4.00 GiB uncompacted and 650.89 MiB compacted.
    /// The live-byte estimate rounds 650.89 MiB to the nearest byte.
    #[test]
    fn published_redb_footprint_compacts_under_default_policy() {
        let f = StoreFootprint {
            file_bytes: 4_294_967_296,
            live_bytes: 682_507_633,
            commits_since_compaction: 10_000,
            readers_open: false,
        };
        assert_eq!(inflation_ratio_hundredths(f), Some(629));
        assert_eq!(
            verdict(f, CompactionPolicy::default()),
            CompactionVerdict::Compact {
                expected_reclaim_bytes: 3_612_459_663
            }
        );
    }
}
