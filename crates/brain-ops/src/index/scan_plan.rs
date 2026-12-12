//! Pure read plans for space coverage, exact scoring, and frame rescoring.

use brain_metadata::tables::vector_pointer::FrameFetch;
use brain_storage::frames::Tip;

/// What a read must do before it can answer from a space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Coverage {
    /// The space holds nothing. Answer without opening a file.
    Empty,
    /// The resident index covers the whole space.
    Covered,
    /// Scan the rows and frames appended after the resident index's tip.
    Behind { tail_frames: u64, tail_rows: u64 },
    /// The tips disagree with append order; scan the whole space.
    Diverged,
}

/// Compare what a space holds against what an index covered.
///
/// A tip advances only on a sealed, synced frame. Segments append in arrival
/// order, so backdated writes and restored rows advance coverage as well.
/// An empty space needs no reads regardless of the resident index's claim.
/// Either resident counter exceeding the space's counter refuses resident
/// coverage, even when the other counter is behind. Frames and rows must
/// advance together; advancing only one counter refuses resident coverage.
#[must_use]
pub fn coverage(space: Tip, covered: Tip) -> Coverage {
    if space.is_empty() {
        Coverage::Empty
    } else if covered.frames > space.frames || covered.rows > space.rows {
        Coverage::Diverged
    } else if space == covered {
        Coverage::Covered
    } else if space.frames == covered.frames || space.rows == covered.rows {
        Coverage::Diverged
    } else {
        Coverage::Behind {
            tail_frames: space.frames.saturating_sub(covered.frames),
            tail_rows: space.rows.saturating_sub(covered.rows),
        }
    }
}

/// How a space should be searched, given its size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    /// Score every row exactly. Recall is 1.0 and no index is built.
    ExactScan { frames: u64 },
    /// Walk codes for a shortlist, then rescore those rows from their frames.
    CodesThenRescore { shortlist: usize },
}

/// Choose exact scoring at or below the inclusive `exact_max_rows` threshold.
///
/// Code search requests four times `top_k`, saturating at the largest
/// representable allowance, and always requests at least one extra candidate.
/// The allowance can exceed the number of available rows. If no larger
/// allowance is representable, search exactly. Empty spaces open no frames.
#[must_use]
pub fn strategy(space: Tip, exact_max_rows: u64, top_k: usize) -> Strategy {
    if space.is_empty() {
        return Strategy::ExactScan { frames: 0 };
    }
    if space.rows <= exact_max_rows {
        return Strategy::ExactScan {
            frames: space.frames,
        };
    }
    match top_k.checked_add(1) {
        Some(minimum) => Strategy::CodesThenRescore {
            shortlist: top_k.saturating_mul(4).max(minimum),
        },
        None => Strategy::ExactScan {
            frames: space.frames,
        },
    }
}

/// Frames to read, and rows to score, under one plan. For the trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlanCost {
    pub frames_to_open: u64,
    pub rows_to_score: u64,
}

/// Exact scoring reports the authoritative space counts regardless of plan.
/// Rescoring reports only planned frames and requested row occurrences.
/// Counts saturate at `u64::MAX` if the plan exceeds the trace's count range.
#[must_use]
pub fn cost(strategy: Strategy, plan: &[FrameFetch], space: Tip) -> PlanCost {
    match strategy {
        Strategy::ExactScan { .. } => PlanCost {
            frames_to_open: space.frames,
            rows_to_score: space.rows,
        },
        Strategy::CodesThenRescore { .. } => {
            plan.iter().fold(PlanCost::default(), |total, frame| {
                let rows = frame
                    .rows
                    .iter()
                    .fold(0_u64, |count, _| count.saturating_add(1));
                PlanCost {
                    frames_to_open: total.frames_to_open.saturating_add(1),
                    rows_to_score: total.rows_to_score.saturating_add(rows),
                }
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_space_overrides_every_resident_claim() {
        for covered in [
            Tip::empty(),
            Tip {
                sequence: 0,
                frames: 3,
                rows: 17,
            },
            Tip {
                sequence: 0,
                frames: u64::MAX,
                rows: u64::MAX,
            },
        ] {
            assert_eq!(coverage(Tip::empty(), covered), Coverage::Empty);
        }
    }

    #[test]
    fn equal_nonempty_tips_are_covered() {
        let tip = Tip {
            sequence: 0,
            frames: 7,
            rows: 900,
        };
        assert_eq!(coverage(tip, tip), Coverage::Covered);
    }

    #[test]
    fn behind_reports_exact_frame_and_row_differences() {
        let space = Tip {
            sequence: 0,
            frames: 7,
            rows: 900,
        };
        assert_eq!(
            coverage(
                space,
                Tip {
                    sequence: 0,
                    frames: 3,
                    rows: 400
                }
            ),
            Coverage::Behind {
                tail_frames: 4,
                tail_rows: 500
            },
        );
        assert_eq!(
            coverage(space, Tip::empty()),
            Coverage::Behind {
                tail_frames: 7,
                tail_rows: 900
            },
        );
    }

    #[test]
    fn rows_cannot_advance_without_an_appended_frame() {
        let space = Tip {
            sequence: 0,
            frames: 7,
            rows: 900,
        };
        assert_eq!(
            coverage(
                space,
                Tip {
                    sequence: 0,
                    frames: 7,
                    rows: 899
                }
            ),
            Coverage::Diverged,
        );
    }

    #[test]
    fn frames_cannot_advance_without_appended_rows() {
        let space = Tip {
            sequence: 0,
            frames: 7,
            rows: 900,
        };
        assert_eq!(
            coverage(
                space,
                Tip {
                    sequence: 0,
                    frames: 6,
                    rows: 900
                }
            ),
            Coverage::Diverged,
        );
    }

    #[test]
    fn frames_ahead_refuse_resident_coverage() {
        let space = Tip {
            sequence: 0,
            frames: 7,
            rows: 900,
        };
        for frames in [8, u64::MAX] {
            assert_eq!(
                coverage(
                    space,
                    Tip {
                        sequence: 0,
                        frames,
                        rows: 400
                    }
                ),
                Coverage::Diverged,
            );
        }
    }

    #[test]
    fn rows_ahead_refuse_resident_coverage_even_with_fewer_frames() {
        let space = Tip {
            sequence: 0,
            frames: 7,
            rows: 900,
        };
        for rows in [901, u64::MAX] {
            assert_eq!(
                coverage(
                    space,
                    Tip {
                        sequence: 0,
                        frames: 3,
                        rows
                    }
                ),
                Coverage::Diverged,
            );
        }
    }

    #[test]
    fn exact_threshold_is_inclusive() {
        assert_eq!(
            strategy(
                Tip {
                    sequence: 0,
                    frames: 4,
                    rows: 1_000
                },
                1_000,
                10
            ),
            Strategy::ExactScan { frames: 4 },
        );
        assert_eq!(
            strategy(
                Tip {
                    sequence: 0,
                    frames: 5,
                    rows: 1_001
                },
                1_000,
                10
            ),
            Strategy::CodesThenRescore { shortlist: 40 },
        );
    }

    #[test]
    fn empty_strategy_opens_no_frames() {
        assert_eq!(
            strategy(Tip::empty(), 0, 10),
            Strategy::ExactScan { frames: 0 }
        );
    }

    #[test]
    fn shortlist_always_has_room_to_reorder_candidates() {
        let space = Tip {
            sequence: 0,
            frames: 10,
            rows: 2_000,
        };
        for top_k in [0, 1, 10, usize::MAX / 4, usize::MAX / 2, usize::MAX - 1] {
            match strategy(space, 100, top_k) {
                Strategy::CodesThenRescore { shortlist } => assert!(shortlist > top_k),
                other => panic!("expected code search for {top_k}, found {other:?}"),
            }
        }
        assert_eq!(
            strategy(space, 100, usize::MAX - 1),
            Strategy::CodesThenRescore {
                shortlist: usize::MAX
            },
        );
        assert_eq!(
            strategy(space, 100, usize::MAX),
            Strategy::ExactScan { frames: 10 },
        );
    }

    #[test]
    fn rescore_cost_counts_only_shortlisted_rows_and_frames() {
        let space = Tip {
            sequence: 0,
            frames: 100,
            rows: 20_000,
        };
        let plan = vec![
            FrameFetch {
                segment: 0,
                frame_offset: 100,
                rows: vec![(10, 1), (20, 7)],
            },
            FrameFetch {
                segment: 1,
                frame_offset: 500,
                rows: vec![(30, 2)],
            },
        ];
        let exact = cost(Strategy::ExactScan { frames: 1 }, &plan, space);
        let rescore = cost(Strategy::CodesThenRescore { shortlist: 40 }, &plan, space);
        assert_eq!(
            exact,
            PlanCost {
                frames_to_open: 100,
                rows_to_score: 20_000
            }
        );
        assert_eq!(
            rescore,
            PlanCost {
                frames_to_open: 2,
                rows_to_score: 3
            }
        );
        assert!(rescore.frames_to_open < exact.frames_to_open);
        assert!(rescore.rows_to_score < exact.rows_to_score);
    }

    #[test]
    fn empty_rescore_plan_has_zero_cost_even_in_a_large_space() {
        assert_eq!(
            cost(
                Strategy::CodesThenRescore { shortlist: 40 },
                &[],
                Tip {
                    sequence: 0,
                    frames: 100,
                    rows: 20_000
                },
            ),
            PlanCost {
                frames_to_open: 0,
                rows_to_score: 0
            },
        );
        assert_eq!(
            cost(Strategy::ExactScan { frames: 0 }, &[], Tip::empty()),
            PlanCost {
                frames_to_open: 0,
                rows_to_score: 0
            },
        );
    }
}
