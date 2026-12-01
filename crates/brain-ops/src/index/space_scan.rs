//! Exact space scoring and shortlist rescoring from subject-sealed frames.
//!
//! Frame sources own key access and supply a stable space snapshot for one
//! scan. Returned row identities come from the authenticated frame body.

use brain_core::VECTOR_DIM;
use brain_metadata::tables::vector_pointer::{group_by_frame, VectorPointer};
use brain_storage::frames::{row_ids, FrameError, BODY_PREFIX_BYTES, ROW_ID_BYTES, VECTOR_BYTES};

use super::semantic_retriever::cosine_prenorm;

/// A failed frame read, invalid body, or absent shortlisted row address.
#[derive(Debug, thiserror::Error)]
pub enum ScanError {
    #[error("cannot enumerate the space's frames: {source}")]
    EnumerateFrames {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("cannot open frame in segment {segment} at offset {frame_offset}: {source}")]
    OpenFrame {
        segment: u64,
        frame_offset: u64,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("invalid frame in segment {segment} at offset {frame_offset}: {source}")]
    FrameBody {
        segment: u64,
        frame_offset: u64,
        #[source]
        source: FrameError,
    },
    #[error(
        "frame in segment {segment} at offset {frame_offset} has {rows} rows; \
         row index {row_index} is absent"
    )]
    RowOutOfBounds {
        segment: u64,
        frame_offset: u64,
        row_index: u16,
        rows: usize,
    },
}

/// Opens a space's sealed frames. The implementor holds the keys; this lane
/// never sees them. Enumeration and opens must describe the same snapshot.
pub trait FrameSource {
    type Error: std::error::Error + Send + Sync + 'static;

    /// The authenticated plaintext body at `(segment, frame_offset)`.
    fn open_frame(&self, segment: u64, frame_offset: u64) -> Result<Vec<u8>, Self::Error>;

    /// Whether an open failed because the frame's key refuses access.
    /// Unclassified errors remain scan failures, including I/O and corruption.
    fn is_key_refusal(&self, _error: &Self::Error) -> bool {
        false
    }

    /// Every frame in the space, once each, in append order.
    fn frames(&self) -> Result<Vec<(u64, u64)>, Self::Error>;
}

/// Rows removed by FORGET or erasure can remain in frames until compaction.
pub trait Liveness {
    /// Whether this row is still answerable. Called once per scored row
    /// occurrence, including rows below the threshold or outside `top_k`.
    #[must_use]
    fn is_live(&self, row_id: u128) -> bool;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScanReport {
    pub frames_opened: u64,
    /// Frames skipped because their keys refused access; coverage is incomplete.
    pub frames_refused: u64,
    pub rows_scored: u64,
    pub rows_dropped_dead: u64,
}

/// Score a space exactly with the live lane's cosine, by reading its frames.
///
/// Returns live hits at or above `threshold`, highest first, truncated to
/// `top_k`. Equal scores break on ascending row id, including signed zero.
/// NaN scores never qualify. Zero magnitudes and norm products at or below
/// `f32::EPSILON` score zero, as in the live lane. All frames are scored even
/// when `top_k` is zero.
pub fn exact_scan<S: FrameSource, L: Liveness>(
    source: &S,
    liveness: &L,
    query: &[f32; VECTOR_DIM],
    threshold: f32,
    top_k: usize,
) -> Result<(Vec<(u128, f32)>, ScanReport), ScanError> {
    let mut report = ScanReport::default();
    let mut hits = Vec::new();
    let query_norm = l2_norm(query);
    let frames = source
        .frames()
        .map_err(|source| ScanError::EnumerateFrames {
            source: Box::new(source),
        })?;
    for (segment, frame_offset) in frames {
        let Some(body) = open_frame(source, segment, frame_offset, &mut report)? else {
            continue;
        };
        let frame = ScoringFrame::parse(&body).map_err(|source| ScanError::FrameBody {
            segment,
            frame_offset,
            source,
        })?;
        for row_index in 0..frame.row_ids.len() {
            let (row_id, score) = frame
                .score(row_index, query, query_norm)
                .expect("validated frame contains every enumerated row");
            report.rows_scored = report.rows_scored.saturating_add(1);
            if !liveness.is_live(row_id) {
                report.rows_dropped_dead = report.rows_dropped_dead.saturating_add(1);
            } else if score >= threshold {
                hits.push((row_id, score));
            }
        }
    }
    Ok((rank(hits, top_k), report))
}

/// Rescore a shortlist with the live lane's cosine, opening each needed frame once.
///
/// Only requested rows are scored. Memory ids group pointers; returned row
/// ids come from the sealed body. Repeated pointers retain every requested
/// occurrence. Live hits at or above `threshold` use the same ordering as
/// [`exact_scan`]. NaN scores never qualify. All requested occurrences are
/// scored even when `top_k` is zero.
pub fn rescore<S: FrameSource, L: Liveness>(
    source: &S,
    liveness: &L,
    pointers: &[(u128, VectorPointer)],
    query: &[f32; VECTOR_DIM],
    threshold: f32,
    top_k: usize,
) -> Result<(Vec<(u128, f32)>, ScanReport), ScanError> {
    let mut report = ScanReport::default();
    let mut hits = Vec::new();
    let query_norm = l2_norm(query);
    for fetch in group_by_frame(pointers) {
        let Some(body) = open_frame(source, fetch.segment, fetch.frame_offset, &mut report)? else {
            continue;
        };
        let frame = ScoringFrame::parse(&body).map_err(|source| ScanError::FrameBody {
            segment: fetch.segment,
            frame_offset: fetch.frame_offset,
            source,
        })?;
        for (_, row_index) in fetch.rows {
            let (row_id, score) = frame
                .score(usize::from(row_index), query, query_norm)
                .ok_or(ScanError::RowOutOfBounds {
                    segment: fetch.segment,
                    frame_offset: fetch.frame_offset,
                    row_index,
                    rows: frame.row_ids.len(),
                })?;
            report.rows_scored = report.rows_scored.saturating_add(1);
            if !liveness.is_live(row_id) {
                report.rows_dropped_dead = report.rows_dropped_dead.saturating_add(1);
            } else if score >= threshold {
                hits.push((row_id, score));
            }
        }
    }
    Ok((rank(hits, top_k), report))
}

fn open_frame<S: FrameSource>(
    source: &S,
    segment: u64,
    frame_offset: u64,
    report: &mut ScanReport,
) -> Result<Option<Vec<u8>>, ScanError> {
    match source.open_frame(segment, frame_offset) {
        Ok(body) => {
            report.frames_opened = report.frames_opened.saturating_add(1);
            Ok(Some(body))
        }
        Err(error) if source.is_key_refusal(&error) => {
            report.frames_refused = report.frames_refused.saturating_add(1);
            Ok(None)
        }
        Err(source) => Err(ScanError::OpenFrame {
            segment,
            frame_offset,
            source: Box::new(source),
        }),
    }
}

/// Validated row identities and bytes; only a scored vector is decoded onto the stack.
struct ScoringFrame<'a> {
    row_ids: Vec<u128>,
    vectors: &'a [u8],
}

impl<'a> ScoringFrame<'a> {
    fn parse(body: &'a [u8]) -> Result<Self, FrameError> {
        let row_ids = row_ids(body)?;
        let vectors_at =
            BODY_PREFIX_BYTES.saturating_add(row_ids.len().saturating_mul(ROW_ID_BYTES));
        Ok(Self {
            row_ids,
            vectors: &body[vectors_at..],
        })
    }

    #[must_use]
    fn score(
        &self,
        row_index: usize,
        query: &[f32; VECTOR_DIM],
        query_norm: f32,
    ) -> Option<(u128, f32)> {
        let row_id = *self.row_ids.get(row_index)?;
        let at = row_index.checked_mul(VECTOR_BYTES)?;
        let vector = self.vectors.get(at..at.checked_add(VECTOR_BYTES)?)?;
        let (lanes, _) = vector.as_chunks::<4>();
        let decoded = std::array::from_fn(|lane| f32::from_le_bytes(lanes[lane]));
        Some((row_id, cosine_prenorm(query, query_norm, &decoded)))
    }
}

/// Matches the live lane's eight-wide query norm reduction.
fn l2_norm(vector: &[f32; VECTOR_DIM]) -> f32 {
    let mut squares = wide::f32x8::ZERO;
    for chunk in vector.as_chunks::<8>().0 {
        let lanes = wide::f32x8::from(*chunk);
        squares += lanes * lanes;
    }
    squares.reduce_add().sqrt()
}

#[must_use]
fn rank(mut hits: Vec<(u128, f32)>, top_k: usize) -> Vec<(u128, f32)> {
    hits.sort_unstable_by(|left, right| {
        let score_order = if left.1 == right.1 {
            std::cmp::Ordering::Equal
        } else {
            right.1.total_cmp(&left.1)
        };
        score_order.then_with(|| left.0.cmp(&right.0))
    });
    hits.truncate(top_k);
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_metadata::tables::vector_pointer::SealedUnder;
    use brain_storage::frames::{body_bytes, encode_body};
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet};

    #[derive(Default)]
    struct MemoryFrames {
        bodies: BTreeMap<(u64, u64), Vec<u8>>,
        append_order: Vec<(u64, u64)>,
        opened: RefCell<Vec<(u64, u64)>>,
        refused: BTreeSet<(u64, u64)>,
    }

    impl MemoryFrames {
        fn append(&mut self, segment: u64, offset: u64, rows: &[(u128, [f32; VECTOR_DIM])]) {
            self.append_order.push((segment, offset));
            assert!(self
                .bodies
                .insert((segment, offset), encode_body(rows).unwrap())
                .is_none());
        }
    }

    impl FrameSource for MemoryFrames {
        type Error = std::io::Error;

        fn open_frame(&self, segment: u64, frame_offset: u64) -> Result<Vec<u8>, Self::Error> {
            self.opened.borrow_mut().push((segment, frame_offset));
            if self.refused.contains(&(segment, frame_offset)) {
                return Err(std::io::ErrorKind::PermissionDenied.into());
            }
            self.bodies
                .get(&(segment, frame_offset))
                .cloned()
                .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))
        }

        fn is_key_refusal(&self, error: &Self::Error) -> bool {
            error.kind() == std::io::ErrorKind::PermissionDenied
        }

        fn frames(&self) -> Result<Vec<(u64, u64)>, Self::Error> {
            Ok(self.append_order.clone())
        }
    }

    #[derive(Default)]
    struct LiveRows {
        dead: BTreeSet<u128>,
        checked: RefCell<Vec<u128>>,
    }

    impl Liveness for LiveRows {
        fn is_live(&self, row_id: u128) -> bool {
            self.checked.borrow_mut().push(row_id);
            !self.dead.contains(&row_id)
        }
    }

    fn vector(first: f32, second: f32) -> [f32; VECTOR_DIM] {
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = first;
        vector[1] = second;
        vector
    }

    fn pointer(segment: u64, frame_offset: u64, row_index: u16) -> VectorPointer {
        VectorPointer::new(segment, frame_offset, row_index, SealedUnder::Subject).unwrap()
    }

    fn three_frames() -> MemoryFrames {
        let mut source = MemoryFrames::default();
        source.append(
            0,
            0,
            &[
                (1, vector(1.0, 2.0)),
                (2, vector(2.0, 3.0)),
                (3, vector(3.0, 4.0)),
                (4, vector(4.0, 5.0)),
            ],
        );
        source.append(
            0,
            20_000,
            &[
                (5, vector(5.0, 6.0)),
                (6, vector(6.0, 7.0)),
                (7, vector(7.0, 8.0)),
                (8, vector(8.0, 9.0)),
            ],
        );
        source.append(
            1,
            0,
            &[
                (9, vector(9.0, 10.0)),
                (10, vector(10.0, 11.0)),
                (11, vector(11.0, 12.0)),
                (12, vector(12.0, 13.0)),
            ],
        );
        source
    }

    fn expected_hits(query: &[f32; VECTOR_DIM], ids: &[u128]) -> Vec<(u128, f32)> {
        ids.iter()
            .map(|&id| {
                let stored = vector(id as f32, id as f32 + 1.0);
                (id, cosine_prenorm(query, l2_norm(query), &stored))
            })
            .collect()
    }

    #[test]
    fn both_lanes_match_live_cosine_for_non_unit_and_degenerate_vectors() {
        let mut source = MemoryFrames::default();
        let query = vector(3.0, 4.0);
        let rows = [
            (1, vector(30.0, 0.0)),
            (2, vector(0.3, 0.4)),
            (3, vector(-6.0, -8.0)),
            (4, vector(0.0, 0.0)),
            (5, [1.0; VECTOR_DIM]),
            (6, vector(1e-10, 0.0)),
        ];
        source.append(0, 0, &rows);
        let pointers: Vec<_> = (0..rows.len())
            .map(|row| (u128::MAX, pointer(0, 0, row as u16)))
            .collect();
        // Absolute 1e-6 allows f32 norm-reduction rounding against a f64 norm.
        // It is far below the 0.4 cosine gap that reverses the raw-dot ranking.
        const TOLERANCE: f32 = 1e-6;
        let dense_query = std::array::from_fn(|lane| (lane as f32 % 19.0 - 9.0) * 0.07);
        for cue in [query, dense_query, [0.0; VECTOR_DIM]] {
            let norm = cue
                .iter()
                .map(|&lane| f64::from(lane).powi(2))
                .sum::<f64>()
                .sqrt() as f32;
            for result in [
                exact_scan(&source, &LiveRows::default(), &cue, f32::NEG_INFINITY, 6),
                rescore(
                    &source,
                    &LiveRows::default(),
                    &pointers,
                    &cue,
                    f32::NEG_INFINITY,
                    6,
                ),
            ] {
                let (hits, report) = result.unwrap();
                assert_eq!(hits.len(), rows.len());
                assert_eq!(report.rows_scored, rows.len() as u64);
                for &(id, score) in &hits {
                    let stored = &rows.iter().find(|(row_id, _)| *row_id == id).unwrap().1;
                    let live = cosine_prenorm(&cue, norm, stored);
                    assert!(
                        (score - live).abs() <= TOLERANCE,
                        "row {id}: {score} vs {live}",
                    );
                }
                if cue == query {
                    assert_eq!(
                        hits.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
                        vec![2, 1, 5, 4, 6, 3],
                    );
                    assert!((hits[0].1 - 1.0).abs() <= TOLERANCE);
                    assert!((hits[1].1 - 0.6).abs() <= TOLERANCE);
                }
            }
        }
    }

    #[test]
    fn exact_scores_twelve_rows_and_reports_complete_coverage() {
        let source = three_frames();
        let liveness = LiveRows::default();
        let query = vector(2.0, 3.0);
        let (hits, report) = exact_scan(&source, &liveness, &query, f32::NEG_INFINITY, 12).unwrap();
        assert_eq!(
            hits,
            expected_hits(&query, &[2, 3, 4, 5, 6, 1, 7, 8, 9, 10, 11, 12]),
        );
        assert_eq!(
            report,
            ScanReport {
                frames_opened: 3,
                frames_refused: 0,
                rows_scored: 12,
                rows_dropped_dead: 0,
            },
        );
        assert_eq!(*source.opened.borrow(), source.append_order);
        assert_eq!(*liveness.checked.borrow(), (1..=12).collect::<Vec<u128>>());
    }

    #[test]
    fn scores_use_every_vector_lane() {
        let mut source = MemoryFrames::default();
        let mut stored = [1.0; VECTOR_DIM];
        stored[VECTOR_DIM.saturating_sub(1)] = 3.0;
        source.append(0, 0, &[(77, stored)]);
        let query = [2.0; VECTOR_DIM];
        let (hits, _) = exact_scan(&source, &LiveRows::default(), &query, 0.0, 1).unwrap();
        let expected = 2052.0 / (l2_norm(&query) * l2_norm(&stored));
        assert!((hits[0].1 - expected).abs() <= 1e-6);
        assert_eq!(hits[0].0, 77);
        let (rescored, report) = rescore(
            &source,
            &LiveRows::default(),
            &[(u128::MAX, pointer(0, 0, 0))],
            &query,
            0.0,
            1,
        )
        .unwrap();
        assert_eq!(rescored, hits);
        assert_eq!(report.rows_scored, 1);
    }

    #[test]
    fn ties_break_on_ascending_row_id_across_frames() {
        let mut source = MemoryFrames::default();
        source.append(0, 0, &[(90, vector(4.0, 0.0)), (8, vector(7.0, 0.0))]);
        source.append(1, 0, &[(2, vector(4.0, 0.0)), (1, vector(1.0, 0.0))]);
        let (hits, _) =
            exact_scan(&source, &LiveRows::default(), &vector(1.0, 0.0), 0.0, 4).unwrap();
        assert_eq!(hits, vec![(1, 1.0), (2, 1.0), (8, 1.0), (90, 1.0)]);
    }

    #[test]
    fn both_scan_lanes_rank_and_filter_full_width_row_ids() {
        let first = 1u128;
        let second = first | (1u128 << 64);
        let mut source = MemoryFrames::default();
        source.append(
            0,
            0,
            &[
                (second, vector(3.0, 4.0)),
                (first, vector(3.0, 4.0)),
                (u128::MAX, vector(9.0, 0.0)),
            ],
        );
        let pointers = [
            (second, pointer(0, 0, 0)),
            (first, pointer(0, 0, 1)),
            (u128::MAX, pointer(0, 0, 2)),
        ];
        let query = vector(1.0, 0.0);
        for dead in [None, Some(second)] {
            let liveness = LiveRows {
                dead: dead.into_iter().collect(),
                ..LiveRows::default()
            };
            let expected = if dead.is_some() {
                vec![(u128::MAX, 1.0), (first, 0.6)]
            } else {
                vec![(u128::MAX, 1.0), (first, 0.6), (second, 0.6)]
            };
            let (hits, report) = exact_scan(&source, &liveness, &query, 0.0, 3).unwrap();
            assert_eq!(hits, expected);
            assert_eq!((report.frames_opened, report.rows_scored), (1, 3));
            assert_eq!(report.rows_dropped_dead, u64::from(dead.is_some()));
            assert_eq!(*liveness.checked.borrow(), vec![second, first, u128::MAX]);

            liveness.checked.borrow_mut().clear();
            let (hits, report) = rescore(&source, &liveness, &pointers, &query, 0.0, 3).unwrap();
            assert_eq!(hits, expected);
            assert_eq!((report.frames_opened, report.rows_scored), (1, 3));
            assert_eq!(report.rows_dropped_dead, u64::from(dead.is_some()));
            assert_eq!(*liveness.checked.borrow(), vec![second, first, u128::MAX]);
        }
    }

    #[test]
    fn threshold_is_inclusive_and_truncation_keeps_the_highest_rows() {
        let source = three_frames();
        let query = vector(2.0, 3.0);
        let threshold = expected_hits(&query, &[4])[0].1;
        let (filtered, report) =
            exact_scan(&source, &LiveRows::default(), &query, threshold, 12).unwrap();
        assert_eq!(filtered, expected_hits(&query, &[2, 3, 4]));
        assert_eq!(report.rows_scored, 12);
        let pointers: Vec<_> = source
            .append_order
            .iter()
            .flat_map(|&(segment, offset)| {
                (0_u16..4).map(move |row_index| {
                    (u128::from(row_index), pointer(segment, offset, row_index))
                })
            })
            .collect();
        let (rescored, report) = rescore(
            &source,
            &LiveRows::default(),
            &pointers,
            &query,
            threshold,
            12,
        )
        .unwrap();
        assert_eq!(rescored, filtered);
        assert_eq!(report.rows_scored, 12);
        let (limited, _) = exact_scan(&source, &LiveRows::default(), &query, 0.0, 2).unwrap();
        assert_eq!(limited, expected_hits(&query, &[2, 3]));
    }

    #[test]
    fn dead_rows_are_counted_before_top_k_without_leaving_a_gap() {
        let source = three_frames();
        let liveness = LiveRows {
            dead: BTreeSet::from([1, 12]),
            ..LiveRows::default()
        };
        let (hits, report) = exact_scan(&source, &liveness, &vector(2.0, 3.0), 0.99, 2).unwrap();
        assert_eq!(hits, expected_hits(&vector(2.0, 3.0), &[2, 3]));
        assert_eq!(hits.len(), 2);
        assert_eq!(report.rows_scored, 12);
        assert_eq!(report.rows_dropped_dead, 2);
        assert_eq!(*liveness.checked.borrow(), (1..=12).collect::<Vec<u128>>());
    }

    #[test]
    fn four_shortlisted_rows_open_one_frame_instead_of_twelve() {
        let mut source = MemoryFrames::default();
        for segment in 0_u64..12 {
            source.append(
                segment,
                0,
                &[
                    (
                        u128::from(segment).saturating_mul(10).saturating_add(1),
                        vector(1.0, 15.0_f32.sqrt()),
                    ),
                    (
                        u128::from(segment).saturating_mul(10).saturating_add(2),
                        vector(4.0, 0.0),
                    ),
                    (
                        u128::from(segment).saturating_mul(10).saturating_add(3),
                        vector(3.0, 7.0_f32.sqrt()),
                    ),
                    (
                        u128::from(segment).saturating_mul(10).saturating_add(4),
                        vector(2.0, 12.0_f32.sqrt()),
                    ),
                    (
                        u128::from(segment).saturating_mul(10).saturating_add(5),
                        vector(99.0, 0.0),
                    ),
                ],
            );
        }
        let pointers = [
            (u128::MAX, pointer(7, 0, 3)),
            (10, pointer(7, 0, 0)),
            (20, pointer(7, 0, 2)),
            (30, pointer(7, 0, 1)),
        ];
        let query = vector(2.0, 0.0);
        for (threshold, expected) in [
            (
                f32::NEG_INFINITY,
                vec![(72, 1.0), (73, 0.75), (74, 0.5), (71, 0.25)],
            ),
            (0.5, vec![(72, 1.0), (73, 0.75), (74, 0.5)]),
        ] {
            source.opened.borrow_mut().clear();
            let liveness = LiveRows::default();
            let (hits, shortlist_report) =
                rescore(&source, &liveness, &pointers, &query, threshold, 4).unwrap();
            assert_eq!(hits, expected);
            assert_eq!(shortlist_report.frames_opened, 1);
            assert_eq!(shortlist_report.rows_scored, 4);
            assert_eq!(shortlist_report.rows_dropped_dead, 0);
            assert_eq!(*source.opened.borrow(), vec![(7, 0)]);
            assert_eq!(*liveness.checked.borrow(), vec![71, 72, 73, 74]);

            source.opened.borrow_mut().clear();
            let (exact_hits, exact_report) =
                exact_scan(&source, &LiveRows::default(), &query, threshold, usize::MAX).unwrap();
            assert_eq!(exact_report.frames_opened, 12);
            assert_eq!(exact_report.rows_scored, 60);
            assert_eq!(*source.opened.borrow(), source.append_order);
            assert_eq!(
                exact_report.frames_opened,
                shortlist_report.frames_opened.saturating_mul(12),
            );
            let from_same_frame: Vec<_> = exact_hits
                .into_iter()
                .filter(|(row_id, _)| (71..=74).contains(row_id))
                .collect();
            assert_eq!(hits, from_same_frame);
        }
    }

    #[test]
    fn rescore_checks_only_requested_rows_and_refills_after_erasure() {
        let source = three_frames();
        let liveness = LiveRows {
            dead: BTreeSet::from([12]),
            ..LiveRows::default()
        };
        let pointers = [
            (1, pointer(1, 0, 3)),
            (2, pointer(0, 0, 0)),
            (3, pointer(1, 0, 1)),
            (4, pointer(1, 0, 2)),
        ];
        let (hits, report) = rescore(
            &source,
            &liveness,
            &pointers,
            &vector(2.0, 3.0),
            f32::NEG_INFINITY,
            2,
        )
        .unwrap();
        assert_eq!(hits, expected_hits(&vector(2.0, 3.0), &[1, 10]));
        assert_eq!(hits.len(), 2);
        assert_eq!(report.frames_opened, 2);
        assert_eq!(report.rows_scored, 4);
        assert_eq!(report.rows_dropped_dead, 1);
        assert_eq!(*source.opened.borrow(), vec![(0, 0), (1, 0)]);
        assert_eq!(*liveness.checked.borrow(), vec![1, 10, 11, 12]);
    }

    #[test]
    fn repeated_shortlist_occurrences_share_one_open() {
        let source = three_frames();
        let liveness = LiveRows::default();
        let pointers = [(1, pointer(0, 0, 1)), (2, pointer(0, 0, 1))];
        let (hits, report) = rescore(
            &source,
            &liveness,
            &pointers,
            &vector(2.0, 3.0),
            f32::NEG_INFINITY,
            2,
        )
        .unwrap();
        assert_eq!(hits, expected_hits(&vector(2.0, 3.0), &[2, 2]));
        assert_eq!(report.frames_opened, 1);
        assert_eq!(report.rows_scored, 2);
        assert_eq!(*liveness.checked.borrow(), vec![2, 2]);
    }

    #[test]
    fn empty_space_and_empty_shortlist_open_nothing() {
        let source = MemoryFrames::default();
        let liveness = LiveRows::default();
        let query = vector(1.0, 0.0);
        let expected = (Vec::new(), ScanReport::default());
        assert_eq!(
            exact_scan(&source, &liveness, &query, 0.0, 10).unwrap(),
            expected,
        );
        assert_eq!(
            rescore(&source, &liveness, &[], &query, 0.0, 10).unwrap(),
            expected,
        );
        assert!(source.opened.borrow().is_empty());
        assert!(liveness.checked.borrow().is_empty());
        let populated = three_frames();
        assert_eq!(
            rescore(&populated, &liveness, &[], &query, 0.0, 10).unwrap(),
            expected,
        );
        assert!(populated.opened.borrow().is_empty());
    }

    #[test]
    fn zero_top_k_still_accounts_for_scored_rows() {
        let source = three_frames();
        let query = vector(1.0, 0.0);
        let (hits, report) = exact_scan(&source, &LiveRows::default(), &query, 0.0, 0).unwrap();
        assert_eq!(hits, Vec::<(u128, f32)>::new());
        assert_eq!((report.frames_opened, report.rows_scored), (3, 12));
        let (hits, report) = rescore(
            &source,
            &LiveRows::default(),
            &[(1, pointer(0, 0, 0))],
            &query,
            0.0,
            0,
        )
        .unwrap();
        assert_eq!(hits, Vec::<(u128, f32)>::new());
        assert_eq!((report.frames_opened, report.rows_scored), (1, 1));
    }

    #[test]
    fn malformed_bodies_name_the_frame_in_both_lanes() {
        for (body, expected) in [
            (vec![0], FrameError::NoHeader(1)),
            (
                vec![1, 0],
                FrameError::Truncated {
                    found: 2,
                    rows: 1,
                    needed: body_bytes(1),
                },
            ),
        ] {
            let mut source = MemoryFrames::default();
            source.append_order.push((9, 123));
            source.bodies.insert((9, 123), body);
            let query = vector(1.0, 0.0);
            for result in [
                exact_scan(&source, &LiveRows::default(), &query, 0.0, 10),
                rescore(
                    &source,
                    &LiveRows::default(),
                    &[(1, pointer(9, 123, 0))],
                    &query,
                    0.0,
                    10,
                ),
            ] {
                let error = result.unwrap_err();
                assert!(error.to_string().contains("segment 9 at offset 123"));
                match error {
                    ScanError::FrameBody {
                        segment,
                        frame_offset,
                        source,
                    } => {
                        assert_eq!((segment, frame_offset), (9, 123));
                        assert_eq!(source, expected);
                    }
                    other => panic!("expected a malformed frame, found {other:?}"),
                }
            }
        }
    }

    #[test]
    fn an_absent_shortlisted_row_is_refused_with_frame_and_row_counts() {
        let source = three_frames();
        let error = rescore(
            &source,
            &LiveRows::default(),
            &[(1, pointer(1, 0, 4))],
            &vector(1.0, 0.0),
            0.0,
            1,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            ScanError::RowOutOfBounds {
                segment: 1,
                frame_offset: 0,
                row_index: 4,
                rows: 4,
            }
        ));
    }

    #[test]
    fn opening_a_missing_frame_names_its_address() {
        let mut source = MemoryFrames::default();
        source.append_order.push((99, 456));
        let query = vector(1.0, 0.0);
        for result in [
            exact_scan(&source, &LiveRows::default(), &query, 0.0, 1),
            rescore(
                &source,
                &LiveRows::default(),
                &[(1, pointer(99, 456, 0))],
                &query,
                0.0,
                1,
            ),
        ] {
            match result.unwrap_err() {
                ScanError::OpenFrame {
                    segment,
                    frame_offset,
                    source,
                } => {
                    assert_eq!((segment, frame_offset), (99, 456));
                    assert_eq!(
                        source.downcast_ref::<std::io::Error>().unwrap().kind(),
                        std::io::ErrorKind::NotFound,
                    );
                }
                other => panic!("expected an unavailable frame, found {other:?}"),
            }
        }
    }

    #[test]
    fn refused_subject_frames_leave_other_subjects_searchable_in_both_lanes() {
        let mut source = three_frames();
        source.refused.insert((0, 20_000));
        let query = vector(1.0, 0.0);
        let pointers: Vec<_> = source
            .append_order
            .iter()
            .flat_map(|&(segment, offset)| {
                (0_u16..4).map(move |row| (u128::from(row), pointer(segment, offset, row)))
            })
            .collect();
        for shortlist in [false, true] {
            source.opened.borrow_mut().clear();
            let liveness = LiveRows::default();
            let (hits, report) = if shortlist {
                rescore(&source, &liveness, &pointers, &query, 0.0, 12)
            } else {
                exact_scan(&source, &liveness, &query, 0.0, 12)
            }
            .unwrap();
            assert_eq!(hits.len(), 8);
            assert_eq!(
                report,
                ScanReport {
                    frames_opened: 2,
                    frames_refused: 1,
                    rows_scored: 8,
                    rows_dropped_dead: 0,
                },
            );
            assert!(hits.iter().all(|(id, _)| !(5..=8).contains(id)));
            assert_eq!(*liveness.checked.borrow(), vec![1, 2, 3, 4, 9, 10, 11, 12]);
            assert_eq!(source.opened.borrow().len(), 3);
        }
    }

    #[test]
    fn all_frames_refused_is_distinct_from_an_empty_space() {
        let mut source = three_frames();
        source.refused.extend(source.append_order.iter().copied());
        let query = vector(1.0, 0.0);
        let pointers: Vec<_> = source
            .append_order
            .iter()
            .map(|&(segment, offset)| (1, pointer(segment, offset, 0)))
            .collect();
        for result in [
            exact_scan(&source, &LiveRows::default(), &query, 0.0, 0),
            rescore(&source, &LiveRows::default(), &pointers, &query, 0.0, 0),
        ] {
            let (hits, report) = result.unwrap();
            assert!(hits.is_empty());
            assert_eq!(report.frames_refused, 3);
            assert_eq!(report.frames_opened, 0);
            assert_eq!(report.rows_scored, 0);
        }
    }

    #[test]
    fn enumeration_failure_preserves_the_source_error() {
        struct UnavailableFrames;

        impl FrameSource for UnavailableFrames {
            type Error = std::io::Error;

            fn open_frame(&self, _: u64, _: u64) -> Result<Vec<u8>, Self::Error> {
                panic!("an unavailable frame list cannot open frames")
            }

            fn frames(&self) -> Result<Vec<(u64, u64)>, Self::Error> {
                Err(std::io::ErrorKind::PermissionDenied.into())
            }
        }

        let liveness = LiveRows::default();
        let error =
            exact_scan(&UnavailableFrames, &liveness, &vector(1.0, 0.0), 0.0, 1).unwrap_err();
        match error {
            ScanError::EnumerateFrames { source } => assert_eq!(
                source.downcast_ref::<std::io::Error>().unwrap().kind(),
                std::io::ErrorKind::PermissionDenied,
            ),
            other => panic!("expected unavailable frame enumeration, found {other:?}"),
        }
        assert!(liveness.checked.borrow().is_empty());
    }

    #[test]
    fn nan_scores_never_qualify_and_signed_zero_scores_tie_by_row_id() {
        let mut source = MemoryFrames::default();
        source.append(
            0,
            0,
            &[
                (9, vector(0.0, 0.0)),
                (2, vector(-0.0, 0.0)),
                (1, vector(f32::NAN, 0.0)),
            ],
        );
        let query = vector(1.0, 0.0);
        let (hits, report) =
            exact_scan(&source, &LiveRows::default(), &query, f32::NEG_INFINITY, 3).unwrap();
        assert_eq!(hits, vec![(2, 0.0), (9, 0.0)]);
        assert_eq!(report.rows_scored, 3);
        let (rescored, report) = rescore(
            &source,
            &LiveRows::default(),
            &[
                (1, pointer(0, 0, 0)),
                (2, pointer(0, 0, 1)),
                (3, pointer(0, 0, 2)),
            ],
            &query,
            f32::NEG_INFINITY,
            3,
        )
        .unwrap();
        assert_eq!(rescored, hits);
        assert_eq!(report.rows_scored, 3);
        assert_eq!(
            rank(vec![(9, 0.0), (2, -0.0)], 2),
            vec![(2, -0.0), (9, 0.0)],
        );
    }
}
