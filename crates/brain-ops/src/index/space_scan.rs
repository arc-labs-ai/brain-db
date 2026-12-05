//! Score caller-selected rows from frames opened under explicit sealing identities.
//!
//! Pointers determine coverage. Returned row identities come from the authenticated
//! frame body. Absent segments name the rows requiring fresh pointers; key refusals
//! and other unreadable frames are counted and skipped.

use std::collections::BTreeMap;

use brain_core::VECTOR_DIM;
use brain_metadata::frame_crypto::FrameCryptoError;
use brain_metadata::tables::vector_pointer::{group_by_frame, SealedUnder, VectorPointer};
use brain_storage::frames::writer::FrameKey;
use brain_storage::frames::{row_ids, FrameError, BODY_PREFIX_BYTES, ROW_ID_BYTES, VECTOR_BYTES};

use super::semantic_retriever::cosine_prenorm;

/// A failed frame read, invalid body, or inconsistent row placement or key.
#[derive(Debug, thiserror::Error)]
pub enum ScanError {
    #[error(transparent)]
    Payload(#[from] brain_metadata::tables::memory_payload::MemoryPayloadError),
    #[error("cannot open frame in segment {segment} at offset {frame_offset}: {source}")]
    OpenFrame {
        segment: u64,
        frame_offset: u64,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("memory {memory_id} has a {sealed_under:?} pointer but frame key {key:?}")]
    PointerKeyMismatch {
        memory_id: u128,
        sealed_under: SealedUnder,
        key: FrameKey,
    },
    #[error(
        "frame in segment {segment} at offset {frame_offset} names conflicting \
         keys {expected:?} and {found:?}"
    )]
    ConflictingFrameKeys {
        segment: u64,
        frame_offset: u64,
        expected: FrameKey,
        found: FrameKey,
    },
}

/// Authentication either yields a body or a typed refusal; read errors stay errors.
#[derive(Debug)]
pub enum FrameRead {
    Opened(Vec<u8>),
    Refused(FrameCryptoError),
    /// The segment pathname is absent; its requested rows require fresh pointers.
    AbsentSegment,
}

/// Rows removed by FORGET or erasure can remain in frames until compaction.
pub trait Liveness {
    /// Whether this row is still answerable. Called once per scored row
    /// occurrence, including rows below the threshold or outside `top_k`.
    #[must_use]
    fn is_live(&self, row_id: u128) -> bool;
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScanReport {
    pub frames_opened: u64,
    /// Requested (memory id, segment) pairs whose segment pathname was absent.
    /// These rows require a fresh pointer read before recall can complete.
    pub absent_segment_rows: Vec<(u128, u64)>,
    /// Rows scored normally after refreshing a pointer displaced by reclamation.
    /// This is expected reclamation work, not a fault count.
    pub rows_retried_after_reclamation: u64,
    /// Frames skipped because their keys refused or their bytes were unreadable.
    pub frames_refused: u64,
    /// Rows a pointer named that its frame does not hold.
    ///
    /// The row is skipped: its memory is absent from the answer and no error
    /// is raised, because one stale pointer must not fail a whole space's
    /// scan. A non-zero count means redb and the frame file disagree, which is
    /// not a condition normal operation produces.
    pub rows_absent: u64,
    pub rows_scored: u64,
    pub rows_dropped_dead: u64,
}

/// Rescore caller-selected rows with the live lane's cosine, opening each frame once.
///
/// Each tuple supplies a memory id, its stored placement, and its sealing identity.
/// Key variants must match pointers, and all requests for one frame must name the
/// same key. These checks finish before any frame is opened. The opener receives
/// that key and must authenticate the body before returning it.
///
/// Only requested rows are scored. Returned ids come from the sealed body.
/// Repeated pointers retain every occurrence. Live hits at or above `threshold`
/// rank highest first, truncated to `top_k`; equal scores, including signed zero,
/// break on ascending row id. NaN scores never qualify. Zero magnitudes and norm
/// products at or below `f32::EPSILON` score zero, as in the live lane. Every
/// requested occurrence in an openable frame is scored even when `top_k` is zero.
pub fn rescore<F, L: Liveness>(
    mut open_frame: F,
    liveness: &L,
    pointers: &[(u128, VectorPointer, FrameKey)],
    query: &[f32; VECTOR_DIM],
    threshold: f32,
    top_k: usize,
) -> Result<(Vec<(u128, f32)>, ScanReport), ScanError>
where
    F: FnMut(u64, u64, FrameKey) -> Result<FrameRead, ScanError>,
{
    let mut keys = BTreeMap::new();
    let mut placements = Vec::with_capacity(pointers.len());
    for &(memory_id, pointer, key) in pointers {
        if (pointer.sealed_under == SealedUnder::Subject) != key.subject.is_some() {
            return Err(ScanError::PointerKeyMismatch {
                memory_id,
                sealed_under: pointer.sealed_under,
                key,
            });
        }
        let address = (pointer.segment, pointer.frame_offset);
        if let Some(expected) = keys.insert(address, key) {
            if expected != key {
                return Err(ScanError::ConflictingFrameKeys {
                    segment: pointer.segment,
                    frame_offset: pointer.frame_offset,
                    expected,
                    found: key,
                });
            }
        }
        placements.push((memory_id, pointer));
    }
    let mut report = ScanReport::default();
    let mut hits = Vec::new();
    let query_norm = l2_norm(query);
    for fetch in group_by_frame(&placements) {
        let key = keys[&(fetch.segment, fetch.frame_offset)];
        let opened = match open_frame(fetch.segment, fetch.frame_offset, key) {
            Ok(opened) => opened,
            Err(error) => {
                tracing::warn!(%error, "vector frame is unreachable; skipping its rows");
                report.frames_refused = report.frames_refused.saturating_add(1);
                continue;
            }
        };
        let body = match opened {
            FrameRead::Opened(body) => {
                report.frames_opened = report.frames_opened.saturating_add(1);
                body
            }
            FrameRead::AbsentSegment => {
                report
                    .absent_segment_rows
                    .extend(fetch.rows.iter().map(|(id, _)| (*id, fetch.segment)));
                continue;
            }
            FrameRead::Refused(_) => {
                report.frames_refused = report.frames_refused.saturating_add(1);
                continue;
            }
        };
        let frame = match ScoringFrame::parse(&body) {
            Ok(frame) => frame,
            Err(error) => {
                tracing::warn!(%error, "vector frame body is unreadable; skipping its rows");
                report.frames_refused = report.frames_refused.saturating_add(1);
                continue;
            }
        };
        for (_, row_index) in fetch.rows {
            let Some((row_id, score)) = frame.score(usize::from(row_index), query, query_norm)
            else {
                tracing::warn!(row_index, "vector pointer names no frame row; skipping");
                report.rows_absent = report.rows_absent.saturating_add(1);
                continue;
            };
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
    use std::cell::RefCell;
    use std::collections::BTreeSet;

    use brain_core::{SpaceId, SubjectId};
    use brain_storage::frames::encode_body;

    use super::*;

    const KEY: FrameKey = FrameKey {
        space: SpaceId(uuid::Uuid::from_bytes([1; 16])),
        subject: Some(SubjectId::from_bytes([2; 16])),
    };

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

    fn request(
        memory_id: u128,
        segment: u64,
        offset: u64,
        row: u16,
    ) -> (u128, VectorPointer, FrameKey) {
        (
            memory_id,
            VectorPointer::new(segment, offset, row, SealedUnder::Subject).unwrap(),
            KEY,
        )
    }

    #[test]
    fn scoring_matches_live_cosine_for_non_unit_dense_and_degenerate_vectors() {
        let rows = [
            (1, vector(30.0, 0.0)),
            (2, vector(0.3, 0.4)),
            (3, vector(-6.0, -8.0)),
            (4, vector(0.0, 0.0)),
            (5, [1.0; VECTOR_DIM]),
            (6, vector(1e-10, 0.0)),
        ];
        let body = encode_body(&rows).unwrap();
        let pointers: Vec<_> = (0..rows.len())
            .map(|row| request(u128::MAX, 7, 123, row as u16))
            .collect();
        let query = vector(3.0, 4.0);
        let dense_query = std::array::from_fn(|lane| (lane as f32 % 19.0 - 9.0) * 0.07);
        for cue in [query, dense_query, [0.0; VECTOR_DIM]] {
            let (hits, report) = rescore(
                |segment, offset, key| {
                    assert_eq!((segment, offset, key), (7, 123, KEY));
                    Ok(FrameRead::Opened(body.clone()))
                },
                &LiveRows::default(),
                &pointers,
                &cue,
                f32::NEG_INFINITY,
                rows.len(),
            )
            .unwrap();
            assert_eq!(hits.len(), rows.len());
            assert_eq!(report.rows_scored, rows.len() as u64);
            let norm = cue
                .iter()
                .map(|&lane| f64::from(lane).powi(2))
                .sum::<f64>()
                .sqrt();
            for &(id, score) in &hits {
                let stored = &rows.iter().find(|(row_id, _)| *row_id == id).unwrap().1;
                assert!((score - cosine_prenorm(&cue, norm as f32, stored)).abs() <= 1e-6);
            }
            if cue == query {
                assert_eq!(
                    hits.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
                    vec![2, 1, 5, 4, 6, 3],
                );
            }
        }
    }

    #[test]
    fn requested_rows_and_duplicates_share_one_open_and_liveness_uses_sealed_ids() {
        let body = encode_body(&[
            (90, vector(4.0, 0.0)),
            (8, vector(7.0, 0.0)),
            (2, vector(1.0, 0.0)),
            (1, vector(-1.0, 0.0)),
        ])
        .unwrap();
        let pointers = [
            request(700, 7, 123, 2),
            request(701, 7, 123, 0),
            request(702, 7, 123, 1),
            request(703, 7, 123, 2),
        ];
        let liveness = LiveRows {
            dead: BTreeSet::from([90]),
            ..LiveRows::default()
        };
        let mut opens = 0;
        let (hits, report) = rescore(
            |_, _, _| {
                opens += 1;
                Ok(FrameRead::Opened(body.clone()))
            },
            &liveness,
            &pointers,
            &vector(1.0, 0.0),
            1.0,
            2,
        )
        .unwrap();
        assert_eq!(opens, 1);
        assert_eq!(hits, vec![(2, 1.0), (2, 1.0)]);
        assert_eq!(*liveness.checked.borrow(), vec![90, 8, 2, 2]);
        assert_eq!(
            report,
            ScanReport {
                absent_segment_rows: Vec::new(),
                rows_retried_after_reclamation: 0,
                frames_opened: 1,
                frames_refused: 0,
                rows_absent: 0,
                rows_scored: 4,
                rows_dropped_dead: 1,
            },
        );
    }

    #[test]
    fn frames_are_opened_in_pointer_order_and_refusals_do_not_stop_scoring() {
        let pointers = [
            request(1, 2, 500, 0),
            request(2, 0, 300, 0),
            request(3, 0, 100, 0),
            request(4, 0, 300, 1),
        ];
        let mut opened = Vec::new();
        let (hits, report) = rescore(
            |segment, offset, _| {
                opened.push((segment, offset));
                if offset == 300 {
                    Ok(FrameRead::Refused(FrameCryptoError::NoSubjectKey))
                } else {
                    Ok(FrameRead::Opened(
                        encode_body(&[(u128::from(offset), vector(1.0, 0.0))]).unwrap(),
                    ))
                }
            },
            &LiveRows::default(),
            &pointers,
            &vector(1.0, 0.0),
            0.0,
            10,
        )
        .unwrap();
        assert_eq!(opened, vec![(0, 100), (0, 300), (2, 500)]);
        assert_eq!(hits, vec![(100, 1.0), (500, 1.0)]);
        assert_eq!(report.frames_opened, 2);
        assert_eq!(report.frames_refused, 1);
        assert_eq!(report.rows_scored, 2);
    }

    #[test]
    fn empty_requests_open_nothing_and_all_refused_is_reported() {
        let query = vector(1.0, 0.0);
        assert_eq!(
            rescore(
                |_, _, _| panic!("no frame requested"),
                &LiveRows::default(),
                &[],
                &query,
                0.0,
                10,
            )
            .unwrap(),
            (Vec::new(), ScanReport::default()),
        );
        let (hits, report) = rescore(
            |_, _, _| Ok(FrameRead::Refused(FrameCryptoError::NoSubjectKey)),
            &LiveRows::default(),
            &[request(1, 0, 100, 0), request(2, 0, 200, 0)],
            &query,
            0.0,
            0,
        )
        .unwrap();
        assert!(hits.is_empty());
        assert_eq!(report.frames_refused, 2);
        assert_eq!(report.frames_opened, 0);
        assert_eq!(report.rows_scored, 0);
    }

    #[test]
    fn zero_top_k_still_scores_and_filters_nan_and_full_width_ids() {
        let high_id = 1 | (1u128 << 64);
        let body = encode_body(&[
            (high_id, vector(1.0, 0.0)),
            (1, vector(1.0, 0.0)),
            (2, vector(f32::NAN, 0.0)),
        ])
        .unwrap();
        let pointers = [
            request(1, 0, 100, 0),
            request(2, 0, 100, 1),
            request(3, 0, 100, 2),
        ];
        for top_k in [0, 3] {
            let liveness = LiveRows::default();
            let (hits, report) = rescore(
                |_, _, _| Ok(FrameRead::Opened(body.clone())),
                &liveness,
                &pointers,
                &vector(1.0, 0.0),
                f32::NEG_INFINITY,
                top_k,
            )
            .unwrap();
            let expected = if top_k == 0 {
                vec![]
            } else {
                vec![(1, 1.0), (high_id, 1.0)]
            };
            assert_eq!(hits, expected);
            assert_eq!(report.rows_scored, 3);
            assert_eq!(*liveness.checked.borrow(), vec![high_id, 1, 2]);
        }
        assert_eq!(
            rank(vec![(9, 0.0), (2, -0.0)], 2),
            vec![(2, -0.0), (9, 0.0)],
        );
    }

    #[test]
    fn malformed_bodies_and_absent_rows_are_skipped() {
        for body in [
            vec![0],
            vec![1, 0],
            encode_body(&[(1, vector(1.0, 0.0))]).unwrap(),
        ] {
            let (hits, report) = rescore(
                |_, _, _| Ok(FrameRead::Opened(body.clone())),
                &LiveRows::default(),
                &[request(1, 9, 123, 1)],
                &vector(1.0, 0.0),
                0.0,
                10,
            )
            .unwrap();
            assert!(hits.is_empty());
            assert_eq!(report.rows_scored, 0);
        }
    }

    #[test]
    fn inconsistent_keys_are_rejected_before_opening_any_frame() {
        let first = request(1, 0, 100, 0);
        let mut second = request(2, 0, 100, 1);
        second.2.subject = Some(SubjectId::from_bytes([3; 16]));
        let error = rescore(
            |_, _, _| panic!("conflicting frame keys cannot be opened"),
            &LiveRows::default(),
            &[first, second],
            &vector(1.0, 0.0),
            0.0,
            2,
        )
        .unwrap_err();
        assert!(matches!(error, ScanError::ConflictingFrameKeys { .. }));
        for (sealed_under, subject) in [
            (SealedUnder::Subject, None),
            (SealedUnder::Space, KEY.subject),
        ] {
            let pointer = VectorPointer::new(0, 100, 0, sealed_under).unwrap();
            let error = rescore(
                |_, _, _| panic!("pointer key variants must match"),
                &LiveRows::default(),
                &[(1, pointer, FrameKey { subject, ..KEY })],
                &vector(1.0, 0.0),
                0.0,
                1,
            )
            .unwrap_err();
            assert!(matches!(error, ScanError::PointerKeyMismatch { .. }));
        }
    }
}
