//! Choose cluster-local frame membership under one sealing key.
//!
//! Callers supply rows from a single sealing-key domain and preserve the
//! returned frame boundaries when preparing bodies for sealing. Grouping does
//! not open, seal, or persist frames.
//!
//! A rewrite groups rows deterministically so recompacting the same rows with
//! the same centroids reproduces the same frames. This ordering applies only
//! to rewritten frames. Live writes still append in arrival order, including
//! backdated rows, so the tip remains a coverage proof.

use std::collections::{BTreeMap, BTreeSet};

use brain_core::VECTOR_DIM;

use super::FRAME_MAX_ROWS;

/// A centroid rows are grouped around.
#[derive(Debug, Clone, PartialEq)]
pub struct Centroid {
    pub id: u32,
    pub vector: Box<[f32; VECTOR_DIM]>,
}

/// Rows and vectors for one rewritten frame, in reproducible grouping order.
///
/// Each pair can be passed directly to `FrameWriter::push` under the caller's
/// sealing key. Callers must preserve the returned frame boundaries.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameGroup {
    pub centroid: u32,
    pub rows: Vec<(u128, [f32; VECTOR_DIM])>,
}

/// A vector that cannot participate in frame grouping.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GroupingError {
    #[error("row {row_id} has a nonfinite coordinate at {coordinate}")]
    NonFiniteRow { row_id: u128, coordinate: usize },
    #[error("centroid {centroid_id} has a nonfinite coordinate at {coordinate}")]
    NonFiniteCentroid { centroid_id: u32, coordinate: usize },
}

/// A vector whose coordinates are all finite.
#[derive(Debug, Clone, Copy)]
struct FiniteVector<'a>(&'a [f32; VECTOR_DIM]);

impl<'a> FiniteVector<'a> {
    fn parse(
        vector: &'a [f32; VECTOR_DIM],
        refusal: impl FnOnce(usize) -> GroupingError,
    ) -> Result<Self, GroupingError> {
        if let Some(coordinate) = vector.iter().position(|value| !value.is_finite()) {
            return Err(refusal(coordinate));
        }
        Ok(Self(vector))
    }
}

/// Pick up to `k` centroids evenly across the input rows, including both ends.
///
/// One seed selects the first row. More seeds divide the span from the first
/// to the last row into intervals whose lengths differ by at most one row.
/// Centroid ids follow seed order, within the `u32` id space. Empty rows or a
/// zero request produce no centroids. Selected vectors retain their bit
/// patterns; `group_rows` refuses nonfinite coordinates before assignment.
/// Repeated calls with the same ordered rows and `k` reproduce the seeds.
#[must_use]
pub fn seed_centroids(rows: &[(u128, [f32; VECTOR_DIM])], k: usize) -> Vec<Centroid> {
    let count = k.min(rows.len()).min((u32::MAX as usize).saturating_add(1));
    if count == 0 {
        return Vec::new();
    }

    let intervals = count.saturating_sub(1).max(1);
    let span = rows.len().saturating_sub(1);
    let stride = span / intervals;
    let extra = span % intervals;
    let mut position = 0usize;
    let mut remainder = 0usize;
    (0..count)
        .zip(0..=u32::MAX)
        .map(|(_, id)| {
            let centroid = Centroid {
                id,
                vector: Box::new(rows[position].1),
            };
            position = position.saturating_add(stride);
            remainder = remainder.saturating_add(extra);
            if remainder >= intervals {
                position = position.saturating_add(1);
                remainder = remainder.saturating_sub(intervals);
            }
            centroid
        })
        .collect()
}

/// Assign every row to its nearest centroid by squared Euclidean distance.
///
/// Equal distances choose the smallest centroid id. With no supplied centroids,
/// every row belongs to centroid zero; no input row is discarded.
///
/// Groups follow ascending centroid id, with rows sorted by id and then by
/// vector coordinates using floating-point total order. This deterministic
/// order reproduces rewritten frames regardless of input order; it does not
/// change the arrival-order append guarantee for live writes.
/// Each group holds at most [`FRAME_MAX_ROWS`] rows. An occupied centroid may
/// span several groups; an unoccupied centroid produces none. Repeated row ids
/// retain every occurrence, and centroids with the same id share their groups.
///
/// # Errors
/// Nonfinite row or centroid coordinates are refused before assignment. Each
/// vector is checked once, even when there are no rows or no centroids.
pub fn group_rows(
    rows: &[(u128, [f32; VECTOR_DIM])],
    centroids: &[Centroid],
) -> Result<Vec<FrameGroup>, GroupingError> {
    let rows = rows
        .iter()
        .map(|(row_id, vector)| {
            FiniteVector::parse(vector, |coordinate| GroupingError::NonFiniteRow {
                row_id: *row_id,
                coordinate,
            })
            .map(|vector| (*row_id, vector))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let centroids = centroids
        .iter()
        .map(|centroid| {
            FiniteVector::parse(&centroid.vector, |coordinate| {
                GroupingError::NonFiniteCentroid {
                    centroid_id: centroid.id,
                    coordinate,
                }
            })
            .map(|vector| (centroid.id, vector))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut assignments: BTreeMap<u32, Vec<(u128, FiniteVector<'_>)>> = BTreeMap::new();
    for (row_id, vector) in rows {
        let centroid = centroids
            .iter()
            .map(|(id, centre)| (squared_distance(vector, *centre), *id))
            .min_by(|left, right| {
                left.0
                    .total_cmp(&right.0)
                    .then_with(|| left.1.cmp(&right.1))
            })
            .map_or(0, |(_, id)| id);
        assignments
            .entry(centroid)
            .or_default()
            .push((row_id, vector));
    }

    let mut groups = Vec::new();
    for (centroid, mut rows) in assignments {
        rows.sort_unstable_by(|(left_id, left_vector), (right_id, right_vector)| {
            left_id.cmp(right_id).then_with(|| {
                for (left, right) in left_vector.0.iter().zip(right_vector.0) {
                    let order = left.total_cmp(right);
                    if !order.is_eq() {
                        return order;
                    }
                }
                std::cmp::Ordering::Equal
            })
        });
        for frame_rows in rows.chunks(FRAME_MAX_ROWS) {
            groups.push(FrameGroup {
                centroid,
                rows: frame_rows
                    .iter()
                    .map(|(id, vector)| (*id, *vector.0))
                    .collect(),
            });
        }
    }
    Ok(groups)
}

#[must_use]
fn squared_distance(left: FiniteVector<'_>, right: FiniteVector<'_>) -> f64 {
    let mut distance = 0.0;
    for (&left, &right) in left.0.iter().zip(right.0) {
        let difference = f64::from(left) - f64::from(right);
        distance += difference * difference;
    }
    distance
}

/// Frames a shortlist opens under grouped and arrival membership.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Concentration {
    pub frames_grouped: u64,
    pub frames_arrival: u64,
    /// Distinct shortlisted row ids, including ids absent from both layouts.
    pub rows: u64,
}

/// Count each frame containing any shortlisted id once in each layout.
///
/// Repeated shortlist ids do not add reads. Absent ids open no frame; an id
/// present in multiple frames opens every containing frame. Empty shortlists
/// open no frames in either layout. Counts saturate at `u64::MAX`.
#[must_use]
pub fn concentration(
    shortlist: &[u128],
    grouped: &[FrameGroup],
    arrival: &[FrameGroup],
) -> Concentration {
    let shortlisted: BTreeSet<_> = shortlist.iter().copied().collect();
    let frames_opened = |frames: &[FrameGroup]| {
        count_as_u64(
            frames
                .iter()
                .filter(|frame| {
                    frame
                        .rows
                        .iter()
                        .any(|(row_id, _)| shortlisted.contains(row_id))
                })
                .count(),
        )
    };

    Concentration {
        frames_grouped: frames_opened(grouped),
        frames_arrival: frames_opened(arrival),
        rows: count_as_u64(shortlisted.len()),
    }
}

#[must_use]
fn count_as_u64(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Xorshift(u64);

    impl Xorshift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn shuffle<T>(&mut self, rows: &mut [T]) {
            for end in (1..rows.len()).rev() {
                let chosen = (self.next() as usize) % end.saturating_add(1);
                rows.swap(end, chosen);
            }
        }
    }

    fn row(id: u128, coordinate: f32) -> (u128, [f32; VECTOR_DIM]) {
        (id, [coordinate; VECTOR_DIM])
    }

    fn centroid(id: u32, coordinate: f32) -> Centroid {
        Centroid {
            id,
            vector: Box::new([coordinate; VECTOR_DIM]),
        }
    }

    #[test]
    fn seeds_repeat_the_same_stride_vectors_and_ids() {
        let rows: Vec<_> = (0..10).map(|id| row(id, id as f32)).collect();
        let first = seed_centroids(&rows, 3);
        let second = seed_centroids(&rows, 3);

        assert_eq!(first, second);
        assert_eq!(
            first,
            vec![centroid(0, 0.0), centroid(1, 4.0), centroid(2, 9.0)]
        );
        assert_eq!(seed_centroids(&rows, 1), vec![centroid(0, 0.0)]);
    }

    #[test]
    fn seeds_span_the_rows_even_when_more_than_half_are_requested() {
        let rows: Vec<_> = (0..10).map(|id| row(id, id as f32)).collect();
        assert_eq!(
            seed_centroids(&rows, 6),
            vec![
                centroid(0, 0.0),
                centroid(1, 1.0),
                centroid(2, 3.0),
                centroid(3, 5.0),
                centroid(4, 7.0),
                centroid(5, 9.0),
            ]
        );
        for count in 2..=rows.len() {
            let seeds = seed_centroids(&rows, count);
            assert_eq!(seeds.len(), count);
            assert_eq!(seeds.first(), Some(&centroid(0, 0.0)));
            assert_eq!(
                seeds.last(),
                Some(&centroid(count.saturating_sub(1) as u32, 9.0))
            );
            let gaps: Vec<_> = seeds
                .windows(2)
                .map(|pair| pair[1].vector[0] - pair[0].vector[0])
                .collect();
            assert!(gaps.iter().all(|gap| *gap >= 1.0));
            let minimum = gaps.iter().copied().fold(f32::INFINITY, f32::min);
            let maximum = gaps.iter().copied().fold(0.0, f32::max);
            assert!(maximum - minimum <= 1.0);
        }
    }

    #[test]
    fn seeds_are_bounded_by_rows_and_zero_requests_are_empty() {
        let rows = vec![row(9, 9.0), row(2, 2.0), row(7, 7.0)];
        assert_eq!(
            seed_centroids(&rows, usize::MAX),
            vec![centroid(0, 9.0), centroid(1, 2.0), centroid(2, 7.0)],
        );
        assert!(seed_centroids(&rows, 0).is_empty());
        assert!(seed_centroids(&[], usize::MAX).is_empty());
        assert!(seed_centroids(&[], 0).is_empty());
    }

    #[test]
    fn seeds_preserve_nonfinite_and_signed_zero_bits() {
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = f32::from_bits(0x7fc0_1234);
        vector[1] = -0.0;
        let rows = vec![(7, vector)];
        let first = seed_centroids(&rows, 1);
        let second = seed_centroids(&rows, 1);

        assert_eq!(first.len(), 1);
        assert_eq!(second.len(), 1);
        assert_eq!(first[0].id, second[0].id);
        for ((first, second), original) in first[0]
            .vector
            .iter()
            .zip(second[0].vector.iter())
            .zip(vector)
        {
            assert_eq!(first.to_bits(), original.to_bits());
            assert_eq!(first.to_bits(), second.to_bits());
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "Groups hundreds of 1024-lane vectors using safe code.")]
    fn assignment_preserves_every_row_once_and_sorts_each_frame() {
        let count = FRAME_MAX_ROWS.saturating_mul(4).saturating_add(17);
        let mut rows: Vec<_> = (0..count)
            .map(|id| row(id as u128, (id % 4) as f32 * 10.0))
            .collect();
        Xorshift(0x6a09_e667_f3bc_c909).shuffle(&mut rows);
        let centroids = vec![
            centroid(40, 30.0),
            centroid(20, 10.0),
            centroid(30, 20.0),
            centroid(10, 0.0),
        ];
        let groups = group_rows(&rows, &centroids).unwrap();
        let actual: BTreeSet<_> = groups
            .iter()
            .flat_map(|group| group.rows.iter().map(|(id, _)| *id))
            .collect();
        let expected: BTreeSet<_> = rows.iter().map(|(id, _)| *id).collect();
        let total = groups.iter().fold(0usize, |count, group| {
            count.saturating_add(group.rows.len())
        });

        assert_eq!(actual, expected);
        assert_eq!(total, rows.len());
        assert!(!groups.is_empty());
        for group in &groups {
            assert!(!group.rows.is_empty());
            assert!(group.rows.len() <= FRAME_MAX_ROWS);
            assert!(group.rows.windows(2).all(|rows| rows[0].0 < rows[1].0));
            for (id, vector) in &group.rows {
                assert_eq!(group.centroid, (id % 4).saturating_add(1) as u32 * 10);
                assert_eq!(*vector, [(id % 4) as f32 * 10.0; VECTOR_DIM]);
            }
        }
        assert!(groups
            .windows(2)
            .all(|pair| pair[0].centroid <= pair[1].centroid));
        rows.reverse();
        assert_eq!(group_rows(&rows, &centroids).unwrap(), groups);
    }

    #[test]
    #[cfg_attr(miri, ignore = "Groups hundreds of 1024-lane vectors using safe code.")]
    fn occupied_centroid_splits_and_unoccupied_centroid_emits_nothing() {
        let count = FRAME_MAX_ROWS.saturating_mul(2).saturating_add(3);
        let rows: Vec<_> = (0..count).rev().map(|id| row(id as u128, 1.0)).collect();
        let groups = group_rows(&rows, &[centroid(17, 1.0), centroid(23, 100.0)]).unwrap();

        assert_eq!(groups.len(), 3);
        assert_eq!(
            groups
                .iter()
                .map(|group| group.rows.len())
                .collect::<Vec<_>>(),
            vec![FRAME_MAX_ROWS, FRAME_MAX_ROWS, 3]
        );
        assert!(groups.iter().all(|group| group.centroid == 17));
        assert_eq!(
            groups
                .iter()
                .flat_map(|group| group.rows.iter().map(|(id, _)| *id))
                .collect::<Vec<_>>(),
            (0..count as u128).collect::<Vec<_>>()
        );
    }

    #[test]
    fn nearest_centroid_and_ties_use_distance_then_id() {
        let rows = vec![row(9, 0.0), row(3, 2.0), row(5, 1.0)];
        let centroids = vec![centroid(80, 0.0), centroid(7, 2.0)];
        let expected = vec![
            FrameGroup {
                centroid: 7,
                rows: vec![row(3, 2.0), row(5, 1.0)],
            },
            FrameGroup {
                centroid: 80,
                rows: vec![row(9, 0.0)],
            },
        ];
        assert_eq!(group_rows(&rows, &centroids).unwrap(), expected);
        let reversed: Vec<_> = centroids.into_iter().rev().collect();
        assert_eq!(group_rows(&rows, &reversed).unwrap(), expected);
    }

    #[test]
    fn nonfinite_rows_and_centroids_are_refused_before_assignment() {
        let coordinate = VECTOR_DIM.saturating_sub(1);
        let row_id = u128::MAX;
        for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut vector = [1.0; VECTOR_DIM];
            vector[coordinate] = nonfinite;
            let rows = vec![row(1, 1.0), (row_id, vector)];
            assert_eq!(
                group_rows(&rows, &[centroid(9, 1.0)]),
                Err(GroupingError::NonFiniteRow { row_id, coordinate })
            );
            assert_eq!(
                group_rows(&rows, &[]),
                Err(GroupingError::NonFiniteRow { row_id, coordinate })
            );

            let centroids = vec![
                centroid(9, 1.0),
                Centroid {
                    id: 2,
                    vector: Box::new(vector),
                },
            ];
            assert_eq!(
                group_rows(&[row(1, 1.0)], &centroids),
                Err(GroupingError::NonFiniteCentroid {
                    centroid_id: 2,
                    coordinate
                })
            );
            assert_eq!(
                group_rows(&[], &centroids),
                Err(GroupingError::NonFiniteCentroid {
                    centroid_id: 2,
                    coordinate
                })
            );
        }
    }

    #[test]
    fn extreme_finite_coordinates_keep_finite_distances() {
        assert!(squared_distance(
            FiniteVector(&[f32::MAX; VECTOR_DIM]),
            FiniteVector(&[-f32::MAX; VECTOR_DIM]),
        )
        .is_finite());
        assert_eq!(
            group_rows(
                &[row(7, f32::MAX)],
                &[centroid(0, -f32::MAX), centroid(9, f32::MAX),]
            )
            .unwrap(),
            vec![FrameGroup {
                centroid: 9,
                rows: vec![row(7, f32::MAX)]
            }]
        );
    }

    #[test]
    fn empty_centroids_keep_rows_and_empty_rows_emit_no_frames() {
        assert!(group_rows(&[], &[]).unwrap().is_empty());
        assert!(group_rows(&[], &[centroid(8, 0.0)]).unwrap().is_empty());
        assert_eq!(
            group_rows(&[row(8, 2.0), row(3, 7.0)], &[]).unwrap(),
            vec![FrameGroup {
                centroid: 0,
                rows: vec![row(3, 7.0), row(8, 2.0)]
            },]
        );
    }

    #[test]
    fn repeated_row_and_centroid_ids_retain_every_occurrence() {
        let mut rows = vec![row(4, 0.0), row(4, 10.0), row(2, 0.0)];
        let centroids = vec![centroid(6, 0.0), centroid(6, 10.0)];
        let expected = vec![FrameGroup {
            centroid: 6,
            rows: vec![row(2, 0.0), row(4, 0.0), row(4, 10.0)],
        }];
        assert_eq!(group_rows(&rows, &centroids).unwrap(), expected);
        rows.reverse();
        assert_eq!(group_rows(&rows, &centroids).unwrap(), expected);
    }

    #[test]
    fn repeated_ids_order_vector_bits_reproducibly() {
        let coordinate = VECTOR_DIM.saturating_sub(1);
        let positive = [0.0; VECTOR_DIM];
        let mut negative = positive;
        negative[coordinate] = -0.0;
        let mut rows = vec![(7, positive), (7, positive), (7, negative)];
        let first = group_rows(&rows, &[]).unwrap();
        rows.reverse();
        let second = group_rows(&rows, &[]).unwrap();

        assert_eq!(first.len(), 1);
        assert_eq!(first[0].rows.len(), 3);
        let bits = |group: &FrameGroup| {
            group
                .rows
                .iter()
                .map(|(_, vector)| vector[coordinate].to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&first[0]), vec![(-0.0f32).to_bits(), 0, 0]);
        assert_eq!(bits(&second[0]), bits(&first[0]));
    }

    #[test]
    #[cfg_attr(miri, ignore = "Groups hundreds of 1024-lane vectors using safe code.")]
    fn groups_feed_the_writer_without_vector_lookups() {
        use brain_core::{SpaceId, SubjectId};

        use super::super::{
            decode_body,
            writer::{FrameKey, FrameWriter},
        };

        let key = FrameKey {
            space: SpaceId(uuid::Uuid::from_bytes([1; 16])),
            subject: Some(SubjectId::from_bytes([2; 16])),
        };
        let count = FRAME_MAX_ROWS.saturating_add(3);
        let expected: Vec<_> = (0..count)
            .map(|index| {
                let row_id = (1u128 << 96).saturating_add(index as u128);
                let vector =
                    std::array::from_fn(|coordinate| index as f32 * 0.5 - coordinate as f32);
                (row_id, vector)
            })
            .collect();
        let mut arrival = expected.clone();
        arrival.reverse();
        let groups = group_rows(&arrival, &[]).unwrap();
        assert_eq!(
            groups
                .iter()
                .map(|group| group.rows.len())
                .collect::<Vec<_>>(),
            vec![FRAME_MAX_ROWS, 3]
        );

        let mut rewritten = Vec::new();
        for group in groups {
            let mut writer = FrameWriter::new(key);
            for (row_id, vector) in group.rows {
                writer.push(key, row_id, vector).unwrap();
            }
            let body = writer.take_body().unwrap().unwrap();
            assert_eq!(body.key, key);
            rewritten.extend(decode_body(&body.body).unwrap());
        }
        assert_eq!(rewritten, expected);
    }

    #[test]
    fn concentration_counts_frame_reads_once_and_distinct_nominations() {
        let grouped = vec![
            FrameGroup {
                centroid: 1,
                rows: vec![row(1, 0.0), row(2, 0.0)],
            },
            FrameGroup {
                centroid: 1,
                rows: vec![row(1, 0.0), row(3, 0.0)],
            },
            FrameGroup {
                centroid: 2,
                rows: vec![row(4, 0.0)],
            },
        ];
        let arrival = vec![
            FrameGroup {
                centroid: 0,
                rows: vec![row(1, 0.0)],
            },
            FrameGroup {
                centroid: 0,
                rows: vec![row(2, 0.0)],
            },
            FrameGroup {
                centroid: 0,
                rows: vec![],
            },
        ];
        assert_eq!(
            concentration(&[1, 2, 1, 99], &grouped, &arrival),
            Concentration {
                frames_grouped: 2,
                frames_arrival: 2,
                rows: 3,
            }
        );
        assert_eq!(
            concentration(&[], &grouped, &arrival),
            Concentration::default()
        );
        assert_eq!(
            concentration(&[99], &grouped, &arrival),
            Concentration {
                frames_grouped: 0,
                frames_arrival: 0,
                rows: 1,
            }
        );
        assert_eq!(
            concentration(&[1], &[], &[]),
            Concentration {
                frames_grouped: 0,
                frames_arrival: 0,
                rows: 1,
            }
        );
    }

    #[test]
    fn grouping_and_shortlists_preserve_high_row_id_bits() {
        let first = 1u128;
        let second = first | (1u128 << 64);
        let groups = group_rows(&[row(second, 0.0), row(first, 0.0)], &[]).unwrap();
        assert_eq!(
            groups,
            vec![FrameGroup {
                centroid: 0,
                rows: vec![row(first, 0.0), row(second, 0.0)],
            }]
        );

        let arrival = vec![
            FrameGroup {
                centroid: 0,
                rows: vec![row(first, 0.0)],
            },
            FrameGroup {
                centroid: 0,
                rows: vec![row(second, 0.0)],
            },
        ];
        assert_eq!(
            concentration(&[second], &groups, &arrival),
            Concentration {
                frames_grouped: 1,
                frames_arrival: 1,
                rows: 1,
            }
        );
        assert_eq!(
            concentration(&[first, second], &groups, &arrival),
            Concentration {
                frames_grouped: 1,
                frames_arrival: 2,
                rows: 2,
            }
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "Groups hundreds of 1024-lane vectors using safe code.")]
    fn one_cluster_shortlist_opens_at_least_sixteen_times_fewer_frames() {
        let mut random = Xorshift(0x243f_6a88_85a3_08d3);
        let mut rows = Vec::new();
        let mut centroids = Vec::new();
        for cluster in 0u32..8 {
            let mut centre = [0.0; VECTOR_DIM];
            centre[cluster as usize] = 10.0;
            centroids.push(Centroid {
                id: cluster,
                vector: Box::new(centre),
            });
            for offset in 0u128..64 {
                let mut vector = centre;
                for coordinate in &mut vector {
                    *coordinate += (random.next() % 2001) as f32 / 1_000_000.0 - 0.001;
                }
                let row_id = u128::from(cluster)
                    .saturating_mul(64)
                    .saturating_add(offset);
                rows.push((row_id, vector));
            }
        }
        random.shuffle(&mut rows);

        let arrival: Vec<_> = rows
            .chunks(16)
            .map(|frame| FrameGroup {
                centroid: 0,
                rows: frame.to_vec(),
            })
            .collect();
        let grouped = group_rows(&rows, &centroids).unwrap();
        let shortlist: Vec<_> = (0u128..32).collect();
        let observed = concentration(&shortlist, &grouped, &arrival);

        assert_eq!(rows.len(), 512);
        assert_eq!(arrival.len(), 32);
        assert_eq!(grouped.len(), 8);
        assert!(grouped.iter().all(|group| group.rows.len() == 64));
        assert_eq!(observed.rows, 32);
        assert_eq!(observed.frames_grouped, 1);
        assert!(observed.frames_grouped < observed.frames_arrival);
        assert!(
            observed.frames_grouped.saturating_mul(16) <= observed.frames_arrival,
            concat!(
                "one cluster's 32 candidates must open at least 16x fewer frames: ",
                "grouped={}, arrival={}",
            ),
            observed.frames_grouped,
            observed.frames_arrival
        );
    }
}
