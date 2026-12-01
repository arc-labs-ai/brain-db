//! Committed row payloads and the frames, tips, and watermark needed to apply them.
//!
//! Payloads remain sealed. A plan authorizes journal reclamation only after every
//! described frame and pointer has been synced by the caller.

use std::collections::BTreeMap;

use brain_core::{SpaceId, SubjectId};
use uuid::Uuid;

use crate::frames::writer::FrameKey;
use crate::frames::{Tip, FRAME_MAX_ROWS};

const RECORD_HEADER_BYTES: usize = 8;
/// Byte offset of the flag saying whether a row names a subject.
const SUBJECT_NAMED_OFFSET: usize = 16;

/// Byte offset of a row header's subject, read only when it is named.
const SUBJECT_OFFSET: usize = SUBJECT_NAMED_OFFSET + 1;

/// Byte offset of a row header's id.
const ROW_ID_OFFSET: usize = SUBJECT_OFFSET + 16;

/// Byte offset of a row header's sealed length.
const SEALED_LENGTH_OFFSET: usize = ROW_ID_OFFSET + 16;

const ROW_HEADER_BYTES: usize = SEALED_LENGTH_OFFSET + 4;

/// One atomic write, including rows destined for different spaces.
#[derive(Debug, Clone, PartialEq)]
pub struct WriteRecord {
    pub namespace_id: u32,
    /// Rows in arrival order, each naming its sealing space and subject.
    pub rows: Vec<RowWrite>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RowWrite {
    pub key: FrameKey,
    pub row_id: u128,
    /// Opaque sealed bytes; an empty payload is permitted.
    pub sealed_row: Vec<u8>,
}

/// A malformed payload or an apply batch that cannot safely advance coverage.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ApplyError {
    #[error("write record has {found} rows; the row count holds at most {maximum}")]
    TooManyRows { found: usize, maximum: u32 },

    #[error("write record row {row} has {found} sealed bytes; the length prefix holds at most {maximum}")]
    SealedRowTooLarge {
        /// Zero-based index within the record.
        row: usize,
        found: usize,
        maximum: u32,
    },

    #[error("write record has {found} header bytes; {needed} are required")]
    HeaderTruncated { found: usize, needed: usize },

    #[error("write record row {row} has {found} bytes; {needed} are required")]
    RowTruncated {
        /// Zero-based index within the record.
        row: usize,
        found: usize,
        needed: usize,
    },

    #[error("write record has {bytes} bytes after its declared rows")]
    TrailingBytes { bytes: usize },

    #[error("record at index {index} uses sequence zero, reserved for journal checkpoints")]
    ReservedSequence { index: usize },

    #[error("journal sequence {found} does not immediately follow {previous}")]
    NonconsecutiveSequence { previous: u64, found: u64 },

    #[error("journal sequence {sequence} belongs to namespace {found}; expected {expected}")]
    ForeignNamespace {
        sequence: u64,
        expected: u32,
        found: u32,
    },

    #[error("space {space:?} has more than one starting tip")]
    DuplicateTip { space: SpaceId },

    #[error("space {space:?} at tip {tip:?} cannot append a frame containing {rows} rows")]
    TipOverflow { space: SpaceId, tip: Tip, rows: u64 },
}

impl WriteRecord {
    /// Encode `[namespace u32][row count u32]`, followed by each row's
    /// `[space 16][subject present 1][subject 16][row id u128]`
    /// `[sealed length u32][sealed bytes]`. All integers are little-endian.
    ///
    /// A zero presence byte means the row seals under the space key rather
    /// than a subject data key. Its sixteen subject bytes are written zero and
    /// are not read back, so the row header stays one fixed width.
    ///
    /// Refuses row counts and sealed lengths that exceed `u32::MAX`, naming
    /// the zero-based row index for an oversized sealed row. Payloads larger
    /// than the journal's `u32` payload limit cannot be committed.
    pub fn to_payload(&self) -> Result<Vec<u8>, ApplyError> {
        let row_count = payload_row_count(self.rows.len())?;
        let mut payload = Vec::new();
        payload.extend_from_slice(&self.namespace_id.to_le_bytes());
        payload.extend_from_slice(&row_count.to_le_bytes());
        for (index, row) in self.rows.iter().enumerate() {
            let sealed_length = payload_sealed_length(index, row.sealed_row.len())?;
            payload.extend_from_slice(row.key.space.0.as_bytes());
            payload.push(u8::from(row.key.subject.is_some()));
            payload.extend_from_slice(&row.key.subject.map_or([0; 16], |s| s.to_bytes()));
            payload.extend_from_slice(&row.row_id.to_le_bytes());
            payload.extend_from_slice(&sealed_length.to_le_bytes());
            payload.extend_from_slice(&row.sealed_row);
        }
        Ok(payload)
    }

    /// Parse exactly one record. Refuses incomplete rows and undeclared bytes.
    /// Row storage grows only as complete rows are read, regardless of the count
    /// claimed by the header.
    pub fn from_payload(payload: &[u8]) -> Result<Self, ApplyError> {
        let (header, mut remaining) = payload.split_first_chunk::<RECORD_HEADER_BYTES>().ok_or(
            ApplyError::HeaderTruncated {
                found: payload.len(),
                needed: RECORD_HEADER_BYTES,
            },
        )?;
        let namespace_id = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let row_count = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let mut rows = Vec::new();

        for row in 0..row_count as usize {
            let found = remaining.len();
            let (header, sealed_and_remaining) = remaining
                .split_first_chunk::<ROW_HEADER_BYTES>()
                .ok_or(ApplyError::RowTruncated {
                    row,
                    found,
                    needed: ROW_HEADER_BYTES,
                })?;
            let mut space = [0; 16];
            let mut subject = [0; 16];
            let mut row_id = [0; 16];
            space.copy_from_slice(&header[..SUBJECT_NAMED_OFFSET]);
            let subject_named = header[SUBJECT_NAMED_OFFSET] != 0;
            subject.copy_from_slice(&header[SUBJECT_OFFSET..ROW_ID_OFFSET]);
            row_id.copy_from_slice(&header[ROW_ID_OFFSET..SEALED_LENGTH_OFFSET]);
            let sealed_length = u32::from_le_bytes([
                header[SEALED_LENGTH_OFFSET],
                header[SEALED_LENGTH_OFFSET + 1],
                header[SEALED_LENGTH_OFFSET + 2],
                header[SEALED_LENGTH_OFFSET + 3],
            ]) as usize;
            let (sealed_row, rest) = sealed_and_remaining.split_at_checked(sealed_length).ok_or(
                ApplyError::RowTruncated {
                    row,
                    found,
                    needed: ROW_HEADER_BYTES.saturating_add(sealed_length),
                },
            )?;
            rows.push(RowWrite {
                key: FrameKey {
                    space: SpaceId(Uuid::from_bytes(space)),
                    subject: subject_named.then(|| SubjectId::from_bytes(subject)),
                },
                row_id: u128::from_le_bytes(row_id),
                sealed_row: sealed_row.to_vec(),
            });
            remaining = rest;
        }

        if !remaining.is_empty() {
            return Err(ApplyError::TrailingBytes {
                bytes: remaining.len(),
            });
        }
        Ok(Self { namespace_id, rows })
    }
}

fn payload_row_count(found: usize) -> Result<u32, ApplyError> {
    u32::try_from(found).map_err(|_| ApplyError::TooManyRows {
        found,
        maximum: u32::MAX,
    })
}

fn payload_sealed_length(row: usize, found: usize) -> Result<u32, ApplyError> {
    u32::try_from(found).map_err(|_| ApplyError::SealedRowTooLarge {
        row,
        found,
        maximum: u32::MAX,
    })
}

/// The rows and coverage produced by applying a consecutive journal batch.
#[derive(Debug, Clone, PartialEq)]
pub struct ApplyPlan {
    /// Groups follow first appearance; rows within a group follow record order.
    /// Seal each group in chunks of `FRAME_MAX_ROWS`, including its final short
    /// chunk. Rows from different groups must never share a frame.
    pub groups: Vec<(FrameKey, Vec<u128>)>,
    /// Target tips for touched spaces, ordered by space bytes.
    pub tips: Vec<(SpaceId, Tip)>,
    /// Release through this sequence only after all frames and pointers sync.
    pub watermark: u64,
}

/// Plan the apply for records replayed in consecutive sequence order.
///
/// A batch may start at any positive sequence after earlier records have been
/// applied or reclaimed. All records must belong to one namespace. Starting tips
/// must name each space at most once; absent spaces start empty. Untouched spaces
/// are omitted. An empty batch produces no groups or tips and watermark zero.
///
/// No frame is shared across batches: every group's final short frame is sealed
/// before this batch's watermark can be released. Tip overflow is refused.
pub fn plan_apply(
    records: &[(u64, WriteRecord)],
    from_tips: &[(SpaceId, Tip)],
) -> Result<ApplyPlan, ApplyError> {
    let Some((_, first)) = records.first() else {
        return Ok(ApplyPlan {
            groups: Vec::new(),
            tips: Vec::new(),
            watermark: 0,
        });
    };

    let mut starting_tips = BTreeMap::new();
    for &(space, tip) in from_tips {
        if starting_tips.insert(space, tip).is_some() {
            return Err(ApplyError::DuplicateTip { space });
        }
    }

    let mut groups: Vec<(FrameKey, Vec<u128>)> = Vec::new();
    let mut group_positions = BTreeMap::new();
    let mut watermark = 0u64;
    for (index, (sequence, record)) in records.iter().enumerate() {
        if *sequence == 0 {
            return Err(ApplyError::ReservedSequence { index });
        }
        if index != 0 && watermark.checked_add(1) != Some(*sequence) {
            return Err(ApplyError::NonconsecutiveSequence {
                previous: watermark,
                found: *sequence,
            });
        }
        if record.namespace_id != first.namespace_id {
            return Err(ApplyError::ForeignNamespace {
                sequence: *sequence,
                expected: first.namespace_id,
                found: record.namespace_id,
            });
        }

        for row in &record.rows {
            let position = *group_positions
                .entry((row.key.space, row.key.subject))
                .or_insert_with(|| {
                    let position = groups.len();
                    groups.push((row.key, Vec::new()));
                    position
                });
            groups[position].1.push(row.row_id);
        }
        watermark = *sequence;
    }

    let mut tips = BTreeMap::new();
    for (key, rows) in &groups {
        let tip = tips
            .entry(key.space)
            .or_insert_with(|| match starting_tips.get(&key.space) {
                Some(tip) => *tip,
                None => Tip::empty(),
            });
        for frame_rows in rows.chunks(FRAME_MAX_ROWS) {
            let added_rows = frame_rows.len() as u64;
            let refusal = ApplyError::TipOverflow {
                space: key.space,
                tip: *tip,
                rows: added_rows,
            };
            let Some(frames) = tip.frames.checked_add(1) else {
                return Err(refusal);
            };
            let Some(rows) = tip.rows.checked_add(added_rows) else {
                return Err(refusal);
            };
            *tip = Tip { frames, rows };
        }
    }

    Ok(ApplyPlan {
        groups,
        tips: tips.into_iter().collect(),
        watermark,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALLER: FrameKey = FrameKey {
        space: SpaceId(Uuid::from_bytes([2; 16])),
        subject: Some(SubjectId::from_bytes([3; 16])),
    };
    const KNOWLEDGE: FrameKey = FrameKey {
        space: SpaceId(Uuid::from_bytes([1; 16])),
        subject: Some(SubjectId::from_bytes([3; 16])),
    };
    const OTHER_SUBJECT: FrameKey = FrameKey {
        space: SpaceId(Uuid::from_bytes([2; 16])),
        subject: Some(SubjectId::from_bytes([4; 16])),
    };

    fn row(key: FrameKey, row_id: u128, sealed_row: &[u8]) -> RowWrite {
        RowWrite {
            key,
            row_id,
            sealed_row: sealed_row.to_vec(),
        }
    }

    fn record(rows: Vec<RowWrite>) -> WriteRecord {
        WriteRecord {
            namespace_id: 0x1234_5678,
            rows,
        }
    }

    #[test]
    fn payload_round_trips_two_spaces_and_empty_sealed_rows() {
        let write = record(vec![
            row(CALLER, u128::MAX, &[0, 255, 1]),
            row(KNOWLEDGE, 0, &[]),
            row(OTHER_SUBJECT, 17, &[9, 8]),
        ]);
        let payload = write.to_payload().unwrap();
        assert_eq!(WriteRecord::from_payload(&payload).unwrap(), write);

        let mut expected = vec![0x78, 0x56, 0x34, 0x12, 3, 0, 0, 0];
        for (key, row_id, sealed) in [
            (CALLER, u128::MAX, &[0, 255, 1][..]),
            (KNOWLEDGE, 0, &[][..]),
            (OTHER_SUBJECT, 17, &[9, 8][..]),
        ] {
            expected.extend_from_slice(key.space.0.as_bytes());
            expected.push(u8::from(key.subject.is_some()));
            expected.extend_from_slice(&key.subject.map_or([0; 16], |s| s.to_bytes()));
            expected.extend_from_slice(&row_id.to_le_bytes());
            expected.extend_from_slice(&(sealed.len() as u32).to_le_bytes());
            expected.extend_from_slice(sealed);
        }
        assert_eq!(payload, expected);
    }

    /// A row sealed under the space carries no subject, and the decode must
    /// report its absence rather than an all-zero subject id.
    #[test]
    fn a_space_sealed_row_round_trips_without_a_subject() {
        const SPACE_SEALED: FrameKey = FrameKey {
            space: SpaceId(Uuid::from_bytes([7; 16])),
            subject: None,
        };
        let record = WriteRecord {
            namespace_id: 9,
            rows: vec![row(SPACE_SEALED, 3, &[1, 2, 3])],
        };
        let payload = record.to_payload().unwrap();
        let decoded = WriteRecord::from_payload(&payload).unwrap();
        assert_eq!(decoded.rows[0].key.subject, None);
        assert_eq!(decoded.rows[0].key.space, SPACE_SEALED.space);
        assert_eq!(decoded.rows[0].row_id, 3);
    }

    #[test]
    fn empty_record_has_only_a_namespace_and_zero_count() {
        let write = record(Vec::new());
        let payload = vec![0x78, 0x56, 0x34, 0x12, 0, 0, 0, 0];
        assert_eq!(write.to_payload().unwrap(), payload);
        assert_eq!(WriteRecord::from_payload(&payload).unwrap(), write);
    }

    #[test]
    fn payload_and_apply_groups_preserve_ids_with_equal_low_64_bits() {
        let first = 1u128;
        let second = first | (1u128 << 64);
        let write = record(vec![row(CALLER, first, &[]), row(CALLER, second, &[])]);
        let payload = write.to_payload().unwrap();
        assert_eq!(payload.len(), RECORD_HEADER_BYTES + 2 * ROW_HEADER_BYTES);
        let first_at = RECORD_HEADER_BYTES + ROW_ID_OFFSET;
        assert_eq!(&payload[first_at..first_at + 16], &first.to_le_bytes());
        let second_at = RECORD_HEADER_BYTES + ROW_HEADER_BYTES + ROW_ID_OFFSET;
        assert_eq!(&payload[second_at..second_at + 16], &second.to_le_bytes());
        let parsed = WriteRecord::from_payload(&payload).unwrap();
        assert_eq!(parsed, write);
        assert_ne!(parsed.rows[0].row_id, parsed.rows[1].row_id);
        let plan = plan_apply(&[(1, parsed)], &[]).unwrap();
        assert_eq!(plan.groups, vec![(CALLER, vec![first, second])]);
        assert_eq!(plan.tips, vec![(CALLER.space, Tip { frames: 1, rows: 2 })]);
        assert_eq!(plan.watermark, 1);
    }

    #[test]
    fn truncated_rows_name_their_index_and_required_bytes() {
        let payload = record(vec![row(CALLER, 1, &[9]), row(KNOWLEDGE, 2, &[10, 11, 12])])
            .to_payload()
            .unwrap();
        let short = &payload[..payload.len().saturating_sub(2)];
        assert_eq!(
            WriteRecord::from_payload(short),
            Err(ApplyError::RowTruncated {
                row: 1,
                found: ROW_HEADER_BYTES + 1,
                needed: ROW_HEADER_BYTES + 3
            }),
        );
        let short = &payload[..payload.len().saturating_sub(4)];
        assert_eq!(
            WriteRecord::from_payload(short),
            Err(ApplyError::RowTruncated {
                row: 1,
                found: ROW_HEADER_BYTES - 1,
                needed: ROW_HEADER_BYTES
            }),
        );
    }

    #[test]
    fn every_incomplete_payload_prefix_is_refused() {
        let payload = record(vec![row(CALLER, 5, &[]), row(KNOWLEDGE, 6, &[1, 2, 3])])
            .to_payload()
            .unwrap();
        for length in 0..payload.len() {
            let refusal = WriteRecord::from_payload(&payload[..length]).unwrap_err();
            match refusal {
                ApplyError::HeaderTruncated { found, needed } => {
                    assert_eq!(found, length);
                    assert_eq!(needed, 8);
                    assert!(length < 8);
                }
                ApplyError::RowTruncated { row, found, needed } => {
                    let row_one_at = RECORD_HEADER_BYTES + ROW_HEADER_BYTES;
                    assert_eq!(row, usize::from(length >= row_one_at));
                    assert_eq!(
                        found,
                        length.saturating_sub(if row == 0 {
                            RECORD_HEADER_BYTES
                        } else {
                            row_one_at
                        })
                    );
                    assert!(needed > found);
                }
                other => panic!("unexpected refusal: {other:?}"),
            }
        }
    }

    #[test]
    fn excessive_row_counts_and_sealed_lengths_are_refused() {
        let mut payload = record(Vec::new()).to_payload().unwrap();
        payload[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            WriteRecord::from_payload(&payload),
            Err(ApplyError::RowTruncated {
                row: 0,
                found: 0,
                needed: ROW_HEADER_BYTES
            }),
        );

        let mut payload = record(vec![row(CALLER, 7, &[])]).to_payload().unwrap();
        payload[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            WriteRecord::from_payload(&payload),
            Err(ApplyError::RowTruncated {
                row: 1,
                found: 0,
                needed: ROW_HEADER_BYTES
            }),
        );
        payload[4..8].copy_from_slice(&1u32.to_le_bytes());
        let sealed_length_at = RECORD_HEADER_BYTES + SEALED_LENGTH_OFFSET;
        payload[sealed_length_at..sealed_length_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            WriteRecord::from_payload(&payload),
            Err(ApplyError::RowTruncated {
                row: 0,
                found: ROW_HEADER_BYTES,
                needed: ROW_HEADER_BYTES.saturating_add(u32::MAX as usize),
            }),
        );
    }

    #[test]
    fn bytes_after_declared_rows_are_refused() {
        let mut payload = record(vec![row(CALLER, 7, &[])]).to_payload().unwrap();
        payload.extend_from_slice(&[1, 2]);
        assert_eq!(
            WriteRecord::from_payload(&payload),
            Err(ApplyError::TrailingBytes { bytes: 2 }),
        );
    }

    #[test]
    fn groups_preserve_record_order_and_tips_cover_only_touched_spaces() {
        let records = vec![
            (
                41,
                record(vec![
                    row(CALLER, 90, &[1]),
                    row(KNOWLEDGE, 3, &[]),
                    row(OTHER_SUBJECT, 50, &[2]),
                    row(CALLER, 10, &[3]),
                ]),
            ),
            (
                42,
                record(vec![
                    row(KNOWLEDGE, 2, &[4]),
                    row(CALLER, 90, &[5]),
                    row(OTHER_SUBJECT, 40, &[6]),
                ]),
            ),
        ];
        let plan = plan_apply(
            &records,
            &[
                (
                    CALLER.space,
                    Tip {
                        frames: 7,
                        rows: 1_000,
                    },
                ),
                (
                    SpaceId(Uuid::from_bytes([9; 16])),
                    Tip {
                        frames: 3,
                        rows: 100,
                    },
                ),
            ],
        )
        .unwrap();
        assert_eq!(
            plan.groups,
            vec![
                (CALLER, vec![90, 10, 90]),
                (KNOWLEDGE, vec![3, 2]),
                (OTHER_SUBJECT, vec![50, 40]),
            ]
        );
        assert_eq!(
            plan.tips,
            vec![
                (KNOWLEDGE.space, Tip { frames: 1, rows: 2 }),
                (
                    CALLER.space,
                    Tip {
                        frames: 9,
                        rows: 1_005
                    }
                ),
            ]
        );
        assert_eq!(plan.watermark, 42);
    }

    #[test]
    fn frame_counts_pack_each_subject_separately_across_records() {
        for (count, frames) in [(0, 0), (1, 1), (256, 1), (257, 2), (512, 2), (513, 3)] {
            let mut writes: Vec<_> = (0..count)
                .map(|id| row(CALLER, u128::from(id), &[]))
                .collect();
            let later = writes.split_off(writes.len().saturating_div(2));
            let plan = plan_apply(
                &[(8, record(writes)), (9, record(later))],
                &[(
                    CALLER.space,
                    Tip {
                        frames: 4,
                        rows: 900,
                    },
                )],
            )
            .unwrap();
            assert_eq!(plan.watermark, 9);
            if count == 0 {
                assert_eq!(plan.groups, Vec::new());
                assert_eq!(plan.tips, Vec::new());
            } else {
                assert_eq!(
                    plan.groups,
                    vec![(CALLER, (0..count).map(u128::from).collect())]
                );
                assert_eq!(
                    plan.tips,
                    vec![(
                        CALLER.space,
                        Tip {
                            frames: 4u64.saturating_add(frames),
                            rows: 900u64.saturating_add(count),
                        }
                    )]
                );
            }
        }

        let plan = plan_apply(
            &[(
                1,
                record(vec![row(CALLER, 1, &[]), row(OTHER_SUBJECT, 2, &[])]),
            )],
            &[],
        )
        .unwrap();
        assert_eq!(plan.tips, vec![(CALLER.space, Tip { frames: 2, rows: 2 })]);
    }

    #[test]
    fn out_of_order_duplicate_and_missing_sequences_are_refused() {
        for (sequences, previous, found) in [
            (vec![1, 3, 2], 1, 3),
            (vec![1, 3], 1, 3),
            (vec![2, 1], 2, 1),
            (vec![1, 2, 2], 2, 2),
            (vec![u64::MAX, 1], u64::MAX, 1),
        ] {
            let records: Vec<_> = sequences
                .into_iter()
                .map(|sequence| (sequence, record(Vec::new())))
                .collect();
            assert_eq!(
                plan_apply(&records, &[]),
                Err(ApplyError::NonconsecutiveSequence { previous, found }),
            );
        }
        assert_eq!(
            plan_apply(&[(0, record(Vec::new()))], &[]),
            Err(ApplyError::ReservedSequence { index: 0 }),
        );
    }

    #[test]
    fn maximum_sequence_can_be_the_final_record() {
        let plan = plan_apply(
            &[
                (u64::MAX.saturating_sub(1), record(Vec::new())),
                (u64::MAX, record(Vec::new())),
            ],
            &[],
        )
        .unwrap();
        assert_eq!(
            plan,
            ApplyPlan {
                groups: Vec::new(),
                tips: Vec::new(),
                watermark: u64::MAX,
            }
        );
    }

    #[test]
    fn empty_batch_has_zero_watermark_and_no_tips() {
        assert_eq!(
            plan_apply(
                &[],
                &[(
                    CALLER.space,
                    Tip {
                        frames: 4,
                        rows: 900
                    }
                )]
            )
            .unwrap(),
            ApplyPlan {
                groups: Vec::new(),
                tips: Vec::new(),
                watermark: 0
            },
        );
    }

    #[test]
    fn mixed_namespaces_and_duplicate_starting_tips_are_refused() {
        let mut foreign = record(vec![row(CALLER, 2, &[])]);
        foreign.namespace_id = 99;
        assert_eq!(
            plan_apply(
                &[(1, record(vec![row(CALLER, 1, &[])])), (2, foreign),],
                &[]
            ),
            Err(ApplyError::ForeignNamespace {
                sequence: 2,
                expected: 0x1234_5678,
                found: 99,
            }),
        );
        assert_eq!(
            plan_apply(
                &[(1, record(Vec::new()))],
                &[
                    (CALLER.space, Tip::empty()),
                    (CALLER.space, Tip { frames: 1, rows: 1 }),
                ]
            ),
            Err(ApplyError::DuplicateTip {
                space: CALLER.space
            }),
        );
    }

    #[test]
    fn overflowing_tips_are_refused_instead_of_losing_coverage() {
        let records = [(1, record(vec![row(CALLER, 1, &[])]))];
        for tip in [
            Tip {
                frames: u64::MAX,
                rows: 4,
            },
            Tip {
                frames: 4,
                rows: u64::MAX,
            },
        ] {
            assert_eq!(
                plan_apply(&records, &[(CALLER.space, tip)]),
                Err(ApplyError::TipOverflow {
                    space: CALLER.space,
                    tip,
                    rows: 1
                }),
            );
        }
        let tip = Tip {
            frames: u64::MAX.saturating_sub(1),
            rows: u64::MAX.saturating_sub(1),
        };
        assert_eq!(
            plan_apply(&records, &[(CALLER.space, tip)]).unwrap().tips,
            vec![(
                CALLER.space,
                Tip {
                    frames: u64::MAX,
                    rows: u64::MAX
                }
            )],
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn encoding_refuses_row_counts_above_the_prefix_limit() {
        let maximum = u32::MAX as usize;
        assert_eq!(payload_row_count(0), Ok(0));
        assert_eq!(payload_row_count(maximum), Ok(u32::MAX));
        for found in [maximum.checked_add(1).unwrap(), usize::MAX] {
            assert_eq!(
                payload_row_count(found),
                Err(ApplyError::TooManyRows {
                    found,
                    maximum: u32::MAX
                }),
            );
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn encoding_refuses_oversized_sealed_rows_and_names_their_index() {
        let maximum = u32::MAX as usize;
        assert_eq!(payload_sealed_length(7, 0), Ok(0));
        assert_eq!(payload_sealed_length(7, maximum), Ok(u32::MAX));
        for row in [0, 7] {
            for found in [maximum.checked_add(1).unwrap(), usize::MAX] {
                assert_eq!(
                    payload_sealed_length(row, found),
                    Err(ApplyError::SealedRowTooLarge {
                        row,
                        found,
                        maximum: u32::MAX,
                    }),
                );
            }
        }
    }
}
