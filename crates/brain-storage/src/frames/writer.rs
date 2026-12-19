//! Accumulate rows in arrival order under one space or subject sealing key.
//!
//! Refused pushes preserve all pending rows. Taking a body drains those rows
//! only after encoding succeeds; an idle writer produces no frame.

use brain_core::{SpaceId, SubjectId, VECTOR_DIM};

use super::{encode_body, FrameError, FRAME_MAX_ROWS};

/// The sealing key shared by every row in a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameKey {
    pub space: SpaceId,
    /// `None` selects the space payload key; `Some` selects a subject data key.
    pub subject: Option<SubjectId>,
}

/// A refusal to accept a row or encode the pending frame.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WriterError {
    /// Rows belonging to another space or subject cannot share this frame.
    #[error("frame key {expected:?} refuses row key {found:?}")]
    ForeignKey { expected: FrameKey, found: FrameKey },

    /// The caller must take the pending body before adding another row.
    #[error("frame holds {rows} rows, reaching its limit of {limit}")]
    Full { rows: usize, limit: usize },

    /// Pending rows remain available when their body cannot be encoded.
    #[error(transparent)]
    Frame(#[from] FrameError),
}

/// Holds at most one frame of rows under a fixed sealing key.
///
/// Rows retain push order, including duplicate row ids. Rejected pushes do
/// not change the pending frame. Taking a body leaves the key unchanged.
#[derive(Debug, Clone)]
pub struct FrameWriter {
    key: FrameKey,
    rows: Vec<(u128, [f32; VECTOR_DIM])>,
}

impl FrameWriter {
    #[must_use]
    pub fn new(key: FrameKey) -> Self {
        Self {
            key,
            rows: Vec::new(),
        }
    }

    /// Add a row under this frame's sealing key.
    ///
    /// A foreign key is refused even when the frame is full. Mixing subjects
    /// would prevent destruction of one subject's key from erasing their rows.
    /// Both key and capacity refusals leave pending rows untouched.
    pub fn push(
        &mut self,
        key: FrameKey,
        row_id: u128,
        vector: [f32; VECTOR_DIM],
    ) -> Result<(), WriterError> {
        if key != self.key {
            return Err(WriterError::ForeignKey {
                expected: self.key,
                found: key,
            });
        }
        if self.is_full() {
            return Err(WriterError::Full {
                rows: self.rows.len(),
                limit: FRAME_MAX_ROWS,
            });
        }
        self.rows.push((row_id, vector));
        Ok(())
    }

    /// The sealing key shared by every pending row.
    #[must_use]
    pub fn key(&self) -> FrameKey {
        self.key
    }

    /// Whether the next push would overflow the frame.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.rows.len() == FRAME_MAX_ROWS
    }

    /// Rows waiting to be sealed.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether taking a body would produce no frame.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Lay out pending rows in push order and reset to empty on success.
    ///
    /// An empty writer returns `None`. Encoding failure retains every row.
    pub fn take_body(&mut self) -> Result<Option<FrameBody>, WriterError> {
        if self.is_empty() {
            return Ok(None);
        }
        let body = encode_body(&self.rows)?;
        let row_ids = self.rows.iter().map(|(row_id, _)| *row_id).collect();
        self.rows.clear();
        Ok(Some(FrameBody {
            key: self.key,
            body,
            row_ids,
        }))
    }
}

/// Plaintext ready to seal, with what the caller needs to advance the tip.
///
/// `body` is the unsealed plaintext the caller seals. `row_ids` follows the
/// body's stored order and supplies this frame's row count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameBody {
    pub key: FrameKey,
    pub body: Vec<u8>,
    pub row_ids: Vec<u128>,
}

impl FrameBody {
    /// Rows in this body, excluding earlier frames.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.row_ids.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{decode_body, row_ids};
    use super::*;

    const KEY: FrameKey = FrameKey {
        space: SpaceId(uuid::Uuid::from_bytes([1; 16])),
        subject: Some(SubjectId::from_bytes([2; 16])),
    };

    #[test]
    fn space_sealed_rows_have_no_subject_and_refuse_subject_rows() {
        let key = FrameKey {
            subject: None,
            ..KEY
        };
        let mut writer = FrameWriter::new(key);
        assert_eq!(writer.key(), key);
        writer.push(key, 17, [3.5; VECTOR_DIM]).unwrap();
        assert!(matches!(writer.push(KEY, 99, [9.0; VECTOR_DIM]),
            Err(WriterError::ForeignKey { expected, found }) if expected == key && found == KEY));
        let body = writer.take_body().unwrap().unwrap();
        assert_eq!(body.key.subject, None);
        assert_eq!(
            decode_body(&body.body).unwrap(),
            vec![(17, [3.5; VECTOR_DIM])]
        );
    }

    #[test]
    fn idle_writer_produces_no_frame() {
        let mut writer = FrameWriter::new(KEY);
        assert_eq!(writer.len(), 0);
        assert!(writer.is_empty());
        assert!(!writer.is_full());
        assert_eq!(writer.take_body().unwrap(), None);
        assert_eq!(writer.len(), 0);
    }

    #[test]
    fn foreign_space_and_subject_leave_pending_rows_untouched() {
        let mut writer = FrameWriter::new(KEY);
        let vector = [3.5; VECTOR_DIM];
        writer.push(KEY, 17, vector).unwrap();

        for foreign in [
            FrameKey {
                space: SpaceId(uuid::Uuid::from_bytes([9; 16])),
                ..KEY
            },
            FrameKey {
                subject: Some(SubjectId::from_bytes([9; 16])),
                ..KEY
            },
            FrameKey {
                subject: None,
                ..KEY
            },
        ] {
            let before = writer.len();
            assert_eq!(
                writer.push(foreign, 99, [9.0; VECTOR_DIM]),
                Err(WriterError::ForeignKey {
                    expected: KEY,
                    found: foreign
                })
            );
            assert_eq!(writer.len(), before);
        }

        let taken = writer.take_body().unwrap().unwrap();
        assert_eq!(taken.key, KEY);
        assert_eq!(taken.rows(), 1);
        assert_eq!(decode_body(&taken.body).unwrap(), vec![(17, vector)]);
        assert_eq!(taken.row_ids, vec![17]);
    }

    #[test]
    fn transposed_space_and_subject_are_refused_without_changing_pending_rows() {
        let transposed = FrameKey {
            space: SpaceId(uuid::Uuid::from_bytes(KEY.subject.unwrap().to_bytes())),
            subject: Some(SubjectId::from_bytes(*KEY.space.0.as_bytes())),
        };
        assert_ne!(KEY, transposed);

        let mut writer = FrameWriter::new(KEY);
        writer.push(KEY, 17, [3.5; VECTOR_DIM]).unwrap();
        let before = writer.len();
        assert_eq!(
            writer.push(transposed, 99, [9.0; VECTOR_DIM]),
            Err(WriterError::ForeignKey {
                expected: KEY,
                found: transposed
            })
        );
        assert_eq!(writer.len(), before);

        let taken = writer.take_body().unwrap().unwrap();
        assert_eq!(taken.key, KEY);
        assert_eq!(taken.row_ids, vec![17]);
        assert_eq!(
            decode_body(&taken.body).unwrap(),
            vec![(17, [3.5; VECTOR_DIM])]
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "Exercises a full 256-row frame using safe code.")]
    fn frame_body_count_is_derived_from_row_ids() {
        for count in [0, 1, FRAME_MAX_ROWS] {
            let rows: Vec<_> = (0..count)
                .map(|index| (index as u128, [index as f32; VECTOR_DIM]))
                .collect();
            let frame = FrameBody {
                key: KEY,
                body: encode_body(&rows).unwrap(),
                row_ids: rows.iter().map(|(row_id, _)| *row_id).collect(),
            };

            assert_eq!(frame.rows(), count);
            assert_eq!(frame.rows(), frame.row_ids.len());
            assert_eq!(frame.row_ids, row_ids(&frame.body).unwrap());
            assert_eq!(decode_body(&frame.body).unwrap(), rows);
        }
    }

    #[test]
    fn body_preserves_vectors_and_ids_in_push_order() {
        let mut writer = FrameWriter::new(KEY);
        let expected: Vec<_> = [91, 0, 91, u128::MAX]
            .into_iter()
            .enumerate()
            .map(|(index, row_id)| {
                let vector = std::array::from_fn(|lane| (index as f32 * 0.5) - lane as f32);
                (row_id, vector)
            })
            .collect();
        for &(row_id, vector) in &expected {
            writer.push(KEY, row_id, vector).unwrap();
        }

        let taken = writer.take_body().unwrap().unwrap();
        assert_eq!(taken.key, KEY);
        assert_eq!(taken.rows(), 4);
        assert_eq!(decode_body(&taken.body).unwrap(), expected);
        assert_eq!(taken.row_ids, vec![91, 0, 91, u128::MAX]);
        assert_eq!(taken.row_ids, row_ids(&taken.body).unwrap());
        assert_eq!(writer.len(), 0);
        assert!(writer.is_empty());
        assert_eq!(writer.take_body().unwrap(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "Exercises a full 256-row frame using safe code.")]
    fn full_writer_refuses_overflow_and_can_be_reused_after_taking() {
        let mut writer = FrameWriter::new(KEY);
        let expected: Vec<_> = (0..FRAME_MAX_ROWS)
            .map(|index| (index as u128, [index as f32; VECTOR_DIM]))
            .collect();
        for &(row_id, vector) in &expected {
            assert!(!writer.is_full());
            writer.push(KEY, row_id, vector).unwrap();
        }

        assert!(writer.is_full());
        assert_eq!(writer.len(), FRAME_MAX_ROWS);
        assert_eq!(
            writer.push(KEY, u128::MAX, [-1.0; VECTOR_DIM]),
            Err(WriterError::Full {
                rows: FRAME_MAX_ROWS,
                limit: FRAME_MAX_ROWS
            })
        );
        assert_eq!(writer.len(), FRAME_MAX_ROWS);
        let foreign = FrameKey {
            subject: Some(SubjectId::from_bytes([9; 16])),
            ..KEY
        };
        assert_eq!(
            writer.push(foreign, 99, [9.0; VECTOR_DIM]),
            Err(WriterError::ForeignKey {
                expected: KEY,
                found: foreign
            })
        );
        assert_eq!(writer.len(), FRAME_MAX_ROWS);

        let taken = writer.take_body().unwrap().unwrap();
        assert_eq!(taken.rows(), FRAME_MAX_ROWS);
        assert_eq!(decode_body(&taken.body).unwrap(), expected);
        assert_eq!(taken.row_ids, row_ids(&taken.body).unwrap());
        assert_eq!(writer.len(), 0);
        assert!(!writer.is_full());
        assert_eq!(writer.take_body().unwrap(), None);

        writer.push(KEY, 7, [-7.0; VECTOR_DIM]).unwrap();
        assert_eq!(writer.len(), 1);
        let next = writer.take_body().unwrap().unwrap();
        assert_eq!(next.key, KEY);
        assert_eq!(next.rows(), 1);
        assert_eq!(next.row_ids, vec![7]);
        assert_eq!(
            decode_body(&next.body).unwrap(),
            vec![(7, [-7.0; VECTOR_DIM])]
        );
        assert_eq!(writer.take_body().unwrap(), None);
    }
}
