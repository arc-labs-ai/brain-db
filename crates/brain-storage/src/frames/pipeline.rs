//! Publish vector frames in arrival order under one space and subject key.
//!
//! Publication order is seal → append → fsync → advance and persist the tip.
//! `VectorSegment::append_sealed` completes the append and fsync before it
//! returns. Only then may this pipeline publish a tip covering that frame.
//! A reader must never prove coverage over bytes a crash could remove.

use std::fs;
use std::io;
use std::path::PathBuf;

use brain_core::VECTOR_DIM;

use super::format::SEGMENT_HEADER_BYTES;
use super::segment::{read_tip, write_tip, SegmentError, VectorSegment};
use super::writer::{FrameKey, FrameWriter, WriterError};
use super::{Tip, FRAME_LEN_BYTES, FRAME_MAX_ROWS, FRAME_NONCE_BYTES};
use crate::layout::SpacePaths;

/// Seals a frame body for one `FrameKey`.
pub trait FrameSealer {
    /// Returns the nonce used and the sealed bytes, including the tag.
    fn seal(
        &self,
        key: FrameKey,
        body: &[u8],
    ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError>;
}

/// Where one row's vector landed, for the pointer table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    pub row_id: u128,
    pub segment: u64,
    pub frame_offset: u64,
    pub row_index: u16,
}

/// A refused frame write, seal, or coverage publication.
#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Writer(#[from] WriterError),
    #[error(transparent)]
    Segment(#[from] SegmentError),
    #[error("seal refused for frame key {key:?}: {source}")]
    Seal {
        key: FrameKey,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("vector segment {} has no canonical sequence name", path.display())]
    InvalidSegmentName { path: PathBuf },
    #[error("vector segment {} is not a regular file", path.display())]
    InvalidSegmentFile { path: PathBuf },
    #[error("{frames} preceding frames plus {segment_frames} segment frames exceed the counter")]
    FrameCountOverflow { frames: u64, segment_frames: u64 },
    /// The published tip names frames missing from the durable segments.
    #[error("tip publishes {tip_frames} frames but segments contain only {segment_frames}; published frames are missing")]
    TipFrameCountMismatch {
        tip_frames: u64,
        segment_frames: u64,
    },
    #[error("tip {tip:?} cannot count another frame containing {rows} rows")]
    TipOverflow { tip: Tip, rows: u64 },
    #[error("flush must publish the durable frame's pending tip {tip:?} before accepting rows")]
    TipPublicationPending { tip: Tip },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SegmentSequence(u64);

#[derive(Debug)]
enum FrameStage {
    Collecting(Vec<(u128, [f32; VECTOR_DIM])>),
    Publishing {
        tip: Tip,
        placements: Vec<Placement>,
    },
}

/// One exclusively owned writer for a space, under a fixed subject key.
///
/// The caller serializes all segment and tip writers for this space, including
/// other processes, and supplies paths belonging to `key.space`. Staged rows
/// remain in arrival order. `FrameWriter` produces each frame's body without
/// taking ownership of the pipeline's staged rows before sealing succeeds.
///
/// The order is seal → append → fsync → advance and persist the tip. A failed
/// seal preserves staged rows and the tip. A push that would complete a frame
/// is accepted only after its seal succeeds; retrying a refused push does not
/// duplicate its row. After a successful append, a failed tip publication
/// retains the placements, and `flush` retries publication without resealing
/// or appending. New rows are refused until that publication succeeds.
///
/// Appends use the newest segment. No segment rotation policy is imposed.
#[derive(Debug)]
pub struct FramePipeline {
    paths: SpacePaths,
    segment: VectorSegment,
    writer: FrameStage,
    key: FrameKey,
    tip: Tip,
    sequence: SegmentSequence,
}

impl FramePipeline {
    /// Open a space's pipeline, resuming the tip and the newest segment.
    ///
    /// Complete frames beyond the persisted tip are truncated and the affected
    /// files synced before accepting appends. No committed pointer can name an
    /// unpublished frame, so discarding that tail preserves every published row.
    /// The tip's frame and row counts remain unchanged. A tip publishing more
    /// frames than the segments contain is refused as missing durable frames.
    pub fn open(paths: SpacePaths, key: FrameKey) -> Result<Self, PipelineError> {
        let tip = read_tip(&paths)?;
        let sequences = segment_sequences(&paths)?;
        let sequence = match sequences.last() {
            Some(&sequence) => sequence,
            None => SegmentSequence(0),
        };
        let mut frames = 0u64;
        let mut preceding_segments = Vec::new();
        for &preceding in &sequences {
            if preceding == sequence {
                continue;
            }
            let segment = VectorSegment::open(&paths, key.space, preceding.0)?;
            frames = count_frames(frames, segment.frame_count())?;
            preceding_segments.push((preceding, segment.frame_count()));
        }
        let mut segment = VectorSegment::open(&paths, key.space, sequence.0)?;
        let segment_frames = count_frames(frames, segment.frame_count())?;
        if segment_frames < tip.frames {
            return Err(PipelineError::TipFrameCountMismatch {
                tip_frames: tip.frames,
                segment_frames,
            });
        }
        if segment_frames > tip.frames {
            let mut published_frames = tip.frames;
            for (preceding, frame_count) in preceding_segments {
                let retained_frames = published_frames.min(frame_count);
                if retained_frames < frame_count {
                    let preceding_segment = VectorSegment::open(&paths, key.space, preceding.0)?;
                    truncate_unpublished_frames(
                        &paths,
                        preceding,
                        &preceding_segment,
                        retained_frames,
                    )?;
                }
                published_frames = published_frames.saturating_sub(retained_frames);
            }
            truncate_unpublished_frames(&paths, sequence, &segment, published_frames)?;
            segment = VectorSegment::open(&paths, key.space, sequence.0)?;
        }
        Ok(Self {
            paths,
            segment,
            writer: FrameStage::Collecting(Vec::new()),
            key,
            tip,
            sequence,
        })
    }

    /// Stage one row, returning the placements of any frame it completes.
    ///
    /// While a frame is filling, returns no placements. If sealing refuses a
    /// frame-filling push, the offered row is not accepted and all previously
    /// staged rows remain available. An append failure can require segment
    /// recovery; the journal remains authoritative for unacknowledged writes.
    pub fn push<S: FrameSealer>(
        &mut self,
        sealer: &S,
        row_id: u128,
        vector: [f32; VECTOR_DIM],
    ) -> Result<Vec<Placement>, PipelineError> {
        match &mut self.writer {
            FrameStage::Collecting(rows) => {
                if rows.len().saturating_add(1) < FRAME_MAX_ROWS {
                    rows.push((row_id, vector));
                    return Ok(Vec::new());
                }
            }
            FrameStage::Publishing { tip, .. } => {
                return Err(PipelineError::TipPublicationPending { tip: *tip });
            }
        }
        self.seal_staged(sealer, Some((row_id, vector)))
    }

    /// Seal whatever is staged, however short, and return its placements.
    ///
    /// An idle flush changes nothing. A failed seal keeps all staged rows.
    /// After a failed tip publication, retries publish the already durable
    /// frame and return its saved placements without another append or seal.
    pub fn flush<S: FrameSealer>(&mut self, sealer: &S) -> Result<Vec<Placement>, PipelineError> {
        match &mut self.writer {
            FrameStage::Collecting(_) => self.seal_staged(sealer, None),
            FrameStage::Publishing { tip, placements } => {
                write_tip(&self.paths, *tip)?;
                self.tip = *tip;
                let placements = std::mem::take(placements);
                self.writer = FrameStage::Collecting(Vec::new());
                Ok(placements)
            }
        }
    }

    /// The published tip, counting only frames already sealed and synced.
    #[must_use]
    pub fn tip(&self) -> Tip {
        self.tip
    }

    /// Rows staged but not yet in any frame.
    ///
    /// A reader must cover these from the journal, not from the segments.
    /// Rows awaiting tip publication are already in a durable frame.
    #[must_use]
    pub fn staged(&self) -> usize {
        match &self.writer {
            FrameStage::Collecting(rows) => rows.len(),
            FrameStage::Publishing { .. } => 0,
        }
    }

    fn seal_staged<S: FrameSealer>(
        &mut self,
        sealer: &S,
        additional: Option<(u128, [f32; VECTOR_DIM])>,
    ) -> Result<Vec<Placement>, PipelineError> {
        let rows = match &self.writer {
            FrameStage::Collecting(rows) => rows,
            FrameStage::Publishing { tip, .. } => {
                return Err(PipelineError::TipPublicationPending { tip: *tip });
            }
        };
        let mut writer = FrameWriter::new(self.key);
        for (row_id, vector) in rows.iter().copied().chain(additional) {
            writer.push(self.key, row_id, vector)?;
        }
        let Some(body) = writer.take_body()? else {
            return Ok(Vec::new());
        };
        let rows = body.rows() as u64;
        let overflow = || PipelineError::TipOverflow {
            tip: self.tip,
            rows,
        };
        let tip = Tip {
            frames: self.tip.frames.checked_add(1).ok_or_else(overflow)?,
            rows: self.tip.rows.checked_add(rows).ok_or_else(overflow)?,
        };
        let (nonce, sealed) = sealer.seal(body.key, &body.body)?;
        let frame_offset = self.segment.append_sealed(&nonce, &sealed)?;
        let placements = (0u16..)
            .zip(body.row_ids)
            .map(|(row_index, row_id)| Placement {
                row_id,
                segment: self.sequence.0,
                frame_offset,
                row_index,
            })
            .collect();
        self.writer = FrameStage::Publishing { tip, placements };
        self.flush(sealer)
    }
}

fn truncate_unpublished_frames(
    paths: &SpacePaths,
    sequence: SegmentSequence,
    segment: &VectorSegment,
    published_frames: u64,
) -> Result<(), PipelineError> {
    let mut published_end = SEGMENT_HEADER_BYTES as u64;
    for _ in 0..published_frames {
        let (_, sealed) = segment.read_at(published_end)?;
        published_end = published_end
            .checked_add(FRAME_NONCE_BYTES as u64)
            .and_then(|bytes| bytes.checked_add(FRAME_LEN_BYTES as u64))
            .and_then(|bytes| bytes.checked_add(sealed.len() as u64))
            .ok_or(SegmentError::ByteCountOverflow {
                offset: published_end,
                sealed: sealed.len(),
            })?;
    }
    let file = fs::OpenOptions::new()
        .write(true)
        .open(paths.vector_segment(sequence.0))?;
    file.set_len(published_end)?;
    file.sync_all()?;
    Ok(())
}

fn count_frames(frames: u64, segment_frames: u64) -> Result<u64, PipelineError> {
    frames
        .checked_add(segment_frames)
        .ok_or(PipelineError::FrameCountOverflow {
            frames,
            segment_frames,
        })
}

fn segment_sequences(paths: &SpacePaths) -> Result<Vec<SegmentSequence>, PipelineError> {
    let entries = match fs::read_dir(paths.vectors()) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut sequences = Vec::new();
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("vec") {
            continue;
        }
        let invalid_name = || PipelineError::InvalidSegmentName { path: path.clone() };
        let sequence = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(invalid_name)?
            .parse::<u64>()
            .map_err(|_| invalid_name())?;
        if path != paths.vector_segment(sequence) {
            return Err(invalid_name());
        }
        if !entry.file_type()?.is_file() {
            return Err(PipelineError::InvalidSegmentFile { path });
        }
        sequences.push(SegmentSequence(sequence));
    }
    sequences.sort_unstable();
    Ok(sequences)
}

#[cfg(test)]
mod tests {
    use super::super::format::SEGMENT_HEADER_BYTES;
    use super::super::{decode_body, encode_body, row_ids};
    use super::*;
    use brain_core::{SpaceId, SubjectId};

    const KEY: FrameKey = FrameKey {
        space: SpaceId(uuid::Uuid::from_bytes([1; 16])),
        subject: SubjectId::from_bytes([2; 16]),
    };
    const NONCE: [u8; FRAME_NONCE_BYTES] = [7; FRAME_NONCE_BYTES];

    /// Identity sealing with a fixed nonce is a test double, not encryption.
    struct IdentitySealer;

    impl FrameSealer for IdentitySealer {
        fn seal(
            &self,
            key: FrameKey,
            body: &[u8],
        ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError> {
            assert_eq!(key, KEY);
            Ok((NONCE, body.to_vec()))
        }
    }

    struct RefusingSealer;

    impl FrameSealer for RefusingSealer {
        fn seal(
            &self,
            key: FrameKey,
            _body: &[u8],
        ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError> {
            Err(PipelineError::Seal {
                key,
                source: Box::new(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "seal refused",
                )),
            })
        }
    }

    fn space(root: &std::path::Path) -> SpacePaths {
        SpacePaths::at(root, KEY.space)
    }

    fn assert_placements(paths: &SpacePaths, placements: &[Placement]) {
        for placement in placements {
            let segment = VectorSegment::open(paths, KEY.space, placement.segment).unwrap();
            let (nonce, body) = segment.read_at(placement.frame_offset).unwrap();
            assert_eq!(nonce, NONCE);
            let ids = row_ids(&body).unwrap();
            assert_eq!(ids[usize::from(placement.row_index)], placement.row_id);
        }
    }

    #[test]
    fn filling_a_frame_publishes_all_rows_at_one_offset() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        assert_eq!(pipeline.tip(), Tip::empty());
        assert_eq!(pipeline.staged(), 0);
        assert_eq!(pipeline.flush(&RefusingSealer).unwrap(), Vec::new());
        assert!(!paths.tip().exists());

        for row_id in 0..FRAME_MAX_ROWS.saturating_sub(1) {
            let placements = pipeline
                .push(&RefusingSealer, row_id as u128, [row_id as f32; VECTOR_DIM])
                .unwrap();
            assert_eq!(placements, Vec::new());
            assert_eq!(pipeline.staged(), row_id.saturating_add(1));
            assert_eq!(pipeline.tip(), Tip::empty());
            assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
            assert_eq!(pipeline.segment.frame_count(), 0);
        }
        let last = FRAME_MAX_ROWS.saturating_sub(1);
        let placements = pipeline
            .push(&IdentitySealer, last as u128, [last as f32; VECTOR_DIM])
            .unwrap();
        assert_eq!(placements.len(), FRAME_MAX_ROWS);
        for (index, placement) in placements.iter().enumerate() {
            assert_eq!(
                *placement,
                Placement {
                    row_id: index as u128,
                    segment: 0,
                    frame_offset: SEGMENT_HEADER_BYTES as u64,
                    row_index: index as u16,
                }
            );
        }
        assert_eq!(pipeline.staged(), 0);
        assert_eq!(
            pipeline.tip(),
            Tip {
                frames: 1,
                rows: 256
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        assert_eq!(pipeline.segment.frame_count(), 1);
        assert_placements(&paths, &placements);
    }

    #[test]
    fn partial_flush_publishes_once_and_reopen_continues_the_segment() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        for row_id in [90, 3, 90] {
            assert_eq!(
                pipeline
                    .push(&IdentitySealer, row_id, [2.0; VECTOR_DIM])
                    .unwrap(),
                Vec::new()
            );
        }
        let first = pipeline.flush(&IdentitySealer).unwrap();
        assert_eq!(
            first
                .iter()
                .map(|placement| placement.row_id)
                .collect::<Vec<_>>(),
            vec![90, 3, 90]
        );
        assert_eq!(
            first
                .iter()
                .map(|placement| placement.row_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(pipeline.tip(), Tip { frames: 1, rows: 3 });
        assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        assert_eq!(pipeline.staged(), 0);
        let append_offset = pipeline.segment.bytes();
        assert_eq!(pipeline.flush(&RefusingSealer).unwrap(), Vec::new());
        assert_eq!(pipeline.tip(), Tip { frames: 1, rows: 3 });
        assert_eq!(pipeline.segment.bytes(), append_offset);
        let segment_bytes = fs::read(paths.vector_segment(0)).unwrap();
        let tip_bytes = fs::read(paths.tip()).unwrap();
        drop(pipeline);

        let mut reopened = FramePipeline::open(paths.clone(), KEY).unwrap();
        assert_eq!(reopened.tip(), Tip { frames: 1, rows: 3 });
        assert_eq!(reopened.staged(), 0);
        assert_eq!(reopened.segment.frame_count(), 1);
        assert_eq!(reopened.segment.bytes(), append_offset);
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), segment_bytes);
        assert_eq!(fs::read(paths.tip()).unwrap(), tip_bytes);
        assert_eq!(
            reopened
                .push(&IdentitySealer, 1, [-1.0; VECTOR_DIM])
                .unwrap(),
            Vec::new()
        );
        assert_eq!(reopened.tip(), Tip { frames: 1, rows: 3 });
        let second = reopened.flush(&IdentitySealer).unwrap();
        assert_eq!(
            second,
            vec![Placement {
                row_id: 1,
                segment: 0,
                frame_offset: append_offset,
                row_index: 0,
            }]
        );
        assert!(append_offset > 0);
        assert_eq!(reopened.tip(), Tip { frames: 2, rows: 4 });
        assert_eq!(read_tip(&paths).unwrap(), reopened.tip());
        assert_eq!(reopened.segment.frame_count(), 2);
        assert_placements(&paths, &first);
        assert_placements(&paths, &second);
    }

    #[test]
    fn several_full_and_partial_frames_count_every_pushed_row() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        let mut placements = Vec::new();
        for row_id in 0..519u128 {
            placements.extend(
                pipeline
                    .push(&IdentitySealer, row_id, [0.5; VECTOR_DIM])
                    .unwrap(),
            );
        }
        assert_eq!(placements.len(), 512);
        assert_eq!(pipeline.staged(), 7);
        assert_eq!(
            pipeline.tip(),
            Tip {
                frames: 2,
                rows: 512
            }
        );
        placements.extend(pipeline.flush(&IdentitySealer).unwrap());
        assert_eq!(placements.len(), 519);
        assert_eq!(
            pipeline.tip(),
            Tip {
                frames: 3,
                rows: 519
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        assert_eq!(pipeline.staged(), 0);
        for (index, placement) in placements.iter().enumerate() {
            assert_eq!(placement.row_id, index as u128);
        }
        for frame in placements.chunks(FRAME_MAX_ROWS) {
            for (index, placement) in frame.iter().enumerate() {
                assert_eq!(placement.row_index, index as u16);
            }
        }
        assert_placements(&paths, &placements);
    }

    #[test]
    fn refused_seals_preserve_partial_rows_and_the_published_tip() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        pipeline
            .push(&IdentitySealer, 8, [8.0; VECTOR_DIM])
            .unwrap();
        pipeline.flush(&IdentitySealer).unwrap();
        pipeline
            .push(&IdentitySealer, 9, [9.0; VECTOR_DIM])
            .unwrap();
        pipeline
            .push(&IdentitySealer, 2, [-2.0; VECTOR_DIM])
            .unwrap();
        let tip = pipeline.tip();
        let bytes = pipeline.segment.bytes();
        for _ in 0..2 {
            assert!(matches!(
                pipeline.flush(&RefusingSealer),
                Err(PipelineError::Seal { key: KEY, .. })
            ));
            assert_eq!(pipeline.tip(), tip);
            assert_eq!(pipeline.staged(), 2);
            assert_eq!(read_tip(&paths).unwrap(), tip);
            assert_eq!(pipeline.segment.bytes(), bytes);
        }
        let placements = pipeline.flush(&IdentitySealer).unwrap();
        assert_eq!(
            placements
                .iter()
                .map(|placement| placement.row_id)
                .collect::<Vec<_>>(),
            vec![9, 2]
        );
        let (_, body) = pipeline
            .segment
            .read_at(placements[0].frame_offset)
            .unwrap();
        assert_eq!(
            decode_body(&body).unwrap(),
            vec![(9, [9.0; VECTOR_DIM]), (2, [-2.0; VECTOR_DIM])]
        );
        assert_eq!(pipeline.tip(), Tip { frames: 2, rows: 3 });
        assert_eq!(pipeline.staged(), 0);
    }

    #[test]
    fn refused_frame_filling_push_can_be_retried_without_losing_or_duplicating_rows() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        for row_id in 0..255u128 {
            pipeline
                .push(&IdentitySealer, row_id, [1.0; VECTOR_DIM])
                .unwrap();
        }
        assert!(matches!(
            pipeline.push(&RefusingSealer, 255, [2.0; VECTOR_DIM]),
            Err(PipelineError::Seal { .. })
        ));
        assert_eq!(pipeline.tip(), Tip::empty());
        assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        assert_eq!(pipeline.staged(), 255);
        assert_eq!(pipeline.segment.bytes(), SEGMENT_HEADER_BYTES as u64);
        let placements = pipeline
            .push(&IdentitySealer, 255, [2.0; VECTOR_DIM])
            .unwrap();
        assert_eq!(placements.len(), 256);
        assert_eq!(
            placements
                .iter()
                .filter(|placement| placement.row_id == 255)
                .count(),
            1
        );
        assert_eq!(
            pipeline.tip(),
            Tip {
                frames: 1,
                rows: 256
            }
        );
        assert_eq!(pipeline.staged(), 0);
        assert_placements(&paths, &placements);
    }

    #[test]
    fn sealing_precedes_appending_and_tip_publication() {
        struct ObservingSealer {
            paths: SpacePaths,
            tip: Tip,
            bytes: u64,
        }
        impl FrameSealer for ObservingSealer {
            fn seal(
                &self,
                key: FrameKey,
                body: &[u8],
            ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError> {
                assert_eq!(read_tip(&self.paths).unwrap(), self.tip);
                assert_eq!(
                    fs::metadata(self.paths.vector_segment(0)).unwrap().len(),
                    self.bytes
                );
                IdentitySealer.seal(key, body)
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        for row_id in [7, 4] {
            let sealer = ObservingSealer {
                paths: paths.clone(),
                tip: pipeline.tip(),
                bytes: pipeline.segment.bytes(),
            };
            pipeline.push(&sealer, row_id, [1.0; VECTOR_DIM]).unwrap();
            let placements = pipeline.flush(&sealer).unwrap();
            assert_eq!(placements.len(), 1);
            assert_placements(&paths, &placements);
            assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        }
        assert_eq!(pipeline.tip(), Tip { frames: 2, rows: 2 });
    }

    #[test]
    fn failed_tip_publication_retries_after_the_durable_append_without_appending_twice() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        pipeline
            .push(&IdentitySealer, 42, [4.2; VECTOR_DIM])
            .unwrap();
        fs::create_dir(paths.tip()).unwrap();
        assert!(matches!(
            pipeline.flush(&IdentitySealer),
            Err(PipelineError::Segment(SegmentError::Io(_)))
        ));
        assert_eq!(pipeline.tip(), Tip::empty());
        assert_eq!(pipeline.staged(), 0);
        let durable = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        assert_eq!(durable.frame_count(), 1);
        assert_eq!(
            row_ids(&durable.read_at(SEGMENT_HEADER_BYTES as u64).unwrap().1).unwrap(),
            vec![42]
        );
        let bytes = durable.bytes();
        assert!(matches!(
            pipeline.push(&IdentitySealer, 99, [9.9; VECTOR_DIM]),
            Err(PipelineError::TipPublicationPending {
                tip: Tip { frames: 1, rows: 1 }
            })
        ));
        fs::remove_dir(paths.tip()).unwrap();
        assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        let placements = pipeline.flush(&RefusingSealer).unwrap();
        assert_eq!(
            placements,
            vec![Placement {
                row_id: 42,
                segment: 0,
                frame_offset: SEGMENT_HEADER_BYTES as u64,
                row_index: 0
            }]
        );
        assert_eq!(pipeline.segment.bytes(), bytes);
        assert_eq!(pipeline.segment.frame_count(), 1);
        assert_eq!(pipeline.tip(), Tip { frames: 1, rows: 1 });
        assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        assert_eq!(pipeline.flush(&RefusingSealer).unwrap(), Vec::new());
        assert_placements(&paths, &placements);
    }

    #[test]
    fn unpublished_tail_is_truncated_idempotently_before_the_next_append() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        for row_ids in [vec![90, 3], vec![7]] {
            for row_id in row_ids {
                pipeline
                    .push(&IdentitySealer, row_id, [row_id as f32; VECTOR_DIM])
                    .unwrap();
            }
            pipeline.flush(&IdentitySealer).unwrap();
        }
        let published_tip = Tip { frames: 2, rows: 3 };
        assert_eq!(pipeline.tip(), published_tip);
        let published_end = pipeline.segment.bytes();
        let published_bytes = fs::read(paths.vector_segment(0)).unwrap();
        let tip_bytes = fs::read(paths.tip()).unwrap();
        drop(pipeline);

        let mut segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        let orphan = encode_body(&[(999, [999.0; VECTOR_DIM])]).unwrap();
        assert_eq!(
            segment.append_sealed(&NONCE, &orphan).unwrap(),
            published_end
        );
        assert_eq!(segment.frame_count(), 3);
        assert!(segment.bytes() > published_end);
        assert_eq!(read_tip(&paths).unwrap(), published_tip);
        drop(segment);

        for _ in 0..2 {
            let reopened = FramePipeline::open(paths.clone(), KEY).unwrap();
            assert_eq!(reopened.tip(), published_tip);
            assert_eq!(reopened.staged(), 0);
            assert_eq!(reopened.segment.frame_count(), 2);
            assert_eq!(reopened.segment.bytes(), published_end);
            assert_eq!(
                fs::metadata(paths.vector_segment(0)).unwrap().len(),
                published_end
            );
            assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), published_bytes);
            assert_eq!(fs::read(paths.tip()).unwrap(), tip_bytes);
        }

        let mut reopened = FramePipeline::open(paths.clone(), KEY).unwrap();
        for (row_id, vector) in [(2, [2.0; VECTOR_DIM]), (1, [-1.0; VECTOR_DIM])] {
            assert_eq!(
                reopened.push(&IdentitySealer, row_id, vector).unwrap(),
                Vec::new()
            );
        }
        let placements = reopened.flush(&IdentitySealer).unwrap();
        assert_eq!(
            placements,
            vec![
                Placement {
                    row_id: 2,
                    segment: 0,
                    frame_offset: published_end,
                    row_index: 0,
                },
                Placement {
                    row_id: 1,
                    segment: 0,
                    frame_offset: published_end,
                    row_index: 1,
                },
            ]
        );
        assert_eq!(reopened.tip(), Tip { frames: 3, rows: 5 });
        assert_eq!(read_tip(&paths).unwrap(), reopened.tip());
        assert_eq!(reopened.segment.frame_count(), 3);
        let frames = reopened.segment.read_all().unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[2].0, published_end);
        let mut rows = Vec::new();
        for (_, nonce, body) in frames {
            assert_eq!(nonce, NONCE);
            rows.extend(decode_body(&body).unwrap());
        }
        assert_eq!(
            rows,
            vec![
                (90, [90.0; VECTOR_DIM]),
                (3, [3.0; VECTOR_DIM]),
                (7, [7.0; VECTOR_DIM]),
                (2, [2.0; VECTOR_DIM]),
                (1, [-1.0; VECTOR_DIM]),
            ]
        );
        assert_placements(&paths, &placements);
    }

    #[test]
    fn an_empty_published_tip_discards_every_unpublished_frame() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        let header = fs::read(paths.vector_segment(0)).unwrap();
        segment.append_sealed(&NONCE, b"unpublished seal").unwrap();
        assert_eq!(segment.frame_count(), 1);
        drop(segment);

        let reopened = FramePipeline::open(paths.clone(), KEY).unwrap();
        assert_eq!(reopened.tip(), Tip::empty());
        assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        assert_eq!(reopened.segment.frame_count(), 0);
        assert_eq!(reopened.segment.bytes(), SEGMENT_HEADER_BYTES as u64);
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), header);
        assert!(!paths.tip().exists());
    }

    #[test]
    fn a_tip_publishing_more_frames_than_the_segment_holds_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        let body = encode_body(&[(7, [7.0; VECTOR_DIM])]).unwrap();
        segment.append_sealed(&NONCE, &body).unwrap();
        drop(segment);
        let tip = Tip { frames: 2, rows: 3 };
        write_tip(&paths, tip).unwrap();
        let segment_bytes = fs::read(paths.vector_segment(0)).unwrap();
        let tip_bytes = fs::read(paths.tip()).unwrap();

        assert!(matches!(
            FramePipeline::open(paths.clone(), KEY),
            Err(PipelineError::TipFrameCountMismatch {
                tip_frames: 2,
                segment_frames: 1,
            })
        ));
        assert_eq!(read_tip(&paths).unwrap(), tip);
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), segment_bytes);
        assert_eq!(fs::read(paths.tip()).unwrap(), tip_bytes);
    }

    #[test]
    fn recovery_discards_unpublished_frames_across_segment_boundaries() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let body = encode_body(&[(7, [7.0; VECTOR_DIM])]).unwrap();
        let mut segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        segment.append_sealed(&NONCE, &body).unwrap();
        let published_bytes = fs::read(paths.vector_segment(0)).unwrap();
        segment.append_sealed(&NONCE, b"unpublished seal").unwrap();
        drop(segment);
        let mut expected_segments = vec![(0, published_bytes)];
        for sequence in [9_999_999_999, 10_000_000_000] {
            let mut segment = VectorSegment::open(&paths, KEY.space, sequence).unwrap();
            expected_segments.push((sequence, fs::read(paths.vector_segment(sequence)).unwrap()));
            segment.append_sealed(&NONCE, b"unpublished seal").unwrap();
        }
        let tip = Tip { frames: 1, rows: 1 };
        write_tip(&paths, tip).unwrap();

        let mut reopened = FramePipeline::open(paths.clone(), KEY).unwrap();
        assert_eq!(reopened.tip(), tip);
        assert_eq!(read_tip(&paths).unwrap(), tip);
        assert_eq!(reopened.segment.frame_count(), 0);
        assert_eq!(reopened.segment.bytes(), SEGMENT_HEADER_BYTES as u64);
        for (sequence, expected) in expected_segments {
            assert_eq!(fs::read(paths.vector_segment(sequence)).unwrap(), expected);
        }
        reopened
            .push(&IdentitySealer, 3, [3.0; VECTOR_DIM])
            .unwrap();
        let placements = reopened.flush(&IdentitySealer).unwrap();
        assert_eq!(
            placements,
            vec![Placement {
                row_id: 3,
                segment: 10_000_000_000,
                frame_offset: SEGMENT_HEADER_BYTES as u64,
                row_index: 0,
            }]
        );
        assert_eq!(reopened.tip(), Tip { frames: 2, rows: 2 });
        assert_eq!(read_tip(&paths).unwrap(), reopened.tip());
        let mut rows = Vec::new();
        for sequence in [0, 9_999_999_999, 10_000_000_000] {
            let segment = VectorSegment::open(&paths, KEY.space, sequence).unwrap();
            for (_, nonce, body) in segment.read_all().unwrap() {
                assert_eq!(nonce, NONCE);
                rows.extend(decode_body(&body).unwrap());
            }
        }
        assert_eq!(rows, vec![(7, [7.0; VECTOR_DIM]), (3, [3.0; VECTOR_DIM])]);
        assert_placements(&paths, &placements);
    }

    #[test]
    fn append_refusal_preserves_the_tip_and_staged_rows() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        pipeline
            .push(&IdentitySealer, 42, [4.2; VECTOR_DIM])
            .unwrap();
        fs::write(paths.vector_segment(0), b"foreign").unwrap();
        assert!(matches!(
            pipeline.flush(&IdentitySealer),
            Err(PipelineError::Segment(SegmentError::SegmentLengthChanged {
                found: 7,
                recorded,
                ..
            })) if recorded == SEGMENT_HEADER_BYTES as u64
        ));
        assert_eq!(pipeline.tip(), Tip::empty());
        assert_eq!(pipeline.staged(), 1);
        assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), b"foreign");
        assert!(matches!(
            pipeline.flush(&IdentitySealer),
            Err(PipelineError::Segment(
                SegmentError::RecoveryRequired { .. }
            ))
        ));
        assert_eq!(pipeline.tip(), Tip::empty());
        assert_eq!(pipeline.staged(), 1);
    }

    #[test]
    fn newest_segment_is_selected_by_numeric_sequence() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let body = encode_body(&[(7, [1.0; VECTOR_DIM])]).unwrap();
        for sequence in [9_999_999_999, 10_000_000_000] {
            let mut segment = VectorSegment::open(&paths, KEY.space, sequence).unwrap();
            segment.append_sealed(&NONCE, &body).unwrap();
        }
        write_tip(&paths, Tip { frames: 2, rows: 2 }).unwrap();
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        let offset = pipeline.segment.bytes();
        pipeline
            .push(&IdentitySealer, 8, [2.0; VECTOR_DIM])
            .unwrap();
        let placements = pipeline.flush(&IdentitySealer).unwrap();
        assert_eq!(
            placements,
            vec![Placement {
                row_id: 8,
                segment: 10_000_000_000,
                frame_offset: offset,
                row_index: 0
            }]
        );
        assert_eq!(pipeline.tip(), Tip { frames: 3, rows: 3 });
        assert_eq!(
            VectorSegment::open(&paths, KEY.space, 9_999_999_999)
                .unwrap()
                .frame_count(),
            1
        );
        assert_placements(&paths, &placements);
    }

    #[test]
    fn malformed_segment_names_and_tip_count_mismatches_are_refused() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        paths.ensure_dirs().unwrap();
        let malformed = paths.vectors().join("7.vec");
        fs::write(&malformed, []).unwrap();
        assert!(
            matches!(FramePipeline::open(paths.clone(), KEY), Err(PipelineError::InvalidSegmentName { path }) if path == malformed)
        );
        fs::remove_file(malformed).unwrap();
        write_tip(&paths, Tip { frames: 1, rows: 1 }).unwrap();
        assert!(matches!(
            FramePipeline::open(paths, KEY),
            Err(PipelineError::TipFrameCountMismatch {
                tip_frames: 1,
                segment_frames: 0
            })
        ));
    }

    #[test]
    fn tip_overflow_refuses_before_sealing_or_appending() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FramePipeline::open(paths.clone(), KEY).unwrap();
        pipeline
            .push(&IdentitySealer, 1, [1.0; VECTOR_DIM])
            .unwrap();
        for tip in [
            Tip {
                frames: u64::MAX,
                rows: 1,
            },
            Tip {
                frames: 1,
                rows: u64::MAX,
            },
        ] {
            pipeline.tip = tip;
            assert!(
                matches!(pipeline.flush(&RefusingSealer), Err(PipelineError::TipOverflow { tip: found, rows: 1 }) if found == tip)
            );
            assert_eq!(pipeline.tip(), tip);
            assert_eq!(pipeline.staged(), 1);
            assert_eq!(pipeline.segment.bytes(), SEGMENT_HEADER_BYTES as u64);
            assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        }
        assert!(matches!(
            count_frames(u64::MAX, 1),
            Err(PipelineError::FrameCountOverflow {
                frames: u64::MAX,
                segment_frames: 1
            })
        ));
    }
}
