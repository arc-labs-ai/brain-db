//! Read pointer-selected vector rows using their memory rows' sealing identities.
//!
//! A frame's bytes do not name its key or payload class. The caller supplies a key
//! identity with each pointer and the appender's class. Pointers, subjects, and
//! liveness must describe one metadata snapshot. Key refusals reduce reported
//! coverage; absent segments report their unreachable rows for pointer refresh.

use brain_core::VECTOR_DIM;
use brain_metadata::frame_crypto::{FrameCrypto, FrameCryptoError};
use brain_metadata::tables::vector_pointer::VectorPointer;
use brain_storage::frames::pipeline::{open_frame, PipelineError};
use brain_storage::frames::segment::{SegmentError, VectorSegment};
use brain_storage::frames::writer::FrameKey;
use brain_storage::layout::SpacePaths;

use super::space_scan::{rescore, FrameRead, Liveness, ScanError, ScanReport};

/// One space's reader for a known payload class and live key source.
///
/// Paths must belong to the crypto scope's space. No plaintext, unwrapped key,
/// or segment handle is retained between scans.
pub struct FrameReader<'a> {
    paths: &'a SpacePaths,
    crypto: FrameCrypto<'a>,
    class: &'a str,
}

impl<'a> FrameReader<'a> {
    /// Read frames sealed for `class`, such as `"memory_embedding"`.
    #[must_use]
    pub const fn new(paths: &'a SpacePaths, crypto: FrameCrypto<'a>, class: &'a str) -> Self {
        Self {
            paths,
            crypto,
            class,
        }
    }

    /// Score only the supplied placements, authenticating each needed frame once.
    ///
    /// Construct each `FrameKey` from the owning space and the optional subject
    /// on its memory row, read in the same snapshot as its pointer and liveness.
    /// A subject pointer requires that subject; an absent subject cannot select
    /// the space key as a fallback. `class` must match the appender's class.
    ///
    /// Requests are grouped by `group_by_frame` through [`rescore`]. Each segment
    /// is opened read-only once per call, and each frame is authenticated once.
    /// Absent segments report their requested rows for a caller to refresh.
    /// Key refusals and unreadable rows retain their refusal counts.
    /// Inconsistent sealing identities in the request refuse the scan.
    pub fn rescore<L: Liveness>(
        &self,
        liveness: &L,
        pointers: &[(u128, VectorPointer, FrameKey)],
        query: &[f32; VECTOR_DIM],
        threshold: f32,
        top_k: usize,
    ) -> Result<(Vec<(u128, f32)>, ScanReport), ScanError> {
        let mut current: Option<(u64, VectorSegment)> = None;
        rescore(
            |sequence, frame_offset, key| {
                let read_error = |source| ScanError::OpenFrame {
                    segment: sequence,
                    frame_offset,
                    source: Box::new(source),
                };
                if current.as_ref().map(|(sequence, _)| *sequence) != Some(sequence) {
                    let segment =
                        match VectorSegment::open_read_only(self.paths, key.space, sequence) {
                            Ok(segment) => segment,
                            Err(SegmentError::Io(error))
                                if error.kind() == std::io::ErrorKind::NotFound =>
                            {
                                return Ok(FrameRead::AbsentSegment);
                            }
                            Err(error) => return Err(read_error(PipelineError::from(error))),
                        };
                    current = Some((sequence, segment));
                }
                let segment = &current.as_ref().expect("requested segment is open").1;
                match open_frame(segment, &self.crypto, key, frame_offset, self.class) {
                    Ok(body) => Ok(FrameRead::Opened(body)),
                    Err(PipelineError::Segment(SegmentError::Io(error)))
                        if error.kind() == std::io::ErrorKind::NotFound =>
                    {
                        Ok(FrameRead::AbsentSegment)
                    }
                    Err(PipelineError::Open { key, source }) => {
                        match source.downcast::<FrameCryptoError>() {
                            Ok(refusal) => Ok(FrameRead::Refused(*refusal)),
                            Err(source) => Err(read_error(PipelineError::Open { key, source })),
                        }
                    }
                    Err(source) => Err(read_error(source)),
                }
            },
            liveness,
            pointers,
            query,
            threshold,
            top_k,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;

    use brain_core::{SpaceId, SubjectId};
    use brain_metadata::tables::entity_mention::MintingFixtureKeys;
    use brain_metadata::tables::scope::RowScope;
    use brain_metadata::tables::vector_pointer::SealedUnder;
    use brain_storage::frames::format::SEGMENT_HEADER_BYTES;
    use brain_storage::frames::pipeline::FrameAppender;

    use super::*;

    const KEY: FrameKey = FrameKey {
        space: SpaceId(uuid::Uuid::from_bytes([1; 16])),
        subject: Some(SubjectId::from_bytes([2; 16])),
    };
    const OTHER: FrameKey = FrameKey {
        subject: Some(SubjectId::from_bytes([3; 16])),
        ..KEY
    };
    const SPACE_KEY: FrameKey = FrameKey {
        subject: None,
        ..KEY
    };
    const CLASS: &str = "memory_embedding";

    #[derive(Default)]
    struct LiveRows(BTreeSet<u128>);

    impl Liveness for LiveRows {
        fn is_live(&self, row_id: u128) -> bool {
            !self.0.contains(&row_id)
        }
    }

    fn scope() -> RowScope {
        RowScope::from_bytes(17, *KEY.space.0.as_bytes())
    }

    fn vector(first: f32, second: f32) -> [f32; VECTOR_DIM] {
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = first;
        vector[1] = second;
        vector
    }

    fn append(
        paths: &SpacePaths,
        crypto: &FrameCrypto<'_>,
        rows: &[(FrameKey, u128, [f32; VECTOR_DIM])],
    ) -> Vec<(u128, VectorPointer, FrameKey)> {
        let mut appender = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        for &(key, row_id, vector) in rows {
            assert!(appender
                .push(crypto, key, row_id, vector)
                .unwrap()
                .is_empty());
        }
        appender
            .flush(crypto)
            .unwrap()
            .into_iter()
            .map(|placement| {
                let sealed_under = if placement.key.subject.is_some() {
                    SealedUnder::Subject
                } else {
                    SealedUnder::Space
                };
                (
                    placement.row_id,
                    VectorPointer::new(
                        placement.segment,
                        placement.frame_offset,
                        placement.row_index,
                        sealed_under,
                    )
                    .unwrap(),
                    placement.key,
                )
            })
            .collect()
    }

    #[test]
    fn appended_frame_scores_only_wanted_rows_with_one_authenticated_open() {
        let directory = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(directory.path(), KEY.space);
        let keys = MintingFixtureKeys::new();
        let crypto = FrameCrypto::new(scope(), &keys);
        let pointers = append(
            &paths,
            &crypto,
            &[
                (KEY, 41, vector(6.0, 8.0)),
                (KEY, 42, vector(4.0, 0.0)),
                (KEY, 43, vector(-1.0, 0.0)),
                (KEY, 44, vector(1000.0, 0.0)),
            ],
        );
        let wanted = [pointers[2], pointers[0], pointers[1]];
        let reader = FrameReader::new(&paths, crypto, CLASS);
        let (hits, report) = reader
            .rescore(&LiveRows::default(), &wanted, &vector(2.0, 0.0), 0.0, 10)
            .unwrap();
        assert_eq!(hits, vec![(42, 1.0), (41, 0.6)]);
        assert_eq!(
            report,
            ScanReport {
                absent_segment_rows: Vec::new(),
                rows_retried_after_reclamation: 0,
                frames_opened: 1,
                frames_refused: 0,
                rows_absent: 0,
                rows_scored: 3,
                rows_dropped_dead: 0,
            },
        );
        let (hits, report) = reader
            .rescore(
                &LiveRows(BTreeSet::from([42])),
                &wanted,
                &vector(2.0, 0.0),
                0.0,
                1,
            )
            .unwrap();
        assert_eq!(hits, vec![(41, 0.6)]);
        assert_eq!(report.rows_dropped_dead, 1);
        assert_eq!(report.rows_scored, 3);
    }

    #[test]
    fn destroyed_subject_is_counted_once_while_other_subject_and_space_frames_score() {
        let directory = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(directory.path(), KEY.space);
        let keys = MintingFixtureKeys::new();
        let crypto = FrameCrypto::new(scope(), &keys);
        let pointers = append(
            &paths,
            &crypto,
            &[
                (KEY, 41, vector(1.0, 0.0)),
                (KEY, 42, vector(2.0, 0.0)),
                (OTHER, 43, vector(3.0, 0.0)),
                (SPACE_KEY, 44, vector(4.0, 0.0)),
            ],
        );
        let reader = FrameReader::new(&paths, crypto, CLASS);
        let query = vector(1.0, 0.0);
        let (_, report) = reader
            .rescore(&LiveRows::default(), &pointers, &query, 0.0, 10)
            .unwrap();
        assert_eq!(report.frames_opened, 3);
        assert_eq!(report.rows_scored, 4);
        assert!(keys.destroy_subject(KEY.subject.unwrap()));
        let (hits, report) = reader
            .rescore(&LiveRows::default(), &pointers, &query, 0.0, 10)
            .unwrap();
        assert_eq!(hits, vec![(43, 1.0), (44, 1.0)]);
        assert_eq!(
            report,
            ScanReport {
                absent_segment_rows: Vec::new(),
                rows_retried_after_reclamation: 0,
                frames_opened: 2,
                frames_refused: 1,
                rows_absent: 0,
                rows_scored: 2,
                rows_dropped_dead: 0,
            },
        );
        assert!(keys.destroy_subject(OTHER.subject.unwrap()));
        let (hits, report) = reader
            .rescore(&LiveRows::default(), &pointers, &query, 0.0, 10)
            .unwrap();
        assert_eq!(hits, vec![(44, 1.0)]);
        assert_eq!(report.frames_refused, 2);
        assert_eq!(report.frames_opened, 1);
    }

    #[test]
    fn wrong_payload_class_is_a_crypto_refusal() {
        let directory = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(directory.path(), KEY.space);
        let keys = MintingFixtureKeys::new();
        let crypto = FrameCrypto::new(scope(), &keys);
        let pointers = append(&paths, &crypto, &[(KEY, 41, vector(1.0, 0.0))]);
        let reader = FrameReader::new(&paths, crypto, "statement_embedding");
        let (hits, report) = reader
            .rescore(&LiveRows::default(), &pointers, &vector(1.0, 0.0), 0.0, 10)
            .unwrap();
        assert!(hits.is_empty());
        assert_eq!(report.frames_refused, 1);
        assert_eq!(report.frames_opened, 0);
        assert_eq!(report.rows_scored, 0);
    }

    #[test]
    fn missing_segment_names_unreachable_rows_without_creating_a_file_or_directory() {
        let directory = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(directory.path(), KEY.space);
        let keys = MintingFixtureKeys::new();
        let reader = FrameReader::new(&paths, FrameCrypto::new(scope(), &keys), CLASS);
        let pointer =
            VectorPointer::new(7, SEGMENT_HEADER_BYTES as u64, 0, SealedUnder::Subject).unwrap();
        let (hits, report) = reader
            .rescore(
                &LiveRows::default(),
                &[(41, pointer, KEY)],
                &vector(1.0, 0.0),
                0.0,
                10,
            )
            .unwrap();
        assert!(hits.is_empty());
        assert_eq!(report.frames_refused, 0);
        assert_eq!(report.absent_segment_rows, vec![(41, 7)]);
        assert!(!paths.root().exists());
    }

    #[test]
    fn incomplete_frame_is_skipped_even_when_the_subject_key_is_destroyed() {
        let directory = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(directory.path(), KEY.space);
        let keys = MintingFixtureKeys::new();
        let crypto = FrameCrypto::new(scope(), &keys);
        let pointers = append(&paths, &crypto, &[(KEY, 41, vector(1.0, 0.0))]);
        let path = paths.vector_segment(pointers[0].1.segment);
        let mut bytes = fs::read(&path).unwrap();
        bytes.pop();
        fs::write(&path, &bytes).unwrap();
        assert!(keys.destroy_subject(KEY.subject.unwrap()));
        let reader = FrameReader::new(&paths, crypto, CLASS);
        let (hits, report) = reader
            .rescore(&LiveRows::default(), &pointers, &vector(1.0, 0.0), 0.0, 10)
            .unwrap();
        assert!(hits.is_empty());
        assert_eq!(report.frames_refused, 1);
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
}
