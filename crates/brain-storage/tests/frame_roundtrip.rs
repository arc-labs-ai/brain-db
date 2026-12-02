//! Rows retain their values and arrival order across publication and reopening.

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs::OpenOptions;
    use std::path::Path;

    use brain_core::{SpaceId, SubjectId, VECTOR_DIM};
    use brain_storage::frames::compact::{plan_rewrite, CompactionIntent};
    use brain_storage::frames::pipeline::{
        FrameAppender, FrameBinding, FrameSealer, PipelineError, Placement,
    };
    use brain_storage::frames::segment::{read_tip, write_tip, SegmentError, VectorSegment};
    use brain_storage::frames::writer::{FrameKey, FrameWriter};
    use brain_storage::frames::{
        decode_body, score_body, FrameError, Tip, FRAME_LEN_BYTES, FRAME_MAX_ROWS,
        FRAME_NONCE_BYTES,
    };
    use brain_storage::layout::SpacePaths;

    const KEY: FrameKey = FrameKey {
        space: SpaceId(uuid::Uuid::from_bytes([1; 16])),
        subject: Some(SubjectId::from_bytes([2; 16])),
    };

    const CLASS: &str = "memory_embedding";

    // This identity sealer is a test double and seals nothing. The real key
    // schedule belongs to the keystore; these nonces only identify frame indexes.
    struct IdentitySealer {
        frame_index: u64,
    }

    impl FrameSealer for IdentitySealer {
        fn seal(
            &self,
            key: FrameKey,
            binding: FrameBinding<'_>,
            body: &[u8],
        ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError> {
            assert_eq!(key, KEY);
            assert_eq!(binding.segment, 0);
            assert_eq!(binding.frame_index, self.frame_index);
            assert_eq!(binding.class, CLASS);
            Ok((nonce(self.frame_index), body.to_vec()))
        }
    }

    #[must_use]
    fn nonce(frame_index: u64) -> [u8; FRAME_NONCE_BYTES] {
        let mut nonce = [0; FRAME_NONCE_BYTES];
        nonce[..8].copy_from_slice(&frame_index.to_le_bytes());
        nonce
    }

    #[must_use]
    fn space(namespace_root: &Path) -> SpacePaths {
        SpacePaths::at(namespace_root, KEY.space)
    }

    #[must_use]
    fn vector(row_id: u128) -> [f32; VECTOR_DIM] {
        std::array::from_fn(|lane| match lane % 4 {
            0 => row_id as f32,
            1 => -2.0,
            2 => 3.0,
            _ => (row_id % 7) as f32,
        })
    }

    #[must_use]
    fn query() -> [f32; VECTOR_DIM] {
        std::array::from_fn(|lane| match lane % 4 {
            0 => 0.5,
            1 => -2.0,
            2 => 3.0,
            _ => -1.0,
        })
    }

    #[must_use]
    fn expected_score(row_id: u128) -> f32 {
        // Each of 256 four-lane blocks contributes id/2 + 4 + 9 - id%7.
        256.0 * (row_id as f32 * 0.5 + 13.0 - (row_id % 7) as f32)
    }

    fn write_rows(
        pipeline: &mut FrameAppender,
        row_ids: impl IntoIterator<Item = u128>,
    ) -> Vec<Placement> {
        let mut placements = Vec::new();
        for row_id in row_ids {
            let sealer = IdentitySealer {
                frame_index: pipeline.tip().frames,
            };
            placements.extend(pipeline.push(&sealer, KEY, row_id, vector(row_id)).unwrap());
        }
        let sealer = IdentitySealer {
            frame_index: pipeline.tip().frames,
        };
        placements.extend(pipeline.flush(&sealer).unwrap());
        placements
    }

    fn read_bodies(paths: &SpacePaths) -> Vec<Vec<u8>> {
        let segment = VectorSegment::open(paths, KEY.space, 0).unwrap();
        let frames = segment.read_all().unwrap();
        assert_eq!(segment.frame_count(), u64::try_from(frames.len()).unwrap());
        frames
            .into_iter()
            .enumerate()
            .map(
                |(
                    index,
                    brain_storage::frames::segment::SegmentFrame {
                        nonce: found_nonce,
                        sealed: body,
                        ..
                    },
                )| {
                    assert_eq!(found_nonce, nonce(u64::try_from(index).unwrap()));
                    body
                },
            )
            .collect()
    }

    fn assert_rows(bodies: &[Vec<u8>], expected_ids: &[u128]) {
        assert_eq!(VECTOR_DIM, 1024);
        let mut decoded = Vec::new();
        let mut scores = BTreeMap::new();
        for body in bodies {
            decoded.extend(decode_body(body).unwrap());
            for (row_id, score) in score_body(body, &query()).unwrap() {
                assert_eq!(score, expected_score(row_id), "row {row_id}");
                assert_eq!(scores.insert(row_id, score), None, "duplicate row {row_id}");
            }
        }
        let expected_rows: Vec<_> = expected_ids
            .iter()
            .map(|&row_id| (row_id, vector(row_id)))
            .collect();
        let expected_scores: BTreeMap<_, _> = expected_ids
            .iter()
            .map(|&row_id| (row_id, expected_score(row_id)))
            .collect();
        assert_eq!(decoded, expected_rows);
        assert_eq!(scores, expected_scores);
        assert_eq!(scores.len(), expected_ids.len());
    }

    #[test]
    fn rows_written_are_rows_read() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        assert_eq!(pipeline.tip(), Tip::empty());
        let placements = write_rows(&mut pipeline, 0..600);
        assert_eq!(pipeline.staged(), 0);
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 0,
                frames: 3,
                rows: 600
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        assert_eq!(
            pipeline.flush(&IdentitySealer { frame_index: 3 }).unwrap(),
            Vec::<Placement>::new(),
        );
        drop(pipeline);

        let bodies = read_bodies(&paths);
        let frame_rows: Vec<_> = bodies
            .iter()
            .map(|body| decode_body(body).unwrap().len())
            .collect();
        assert_eq!(frame_rows, vec![FRAME_MAX_ROWS, FRAME_MAX_ROWS, 88]);
        assert_rows(&bodies, &(0..600).collect::<Vec<_>>());

        let segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        let mut expected_placements = Vec::new();
        for brain_storage::frames::segment::SegmentFrame {
            offset,
            sealed: body,
            ..
        } in segment.read_all().unwrap()
        {
            for (index, (row_id, _)) in decode_body(&body).unwrap().into_iter().enumerate() {
                expected_placements.push(Placement {
                    key: KEY,
                    row_id,
                    segment: 0,
                    frame_offset: offset,
                    row_index: u16::try_from(index).unwrap(),
                });
            }
        }
        assert_eq!(placements.len(), 600);
        assert_eq!(placements, expected_placements);
    }

    #[test]
    fn publication_and_reopening_preserve_ids_with_equal_low_64_bits() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let first = 1u128;
        let second = first | (1u128 << 64);
        let placements = {
            let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            write_rows(&mut pipeline, [first, second])
        };
        assert_eq!(
            placements.iter().map(|row| row.row_id).collect::<Vec<_>>(),
            vec![first, second]
        );
        assert_ne!(placements[0].row_id, placements[1].row_id);
        let reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        assert_eq!(
            reopened.tip(),
            Tip {
                sequence: 0,
                frames: 1,
                rows: 2
            }
        );
        assert_rows(&read_bodies(&paths), &[first, second]);
    }

    #[test]
    fn a_reopen_resumes_the_tip_and_appends_after_it() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let earlier_tip = {
            let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            assert_eq!(write_rows(&mut pipeline, 0..300).len(), 300);
            pipeline.tip()
        };
        assert_eq!(
            earlier_tip,
            Tip {
                sequence: 0,
                frames: 2,
                rows: 300
            }
        );
        let earlier_bytes = std::fs::read(paths.vector_segment(0)).unwrap();

        let mut reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        assert_eq!(reopened.tip(), earlier_tip);
        assert_eq!(read_tip(&paths).unwrap(), earlier_tip);
        let placements = write_rows(&mut reopened, 300..400);
        assert_eq!(placements.len(), 100);
        assert_eq!(
            placements[0],
            Placement {
                key: KEY,
                row_id: 300,
                segment: 0,
                frame_offset: u64::try_from(earlier_bytes.len()).unwrap(),
                row_index: 0,
            },
        );
        assert_eq!(
            reopened.tip(),
            Tip {
                sequence: 0,
                frames: 3,
                rows: 400
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), reopened.tip());
        drop(reopened);

        let appended_bytes = std::fs::read(paths.vector_segment(0)).unwrap();
        assert!(appended_bytes.len() > earlier_bytes.len());
        assert_eq!(
            &appended_bytes[..earlier_bytes.len()],
            earlier_bytes.as_slice()
        );
        assert_rows(&read_bodies(&paths), &(0..400).collect::<Vec<_>>());
    }

    #[test]
    fn a_crash_before_the_tip_is_written_loses_the_frame_not_the_store() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        {
            let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            assert_eq!(write_rows(&mut pipeline, 0..300).len(), 300);
            assert_eq!(
                pipeline.tip(),
                Tip {
                    sequence: 0,
                    frames: 2,
                    rows: 300
                }
            );
        }
        let published_tip = read_tip(&paths).unwrap();
        {
            let mut writer = FrameWriter::new(KEY);
            for row_id in 300..400 {
                writer.push(KEY, row_id, vector(row_id)).unwrap();
            }
            let body = writer.take_body().unwrap().unwrap();
            assert_eq!(body.rows(), 100);
            assert_eq!(body.row_ids, (300..400).collect::<Vec<_>>());
            let (nonce, sealed) = IdentitySealer {
                frame_index: published_tip.frames,
            }
            .seal(
                body.key,
                FrameBinding {
                    segment: 0,
                    frame_index: published_tip.frames,
                    class: CLASS,
                },
                &body.body,
            )
            .unwrap();
            let mut segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
            let earlier_end = segment.bytes();
            assert_eq!(segment.append_sealed(&nonce, &sealed).unwrap(), earlier_end);
            assert_eq!(segment.frame_count(), 3);
            // The crash occurs after durable append and before publishing its tip.
        }

        assert_eq!(read_tip(&paths).unwrap(), published_tip);
        let segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        assert_eq!(segment.frame_count(), 3);
        let published_bodies: Vec<_> = segment
            .read_all()
            .unwrap()
            .into_iter()
            .take(usize::try_from(published_tip.frames).unwrap())
            .map(|brain_storage::frames::segment::SegmentFrame { sealed: body, .. }| body)
            .collect();
        assert_rows(&published_bodies, &(0..300).collect::<Vec<_>>());
        drop(segment);

        // An unpublished tail must not prevent opening the published store.
        let reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS)
            .expect("reopening must recover a durable frame beyond the published tip");
        assert_eq!(reopened.tip(), published_tip);
        assert_eq!(
            read_tip(&paths).unwrap(),
            Tip {
                sequence: 0,
                frames: 2,
                rows: 300
            }
        );
    }

    #[test]
    fn a_truncated_trailing_frame_is_reported_not_swallowed() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        {
            let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            assert_eq!(write_rows(&mut pipeline, 0..600).len(), 600);
        }
        let segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        let frames = segment.read_all().unwrap();
        assert_eq!(frames.len(), 3);
        let brain_storage::frames::segment::SegmentFrame {
            offset: last_offset,
            sealed: last_body,
            ..
        } = &frames[2];
        let available = last_body.len().checked_div(2).unwrap();
        let truncated_length = last_offset
            .checked_add(u64::try_from(FRAME_NONCE_BYTES).unwrap())
            .and_then(|bytes| bytes.checked_add(u64::try_from(FRAME_LEN_BYTES).unwrap()))
            .and_then(|bytes| bytes.checked_add(u64::try_from(available).unwrap()))
            .unwrap();
        let file = OpenOptions::new()
            .write(true)
            .open(paths.vector_segment(0))
            .unwrap();
        file.set_len(truncated_length).unwrap();
        file.sync_all().unwrap();
        drop(file);

        match segment.read_all().unwrap_err() {
            SegmentError::Frame(FrameError::FramingTruncated {
                offset,
                claimed,
                available: found,
            }) => {
                assert_eq!(offset, usize::try_from(*last_offset).unwrap());
                assert_eq!(claimed, last_body.len());
                assert_eq!(found, available);
                assert!(found < claimed);
            }
            refusal => panic!("expected a truncated frame refusal, found {refusal:?}"),
        }
        let mut intact_bodies = Vec::new();
        for brain_storage::frames::segment::SegmentFrame {
            offset,
            nonce: expected_nonce,
            sealed: expected_body,
            ..
        } in &frames[..2]
        {
            let (found_nonce, found_body) = segment.read_at(*offset).unwrap();
            assert_eq!(found_nonce, *expected_nonce);
            assert_eq!(&found_body, expected_body);
            intact_bodies.push(found_body);
        }
        assert_rows(&intact_bodies, &(0..512).collect::<Vec<_>>());
        assert_eq!(
            read_tip(&paths).unwrap(),
            Tip {
                sequence: 0,
                frames: 3,
                rows: 600
            }
        );
    }

    #[test]
    fn recovery_truncates_only_the_active_tail_and_preserves_closed_frames_byte_identically() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let placements = {
            let mut appender = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            write_rows(&mut appender, 0..600)
        };
        let closed_bytes = std::fs::read(paths.vector_segment(0)).unwrap();
        let last = *placements.last().unwrap();
        let closed = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        let closed_frames = closed.frame_count();
        assert_eq!(closed_frames, 3);
        let expected_frame = closed.read_at(last.frame_offset).unwrap();
        drop(closed);

        let mut active = VectorSegment::create_exclusive(&paths, KEY.space, 7).unwrap();
        let body = brain_storage::frames::encode_body(&[(700, vector(700))]).unwrap();
        active.append_sealed(&nonce(0), &body).unwrap();
        let active_bytes = std::fs::read(paths.vector_segment(7)).unwrap();
        for index in [1, 2] {
            active
                .append_sealed(&nonce(index), b"unpublished seal")
                .unwrap();
        }
        drop(active);
        let tip = Tip {
            sequence: 7,
            frames: 1,
            rows: 1,
        };
        assert!(closed_frames > tip.frames);
        write_tip(&paths, tip).unwrap();
        let tip_bytes = std::fs::read(paths.tip()).unwrap();

        for _ in 0..2 {
            let reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            assert_eq!(reopened.tip(), tip);
            assert_eq!(
                std::fs::read(paths.vector_segment(7)).unwrap(),
                active_bytes
            );
            assert_eq!(
                std::fs::read(paths.vector_segment(0)).unwrap(),
                closed_bytes
            );
            assert_eq!(std::fs::read(paths.tip()).unwrap(), tip_bytes);
            let closed = VectorSegment::open(&paths, KEY.space, 0).unwrap();
            assert_eq!(closed.frame_count(), 3);
            let frame = closed.read_at(last.frame_offset).unwrap();
            assert_eq!(frame, expected_frame);
            let rows = decode_body(&frame.1).unwrap();
            assert_eq!(
                rows[usize::from(last.row_index)],
                (last.row_id, vector(last.row_id))
            );
            assert_rows(&read_bodies(&paths), &(0..600).collect::<Vec<_>>());
            let active = VectorSegment::open(&paths, KEY.space, 7).unwrap();
            assert_eq!(active.frame_count(), 1);
            assert_eq!(active.read_all().unwrap()[0].sealed, body);
        }
    }

    #[test]
    fn retiring_a_preceding_segment_preserves_the_tip_and_the_active_segment_reopens() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        {
            let mut appender = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            write_rows(&mut appender, 0..300);
        }
        let mut active = VectorSegment::create_exclusive(&paths, KEY.space, 7).unwrap();
        let body = brain_storage::frames::encode_body(&[(700, vector(700))]).unwrap();
        active.append_sealed(&nonce(0), &body).unwrap();
        drop(active);
        let tip = Tip {
            sequence: 7,
            frames: 1,
            rows: 1,
        };
        write_tip(&paths, tip).unwrap();
        let tip_bytes = std::fs::read(paths.tip()).unwrap();
        let active_bytes = std::fs::read(paths.vector_segment(7)).unwrap();
        assert_eq!(
            FrameAppender::open(paths.clone(), KEY.space, CLASS)
                .unwrap()
                .tip(),
            tip
        );

        assert!(VectorSegment::retire(&paths, KEY.space, 0).unwrap());
        assert!(!paths.vector_segment(0).exists());
        assert_eq!(std::fs::read(paths.tip()).unwrap(), tip_bytes);
        for _ in 0..2 {
            let reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            assert_eq!(reopened.tip(), tip);
            assert_eq!(read_tip(&paths).unwrap(), tip);
            assert_eq!(std::fs::read(paths.tip()).unwrap(), tip_bytes);
            assert_eq!(
                std::fs::read(paths.vector_segment(7)).unwrap(),
                active_bytes
            );
            let active = VectorSegment::open(&paths, KEY.space, 7).unwrap();
            assert_eq!(active.frame_count(), 1);
            assert_eq!(active.read_all().unwrap()[0].sealed, body);
        }
    }

    #[test]
    fn compaction_drops_forgotten_rows_and_the_survivors_still_read() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        {
            let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            assert_eq!(write_rows(&mut pipeline, 0..400).len(), 400);
        }
        let bodies = read_bodies(&paths);
        let live: BTreeSet<_> = (0..125).chain(275..400).collect();
        let forgotten: BTreeSet<_> = (125..275).collect();
        let (rewritten, report) = plan_rewrite(&bodies, &live, CompactionIntent::Erase).unwrap();
        assert_eq!(report.frames_read, 2);
        assert_eq!(report.frames_written, 1);
        assert_eq!(report.rows_dropped, 150);
        assert_eq!(report.rows_kept, 250);
        assert!(report.frames_written < report.frames_read);
        assert_eq!(rewritten.len(), 1);
        let input_bytes = bodies
            .iter()
            .fold(0usize, |bytes, body| bytes.saturating_add(body.len()));
        let output_bytes = rewritten
            .iter()
            .fold(0usize, |bytes, body| bytes.saturating_add(body.len()));
        assert_eq!(
            report.bytes_reclaimed,
            u64::try_from(input_bytes.saturating_sub(output_bytes)).unwrap(),
        );
        for body in &rewritten {
            for (row_id, _) in decode_body(body).unwrap() {
                assert!(!forgotten.contains(&row_id), "forgotten row {row_id}");
            }
        }
        let expected_ids: Vec<_> = live.iter().copied().collect();
        assert_rows(&rewritten, &expected_ids);

        let replacement_paths = space(&directory.path().join("rewrite"));
        let mut replacement = VectorSegment::open(&replacement_paths, KEY.space, 0).unwrap();
        let mut tip = Tip::empty();
        for body in &rewritten {
            let (nonce, sealed) = IdentitySealer {
                frame_index: tip.frames,
            }
            .seal(
                KEY,
                FrameBinding {
                    segment: 0,
                    frame_index: tip.frames,
                    class: CLASS,
                },
                body,
            )
            .unwrap();
            replacement.append_sealed(&nonce, &sealed).unwrap();
            tip = tip.appended(u64::try_from(decode_body(body).unwrap().len()).unwrap());
        }
        write_tip(&replacement_paths, tip).unwrap();
        assert_eq!(
            tip,
            Tip {
                sequence: 0,
                frames: 1,
                rows: 250
            }
        );
        drop(replacement);
        let reopened = FrameAppender::open(replacement_paths.clone(), KEY.space, CLASS).unwrap();
        assert_eq!(reopened.tip(), tip);
        assert_rows(&read_bodies(&replacement_paths), &expected_ids);
    }
}
