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
    use brain_storage::journal::apply::{plan_apply, ApplyError, RowWrite, WriteRecord};
    use brain_storage::journal::Journal;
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
            .map(|(index, (_, found_nonce, body))| {
                assert_eq!(found_nonce, nonce(u64::try_from(index).unwrap()));
                body
            })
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
        for (offset, _, body) in segment.read_all().unwrap() {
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
        assert_eq!(reopened.tip(), Tip { frames: 1, rows: 2 });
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
            .map(|(_, _, body)| body)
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
        let (last_offset, _, last_body) = &frames[2];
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
        for (offset, expected_nonce, expected_body) in &frames[..2] {
            let (found_nonce, found_body) = segment.read_at(*offset).unwrap();
            assert_eq!(found_nonce, *expected_nonce);
            assert_eq!(&found_body, expected_body);
            intact_bodies.push(found_body);
        }
        assert_rows(&intact_bodies, &(0..512).collect::<Vec<_>>());
        assert_eq!(
            read_tip(&paths).unwrap(),
            Tip {
                frames: 3,
                rows: 600
            }
        );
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
                frames: 1,
                rows: 250
            }
        );
        drop(replacement);
        let reopened = FrameAppender::open(replacement_paths.clone(), KEY.space, CLASS).unwrap();
        assert_eq!(reopened.tip(), tip);
        assert_rows(&read_bodies(&replacement_paths), &expected_ids);
    }

    #[test]
    fn a_journal_record_replays_into_the_rows_it_described() {
        let directory = tempfile::tempdir().unwrap();
        let journal_path = directory.path().join("namespace.journal");
        let other_subject = FrameKey {
            subject: Some(SubjectId::from_bytes([3; 16])),
            ..KEY
        };
        let writes = [
            WriteRecord {
                namespace_id: 17,
                rows: vec![
                    RowWrite {
                        key: KEY,
                        row_id: 91,
                        sealed_row: vec![0, 255, 0, 17],
                    },
                    RowWrite {
                        key: other_subject,
                        row_id: 7,
                        sealed_row: Vec::new(),
                    },
                ],
            },
            WriteRecord {
                namespace_id: 17,
                rows: vec![
                    RowWrite {
                        key: KEY,
                        row_id: 3,
                        sealed_row: vec![128, 1, 255],
                    },
                    RowWrite {
                        key: other_subject,
                        row_id: u128::MAX,
                        sealed_row: vec![9, 0],
                    },
                ],
            },
        ];
        let payloads: Vec<_> = writes
            .iter()
            .map(|write| write.to_payload().unwrap())
            .collect();
        {
            let mut journal = Journal::open(&journal_path).unwrap();
            assert_eq!(journal.append(&payloads[0]).unwrap(), 1);
            assert_eq!(journal.append(&payloads[1]).unwrap(), 2);
            assert_eq!(journal.durable(), 0);
            assert_eq!(journal.replay_from(0).unwrap(), Vec::new());
            assert_eq!(journal.commit().unwrap(), 2);
        }

        let reopened = Journal::open(&journal_path).unwrap();
        assert_eq!(reopened.durable(), 2);
        let replayed = reopened.replay_from(0).unwrap();
        assert_eq!(replayed.len(), 2);
        let mut parsed = Vec::new();
        for (index, record) in replayed.iter().enumerate() {
            assert_eq!(
                record.sequence,
                u64::try_from(index).unwrap().checked_add(1).unwrap()
            );
            assert_eq!(record.payload, payloads[index]);
            let write = WriteRecord::from_payload(&record.payload).unwrap();
            assert_eq!(write, writes[index]);
            assert_eq!(write.to_payload().unwrap(), record.payload);
            for (actual, expected) in write.rows.iter().zip(&writes[index].rows) {
                assert_eq!(actual.row_id, expected.row_id);
                assert_eq!(actual.sealed_row, expected.sealed_row);
            }
            let mut undeclared = record.payload.clone();
            undeclared.push(0);
            assert_eq!(
                WriteRecord::from_payload(&undeclared),
                Err(ApplyError::TrailingBytes { bytes: 1 }),
            );
            parsed.push((record.sequence, write));
        }
        assert_eq!(reopened.replay_from(1).unwrap(), replayed[1..].to_vec());
        assert_eq!(reopened.replay_from(2).unwrap(), Vec::new());
        let plan = plan_apply(&parsed, &[]).unwrap();
        assert_eq!(
            plan.groups,
            vec![(KEY, vec![91, 3]), (other_subject, vec![7, u128::MAX])]
        );
        assert_eq!(plan.tips, vec![(KEY.space, Tip { frames: 2, rows: 4 })]);
        assert_eq!(plan.watermark, 2);
    }
}
