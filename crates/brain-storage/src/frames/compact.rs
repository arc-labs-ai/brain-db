//! Rewrite opened frame bodies in arrival order, removing rows outside the live set.

use std::collections::BTreeSet;

use super::{decode_body, encode_body, FrameError, FRAME_MAX_ROWS};

/// Why a compaction is running, which decides what it must guarantee.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionIntent {
    /// Reclaim parseable bodies. Unparseable bodies remain in their original
    /// segments for a later pass; this intent cannot certify erasure.
    Reclaim,
    /// Erase. Every row absent from the live set must be absent from the
    /// rewritten segments when the caller completes the rewrite. An
    /// unparseable body refuses the entire plan as an incomplete erasure.
    Erase,
}

/// What one pass did. Under [`CompactionIntent::Erase`] a caller records this
/// as the receipt after installing the rewritten segments and removing the originals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompactionReport {
    /// Input bodies successfully read.
    pub frames_read: u64,
    /// Unparseable input bodies left in their original segments for a later pass.
    pub frames_skipped: u64,
    /// Nonempty output bodies ready to seal.
    pub frames_written: u64,
    /// Full live bodies copied unchanged without re-encoding their rows.
    pub frames_passed_through: u64,
    /// Live rows retained, including repeated row ids.
    pub rows_kept: u64,
    /// Rows absent from the live set.
    pub rows_dropped: u64,
    /// Successfully read input plaintext bytes minus output plaintext bytes.
    /// Skipped bodies contribute no reclaimed bytes.
    /// Nonces, sealed lengths, and authentication tags are excluded.
    pub bytes_reclaimed: u64,
}

/// Plan a rewrite over frame bodies a caller has already opened.
///
/// All bodies must belong to one sealing key, either a subject data key or a
/// space payload key. Survivors from distinct input frames can share an output
/// frame and must be sealed with that same key at the output position. Bodies
/// must be supplied in arrival order. Surviving rows retain their
/// relative order and their vectors, including repeated row ids. Every output
/// body except the last is full; no empty body is emitted.
///
/// `Erase` removes every row absent from `live` or refuses the whole plan if
/// any body cannot be parsed. `Reclaim` removes dead rows from parseable bodies
/// and skips unparseable bodies, counting them in `frames_skipped`. The caller
/// must retain each skipped body's original frame for a later pass; a reclaim
/// report cannot certify erasure. Only rewritten originals may be retired.
/// A full, entirely live body at an output frame boundary passes through unchanged.
/// Packing sparse bodies can reclaim frame headers even when no rows are dropped;
/// an already packed, entirely live input reclaims zero bytes.
///
/// Sealing and opening belong to the keystore. This function returns only the
/// ordered bodies to seal and their report; erasure additionally requires the
/// caller to install them and remove every original plaintext copy.
///
/// # Errors
/// Under [`CompactionIntent::Erase`], returns the [`FrameError`] from any body
/// that fails to decode, without a partial plan or report. The caller must
/// treat that refusal as an incomplete erasure and must not record a receipt.
/// Encoding failures refuse either intent without a partial plan or report.
pub fn plan_rewrite(
    bodies: &[Vec<u8>],
    live: &BTreeSet<u128>,
    intent: CompactionIntent,
) -> Result<(Vec<Vec<u8>>, CompactionReport), FrameError> {
    let mut rewritten = Vec::new();
    let mut pending = Vec::with_capacity(FRAME_MAX_ROWS);
    let mut report = CompactionReport::default();
    let mut input_bytes = 0u64;
    let mut output_bytes = 0u64;

    for body in bodies {
        let rows = match decode_body(body) {
            Ok(rows) => rows,
            Err(error) => match intent {
                CompactionIntent::Erase => return Err(error),
                CompactionIntent::Reclaim => {
                    report.frames_skipped = report.frames_skipped.saturating_add(1);
                    continue;
                }
            },
        };
        report.frames_read = report.frames_read.saturating_add(1);
        input_bytes = input_bytes.saturating_add(body.len() as u64);

        if pending.is_empty()
            && rows.len() == FRAME_MAX_ROWS
            && rows.iter().all(|(id, _)| live.contains(id))
        {
            report.rows_kept = report.rows_kept.saturating_add(rows.len() as u64);
            report.frames_written = report.frames_written.saturating_add(1);
            output_bytes = output_bytes.saturating_add(body.len() as u64);
            rewritten.push(body.clone());
            report.frames_passed_through = report.frames_passed_through.saturating_add(1);
            continue;
        }

        for row in rows {
            if !live.contains(&row.0) {
                report.rows_dropped = report.rows_dropped.saturating_add(1);
                continue;
            }

            report.rows_kept = report.rows_kept.saturating_add(1);
            pending.push(row);
            if pending.len() == FRAME_MAX_ROWS {
                let body = encode_body(&pending)?;
                output_bytes = output_bytes.saturating_add(body.len() as u64);
                report.frames_written = report.frames_written.saturating_add(1);
                rewritten.push(body);
                pending.clear();
            }
        }
    }

    if !pending.is_empty() {
        let body = encode_body(&pending)?;
        output_bytes = output_bytes.saturating_add(body.len() as u64);
        report.frames_written = report.frames_written.saturating_add(1);
        rewritten.push(body);
    }

    report.bytes_reclaimed = input_bytes.saturating_sub(output_bytes);
    Ok((rewritten, report))
}

#[cfg(test)]
mod tests {
    use brain_core::VECTOR_DIM;

    use super::*;
    use crate::frames::{body_bytes, BODY_PREFIX_BYTES};

    const INTENTS: [CompactionIntent; 2] = [CompactionIntent::Reclaim, CompactionIntent::Erase];

    fn row(id: u128) -> (u128, [f32; VECTOR_DIM]) {
        (id, [id as f32; VECTOR_DIM])
    }

    #[test]
    #[cfg_attr(miri, ignore = "Exercises a full 256-row frame using safe code.")]
    fn both_intents_remove_dead_rows_preserve_order_and_refill_frames() {
        let mut bodies = Vec::new();
        let mut expected = Vec::new();
        let mut dropped = BTreeSet::new();
        let mut total_rows = 0u64;

        for frame in 0u128..7 {
            let mut rows = Vec::new();
            for offset in 0u128..100 {
                let id =
                    10_000u128.saturating_sub(frame.saturating_mul(100).saturating_add(offset));
                let row = row(id);
                if offset % 2 == 0 {
                    expected.push(row);
                } else {
                    dropped.insert(id);
                }
                rows.push(row);
                total_rows = total_rows.saturating_add(1);
            }
            bodies.push(encode_body(&rows).unwrap());
        }

        let live = expected.iter().map(|(id, _)| *id).collect();
        for intent in INTENTS {
            let (rewritten, report) = plan_rewrite(&bodies, &live, intent).unwrap();
            let mut actual = Vec::new();
            let mut output_counts = Vec::new();
            for body in &rewritten {
                let rows = decode_body(body).unwrap();
                assert!(rows.iter().all(|(id, _)| !dropped.contains(id)));
                output_counts.push(rows.len());
                actual.extend(rows);
            }

            assert_eq!(actual, expected);
            assert_eq!(output_counts, vec![FRAME_MAX_ROWS, 94]);
            assert_eq!(report.frames_read, 7);
            assert_eq!(report.frames_written, 2);
            assert_eq!(report.frames_skipped, 0);
            assert_eq!(report.frames_passed_through, 0);
            assert!(report.frames_written < report.frames_read);
            assert_eq!(report.rows_kept, 350);
            assert_eq!(report.rows_dropped, 350);
            assert_eq!(
                report.rows_kept.saturating_add(report.rows_dropped),
                total_rows
            );

            let input_bytes = bodies
                .iter()
                .fold(0usize, |bytes, body| bytes.saturating_add(body.len()));
            let output_bytes = rewritten
                .iter()
                .fold(0usize, |bytes, body| bytes.saturating_add(body.len()));
            assert_eq!(
                report.bytes_reclaimed,
                input_bytes.saturating_sub(output_bytes) as u64
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "Exercises a full 256-row frame using safe code.")]
    fn full_live_body_passes_through_without_reencoding() {
        let mut rows: Vec<_> = (0..FRAME_MAX_ROWS as u128).map(row).collect();
        rows[0].1[0] = f32::from_bits(0x7fc0_1234);
        rows[0].1[1] = -0.0;
        let bodies = vec![encode_body(&rows).unwrap()];
        let live = rows.iter().map(|(id, _)| *id).collect();

        for intent in INTENTS {
            let (rewritten, report) = plan_rewrite(&bodies, &live, intent).unwrap();
            assert_eq!(rewritten, bodies);
            assert_eq!(
                report,
                CompactionReport {
                    frames_read: 1,
                    frames_skipped: 0,
                    frames_written: 1,
                    frames_passed_through: 1,
                    rows_kept: FRAME_MAX_ROWS as u64,
                    rows_dropped: 0,
                    bytes_reclaimed: 0,
                }
            );
        }
    }

    #[test]
    fn entirely_dead_body_produces_no_frame() {
        let bodies = vec![encode_body(&[row(7), row(9)]).unwrap()];
        for intent in INTENTS {
            let (rewritten, report) = plan_rewrite(&bodies, &BTreeSet::new(), intent).unwrap();
            assert!(rewritten.is_empty());
            assert_eq!(
                report,
                CompactionReport {
                    frames_read: 1,
                    frames_skipped: 0,
                    frames_written: 0,
                    frames_passed_through: 0,
                    rows_kept: 0,
                    rows_dropped: 2,
                    bytes_reclaimed: bodies[0].len() as u64,
                }
            );
        }
    }

    #[test]
    fn empty_input_and_empty_body_emit_no_frames() {
        for intent in INTENTS {
            let (rewritten, report) = plan_rewrite(&[], &BTreeSet::new(), intent).unwrap();
            assert!(rewritten.is_empty());
            assert_eq!(report, CompactionReport::default());

            let bodies = vec![encode_body(&[]).unwrap()];
            let (rewritten, report) = plan_rewrite(&bodies, &BTreeSet::new(), intent).unwrap();
            assert!(rewritten.is_empty());
            assert_eq!(
                report,
                CompactionReport {
                    frames_read: 1,
                    bytes_reclaimed: BODY_PREFIX_BYTES as u64,
                    ..CompactionReport::default()
                }
            );
        }
    }

    #[test]
    fn short_live_body_and_repeated_ids_keep_their_vectors() {
        let rows = vec![row(9), row(3), (9, [-1.0; VECTOR_DIM])];
        let bodies = vec![encode_body(&rows).unwrap()];
        let live = BTreeSet::from([3, 9]);
        for intent in INTENTS {
            let (rewritten, report) = plan_rewrite(&bodies, &live, intent).unwrap();
            assert_eq!(rewritten, bodies);
            assert_eq!(decode_body(&rewritten[0]).unwrap(), rows);
            assert_eq!(report.rows_kept, 3);
            assert_eq!(report.frames_passed_through, 0);
            assert_eq!(report.rows_dropped, 0);
            assert_eq!(report.bytes_reclaimed, 0);
        }
    }

    #[test]
    fn liveness_distinguishes_ids_with_the_same_low_64_bits() {
        let first = 1u128;
        let second = first | (1u128 << 64);
        let bodies = vec![encode_body(&[row(first), row(second)]).unwrap()];
        for intent in INTENTS {
            for survivor in [first, second] {
                let (rewritten, report) =
                    plan_rewrite(&bodies, &BTreeSet::from([survivor]), intent).unwrap();
                assert_eq!(rewritten.len(), 1);
                assert_eq!(decode_body(&rewritten[0]).unwrap(), vec![row(survivor)]);
                assert_eq!(report.rows_kept, 1);
                assert_eq!(report.rows_dropped, 1);
                assert_eq!(
                    report.bytes_reclaimed,
                    body_bytes(1).saturating_sub(BODY_PREFIX_BYTES) as u64
                );
            }
        }
    }

    #[test]
    fn packing_live_sparse_bodies_reclaims_only_the_redundant_header() {
        let bodies = vec![
            encode_body(&[row(8)]).unwrap(),
            encode_body(&[row(2)]).unwrap(),
        ];
        let live = BTreeSet::from([2, 8]);
        for intent in INTENTS {
            let (rewritten, report) = plan_rewrite(&bodies, &live, intent).unwrap();
            assert_eq!(rewritten, vec![encode_body(&[row(8), row(2)]).unwrap()]);
            assert_eq!(
                report,
                CompactionReport {
                    frames_read: 2,
                    frames_skipped: 0,
                    frames_written: 1,
                    frames_passed_through: 0,
                    rows_kept: 2,
                    rows_dropped: 0,
                    bytes_reclaimed: BODY_PREFIX_BYTES as u64,
                }
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "Exercises a full 256-row frame using safe code.")]
    fn full_body_after_pending_rows_preserves_arrival_order() {
        let mut expected = vec![row(900)];
        let full: Vec<_> = (0..FRAME_MAX_ROWS as u128).map(row).collect();
        expected.extend(full.iter().copied());
        let bodies = vec![
            encode_body(&expected[..1]).unwrap(),
            encode_body(&full).unwrap(),
        ];
        let live = expected.iter().map(|(id, _)| *id).collect();

        for intent in INTENTS {
            let (rewritten, report) = plan_rewrite(&bodies, &live, intent).unwrap();
            assert_eq!(rewritten.len(), 2);
            assert_eq!(decode_body(&rewritten[0]).unwrap().len(), FRAME_MAX_ROWS);
            let actual: Vec<_> = rewritten
                .iter()
                .flat_map(|body| decode_body(body).unwrap())
                .collect();
            assert_eq!(actual, expected);
            assert_eq!(report.rows_kept, 257);
            assert_eq!(report.frames_passed_through, 0);
            assert_eq!(report.rows_dropped, 0);
            assert_eq!(report.bytes_reclaimed, 0);
        }
    }

    #[test]
    fn erase_refuses_malformed_bodies_while_reclaim_skips_and_continues() {
        let malformed_bodies = [
            (vec![], FrameError::NoHeader(0)),
            (vec![1], FrameError::NoHeader(1)),
            (
                vec![1, 0],
                FrameError::Truncated {
                    found: BODY_PREFIX_BYTES,
                    rows: 1,
                    needed: body_bytes(1),
                },
            ),
        ];
        let live = BTreeSet::from([1, 2]);
        for (malformed, refusal) in malformed_bodies {
            let bodies = vec![
                encode_body(&[row(1), row(9)]).unwrap(),
                malformed,
                encode_body(&[row(2)]).unwrap(),
            ];
            assert_eq!(
                plan_rewrite(&bodies, &live, CompactionIntent::Erase),
                Err(refusal),
            );
            let (rewritten, report) =
                plan_rewrite(&bodies, &live, CompactionIntent::Reclaim).unwrap();
            assert_eq!(rewritten, vec![encode_body(&[row(1), row(2)]).unwrap()]);
            assert_eq!(
                report,
                CompactionReport {
                    frames_read: 2,
                    frames_skipped: 1,
                    frames_written: 1,
                    frames_passed_through: 0,
                    rows_kept: 2,
                    rows_dropped: 1,
                    bytes_reclaimed: body_bytes(1) as u64,
                }
            );
        }
    }

    #[test]
    fn reclaim_with_only_malformed_bodies_reclaims_nothing() {
        let bodies = vec![vec![], vec![1], vec![1, 0]];
        let (rewritten, report) =
            plan_rewrite(&bodies, &BTreeSet::new(), CompactionIntent::Reclaim).unwrap();
        assert!(rewritten.is_empty());
        assert_eq!(
            report,
            CompactionReport {
                frames_skipped: 3,
                ..CompactionReport::default()
            }
        );
    }
}
