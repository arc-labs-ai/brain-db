//! What request sampling, span identity and the per-operation recorder
//! guarantee at their edges.
//!
//! - `sampling` (any build): a slow threshold of zero keeps every request;
//!   the sampled share is clamped to one million parts per million; one
//!   request id always gets the same decision, and a larger share keeps every
//!   request a smaller one kept.
//! - `spans` (feature `telemetry`): the root span and every stage span of one
//!   request have distinct, non-zero, stable ids; a span's start saturates at
//!   the epoch; the trace and parent ids pass through.
//! - `recorder` (feature `telemetry`): refused and failed outcomes land in
//!   their own slots, an opcode past the table is ignored, the histogram
//!   buckets by powers of two up to its last bucket, and its sum saturates.
//!
//! Run with `--features telemetry` for every module.

use brain_protocol::envelope::ServerRequestId;
use brain_telemetry::{Sampler, TelemetrySwitches};

fn ids(count: u128) -> impl Iterator<Item = ServerRequestId> {
    (0..count).map(|n| ServerRequestId(n.wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835)))
}

mod sampling {
    use super::*;

    const FAST: u64 = 1;

    #[test]
    fn a_zero_slow_threshold_keeps_every_request() {
        let sampler = Sampler::new(0, 0);
        for id in ids(500) {
            assert!(sampler.keeps(id, false, false, 0), "{id:?}");
        }
    }

    #[test]
    fn no_share_keeps_only_slow_refused_or_parented_requests() {
        let threshold = 1_000;
        let sampler = Sampler::new(0, threshold);
        for id in ids(500) {
            assert!(!sampler.keeps(id, false, false, FAST), "{id:?}");
            assert!(
                sampler.keeps(id, true, false, FAST),
                "a sampled parent keeps its child"
            );
            assert!(
                sampler.keeps(id, false, true, FAST),
                "a refusal is always kept"
            );
            assert!(
                sampler.keeps(id, false, false, u64::from(threshold)),
                "a request at the slow threshold is kept"
            );
            assert!(!sampler.keeps(id, false, false, u64::from(threshold) - 1));
        }
    }

    #[test]
    fn a_full_share_keeps_every_request() {
        let sampler = Sampler::new(1_000_000, u32::MAX);
        for id in ids(500) {
            assert!(sampler.keeps(id, false, false, FAST), "{id:?}");
        }
    }

    #[test]
    fn a_share_above_one_million_ppm_is_clamped_everywhere_it_is_set() {
        let clamped = "sample_ppm: 1000000";
        assert!(format!("{:?}", Sampler::new(u32::MAX, 7)).contains(clamped));
        let switches = TelemetrySwitches::new(true, true, 5_000_000, 7);
        assert!(format!("{:?}", switches.sampler()).contains(clamped));
        switches.set_sample_ppm(250);
        assert!(format!("{:?}", switches.sampler()).contains("sample_ppm: 250,"));
        switches.set_sample_ppm(u32::MAX);
        assert!(format!("{:?}", switches.sampler()).contains(clamped));
    }

    #[test]
    fn one_request_id_always_gets_the_same_decision() {
        let first = Sampler::new(500_000, u32::MAX);
        let second = Sampler::new(500_000, u32::MAX);
        let mut kept = 0usize;
        for id in ids(2_000) {
            let decision = first.keeps(id, false, false, FAST);
            assert_eq!(decision, first.keeps(id, false, false, FAST), "{id:?}");
            assert_eq!(decision, second.keeps(id, false, false, FAST), "{id:?}");
            kept += usize::from(decision);
        }
        assert!(
            (700..=1_300).contains(&kept),
            "half the share keeps about half the requests: {kept} of 2000"
        );
    }

    #[test]
    fn a_larger_share_keeps_every_request_a_smaller_one_kept() {
        let shares = [1, 10_000, 250_000, 500_000, 999_999];
        for id in ids(1_000) {
            for pair in shares.windows(2) {
                let narrow = Sampler::new(pair[0], u32::MAX).keeps(id, false, false, FAST);
                let wide = Sampler::new(pair[1], u32::MAX).keeps(id, false, false, FAST);
                assert!(
                    !narrow || wide,
                    "{id:?} kept at {} but not at {}",
                    pair[0],
                    pair[1]
                );
            }
        }
    }
}

#[cfg(feature = "telemetry")]
mod spans {
    use std::collections::HashSet;

    use brain_protocol::receipt::{Receipt, ReceiptOutcome, Stage, StageTimings};
    use brain_protocol::Opcode;
    use brain_telemetry::SpanRecord;

    use super::*;

    fn receipt(id: ServerRequestId, total_us: u64) -> Receipt {
        let mut receipt = Receipt::new(Opcode::EncodeReq.as_u16(), id, ReceiptOutcome::Ok);
        receipt.total_us = total_us;
        receipt
    }

    fn span(id: ServerRequestId) -> SpanRecord {
        SpanRecord::from_receipt(&receipt(id, 10), [7; 16], None, 1_000_000)
    }

    #[test]
    fn a_requests_root_and_stage_spans_have_distinct_non_zero_ids() {
        for id in ids(64) {
            let record = span(id);
            let mut seen = HashSet::new();
            for stage in std::iter::once(None).chain(Stage::ALL.into_iter().map(Some)) {
                let span_id = record.span_id(stage);
                assert_ne!(span_id, [0; 8], "{id:?} {stage:?}");
                assert!(seen.insert(span_id), "{id:?}: {stage:?} collides");
            }
            assert_eq!(seen.len(), Stage::COUNT + 1);
        }
    }

    #[test]
    fn span_ids_depend_only_on_the_request_and_the_stage() {
        let id = ServerRequestId(0x0123_4567_89AB_CDEF_0123_4567_89AB_CDEF);
        let one = SpanRecord::from_receipt(&receipt(id, 10), [1; 16], None, 5_000);
        let other = SpanRecord::from_receipt(&receipt(id, 99), [2; 16], Some([3; 8]), 9_000);
        for stage in std::iter::once(None).chain(Stage::ALL.into_iter().map(Some)) {
            assert_eq!(one.span_id(stage), other.span_id(stage), "{stage:?}");
        }
        let roots: HashSet<_> = ids(256).map(|id| span(id).span_id(None)).collect();
        assert_eq!(
            roots.len(),
            256,
            "distinct requests get distinct root spans"
        );
    }

    #[test]
    fn a_span_start_saturates_at_the_epoch() {
        let id = ServerRequestId(1);
        for (total_us, end_unix_ns, start) in [
            (u64::MAX, 5, 0),
            (10, 5_000, 0),
            (10, 10_000, 0),
            (2, 5_000, 3_000),
            (0, 0, 0),
        ] {
            let record =
                SpanRecord::from_receipt(&receipt(id, total_us), [1; 16], None, end_unix_ns);
            assert_eq!(
                record.start_unix_ns(),
                start,
                "total {total_us} end {end_unix_ns}"
            );
            assert_eq!(record.total_us(), total_us);
        }
    }

    #[test]
    fn a_span_carries_its_receipts_identity_and_stages_unchanged() {
        let id = ServerRequestId(u128::MAX);
        let mut receipt = receipt(id, 42);
        let mut stages = [None; Stage::COUNT];
        stages[Stage::Queue as usize] = Some(0);
        stages[Stage::Respond as usize] = Some(u64::MAX);
        receipt.stages_us = StageTimings::new(stages);
        let trace = [0xAB; 16];
        let parent = Some([0xCD; 8]);
        let record = SpanRecord::from_receipt(&receipt, trace, parent, 1_000_000);
        assert_eq!(record.trace_id(), trace);
        assert_eq!(record.parent_span_id(), parent);
        assert_eq!(record.server_request_id(), id);
        assert_eq!(record.op(), Opcode::EncodeReq.as_u16());
        assert_eq!(
            record.stages_us(),
            stages,
            "a zero stage stays marked, an unmarked one None"
        );
        assert_eq!(record.start_unix_ns(), 1_000_000 - 42_000);
    }
}

#[cfg(feature = "telemetry")]
mod recorder {
    use brain_protocol::receipt::{Receipt, ReceiptOutcome, Stage, StageTimings};
    use brain_protocol::Opcode;
    use brain_telemetry::{Recorder, RecorderSnapshot};

    use super::*;

    fn receipt(op: u16, outcome: ReceiptOutcome, total_us: u64) -> Receipt {
        let mut receipt = Receipt::new(op, ServerRequestId(1), outcome);
        receipt.total_us = total_us;
        receipt
    }

    fn encode(total_us: u64) -> Receipt {
        receipt(Opcode::EncodeReq.as_u16(), ReceiptOutcome::Ok, total_us)
    }

    /// Outcomes, duration buckets and duration sum of the encode slot.
    fn encode_counts(snapshot: &RecorderSnapshot) -> ([u64; 3], [u64; 32], u64) {
        let (_, counts) = snapshot
            .operations()
            .find(|(op, _)| *op == Opcode::EncodeReq)
            .expect("encode has a slot");
        (
            *counts.outcomes(),
            *counts.duration().buckets(),
            counts.duration().sum_us(),
        )
    }

    fn total_outcomes(snapshot: &RecorderSnapshot) -> u64 {
        snapshot
            .operations()
            .map(|(_, counts)| counts.outcomes().iter().sum::<u64>())
            .sum()
    }

    #[test]
    fn refused_and_failed_receipts_land_in_their_own_outcome_slots() {
        let mut recorder = Recorder::with_capacity(1);
        let op = Opcode::EncodeReq.as_u16();
        recorder.fold(&receipt(op, ReceiptOutcome::Ok, 1));
        recorder.fold(&receipt(op, ReceiptOutcome::Refused { code: 64 }, 1));
        recorder.fold(&receipt(op, ReceiptOutcome::Refused { code: 0 }, 1));
        recorder.fold(&receipt(op, ReceiptOutcome::Failed { code: u16::MAX }, 1));
        let (outcomes, _, sum) = encode_counts(&recorder.snapshot());
        assert_eq!(outcomes, [1, 2, 1]);
        assert_eq!(sum, 4, "every outcome's duration is counted");
    }

    #[test]
    fn a_receipt_whose_opcode_is_past_the_table_is_ignored() {
        let mut recorder = Recorder::with_capacity(1);
        for op in [512, 513, 600, u16::MAX] {
            recorder.fold(&receipt(op, ReceiptOutcome::Ok, 5));
        }
        assert_eq!(total_outcomes(&recorder.snapshot()), 0);
    }

    #[test]
    fn a_disabled_recorder_folds_nothing() {
        let mut recorder = Recorder::with_capacity(1);
        recorder.set_enabled(false);
        recorder.fold(&encode(3));
        assert_eq!(total_outcomes(&recorder.snapshot()), 0);
        recorder.set_enabled(true);
        recorder.fold(&encode(3));
        assert_eq!(encode_counts(&recorder.snapshot()).0, [1, 0, 0]);
    }

    #[test]
    fn durations_bucket_by_power_of_two_up_to_the_last_bucket() {
        let mut recorder = Recorder::with_capacity(1);
        let cases = [
            (0, 0),
            (1, 0),
            (2, 1),
            (3, 1),
            (4, 2),
            (1_023, 9),
            (1_024, 10),
            ((1 << 31) - 1, 30),
            (1 << 31, 31),
            (1 << 40, 31),
        ];
        let mut expected = [0u64; 32];
        let mut sum = 0u64;
        for (micros, bucket) in cases {
            recorder.fold(&encode(micros));
            expected[bucket] += 1;
            sum += micros;
        }
        let (_, buckets, recorded_sum) = encode_counts(&recorder.snapshot());
        assert_eq!(buckets, expected);
        assert_eq!(recorded_sum, sum);
    }

    #[test]
    fn the_longest_duration_lands_in_the_last_bucket() {
        let mut recorder = Recorder::with_capacity(1);
        recorder.fold(&encode(u64::MAX));
        let (_, buckets, sum) = encode_counts(&recorder.snapshot());
        assert_eq!(buckets[31], 1);
        assert_eq!(buckets.iter().sum::<u64>(), 1);
        assert_eq!(sum, u64::MAX);
    }

    #[test]
    fn stage_timings_land_in_their_stages_histograms() {
        let mut recorder = Recorder::with_capacity(1);
        let mut receipt = encode(10);
        let mut stages = [None; Stage::COUNT];
        stages[Stage::Queue as usize] = Some(0);
        stages[Stage::Wal as usize] = Some(2);
        receipt.stages_us = StageTimings::new(stages);
        recorder.fold(&receipt);
        let snapshot = recorder.snapshot();
        let (_, counts) = snapshot
            .operations()
            .find(|(op, _)| *op == Opcode::EncodeReq)
            .expect("encode has a slot");
        for stage in Stage::ALL {
            let histogram = &counts.stages()[stage as usize];
            let recorded: u64 = histogram.buckets().iter().sum();
            match stage {
                Stage::Queue => assert_eq!((recorded, histogram.buckets()[0]), (1, 1)),
                Stage::Wal => {
                    assert_eq!(
                        (recorded, histogram.buckets()[1], histogram.sum_us()),
                        (1, 1, 2)
                    );
                }
                _ => assert_eq!(recorded, 0, "{stage:?} was never timed"),
            }
        }
    }

    #[test]
    fn a_reused_snapshot_matches_a_fresh_one() {
        let mut recorder = Recorder::with_capacity(1);
        let mut reused = RecorderSnapshot::new();
        recorder.fold(&encode(8));
        recorder.snapshot_into(&mut reused);
        recorder.fold(&receipt(
            Opcode::EncodeReq.as_u16(),
            ReceiptOutcome::Failed { code: 1 },
            16,
        ));
        recorder.snapshot_into(&mut reused);
        assert_eq!(encode_counts(&reused), encode_counts(&recorder.snapshot()));
    }

    #[test]
    fn a_duration_sum_saturates_instead_of_overflowing() {
        let mut recorder = Recorder::with_capacity(1);
        recorder.fold(&encode(u64::MAX));
        recorder.fold(&encode(u64::MAX));
        let (outcomes, buckets, sum) = encode_counts(&recorder.snapshot());
        assert_eq!(outcomes, [2, 0, 0]);
        assert_eq!(buckets[31], 2);
        assert_eq!(sum, u64::MAX, "the exported sum never goes backwards");
    }
}
