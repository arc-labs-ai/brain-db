#![cfg(feature = "telemetry")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use brain_protocol::{
    envelope::ServerRequestId,
    receipt::{Receipt, ReceiptOutcome, Stage, StageTimings},
    Opcode,
};
use brain_telemetry::{Recorder, RecorderSnapshot, SpanRecord, SpanRing, TelemetrySwitches};

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

// SAFETY: Every allocation operation is forwarded to System with the original arguments.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get().map(|n| n + 1)));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn count_allocations(run: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|count| count.set(Some(0)));
    run();
    ALLOCATIONS.with(|count| count.replace(None).expect("allocation guard active"))
}

fn receipt() -> Receipt {
    let mut receipt = Receipt::new(
        Opcode::EncodeReq.as_u16(),
        ServerRequestId(1),
        ReceiptOutcome::Ok,
    );
    let mut stages = [None; Stage::COUNT];
    stages[Stage::Embed as usize] = Some(11);
    receipt.stages_us = StageTimings::new(stages);
    receipt.total_us = 11;
    receipt
}

#[test]
fn recorder_runtime_switch() {
    let switches = TelemetrySwitches::new(true, true, 1_000_000, u32::MAX);
    let mut recorder = Recorder::with_capacity(1);
    let mut ring = SpanRing::with_capacity(3);
    let receipt = receipt();

    for (counters, tracing, ppm, expected_counts, expected_spans) in [
        (true, true, 1_000_000, 1, 1),
        (false, false, 1_000_000, 1, 1),
        (false, true, 0, 1, 1),
        (true, true, 1_000_000, 2, 2),
    ] {
        switches.set_counters(counters);
        switches.set_tracing(tracing);
        switches.set_sample_ppm(ppm);
        recorder.set_enabled(switches.counters_enabled());
        recorder.fold(&receipt);
        if switches.tracing_enabled()
            && switches
                .sampler()
                .keeps(receipt.server_request_id, false, false, receipt.total_us)
        {
            ring.push(SpanRecord::from_receipt(&receipt, [1; 16], None, 11_000));
        }
        let snapshot = recorder.snapshot();
        let (_, counts) = snapshot
            .operations()
            .find(|(op, _)| *op == Opcode::EncodeReq)
            .unwrap();
        assert_eq!(*counts.outcomes(), [expected_counts, 0, 0]);
        assert_eq!(counts.duration().sum_us(), expected_counts * 11);
        assert_eq!(
            counts.stages()[Stage::Embed as usize].sum_us(),
            expected_counts * 11
        );
        assert_eq!(ring.sampled(), expected_spans);
    }
}

#[test]
fn recording_never_allocates_or_locks() {
    let mut recorder = Recorder::with_capacity(1);
    let receipt = receipt();
    let mut ring = SpanRing::with_capacity(1);
    let span = SpanRecord::from_receipt(&receipt, [1; 16], None, 11_000);
    assert_eq!(
        count_allocations(|| {
            for _ in 0..1024 {
                recorder.fold(&receipt);
                ring.push(span);
            }
        }),
        0
    );
    assert_eq!(ring.sampled(), 1024);
    let snapshot = recorder.snapshot();
    let (_, counts) = snapshot
        .operations()
        .find(|(op, _)| *op == Opcode::EncodeReq)
        .unwrap();
    assert_eq!(counts.outcomes()[0], 1024);

    for source in [
        include_str!("../src/recorder.rs"),
        include_str!("../src/ring.rs"),
    ] {
        for forbidden in [
            "Mutex",
            "RwLock",
            ".lock(",
            "Atomic",
            "fetch_",
            "compare_exchange",
            ".await",
            "std::io",
            "std::fs",
            "std::net",
            "libc",
            "Instant::now",
            "SystemTime::now",
        ] {
            assert!(
                !source.contains(forbidden),
                "recording module contains {forbidden}"
            );
        }
    }
}

#[test]
fn span_ring_overflow_counts_drops() {
    let mut ring = SpanRing::with_capacity(1);
    let mut first = receipt();
    ring.push(SpanRecord::from_receipt(&first, [1; 16], None, 11_000));
    first.server_request_id = ServerRequestId(2);
    ring.push(SpanRecord::from_receipt(&first, [2; 16], None, 11_000));
    assert_eq!(ring.dropped(), 1);
    let mut drained = Vec::with_capacity(1);
    ring.drain_into(&mut drained);
    assert_eq!(drained.len(), 1);
    assert_eq!(drained[0].server_request_id(), ServerRequestId(1));
    ring.push(SpanRecord::from_receipt(&first, [2; 16], None, 11_000));
    assert_eq!(ring.dropped(), 1);
}

#[test]
fn telemetry_memory_is_bounded() {
    let receipt = receipt();
    let span = SpanRecord::from_receipt(&receipt, [1; 16], None, 11_000);
    let mut recorder = Recorder::with_capacity(4);
    let mut snapshot = RecorderSnapshot::new();
    let mut ring = SpanRing::with_capacity(4);
    let mut drained = Vec::with_capacity(4);
    let slots = snapshot.operations().count();
    assert!(slots > 0);

    for traffic in [8_u64, 16_384] {
        let drops = ring.dropped();
        assert_eq!(
            count_allocations(|| {
                for _ in 0..traffic {
                    recorder.fold(&receipt);
                    ring.push(span);
                }
                recorder.snapshot_into(&mut snapshot);
                ring.drain_into(&mut drained);
            }),
            0
        );
        assert_eq!(snapshot.operations().count(), slots);
        assert_eq!(drained.len(), 4);
        assert_eq!(ring.dropped() - drops, traffic - 4);
        drained.clear();
    }
}
