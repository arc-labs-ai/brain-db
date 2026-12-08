//! The space registry's counters for one shard, and the one summary that
//! renders them.
//!
//! Counters are plain atomics and carry no per-space label. A
//! [`RegistryReport`] joins them with a census of the slots taken at the same
//! moment; its `log` method alone decides the level and the fields of the
//! registry's summary line.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use brain_ops::BackpressureCause;

use super::slot::SlotPhase;
use super::write_lane::LaneLoad;

/// One shard's registry counters. Every count only grows.
#[derive(Debug, Default)]
pub struct RegistryMetrics {
    cold_opens: AtomicU64,
    evictions: AtomicU64,
    slot_faults: AtomicU64,
    retirements: AtomicU64,
    retire_aborts: AtomicU64,
    queue_full: AtomicU64,
    queue_deadline: AtomicU64,
    residency_full: AtomicU64,
    busy: AtomicU64,
    write_jobs: AtomicU64,
    write_wait_us: AtomicU64,
    write_service_us: AtomicU64,
}

impl RegistryMetrics {
    pub fn cold_open(&self) {
        self.cold_opens.fetch_add(1, Ordering::Relaxed);
    }

    pub fn eviction(&self) {
        self.evictions.fetch_add(1, Ordering::Relaxed);
    }

    pub fn slot_fault(&self) {
        self.slot_faults.fetch_add(1, Ordering::Relaxed);
    }

    /// A space's generation was erased and its slot left the registry.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn retirement(&self) {
        self.retirements.fetch_add(1, Ordering::Relaxed);
    }

    /// A SPACE_DELETE that never became durable returned its slot to ready.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn retire_abort(&self) {
        self.retire_aborts.fetch_add(1, Ordering::Relaxed);
    }

    pub fn backpressure(&self, cause: BackpressureCause) {
        self.backpressure_counter(cause)
            .fetch_add(1, Ordering::Relaxed);
    }

    /// One lane job answered after waiting `wait` in the queue and running
    /// for `service`.
    pub fn write_served(&self, wait: Duration, service: Duration) {
        self.write_jobs.fetch_add(1, Ordering::Relaxed);
        self.write_wait_us
            .fetch_add(micros(wait), Ordering::Relaxed);
        self.write_service_us
            .fetch_add(micros(service), Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn backpressure_count(&self, cause: BackpressureCause) -> u64 {
        self.backpressure_counter(cause).load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn write_jobs(&self) -> u64 {
        self.write_jobs.load(Ordering::Relaxed)
    }

    /// The counters as they stand, joined with `census`.
    pub fn report(&self, census: SlotCensus) -> RegistryReport {
        RegistryReport {
            census,
            cold_opens: self.cold_opens.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            slot_faults: self.slot_faults.load(Ordering::Relaxed),
            retirements: self.retirements.load(Ordering::Relaxed),
            retire_aborts: self.retire_aborts.load(Ordering::Relaxed),
            queue_full: self.queue_full.load(Ordering::Relaxed),
            queue_deadline: self.queue_deadline.load(Ordering::Relaxed),
            residency_full: self.residency_full.load(Ordering::Relaxed),
            busy: self.busy.load(Ordering::Relaxed),
            write_jobs: self.write_jobs.load(Ordering::Relaxed),
            write_wait_us: self.write_wait_us.load(Ordering::Relaxed),
            write_service_us: self.write_service_us.load(Ordering::Relaxed),
        }
    }

    fn backpressure_counter(&self, cause: BackpressureCause) -> &AtomicU64 {
        match cause {
            BackpressureCause::QueueFull => &self.queue_full,
            BackpressureCause::QueueDeadline => &self.queue_deadline,
            BackpressureCause::ResidencyFull => &self.residency_full,
            BackpressureCause::Busy => &self.busy,
        }
    }
}

fn micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

/// The registry's slots by state, with their lanes' load and the bytes the
/// residency ledger holds for them, taken at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotCensus {
    cold: u64,
    opening: u64,
    ready: u64,
    faulted: u64,
    repair_faulted: u64,
    closing: u64,
    retiring: u64,
    max_lane_depth: u64,
    max_service_ewma_us: u64,
    max_append_ewma_us: u64,
    reserved_bytes: u64,
}

impl SlotCensus {
    /// Count one slot in `phase` whose lane shows `lane`.
    pub fn count(&mut self, phase: SlotPhase, lane: LaneLoad) {
        let bucket = match phase {
            SlotPhase::Cold => &mut self.cold,
            SlotPhase::Opening => &mut self.opening,
            SlotPhase::Ready => &mut self.ready,
            SlotPhase::Faulted => &mut self.faulted,
            SlotPhase::RepairFaulted => &mut self.repair_faulted,
            SlotPhase::Closing => &mut self.closing,
            SlotPhase::Retiring => &mut self.retiring,
        };
        *bucket += 1;
        let queued = u64::try_from(lane.queued).unwrap_or(u64::MAX);
        self.max_lane_depth = self.max_lane_depth.max(queued);
        self.max_service_ewma_us = self.max_service_ewma_us.max(lane.service_ewma_us);
        self.max_append_ewma_us = self.max_append_ewma_us.max(lane.append_ewma_us);
    }

    /// Bytes the residency ledger holds for resident and draining slots.
    pub fn reserve(&mut self, bytes: u64) {
        self.reserved_bytes = self.reserved_bytes.saturating_add(bytes);
    }

    /// Slots that refuse every operation until the shard restarts.
    pub fn faulted(&self) -> u64 {
        self.faulted + self.repair_faulted
    }
}

/// When a [`RegistryReport`] is rendered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportPhase {
    /// The registry closed with the shard.
    Shutdown,
    /// A slot was evicted to make room.
    Eviction,
}

/// The registry's summary: its slots by state and its counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegistryReport {
    census: SlotCensus,
    cold_opens: u64,
    evictions: u64,
    slot_faults: u64,
    retirements: u64,
    retire_aborts: u64,
    queue_full: u64,
    queue_deadline: u64,
    residency_full: u64,
    busy: u64,
    write_jobs: u64,
    write_wait_us: u64,
    write_service_us: u64,
}

macro_rules! registry_event {
    ($report:expr, $level:expr, $message:literal) => {{
        let report = $report;
        let census = &report.census;
        tracing::event!(
            target: "brain_server::shard",
            $level,
            ready = census.ready,
            opening = census.opening,
            cold = census.cold,
            faulted = census.faulted,
            repair_faulted = census.repair_faulted,
            closing = census.closing,
            retiring = census.retiring,
            reserved_bytes = census.reserved_bytes,
            max_lane_depth = census.max_lane_depth,
            service_ewma_us = census.max_service_ewma_us,
            append_ewma_us = census.max_append_ewma_us,
            cold_opens = report.cold_opens,
            evictions = report.evictions,
            slot_faults = report.slot_faults,
            retirements = report.retirements,
            retire_aborts = report.retire_aborts,
            backpressure_queue_full = report.queue_full,
            backpressure_queue_deadline = report.queue_deadline,
            backpressure_residency_full = report.residency_full,
            backpressure_busy = report.busy,
            write_jobs = report.write_jobs,
            write_wait_us = report.write_wait_us,
            write_service_us = report.write_service_us,
            $message,
        )
    }};
}

impl RegistryReport {
    /// One line: at shutdown INFO, or WARN when any slot is still faulted
    /// (its synced writes wait for replay); after an eviction DEBUG.
    pub fn log(&self, phase: ReportPhase) {
        match phase {
            ReportPhase::Shutdown if self.census.faulted() > 0 => {
                registry_event!(
                    self,
                    tracing::Level::WARN,
                    "space registry closed with faulted slots"
                );
            }
            ReportPhase::Shutdown => {
                registry_event!(self, tracing::Level::INFO, "space registry closed");
            }
            ReportPhase::Eviction => {
                registry_event!(self, tracing::Level::DEBUG, "space slot evicted");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    use super::*;

    #[derive(Clone, Default)]
    struct LogBuffer(Arc<Mutex<Vec<u8>>>);

    impl Write for LogBuffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(bytes)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Every event `emit` logs, as parsed JSON lines.
    fn captured(emit: impl FnOnce()) -> Vec<serde_json::Value> {
        let log = LogBuffer::default();
        let subscriber = tracing_subscriber::fmt()
            .json()
            .with_max_level(tracing::Level::TRACE)
            .with_writer({
                let log = log.clone();
                move || log.clone()
            })
            .finish();
        tracing::subscriber::with_default(subscriber, emit);
        let bytes = log.0.lock().unwrap();
        serde_json::Deserializer::from_slice(&bytes)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    fn load(queued: usize, service_ewma_us: u64, append_ewma_us: u64) -> LaneLoad {
        LaneLoad {
            queued,
            service_ewma_us,
            append_ewma_us,
        }
    }

    fn busy_registry() -> RegistryMetrics {
        let metrics = RegistryMetrics::default();
        metrics.cold_open();
        metrics.cold_open();
        metrics.eviction();
        metrics.slot_fault();
        metrics.retirement();
        metrics.retire_abort();
        metrics.retire_abort();
        metrics.backpressure(BackpressureCause::QueueFull);
        metrics.backpressure(BackpressureCause::QueueFull);
        metrics.backpressure(BackpressureCause::QueueDeadline);
        metrics.backpressure(BackpressureCause::ResidencyFull);
        metrics.write_served(Duration::from_micros(300), Duration::from_micros(1_200));
        metrics.write_served(Duration::from_micros(100), Duration::from_micros(800));
        metrics
    }

    #[test]
    fn counters_fold_by_cause_and_sum_lane_times() {
        let metrics = busy_registry();
        let report = metrics.report(SlotCensus::default());

        assert_eq!(report.cold_opens, 2);
        assert_eq!(report.evictions, 1);
        assert_eq!(report.slot_faults, 1);
        assert_eq!(report.retirements, 1);
        assert_eq!(report.retire_aborts, 2);
        assert_eq!(report.queue_full, 2);
        assert_eq!(report.queue_deadline, 1);
        assert_eq!(report.residency_full, 1);
        assert_eq!(report.busy, 0);
        assert_eq!(report.write_jobs, 2);
        assert_eq!(report.write_wait_us, 400);
        assert_eq!(report.write_service_us, 2_000);
        assert_eq!(metrics.backpressure_count(BackpressureCause::QueueFull), 2);
    }

    #[test]
    fn census_counts_phases_and_keeps_lane_maxima() {
        let mut census = SlotCensus::default();
        census.count(SlotPhase::Ready, load(3, 900, 400));
        census.count(SlotPhase::Ready, load(1, 1_500, 200));
        census.count(SlotPhase::Opening, load(0, 0, 0));
        census.count(SlotPhase::Faulted, load(0, 0, 0));
        census.count(SlotPhase::RepairFaulted, load(0, 0, 0));
        census.count(SlotPhase::Retiring, load(0, 0, 0));
        census.reserve(4_096);
        census.reserve(1_024);

        assert_eq!(census.ready, 2);
        assert_eq!(census.opening, 1);
        assert_eq!(census.faulted(), 2, "a retiring slot is not faulted");
        assert_eq!(census.retiring, 1);
        assert_eq!(census.max_lane_depth, 3);
        assert_eq!(census.max_service_ewma_us, 1_500);
        assert_eq!(census.max_append_ewma_us, 400);
        assert_eq!(census.reserved_bytes, 5_120);
    }

    #[test]
    fn clean_shutdown_logs_one_info_line_with_numeric_fields() {
        let mut census = SlotCensus::default();
        census.count(SlotPhase::Ready, load(2, 750, 300));
        census.count(SlotPhase::Retiring, load(0, 0, 0));
        census.reserve(8_192);
        let report = busy_registry().report(census);

        let events = captured(|| report.log(ReportPhase::Shutdown));
        assert_eq!(events.len(), 1);
        let event = &events[0];
        assert_eq!(event["level"], "INFO");
        assert_eq!(event["target"], "brain_server::shard");
        let fields = &event["fields"];
        assert_eq!(fields["message"], "space registry closed");
        assert_eq!(fields["ready"], 1);
        assert_eq!(fields["faulted"], 0);
        assert_eq!(fields["retiring"], 1);
        assert_eq!(fields["retirements"], 1);
        assert_eq!(fields["retire_aborts"], 2);
        assert_eq!(fields["reserved_bytes"], 8_192);
        assert_eq!(fields["max_lane_depth"], 2);
        assert_eq!(fields["service_ewma_us"], 750);
        assert_eq!(fields["append_ewma_us"], 300);
        assert_eq!(fields["cold_opens"], 2);
        assert_eq!(fields["backpressure_queue_full"], 2);
        assert_eq!(fields["backpressure_queue_deadline"], 1);
        assert_eq!(fields["backpressure_residency_full"], 1);
        assert_eq!(fields["write_wait_us"], 400);
        for (name, value) in fields.as_object().unwrap() {
            if name != "message" {
                assert!(value.is_u64(), "{name} is not a number: {value}");
            }
        }
    }

    #[test]
    fn shutdown_with_a_faulted_slot_warns() {
        for phase in [SlotPhase::Faulted, SlotPhase::RepairFaulted] {
            let mut census = SlotCensus::default();
            census.count(phase, load(0, 0, 0));
            let report = RegistryMetrics::default().report(census);

            let events = captured(|| report.log(ReportPhase::Shutdown));
            assert_eq!(events.len(), 1);
            assert_eq!(events[0]["level"], "WARN", "{phase:?}");
            assert_eq!(
                events[0]["fields"]["message"],
                "space registry closed with faulted slots"
            );
        }
    }

    #[test]
    fn eviction_logs_at_debug() {
        let report = busy_registry().report(SlotCensus::default());
        let events = captured(|| report.log(ReportPhase::Eviction));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["level"], "DEBUG");
        assert_eq!(events[0]["fields"]["evictions"], 1);
    }
}
