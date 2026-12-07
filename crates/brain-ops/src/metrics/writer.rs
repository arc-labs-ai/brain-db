//! Shard-local submission, idempotency, WAL skip, apply error and write-stage metrics.

use std::time::Duration;

use brain_telemetry::{
    label_enum, Counter, CounterVec, HistogramSnapshot, HistogramVec, Labels, ENABLED,
};

use super::histograms::DEFAULT_CYCLE_BUCKETS_SECONDS;
use super::write_stage::{WriteStageMetrics, WriteStageMetricsSnapshot};

label_enum! {
    pub enum SubmitOutcome {
        Ok => "ok",
        Err => "err",
        Conflict => "conflict",
    }
}

label_enum! {
    pub enum IdempotencyOutcome {
        Hit => "hit",
        Miss => "miss",
        Conflict => "conflict",
    }
}

// Keep these labels sorted for lookup by the recording API's tag parameters.
// Tags: write/phase.rs:760.
label_enum! {
    enum PhaseLabel {
        ApproveMerge => "approve_merge",
        Link => "link",
        MergeEntities => "merge_entities",
        RejectMerge => "reject_merge",
        RenameEntity => "rename_entity",
        ResolveConflict => "resolve_conflict",
        RestoreMemory => "restore_memory",
        RetierStatement => "retier_statement",
        SessionCreate => "session_create",
        SessionDelete => "session_delete",
        SpaceCreate => "space_create",
        SpaceDelete => "space_delete",
        Supersede => "supersede",
        Tombstone => "tombstone",
        Unlink => "unlink",
        UnmergeEntities => "unmerge_entities",
        UpdateEntity => "update_entity",
        UpdateKind => "update_kind",
        UpdateSession => "update_session",
        UpsertEntity => "upsert_entity",
        UpsertMemory => "upsert_memory",
        UpsertRelation => "upsert_relation",
        UpsertSchema => "upsert_schema",
        UpsertStatement => "upsert_statement",
        VoidStatement => "void_statement",
    }
}

// Tags: apply/mod.rs:117.
label_enum! {
    enum ApplyErrorLabel {
        Conflict => "conflict",
        InvalidRequest => "invalid_request",
        Invariant => "invariant",
        Metadata => "metadata",
        NotFound => "not_found",
        PhaseMisShape => "phase_mis_shape",
        Refused => "refused",
        SchemaAdmission => "schema_admission",
        Storage => "storage",
    }
}

#[derive(Default)]
struct PerPhase {
    submits: CounterVec<SubmitOutcome>,
    wal_skip: Counter,
    apply_errors: CounterVec<ApplyErrorLabel>,
}

/// Writer metrics shared by the shard's submit path and its scraper.
pub struct WriterMetrics {
    by_phase: [PerPhase; PhaseLabel::ALL.len()],
    submit_duration_seconds: HistogramVec<PhaseLabel>,
    idempotency: CounterVec<IdempotencyOutcome>,
    stages: WriteStageMetrics,
}

impl std::fmt::Debug for WriterMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriterMetrics").finish_non_exhaustive()
    }
}

impl WriterMetrics {
    /// Allocates counters and histograms for the fixed sets of labels when enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            by_phase: std::array::from_fn(|_| PerPhase::default()),
            submit_duration_seconds: HistogramVec::new(&DEFAULT_CYCLE_BUCKETS_SECONDS),
            idempotency: CounterVec::new(),
            stages: WriteStageMetrics::new(),
        }
    }

    /// Borrows the write-stage metrics without allocating.
    #[must_use]
    pub fn stages(&self) -> &WriteStageMetrics {
        &self.stages
    }

    #[inline]
    fn phase(tag: &str) -> Option<PhaseLabel> {
        PhaseLabel::NAMES
            .binary_search(&tag)
            .ok()
            .map(|index| PhaseLabel::ALL[index])
    }

    /// Records one submit and its duration for a recognized phase tag without allocating.
    #[inline]
    pub fn record_submit(
        &self,
        phase_tag: &'static str,
        outcome: SubmitOutcome,
        duration: Duration,
    ) {
        if ENABLED {
            if let Some(phase) = Self::phase(phase_tag) {
                self.by_phase[phase.index()].submits.inc(outcome);
                self.submit_duration_seconds
                    .observe_duration(phase, duration);
            }
        }
    }

    /// Records one idempotency-cache outcome without allocating.
    #[inline]
    pub fn record_idempotency(&self, outcome: IdempotencyOutcome) {
        self.idempotency.inc(outcome);
    }

    /// Counts one WAL skip for a recognized phase tag without allocating.
    #[inline]
    pub fn record_wal_skip(&self, phase_tag: &'static str) {
        if ENABLED {
            if let Some(phase) = Self::phase(phase_tag) {
                self.by_phase[phase.index()].wal_skip.inc();
            }
        }
    }

    /// Counts one apply error for recognized phase and error tags without allocating.
    #[inline]
    pub fn record_apply_error(&self, phase_tag: &'static str, error_tag: &'static str) {
        if ENABLED {
            if let (Some(phase), Ok(error)) = (
                Self::phase(phase_tag),
                ApplyErrorLabel::NAMES.binary_search(&error_tag),
            ) {
                self.by_phase[phase.index()]
                    .apply_errors
                    .inc(ApplyErrorLabel::ALL[error]);
            }
        }
    }

    /// Allocates a read-only snapshot, listing observed phase and error rows in label order.
    #[must_use]
    pub fn snapshot(&self) -> WriterMetricsSnapshot {
        let mut by_phase = Vec::new();
        let mut apply_errors = Vec::new();
        for ((phase, submit_duration_seconds), entry) in
            self.submit_duration_seconds.iter().zip(&self.by_phase)
        {
            let submit_ok = entry.submits.get(SubmitOutcome::Ok);
            let submit_err = entry.submits.get(SubmitOutcome::Err);
            let submit_conflict = entry.submits.get(SubmitOutcome::Conflict);
            let wal_skip = entry.wal_skip.get();
            if submit_ok | submit_err | submit_conflict | wal_skip | submit_duration_seconds.count
                != 0
            {
                by_phase.push(PerPhaseSnapshot {
                    phase,
                    submit_ok,
                    submit_err,
                    submit_conflict,
                    wal_skip,
                    submit_duration_seconds,
                });
            }
            apply_errors.extend(entry.apply_errors.iter().filter_map(|(error, count)| {
                (count != 0).then_some(ApplyErrorSnapshot {
                    phase,
                    error,
                    count,
                })
            }));
        }
        WriterMetricsSnapshot {
            by_phase,
            apply_errors,
            idempotency_hit: self.idempotency.get(IdempotencyOutcome::Hit),
            idempotency_miss: self.idempotency.get(IdempotencyOutcome::Miss),
            idempotency_conflict: self.idempotency.get(IdempotencyOutcome::Conflict),
            stages: self.stages.snapshot(),
        }
    }
}

impl Default for WriterMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`WriterMetrics`]. Crosses async boundaries
/// freely; `/metrics` exposition reads from this.
#[derive(Clone, Debug)]
pub struct WriterMetricsSnapshot {
    pub by_phase: Vec<PerPhaseSnapshot>,
    pub apply_errors: Vec<ApplyErrorSnapshot>,
    pub idempotency_hit: u64,
    pub idempotency_miss: u64,
    pub idempotency_conflict: u64,
    pub stages: WriteStageMetricsSnapshot,
}

impl WriterMetricsSnapshot {
    /// Convenience accessor — sum of submit-ok counts across every
    /// phase tag. Useful for higher-level assertions in tests and
    /// dashboard "total writes" tiles.
    #[must_use]
    pub fn submit_ok_total(&self) -> u64 {
        self.by_phase.iter().map(|p| p.submit_ok).sum()
    }
}

#[derive(Clone, Debug)]
pub struct PerPhaseSnapshot {
    pub phase: &'static str,
    pub submit_ok: u64,
    pub submit_err: u64,
    pub submit_conflict: u64,
    pub wal_skip: u64,
    pub submit_duration_seconds: HistogramSnapshot,
}

#[derive(Clone, Debug)]
pub struct ApplyErrorSnapshot {
    pub phase: &'static str,
    pub error: &'static str,
    pub count: u64,
}

impl SubmitOutcome {
    /// Returns the static outcome label.
    #[must_use]
    pub fn label(self) -> &'static str {
        Self::NAMES[self.index()]
    }
}

impl IdempotencyOutcome {
    /// Returns the static outcome label.
    #[must_use]
    pub fn label(self) -> &'static str {
        Self::NAMES[self.index()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_and_error_tags_are_sorted_and_distinct() {
        assert!(PhaseLabel::NAMES.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(ApplyErrorLabel::NAMES
            .windows(2)
            .all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn writer_metrics_start_at_zero() {
        let m = WriterMetrics::new();
        let s = m.snapshot();
        assert!(s.by_phase.is_empty());
        assert!(s.apply_errors.is_empty());
        assert_eq!(s.idempotency_hit, 0);
        assert_eq!(s.idempotency_miss, 0);
        assert_eq!(s.idempotency_conflict, 0);
    }

    #[test]
    fn counters_increment_independently_per_phase_tag() {
        let m = WriterMetrics::new();
        m.record_submit(
            "upsert_memory",
            SubmitOutcome::Ok,
            Duration::from_micros(100),
        );
        m.record_submit(
            "upsert_memory",
            SubmitOutcome::Ok,
            Duration::from_micros(150),
        );
        m.record_submit("link", SubmitOutcome::Err, Duration::from_micros(80));

        let snap = m.snapshot();
        if !ENABLED {
            assert!(snap.by_phase.is_empty());
            return;
        }
        // Two distinct tags observed.
        assert_eq!(snap.by_phase.len(), 2);

        let upsert = snap
            .by_phase
            .iter()
            .find(|p| p.phase == "upsert_memory")
            .expect("upsert_memory phase entry");
        assert_eq!(upsert.submit_ok, 2);
        assert_eq!(upsert.submit_err, 0);
        assert_eq!(upsert.submit_conflict, 0);
        // Two observations → histogram count == 2; sum ≈ 250µs = 0.00025s.
        assert_eq!(upsert.submit_duration_seconds.count, 2);
        assert!((upsert.submit_duration_seconds.sum - 0.000_250).abs() < 1e-6);

        let link = snap
            .by_phase
            .iter()
            .find(|p| p.phase == "link")
            .expect("link phase entry");
        assert_eq!(link.submit_ok, 0);
        assert_eq!(link.submit_err, 1);
        assert_eq!(link.submit_duration_seconds.count, 1);
    }

    #[test]
    fn idempotency_outcomes_count_separately() {
        let m = WriterMetrics::new();
        m.record_idempotency(IdempotencyOutcome::Hit);
        m.record_idempotency(IdempotencyOutcome::Hit);
        m.record_idempotency(IdempotencyOutcome::Miss);
        m.record_idempotency(IdempotencyOutcome::Conflict);
        let s = m.snapshot();
        assert_eq!(s.idempotency_hit, 2 * u64::from(ENABLED));
        assert_eq!(s.idempotency_miss, u64::from(ENABLED));
        assert_eq!(s.idempotency_conflict, u64::from(ENABLED));
    }

    #[test]
    fn wal_skip_counts_per_tag() {
        let m = WriterMetrics::new();
        m.record_wal_skip("void_statement");
        m.record_wal_skip("void_statement");
        m.record_wal_skip("update_kind");
        let s = m.snapshot();
        if !ENABLED {
            assert!(s.by_phase.is_empty());
            return;
        }
        let void = s
            .by_phase
            .iter()
            .find(|p| p.phase == "void_statement")
            .unwrap();
        let upd = s
            .by_phase
            .iter()
            .find(|p| p.phase == "update_kind")
            .unwrap();
        assert_eq!(void.wal_skip, 2);
        assert_eq!(upd.wal_skip, 1);
    }

    #[test]
    fn apply_errors_keyed_by_phase_and_error_tag() {
        let m = WriterMetrics::new();
        m.record_apply_error("upsert_memory", "storage");
        m.record_apply_error("upsert_memory", "storage");
        m.record_apply_error("link", "not_found");
        let s = m.snapshot();
        if !ENABLED {
            assert!(s.apply_errors.is_empty());
            return;
        }
        assert_eq!(s.apply_errors.len(), 2);
        let storage = s
            .apply_errors
            .iter()
            .find(|e| e.phase == "upsert_memory" && e.error == "storage")
            .unwrap();
        assert_eq!(storage.count, 2);
        let nf = s
            .apply_errors
            .iter()
            .find(|e| e.phase == "link" && e.error == "not_found")
            .unwrap();
        assert_eq!(nf.count, 1);
    }

    #[test]
    fn submit_ok_total_sums_across_tags() {
        let m = WriterMetrics::new();
        m.record_submit("upsert_memory", SubmitOutcome::Ok, Duration::from_micros(1));
        m.record_submit("link", SubmitOutcome::Ok, Duration::from_micros(1));
        m.record_submit("link", SubmitOutcome::Ok, Duration::from_micros(1));
        m.record_submit("link", SubmitOutcome::Err, Duration::from_micros(1));
        let s = m.snapshot();
        assert_eq!(s.submit_ok_total(), 3 * u64::from(ENABLED));
    }
}
