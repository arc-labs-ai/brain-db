use brain_protocol::ops::memory::{
    trace_encoded_len, MultihopRecallTrace, RecallTraceAdmission, RecallTraceClause,
    RecallTraceCoverageRow, RecallTraceDisposition, RecallTraceHydration, RecallTraceIdentity,
    RecallTraceLane, RecallTraceLaneBudget, RecallTraceOverlay, RecallTraceRanks,
    RecallTraceRefusal, RecallTraceSlot, RecallTraceStatementBucket, RecallTraceStop,
    RecallTraceWork, TraceReadBackend, TraceSection, TRACE_MAX_ENCODED_BYTES,
    TRACE_MAX_LABEL_BYTES, TRACE_MAX_ROW_WITNESSES, TRACE_MAX_SECTION_ROWS,
};
use brain_protocol::ServerRequestId;

use super::{ExecutionContext, QueryExecutionError};

#[derive(Clone, Copy, Debug)]
pub struct TraceLimits {
    encoded_bytes: usize,
    section_rows: usize,
    row_witnesses: usize,
}

impl Default for TraceLimits {
    fn default() -> Self {
        Self {
            encoded_bytes: TRACE_MAX_ENCODED_BYTES,
            section_rows: TRACE_MAX_SECTION_ROWS,
            row_witnesses: TRACE_MAX_ROW_WITNESSES,
        }
    }
}

/// One byte allowance shared by every section of a diagnostic projection.
pub struct TraceBudget {
    remaining_bytes: Option<usize>,
    section_rows: usize,
}

impl TraceBudget {
    /// An empty section charged at the maximum width of its observed counter.
    pub fn section_envelope<T>() -> TraceSection<T> {
        TraceSection {
            observed: u64::MAX,
            truncated: true,
            ..TraceSection::default()
        }
    }

    /// `envelope_bytes` includes every possible section and its reserved fields.
    pub fn new(limits: TraceLimits, envelope_bytes: usize, section_count: usize) -> Self {
        // A section array can grow from a one-byte header to a two-byte header.
        let array_growth = if limits.section_rows >= 24 {
            section_count
        } else {
            0
        };
        Self {
            remaining_bytes: limits
                .encoded_bytes
                .checked_sub(envelope_bytes.saturating_add(array_growth)),
            section_rows: limits.section_rows,
        }
    }

    /// Record every observation and retain an ordered prefix of eligible rows.
    pub fn record<T>(
        &mut self,
        section: &mut TraceSection<T>,
        observed: u64,
        row: T,
        encoded_len: impl FnOnce(&T) -> usize,
    ) -> bool {
        section.observed = section.observed.saturating_add(observed);
        if section.rows.len() == self.section_rows {
            section.truncated = true;
            return false;
        }
        self.remaining_bytes = self
            .remaining_bytes
            .and_then(|remaining| remaining.checked_sub(encoded_len(&row)));
        if self.remaining_bytes.is_none() {
            section.truncated = true;
            return false;
        }
        section.rows.push(row);
        true
    }
}

#[derive(Clone, Copy, Debug)]
pub enum RecallTraceStage {
    Slots,
    Clauses,
    Lanes,
    Dispositions,
    Ranks,
    Coverage,
    Hydration,
}

/// Rows carry only labels and evidence authorized by the admitted execution view.
pub enum TraceRow {
    Executed(RecallTraceStage),
    Omitted {
        stage: RecallTraceStage,
        observed: u64,
    },
    Slot(RecallTraceSlot),
    Clause(RecallTraceClause),
    /// Cumulative observations of the same admitted guard share one row.
    Lane(RecallTraceLaneBudget),
    Disposition(RecallTraceDisposition),
    Rank(RecallTraceRanks),
    Coverage(RecallTraceCoverageRow),
    Hydration(RecallTraceHydration),
}

/// Optional, request-owned projection of an admitted recall execution.
pub struct RecallTraceSink {
    trace: MultihopRecallTrace,
    budget: TraceBudget,
    limits: TraceLimits,
    lane_row_bytes: usize,
}

impl RecallTraceSink {
    /// The query ID, build revision and overlay belong to this execution.
    /// The records frontier comes from the snapshot shared by its read phases.
    /// The overlay frontier is captured with the authorized buffered writes.
    pub fn for_execution(
        capture_trace: bool,
        build_id: &str,
        query_id: ServerRequestId,
        execution: &ExecutionContext<'_>,
        overlay: Option<RecallTraceOverlay>,
        limits: TraceLimits,
    ) -> Result<Option<Self>, QueryExecutionError> {
        if !capture_trace {
            return Ok(None);
        }
        let identity = execution.scope().identity();
        let records_frontier =
            execution.with_snapshot(|phase| Ok(phase.frontier()?.applied_lsn()))?;
        Ok(Some(Self::new(
            RecallTraceIdentity {
                build_id: build_id[..build_id.floor_char_boundary(TRACE_MAX_LABEL_BYTES)].into(),
                query_id,
                namespace_id: *identity.namespace().as_bytes(),
                space_id: *identity.space().0.as_bytes(),
                generation_id: *identity.generation().as_bytes(),
                records_frontier,
                overlay,
            },
            limits,
        )))
    }

    pub fn new(mut identity: RecallTraceIdentity, limits: TraceLimits) -> Self {
        bound_label(&mut identity.build_id);
        let mut trace = MultihopRecallTrace {
            identity,
            slots: Some(TraceBudget::section_envelope()),
            clauses: Some(TraceBudget::section_envelope()),
            lanes: Some(TraceBudget::section_envelope()),
            dispositions: Some(TraceBudget::section_envelope()),
            ranks: Some(TraceBudget::section_envelope()),
            coverage: Some(TraceBudget::section_envelope()),
            hydration: Some(TraceBudget::section_envelope()),
        };
        let lane_row_bytes = trace_encoded_len(&RecallTraceLaneBudget {
            lexical_fallback: Some(
                brain_protocol::ops::memory::RecallTraceLexicalFallback::RecordsFrontierUnavailable,
            ),
            lane: RecallTraceLane::StatementLexical,
            statement_bucket: Some(RecallTraceStatementBucket::OccurrenceAndRelationshipDocuments),
            backend: Some(TraceReadBackend::NativePostings),
            work: RecallTraceWork::DecodedCitations,
            ceiling: u64::MAX,
            consumed: u64::MAX,
            first_stop: Some(RecallTraceStop::CandidateLimit),
        });
        // Guard summaries retain their first stop after detail sampling exhausts its allowance.
        let envelope = trace_encoded_len(&trace) + limits.section_rows * lane_row_bytes;
        let budget = TraceBudget::new(limits, envelope, 7);
        trace.slots = None;
        trace.clauses = None;
        trace.lanes = None;
        trace.dispositions = None;
        trace.ranks = None;
        trace.coverage = None;
        trace.hydration = None;
        Self {
            trace,
            budget,
            limits,
            lane_row_bytes,
        }
    }

    pub fn record(&mut self, row: TraceRow) {
        let trace = &mut self.trace;
        let budget = &mut self.budget;
        match row {
            TraceRow::Executed(stage) => self.note_stage(stage, 0),
            TraceRow::Omitted { stage, observed } => self.note_stage(stage, observed),
            TraceRow::Slot(row) => {
                budget.record(
                    trace.slots.get_or_insert_default(),
                    1,
                    row,
                    trace_encoded_len,
                );
            }
            TraceRow::Clause(mut row) => {
                let section = trace.clauses.get_or_insert_default();
                section.truncated |= row.label.as_mut().is_some_and(bound_label);
                budget.record(section, 1, row, trace_encoded_len);
            }
            TraceRow::Lane(row) => record_lane(
                trace.lanes.get_or_insert_default(),
                self.limits.section_rows,
                self.lane_row_bytes,
                row,
            ),
            TraceRow::Disposition(mut row) => {
                if matches!(
                    row.admission,
                    RecallTraceAdmission::Refused {
                        reason: RecallTraceRefusal::NotVisible | RecallTraceRefusal::NotLive,
                    }
                ) {
                    row.source_memory_id = None;
                    row.document_id = None;
                    row.document_kind = None;
                    row.evidence = None;
                }
                budget.record(
                    trace.dispositions.get_or_insert_default(),
                    row.count,
                    row,
                    trace_encoded_len,
                );
            }
            TraceRow::Rank(row) => {
                budget.record(
                    trace.ranks.get_or_insert_default(),
                    1,
                    row,
                    trace_encoded_len,
                );
            }
            TraceRow::Coverage(mut row) => {
                let section = trace.coverage.get_or_insert_default();
                section.truncated |= bound_witnesses(&mut row.new_evidence, self.limits);
                budget.record(section, 1, row, trace_encoded_len);
            }
            TraceRow::Hydration(mut row) => {
                let section = trace.hydration.get_or_insert_default();
                section.truncated |= bound_witnesses(&mut row.witnesses, self.limits);
                budget.record(section, 1, row, trace_encoded_len);
            }
        }
    }

    fn note_stage(&mut self, stage: RecallTraceStage, omitted: u64) {
        fn note<T>(section: &mut Option<TraceSection<T>>, omitted: u64) {
            let section = section.get_or_insert_default();
            section.observed = section.observed.saturating_add(omitted);
            section.truncated |= omitted != 0;
        }

        let trace = &mut self.trace;
        match stage {
            RecallTraceStage::Slots => note(&mut trace.slots, omitted),
            RecallTraceStage::Clauses => note(&mut trace.clauses, omitted),
            RecallTraceStage::Lanes => note(&mut trace.lanes, omitted),
            RecallTraceStage::Dispositions => note(&mut trace.dispositions, omitted),
            RecallTraceStage::Ranks => note(&mut trace.ranks, omitted),
            RecallTraceStage::Coverage => note(&mut trace.coverage, omitted),
            RecallTraceStage::Hydration => note(&mut trace.hydration, omitted),
        }
    }

    pub fn finish(self) -> MultihopRecallTrace {
        self.trace
    }
}

fn record_lane(
    section: &mut TraceSection<RecallTraceLaneBudget>,
    section_rows: usize,
    reserved_row_bytes: usize,
    row: RecallTraceLaneBudget,
) {
    section.observed = section.observed.saturating_add(1);
    if let Some(previous) = section.rows.iter_mut().find(|previous| {
        previous.lane == row.lane
            && previous.statement_bucket == row.statement_bucket
            && previous.backend == row.backend
            && previous.work == row.work
    }) {
        previous.ceiling = row.ceiling;
        previous.consumed = row.consumed;
        previous.first_stop = previous.first_stop.or(row.first_stop);
        previous.lexical_fallback = row.lexical_fallback.or(previous.lexical_fallback);
        return;
    }
    if section.rows.len() == section_rows {
        section.truncated = true;
        return;
    }
    let reserved = RecallTraceLaneBudget {
        ceiling: u64::MAX,
        consumed: u64::MAX,
        first_stop: Some(RecallTraceStop::CandidateLimit),
        ..row
    };
    if trace_encoded_len(&reserved) > reserved_row_bytes {
        section.truncated = true;
        return;
    }
    section.rows.push(row);
}

fn bound_label(label: &mut String) -> bool {
    let end = label.floor_char_boundary(TRACE_MAX_LABEL_BYTES);
    let truncated = end < label.len();
    label.truncate(end);
    if label.capacity() > TRACE_MAX_LABEL_BYTES {
        label.shrink_to_fit();
    }
    truncated
}

fn bound_witnesses<T>(witnesses: &mut Option<TraceSection<T>>, limits: TraceLimits) -> bool {
    let Some(section) = witnesses else {
        return false;
    };
    section.observed = section.observed.max(section.rows.len() as u64);
    section.rows.truncate(limits.row_witnesses);
    if section.rows.capacity() > limits.row_witnesses {
        section.rows.shrink_to_fit();
    }
    section.truncated |= section.observed > section.rows.len() as u64;
    section.truncated
}

/// Internal access diagnostics carry the occurrence and work counts only.
pub fn trace_required_seek(trace: crate::query::SeekObservation) {
    use crate::query::{Estimate, SeekEnd};

    let (estimate, expected) = match trace.estimate {
        Estimate::Exact(rows) => ("exact", Some(rows)),
        Estimate::Estimated(rows) => ("estimated", Some(rows)),
        Estimate::Unknown => ("unknown", None),
    };
    let stop = |stop| match stop {
        crate::query::QueryStop::Rows => "rows",
        crate::query::QueryStop::Work => "work",
        crate::query::QueryStop::Frontier => "frontier",
        crate::query::QueryStop::Deadline => "deadline",
        crate::query::QueryStop::Cancelled => "cancelled",
    };
    let end = match trace.end {
        SeekEnd::Exhausted => "exhausted",
        SeekEnd::Stopped(reason) => stop(reason),
        SeekEnd::Faulted => "faulted",
        SeekEnd::Open => "open",
    };
    tracing::trace!(
        occurrence = trace.occurrence.0,
        estimate,
        expected,
        seeks = trace.seeks,
        visits = trace.visits,
        rejected = trace.rejected,
        admitted = trace.admitted,
        witnesses = trace.witnesses,
        peak_frontier_bytes = trace.peak_frontier_bytes,
        end,
        "required row seek",
    );
}

pub fn trace_required_read(outcome: &crate::query::ReadOutcome, budget: &crate::query::WorkBudget) {
    use crate::query::{BranchFrontier, ReadStatus};
    let status = match outcome.status() {
        ReadStatus::ExhaustedExact(_) => "exhausted_exact",
        ReadStatus::Approximate(_) => "approximate",
        ReadStatus::Incomplete(_) => "incomplete",
        ReadStatus::Unbound => "unbound",
        ReadStatus::Ambiguous => "ambiguous",
        ReadStatus::HistoryUnavailable => "history_unavailable",
        ReadStatus::Cancelled => "cancelled",
        ReadStatus::Faulted(_) => "faulted",
    };
    let (frontier, outstanding) = match outcome.outstanding() {
        Some((BranchFrontier::Unopened, branches)) => ("unopened", branches.len()),
        Some((BranchFrontier::Pulling, branches)) => ("pulling", branches.len()),
        None => ("exhausted", 0),
    };
    tracing::debug!(
        status,
        frontier,
        outstanding,
        exhausted = outcome.exhausted_branches().len(),
        peak_frontier_bytes = budget.peak_frontier_bytes(),
        "required row read",
    );
}
