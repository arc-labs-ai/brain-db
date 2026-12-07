//! `ExtractorWorker` metric family.

use brain_telemetry::{
    label_enum, Buckets, Counter, CounterVec, Histogram, HistogramSnapshot, Labels, Unit,
};

use super::histograms::DEFAULT_CYCLE_BUCKETS_SECONDS;

static LLM_TOKENS_PER_QUERY_BUCKETS: Buckets = Buckets {
    le: &[
        50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 3000.0, 4000.0, 6000.0, 10000.0,
    ],
    unit: Unit::Count,
};

static LLM_NEIGHBORS_INCLUDED_BUCKETS: Buckets = Buckets {
    le: &[0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0],
    unit: Unit::Count,
};

static LLM_CONTEXT_FETCH_BUCKETS_SECONDS: Buckets = Buckets {
    le: &[
        0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
    ],
    unit: Unit::Seconds,
};

label_enum! {
    pub enum ResolverOutcome {
        Exact => "exact",
        Alias => "alias",
        Fuzzy => "fuzzy",
        Embedding => "embedding",
        Disambiguated => "disambiguated",
        Create => "create",
    }
}

impl ResolverOutcome {
    /// Returns the static exposition label without allocating.
    #[must_use]
    pub fn label(self) -> &'static str {
        Self::NAMES[self.index()]
    }
}

label_enum! {
    pub enum ExtractorItemKind {
        Entity => "entity",
        Statement => "statement",
        Relation => "relation",
        Mention => "mention",
        HyPe => "hype",
    }
}

impl ExtractorItemKind {
    /// Returns the static exposition label without allocating.
    #[must_use]
    pub fn label(self) -> &'static str {
        Self::NAMES[self.index()]
    }
}

label_enum! {
    pub enum TierKind {
        Pattern => "pattern",
        Classifier => "classifier",
        Llm => "llm",
    }
}

impl TierKind {
    /// Returns the static exposition label without allocating.
    #[must_use]
    pub fn label(self) -> &'static str {
        Self::NAMES[self.index()]
    }
}

label_enum! {
    pub enum TierStatus {
        Ran => "ran",
        Skipped => "skipped",
        Failed => "failed",
    }
}

impl TierStatus {
    /// Returns the static exposition label without allocating.
    #[must_use]
    pub fn label(self) -> &'static str {
        Self::NAMES[self.index()]
    }
}

label_enum! {
    enum ApplyDropReason {
        ArtifactEdgeEndpointUnresolved => "artifact_edge_endpoint_unresolved",
        NoMentionSubject => "no_mention_subject",
        PredicateInvalid => "predicate_invalid",
        RelationValueObject => "relation_value_object",
        ObjectMissing => "object_missing",
        DeclaredValueTypeMismatch => "declared_value_type_mismatch",
        SelfReference => "self_reference",
        NilEndpoint => "nil_endpoint",
        CreateRejected => "create_rejected",
        EvidenceTierUnreadable => "evidence_tier_unreadable",
        SubjectUnresolved => "subject_unresolved",
        EndpointUnresolved => "endpoint_unresolved",
        RelationTypeInvalid => "relation_type_invalid",
        LlmAbandonedItem => "llm_abandoned_item",
        LlmAbandonedProvider => "llm_abandoned_provider",
        StatementLowConfidence => "statement_low_confidence",
        VagueObject => "vague_object",
        ClauseObject => "clause_object",
        ApplyAbandonedDeterministic => "apply_abandoned_deterministic",
        ApplyAbandonedExhausted => "apply_abandoned_exhausted",
        GateAbandoned => "gate_abandoned",
    }
}

/// Per-shard extractor counters and histograms.
pub struct ExtractorMetrics {
    drops_total: Counter,
    hints_sent_total: Counter,
    hype_deadline_deferrals_total: Counter,
    hype_deadline_timeouts_total: Counter,
    /// One counter per registered apply-drop reason.
    apply_dropped_total: CounterVec<ApplyDropReason>,
    /// Open-vocab predicate surface forms folded onto an existing near-
    /// synonym predicate id by embedding-cosine consolidation instead of
    /// minting a fragmenting duplicate. A rising count means the extractor
    /// vocabulary is converging rather than sprawling.
    predicate_consolidated_total: Counter,
    /// Indexed by [`ExtractorItemKind`].
    items_written_total: CounterVec<ExtractorItemKind>,
    llm_micro_usd_spent_total: Counter,
    cycle_duration_seconds: Histogram,
    /// `tier_idx * 3 + status_idx`.
    tier_runs_total: [CounterVec<TierStatus>; TierKind::ALL.len()],
    /// Indexed by [`ResolverOutcome`].
    resolver_outcome_total: CounterVec<ResolverOutcome>,
    /// Approximate input tokens per LLM call (post-truncation).
    /// Operators tune the neighbor budget by watching this histogram
    /// — a p99 pushed against the 4000-token cap means the prompt
    /// builder is actively trimming neighbors on most calls.
    llm_tokens_per_query: Histogram,
    /// Neighbor entries that survived budget truncation. A p99 well
    /// below the configured `top_m` means the budget is firing
    /// often; raising the budget or dropping `top_m` is in order.
    llm_neighbors_included: Histogram,
    /// Wall-clock for `fetch_extractor_context`. Doesn't include the
    /// LLM call itself — strictly the HNSW search + redb reads that
    /// build the prompt context bundle.
    llm_context_fetch_duration_seconds: Histogram,
}

impl ExtractorMetrics {
    /// Construct a zeroed instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            drops_total: Counter::new(),
            hints_sent_total: Counter::new(),
            hype_deadline_deferrals_total: Counter::new(),
            hype_deadline_timeouts_total: Counter::new(),
            apply_dropped_total: CounterVec::new(),
            predicate_consolidated_total: Counter::new(),
            items_written_total: CounterVec::new(),
            llm_micro_usd_spent_total: Counter::new(),
            cycle_duration_seconds: Histogram::new(&DEFAULT_CYCLE_BUCKETS_SECONDS),
            tier_runs_total: std::array::from_fn(|_| CounterVec::new()),
            resolver_outcome_total: CounterVec::new(),
            llm_tokens_per_query: Histogram::new(&LLM_TOKENS_PER_QUERY_BUCKETS),
            llm_neighbors_included: Histogram::new(&LLM_NEIGHBORS_INCLUDED_BUCKETS),
            llm_context_fetch_duration_seconds: Histogram::new(&LLM_CONTEXT_FETCH_BUCKETS_SECONDS),
        }
    }

    /// Bumped when the bounded extractor channel is full and a wakeup hint is dropped.
    #[inline]
    pub fn inc_drop(&self) {
        self.drops_total.inc();
    }

    /// Counts wakeup hints accepted by the extractor channel after commit.
    #[inline]
    pub fn inc_hint_sent(&self) {
        self.hints_sent_total.inc();
    }

    /// Counts HyPE calls deferred because the remaining cycle budget is below the floor.
    #[inline]
    pub fn inc_hype_deadline_deferral(&self) {
        self.hype_deadline_deferrals_total.inc();
    }

    /// Counts HyPE calls that exhausted their cycle deadline.
    #[inline]
    pub fn inc_hype_deadline_timeout(&self) {
        self.hype_deadline_timeouts_total.inc();
    }

    /// Bumped by the apply pass when a genuine extracted item (entity,
    /// statement, or relation) could not be persisted. Records registered
    /// reasons without allocating. Unregistered reasons are ignored.
    #[inline]
    pub fn inc_apply_dropped(&self, reason: &str) {
        if brain_telemetry::ENABLED {
            if let Some(index) = ApplyDropReason::NAMES
                .iter()
                .position(|name| *name == reason)
            {
                self.apply_dropped_total.inc(ApplyDropReason::ALL[index]);
            }
        }
    }

    /// Bumped when a would-be-fresh open-vocab predicate is folded onto an
    /// existing near-synonym predicate id instead of minting a duplicate.
    #[inline]
    pub fn inc_predicate_consolidated(&self) {
        self.predicate_consolidated_total.inc();
    }

    /// Bumped by the worker per successfully-written item, by kind.
    #[inline]
    pub fn add_items_written(&self, kind: ExtractorItemKind, n: u64) {
        self.items_written_total.add(kind, n);
    }

    /// Bumped by the worker when the LLM extractor reports cost (in
    /// dollar-micro-units, 1e-6 USD).
    #[inline]
    pub fn add_llm_micro_usd(&self, n: u64) {
        self.llm_micro_usd_spent_total.add(n);
    }

    /// Observed once per cycle (wall-clock).
    #[inline]
    pub fn observe_cycle_duration(&self, seconds: f64) {
        if brain_telemetry::ENABLED {
            self.cycle_duration_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    /// Bumped once per tier per processed memory with the tier's
    /// outcome status.
    #[inline]
    pub fn inc_tier_run(&self, tier: TierKind, status: TierStatus) {
        self.tier_runs_total[tier.index()].inc(status);
    }

    /// Bumped once per resolved entity mention with the resolver
    /// outcome.
    #[inline]
    pub fn inc_resolver_outcome(&self, outcome: ResolverOutcome) {
        self.resolver_outcome_total.inc(outcome);
    }

    /// Observed once per LLM-tier dispatch — the approximate input
    /// tokens after prompt-budget truncation. Lets operators see the
    /// distribution of prompt sizes the bounded-context path
    /// actually delivers.
    #[inline]
    pub fn observe_llm_tokens_per_query(&self, tokens: u64) {
        self.llm_tokens_per_query.observe_count(tokens);
    }

    /// Observed once per LLM-tier dispatch — the number of neighbor
    /// entries that survived budget truncation. Distinct from "how
    /// many neighbors did we fetch" because budget enforcement can
    /// drop the lowest-similarity ones to fit the token cap.
    #[inline]
    pub fn observe_llm_neighbors_included(&self, count: usize) {
        self.llm_neighbors_included.observe_count(count as u64);
    }

    /// Observed once per `fetch_extractor_context` call (success or
    /// failure). Excludes the LLM call itself.
    ///
    /// This is the latency ONE MEMORY experiences waiting for its
    /// context, not the cost of the work in isolation: the fetches in a
    /// batch run concurrently on one executor lane, so each observation
    /// includes time spent interleaved behind its siblings. Read it as
    /// per-memory wait, and read the batch's own throughput from the
    /// cycle duration — dividing this by the batch size does not give
    /// the per-fetch cost.
    #[inline]
    pub fn observe_context_fetch_duration(&self, seconds: f64) {
        if brain_telemetry::ENABLED {
            self.llm_context_fetch_duration_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    /// Read-only snapshot for `/metrics`.
    #[must_use]
    pub fn snapshot(&self) -> ExtractorMetricsSnapshot {
        let apply_dropped_total = self
            .apply_dropped_total
            .iter()
            .filter(|&(_, count)| count != 0)
            .map(|(reason, count)| (reason.to_owned(), count))
            .collect();
        let items_written_total = ExtractorItemKind::ALL
            .into_iter()
            .map(|label| self.items_written_total.get(label))
            .collect();
        let tier_runs_total = self
            .tier_runs_total
            .iter()
            .flat_map(|counters| {
                TierStatus::ALL
                    .into_iter()
                    .map(move |status| counters.get(status))
            })
            .collect();
        let resolver_outcome_total = ResolverOutcome::ALL
            .into_iter()
            .map(|label| self.resolver_outcome_total.get(label))
            .collect();
        ExtractorMetricsSnapshot {
            drops_total: self.drops_total.get(),
            hints_sent_total: self.hints_sent_total.get(),
            hype_deadline_deferrals_total: self.hype_deadline_deferrals_total.get(),
            hype_deadline_timeouts_total: self.hype_deadline_timeouts_total.get(),
            apply_dropped_total,
            predicate_consolidated_total: self.predicate_consolidated_total.get(),
            items_written_total,
            llm_micro_usd_spent_total: self.llm_micro_usd_spent_total.get(),
            cycle_duration_seconds: self.cycle_duration_seconds.snapshot(),
            tier_runs_total,
            resolver_outcome_total,
            llm_tokens_per_query: self.llm_tokens_per_query.snapshot(),
            llm_neighbors_included: self.llm_neighbors_included.snapshot(),
            llm_context_fetch_duration_seconds: self.llm_context_fetch_duration_seconds.snapshot(),
        }
    }
}

impl std::fmt::Debug for ExtractorMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtractorMetrics").finish_non_exhaustive()
    }
}

impl Default for ExtractorMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`ExtractorMetrics`].
#[derive(Debug, Clone)]
pub struct ExtractorMetricsSnapshot {
    pub drops_total: u64,
    pub hints_sent_total: u64,
    pub hype_deadline_deferrals_total: u64,
    pub hype_deadline_timeouts_total: u64,
    /// Apply-pass signal loss keyed by `reason`. Any nonzero entry is a real
    /// extracted item that did not persist.
    pub apply_dropped_total: std::collections::HashMap<String, u64>,
    /// Open-vocab predicate surface forms folded onto an existing near-
    /// synonym id by embedding consolidation.
    pub predicate_consolidated_total: u64,
    /// Indexed by [`ExtractorItemKind`] declaration order.
    pub items_written_total: Vec<u64>,
    pub llm_micro_usd_spent_total: u64,
    pub cycle_duration_seconds: HistogramSnapshot,
    /// Indexed by [`TierKind`] first, then [`TierStatus`].
    pub tier_runs_total: Vec<u64>,
    /// Indexed in the same order as [`ResolverOutcome`].
    pub resolver_outcome_total: Vec<u64>,
    pub llm_tokens_per_query: HistogramSnapshot,
    pub llm_neighbors_included: HistogramSnapshot,
    pub llm_context_fetch_duration_seconds: HistogramSnapshot,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extractor_counters_round_trip() {
        let m = ExtractorMetrics::new();
        m.inc_drop();
        m.inc_hint_sent();
        m.add_items_written(ExtractorItemKind::Entity, 3);
        m.add_items_written(ExtractorItemKind::Mention, 3);
        m.add_items_written(ExtractorItemKind::Statement, 2);
        m.add_llm_micro_usd(12_000);
        m.observe_cycle_duration(0.21);
        m.inc_tier_run(TierKind::Pattern, TierStatus::Ran);
        m.inc_tier_run(TierKind::Llm, TierStatus::Skipped);
        m.inc_resolver_outcome(ResolverOutcome::Exact);
        m.inc_resolver_outcome(ResolverOutcome::Create);
        m.inc_apply_dropped("subject_unresolved");
        let s = m.snapshot();
        if !brain_telemetry::ENABLED {
            assert_eq!(s.drops_total, 0);
            assert_eq!(s.cycle_duration_seconds.count, 0);
            assert!(s.items_written_total.iter().all(|&count| count == 0));
            assert!(s.tier_runs_total.iter().all(|&count| count == 0));
            assert!(s.resolver_outcome_total.iter().all(|&count| count == 0));
            assert!(s.apply_dropped_total.is_empty());
            return;
        }
        assert_eq!(s.apply_dropped_total.get("subject_unresolved"), Some(&1));
        assert_eq!(s.apply_dropped_total.len(), 1);
        assert_eq!(s.drops_total, 1);
        assert_eq!(s.hints_sent_total, 1);
        assert_eq!(s.items_written_total[ExtractorItemKind::Entity as usize], 3);
        assert_eq!(
            s.items_written_total[ExtractorItemKind::Mention as usize],
            3
        );
        assert_eq!(
            s.items_written_total[ExtractorItemKind::Statement as usize],
            2
        );
        assert_eq!(
            s.items_written_total[ExtractorItemKind::Relation as usize],
            0
        );
        assert_eq!(s.llm_micro_usd_spent_total, 12_000);
        assert_eq!(s.cycle_duration_seconds.count, 1);
        let pattern_ran_idx =
            TierKind::Pattern as usize * TierStatus::ALL.len() + TierStatus::Ran as usize;
        let llm_skipped_idx =
            TierKind::Llm as usize * TierStatus::ALL.len() + TierStatus::Skipped as usize;
        assert_eq!(s.tier_runs_total[pattern_ran_idx], 1);
        assert_eq!(s.tier_runs_total[llm_skipped_idx], 1);
        assert_eq!(s.resolver_outcome_total[ResolverOutcome::Exact as usize], 1);
        assert_eq!(
            s.resolver_outcome_total[ResolverOutcome::Create as usize],
            1
        );
    }
}
