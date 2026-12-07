//! Shared worker histogram buckets and extractor label values.

use brain_telemetry::{Buckets, Unit};

/// Worker cycle-duration bounds in seconds, from 1 ms through 30 s.
pub static DEFAULT_CYCLE_BUCKETS_SECONDS: Buckets = Buckets {
    le: &[
        0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
    ],
    unit: Unit::Seconds,
};

/// AutoEdge neighbour-count bounds per cycle, from 1 through 1000.
pub static DEFAULT_NEIGHBOURS_BUCKETS: Buckets = Buckets {
    le: &[1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0],
    unit: Unit::Count,
};

/// Tier label values published by the extractor `tier_runs_total` and
/// `resolver_outcome_total` counter families on
/// [`super::extractor::ExtractorMetrics`]. The resolver outcome family
/// carries its own label set — which resolver rung answered, not which
/// extractor tier ran.
pub const TIER_LABELS: &[&str] = &["pattern", "classifier", "llm"];
pub const TIER_STATUS_LABELS: &[&str] = &["ran", "skipped", "failed"];
pub const RESOLVER_OUTCOME_LABELS: &[&str] = &[
    "exact",
    "alias",
    "fuzzy",
    "embedding",
    "disambiguated",
    "create",
];

/// Item kinds published by the `items_written_total` counter family
/// on [`super::extractor::ExtractorMetrics`].
pub const ITEM_KIND_LABELS: &[&str] = &["entity", "statement", "relation", "mention", "hype"];
