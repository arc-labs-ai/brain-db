//! Per-retriever read-path metric family.
//!
//! Records what each retriever lane (semantic / lexical / graph)
//! contributed on a served RECALL: how many times it was invoked, how
//! many candidates it returned, and how long it took. The data is
//! MEASURED by the planner executor (per-lane elapsed + candidate
//! counts already ride in `QueryMetadata`) and RECORDED here from the
//! RECALL handler after `execute` returns — the hot fan-out loop is
//! untouched. Cost per recall is a handful of atomic adds plus one
//! histogram observe per lane.
//!
//! Same shared-by-`Arc` pattern as the worker families: the handler
//! side bumps the atomics, `brain-server`'s `/metrics` exposition
//! reads through [`RetrieverMetrics::snapshot`] on scrape.

use brain_telemetry::{
    at_least, label_enum, Buckets, CounterVec, Histogram, HistogramSnapshot, HistogramVec, Labels,
    Level, Unit, ENABLED,
};

/// Bucket bounds (milliseconds) for the per-retriever lane latency
/// histogram.
pub static RETRIEVER_LATENCY_MS_BUCKETS: Buckets = Buckets {
    le: &[
        0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0,
    ],
    unit: Unit::Millis,
};

label_enum! {
    pub enum RetrieverKind {
        Semantic => "semantic",
        Lexical => "lexical",
        Graph => "graph",
    }
}

/// Label values published by the retriever counter families, indexed
/// by [`RetrieverKind`].
pub const RETRIEVER_LABELS: &[&str] = RetrieverKind::NAMES;

impl RetrieverKind {
    /// Returns the exposition label without allocating.
    #[must_use]
    pub fn label(self) -> &'static str {
        RETRIEVER_LABELS[self.index()]
    }
}

/// Metric family for the read-path retriever lanes. One `Arc` is
/// shared between the RECALL handler (which records) and the
/// `/metrics` exposition (which snapshots).
pub struct RetrieverMetrics {
    /// Indexed by [`RetrieverKind`].
    invocations_total: CounterVec<RetrieverKind>,
    /// Indexed by [`RetrieverKind`].
    candidates_total: CounterVec<RetrieverKind>,
    /// One latency histogram per [`RetrieverKind`].
    latency_ms: HistogramVec<RetrieverKind>,
}

impl RetrieverMetrics {
    /// Construct a zeroed instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            invocations_total: CounterVec::new(),
            candidates_total: CounterVec::new(),
            latency_ms: HistogramVec::new(&RETRIEVER_LATENCY_MS_BUCKETS),
        }
    }

    /// Record one invoked retriever lane: bump its invocation counter,
    /// add its returned candidate count, and observe its wall-clock
    /// (milliseconds). The RECALL handler calls this once per lane that
    /// actually ran (skipped lanes are not recorded — they weren't
    /// invoked).
    #[inline]
    pub fn record(&self, retriever: RetrieverKind, elapsed_ms: f64, candidates: u64) {
        self.invocations_total.inc(retriever);
        self.candidates_total.add(retriever, candidates);
        if at_least(Level::Timers) {
            self.latency_ms.observe_ms(retriever, elapsed_ms);
        }
    }

    /// Allocates a snapshot with one entry per lane in label order.
    #[must_use]
    pub fn snapshot(&self) -> RetrieverMetricsSnapshot {
        let invocations_total = RetrieverKind::ALL
            .into_iter()
            .map(|kind| self.invocations_total.get(kind))
            .collect();
        let candidates_total = RetrieverKind::ALL
            .into_iter()
            .map(|kind| self.candidates_total.get(kind))
            .collect();
        let latency_ms = if ENABLED {
            self.latency_ms
                .iter()
                .map(|(_, histogram)| histogram)
                .collect()
        } else {
            let empty = Histogram::new(&RETRIEVER_LATENCY_MS_BUCKETS).snapshot();
            vec![empty; RetrieverKind::ALL.len()]
        };
        RetrieverMetricsSnapshot {
            invocations_total,
            candidates_total,
            latency_ms,
        }
    }
}

impl std::fmt::Debug for RetrieverMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("RetrieverMetrics")
            .field(&self.snapshot())
            .finish()
    }
}

impl Default for RetrieverMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`RetrieverMetrics`]. All `Vec`s are indexed
/// in [`RETRIEVER_LABELS`] order.
#[derive(Debug, Clone)]
pub struct RetrieverMetricsSnapshot {
    pub invocations_total: Vec<u64>,
    pub candidates_total: Vec<u64>,
    pub latency_ms: Vec<HistogramSnapshot>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retriever_counters_round_trip() {
        let m = RetrieverMetrics::new();
        m.record(RetrieverKind::Semantic, 3.0, 40);
        m.record(RetrieverKind::Semantic, 5.0, 10);
        m.record(RetrieverKind::Lexical, 1.0, 7);
        // Graph never invoked this run.
        let s = m.snapshot();
        if !ENABLED {
            assert_eq!(s.invocations_total, [0; RetrieverKind::ALL.len()]);
            assert_eq!(s.candidates_total, [0; RetrieverKind::ALL.len()]);
            assert_eq!(s.latency_ms.len(), RetrieverKind::ALL.len());
            assert!(s.latency_ms.iter().all(|histogram| histogram.count == 0));
            return;
        }
        assert_eq!(s.invocations_total[RetrieverKind::Semantic as usize], 2);
        assert_eq!(s.candidates_total[RetrieverKind::Semantic as usize], 50);
        assert_eq!(s.invocations_total[RetrieverKind::Lexical as usize], 1);
        assert_eq!(s.candidates_total[RetrieverKind::Lexical as usize], 7);
        assert_eq!(s.invocations_total[RetrieverKind::Graph as usize], 0);
        assert_eq!(s.candidates_total[RetrieverKind::Graph as usize], 0);
        assert_eq!(s.latency_ms[RetrieverKind::Semantic as usize].count, 2);
        assert_eq!(s.latency_ms[RetrieverKind::Graph as usize].count, 0);
    }

    #[test]
    fn retriever_labels_match_discriminants() {
        assert_eq!(RetrieverKind::Semantic.label(), "semantic");
        assert_eq!(RetrieverKind::Lexical.label(), "lexical");
        assert_eq!(RetrieverKind::Graph.label(), "graph");
    }
}
