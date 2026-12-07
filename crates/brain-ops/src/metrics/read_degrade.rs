//! Rows a read path returned in degraded form.
//!
//! Two projections name a row's vocabulary from a registry, and one
//! resolves a statement's citations from an overflow row. When the thing
//! they read is gone, the read does not fail: it returns the row with the
//! missing part blanked, because one broken row must not deny a caller the
//! healthy rows beside it on the same page.
//!
//! That choice trades a denied page for a quiet lie. The degraded row is
//! shaped like a healthy one, so nothing downstream can tell them apart —
//! an empty evidence list is an ordinary value for a statement that cites
//! nothing, and while an empty qname is a value no write can produce, a
//! client has no way to know that. This family is the only signal that it
//! happened: a rate an operator can alert on, split by which registry
//! broke, because the remedies do not match. A missing predicate or
//! relation-type row is a schema-catalog problem; a missing overflow row is
//! an evidence-storage problem.
//!
//! Process-global on purpose. The counts answer "is the store rotting, and
//! how fast", which is a property of the process an operator scrapes, and
//! the projections that feed it are free functions with no shard handle in
//! scope. The paired `tracing::warn!` at each site carries the identifier
//! of the specific broken row, which is what an operator chases once the
//! rate tells them to look.

use brain_telemetry::{label_enum, Counter, Labels};

label_enum! {
    pub enum ReadDegradeReason {
        PredicateQnameMissing => "predicate_qname_missing",
        RelationTypeQnameMissing => "relation_type_qname_missing",
        EvidenceOverflowMissing => "evidence_overflow_missing",
    }
}

/// Label values published by the degraded-row counter family, indexed by
/// [`ReadDegradeReason`].
pub const READ_DEGRADE_REASON_LABELS: &[&str] = ReadDegradeReason::NAMES;

/// Counter slots in the family, one per [`ReadDegradeReason`].
pub const READ_DEGRADE_REASON_COUNT: usize = READ_DEGRADE_REASON_LABELS.len();

impl ReadDegradeReason {
    /// Returns the exposition label without allocating.
    #[must_use]
    pub fn label(self) -> &'static str {
        READ_DEGRADE_REASON_LABELS[self.index()]
    }
}

/// Degraded rows served, by reason. One row counted per projection, so a
/// page of ten orphans counts ten — the rate is in rows served to clients,
/// not in distinct broken registry entries.
pub struct ReadDegradeMetrics {
    rows_total: [Counter; READ_DEGRADE_REASON_COUNT],
}

impl ReadDegradeMetrics {
    /// Construct a zeroed instance.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rows_total: [const { Counter::new() }; READ_DEGRADE_REASON_COUNT],
        }
    }

    /// Record one row served in degraded form.
    #[inline]
    pub fn inc(&self, reason: ReadDegradeReason) {
        self.rows_total[reason.index()].inc();
    }

    /// Read-only snapshot for `/metrics`.
    #[must_use]
    pub fn snapshot(&self) -> ReadDegradeMetricsSnapshot {
        let rows_total = std::array::from_fn(|index| self.rows_total[index].get());
        ReadDegradeMetricsSnapshot { rows_total }
    }
}

impl std::fmt::Debug for ReadDegradeMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ReadDegradeMetrics")
            .field(&self.snapshot())
            .finish()
    }
}

impl Default for ReadDegradeMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`ReadDegradeMetrics`]. `rows_total` is indexed
/// in [`READ_DEGRADE_REASON_LABELS`] order.
#[derive(Debug, Clone)]
pub struct ReadDegradeMetricsSnapshot {
    pub rows_total: [u64; READ_DEGRADE_REASON_COUNT],
}

impl ReadDegradeMetricsSnapshot {
    /// The count for one reason.
    #[must_use]
    pub fn rows(&self, reason: ReadDegradeReason) -> u64 {
        self.rows_total[reason.index()]
    }
}

static GLOBAL: ReadDegradeMetrics = ReadDegradeMetrics::new();

/// The process-wide degraded-row counters. Read projections bump these;
/// `/metrics` exposition snapshots them.
#[must_use]
pub fn global() -> &'static ReadDegradeMetrics {
    &GLOBAL
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_degrade_counters_round_trip() {
        let m = ReadDegradeMetrics::new();
        m.inc(ReadDegradeReason::PredicateQnameMissing);
        m.inc(ReadDegradeReason::EvidenceOverflowMissing);
        m.inc(ReadDegradeReason::EvidenceOverflowMissing);
        let s = m.snapshot();
        let unit = u64::from(brain_telemetry::ENABLED);
        assert_eq!(s.rows(ReadDegradeReason::PredicateQnameMissing), unit);
        assert_eq!(s.rows(ReadDegradeReason::RelationTypeQnameMissing), 0);
        assert_eq!(s.rows(ReadDegradeReason::EvidenceOverflowMissing), 2 * unit);
    }

    #[test]
    fn read_degrade_reason_labels_match_discriminants() {
        assert_eq!(
            ReadDegradeReason::PredicateQnameMissing.label(),
            "predicate_qname_missing"
        );
        assert_eq!(
            ReadDegradeReason::RelationTypeQnameMissing.label(),
            "relation_type_qname_missing"
        );
        assert_eq!(
            ReadDegradeReason::EvidenceOverflowMissing.label(),
            "evidence_overflow_missing"
        );
    }
}
