//! Per-space statistics the planner reads to choose access strategies and estimate rows.
//!
//! These are values only: the caller reads them from the space and passes them in, so
//! planning performs no storage read.

use brain_metadata::space_stats::{IndexEstimate, PrefixCount, PublishedCount};
use brain_metadata::RecordStamp;
use brain_storage::wal::Lsn;

use crate::config::PlannerConfig;
use crate::recall_limits::LEXICAL_CANDIDATES;

use super::budget::{Estimate, QueryBudget};
use super::vector_access::VectorAccessStats;
use super::{QueryScope, ReadSource, SeekConstraint};

/// Immutable access inventory and physical posting counts for a row snapshot.
/// Each alternate source reads the same relation occurrence and has its own adapter name and keys.
pub trait RowStatistics {
    fn scope(&self) -> QueryScope;
    fn publication(&self) -> Option<RecordStamp>;

    fn indexes(&self, source: &ReadSource) -> &[ReadSource];

    /// The root or seek's physical postings and the number of populated next-key prefixes.
    fn prefix(&self, source: &ReadSource, seek: Option<&SeekConstraint>) -> Option<PrefixCount>;
}

#[derive(Clone, Copy)]
pub struct PinnedRowStats<'a> {
    inventory: &'a dyn RowStatistics,
    current: bool,
}

impl<'a> PinnedRowStats<'a> {
    pub fn new(inventory: &'a dyn RowStatistics, requested: RecordStamp) -> Self {
        Self {
            inventory,
            current: inventory.publication() == Some(requested),
        }
    }

    pub fn scope(self) -> QueryScope {
        self.inventory.scope()
    }

    pub fn indexes(self, source: &ReadSource) -> &'a [ReadSource] {
        self.inventory.indexes(source)
    }

    pub fn prefix(self, source: &ReadSource, seek: Option<&SeekConstraint>) -> Option<PrefixCount> {
        self.current
            .then(|| self.inventory.prefix(source, seek))
            .flatten()
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Cardinality {
    expected: Option<u64>,
    upper: Option<u64>,
}

impl Cardinality {
    pub const fn bounded(expected: u64, upper: u64) -> Self {
        Self {
            expected: Some(expected),
            upper: Some(upper),
        }
    }

    pub fn postings(count: Option<PrefixCount>) -> Self {
        count.map_or_else(Self::default, |count| {
            Self::bounded(count.postings, count.postings)
        })
    }

    pub fn average(root: Option<PrefixCount>) -> Self {
        root.map_or_else(Self::default, |root| {
            let average = root.postings.div_ceil(root.nonempty_children.max(1));
            Self::bounded(average, root.postings)
        })
    }

    pub const fn expected(self) -> Option<u64> {
        self.expected
    }

    pub const fn upper(self) -> Option<u64> {
        self.upper
    }

    pub fn estimate(self) -> Estimate {
        self.expected.map_or(Estimate::Unknown, Estimate::Estimated)
    }

    pub fn plus(self, other: Self) -> Self {
        Self {
            expected: self
                .expected
                .zip(other.expected)
                .map(|(a, b)| a.saturating_add(b)),
            upper: self
                .upper
                .zip(other.upper)
                .and_then(|(a, b)| a.checked_add(b)),
        }
    }

    pub fn product(self, other: Self) -> Self {
        Self {
            expected: self
                .expected
                .zip(other.expected)
                .map(|(a, b)| a.saturating_mul(b)),
            upper: self
                .upper
                .zip(other.upper)
                .and_then(|(a, b)| a.checked_mul(b)),
        }
    }

    pub fn cap(self, rows: u64) -> Self {
        Self {
            expected: self.expected.map(|count| count.min(rows)),
            upper: Some(self.upper.map_or(rows, |count| count.min(rows))),
        }
    }
}

/// Whether the space's lexical postings can answer a cue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LexicalState {
    Absent,
    Ready,
}

/// Where the space's vectors are read from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorResidency {
    /// Every vector scan decrypts the vectors from the space's files.
    OnDisk,
    /// `rows` vectors are held in memory, current through `applied_lsn`.
    Resident { rows: u64, applied_lsn: Lsn },
}

/// Row counts and sizes of one space at one applied LSN. A vector row is a memory row,
/// so the space never holds more vector rows than rows. The lexical posting estimate is
/// unknown unless the caller supplies it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceCounts {
    rows: u64,
    vector_rows: u64,
    edges: u64,
    claims: u64,
    lexical_postings_estimate: Option<PublishedCount<Lsn>>,
}

impl SpaceCounts {
    pub fn new(
        rows: u64,
        vector_rows: u64,
        edges: u64,
        claims: u64,
    ) -> Result<Self, SpaceStatsError> {
        if vector_rows > rows {
            return Err(SpaceStatsError::VectorRowsExceedRows { vector_rows, rows });
        }
        Ok(Self {
            rows,
            vector_rows,
            edges,
            claims,
            lexical_postings_estimate: None,
        })
    }

    /// The same counts with the posting entries the query's cue terms hold, the sum of
    /// their document frequencies. The sum bounds the distinct memories the cue
    /// matches from above.
    #[must_use]
    pub const fn with_lexical_postings_estimate(self, postings: PublishedCount<Lsn>) -> Self {
        Self {
            lexical_postings_estimate: Some(postings),
            ..self
        }
    }

    #[must_use]
    pub const fn rows(self) -> u64 {
        self.rows
    }

    #[must_use]
    pub const fn vector_rows(self) -> u64 {
        self.vector_rows
    }

    #[must_use]
    pub const fn edges(self) -> u64 {
        self.edges
    }

    #[must_use]
    pub const fn claims(self) -> u64 {
        self.claims
    }

    #[must_use]
    pub const fn lexical_postings_estimate(self) -> Option<PublishedCount<Lsn>> {
        self.lexical_postings_estimate
    }
}

/// Statistics of one space generation, or none for a caller that has not read them.
/// With unknown statistics the planner chooses the same plan it chooses without
/// statistics and leaves every estimate unknown.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceStats {
    observed: Option<ObservedSpace>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ObservedSpace {
    counts: SpaceCounts,
    lexical: LexicalState,
    vectors: VectorResidency,
    applied_lsn: Lsn,
    epoch: u64,
    vector_access: Option<VectorAccessStats>,
}

impl SpaceStats {
    #[must_use]
    pub const fn unknown() -> Self {
        Self { observed: None }
    }

    /// Statistics observed at `applied_lsn`. Resident vectors are never ahead of the
    /// space they were loaded from.
    pub fn observed(
        counts: SpaceCounts,
        lexical: LexicalState,
        vectors: VectorResidency,
        applied_lsn: Lsn,
        epoch: u64,
    ) -> Result<Self, SpaceStatsError> {
        if let VectorResidency::Resident {
            rows,
            applied_lsn: resident,
        } = vectors
        {
            if resident > applied_lsn {
                return Err(SpaceStatsError::ResidentAheadOfSpace {
                    resident: resident.0,
                    applied: applied_lsn.0,
                });
            }
            if resident == applied_lsn && rows > counts.vector_rows() {
                return Err(SpaceStatsError::VectorRowsExceedRows {
                    vector_rows: rows,
                    rows: counts.vector_rows(),
                });
            }
        }
        Ok(Self {
            observed: Some(ObservedSpace {
                counts,
                lexical,
                vectors,
                applied_lsn,
                epoch,
                vector_access: None,
            }),
        })
    }

    /// The same statistics with what the memory-vector lane's access path is chosen from.
    /// Unknown statistics stay unknown: a caller that has not observed the space plans
    /// without them.
    #[must_use]
    pub fn with_vector_access(self, access: VectorAccessStats) -> Self {
        Self {
            observed: self.observed.map(|observed| ObservedSpace {
                vector_access: Some(access),
                ..observed
            }),
        }
    }

    /// What the memory-vector lane's access path is chosen from, when the caller read it.
    #[must_use]
    pub fn vector_access(&self) -> Option<VectorAccessStats> {
        self.observed.and_then(|observed| observed.vector_access)
    }

    #[must_use]
    pub const fn is_known(&self) -> bool {
        self.observed.is_some()
    }

    #[must_use]
    pub fn counts(&self) -> Option<SpaceCounts> {
        self.observed.map(|observed| observed.counts)
    }

    #[must_use]
    pub fn rows(&self) -> Option<u64> {
        self.counts().map(SpaceCounts::rows)
    }

    #[must_use]
    pub fn vector_rows(&self) -> Option<u64> {
        self.vector_estimate().current_rows()
    }

    /// The bound for scanning authoritative vector records when an accelerator
    /// lacks coverage for the records observation.
    #[must_use]
    pub fn vector_scan_rows(&self) -> Option<u64> {
        self.counts().map(SpaceCounts::vector_rows)
    }

    /// The physical vector publication, with its coverage relative to the
    /// records observation. On-disk scans have a row-based upper bound.
    #[must_use]
    pub fn vector_estimate(&self) -> IndexEstimate<Lsn> {
        let Some(observed) = self.observed else {
            return IndexEstimate::Unknown;
        };
        self.vector_estimate_at(observed.applied_lsn)
    }

    #[must_use]
    pub fn vector_estimate_at(&self, requested: Lsn) -> IndexEstimate<Lsn> {
        let Some(observed) = self.observed else {
            return IndexEstimate::Unknown;
        };
        let count = match observed.vectors {
            VectorResidency::OnDisk => {
                PublishedCount::new(observed.counts.vector_rows(), observed.applied_lsn)
            }
            VectorResidency::Resident { rows, applied_lsn } => {
                PublishedCount::new(rows, applied_lsn)
            }
        };
        count.at(requested)
    }

    #[must_use]
    pub fn edges(&self) -> Option<u64> {
        self.counts().map(SpaceCounts::edges)
    }

    #[must_use]
    pub fn claims(&self) -> Option<u64> {
        self.counts().map(SpaceCounts::claims)
    }

    /// The cue's document-frequency bound with its own publication frontier.
    #[must_use]
    pub fn lexical_estimate(&self) -> IndexEstimate<Lsn> {
        let Some(observed) = self.observed else {
            return IndexEstimate::Unknown;
        };
        self.lexical_estimate_at(observed.applied_lsn)
    }

    #[must_use]
    pub fn lexical_estimate_at(&self, requested: Lsn) -> IndexEstimate<Lsn> {
        let Some(observed) = self
            .observed
            .filter(|space| space.lexical == LexicalState::Ready)
        else {
            return IndexEstimate::Unknown;
        };
        observed
            .counts
            .lexical_postings_estimate()
            .map_or(IndexEstimate::Unknown, |count| count.at(requested))
    }

    /// Sizing bound for a lexical lane. Without DF at the observed publication,
    /// charge up to the observed row count and the lane's candidate budget.
    #[must_use]
    pub fn lexical_postings(&self) -> Option<u64> {
        let observed = self.observed?;
        if observed.lexical != LexicalState::Ready {
            return None;
        }
        let counts = observed.counts;
        let postings = self
            .lexical_estimate()
            .current_rows()
            .map_or(counts.rows, |sum| sum.min(counts.rows));
        Some(postings.min(LEXICAL_CANDIDATES))
    }

    #[must_use]
    pub fn lexical(&self) -> Option<LexicalState> {
        self.observed.map(|observed| observed.lexical)
    }

    #[must_use]
    pub fn vectors(&self) -> Option<VectorResidency> {
        self.observed.map(|observed| observed.vectors)
    }

    #[must_use]
    pub fn applied_lsn(&self) -> Option<Lsn> {
        self.observed.map(|observed| observed.applied_lsn)
    }

    #[must_use]
    pub fn epoch(&self) -> Option<u64> {
        self.observed.map(|observed| observed.epoch)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SpaceStatsError {
    #[error("space holds {vector_rows} vector rows but only {rows} rows")]
    VectorRowsExceedRows { vector_rows: u64, rows: u64 },
    #[error("resident vectors at lsn {resident} are ahead of the space at lsn {applied}")]
    ResidentAheadOfSpace { resident: u64, applied: u64 },
}

/// Everything planning one space operation reads, built by the caller.
#[derive(Clone, Copy, Debug)]
pub struct SpacePlanContext<'a> {
    config: &'a PlannerConfig,
    stats: SpaceStats,
    budget: QueryBudget,
}

impl<'a> SpacePlanContext<'a> {
    #[must_use]
    pub const fn new(config: &'a PlannerConfig, stats: SpaceStats, budget: QueryBudget) -> Self {
        Self {
            config,
            stats,
            budget,
        }
    }

    #[must_use]
    pub const fn config(&self) -> &'a PlannerConfig {
        self.config
    }

    #[must_use]
    pub const fn stats(&self) -> &SpaceStats {
        &self.stats
    }

    #[must_use]
    pub const fn budget(&self) -> QueryBudget {
        self.budget
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::time::Duration;

    use super::*;
    use crate::query::{AnnState, OperatorBudget, VectorCosts};

    #[test]
    fn unknown_stats_report_nothing() {
        let stats = SpaceStats::unknown();
        assert!(!stats.is_known());
        assert_eq!(stats.counts(), None);
        assert_eq!(stats.vector_rows(), None);
        assert_eq!(stats.lexical(), None);
        assert_eq!(stats.vectors(), None);
        assert_eq!(stats.applied_lsn(), None);
        assert_eq!(stats.epoch(), None);
        assert_eq!(stats.lexical_postings(), None);
        assert_eq!(stats.vector_access(), None);
    }

    #[test]
    fn vector_access_stats_ride_only_on_observed_stats() {
        let access = VectorAccessStats::new(
            AnnState::Ready {
                nodes: 3,
                tombstoned: 1,
            },
            VectorCosts::new(Some(Duration::from_nanos(5)), None, None),
            Duration::from_millis(2),
            NonZeroUsize::MIN,
        );
        assert_eq!(
            SpaceStats::unknown()
                .with_vector_access(access)
                .vector_access(),
            None
        );
        let counts = SpaceCounts::new(3, 3, 0, 0).unwrap();
        let observed = SpaceStats::observed(
            counts,
            LexicalState::Ready,
            VectorResidency::OnDisk,
            Lsn(1),
            0,
        )
        .unwrap();
        assert_eq!(observed.vector_access(), None);
        let planned = observed.with_vector_access(access);
        assert_eq!(planned.vector_access(), Some(access));
        assert_eq!(planned.counts(), observed.counts());
        assert_eq!(planned.applied_lsn(), observed.applied_lsn());
    }

    #[test]
    fn estimates_preserve_the_index_publication_frontier() {
        let applied = Lsn(5);
        let counts = SpaceCounts::new(10, 8, 0, 0).unwrap();
        let zero_before = PublishedCount::new(0, Lsn(4));
        let zero_now = PublishedCount::new(0, applied);
        let zero_after = PublishedCount::new(0, Lsn(6));

        let observe = |counts, lexical, vectors| {
            SpaceStats::observed(counts, lexical, vectors, applied, 0).unwrap()
        };
        let stats = observe(
            counts.with_lexical_postings_estimate(zero_before),
            LexicalState::Ready,
            VectorResidency::Resident {
                rows: 0,
                applied_lsn: Lsn(4),
            },
        );
        assert_eq!(
            stats.lexical_estimate(),
            IndexEstimate::Lagging(zero_before)
        );
        assert_eq!(stats.vector_estimate(), IndexEstimate::Lagging(zero_before));
        assert_eq!(stats.lexical_postings(), Some(10));
        assert_eq!(stats.vector_rows(), None);
        assert_eq!(stats.vector_scan_rows(), Some(8));

        let stats = observe(
            counts.with_lexical_postings_estimate(zero_now),
            LexicalState::Ready,
            VectorResidency::Resident {
                rows: 0,
                applied_lsn: applied,
            },
        );
        assert_eq!(stats.lexical_estimate(), IndexEstimate::Current(zero_now));
        assert_eq!(stats.vector_estimate(), IndexEstimate::Current(zero_now));
        assert_eq!(stats.lexical_postings(), Some(0));
        assert_eq!(stats.vector_rows(), Some(0));

        let stats = observe(
            counts.with_lexical_postings_estimate(zero_after),
            LexicalState::Ready,
            VectorResidency::OnDisk,
        );
        assert_eq!(stats.lexical_estimate(), IndexEstimate::Ahead(zero_after));
        assert_eq!(stats.lexical_postings(), Some(10));
        assert_eq!(
            stats.vector_estimate(),
            IndexEstimate::Current(PublishedCount::new(8, applied))
        );
        assert_eq!(
            observe(counts, LexicalState::Ready, VectorResidency::OnDisk).lexical_estimate(),
            IndexEstimate::Unknown
        );
        assert_eq!(
            SpaceStats::unknown().vector_estimate(),
            IndexEstimate::Unknown
        );
    }

    #[test]
    fn lexical_postings_prefer_document_frequency_and_cap() {
        let stats = |counts, lexical| {
            SpaceStats::observed(counts, lexical, VectorResidency::OnDisk, Lsn(1), 0).unwrap()
        };
        let counts = SpaceCounts::new(1_000, 0, 0, 0).unwrap();
        assert_eq!(
            stats(counts, LexicalState::Ready).lexical_postings(),
            Some(1_000)
        );
        let with_df = counts.with_lexical_postings_estimate(PublishedCount::new(7, Lsn(1)));
        assert_eq!(
            stats(with_df, LexicalState::Ready).lexical_postings(),
            Some(7)
        );
        assert_eq!(
            stats(with_df, LexicalState::Absent).lexical_postings(),
            None
        );
        let over = counts
            .with_lexical_postings_estimate(PublishedCount::new(LEXICAL_CANDIDATES + 1, Lsn(1)));
        assert_eq!(
            stats(over, LexicalState::Ready).lexical_postings(),
            Some(1_000)
        );
        let large = SpaceCounts::new(LEXICAL_CANDIDATES * 2, 0, 0, 0).unwrap();
        let over = large
            .with_lexical_postings_estimate(PublishedCount::new(LEXICAL_CANDIDATES + 1, Lsn(1)));
        assert_eq!(
            stats(over, LexicalState::Ready).lexical_postings(),
            Some(LEXICAL_CANDIDATES)
        );
        let absent_terms = counts.with_lexical_postings_estimate(PublishedCount::new(0, Lsn(1)));
        assert_eq!(
            stats(absent_terms, LexicalState::Ready).lexical_postings(),
            Some(0)
        );
    }

    #[test]
    fn lexical_postings_union_bound_never_exceeds_rows() {
        let counts = SpaceCounts::new(3, 3, 0, 0).unwrap();
        let stats = |sum| {
            SpaceStats::observed(
                counts.with_lexical_postings_estimate(PublishedCount::new(sum, Lsn(1))),
                LexicalState::Ready,
                VectorResidency::OnDisk,
                Lsn(1),
                0,
            )
            .unwrap()
            .lexical_postings()
        };
        assert_eq!(stats(1), Some(1));
        assert_eq!(stats(3), Some(3));
        assert_eq!(stats(5), Some(3));
    }

    #[test]
    fn observed_stats_carry_every_count() {
        let counts = SpaceCounts::new(10, 7, 3, 2).unwrap();
        let vectors = VectorResidency::Resident {
            rows: 7,
            applied_lsn: Lsn(9),
        };
        let stats = SpaceStats::observed(counts, LexicalState::Ready, vectors, Lsn(9), 4).unwrap();
        assert!(stats.is_known());
        assert_eq!(stats.rows(), Some(10));
        assert_eq!(stats.vector_rows(), Some(7));
        assert_eq!(stats.edges(), Some(3));
        assert_eq!(stats.claims(), Some(2));
        assert_eq!(stats.lexical(), Some(LexicalState::Ready));
        assert_eq!(stats.vectors(), Some(vectors));
        assert_eq!(stats.applied_lsn(), Some(Lsn(9)));
        assert_eq!(stats.epoch(), Some(4));
    }

    #[test]
    fn vector_rows_never_exceed_rows() {
        assert_eq!(
            SpaceCounts::new(4, 5, 0, 0),
            Err(SpaceStatsError::VectorRowsExceedRows {
                vector_rows: 5,
                rows: 4,
            })
        );
        assert!(SpaceCounts::new(5, 5, 0, 0).is_ok());
    }

    #[test]
    fn resident_vectors_never_ahead_of_space() {
        let counts = SpaceCounts::new(1, 1, 0, 0).unwrap();
        let resident = |lsn| VectorResidency::Resident {
            rows: 1,
            applied_lsn: Lsn(lsn),
        };
        assert_eq!(
            SpaceStats::observed(counts, LexicalState::Absent, resident(6), Lsn(5), 0),
            Err(SpaceStatsError::ResidentAheadOfSpace {
                resident: 6,
                applied: 5,
            })
        );
        assert!(SpaceStats::observed(counts, LexicalState::Absent, resident(4), Lsn(5), 0).is_ok());
        assert!(SpaceStats::observed(
            counts,
            LexicalState::Absent,
            VectorResidency::OnDisk,
            Lsn(5),
            0
        )
        .is_ok());
    }

    #[test]
    fn plan_context_returns_its_inputs() {
        let config = PlannerConfig::default();
        let budget = QueryBudget::new(OperatorBudget::new(1, 2, 3, 4));
        let context = SpacePlanContext::new(&config, SpaceStats::unknown(), budget);
        assert!(std::ptr::eq(context.config(), &config));
        assert_eq!(context.stats(), &SpaceStats::unknown());
        assert_eq!(context.budget(), budget);
    }
}
