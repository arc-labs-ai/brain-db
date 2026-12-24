use std::fmt::Display;
use std::sync::Arc;

use brain_core::MemoryKind;
use brain_metadata::{LexicalAnalyzer, MissedPostings, PostingsTotals, TermSummary};
use brain_storage::wal::Lsn;
use parking_lot::{Mutex, RwLock};

use crate::query::{
    LexicalState, PredicateMatches, SpaceCounts, SpaceStats, SpaceStatsError, VectorResidency,
};

#[cfg(test)]
pub mod predicate_matches_tests;

#[cfg(test)]
mod scale_tests;
#[cfg(test)]
mod tests;

/// The durable memory kinds in facet-count array order.
pub const MEMORY_KINDS: [MemoryKind; 3] = [
    MemoryKind::Episodic,
    MemoryKind::Semantic,
    MemoryKind::Consolidated,
];

/// A set of durable memory kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KindSet(u8);

impl KindSet {
    fn contains(self, kind: MemoryKind) -> bool {
        self.0 & Self::bit(kind) != 0
    }

    fn bit(kind: MemoryKind) -> u8 {
        // The three durable kinds each occupy one bit.
        match kind {
            MemoryKind::Episodic => 1,
            MemoryKind::Semantic => 1 << 1,
            MemoryKind::Consolidated => 1 << 2,
        }
    }

    pub fn iter(self) -> impl Iterator<Item = MemoryKind> {
        MEMORY_KINDS
            .into_iter()
            .filter(move |&kind| self.contains(kind))
    }
}

impl FromIterator<MemoryKind> for KindSet {
    fn from_iter<T: IntoIterator<Item = MemoryKind>>(kinds: T) -> Self {
        Self(
            kinds
                .into_iter()
                .fold(0, |bits, kind| bits | Self::bit(kind)),
        )
    }
}

/// Every row admitted by the recall's full predicate belongs to this facet.
/// The predicate may still reject a facet member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchFacet {
    /// Live memories of the selected kinds, including superseded rows.
    Kinds(KindSet),
    /// Tombstoned memories awaiting reclamation, including restorable rows.
    Forgotten,
}

/// O(1) planning statistics of one resident generation, published after each commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanningCounts {
    rows: u64,
    edges: u64,
    claims: u64,
    lexical: LexicalState,
    applied_lsn: u64,
    documents: u64,
    totals: PostingsTotals,
    stale: bool,
    kind_counts: [Option<u64>; MEMORY_KINDS.len()],
    tombstoned: Option<u64>,
}

impl PlanningCounts {
    pub fn new(
        rows: u64,
        edges: u64,
        claims: u64,
        lexical: LexicalState,
        applied_lsn: u64,
        documents: u64,
        totals: PostingsTotals,
    ) -> Self {
        Self {
            rows,
            edges,
            claims,
            lexical,
            applied_lsn,
            documents,
            totals,
            stale: false,
            kind_counts: [None; MEMORY_KINDS.len()],
            tombstoned: None,
        }
    }

    /// Attach the facet counts from the same publication.
    pub fn with_facet_counts(
        mut self,
        kind_counts: [Option<u64>; MEMORY_KINDS.len()],
        tombstoned: Option<u64>,
    ) -> Self {
        self.kind_counts = kind_counts;
        self.tombstoned = tombstoned;
        self
    }

    /// Estimate the number of rows admitted by a predicate bounded by this facet.
    pub fn predicate_matches(&self, facet: MatchFacet) -> PredicateMatches {
        if self.is_stale() {
            return PredicateMatches::unknown();
        }
        let upper = match facet {
            MatchFacet::Kinds(kinds) => MEMORY_KINDS
                .into_iter()
                .zip(self.kind_counts)
                .filter(|(kind, _)| kinds.contains(*kind))
                .try_fold(0_u64, |sum, (_, count)| Some(sum.saturating_add(count?))),
            MatchFacet::Forgotten => self.tombstoned,
        };
        upper.map_or_else(PredicateMatches::unknown, PredicateMatches::at_most)
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn edges(&self) -> u64 {
        self.edges
    }

    pub fn claims(&self) -> u64 {
        self.claims
    }

    pub fn lexical(&self) -> LexicalState {
        self.lexical
    }

    pub fn applied_lsn(&self) -> u64 {
        self.applied_lsn
    }

    pub fn documents(&self) -> u64 {
        self.documents
    }

    pub fn totals(&self) -> PostingsTotals {
        self.totals
    }

    pub fn is_stale(&self) -> bool {
        self.stale
    }

    fn into_stale(self) -> Self {
        Self {
            stale: true,
            ..self
        }
    }

    /// Observed counts for an on-disk vector lane, with an optional cue estimate.
    pub fn space_stats(&self, estimate: Option<u64>) -> Result<SpaceStats, SpaceStatsError> {
        let mut counts = SpaceCounts::new(self.rows(), self.rows(), self.edges(), self.claims())?;
        if let Some(postings) = estimate {
            counts = counts.with_lexical_postings_estimate(postings);
        }
        SpaceStats::observed(
            counts,
            self.lexical(),
            VectorResidency::OnDisk,
            Lsn(self.applied_lsn()),
            0,
        )
    }
}

/// What the slot holds, for diagnostics and tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermSummaryState {
    Absent,
    Wanted,
    Building,
    Ready,
}

/// Identifies one build. Only the current ticket can install its summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildTicket {
    epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermSummaryInstall {
    Installed,
    Discarded,
    Stale,
}

enum TermSummarySlot {
    Absent,
    Wanted,
    Building { epoch: u64, serving: Option<Served> },
    Ready { served: Served, rebuild: bool },
}

impl TermSummarySlot {
    fn wants_build(&self) -> bool {
        matches!(self, Self::Wanted | Self::Ready { rebuild: true, .. })
    }

    fn served(&self) -> Option<&Served> {
        match self {
            Self::Ready { served, .. } => Some(served),
            Self::Building { serving, .. } => serving.as_ref(),
            Self::Absent | Self::Wanted => None,
        }
    }

    fn served_mut(&mut self) -> Option<&mut Served> {
        match self {
            Self::Ready { served, .. } => Some(served),
            Self::Building { serving, .. } => serving.as_mut(),
            Self::Absent | Self::Wanted => None,
        }
    }
}

struct Served {
    summary: Arc<TermSummary>,
    committed_files: u64,
}

struct SlotState {
    slot: TermSummarySlot,
    epoch: u64,
}

impl SlotState {
    fn advance_epoch(&mut self) -> u64 {
        self.epoch = self
            .epoch
            .checked_add(1)
            .expect("term summary epoch exhausted");
        self.epoch
    }

    fn holds(&self, ticket: BuildTicket) -> bool {
        matches!(self.slot, TermSummarySlot::Building { epoch, .. } if epoch == ticket.epoch)
    }
}

/// Planning statistics and the term summary of one resident generation.
pub struct SpacePlanning {
    counts: RwLock<PlanningCounts>,
    // Acquire the slot before the counts when both are held.
    slot: Mutex<SlotState>,
    budget_bytes: usize,
}

impl SpacePlanning {
    pub fn new(counts: PlanningCounts, budget_bytes: usize) -> Self {
        Self {
            counts: RwLock::new(counts),
            slot: Mutex::new(SlotState {
                slot: TermSummarySlot::Absent,
                epoch: 0,
            }),
            budget_bytes,
        }
    }

    pub fn counts(&self) -> PlanningCounts {
        *self.counts.read()
    }

    pub fn state(&self) -> TermSummaryState {
        match self.slot.lock().slot {
            TermSummarySlot::Absent => TermSummaryState::Absent,
            TermSummarySlot::Wanted => TermSummaryState::Wanted,
            TermSummarySlot::Building { .. } => TermSummaryState::Building,
            TermSummarySlot::Ready { .. } => TermSummaryState::Ready,
        }
    }

    pub fn wants_build(&self) -> bool {
        self.slot.lock().slot.wants_build()
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn serving(&self) -> Option<Arc<TermSummary>> {
        self.slot
            .lock()
            .slot
            .served()
            .map(|served| Arc::clone(&served.summary))
    }

    pub fn stats(
        &self,
        cue: &str,
        analyzer: &dyn LexicalAnalyzer,
    ) -> Result<SpaceStats, SpaceStatsError> {
        let counts = self.counts();
        let summary = {
            let mut state = self.slot.lock();
            if matches!(state.slot, TermSummarySlot::Absent) {
                state.slot = TermSummarySlot::Wanted;
            }
            state
                .slot
                .served()
                .filter(|_| counts.lexical() == LexicalState::Ready)
                .map(|served| Arc::clone(&served.summary))
        };
        let estimate = summary.map(|summary| {
            let mut terms = Vec::new();
            analyzer.terms(cue, &mut terms);
            terms.sort_unstable();
            terms.dedup();
            terms.iter().fold(0u64, |sum, term| {
                sum.saturating_add(summary.estimate(&summary.digest(term)))
            })
        });
        counts.space_stats(estimate)
    }

    pub fn credit_files(&self, summary: &Arc<TermSummary>, filed: u64) {
        let mut state = self.slot.lock();
        if let Some(served) = state
            .slot
            .served_mut()
            .filter(|served| Arc::ptr_eq(&served.summary, summary))
        {
            served.committed_files = served.committed_files.saturating_add(filed);
        }
    }

    pub fn publish<E: Display>(&self, refreshed: Result<PlanningCounts, E>) {
        let counts = match refreshed {
            Ok(counts) => counts,
            Err(error) => {
                {
                    let mut previous = self.counts.write();
                    *previous = previous.into_stale();
                }
                tracing::warn!(error = %error, "planning counts refresh failed");
                return;
            }
        };

        let mut state = self.slot.lock();
        *self.counts.write() = PlanningCounts {
            stale: false,
            ..counts
        };
        let gap = state.slot.served().and_then(|served| {
            served
                .summary
                .basis()
                .missed_postings(counts.totals(), served.committed_files)
        });
        if let Some(gap) = gap {
            if let TermSummarySlot::Building { serving, .. } = &mut state.slot {
                *serving = None;
            } else {
                state.advance_epoch();
                state.slot = TermSummarySlot::Wanted;
            }
            drop(state);
            warn_discarded(gap);
            return;
        }

        if let TermSummarySlot::Ready { served, rebuild } = &mut state.slot {
            let summary = &served.summary;
            if !*rebuild && summary.wants_rebuild(counts.documents()) {
                *rebuild = true;
                let drift = summary.drift(counts.documents());
                let documents = summary.basis().documents();
                drop(state);
                tracing::debug!(drift, documents, "term summary rebuild wanted");
            }
        }
    }

    pub fn pin(&self) -> Option<BuildTicket> {
        let mut state = self.slot.lock();
        if !state.slot.wants_build() {
            return None;
        }
        let epoch = state.advance_epoch();
        let previous = std::mem::replace(
            &mut state.slot,
            TermSummarySlot::Building {
                epoch,
                serving: None,
            },
        );
        if let TermSummarySlot::Ready { served, .. } = previous {
            state.slot = TermSummarySlot::Building {
                epoch,
                serving: Some(served),
            };
        }
        Some(BuildTicket { epoch })
    }

    pub fn install(
        &self,
        ticket: BuildTicket,
        summary: TermSummary,
        counts: PlanningCounts,
    ) -> TermSummaryInstall {
        let mut state = self.slot.lock();
        if !state.holds(ticket) {
            return TermSummaryInstall::Stale;
        }
        *self.counts.write() = counts;
        let basis = summary.basis();
        let slack = counts.totals().filed().saturating_sub(basis.filed());
        if let Some(gap) = basis.missed_postings(counts.totals(), slack) {
            state.advance_epoch();
            state.slot = TermSummarySlot::Wanted;
            drop(state);
            warn_discarded(gap);
            return TermSummaryInstall::Discarded;
        }
        state.slot = TermSummarySlot::Ready {
            served: Served {
                summary: Arc::new(summary.with_slack(slack)),
                committed_files: slack,
            },
            rebuild: false,
        };
        TermSummaryInstall::Installed
    }

    pub fn abandon(&self, ticket: BuildTicket) {
        let mut state = self.slot.lock();
        if !state.holds(ticket) {
            return;
        }
        if let TermSummarySlot::Building {
            serving: Some(served),
            ..
        } = std::mem::replace(&mut state.slot, TermSummarySlot::Absent)
        {
            state.slot = TermSummarySlot::Ready {
                served,
                rebuild: false,
            };
        }
        drop(state);
        tracing::debug!("term summary build abandoned");
    }

    pub fn discard(&self, reason: &'static str) {
        {
            let mut state = self.slot.lock();
            state.advance_epoch();
            state.slot = TermSummarySlot::Wanted;
        }
        tracing::debug!(reason, "term summary discarded");
    }
}

fn warn_discarded(gap: MissedPostings) {
    tracing::warn!(
        filed_gap = gap.filed_gap(),
        restored_gap = gap.restored_gap(),
        "term summary discarded"
    );
}
