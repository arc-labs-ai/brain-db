use std::fmt::Display;
use std::sync::Arc;

use brain_core::{EntityId, MemoryKind, SessionId};
use brain_metadata::tables::lexical_postings::{LexicalTermKey, TermDigest, LEXICAL_KEY_ID_LEN};
use brain_metadata::{LexicalAnalyzer, MissedPostings, PostingsTotals, TermSummary};
use brain_storage::wal::Lsn;
use parking_lot::{Mutex, RwLock};

use crate::query::{
    LexicalState, PredicateMatches, SpaceCounts, SpaceStats, SpaceStatsError, VectorResidency,
};

mod facet_counts;
pub use facet_counts::{CurrentFacets, FacetSet, FacetTotals};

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
    /// Current memories filed under the speaker's exact normalized name.
    Speaker(SpeakerFacet),
    /// Current memories belonging to one session.
    Session(SessionId),
    /// Current memories ingested on one UTC day since the Unix epoch.
    Day(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeakerFacet {
    key_id: [u8; LEXICAL_KEY_ID_LEN],
    digest: TermDigest,
}

impl SpeakerFacet {
    pub fn new(key: &LexicalTermKey, normalized: &str) -> Self {
        Self {
            key_id: key.id(),
            digest: key.speaker_digest(normalized),
        }
    }

    pub const fn key_id(self) -> [u8; LEXICAL_KEY_ID_LEN] {
        self.key_id
    }

    pub const fn digest(self) -> TermDigest {
        self.digest
    }
}

/// How a facet bounds the complete vector predicate.
#[derive(Clone, Copy)]
pub enum FacetPredicate {
    Whole(MatchFacet),
    CurrentConjunct(MatchFacet),
    /// Kind and tombstone indexes also cover predicates outside Current.
    OtherState(MatchFacet),
}

impl FacetPredicate {
    pub const fn facet(self) -> MatchFacet {
        match self {
            Self::Whole(facet) | Self::CurrentConjunct(facet) | Self::OtherState(facet) => facet,
        }
    }

    fn qualify(self, count: PredicateMatches) -> PredicateMatches {
        match self {
            Self::Whole(_) => count,
            Self::CurrentConjunct(_) | Self::OtherState(_) => {
                count.and(PredicateMatches::unknown())
            }
        }
    }
}

impl From<MatchFacet> for FacetPredicate {
    fn from(facet: MatchFacet) -> Self {
        Self::Whole(facet)
    }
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
    current_kinds: [Option<u64>; MEMORY_KINDS.len()],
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
            current_kinds: [None; MEMORY_KINDS.len()],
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

    pub fn with_current_kinds(mut self, current: [Option<u64>; MEMORY_KINDS.len()]) -> Self {
        self.current_kinds = current;
        self
    }

    fn kinds_count(kinds: KindSet, counts: [Option<u64>; MEMORY_KINDS.len()]) -> Option<u64> {
        MEMORY_KINDS
            .into_iter()
            .zip(counts)
            .filter(|(kind, _)| kinds.contains(*kind))
            .try_fold(0_u64, |sum, (_, count)| Some(sum.saturating_add(count?)))
    }

    /// Estimate the number of rows admitted by a predicate bounded by this facet.
    pub fn predicate_matches(&self, facet: MatchFacet) -> PredicateMatches {
        if self.is_stale() {
            return PredicateMatches::unknown();
        }
        let upper = match facet {
            MatchFacet::Kinds(kinds) => {
                if let Some(current) = Self::kinds_count(kinds, self.current_kinds) {
                    return PredicateMatches::exactly(current);
                }
                Self::kinds_count(kinds, self.kind_counts)
            }
            MatchFacet::Forgotten => self.tombstoned,
            MatchFacet::Speaker(_) | MatchFacet::Session(_) | MatchFacet::Day(_) => None,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FacetBuildTicket(u64);

struct FacetPublication {
    served: Option<(u64, FacetSet)>,
    building: bool,
    epoch: u64,
}

impl FacetPublication {
    fn wants_build(&self) -> bool {
        !self.building
            && self
                .served
                .as_ref()
                .is_none_or(|(_, counts)| counts.wants_build())
    }
}

/// Planning statistics and the term summary of one resident generation.
pub struct SpacePlanning {
    counts: RwLock<PlanningCounts>,
    // Acquire the slot before the counts when both are held.
    slot: Mutex<SlotState>,
    budget_bytes: usize,
    facets: RwLock<FacetPublication>,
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
            facets: RwLock::new(FacetPublication {
                served: None,
                building: false,
                epoch: 0,
            }),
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

    pub fn term_budget_bytes(&self) -> usize {
        // Half the planning budget covers the serving term summary and its replacement.
        self.budget_bytes() / 2 / 2
    }

    pub fn facet_budget_bytes(&self) -> usize {
        // A facet build can coexist with one serving set.
        self.budget_bytes() / 2 / 2
    }

    pub fn predicate_matches(&self, predicate: FacetPredicate) -> PredicateMatches {
        let counts = self.counts.read();
        if counts.is_stale() {
            return PredicateMatches::unknown();
        }
        let facet = predicate.facet();
        let matches = match facet {
            MatchFacet::Kinds(kinds) if matches!(predicate, FacetPredicate::OtherState(_)) => {
                PlanningCounts::kinds_count(kinds, counts.kind_counts)
                    .map_or_else(PredicateMatches::unknown, PredicateMatches::at_most)
            }
            MatchFacet::Kinds(_) | MatchFacet::Forgotten => counts.predicate_matches(facet),
            _ if matches!(predicate, FacetPredicate::OtherState(_)) => PredicateMatches::unknown(),
            _ => self
                .facets
                .read()
                .served
                .as_ref()
                .map_or_else(PredicateMatches::unknown, |(_, facets)| {
                    facets.predicate_matches(facet)
                }),
        };
        predicate.qualify(matches)
    }

    pub fn speaker_facet(&self, normalized: &str) -> Option<MatchFacet> {
        self.facets
            .read()
            .served
            .as_ref()?
            .1
            .speaker_facet(normalized)
    }

    /// Upper bound on Current memories that cite this exact entity ID.
    pub fn entity_matches(&self, entity: EntityId) -> PredicateMatches {
        let counts = self.counts.read();
        if counts.is_stale() {
            return PredicateMatches::unknown();
        }
        self.facets
            .read()
            .served
            .as_ref()
            .map_or_else(PredicateMatches::unknown, |(_, facets)| {
                facets.entity_matches(entity)
            })
    }

    pub fn facets_wanted(&self) -> bool {
        self.facets.read().wants_build()
    }

    pub fn facet_position(&self) -> Option<u64> {
        self.facets
            .read()
            .served
            .as_ref()
            .map(|(position, _)| *position)
    }

    pub fn pin_facets(&self) -> Option<FacetBuildTicket> {
        let mut state = self.facets.write();
        if !state.wants_build() {
            return None;
        }
        state.epoch = state
            .epoch
            .checked_add(1)
            .expect("facet build epoch exhausted");
        state.building = true;
        Some(FacetBuildTicket(state.epoch))
    }

    pub fn install_facets(
        &self,
        ticket: FacetBuildTicket,
        position: u64,
        counts: FacetSet,
    ) -> bool {
        let mut state = self.facets.write();
        if !state.building || ticket.0 != state.epoch {
            return false;
        }
        state.building = false;
        if !counts.installable() {
            return false;
        }
        state.served = Some((position, counts));
        true
    }

    pub fn abandon_facets(&self, ticket: FacetBuildTicket) {
        let mut state = self.facets.write();
        if ticket.0 == state.epoch {
            state.building = false;
        }
    }

    pub fn discard_facets(&self) {
        let mut state = self.facets.write();
        state.served = None;
        state.building = false;
    }

    pub fn advance_facets(&self, position: u64, update: impl FnOnce(&mut FacetSet)) {
        if let Some((previous, counts)) = self.facets.write().served.as_mut() {
            update(counts);
            *previous = position;
        }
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
