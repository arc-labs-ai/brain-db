use crate::query::VECTOR_CANDIDATES;

pub const LEXICAL_CANDIDATES: u64 = 65_536;
/// Maximum number of memories requested by one recall.
pub const MAX_RECALL_RESULTS: u32 = 1000;
pub const STATEMENT_CANDIDATES: u64 = 1000;
/// Maximum statement evidence lookups per recall. Exhaustion stops only the statement lane.
pub const STATEMENT_EVIDENCE_LOOKUPS: usize = 64;
/// Maximum decoded statement citations per recall. Exhaustion stops only the statement lane.
pub const STATEMENT_DECODED_CITATIONS: usize = 4_096;
/// Every candidate one recall's ranked lanes may hand fusion: the vector, lexical and statement
/// lanes' depths.
pub const CANDIDATES: u64 = VECTOR_CANDIDATES + LEXICAL_CANDIDATES + STATEMENT_CANDIDATES;
pub const TEXT_BYTES: u64 = 8 * 1024 * 1024;
pub const RETURNED_EDGES: u64 = 4096;

pub const GRAPH_SEEDS: usize = 3;
pub const GRAPH_DEPTH: usize = 1;
pub const GRAPH_FANOUT: usize = 200;
pub const GRAPH_EDGE_ENTRIES: usize = RETURNED_EDGES as usize;
/// Lane-fused memories the second hop starts from.
pub const HOP_SEEDS: usize = 3;
/// Bridge entities one hop seed is followed through.
pub const HOP_BRIDGES: usize = 2;
/// Memories one bridge may reach. A bridge more memories mention is a hub
/// that cannot single out a neighbour, and the hop skips it.
pub const HOP_FANOUT: usize = 8;
/// Index reads one second hop may spend: each seed's own read, and per
/// bridge its mention postings, its spelling lookup and one read per target.
pub const HOP_READS: usize = HOP_SEEDS * (1 + HOP_BRIDGES * (1 + HOP_FANOUT + 1));
/// Rows one declared cell may hold for claim recall; equal to the cell read cap.
pub const CLAIM_ROWS: usize = crate::resolution::CELL_ROW_CAP;
pub const TXN_OVERLAY_ENTRIES: usize = 4096;
/// Claims one hit's stale-evidence check reads. A hit evidencing more claims
/// is never flagged stale.
pub const STALE_EVIDENCE_CLAIMS: usize = 32;
/// Maximum number of `DerivedFrom` edges used to assess one summary's coverage.
pub const CONSOLIDATED_SOURCES: usize = 32;

/// Statement retrieval shares its lane across these evidence and document kinds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StatementBucket {
    Facts,
    OccurrencesAndRelationships,
    GeneratedQuestions,
}

impl StatementBucket {
    const fn index(self) -> usize {
        match self {
            Self::Facts => 0,
            Self::OccurrencesAndRelationships => 1,
            Self::GeneratedQuestions => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StatementWork {
    candidates: u64,
    evidence_lookups: u64,
    decoded_citations: u64,
}

impl StatementWork {
    #[must_use]
    pub const fn new(candidates: u64, evidence_lookups: u64, decoded_citations: u64) -> Self {
        Self {
            candidates,
            evidence_lookups,
            decoded_citations,
        }
    }

    #[must_use]
    pub const fn candidates(self) -> u64 {
        self.candidates
    }

    #[must_use]
    pub const fn evidence_lookups(self) -> u64 {
        self.evidence_lookups
    }

    #[must_use]
    pub const fn decoded_citations(self) -> u64 {
        self.decoded_citations
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StatementKindBudgets {
    total: StatementWork,
    buckets: [StatementWork; 3],
}

impl StatementKindBudgets {
    #[must_use]
    pub fn new(admitted_candidates: u64) -> Self {
        let candidates = admitted_candidates.min(STATEMENT_CANDIDATES);
        let (lookups, citations) = if candidates == 0 {
            (0, 0)
        } else {
            (
                STATEMENT_EVIDENCE_LOOKUPS as u64,
                STATEMENT_DECODED_CITATIONS as u64,
            )
        };
        // Facts take half and the rounding remainder, so an allowance too
        // small to split still searches facts.
        let documents = StatementWork::new(candidates / 4, lookups / 4, citations / 4);
        let questions = documents;
        let facts = StatementWork::new(
            candidates - documents.candidates - questions.candidates,
            lookups - documents.evidence_lookups - questions.evidence_lookups,
            citations - documents.decoded_citations - questions.decoded_citations,
        );
        Self {
            total: StatementWork::new(candidates, lookups, citations),
            buckets: [facts, documents, questions],
        }
    }

    #[must_use]
    pub const fn total(self) -> StatementWork {
        self.total
    }

    #[must_use]
    pub const fn allowance(self, kind: StatementBucket) -> StatementWork {
        self.buckets[kind.index()]
    }

    /// Each demand includes work already spent by that bucket. Only allowance
    /// beyond a bucket's demand can move, in facts, documents, questions order.
    #[must_use]
    pub fn redistribute(
        self,
        facts: StatementWork,
        documents: StatementWork,
        questions: StatementWork,
    ) -> Self {
        let demand = [facts, documents, questions];
        let candidates = redistribute(
            self.buckets.map(StatementWork::candidates),
            demand.map(StatementWork::candidates),
            self.total.candidates,
        );
        let lookups = redistribute(
            self.buckets.map(StatementWork::evidence_lookups),
            demand.map(StatementWork::evidence_lookups),
            self.total.evidence_lookups,
        );
        let citations = redistribute(
            self.buckets.map(StatementWork::decoded_citations),
            demand.map(StatementWork::decoded_citations),
            self.total.decoded_citations,
        );
        Self {
            total: self.total,
            buckets: std::array::from_fn(|i| {
                StatementWork::new(candidates[i], lookups[i], citations[i])
            }),
        }
    }
}

fn redistribute(initial: [u64; 3], demand: [u64; 3], total: u64) -> [u64; 3] {
    let mut allowed = std::array::from_fn(|i| initial[i].min(demand[i]));
    let mut spare = total - allowed.iter().sum::<u64>();
    for (allowed, demand) in allowed.iter_mut().zip(demand) {
        let grant = (demand - *allowed).min(spare);
        *allowed += grant;
        spare -= grant;
    }
    allowed
}

/// Posting probes one structured recall's reverse lane may spend; it materializes a quarter
/// as many candidates, and those come out of the lexical lane's fusion depth.
pub const REVERSE_PROBES: u64 = 4096;

/// Independent reserve for posting probes and candidate materialization.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReverseWorkBudget {
    probes: u64,
    candidates: u64,
}

impl ReverseWorkBudget {
    #[must_use]
    pub const fn reserve() -> Self {
        Self {
            probes: REVERSE_PROBES,
            candidates: REVERSE_PROBES / 4,
        }
    }

    #[must_use]
    pub const fn probes(self) -> u64 {
        self.probes
    }

    #[must_use]
    pub const fn candidates(self) -> u64 {
        self.candidates
    }

    /// Charge before a probe, including probes that return denied or duplicate rows.
    #[must_use]
    pub fn charge_probe(&mut self) -> bool {
        charge(&mut self.probes)
    }

    /// Charge before materializing a candidate from the postings.
    #[must_use]
    pub fn charge_candidate(&mut self) -> bool {
        charge(&mut self.candidates)
    }
}

fn charge(remaining: &mut u64) -> bool {
    let Some(next) = remaining.checked_sub(1) else {
        return false;
    };
    *remaining = next;
    true
}
