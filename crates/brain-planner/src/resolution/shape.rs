//! The six shapes an answer can take, what each one carries, and the record of
//! why that shape was the one returned.
//!
//! A shape is a truth assertion. It is read from the cell index and from the
//! predicate's cardinality, and from nothing else. The candidate set supplies
//! evidence; it never moves the shape.

use brain_core::{Currency, KindCardinality, Statement};
use brain_index::RankedItemId;

use super::cell::DeclaredCell;

/// `passage_limit`, in rows: the bound `PASSAGES` carries WHEN THE CALLER NAMED
/// NONE — the only shape that carries a default bound, and the only count a
/// caller ever sees.
///
/// Too small and a caller that genuinely wants to read the corpus cannot;
/// too large and the response is a top-K list again, which is the thing the
/// shaped answer replaces. The value is a placeholder: the quantity it names is
/// "the point beyond which one more memory tells the caller nothing new", and
/// that has not been measured on this corpus. Being a DEFAULT is what makes an
/// unmeasured value safe to hold: it answers the caller that expressed no
/// preference, and an explicit `max_evidence` replaces it rather than being
/// narrowed by it.
pub const PASSAGE_LIMIT: usize = 10;

/// The ceiling on a `PASSAGES` answer, whatever the caller asked for.
///
/// 200 because that is the pool's own width: `MAX_TOP_N` caps every retriever
/// lane at 200, so a request past it asks for candidates no lane produced.
/// Distinct from `MAX_RECALL_RESULTS`, which guards the request buffer and says
/// nothing about the corpus.
pub const PASSAGE_LIMIT_MAX: usize = 200;

/// The shape a caller declares it expects.
///
/// `EMPTY` is absent deliberately: a caller cannot ask for nothing. Emptiness is
/// a reading of the cell index, never a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Want {
    /// One claim, with its evidence.
    Singular,
    /// Every current claim in the cell.
    Set,
    /// The contesting claims.
    Contested,
    /// A number, with the filter it was counted over.
    Scalar,
    /// Bounded memories. The honest home for "what do you know about X", and
    /// what an omitted `want` resolves to.
    Passages,
}

/// The shape an answer came back as, carrying what that shape reports.
///
/// Every variant that asserts something carries the claims that assert it, and
/// `Empty` cannot be constructed without the reason the cell is empty — so a
/// retrieval shortfall has no way to spell itself as "no such fact".
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    /// The cell's one current claim. Boxed: a shape is passed around by value
    /// and `Empty` must not cost what a statement costs.
    Singular(Box<Statement>),
    /// Every current claim in a multi-valued cell. Complete, not sampled:
    /// `cursor` pages it rather than a cutoff cutting it.
    Set {
        claims: Vec<Statement>,
        cursor: Option<Vec<u8>>,
    },
    /// No claim in the cell is current and the claims disagree. The contesting
    /// claims are returned instead of a value, because picking one would be the
    /// fuse deciding truth.
    Contested(Vec<Statement>),
    /// An aggregate over the filter set, with that filter stated.
    Scalar { count: u64, filter: String },
    /// The cell index holds no current claim, with the state that emptied it.
    Empty(EmptyReason),
    /// Bounded memories, in fused-rank order.
    Passages(Vec<RankedItemId>),
}

impl Shape {
    /// The `Want` this shape satisfies, or `None` for `Empty` — which no caller
    /// can ask for.
    #[must_use]
    pub const fn as_want(&self) -> Option<Want> {
        Some(match self {
            Self::Singular(_) => Want::Singular,
            Self::Set { .. } => Want::Set,
            Self::Contested(_) => Want::Contested,
            Self::Scalar { .. } => Want::Scalar,
            Self::Passages(_) => Want::Passages,
            Self::Empty(_) => return None,
        })
    }

    #[must_use]
    pub const fn is_empty_shape(&self) -> bool {
        matches!(self, Self::Empty(_))
    }
}

/// Why a cell reports nothing.
///
/// A cell that does not exist is a different answer from a cell whose claims
/// are all displaced, and both are different from a cell whose claim is
/// believed but not in force at the read instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmptyReason {
    /// The index holds no row for this `(subject, predicate)`. Nothing was ever
    /// claimed here.
    NoSuchCell,
    /// The cell exists and this is the stored state that emptied it.
    State(Currency),
    /// Every claim in the cell is stored `Current` and none is in force at the
    /// read instant — a lapsed lease or a plan whose time has not arrived.
    /// Time eligibility is not a stored state, so it cannot be named as one.
    NotInForce,
}

/// Which stage removed a row the answer would otherwise have cited.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropReason {
    /// A post-fusion filter step.
    Filter,
    /// The caller's `exclude` set subtraction.
    Exclude,
    /// The token or cost ceiling.
    Budget,
    /// The diversity penalty in assembly.
    Diversity,
    /// A lane that declined, timed out or failed, so the row never entered the
    /// candidate set at all.
    LaneDeclined,
}

/// One row the answer cites that the caller did not receive.
///
/// `reason` is `None` when no stage recorded the removal — the lanes simply
/// never surfaced that row, which the per-stage counts say and the ledger
/// cannot attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvidenceGap {
    pub item: RankedItemId,
    pub reason: Option<DropReason>,
}

/// The truth state that displaced a requested shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplacingState {
    /// The cell index says the value is contested, so no single value exists.
    Contested,
    /// The cell holds no reportable claim.
    Empty(EmptyReason),
    /// The cell holds exactly one current claim, so there is nothing to
    /// enumerate or to dispute.
    OneCurrentClaim,
    /// The predicate holds several current claims, so one value cannot be
    /// returned without choosing.
    MultiValued,
}

/// How the requested shape fared against the truth state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeOutcome {
    /// No `want` was declared. The plan says the shape was not declared, rather
    /// than that nothing matched.
    NotDeclared,
    /// The requested shape is the delivered shape.
    Honoured,
    /// The truth state produced a different shape, and names itself.
    Displaced(DisplacingState),
}

/// Why a requested shape could not be served, and what is offered instead.
///
/// A refusal is not an answer: it carries no shape, because delivering a
/// different shape under the name of the one asked for is the approximation the
/// read path forbids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Refusal {
    pub asked: Want,
    pub offered: Want,
    pub because: RefusalCause,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalCause {
    /// A claim shape was asked for with no cell declared. The engine never
    /// derives the cell from the cue, so there is nothing to resolve.
    NoCellDeclared,
    /// `SCALAR` was asked for on a cue that carries no filter set to count
    /// over.
    UnfilterableCue,
}

/// The §13 record of how the shape was chosen: the cell the caller declared,
/// that predicate's cardinality, the requested shape, and what the truth state
/// did with it.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeReason {
    /// The cell the CALLER declared. `None` means none was declared — not that
    /// nothing matched.
    pub declared_cell: Option<DeclaredCell>,
    /// The cardinality that set the arity. `None` when no cell was declared, or
    /// when the cell holds no row to take a kind from.
    pub cardinality: Option<KindCardinality>,
    pub requested: Option<Want>,
    pub outcome: ShapeOutcome,
}

/// One resolved answer: the shape, why it is that shape, and the evidence —
/// with an explicit statement of whether the evidence is all of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    pub shape: Shape,
    pub reason: ShapeReason,
    /// The candidates that evidence the answer, in fused-rank order.
    pub evidence: Vec<RankedItemId>,
    /// `false` when a filter, `exclude`, the budget, the diversity penalty or a
    /// declining lane removed a row the answer cites. The shape never moves
    /// because of it.
    pub evidence_complete: bool,
    /// What is missing, and which stage took it.
    pub gaps: Vec<EvidenceGap>,
}
