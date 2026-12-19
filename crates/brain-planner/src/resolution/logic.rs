//! Resolution: a declared cell plus a candidate set in, a shape plus
//! `evidence_complete` out.
//!
//! The division this enforces is the whole point of the module. **Rank decides
//! which candidates are considered; the cell index decides which value is
//! returned.** Resolution therefore never sees a score and never sees a rank —
//! it is handed the candidate ids in fused-rank order and uses them for one
//! thing only: deciding which of the cell's citations the caller actually
//! received.
//!
//! What follows from that, stated once:
//!
//! - an empty candidate set with a declared cell answers whatever the index
//!   says, with `evidence_complete` false. "This is true and I could not show
//!   you why" is a different answer from "there is no such fact", and only the
//!   index can produce the second one;
//! - a filter, an `exclude`, the budget, the diversity penalty and a declining
//!   lane all change the EVIDENCE and none of them change the SHAPE;
//! - an omitted `want` resolves to `PASSAGES`. The engine never derives a
//!   shape from a cue.

use std::collections::HashSet;

use brain_core::{Currency, KindCardinality, Statement};
use brain_index::RankedItemId;

use super::cell::{CellClaim, CellReading};
use super::shape::{
    Answer, DisplacingState, DropReason, EmptyReason, EvidenceGap, Refusal, RefusalCause, Shape,
    ShapeOutcome, ShapeReason, Want, PASSAGE_LIMIT, PASSAGE_LIMIT_MAX,
};

/// An aggregate the caller asked for, already computed over the filter set.
///
/// `SCALAR` resolves over the filter set — scoped and filtered, before ranking —
/// and not over a declared cell, which is why the count arrives here rather
/// than being derived from candidates. Counting a ranked list would make the
/// candidate bound the count's upper bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalarInput {
    pub count: u64,
    /// The filter the count was taken over, stated with the number.
    pub filter: String,
}

/// Everything resolution is given.
#[derive(Debug, Clone)]
pub struct Resolution<'a> {
    /// The shape the caller declared. `None` resolves to `PASSAGES`.
    pub want: Option<Want>,
    /// The cell index's reading of the declared cell. `None` means the caller
    /// declared no cell.
    pub cell: Option<&'a CellReading>,
    /// Candidate ids in fused-rank order. Ids only: a score in this slot would
    /// be an invitation to re-sort, and the fused rank is immutable.
    pub candidates: &'a [RankedItemId],
    /// Ids the answer must not contain. A set subtraction applied after the
    /// fuse — never a semantic direction pushed into a lane.
    pub exclude: &'a [RankedItemId],
    /// The row ceiling the token and cost budget resolves to. `None` is
    /// unbounded. The token accounting itself lives in the budget stage; this
    /// is the number of rows it left.
    pub max_evidence: Option<usize>,
    /// What earlier stages already removed, with the stage that removed it, so
    /// a missing citation can be attributed instead of merely noticed.
    pub upstream_drops: &'a [(RankedItemId, DropReason)],
    /// The aggregate, when `want` is `SCALAR`.
    pub scalar: Option<ScalarInput>,
    pub now_unix_nanos: u64,
}

impl<'a> Resolution<'a> {
    /// A resolution over a declared cell with nothing else supplied.
    #[must_use]
    pub fn of_cell(want: Want, cell: &'a CellReading, now_unix_nanos: u64) -> Self {
        Self {
            want: Some(want),
            cell: Some(cell),
            candidates: &[],
            exclude: &[],
            max_evidence: None,
            upstream_drops: &[],
            scalar: None,
            now_unix_nanos,
        }
    }

    #[must_use]
    pub fn with_candidates(mut self, candidates: &'a [RankedItemId]) -> Self {
        self.candidates = candidates;
        self
    }

    #[must_use]
    pub fn with_exclude(mut self, exclude: &'a [RankedItemId]) -> Self {
        self.exclude = exclude;
        self
    }

    #[must_use]
    pub fn with_upstream_drops(mut self, drops: &'a [(RankedItemId, DropReason)]) -> Self {
        self.upstream_drops = drops;
        self
    }

    #[must_use]
    pub const fn with_budget(mut self, max_evidence: usize) -> Self {
        self.max_evidence = Some(max_evidence);
        self
    }
}

/// Resolve one read.
///
/// Returns the answer, or a refusal when the requested shape cannot be served
/// at all. A refusal carries no shape: delivering a different shape under the
/// name of the one asked for is the approximation this module exists to
/// prevent.
///
/// # Errors
/// [`Refusal`] when a claim shape was asked for with no cell declared, or when
/// `SCALAR` was asked for with no filter set to count over.
pub fn resolve(req: &Resolution<'_>) -> Result<Answer, Refusal> {
    // Selection, ledgered. This removes rows from the EVIDENCE and is run
    // before the cell is read purely so the ledger is complete; the cell read
    // below does not consult it.
    let (kept, ledger) = select(req);

    let declared_cell = req.cell.map(|c| c.cell);
    let cardinality = req.cell.and_then(|c| c.cardinality);

    // SCALAR runs over the filter set, not over a cell.
    if req.want == Some(Want::Scalar) {
        let Some(scalar) = req.scalar.clone() else {
            return Err(Refusal {
                asked: Want::Scalar,
                offered: Want::Set,
                because: RefusalCause::UnfilterableCue,
            });
        };
        return Ok(Answer {
            shape: Shape::Scalar {
                count: scalar.count,
                filter: scalar.filter,
            },
            reason: ShapeReason {
                declared_cell,
                cardinality,
                requested: Some(Want::Scalar),
                outcome: ShapeOutcome::Honoured,
            },
            // The count is taken over the complete filter set, so there is no
            // citation a candidate could be missing.
            evidence: Vec::new(),
            evidence_complete: true,
            gaps: Vec::new(),
        });
    }

    // An omitted `want` resolves to PASSAGES, and so does an explicit one.
    // Deriving a shape from the cell when the caller declared none would be the
    // engine deciding which question it was asked.
    if req.want.is_none() || req.want == Some(Want::Passages) {
        let outcome = if req.want.is_none() {
            ShapeOutcome::NotDeclared
        } else {
            ShapeOutcome::Honoured
        };
        let mut passages = kept;
        // The shape's own bound is not a drop. `evidence_complete` reports that
        // a row the answer would have shown was taken away by a filter, an
        // `exclude`, the budget, the diversity penalty or a declining lane;
        // `passage_limit` is what `PASSAGES` is, not something that happened to
        // it. Counting it would make the field false on every pool larger than
        // the limit — almost always — and a field that is almost always false
        // carries nothing.
        // `passage_limit` is what PASSAGES is when the caller named no bound.
        // An explicit `max_evidence` IS the caller's bound and `select` has
        // already applied it, ledgering the overflow as a budget drop; taking
        // the smaller of the two here would let an unmeasured default
        // silently overrule a number the caller chose, and that cut would
        // carry no ledger entry to say so. The ceiling still binds, because a
        // request past the pool's width asks for candidates no lane produced.
        let bound = req
            .max_evidence
            .map_or(PASSAGE_LIMIT, |m| m.min(PASSAGE_LIMIT_MAX));
        passages.truncate(bound);
        // For PASSAGES the candidate set IS the evidence, so any drop above
        // makes the evidence short. There is no cell citation to compare
        // against.
        let gaps: Vec<EvidenceGap> = ledger
            .iter()
            .map(|(item, reason)| EvidenceGap {
                item: *item,
                reason: Some(*reason),
            })
            .collect();
        return Ok(Answer {
            shape: Shape::Passages(passages.clone()),
            reason: ShapeReason {
                declared_cell,
                cardinality,
                requested: req.want,
                outcome,
            },
            evidence: passages,
            evidence_complete: gaps.is_empty(),
            gaps,
        });
    }

    // Every remaining shape is a claim about a cell, and there is no cell.
    let Some(reading) = req.cell else {
        return Err(Refusal {
            asked: req.want.unwrap_or(Want::Passages),
            offered: Want::Passages,
            because: RefusalCause::NoCellDeclared,
        });
    };

    let asked = req.want.unwrap_or(Want::Passages);
    let (shape, outcome) = shape_of(reading, asked, req.now_unix_nanos);
    let (evidence, evidence_complete, gaps) = evidence_for(&shape, reading, &kept, &ledger);

    Ok(Answer {
        shape,
        reason: ShapeReason {
            declared_cell,
            cardinality,
            requested: req.want,
            outcome,
        },
        evidence,
        evidence_complete,
        gaps,
    })
}

/// The shape, read from the cell index and the cardinality alone.
///
/// Not one branch here reads the candidate set, which is why no filter,
/// `exclude`, budget, diversity penalty or declining lane can reach the answer.
fn shape_of(reading: &CellReading, asked: Want, now: u64) -> (Shape, ShapeOutcome) {
    // A cell the index does not hold.
    if !reading.exists() {
        return finish(Shape::Empty(EmptyReason::NoSuchCell), asked);
    }

    // The contest index names claims, so no row in the cell is current.
    if !reading.contesting.is_empty() {
        let claims = reading
            .contesting
            .iter()
            .map(|c| c.statement.clone())
            .collect();
        return finish(Shape::Contested(claims), asked);
    }

    // A denied claim records a value the subject does not hold: it stays on
    // record beside the value that holds and is never a value of the cell.
    let current: Vec<Statement> = reading
        .current(now)
        .filter(|c| !c.statement.polarity.is_denied())
        .map(|c| c.statement.clone())
        .collect();

    match current.len() {
        0 => finish(Shape::Empty(empty_reason(reading)), asked),
        1 => {
            // Asked SET on a cell holding one value: a one-element SET, not an
            // error and not a refusal.
            if asked == Want::Set {
                return (
                    Shape::Set {
                        claims: current,
                        cursor: None,
                    },
                    ShapeOutcome::Honoured,
                );
            }
            finish(
                Shape::Singular(Box::new(current.into_iter().next().expect("len 1"))),
                asked,
            )
        }
        _ if reading.cardinality == Some(KindCardinality::Single) => {
            // Two current values on a single-valued predicate is the state the
            // write-time ladder exists to prevent. If the index shows it
            // anyway, the honest answer is the disagreeing claims — picking one
            // would be rank deciding truth.
            finish(Shape::Contested(current), asked)
        }
        _ => finish(
            Shape::Set {
                claims: current,
                cursor: None,
            },
            asked,
        ),
    }
}

/// Pair a shape read from the index with how the requested shape fared against
/// it. The shape is already decided when this runs: `asked` can label the
/// outcome and can never change the answer.
fn finish(shape: Shape, asked: Want) -> (Shape, ShapeOutcome) {
    let outcome = if shape.as_want() == Some(asked) {
        ShapeOutcome::Honoured
    } else {
        ShapeOutcome::Displaced(match &shape {
            Shape::Contested(_) => DisplacingState::Contested,
            Shape::Empty(reason) => DisplacingState::Empty(*reason),
            Shape::Singular(_) => DisplacingState::OneCurrentClaim,
            Shape::Set { .. } => DisplacingState::MultiValued,
            // Neither shape is produced from a cell reading.
            Shape::Scalar { .. } | Shape::Passages(_) => DisplacingState::OneCurrentClaim,
        })
    };
    (shape, outcome)
}

/// Which I7 state emptied a cell that exists.
///
/// A row whose stored state still reads `Current` while its pointers say
/// otherwise is folded to the state those pointers assert — a superseded row to
/// `Superseded`, a tombstoned row to `Retracted` — so the reported reason is
/// never "Current" for a claim a read declines. When every row is genuinely
/// `Current` and only the validity window excluded them, time is the reason and
/// no I7 state is named: time eligibility is not a stored state.
fn empty_reason(reading: &CellReading) -> EmptyReason {
    let mut folded: Option<Currency> = None;
    for claim in &reading.claims {
        let s = &claim.statement;
        let state = if s.currency != Currency::Current {
            s.currency
        } else if s.superseded_by.is_some() {
            Currency::Superseded
        } else if s.tombstoned {
            Currency::Retracted
        } else {
            // Believed, and excluded only by the validity window.
            continue;
        };
        folded = Some(match folded {
            Some(prev) => prev.precedence(state),
            None => state,
        });
    }
    match folded {
        Some(state) => EmptyReason::State(state),
        None => EmptyReason::NotInForce,
    }
}

/// Every row the shape's claims cite: each claim's statement, then the
/// memories it cites, once each, in claim order.
fn cited_by(shape: &Shape, reading: &CellReading) -> Vec<RankedItemId> {
    let reported: Vec<&CellClaim> = match shape {
        Shape::Singular(s) => claims_matching(reading, std::slice::from_ref(s.as_ref())),
        Shape::Set { claims, .. } | Shape::Contested(claims) => claims_matching(reading, claims),
        // Nothing is reported, so nothing is cited and nothing can be missing.
        Shape::Empty(_) | Shape::Scalar { .. } | Shape::Passages(_) => Vec::new(),
    };

    let mut cited: Vec<RankedItemId> = Vec::new();
    for claim in &reported {
        cited.push(RankedItemId::Statement(claim.statement.id));
        for m in &claim.cites {
            let id = RankedItemId::Memory(*m);
            if !cited.contains(&id) {
                cited.push(id);
            }
        }
    }

    cited
}

/// The evidence for a shape, and whether it is all of it.
///
/// `evidence_complete` is false exactly when a row the answer cites is not
/// among the candidates the caller received. The comparison runs after the
/// shape is fixed, so it can report a gap and cannot create one.
fn evidence_for(
    shape: &Shape,
    reading: &CellReading,
    kept: &[RankedItemId],
    ledger: &[(RankedItemId, DropReason)],
) -> (Vec<RankedItemId>, bool, Vec<EvidenceGap>) {
    let cited = cited_by(shape, reading);

    let present: HashSet<RankedItemId> = kept.iter().copied().collect();
    let evidence: Vec<RankedItemId> = kept
        .iter()
        .copied()
        .filter(|id| cited.contains(id))
        .collect();

    let gaps: Vec<EvidenceGap> = cited
        .into_iter()
        // A claim's own statement row is not something retrieval was asked to
        // return, so its absence is not an evidence gap; a memory the claim
        // cites is.
        .filter(|id| matches!(id, RankedItemId::Memory(_)))
        .filter(|id| !present.contains(id))
        .map(|item| EvidenceGap {
            item,
            reason: ledger
                .iter()
                .find(|(dropped, _)| *dropped == item)
                .map(|(_, r)| *r),
        })
        .collect();

    (evidence, gaps.is_empty(), gaps)
}

/// Restricts an answer's evidence, completeness and gaps to the claims its
/// shape now carries. A claim the shape no longer holds contributes neither
/// evidence nor a gap, so a page reports only what it returns.
pub fn narrow_evidence(answer: &mut Answer, reading: &CellReading) {
    let cited: HashSet<RankedItemId> = cited_by(&answer.shape, reading).into_iter().collect();
    answer.evidence.retain(|id| cited.contains(id));
    answer.gaps.retain(|gap| cited.contains(&gap.item));
    answer.evidence_complete = answer.gaps.is_empty();
}

fn claims_matching<'a>(reading: &'a CellReading, wanted: &[Statement]) -> Vec<&'a CellClaim> {
    let ids: HashSet<_> = wanted.iter().map(|s| s.id).collect();
    reading
        .claims
        .iter()
        .chain(reading.contesting.iter())
        .filter(|c| ids.contains(&c.statement.id))
        .collect()
}

/// Apply the selection subtractions the caller owns — `exclude`, then the
/// budget — and return what survived alongside the full drop ledger.
///
/// Both are subtractions over the candidate list. Neither is an input to the
/// value.
fn select(req: &Resolution<'_>) -> (Vec<RankedItemId>, Vec<(RankedItemId, DropReason)>) {
    let mut ledger: Vec<(RankedItemId, DropReason)> = req.upstream_drops.to_vec();
    let excluded: HashSet<RankedItemId> = req.exclude.iter().copied().collect();

    let mut kept: Vec<RankedItemId> = Vec::with_capacity(req.candidates.len());
    for id in req.candidates {
        if excluded.contains(id) {
            ledger.push((*id, DropReason::Exclude));
            continue;
        }
        kept.push(*id);
    }
    if let Some(max) = req.max_evidence {
        if kept.len() > max {
            for id in kept.drain(max..) {
                ledger.push((id, DropReason::Budget));
            }
        }
    }
    (kept, ledger)
}
