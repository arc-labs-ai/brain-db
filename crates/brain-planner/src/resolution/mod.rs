//! Resolution — turning a declared cell plus a candidate set into a shaped
//! answer.
//!
//! Retrieval produces candidates. It does not produce an answer, and the
//! difference is the most consequential thing in the read path: a candidate set
//! is a retrieval artifact, while a shape is a truth assertion. `candidates ∩
//! cell` is not the state of `cell`, so a time window, an `exclude`, a budget,
//! a diversity penalty or a declining lane must never be able to answer "there
//! is no such fact".
//!
//! The two jobs are therefore split, and the split is structural:
//!
//! - [`cell`] reads the declared cell out of `statements_by_cell`, by lookup.
//!   The write-time ladder already decided which claim is current, so there is
//!   nothing to scan and no candidate to intersect with — and the cell index
//!   addresses `(subject, predicate)`, so the read never walks the subject's
//!   other predicates.
//! - [`logic`] resolves. It is handed candidate **ids** in fused-rank order —
//!   no scores, nothing to re-sort — and uses them for one thing: deciding
//!   which of the cell's citations the caller actually received.
//!
//! The shapes and the §13 record of why one was chosen live in [`shape`].

pub mod cell;
pub mod logic;
pub mod shape;

#[cfg(test)]
mod tests;

pub use cell::{read_cell, CellClaim, CellReadError, CellReading, DeclaredCell, CELL_ROW_CAP};
pub use logic::{narrow_evidence, resolve, Resolution, ScalarInput};
pub use shape::{
    Answer, DisplacingState, DropReason, EmptyReason, EvidenceGap, Refusal, RefusalCause, Shape,
    ShapeOutcome, ShapeReason, Want, PASSAGE_LIMIT, PASSAGE_LIMIT_MAX,
};
