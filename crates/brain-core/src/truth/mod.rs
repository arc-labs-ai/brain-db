//! Truth maintenance: which claim in a `(subject, predicate)` cell is current.
//!
//! - [`claim`] — what a claim records about its own truth status.
//! - [`ladder`] — the ordered rungs that resolve two claims in one cell, and
//!   the pairwise run that resolves a whole cell at once. One ladder serves
//!   both: a write resolving its own claim against a row is the degenerate
//!   pair, and an entity merge, where every claim in the cell is already a
//!   row, is the general case.
//!
//! Entity resolution — turning a surface name into a canonical id — is a
//! different problem and lives in [`crate::resolution`].

pub mod claim;
pub mod ladder;

pub use claim::{
    ClaimModality, Currency, Polarity, SourceGroup, TrustTier, WriterChannel, WriterIdentity,
};
pub use ladder::{
    highest_tier, resolve, resolve_set, CellMember, Claim, ContestScope, NoHierarchy, Outcome,
    PredicateFacts, Refinement, Rung, SetVerdict, Side, Standing, Verdict,
};
