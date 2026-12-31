//! Entity metadata: identity rows, per-subject mentions, the lifecycle,
//! merge audit, trigram fuzzy index, bounded duplicate detection and merge
//! proposals, type interning.

pub mod descriptions;
pub mod distinct;
pub mod duplicates;
pub mod erasure;
pub mod key_words;
pub mod keys;
pub mod lifecycle;
pub mod merge;
pub mod ops;
pub mod partial_names;
mod reindex;
pub mod review;
pub mod rotation;
pub mod stated_aliases;
pub mod subject_names;
pub mod trigram;
pub mod types;
pub mod vector_frames;
mod wtxn_rows;
pub use wtxn_rows::mention_records_identity;

#[cfg(all(test, not(miri)))]
mod write_order_tests;

pub use duplicates::{
    entity_fuzzy_candidates, merge_proposal_put, merge_proposal_remove, merge_proposals_of,
    merge_proposals_remove_entity, FuzzyBounds, FuzzyVerdict, MergeProposal, MergeProposalError,
    ProposalPut, ProposalRule, MAX_PROPOSALS_PER_ENTITY, SCORE_SCALE,
};
pub use trigram::{bounded_candidates, TrigramBounds, TrigramCandidates};
