//! Admin handlers — operator surfaces for reconciliation.
//! [`merge_review`] serves the merge-review queue through the three
//! typed-graph admin opcodes for listing, approving, and rejecting proposals.
//!
//! A write it submits reaches the audit tables inside the writer's one
//! transaction, but not the WAL: `Phase::ApproveMerge` and
//! `Phase::RejectMerge` map to no WAL payload, so their durability
//! rides the redb commit.
//!
//! The HTTP admin listener serves resumable backfill control at `/v1/backfill`
//! through the per-shard worker handles.

pub mod merge_review;
