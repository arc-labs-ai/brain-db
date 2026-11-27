//! Admin handlers — operator surfaces for reconciliation.
//! [`merge_review`] serves the merge-review queue through the three
//! typed-graph admin opcodes for listing, approving, and rejecting proposals.
//!
//! A write it submits reaches the audit tables inside the writer's one
//! transaction, but not the WAL: `Phase::ApproveMerge` and
//! `Phase::RejectMerge` map to no WAL payload, so their durability
//! rides the redb commit.
//!
//! Backfill control has no wire surface: `ADMIN_BACKFILL` /
//! `ADMIN_BACKFILL_CANCEL` reject at dispatch (admin is HTTP-only),
//! and the resumable BackfillWorker is driven from the HTTP admin
//! listener (`/v1/backfill`), which reaches the per-shard worker
//! handle through the shard message loop.

pub mod merge_review;
