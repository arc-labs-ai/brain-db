//! Admin handlers — internal-tooling surfaces with no wire opcode.
//! [`merge_review`] is the only module here, and nothing calls it; see
//! its own header.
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
