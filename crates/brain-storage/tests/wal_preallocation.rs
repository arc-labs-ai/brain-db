//! A WAL segment rolls over at one size and reserves another.
//!
//! The rollover threshold decides when the next append opens a new segment,
//! and retention is counted in those thresholds. The reservation is only the
//! opening range a new segment claims on disk, so a shard holding a few
//! megabytes of records occupies a few megabytes. These tests hold the two
//! apart: a reservation that drifts back up to the threshold charges every
//! store for records it has not written, and a retention bound that follows
//! the reservation instead of the threshold shortens the replay window
//! without anything saying so.

// Every assertion here pins a shipped constant, so a change to the
// reservation or the rollover threshold fails this file rather than
// passing unnoticed.
#![allow(clippy::assertions_on_constants)]

use brain_storage::wal::{WAL_MAX_TOTAL_BYTES, WAL_SEGMENT_HEADER_LEN};
use brain_storage::{WAL_SEGMENT_PREALLOCATE_BYTES, WAL_SEGMENT_SIZE_BYTES};

/// Fewest times the reservation must divide into the rollover threshold.
/// Below this the two have converged and a new segment is charging for the
/// whole threshold again.
const MIN_SAVING_RATIO: usize = 16;

/// What a new segment claims on disk is a fraction of what fills it.
#[test]
fn the_reservation_is_far_below_the_rollover_threshold() {
    assert!(
        WAL_SEGMENT_PREALLOCATE_BYTES < WAL_SEGMENT_SIZE_BYTES,
        "a new segment must not reserve the whole rollover threshold",
    );
    assert!(
        WAL_SEGMENT_SIZE_BYTES / WAL_SEGMENT_PREALLOCATE_BYTES >= MIN_SAVING_RATIO,
        "the reservation must stay at least {MIN_SAVING_RATIO}x below the threshold: \
         reserve {WAL_SEGMENT_PREALLOCATE_BYTES}, roll at {WAL_SEGMENT_SIZE_BYTES}",
    );
}

/// The two sizes in force, so changing either is a decision and not a drift.
#[test]
fn the_shipped_sizes_are_256_mib_and_4_mib() {
    assert_eq!(WAL_SEGMENT_SIZE_BYTES, 256 * 1024 * 1024);
    assert_eq!(WAL_SEGMENT_PREALLOCATE_BYTES, 4 * 1024 * 1024);
}

/// A fresh segment's own header fits inside what that segment reserved, so
/// the first bytes a segment ever writes land inside the reservation rather
/// than extending the file past it.
#[test]
fn the_reservation_covers_a_segments_header() {
    assert!(
        WAL_SEGMENT_PREALLOCATE_BYTES > WAL_SEGMENT_HEADER_LEN,
        "a reservation that does not cover the 4 KB header reserves nothing usable",
    );
    assert_eq!(
        WAL_SEGMENT_PREALLOCATE_BYTES % WAL_SEGMENT_HEADER_LEN,
        0,
        "the reservation is a whole number of header-sized blocks",
    );
    assert_eq!(
        WAL_SEGMENT_PREALLOCATE_BYTES / WAL_SEGMENT_HEADER_LEN,
        1024,
        "the reservation holds the header and 1023 further blocks of records",
    );
}

/// Retention is counted in rollover thresholds. A shard retains four
/// segments' worth of log and replays at most that much on restart; what a
/// segment reserved up front has no part in that bound.
#[test]
fn retention_is_derived_from_the_rollover_threshold_not_the_reservation() {
    assert_eq!(
        WAL_MAX_TOTAL_BYTES,
        4 * WAL_SEGMENT_SIZE_BYTES,
        "the retained log is four rollover thresholds",
    );
    assert_ne!(
        WAL_MAX_TOTAL_BYTES,
        4 * WAL_SEGMENT_PREALLOCATE_BYTES,
        "retention must not follow the pre-allocation size",
    );
    assert_eq!(
        WAL_MAX_TOTAL_BYTES % WAL_SEGMENT_SIZE_BYTES,
        0,
        "the retained log is a whole number of segments",
    );
    assert!(
        WAL_MAX_TOTAL_BYTES > WAL_SEGMENT_SIZE_BYTES,
        "a shard must retain more than the segment it is currently filling",
    );
}

/// The reservation does not shorten the log a shard may hold: retention is
/// reached by rolling segments over, and every one of those segments grows
/// past its reservation on the way.
#[test]
fn the_reservation_does_not_bound_the_retained_log() {
    assert!(
        WAL_MAX_TOTAL_BYTES > WAL_SEGMENT_PREALLOCATE_BYTES,
        "the retained log must outlast one segment's reservation",
    );
    let segments_retained = WAL_MAX_TOTAL_BYTES / WAL_SEGMENT_SIZE_BYTES;
    assert_eq!(segments_retained, 4);
    assert!(
        segments_retained * WAL_SEGMENT_PREALLOCATE_BYTES < WAL_MAX_TOTAL_BYTES,
        "every retained segment reserves less than its share of the bound",
    );
}
