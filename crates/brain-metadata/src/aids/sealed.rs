//! Frame layout and erasure policy for sealed retrieval aids.
//!
//! Callers supply rows from one space and one pool, seal each planned frame
//! under its owner's subject key, and retain the full owner and pool for hit
//! resolution. Owners without a subject use the space payload key. Statement
//! question projection tags remain in the owning table; a question's ordinal
//! slot here is distinct from the statement slot that its answer projects.

use brain_storage::frames::FRAME_MAX_ROWS;

/// Which question pool a vector belongs to.
///
/// The pools are ranked separately and must never share a frame: a statement
/// bridge hit resolves to a statement, and a HyPE hit resolves to a memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AidPool {
    HypeQuestion,
    StatementQuestion,
}

/// One aid vector's identity inside its pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AidRow {
    /// The memory or statement the question was generated for.
    pub owner: [u8; 16],
    /// The question's ordinal within its owner's set. Trimming removes the
    /// highest slots and leaves the lowest.
    pub slot: u8,
}

/// A frame-local handle to one aid vector. This is not an identity: the owner
/// is truncated to its low 56 bits, so owners sharing that suffix share a
/// handle. Callers resolve handles through the owning table and the frame's
/// full owner, never by widening these bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AidHandle {
    /// The owner's final seven bytes in the owning table's key order.
    pub owner_suffix: [u8; 7],
    /// The question's ordinal within the frame owner's set.
    pub slot: u8,
}

impl AidHandle {
    /// Whether a known owner has this handle's suffix.
    ///
    /// A mismatch excludes the owner. A match does not establish identity:
    /// the caller must obtain the full owner from the frame's owning table
    /// resolution context.
    #[must_use]
    pub fn matches(&self, owner: [u8; 16]) -> bool {
        self.owner_suffix.as_slice() == &owner[9..]
    }
}

/// Owner-separated frames carrying the pool used to resolve their hits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AidFramePlan {
    /// The owning table for every frame's memory or statement hits.
    pub pool: AidPool,
    /// Nonempty frames, each containing one owner's question rows.
    pub frames: Vec<Vec<AidRow>>,
}

/// Pack an owner's low 56 bits and its question slot into a frame-local handle.
///
/// Owner bytes follow the owning table's big-endian key order. The owner's
/// final seven bytes occupy the high 56 bits of the handle, and the slot
/// occupies its low byte. The pool belongs to the frame, not the handle.
/// A full 128-bit owner plus its slot requires 136 bits, exceeding even a
/// 128-bit frame row id.
///
/// This is not an identity: owners with the same low 56 bits share handles.
/// A caller resolves a hit through the owning table using the frame's full
/// owner and pool, never by unpacking the handle as an identity. Frames from
/// different owners must retain separate resolution contexts.
#[must_use]
pub fn pack_row_id(row: AidRow) -> u64 {
    let mut packed = [0_u8; 8];
    packed[..7].copy_from_slice(&row.owner[9..]);
    packed[7] = row.slot;
    u64::from_be_bytes(packed)
}

/// Read a frame-local handle's owner suffix and question slot.
///
/// The handle carries no full owner. Check its suffix against the known
/// frame owner with [`AidHandle::matches`] and resolve through the owning
/// table using that full owner and the frame's pool.
#[must_use]
pub fn unpack_row_id(raw: u64) -> AidHandle {
    let packed = raw.to_be_bytes();
    let mut owner_suffix = [0_u8; 7];
    owner_suffix.copy_from_slice(&packed[..7]);
    AidHandle {
        owner_suffix,
        slot: packed[7],
    }
}

/// Plan owner-ordered frames for one space's question pool.
///
/// Every input occurrence is retained, including duplicates. Each nonempty
/// frame contains a single owner and at most [`FRAME_MAX_ROWS`] rows, ordered
/// by `(owner, slot)`. An owner's run continues into another frame when full.
/// Different owners never share a frame or its subject key.
///
/// `pool` labels the returned [`AidFramePlan`]. Callers must supply rows from
/// that pool alone and resolve hits using the plan's pool and each frame's
/// full owner. An empty pool produces a labeled plan with no frames.
#[must_use]
pub fn plan_frames(rows: &[AidRow], pool: AidPool) -> AidFramePlan {
    let mut ordered = rows.to_vec();
    ordered.sort_unstable_by_key(|row| (row.owner, row.slot));
    let mut remaining = ordered.into_iter().peekable();
    let mut frames = Vec::new();

    while let Some(first) = remaining.next() {
        let mut frame = vec![first];
        while frame.len() < FRAME_MAX_ROWS {
            let Some(row) = remaining.next_if(|row| row.owner == first.owner) else {
                break;
            };
            frame.push(row);
        }
        frames.push(frame);
    }

    AidFramePlan { pool, frames }
}

/// How sealed aids become unreadable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AidErasure {
    /// The owning subject's data key seals these aids. Destroying it makes
    /// them unreadable without a per-subject drop counted as `aids_dropped`.
    ByKeyDestruction,
    /// An owner naming no subject uses the space payload key. These aids die
    /// with the space; subject removal supplies cover, not subject erasure.
    WithTheSpace,
}

/// Select the erasure policy from the owner's subject association.
#[must_use]
pub fn erasure_for(owner_has_subject: bool) -> AidErasure {
    if owner_has_subject {
        AidErasure::ByKeyDestruction
    } else {
        AidErasure::WithTheSpace
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn owner(suffix: u8) -> [u8; 16] {
        let mut owner = [0_u8; 16];
        owner[15] = suffix;
        owner
    }

    #[test]
    fn owner_suffix_and_extreme_slots_round_trip() {
        let maximum_owner = [u8::MAX; 16];
        for owner in [owner(0), owner(19), [0xa5; 16], maximum_owner] {
            for slot in [0, u8::MAX] {
                let row = AidRow { owner, slot };
                let handle: AidHandle = unpack_row_id(pack_row_id(row));
                assert_eq!(handle.owner_suffix.as_slice(), &owner[9..]);
                assert_eq!(handle.slot, slot);
                assert!(handle.matches(owner));
            }
        }
        assert_eq!(
            pack_row_id(AidRow {
                owner: maximum_owner,
                slot: u8::MAX,
            }),
            u64::MAX,
        );
    }

    #[test]
    fn packing_uses_big_endian_owner_suffix_and_low_slot_byte() {
        let mut owner = [0_u8; 16];
        owner[9..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7]);
        let row = AidRow { owner, slot: 0xa5 };
        assert_eq!(pack_row_id(row), 0x0102_0304_0506_07a5);
        assert_eq!(
            unpack_row_id(0x0102_0304_0506_07a5),
            AidHandle {
                owner_suffix: [1, 2, 3, 4, 5, 6, 7],
                slot: 0xa5
            },
        );
    }

    #[test]
    fn a_different_suffix_excludes_a_candidate_owner() {
        let handle = unpack_row_id(pack_row_id(AidRow {
            owner: owner(1),
            slot: 7,
        }));
        assert!(handle.matches(owner(1)));
        assert!(!handle.matches(owner(2)));
    }

    #[test]
    fn slots_and_distinct_owner_suffixes_have_distinct_handles() {
        let first = AidRow {
            owner: owner(1),
            slot: 0,
        };
        let another_slot = AidRow {
            slot: u8::MAX,
            ..first
        };
        let another_owner = AidRow {
            owner: owner(2),
            ..first
        };
        assert_ne!(pack_row_id(first), pack_row_id(another_slot));
        assert_ne!(pack_row_id(first), pack_row_id(another_owner));
        let all_slots: BTreeSet<_> = (0..=u8::MAX)
            .map(|slot| pack_row_id(AidRow { slot, ..first }))
            .collect();
        assert_eq!(all_slots.len(), 256);
    }

    #[test]
    fn owners_sharing_a_suffix_keep_separate_frame_resolution_contexts() {
        let first = AidRow {
            owner: owner(7),
            slot: 3,
        };
        let mut second = first;
        second.owner[0] = 1;
        assert_ne!(first.owner, second.owner);
        assert_eq!(pack_row_id(first), pack_row_id(second));
        let handle: AidHandle = unpack_row_id(pack_row_id(second));
        assert_eq!(handle, unpack_row_id(pack_row_id(first)));
        assert_eq!(
            handle,
            AidHandle {
                owner_suffix: [0, 0, 0, 0, 0, 0, 7],
                slot: 3
            }
        );
        assert!(handle.matches(first.owner));
        assert!(handle.matches(second.owner));
        for pool in [AidPool::HypeQuestion, AidPool::StatementQuestion] {
            assert_eq!(
                plan_frames(&[second, first], pool),
                AidFramePlan {
                    pool,
                    frames: vec![vec![first], vec![second]]
                },
                "a shared suffix must never resolve a hit against another owner",
            );
        }
    }

    #[test]
    fn frames_preserve_every_row_once_and_order_each_owner_run() {
        let mut rows = Vec::new();
        for suffix in [3, 1, 2] {
            for slot in (0..=u8::MAX).rev() {
                if suffix != 3 || slot < 17 {
                    rows.push(AidRow {
                        owner: owner(suffix),
                        slot,
                    });
                }
            }
        }
        let input: BTreeSet<_> = rows.iter().map(|row| (row.owner, row.slot)).collect();
        for pool in [AidPool::HypeQuestion, AidPool::StatementQuestion] {
            let plan = plan_frames(&rows, pool);
            assert_eq!(plan.pool, pool);
            let frames = plan.frames;
            assert_eq!(
                frames.iter().map(Vec::len).collect::<Vec<_>>(),
                vec![256, 256, 17],
            );
            let output: Vec<_> = frames.iter().flatten().copied().collect();
            let planned: BTreeSet<_> = output.iter().map(|row| (row.owner, row.slot)).collect();
            assert_eq!(planned, input);
            assert_eq!(output.len(), rows.len());
            assert_eq!(planned.len(), output.len());
            for frame in &frames {
                assert!(!frame.is_empty());
                assert!(frame.len() <= FRAME_MAX_ROWS);
                assert!(frame.iter().all(|row| row.owner == frame[0].owner));
                assert!(frame.windows(2).all(|pair| {
                    (pair[0].owner, pair[0].slot) <= (pair[1].owner, pair[1].slot)
                }));
            }
            let mut ordered = rows.clone();
            ordered.sort_unstable_by_key(|row| (row.owner, row.slot));
            assert_eq!(output, ordered);
        }
    }

    #[test]
    fn repeated_rows_are_retained_and_an_owner_run_splits_at_capacity() {
        let row = AidRow {
            owner: owner(5),
            slot: 11,
        };
        let rows = vec![row; FRAME_MAX_ROWS.saturating_add(1)];
        for pool in [AidPool::HypeQuestion, AidPool::StatementQuestion] {
            let plan = plan_frames(&rows, pool);
            assert_eq!(plan.pool, pool);
            assert_eq!(plan.frames, vec![vec![row; FRAME_MAX_ROWS], vec![row]]);
            assert_eq!(plan.frames.into_iter().flatten().collect::<Vec<_>>(), rows);
        }
    }

    #[test]
    fn empty_pools_plan_no_frames() {
        for pool in [AidPool::HypeQuestion, AidPool::StatementQuestion] {
            assert_eq!(
                plan_frames(&[], pool),
                AidFramePlan {
                    pool,
                    frames: vec![]
                }
            );
        }
    }

    #[test]
    fn identical_rows_in_different_pools_keep_distinct_resolution_plans() {
        let rows = [AidRow {
            owner: owner(7),
            slot: 3,
        }];
        let hype = plan_frames(&rows, AidPool::HypeQuestion);
        let statements = plan_frames(&rows, AidPool::StatementQuestion);
        assert_eq!(hype.pool, AidPool::HypeQuestion);
        assert_eq!(statements.pool, AidPool::StatementQuestion);
        assert_eq!(hype.frames, vec![rows.to_vec()]);
        assert_eq!(statements.frames, vec![rows.to_vec()]);
        assert_ne!(hype, statements);
    }

    #[test]
    fn subject_key_destruction_erases_but_space_key_retention_only_covers() {
        assert_eq!(erasure_for(true), AidErasure::ByKeyDestruction);
        assert_eq!(
            erasure_for(false),
            AidErasure::WithTheSpace,
            "an owner without a subject keeps a readable space-key aid until space destruction; this is cover, not subject erasure",
        );
    }
}
