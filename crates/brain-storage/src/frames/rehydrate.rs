//! Eviction of cold spaces' derived indexes and provider-free rebuild work.

use std::fs;
use std::io;
use std::path::Path;

use crate::layout::SpacePaths;

/// How warm a space is, from what a reader last did with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Residency {
    /// Query ordinal of the last read. Zero means never read this run.
    pub last_read: u64,
    /// Bytes `derived/` occupies.
    pub derived_bytes: u64,
    /// Rows the space holds, which bounds the rebuild.
    pub rows: u64,
}

/// What to do with a space's derived tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eviction {
    /// Leave a recently read space or one whose rebuild is not worthwhile.
    Keep,
    /// Drop `derived/`, reclaiming bytes within the allowed rebuild cost.
    DropDerived {
        /// Derived bytes the eviction reclaims.
        reclaims_bytes: u64,
        /// Rows the next read must scan to rebuild indexes.
        rebuild_rows: u64,
    },
}

/// Limits on inactivity, reclamation benefit and read-time rebuild cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictionPolicy {
    /// Query ordinals of inactivity before a space is cold.
    pub cold_after: u64,
    /// Below this, dropping is not worth the rebuild.
    pub min_derived_bytes: u64,
    /// Above this many rows, a rebuild is too expensive to take on a read.
    pub max_rebuild_rows: u64,
}

impl Default for EvictionPolicy {
    fn default() -> Self {
        Self {
            cold_after: 1_000,
            min_derived_bytes: 1_048_576,
            max_rebuild_rows: 100_000,
        }
    }
}

/// Evict only cold spaces whose reclaimed bytes justify an affordable rebuild.
///
/// Never-read spaces are cold even at ordinal zero. A read beyond `now`
/// remains warm. The byte and row limits include their boundary values.
#[must_use]
pub fn decide(r: Residency, now: u64, policy: EvictionPolicy) -> Eviction {
    let cold = r.last_read == 0
        || (r.last_read <= now && now.saturating_sub(r.last_read) >= policy.cold_after);
    if !cold || r.derived_bytes < policy.min_derived_bytes || r.rows > policy.max_rebuild_rows {
        return Eviction::Keep;
    }
    Eviction::DropDerived {
        reclaims_bytes: r.derived_bytes,
        rebuild_rows: r.rows,
    }
}

/// Pick eligible spaces coldest first until `target_bytes` is reclaimed.
///
/// Never-read spaces come first; equal read ordinals are ordered by space id.
/// An unreachable target returns every eligible entry. A zero target is empty.
#[must_use]
pub fn plan_evictions(
    spaces: &[([u8; 16], Residency)],
    now: u64,
    target_bytes: u64,
    policy: EvictionPolicy,
) -> Vec<([u8; 16], Eviction)> {
    if target_bytes == 0 {
        return Vec::new();
    }

    let mut candidates: Vec<_> = spaces
        .iter()
        .filter_map(|(space, residency)| match decide(*residency, now, policy) {
            Eviction::Keep => None,
            Eviction::DropDerived {
                reclaims_bytes,
                rebuild_rows,
            } => Some((residency.last_read, *space, reclaims_bytes, rebuild_rows)),
        })
        .collect();
    candidates.sort_unstable_by_key(|(last_read, space, _, _)| (*last_read, *space));

    let mut reclaimed = 0_u64;
    let mut evictions = Vec::new();
    for (_, space, reclaims_bytes, rebuild_rows) in candidates {
        reclaimed = reclaimed.saturating_add(reclaims_bytes);
        evictions.push((
            space,
            Eviction::DropDerived {
                reclaims_bytes,
                rebuild_rows,
            },
        ));
        if reclaimed >= target_bytes {
            break;
        }
    }
    evictions
}

/// A derived tier whose byte count cannot be represented.
#[derive(Debug, thiserror::Error)]
enum RehydrateError {
    #[error("derived byte count overflows u64: {counted_bytes} counted, {file_bytes} more")]
    ByteCountOverflow { counted_bytes: u64, file_bytes: u64 },
}

/// Remove a space's derived tier, returning the sum of regular-file lengths.
///
/// Leaves `tip`, `rows.redb` and `vectors/` untouched. An already-absent
/// directory returns zero. Symbolic links are removed without following them;
/// their targets and lengths are outside the reclaimed byte count.
///
/// Callers must exclude concurrent changes to this space's derived directory
/// during counting and removal. Directory entries and filesystem allocation
/// overhead are outside the byte count.
///
/// # Errors
/// Any failure counting or removing the directory, including byte-count
/// overflow. Counting failures leave the directory intact; removal failures
/// may leave it partially removed.
pub fn drop_derived(paths: &SpacePaths) -> io::Result<u64> {
    let derived = paths.derived();
    match fs::symlink_metadata(&derived) {
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    }

    let bytes = derived_file_bytes(&derived)?;
    fs::remove_dir_all(&derived)?;
    Ok(bytes)
}

fn derived_file_bytes(derived: &Path) -> io::Result<u64> {
    let mut directories = vec![derived.to_path_buf()];
    let mut bytes = 0_u64;
    while let Some(path) = directories.pop() {
        let metadata = fs::symlink_metadata(&path)?;
        if metadata.is_dir() {
            for entry in fs::read_dir(&path)? {
                directories.push(entry?.path());
            }
        } else if metadata.is_file() {
            let file_bytes = metadata.len();
            bytes = bytes.checked_add(file_bytes).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    RehydrateError::ByteCountOverflow {
                        counted_bytes: bytes,
                        file_bytes,
                    },
                )
            })?;
        }
    }
    Ok(bytes)
}

/// Work scheduled after eviction, entirely from the space's existing vectors.
///
/// Rebuilding requires no embedder and can run while the provider is down.
#[must_use]
pub fn rebuild_work(rows: u64) -> RebuildWork {
    RebuildWork {
        rows_to_scan: rows,
        needs_embedder: false,
    }
}

/// Derived-index reconstruction from authoritative vectors already held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RebuildWork {
    /// Authoritative rows to scan.
    pub rows_to_scan: u64,
    /// False: existing vectors rebuild every derived artefact without a provider.
    pub needs_embedder: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::Tip;
    use brain_core::SpaceId;
    use proptest::prelude::ProptestConfig;
    use uuid::Uuid;

    fn policy() -> EvictionPolicy {
        EvictionPolicy {
            cold_after: 100,
            min_derived_bytes: 1_000,
            max_rebuild_rows: 5_000,
        }
    }

    fn residency(last_read: u64, derived_bytes: u64) -> Residency {
        Residency {
            last_read,
            derived_bytes,
            rows: 500,
        }
    }

    fn eviction(bytes: u64) -> Eviction {
        Eviction::DropDerived {
            reclaims_bytes: bytes,
            rebuild_rows: 500,
        }
    }

    #[test]
    fn defaults_bound_idle_time_bytes_and_rebuild_rows() {
        assert_eq!(
            EvictionPolicy::default(),
            EvictionPolicy {
                cold_after: 1_000,
                min_derived_bytes: 1_048_576,
                max_rebuild_rows: 100_000,
            },
        );
    }

    #[test]
    fn recently_read_space_is_kept() {
        assert_eq!(
            decide(residency(950, 10_000), 1_000, policy()),
            Eviction::Keep
        );
    }

    #[test]
    fn cold_space_reclaims_exact_bytes_and_declares_rebuild_cost() {
        assert_eq!(
            decide(residency(100, 12_345), 1_000, policy()),
            eviction(12_345)
        );
    }

    #[test]
    fn small_derived_tier_is_not_worth_rebuilding() {
        assert_eq!(decide(residency(100, 999), 1_000, policy()), Eviction::Keep);
    }

    #[test]
    fn evicting_large_space_would_put_unaffordable_rebuild_on_next_read() {
        let space = Residency {
            rows: 5_001,
            ..residency(100, 10_000)
        };
        assert_eq!(decide(space, 1_000, policy()), Eviction::Keep);
    }

    #[test]
    fn never_read_is_cold_even_at_start_of_run() {
        for now in [0, 1, 1_000, u64::MAX] {
            assert_eq!(decide(residency(0, 2_000), now, policy()), eviction(2_000));
        }
    }

    #[test]
    fn policy_boundaries_are_inclusive() {
        let space = Residency {
            last_read: 900,
            derived_bytes: 1_000,
            rows: 5_000,
        };
        assert_eq!(
            decide(space, 1_000, policy()),
            Eviction::DropDerived {
                reclaims_bytes: 1_000,
                rebuild_rows: 5_000,
            },
        );
        assert_eq!(decide(space, 999, policy()), Eviction::Keep);
    }

    #[test]
    fn future_read_is_warm_even_with_zero_inactivity_threshold() {
        let policy = EvictionPolicy {
            cold_after: 0,
            ..policy()
        };
        assert_eq!(
            decide(residency(u64::MAX, 2_000), 0, policy),
            Eviction::Keep
        );
        assert_eq!(
            decide(residency(u64::MAX, 2_000), u64::MAX, policy),
            eviction(2_000)
        );
    }

    #[test]
    fn plan_orders_coldest_first_and_stops_at_target() {
        let spaces = [
            ([3; 16], residency(300, 3_000)),
            ([2; 16], residency(200, 2_000)),
            ([1; 16], residency(0, 1_500)),
        ];
        assert_eq!(
            plan_evictions(&spaces, 1_000, 3_500, policy()),
            vec![([1; 16], eviction(1_500)), ([2; 16], eviction(2_000))],
        );
        assert_eq!(
            plan_evictions(&spaces, 1_000, 1, policy()),
            vec![([1; 16], eviction(1_500))],
        );
    }

    #[test]
    fn unreachable_target_returns_only_eligible_drops() {
        let spaces = [
            ([1; 16], residency(950, 10_000)),
            ([2; 16], residency(100, 999)),
            (
                [3; 16],
                Residency {
                    rows: 5_001,
                    ..residency(0, 10_000)
                },
            ),
            ([4; 16], residency(200, 2_000)),
            ([5; 16], residency(100, 1_000)),
        ];
        let plan = plan_evictions(&spaces, 1_000, u64::MAX, policy());
        assert_eq!(
            plan,
            vec![([5; 16], eviction(1_000)), ([4; 16], eviction(2_000))],
        );
        assert!(plan
            .iter()
            .all(|(_, decision)| matches!(decision, Eviction::DropDerived { .. })));
    }

    #[test]
    fn empty_input_no_eligible_spaces_and_zero_target_have_empty_plans() {
        assert_eq!(plan_evictions(&[], 1_000, 1, policy()), vec![]);
        assert_eq!(
            plan_evictions(&[([1; 16], residency(950, 2_000))], 1_000, 1, policy()),
            vec![],
        );
        assert_eq!(
            plan_evictions(&[([1; 16], residency(0, 2_000))], 1_000, 0, policy()),
            vec![],
        );
    }

    #[test]
    fn tied_ordinals_use_space_order_and_reclamation_cannot_overflow() {
        let spaces = [
            ([3; 16], residency(1, 1_000)),
            ([2; 16], residency(0, 1_000)),
            ([1; 16], residency(0, u64::MAX.saturating_sub(500))),
        ];
        assert_eq!(
            plan_evictions(&spaces, u64::MAX, u64::MAX, policy()),
            vec![
                ([1; 16], eviction(u64::MAX.saturating_sub(500))),
                ([2; 16], eviction(1_000)),
            ],
        );
    }

    #[test]
    fn missing_derived_directory_reclaims_zero_without_creating_space() {
        let namespace = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(namespace.path(), SpaceId(Uuid::nil()));
        assert_eq!(drop_derived(&paths).unwrap(), 0);
        assert!(!paths.root().exists());
    }

    #[test]
    fn eviction_removes_only_derived_and_preserves_authoritative_files() {
        let namespace = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(namespace.path(), SpaceId(Uuid::nil()));
        paths.ensure_dirs().unwrap();
        let tip = Tip {
            sequence: 0,
            frames: 1,
            rows: 500,
        }
        .to_bytes();
        let segment = paths.vector_segment(0);
        let rows = paths.root().join("rows.redb");
        fs::write(paths.tip(), tip).unwrap();
        fs::write(&segment, b"sealed vectors").unwrap();
        fs::write(&rows, b"authoritative rows").unwrap();
        fs::create_dir_all(paths.derived().join("nested/index")).unwrap();
        fs::write(paths.derived().join("neighbors"), [1_u8; 37]).unwrap();
        fs::write(paths.derived().join("nested/index/postings"), [2_u8; 63]).unwrap();

        assert_eq!(drop_derived(&paths).unwrap(), 100);
        assert!(!paths.derived().exists());
        assert!(paths.tip().is_file());
        assert!(paths.vectors().is_dir());
        assert!(segment.is_file());
        assert!(rows.is_file());
        assert_eq!(fs::read(paths.tip()).unwrap(), tip.to_vec());
        assert_eq!(fs::read(segment).unwrap(), b"sealed vectors");
        assert_eq!(fs::read(rows).unwrap(), b"authoritative rows");
        assert_eq!(drop_derived(&paths).unwrap(), 0);
        assert_eq!(
            rebuild_work(500),
            RebuildWork {
                rows_to_scan: 500,
                needs_embedder: false
            }
        );
    }

    #[test]
    fn empty_derived_directory_is_removed_for_zero_bytes() {
        let namespace = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(namespace.path(), SpaceId(Uuid::nil()));
        paths.ensure_dirs().unwrap();
        assert_eq!(drop_derived(&paths).unwrap(), 0);
        assert!(!paths.derived().exists());
        assert!(paths.vectors().is_dir());
    }

    #[test]
    fn regular_file_at_derived_path_is_a_removal_error() {
        let namespace = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(namespace.path(), SpaceId(Uuid::nil()));
        fs::create_dir_all(paths.root()).unwrap();
        fs::write(paths.derived(), b"not a directory").unwrap();
        assert_eq!(
            drop_derived(&paths).unwrap_err().kind(),
            io::ErrorKind::NotADirectory
        );
        assert_eq!(fs::read(paths.derived()).unwrap(), b"not a directory");
    }

    #[cfg(unix)]
    #[test]
    fn derived_links_do_not_count_or_remove_authoritative_targets() {
        use std::os::unix::fs::symlink;

        let namespace = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(namespace.path(), SpaceId(Uuid::nil()));
        paths.ensure_dirs().unwrap();
        fs::write(paths.tip(), b"tip").unwrap();
        let segment = paths.vector_segment(0);
        fs::write(&segment, b"sealed vectors").unwrap();
        symlink(paths.tip(), paths.derived().join("tip-link")).unwrap();
        symlink(paths.vectors(), paths.derived().join("vectors-link")).unwrap();
        symlink(
            paths.root().join("absent"),
            paths.derived().join("dangling"),
        )
        .unwrap();
        fs::write(paths.derived().join("index"), b"index").unwrap();

        assert_eq!(drop_derived(&paths).unwrap(), 5);
        assert!(!paths.derived().exists());
        assert_eq!(fs::read(paths.tip()).unwrap(), b"tip");
        assert_eq!(fs::read(segment).unwrap(), b"sealed vectors");
    }

    #[cfg(unix)]
    #[test]
    fn derived_root_link_is_removed_without_traversing_vectors() {
        use std::os::unix::fs::symlink;

        let namespace = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(namespace.path(), SpaceId(Uuid::nil()));
        fs::create_dir_all(paths.vectors()).unwrap();
        let segment = paths.vector_segment(0);
        fs::write(&segment, b"sealed vectors").unwrap();
        symlink(paths.vectors(), paths.derived()).unwrap();

        assert_eq!(drop_derived(&paths).unwrap(), 0);
        assert!(fs::symlink_metadata(paths.derived()).is_err());
        assert!(paths.vectors().is_dir());
        assert_eq!(fs::read(segment).unwrap(), b"sealed vectors");
    }

    #[test]
    fn rebuild_extremes_need_only_existing_vectors() {
        for rows in [0, 1, 500, 100_000, u64::MAX] {
            assert_eq!(
                rebuild_work(rows),
                RebuildWork {
                    rows_to_scan: rows,
                    needs_embedder: false
                }
            );
        }
    }

    fn proptest_config() -> ProptestConfig {
        let mut config = ProptestConfig::default();
        if cfg!(miri) {
            config.cases = 8;
        }
        config
    }

    proptest::proptest! {
        #![proptest_config(proptest_config())]

        #[test]
        fn every_rebuild_row_count_is_preserved_without_an_embedder(rows in proptest::prelude::any::<u64>()) {
            let work = rebuild_work(rows);
            proptest::prop_assert_eq!(work.rows_to_scan, rows);
            proptest::prop_assert!(!work.needs_embedder);
        }
    }
}
