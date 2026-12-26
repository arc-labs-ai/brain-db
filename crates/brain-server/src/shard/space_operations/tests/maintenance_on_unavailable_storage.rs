//! Background maintenance over a space whose storage refuses as unavailable:
//! reclaim, backfill and history expiry each count nothing done when the
//! space has no placement or its placement is retiring under a delete, and a
//! live space's unavailable storage is reported to the pass, never skipped.

use std::num::NonZeroUsize;

use brain_metadata::begin_space_retirement;
use brain_storage::wal::payload::BackfillMode;
use brain_workers::workers::backfill::BackfillNext;

use super::super::admin::BackfillWrite;
use super::*;

/// A delete request id that claims the fixture's first space.
const DELETE: [u8; 16] = [0xD1; 16];

/// An instant past every grace and retention, so a pass would find work in
/// any open generation.
const LATE: u64 = u64::MAX / 2;

/// An owner of the fixture's stores whose generation custody is unavailable:
/// every open of a space refuses as unavailable storage, while the control
/// store still answers placement reads.
fn owner_without_custody(fixture: &Fixture) -> Arc<SpaceOperations> {
    let (wal, _drain) = channel_wal_sink();
    Arc::new(
        SpaceOperations::new(
            fixture.stores.clone(),
            None,
            wal,
            RedbCommittedWatermark::new(),
        )
        .unwrap(),
    )
}

fn retire_first(fixture: &Fixture) {
    let control = fixture.stores.get(fixture.namespace).unwrap();
    begin_space_retirement(control.db(), fixture.first, fixture.namespace, DELETE).unwrap();
}

fn backfill_step() -> BackfillWrite {
    BackfillWrite::new(
        None,
        MemoryId::from_raw(u128::MAX),
        vec![7],
        BackfillMode::Live,
    )
}

/// A space never created in the namespace.
fn uncreated() -> SpaceId {
    SpaceId::from([0x4E; 16])
}

fn is_unavailable<T: std::fmt::Debug>(result: &Result<T, OpError>) -> bool {
    matches!(result, Err(OpError::NamespaceStorageUnavailable { .. }))
}

#[test]
fn reclaim_counts_nothing_in_a_retiring_or_uncreated_space_whose_storage_is_unavailable() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        retire_first(&fixture);
        let owner = owner_without_custody(&fixture);
        for space in [fixture.first.space(), uncreated()] {
            let reclaimed = owner
                .reclaim_expired(fixture.namespace, space, LATE, 8)
                .await;
            assert_eq!(reclaimed.unwrap(), 0, "space {space:?}");
        }
        owner.close().await;
    });
}

#[test]
fn backfill_finishes_a_retiring_or_uncreated_space_and_reports_a_live_one_whose_storage_is_unavailable(
) {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let owner = owner_without_custody(&fixture);
        let live = owner
            .clone()
            .backfill_next(fixture.namespace, fixture.first.space(), backfill_step())
            .await;
        assert!(is_unavailable(&live), "a live space is reported: {live:?}");

        retire_first(&fixture);
        for space in [fixture.first.space(), uncreated()] {
            let next = owner
                .clone()
                .backfill_next(fixture.namespace, space, backfill_step())
                .await;
            assert_eq!(next.unwrap(), BackfillNext::Finished, "space {space:?}");
        }
        owner.close().await;
    });
}

#[test]
fn history_expiry_counts_nothing_in_a_retiring_or_uncreated_space_whose_storage_is_unavailable() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        retire_first(&fixture);
        let owner = owner_without_custody(&fixture);
        for space in [fixture.first.space(), uncreated()] {
            let expired = owner
                .expire_history(fixture.namespace, space, LATE, NonZeroUsize::MIN)
                .await;
            assert_eq!(expired.unwrap(), 0, "space {space:?}");
        }
        owner.close().await;
    });
}
