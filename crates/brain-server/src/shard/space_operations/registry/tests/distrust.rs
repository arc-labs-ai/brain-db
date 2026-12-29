//! A space distrusted after a contained request panic is never served from
//! the in-memory state the panic may have left mid-update: its next caller
//! reopens it from its stores, and every other space keeps its read.

use brain_storage::wal::Lsn;

use super::*;

/// Leave `key`'s published read claiming writes its stores never applied,
/// as a request that panicked between two in-memory updates would.
fn leave_half_updated(registry: &SpaceRegistry<HeldWrite>, key: SlotKey) -> Lsn {
    let slot = registry.slot(key).unwrap();
    let mut claimed = Lsn::ZERO;
    assert!(slot.advance(|published| {
        claimed = Lsn(published.applied_lsn().0 + 1_000);
        published.advanced(claimed)
    }));
    claimed
}

#[test]
fn a_distrusted_space_reopens_from_its_stores_and_other_spaces_keep_their_read() {
    let fixture = Fixture::new(2);
    run_on_shard(move || async move {
        let (a, b) = (fixture.key(0), fixture.key(1));
        let registry = fixture.registry(bounds(GIB, 16));
        let long = within(Duration::from_secs(10));
        let durable = registry
            .published(a, JobClass::Foreground, long)
            .await
            .unwrap()
            .applied_lsn();
        let other = registry
            .published(b, JobClass::Foreground, long)
            .await
            .unwrap();
        let claimed = leave_half_updated(&registry, a);
        let half = registry
            .published(a, JobClass::Foreground, long)
            .await
            .unwrap();
        assert_eq!(
            half.applied_lsn(),
            claimed,
            "the half state is what a ready slot serves"
        );
        let opens = registry.sample().cold_opens();
        // The panicking request's own read ends with it.
        let half_state = Arc::downgrade(&half);
        drop(half);

        registry.distrust(a.space());

        let next = registry
            .published(a, JobClass::Foreground, long)
            .await
            .unwrap();
        assert!(
            half_state.upgrade().is_none(),
            "nothing still holds the half state"
        );
        assert_ne!(next.applied_lsn(), claimed);
        assert_eq!(
            next.applied_lsn(),
            durable,
            "the reopened read is what the stores hold"
        );
        assert_eq!(next.identity(), fixture.spaces[0]);
        assert_eq!(registry.sample().cold_opens(), opens + 1);
        let again = registry
            .published(b, JobClass::Foreground, long)
            .await
            .unwrap();
        assert!(
            Arc::ptr_eq(&again, &other),
            "another space keeps serving its read"
        );
        let trusted = registry
            .published(a, JobClass::Foreground, long)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&trusted, &next), "the reopened slot is trusted");
        assert_eq!(registry.sample().cold_opens(), opens + 1);
    });
}

#[test]
fn a_distrusted_space_with_a_busy_lane_serves_nothing_until_the_lane_idles_then_reopens() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let a = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        let long = Duration::from_secs(10);
        let durable = registry
            .published(a, JobClass::Foreground, within(long))
            .await
            .unwrap()
            .applied_lsn();
        let claimed = leave_half_updated(&registry, a);
        hold_write(&registry, a);

        registry.distrust(a.space());

        let slot = registry.slot(a).unwrap();
        assert!(slot.distrusted());
        assert!(
            slot.published().is_none(),
            "no lock-free reader gets the half state"
        );
        assert!(
            slot.advance(|published| published.advanced(claimed)),
            "the lane may still advance the ready slot it holds"
        );
        assert!(
            slot.published().is_none(),
            "an advance never republishes a distrusted read"
        );
        drop(slot);
        let waiting = spawn_published(&registry, a, within(long));
        for _ in 0..16 {
            glommio::executor().yield_now().await;
        }
        assert!(
            !waiting.answered.get(),
            "a caller waits for the lane instead of reading"
        );

        finish_writes(&registry, a).await;
        let next = waiting.task.await.unwrap();
        assert_eq!(next.applied_lsn(), durable);
        assert!(!registry.slot(a).unwrap().distrusted());
    });
}

#[test]
fn distrusting_a_space_with_no_resident_slot_changes_nothing() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let a = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        registry.distrust(a.space());
        assert!(registry.slot(a).is_none());
        let read = registry
            .published(a, JobClass::Foreground, within(Duration::from_secs(10)))
            .await
            .unwrap();
        assert_eq!(read.identity(), fixture.spaces[0]);
        assert_eq!(registry.sample().cold_opens(), 1);
    });
}
