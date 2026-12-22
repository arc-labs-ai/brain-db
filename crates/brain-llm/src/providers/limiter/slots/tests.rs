use std::sync::Arc;
use std::time::Duration;

use futures_lite::future::poll_once;

use super::ProviderSlots;
use crate::providers::limiter::{LimitBounds, Limiters, RateSignal};
use crate::resolver::CredentialScope;
use crate::router::Provider;

const PARK: Duration = Duration::from_millis(50);

fn tenant(n: u64) -> CredentialScope {
    CredentialScope::from_identifier(&format!("tenant-{n}"))
}

#[tokio::test]
async fn slots_admit_up_to_their_count_and_release_on_drop() {
    let slots = ProviderSlots::fixed(2);
    let a = slots.admit().await.expect("a slot");
    let _b = slots.admit().await.expect("a slot");
    assert_eq!(slots.available(), 0);
    assert!(tokio::time::timeout(PARK, slots.admit()).await.is_err());
    drop(a);
    assert!(tokio::time::timeout(PARK, slots.admit()).await.is_ok());
}

#[tokio::test]
async fn a_cancelled_wait_leaks_no_slot() {
    let slots = ProviderSlots::fixed(1);
    let held = slots.admit().await.expect("a slot");
    let mut waiting = Box::pin(slots.admit());
    assert!(poll_once(waiting.as_mut()).await.is_none());
    drop(held);
    // The freed slot was handed to the waiter, which is now cancelled.
    drop(waiting);
    assert_eq!(slots.available(), 1, "the handed slot came back");
    let _again = tokio::time::timeout(PARK, slots.admit())
        .await
        .expect("the slot is free")
        .expect("a slot");
}

#[tokio::test]
async fn waiters_are_admitted_oldest_first() {
    let slots = ProviderSlots::fixed(1);
    let held = slots.admit().await.expect("a slot");
    let mut first = Box::pin(slots.admit());
    let mut second = Box::pin(slots.admit());
    assert!(poll_once(first.as_mut()).await.is_none());
    assert!(poll_once(second.as_mut()).await.is_none());
    drop(held);
    assert!(poll_once(second.as_mut()).await.is_none(), "not its turn");
    let slot = poll_once(first.as_mut()).await.expect("first in line");
    drop(slot);
    assert!(poll_once(second.as_mut()).await.is_some());
}

#[tokio::test]
async fn closed_slots_admit_nothing() {
    let slots = ProviderSlots::fixed(1);
    let held = slots.admit().await.expect("a slot");
    let mut waiting = Box::pin(slots.admit());
    assert!(poll_once(waiting.as_mut()).await.is_none());
    slots.close();
    assert!(waiting.await.is_none());
    assert!(slots.admit().await.is_none());
    drop(held);
}

/// The count is the tenant's share of its key's window, read on every
/// admission: it starts at the window a key starts at, follows the key once
/// the tenant's client resolves it, and moves when the window does.
#[tokio::test]
async fn a_tenants_slots_follow_its_keys_window() {
    let limiters = Arc::new(Limiters::new(
        LimitBounds::new(1, 4, 64),
        16,
        Duration::from_secs(60),
    ));
    let slots = ProviderSlots::for_tenant(Arc::clone(&limiters), tenant(1));
    assert_eq!(slots.capacity(), 4, "the starting window before any key");
    let key = limiters.for_tenant_key(
        tenant(1),
        Provider::OpenAi,
        "https://api.example/v1",
        "sk-one",
        "gpt-4.1-mini",
    );
    let permit = key.acquire(tenant(1), 1, None).await.expect("a slot");
    permit.throttled(
        crate::providers::limiter::Throttle::Rate,
        &RateSignal::new(None, None, Some(Duration::from_millis(1)), false),
    );
    assert_eq!(
        slots.capacity(),
        2,
        "the window halved and so did the slots"
    );
    let other = limiters.for_tenant_key(
        tenant(2),
        Provider::OpenAi,
        "https://api.example/v1",
        "sk-one",
        "gpt-4.1-mini",
    );
    assert!(Arc::ptr_eq(&key, &other), "both tenants share one key");
    let _theirs = tokio::time::timeout(Duration::from_secs(1), key.acquire(tenant(2), 1, None))
        .await
        .expect("admitted after the pause")
        .expect("a slot");
    assert_eq!(
        slots.capacity(),
        1,
        "two tenants on the key halve each share"
    );
    drop(permit);
}
