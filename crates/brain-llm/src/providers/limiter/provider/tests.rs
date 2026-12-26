use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{LimiterLabel, ProviderLimiter, WAITERS_PER_SLOT};
use crate::error::LlmError;
use crate::providers::limiter::adaptive::LimitBounds;
use crate::providers::limiter::signal::{RateSignal, Throttle};
use crate::resolver::CredentialScope;

const PARK: Duration = Duration::from_millis(50);

fn limiter(floor: usize, initial: usize, ceiling: usize) -> Arc<ProviderLimiter> {
    Arc::new(ProviderLimiter::new(
        LimiterLabel {
            provider: crate::router::PROVIDER_OPENAI,
            model: "gpt-4.1-mini".into(),
        },
        LimitBounds::new(floor, initial, ceiling),
    ))
}

fn tenant(n: u64) -> CredentialScope {
    CredentialScope::from_identifier(&format!("tenant-{n}"))
}

#[tokio::test]
async fn a_tenant_alone_on_a_key_may_use_the_whole_window() {
    let key = limiter(1, 4, 4);
    let mut held = Vec::new();
    for _ in 0..4 {
        held.push(key.acquire(tenant(1), 1, None).await.expect("a slot"));
    }
    assert_eq!(key.in_flight(), 4);
    assert!(tokio::time::timeout(PARK, key.acquire(tenant(1), 1, None))
        .await
        .is_err());
}

/// Tenants sharing one credential share its window: a tenant holding the
/// whole window leaves the next one its half as calls finish.
#[tokio::test]
async fn tenants_sharing_a_key_are_held_to_a_fair_share_of_its_window() {
    let key = limiter(1, 4, 4);
    let mut first = Vec::new();
    for _ in 0..4 {
        first.push(key.acquire(tenant(1), 1, None).await.expect("a slot"));
    }
    let second = {
        let key = Arc::clone(&key);
        tokio::spawn(async move {
            let a = key.acquire(tenant(2), 1, None).await.expect("a slot");
            let b = key.acquire(tenant(2), 1, None).await.expect("a slot");
            (a, b)
        })
    };
    tokio::time::sleep(PARK).await;
    // Tenant 1 finishes two calls; with two tenants active its share is two,
    // so it may not take the freed slots back.
    first.truncate(2);
    let again = tokio::time::timeout(PARK, key.acquire(tenant(1), 1, None)).await;
    assert!(
        again.is_err(),
        "a tenant at its share waits for its own calls"
    );
    let (_a, _b) = tokio::time::timeout(Duration::from_secs(1), second)
        .await
        .expect("the second tenant got its share")
        .expect("task");
    assert_eq!(key.in_flight(), 4);
}

/// A key paused past the caller's deadline refuses the call at once with the
/// pause as its retry hint, instead of holding the caller until the deadline.
#[tokio::test]
async fn a_pause_past_the_deadline_is_refused_as_overloaded_at_once() {
    let key = limiter(1, 4, 4);
    let permit = key.acquire(tenant(1), 1, None).await.expect("a slot");
    let retry_at = permit.throttled(
        Throttle::Rate,
        &RateSignal::new(None, None, Some(Duration::from_secs(30)), false),
    );
    assert!(retry_at.is_some());
    drop(permit);
    let started = Instant::now();
    let refused = key
        .acquire(tenant(1), 1, Some(started + Duration::from_secs(5)))
        .await
        .expect_err("the pause outlasts the deadline");
    assert!(started.elapsed() < PARK, "refused without waiting");
    match refused {
        LlmError::Overloaded { retry_after_ms } => {
            assert!(
                (29_000..=30_000).contains(&retry_after_ms),
                "{retry_after_ms}"
            );
        }
        other => panic!("expected overloaded, got {other:?}"),
    }
}

#[tokio::test]
async fn a_full_window_is_refused_as_overloaded_at_the_deadline() {
    let key = limiter(1, 1, 1);
    let _held = key.acquire(tenant(1), 1, None).await.expect("a slot");
    let started = Instant::now();
    let refused = key
        .acquire(tenant(1), 1, Some(started + PARK))
        .await
        .expect_err("no slot frees before the deadline");
    assert!(
        matches!(refused, LlmError::Overloaded { .. }),
        "{refused:?}"
    );
    assert!(started.elapsed() >= PARK);
    assert_eq!(key.summary().overloaded, 1);
    assert_eq!(
        key.summary().waiting,
        0,
        "a refused waiter leaves the count"
    );
}

#[tokio::test]
async fn waiters_past_the_bound_are_refused_at_once() {
    let key = limiter(1, 1, 1);
    let _held = key.acquire(tenant(1), 1, None).await.expect("a slot");
    let mut parked = Vec::new();
    for _ in 0..WAITERS_PER_SLOT {
        let key = Arc::clone(&key);
        parked.push(tokio::spawn(async move {
            key.acquire(tenant(1), 1, None).await.map(drop)
        }));
    }
    tokio::time::sleep(PARK).await;
    assert_eq!(key.summary().waiting, WAITERS_PER_SLOT);
    let refused = tokio::time::timeout(PARK, key.acquire(tenant(1), 1, None))
        .await
        .expect("refused without waiting");
    assert!(
        matches!(refused, Err(LlmError::Overloaded { .. })),
        "{refused:?}"
    );
    for task in parked {
        task.abort();
    }
}

#[tokio::test]
async fn a_spend_capped_key_fails_calls_without_waiting() {
    let key = limiter(1, 4, 4);
    let permit = key.acquire(tenant(1), 1, None).await.expect("a slot");
    assert_eq!(
        permit.throttled(Throttle::SpendCap, &RateSignal::default()),
        None,
        "a spend cap is not retried"
    );
    drop(permit);
    let refused = tokio::time::timeout(PARK, key.acquire(tenant(1), 1, None))
        .await
        .expect("refused without waiting");
    assert!(
        matches!(refused, Err(LlmError::QuotaExhausted)),
        "{refused:?}"
    );
}

/// A permit is given back however its call ends, cancelled included, and the
/// waiter it frees is woken.
#[tokio::test]
async fn a_dropped_permit_wakes_a_waiter() {
    let key = limiter(1, 1, 1);
    let held = key.acquire(tenant(1), 1, None).await.expect("a slot");
    let waiter = {
        let key = Arc::clone(&key);
        tokio::spawn(async move { key.acquire(tenant(2), 1, None).await.map(drop) })
    };
    tokio::time::sleep(PARK).await;
    drop(held);
    tokio::time::timeout(PARK, waiter)
        .await
        .expect("woken by the release")
        .expect("task")
        .expect("admitted");
    assert_eq!(key.in_flight(), 0);
    assert_eq!(key.summary().waiting, 0);
}

/// A retried call that is refused again belongs to a new episode, so a
/// provider that keeps refusing keeps shrinking the window.
#[tokio::test]
async fn a_retry_refused_again_halves_the_window_again() {
    let key = limiter(1, 16, 16);
    let permit = key.acquire(tenant(1), 1, None).await.expect("a slot");
    let signal = RateSignal::new(None, None, Some(Duration::from_millis(1)), false);
    permit.throttled(Throttle::Rate, &signal);
    assert_eq!(key.window(), 8);
    permit.throttled(Throttle::Rate, &signal);
    assert_eq!(key.window(), 4);
}

/// A freed slot goes to the call that has waited longest, not to whichever
/// waiter or newcomer happens to look first.
#[tokio::test]
async fn freed_slots_go_to_waiters_oldest_first() {
    let key = limiter(1, 1, 1);
    let held = key.acquire(tenant(1), 1, None).await.expect("a slot");
    let order = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let mut waiters = Vec::new();
    for n in 0..4 {
        let key = Arc::clone(&key);
        let order = Arc::clone(&order);
        waiters.push(tokio::spawn(async move {
            let permit = key.acquire(tenant(1), 1, None).await.expect("a slot");
            order.lock().push(n);
            tokio::time::sleep(Duration::from_millis(5)).await;
            drop(permit);
        }));
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    drop(held);
    // A newcomer arriving while they wait queues behind them.
    let late = key.acquire(tenant(1), 1, None).await.expect("a slot");
    order.lock().push(99);
    drop(late);
    for waiter in waiters {
        waiter.await.expect("waiter");
    }
    assert_eq!(*order.lock(), vec![0, 1, 2, 3, 99]);
}

/// A call held back for the token reset keeps its place: a smaller newcomer
/// does not pass it, so a large call is never starved by small ones.
#[tokio::test]
async fn a_newcomer_does_not_pass_a_call_waiting_for_the_token_reset() {
    let key = limiter(1, 8, 8);
    let first = key.acquire(tenant(1), 1, None).await.expect("a slot");
    first.succeeded(&RateSignal::new(
        None,
        crate::providers::limiter::Budget::new(10_000, 500, Some(Duration::from_millis(300))),
        None,
        false,
    ));
    drop(first);
    let large = {
        let key = Arc::clone(&key);
        tokio::spawn(async move { key.acquire(tenant(1), 1_000, None).await.map(drop) })
    };
    tokio::time::sleep(PARK).await;
    assert_eq!(
        key.summary().waiting,
        1,
        "the large call waits for the reset"
    );
    let small = tokio::time::timeout(PARK, key.acquire(tenant(2), 100, None)).await;
    assert!(small.is_err(), "the newcomer queues behind the large call");
    tokio::time::timeout(Duration::from_secs(1), large)
        .await
        .expect("admitted at the reset")
        .expect("task")
        .expect("admitted");
}
