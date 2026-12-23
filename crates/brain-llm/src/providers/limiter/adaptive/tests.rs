use std::time::{Duration, Instant};

use super::{AdaptiveLimit, Admit, Change, LimitBounds, Ticket, DEFAULT_BACKOFF, SPEND_CAP_PROBE};
use crate::providers::limiter::signal::{Budget, RateSignal, Throttle};

const RTT: Duration = Duration::from_millis(100);

fn granted(admit: Admit) -> Ticket {
    match admit {
        Admit::Granted(ticket) => ticket,
        other => panic!("expected a grant, got {other:?}"),
    }
}

fn retry_after(wait: Duration) -> RateSignal {
    RateSignal::new(None, None, Some(wait), false)
}

/// Drive the window against a provider that admits `hidden` calls at once
/// and refuses the rest, with callers always wanting more than the window.
/// Returns the window after each round trip.
fn drive(limit: &mut AdaptiveLimit, hidden: u32, rounds: usize) -> (Vec<u32>, u64) {
    let mut now = Instant::now();
    let mut windows = Vec::new();
    let mut refused = 0;
    for _ in 0..rounds {
        now = limit.paused_until(now).unwrap_or(now);
        let mut tickets = Vec::new();
        loop {
            match limit.try_admit(now, 1, true) {
                Admit::Granted(ticket) => tickets.push(ticket),
                Admit::Wait(_) => break,
                Admit::Exhausted(_) => unreachable!("no spend cap here"),
            }
        }
        now += RTT;
        for (n, ticket) in tickets.into_iter().enumerate() {
            if n as u32 >= hidden {
                refused += 1;
                limit.throttled(now, ticket, Throttle::Rate, &RateSignal::default());
            } else {
                limit.succeeded(now, limit.renew(), &RateSignal::default(), RTT);
            }
            limit.release();
        }
        windows.push(limit.window());
    }
    (windows, refused)
}

#[test]
fn the_window_grows_to_and_settles_under_a_hidden_limit() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 4, 256));
    let (windows, refused) = drive(&mut limit, 40, 400);
    let settled = &windows[200..];
    let mean = settled.iter().map(|w| u64::from(*w)).sum::<u64>() / settled.len() as u64;
    assert!(
        (20..=41).contains(&mean),
        "the window settles near the hidden limit of 40: mean {mean}, tail {:?}",
        &windows[390..]
    );
    assert!(
        settled.iter().all(|w| *w >= 20),
        "after the first decrease it never falls below half the limit: {settled:?}"
    );
    assert!(
        refused < 400,
        "refusals stay a small share of the {} calls: {refused}",
        windows.iter().sum::<u32>()
    );
}

#[test]
fn one_refusal_halves_the_window() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 16, 64));
    let now = Instant::now();
    let ticket = granted(limit.try_admit(now, 1, true));
    let verdict = limit.throttled(now, ticket, Throttle::Rate, &RateSignal::default());
    assert_eq!(verdict.change, Change::Shrunk { window: 8 });
    assert!(verdict.first);
    assert_eq!(limit.window(), 8);
}

#[test]
fn refusals_of_one_burst_halve_the_window_once() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 16, 64));
    let now = Instant::now();
    let tickets: Vec<Ticket> = (0..10)
        .map(|_| granted(limit.try_admit(now, 1, true)))
        .collect();
    for ticket in tickets {
        limit.throttled(now, ticket, Throttle::Ramp, &RateSignal::default());
        limit.release();
    }
    assert_eq!(
        limit.window(),
        8,
        "ten refusals of calls admitted together are one episode"
    );
    let later = limit.paused_until(now).expect("a pause") + Duration::from_millis(1);
    let ticket = granted(limit.try_admit(later, 1, true));
    limit.throttled(later, ticket, Throttle::Rate, &RateSignal::default());
    assert_eq!(
        limit.window(),
        4,
        "a call admitted after it is a new episode"
    );
}

#[test]
fn a_refusal_pauses_the_key_until_its_retry_after() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 4, 64));
    let now = Instant::now();
    let ticket = granted(limit.try_admit(now, 1, true));
    let verdict = limit.throttled(
        now,
        ticket,
        Throttle::Rate,
        &retry_after(Duration::from_millis(750)),
    );
    let until = now + Duration::from_millis(750);
    assert_eq!(verdict.retry_at, Some(until));
    assert_eq!(limit.try_admit(now, 1, true), Admit::Wait(Some(until)));
    assert_eq!(
        limit.try_admit(until - Duration::from_millis(1), 1, true),
        Admit::Wait(Some(until))
    );
    assert!(matches!(limit.try_admit(until, 1, true), Admit::Granted(_)));
    assert_eq!(limit.snapshot().paused_ms, 750);
}

#[test]
fn a_refusal_without_a_wait_backs_off_by_default() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 4, 64));
    let now = Instant::now();
    let ticket = granted(limit.try_admit(now, 1, true));
    let verdict = limit.throttled(now, ticket, Throttle::Rate, &RateSignal::default());
    assert_eq!(verdict.retry_at, Some(now + DEFAULT_BACKOFF));
}

#[test]
fn a_spend_cap_is_not_retried_and_refuses_the_key_until_the_probe() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 8, 64));
    let now = Instant::now();
    let ticket = granted(limit.try_admit(now, 1, true));
    let verdict = limit.throttled(now, ticket, Throttle::SpendCap, &RateSignal::default());
    assert_eq!(verdict.retry_at, None, "a spend cap is never retried");
    assert_eq!(
        verdict.change,
        Change::SpendCapped {
            until: now + SPEND_CAP_PROBE
        }
    );
    assert_eq!(limit.window(), 8, "a spend cap says nothing about rate");
    limit.release();
    assert_eq!(
        limit.try_admit(now + Duration::from_secs(1), 1, true),
        Admit::Exhausted(now + SPEND_CAP_PROBE)
    );
    assert!(
        matches!(
            limit.try_admit(now + SPEND_CAP_PROBE, 1, true),
            Admit::Granted(_)
        ),
        "one call probes the key once the probe interval passes"
    );
}

#[test]
fn a_refused_retry_is_not_retried_and_leaves_the_window() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 8, 64));
    let now = Instant::now();
    let ticket = granted(limit.try_admit(now, 1, true));
    let verdict = limit.throttled(now, ticket, Throttle::Refused, &retry_after(RTT));
    assert_eq!(verdict.retry_at, None);
    assert_eq!(limit.window(), 8);
    assert!(matches!(limit.try_admit(now, 1, true), Admit::Granted(_)));
}

#[test]
fn the_window_never_leaves_its_floor_and_ceiling() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(2, 4, 6));
    let mut now = Instant::now();
    for _ in 0..10 {
        let ticket = granted(limit.try_admit(now, 1, true));
        limit.throttled(now, ticket, Throttle::Overloaded, &RateSignal::default());
        limit.release();
        now += RTT;
    }
    assert_eq!(limit.window(), 2, "never below the floor");
    let (windows, _) = drive(&mut limit, 1_000, 200);
    assert_eq!(windows.iter().max(), Some(&6), "never above the ceiling");
    let bounds = LimitBounds::new(0, 0, 0);
    assert_eq!(
        (bounds.floor(), bounds.initial(), bounds.ceiling()),
        (1, 1, 1),
        "a key always makes progress"
    );
}

/// A response saying less than a tenth of the requests budget is left
/// halves the window before the provider refuses anything, once per episode;
/// headroom again lets it grow.
#[test]
fn a_low_remaining_requests_header_shrinks_the_window_before_any_429() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 8, 64));
    let now = Instant::now();
    let low = RateSignal::new(Budget::new(1_000, 50, None), None, None, false);
    let tickets: Vec<Ticket> = (0..8)
        .map(|_| granted(limit.try_admit(now, 1, true)))
        .collect();
    assert_eq!(limit.try_admit(now, 1, true), Admit::Wait(None));
    assert_eq!(
        limit.succeeded(now, tickets[0], &low, RTT),
        Change::Shrunk { window: 4 },
        "fifty of a thousand requests left: send less before the provider refuses"
    );
    for ticket in &tickets[1..] {
        assert_eq!(
            limit.succeeded(now, *ticket, &low, RTT),
            Change::None,
            "calls admitted before the decrease are the same episode"
        );
    }
    for _ in 0..8 {
        limit.release();
    }
    assert_eq!(limit.snapshot().throttles, [0; 5], "no refusal was needed");

    let plenty = RateSignal::new(Budget::new(1_000, 900, None), None, None, false);
    let tickets: Vec<Ticket> = (0..4)
        .map(|_| granted(limit.try_admit(now, 1, true)))
        .collect();
    assert_eq!(limit.try_admit(now, 1, true), Admit::Wait(None));
    for ticket in tickets {
        limit.succeeded(now, ticket, &plenty, RTT);
    }
    assert_eq!(limit.window(), 5, "headroom again lets it grow");
}

/// A response saying no requests are left, and when they replenish, admits
/// nothing on the key until then.
#[test]
fn no_remaining_requests_hold_the_key_until_the_published_reset() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 8, 64));
    let now = Instant::now();
    let spent = RateSignal::new(
        Budget::new(1_000, 0, Some(Duration::from_secs(3))),
        None,
        None,
        false,
    );
    let ticket = granted(limit.try_admit(now, 1, true));
    limit.succeeded(now, ticket, &spent, RTT);
    limit.release();
    assert_eq!(limit.window(), 4);
    assert_eq!(
        limit.try_admit(now, 1, true),
        Admit::Wait(Some(now + Duration::from_secs(3)))
    );
    assert!(matches!(
        limit.try_admit(now + Duration::from_secs(3), 1, true),
        Admit::Granted(_)
    ));
}

#[test]
fn an_unused_window_does_not_grow() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 4, 64));
    let now = Instant::now();
    for _ in 0..50 {
        granted(limit.try_admit(now, 1, true));
        limit.succeeded(now, limit.renew(), &RateSignal::default(), RTT);
        limit.release();
    }
    assert_eq!(limit.window(), 4, "one call at a time never asked for more");
}

#[test]
fn a_call_estimated_above_the_remaining_tokens_waits_for_the_reset() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 8, 64));
    let now = Instant::now();
    let tokens = RateSignal::new(
        None,
        Budget::new(10_000, 1_500, Some(Duration::from_secs(2))),
        None,
        false,
    );
    granted(limit.try_admit(now, 1, true));
    limit.succeeded(now, limit.renew(), &tokens, RTT);
    limit.release();
    assert!(matches!(
        limit.try_admit(now, 1_000, true),
        Admit::Granted(_)
    ));
    assert_eq!(
        limit.try_admit(now, 1_000, true),
        Admit::Wait(Some(now + Duration::from_secs(2))),
        "500 tokens are left after the first call's estimate"
    );
    assert!(
        matches!(limit.try_admit(now, 20_000, true), Admit::Granted(_)),
        "a call larger than the whole limit is not held for a reset that cannot fit it"
    );
    assert!(matches!(
        limit.try_admit(now + Duration::from_secs(2), 1_000, true),
        Admit::Granted(_)
    ));
}

#[test]
fn absent_signals_leave_the_window_to_refusals_alone() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 4, 64));
    let (windows, refused) = drive(&mut limit, 10, 100);
    assert!(refused > 0, "with no headers it learns only from refusals");
    assert!(
        windows[50..].iter().all(|w| (5..=11).contains(w)),
        "{windows:?}"
    );
}

/// A tenant at its share still presses on a full window, so a key whose only
/// tenant fills it keeps growing.
#[test]
fn a_tenant_at_its_share_of_a_full_window_still_presses_it_to_grow() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 2, 64));
    let now = Instant::now();
    granted(limit.try_admit(now, 1, true));
    granted(limit.try_admit(now, 1, true));
    assert_eq!(limit.try_admit(now, 1, false), Admit::Wait(None));
    limit.succeeded(now, limit.renew(), &RateSignal::default(), RTT);
    assert_eq!(limit.window(), 3);
}

#[test]
fn a_tenant_without_room_waits_even_when_the_window_has_room() {
    let mut limit = AdaptiveLimit::new(LimitBounds::new(1, 4, 64));
    let now = Instant::now();
    assert_eq!(limit.try_admit(now, 1, false), Admit::Wait(None));
    assert_eq!(limit.in_flight(), 0);
}

/// Calls that wait outside the window — for their tenant's share, or in a
/// scheduler's slots — are demand: the next success grows the window. Without
/// them a window whose calls all fit never grows.
#[test]
fn a_caller_waiting_for_its_share_presses_the_window() {
    let now = Instant::now();
    let mut idle = AdaptiveLimit::new(LimitBounds::new(1, 4, 64));
    for _ in 0..4 {
        granted(idle.try_admit(now, 1, true));
    }
    assert_eq!(
        idle.succeeded(now, idle.renew(), &RateSignal::default(), RTT),
        Change::None,
        "nobody waits: the window holds"
    );

    let mut shared = AdaptiveLimit::new(LimitBounds::new(1, 4, 64));
    granted(shared.try_admit(now, 1, true));
    granted(shared.try_admit(now, 1, true));
    assert_eq!(shared.try_admit(now, 1, false), Admit::Wait(None));
    assert_eq!(
        shared.succeeded(now, shared.renew(), &RateSignal::default(), RTT),
        Change::Grew { window: 5 },
        "a tenant waiting for its share is demand on the key"
    );

    let mut slotted = AdaptiveLimit::new(LimitBounds::new(1, 4, 64));
    for _ in 0..4 {
        granted(slotted.try_admit(now, 1, true));
    }
    slotted.press();
    assert_eq!(
        slotted.succeeded(now, slotted.renew(), &RateSignal::default(), RTT),
        Change::Grew { window: 5 },
        "a call waiting in a scheduler's slots is demand on the key"
    );
}
