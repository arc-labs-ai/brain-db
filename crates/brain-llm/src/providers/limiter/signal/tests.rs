use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

use super::{go_duration, Budget, RateSignal, Throttle};

fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
    let mut map = HeaderMap::new();
    for (name, value) in pairs {
        map.insert(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );
    }
    map
}

/// 2026-12-22T10:00:00Z.
fn at_ten() -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(1_797_933_600)
}

/// A real Anthropic Messages response's rate-limit headers, as documented.
#[test]
fn anthropic_headers_become_budgets_with_rfc3339_resets() {
    let signal = RateSignal::anthropic(
        &headers(&[
            ("anthropic-ratelimit-requests-limit", "4000"),
            ("anthropic-ratelimit-requests-remaining", "3999"),
            (
                "anthropic-ratelimit-requests-reset",
                "2026-12-22T10:00:00.015Z",
            ),
            ("anthropic-ratelimit-tokens-limit", "2400000"),
            ("anthropic-ratelimit-tokens-remaining", "2399000"),
            ("anthropic-ratelimit-tokens-reset", "2026-12-22T10:00:01Z"),
            ("anthropic-ratelimit-input-tokens-limit", "2000000"),
            ("anthropic-ratelimit-input-tokens-remaining", "2000000"),
            (
                "anthropic-ratelimit-input-tokens-reset",
                "2026-12-22T10:00:00Z",
            ),
        ]),
        at_ten(),
    );
    assert_eq!(
        signal.requests(),
        Budget::new(4000, 3999, Some(Duration::from_millis(15)))
    );
    assert_eq!(
        signal.tokens(),
        Budget::new(2_400_000, 2_399_000, Some(Duration::from_secs(1))),
        "the combined tokens budget is the most restrictive one in effect"
    );
    assert_eq!(signal.retry_after(), None);
    assert!(!signal.stop_retrying());
}

#[test]
fn an_anthropic_reset_with_an_offset_is_measured_in_utc() {
    let signal = RateSignal::anthropic(
        &headers(&[
            ("anthropic-ratelimit-requests-limit", "50"),
            ("anthropic-ratelimit-requests-remaining", "0"),
            (
                "anthropic-ratelimit-requests-reset",
                "2026-12-22T15:30:02+05:30",
            ),
        ]),
        at_ten(),
    );
    let requests = signal.requests().expect("a requests budget");
    assert_eq!(requests.resets_in(), Some(Duration::from_secs(2)));
    assert!(requests.is_low());
}

#[test]
fn an_anthropic_reset_already_passed_is_no_wait() {
    let signal = RateSignal::anthropic(
        &headers(&[
            ("anthropic-ratelimit-tokens-limit", "1000"),
            ("anthropic-ratelimit-tokens-remaining", "10"),
            ("anthropic-ratelimit-tokens-reset", "2026-12-22T09:59:00Z"),
        ]),
        at_ten(),
    );
    assert_eq!(
        signal.tokens().and_then(|t| t.resets_in()),
        Some(Duration::ZERO)
    );
}

/// The headers OpenAI documents, with its sample values.
#[test]
fn openai_headers_become_budgets_with_duration_resets() {
    let signal = RateSignal::openai(
        &headers(&[
            ("x-ratelimit-limit-requests", "60"),
            ("x-ratelimit-limit-tokens", "150000"),
            ("x-ratelimit-remaining-requests", "59"),
            ("x-ratelimit-remaining-tokens", "149984"),
            ("x-ratelimit-reset-requests", "1s"),
            ("x-ratelimit-reset-tokens", "6m0s"),
        ]),
        at_ten(),
    );
    assert_eq!(
        signal.requests(),
        Budget::new(60, 59, Some(Duration::from_secs(1)))
    );
    assert_eq!(
        signal.tokens(),
        Budget::new(150_000, 149_984, Some(Duration::from_secs(360)))
    );
}

#[test]
fn retry_after_ms_is_preferred_over_retry_after() {
    let signal = RateSignal::openai(
        &headers(&[("retry-after-ms", "56000"), ("retry-after", "3")]),
        at_ten(),
    );
    assert_eq!(signal.retry_after(), Some(Duration::from_millis(56_000)));
    let seconds_only = RateSignal::anthropic(&headers(&[("retry-after", "3")]), at_ten());
    assert_eq!(seconds_only.retry_after(), Some(Duration::from_secs(3)));
}

#[test]
fn should_retry_false_stops_retrying_whatever_the_delay() {
    let signal = RateSignal::openai(
        &headers(&[("x-should-retry", "false"), ("retry-after-ms", "100")]),
        at_ten(),
    );
    assert!(signal.stop_retrying());
    assert_eq!(
        Throttle::classify(429, &signal, b"{}"),
        Some(Throttle::Refused)
    );
}

#[test]
fn garbled_headers_yield_no_signal() {
    let signal = RateSignal::openai(
        &headers(&[
            ("x-ratelimit-limit-requests", "sixty"),
            ("x-ratelimit-remaining-requests", "59"),
            ("x-ratelimit-limit-tokens", "100"),
            ("x-ratelimit-remaining-tokens", "500"),
            ("x-ratelimit-reset-tokens", "soon"),
            ("retry-after-ms", "-5"),
            ("retry-after", "tomorrow"),
        ]),
        at_ten(),
    );
    assert_eq!(signal, RateSignal::default());
    let anthropic = RateSignal::anthropic(
        &headers(&[
            ("anthropic-ratelimit-requests-limit", "50"),
            ("anthropic-ratelimit-requests-remaining", "10"),
            ("anthropic-ratelimit-requests-reset", "2026-13-40T99:00:00Z"),
        ]),
        at_ten(),
    );
    assert_eq!(
        anthropic.requests(),
        Budget::new(50, 10, None),
        "a garbled reset keeps the counts and drops only the instant"
    );
}

#[test]
fn absent_headers_yield_no_signal() {
    assert_eq!(
        RateSignal::anthropic(&HeaderMap::new(), at_ten()),
        RateSignal::default()
    );
    assert_eq!(
        RateSignal::openai(&HeaderMap::new(), at_ten()),
        RateSignal::default()
    );
}

#[test]
fn go_durations_parse_every_unit() {
    assert_eq!(go_duration("6m0s"), Some(Duration::from_secs(360)));
    assert_eq!(go_duration("20ms"), Some(Duration::from_millis(20)));
    assert_eq!(
        go_duration("1h2m3.5s"),
        Some(Duration::from_millis(3_723_500))
    );
    assert_eq!(go_duration("250µs"), Some(Duration::from_micros(250)));
    assert_eq!(go_duration(""), None);
    assert_eq!(go_duration("5x"), None);
    assert_eq!(go_duration("s"), None);
}

/// The documented spend-cap 429 body: same error type as a rate limit, told
/// apart only by its error code.
#[test]
fn an_anthropic_spend_cap_is_not_a_rate_limit() {
    let body = br#"{"type":"error","error":{"type":"rate_limit_error","message":"You have reached your API usage limits","details":{"error_code":"enforced_spend_limit_reached"}},"request_id":"req_1"}"#;
    assert_eq!(
        Throttle::classify(429, &RateSignal::default(), body),
        Some(Throttle::SpendCap)
    );
    assert!(!Throttle::SpendCap.is_retryable());
}

#[test]
fn an_anthropic_ramp_limit_is_told_apart_from_a_rate_limit() {
    let ramp = br#"{"type":"error","error":{"type":"rate_limit_error","message":"ramp","details":{"error_code":"ramp_limit_exceeded"}}}"#;
    let rate = br#"{"type":"error","error":{"type":"rate_limit_error","message":"rate"}}"#;
    let signal = RateSignal::default();
    assert_eq!(Throttle::classify(429, &signal, ramp), Some(Throttle::Ramp));
    assert_eq!(Throttle::classify(429, &signal, rate), Some(Throttle::Rate));
}

#[test]
fn openai_429_codes_classify_by_kind() {
    let signal = RateSignal::default();
    let body = |code: &str| {
        format!(r#"{{"error":{{"message":"m","type":"requests","param":null,"code":"{code}"}}}}"#)
    };
    assert_eq!(
        Throttle::classify(429, &signal, body("slow_down").as_bytes()),
        Some(Throttle::Ramp)
    );
    assert_eq!(
        Throttle::classify(429, &signal, body("rate_limit_exceeded").as_bytes()),
        Some(Throttle::Rate)
    );
    for quota in [
        "insufficient_quota",
        "billing_not_active",
        "credit_balance_exhausted",
        "project_spend_limit_reached",
    ] {
        assert_eq!(
            Throttle::classify(429, &signal, body(quota).as_bytes()),
            Some(Throttle::SpendCap),
            "{quota}"
        );
    }
    let typed = br#"{"error":{"message":"m","type":"insufficient_quota","code":null}}"#;
    assert_eq!(
        Throttle::classify(429, &signal, typed),
        Some(Throttle::SpendCap)
    );
}

#[test]
fn a_garbled_429_body_is_a_plain_rate_limit() {
    let signal = RateSignal::default();
    for body in [&b""[..], b"<html>busy</html>", b"{\"error\":"] {
        assert_eq!(Throttle::classify(429, &signal, body), Some(Throttle::Rate));
    }
}

#[test]
fn an_overloaded_provider_is_a_capacity_signal_and_other_statuses_are_not() {
    let signal = RateSignal::default();
    assert_eq!(
        Throttle::classify(529, &signal, b""),
        Some(Throttle::Overloaded)
    );
    assert_eq!(
        Throttle::classify(503, &signal, b""),
        Some(Throttle::Overloaded)
    );
    for status in [200, 400, 401, 500] {
        assert_eq!(Throttle::classify(status, &signal, b""), None, "{status}");
    }
}
