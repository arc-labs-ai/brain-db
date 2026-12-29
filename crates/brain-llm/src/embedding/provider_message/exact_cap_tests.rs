use super::{provider_message, MESSAGE_CAP};

/// A plain-text body exactly at the relay cap may have been cut there, so a
/// trailing prefix of the API key is dropped as a cut-off fragment.
#[test]
fn a_plain_body_exactly_at_the_cap_drops_a_trailing_key_prefix() {
    let key = "sample-provider-key";
    let fragment = "sample-";
    let padding = ".".repeat(MESSAGE_CAP - fragment.len());
    let body = format!("{padding}{fragment}");
    assert_eq!(body.len(), MESSAGE_CAP);

    assert_eq!(provider_message(body.as_bytes(), key, &[]), padding);
}

/// A plain-text body shorter than the cap is complete: text that merely looks
/// like the start of the key is relayed as written.
#[test]
fn a_plain_body_below_the_cap_keeps_its_trailing_text() {
    let key = "sample-provider-key";
    let body = format!("{}sample-", ".".repeat(16));

    assert_eq!(provider_message(body.as_bytes(), key, &[]), body);
}
