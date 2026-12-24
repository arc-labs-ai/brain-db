//! Redacts echoed credentials and request inputs from provider diagnostics.
//! The resulting message is bounded by `MESSAGE_CAP`.

/// A provider diagnostic is relayed to the caller in an error message, so it
/// is held to the wire spec's free-form text cap (§16.9.1).
const MESSAGE_CAP: usize = brain_core::wire_field_caps::FREE_FORM_TEXT_MAX_BYTES;

const REDACTED: &str = "[redacted]";

/// Extract the decoded message from a JSON envelope and use a fixed diagnostic
/// when it has no string message. A body that fails JSON parsing and contains
/// a backslash within the relay cap gets a fixed diagnostic to suppress
/// potentially escaped tenant data. For other plain text, cap the raw
/// bytes at a UTF-8 boundary before lossy decoding and treat an
/// exact-cap body as potentially incomplete. Cap the decoded message at a
/// character boundary, then redact full matches and any cut-off suffix on
/// that final text. Only redaction expansion is capped afterward.
pub fn provider_message(body: &[u8], api_key: &str, inputs: &[&str]) -> String {
    if body.is_empty() {
        return "provider returned an empty error body".into();
    }
    let json = serde_json::from_slice::<serde_json::Value>(body);
    let fallback;
    let (message, raw_was_cut) = match &json {
        Ok(value) => {
            let message = value["error"]["message"]
                .as_str()
                .or_else(|| value["message"].as_str())
                .or_else(|| value["error"].as_str())
                .unwrap_or("provider returned a JSON error without a message");
            (message, false)
        }
        Err(_) => {
            let mut end = body.len().min(MESSAGE_CAP);
            if body[..end].contains(&b'\\') {
                return "provider returned a malformed JSON error".into();
            }
            while end > 0 && body.get(end).is_some_and(|byte| byte & 0xc0 == 0x80) {
                end -= 1;
            }
            fallback = String::from_utf8_lossy(&body[..end]);
            (fallback.as_ref(), body.len() >= MESSAGE_CAP)
        }
    };
    let bound = message.floor_char_boundary(MESSAGE_CAP);
    let was_cut = raw_was_cut || bound < message.len();
    let message = &message[..bound];

    // Mark the ends of all matches in the original text, including overlaps.
    let mut redactions = vec![0; message.len()];
    let mut end = message.len();
    for sensitive in std::iter::once(api_key)
        .chain(inputs.iter().copied())
        .filter(|value| !value.is_empty())
    {
        let mut search_start = 0;
        while let Some(offset) = message[search_start..].find(sensitive) {
            let start = search_start + offset;
            redactions[start] = redactions[start].max(start + sensitive.len());
            search_start = message.ceil_char_boundary(start + 1);
        }
        if was_cut {
            let first_suffix =
                message.ceil_char_boundary(message.len().saturating_sub(sensitive.len() - 1));
            for (offset, _) in message[first_suffix..end.max(first_suffix)].char_indices() {
                let start = first_suffix + offset;
                if sensitive.starts_with(&message[start..]) {
                    end = start;
                    break;
                }
            }
        }
    }

    let mut safe = String::with_capacity(end);
    let mut covered_until = 0;
    for (start, ch) in message[..end].char_indices() {
        if start >= covered_until {
            if redactions[start] > start {
                safe.push_str(REDACTED);
            } else {
                safe.push(ch);
            }
        }
        covered_until = covered_until.max(redactions[start]);
        if safe.len() >= MESSAGE_CAP {
            break;
        }
    }
    safe.truncate(safe.floor_char_boundary(MESSAGE_CAP));
    safe
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relays_and_redacts_a_string_error_field() {
        let body = br#"{"error":"bad input: tenant\ntext"}"#;
        assert_eq!(
            provider_message(body, "", &["tenant\ntext"]),
            "bad input: [redacted]"
        );
    }

    #[test]
    fn an_empty_body_gets_a_provider_neutral_diagnostic() {
        assert_eq!(
            provider_message(b"", "", &[]),
            "provider returned an empty error body"
        );
    }

    #[test]
    fn keeps_the_providers_diagnostic() {
        for body in [
            r#"{"error":{"message":"model not found"}}"#,
            r#"{"message":"model not found"}"#,
        ] {
            assert_eq!(
                provider_message(body.as_bytes(), "", &[]),
                "model not found"
            );
        }
    }

    #[test]
    fn a_large_json_envelope_keeps_its_short_message() {
        let pad = "a".repeat(MESSAGE_CAP * 2);
        let body = format!(r#"{{"error":{{"message":"model not found","param":"{pad}"}}}}"#);
        assert_eq!(
            provider_message(body.as_bytes(), "", &[]),
            "model not found"
        );
    }

    #[test]
    fn a_large_json_envelope_never_leaks_an_escaped_input() {
        let pad = "a".repeat(MESSAGE_CAP * 2);
        let body = format!(
            r#"{{"error":{{"message":"bad input","input":"tenant\ntext","param":"{pad}"}}}}"#
        );
        let out = provider_message(body.as_bytes(), "", &["tenant\ntext"]);
        assert!(!out.contains("tenant"));
    }

    #[test]
    fn a_message_that_fits_keeps_its_last_word() {
        let body = br#"{"error":{"message":"maximum context length is 8192 tokens"}}"#;
        assert_eq!(
            provider_message(body, "sk-proj-abcdefgh", &["send me the report"]),
            "maximum context length is 8192 tokens"
        );
    }

    #[test]
    fn a_plain_text_message_that_fits_keeps_its_last_word_with_multiple_inputs() {
        assert_eq!(
            provider_message(
                b"maximum context length is 8192 tokens",
                "sample-key",
                &[
                    "tokens for this request",
                    "kensington office",
                    "send me the report"
                ],
            ),
            "maximum context length is 8192 tokens"
        );
    }

    #[test]
    fn redacts_all_echoes_after_decoding_json_escapes() {
        let body = br#"{"error":{"message":"Bearer sample-key: tenant\ntext / tenant\ntext"}}"#;
        assert_eq!(
            provider_message(body, "sample-key", &["tenant\ntext", ""]),
            "Bearer [redacted]: [redacted] / [redacted]"
        );
        assert_eq!(
            provider_message(b"abababa!", "aba", &["bab"]),
            "[redacted]!"
        );
    }

    #[test]
    fn redacts_escaped_inputs_across_provider_body_formats() {
        for (input, escaped) in [
            ("tenant\ntext", r"tenant\ntext"),
            ("tenant\"text", r#"tenant\"text"#),
            ("tenant\\text", r"tenant\\text"),
            ("tenant\u{0001}text", r"tenant\u0001text"),
            ("tenantétext", r"tenant\u00e9text"),
        ] {
            let key = "sample-key";
            let no_message = format!(r#"{{"detail":[{{"input":"{escaped}","key":"{key}"}}]}}"#);
            assert_eq!(
                provider_message(no_message.as_bytes(), key, &[input]),
                "provider returned a JSON error without a message"
            );

            let json = format!(r#"{{"message":"bad input {escaped} ({key})"}}"#);
            let plain = format!("bad input {input} ({key})");
            for (body, expected) in [
                (json, "bad input [redacted] ([redacted])"),
                (
                    plain,
                    if input.contains('\\') {
                        "provider returned a malformed JSON error"
                    } else {
                        "bad input [redacted] ([redacted])"
                    },
                ),
            ] {
                assert_eq!(provider_message(body.as_bytes(), key, &[input]), expected);
            }
        }

        assert_eq!(
            provider_message(b"null", "", &[]),
            "provider returned a JSON error without a message"
        );
    }

    #[test]
    fn suppresses_escaped_inputs_in_malformed_json_envelopes() {
        for (input, escaped) in [
            ("tenant\ntext", r"tenant\ntext"),
            ("tenant\"text", r#"tenant\"text"#),
            ("tenant\\text", r"tenant\\text"),
            ("tenant\u{0001}text", r"tenant\u0001text"),
            ("tenantétext", r"tenant\u00e9text"),
            ("tenant/text", r"tenant\/text"),
        ] {
            let truncated = format!(r#"{{"detail":[{{"input":"{escaped}"}}"#);
            for body in [
                format!("{truncated}]}} trailing"),
                format!("\u{feff}{truncated}]}}"),
                truncated,
            ] {
                let message = provider_message(body.as_bytes(), "sample-key", &[input]);
                assert_eq!(message, "provider returned a malformed JSON error");
                assert!(!message.contains("tenant"));
            }
        }
    }

    #[test]
    fn suppresses_an_escape_split_by_the_relay_cap() {
        let padding = ".".repeat(MESSAGE_CAP - r"tenant\".len());
        let body = format!(r"{padding}tenant\ntext");
        let message = provider_message(body.as_bytes(), "sample-key", &["tenant\ntext"]);
        assert_eq!(message, "provider returned a malformed JSON error");
        assert!(!message.contains("tenant"));
    }

    #[test]
    fn drops_sensitive_fragments_split_by_the_cap() {
        let key = "sample-provider-key";
        let input = "tenant-private💬text";
        for sensitive in [key, input] {
            let prefix = ".".repeat(MESSAGE_CAP - sensitive.len() + 5);
            let body = format!("{prefix}{sensitive}");
            assert_eq!(provider_message(body.as_bytes(), key, &[input]), prefix);
        }
    }

    /// The wire spec's free-form text cap (§16.9.1), written out so the test
    /// checks the protocol fact rather than the constant it replaces.
    const SPEC_FREE_FORM_TEXT_BYTES: usize = 4096;

    #[test]
    fn a_relayed_provider_diagnostic_is_held_to_the_wire_free_form_text_cap() {
        let json = format!(r#"{{"error":{{"message":"{}"}}}}"#, "y".repeat(6000));
        assert_eq!(
            provider_message(json.as_bytes(), "", &[]).len(),
            SPEC_FREE_FORM_TEXT_BYTES
        );
        let plain = "z".repeat(SPEC_FREE_FORM_TEXT_BYTES + 1);
        assert_eq!(
            provider_message(plain.as_bytes(), "", &[]).len(),
            SPEC_FREE_FORM_TEXT_BYTES
        );
        let fits = "w".repeat(SPEC_FREE_FORM_TEXT_BYTES);
        assert_eq!(provider_message(fits.as_bytes(), "", &[]), fits);
    }

    #[test]
    fn drops_key_fragments_at_the_raw_cap_after_lossy_decoding() {
        let key = "sample-provider-key";
        let fragment = "sample-";
        let padding = ".".repeat(MESSAGE_CAP - fragment.len() - 1);
        let mut body = vec![0xff];
        body.extend_from_slice(padding.as_bytes());
        body.extend_from_slice(key.as_bytes());

        let expected = format!("�{padding}");
        for length in [MESSAGE_CAP, body.len()] {
            assert_eq!(provider_message(&body[..length], key, &[]), expected);
        }
    }

    #[test]
    fn bounds_plain_text_and_redaction_expansion() {
        let body = vec![b'x'; 1024 * 1024];
        assert_eq!(provider_message(&body, "", &[]).len(), MESSAGE_CAP);
        assert_eq!(
            provider_message(&body[..MESSAGE_CAP * 2], "", &[]).len(),
            MESSAGE_CAP
        );
        assert!(provider_message(&body, "x", &[]).len() <= MESSAGE_CAP);
    }
}

#[cfg(test)]
mod exact_cap_tests;
