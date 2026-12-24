//! Redacts echoed credentials and embedding inputs from provider diagnostics.
//! The resulting message is bounded by `MESSAGE_CAP`.

/// Maximum diagnostic bytes, leaving room for the provider error's display prefix.
const MESSAGE_CAP: usize = 8 * 1024;

const REDACTED: &str = "[redacted]";

/// Preserve a bounded provider diagnostic while removing echoed credentials and
/// embedding inputs, including a trailing fragment cut off by the message limit.
pub fn provider_message(body: &[u8], api_key: &str, inputs: &[&str]) -> String {
    if body.is_empty() {
        return "provider refused the embedding request".into();
    }
    let json = match serde_json::from_slice::<serde_json::Value>(body) {
        Ok(value) => value,
        // A non-JSON body is the provider's plain-text message.
        Err(_) => serde_json::Value::Null,
    };
    let fallback;
    let (message, source_was_cut) = match json["error"]["message"]
        .as_str()
        .or_else(|| json["message"].as_str())
    {
        Some(message) => (message, message.len() > MESSAGE_CAP),
        None => {
            let mut end = body.len().min(MESSAGE_CAP);
            while body.get(end).is_some_and(|byte| byte & 0xc0 == 0x80) && end > 0 {
                end -= 1;
            }
            fallback = String::from_utf8_lossy(&body[..end]);
            (fallback.as_ref(), end < body.len())
        }
    };
    let message = &message[..message.floor_char_boundary(MESSAGE_CAP)];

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
        if source_was_cut {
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
    fn drops_sensitive_fragments_split_by_the_cap() {
        let key = "sample-provider-key";
        let input = "tenant-private💬text";
        for sensitive in [key, input] {
            let prefix = ".".repeat(MESSAGE_CAP - sensitive.len() + 5);
            let body = format!("{prefix}{sensitive}");
            assert_eq!(provider_message(body.as_bytes(), key, &[input]), prefix);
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
