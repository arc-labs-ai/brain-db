//! `POST /v1/extract/backfill` — put memories of one exact space back on its
//! derivation queue.
//!
//! The space is named by `?namespace=<name>&space=<32 hex>`, both required.
//! Exactly one selector names the memories:
//!
//! - `?memory=<128-bit MemoryId u128>` — one memory of the space.
//! - `?since=<unix_nanos>` — every memory of the space created at or after
//!   `since`.
//! - `?all` — every memory of the space.
//!
//! Only an active memory with no committed derivation is queued; a forgotten
//! or already-derived memory is counted as skipped. A requeue that adds a
//! queue row commits through the space's WAL before it answers, and every
//! requeue that leaves a memory queued marks the space pending derivation.
//!
//! The handler fans the request out to every shard; the shard that holds the
//! space answers, every other answers not found. The reply is
//!
//! ```json
//! {"enqueued": <u64>, "skipped": <u64>, "shards": <usize>}
//! ```
//!
//! where `enqueued` counts the selected memories on the queue afterwards.
//!
//! Status codes:
//! - `200 OK` — the space was found and requeued.
//! - `207 Multi-Status` — found and requeued, but another shard errored; the
//!   body carries a top-level `"errors"` array.
//! - `400 Bad Request` — missing or malformed selector, namespace or space.
//! - `404 Not Found` — the namespace, the space, or the `?memory` id is not
//!   held, indistinguishably.
//! - `500` — every shard errored.

use std::sync::Arc;

use brain_http::body::ResponseBody;
use brain_protocol::BackfillSelector;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;
use tracing::warn;

use crate::admin::util::{error_response, json_response, space_selector};
use crate::admin::AdminState;
use crate::shard::SpaceRequeueOutcome;

pub async fn handle(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let query_str = req.uri().query().unwrap_or("").to_owned();
    let selector = match parse_selector(&query_str) {
        Ok(s) => s,
        Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &format!("{msg}\n"))),
    };
    let (namespace, space) = match space_selector(&query_str) {
        Ok(selected) => selected,
        Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &format!("{msg}\n"))),
    };

    let mut found: Option<(u64, u64)> = None;
    let mut answered: usize = 0;
    let mut shard_errors: Vec<String> = Vec::new();
    for (idx, shard) in state.shards.iter().enumerate() {
        match shard
            .extract_backfill(namespace.clone(), space, selector.clone())
            .await
        {
            Ok(SpaceRequeueOutcome::Requeued(report)) => {
                answered += 1;
                let (queued, skipped) = found.unwrap_or_default();
                found = Some((
                    queued.saturating_add(report.queued),
                    skipped.saturating_add(report.skipped),
                ));
            }
            Ok(SpaceRequeueOutcome::NotFound) => answered += 1,
            Err(e) => {
                warn!(shard = idx, error = %e, "extract_backfill failed");
                shard_errors.push(format!("shard {idx}: {e}"));
            }
        }
    }

    if answered == 0 {
        return Ok(error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "extraction backfill failed\n",
        ));
    }
    let Some((enqueued, skipped)) = found else {
        // A shard that errored may hold the space; report the failure rather
        // than a possibly wrong 404.
        if !shard_errors.is_empty() {
            return Ok(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "extraction backfill failed\n",
            ));
        }
        return Ok(error_response(
            StatusCode::NOT_FOUND,
            "no such space or memory\n",
        ));
    };
    let status = if shard_errors.is_empty() {
        StatusCode::OK
    } else {
        StatusCode::MULTI_STATUS
    };
    let body = backfill_body_json(enqueued, skipped, state.shards.len(), &shard_errors);
    Ok(json_response(status, body))
}

/// Render the full backfill response body: the summed `enqueued` +
/// `skipped` counts, the shard count, and — only when the fan-out was
/// partial — a top-level `"errors"` array of the shards whose backfill was
/// rejected. A clean all-shards fan-out renders no `errors` key.
fn backfill_body_json(
    enqueued: u64,
    skipped: u64,
    shard_count: usize,
    shard_errors: &[String],
) -> String {
    let mut body =
        format!("{{\"enqueued\":{enqueued},\"skipped\":{skipped},\"shards\":{shard_count}");
    if !shard_errors.is_empty() {
        body.push_str(",\"errors\":");
        body.push_str(&errors_array_json(shard_errors));
    }
    body.push_str("}\n");
    body
}

/// Render `["shard i: …", …]`, JSON-escaping each message so an error's
/// `Display` can never break out of the string and corrupt the document.
fn errors_array_json(errors: &[String]) -> String {
    let items: Vec<String> = errors.iter().map(|e| json_string(e)).collect();
    format!("[{}]", items.join(","))
}

/// Minimal JSON string escaping (the two mandatory escapes plus control
/// characters). Kept local so per-shard error text is always emitted safely.
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                write!(&mut out, "\\u{:04x}", c as u32).expect("string write into String");
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Pull exactly one selector spec out of the query string. The three
/// forms are exclusive — passing two raises `400 Bad Request`.
fn parse_selector(query: &str) -> Result<BackfillSelector, String> {
    let mut memory: Option<&str> = None;
    let mut since: Option<&str> = None;
    let mut all = false;

    for kv in query.split('&').filter(|s| !s.is_empty()) {
        if let Some(rest) = kv.strip_prefix("memory=") {
            memory = Some(rest);
        } else if let Some(rest) = kv.strip_prefix("since=") {
            since = Some(rest);
        // protocol-token: admin query parameter
        } else if kv == "all" || kv == "all=" || kv == "all=true" {
            all = true;
        }
    }

    let present = [memory.is_some(), since.is_some(), all]
        .into_iter()
        .filter(|b| *b)
        .count();
    if present == 0 {
        return Err("missing selector; pass ?memory=<id>, ?since=<unix_nanos>, or ?all".into());
    }
    if present > 1 {
        return Err("conflicting selectors; pass exactly one of memory, since, all".into());
    }

    if let Some(m) = memory {
        let id: u128 = m
            .parse::<u128>()
            .map_err(|e| format!("invalid memory id `{m}`: {e}"))?;
        return Ok(BackfillSelector::Memory(id));
    }
    if let Some(s) = since {
        let ts: u64 = s
            .parse::<u64>()
            .map_err(|e| format!("invalid since `{s}`: {e}"))?;
        return Ok(BackfillSelector::Since {
            since_unix_nanos: ts,
        });
    }
    Ok(BackfillSelector::All)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespace_and_space_are_not_selectors() {
        assert!(parse_selector("namespace=acme").is_err());
        assert!(parse_selector("space=000102030405060708090a0b0c0d0e0f").is_err());
    }

    #[test]
    fn parse_selector_memory() {
        let s = parse_selector("memory=42").unwrap();
        assert!(matches!(s, BackfillSelector::Memory(42)));
    }

    #[test]
    fn parse_selector_since() {
        let s = parse_selector("since=1700000000000000000").unwrap();
        assert!(matches!(
            s,
            BackfillSelector::Since {
                since_unix_nanos: 1_700_000_000_000_000_000
            }
        ));
    }

    #[test]
    fn parse_selector_all_forms() {
        for form in ["all", "all=", "all=true"] {
            let s = parse_selector(form).unwrap();
            assert!(matches!(s, BackfillSelector::All));
        }
    }

    #[test]
    fn parse_selector_requires_exactly_one() {
        assert!(parse_selector("").is_err());
        assert!(parse_selector("memory=1&since=2").is_err());
        assert!(parse_selector("memory=1&all").is_err());
    }

    #[test]
    fn parse_selector_rejects_garbage_numbers() {
        assert!(parse_selector("memory=abc").is_err());
        assert!(parse_selector("since=xx").is_err());
    }

    #[test]
    fn backfill_body_surfaces_partial_shard_errors() {
        // The specific defect: a fan-out that some shards accept and one
        // rejects must NOT render as a clean success. The rejected shard's
        // message has to appear in a top-level "errors" array so the
        // handler can return 207 instead of a silent 200.
        let shard_errors = vec!["shard 1: worker mailbox closed".to_owned()];
        let body = backfill_body_json(9, 2, 2, &shard_errors);

        assert!(body.contains("\"enqueued\":9"), "{body}");
        assert!(body.contains("\"skipped\":2"), "{body}");
        assert!(body.contains("\"shards\":2"), "{body}");
        // The rejected shard is surfaced, not swallowed.
        assert!(
            body.contains("\"errors\":[\"shard 1: worker mailbox closed\"]"),
            "partial failure must surface the rejected shard: {body}"
        );
    }

    #[test]
    fn backfill_body_errors_are_json_escaped() {
        // A raw error Display carrying a quote or backslash must not break
        // out of the JSON string.
        let shard_errors = vec!["shard 1: bad \"key\"\\path".to_owned()];
        let body = backfill_body_json(0, 0, 2, &shard_errors);
        assert!(
            body.contains(r#"["shard 1: bad \"key\"\\path"]"#),
            "error text must be JSON-escaped: {body}"
        );
    }

    #[test]
    fn backfill_body_omits_errors_key_when_clean() {
        // A clean all-shards fan-out stays a plain success body — no errors
        // key, so 200 OK stays semantically accurate.
        let body = backfill_body_json(5, 1, 3, &[]);
        assert!(
            !body.contains("\"errors\""),
            "no errors key when clean: {body}"
        );
        assert!(body.contains("\"shards\":3"), "{body}");
    }
}
