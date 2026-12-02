//! RFC 9457 problem details: the one error body every Brain HTTP
//! listener sends.
//!
//! A problem is `{"type":"about:blank","title":<status phrase>,
//! "status":<code>,"detail":<text>}` served as `application/problem+json`.
//! `type` is always `about:blank`, so `title` is the status phrase and
//! `detail` is the only free text. Extension members, when a caller needs
//! one, are string-valued.
//!
//! <https://www.rfc-editor.org/rfc/rfc9457.html>

use bytes::Bytes;
use http::{header, HeaderValue, Response, StatusCode};

use crate::body::{full, ResponseBody};

const MEDIA_TYPE: &str = "application/problem+json";

/// A problem response for `status` with a human-readable `detail`.
#[must_use]
pub fn problem(status: StatusCode, detail: &str) -> Response<ResponseBody> {
    problem_with(status, detail, &[])
}

/// A problem response carrying extension members (`name`, `value`).
#[must_use]
pub fn problem_with(
    status: StatusCode,
    detail: &str,
    extensions: &[(&str, &str)],
) -> Response<ResponseBody> {
    let mut body = format!(
        "{{\"type\":\"about:blank\",\"title\":\"{}\",\"status\":{},\"detail\":\"{}\"",
        json_escape(status.canonical_reason().unwrap_or("Error")),
        status.as_u16(),
        json_escape(detail),
    );
    for (name, value) in extensions {
        body.push_str(&format!(
            ",\"{}\":\"{}\"",
            json_escape(name),
            json_escape(value)
        ));
    }
    body.push_str("}\n");
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, MEDIA_TYPE)
        .body(full(Bytes::from(body)))
        .expect("status and static header always build")
}

/// `405 Method Not Allowed`. `allow` lists the methods the resource
/// supports (`"GET, POST"`); a 405 always names them.
#[must_use]
pub fn method_not_allowed(allow: &str) -> Response<ResponseBody> {
    let mut resp = problem(StatusCode::METHOD_NOT_ALLOWED, "method not allowed");
    resp.headers_mut().insert(
        header::ALLOW,
        HeaderValue::from_str(allow).expect("method tokens are valid header values"),
    );
    resp
}

/// Escape `s` for a JSON string literal: the two structural characters
/// (`"`, `\`) and the control characters JSON forbids unescaped, so an
/// arbitrary error `Display` cannot break the document.
pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;

    async fn text(resp: Response<ResponseBody>) -> String {
        let bytes = resp.into_body().collect().await.expect("body").to_bytes();
        String::from_utf8(bytes.to_vec()).expect("utf8")
    }

    #[test]
    fn json_escape_handles_structural_chars() {
        assert_eq!(json_escape(r#"a"b\c"#), r#"a\"b\\c"#);
        assert_eq!(json_escape("line1\nline2\t"), "line1\\nline2\\t");
        assert_eq!(json_escape("\u{01}"), "\\u0001");
        assert_eq!(json_escape("plain"), "plain");
    }

    #[tokio::test]
    async fn problem_is_rfc9457_about_blank() {
        let resp = problem(StatusCode::NOT_FOUND, "no such route");
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        assert_eq!(resp.headers()[header::CONTENT_TYPE], MEDIA_TYPE);
        assert_eq!(
            text(resp).await,
            "{\"type\":\"about:blank\",\"title\":\"Not Found\",\"status\":404,\
             \"detail\":\"no such route\"}\n"
        );
    }

    #[tokio::test]
    async fn extensions_are_escaped_members() {
        let resp = problem_with(
            StatusCode::NOT_IMPLEMENTED,
            "later",
            &[("deferred_to", "a\"b")],
        );
        assert!(text(resp).await.ends_with(",\"deferred_to\":\"a\\\"b\"}\n"));
    }

    #[test]
    fn method_not_allowed_names_the_allowed_methods() {
        let resp = method_not_allowed("GET, POST");
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(resp.headers()[header::ALLOW], "GET, POST");
    }
}
