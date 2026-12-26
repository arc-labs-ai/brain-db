//! RFC 9457 problem details: the one error body every Brain HTTP
//! listener sends.
//!
//! A problem is `{"type":"about:blank","title":<status phrase>,
//! "status":<code>,"detail":<text>}` served as `application/problem+json`.
//! Registered request refusals also identify the problem type, request path
//! and trace ID. Validation failures carry field errors.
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
    render("about:blank", status, detail, extensions, None)
}

fn render(
    kind: &str,
    status: StatusCode,
    detail: &str,
    extensions: &[(&str, &str)],
    field_error: Option<(&str, &str, &str)>,
) -> Response<ResponseBody> {
    let mut body = format!(
        "{{\"type\":\"{kind}\",\"title\":\"{}\",\"status\":{},\"detail\":\"{}\"",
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
    if let Some((field, code, message)) = field_error {
        body.push_str(&format!(
            ",\"errors\":[{{\"field\":\"{}\",\"code\":\"{}\",\"message\":\"{}\"}}]",
            json_escape(field),
            json_escape(code),
            json_escape(message),
        ));
    }
    body.push_str("}\n");
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, MEDIA_TYPE)
        .body(full(Bytes::from(body)))
        .expect("status and static header always build")
}

/// Registered refusals at the HTTP request boundary.
#[derive(Debug)]
pub enum RequestProblem<'a> {
    /// The request body could not be parsed as JSON.
    Malformed,
    /// A parsed request failed field validation.
    ValidationFailed {
        /// Path to the invalid field.
        field: std::borrow::Cow<'a, str>,
        /// Machine-readable field error code.
        code: &'a str,
        /// Caller-safe explanation of the field requirement.
        message: &'a str,
    },
    /// The request has no Authorization header.
    MissingKey {
        /// Caller-safe explanation of the missing credentials.
        detail: &'a str,
    },
    /// The request's credentials cannot authenticate it.
    InvalidKey {
        /// Caller-safe explanation of the rejected credentials.
        detail: &'a str,
    },
    /// The requested path has no registered route.
    NotFound,
    /// The route does not support the requested method.
    MethodNotAllowed {
        /// Methods supported by the route, as an Allow header value.
        allow: &'a str,
    },
}

impl RequestProblem<'_> {
    /// Render the refusal for the request path and its correlation value.
    #[must_use]
    pub fn response(self, path: &str, request_id: &str) -> Response<ResponseBody> {
        let (status, code, detail) = match self {
            Self::MissingKey { detail } => (StatusCode::UNAUTHORIZED, "auth.missing_key", detail),
            Self::InvalidKey { detail } => (StatusCode::UNAUTHORIZED, "auth.invalid_key", detail),
            Self::Malformed => (
                StatusCode::BAD_REQUEST,
                "request.malformed",
                "invalid JSON body",
            ),
            Self::ValidationFailed { .. } => (
                StatusCode::UNPROCESSABLE_ENTITY,
                "validation.failed",
                "request validation failed",
            ),
            Self::NotFound => (StatusCode::NOT_FOUND, "resource.not_found", "no such route"),
            Self::MethodNotAllowed { .. } => (
                StatusCode::METHOD_NOT_ALLOWED,
                "request.method_not_allowed",
                "method not allowed",
            ),
        };
        let kind = format!(
            "https://errors.arc-labs.ai/{}",
            code.replace('.', "/").replace('_', "-")
        );
        let field_error = match &self {
            Self::ValidationFailed {
                field,
                code,
                message,
            } => Some((field.as_ref(), *code, *message)),
            _ => None,
        };
        let mut response = render(
            &kind,
            status,
            detail,
            &[("code", code), ("instance", path), ("trace_id", request_id)],
            field_error,
        );
        match self {
            Self::MissingKey { .. } | Self::InvalidKey { .. } => {
                response
                    .headers_mut()
                    .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            }
            Self::MethodNotAllowed { allow } => set_allow(&mut response, allow),
            Self::NotFound | Self::Malformed | Self::ValidationFailed { .. } => {}
        }
        response
    }
}

/// `405 Method Not Allowed`. `allow` lists the methods the resource
/// supports (`"GET, POST"`); a 405 always names them.
#[must_use]
pub fn method_not_allowed(allow: &str) -> Response<ResponseBody> {
    let mut resp = problem(StatusCode::METHOD_NOT_ALLOWED, "method not allowed");
    set_allow(&mut resp, allow);
    resp
}

fn set_allow(resp: &mut Response<ResponseBody>, allow: &str) {
    resp.headers_mut().insert(
        header::ALLOW,
        HeaderValue::from_str(allow).expect("method tokens are valid header values"),
    );
}

/// Escape `s` for a JSON string literal: the two structural characters
/// (`"`, `\`) and the control characters JSON forbids unescaped, so an
/// arbitrary error `Display` cannot break the document.
fn json_escape(s: &str) -> String {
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
