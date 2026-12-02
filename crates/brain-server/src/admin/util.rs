//! Brain-flavoured response helpers for the admin handlers.
//!
//! [`json_response`], [`error_response`], [`unauthorized`] and
//! [`not_implemented`] all return [`Response<ResponseBody>`], suitable
//! for direct use from a handler that satisfies brain-http's `Service`
//! shape. They centralise the `Response::builder()` + content-type
//! boilerplate so individual handlers stay focused on the business
//! logic. [`constant_time_eq`] backs the admin-secret check.

use brain_http::body::{full, ResponseBody};
use brain_http::problem::{problem, problem_with};
use bytes::Bytes;
use http::{header, HeaderValue, Response, StatusCode};

const HDR_JSON: &str = "application/json; charset=utf-8";

/// Wrap a JSON body string in a response with the given status.
pub fn json_response(status: StatusCode, body: String) -> Response<ResponseBody> {
    Response::builder()
        .status(status)
        .header("content-type", HDR_JSON)
        .body(full(Bytes::from(body)))
        .expect("static response always builds")
}

/// RFC 9457 problem response (`application/problem+json`) with `message`
/// as its `detail`. Trailing newlines on `message` are dropped.
pub fn error_response(status: StatusCode, message: &str) -> Response<ResponseBody> {
    problem(status, message.trim_end())
}

/// Uniform `401 Unauthorized` response for admin requests that fail the
/// operator admin-secret check. Carries the `Bearer` challenge.
pub fn unauthorized() -> Response<ResponseBody> {
    let mut resp = problem(
        StatusCode::UNAUTHORIZED,
        "admin requests require Authorization: Bearer <admin token>",
    );
    resp.headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    resp
}

/// Constant-time byte-slice equality. Returns `false` immediately on a
/// length mismatch (the only timing signal it leaks is the secret length,
/// which is not sensitive for a bearer token).
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Uniform `501 Not Implemented` problem. Returned by
/// `GET /v1/spaces`, `GET /v1/spaces/{id}`, `POST`/`DELETE /v1/shards*`,
/// `POST /v1/diagnostics/profile`, and `POST /v1/config` for any key
/// other than `monitoring.logging.level`.
///
/// `deferred_to` names the phase that delivers the feature; it travels as
/// an extension member next to `detail`.
pub fn not_implemented(deferred_to: &str, detail: &str) -> Response<ResponseBody> {
    problem_with(
        StatusCode::NOT_IMPLEMENTED,
        detail,
        &[("deferred_to", deferred_to)],
    )
}
