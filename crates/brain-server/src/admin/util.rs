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

/// `501 Not Implemented` problem for a direct config override of a key fixed
/// at boot.
///
/// The `deferred_to` extension reports `restart-required` alongside `detail`.
pub fn not_implemented(deferred_to: &str, detail: &str) -> Response<ResponseBody> {
    problem_with(
        StatusCode::NOT_IMPLEMENTED,
        detail,
        &[("deferred_to", deferred_to)],
    )
}

/// The exact space an admin memory operation names: `namespace=<name>` and
/// `space=<32 hex>` in the query string. Both are required; there is no
/// namespace-wide form.
///
/// # Errors
/// A message naming the missing or malformed parameter.
pub fn space_selector(query: &str) -> Result<(String, brain_core::SpaceId), String> {
    let param = |name: &str| {
        query
            .split('&')
            .filter(|part| !part.is_empty())
            .find_map(|kv| kv.strip_prefix(name)?.strip_prefix('='))
    };
    let namespace = match param("namespace") {
        Some(namespace) if !namespace.is_empty() => namespace.to_owned(),
        _ => return Err("missing namespace; pass ?namespace=<name>&space=<32 hex>".into()),
    };
    let Some(space) = param("space") else {
        return Err("missing space; pass ?namespace=<name>&space=<32 hex>".into());
    };
    if space.len() != 32 || !space.is_ascii() {
        return Err(format!(
            "invalid space `{space}`: expected 32 hex characters"
        ));
    }
    let mut bytes = [0u8; 16];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&space[index * 2..index * 2 + 2], 16)
            .map_err(|_| format!("invalid space `{space}`: expected 32 hex characters"))?;
    }
    Ok((namespace, brain_core::SpaceId::from(bytes)))
}

#[cfg(test)]
mod space_selector_tests {
    use super::space_selector;

    #[test]
    fn space_selector_requires_namespace_and_hex_space() {
        let space = "000102030405060708090a0b0c0d0e0f";
        let (namespace, parsed) =
            space_selector(&format!("all&namespace=acme&space={space}")).unwrap();
        assert_eq!(namespace, "acme");
        assert_eq!(
            <[u8; 16]>::from(parsed),
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        assert!(space_selector(&format!("space={space}")).is_err());
        assert!(space_selector("namespace=acme").is_err());
        assert!(space_selector(&format!("namespace=&space={space}")).is_err());
        assert!(space_selector("namespace=acme&space=0011").is_err());
        assert!(space_selector("namespace=acme&space=zz0102030405060708090a0b0c0d0e0f").is_err());
    }
}
