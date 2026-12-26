//! Shared query-string parsers for admin handlers: `?shard=N`
//! (required and optional forms), `?key=…` and `?value=…`.

use std::ops::Range;

use brain_http::body::ResponseBody;
use http::{Response, StatusCode};

use super::util::error_response;

/// Parse `?shard=N` from a URI query string. Returns `0` when the
/// query is empty or has no `shard=` parameter, for handlers that
/// always target a specific shard (snapshot, rebuild, debug-snapshot).
pub fn shard_required(query: &str) -> Result<usize, String> {
    if query.is_empty() {
        return Ok(0);
    }
    for kv in query.split('&') {
        if let Some(rest) = kv.strip_prefix("shard=") {
            return rest
                .parse::<usize>()
                .map_err(|e| format!("invalid shard: {e}"));
        }
    }
    Ok(0)
}

/// Parse `?shard=N` returning `None` when the query is empty or has
/// no `shard=` parameter.
pub fn shard_optional(query: &str) -> Result<Option<usize>, String> {
    if query.is_empty() {
        return Ok(None);
    }
    for kv in query.split('&') {
        if let Some(rest) = kv.strip_prefix("shard=") {
            return rest
                .parse::<usize>()
                .map(Some)
                .map_err(|e| format!("invalid shard: {e}"));
        }
    }
    Ok(None)
}

#[derive(Debug)]
pub struct ShardOutOfRange;

impl ShardOutOfRange {
    pub fn into_response(self) -> Response<ResponseBody> {
        error_response(StatusCode::NOT_FOUND, "shard out of range\n")
    }
}

/// Select one loaded shard or every shard when the filter is absent.
pub fn shard_range(
    filter: Option<usize>,
    shard_count: usize,
) -> Result<Range<usize>, ShardOutOfRange> {
    match filter {
        Some(id) if id >= shard_count => Err(ShardOutOfRange),
        Some(id) => Ok(id..id + 1),
        None => Ok(0..shard_count),
    }
}

/// Parse `?key=dotted.path` returning `None` if absent or empty.
/// Used by the config read and set handlers.
pub fn config_key(query: &str) -> Option<&str> {
    if query.is_empty() {
        return None;
    }
    for kv in query.split('&') {
        if let Some(rest) = kv.strip_prefix("key=") {
            if rest.is_empty() {
                return None;
            }
            return Some(rest);
        }
    }
    None
}

/// Parse `?value=…` returning `None` if absent or empty. Used by the
/// config-set handler for live overrides. Returns the raw query substring
/// after `value=` up to the next `&`, including `=` and `,` in `EnvFilter`
/// directives.
pub fn config_value(query: &str) -> Option<&str> {
    if query.is_empty() {
        return None;
    }
    for kv in query.split('&') {
        if let Some(rest) = kv.strip_prefix("value=") {
            if rest.is_empty() {
                return None;
            }
            return Some(rest);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_required_defaults_to_zero() {
        assert_eq!(shard_required("").unwrap(), 0);
        assert_eq!(shard_required("other=1").unwrap(), 0);
    }

    #[test]
    fn shard_required_explicit() {
        assert_eq!(shard_required("shard=3").unwrap(), 3);
        assert_eq!(shard_required("other=1&shard=7").unwrap(), 7);
        assert_eq!(shard_required("duration_secs=30&shard=5").unwrap(), 5);
    }

    #[test]
    fn shard_required_rejects_garbage() {
        assert!(shard_required("shard=abc").is_err());
    }

    #[test]
    fn shard_optional_returns_none_when_absent() {
        assert_eq!(shard_optional("").unwrap(), None);
        assert_eq!(shard_optional("other=1").unwrap(), None);
    }

    #[test]
    fn shard_optional_extracts() {
        assert_eq!(shard_optional("shard=2").unwrap(), Some(2));
    }

    #[test]
    fn shard_optional_rejects_garbage() {
        assert!(shard_optional("shard=abc").is_err());
    }

    #[test]
    fn selects_only_existing_shards() {
        let select = |query| shard_range(shard_optional(query).unwrap(), 4);

        assert_eq!(select("").unwrap(), 0..4);
        assert_eq!(select("shard=0").unwrap(), 0..1);
        assert_eq!(select("shard=3").unwrap(), 3..4);
        for query in ["shard=4", "shard=99"] {
            let failure = select(query).unwrap_err();
            assert_eq!(failure.into_response().status(), StatusCode::NOT_FOUND);
        }
    }

    #[test]
    fn config_key_extracts_dotted() {
        assert_eq!(config_key(""), None);
        assert_eq!(
            config_key("key=workers.decay.interval"),
            Some("workers.decay.interval")
        );
        assert_eq!(config_key("other=1"), None);
        assert_eq!(config_key("key="), None);
    }

    #[test]
    fn config_value_extracts() {
        assert_eq!(config_value(""), None);
        assert_eq!(
            config_value("key=monitoring.logging.level&value=debug"),
            Some("debug")
        );
        // EnvFilter directive with `=` after the value= prefix survives.
        assert_eq!(
            config_value("key=monitoring.logging.level&value=brain=trace,info"),
            Some("brain=trace,info")
        );
        assert_eq!(config_value("key=x"), None);
        assert_eq!(config_value("value="), None);
    }
}
