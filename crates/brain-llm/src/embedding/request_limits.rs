//! Operator overrides of what one embedding request may carry, per endpoint
//! and model.
//!
//! A provider client states its host's documented limits
//! ([`crate::embedding::OPENAI_REQUEST_LIMITS`]); a proxy, gateway or local
//! engine that accepts other limits is named here, and the named limits
//! replace the documented ones for every key on that endpoint and model.

use std::collections::BTreeMap;
use std::num::{NonZeroU64, NonZeroUsize};

use brain_embed::BatchLimits;
use serde::{Deserialize, Serialize};

/// One endpoint and model's limits; a limit left out keeps the provider's.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RequestLimitOverride {
    /// The most inputs one request may carry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inputs: Option<NonZeroUsize>,
    /// The most tokens one request may carry, summed across its inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<NonZeroU64>,
}

impl RequestLimitOverride {
    /// `documented`, with every limit this override names replaced.
    #[must_use]
    pub fn applied_to(self, documented: BatchLimits) -> BatchLimits {
        BatchLimits::new(
            self.inputs.unwrap_or(documented.inputs()),
            self.tokens.unwrap_or(documented.tokens()),
        )
    }
}

/// `[llm.embed_request_limits."<endpoint>"."<model>"]` with `inputs` and
/// `tokens`. An endpoint matches with or without a trailing slash.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct EmbedRequestLimits(BTreeMap<String, BTreeMap<String, RequestLimitOverride>>);

impl EmbedRequestLimits {
    /// These overrides, with `endpoint` and `model` held to `limits`.
    #[must_use]
    pub fn with(mut self, endpoint: &str, model: &str, limits: RequestLimitOverride) -> Self {
        self.0
            .entry(endpoint.to_owned())
            .or_default()
            .insert(model.to_owned(), limits);
        self
    }

    /// What one request on `endpoint` and `model` may carry: `documented`,
    /// with the operator's override applied when one is configured.
    #[must_use]
    pub fn limits(&self, endpoint: &str, model: &str, documented: BatchLimits) -> BatchLimits {
        let endpoint = endpoint.trim_end_matches('/');
        self.0
            .iter()
            .filter(|(listed, _)| listed.trim_end_matches('/') == endpoint)
            .find_map(|(_, models)| models.get(model).copied())
            .map_or(documented, |configured| configured.applied_to(documented))
    }

    /// Every configured override as (endpoint, model, override).
    pub fn entries(&self) -> impl Iterator<Item = (&str, &str, RequestLimitOverride)> {
        self.0.iter().flat_map(|(endpoint, models)| {
            models
                .iter()
                .map(move |(model, limits)| (endpoint.as_str(), model.as_str(), *limits))
        })
    }

    pub fn is_empty(&self) -> bool {
        self.0.values().all(BTreeMap::is_empty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::OPENAI_REQUEST_LIMITS;

    #[test]
    fn an_endpoint_without_an_override_keeps_the_documented_limits() {
        let limits = EmbedRequestLimits::default().limits(
            "https://api.openai.com/v1",
            "text-embedding-3-small",
            OPENAI_REQUEST_LIMITS,
        );
        assert_eq!(limits, OPENAI_REQUEST_LIMITS);
        assert_eq!(limits.inputs().get(), 2048);
        assert_eq!(limits.tokens().get(), 300_000);
    }

    #[test]
    fn an_override_replaces_only_the_limits_it_names() {
        let table: EmbedRequestLimits =
            serde_json::from_str(r#"{"http://127.0.0.1:8000/v1": {"bge-m3": {"inputs": 64}}}"#)
                .expect("an override parses");
        let limits = table.limits("http://127.0.0.1:8000/v1/", "bge-m3", OPENAI_REQUEST_LIMITS);
        assert_eq!(limits.inputs().get(), 64);
        assert_eq!(limits.tokens(), OPENAI_REQUEST_LIMITS.tokens());
        assert_eq!(
            table.limits("http://127.0.0.1:8000/v1", "other", OPENAI_REQUEST_LIMITS),
            OPENAI_REQUEST_LIMITS
        );
        assert!(serde_json::from_str::<EmbedRequestLimits>(
            r#"{"http://127.0.0.1:8000/v1": {"bge-m3": {"inputs": 0}}}"#
        )
        .is_err());
    }
}
