//! A bounded verification request against a tenant's installed chat provider.

use std::error::Error;
use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION};
use reqwest::{StatusCode, Url};

use crate::egress::{self, EgressDenied};
use crate::provider_http::{run_on_provider_runtime, ReadIdle, PROVIDER_READ_IDLE};
use crate::CheckedBaseUrl;
use crate::LlmError;

const MODEL_LIST_BODY_LIMIT: usize = 1024 * 1024;

#[derive(serde::Deserialize)]
struct ModelList {
    data: Vec<ListedModel>,
    #[serde(default)]
    has_more: Option<bool>,
}

#[derive(serde::Deserialize)]
struct ListedModel {
    id: String,
}

/// The provider HTTP dialect used by a saved chat credential.
#[derive(Clone, Copy)]
pub enum ChatProbeDialect {
    OpenAi,
    Anthropic,
}

impl ChatProbeDialect {
    fn headers(self, key: &str) -> Result<HeaderMap, reqwest::header::InvalidHeaderValue> {
        let mut headers = HeaderMap::new();
        let (name, mut key) = match self {
            Self::OpenAi => (
                AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {key}"))?,
            ),
            Self::Anthropic => {
                headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
                (
                    reqwest::header::HeaderName::from_static("x-api-key"),
                    HeaderValue::from_str(key)?,
                )
            }
        };
        key.set_sensitive(true);
        headers.insert(name, key);
        Ok(headers)
    }

    fn completion(self, model: &str) -> (&'static str, serde_json::Value) {
        let messages = serde_json::json!([{"role": "user", "content": "ping"}]);
        match self {
            Self::OpenAi => (
                "chat/completions",
                serde_json::json!({
                    "model": model, "messages": messages, "max_completion_tokens": 16
                }),
            ),
            Self::Anthropic => (
                "messages",
                serde_json::json!({"model": model, "messages": messages, "max_tokens": 16}),
            ),
        }
    }
}

/// What an installed credential's provider check established.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CredentialProbeOutcome {
    Ok,
    Unauthorized,
    NotFound,
    Unreachable,
    RefusedByPolicy,
    TlsError,
    Timeout,
    RateLimited,
}

impl CredentialProbeOutcome {
    /// The outcome's wire spelling, for log fields.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Unauthorized => "unauthorized",
            Self::NotFound => "not_found",
            Self::Unreachable => "unreachable",
            Self::RefusedByPolicy => "refused_by_policy",
            Self::TlsError => "tls_error",
            Self::Timeout => "timeout",
            Self::RateLimited => "rate_limited",
        }
    }

    fn from_status(status: StatusCode) -> Self {
        match status.as_u16() {
            200..=299 => Self::Ok,
            300..=399 => Self::RefusedByPolicy,
            401 | 403 => Self::Unauthorized,
            // Providers can report an unknown or unentitled model as a bad request.
            400 | 404 | 405 => Self::NotFound,
            408 | 504 => Self::Timeout,
            429 => Self::RateLimited,
            _ => Self::Unreachable,
        }
    }

    fn from_transport(error: &reqwest::Error) -> Self {
        if error.is_timeout() {
            return Self::Timeout;
        }

        let mut cause: Option<&(dyn Error + 'static)> = Some(error);
        while let Some(error) = cause {
            if error.is::<EgressDenied>() {
                return Self::RefusedByPolicy;
            }
            if error.is::<rustls::Error>() {
                return Self::TlsError;
            }
            // The HTTPS connector wraps handshake failures in io::Error.
            // get_ref retains the wrapped error itself in the chain.
            cause = error
                .downcast_ref::<std::io::Error>()
                .and_then(std::io::Error::get_ref)
                .map(|inner| inner as &dyn Error)
                .or_else(|| error.source());
        }
        Self::Unreachable
    }
}

/// Check the requested model against the provider list. Try one completion
/// when the list is inconclusive or the models route returns 400, 404, or 405.
/// One deadline covers admission and both requests.
pub async fn probe_chat_credential(
    base: CheckedBaseUrl,
    dialect: ChatProbeDialect,
    model: String,
    key: &str,
) -> CredentialProbeOutcome {
    let Ok(headers) = dialect.headers(key) else {
        return CredentialProbeOutcome::Unauthorized;
    };

    let probe = async move {
        let models_url = Url::parse(&format!("{}/models", base.as_str()))
            .map_err(|_| CredentialProbeOutcome::RefusedByPolicy)?;
        let _origin = egress::reserve_origin(&models_url).await;
        let http = egress::client();
        let response = http
            .get(models_url)
            .headers(headers.clone())
            .send()
            .await
            .map_err(|error| CredentialProbeOutcome::from_transport(&error))?;
        let status = response.status();

        if status.is_success() {
            match ReadIdle::new(PROVIDER_READ_IDLE)
                .body(response, MODEL_LIST_BODY_LIMIT)
                .await
            {
                Ok(body) => {
                    if let Ok(list) = serde_json::from_slice::<ModelList>(&body) {
                        if list.data.iter().any(|entry| entry.id == model) {
                            return Ok(CredentialProbeOutcome::Ok);
                        }
                        if list.has_more != Some(true) {
                            return Ok(CredentialProbeOutcome::NotFound);
                        }
                    }
                }
                Err(LlmError::OutputDecodeFailed { .. }) => {
                    // A list that exceeds the body limit cannot establish absence.
                }
                Err(LlmError::Timeout) => return Err(CredentialProbeOutcome::Timeout),
                Err(_) => return Err(CredentialProbeOutcome::Unreachable),
            }
        } else if !matches!(
            status,
            StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
        ) {
            return Ok(CredentialProbeOutcome::from_status(status));
        }

        let (path, body) = dialect.completion(&model);
        let status = http
            .post(format!("{}/{path}", base.as_str()))
            .headers(headers)
            .json(&body)
            .send()
            .await
            .map_err(|error| CredentialProbeOutcome::from_transport(&error))?
            .status();
        Ok(CredentialProbeOutcome::from_status(status))
    };

    match run_on_provider_runtime(
        Duration::from_secs(10),
        probe,
        || CredentialProbeOutcome::Timeout,
        || CredentialProbeOutcome::Unreachable,
        |_| CredentialProbeOutcome::Unreachable,
    )
    .await
    {
        Ok(outcome) | Err(outcome) => outcome,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn connector_policy_refusal_is_distinct_from_a_connection_failure() {
        let client = egress::client_over(egress::EgressPolicy::Hosted);
        let error = client
            .get("https://localhost:1/v1/models")
            .send()
            .await
            .unwrap_err();
        assert_eq!(
            CredentialProbeOutcome::from_transport(&error),
            CredentialProbeOutcome::RefusedByPolicy
        );
    }
}
