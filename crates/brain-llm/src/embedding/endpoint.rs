//! An operator-declared embedding endpoint.
//!
//! Brain reaches a hosted embedder at a host the operator names. Real
//! deployments do not point at one vendor: an OpenAI-compatible endpoint may
//! be OpenAI itself, a forwarding or rate-limiting proxy in front of it, a
//! gateway, or a vLLM or Ollama process on the same machine. What they have in
//! common is the wire shape, not the host, so the host is configuration and
//! this module is what a configured host becomes once it has been checked.
//!
//! An [`EmbedEndpoint`] is the whole answer to one provider name: where to
//! POST, what model to ask for, how wide a row to expect, how the credential
//! is presented, and which vector space the rows belong to. Resolution is
//! therefore `name -> endpoint`, and the capabilities that only a live call can
//! establish are measured separately — see [`crate::embedding::probe`].
//!
//! ## What this refuses
//!
//! - **A credential over cleartext.** `https` is required, except against a
//!   loopback host, which is the local vLLM and Ollama case.
//! - **A base URL that is not an absolute http(s) URL with a host.**
//! - **A known vendor host named with no path**, which is a base URL missing
//!   the version segment that vendor serves its API under.
//! - **A width the model does not answer in**, for a model this build
//!   describes. A model it does not describe is served at the width declared.
//!
//! Following a redirect is refused too, but that belongs to the transport
//! rather than to the URL: see [`crate::embedding::transport::ReqwestTransport`].

use std::fmt;

/// Hosts a cleartext credential may be sent to.
///
/// Exactly these names and nothing else. A private address is not on the list:
/// `10.x`, `172.16.x` and a `.internal` name all cross a network where a key
/// can be read off the wire, and a deployment that wants one of them wants TLS.
const CLEARTEXT_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "::1"];

/// Widths a model named here answers in.
///
/// A model appears here only when its accepted widths are a closed set. A
/// model absent from the table is served at whatever width the operator
/// declares: an OpenAI-compatible endpoint fronts models this build has never
/// been told about, and a width it cannot describe is not a width it may
/// refuse.
const MODEL_DIMENSIONS: [(&str, &[u32]); 2] = [
    (
        "text-embedding-v4",
        &[2048, 1536, 1024, 768, 512, 256, 128, 64],
    ),
    ("text-embedding-ada-002", &[1536]),
];

/// Suffix of a name that resolves to the loopback by convention.
const CLEARTEXT_HOST_SUFFIX: &str = ".localhost";

/// The path a known vendor serves its API under, by host.
///
/// A base URL is the prefix every request path is appended to whole, so one
/// of these hosts named with no path at all reaches a route the vendor does
/// not serve. Exactly these two hosts: every other host is a proxy, a
/// gateway, an Azure deployment or a local engine, whose path layout belongs
/// to the deployment and is taken verbatim.
const VENDOR_API_ROOTS: [(&str, &str); 2] =
    [("api.anthropic.com", "/v1"), ("api.openai.com", "/v1")];

/// Where a provider wants its credential presented.
///
/// Carried as a header name and a value prefix rather than as a closed set of
/// providers, so an endpoint family that authenticates differently is a value
/// here and not a branch everywhere a request is built. OpenAI-shaped
/// endpoints use [`AuthScheme::BEARER`]; an endpoint wanting `api-key: <key>`
/// is `AuthScheme { header: "api-key", prefix: "" }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuthScheme {
    /// Header the credential travels in.
    pub header: &'static str,
    /// What precedes the credential in that header's value.
    pub prefix: &'static str,
}

impl AuthScheme {
    /// `Authorization: Bearer <key>` — what every OpenAI-shaped endpoint takes.
    pub const BEARER: Self = Self {
        header: "authorization",
        prefix: "Bearer ",
    };

    /// Render `key` into this scheme's header value.
    #[must_use]
    pub fn render(&self, key: &str) -> String {
        let mut value = String::with_capacity(self.prefix.len() + key.len());
        value.push_str(self.prefix);
        value.push_str(key);
        value
    }
}

/// Why a declared endpoint cannot be served.
///
/// Every variant names the provider it belongs to. None carries a credential:
/// nothing here has read one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EndpointError {
    /// `base_url` is not an absolute URL.
    MalformedUrl { provider: String, detail: String },
    /// `base_url` names a scheme that carries no embeddings request.
    UnsupportedScheme { provider: String, scheme: String },
    /// `base_url` has no host to send a request to.
    NoHost { provider: String },
    /// `base_url` is `http://` against a host that is not the loopback, so the
    /// credential would cross the network in cleartext.
    CleartextCredential { provider: String, host: String },
    /// `base_url` names a known vendor host with no path, so it is missing
    /// the version segment that host serves its API under and every request
    /// built from it would reach a route that does not exist.
    MissingApiVersion {
        provider: String,
        base_url: String,
        corrected: String,
    },
    /// `model` is blank.
    Blank { provider: String, field: String },
    /// `dimensions` is a width `model` does not answer in.
    UnsupportedDimensions {
        provider: String,
        model: String,
        dimensions: u32,
        accepted: &'static [u32],
    },
}

impl fmt::Display for EndpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedUrl { provider, detail } => write!(
                f,
                "provider `{provider}`: `base_url` is not an absolute URL: {detail}"
            ),
            Self::UnsupportedScheme { provider, scheme } => write!(
                f,
                "provider `{provider}`: `base_url` uses the `{scheme}` scheme; a provider \
                 endpoint is reached over https, or over http on the loopback"
            ),
            Self::NoHost { provider } => {
                write!(f, "provider `{provider}`: `base_url` names no host")
            }
            Self::CleartextCredential { provider, host } => write!(
                f,
                "provider `{provider}`: `base_url` is http:// against `{host}`, which \
                 would send the provider key across the network in cleartext. \
                 Use https, or one of {} and *{CLEARTEXT_HOST_SUFFIX} for a local engine",
                CLEARTEXT_HOSTS.join(", ")
            ),
            Self::MissingApiVersion {
                provider,
                base_url,
                corrected,
            } => write!(
                f,
                "provider `{provider}`: `base_url` `{base_url}` names an API root with no \
                 version segment, and a request path is appended to this prefix whole. \
                 Register `{corrected}` instead"
            ),
            Self::Blank { provider, field } => {
                write!(f, "provider `{provider}`: `{field}` must not be blank")
            }
            Self::UnsupportedDimensions {
                provider,
                model,
                dimensions,
                accepted,
            } => {
                let accepted = accepted
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(
                    f,
                    "provider `{provider}`: model `{model}` does not answer in \
                     {dimensions} lanes; it serves {accepted}"
                )
            }
        }
    }
}

impl std::error::Error for EndpointError {}

/// A base URL a credential may be sent to, checked.
///
/// Constructing one is the only way to get a URL this crate will send a
/// credential to, so the cleartext and host rules cannot be bypassed by
/// assembling the parts by hand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckedBaseUrl {
    base_url: String,
    host: String,
}

impl CheckedBaseUrl {
    /// Check a credential destination.
    ///
    /// # Errors
    /// Every variant of [`EndpointError`] except `Blank { field: "model" }`.
    pub fn new(provider: &str, base_url: &str) -> Result<Self, EndpointError> {
        let url =
            reqwest::Url::parse(base_url.trim()).map_err(|e| EndpointError::MalformedUrl {
                provider: provider.to_owned(),
                detail: e.to_string(),
            })?;
        let scheme = url.scheme();
        if scheme != "https" && scheme != "http" {
            return Err(EndpointError::UnsupportedScheme {
                provider: provider.to_owned(),
                scheme: scheme.to_owned(),
            });
        }
        let host = url
            .host_str()
            .map(str::to_owned)
            .ok_or_else(|| EndpointError::NoHost {
                provider: provider.to_owned(),
            })?;
        if scheme == "http" && !is_cleartext_host(&host) {
            return Err(EndpointError::CleartextCredential {
                provider: provider.to_owned(),
                host,
            });
        }
        if let Some(corrected) = vendor_api_root(&url) {
            return Err(EndpointError::MissingApiVersion {
                provider: provider.to_owned(),
                base_url: base_url.trim().to_owned(),
                corrected,
            });
        }

        Ok(Self {
            base_url: base_url.trim().trim_end_matches('/').to_owned(),
            host,
        })
    }

    /// The trimmed URL, with trailing slashes removed.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.base_url
    }

    /// The host named by the URL.
    #[must_use]
    pub fn host(&self) -> &str {
        &self.host
    }
}

/// One declared endpoint, checked.
///
/// Constructing one is the only way to get a URL this crate will send a
/// credential to, so the safety rules cannot be bypassed by assembling the
/// parts by hand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbedEndpoint {
    name: String,
    base_url: String,
    host: String,
    model: String,
    dimensions: u32,
}

impl EmbedEndpoint {
    /// Check a declared endpoint.
    ///
    /// `base_url` is the prefix every path is appended to — `.../v1` for an
    /// OpenAI-shaped endpoint — and a trailing slash is dropped so one URL is
    /// produced whichever way an operator wrote it.
    ///
    /// # Errors
    /// Every variant of [`EndpointError`].
    pub fn new(
        name: &str,
        base_url: &str,
        model: &str,
        dimensions: u32,
    ) -> Result<Self, EndpointError> {
        let model = model.trim();
        if model.is_empty() {
            return Err(EndpointError::Blank {
                provider: name.to_owned(),
                field: "model".to_owned(),
            });
        }
        if let Some(accepted) = accepted_dimensions(model) {
            if !accepted.contains(&dimensions) {
                return Err(EndpointError::UnsupportedDimensions {
                    provider: name.to_owned(),
                    model: model.to_owned(),
                    dimensions,
                    accepted,
                });
            }
        }
        let checked_base_url = CheckedBaseUrl::new(name, base_url)?;

        Ok(Self {
            name: name.to_owned(),
            base_url: checked_base_url.as_str().to_owned(),
            host: checked_base_url.host().to_owned(),
            model: model.to_owned(),
            dimensions,
        })
    }

    /// The registry name an operator selects this endpoint by.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The configured prefix, trailing slash removed. A key is bound to this
    /// together with [`Self::name`].
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Host this endpoint is reached at.
    #[must_use]
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Model id asked for, as this endpoint spells it.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Lanes this endpoint is asked to answer in.
    #[must_use]
    pub fn dimensions(&self) -> u32 {
        self.dimensions
    }

    /// Absolute URL of the embeddings endpoint.
    #[must_use]
    pub fn embeddings_url(&self) -> String {
        format!("{}/embeddings", self.base_url)
    }
}

/// Whether a cleartext credential may be sent to `host`.
fn is_cleartext_host(host: &str) -> bool {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    CLEARTEXT_HOSTS.contains(&host) || host.ends_with(CLEARTEXT_HOST_SUFFIX)
}

/// The URL `url` should have been, when it names a known vendor host and no
/// path at all.
///
/// A path of any shape is the deployment's own: another version segment, or a
/// prefix in front of one, is a layout this build does not describe and does
/// not refuse.
fn vendor_api_root(url: &reqwest::Url) -> Option<String> {
    if !url.path().trim_matches('/').is_empty() {
        return None;
    }
    let host = url.host_str()?;
    let root = VENDOR_API_ROOTS
        .iter()
        .find(|(name, _)| *name == host)
        .map(|(_, root)| *root)?;
    let mut corrected = url.clone();
    corrected.set_path(root);
    corrected.set_query(None);
    corrected.set_fragment(None);
    Some(corrected.as_str().trim_end_matches('/').to_owned())
}

/// Widths `model` answers in, for a model this build describes.
///
/// The model id is matched as the endpoint spells it. A proxy exposing a
/// model under another name is a model this build does not describe.
fn accepted_dimensions(model: &str) -> Option<&'static [u32]> {
    MODEL_DIMENSIONS
        .iter()
        .find(|(name, _)| *name == model)
        .map(|(_, widths)| *widths)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn endpoint(base_url: &str) -> Result<EmbedEndpoint, EndpointError> {
        EmbedEndpoint::new("p", base_url, "text-embedding-3-small", 384)
    }

    #[test]
    fn an_https_endpoint_is_accepted_and_keeps_its_path_prefix() {
        let e = endpoint("https://api.betterrate.staging.scalerailabs.com/v1").expect("accepted");
        assert_eq!(
            e.embeddings_url(),
            "https://api.betterrate.staging.scalerailabs.com/v1/embeddings"
        );
        assert_eq!(e.host(), "api.betterrate.staging.scalerailabs.com");
    }

    /// One URL whichever way an operator wrote it: the binding a key is held
    /// to is compared as text, so a trailing slash must not read as a move.
    #[test]
    fn a_trailing_slash_is_not_a_different_endpoint() {
        let bare = endpoint("https://api.openai.com/v1").expect("accepted");
        let slashed = endpoint("https://api.openai.com/v1/").expect("accepted");
        assert_eq!(bare.base_url(), slashed.base_url());
        assert_eq!(bare.embeddings_url(), slashed.embeddings_url());
    }

    /// A key sent over plain http is readable by everything on the path. The
    /// refusal names the host so an operator can see which entry is wrong.
    #[test]
    fn http_to_a_host_that_is_not_the_loopback_is_refused() {
        for base in [
            "http://api.openai.com/v1",
            "http://10.0.0.7:8000/v1",
            "http://172.16.4.2/v1",
            "http://embed.internal/v1",
            "http://127.0.0.2:8000/v1",
            "http://localhost.evil.example/v1",
        ] {
            let err = endpoint(base).expect_err("cleartext must be refused");
            match &err {
                EndpointError::CleartextCredential { host, .. } => {
                    assert!(
                        err.to_string().contains(host),
                        "the refusal must name the host: {err}"
                    );
                }
                other => panic!("{base} must be refused as cleartext, got {other:?}"),
            }
        }
    }

    /// Local vLLM and Ollama development is the whole reason the exception
    /// exists, and it is these names, not "any address that looks private".
    #[test]
    fn http_to_the_loopback_is_allowed() {
        for base in [
            "http://localhost:8000/v1",
            "http://127.0.0.1:11434/v1",
            "http://[::1]:8000/v1",
            "http://vllm.localhost/v1",
        ] {
            assert!(
                endpoint(base).is_ok(),
                "{base} is a local engine and must be allowed"
            );
        }
    }

    #[test]
    fn https_to_the_loopback_is_allowed_too() {
        assert!(endpoint("https://localhost:8000/v1").is_ok());
    }

    #[test]
    fn a_base_url_that_is_not_a_url_is_refused() {
        let err = endpoint("api.openai.com/v1").expect_err("refused");
        assert!(
            matches!(err, EndpointError::MalformedUrl { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn a_scheme_that_carries_no_request_is_refused() {
        for base in ["ftp://api.openai.com/v1", "file:///tmp/embed"] {
            let err = endpoint(base).expect_err("refused");
            assert!(
                matches!(
                    err,
                    EndpointError::UnsupportedScheme { .. } | EndpointError::NoHost { .. }
                ),
                "{base} gave {err:?}"
            );
        }
    }

    #[test]
    fn a_blank_model_is_refused() {
        let err =
            EmbedEndpoint::new("p", "https://api.openai.com/v1", "  ", 384).expect_err("refused");
        assert_eq!(
            err,
            EndpointError::Blank {
                provider: "p".to_owned(),
                field: "model".to_owned()
            }
        );
    }

    #[test]
    fn the_bearer_scheme_renders_the_header_an_openai_endpoint_wants() {
        assert_eq!(AuthScheme::BEARER.header, "authorization");
        assert_eq!(AuthScheme::BEARER.render("sk-test"), "Bearer sk-test");
    }

    /// The scheme is a value so an endpoint family wanting another header is a
    /// different value rather than a branch at every request site.
    #[test]
    fn another_scheme_renders_its_own_header() {
        let scheme = AuthScheme {
            header: "api-key",
            prefix: "",
        };
        assert_eq!(scheme.render("sk-test"), "sk-test");
    }

    /// These refusals reach a log and an operator's terminal. Nothing in this
    /// module has read a credential, and nothing it renders may look like one.
    #[test]
    fn a_refusal_names_the_provider_entry_and_nothing_read() {
        let err = EmbedEndpoint::new(
            "betterrate",
            "http://api.betterrate.staging.scalerailabs.com/v1",
            "text-embedding-3-small",
            384,
        )
        .expect_err("refused");
        let rendered = err.to_string();
        assert!(rendered.contains("betterrate"), "{rendered}");
        assert!(!rendered.contains("sk-"), "{rendered}");
    }

    /// The hosted model the shipped configs declare, at each width it serves.
    #[test]
    fn a_width_the_model_answers_in_is_accepted() {
        for dimensions in [2048, 1536, 1024, 768, 512, 256, 128, 64] {
            assert!(
                EmbedEndpoint::new(
                    "openai",
                    "https://host.example/v1",
                    "text-embedding-v4",
                    dimensions,
                )
                .is_ok(),
                "{dimensions} is a width this model serves"
            );
        }
    }

    /// A width outside the model's set is a typo the startup probe would
    /// otherwise refuse the boot over. The refusal names the value and the
    /// whole set, so the nearest legal width is readable from it.
    #[test]
    fn a_width_the_model_does_not_answer_in_is_refused() {
        for dimensions in [1000, 1, 384, 3072] {
            let err = EmbedEndpoint::new(
                "openai",
                "https://host.example/v1",
                "text-embedding-v4",
                dimensions,
            )
            .expect_err("a width this model does not serve");
            assert!(
                matches!(err, EndpointError::UnsupportedDimensions { .. }),
                "{dimensions} gave {err:?}"
            );
            let rendered = err.to_string();
            assert!(rendered.contains(&dimensions.to_string()), "{rendered}");
            for accepted in [2048, 1536, 1024, 768, 512, 256, 128, 64] {
                assert!(
                    rendered.contains(&accepted.to_string()),
                    "the refusal must name {accepted}: {rendered}"
                );
            }
            assert!(rendered.contains("openai"), "{rendered}");
            assert!(rendered.contains("text-embedding-v4"), "{rendered}");
        }
    }

    /// A model with one width serves that one only.
    #[test]
    fn a_single_width_model_serves_that_width_alone() {
        assert!(EmbedEndpoint::new(
            "openai",
            "https://host.example/v1",
            "text-embedding-ada-002",
            1536
        )
        .is_ok());
        let err = EmbedEndpoint::new(
            "openai",
            "https://host.example/v1",
            "text-embedding-ada-002",
            1024,
        )
        .expect_err("this model answers in 1536 lanes only");
        assert!(
            matches!(err, EndpointError::UnsupportedDimensions { .. }),
            "{err:?}"
        );
    }

    /// An OpenAI-compatible endpoint fronts models this build has never been
    /// told about, and a width it cannot describe is not a width it refuses.
    #[test]
    fn a_model_this_build_does_not_describe_is_served_at_the_width_declared() {
        for model in [
            "text-embedding-3-small",
            "text-embedding-3-large",
            "qwen3-embedding-8b",
            "nomic-embed-text",
            "TEXT-EMBEDDING-V4",
        ] {
            for dimensions in [1000, 1, 384, 4096] {
                assert!(
                    EmbedEndpoint::new("openai", "https://host.example/v1", model, dimensions)
                        .is_ok(),
                    "{model} at {dimensions} is not this build's to refuse"
                );
            }
        }
    }

    /// This refusal reaches a log and an operator's terminal. Nothing here
    /// has read a credential.
    #[test]
    fn a_width_refusal_carries_no_credential() {
        let err = EmbedEndpoint::new(
            "betterrate",
            "https://host.example/v1",
            "text-embedding-v4",
            1000,
        )
        .expect_err("refused");
        assert!(!err.to_string().contains("sk-"), "{err}");
    }

    /// A vendor host serves its API under a version segment, and the base URL
    /// is the whole prefix, so the host on its own addresses no route. The
    /// refusal carries the URL to register instead, because a human reads it.
    #[test]
    fn a_vendor_host_with_no_version_segment_is_refused_naming_the_url_that_works() {
        for (base, corrected) in [
            ("https://api.anthropic.com", "https://api.anthropic.com/v1"),
            ("https://api.anthropic.com/", "https://api.anthropic.com/v1"),
            ("https://api.openai.com", "https://api.openai.com/v1"),
            ("https://api.openai.com/", "https://api.openai.com/v1"),
            (" https://api.openai.com ", "https://api.openai.com/v1"),
        ] {
            let err = CheckedBaseUrl::new("mine", base).expect_err("refused");
            assert!(
                matches!(err, EndpointError::MissingApiVersion { .. }),
                "`{base}` gave {err:?}"
            );
            let rendered = err.to_string();
            assert!(
                rendered.contains(corrected),
                "the refusal must name `{corrected}`: {rendered}"
            );
            assert!(
                rendered.contains("mine"),
                "the refusal must name the entry: {rendered}"
            );
        }
    }

    /// The form every shipped config names passes untouched, and a trailing
    /// slash is still not a different endpoint.
    #[test]
    fn a_vendor_host_carrying_its_version_segment_is_accepted_unchanged() {
        for base in [
            "https://api.anthropic.com/v1",
            "https://api.openai.com/v1",
            "https://api.openai.com/v1/",
        ] {
            let checked = CheckedBaseUrl::new("mine", base).expect("accepted");
            assert_eq!(checked.as_str(), base.trim_end_matches('/'));
        }
    }

    /// A proxy, a gateway, an Azure deployment and a local engine lay their
    /// paths out as they please, and a host that merely reads like a vendor's
    /// is not one.
    #[test]
    fn a_host_this_build_does_not_describe_keeps_whatever_path_it_names() {
        for base in [
            "https://llm.acme.example",
            "https://gateway.acme.example/anthropic",
            "https://acme.openai.azure.com/openai/v1",
            "https://eu.api.openai.com",
            "https://api.anthropic.com.acme.example",
            "http://localhost:8000",
            "http://127.0.0.1:11434/v1",
        ] {
            assert!(
                CheckedBaseUrl::new("mine", base).is_ok(),
                "`{base}` lays out its own paths and must be accepted"
            );
        }
    }
}
