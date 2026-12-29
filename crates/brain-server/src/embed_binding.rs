//! Which endpoint each embedding key was last presented to.
//!
//! A hosted embedder's credential belongs to a host. The deployment's
//! configuration names both — a registry entry's name and its `base_url` — but
//! only the key proves anything, and a key that was issued by one host is not
//! a key the next host should ever see. Editing a `base_url` in place therefore
//! has to invalidate the binding rather than quietly send the old credential
//! somewhere new.
//!
//! Nothing in the configuration can tell that the URL changed, because the
//! configuration is the thing that changed. So the pairing is recorded in the
//! data directory on the boot that first used it, and every later boot is
//! checked against it:
//!
//! | record | configuration | outcome |
//! |---|---|---|
//! | none | anything | recorded; this is the first use |
//! | same host, same key | — | unchanged |
//! | same host, other key | — | recorded; the key was rotated in place |
//! | other host, same key | — | **refused**, naming both hosts |
//! | other host, other key | — | recorded; the operator moved and re-keyed |
//!
//! The record holds no key. It holds a digest, salted by the provider name and
//! a domain tag, which identifies a key across boots and opens nothing.
//!
//! The vector space the arena is bound to is not here: it is the record
//! [`crate::vector_space`] keeps, and it does not move when a key does.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// File under the data directory holding every recorded pairing.
const BINDING_FILE: &str = "embed_provider_binding.toml";

/// Separates this digest's key space from every other use of BLAKE3 here, so a
/// recorded digest proves nothing anywhere else.
const DIGEST_DOMAIN: &[u8] = b"brain embed key binding:";

/// Hex characters of the digest kept. Enough that two keys in one deployment
/// never collide; short enough to read in a file an operator may open.
const DIGEST_HEX_LEN: usize = 16;

/// Every pairing this deployment has recorded, by provider name.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct EmbedBindings {
    #[serde(default)]
    bindings: BTreeMap<String, EmbedBinding>,
}

/// One provider name's pairing.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct EmbedBinding {
    /// The `base_url` the key was presented to.
    pub base_url: String,
    /// Which key that was. Not the key, and not reversible to it.
    pub key_fingerprint: String,
}

/// Why a boot could not establish which endpoint the key belongs to.
#[derive(Debug)]
pub enum BindingError {
    /// The record could not be read or parsed. Carries the path.
    Unreadable { path: PathBuf, detail: String },
    /// The record could not be written. Carries the path.
    Unwritable { path: PathBuf, detail: String },
    /// This key is already bound to another host.
    Moved {
        provider: String,
        bound_to: String,
        configured: String,
    },
}

impl std::fmt::Display for BindingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreadable { path, detail } => write!(
                f,
                "the embedding provider binding at {} could not be read: {detail}",
                path.display()
            ),
            Self::Unwritable { path, detail } => write!(
                f,
                "the embedding provider binding at {} could not be written: {detail}",
                path.display()
            ),
            Self::Moved {
                provider,
                bound_to,
                configured,
            } => write!(
                f,
                "the embedding key for `{provider}` is bound to {bound_to} and \
                 `[embedder.{provider}] base_url` now names {configured}. A key belongs to \
                 the host that issued it, and this one has not changed. Either restore \
                 {bound_to}, or set the key the new host issued in this table's key source."
            ),
        }
    }
}

impl std::error::Error for BindingError {}

/// What a boot's check established.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// Nothing was recorded for this provider; the pairing is now.
    FirstUse,
    /// The same key, at the same host, as last boot.
    Unchanged,
    /// The same host, a different key. The operator rotated it in place.
    KeyRotated,
    /// A different host and a different key. The operator moved and re-keyed.
    Rekeyed,
}

/// Identify `api_key` without storing it.
#[must_use]
pub fn key_fingerprint(provider: &str, api_key: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DIGEST_DOMAIN);
    hasher.update(provider.as_bytes());
    hasher.update(b":");
    hasher.update(api_key.as_bytes());
    hasher.finalize().to_hex()[..DIGEST_HEX_LEN].to_owned()
}

/// Check this boot's provider, host and key against what was recorded, and
/// record the pairing when it is allowed.
///
/// # Errors
/// [`BindingError::Moved`] when the recorded key is being presented to another
/// host; the read and write variants when the record itself cannot be handled.
pub fn bind(
    data_dir: &Path,
    provider: &str,
    base_url: &str,
    api_key: &str,
) -> Result<Bound, BindingError> {
    let path = data_dir.join(BINDING_FILE);
    let mut bindings = read(&path)?;
    let fingerprint = key_fingerprint(provider, api_key);

    let outcome = match bindings.bindings.get(provider) {
        None => Bound::FirstUse,
        Some(recorded) if recorded.base_url == base_url => {
            if recorded.key_fingerprint == fingerprint {
                return Ok(Bound::Unchanged);
            }
            Bound::KeyRotated
        }
        Some(recorded) if recorded.key_fingerprint == fingerprint => {
            return Err(BindingError::Moved {
                provider: provider.to_owned(),
                bound_to: recorded.base_url.clone(),
                configured: base_url.to_owned(),
            })
        }
        Some(_) => Bound::Rekeyed,
    };

    bindings.bindings.insert(
        provider.to_owned(),
        EmbedBinding {
            base_url: base_url.to_owned(),
            key_fingerprint: fingerprint,
        },
    );
    write(&path, &bindings)?;
    Ok(outcome)
}

fn read(path: &Path) -> Result<EmbedBindings, BindingError> {
    match std::fs::read_to_string(path) {
        Ok(text) => toml::from_str(&text).map_err(|e| BindingError::Unreadable {
            path: path.to_owned(),
            detail: e.to_string(),
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(EmbedBindings::default()),
        Err(e) => Err(BindingError::Unreadable {
            path: path.to_owned(),
            detail: e.to_string(),
        }),
    }
}

/// Written through a temporary file and renamed, so a boot interrupted here
/// leaves the previous record rather than a truncated one.
fn write(path: &Path, bindings: &EmbedBindings) -> Result<(), BindingError> {
    let unwritable = |detail: String| BindingError::Unwritable {
        path: path.to_owned(),
        detail,
    };
    let text = toml::to_string_pretty(bindings).map_err(|e| unwritable(e.to_string()))?;
    let temp = path.with_extension("toml.new");
    std::fs::write(&temp, text).map_err(|e| unwritable(e.to_string()))?;
    std::fs::rename(&temp, path).map_err(|e| unwritable(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPENAI: &str = "https://api.openai.com/v1";
    const PROXY: &str = "https://api.betterrate.staging.scalerailabs.com/v1";

    fn dir() -> tempfile::TempDir {
        tempfile::tempdir().expect("a temp dir")
    }

    #[test]
    fn a_first_boot_records_the_pairing() {
        let d = dir();
        assert_eq!(
            bind(d.path(), "openai", OPENAI, "sk-live").expect("recorded"),
            Bound::FirstUse
        );
        assert!(d.path().join(BINDING_FILE).exists());
    }

    #[test]
    fn an_unchanged_deployment_boots() {
        let d = dir();
        bind(d.path(), "openai", OPENAI, "sk-live").expect("recorded");
        assert_eq!(
            bind(d.path(), "openai", OPENAI, "sk-live").expect("unchanged"),
            Bound::Unchanged
        );
    }

    /// The rule the whole module exists for: the key stays, the host changes,
    /// and the old credential must not be sent to the new host.
    #[test]
    fn editing_a_base_url_invalidates_the_binding() {
        let d = dir();
        bind(d.path(), "openai", OPENAI, "sk-live").expect("recorded");
        let err = bind(d.path(), "openai", PROXY, "sk-live").expect_err("refused");
        match &err {
            BindingError::Moved {
                provider,
                bound_to,
                configured,
            } => {
                assert_eq!(provider, "openai");
                assert_eq!(bound_to, OPENAI);
                assert_eq!(configured, PROXY);
            }
            other => panic!("got {other:?}"),
        }
        let rendered = err.to_string();
        assert!(rendered.contains(OPENAI), "{rendered}");
        assert!(rendered.contains(PROXY), "{rendered}");
        assert!(rendered.contains("openai"), "{rendered}");
    }

    /// A refusal must not be sticky in the wrong direction: restoring the host
    /// the key belongs to boots.
    #[test]
    fn a_refused_move_leaves_the_recorded_pairing_intact() {
        let d = dir();
        bind(d.path(), "openai", OPENAI, "sk-live").expect("recorded");
        bind(d.path(), "openai", PROXY, "sk-live").expect_err("refused");
        assert_eq!(
            bind(d.path(), "openai", OPENAI, "sk-live").expect("unchanged"),
            Bound::Unchanged
        );
    }

    /// Moving host is allowed when the key moved too, which is what obtaining
    /// a credential from the new host looks like.
    #[test]
    fn a_new_host_with_a_new_key_is_a_new_binding() {
        let d = dir();
        bind(d.path(), "openai", OPENAI, "sk-live").expect("recorded");
        assert_eq!(
            bind(d.path(), "openai", PROXY, "sk-proxy").expect("rebound"),
            Bound::Rekeyed
        );
        assert_eq!(
            bind(d.path(), "openai", PROXY, "sk-proxy").expect("unchanged"),
            Bound::Unchanged
        );
    }

    /// Rotating a key at the same host is routine and must not be refused.
    #[test]
    fn rotating_the_key_at_the_same_host_is_allowed() {
        let d = dir();
        bind(d.path(), "openai", OPENAI, "sk-old").expect("recorded");
        assert_eq!(
            bind(d.path(), "openai", OPENAI, "sk-new").expect("rotated"),
            Bound::KeyRotated
        );
    }

    /// The binding is per provider name, so a deployment holding two declared
    /// endpoints can switch between them without either invalidating the
    /// other.
    #[test]
    fn two_providers_hold_two_independent_bindings() {
        let d = dir();
        bind(d.path(), "openai", OPENAI, "sk-openai").expect("recorded");
        bind(d.path(), "betterrate", PROXY, "sk-proxy").expect("recorded");
        assert_eq!(
            bind(d.path(), "openai", OPENAI, "sk-openai").expect("unchanged"),
            Bound::Unchanged
        );
        assert_eq!(
            bind(d.path(), "betterrate", PROXY, "sk-proxy").expect("unchanged"),
            Bound::Unchanged
        );
    }

    /// The same key under two provider names is two bindings, because a key is
    /// bound to the pair and not to the host alone.
    #[test]
    fn the_binding_is_to_the_name_as_well_as_the_host() {
        let d = dir();
        bind(d.path(), "openai", OPENAI, "sk-live").expect("recorded");
        assert_eq!(
            bind(d.path(), "mirror", OPENAI, "sk-live").expect("its own first use"),
            Bound::FirstUse
        );
    }

    /// The record is a file an operator may open, and this deployment's
    /// embedding key must not be in it.
    #[test]
    fn the_record_holds_no_key() {
        let d = dir();
        bind(d.path(), "openai", OPENAI, "sk-leaky-value").expect("recorded");
        let text = std::fs::read_to_string(d.path().join(BINDING_FILE)).expect("the record");
        assert!(!text.contains("sk-leaky-value"), "{text}");
        assert!(text.contains(OPENAI), "{text}");
    }

    /// The digest identifies a key within one provider entry and nowhere else,
    /// so a record copied between entries or deployments proves nothing.
    #[test]
    fn a_digest_is_salted_by_the_provider_name() {
        assert_ne!(
            key_fingerprint("openai", "sk-live"),
            key_fingerprint("betterrate", "sk-live")
        );
        assert_eq!(
            key_fingerprint("openai", "sk-live"),
            key_fingerprint("openai", "sk-live")
        );
        assert_ne!(
            key_fingerprint("openai", "sk-live"),
            key_fingerprint("openai", "sk-other")
        );
        assert_eq!(key_fingerprint("openai", "sk-live").len(), DIGEST_HEX_LEN);
    }

    /// A record that cannot be parsed is a refusal rather than a silent reset:
    /// treating it as absent would rebind the key to whatever is configured.
    #[test]
    fn an_unreadable_record_refuses_the_boot() {
        let d = dir();
        std::fs::write(d.path().join(BINDING_FILE), "this is not toml = = =").expect("write");
        let err = bind(d.path(), "openai", OPENAI, "sk-live").expect_err("refused");
        assert!(
            matches!(err, BindingError::Unreadable { .. }),
            "got {err:?}"
        );
    }
}
