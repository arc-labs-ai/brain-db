//! Integration tests for `brain-server::config`.
//!
//! Tests round-trip the real `config/dev.toml`, exercise validation rules,
//! and exercise env overrides. Env overrides are tested with the explicit
//! `load_with_env(map)` form so we don't mutate the global process env.

use std::collections::HashMap;
use std::path::PathBuf;

use brain_server::{config, resolve_config_path};

use config::{Config, ConfigError, EmbedderConfig, LoggingConfig};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Path to the workspace's checked-in `config/dev.toml`. Resolved from the
/// crate manifest dir so the test is location-stable.
fn dev_toml_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("config")
        .join("dev.toml")
}

fn docker_toml_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("config")
        .join("docker.toml")
}

/// Write a TOML snippet to a temp file and return the path. The caller keeps
/// the `tempfile::TempDir` alive for the lifetime of the test.
fn write_tmp(dir: &tempfile::TempDir, contents: &str) -> PathBuf {
    let p = dir.path().join("test.toml");
    std::fs::write(&p, contents).expect("write temp config");
    p
}

const MINIMAL_CONFIG: &str = r#"
[server]
listen_addr = "127.0.0.1:9090"
metrics_addr = "127.0.0.1:9091"
admin_addr   = "127.0.0.1:9092"

[storage]
data_dir = "./data"
shard_count = 4

[shard]
arena_capacity_bytes  = "1GiB"
wal_segment_size_bytes = "256MiB"

[hnsw]
m = 16
ef_construction = 200
ef_search = 64

[embedder]
kind = "openai"
base_url = "https://api.openai.com/v1"
model = "text-embedding-3-small"
key_env = "BRAIN_EMBED_OPENAI_KEY"

# No provider credential: a deployment holds none, and each namespace
# registers its own at runtime. These tests exercise the parser.
[llm]
"#;

/// The `[embedder]` section of [`MINIMAL_CONFIG`], verbatim, so a test that
/// swaps in its own section names one string rather than repeating it.
const EMBEDDER_SECTION: &str = r#"[embedder]
kind = "openai"
base_url = "https://api.openai.com/v1"
model = "text-embedding-3-small"
key_env = "BRAIN_EMBED_OPENAI_KEY"
"#;

// ---------------------------------------------------------------------------
// 1. Round-trip dev.toml
// ---------------------------------------------------------------------------

#[test]
fn dev_toml_round_trips_cleanly() {
    let path = dev_toml_path();
    assert!(path.exists(), "expected dev.toml at {}", path.display());
    // dev.toml carries no provider credential, because there is none to
    // carry: a namespace registers its own at run time.
    let cfg = Config::load_with_env(&path, &HashMap::new()).expect("dev.toml must load");

    assert_eq!(cfg.server.listen_addr.to_string(), "127.0.0.1:9090");
    assert_eq!(cfg.storage.shard_count, Some(1));
    assert_eq!(cfg.shard.arena_capacity_bytes, 1u64 << 30);
    assert_eq!(cfg.shard.wal_segment_size_bytes, 256u64 << 20);
    assert_eq!(cfg.hnsw.m, 16);
    assert_eq!(cfg.hnsw.ef_construction, 200);
    assert_eq!(cfg.hnsw.ef_search, 64);
    assert_eq!(cfg.embedder.model(), "text-embedding-3-small");
    assert!(matches!(cfg.embedder, config::EmbedderConfig::Openai(_)));
    assert_eq!(cfg.admin.token.as_deref(), Some("dev-admin-token"));
    assert!(!cfg.server.tls.enabled);
    assert_eq!(cfg.monitoring.logging.format, "json");
}

#[test]
fn docker_toml_round_trips_cleanly() {
    let docker = docker_toml_path();
    assert!(
        docker.exists(),
        "expected docker.toml at {}",
        docker.display()
    );
    let dev = dev_toml_path();
    let docker_cfg =
        Config::load_with_env(&docker, &HashMap::new()).expect("docker.toml must load");
    let dev_cfg = Config::load_with_env(&dev, &HashMap::new()).expect("dev.toml must load");
    assert_eq!(docker_cfg.embedder, dev_cfg.embedder);
}

/// The shipped image does not let a tenant endpoint reach the host's loopback;
/// local development, which runs a model server beside the binary, does.
#[test]
fn only_dev_toml_lets_a_tenant_endpoint_reach_the_loopback() {
    let docker =
        Config::load_with_env(docker_toml_path(), &HashMap::new()).expect("docker.toml must load");
    assert!(!docker.egress.allow_loopback);
    let dev = Config::load_with_env(dev_toml_path(), &HashMap::new()).expect("dev.toml must load");
    assert!(dev.egress.allow_loopback);
}

/// The shipped image carries no admin secret: the operator supplies one, and
/// the admin listener refuses to start without it.
#[test]
fn docker_toml_ships_no_admin_token() {
    let cfg =
        Config::load_with_env(docker_toml_path(), &HashMap::new()).expect("docker.toml must load");
    assert!(!cfg.admin.has_token());
}

/// A shipped image does not treat a loopback peer as a confidential transport,
/// and a config that says nothing keeps the local-development behaviour.
#[test]
fn only_the_docker_image_distrusts_loopback_for_provider_keys() {
    let docker =
        Config::load_with_env(docker_toml_path(), &HashMap::new()).expect("docker.toml must load");
    assert!(!docker.server.loopback_confidential);
    let dev = Config::load_with_env(dev_toml_path(), &HashMap::new()).expect("dev.toml must load");
    assert!(dev.server.loopback_confidential);
}

/// Both shipped TOMLs declare one hosted endpoint, in the lane width the
/// build is compiled for, naming an environment variable for the key.
///
/// A shipped file whose `[embedder]` disagrees with the build, or carries a
/// key the struct no longer has a field for, does not start a server. This
/// proves each file as it sits on disk.
#[test]
fn shipped_tomls_declare_the_hosted_endpoint() {
    for path in [dev_toml_path(), docker_toml_path()] {
        let cfg = Config::load_with_env(&path, &HashMap::new())
            .unwrap_or_else(|e| panic!("{} must load: {e}", path.display()));
        let EmbedderConfig::Openai(openai) = &cfg.embedder;
        assert_eq!(openai.model, "text-embedding-3-small");
        assert_eq!(openai.dimensions, brain_core::VECTOR_DIM as u32);
        assert_eq!(openai.key_env.as_deref(), Some("BRAIN_EMBED_OPENAI_KEY"));
        assert!(openai.key_file.is_none());
        // The scheme and host rules a credential may be sent under.
        openai.endpoint().unwrap_or_else(|e| {
            panic!("{} endpoint must be reachable-by-rule: {e}", path.display())
        });
    }
}

#[test]
fn dev_toml_boots_without_a_provider_key() {
    // A correct boot carries no provider credential: it belongs to the
    // namespace and is not known until a tenant registers one.
    let path = dev_toml_path();
    let cfg = Config::load_with_env(&path, &HashMap::new())
        .expect("a config must boot without a provider key");
    // The model id is the only LLM setting a deployment supplies.
    let _ = cfg.llm.model;
}

// ---------------------------------------------------------------------------
// 1b. BYOK: per-namespace credential mode relaxes the keyless-boot invariant
// ---------------------------------------------------------------------------

#[test]
fn boots_without_a_provider_key() {
    // The serving credential belongs to the tenant and is not known until a
    // write names its namespace, so a keyless boot is correct.
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    Config::load_with_env(&path, &HashMap::new()).expect("must boot without a provider key");
}

#[test]
fn a_config_that_names_a_provider_key_is_rejected() {
    // There is no deployment-wide credential to set. An operator who tries
    // gets a parse failure naming the field rather than a key that is read
    // by nothing.
    let dir = tempfile::tempdir().unwrap();
    let cfg_toml = MINIMAL_CONFIG.replace("[llm]\n", "[llm]\napi_key = \"sk-nope\"\n");
    let path = write_tmp(&dir, &cfg_toml);
    let err = Config::load_with_env(&path, &HashMap::new())
        .expect_err("`[llm] api_key` must not be accepted");
    assert!(
        err.to_string().contains("api_key"),
        "expected the rejection to name the field, got: {err}"
    );
}

// ---------------------------------------------------------------------------
// 2-5. Parser (covered as unit tests in config.rs). Add one belt-and-suspenders
//      integration check that ShardConfig wires through the deserializer.
// ---------------------------------------------------------------------------

#[test]
fn shard_config_rejects_bad_byte_suffix() {
    let dir = tempfile::tempdir().unwrap();
    let bad = MINIMAL_CONFIG.replace("\"1GiB\"", "\"1XYZ\"");
    let path = write_tmp(&dir, &bad);
    let err = Config::load_with_env(&path, &HashMap::new()).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("XYZ") || msg.contains("byte suffix"),
        "expected byte-suffix complaint, got: {msg}"
    );
}

// ---------------------------------------------------------------------------
// 6-8. Validation
// ---------------------------------------------------------------------------

#[test]
fn missing_required_section_errors() {
    let dir = tempfile::tempdir().unwrap();
    // Drop [server] entirely.
    let bad = MINIMAL_CONFIG.replace(
        "[server]\nlisten_addr = \"127.0.0.1:9090\"\nmetrics_addr = \"127.0.0.1:9091\"\nadmin_addr   = \"127.0.0.1:9092\"\n",
        "",
    );
    let path = write_tmp(&dir, &bad);
    let err = Config::load_with_env(&path, &HashMap::new()).unwrap_err();
    assert!(matches!(err, ConfigError::Validate { .. }));
    assert!(
        err.to_string().contains("server"),
        "expected error to mention `server`, got: {err}"
    );
}

#[test]
fn unknown_field_errors() {
    let dir = tempfile::tempdir().unwrap();
    let bad = MINIMAL_CONFIG.replace(
        "admin_addr   = \"127.0.0.1:9092\"\n",
        "admin_addr   = \"127.0.0.1:9092\"\nmystery_field = 42\n",
    );
    let path = write_tmp(&dir, &bad);
    let err = Config::load_with_env(&path, &HashMap::new()).unwrap_err();
    assert!(matches!(err, ConfigError::Validate { .. }));
    assert!(
        err.to_string().contains("mystery_field"),
        "expected error to mention `mystery_field`, got: {err}"
    );
}

#[test]
fn tls_enabled_without_cert_or_key_errors() {
    let dir = tempfile::tempdir().unwrap();
    let bad = MINIMAL_CONFIG.replace(
        "admin_addr   = \"127.0.0.1:9092\"\n",
        "admin_addr   = \"127.0.0.1:9092\"\n\n[server.tls]\nenabled = true\n",
    );
    let path = write_tmp(&dir, &bad);
    let err = Config::load_with_env(&path, &HashMap::new()).unwrap_err();
    assert!(matches!(err, ConfigError::Invariant(_)), "got: {err:?}");
    assert!(err.to_string().contains("tls"));
}

#[test]
fn zero_shard_count_errors() {
    let dir = tempfile::tempdir().unwrap();
    let bad = MINIMAL_CONFIG.replace("shard_count = 4", "shard_count = 0");
    let path = write_tmp(&dir, &bad);
    let err = Config::load_with_env(&path, &HashMap::new()).unwrap_err();
    assert!(matches!(err, ConfigError::Invariant(_)), "got: {err:?}");
}

#[test]
fn hnsw_ef_construction_below_m_errors() {
    let dir = tempfile::tempdir().unwrap();
    let bad = MINIMAL_CONFIG.replace("ef_construction = 200", "ef_construction = 4");
    let path = write_tmp(&dir, &bad);
    let err = Config::load_with_env(&path, &HashMap::new()).unwrap_err();
    assert!(matches!(err, ConfigError::Invariant(_)), "got: {err:?}");
}

// ---------------------------------------------------------------------------
// 9-11. Env overrides
// ---------------------------------------------------------------------------

#[test]
fn env_override_takes_precedence_over_selected_toml() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let env = HashMap::from([
        ("BRAIN_CONFIG".into(), path.to_str().unwrap().into()),
        ("BRAIN__STORAGE__SHARD_COUNT".into(), "8".into()),
    ]);
    let path = resolve_config_path(None, env.get("BRAIN_CONFIG").cloned());
    let cfg = Config::load_with_env(&path, &env).unwrap();

    assert_eq!(cfg.storage.shard_count, Some(8));
    assert_eq!(cfg.server.listen_addr.to_string(), "127.0.0.1:9090");
}

#[test]
fn config_path_prefers_cli_then_env_then_default() {
    let cli = PathBuf::from("cli.toml");
    let env = "environment.toml".to_owned();
    let default = PathBuf::from("config/dev.toml");

    assert_eq!(resolve_config_path(Some(cli.clone()), Some(env.clone())), cli);
    assert_eq!(resolve_config_path(None, Some(env.clone())), PathBuf::from(env));
    assert_eq!(resolve_config_path(None, None), default);
    assert_eq!(resolve_config_path(None, Some(String::new())), default);
}

#[test]
fn env_override_replaces_string_field() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__SERVER__LISTEN_ADDR".into(), "0.0.0.0:8080".into());
    let cfg = Config::load_with_env(&path, &env).unwrap();
    assert_eq!(cfg.server.listen_addr.to_string(), "0.0.0.0:8080");
}

#[test]
fn env_override_replaces_integer_field() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__STORAGE__SHARD_COUNT".into(), "8".into());
    let cfg = Config::load_with_env(&path, &env).unwrap();
    assert_eq!(cfg.storage.shard_count, Some(8));
}

#[test]
fn env_override_inserts_nested_path() {
    let dir = tempfile::tempdir().unwrap();
    let cert = dir.path().join("server.crt");
    let key = dir.path().join("server.key");
    std::fs::write(&cert, "stub").unwrap();
    std::fs::write(&key, "stub").unwrap();

    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__SERVER__TLS__ENABLED".into(), "true".into());
    env.insert(
        "BRAIN__SERVER__TLS__CERT".into(),
        cert.to_string_lossy().into_owned(),
    );
    env.insert(
        "BRAIN__SERVER__TLS__KEY".into(),
        key.to_string_lossy().into_owned(),
    );
    let cfg = Config::load_with_env(&path, &env).unwrap();
    assert!(cfg.server.tls.enabled);
    assert_eq!(cfg.server.tls.cert.as_deref(), Some(cert.as_path()));
    assert_eq!(cfg.server.tls.key.as_deref(), Some(key.as_path()));
}

#[test]
fn env_override_byte_size_string_parses() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__SHARD__ARENA_CAPACITY_BYTES".into(), "2GiB".into());
    let cfg = Config::load_with_env(&path, &env).unwrap();
    assert_eq!(cfg.shard.arena_capacity_bytes, 2u64 << 30);
}

#[test]
fn env_numeric_looking_secret_stays_string() {
    // A pure-digit admin token / API key must be accepted verbatim as a
    // string, not re-typed to an integer (which would fail deserialization
    // and make the server refuse to boot with a confusing "config
    // validation error").
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__ADMIN__TOKEN".into(), "48291057".into());
    env.insert("BRAIN__LLM__CREDENTIALS__KEK".into(), "99999".into());
    let cfg = Config::load_with_env(&path, &env).expect("digit secrets must load as strings");
    assert_eq!(cfg.admin.token.as_deref(), Some("48291057"));
    assert_eq!(cfg.llm.credentials.kek.as_deref(), Some("99999"));
}

#[test]
fn env_bool_looking_secret_stays_string() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__ADMIN__TOKEN".into(), "true".into());
    let cfg = Config::load_with_env(&path, &env).expect("bool-looking secret must load as string");
    assert_eq!(cfg.admin.token.as_deref(), Some("true"));
}

#[test]
fn env_numeric_field_still_accepts_numeric_override() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__STORAGE__SHARD_COUNT".into(), "8".into());
    let cfg = Config::load_with_env(&path, &env).unwrap();
    assert_eq!(cfg.storage.shard_count, Some(8));
}

#[test]
fn env_wrong_typed_numeric_field_still_errors() {
    // A non-numeric value for a genuinely numeric field must still fail
    // fast — the string-preserving fix only covers string-typed targets.
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__STORAGE__SHARD_COUNT".into(), "notanumber".into());
    let err = Config::load_with_env(&path, &env)
        .expect_err("a string for a numeric field must fail deserialization");
    assert!(matches!(err, ConfigError::Validate { .. }), "got: {err:?}");
}

#[test]
fn validate_post_rejects_zero_worker_interval() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__WORKERS__AUTO_EDGE__INTERVAL_MS".into(), "0".into());
    let err = Config::load_with_env(&path, &env).expect_err("interval_ms = 0 must be rejected");
    assert!(
        matches!(err, ConfigError::Invariant(ref m) if m.contains("interval_ms")),
        "got: {err:?}"
    );
}

#[test]
fn validate_post_rejects_zero_channel_capacity() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert(
        "BRAIN__WORKERS__EXTRACTOR__CHANNEL_CAPACITY".into(),
        "0".into(),
    );
    let err =
        Config::load_with_env(&path, &env).expect_err("channel_capacity = 0 must be rejected");
    assert!(
        matches!(err, ConfigError::Invariant(ref m) if m.contains("channel_capacity")),
        "got: {err:?}"
    );
}

#[test]
fn validate_post_rejects_zero_optional_cadence() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__WORKERS__DECAY_INTERVAL_SEC".into(), "0".into());
    let err = Config::load_with_env(&path, &env).expect_err("decay_interval_sec = 0 must reject");
    assert!(
        matches!(err, ConfigError::Invariant(ref m) if m.contains("decay_interval_sec")),
        "got: {err:?}"
    );
}

// ---------------------------------------------------------------------------
// 12. Defaults
// ---------------------------------------------------------------------------

#[test]
fn omitted_optional_sections_use_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let cfg = Config::load_with_env(&path, &HashMap::new()).unwrap();

    assert_eq!(cfg.workers, Default::default());
    assert_eq!(cfg.monitoring.logging, LoggingConfig::default());
    assert!(!cfg.monitoring.tracing.enabled);
    assert!(cfg.admin.token.is_none());
    assert!(!cfg.server.tls.enabled);
}

// ---------------------------------------------------------------------------
// Shard sizing
// ---------------------------------------------------------------------------

#[test]
fn an_unpinned_shard_count_sizes_itself_to_the_machine() {
    // `shard_count` is the operator's intent: `None` means "you decide".
    let mut cfg = Config::for_tests();
    cfg.storage.shard_count = None;
    assert_eq!(cfg.storage.shards(), config::shards_for_this_machine());
}

#[test]
fn a_pinned_shard_count_is_returned_verbatim() {
    let mut cfg = Config::for_tests();
    cfg.storage.shard_count = Some(4);
    assert_eq!(cfg.storage.shards(), 4);
}

#[test]
fn machine_sizing_always_yields_at_least_one_shard() {
    // A single-core box, or a container pinned to one CPU, must still run a
    // shard — the subtraction that reserves a core for the network runtime
    // must not reach zero.
    assert!(config::shards_for_this_machine() >= 1);
}

// ---------------------------------------------------------------------------
// Explicit embedder variants
// ---------------------------------------------------------------------------

/// The explicit hosted variant parses through the real loader, and the vector
/// space is measured from the endpoint's rows, not configured.
#[test]
fn hosted_embedder_parses_with_every_field() {
    let dir = tempfile::tempdir().unwrap();
    let cfg_toml = MINIMAL_CONFIG.replace(
        EMBEDDER_SECTION,
        r#"[embedder]
kind = "openai"
base_url   = "https://api.betterrate.staging.scalerailabs.com/v1"
model      = "text-embedding-3-small"
dimensions = 1024
key_env    = "BRAIN_EMBED_OPENAI_KEY"
"#,
    );
    let path = write_tmp(&dir, &cfg_toml);
    let cfg = Config::load_with_env(&path, &HashMap::new()).expect("the entry must parse");

    let config::EmbedderConfig::Openai(entry) = cfg.embedder;
    assert_eq!(
        entry.base_url,
        "https://api.betterrate.staging.scalerailabs.com/v1"
    );
    assert_eq!(entry.model, "text-embedding-3-small");
    assert_eq!(entry.dimensions, brain_embed::VECTOR_DIM as u32);
    assert_eq!(entry.key_env.as_deref(), Some("BRAIN_EMBED_OPENAI_KEY"));
    let endpoint = entry.endpoint().expect("a well-formed endpoint");
    assert_eq!(endpoint.name(), "openai");
    assert_eq!(
        endpoint.embeddings_url(),
        "https://api.betterrate.staging.scalerailabs.com/v1/embeddings"
    );
}

#[test]
fn openai_requires_base_url() {
    let err = toml::from_str::<config::EmbedderConfig>(
        "kind = \"openai\"\nmodel = \"text-embedding-3-small\"\nkey_env = \"K\"",
    )
    .expect_err("openai must require base_url");
    assert!(err.to_string().contains("base_url"), "{err}");
}

/// A `kind` this engine does not serve is refused naming the one it does and
/// what a deployment already holding data has to do instead. The operator who
/// reads this has a data set bound to a vector space, so "expected openai" on
/// its own leaves them nothing to act on.
#[test]
fn unknown_embedder_kind_is_rejected() {
    let err = toml::from_str::<config::EmbedderConfig>("kind = \"other\"\nmodel = \"m\"")
        .expect_err("unknown kind must be rejected")
        .to_string();
    assert!(err.contains("kind = \"other\""), "{err}");
    assert!(err.contains("kind = \"openai\""), "{err}");
    assert!(err.contains("base_url"), "{err}");
    assert!(err.contains("re-embed"), "{err}");
}

/// The entry is a variable name and a path, never key material. `GET
/// /v1/config` serialises this, so a key written here would be readable by
/// every admin-token holder. A `provider` selector, an
/// `[embedder.providers]` table and an entry's `vector_space` assertion are
/// refused the same way: each is a parse error, not a key this loader
/// quietly ignores.
#[test]
fn an_embedder_section_refuses_every_field_it_does_not_have() {
    let dir = tempfile::tempdir().unwrap();
    for (label, section) in [
        (
            "api_key",
            "[embedder]\nkind = \"openai\"\nbase_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\nkey_env = \"K\"\napi_key = \"sk-leaky-value\"\n",
        ),
        (
            "provider",
            "[embedder]\nkind = \"openai\"\nbase_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\nkey_env = \"K\"\nprovider = \"betterrate\"\n",
        ),
        (
            "providers",
            "[embedder]\nkind = \"openai\"\nbase_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\nkey_env = \"K\"\n\n[embedder.providers.openai]\n\
                 base_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\n",
        ),
        (
            "vector_space",
            "[embedder]\nkind = \"openai\"\nbase_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\nkey_env = \"K\"\nvector_space = \"openai:m:384\"\n",
        ),
    ] {
        let cfg_toml =
            MINIMAL_CONFIG.replace(
                EMBEDDER_SECTION,
                section,
            );
        let path = write_tmp(&dir, &cfg_toml);
        let err = Config::load_with_env(&path, &HashMap::new())
            .expect_err(label)
            .to_string();
        assert!(err.contains(label), "{label}: {err}");
        assert!(!err.contains("sk-leaky-value"), "{label}: {err}");
    }
}

/// A width the named model does not answer in is a typo the startup probe
/// would otherwise refuse the boot over. It is refused at load, naming the
/// set the model does serve.
#[test]
fn a_width_the_model_does_not_answer_in_is_refused_at_load() {
    let dir = tempfile::tempdir().unwrap();
    let cfg_toml = MINIMAL_CONFIG.replace(
        EMBEDDER_SECTION,
        &format!(
            r#"[embedder]
kind = "openai"
base_url   = "https://api.betterrate.staging.scalerailabs.com/v1"
model      = "text-embedding-ada-002"
dimensions = {}
key_env    = "BRAIN_EMBED_OPENAI_KEY"
"#,
            brain_embed::VECTOR_DIM
        ),
    );
    let path = write_tmp(&dir, &cfg_toml);
    let err = Config::load_with_env(&path, &HashMap::new())
        .expect_err("this model does not answer in the stored width")
        .to_string();
    assert!(err.contains("does not answer in"), "{err}");
    assert!(err.contains("text-embedding-ada-002"), "{err}");
    assert!(err.contains("1536"), "{err}");
    // The build-width refusal is a different complaint and must not be the
    // one an operator reads here.
    assert!(!err.contains("ENCODE_VECTOR_DIRECT"), "{err}");
}

/// A model this build does not describe is served at the width declared, so
/// an endpoint fronting one still loads.
#[test]
fn a_model_this_build_does_not_describe_loads_at_the_stored_width() {
    let dir = tempfile::tempdir().unwrap();
    let cfg_toml = MINIMAL_CONFIG.replace(
        EMBEDDER_SECTION,
        &format!(
            r#"[embedder]
kind = "openai"
base_url   = "https://api.betterrate.staging.scalerailabs.com/v1"
model      = "qwen3-embedding-8b"
dimensions = {}
key_env    = "BRAIN_EMBED_OPENAI_KEY"
"#,
            brain_embed::VECTOR_DIM
        ),
    );
    let path = write_tmp(&dir, &cfg_toml);
    let cfg = Config::load_with_env(&path, &HashMap::new()).expect("an undescribed model loads");
    assert_eq!(cfg.embedder.model(), "qwen3-embedding-8b");
}
