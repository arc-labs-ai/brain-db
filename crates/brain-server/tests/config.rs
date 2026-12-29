//! Integration tests for `brain-server::config`.
//!
//! Tests round-trip the real `config/dev.toml`, exercise validation rules,
//! and exercise env overrides. Env overrides are tested with the explicit
//! `load_with_env(map)` form so we don't mutate the global process env.

use std::collections::{BTreeSet, HashMap};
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
ef_search = 64
ef_construction = 200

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
fn listener_loopback_includes_ipv4_mapped_ipv6() {
    let dir = tempfile::tempdir().expect("temp config directory");
    for (addr, expected) in [
        ("127.0.0.1:9090", true),
        ("[::1]:9090", true),
        ("[::ffff:127.0.0.1]:9090", true),
        ("0.0.0.0:9090", false),
        ("[::]:9090", false),
        ("[::ffff:10.0.0.1]:9090", false),
    ] {
        let toml = MINIMAL_CONFIG.replace(
            "listen_addr = \"127.0.0.1:9090\"",
            &format!("listen_addr = \"{addr}\""),
        );
        let path = write_tmp(&dir, &toml);
        let (cfg, _) = Config::load_with_env(&path, &HashMap::new()).expect("config must load");
        assert_eq!(cfg.server.listens_on_loopback(), expected, "{addr}");
    }
}

#[test]
fn dev_toml_round_trips_cleanly() {
    let path = dev_toml_path();
    assert!(path.exists(), "expected dev.toml at {}", path.display());
    // dev.toml carries no provider credential, because there is none to
    // carry: a namespace registers its own at run time.
    let env = HashMap::from([("BRAIN__ADMIN__TOKEN".into(), "fixture-token".into())]);
    let (cfg, _) = Config::load_with_env(&path, &env).expect("dev.toml must load");

    assert_eq!(cfg.server.listen_addr.to_string(), "127.0.0.1:9090");
    assert_eq!(cfg.storage.shard_count, Some(1));
    assert_eq!(cfg.shard.arena_capacity_bytes, 1u64 << 30);
    assert_eq!(cfg.shard.wal_segment_size_bytes, 256u64 << 20);
    assert_eq!(cfg.hnsw.m, 16);
    assert_eq!(cfg.hnsw.ef_construction, 200);
    assert_eq!(cfg.hnsw.ef_search, 64);
    assert_eq!(cfg.embedder.model(), "text-embedding-3-small");
    assert!(matches!(cfg.embedder, config::EmbedderConfig::Openai(_)));
    assert_eq!(cfg.admin.token.as_deref(), Some("fixture-token"));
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
    let (docker_cfg, _) =
        Config::load_with_env(&docker, &HashMap::new()).expect("docker.toml must load");
    let (dev_cfg, _) = Config::load_with_env(&dev, &HashMap::new()).expect("dev.toml must load");
    assert_eq!(docker_cfg.embedder, dev_cfg.embedder);
}

#[test]
fn shipped_configs_require_hosted_provider_egress() {
    for path in [docker_toml_path(), dev_toml_path()] {
        let (cfg, _) = Config::load_with_env(path, &HashMap::new()).expect("config must load");
        assert_eq!(cfg.egress.policy(), brain_llm::EgressPolicy::Hosted);
    }

    let env = HashMap::from([("BRAIN__EGRESS__ALLOW_LOCAL_BASE_URL".into(), "true".into())]);
    let (cfg, _) = Config::load_with_env(dev_toml_path(), &env).expect("override must load");
    assert_eq!(cfg.egress.policy(), brain_llm::EgressPolicy::Development);
}

/// The operator supplies the nonblank admin token required by boot preflight.
#[test]
fn docker_toml_ships_no_admin_token() {
    let (cfg, _) =
        Config::load_with_env(docker_toml_path(), &HashMap::new()).expect("docker.toml must load");
    assert!(!cfg.admin.has_token());
}

/// A loopback peer is not a confidential transport unless the config says so:
/// an omitted key and the shipped image refuse a provider key over cleartext,
/// and only the dev config accepts it.
#[test]
fn only_dev_toml_trusts_loopback_for_provider_keys() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (omitted, _) = Config::load_with_env(write_tmp(&dir, MINIMAL_CONFIG), &HashMap::new())
        .expect("minimal config must load");
    assert!(!omitted.server.loopback_confidential);
    let (docker, _) =
        Config::load_with_env(docker_toml_path(), &HashMap::new()).expect("docker.toml must load");
    assert!(!docker.server.loopback_confidential);
    let (dev, _) =
        Config::load_with_env(dev_toml_path(), &HashMap::new()).expect("dev.toml must load");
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
        let (cfg, _) = Config::load_with_env(&path, &HashMap::new())
            .unwrap_or_else(|e| panic!("{} must load: {e}", path.display()));
        let EmbedderConfig::Openai(openai) = &cfg.embedder;
        assert_eq!(openai.model, "text-embedding-3-small");
        assert_eq!(openai.dimensions, brain_core::VECTOR_DIM as u32);
        assert_eq!(openai.key_env.as_deref(), Some("BRAIN_EMBED_OPENAI_KEY"));
        assert!(openai.key_file.is_none());
        // The scheme and host rules a credential may be sent under.
        openai.endpoint(cfg.egress.policy()).unwrap_or_else(|e| {
            panic!("{} endpoint must be reachable-by-rule: {e}", path.display())
        });
    }
}

#[test]
fn dev_toml_boots_without_a_provider_key() {
    // A correct boot carries no provider credential: it belongs to the
    // namespace and is not known until a tenant registers one.
    let path = dev_toml_path();
    let (cfg, _) = Config::load_with_env(&path, &HashMap::new())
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
    let env = HashMap::from([("BRAIN__ADMIN__TOKEN".into(), "fixture-token".into())]);
    let (cfg, _) = Config::load_with_env(&path, &env).unwrap();
    cfg.check_required(&|name| {
        (name == "BRAIN_EMBED_OPENAI_KEY").then(|| "fixture-embedding-key".to_owned())
    })
    .expect("must pass preflight without an LLM provider key or KEK");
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

#[test]
fn query_embed_hedge_defaults_to_450_ms_and_zero_turns_it_off() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let (cfg, _) = Config::load_with_env(&path, &HashMap::new()).expect("minimal config loads");
    assert_eq!(cfg.retrieval.query_embed_hedge_ms, 450);
    assert_eq!(
        cfg.retrieval.query_embed_hedge().unwrap(),
        brain_ops::QueryEmbedHedge::After(std::time::Duration::from_millis(450))
    );

    let env = HashMap::from([(
        "BRAIN__RETRIEVAL__QUERY_EMBED_HEDGE_MS".to_owned(),
        "0".to_owned(),
    )]);
    let (cfg, _) = Config::load_with_env(&path, &env).expect("a zero delay loads");
    assert_eq!(
        cfg.retrieval.query_embed_hedge().unwrap(),
        brain_ops::QueryEmbedHedge::Off
    );

    for shipped in [dev_toml_path(), docker_toml_path()] {
        let (cfg, _) =
            Config::load_with_env(&shipped, &HashMap::new()).expect("shipped toml loads");
        assert_eq!(
            cfg.retrieval.query_embed_hedge_ms,
            450,
            "{}",
            shipped.display()
        );
    }
}

#[test]
fn query_embed_hedge_above_the_limit_errors() {
    let dir = tempfile::tempdir().unwrap();
    let bad = format!("{MINIMAL_CONFIG}\n[retrieval]\nquery_embed_hedge_ms = 60001\n");
    let path = write_tmp(&dir, &bad);
    let err = Config::load_with_env(&path, &HashMap::new()).unwrap_err();
    assert!(
        matches!(err, ConfigError::Invariant(ref m) if m.contains("query_embed_hedge_ms")),
        "got: {err:?}"
    );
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
    let (path, _) = resolve_config_path(None, env.get("BRAIN_CONFIG").cloned());
    let (cfg, _) = Config::load_with_env(&path, &env).unwrap();

    assert_eq!(cfg.storage.shard_count, Some(8));
    assert_eq!(cfg.server.listen_addr.to_string(), "127.0.0.1:9090");
}

#[test]
fn config_path_prefers_cli_then_env_then_default() {
    let cli = PathBuf::from("cli.toml");
    let env = "environment.toml".to_owned();
    let default = PathBuf::from("config/dev.toml");

    assert_eq!(
        resolve_config_path(Some(cli.clone()), Some(env.clone())),
        (cli, "--config")
    );
    assert_eq!(
        resolve_config_path(None, Some(env.clone())),
        (PathBuf::from(env), "BRAIN_CONFIG")
    );
    assert_eq!(
        resolve_config_path(None, None),
        (default.clone(), "default")
    );
    assert_eq!(
        resolve_config_path(None, Some("  ".into())),
        (default, "default")
    );
}

#[test]
fn preflight_names_the_missing_admin_token() {
    let mut cfg = Config::for_tests();
    for token in [None, Some(" \t".to_owned())] {
        cfg.admin.token = token;
        let ConfigError::MissingRequired(entries) = cfg
            .check_required(&|_| Some("fixture-embedding-key".into()))
            .unwrap_err()
        else {
            panic!("expected missing required settings");
        };
        let error = entries.join("\n");
        assert!(error.contains("[admin] token"));
        assert!(error.contains("BRAIN__ADMIN__TOKEN"));
        assert!(!error.contains("fixture-embedding-key"));
    }
}

#[test]
fn preflight_names_the_missing_embedder_key() {
    let mut cfg = Config::for_tests();
    cfg.admin.token = Some("fixture-admin-secret".into());
    for key in [None, Some(String::new()), Some(" \t".into())] {
        let ConfigError::MissingRequired(entries) =
            cfg.check_required(&|_| key.clone()).unwrap_err()
        else {
            panic!("expected missing required settings");
        };
        let error = entries.join("\n");
        assert!(error.contains("[embedder] key_env"));
        assert!(error.contains("BRAIN_EMBED_OPENAI_KEY"));
        assert!(!error.contains("fixture-admin-secret"));
    }
}

#[test]
fn preflight_requires_a_readable_nonblank_embedder_key_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("embedder-fixture.txt");
    let mut cfg = Config::for_tests();
    let EmbedderConfig::Openai(embedder) = &mut cfg.embedder;
    embedder.key_env = None;
    embedder.key_file = Some(path.clone());

    let ConfigError::MissingRequired(entries) = cfg.check_required(&|_| None).unwrap_err() else {
        panic!("expected missing required settings");
    };
    let missing = entries.join("\n");
    assert!(missing.contains("[embedder] key_file"));
    assert!(missing.contains("embedder-fixture.txt"));
    std::fs::write(&path, " \n").unwrap();
    assert!(cfg.check_required(&|_| None).is_err());
    std::fs::write(&path, "fixture-key\n").unwrap();
    assert!(cfg.check_required(&|_| None).is_ok());
}

#[test]
fn preflight_aggregates_missing_credentials() {
    let mut cfg = Config::for_tests();
    cfg.admin.token = None;
    let error = cfg.check_required(&|_| None).unwrap_err();
    assert_eq!(error.to_string(), "2 required settings are missing");
    let ConfigError::MissingRequired(entries) = error else {
        panic!("expected missing required settings");
    };
    assert_eq!(entries.len(), 2);
    let message = entries.join("\n");
    assert!(message.contains("[admin] token"));
    assert!(message.contains("[embedder] key_env"));
}

#[test]
fn env_admin_token_overrides_toml_only_when_nonblank() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(
        &dir,
        &format!("{MINIMAL_CONFIG}\n[admin]\ntoken = \"fixture-toml-token\"\n"),
    );
    let key = "BRAIN__ADMIN__TOKEN";
    for blank in ["", " \t"] {
        let env = HashMap::from([(key.to_owned(), blank.to_owned())]);
        let (cfg, overrides) = Config::load_with_env(&path, &env).unwrap();
        assert_eq!(cfg.admin.token.as_deref(), Some("fixture-toml-token"));
        assert_eq!(overrides.ignored_empty_keys, [key]);
        assert!(overrides.override_keys.is_empty());
    }
    let env = HashMap::from([(key.to_owned(), "fixture-env-token".to_owned())]);
    let (cfg, overrides) = Config::load_with_env(&path, &env).unwrap();
    assert_eq!(cfg.admin.token.as_deref(), Some("fixture-env-token"));
    assert_eq!(overrides.override_keys, [key]);
    assert!(overrides.ignored_empty_keys.is_empty());
}

#[test]
fn unknown_env_key_is_named_without_its_value() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let key = "BRAIN__ADMIN__TOKN";
    for value in ["fixture-secret-typo", ""] {
        let env = HashMap::from([(key.to_owned(), value.to_owned())]);
        let error = Config::load_with_env(&path, &env).unwrap_err().to_string();
        assert!(error.contains("BRAIN__ADMIN__TOKN does not name a config field"));
        assert!(!error.contains("fixture-secret-typo"));
    }
}

#[test]
fn parse_error_does_not_echo_secret_bearing_line() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, "[admin]\ntoken = \"fixture-unclosed-token");
    let error = Config::load_with_env(path, &HashMap::new()).unwrap_err();
    assert!(matches!(&error, ConfigError::Parse { line: 2, message, .. } if !message.is_empty()));
    assert!(!error.to_string().contains("fixture-unclosed-token"));
}

#[test]
fn validation_error_does_not_echo_a_mistyped_secret() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, &format!("{MINIMAL_CONFIG}\n[admin]\ntoken = 472817"));
    let error = Config::load_with_env(path, &HashMap::new())
        .unwrap_err()
        .to_string();
    assert!(error.contains("admin.token"));
    assert!(!error.contains("472817"));
}

#[test]
fn shipped_environment_keys_are_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut keys = BTreeSet::new();
    for file in [".env.example", "docker-compose.yml", "justfile"] {
        let contents = std::fs::read_to_string(root.join(file))
            .unwrap_or_else(|error| panic!("could not read {file}: {error}"));
        keys.extend(
            contents
                .split(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                .filter(|token| {
                    token.starts_with("BRAIN__")
                        && token.len() > "BRAIN__".len()
                        && *token != "BRAIN__SECTION__FIELD"
                })
                .map(str::to_owned),
        );
    }
    assert!(!keys.is_empty());

    for key in keys {
        let value = if key == "BRAIN__MONITORING__LOGGING__LEVEL" {
            "info"
        } else if key.ends_with("_BYTES") {
            "1GiB"
        } else if key.ends_with("__SHARD_COUNT") {
            "4"
        } else if key.ends_with("ENABLED") {
            "false"
        } else if key.ends_with("SAMPLE_RATIO") {
            "0.25"
        } else if key.ends_with("_ADDR") {
            "127.0.0.1:0"
        } else {
            "fixture-value"
        };
        let env = HashMap::from([(key.clone(), value.to_owned())]);
        let (_, overrides) =
            Config::load_with_env(&path, &env).unwrap_or_else(|error| panic!("{key}: {error}"));
        assert_eq!(overrides.override_keys, [key]);
        assert!(overrides.ignored_empty_keys.is_empty());
    }
}

#[test]
fn env_override_replaces_string_field() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__SERVER__LISTEN_ADDR".into(), "0.0.0.0:8080".into());
    let (cfg, _) = Config::load_with_env(&path, &env).unwrap();
    assert_eq!(cfg.server.listen_addr.to_string(), "0.0.0.0:8080");
}

#[test]
fn env_override_replaces_integer_field() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__STORAGE__SHARD_COUNT".into(), "8".into());
    let (cfg, _) = Config::load_with_env(&path, &env).unwrap();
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
    let (cfg, _) = Config::load_with_env(&path, &env).unwrap();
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
    let (cfg, _) = Config::load_with_env(&path, &env).unwrap();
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
    let (cfg, _) = Config::load_with_env(&path, &env).expect("digit secrets must load as strings");
    assert_eq!(cfg.admin.token.as_deref(), Some("48291057"));
    assert!(
        cfg.llm.credentials.kek.as_deref() == Some("99999"),
        "llm.credentials.kek must preserve a digit-only environment value"
    );
}

#[test]
fn credential_kek_is_trimmed_and_unsets_blank_toml() {
    let dir = tempfile::tempdir().unwrap();
    let kek = "a1".repeat(32);
    let path = write_tmp(
        &dir,
        &format!("{MINIMAL_CONFIG}\n[llm.credentials]\nkek = \"{kek}\\n\"\n"),
    );
    let (from_toml, _) = Config::load_with_env(&path, &HashMap::new()).unwrap();

    write_tmp(&dir, MINIMAL_CONFIG);
    let env = HashMap::from([("BRAIN__LLM__CREDENTIALS__KEK".into(), format!(" {kek} "))]);
    let (from_env, _) = Config::load_with_env(&path, &env).unwrap();
    assert!(
        from_toml.llm.credentials.kek.as_deref() == Some(kek.as_str()),
        "llm.credentials.kek must trim trailing whitespace in TOML"
    );
    assert!(
        from_toml.llm.credentials.kek == from_env.llm.credentials.kek,
        "llm.credentials.kek must match across TOML and environment input"
    );

    write_tmp(
        &dir,
        &format!("{MINIMAL_CONFIG}\n[llm.credentials]\nkek = \" \\t\\n \"\n"),
    );
    let (cfg, _) = Config::load_with_env(&path, &HashMap::new()).unwrap();
    assert!(cfg.llm.credentials.kek.is_none());
}

#[test]
fn signing_seed_is_trimmed_and_unsets_blank_toml() {
    let dir = tempfile::tempdir().unwrap();
    let seed = "b2".repeat(32);
    let path = write_tmp(
        &dir,
        &format!("{MINIMAL_CONFIG}\n[keystore]\nsigning_seed = \"{seed}\\n\"\n"),
    );
    let (from_toml, _) = Config::load_with_env(&path, &HashMap::new()).unwrap();

    write_tmp(&dir, MINIMAL_CONFIG);
    let env = HashMap::from([("BRAIN__KEYSTORE__SIGNING_SEED".into(), format!(" {seed} "))]);
    let (from_env, _) = Config::load_with_env(&path, &env).unwrap();
    assert!(
        from_toml.keystore.signing_seed.as_deref() == Some(seed.as_str()),
        "keystore.signing_seed must trim trailing whitespace in TOML"
    );
    assert!(
        from_toml.keystore.signing_seed == from_env.keystore.signing_seed,
        "keystore.signing_seed must match across TOML and environment input"
    );

    write_tmp(
        &dir,
        &format!("{MINIMAL_CONFIG}\n[keystore]\nsigning_seed = \" \\t\\n \"\n"),
    );
    let (cfg, _) = Config::load_with_env(&path, &HashMap::new()).unwrap();
    assert!(cfg.keystore.signing_seed.is_none());
}

#[test]
fn whitespace_only_signing_seed_env_is_unset() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let key = "BRAIN__KEYSTORE__SIGNING_SEED";
    let env = HashMap::from([(key.to_owned(), " \t\n ".to_owned())]);
    let (cfg, overrides) = Config::load_with_env(&path, &env).unwrap();
    assert!(cfg.keystore.signing_seed.is_none());
    assert_eq!(overrides.ignored_empty_keys, [key]);
}

#[test]
fn env_bool_looking_secret_stays_string() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__ADMIN__TOKEN".into(), "true".into());
    let (cfg, _) =
        Config::load_with_env(&path, &env).expect("bool-looking secret must load as string");
    assert_eq!(cfg.admin.token.as_deref(), Some("true"));
}

#[test]
fn env_numeric_field_still_accepts_numeric_override() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let mut env = HashMap::new();
    env.insert("BRAIN__STORAGE__SHARD_COUNT".into(), "8".into());
    let (cfg, _) = Config::load_with_env(&path, &env).unwrap();
    assert_eq!(cfg.storage.shard_count, Some(8));
}

/// A refused override names its variable and the field's reason, and its value appears
/// nowhere in the message, as written or as quoted with escapes.
#[test]
fn a_refused_override_states_its_reason_and_never_its_value() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let refusal = |key: &str, value: &str| {
        let env = HashMap::from([(key.to_owned(), value.to_owned())]);
        let err = Config::load_with_env(&path, &env).expect_err("the override is refused");
        assert!(matches!(err, ConfigError::Validate { .. }), "got: {err:?}");
        err.to_string()
    };

    let message = refusal("BRAIN__MEMORY__LIST_VISIT_BUDGET", "0");
    assert!(
        message.contains("BRAIN__MEMORY__LIST_VISIT_BUDGET"),
        "{message}"
    );
    assert!(
        message.contains("memory.list_visit_budget must be a positive integer"),
        "{message}"
    );

    let message = refusal("BRAIN__MEMORY__FORGET_GRACE", "18446744074");
    assert!(
        message.contains("memory.forget_grace exceeds the Unix timestamp nanosecond range"),
        "{message}"
    );
    assert!(!message.contains("18446744074"), "{message}");

    for value in ["notanumber", "not\"a\\number", "zw\u{200b}sp"] {
        let message = refusal("BRAIN__STORAGE__SHARD_COUNT", value);
        assert!(message.contains("BRAIN__STORAGE__SHARD_COUNT"), "{message}");
        assert!(message.contains("storage.shard_count"), "{message}");
        assert!(!message.contains(value), "{message}");
        assert!(
            !message.contains(&value.escape_debug().to_string()),
            "{message}"
        );
    }
}

#[test]
fn env_wrong_typed_numeric_field_still_errors() {
    // Refuse a non-numeric value for a numeric field and name the variable.
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    for key in ["BRAIN__STORAGE__SHARD_COUNT", "BRAIN__Storage__Shard_Count"] {
        let env = HashMap::from([(key.to_owned(), "notanumber".to_owned())]);
        let err = Config::load_with_env(&path, &env)
            .expect_err("a string for a numeric field must fail deserialization");
        assert!(matches!(err, ConfigError::Validate { .. }), "got: {err:?}");
        let message = err.to_string();
        assert!(
            message.contains(key),
            "expected override {key} in {message}"
        );
        assert!(
            !message.contains("notanumber"),
            "error exposes the override value"
        );
    }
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
    let (cfg, _) = Config::load_with_env(&path, &HashMap::new()).unwrap();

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
    let (cfg, _) = Config::load_with_env(&path, &HashMap::new()).expect("the entry must parse");

    let config::EmbedderConfig::Openai(entry) = cfg.embedder;
    assert_eq!(
        entry.base_url,
        "https://api.betterrate.staging.scalerailabs.com/v1"
    );
    assert_eq!(entry.model, "text-embedding-3-small");
    assert_eq!(entry.dimensions, brain_embed::VECTOR_DIM as u32);
    assert_eq!(entry.key_env.as_deref(), Some("BRAIN_EMBED_OPENAI_KEY"));
    let endpoint = entry
        .endpoint(brain_llm::EgressPolicy::Hosted)
        .expect("a well-formed endpoint");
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

/// An unsupported embedder kind is refused with the allowed and supplied kinds.
#[test]
fn unknown_embedder_kind_is_rejected() {
    let err = toml::from_str::<config::EmbedderConfig>("kind = \"other\"\nmodel = \"m\"")
        .expect_err("unknown kind must be rejected")
        .to_string();
    assert!(err.contains("`[embedder] kind`"), "{err}");
    assert!(err.contains("must be \"openai\""), "{err}");
    assert!(err.contains("got \"other\""), "{err}");
}

/// The embedder section refuses inline credentials and unrecognized fields.
#[test]
fn an_embedder_section_refuses_every_field_it_does_not_have() {
    let dir = tempfile::tempdir().unwrap();
    for (label, section) in [
        (
            "api_key",
            "[embedder]\nkind = \"openai\"\nbase_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\nkey_env = \"K\"\napi_key = \"sk-leaky-value\"\n",
        ),
        (
            "unexpected_field",
            "[embedder]\nkind = \"openai\"\nbase_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\nkey_env = \"K\"\nunexpected_field = true\n",
        ),
        (
            "unexpected_table",
            "[embedder]\nkind = \"openai\"\nbase_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\nkey_env = \"K\"\n\n[embedder.unexpected_table]\nenabled = true\n",
        ),
    ] {
        let cfg_toml = MINIMAL_CONFIG.replace(EMBEDDER_SECTION, section);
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
    let (cfg, _) =
        Config::load_with_env(&path, &HashMap::new()).expect("an undescribed model loads");
    assert_eq!(cfg.embedder.model(), "qwen3-embedding-8b");
}

#[test]
fn write_embed_hedge_defaults_to_a_tenth_of_passes_zero_turns_it_off_and_above_half_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tmp(&dir, MINIMAL_CONFIG);
    let (cfg, _) = Config::load_with_env(&path, &HashMap::new()).expect("minimal config loads");
    assert_eq!(cfg.shard.write_embed_hedge_percent, 10);
    assert_eq!(cfg.shard.write_embed_hedge().unwrap().percent(), 10);

    let env = HashMap::from([(
        "BRAIN__SHARD__WRITE_EMBED_HEDGE_PERCENT".to_owned(),
        "0".to_owned(),
    )]);
    let (cfg, _) = Config::load_with_env(&path, &env).expect("a zero share loads");
    assert_eq!(
        cfg.shard.write_embed_hedge().unwrap(),
        brain_ops::WriteEmbedHedge::Off
    );

    let env = HashMap::from([(
        "BRAIN__SHARD__WRITE_EMBED_HEDGE_PERCENT".to_owned(),
        "51".to_owned(),
    )]);
    let err = Config::load_with_env(&path, &env).unwrap_err();
    assert!(
        matches!(err, ConfigError::Invariant(ref m) if m.contains("write_embed_hedge_percent")),
        "got: {err:?}"
    );
}
