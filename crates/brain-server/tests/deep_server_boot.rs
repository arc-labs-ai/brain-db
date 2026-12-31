//! Boot of the real `brain-server` binary, and the config overrides it reads.
//!
//! Guarantees this file proves:
//!
//! - **boot** — a deployment whose shard 1 cannot open (its `shard.uuid` no
//!   longer matches its arena) refuses the boot: the process exits non-zero
//!   within a bounded time, never logs `brain-server ready`, and its JSON log
//!   names the failing shard by `shard_id`, and only that shard.
//! - **config** — a `BRAIN__` override padded with whitespace is either
//!   trimmed or refused naming the variable, never turned into an opaque type
//!   error against the config file; override path segments are matched
//!   case-insensitively.
//!
//! The binary runs with a temp data dir, ports on `127.0.0.1:0`, the
//! extraction worker disabled and an embedder endpoint on a closed loopback
//! port: boot never waits on the embedder probe, and no provider is called.
//! Every child process is killed on every path, and every wait is bounded.
//!
//! Not covered here: that boot opens no idle space store (gap row 23). It
//! needs 25 spaces provisioned through the binary's data plane (keystore,
//! key mint, handshake, SPACE_CREATE frames), and boot logs no per-store open
//! event to count; a `boot_ms` ratio at 25 spaces is dominated by noise.

#![cfg(target_os = "linux")]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tempfile::TempDir;

use brain_server::config::{Config, ConfigError};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// The variable the boot config names for the embedder key.
const EMBED_KEY_VAR: &str = "DEEP_BOOT_EMBED_KEY";

/// A real boot: config, bounds, two shards and three listeners.
const READY_BUDGET: Duration = Duration::from_secs(60);

/// Signal to exit: the HTTP listeners' 2 s each plus the 30 s shard drain
/// budget, with margin.
const EXIT_BUDGET: Duration = Duration::from_secs(45);

/// A boot config for `data_dir`. `shard_count` of `None` leaves the count to
/// the environment or the machine.
fn boot_config(data_dir: &Path, shard_count: Option<u16>) -> String {
    let shard_count = shard_count.map_or_else(String::new, |n| format!("shard_count = {n}\n"));
    format!(
        r#"
[server]
listen_addr = "127.0.0.1:0"
metrics_addr = "127.0.0.1:0"
admin_addr = "127.0.0.1:0"

[egress]
allow_local_base_url = true

[storage]
data_dir = {data_dir:?}
{shard_count}
[shard]
arena_capacity_bytes = "8MiB"
wal_segment_size_bytes = "8MiB"

[hnsw]
m = 16
ef_search = 64
ef_construction = 200

[embedder]
kind = "openai"
base_url = "http://127.0.0.1:9/v1"
model = "text-embedding-3-small"
key_env = "{EMBED_KEY_VAR}"

[extraction.worker]
mode = "disabled"

[monitoring.logging]
level = "info"
format = "json"
output = "stdout"

[admin]
token = "deep-boot-admin-token"

[llm]
"#
    )
}

/// A deployment directory: the config file beside the data dir it names.
struct Deployment {
    root: TempDir,
}

impl Deployment {
    fn new(shard_count: Option<u16>) -> Self {
        let root = TempDir::new().expect("deployment dir");
        let deployment = Self { root };
        std::fs::write(
            deployment.config_path(),
            boot_config(&deployment.data_dir(), shard_count),
        )
        .expect("write config");
        deployment
    }

    fn config_path(&self) -> PathBuf {
        self.root.path().join("brain.toml")
    }

    fn data_dir(&self) -> PathBuf {
        self.root.path().join("data")
    }
}

/// A running `brain-server` child. Killed and reaped on drop.
struct Brain {
    child: Child,
    lines: mpsc::Receiver<String>,
    seen: Vec<String>,
    stderr: Arc<Mutex<String>>,
    exit: Option<ExitStatus>,
}

impl Brain {
    fn spawn(deployment: &Deployment, env: &[(&str, &str)]) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_brain-server"));
        command
            .arg("--config")
            .arg(deployment.config_path())
            .env_clear()
            .env(EMBED_KEY_VAR, "fixture-embed-key")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(path) = std::env::var_os("PATH") {
            command.env("PATH", path);
        }
        for (name, value) in env {
            command.env(name, value);
        }
        let mut child = command.spawn().expect("spawn brain-server");

        let stdout = child.stdout.take().expect("stdout");
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut stderr_pipe = child.stderr.take().expect("stderr");
        let stderr = Arc::new(Mutex::new(String::new()));
        let sink = stderr.clone();
        std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr_pipe.read_to_string(&mut text);
            sink.lock().unwrap().push_str(&text);
        });
        Self {
            child,
            lines,
            seen: Vec::new(),
            stderr,
            exit: None,
        }
    }

    /// Wait for a JSON log line whose `fields.message` is `message`, the
    /// process to exit, or `budget` to pass, whichever is first.
    fn wait_for_message(&mut self, message: &str, budget: Duration) -> Option<serde_json::Value> {
        let deadline = Instant::now() + budget;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            match self
                .lines
                .recv_timeout(left.min(Duration::from_millis(100)))
            {
                Ok(line) => {
                    self.seen.push(line.clone());
                    if let Some(json) = json_with_message(&line, message) {
                        return Some(json);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if self.poll_exit().is_some() {
                        self.drain_lines();
                        return self
                            .seen
                            .iter()
                            .find_map(|line| json_with_message(line, message));
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.wait_exit(budget);
                    return None;
                }
            }
        }
    }

    fn poll_exit(&mut self) -> Option<ExitStatus> {
        if self.exit.is_none() {
            self.exit = self.child.try_wait().expect("try_wait");
        }
        self.exit
    }

    /// Wait up to `budget` for the process to exit.
    fn wait_exit(&mut self, budget: Duration) -> Option<ExitStatus> {
        let deadline = Instant::now() + budget;
        while self.poll_exit().is_none() {
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        self.drain_lines();
        self.exit
    }

    /// Collect every stdout line written so far, giving the reader thread a
    /// moment to see the end of the pipe.
    fn drain_lines(&mut self) {
        let deadline = Instant::now() + Duration::from_millis(500);
        while let Ok(line) = self
            .lines
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            self.seen.push(line);
        }
    }

    /// SIGTERM, then wait up to `budget` for the process to exit.
    fn terminate(&mut self, budget: Duration) -> Option<ExitStatus> {
        if self.poll_exit().is_none() {
            let pid = libc::pid_t::try_from(self.child.id()).expect("pid fits pid_t");
            // SAFETY: `pid` is this test's own unreaped child.
            unsafe {
                libc::kill(pid, libc::SIGTERM);
            }
        }
        self.wait_exit(budget)
    }

    fn messages(&self, message: &str) -> Vec<serde_json::Value> {
        self.seen
            .iter()
            .filter_map(|line| json_with_message(line, message))
            .collect()
    }

    fn stderr(&self) -> String {
        self.stderr.lock().unwrap().clone()
    }

    fn transcript(&self) -> String {
        let tail: Vec<&str> = self
            .seen
            .iter()
            .rev()
            .take(40)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!(
            "stdout (last {} lines):\n{}\nstderr:\n{}",
            tail.len(),
            tail.join("\n"),
            self.stderr()
        )
    }
}

impl Drop for Brain {
    fn drop(&mut self) {
        if self.poll_exit().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn json_with_message(line: &str, message: &str) -> Option<serde_json::Value> {
    let json: serde_json::Value = serde_json::from_str(line).ok()?;
    (json["fields"]["message"] == message).then_some(json)
}

// ---------------------------------------------------------------------------
// Boot refusal
// ---------------------------------------------------------------------------

mod boot {
    use super::*;

    #[test]
    fn a_signalled_server_drains_its_connections_before_its_shards() {
        use std::io::Write;
        use std::net::{SocketAddr, TcpStream};

        let deployment = Deployment::new(Some(1));
        let mut brain = Brain::spawn(&deployment, &[]);
        let ready = brain
            .wait_for_message("brain-server ready", READY_BUDGET)
            .unwrap_or_else(|| panic!("server did not become ready\n{}", brain.transcript()));
        let address = |field: &str| -> SocketAddr {
            ready["fields"][field]
                .as_str()
                .expect("ready log has a listener address")
                .parse()
                .expect("listener socket address")
        };
        let _connection = TcpStream::connect_timeout(&address("data_addr"), READY_BUDGET)
            .expect("connect to data");

        let metrics_addr = address("metrics_addr");
        let io_budget = Duration::from_secs(1);
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let mut metrics = TcpStream::connect_timeout(&metrics_addr, io_budget)
                .expect("connect to metrics listener");
            metrics
                .set_read_timeout(Some(io_budget))
                .expect("read timeout");
            metrics
                .set_write_timeout(Some(io_budget))
                .expect("write timeout");
            metrics
                .write_all(b"GET /metrics HTTP/1.0\r\n\r\n")
                .expect("request metrics");
            let mut response = String::new();
            metrics.read_to_string(&mut response).expect("read metrics");
            if response
                .lines()
                .any(|line| line == "brain_connections_active 1")
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "native connection was never admitted"
            );
            std::thread::sleep(Duration::from_millis(10));
        }

        let exit = brain.terminate(EXIT_BUDGET).unwrap_or_else(|| {
            panic!(
                "server did not stop within {EXIT_BUDGET:?}\n{}",
                brain.transcript()
            )
        });
        assert_eq!(exit.code(), Some(0), "{}", brain.transcript());

        // Every listener bound at boot logs its own stop, in the reverse of
        // the order it was bound, and every listener stops before any shard.
        let listener = |line: &serde_json::Value| -> (String, String) {
            let fields = &line["fields"];
            (
                fields["role"].as_str().expect("listener role").to_owned(),
                fields["addr"].as_str().expect("listener addr").to_owned(),
            )
        };
        let mut bound: Vec<(String, String)> = brain
            .messages("listener bound")
            .iter()
            .map(listener)
            .collect();
        let stopped = brain.messages("listener stopped");
        for line in &stopped {
            let fields = &line["fields"];
            assert!(fields["connections"].is_u64(), "{}", brain.transcript());
            assert_eq!(
                fields["cancelled"].as_u64(),
                Some(0),
                "{}",
                brain.transcript()
            );
            assert!(fields["elapsed_ms"].is_u64(), "{}", brain.transcript());
        }
        let stopped_listeners: Vec<(String, String)> = stopped.iter().map(listener).collect();
        bound.reverse();
        assert_eq!(bound.len(), 3, "{}", brain.transcript());
        assert_eq!(stopped_listeners, bound, "{}", brain.transcript());
        let data = &stopped[0]["fields"];
        assert_eq!(data["role"].as_str(), Some("data"));
        assert_eq!(
            data["connections"].as_u64(),
            Some(1),
            "{}",
            brain.transcript()
        );
        assert!(data["tasks"].is_u64());

        let last_listener_index = brain
            .seen
            .iter()
            .rposition(|line| json_with_message(line, "listener stopped").is_some())
            .expect("listener stop logged");
        let shard_index = brain
            .seen
            .iter()
            .position(|line| json_with_message(line, "shard stopped").is_some())
            .expect("shard stop logged");
        let stop_index = brain
            .seen
            .iter()
            .position(|line| json_with_message(line, "brain-server stopped").is_some())
            .expect("server stop logged");
        assert!(last_listener_index < shard_index, "{}", brain.transcript());
        assert!(shard_index < stop_index, "{}", brain.transcript());
    }

    #[test]
    fn one_failing_shard_refuses_the_boot_and_names_it() {
        let deployment = Deployment::new(Some(2));

        // A first boot lays out both shards.
        {
            let mut brain = Brain::spawn(&deployment, &[]);
            let ready = brain.wait_for_message("brain-server ready", READY_BUDGET);
            assert!(
                ready.is_some(),
                "the first boot never became ready\n{}",
                brain.transcript()
            );
            assert_eq!(ready.unwrap()["fields"]["shards"], 2);
            let exit = brain.terminate(EXIT_BUDGET);
            assert!(
                exit.is_some(),
                "the first boot did not stop within {EXIT_BUDGET:?}\n{}",
                brain.transcript()
            );
        }

        // Shard 1's identity no longer matches its arena.
        let uuid = deployment.data_dir().join("1").join("shard.uuid");
        assert!(
            uuid.is_file(),
            "the layout the binary writes has {}",
            uuid.display()
        );
        std::fs::write(&uuid, [0u8; 16]).expect("overwrite shard 1's uuid");

        let mut brain = Brain::spawn(&deployment, &[]);
        let exit = brain.wait_exit(READY_BUDGET + EXIT_BUDGET);
        let transcript = brain.transcript();
        let exit = exit.unwrap_or_else(|| {
            panic!("a boot with a failing shard neither exited nor was refused\n{transcript}")
        });
        assert!(
            !exit.success(),
            "a boot with a failing shard exited {exit:?}\n{transcript}"
        );
        assert!(
            brain.messages("brain-server ready").is_empty(),
            "a boot with a failing shard reported ready\n{transcript}"
        );
        let failures = brain.messages("failed to spawn shard");
        assert_eq!(
            failures.len(),
            1,
            "exactly one shard failure is logged\n{transcript}"
        );
        assert_eq!(failures[0]["level"], "ERROR");
        assert_eq!(
            failures[0]["fields"]["shard_id"], 1,
            "the failure names shard 1\n{transcript}"
        );
        assert!(
            failures[0]["fields"]["error"].is_string(),
            "the failure carries its cause\n{transcript}"
        );
    }
}

// ---------------------------------------------------------------------------
// Env override values
// ---------------------------------------------------------------------------

mod config {
    use super::*;

    fn load(env: &[(&str, &str)]) -> Result<Config, ConfigError> {
        let deployment = Deployment::new(None);
        let env: HashMap<String, String> = env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        Config::load_with_env(deployment.config_path(), &env).map(|(cfg, _)| cfg)
    }

    #[test]
    fn a_padded_numeric_env_override_is_trimmed_or_names_its_variable() {
        for padded in [" 8", "8 ", "\t8\n"] {
            match load(&[("BRAIN__STORAGE__SHARD_COUNT", padded)]) {
                Ok(cfg) => assert_eq!(cfg.storage.shard_count, Some(8), "{padded:?} is read as 8"),
                Err(error) => assert!(
                    error.to_string().contains("BRAIN__STORAGE__SHARD_COUNT"),
                    "{padded:?} was refused without naming its variable: {error}"
                ),
            }
        }
    }

    #[test]
    fn mixed_case_env_segments_resolve_to_the_lower_case_field() {
        for key in [
            "BRAIN__STORAGE__SHARD_COUNT",
            "BRAIN__Storage__Shard_Count",
            "BRAIN__storage__shard_count",
        ] {
            let cfg = load(&[(key, "3")]).unwrap_or_else(|e| panic!("{key}: {e}"));
            assert_eq!(cfg.storage.shard_count, Some(3), "{key}");
        }
    }

    #[test]
    fn the_binary_boots_a_padded_numeric_override_trimmed_or_refuses_naming_its_variable() {
        let deployment = Deployment::new(None);
        let mut brain = Brain::spawn(&deployment, &[("BRAIN__STORAGE__SHARD_COUNT", " 1")]);
        match brain.wait_for_message("brain-server ready", READY_BUDGET) {
            Some(ready) => {
                assert_eq!(ready["fields"]["shards"], 1, "\" 1\" is read as 1");
                assert!(
                    brain.terminate(EXIT_BUDGET).is_some(),
                    "the boot did not stop\n{}",
                    brain.transcript()
                );
            }
            None => {
                let exit = brain.wait_exit(EXIT_BUDGET);
                assert!(
                    exit.is_some_and(|status| !status.success()),
                    "neither ready nor refused\n{}",
                    brain.transcript()
                );
                assert!(
                    brain.stderr().contains("BRAIN__STORAGE__SHARD_COUNT"),
                    "the refusal does not name the variable\n{}",
                    brain.transcript()
                );
            }
        }
    }
}
