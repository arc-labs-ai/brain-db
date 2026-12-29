use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use brain_core::SpaceId;
use brain_plugins::{
    ConnectorPlugin, ConnectorRequest, ConnectorResponse, EnricherInput, EnricherOutput,
    EnricherPlugin, PluginError, PluginRegistry, PluginResult, RecallPlugin,
};
use serde_json::Value;

const CHILD_CASE: &str = "BRAIN_PLUGIN_PANIC_HOOK_CASE";
const CASE: &str = "plugin_hooks_contain_panics_under_the_abort_hook";
const SURVIVED: &str = "plugin-hooks-survived";

#[derive(PartialEq, Eq)]
enum PanicAt {
    Initialize,
    Enrich,
    Fetch,
    Shutdown,
    Never,
}

struct Probe {
    id: &'static str,
    panic_at: PanicAt,
    shut_down: AtomicBool,
}

impl Probe {
    fn new(id: &'static str, panic_at: PanicAt) -> Arc<Self> {
        Arc::new(Self {
            id,
            panic_at,
            shut_down: AtomicBool::new(false),
        })
    }
}

impl RecallPlugin for Probe {
    fn plugin_id(&self) -> &'static str {
        self.id
    }

    fn plugin_name(&self) -> &'static str {
        "Panic hook probe"
    }

    fn initialize(&self, _config: &Value) -> PluginResult<()> {
        assert!(self.panic_at != PanicAt::Initialize, "initialize panic");
        Ok(())
    }

    fn shutdown(&self) -> PluginResult<()> {
        self.shut_down.store(true, Ordering::Relaxed);
        assert!(self.panic_at != PanicAt::Shutdown, "shutdown panic");
        Ok(())
    }
}

impl EnricherPlugin for Probe {
    fn enrich(&self, _input: EnricherInput<'_>) -> PluginResult<EnricherOutput> {
        assert!(self.panic_at != PanicAt::Enrich, "enrich panic");
        Ok(EnricherOutput::zero())
    }
}

impl ConnectorPlugin for Probe {
    fn fetch(&self, _req: ConnectorRequest) -> PluginResult<ConnectorResponse> {
        assert!(self.panic_at != PanicAt::Fetch, "fetch panic");
        Ok(ConnectorResponse {
            items: Vec::new(),
            next_since_unix_nanos: 0,
        })
    }
}

fn assert_panicked<T: std::fmt::Debug>(
    result: &PluginResult<T>,
    expected_id: &str,
    expected_message: &str,
) {
    match result {
        Err(PluginError::Panicked { plugin_id, message }) => {
            assert_eq!(*plugin_id, expected_id);
            assert_eq!(message, expected_message);
        }
        other => panic!("expected Panicked, got {other:?}"),
    }
}

#[test]
fn plugin_hooks_contain_panics_under_the_abort_hook() {
    if std::env::var(CHILD_CASE).is_ok_and(|case| case == CASE) {
        brain_core::abort_on_uncontained_panics();
        let mut registry = PluginRegistry::new();

        let init = Probe::new("test:init", PanicAt::Initialize);
        let result = registry.register_enricher(init, &Value::Null);
        assert_panicked(&result, "test:init", "initialize panic");
        assert!(!registry.has_enrichers());

        let enrich = Probe::new("test:enrich", PanicAt::Enrich);
        let shutdown = Probe::new("test:shutdown", PanicAt::Shutdown);
        let later = Probe::new("test:later", PanicAt::Never);
        let fetch = Probe::new("test:fetch", PanicAt::Fetch);
        registry.register_enricher(enrich, &Value::Null).unwrap();
        registry
            .register_enricher(shutdown.clone(), &Value::Null)
            .unwrap();
        registry
            .register_enricher(later.clone(), &Value::Null)
            .unwrap();
        registry
            .register_connector(fetch.clone(), &Value::Null)
            .unwrap();

        let outcomes = registry.run_enrichers(EnricherInput {
            space_id: SpaceId::NIL,
            items: &mut Vec::new(),
            source_text: "",
            now_unix_nanos: 0,
        });
        assert_eq!(outcomes.len(), 3);
        assert_panicked(&outcomes[0].result, "test:enrich", "enrich panic");
        assert_eq!(outcomes[1].plugin_id, "test:shutdown");
        assert!(outcomes[1].result.is_ok());

        let result = registry.fetch_from_connector(
            "test:fetch",
            ConnectorRequest {
                query: String::new(),
                since_unix_nanos: None,
                max_items: 1,
            },
        );
        assert_panicked(&result, "test:fetch", "fetch panic");

        registry.shutdown_all();
        assert!(shutdown.shut_down.load(Ordering::Relaxed));
        assert!(later.shut_down.load(Ordering::Relaxed));
        assert!(fetch.shut_down.load(Ordering::Relaxed));

        println!("{SURVIVED}");
        return;
    }

    let output = Command::new(std::env::current_exe().expect("test binary path"))
        .args(["--exact", CASE, "--nocapture", "--test-threads=1"])
        .env(CHILD_CASE, CASE)
        .output()
        .expect("start plugin panic hook child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(
            output.status.signal(),
            None,
            "child terminated by signal: {}\n{stdout}\n{stderr}",
            output.status
        );
    }
    assert!(
        output.status.success() && stdout.lines().any(|line| line.ends_with(SURVIVED)),
        "child did not complete the panic probes: {}\n{stdout}\n{stderr}",
        output.status
    );
}
