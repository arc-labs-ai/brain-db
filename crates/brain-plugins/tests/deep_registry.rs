//! Failure isolation of `PluginRegistry`, through its public API only.
//!
//! Guarantees this file proves:
//!
//! - **Lifecycle panics:** a plugin whose `initialize` panics is refused
//!   with `PluginError::Panicked` and is not registered; a plugin whose
//!   `shutdown` panics does not stop `shutdown_all` from reaching every
//!   other plugin, and the panic does not escape. This is the crate's
//!   "every plugin call goes through `call_plugin`, which contains panics
//!   with `brain_core::contain`" contract.
//! - **Connector ids:** a second connector with a registered id is refused
//!   with `DuplicateId` before its `initialize` runs, and the first one
//!   keeps serving fetches.
//! - **Partial enrichment:** an enricher that mutates items and then panics
//!   is reported as `Panicked`, its writes stand (no rollback, as
//!   `EnricherPlugin::enrich` documents), and the next enricher runs on
//!   them.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use brain_core::SpaceId;
use brain_extractors::framework::item::{EntityMention, ExtractedItem};
use brain_plugins::{
    ConnectorItem, ConnectorPlugin, ConnectorRequest, ConnectorResponse, EnricherInput,
    EnricherOutput, EnricherPlugin, PluginError, PluginRegistry, PluginResult, RecallPlugin,
};
use serde_json::Value;

fn mention(text: &str) -> ExtractedItem {
    ExtractedItem::EntityMention(EntityMention {
        entity_type_qname: "fixture:Person".into(),
        text: text.into(),
        start: 0,
        end: text.len(),
        confidence: 0.5,
        extractor_id: 1,
    })
}

fn mention_text(item: &ExtractedItem) -> &str {
    match item {
        ExtractedItem::EntityMention(m) => &m.text,
        other => panic!("expected an EntityMention, got {other:?}"),
    }
}

fn request(max_items: u32) -> ConnectorRequest {
    ConnectorRequest {
        query: String::new(),
        since_unix_nanos: None,
        max_items,
    }
}

/// A configurable plugin: its id, what `initialize` and `shutdown` do, and
/// counters for how often each lifecycle hook ran.
struct Probe {
    id: &'static str,
    panic_on_initialize: bool,
    panic_on_shutdown: bool,
    initialized: Arc<AtomicUsize>,
    shut_down: Arc<AtomicUsize>,
    fetch_text: &'static str,
}

impl Probe {
    fn new(id: &'static str) -> Self {
        Self {
            id,
            panic_on_initialize: false,
            panic_on_shutdown: false,
            initialized: Arc::new(AtomicUsize::new(0)),
            shut_down: Arc::new(AtomicUsize::new(0)),
            fetch_text: "",
        }
    }

    fn panicking_initialize(mut self) -> Self {
        self.panic_on_initialize = true;
        self
    }

    fn panicking_shutdown(mut self) -> Self {
        self.panic_on_shutdown = true;
        self
    }

    fn fetching(mut self, text: &'static str) -> Self {
        self.fetch_text = text;
        self
    }
}

impl RecallPlugin for Probe {
    fn plugin_id(&self) -> &'static str {
        self.id
    }
    fn plugin_name(&self) -> &'static str {
        "Probe"
    }
    fn initialize(&self, _config: &Value) -> PluginResult<()> {
        self.initialized.fetch_add(1, Ordering::SeqCst);
        if self.panic_on_initialize {
            panic!("initialize boom");
        }
        Ok(())
    }
    fn shutdown(&self) -> PluginResult<()> {
        self.shut_down.fetch_add(1, Ordering::SeqCst);
        if self.panic_on_shutdown {
            panic!("shutdown boom");
        }
        Ok(())
    }
}

impl EnricherPlugin for Probe {
    fn enrich(&self, _input: EnricherInput<'_>) -> PluginResult<EnricherOutput> {
        Ok(EnricherOutput::zero())
    }
}

impl ConnectorPlugin for Probe {
    fn fetch(&self, _req: ConnectorRequest) -> PluginResult<ConnectorResponse> {
        Ok(ConnectorResponse {
            items: vec![ConnectorItem {
                external_id: self.id.to_string(),
                text: self.fetch_text.to_string(),
                created_at_unix_nanos: 0,
                source_url: None,
                tags: Vec::new(),
            }],
            next_since_unix_nanos: 1,
        })
    }
}

mod lifecycle_panics {
    use super::*;

    #[test]
    fn a_panicking_initialize_is_reported_not_propagated() {
        let mut reg = PluginRegistry::new();

        let enricher = Arc::new(Probe::new("test:init-panic-enricher").panicking_initialize());
        let registered = catch_unwind(AssertUnwindSafe(|| {
            reg.register_enricher(enricher.clone(), &Value::Null)
        }));
        let result = registered.expect("a panic in initialize escaped register_enricher");
        match result {
            Err(PluginError::Panicked { plugin_id, message }) => {
                assert_eq!(plugin_id, "test:init-panic-enricher");
                assert!(message.contains("initialize boom"), "message: {message}");
            }
            other => panic!("expected Panicked, got {other:?}"),
        }
        assert_eq!(
            reg.enricher_count(),
            0,
            "a plugin whose initialize panicked was registered"
        );

        let connector = Arc::new(Probe::new("test:init-panic-connector").panicking_initialize());
        let registered = catch_unwind(AssertUnwindSafe(|| {
            reg.register_connector(connector.clone(), &Value::Null)
        }));
        let result = registered.expect("a panic in initialize escaped register_connector");
        assert!(
            matches!(
                result,
                Err(PluginError::Panicked {
                    plugin_id: "test:init-panic-connector",
                    ..
                })
            ),
            "expected Panicked, got {result:?}"
        );
        assert_eq!(reg.connector_count(), 0);

        // The registry stays usable after both refusals.
        let healthy = Arc::new(Probe::new("test:healthy"));
        reg.register_enricher(healthy, &Value::Null)
            .expect("a healthy plugin registers after a panicking one");
        assert_eq!(reg.enricher_ids(), vec!["test:healthy"]);
    }

    #[test]
    fn one_panicking_shutdown_does_not_skip_the_rest() {
        let mut reg = PluginRegistry::new();
        let first = Probe::new("test:shutdown-panics").panicking_shutdown();
        let second = Probe::new("test:shutdown-after-panic");
        let connector = Probe::new("test:connector-after-panic");
        let first_calls = first.shut_down.clone();
        let second_calls = second.shut_down.clone();
        let connector_calls = connector.shut_down.clone();

        reg.register_enricher(Arc::new(first), &Value::Null)
            .expect("register first enricher");
        reg.register_enricher(Arc::new(second), &Value::Null)
            .expect("register second enricher");
        reg.register_connector(Arc::new(connector), &Value::Null)
            .expect("register connector");

        let outcome = catch_unwind(AssertUnwindSafe(|| reg.shutdown_all()));

        assert_eq!(first_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            second_calls.load(Ordering::SeqCst),
            1,
            "the enricher after the panicking one was never shut down"
        );
        assert_eq!(
            connector_calls.load(Ordering::SeqCst),
            1,
            "the connector was never shut down after an enricher panicked"
        );
        assert!(outcome.is_ok(), "a panic in shutdown escaped shutdown_all");
    }
}

mod connector_ids {
    use super::*;

    #[test]
    fn a_duplicate_connector_id_is_rejected() {
        let mut reg = PluginRegistry::new();
        let original = Probe::new("test:dup-connector").fetching("original");
        let impostor = Probe::new("test:dup-connector").fetching("impostor");
        let impostor_inits = impostor.initialized.clone();

        reg.register_connector(Arc::new(original), &Value::Null)
            .expect("first registration");
        let err = reg
            .register_connector(Arc::new(impostor), &Value::Null)
            .expect_err("a second connector with the same id is refused");

        assert!(
            matches!(
                err,
                PluginError::DuplicateId {
                    plugin_id: "test:dup-connector"
                }
            ),
            "expected DuplicateId, got {err:?}"
        );
        assert_eq!(
            impostor_inits.load(Ordering::SeqCst),
            0,
            "a refused connector's initialize ran"
        );
        assert_eq!(reg.connector_count(), 1);
        assert_eq!(reg.connector_ids(), vec!["test:dup-connector".to_string()]);

        let resp = reg
            .fetch_from_connector("test:dup-connector", request(10))
            .expect("the original connector still serves");
        assert_eq!(resp.items.len(), 1);
        assert_eq!(resp.items[0].text, "original");
    }

    #[test]
    fn an_enricher_id_does_not_collide_with_a_connector_id() {
        // Enrichers and connectors are separate namespaces in the registry.
        let mut reg = PluginRegistry::new();
        reg.register_connector(Arc::new(Probe::new("test:shared-id")), &Value::Null)
            .expect("connector registers");
        reg.register_enricher(Arc::new(Probe::new("test:shared-id")), &Value::Null)
            .expect("an enricher with a connector's id registers");
        assert_eq!(reg.connector_count(), 1);
        assert_eq!(reg.enricher_ids(), vec!["test:shared-id"]);
    }
}

mod partial_enrichment {
    use super::*;

    /// Renames the first item, appends one, then panics.
    struct HalfDone;

    impl RecallPlugin for HalfDone {
        fn plugin_id(&self) -> &'static str {
            "test:half-done"
        }
        fn plugin_name(&self) -> &'static str {
            "HalfDone"
        }
        fn initialize(&self, _config: &Value) -> PluginResult<()> {
            Ok(())
        }
    }

    impl EnricherPlugin for HalfDone {
        fn enrich(&self, input: EnricherInput<'_>) -> PluginResult<EnricherOutput> {
            if let Some(ExtractedItem::EntityMention(m)) = input.items.first_mut() {
                m.text = "renamed".into();
            }
            input.items.push(mention("appended"));
            panic!("half done boom");
        }
    }

    /// Records the texts it was handed, then leaves them alone.
    struct Witness {
        seen: std::sync::Mutex<Vec<String>>,
    }

    impl RecallPlugin for Witness {
        fn plugin_id(&self) -> &'static str {
            "test:witness"
        }
        fn plugin_name(&self) -> &'static str {
            "Witness"
        }
        fn initialize(&self, _config: &Value) -> PluginResult<()> {
            Ok(())
        }
    }

    impl EnricherPlugin for Witness {
        fn enrich(&self, input: EnricherInput<'_>) -> PluginResult<EnricherOutput> {
            let texts = input
                .items
                .iter()
                .map(|i| mention_text(i).to_string())
                .collect();
            *self.seen.lock().expect("witness lock") = texts;
            Ok(EnricherOutput::zero())
        }
    }

    #[test]
    fn an_enricher_that_panics_mid_mutation_leaves_items_as_documented() {
        let witness = Arc::new(Witness {
            seen: std::sync::Mutex::new(Vec::new()),
        });
        let mut reg = PluginRegistry::new();
        reg.register_enricher(Arc::new(HalfDone), &Value::Null)
            .expect("register half-done");
        reg.register_enricher(witness.clone(), &Value::Null)
            .expect("register witness");

        let mut items = vec![mention("original"), mention("untouched")];
        let outcomes = reg.run_enrichers(EnricherInput {
            space_id: SpaceId::NIL,
            items: &mut items,
            source_text: "irrelevant",
            now_unix_nanos: 1,
        });

        assert_eq!(outcomes.len(), 2, "one outcome per enricher");
        assert_eq!(outcomes[0].plugin_id, "test:half-done");
        match &outcomes[0].result {
            Err(PluginError::Panicked { plugin_id, message }) => {
                assert_eq!(*plugin_id, "test:half-done");
                assert!(message.contains("half done boom"), "message: {message}");
            }
            other => panic!("expected Panicked, got {other:?}"),
        }
        assert_eq!(outcomes[1].plugin_id, "test:witness");
        assert!(outcomes[1].result.is_ok());

        // No rollback: the writes made before the panic stand, in order.
        let texts: Vec<&str> = items.iter().map(mention_text).collect();
        assert_eq!(texts, vec!["renamed", "untouched", "appended"]);
        // The next enricher ran on the partially enriched batch.
        assert_eq!(
            *witness.seen.lock().expect("witness lock"),
            vec!["renamed", "untouched", "appended"]
        );
    }
}
