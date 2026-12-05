# 11.07 Plugin Surface

> **Nothing drives this surface.** `brain-plugins` defines three compile-time
> traits and a registry to hold implementations of them. No crate in the
> workspace depends on `brain-plugins`, no production code path constructs a
> `PluginRegistry`, and the dispatch seam the write pipeline would call has no
> production call site. No connector implementation exists at all. What follows
> is the shape of the trait surface, not a description of a running subsystem.

## 1. What the surface is for

The pattern → classifier → LLM pipeline is opinionated. The traits exist as
entry points for behaviour that does not fit any of the three tiers — work that
*shapes* the input to extraction, or feeds it, rather than producing structured
Entities / Statements / Relations from text:

- Surface normalisation (emoji-to-text, casing, punctuation) applied to
  candidate items before persistence.
- Pulling raw memories from an external system (a drive, a repository, a chat
  export) so they can be encoded.

## 2. The three traits

`RecallPlugin` is the lifecycle base; the two concrete kinds extend it. The
name reflects that Brain's primitives are cognitive ops — every plugin
participates in the recall pathway, even when its own hook is on the encode
side.

```rust
pub trait RecallPlugin: Send + Sync {
    /// `vendor:plugin-name`. The registry de-duplication key and the
    /// audit-trail key.
    fn plugin_id(&self) -> &'static str;
    /// Human-readable, never a registry key.
    fn plugin_name(&self) -> &'static str;
    /// Called once at registry build time. An error blocks registration.
    fn initialize(&self, config: &serde_json::Value) -> PluginResult<()>;
    /// Optional; called on shard shutdown. Errors are logged, not fatal.
    fn shutdown(&self) -> PluginResult<()> { Ok(()) }
}

pub trait EnricherPlugin: RecallPlugin {
    fn enrich(&self, input: EnricherInput<'_>) -> PluginResult<EnricherOutput>;
}

pub trait ConnectorPlugin: RecallPlugin {
    fn fetch(&self, req: ConnectorRequest) -> PluginResult<ConnectorResponse>;
}
```

**EnricherPlugin** would sit between the extractor tiers' output and
persistence. `items` is borrowed mutably, so a plugin adds by pushing, drops by
retaining a filtered subset, and enriches by mutating in place:

```rust
pub struct EnricherInput<'a> {
    pub space_id: SpaceId,
    pub items: &'a mut Vec<ExtractedItem>,
    pub source_text: &'a str,
    pub now_unix_nanos: u64,
}

/// Counters for metrics and audit — not the items themselves.
pub struct EnricherOutput {
    pub items_added: u32,
    pub items_mutated: u32,
    pub items_dropped: u32,
}
```

`now_unix_nanos` is passed in rather than read from the clock so every enricher
in one batch sees the same timestamp.

**ConnectorPlugin** is the trait only. Its request and response types are
defined — `ConnectorRequest { query, since_unix_nanos, max_items }`,
`ConnectorResponse { items, next_since_unix_nanos }`, and a `ConnectorItem`
carrying `external_id`, `text`, `created_at_unix_nanos`, an optional
`source_url` and `tags` — and `crates/brain-plugins/README.md:14` states
plainly that no connectors ship. There is no Drive, GitHub or Slack connector
in the tree.

## 3. Registration

Registration is **compile-time**, through a registry value, not through free
functions:

```rust
let mut reg = PluginRegistry::new();
reg.register_enricher(Arc::new(EmojiNormalizer), &serde_json::Value::Null)?;
reg.register_connector(Arc::new(DirectoryConnector::new(..)), &config)?;
// then wrap in an Arc and hand it to the writer
```

Construction is two-phase: `new()` returns an empty registry, then each
`register_*` call checks that `plugin_id` is unique and runs the plugin's
`initialize` hook. Registration is **not** idempotent on id — a second
registration of the same id is refused with `PluginError::DuplicateId`, because
the id is the audit key and a collision makes an audit row ambiguous.

Enrichers are kept in registration order and run in it. Connectors are keyed by
`plugin_id` so a caller can route to a named one.

There is no dynamic-load path. Brain is a single-binary deployment, so a
deployment that wants a plugin builds a binary with the plugin crate added.

## 4. Execution surface

Plugins would run on the **writer's executor only** — the per-shard
single-writer task that owns that shard's redb, arena and HNSW. They must
therefore be synchronous and fast: a plugin must not spawn threads, block on a
Tokio task, or perform synchronous IO beyond a few microseconds, because any of
those stalls the shard's Glommio executor. Non-trivial work belongs in a
plugin-side cache or a pre-built index.

A plugin that holds an external connection is acceptable in principle — the
connection lives on the writer's executor — but the latency rule above is what
decides whether it is usable.

## 5. Panic-safe dispatch

Every `enrich` and every `fetch` call is wrapped in
`std::panic::catch_unwind`. A panicking plugin has its panic caught at the
dispatch boundary, converted to `PluginError::Panicked { plugin_id, message }`,
and logged at `warn`. The batch continues **fail-open**: the pipeline proceeds
with the items as the plugin left them, un-enriched and with no rollback. The
registry returns one `EnricherOutcome { plugin_id, result }` per registered
enricher, successful or not, in registration order, so a caller can attribute
metrics and audit rows without re-resolving the order.

A returned `Err` is treated the same way as a panic: logged at `warn`, recorded
in that plugin's outcome, and the batch carries on.

Plugins are third-party code; Brain's correctness guarantees do not extend to
"a buggy third-party plugin will not crash a shard". Catching the panic keeps
the shard's other work alive while making the failure visible.

Two ceilings bound a dispatch, both truncate-and-warn rather than refuse.
`MAX_ENRICHER_BATCH_ITEMS = 10_000` caps the item vector an enricher may leave
behind. On the connector side `req.max_items` is enforced by the **host**, not
trusted to the plugin, so an over-eager or hostile connector cannot flood the
encode pipeline with an unbounded `Vec<ConnectorItem>`.

## 6. Error surface

```rust
pub enum PluginError {
    /// `initialize` config is missing keys or has the wrong shape.
    /// Returned during registration; the plugin never executes.
    InvalidConfig { plugin_id: &'static str, message: String },
    /// Two plugins registered under one id.
    DuplicateId { plugin_id: &'static str },
    /// A fetch named a connector id that was never registered.
    ConnectorNotFound { id: String },
    /// The plugin panicked; the host caught it.
    Panicked { plugin_id: &'static str, message: String },
    /// The plugin reported a logical failure (upstream timeout, schema
    /// mismatch, budget exhausted).
    Failed { plugin_id: &'static str, message: String },
}
```

Five variants. There is no "skip this candidate" variant — an enricher that
wants to skip an item simply leaves it alone — and no variant that aborts shard
startup from inside `enrich` or `fetch`. `InvalidConfig` and `DuplicateId` are
the registration-time refusals; the other three arise at dispatch and are all
fail-open.

## 7. Idempotency

A plugin is expected to be idempotent on its inputs: the same input produces
the same mutation (enricher) or the same fetched result (connector). The trait
does not enforce it, and nothing in Brain checks it — it is a contract the
plugin author signs, and the plugin's own tests are where it is held.

## 8. Example

`crates/brain-plugins/tests/sample_emoji_normalizer.rs` carries an emoji
normaliser as a **test fixture**. It demonstrates the trait surface; it is not
a shipped plugin and nothing registers it.

## 9. Observability

There are no plugin metrics. The registry logs registration at `info` and every
failure and panic at `warn`, and `EnricherOutcome` carries the per-plugin
counters a host *could* fold into metrics or audit rows — but no host does,
because nothing dispatches enrichers in production.

## 10. What would have to be wired

For this surface to do anything, three things are missing:

1. A production construction of `PluginRegistry` on the shard-spawn path.
2. A call to the dispatch seam. `brain-extractors` exposes
   `enricher_hook::run_pipeline_enrichers`, and `PluginRegistry` implements the
   seam's `EnricherHook` trait, but `run_pipeline_enrichers`
   (`crates/brain-extractors/src/enricher_hook.rs:71`) is reached only by its
   own tests and the `lib.rs` re-export.
3. At least one `ConnectorPlugin` implementation, and a caller for
   `fetch_from_connector`.

Dynamic loading, sandboxing beyond Rust's memory safety plus the panic catch,
and any discovery mechanism are all out of scope.
