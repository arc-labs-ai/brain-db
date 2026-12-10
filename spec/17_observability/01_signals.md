# 17.01 Signals (Metrics, Logs, Traces)

> Brain exposes Prometheus metrics by shard and operation, structured logs, and sampled OpenTelemetry request traces with W3C context propagation.

## Metrics

The metrics Brain exposes — what they mean, how to read them, and why they exist.

## 1. The format

Brain emits metrics in OpenMetrics format (Prometheus-compatible) on the `/metrics` HTTP endpoint:

```
# HELP brain_requests_total Total requests.
# TYPE brain_requests_total counter
brain_requests_total{shard="0",op="encode",outcome="ok"} 12345
brain_requests_total{shard="none",op="recall",outcome="refused"} 7

# TYPE brain_stage_duration_seconds histogram
brain_stage_duration_seconds_bucket{shard="0",op="encode",stage="wal",le="0.001024"} 9000
brain_stage_duration_seconds_bucket{shard="0",op="encode",stage="wal",le="+Inf"} 12345
```

The endpoint is on a separate port from the data plane (default 9091).

## 2. The metric naming

Brain follows Prometheus conventions:

- All metrics start with `brain_`.
- `_total` suffix for counters.
- `_seconds` or `_ms` suffix for durations.
- `_bytes` suffix for sizes.
- Label keys are lowercase snake_case.

Per the [Prometheus naming guide](https://prometheus.io/docs/practices/naming/).

## 3. Request metrics

| Request path | Stages in order |
|---|---|
| Shard-served ENCODE | queue, admit, route, embed, wal, apply, index, respond |
| Shard-served RECALL | queue, admit, route, embed, plan, retrieve, rank, respond |
| Other shard-served operations | queue, admit, route, execute, respond |
| Refused at admit or route | Stages through the refusal, then respond |
| Failed mid-operation | Stages reached, then respond |
| Refused before shard service | No stages |

The receipt stage codes are 0 `queue`, 1 `admit`, 2 `route`, 3 `embed`,
4 `plan`, 5 `retrieve`, 6 `rank`, 7 `wal`, 8 `apply`, 9 `index`,
10 `execute`, and 11 `respond`.

The stage clock starts when the frame arrives on the connection task.
`queue` ends when the shard picks up the request. The clock moves to the shard
with the request, and each reached stage is marked once. `respond` runs from
the end of the last work stage to the shard's reply and is marked before the
receipt is built and folded into the recorder. Subsequent connection-level
frame encoding is outside the stages and `total_us`.

When counters are enabled, each shard folds a served request once into
`brain_requests_total{shard,op,outcome}` and
`brain_stage_duration_seconds{shard,op,stage}`. The outcome values are
`ok`, `refused`, and `failed`. The connection layer counts pre-shard refusals
with `shard="none",outcome="refused"`. SUBSCRIBE admission is counted at the
connection layer. Each request contributes once.

The shard owns its recorder. It uses fixed arrays of counters and 32 log₂
histogram buckets per operation and stage, allocated at boot. Folding uses
plain shard-local counters, without locks, allocations or awaits. Labels come
from closed operation, stage and outcome sets. Namespace and space are never
metric labels.

The counters and tracing switches can be updated through
[`PUT /v1/telemetry`](04_admin_ops.md#telemetry). With the Cargo feature
`telemetry` disabled, the recorder fold, request span building and span ring
compile out and the scrape omits the recording families. The stage clock,
receipts and receipt store operate in every build and switch state.

## 4. Server and shard metrics

```
brain_up                                      # 1 if accepting requests
brain_build_info{version=, git_commit=}
brain_config_info{shard_count=, arena_capacity_bytes=, hnsw_m=, embedder_model=}
brain_shards_total
```

`brain_up` is liveness only. `brain_build_info` and `brain_config_info` are
info-style gauges whose value is always `1`; the labels carry the payload, which
is what lets an operator join "this behaviour" to "this build and this config"
in a query.

## 5. Storage metrics

```
brain_arena_used_bytes{shard=}        # bytes backing allocated slots (occupied + tombstoned)
brain_arena_capacity_bytes{shard=}
brain_arena_slots_used{shard=}        # allocated (occupied + tombstoned)
brain_arena_slots_free{shard=}        # reclaimed, on the free list
brain_wal_size_bytes{shard=}
brain_wal_segments{shard=}
brain_metadata_size_bytes{shard=}
```

Note that `used` and `slots_used` both **include tombstoned** slots: they
measure what is allocated, not what is live. The difference between them and
the live memory count is the reclamation backlog, which is the thing worth
alerting on.

## 5a. Write-path metrics

Read write-stage timings from `brain_stage_duration_seconds{op="encode"}`.
Submission accounting uses a fixed array indexed by the closed write-phase
enum.

```
brain_writer_submit_total{shard=,phase=,outcome=}
brain_writer_submit_duration_seconds{shard=,phase=}
brain_writer_idempotency_total{shard=,outcome=}
brain_writer_wal_skip_total{shard=,phase=}
brain_writer_apply_errors_total{shard=,phase=,error=}
```

## 6. HNSW metrics

```
brain_hnsw_node_count{shard=}                 # active nodes
brain_hnsw_tombstone_count{shard=}            # tombstoned nodes
brain_hnsw_tombstone_ratio{shard=}            # tombstoned / (active + tombstoned), 0..1
```

The ratio is exposed as its own gauge rather than left to PromQL because it is
the alert threshold operators actually use, and computing it from two gauges
sampled at different instants produces spurious spikes.

## 7. Query and retrieval metrics

```
brain_query_total{shard=}                             # recalls served
brain_query_latency_ms{shard=}                        # end-to-end recall latency (histogram)
brain_query_outcome_total{shard=, outcome=}           # single | many | none
brain_query_rerank_invoked_total{shard=}              # recalls the rerank stage reordered
brain_query_fusion_k{shard=}                          # effective adaptive fusion-k, per served recall (histogram)

brain_retriever_invocations_total{shard=, retriever=} # semantic | lexical | graph
brain_retriever_candidates_total{shard=, retriever=}
brain_retriever_latency_ms{shard=, retriever=}        # per-lane wall-clock (histogram)
```

`brain_query_outcome_total` is the one to watch for retrieval quality: a rising
`none` share is the signal that reads are degrading, and it is visible without
any per-query inspection. `rerank_invoked_total` stays at zero on a default
deployment, since rerank ships disabled.

## 8. Extractor and derivation metrics

```
brain_extractor_drops_total{shard=}                      # encode-side enqueues dropped (channel full)
brain_extractor_cycle_duration_seconds{shard=}           # histogram
brain_extractor_tier_runs_total{shard=, tier=, status=} # per-tier outcome per memory
brain_extractor_items_written_total{shard=, item_kind=}  # typed-graph rows persisted, by item kind
brain_extractor_apply_dropped_total{shard=, reason=}     # real items the apply pass could not persist
brain_extractor_predicate_consolidated_total{shard=}     # open-vocab surface forms folded onto a near neighbour
brain_extractor_resolver_outcome_total{shard=, tier=}    # which resolver tier satisfied each mention
brain_extractor_llm_micro_usd_spent_total{shard=}        # LLM-tier spend, in 1e-6 USD
```

The three label vocabularies on this family are fixed sets
(`crates/brain-ops/src/metrics/histograms.rs:37-50`):

| Label | Family | Values |
|---|---|---|
| `tier` | `tier_runs_total` | `pattern`, `classifier`, `llm` |
| `status` | `tier_runs_total` | `ran`, `skipped`, `failed` |
| `item_kind` | `items_written_total` | `entity`, `statement`, `relation`, `mention`, `hype` |
| `tier` | `resolver_outcome_total` | `exact`, `alias`, `fuzzy`, `embedding`, `disambiguated`, `create` |

Note that `tier` means two different things across the two families it appears
on: extraction tiers on `tier_runs_total`, resolution strategies on
`resolver_outcome_total`. The second is not a subset of the first.

Predicates and relation types use open vocabulary: undeclared names are
interned rather than rejected for being absent from the active schema.
`apply_dropped_total` counts real items the apply pass could not persist;
a nonzero rate deserves investigation.

`llm_micro_usd_spent_total` is the cost surface. It is a counter in dollar-micro
units, so a spend rate is `rate(...)/1e6` dollars per second.

```
brain_auto_edge_edges_written_total{shard=}              # logical SimilarTo edges persisted
brain_auto_edge_neighbours_found_per_cycle{shard=}       # above-threshold neighbours per cycle (histogram)
brain_auto_edge_cycle_duration_seconds{shard=}
brain_auto_edge_drops_total{shard=}

brain_temporal_edge_edges_written_total{shard=}          # logical FollowedBy edges persisted
brain_temporal_edge_gap_seconds{shard=}                  # predecessor→memory gap distribution (histogram)
brain_temporal_edge_skipped_total{shard=, reason=}       # enqueues that produced no edge
brain_temporal_edge_cycle_duration_seconds{shard=}
brain_temporal_edge_drops_total{shard=}

brain_causal_edge_edges_written_total{shard=}            # logical Caused edges persisted
brain_causal_edge_skipped_total{shard=, reason=}
brain_causal_edge_predicate_whitelist_resolved{shard=}   # causal predicates resolved against the active schema
brain_causal_edge_cycle_duration_seconds{shard=}
brain_causal_edge_drops_total{shard=}

brain_statement_embed_cycles_total{shard=}
brain_statement_embed_rows_embedded_total{shard=}        # statements inserted into the statement HNSW
brain_statement_embed_rows_skipped_total{shard=}         # dropped without embedding (tombstoned, superseded)
brain_statement_embed_errors_total{shard=}               # embedder batch failures
brain_statement_embed_batch_duration_seconds{shard=}
```

Each derivation worker exposes the same four shapes — written, skipped, cycle
duration, and **drops**. `drops_total` is the one that matters structurally: it
counts enqueues lost because the worker's channel was full, which means the
write succeeded and its derivation silently did not happen. It should be zero.

`*_skipped_total` is the benign counterpart — an enqueue that legitimately
produced no edge — and carries a `reason` label so the two never have to be told
apart by guesswork.

## 8a. Derivation backlog metrics

The durable extraction queue — where an acknowledged write waits to become
statements, entities and relations:

```
brain_extraction_queue_depth{shard=}                # memories queued, awaiting the extractor
brain_extraction_queue_oldest_age_seconds{shard=}   # how long the oldest has waited
```

This is a separate family from `brain_extractor_*` for a structural reason:
those are worker counters, which vanish when the worker is off, while the queue
is a table on disk that keeps growing exactly then
(`crates/brain-server/src/metrics/format.rs:681-731`). A derivation outage is
invisible on the worker counters and obvious here.

Depth is the leading indicator, because writes arrive far faster than
derivation drains them. Age is the one that says how far a workspace has
already drifted from its own data: a memory that has waited an hour is a
question the system would now answer wrongly.

Both are read from shard metadata on each scrape, and a shard whose read
failed emits **no rows rather than zeros** — a fabricated `0` is a silent
all-clear, an absent series is a legible gap. That is why the queue has an
alert on *missing* series as well as on the values.

## 8b. Derivation admission metrics

What provider calls and prepared context are holding right now, and the budget
that bounds them (`crates/brain-server/src/metrics/format.rs:163-284`):

```
brain_llm_calls_in_flight                           # provider calls outstanding
brain_llm_bytes_in_flight                           # request payload bytes outstanding
brain_llm_peak_calls_in_flight                      # high-water mark since start
brain_llm_peak_bytes_in_flight                      # high-water mark since start

brain_derivation_prep_holds_in_flight               # prepared-context reservations
brain_derivation_prep_bytes_in_flight               # neighbour texts, candidate embeddings
brain_derivation_prep_peak_bytes_in_flight          # high-water mark since start

brain_derivation_bytes_in_flight                    # payload + prep, held together
brain_derivation_admission_budget_bytes             # what derivation may hold at once
brain_derivation_admission_available_bytes          # still admittable right now
```

Every one is a process-global gauge with **no `shard` label**. Shards are
share-nothing for data, but they face one provider over one connection pool, so
this pressure belongs to the process rather than to any shard.

`brain_derivation_bytes_in_flight` is the figure the budget actually bounds.
Payload and prep are metered apart because the remedies differ — payload
pressure is relieved by narrowing LLM fan-out, prep pressure by narrowing the
batch or the neighbour fan-out that feeds it — but they are admitted against
one budget, so neither pool alone tells an operator how close derivation is to
parking.

`available_bytes` sustained at zero means derivation is waiting on memory, not
on the provider. That is the distinction this family exists to draw: a backlog
with available budget is a slow provider, a backlog with no available budget is
a sizing problem.

The peak gauges are the sizing input. The budget is a byte bound, and the
footprint of one call — a long text with a large response schema is not the
same load as a one-liner at the same call count — is what the peaks measure.

## 8c. Degraded-read metrics

The one family that reports the store lying rather than failing:

```
brain_read_degraded_rows_total{reason=}   # rows returned with a part that could not be resolved
```

Two read projections name a row's vocabulary from a registry, and one resolves
a statement's citations from an overflow row. When the thing they read is gone,
**the read does not fail** — it returns the row with the missing part blanked,
because one broken row must not deny a caller the healthy rows beside it on the
same page (`crates/brain-ops/src/metrics/read_degrade.rs:1-30`).

The cost of that choice is that the degraded row is shaped like a healthy one.
An empty evidence list is an ordinary value for a statement that cites nothing,
and while an empty qname is a value no write can produce, a client has no way
to know that. **This family is the only signal that it happened.**

`reason` takes exactly three values
(`crates/brain-ops/src/metrics/read_degrade.rs:51-55`), and the split matters
because the remedies do not match:

| `reason` | What is missing | Whose problem |
|---|---|---|
| `predicate_qname_missing` | a statement's predicate has no registry row, so it projects with an empty predicate qname | the schema catalog |
| `relation_type_qname_missing` | a relation's type has no registry row, so the edge projects with an empty relation-type qname | the schema catalog |
| `evidence_overflow_missing` | a statement points at an evidence-overflow row the store no longer has, so it projects citing nothing | evidence storage |

Process-global, with **no `shard` label**: the counts answer "is the store
rotting, and how fast", which is a property of the process an operator scrapes.
Any sustained nonzero rate is worth investigating — the healthy value is zero.

## 9. Worker metrics

Every worker, whatever it does, exposes the same set:

```
brain_worker_cycles_total{shard=, worker=}
brain_worker_processed_total{shard=, worker=}
brain_worker_errors_total{shard=, worker=}
brain_worker_panics_total{shard=, worker=}      # a subset of errors_total
brain_worker_cycle_duration_ms{shard=, worker=} # most recent successful cycle
brain_worker_last_run_unixtime{shard=, worker=} # last attempted cycle: success, error, or caught panic
brain_worker_pending_work{shard=, worker=}      # last-observed estimate of outstanding work
```

The `worker` label is the worker's registry name, a fixed snake_case set
declared by `WorkerKind::name` in `crates/brain-workers/src/config.rs`
— `decay`, `access_boost`, `consolidation`, `hnsw_maintenance`,
`idempotency_cleanup`, `slot_reclamation`, `wal_retention`, `edge_scrub`,
`counter_reconcile`, `embedder_cache_evict`, `snapshot`, `backfill`,
`forget_cascade`, `schema_migration`, `supersession_sweeper`,
`statement_reclaim`, `frame_reclaim`, `predicate_gc`, `audit_log_sweeper`,
`llm_cache_sweeper`, `stale_extraction_detector`, `entity_gc`,
`entity_collect`, `auto_edge`, `extractor`, `temporal_edge`, `causal_edge`,
`statement_embed`, `confidence_sweep`, `ambiguity_resolver`,
`space_graph_warm`, `residency`. The name is the full word: `hnsw_maintenance`, not an
abbreviation of it.

A worker contributes rows only on shards where it is registered, so a selector
naming a worker that is disabled in a deployment returns nothing rather than
zero.

`brain_worker_panics_total` is broken out of `errors_total` rather than folded
into it because the two call for different responses: an error is a cycle that
failed and will retry, a panic is a bug. **Nonzero is worth alerting on.**

`last_run_unixtime` advances on a *failed* cycle too. A worker that is erroring
every cycle still looks alive on this gauge, which is intentional — the gauge
answers "is the scheduler running it", and `errors_total` answers "is it
working". A stalled worker is the one where this timestamp stops moving.

## 9a. Connection and frame metrics

```
brain_connections_active                        # currently in flight
brain_connections_total                         # lifetime accepts
brain_connections_closed_total{reason=}
brain_connections_rejected_total                # shed at accept by the admission gate (global or per-IP cap)
brain_frame_recv_total
brain_frame_send_total
brain_frame_size_bytes{direction=}              # recv | send (histogram)
```

`connections_rejected_total` counts connections refused *before* they became
connections, which is why it is separate from `closed_total` — a shed connection
never opened and would otherwise be invisible. It is a single labelless series:
the gate sheds at accept time, before the protocol has said anything that could
classify the reason (`crates/brain-server/src/metrics/format.rs:311-321`).

`closed_total` does carry `reason`, over five values — `bye`,
`protocol_error`, `timeout`, `eof`, `fatal`
(`crates/brain-server/src/network/connection.rs:269-270`). `bye` is an orderly
client goodbye; the other four are not.

Every family in this section is process-wide. None of them carries a `shard`
label: connections terminate at the connection layer, which fronts all shards.

## 9b. Tracing metrics

```
brain_trace_spans_sampled_total{shard}
brain_trace_spans_dropped_total{shard}
brain_trace_context_malformed_total
brain_tracing_export_errors_total
```

A full shard ring drops the new record and increments that shard's drop
counter. Malformed inbound trace context is counted by the server. Export
errors count failed or timed-out exports.

## 10. Resource metrics

Standard Linux process metrics, read from `/proc/self`:

```
process_cpu_seconds_total          # from /proc/self/stat
process_memory_resident_bytes      # VmRSS
process_memory_virtual_bytes       # VmSize
process_open_fds                   # entries in /proc/self/fd
process_uptime_seconds             # since admin-server start
process_start_time_seconds         # unix timestamp of process start
```

Mind the word order on the two memory gauges: resource first, then quality —
`process_memory_resident_bytes`, not `process_resident_memory_bytes`
(`crates/brain-server/src/metrics/format.rs:399-416`). The transposed spelling
is the one most dashboards reach for by reflex, and it returns an empty series.

A `/proc` read that fails emits **no** line rather than a zero, so these can be
legitimately absent on a scrape without anything being wrong with the process.

These are read on scrape rather than tracked continuously, which is why they are
standard-named and unprefixed: they describe the process, not Brain.

## 11. The "rate" derivations

Most metrics are counters. Rates (req/s, errors/s) are derived in PromQL:

```
rate(brain_requests_total{op="encode",outcome="ok"}[5m])
sum(rate(brain_requests_total[5m])) by (op)
```

The dashboards (next file) show these.

## 12. Histogram buckets

Default histogram bucket boundaries, in milliseconds:

```
1, 2.5, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, +Inf
```

Thirteen bounds plus the `+Inf` overflow bucket, so fourteen counts per
histogram (`crates/brain-server/src/metrics/histogram.rs:31-34`). The bounds are
**fixed in the binary**, not configurable: histogram bounds that differ between
deployments cannot be aggregated across them, and the whole point of exposing a
histogram rather than a quantile is that it aggregates.

Query latency families use the default bounds. The stage recorder indexes
fixed log₂ buckets using integer microseconds, caps the index at 31 and
exposes the histogram in seconds. Read the `le` values on the series.

A millisecond histogram accumulates its `_sum` scaled by 1000 and divides at
exposition, which is how the rendered `_sum` carries a decimal place without an
atomic float; byte and item histograms use a scale of 1 and their `_sum` is the
exact integer total (`crates/brain-server/src/metrics/histogram.rs:8-19`).
Bucketing is unaffected — only the `_sum` is scaled — so `histogram_quantile`
needs no adjustment.

## 13. Cardinality

Labels with high cardinality (per-space, per-session) create explosion. Brain avoids them in metrics:

- ✓ Shard label: low cardinality, one series per configured shard.
- ✓ Operation label: low cardinality, fixed operation set.
- ✓ Retriever / tier / worker / reason labels: low cardinality, fixed sets.
- ✗ `space_id`: high cardinality (up to 10⁶ per namespace); **never** a metric label.
- ✗ `session_id`: unbounded, client-chosen; never a metric label.
- ✗ `namespace`: bounded but tenant-identifying; not a metric label.

Per-space observability uses logs and the audit trail, not metrics. This is the
one rule in this file that is not a preference: a `space_id` label on a counter
multiplies every series by the tenant count, and on a shard serving a million
spaces that is a metrics-system outage, not a slow dashboard.

## 14. Sampling

Sampling is the design for two HNSW signals — search visits on every Nth
search, a recall-quality estimate on an hourly exact-search comparison — and
the sampling infrastructure those need does not exist yet, so neither series is
emitted. Three families are declared deferred in the same place and are
likewise absent from the body (`crates/brain-server/src/metrics/mod.rs:31-40`):
the HNSW sampling set (`brain_hnsw_search_visits`,
`brain_hnsw_recall_estimate`, the `brain_hnsw_rebuild_*` quantiles),
`brain_embedder_*` (needs instrumentation hooks inside the embedder), and
`brain_executor_*` (needs Glommio reactor counters). A query against any of
them returns empty.

Everything in the families above is every-event, which is affordable because
all of them are fixed-cardinality counters, gauges or fixed-bucket histograms
read on scrape. Volume is bounded by the label rules in the previous section
rather than by sampling.

The emitted stand-in for index quality is `brain_hnsw_tombstone_ratio`: a graph
thick with tombstones is one whose neighbour lists point at deleted nodes,
which is the mechanism behind most recall decay.

## 15. Labels: shard ID

Except for connection-layer request counts (`shard="none"`), the `shard` label is the shard's **index**, a small unsigned integer counting
from zero (`crates/brain-core/src/ids.rs:27`). It is not a UUID:

```
brain_arena_slots_used{shard="0"} 1234
brain_arena_slots_used{shard="1"} 987
```

Cardinality is therefore the configured shard count, which `brain_shards_total`
reports and `brain_config_info{shard_count=}` carries as a label — so a query
can check that every shard is reporting without knowing the deployment's size
in advance.

For dashboards, operators may add a friendly name via metric relabeling:

```
brain_arena_slots_used{shard="0", shard_name="prod-shard-0"} 1234
```

## 16. The `up` metric

`up` is Prometheus's own scrape-result series, not one Brain emits. It carries
the scrape job's labels — `job` and `instance` — and never a `shard` label:

```
up{job="brain-server", instance="10.0.0.4:9091"} 1
```

`up=0` means the server did not answer the scrape. Alerting on `up == 0`
catches outages, and because Brain halts the process on a fail-stop invariant
violation, a hard halt surfaces here rather than in any Brain-emitted series.

Brain also emits its own `brain_up`, always `1` while the `/metrics` handler is
answering (`crates/brain-server/src/metrics/format.rs:143-151`). It is a
liveness marker for "this body came from a live server", useful as the `and
on()` guard in a rule about a *missing* series — it cannot itself report `0`,
because a server that cannot answer cannot emit it.

## 17. The `_info` metrics

Static information, value always `1`, payload in the labels
(`crates/brain-server/src/metrics/format.rs:113-141`):

```
brain_build_info{version="1.0.0", git_commit="<sha>"} 1
brain_config_info{shard_count="16", arena_capacity_bytes="1073741824",
                  hnsw_m="16", embedder_model="bge-small-en-v1.5"} 1
```

Both are process-wide: `brain_config_info` describes the loaded config, so it
carries `shard_count` as a label rather than being emitted per shard. Label
names are snake_case throughout — `git_commit`, `hnsw_m` — and every label
value is a config knob rather than client input, which is what keeps the
cardinality bounded.

Because the value never moves, these families must be queried on their
**labels**. A change retires one label combination and starts another; it does
not change a value, so `changes(brain_config_info[1h])` is always zero. Count
distinct label sets over the window instead.

## 18. Histogram vs summary

Brain uses histograms (server-side aggregation friendly), not summaries (client-side quantiles).

Histograms work better with multi-replica deployments. Summaries don't aggregate across instances.

## 19. The metrics endpoint security

`/metrics` is unauthenticated — typical for Prometheus scraping, and the
endpoint carries no tenant-identifying labels by construction, so a scrape
leaks operational shape rather than customer data.

There is no auth knob on it. Isolation is by listener: the metrics endpoint
binds `[server] metrics_addr`, separate from both the data plane
(`listen_addr`) and the admin plane (`admin_addr`), which has its own mandatory
bearer token (`crates/brain-server/src/config/mod.rs:221-228`). Bind the
metrics listener to an interface the scraper can reach and nothing else can,
and firewall the port.

## 20. The metric catalog

| Family | Labels | Kind |
|---|---|---|
| `brain_stage_duration_seconds` | `shard,op,stage` | Histogram |
| `brain_requests_total` | `shard,op,outcome` | Counter |
| `brain_trace_spans_sampled_total` | `shard` | Counter |
| `brain_trace_spans_dropped_total` | `shard` | Counter |
| `brain_trace_context_malformed_total` | None | Counter |
| `brain_telemetry_enabled` | `switch` | Gauge |
| `brain_storage_io_bytes_total` | `shard,store,direction` | Counter |
| `brain_page_cache_misses_total` | `shard` | Counter |
| `brain_page_cache_fills_total` | `shard` | Counter |
| `brain_scrape_shard_timeouts_total` | None | Counter |
| `brain_receipt_store_entries` | `shard` | Gauge |
| `brain_receipt_store_evicted_total` | `shard` | Counter |

The request counter and stage histogram replace the former connection-layer
request families and writer stage-duration histogram.

For a scrape, each shard fills a snapshot buffer supplied and reused by the
scraper. A shard that misses the 250 ms timeout is omitted and the timeout
counter increments. The admin thread merges and formats snapshots. Blocking
storage metadata reads run on the blocking pool.

---

## Logs

How Brain emits structured logs.

## 21. The log format

Two formatters, selected by `[monitoring.logging] format`
(`crates/brain-server/src/bootstrap/logging.rs:23-28`):

- `compact` — one line per event, `<ts> <LEVEL> <target>: <message>`. The dev
  default; readable in a terminal.
- `json` — newline-delimited JSON. What production sets; ingestible by Loki,
  Elastic or Splunk.

Both are `tracing-subscriber`'s own formatters. **There is no custom
`FormatEvent` implementation anywhere in the engine**, so the JSON shape is the
library's and not Brain's: a `timestamp`, a `level`, the `target`, a `fields`
object holding `message` plus the event's own fields, and the enclosing span
context.

```json
{
  "timestamp": "2026-05-07T12:00:00.123456Z",
  "level": "INFO",
  "fields": { "message": "encode completed", "shard_id": 3, "duration_ms": 8 },
  "target": "brain_server::shard",
  "span": { "name": "client.request", "brain.space_id": "..." },
  "spans": [ { "name": "client.request", "...": "..." } ]
}
```

Three things to get right when writing a query against this:

- The keys are `timestamp`, `level`, `target`, `fields`, `span`, `spans`.
  There is no `ts`, no `logger` and no `msg`; the message is
  `fields.message`.
- `level` is uppercase — `INFO`, not `info`.
- An event's own fields are **nested under `fields`**, and the request's
  identity is on the enclosing span rather than on the event, so a per-space
  filter reads `.span["brain.space_id"]` (or searches `spans`), not a
  top-level key.

One JSON object per line. Readable with `jq`, ingestible by Loki / Elastic / Splunk.

## 22. The log levels

- **TRACE**: per-frame protocol details. Used during deep debugging.
- **DEBUG**: per-request details. Used during development.
- **INFO**: normal lifecycle events (startup, shutdown, worker cycles).
- **WARN**: unusual conditions (retries, dropped derivation enqueues, lagging
  fanout subscribers, capacity warnings).
- **ERROR**: errors that need attention (failed operations, refusals to start).

Default level: `info`, from `[monitoring.logging] level` — `config/dev.toml`
and `config/docker.toml` both set it explicitly. A deployment may use `warn` to
reduce volume.

There is exactly one level knob with one override: `[monitoring.logging] level`
is the source of truth and `BRAIN_LOG` overrides it at runtime. `RUST_LOG` is
deliberately **not** consulted (`crates/brain-server/src/bootstrap/logging.rs:30-38`)
— a second environment variable that silently wins over the configured level is
the kind of surprise that costs an hour mid-incident.

## 23. The destination

Logs go to stdout. Brain writes no log files and does not rotate anything —
redirection and retention are the deployment's job, which is what every
container runtime already does:

- A file, by shell redirection.
- A log aggregator, via stdout capture in containers.
- syslog, via the runtime's log driver.

Config:

```toml
[monitoring.logging]
level = "info"               # trace | debug | info | warn | error,
                             # or any EnvFilter directive string (§36)
output = "stdout"
format = "json"              # or "compact"
```

`format` takes exactly `compact` or `json`; an unrecognised string falls back
to `compact` with a warning at install time rather than failing
(`crates/brain-server/src/bootstrap/logging.rs:71-93`). `config/dev.toml` ships
`format = "json"`.

The config section is `[monitoring.logging]`, grouped with
`[monitoring.tracing]`, and it rejects unknown fields — a file naming a knob
that does not exist fails to load rather than silently ignoring it.

## 24. The fields

The formatter supplies four keys on every entry:

- `timestamp`: RFC 3339.
- `level`: severity, uppercase.
- `target`: the emitting Rust module path — `brain_server::network::dispatch`,
  `brain_workers::workers::decay`.
- `fields.message`: the human-readable message.

The event's own fields sit beside `message` inside `fields`. Field **names are
per call site, not a schema** — there is no central list and nothing enforces
one. The ones that recur:

- `shard_id` / `shard`: the runtime shard index, an integer counting from zero.
- `error` / `detail`: the failure's own text, which for a client-facing refusal
  is often the only place the real reason appears.
- `skipped`, `worker`, `lsn`, and per-worker counts.

Request log context carries the operation, effective space, shard and stream.
Under delegation it also carries the acting and principal identity. The
response envelope and receipt carry `server_request_id`.

## 25. The `target` hierarchy

There is no dotted `brain.*` logger namespace. The `target` is the **Rust
module path of the emitting code**, with underscores, which is also exactly
what the level directives in §36 match against:

- `brain_server::network::dispatch` — the connection layer and dispatch.
- `brain_server::shard` — shard spawn, recovery, shutdown.
- `brain_server::admin::...` — the admin handlers.
- `brain_workers::workers::<name>` — workers.
- `brain_storage::wal::...` — the WAL.
- `brain_index::...` — HNSW and lexical indexes.
- `brain_ops::...` — the write path and handlers.

Operators filter on that:

```
| jq 'select(.target | startswith("brain_workers"))'
```

Filtering at the source costs nothing by comparison —
`BRAIN_LOG=info,brain_workers=debug` keeps the volume out of the pipeline
entirely.

## 26. The per-level guidance

What logs at each level:

```
TRACE:
  - Per-frame send/receive.
  - Per-iteration of a search.

DEBUG:
  - Per-request begin/end.
  - Per-cycle of a worker.
  - Per-checkpoint.

INFO:
  - Brain startup / shutdown.
  - Each worker's hourly summary.
  - Each major event (rebuild started, snapshot created).

WARN:
  - Retries.
  - Slow operations, against the latency **targets** in chapter 19. No
    percentile has been measured, so a "slower than p99" line is slower than
    an intention.
  - Approaching capacity.
  - Recovered from transient error, including a dropped derivation enqueue and
    a lagging fanout subscriber.

ERROR:
  - Failed operations after retries.
  - Storage errors.
  - Crashes.
```

## 27. The "no PII" rule

Logs should not contain user data by default:

- ✗ Memory text.
- ✗ Cue text.
- ✓ Memory IDs (opaque).
- ✓ Counts and durations.

For debugging that requires user data, use TRACE level (which can be enabled selectively, with auth).

## 28. The audit log

Separate from the log stream, Brain keeps an audit trail in shard metadata —
not a file — and serves it on the admin plane at `GET /v1/audit` and
`GET /v1/audit/export`.

What it records is **extraction and entity resolution**: which extractor ran
against which memory, at which extractor and schema version, with what outcome,
cost and outputs (`crates/brain-metadata/src/tables/audit.rs:60-96`):

```jsonc
{
  "extractor_id": 3,
  "extractor_version": 2,
  "schema_version": 7,
  "started_at_unix_nanos": "...",
  "completed_at_unix_nanos": "...",
  "status": "success",          // or failure / skipped_filter /
                                // skipped_duplicate / skipped_disabled
  "status_reason": "",          // free-form; empty on success
  "outputs": [ /* entity / statement / relation ids */ ],
  "cost_micro_usd": 1420,       // 0 for the pattern and classifier tiers
  "input_hash": "blake3:...",   // BLAKE3 of the memory text
  "namespace": "acme"           // the tenant this extraction is billed to
}
```

Entries are append-only and time-ordered by a UUIDv7 key, and indexed three
ways — by memory, by extractor, by time — so an auditor can ask "what was
derived from this memory" as cheaply as "what happened in this window".

Two properties are worth stating plainly, because the trail is easy to
over-read:

- `input_hash` is there to **detect an edited memory**, which is what the
  idempotency probe uses it for. It is not a chain: no entry references its
  predecessor's hash, so the trail is append-only by construction and not
  cryptographically verifiable. Tamper evidence comes from exporting to
  append-only external storage.
- `namespace` is the one place a tenant id is durably recorded against cost.
  It matches the key the LLM spend ledger uses, so a namespace's model spend is
  this field summed with that ledger — the two must name the tenant
  identically. An unattributed row counts toward no namespace rather than
  toward a guessed one.

This is also the surface that answers the per-tenant questions metrics
deliberately cannot.

## 29. Audit log retention

Audit entries live in shard metadata, so retention is bounded by a worker
rather than by a log-rotation policy. The `audit_log_sweeper` worker runs daily
and hard-deletes rows past its retention window — **90 days by default**
(`crates/brain-workers/src/workers/audit_log_sweeper.rs:22`,
`crates/brain-workers/src/workers/audit_log_sweeper.rs:35`). It sweeps the extraction audit with
all three of its indexes, and the entity-resolution audit. There is no
`[audit]` config section; the sweeper is configured like any other worker.

Merge and unmerge audit rows are the exception: they live on a separate table
and are **kept forever**, untouched by the sweeper. Identity decisions stay
answerable indefinitely because a merge is not recoverable from anything else
in the store.

For retention longer than the sweeper's window, export: `GET /v1/audit/export`
hands the trail out for external storage, which is also where regulatory
retention (1–7 years) and tamper evidence belong, since neither is something a
metadata table should be asked to guarantee.

## 30. Log sampling — there is none

**Brain does not sample logs, and there is no knob to make it.** No sampling
rate, no per-level probability, no opt-in. Every event that passes the level
filter is emitted.

The only lever on log volume is the level, and it is a good one: the filter
takes `EnvFilter` directives (§36), so a noisy module is silenced without
touching the rest. Statement-level SQL-style tracing is not a concern here —
Brain has no SQL layer; its storage is redb and tantivy, and their per-operation
detail is behind `trace` on the owning module.

Request trace sampling is controlled separately (§42).

## 31. Per-request logging

Use the response envelope's `server_request_id` to identify an individual
request. When a `trace_id` is present, use it to look up sampled spans.

## 32. There is no adaptive log-rate control

Under load, log volume can become a problem, and **Brain does nothing about it
automatically**. There is no error-log rate limiter, no deduplication of a
repeated message, and no backpressure or drop policy on the log pipeline: a
failure mode that fires per request logs per request.

Two consequences worth planning for:

- A hot error path at `info` or above is unbounded output. The remedy is the
  level filter on that module, applied live via
  `POST /v1/config?key=monitoring.logging.level`.
- Writes to stdout are synchronous. A blocked or slow log consumer is
  back-pressure onto the thread that is logging, which is why production sets
  `format = "json"` and lets the container runtime's driver own the sink.

The pipeline that *does* drop under pressure is the trace exporter, and it
counts what it drops — `brain_trace_spans_dropped_total` (§9b, §51).

## 33. The "message" field guidance

Messages should be:

- Short (< 80 chars typical).
- Action-focused ("encode completed", "cache miss", "rebuild started").
- Avoid raw IDs/values in the message — those are in dedicated fields.

Bad:
```
"msg": "Encoded memory abc-123 in session xyz at 12:34:56 with salience 0.8"
```

Good:
```
"msg": "encode completed",
"memory_id": "abc-123",
"session_id": "xyz",
"salience": 0.8
```

## 34. Inbound trace context

Clients propagate W3C context in the native request envelope (§46). The
response's `trace_id` identifies the trace to query in the collector.

## 35. The "structured exception" handling

Errors include structured fields:

```json
{
  "ts": "...",
  "level": "error",
  "msg": "encode failed",
  "operation": "encode",
  "space_id": "...",
  "error": {
    "code": "LlmCredentialMissing",
    "message": "namespace has no registered LLM credential",
    "details": {
      "namespace": "acme"
    }
  }
}
```

Code, message, and details are separate fields. Operators can alert on specific codes.

The example uses a code that actually reaches clients: a namespace with no
registered provider key has its writes refused terminally, naming the namespace
(`crates/brain-ops/src/handlers/encode.rs:113`,
`crates/brain-ops/src/error.rs:35`).

**Do not alert on `QuotaExceeded` or `RateLimited`.** Brain enforces no
per-space quota and no rate limit: `OpError::QuotaExceeded` is constructed only
in a test (`crates/brain-ops/src/lib.rs:114`), so neither code is ever emitted
and an alert on either is dead. The limits that do refuse a write are physical
or per-field — arena capacity, disk, and the byte caps in
`crates/brain-ops/src/handlers/limits.rs`.

## 36. The "logger configuration" surface

Per-subsystem levels are set through the level string itself, which takes the
standard `EnvFilter` directive syntax rather than a separate config table:

```toml
[monitoring.logging]
level = "info,brain_server::network=debug,brain_index=warn"
```

The same string is what `BRAIN_LOG` carries, so a focused-debugging session
needs no config edit and no restart loop through a TOML file. Directives are
matched against Rust module paths, which is what `tracing` filters on.

## 37. The log retention default

Brain has no retention policy, because it owns no log files — it writes to
stdout and the surrounding system decides what to keep. Retention lives in the
container runtime's log driver, in the aggregator (Loki, Elastic), or in
whatever rotates the file the output is redirected into.

## 38. What flushes at shutdown

Logs need no flush step: they are written to stdout per event, not buffered by
Brain, so an event that has been emitted has left the process.

The process tracing provider flushes its own batches at shutdown. Request
records in the in-memory shard rings can be lost on abrupt process exit.

---

## Tracing

How Brain integrates with distributed tracing systems.

## 39. The tracing standard

Brain uses [OpenTelemetry](https://opentelemetry.io/) — the industry standard. Traces are exported in OTLP format to any compliant backend (Jaeger, Tempo, Honeycomb, Datadog, etc.).

## 40. The span hierarchy

A sampled shard-served request produces one request span and one child for
each marked stage (§3). The request span is a child of the incoming parent
span when valid W3C context arrives. Otherwise it is the trace root.

## 41. Recording and draining spans

The shard builds span records from the stage clock after responding. The
shard-owned ring has a fixed capacity set at boot. The exporter drains it
through a shard message with a caller-supplied buffer, then converts the
records and exports off-shard. The process OpenTelemetry layer handles
process spans. Request export uses the ring pipeline.

## 42. Sampling

The shard makes one sampling decision at request end, in this order.

1. With tracing off, skip span recording.
2. Keep a request with an incoming sampled parent.
3. Keep a refusal or any request with `total_us >= slow_threshold_us`.
4. Otherwise keep the request when
   `hash(server_request_id) % 1_000_000 < sample_ppm`.

The defaults are 10,000 parts per million and 250,000 microseconds. Both
thresholds are runtime settings (§43).

## 43. Trace identity and sampling

Admission assigns the trace ID before the sampling decision. For shard-served
requests, the response envelope includes that ID while tracing is enabled,
even when the sampler skips the spans. With tracing disabled or on refusal
before shard service, the response omits `trace_id`. Pre-shard refusals
produce no spans. See [runtime telemetry settings](04_admin_ops.md#telemetry).

## 44. The export

Traces are exported over **OTLP/HTTP** to a configured collector
(`crates/brain-server/src/config/mod.rs:1362-1386`):

```toml
[monitoring.tracing]
enabled = true
endpoint = "http://otel-collector:4318/v1/traces"
service_name = "brain-server"
```

The exporter sends OTLP/HTTP to the configured collector. `service_name`
becomes the OpenTelemetry `service.name` resource attribute. The
`enabled` setting provides the initial tracing switch, which defaults to
false.

## 45. Span identity and timing

The request span ID is the last eight bytes of the server request ID. Stage
span IDs replace its first byte with the stage code plus one. Span
timestamps come from the stage clock.

## 46. W3C propagation

Native clients send optional `trace_context` on the request envelope. It
carries `traceparent` (55 ASCII characters, W3C version `00`) and optional
`tracestate` (at most 512 bytes). The edge forwards incoming HTTP context
using the same envelope. A valid `traceparent` supplies the trace ID and
parent span ID. Without valid context, Brain uses the 16 bytes of
`server_request_id` as the root trace ID. Malformed `traceparent` increments
`brain_trace_context_malformed_total` and the request proceeds as if no
context arrived.

## 47. Cross-node propagation — not shipped

**Brain does not cluster**, so there is no cross-node call to propagate a
context across: no node, no membership, no node-to-node frame (see
[16.04](../16_sharding/04_clustered.md), which describes a subsystem that does
not exist).

## 48. Sampling propagation

A sampled parent forces the keep decision when tracing is enabled. Other
requests use the refusal, latency and deterministic sampling rules in §42.

## 49. Stage timing

Child spans show the timing of each marked stage. The stage histogram
aggregates these timings by shard, operation and stage.

## 50. Recording overhead

Request recording is benchmarked against a telemetry-feature-off build.
The stage clock remains active for receipts in both builds.

## 51. Export under pressure

Collector latency and availability affect the exporter task. Once the ring
fills, the shard drops new records and increments
`brain_trace_spans_dropped_total{shard}`. The shard continues serving
requests.

## 52. Cardinality

Request metrics use the closed label sets in §3. Use the response trace ID
for individual request investigations.

## 53. Context across executors

The connection task passes request identity, trace context and the stage clock
to the shard with the dispatched operation.

## 54. Trace lookup

Use the response envelope's `trace_id` to query the collector. A sampled
request with inbound context appears under the same trace ID as its caller.

## 55. Tracing disabled

The request stage clock still supplies receipt timings when tracing is
disabled. The shard skips request span recording and export.

## 56. Reading a trace

For a slow RECALL, inspect embed, plan, retrieve and rank. For a slow ENCODE,
inspect embed, WAL, apply and index. The queue and respond stages show time
around the operation itself.

---

*Continue to [`02_dashboards.md`](02_dashboards.md) for dashboards.*
