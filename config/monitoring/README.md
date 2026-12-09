# Brain monitoring

`brain-server` enables the Cargo feature `telemetry` by default. Build with
`-p brain-server --no-default-features` to compile out optional telemetry
recording. See [the server feature declarations](../../crates/brain-server/Cargo.toml#L15-L17).

Set `BRAIN__MONITORING__TELEMETRY__LEVEL` before starting the server to select
the recording tier. The [monitoring configuration](../../crates/brain-server/src/config/mod.rs#L1818-L1834)
accepts the following values.

| Level | Recording |
| --- | --- |
| `counters` | Counters |
| `timers` (default) | Counters and stage timing |
| `detailed` | Adds per-poll busy time for the Resources dashboard's Busy Time by Work and Shard panel |

The [telemetry timer guards](../../crates/brain-telemetry/src/timer.rs)
apply the stage and per-poll timing tiers.

## Gateway → Brain (Phase 4)

The `Gateway → Brain` dashboard (`grafana/dashboards/gateway-brain.json`, uid
`arc-gateway-brain`) follows one call from the gateway into Brain. It shows
the call history from ClickHouse `analytics.analytics_events` in the Calls
table, and the gateway's Brain client metrics (job `gateway`, scraped from
`arc-gateway:9092`): requests in flight, request rate and duration, engine
calls, pool acquisitions and credential cache, summed over all gateway pools.
Each call links to its gateway trace by request id and to Brain traces in
Tempo.

The Calls table and the gateway panels need the work-tree root stack, which
runs the gateway (`arc-gateway`) and ClickHouse (`arc-clickhouse`). In this
repository's standalone stack they show no data.

The Brain-traces link is approximate: it searches Brain traces with the same
namespace, operation and time window as the call, not an exact request id.

## Phase 5 dashboards, rules and report

| Dashboard UID | Use |
| --- | --- |
| `brain-overview` | Health, stage latency and resource use |
| `brain-attribution` | CPU, disk, memory and provider activity |
| `brain-drilldown` | Operations, stages, shards, traces and profiles |
| `brain-memory-growth` | Memory trends by structure and unattributed memory |

- [Recording rules](alerts/brain-recording-rules.yml)
- [Alert rules](alerts/brain-rules.yml)

From `config/monitoring`, run the Phase 5 alert cases with `promtool`.

```sh
promtool test rules alerts/tests/phase5-rules.test.yml
```

Use the [investigation report template](reports/investigation-template.md) to
record measurements, evidence links and likely explanations.
