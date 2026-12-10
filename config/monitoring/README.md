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

## Local monitoring

The `monitoring` Compose profile is opt-in for local use only. Alloy runs
privileged, shares the host PID namespace, and mounts the Docker socket.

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
