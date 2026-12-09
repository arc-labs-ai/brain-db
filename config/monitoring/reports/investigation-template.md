# Brain monitoring investigation

**Question** — [What are you investigating?]

**Time range** — [Start and end in UTC]

**Instance and workload** — [Instance, traffic source, and workload during the range]

## Dashboards, traces and profiles used

Replace the placeholders with links for the investigation's time range and instance.

- [Overview](https://grafana.example.invalid/d/brain-overview)
- [Attribution](https://grafana.example.invalid/d/brain-attribution)
- [Pipeline](https://grafana.example.invalid/d/brain-pipeline)
- [Drill-down](https://grafana.example.invalid/d/brain-drilldown)
- [Memory-growth watch](https://grafana.example.invalid/d/brain-memory-growth)
- [Tempo trace](https://grafana.example.invalid/explore) — [Paste the trace link and record the trace ID]
- [Pyroscope flame graph](https://grafana.example.invalid/explore) — [Paste the profile link and record the profile type]

## Findings

### Where does time go per operation?

**Panels** — Pipeline → RECALL Mean Time per Request by Stage and ENCODE Mean Time per Request by Stage. Use the Drill-down Stages row for stage p99.

**Measured facts** — [Operation, stage duration and statistic, request volume, and panel or trace link]

**Likely explanation** — [What accounts for the observed time and how confident are you?]

### Which worker or operation uses the most CPU?

**Panel** — Attribution → CPU row, busy time by worker and operation.

**Measured facts** — [Worker or operation, CPU rate and unit, and panel or profile link]

**Likely explanation** — [What work likely accounts for the CPU use?]

### Which file class does the most disk I/O?

**Panel** — Attribution → Disk row, bytes per second by file class and direction.

**Measured facts** — [File class, read and write rates, and panel link]

**Likely explanation** — [What activity likely accounts for the observed I/O?]

### What is memory made of?

**Panels** — Attribution → Memory row, memory by structure, unattributed memory and RSS. For trends, use Memory-growth watch's structure and unattributed slope panels.

**Measured facts** — [Bytes by structure, unattributed bytes, RSS, and panel link]

**Likely explanation** — [What likely accounts for the largest categories or changes?]

### Do the three suspected slowdowns occur during normal use, and how often?

**Panels** — Pipeline → Refusals by Reason and Operation, Postings Rebuild Rate by Shard, and Postings Rebuild Duration by Shard. For the 4096-row scan budget, use a Prometheus Explore panel for `brain_recall_rows_scanned_total` and add a trace link with per-request evidence if available.

**Measured facts**

- Owner-busy refusals — [Count or rate by operation, request volume, and panel link]
- Postings rebuild after writes — [Rebuild frequency and duration, timing relative to writes, and panel or trace links]
- 4096-row scan budget — [Aggregate rows scanned, any observed per-request budget hits, sample size, and query or trace links. Record hit frequency as unknown if the available evidence only gives aggregate rows.]

**Likely explanation** — [For each suspected slowdown, describe the evidence tying it to latency and any remaining uncertainty.]

## Monitoring overhead

Record the baseline and full-monitoring measurements under the same workload and test conditions. Note both measurement windows and link the evidence.

| Metric | Before monitoring | Full monitoring | Change | Budget | Within budget? | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Idle CPU | | | | | | |
| RSS (MiB) | | | | | | |
| RECALL p99 (ms) | | | | | | |
| ENCODE p99 (ms) | | | | | | |

## Open questions

- [What remains uncertain, and what evidence would resolve it?]
