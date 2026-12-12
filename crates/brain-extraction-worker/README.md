# brain-extraction-worker

> Linux subprocess for model-backed entity extraction.

Internal binary of **[Brain](../../README.md)**. Apache-2.0.

## What it does

Runs GLiNER inference for the classifier tier. In production, `brain-server`
starts the sibling binary on the first extraction batch. Run it through the
server in production. The [converter](../brain-extraction-convert/README.md)
prepares and verifies its model bundle at image build time.

## Key modules

| Module | Role |
| --- | --- |
| `batching` | Request validation, admission, lazy model loading, and Rayon dispatch. |
| `config` | Worker arguments, defaults, and thread-count resolution. |
| `model` | Model selection and the extraction model interface. |
| `model/gliner` | GLiNER window preparation, inference, and span decoding. |
| `protocol` | Typed request and response envelopes and length-prefixed CBOR framing. |
| `runtime` | Runtime pools, idle tracking, and RSS checks. |
| `server` | Unix socket binding, connections, and shutdown. |
| `weights` | Checksum verification, mapped GGUF, and checkpoint loading. |

## Configuration

The server reads `[extraction.worker]` and supplies the worker arguments.
`mode` defaults to `worker` and accepts `disabled` to turn off the worker.

| Server setting | Worker flag | Default |
| --- | --- | --- |
| Server data directory | `--data-dir` | Required by the worker. |
| `model` | `--model` | `gliner2.5-multi-v1` |
| | `--model-dir` | `/opt/brain/models/<model>` |
| `idle_timeout_sec` | `--idle-timeout-sec` | `300` |
| `threads` | `--threads` | `0` |
| Server shard count | `--shards` | `0` when omitted from the CLI. |
| `batch_max` | `--batch-max` | `16` |
| `max_inflight_batches` | `--max-inflight-batches` | `2` |
| `memory_limit_mb` | `--memory-limit-mb` | One tenth of the detected machine or cgroup memory ceiling, in MiB. The standalone worker requires the flag. |

`threads = 0` uses the OS-reported available parallelism, accounting for Linux
cgroup CPU limits, minus the server's shard count, with a minimum of one.
[Server defaults](../brain-server/src/config/mod.rs) · [Worker CLI](src/config/mod.rs)

## IPC and lifecycle

The server sends length-prefixed CBOR batches to
`<data_dir>/run/extraction.sock`. Responses echo the batch ID and return labeled
byte spans keyed by memory ID or a typed error. [IPC contract](../../spec/11_extractors/08_extraction_worker_ipc.md)

The worker loads and verifies the model on its first admitted batch and exits
after the configured idle interval. Later work starts it again. The server
treats crashes and IPC timeouts as retryable. The first replacement starts on
demand without delay. Consecutive faults delay later replacements, and a
successful batch resets the delay. The worker caches a model-load failure for
its lifetime and returns `model_unavailable`. The server retires that worker,
settles affected classifier batches and uses a separate bounded cooldown before
starting a replacement. Worker RSS checks can refuse a batch with a retryable
`memory_limit` response. [Server supervision](../brain-server/src/extraction_worker_client.rs) · [Admission](src/batching/mod.rs)

## Model bundle

`encoder.gguf` holds the Q8_0 encoder tensors. `model.safetensors` holds the
remaining dense tensors. The bundle also includes `config.json`,
`encoder_config/config.json`, `tokenizer.json`, `tokenizer_config.json`, and
`SHA256SUMS`. The worker checks the six payload files against the manifest
before loading weights. The image build requires at least 99% labeled-span
agreement with the F16 reference. The recorded result was 33/33.
[Weight loading](src/weights/mod.rs) · [Image build](../../Dockerfile)

## Metrics

The server exposes `brain_extraction_worker_up` (model loaded and serving gauge),
`brain_extraction_worker_cold_starts_total` (process starts),
`brain_extraction_worker_restarts_total` (starts after faults),
`brain_extraction_worker_model_load_failures_total` (batches rejected for
model load failure), and `brain_extraction_worker_batch_ms` (batch latency
histogram).
[Metric definitions](../brain-server/src/extraction_worker_client.rs)

## Tests

From the Arc Labs work-tree root, run the worker's focused tests in Linux.

```sh
for filter in protocol::tests runtime::idle::tests runtime::rss::tests; do
    SRC=brain-db .work/bin/brain-db-cargo.sh test --locked -p brain-extraction-worker \
        --bin brain-extraction-worker -- "$filter" || exit 1
done
```

Build an isolated image and compile the server's real-model IPC test binary.

```sh
docker build -t brain:extraction-check brain-db
SRC=brain-db .work/bin/brain-db-cargo.sh test --locked --no-run -p brain-server \
    --lib -- extraction_worker_client::tests::real_worker_
```

Set `test_binary` to the Linux `/target/...` executable printed by Cargo and
run it against the image's release worker and bundle. The isolated test
container runs as root to read the packed checkpoint.

```sh
docker run --rm --init --user 0 --network none --security-opt seccomp=unconfined \
    --ulimit memlock=-1 -v brain-db-target:/target:ro \
    -e BRAIN_TEST_EXTRACTION_WORKER=/usr/local/bin/brain-extraction-worker \
    -e BRAIN_TEST_EXTRACTION_MODEL=/opt/brain/models/gliner2.5-multi-v1 \
    --entrypoint "$test_binary" brain:extraction-check \
    extraction_worker_client::tests::real_worker_ --ignored --test-threads=1
```

## Measured performance

2026-12-11 isolated Linux arm64 Q8 IPC pilot with a four-CPU quota and a
512 MiB worker limit. Baseline commit `99b7044d6314ffb938640c8ffeb679702cfe1bc8`
and the recorded task-196 working-tree build. The pilot used short runs.
[Benchmark record](../../../.work/findings/extraction-worker-perf.md)

| Batch / connections / threads | p99 ms, baseline → task 196 | Items/s, baseline → task 196 | Peak RSS KiB, baseline → task 196 |
| --- | ---: | ---: | ---: |
| 1 / 1 / 4 | 108.01 → 104.84 | 10.96 → 10.75 | 473,800 → 473,964 |
| 32 / 4 / 4 | 14,206.50 → 13,466.00 | 9.01 → 9.51 | 491,312 → 491,412 |

The worker admits encoder windows by available activation memory and compute threads. It returns an item-scoped memory refusal when that item has a window larger than the activation budget. Other items in the request retain their predictions.
