# brain-extraction-convert

> Build-time packer and parity gate for the classifier model bundle.

Internal binary of **[Brain](../../README.md)**. Apache-2.0.

## What it does

The Brain image build splits the F16 safetensors checkpoint into a Q8_0 encoder
and a smaller dense checkpoint, then validates the bundle with the same
[worker](../brain-extraction-worker/README.md) binary that ships in the image.
The converter and the F16 reference stay in the build stages.

## Key modules

| Module | Role |
| --- | --- |
| `checkpoint` | Reads the source safetensors and stages the model and tokenizer configs. |
| `quantize` | Selects and quantizes encoder tensors to Q8_0 GGUF and writes the dense remainder. |
| `parity` | Runs the dense F16 reference, probes the worker over IPC, and compares labeled spans. |
| `manifest` | Writes the SHA-256 manifest for the bundle payload. |

## CLI

```text
brain-extraction-convert <source.safetensors> <output-dir> <worker-binary>
```

All three paths are required. The source's parent directory supplies model and
tokenizer configuration. The output directory must be absent and its parent
must exist. The worker path points to the release binary used for the probe.
The converter stages the bundle beside the output and renames it into place
after the parity check succeeds. [Converter entry point](src/main.rs)

In production, `brain-server` launches the worker lazily. The worker loads its
model on the first batch, exits after 300 idle seconds by default, and is
restarted on demand after a crash. Its default RSS limit is 512 MiB.
Production `threads = 0` uses cgroup-aware OS available parallelism minus
server shards, with a minimum of one. The converter's temporary worker uses
two threads and a 2 GiB RSS limit.
[Worker settings and lifecycle](../brain-extraction-worker/README.md) · [Probe launch](src/parity/worker.rs)

## Bundle and parity

The bundle contains `encoder.gguf`, `model.safetensors`, `config.json`,
`encoder_config/config.json`, `tokenizer.json`, `tokenizer_config.json`, and
`SHA256SUMS`. The manifest covers the six payload files. The worker verifies
those checksums before loading the staged model. [Weight loading](../brain-extraction-worker/src/weights/mod.rs)

The converter sends a length-prefixed CBOR batch envelope over the worker's private
Unix socket and correlates its response by batch ID. The comparison uses the
item index, byte offsets, and label from each returned span. At least 99% of
the union of reference and worker spans must match. The recorded corpus result
was 33/33. [IPC contract](../../spec/11_extractors/08_extraction_worker_ipc.md) · [Parity check](src/parity/agreement.rs)

## Metrics

The converter reports `W5 span agreement <matched>/<total>` on success.
In production the server exports the worker process gauge, start and restart
counters, and batch latency histogram. [Worker metrics](../brain-extraction-worker/README.md)

## Tests

The Docker build exercises real-model parity in the normal build path. To run
the ignored parity test independently, compile the release test binary in the
Linux runner. Run these commands from the Arc Labs work-tree root.

```sh
docker build -t brain:extraction-check brain-db
SRC=brain-db .work/bin/brain-db-cargo.sh test --locked --release --no-run \
    -p brain-extraction-convert --bin brain-extraction-convert -- parity::
```

Set `test_binary` to the Linux `/target/...` executable Cargo prints. Set
`reference_checkpoint` to the absolute host path of the dense F16 checkpoint
used to build the bundle. The image supplies the release worker and the packed
bundle. The isolated test container runs as root to read the packed checkpoint.

```sh
docker run --rm --init --user 0 --network none -v brain-db-target:/target:ro \
    --mount "type=bind,source=$reference_checkpoint,target=/reference.safetensors,readonly" \
    -e BRAIN_TEST_EXTRACTION_REFERENCE=/reference.safetensors \
    -e BRAIN_TEST_EXTRACTION_WORKER=/usr/local/bin/brain-extraction-worker \
    -e BRAIN_TEST_EXTRACTION_MODEL=/opt/brain/models/gliner2.5-multi-v1 \
    --entrypoint "$test_binary" brain:extraction-check \
    parity::agreement::q8_matches_f16_on_probe_corpus --ignored --nocapture
```

The [worker README](../brain-extraction-worker/README.md) gives the container
commands for the server's real-model lifecycle tests.

## Measured performance

2026-12-11 isolated Linux arm64 Q8 IPC pilot with four CPUs and a 512 MiB worker
limit. Baseline commit `99b7044d6314ffb938640c8ffeb679702cfe1bc8` and the recorded
task-196 working-tree build. These figures measure the resulting worker bundle.
[Benchmark record](../../../.work/findings/extraction-worker-perf.md)

| Batch / connections / threads | p99 ms, baseline → task 196 | Items/s, baseline → task 196 | Peak RSS KiB, baseline → task 196 |
| --- | ---: | ---: | ---: |
| 1 / 1 / 4 | 108.01 → 104.84 | 10.96 → 10.75 | 473,800 → 473,964 |
| 32 / 4 / 4 | 14,206.50 → 13,466.00 | 9.01 → 9.51 | 491,312 → 491,412 |
