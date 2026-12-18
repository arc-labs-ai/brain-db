# Extraction worker IPC

The server sends extraction batches to the extraction worker over a Unix-domain
socket at `<data_dir>/run/extraction.sock`. The directory is private and the
socket has mode `0600`. The worker receives memory text and identifiers. The IPC carries no keys. Extraction runs after the write acknowledgement. Durable
derivation hints allow the server to retry a batch after a worker failure.

Each frame starts with a four-byte unsigned big-endian length that counts only
the following CBOR body. The body is a typed map with text keys. The reader refuses truncated bodies, unknown keys and trailing bytes. The request has this shape.

```text
{batch_id: u64, model: str, labels: [str], threshold: f32,
 items: [{memory_id: bytes16, text: str}]}
```

The request model must equal the configured worker model. A mismatch returns
`bad_request`. `memory_id` is a CBOR byte string of exactly 16 bytes. A response echoes the
request's `batch_id` and contains exactly one of `ok` and `err`.

```text
{batch_id: u64,
 ok: {items: [{memory_id: bytes16,
               spans: [{start: u32, end: u32, label: str, score: f32}]}]}}

{batch_id: u64, err: {code: str, retryable: bool, message: str}}
```

The error codes are `overloaded`, `memory_limit`, `bad_request`, and `internal`.
A connection may pipeline up to `max_inflight_batches` requests. The server
uses `batch_id` to match replies to requests and treats a timeout or crash as a
retryable batch failure. At cutover, stop the daemon, worker and parity
binaries together, close their sockets and discard in-flight batches.

## Detection batching

Derivation detects each memory separately, and the shard's classifier offload
gathers them. Every grouped detection request queues and waits for a
classifier lane within its own deadline. The request whose admission wins a
lane takes the oldest queued request and every later one that uses the same
model, up to the model's `batch_max` and one classifier frame of request
bytes, and classifies them in one call. The client sends those memories as
shared requests of up to `batch_max` items each, and each item keeps its own
labels and finding limit.

- Every queued request is answered once: by the batch that took it, or by its
  own refused admission while it is still queued.
- A request whose caller has gone, or whose deadline passed before its batch
  ran, is answered as deferred and is not sent to the worker.
- A request runs until the latest deadline among the memories it carries.
  A failed request answers each of its memories with that failure.

## Image artifacts

The worker binary is installed at `/usr/local/bin/brain-extraction-worker`.
The model bundle is under `/opt/brain/models/<model>`. The image ships the
default bundle, built with `brain-extraction-convert`.

The bundle contains `encoder.gguf` for the Q8_0 encoder, `model.safetensors` for
the remaining dense tensors, and the tokenizer and model configuration.
`SHA256SUMS` lists the SHA-256 digests with paths relative to the bundle
directory. The worker verifies the files it loads on the first batch.

The converter compares labeled spans against the dense F16 reference on a
fixed corpus. The image build requires at least 99% agreement. The reference
checkpoint stays in the build stage.
