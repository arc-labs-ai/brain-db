# Extraction worker IPC

The server sends extraction batches to the extraction worker over a Unix-domain
socket at `<data_dir>/run/extraction.sock`. The directory is private and the
socket has mode `0600`. The worker receives memory text and identifiers. The IPC carries no keys. Extraction runs after the write acknowledgement. Durable
derivation hints allow the server to retry a batch after a worker failure.

Each frame starts with a four-byte unsigned big-endian length that counts only
the following CBOR body. The body is a map with text keys. In version 1, the
request has this shape.

```text
{v: 1, batch_id: u64, model: str, labels: [str], threshold: f32,
 items: [{memory_id: bytes16, text: str}]}
```

The request model must equal the configured worker model. A mismatch returns
`bad_request`. `memory_id` is a CBOR byte string of exactly 16 bytes. A response echoes the
request's `batch_id` and contains exactly one of `ok` and `err`.

```text
{v: 1, batch_id: u64,
 ok: {items: [{memory_id: bytes16,
               spans: [{start: u32, end: u32, label: str, score: f32}]}]}}

{v: 1, batch_id: u64, err: {code: str, retryable: bool, message: str}}
```

The error codes are `overloaded`, `memory_limit`, `bad_request`, and `internal`.
A connection may pipeline up to `max_inflight_batches` requests. The server
uses `batch_id` to match replies to requests and treats a timeout or crash as a
retryable batch failure.

## Image artifacts

The worker binary is installed at `/usr/local/bin/brain-extraction-worker`.
The model bundle is under `/opt/brain/models/<model>`. The image ships the
default bundle, built with `brain-extraction-convert`.

- `q8_0` uses `encoder.gguf` and `model.safetensors` for the quantized and dense
  tensors respectively.
- `f16` uses `model-f16.safetensors` for all tensors.
- Both variants share the tokenizer and model configuration. `SHA256SUMS`
  contains the SHA-256 digests of both checkpoint variants and their shared
  files, with paths relative to the bundle directory. The worker verifies the
  files it loads on the first batch.
