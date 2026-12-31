# brain-embed

> The embedding surface for Brain: the dispatcher trait, the cue cache and the
> model fingerprint.

Internal workspace crate of **[Brain](../../README.md)** — a memory database for
AI agents. Not published to crates.io; consumed by other `brain-*` crates and
ultimately `brain-server`. Apache-2.0.

## What it does

The substrate owns the embedding model — clients send text, the server embeds it
through the one endpoint the deployment configured, and every stored vector is
1024 lanes of `f32` on the unit sphere.

This crate owns what is the same whoever serves the model: the `Dispatcher`
trait every embedder implements, the width and the L2 normalisation a stored
vector satisfies, the byte-bounded cue cache that absorbs repeated cues, the
fingerprint a stored vector is stamped with, and the pass bound a shard admits
against.

The HTTP client that reaches an endpoint lives in `brain-llm`, which depends on
this crate, so `reqwest` and `tokio` stay out of this one.

## Key modules

| Module | Role |
|---|---|
| `dispatcher` | Caller-facing surface: the `Dispatcher` trait, `CueCache` (one byte-bounded LRU keyed per namespace, credential, model, role and text under a per-process secret), `BGE_QUERY_PREFIX`. |
| `vector` | `VECTOR_DIM` and the L2 normalisation every stored vector passes through. |
| `fingerprint` | `compute_api_fingerprint` over the measured vector-space identity and width of a model served over an API, `compute_fingerprint` over the weights/tokenizer/config bytes of a model read from disk, and `EmbedRole`. |
| `passes` | How many batches one shard may have inside its model at once, told to this crate at startup by whoever builds the shards. |
| `error` | `EmbedError` taxonomy. |

## Where it fits

Pure value types plus `lru` for the cue cache, `blake3` for fingerprints and
cue keys, and `aws-lc-rs` for the cue cache's per-process key —
no inference framework and no HTTP stack. It is a leaf dependency of the
read/write path: `brain-planner`, `brain-ops` and `brain-workers` all hold a
`Dispatcher` to turn cue and memory text into vectors, and `brain-llm`
implements that trait over an endpoint.

## Spec

- [`../../spec/07_embedding/00_purpose.md`](../../spec/07_embedding/00_purpose.md)
- [`../../spec/07_embedding/02_inference_pipeline.md`](../../spec/07_embedding/02_inference_pipeline.md)
- [`../../spec/07_embedding/05_fingerprinting.md`](../../spec/07_embedding/05_fingerprinting.md)

## License

Apache-2.0 — see [`../../LICENSE`](../../LICENSE).
