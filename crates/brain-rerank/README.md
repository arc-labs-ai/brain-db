# brain-rerank

> Cross-encoder reranker (bge-reranker-base) for the retrieval query pipeline.

Internal workspace crate of **[Brain](../../README.md)** — a memory database for
AI agents. Not published to crates.io; consumed by other `brain-*` crates and
ultimately `brain-server`. Apache-2.0.

## What it does

Loads `BAAI/bge-reranker-base` (a `BertForSequenceClassification` with
`num_labels=1`) via `candle` and scores `(query, candidate)` pairs. The
substrate calls `CrossEncoder::score_pairs` after RRF fusion picks the top-N
candidates; each pair's score is the raw logit from the classification head
(higher is more relevant), and the caller re-sorts the fused list by these
scores.

The crate builds only under the opt-in `rerank` cargo feature of `brain-ops` and
`brain-server`; the default build loads no reranker. No image, script or config
ships or downloads the weights: an operator names a model directory in
`BRAIN_RERANK_MODEL_DIR`, and without it `try_load` returns `Ok(None)`, which
shard spawn refuses when `[rerank] enabled = true`.

## Key modules

| Item | Role |
|---|---|
| `CrossEncoder` (`model`) | Model load + `score_pairs`; `DEFAULT_MAX_TOKEN_LEN`. |
| `RerankService` (`service`) | Service wrapper around the cross-encoder. |
| `configured_model_dir` | The model dir `BRAIN_RERANK_MODEL_DIR` names; there is no default location. |
| `try_load` | Best-effort load: `Ok(None)` when the directory is absent, hard errors on corrupt weights. |
| `RerankError` | Error taxonomy. |

## Where it fits

Built on `candle-core`/`candle-nn`/`candle-transformers` + `tokenizers`, with
`flume` for the service channel. Shard spawn holds the loaded service in
`brain_ops::CrossEncoderSlot`; resident RECALL does not call it today.

## Spec

- [`../../spec/13_retrievers/00_purpose.md`](../../spec/13_retrievers/00_purpose.md)

## License

Apache-2.0 — see [`../../LICENSE`](../../LICENSE).
