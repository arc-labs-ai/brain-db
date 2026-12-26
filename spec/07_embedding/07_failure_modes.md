# 07.07 Embedding Layer Failure Modes

What can go wrong in the embedding layer and how Brain responds.

Every failure here is a property of an endpoint, the credential presented to it, or the path to it. The engine holds no model files, so it has none to lose (§9).

## 0. The embedder gate

A boot never waits on the endpoint. It reads the key, the key's host pairing and the recorded vector space (all local), binds every arena to the space's name, and starts the shards; the **probe** runs beside it as a background task. The probe asks the endpoint for the frozen inputs, compares the rows against the recorded space (or, on a first boot, records them, crash-safely), and settles one process-wide **embedder gate**:

| State | Embed of the operator endpoint | Write ack | Embedding workers | RECALL |
|---|---|---|---|---|
| `Pending` | waits for the probe | accepted | wait | the cue embed waits, up to the request's deadline |
| `Verified` | runs | accepted | run | full |
| `Mismatch` | refused before sending, naming both spaces | accepted | hold; work stays queued, no vector written | refused with `VectorSpaceMismatch` (0x00A2), naming both spaces |
| `Unavailable` | refused before sending, naming the cause | accepted | retry with bounded backoff; work stays queued | runs without the semantic lane and reports `degraded: SemanticUnavailable` |

`Verified` and `Mismatch` are final for the life of the process. `Unavailable` is re-probed after a doubling backoff from one second up to a minute, and moves to `Verified` or `Mismatch` when the endpoint answers. Embedding is post-ack, so no write is refused by the gate; the settled watermark stays below any write whose embedding has not run. The probe logs one summary line each time the state changes — `embedder settled` with the state, `probe_ms`, `attempt`, `first_boot` and the space: INFO for `Verified`, WARN for `Unavailable`, ERROR for `Mismatch`. Readiness never dials the endpoint. A namespace's own registered embedding key is not gated: its endpoint was measured against the recorded rows when it was registered.

## 1. The endpoint cannot be reached

**Failure mode.** DNS does not resolve, TLS does not complete, the connection is refused, or the body dies mid-stream.

**Detection.** The transport's own error, classified into `EmbedError::ProviderTransport { detail }`.

**Response.** The embed fails. **There is no fallback.** No second endpoint, no local model, no degraded mode: a fallback to another model would write vectors the arena refuses for the life of the data set ([`05_fingerprinting.md`](05_fingerprinting.md) §6), and a fallback that stored nothing would ack a write that has no vector. Embedding runs after the write is acknowledged, so a failed embed leaves the memory queued for the embedding worker; a `RECALL` whose cue cannot be embedded answers without its semantic lane, fuses the rest and reports `degraded: SemanticUnavailable`.

There is **no retry** inside the dispatcher ([`02_inference_pipeline.md`](02_inference_pipeline.md) §11). An embed is on the write path ahead of the ack, so a retry here would hold the ack open for a backoff rather than telling the client what happened.

**At boot** a throttle or upstream failure that prevents the full-width or statement-width measurement leaves the gate `Unavailable` and the probe retries (§0); the boot itself is not refused. Each boot's probe needs a stable full-width answer and an agreeing statement-width prefix before the gate is `Verified`, including when the data directory already holds a recorded space ([`02_inference_pipeline.md`](02_inference_pipeline.md) §§15–16).

**Client action.** Treat as transient; retry the operation. The client's retry is the only retry there is.

**Operator action.** Check the endpoint, the egress path and the certificate. A deployment that cannot embed cannot write.

## 2. A row comes back wrong

**Failure mode.** The endpoint answers 2xx with a row that is not a vector Brain can store: the wrong width, a NaN or Inf lane, bytes in the wrong order, or a body that is not the documented shape.

**Detection.** The numeric contract of [`02_inference_pipeline.md`](02_inference_pipeline.md) §13, run on **every** row of every response — not a sampling:

| What is wrong | Variant |
|---|---|
| width is not `VECTOR_DIM` | `OutputDimMismatch { expected, got }` |
| a lane is NaN or Inf | `NumericFailure` |
| pre-normalization norm outside `(1e-3, 1e3)` | `ProviderDecode` |
| body is not the documented shape, or a row is neither base64 nor a decimal array | `ProviderDecode` |
| row count disagrees with input count | `ProviderRowCountMismatch` |

**Response.** The embed fails and the bad vector is never stored. Through the batch window a requester receives `BatchFailed` carrying this typed cause ([`02_inference_pipeline.md`](02_inference_pipeline.md) §20), and answers on the wire as the cause does (§7): `InternalError` with no retry hint. The operation fails; the text itself is not logged.

The magnitude band is the one check whose purpose is easy to misread. It is not an audit of the provider's arithmetic — an endpoint serving rows at another scale is serving the same vector space, and is fine. It catches a row that decoded into the wrong *numbers*: a four-byte float read in the wrong byte order lands in the denormal range or around 1e38, never near one, and without the band such rows normalize to unit length like any other and are stored as plausible nonsense.

**Client action.** Treat as transient; retry once. If reproducible, escalate — it indicates the endpoint is not serving what it claims.

## 3. An embed takes much longer than expected

**Failure mode.** The round trip runs far past what the deployment usually measures — a throttled or loaded endpoint, a degraded network path, or a very long input.

**Response.** It runs to the 30 s timeout and then fails with `ProviderTimeout` ([`02_inference_pipeline.md`](02_inference_pipeline.md) §12). There is **no operator knob** for that budget: an embed is what a client waits on before being told its write failed, so the figure is a client-facing one and a deployment that raised it would be choosing to make every failing write wait longer.

An operation that fails on `ProviderTimeout`, directly or as the typed cause of a failed shared pass, answers on the wire with `Overloaded` and `retry_after_ms` = 1000 (§7).

Until the timeout, the shard is not blocked. A hosted pass is a request parked on a socket, so the shard's reactor keeps turning and its other requests, reads and worker ticks proceed ([`02_inference_pipeline.md`](02_inference_pipeline.md) §19).

The delay is **not** confined to one operation. On the `ENCODE` path a request carries a whole batch, so one slow round trip makes every text in that batch wait for it ([`04_batching_gpu.md`](04_batching_gpu.md) §3.3), and texts queued behind it wait for the request to return before the next batch forms.

**Detection.** Latency, not an error, until the timeout fires — the operation's own p99 and `brain_extractor_cycle_duration_seconds` for worker-side embeds. The startup probe's measured round trip is logged once as what every write pays before its ack, which is the only figure the engine reports.

**Operator action.** Treat it as the endpoint's saturation or the path's, not the shard's. Check the endpoint's own limits before scaling shards: more shards open more concurrent requests against the same endpoint and can make a throttle worse.

## 4. The endpoint throttles

**Failure mode.** The endpoint answers 429 because the deployment is over its rate or concurrency limit.

**Detection.** `EmbedError::ProviderRateLimit { retry_after_ms }`, carrying what the provider asked for or zero when it asked for nothing.

**Response.** The embed fails. **Nothing in the engine backs off, paces itself to a published limit, or sheds load to stay under one** ([`04_batching_gpu.md`](04_batching_gpu.md) §8). The operation answers on the wire with `Overloaded` and `retry_after_ms` set to the provider's wait, or 1000 when the provider asked for none (§7). The engine itself acts on that wait nowhere: the only bound the engine applies is `max_concurrent_passes`, sized against the machine rather than negotiated with the provider.

**Client action.** Back off and retry, honouring `retry_after_ms`.

**Operator action.** Size the endpoint's limit against the deployment's **write** rate, not its read rate: the cue cache absorbs repeated reads and nothing absorbs writes ([`01_model_choice.md`](01_model_choice.md) §2.4).

## 5. The credential is rejected

**Failure mode.** The endpoint answers 401 or 403, or the configured source yielded nothing.

**Detection.** `EmbedError::ProviderAuth { provider }`. The dispatcher also refuses before sending when the resolved key is empty, so an empty credential is never put on the wire.

**Response.** **Terminal.** The same credential is presented on every later call, so no retry reaches a vector. At boot the probe's refusal leaves the gate `Unavailable` (§0): writes are acknowledged and queued, recall answers without the semantic lane; at run time every embed fails until the process is restarted with a key the endpoint accepts.

No variant of `EmbedError` carries credential material, here or anywhere. Embedding errors travel to the client, so a key reaches a log only if something puts it there.

**Operator action.** Rotate the key in the source `[embedder] key_env` or `key_file` names and restart. Note that a key is bound to the `base_url` it was first used with: changing the host in place under an unchanged key is refused at startup, naming both hosts, rather than sending the old credential somewhere new ([`02_inference_pipeline.md`](02_inference_pipeline.md) §16).

## 6. The text is too long for the endpoint

**Failure mode.** A memory's text exceeds the endpoint's own input limit — 8192 tokens on the shipped model.

**Detection.** The endpoint's 400, arriving as `ProviderError { status, message }`. The message is the provider's decoded message field, bounded and redacted (§7), never the raw body. A 4xx other than 408, 425 and 429 is permanent and answers `InternalError` with no retry hint.

**Response.** The write fails. **Nothing truncates** ([`02_inference_pipeline.md`](02_inference_pipeline.md) §3): how a text divides into tokens is the endpoint's business, a cap applied on this side would be a guess at another tokenizer's arithmetic, and a text trimmed to fit that guess would be embedded as a different text with nothing on the wire to say so.

Through the batch window the refusal takes the batch with it (§7). One over-long memory therefore fails the writes batched alongside it, which is the argument for the 32-row cap rather than a wider one ([`04_batching_gpu.md`](04_batching_gpu.md) §3.2).

**Client action.** Chunk before encoding ([`02_inference_pipeline.md`](02_inference_pipeline.md) §3.1), or summarize (§3.2). The refusal is explicit, so unlike a truncation the caller knows.

## 7. One request fails and takes its batch with it

**Failure mode.** Any of §1–§6 on a request the batch window assembled.

**Detection.** The request's own error.

**Response.** **One batch is one fate.** Every requester receives `EmbedError::BatchFailed` carrying the pass's typed cause, shared by every requester (`BatchFailure::Pass`), so each answers on the wire exactly as the unbatched error would. A batching fault with no pass result — a requester stopped waiting, the collector went away, zero passes permitted — is `BatchFailure::Coordinator`. A row-count disagreement fails the whole batch deliberately — pairing rows to requesters by position when the counts disagree is the silent corruption this path must never produce ([`04_batching_gpu.md`](04_batching_gpu.md) §3.3).

**One mapping decides the wire answer** for every embedding failure, batched or not. A failed shared pass is unwrapped to its cause first, then:

| Cause | Wire code | `retry_after_ms` |
|---|---|---|
| `ProviderRateLimit` (429) | `Overloaded` | the provider's wait, or 1000 when it asked for none |
| `ProviderError` with a transient status: 408, 425, 429 or a 5xx other than 501 and 505 | `Overloaded` | 1000 |
| `ProviderTimeout`, `ProviderTransport`, `EmbedderUnavailable` | `Overloaded` | 1000 |
| `VectorSpaceMismatch` | `VectorSpaceMismatch` | none |
| anything else: auth, a permanent 4xx (the 402 spend cap included), 501, 505, decode, row count, numeric, a coordinator fault | `InternalError` | none |

**The relayed provider message is bounded and redacted.** A provider error relays only the decoded string message: `error.message`, else `message`, else a string `error`. A JSON body with none of these relays the fixed text "provider returned a JSON error without a message", and a body that is not JSON but holds a backslash within the relay cap relays "provider returned a malformed JSON error", so an escaped tenant input is never relayed. Other plain text is relayed as text. The message is cut to the wire's free-form text cap, and every occurrence of the API key and of each input text is replaced with `[redacted]`; when the cap cut the message, a trailing fragment of either is dropped. The raw response body never reaches the caller.

**What this costs** is that a batch couples writes that have nothing to do with each other. It is the price of one round trip for *n* texts, and the 32-row cap is what bounds it.

**Client action.** Retry the operation. A retried write arrives as its own request and is batched with whatever is waiting then.

## 8. A bad cached vector

**Failure mode.** A cached vector holds incorrect data, from a software bug or a hardware fault.

**Detection.** **None.** The cache validates nothing on a hit — not the norm, not finiteness, not a checksum. It compares the entry's model fingerprint and returns the vector. A cached vector is trusted absolutely for as long as it is resident, and is never re-asked of the endpoint.

**Response.** None. Queries using it produce poor results until capacity displaces it, which may be never for a rarely-used cue ([`03_caching.md`](03_caching.md) §6a: nothing ages entries out).

**Mitigation.** Restart the process. The cache is in-memory and nothing persists it, so a restart is a complete flush — and it is the only flush, since `CachingDispatcher::clear` has no caller in the server.

## 9. There are no model files to lose

**Failure mode.** None available. The embedding layer reads no weights, no tokenizer and no model config: there is no directory to be missing, no file to be truncated, no format to be refused, and no startup read whose slowness could delay a boot.

What the layer *does* read from disk is the recorded vector space, `vector_space.toml`, written beside the arena by the first probe that measured the endpoint. A record that is torn, fails its BLAKE3 checksum line, does not decode, or names its space in any form other than `VectorSpaceIdentity::declared` produces **refuses the boot and is never replaced** ([`05_fingerprinting.md`](05_fingerprinting.md) §3.1), because a malformed record read as a space would bind an arena to sixteen bytes derived from nothing.

The classifier tier of the extractor pipeline is a different matter — it does run a model in process, from weights the image carries, and the server will not start without them. Its failure modes are [11. Extractors](../11_extractors/00_purpose.md)'s subject.

## 10. The endpoint serves a different model than it claims

**Failure mode.** The host behind `base_url` answers the configured `model` id with another model's vectors. A proxy was repointed, an alias was re-bound, or a self-hosted engine was restarted with different weights.

**Detection.** The background probe, and nothing else. It measures the endpoint's rows and compares them against the set this deployment recorded, by cosine with headroom sized for precision and kernel differences ([`05_fingerprinting.md`](05_fingerprinting.md) §3.1).

**Response.** The gate settles to `Mismatch` (§0), logged at ERROR naming the space the arena holds, the space the endpoint serves, and the cosine that separated them. The process keeps serving: writes are acknowledged and their embedding stays queued, no vector from the other space is written, and RECALL is refused with `VectorSpaceMismatch` naming both spaces.

The dangerous case is a change that happens **while a process runs**: the probe runs at boot and not again, so an endpoint repointed afterwards serves rows under the fingerprint the old space produced, and they are stored. Nothing detects it, because nothing compares a stored vector against anything. It surfaces as recall quality, not as an error (§15).

**Operator action.** Point the deployment back at an endpoint serving the space it bound, or re-ingest into a fresh data set. A deployment whose endpoint may be repointed under it should prefer a host it controls.

## 11. Embedding binding mismatch

**Failure mode.** The operator points `[embedder]` at an endpoint serving another model on a populated deployment.

**Detection.** The background probe settles the gate to `Mismatch` (§10). This is the normal outcome and it happens before any vector moves: until the probe settles, the gate holds every embed.

**Response.** Were vectors from a second model to reach the store anyway, the shard would start and keep serving reads, lexical recall and the graph lanes; every vector-bearing write would be refused with `WriterError::InvalidRequest` before the WAL append, and every semantic query with `EmbedderFingerprintMismatch`, so RECALL fuses its remaining lanes and reports the semantic lane as failed rather than ranking cross-geometry scores. Shard spawn logs the mismatch at `ERROR`, naming both ([`05_fingerprinting.md`](05_fingerprinting.md) §6). No metric carries a fingerprint distribution — there are no embedder metric series at all.

**Operator action.** Restore the bound endpoint, or [reset and ingest](06_model_cutover.md) for the target model.

## 12. The width answered is not the width asked for

**Failure mode.** The endpoint ignores `dimensions`, or serves a model that cannot truncate to the width requested.

**Detection.** Two places. `[embedder] dimensions` is checked against `VECTOR_DIM` at load, before any key is read, and a width the named model is known not to answer in is refused at load too, naming the set it does serve. What the configuration cannot know — whether the host honours the field — is measured by the startup probe, which reports the lanes it actually got.

**Response.** Refused at load or at boot. Past both, a row of the wrong width fails that embed with `OutputDimMismatch` (§2) rather than being padded or truncated to fit: a vector reshaped to fit the slot is not the model's vector, and would rank against the stored set as though it were.

**Operator action.** Ask the endpoint for a model that answers at 1024 lanes, or at a width it can truncate to 1024 ([`01_model_choice.md`](01_model_choice.md) §7).

## 13. The endpoint answers two vector spaces to one probe

**Failure mode.** The endpoint's answer to a fixed input is not stable — a load balancer in front of two different models, or a non-deterministic kernel.

**Detection.** The startup probe sends the three frozen inputs **twice** for exactly this reason. The two answers must agree at cosine 0.9999 or better on every row.

**Response.** The probe finds no vector space to record and leaves the gate `Unavailable`, naming both spaces it answered, and retries. An endpoint like this is never verified, including on a first boot: binding an arena to one of two answers would store a mixture under one fingerprint for the life of the data set.

**Operator action.** Put a single model behind the URL. A load balancer across replicas of the *same* weights is fine — that is what the floor's headroom is for.

## 14. Concurrent embedding load

**Failure mode.** More embedding work arrives than the endpoint will take.

**Response.** Nothing is rejected locally. There is no depth limit and no overload error — concurrency is bounded structurally rather than by admission control. Each shard holds at most `max_concurrent_passes` requests open, derived from the width of the provider runtime they run on ([`02_inference_pipeline.md`](02_inference_pipeline.md) §8).

There *is* an embed queue, and it is unbounded: a shard's thread-local `EMBED_QUEUE` holds every text waiting on a vector ([`04_batching_gpu.md`](04_batching_gpu.md) §3). What bounds it in practice is upstream — a shard admits at most `dispatch_permits_per_shard` concurrent requests ([`../14_concurrency/02_writer_model.md`](../14_concurrency/02_writer_model.md)), so no more than that many can be waiting. Nothing in the queue itself would stop growing if that bound were raised.

Load arriving while a request is open does not open new requests beyond the bound; it **widens the next batch**, which is where the round-trip saving comes from. A saturated shard slows down instead of shedding embeds.

**What this costs.** Latency, visibly. What it does not cost is a shard's reactor — a hosted pass takes no blocking lane — or correctness, since no embed is ever dropped for load. What it *can* cost is the endpoint: more shards mean more concurrent requests against one host, so scaling out is how a deployment walks into §4.

**Operator action.** Raise the endpoint's limit, or reduce the concurrent requests by reducing shards. Scaling out is not free here the way it was against a per-core model.

## 15. Determinism violations

**Failure mode.** The same input produces different vectors from one call to the next. The endpoint's kernel is non-deterministic, its weights were upgraded in place, or the host now routes to a different replica.

**Detection.** The startup probe catches an endpoint that is visibly unstable (§13) and one that has moved to another space (§10). It catches neither afterwards: once the gate is final, nothing re-probes.

**Response.** None automatic. Rows that drift within the identity floor are the same space and are stored under the same fingerprint, which is the design (§13, [`05_fingerprinting.md`](05_fingerprinting.md) §4). Rows that drift past it are also stored under the same fingerprint, because the fingerprint was derived at boot — and that is the gap: it would manifest as poor cache hit value, degraded recall on cues embedded before the drift, and subtle quality issues, with no error and no metric.

**Operator action.** Restart to re-probe, which is the only way to re-measure. Prefer an endpoint whose model version is pinned by the host rather than one that upgrades in place.

## 16. Out-of-distribution inputs

**Failure mode.** The agent encodes content very different from the model's training distribution. Vectors may be poorly-distributed in vector space, leading to bad similarity scores.

**Detection.** Brain doesn't detect this directly. Symptoms include poor recall quality and unusual confidence calibration.

**Response.** None automatic.

**Mitigation.** Point `[embedder]` at a model that matches the deployment's content distribution. Unlike every earlier arrangement, this is a configuration change — but on a populated deployment it is still a re-ingest, because it is a change of vector space (§11).
