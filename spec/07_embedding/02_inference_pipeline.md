# 07.02 The Embedding Request

Request shaping, the round trip, the contract a returned row must satisfy, and L2 normalization — the stages that turn raw text into a stored, query-ready 1024-lane unit vector.

## The request

### 1. What is sent

`POST <base_url>/embeddings`, with the deployment's credential as a bearer token. One request carries the texts the caller handed the dispatcher, in the caller's order:

```json
{
  "model": "text-embedding-3-small",
  "input": ["first text", "second text"],
  "dimensions": 1024,
  "encoding_format": "base64"
}
```

- **`model`** is the id as the configured host spells it. A proxy may expose the same model under another name; the name does not identify a vector space, the rows do ([`05_fingerprinting.md`](05_fingerprinting.md) §3).
- **`input`** carries the texts whole. Nothing truncates them here (§3).
- **`dimensions`** is `VECTOR_DIM`, always. The field is supported on `text-embedding-3` and later models and truncates the model's native width to the width asked for; every layer below the dispatcher is built for 1024, so another value is refused at load ([`01_model_choice.md`](01_model_choice.md) §3.1).
- **`encoding_format`** asks for the compact rows of §2.

The body is built by `OpenAiEmbeddings::body` (`crates/brain-llm/src/embedding/openai.rs:174-185`). A body that cannot be serialized is a `ProviderDecode` refusal, not a panic.

### 2. Why base64

`encoding_format: "base64"` asks for each row as base64 of its raw four-byte little-endian floats rather than as decimal text. At 1024 lanes that is 4096 raw bytes, which base64 encodes to 5464 characters per row against roughly 12.3 KB of decimal — so a 2048-row response is about 11 MB rather than 25 MB, and the decode is a byte copy rather than 2 097 152 float parses.

That matters because the decode runs on the provider runtime, which a deployment may have sized at a single thread.

Which encoding an endpoint answers in is the endpoint's own decision. Both are read: a row arrives as base64 or as a decimal JSON array, and `decode` handles either (`crates/brain-llm/src/embedding/openai.rs:190-203`). A row in neither shape is refused as a decode failure rather than read as an empty vector.

### 3. Input length, and why nothing truncates

Each input may carry 8192 tokens on the shipped model. **Nothing on this side truncates**, and the whole text is sent.

How a text divides into tokens is the endpoint's business. A cap applied here would be a guess at another tokenizer's arithmetic, and a text trimmed to fit that guess would be embedded as a different text without the caller being told — a vector that no longer represents the memory the client stored, with nothing on the wire to say so. A memory beyond the endpoint's own limit is refused by the endpoint with a 400, which arrives as `ProviderError` carrying the endpoint's message (§20) and fails that write.

For texts near or beyond an endpoint's limit, the agent has options:

#### 3.1 Application-level chunking

The agent splits the long text into chunks before encoding. Each chunk becomes a separate memory. Edges (`PART_OF`) link them to a parent memory representing the whole.

This is recommended for content the agent expects to query later — chunking gives finer-grained recall.

#### 3.2 Application-level summarization

The agent generates a summary (perhaps via the LLM) and encodes the summary as a memory; the full text is stored elsewhere or as an attached resource.

This is recommended for content that's primarily about its gist rather than its details.

Brain doesn't auto-chunk or auto-summarize; that's the application's responsibility. Auto-chunking would impose semantic decisions (where to split) that Brain is not in a position to make correctly.

### 4. Tokenization is not Brain's

Brain holds no tokenizer, no vocabulary and no special-token table. Casing, whitespace handling, punctuation splitting, out-of-vocabulary behaviour and the maximum length are all the endpoint's, and a deployment that changes endpoint changes all of them at once — which is why a change of endpoint is a change of vector space and is refused on a populated data set ([`05_fingerprinting.md`](05_fingerprinting.md) §6).

Two consequences a client should know:

- **A text's vector depends on the endpoint, not only on the text.** Two deployments on different endpoints answer different vectors for the same memory, and no arrangement of inputs on this side reproduces one from the other.
- **Nothing reports how a text was tokenized.** The wire protocol carries text only.

### 5. Order is the endpoint's `index`, not the response order

The caller's row *i* is the vector for the caller's text *i*. `decode` sorts `data` on each entry's `index` rather than assuming the array arrived in order (`crates/brain-llm/src/embedding/openai.rs:195`), because a response that arrived in another order would otherwise store each memory's vector against its neighbour — a corruption no later check could detect.

A response whose row count disagrees with the input count fails the whole batch with `ProviderRowCountMismatch` (§20). Pairing rows to texts by position when the counts disagree is precisely the silent corruption this path must never produce.

### 6. One credential per deployment

There is one embedding key, not one per namespace. A namespace's stored credential is keyed on `(namespace, space)` with no purpose field, so it cannot distinguish a completion key from an embedding one. The embedding key is the operator's, read at startup from the source `[embedder]` names, and never written to a committed file ([`01_model_choice.md`](01_model_choice.md) §7).

### 7. The endpoint is configuration, the wire shape is not

No base URL is compiled in. The host may be OpenAI, a forwarding or rate-limiting proxy, a gateway, or a local vLLM or Ollama; what this client is bound to is the shape above, not the vendor.

`base_url` must be `https`, except against `localhost`, `127.0.0.1`, `[::1]` or a `.localhost` name, where a local engine is reached without a certificate. A private address is still a network and is refused: a key over cleartext is readable by everything on the path. A redirect is never followed, so a 30x from an embeddings endpoint fails the request rather than carrying the credential to whatever host its `Location` named.

### 8. Threading

Every provider method is read on the request path and must not block. A pass is a request written to a socket and a task parked on it, so many passes may be open at once on one thread and the thread that polled a pass is free until its response arrives.

What bounds the open passes is `Dispatcher::max_concurrent_passes`, which `ApiDispatcher` answers for itself: the width of the provider runtime those requests already run on, floored at one and ceilinged by that runtime's own cap (`crates/brain-llm/src/embedding/dispatcher.rs:231-233`). It is not a thread count. A second request open beside the first costs a task and the bytes of a request rather than a core, and there is nothing to amortize by making a caller wait — one request of ten rows and ten of one row cost the provider the same tokens, while a waiting caller pays a whole round trip.

### 9. Asymmetric retrieval — query vs passage

Some retrieval models are trained **asymmetrically**: stored passages are embedded raw, but query text is prepended with a fixed retrieval prefix. Whether a model wants one is the model's property, so a provider states it:

```rust
fn query_prefix(&self) -> &str;
```

`embed_query` is a default-implemented trait method that concatenates that prefix and forwards to `embed` (`crates/brain-embed/src/dispatcher/surface.rs:84-93`). A provider that answers the empty string sees the query text exactly as the caller wrote it — nothing in the trait prepends a prefix the provider did not ask for.

- **OpenAI's embedding models are symmetric.** `OpenAiEmbeddings::query_prefix` is the empty string (`crates/brain-llm/src/embedding/openai.rs:212`), so a query and a passage for one surface text are the same vector on the shipped configurations.
- **The `bge` family is not.** `BGE_QUERY_PREFIX` (`crates/brain-embed/src/dispatcher/surface.rs:157`) is `"Represent this sentence for searching relevant passages: "` with its trailing space — the value a provider serving one of those models reports. The name is the model family's on purpose: handed to a symmetric model the prefix is embedded as content and moves the cue away from the passages it should match, so a backend-neutral name would invite exactly the wrong application of it.

Brain applies the asymmetry through a dispatcher-level split:

| Code path | Method | Why |
|---|---|---|
| ENCODE memory text | `Dispatcher::embed_batch`, via the shard's batch window | passage — stored vector |
| Entity-create canonical name | `Dispatcher::embed` | passage — stored vector (the resolver's embedding rung, tier 4 of six, looks up by passage similarity) |
| RECALL cue, PLAN cue, REASON cue | `Dispatcher::embed_query` | query — looked up against passage vectors |
| Retrieval SemanticRetriever query | `Dispatcher::embed_query` | query |
| Statement embed worker | `Dispatcher::embed` | passage — stored vector |
| HyPE question | `Dispatcher::embed_query` | query — a stored question is matched against read-time cues, so it must be embedded the way a cue is |

The model fingerprint covers the vector space but **not** the prefix; a deployment whose provider changed its prefix and changed back without rebuilding the index will see degraded recall until the cue cache cycles. (Operator-visible knob; not a correctness invariant.)

Cue-cache impact: the cache of [`03_caching.md`](03_caching.md) is keyed on the text **and the retrieval role**, so a query and a passage over the same surface text are independent cache rows whether or not a prefix is what makes them differ. The `ENCODE` row above is the exception for a different reason: the batch path is an uncached pass-through, so a passage embed never reaches the cache at all.

## The round trip

### 10. The framework: HTTP

The embedder is reached over HTTP on the same runtime this deployment's completions already run on, behind the `EmbedTransport` trait (`crates/brain-llm/src/embedding/transport.rs`) so the rest of the path can be driven without a socket. The production transport is `ReqwestTransport`; a test supplies a scripted one, which is how the key binding and the startup probe are exercised without a provider account.

The transport is always the caller's. The deployment that selected the provider has already used a transport to probe the endpoint, and a dispatcher that built its own would hold a second connection pool and a second set of client rules.

### 11. It does not retry

A provider fault is classified and returned, and the caller decides. An embed is on the write path ahead of the ack, so a retry inside the dispatcher would hold the ack open for the provider's backoff rather than telling the client what happened.

Nor does it draw on the derivation admission budget. That budget governs what *derivation* holds and is backed by the durable extraction queue, so parking there defers work rather than losing it. An embed has no such queue behind it — it is the write's own critical path — and parking it on derivation's budget would make a derivation backlog stall every ack.

### 12. The timeout

30 s, compiled in (`crates/brain-llm/src/embedding/openai.rs`). There is no operator knob. An embed is what a client waits on before being told its write failed, so this is a client-facing budget rather than a background one; a round trip that exceeds it returns `ProviderTimeout` and fails the write.

### 13. What a returned row must satisfy

A provider's rows are **checked, not trusted** (`crates/brain-llm/src/embedding/dispatcher.rs:186-212`). In order:

1. **Width.** `row.len()` must equal `VECTOR_DIM`. Otherwise `OutputDimMismatch { expected, got }`.
2. **Finiteness.** Every lane must be finite. A NaN or Inf lane is `NumericFailure`.
3. **L2 normalization.** The row is normalized in place and its pre-normalization norm returned (§25).
4. **Plausible magnitude.** That pre-normalization norm must sit inside `(1e-3, 1e3)` — `PLAUSIBLE_NORM_LIMIT` (`crates/brain-llm/src/embedding/dispatcher.rs:50`). Outside it, the row is `ProviderDecode`.

The fourth check exists to catch a row that decoded into the wrong *numbers*, not to audit the provider's arithmetic. A correctly decoded embedding is around unit length whether or not the endpoint promises so; a four-byte float read in the wrong byte order lands in the denormal range or around 1e38, never near one. Without the band those rows normalize to unit length like any other and are stored as plausible nonsense.

That makes the fingerprint's `normalize = true` true of the vectors **as stored**, whatever the provider does.

### 14. Device selection

There is none. The model runs wherever the endpoint runs it, on whatever device that host provisioned, at whatever precision its kernel uses. A deployment that wants a GPU behind its embeddings points `base_url` at a host that has one; nothing about that reaches this configuration, and there is no device key to set.

A precision or kernel change at the endpoint is **not** a model change, provided its rows still measure into the same space: the startup probe compares by cosine with headroom sized for exactly that case, so the same model at bfloat16 or on another batch shape keeps the deployment's fingerprint ([`05_fingerprinting.md`](05_fingerprinting.md) §4).

### 15. The startup probe

What only a live call can establish about an endpoint is measured by a background probe that starts with the boot and is never awaited by it (`crates/brain-server/src/vector_space/probe.rs`, over `crates/brain-llm/src/embedding/probe.rs`). Until it settles the embedder gate, every embed of the operator endpoint waits ([`07_failure_modes.md`](07_failure_modes.md) §0). None of it is a property of the wire shape the endpoint copies, so none of it may be assumed: an endpoint that ignores `dimensions`, serves rows in another byte order, or answers in another vector space is caught here rather than after ten million writes.

The probe embeds three frozen inputs — `IDENTITY_PROBE_INPUTS` (`crates/brain-llm/src/embedding/identity.rs:20`) — **twice** at full width:

- **Two requests, not one.** An endpoint that answers a fixed input differently each time has no vector space, and the second call is what establishes that. The two answers must agree at cosine `IDENTITY_COSINE_FLOOR` = 0.9999 or better on every row, or the endpoint is refused as unstable, naming both spaces it answered.
- **Three inputs, not one.** The cost is one request either way, since the request takes an array, and three texts constrain three points of a model's output rather than one. Two related models — a distillation, an adaptation, the same weights at another precision — can agree at one point and must still read as two spaces.

A third request embeds the first fixed input at the configured statement width. Its cosine against the corresponding full-width prefix must be at least 0.999. A failed request, invalid reply or disagreement leaves the gate `Unavailable`, and the probe retries with a doubling backoff from one second up to a minute.

Both constants are **frozen**: changing either changes which endpoints a bound deployment accepts.

What the probe reports is `lanes`, whether the rows were `already_normalised`, the `round_trip` it measured, and the `VectorSpaceReference` the rows reduce to. The round trip is logged as what every write pays before its ack.

### 16. Binding the space on first boot

The vector space a deployment stores in is the endpoint's own answer, recorded once:

- **A first boot** binds the arena to the name the configuration declares (model and width, [`05_fingerprinting.md`](05_fingerprinting.md) §3.1); its probe records that name and the measured rows in the data directory, crash-safely, and verifies the gate.
- **A later boot** binds the recorded name; its probe compares the endpoint's measured rows against the recorded rows by cosine and verifies the gate when they agree.
- **An endpoint answering another space settles the gate to `Mismatch`**, naming the space the arena holds, the space the endpoint serves, and the cosine that separated them. No vector is written and RECALL is refused with `VectorSpaceMismatch`.
- **No probe outcome refuses the boot.** A throttle or upstream fault that prevents measurement leaves the gate `Unavailable` and is retried; a record that is torn or corrupt refuses the boot, because it is local.

A key is also bound to the `base_url` it was first used with, recorded as the host and a salted digest, never the key. Editing a `base_url` in place under an unchanged key is refused at startup, naming both hosts, rather than sending the old credential somewhere new.

### 17. Precision

The engine stores `f32` vectors and nothing else. The sealed rows of a space's vector frames ([08.03 §7a](../08_storage/03_write_path.md)), the RAM ANN's nodes and the `ENCODE_VECTOR_DIRECT` wire contract are all four-byte lanes, and a row arrives as four-byte lanes (§2). The arena slot holds no vector. The disk index's 1-bit RaBitQ codes are derived from those rows and only select candidates; every returned score is computed from the full `f32` row ([09.07 §3](../09_indexing/07_hnsw_pq.md)).

What precision the model ran at is the endpoint's, invisible here, and deliberately not part of the fingerprint: §14 is why.

### 18. Latency profile

The round trip is the whole of a single embed's cost; request shaping and response decode are rounding error beside it. The cost is **not a fixed figure** and is a property of the endpoint and the network path, not of the text.

Reference measurement, the shipped configuration's endpoint from the devcontainer:

| What | Measured |
|---|---|
| One startup probe round trip | 538 ms |

That is a measurement of one path at one moment, not a contract. Variability depends on:

- **The host.** A vendor endpoint, a proxy in front of it and a local vLLM are three different numbers.
- **The network path**, including whatever the deployment's egress does.
- **The provider's own load**, which no client can see and no retry here would help (§11).
- **Batch width**, weakly: a wider request costs the endpoint more compute but one round trip instead of several, which is the saving §19 describes.

**No p99 has ever been measured.** Every percentile named anywhere in this chapter is a design target. Size the write path by measuring the deployment ([`../08_storage/03_write_path.md`](../08_storage/03_write_path.md) §14).

### 19. Concurrency

A shard's reactor keeps turning for the length of an embed. Every helper in `brain-ops::embedding` guarantees that, and *how* is the embedder's own answer, read from `Dispatcher::occupies_calling_thread`:

- **`false`** — `ApiDispatcher`'s answer. The pass is a wait and not work, so the helper awaits it on the shard's own reactor: no blocking lane is taken, and achieved concurrency is the provider's own `max_concurrent_passes`.
- **`true`** — the default, and the shape of a pass that runs a model on the calling thread. The helper hands it to Glommio's blocking pool, and the lanes are then what bound the passes.

The two wrong answers do not cost the same, which is why the default is the conservative one. A provider that waits but answers `true` is merely slower than it could be, because its requests queue behind lanes they never needed. A provider that occupies the thread but answers `false` stalls the whole reactor it is awaited on for the length of every pass — not only its embeds, but every other request, read and timer that executor is running.

#### Where throughput comes from

Not from widening a single request. The levers, in the order they matter:

1. **The cue cache**, which removes the round trip and the bill for a repeated cue ([`03_caching.md`](03_caching.md)).
2. **The content-hash dedup check**, which removes the round trip for a byte-identical write ([`00_purpose.md`](00_purpose.md) §4.1).
3. **The request-path batch window**, which puts the writes a shard already has waiting into one request instead of one each ([`04_batching_gpu.md`](04_batching_gpu.md) §3). On a hosted endpoint this trades round trips, not compute: the tokens are the same either way.
4. **`max_concurrent_passes`**, which is how many round trips one shard may hold open at once (§8).

There is **no intra-op width** and no `RAYON_NUM_THREADS` to set for embedding: no matmul runs in this process on an embed's behalf.

Only `ENCODE` uses the window. `RECALL` / `PLAN` / `REASON` cues, entity canonical names and the worker-side embeds take the single-text path, where the cue cache is what absorbs repeats.

### 20. Embedding errors

`EmbedError` (`crates/brain-embed/src/error.rs`) is one flat enum. Every variant is one an embed can actually produce:

**The row was wrong:**

- `OutputDimMismatch { expected, got }` — the endpoint answered in a width other than `VECTOR_DIM`. The startup probe catches a host that always does this; this variant is for one that changes its mind.
- `NumericFailure` — a lane is NaN or Inf, or the row's norm is too near zero to normalize. The vector is refused rather than stored, and logged for investigation.

**The provider was wrong:**

- `ProviderAuth` — the credential was rejected, or none was presented. Terminal: the same credential is presented on every later call, so no retry reaches a vector.
- `ProviderRateLimit { retry_after_ms }` — throttled. Carries what the provider asked for, or zero when it asked for nothing.
- `ProviderError { status, message }` — a status that is neither success nor one of the above, with the bounded, redacted provider message: the decoded message field, else a fixed diagnostic, never the raw body ([`07_failure_modes.md`](07_failure_modes.md) §7). A provider spend cap arrives here as a 402. A text past the endpoint's input limit arrives here as a 400 (§3).
- `ProviderTimeout` — the round trip did not complete within §12's budget.
- `ProviderTransport { detail }` — the request never reached the provider: DNS, TLS, connect, or a mid-body failure.
- `ProviderDecode { detail }` — a 2xx body did not parse as the documented response shape, or a row's magnitude is one no embedding has (§13).
- `ProviderRowCountMismatch { expected, got }` — the row count disagrees with the input count (§5).
- `ProviderRuntimeUnavailable` — the HTTP runtime the requests run on could not be built. Terminal for the process: the outcome is settled once, so no later call reaches a provider.

**The embedder gate refused** ([`07_failure_modes.md`](07_failure_modes.md) §0):

- `VectorSpaceMismatch { bound, measured }` — the operator endpoint answers in another vector space than the deployment's. Nothing is sent; the work stays queued.
- `EmbedderUnavailable { cause }` — the endpoint has not confirmed the vector space and is being probed again. Nothing is sent; the work stays queued and is retried.

**The batch was wrong:**

- `BatchFailed` — this text shared a pass with others and that pass failed. One pass is one fate: every request in the batch receives this variant carrying the original typed error (`BatchFailure::Pass`), shared by every requester, so each answers on the wire as the unbatched error would. Batching faults with no pass result are `BatchFailure::Coordinator`.

No variant carries credential material. Embedding errors travel to the client, and a provider key reaches a log only if something puts it there.

There is no queue-depth rejection at the embedding-layer entry and no `ServiceUnavailable`. Concurrency is bounded structurally instead: a shard holds at most `max_concurrent_passes` requests open, and texts past that wait in the shard's embed queue and join the next batch (§19). A saturated shard slows down; it does not shed embeds.

### 21. Building the dispatcher

At startup, once per process (`crates/brain-server/src/lib.rs:504-656`):

1. Check `[embedder]` — the width against `VECTOR_DIM`, exactly one key source named, and the scheme and host rules a credential may be sent under. All before any key is read.
2. Read the credential from the source the config names, and fail if it yields nothing.
3. Bind the key to the host: the host it is about to be sent to must be the host it was last sent to, or a host the operator supplied a new key for (§16).
4. Read the vector space this deployment's arena already holds, if a probe has recorded one; otherwise declare its name from the configuration.
5. Compute the fingerprint from the space's name, the width and the normalize flag, build `ApiDispatcher`, and put it behind the pending embedder gate (`GatedDispatcher`).
6. Start the probe (§15) in the background to settle the gate (§16).
7. Wrap the gated dispatcher in one `CachingDispatcher` sized against the machine, and clone that `Arc` into every shard.

Steps 1–4 fail the process: each is a local fact. Nothing the endpoint answers fails it. There is no local fallback and no second endpoint: a deployment whose endpoint cannot embed acknowledges writes and queues their embedding, and never writes vectors from a model its arena does not hold.

### 22. Reload and hot-swap

Changing the bound model requires a [store reset and ingest](06_model_cutover.md).
To change the serving host for the same bound model, configure credentials for
the target host. The probe must identify the same vector space (§16).

### 23. Nothing is on disk

No weights, no tokenizer, no `config.json`. The embedding layer reads one `[embedder]` table and one credential, and reads the recorded vector-space binding out of the data directory. The engine therefore has no model files to go missing, to be corrupted, or to arrive in a format it refuses; the failure modes it has instead are an endpoint's ([`07_failure_modes.md`](07_failure_modes.md)).

The classifier tier of the extractor pipeline is a separate matter: it does run a model in process, from weights the image carries, and the server will not start without them. That is [11. Extractors](../11_extractors/00_purpose.md)'s subject, not this chapter's.

### 24. Deterministic inference

For a given input against a given endpoint, Brain **assumes** repeated embeds produce the same vector. The cue cache depends on it, and so does the boot-time entity-HNSW fallback, which re-embeds canonical names and expects to reproduce the vector that was indexed.

That assumption is checked by the probe until the gate is final, and only to the tolerance of §15: two answers to the same three inputs must agree at cosine 0.9999. An endpoint that fails that is refused as having no vector space.

Caveats:

- **The endpoint may change beneath a running process.** A silent kernel upgrade or a routing change at the host moves the low bits of every row. Within §15's tolerance the fingerprint does not move and nothing notices; past it, nothing notices either, because the probe runs only at boot.
- **A cached vector is never revalidated.** The cache compares fingerprints and returns the vector; it does not re-ask the endpoint ([`07_failure_modes.md`](07_failure_modes.md) §8).

Brain makes no bit-identity promise, within a process or across deployments. What it has instead is the vector space binding: an endpoint whose rows drift far enough to matter is a different space, and §16 is where that is caught.

## L2 Normalization

After a row is read and found well-formed, it is normalized to unit L2 norm.

### 25. The operation

For a vector `v = [v_0, v_1, ..., v_1023]`:

```
norm = sqrt(sum(v_i² for i in 0..1024))
v_normalized = v / norm
```

After normalization:

```
||v_normalized||₂ = 1.0  (within floating-point precision)
```

### 26. Why normalize

#### 26.1 Cosine similarity = dot product

For two unit vectors `a` and `b`:

```
cos_sim(a, b) = (a · b) / (||a|| · ||b||)
              = (a · b) / (1 · 1)
              = a · b
```

The dot product of unit vectors is the cosine similarity. Storing only normalized vectors means similarity is a single SIMD-friendly fused-multiply-add chain — no division at query time, no per-vector norm precomputation.

#### 26.2 Numerical stability

Normalized vectors stay bounded. Intermediate computations (in HNSW search, in attractor dynamics) are easier to reason about when all vectors live on the unit sphere.

#### 26.3 Geometric uniformity

All vectors have the same magnitude. Distance and similarity computations are uniform across the space. Without normalization, vectors with larger magnitudes would dominate similarity scores.

### 27. What the endpoint returns

Endpoints generally return rows that are *approximately* unit-norm, and some promise it outright. The startup probe records whether this one's rows were `already_normalised` (§15).

But a promise isn't good enough, and neither is an observation at boot. Every row is re-normalized to exactly unit norm on the way through, so the dot-product simplification holds whatever the endpoint does and whatever it changes to. The pre-normalization norm is not discarded: it is the magnitude check of §13.4, which is what distinguishes "this endpoint returns rows at another scale" — fine, same space — from "these bytes are not floats in the order this decode expects".

### 28. Implementation

`l2_normalize_in_place` (`crates/brain-embed/src/vector.rs:23-34`) normalizes in place and returns the **pre-normalization** norm, so the caller — not the helper — decides whether to reject:

```rust
pub fn l2_normalize_in_place(v: &mut [f32; VECTOR_DIM]) -> f32 {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm < ZERO_NORM_EPS {
        return norm;          // contents untouched; caller must check
    }
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
    norm
}
```

`ZERO_NORM_EPS` is `1e-8`. Below it the contents are left exactly as they were and the small norm is returned; the dispatcher turns that into a refusal (§13) rather than storing a vector it could not normalize, and leaving the contents alone is what keeps a caller that ignores the returned norm from being handed a vector of infinities.

This is a plain scalar loop. There is no hand-written SIMD variant and no architecture-specific path — the compiler's auto-vectorization is the whole of the optimization, and at 1024 lanes against a network round trip the cost does not justify more.

### 29. Where normalization sits

Normalization happens inside the dispatcher, on a row that has already passed the width and finiteness checks and before the row leaves as a `[f32; VECTOR_DIM]`.

That placement is the single point where a vector enters Brain's storage and indexing, which is what makes the unit-norm invariant checkable: every stored vector and every query vector passed through this one function, or through `ENCODE_VECTOR_DIRECT`'s validation (§30).

### 30. Validation on input

For `ENCODE_VECTOR_DIRECT` (clients submitting their own vectors), the handler runs three checks before anything else happens, in this order (`crates/brain-ops/src/handlers/encode_vector_direct.rs:65-94`):

1. **Dimension.** `vector.len()` must equal `VECTOR_DIM`. The error names both the supplied and the server's dimension.
2. **Finiteness.** Every element must be finite; a vector containing NaN or Inf is refused with a message saying so.
3. **Unit norm.** The L2 norm must lie inside the unit-norm tolerance. The error carries the computed norm so the caller can see how far off its pipeline is.

A zero vector fails check 3, since its norm is 0. A fourth check follows: the submitted `model_fingerprint` must be the shard's embedder's, so a client's vector still lands in the one space the arena holds.

All three are **validation refusals**, not a distinct error family: there is no `InvalidVector` type in the engine, and no per-check error name a client can match on. The refusal arrives as a validation-category error with the message above.

Client vectors are **not** auto-normalized, where an endpoint's rows are. The asymmetry is deliberate: an endpoint's scale is its own business and carries no information about correctness, while a non-unit vector from a client is a bug in the caller's pipeline, and a vector normalized on the caller's behalf would rank against the stored set as though it had always been right. Refusing catches it on the first write.

### 31. There is no validation on read

A vector opened from its sealed redb row is used as it stands. The arena stores no vectors; slot CRCs are not part of vector reads. Nothing here re-embeds it:

- **On the search path**, by design — a norm check per candidate would cost more than the distance computation it guards.
- **In the background**, because no worker does it. No `WorkerKind` variant scans arena slots or vectors; `EdgeScrub` walks the edge tables, not the arena. A slot's `metadata_crc32c` is written on every slot write and verified by nothing on a running server.

The consequence is stated plainly in [`../08_storage/07_failure_modes.md`](../08_storage/07_failure_modes.md) §5: a bit flip in a stored vector is not detected.

### 32. NaN and Inf

A non-finite element is refused at both entry points and nowhere else:

- **From the endpoint**: check 2 of §13, before normalization. Dividing by a NaN norm is never reached.
- **From clients**: `ENCODE_VECTOR_DIRECT`'s check 2 (§30).

### 33. Zero vectors

A zero vector has zero norm and is undefined under normalization. It is refused at both entry points:

- **From the endpoint**: the pre-normalization norm comes back below `ZERO_NORM_EPS` (`1e-8`), the contents are left untouched, and the dispatcher refuses the row. The vector is not stored.
- **From clients**: it fails the unit-norm check (§30).

In practice a well-trained model never emits an exact zero vector for a reasonable input; the guard exists so that if one ever does, the failure is loud rather than a division by zero propagated into the index.

### 34. Norm drift over operations

Some downstream operations (attractor dynamics, VSA bind/bundle) may produce intermediate vectors that aren't unit-norm. This is fine — the operations re-normalize their outputs before using them as queries or storing them.

The invariant: *stored* vectors and *query* vectors are unit-norm. *Intermediate* computations may temporarily produce non-unit vectors.

### 35. Cosine vs Euclidean

Cosine similarity is used throughout. For unit vectors:

```
euclidean_dist(a, b)² = ||a - b||²
                     = ||a||² - 2(a·b) + ||b||²
                     = 1 - 2(a·b) + 1
                     = 2 - 2(a·b)
```

So Euclidean distance² = 2 - 2 × dot product. Sorting by Euclidean distance ascending is equivalent to sorting by dot product descending. The choice between cosine and Euclidean is purely cosmetic for unit vectors.

Cosine similarity (dot product) is used directly. HNSW's hnsw_rs supports it natively.

---

*Continue to [`03_caching.md`](03_caching.md) for the cue cache.*
