# 07.04 Batching

How Brain gets more than one text into one embedding request, and what that buys.

> **The shipped mechanism is §3's per-shard batch window**, which every `ENCODE` goes through. §8 is the ceiling it works under, which is the provider's and not this engine's.

## 1. When batching helps

An embedding endpoint takes an array of inputs and answers them in one response. *n* texts in one request therefore cost one round trip where *n* requests cost *n*, and the saving is the whole of what batching buys here.

What it does **not** buy is compute. One request of ten rows and ten requests of one row cost the provider the same tokens and cost the deployment the same money. The latency saving is real; the bill is unchanged.

The cost is coupling. One request is one fate (§3.3): a fault, a throttle or a row-count disagreement fails every text in it, where ten separate requests would have failed one.

## 2. The trade-off, per path

| Path | Shipped | What it amortises |
|---|---|---|
| Single text | yes | nothing |
| Caller-supplied batch | yes | one round trip across the rows the caller already holds |
| Request-path window | yes | one round trip across the writes a shard had waiting (§3) |
| Several requests open at once | yes | nothing per request; it raises throughput by overlapping waits (§8) |

Whole-process throughput and the levers that move it are in [`02_inference_pipeline.md`](02_inference_pipeline.md) §19.

## 3. The request-path batch window

`ENCODE` does not call the dispatcher directly. It calls `embed_batched_reactor_safe` (`crates/brain-ops/src/embedding.rs:267-300`), which assembles a batch out of whatever that shard already has waiting.

The mechanism, per shard:

1. The request pushes its text onto the shard's embed queue together with a one-shot channel to be answered on.
2. It reads the count of batches currently in flight. If that count is below the limit, it raises the count and becomes the **collector**; otherwise it just waits, because a collector already running will drain its text when the request it is inside returns.
3. A collector loops: drain up to 32 texts off the queue, send them as one request, answer every requester it drained — itself included — then go round again. It returns when the queue is empty.

The queue and the in-flight count are thread-locals. One shard is one Glommio `LocalExecutor` is one thread, so a thread-local queue *is* a per-shard queue: nothing in it is `Send` and nothing crosses a shard boundary, and no handle has to be threaded through `OpsContext`.

Reading the count and raising it with no await in between is what makes the bound exact. A shard runs one task at a time, so no other request can observe room inside that gap.

### 3.1 The window has no timer

A batch is **exactly what arrived during the previous request**. There is no deadline, no sleep and no configured window:

- Under no load, a lone request finds room, collects a batch of one, and waits on nothing. It pays no latency for the window's existence.
- Under load, each round trip returns to a queue holding everything that arrived while it was open, and that is the next batch. The window widens itself with offered load and narrows itself without.

There is no configuration for a window Brain does not keep. A time-based window would add latency at low load to buy a round trip the shard does not need, and at high load the round trip itself is already the window.

### 3.2 The two bounds

**`MAX_BATCH_TEXTS = 32`** caps one batch's rows. What decides a window's width is the shard's request admission, which follows the WAL group-commit batch budget ([`../08_storage/02_wal.md`](../08_storage/02_wal.md) §8): only requests already admitted and sitting at the embed step can be collected into one request, and under the default budget that ceiling is the lower of the two, so a default deployment never reaches this cap. The cap binds only where the budget is configured to admit more, and what it refuses there is coupling rather than round trips — past the first few rows one request has no latency left to give back, while a wider batch puts more writes behind one fate (§3.3).

**The embedder's own `max_concurrent_passes`** caps how many of a shard's batches may be open at once (`crates/brain-ops/src/embedding.rs:216`). What binds it is a property of the provider, so the provider answers it: a model run on the calling thread is bound by the blocking lanes it occupies, and one reached over the network occupies none and is bound instead by how many round trips are worth holding open. Refusing a request the right to open its own round trip is the only reason a queue ever forms, and that is what makes the window collect: a request that finds no room is drained by a collector already running rather than opening a request of one row.

A shard at a hosted provider's bound therefore runs that many collectors on its reactor at once, each holding one slot and draining whatever is queued when its own request returns.

Neither bound is configurable: the row cap is compiled in, and the in-flight bound is derived from the machine by the provider.

**A provider's own array limit is a third bound and lives below this one.** `ApiDispatcher::embed_batch` splits a batch wider than `EmbeddingProvider::max_inputs` into several requests, in input order, rather than refusing it: the caller's rows are already durable work, and the width a provider accepts is not something the caller can be expected to know. `OpenAiEmbeddings` reports 2048, so the 32-row cap above is the binding one on the shipped configurations.

### 3.3 One batch is one fate

A request either produces one row per text or the batch fails as a whole:

- **The request fails.** Every requester receives `EmbedError::BatchFailed` carrying the original error's message. The specific variant is lost for every request after the first, because the error cannot be cloned; the message reaches the client either way.
- **The row count disagrees with the text count.** No row can be matched to a requester with any confidence, so the whole batch fails rather than pairing them up by position. That pairing is precisely the silent corruption this path must never produce ([`02_inference_pipeline.md`](02_inference_pipeline.md) §5).
- **A requester went away.** Its row is dropped and the rest of the batch is unaffected.
- **A collector is dropped mid-request.** A `Drop` guard returns its in-flight slot, so a dropped collector cannot wedge every later write on a count nobody will lower. Texts still queued behind it are picked up by the next request to arrive. Production request tasks are detached and run to completion, so this is a safety net rather than a path.

The collector also asserts that every entry it drained carries the same model fingerprint. A shard owns one embedder, so they always do — but answering a request with a vector from a different model is invisible at the call site and would silently poison the index, so the invariant is checked rather than trusted.

### 3.4 What the window produced

`embed_window_stats()` returns `(batches, texts)` for the calling shard since process start. The ratio is the mean window that shard's load actually produced: at one text per batch the requests never overlapped and the window bought nothing.

These are per-shard thread-locals. **No metric series carries them** and no admin surface reads them, so the ratio — and therefore the round trips the window saved — is not observable on a running deployment.

### 3.5 Where the request runs

Every helper in `brain-ops::embedding` guarantees the same thing: the shard's
reactor keeps turning for the length of the embed. *How* is the embedder's
answer, read from `Dispatcher::occupies_calling_thread`.

- **`false`** — the shipped answer, and `ApiDispatcher`'s. The pass is a wait
  and not work: the helper awaits it on the shard's own reactor, no blocking
  lane is taken, and achieved concurrency is the provider's own
  `max_concurrent_passes`.
- **`true`** — the default, and the shape of a pass that runs a model on the
  thread that polls it. The helper hands it to Glommio's blocking pool, and the
  lanes are then what bound the passes.

The default is `true`. A provider that waits but is treated as blocking is
merely slower than it could be; one that occupies the thread but is treated as
waiting stalls the shard's whole reactor for every pass — every request, read
and worker tick on that executor, not only its embeds.

## 4. The caller-supplied batch

`Dispatcher::embed_batch` honours a batch its caller already holds and never waits for one to form. The dispatcher does no windowing at all; the window of §3 is assembled a layer above, in `brain-ops`, because judging which requests are worth waiting for needs the shard's own view of what is in flight.

Two callers use it directly rather than through the window:

- The **statement embed worker**, which has a page of statements in hand.
- The **batch helper** `embed_batch_reactor_safe`, which is what the window's collector calls.

`CachingDispatcher::embed_batch` is a pure pass-through: the batch path neither reads nor writes the cue cache ([`03_caching.md`](03_caching.md) §11).

## 5. Per-shard, not global

Every piece of the window is per-shard: the queue, the in-flight count and the stats. Nothing coordinates across shards.

- No cross-shard synchronization on the hot path.
- A batch's rows are tied to one shard's executor, and its answers go back through channels local to that executor.

There is no global batcher that pools requests from every shard. Pooling them would be possible against an endpoint in a way it was not against a per-core model — the requests all go to one host — but it would put every shard's writes behind one fate (§3.3) and add a cross-executor hop to the write path to save round trips the provider charges nothing extra for.

What *is* process-wide is the cue cache ([`03_caching.md`](03_caching.md) §5), which is the sharing that pays: a cue embedded on one shard is a hit on every other.

## 6. Fairness within a batch

Every row of a batch finishes at the same wall time. A text that arrived just before the collector drained the queue waits the same as one that arrived just after the previous request returned.

The unfairness is bounded by the duration of one round trip, because that is the whole of the wait — there is no window on top of it (§3.1).

## 7. Batch heterogeneity

Rows in a batch can be any length. How each input is tokenized and how the endpoint pads or packs them is the endpoint's business ([`02_inference_pipeline.md`](02_inference_pipeline.md) §4): nothing here sorts or buckets rows by length, and nothing needs to, because a long row in the batch does not make the short ones cost more on this side.

What a long row does cost is the endpoint's latency for the whole request, which every row in it then waits for ([`07_failure_modes.md`](07_failure_modes.md) §3). An input the endpoint refuses outright fails the batch (§3.3), so one over-long memory takes the writes batched with it down — which is the argument for the 32-row cap rather than a wider one (§3.2).

## 8. The ceiling is the provider's

What a deployment can embed per second is not a property of this engine. It is the endpoint's rate limit, its concurrency allowance and the latency of the path to it, against the engine's three levers:

- **How many round trips one shard holds open**, which `ApiDispatcher` answers from the width of the provider runtime those requests run on, floored at one and ceilinged by that runtime's cap (`crates/brain-llm/src/embedding/dispatcher.rs:231-233`). No provider publishes its tolerance as a number Brain could read, so this is a figure sized against the machine rather than negotiated.
- **How many shards there are**, each with its own window and its own open requests.
- **The cue cache and the dedup check**, which remove calls entirely ([`02_inference_pipeline.md`](02_inference_pipeline.md) §19).

A throttled endpoint answers `ProviderRateLimit` carrying whatever `retry_after_ms` it asked for, and the embed fails rather than being retried here ([`02_inference_pipeline.md`](02_inference_pipeline.md) §11). Nothing in the engine backs off, paces itself to a published limit, or sheds load to stay under one: a deployment sizes its endpoint's limit against its own write rate ([`01_model_choice.md`](01_model_choice.md) §2.4).

Pieces that would have to be designed if the engine were to manage that ceiling itself:

- Whether a throttle paces later requests, and on what signal, given that the only one it gets is per-request.
- Whether a throttled write is retried after its ack or fails before it, which is a durability question and not a latency one.
- Whether the bound on open requests becomes per-endpoint rather than per-shard, which needs cross-shard coordination the write path does not have.

## 9. The device is the endpoint's

There is no device selection here, no fallback policy and no device memory accounting, because no model runs in this process on an embed's behalf. Whether the endpoint serves its model from a CPU, a GPU or an accelerator nobody has named is invisible — and deliberately so: a precision or kernel change at the endpoint keeps the deployment's fingerprint as long as its rows still measure into the same vector space ([`05_fingerprinting.md`](05_fingerprinting.md) §4).

A deployment that wants its embeddings on a GPU provisions one behind `base_url`. Nothing about that reaches this configuration, and there is **no configuration key for a device**: `[embedder]` accepts exactly the keys of [`01_model_choice.md`](01_model_choice.md) §7, and the section is `deny_unknown_fields`, so inventing one is a boot failure rather than a no-op.

---

*Continue to [`05_fingerprinting.md`](05_fingerprinting.md) for the model fingerprint.*
