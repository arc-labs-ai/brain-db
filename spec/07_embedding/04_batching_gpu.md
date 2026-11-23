# 07.04 Batching and GPU

How Brain gets more than one text through a forward pass at a time, and what a GPU path would add.

> **Two separate things live in this file.** §3–§7 specify the **per-shard CPU batch window**, which ships and which every `ENCODE` goes through. §8 onward describe the **GPU path, which does not exist**: `EmbedderConfig::device` is a forward-compatibility slot, the model loader refuses anything other than `Device::Cpu` with `EmbedError::UnsupportedDevice` before it does any I/O, and there is no CUDA feature to compile in. Read §8 onward as design, not as behaviour a deployment can select.

## 1. When batching helps

A BERT forward pass over *n* texts costs less than *n* passes over one text each, because the matmuls amortise across the rows. The saving is real and bounded: measured on CPU, a full thirty-two-text pass costs about three quarters of what its rows cost separately, and per-text cost is already flat from about eight rows on. Batching buys a fraction, not a multiple.

The cost is padding. A batch pads every row to its longest row's token count, so a batch mixing a 10-token text with a 500-token one pays 500 tokens for both. Batching therefore wins when the rows are of similar length and loses when they are not.

## 2. The trade-off, per path

| Path | Shipped | What it amortises |
|---|---|---|
| CPU, single text | yes | nothing |
| CPU, caller-supplied batch | yes | one forward pass across the rows the caller already holds |
| CPU, request-path window | yes | one forward pass across the writes a shard had waiting (§3) |
| GPU, batched | **no** | the same idea, much wider (§8) |

Whole-process CPU throughput and the reason it scales on the shard axis rather than by widening one pass are in [`02_inference_pipeline.md`](02_inference_pipeline.md) §19.

## 3. The request-path batch window

`ENCODE` does not call the model directly. It calls `embed_batched_reactor_safe` (`crates/brain-ops/src/embedding.rs:267-300`), which assembles a batch out of whatever that shard already has waiting.

The mechanism, per shard:

1. The request pushes its text onto the shard's embed queue together with a one-shot channel to be answered on.
2. It reads the count of batches currently inside the model. If that count is below the limit, it raises the count and becomes the **collector**; otherwise it just waits, because a collector already running will drain its text when the pass it is inside returns.
3. A collector loops: drain up to 32 texts off the queue, run them as one forward pass, answer every requester it drained — itself included — then go round again. It returns when the queue is empty.

The queue and the in-flight count are thread-locals. One shard is one Glommio `LocalExecutor` is one thread, so a thread-local queue *is* a per-shard queue: nothing in it is `Send` and nothing crosses a shard boundary, and no handle has to be threaded through `OpsContext`.

Reading the count and raising it with no await in between is what makes the bound exact. A shard runs one task at a time, so no other request can observe room inside that gap.

### 3.1 The window has no timer

A batch is **exactly what arrived during the previous forward pass**. There is no deadline, no sleep and no configured window:

- Under no load, a lone request finds room, collects a batch of one, and waits on nothing. It pays no latency for the window's existence.
- Under load, each pass returns to a queue holding everything that arrived while it ran, and that is the next batch. The window widens itself with offered load and narrows itself without.

There is no configuration for a window Brain does not keep. A time-based window would add latency at low load to buy throughput the shard does not need, and at high load the pass itself is already the window.

### 3.2 The two bounds

**`MAX_BATCH_TEXTS = 32`** caps one batch's rows. What decides a window's width is the shard's request admission, which follows the WAL group-commit batch budget ([`../08_storage/02_wal.md`](../08_storage/02_wal.md) §8): only requests already admitted and sitting at the embed step can be collected into one pass, and under the default budget that ceiling is the lower of the two, so a default deployment never reaches this cap. The cap binds only where the budget is configured to admit more, and what it refuses there is padding rather than passes — a batch pads every row to the longest row's token count, and past the first few rows the shared matmul has no amortisation left to give back.

**`MAX_BATCHES_IN_FLIGHT = 1`** caps how many of a shard's batches may be inside the model at once. Refusing a request the right to open its own pass is the only reason a queue ever forms, and a bound equal to the blocking pool's width keeps every pool thread fed while leaving every further request to *widen* a batch instead of opening a pass that would only queue inside the pool and amortise nothing. Glommio gives a shard one blocking thread pinned to the shard's own core, so one pass at a time is what that pool can run.

Both bounds are compiled in. Neither is configurable.

### 3.3 One batch is one fate

A forward pass either produces one row per text or the batch fails as a whole:

- **The pass fails.** Every requester receives `EmbedError::BatchFailed` carrying the original error's message. The specific variant is lost for every request after the first, because the error cannot be cloned; the message reaches the client either way.
- **The row count disagrees with the text count.** No row can be matched to a requester with any confidence, so the whole batch fails rather than pairing them up by position. That pairing is precisely the silent corruption this path must never produce.
- **A requester went away.** Its row is dropped and the rest of the batch is unaffected.
- **A collector is dropped mid-pass.** A `Drop` guard returns its in-flight slot, so a dropped collector cannot wedge every later write on a count nobody will lower. Texts still queued behind it are picked up by the next request to arrive. Production request tasks are detached and run to completion, so this is a safety net rather than a path.

The collector also asserts that every entry it drained carries the same model fingerprint. A shard owns one embedder, so they always do — but answering a request with a vector from a different model is invisible at the call site and would silently poison the index, so the invariant is checked rather than trusted.

### 3.4 What the window produced

`embed_window_stats()` returns `(batches, texts)` for the calling shard since process start. The ratio is the mean window that shard's load actually produced: at one text per batch the requests never overlapped and the window bought nothing.

These are per-shard thread-locals read by the load-test harness (`crates/brain-server/benches/embed_batch_window.rs`). **No metric series carries them** and no admin surface reads them.

### 3.5 Where the pass runs

Every helper in `brain-ops::embedding` guarantees the same thing: the shard's
reactor keeps turning for the length of the embed. *How* is the embedder's
answer, read from `Dispatcher::occupies_calling_thread`.

- **`true`** — the pass is uninterruptible work on the thread that polls it, as
  a local forward pass is. The helper hands it to Glommio's blocking pool,
  inside the intra-op Rayon pool that confines its matmul. The lanes are then
  what bound the passes, which is the width `max_concurrent_passes` reports.
- **`false`** — the pass is a wait and not work, as a hosted request is. The
  helper awaits it on the reactor: no blocking lane is taken and no Rayon pool
  entered, so achieved concurrency is the provider's own
  `max_concurrent_passes` rather than the lower of that and the pool's width.

The default is `true`. A provider that waits but is treated as blocking is
merely slower than it could be; one that occupies the thread but is treated as
waiting stalls the shard's whole reactor for every pass — every request, read
and worker tick on that executor, not only its embeds.

## 4. The caller-supplied batch

`Dispatcher::embed_batch` honours a batch its caller already holds and never waits for one to form. The model surface does no windowing at all; the window of §3 is assembled a layer above, in `brain-ops`, because judging which requests are worth waiting for needs the shard's own view of what is in flight.

Two callers use it directly rather than through the window:

- The **statement embed worker**, which has a page of statements in hand.
- The **batch helper** `embed_batch_reactor_safe`, which is what the window's collector calls.

`CachingDispatcher::embed_batch` is a pure pass-through: the batch path neither reads nor writes the cue cache ([`03_caching.md`](03_caching.md) §11).

## 5. Per-shard, not global

Every piece of the window is per-shard: the queue, the in-flight count, the stats, and the blocking thread the pass runs on. Nothing coordinates across shards.

- No cross-shard synchronization on the hot path.
- A batch's rows are tied to one shard's executor, and its answers go back through channels local to that executor.
- Throughput scales on the shard axis ([`02_inference_pipeline.md`](02_inference_pipeline.md) §19).

There is no global batcher that pools requests from every shard, and on CPU there would be nothing to pool them onto: a shard's pass runs on that shard's own core.

## 6. Fairness within a batch

Every row of a batch finishes at the same wall time. A text that arrived just before the collector drained the queue waits the same as one that arrived just after the previous pass returned.

The unfairness is bounded by the duration of one forward pass, because that is the whole of the wait — there is no window on top of it (§3.1).

## 7. Batch heterogeneity

Rows in a batch can have different token counts. The model handles that through attention masking: shorter sequences are padded with `[PAD]` and the mask tells the model to ignore those positions. Passing the mask is not optional — without it the model attends to padding and contaminates the `[CLS]` row of every short text in the batch ([`02_inference_pipeline.md`](02_inference_pipeline.md) §10).

The padding cost stands: a batch where one row is 512 tokens and the rest are 50 runs at the 512-token row's cost. Brain does **not** sort or bucket rows by length within a batch. Sequence bucketing is a possible improvement; for now the 32-row cap is what bounds the waste.

## 8. The GPU path (not shipped)

What a GPU would buy is throughput at the cost of:

- GPU VRAM for weights and activations.
- A higher latency floor for a single-item pass, from kernel launch overhead.
- Operational complexity: drivers, monitoring, and device sharing if multi-tenant.

It would earn its keep by making §3's window much wider — the padding cost that caps a CPU batch at 32 rows is cheap enough on a GPU to batch hundreds.

None of it exists. There is no device selection, no fallback-to-CPU policy, no GPU memory accounting and no backpressure error, and **no configuration key for any of them**: `[embedder]` accepts exactly the two keys of [`01_model_choice.md`](01_model_choice.md) §7, and the section is `deny_unknown_fields`, so inventing one is a boot failure rather than a no-op.

The pieces that would have to be designed when the path lands:

- Which device a shard dispatches to, and what happens when a shard's device is busy.
- Whether a GPU failure falls back to CPU or fails the write, and how a recovered device is detected.
- Whether the window's bounds stay per-shard or become per-device.
- Whether backpressure sheds work, which the CPU path deliberately does not do ([`02_inference_pipeline.md`](02_inference_pipeline.md) §20).

Determinism would also need stating: a GPU's output is not bit-identical to the CPU's, and the cue cache compares only fingerprints, which do not name a device.

## 9. The CPU-only deployment

Every deployment is a CPU-only deployment. It is simpler to operate — no drivers, no device monitoring — and the batch window is what makes a loaded shard spend one forward pass on many rows instead of one pass each.

---

*Continue to [`05_fingerprinting.md`](05_fingerprinting.md) for the model fingerprint.*
