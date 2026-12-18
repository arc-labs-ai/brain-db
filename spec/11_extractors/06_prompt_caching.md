# 11.06 Prompt Caching

How Brain's LLM tier uses provider-side prompt caching to keep cost and latency bounded. Applies to every LLM call that ships through `brain-llm` — the extractor tier and the supersession judge alike.

## Why

Each LLM call from the extractor tier carries a substantial system prompt — role description, output schema, extraction rules. The per-call query body is small relative to that header. Without caching, every call re-sends and re-tokenises the header.

Anthropic and OpenAI both offer **prompt caching** that lets the provider keep a tokenised prefix warm. Steady-state, the per-call cost drops to (cached header read) + (new query body). The saving is bounded by the providers' published cached-input rate: Brain prices a cache read at a tenth of the live input rate on Anthropic and a quarter on gpt-4.1, so the ceiling on the saving is the fraction of input tokens that live in the stable prefix. Latency drops too, since the provider skips re-encoding the prefix.

## How it's structured

A call carries a list of `SystemBlock { text, cache }` plus one user message.
For the extractor tier, `build_extractor_system_blocks` produces **at most two**
system blocks:

| Block | Content | Cached? | Always present? |
|---|---|---|---|
| Role block | Persona + decision protocol + extraction rules | yes | yes |
| Examples block | The extractor's declared `examples:`, pretty-printed JSON | yes | **only when the declaration carries `examples:`** |
| Query block (user message) | Memory text + prior entities + bounded neighbor and summary context | no | yes |

There is no cached JSON-Schema block. The declared `response_schema:` is used
for **local** validation of the reply (§11/01 §23); it is not sent as a cached
system block, and the second cached block — when there is one — carries the
schema's *examples*, not its schema.

The supersession judge sends **one** system block: its role block. Its reply is
a single word, so it has neither examples nor a schema to send (§11/01 §30).

Both cached blocks are byte-stable for a given extractor version. The provider's
cache key is the prefix hash, so as long as the role and examples have not
changed, every subsequent call within the TTL reads from the warm prefix.

## API shape (Anthropic)

```jsonc
{
  "system": [
    { "type": "text", "text": "<role block>", "cache_control": { "type": "ephemeral" } },
    { "type": "text", "text": "<schema block>", "cache_control": { "type": "ephemeral" } }
  ],
  "messages": [
    { "role": "user", "content": "<query block>" }
  ]
}
```

A `cache_control: ephemeral` block tells Anthropic to keep that prefix in the
ephemeral cache (5-minute TTL, refreshed on each hit). The query block is
regular content and is not cached.

Anthropic allows **at most four** `cache_control` breakpoints per request, and
the provider adapter asserts that bound. Brain's two blocks sit well under it,
but an extractor surface that grew more cached blocks would hit a hard provider
limit rather than degrading.

**OpenAI: the cached blocks lead, and the cache key names them.** The Chat
Completions API has no per-block `cache_control`, so the adapter concatenates
every system block into one system message. The request carries, in order: the
response schema (`response_format`), the system message, the memory (the
cached user context) and the task. Everything up to the end of the system
message is byte-identical for every compose call of one extractor version, so
the provider's automatic prefix cache serves it for every memory, not only for
repeated calls on the same memory.

A compose request also sets `prompt_cache_key` to a hash of the system blocks
and the response schema — the shared prefix and nothing after it. The provider
routes requests by this key together with the prefix hash; a key that changed
per memory would spread compose calls over machines whose caches never saw the
prefix. The memory and the task never enter the key.

Provider rules this relies on
(<https://developers.openai.com/api/docs/guides/prompt-caching>): a cache hit
needs the whole rendered prefix to match; prompts under 1,024 tokens are not
cached; the cache lives on individual machines and requests are routed by the
initial prefix tokens and the `prompt_cache_key`; cached reads are reported as
`usage.prompt_tokens_details.cached_tokens` and cache writes as
`usage.prompt_tokens_details.cache_write_tokens`. The adapter subtracts both
from `prompt_tokens`, so live input, cache writes and cache reads are each
billed at their own rate.

## Cache TTL behavior

The ephemeral cache TTL is **provider-controlled** (5 minutes for Anthropic at time of writing). Each cache hit refreshes the TTL, so a steady stream of extractor calls keeps the prefix warm indefinitely.

A cold start — first call after a TTL expiry — pays the full prefix tokenisation cost plus a small cache-write overhead. Subsequent calls within the TTL window read from cache.

## Steady-state targets

Design targets, not measurements — no cache-hit ratio has been measured against
production traffic. For a deployment running real extraction traffic:

| Metric | Target |
|---|---|
| Cache hit ratio (cache_read / total input tokens) | ≥ 0.7 |
| First-call cost (cache miss) | ~1.0× baseline |
| Steady-state cost (cache hit) | ~0.1-0.3× baseline |

The 0.7 floor reflects that some calls always pay the cold-start tax — first call per shard after a restart, first call after a TTL expiry on a low-volume shard, the first call after a prompt edit (which invalidates the cache).

## What is recorded

`brain-llm`'s response handling captures the cache counters the provider
returns, on every `LlmResponse`:

- `cache_creation_input_tokens` — tokens written to cache on this call, billed
  at the cache-write rate. Anthropic reports it; OpenAI reports it as
  `prompt_tokens_details.cache_write_tokens`.
- `cache_read_input_tokens` — tokens read from cache on this call, billed at
  the cache-read rate.

Each compose call's usage is added to its derivation attempt
(`ProviderCallDiagnostics::add_usage`), and the attempt reports it as the
verdict's `DerivationUsage` — `prompt_tokens` (cached included),
`cached_tokens`, `completion_tokens`, `reasoning_tokens` — on the subscription
stream ([05.05](../05_operations/05_subscribe.md)). That is where a cache-hit
ratio is read: cached tokens over prompt tokens per derivation.

There are no per-shard cache-token metric series: no
`llm_cache_read_input_tokens_total` and no `llm_input_tokens_total`. The
tier's spend is `brain_extractor_llm_micro_usd_spent_total`.

## Invalidation triggers

A change to either cacheable block evicts the prefix:

1. The role block changes — which means the binary changed, since the role text
   is `ROLE_BLOCK`, a `const &str` in
   `crates/brain-extractors/src/llm/extractor.rs:757`, not a schema field.
2. The declared `examples:` change — next call is a cache miss.
3. Provider-side eviction (TTL expiry, capacity, a provider deploy) — next call
   is a cache miss.

Brain does not fight (3): the cache is a provider primitive Brain does not
control. (1) is a release event and (2) is operator-driven; both are accepted,
and the audit rows' cache counters are where the change shows up.

## Plays well with Brain cache

Brain's own `llm_cache.redb` (see [`./05_idempotency.md`](./05_idempotency.md)) is upstream of provider-side prompt caching. The local cache short-circuits the entire LLM call on a hit against its **four**-component key — `(input_hash, extractor_id, model_id, credential_scope)` — with no provider call at all. Provider-side prompt caching kicks in only when the local cache misses but the prompt prefix is still warm at the provider.

The two caches are complementary: the local one handles exact-replay idempotency; the provider one handles repeated-prefix amortisation.
