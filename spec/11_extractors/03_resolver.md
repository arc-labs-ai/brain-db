# 11.03 Resolver Integration

How pattern, classifier and LLM extractor outputs become persisted
entities / statements / relations. The resolver is the bridge
between **mentions** (per-text spans) and **canonical knowledge
records**.

Cross-references:
- [`./01_extractor_tiers.md`](./01_extractor_tiers.md) — emits
  `EntityMention` / `StatementMention` / `RelationMention`.
- [`../02_data_model/06_entity_lifecycle.md`](../02_data_model/06_entity_lifecycle.md)
  — entity merge, alias and tombstone lifecycle.
- [`../15_background_workers/06_typed_graph_workers.md`](../15_background_workers/06_typed_graph_workers.md)
  — the worker that drives the resolver, and the ambiguity-resolver sweep.

## 1. The resolver pipeline

```text
ExtractorRun → Vec<ExtractedItem>
                  │
                  ▼
  for each item:
    match item {
      EntityMention { entity_type_qname, text, .. } →
        resolve_or_create (ten-step gauntlet) → EntityId (existing or new)
      StatementMention { kind, subject_text, ... } →
        resolve_subject → intern predicate → statement_create
      RelationMention { relation_type, subject_text, object_text, ... } →
        resolve_subject → resolve_object → intern relation type → relation_create
    }
                  │
                  ▼
  Persisted Entity / Statement / Relation rows
  + one mention edge per surface + audit rows
```

The pipeline runs **inside the per-shard extractor worker**, after each
extractor returns (see
[`../15_background_workers/06_typed_graph_workers.md`](../15_background_workers/06_typed_graph_workers.md)).
Resolver work shares the worker's background budget, not ENCODE's, so it is
never part of a write's acknowledged latency.

Every read and write the resolver performs happens inside the write
transaction the caller opened, so a resolution is atomic with the statement,
relation and mention-edge writes that depend on it.

## 2. Entity resolution — ten steps

The authoritative gauntlet is the module doc,
`crates/brain-extractors/src/resolver.rs:1-85`: **nine lookup steps, then a
create step.** The first step that produces a unique hit returns; nothing below
it runs. Each step names the `ResolutionTier` it reports, and the two are not
one to one — four steps report `Alias` and two report `Exact`.

| Step | Path | Reports | Threshold |
|---|---|---|---|
| 1 | **Exact** — normalized form in the `(entity_type_id, normalized_name)` canonical-name index | `Exact` | — |
| 2 | **Alias** — the same normalized form in the alias index | `Alias` | — |
| 3 | **Cross-type exact** — the same normalized name under a **different** entity type, taken only when **exactly one** such entity exists | `Exact` | — |
| 4 | **Trigram fuzzy** — trigram-overlap candidates from `entity_trigrams`, scored by Jaccard; at or above the floor the surface form is added as an alias | `Alias` | `DEFAULT_FUZZY_THRESHOLD = 0.75` (`resolver.rs:130`) |
| 5 | **Token-containment coref** — the surface's normalized tokens are a strict subset of **exactly one** candidate's canonical name ("Niraj" → "Niraj Georgian") | `Alias` | — |
| 6 | **Diminutive coref** (Person only) — a single-token surface of at least `MIN_DIMINUTIVE_LEN` characters that is a strict prefix of **exactly one** candidate's first name ("Mel" → "Melanie") | `Alias` | — |
| 7 | **Retroactive nickname absorption** (Person only) — the mirror of step 6: a fuller name aliases onto the pre-existing single-token nickname it extends | `Alias` | — |
| 8 | **Embedding HNSW** — embed the surface form, ask the entity HNSW for the `type_id`-filtered top-K | `Embedding` | `EMBED_RESOLVE_THRESHOLD = 0.78` cosine (`resolver.rs:140`), from `[extractors.resolver] embed_threshold` |
| 9 | **Disambiguation** — a second opinion on the embedding step's candidate | `Disambiguated` | band is `[PARTIAL_MATCH_FLOOR = 0.7, 0.78)` (`resolver.rs:153`) |
| 10 | **Create** — mint the entity | `Created` | — |

**Steps 4 through 7 only ever consider the trigram candidate set**, so a
surface form that produces no trigram candidates skips all four. Step 8 asks
the HNSW for `EMBED_RESOLVE_TOP_K = 8` neighbours and then type-filters them,
which is enough to break a near-tie without an `entity_get` per neighbour
becoming the dominant cost.

Every step that merges on a *string* signal — 3 through 7 — and the step-8
auto-alias **refuse to merge across differing digit runs**. `eval-0916` and
`eval-0917`, `run 41` and `run 42` stay distinct however close they look, and
the guard is what keeps a fuzzy or prefix rule from collapsing a numbered
series into one entity (`digit_runs_compatible`, `resolver.rs:1811`).

Step 2's index is multi-valued. When more than one entity shares an alias the
**smallest `EntityId` wins** — a deterministic byte order, so the answer is
stable across re-runs rather than dependent on iteration order.

Step 3 exists because the pattern and LLM tiers routinely assign **different**
type ids to the same referent — "Atlas" under one type and "The Atlas", which
normalizes to the same key, under another. Without a cross-type check the
referent fragments into two nodes and its relations split across them, which
breaks multi-hop reads even though every individual fact was extracted. The
exactly-one guard is what keeps a genuine homograph ("Apple" the company versus
the fruit) from being conflated.

Steps 5, 6 and 7 all demand **exactly one** candidate and abstain otherwise:
"John" against both "John Smith" and "John Doe" is genuinely ambiguous, and
"Sam" against both "Samuel" and "Samantha" likewise, so the resolver mints
rather than guesses. Step 7 adds one more guard — a nickname already bound to a
fuller form does not absorb a second one, so once "Mel" has taken "Melanie", a
later "Melissa" stays separate. That is the residual over-merge boundary: the
first fuller name to arrive claims the bare nickname even if a later one would
have been equally plausible.

**Step 9 is live, not planned**, and it is consulted in **both** directions —
not only on an ambiguous-band candidate:

- On an **at-or-above-threshold** hit, because a high cosine alone does not
  prove identity: "Japan" and "Tokyo" are both Places and score close.
- On a candidate in the ambiguous band `[0.7, 0.78)`.

`Confirmed` aliases the surface form and returns `Disambiguated`. `Rejected`
mints a distinct entity and enqueues **no** merge proposal, because the two are
confirmed distinct. `Uncertain` or `Skipped` leaves the cosine as the sole
arbiter: above the threshold it still aliases and reports `Embedding`; in the
ambiguous band it falls through to create. The backend is a
`brain_llm::LlmClient`, and the LLM is **never** called inside the write
transaction (§10).

**Step 10 — create.** Mint a fresh UUIDv7 `EntityId`, intern the entity type if
it is not already known, embed the canonical name when an HNSW is wired, write
the entity row and the durable vector row, and **stage** the HNSW insert in a
`StagedEntityVectors` the caller flushes once its write transaction has
committed. The HNSW cannot un-insert, so a rolled-back pass drops its staging
area instead of flushing it. Staged vectors stay visible to step 8 for the rest
of the pass, so two paraphrases inside one memory still collapse onto one
entity; a worker-driven HNSW backfill is not needed because entity creation is
rare relative to statement creation. A candidate left in the ambiguous band
also enqueues a `Pending` merge proposal here (§4).

### 2.1 When steps 8 and 9 do not run

Both depend on wiring the caller supplies: an entity HNSW and an embedder for
step 8, a disambiguator for step 9. A caller that passes `None` for either
**skips those steps entirely** — the gauntlet still flows through 1-7 and 10
unchanged, and a failure inside the embedding path (embedder error, HNSW lock
contention) logs at `warn` and falls through rather than aborting the
transaction.

`resolve_or_create` is exactly `resolve_or_create_with_deps` with both
dependency slots `None`.

### 2.2 The outcome

```rust
pub enum ResolutionTier {
    Exact,
    Alias,
    Fuzzy,          // never produced
    Embedding,
    Disambiguated,
    Created,
}

pub struct Resolution {
    pub entity_id: EntityId,
    pub tier: ResolutionTier,
    /// The resolver's confidence in this match, in `[0.0, 1.0]`.
    pub confidence: f32,
}
```

Six variants (`resolver.rs:187-208`), **five of them reachable**.
`ResolutionTier::Fuzzy` is never constructed: the trigram step adds an alias
and reports `Alias`, exactly as steps 5-7 do (`resolver.rs:70-71`). So the
`fuzzy` label on the resolver metric and the `TIER_2_FUZZY` audit byte (§9) are
both dead counters.

The resolver **always** resolves or mints: there is no ambiguous or unresolved
outcome it can return to the extractor worker.

`confidence` is the match's real strength, not a constant. The identity steps —
exact, cross-type exact, alias, the three coref steps and create — carry `1.0`.
The scored steps carry what they scored: cosine for embedding, and the
disambiguator's own confidence for a confirmed match. The per-mention
resolution audit records it, so a logged derivation says how strong the match
was and not only which step fired.

### 2.3 Surface-form cleanup before step 1

A Person surface has any leading greeting or vocative stripped before anything
else runs. "Hey Mel", "Thanks Mel" and "Yeah Mel" arrive as standalone Person
surfaces, and each would otherwise mint a distinct entity that fragments one
person's facts. The leading token is matched against a small closed set of
English discourse markers, and the **cleaned** form is what flows through the
whole gauntlet — so a freshly-minted entity also carries the clean canonical
name ("Mel", not "Hey Mel").

It is Person-gated because stripping a leading word from a non-person name is
unsafe: the company "Hello Fresh" must stay intact. The token list also
excludes words that could plausibly begin a real name ("well", "so", "man").

Steps 6 and 7 impose one further floor: a single-token Person surface shorter
than `MIN_DIMINUTIVE_LEN = 3` characters ("Al", "Jo", "Ed") is not treated as a
nickname at all, because many distinct names share a two-character stem.

## 3. Predicate / relation-type resolution

For `StatementMention` / `RelationMention` the worker interns the qname rather
than looking it up:

```rust
predicate_intern_or_get(wtxn, scope, name, 0, now) -> PredicateId
relation_type_intern_or_get(wtxn, scope, name, 0, now) -> RelationTypeId
```

An unknown predicate or relation type is **coined**, not refused. The [system schema](../03_schema/06_system_schema.md) supplies an open vocabulary and a generic graph type.

## 4. Auto-creation policy, and the merge-review queue

Predicates and relation types are coined at write time. Entity types are not:
the system schema declares none (detection labels only find spans), so a
classifier `EntityMention` grounds an entity only when

- the memory's namespace (any of its scopes) or the system namespace declares
  the mention's type name in an active schema,
- the mention's `extractor_id` is a registered `classifier` extractor, and
- the memory's text holds the mention's surface at its `start..end` offsets.

Any other mention is dropped before resolution and counted on the apply's
`entity_evidence_unresolved` drop metric. A statement or relation whose subject
or object surface no grounded mention of the same memory names does not mint an
entity: an unresolved object that the memory's text cites becomes a text value,
and an uncited one drops the triple. A memory written in a namespace with no
declared entity types therefore derives no typed-graph entities from classifier
mentions.

What the resolver refuses to do silently is **merge** on a weak signal. A
surface form whose best embedding neighbour lands in the ambiguous band — close
enough to be suspicious, not close enough to alias — gets a fresh entity *and*
a `Pending` `MergeReviewProposal` tagged `proposal_tier::EMBEDDING`. The
ambiguity-resolver worker re-checks the pair as the HNSW absorbs more aliases
and paraphrases, merging the new entity into the candidate if the recomputed
cosine clears the auto-apply threshold. The alternative — aliasing on a 0.72
cosine — merges two real-world things into one entity, which is the one error in
this path that cannot be undone by waiting.

A `Rejected` disambiguator verdict writes no proposal at all: the two have been
confirmed distinct, so re-checking them later would only burn another model
call.

## 5. Confidence chaining

Two confidences exist per mention and are recorded separately, not multiplied:

- The **extractor's** confidence, carried on the `ExtractedItem` and written to
  the mention edge and to the statement's evidence.
- The **resolver's** confidence (§2.2), written to the per-mention resolution
  audit row.

There is no `final_confidence` field. Statement confidence is computed from
evidence by the noisy-OR aggregation in
[`../02_data_model/07_statement.md`](../02_data_model/07_statement.md), and that
aggregation runs only when inline evidence carries a non-zero
`confidence_milli`.

## 6. Idempotency

The resolver has no probe of its own and no replay flag. Re-running an
extraction over an unchanged memory re-runs the gauntlet, and the determinism
comes from the lookup contract: given the same database state and the same
surface form, the resolver returns the same `EntityId`. The second pass
therefore hits step 1 or step 2 on everything the first pass minted.

Step 10 uses UUIDv7, so two resolves of the same brand-new surface form produce
different ids only if **both** miss every earlier step — the intended
split-brain semantics for two simultaneous extractions of the same new name.

What stops duplicate rows downstream is the apply layer's content idempotency,
not the id allocator; [`./05_idempotency.md`](./05_idempotency.md) §4 has the
mechanism.

## 7. Errors

```rust
pub enum ResolverError {
    EmptyNormalizedName,
    EntityOp(EntityOpError),
    EntityTypeOp(EntityTypeOpError),
    TrigramOp(TrigramOpError),
    MergeReview(MergeReviewError),
    Storage(redb::StorageError),
    Table(redb::TableError),
}
```

`EmptyNormalizedName` is the only logical error — a surface form that
normalises to the empty string. Extractors that emit pure whitespace are
dropped at the worker layer before they reach here. The rest are storage-level
and propagate to the worker, which fails the memory's extraction rather than
the ENCODE that produced it. No resolver error fails a write.

## 8. Configuration

The resolver has **one** configuration key:

```toml
[extractors.resolver]
embed_threshold = 0.78    # cosine floor for auto-aliasing at the embedding rung
```

Nothing else about the gauntlet is configurable. There are no per-step enable
flags, no fuzzy-threshold key, no top-K key and no type-constraint mode: every
other threshold and the top-K are constants in `resolver.rs`. The type filter
is not a mode either — it is always on, scoping every step to the mention's own
`entity_type_id`, with step 3 the one deliberate exception. The config structs
use `deny_unknown_fields`, so a key that is not in the table above is a **boot
failure**, not a no-op.

The brainschema grammar does accept a per-extractor `resolver { ... }` block,
and it configures nothing. The parser **discards the body** and pushes an empty
`ResolverConfig {}` — a struct with no fields
(`crates/brain-protocol/src/schema/ast.rs:438`,
`crates/brain-protocol/src/schema/parser.rs:898-902`). A declaration carrying
one is accepted and changes no behaviour.

## 9. Audit and observability

Every resolution appends one row to `entity_resolution_audit`, inside the
extraction write transaction, so it rides the existing commit with no extra
fsync (`crates/brain-metadata/src/tables/audit.rs:239-250`):

```rust
pub struct ResolutionAudit {
    pub audit_id_bytes: [u8; 16],      // UUIDv7 — time-ordered without an index
    pub candidate_name: String,
    pub entity_type_id: u32,
    pub resolved_entity_bytes: Option<[u8; 16]>,
    pub outcome: u8,                   // resolution_outcome::*
    pub confidence: f32,
    pub created_at_unix_nanos: u64,
    pub candidates_blob: Vec<u8>,      // empty on a tier-1 exact win
}
```

The write is best-effort: a failure is logged and swallowed rather than failing
the extraction. Rows are append-only — a re-extraction adds rows instead of
overwriting — which is what preserves the resolution history.

`outcome` is a stable byte from `resolution_outcome`
(`crates/brain-metadata/src/tables/audit.rs:225-236`), and **that module has its
own tier numbering, which is not the gauntlet's.** It has four tier bytes for
ten steps, so an audit row is far coarser than the step that produced it:

| `resolution_outcome` constant | Byte | Written for gauntlet tier |
|---|---|---|
| `TIER_1_EXACT` | 0 | steps 1, 2, 3 **and** 4, 5, 6, 7 — everything reporting `Exact` or `Alias` |
| `TIER_2_FUZZY` | 1 | never written — `ResolutionTier::Fuzzy` is never produced (§2.2) |
| `TIER_3_EMBEDDING` | 2 | step 8 |
| `TIER_4_LLM` | 3 | step 9 |
| `CREATED` | 4 | step 10 |
| `AMBIGUOUS` | 5 | never written here |
| `NOT_RESOLVED` | 6 | never written here |
| `TOMBSTONED_ENTITY_GC` | 7 | written by the entity-GC sweeper, not by a resolve |

An alias hit is recorded as `TIER_1_EXACT` because it *is* an exact match, just
against the alias index rather than the canonical-name index — but that also
means an audit row cannot tell a canonical-name hit from a nickname merge.
`AMBIGUOUS` and `NOT_RESOLVED` exist for callers that can abstain and are never
written on this path, since the resolver always resolves or mints.

So an operator reconciling an audit row against §2 needs this mapping, and
should not read `TIER_3_EMBEDDING` as "the third step": it is step 8.

One metric, with a per-tier label:

```
brain_extractor_resolver_outcome_total{shard, tier}
```

`tier` is one of `exact`, `alias`, `fuzzy`, `embedding`, `disambiguated`,
`create` — six labels, of which `fuzzy` is always zero (§2.2), and `alias`
counts steps 2 and 4-7 together. There is no per-tier latency histogram and no
per-tier cost counter;
the disambiguator's model spend lands in the `llm_spend` ledger under
`ENTITY_DISAMBIGUATION` (see
[`./01_extractor_tiers.md`](./01_extractor_tiers.md) §22).

Operators read the rows through `GET /v1/audit?by=resolution` on the admin
plane.

## 10. The LLM call is not made inline

The disambiguator's model call does **not** happen inside the write
transaction, and it does not happen on the shard's reactor. The resolver takes
a `Disambiguation` mode:

- `Off` — take the cosine-only path; no verdict is sought.
- `Collect` — record the candidate step 8 flagged, in either direction, for the
  worker to resolve off-reactor, then take the cosine-only path for this pass.
- `Replay(PrecomputedVerdicts)` — consult verdicts the worker already obtained.

So a pass that needs a verdict runs twice: once to collect the candidates, and
once to apply the verdicts the worker fetched in between, awaited in its plan
step before any write transaction opens. The provider call is bounded at 30
seconds, which therefore bounds one memory's extraction latency rather than
freezing the shard; a hung provider degrades to the create-and-propose
fallback.

## 11. Open questions

- An operator surface for the merge-review queue beyond the audit read.
- Cross-shard resolution: a mention resolves against its own shard's entity
  registry only.
