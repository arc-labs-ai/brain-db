# 12.06 VSA Algebra

Vector-Symbolic Architecture primitives for binding typed predicates and entities into high-dimensional vectors that compose under simple arithmetic operations.

The module hosts **two** things, in two different vector spaces, and they are easy to confuse:

- The **HRR algebra** — `bind` / `bundle` / `unbind` and the `Codebook`, at 512 dimensions. Its executor consumer is REASON's analogical-fit nudge (§6).
- The **semantic centroid** helper — L2-normalised bundling at **384** dimensions, the embedding space, so a centroid can be compared against memory vectors with no intermediate projection (§7). Both PLAN and REASON use it.

So PLAN does touch this module, but only through the 384-dim helper. PLAN has no HRR-algebra tie-in and none is proposed.

## 1. What VSA is

VSA encodes structured information — roles, fillers, tuples — into fixed-dimension vectors using algebraic operations that approximately invert. The classical primitives are **bind** (combine role + filler into a single composite vector), **bundle** (combine multiple bound vectors into a set), and **unbind** (recover the filler given the role).

The Brain implementation uses **HRR** — Holographic Reduced Representation — where bind is circular convolution (FFT-multiplied vectors) and unbind is circular correlation.

## 2. Parameters

| Parameter | Value | Why |
|---|---|---|
| `VSA_DIM` | 512 | The smallest dimension at which retrieval is reliable for a vocabulary in the few hundreds; low enough that the FFT path stays in microseconds on CPU |
| Codebook | Deterministic **for a given seed** | The same name maps to the same vector for every codebook built with the same seed, so a composition reproduces across shards and across runs |
| Codebook vectors | Unitary | Drawn as uniform random phases with unit magnitude in the frequency domain, Hermitian-symmetric so the inverse FFT is real, then L2-normalized |

Unitary vectors are the canonical HRR primitive because they make
`unbind(bind(a, b), a)` an **exact** recovery rather than an approximate one,
which is what makes retrieval reliable at a modest dimension.

Not every derived vector is unit-norm: `bundle` L2-normalizes its output, but
`bind` is only *approximately* unit-norm when its inputs are. `VsaVec` is a
plain `Vec<f32>`, and 512 is the only length the operators accept — a mismatch
is `VsaError::DimensionMismatch`, not a resize.

## 3. Operators

```rust
pub type VsaVec = Vec<f32>;                 // always VSA_DIM long

pub fn bind(a: &VsaVec, b: &VsaVec)    -> Result<VsaVec, VsaError>;  // circular convolution, FFT
pub fn unbind(c: &VsaVec, a: &VsaVec)  -> Result<VsaVec, VsaError>;  // circular correlation
pub fn bundle(vs: &[&VsaVec])          -> Result<VsaVec, VsaError>;  // sum, then L2 normalize
pub fn normalize(v: &mut VsaVec)       -> Result<(), VsaError>;      // in place
pub fn cosine(a: &[f32], b: &[f32])    -> f32;                       // true cosine
pub fn random_vec(seed: u64)           -> VsaVec;                    // a unitary vector
```

Every operator but `cosine` and `random_vec` is fallible. `bind` and `unbind`
return `DimensionMismatch` on a wrong length, `bundle` returns `EmptyBundle` on
no operands, and `normalize` returns `DegenerateNorm` when the input norm is
below `1e-12` — which guards the one case that can actually produce it, a
`bundle` whose operands cancel.

- **bind** combines a role vector with a filler vector. The composite is roughly orthogonal to both, but unbinding with the role approximately recovers the filler.
- **bundle** combines a set of bound vectors into a single composite by summing then normalizing. The result is closer to each constituent than to a random vector — superposition as approximate set membership.
- **unbind** is the inverse of bind: `unbind(bind(r, f), r) ≈ f`, with noise that grows with the number of bundle members.
- **normalize** keeps the algebra numerically stable; chained operations without normalization drift in magnitude.
- **cosine** is the similarity measure, and it is a true cosine — it divides by
  both norms rather than assuming unit length, returning `0.0` when either norm
  is degenerate. Recovering a filler from a bundled triple lands around 0.5 and
  above, which is the noise floor a cleanup has to beat; a single bound pair
  recovers above 0.99.

## 4. Codebook

A codebook maps **names** to vectors, roles and fillers kept apart so the same
string can be both without colliding:

```rust
pub struct Codebook {           // private fields
    roles: HashMap<String, VsaVec>,
    fillers: HashMap<String, VsaVec>,
}

impl Codebook {
    pub fn new(seed: u64) -> Self;                            // empty
    pub fn get_or_create_role(&mut self, name: &str) -> &VsaVec;
    pub fn get_or_create_filler(&mut self, name: &str) -> &VsaVec;
    pub fn with_fillers<I, S>(self, names: I) -> Self;        // reserve a vocabulary
    pub fn fillers(&self) -> &HashMap<String, VsaVec>;
    pub fn cleanup(&self, noisy: &VsaVec) -> Option<(String, f32)>;
    pub fn cleanup_among<'a, I>(&self, noisy: &VsaVec, candidates: I) -> Option<(String, f32)>;
    pub fn validate(&self) -> Result<(), VsaError>;
}
```

Three properties, stated exactly:

- **Deterministic for a given seed.** `new(seed)` plus the same sequence of
  names yields byte-identical vectors. Determinism is relative to the seed the
  caller chose, not to a global constant.
- **Empty at construction, populated lazily.** `new` reserves nothing. There is
  **no module-init pass** that pre-allocates a slot for every `EdgeKind`,
  `StatementKind` or `behavior_*` predicate — a name gets a vector the first
  time it is asked for, derived from the codebook's seed and the name.
- **Three role names.** `ROLE_SUBJECT`, `ROLE_PREDICATE`, `ROLE_OBJECT`, kept as
  constants so producers and consumers of a triple cannot drift on a typo. Any
  other role string is accepted and gets a vector, but nothing in the engine
  uses one.

`cleanup` is the one read that matters: it argmaxes cosine over the codebook's
**filler** vocabulary and returns the best `(name, cosine)`, or `None` when no
fillers have been registered. `cleanup_among` narrows that to a named subset.

## 5. The analogy_query API

The first user-facing surface for the algebra module is `analogy_query`:

```rust
pub fn analogy_query(
    codebook: &mut Codebook,
    triple_a: &VsaVec,       // reserved: unused today, locks the v1.1 signature
    triple_c: &VsaVec,
    role_to_extract: &str,
) -> Result<Option<(String, f32)>, VsaError>;
```

Solves "A is to B as C is to ?" — but not against an arbitrary caller-supplied
corpus. Mechanically (`crates/brain-planner/src/vsa/analogy.rs`):

1. `triple_c` is an HRR vector already composed via `encode_triple`: bind
   each role/filler pair, then bundle — `bundle(role⊛subject,
   role⊛predicate, role⊛object)`.
2. Unbind `triple_c` with the role named by `role_to_extract` (e.g.
   `ROLE_OBJECT`) to recover a noisy filler vector.
3. Argmax-cosine that noisy vector against the shared `Codebook`'s own
   registered filler vocabulary (`Codebook::cleanup`) — not a
   caller-supplied corpus — returning the single best-matching filler name
   and its cosine score, or `None` if the codebook has no fillers yet.

`triple_a` is accepted but unused in the implementation today (bound as
`_triple_a`) — the parameter locks the public signature for richer analogy
forms ("A : B :: C : ?" using both triples) in a future version; the answer
is currently determined purely by `triple_c` and `role_to_extract`. Filler
names are plain display strings (an entity's canonical name, or a rendered
statement value) resolved by the caller, not `EntityId`s — the algebra
module itself has no entity-table dependency.

This is the structural similarity primitive REASON's analogical-inference
nudge is built on (§6). The initial release also exposes it directly for
tools and experimentation.

## 6. Executor consumers: the HRR algebra is REASON's

The algebra module is standalone: the codebook discipline is fixed before user predicate ids proliferate, and downstream consumers (tools, custom planners) build on a stable surface.

REASON consumes the algebra through `crates/brain-planner/src/executor/analogical.rs`, wired into `execute_reason` in `crates/brain-planner/src/executor/reason.rs:309-313`.

**The nudge is bounded and never a filter.** `analogy_query` returns a cosine in
`[-1, 1]`; the executor clamps it to `[0, 1]` and remaps it linearly onto
`[ANALOGICAL_FIT_MIN, ANALOGICAL_FIT_MAX]` = `[0.8, 1.2]`. The worst case — a
cosine of 0, or no resolvable triple at all — is a neutral-to-mild damp, and
the best case a mild boost. ±20 % is far below anything that could flip a
`confidence_threshold` cut on its own, and **item inclusion is decided strictly
before the factor is computed**: the nudge is applied only to items that
already survived `filter_and_trim`.

The codebook is built fresh per `execute_reason` call, from a fixed seed
(`ANALOGICAL_CODEBOOK_SEED`), and dropped at the end of the call — never a
shared mutable singleton, which is what keeps the executor's lock-free-read
discipline intact.

An evidence item's triple is recovered by the reverse lookup from memory to the
statements it is evidence for (`STATEMENTS_BY_EVIDENCE_TABLE`) — the same lookup
RECALL's graph enrichment uses — and rendered to display strings. An item with
no resolvable statement gets the neutral factor.

Two integration points:

1. **Cost model.** REASON's cost estimator (`cost::cost_reason`, `crates/brain-planner/src/cost.rs`) is a standalone heuristic with no RRF dependency; RRF only fuses RECALL's semantic/lexical/graph lanes, and REASON does not use RRF. `cost_reason` carries a small additive term for the bind/unbind + cosine-rank work — `max_inferences * (bind_unbind_ms + cosine_rank_ms)`, using the ~10 µs bind/unbind and ~5 ms cosine-rank figures from §8.
2. **Wire-level exposure.** There is no new opcode and no new request field. The nudge is an automatic internal scoring signal inside `execute_reason` — REASON re-ranks its already-graph-qualified evidence by structural fit and reports the term in `ReasonTraceScoreBreakdown.analogical_fit` (trace mode only). The `InferenceKind::AnalogicalInference` wire value is emitted when the nudge materially reshapes a step's result — "materially" is `ANALOGICAL_TAG_THRESHOLD = 0.01` (`crates/brain-planner/src/executor/reason.rs:54`), so a factor within 1 % of neutral is not worth telling the caller about. See [01. Architecture](../01_architecture/03_primitives.md) §4.2 for the primitive-level description.

PLAN has no **HRR-algebra** tie-in. Nothing binds, bundles or unbinds in 512-dim HRR space on PLAN's search path, and a PLAN integration would need its own cost-model and wire-exposure analysis. What PLAN does use from this module is the 384-dim centroid helper (§7), which is a different thing.

The algebra is also directly callable from in-process consumers and from tests.

## 7. The semantic-centroid helper (384-dim)

`semantic_centroid` and `cosine_to_centroid` live in the same module and share
the bundling algebra — sum, then L2-normalise — but operate on **384-dim BGE
embeddings**, not on 512-dim HRR vectors. The whole point of the separate
helper is that its output is directly comparable against stored memory vectors
with no projection step.

Two live consumers, both in the executor:

- **PLAN** (`executor/path.rs:855`, `:983`) — a goal-direction heuristic for
  BFS expansion: bundle the goal's memory vectors into a centroid, then score
  each candidate by its cosine to it.
- **REASON** (`executor/reason.rs:1102`, `:1149`) — a topic-alignment damper on
  evidence scoring, computed the same way.

An empty input is `VsaError::EmptyBundle`, and a zero-magnitude sum is
`DegenerateNorm`, exactly as for HRR `bundle`.

This helper carries no codebook, no roles and no fillers. It cannot recover a
component from a composite — bundling 384-dim embeddings is a consensus
direction, not a retrievable structure. Treating it as the HRR algebra, or the
HRR algebra as it, is the mistake this section exists to prevent.

## 8. Performance

These are **order-of-magnitude estimates**, not measurements — the figures the
cost model's coefficients were chosen from, which is also how `cost.rs:50-56`
describes them:

| Operation | Estimate |
|---|---|
| One bind or unbind at D=512 | ~10 µs (`ANALOGICAL_BIND_UNBIND_MS = 0.01`) |
| One `Codebook::cleanup` argmax over the call's fillers | ~5 ms (`ANALOGICAL_COSINE_RANK_MS = 5.0`) |

REASON's nudge pays one of each per surviving evidence item, bounded by
`max_inferences`, which is exactly the additive term `cost_reason` carries.

Criterion benches exist for the primitives — `vsa/bind D=512`,
`vsa/unbind D=512`, `vsa/bundle k=3 D=512` and `vsa/cleanup 1k fillers` in
`crates/brain-planner/benches/vsa_ops.rs` — and they measure; they assert no
ceiling. Nobody has reconciled their output against the constants above.

## 9. Tests

Unit tests live beside each module — `vsa/ops.rs`, `vsa/codebook.rs` and
`vsa/analogy.rs` each carry their own `mod tests`; `vsa/mod.rs` carries none.
The executor wiring is covered by
`crates/brain-planner/tests/vsa_executors.rs`.

What they actually assert, in `ops.rs`:

- `random_vec` is unit-norm to within `1e-5`, reproduces for a seed, and
  diverges across seeds.
- `bind` is commutative to within `1e-4` and associative to a cosine above
  0.999.
- A single bound pair unbinds to a cosine above **0.99**.
- A bundled triple unbinds to a cosine above **0.5**.
- Every operand of a bundle is recovered through `cleanup` at a cosine above
  0.3.
- `bind` rejects a dimension mismatch; `bundle` rejects an empty input.

And in `analogy.rs`: **one** smoke test — two triples sharing the predicate
`works_at`, recovering `"Stripe"` from the second by unbinding `object`, with
the cosine asserted above 0.4. There is no 50-pair golden analogy set.
