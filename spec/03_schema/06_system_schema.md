# 03.06 System Schema

The built-in `brain:` namespace types are loaded by parsing a static schema
string at `MetadataDb::open`. The parser, the validator and the persistence
path are therefore the load-bearing route for **every** type registered with
Brain, built-ins included, so a user `SCHEMA_UPLOAD` shares its code paths with
the bootstrap.

Cross-references:
- [`./04_namespaces.md`](./04_namespaces.md) §6 — reserved `brain:` namespace.
- [`./05_versioning.md`](./05_versioning.md) §4 — built-in version stamping.
- [`./03_validator.md`](./03_validator.md) §1 — `validate_system_schema` vs the
  user-facing `validate`.

## 1. Source

The system schema lives at:

```text
crates/brain-metadata/src/system_schema/schema.brain
```

It is `include_str!()`-embedded into the binary, so there is no runtime file
I/O. Single source of truth; the parser and validator operate on it like any
user schema, except that it clears `validate_system_schema()` rather than
`validate()` — the one rule that differs is that `namespace brain` is allowed.

## 2. What the seed declares

Source order pins the ids, because each intern path allocates monotonically.
On a fresh database:

| Declaration | Ids, in source order |
|---|---|
| Entity types | `Person` 1, `Organization` 2, `Project` 3, `Event` 4, `Place` 5, `Concept` 6 |
| Predicates | `brain:behavior_tone` 1, `brain:behavior_style` 2, `brain:behavior_avoids` 3, `brain:behavior_prefers` 4, `brain:behavior_constraint` 5 |
| Relation types | `brain:related_to` 1, `brain:reports_to` 2, `brain:co_authored` 3, `brain:family_of` 4 |
| Extractors | `brain:entity_mentions` 1, `brain:classifier` 2, `brain:llm_predicate` 3 |

User entity types are allocated from id 7 upward.

### 2.1 Six entity types, and why the classifier tracks them

The six built-in nouns are the classifier's label set, supplied per
inference call rather than baked into the model, so the classifier follows the
active schema's vocabulary with no per-schema retraining. The qname is **not**
passed through unchanged: the namespace is stripped and camel case split before
the model sees it (`Person`, `Clone Env`), and the model's output is mapped back
to qnames. Each type carries
optional attributes — `Person` has `email` (unique), `role`, `team`,
`timezone`; `Organization` has `domain` and `industry`; and so on. Optional
attributes are advisory hints extractors or user code may populate; the
substrate never requires one.

### 2.2 Five predicates, and the open vocabulary

The seed declares **only** the five `behavior_*` predicates, and that is a
contract, not an omission. Predicates are an **open vocabulary**: every other
predicate — `works_at`, `lives_in`, `knows` — is coined at write time by
`predicate_intern_or_get`, and a statement's semantics and supersession come
from its **kind**, never from a pre-seeded predicate list. Seeding a fixed
domain vocabulary would be unbounded, and the kinds model is what replaced it.

The five that are seeded exist because `MATERIALIZE_PROCEDURAL` resolves them
**by qname**, not by id or id range: the handler looks up
`brain:behavior_tone`, `brain:behavior_style`, `brain:behavior_prefers`,
`brain:behavior_avoids` and `brain:behavior_constraint` in the registry, skips
any that is absent, and renders the matches into three sections — tone and
style, preferences, constraints. All five are `kind: Preference` with
`stateful: true`, so a fresh observation supersedes the prior one for the same
`(subject, predicate)` pair, and each object is free text because procedural
memory is consumed by a model rather than by the typed-graph retriever.

A predicate's `stateful` flag is explicit here for a reason: left unset, the
kind-derived default is stateful only for `Attribute` and `Directive`. `Fact`,
`Preference`, `Event` and `Relation` accumulate, so a single-valued preference
must say `stateful: true` to supersede.

### 2.3 Four relation types

`brain:related_to` (many-to-many, symmetric), `brain:reports_to`
(many-to-one — a second create on the same `from` auto-supersedes),
`brain:co_authored` (many-to-many, symmetric, canonicalised from/to byte-wise)
and `brain:family_of` (`from: Person`, `to: Person`, many-to-many, symmetric;
the specific kinship role rides the statement detail, not the relation type).
The first three take `from: Any` / `to: Any`.

### 2.4 Three extractors

`brain:entity_mentions` is a `pattern` tier carrying one regex — an initials
form that requires a literal `X.` before the name. `brain:classifier` is a
`classifier` tier using the extraction model with `feature_extraction: builtin`,
a 0.5 acceptance floor and `trigger: on encode`. `brain:llm_predicate` is an
`llm` tier with a structured-output JSON schema and a 0.7 confidence threshold,
whose prompt is templated with the declared entity types, the candidate
predicates and the declared kinds, so it too follows the live schema.

All three declare `target: entity_or_statement`, because each tier emits across
the full entity-type label space plus statements; the runtime kind-routing in
`brain-extractors` fans out per emitted item. They register through the
system-schema bootstrap's `schema_apply` → `extractor_intern` path, and
`brain-server`'s shard spawn materialises them into the runtime
`ExtractorRegistry` so they fire on every ENCODE.

## 3. Bootstrap path

At `MetadataDb::open`:

```text
1. Materialize every metadata table.
2. parse_schema(include_str!("schema.brain")) -> AST.
3. validate_system_schema(&ast) -> ValidatedSchema.
4. Seed the reserved `brain` namespace at NamespaceId::SYSTEM (0).
5. schema_active(rtxn, base("brain")):
     - None    -> schema_upload(wtxn, &validated, SPACE_BASE, now)
     - Some(v) -> reconcile_system_schema(wtxn, &validated, v, now)
6. Commit.
```

Parse and validate failures **panic**. The source is `include_str!()` content,
so a failure is a build bug, not a runtime condition.

The two branches are both idempotent for inputs matching the stored state. On a
fresh database the seed writes the version row for `("brain", base, 1)`, the
active-version pointer, and the entity-type / predicate / relation-type /
extractor definition rows. On every later open the embedded schema's **whole**
vocabulary is re-applied against the stored `brain:` namespace, so a binary
upgrade that adds a built-in back-fills the missing rows: same-content rows
no-op, missing rows land, and a genuinely diverged row surfaces as a hard error
rather than silently overwriting an operator-visible conflict.

Back-filling the whole vocabulary is load-bearing, not a convenience. The
classifier reads the `brain:` entity types as its label set, so a database
seeded before a type landed would otherwise produce no labels at all and the
extraction pipeline would yield no entities.

## 4. Version stability

The system schema ships at version 1 for the `brain:` namespace. Adding a type
is forwards-compatible — write paths ignore ids they do not know. Removing or
renaming one is not: existing rows in deployed databases hold the interned id.

The ids above are stable across reopens because each intern path allocates
`max(existing) + 1`, and they are pinned by tests that assert the exact
`(id, name)` pairs for entity types, predicates, relation types and extractors.
A further test asserts that `brain:works_at` is **not** seeded, which is the
open-vocabulary contract stated as an assertion.

`SchemaVersionRow.validator_version` records the validator shape a stored
source was accepted under, so a later binary can tell when its validator's
understanding has moved. `VALIDATOR_VERSION` is 1.

## 5. Reading the system schema

The system schema is queryable through the same `SCHEMA_GET` opcode the user
types use: `namespace = "brain"` is readable by every caller and is the one
namespace a caller may read besides its own. It is read-only at upload —
`validate()` refuses a user document declaring `namespace brain`.
