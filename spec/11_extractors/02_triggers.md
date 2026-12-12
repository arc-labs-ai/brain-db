# 11.02 Triggers

When an extractor runs. Mirrors `TriggerExpr` from
[`../03_schema/02_ast.md`](../03_schema/02_ast.md) §5 +
the §00 narrative on triggering.

> **Triggers gate the LLM tier only.** `Extractor::encode_trigger_decision` has
> a default implementation that returns `Run`, and `LlmExtractor` is the only
> type that overrides it (`crates/brain-extractors/src/llm/extractor.rs:1509`).
> A pattern or classifier extractor therefore runs on every memory the worker
> dispatches it over, whatever its declaration says, and neither struct even
> carries a trigger field.

## 1. The trigger types

```rust
pub enum TriggerExpr {
    OnEncode,
    OnEncodeWhere(ConditionExpr),
    OnDemand,
    OnSchemaChange,
    Periodic { cron: String },
}
```

| Variant | Decision on the encode path | Audit row |
|---|---|---|
| `OnEncode` | `Run` | the tier's own, once it has run |
| `OnEncodeWhere(c)` | `Run` when `c` holds, else `SkipFilter` | `SKIPPED_FILTER`, reason "encode trigger where-clause did not match" |
| `OnDemand` | `NotOnEncode` | **none** |
| `OnSchemaChange` | `NotOnEncode` | **none** |
| `Periodic { cron }` | `NotOnEncode` | **none** |

Brain implements `OnEncode` and `OnEncodeWhere`. The other three parse and
persist (see
[`../03_schema/05_versioning.md`](../03_schema/05_versioning.md)) and are inert
on the encode path: the worker leaves the extractor's slot untouched and writes
**no** audit row at all. There is no "trigger not implemented" skip row — a
non-encode trigger is silent, not recorded, so a schema author who wrote one
sees nothing rather than a diagnostic.

## 2. `ConditionExpr` evaluation

The condition AST (see [`../03_schema/02_ast.md`](../03_schema/02_ast.md)):

```rust
pub enum ConditionExpr {
    Atom { field: Vec<String>, op: ConditionOp, value: ConditionValue },
    Matches { field: Vec<String>, regex: String },
    And(Box<ConditionExpr>, Box<ConditionExpr>),
    Or(Box<ConditionExpr>, Box<ConditionExpr>),
}
```

Evaluator surface area — **exactly two field paths**, each accepted in a
fully-qualified and a bare spelling
(`crates/brain-extractors/src/framework/trigger.rs:73-146`):

| Field path | Meaning | Ops that work |
|---|---|---|
| `memory.text` / `text` | The memory's text body. | `matches`, `=`, `!=`, `in` |
| `memory.kind` / `kind` | `episodic` / `semantic` / `consolidated`. | `=`, `!=`, `in` |

Anything else — `memory.salience`, `memory.space_id`, `entity.type`, a typo —
is **unsupported and evaluates to non-match**. The evaluator logs at `trace`
and returns `false`, so a condition naming a field the evaluator does not know
silently never fires. There is no error, no audit row distinguishing it from a
real filter miss, and no validation at schema-apply time that would catch it.

The operator set is narrower than the AST's. `ConditionOp` carries `Eq`, `Neq`,
`Lt`, `Lte`, `Gt`, `Gte` and `In`, but only **`Eq`, `Neq` and `In`** are
evaluated; the four ordered operators log at `trace` and return non-match,
because neither live field is ordered. String comparison is ASCII
case-insensitive, and `In` takes a list.

A `matches` regex is compiled **on demand, per evaluation** — there is no
compiled-trigger cache — and a regex that fails to compile degrades to
non-match rather than running the extractor over every memory. The pattern
tier's 1 MiB size cap does **not** apply here: trigger regexes go through
`regex::Regex::new` with no limits set.

## 3. There is no compilation step

There is no `compile_trigger` function and no `CompiledTrigger` type. A trigger
is evaluated straight off the AST on every dispatch, and its `Matches` regex is
compiled inside that evaluation (§2).

So a malformed where-clause regex does not abort the schema upload: it is
accepted, and then silently matches nothing at every dispatch.

## 4. Filter-fail ≠ extraction-fail

When `OnEncodeWhere(c)` evaluates `c` to `false`, the worker records a
`SKIPPED_FILTER` outcome for that memory with the reason "encode trigger
where-clause did not match" and moves on. This is **not an error** — it is the
success path for "the extractor correctly chose not to run".

The skip is recorded only if no other effective extractor already ran for that
memory: a `RAN` outcome is never clobbered with a `SKIPPED` one.

There is no setting that silences these rows. `audit.skip_filter` is not a
config key — the config structs use `deny_unknown_fields`, so writing one is a
boot failure.

## 5. Multiple triggers

An extractor declares one `trigger:` field. Compound conditions
go in the `where` clause:

```text
trigger: on encode where (memory.kind = episodic) and
                         (memory.text matches /.*meeting.*/)
```

Internal evaluation is left-to-right, short-circuiting on `and` /
`or`.

## 6. `depends_on` is inert

The grammar accepts `depends_on: [a, b]` on an extractor declaration
(`crates/brain-protocol/src/schema/grammar.pest:235`), the parser reads it and
the renderer prints it back. **Nothing else reads it.**

No worker consults it, so an extractor is never held back until a dependency
has run, and dispatch order across a namespace's extractors is the registry's
order — not a dependency order. There is also no cycle check: a circular
`depends_on` is accepted, because nothing would ever traverse it.

Tier order *is* fixed — pattern, then classifier, then LLM, per memory — but
that comes from the worker's own sequencing, not from any declaration.

## 7. Tests

Unit tests in `framework/trigger.rs` cover:

- `OnEncode` decides `Run` for every memory.
- `OnEncodeWhere(memory.kind = episodic)` decides `SkipFilter` on a
  non-episodic memory.
- `Matches` on `memory.text`.
- `And` / `Or` short-circuit semantics.
- `OnDemand` / `OnSchemaChange` / `Periodic` decide `NotOnEncode`.
- An unsupported field, and an ordered operator, each degrade to non-match
  rather than panicking.
