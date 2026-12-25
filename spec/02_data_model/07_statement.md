# 02.07 Statement

A **Statement** is a typed claim about an entity, carrying its own kind, provenance, confidence, evidence list, and validity period. This file collects the statement record shape together with the supersession, contradiction, confidence-aggregation, and evidence-handling mechanics that drive its full lifecycle.

## Statement kinds

### Six built-ins, and an open set

A statement's **kind** is the *shape* of a claim, not its topic. The topic is the predicate — an open, unbounded vocabulary coined at write time — and storage and read-shape semantics derive from the kind, never from the predicate.

There are **six built-in kinds**, carried as a single byte in redb composite keys and WAL frame bodies (`crates/brain-core/src/nodes/kinds.rs:26-49`):

| Kind | Byte | What it captures |
|---|---|---|
| **Fact** | 0 | Generic subject–predicate–object with no special cardinality or temporal semantics. The universal fallback: anything the classifier cannot place lands here, so ingestion never fails for lack of a kind. |
| **Preference** | 1 | An entity ±wants a thing. Carries polarity. |
| **Event** | 2 | An entity did something at a time. |
| **Attribute** | 3 | An entity has a property with a value — "where do they live *now*". |
| **Relation** | 4 | An entity is linked to another entity. |
| **Directive** | 5 | How the space should behave for or about a subject. |

**The set is open.** Bytes `6..=255` are `StatementKind::Custom` ids resolved against the per-shard kind registry, so a workspace may declare up to **250 kinds of its own**, each supplying its own behaviour through the schema. `FIRST_CUSTOM_BYTE` is 6.

Do not confuse this with `MemoryKind`, which **is** a closed set of three — Episodic, Semantic, Consolidated.

### Behaviour comes from three axes, not from the kind name

Every built-in kind resolves to a `KindBehavior` of three fields (`crates/brain-core/src/nodes/kinds.rs:90-103,186-214`). A user-declared kind supplies the same three in its schema declaration.

- **Cardinality** — `Single` (at most one current value per `(subject, predicate)`; a new assertion supersedes the prior one) or `Set` (values accumulate; a read returns the whole current set).
- **Temporal model** — `State` (a standing condition with bi-temporal validity, supersedable), `Event` (a point-in-time happening; `event_at` is required and the row is append-only), or `Atemporal` (no temporal dimension).
- **Polarity** — whether the kind carries a ± sign. Only Preference does.

| Kind | Cardinality | Temporal | Polarity | Supersedes by kind |
|---|---|---|---|---|
| Fact | Set | Atemporal | no | no |
| Preference | Set | State | **yes** | no |
| Event | Set | Event | no | no — never |
| Attribute | **Single** | State | no | **yes** |
| Relation | Set | State | no | no |
| Directive | **Single** | State | no | **yes** |

### What actually triggers supersession

A write supersedes the prior current row when **either** the kind is single-valued **or** the predicate is declared `stateful: true` in the schema — and the kind is not Event (`crates/brain-metadata/src/statement/crud.rs:131-144`):

```text
(kind_supersedes || predicate.is_stateful) && kind != Event
```

Two consequences a caller must know:

- **`stateful` is an override on any non-Event kind.** A stateful user predicate lets a new qualifying Fact or Preference replace the prior current value.
- **Event is never superseded.** Each event is its own row by design. A correction adds a row; it does not displace one.

What falls through the supersession branch — Fact, Preference, Event and the other cumulative kinds — is deduplicated instead: a byte-identical active `(subject, predicate, object, event_at)` returns the existing id rather than writing a second row, so a re-run of the extractor pipeline cannot double a row it already committed. Distinct objects and distinct event times never match, so legitimate accumulation is kept.

### Supersession of stated property values

Extraction never declares an open predicate single-valued from its verb. An
assertion that states the value its subject holds for a property carries a
`property` (name and `one` / `many`) from the compose model's structured
output, and its statement files under the space's predicate for that property
([system schema §4](../03_schema/06_system_schema.md#4-fallback-and-projections)).
A value stated of a description the memory gives no name evidence for, whose
own quote holds exactly one named referent besides it ("the tenant in Unit 2",
"our contract with Dataloop"), is held by that referent: grounding makes it
the subject and leads the property name with the description's words
(`Unit 2 · tenant notice period`), so two instances of one description never
share a cell. A quote holding no named referent, or several, keeps the
description as the subject.

Before compose, a memory is offered the current `one` cells of the entities
it names: by an exact name or alias run of its words, or by a word that is a
whole word of exactly one entity name of the space ("P-7" offers `Pump P-7`),
found through the entity name trigram index and confirmed against that
entity's name. The compose model cites an offered cell to restate a value in
it; an offered cell it does not cite has no effect.

The offer is read again when the memory commits. Members of one derivation
batch compose concurrently and commit in order, so a member composed beside
the memory whose fact it updates may not have been offered that fact's cell.
A member that states a `one` property commits only after every earlier member
that states one has committed, and its offer is then read against that state.
When it now holds a cell the member was not offered and does not itself state
a value of (the same property for a holder of the same name, compared after
lowercasing), the member is composed once more with the current cells offered,
starting as soon as it is found stale and running while the rest of its batch
commits, and that composition commits at the end of the batch without another
check. A second composition that decodes fewer facts than the first, or none,
never replaces it: the first commits. An attempt therefore composes at most
twice; nothing is recorded for it, so the bound holds across a restart and the
member's retry state is untouched. Whether a fact states the same property as
a cell is still the compose model's citation, never a name or vector
comparison.

A `one` property is stateful and volatile, so in its cell:

- a value with a later `valid_from` supersedes the current value: the old row
  becomes `Superseded`, its `superseded_by` names the new row, its `valid_to`
  is the new row's `valid_from`, and the new row continues its chain
  (`supersedes`, `chain_root`, `version`);
- a value whose `valid_from` is earlier than the current value's is written
  already superseded by it;
- a different value at the same `valid_from`, or against a value with no
  `valid_from`, contests the cell and is recorded as an open contradiction;
- the same value is a re-assertion and folds into the row on record;
- a value whose `valid_from` is in the future is a plan. A plan with a
  `valid_from` later than a claim it meets takes the cell over at its own
  start: both stay `Current`, and the earlier claim's `valid_to` is set to the
  plan's start ("starting Monday the standup moves to 10:00" leaves 9:30 in
  force until Monday and 10:00 from Monday, never both). The plan's memory
  `SUPERSEDES` the earlier claim's memory from the moment it is written
  ([edges](05_edges.md)); the earlier row's `superseded_by` stays empty, since
  it is still the reportable value until the start. A value stated
  before a plan's start, after the plan, holds until that start. `valid_to`
  only ever moves earlier. An entity merge that brings a plan and an earlier
  claim into one cell hands it over the same way, and unmerge restores the
  earlier claim's end while it is still the one the merge set. A plan and a
  claim with the same `valid_from`, or a plan against a claim with none,
  coexist;
- one value named by an actual claim and by a commitment (modality
  `intended`, `scheduled`, `required` or `permitted`) is two accounts that
  coexist whatever their polarities, so "I'm trying to integrate X" beside
  "I never integrated X" opens no contest, and "I integrated X" neither folds
  into nor displaces the intent. Different values meet as any two values do,
  so a scheduled value takes the cell over at its start;
- a denied value (polarity `negative`: a value the memory rules out, corrects
  or replaces) contests only an affirmation of the same value, or of a value
  the refinement hierarchy places under it. Beside an affirmed different value,
  or another denial, it coexists, so "X, not A" and "B instead of A" leave the
  affirmed value current and record A as denied without opening a contest.

A `many` property accumulates. Every supersession is logged in the history of
the memories evidencing the displaced row as `FactSuperseded`, naming the
memory that displaced it; a row written already superseded logs the same in
its own memory, naming a memory evidencing the row that holds the cell.
Recall weighs each memory by the share of its claims withdrawn by an
operation, so a memory whose stated value was replaced ranks below an equally
matched memory whose claims all hold.

### Why kinds at all

The kinds are not six storage schemas. They are behavioural contracts on top of one storage schema.

#### Mutation contracts differ

When new evidence arrives, what happens to existing data depends on cardinality and the `stateful` flag:

- **Set kind, non-stateful predicate**: both rows stored. A contradiction is surfaced rather than resolved — see §"Contradiction handling".
- **Single kind, or a stateful predicate**: the new row supersedes. The old row's `superseded_by` points to the new one, queries for the current value return only the new one, and history queries return the chain.
- **Event**: stored as a second, independent row.

#### Query intent differs

Users ask different questions of different shapes:

| Query pattern | Kind |
|---|---|
| "Who is X?" / "What is the role of X?" | Fact |
| "What does X prefer?" / "How does X like things done?" | Preference |
| "What did X do?" / "What happened on date D?" / "Show me the timeline." | Event |
| "Where does X live now?" / "What is X's email?" | Attribute |
| "Who does X report to?" | Relation |
| "How should the agent behave for X?" | Directive |

If the user asks "what does Priya prefer," they almost certainly don't want a Fact about Priya's job title even if it has higher confidence. The kind filter resolves this without elaborate query syntax.

#### Storage is unified

Internally, every kind is a row in a single `statements` table:

```rust
struct StatementRow {
    id: StatementId,
    kind: StatementKind,      // Fact | Preference | Event | Attribute
                              // | Relation | Directive | Custom(u8)
    subject: EntityId,
    predicate: PredicateId,
    object: StatementObject,
    modality: ClaimModality,  // Actual | Intended | Scheduled | Required
                              // | Permitted: what holds, or a commitment;
                              // only an asserted fact files a claim
    confidence: f32,
    evidence: Vec<MemoryId>,
    extractor_id: ExtractorId,
    extracted_at: u64,

    // Time fields (kind-dependent meaning)
    valid_from: Option<u64>,      // State kinds: when this becomes true
    valid_to: Option<u64>,        // State kinds: when it stops being true
    event_at: Option<u64>,        // Event: when it occurred, and required

    // Versioning — populated on any row that supersedes or is superseded
    version: u32,
    superseded_by: Option<StatementId>,
}
```

`kind` is the first column of compound indexes: queries that filter by kind don't pay for scanning other kinds' rows. Cross-kind queries still work; per-kind queries are fast. Keeping the kind column a single byte is what leaves room for the 250 user-declared kinds.

### Why kinds rather than one type with a "mutability" flag

The flag exists — `stateful` on a predicate — and it is exactly the escape hatch for the cases a kind gets wrong. What the kind adds on top of it:

1. **Users mentally categorize.** "Fact vs preference vs event vs attribute" maps to how people think about knowledge. A single type with flags gives a schema author nothing to attach meaning to.

2. **Extractor output shapes differ.** A pattern extractor producing Events ("met with X on T") has a different output shape from one producing Preferences ("X likes Y"). A typed kind prevents extractor misuse.

3. **Default read behaviour differs.** A single-valued kind reads as one current answer; a Set kind reads as a set; an Event kind reads as a range. Defaults need something to hang off.

4. **Validation differs.** An Event must have an `event_at`. A Set kind has no current-value invariant to enforce. The validator keys off the kind's behaviour triple.

One storage schema, many contracts. The API surface carries the distinction; the implementation shares everything.

### Adding a kind

A workspace that needs a seventh shape **declares one** rather than overloading a built-in: a `Custom` kind supplies its own cardinality, temporal model and polarity through the schema, and the registry resolves its behaviour on every write. The byte space allows 250.

The test for a candidate shape is therefore whether it needs its own behaviour triple, not whether a built-in can be bent to carry it. A few worked examples:

| Candidate | Needs its own kind? |
|---|---|
| **Observation** ("I observed X") | No — an Event with `predicate=observed`. Same behaviour triple. |
| **Goal** ("I want X") | No — a Preference with `predicate=wants`. Same triple, and polarity is what distinguishes it. |
| **Hypothesis** ("X might be true") | No — a Fact with low confidence. Confidence is the axis, not the kind. |
| **Contradiction-marker** ("X and Y disagree") | No — a Fact with `predicate=contradicts`. |
| **Rule** ("If X then Y") | No, and not as a statement at all — rules are programs, not claims about entities. They belong in the extractor or planner layer. |
| A shape needing, say, Single cardinality with Event time | **Yes** — no built-in carries that triple, and `stateful` cannot produce it because Event is never superseded. |

### Special case: contradicting Facts

Two Facts with the same `(subject, predicate)` but different `object` are *contradictions*, not supersessions — Fact is a Set kind, so neither displaces the other, unless the predicate is declared `stateful: true`, in which case the second supersedes the first and no contradiction arises. Both are stored. The planner exposes the conflict:

```rust
struct ContradictionView {
    statements: Vec<Statement>,    // all conflicting statements
    highest_confidence: StatementId,
    recommendation: ConflictResolution,  // by_confidence | by_recency | unresolved
}
```

This is one of the things a memory database *should* surface, not hide. The user (or an upstream agent) decides how to resolve it. Surfacing contradictions is a feature, not a bug.

### Special case: retiring a Preference

You don't delete it. You record a new Preference on the same `(subject, predicate)` with a sentinel object (`null`, `"none"`, or whatever the schema permits). On a `stateful: true` predicate that supersedes the prior row and the chain stays intact; on a non-stateful one the sentinel joins the set, so a reader sees it alongside what it retires. If someone wants to know what Priya used to prefer and stopped preferring, the history is there.

If the user genuinely wants the Preference gone forever (e.g., they encoded it by accident, or for privacy reasons), they invoke `FORGET_STATEMENT` (hard, with the same grace-period semantics as Brain's hard FORGET on memories). This is rare and audited.

## Full statement row

The unified row carries every field needed across every kind. The kind's behaviour triple decides which fields are populated and how mutations behave.

```rust
struct Statement {
    id: StatementId,                 // UUIDv7
    kind: StatementKind,             // one byte: six built-ins, or Custom(u8)

    // Owner scope — stamped from the caller's authenticated (namespace, space)
    namespace_id: NamespaceId,       // owning tenant; 0 = reserved `brain` system namespace
    space_id: SpaceId,               // owning agent

    // Subject + predicate are required for all kinds
    subject: SubjectRef,             // EntityId or Pending(AuditId)
    predicate: PredicateId,          // interned namespaced string

    // Object: tagged union
    object: StatementObject,

    // Provenance and confidence (all kinds)
    confidence: f32,                 // [0, 1]
    evidence: EvidenceRef,           // inline (Vec<MemoryId>) or overflow pointer
    extractor_id: ExtractorId,
    extracted_at: u64,               // unix micros
    schema_version: u32,             // version of schema under which this was extracted

    // Time fields (kind-dependent)
    valid_from: Option<u64>,         // Fact, Preference
    valid_to: Option<u64>,           // Fact, Preference (None = still valid)
    event_at: Option<u64>,           // Event (required for Event kind)
    event_time: Option<StatedTime>,  // Event: its time as the source states it ("T10:05", "XXXX-03-03")

    // Versioning
    version: u32,                    // increments on supersession
    superseded_by: Option<StatementId>,
    supersedes: Option<StatementId>, // back-pointer; for chain traversal

    // Status flags
    tombstoned: bool,                // soft-delete
    tombstoned_at: Option<u64>,
    tombstone_reason: Option<TombstoneReason>,
}

enum StatementObject {
    Entity(EntityId),
    Value(StatementValue),           // typed literal
    Memory(MemoryId),
    Statement(StatementId),          // meta-statement
}

enum StatementValue {
    Text(String),
    Integer(i64),
    Float(f64),
    Bool(bool),
    UnixNanos(u64),
    Blob(Vec<u8>),
    Time(StatedTime),                // a time of day, date, date and time, period or repeating time
}
// A StatedTime is the ISO 8601 / EDTF form the assertion layer resolves times
// to (T09:30, 2026-12-21, XXXX-03-03, 2026-12-21T10:00, T10:05/T10:19), one
// form for two equal times: a clock reads hh:mm, seconds only when not zero.
// A time a claim states as its value is always a Time, never text, so "9:30"
// and "09:30:00" fill one cell with one value and supersede like any other.
// A repeating time is its canonical RFC 5545 recurrence rule, never one of its
// occurrences: "the first Monday of each month" → FREQ=MONTHLY;BYDAY=1MO, and
// "every Monday at 9:30" → FREQ=WEEKLY;BYDAY=MO;BYHOUR=9;BYMINUTE=30 (a floating
// time of day folds into a rule that names no clock of its own).

enum SubjectRef {
    Entity(EntityId),
    Pending(AuditId),                // resolution pending
}

enum EvidenceRef {
    Inline(SmallVec<MemoryId, 8>),   // up to 8 inline
    Overflow(EvidenceOverflowId),    // points to evidence_overflow table
}

enum TombstoneReason {
    SourceMemoryForgotten,
    UserRequest,
    SchemaInvalidation,
    ExtractorRetraction,
}
```

The unified row averages ~256 bytes (fixed fields ~160, object tagged union typically 16–64, inline evidence 0–128). For deployments with very large evidence lists, the `evidence_overflow` table absorbs the size.

**Owner scope (`namespace_id` + `space_id`).** Every statement is owned by exactly one `(namespace, space)` tenant pair, stamped from the caller's authenticated scope at create time (fail-closed by construction). This owner namespace is **distinct** from the qname namespace of the statement's `predicate` — a statement owned by `acme` may use the shared `brain:role` predicate. The reserved `brain` system namespace (id `0`) owns only seeded rows and is never a valid owner of user-written statements. The scope is the leading prefix of every statement secondary index, so a range scan for one tenant can never traverse another's rows.

### Canonical entity-subject facts

A `CanonicalFact` carries a resolved `EntityId` subject, the workspace's
interned `PredicateId`, an entity or typed scalar `StatementObject`, and at
least one distinct `EvidenceSpan`. The predicate's declaration governs object
typing and normalization. Entity IDs and scalar variants retain their tags in
`FactObjectKey`, so an integer, a float and a timestamp with the same numeric
value have distinct identities. Float identity requires a finite value and
canonicalizes signed zero. Memory and statement references remain available
to the explicit cell API where its schema allows them.

An `EvidenceSpan` identifies a source `MemoryId` and a half-open `[start, end)`
range of `u32` byte offsets into that memory's original UTF-8 text. Construction
requires `start < end`, `end` within the source and both offsets on character
boundaries. Invalid or unrepresentable offsets reject the canonical write.
An authored whole-memory citation covers the full checked text range.
Extracted citations use checked source offsets. Duplicate `(memory, start,
end)` citations collapse in first-seen order.

Canonical assertions retain statement lifecycle, contributor confidence and
record-time validity. The canonical row and its validated source references
drive subject, predicate, entity-object, event-time and reverse evidence
postings within the same lifecycle update. Corrections, withdrawal and forget
update those references and postings as evidence changes. The
[native list](../04_wire_protocol/08_typed_graph_frames.md#statement_list-0x0146)
and reverse reads require canonical membership, scope and eligible live
evidence before counting a row. Unresolved entity candidates stay in the
resolution and receipt path. Occurrence, relationship and generated-question
search documents carry separate identities and source references.

### Source roles in exact-space extraction

A derived claim can carry source byte ranges for actor, predicate and object,
plus place, time and reporter when present. Time carries a precision of year,
month, day, instant or relative. The actor determines the claim subject. The
reporter records who supplied the account. The ranges address the original
UTF-8 turn and are stored under the source memory and the stored claim ID,
including when a claim folds into an existing row.

Question search records carry a source memory ID and an answer range in its
turn. Their text is the question used for lexical and statement-vector search.
A turn contributes at most three questions per extraction. Each can promote its
source memory through the statement vote path.

## Kind-specific contracts

### Fact

- **Object**: typically `Entity` (predicate=role, predicate=manages) or `Value` (predicate=email, predicate=birth_year).
- **`valid_from`**: optional; defaults to `extracted_at`.
- **`valid_to`**: optional; remains `None` until contradicted or explicitly retracted.
- **`event_at`**: must be `None`.
- **Cardinality**: Set, Atemporal. A second Fact on the same `(subject, predicate)` with a different object is a *contradiction*, not a supersession — both are stored, and a query returns the higher-confidence one while indicating the conflict.
- **Supersession**: only when the predicate is declared `stateful: true`. A stateful Fact predicate — `works_at`, `lives_in` — displaces its prior current row exactly as an Attribute does.

### Preference

- **Object**: typically `Value` (predicate=prefers with object="async_meetings") or `Entity`.
- **`valid_from`**: defaults to `extracted_at`.
- **`valid_to`**: set to the superseding row's time when superseded.
- **`event_at`**: must be `None`.
- **Cardinality**: Set, State, **with polarity** — Preference is the one kind carrying a ± sign, so "wants X" and "does not want X" are distinguishable claims rather than a contradiction.
- **Supersession** follows the declaration. A stateful user predicate can replace the prior current preference. Open and multi-valued preferences accumulate.
- **Default query**: current (non-superseded) rows.

### Event

- **Object**: typically `Entity` (predicate=scheduled, predicate=met_with) or `Value` (predicate=said, with the said-thing as value).
- **`event_at`**: **required.**
- **`event_time`**: the event's time as its source states it — a date, a date and time, a time of day or a period (`T10:05`, `T10:05/T10:19`, `XXXX-03-03`) — whether or not it names an instant; `event_at` is its start when it does (a known date, or one whose year the reference supplies). A time of day with no date keeps `event_time` and no `event_at`: the database never invents the day. Only an Event may carry it.
- **`valid_from`, `valid_to`**: must be `None` — events are point-in-time, not validity ranges.
- **Supersession**: **never**, under any flag. `stateful: true` on an Event predicate does nothing, and `statement_supersede` refuses an Event outright. Corrections are new Events with provenance noting the correction.
- **Default query**: events in a time range, sorted by `event_at`.

### Attribute

- **Object**: typically `Value` — the property's value.
- **Cardinality**: **Single**, State. This is the kind whose whole purpose is "what is X's Y *now*".
- **Supersession**: **by kind**, with no flag required. A new value displaces the prior current one, sets its `valid_to`, and stamps `record_invalidated_at`.
- **Default query**: the one current value.

### Relation

- **Object**: an `Entity` — this kind links one entity to another.
- **Cardinality**: Set, State. Relations accumulate; a person has many colleagues.
- **Supersession**: only on a `stateful: true` predicate.

### Directive

- **Object**: typically `Value` — a prompt fragment, since procedural memory is consumed by an LLM rather than by the typed-graph retriever.
- **Cardinality**: **Single**, State. One directive per `(subject, predicate)` key.
- **Supersession**: **by kind.**
- **Read path**: `MATERIALIZE_PROCEDURAL` renders current textual Preference claims for the subject.

### Custom

- **Object, cardinality, temporal model and polarity**: all declared by the workspace's schema and stored in the per-shard kind registry. The registry is consulted on every write, so a custom kind's behaviour is resolved the same way a built-in's const behaviour is.
- **Supersession**: whatever its declared cardinality and temporal model imply — `Single` and non-Event supersedes, anything else accumulates.
- **Byte space**: `6..=255`.

## Predicate vocabulary

Predicates are namespaced strings interned into a `predicates` table and
resolved through a **space-scoped** index, `predicates_by_scope`, keyed
`(qname, space)`. `SPACE_BASE` (all-zero) holds the tenant's namespace-wide
declarations, which every space in it sees; a non-zero space is an overlay only
that space sees, shadowing the base for the same qname. A lookup consults the
caller's space first and falls back to the base, so a tenant that never uploads
a space overlay is keyed exactly as it was before overlays existed. Entity
types, relation types and extractors are scoped the same way, and schema
versions count **per scope** — a space's first upload is version 1 even when the
namespace base is already at 7:

```rust
struct Predicate {
    id: PredicateId,
    namespace: String,               // e.g. "brain", "user", "crm"
    name: String,                    // e.g. "prefers", "role", "scheduled"
    kind_constraint: Option<StatementKind>,  // if set, only valid for this kind
    object_type_constraint: Option<ObjectTypeConstraint>,
    schema_version: u32,
    description: String,
}
```

Namespacing prevents collisions across schemas. Two deployments using `prefers` for different semantics can be disambiguated by namespace (`brain:prefers` vs `crm:prefers`).

**Built-in predicates** (namespace `brain:`):
- `is_a` — entity type assertion (e.g., Fact: (Priya, is_a, Person))
- `has_name` — entity naming
- `mentions` — generic Fact
- `related_to` — generic Relation

**User-declared predicates**: declared in the schema DSL. See the schema section.

### Predicate origin

Every interned predicate carries a `SchemaOrigin` tag indicating how it entered the registry:

```rust
enum SchemaOrigin {
    SchemaDeclared { version: u32 },           // declared by SCHEMA_UPLOAD; subject to strict validation
    ImplicitFromWrite { first_seen_lsn: u64 }, // interned on first STATEMENT_CREATE in open-vocabulary mode
}
```

- `SchemaDeclared`: the predicate was introduced by a `SCHEMA_UPLOAD` at the given version. Its `kind_constraint`, `object_type_constraint`, and supersession contract are enforced; unknown qnames sent in this declaration scope — the caller's space if it has declared one, otherwise the namespace base — are rejected with `PredicateNotInSchema` (0x004B).
- `ImplicitFromWrite`: the predicate was interned the first time a `STATEMENT_CREATE` named it in a scope with no active schema. Implicit predicates have no kind or object-type constraint and never enforce supersession on writes. Statements written against an implicit predicate carry the `IMPLICIT_PREDICATE` flag for tooling visibility.

When a `SCHEMA_UPLOAD` declares a predicate whose qname already exists with `ImplicitFromWrite`, the existing `PredicateId` is preserved and the origin flips to `SchemaDeclared{version}`. Previously written statements keep their stored ids.

**Object type constraint** lets the schema enforce that, e.g., `manages` always has an `Entity<Person>` as object:

```
define predicate manages {
    kind: Fact
    object: Entity<Person>
}
```

## Statement supersession

How a statement is replaced by a new version while preserving the audit chain. The mechanism backs the `STATEMENT_SUPERSEDE` (`0x0142`) wire op and the auto-supersession that fires on `STATEMENT_CREATE` for a single-valued kind or a `stateful: true` predicate.

Cross-references:
- §"Kind-specific contracts" above — which kinds allow supersession.
- [`../10_metadata/00_purpose.md`](../10_metadata/00_purpose.md) — broader provenance + versioning model.
- [`../04_wire_protocol/08_typed_graph_frames.md`](../04_wire_protocol/08_typed_graph_frames.md) §5 — `STATEMENT_SUPERSEDE` wire shape.

### The data model

Each `Statement` carries three supersession-related fields:

```rust
struct Statement {
    // ...
    version: u32,                          // 1 for chain root; +1 per supersession
    superseded_by: Option<StatementId>,    // forward link
    supersedes: Option<StatementId>,       // back-pointer
    // ...
}
```

Plus a derived `chain_root`: the `StatementId` of the original (first) statement in the chain. **Stored as a separate index entry** in `STATEMENT_CHAIN_TABLE` keyed by `(chain_root, version) → StatementId.to_bytes()` (see [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md)).

The chain is therefore queryable two ways:

- **By starting from any statement in the chain:** walk forward via `superseded_by` or backward via `supersedes`.
- **By chain root:** range-scan `STATEMENT_CHAIN_TABLE` at prefix `(chain_root, *)` — returns the full chain in version order.

The second form is what `STATEMENT_HISTORY` exposes.

### Which kinds support supersession

Auto-supersession fires when **either** the kind is single-valued **or** the predicate is declared `stateful: true` — and the kind is not Event (`crates/brain-metadata/src/statement/crud.rs:131-144`):

```text
(kind_supersedes || predicate.is_stateful) && kind != Event
```

`kind_supersedes` is the kind's behaviour triple: `Single` cardinality and a non-Event temporal model.

| Kind | Supersedes by kind | Supersedes on a `stateful` predicate | Explicit `STATEMENT_SUPERSEDE` |
|---|---|---|---|
| Attribute | **yes** | yes | yes |
| Directive | **yes** | yes | yes |
| Fact | no | **yes** | yes |
| Preference | no | **yes** | yes |
| Relation | no | **yes** | yes |
| Event | **never** | **never** | refused |
| `Custom` | iff declared `Single` and non-Event | yes, unless Event | yes, unless Event |

**The gate is the flag, not the kind** for every Set kind. A schema author makes any non-Event kind single-valued on a given predicate by declaring that predicate `stateful: true`; nothing makes an Event supersedable.

The rule lives in `statement_create`, with `statement_supersede` as the primitive it calls. Wire shape ([`../04_wire_protocol/08_typed_graph_frames.md`](../04_wire_protocol/08_typed_graph_frames.md) §5) doesn't enforce it; the handler does.

#### Why single-valued kinds auto-supersede

An Attribute like `(Priya, lives_in, Berlin)` is a **current value**: when a new one arrives the previous is no longer current, it is history. Brain's job is to keep the chain intact, not to pick winners.

So on a create whose kind or predicate makes it single-valued:

1. Look up the current row with the same `(subject, predicate, kind)` via `statements_by_subject`.
2. If one exists: supersede it atomically inside the same redb txn that creates the new row.
3. If none: just create.

That keeps callers from issuing two opcodes for the common case.

A user schema can declare a stateful Preference predicate for a standing value, such as a reply format. A newer qualifying value displaces the prior one and `MATERIALIZE_PROCEDURAL` reads the current value.

#### Why Set kinds don't, by default

A new Fact with the same `(subject, predicate)` but a **different object** is a **contradiction**, not a supersession — both are stored. See §"Contradiction handling" below. The resolver or the human decides which is right. Most Facts are genuinely multi-valued: a person has many colleagues and many skills, and collapsing those to one current value would lose data.

A new row with the same `(subject, predicate)` and the **same object** is a duplicate, and duplicates are absorbed rather than rejected. The wire-side `request_id` idempotency layer dedupes a replayed request; what falls through it is caught by content dedup in `statement_create` — an active row identical on `(subject, predicate, object, event_at)` makes the create a no-op that returns the **existing** id, so the caller sees an ordinary success naming the row that was already there. No second row is written and nothing is superseded: there is no signal the new is "better" than the old. Distinct objects and distinct event times never match, so genuine accumulation is preserved. See [`../11_extractors/05_idempotency.md`](../11_extractors/05_idempotency.md).

Explicit `STATEMENT_SUPERSEDE` on a Set-kind row says "I'm replacing this; here's the new statement" — the caller takes responsibility.

#### Why Events never supersede

Events are point-in-time records. "Priya scheduled the planning meeting at 14:00" is a claim about a moment; if it was wrong you don't *replace* it, you author a new Event ("correction: scheduled at 15:00, prior record was wrong") and the original stays as a record of what was thought at that time.

`statement_supersede` refuses an Event with `EventCannotSupersede`, and the auto-supersession branch excludes Event regardless of the predicate's `stateful` flag.

### Mechanics — `statement_supersede(old_id, new_statement, now)`

Single redb write transaction. All steps atomic:

```text
1. Load old statement.
2. Pre-conditions:
   - old must exist                                    → STATEMENT_NOT_FOUND
   - old.tombstoned must be false                      → INVALID_ARGUMENT
   - old.superseded_by must be None                    → INVALID_ARGUMENT (already superseded)
   - old.kind must not be Event                        → INVALID_ARGUMENT
   - new_statement.kind must equal old.kind            → INVALID_ARGUMENT
   - new_statement.subject must equal old.subject      → INVALID_ARGUMENT
   - new_statement.predicate must equal old.predicate  → INVALID_ARGUMENT
   - new_statement.id must not exist yet               → IdempotencyConflict
3. Allocate new statement_id (UUIDv7).
4. Compute chain_root:
   - if old.supersedes.is_none():   chain_root = old.id
   - else:                          chain_root = STATEMENT_CHAIN_TABLE.lookup(old.id).chain_root
5. Compute version:
   - version = old.version + 1
6. Set fields:
   - new.version = version
   - new.supersedes = Some(old.id)
   - new.chain_root = chain_root
   - new.superseded_by = None
7. Insert new into STATEMENTS_TABLE + all secondary indexes (per
   spec/02_data_model/../10_metadata/03_substrate_tables.md).
8. Update old in place:
   - old.superseded_by = Some(new.id)
   - if old has valid_to_unix_nanos field (Fact / Preference):
       old.valid_to = new.extracted_at
   - old.record_invalidated_at_unix_nanos = Some(now)  // record time end (see ../10_metadata/03_substrate_tables.md §1.1a)
   - re-index old in STATEMENTS_BY_SUBJECT_TABLE since the
     `is_current` bit (key column 4) flipped from 1 to 0.
9. Insert (chain_root, version) → new.id into STATEMENT_CHAIN_TABLE.
10. Commit.
11. Post-commit: emit STATEMENT_SUPERSEDED event on the SUBSCRIBE
    channel with old_id, new_id, chain_root.
```

#### The `is_current` bit in `STATEMENTS_BY_SUBJECT_TABLE`

The key shape is `(subject, kind, predicate_id, is_current)` where `is_current` is `1` iff `superseded_by.is_none() && !tombstoned && valid_at(now)`. The bit lets the "current state" query be a point-lookup at `(subject, kind, predicate_id, 1)` rather than a scan-and-filter.

When `statement_supersede` flips `old.superseded_by` to `Some(_)`, it must also flip `old`'s entry in this index from `is_current=1` to `is_current=0`. That's a remove + insert in the same redb txn.

#### valid_to inheritance

For Fact / Preference, `valid_to` defaults to `None` (open-ended). When `old` is superseded by `new`, Brain sets `old.valid_to = new.extracted_at_unix_nanos` (i.e. "old was valid up until new arrived").

If `old` had an explicit `valid_to_unix_nanos != 0` set by the caller (e.g. "this fact was only valid through end of 2026"), Brain **preserves** that value rather than overwriting — the explicit constraint wins.

The supersede logic:

```text
if old.valid_to_unix_nanos == 0 and old.kind != Event:
    old.valid_to_unix_nanos = new.extracted_at_unix_nanos
```

Events have `valid_to_unix_nanos = 0` permanently (events are point-in-time per §00); the rule above is gated on kind for that reason.

### Chain traversal

`STATEMENT_HISTORY` (opcode `0x0145`) walks the chain in version order:

```text
For chain_root = anchor_id_or_followed_chain_root:
    range-scan STATEMENT_CHAIN_TABLE at prefix (chain_root, *)
    for each (chain_root, version) -> statement_id:
        load Statement
        emit
```

Returns the chain ordered by `version` ascending, **keyset-paginated**: each call takes a `limit` and an opaque `cursor` (empty on the first page) and returns a page plus a `next_cursor`; the full chain is read by following the cursor to exhaustion. Pagination keys on the immutable `version`, so a page can neither gap nor duplicate a row across fetches. The wire-side shape is in [`../04_wire_protocol/08_typed_graph_frames.md`](../04_wire_protocol/08_typed_graph_frames.md) §8.

#### Anchor flexibility

`STATEMENT_HISTORY` accepts **either** a chain root id **or** any statement id in the chain:

```text
if anchor exists in STATEMENT_CHAIN_TABLE as key.0 (i.e. it's a chain_root):
    use anchor as chain_root directly.
else:
    load Statement(anchor); use anchor.chain_root.
```

This lets callers pass `superseded_by`-chained ids without having to find the root first.

### Lookup performance

The `(chain_root, version)` index gives:

- Full-chain history: 1 prefix scan, O(version count) seeks.
- Current statement (version = max): 1 reverse prefix scan, O(1) effective.
- N-th version: 1 point lookup.

Brain's redb b-tree has predictable per-seek cost (~µs). Even 100-version chains traverse in under 1 ms.

### Versioning invariants

For any chain:

- Versions are dense `1..=N` (no gaps).
- Exactly one statement per chain has `superseded_by.is_none() && !tombstoned` (the "current" entry). This is the one returned by `is_current=1` index lookups.
- After tombstoning the current entry, *no* statement in the chain has `is_current=1`. Queries by `(subject, predicate)` return empty.
- There is no unretire op. If one is added, it re-flips `is_current=1` on the entry it unretires, and the one-current-entry invariant above is what it has to re-establish.

These invariants are enforced in `brain-metadata::statement::crud` and `::supersede`, and verified by unit tests alongside them.

### Cross-shard supersession

Statements are sharded by `subject` EntityId. Supersession typically stays within one shard because subject doesn't change.

Edge case: `statement_supersede` is called with `old_id` whose subject differs from `new_statement.subject` — rejected per Mechanics step 2 ("`new_statement.subject` must equal `old.subject`"). Cross-shard chains are not possible by construction.

### The similarity-and-judge ladder — **built, not wired**

**Nothing on the write path consults a similarity ladder today.** The supersession decision a write actually makes is the one above: `(kind_supersedes || predicate.is_stateful) && kind != Event`, resolved from the kind registry and the predicate row inside the write txn. There is no cosine threshold, no second opinion, and no LLM call on that path.

What exists is the **surfaces** a ladder would need, and only the surfaces:

- `StatementSimilaritySource::nearest` — a trait over the per-shard statement HNSW, so a decider could ask for the top-k nearest existing statements to a candidate without the metadata crate depending on `brain-index`. `StatementHnswSource` implements it.
- `StatementJudge::judge_supersedes` — a trait returning one of three verdicts, `Supersedes` / `Contradicts` / `Coexists`, for a pair of statements. `LlmExtractor` implements it, and the judgement is billed to the tenant whose statements are being judged, which is why the namespace is a required argument rather than a derived one. Its only two failure modes are `Transport` (the call did not complete) and `Parse` (the answer did not parse).

Neither trait has a caller in `brain-ops`, `brain-workers` or `brain-server`. The implementations are reachable only from their own tests.

So a reader must not plan around any of the following: that a near-synonym restatement ("prefers async meetings" / "prefers asynchronous meetings") will be recognised and collapsed — it will not, it accumulates as a second row on a non-stateful predicate; that an ambiguous pair will be sent to a judge — it will not; or that any cosine band governs supersession — none does.

**Were the ladder wired**, its shape would be: the deterministic `(subject, predicate, kind)` lookup first; a high-cosine band auto-superseding; an ambiguous band asking the judge; and everything below coexisting, with only the ambiguous band costing an LLM call. The thresholds for those bands are not set anywhere in the engine, so this document does not name any — a number here would be invented.

### Supersession audit trail

Every supersession writes an audit record to `entity_resolution_audit` (re-used as a generic audit table — kind discriminator `STATEMENT_SUPERSEDED`). Tracks who superseded whom, when, why. Retained indefinitely per §24.

## Contradiction handling

When two active Facts have the same `(subject, predicate)` but different `object`, they **contradict**. Brain **never auto-resolves**; it surfaces the conflict and lets the caller / human decide.

Cross-references:
- §"Kind-specific contracts" above — Fact-only rule.
- §"Why Facts don't auto-supersede" above — why Facts don't auto-supersede.

### The detection rule

A pair of statements `S1`, `S2` contradicts iff **all** of:

1. `S1.kind == StatementKind::Fact && S2.kind == StatementKind::Fact`.
2. `S1.subject == S2.subject`.
3. `S1.predicate_id == S2.predicate_id`.
4. `S1.object != S2.object` (tagged-union inequality — different variant or different inner value).
5. Both are **active**: not tombstoned, not superseded.
6. Their validity intervals overlap (`valid_from..=valid_to` ranges intersect with `now` or with each other for as-of queries).

Preference and Event are explicitly excluded:

- Preferences supersede each other — no contradiction.
- Events are point-in-time — two events at different times aren't a contradiction; two events at the same time about the same subject + predicate are recorded as-is (Brain trusts the source).

### The non-action

When `statement_create` is called and would produce a Fact that contradicts an existing active Fact, Brain **stores it anyway**. Both Facts coexist. Neither is "right"; Brain has no authority to decide.

Wire-side: `STATEMENT_CREATE` returns success; the response carries the new `StatementId` like any other create. The contradiction is **not** signalled in the success path — clients that care must explicitly query.

#### Why not error on contradiction?

Two reasons:

1. **Brain doesn't know what's true.** It receives claims from extractors / agents / humans. Refusing the conflicting claim would silently drop information.
2. **Contradiction is signal.** Two contradictory claims means the upstream source has an inconsistency. The right response is to surface it, not hide it.

The trade-off: query consumers must be aware that contradictions exist. The default query (`STATEMENT_LIST where_subject(x) of_kind(Fact)` returning current Facts) returns **all** non-superseded non-tombstoned active Facts, which may include contradictory pairs. Consumers post-process or rank.

### The surface op

`statements_contradicting(rtxn, subject, predicate) -> Vec<Statement>` (`crates/brain-metadata/src/statement/list.rs:234`):

```text
results = STATEMENTS_BY_SUBJECT_TABLE.range(
    (subject, StatementKind::Fact as u8, predicate_id, 1)..=
    (subject, StatementKind::Fact as u8, predicate_id, 1),
)
contradicting = []
for s in results:
    if s is active and overlaps_validity(s, now):
        contradicting.push(s)
if contradicting.iter().map(|s| &s.object).collect::<HashSet>().len() <= 1:
    return []   // single object => no contradiction
return contradicting
```

Returns:
- Empty if no active Facts with that `(subject, predicate)`.
- Empty if all active Facts agree (`object` equal across all).
- The set of disagreeing Facts otherwise — caller decides how to surface.

#### Wire surface

contradiction inspection is internal to Brain (used by query routing here) and surfaced by one admin op, `ADMIN_LIST_PENDING_CONTRADICTIONS` (`0x0178` / `0x01F8`, see [`../04_wire_protocol/09_typed_graph_admin.md`](../04_wire_protocol/09_typed_graph_admin.md) §4). That op is served on the wire, admin-gated. There is **no** `STATEMENT_LIST_CONTRADICTIONS` wire opcode.

Clients that want contradictions:

- Call `STATEMENT_LIST` with `subject + predicate + only_current=true`.
- Inspect the returned set; if more than one distinct `object`, the set is contradictory.

Production callers detect contradictions through `STATEMENT_LIST` (above) or a
`RECALL` that returns a `Many` answer with conflicting members. The query router
additionally surfaces them in `QUERY_TRACE` debug output for operators diagnosing
the engine.

### Resolving contradictions

Three operator-facing options for resolving:

#### Tombstone the wrong one

`STATEMENT_TOMBSTONE` on the incorrect Fact. The other remains active; the chain stays intact for audit.

#### Supersede both

`STATEMENT_SUPERSEDE` on **each** Fact with a single new Fact that authoritatively settles the dispute. Each gets a different chain — they were independent original Facts. The new Fact must reference both via its `evidence` field (or just inherit evidence from one).

#### Retract one

`STATEMENT_RETRACT` (hard delete) on the wrong Fact. Removes the row after the grace period. Used when the wrong Fact was authored in error and shouldn't persist in audit.

Brain **doesn't pick** — operators / agents pick via these explicit opcodes.

### Detection during create

`statement_create` for a Fact runs the contradiction check inside the same redb txn that inserts. The check is **read-only** — it surfaces the conflict to the caller-emitted event but does **not** block the insert.

```text
At step "validate" in statement_create (after subject/predicate check):
    if kind == Fact:
        check = statements_contradicting(rtxn, subject, predicate_id)
        if !check.is_empty():
            // Add the new statement to the check set; if the new
            // object differs from all existing, this is a fresh
            // contradiction.
            contradicting_now = check + [new]
            distinct = contradicting_now.iter().map(|s| &s.object).collect::<HashSet>().len()
            if distinct > 1:
                contradiction_audit_record(rtxn, subject, predicate_id, contradicting_now)
                // No error — insert proceeds.
```

`contradiction_audit_record` writes a row to the dedicated `statement_contradiction_audit` table (keyed by `(subject, predicate_id)`, one open row per pair, storing the conflicting statement ids) so operators can find unresolved contradictions via `ADMIN_LIST_PENDING_CONTRADICTIONS` (`0x0178`). The row is self-contained — its `contradicting_statement_ids` are re-checked against `statements` at list time, and a row that no longer holds (one side superseded/retracted/tombstoned, ≤1 distinct object) is lazily marked `RESOLVED`. The `entity_resolution_audit` table is **not** reused: it is the entity-resolution log and carries no statement-lifecycle discriminator.

#### Event emission

The post-commit event is **still** `STATEMENT_CREATED` (not a special "contradicting" event). Consumers that subscribe to statement events get the create event and can run their own contradiction check if they care.

Consumers can inspect contradictions through the admin operation.

### Time-bounded contradictions

Two Facts with non-overlapping `valid_from..=valid_to` intervals don't contradict (they describe different periods). E.g.:

- F1: `(Priya, role, "engineer")` valid 2025-01-01 → 2025-06-30.
- F2: `(Priya, role, "manager")` valid 2025-07-01 → ongoing.

These are sequential, not contradictory. The detection rule step 6 handles this — non-overlapping intervals fail the overlap test.

Edge case: implicit `valid_to = None` means "still valid". F1 with `valid_to=None` plus F2 with `valid_from=2025-07-01` do overlap (F1 extends through 2025-07-01+). Brain treats this as a contradiction unless the operator explicitly closed F1 (which is what `STATEMENT_SUPERSEDE` does — sets `old.valid_to = new.extracted_at`).

### Confidence and contradictions

Brain **ranks** contradicting Facts by confidence in the default query path. Two Facts with confidences 0.95 and 0.42 — the higher one sorts first.

Consumers can ignore the lower-confidence claim if confidence is below their tolerance threshold. Brain's job is to surface the disagreement; the consumer's job is to weight.

The confidence is **not** updated by the contradiction. Each Fact's confidence reflects its own evidence. The contradiction itself doesn't mean either is wrong — it means the evidence disagrees.

### Contradiction tests

- Contradictory pair created: both stored, both queryable, both `is_current=1`.
- `statements_contradicting()` returns both; ordering by confidence.
- Tombstone one: contradiction set returns just the remaining one (no contradiction now).
- Supersede one with a new Fact: chain intact; new Fact contradicts the other if object still differs.
- Preference with same `(subject, predicate)` but different `object`: on a `stateful: true` predicate the prior is superseded and **no** contradiction is recorded; on a non-stateful one both stay current.
- Event with same `(subject, predicate)` repeated: both stored, **no** contradiction (Events don't contradict).

Test module: `crates/brain-metadata/src/statement/contradiction.rs::tests`.

## Confidence aggregation

How a statement's confidence is computed from its evidence + age. The mechanic backs the `confidence` field that every read path returns and that query routing ranks on.

Cross-references:
- §"Full statement row" above — `confidence: f32` field.
- §"Evidence" below — evidence model the aggregation runs over.

### The formula

```
confidence(S, now) = 1 - Π (1 - c_i · decay(age_i, kind))
                    i ∈ S.evidence
```

Where:

- `c_i` ∈ `[0, 1]` — the i-th evidence entry's own confidence (set by the source: extractor, agent, human author).
- `age_i = now - evidence_i.timestamp` — how old the evidence is.
- `decay(age, kind)` ∈ `[0, 1]` — the per-kind decay function.

Bounds:

- Empty evidence (`S.evidence.is_empty()`): confidence = `0.0` (no evidence, no support).
- Single evidence with `c_1 = 1.0`, no decay: confidence = `1.0`.
- Independent evidence aggregates **superlinearly** — two pieces of 0.9-confidence evidence yield `1 - (0.1 · 0.1) = 0.99`, not 0.9 + 0.9 capped.

The formula is the **noisy-OR** model: each evidence is an independent vote; the probability that **at least one** is correct is `1 minus the product of probabilities that all are wrong`.

### Why noisy-OR

Brain doesn't know whether evidence is correlated. Treating each piece independently is **conservative** — it over-attributes weight to repeated identical observations. Two extractions of the same fact from the same memory shouldn't yield 0.99 confidence; they're not independent.

Implementation cost: detect duplicates and treat as one. Brain does this at the evidence-add step:

```text
For each new evidence to add to S:
    if S.evidence already contains the same (memory_id, extractor_id, source_kind):
        skip   // duplicate; same vote counted once
```

After dedup, the noisy-OR holds. Cross-source overlap (different extractors confirming each other) is still treated as independent — slight optimism, accepted.

### Decay functions

Per-statement-kind decay reflects different epistemic profiles. The functional form is the same for every decaying kind; only the time constant changes.

> **τ is a characteristic time, not a half-life.** The function is `exp(−age / τ)`, which returns `1/e ≈ 0.368` at `age = τ` — not `0.5`. A true half-life would need `exp(−ln 2 · age / τ)`. The configuration fields are *named* `*_half_life_seconds`, and that name is a misnomer; read them as τ. Anyone sizing a threshold against "half the weight after a year" will be wrong by a third.

#### Fact and the other State / Atemporal kinds — slow decay

```
decay(age) = exp(-age / fact_half_life_seconds)
```

Default τ = **365 days**. At one year a single piece of evidence contributes ~36.8% of its original weight; at two years ~13.5%; at five years ~0.7%.

This τ applies to **Fact, Attribute, Relation, Directive and every `Custom` kind** — the fallback arm of the per-kind match.

#### Preference — faster decay

```
decay(age) = exp(-age / pref_half_life_seconds)
```

Default τ = **60 days**. A shorter τ decays *faster*, so a preference loses evidential weight about six times as quickly as a fact: a stale extraction stops ranking high rather than persisting.

#### Event — no decay

```
decay(age) = 1.0
```

Events are point-in-time. Their evidence doesn't get less reliable with age — the moment happened and the records exist. The confidence reflects how confident Brain is that the event happened, which doesn't change.

This holds while `event_decay_disabled` is `true`, which is the default. Turn it off and Event decays on the **fact** τ, not a τ of its own.

(The event's *relevance* to current state may still fade. That is a query-time concern, not a confidence-storage one.)

#### Override knobs

`ConfidenceConfig`, per deployment:

```rust
pub struct ConfidenceConfig {
    pub fact_half_life_seconds: u64,    // default 31_536_000 (365 days)
    pub pref_half_life_seconds: u64,    // default 5_184_000  (60 days)
    pub event_decay_disabled: bool,     // default true
}
```

Three knobs, and only three. **There is no per-predicate decay override** — the schema DSL declares no decay field, so a predicate cannot decay faster than its kind. The kind-level τ is the whole surface.

### Recomputation triggers

`confidence` is recomputed when:

| Trigger | Hot path? |
|---|---|
| `statement_create` | yes — sets initial confidence based on evidence + 0 age |
| `statement_supersede` | yes — new statement gets fresh confidence; old's stays frozen at supersession time |
| Evidence added (post-creation) | Evidence is set at creation or supersession |
| Memory forget cascading evidence removal | yes — confidence recomputed at the forget instant without the removed entry; when no surviving entry carries confidence, the pre-removal aggregate aged to the forget instant is frozen |
| **Time-only** (age increases) | **no** — confidence is **not** lazily recomputed at read time |

The last point is significant. The stored `confidence` field is a **snapshot at last touch**. Read queries return that snapshot. Confidence "decay" therefore manifests via:

- The next time the statement is touched (supersede, evidence change), confidence is recomputed against `now`.
- The periodic **confidence_sweep** worker iterates aging statements and refreshes.
- Query-time recomputation is opt-in via a future `recompute_at_read` flag — not.

This trade buys speed (reads don't run the formula) at the cost of slight staleness for statements that haven't been touched in a long time.

#### The confidence_sweep worker

`confidence_sweep` is the periodic refresh path. It runs as a low-priority sweeper (cadence configurable, default hourly), chunked-scans `STATEMENTS_TABLE`, recomputes `aggregate_confidence(evidence, now, kind, config)`, and writes back the new value if it differs from the stored value by more than the `0.05` index-churn threshold (see "Bucketing for indexes" below). Long-running deployments rely on it to drag stale Fact / Preference confidence down the decay curve so the ranker doesn't keep over-weighting aged evidence.

See [`../15_background_workers/06_typed_graph_workers.md`](../15_background_workers/06_typed_graph_workers.md) for the worker's batch cap, dry-run, and idempotency contract — it follows the standard sweeper discipline.

### The formula in code

`brain_core::resolution::confidence` (`crates/brain-core/src/resolution/confidence.rs:74-126`):

```rust
pub fn aggregate_confidence(
    evidence: &[EvidenceEntry],
    now_unix_nanos: u64,
    kind: StatementKind,
    config: &ConfidenceConfig,
) -> f32 {
    if evidence.is_empty() {
        return 0.0;
    }
    let mut product = 1.0f32;
    for e in evidence {
        let age_secs =
            (now_unix_nanos.saturating_sub(e.timestamp_unix_nanos) / 1_000_000_000) as f32;
        let decay = decay_for(kind, age_secs, config);
        let weighted = (e.confidence() * decay).clamp(0.0, 1.0);
        product *= 1.0 - weighted;
    }
    (1.0 - product).clamp(0.0, 1.0)
}

pub fn decay_for(kind: StatementKind, age_secs: f32, config: &ConfidenceConfig) -> f32 {
    match kind {
        StatementKind::Event if config.event_decay_disabled => 1.0,
        StatementKind::Event => exp_decay(age_secs, config.fact_half_life_seconds),
        StatementKind::Preference => exp_decay(age_secs, config.pref_half_life_seconds),
        // Fact, Attribute, Relation, Directive and every user-declared
        // Custom kind share the fact time constant.
        _ => exp_decay(age_secs, config.fact_half_life_seconds),
    }
}

pub struct EvidenceEntry {
    pub memory_id: MemoryId,
    /// Per-source confidence, stored as `u16` thousandths so the value
    /// type stays `Copy + Hash`. `c_i` is `confidence_milli / 1000`.
    pub confidence_milli: u16,
    pub timestamp_unix_nanos: u64,
    pub extractor_id: ExtractorId,
}
```

Pure function — no I/O, no state, no async.

**It runs only when the evidence carries per-entry metadata.** `statement_create` (and the supersede path) aggregate iff inline evidence reports `confidence_milli > 0`. A wire caller that supplies no per-evidence metadata keeps its **caller-supplied statement-level confidence** untouched; nothing recomputes it down to `0.0` from an evidence list of zeroes. The `ConfidenceSweepWorker` and the FORGET cascade apply the same `confidence_milli > 0` guard, so neither re-derives a wire-written statement's confidence either.

**Forgetting the last confidence-carrying entry freezes the aged aggregate.** When a FORGET (or a reclaim or a source withdrawal) removes an entry and no surviving entry carries `confidence_milli > 0`, the statement stores `aggregate_confidence` over the **pre-removal** evidence, aged to the forget instant, with the standard confidence config — the same function the sweep uses. The value depends only on that evidence and the forget instant, never on whether a sweep ran first. When the pre-removal evidence carried no confidence either, the caller-supplied confidence stays. Empty evidence stores `0.0` and tombstones the statement. Later sweeps skip the row, so the frozen value stays.

#### Edge cases

- Single evidence with `confidence = 0.0` → result `0.0` (decay doesn't matter).
- Single evidence with `confidence = 1.0`, age 0 → result `1.0`.
- Two evidence both 0.5, no decay → `1 - (0.5 · 0.5) = 0.75`.
- 100 evidence each 0.1, no decay → `1 - (0.9)^100 ≈ 0.9999734`. Yes, that's high; that's the noisy-OR.
- All evidence wiped by decay (`weighted ≈ 0`) → `product ≈ 1` → result `≈ 0`.
- Future timestamps (clock skew): `age_secs` saturates to 0 via `saturating_sub`; decay = 1.0.

### Bucketing for indexes

`STATEMENTS_BY_PREDICATE_TABLE` uses a `confidence_bucket: u8` derived from `floor(confidence * 10).clamp(0, 10)`:

| Confidence | Bucket |
|---|---|
| 0.00 - 0.10 | 0 |
| 0.10 - 0.20 | 1 |
| ... | ... |
| 0.90 - 1.00 | 9 |
| 1.00 (boundary) | 10 |

When confidence is recomputed and the bucket changes, the index entry must be removed from the old bucket and inserted into the new one. `brain-metadata::statement::crud` handles this, gated on a drift above 0.05 so a tiny adjustment that stays inside one bucket does not churn the index.

### Confidence in queries

The default `STATEMENT_LIST` order is by confidence descending — high-confidence facts surface first. The query router uses confidence as one input to RRF fusion alongside semantic similarity, lexical relevance, and graph proximity.

`min_confidence` on `STATEMENT_LIST` (and, for operators, the `QUERY_TRACE` introspection op) lets a caller gate on a threshold. It is a **per-request filter field and nothing else** — there is no configuration key for a deployment-wide default, and omitting it admits every confidence.

### Confidence tests

The implementation test cases:

- Empty evidence → 0.0.
- Single evidence c=1.0 age=0 kind=Fact → 1.0.
- Two evidence c=0.9 each, no decay → exactly `1 - (0.1)² = 0.99`.
- Fact at one τ of age (τ = 365 d), c=0.9 → `0.9 · e⁻¹ ≈ 0.331`. **Not** 0.45 — τ is a characteristic time, so one τ leaves 1/e of the weight, not half.
- Preference at one τ of age (τ = 60 d), c=0.9 → `≈ 0.331` likewise.
- Event at 5-year age, c=0.9 → `0.9` (no decay).
- 100 evidence each 0.1 no decay → ≥ 0.99.
- Future timestamp clock skew → saturates to 0 age, full confidence.
- Property: confidence is monotonic in number of evidence (more evidence never decreases confidence assuming all have c ≥ 0).
- Property: confidence stays in `[0, 1]` for any input.

Test module: `crates/brain-core/src/resolution/confidence.rs::tests`.

## Evidence

How statements reference the memories / sources they derive from, with overflow handling for high-evidence statements and FORGET cascade for memory deletion.

Cross-references:
- §"Full statement row" above — `evidence: EvidenceRef`.
- §"Confidence aggregation" above — confidence aggregates over evidence.
- [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md) §1.6, §1.8 — `STATEMENTS_BY_EVIDENCE_TABLE`, `EVIDENCE_OVERFLOW_TABLE`.
- [`../04_wire_protocol/08_typed_graph_frames.md`](../04_wire_protocol/08_typed_graph_frames.md) §2.3 — wire shape.

### The model

A statement's `evidence` is a list of pointers to the memories (and metadata) that the statement was derived from. Two variants:

```rust
pub enum EvidenceRef {
    Inline(Box<SmallVec<[EvidenceEntry; INLINE_EVIDENCE_CAP]>>),  // cap 8
    Overflow(EvidenceOverflowId),          // pointer to evidence_overflow row
}

pub struct EvidenceEntry {
    pub memory_id: MemoryId,
    /// Source-supplied confidence as `u16` thousandths; `confidence()`
    /// returns `confidence_milli / 1000`. Stored this way so the value
    /// type is `Copy + Hash`, which `f32` is not.
    pub confidence_milli: u16,
    pub timestamp_unix_nanos: u64,         // when observed; drives decay
    pub extractor_id: ExtractorId,         // 0 for user-authored
}
```

- **Inline** for the common case (most statements derive from 1-5 memories), up to `INLINE_EVIDENCE_CAP` = **8**.
- **Overflow** above that cap — pointer indirection to a separate row, which then holds the entire list.

### Why 8

Eight covers the long tail of common cases while keeping the inline list a small, fixed, stack-friendly array rather than a heap vector per statement. Brain's pattern extractor typically produces 1-3 evidence per statement; LLM extractor typically 2-5. Operator-authored statements typically reference 1.

Statements with > 8 evidence are usually:

- Aggregated claims from many memories ("Priya prefers X" backed by 50 conversations).
- Long-lived Preferences that get reaffirmed over time.

For these, overflow is the right path.

### Inline → Overflow promotion

When `statement_create` is called with ≥ 9 evidence entries:

1. Allocate `EvidenceOverflowId` (UUIDv7).
2. Write `EvidenceOverflow { memory_ids: Vec<...>, extractor_ids: Vec<u32>, confidences: Vec<f32>, timestamps: Vec<u64> }` to `EVIDENCE_OVERFLOW_TABLE`.
3. Set `Statement.evidence = EvidenceRef::Overflow(overflow_id)`.

Subsequent reads dereference the pointer transparently — the client / handler decodes overflow rows into the same `EvidenceEntry` shape callers see for inline.

#### Add-evidence promotion

Evidence is set at create / supersede time only.

### Overflow row shape

```rust
pub struct EvidenceOverflow {
    pub memory_ids: Vec<[u8; 16]>,
    pub extractor_ids: Vec<u32>,
    pub confidences: Vec<f32>,
    pub timestamps: Vec<u64>,
}
```

4 parallel vectors of the same length (one entry across all = one `EvidenceEntry`). Stored as a single redb value; rkyv-archived; `check_bytes` validates on read.

**One overflow row per statement, and no chaining.** There is no per-row entry cap and no chunk-successor field: the row holds the whole list. Inline and overflow are also **mutually exclusive** — when the representation is overflow the inline list on the storage row is empty, and a mixed half-inline/half-overflow statement is not representable. A caller extending an existing overflow reads it, drops it with `reclaim_evidence_overflow`, and writes a fresh one.

### Reverse index — `STATEMENTS_BY_EVIDENCE`

Per evidence entry on each statement, one row is written to `STATEMENTS_BY_EVIDENCE_TABLE`:

```
key:   (memory_id_bytes: [u8; 16], statement_id_bytes: [u8; 16])
value: ()
```

Inline + overflow contribute equally — when a statement has 50 overflow entries, 50 rows go into the reverse index.

This is what makes FORGET cascade O(K) where K is the number of dependent statements: range-scan `(memory_id, *)`.

### FORGET cascade

When `FORGET memory_id` (opcode `0x0024`) is called:

1. **Hard mode** (the memory is gone, not just marked): for each statement referencing `memory_id`:
   - Look up via `STATEMENTS_BY_EVIDENCE_TABLE` prefix scan.
   - Per dependent statement S:
     - Remove the evidence entry referencing `memory_id` (inline path: rewrite Statement; overflow path: rewrite EvidenceOverflow).
     - Recompute `S.confidence`.
     - If `S.evidence.is_empty()` after removal:
       - Tombstone S with `reason = SourceMemoryForgotten`.
     - Else:
       - Update bucket in `STATEMENTS_BY_PREDICATE_TABLE` if confidence_bucket changed.
   - Remove the reverse-index row from `STATEMENTS_BY_EVIDENCE_TABLE`.

2. **Soft mode** (the memory is tombstoned but not yet reclaimed): same as hard for confidence-recomputation purposes, but the reverse-index row stays so Brain can replay if the memory is restored within grace.

The cascade runs **inside** the FORGET op's redb txn for atomicity. For memories with > 1000 dependent statements, the cascade batches into multiple txns — rare, and the batching gives up single-txn atomicity for the tail of the cascade.

### Evidence integrity

Every evidence entry's `memory_id` must reference an existing (active or tombstoned) memory at creation time:

```text
For each new evidence at statement_create / supersede:
    if !MEMORY_EXISTS(memory_id):
        return INVALID_ARGUMENT
```

Evidence to forgotten memories is invalid; the cascade above cleans up.

Evidence to memories in OTHER shards is allowed. The cross-shard reverse-index entry lives on the memory's shard (so that shard's FORGET cascade finds the dependency). Brain implements the cross-shard write path via the existing routing mechanism.

### Evidence vs `extractor_id`

`extractor_id` lives on each `EvidenceEntry` and identifies **which extractor produced this evidence**. Values:

- `0` — user-authored (no extractor; the statement came from an explicit client write by an agent or human).
- `≥ 1` — registered extractor id (per [`../11_extractors/`](../11_extractors/00_purpose.md)).

Brain uses `extractor_id` for:

- **Audit** — "which extractor's output drove this claim?"
- **Provenance filtering** — evidence records the `extractor_id`, so downstream consumers (and future re-extraction / backfill passes) can filter or down-weight a specific extractor's output without losing the underlying evidence.
- **Confidence calibration** — different extractors have different reliability profiles; future versions weight by extractor.

### Evidence tests

- Inline evidence round-trip: create with 3 evidence; read back 3.
- Overflow promotion: create with 9 evidence; read back 9 (overflow row written + read transparently).
- Mixed: create with 5 evidence, then (future op) add 4 more — must promote.
- Reverse index: after create with N evidence, `STATEMENTS_BY_EVIDENCE` has N rows under each memory_id.
- FORGET cascade: forget M1 referenced by 5 statements; each statement's confidence recomputes; if confidence drops to ε near zero, tombstone fires.
- FORGET cascade with empty-evidence outcome: forget the only-evidence memory; statement tombstones with `SourceMemoryForgotten`.
- Evidence integrity: create with non-existent `memory_id` → `INVALID_ARGUMENT`.
- Cross-shard evidence: statement on shard A, evidence memory on shard B; reverse index row written to shard B.

Test files:

- Unit: `crates/brain-metadata/src/statement/evidence.rs` and `crates/brain-metadata/src/statement/crud.rs` test modules, for the inline / overflow path.
- Cascade: `crates/brain-server/tests/forget_cascade.rs` (Linux-only; needs an in-process server), and `crates/brain-metadata/tests/cascade_wire_evidence.rs` for the wire-written-evidence guard.

### Evidence sizing

For a deployment with M statements, average evidence count N:

- Inline path (N ≤ 8): ~24 · N bytes per statement (no overflow row).
- Overflow path (N > 8): ~50 bytes (overflow id + bookkeeping) + 1 row × ~24·N bytes in `EVIDENCE_OVERFLOW_TABLE`.

`STATEMENTS_BY_EVIDENCE_TABLE`: ~32 bytes × N · M total. For 10M statements × 3 avg evidence: ~1 GB.

### Entity occurrences

An entity occurrence is a projection of one canonical assertion in a memory's
active assertion set. Each role or circumstance filled by a grounded entity,
and each attribution step naming one, yields a witness with the entity, its
structural slot and its citation. Attribution witnesses have no slot. A
witness belongs to the source memory, its derivation generation and the
assertion ordinal. Replacing or removing the set, FORGET and supersession
withdraw every witness the memory contributed. A lookup by entity returns
witnesses whose source memory is live in the same exact space. Separate
memories never share an occurrence; shared event identity follows the event
rules below.

### Event identity, time and distinct values

An event record links a stable `EventId` and optional `EpisodeId` to a
canonical predicate, typed participants and roles, fact and contributor
references, and distinct memory/span witnesses. Source identity includes the
memory, span and extraction revision or candidate identity so replay preserves
the same occurrence. An existing event or episode assignment requires a
canonical ID or corroborated identity. Sharing a phrase, actor or date alone
leaves occurrences distinct.

`recorded_at_unix_nanos` records when the account entered the substrate.
Optional `said_at_unix_nanos` records when the source described the event.
Event time separately represents when the event occurred. A resolved event
time carries an interval, precision and basis. The basis is a declared source
timestamp or a uniquely supported source expression with a cited anchor and
the required timezone. Absent, ambiguous or contradictory times, and
expressions missing a required timezone or anchor, carry an explicit
unresolved reason. Record and said times cannot substitute for unresolved
event time. These occurrence records coexist with the authored Event
statement kind and its point-time `event_at` field.

Resolved intervals are half-open, with `start_unix_nanos < end_unix_nanos`.
Intervals `a` and `b` overlap when `a.start < b.end` and `b.start < a.end`.
Adjacent intervals and unresolved times are outside resolved-window matches.

Explicit event queries use a tagged distinct key, either `EventId` or
`FactObjectKey`. Value projection uses the same typed equality and stable
ordering as canonical fact objects. Event IDs and object values occupy
separate key variants. A projected key has authorized live source witnesses,
deduplicated by `(memory, start, end)`. A value shared by an intersection
must have a witness from each operand. The [wire result](../04_wire_protocol/05_frame_layouts.md#39-recall_resp-0xa1)
reports bounded samples, with an exact count only when the scan completes.
