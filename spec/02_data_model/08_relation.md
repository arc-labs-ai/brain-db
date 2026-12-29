# 02.08 Relation

A **relation** is an edge between two entities. An assertion projects a declared relation through an active schema declaration, or a `brain:related_to` relation labelled with the role its target fills and the canonical predicate it states. Every relation carries its relation type, properties, validity bounds, the assertion's qualification and the evidence behind it.

Relations express the graph structure of the data model. They are distinct in meaning from the Memory-to-Memory episodic edges (CAUSED, FOLLOWED_BY, …) defined in [`./05_edges.md`](./05_edges.md).

| Memory-to-Memory edges ([`05_edges.md`](05_edges.md)) | Entity-to-Entity relations |
|---|---|
| Connect Memory ↔ Memory | Connect Entity ↔ Entity |
| Eight fixed built-in kinds | Declared relation types, or `brain:related_to` labelled with role and predicate |
| No per-edge validity or supersession | Typed edges can carry validity, supersession and cardinality |
| Used for episodic chaining | Directly readable and used for graph traversal when eligible |

A relation's `(from, type, to)` triple is a row in the shared edge table pair under `EdgeKindRef::Typed(RelationTypeId)`, mirrored for a symmetric relation. Relation metadata lives in its sidecar.

Direct relation writes can also carry an open label on `brain:related_to`.
The label retains the author's text and definition and is directed: the row
keeps the caller's endpoint order, evidence and relation ID. Two such edges
with different labels can connect the same endpoints.

## Assertion projections

An assertion links every pair of its distinct grounded entity fillers, in any
role or circumstance: `subject`, `object`, `recipient`, `participant`,
`origin`, `destination`, a labelled qualifier that names a role the entity
plays (such as `organization` or `affiliation`), and the `location`
circumstance. The subject is one endpoint among them, not the source of every
link: two fillers that are neither subject are linked to each other as well.
Each link carries both endpoints' roles: their participant slot and, when one
names it, the qualifier's label or the bound schema role. Links are distinct
per pair of roles and entities, and an entity is never linked to itself.
`content` (a proposition), `about` (unstructured topics), time, reason, manner,
condition and quantity link nothing. A known entity merely named inside the
fact's quote (a `referent` qualifier admission adds for it) is recorded as an
entity mention of the memory and links nothing: "The CEO of Fabrikam resigned"
mentions Fabrikam without relating the CEO to it. Literal and unresolved
fillers, times and quantities remain in the assertion.

Every link of a non-nested assertion projects one typed relation. A declared
predicate's relation type governs the pair its ordered endpoint roles bind, in
the schema's direction. Every other pair projects the relation type of the
fact's predicate sense, labelled with the predicate surface, definition and
both endpoints' roles. The statement is
independent of the links: an entity subject projects one statement whose
value is the value the assertion states for its subject: its `destination` (where a
transition ends), else its `object`, else its `recipient` or `participant`,
else its first stated quantity, else a time it fills as a value (a qualifier
time, "moves to 10:00" → `T10:00`); only when it states none of these is the
value the time it cites (its normalized value when resolved, otherwise the
cited words), and an assertion citing no time projects no statement. An
`origin` is where a transition started and is never the value (a quantity reads as its cited text); an assertion that sets a
`property` files its statement under the space's property predicate (see
[statement](07_statement.md)). The label's `predicate` is that canonical
predicate: the declared predicate, else the property predicate when the
assertion sets `property`, else the space's open predicate for the sense.

- Chat "Mia moved from Lima to Quito" → Mia→Lima (`subject`, `origin`),
  Mia→Quito (`subject`, `destination`) and Lima→Quito (`origin`,
  `destination`).
- Email "Ana is the lead at Vega" → Ana→Vega (`subject`, `qualifier`
  `organization`) beside the statement with object "the lead".
- Ticket "Kai assigned INC-7 to Lee in the billing service" →
  Kai→INC-7, Kai→Lee, Kai→billing service, INC-7→Lee, INC-7→billing service
  and Lee→billing service, each with its two roles (`subject`, `object`,
  `recipient`, `location`).

**Direction.** A pair link is directed from the filler of the earlier
structural slot (`subject`, `object`, `recipient`, `participant`, `origin`,
`destination`, qualifiers, then circumstances), and between fillers of one
slot from the one stated first, to the other: it is listed from its source and
arrives at its target, and traversal follows it only that way. A link whose
target role is `participant` (a co-participant: "Leah works there with Tom")
reads the same from either side and is symmetric: listed from both endpoints,
traversed either way, stored in the direction the fact was stated. A
`brain:related_to` relation without a label is a generic association and is
symmetric; an authored label is directed.

**One relation per fact.** Two projected edges with the same endpoints, the
same canonical predicate, the same role and the same qualification are one
relation whatever surface words stated them; a symmetric edge also matches
with its endpoints exchanged. A later memory that asserts it adds its evidence
to the existing relation. Sensor logs "T-4 is in hall C", "T-4 sits in hall C"
and "T-4 is located in hall C", each stating the property `location`, give one
relation evidenced by three memories. A different predicate or role between
the same endpoints is a different relation.

**A verb outranks a circumstance.** Among the edges one memory projects for a
pair, a circumstance edge (such as `location`) or a generic association
(`related_to` by its base form, whatever definition the composer gave it) is
not projected when a verb edge joins the same pair in the same polarity: it
only restates that the two are joined. Ops "Inês works at Hospital Santa
Maria" beside her shift's `location` there gives one relation, `work at`. A
denied verb does not hide an affirmed circumstance.

**One owner.** A projected relation carries the validity of the statement its
assertion projects: a state holds over its resolved time, a stated property
value holds from when it was stated (its cited time or reference instant)
until replaced, and an event has no validity window.

**Evidence.** Every relation read — list rows, RELATION_GET, traversal steps
and graph exports — names the memories behind the relation (`count`) and the
first sources, each memory with the assertion of it that projected the
relation. Withdrawing a fact drops its memory's evidence from each relation no
other assertion of that memory still projects; a relation left without
evidence is tombstoned.

An invalid declared binding can fall back to an open assertion with an
admission diagnostic, then project using its grounded structural slots.
Nested and unstructured assertions retain their text and evidence and produce
no standalone fact edge.

Each assertion-derived edge belongs to the source assertion's exact
`(namespace, space)` and carries its origin, including the assertion generation.
Publication, replacement and withdrawal follow the assertion set in the owner
transaction. An edge label alone does not identify its origin.

## Typed relation schema

```rust
struct Relation {
    id: RelationId,                  // UUIDv7
    relation_type: RelationTypeId,

    // Owner scope — stamped from the caller's authenticated (namespace, space)
    namespace_id: NamespaceId,       // owning tenant; 0 = reserved `brain` system namespace
    space_id: SpaceId,               // owning agent

    from_entity: EntityId,
    to_entity: EntityId,
    polarity: Polarity,
    modality: Modality,

    // Properties: typed key-value, schema-enforced per relation_type
    properties: BTreeMap<String, Value>,

    // Provenance
    evidence: Vec<MemoryId>,
    extractor_id: ExtractorId,
    extracted_at: u64,
    confidence: f32,

    // Validity
    valid_from: Option<u64>,
    valid_to: Option<u64>,

    // Versioning
    version: u32,
    superseded_by: Option<RelationId>,

    // Status
    tombstoned: bool,
    tombstoned_at: Option<u64>,
}
```

Assertion-derived edges preserve `polarity`, `modality` and `recurrence`.
A denied fact that an affirmed fact of the same memory replaces (`corrects`,
`instead_of`) about the same subject denies only the value it replaces: it
projects no edge in a role whose filler the replacing fact also holds ("the
landlord accepts 30 days notice from the tenant instead of 60" never denies
that the landlord accepts notice from the tenant). A replaced subject and a
plain denial keep every edge of the fact, negative.
An explicitly authored relation starts positive, actual and single.
`extracted_at` records extraction for audit. Any derived validity comes from
the assertion's cited time bounds.

## Relation type declaration

```
define relation_type managed_by {
    from: Person
    to: Person
    properties {
        team:          text optional
        started_on:    date optional
    }
    cardinality: many-to-one         // each Person reports to at most one Person
    symmetric: false
}

define relation_type discussed_with {
    from: Person
    to: Person
    properties {
        topic:         text optional
        outcome:       enum[positive, neutral, negative] optional
    }
    cardinality: many-to-many
    symmetric: true                  // A discussed_with B ⇔ B discussed_with A
}

define relation_type owns {
    from: Person
    to: Project
    properties {}
    cardinality: many-to-many
    symmetric: false
}
```

**Owner scope (`namespace_id` + `space_id`).** Every relation is owned by exactly one `(namespace, space)` tenant pair, carried on the relation sidecar and stamped from the caller's authenticated scope at create time (fail-closed by construction). This owner namespace is **distinct** from the qname namespace of `relation_type` — a relation owned by `acme` may use a `brain:`-namespaced type. The reserved `brain` system namespace (id `0`) owns only seeded rows and is never a valid owner of user-written relations.

For derived relations, the effective system and user schema supplies the
canonical predicate, ordered role shape, and relation projection. Admission
resolves declared aliases and inverses to the canonical predicate and its
role order. The predicate's `relation` declaration names the relation type
and maps `from_role` and `to_role` to the two endpoints. Both roles must bind
entities of the declared types. Directional rows preserve that mapping.
Only a declaration with `symmetric: true` uses the entity-ID ordering below.

Properties:
- **`from`, `to`**: entity type constraints. Enforced on write.
- **`properties`**: typed schema, like entity attributes.
- **`cardinality`**: `one-to-one`, `one-to-many`, `many-to-one`, `many-to-many`. Affects supersession rules (see below).
- **`symmetric`**: if true, queries for either direction return the relation. Stored once but indexed both ways.

## Cardinality and supersession

For `many-to-one` (each Person reports to at most one Person):

When a new `managed_by` is asserted for Priya:
- If Priya has no current `managed_by`: just create.
- If Priya has a current `managed_by` to someone else: supersede the old one. New one's `supersedes` points to old; old's `superseded_by` and `valid_to` are set.

For `many-to-many`: no automatic supersession. Multiple concurrent `discussed_with` relations between the same pair are valid (and may have different `topic` properties).

For `one-to-one`: most restrictive; supersession runs both ways.

### Relation type origin

Every interned relation type carries a `RelationTypeOrigin` tag. Assertion
admission uses the `SchemaDeclared` type in the active schema. The implicit
origin below is specific to explicit writes in a schemaless scope.

```rust
enum RelationTypeOrigin {
    SchemaDeclared { version: u32 },           // declared in the schema DSL
    ImplicitFromWrite { first_seen_lsn: u64 }, // interned on first RELATION_CREATE in open-vocabulary mode
}
```

- `SchemaDeclared`: `from` / `to` type constraints, properties, and `cardinality` are enforced on write. Violations produce `CardinalityViolation` (0x0065) or the appropriate type-mismatch error; unknown qnames produce `RelationTypeNotInSchema` (0x004C) in strict mode.
- `ImplicitFromWrite`: the relation type was interned the first time a `RELATION_CREATE` named it in a scope with no active schema. Implicit types default to `cardinality: many-to-many`, have no `from` / `to` constraints, and never auto-supersede. `CardinalityViolation` is never raised for an implicit type.

When a later `SCHEMA_UPLOAD` declares a relation type whose qname already exists with `ImplicitFromWrite`, the existing `RelationTypeId` is preserved and the origin flips to `SchemaDeclared{version}`. Previously written edges keep their stored ids.

## Storage and indexes

Two tables carry a relation, plus the shared edge pair that is its directional index.

| Table | Key | Purpose |
|---|---|---|
| `relation_metadata` | `RelationId` | The sidecar: `from`, `to`, `relation_type_id`, polarity, modality, confidence, validity window, supersession chain, evidence pointers, tombstone state, property blob. Primary lookup — `relation_get(id)` reconstructs a whole `Relation` without scanning the edge table. |
| `relation_by_evidence` | `(namespace_id, space_id, memory_id, relation_id)` | Reverse: which relations cite this memory? Read by the FORGET cascade. |
| `edges` | `(from, Typed(type), to, RelationId)` | Outgoing: all relations out of an entity, or out of it with one type, as a prefix scan. |
| `edges_reverse` | `(to, Typed(type), from, RelationId)` | Incoming: the same, from the other endpoint. Carries the full row rather than a pointer, so an incoming scan is one contiguous read. |

The `RelationId` in the key position is the disambiguator. Without it, two relations of one type between the same pair would collide on the key; with it, each keeps its own identity while `edges[(from, *, *)]` and `edges[(from, Typed(t), *)]` stay cheap prefix scans.

There are no separate `relations`, `relations_by_from` or `relations_by_to` tables, and no `relations_by_type` index: a scan of every relation of one type is not a single-prefix read, because the label sits after the `from` endpoint in the key.

For symmetric relations: stored once, under a deterministic from/to ordering by `EntityId` byte order. The automatic mirroring the edge store performs for symmetric *built-in* kinds does **not** apply to typed relations — their symmetry is a sidecar property, handled at the relation-ops layer, which walks the canonicalised endpoint pair.

## Graph queries

Direct detail, directional lists and graph exports retain the qualifiers of
each matching row in the authorized exact space. Type and lifecycle filters
still apply. Default traversal and recall graph votes require positive polarity
and actual modality for either recurrence value. The passage of time leaves
the modality of a scheduled relation unchanged.

Common graph expansion patterns use the eligible relation set:

```
# Outgoing: "Who does Priya manage?"
relations WHERE from = priya AND type = manages
  → set of to-entities

# Incoming: "Who manages Priya?"
relations WHERE to = priya AND type = manages
  → set of from-entities

# Hop-2: "Who manages anyone Priya works with?"
hop1 = relations WHERE from = priya AND type = works_with
        → coworkers
hop2 = relations WHERE to ∈ coworkers AND type = manages
        → managers of coworkers

# Cycle-safe traversal: "Anyone in Priya's reporting chain (up or down) up to 3 hops"
BFS from priya through managed_by, depth ≤ 3, cycle detection via visited set.
```

The planner enforces a depth bound (default 3) on traversals to prevent runaway queries. Configurable per-query, capped server-side.

## Hop performance

For 1-2 hop queries with indexed `from`/`to`, performance is comparable to SQL joins (O(log N) per hop seek + adjacency scan). For deeper hops, performance degrades; users should structure queries to bound branching factor.

Brain is not building a specialized graph traversal engine. For workloads requiring deep, frequent traversals, the user should denormalize (e.g., precompute "manager_chain" with a worker).

## Symmetric relations overview

Stored once. The chosen direction is `from < to` byte-wise on EntityId.

Reads from either direction work because the forward and reverse edge tables both carry the relation. For a query "find all `discussed_with` involving Priya," the planner unions:
- the forward table at `(priya, Typed(discussed_with), *)`
- the reverse table at `(priya, Typed(discussed_with), *)`

(After deduplication: Priya may be the canonical `from` of one relation and the canonical `to` of another.)

## Relation vs Statement: when to use which

This is the most common modeling question for users. Guidance:

| Use Relation when... | Use Statement when... |
|---|---|
| Connecting two entities | One entity has a property/claim |
| Graph traversal queries are common | Filter-by-subject queries are common |
| Cardinality matters | Cardinality doesn't matter |
| Bidirectional reads are useful | Unidirectional reads suffice |
| The edge has a generic slot/sense label or its own type identity | The predicate describes the claim about its subject |

Concrete examples:

- "(Priya, manages, Bob)" → **Relation** (manages, from=priya, to=bob). Bidirectional, cardinality important.
- "(Priya, has_email, priya@example.com)" → **Statement (Fact)**. Email is not an entity; cardinality is uninteresting.
- "(Priya, prefers, async_meetings)" → **Statement (Preference)**. Object is a concept, not a tracked entity.
- "(Priya, member_of, EngineeringTeam)" → **Relation** if EngineeringTeam is tracked as an entity; else **Fact**.

The schema designer makes the call when declaring the schema. Wrong calls are not catastrophic — both are queryable, just with different ergonomics.

## Operations

- `CREATE_RELATION(from, to, type, properties)` — write.
- `RELATION_GET(id)` — detail with stored qualifiers.
- `LIST_RELATIONS_FROM(entity, type?, valid_at?)` — qualified outgoing rows.
- `LIST_RELATIONS_TO(entity, type?, valid_at?)` — qualified incoming rows.
- `TRAVERSE(start, types, depth, direction)` — breadth-first expansion over eligible relations.
- `SUPERSEDE_RELATION(old, new)` — version chain.
- `TOMBSTONE_RELATION(id)` — soft delete.

Wire-level opcodes are detailed in [`../04_wire_protocol/`](../04_wire_protocol/00_purpose.md).

## Cardinality detail

How a relation type's `cardinality` declaration drives the auto-supersession behaviour of `RELATION_CREATE`. Mirrors the statement-side treatment of Preference auto-supersession; relations generalise the pattern over four cardinality variants.

Cross-references:
- §"Relation type declaration" + §"Cardinality and supersession" above — variants + intent.
- [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md) §3 — index updates per supersession.
- [`./07_statement.md`](./07_statement.md) §"Statement supersession" — value-side supersession precedent.

### The four variants

```rust
#[repr(u8)]
pub enum Cardinality {
    OneToOne = 0,
    OneToMany = 1,
    ManyToOne = 2,
    ManyToMany = 3,
}
```

The DSL spells these `one-to-one`, `one-to-many`, `many-to-one`, `many-to-many`, and the validator refuses `symmetric: true` on either of the middle two — they are asymmetric by definition ([`../03_schema/03_validator.md`](../03_schema/03_validator.md) §2.5).

Cardinality is declared on the `RelationType`, not on individual relations. All `Relation` rows of a given type share the cardinality of their type.

| Variant | Constraint | Example |
|---|---|---|
| `OneToOne` | At most one current relation of this type touching either `from` OR `to`. | `married_to` (symmetric); `holds_seat_X` (asymmetric, X is unique). |
| `OneToMany` | At most one current relation of this type touching the `to` side. Many `from` allowed. | `employed_by` (a Person can have at most one employer per period, but a company can employ many). |
| `ManyToOne` | At most one current relation of this type touching the `from` side. Many `to` allowed. | `managed_by` (each Person reports to at most one Person; one Person can have many reports). |
| `ManyToMany` | No cardinality constraint. | `discussed_with`, `attended`. |

"Touching" means the entity appears as either `from` or `to`, considering the canonical ordering for symmetric relations (see §"Symmetric storage and indexing" below).

### Auto-supersession rules

`relation_create(wtxn, &Relation, now)` runs this check **before** the insert. The check is read-only first; if it finds a conflicting current relation, it delegates to `relation_supersede` inside the same redb txn.

```text
For new relation N with relation_type T, cardinality C:
    matches = []

    if C in {OneToMany, ManyToMany}:
        // No constraint on the from side.
    if C in {OneToOne, ManyToOne}:
        // Constraint: at most one current relation from N.from.
        matches += relation_lookup_current_from(rtxn, N.from, T)

    if C in {OneToMany, OneToOne}:
        // Constraint: at most one current relation to N.to.
        matches += relation_lookup_current_to(rtxn, N.to, T)

    matches = dedupe(matches)

    if matches.is_empty():
        // No prior current — just insert N.
        insert_new_relation(wtxn, N)
        return Ok(N.id)

    if matches.len() == 1:
        // Auto-supersede the single prior current.
        old = matches[0]
        return relation_supersede(wtxn, old.id, N, now)

    // matches.len() > 1: cardinality is somehow already violated on
    // disk. This is a caller / extractor bug; surface to operator
    // via the same `Conflict` path as a manual supersede.
    return Err(StorageInvariantViolated)
```

Symmetric relations canonicalise `from / to` before the lookup (see §"Symmetric storage and indexing" below); the cardinality check therefore considers the canonical direction only.

### Per-variant write paths

#### `ManyToMany`

Common case. No lookup; new relation inserts cleanly. Two existing `discussed_with(A, B)` relations with different `topic` properties coexist as concurrent current relations.

#### `ManyToOne`

Common case for "Person → Person" hierarchies (`managed_by`, `managed_by`). Auto-supersedes the prior `(from, type)` current relation. Old's `superseded_by` and `valid_to` set per the statement-side supersession contract.

#### `OneToMany`

Symmetric variant of `ManyToOne` (constraint flipped to the `to` side). Less common; example: an `employed_by(Person, Company)` where a Person can be employed by at most one Company at a time.

#### `OneToOne`

Most restrictive. Both directions hold simultaneously. If either `(from, type)` or `(to, type)` is currently held by an existing relation, supersede happens. If **both** are held by different relations (e.g., A married_to B and C married_to D, now asserting A married_to D), the create errors with `INVALID_ARGUMENT` — two-sided supersession is intentionally not auto-resolved (it suggests the schema is mis-modeled or the extractor is confused).

### Cardinality and symmetric relations

When `symmetric = true`, the cardinality applies after canonicalisation. For `OneToOne + symmetric` (the `married_to` shape):

- Canonical relation stores `(canonical_from, canonical_to)` with `from < to`.
- The lookup "is canonical_from already in a current marriage?" prefix-scans the forward and reverse tables at `(canonical_from, Typed(type), *)`.
- Same for `canonical_to`.
- Current-ness is **not** in the key: each hit's sidecar is read, and `is_current` there is the derived answer to `!tombstoned && superseded_by.is_none()`.

If either lookup finds a current relation, that's the one to supersede. The query unions the two tables per §"Symmetric storage and indexing" below.

### Explicit supersession

`RELATION_SUPERSEDE` (opcode `0x0152`) handles the case where the caller explicitly chains a new relation onto a known prior. Same chain mechanics as the statement-side supersession contract (version, supersedes back-pointer, `valid_to` inheritance). The cardinality check is **not** re-run on explicit supersede — the caller has named the prior id explicitly, so Brain trusts the call.

### Tombstone and cardinality

Tombstoning a relation sets its sidecar's `tombstoned` flag, which makes the derived `is_current` byte 0. The slot it was "occupying" for cardinality purposes becomes free: a subsequent `RELATION_CREATE` of the same `(from, type)` finds no current relation and no longer triggers auto-supersede. The edge rows themselves stay — the cardinality gate reads liveness from the sidecar, not from the edge key.

### Entity merge and cardinality

An entity merge re-routes the merged entity's relations onto the survivor, which can leave a single-valued slot holding a current relation of each entity. The merge settles every such slot in its own transaction: it keeps one current member per slot and takes every other member off the slot, superseded by the kept one, so no slot is left holding two. The ranking, and how an unmerge restores a settled relation, are in [`06_entity_lifecycle.md`](06_entity_lifecycle.md#settling-doubled-relation-slots) §"Settling doubled relation slots".

### Cardinality tests

Unit tests cover:

- ManyToMany: two creates → both current.
- ManyToOne: second create auto-supersedes first; chain length 2.
- OneToMany: same but inverted.
- OneToOne: same-side supersede works; two-sided conflict errors.
- Symmetric ManyToMany: canonicalisation kicks in; both index sides see the relation.
- Symmetric OneToOne: marriage scenario.
- Tombstone frees the slot.
- Retombstone is a no-op.

## Symmetric storage and indexing

Storage + read semantics for relations whose `RelationType` declares `symmetric = true`. Symmetric relations express edges where the direction doesn't carry meaning (`discussed_with`, `collaborated_with`, `married_to`).

Cross-references:
- §"Symmetric relations overview" above.
- [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md) §1 — index layout symmetric relations are projected through.
- §"Cardinality and symmetric relations" above — cardinality interaction with canonicalisation.

### The problem

Without symmetry, "A discussed_with B" and "B discussed_with A" would store two relations for the same conceptual edge. That's:

- Wasted storage.
- A consistency hazard (one tombstoned, the other not).
- Ambiguous for cardinality (`OneToOne` would gate on both rows).

Symmetric relations resolve this by storing **once** in canonical form, and indexing such that reads work regardless of which side the caller queries.

### Canonical form

The canonical direction is `from < to` byte-wise on `EntityId`.

```text
canonical_from = min(caller_from, caller_to)
canonical_to   = max(caller_from, caller_to)
```

`relation_create` for a symmetric relation:

1. Reads `relation_type.is_symmetric`. A labelled `brain:related_to` edge is
   symmetric only when its label is (a `participant` role); every other label
   is directed and stored as written.
2. If symmetric, unlabelled and `caller_from > caller_to`: swap before insert.
   A symmetric labelled edge keeps the direction its fact was stated in.
3. Persists the endpoints in the primary row + both directional indexes.

The original caller-supplied direction is lost. Wire responses report the canonical direction (clients aware of symmetry don't care about which side was "from").

### Indexing under symmetry

The relation appears in **both** directional indexes:

```text
EDGES_TABLE.insert(
    (canonical_from, Typed(relation_type_id), canonical_to, relation_id),
    edge_data,
)
EDGES_REVERSE_TABLE.insert(
    (canonical_to, Typed(relation_type_id), canonical_from, relation_id),
    edge_data,
)
```

Every relation, symmetric or not, is written to both tables — that is how the forward and reverse scans work for any edge. What symmetry changes is not *whether* both are written but *which* direction is canonical: for a symmetric type the endpoints are ordered before the write, so the same logical edge always lands on the same key however the caller named it.

This means `relation_list_from(entity, type, current_only)` returns all symmetric relations involving `entity` even when `entity` is the canonical `to`. Same for `list_to`. The dual-index population is what makes "find all `discussed_with` involving Priya" a single lookup regardless of which side Priya was on.

### Reading both sides

For a query that explicitly wants "all symmetric relations of type T involving entity X", the planner unions:

```text
results = []
results += relation_list_from(rtxn, X, T, current_only)
// If T is symmetric, results already contains both directions;
// no second index call needed. The relation is in BOTH
// directional indexes for its canonical endpoints, and X matches
// either canonical_from or canonical_to.
//
// If T is asymmetric, list_from only returns relations where
// X == from. Callers wanting both sides separately call
// list_to as well.

if !relation_type.is_symmetric:
    results += relation_list_to(rtxn, X, T, current_only)
results = dedupe(results)  // for symmetric, dedupe is required
                            // because list_from already returned
                            // the relation; list_to would too.
```

Implementation: `relation_list_from / _to` handle the union + dedup internally when the `RelationType` is loaded and `is_symmetric` is true, so callers don't need to know.

### Cardinality interaction (symmetric)

The cardinality lookups operate on the canonical direction. A `OneToOne + symmetric` relation type means the canonical_from and canonical_to BOTH can only have one current relation of this type.

### Asymmetry verifier

The invariant a sweeper would check is:

```text
For each symmetric relation R:
    assert R.from < R.to                     // canonical order
    assert R appears in the forward table at
        (R.from, Typed(R.type), R.to, R.id)
    and in the reverse table at
        (R.to, Typed(R.type), R.from, R.id)
```

A violation would mean a write-path bug. **No such sweeper exists.** Brain ships the write path that maintains the invariant and nothing that audits it; the check above is the shape one would take, not a job that runs.

### Wire-layer semantics

`RelationView` reports the **canonical** direction in `from / to` plus a `flags & 1 == 1` bit indicating symmetry. Clients handle this transparently — `RelationHandle::other_side(known_endpoint)` returns the opposite end without the caller caring about canonicalisation.

### Cross-shard considerations (symmetric)

Brain ships single-node: every relation and both its index entries live on one shard, and the canonicalised pair is never split. A multi-shard deployment would have to place the reverse entry on the `canonical_to` endpoint's shard, making it a cross-shard write — that is the design for a cluster, **not shipped**, and not behaviour a deployment exhibits.

### Symmetric tests

This section verifies:

- Symmetric create with `caller_from > caller_to` canonicalises internally; row stored with `from < to`.
- Symmetric ManyToMany: query from either side returns the relation; counts dedupe.
- Symmetric OneToOne: canonical-side cardinality enforced consistently.
- Asymmetric relations stored verbatim; per-direction index queries return only matching side.

## Evidence

How a relation references the memories it was derived from. Simpler than statement evidence — flat `Vec<MemoryId>` only, no per-entry metadata, no overflow.

Cross-references:
- §"Schema" above — `evidence: Vec<MemoryId>`.
- [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md) §1.4 — reverse-index table.
- [`./07_statement.md`](./07_statement.md) §"Evidence" — statement evidence model.

### The model

```rust
struct Relation {
    // ...
    pub evidence_inline: Vec<MemoryId>,  // flat list
    // ...
}
```

No per-entry confidence. No per-entry timestamp. No overflow row. A relation cites the memories that support it; relevance + recency are properties of the relation itself, not of individual evidence entries.

The relation's overall `confidence` (top-level f32) reflects the caller's certainty across all evidence, computed externally (extractor combines source confidences).

### Why simpler than statements

Statements carry per-entry metadata because:

- Multiple extractors may contribute independent evidence for the same Fact / Preference / Event over time.
- The noisy-OR aggregation needs per-entry confidences.

Relations are typically single-extraction:

- One extractor sees "Priya manages Bob" in a memory and creates the relation.
- Subsequent extractions trigger supersede (a new version), not evidence accumulation on the existing row.
- Confidence comes from the relation type's extraction precision, not from aggregated votes.

If a relation gains more support over time, the typical pattern is:

- Existing relation continues to be the current version.
- New extractions of the same `(from, type, to)` are dropped at the cardinality / dedup gate (ManyToMany may store duplicates, but the schema designer typically uses a different cardinality for reinforced edges).

If per-entry metadata becomes load-bearing later, the wire shape + storage shape evolve to the statement-style overflow path. Brain ships the flat shape.

### Evidence cap

`evidence_inline` is uncapped at the storage layer and bounded at the wire layer, where `RelationCreateRequest.evidence` is a `Vec<[u8; 16]>` carrying a small set — realistic relation evidence is at most a handful of memories. A caller with more splits the creation into supersession steps, each gaining a few more entries.

The redb row stores all entries verbatim; the reverse index writes one row per entry. There is **no relation-side overflow table**: statements have `evidence_overflow` for the high-degree case, and relations deliberately do not, because the flat list is not expected to reach a size the row cannot hold.

### Reverse index population

For every memory in `evidence_inline`, `relation_create` writes:

```text
RELATION_BY_EVIDENCE_TABLE.insert(
    (namespace_id, space_id, mem_id, relation_id),
    (),
)
```

The key carries the `(namespace, space)` scope prefix, so one tenant's
evidence scan physically cannot walk into another's rows.

`relation_supersede` follows the same pattern for the new relation; the old row's reverse-index entries are **preserved** (the old relation still cites those memories).

`relation_tombstone` preserves reverse-index entries as well — audit / FORGET-cascade queries need them.

### FORGET cascade (relations)

When a memory is forgotten (the `FORGET` op runs), the FORGET cascade worker queries `relation_by_evidence` at `(namespace, space, mem, *)` and finds every relation citing it.

For each affected relation:

```text
if relation.tombstoned:
    // Already gone; FORGET removes the reverse index entry only.
    delete relation_by_evidence row
    continue

remaining_evidence = relation.evidence_inline.filter(|m| m != forgotten_mem)
if remaining_evidence.is_empty():
    // No evidence left → relation has no support.
    // Tombstone the relation with reason = SourceMemoryForgotten.
    relation_tombstone(wtxn, relation.id, now)
else:
    // Some evidence remains; rewrite the relation with reduced list.
    relation.evidence_inline = remaining_evidence
    rewrite relation.

delete relation_by_evidence row for (forgotten_mem, relation_id)
```

The cascade runs in a single redb txn per shard. Brain ships single-node, so a relation and the memory it cites are always on the same shard; cross-shard routing is design for a cluster and **not shipped**.

The cascade is **wired and shipped**. The `forget_cascade` worker walks the evidence reverse index for the forgotten memory and applies exactly the rule above in the same pass that handles statements: it tombstones relations whose sole evidence was that memory and drops the evidence entry from multi-evidence ones, reporting both counts (`relations_tombstoned`, `relations_evidence_dropped`) on completion. See [`09_composition.md`](09_composition.md) Rule 3.

### Auto-tombstone discretion

"No evidence remaining → tombstone" is the rule, not a default: there is no configuration key that turns it off and no conservative mode that keeps the relation as a low-confidence claim. A relation whose every supporting memory is gone is tombstoned, and the tombstone's own grace window is where an operator intervenes if the forget was a mistake.

### Relation evidence tests

This section verifies:

- Reverse index populated on create.
- Reverse index preserved through supersede.
- Reverse index preserved through tombstone.
- FORGET cascade with all-evidence-gone → relation tombstoned.
- FORGET cascade with partial evidence → row rewrites with reduced list, `valid_to_unix_nanos` unchanged.
- The cascade covers relations in the same pass as statements, and reports the tombstoned and evidence-dropped counts.

## Exact-space relationship search records

The assertion's text and source span remain available to retrieval alongside
its structured projections. Relation-backed evidence retains the edge's
assertion origin and qualification. Recall applies its claim evidence checks
and default graph-vote eligibility. FORGET withdraws the corresponding
records with their source. Replay restores the projections from the stored
assertion generation.
