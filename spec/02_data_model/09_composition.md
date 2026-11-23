# 02.09 Composition

> **TL;DR.** How Brain's four record types compose: Memories are authoritative; Statements and Relations are derived and cite Memories as evidence; Entities are identity anchors that persist independently of their statements. The graph storage uses a property-graph model (typed nodes and edges with direct property attachment), not RDF triples — every Statement carries 8+ metadata fields, and operational query patterns map naturally onto property graphs.

This file specifies how the four record types interact and why Brain uses a property-graph model over RDF triples for the typed graph.

## The fundamental invariant

> Every Statement and every Relation has provenance traceable to one or more Memories. Memories are always authoritative; derived data (Statements, Relations) can always be recomputed.

This invariant drives the rules below.

## Rule 1: Memories never reference statements

A Memory does not have a field linking to its derived statements. Direction is one-way: Statements point to evidence Memories, not the other way around.

Reason: Memories are authoritative. Statements are derived. Letting Memories reference Statements would couple the authoritative layer to a layer that may be regenerated. The reverse coupling (Statement → Memory) is fine because Statements are disposable.

To query "what statements were derived from this memory?", Brain maintains the `statements_by_evidence` reverse index, keyed `(namespace, space, memory_id, statement_id)` and written as each statement is. The index is a derived structure; it can be rebuilt from the statements.

## Rule 2: Entities can exist without statements

An Entity is created when first mentioned (by an extractor) and persists even if all statements about it are forgotten or invalidated. This is intentional:

- Entities are identity anchors. Removing them every time their last statement is removed creates churn.
- An Entity may be referenced by other Entities through Relations. Dropping Entities would require cascading through Relations.
- The cost of an "orphan" Entity is small: one row in the entity table. The cost of recreating it later (re-resolving aliases, re-generating embedding) is higher.

A background worker (entity garbage collection) can prune Entities with no inbound references after a grace period, 30 days by default. It is **off by default** — an operator opts in — and its cadence is daily. It only ever sets the tombstone flag and writes an audit row; physical reclamation rides the standard tombstone-grace-then-reclaim flow, and an inbound reference landing during grace clears the tombstone through the entity-ops layer. Each sweep collects candidates under a read transaction, then re-verifies each one is still orphaned and still past grace while holding the writer lock, so an inbound write that landed between the two phases is caught.

## Rule 3: FORGET on a Memory triggers re-derivation

When a user forgets a Memory:

1. **Soft FORGET (tombstone)**:
   - The Memory is marked tombstoned (see §13 of [`02_memory.md`](02_memory.md)).
   - Statements with this Memory in their `evidence` list are flagged for re-derivation.
   - The re-derivation worker decides: with this evidence removed, does the Statement still hold? If yes (other evidence remains), update confidence. If no, supersede with `superseded_by = null`.

2. **Hard FORGET (purge)**:
   - The Memory's vector and text are zeroed.
   - Statements with this Memory in their `evidence` list have the reference removed.
   - If a Statement loses *all* its evidence, it is supersedes-with-null, and the supersede record's evidence becomes the FORGET audit entry itself (so the chain stays auditable even without the original).

Brain's FORGET handler checks the evidence reverse index and queues the cascade.

The cascade is **shipped**, as the `forget_cascade` worker. The handler enqueues `(memory_id, mode)` onto the worker's queue post-commit; the worker walks `statements_by_evidence` at prefix `(memory_id, *)`, decides per-kind whether to re-derive against the surviving evidence or to supersede-with-null, and emits a `StatementsCascadedFromForget` subscription event when the cascade completes. It covers relations in the same pass: a relation whose sole evidence was the forgotten memory is tombstoned, and a multi-evidence relation just drops the evidence entry.

The cascade survives mid-flight crashes: the WAL preserves the original FORGET, and the worker's idempotency check (statements that already lost the evidence ref are skipped on re-run) handles re-enqueue on restart.

## Rule 4: Entities are deduplicated by canonical name + embedding

When an extractor mentions "Priya," the entity resolver runs a gauntlet of **nine lookup steps followed by a create step**, stopping at the first that answers. A Person surface first has any leading greeting or vocative stripped ("Hey Mel" → "Mel"), and the cleaned form is what flows through every step:

1. **Exact** — the normalized form in the canonical-name index.
2. **Alias** — the same form in the alias index, which is multi-valued; the smallest `EntityId` wins so the answer is stable across re-runs.
3. **Cross-type exact** — the same normalized name under a *different* entity type, taken only when exactly one such entity exists. Two differently-typed entities sharing a name are a genuine homograph and fall through.
4. **Trigram fuzzy** — trigram candidates scored by Jaccard.
5. **Token-containment coref** — a surface whose tokens are a strict subset of exactly one candidate's canonical name ("Niraj" → "Niraj Georgian").
6. **Diminutive coref** (Person only) — a single-token surface that is a strict prefix of exactly one candidate's first name ("Mel" → "Melanie").
7. **Retroactive nickname absorption** (Person only) — the mirror of step 6, for when the nickname was stored first.
8. **Embedding** — the surface embedded and searched in the entity HNSW against a cosine floor (`[extractors.resolver] embed_threshold`, default 0.78).
9. **Disambiguation** — a second opinion, LLM-backed and live. It is consulted in **both** directions: on an at-or-above-threshold hit, because a high cosine alone does not prove identity ("Japan" vs "Tokyo", both Places), and on a candidate in the ambiguous band.
10. **Create** — a new Entity.

Two guarantees worth knowing. Steps 4 through 7 only ever consider the trigram candidate set. And every string-matching step, plus the embedding auto-alias, **refuses to merge across differing digit runs**: `eval-0916` and `eval-0917`, `run 41` and `run 42` stay distinct however close they look.

The reported tier is coarser than the step list: `ResolutionTier::Fuzzy` is **never produced**, because the trigram step adds an alias and reports `Alias` — so `Alias` covers steps 2 and 4 through 7. See [`../11_extractors/03_resolver.md`](../11_extractors/03_resolver.md) for the full gauntlet and the tier mapping.

A candidate that lands in the partial-match band below the embedding floor is neither aliased nor dropped: the surface form is written as a fresh entity **and** a merge proposal linking it to the close candidate is queued, for the ambiguity-resolver worker to re-score as the index absorbs more aliases ([`06_entity_lifecycle.md`](06_entity_lifecycle.md) §"Ambiguity resolver worker").

If multiple matches: the extractor reports ambiguity. The Statement is still written, but the subject is a placeholder `EntityId` linked to a pending-resolution audit record. A background worker, possibly with LLM assistance, attempts to resolve. Until resolved, the Statement is queryable but not graph-joined.

## Rule 5: Cross-layer queries are first-class

The query engine supports queries that span all four record types:

- "Get the memories that supported this Fact" → Statement → evidence list → fetch Memories.
- "Find recent memories mentioning Priya" → Entity → mention index → Memories with timestamp filter.
- "Find statements about anyone who reports to Priya" → Entity (Priya) → Relations (reports_to, reverse) → Entities (subordinates) → Statements (subjects in subordinate set).

The planner ([12. Query Optimizer](../12_query_optimizer/00_purpose.md)) plans cross-layer queries by composing per-layer retrievers and joins.

### Rule 5a: Statements carry a four-timestamp record

Every Statement carries four timestamps, splitting object time (when the claim is true in the world) from record time (when Brain believed the claim):

| Field | Meaning |
|---|---|
| `valid_from_unix_nanos` | Object time start |
| `valid_to_unix_nanos` | Object time end |
| `extracted_at_unix_nanos` | Record time start |
| `record_invalidated_at_unix_nanos` | Record time end (Option; set on supersede) |

Object time answers "when was this true?"; record time answers "when did Brain believe this?". The split is what makes `as_of(record_time)` queries possible: "what did Brain believe about Priya's role on March 1st?" returns rows whose record window contains March 1st, even if those rows have since been superseded.

See [`07_statement.md`](07_statement.md) for the storage layout and [`../13_retrievers/05_retrieval_query.md`](../13_retrievers/05_retrieval_query.md) for the filter-chain integration.

## Rule 6: Schemas can evolve; data must be migratable

When a user changes the schema (adds a new entity type, adds a new predicate, modifies an extractor):

- Existing Entities and Statements are not invalidated.
- A `schema_version` field tracks which version of the schema each Statement was extracted under.
- A backfill re-runs the extractors over existing Memories; it is operator-triggered on the admin plane, not automatic on schema change. The new Statements carry the new `schema_version`. Statements extracted under a version whose predicate or relation type is not in the new active schema stay queryable and are flagged as outside it.
- Users can choose to keep stale statements (audit value), supersede them with new extractions, or hard-delete them.

This is detailed in [`../03_schema/`](../03_schema/00_purpose.md) and [`../10_metadata/`](../10_metadata/00_purpose.md) §Provenance.

## Rule 7: Brain can run without the typed graph

A user can deploy Brain and never declare a schema. In this case:

- ENCODE, RECALL, and the knowledge opcodes (STATEMENT_CREATE, RELATION_CREATE, STATEMENT_LIST) all accept traffic.
- The Entity, Statement, and Relation tables populate from writes against an open vocabulary — predicates and relation types are interned on first use with origin `ImplicitFromWrite`.
- The lexical (tantivy) index and statement HNSW are populated by the extractors as memories arrive.
- The query router runs in both modes — it is the default RECALL path for every deployment.

This is the open-vocabulary mode. It is a first-class deployment posture, not a degraded one.

When the user declares their first schema, extractors gain a typed vocabulary and may optionally trigger a backfill over existing memories. Declaring a schema activates **strict validation** for statements, relations, and predicate filters within that declaration scope — the space the schema was uploaded at, or the namespace base if it was uploaded there — unknown qnames produce `PredicateNotInSchema` / `RelationTypeNotInSchema`, and declared cardinalities are enforced. It does NOT activate retrieval; the retrieval pipeline (semantic + lexical + memory-edge graph) is already the default. What schema adds is typed entity-anchored graph traversal and predicate-vocabulary checking.

## What gets stored where: summary

| Data | Storage | Authoritative? |
|---|---|---|
| Raw memory text and vector | redb `texts` + `memory_vectors`, with the WAL behind them | Yes |
| Memory metadata (timestamps, space, session, kind, salience) | redb `memories` | Yes |
| Every edge — memory, mention and typed relation | redb `edges` + `edges_reverse` | Yes |
| Entity records | redb `entities` | Yes (declarative identity) |
| Entity embeddings (for resolution) | redb `entity_vectors` + the entity HNSW | Derived (recomputable from the entity table) |
| Entity resolution indexes | redb `entity_by_canonical_name`, `entity_aliases`, `entity_trigrams` | Derived (recomputable from the entity table) |
| Statement records | redb `statements` | Derived (recomputable from memories + schema) |
| Relation sidecar (confidence, validity, chain, properties) | redb `relation_metadata` | Derived (recomputable from memories + schema) |
| Memory → Statement reverse index | redb `statements_by_evidence` | Derived (written with each statement) |
| Memory → Relation reverse index | redb `relation_by_evidence` | Derived (written with each relation) |
| Memory ↔ Entity mention index | redb `entity_mentions` | Derived (maintained by the entity resolver) |
| BM25 statement index | tantivy | Derived (rebuildable from statements) |
| BM25 memory text index | tantivy | Derived (rebuildable from memories) |
| Extractor audit log | redb `extractor_audit` | Yes (operational truth) |

"Derived" means: in a disaster, this can be recomputed from the authoritative sources. The WAL covers the authoritative sources. The derived structures are checkpointed separately and rebuilt on demand.

## Property graph vs RDF triples

Brain's typed graph uses a **property-graph** model. Brain does not use RDF triples as the storage or query primitive.

### RDF in brief

RDF (Resource Description Framework) represents knowledge as triples: `(subject, predicate, object)`. To attach metadata to a triple — say, confidence, source, time — RDF uses *reification*: turning a triple into multiple triples about the original triple.

```
Original:
  (priya, prefers, async_meetings)

Reified to attach confidence=0.87:
  (s1, rdf:type, rdf:Statement)
  (s1, rdf:subject, priya)
  (s1, rdf:predicate, prefers)
  (s1, rdf:object, async_meetings)
  (s1, brain:confidence, 0.87)
```

One conceptual fact becomes five triples. Query patterns require joining the reified statement to its components. This compounds with every metadata field.

### Property graph in brief

A property graph represents knowledge as nodes and edges, both of which carry typed key-value properties directly.

```
Node: priya (id=entity_42, type=Person, name="Priya Patel", ...)
Node: async_meetings (id=entity_99, type=MeetingStyle, ...)
Edge: (entity_42) -[prefers {confidence: 0.87, evidence: [m1, m2],
                              valid_from: 2025-03-01}]-> (entity_99)
```

One conceptual fact is one edge with properties. Queries access properties directly: `MATCH (p)-[r:prefers]->(o) WHERE r.confidence > 0.7`.

### Why property graph wins for Brain's use case

**1. Every statement has metadata.** In the typed graph, every Fact/Preference/Event carries:

- `confidence` (float)
- `evidence` (list of MemoryIds)
- `extractor_id` (the extractor that produced it)
- `extracted_at`, `record_invalidated_at` (record time, per §5a)
- `valid_from`, `valid_to` (object time, per §5a)
- `version`, `superseded_by` (for revisable statements)

Nine properties per statement, before the kind-specific fields. In RDF each is its own triple about a reified statement; in a property graph it is one edge carrying nine properties. Storage and query cost differ by roughly an order of magnitude.

**2. Query patterns are direct.** A typical Brain query asks "what's Priya's *current* preference about meetings, with confidence ≥ 0.7?"

Property graph:

```cypher
MATCH (p:Person {name: "Priya"})-[r:prefers]->(o)
WHERE r.confidence >= 0.7
  AND r.valid_to IS NULL
  AND r.superseded_by IS NULL
RETURN o
```

RDF (SPARQL with reification):

```sparql
SELECT ?o WHERE {
  ?s rdf:subject ?priya .
  ?s rdf:predicate <prefers> .
  ?s rdf:object ?o .
  ?s brain:confidence ?c .
  ?s brain:validTo ?vt .
  ?s brain:supersededBy ?sb .
  FILTER (?c >= 0.7)
  FILTER (!BOUND(?vt))
  FILTER (!BOUND(?sb))
  ?priya foaf:name "Priya" .
}
```

The SPARQL is doable but burns syntax on metadata management instead of expressing intent.

**3. Operational systems converged here.** Neo4j, Memgraph, JanusGraph, Amazon Neptune (in property-graph mode), TigerGraph, and most modern operational KG systems use property graphs. Stardog, GraphDB, AllegroGraph remain in the RDF/SPARQL space but their share of new builds has been shrinking since ~2020.

The pattern is clear: **operational knowledge graphs use property graphs; semantic-web / ontology workloads use RDF**. Brain is operational.

**4. Brain does not need the W3C stack.** RDF's strengths are interoperability (federated SPARQL queries across datasets), ontologies (OWL inference), and standardization. None of these matter for a single-node memory database. Brain would pay the storage and query cost without using the upside.

### What Brain keeps from RDF

Two things are worth borrowing:

1. **The triple as an API abstraction.** When a user writes a Fact, they think `(Priya, role, "engineering manager")`. A client constructs this shape. Internally it becomes a property-graph edge or node-with-property.

2. **URI-style identifiers for predicates.** Brain uses namespaced predicate strings like `brain:prefers` or `crm:reports_to` to avoid collisions. This is RDF's convention and it's good.

Brain does *not* keep:

- Reification.
- SPARQL.
- OWL or any inferencing.
- RDF datasets, named graphs, blank nodes.

### Storage implications

A Statement is one row in a redb table, with the object stored as a tagged union:

```rust
struct StatementRow {
    id: StatementId,
    kind: StatementKind,        // six built-ins plus Custom(u8)
    subject: EntityId,
    predicate: PredicateId,     // interned string
    object: StatementObject,    // tagged union, rkyv-serialized
    confidence: f32,
    evidence: Vec<MemoryId>,    // rkyv-serialized list
    extractor_id: ExtractorId,
    extracted_at_unix_nanos: u64,
    valid_from_unix_nanos: Option<u64>,
    valid_to_unix_nanos: Option<u64>,
    record_invalidated_at_unix_nanos: Option<u64>,
    version: u32,
    superseded_by: Option<StatementId>,
    // ... kind-specific fields packed at end
}
```

The authoritative field list is [`07_statement.md`](07_statement.md); the shape above is what the comparison with RDF turns on.

A Relation is split: the `(from, type, to)` triple is a row in the shared edge table, and the per-relation fields with no memory-edge analogue — confidence, validity window, supersession chain, evidence pointers, tombstone state, property blob — live in a `relation_metadata` sidecar keyed by `RelationId` ([`08_relation.md`](08_relation.md)).

This is fewer rows than reified RDF would require, with native indexes on `subject`, `predicate`, `confidence`, `valid_to`, etc. Queries hit indexes directly.

### What this constrains

The property-graph choice constrains a few things to accept:

1. **No federated queries.** If someone wanted to run a SPARQL endpoint over Brain, they'd need a translation layer. Not in scope.

2. **No ontological inference.** If a Fact says "Priya is a Person" and another says "all Persons have an Email," Brain does not automatically derive "Priya has an Email." Inference, if needed, is explicit (a user-declared extractor that produces the derived statement).

3. **Predicate vocabulary is not globally meaningful.** A `brain:prefers` predicate in one Brain deployment has no defined relationship to a `crm:prefers` predicate in another. Users define their own vocabularies. If they want shared meaning, that's a convention they establish.

These constraints are acceptable for an operational, single-node, memory database. Users who need the missing things would not have chosen Brain anyway.

