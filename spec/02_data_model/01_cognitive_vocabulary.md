# 02.01 Cognitive Vocabulary

The words Brain uses shape what's easy to think and what's hard. Brain chose its vocabulary deliberately. This file documents the choices and the alternatives rejected.

The vocabulary is summarized in [01.09 Glossary](../01_architecture/08_glossary.md) and mirrored in [00.01 Glossary](../00_overview/01_glossary.md). This document explains *why* the chosen terms — not what they mean.

## 1. The central word: memory

Brain calls the unit of storage a **memory**. Rejected alternatives:

- **Document** — too web-search-y. A document is text-shaped. A memory might be a fact, an event, or an inference; "document" overconstrains it.
- **Item** — too generic. Doesn't carry the right connotation of "something the agent remembers".
- **Entry** — too log-flavored. Implies append-only sequence; ours has structure and lifecycle.
- **Vector** — internally accurate (the central piece is a vector), but too implementation-focused. Clients shouldn't think about vectors; they should think about memories.
- **Note** — close, but suggests deliberate human-style note-taking. Memories include automatic captures and consolidations, not just notes.
- **Embedding** — implementation detail leaking into vocabulary.

**Memory** is the right level of abstraction. It connotes:

- The thing is *remembered* — has time, has decay, can be forgotten.
- The thing has *content* — text, structure.
- The thing is *recallable* — by similarity, by reference, by association.
- The thing is *space-owned* — agents have memories; memories belong to agents.

Brain uses the word in its everyday sense, not in any specific cognitive-science technical sense. There's no intent to claim biological correspondence; the word is chosen for its connotations.

## 2. The verbs: encode, recall, plan, reason, forget

The five primitives use cognitive-science verbs:

- **Encode** rather than `write`, `insert`, `put`, `create`, `store`. *Encode* implies transformation — the input text is transformed into a stored representation. *Write* implies a passive deposit; *insert* implies position in a sequence. Brain does neither cleanly: it transforms, and the transformation is the point.

- **Recall** rather than `read`, `get`, `query`, `search`, `find`. *Recall* implies similarity-based retrieval, possibly imperfect, ranked by relevance. *Read* implies exact lookup. *Query* implies a database; *search* implies a corpus. Brain's read primitive is closer to remembering than to looking up.

- **Plan** rather than `traverse`, `path`, `route`, `solve`. *Plan* is the verb cognitive scientists use for constructing action sequences toward goals. The other verbs are correct in some literal sense but miss the goal-oriented framing.

- **Reason** rather than `infer`, `derive`, `explain`, `deduce`. *Reason* is broader than *infer* (which often means pure logical deduction); narrower than *explain* (which can be after-the-fact). The right word for "given an observation, work out what stored memories make sense of it".

- **Forget** rather than `delete`, `remove`, `drop`, `purge`. *Forget* admits both deliberate and gradual removal — Brain has both. *Delete* implies hard removal only; *remove* is slightly more general but doesn't connote the cognitive sense.

## 3. The notions: salience, decay, consolidation

These three are direct lifts from cognitive science / neuroscience.

### Salience

A score representing "how important is this memory?". Rejected alternatives:

- **Importance** — an OK English word but too vague.
- **Score** — generic; doesn't say what the score measures.
- **Weight** — implies use in a weighted-average computation; too narrow.
- **Priority** — implies queueing; doesn't carry "this matters because it's relevant or surprising".

**Salience** is the cognitive-science term and it's what Brain means. The engine's salience is narrower than the full cognitive notion: a single number in [0, 1] that reflects how often the memory has been read and how old it is for its kind ([`04_salience.md`](04_salience.md)). It carries no novelty or explicit-importance term.

### Decay

The exponential lowering of salience over time. The term "decay" is direct from the [Ebbinghaus forgetting curve](https://en.wikipedia.org/wiki/Forgetting_curve). Rejected alternatives:

- **Aging** — too neutral; doesn't connote loss.
- **Expiry / TTL** — implies a hard cutoff, which salience decay is not: it clamps at a floor and removes nothing. Brain uses *retention* for the one thing that is a TTL — the optional per-predicate expiry a tenant may declare on a statement predicate ([`../03_schema/01_grammar.md`](../03_schema/01_grammar.md) §Predicates) — precisely so the two are not confused.
- **Degradation** — implies content corruption; salience decay doesn't change content.

### Consolidation

The background process that summarizes related episodic memories into a `Consolidated` one. The term comes from [memory consolidation](https://en.wikipedia.org/wiki/Memory_consolidation) in neuroscience — the process by which experiences are integrated into long-term memory, often during sleep.

The word is in the vocabulary because the kind and the worker are; the worker summarizes only for a namespace with a registered LLM credential, so a namespace without one holds none ([`02_memory.md`](02_memory.md) §11.3).

This term is the closest fit. Alternatives:

- **Compression** — too storage-flavored; suggests no semantic change.
- **Summarization** — close, but consolidation includes more than summarization (clustering, pattern extraction).
- **Aggregation** — too data-warehouse-y.

## 4. The structural words: edge, kind, session

### Edge

A typed link between two memories. Standard graph-theory term. Alternatives:

- **Link** — overloaded with hyperlinks.
- **Relation** — sounds relational-database.
- **Connection** — too vague; could be socket-flavored.

**Edge** is the right word. It comes with the implicit baggage of graph theory (directed, may have weights, traversed in operations) which is what Brain wants.

### Kind

The classification of a memory: episodic, semantic, consolidated. Rejected alternatives:

- **Type** — overloaded in programming contexts, and already taken: `entity_type` and `relation_type` are schema declarations.
- **Class** — programming overload + sociological overload.
- **Category** — generic; doesn't carry the trichotomy Brain means.

**Kind** is intentionally simple. Three memory kinds, a fixed closed enum, easy to reason about.

The word is reused for a second, unrelated closed-to-open set: a **statement** kind. There are six built-in statement kinds — Fact, Preference, Event, Attribute, Relation, Directive — plus `Custom`, and a tenant extends the set with `define kind` ([`07_statement.md`](07_statement.md)). Memory kinds are closed; statement kinds are not. Where ambiguity is possible, say *memory kind* or *statement kind*.

### Session

A logical scope within a space's memory — a conversation, a run, a task ([`03_sessions.md`](03_sessions.md)). It is a grouping, never an isolation boundary; isolation is the space. Rejected alternatives:

- **Namespace** — too database-flavored.
- **Topic** — too topical; sessions can be cross-topic.
- **Tag** — multi-attach; Brain places each memory in exactly one session .
- **Project** — too application-specific.
- **Folder** — too filesystem-flavored.
- **Collection** — generic.

**Session** matches what cognitive scientists mean by the situational context of a memory. It's the right level of abstraction for "this memory is from work, that one is from home".

## 5. The metadata words

### Confidence

A normalized score in [0, 1] for `RECALL` results. *Confidence* is the right ML term — it implies a calibrated probability rather than a raw similarity. Calibration is a stated quality **target** ([01.05 Hardware and Capacity Targets](../01_architecture/05_hardware_and_targets.md) §4.2), not a measured property of the shipped engine: the word names the intent, and a reader should not take a returned 0.8 to mean a measured eighty percent.

Alternatives rejected:

- **Score** — uncalibrated.
- **Similarity** — implementation-flavored, and Brain exposes more than raw similarity.
- **Probability** — too narrow; confidence reflects more than raw probability.

### Tombstone

The lifecycle state of a forgotten-but-not-yet-reclaimed memory. Standard distributed-systems vocabulary. Alternatives:

- **Deleted** — too final; tombstones are recoverable.
- **Hidden** — too mild; tombstones are excluded from queries.
- **Soft-deleted** — accurate but verbose.

**Tombstone** is the database term and Brain uses it.

### Reclaimed

The terminal lifecycle state, reached when a tombstoned memory's grace window passes and its row and content are deleted. Standard memory-management term — though note that Brain reclaims the *memory*, not the slot id, which is retired rather than handed to a new occupant.

There is no fifth state and no verb for automatic removal. Brain has **no eviction**: nothing removes a memory on its own, and a memory reaches `Tombstoned` only because a client asked ([`04_salience.md`](04_salience.md) §5.3).

## 6. The implementation-flavored words Brain hides

Some words exist in the implementation but don't surface in the public vocabulary:

- **Slot** — the fixed-size cell in the arena, and the slot id packed into a `MemoryId`. Internal; clients don't see slots.
- **Arena** — the mmap'd file holding the at-rest vector image. Internal; clients don't know it exists.
- **WAL** — the write-ahead log. Internal; clients see no logs.
- **HNSW** — the ANN algorithm. Internal; clients don't choose it.
- **Vector** — the 384-dim float array. Internal; clients send text. (`ENCODE_VECTOR_DIRECT` is the one exception, for a caller that has already embedded its content.)
- **Epoch** — the published generation of the vector index. Internal; clients don't know about epochs.

This isn't accidental. Brain is opinionated about hiding implementation. A client that exposed `slot_id` directly would let users build code that depends on internal stability Brain does not promise. By keeping these words inside, Brain keeps the right to evolve them.

## 7. The agent-application words Brain does not use

Words from the application layer that *don't* belong in Brain's vocabulary:

- **Prompt** — what the agent feeds the LLM. Brain has nothing to do with prompts.
- **Conversation** — a sequence of agent-user exchanges. May be encoded as memories, but Brain doesn't model conversations.
- **Tool / Action** — agent-side concepts. Outside Brain's scope.
- **Conversation turn** — an application's unit of exchange. Brain stores whatever text it is handed; it does not model turns.
- **User** — the human or system the agent serves. Brain doesn't model users; agents do.

Note that *session* is **not** in this list. Brain does model sessions, as the memory-grouping tier inside a space (§4). Where the architecture glossary uses "session" for a connection, that is a different sense of the word and the data model's sense is the one this file defines.

These are intentionally absent from Brain's vocabulary. Brain provides operations; how an application maps prompts/conversations/tools/users onto Brain is the application's design choice.

## 8. Summary

The vocabulary in one sentence: an **agent** has **memories** with **salience** that **decay** over time, organized by **session** inside an isolating **space**, and connected by typed **edges** of various **kinds** — and the agent uses cognitive primitives — **encode**, **recall**, **plan**, **reason**, **forget** — to interact with them.

If a future spec uses different words for the same concepts, this vocabulary wins; the offending spec is wrong.

