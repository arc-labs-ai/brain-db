# 13. Retrievers

> **TL;DR.** RECALL reads one exact `(namespace, space, generation)` snapshot
> held resident. Independent lanes rank the cue against memory text, memory
> vectors, statements, answered questions and the reverse index; Reciprocal
> Rank Fusion adds one vote per independent ranking. Graph reach admits
> memories but never votes. Weighing, succession and page selection shape the
> page; relevance, claims, sets and the premise check travel beside it. No
> model runs on the read path.

## Status

| Field | Value |
|---|---|
| Status | Current. Describes resident exact-space RECALL as shipped. |
| Audience | Implementers of the read path; schema authors tuning what recall finds |
| Depends on | [07. Embedding](../07_embedding/00_purpose.md), [09. Indexing](../09_indexing/00_purpose.md), [10. Metadata](../10_metadata/00_purpose.md), [11. Extractors](../11_extractors/00_purpose.md), [12. Query Optimizer](../12_query_optimizer/00_purpose.md) |
| Referenced by | [05. Operations](../05_operations/00_purpose.md), [06. Client Interface](../06_sdk/00_purpose.md), [19. Benchmarks](../19_benchmarks/00_purpose.md) |

The wire contract, budgets, deadlines and trace fields of RECALL are in
[05.03 Read pipeline](../05_operations/03_read_pipeline.md#recall). This
chapter says what the read engine does with a cue.

## Where it lives

| Concern | Source |
|---|---|
| Request preparation, lane registration | `crates/brain-ops/src/handlers/recall.rs`, `crates/brain-ops/src/handlers/recall/subject_lane.rs` |
| Plan: slots, lanes, budgets, aggregate | `crates/brain-planner/src/plan/recall.rs`, `crates/brain-planner/src/query/lower.rs` |
| Execution, one recall end to end | `crates/brain-planner/src/executor/resident_exact_recall.rs` (`execute_exact_recall`) |
| Fusion | `crates/brain-planner/src/retrieval/fusion/logic.rs` |
| Lane identities on the wire | `crates/brain-planner/src/retrieval/router.rs` |

## Lanes

Each lane ranks candidate memories on its own evidence and knows nothing of
the others. The shard registers them per request
(`crates/brain-server/src/shard/space_operations/reads.rs`); the vector lanes
run only when the cue was embedded and the space's vectors are warm. Paths
below are under `crates/brain-planner/src/executor/` unless they start with
`crates/`.

| Lane | Ranks by | Source |
|---|---|---|
| Lexical | Generation postings over memory text and the derived documents a memory owns: the facts it cites, the questions it answers, its occurrences and relationships. Cue terms held by half the space or more carry no weight when the cue holds a rarer term; a memory holds a term its text postings or its memory lexical document (text, attachment descriptions, answered questions, entity classes and relation words) hold, counted from each segment's document frequency. | `resident_exact_recall_lexical.rs`, `resident_exact_recall_cue_terms.rs`, `resident_space_postings.rs` |
| Semantic | Exact cosine scan of the resident memory vectors against the cue vector. | `resident_exact_recall.rs` (`scan_recall_vectors`) |
| Statement vector | Cosine of the cue to resident statement vectors, attributed to the memories that evidence each statement. | `crates/brain-ops/src/handlers/recall.rs` (`with_statement_vectors`), `resident_exact_recall_statements.rs` |
| Answered questions (`hype`) | Cosine of the cue to the questions a memory was written to answer. | `crates/brain-ops/src/handlers/recall.rs` (`with_hype_vectors`) |
| Questions by subject (`hype_subject`) | Answered questions reached from the entities the cue's subjects resolve to, through the question-entity index. | `crates/brain-ops/src/handlers/recall/subject_lane.rs`, `resident_question_subject_scorer.rs` |
| Reverse index | Memories that witness a live claim the cue's resolved slots ask for (subject, relation, direction, time). Admitted witnesses form one ranking; a refused witness is traced with its reason. | `resident_exact_recall_reverse.rs`, `resident_exact_recall_gate.rs` |

A statement-family vote counts only when the matched claim is live, visible to
the reader and inside the asked time
(`resident_exact_recall_gate.rs`, `VoteRefusal`).

## Fusion: independent votes

`fuse_recall_rrf` (`crates/brain-planner/src/retrieval/fusion/logic.rs`) adds,
for every ranking that returned a memory, `1 / (k + rank)` with `k = 30`
(`DEFAULT_K`). Only ranks enter the sum; a lane's score scale never does.

- The semantic lane is one ranking.
- The lexical lane is one ranking, and a memory receives at most one lexical
  vote however many lexical documents matched it.
- Each statement scorer (statement vector, `hype`, `hype_subject`) is its own
  ranking, so a memory several scorers found independently gets several votes.
- The reverse-index witnesses are one ranking.

Ties break on the semantic cosine, then on the id, so the order is
deterministic (`RecallRank`).

**Graph reach admits; it never votes.** After fusion, the occurrence walk
(`resident_exact_recall_occurrences.rs`) and the second hop
(`resident_exact_recall_hop.rs`) reach memories through stored entity
structure from the cue's entities and the strongest fused memories. A reached
memory a lane already found keeps its fused score and lists `graph` among its
contributing retrievers; a memory only reach found is placed below every lane
candidate. Every step is a bounded point lookup.

## Shaping the page

1. **Weighing** (`resident_exact_recall_weighing.rs`,
   `resident_exact_recall_consolidated.rs`): removes forgotten, refused and
   below-salience-floor memories, and keeps a summary no higher than its
   strongest source.
2. **Succession** (`resident_exact_recall_succession.rs`): a candidate holding
   a cell's current claim ranks ahead of the one whose claim it displaced, and
   the displaced claims' memories follow it, newest first.
3. **Reservation** (`resident_exact_recall_reservation.rs`): a confident head of
   the answered-question lane keeps a place on the page.
4. **Selection and hydration** (`resident_exact_recall_coverage.rs`,
   `resident_exact_recall_diversity.rs`): the page is selected within the hit
   limit and the hydration byte budget, then hydrated from the pinned
   generation.

## Beside the page

- **Relevance** (`resident_exact_recall_relevance.rs`): fusion orders; it does
  not say whether anything answers. Each hit is judged against cosine
  populations the space measured from its own answered questions and
  statements, plus the share of the cue's term weight it holds. A passage
  recall none of whose hits holds evidence answers no match (`Relevance`:
  `Matched`, `NoMatch`, `Unjudged`).
- **Claims**: a recall whose request declares `resolved_cell` reads that cell
  by lookup in a claim lane beside the ranked lanes
  (`resident_exact_recall.rs`, `read_claim_lane`), returned in `claims`. Hit
  claims, the live claims each returned memory states, are read after
  hydration (`resident_exact_recall_statements.rs`, `RecallEvidence::read`).
- **Sets** (`resident_exact_recall_sets.rs`): a recall whose slots bind a
  holder and a span carries an aggregate. Each planned set reads one holder
  from the set index: the members in every span the cue bound (a span's
  readings alternatives, its relation in the role the holder's stored claims
  give it), relaxing the fewest spans that leave a set and reporting them.
  Every member is listed and counted until the request deadline; the
  response's byte budget decides how many reach the wire. Sets never admit a
  hit; a set is returned when it holds at least two members or two
  occurrences.
- **Premise** (`resident_exact_recall_premise.rs`): whether the evidence holds
  what the cue presupposes about its named entities. It reads the live claims
  of the strongest answering memories (`PREMISE_HITS = 3`) and returns
  `Supported`, `Contradicted`, `NoEvidence`, `Contested`, `Unknown` or not
  judged. Support needs a live, affirmed, actual claim linking a named
  holder to a named thing: the holder's claim of the asked relation, or,
  for a thing the asked relation cannot reach (no stored claim of it holds
  the thing and its claims hold no entity opposite a bound operand), a
  claim of any relation with either one as its subject. Contradiction needs
  a stored claim that excludes the named subject: its own denial, its
  single-valued property holding another value, or another subject's claim
  of a relation the schema declares to hold for one subject per object.
  Other subjects holding the asked fact otherwise leave the premise
  `Unknown` (`other_holder`), found those subjects.

## What is not on the read path

No query router chooses lanes, no per-lane weights scale votes, and no
cross-encoder reorders the fused list. The cross-encoder code in
`crates/brain-rerank` builds only under the opt-in `rerank` cargo feature, and
no shipped image or script carries a model for it. `RecallHit.rerank_score` is
always null and `RecallTrace.rerank` reports `applied: false`.
