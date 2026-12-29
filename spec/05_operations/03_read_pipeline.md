# 05.03 Read Pipeline

RECALL retrieves stored evidence locally. PLAN finds graph paths from start to
goal, and REASON retrieves supporting and contradicting evidence. PLAN and
REASON can embed text inputs to anchor their searches.

Every latency number in this file is a **design target**. No read percentile has
been measured; do not publish one as though it had been.

## MEMORY_INSPECT record time

MEMORY_INSPECT reads the available anatomy of one memory in the effective
(namespace, space). `section_limit` accepts 1–200 and defaults to 50, with
the cap applied per section and per link direction. Engine maxima are 200
for statements, entities and relations, 256 per link direction, 64 for
questions, 512 for keyword terms, 5 for indexing rows and 3 for exchange
members. Each returned section reports `total` when
available and whether it is `truncated`. A write still extracting can return
available sections and `pending` section names. Vector data requires
`include: ["vector"]`.

The statements section lists every statement the memory evidences that a
read can still return, each with its `state`: current, superseded, contested,
stale and unsupported claims are listed, never hidden; tombstoned, voided and
retracted claims are excluded. Its `total` is the memory's `counts.statements`
in MEMORY_LIST, and the same claims GET `/v1/statements` reports for the
memory.

Pass `as_of` as a record-time Unix nanosecond timestamp to inspect statements,
relations and links at that time. The statements section then lists the
claims recorded by `as_of`, a claim displaced after `as_of` reported
`current`, and rewinds relation and link changes from the same read snapshot. Other
sections report the available anatomy. A time before memory creation, after
request time or before the retained history coverage returns
`InvalidArgument` on `as_of`.

See the [inspect snapshot](../../crates/brain-ops/src/handlers/memory_inspect.rs#L247),
[anatomy fixture](../../crates/brain-protocol/tests/conformance/corpus/resp_memory_inspect.json),
and [native section and record-time case](../../crates/brain-server/tests/memories_reads.rs#L241).

## MEMORY_HISTORY and related reads

MEMORY_HISTORY returns the durable change log oldest first. The continuation
cursor resumes after the last returned entry, including when multiple entries
share one record timestamp. The retention settings
`memory.max_entries_per_memory` and `memory.max_age` (seconds) bound
retained history by count and age. A continuation behind the trim point
resumes at the beginning of the retained log. When coverage has been trimmed, the page
carries `truncated_before`, the retained coverage watermark in Unix
nanoseconds. A request for inspect history earlier than that watermark
returns the `as_of` validation error.

MEMORY_RELATED returns the six groups `shared_entity`, `shared_relation`,
`contradicts`, `supersedes`, `superseded_by` and `same_exchange`, or only
the requested group. Each group lists each related memory once, in descending strength order:
a shared group places a memory at the strongest anchor it shares and names
every anchor it shares in `via` (entity IDs in `shared_entity`, relation-pair
IDs in `shared_relation`); the other groups carry an empty `via`. A memory
sharing two entities is one row with two `via` IDs. `shared_relation` joins
memories whose facts back a relation between the same two entities under the
same relation type, whatever words each relation carries. `supersedes` and
`superseded_by` follow the `SUPERSEDES` memory edges. A group lists only
related memories that are visible and not forgotten: a related memory that is
gone, past its restore window or forgotten is skipped, never an error, and a
page keeps reading past such rows (at most 1,024 per page, then it ends with a
`next_cursor` after the last row read). `count` is the number of distinct
listed related memories, exact (`count_exact = true`) when a shared group holds
at most 1,024 evidence pairs or a link group at most 1,024 peers; above that it
is the group's index count, an upper bound, with `count_exact = false`.
Continue a group using both its name and its `next_cursor`. The native memory row includes lifecycle state and can carry
`forgotten_at` and `restore_until` for a forgotten memory.

Both reads use server-issued opaque cursors bound to the effective scope,
memory and operation. Related cursors also bind the group. An invalid
continuation returns `InvalidArgument` with `details.field = "cursor"`. The
[wire layouts](../04_wire_protocol/05_frame_layouts.md#native-memory-lifecycle-frames)
define the page defaults and limits.

See [history retention and paging](../../crates/brain-metadata/src/space_history.rs#L735),
[history and related projections](../../crates/brain-ops/src/handlers/memory_inspect.rs#L941),
and the [history](../../crates/brain-protocol/tests/conformance/corpus/resp_memory_history.json)
and [related](../../crates/brain-protocol/tests/conformance/corpus/resp_memory_related.json)
fixtures.

## RECALL

The RECALL primitive is Brain's **sole primary read verb**: ask the memory a
question, get the answer. **One verb, one code path** — every request walks the
same pipeline regardless of whether a user schema has been declared. There is no
second client read verb; RECALL returns the answer as a membership shape
(Single / Many / None), not a ranked candidate list the caller has to sift.

### 1. Semantic contract

```
RECALL(cue_text, space_id, filter, max_results, ...) → RecallAnswer
```

Brain runs a single pipeline on every request:

```
RECALL → validate → look up a scoped cached query vector
       → lexical + structured retrieval, plus vector search on a cache hit
       → graph reach over the fused order: the occurrence walk and the
         second hop (seeded from top direct hits); reach admits, lanes rank
       → claim lookup when `resolved_cell` declares a cell
       → overlay the transaction's buffered writes when `txn_id` is set
       → RRF fusion (k=30) → filter chain → limit
       → hydrate from the pinned generation
       → membership: keep the answer set inside a relevance band,
         shape by cardinality → Single / Many / None
       → wire response
```

Exact-space RECALL runs local lexical and structured retrieval, with bounded
memory graph retrieval when enabled. An eligible query vector from the
[scoped cue cache](../07_embedding/03_caching.md) enables exact or approximate
vector search. A cache miss leaves the local retrieval lanes available.
Claim lookup uses the caller-declared `resolved_cell`. Subject
statement ranking may use known names detected in cue text. Exact-space
RECALL is pinned to one `(namespace, space, generation)` snapshot and refuses
namespace scope.

The graph walk starts from the entities the cue names and up to three
highest-ranked fused candidates before weighting. A cue names an entity by a
span of its words that keeps the punctuation inside it (`K. Priya?` names
`K. Priya`). The walk reads at most four postings of each seed memory and goes
on to the next seed.

**Graph reach admits; lanes rank.** Reach never changes the score of a memory
a direct lane found: such a memory keeps its fused score and lists `graph`
among its contributing retrievers. A memory only reach found is admitted
strictly below the lowest lane-found candidate, ordered among such memories
by its reach (its path score, or the fused score of the seed that reached it),
so graph reach can never reorder lane evidence.

**The second hop** follows `seed -[r1]-> entity -[r2]-> target`, depth 2 only:

1. Seeds are the three highest-ranked fused memories.
2. Bridges are the entities a seed binds through its statements (subject or
   object) and its mention index, except the entities the cue resolves to. They
   are ordered by the cue's similarity to the seed statement binding them
   (resident statement vectors); entities bound by mention only come last. At
   most two bridges per seed.
3. Targets are the memories the bridge's mention index lists, plus the memories
   the text index finds for the bridge's stored spellings. A bridge more than
   eight memories mention is a hub that cannot single out a neighbour and is
   skipped.
4. A step is valid only when the target witnesses the bridge: one of the
   bridge's stored spellings occurs in the target's text as whole words, and
   the words of a spelling the seed's text witnesses contain the target's, or
   the reverse (`Dr. Lena Brandt` and `Lena Brandt` agree; `Depot 4` and
   `Depot 7` do not).
5. A target's path score is the seed's fused score times the cue's similarity
   to the target's statement binding the bridge, or, for a target bound by
   mention only, to the target's closest statement. Path evidence never votes:
   a target a lane found keeps its lane score, and a target only the hop
   reached is admitted below every lane candidate, and so below its seed.
6. Every step is a point lookup. One hop spends at most
   `3 × (1 + 2 × (1 + 8 + 1)) = 63` index reads, independent of space size.

The graph lane's candidates (`trace.retrievers`, `trace.diagnostics.graph_peer_ids`)
are every memory reach found, strongest reach first, and its `candidate_count`
is the number of reached memories. Reached memories no direct lane found also
appear in `trace.assembly.graph_only`. `trace.occurrence.hop` records each
reached memory's path `{seed, r1, entity, r2, target, path_score, depth,
admitted}` and the counters `reads`, `hubs_skipped` and
`steps_rejected_by_witness`. The index walk obeys the query's edge-entry and
fusion candidate ceilings.
Claim lookup results through `resolved_cell` are returned in `claims`.

**A successor ranks ahead of the memory whose claim it displaced.** After
weighing, recall asks every statement cell (subject entity, predicate) in which
its statement or reverse lanes matched a candidate's statement. A candidate on
the page whose claim in an asked cell no longer holds — superseded, contested,
withdrawn, or past the end of its validity at the read time — is succeeded by
every candidate holding that cell's current claim. A denied claim (polarity
`negative`) neither holds nor gives up its cell, and a claim whose
`valid_from` is after the read time holds nothing yet. When no statement lane
matched (a cold first read), recall asks every cell in which two or more page
hits state claims. A successor at or below its
predecessor takes the predecessor's score and the predecessor takes the
successor's. A cell with no current claim (a contested cell) names no
successor, and a cell nothing asked reorders nothing. The signal is the
stored claim state; no model runs on the read path.

**A cell's history follows its current claim.** Each current claim the
statement or reverse lanes matched for a candidate brings the claims it
displaced, up to three back along its `supersedes` chain, stopping at a claim
outside the recall's space or not yet recorded at its as-of instant. Every
candidate evidencing one of them (up to four per claim) is weighed whatever
its score and ranks just behind the candidate holding the current claim,
newest first; a candidate already ahead keeps its place. A question about the
earlier value reaches it beside the value that replaced it, the earlier one
flagged `STALE`, and a question about the current value gets the current value
first.

**A summary stands in for its sources and never outranks them.** A
`Consolidated` memory is written by a model from its sources and states
nothing first-hand, so it ranks no higher than the strongest of its sources
among the recall's candidates, and every such source is weighed. After
weighing, a summary ahead of any of its sources among the first `limit` hits
that are not summaries is placed just behind the lowest of those sources; a
summary none of whose sources ranks there is placed just behind its strongest
candidate source. A summary none of whose sources is a candidate keeps its own
score: it is the only memory that answers the cue. A summary is withheld when
every memory it holds a `DerivedFrom` edge to ranks ahead of it: it would add
nothing the reader has not been given. A source is never removed in favour of
its summary, and a summary never takes a source's score. A summary with no
readable sources (none, only itself, or more than recall reads) keeps its own
score. The returned summary's sources are reachable through `include_edges`
(`DerivedFrom`). Every withheld summary is named in
`trace.filter_chain.dropped_by_summary`.

**The rerank is a load gate, not a request flag.** There is no rerank field on
`RecallRequest`, so there is nothing for a caller to opt into and no
capability-refusal code to return. The one control is deploy-time
`[rerank] enabled`, which **defaults to `false`** in both `config/dev.toml` and
`config/docker.toml`. The shipped pipeline is therefore RRF-only — and more than
disabled: the default build leaves out the opt-in `rerank` cargo feature and no
cross-encoder model ships or is downloaded, so `enabled = true` is a **fatal
boot error**; the shard refuses to start rather than fall back to RRF behind
the operator's back. `MemoryResult.rerank_score` is `None` and
`RecallTrace.rerank` reports `applied: false` on every read.

Every query uses the planner. The active schema supplies vocabulary for
predicate-aware reads and for the assertions published by the write path.
Time metadata on evidence preserves the planner's Single / Many / None
answer kinds.

Crucially, membership is computed over the **full filtered candidate pool**, not
a fixed top-K window. The relevance band (not a count) decides which memories
belong to the answer; `max_results` is only a safety ceiling on how many members
are returned, never the criterion that shapes the answer.

### Recall scope — exact space only

RECALL reads one exact `(namespace, space, generation)` snapshot. `Space` is
the wire default. `Namespace` scope is refused because this read path never
widens its snapshot across spaces.

### Exact-space resident RECALL trace

The resident trace reports two populations. Retriever diagnostics count
predicate evaluations and rejections before fusion, and the semantic lane
also counts confidence rejections. The answered-question lane (HyPE) reports
its multihop lane, disposition and rank rows under the `hype` trace lane with
the generated-question bucket, apart from the statement-vector lane. Each lane
reports its full candidate count
and samples up to 64 candidates in lane rank order, with IDs and scores and
empty text. Semantic space reads report the measured frame and row counts.

The lexical retriever's `status_detail` carries the whole plan even when the
lexical retriever is skipped. The lane detail comes first, followed by
` | operators` and one space-separated record for each planned operator.
An executed record has the form
`name:estimate:rows,candidates,elapsed_us,bytes,fanout`. A planned operator
that did not run uses `name:estimate:skipped`. An empty plan has no records.
The estimate is the physical plan's row estimate, written as `exact(N)`,
`estimated(N)` or `unknown`.

Records appear in lexical access, lexical filter, semantic access, semantic
filter, graph expansion, rank, transaction overlay, limit, hydrate and claim
lookup order, omitting operators absent from the plan. Their names are
`lexical-access`, `lexical-filter`, `semantic-access`, `semantic-filter`,
`graph-expand`, `single-lane-rrf` or `fuse`, `txn-overlay`, `limit`, `hydrate`
and `claim-lookup`. `fuse` covers every ranked lane, the graph lane included.
Graph expansion reports edge entries read and memories reached. The
transaction overlay reports buffered entries and the fused candidates it
covered, and its elapsed time is the overlay work inside the lexical and
semantic lanes. A claim lane runs beside the ranked pipeline: claim lookup
reports the cell index rows read and the live claims it returned.
Access reports inspected work and emitted candidates. Lexical access rows
combine the source rows inspected for postings rebuild and the posting
entries visited during lookup, also listed individually as `source_rows`
and `posting_entries` in the lane detail when the lane runs. Filter candidates
are predicate calls and rows are accepted calls, including repeated postings
for the same memory. Rank, Limit and Hydrate report input candidates and
output rows. Hydrate also reports payload bytes and returned edges in the
fanout count.

Elapsed time is in whole microseconds. A measured stage may have zero rows,
zero candidates or an elapsed value that rounds to zero. Fused predicate time
is measured at the callback and excluded from its access record. Rank time
includes lane ordering and RRF. Total latency is independently measured wall
time including cue cache lookup and diagnostic overhead. The carrier adds no
timings to that total. Diagnostic integers saturate at the unsigned 64-bit
ceiling, with the existing 32-bit structured counts saturating to their
own width. The retriever statuses, candidate samples, and structured fields
keep their existing meanings.

The filter chain starts with the fused population. Exact-space execution
applies no post-fusion predicates, so the six filter stages report the fused
count and empty drop lists. Limit reports its measured survivor count and
every dropped ID in fused order, tagged with its item kind. Fusion reports
every fused ID in that same order with its RRF score and raw contributing
lane scores. Both lists are bounded by the admitted candidate ceilings.
Rerank is explicitly unapplied with zero candidates, zero latency and empty
orders. The trace's `occurrence` object reports seed records read, admissions, reached memories, visits including rejected entries, the cap reached, if any, and the second hop's paths and counters. With tracing disabled the response omits the trace.

### Exact-space resident RECALL

An authorized generation can execute an empty plan or Hydrate over Limit
over ranked lanes. Ranking uses single-lane RRF for one lane and binary
RRF for two, with k=30. The lanes are generation postings and an exact
vector scan, optionally with a row filter. A unary ranking ceiling must
cover its input lane's candidate ceiling.
(`crates/brain-planner/src/query/lower.rs:58–181`,
`crates/brain-planner/src/retrieval/fusion/logic.rs:25`,
`crates/brain-planner/src/executor/resident_exact_recall.rs:232–247`)

A requested hit limit of zero selects 50. Values above 1000 select 1000.
The vector scan admits at most 4096 source rows. The lexical lane admits
at most 65,536 candidates and both lanes together admit at most 69,632
candidates before Limit. Hydration admits 8 MiB of response text and 4096
returned memory edges in total.
(`crates/brain-ops/src/handlers/recall.rs:99–109,985–990`,
`crates/brain-planner/src/recall_limits.rs:1–5`)

An uncovered postings rebuild admits at most 131,072 source rows, 64 MiB
of source text, 8 MiB per document, and 1,048,576 distinct document-term
insertions. Coverage is committed with the complete postings replacement.
A postings scan admits 262,144 steps, charging both term probes and
posting entries. Edge hydration examines at most 16,384 raw outgoing
index entries across the request, including entries excluded from the
memory-only response.
(`crates/brain-planner/src/executor/resident_space_postings.rs:21–24,117–222`,
`crates/brain-planner/src/executor/resident_exact_recall.rs:604–647`)

Work-ceiling refusal ends the stream with one `RateLimited` (`0x0073`)
error and zero hits. The HTTP mapping is 429 `rate_limited`. Internal
plan and lowering failures use `Internal` (`0x0080`).
(`crates/brain-ops/src/handlers/recall.rs:330–353`,
`crates/brain-ops/src/error.rs:361–373`,
`crates/brain-server/src/network/dispatch.rs:1385`,
`crates/brain-protocol/src/shared/enums.rs:534–544`,
`../brain-edge/src/error/mod.rs:142`)

The shard handle resolves the request's deadline at dispatch, before queueing
the request on the shard: the envelope's `timeout_ms` when the client sent one,
else the configured `[server] request_deadline_ms` (default 30 s, the HTTP edge's
own request timeout). Cue preparation, space residency and resident statement
vectors each wait for their share of what remains: the stage's measured mean
duration on this shard against the measured mean duration of itself and every
stage still to run (equal shares until each is measured). Execution runs to the
deadline itself. A shorter deadline shortens every stage's wait in proportion.
A residency wait that outlasts its share is refused as any residency wait past
its limit is, with the registry's backpressure and retry estimate.
(`crates/brain-core/src/deadline.rs`,
`crates/brain-server/src/shard/mod.rs` `dispatch_operation`,
`crates/brain-server/src/shard/space_operations/recall_stages.rs`,
`crates/brain-server/src/shard/space_operations/reads.rs` `recall`)

During execution, expiry or cancellation stops work at the next checkpoint.
Expiry ends the stream with one terminal native ERROR frame carrying
`QueryTimeout` (`0x0160`, `Unavailable`) and zero result hits; its message
names the stage the deadline ran out in (`cue_embed`, `residency`,
`statement_vectors`, `execute`). Cancellation
ends the stream with `Cancelled` (`0x0085`) and zero result hits.
(`crates/brain-planner/src/executor/resident_exact_recall.rs:781–842`,
`crates/brain-server/src/network/dispatch.rs:1398–1399`,
`crates/brain-server/src/network/dispatch.rs:3404–3436`)

When brain-edge receives the native timeout, `POST /v1/recall` returns HTTP
503 with error code `engine.unavailable` and omits `engine_code`
(`../brain-edge/src/error/mod.rs:166,236–240`). Its independent HTTP
request timeout defaults to 30 seconds (`BRAIN_EDGE_REQUEST_TIMEOUT_SECS`)
and can return HTTP 408 first
(`../brain-edge/src/config/mod.rs:122`, `../brain-edge/src/lib.rs:135–138`).

### MEMORY_LIST

`MEMORY_LIST` (`0x0027`) is a non-ranked, paginated enumeration of the
effective space; it does not run the retrieval pipeline. It walks the space in
ingestion order, breaking ties by memory ID, and filters by `ingested_from` /
`ingested_to`. A literal `q` uses lexical postings. Superseded
and forgotten pages use the lifecycle timeline unless explicit IDs select
the candidates. Each item can carry its own structured source `created_at`.
With unpublished derived state, row counts and pipeline
report `unknown/rebuilding` and a `pipeline` filter returns
`InvalidField(pipeline)`. The positive `[memory] list_visit_budget` defaults to 4096 and limits
candidate visits per page, including rejected candidates. Hitting the budget
can return a short or empty page with `next_cursor` and `scanned_through`.
Resume even on an empty page when the cursor is present. Changing order or
filters returns `InvalidField(cursor)` with a reason beginning `stale_cursor`.
It never crosses the `(namespace, space)` boundary.
([Page execution](../../crates/brain-ops/src/handlers/memory_list.rs#L159),
[configuration](../../crates/brain-server/src/config/mod.rs#L208).)

### MEMORY_SIMILAR

The engine scores peers in the effective space by cosine against the seed's
stored vector. It excludes the seed, inactive and superseded rows, erased
subjects, different model fingerprints and peers without a readable vector.
`same_speaker` compares normalized speaker keys, including absent-to-absent.
`limit` defaults to 10 and accepts 1–100. `min_score` defaults to 0 and
accepts 0–1. MEMORY_SIMILAR always runs the exact scan; it never reads a
vector index. The scan visits at most `[memory] list_visit_budget` rows
(default 4096), the budget MEMORY_LIST uses, counting rows excluded before
scoring. The response contains
the ranked prefix that fits in the response frame. At the first ranked peer
that exceeds the remaining frame budget, the response ends the prefix.
`incomplete` is true when the row budget leaves rows unvisited or the frame
budget omits ranked peers.
([Peer eligibility](../../crates/brain-ops/src/handlers/memory_similar.rs#L98),
[exact vector scan](../../crates/brain-planner/src/executor/resident_exact_recall.rs#L4805),
[row budget](../../crates/brain-server/src/shard/space_operations/reads.rs#L524).)

### MEMORY_SPEAKERS

`MEMORY_SPEAKERS` (`0x002E`) pages the distinct speakers of the effective
space's current memories without reading a memory. The records generation
keeps a speaker registry beside its speaker postings, in the same write
transaction: one row per speaker digest, holding the creator's display name
sealed under the space payload key and the number of memories filed under
it. A hard forget removes the memory's memberships, and the row goes with
its last one, so an erased speaker's name does not outlive its memories. A
soft forget leaves the row; the read hides a speaker with no current
memory and shows it again after a restore. Pages walk the registry in
digest order, which is stable and opaque. A page returns at most `limit`
names (1–100) and visits at most 1024 rows; `next_cursor` is set whenever
rows remain. A space with no speakers returns an empty page.
([Registry](../../crates/brain-metadata/src/tables/lexical_postings.rs),
[read](../../crates/brain-ops/src/handlers/memory_speakers.rs).)

### GRAPH_FETCH — typed-graph export, not search

`GRAPH_FETCH` (`0x0163`) is the enumeration analogue for the *typed graph*: a
non-ranked, paginated export of the caller's `(namespace, space)` entities and
the edges between them, shaped as a node/edge set a graph-explorer UI renders
directly. Like MEMORY_LIST it does **not** run the retrieval pipeline.

The export is one ordered sequence of rows — each row one node or one edge —
walked over the space's own `(namespace, space)`-prefixed indexes:

1. every live entity as a node, with its readable name, open `entity_kind` and
   declared `type_qname` (absent for an open-type entity);
2. every current relation once, from its stored source (a symmetric relation
   once per pair), labelled with its open label or its relation type;
3. every current or contested statement of an entity subject, with its state:
   an entity object other than the subject is one `Fact` edge per statement,
   so two facts between one pair are two edges; a value object, or an object
   that is the subject itself, is a statement node plus its `HasStatement`
   edge (with `include_statements`), so no edge joins an entity to itself.
   Statement edges carry the readable predicate as `label` and the statement
   id, predicate qname and state in `statement`;
4. with `include_memories`, every memory of the space as a node followed by its
   `Mentions` edges and, with `include_memory_edges`, its memory↔memory edges
   (a symmetric kind once per pair).

`validity` keeps only relations and statements whose validity window passes
the filter ([relation edge filters](../04_wire_protocol/08_typed_graph_frames.md#relation-edge-filters)).
A page holds at most `limit` rows (`1..=500`) and its cursor is the position
of its last row, bound to the layer toggles and the validity filter, so every
row appears on exactly one page. An edge may name a node delivered on another
page; the client joins rows by their stable 16-byte ids. It never crosses the
`(namespace, space)` boundary.

### MEMORY_INSPECT — one memory's write story, not search

`MEMORY_INSPECT` (`0x0028`) is a single-memory point read: given one
`memory_id`, it returns that memory's text plus the durable **write-artifact
bundle** — the per-stage record of what the write built. It does **not** run
the retrieval pipeline; it is a keyed lookup, not a query. Where RECALL answers
*"what is relevant"* and MEMORY_LIST answers *"what is stored"*, MEMORY_INSPECT
answers *"how was this one memory built"*.

The response assembles the available anatomy from the scoped snapshot.
Durable artifacts use the Record, Keywords, Graph and Questions sections
([table layout](../10_metadata/02_table_layout.md#9a-the-memory-artifact-sections)).
The sync sections (record, keywords) are present the instant the write acks;
the graph fills in as the owner publishes the assertion set, and unfinished
sections are listed in `pending`. Inspection re-tokenizes stored text to
render its keyword terms. The vector is fetched separately only when
requested. Missing, foreign, forgotten and reclaimed memories return
`MemoryNotFound`. The read requires the `RECALL` capability bit.
([Inspect reader](../../crates/brain-ops/src/handlers/memory_inspect.rs#L346).)

With tracing, the read opens the bounded sealed per-memory assertion set
or terminal failed receipt in the authorized snapshot. It selects one page
per assertion and receipt collection, using each supplied cursor's position
in that collection's existing order. A continuation is valid only for the
publication and source revision that issued it. Occurrence, relationship
and posting diagnostics remain bounded live joins. The native
[request layout](../04_wire_protocol/05_frame_layouts.md#28-memory_inspect_req-0x28)
defines the paging controls.

#### In-transaction read-your-writes overlay

When `req.txn_id` is set, the txn's pending ENCODE buffer is overlaid on the committed retrieval result before the response is built:

- Tombstoned ids in the buffer drop committed hits.
- With an eligible cue vector, pending encodes can be scored against it and merged with the committed list.
- The combined list is re-sorted by similarity (descending); membership shaping then runs over it, bounded only by the `max_results` safety ceiling.

This is the single read-your-writes path; the same overlay runs whether or not a schema is active.

### 2. The arguments

#### cue_text

The query text. A cached query vector may drive the semantic lane when it
matches the scope and vector space used to read stored memories.

The cue can be a word, a sentence, or a longer document. Short cues may
be ambiguous and produce broad results.

#### space_id

The owning space. Returns are scoped to this space's memories.

**Under `act_as` the scope is the effective agent.** When the request carries the `act_as` field (a trusted service principal reading on behalf of a tenant agent; defined in [`../04_wire_protocol/04_handshake.md`](../04_wire_protocol/04_handshake.md) §"Per-request identity (`act_as`)"), the `space_filter` isolation scopes to the **effective** `(namespace, space_id)` named in `act_as`, never to the connection principal. A `RECALL` under `act_as` therefore returns the **effective identity's** memories only — never the service principal's own, and never any other tenant's. The isolation boundary follows the effective identity for every read, exactly as the write path stamps rows with it.

#### max_results

A **safety ceiling** on how many members a `Many` answer may carry — not a
ranking knob and not the criterion that shapes the answer. `0` ⇒ server default;
an explicit value caps the returned member count. A value above
`MAX_RECALL_RESULTS` = 1000 is **clamped, never refused**
(`crates/brain-ops/src/handlers/recall.rs:56,372-373`), so a caller cannot read
the returned count as "that is all there is". The answer's shape
(Single / Many / None) comes from the relevance band over the full candidate
pool (§3), never from this number.

#### filter

The filter is not a nested struct on the wire — the request carries each
dimension as its own field, so a client sets only what it means and the server
never has to tell an absent filter from an empty one:

| Field | Default | Meaning |
|---|---|---|
| `kinds: Vec<MemoryKind>` | empty | restrict to specific kinds |
| `speaker: Option<String>` | `None` | restrict to the indexed speaker |
| `entity: Option<WireUuid>` | `None` | restrict to the indexed entity |
| `state: MemoryListStateWire` | `current` | select current, superseded or restorable forgotten memories |
| `session_filter: Option<Vec<SessionId>>` | `None` | restrict to specific sessions; `None` spans the space |
| `salience_floor: f32` | `0.0` | minimum salience |
| `age_bound_unix_nanos: Option<u64>` | `None` | inclusive source-time lower bound for passage results |
| `as_of_record_time_unix_nanos: Option<u64>` | `None` | bi-temporal record-time anchor (§"time travel") |
| `confidence_threshold: f32` | `0.0` | drop results below this calibrated confidence |

Each list is capped at 1024 entries. There are **no `tags` and no `custom`
filter rules**: memories carry no client-defined tag set and no arbitrary
metadata map, so there is nothing for such a filter to match. Structured
attributes belong on entities and statements, which the typed-graph LIST ops
query directly.

There is likewise no `fingerprint_match` toggle. A shard serves one embedding
model; a memory stamped with a different fingerprint is not comparable against
the current query vector at all, so excluding it is not a filter the caller
opts into.

#### subject_name

An optional subject ranking hint matched against canonical names and aliases in
the authorized space. A blank hint enables bounded name detection in the cue.
An unknown explicit name leaves ordinary recall in effect. Subject ranking needs
a cue. A hint without a cue is accepted and does not change the answer. Claim
lookup uses only the caller-declared `resolved_cell`.

#### include_text

Controls the text fields of the hit and every exchange member. When false,
those fields are empty strings and a promoting assertion's quote text is
omitted. The structured time and permitted citation metadata remain available.

#### Exchange hydration

After ranking and the result limit, each kept hit carries its exchange in
session apply order. The matched member is always present and marked. A hit
written without a session has no session ordinal and its exchange contains
only the matched member.
Hydration reads at most two neighbour memory rows in the same generation
snapshot. Neighbours must be active, in the same session and custody
subject, and pass applicable source-time, record-time, kind and salience
filters. Transaction tombstones also hide neighbours. Each context member
supplies its own said-at, and its position remains session apply order.
The matched member receives the hit's promoting event time when present.
Only the matched member carries that assertion's evidence.

The sum of exchange-member text is capped at 2,048 UTF-8 bytes per hit.
The matched turn takes its share first, followed by the antecedent and
reply. Text is truncated on character boundaries. An eligible member
whose allowance is exhausted still carries its metadata.

#### include_edges

Whether each result carries its memory edges. Default false.

#### include_graph

One-hop memory-to-memory graph scoring is enabled by default.
Set `include_graph: false` to skip graph scoring.

#### trace

Opt-in structured observability (§21). When `true`, the **final** response frame
carries a populated `RecallTrace`. Zero-cost when false: the pipeline computes
the data either way but discards it unless asked.

#### txn_id

When set, RECALL overlays that transaction's buffered writes on the pinned
snapshot. Lexical, ANN, graph, and claim reads observe the transaction's own
pending encodes, links, and forgets. Without `txn_id`, RECALL reads only the
pinned generation snapshot.

#### scope

`Space` (the default). `Namespace` is refused; see "Recall scope" above.

### 3. The response

RECALL answers with memories — one, several, or none. The `answer_kind`
carries which; the memory list holds the members. There is no
retrieval-mechanism vocabulary in the response (no "episodic", no "grounded") —
how the router found the memories is an internal concern the caller never sees.

```rust
struct RecallResponseFrame {
    answer_kind: AnswerKind,          // Single | Many | None
    memories: Vec<MemoryResult>,      // 0 for None; see §"Lead vs. retained
                                       // membership" below for Single/Many —
                                       // the count is NOT always 1 / 2+
    is_final: bool,
    cumulative_count: u32,
    estimated_remaining: Option<u32>,
    trace: Option<RecallTrace>,       // final frame only, and only with trace: true
}

enum AnswerKind {
    Single,                           // exactly one memory is the answer
    Many,                             // several memories together are the answer
    None,                             // no memory answers the cue (explicit absence)
}

struct MemoryResult {
    memory_id: MemoryId,
    text: String,                     // empty unless include_text
    matched_question: Option<MatchedQuestion>,
    exchange: Vec<ExchangeMember>,    // ordered source turns with one matched member
    similarity_score: f32,            // raw cosine (provenance)
    confidence: f32,                  // calibrated, [0, 1]
    salience_now: f32,
    salience_initial: f32,            // what it was written with — decay is the difference
    kind: MemoryKind,
    space_id: SpaceId,
    session_id: SessionId,
    session_ordinal: Option<u64>,
    lifecycle: MemoryLifecycleWire,
    counts: Known<MemoryRowCounts>,
    pipeline: MemoryPipelineWire,
    ingested_at: u64,
    said_at: Option<SourceTime>,
    event_time: Option<PromotedEventTime>,
    lsn: u64,                         // "subscribe from when this was written"
    flags: u32,                       // ACTIVE 0x1, HARD_FORGOTTEN 0x2, CONSOLIDATED 0x4, DEDUP_BACKREF 0x8
    consolidated_at_unix_nanos: Option<u64>,  // Some only for a worker-produced summary
    edges_out_count: u32,             // denormalised, always present
    edges_in_count: u32,              // denormalised, always present
    contributing_retrievers: Vec<RetrieverName>,  // which lanes surfaced it
    fused_score: f32,                 // the post-fusion score it was ranked on
    rerank_score: Option<f32>,        // None unless a cross-encoder scored this hit
    edges: Option<Vec<EdgeView>>,     // if include_edges
    graph: Option<GraphEnrichment>,   // typed-graph enrichment; exact-space RECALL leaves it None
}
```

For writes in an extraction-disabled space, the `pipeline` projection reports
`skipped` for extraction and stages that depend solely on its output. Stages
that can run without extraction follow their normal pipeline states.

The response is a **frame**, not a single struct: the shape is shared with
PLAN's and REASON's streamed replies, and a RECALL's answer arrives in one frame
with `is_final: true`. There is no `partial` flag and no `total_candidates` on
the wire; the pre-filter pool size is visible only in
`RecallTrace.filter_chain.before` under `trace: true`.

With `txn_id`, lexical, ANN, and optional graph lanes run over the pinned
snapshot plus that transaction's buffered writes.

#### The membership band (how the shape is decided)

The answer set is the memories that fall inside a **relevance band** over the
full filtered candidate pool, not the top-K by rank:

- Let `top` = the best relevance score in the pool. A candidate belongs to the
  answer iff it clears both an absolute floor and a relative band around `top`
  (`score ≥ ABS_FLOOR` **and** `score ≥ top × REL_BAND`). Lexical- or
  graph-confirmed hits, and grounded source memories for a resolved
  subject/predicate, are admitted the same way.
- `answer_kind` is then pure cardinality of that set: `0 → None`, `1 → Single`,
  `2+ → Many`. When several members all assert the same value, the router may
  collapse them to a single `Single`.
- `max_results` (§2) only caps the size of a `Many`; it never turns a `Many`
  into a `Single` by truncation, and never suppresses the band.

#### Lead vs. retained membership (grounded commit)

When the typed-graph (grounded) answer is anchor-scoped, clears the strong-match
floor, and its source memory is cross-lane corroborated, its value is
**committed** as the lead: `answer_kind` is set from the committed shape
(`Single` for one committed value, `Many` for a committed enumerated set)
independently of the raw membership count, and the committed memory (or
memories, for a `Many` commit) is moved to the **front** of `memories` in
committed order.

Critically, the rest of the relevance-band membership is **retained below the
lead, never discarded** — a `Single` answer's `memories` can therefore contain
more than one entry. This is deliberate, not a defect: an incorrect commit
(wrong subject, stale value) can only **mis-order** the response, because the
real answer — if it's anywhere in the band — is still present in the retained
tail. Silently dropping the tail was tried and reverted after it caused a
grounded-first regression (a loose predicate-name match on the wrong subject
hijacked the answer with no episodic fallback to catch it).

The caller-facing contract is therefore:

- **`Single`**: `memories[0]` is the committed answer. Any further entries
  (`memories[1..]`) are the retained relevance band, not part of the
  answer — present for provenance/fallback, not for display as additional
  results. A client that wants "the answer, nothing else" reads only index 0.
- **`Many` via an uncommitted band** (no grounded commit fired): every entry in
  `memories` is part of the answer, per the pure-cardinality rule above — this
  is the common case and matches the original contract.
- **`Many` via a committed enumerated set**: the committed set leads (in
  committed/recency order); anything appended after it is the retained band,
  not part of the enumerated answer. The wire does not currently carry an
  explicit boundary count between the committed set and the retained tail — a
  client that needs to draw that line precisely should treat this case the
  same as the uncommitted `Many` (all of `memories` as answer-relevant) until a
  `lead_count`-style field is added; this is an open follow-up, not yet
  implemented.

Absence is explicit (`None`, empty list), never a fabricated guess.
`MemoryResult.similarity_score`, `fused_score` and `contributing_retrievers` are
**provenance** — they say why a member surfaced; they are not a ranking the
caller is expected to re-sort or threshold.

### 4. Score semantics

Score = `1 - cosine_distance(cue_vec, mem_vec)` for normalized vectors.

Range: typically 0 to 1 in practice (vectors don't usually point opposite). 1.0 means identical; 0.0 means orthogonal; negative means opposite (rare).

Heuristic interpretation:
- > 0.9: very similar (often near-duplicate).
- 0.7-0.9: similar topic, related content.
- 0.5-0.7: same general area.
- < 0.5: weakly related.

These aren't strict thresholds; they depend on the model and the corpus. The
request field that applies a floor is `confidence_threshold`, and it filters on
calibrated confidence, not on raw cosine.

### 5. The small-answer case

A `Single` answer, or a `Many` with only a handful of members, is normal — the
band admits exactly the memories that answer the cue, however few. This is
common for:
- Small or new agents.
- Selective filters.
- Very specific cues.

It's not an error, and it is not "fewer than requested" — there is no requested
count. `max_results` only caps the upper end.

### 6. The `None` case

`answer_kind = None`, empty member list. Possible if:
- The agent has no memories.
- All memories are tombstoned.
- All memories have a different model fingerprint (after a model upgrade).
- The filter is too restrictive.

The response is an empty list, not an error.

### 7. Filter semantics

For exact-space passage RECALL and QUERY_EXPLAIN, an explicit empty
`session_filter` is normalized to an omitted filter before cue validation.
Both forms span all sessions in the effective space. A blank cue still
requires another supported selector. Nonempty session lists restrict
matches to the listed sessions and are subject to the existing entry cap.

After request normalization, filters are AND-combined:

```
result matches filter ⇔
  (kinds is empty          or result.kind    ∈ kinds)
  AND result matches speaker, entity and state
  AND (session_filter is None or result.session ∈ session_filter)
  AND result.salience ≥ salience_floor
  AND result.confidence ≥ confidence_threshold
  AND (age_bound_unix_nanos is None or said_at_meets_lower_bound(result, age_bound_unix_nanos))
```

Values within a list are OR-combined. Exact-space memory eligibility applies
`kinds`, `speaker`, `entity` and `state` before ranking. `current` selects
live memories that have no replacement, and `superseded` selects live
memories that have a replacement. `forgotten` selects soft-tombstoned
memories whose restore deadline under the configured forget grace is strictly
after the snapshot read time. The exact-space semantic lane scores them
using their stored vectors. Hard-forgotten and erased memories are ineligible.
([Recall handler](../../crates/brain-ops/src/handlers/recall.rs#L699).)

### Matched question

A hit's `matched_question` is the stored answered question that brought the
memory into the recall: among the question documents the statement lanes
admitted for that memory, the best-ranked one of the most specific lane — the
answered-question vector lane first, then the question-subject lane (both
traced as the `hype` lane), then lexical matches on question text. It carries
the question text, its ordinal among the memory's stored questions (the order
MEMORY_INSPECT lists them), `source = hyde` and `answer_range`, the half-open
byte range of the memory text that answers it. It is null when no stored
question of the memory was admitted, when the question was replaced since, or
when the caller's keys cannot open it. Several statement lanes share the
`Statement` retriever name; each trace retriever entry names its `lane`.

### Time axes

- **Source time.** Passage age filters and source chronology use the
  memory's `said_at`. A source-time constraint requires comparable time.
  The Unix lower bound compares the supplied instant's nanoseconds.
  Chronological ranking uses known source precision and its existing stable
  tie-breakers when no comparable source order is available.
- **Assertion event time.** Event constraints use the matched posting's
  resolved assertion interval on a comparable time basis. A missing,
  unknown or incomparable time or a bound that proves only relative order
  cannot satisfy a known-interval constraint. For a window, use interval
  overlap with half-open bounds.
- **Recorded time.** The memory's server-stamped write time drives
  created-time list ranges. Record-time anchors select the applicable
  recorded state and can supply the recency reference clock.

A civil source time of 2022-11-11 00:06 at minute precision can anchor an
assertion to the previous day, the civil interval [2022-11-10, 2022-11-11)
at day precision. The source time and interval retain their own precisions
and remain civil. An event constraint on an instant axis needs comparable
instant bounds.

Event-promoting lanes carry the assertion ID and resolved time from the
posting through fusion to the hit and matched exchange member. The ID
includes the memory, derivation generation and assertion ordinal. Two
assertions in one utterance can have different event times. Each query's
selected posting determines the returned interval, precision, approximation
and anchor. When citation visibility allows, the mapper slices the quote
from the hydrated source utterance. Contextual neighbors carry their own
said-at, and contribute no event time from the promoting assertion.
See the [native recall response](../04_wire_protocol/05_frame_layouts.md#39-recall_resp-0xa1).

### 8. Embedding-fingerprint scoping

RECALL only ever compares memories carrying the shard's current model
fingerprint. Cross-model cosine is not meaningful, so this is not a filter the
caller opts into and there is no flag to relax it. Memories stamped with a
retired fingerprint become searchable again by migrating them
using the [model cutover procedure](../07_embedding/06_model_cutover.md).

### 9. The "salience" effect

Salience is a **filter**, not a ranking term. `salience_floor` excludes
memories below the threshold; above it, a more-salient memory does not outrank
a less-salient one.

Keeping it out of ranking is deliberate. Salience decays on a schedule the
caller does not control, so folding it into relevance would make the same cue
return a different order tomorrow for reasons unrelated to the cue.

### 10. The "recency" effect

Recency **is** a ranking term, but a deliberately small and conditional one.

- **Additive, at RRF scale.** One top-rank retriever contributes `w / (k + 1)`
  to `fused_score`. The recency term is
  `temporal_weight · (1 / (k + 1)) · decay`, so at the default
  `temporal_weight = 0.5` the freshest possible memory earns at most *half of
  one* top-rank vote. It is a tie-breaker, never a signal that overrides
  genuine relevance.
- **It uses the same `k` the fusion used** — k=30 for exact-space RRF, so a
  half top-rank vote is `0.5 / 31 ≈ 0.016`.
  `temporal_weight` is the `temporal` field of `PerRetrieverWeights` — the
  reserved fourth weight. This boost is the only thing that reads it; there is
  no temporal retriever for it to weight.
- **Exponential decay on source said-at.** `decay = 0.5^(age / half_life)`
  with a 90-day half-life. Compute age from comparable source time at its
  known precision. A future date saturates at full freshness. A missing or
  incomparable source time contributes no recency boost.
- **Gated on a temporal signal.** It is applied only when the query actually
  cares about time — a temporal expression in the cue, an explicit time filter,
  or an `as_of` anchor. Applying it unconditionally would quietly penalise
  timeless facts; "what is my wife's name" has no recent answer.
- **Folded in after the filter chain and before rerank**, so a fresh memory both
  enters the rerank window and carries its recency into the rerank blend.

Memory hits only. Statements and relations carry their own bi-temporal
validity, which the filter chain already resolves, and are left untouched. Brain doesn't auto-favor recent memories.

A caller can use `age_bound_unix_nanos` as a hard source-time lower bound
on the filter chain.

### 11. The "session boost" effect

The agent might want to restrict the answer to the current session. Use a single
RECALL with explicit `session_filter: Some([current])` — the filter chain scopes
the candidate pool before membership runs. The agent does not merge or re-rank result
lists in its own layer; the DB returns the answer.

### 12. Exact-space routing

RECALL is served by the one shard owning the exact space and never fans out
across shards. `Namespace` scope is refused.

### 13. Latency

Design targets for a single-shard read with no complex filter — no RECALL
percentile has been measured:

- p50 target: ~10 ms.
- p99 target: ~25 ms.

Latency scales with the candidate pool each lane fans out over and with filter
complexity, not with a caller-chosen result count — there isn't one.

**Each lane's candidate ceiling is a fixed recall work limit, not a caller
choice.** The exact vector scan reads at most 4,096 rows, the lexical lane ranks
at most 65,536 candidates, and the statement lane at most 1,000
(`crates/brain-planner/src/recall_limits.rs:1-10`). A larger answer set (a
broad `Many`) costs marginally more to project, and nothing more to retrieve.

### 14. Throughput

Target, not a measurement: ~5K-20K RECALLs per second per shard. Bounded by

- local cue lookup and lexical and structured search over bounded candidate pools,
- vector search when an eligible cached query vector is available,
- graph and claim work under their request-specific limits.

Shards are the unit of parallelism, so higher throughput means more shards.

### 15. The "include_text=true" cost

Including text fetches each result's text from the metadata store:

- Per-member cost: ~5-20 µs (cache-dependent).
- A handful of members: ~100 µs additional; a broad `Many`: proportionally more.

For very large texts (~MB each), the response size grows correspondingly.

### 16. Graph scoring cost

Graph reach uses incident-edge index ranges and point lookups for peer
visibility. Work follows the seed, fan-out and query entry limits; the second
hop spends at most 63 index reads.

### 17. The "include_edges=true" cost

One edge-table range scan per result, in both directions. Cheap for ordinary
memories; proportional to fan-out for a heavily-linked one.

### 18. The "ids-only" default

A client that wants just ids and scores does nothing: `include_text`,
`include_edges` default to false. Graph scoring is independent of which payloads
the response carries.

### 19. The `None` semantics

`answer_kind = None` is Brain's explicit "no memory answers this" — absence is a
first-class answer, never a fabricated guess. Possible causes:

- The agent has no relevant memories.
- The cue is unusual (nothing clears the relevance band).
- The filter is too tight.

Brain doesn't distinguish these causes on the wire. The agent decides what to do
— broaden the cue, relax the filter, or accept the `None`.

### 20. No client-side re-ranking

Brain does not expose a "fetch a broad top-K and re-rank on the agent side"
pattern — that is the SaaS-search shape this DB rejects. The heavy lifting
(fusion, rerank, membership) happens server-side at read time; the answer comes
back already shaped (Single / Many / None). The agent consumes the answer, it
does not re-sort or threshold a candidate list. `MemoryResult.similarity_score`
and `fused_score` are provenance, not a ranking the caller is expected to act
on.

### 21. The RECALL trace (`trace: true`)

RECALL carries the same `trace: bool` observability toggle used across the read
primitives (see [`02_write_pipeline.md`](02_write_pipeline.md) §17, "API
convention — `wait` for writes, `trace` for reads" — a read has nothing to wait
for, so it carries a single boolean rather than a `wait`-shaped enum). The
default, `trace: false` (the common case, omitted from the wire map), is the
fast path described in §1-§20 above, unchanged: the response's trace field is
`None`, and the pipeline pays nothing for it — no per-item collection, no extra
allocation, no shape change to the hot path.

`trace: true` returns a populated `RecallTrace` describing every stage of the
pipeline in full per-item detail: not just the aggregate counts a caller could
already infer from the final answer, but which specific candidate each
retriever lane surfaced, which specific memory each filter step dropped, and
exactly what the cross-encoder reordered. There is one knob, not two — a caller
opting into tracing always gets the full per-item picture; there is no
separate size-minimized or id-only detail level to request instead.

```rust
struct RecallTrace {
    retrievers: Vec<RecallTraceRetriever>,
    filter_chain: RecallTraceFilterChain,
    rerank: Option<RecallTraceRerank>,  // None when no cross-encoder is loaded
    total_latency_ms: f64,
    fusion: Option<RecallTraceFusion>,  // full-detail only; None if fusion produced nothing
    diagnostics: RecallTraceDiagnostics,
}
```

#### 21a. Per-retriever candidates

Each lane that runs reports its terminal status, latency, candidate count, and
configured work limit. The trace includes lexical and semantic (ANN) lanes,
plus Graph when graph scoring runs. Cell lookup results appear in `claims`.
Assembly records graph-only admissions and statement-sourced results. It also reports sampled candidates
for lanes that produce ranked items:

```rust
struct RecallTraceRetriever {
    name: RetrieverNameWire,
    lane: RecallTraceLane,                  // memory_lexical | semantic | statement_lexical | statement_vector | hype | typed_graph
    status: RecallTraceRetrieverStatus,     // Success | Skipped | Timeout | Failure
    status_detail: String,                  // skip reason / error message
    latency_ms: f64,                        // 0.0 when skipped
    candidate_count: u32,                   // aggregate count, always present
    candidates: Vec<RecallTraceCandidate>,  // full-detail only
}

struct RecallTraceCandidate {
    memory_id: WireMemoryId,
    text: String,      // full-detail only; truncated server-side
    score: f32,        // this lane's own raw score for this item
}
```

`candidates` is empty on `trace: false` and holds the lane's raw hits **before**
RRF fusion, in the lane's own rank order, on `trace: true` — the same
population `candidate_count` already summarized, now with id, text, and score
attached instead of collapsed to a length. This is what makes it possible to
see, e.g., that the lexical lane surfaced memory X at rank 3 with its own
BM25-derived score of 0.42, independent of whatever rank X ended up at after
fusion.

#### 21b. Per-filter-step drops

The filter chain's survivor counts (`before`, `after_salience`, `after_type`,
`after_temporal`, `after_confidence`, `after_tombstone`, `after_supersession`,
`after_as_of`, `after_summary`, `after_limit`) are always present, regardless of
`trace`. `before` counts every fused candidate. Each step also carries exactly
which ids it removed, so every fused candidate is either returned or named in
exactly one drop list (each list holds at most 64 ids; the counts are exact).
Four of the drop lists are plain memory-id lists; the others are kind-tagged,
because they can drop `Statement` and `Relation` items too — not just `Memory`
ones:

```rust
struct RecallTraceFilterChain {
    before: u32,
    after_salience: u32,   // salience at the read time reaches `salience_floor`
    after_type: u32,
    after_temporal: u32,
    after_confidence: u32,
    after_tombstone: u32,
    after_supersession: u32,
    after_as_of: u32,
    after_summary: u32,    // Consolidated memories trailing all their sources withheld
    after_limit: u32,
    // full-detail only; empty on trace: false and on any step that dropped nothing
    dropped_by_salience: Vec<RecallTraceDroppedId>,
    dropped_by_type: Vec<WireMemoryId>,
    dropped_by_temporal: Vec<WireMemoryId>,
    dropped_by_confidence: Vec<WireMemoryId>,
    dropped_by_tombstone: Vec<WireMemoryId>,
    // kind-tagged — see below
    dropped_by_supersession: Vec<RecallTraceDroppedId>,
    dropped_by_as_of: Vec<RecallTraceDroppedId>,
    dropped_by_summary: Vec<RecallTraceDroppedId>,
    dropped_by_limit: Vec<RecallTraceDroppedId>,
}

/// One id a filter-chain step dropped, tagged with which item-kind
/// id-space it belongs to.
struct RecallTraceDroppedId {
    kind: RankedItemKindWire,
    id: u128,
}

enum RankedItemKindWire {
    Memory = 0,
    Statement = 1,
    Entity = 2,
    Relation = 3,
}
```

An empty `dropped_by_*` Vec means that step removed nothing at all (the
survivor count didn't shrink between the prior step and this one); a non-empty
one names precisely which ids that step removed. This is the difference
between knowing "confidence filtering went from 26 to 25" and knowing
"confidence filtering dropped memory `<id>`" — the latter is what turns "why
didn't memory X make the answer" from a guess into a lookup.

Exact-space RECALL records graph-only candidate admissions in
`trace.assembly.graph_only`. Cell lookup results appear in `claims`.
`dropped_by_type` / `dropped_by_temporal` / `dropped_by_confidence` /
`dropped_by_tombstone` stay plain `Vec<WireMemoryId>` because, for RECALL,
these four steps only ever drop `Memory` items in practice. The remaining
three are different in kind, not just in practice:

- **Supersession** is a concept the filter code defines as not applying to
  `Memory` / `Entity` at all — `filter_supersession` passes those two kinds
  through unconditionally ("Memory / Entity have no supersession concept"),
  so any live supersession drop is definitionally a `Statement` or
  `Relation`.
- **As-of** (bi-temporal record-time filtering) is scoped narrower still:
  only `Statement` carries a record-time invalidation timestamp today —
  `filter_as_of` passes `Memory` / `Entity` / `Relation` through because
  bi-temporal validity is "a statement-layer property today" — so an as-of
  drop is definitionally a `Statement`.
- **Salience** and **summary** drops are always `Memory` items; they share
  the kind-tagged shape so every drop list a caller joins on reads the same.
  The salience step runs first, on the fused list; the summary step runs after
  weighing (§ "Consolidated memories rank on their own score").
- **Limit** truncation runs last, after all the filters, over the fully
  fused-and-filtered survivor list, which by then can hold any item kind
  that made it through the chain — so its drops need the same kind tag as
  supersession and as-of, for the same reason (a plain `WireMemoryId` can't
  represent a dropped `Statement` or `Relation`).

#### 21c. Pre-/post-rerank order

```rust
struct RecallTraceRerank {
    applied: bool,
    candidates: u32,
    latency_ms: f64,
    before_order: Vec<WireMemoryId>,  // full-detail only: fused order immediately before rerank
    after_order: Vec<WireMemoryId>,   // full-detail only: final order after the cross-encoder
}
```

`before_order` and `after_order` show exactly what the cross-encoder moved —
not just that it ran (`applied`) and how many candidates it scored
(`candidates`), but the concrete before/after permutation. Both are empty on
`trace: false`, when `rerank` is `None` (no cross-encoder loaded on this
shard), and when `applied = false` (loaded, but nothing in the fused list had
fetchable text to score).

#### 21d. Per-fused-item lane contribution

```rust
struct RecallTraceFusion {
    items: Vec<RecallTraceFusionItem>,
}

struct RecallTraceFusionItem {
    memory_id: WireMemoryId,
    rrf_score: f32,
    lane_scores: Vec<(RetrieverNameWire, f32)>,
}
```

`RecallTrace.fusion` has no aggregate-count precedent — nothing in the
`trace: false`-equivalent counts summarized fusion below the per-retriever
level at all. On `trace: true`, for each item RRF admitted to the candidate
pool, `lane_scores` lists the lanes that contributed and each lane's raw score.
The trace also reports lane candidate counts and limits, graph-only admissions,
and statement-sourced items. `fusion` is `None` when tracing was not requested
or when fusion produced no items.

#### 21e. Why full detail, not counts-only or id-only

Tracing exists to debug recall accuracy — to answer "why did memory X end up
in, or stay out of, the answer," which an aggregate count can never answer.
Because `trace: true` is opt-in and only exercised by a caller who has already
decided the extra cost is worth it (an eval harness, a debugging console — never
the default production path), the trace returns full per-item detail, including
text, rather than a size-minimized id-only variant. This mirrors
`include_text`'s existing per-final-result fetch (§2, "include_text"), just
applied to every stage's candidates instead of only the final answer set.

## PLAN

The PLAN primitive: find paths through the memory graph from a starting state to a goal.

### 1. Semantic contract

```
PLAN(start, goal, budget, strategy_hint?, session_filter?, request_id?, txn_id?, trace?, act_as?)
  → stream of PlanResponseFrame
```

The space owner serves PLAN and requires the `RECALL` grant. With `txn_id`
it reads the transaction's snapshot, including its pending writes; an
unknown transaction, or one begun in another space, is `TxnNotFound`. See
[transaction operation semantics](04_transactions.md#5-operation-semantics-within-a-transaction).

`start` and `goal` are each a `PlanState` — one of
`ByMemoryId(MemoryId)`, `ByText(String)` or `ByVector { offset, dim }`. There is
no separate "goal text" field and no `space_id` field: the space comes from the
connection's identity.

Brain:

1. Resolves each endpoint. `ByMemoryId` is used directly. `ByText` runs a small ANN search (K = 5, `ef` = 32) to anchor the endpoint at its nearest memories. `ByVector` reads the bytes off the request frame.
2. Traverses the edge graph from both sides, alternately expanding the smaller frontier by one hop (bidirectional BFS), scanning `edges_out` forward and `edges_in` backward, filtered to the plan's edge kinds.
3. Scores each candidate path and emits them score-descending, one frame per path, followed by a terminal frame.

A "path" is a sequence of memories connected by edges, leading from a start memory to a goal memory.

### 2. The arguments

#### start / goal

Each a `PlanState`: `ByMemoryId`, `ByText` or `ByVector`. Both are **required** —
there is no "use my recent high-salience memories" default, and no implicit
current state. A caller with no explicit start passes the text it would have
described.

#### budget

The one cost control, and it carries all three dimensions:

```rust
struct PlanBudget {
    max_steps: u32,              // traversal depth — must be > 0, ≤ max_traversal_depth (10)
    max_wall_time_ms: u32,
    max_branches_explored: u32,  // must be > 0, ≤ max_branches_explored (32)
}
```

Both caps are **refusals, not clamps**: `max_steps = 0`, `max_steps > 10`,
`max_branches_explored = 0` and `max_branches_explored > 32` each come back as
an invalid-argument error naming the field
(`crates/brain-planner/src/planner/path.rs:67-101`). The branch ceiling is 32
because that is the width the hosted surface runs, and because a `trace: true`
response carries one explored node per branch with that node's untruncated text.

#### strategy_hint

Optional `PlanStrategy`: `Auto` (the default when absent), `AStar`, `Mcts`,
`AttractorRollout`.

#### session_filter

Optional list of sessions to scope the traversal to.

#### trace

Opt-in structured observability. §19.

#### What PLAN does not carry

No `edge_kinds`: the traversal's edge set is the planner's, fixed at
`[Caused, FollowedBy, ContinuedBy]` (`default_plan_edge_kinds`,
`crates/brain-planner/src/plan/path.rs`) — **three** kinds. There is no request
field through which to change it.

No `max_results`: the returned-path cap is `ScoringStep::default().top_n` = 10,
also the planner's. `max_branches_explored` bounds how many candidate paths the
traversal accumulates (at least 8), which is a different number.

No `scoring` weights and no `PlanScoring` type: all three score components are
on, unweighted (§10).

### 3. The response

```rust
struct PlanResponseFrame {
    steps: Vec<PlanStep>,
    is_final: bool,
    plan_status: Option<PlanStatus>,     // terminal frame only
    trace: Option<PlanTrace>,            // terminal frame only, and only with trace: true
}

struct PlanStep {
    step_index: u32,
    memory_id: MemoryId,
    text: String,
    transition_kind: TransitionKind,
    confidence: f32,
    estimated_distance_to_goal: f32,
}
```

**One frame per scored path**, in score-descending order, then exactly one
terminal frame carrying `plan_status` and `is_final: true`. The terminal frame
is always emitted — a plan that found nothing is a single terminal frame, so a
client sees exactly one final frame however much the executor produced.

The response carries neither the resolved start/goal anchor sets nor an
aggregate confidence: a path's steps are the answer, and each step carries its
own `confidence` and `estimated_distance_to_goal`. A caller that wants to see
which memories the endpoints resolved to reads the trace's explored roots
(§19a).

### 4. Path semantics

A path of length 3:

```
start_memory --CAUSED--> A --FOLLOWED_BY--> B --PART_OF--> goal_memory
```

The path connects (start_memory ≈ starting_state) to (goal_memory ≈ goal). Intermediate nodes are stepping stones.

The score reflects:
- Path length (shorter is generally better).
- Edge weights along the path.
- Salience of intermediate nodes.

### 5. Bidirectional BFS

The traversal:
- Forward: from each starting memory, follow edges in their forward direction.
- Backward: from each goal memory, follow edges in their reverse direction.
- Intersect: when forward and backward frontiers meet, a path is found.

Bidirectional cuts the cost from O(b^d) to O(b^(d/2)), where b is branching factor and d is depth.

For typical agent graphs (b≈8, d=4): ~64 nodes explored each way vs ~4000 unidirectional.

### 6. The "no paths found" case

If no path exists within `budget.max_steps`, the reply is a single terminal
frame: `steps: []`, `is_final: true`, and a `plan_status` saying why the search
ended. There is no error.

To see what was attempted — which memories each endpoint resolved to, and how
far the BFS got from each — set `trace: true` and read `PlanTrace.explored`
(§19a). That is the only surface that reports it.

### 7. There is no implicit start

`start` is required. Brain does not substitute "the agent's recent high-salience
memories" for a missing endpoint, and there is no recency window or salience
top-K behind the op.

What a caller does have is a cheap way to express a fuzzy start:
`PlanState::ByText`, which anchors the endpoint at the five memories nearest the
text. That is the soft-start shape — explicit, and visible in the trace.

### 8. The "goal not encoded yet" case

The goal is a text description; it doesn't need to be a stored memory. Brain embeds the goal text and finds nearby memories as anchors for the goal side of the BFS.

If no memory is similar to the goal (low scores), the BFS has weak goal anchors. PLAN may return no paths.

### 9. Edge direction semantics

Edges have a defined direction (see [02.05 Edges](../02_data_model/05_edges.md)):

PLAN traverses three of the kinds:

| Edge kind | Forward semantic | PLAN traverses |
|---|---|---|
| `Caused` | source led to target | yes |
| `FollowedBy` | source then target | yes |
| `DerivedFrom` | target derived from source | no |
| `SimilarTo` | semantically close (symmetric, stored both ways) | no |
| `Contradicts` | they oppose (symmetric, stored both ways) | no |
| `Supports` | source supports target's claim | no |
| `References` | source mentions target | no |
| `PartOf` | source is part of target | no |
| `Supersedes` | source states a newer value of target's fact | no |
| `ContinuedBy` | target is the next memory of source's thread | yes |

PLAN's forward traversal follows edges in their forward direction; backward traversal goes against. So a path:

```
A --CAUSED--> B
B --FOLLOWED_BY--> C
```

is "A caused B, then B was followed by C". Logical forward sequence.

### 10. Path scoring

```
score = length_score × edge_score × salience_score

length_score   = shorter is better
edge_score     = geometric mean of the path's edge weights
salience_score = geometric mean of the path's node saliences
```

All three components are on. `ScoringStep` carries them as three booleans —
`include_length_score`, `include_edge_weight_score`, `include_salience_score` —
not as weights, and the planner sets all three `true` on every request. There is
no request field that turns one off or tilts the mix.

Brain emits paths score-descending and truncates to `top_n` = 10.

### 11. The two caps, and what each one bounds

There is no per-endpoint-pair rule. Two numbers bound the result, and they do
different jobs:

- `budget.max_branches_explored` (caller-set, ≤ 32) bounds how many **candidate paths the traversal accumulates** — at least 8, whatever the caller passes.
- `top_n` = 10 (the planner's, not a request field) bounds how many **scored paths are emitted**.

So a traversal can find more meeting points than the stream reports. A caller
that needs to know which ones the cap dropped sets `trace: true`:
`PlanTrace.meeting_points` lists every connection the frontiers made, each
tagged `included_in_result` (§19b).

### 12. Latency

Design targets for `budget.max_steps = 4` — no PLAN percentile has been
measured:

- p50 target: ~30-50 ms.
- p99 target: ~80-100 ms.

The cost is dominated by:
- two cue embeddings, for whichever endpoints are `ByText`;
- two anchor ANN searches (K = 5, `ef` = 32);
- the bidirectional BFS itself.

At `max_steps = 8` it can reach 200+ ms. Before any of it runs, the planner
estimates the cost from `(max_steps, max_branches_explored)` and refuses the
request if the estimate exceeds `PlannerConfig::cost_budget_ms` — 1000.0 by
default, a compile-time field rather than a TOML key. See
[12.03 Cost Estimation](../12_query_optimizer/03_cost_estimation.md).

### 13. Inspecting a PLAN's internals

`PlanRequest` carries no `explain` field. The mechanism for inspecting a
PLAN's internals is the `trace: bool` flag — see §19, "The PLAN trace
(`trace: true`)" — which returns the full BFS-explored node set (both
directions) and every meeting point found, including ones the `max_paths`
cap excluded from the result.

### 14. Why the traversal set is `Caused`, `FollowedBy` and `ContinuedBy`

Those three are the forward edges: `Caused` asserts that the source produced
the target, `FollowedBy` that the source preceded it on the timeline, and
`ContinuedBy` that the target is the next memory of the source's thread — the
same subject, fact or relation, across sessions and time gaps. Thread links
are `CONTINUED_BY` edges, never `FOLLOWED_BY`. A chain of any of them reads as
progression, which is what a plan is.

The others are associative or structural. `DerivedFrom` and `PartOf` point at
provenance and composition, not at movement; `SimilarTo` and `References` say two
memories are about the same thing; `Supports` and `Contradicts` are evidence
relations, which is REASON's traversal, not PLAN's. Walking them would return
paths that connect without going anywhere.

For exploratory queries ("what's related to my goal?"), use REASON.

### 15. The "stale plan" caveat

A PLAN's results reflect the current state of the graph. If the agent encodes new memories or links between calls, subsequent PLANs may give different results.

Brain doesn't cache PLAN results. Each call reads the current edge rows.

A memory is addressable as soon as its encode acks. An edge takes longer than
its own commit to become traversable: `LINK` is durable on return and the row is
committed, but the graph retriever's view of it lags — see
[`07_consistency.md`](07_consistency.md) §8. An edge a background stage derived
is applied at the link commit. The lifecycle journal's `Completed` reports
when the edge obligation settles.

### 16. The "self-loop" guard

The traversal avoids self-loops:

- A path doesn't visit the same memory twice.
- The forward and backward expansions skip already-visited nodes.

This prevents infinite loops in cyclic graphs.

### 17. Failure modes

#### NoPathsFound

Not technically a failure — the response just has empty `paths`. The agent should handle this gracefully.

#### `InvalidArgument` (0x0040)

`budget.max_steps` is 0 or above 10, or `budget.max_branches_explored` is 0 or
above 32. The error names the field. These are refusals, not clamps.

#### `QueryOverBudget` (0x0161)

The planner's cost estimate from `(max_steps, max_branches_explored)` exceeds
`PlannerConfig::cost_budget_ms` (1000.0 by default). Refused before the
traversal runs, so it costs nothing. The caller lowers `max_steps` or
`max_branches_explored`.

#### `QueryTimeout` (0x0160)

The traversal exceeded `budget.max_wall_time_ms`. There is no `partial` flag on
the frame: what the executor found is emitted as ordinary path frames, and the
terminal frame's `plan_status` is what says the search was cut short.

### 18. The "PLAN as discovery" use case

PLAN is most useful when:

- The agent has built up a graph of CAUSED, FOLLOWED_BY, etc. relationships.
- The agent has a clear goal and wants to find a path.
- The graph is dense enough that paths exist.

For sparse graphs (few edges), PLAN often returns no paths. The agent should use RECALL or REASON instead.

For text-only memories without edges, PLAN is mostly useless. The graph is the planning substrate.

### 19. The PLAN trace (`trace: true`)

PLAN carries the same `trace: bool` opt-in observability toggle as RECALL
(§21 above) and REASON (§20 below): `pub trace: bool` on `PlanRequest`,
defaulting to `false` and omitted from the wire map in that case. The default
path is byte-for-byte unchanged — the bidirectional BFS already tracks full
per-node visited-map state and per-neighbor alignment scores internally, but
today collapses them to a scalar `nodes_explored` count and a capped
`meeting_points` list before they reach the wire; `trace: false` continues to
discard that detail with zero extra allocation.

`trace: true` populates `PlanResponseFrame.trace: Option<PlanTrace>` on the
**final** frame only (`is_final: true`); intermediate streamed `PlanStep`
frames are unaffected.

```rust
struct PlanTrace {
    explored: Vec<PlanTraceNode>,
    meeting_points: Vec<PlanTraceMeetingPoint>,
}
```

#### 19a. Explored nodes (both BFS directions)

```rust
struct PlanTraceNode {
    memory_id: WireMemoryId,
    text: String,
    direction: PlanTraceDirection,   // Forward (rooted at start) | Backward (rooted at goal)
    depth: u32,
    parent_edge: Option<WireMemoryId>,  // None for the root of each direction
    alignment_score: Option<f32>,       // set when order_by_goal_proximity scored this node
}
```

`explored` is the full visited-map contents of `run_bidirectional_bfs`
(`brain-planner/src/executor/path.rs`), from **both** the forward search
(rooted at `start`) and the backward search (rooted at `goal`) — not just the
scalar `nodes_explored` count the non-traced response already reports. Each
entry carries which direction found it, its BFS depth, the id of the parent
node it was reached from (`None` only for the two roots), and — when
`order_by_goal_proximity` scored it — the per-neighbor alignment score that
today is used only to reorder candidates and otherwise discarded.

#### 19b. Meeting points (found vs. included)

```rust
struct PlanTraceMeetingPoint {
    memory_id: WireMemoryId,
    text: String,
    included_in_result: bool,
}
```

Every node where the forward and backward frontiers connected is listed,
whether or not it survived the `max_paths` cap. `included_in_result: true`
marks the meeting points that made it into a returned `Path`; `false` marks
ones the cap dropped. This turns "why didn't the shorter path show up" into a
lookup instead of a guess — the meeting point is visible in the trace even
when the response's `paths` list doesn't contain it.

## REASON

The REASON primitive: find supporting and contradicting memories for a query.

### 1. Semantic contract

```
REASON(observation, depth, confidence_threshold, max_inferences,
       budget_wall_time_ms, session_filter?, request_id?, txn_id?, trace?, act_as?)
  → stream of ReasonResponseFrame
```

The space owner serves REASON and requires the `RECALL` grant. With `txn_id`
it reads the transaction's snapshot, including its pending writes; an
unknown transaction, or one begun in another space, is `TxnNotFound`. See
[transaction operation semantics](04_transactions.md#5-operation-semantics-within-a-transaction).

`observation` is an `ObservationInput` — `ByMemoryId(MemoryId)` or
`ByText(String)`. There is no separate query-text field and no `space_id` field.

Brain:

1. Resolves the observation. `ByText` embeds and runs an ANN search; `ByMemoryId` starts from that memory.
2. Walks outward from the base set along `[Supports, DerivedFrom]` for supporting evidence.
3. Walks outward along `[Contradicts]` for opposing evidence.
4. Scores and trims each side, and emits inference steps.

### 2. The arguments

#### observation

The claim or question, as `ByText` or `ByMemoryId`. Brain doesn't parse text as a
logical proposition — it's text to embed and look up.

#### depth

How many hops the outward walk takes. Must be > 0 and at most
`max_traversal_depth` = 10; outside that range it is **refused**, not clamped.

#### max_inferences

Bounds how many candidate paths each of the two traversals accumulates — at
least 8, whatever the caller passes.

#### confidence_threshold

Drop evidence scoring below this. Must be in [0, 1].

#### budget_wall_time_ms

The traversal's wall-clock bound.

#### session_filter

Optional list of sessions to scope the walk to.

#### trace

Opt-in structured observability. §20.

#### What REASON does not carry

No `max_supporting` / `max_contradicting`: the per-side trim is the planner's
`AggregationStep`, **5 and 5**, fixed
(`crates/brain-planner/src/plan/reason.rs:47-55`). `max_inferences` bounds the
traversal, not the returned sides.

No `include_text`: `InferenceStep` carries a rendered `claim` string
unconditionally, and the supporting / contradicting sides are id lists. There is
no text toggle because there is no per-evidence text field to toggle.

No `confidence_min`: the field is `confidence_threshold`, and it filters on the
evidence score, not on raw cosine.

### 3. The response

```rust
struct ReasonResponseFrame {
    inferences: Vec<InferenceStep>,
    is_final: bool,
    reason_status: Option<ReasonStatus>, // terminal frame only
    trace: Option<ReasonTrace>,          // terminal frame only, and only with trace: true
}

struct InferenceStep {
    step_index: u32,
    claim: String,                       // the rendered claim this step asserts
    supporting_memories: Vec<MemoryId>,
    contradicting_memories: Vec<MemoryId>,
    confidence: f32,
    inference_kind: InferenceKind,
}
```

Evidence is **per inference step**, not two top-level lists: each step names the
memories supporting and contradicting its own claim, and carries its own
`confidence`. There is no `EvidenceItem` type, no top-level aggregate confidence,
no `base_memories` field, and no per-item `edge_path` or graph distance on the
wire.

Those last three are trace-only. `ReasonTrace.base.candidates` is the full base
hit set, `ReasonTrace.walk.considered` names every edge the walk visited with
its `edge_kind`, `depth` and `from_memory_id`, and
`ReasonTrace.scoring` un-collapses each surviving item's score into
`base_similarity × decay × weight_product × alignment` (§20).

### 4. The "supporting" semantics

A memory is "supporting" if:

- It's in the base set the observation resolved to (directly similar), or
- it's reached from the base set along a `Supports` or `DerivedFrom` edge — the supporting traversal's two kinds, fixed by `default_supports_edge_kinds` (`crates/brain-planner/src/plan/reason.rs:57-61`).

Both kinds of evidence are returned. Similarity-only support is weaker (just thematic relevance). Edge-traversed support is stronger (explicit assertion).

### 5. The "contradicting" semantics

A memory is "contradicting" if:

- It's reached from the base set along a `Contradicts` edge — the contradicting traversal's **only** kind, fixed by `default_contradicts_edge_kinds` (`crates/brain-planner/src/plan/reason.rs:63-67`). The edge is symmetric and stored both ways, so the walk finds it from either end.
- OR it's similar in topic but with significantly different content (this is harder to detect; see §12).

Brain primarily uses CONTRADICTS edges. Vector-distance-based contradiction is research-grade and not reliable enough.

### 6. The aggregate confidence

Confidence is **per inference step** — `InferenceStep.confidence` — not one
number for the whole reply. The planner's `AggregationStep` sets
`include_aggregate_confidence: true`, and the aggregate it describes is
`supports / (supports + contradicts)`: range [0, 1], where 0.5 means balanced,
not a signed -1..+1 score.

Each step's own confidence is the multiplicative score §17 describes, which the
trace un-collapses into its four components.

This is a heuristic either way. A caller should not use confidence as a truth
value — it is a statement about the balance of what is stored.

### 7. The "base memories" output

The base set — the memories the observation resolved to, which seed both
traversals — is **not on the response**. It is trace-only:
`ReasonTrace.base.candidates`, which carries the full hit set `resolve_base`
produced with each candidate's id, text and score, not just the subset that
seeded the walk.

A caller that wants to verify Brain is reasoning about the right topic sets
`trace: true`. There is no cheaper surface for it.

### 8. The "edge_path" output

How an evidence item relates to the base is trace-only. With `trace: true`,
each entry in `ReasonTrace.walk.considered` carries its `edge_kind`, its BFS
`depth` and the `from_memory_id` it was reached through — so the hop chain is
reconstructible, one edge per entry, rather than shipped as a pre-assembled
path.

The walk's depth is `depth` on the request: required, > 0, at most 10. Longer
chains are weaker evidence, and each hop multiplies that edge's weight into the
item's score (§17).

### 9. Latency

Design targets — no REASON percentile has been measured:

- p50 target: ~30 ms.
- p99 target: ~70 ms.

Latency tracks PLAN's and is usually lower for the same `depth`, because each of
the two walks is one-directional and runs over one or two edge kinds rather than
a bidirectional frontier. There is no default `depth`: the field is required and
a 0 is refused, so the caller's own value is what sets the cost. The planner
estimates it from `(depth, max_inferences)` and refuses over
`cost_budget_ms` with `QueryOverBudget` before anything runs.

### 10. The "no contradicting evidence" case

Often, REASON finds support but no contradictions. The response has `contradicting: []`. This indicates the agent's memory is consistent with the query.

If the agent's memory is biased (only one perspective is encoded), REASON's responses will be biased too. Brain doesn't fact-check the memory.

### 11. The "no support, no contradiction" case

If the observation is about something the space has no memory of, the reply is a
single terminal frame: `inferences: []`, `is_final: true`, and a
`reason_status`. The agent should read that as "I don't know — I have no memory
about this".

There are no empty `supporting` / `contradicting` lists to inspect, because
those live inside an inference step and there is no step. To see that the base
set itself came back empty — as opposed to the walk finding nothing from a real
base — set `trace: true` and read `ReasonTrace.base.candidates`.

### 12. The vector-distance contradiction question

Vector distance as a contradiction signal has been considered:

- Memory M is similar to the query in topic (mid-range score).
- But its content vector points in a noticeably different direction.

This is research-grade. It tends to flag false positives (similar topic, different angle, but not actually contradicting).

Brain does not currently do this. CONTRADICTS edges (explicitly created by the agent or by a downstream LLM) are the contradiction signal.

A future enhancement: integrate with an LLM-based contradiction detector. Brain would generate candidate pairs (query + memory) and let an external LLM judge contradiction. Out of scope at present.

### 13. Inspecting a REASON's internals

`ReasonRequest` carries no `explain` field. The mechanism for inspecting a
REASON's internals is the `trace: bool` flag — see §20, "The REASON trace
(`trace: true`)" — which returns the full considered/dropped edge walk, the
per-item score breakdown (base similarity, decay, weight product,
alignment), and whether the topic-alignment centroid was computed at all.

### 14. The "different from PLAN" semantic

PLAN: "how do I get from A to B?" — finds connections.
REASON: "what supports/contradicts X?" — finds evidence.

Different goals, similar mechanics (both traverse the graph). The edge sets are
disjoint, and both are the planner's, not the caller's:

- PLAN: `[Caused, FollowedBy, ContinuedBy]`, one bidirectional frontier.
- REASON: `[Supports, DerivedFrom]` for the supporting walk and `[Contradicts]` for the contradicting one, each walking outward only.

### 15. The "REASON about a memory" pattern

The agent has a specific memory and wants evidence for or against it. Pass
`observation: ByMemoryId(that id)`. It is the other half of the
`ObservationInput` union and it is live — there is nothing to re-embed, and the
walk starts from that memory directly.

`ByText` remains the shape for a claim that is not yet a memory. Brain embeds it
and anchors the base set at its nearest memories, which may include a memory
whose text is the claim.

One consequence of `ByMemoryId`: the topic-alignment centroid is skipped for a
singleton base set, so the `alignment` term in each item's score is absent. The
trace reports that explicitly — `ReasonTrace.centroid.computed = false` with a
`skipped_reason` (§20d).

Stance comes only from write-time assertions; no word rule reads agreement out
of text.

- A `ByText` observation carries no assertion, so it agrees or disagrees with
  nothing: its base hits are reported as undetermined or unrelated, and its
  supporting and contradicting evidence comes from the outward edge walks.
- A `ByMemoryId` observation in an exact space takes the stance of the
  memory's first admitted assertion that states one.
- Each derived claim (an inference step after the first) is judged against the
  evidence memories' own admitted assertions: an evidence memory whose
  assertion states the same predicate, kind and recurrence with the opposite
  polarity counts against a claim written from an assertion. A rival statement
  on the claim's own contested fact counts against it only when the rival
  statement and its evidence memory are both inside the session filter.

### 16. The "confidence is a hint" warning

The aggregate confidence is a rough indicator. It's not:

- A probability of truth.
- A measure of Brain's certainty about the world.
- A score the agent should use as a hard cutoff.

It reflects the balance of stored memories. If the memory is wrong, biased, or incomplete, the confidence is too.

Agents should treat confidence as one input among many, not the final word.

### 17. The "edge weight" effect

Edges have weights, and REASON multiplies them into each item's score alongside
three other terms — the same four the trace un-collapses (§20c):

```
final_score = base_similarity × decay × weight_product × alignment

base_similarity  cosine of the item to the resolved observation
decay            age-based attenuation
weight_product   the product of the edge weights along the walk
alignment        cosine to the base set's topic centroid, when one was computed
```

A high-weight `Supports` edge therefore contributes more than a low-weight one,
and an item that is well-connected but off-topic is attenuated by `alignment`
rather than by the edge terms. Agents that create edges with calibrated weights
get better REASON results.

### 18. The "REASON without memories" case

If nothing matches the observation, the reply is the single terminal frame of
§11: no inference steps, a `reason_status`, and an empty
`ReasonTrace.base.candidates` under `trace: true`.

Brain isn't generating evidence — only retrieving. No memories means no
reasoning, and it says so by returning nothing rather than by returning a
zero-confidence claim.

### 19. The "small evidence" case

For agents with few memories on a topic, REASON returns weak evidence:

- A handful of items with low scores.
- Confidence near zero either way.

The agent can use this as a signal to seek more information (encode more memories from external sources, do web searches, etc.).

### 20. The REASON trace (`trace: true`)

REASON carries the same `trace: bool` toggle as RECALL (§21 above) and PLAN
(§19 above): `pub trace: bool` on `ReasonRequest`, defaulting to `false` and
omitted from the wire map in that case. The fast default path (§1-§19 above)
is unchanged — `resolve_base`, `walk_outward`, `filter_and_trim`, and
`topic_alignment_factor` already compute this detail internally and discard
it today; `trace: false` keeps discarding it with zero extra allocation.

`trace: true` populates `ReasonResponseFrame.trace: Option<ReasonTrace>` on
the **final** frame only; intermediate streamed `InferenceStep` frames are
unaffected.

```rust
struct ReasonTrace {
    base: ReasonTraceBase,
    walk: ReasonTraceWalk,
    scoring: Vec<ReasonTraceScoreBreakdown>,
    centroid: ReasonTraceCentroid,
}
```

#### 20a. Base candidates

```rust
struct ReasonTraceBase {
    candidates: Vec<ReasonTraceCandidate>,
}
struct ReasonTraceCandidate {
    memory_id: WireMemoryId,
    text: String,
    score: f32,
}
```

`base.candidates` is the full HNSW hit set `resolve_base` returns, not just
the subset that seeded `walk_outward` — the same "everything a lane
surfaced, not the collapsed count" precedent as RECALL's per-retriever
`candidates` (§21a).

#### 20b. The edge walk: considered and dropped-by-kind

```rust
struct ReasonTraceWalk {
    considered: Vec<ReasonTraceEdgeCandidate>,
    dropped_by_edge_kind: Vec<ReasonTraceEdgeCandidate>,
    dropped_by_tombstone: Vec<ReasonTraceIdWithText>,
    dropped_by_visited: Vec<ReasonTraceIdWithText>,
    dropped_by_confidence: Vec<ReasonTraceScoredId>,
    dropped_by_max_supporting: Vec<ReasonTraceIdWithText>,
    dropped_by_max_contradicting: Vec<ReasonTraceIdWithText>,
}
struct ReasonTraceEdgeCandidate {
    memory_id: WireMemoryId,
    text: String,
    edge_kind: EdgeKindWire,
    depth: u32,
    from_memory_id: WireMemoryId,
    raw_score: f32,
}
struct ReasonTraceIdWithText { memory_id: WireMemoryId, text: String }
struct ReasonTraceScoredId { memory_id: WireMemoryId, text: String, score: f32 }
```

`considered` is every edge `walk_outward` visited at every node, from both
the supporting-side and contradicting-side traversals, before any pruning —
the walk's own analogue of a retriever lane's raw candidate list; a caller
can tell supporting from contradicting entries by `edge_kind`. The remaining
fields are that same walk's prune reasons, one bucket per prune point in the
executor: edge-kind filter, tombstoned target, an already-visited target,
sub-`confidence_threshold` score (in `filter_and_trim`), and the two post-hoc
trim caps on the surviving supporting/contradicting sets per inference step.
Every bucket carries the dropped memory's real text, not a bare id — same
"understand why, not just which id" rationale as RECALL's trace (§21e).

#### 20c. Score breakdown

```rust
struct ReasonTraceScoreBreakdown {
    memory_id: WireMemoryId,
    text: String,
    base_similarity: f32,
    decay: f32,
    weight_product: f32,
    alignment: f32,
    final_score: f32,
}
```

One entry per surviving evidence item, un-collapsing the multiplicative
score `topic_alignment_factor` folds into the single
`InferenceStep.confidence` value the non-traced response reports. This
exposes, e.g., that a low final score came from a weak `alignment` term
rather than a stale `decay` term, without the caller having to guess at the
factorization.

#### 20d. Centroid computed/skipped

```rust
struct ReasonTraceCentroid {
    computed: bool,
    skipped_reason: Option<String>,
}
```

`build_base_centroid` silently returns `None` on several paths (a singleton
base set, a `ByText` observation, missing text, or an embed error), logged
only at `tracing::debug!` today. The trace surfaces that outcome on the wire:
`computed: false` plus a `skipped_reason` string names which of those paths
fired, instead of leaving the caller to infer from an absent alignment term
whether topic-alignment scoring ran at all.

Both PLAN's and REASON's trace payload follow the same "full detail,
including text, not a size-minimized id-only variant" rationale as RECALL's
trace — see §21e above.

---

*Continue to [`04_transactions.md`](04_transactions.md) for transactional brackets.*
