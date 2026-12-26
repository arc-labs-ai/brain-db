# 10.06 Per-shard tantivy layout

Normative storage spec for the two tantivy indexes per shard.
Extends [`./00_purpose.md`](./00_purpose.md) which introduces the
directory names and field lists.

Consumers:
- LexicalRetriever — reads. See
  [`../13_retrievers/00_purpose.md`](../13_retrievers/00_purpose.md).
- Text-indexer workers — writes. See
  [`../15_background_workers/06_typed_graph_workers.md`](../15_background_workers/06_typed_graph_workers.md).
- Directory init + `Index::open` at shard spawn.
- Rebuild path (see §5).

## 1. Directory layout

```
data/
  shards/000/
    memory_text.tantivy/           ── live index (tantivy-managed)
    memory_text.tantivy.rebuild/   ── present during atomic rebuild only
    statements.tantivy/
    statements.tantivy.rebuild/
```

Each `*.tantivy/` directory is owned by tantivy's `IndexWriter`
and contains its segment files, `meta.json`, and write lock.
Brain's arena/WAL disciplines (see
[`../08_storage/00_purpose.md`](../08_storage/00_purpose.md)) do
**not** apply — tantivy manages its own files.

The `*.rebuild/` directories exist only during the rebuild flow
in §5 below. They are absent in steady state.

## 2. Schemas

The schemas are normative — Brain wires them verbatim, and
[`../13_retrievers/00_purpose.md`](../13_retrievers/00_purpose.md)
relies on the exact field set for filters.

### `memory_text.tantivy/`

| Field | Type | Options |
|---|---|---|
| `memory_id` | bytes | `INDEXED \| STORED` — 16 big-endian bytes of the packed u128 `MemoryId`. Indexed so the text-indexer worker can `delete_term` by id (idempotent upsert + FORGET); stored so the lexical retriever surfaces it in `RankedItem.id`. |
| `text` | text | `TEXT` (tokenized + stemmed + indexed for BM25). Uses the custom analyzer from [`../13_retrievers/00_purpose.md`](../13_retrievers/00_purpose.md). |
| `space_id` | bytes | `INDEXED \| STORED` (16-byte UUID; indexed for exact-match filter; not tokenized). |
| `kind` | u64 | `INDEXED` (memory kind enum). |
| `ingested_at` | u64 | `INDEXED \| FAST`; Brain acceptance time in Unix nanoseconds. Millisecond filter bounds include each bucket's full nanosecond range. |
| `session` | u64 | `INDEXED \| FAST`. The session/conversation id — the read-path scope tag that lets the front filter narrow a query to one session before any expensive stage runs. `INDEXED` for the exact term filter, `FAST` for selectivity-driven set ops. |

Six fields, in that order. The schema is the whole field set; `memory_text` carries no salience, no fingerprint and no event time.

### `statements.tantivy/`

| Field | Type | Options |
|---|---|---|
| `statement_id` | bytes (u128) | `INDEXED \| STORED` — 16 big-endian bytes of the u128 `StatementId`. Indexed so the statement text-indexer worker can `delete_term` by id (tombstone / supersede); stored so retrieval surfaces it in `RankedItem.id`. |
| `subject_name` | text | `TEXT` with the analyzer from [`../13_retrievers/00_purpose.md`](../13_retrievers/00_purpose.md); lets queries match the subject's canonical entity name. |
| `predicate_name` | text | `STRING` — a text field whose whole value is indexed as one untokenised term, giving exact-match semantics without leaving the text-field analyzer path. The predicate's `name`, not its id. |
| `predicate_id` | u64 | `INDEXED` for exact filter — the alternative to `predicate_name` for callers that already resolved the id. |
| `object_text` | text | `TEXT` with the same analyzer. |
| `kind` | u64 | `INDEXED`; statement kind. The set is six built-ins — Fact, Preference, Event, Attribute, Relation, Directive — plus `Custom(u8)` from byte 6, so the field is an open vocabulary, not a three-way enum. |
| `confidence_bucket` | u64 | `INDEXED \| FAST`; values 0–9, computed as `(confidence * 10).floor()`. Range queries supported. |
| `extracted_at` | u64 | `INDEXED \| FAST`; unix-ms epoch. |
| `space_id` | bytes | `INDEXED \| STORED`. The 16-byte space UUID of the statement's row — the same tenancy wall as `memory_text`'s. Without it BM25 ranks every space on the shard together and foreign statements take the caller's top-k slots. |
| `session` | u64 | `INDEXED \| FAST`. The per-utterance session/conversation id copied from the source memory or explicit statement request. `0` means no session; a filter naming a session never admits a `0` document. |

Ten fields, in that order.

Buckets at 0.1 resolution match the §00 binding and keep the
index small without losing useful filter granularity.

Exact-space question and relationship documents carry their source memory's
acceptance stamp in `derived_recorded_at_unix_nanos` (`INDEXED | FAST`). Their
`object_text` contains the question or the searchable relationship text, and
`predicate_name` identifies the document family. Both resolve through the source
memory's evidence and liveness checks. When FORGET withdraws that source, its
search records are removed from the lexical index. A generation rebuild excludes
withdrawn question and relationship documents. Questions also use the statement
vector index.

### Index schema and analyzer identity

The reader compares the actual Tantivy schema with the configured schema and
strictly decodes the `meta.json` commit payload (unknown fields refused). The
payload carries `lexical_language`, the process-wide `[retrieval]
lexical_language`, and `analyzer_fingerprint`, a 32-byte BLAKE3 digest of the
tokens the analyzer emits for a fixed multilingual probe text — so an analyzer
change under the same tokenizer name and language changes the fingerprint. A
schema mismatch, a missing or malformed payload, a different `lexical_language`
or a different `analyzer_fingerprint` reports `NeedsRebuild` and the scope is
rebuilt from authoritative data (§5). A committed source-coverage stamp is
honoured only when both identities match the running process.

The same `analyzer_fingerprint` stamps the redb lexical postings (§9).

## 3. Commit cadence, and what it means for visibility

Group-commit discipline, matching the WAL group-commit (see
[`../08_storage/02_wal.md`](../08_storage/02_wal.md)):

- **N = 256 writes** OR **T = 1 second**, whichever first.
- The text-indexer worker (see
  [`../15_background_workers/06_typed_graph_workers.md`](../15_background_workers/06_typed_graph_workers.md))
  maintains a single
  `IndexWriter` per index per shard and drives `commit()` on
  this cadence.
- `commit()` is fsync-anchored by tantivy; after `Ok(())` the
  documents are durable.

### A write is not lexically searchable until the next group commit

**This is the visibility rule for the whole read path, and it is the group
commit's cadence — not the write's ack — that sets it.** A document handed to
the `IndexWriter` is invisible to every reader until a `commit()` publishes it,
so a memory that has just been acked is **not** yet matchable by keyword. The
wait is bounded by T: about a second at the shipped cadence, less under load
once N fills first.

The vector lane has no such wait — the HNSW insert lands before the ack — so the
two lanes do not become visible together, and the gap changes the **fused**
answer rather than merely delaying one lane. RRF fuses by rank, so the lexical
list arriving is enough to reorder the head.

The measured consequence: a freshly written memory is returned by the first
recall after its ack **47 times out of 57**. The guarantee to state is
"usually on the first call, reliably within about a second", and the shortfall
is this commit latency. Nothing here promises immediate searchability, and a
caller that needs certainty on the first call has to wait out T rather than
retry immediately.

Shrinking `tantivy_commit_ms` shortens the window at the cost of more commits;
shrinking `tantivy_commit_n` only helps a shard whose write rate fills N inside T.

**Loss bound at crash:** up to N-1 writes are unindexed at the
moment of crash. Those writes are still in redb, which is
authoritative, so nothing is lost from the database — but the
lexical index is the one place they are missing, and the only thing
that puts them back is a §5 rebuild from the redb tables. The
indexer keeps no durable position to resume from, so a crash leaves
no record of where its batch stopped.

This is why the gap does not close by itself. A directory that
passes schema and analyzer admission reports `Ready`, and a
`Ready` scope is not rebuilt (§6) — so an unindexed tail stays
unindexed until a rebuild is triggered, and a lexical read over that
window silently returns fewer hits than redb could support. Shrinking
N shrinks the window.

Both come from the `[index]` config section — `tantivy_commit_n`
(default 256) and `tantivy_commit_ms` (default 1000), the section's only two
fields — and apply to every shard in the process. Both shipped configs leave
the section commented out, so both defaults are what runs. As with any config field, the environment
override is `BRAIN__INDEX__TANTIVY_COMMIT_N`, with two underscores per
level; there is no single-underscore `BRAIN_TANTIVY_*` variable.

## 4. Segment merge

Tantivy's `LogMergePolicy` runs on its background merger threads. The
operating system schedules those threads within the shard's I/O budget.

## 5. Rebuild from authoritative state

A rebuild is the only path that mutates a tantivy directory
without going through the live `IndexWriter`. It runs:

- On startup, for any scope whose open reports `NeedsRebuild` —
  the directory would not open or its schema, analyzer identity or payload failed validation (§6).
- On explicit admin trigger: `POST /v1/rebuild?index=tantivy_memory&shard=N` or
  `index=tantivy_statement`. Either value rebuilds **both** directories, because
  the reopen and the retriever swap have to stay atomic together; `index=all`
  excludes them, so they must be asked for by name. The route is synchronous and
  `shard` is required.

An absent or empty scope directory is **not** a rebuild trigger: it
is a fresh index, created in place and reported ready.

Algorithm:

0. Take a writer permit from the shard's lexical writer pool. When none is
   free the rebuild asks holders of idle writers to give one back and blocks
   for at most the pool's release bound — one commit interval. Past it every
   writer is busy, and the rebuild returns `WriterUnavailable` (with how long
   it waited) and leaves the live index untouched. The permit is held for as
   long as the rebuild's writer lives.
1. Compute target directory: `<live>.rebuild/` (e.g.
   `memory_text.tantivy.rebuild/`). Truncate if it exists from
   a previous aborted rebuild.
2. Open a fresh `Index` in that directory with the schema from §2.
3. Iterate the authoritative redb source for the scope:
   - Memory text scope: redb `MEMORIES_TABLE` joined with `TEXTS_TABLE` for
     the `text` field, plus the row's metadata fields (`space_id`, `kind`,
     `ingested_at`, `session`). The text is **not** a column on the memory
     row — `memories` carries only `text_size` (§03 §1).
   - Statement text scope: redb `STATEMENTS_TABLE` joined with
     `ENTITIES_TABLE.canonical_name` (for `subject_name`) and
     `PREDICATES_TABLE.name` (for `predicate_name`). Compute the
     text repr at index time.
4. Bulk-add into the rebuild writer; commit on the standard
   cadence (§3).
5. After all rows are indexed, fsync the directory and swap it in
   with two renames: `<live>` → `<live>.backup`, then
   `<live>.rebuild` → `<live>`. Then remove `<live>.backup`.
6. Re-open the live index and publish the new reader bundle.

The swap in step 5 is **two renames, not one atomic operation**, so
a crash can land between them and leave `<live>` missing or empty
with the real data stranded in a sibling. Every open therefore
reconciles that state first, before deciding whether to create or
open, resolving to the newest *complete* index: promote
`<live>.rebuild` if it is complete (the swap had got as far as
committing the new index), otherwise restore `<live>.backup`, then
remove whatever siblings remain. Reconciling before the
create-or-open decision is what matters — an open that mistook the
missing live directory for a fresh shard would create an empty
index and silently discard the completed rebuild.

"Complete" here means the directory opens as a tantivy index **and**
carries a valid analyzer payload. Tantivy writes a
`meta.json` at creation but the payload is stamped only at the final
commit, so a half-built rebuild is never mistaken for a finished
one.

Reads are never interrupted by a rebuild. The retriever holds its
open shard and both cached `IndexReader`s in one `ArcSwap`, and the
swap that publishes a rebuilt index builds the whole bundle —
shard plus both readers — *before* storing it. So a `retrieve`
straddling the swap sees either the complete pre-rebuild index or
the complete post-rebuild index, never a mixed or empty one, and a
bundle that fails to build leaves the prior one serving untouched.
A reader is bound to the `Index` it was opened from, which is why a
post-rebuild index needs fresh readers rather than a reload of the
old ones.

The rebuild emits a completion log line. It emits no progress metric and no
ETA — there is no tantivy rebuild metric family.

Idempotency: a rebuild is safe to restart from scratch at any
point — the `<live>.rebuild/` directory is truncated on entry.

## 6. Recovery on startup

On shard spawn:

1. Open each Tantivy index.
2. Check its schema and its committed payload: `lexical_language` and `analyzer_fingerprint` must match the running process.
3. Report `NeedsRebuild` for an index that fails admission, and rebuild that
   scope from authoritative data. The two scopes are admitted independently.

## 7. Size budgets (informational)

Repeat of [`./00_purpose.md`](./00_purpose.md) §7 for cross-reference:

| Index | At 1M docs |
|---|---|
| `memory_text.tantivy` | ~500 MB |
| `statements.tantivy` | ~100 MB |

Statement entries are denser (shorter text, fixed-shape fields)
hence smaller per-doc.

## 8. Operator-visible files

The two `*.tantivy/` directories are **safe to back up** with
filesystem snapshot tools while the shard is running, but the
backup will reflect only committed segments. Operators do NOT need a
quiesce-before-snapshot ritual: a backup that comes back *stale* —
with a schema or analyzer mismatch, or unopenable — reports
`NeedsRebuild` and is rebuilt from redb on next start (§6), so it
self-heals.

A backup that comes back **missing** does not. An absent or empty
scope directory is indistinguishable from a fresh shard, so it is
created empty and reported `Ready`, and a `Ready` scope is never
rebuilt. The shard then serves lexical reads against an empty index
without complaining. Restoring a shard without its `*.tantivy/`
directories therefore needs an explicit rebuild, and restoring them
is the cheaper path.

Occurrence search records use the memory-subject statement projection. Their
object text contains bounded occurrence evidence and its question keys. The
source turn owns their lexical and statement-vector lifecycle.

## 9. Analyzer stamp on the redb lexical postings

A space's lexical postings in redb (`lexical_postings` and its sibling tables)
hold digests of analyzer-derived terms, so they are bound to the analyzer that
filed them. The singleton `lexical_analyzer` table stores that analyzer's
`analyzer_fingerprint` — the same 32-byte value the tantivy commit payload
carries. An empty corpus is stamped on its first filing; a filing under a
different analyzer removes the stamp, so a corpus of mixed filings is never
marked current.

Opening a space — at boot reconciliation, after a records repair, and when a
held namespace is lifted — compares the stamp with the running analyzer's
fingerprint before any read is admitted:

- **Match:** nothing is done.
- **Missing or different:** the corpus is cleared and every live memory, and
  every soft-forgotten memory whose lexical archive is retained, is refiled
  from its stored text under the current analyzer; soft-forgotten memories go
  back to the archive. The new stamp is written in the same durable write
  transaction as the refiled corpus, so a crash leaves either the old corpus
  and stamp or the complete new one. Hard-forgotten memories are not refiled.

A refile that replaced a stamp or filed documents logs one INFO
`space lexical postings refiled` line with the document count and the previous
and current fingerprints; a refile of an empty, unstamped space logs at DEBUG.
