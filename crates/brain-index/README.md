# brain-index

> ANN (HNSW) index integration for Brain.

Internal workspace crate of **[Brain](../../README.md)** — a memory database for
AI agents. Not published to crates.io; consumed by other `brain-*` crates and
ultimately `brain-server`. Apache-2.0.

## What it does

The retrieval index layer. Every structure here holds one space's points:
`HnswIndex` builds a space's memory graph in RAM, `space_graph` persists its
structure as `graph.hnsw` (ids and adjacency, never vectors), and `point_pool`
holds a space's derived vectors (HyPE questions, statement embeddings,
statement question-bridge questions, entity embeddings) behind an exact scan
or, above the brute-force tier, a graph. It also provides the lexical (BM25) index via
`tantivy` with a Brain-specific analyzer (URL/code-ID preservation, Porter
stemming, NFC normalization), tombstone tracking, and the
semantic/lexical/graph retrievers. It is a closed leaf:
vectors in, candidates out — no dependency on `brain-storage` or
`brain-metadata`.

## Key modules

| Module | Purpose |
|---|---|
| `hnsw` | Full-precision HNSW (`HnswIndex`), exact-cosine scoring; builds a space's memory graph in RAM. |
| `space_graph` | A space's `graph.hnsw`: ids and adjacency only, never vectors, searched against the space's resident vectors. |
| `point_pool` | `PointPool` — one space's derived vectors for one lane, keyed by owner and tag; exact scan at or below 20k points, an HNSW above. |
| `params` | HNSW knobs (`M=16, ef_construction=200, ef_search=64`) and `VECTOR_DIM`. |
| `idmap` | Maps internal HNSW ids ↔ Brain ids. |
| `tantivy_shard` | BM25 lexical index, Brain analyzer/tokenizer, lexical retriever. |
| `semantic_retriever` | Semantic (ANN) retriever with scope/filter validation. |
| `graph_retriever` | Entity-graph proximity retriever. |
| `tombstones` | `TombstoneBitmap` — a bit per id, filtering forgotten entries out of search results rather than deleting their graph nodes. |
| `space_vector_source` | `SpaceVectorSource` trait — by-slot full-precision vectors for the single-space brute-force lane, so this crate needs no `brain-storage` dependency. |

## Where it fits

Depends only on `brain-core` plus index leaves (`hnsw_rs`, `tantivy`,
`parking_lot`, stemmer/normalization crates). Cross-crate composition
(rebuilding from arena slots) lives in a higher layer; this crate is consumed by
`brain-planner` / `brain-ops` and the shard runtime.

## Spec

- Indexing overview: [`../../spec/09_indexing/00_purpose.md`](../../spec/09_indexing/00_purpose.md)
- HNSW basics & parameters: [`../../spec/09_indexing/01_hnsw_basics.md`](../../spec/09_indexing/01_hnsw_basics.md)
- HNSW lifecycle: [`../../spec/09_indexing/03_hnsw_lifecycle.md`](../../spec/09_indexing/03_hnsw_lifecycle.md)
- Tantivy (lexical) layout: [`../../spec/10_metadata/06_tantivy_layout.md`](../../spec/10_metadata/06_tantivy_layout.md)

## License

Apache-2.0 — see [`../../LICENSE`](../../LICENSE).
