# 09.07 The Disk Vector Index: IVF + RaBitQ

A large generation can serve recall from a sealed inverted-file index. The
index uses resident list centroids to choose bounded work, RaBitQ codes to
find candidate rows, and full vectors to score the rows it opens. The
records snapshot decides whether each candidate is eligible. See
[09.06](06_persistence.md) for byte-based tier admission, publication,
recovery and erasure.

## 1. Tiers and the planner

| Path | Access |
|---|---|
| `exact` | Score committed vectors exactly. |
| `exact-bounded` | Score committed vectors exactly until the share ends. |
| `ann` | Probe the RAM graph and score candidates exactly. |
| `ivf` | Probe the selected disk lists and rerank against full vectors. |

## 2. Byte budget

The shard measures admission in bytes, including the resident graph or the
IVF view, tails and cached chunks. A sealed IVF posting carries the derived
code. The vector frame supplies the full vector for reranking.

## 3. Codes

The base and resident tails use one-bit RaBitQ codes relative to their list
centroids. The manifest holds the rotation seed. The code layout stores
memory IDs and parallel columns of signs and distance factors. The probe
uses a query lookup table and code bounds to narrow the exact rerank work.

## 4. Probe

A recall pins the published view and its tails and uses one records snapshot
throughout the read:

1. Choose the nearest live centroids up to the planned depth and collect
   the chunk extents for those lists.
2. Read cold chunks as a batch per segment. Open each sealed chunk for its
   key domain, or take a decoded chunk from the cache and recheck the key
   state. A typed `Erased` outcome skips the chunk. Score the eligible chunk
   and resident tail codes, and scan the bounded pending suffix exactly.
3. Locate the rerank rows. Read their vector extents in batches per segment
   while the records reads determine snapshot admission.
4. Open and score eligible rows in bound order. Stop opening rows when
   remaining bounds place them beyond the retained exact candidates.

## 5. Planner cost model

The planner starts with the exact-scan cost and compares eligible index
probes. For IVF it obtains the initial depth from the published calibration
curve and the configured recall@10 target. A counted predicate can change
the planned access regime and depth. The plan takes up to the list depth the
lane's time share affords. When the first list does not fit, the lane uses
bounded exact access.

IVF costing uses the planned fraction of live lists, shared chunks, recent
cache observations, seal-open and code-score costs, the pending exact scan
and the modeled rerank rows. It prices two rounds. In the row round the cost
uses the slower of the overlapping vector IO and records work. Probe timing
observations feed later estimates.

## 6. Reads

The shard awaits the page batches between blocking worker steps. Direct IO
uses aligned reads where the filesystem supports them, and the caller
receives the requested extent bytes. If the share ends before reranking,
the probe can return the index estimates as candidate hints. The recall
checks those candidates against the records snapshot and reports the semantic
lane partial.

## 7. Visibility

EXPLAIN renders the chosen regime, planned depth and total live lists, the
calibration target, modeled rerank rows and rounds, estimate and share. For
example:

```text
Access strategy=Vector path=ivf regime=match-aware lists=64/1060 target_r10=0.95 rerank_est=68 io_rounds=2 estimate_us=… share_us=…
```

A traced RECALL records planned access separately from execution. A space
read that runs the disk probe reports strategy `DiskIvf` and a `disk_ivf`
record containing the following values.

| Field | Meaning |
|---|---|
| `planned_lists` | Depth chosen by the planner. |
| `lists_read` | Lists processed, including those served by cached chunks. |
| `chunks_opened` | Sealed chunks successfully opened on this probe. |
| `chunks_erased` | Cold or cached chunks skipped for an erased key domain. |
| `codes_scored` | Published and resident tail codes scored. |
| `rows_opened` | Full vector rows opened and scored by the probe. |
| `rows_reranked` | Full vector rows read for reranking before admission and pruning. |
| `bytes_read` | Bytes returned for the chunk and row extents. |
| `cache_hits` | Decoded chunk hits when preparing the probe. |
| `cache_temperature` | `Unobserved` for no lookups, `Cold` for all misses, `Mixed` for hits and misses, or `Warm` for all hits. |
| `io_wait_us` | Measured elapsed time awaiting the chunk and vector IO rounds. |
| `hop_us` | Measured worker handoff and wake time for the list and rerank steps. |
| `complete` | The probe finishes its planned rounds and covers the pending backlog. |

Native CBOR uses unsigned 64-bit integers for the counts and microseconds,
a boolean for `complete`, strategy value 5, and cache temperature values
0 through 3 in the table's order. Native planned path `Ivf` has value 3
and a null ANN beam.

The recall reports `SemanticApproximate` when the semantic lane serves
approximate-index candidates and `SemanticPartial` when the read is cut
short. The reported degraded marker is the one that loses the most
information, in the order `SemanticUnavailable`, `SemanticPartial`,
`SlotsPartial`, `SemanticApproximate`, `GraphWalk`.

## 8. Accuracy

The base stores recall calibration points measured against exact
neighbours. The selected depth is the first point that reaches the
configured target, or all live lists if no point does. The query's
available share can lower that depth. The trace reports actual work for the
query. The calibration target appears in the plan.
