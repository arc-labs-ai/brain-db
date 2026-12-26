# 09.06 Vector Index Persistence & Recovery

A memory's sealed vector frame holds its vector. The corresponding records
row determines membership, liveness and embedding model. Vector indexes
derive from those two sources. Every indexed candidate passes the recall's
records snapshot before it can contribute to the answer.

## 1. The tiers of a generation

| Tier | Access | Resident index data | Durable index data |
|---|---|---|---|
| Small | Exact scan of the vector frames | None | None |
| Medium | RAM ANN over the generation's memory vectors | HNSW graph with RaBitQ codes | None |
| Large | Disk IVF with exact reranking from the vector frames | Centroids, chunk directory, pending code tails and cached decoded chunks | Sealed base manifest and sealed chunk segments |

## 2. Which index a generation builds

The planner asks for an index when an index can save time over scanning.
The RAM graph reserves the estimated bytes for its nodes against the shard's
available vector budget. A refusal gives the generation a disk-index build
path. A generation can serve a bounded exact scan while no suitable index is
ready. The planner chooses access per recall using the costs and deadline
described in [09.07](07_hnsw_pq.md).

## 3. The sealed IVF base

The base builder streams live vectors from a generation snapshot. Its
workspace reservation bounds the training sample, the centroid and
directory work, and the chunk output batch. The base starts with
`min(n, ceil(4 × sqrt(n)))` lists for `n` live vectors. The builder trains
list assignments, computes centroids and radii from the assigned members,
and encodes the members relative to those centroids. It calibrates probe
depth against exact neighbours.

The manifest binds the generation, records file identity and embedding
model. It records the publication sequence, erasure epoch, rotation seed,
centroids, calibration curve, per-list geometry and chunk directory. Each
chunk entry identifies a segment extent and a key domain. A chunk holds
columnar RaBitQ codes sealed under one subject's data key or the space
payload key. Base chunks each belong to one list. A list can have multiple
chunks. Training and encoding work do not depend on holding all of its
vectors in RAM.

## 4. Key domains and erasure

The hard-forget sweep records the affected lists and advances the
generation's erasure epoch. Key destruction makes the subject's sealed
vectors and chunks unreadable. An open of an erased key domain returns the
typed `Erased` outcome and the probe skips the chunk. An unknown domain or a
seal failure under a live key is index corruption. Erasure also evicts that
generation's cached chunks and resident tail codes for the subject, fences
older tail refreshes and invalidates the resident RAM ANN.

Erasure re-centres each affected list over its surviving vectors and
re-encodes those vectors against the replacement centre. It publishes the
replacement under the generation writer and installs it for new recalls.
The old publications remain pinned by in-flight readers, whose chunk opens
still consult the live key state. Erasure waits for those pins to drain,
retires the old geometry and files durably, and records the retirement epoch
before returning completion. Recovery resumes this sequence from the durable
checkpoint.

## 5. Resident tails and write visibility

Committed vector pointers and the pending placement order become visible
together. Applied vector writes schedule a background tail refresh, which
coalesces work for the generation. The refresh encodes a bounded prefix of
the unplaced vectors against the pinned base's centroids. A recall pins its
base and tails and reads the remaining pending vectors exactly from its
records snapshot, within the backlog bound and the recall's share. The
planner uses the outstanding suffix to admit or defer write processing when
the disk lane falls behind. See [08.03 §7](../08_storage/03_write_path.md).

The base and tails are derived. Tails do not have a separate write-ahead log.
A reopened base recovers its pending population from committed placements.

## 6. Publication under the generation writer

Build and re-centring prepare their output in the background. Publication
takes the owning generation writer, which serializes it with vector writes
and erasure. The writer verifies that the prepared erasure epoch still
matches the records. A re-centred base also verifies that its source
sequence is still published and applied.

Referenced chunk files are synced before the staged manifest is synced.
The store publishes the manifest at its sequence with a no-replace link and
syncs the directory. The writer then commits the memory-to-list placements
and their applied sequence together in the records database. Readers can pin
the new view after membership is ready.

## 7. Recovery before disk service

When the records' applied sequence is behind the durable manifest chain, the
generation writer reconciles the surviving chunks from publications past
that sequence. It skips memory rows without a current vector, and commits
the repaired placements and applied sequence together. A base is offered to
the planner after its manifest and membership agree. A records sequence ahead
of the durable chain is refused. A failed or unavailable view leaves other
eligible access paths available.

A torn or unpublished chunk write cannot enter a published view. The store
validates the bound identity, chunk framing and manifest integrity during
open. Subject-erasure recovery finishes any pending IVF retirement before
serving the generation, using the durable erasure and retirement epochs.

## 8. The shared vector budget

The machine-derived shard budget charges RAM ANN reservations, pinned IVF
views, decoded chunks and reserved build or tail workspace. A pinned
reservation releases its charge on drop. Idle graphs and unheld cached
chunks can be evicted to make room. The rerank reads full vector rows.
Records pages use the records store's own cache.

## 9. Other vector sets

Statement vectors, answered-question vectors and entity vectors use warm
sets sized from the slot budget. These sets load from sealed frames and do
not persist as vector indexes. A set over its capacity reports
`OverCapacity`, and recall can run without that lane.
