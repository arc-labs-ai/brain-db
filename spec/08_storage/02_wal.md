# 08.02 Write-Ahead Log

The WAL: overview, byte-level record formats, and the durability mechanism (buffered io_uring, `write_at` + `fdatasync`, group commit). The WAL is Brain's durability mechanism — every state-mutating operation is appended to the WAL and made durable before the operation is acknowledged. After a crash, the WAL is replayed to reconstruct Brain's state.

## Overview

The write-ahead log (WAL) is Brain's durability mechanism. Every state-mutating operation is appended to the WAL and fsync'd before the operation is acknowledged. After a crash, the WAL is replayed to reconstruct Brain's state.

### 1. The WAL's purpose

The WAL achieves three things:

1. **Durability barrier.** Operations are durable iff their WAL record is fsync'd. The arena and metadata stores are eventually-consistent with the WAL.
2. **Crash recovery.** On startup, Brain replays WAL records to bring its in-memory state and on-disk derived state in sync.
3. **Stream source for SUBSCRIBE.** The WAL's log structure lets clients subscribe to a stream of mutations from a starting LSN ([log sequence number](#3-log-sequence-numbers)).

These three uses share the same underlying append-only log.

### 2. Per-shard WAL

Each shard has its own WAL. WAL records are appended to per-shard segments; recovery operates per-shard.

Per-shard isolation matters because:

- A slow disk on shard A doesn't delay shard B's writes (different files, different fsyncs).
- Recovery can parallelize across shards (each shard's recovery is independent).
- Snapshot/backup is per-shard (atomic snapshots span only one shard's files).

### 3. Log sequence numbers

Every WAL record has a 64-bit unsigned integer **LSN** (Log Sequence Number). LSNs are:

- **Monotonically increasing** within a shard. Each new record gets `previous_lsn + 1`.
- **Unique** within a shard.
- **Not** globally unique across shards (different shards have independent LSN spaces).

LSN 0 is reserved (never used). The first WAL record after a fresh shard creation is LSN 1.

LSNs persist across restarts. The recovery process determines the highest LSN seen and continues from there.

### 4. Segments

The WAL is split into **segments**. `[shard] wal_segment_size_bytes` controls their rollover size, is validated as non-zero at boot, and is passed into the shard's `WalConfig::max_segment_bytes`. The storage library's default segment size is the compiled constant `WAL_SEGMENT_SIZE_BYTES = 256 MiB`.

The total-bytes checkpoint threshold is independently compiled as `WAL_MAX_TOTAL_BYTES = 4 * WAL_SEGMENT_SIZE_BYTES`: **1 GiB per shard**, with both factors hardcoded. It is not configurable today. Rollover above the threshold forces a checkpoint; this is not a strict disk ceiling. A failed checkpoint leaves the WAL over the threshold and the next rollover retries it. Retention deletes only non-active segments whose last LSN is below `durable_lsn`, with `retention_extra_lsns = 0` in every deployment. The highest-sequence active segment is never deleted and remains indefinitely without a rollover.

Each segment is a separate file:

```
wal/
├── 0000000000.wal       # Contains records LSN 1 to (~1M, depending on record sizes)
├── 0000000001.wal       # Contains records LSN ~1M+1 to ~2M
└── 0000000002.wal       # Currently-active segment
```

Segment names are 10-digit zero-padded sequence numbers. The `.wal` extension is for tools; Brain identifies segments by the name pattern.

When the active segment plus the next record would exceed the configured segment size, a new segment is started. The previous segment is closed and made read-only (logically; Brain just stops appending).

256 MiB is a balance:
- Larger segments → fewer files, less overhead per fsync.
- Smaller segments → faster checkpointing and easier deletion of old data.

### 5. Append-only

The WAL is strictly append-only:
- Records are appended at the tail.
- Records are never modified after writing.
- Records are never moved.
- Old records can only be deleted by deleting their containing segment (after a checkpoint covers them).

This simplicity is key. An append-only structure has no concurrency issues for readers (older offsets are immutable) and is friendly to fsync (sequential writes, no random I/O).

### 6. Record format

Each WAL record carries:

```
[record_header: 32 bytes]
[record_payload: variable]
[record_footer: 8 bytes (CRC32C of header + payload)]
```

The record header is exactly 32 bytes and holds:
- `lsn` (8 bytes)
- `record_type` (1 byte) — encode, link, space transaction, etc.
- `flags` (1 byte)
- 2 reserved bytes
- `payload_length` (4 bytes)
- `timestamp_ns` (8 bytes, unix nanoseconds)
- `space_id_lo64` (8 bytes — the **low 64 bits** of the space UUID, for cheap filtering during a SUBSCRIBE scan; the full 16-byte id is in the payload where it is needed)

Detailed format is in § Record formats below.

### 7. Synchronization

Appends reach the segment through one **group committer** task per shard, which owns the active `WalSegment`. Appenders enqueue records on a channel and await a per-call ack; the committer:

1. Awaits the first record of a batch.
2. Takes every record already queued behind it into the active segment's append buffer, without waiting for more (see below).
3. Submits a `write_at` for the whole buffer, then an `fdatasync` — both through io_uring on this shard's executor.
4. Once the kernel signals the `fdatasync` complete, every record in the batch is durable.
5. Signals every pending ack with its LSN.

Several appenders can be in flight at once on a shard, because the shard dispatches many requests concurrently (its slice of the request share of available memory, `dispatch_permits_per_shard`). They are not a contention problem: the committer owns the segment, and all of them live on the same single-threaded executor, so there is no cross-thread synchronization on the hot path.

Two producers reach the committer:

- The **WAL-drain task**, which carries writer and space-owner batches across the bounded channel that bridges the `Send + Sync` writer handle to the `!Sync` `Wal`. It enqueues each batch (`Wal::enqueue_many`) in channel order without waiting for its sync, so LSNs are assigned in a single well-defined order and batches from every space on the shard reach the same syncs. A second loop in the same task awaits each batch's durability in enqueue order — which is LSN order — and only then replies; no batch is answered before its records are durable.
- The **checkpoint path**, which appends `CHECKPOINT_BEGIN` and `CHECKPOINT_END` directly.

### 8. Group commit

Instead of a sync per record (slow), the WAL uses **group commit**: many records share a single `write_at` + `fdatasync` pair.

There is no window and no batch cap. Each flush covers whatever was enqueued since the previous flush started: records that arrive while a sync runs queue on the channel and form the next flush, so the committer never waits for a batch to fill and a lone record syncs at once. What bounds a flush is what the shard admitted — the senders' byte budgets — and the device's sync time decides how much arrives during one. `brain_storage::wal::wal_syncs()` counts the flushes the process has completed.

Detailed group-commit protocol is in § Durability below.

### 9. The active segment's lifecycle

```
[empty]
   ↓ (first append)
[active, growing]
   ↓ (size threshold)
[full, sealed → read-only]
   ↓ (referenced by recent state)
[old, retained]
   ↓ (covered by checkpoint)
[old, eligible for deletion]
   ↓ (deletion sweep)
[deleted]
```

Brain keeps recent old segments around even after they're checkpointed, in case SUBSCRIBE clients are still consuming them. The retention policy is in [`05_checkpointing.md`](05_checkpointing.md).

### 10. WAL on cold start

On a fresh shard's creation:

1. Brain creates `wal/0000000000.wal` with a 4 KB header.
2. The first append (LSN 1) goes into this segment.
3. Subsequent appends extend the segment.

The WAL's segment header carries:

- Magic bytes ("BWAL" — Brain WAL).
- Shard UUID.
- Starting LSN of this segment.
- A CRC32C over the header.

### 11. WAL on recovery

On restart, Brain:

1. Lists all `*.wal` segments.
2. Sorts them by name.
3. For each segment in order, reads records and applies them to in-memory state.
4. Stops at the first record that fails CRC validation (assumed truncated due to crash).
5. Computes the next LSN from the last successfully-read record.

Detailed recovery procedure in [`04_recovery.md`](04_recovery.md).

### 12. The fsync barrier and what it means

When this chapter says a record is durable, it means the `fdatasync` following its batch's `write_at` has completed. For NVMe SSDs:

- A successful `fdatasync` means the data is in the device's write buffer or beyond, depending on device-level flush behaviour.
- For devices honouring FUA (Force Unit Access), the data has reached non-volatile media.
- For consumer-grade SSDs without it, a power loss may still lose buffered data; that is a property of the device, not of Brain.

Brain trusts the kernel's sync semantics. Operators are responsible for using storage that honours them. Most enterprise storage does; cheap consumer hardware sometimes lies.

### 13. WAL throughput

**No WAL throughput figure has been measured.** What bounds it is one `write_at` plus one `fdatasync` per batch, amortised across every record enqueued during the previous sync, on one shard's executor — so the ceiling is the device's sync rate times the mean batch size, and both are the deployment's.

A tighter bound sits above the device: a shard admits at most `dispatch_permits_per_shard` concurrent requests ([`../14_concurrency/02_writer_model.md`](../14_concurrency/02_writer_model.md)), so no more than that many writer batches can be inside one window regardless of offered load.

The write rate is per-shard, and shards are independent (§11 under Durability), so aggregate throughput scales with the shard count until the device saturates. Measure it on the deployment rather than quoting a figure.

### 14. The WAL's relationship with the metadata store

The metadata store (redb) has its own internal log/journal that ensures atomicity of redb transactions. The Brain WAL is at a higher level: it logs operations that may span multiple redb transactions (e.g., an encode that updates the metadata table and the edge table).

The interaction:

1. Brain writes its own WAL record.
2. The record's batch is made durable (`write_at` + `fdatasync`).
3. Brain inserts into the HNSW — before the transaction opens, so a failure abandons the write while the wtxn's lifetime stays minimal.
4. Brain begins a redb transaction.
5. Brain modifies redb tables (with redb's internal journaling) and commits, which syncs internally.

If the system crashes after step 2 but before step 5's commit, recovery replays the WAL record, which redoes steps 4–5. The arena is not in this sequence at all: nothing on the live path writes a slot ([`03_write_path.md`](03_write_path.md) §5).

Detailed write-path protocol is in [`03_write_path.md`](03_write_path.md).

## Record Formats

The byte-level format of WAL records. Implementers MUST produce these layouts; recovery and SUBSCRIBE consume them.

### 1. The segment header

Each segment file begins with a 4 KB header:

| Offset | Size | Field | Type |
|---|---|---|---|
| 0 | 4 | magic | "BWAL" (0x42 0x57 0x41 0x4C) |
| 4 | 16 | shard_uuid | UUIDv7 |
| 20 | 8 | segment_seq | u64 LE (matches the file name) |
| 28 | 8 | starting_lsn | u64 LE (first LSN in this segment) |
| 36 | 8 | created_at | u64 LE, unix nanoseconds |
| 44 | 4 | header_crc32c | u32 LE, computed over bytes [0..44] |
| 48 | 4048 | reserved | zero |

After the header (offset 4096), records begin.

### 2. The record header (32 bytes)

Each record starts with a 32-byte header:

| Offset | Size | Field | Type |
|---|---|---|---|
| 0 | 8 | lsn | u64 LE |
| 8 | 1 | record_type | u8 |
| 9 | 1 | flags | u8 |
| 10 | 2 | reserved | zero |
| 12 | 4 | payload_length | u32 LE |
| 16 | 8 | timestamp | u64 LE, unix nanoseconds |
| 24 | 8 | space_id_lo64 | u64 LE (low 8 bytes of the space UUID) |

The full `space_id` is 16 bytes; only the low 64 bits sit in the header, for cheap filtering during a scan. The full id is in the payload where it is needed. The header deliberately carries no `namespace_id`: the namespace is implied by the shard's own scope, and a 16-byte key in a 32-byte header would leave no room for the LSN and length fields a scan needs first.

After the record header comes the payload (variable length, exactly `payload_length` bytes), followed by an 8-byte footer:

| Offset (relative to footer) | Size | Field | Type |
|---|---|---|---|
| 0 | 4 | payload_crc32c | u32 LE (CRC32C over the entire record header + payload) |
| 4 | 4 | reserved | zero |

Total record size: `32 + payload_length + 8`.

### 3. Record types

The `record_type` byte:

| Value | Type | Description |
|---|---|---|
| 0 | Reserved | Never used |
| 1 | ENCODE | A new memory was created |
| 2 (0x02) | Reserved | Retired standalone FORGET |
| 3 | LINK | An edge was added |
| 4 | UNLINK | An edge was removed |
| 5 | UPDATE_SALIENCE | A memory's salience was updated |
| 6 | RECLAIM | A tombstoned slot was reclaimed |
| 7 | CONSOLIDATE | The consolidation worker created a Consolidated memory |
| 10 | CHECKPOINT_BEGIN | A checkpoint started |
| 11 | CHECKPOINT_END | A checkpoint completed |
| 12 | TXN_BEGIN | A transaction started |
| 13 | TXN_COMMIT | A transaction committed |
| 14 | TXN_ABORT | A transaction was aborted |
| 16-127 | Typed-graph, registry and lifecycle records (§21) | |
| 128-255 | Unassigned | |

Each type's payload format is specified below.

### 4. Flags byte

The `flags` byte defines **no** bit: every bit is reserved and written zero. Recovery refuses non-zero flags on typed space records (`0x65..=0x70`) and operation receipts (`0x71`).

That is the whole of the flags byte. There is no transaction-membership bit, no coalescing bit and no replayed bit:

- **Transaction membership** is carried by the `txn_id` in the record's own payload and by the `TXN_BEGIN`/`TXN_COMMIT` bracketing, not by a flag. Recovery's state machine buffers records between a begin and its matching commit; it reads no flag to decide which ones belong (§14).
- **Coalescing** needs no flag because `UPDATE_SALIENCE` is *always* encoded with a count prefix, even for one tuple (§9). One uniform encoder beats branching on a flag.
- **A replayed marker** would have to be written back into an append-only log, which the format does not permit. Idempotency is achieved by checking current state instead (see [`04_recovery.md`](04_recovery.md) §5).

A change-feed event owns no WAL record. Write progress is recorded in the
durable settlement journal as lifecycle events and delivered by journal cursor.

### 5. Exact-space ENCODE payload

`SpaceEncodePayload` carries the full exact-space identity and the memory's
local namespace, subject, session, ID, trust tier and router-selected metadata.
The standalone encode and the ENCODE member of `SpaceTransactionPayload`
share the same checked body. `ENCODE_VECTOR_DIRECT` uses that body as well.

The body carries sealed utterance bytes, optional sealed source context and
the sealed embedding. The source-context field is length-prefixed sealed
bytes, with length zero for absent context. The authenticated plaintext is
a JSON map with `created_at`, `creator`, `submitter`, `audience` entries
`{agent, primary}`, `source` `{id, title, part_of}`, `attachments` entries
`{text, media_type}`, `lang`, `region` and `segments` entries
`{span, created_at, creator}`. Creation time preserves `{value, precision,
zone}` with the civil or instant and zone discriminants defined by the
[source time layout](../04_wire_protocol/02_wire_format.md#114-source-context-and-assertion-values).
Segment spans are validated against the original utterance when opening
the record. Source context and text are bound to the exact
space and subject. Replay restores the recorded bytes and preserves absence.

`ingested_at` is a separate `u64` little-endian Unix-nanosecond acceptance
stamp in the ENCODE body, after the response blob and before the subject field.
A standalone ENCODE repeats the stamp in the WAL header timestamp. A
transactional ENCODE matches the member timestamp to the nested ENCODE
stamp and records the transaction commit stamp in the outer record.
Recovery checks the matching timestamps and copies the recorded ingestion
value into the memory row, timeline and stage record. The assertion time
lives with the assertion in §21.

The plaintext text length and vector dimensions are carried explicitly. The
embedding is a little-endian `f32` run before sealing. An absent vector has zero
dimensions, and a present vector must match `brain_core::VECTOR_DIM` (1024).
The arena holds slot metadata only. The request digest and encoded reply
restore idempotency. The record carries no dedup decision: a record whose
optional content hash is present restores its fingerprint index entry under
the recorded scope, and every native ENCODE record carries one.

After the ENCODE body, `SpaceEncodePayload` carries `sealed_source`: the
caller attribution (client request ID and API key ID) sealed under the
memory row's payload key, length-prefixed, with length zero when the write
named neither. It is distinct from the source context inside the body.
Recovery restores the attribution row from it. An ENCODE member of
`SPACE_TRANSACTION` appends a predecessor presence byte and, when present,
the 16-byte ID of the current memory it supersedes in the same space.

### 6. Grouped memory lifecycle members

`SPACE_TRANSACTION` (`0x66`) carries an ordered set of typed members for one
namespace, space and physical generation, identified by the transaction ID
within that scope. The member wrapper carries its own request ID, request hash
and operation timestamp. The nested request ID must match the wrapper. The
nested namespace and space must match the group, and the memory ID must belong
to that namespace.
(`crates/brain-storage/src/wal/payload/space_transaction.rs:710–729,776–810,950–975,1085–1099`)

| Member tag | Member | Nested body in byte order |
|---|---|---|
| `0x01` | FORGET | Memory ID, request ID and space ID (16 bytes each), namespace ID (u32 LE), mode (u8), reason (u8) |
| `0x04` | RESTORE | Memory ID, request ID and space ID (16 bytes each), namespace ID (u32 LE) |
| `0x09` | SCHEMA_PAGE | One schema-rebuild page: owner, target, expected cursor and the page's sealed selection |
| `0x0A` | BACKFILL | Namespace ID (u32 LE), space ID (16 bytes), memory ID (16 bytes), mode (`0` live, `1` dry run), extractor count (u8, 1–64), extractor IDs (u32 LE, strictly ascending) |

The transaction record schema byte is `5`.

FORGET mode is `0` for soft or `1` for hard. The reason byte is `0` for
client request or `1` for eviction. The decoder requires complete consumption
of each nested body.
(`crates/brain-storage/src/wal/payload.rs:1480–1518`,
`crates/brain-storage/src/wal/payload/space_transaction.rs:617–635,776–810`)

The generation owner applies the members in order in one records transaction.
FORGET applies the tombstone and cascade. RESTORE reactivates the soft-forgotten
memory and reverses the applicable cascade effects. State changes, receipts and
per-memory history at the group LSN commit together. A failed application
commits none of these effects. Recovery uses the same grouped application path.
A matching committed transaction receipt skips member application, so replay
does not append lifecycle history a second time for that group LSN.
(`crates/brain-metadata/src/recovery/memory.rs:2044–2054,2166–2180,2243–2275,2380–2412`)

Raw WAL tags `0x02` and `0x64` are reserved. The raw record decoder rejects
them as unknown record types (`crates/brain-storage/src/wal/kinds.rs:19`).
The nested member tags are internal to the WAL. Public native FORGET and
RESTORE use the [native opcode registry](../04_wire_protocol/03_opcodes.md).

### 7. LINK record payload

```
struct LinkPayload {
    source: NodeRef,                 // not a bare MemoryId
    target: NodeRef,
    edge_kind: EdgeKindRef,          // Builtin(EdgeKind) | Mentions | Typed(RelationTypeId)
    weight: f32,
    origin: EdgeOrigin,              // explicit vs auto-derived
}
```

The endpoints are `NodeRef` and the label is `EdgeKindRef` rather than a bare `MemoryId` and a single byte, so one WAL kind carries memory-to-memory edges, mention edges (`Memory →(mentions)→ Entity`) and typed-relation references through the same frame. `EdgeKindRef` has three forms — a builtin kind, `Mentions`, and a typed relation id — with tags 3..=255 reserved.

`EdgePayload`, the inline edge form inside an `ENCODE` record (§5), has the same shape.

### 8. UNLINK record payload

```
struct UnlinkPayload {
    source: NodeRef,
    target: NodeRef,
    edge_kind: EdgeKindRef,
    edge_seq: u32,                   // for multi-edges
}
```

### 9. UPDATE_SALIENCE record payload

```
struct UpdateSaliencePayload {
    updates: Vec<SalienceUpdate>,    // u32 count prefix, then the tuples
}

struct SalienceUpdate {
    memory_id: MemoryId,
    new_salience: f32,
    reason: SalienceReason,          // 0 = Access, 1 = Decay, 2 = Explicit
}
```

The count prefix is **always** emitted, `1` in the non-coalesced case. One uniform encoder is simpler than branching on a flag at this layer — which is also why there is no coalesced flag in the flags byte (§4).

These records are the most numerous kind in a typical workload: every access boost and every decay pass produces salience updates. Carrying several tuples in one record is what keeps them from dominating the log.

### 10. RECLAIM record payload

```
struct ReclaimPayload {
    slot_id: u64,
    old_version: u32,
    new_version: u32,
    memory_id: MemoryId,             // appended after the base three fields
}
```

`memory_id` is carried so the metadata sink can delete the reclaimed memory's row by primary key in O(1) instead of scanning the `memories` table.

The grace-expiry worker produces RECLAIM through the shard writer before
teardown. The payload is exactly 32 bytes; framing adds a 32-byte header and
8-byte footer, for a 72-byte logical record before batching or I/O overhead.

The apply contract is:

- `slot_id == memory_id.slot()` and `old_version == memory_id.version()`.
- `old_version + 1` must be representable and `new_version` must be at least
  that value. Live admission selects `max(stored_version, old_version) + 1`
  before append; exhausted candidates are skipped without a record.
- The full MemoryId supplies namespace routing and the exact primary key.
  No vector, text, key or edge list is included. The accepted decision is
  replayed without recalculating grace from recovery wall-clock time.
- Primary row, scope membership, sealed payload, adjacent-edge, evidence and
  undo cleanup commits atomically with `max(stored_version, new_version)` in
  the owning namespace store. Repeating apply does not increment again.
  An absent primary row still receives idempotent by-ID cleanup and monotonic
  retirement; scoped cleanup uses the row when it exists.
- Derived HyPE aids are deleted in their separate cache transaction after
  primary commit, on live apply and replay. The writer marks the LSN committed
  only after both phases succeed.
- Arena replay MUST preserve an occupied slot above `old_version`, and any
  slot above `new_version`. Otherwise it raises the version monotonically,
  clears flags, stamps the record time and refreshes the metadata-only CRC.

Restore and Forget contend with reclamation through a per-memory lifecycle
reservation acquired before WAL append. Cached successful retries remain
available before contention checks. Reclaim skips a busy memory; a new
Restore/Forget submission for it returns Conflict without appending.

Once reclaim starts its append, cancellation or failure conservatively keeps
the memory reserved until restart, even when durability is uncertain. A
WAL-durable but unapplied record remains outstanding in the committed
watermark; the drain MUST NOT abandon it because the reply receiver vanished.
Recovery completes the decision before the shard serves again. There is no
in-process retry promise for an interrupted accepted reclaim.

RECLAIM retires an occupant; it does not authorize slot recycling. The
persistent shard-wide slot cursor and witness survive deletion. This
contract assumes the primary teardown remains one transaction: splitting it
would require storing scope independently of the deleted row.

### 11. CONSOLIDATE record payload

```
struct ConsolidatePayload {
    new_memory_id: MemoryId,
    namespace_id: NamespaceId,
    space_id: SpaceId,
    source_memory_ids: Vec<MemoryId>,
    sealed_text: Vec<u8>,
    text_len: u32,
    sealed_vector: Vec<u8>,
    vector_dims: u16,
    embedding_model_fp: [u8; 16],
    tier: u8,
}
```

Plus the implied edges: `DERIVED_FROM` from the new memory to each source. These edges get their own LINK records, written as part of the same transaction (TXN_BEGIN/TXN_COMMIT bracket).

### 14. Transaction records

```
struct TxnBeginRecord {
    txn_id: TxnId,                   // 16 bytes
    expected_record_count: u32,      // Hint for recovery; not strict
}

struct TxnCommitRecord {
    txn_id: TxnId,
}

struct TxnAbortRecord {
    txn_id: TxnId,
    reason_code: u32,
}
```

Records within a transaction carry the `txn_id` in their payload. They set **no flag** — the only defined flag bit means "subscribe event" (§4), and transaction membership is decided by the bracketing plus the payload's id.

Recovery treats transactional records as a unit:
- TXN_BEGIN seen, TXN_COMMIT seen: apply all records in between.
- TXN_BEGIN seen, TXN_ABORT seen: discard all records in between.
- TXN_BEGIN seen, neither commit nor abort (partial transaction at end of WAL): discard.

### 15. CHECKPOINT records

Checkpoint records are detailed in [`05_checkpointing.md`](05_checkpointing.md). Briefly:

```
struct CheckpointBeginRecord {
    checkpoint_id: u64,
    started_at: u64,
}

struct CheckpointEndRecord {
    checkpoint_id: u64,
    durable_lsn: u64,                // All records up to this LSN are reflected in the checkpoint
    arena_capacity: u64,
}
```

A durable checkpoint captures the source rows with their sealed context and
`ingested_at`, the active derivation generation of each memory, the sealed
canonical assertion and receipt rows described in §21, and their linked
projections and settlement state from the same committed snapshot. The
stored schema generation identifies even a completed empty assertion set.
The checkpoint marker identifies the durable LSN. The snapshot carries the
data rows. The publication barrier must complete before retention can
discard covered WAL. Recovery starts from that snapshot and applies later
complete records through the same owner generation checks.

Deploy this storage shape on fresh volumes. Re-ingest source into those
volumes with the source-aware writer. The rollout has no migration or
compatibility reader.

### 16. Decoder refusal cases

A segment shorter than its complete header is refused before replay. A header
with foreign magic or shard identity is refused even if its CRC matches.

### 17. Record alignment

Records are **not padded to any alignment** within a segment. They are packed back-to-back at byte offsets, and the file's tail is the next free byte.

Nothing requires otherwise. The WAL is a buffered file, not `O_DIRECT` (see § Durability below), so neither the buffer's address nor a flush's length has to be a multiple of a block size, and no flush is padded up to a boundary. That is the main simplification buffered I/O buys here: the framing has no alignment rules to state.

### 18. CRC32C semantics

The footer's `payload_crc32c` covers:
- The 32-byte record header.
- The variable-length payload.

Coverage includes the sealed source context and the complete assertion-set
fragment, including its receipt, resolved mutations and settlement bytes.

It does **not** cover itself. The CRC is computed last; it's the receiver's check on the rest.

CRC mismatches during recovery indicate truncation (last record was being written when the crash happened) or corruption (rare). Recovery treats any CRC failure as "truncate here; everything after this point is lost" — which is correct for the truncation case.

### 19. Maximum record size

A record's `payload_length` field is u32, so the framing could carry up to 4 GiB. Brain caps it at `MAX_PAYLOAD = 16 MiB`, a **compiled-in constant with no configuration key**.

The cap is enforced as a fail-stop, not as a graceful rejection: `WalRecord::encode_into` asserts the payload fits and **panics** if it does not. Request-layer validation is what keeps an oversized payload from ever reaching the encoder, and the panic is the backstop for an internal invariant violation — consistent with the rule that Brain never silently writes corrupt bytes.

In practice:

- ENCODE records are a few KiB, including the sealed 4096-byte plaintext embedding plus the text and the stored response payload.
- CONSOLIDATE records are larger: several source ids, the summary text, and a vector.
- Other kinds are much smaller.

### 20. Record indexing

The WAL is sequential; finding a specific LSN requires reading from the segment that contains it. The starting LSN of each segment is in the segment header, so binary-searching across segments is fast.

Within a segment, records are scanned linearly. There's no per-record index; for SUBSCRIBE clients consuming forward, this is the natural access pattern.

For random-access patterns (recovery only needs sequential), no index is needed.

### 21. Typed-graph record types

Entity / statement / relation / schema / audit mutations go through the same WAL. These occupy the reserved range above `0x0F`; the segment header, 32-byte record header, footer CRC, and transaction bracketing rules in §1–§4 and §10 are unchanged. The frame body selects its parser by `record_type`:

| Value | Record type | Body |
|---|---|---|
| 0x10 | ENTITY_CREATE | entity record |
| 0x11 | ENTITY_UPDATE | entity attribute / alias delta |
| 0x12 | ENTITY_MERGE | merge of one entity into another |
| 0x13 | ENTITY_TOMBSTONE | tombstone mark |
| 0x14 | ENTITY_RENAME | canonical-name rename (alias-trail policy) |
| 0x15 | ENTITY_UNMERGE | reverse of a prior merge |
| 0x20 | STATEMENT_CREATE | statement record |
| 0x21 | STATEMENT_SUPERSEDE | (old, new) supersession |
| 0x22 | STATEMENT_TOMBSTONE | tombstone |
| 0x30 | RELATION_CREATE | relation record |
| 0x31 | RELATION_SUPERSEDE | supersession |
| 0x32 | RELATION_TOMBSTONE | tombstone |
| 0x40 | SCHEMA_UPDATE | schema document |
| 0x50 | AUDIT | extractor / resolution audit entry |
| 0x60 | SPACE_CREATE | space registry row provisioned |
| 0x61 | SPACE_DELETE | space scope-prefix delete (registry + cascade) |
| 0x64 | Reserved | Retired standalone RESTORE_MEMORY |
| 0x65 | SPACE_ENCODE | exact-space memory write (§5) |
| 0x66 | SPACE_TRANSACTION | exact-space transaction, including source-aware ENCODE, grouped memory lifecycle (§6), session, schema-page requeue and backfill members |
| 0x68 | SPACE_DERIVATION | generation-scoped assertion publication or settlement, or a separately authored graph write |
| 0x6C | SPACE_SCHEMA | checked schema activation and initial rebuild state |
| 0x71 | OPERATION_RECEIPT | one completed keyed operation's receipt |

`SpaceDerivationPayload` is the sole WAL carrier that publishes assertion
sets. Its sealed extraction entry carries `AssertionSetRows`, the shared
checked fragment for WAL, checkpoint and owner storage. The entry also
carries the resolved entity and projection mutations and the settlement or
rebuild-ticket outcome. A terminal settlement has its own extraction body
and leaves the last complete set intact. Request-origin graph writes use
their own body. An abandoned extraction settlement records its failure cause
(permanent provider failure, retry exhausted, publication failed or invalid
data), which space status reports. The derivation record schema byte is `3`.
Entry origin tag `0` is extraction and `1` is request; each carries a subject
presence byte, a body tag (`0` assertion set, `1` terminal settlement, `2`
authored graph) and the length-prefixed seal. An assertion set carries the
memory's answered questions (HyPE) with their embeddings, each embedding's
cosines to the memory's contrast questions, and the entities each asks about, so replay rebuilds them without an embedder call. The encoder checks the origin/body pairing and the whole
encoded derivation record cap before append.

#### 21.1 Canonical assertion-set fragment

The plaintext starts with the format discriminator `canonical-assertion-set`
followed by a NUL byte. It then carries these fields in order.

| Field | Encoding |
|---|---|
| Derivation key | 16-byte big-endian `MemoryId`, then nonzero `u64` LE generation |
| Source revision | Nonzero `u64` LE |
| Schema generation | 32 raw bytes |
| Assertion rows | `u32` LE count, then one length-prefixed section per row in strictly increasing ordinal order |
| Derivation receipt | One length-prefixed section |

A section and a UTF-8 string each start with a `u32` LE byte length. Spans
are pairs of `u32` LE byte offsets. Counted arrays use `u32` LE counts.
Booleans and option presence use single bytes `0` and `1`, followed by the
value for a present option. Scoped assertion references carry the 16-byte
memory ID, `u64` LE generation and `u32` LE ordinal. Entity IDs carry 16
UUID bytes. The fragment is bounded by the 256 KiB derivation-record cap,
with at most 512 assertion rows and potentially tighter owner limits.
Each row can carry up to 4,096 fillers across roles and circumstances,
16 attribution steps and 32 links. The decoder checks bounds before
allocation and consumes the complete row, section and fragment.

Each row stores, in sequence, the local `u32` LE ordinal, restated `text`,
source `span`, kind, optional predicate, counted roles, counted
circumstances, polarity, modality, recurrence, counted attribution,
counted links, `nested`, 32-byte schema generation and fallback. The
predicate stores `base_form`, `definition`, optional `text` and `span`,
`lang`, a resolution byte (`0` open, `1` declared followed by a `u32`
LE predicate ID) and a `symmetric` boolean byte. Kind uses event/state and polarity positive/negative in
tag order from zero. Modality tags `0`–`10` are actual, possible, expected,
intended, scheduled, desired, required, permitted, counterfactual, recommended
and asked.
Recurrence tags `0` and `1` are single and recurring.

Each filler begins with a structural slot byte (`0`–`14` in this order:
subject, object, recipient, participant, content, origin, destination,
qualifiers, about, location, time, reason, manner, condition, quantity).
Next come citation (span with byte range, creator, primary audience,
inferred in tag order from zero), optional schema role and value. Value
tags are `0` entity ID and optional mention text, `1` literal text, `2`
quantity, `3` time and `4` scoped assertion reference. Content appends
an optional question (`0` whether, `1` which plus the slot byte), a
qualifier appends its label, and reason appends an optional purpose flag.

Quantity stores the decimal string (tag `0`) or inclusive low and high
decimal strings (tag `1`), unit text and optional code, property, optional
entity or role `of` (tags `0` and `1`), `approximate`, optional assertion
and `u16` LE quantity ordinal for `subset_of`, `inferred`, `derived`, and
optional spans for `value`, `unit` and `of`. Time stores optional cited
text, span and EDTF value, followed by precision, zone, `approximate` and
optional anchor. The anchor stores the target assertion ID, a relation
byte (`before`, `after`, `during`, `starts`, `ends`, `until` in tag order
from zero), and optional duration (`0` exact, `1` at most). Precision tags
`0`–`9` are year, season, month, week, day, part of day, hour, minute,
second and nanos. Zone tags are `0` floating, `1` IANA name, `2` signed
`i32` LE offset in seconds east of UTC.

Each attribution step stores the agent (tags `0`–`5`: entity ID, literal,
creator, audience, source, segment creator), basis (tags `0`–`3`:
observed, reported, recorded, inferred) and optional span. Each link
stores a kind byte (tags `0`–`4`: corrects, exception_to, instead_of,
part_of, supports) and the scoped target ID. Fallback tags are `0`
declared, `1` open and `2` unstructured with optional `created_at`.
For that creation time the point starts with `0` for `i128` LE Unix
nanoseconds or `1` for civil (`i32` LE year, five bytes for month through
second, `u32` LE nanoseconds), followed by precision and optional zone.

The complete receipt stores counted detect findings, compose used and
unused finding IDs, typed outcomes and opened roles, admission outcomes, slot
downgrades, admission diagnostics, and compose-window failures. A refused compose outcome
stores its reason tag, its fact path, its withheld fact (tag `0` none, or `1` then the
relation and subject words) and its refusal detail: tag `0` none; `1` a refused role,
then its relation, slot byte, reference label byte (`0`–`7`: speaker, addressee,
reader, speaker group, narrator, named, pro-form, described), words and designation
failure byte (`0`: uncited); `2` a refused link, then its relation and link failure byte (`0` no
window fact, `1` no prior fact). Refusal words are a length byte, `0` when absent, then
trimmed nonblank UTF-8 of at most `MAX_REFUSED_WORDS` = 255 bytes, the most one length
byte states. A detail is present exactly when the reason
is the invalid reference; encoder and decoder both refuse any other pairing. After the
outcomes, the opened roles are a `u32` LE total of every role the derivation opened,
listed or not, and a `u32` LE count of the listed roles, then per role, ordered by ordinal and
fact path: the compose ordinal (`u32` LE), the role's fact path, slot byte, reference
label byte, key byte (`0` kept as its words, `1` name, `2` description), words (as
refusal words) and placement failure byte (`0`–`4`: no agent, no identity,
contradicted, no referent, no members). An opened role names a decoded outcome, appears
once, counts against the receipt row limit, and carries words whenever it has a key;
encoder and decoder refuse any other row. The admission diagnostics follow the slot
downgrades in the same form: a `u32` LE total of every diagnostic, listed or not, a `u32`
LE count of the listed ones, then per diagnostic its ordinal (`u32` LE), kind byte and fact
path (`0` when absent). A total below its listed rows, or above them while fewer than
`MAX_RECEIPT_LISTED_ROWS` are listed, is refused. Admission diagnostic kind tags are dense from
`0` in this order: declared role mismatch, declared value mismatch, missing time anchor,
unresolved time anchor, stringified field repaired, quote normalized, missing fact link,
ambiguous fact link, self fact link, invalid fact link, slot quote not found, slot quote
ambiguous, time invalid EDTF, time precision mismatch, time duration mismatch, time
actual after created-at, time unsplit range, time year from reference, ungrounded value,
replaced value denied, agent designation ignored, time invalid recurrence, time
recurring point, same-as malformed, same-as no entity.

The receipt's bounds follow from two policies and the row layout above. The derivation
record is at most `MAX_DERIVATION_RECORD_BYTES` = 256 KiB, so one record never
monopolises a group-commit batch, and a receipt takes at most `MAX_RECEIPT_BYTES`, three
quarters of it (196 608 bytes), so the admitted assertions always keep a quarter; both are
policies, because assertions have no widest encoding short of the record cap. Every other
bound is derived (`crates/brain-core/src/nodes/assertion_derivation/receipt_bounds.rs`):

- A word field is one length byte, so words are at most 255 bytes, and a fact path at most
  `MAX_FACT_PATH_BYTES` = 54.
- The receipt with no listed row, every other collection full at its widest row (4096
  findings of 14 bytes and their IDs, 512 refusals of 68 bytes without words, 512 admission
  outcomes, 4096 downgrades, 513 window failures, and the counts and totals), takes 151 610
  bytes.
- One more listed row in each listed collection at once (a refusal keeping four word fields
  instead of none, an opened role, a diagnostic) adds 1 022 + 319 + 60 = 1 401 bytes.
- `MAX_RECEIPT_LISTED_ROWS` is what the receipt's share holds after that:
  ⌊(196 608 − 151 610) ÷ 1 401⌋ = 32 rows of each collection. The widest receipt is then
  196 442 bytes; a compile-time check refuses any change to the layout or the caps that
  makes it exceed `MAX_RECEIPT_BYTES`.

Admitted IDs are reconstructed from the set key and candidate ordinal. The
owner validates spans against the recorded source revision. Assertion links, assertion
values, time anchors and quantity subset references must resolve to other
rows in the same set. The admission owner checks the dependency graph and
quantity targets. Replay preserves the committed identities even when the
transaction is delivered again.

#### 21.2 Assertion publication replay

Recovery verifies framing and checksum before routing to the recorded owner.
The owner authenticates the sealed entry, checks scope, source revision and
generation, and applies the recorded set and effects atomically. Reapplying
the committed generation returns the recorded receipt. Stale entries cannot
replace a newer set. Replay may rebuild postings from the recorded effects.
It does not invoke providers, regenerate candidates or bind entities again.
A partial record leaves the previous complete set visible. A complete durable
publication interrupted before apply is installed once by replay. A corrupt
or incompatible assertion body takes the recovery error path before any rows
from it become visible.

The link body starts with the source count and requires
canonical decoding with complete consumption. The vector body uses a record
kind to select entity or statement embeddings. Entity vector bodies use the
`E` discriminant and authenticate their scope before opening
(`crates/brain-metadata/src/space_derivation.rs`,
`crates/brain-metadata/src/space_link.rs`,
`crates/brain-metadata/src/space_entity_vectors.rs`).

Most of these travel as an **opaque body**: the framing layer transports the bytes unchanged and the typed schema is layered above. Relation create, supersede and tombstone use typed payloads so recovery can rebuild the unified edge row and its sidecar atomically. `SPACE_TRANSACTION` uses the grouped member decoder for memory lifecycle mutations (§6).

Applying a `SPACE_LINK` record settles the source's edge obligations.
Applying an extraction entry in `SPACE_DERIVATION` settles the
`Extraction` obligation with its verdict. These transitions are part of
the settlement journal. For an edge obligation, lifecycle `Completed.count`
is the number of edges the link commit record settles for that source.
Apply may write fewer if an endpoint went stale or a degree cap applies.

On startup, recovery replays standalone records by their supported kinds and
dispatches `SPACE_TRANSACTION` records to the exact generation owner. Derived
indexes (tantivy, entity / statement HNSW) are rebuilt from the authoritative
redb tables (see [`../10_metadata/02_table_layout.md`](../10_metadata/02_table_layout.md)
§14) if missing or corrupt.

A replay failure caused by the **record's own illegality** — a create the API already refused — is a skip, not corruption; see [`04_recovery.md`](04_recovery.md) §5a. The distinction is what keeps one legitimately-refused request from making a shard permanently unbootable.

### 22. OPERATION_RECEIPT payload

| Field | Encoding |
|---|---|
| Namespace ID | 16 bytes |
| Space ID | 16 bytes |
| Idempotency key | 16 bytes |
| Completion time | `u64` little-endian Unix seconds |
| Receipt length | `u32` little-endian byte count |
| Receipt | That many bytes of CBOR |

The receipt must be nonempty and the complete payload must fit the WAL payload
limit. The record header carries the low 64 bits of the space ID. The shard's
receipt ledger durably appends the record after the keyed operation completes
and before it sends the reply. The record stands alone outside transaction
envelopes. A receipt encoding or append failure releases the key for a retry.

The receipt store commits non-durably. A shard checkpoint makes those commits
durable. Recovery re-applies every receipt above the checkpoint's
`durable_lsn` and keeps an existing live receipt for the same key.


## Durability

The WAL's durability mechanism: a buffered io_uring file, `write_at` + `fdatasync`, group commit. This is where Linux kernel primitives meet Brain's per-record guarantees.

### 1. The durability commitment

When Brain acknowledges a state-mutating operation, it has guaranteed:

1. The WAL record is on stable storage.
2. All earlier records are also on stable storage (no out-of-order durability).

The second guarantee is stronger than it has to be and is load-bearing for recovery: the committer owns the file, append offsets increase strictly, and `fdatasync` flushes the *whole* file's dirty data. So a record cannot be acknowledged while an earlier byte of its segment is still volatile — which is what lets recovery treat a durability hole in the active segment as a truncation point rather than as unrepairable corruption ([`04_recovery.md`](04_recovery.md) §10.3).

After acknowledgment, Brain can crash and the operation will be recovered.

### 2. The kernel primitives

#### 2.1 No O_DIRECT

A WAL's access pattern argues for `O_DIRECT` — sequential writes, nothing re-read except during recovery, no benefit from the page cache. Brain does **not** use it.

A segment is a `glommio::io::BufferedFile`. Every open, write and sync goes through io_uring on the shard's own executor, and through the page cache.

What that costs: double-buffering (Brain's append buffer plus the kernel's page cache) and page-cache pollution from bytes nothing re-reads.

What it buys: **no alignment constraints anywhere.** No buffer has to be block-aligned, no flush length has to be a multiple of a block size, and no flush is padded up to a boundary with filler bytes that recovery would have to recognise. Records sit back-to-back at byte offsets (§17 under Record Formats) and the framing has no alignment rules at all.

#### 2.2 No RWF_DSYNC either — `write_at` then `fdatasync`

`pwritev2` with `RWF_DSYNC` would perform the write and return only once the data is durable, in one syscall. Brain uses the two-call equivalent:

```rust
let got = self.file.write_at(buf, offset).await?;   // io_uring
if got != wanted { return Err(ShortWrite { wanted, got }); }
self.file.fdatasync().await?;                        // io_uring
```

The reason is plain: Glommio's typed `BufferedFile` API does not expose `RWF_DSYNC`, so the equivalent is `write_at` followed by `fdatasync`. Same durability guarantee, one extra syscall — **per batch, not per record**, which is what group commit makes cheap.

A short write is treated as a failure rather than retried from the partial offset: `ShortWrite` names what was wanted and what landed.

`fdatasync` rather than `fsync` syncs data but not metadata that does not affect data accessibility. For appends to an existing segment that is the right choice — the file's size update is metadata recovery does not need, because recovery trusts CRC-validated records rather than the file length (§10).

For a **new** segment file, Brain additionally `fsync`s the parent directory, so the directory entry is durable before any record goes into the file.

#### 2.3 io_uring, through Glommio

Both operations are io_uring submissions on the shard's own `LocalExecutor`; the committer task awaits each completion. Glommio owns the ring.

What that buys:
- The shard's reactor stays schedulable while a sync is outstanding.
- Different shards' WALs are different files on different executors, so their syncs are independent (§11).

### 3. The buffer

A `WalSegment` holds a plain `Vec<u8>` append buffer plus the count of bytes already on disk:

```rust
pub struct WalSegment {
    file: BufferedFile,
    write_buf: Vec<u8>,          // no alignment, no fixed capacity
    bytes_on_disk: usize,
    // segment_seq, starting_lsn, shard_uuid, path
}
```

The buffer has **no fixed capacity**; it grows as records are appended. What bounds it is what the shard admitted while the previous sync ran (§4), not an allocation.

`append_record` serializes a record into the buffer and returns the bytes it contributed. It is pure in-memory and touches no disk.

A flush writes the whole buffer at offset `WAL_SEGMENT_HEADER_LEN + bytes_on_disk`, takes the buffer by value (io_uring keeps it for the operation's duration), then advances `bytes_on_disk`. There are two flush operations and the distinction matters:

- **`flush`** — `write_at` only. The records are in the page cache, **not** on stable storage. Used where durability is not being claimed.
- **`flush_durable`** — `write_at` then `fdatasync`. This is the one that backs an ack.

Both are no-ops on an empty buffer.

### 4. Group commit timing

A group commit fires as soon as the committer holds a record and no sync is running: it takes every record already queued and flushes them together. An idle shard holds nothing and waits on the submission channel; a lone record is flushed the moment it arrives.

For very low-rate workloads every record syncs alone and group commit buys nothing, but the floor is one sync. For high-rate workloads one sync covers everything that arrived during the previous one.

### 5. The latency floor

Each record's wait is the remainder of the sync running when it arrived, plus its own flush's sync:

- Waiting for the running sync: at most one sync.
- The `write_at` + `fdatasync` pair: the device's.

**No WAL latency percentile has been measured** on deployment hardware.

### 6. Pre-allocation

On creating a segment, Brain pre-allocates its full 256 MiB — **keeping the logical file length unchanged**:

```rust
file.pre_allocate(WAL_SEGMENT_SIZE_BYTES as u64, /* keep_size */ true).await
```

Two consequences of `keep_size = true`:

- **Recovery keeps reading only record bytes.** The file's reported length still ends at the last written byte, so a reader does not have to distinguish reserved space from records.
- **`ls -l` reports the logical size, not 256 MiB.** The reservation shows up in the block count, not the length.

What the reservation buys is that later appends do not have to extend filesystem extents.

It is **best-effort**. If `pre_allocate` fails — an unsupported filesystem, for instance — the failure is logged at warn ("continuing with extent growth") and segment creation proceeds. Pre-allocation is therefore not a disk-full early warning: a deployment where it silently no-ops still meets ENOSPC mid-record.

### 7. Segment rollover

`Wal` triggers a rollover when the active segment plus the next record would exceed `max_segment_bytes`. The sequence:

1. Drain the current group commit, flushing the last records into the old segment.
2. Close the old segment.
3. Create the new segment file, write its 4 KB header, and `fdatasync` it.
4. `fsync` the WAL directory, so the new file's directory entry is durable.
5. Install a fresh committer; subsequent records go to the new segment.

A rollover is serialized by a dedicated permit. A second appender that also chose rollover blocks on that permit and, on acquiring it, observes the advanced segment sequence and retries against the fresh committer — rather than tearing down a committer twice.

A write batch that straddles a rollover therefore costs one extra sync: the drain's, plus the new segment's header sync.

### 8. The durability protocol

For a single record:

1. The record is enqueued on the committer's submission channel; the appender holds an `AppendHandle` backed by a one-shot ack channel.
2. The committer, having taken the first record of a batch, takes every record already queued behind it.
3. `flush_durable`: one `write_at` for the whole batch, then one `fdatasync`.
4. Every pending handle in the batch is signalled with its LSN.

The appender awaits `AppendHandle::wait()`, which is the point at which durability is observed. The handle is `#[must_use]`: dropping it without awaiting means durability was never observed.

### 9. Failure of the underlying device

A failed flush is **terminal for the process**, not a transient to retry. There is no circuit breaker, no consecutive-failure window and no threshold:

1. The failure latches the shard's `WalFault`, shared by every committer the shard will ever start — including one a rollover installs, so replacing the committer task cannot lose the refusal.
2. Every in-flight handle receives `CommitError::WalBroken`.
3. Every subsequent append receives the same.
4. The latch is **never cleared**. Only restarting the shard process clears it, because that re-derives the WAL tail from the bytes actually on disk.

Operations surface this to clients as `ShardStorageFaulted` (`0x00A0`, category `OperatorIntervention`) — terminal, and explicitly not to be retried.

**No marker is written to disk.** Recovery derives `next_lsn` and the physical tail from the bytes themselves, so the dangerous divergence cannot survive a restart; if the underlying cause persists, the first flush after restart latches again immediately. A sticky on-disk marker would turn a transient device fault into a shard that refuses to boot until an operator deletes an undocumented file.

Why terminal rather than retried: a durability failure means the shard can no longer prove that *any* write reached stable storage. Acking something it cannot log is the one thing it must never do.

### 10. The data-only sync choice

Brain syncs with `fdatasync` rather than `fsync`. This means:

- Data writes are synchronized.
- File metadata changes (file size, modification time) might not be synchronized.

For the WAL, file size changes are not strictly needed for durability:

- After a crash following a write but before the size update is durable, recovery reads the file expecting the old size.
- The data already written is on disk (the data sync ensured it).
- Recovery will see records past the "logical" file end, validate their CRCs, and process them.

This works because the WAL is append-only and CRC-checked. Brain does not depend on the file size as the truth; recovery depends on CRC-validated records.

### 11. Cross-shard fsync independence

Each shard has its own WAL. Different shards' fsyncs are independent:

- Different file descriptors.
- Different io_uring submissions.
- Different kernel-side queues.

A slow write on shard A does not delay shard B's. This matters for the latency tail: per-shard isolation keeps one slow shard from dragging down the rest of the process. Those shards are executors on cores of the same machine — Brain is a single-node server, so there is no cluster here to poison.

### 12. Battery-backed write caches and the SSD's role

On enterprise SSDs honouring FUA (Force Unit Access), `fdatasync` reaches non-volatile media. On consumer SSDs without it, the data may sit in a volatile DRAM cache that survives only as long as the device's super-capacitor allows.

For deployments using consumer SSDs, Brain's durability is "best effort" — the kernel reports the write as durable, but a power loss may still lose recently-written records.

Enterprise SSDs with FUA are recommended for production. For development or test, consumer SSDs are fine.

### 13. The reverse case: too-frequent fsync

If the workload has many small writes and the group-commit window does not gather enough records to amortize, sync overhead can dominate. Symptoms:

- High WAL write latency.
- Write throughput well below what the device's IOPS suggest.

**There is nothing to tune.** The group commit has no window and no batch budget (§8 under Overview); the request lane that feeds it is derived from the cores and the boot-measured flush latency, and the segment size key that does exist reaches nothing (§4 under Overview). Salience-update coalescing is already unconditional (§9 under Record Formats).

What is left is structural: the shard's own dispatch bound caps how many writer batches a window can hold, so a shard that cannot fill its windows is a shard whose request concurrency is the limit, not its WAL. Add shards. Changing the window itself means changing `GroupCommitConfig::default()` and rebuilding.

---

*Continue to [`03_write_path.md`](03_write_path.md) for the full ENCODE write path.*
