# 10.01 redb: The Choice

Brain uses [redb](https://github.com/cberner/redb) for the embedded ACID key-value store. This file documents the choice and the alternatives considered.

## 1. The choice

redb is:

- A pure-Rust embedded ACID key-value store.
- A B-tree-based, MVCC-enabled, transaction-safe engine.
- Linux/macOS/Windows compatible (Brain uses Linux).
- MIT/Apache 2.0 licensed.
- Actively maintained.

GitHub: [cberner/redb](https://github.com/cberner/redb).

## 2. The selection criteria

- **Pure Rust.** No FFI, no native dependencies. Brain ships as a single Rust binary; cgo or libc++ dependencies would complicate builds.
- **ACID transactions.** Multi-key atomicity for inserting a memory with its edges.
- **MVCC for concurrency.** Reads don't block writes; writes don't block reads.
- **Embedded.** No external server process to manage.
- **Performance.** Fast enough for Brain's latency targets.
- **License.** Permissive (MIT/Apache 2.0).
- **Maintenance.** Actively developed; bugs get fixed.

## 3. Alternatives considered

### 3.1 RocksDB

The dominant embedded LSM-tree store, used by countless projects. C++ with bindings.

**Rejected because:**

- C++ dependency. Brain wants pure Rust.
- LSM-tree is overkill for Brain's access patterns. Brain's metadata is mostly read-modify-write of small records; LSM's write-amplification is a tax.
- Operationally complex. Tuning compaction, write buffers, etc. requires expertise.
- Binary size and build time are heavy.

### 3.2 sled

A pure-Rust embedded database. Was popular but is no longer actively maintained.

**Rejected because:**

- Maintenance status: the primary maintainer has effectively paused work.
- Bug-finding tools have flagged issues that haven't been resolved.
- Brain does not inherit the bug surface.

### 3.3 SQLite

The world's most-used embedded database. C with bindings.

**Rejected because:**

- C dependency.
- SQL surface area is more than Brain requires (Brain does not need SQL parsing or query optimization on top of redb's primitives).
- Schema migrations are heavy for Brain's model.
- Performance for Brain's access patterns is comparable or worse than redb.

For deployments wanting SQL-style introspection, an external mirror (export to SQLite or PostgreSQL) is feasible at the SUBSCRIBE layer.

### 3.4 LMDB

An mmap-based embedded key-value store. Mature.

**Rejected because:**

- C dependency (via lmdb-rs binding).
- mmap-based; subject to the criticisms in [Pavlo et al. 2022](https://db.cs.cmu.edu/mmap-cidr2022/) for database use.
- Single-writer; Brain prefers multi-reader MVCC.
- API is C-style; less idiomatic from Rust.

### 3.5 Custom

Build a bespoke metadata store.

**Rejected because:**

- Significant time investment.
- Test surface for ACID correctness is large.
- redb is good enough.

### 3.6 fjall

A more recent pure-Rust LSM-tree library. Still maturing.

**Rejected because:**

- LSM-tree access patterns don't fit Brain's workload.
- redb's B-tree better matches Brain's random-access read patterns.

## 4. The redb data model

redb organizes data into **tables**, each table being a typed B-tree:

```rust
pub const MEMORIES_TABLE: TableDefinition<'static, [u8; 16], MemoryMetadata>
    = TableDefinition::new("memories");
```

The key is the `MemoryId`'s sixteen big-endian bytes, not a reference to a `MemoryId`: redb types a table by its key and value signatures, so the byte array is what fixes the ordering the B-tree gives. Every table in Brain is a plain `TableDefinition`; **no table is a `MultimapTableDefinition`** — a one-to-many relationship is expressed as a composite key with a `()` value instead.

Within a table:
- Keys are sorted (B-tree property).
- Range queries are efficient.
- Point lookups are O(log N).

Multiple tables coexist in a single database file.

## 5. Transactions in redb

redb's transactions:

- **Begin a write transaction** with `db.begin_write()`. There's at most one active write transaction at a time.
- **Begin a read transaction** with `db.begin_read()`. Multiple read transactions can be concurrent with each other and with the write transaction.
- **Commit** the write transaction with `txn.commit()`. The commit is persistent.
- **Abort** by dropping the transaction without commit.

Read transactions see a consistent snapshot at the moment they began. They don't see modifications from in-progress write transactions.

Write transactions see their own modifications in addition to the snapshot.

## 6. Performance characteristics

For Brain's access patterns. **Targets, not measurements** — none of these has been measured on this engine, and each read includes the rkyv deserialization the value type performs on the way out ([`02_table_layout.md`](02_table_layout.md) §5), not a pointer into a page:

| Operation | Latency target |
|---|---|
| Get by key (cached) | < 1 µs |
| Get by key (cold) | ~5-10 µs |
| Insert/update single key | < 5 µs (within open txn) |
| Range scan (10 results) | ~10-20 µs |
| Commit (sync to disk) | 0.1-1 ms |

Throughput:
- ~10K-50K commits/sec for Brain's typical transaction sizes.
- Higher for batched writes within a single transaction (~100K rows/sec).

These are comfortable for Brain's targets.

## 7. The disk format

redb uses a single file per database. The format:

- A header (with magic, version, table catalog).
- Pages of B-tree nodes and leaves.
- A free-list for reusing pages.

The format is documented in the [redb internals docs](https://github.com/cberner/redb/blob/master/docs/design.md).

## 8. The internal sync model

redb syncs to disk:

- On every commit (configurable; defaults to sync-on-commit).
- Optionally periodically (asynchronous mode for higher throughput at lower durability).

For Brain, Brain uses sync-on-commit. Brain's WAL is the durability barrier; redb's sync is a defense-in-depth that ensures redb's own state is durable too.

## 9. Compaction and reclamation

redb manages page reclamation internally. When a row is updated or deleted, the old pages become free; redb reuses them.

Periodic compaction can reduce file fragmentation. redb does this automatically; Brain doesn't drive it.

The metadata file's size grows roughly linearly with the number of live records. After many deletes, the file may have unused capacity; redb may reclaim it lazily or expose it for explicit reclamation.

## 10. redb file-format compatibility (upstream)

The redb library guarantees that, within a redb major version, files written by one minor version load in any other minor version. Across redb major versions, the library provides migration tooling.

Brain pins redb to an **exact** version rather than a range (§13) and bumps deliberately.

Brain also has its own format gate underneath redb's, and it is stricter: `__schema_meta` holds a `schema_version` and Brain **refuses a database written by any other version**, rather than migrating it ([`02_table_layout.md`](02_table_layout.md) §6). redb's own minor-version compatibility therefore does not decide whether a Brain data directory opens.

A second, narrower gate sits on the LLM cache: redb types a table by its key and value signatures, so a cache file whose key predates the credential-scope component fails to open and the shard refuses to start ([`02_table_layout.md`](02_table_layout.md) §16.3).

## 11. The risks of redb

redb is younger than RocksDB, SQLite, etc. The risks:

- **Bugs in less-traveled code paths.** Mitigated by Brain's use of stable redb releases plus a strong testing regime in Brain's integration tests.
- **Major version bumps.** Bring migration costs.
- **Maintenance dependency.** If redb stops being maintained, Brain would need to migrate. Mitigated by the file format being relatively simple — a one-time exporter is feasible.

## 12. The stability assumption

Brain treats redb as a stable, ACID-compliant key-value store. Brain does not assume crash-recovery quirks; Brain does not probe edge cases of redb's internals. If redb has a bug that affects Brain, Brain reports and patches it; Brain does not engineer workarounds in Brain's logic.

## 13. The version Brain ships with

Brain pins redb at `=4.1.0` in the workspace `Cargo.toml`. The pin is exact, not a caret range, so a `cargo update` cannot move the on-disk format under a running deployment. `brain-metadata`'s dev-dependency adds the `cache_metrics` feature.

---

*Continue to [`02_table_layout.md`](02_table_layout.md) for the table layout.*
