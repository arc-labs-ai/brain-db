# 16.02 Routing and Shard Assignment

> **TL;DR.** How Brain routes a request to the right shard: bit extraction from a `MemoryId`, or `BLAKE3(space_id)[..8] % shard_count` from a `SpaceId`, with an override map that nothing populates. The assignment is a **pure function** — nothing is recorded at first contact and nothing survives to be looked up, which is why `shard_count` is pinned by the storage-layout record. Routing is a local immutable value; no peer is consulted, because there are no peers.

## Routing

## 1. The routing problem

For each request, Brain must determine which shard handles it.

For space-scoped requests (most): route by space_id.
For memory-scoped requests: route by memory_id (which encodes the shard).
For cross-shard requests: fan out.
For admin requests: targeted at a specific shard.

## 2. The routing table

Brain maintains a routing table:

```rust
struct RoutingTable {
    shard_count: u16,                       // total shards; must be >= 1
    overrides: HashMap<SpaceId, ShardId>,   // startup-time pins for VIP / extra-large spaces
}
```

The table is **immutable after construction** and validated there: a `shard_count` of `0` is rejected, and so is any override whose target shard is `>= shard_count` — a pin to a shard that does not exist is a configuration error, not something to discover at the first request that hashes to it. v1 has no dynamic shard reconfiguration; updates require a restart.

The memory-based route is a free function rather than a table field, because it is pure bit extraction and depends on nothing the table holds.

## 3. Memory-based routing

A MemoryId encodes the runtime `shard_id` in specific bits:

A `MemoryId` is a packed `u128`, big-endian on the wire
(`crates/brain-core/src/ids.rs:152-206`):

```
bytes 0..2    shard_id   u16
bytes 2..8    slot_id    u48
bytes 8..12   version    u32
bytes 12..16  reserved   u32   (must be zero in v1)
```

To route by MemoryId:

```rust
pub fn shard_for_memory(memory_id: MemoryId) -> ShardId {
    memory_id.shard()         // (raw >> 112) as u16
}
```

O(1), no lookup. Brain uses this for FORGET, LINK (to a known target), etc.

## 4. Space-based routing

For a space_id, the routing computes:

```rust
fn shard_for_space(&self, space: SpaceId) -> ShardId {
    if let Some(&s) = self.overrides.get(&space) {
        return s;
    }
    hash_space_to_shard(space, self.shard_count)
}

fn hash_space_to_shard(space: SpaceId, shard_count: u16) -> ShardId {
    let h = blake3::hash(space.as_bytes());              // the 16 UUID bytes
    let hi = u64::from_le_bytes(h.as_bytes()[..8]);      // first 8 bytes, little-endian
    (hi % u64::from(shard_count)) as ShardId
}
```

- Check the overrides map first (for VIP spaces).
- Otherwise, `hash(space_id) % shard_count`.

## 5. The hash choice

BLAKE3 hash:

- Cryptographically strong (good distribution).
- Fast (~2 GB/s on modern hardware).
- Deterministic across runs.

The hash is not security-critical here (it is not protecting against adversarial inputs); Brain uses BLAKE3 because it is already used for content-addressing elsewhere. Consistency.

## 6. The "shard count change" problem

When the shard count changes (operator adds shards), the modulo formula gives different shard assignments for many spaces. Their data would need to migrate to new shards.

Brain does not support shard-count changes at all. The count is recorded in
`layout.json` when the data directory is created and checked on every open: a
pinned count that disagrees with the record refuses to start, and an unpinned
one yields to the record rather than re-deriving itself from the new machine
(`crates/brain-server/src/storage_layout.rs:51-61,118-128`). That refusal is
the feature — without it, moving a data directory to a host with a different
core count would quietly re-route every existing id.

**Consistent hashing is not shipped**, and no flag enables it. The routing
module names it as deferred work alongside multi-shard spaces and `WrongShard`
handling (`crates/brain-server/src/network/routing.rs:12-15`). Were it ever
built, each shard would own a range of hash values so that adding one moved a
portion of one range rather than re-routing roughly every space; the plain
modulo is sufficient precisely because the count never changes.

## 7. The override map

`RoutingTable` carries a `HashMap<SpaceId, ShardId>` of overrides, consulted
before the hash, and validates at construction that every target is inside
`[0, shard_count)` (`crates/brain-server/src/network/routing.rs:55-92`). It has
no configuration surface: the server constructs the table with an empty map
(`crates/brain-server/src/lib.rs:505`), and the config schema has no
`[shards]` section at all — every config struct is
`#[serde(deny_unknown_fields)]`, so inventing one is a boot failure, not an
ignored key.

Pinning a named space to a chosen shard is therefore a future capability, not
an operator knob. The mechanism is in place so that adding one is a config
field and a populate call rather than a change to the read path.

## 8. One space, one shard

A space's data lives on exactly one shard. That is what makes per-shard
linearizability sufficient: every operation on one space is ordered against
every other operation on that space, because they all land on the same
single-writer executor.

Multi-shard spaces are out of scope. The routing module names them, with
"WrongShard" handling and consistent hashing, as deferred work
(`crates/brain-server/src/network/routing.rs:12-15`). A space that outgrows
one shard is the demonstrated operator need that would justify the
distributed-coordination work, not a TOML entry.

## 9. Routing by memory id

When an existing memory is referenced — `FORGET memory_id`, `MEMORY_INSPECT`, a
`LINK` endpoint — the `MemoryId` already encodes its owning shard in its high
16 bits, so routing is a bit extraction and not a hash
(`routing::shard_for_memory`, `crates/brain-server/src/network/routing.rs:115-121`).

This is the same shard the space hash would give, since the space is whole, but
the id path is used anyway: it is O(1) and it stays correct for an id whose
space the caller never names.

## 10. Routing for new spaces

When an ENCODE arrives for a space with no prior memories:

```
1. Check the override map; if the space is present, use that shard.
2. Otherwise hash the space_id: u64::from_le_bytes(BLAKE3(space_id)[..8]) % shard_count.
```

Nothing is established by the first ENCODE and nothing is recorded: the
assignment is a pure function of the space id and the shard count, so every
later request recomputes the same answer. That is why `shard_count` is pinned
by the storage-layout record rather than taken from config on every boot —
changing it would silently re-route every existing id
(`crates/brain-server/src/storage_layout.rs:1-13`).

## 11. Where routing happens

The `RoutingTable` is a small immutable in-memory value held by the connection
layer's `Topology` and read per request. The lookup is a hash and a modulo, or
a `HashMap` probe when the space is in the override map — fast enough that it
is invisible next to the work the request then does.

Routing never leaves the process, and there is no RPC to make: every shard the
table can name is a thread in this process.

## 12. There is no routing to a node

Routing resolves a space or a memory to a **shard index**, never to an address.
No deployment mode maps a shard to a host, no membership table exists, and
nothing gossips. A clustered routing layer is sketched in
[`04_clustered.md`](04_clustered.md), which describes a subsystem that does not
exist.

## 13. The routing cache

There is no cache — the lookup is already O(1), so there is nothing to amortise.

## 14. The `WrongShard` error code

`WrongShard` is a real wire error code (`0x0032`,
`crates/brain-protocol/src/shared/enums.rs:529`) and nothing on the request
path raises it. Its handling is named as deferred work in the routing module
(`crates/brain-server/src/network/routing.rs:12-15`), and it cannot arise
anyway: one listener fronts every shard in the process, and the server itself
computes the route from the space id the authenticated key is bound to.

There is no proxying step, because there is nothing to proxy between.

## 15. The client's role

**Clients do not route.** A client opens one connection to one data-plane
listener and sends its request; the server derives the space from the
connection's authenticated key and resolves the shard itself. No client holds a
routing table, no client sees a shard index, and no SDK handles a `WrongShard`
retry. For callers, sharding is not abstracted away — it is invisible because
it is entirely server-side.

## 16. The "all shards" fan-out

Three reads and three admin listings touch every shard:

- Namespace-wide `RECALL` (see §25), `SPACE_LIST`, and `SUBSCRIBE`.
- `GET /v1/shards`, `GET /v1/workers` and `GET /v1/audit` with no `?shard=`.

Each is a fan-out of channel sends to every shard's executor, awaited together
and merged by the caller. `SPACE_LIST` reports `cross_shard_complete` so a
caller knows whether it saw the whole deployment; the worker listing answers
`207 Multi-Status` with an `errors` array when some shards answer and others do
not.

Fan-out inside the **query planner** does not exist: a plan that would need it
is refused as `PlanError::Unsupported("cross-shard fan-out")`.

## 17. The routing's stability

Once a deployment is configured, routing is stable:

- Same space → same shard (assuming overrides don't change).
- Same memory → same shard (encoded in the ID).

This stability matters for clients (caching) and for application correctness (no surprise migrations).

---

## Shard Assignment

How spaces are durably assigned to shards — the mapping that determines which shard hosts which space's data.

## 18. The assignment problem

Given a fixed set of shards and an arriving space, which shard hosts the space?

The assignment must be:

- **Deterministic** — given the same space_id and same shard count, return the same shard.
- **Stable** — once assigned, the space stays assigned until explicit reconfiguration.
- **Well-distributed** — spaces spread roughly evenly across shards.

## 19. The default: hash-based

The default assignment uses BLAKE3:

```rust
fn shard_for_space(space_id: SpaceId, shard_count: usize) -> ShardId {
    let hash = blake3::hash(space_id.as_bytes());
    let value = u64::from_le_bytes(hash.as_bytes()[0..8].try_into().unwrap());
    (value % shard_count as u64) as ShardId
}
```

A space's storage id is a `UUIDv5` of its structured space string, and BLAKE3
over those 16 bytes distributes uniformly. With 16 shards and 1000 spaces, each
shard gets ~62-63 spaces; a unit test asserts the spread stays inside
±50% of the mean over 10 000 spaces
(`crates/brain-server/src/network/routing.rs:171-193`).

## 20. The override map

See §7. The table consults an override map before hashing, and nothing
populates it; there is no `[shards]` config section to populate it from.

## 21. Why a space is never split

Splitting one space across shards would cost the property the whole design
rests on. Per-shard linearizability is enough precisely because a space is
whole: all of its operations are ordered with respect to each other on one
executor. Spread it over three shards and an ENCODE and a RECALL for the same
space can be concurrent on different cores, and every cross-shard read needs a
merge step with no single order to merge against.

So the capacity answer for a space larger than one shard is a larger shard —
`[shard] arena_capacity_bytes` and the host behind it — not a wider one. The
distributed alternatives (range-based sharding, cross-node fan-out) are
tracked as larger architectural changes in
[`ROADMAP.md`](../../ROADMAP.md), each gated on an operator need the
single-node architecture cannot meet.

## 22. There is no persistent assignment record

**Nothing stores a space-to-shard mapping.** The `spaces` table on a shard is a
registry of the spaces that shard holds — it carries the original space string,
timestamps and display counts, and it carries no shard field at all
(`crates/brain-metadata/src/tables/space.rs:38-60`). The assignment is
recomputed from the space id on every request.

That is a deliberate consequence of §10: a stored mapping would be a second
source of truth that could disagree with the hash, and the storage-layout
record already makes the only input that could change — `shard_count` —
immutable for the life of the directory.

## 23. The "space create" semantics

When a space's `SPACE_CREATE` arrives:

```
1. Check the override map; if the space is present, use that shard.
2. Otherwise hash the space id.
3. Create the space's registry row on that shard.
```

An ENCODE, or any other memory read or write, in a space whose `SPACE_CREATE`
has not run is refused with `InvalidArgument` (code 64) and the message "space
not found"; it creates nothing. The registry row records what the space *is* — its structured string, its
creation time — not where it lives. Every later request recomputes the same
shard from the same id.

## 24. The shard-count-change scenario

The operator cannot change the shard count under an existing data directory.
`layout.json` records what the directory was created with and every open is
checked against it, so a changed count is a refusal to start rather than a
re-routing (`crates/brain-server/src/storage_layout.rs:51-61`).

There is therefore no skew to redistribute and **no rebalance path to
redistribute it with** — nothing in the engine moves a space, and no worker,
route or wire verb does either.

## 25. The space's one shard

A space has one shard and no notion of a primary. Its metadata, its vectors,
its typed-graph rows and its lexical postings all live in that shard's
directory, and the shard is recomputed from the space id on every request
rather than stored anywhere.

Namespace-wide RECALL is the one read that touches every shard, and it is
fanned out per-request rather than coordinated by an elected shard: each shard
returns its own raw candidate pool (`ShardRequest::RecallGather`), the
connection layer merges the pools, and one shard then shapes the merged input
(`ShardRequest::RecallShapeMerged`) so membership and abstention are decided
exactly once — `crates/brain-server/src/shard/mod.rs:155-175`.

## 26. The space registry row

Per-space metadata in the `spaces` table (see [10. Metadata + Graph Store](../10_metadata/03_substrate_tables.md)). The
`(namespace_id, space_id)` scope lives in the table **key**, so the row itself
carries only what the space is
(`crates/brain-metadata/src/tables/space.rs:38-60`):

```rust
pub struct SpaceMetadata {
    pub space_string: String,              // the structured string the caller presented
    pub created_at_unix_nanos: u64,
    pub last_active_unix_nanos: u64,
    pub memory_count: u64,                 // denormalized, display-only
    pub session_count: u32,                // denormalized, display-only
    pub metadata: Option<Vec<u8>>,         // opaque caller-supplied blob
}
```

No shard field, no quota fields and no per-space config: the shard is
recomputed, quotas are not enforced anywhere in Brain, and a shard's tunables
are global. The two counts are reconciled by the counter-reconcile maintenance
worker and are not authoritative.

The `space_string` is the one thing only this row holds. The 16-byte
`space_id` is a non-invertible `UUIDv5` of it, so losing the row loses the
original string even though the data stays reachable by id.

## 27. The "wrong shard" case does not arise

A request cannot arrive at the wrong shard. The server computes the route from
the space the authenticated key is bound to, and the one listener fronts every
shard in the process, so there is no second party whose routing could be stale.
No handler consults the `spaces` table to decide whether a space belongs to it,
and nothing raises `WrongShard`.

## 28. The "space doesn't exist" case

ENCODE, RECALL and every other memory read or write on a space never created
with `SPACE_CREATE` is refused with `InvalidArgument` (code 64) and the
message "space not found". No write creates a space.

For RECALL and the other reads on a created space with no rows: an **empty
answer**, not an error. There is no `SpaceNotFound` or `AgentNotFound` wire code; the
`*NotFound` codes name a memory, context, subscription, snapshot, transaction,
entity or statement (`crates/brain-protocol/src/shared/enums.rs:537-584`).

## 29. The "delete space" operation

The wire op `SPACE_DELETE` (0x0072) removes a space and all its data. The
request names no space: it targets the caller's own space, resolved from the API
key or `act_as`, so it is routed like any other data-plane op to the shard that
space's hash names. That shard's handler (`handle_space_delete`) commits a hard
erase through the shard's writer, WAL before ack, and answers
`{space, existed, memories_forgotten}`. The admin plane has no space route.

This is irreversible. `existed` is false when the space had no registry row to remove, and `SPACE_CREATE`
refuses to re-create the deleted name.

## 30. There is no "transfer space" operation

Nothing moves a space between shards: no wire verb, no admin route, no worker.
A space's shard is a function of its id, and its memories' ids encode that
shard, so a transfer would be an id rewrite across the whole typed graph rather
than a file copy — see
[`05_rebalancing_and_replication.md`](05_rebalancing_and_replication.md) §2.
The only way to land a space on a different shard is a new data directory at a
different `shard_count` and a re-ingest.

## 31. Losing the registry row

There is **no reseeding path**. Nothing reconstructs the `spaces` table by
scanning memories, and nothing needs to for the data to stay reachable:
routing is a pure function of the space id, and every row already carries its
`(namespace_id, space_id)` scope in its key.

What a lost row costs is the `space_string` — the structured string the caller
presented. The storage id is a non-invertible `UUIDv5` of it, so the string
cannot be recovered from the data, and `SPACE_LIST` reports an empty string for
a space first seen without one.

What *does* reseed from storage is the memory HNSW, rebuilt from the arena on
restart (`crates/brain-server/tests/shard.rs:289`) — a different mechanism for
a different file.

## 32. Space id uniqueness

A space's storage id is `UUIDv5(namespace, space_string)`, so it is unique by
construction for a given namespace and string, and two callers presenting the
same string inside the same namespace are addressing the same space on purpose.
Their writes mix, which is what "the same space" means.

There is no global registry of space ids to check against and none is needed:
the id is derived, not claimed, and the namespace is taken from the
authenticated key rather than from the request, so a caller cannot derive an id
inside a namespace it does not hold.

## 33. The tenancy model

A tenant is a **namespace** (company); an application within it is an **space**. The data-isolation scope of every record is the pair `(namespace, space)` — namespace the outer wall (companies never see each other), space the inner wall (apps within a company are separate). See [`../03_schema/04_namespaces.md`](../03_schema/04_namespaces.md) for the operational contract and [`../04_wire_protocol/04_handshake.md`](../04_wire_protocol/04_handshake.md) §10 for how the `(namespace, space, permissions)` scope is derived from the authenticated API key.

- Company A is namespace `acme`; its chatbot and research apps are spaces within `acme`.
- Company B is namespace `globex`; it cannot see `acme`'s data under any request or flag.
- The boundary is enforced logically on every read/write (owner `namespace_id` + `space_id` on every row, folded into index key prefixes), not by physical shard separation — a single deployment safely hosts many tenants.

The earlier "tenant = space by convention" framing is superseded: namespace is now the committed tenant boundary. Identity is server-derived from the key, so a client cannot name another tenant's namespace or space; cross-namespace access is rejected at the boundary.

## 34. A space that dominates its shard

A space is never spread, so a space that outgrows its shard is answered by
growing the shard: raise `[shard] arena_capacity_bytes` and give the host the
RAM. §21 is why the alternative is not a knob.

Auto-spreading, and the migration machinery it would need, belong to the
range-based-sharding direction tracked in [`ROADMAP.md`](../../ROADMAP.md).

---

*Continue to [`03_single_node.md`](03_single_node.md) for single-node deployment.*
