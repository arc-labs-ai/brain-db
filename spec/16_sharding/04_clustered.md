# 16.04 Clustered Deployment — NOT SHIPPED

> ## ⛔ This chapter describes a subsystem that does not exist.
>
> **Brain does not cluster.** There is no cluster mode, no node, no membership
> table, no gossip, no consensus and no cross-node dispatch — in the engine or
> behind a flag. Grepping `crates/` for `rebalance`, `replicat`, `failover`,
> `follower` or `consistent_hash` finds nothing outside two unrelated code
> comments. The customer-facing scaling page states it plainly: *no clustering,
> no followers, no failover.*
>
> Everything below is a **design sketch** — the shape of a problem, written
> down so it is on record. **No sentence in it is a guarantee, an interface, or
> behaviour a reader can build against.** Where it reads as present tense, read
> it as "would", and do not quote it.
>
> What does exist is in [`00_purpose.md`](00_purpose.md),
> [`01_shard_model.md`](01_shard_model.md), [`02_routing.md`](02_routing.md)
> and [`03_single_node.md`](03_single_node.md): one process, N shards, a space
> on exactly one of them, and a `shard_count` fixed for the life of the data
> directory.

## 1. The motivation (hypothetical)

Clustering addresses:

- **Horizontal scale** — workloads that exceed a single machine's capacity.
- **High availability** — surviving machine failures.
- **Geographic distribution** — placing shards near their users.

None of these is addressed today. A workload beyond one machine is answered by
a bigger machine, or by several independent deployments partitioned above
Brain.

## 2. The sketched model

```
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ Node A       │  │ Node B       │  │ Node C       │
│  Shards 0-3  │  │  Shards 4-7  │  │  Shards 8-11 │
└──────┬───────┘  └──────┬───────┘  └──────┬───────┘
       │                 │                 │
       └─────────────────┴─────────────────┘
                         │
                  Cluster Membership
                  + Routing Table
```

A sketch only: there is no node concept in the engine, and nothing coordinates
one process with another.

## 3. The shard placement — sketch

A shard's home node **would be** recorded in some membership state. Nothing of
the kind exists:

```
shard_assignments:
  shard_logical_id_0 → node_a
  shard_logical_id_1 → node_a
  ...
  shard_logical_id_8 → node_c
```

Updates would happen during membership changes. Today a shard's only identity
is its integer id — which is its directory name — and its `shard_uuid`.

## 4. The routing in clustered mode — sketch

A request arriving at any node **would**:

```
1. Determine the shard (via routing rules).
2. Look up the shard's home node.
3. If local: process directly.
4. If remote: forward to the home node.
```

Each node would hold a local copy of a membership table, propagated somehow.
Brain's `RoutingTable` holds a shard count and an empty override map, and
resolves a shard index — never an address.

## 5. The cluster membership — sketch

**No consensus protocol is implemented.** There is no Raft, no Paxos, no
control plane and no node registry anywhere in `crates/`. A sketch would want:

- A small set of "control plane" nodes forming a consensus group.
- Storing membership and shard assignments.
- Read by data-plane nodes.

## 6. The cross-node call — sketch

Cross-node calls **would** reuse Brain's wire protocol over the network. No
such call site exists:

```rust
async fn forward_to(node: NodeId, frame: WireFrame) -> Result<WireFrame> {
    let conn = self.connection_pool.get(node).await?;
    conn.send_frame(frame).await?;
    conn.recv_frame().await
}
```

Connection pooling, retries and timeouts would belong to this layer.

## 7. Latency considerations — sketch

Cross-node latency of ~0.1-1 ms intra-datacenter and ~1-50 ms cross-region is
industry background, not a Brain measurement — nothing here has been run.

A space-scoped operation touches one shard, so it would take at most one hop.

## 8. The data plane vs control plane — sketch

```
Data plane:
  - Shard processes
  - Connection layer
  - Cross-node call dispatch

Control plane:
  - Cluster membership
  - Shard placement decisions
  - Health monitoring
  - Rebalancing triggers
```

Brain has one plane. The `/v1/*` admin listener is an operator surface on the
same process, not a control plane that other nodes read.

## 9. Failure handling — sketch

Node failure handling does not exist. Today a **thread** failure is what is
real: a shard whose executor dies takes `/readyz` to `503` while the other
shards keep serving, and the orchestrator drains the node.

## 10. Replication — sketch

For HA, each shard **could** be replicated to multiple nodes. Nothing
replicates anything:

```
shard_logical_id_0:
  primary: node_a
  replicas: [node_b, node_c]
```

Writes would go to a primary and be replicated. There is no primary concept in
Brain: a space has one shard and no notion of a primary at all.

Which replication protocol — synchronous, asynchronous, quorum — is an open
design question nobody has answered.

## 11. The "thin cluster" path — sketch

A minimal first clustered release might:

- Add cross-node dispatch (no replication).
- Add basic membership (manually configured, no auto-discovery).
- Otherwise keep v1's mechanics.

That would give horizontal scale without HA. Today HA comes entirely from
external means — whole-volume replication and a standby pointed at it.

## 12. The "full cluster" path — sketch

A more ambitious clustered release:

- Replication with configurable consistency (sync, async, quorum).
- Auto-failover.
- Auto-rebalancing.
- Cluster expansion without downtime.

Significantly more engineering, and nothing is staged for it.

## 13. The wire protocol's role — sketch

Brain's wire protocol (defined in [04. Wire Protocol](../04_wire_protocol/00_purpose.md)) serves
client-to-server traffic and nothing else. **There is no node-to-node
traffic**, no replication opcode, and no frame a server sends to another
server. A clustered design would reuse the framing; it has not.

## 14. Clients in clustered mode — sketch

A clustered client **would** hold bootstrap nodes and reroute on failure.
Today clients do not route at all: one connection to one listener, and the
server resolves the shard from the key's bound space. No SDK has a node list,
a membership view or a `WrongShard` retry.

## 15. The "degenerate cluster" framing is not how the code is built

It would be convenient to say a single-node deployment is a cluster of one, and
it is not true of this engine. There is no node abstraction to be a degenerate
case of, no cross-node dispatch to be a local no-op, and no shared protocol
layer waiting for a network under it. Shard-to-shard work is a `flume` channel
send of an owned `ShardRequest`, which has no network form.

## 16. The open questions — sketch

Aspects deferred to a future major version:

- Consistency model across nodes (strong? eventual?).
- Cross-shard transactions (likely "no", same as v1).
- Schema migration coordination across nodes.
- Backup/restore semantics across cluster.
- Multi-DC operation.

Each would require careful design. None has had any.

## 17. The real limitation, today

If a workload exceeds a single machine, the options are:

- Run multiple independent Brain deployments with the partitioning done at the application layer.
- Use a bigger machine.
- Use a different system.

**Waiting for a clustered release is not an option to plan around.** Brain is
not a distributed database and is not being built into one.

---

*Continue to [`05_rebalancing_and_replication.md`](05_rebalancing_and_replication.md) for rebalancing.*
