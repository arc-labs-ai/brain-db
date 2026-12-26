# 05.04 Transactions

The TXN_BEGIN / TXN_COMMIT / TXN_ABORT primitives bracket multiple operations atomically.

## 1. Why transactions

Without transactions, multi-operation workflows have failure-mode complexity:

```
brain.encode("step 1")        // succeeds
brain.encode("step 2")        // ENCODE 2 fails — step 1 is now dangling
```

With transactions:

```
txn = brain.txn_begin()
brain.encode("step 1", txn=txn)
brain.encode("step 2", txn=txn)
brain.txn_commit(txn)         // both succeed, or neither
```

Atomicity across multiple operations.

## 2. TXN_BEGIN

```
TXN_BEGIN(txn_id, timeout_seconds, act_as?) → TxnBeginResponse
```

**The client supplies the id.** `txn_id` is a 16-byte value the caller chooses;
Brain does not allocate one and does not hand back a handle object. It registers
a buffer under that id and echoes the terms back:

```rust
struct TxnBeginResponse {
    txn_id: [u8; 16],
    timeout_seconds: u32,        // what was accepted, after clamping
    started_at_unix_nanos: u64,
}
```

`timeout_seconds` is clamped into 1..=300, defaulting to 30 when the request
passes 0. There is no `expires_at` on the response — the caller adds the
timeout to `started_at_unix_nanos` — and no `shard_id`, because the transaction
is on whatever shard the caller's space hashes to and it cannot be anywhere
else.

`TXN_BEGIN` carries no `space_id` (the connection's identity supplies it) and no
`request_id` (the id *is* the key). TXN_BEGIN fixes the delegation for the whole
transaction. TXN_COMMIT and TXN_ABORT accept an optional `act_as`. The selector
passes the same ACT_AS, `may_act` and grant checks as TXN_BEGIN, routes the
request to its namespace's shard and resolves the transaction's space.
A selector resolving a different space yields `TxnNotFound`. For an open
transaction, TXN_COMMIT and TXN_ABORT require the full authority fixed by
TXN_BEGIN (identity, namespace, space ID, space name, subject and trust tier)
and the connection that began it. A mismatch in either yields `TxnNotFound`.
Once the transaction is committed, any authorized commit for its `txn_id`
that resolves its space returns the durable receipt.

Without `act_as`, a commit uses the delegation fixed by TXN_BEGIN on the same
connection, or the caller's own key-bound scope if there is no such delegation.
A delegated client retrying a commit on a new connection must restate the
selector to reach the receipt.

The transaction is single-shard. Cross-shard transactions are not supported.

## 3. TXN_COMMIT

```
TXN_COMMIT(txn_id, act_as?) → TxnCommitResponse
```

Brain:

1. Verifies the transaction is still `Active`, and moves it to `Committing` so nothing else can abort, expire or re-commit it.
2. Translates the whole buffer into one multi-phase `Write` and submits it through the ordinary write path: WAL append and fsync, then one redb write transaction that applies every phase and stamps the idempotency row.
3. Releases the transaction as `Committed`.

```rust
struct TxnCommitResponse {
    txn_id: [u8; 16],
    committed_at_unix_nanos: u64,
    operations_applied: u32,
}
```

After COMMIT, all operations are durable. There is no `request_id` on this op —
see §18 for what that means for a retry.

## 4. TXN_ABORT

```
TXN_ABORT(txn_id, act_as?) → TxnAbortResponse
```

Brain:

1. Discards the transaction's buffered operations.
2. Releases the transaction as `Aborted`.

```rust
struct TxnAbortResponse {
    txn_id: [u8; 16],
    operations_discarded: u32,
}
```

Nothing is written. An abort leaves no WAL record and no audit trail of its own:
the buffer never reached the write path, so there is nothing for recovery to
skip and nothing for a subscriber to see. `operations_discarded` is the only
report that the transaction held anything.

## 5. Operation semantics within a transaction

The native API accepts these transaction members:

- **ENCODE (text), LINK, UNLINK, and FORGET** are buffered in the transaction
  and applied atomically at `TXN_COMMIT`.
- **RECALL**, **PLAN** and **REASON** read against a snapshot that includes the
  transaction's pending writes.

Every other operation is refused as a transaction member. An exact space
refuses `ENCODE_VECTOR_DIRECT`, with or without `txn`, with
`ExactSpaceUnsupported` before any transaction or space is read, so it never
joins a transaction. `TXN_BEGIN`, `TXN_COMMIT`, and `TXN_ABORT` control its lifecycle.

For example, RECALL can see a pending ENCODE:

```
txn = brain.txn_begin()
m1 = brain.encode("x", txn=txn)
results = brain.recall("x", txn=txn)         // includes m1
brain.txn_commit(txn)
```

Without `txn`, the recall would only see committed memories.

## 6. The WAL carries no transaction framing

There are **no `TXN_BEGIN` / `TXN_COMMIT` / `TXN_ABORT` WAL records.** A
transaction's operations are buffered in memory and never touch the log until the
commit, and the commit writes them as what they are: one multi-phase write,
indistinguishable in the log from a write that was never bracketed.

That is what makes recovery trivial rather than two-phase:

- An uncommitted transaction has nothing in the WAL, so a crash discards it with no work and no marker to interpret.
- A committed transaction is one durable write, so recovery either replays all of its phases or none — the same all-or-nothing the live path gives.
- There is no unmatched-begin case, because a begin writes nothing to match.

## 7. Isolation

Other clients don't see in-flight transaction writes. They see the database as-of the last committed state.

This is **read committed** isolation. A RECALL carrying the transaction ID can
also see the transaction's own pending writes.

Brain doesn't provide stricter isolation (e.g., serializable). For most agent workloads, read-committed is sufficient.

## 8. Concurrent transactions

Multiple transactions can be open simultaneously on the same shard:

- Each is identified by the `txn_id` its opener chose.
- They're isolated from each other.
- Their commits land one at a time.

Requests on a shard overlap. The shard's receive loop admits each dispatch under a permit and detaches it onto the same executor, so two TXN_COMMITs can be in flight at once. What does not overlap is the commit itself: a COMMIT submits all of its phases as one write, and that write opens a single redb write transaction, applies every phase into it, stamps its idempotency row and commits — with no await anywhere in that region. On the shard's single-threaded executor a second commit therefore cannot enter it until the first has left. Transactions serialize at commit time because there is nowhere for the executor to go, not because anything queues behind a lock.

No conflict detection exists beyond that ordering, and none is needed: two transactions are never inside the write transaction together. The writer model is specified in [14. Concurrency](../14_concurrency/02_writer_model.md).

## 9. Transaction expiration

The duration is per-transaction, set by `TXN_BEGIN(timeout_seconds)` and
clamped into **1 to 300 seconds**, defaulting to **30** when the request passes
0.

- Past the deadline the transaction moves to `Expired` and its buffer is dropped.
- A commit against it then fails with `TransactionTimeout` (0x0062).

This prevents resource leaks from clients that forget to commit or abort. 300 s
is the ceiling: a workflow that needs longer decomposes, because the buffer is
held in memory for the whole window.

## 10. Transaction size limits

Two limits bound a transaction, both answered on the wire as
`TransactionTooLarge` (0x0077):

- **A count: `MAX_TXN_OPS` = 1000** buffered operations (ENCODE + FORGET +
  LINK + UNLINK) per transaction. The op that would breach it is refused as it
  buffers; that refusal touches only the one op, and the transaction stays
  `Active` with the 1000 it already holds. A commit whose buffer or folded members
  exceed the count is refused too (`TransactionTooLarge { ops, cap }`).
- **A byte cap: the WAL payload limit, 16 MiB** (`MAX_PAYLOAD` of one WAL
  record). A commit writes the whole transaction as one WAL record, so a
  commit whose encoded group would exceed 16 MiB is refused before anything
  is appended (`TransactionWalPayloadTooLarge { bytes, limit }`). This is
  checked only at commit: each buffered operation is bounded on its own by the
  wire's 16 MiB frame limit and the 1 MiB `MAX_TEXT_BYTES` on each memory's
  text, so a buffer can grow past what one record holds.

**A size refusal at commit is terminal.** The transaction moves to `Aborted`,
its buffer is dropped, and the refusal is retained for replay for 30 seconds
(§11). Nothing was written. The client splits the work into smaller
transactions under new ids.

Both limits are compile-time constants, not operational knobs: the values are
protocol commitments, and keeping them static avoids config keys nobody tunes.

## 11. Failure modes

### `TxnNotFound` (0x0054)

The server returns `TxnNotFound` for an unknown `txn_id` or when a commit or
abort resolves a different space. For an open transaction, it also returns
`TxnNotFound` if the request's authority (identity, namespace, space ID,
space name, subject or trust tier) differs from the authority fixed by
[`TXN_BEGIN`](#2-txn_begin), or if the request comes from a different
connection. These cases share the same error to conceal whether the
transaction exists in another scope. `TransactionTimeout` reports expiry
for a transaction the caller can address.

A finished transaction (committed, aborted, expired or size-refused) keeps
its final state for 30 seconds, or until it is evicted to admit a new
transaction at capacity. Within that window the rules below apply; after it,
every request on the id answers `TxnNotFound`, except a COMMIT that finds the
durable receipt (§18), and TXN_BEGIN on the id admits a new transaction
unless the space holds a receipt for it.

### `TransactionTimeout` (0x0062)

The transaction was real but is no longer `Active`: it expired, it was
aborted, or it has committed. The buffer is gone. A read or write into it
and a COMMIT of an aborted or expired transaction answer `TransactionTimeout`.
A retried COMMIT of a committed transaction does not: it answers the stored
receipt (§18). A transaction refused for size answers `TransactionTooLarge`,
not this code.

TXN_ABORT replays: a repeated ABORT of an aborted transaction, and an ABORT
of a size-refused one, answer the stored `TxnAbortResponse` with its
`operations_discarded`. ABORT of a committed or expired transaction answers
`TransactionTimeout`. TXN_BEGIN on an id the space holds a durable receipt
for answers `InvalidArgument` ("transaction ID has already committed in this
space"); TXN_BEGIN on the id of any other finished transaction still
retained answers `InvalidArgument` ("transaction already finished").

### `TransactionTooLarge` (0x0077)

A buffered op would take the transaction past 1000 operations, or a commit's
buffer exceeds 1000 operations or its WAL record would exceed 16 MiB (§10).
The commit refusal is terminal: a retried COMMIT, and any read or write into
the transaction, answer the same refusal (`TransactionTooLarge` with its
`ops`/`cap` or `TransactionWalPayloadTooLarge` with its `bytes`/`limit` in the
message) until the 30-second retention ends.

### `TransactionLimitExceeded` (0x0076)

`TXN_BEGIN` was refused because the connection already holds
`ACTIVE_TXN_ROUTE_CAP` = 1024 open transaction routes. A live route is never
evicted — dropping one would misroute the later commit and lose its buffered
writes — so the begin is rejected instead. A resource-exhaustion code about the
connection, not about any one transaction.

### `TransactionConflict` (0x0061)

The code exists, and nothing on the transaction path raises it. Commits
serialize structurally (§8), so two transactions are never inside the write
transaction together and there is no conflict for it to report.

## 12. The "implicit single-op transaction"

Each non-transactional operation is, internally, an implicit transaction:

- TXN_BEGIN.
- The operation.
- TXN_COMMIT.

This is invisible to the client (and isn't logged as a separate WAL record — the operation's WAL record is sufficient). It just means every operation has the same atomicity guarantees as transactional ones.

## 13. There is no nesting, and nothing to reject

A `txn_id` names one flat buffer. `TXN_BEGIN` carries no parent id, so there is
no way to express "begin inside", and the server has no nested-transaction
detection — there is nothing for it to detect. Two begins with different ids are
two independent transactions; two with the same id are one.

For composability, agents bracket a workflow at one level, the outermost, and
pass that one `txn_id` down.

## 14. The "transaction can't span shards" limitation

A transaction is always single-shard (the agent's primary). Its member
operations are routed to that shard, even if their data would naturally live elsewhere.

For workflows that touch multiple shards atomically, Brain doesn't help. Agents that need this:

1. Decompose into single-shard transactions.
2. Use a saga pattern with compensating actions on failure.

Cross-shard transactions are not supported.

## 15. The transaction commit latency

Commit cost:

- Apply all pending operations (varies with size).
- Write a TXN_COMMIT marker to the WAL.
- Fsync.
- Update in-memory state for all operations.

Design targets, not measurements:

- small transaction (5 ops): ~5-10 ms.
- large transaction (500 ops): ~50-100 ms.

The commit dominates the transaction's latency. Individual operations within are
buffered in memory and cost a round trip each, not a write.

## 16. The transaction abort cost

Abort is cheap, because it writes nothing: it drops the in-memory buffer and
marks the transaction `Aborted`. Target ~1 ms — no fsync, no redb transaction.

## 17. The "agent transaction" pattern

A typical agent workflow:

```
def do_thing():
    txn = brain.txn_begin()
    try:
        m1 = brain.encode("...", txn=txn)
        m2 = brain.encode("...", txn=txn)
        brain.link(m1, m2, FOLLOWED_BY, txn=txn)
        brain.txn_commit(txn)
    except Exception:
        brain.txn_abort(txn)
        raise
```

Clients can wrap this in a scope/closure abstraction:

```python
with brain.transaction() as txn:
    m1 = txn.encode("...")
    m2 = txn.encode("...")
    txn.link(m1, m2, FOLLOWED_BY)
    # Auto-commit on session exit; auto-abort on exception
```

## 18. Idempotency within transactions

Each operation within a transaction has its own RequestId, and the commit
stamps their idempotency rows inside the same redb write transaction that
applies their phases — so a crash between "phases applied" and "idempotency
stamped" is impossible.

`TxnCommitRequest` carries `txn_id` and an optional `act_as`. There is no
commit-level RequestId. The first commit moves the transaction from `Active`
to `Committing` and then `Committed`. A retry in the same scope uses the
durable receipt keyed by `txn_id` to replay the committed result without
applying the writes again. After a restart, a commit finds the receipt by
identifying its space through `act_as` or a space-bound key, and TXN_BEGIN
for that id in the space is refused with `InvalidArgument`.

## 19. Visibility timing

After TXN_COMMIT succeeds:

- The committed memories' vectors are in the semantic index before the commit returns, as for any write.
- Whether the next RECALL *returns* one is still a ranking question: each committed memory's lexical entry rides the group commit, so the first recall after a commit carries the same 47-of-57 caveat an unbracketed write does ([`02_write_pipeline.md`](02_write_pipeline.md) §6).
- Cross-shard RECALL is unaffected (the transaction was single-shard).
- SUBSCRIBE clients receive the commit's events, keyed by its write's LSN.
- The derived state is as asynchronous as any write's: a committed memory's entities, auto-edges and HyPE questions settle after the commit, with progress reported by the settlement journal's lifecycle events.

RECALL carrying the `txn_id` scores the transaction's pending buffer directly
against the cue, so pending writes are visible to that RECALL before commit.

## 20. The "best practice" for transactions

Use transactions when:
- Multiple operations must succeed or fail together.
- The outcome of one operation affects the next (read-your-writes within transaction).
- Audit/log shows a coherent group.

Don't use transactions when:
- Individual operations are independent.
- The cost of holding a transaction is meaningful.
- The workflow can tolerate partial completion.

For most agent operations (a single ENCODE, a single RECALL), transactions add no value. Use them deliberately.

---

*Continue to [`05_subscribe.md`](05_subscribe.md) for SUBSCRIBE.*
