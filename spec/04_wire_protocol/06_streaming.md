# 04.06 Streaming Model

The protocol uses streams to multiplex many concurrent operations over a single TCP connection. This file specifies how streams are identified, ordered, cancelled, and ended.

## 1. What a stream is

A **stream** is a sequence of frames sharing a common `stream_id`, all part of the same logical operation. From the client's perspective, a stream is the unit of asking for and receiving an operation's frames.

Examples:

- An `ENCODE` stream: client sends one `ENCODE_REQ` frame with EOS, server sends one `ENCODE_RESP` frame with EOS. Two frames total.
- A `RECALL` stream: client sends one `RECALL_REQ` with EOS. The server sends one `RECALL_RESP` with EOS carrying the complete response body, including any requested trace.
- A `PLAN` or `REASON` stream: client sends one request, server sends N response frames over time, only the last carrying EOS. These are the only two multi-frame response ops.
- A `SUBSCRIBE` stream: client sends one `SUBSCRIBE_REQ`, server sends `SUBSCRIBE_EVENT` frames as events occur, until unsubscribe.

Streams are independent of each other. Multiple streams may be active concurrently on a connection.

## 2. Stream IDs

The `stream_id` is a 32-bit unsigned integer in the frame header.

### 2.1 Allocation

- **Client-initiated streams** use **odd** stream IDs: 1, 3, 5, ...
- **Server-initiated streams** are reserved for **even** IDs: 2, 4, 6, ... There are none, and the server **rejects** an op frame carrying an even or zero `stream_id` with `BadFrame` rather than tolerating it.
- **Stream ID 0** is reserved for connection-level frames (HELLO, WELCOME, AUTH, AUTH_OK, PING, PONG, SERVER_PING, CLIENT_PONG, BYE, errors not associated with a stream). A connection-level opcode on a non-zero `stream_id` is also `BadFrame`. The `ERROR` opcode is exempt from both rules: the server may emit it on stream 0 or on the offending op's stream.

The client manages its own pool of stream IDs. Recommended approach: allocate sequentially, starting at 1, incrementing by 2 per stream. Wrap-around is acceptable but rare.

### 2.2 Reuse

A stream ID can be reused after the stream ends (EOS or cancellation). Reuse is the client's choice; the server tracks which stream IDs are active.

For high-throughput clients, recycling stream IDs is necessary; otherwise the 32-bit space could be exhausted in extreme cases (4 billion streams). For typical workloads, no reuse is needed.

### 2.3 Limits

The server limits concurrent active streams per connection to 1024. The number is fixed in the build, not operator-tunable; `WELCOME.server_features.max_concurrent_streams` **advertises** it so a client's budget matches what the server enforces.

The cap is enforced as two independent budgets, each capped at that same number: in-flight op dispatches and pending or active subscriptions. Over either budget the server answers `StreamLimitExceeded`. The subscription budget applies per connection.

## 3. End-of-stream (EOS)

A frame with the `EOS` flag set is the last frame on its stream. After EOS:

- No more frames will be sent on that stream by the side that sent EOS.
- The receiver may proceed with assumptions about completeness.

### 3.1 Single-frame streams

For request/response operations like `ENCODE` and `FORGET`:

- The request frame has EOS (it's the only request frame).
- The response frame has EOS (it's the only response frame).

`RECALL` resolves the answer before emitting its single response. The list
ops (`MEMORY_LIST`, `ENTITY_LIST`, `STATEMENT_LIST`, `RELATION_LIST_*`,
`GRAPH_FETCH`, `EXTRACTOR_LIST`) answer with one page and a keyset cursor.
The next page is a fresh request on a fresh stream.

#### RECALL and trace timestamps

Traced and ordinary `RECALL` use the same memory-hit and exchange-member
fields. The optional `trace` is part of the EOS-bearing response body.

| Field | Meaning and presence |
|---|---|
| `created_at` | Optional source creation time on each hit or exchange member. The structured value preserves its supplied precision and zone information. Omit the field when source time is absent. |
| `ingested_at` | Required Brain-assigned ingest time in Unix nanoseconds on each hit or exchange member. It is an audit clock. |
| `promoted_assertion` | Present when an assertion promoted that row. It carries `assertion_id` and the assertion's `time`. Omit the object on a row without an assertion promotion, including context-only exchange members. |

`promoted_assertion.time` describes when the proposition happened or held. It
carries its bound statuses, precision, approximation, and any source span or
anchor. A promoting assertion without a time has `time: null`. Quoted `text`
is present only when the read permits the source citation. Source chronology
uses `created_at`. Constraints on the promoted proposition itself use
`promoted_assertion.time`. Trace projections that include occurrence promotion
use the same assertion ID and time shape.
Bounded trace sections and memory rows are fields of their operation's response.
See [frame layouts](05_frame_layouts.md) for their encoding.

### 3.2 Streaming responses

For `PLAN` and `REASON` — the only two ops with multi-frame responses:

- The request frame has EOS (single request frame).
- The server may send multiple response frames; only the last one has EOS.

### 3.3 Subscriptions

For `SUBSCRIBE`:

- The request frame has EOS.
- Server-pushed events do not have EOS — the subscription is open-ended.
- The final EOS comes when the client sends `UNSUBSCRIBE_REQ` (on a different stream) and the server emits a final EOS-bearing frame on the original subscription stream.

#### Journal events and resume

`SUBSCRIBE` requires `RECALL` and its space filter must name the caller’s
effective space. Journal notices use
`SUBSCRIBE_EVENT` with a `journal` map containing a snake_case `type` tag and
a `data` map.

| Native `event_type` | Journal `type` | Fields in `data` |
|---|---|---|
| `Lifecycle` (34) | `lifecycle` | `cursor`, optional `memory_id`, `write_lsn`, `member`, `attempt`, and tagged `state` |
| `Lagged` (35) | `lagged` | `cursor`, `first_missed`, `last_missed` |
| `Lagged` (35) | `live_lagged` | `cursor`, `missed` |
| `Superseded` (36) | `superseded` | `cursor`, predecessor `memory_id`, and replacement `superseded_by` |
| `Forgotten` (1) | `forgotten` | `cursor`, forgotten `memory_id`, and `mode` (`0` soft, `1` hard) |
| `Restored` (37) | `restored` | `cursor` and restored `memory_id` |

The outer `SubscriptionEvent.memory_id` is optional, as is the inner
`LifecycleEvent.memory_id`. CBOR omits each key when absent. The
`lagged` and `live_lagged` notices omit `memory_id`. A `lifecycle` notice carries it in both maps when
the journal entry resolves to a memory. `superseded`, `forgotten` and
`restored` always carry it in both maps. Each committed FORGET that changes a
memory's state (active to soft or hard, soft to hard) appends one `forgotten`
notice; a repeated FORGET and WAL replay append none.

- A cursor is `{generation, position}`, with a 16-byte generation and an
  unsigned 64-bit journal position. `from_cursor` resumes strictly after
  that position. The cursor must match the current exact-space generation
  and be at or below the opening journal tail. With no explicit cursor,
  `include_history: true` starts at position 0 and `false` starts at the
  opening tail.
- The journal retains 1,024 events per space. When the start position falls
  behind retention, a `lagged` notice gives the inclusive missed range and
  a cursor at `last_missed`. Refetch the affected space data after a gap.
  An oversized journal event is skipped with a WARN and advances the cursor.
- The unsubscribe response can include `final_cursor`, the last position
  reached by the subscription. This can include filtered or skipped journal
  entries.
- Live business events, including `encoded` and `forgotten`, have their own
  feed and carry no journal resume cursor. The native `from_cursor` applies
  to journal delivery. The live feed retains 1,024 events per shard for each
  subscriber. A subscriber that falls further behind receives one
  `live_lagged` notice whose `missed` field counts the lost live events. Its
  `cursor` is the journal position already reached. Live delivery continues
  with the oldest retained event. The live feed has no cursor replay. Refetch
  the affected state after the notice.
- Every ENCODE that inserts a memory publishes one `encoded` event at the
  LSN it committed at; a repeated ENCODE publishes none.
- An applied derivation publishes one typed-graph event per object it
  committed, in commit order. Each carries the source memory's `memory_id`,
  LSN 0 and the derivation's commit time:
  - `EntityCreated` for an entity it created. An entity already on record is
    only mentioned and publishes nothing.
  - `StatementCreated` for a statement that became its own row, or
    `StatementSuperseded` once per claim it displaced.
  - `StatementTombstoned`, reason `re-derived`, for a claim a re-derivation
    retired.
  - `RelationCreated` for a relation that became its own row, or
    `RelationSuperseded` when it replaced one.
  A statement or relation folded into one already on record publishes
  nothing.

### 3.4 EOS as a contract

EOS commits the sender to "no more frames on this stream". A stream may stay open with no frames in flight (e.g., a SUBSCRIBE waiting for events) — that's distinct from EOS, which terminates the stream.

## 4. Frame ordering

The first response on an operation stream starts with its
[response envelope](02_wire_format.md#9-operation-metadata). This carries
the receipt for opening a subscription before any change events. Later
frames on that stream carry only their bodies.

### 4.1 Within a stream

Frames within a stream are ordered: the receiver observes them in the order the sender sent them. TCP guarantees this within a connection.

`RECALL` answers in one frame, so ordering within it is a property of the body rather than of the stream: `memories` is similarity-ordered, or rerank-ordered when the rerank stage actually scored the hits.

For `PLAN`, frame order is plan order — first step, second step, etc. (Where partial plans are emitted, this is the order they were discovered, not necessarily the order they'd be executed.)

### 4.2 Across streams

Frames across different streams may be interleaved on the wire. The server may emit frame N of stream A, then frame M of stream B, then frame N+1 of stream A.

This is intentional. Forcing a strict serial order across streams would defeat multiplexing.

### 4.3 Implication for clients

Clients must demultiplex by stream_id. A typical client pattern: each stream is a future / async iterator that consumes frames matching its stream_id.

## 5. Stream cancellation

A client can cancel an in-flight stream by sending a `CANCEL_STREAM` frame.

### 5.1 The cancel frame

```rust
CANCEL_STREAM(stream_id=N)  // cancellation
   payload: { target_stream_id: M, reason: ... }
```

The cancel itself is a stream (with its own stream_id N), targeting another stream (M).

### 5.2 Server response

After receiving `CANCEL_STREAM`:

1. Server stops emitting frames on `target_stream_id = M`.
2. Server emits `CANCEL_STREAM_ACK(stream_id=N, EOS)`.
3. Server emits a final frame on `target_stream_id = M` with EOS, even if no useful payload remains.

The cancellation may not be instant; in-flight frames already in the network may still arrive at the client. The client treats them as no-ops past the cancel.

### 5.3 Cancellation is best-effort

For an `ENCODE` stream, cancelling after the WAL fsync but before the response is meaningless — the operation has committed. Cancellation in this state is acknowledged but doesn't undo the encode.

For a `RECALL` mid-execution, cancellation aborts the search. Because `RECALL` emits nothing until it has an answer, the client gets no results — only the terminal frame.

For long-running operations (`PLAN`, `REASON`), cancellation is the recommended way to stop them early. The long-running *admin* operation is backfill, which is not a wire op at all: it is cancelled with `DELETE /v1/backfill/{id}`.

### 5.4 Implicit cancellation

When the client closes its side of the connection without sending `BYE`, all its open streams are implicitly cancelled. The server cleans up internal state and frees the stream IDs.

`BYE` is the graceful equivalent: the server processes in-flight frames, then closes.

## 6. Backpressure within a stream

The protocol uses TCP-level flow control for backpressure. There's no application-level "slow down" signal.

For operation responses, this means:

- One writer task per connection writes every stream's frames, in queue order, from a bounded outgoing queue (256 frames).
- If the client reads slowly, the writer's socket writes wait; once the queue is full, the operation tasks producing frames wait to enqueue. Each operation still runs in its own task, but its frames reach the socket behind the frames already queued, whatever their stream.
- The native write deadline (`ConnectionLimits::write_timeout`, 30 s) bounds the wait: each socket write or flush that accepts no byte within 30 s ends the connection. Any accepted byte restarts the window, so a slow reader that keeps draining is never cut off, the same rule as nginx's `send_timeout`. On expiry the writer ends and wakes the reader, the connection records one close reason (`timeout`), and the connection's open transactions are swept (aborted) as on any disconnect.

For `SUBSCRIBE`, `max_inflight` is a positive request bound on the journal
read page size. The server also clamps each page to its internal page limit.

## 7. Stream lifecycle

```
[client allocates stream_id N]
     │
     ▼
[client sends opening frame on stream_id N, with stream-opening opcode]
     │
     ├───► [server processes; may emit frames on stream_id N]
     │
     ▼
   ┌─[stream-end conditions:]
   │
   ├──► [client sends EOS frame] → server ack with EOS → stream closed
   ├──► [server emits EOS frame] → stream closed
   ├──► [client cancels via CANCEL_STREAM] → server EOS → stream closed
   └──► [client closes connection] → all streams implicitly cancelled
```

A stream is closed when EOS has been observed. After closure, the stream_id may be reused.

## 8. Stream timeouts

**There is no per-stream timeout.** Four bounds exist and none of them is one:

- **Per-operation budget** — for operations that carry one (`PLAN`, `REASON`, the query-introspection ops), the request's own budget governs, and exhausting it is an answer rather than a timeout on the stream.
- **Mid-frame read timeout (30 s)** — once the first byte of a frame has arrived, the rest of that frame must follow within 30 s or the whole **connection** closes. It bounds a stalled sender, not a slow operation.
- **Write deadline (`write_timeout`, 30 s, the same window as the mid-frame read timeout)** — a socket write or flush that accepts no byte for that window, because the peer stopped reading, closes the whole **connection**, counted once as a `timeout` close, and sweeps its open transactions (§6). Any accepted byte restarts it. A stalled receiver is held to the window a stalled sender gets.
- **Connection idle timeout (300 s)** — with no frames in either direction, the server sends `SERVER_PING` and closes the **connection** if no `CLIENT_PONG` arrives within 30 s.

A stream that makes no progress is therefore held open until its operation finishes, the client cancels it, or the connection closes. A client that wants a deadline imposes its own and cancels the stream when it expires.

## 9. Stream observability

Each stream is observable in the server's telemetry:

- A trace span is opened on stream open, closed on EOS.
- Metrics: per-opcode latency, stream duration, payload sizes, error rates.
- Logs: stream open/close events at info level.

The stream's `stream_id` is part of trace/log session, allowing correlation between client and server logs.

## 10. Why stream-based multiplexing

Alternatives:

- **One connection per operation.** High overhead per request; defeats the connection-pool model.
- **Pipelined requests on one connection.** Each request blocks the next; head-of-line problem.
- **Multiplex without IDs (server-side queuing).** Confused at high concurrency; harder to debug.

Stream IDs are the right primitive for "many independent operations on one transport". gRPC, HTTP/2, and many other protocols use the same idea, with minor variation.

## 11. Frame interleaving examples

### 11.1 Two RECALL streams

```
C → S: RECALL_REQ(stream_id=1, EOS)
C → S: RECALL_REQ(stream_id=3, EOS)

S → C: RECALL_RESP(stream_id=3, EOS)  [complete response for stream 3]
S → C: RECALL_RESP(stream_id=1, EOS)  [complete response for stream 1]
```

The two recalls can complete in either order. Each stream receives one result set.

### 11.2 ENCODE while RECALL is running

```
C → S: RECALL_REQ(stream_id=1, EOS)

[server starts processing recall...]

C → S: ENCODE_REQ(stream_id=3, EOS)    [client starts an encode while recall is in flight]

S → C: ENCODE_RESP(stream_id=3, EOS)   [encode completes faster]
S → C: RECALL_RESP(stream_id=1, EOS)   [recall completes]
```

The encode runs concurrently with the recall; both complete on their own schedules.

### 11.3 Cancellation

```
C → S: RECALL_REQ(stream_id=1, EOS)

C → S: CANCEL_STREAM(stream_id=3, EOS) targeting stream 1

S → C: CANCEL_STREAM_ACK(stream_id=3, EOS)
S → C: frame(stream_id=1, EOS)         [terminal frame without recall results]
```

After the ack, stream 1 is closed. Stream 3 (the cancel) is also closed.

## 12. Edge cases

### 12.1 Cancel for a stream that doesn't exist

The server responds with `CANCEL_STREAM_ACK` indicating the stream wasn't active (no error — cancel is best-effort and idempotent).

### 12.2 EOS on a stream the server didn't initiate

There are no server-initiated streams, so this case cannot arise. A client frame on an even `stream_id` is rejected as `BadFrame` (§2.1) whatever its flags, so EOS on one is never interpreted as a cancel.

### 12.3 Reusing a stream_id while still active

`StreamIdInUse` is raised by `SUBSCRIBE`, the one op that keeps a named stream open across many frames: a `SUBSCRIBE_REQ` on a `stream_id` that already carries a live subscription is refused with that code and the new frame is ignored. A request/response op holds no stream between frames, so a repeated `stream_id` there is simply the next operation.

### 12.4 Server emits a frame on stream_id 0 with non-connection opcode

Protocol error. The client closes the connection.

---

*Continue to [`07_error_handling.md`](07_error_handling.md) for error handling.*
