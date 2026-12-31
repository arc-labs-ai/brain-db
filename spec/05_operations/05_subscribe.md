# 05.05 SUBSCRIBE

SUBSCRIBE streams the write lifecycle and live change events for one
(namespace, space). Every authorized reader of that space can observe the
lifecycle of writes accepted from any writer.

## 1. Authorization and filters

The authenticated key or an authorized `act_as` selector establishes the
effective namespace and space. The effective caller needs RECALL on that
exact space. Brain opens the stream against the current generation of an
existing space. `filter.spaces` must be nonempty, with every entry equal
to the effective space ID.

Session, kind, similarity and memory-ID filters apply to ordinary live change
events. The supplied predicates are combined with AND. Graph events stamped
with session zero are exempt from the ordinary session filter. A similarity
filter requires a finite threshold in [-1, 1] and a live reference memory with
a vector in the effective space. Ordinary events without vectors do not
match a similarity filter. Each filter list is limited to 1,024 entries.
Empty session, kind and memory-ID lists impose no filter. The space list
must still satisfy the authorization requirement above.

The journal combines the same predicates with AND and uses the attributes of
the memory each entry names, including for forgotten, superseded and restored
entries. A missing memory ID or an unknown attribute fails the predicate that
requires it. Similarity uses the memory's vector when the journal page is read.
Skipped entries advance the cursor. Lag notices cover the authorized space
regardless of the filters. A superseded notice without a replacement ID is
skipped and the cursor advances. See the
[request layout](../04_wire_protocol/05_frame_layouts.md#7-subscribe_req-0x30).

## 2. Starting, resuming and closing

A cursor contains a 16-byte space generation and a uint64 journal position.
Positions increase consecutively within that generation. A supplied
`from_cursor` starts strictly after its position and takes precedence over
`include_history`. With no cursor, `include_history: true` starts after
position zero and can encounter a retention gap. With neither, the stream
starts after the tail captured at admission. Ordinary change events are live
only and carry no journal cursor.

A stream reads at most `min(max_inflight, 32)` journal entries per page,
with `max_inflight` a positive uint32. The space journal retains at most
1,024 entries. If the next position has been evicted, the server emits a
`lagged` record with inclusive uint64 bounds `first_missed` and
`last_missed`. Its cursor is at `last_missed` and delivery resumes at
`last_missed + 1`. A slow reader holds at most one journal page while waiting
for output. An independent reader advances with its own cursor. The lag range
covers journal positions. The live feed retains 1,024 events per shard for each subscriber. A
subscriber that falls further behind receives one `live_lagged` notice
whose `missed` field counts the lost live events. Its `cursor` is the
journal position already reached. Live delivery continues with the oldest
retained event. The live feed has no cursor replay. Refetch the affected
state after the notice.

The successful opening on the request stream carries only a response envelope
with its receipt. Subsequent `SUBSCRIBE_EVENT` frames carry bare CBOR event
maps. For an orderly unsubscribe, send `UNSUBSCRIBE` on a separate stream on
the same connection and name the original stream ID. Its receipt precedes the
response body. The returned `final_cursor` records the last position queued
for delivery or consumed without emitting a frame. It is null if no journal
entry was queued or consumed. The original stream ends with an empty EOS frame. Unsubscribe, cancellation and disconnect release
the subscription. To resume after disconnect, use the last cursor the client
processed. See the
[opening and lag frame examples](../04_wire_protocol/05_frame_layouts.md#43-subscribe_event-0xb0).

## 3. Lifecycle events

The event map carries a `journal` sidecar with a text `type` tag and a
`data` map.

| `event_type` | `journal.type` | `journal.data` |
|---|---|---|
| 34 | `lifecycle` | `cursor`, optional `memory_id`, `write_lsn` (uint64), `member` (uint32), `attempt` (uint64), `state` |
| 35 | `lagged` | `cursor`, `first_missed`, `last_missed` |
| 35 | `live_lagged` | `cursor`, `missed` |
| 36 | `superseded` | `cursor`, `memory_id`, `superseded_by` |
| 37 | `restored` | `cursor`, `memory_id` |

The event envelope and lifecycle data omit `memory_id` when the memory
is unknown. Lag notices also omit the envelope memory ID. Refetch the
affected state after a lag notice. The accepted WAL LSN and zero-based
member ordinal identify the write. Multiple writes in one WAL record share
an LSN. The cursor orders the journal independently of the write LSN.
The initial attempt is zero.

See the [journal delivery filter](../../crates/brain-server/src/network/subscribe.rs#L594),
[notice projection](../../crates/brain-server/src/network/subscribe.rs#L721),
[lifecycle fixture](../../crates/brain-protocol/tests/conformance/corpus/resp_memory_lifecycle_event.json),
and [native resume and lag cases](../../crates/brain-server/tests/memories_events.rs#L192).

The state map has a text `state` tag and the fields below. An obligation is
a map with `stage` (uint8), `item` (16-byte CBOR byte string), and
`token` (uint64).

| State tag | Additional fields | Transition |
|---|---|---|
| `accepted` | — | Brain accepted the write |
| `repair_started` | — | A new attempt began for the same write |
| `queued` | `obligation` | Required work is pending |
| `started` | `obligation` | Work was claimed |
| `retrying` | `obligation` | Work returned to the queue |
| `completed` | `obligation`, `count` (uint64), `extracted` (ExtractionYield, extraction only) | Work reached its completion boundary |
| `skipped` | `obligation` | Work reached a terminal state without running. The frame has no count field |
| `replaced` | `obligation`, `replacement` | Pending work transferred to a successor obligation |
| `failed` | `stage`, `cause` (both uint8) | A stage failed; the write will not settle in this attempt. Independent stages may still drain |
| `settled` | — | The attempt ended with all required work complete |
| `halted` | `stage`, `cause` (both uint8) | The attempt ended with nothing outstanding and a stage failure recorded; names the failure the write reports |
| `history_changed` | `ordinal` | The durable memory history changed |

An extraction completion carries `extracted`, a map of what the verdict
derived: `entities`, `statements`, `relations` and `dropped` (uint32 each),
and `usage` when the attempt's compose call reported model tokens:
`prompt_tokens` (cached tokens included), `cached_tokens`,
`completion_tokens` and `reasoning_tokens` (uint64 each). `usage` is absent
when no model call was made, when the provider reported none, and when the
derivation was applied from the WAL rather than by the attempt that ran it.
`relations` counts distinct stored relations: two edges of one memory that
fold into one stored relation count once. Every other completion omits
`extracted`; its `count` is the obligation's own result count. For an edge
obligation, `count` is the number of edges the link commit record settles
for the source. Apply can write fewer edges if an endpoint went stale or a
degree cap applies.

Stage codes are 0 extraction, 1 entity resolution, 2 statement indexing,
3 lexical publication, 4 statement vectors, 5 auto edges and 6 temporal
edges and 7 embedding. Failure cause codes are 0 permanent provider failure, 1 retry
exhausted, 2 publication failed and 3 invalid data.

Events are emitted in committed journal order. Independent stages can
interleave. A stage with no scheduled work creates no obligation. Completed
work that produced zero results reports a zero count. Lexical publication
completes at search visibility. Statement-vector work remains in flight until
the committed vector is available to retrieval or the work is durably
withdrawn.

## 4. Settlement and repair

The lifecycle journal and SPACE_STATUS reflect the same committed
transitions. A stage handoff installs successor obligations as it completes
the predecessor. Each attempt that ends has one terminal outcome, `settled`
or `halted`, journaled in the transaction that leaves nothing outstanding.
`failed` is recorded when a stage fails; `halted` follows once the write's
independent stages have drained, or in the same transaction when nothing else
is outstanding. When two stages fail in one attempt, `halted` names the later
failure, the one SPACE_STATUS and MEMORY_GET report. Repair starts a new
attempt for the original write identity (`repair_started`); that attempt ends
in `settled` or `halted` again. An attempt repaired before its drain ends has
no terminal outcome of its own.
The original failure remains outstanding until repair succeeds. A subsequent
failure for that write updates the recorded failure without increasing the
failed-write count.

The snapshot's pending stage counts include queued and running obligations.
Statement vectors expose queued and running counts separately.
`accepted_write_lsn` is the greatest accepted root-write LSN in this
generation, or zero in an empty space. `settled_through_lsn` equals that
watermark when no write is outstanding. Otherwise it is capped at one less
than the earliest write with outstanding (queued or running) work. A write
whose processing ended in a terminal failure is settled with that failure: it
never holds the watermark below later processed writes, it stays reported in
`failed_writes`, `first_failure` and `latest_failure`, and it is not retried
again unless an operator repairs it. A transient failure returns its work to
the queue and holds the watermark until a retry succeeds or the failure turns
terminal. Whole-space `settled` is true when no work is outstanding,
whatever `failed_writes`, `open_references`, `ambiguous_references`,
`unkeyed_references` or `refused_facts` report.

To wait for a particular write on SUBSCRIBE, scope the stream to its memory
ID and match `write_lsn` to the write's LSN. Stop on `settled` or `halted`.
When polling SPACE_STATUS, compare the write's LSN to
`settled_through_lsn`, then read its outcome in MEMORY_GET or the lifecycle
journal to tell success from failure.
A later write can keep whole-space `settled` false after the earlier
watermark has settled.

`first_failure` identifies the earliest unresolved failed write by
(`write_lsn`, `member`). `latest_failure` identifies the most recently
recorded unresolved failure. Both are null when no failed write remains.

## 5. Refusals

| Condition | Outcome |
|---|---|
| The authorized space has never been created | `InvalidArgument` (0x0040, decimal 64), with a message beginning `space not found` |
| No effective space is selected | `SpaceRequired` (0x004D) |
| The effective principal lacks RECALL or the space filter falls outside the permitted scope | `PermissionDenied` (0x0030) |
| The delegation is invalid | `ActAsDenied` |
| The cursor belongs to another generation or its position is ahead of the current tail | `InvalidArgument` (0x0040, decimal 64) before a successful opening |
| The cursor encoding is malformed | `MalformedPayload` |
| A limit is zero, a filter list is oversized, or a similarity selector is invalid | `InvalidArgument` (0x0040, decimal 64) |
| A live authorization check finds the subscribing key revoked or missing | Terminal `ERROR` with `Unauthenticated` |
| The API-key store is unavailable during a live authorization check | Terminal `ERROR` with `AuthBackendUnavailable` |
| The connection has reached its stream limit | `StreamLimitExceeded` (0x0074) |
| The cursor is valid and its next position is older than retained history | `lagged` with the missing inclusive range, followed by resumed delivery |
| The subscriber falls more than 1,024 live events behind its shard's live feed | One `live_lagged` notice with `missed`, followed by resumed live delivery from the oldest retained event |
