# 04.02 Wire Format

The wire format covers two layers: the 32-byte frame header that prefixes every frame, and the payload encoding (CBOR for structured data, little-endian f32 for raw vector bytes).

> The opcode is a big-endian `u16` (bytes 5–6) and `flags` is a single byte (byte 7). The namespace byte (high byte of opcode) is `0x00` for substrate ops, `0x01` for typed-graph ops — see [`03_opcodes.md`](03_opcodes.md).

## Frame Header

### 1. The 32-byte header

```
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|              magic = "BRN0" (4 bytes)                         |
+---------------+-------------------------------+---------------+
|   version (8) |          opcode (16)          |   flags (8)   |
+---------------+-------------------------------+---------------+
|                  header_crc32c (32)                           |
+---------------------------------------------------------------+
|                     stream_id (32)                            |
+---------------------------------------------------------------+
|   payload_len (24, big-endian)                |   reserved(8) |
+-----------------------------------------------+---------------+
|                  payload_crc32c (32)                          |
+---------------------------------------------------------------+
|                       reserved (32)                           |
+---------------------------------------------------------------+
|                       reserved (32)                           |
+---------------------------------------------------------------+
```

Total: 32 bytes.

Field-by-field:

| Bytes | Field | Type | Purpose |
|---|---|---|---|
| 0–3 | `magic` | 4 ASCII chars | Identifies a Brain frame: `"BRN0"` (0x42 0x52 0x4E 0x30) |
| 4 | `version` | `u8` | Protocol version. Initially 1; bumps on incompatible changes. |
| 5–6 | `opcode` | `u16` (big-endian) | The operation type. High byte = namespace (0x00 substrate, 0x01 typed graph); low byte = op index. See [`03_opcodes.md`](03_opcodes.md). |
| 7 | `flags` | `u8` | Frame-level flags (see §2). |
| 8–11 | `header_crc32c` | `u32` | CRC32C of bytes 0–7 plus bytes 12–31 (i.e., the rest of the header excluding this field, treated as zero during computation). |
| 12–15 | `stream_id` | `u32` | The stream this frame belongs to (see [`06_streaming.md`](06_streaming.md)). |
| 16–18 | `payload_len` | `u24` (24-bit big-endian) | Payload length in bytes; max 16,777,215 (16 MiB - 1). |
| 19 | reserved | `u8` | Must be zero; reserved for future expansion. |
| 20–23 | `payload_crc32c` | `u32` | CRC32C of the payload (zero if `payload_len = 0`). |
| 24–31 | reserved | 8 bytes | Reserved for future expansion. Must be zero. |

All multi-byte integers are **big-endian**.

### 2. Flags

The 8-bit `flags` field encodes per-frame metadata:

```
bit 7   6   5   4   3   2   1   0
   +---+---+---+---+---+---+---+---+
   |EOS|MPL|CMP|       reserved    |
   +---+---+---+---+---+---+---+---+
```

| Bit | Name | Meaning |
|---|---|---|
| 7 | `EOS` | End of stream — last frame of this stream. |
| 6 | `MPL` | Multi-payload — payload spans multiple frames; concatenate to reconstruct. Accepted by header validation and **inert**: see §6. |
| 5 | `CMP` | Compressed — payload is zstd-compressed. Accepted by header validation and inert: see §18. |
| 4-0 | reserved | Must be zero. A reserved bit set to 1 is refused. |

Header validation accepts any combination of the three defined bits and rejects any frame with a bit in `0x1F` set. Only `EOS` carries meaning today: `MPL` and `CMP` are legal to set and change nothing, so a client MUST NOT set either.

### 3. Field details

#### 3.1 magic

The 4-byte sequence `0x42 0x52 0x4E 0x30` (ASCII `"BRN0"`).

The `0` in the trailing position is a generation marker. If a fundamentally incompatible new framing is ever needed, a marker like `"BRN1"` would be used. Within `"BRN0"`-framed protocols, the `version` field handles compatible evolution.

A reader that sees a different magic on the first frame of a connection MUST close the connection — this isn't a Brain frame.

#### 3.2 version

The protocol version. Currently **1**.

The version is checked at handshake time (the `HELLO` frame's negotiation). Once negotiated, all subsequent frames on the connection MUST have the same version. A frame with a different version is a protocol error and the connection is closed.

#### 3.3 opcode

The operation type. See [`03_opcodes.md`](03_opcodes.md) for the full opcode table (substrate primitives at `0x00xx` and typed-graph operations at `0x01xx`).

The opcode is a big-endian `u16` split into two bytes:

- **High byte — namespace.**
  - `0x00` — substrate (cognitive primitives, connection management, admin).
  - `0x01` — typed graph (schema, entities, statements, relations, queries, extractors).
  - `0x02`–`0xFF` — reserved for future namespaces.
- **Low byte — operation index within the namespace.** Low byte `< 0x80` is server-bound (C → S, request); low byte `≥ 0x80` is client-bound (S → C, response). The direction rule applies independently within each namespace.

Examples: `0x0020` is substrate `ENCODE_REQ`; `0x00A0` is substrate `ENCODE_RESP`; `0x0130` is knowledge `ENTITY_CREATE` (request); `0x01B0` is knowledge `ENTITY_CREATE_RESP`.

#### 3.4 payload_len

The length of the payload in bytes, as a 24-bit big-endian unsigned integer. Maximum: 16,777,215 (just under 16 MiB).

A frame with `payload_len = 0` has no payload bytes after the header. Both `EOS`-only frames and pure ACK frames typically have empty payloads.

16 MiB − 1 is a hard ceiling, not a soft one: multi-payload framing is specified but not implemented (§6), so a logical payload that does not fit one frame cannot be sent. A request that would overflow is refused; a response that would overflow is replaced by an `OversizePayload` error frame telling the caller to ask for fewer items per page.

#### 3.5 stream_id

The stream this frame belongs to. See [`06_streaming.md`](06_streaming.md) for the streaming model.

`stream_id = 0` is reserved for connection-level frames (PING, PONG, BYE, HELLO, WELCOME, AUTH, AUTH_OK, error frames not associated with a stream).

`stream_id` 1, 3, 5, ... (odd) are client-allocated and are the only values an op frame may carry. `stream_id` 2, 4, 6, ... (even) are reserved for server-initiated streams, of which there are none. The server **rejects** an op frame whose `stream_id` is `0` or even with `BadFrame`, and rejects a connection-level frame whose `stream_id` is not `0` with `BadFrame`; the `ERROR` opcode is exempt from both rules, since it may ride stream 0 or the offending op's stream.

#### 3.6 header_crc32c

CRC32C of the header. Computed over bytes 0–7 followed by bytes 12–31 — i.e., the entire header minus the `header_crc32c` field itself. During computation, the `header_crc32c` field is treated as if zero (or omitted).

The polynomial is the [Castagnoli polynomial 0x1EDC6F41](https://en.wikipedia.org/wiki/Cyclic_redundancy_check). Hardware acceleration is available on x86 (SSE 4.2) and ARM (CRC32 extension); see [01.05 Hardware](../01_architecture/05_hardware_and_targets.md) §2.1.

A frame with mismatched `header_crc32c` is treated as corruption: the receiver MUST send a `BadFrame` error frame on `stream_id = 0` and close the connection.

#### 3.7 payload_crc32c

CRC32C of the payload. Computed over the payload bytes (after the 32-byte header).

If `payload_len = 0`, `payload_crc32c` MUST also be zero.

A frame with mismatched `payload_crc32c` is corruption: the connection closes. The code on the wire is `BadFrame`, with the specific reason in the error `message` — the frame reader collapses every header- and payload-validation failure onto that one code (see [`07_error_handling.md`](07_error_handling.md) §14).

#### 3.8 Reserved fields

The 8 bytes at positions 24–31 and the single byte at position 19 are reserved for future use. They MUST be zero in the current wire version. Receivers MUST verify they are zero; non-zero values are protocol errors.

The reserved space provides room for future additions:

- More flags.
- Per-frame priority indicators.
- Tracing IDs (alternatives to OpenTelemetry's W3C trace session).

The exact use is intentionally open; the framing keeps flexibility while remaining stable.

### 4. Frame parsing

#### 4.1 The reader's algorithm

```
loop:
    read 32 bytes (header)
    verify magic == "BRN0"
    verify version matches negotiated version
    verify reserved fields are zero
    verify header_crc32c
    if payload_len > 0:
        read payload_len bytes
        verify payload_crc32c
    dispatch by opcode and stream_id
```

The reader MUST NOT trust any field until the header CRC is verified. Out-of-bounds payload_len, garbage opcodes, etc., are all caught by the header CRC check (assuming the CRC was set correctly by the sender; if the CRC matches but the field is invalid, it's a sender bug, not corruption).

#### 4.2 Why two CRCs

Two checksums seem redundant but serve different purposes:

- **`header_crc32c`** validates the header, so the reader can trust `payload_len` and `payload_crc32c` enough to read the payload.
- **`payload_crc32c`** validates the payload, catching corruption that occurred after the header was written.

A single CRC over both header and payload would require buffering the entire payload before the reader could trust it. Two CRCs let the reader stream-process: parse header, allocate buffer, read payload, validate.

#### 4.3 Why CRC32C, again

Already justified in [`01_design.md`](01_design.md) §7. CRC32C is fast, hardware-accelerated, adequate for transmission-error detection. TLS handles adversarial concerns; CRCs handle accidental corruption.

### 5. Frame size

Minimum frame size: 32 bytes (header only, no payload). Maximum frame size: 32 + 16,777,215 = 16,777,247 bytes.

The 16 MiB limit on payload prevents pathological frames that would block the connection while being read. There is no larger-transfer path: the `MPL` flag is specified but inert (§6), so the frame cap is the hard limit on one logical message.

### 6. Multi-payload frames — specified, not implemented

The `MPL` flag reserves the mechanism for a logical message that exceeds one frame:

- All frames would carry the same `stream_id` and `opcode`.
- All but the last would have `MPL = 1`.
- The last would have `MPL = 0` (and `EOS = 1` if it ends the stream).
- The receiver would concatenate the payloads in receive order.

**Nothing implements this.** Header validation accepts the bit, and that is the whole of it: no sender sets `MPL`, and the frame reader has no reassembly buffer — it decodes each frame independently and hands it to dispatch. A client MUST NOT set the bit, and MUST NOT rely on receiving a payload larger than one frame. The ceiling has not bound in practice: every response shape is either small or keyset-paginated, and a response body that would overflow is answered with `OversizePayload` naming a smaller page instead.

### 7. Frame examples

#### 7.1 PING frame

```
Field            Value
magic            "BRN0"
version          1
opcode           0x0010 (PING)
flags            0x00
header_crc32c    <computed>
stream_id        0
payload_len      0
reserved         0
payload_crc32c   0
reserved         0..0
```

32 bytes total. No payload.

#### 7.2 RECALL request frame

```
Field            Value
magic            "BRN0"
version          1
opcode           0x0021 (RECALL_REQ)
flags            0x00
header_crc32c    <computed>
stream_id        7 (client-allocated, odd)
payload_len      <size of request envelope and RecallRequest>
reserved         0
payload_crc32c   <computed>
reserved         0..0
```

The payload contains the CBOR request envelope followed by the CBOR RecallRequest. See [`05_frame_layouts.md`](05_frame_layouts.md) for layout.

#### 7.3 RECALL response frame (intermediate, with one result)

```
Field            Value
magic            "BRN0"
version          1
opcode           0x00A1 (RECALL_RESP)
flags            0x00  (not EOS yet)
header_crc32c    <computed>
stream_id        7
payload_len      <size of response envelope and response body>
reserved         0
payload_crc32c   <computed>
reserved         0..0
```

#### 7.4 RECALL response frame (final, EOS)

```
Field            Value
magic            "BRN0"
version          1
opcode           0x00A1 (RECALL_RESP)
flags            0x80  (EOS)
header_crc32c    <computed>
stream_id        7
payload_len      0  (or final batch of results)
reserved         0
payload_crc32c   <computed>
reserved         0..0
```

### 8. Endianness summary

| Field | Endianness |
|---|---|
| `magic` | byte order (literal ASCII) |
| `version` | single byte |
| `opcode` | big-endian `u16` |
| `flags` | single byte |
| `header_crc32c` | big-endian `u32` |
| `stream_id` | big-endian `u32` |
| `payload_len` | big-endian `u24` |
| reserved bytes | byte order; must be zero |
| `payload_crc32c` | big-endian `u32` |

Within payloads, encodings (CBOR maps and little-endian f32 vectors) have their own conventions; see the payload encoding section below.

## Payload Encoding

### 9. Operation metadata

An operation request carries a request envelope, including an empty map
when no metadata is supplied. The first response carries the response
envelope even when that response is an operation error. Later frames of
the same response stream carry only their per-frame bodies. This includes
the change events after the first SUBSCRIBE response. An ERROR on stream
0, CLIENT_PONG and CANCEL_STREAM_ACK are connection or stream-control
frames without operation envelopes.

**CBOR rules.** Every struct below is a CBOR map with text-string keys equal to the field names, emitted in the
order listed, definite lengths, preferred (minimal-length) integer encoding. Decoders accept any key order and ignore
unknown keys (the existing brain-protocol rule). An absent optional field is omitted, never encoded as null; a
measured zero is present. 16-byte ids (`idempotency_key`, `trace_id`, `namespace`, `space`, `server_request_id`) are
CBOR byte strings of exactly 16 bytes; `server_request_id` is the u128 big-endian. `traceparent` is a text string of
exactly 55 ASCII characters (W3C version `00`); `tracestate` a text string of at most 512 bytes. HELLO, AUTH,
WELCOME, AUTH_OK, PING, PONG, SERVER_PING, CLIENT_PONG, CANCEL_STREAM, CANCEL_STREAM_ACK and BYE carry only their
bodies. A malformed trace context is counted and ignored while the operation proceeds.

| struct | key (in order) | CBOR type | presence |
|---|---|---|---|
| RequestEnvelope | `trace_context` | map TraceContext | omitted when absent |
| | `idempotency_key` | bstr(16) | omitted when absent |
| TraceContext | `traceparent` | tstr(55) | required |
| | `tracestate` | tstr | omitted when absent |
| ResponseEnvelope | `server_request_id` | bstr(16) | required |
| | `receipt` | map Receipt | required |
| | `trace_id` | bstr(16) | present while the tracing switch is on, else omitted |
| Receipt | `op` | uint (request opcode) | required |
| | `namespace` | bstr(16) namespace id | omitted when the op resolved no namespace |
| | `space` | bstr(16) space id | omitted when the op had no space |
| | `server_request_id` | bstr(16) | required; the original id on a replay |
| | `replayed` | bool | required |
| | `stages_us` | map uint stage code → uint µs | required (may be empty) |
| | `total_us` | uint | required |
| | `memories_read`, `memories_written`, `rows_scanned`, `bytes_read`, `bytes_written` | uint | each omitted when absent |
| | `provider_calls`, `embed_tokens`, `cache_hits`, `cache_misses` | uint | each omitted when absent |
| | `provider_usage` | array (1–4) of ProviderUsage | omitted when empty |
| | `schema_version` | uint | omitted when absent |
| | `schema_decl` | map SchemaDecl | omitted when absent |
| | `outcome` | map Outcome | required |
| ProviderUsage | `model`, `calls`, `prompt_tokens`, `completion_tokens` | tstr, uint, uint, uint | model and calls required; tokens omitted when the provider did not report them |
| SchemaDecl | `kind`, `id` | uint (1 entity type, 2 predicate, 3 relation type), uint | required |
| Outcome | `kind`, `code` | tstr `ok` / `refused` / `failed`, uint engine error code | `code` omitted for `ok`, required otherwise |
| SpaceStateRequest | `act_as` | existing ActAs map | omitted when None |
| SpaceStateResponse | `counts`, `stored_bytes`, `stats_epoch` | Known SpaceCounts, Known StoreClassBytes, uint | required |
| Known | `state`, `value` / `reason` | tstr `exact` + value map, or tstr `unknown` + tstr `rebuilding` / `unavailable` | required |
| SpaceCounts | `memories`, `entities`, `relations`, `sessions` | uint each | required |
| StoreClassBytes | `records`, `vectors`, `lexical`, `graph` | uint each (logical bytes, see "Space state") | required |
| ReceiptLookupRequest | `by`, `act_as` | map with exactly one of `idempotency_key` / `server_request_id` (bstr(16)); ActAs | `by` required; `act_as` omitted when None |
| ReceiptLookupResponse | `state`, `receipt` | tstr `found` / `in_flight` / `not_found`; map Receipt | `receipt` only with `found` |

**Stage codes.** 0 `queue`, 1 `admit`, 2 `route`, 3 `embed`, 4 `plan`, 5 `retrieve`, 6 `rank`, 7 `wal`, 8 `apply`,
9 `index`, 10 `execute`, 11 `respond` (`Stage::COUNT = 12`). `provider_usage` aggregates per model; a fifth distinct
model in one request folds into the fourth entry renamed `other`.

**Opcodes.** SPACE_STATE `0x007D` / `0x00FD`; RECEIPT_LOOKUP `0x007E` / `0x00FE`.

**Golden vectors** (hex of the exact bytes an encoder emits; every codec test decodes and re-encodes them):
- RequestEnvelope `{trace_context: {traceparent: "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"}, idempotency_key: 000102…0f}`:
  `a26d74726163655f636f6e74657874a16b7472616365706172656e74783730302d30616637363531393136636434336464383434386562323131633830333139632d623761643662373136393230333333312d30316f6964656d706f74656e63795f6b657950000102030405060708090a0b0c0d0e0f`
- ResponseEnvelope of an ENCODE (op `0x0020`, namespace `11`×16, space `22`×16, server_request_id `5eed000100030000000000000000002a`, stages queue 12, admit 3, route 2, embed 840, wal 95, apply 41, index 17, respond 6, total 1016, memories_written 1, bytes_written 512, provider_calls 1, embed_tokens 9, cache_hits 0, cache_misses 1, provider_usage `[{model: "text-embedding-3-small", calls: 1, prompt_tokens: 9}]`, outcome ok, trace_id `0af7651916cd43dd8448eb211c80319c`):
  `a3717365727665725f726571756573745f6964505eed000100030000000000000000002a6772656365697074af626f701820696e616d65737061636550111111111111111111111111111111116573706163655022222222222222222222222222222222717365727665725f726571756573745f6964505eed000100030000000000000000002a687265706c61796564f4697374616765735f7573a8000c010302020319034807185f08182909110b0668746f74616c5f75731903f8706d656d6f726965735f7772697474656e016d62797465735f7772697474656e1902006e70726f76696465725f63616c6c73016c656d6265645f746f6b656e73096a63616368655f68697473006c63616368655f6d6973736573016e70726f76696465725f757361676581a3656d6f64656c76746578742d656d62656464696e672d332d736d616c6c6563616c6c73016d70726f6d70745f746f6b656e7309676f7574636f6d65a1646b696e64626f6b6874726163655f6964500af7651916cd43dd8448eb211c80319c`
- ResponseEnvelope of a refused RECALL (op `0x0021`, same ids, stages queue 10, admit 2, route 1, respond 3, total 16, outcome refused code 64, tracing off):
  `a2717365727665725f726571756573745f6964505eed000100030000000000000000002a6772656365697074a8626f701821696e616d65737061636550111111111111111111111111111111116573706163655022222222222222222222222222222222717365727665725f726571756573745f6964505eed000100030000000000000000002a687265706c61796564f4697374616765735f7573a4000a010202010b0368746f74616c5f757310676f7574636f6d65a2646b696e64677265667573656464636f64651840`

### 10. The payload layout

```
[operation envelope CBOR] [body CBOR] [raw f32 tail, ENCODE_VECTOR_DIRECT only]
```

Each CBOR item is self-delimiting. Start the body immediately after the
envelope, or at byte zero if the frame carries no envelope. The raw tail,
where present, begins immediately after the body and encodes contiguous
little-endian `f32` values. Its length in bytes divided by four gives the
vector dimension.

The `RECALL` request body is a CBOR map with no raw section.

```
{
  "cue_text":            <text string>,
  "subject_name":        <text string: "" to mine subjects from the cue>,
  "max_results":         <u32: 0 = server default>,
  "confidence_threshold":<f32>,
  "session_filter":      <array of u64, or absent>,
  ...
}
```

The full field list is in [`05_frame_layouts.md`](05_frame_layouts.md) §3.

Field keys are short strings as shown; an implementation MAY use integer keys for compactness as long as the per-opcode schema in [`05_frame_layouts.md`](05_frame_layouts.md) is followed and the conformance vectors ([§19](../19_benchmarks/00_purpose.md)) match. The reference encoding uses string keys for legibility.

### 11. CBOR

[CBOR](https://www.rfc-editor.org/rfc/rfc8949) (RFC 8949, "Concise Binary Object Representation") is an IETF-standard, self-describing binary format with a small encoder/decoder in every mainstream language.

#### 11.1 What CBOR provides

CBOR is self-describing: the bytes carry their own type tags, so a reader decodes a payload into a map without a schema and without a Brain-supplied library. This is the property that makes "no first-party SDK" honest — a third-party client uses its language's stock CBOR library and reads the documented fields. The cost relative to a zero-copy encoding is a decode pass, which for Brain's small text-bearing payloads is single-digit microseconds.

#### 11.2 Deterministic encoding

Senders MUST use a **reproducible deterministic** encoding: definite-length items, shortest-form (canonical) integer encoding, and a fixed field order per payload type (the order the per-opcode field schema lists). A given logical payload therefore encodes to one exact byte sequence — which is what lets the conformance corpus ([§19](../19_benchmarks/00_purpose.md)) ship golden bytes, and what keeps request-hash idempotency stable across clients. This is reproducibility from a fixed schema, not the full key-sorted canonical profile of RFC 8949 §4.2.1: keys appear in schema order, not bytewise-sorted order. The golden corpus pins the exact bytes regardless, so conformance is byte-exact either way.

#### 11.3 Version pinning

The CBOR data model is stable (RFC 8949 obsoletes RFC 7049 without breaking the core encoding). The wire-protocol version field (§3.2) covers the *schema* of each payload — which fields exist for each opcode — not the CBOR encoding itself. Adding or changing a field in an opcode's schema bumps the wire version.

**Pre-release exception.** Brain is pre-release with no published wire and no external clients, so schema changes are made **in place** without a version bump or back-compat shim. The optional `act_as` field — which every tenant-scoped data-plane request schema carries, not just the three cognitive writes (see [`04_handshake.md`](04_handshake.md) §10a, and the carrier list in [`05_frame_layouts.md`](05_frame_layouts.md) §1) — and the `can_act_as` permission were added this way, and the wire version stays **`1`**. Once v1.0 ships, the bump-on-schema-change rule above applies to every subsequent change.

#### 11.4 Validation

Receivers MUST validate every payload before acting on it: the CBOR MUST be well-formed (RFC 8949 §5.3.1), MUST decode to the map shape the opcode's schema specifies, and MUST NOT carry unknown keys. A payload that fails any of these is a protocol error (`MalformedPayload`), not garbage to be best-effort-parsed. The validation cost is small and is paid on every frame.

### 12. The raw vector section

The raw vector portion of a payload is a contiguous sequence of little-endian `f32` values, 4 bytes each, with no tags and no framing between them. Reading it is one pass over the bytes rather than a per-element CBOR decode — but it is a copy, not a cast: see §12.2.

#### 12.1 Endianness for vectors

Vectors use **little-endian** `f32`, matching the byte layout of common CPUs (x86 and ARM). Big-endian would force a byte swap on the hot path, which the protocol avoids. This is the one place the protocol deviates from the big-endian rule that governs the header and CBOR integers; the deviation is deliberate and documented so a client byte-swaps correctly on a big-endian host.

#### 12.2 Alignment — there is no padding

The CBOR item ends at whatever byte it ends at, and the raw section starts at the very next byte. **No padding is inserted**, so the raw section is not guaranteed to be 4-byte aligned within the payload buffer. A reader MUST NOT cast the socket buffer to `[f32]`; it reads 4-byte chunks and assembles each `f32` from them, which is alignment-safe on every architecture and costs one pass. A trailing section whose length is not a multiple of 4 is a malformed payload.

#### 12.3 One vector per payload

There is no multi-vector payload. The raw section carries exactly one embedding, belonging to the one op that has one — `ENCODE_VECTOR_DIRECT_REQ`. Its length is the whole trailing section, so no per-vector offset or dimension is needed or carried. No response frame in the protocol has a raw section: `RECALL` results carry scores, text and provenance, never vectors.

### 13. The full payload read algorithm

A frame's payload is:

```
[CBOR map]  [raw vector bytes — ENCODE_VECTOR_DIRECT_REQ only]
```

The reader:

1. Reads the entire payload (`payload_len` bytes).
2. Validates `payload_crc32c`.
3. Decodes the leading CBOR map, noting how many bytes the decoder consumed.
4. For every opcode but `ENCODE_VECTOR_DIRECT_REQ`, requires the decoder to have consumed the whole payload — trailing bytes are a malformed payload.
5. For `ENCODE_VECTOR_DIRECT_REQ`, reads `payload[consumed..]` as little-endian `f32`s, 4 bytes each. A length that is not a multiple of 4 is a malformed payload; a resulting dimension other than 384 is refused by the handler as an invalid `vector` field.

### 14. Why not put vectors in the CBOR map

The structured part is CBOR. Why not put vectors in the CBOR map too, as an array of floats?

A 384-dim vector encoded as a CBOR array is 384 tagged float items — per-element tag overhead, and a decode loop the receiver pays even when it only wants to forward the bytes. The raw trailing section bypasses both: the vectors are a contiguous `f32` array, sliced in one step.

The split: structured data goes through CBOR (portable, self-describing), bulk vector data goes in the raw section (contiguous, no per-element cost). Each part uses the representation that fits it. Note that the raw section is not zero-copy on read — it has no alignment guarantee, so the reader assembles each `f32` from 4 bytes (§12.2). What it saves is the per-element tag and the per-element decode, not the pass.

### 15. ENCODE_VECTOR_DIRECT payload

`ENCODE_VECTOR_DIRECT` is the power-user opcode that lets clients send pre-computed vectors, and the only frame with a raw section. Its CBOR map:

```
{
  "text":              <text string; may be empty for a multi-modal upstream>,
  "model_fingerprint": <16-byte string>,
  "session_id":        <u64>,
  "kind":              <u8 enum: Episodic | Semantic; Consolidated refused>,
  "salience_hint":     <f32 in [0, 1]>,
  "edges":             <array of edge requests; at most 64>,
  "txn_id":            <16-byte string, or the key omitted>,
  "deduplicate":       <bool>,
  "act_as":            <ActAs, or the key omitted>
}
```

The vector itself is **not a key in this map.** It is appended after the CBOR bytes as little-endian `f32`s and reconstructed from the trailing length, which is why there is no `vector_offset` and no `vector_dim` to read.

Followed by the raw vector. The model fingerprint identifies which embedding model produced the vector; the server validates that fingerprint matches the shard's loaded model. This is the only common path that carries a raw vector section on a *request*.

### 16. RECALL request payload

`RECALL` does **not** accept a pre-supplied cue vector. The CBOR body shown in §10 ends the request payload: the server embeds `cue_text` itself, which is what keeps the cue and the stored corpus on one model fingerprint. The raw-vector ingress path is `ENCODE_VECTOR_DIRECT` and only that.

The full field list (types, required/optional, sentinels) for RECALL_REQ and every other opcode is in [`05_frame_layouts.md`](05_frame_layouts.md).

### 17. RECALL response payload

A `RECALL` is answered in **one** response frame carrying EOS; it does not stream. The frame is a CBOR map:

```
{
  "shape":             <u8 AnswerShapeWire>,
  "shape_disposition": <u8 ShapeDispositionWire>,
  "empty_reason":      <u8 EmptyReasonWire, when present>,
  "emptied_by_state":  <u8 ClaimStateWire, when present>,
  "cell":              <ResolvedCell map, when present>,
  "claims":            <array of ClaimView maps>,
  "claims_next_cursor": <array of u8>,
  "evidence_complete": <bool>,
  "memories": [
    {
      "memory_id":        <u128>,
      "text":             <text string; empty unless include_text was set>,
      "matched_statements": <array of MatchedStatement maps>,
      "similarity_score": <f32>,
      "confidence":       <f32>,
      "salience":         <f32>,
      "kind":             <u8 enum>,
      "session_id":       <u64>,
      "created_at_unix_nanos": <u64>,
      ...
    },
    ...
  ],
  "is_final":          <bool: matches the EOS flag, redundantly>,
  "cumulative_count":  <u32>,
  "estimated_remaining": <u32 or null>,
  "trace":             <RecallTrace map, when requested>
}
```

Nothing follows the map. There is no raw section on a `RECALL_RESP`, no `include_vectors` flag, and no way to ask for a stored embedding over this op. The full field list is in [`05_frame_layouts.md`](05_frame_layouts.md) §39.

### 18. Compression

The frame header reserves a `CMP` flag for compression. Nothing implements it.

If a future major version adds compression (probably zstd over the CBOR section), the flag would be set and the receiver would decompress before decoding. At wire version 1 every payload is uncompressed. Note the asymmetry a client must respect: a set `CMP` bit **passes** header validation, because only the five reserved low bits are refused, so a frame that claims compression is decoded as plaintext CBOR and fails as a malformed payload rather than naming the flag. A client MUST NOT set it.

### 19. Payload size estimation

A typical encode payload:

- CBOR map: ~150–250 bytes (text varies)
- vector data: 0 (text-only encode) or 1536 bytes (vector pre-supplied)
- total: ~150–2000 bytes

A typical recall request:

- CBOR map: ~80–180 bytes (cue text varies)
- vector data: 0 (typical)
- total: ~80–180 bytes

A typical recall response (10 memories):

- CBOR map: ~2–3 KiB (10 × ~250 bytes per result, more when `include_text` is set)
- vector data: 0 — a `RECALL_RESP` never carries vectors
- total: ~2–3 KiB

CBOR is slightly larger on the wire than a packed binary encoding (self-describing tags cost a byte or two per field), but for Brain's text-dominated payloads the difference is noise against the text itself. All sizes are well within the 16 MiB single-frame limit, which is what the ceiling has to be: multi-payload framing is not implemented (§6).

### 20. Typed-graph payload conventions

The `0x01xx` (typed-graph) opcodes reuse the payload encoding rules: a CBOR map (deterministic profile, validated), big-endian multi-byte integers, CRC32C over the body, and the 16 MiB − 1 hard cap — hard because `MPL` is inert (§6), so a typed-graph body that will not fit one frame is refused rather than split. This section documents the typed-graph-specific conventions for what goes *inside* a CBOR body.

#### 20.1 Opaque blob fields

Several typed-graph payloads carry byte-string fields that the wire layer does not interpret:

| Field | Carrier | Schema-aware decode by |
|---|---|---|
| `EntityCreateRequest.attributes_blob` | entity ops | the schema validator |
| `EntityView.attributes_blob` | entity reads | the client |
| `RelationCreateRequest.properties_blob` | relation ops | the schema validator |
| `RelationView.properties_blob` | relation reads | the client |
| `StatementValueWire::Blob(_)` (inner) | statement values | application-level |
| `SchemaUploadRequest.schema_document` (text) | schema upload | parser |

##### 20.1.1 Inner encoding

`attributes_blob` and `properties_blob` are themselves **nested CBOR maps** carried as a CBOR byte string in the outer payload:

```
// Logical shape (decoded after schema validation):
{ attribute-name (string): value }
```

The wire layer treats the blob as opaque bytes. The schema validator decodes the nested CBOR map and validates it against the entity/relation type's declared attribute schema before the redb commit. Validation failures surface as `EntityTypeMismatch` (schema-aware).

##### 20.1.2 Why a nested blob (not flattened fields)

The wire layer can't flatten attributes into top-level keys because it doesn't know any user-defined type's attribute schema (types are declared at runtime via SCHEMA_UPLOAD). Carrying the attributes as an opaque nested-CBOR blob defers interpretation to the handler, which has the schema. It's the same CBOR codec for inner and outer — one codec, one validation pass, and a third-party client builds the blob with the same library it uses for the rest of the frame.

##### 20.1.3 Size cap

Each opaque blob ≤ 64 KiB (see [`07_error_handling.md`](07_error_handling.md) §16.9.1). Above that, callers split the payload into auxiliary records (statements with `EvidenceRef::Overflow`, etc.) or use a future "BLOB_PUT" pathway.

#### 20.2 Evidence encoding

Statements carry an `EvidenceRefWire`:

```rust
pub enum EvidenceRefWire {
    Inline(Vec<[u8; 16]>),  // ≤ 8 MemoryIds, each a 16-byte CBOR byte string
    Overflow(WireUuid),     // EvidenceOverflowId
}
```

**Inline path.** `Inline` carries up to 8 `MemoryId`s. Each rides as its own 16-byte CBOR byte string inside a CBOR array, **not** as a CBOR integer: a `MemoryId` is a packed `u128` in memory, but on the wire it keeps byte framing so a client assembles it without 128-bit integer support. The server rejects a list longer than the inline cap of 8.

**Overflow path.** For larger evidence sets, the client pre-creates an `evidence_overflow` row out-of-band (via a future `EVIDENCE_PUT` opcode; today only the worker pipeline writes these rows) and references its UUIDv7 in `EvidenceRef::Overflow`. Reads dereference transparently.

**No middle ground.** There's deliberately no "13 inline" or "32 inline" tier. Either ≤ 8 (the common case for hand-authored statements) or overflow. Avoids tier-boundary edge cases in the storage layer.

#### 20.3 Predicate strings

`predicate` fields are wire-carried as `String` in their canonical `"namespace:name"` form. The server interns them into a `predicates` redb table on first encounter (per [`../02_data_model/00_purpose.md`](../02_data_model/00_purpose.md)). Subsequent reads emit the same canonical form back to the wire.

**Why strings, not interned `u32`?** Convenience for clients. A client constructing a `StatementCreateRequest` shouldn't have to look up a `PredicateId` first. The intern step happens server-side on the create path.

**Trade-off.** ~20-40 bytes per statement frame for the predicate string vs ~4 bytes for an interned id. Acceptable for current scale; revisit if `STATEMENT_LIST` streaming becomes bandwidth-bound at high QPS.

#### 20.4 Time fields

All time fields are **unix nanoseconds**, `u64`.

**Sentinel zero for "absent".** `valid_from_unix_nanos = 0`, `valid_to_unix_nanos = 0`, `event_at_unix_nanos = 0` mean "absent / not applicable" — not "January 1, 1970 00:00:00 UTC". Anyone encoding the unix epoch literally should encode as `1` ns instead (or accept the loss of one ns precision).

**Why not `Option<u64>`?** Same reasoning as [§01/§12](01_design.md) — a CBOR-level optional is avoided here; sentinel zero is the wire convention. Sentinel zero is simpler. Documented per-field where it matters.

#### 20.5 Pagination cursors

`ENTITY_LIST`, `STATEMENT_LIST`, `RELATION_LIST_*`, `SCHEMA_LIST`, `EXTRACTOR_LIST` all carry an opaque `Vec<u8>` cursor field for continuation. The shape is server-defined:

```rust
// Currently : opaque cursor blob containing the last seen key in the
// query's primary index. Concretely for ENTITY_LIST it's the last EntityId scanned,
// for STATEMENT_LIST it's a (subject, predicate, statement_id) triple, etc.
```

**Why opaque?** Clients shouldn't depend on the cursor's internal shape — it's free to change between phases as indexes evolve. The wire shape is just "give me back what the server gave you, and you'll get the next page".

**Cap.** ≤ 1 KiB. Malformed cursors (e.g. an `ENTITY_LIST` cursor fed to `STATEMENT_LIST`) error out with `InvalidArgument`.

**Stability across schema changes.** A cursor issued under schema version N is not guaranteed valid under schema version N+1. Clients that span a `SCHEMA_UPDATED` event should restart their list scan from cursor `Vec::new()`.

#### 20.6 Sentinel and reserved fields summary

For implementers, the complete list of "sentinel zero means absent" fields in typed-graph bodies:

| Field | Carrier | Sentinel |
|---|---|---|
| `EntityView.merged_into` | entity reads | `[0; 16]` |
| `EntityView.flags & TOMBSTONED` | entity reads | bit clear |
| `EntityResolveResponse.audit_id` | resolver | `[0; 16]` |
| `StatementView.subject_pending_audit_id` | statement reads | `[0; 16]` |
| `StatementView.superseded_by` | statement reads | `[0; 16]` |
| `StatementView.supersedes` | statement reads | `[0; 16]` |
| `StatementView.event_at_unix_nanos` (Fact/Pref) | statements | `0` |
| `StatementView.valid_from_unix_nanos`, `valid_to_unix_nanos` | statements | `0` |
| `RelationView.superseded_by` | relations | `[0; 16]` |
| `RelationView.valid_from_unix_nanos`, `valid_to_unix_nanos` | relations | `0` |

Reserved `u8` / `u32` byte / word fields that MUST be zero: none in typed-graph bodies (the frame header carries the only reserved bytes; see §1 above).

#### 20.7 Large-blob policy

Typed-graph bodies carry blobs ≤ 64 KiB inline. Blobs ≥ 64 KiB use:

- **For evidence:** `EvidenceRef::Overflow(EvidenceOverflowId)` referencing a separate `evidence_overflow` row.
- **For other large payloads** (e.g. an embedding blob): currently no typed-graph opcode carries one directly; future ops may use a "BLOB_PUT then reference by id" pattern.

The 64 KiB cap is per-blob, not per-frame. A frame may carry multiple ≤ 64 KiB blobs as long as the total fits in the 16 MiB − 1 frame budget. That budget is final: `MPL` is inert (§6), so there is nothing beyond one frame.

---

*Continue to [`03_opcodes.md`](03_opcodes.md) for the full opcode table.*
