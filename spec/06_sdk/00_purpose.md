# 06. Client Interface

> **TL;DR.** **This repository ships the database and nothing else** — one binary, `brain-server`, whose public interface is the wire protocol in [§04](../04_wire_protocol/00_purpose.md). First-party SDKs and an HTTP front **do** exist, each as its own OSS repository with its own release cycle and its own documentation: `brain-sdk` (Rust / Python / TypeScript) and `brain-edge` (which owns the HTTP/JSON API — 58 routes: 53 data-plane plus 5 credential). None of them is required: any language speaks the protocol with a stock CBOR library. This section summarizes how clients expose the request and response envelopes.

## Status

| Field | Value |
|---|---|
| Status | Overview — the normative wire contract is [§04](../04_wire_protocol/00_purpose.md); SDK and HTTP surfaces are specified in their own repos |
| Audience | Third-party client implementers |
| Depends on | [04. Wire Protocol](../04_wire_protocol/00_purpose.md) |
| Referenced by | — |

## This repository ships the database; the clients ship beside it

Brain is a standalone database. Its public interface is the wire protocol defined in [§04](../04_wire_protocol/00_purpose.md): a portable binary framing over TCP, self-describing CBOR payloads, and a documented field schema per opcode. Any program in any language can speak it using a stock CBOR library — no Brain-provided SDK is required.

What this means:

- **Nothing client-shaped is in this repository.** The workspace builds exactly one binary, `brain-server` (`crates/brain-server/Cargo.toml:11-13`): no client library, no CLI, no HTTP/JSON tier. The `brain-http` crate in this tree is the operator's admin router — its own module doc calls it "Brain's ~15-route admin surface" (`crates/brain-http/src/router/mod.rs:4`) — not a tenant-facing API.
- **The first-party clients are separate repositories.** `brain-sdk` holds the Rust / Python / TypeScript clients (`brain-db-sdk` on crates.io and PyPI, `@brain-db/sdk` on npm), each re-implementing the wire framing by hand so a Brain server can be driven from any of the three with no server-side dependency. `brain-shell` is a REPL. `brain-kit` and `brain-mcp` are tooling. Their verb surfaces, ergonomics and release cadence are theirs to document; this spec does not mirror them, and a count quoted here would drift the moment one of them ships.
- **`brain-edge` owns the HTTP/JSON API.** The HTTP contract — 58 routes, 53 data-plane plus 5 credential — is **not this engine's**. It is generated from `brain-edge`'s own source, and `brain-edge` is a thin axum server on top of the Rust SDK rather than a second wire implementation. **Do not specify an HTTP route here**; a change to that API is a change in that repo, and anything written here would be a copy that silently goes stale. Treat its contract as read-only from this side.
- **The protocol is the contract this repo owns.** Everything a client needs is in §04: framing, opcodes, handshake, payload schemas, error codes, streaming. A conformance-vector corpus (see [§19.05](../19_benchmarks/05_acceptance_test_suite.md) §"Wire-protocol conformance tests") lets a client author verify an implementation byte-for-byte against the reference server.
- **Admin is plain HTTP, and it is the operator's, not a tenant's.** Snapshots, worker control, key mint / revoke are served on the admin HTTP listener, gated on a single bearer secret presented as `Authorization: Bearer <token>`, and reachable with `curl` — no CLI ships. The gate is fail-closed: an unset *or whitespace-only* token counts as absent, and the boot gate refuses to start rather than serve an unauthenticated mint surface (`AdminConfig::has_token`, `crates/brain-server/src/config/mod.rs:1473-1480`). Metrics and health are on a separate unauthenticated listener (`metrics_addr`, `crates/brain-server/src/config/mod.rs:230`). The catalog is [§05.06 Admin](../05_operations/06_admin.md).
- **Hello world is raw protocol.** The byte exchange for a minimal `HELLO → ENCODE → RECALL` session is shown in [§04](../04_wire_protocol/00_purpose.md), not here.

## Where the SDK-shaped concerns live now

The client-side concerns a thick SDK would own — connection pooling, retry/backoff
policy, idempotency-key generation, result-streaming ergonomics — belong to the
client. For the first-party ones that means `brain-sdk`, which implements them
and documents them there. For a third-party client it means the author. Either
way it is not this spec's. Their **server-side** counterparts are specified
where they belong:

- Connection lifecycle, keepalive, TLS — [§04.01 Design and Transport](../04_wire_protocol/01_design.md).
- Which errors are retryable, and how the server signals back-off — [§04.07 Error Handling](../04_wire_protocol/07_error_handling.md) and [§05 Operations](../05_operations/00_purpose.md).
- Idempotency (per-space envelope `idempotency_key`) — [§05 Operations](../05_operations/00_purpose.md) and [§10 Metadata](../10_metadata/00_purpose.md).
- Streaming framing (per-frame EOS, stream IDs, cancellation) — [§04.06 Streaming](../04_wire_protocol/06_streaming.md).

## Request options and answered results

Every native Rust verb takes `&CallOptions` and returns `Answered<T>` on
success. Python and TypeScript expose the corresponding options and results,
with `serverRequestId` in TypeScript.

| Type | Field | Type or meaning |
|---|---|---|
| `CallOptions` | `idempotency_key` | `Option<[u8; 16]>` |
| | `trace_context` | `Option<TraceContext>` |
| `Answered<T>` | `value` | Operation result of type `T` |
| | `server_request_id` | Brain-assigned `ServerRequestId` |
| | `receipt` | Typed `Receipt` |
| | `trace_id` | `Option<[u8; 16]>` |

Both fields in `CallOptions::default()` are absent. For each mutating call,
the SDK uses the supplied idempotency key or generates a fresh 16-byte key.
Retries of that call reuse the same envelope and key. The server error type
exposes `server_request_id` and `receipt` too. A replay of a recorded answer
carries the original receipt id and `replayed=true`. A repeated mutating key
can also receive `IdempotencyConflict`, as described in
[§04.07 Error Handling](../04_wire_protocol/07_error_handling.md).

With OpenTelemetry available, the SDK picks up the current span context and
sends it as `trace_context` with W3C `traceparent` and optional `tracestate`.
An explicit `CallOptions.trace_context` takes precedence. Rust uses the
`otel` feature, Python optionally imports `opentelemetry-api`, and TypeScript
uses the optional `@opentelemetry/api` peer dependency.

Rust exposes `space_state` (`0x007D` request, `0x00FD` response) and
`receipt_lookup` (`0x007E` request, `0x00FE` response).

HTTP client results and `BrainHttpError` expose `server_request_id` from the
`brain-server-request-id` response header and `receipt` from the response body.
HTTP mutations use `Idempotency-Key` with a 32-character lowercase hexadecimal
key, with a caller-supplied key taking precedence over the generated one.
