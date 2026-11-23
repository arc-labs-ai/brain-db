# 06. Client Interface

> **TL;DR.** **This repository ships the database and nothing else** — one binary, `brain-server`, whose public interface is the wire protocol in [§04](../04_wire_protocol/00_purpose.md). First-party SDKs and an HTTP front **do** exist, each as its own OSS repository with its own release cycle and its own documentation: `brain-sdk` (Rust / Python / TypeScript, roughly 63 operations, thirteen of them single-shot verbs) and `brain-edge` (which owns the HTTP/JSON API — 58 routes: 53 data-plane plus 5 credential). None of them is required: any language speaks the protocol with a stock CBOR library. This section is a stub on purpose, and it points at the owning repo rather than re-specifying a surface this spec does not own.

## Status

| Field | Value |
|---|---|
| Status | Stub — the normative client contract is [§04](../04_wire_protocol/00_purpose.md); SDK and HTTP surfaces are specified in their own repos |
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
- Idempotency (per-space `RequestId`, 24 h TTL) — [§05 Operations](../05_operations/00_purpose.md) and [§10 Metadata](../10_metadata/00_purpose.md).
- Streaming framing (per-frame EOS, stream IDs, cancellation) — [§04.06 Streaming](../04_wire_protocol/06_streaming.md).

There is nothing else in this section. A client author reads §04 (the bytes) and
§05 (the meaning); a client *user* reads the SDK's or `brain-edge`'s own
documentation.
