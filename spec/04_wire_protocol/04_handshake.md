# 04.04 Handshake

The connection handshake establishes the protocol version, the session, and the authenticated scope. Authentication is **mandatory**: every data-plane connection must present a valid credential, and the connection's identity `(namespace, space, permissions)` is derived entirely from that credential. There is no anonymous mode, no default space, and no default namespace. This file specifies the four frames involved: `HELLO`, `WELCOME`, `AUTH`, `AUTH_OK`.

## 1. The handshake sequence

```
Client                                    Server
  │                                         │
  │ TCP connect (and TLS, if enabled)       │
  │                                         │
  │ HELLO ────────────────────────────────► │
  │                                         │ (validate magic, version range,
  │                                         │  client_id, etc.)
  │ ◄──────────────────────────── WELCOME   │
  │                                         │
  │ AUTH ─────────────────────────────────► │
  │                                         │ (validate credential, resolve scope;
  │                                         │  reject if missing/unknown/revoked)
  │ ◄────────────────────────── AUTH_OK     │
  │                                         │
  │     [authenticated; operations flow]    │
```

After `AUTH_OK`, the connection is in the "established" state and operations can flow.

If the handshake fails at any step, the server sends an `ERROR` frame and closes the connection.

## 2. HELLO

The first frame the client sends after TCP/TLS establishment. Contains:

```rust
struct HelloPayload {
    client_id: String,              // human-readable; e.g., "my-app/1.0"
    supported_versions: Vec<u8>,    // protocol versions the client supports, e.g., [1]
    capabilities: HelloCapabilities,
    client_connection_token: Option<[u8; 32]>,  // for resumption (not currently used)
}

struct HelloCapabilities {
    streaming: bool,                 // always true
    compression_zstd: bool,          // not currently used; reserved
    server_push: bool,               // not currently used; reserved
}
```

Frame layout:

- `opcode = 0x0001` (HELLO)
- `stream_id = 0`
- `flags = EOS`
- `payload`: CBOR-encoded `HelloPayload`

### 2.1 client_id

A free-form string identifying the client. Used for logging and observability. Format suggestion: `"<client_name>/<version>"`, e.g., `"my-app/1.0"`.

Maximum length: 256 bytes.

### 2.2 supported_versions

The list of protocol versions the client can speak. The server picks one to use; see §3 below.

Currently this is `[1]`. As newer protocol versions are introduced, clients list both old and new.

### 2.3 capabilities

A struct of feature flags the client supports. The server's `WELCOME` confirms which the server also supports; the connection uses only mutually-supported features.

Currently the only required capability is `streaming = true`.

### 2.4 client_connection_token

Reserved for future connection-resumption (post-failover or after brief disconnects). Nothing reads it; clients send `None`. The field is named `client_connection_token`; there is no `client_session_token`.

## 3. WELCOME

The server's response to `HELLO`. Contains:

```rust
struct WelcomePayload {
    server_id: String,              // human-readable; the server sends "brain-server/<build version>"
    chosen_version: u8,             // protocol version for this connection
    connection_id: [u8; 16],        // server-allocated, unique to this connection
    capabilities: HelloCapabilities, // mutually-supported
    server_features: ServerFeatures,
}

struct ServerFeatures {
    max_payload_size: u32,           // server's max accepted payload (default 16 MiB)
    max_concurrent_streams: u32,    // per-connection
    idle_timeout_seconds: u32,      // before server sends SERVER_PING
    auth_methods: Vec<AuthMethod>,  // which AUTH credentials the server accepts
}

enum AuthMethod {
    Token,
    Mtls,
}
```

Frame layout:

- `opcode = 0x0081` (WELCOME)
- `stream_id = 0`
- `flags = EOS`
- `payload`: CBOR-encoded `WelcomePayload`

### 3.1 chosen_version

The server picks the highest protocol version that:

- Appears in the client's `supported_versions` list.
- Is supported by the server.

If no mutual version exists, the server sends `ERROR(VersionNotSupported)` and closes.

### 3.2 connection_id

A server-allocated unique identifier for this connection. The field is named `connection_id`; `WELCOME` carries no `session_id`, and this value is unrelated to the `session_id` that groups memories inside a space.

Format: 16 bytes holding a freshly minted **UUIDv7**, allocated per accepted connection. It is time-ordered rather than uniformly random, so a client MUST NOT treat it as an unpredictable secret.

`connection_id` is used in:

- Logs (correlating client and server logs for the same connection).
- Tracing (as a span attribute).
- Future connection resumption, which nothing implements.

### 3.3 server_id

Free-form string identifying the server. Format: `"<server_name>/<version>"`. Maximum 256 bytes.

### 3.4 server_features

Server-declared parameters that affect client behavior:

- `max_payload_size` — clients MUST NOT send frames with payload exceeding this size. The server advertises `16 MiB − 1` (16 777 215), the whole range of the 24-bit `payload_len` field; it is fixed in the build, not operator-tunable.
- `max_concurrent_streams` — clients SHOULD limit concurrent stream count to this. 1024, and the server advertises the same number it enforces, so the advertised and enforced caps cannot drift.
- `idle_timeout_seconds` — after this much idle time the server sends `SERVER_PING` (`0x0091`) and expects `CLIENT_PONG` (`0x0011`) within 30 s. 300 (5 min).
- `auth_methods` — which methods the server accepts in `AUTH`. Always non-empty; there is no anonymous method. **The server advertises exactly `[Token]`.** `Mtls` exists in the `AuthMethod` vocabulary and is never advertised, so a client reading this list sees one usable method.

## 4. AUTH

The client's authentication credential. Required, and sent immediately after `WELCOME`. The client does **not** assert who it is — it presents only a credential, and the server resolves identity from it.

```rust
struct AuthPayload {
    method: AuthMethod,
    credentials: AuthCredentials,
}

enum AuthCredentials {
    Token(Vec<u8>),                          // bearer token / API key
    Mtls(MtlsClaim),                         // mTLS-presented certificate
}

struct MtlsClaim {
    cert_fingerprint: [u8; 32],              // SHA-256 of the client's cert
    asserted_subject: String,                // the subject the client claims
}
```

`AuthCredentials::Mtls` and `MtlsClaim` are part of the wire vocabulary so the shape is pinned, and the server accepts neither (§4.4). A conforming client sends `method = Token` with `AuthCredentials::Token`.

Frame layout:

- `opcode = 0x0002` (AUTH)
- `stream_id = 0`
- `flags = EOS`
- `payload`: CBOR-encoded `AuthPayload`

### 4.1 method

The auth method the client is using. Must be one of those declared in `WELCOME.auth_methods`.

### 4.2 No client-asserted identity

The client carries no `space_id`, `namespace`, or other identity field in `AUTH`. Identity is resolved server-side from the credential — the API key names exactly one `(namespace, space, permissions)` scope, set when the key was minted (see [`../05_operations/06_admin.md`](../05_operations/06_admin.md)). A connection cannot claim a space; it proves possession of a key, and the key *is* the space.

### 4.3 Token authentication

For `method = Token`:

- The token is the API key the operator minted out-of-band via the admin HTTP surface.
- The server looks the key up in its key store and reads off the bound `(namespace, space, permissions)`.
- A token that resolves to no key, or to a revoked key, is rejected — see §6.2.

### 4.4 mTLS authentication is not implemented

`method = Mtls` is refused. Two independent reasons, and neither is a configuration a deployment can change:

- **The server never asks for a client certificate.** Its TLS configuration is built with no client-auth verifier, so a certificate a client offers is not requested and not seen. There is no cert for an `MtlsClaim` to confirm.
- **`AUTH` rejects the method twice over.** `WELCOME.auth_methods` advertises only `Token`, so an `AUTH` naming `Mtls` fails the advertised-method check with `NoSuchAuthMethod`; and the scope resolver refuses the method outright, with the same code, even if it were advertised.

The minted-key store is keyed on `BLAKE3(secret)` and holds no certificate fingerprints or subjects, so there is nothing an mTLS identity could resolve against. `Token` is the only credential that resolves a scope.

## 5. AUTH_OK

The server's acknowledgment of successful authentication. Its payload carries the server-resolved scope — `(space_id, namespace, permissions)` — and that scope is the **only** source of the connection's identity. The client did not supply it; the server derived it from the credential and returns it so the client knows who it is acting as.

```rust
struct AuthOkPayload {
    space_id: [u8; 16],                      // the key-bound space, resolved from the credential
    space_name: Option<String>,              // the name space_id derives from; None for a key minted by storage id
    bound_shard_id: u16,                     // runtime shard ID for this space
    permissions: SpacePermissions,
    namespace: String,                       // resolved from the credential (tenant boundary)
    server_time_unix_nanos: u64,             // server's current time, for clock-skew check
}

struct SpacePermissions {
    can_encode: bool,
    can_recall: bool,
    can_plan: bool,
    can_reason: bool,
    can_forget: bool,
    can_admin: bool,                         // typically false for an ordinary key
    can_act_as: bool,                        // run an op under another identity; held only by a trusted edge/gateway
}
```

Frame layout:

- `opcode = 0x0082` (AUTH_OK)
- `stream_id = 0`
- `flags = EOS`
- `payload`: CBOR-encoded `AuthOkPayload`

### 5.1 space_name

The name the key binds its space by: the string `space_id` derives from in `namespace`, and the same string a delegated request names as `act_as.space` for that space. It is read from the key row AUTH already resolves, so learning it costs no further lookup. `None` for a key minted by storage id, whose space has no name.

### 5.2 bound_shard_id

The shard ID this space is bound to. The client uses it for routing optimizations (knowing which shard owner serves the connection).

### 5.3 permissions

The key's permitted operations. Typically all data-plane operations are allowed; admin operations require elevated permissions.

If the caller attempts an operation outside its permissions (e.g., calling `ADMIN_LIST_PENDING_CONTRADICTIONS` without `can_admin`), the server returns `ERROR(PermissionDenied)`.

`can_act_as` is a distinct grant: it does not widen what the connection's own space may do, it authorizes the connection to run an op *on behalf of another identity* via the per-request `act_as` field (§10a "Per-request identity (`act_as`)"). It is backed by the permission bit `ACT_AS = 1 << 6` in the minted-key bitfield and is held only by a trusted service principal (an edge or gateway); an ordinary tenant key never carries it. The bit is granted at key-mint over the admin HTTP surface, together with a `may_act` namespace allowlist that bounds which namespaces the principal may act for (both defined in [`../17_observability/04_admin_ops.md`](../17_observability/04_admin_ops.md)); no data-plane opcode mints or elevates it.

### 5.4 server_time_unix_nanos

The server's current time, for the client to check clock skew. If the client's clock differs from the server's by more than a configurable threshold (default: 1 second), the client SHOULD warn (some operations are time-sensitive).

## 6. Failure paths in the handshake

### 6.1 Bad HELLO

If the server rejects the HELLO (invalid magic, no mutually-supported version, oversize payload), it sends an `ERROR` frame and closes:

```
S → C: ERROR(stream_id=0, EOS)
       payload: {code: VersionNotSupported, message: "client supports [3,4]; server supports [1,2]"}
S: closes connection
```

### 6.2 Bad AUTH

Authentication is mandatory, so every connection must clear this step. The server rejects with `Unauthenticated` and closes the connection on any of:

- **Missing credential** — `AUTH` carried no usable credential (there is no anonymous fallback).
- **Unknown key** — the token resolves to no minted key.
- **Revoked key** — the key once existed but has been revoked via the admin surface.

```
S → C: ERROR(stream_id=0, EOS)
       payload: {code: Unauthenticated, message: "credential rejected"}
S: closes connection
```

A key that authenticates but resolves to no provisioned namespace is a separate failure, reported as `PermissionDenied` — the credential was valid; the namespace it names is not one this caller may act in; see [`./07_error_handling.md`](./07_error_handling.md). If the auth backend is itself unreachable, the server returns `AuthBackendUnavailable` rather than `Unauthenticated`.

The error message MAY include detail about why auth failed (token expired, no matching key, etc.) but SHOULD NOT include sensitive information.

### 6.3 Timeout

If the client doesn't send AUTH within a reasonable time after WELCOME (default: 30 seconds), the server times out and closes the connection.

If the server doesn't send WELCOME or AUTH_OK within a reasonable time (default: 30 seconds for each), the client times out and closes.

## 7. After the handshake

Once `AUTH_OK` is received, the client may send any operation. The server processes operations subject to the connection's permissions.

If the client tries to send operations before AUTH_OK (e.g., right after WELCOME, before sending AUTH), the server responds with `ERROR(NotAuthenticated)` and the operation is rejected.

## 8. Resumption (deferred)

The protocol reserves a `client_connection_token` field in HELLO and the `connection_id` in WELCOME. Together they are the placeholder for future connection resumption — re-establishing a connection without re-authenticating, useful for transient network failures.

Resumption is not implemented: nothing reads `client_connection_token`, and every disconnection requires a full re-handshake. Reserved for a future major version.

## 9. Multi-AUTH

Some applications would benefit from changing identity within a connection — e.g., a proxy serving many users wants to multiplex their identities over one underlying connection. Brain does not support re-authenticating within a connection; one AUTH per connection.

For a multi-tenant edge or gateway, the supported pattern is **not** re-AUTH but the per-request `act_as` field (§10a): the connection authenticates once as a trusted service principal, and each op names the effective identity it runs as. `act_as` is the stateless-per-request alternative to multi-AUTH — one AUTH, identity varying per op — so a single shared connection pool serves every tenant without pinning. Re-authenticating mid-connection remains unsupported and is not planned.

## 10. Identity is bound to the API key, not carried in requests

Brain derives the caller's identity from the authenticated API key, not from per-request fields. Because authentication is mandatory, this scope is **always present** on an established connection and is **always key-derived** — there is no anonymous connection that lacks one, and no default scope to fall back to. The AUTH step issues a scope binding whose **authoritative claims are `(namespace, space, permissions)`**: `namespace` is the tenant (company) data boundary, `space` is the isolation unit within it — one end-user, or one purpose — and the two together (`(namespace, space)`) scope every operation on the connection. The key additionally carries a **non-authoritative `user` tag** — a human/service-account identity stamped onto audit rows for traceability ("who did it"); it is never an isolation boundary and never gates access. (The earlier `org` claim is removed: namespace *is* the company boundary.) Clients never construct or send a scope object; the server fills it from the key and resolves the namespace name to its interned `NamespaceId` once at AUTH.

This closes a class of impersonation bugs at the wire boundary. With identity carried in the request, a client that constructs the wrong `space_id` or `namespace` could write into another tenant's space; with identity bound to the key, the same request is rejected at the handshake. Operations that legitimately act across spaces *within a namespace* (admin migration, snapshot scope) require an admin key with explicit permissions; **no key can act across namespaces** — cross-tenant isolation is absolute.

Neither `space_id` nor `namespace` is carried on client-facing requests as a *self*-identification; both are derived server-side from the authenticated connection key. The one exception is the privilege-gated `act_as` selector (§10a), which names a *different* identity rather than restating the connection's own. A connection whose key resolves to no provisioned namespace is rejected, fail-closed, as `PermissionDenied` (see [`./07_error_handling.md`](./07_error_handling.md) §3.3) — there is no implicit or default namespace.

## 10a. Per-request identity (`act_as`)

§10 binds one identity to a connection for its whole life. That is the right default, but it forces a multi-tenant edge — the gateway that fronts many tenants — to keep one connection (and one credential) per tenant and to forward each tenant's raw secret downstream. `act_as` lifts that restriction **without** re-introducing client-claimed identity: a **trusted service principal** authenticates once and then names, per request, the **effective identity** an op runs as. This is the canonical definition of the mechanism; other sections (read/write pipelines, metadata audit, admin mint) reference it here.

### 10a.1 Two identities: connection principal vs. effective identity

Every `act_as` op has two identities, and the distinction is load-bearing:

- The **connection principal** is the identity bound at AUTH from the credential (§10) — the edge's own service account. It authenticates the connection and answers *"may this connection impersonate?"*
- The **effective identity** is the `(namespace, space_id)` the op actually runs as. It answers *"whose data, whose permissions, whose idempotency, whose audit attribution?"*

The connection principal never changes within a connection; the effective identity varies per op. When `act_as` is absent, the two are the same — the op runs as the connection principal's own space. This mirrors the recognized impersonation precedents, expressed as a wire-frame field rather than an HTTP header:

- **Kubernetes API user impersonation** — the caller presents its own credentials *plus* `Impersonate-User`/`Impersonate-Group` headers; the server authenticates the caller, checks the RBAC `impersonate` verb, then evaluates the request as the impersonated user.
- **OAuth 2.0 Token Exchange (RFC 8693)** — the `act` (actor) claim "identifies the acting party to whom authority has been delegated"; `may_act` "makes a statement that one party is authorized to become the actor and act on behalf of another." `act_as` / `can_act_as` echo this vocabulary directly.
- **GCP / AWS-STS service-account impersonation** — always two identities, gated by an *explicit* actor permission (`iam.serviceAccounts.getAccessToken` / `sts:AssumeRole`), with both identities audited.
- **PostgreSQL `SET ROLE`** is the DB-native analog, but it carries identity as *sticky session state*, which forces connection poolers to pin. `act_as` is the **stateless-per-request** form of the same idea: the selector rides each op frame, so there is no session state to reset, no cross-request bleed, and no connection pinning — one pool multiplexes every tenant.

### 10a.2 The `act_as` field

`act_as` is an **optional**, uniform field on every data-plane op request: `ENCODE`, `RECALL`, `FORGET`, `LINK`, `UNLINK`, `PLAN`, `REASON`, `ENTITY_CREATE`, `STATEMENT_CREATE`, `RELATION_CREATE`, and `SUBSCRIBE`. Its layout is defined once in [`05_frame_layouts.md`](05_frame_layouts.md):

```rust
act_as: Option<ActAs>                        // absent = run as the connection's own identity

struct ActAs {
    namespace: String,                       // effective namespace (must be within the principal's may_act allowlist)
    space: String,                           // structured effective-space selector; "" = the key-bound space
    grant: u32,                              // optional (omitted when 0): delegable bits added for this op
}
```

Absent (`None`) is the normal case: the op runs as the connection principal's own space. Present, it selects the effective identity for that one op only.

`act_as` **never appears in the AUTH frame.** Identity at AUTH is still key-derived and non-negotiable (§10); putting an identity *selector* in AUTH would re-introduce client-claimed identity, which §10 forbids. `act_as` is not a claim of who the caller *is* — the caller has already proven that as the service principal — it is a privileged request to run *as someone else*, honored only because the proven principal holds `can_act_as`. For the same reason, the §10 rule that rejects a redundant self-`space_id`/`namespace` on a request is unaffected: `act_as` is not a redundant restatement of the connection's own identity, it is a distinct, privilege-gated impersonation selector.

**A structural note on `SUBSCRIBE`.** `SUBSCRIBE`, `UNSUBSCRIBE` and `CANCEL_STREAM` dispatch through a code path separate from the normal `act_as`-aware dispatch, so each resolves the effective identity explicitly in its own branch rather than inheriting it from the shared mechanism. See [`../05_operations/05_subscribe.md`](../05_operations/05_subscribe.md) §22. `TXN_BEGIN` carries `act_as`; `TXN_COMMIT` and `TXN_ABORT` do not. Delegation is fixed at begin and applies to the whole transaction — every buffered write commits under the identity the begin established.

### 10a.3 Invariants

An `act_as` op MUST satisfy all six of the following. They are the normative contract; the read/write pipelines, metadata audit, and admin mint enforce and reference them.

- **R1 — privilege gate before the switch.** `act_as` is honored **only** if the authenticated connection principal holds `can_act_as`. A principal lacking it that sends `act_as` is **hard-rejected** (`ErrorCategory::Authorization` — see [`07_error_handling.md`](07_error_handling.md) `ActAsDenied`); it is **never** silently run under the connection's own identity. Silent downgrade would be a reverse confused-deputy. Mirrors the K8s "403 on unprivileged impersonation" rule.
- **R2 — namespace-bounded.** `act_as.namespace` MUST lie within the principal's granted `may_act` namespace allowlist (granted at key-mint; see [`../17_observability/04_admin_ops.md`](../17_observability/04_admin_ops.md)). Anything outside it is rejected (`ActAsDenied`). A single `"*"` entry in `may_act` is the **wildcard grant** — the principal may act as any namespace (the trusted multi-tenant front-door case, where the tenant set grows at runtime and can't be enumerated at mint time). The wildcard widens *reach*, not *isolation*: each op still runs strictly under its own effective `(namespace, space_id)` (R3), and the dual-principal audit (R5) still records the acting service principal. Cross-namespace access without the grant remains absolutely forbidden (see [`../03_schema/04_namespaces.md`](../03_schema/04_namespaces.md)): `act_as` moves the *space*, and — only within the allowlist (or under `"*"`) — the *namespace*; it can never breach tenant isolation.
- **R3 — effective identity everywhere.** When honored, the op runs under `(act_as.namespace, derived space_id)` for **all** identity-derived behavior: write attribution (row `space_id`/`namespace_id` stamps), read space-scope isolation, permission checks (R4), the idempotency key and shard routing (see [`../05_operations/02_write_pipeline.md`](../05_operations/02_write_pipeline.md) §4), rate/quota, and audit (R5). No per-identity subsystem may key on the connection principal once `act_as` is honored.
- **R4 — no escalation.** The op receives **exactly** the effective identity's permissions — never the service principal's, never the union of the two, never the principal's admin rights. `can_act_as` is itself not inheritable by the impersonated op: an op run under `act_as` cannot in turn impersonate a third identity. *Implementation note:* Brain has no per-space permission store, so the effective permissions are the fixed `STANDARD_SPACE` mask, optionally widened by an explicit per-request `act_as.grant` of the delegable bits (`SCHEMA_UPLOAD`, `ADMIN`) — and only by bits the service principal itself holds; `ACT_AS` is never delegable. A grant outside those bounds is `ActAsDenied`. See [`05_frame_layouts.md`](05_frame_layouts.md) "Shared request field: `act_as`".
- **R5 — dual-principal audit.** Every `act_as` op records **both** the acting service principal and the effective identity — the acting party is never erased (RFC 8693 delegation-for-audit). Row shape is defined in [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md).
- **R6 — trusted transport.** `act_as` is honored **only** over a trusted private network between the edge and Brain, optionally under server-authenticated TLS. mTLS is not available to strengthen it (§4.4), and nothing in the server inspects the transport before honoring an `act_as`: a spoofable `act_as` arriving over an untrusted network is a total compromise of tenant isolation, so this is a hard deployment precondition the operator owns, not a per-request check the engine makes.

The stance, stated once: **impersonation for authorization and isolation** (the op is evaluated as the effective identity; the edge's own broad rights are invisible to it) combined with **delegation for audit** (both principals are recorded). This is the RFC 8693 pairing.

## 11. Handshake summary

The full handshake exchange:

```
[TCP, then optionally TLS]

C → S: HELLO              (32-byte header + ~100-200 byte payload)
S → C: WELCOME            (32-byte header + ~150-300 byte payload)
C → S: AUTH               (32-byte header + ~200-2000 byte payload, depending on method)
S → C: AUTH_OK            (32-byte header + ~50 byte payload)

[connection established; operations flow]
```

Total handshake bytes (typical): ~700-2000 bytes. Latency: 2 RTT after TCP/TLS, plus auth backend latency.

---

*Continue to [`05_frame_layouts.md`](05_frame_layouts.md) for per-opcode request layouts.*
