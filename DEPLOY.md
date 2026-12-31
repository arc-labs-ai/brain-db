# Deploying Brain

Brain ships as **one immutable, multi-arch container image** on GHCR. The
repository's Compose file can also build `brain:latest` from source.

- **Image:** `ghcr.io/arc-labs-ai/brain-db`
- **Arches:** `linux/amd64`, `linux/arm64`
- **Tags:** `X.Y.Z` (immutable release), `X.Y` (latest patch of a minor),
  `latest` (latest release). Pin `X.Y.Z` — or a digest — in production.
- **SDKs** (talk to Brain without touching the wire protocol):
  `cargo add brain-db-sdk` · `npm i @brain-db/sdk` · `pip install brain-db-sdk`

> **Scope.** This is the *deployment on-ramp* — getting the container running and a
> client connected. It is **not** the operational reference: the authoritative
> runbooks (GC / WAL-retention / slot-reclaim triggers, corruption recovery,
> per-shard restart, admin-op semantics) live in
> [`spec/17_observability/`](spec/17_observability/00_purpose.md) and
> [`spec/18_failure_recovery/`](spec/18_failure_recovery/00_purpose.md), and the
> wire/admin surface in [`spec/04_wire_protocol/`](spec/04_wire_protocol/00_purpose.md).
> This file links there rather than restating it.

---

## Prerequisites

- **Docker** (or any OCI runtime / Kubernetes).
- **Boot credentials.** Set `BRAIN__ADMIN__TOKEN` and `BRAIN_EMBED_OPENAI_KEY`
  in the launch directory's `.env`. Each namespace registers its own LLM
  credential before writing. ENCODE refuses writes without that credential
  with `LlmCredentialMissing`.
- **`seccomp=unconfined`** (or a profile permitting `io_uring_*`). Brain's
  shards use io_uring via Glommio; the default Docker seccomp profile blocks the
  syscalls.
- **`memlock` unlimited.** io_uring pins its submission and completion rings,
  so the memlock rlimit has to be raised: `--ulimit memlock=-1` on `docker run`,
  or `ulimits: memlock: -1` in compose. Both this and `seccomp` are needed; one
  without the other still fails to bring a shard up.
- **Linux host.** Brain is Linux-only (io_uring). It runs fine in Docker on
  macOS/Windows via the Linux VM.

---

## Quickest start — `docker run`

```bash
docker run -d --name brain \
  --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -p 8080:8080 -p 9091:9091 \
  --env-file .env \
  -v brain-data:/var/lib/brain/data \
  -v brain-destruction-log:/var/lib/brain/destruction-log \
  ghcr.io/arc-labs-ai/brain-db:latest

# Liveness:
curl -fsS http://localhost:9091/healthz
```

### Embedding through an OpenAI-compatible endpoint

**`[embedder]` is required and it is the whole of the embedder.** There is no
default endpoint and no base URL compiled in. The table names its own host,
which may be OpenAI, a forwarding or rate-limiting proxy, a gateway, or a local
vLLM or Ollama — whatever answers there must answer the OpenAI embeddings
shape. 1024 lanes are asked for, because that is the width the arena slot,
`memory_vectors`, the HNSW graph and the `ENCODE_VECTOR_DIRECT` contract are all
built for.

```toml
[embedder]
kind       = "openai"
base_url   = "https://api.openai.com/v1"
model      = "text-embedding-3-small"
dimensions = 1024             # must be 1024; refused at load otherwise
key_env    = "BRAIN_EMBED_OPENAI_KEY"
# key_file = "/run/secrets/embed-key"   # or the key's file, not both
```

Those are every key the table has. The section is `deny_unknown_fields`, so an
invented key is a boot failure rather than a value nothing reads, and `kind` has
one accepted value: a deployment naming another is refused at load with the
endpoint it must declare instead.

The table holds no credential. `key_env` is the name of an environment variable
and `key_file` a path; exactly one must be set. Neither is key material, so a
leaked config file leaks neither, and `GET /v1/config` — which serialises this
table — has nothing to redact.

**Every write pays a round trip, and every write is billed.** The cue cache
absorbs repeated `RECALL` / `PLAN` / `REASON` cues, but `ENCODE` embeds through
the batch window, which is an uncached pass-through: a memory's embed reaches
the endpoint before its ack. Size the endpoint's rate limit against the write
rate, not the read rate.

The table is checked at load, before any key is read.

**`https` is required, except on the loopback.** `base_url` may be `http://`
only against `localhost`, `127.0.0.1`, `[::1]` or a name ending `.localhost`,
which is how a local vLLM or Ollama is reached without a certificate. A private
address is still a network and is refused: a key over cleartext is readable by
everything on the path. A redirect is never followed, so a 30x from an
embeddings endpoint fails the request rather than carrying the key to whatever
host its `Location` named.

**The vector space is measured, not declared.** There is no `vector_space` key,
and an operator cannot assert one. At startup the endpoint embeds three frozen
probe inputs twice; each row is L2-normalised, and the two answers must agree at
cosine 0.9999 or better on every row or the endpoint is refused as unstable,
naming both. The first boot records the rows it measured in the data directory
and binds the arena to a name derived from them. A later boot compares its
endpoint's answer against those rows by cosine and keeps the recorded name, so
the same model on another kernel, at another batch shape or at bfloat16
precision is the same space and nothing is re-embedded. An endpoint answering
another model's rows refuses the boot, naming the space the arena holds and the
space the endpoint serves.

**The endpoint is probed once at startup.** Whether it honours `dimensions`,
whether its rows are already unit length, which byte order its base64 rows are
in, which vector space its rows live in, and how long a round trip takes are
properties of *that host*, not of the wire shape it copies, so the frozen probe
set is embedded before the dispatcher is built. A refused credential, a lane
count that disagrees with `dimensions`, a magnitude no embedding has, a
redirect, or an answer in another vector space refuses the boot, naming what
was wrong. A
throttle or an upstream fault says nothing about the credential: on a deployment
that has already bound a vector space the endpoint is accepted unverified,
logged as such, and the first write finds out; on a first boot there is no space
to bind, so the boot is refused. The measured round trip is logged as what
every write pays before its ack.

**A key is bound to the `base_url` it was first used with.** The pairing is
recorded in the data directory — the host and a salted digest, never the key.
Editing a `base_url` in place under an unchanged key is refused at startup,
naming both hosts, rather than sending the old credential somewhere new. Obtain
a key from the new host and set it in the table's key source; rotating a key at
the same host is routine and is not refused. The same record holds the vector
space the arena is bound to, and a key rotated at the same host leaves it
untouched.

**Switching an existing deployment refuses every write.** An arena binds its
embedding model on first boot. A vector-bearing write whose fingerprint differs
is refused ahead of the WAL append, and a query embedded by another model fails
the semantic lane while the other lanes still fuse. So pointing a deployment
that already holds data at another vector space — or back at the local model —
refuses every write and returns no semantic results, by design. It needs a fresh
data directory or a full re-embed. Moving to an endpoint whose rows measure
into the space this deployment already bound is the one case that is not a
switch.

**The key is never a value in this file.** The table holds the name of an
environment variable or the path to a file, and exactly one of the two must be
set. The key is read once at startup, is never logged, never rendered in
`Debug` output, and never appears in `GET /v1/config`, which has no field it
could be written into. There is one key per deployment: a namespace's stored
provider credential is keyed on `(namespace, space)` with no purpose, so
it cannot distinguish an embedding key from a completion key.

**Every write is a billed call.** The embedding cache keys single cue texts, so
it serves recall-side query embeds and nothing else — `embed_batch` is a
passthrough by design, and the write path embeds through the shard's batch
window, which is a batch call. One ENCODE is one embedded text; the shard's HyPE
questions, statement texts and entity names are each embedded too, so the billed
tokens per memory are several times the memory's own text.

**Input length differs from the local model.** The built-in model truncates
every input at 512 tokens; an OpenAI-shaped endpoint accepts 8192 and the whole
text is sent.
The same memory therefore gets a vector covering more of itself on this path,
which is one more reason the two fingerprints must never mix. A memory beyond
8192 tokens is refused by the provider.

### Cross-encoder rerank is not available in this release

The image is built without the opt-in `rerank` cargo feature, carries no
cross-encoder model, and `[rerank]` ships `enabled = false`, so no shard loads a
reranker. `enabled = true` in this build refuses to boot. The
`GET_CAPABILITIES` wire op reports `rerank: false`. Retrieval fuses with RRF.

### Local named-entity recognition

The image bundles the extraction worker and its default model under
`/opt/brain/models/<model>`. The server starts the worker on demand at
`<data_dir>/run/extraction.sock`. The worker verifies the bundle against
`SHA256SUMS` when it loads the first batch.

Configure the worker under `[extraction.worker]`. Set `mode = "disabled"` to
disable the worker. The worker uses a Q8_0 encoder.
[Worker configuration](spec/11_extractors/01_extractor_tiers.md#12-classifier-startup-and-configuration)

## Recommended — `docker compose`

```bash
cp .env.example .env
# Set BRAIN__ADMIN__TOKEN and BRAIN_EMBED_OPENAI_KEY in .env.
GIT_COMMIT="$(git describe --always --dirty --abbrev=8 --exclude='*')" docker compose up -d --build brain
docker compose ps
docker compose logs -f brain
```

The `GIT_COMMIT` build argument records the source revision in the startup logs
and `brain_build_info`. Git appends `-dirty` when tracked files differ from the commit.
The Docker build context excludes Git metadata, so builds without the argument report `unknown`.

Run these commands from the `brain-db` checkout. Compose 2.24 or later
passes the full `.env` to the container. Compose requires both boot keys
before starting Brain.

To run a release, set `BRAIN_IMAGE=ghcr.io/arc-labs-ai/brain-db:0.4.0` in
`.env`, then run `docker compose pull brain` and
`docker compose up -d --no-build brain`.

Two settings in `[egress]` and `[server]` decide how far a tenant's provider key
and endpoint are trusted. Both ship strict in the image:

- `[egress] allow_loopback = false` — a tenant endpoint on `127.0.0.1` is
  refused, so a key holder cannot probe or call services on the host. Set it
  `true` only for a model server running beside Brain.
- `[server] loopback_confidential = false` — a loopback peer on the cleartext
  data-plane port is not treated as a secure channel, so `LLM_CREDENTIAL_PUT`
  needs TLS. A same-host forwarder (socat, `kubectl port-forward`) makes every
  remote client look like a loopback peer; leave this off if you run one.

---

## Ports & surfaces

| Port | Surface | Exposed? |
|---|---|---|
| **8080** | Data plane — binary wire protocol (CBOR). SDKs connect here. | yes (`-p 8080`) |
| **9091** | Public HTTP — `/healthz` (liveness), `/readyz` (200 when at least one shard exists and every shard serves, 503 otherwise), `/metrics`. No auth, no data. | yes (`-p 9091`) |
| **9092** | Admin HTTP — `/v1/*` (API-key mint/revoke, worker control, audit, snapshots, per-shard status). Stats/metrics live on the public `:9091/metrics`, not here. | **no** — loopback inside the container |

The admin plane has no built-in auth beyond the operator token — it stays on
container loopback by design. Reach it via `docker compose exec`:

```bash
docker compose exec brain \
  curl -fsS -H "Authorization: Bearer $BRAIN__ADMIN__TOKEN" \
  http://127.0.0.1:9092/v1/workers
```

To front it externally, put it behind your own token/mTLS proxy — never map
`-p 9092` to a public interface. Full admin-op catalog + semantics:
[`spec/17_observability/04_admin_ops.md`](spec/17_observability/04_admin_ops.md).

### Shard CPU profiling

```bash
docker compose exec -T brain sh -c '
  printf "Authorization: Bearer %s\n" "$BRAIN__ADMIN__TOKEN" |
    curl -sS -X POST -H @- \
      "http://127.0.0.1:9092/v1/diagnostics/profile?shard=0&duration_secs=5"
'
```

`shard` is a zero-based index and defaults to `0`. `duration_secs` accepts
whole seconds from `1` to `10` and defaults to `5`. The JSON response counts
userspace CPU samples on the selected shard executor by function symbol and
reports unresolved and lost samples separately. An idle shard can return zero
samples.

Each server process accepts one profile at a time. Overlapping requests return
HTTP `409`. The endpoint returns HTTP `503` when Linux perf sampling is
unavailable, including when host or container policy denies access.
[Linux perf permissions](https://docs.kernel.org/admin-guide/perf-security.html).

### Shard debug snapshot

`GET /v1/diagnostics/debug-snapshot?shard=0` returns a snapshot for a
zero-based shard index. The `active_tasks` field counts admitted detached
dispatches holding a permit on that shard. The `recent_errors` field lists up
to 32 of the latest shard-scoped `ERROR` callsites in recording order. Each
entry contains only a Unix timestamp in milliseconds and static callsite
metadata (`target`, `module_path`, and `line`). An unavailable source is
`null` and sets `partial` to `true`.

### Live configuration

`GET /v1/config` returns the effective configuration with secrets redacted.
Use `GET /v1/config?key=<dotted.path>` to read a single value or subtree.
`POST /v1/config?key=<dotted.path>&value=<value>` applies an in-memory
override for one of these keys.

| Key | Accepted value |
|---|---|
| `monitoring.logging.level` | An `EnvFilter` directive string such as `info,brain_server=debug`. |
| `monitoring.logging.format` | `compact` or `json`. |
| `workers.embedder_cache_eviction_interval_sec` | Positive whole seconds for the embedder cache eviction worker. |

A cadence change reschedules the worker's next optional run on every shard.
Settings fixed at boot return HTTP `501` on direct set.

`POST /v1/config/reload` rereads the startup file using the normal
[configuration precedence](#configuration-precedence) and reapplies its live
values, replacing in-memory overrides. The `reloaded` array lists live keys
whose effective values changed. The `requires_restart` array lists changed
settings that take effect on restart. Invalid input returns HTTP `400` before
applying changes. Concurrent edits return HTTP `409`. If the blocking worker
misses its start deadline, the request returns HTTP `503` without applying the
edit.

### Health probes

Both probes are served on public HTTP port **9091**. GET returns
`Content-Type: application/health+json` and `Cache-Control: no-store`.
HEAD returns the same status and headers for the probe, with an empty body.

`GET /healthz` returns **200 OK** while the HTTP listener is serving, independent
of shard state.

```json
{"status":"pass","version":"0","releaseId":"0.4.3","serviceId":"brain-server","description":"brain-server liveness"}
```

`GET /readyz` returns **200 OK** when at least one shard exists and every shard
is serving. Docker and Compose use this probe for container health.

```json
{
  "status": "pass",
  "version": "0",
  "releaseId": "0.4.3",
  "serviceId": "brain-server",
  "description": "brain-server readiness",
  "checks": {
    "shards:alive": [
      {
        "componentType": "component",
        "observedValue": 4,
        "observedUnit": "shards",
        "status": "pass",
        "time": "2026-12-02T08:00:00Z"
      }
    ]
  }
}
```

When any shard is unavailable or the node has no shards, `/readyz` returns
**503 Service Unavailable**. The top-level `status` and the `shards:alive`
check `status` are `"fail"`, and `output` states the cause, such as
`"3 of 4 shards are serving"` or `"no shards"`.

---

## Volumes

**Two, and they are both required.** Everything else the container writes is
derived or ships in the image.

| Mount point | Holds | Loss means |
|---|---|---|
| **`/var/lib/brain/data`** | WAL, vector arena, redb metadata, the per-shard indexes, `layout.json`, the credential sealing key, and under `keystore/` this deployment's key tree — every space key, every subject data key and the destruction log's signing seed | the data set |
| **`/var/lib/brain/destruction-log`** | the destruction log's write-once replica, one chain per keystore | every keystore that has ever applied a destruction stops opening — that namespace serves nothing |

**The keys live inside the data volume on purpose.** Memory text, analyzed
terms, retrieval-aid question text and entity display names are all sealed,
with no plaintext fallback anywhere. A data volume that outlives its keystore
is a volume nothing can read — and the loss is quiet, because a boot that
finds no keystore mints a fresh key tree rather than refusing: new spaces
write normally while every space that existed before refuses every write with
a missing-key error. Keep them together, back them up together, and restore
them together.

**The destruction log is deliberately not on that volume.** A destruction is a
signed, hash-chained record written there *before* the key is destroyed, and a
keystore refuses to open behind its log's head. Its whole point is to still
carry the proof when the store is gone, so it is mounted separately. A second
Docker volume on the same host is a development convenience, not separate
custody: for that, bind the path to storage the engine can only append to — an
immutable bucket under a retention lock. The engine never needs to delete from
it.

The replica must be writable by uid `10001` (the image's `brain` user). A
named volume inherits that from the image; a bind mount does not, so `chown
10001:10001` the host directory first or the boot refuses with the replica
probe's error. Dropping `/var/lib/brain/destruction-log` is not a way to clear
state: a keystore that has applied a destruction the log no longer carries has
diverged and never opens again. Removing a record takes the keystore offline;
it does not restore a key.

Back up `BRAIN__KEYSTORE__SIGNING_SEED` too, or the `destruction_log_seed`
file the first boot writes into the keystore directory. Every destruction
receipt a tenant holds verifies against its verifier, and a seed that changed
makes every earlier receipt unverifiable.

---

## Configuration precedence

From lowest to highest priority, Brain loads compiled defaults, the
selected TOML file, then `BRAIN__SECTION__FIELD` process environment
overrides. The source that supplies the path is chosen in the following order.

1. `--config PATH`
2. `BRAIN_CONFIG`
3. `config/dev.toml` relative to the working directory

The image supplies its TOML at `/etc/brain/config.toml`. To use your own
TOML at that location, mount it with
`-v /host/brain.toml:/etc/brain/config.toml:ro`.

Launchers pass `.env` values through the process environment, for example
via Compose `env_file`, Docker `--env-file`, or `just`. The binary never
reads `.env` directly. Empty or whitespace-only `BRAIN__` values are
treated as unset. The boot log reports the selected TOML path and its source,
plus the names of applied overrides and ignored empty overrides.

Double underscores separate nesting. Each component is lowercased to match
the TOML key. Unknown TOML keys fail startup. An unknown `BRAIN__` key fails
startup with an error naming the environment variable.

| Env var | Effect |
|---|---|
| `BRAIN__LLM__CREDENTIALS__KEK` | 64 hex characters that seal stored credentials. If unset or empty, Brain uses a key file in the data directory. |
| `BRAIN__LLM__MODEL` | Sample server model setting. `.env.example` sets `gpt-6-luna`. The namespace credential determines which model Brain calls. |
| `BRAIN__ADMIN__TOKEN` | Required operator admin secret. |
| `BRAIN__STORAGE__SHARD_COUNT` | Number of shards. Each shard pins one core. |
| `BRAIN__SHARD__ARENA_CAPACITY_BYTES` | Per-shard vector arena capacity, for example `4GiB`. |
| `BRAIN__RERANK__ENABLED` | Enables the cross-encoder reranker. Only a build with the `rerank` cargo feature and `BRAIN_RERANK_MODEL_DIR` naming a model directory boots with it enabled; the stock image refuses. |
| `BRAIN__MONITORING__TRACING__ENABLED` and `BRAIN__MONITORING__TRACING__ENDPOINT` | OTLP tracing. |
| `BRAIN__MONITORING__LOGGING__LEVEL` | Overrides `[monitoring.logging] level` using EnvFilter directives such as `info,brain_server=debug`. Bootstrap logging uses `info`. Brain ignores `RUST_LOG`. |

### Required settings at startup

- Supply a nonblank `[admin] token` in the selected TOML or set
  `BRAIN__ADMIN__TOKEN` in the process environment.
- Supply the embedding endpoint's API key through the nonblank environment
  variable named by `[embedder] key_env` (typically `BRAIN_EMBED_OPENAI_KEY`),
  or through a readable, nonempty file named by `[embedder] key_file`.

Boot preflight checks both settings before startup side effects. If either
is missing, the server exits with one error that lists every missing setting
and how to supply it. The error includes the selected config path and its
source and omits secret values.

### Sizing

The in-image defaults are 4 shards and a 1 GiB arena **per shard** (≈660K
vectors each, at 1600 B/slot — a 1536-byte vector plus 64 bytes of metadata).
Each shard pins one core, so 4 shards want at least 5 available: one core is
held back for the network and admin runtimes, which do not run on a shard
executor.

Raise `BRAIN__STORAGE__SHARD_COUNT` toward your core count for write
throughput, and grow `BRAIN__SHARD__ARENA_CAPACITY_BYTES` to fit your corpus.
Unset `shard_count` entirely and the server sizes itself to the machine —
`available_parallelism()` minus one, which reads the cgroup quota, so a
container limited to two CPUs gets one shard rather than the host's core count.

**Pick the count before the first boot.** A `MemoryId` encodes its shard, so
the count is stored as `{"shard_count": N}` in `layout.json`. Brain strictly
decodes the object and checks the count on every open: starting with a different count is refused with the
recorded value in the error, rather than silently routing every existing id at
a shard that does not hold it. There is no reshard tool.

---

## Deploy an image

Set `BRAIN_IMAGE` to the full GHCR image reference. To recreate the container
for the same storage layout:

```bash
docker compose pull brain
docker compose up -d --no-build brain
```

Compose retains `brain-data` and `brain-destruction-log` when recreating the
container. Brain replays its WAL to the last fsynced write.

For a storage or wire cutover, stop the server, clients and extraction workers
together. Account for receipt and destruction-log retention before authorizing
disposal. Clear the data roots and associated recovery copies, staged
generations, derived indexes and caches. Close worker sockets and discard
in-flight batches and pagination tokens. Deploy the server, clients, worker
and parity binaries together. Follow the
[reset procedure](spec/00_overview/03_versioning.md#reset-procedure) for
provisioning and verification.

---

## Backup

Everything durable lives in the two volumes: `brain-data` (WAL, arena, redb
metadata, `namespaces.catalog`, and each namespace's own `keystore/` key tree
inside its directory) and `brain-destruction-log`. Take both in the same stop
window and restore them as a pair.

**A file-level copy of a stopped Brain is a complete backup.** Every file a
data directory holds identifies itself by what it contains, never by where it
lives on disk: each space generation's manifest and its records file carry the
same durable records-file identity, and the shard's placement records name it.
A copy made with `tar`, `cp -a`, `rsync` or a volume copy restores onto any
disk and boots with every space readable. A records file or manifest that is
not the one the placement names — another generation's, another
deployment's, a file swapped by hand — is refused when its space opens.

```bash
# Back up (Brain stopped).
docker compose stop brain
docker run --rm -v brain-data:/data -v "$PWD":/backup alpine \
  tar czf /backup/brain-data-$(date +%F).tar.gz -C /data .
docker run --rm -v brain-destruction-log:/log -v "$PWD":/backup alpine \
  tar czf /backup/brain-destruction-log-$(date +%F).tar.gz -C /log .
docker compose start brain

# Restore into empty volumes, then start Brain on them.
docker run --rm -v brain-data:/data -v "$PWD":/backup alpine \
  tar xzf /backup/brain-data-2026-01-31.tar.gz -C /data
docker run --rm -v brain-destruction-log:/log -v "$PWD":/backup alpine \
  tar xzf /backup/brain-destruction-log-2026-01-31.tar.gz -C /log
```

`tar` reports `run/extraction.sock: socket ignored`; the socket belongs to the
running process and is recreated at boot.

`namespaces.catalog` binds each numeric namespace ID and name to its storage
UUID. Boot refuses malformed records, or a missing catalog when namespace
directories contain data. Restore the catalog with its shard and keep each
space publication record with its namespace, space and generation. A keystore
opens only when its state matches the paired destruction log's head.

The archive carries the key tree, so it is as sensitive as the data it opens.

**Do not copy files from under a running Brain.** A live copy reads the WAL and
each space's records at different instants. Brain detects the mismatch and
refuses rather than serving a torn state: a space that was idle during the copy
opens normally, and a space written during the copy fails its repair check
("space records source LSN … exceeds reconciled WAL LSN …") and refuses every
operation; restarting does not clear it. Restore such a space from a stopped
copy. For a backup without a stop window, take an atomic snapshot of the whole
data volume (LVM, ZFS or EBS snapshot): it is crash-consistent, and Brain
recovers it as it recovers from power loss. Or use Brain's own HTTP snapshot +
restore endpoints (`/v1/snapshots`) — see
[`spec/17_observability/04_admin_ops.md`](spec/17_observability/04_admin_ops.md).

---

## Connecting a client

Install an SDK and point it at the data-plane port. Every request authenticates
with an API key you mint via the admin plane:

```bash
# Mint a key (admin plane, over container loopback). `space_id_hex` is the
# 16-byte space id as 32 hex chars; `namespace` is the schema namespace the
# key writes into; `permissions` is a named-list or a raw u32 bitfield.
docker compose exec brain \
  curl -fsS -X POST -H "Authorization: Bearer $BRAIN__ADMIN__TOKEN" \
  -H 'content-type: application/json' \
  -d '{
        "space_id_hex": "00000000000000000000000000000001",
        "namespace": "acme",
        "permissions": ["READ_WRITE"]
      }' \
  http://127.0.0.1:9092/v1/api-keys
```

```python
# pip install brain-db-sdk  — illustrative; the SDK repo README is authoritative
from brain_db_sdk import BrainClient
client = BrainClient("localhost:8080", api_key="brain_...")
client.encode("Ada prefers dark roast coffee.")
print(client.recall("what coffee does Ada like?"))
```

The exact client constructor / method surface is documented in the SDK repo
([`arc-labs-ai/brain-sdk`](https://github.com/arc-labs-ai/brain-sdk)); the wire
protocol is in `spec/04_wire_protocol/` for anyone building a client directly.
The SDKs are the supported path.
