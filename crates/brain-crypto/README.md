# brain-crypto

> Brain's key material: the secrets it holds on a tenant's behalf, and the keys
> whose destruction is how a subject's data is erased.

Internal workspace crate of **[Brain](../../README.md)** — a memory database for
AI agents. Not published to crates.io; consumed by other `brain-*` crates and
ultimately `brain-server`. Apache-2.0.

## What it does

Two things. **Sealing** keeps the secrets Brain holds for a tenant — today, the
LLM provider keys that pay for extraction and HyPE. A tenant's key bills
to their account and is useful to an attacker on its own, so the credential
store holds only ciphertext and the plaintext exists just long enough to sign
one outbound provider call. The read path returns a provider, a model and a
display fingerprint; nothing that leaves this crate can reconstruct a key.

The **keystore** is the other: the key tree a payload is encrypted under, and
the destruction log that makes destroying one of its keys irreversible.

```
KEK          outside the data directory — a secret manager or a sealed file
 ▼ wraps
SPACE KEY    one per (namespace, space), in the KEYSTORE and never in the
 ▼ wraps     space directory. Also the MAC key for entity NAME TAGS.
SUBJECT DK   one per subject, 256-bit stored random, never derived
 ▼ wraps
ROW KEY      a shared row's own key, wrapped once per listed subject
```

Every level below the KEK derives two domain-separated subkeys from its own
material — one to wrap the level beneath it, one for the name tags at space
level — so the key a level uses to encrypt payloads is never the key it uses
to wrap its children, and handing the entity index a tag key hands it no power
to unwrap a data key.

The crate is its own unit so that every use of a cipher in Brain is in one place
to review, and so that crates which never touch a secret do not link a
cryptographic implementation. Sealing is ChaCha20-Poly1305 via `aws-lc-rs` —
the same provider Brain's TLS stack already installs for rustls, so this adds
no second cryptographic implementation to the binary or to the audit surface.

**The binding is load-bearing.** Each secret is sealed against the namespace and
provider it belongs to, and that pair is authenticated alongside the ciphertext
(`Binding::credential`). Moving one tenant's stored row into another tenant's
slot fails to open rather than yielding a usable key — which is what stops write
access to the credential table from becoming a way to spend someone else's
provider budget. A payload on a row takes `Binding::row` instead, whose middle
part is the **scope-qualified row id**: a ciphertext is bound to the exact row,
subject, space and instant it was written for, so it cannot be relocated to
another row and still open.

A `Binding` also carries a **structural tag** for which of the two it is, and
its fields are private, so a credential binding and a row binding are different
values — and authenticate different bytes — even when their three strings
coincide. A stored provider key therefore does not open as a row payload
whatever a caller names the row, which is a mechanism rather than the shape of
a row id being different in practice.

**Rotation needs no coordinated rewrite.** The id of the key-encryption key used
for a seal travels in the clear beside the ciphertext, and several keys can be
live at once. Keys are listed one per line as `<id> <hex>`; the highest id is
the one new seals use, so appending a line rotates while existing rows stay
readable under the old key.

## Rotation and purge

A **space key rotates** in four steps, so that a crash at any point leaves the
space's tags and its key on one generation:

1. **Stage.** `stage_space_key_rotation` mints the next generation's material
   under a `RotationId` and persists it beside the active entry. Nothing reads
   it yet; a keystore that is not ready refuses before minting.
2. **Log.** The engine writes one WAL record naming the space, the rotation and
   the target generation. It carries no key material. A staged rotation no
   durable record names is abandoned (`abandon_space_key_rotation`).
3. **Apply.** `rotation_tag_keys` serves the old and staged name-tag MAC keys;
   the engine re-keys every stored tag — the preimages, the entity mentions,
   are outside this crate — and records the target generation, in one durable
   commit.
4. **Activate.** `complete_space_key_rotation` makes the staged generation the
   active one. It answers `AlreadyActive` when replay reaches a rotation that
   already completed.

A rotation rewraps every subject data key beneath the space key, rewrites no
payload, destroys nothing and therefore appends no destruction record.

**What a rotation does not revoke.** The data keys keep their material, so a
data key read out before the rotation still opens every payload sealed under
it, and a space key generation leaked before the rotation still unwraps every
data key it wrapped then, and opens the payloads beneath them. A rotation only
stops the leaked generation from computing or matching the space's name tags
from then on. Revoking payloads takes destruction: a subject's erasure
destroys that subject's data key, and a space or namespace purge destroys the
space key.

**Every tag is computed under the generation its snapshot records.**
`name_tag_mac_key_at` serves the name-tag MAC key of a named generation: the
active one, the staged one, or the one the last activation retired. The
retired generation is held in memory only — never persisted — and serves tag
keys only. It is dropped when the next rotation stages, when the space key is
destroyed, when its owner drops it (`drop_retired_space_key`, which the engine
calls once a rotation it reconciles is active), and when the process exits; a
snapshot older than that is refused with `TagGenerationUnavailable` rather
than answered under another key.

A **subject data key does not rotate here** — rewriting that subject's
payloads is the engine's work, which is the asymmetry the envelope exists for.

A **space or namespace purge destroys the space key first**
(`destroy_space_key`), through the same record-then-destroy path as any
erasure. Afterwards no name tag in the space is computable and no key beneath
it unwraps, which is why this precedes releasing the space's directories: a
purge that only unlinked would leave every backup of that directory
decryptable.

## The keystore cannot be rolled back

The **keystore** holds every key below the deployment's key-encryption key — a
space's key, a subject's data key in that space, a shared row's key wrapped
for one of its subjects. Destroying one makes every ciphertext under it unrecoverable wherever
that ciphertext exists, backups included. That is the whole of Brain's erasure
guarantee, and it has exactly one way to fail: a keystore backup taken *before*
a destruction carries the wrapped key live, so every pre-erasure snapshot
decrypts again while the signed receipt still asserts the destruction.

So **a destruction is a record before it is an absence.** Each one is signed,
hash-chained and replicated to write-once storage under separate custody, and
only then is the wrapped key destroyed:

1. sign the record and make it durable in the keystore's own state;
2. replicate it, or **refuse the erasure** — a destruction the engine cannot
   prove is durable is one it must not certify in a receipt;
3. destroy the wrapped key and write the tombstone.

A keystore **opens only at or ahead of the anchored destruction log**. One that
is behind does not open; it says how far behind it is, and an operator
reconciles it **forward** with `replay_destructions`, which applies each missing
record — destroying the wrapped key the backup carried — and leaves it at the
anchored head. One that has applied a destruction the log does not carry has
diverged and does not open either, so deleting a record from the replica takes
the keystore offline rather than restoring a key.

**Records, not a head.** A head proves a chain was not rewritten; only the
records let a keystore that is behind be replayed forward instead of merely
refused. A crash anywhere in the sequence leaves a *pending* destruction rather
than a tombstone for a key that still exists, and the next open re-replicates
and re-applies it idempotently.

**Dead slots, and when they go.** A purge destroys one key and appends one
record, so every key beneath that space key — every subject data key, every
row-key wrapping under those — is left in the state file as ciphertext with no
record of its own. That is deliberate: an unwrap of one answers with the record
that destroyed the space rather than reporting a missing key.
`collect_purged_space` removes them once the purge is **complete** — the
space's storage released, nothing left anywhere holding an id rooted at that
space key, so there is no caller left to ask. The keystore cannot see a space
directory, so that is a caller's statement through `PurgeReleased`
(`SpaceStorageReleased` from the caller that released the storage,
`RefuseCollection` from one that does not know). The space key's tombstone and
its replicated record are never collected, so the purge stays provable with no
slot beneath it. A subject erasure records every key it destroys and so leaves
no slot at all, which is why this door takes a purged space and nothing else.

**The caller names the subject; the keystore names the slots.**
`wrappings_beneath` enumerates the keys hanging from one parent, and a row-key
wrapping's parent is exactly the data key of the subject that holds it — so the
parent pointer *is* the per-subject index, and erasure phase 1 destroys every
wrapping a subject holds without recomputing a row id. It still answers after
the parent has been destroyed, because the pointer sits on the child.
`keys_rooted_in_space` is the same enumeration for a whole space, which is what
a purge reports orphaned and a collection removes.

**What it does not bind.** The rule is enforced where the engine opens the
keystore, so a rollback cannot be *served*: nothing activates and no read
returns plaintext. An operator holding both the key-encryption key and the
replica, unwrapping a snapshot offline, is not bound by it — but the anchored
log then carries a record their restored keystore's chain lacks, which is a
divergence a tenant can verify without the operator's cooperation.

The write-once replica is a **trait**. `MemoryReplica` and `FileReplica` are
what the log format, the chain and the open rule are exercised against;
separate custody in a deployment is an immutable object store with a retention
lock, and nothing in this crate reaches a network.

## Key modules

| Module | Purpose |
|---|---|
| `sealed` | `KeyRing`, `SealedSecret`, `Binding`, `generate_kek`, `fingerprint`, and the `CryptoError` taxonomy. A 32-byte key-encryption key (`KEK_LEN`) and a per-seal nonce. |
| `keystore` | `Keystore`, `KeyId`, `Tombstone`, `Destroyed`, `DestructionEvidence`, `Rotated`, `RotationId`, `StagedRotation`, `RotationTagKeys`, `RotationCompletion`, `Purged`, `Collected`, `PurgeReleased`, `RefuseCollection`, `SpaceStorageReleased`, `replay_destructions`, `generate_data_key`. Mints a space key under the key ring, wraps subject data keys under the space key and row keys under those, enumerates what hangs beneath a parent or a space, rotates and purges a space, collects a completed purge's dead slots, destroys a key against the destruction log, and enforces the open rule. |
| `space_key` | `SpaceKey`, `NameTagMacKey`. The space level of the tree: its two domain-separated subkeys. |
| `destruction_log` | `DestructionRecord`, `SignedRecord`, `LogSigner`, `LogVerifier`, `verify_chain`. A fixed-width 144-byte signed record — a destroyed key's identifier and the time, and nothing erasable — Ed25519 over a domain-separated preimage, SHA-256 chain links. |
| `write_once` | `WriteOnceReplica` and its in-memory and filesystem implementations. Append-only: an identical record at an occupied position confirms, a different one is refused, and there is no removal operation. |
| `kek_file` | Where a deployment's keys come from: `load_or_create` generates one into the data directory on first need, while `from_supplied` / `from_supplied_hex` take one from a secret manager, an environment variable or a mounted file. |

## What the generated key protects

A key generated into the data directory sits in the same directory as the rows
it seals. That covers the ways credential ciphertext ordinarily escapes — a
database file copied out, a backup archive, a snapshot restored elsewhere,
anything that reads the metadata store — because none of those carry the key
file with them. It does **not** cover someone holding the whole data directory.
For that the key has to live somewhere Brain's disk is not, which is what
supplying one is for.

## Where it fits

Depends on `aws-lc-rs` (AEAD + RNG), `zeroize` (plaintext lifetime), `rkyv`
(`SealedSecret` is persisted as a row), and `thiserror`. It has no `brain-*`
dependencies. Consumed by `brain-metadata`, which stores the sealed rows, and
by `brain-server`, which loads the key ring at startup. The keystore state file
is persisted with `rkyv`; the destruction log's records are fixed-width frames
with no parser.

## Spec

- Tenancy & per-namespace credential authority:
  [`../../spec/20_tenancy/00_purpose.md`](../../spec/20_tenancy/00_purpose.md)

## License

Apache-2.0 — see [`../../LICENSE`](../../LICENSE).
