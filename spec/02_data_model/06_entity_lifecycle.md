# 02.06 Entity Lifecycle

> **TL;DR.** An entity is Brain's canonical noun: a stable identity for a real-world referent (Person, Organization, Project, Place, …). Entities have a UUIDv7 `EntityId`, a canonical name, alias list, and typed attributes. Resolution (turning a surface form like `"Priya"` into an `EntityId`) runs through the resolver gauntlet in [`../11_extractors/03_resolver.md`](../11_extractors/03_resolver.md). Merge collapses two entities into one with a grace-period unmerge path.

This file collects the entity record shape (§"Entity") and the merge / unmerge mechanics that drive the full entity lifecycle.

## Entity

### What an entity is

An entity is the **identity** of a referent: the thing a Memory mentions, a Statement is about, or a Relation connects. Two memories that mention `"Priya Patel"` and `"Priya"` should resolve to the same entity if the resolver decides they refer to the same person.

Entities are distinct from:

- **Memories** — raw experience text. Memories *mention* entities; entities are the things being mentioned.
- **Statements** — claims *about* entities (`Statement(subject=priya, predicate=role, object="manager")`). Entities are the subject; statements are the claim.
- **Relations** — edges *between* entities (`Relation(from=bob, to=priya, type=managed_by)`). Entities are the endpoints; relations are the edges.

### Entity record shape

```rust
struct Entity {
    id: EntityId,                       // UUIDv7
    namespace_id: NamespaceId,          // owning tenant; 0 = reserved `brain` system namespace
    space_id: SpaceId,                  // owning space
    session_id: SessionId,              // first-mention provenance only (see below)
    entity_type_id: EntityTypeId,       // interned u32; "Person", "Organization", ...
    canonical_name: String,             // display form, as written
    normalized_name: String,            // the resolution key
    aliases: Vec<String>,               // alternative surface forms; capped at 32
    attributes_blob: Vec<u8>,           // rkyv BTreeMap<String, Value> per the schema
    mention_count: u32,                 // how many mentions have resolved here
    created_at_unix_nanos: u64,
    updated_at_unix_nanos: u64,
    merged_into: Option<EntityId>,      // None for live entities; Some(id) after merge
    embedding_version: u32,
    flags: u32,                         // carries the tombstone bit
}
```

`canonical_name` and `normalized_name` are both stored: the first is what a reader sees, the second is what the exact-match index is keyed on, so normalization never loses the original spelling. The alias cap of 32 is enforced by the CRUD layer, not by the row.

**`session_id` is first-mention provenance only.** Entity identity is session-**agnostic** — the same "Priya" appears across sessions 3 and 7 and is one entity — so this field records the session that first created the row and is never overwritten by a later mention. It is a grouping and filter column, never part of the `(namespace, space)` isolation prefix. Per-utterance session lives on statements and relations, not here.

The `entity_type_id` is interned from the schema's entity-type declarations. The six built-in types (`Person` 1, `Organization` 2, `Project` 3, `Event` 4, `Place` 5, `Concept` 6) are seeded in the system schema; user types are allocated from 7 upward.

**Owner scope (`namespace_id` + `space_id`).** Every entity is owned by exactly one `(namespace, space)` tenant pair, stamped from the caller's authenticated scope at create time (fail-closed by construction). This owner namespace is **distinct** from the qname namespace of `entity_type_id` — a declared type uses its own qualified name, such as `acme:Person`. The reserved `brain` system namespace (id `0`) owns only seeded rows and is never a valid owner of user-written entities.

### Identity

`EntityId` is a UUIDv7 — time-ordered, 128 bits. The id is stable across:

- **Renames**: the `canonical_name` field changes, the id does not.
- **Alias additions**: aliases are added to the list, the id does not change.
- **Attribute updates**: attributes change in place, the id does not change.

`EntityId` changes only via merge (the merged-away entity's id becomes a redirect — see §"Entity merge" below).

**Resolution is per `(namespace, space)`.** The resolver's exact-name, alias, and trigram indexes are all keyed under a leading `(namespace_id, space_id)` scope prefix, so a surface form resolves only against entities the caller's own tenant owns. The same name resolves to **distinct** `EntityId`s under different scopes: `"Priya Patel"` in tenant `acme` and `"Priya Patel"` in tenant `globex` are two separate entities with two separate ids — one tenant's resolution can never reach another's rows.

Exact-space derivation resolves the normalized spelling across the generation's
registered entity types before allocating an identity. A matching spelling
reuses the live identity and records the observed type in the scoped by-type
index. The primary row retains the type that created it. Repeated membership
writes are idempotent. Fuzzy similarity alone cannot attach a different
spelling. A graph write can supply explicit aliases for its entity.

## Entity merge

Mechanics for `merge_entity(survivor, merged, confidence, actor)` — the operation that collapses two entities into one. Wire opcode: `ENTITY_MERGE` (`0x0134`); see [`../04_wire_protocol/08_typed_graph_frames.md`](../04_wire_protocol/08_typed_graph_frames.md) §7 for the wire shape.

This file specifies the **value-type / storage-level** mechanics. The wire shape and per-field validation are over there.

### Mechanics scope

The merge / unmerge code covers every step in §"Mechanics" below: statement, relation and contest re-routing; settlement of doubled relation slots; the class-tag move; the redirect on the merged row; the audit row; event emission. A merge is a redirect, not a fold: the survivor row is left untouched, and nothing is copied from one entity to the other (§"What a merge leaves in place"). A merge is **complete and unmerge-able** the moment its transaction commits.

### Purpose

A merge is the resolver's (or operator's) declaration that two entities refer to the same real-world thing. After merge:

- The **survivor** is the canonical entity. Queries by id or name return it.
- The **merged** entity becomes a redirect — `merged.merged_into = Some(survivor.id)`. A resolved `entity_get` through the merged id follows the redirect (§"Multi-hop merge").
- All statements / relations that referenced the merged entity get re-routed to the survivor.
- Every single-valued relation slot holds at most one current relation. A merge that leaves a slot with two settles it in the same transaction (§"Settling doubled relation slots").

### Inputs

```rust
pub fn merge_entity(
    wtxn: &StatementWriteTransaction,
    survivor: EntityId,
    merged: EntityId,
    confidence: f32,                  // [0.7, 1.0], finite
    reason: String,                   // for audit
    actor: MergeActor,                // Space or System
    authority: MergeAuthority,        // Reviewer or Automatic
    grace_seconds: u64,               // the unmerge window
    now_unix_nanos: u64,              // server clock at op start
) -> Result<MergeOutcome, EntityMergeOpError>;
```

`MergeActor::Space(space_bytes)` for caller-initiated merges (via the `ENTITY_MERGE` opcode). `MergeActor::System` for merges a worker applies — see §"Confidence-banded behavior". The stored row keeps the actor as an `actor_kind` byte plus the actor's space bytes, all-zero for `System`. An `ENTITY_MERGE` request's grace is the 7-day maximum and its reason is at most 512 bytes.

#### Merge authority

`MergeAuthority` states whose decision a merge carries, and decides how a distinct verdict (§"Distinct verdict") applies:

| Authority | Who passes it | Against a judged-distinct pair |
|---|---|---|
| `Reviewer` | a human decision: the `ENTITY_MERGE` edit and space-edit API, `ADMIN_APPROVE_MERGE`, and WAL replay of a merge record | the merge applies and clears the verdict |
| `Automatic` | a worker acting on its own evidence: the ambiguity resolver's similarity auto-promote and its stated-facts acceptance of reference proposals | refused with `JudgedDistinct` before anything is written |

Late resolution of an open entity (§"Open references") merges without passing through this check; it is automatic, and it never reaches a judged-distinct holder because it merges only into holders `candidate_holders` admits.

### Pre-conditions

The merge is rejected (returning a structured error) if any pre-condition fails. The `ENTITY_MERGE` request is checked before any transaction opens; the merge itself checks everything again inside its write transaction.

| Check | Failure mode | Wire error |
|---|---|---|
| `survivor != merged` | self-merge | `INVALID_ARGUMENT` on the request; `ENTITY_MERGE_CONFLICT` inside the merge |
| `confidence` is finite and in `[0.7, 1.0]` | low confidence | `INVALID_ARGUMENT` on the request; `ENTITY_MERGE_CONFLICT` inside the merge |
| `reason` is at most 512 bytes | oversized reason | `INVALID_ARGUMENT` on the request |
| both entities exist in the caller's `(namespace, space)` | one missing, or owned by another scope | `ENTITY_NOT_FOUND` |
| both `entity_type` are equal, unless `merged` has Open standing | cross-type merge of a confirmed entity | `ENTITY_TYPE_MISMATCH` |
| neither is already `merged_into = Some(_)` | double-merge | `ENTITY_MERGE_CONFLICT` |
| neither is tombstoned | merge of tombstoned | `ENTITY_MERGE_CONFLICT` |
| an `Automatic` merge's pair is not judged distinct (§"Distinct verdict") | judged distinct | `ENTITY_MERGE_CONFLICT` (`JudgedDistinct`) |
| the survivor's merged-from set stays within 64 entities and 16 redirect levels | fan-in or depth bound | `ENTITY_MERGE_CONFLICT` |
| the merge reroutes at most 4096 statement records | reroute bound | `ENTITY_MERGE_CONFLICT` |

Two confirmed entities merge only when their types are equal. An open entity (`EntityStanding::Open`) holds the open type until identity arrives, so as `merged` it merges into a survivor of any type: its open-reference keys are retired and the space counts the reference resolved. The judged-distinct check runs before every other pre-condition but the survivor's existence, so a refused merge writes nothing; a `Reviewer` merge skips it and clears the pair's verdict in the same transaction. A merge refused on a bound writes nothing. An `ENTITY_MERGE` request never reaches the in-transaction self-merge and confidence checks, because the request check refuses those first; a merge started elsewhere does reach them — an approved review proposal is applied at the proposal's last re-check confidence (its proposal-time confidence when no re-check has run), and one below 0.7 is refused as `ENTITY_MERGE_CONFLICT`.

### Confidence-banded behavior

The bands distinguish **system-initiated** merges (from the resolver's LLM tier) from **operator-initiated** merges (via the `ENTITY_MERGE` wire opcode):

#### Operator-initiated

When `actor = MergeActor::Space(_)` — the merge came from `ENTITY_MERGE` over the wire — the merge **applies immediately** at any confidence `>= 0.7`. The operator is making an explicit decision; there is no review queue (the operator IS the reviewer). Audit row written, `EntityMerged` event published.

An `ENTITY_MERGE` request with `confidence < 0.7` is refused as `INVALID_ARGUMENT`. A merge applied by any other path is refused below 0.7 as `ENTITY_MERGE_CONFLICT` (§"Pre-conditions").

#### System-initiated (resolver's LLM tier suggests merges)

When `actor = MergeActor::System` — the merge came from an internal worker (the LLM-tier resolver):

- `confidence >= 0.95`: **autonomous merge.** Audit row written; `MERGED` event emitted. Operators see the merge after the fact through the audit query on the admin listener.
- Below that, in the resolver's **partial-match band** `[0.7, 0.78)`: **review required.** No merge is applied. The resolver writes the surface form as a fresh entity *and* enqueues a proposal in `merge_review_queue` linking it to the close candidate, with status `Pending`. The queue is read and decided over the wire by three `ADMIN`-gated verbs: `ADMIN_LIST_MERGE_PROPOSALS` (`0x0170`) returns the caller's Pending proposals, `ADMIN_APPROVE_MERGE` (`0x0171`) applies one — the entity merge and the proposal's terminal stamp land in a single transaction, so a proposal is never marked decided without its merge — and `ADMIN_REJECT_MERGE` (`0x0172`) stamps it `Rejected` and leaves both entities separate; rejecting a `REFERENCE`-tier proposal also records the distinct verdict between its source and candidate (§"Distinct verdict"), in the same transaction. All three are scoped to the caller's `(namespace, space)`: a proposal is listable and decidable only inside the scope the resolver parked it under, and approve and reject each refuse a proposal unknown to that scope and one that is already terminal. **A reader who remembers this section calling the three review handlers unreachable — no wire op, no admin route, the audit log a proposal's only caller-visible trace — should stop treating the operator-facing half as unbuilt.** Body schemas are in [`../04_wire_protocol/09_typed_graph_admin.md`](../04_wire_protocol/09_typed_graph_admin.md) §"Admin frames".
- `confidence < 0.7`: not a merge candidate; the resolver does not surface it.

The `0.78` floor is `[extractors.resolver] embed_threshold`; the band's lower edge is 0.7.

#### The `merge_review_queue` table

```rust
pub const MERGE_REVIEW_QUEUE_TABLE:
    TableDefinition<'static, (u32, [u8; 16], [u8; 16]), MergeReviewProposal>;

pub struct MergeReviewProposal {
    pub namespace_id: u32,            // owning namespace
    pub space_id_bytes: [u8; 16],     // owning space
    pub proposal_id: [u8; 16],
    pub source_entity: [u8; 16],      // the freshly-written surface form
    pub candidate_entity: [u8; 16],   // the close existing entity
    pub confidence: f32,              // cosine at proposal time, in [0, 1]
    pub tier_that_proposed: u8,
    pub proposed_at_unix_nanos: u64,
    pub status: u8,                   // Pending / AutoApplied / Approved / Rejected / Expired / Dismissed
    pub resolved_at_unix_nanos: u64,  // 0 while pending
    pub last_recheck_confidence: f32, // 0.0 until the first sweep visits it
    pub last_recheck_unix_nanos: u64, // 0 until the first sweep visits it
}
```

The two endpoints are `source` and `candidate`, not survivor and merged: which would survive is decided if and when the proposal is promoted. The two `last_recheck_*` fields are what let an operator see *why* a proposal is sticking in `Pending` — the cosine the last sweep computed, and when; `ADMIN_LIST_MERGE_PROPOSALS` returns both on every row, and no audit table carries them. A companion `merge_review_by_status` index makes the pending set a prefix scan.

There is no confidence band field and no priority bucketing.

#### Ambiguity resolver worker

A periodic sweeper walks the pending set and re-scores each proposal: it re-embeds the source entity's canonical name and re-queries the entity HNSW. As the index absorbs new aliases and paraphrases, the cosine between a queued pair shifts, and the worker acts on the new value:

- **Promote** — recomputed cosine clears the auto-apply threshold (default 0.95): it executes the merge and stamps the proposal `AutoApplied`.
- **Reject** — the cosine has dropped below the partial-match floor (default 0.7): the entities diverged, so the proposal is stamped `Rejected` and both stay separate.
- **Expire** — a proposal still `Pending` past `expire_after_secs` (default 30 days) is stamped `Expired`.
- **Accept by data** — a `REFERENCE`-tier proposal is not re-scored and never expires here: it is merged and stamped `AutoApplied` once the data states its pair alike (`stated_alike`: a current claim of each with the same predicate, polarity, modality and object, no memory evidencing both, and neither naming the other as an object); otherwise it stays `Pending` for an operator.

Every merge the worker applies is `MergeAuthority::Automatic`. A promotion whose pair is judged distinct is refused (`JudgedDistinct`) and the proposal is stamped `Rejected`, in the promotion's transaction, so no later tick retries it. A promotion that finds one side already merged (`AlreadyMerged`) is stamped `Rejected` the same way.

A terminal proposal is **stamped, not deleted**; the status index keeps it out of later scans.

Cadence default: hourly, in bounded batches (64 proposals per tick by default). Re-running is safe: an `AutoApplied` or `Rejected` row is filtered out by the pending-status scan, and the merge and the status stamp commit in one transaction.

This worker is what lets a borderline pair resolve without an operator in the loop for every case: it is the path that needs none. The three admin review verbs — `ADMIN_LIST_MERGE_PROPOSALS`, `ADMIN_APPROVE_MERGE` and `ADMIN_REJECT_MERGE` — are the path that puts an operator there, and whichever of the two reaches a `Pending` proposal first is the one that decides it; the status index keeps the terminal row out of the other's scan.

#### Operator-initiated implementation

The operator-initiated path is wired. The handler sets the actor to `MergeActor::Space` from the connection's authenticated scope and applies the merge if the pre-conditions pass. In the same transaction it removes every duplicate-entity merge proposal (the space's `__space_merge_proposals` rows) that names the merged entity on either side.

### Mechanics

Single redb write transaction. All steps below are atomic — either every table sees the change or none do.

```text
1. Load survivor and merged rows.
2. Re-check pre-conditions inside the txn (TOCTOU defense), including the
   fan-in and depth bounds of the survivor's merged-from set.
3. Re-route statements:
       Every statement whose subject is merged: subject = survivor; bump
       version; each chain entry, including a retained entry whose row was
       reclaimed, moves to a key after the chain's current last version.
       Every statement whose object is StatementObject::Entity(merged):
       object = StatementObject::Entity(survivor); no version bump.
       (More than 4096 reroute records refuses the merge before any write.)
   Then re-resolve every re-keyed cell: a single-valued cell that now holds
   a claim of each entity keeps one current value or opens a contest, and
   an open contest of the merged entity's cell moves onto the survivor's.
4. Re-route relations:
       Every relation whose from or to is merged: that endpoint = survivor,
       and the edge-table keys are rewritten. (Both endpoints are in the
       edge key, so a re-route moves the row rather than patching it in
       place.)
   Then settle doubled single-valued slots (see "Settling doubled relation
   slots").
5. Adjust the per-memory entity and person counts of every memory that cites
   the merged entity, so a memory citing both sides counts one entity.
6. Move every class tag of merged onto survivor; the survivor ends with the
   union, merged with none.
7. Set the redirect: merged.merged_into = Some(survivor.id) and the MERGED
   flag. Write both rows back; the survivor row is unchanged.
8. Record merged in the survivor's `entity_merged_from` set.
9. Write the merge audit row to `merge_log`, keyed by an id derived from
   (scope, survivor, merged, instant), and point `active_merge_by_entity`
   at it:
       MergeRecord {
           merge_id_bytes,
           survivor_bytes,
           merged_bytes,
           merged_at_unix_nanos: now,
           grace_period_until_unix_nanos:  // grace converted to nanoseconds, saturating
               now.saturating_add(grace_seconds.saturating_mul(1_000_000_000)),
           confidence,
           reason,                      // at most 512 bytes on an ENTITY_MERGE request
           actor_kind, actor_space_bytes,
           statements_rerouted, relations_rerouted,
           rerouted_statements,         // row reroutes and moved chain keys
           rerouted_relations,          // per-row endpoint diff
           settled_relations,           // relations moved off a doubled slot
           rerouted_contests,           // contest re-key diff
           resettled_cells,             // statement cells the merge re-resolved
           moved_classes,
           finalized: 0,                // 0 = reversible within grace
           unmerged_at_unix_nanos: 0,   // 0 = still merged
           unmerged_by_actor_kind, unmerged_by_space_bytes,
       }
10. Commit redb txn.
11. After an ENTITY_MERGE edit applies: publish an EntityMerged event,
    carrying the merge's confidence and audit id, on the space's
    subscriptions.
```

#### What a merge leaves in place

An entity's names and attributes live on its mentions, each sealed under the writing subject's data key, not on the entity row. So the merge folds nothing:

- **The survivor row is untouched.** It gains no alias, no attribute and no counter. A resolved read of the survivor renders it from its own mentions **and** from those of every entity in its merged-from set: the canonical name stays the survivor's own, every other distinct spelling becomes an alias, the latest readable attribute write across all of those mentions supplies the attributes, and the mention count is the number of distinct memories citing any of them.
- **The merged entity's resolver index rows stay.** Its name still resolves — to its own id, which redirects to the survivor. Removing them would make the old name unresolvable, which is a different operation from merging.
- **No vector is touched.** The merge recomputes, removes and moves no entity embedding.

#### Settling doubled relation slots

A slot is (anchor endpoint, relation type, polarity, modality, open label), the same slot the write path's cardinality check probes; a OneToOne relation occupies two slots. A merge can leave a single-valued slot holding a current relation of each entity. The merge settles every slot that holds a current single-valued relation it rerouted, ranking the slot's current members:

1. a relation in force at the merge instant (no `valid_from`, or `valid_from <= now`) outranks a dated plan;
2. then the later start (`valid_from`, else `extracted_at`);
3. then the later `extracted_at`;
4. then the greater relation id bytes.

Members are taken in rank order, and a member is kept when no kept member shares one of its slots. Every other member is taken off the slot and stays on record: it stops being current, its `superseded_by` names the highest-ranked kept member sharing its slot, and an open `valid_to` closes at that holder's start, never before its own start. When the two name the same target the merge folds them and leaves `valid_to` as it was. Neither confidence nor which entity survives decides the order. The ranking reads only the rows and the merge instant, so a replayed merge settles the same way.

Each settlement is recorded in the audit's `settled_relations` with the row's prior `superseded_by` and `valid_to`. After the merge, a later write to the slot supersedes the holder as on any other write, instead of being refused for cardinality.

### Attribute conflict resolution

A merge has no attribute conflict to resolve. Attributes ride the mention that supplied them, so the merge copies none, keeps no conflict policy and records no conflict; the audit row carries no attribute snapshot. A resolved read of the survivor takes the latest readable attribute write across its own mentions and those of every entity merged into it (§"What a merge leaves in place"), and an unmerge, by removing the merged entity from the survivor's merged-from set, returns each entity's reads to its own mentions' attributes.

### Grace period

The merge is **reversible** during a grace period of 7 days (`DEFAULT_MERGE_GRACE_NANOS`). During the window:

- `ENTITY_UNMERGE` can reverse the merge (see §"Entity unmerge" below).
- The merged entity's row is preserved as it was, apart from the redirect, and the audit row holds every re-route the unmerge reverses.

After the grace period:

- Unmerge is **permanently disallowed**: it is refused with `ENTITY_MERGE_CONFLICT`. Nothing stamps the audit row when the window passes; the refusal reads the grace instant. The audit row's `finalized` byte is set by an unmerge, together with `unmerged_at_unix_nanos`.
- The merged entity's row may be reclaimed once tombstoned, by the standard tombstone-grace-then-reclaim flow.

### Multi-hop merge

A merge survivor that is later merged into a third entity creates a chain:

```
A merged_into B
B merged_into C
```

Queries through `A` need two redirects to reach `C`. The chain is collapsed **at read time only**:

- On a resolved `entity_get(A)`: read A, follow `merged_into` to B, follow to C, and return C's row. Each merge keeps its own audit row, so the trail of both survives.

There is **no physical collapse pass.** Nothing rewrites `A.merged_into` to point at `C` directly, so a long chain costs a hop per link on every resolved read. The read-time walk is the whole mechanism.

### Concurrent merge handling

Per-shard single-writer discipline ([`../08_storage/`](../08_storage/00_purpose.md)) makes concurrent merges on the same shard impossible at the storage layer, and Brain ships single-node, so that is the whole story: both entities, their statements, their relations and the audit row are always on one shard, under one writer.

A multi-shard deployment would need a two-phase commit across the shards holding each entity. That is design for a cluster and **not shipped**; no deployment exercises it.


### Audit retention

The `merge_log` row is kept indefinitely (no automatic deletion). Operators may query and export the audit trail from the admin listener and prune with offline tooling, but Brain doesn't garbage-collect merge audits as part of normal operations.

### What merge must hold

The requirements an implementation of the mechanics above is bound to:

- Every pre-condition holds both as checked by the caller and as re-checked inside the redb transaction. A pre-condition enforced only outside the transaction is not enforced.
- Each confidence band behaves as its band specifies — autonomous, review, or reject — with no band leaking into another at its boundary.
- The survivor row is unchanged by a merge, and a resolved read of the survivor renders from the union of its own and its merged entities' mentions.
- Re-routing covers all four shapes: a statement whose `subject` is the merged entity, one whose `object` is, one where both are, and a relation whose `from` or `to` is.
- A resolved read through a multi-hop merge (A→B, then B→C) reaches the end of the chain.
- Concurrent merges on different shards do not interfere.
- A crash mid-transaction leaves either the whole merge applied or none of it.
- The grace boundary is exact: an unmerge succeeds up to `grace_period_until_unix_nanos` and fails after it.

## Entity unmerge

Mechanics for `unmerge_entity(merged_entity, actor)` — the operation that reverses a recent `merge_entity` (see §"Entity merge" above). Wire opcode: `ENTITY_UNMERGE` (`0x0135`); see [`../04_wire_protocol/08_typed_graph_frames.md`](../04_wire_protocol/08_typed_graph_frames.md) §8 for the wire shape.

### Purpose

Merges are wrong sometimes. The resolver can over-merge ("Priya Patel" and "Priya P." were different people); operators may discover the mistake within days. Unmerge undoes a recent merge by:

- Clearing `merged.merged_into = None` and the MERGED flag.
- Removing `merged` from the survivor's merged-from set, so each entity renders, and counts mentions, from its own mentions again. Nothing is split back: the merge copied no alias, attribute or count, and it removed no resolver index row.
- Returning every claim the merge's cell re-resolution moved to the currency it had.
- Re-routing statements / relations / contests whose audit trail attributes them to the original merged entity, and restoring the relations the merge settled off a doubled slot.
- Returning the merged entity's class tags and the per-memory entity counts.
- Returning the descriptions the merge carried to the survivor.
- Recording review's verdict that the merged entity is not its survivor (§"Distinct verdict").

### Inputs

```rust
pub fn unmerge_entity(
    wtxn: &StatementWriteTransaction,
    merged: EntityId,                 // the entity that was merged (NOT the survivor)
    actor: MergeActor,
    now_unix_nanos: u64,
) -> Result<EntityId, EntityMergeOpError>;   // the survivor
```

The unmerge is keyed by the **merged** entity's id because that's the one the operator wants restored. The survivor is inferred from `merged.merged_into`.

### Pre-conditions

| Check | Failure mode | Wire error |
|---|---|---|
| `merged_entity` exists in the caller's `(namespace, space)` | unknown id, or owned by another scope | `ENTITY_NOT_FOUND` |
| `merged_entity` is not tombstoned | merged entity tombstoned | `ENTITY_MERGE_CONFLICT` |
| `merged_entity.merged_into.is_some()` | never merged | `ENTITY_MERGE_CONFLICT` |
| the current holder — the end of the survivor's redirect chain — is not tombstoned | holder tombstoned | `ENTITY_MERGE_CONFLICT` |
| the active merge audit row for `merged_entity` exists | audit gone | `ENTITY_MERGE_CONFLICT` |
| the audit is neither finalized nor unmerged | already unmerged or finalized | `ENTITY_MERGE_CONFLICT` |
| `now <= audit.grace_period_until_unix_nanos` | grace expired | `ENTITY_MERGE_CONFLICT` |

The tombstone checks run before any audit replay, so a refused unmerge changes nothing. A survivor that was itself merged further is not a refusal: see "Multi-hop unmerge".

### Mechanics

Single redb write transaction.

```text
1. Load the merged row, resolve the current holder (the end of the
   survivor's redirect chain, which is the survivor itself unless it was
   merged further), and load the audit row `active_merge_by_entity` points at.
2. Re-check pre-conditions.
3. Revert each cell re-resolution in audit.resettled_cells, newest first,
   while the claims still sit in the holder's cells.
4. Re-route statements back, against the current holder:
       For each (statement_id, original_subject) in audit.rerouted_statements:
           IF statement.subject == holder.id THEN statement.subject = original_subject
       Same for object. A chain key the merge moved returns to its pre-merge
       key only while the key at the statement's current version still holds
       that statement id. The current version is the row's version when the
       live row still names the holder; a live row that names another subject
       keeps its key. For a kept entry whose row was reclaimed it is the
       merge's new version, or, under a multi-hop unmerge, the later version
       an ancestor merge shifted the key to. A reclaimed tail that has no key,
       or a key a later statement reused, is left where it is.
   Then split each affected supersession chain into subject-local chains:
   a link whose two rows now name different subjects is cut, and a claim of
   the restored entity that was superseded only by a claim of the holder is
   current again.
5. Re-route relations back against the current holder, symmetric to step 4.
   Then restore each settlement in audit.settled_relations, in reverse order
   (see "Settled relations on unmerge").
6. Return each contest in audit.rerouted_contests to the cell it came from.
7. Clear the redirect: merged.merged_into = None and the MERGED flag.
   Write the merged row back, and remove merged from the survivor's
   `entity_merged_from` set.
8. Restore the per-memory entity and person counts, and return the class
   tags: merged gets back every class it held, and the survivor loses each
   class it held only through the merge.
9. Mark the audit as unmerged:
       audit.unmerged_at_unix_nanos = now
       audit.unmerged_by_actor_kind, audit.unmerged_by_space_bytes = actor
       audit.finalized = 1
   and remove the `active_merge_by_entity` entry.
10. Return the descriptions: every description the merge re-anchored from
    merged to the survivor is held, and waited under, scoped to merged
    again; every description merged handed the survivor is released by the
    survivor and returns to merged.
11. Record the distinct verdict between merged and the survivor, and
    between merged and the current holder (see "Distinct verdict").
12. A restored open entity takes the standing its citations support (see
    "Open references"); the keys it waits under again are not settled
    against their holders.
13. Commit redb txn.
14. After an ENTITY_UNMERGE edit applies: publish an EntityUnmerged event,
    whose audit id is nil, on the space's subscriptions.
```

#### Why the audit row drives unmerge

The audit row carries the **complete diff** between pre-merge and post-merge state — every statement, relation and contest re-routed, every relation settled off a doubled slot, every cell re-resolved and every class tag moved. A merge changes nothing else, so there is no alias, attribute or count diff to record. Without the audit row, an unmerge would have to infer the diff from current state, which is impossible when concurrent edits have touched the entities since the merge.

The audit row's `rerouted_statements` / `rerouted_relations` lists store id + original-pointer pairs, `rerouted_statements` also every moved chain key with its pre-merge key, and `settled_relations` every relation the merge took off a doubled slot with its prior `superseded_by` and `valid_to`. The merge transaction builds these lists and the unmerge path reads them.

#### Audit growth

For an entity with 100 statements re-routed, the audit row is ~10 KB. Bounded by the number of references the merged entity had. For most production entities (typical mention_count < 1000), audits are small.

The re-route diffs are **inlined** in the audit row, because a typical mention count is well under a thousand and the row stays far below redb's per-value cap. An `entity_merge_audit_overflow` table is defined for the very-high-degree case and is **reserved** — nothing writes to it yet, so an entity whose diff genuinely exceeded the cap would fail the merge rather than spill.

### Statements / relations added since the merge

Between the merge (`audit.created_at`) and the unmerge (`now`), new statements and relations may have been authored against the survivor. The unmerge does **not** re-route those — they stay with the survivor.

This means after unmerge:

- The merged entity has its original statements + relations (re-routed back).
- The survivor has its original + survivor's own + anything authored since the merge.
- Statements / relations authored during the merge window referencing the merged id implicitly are not affected (no such references exist — the merged id was redirected during the window).

#### Settled relations on unmerge

A relation the merge took off a doubled slot is restored only when it is exactly as the merge left it — not current, not tombstoned, still superseded by the same holder with the same `valid_to` — and its slot is free once the rerouted relations have moved back. It then becomes current again with its prior `superseded_by` and `valid_to`. Otherwise it stays superseded. So a merge then unmerge gives each entity its own current relation back, and a later write that took the survivor's slot during the merge window keeps it: the slot holds exactly that write, and the settled relation stays superseded.

### Multi-hop unmerge

If `merged → survivor → other`:

- The links can be unmerged in either order. Unmerging `merged` while `survivor` is still merged into `other` resolves the current holder by following the redirect chain from `survivor` (to `other`) and reverses the audit's diff against that holder: the rows the audit moved, which now sit under `other`, return to `merged`.
- The holder must not be tombstoned; a tombstoned holder is refused with `ENTITY_MERGE_CONFLICT`.
- When the unmerge restores a symmetric relation endpoint, each merge on the chain from `survivor` up to the holder drops that endpoint from its own audit, so a later unmerge of an outer link does not move it again.

Unmerging the outer link first leaves `merged` still redirected to `survivor`, with its rows under `survivor`; unmerging `merged` afterwards restores the never-merged graph. Either order ends in the same state.

### Re-merging after unmerge

The same `(survivor, merged)` pair can be re-merged after an unmerge. Each merge writes a new audit; the previous one's `unmerged_at` field remains set as historical record.

### What unmerge must hold

- Every pre-condition is enforced.
- The round trip is exact: merge then unmerge restores the pre-merge state.
- Statements and relations authored during the merge window stay with the survivor rather than following the restored entity.
- A multi-hop unmerge reverses against the current holder of the chain, and every unmerge order of a merge chain restores the never-merged graph.
- The grace boundary is exact, as for merge.
- A re-merge after an unmerge is permitted, and writes a fresh audit row.
- A crash mid-transaction leaves either the whole unmerge applied or none of it.
- An audit row's inlined re-route lists round-trip exactly, at the mention counts a real entity reaches.
- After an unmerge, no automatic path merges the restored entity back into its survivor or holder, or proposes the pair for review.

## Distinct verdict

A distinct verdict is review's decision that two entities are not the same referent. It is stored in `entity_distinct` (owner `crate::entity::distinct`) as two rows, one led by each entity, under the pair's `(namespace, space)`.

**Recorded by.**

- An unmerge: between the restored entity and its direct survivor, and between it and the end of the survivor's redirect chain (the current holder) when the two differ.
- Rejecting a `REFERENCE`-tier review proposal (`ADMIN_REJECT_MERGE`): between the proposal's source and candidate.

An entity is never distinct from itself, and recording a pair already judged changes nothing.

**Scope: merge classes.** A merge class is a canonical root plus every entity merged into it, transitively. Two entities are judged distinct when some member of one's class holds a verdict row whose other entity's canonical root is the other's root. So a later reviewer merge of either entity into a third entity carries the separation to the third entity's class without moving any row, and unmerging that merge restores exactly the classes, and the separations, that held before it.

**What it blocks.** Every automatic path:

- an `Automatic` merge of the pair is refused with `JudgedDistinct` before anything is written, and the ambiguity resolver stamps such a proposal `Rejected`;
- `candidate_holders`, the one eligibility decision for late resolution and for every review-proposal producer, leaves every holder judged distinct from the entity out of the candidates; `park_reference_proposal` parks no proposal for such a pair. A key whose only holder is judged distinct leaves an open entity open, on arrival, on restore and on every other path.

**Cleared by** a `Reviewer` merge of the pair, in the merge's transaction: it removes every verdict row linking the two merge classes. Nothing else clears it. Unmerging that merge records only the merged entity against its direct survivor and its current holder; the cleared rows between other members of the two classes are not recorded again.

**Lifetime.** Collecting an entity removes the rows it leads and the rows that name it; a space purge removes every row of the space. A soft FORGET removes neither entity, so a restore finds the verdict where review left it.

**Durability.** An unmerge's verdict is written by `unmerge_entity` itself, so replaying the WAL `EntityUnmerge` record re-records it. A rejection's verdict is not WAL-logged: `RejectMerge` writes no WAL record, and the verdict is durable through the metadata commit of the rejection.

## Open references

An open entity (`EntityStanding::Open`) holds the facts of a referring role no identity resolved yet, and waits in `open_reference_keys` under the keyed, type-free name and description tags its role carried. Identity arrives when a confirmed entity is created, a spelling or description is bound to one, an open entity is confirmed, or two entities merge; the writer then reads only the open entities holding an arriving key, in the same transaction.

**Settling a key.** Automatic resolution considers only live confirmed holders — not merged, not tombstoned — admitted by `candidate_holders` (§"Distinct verdict"):

- exactly one holder: the open entity is merged into it, its keys are retired and the space counts the reference resolved;
- several holders: a `REFERENCE`-tier proposal is parked with each, the open entity is recorded in `open_reference_ambiguity`, and the space counts the ambiguity once;
- more open entities on one key than `MAX_LATE_RESOLUTIONS_PER_KEY`: none is merged, and those found are proposed for review.

While a `REFERENCE` proposal of an open entity is pending, automatic resolution — an arriving key, or a restore settling its keys — does not settle it: review decides. The ambiguity is settled once, when review decides the last pending proposal, or when the open entity is merged, confirmed or discarded first.

**The support decision.** An open entity waits, and is counted open, only while an active memory cites it. `settle_open_support` is the one decision every forget, restore and unmerge applies to a live open entity, reading `citation_support` over the entity and every entity merged into it:

| `CitationSupport` | Meaning | Standing |
|---|---|---|
| `Active` | an active memory cites it | it waits under its keys; keys it begins waiting under again are settled against their current holders (an unmerge settles none) |
| `Restorable` | only archived citations of memories a restore can bring back | discarded: keys retired, pending proposals kept, so a restore counts it open again and ambiguous while a proposal is pending |
| `Unsupported` | nothing live or restorable cites it | discarded and its pending proposals dismissed |

**Proposal dismissal.** `dismiss_proposals` stamps every pending proposal an open entity awaits `Dismissed` — withdrawn without a decision, recording no verdict on the pair — and clears its `open_reference_ambiguity` rows. It runs when the entity is finally discarded, and when it is resolved by any path — a late merge, a merge by hand or a confirmation. A dismissal records no distinct verdict.

## What follows in this section

- [`07_statement.md`](07_statement.md) — the Statement record type lifecycle (Fact / Preference / Event, supersession, contradiction, confidence, evidence)
- [`08_relation.md`](08_relation.md) — the Relation record type lifecycle (cardinality, symmetry, evidence)
- [`../11_extractors/03_resolver.md`](../11_extractors/03_resolver.md) — how surface forms become `EntityId`s
