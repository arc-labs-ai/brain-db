//! Apply functions for memory-shaped phases.
//!
//! Covers: UpsertMemory, UpdateKind, UpdateSession,
//! UpdateEmbedding, and Tombstone(Memory).

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_metadata::extraction::queue::ExtractionQueueError;
use brain_metadata::registry::RegistryError;
use brain_metadata::tables::memory::{
    space_timeline_key, MemoryMetadata, MemoryScopeIndexError, MEMORIES_BY_SPACE_TIMELINE_TABLE,
    MEMORIES_TABLE,
};
use brain_metadata::tables::memory_payload::{self, MemoryKeying};
use redb::{ReadableTable, WriteTransaction};

use super::ApplyError;
use crate::write::{Phase, PhaseAck, TombstoneTarget, Write};

/// Apply [`Phase::UpsertMemory`]. Inserts the memory row + writes the
/// per-space timeline index entry inside the same wtxn.
pub fn apply_upsert_memory(
    wtxn: &WriteTransaction,
    space_keys: &dyn brain_metadata::registry::keys::SpaceKeys,
    subject_keys: &dyn brain_metadata::SubjectDataKeys,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::UpsertMemory {
        id,
        text,
        vector,
        kind,
        salience,
        session_id,
        subject,
        tier,
        created_at_unix_nanos,
        occurred_at_unix_nanos,
        arena_slot,
        embedding_model_fp,
        content_hash,
        deduplicate,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected UpsertMemory"));
    };

    let mut row = MemoryMetadata::new_active(
        *id,
        write.namespace,
        write.space_id,
        *session_id,
        *arena_slot,
        id.version(),
        *subject,
        *tier,
        *kind,
        *embedding_model_fp,
        salience.raw(),
        text.len() as u32,
        *created_at_unix_nanos,
    )
    .with_occurred_at(*occurred_at_unix_nanos);
    // The dedup index digest: a keyed BLAKE3 of the content hash under the
    // `(space, subject)` partition's own MAC key (§4c r1), minted on that
    // partition's first indexed write. A bare content hash would be a
    // membership oracle — anyone who can compute the digest of a guess could
    // test whether that exact text was ever written, and the digest would
    // outlive the key erasure destroys. A partition whose key cannot be
    // reached refuses the write rather than filing a bare digest.
    let dedup_digest = match (*deduplicate, content_hash) {
        (true, Some(ch)) => {
            let mac = brain_metadata::tables::fingerprint::ensure_dedup_mac(
                wtxn,
                Some(subject_keys),
                row.namespace_id,
                write.space_id,
                row.subject(),
            )
            .map_err(|e| ApplyError::Metadata(format!("dedup key: {e}")))?;
            Some(mac.digest(ch))
        }
        _ => None,
    };
    if let Some(digest) = dedup_digest {
        row = row.with_content_hash(digest);
    }
    // Capture the owning namespace before `row` is moved into the table;
    // the timeline key is namespace-prefixed and must match the row.
    let namespace_id = row.namespace_id;

    // The row the text and the artifact bundle seal against. Taken before the
    // row is moved into the table, because the subject it names is what picks
    // the key.
    let row_for_keying = row.clone();

    // Memory row.
    let memory_is_new = {
        let mut memories_t = wtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
        let displaced = memories_t
            .insert(&id.to_be_bytes(), row)
            .map_err(|e| ApplyError::storage("MEMORIES insert", &e))?;
        displaced.is_none()
    };

    // Timeline index. The TemporalEdgeStrategy walks this index in
    // descending-time order to find each new memory's predecessor.
    {
        let mut timeline_t = wtxn
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .map_err(|e| ApplyError::storage("open TIMELINE", &e))?;
        let key = space_timeline_key(
            namespace_id,
            space_id_bytes(write.space_id),
            *created_at_unix_nanos,
            session_id.raw(),
            id.to_be_bytes(),
        );
        timeline_t
            .insert(key.as_slice(), ())
            .map_err(|e| ApplyError::storage("TIMELINE insert", &e))?;
    }

    // The space holds this memory from here until its row is deleted.
    brain_metadata::tables::memory::memory_scope_index_put(
        wtxn,
        namespace_id,
        space_id_bytes(write.space_id),
        id.to_be_bytes(),
    )
    .map_err(|e| match e {
        MemoryScopeIndexError::Storage(e) => ApplyError::storage("MEMORIES_BY_SCOPE insert", &e),
        MemoryScopeIndexError::Table(e) => ApplyError::storage("MEMORIES_BY_SCOPE insert", &e),
    })?;

    // Seal the text under the memory's own subject and couple it to the row
    // inside the same wtxn. RECALL --include-text and the lexical retriever
    // both read here; dropping the write would silently strip text from every
    // recall. A text that cannot be sealed refuses the write rather than
    // landing in the clear: §9a refuses an erasure it cannot honour, and the
    // write side of that rule is the same.
    {
        let keying = MemoryKeying::of_row(
            brain_metadata::RowScope::from_bytes(namespace_id, space_id_bytes(write.space_id)),
            &row_for_keying,
        )
        .map_err(|e| ApplyError::Metadata(format!("memory text keying: {e}")))?;
        memory_payload::put_text_keyed(wtxn, Some(subject_keys), &keying, *id, text.as_bytes())
            .map_err(|e| ApplyError::Metadata(format!("TEXTS insert: {e}")))?;
    }

    // Durable extraction trigger. Enqueue this memory for asynchronous
    // extraction INSIDE the same wtxn as the memory row, so the trigger
    // commits atomically with the memory — a crash or restart can never
    // lose the work. This is the source of truth for "this memory needs
    // extraction"; the writer's flume channel is only a low-latency
    // wakeup hint. `created_at` is the enqueue stamp.
    brain_metadata::extraction_queue_enqueue(wtxn, *id, *created_at_unix_nanos).map_err(
        |e| match e {
            ExtractionQueueError::Storage(e) => ApplyError::storage("extraction_queue enqueue", &e),
            ExtractionQueueError::Table(e) => ApplyError::storage("extraction_queue enqueue", &e),
        },
    )?;

    // Sync outputs of the write, in the SAME wtxn so they commit atomically
    // with the memory row at no extra transaction cost: the embedding into
    // the by-id vector table, and the record + analyzed terms into the
    // durable artifact bundle (MEMORY_INSPECT). The async workers
    // (extractor → graph, HyPE → questions) merge the rest in later.
    {
        let kind_byte = match kind {
            MemoryKind::Episodic => 0,
            MemoryKind::Semantic => 1,
            MemoryKind::Consolidated => 2,
        };
        let record = crate::memory_artifact::sync_record(
            id.to_be_bytes(),
            kind_byte,
            salience.raw(),
            *created_at_unix_nanos,
            occurred_at_unix_nanos.unwrap_or(0),
            vector.len() as u32,
            text.len() as u32,
        );
        let keyword_fields = crate::memory_artifact::analyze_memory_keywords(text);
        let keying = MemoryKeying::of_row(
            brain_metadata::RowScope::from_bytes(namespace_id, space_id_bytes(write.space_id)),
            &row_for_keying,
        )
        .map_err(|e| ApplyError::Metadata(format!("artifact keying: {e}")))?;
        crate::memory_artifact::put_sync_artifact(
            wtxn,
            Some(subject_keys),
            &keying,
            id.to_be_bytes(),
            vector.to_vec(),
            record,
            keyword_fields,
        )
        .map_err(|e| ApplyError::storage("artifact sync write", &e))?;
    }

    // FINGERPRINTS_TABLE entry when the encode opted into dedup. The row
    // keys (space_id, subject, keyed digest) → this memory id, so a later
    // ENCODE of the same text by the same subject in the same space folds
    // onto it without minting a fresh row. Two subjects saying the same
    // thing are two facts and land in two partitions (§4c r1).
    if let Some(digest) = dedup_digest {
        use brain_metadata::tables::fingerprint::{
            fingerprint_key, FingerprintEntry, FINGERPRINTS_TABLE,
        };
        let key = fingerprint_key(write.space_id, row_for_keying.subject(), &digest);
        let entry = FingerprintEntry::new(*id, *created_at_unix_nanos);
        let mut fp_t = wtxn
            .open_table(FINGERPRINTS_TABLE)
            .map_err(|e| ApplyError::storage("open FINGERPRINTS", &e))?;
        fp_t.insert(&key, entry)
            .map_err(|e| ApplyError::storage("FINGERPRINTS insert", &e))?;
    }

    // Space and session rows are created on first sight, and counts rise
    // with the memory in the same transaction as its row. Recovery runs the
    // same upsert for a memory it brings into being.
    brain_metadata::touch_on_write(
        wtxn,
        space_keys,
        namespace_id,
        space_id_bytes(write.space_id),
        &write.space_string,
        session_id.raw(),
        *created_at_unix_nanos,
        memory_is_new,
    )
    .map_err(|e| match e {
        RegistryError::Storage(e) => ApplyError::storage("registry touch", &e),
        RegistryError::Table(e) => ApplyError::storage("registry touch", &e),
        // The space has no key, so nothing in it can be sealed. A write into
        // such a space is refused rather than stored in the clear; a purged
        // space reads the same way, which is the point.
        RegistryError::SpaceKey(e) => {
            ApplyError::Metadata(format!("registry touch: space key: {e}"))
        }
    })?;

    Ok(PhaseAck::UpsertedMemory(*id))
}

/// Apply [`Phase::Tombstone`] when the target is a Memory.
pub fn apply_tombstone_memory(
    wtxn: &WriteTransaction,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::Tombstone {
        target,
        reason: _,
        at_unix_nanos,
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected Tombstone"));
    };
    let TombstoneTarget::Memory { id, mode } = target else {
        return Err(ApplyError::PhaseMisShape("expected Tombstone(Memory)"));
    };

    let mut row = {
        let memories_t = wtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
        let row_guard = memories_t
            .get(&id.to_be_bytes())
            .map_err(|e| ApplyError::storage("MEMORIES get", &e))?;
        let Some(guard) = row_guard else {
            return Err(ApplyError::NotFound {
                what: "memory",
                detail: format!("{id:?}"),
            });
        };
        guard.value()
    };

    // Tenant wall (authoritative, inside the write txn). A MemoryId is an
    // enumerable packed u128, so without this guard any caller holding the
    // FORGET bit could delete rows across every tenant by id. A write retires
    // only a memory its own `(namespace, space)` owns — both halves, because a
    // space id names one space inside one namespace and the same id under
    // another namespace is another tenant's row. A row owned by anyone else is
    // indistinguishable from a missing one: FORGET is lenient, so this reads
    // as NotFound and the handler maps it to a no-op success (no existence
    // leak).
    if !brain_metadata::RowScope::new(write.namespace, write.space_id)
        .owns(row.namespace_id, row.space_id_bytes)
    {
        return Err(ApplyError::NotFound {
            what: "memory",
            detail: format!("{id:?}"),
        });
    }

    // Stamp tombstoned_at + clear the ACTIVE flag. After the grace period,
    // the slot-reclamation worker (brain-workers/src/workers/slot_reclaim.rs)
    // tears down the memory and its artifacts keyed by memory id.
    let was_active = row.flags & brain_metadata::tables::memory::flags::ACTIVE != 0;
    row.tombstoned_at_unix_nanos = Some(*at_unix_nanos);
    row.flags &= !brain_metadata::tables::memory::flags::ACTIVE;

    // Hard forget sets the HARD_FORGOTTEN flag + forgot_at so the state is
    // irreversible and self-describing: the FORGET-revert path checks this
    // bit to refuse resurrecting a memory whose plaintext + artifacts have
    // been purged (invariant #6). This converges the live apply with the
    // recovery replay (crates/brain-metadata apply_forget), which already
    // stamps the same fields, so a crash mid-forget replays identically.
    if matches!(mode, crate::write::phase::TombstoneMode::Hard) {
        row.flags |= brain_metadata::tables::memory::flags::HARD_FORGOTTEN;
        row.forgot_at_unix_nanos = Some(*at_unix_nanos);
    }

    let created_at = row.created_at_unix_nanos;
    let namespace_id = row.namespace_id;
    let space_bytes = row.space_id_bytes;
    let ctx_raw = row.session_id;
    let mid_bytes = row.memory_id_bytes;
    let dedup_hash = row.content_hash;
    let row_subject = row.subject();

    // Persist the tombstone-stamped row.
    {
        let mut memories_t = wtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
        memories_t
            .insert(&id.to_be_bytes(), row)
            .map_err(|e| ApplyError::storage("MEMORIES insert (tombstone)", &e))?;
    }
    if was_active {
        brain_metadata::registry::tombstone_space_memory(wtxn, namespace_id, space_bytes).map_err(
            |e| match e {
                RegistryError::Storage(e) => ApplyError::storage("registry tombstone", &e),
                RegistryError::Table(e) => ApplyError::storage("registry tombstone", &e),
                RegistryError::SpaceKey(e) => ApplyError::Metadata(e.to_string()),
            },
        )?;
    }

    // Remove the timeline-index entry — a tombstoned memory must not
    // surface as a temporal predecessor for future encodes.
    {
        let mut timeline_t = wtxn
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .map_err(|e| ApplyError::storage("open TIMELINE", &e))?;
        let key = space_timeline_key(namespace_id, space_bytes, created_at, ctx_raw, mid_bytes);
        let _ = timeline_t
            .remove(key.as_slice())
            .map_err(|e| ApplyError::storage("TIMELINE remove", &e))?;
    }

    // Evict the fingerprint row in the same wtxn as the tombstone —
    // a re-encode of the same text after FORGET must miss the dedup
    // index, otherwise the new write would silently fold into a
    // dead memory. Only present when the original encode opted in.
    if let Some(digest) = dedup_hash {
        use brain_metadata::tables::fingerprint::{fingerprint_key, FINGERPRINTS_TABLE};
        let mut fp_t = wtxn
            .open_table(FINGERPRINTS_TABLE)
            .map_err(|e| ApplyError::storage("open FINGERPRINTS", &e))?;
        let key = fingerprint_key(brain_core::SpaceId::from(space_bytes), row_subject, &digest);
        let _ = fp_t
            .remove(&key)
            .map_err(|e| ApplyError::storage("FINGERPRINTS remove", &e))?;
    }

    // Hard FORGET is the privacy escape hatch: the spec promises the
    // plaintext is "no longer recoverable from the file" once the OS
    // flushes. The text lives in the metadata (redb) TEXTS_TABLE, so
    // drop that row in the same wtxn as the tombstone — a soft forget
    // keeps it (reclamation handles it after grace), a hard forget
    // purges it now. The arena-side vector (only present for a memory
    // recovered from a prior run — the live encode path never writes the
    // arena) is zeroed live at the shard/storage boundary via
    // `ArenaFile::hard_forget_slot`, which this apply layer cannot reach
    // (it holds only the redb wtxn); the recovery replay re-zeroes it too
    // so the guarantee also holds across a crash before writeback.
    if matches!(mode, crate::write::phase::TombstoneMode::Hard) {
        memory_payload::remove_text(wtxn, *id)
            .map_err(|e| ApplyError::Metadata(format!("TEXTS remove (hard forget): {e}")))?;

        // The derived graph and the stored embedding are recoverable
        // information about the memory, so a hard forget purges the artifact
        // bundle and the by-id vector row in the same wtxn as the text.
        crate::memory_artifact::delete_memory_artifact(wtxn, id.to_be_bytes())
            .map_err(|e| ApplyError::storage("artifact remove (hard forget)", &e))?;
    }

    Ok(PhaseAck::Tombstoned {
        target: *target,
        tombstoned_at_unix_nanos: *at_unix_nanos,
    })
}

/// Apply [`Phase::RestoreMemory`] — reverse a soft `Tombstone(Memory)`.
///
/// Re-sets the ACTIVE flag, clears `tombstoned_at`, re-inserts the
/// timeline-index entry, and restores the dedup fingerprint the forget
/// evicted. Idempotent: restoring an already-active memory is a no-op
/// (`already_active = true`) so a recovery replay after the live commit
/// changes nothing. A hard-forgotten memory is irreversible (invariant
/// #6): the caller validates that before submitting, and apply refuses it
/// defensively so a stray restore can never resurrect purged plaintext.
pub fn apply_restore_memory(
    wtxn: &WriteTransaction,
    phase: &Phase,
    write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::RestoreMemory { id, at_unix_nanos } = phase else {
        return Err(ApplyError::PhaseMisShape("expected RestoreMemory"));
    };
    let _ = at_unix_nanos;

    let mut row = {
        let memories_t = wtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
        let row_guard = memories_t
            .get(&id.to_be_bytes())
            .map_err(|e| ApplyError::storage("MEMORIES get", &e))?;
        let Some(guard) = row_guard else {
            return Err(ApplyError::NotFound {
                what: "memory",
                detail: format!("{id:?}"),
            });
        };
        guard.value()
    };

    // Tenant wall (authoritative, inside the write txn) — the same guard the
    // tombstone apply uses: a write re-activates only a memory its own
    // `(namespace, space)` owns, and a row owned by anyone else reads as
    // NotFound, so restore can never touch another tenant's memory by id.
    if !brain_metadata::RowScope::new(write.namespace, write.space_id)
        .owns(row.namespace_id, row.space_id_bytes)
    {
        return Err(ApplyError::NotFound {
            what: "memory",
            detail: format!("{id:?}"),
        });
    }

    // Hard forget is irreversible; refuse to resurrect a purged memory.
    if row.flags & brain_metadata::tables::memory::flags::HARD_FORGOTTEN != 0 {
        return Err(ApplyError::Invariant(
            "cannot restore a hard-forgotten memory (invariant #6)".to_owned(),
        ));
    }

    // Already active → idempotent no-op (recovery replay after the live
    // commit, or a redundant restore). No mutation, no index churn.
    if row.flags & brain_metadata::tables::memory::flags::ACTIVE != 0 {
        return Ok(PhaseAck::MemoryRestored {
            id: *id,
            already_active: true,
        });
    }

    // Re-activate: set ACTIVE, drop tombstoned_at.
    row.flags |= brain_metadata::tables::memory::flags::ACTIVE;
    row.tombstoned_at_unix_nanos = None;

    let created_at = row.created_at_unix_nanos;
    let namespace_id = row.namespace_id;
    let space_bytes = row.space_id_bytes;
    let ctx_raw = row.session_id;
    let mid_bytes = row.memory_id_bytes;
    let dedup_hash = row.content_hash;
    let row_subject = row.subject();

    // Persist the re-activated row.
    {
        let mut memories_t = wtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
        memories_t
            .insert(&id.to_be_bytes(), row)
            .map_err(|e| ApplyError::storage("MEMORIES insert (restore)", &e))?;
    }
    brain_metadata::registry::restore_space_memory(wtxn, namespace_id, space_bytes).map_err(
        |e| match e {
            RegistryError::Storage(e) => ApplyError::storage("registry restore", &e),
            RegistryError::Table(e) => ApplyError::storage("registry restore", &e),
            RegistryError::SpaceKey(e) => ApplyError::Metadata(e.to_string()),
        },
    )?;

    // Re-insert the timeline-index entry the tombstone removed so the
    // restored memory is once again a temporal predecessor.
    {
        let mut timeline_t = wtxn
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .map_err(|e| ApplyError::storage("open TIMELINE", &e))?;
        let key = space_timeline_key(namespace_id, space_bytes, created_at, ctx_raw, mid_bytes);
        timeline_t
            .insert(key.as_slice(), ())
            .map_err(|e| ApplyError::storage("TIMELINE insert (restore)", &e))?;
    }

    // Restore the dedup fingerprint the forget evicted so a re-encode of
    // the same text once again folds onto this memory. Only present when
    // the original encode opted into content-hash dedup.
    if let Some(digest) = dedup_hash {
        use brain_metadata::tables::fingerprint::{
            fingerprint_key, FingerprintEntry, FINGERPRINTS_TABLE,
        };
        let key = fingerprint_key(brain_core::SpaceId::from(space_bytes), row_subject, &digest);
        let entry = FingerprintEntry::new(*id, created_at);
        let mut fp_t = wtxn
            .open_table(FINGERPRINTS_TABLE)
            .map_err(|e| ApplyError::storage("open FINGERPRINTS", &e))?;
        fp_t.insert(&key, entry)
            .map_err(|e| ApplyError::storage("FINGERPRINTS insert (restore)", &e))?;
    }

    Ok(PhaseAck::MemoryRestored {
        id: *id,
        already_active: false,
    })
}

/// Apply [`Phase::UpdateKind`].
pub fn apply_update_kind(
    wtxn: &WriteTransaction,
    phase: &Phase,
    _write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::UpdateKind { id, new_kind } = phase else {
        return Err(ApplyError::PhaseMisShape("expected UpdateKind"));
    };
    let mut row = load_memory(wtxn, *id)?;
    row.kind = memory_kind_to_u8(*new_kind);
    write_memory(wtxn, *id, row)?;
    Ok(PhaseAck::KindUpdated)
}

/// Apply [`Phase::UpdateSession`].
pub fn apply_update_session(
    wtxn: &WriteTransaction,
    phase: &Phase,
    _write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::UpdateSession { id, new_session_id } = phase else {
        return Err(ApplyError::PhaseMisShape("expected UpdateSession"));
    };
    let mut row = load_memory(wtxn, *id)?;
    let old_session_id = SessionId(row.session_id);
    let old_created = row.created_at_unix_nanos;
    row.session_id = new_session_id.raw();
    write_memory(wtxn, *id, row.clone())?;

    // Update the timeline index — the key includes session_id, so we
    // remove the old entry and insert the new one.
    {
        let mut timeline_t = wtxn
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .map_err(|e| ApplyError::storage("open TIMELINE", &e))?;
        let old_key = space_timeline_key(
            row.namespace_id,
            row.space_id_bytes,
            old_created,
            old_session_id.raw(),
            id.to_be_bytes(),
        );
        let _ = timeline_t
            .remove(old_key.as_slice())
            .map_err(|e| ApplyError::storage("TIMELINE remove (session change)", &e))?;
        let new_key = space_timeline_key(
            row.namespace_id,
            row.space_id_bytes,
            old_created,
            new_session_id.raw(),
            id.to_be_bytes(),
        );
        timeline_t
            .insert(new_key.as_slice(), ())
            .map_err(|e| ApplyError::storage("TIMELINE insert (session change)", &e))?;
    }

    Ok(PhaseAck::ContextUpdated)
}

/// Apply [`Phase::UpdateEmbedding`] — clear the memory row's STALE flag.
///
/// The phase's `new_vector` is not written here. The embedding's durable
/// home is the by-id `MEMORY_VECTORS_TABLE` row, and the writer hands the
/// vector to the HNSW before the wtxn opens; the metadata row carries
/// only the model fingerprint, which a caller changes by re-submitting
/// `UpsertMemory`.
///
/// No production call site: nothing submits a `Phase::UpdateEmbedding`.
pub fn apply_update_embedding(
    wtxn: &WriteTransaction,
    phase: &Phase,
    _write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::UpdateEmbedding { id, new_vector: _ } = phase else {
        return Err(ApplyError::PhaseMisShape("expected UpdateEmbedding"));
    };
    // The metadata row doesn't carry the vector itself; only the model
    // fingerprint, which the caller stamps via a fresh UpsertMemory if
    // they need to change it. For embedding updates we clear the STALE
    // flag (the new vector is fresh by construction).
    let mut row = load_memory(wtxn, *id)?;
    row.flags &= !brain_metadata::tables::memory::flags::STALE;
    write_memory(wtxn, *id, row)?;
    Ok(PhaseAck::EmbeddingUpdated)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn load_memory(wtxn: &WriteTransaction, id: MemoryId) -> Result<MemoryMetadata, ApplyError> {
    let t = wtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
    let row_guard = t
        .get(&id.to_be_bytes())
        .map_err(|e| ApplyError::storage("MEMORIES get", &e))?;
    let Some(guard) = row_guard else {
        return Err(ApplyError::NotFound {
            what: "memory",
            detail: format!("{id:?}"),
        });
    };
    Ok(guard.value())
}

fn write_memory(
    wtxn: &WriteTransaction,
    id: MemoryId,
    row: MemoryMetadata,
) -> Result<(), ApplyError> {
    let mut t = wtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
    t.insert(&id.to_be_bytes(), row)
        .map_err(|e| ApplyError::storage("MEMORIES insert", &e))?;
    Ok(())
}

fn space_id_bytes(a: SpaceId) -> [u8; 16] {
    a.into()
}

fn memory_kind_to_u8(k: MemoryKind) -> u8 {
    match k {
        MemoryKind::Episodic => 0,
        MemoryKind::Semantic => 1,
        MemoryKind::Consolidated => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_embed::VECTOR_DIM;
    use brain_metadata::tables::text::TEXTS_TABLE;
    use brain_metadata::MetadataDb;
    use tempfile::TempDir;

    use crate::write::{Phase, Write, WriteId};

    /// A fixture store with key material attached, because every
    /// per-memory payload is sealed and a keyless store writes none.
    fn open_db() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb"))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        (dir, db)
    }

    fn fixture_phase(id: MemoryId) -> Phase {
        Phase::UpsertMemory {
            id,
            text: "hello world".into(),
            vector: Box::new([0.0_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId(7),
            created_at_unix_nanos: 1_700_000_000_000,
            occurred_at_unix_nanos: None,
            arena_slot: 42,
            embedding_model_fp: [0xAA; 16],
            content_hash: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        }
    }

    fn fresh_write_for(space: SpaceId) -> Write {
        write_in(brain_core::NamespaceId::SYSTEM, space)
    }

    fn write_in(namespace: brain_core::NamespaceId, space: SpaceId) -> Write {
        Write {
            write_id: WriteId::new(),
            space_id: space,
            namespace,
            space_string: String::new(),
            started_at_unix_nanos: 0,
            phases: Vec::new(),
            request_hash: None,
        }
    }

    // -----------------------------------------------------------------
    // Tenant wall: FORGET and RESTORE reach only a memory the write's own
    // `(namespace, space)` owns.
    //
    // The scopes below differ in exactly one half per case, so a wall that
    // consulted only the namespace, only the space, or treated the system
    // namespace or the all-zero space as a wildcard would admit at least one
    // of them. Every owner row is written through the real apply path, so the
    // row's scope is the one the writer stamps rather than a fixture's idea
    // of it.
    // -----------------------------------------------------------------

    /// Tenant A. A real interned namespace, never the system one.
    fn ns_a() -> brain_core::NamespaceId {
        brain_core::NamespaceId::from(5)
    }

    /// Tenant B. The probe that found this hole drove rows into namespaces
    /// 5 and 7 at one space id.
    fn ns_b() -> brain_core::NamespaceId {
        brain_core::NamespaceId::from(7)
    }

    /// The all-zero space: a legitimate owner, not a wildcard.
    fn base_space() -> SpaceId {
        SpaceId::from(brain_metadata::tables::scope::SPACE_BASE)
    }

    fn real_space() -> SpaceId {
        SpaceId::from([0xA1_u8; 16])
    }

    fn seed_active(db: &MetadataDb, id: MemoryId, owner: &Write) {
        let wtxn = db.write_txn().unwrap();
        apply_upsert_memory(
            &wtxn,
            &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            &fixture_phase(id),
            owner,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    fn row_of(db: &MetadataDb, id: MemoryId) -> MemoryMetadata {
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
        t.get(&id.to_be_bytes()).unwrap().unwrap().value()
    }

    fn is_active(db: &MetadataDb, id: MemoryId) -> bool {
        row_of(db, id).flags & brain_metadata::tables::memory::flags::ACTIVE != 0
    }

    type Scope = (brain_core::NamespaceId, SpaceId);

    /// `(name, owner scope, caller scope)` for every scope pair that must be
    /// refused. Each pair differs from its owner in exactly one half.
    fn foreign_cases() -> Vec<(&'static str, Scope, Scope)> {
        vec![
            (
                "another namespace at the same base space",
                (ns_a(), base_space()),
                (ns_b(), base_space()),
            ),
            (
                "another namespace at the same real space",
                (ns_a(), real_space()),
                (ns_b(), real_space()),
            ),
            (
                "the system namespace reaching a tenant row",
                (ns_a(), real_space()),
                (brain_core::NamespaceId::SYSTEM, real_space()),
            ),
            (
                "a tenant reaching a system-namespace row",
                (brain_core::NamespaceId::SYSTEM, real_space()),
                (ns_a(), real_space()),
            ),
            (
                "the base space reaching a real space in its own namespace",
                (ns_a(), real_space()),
                (ns_a(), base_space()),
            ),
            (
                "a real space reaching the base space in its own namespace",
                (ns_a(), base_space()),
                (ns_a(), real_space()),
            ),
        ]
    }

    #[test]
    fn forget_reaches_only_a_memory_the_write_owns() {
        for (name, owner, caller) in foreign_cases() {
            let (_dir, db) = open_db();
            let id = MemoryId::pack(0, 1, 0);
            seed_active(&db, id, &write_in(owner.0, owner.1));

            let wtxn = db.write_txn().unwrap();
            let err =
                apply_tombstone_memory(&wtxn, &soft_tombstone(id), &write_in(caller.0, caller.1))
                    .unwrap_err();
            assert!(
                matches!(err, ApplyError::NotFound { what: "memory", .. }),
                "{name}: expected NotFound, got {err:?}"
            );
            wtxn.commit().unwrap();

            assert!(
                is_active(&db, id),
                "{name}: a refused FORGET must leave the memory active"
            );
        }
    }

    #[test]
    fn restore_reaches_only_a_memory_the_write_owns() {
        for (name, owner, caller) in foreign_cases() {
            let (_dir, db) = open_db();
            let id = MemoryId::pack(0, 1, 0);
            let owner_write = write_in(owner.0, owner.1);
            seed_active(&db, id, &owner_write);
            {
                let wtxn = db.write_txn().unwrap();
                apply_tombstone_memory(&wtxn, &soft_tombstone(id), &owner_write).unwrap();
                wtxn.commit().unwrap();
            }
            assert!(!is_active(&db, id), "{name}: fixture must be tombstoned");

            let wtxn = db.write_txn().unwrap();
            let err = apply_restore_memory(&wtxn, &restore(id), &write_in(caller.0, caller.1))
                .unwrap_err();
            assert!(
                matches!(err, ApplyError::NotFound { what: "memory", .. }),
                "{name}: expected NotFound, got {err:?}"
            );
            wtxn.commit().unwrap();

            assert!(
                !is_active(&db, id),
                "{name}: a refused RESTORE must leave the memory tombstoned"
            );
        }
    }

    /// The owner still gets through, at the base space and at a real one —
    /// so the wall above is an ownership test, not a blanket refusal.
    #[test]
    fn the_owning_scope_can_forget_and_restore_its_own_memory() {
        for (name, scope) in [
            ("base space", (ns_a(), base_space())),
            ("real space", (ns_a(), real_space())),
            (
                "system namespace",
                (brain_core::NamespaceId::SYSTEM, real_space()),
            ),
        ] {
            let (_dir, db) = open_db();
            let id = MemoryId::pack(0, 1, 0);
            let owner = write_in(scope.0, scope.1);
            seed_active(&db, id, &owner);

            {
                let wtxn = db.write_txn().unwrap();
                apply_tombstone_memory(&wtxn, &soft_tombstone(id), &owner)
                    .unwrap_or_else(|e| panic!("{name}: owner's FORGET refused: {e:?}"));
                wtxn.commit().unwrap();
            }
            assert!(!is_active(&db, id), "{name}: owner's FORGET must land");

            {
                let wtxn = db.write_txn().unwrap();
                apply_restore_memory(&wtxn, &restore(id), &owner)
                    .unwrap_or_else(|e| panic!("{name}: owner's RESTORE refused: {e:?}"));
                wtxn.commit().unwrap();
            }
            assert!(is_active(&db, id), "{name}: owner's RESTORE must land");
        }
    }

    /// A refusal tells a caller exactly what an id that was never written
    /// tells it — same error, same detail — so FORGET and RESTORE cannot be
    /// used to enumerate another tenant's memory ids.
    #[test]
    fn a_refused_forget_or_restore_is_the_answer_an_absent_memory_gets() {
        // One id, two stores: in the first it names tenant A's memory, in
        // the second it names nothing. Tenant B asks about it in both, and
        // the two answers must be indistinguishable down to the detail
        // string — otherwise the refusal is an existence oracle.
        let id = MemoryId::pack(0, 1, 0);
        let caller = write_in(ns_b(), base_space());

        let (_dir_owned, owned) = open_db();
        seed_active(&owned, id, &write_in(ns_a(), base_space()));
        let (_dir_empty, empty) = open_db();

        for (what, on_owned, on_empty) in [
            (
                "FORGET",
                {
                    let wtxn = owned.write_txn().unwrap();
                    format!(
                        "{:?}",
                        apply_tombstone_memory(&wtxn, &soft_tombstone(id), &caller).unwrap_err()
                    )
                },
                {
                    let wtxn = empty.write_txn().unwrap();
                    format!(
                        "{:?}",
                        apply_tombstone_memory(&wtxn, &soft_tombstone(id), &caller).unwrap_err()
                    )
                },
            ),
            (
                "RESTORE",
                {
                    let wtxn = owned.write_txn().unwrap();
                    format!(
                        "{:?}",
                        apply_restore_memory(&wtxn, &restore(id), &caller).unwrap_err()
                    )
                },
                {
                    let wtxn = empty.write_txn().unwrap();
                    format!(
                        "{:?}",
                        apply_restore_memory(&wtxn, &restore(id), &caller).unwrap_err()
                    )
                },
            ),
        ] {
            assert_eq!(
                on_owned, on_empty,
                "{what} distinguishes another tenant's memory from an absent one"
            );
        }
    }

    /// The embedding a write carries must come back out of the apply path
    /// bit-for-bit, read the way recall reads it (`get_artifact_vector`), and
    /// the artifact bundle must not hold a second copy of it.
    #[test]
    fn upsert_memory_vector_round_trips_through_the_vector_table() {
        use brain_protocol::envelope::response::EncodeStageArtifact;

        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);

        // A vector with a distinct value in every lane, so a transposed,
        // truncated or zeroed decode cannot pass.
        let mut vector = [0.0_f32; VECTOR_DIM];
        for (i, slot) in vector.iter_mut().enumerate() {
            *slot = ((i % 11) as f32).mul_add(0.125, -0.5);
        }

        let mut phase = fixture_phase(id);
        if let Phase::UpsertMemory { vector: v, .. } = &mut phase {
            **v = vector;
        }

        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &phase,
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        let got =
            crate::memory_artifact::get_artifact_vector(&rtxn, db.subject_keys(), id.to_be_bytes())
                .expect("the vector opens")
                .expect("vector resolves by id");
        assert_eq!(got, vector, "every float survives the write path");

        let bundle: EncodeStageArtifact = brain_metadata::ArtifactReader::open(
            &rtxn,
            db.subject_keys(),
            brain_metadata::RowScope::from_bytes(
                brain_core::NamespaceId::SYSTEM.raw(),
                space_id_bytes(space),
            ),
        )
        .unwrap()
        .get(id)
        .unwrap()
        .map(|b| serde_json::from_slice(&b).unwrap())
        .expect("bundle present");
        assert!(
            bundle.vector.is_empty(),
            "the embedding has one home, and it is not the bundle"
        );
        assert!(bundle.record.is_some(), "the record is still bundled");
    }

    #[test]
    fn upsert_memory_writes_row_and_timeline() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let phase = fixture_phase(id);
        let write = fresh_write_for(space);

        {
            let wtxn = db.write_txn().unwrap();
            let ack = apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &phase,
                &write,
            )
            .unwrap();
            assert!(matches!(ack, PhaseAck::UpsertedMemory(m) if m == id));
            wtxn.commit().unwrap();
        }

        // Memory row exists with the expected fields.
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = t.get(&id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.memory_id(), id);
        assert_eq!(row.space_id(), space);
        assert_eq!(row.session(), SessionId(7));
        assert_eq!(row.created_at_unix_nanos, 1_700_000_000_000);
        assert!(row.flags & brain_metadata::tables::memory::flags::ACTIVE != 0);

        // Timeline index has the entry.
        let timeline_t = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
        let key = space_timeline_key(
            brain_core::NamespaceId::SYSTEM.raw(),
            space_id_bytes(space),
            1_700_000_000_000,
            7,
            id.to_be_bytes(),
        );
        assert!(timeline_t.get(key.as_slice()).unwrap().is_some());
    }

    /// Every live memory names its owning space until the memory row is deleted.
    #[test]
    fn upsert_memory_records_the_space_membership() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);
        let wtxn = db.write_txn().unwrap();
        apply_upsert_memory(
            &wtxn,
            &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            &fixture_phase(id),
            &write,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        let table = rtxn
            .open_table(brain_metadata::tables::memory::MEMORIES_BY_SCOPE_TABLE)
            .unwrap();
        assert!(table
            .get(&(
                brain_core::NamespaceId::SYSTEM.raw(),
                space_id_bytes(space),
                id.to_be_bytes()
            ))
            .unwrap()
            .is_some());
    }

    /// A soft forget leaves the space holding the memory, so an erase of the
    /// space takes its metadata row and its plaintext.
    #[test]
    fn a_live_soft_forget_leaves_the_memory_erasable_with_its_space() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);
        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(id),
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = db.write_txn().unwrap();
            apply_tombstone_memory(
                &wtxn,
                &Phase::Tombstone {
                    target: TombstoneTarget::Memory {
                        id,
                        mode: crate::write::phase::TombstoneMode::Soft,
                    },
                    reason: 1,
                    at_unix_nanos: 1_700_000_001_000,
                },
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = db.write_txn().unwrap();
        let report = brain_metadata::space_delete_registry(
            &wtxn,
            db.aids(),
            &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
            None,
            brain_core::NamespaceId::SYSTEM.raw(),
            space_id_bytes(space),
            0,
        )
        .unwrap();
        assert!(report.existed);
        assert_eq!(report.memories, 1);
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none());
    }

    /// Invariant guard: the timeline index key and the memory row must agree
    /// on `created_at_unix_nanos` (and every other key component). If they
    /// diverge — e.g. a future refactor reads the clock twice, once for the
    /// row and once for the key — a resume cursor reconstructed from a row's
    /// fields would miss the real key and MEMORY_LIST descending pagination
    /// would re-emit boundary rows. This asserts the key derived from the
    /// stored row is exactly the key that was written.
    #[test]
    fn upsert_memory_index_key_matches_row_fields() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);

        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(id),
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        let row = rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();

        // Reconstruct the key purely from the row (as the MEMORY_LIST cursor
        // does) and require the real stored index entry to sit at that key.
        let derived = space_timeline_key(
            row.namespace_id,
            row.space_id_bytes,
            row.created_at_unix_nanos,
            row.session_id,
            row.memory_id_bytes,
        );
        let timeline_t = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
        assert!(
            timeline_t.get(derived.as_slice()).unwrap().is_some(),
            "index key derived from the row must equal the stored key \
             (row and key must share one created_at)",
        );
    }

    #[test]
    fn tombstone_memory_clears_active_flag_and_timeline() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);

        // Set up: upsert first.
        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(id),
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        // Tombstone.
        let tombstone_phase = Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id,
                mode: crate::write::phase::TombstoneMode::Soft,
            },
            reason: 1,
            at_unix_nanos: 1_700_000_001_000,
        };
        {
            let wtxn = db.write_txn().unwrap();
            let ack = apply_tombstone_memory(&wtxn, &tombstone_phase, &write).unwrap();
            assert!(matches!(ack, PhaseAck::Tombstoned { .. }));
            wtxn.commit().unwrap();
        }

        // Row still exists but inactive + tombstoned_at stamped.
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = t.get(&id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.flags & brain_metadata::tables::memory::flags::ACTIVE, 0);
        assert_eq!(row.tombstoned_at_unix_nanos, Some(1_700_000_001_000));

        // Timeline entry gone.
        let timeline_t = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
        let key = space_timeline_key(
            brain_core::NamespaceId::SYSTEM.raw(),
            space_id_bytes(space),
            1_700_000_000_000,
            7,
            id.to_be_bytes(),
        );
        assert!(timeline_t.get(key.as_slice()).unwrap().is_none());
    }

    /// The dedup fingerprint index is partitioned per space, so forgetting a
    /// memory in one space cannot unindex an identical-content memory in another.
    #[test]
    fn forget_evicts_only_the_matching_space_fingerprint() {
        use crate::write::phase::TombstoneMode;
        use brain_core::{MemoryId, MemoryKind, SessionId};
        use brain_metadata::tables::fingerprint::{
            content_hash, fingerprint_key, FingerprintEntry, FINGERPRINTS_TABLE,
        };
        use brain_metadata::tables::memory::MemoryMetadata;
        use uuid::Uuid;

        for mode in [TombstoneMode::Soft, TombstoneMode::Hard] {
            let (_dir, db) = open_db();
            let space_a = SpaceId(Uuid::from_bytes([1u8; 16]));
            let space_b = SpaceId(Uuid::from_bytes([2u8; 16]));
            let ctx = SessionId(7);
            let hash = content_hash("identical text stored under two spaces");

            let mem_a = MemoryMetadata::new_active(
                MemoryId::pack(0, 100, 1),
                brain_core::NamespaceId::SYSTEM,
                space_a,
                ctx,
                100,
                1,
                None,
                brain_core::TrustTier::Observed,
                MemoryKind::Episodic,
                [0u8; 16],
                1.0,
                8,
                1,
            )
            .with_content_hash(hash);
            let mem_b = MemoryMetadata::new_active(
                MemoryId::pack(0, 200, 1),
                brain_core::NamespaceId::SYSTEM,
                space_b,
                ctx,
                200,
                1,
                None,
                brain_core::TrustTier::Observed,
                MemoryKind::Episodic,
                [0u8; 16],
                1.0,
                8,
                1,
            )
            .with_content_hash(hash);

            let key_a = fingerprint_key(space_a, None, &hash);
            let key_b = fingerprint_key(space_b, None, &hash);

            {
                let wtxn = db.write_txn().unwrap();
                {
                    let mut mt = wtxn.open_table(MEMORIES_TABLE).unwrap();
                    mt.insert(&mem_a.memory_id_bytes, &mem_a).unwrap();
                    mt.insert(&mem_b.memory_id_bytes, &mem_b).unwrap();
                    let mut fp = wtxn.open_table(FINGERPRINTS_TABLE).unwrap();
                    fp.insert(&key_a, &FingerprintEntry::new(mem_a.memory_id(), 1))
                        .unwrap();
                    fp.insert(&key_b, &FingerprintEntry::new(mem_b.memory_id(), 1))
                        .unwrap();
                }
                wtxn.commit().unwrap();
            }

            let mut write = fresh_write_for(space_a);
            let phase = Phase::Tombstone {
                target: TombstoneTarget::Memory {
                    id: mem_a.memory_id(),
                    mode,
                },
                reason: 1,
                at_unix_nanos: 1_700_000_001_000,
            };
            write.phases.push(phase.clone());
            {
                let wtxn = db.write_txn().unwrap();
                apply_tombstone_memory(&wtxn, &phase, &write).unwrap();
                wtxn.commit().unwrap();
            }

            let rtxn = db.read_txn().unwrap();
            let fp = rtxn.open_table(FINGERPRINTS_TABLE).unwrap();
            assert!(
                fp.get(&key_a).unwrap().is_none(),
                "forgotten space's fingerprint must be evicted"
            );
            assert!(
                fp.get(&key_b).unwrap().is_some(),
                "other space's same-hash fingerprint must survive"
            );
        }
    }

    #[test]
    fn hard_forget_purges_text_row_soft_keeps_it() {
        let (_dir, db) = open_db();
        let space = SpaceId::new();
        let write = fresh_write_for(space);
        let soft_id = MemoryId::pack(0, 1, 0);
        let hard_id = MemoryId::pack(0, 2, 0);

        // Upsert both — fixture text is "hello world".
        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(soft_id),
                &write,
            )
            .unwrap();
            let mut hard_phase = fixture_phase(hard_id);
            if let Phase::UpsertMemory { id, .. } = &mut hard_phase {
                *id = hard_id;
            }
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &hard_phase,
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let tombstone = |id, mode| Phase::Tombstone {
            target: TombstoneTarget::Memory { id, mode },
            reason: 1,
            at_unix_nanos: 1_700_000_001_000,
        };
        {
            let wtxn = db.write_txn().unwrap();
            apply_tombstone_memory(
                &wtxn,
                &tombstone(soft_id, crate::write::phase::TombstoneMode::Soft),
                &write,
            )
            .unwrap();
            apply_tombstone_memory(
                &wtxn,
                &tombstone(hard_id, crate::write::phase::TombstoneMode::Hard),
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        let texts = rtxn.open_table(TEXTS_TABLE).unwrap();
        assert!(
            texts.get(&soft_id.to_be_bytes()).unwrap().is_some(),
            "soft forget must retain the plaintext text row"
        );
        assert!(
            texts.get(&hard_id.to_be_bytes()).unwrap().is_none(),
            "hard forget must purge the plaintext text row"
        );
    }

    /// Hard forget must leave no plaintext-derived embedding at rest in
    /// redb: the write-time embedding must be gone (invariant #6). Soft
    /// forget keeps it until grace.
    #[test]
    fn hard_forget_purges_artifact_vector_soft_keeps_it() {
        let (_dir, db) = open_db();
        let space = SpaceId::new();
        let write = fresh_write_for(space);
        let soft_id = MemoryId::pack(0, 1, 0);
        let hard_id = MemoryId::pack(0, 2, 0);

        // Upsert both with a recognizably non-zero embedding.
        let mut nonzero = Box::new([0.0_f32; VECTOR_DIM]);
        for (i, x) in nonzero.iter_mut().enumerate() {
            *x = (i as f32) * 0.001 + 0.5;
        }
        {
            let wtxn = db.write_txn().unwrap();
            for id in [soft_id, hard_id] {
                let mut p = fixture_phase(id);
                if let Phase::UpsertMemory {
                    id: pid, vector, ..
                } = &mut p
                {
                    *pid = id;
                    *vector = nonzero.clone();
                }
                apply_upsert_memory(
                    &wtxn,
                    &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                    &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                    &p,
                    &write,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        // Both artifact vectors present pre-forget.
        {
            let rtxn = db.read_txn().unwrap();
            assert!(crate::memory_artifact::get_artifact_vector(
                &rtxn,
                db.subject_keys(),
                soft_id.to_be_bytes()
            )
            .expect("the vector opens")
            .is_some());
            assert!(crate::memory_artifact::get_artifact_vector(
                &rtxn,
                db.subject_keys(),
                hard_id.to_be_bytes()
            )
            .expect("the vector opens")
            .is_some());
        }

        let tombstone = |id, mode| Phase::Tombstone {
            target: TombstoneTarget::Memory { id, mode },
            reason: 1,
            at_unix_nanos: 1_700_000_001_000,
        };
        {
            let wtxn = db.write_txn().unwrap();
            apply_tombstone_memory(
                &wtxn,
                &tombstone(soft_id, crate::write::phase::TombstoneMode::Soft),
                &write,
            )
            .unwrap();
            apply_tombstone_memory(
                &wtxn,
                &tombstone(hard_id, crate::write::phase::TombstoneMode::Hard),
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        assert!(
            crate::memory_artifact::get_artifact_vector(
                &rtxn,
                db.subject_keys(),
                soft_id.to_be_bytes()
            )
            .expect("the vector opens")
            .is_some(),
            "soft forget must retain the artifact embedding until grace"
        );
        assert!(
            crate::memory_artifact::get_artifact_vector(
                &rtxn,
                db.subject_keys(),
                hard_id.to_be_bytes()
            )
            .expect("the vector read does not fault")
            .is_none(),
            "hard forget must purge the artifact embedding at rest"
        );
    }

    #[test]
    fn update_kind_persists() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);
        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(id),
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let phase = Phase::UpdateKind {
            id,
            new_kind: MemoryKind::Semantic,
        };
        {
            let wtxn = db.write_txn().unwrap();
            apply_update_kind(&wtxn, &phase, &write).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = t.get(&id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.kind, 1); // Semantic
    }

    #[test]
    fn tombstone_missing_memory_returns_not_found() {
        let (_dir, db) = open_db();
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id: MemoryId::pack(0, 999, 0),
                mode: crate::write::phase::TombstoneMode::Soft,
            },
            reason: 1,
            at_unix_nanos: 0,
        };
        let wtxn = db.write_txn().unwrap();
        let err = apply_tombstone_memory(&wtxn, &phase, &fresh_write_for(SpaceId::default()))
            .unwrap_err();
        assert!(matches!(err, ApplyError::NotFound { what: "memory", .. }));
    }

    /// Tenant B tombstoning tenant A's MemoryId must NOT touch A's row: the
    /// apply tenant-wall reads a foreign-space row as NotFound (FORGET's
    /// lenient no-op), while A's own tombstone still works.
    #[test]
    fn tombstone_refuses_cross_tenant_memory() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space_a = SpaceId::new();
        let space_b = SpaceId::new();
        let write_a = fresh_write_for(space_a);

        // A writes the memory.
        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(id),
                &write_a,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let tombstone = Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id,
                mode: crate::write::phase::TombstoneMode::Soft,
            },
            reason: 1,
            at_unix_nanos: 1_700_000_001_000,
        };

        // B tries to forget A's id — rejected as NotFound, no mutation.
        {
            let wtxn = db.write_txn().unwrap();
            let err =
                apply_tombstone_memory(&wtxn, &tombstone, &fresh_write_for(space_b)).unwrap_err();
            assert!(matches!(err, ApplyError::NotFound { what: "memory", .. }));
            wtxn.commit().unwrap();
        }
        {
            let rtxn = db.read_txn().unwrap();
            let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
            let row = t.get(&id.to_be_bytes()).unwrap().unwrap().value();
            assert!(
                row.flags & brain_metadata::tables::memory::flags::ACTIVE != 0,
                "cross-tenant FORGET must leave A's row ACTIVE"
            );
            assert_eq!(row.tombstoned_at_unix_nanos, None);
        }

        // A's own FORGET works.
        {
            let wtxn = db.write_txn().unwrap();
            apply_tombstone_memory(&wtxn, &tombstone, &write_a).unwrap();
            wtxn.commit().unwrap();
        }
        {
            let rtxn = db.read_txn().unwrap();
            let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
            let row = t.get(&id.to_be_bytes()).unwrap().unwrap().value();
            assert_eq!(row.flags & brain_metadata::tables::memory::flags::ACTIVE, 0);
            assert_eq!(row.tombstoned_at_unix_nanos, Some(1_700_000_001_000));
        }
    }

    fn soft_tombstone(id: MemoryId) -> Phase {
        Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id,
                mode: crate::write::phase::TombstoneMode::Soft,
            },
            reason: 1,
            at_unix_nanos: 1_700_000_001_000,
        }
    }

    fn restore(id: MemoryId) -> Phase {
        Phase::RestoreMemory {
            id,
            at_unix_nanos: 1_700_000_002_000,
        }
    }

    #[test]
    fn forget_and_restore_move_space_counts_only_when_active_changes() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);
        let counts = || {
            let rtxn = db.read_txn().unwrap();
            let meta =
                brain_metadata::space_get(&rtxn, write.namespace.raw(), space_id_bytes(space))
                    .unwrap()
                    .unwrap();
            (meta.memory_count, meta.tombstone_count, meta.rows_scanned())
        };
        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(id),
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        assert_eq!(counts(), (1, 0, 1));

        for _ in 0..2 {
            let wtxn = db.write_txn().unwrap();
            apply_tombstone_memory(&wtxn, &soft_tombstone(id), &write).unwrap();
            wtxn.commit().unwrap();
            assert_eq!(counts(), (0, 1, 1));
        }
        for _ in 0..2 {
            let wtxn = db.write_txn().unwrap();
            apply_restore_memory(&wtxn, &restore(id), &write).unwrap();
            wtxn.commit().unwrap();
            assert_eq!(counts(), (1, 0, 1));
        }
    }

    #[test]
    fn restore_reactivates_soft_tombstoned_memory() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);

        // Upsert + soft-forget.
        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(id),
                &write,
            )
            .unwrap();
            apply_tombstone_memory(&wtxn, &soft_tombstone(id), &write).unwrap();
            wtxn.commit().unwrap();
        }
        // Confirm tombstoned + timeline gone.
        {
            let rtxn = db.read_txn().unwrap();
            let row = rtxn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            assert_eq!(row.flags & brain_metadata::tables::memory::flags::ACTIVE, 0);
        }

        // Restore.
        {
            let wtxn = db.write_txn().unwrap();
            let ack = apply_restore_memory(&wtxn, &restore(id), &write).unwrap();
            assert!(matches!(
                ack,
                PhaseAck::MemoryRestored {
                    already_active: false,
                    ..
                }
            ));
            wtxn.commit().unwrap();
        }

        // ACTIVE re-set, tombstoned_at cleared, timeline entry back.
        let rtxn = db.read_txn().unwrap();
        let row = rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert!(row.flags & brain_metadata::tables::memory::flags::ACTIVE != 0);
        assert_eq!(row.tombstoned_at_unix_nanos, None);
        let timeline_t = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
        let key = space_timeline_key(
            brain_core::NamespaceId::SYSTEM.raw(),
            space_id_bytes(space),
            row.created_at_unix_nanos,
            row.session_id,
            id.to_be_bytes(),
        );
        assert!(timeline_t.get(key.as_slice()).unwrap().is_some());
    }

    #[test]
    fn restore_already_active_is_idempotent_noop() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);
        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(id),
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        // Restore of a never-tombstoned memory: no-op success.
        let wtxn = db.write_txn().unwrap();
        let ack = apply_restore_memory(&wtxn, &restore(id), &write).unwrap();
        assert!(matches!(
            ack,
            PhaseAck::MemoryRestored {
                already_active: true,
                ..
            }
        ));
        wtxn.commit().unwrap();
    }

    #[test]
    fn restore_refuses_hard_forgotten() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);
        let hard = Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id,
                mode: crate::write::phase::TombstoneMode::Hard,
            },
            reason: 1,
            at_unix_nanos: 1_700_000_001_000,
        };
        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(id),
                &write,
            )
            .unwrap();
            apply_tombstone_memory(&wtxn, &hard, &write).unwrap();
            wtxn.commit().unwrap();
        }
        // The hard tombstone stamped HARD_FORGOTTEN; restore must refuse.
        let wtxn = db.write_txn().unwrap();
        let err = apply_restore_memory(&wtxn, &restore(id), &write).unwrap_err();
        assert!(matches!(err, ApplyError::Invariant(_)));
    }

    #[test]
    fn restore_missing_memory_not_found() {
        let (_dir, db) = open_db();
        let write = fresh_write_for(SpaceId::default());
        let wtxn = db.write_txn().unwrap();
        let err =
            apply_restore_memory(&wtxn, &restore(MemoryId::pack(0, 999, 0)), &write).unwrap_err();
        assert!(matches!(err, ApplyError::NotFound { what: "memory", .. }));
    }

    #[test]
    fn restore_refuses_cross_tenant() {
        let (_dir, db) = open_db();
        let id = MemoryId::pack(0, 1, 0);
        let space_a = SpaceId::new();
        let space_b = SpaceId::new();
        let write_a = fresh_write_for(space_a);
        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                &brain_metadata::registry::keys::InMemorySpaceKeys::new(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &fixture_phase(id),
                &write_a,
            )
            .unwrap();
            apply_tombstone_memory(&wtxn, &soft_tombstone(id), &write_a).unwrap();
            wtxn.commit().unwrap();
        }
        // B tries to restore A's id — reads as NotFound (tenant wall).
        let wtxn = db.write_txn().unwrap();
        let err = apply_restore_memory(&wtxn, &restore(id), &fresh_write_for(space_b)).unwrap_err();
        assert!(matches!(err, ApplyError::NotFound { what: "memory", .. }));
    }

    /// A WAL replay of an ENCODE whose memory the store already holds leaves the
    /// memory listed once and its space counting one. A record replays on every
    /// boot after a crash; replaying it is not a second write.
    #[test]
    fn replayed_encode_adds_no_second_timeline_entry_and_no_second_count() {
        use brain_storage::recovery::MetadataSink;

        let space_keys =
            std::sync::Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new());
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb"))
            .unwrap()
            .with_space_keys(space_keys.clone())
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        let id = MemoryId::pack(0, 1, 0);
        let space = SpaceId::new();
        let write = fresh_write_for(space);
        let phase = fixture_phase(id);

        {
            let wtxn = db.write_txn().unwrap();
            apply_upsert_memory(
                &wtxn,
                space_keys.as_ref(),
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &phase,
                &write,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
        let payload = crate::writer::wal_map::phase_to_wal_payload(&phase, &write, Some(&keys))
            .expect("UpsertMemory maps to a WAL payload")
            .expect("UpsertMemory maps to a WAL payload");
        db.apply(1, 1_700_000_000_000 + 4_200_000, &payload)
            .expect("replaying an ENCODE the store already holds");

        let rtxn = db.read_txn().unwrap();
        let timeline = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
        assert_eq!(
            timeline.iter().unwrap().count(),
            1,
            "the memory is listed once, however many times its record replays"
        );
        let spaces = rtxn
            .open_table(brain_metadata::tables::space::SPACES_TABLE)
            .unwrap();
        let meta = spaces
            .get(&brain_metadata::tables::space::space_key(
                brain_core::NamespaceId::SYSTEM.raw(),
                space_id_bytes(space),
            ))
            .unwrap()
            .expect("the write registered its space")
            .value();
        assert_eq!(
            meta.memory_count, 1,
            "the space counts one memory, however many times its record replays"
        );
    }
}
