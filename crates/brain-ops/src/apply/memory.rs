//! Apply functions for memory-shaped phases.
//!
//! Covers: UpsertMemory, UpdateKind, and UpdateSession.

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_metadata::extraction::queue::ExtractionQueueError;
use brain_metadata::registry::RegistryError;
use brain_metadata::space_stats::{record_transition, StatsBudget, StatsImage};
use brain_metadata::tables::memory::{
    space_timeline_key, MemoryMetadata, MemoryScopeIndexError, MEMORIES_BY_SPACE_TIMELINE_TABLE,
    MEMORIES_TABLE,
};
use brain_metadata::tables::memory_payload::{self, MemoryKeying};
use brain_planner::executor::writer::WriteRefusal;
use redb::{ReadableTable, WriteTransaction};

use super::ApplyError;
use crate::write::{Phase, PhaseAck, Write};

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
        speaker,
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
    .with_occurred_at(*occurred_at_unix_nanos)
    .with_sealed_speaker(
        brain_metadata::recovery::memory::seal_encode_speaker(
            Some(subject_keys),
            brain_metadata::RowScope::new(write.namespace, write.space_id),
            *id,
            *subject,
            speaker.as_deref(),
        )
        .map_err(|error| ApplyError::Metadata(error.to_string()))?,
    );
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
        let after = StatsImage::of(&row);
        let mut memories_t = wtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
        let displaced = memories_t
            .insert(&id.to_be_bytes(), row)
            .map_err(|e| ApplyError::storage("MEMORIES insert", &e))?
            .map(|old| StatsImage::of(&old.value()));
        drop(memories_t);
        record_stats(wtxn, displaced, after)?;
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
    // with the memory row: the record and analyzed terms enter the durable
    // artifact bundle (MEMORY_INSPECT). The writer publishes the vector
    // pointer after its frame is durable. The async workers
    // (extractor → graph, edge workers → edges) merge the rest in later.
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
        RegistryError::SpaceKey(_) if e.space_key_destroyed() => {
            ApplyError::Refused(WriteRefusal::StateConflict("space was deleted".into()))
        }
        RegistryError::SpaceKey(_) => {
            ApplyError::Metadata("registry touch: space key unavailable".into())
        }
    })?;

    Ok(PhaseAck::UpsertedMemory(*id))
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
    let after = StatsImage::of(&row);
    let mut t = wtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| ApplyError::storage("open MEMORIES", &e))?;
    let displaced = t
        .insert(&id.to_be_bytes(), row)
        .map_err(|e| ApplyError::storage("MEMORIES insert", &e))?
        .map(|old| StatsImage::of(&old.value()));
    drop(t);
    record_stats(wtxn, displaced, after)
}

/// Move the memory's slot between its space's stats bitmaps in the same
/// transaction as the row write.
fn record_stats(
    wtxn: &WriteTransaction,
    before: Option<StatsImage>,
    after: StatsImage,
) -> Result<(), ApplyError> {
    let _work = record_transition(wtxn, &StatsBudget::PER_SPACE, before, Some(after))?;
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
            speaker: None,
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

    // -----------------------------------------------------------------
    // Space stats: every memory-row apply keeps the space's bitmap index
    // equal to a recount of its rows.
    // -----------------------------------------------------------------

    const STATS_DAY: u64 = 86_400 * 1_000_000_000;

    fn open_indexed_stats_db() -> (TempDir, MetadataDb) {
        use brain_metadata::space_stats::{SpaceStatsHeader, SPACE_STATS_TABLE};

        let (dir, db) = open_db();
        let scope = stats_scope();
        let key = (scope.namespace_id, scope.space_id_bytes, 0xff, 0, 0);
        let ready = SpaceStatsHeader::ready(Default::default());
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(SPACE_STATS_TABLE)
            .unwrap()
            .insert(key, ready.encode_for(&key).as_slice())
            .unwrap();
        wtxn.commit().unwrap();
        (dir, db)
    }

    fn ns_a() -> brain_core::NamespaceId {
        brain_core::NamespaceId::from(5)
    }

    fn real_space() -> SpaceId {
        SpaceId::from([0xA1_u8; 16])
    }

    fn stats_write() -> Write {
        write_in(ns_a(), real_space())
    }

    fn stats_scope() -> brain_metadata::RowScope {
        brain_metadata::RowScope::new(ns_a(), real_space())
    }

    fn stats_id(slot: u64) -> MemoryId {
        MemoryId::pack(ns_a().raw(), slot, 1)
    }

    fn stats_upsert(slot: u64, kind: MemoryKind, session: u64, day: u64) -> Phase {
        Phase::UpsertMemory {
            speaker: None,
            id: stats_id(slot),
            text: format!("stats memory {slot}"),
            vector: Box::new([0.0_f32; VECTOR_DIM]),
            kind,
            salience: brain_core::Salience::default(),
            session_id: SessionId(session),
            created_at_unix_nanos: day * STATS_DAY + slot,
            occurred_at_unix_nanos: None,
            arena_slot: slot,
            embedding_model_fp: [0xAA; 16],
            content_hash: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        }
    }

    /// Apply one phase in its own transaction; a refused phase commits
    /// nothing.
    fn stats_apply(
        db: &MetadataDb,
        keys: &brain_metadata::registry::keys::InMemorySpaceKeys,
        phase: &Phase,
    ) -> Result<PhaseAck, ApplyError> {
        let write = stats_write();
        let wtxn = db.write_txn().unwrap();
        let applied = match phase {
            Phase::UpsertMemory { .. } => apply_upsert_memory(
                &wtxn,
                keys,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                phase,
                &write,
            ),
            Phase::UpdateKind { .. } => apply_update_kind(&wtxn, phase, &write),
            Phase::UpdateSession { .. } => apply_update_session(&wtxn, phase, &write),
            _ => panic!("not a memory phase"),
        };
        if applied.is_ok() {
            wtxn.commit().unwrap();
        } else {
            wtxn.abort().unwrap();
        }
        applied
    }

    fn stats_cardinality(
        db: &MetadataDb,
        dimension: brain_metadata::space_stats::StatsDimension,
    ) -> u64 {
        use brain_metadata::space_stats::{RedbSpaceStats, StatsAnswer, StatsProvider};
        let rtxn = db.read_txn().unwrap();
        match RedbSpaceStats::new(&rtxn, stats_scope())
            .cardinality(dimension)
            .unwrap()
        {
            StatsAnswer::Exact(members) => members,
            StatsAnswer::Unindexed => panic!("{dimension:?} is indexed"),
        }
    }

    /// The stored index equals a recount of the space's memory rows.
    fn assert_stats_match_recount(db: &MetadataDb, context: &str) {
        use brain_metadata::space_stats::{
            RedbSpaceStats, StatsAnswer, StatsDimension, StatsProvider,
        };
        use StatsDimension::{Day, Kind, Session, Tombstoned};

        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let rows: Vec<_> = table
            .iter()
            .unwrap()
            .map(|entry| StatsImage::of(&entry.unwrap().1.value()))
            .collect();
        let dimensions = (0..=2)
            .map(Kind)
            .chain((0..=8).map(Session))
            .chain((0..=4).map(Day))
            .chain([Tombstoned])
            .chain(rows.iter().flat_map(|row| row.entries().iter()))
            .collect::<std::collections::HashSet<_>>();
        let index = RedbSpaceStats::new(&rtxn, stats_scope());
        for dimension in dimensions {
            let expected: std::collections::BTreeSet<_> = rows
                .iter()
                .filter(|row| row.entries().iter().any(|entry| entry == dimension))
                .map(StatsImage::slot)
                .collect();
            let StatsAnswer::Exact(members) = index.members(dimension).unwrap() else {
                panic!("{context}: {dimension:?} must be indexed");
            };
            assert_eq!(
                members.iter().collect::<std::collections::BTreeSet<_>>(),
                expected,
                "{context}: {dimension:?}"
            );
        }
    }

    #[test]
    fn stats_follow_upsert_kind_and_session() {
        use brain_metadata::space_stats::StatsDimension::{Day, Kind, Session};
        let (_dir, db) = open_indexed_stats_db();
        let keys = brain_metadata::registry::keys::InMemorySpaceKeys::new();
        let slot = 3;

        stats_apply(&db, &keys, &stats_upsert(slot, MemoryKind::Episodic, 7, 4)).unwrap();
        assert_eq!(stats_cardinality(&db, Kind(0)), 1);
        assert_eq!(stats_cardinality(&db, Session(7)), 1);
        assert_eq!(stats_cardinality(&db, Day(4)), 1);
        assert_stats_match_recount(&db, "upsert");

        let kind = Phase::UpdateKind {
            id: stats_id(slot),
            new_kind: MemoryKind::Semantic,
        };
        stats_apply(&db, &keys, &kind).unwrap();
        assert_eq!(stats_cardinality(&db, Kind(0)), 0);
        assert_eq!(stats_cardinality(&db, Kind(1)), 1);
        assert_eq!(stats_cardinality(&db, Session(7)), 1);
        assert_stats_match_recount(&db, "update kind");

        let session = Phase::UpdateSession {
            id: stats_id(slot),
            new_session_id: SessionId(8),
        };
        stats_apply(&db, &keys, &session).unwrap();
        assert_eq!(stats_cardinality(&db, Session(7)), 0);
        assert_eq!(stats_cardinality(&db, Session(8)), 1);
        assert_eq!(stats_cardinality(&db, Kind(1)), 1);
        assert_stats_match_recount(&db, "update session");
    }

    /// A seeded sequence of the real memory applies over a small pool of
    /// slots. After every committed phase the index equals a recount.
    #[test]
    fn stats_equal_a_recount_after_every_memory_apply() {
        let kinds = [
            MemoryKind::Episodic,
            MemoryKind::Semantic,
            MemoryKind::Consolidated,
        ];
        for seed in [0x9E37_79B9_7F4A_7C15_u64, 0xD1B5_4A32_D192_ED03] {
            let (_dir, db) = open_indexed_stats_db();
            let keys = brain_metadata::registry::keys::InMemorySpaceKeys::new();
            let mut state = seed;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut written = [false; 6];
            for step in 0..120 {
                let roll = next();
                let slot = roll % 6;
                let pick = |n: u64| ((roll >> 8) % n) as usize;
                let phase = match (roll >> 4) % 3 {
                    _ if !written[slot as usize] => {
                        stats_upsert(slot, kinds[pick(3)], (roll >> 16) % 3, (roll >> 24) % 2)
                    }
                    0 => Phase::UpdateKind {
                        id: stats_id(slot),
                        new_kind: kinds[pick(3)],
                    },
                    1 => Phase::UpdateSession {
                        id: stats_id(slot),
                        new_session_id: SessionId((roll >> 16) % 3),
                    },
                    _ => stats_upsert(slot, kinds[pick(3)], (roll >> 16) % 3, (roll >> 24) % 2),
                };
                stats_apply(&db, &keys, &phase)
                    .unwrap_or_else(|e| panic!("seed {seed:#x} step {step}: {e:?}"));
                written[slot as usize] = true;
                assert_stats_match_recount(&db, &format!("seed {seed:#x} step {step}"));
            }
        }
    }

    #[test]
    fn space_stats_errors_keep_their_type() {
        use brain_metadata::space_stats::{IdentityChanged, SpaceStatsError};
        let error = ApplyError::from(SpaceStatsError::IdentityChanged(IdentityChanged));
        assert!(matches!(
            error,
            ApplyError::SpaceStats(SpaceStatsError::IdentityChanged(_))
        ));
        assert_eq!(error.tag(), "space_stats");
        let storage = ApplyError::from(SpaceStatsError::Storage(redb::StorageError::Io(
            std::io::Error::other("disk"),
        )));
        assert!(matches!(
            storage,
            ApplyError::Storage {
                fault: super::super::StorageFault::Transient,
                ..
            }
        ));
    }
}
