//! Slot reclamation removes a memory's metadata, payloads, indexes, and pointer.
//! Sealed frame bytes remain until compaction. Erasure relies on key destruction.

use crate::StatementWriteTransaction;
use brain_core::{
    EdgeKindRef, EvidenceRef, ExtractorId, MemoryId, NodeRef, Polarity, PredicateId, Statement,
    StatementId, StatementKind, StatementObject, SubjectRef, TrustTier, WriterChannel,
};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::ReclaimPayload;
use redb::ReadableTable;

use crate::db::MetadataDb;
use crate::evidence_reclaim::{
    read_statement_evidence_entries_w, remove_evidence_memory, rescore_after_removal,
};
use crate::reclaim_counts::{drop_session_memory, drop_space_memory};
use crate::space_stats::{record_transition, StatsBudget, StatsImage};
use crate::tables::edge::{self, EdgeKey, EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::forget_undo::{
    forget_undo_key, forget_undo_memory_bounds, FORGET_UNDO_LOG_TABLE,
};
use crate::tables::memory::{
    memory_scope_index_remove, MemoryMetadata, MemoryVersion, SaidAtKey, MEMORIES_TABLE,
};
use crate::tables::memory_payload;
use crate::tables::memory_source::purge_memory_source;
use crate::tables::scope::RowScope;
use crate::tables::slot_version::SLOT_VERSIONS_TABLE;
use crate::tables::statement::{
    metadata_from_statement, StatementMetadata, STATEMENTS_BY_EVIDENCE_TABLE,
};
use crate::tables::text::TEXTS_TABLE;
use crate::tables::vector_pointer::memory_vector_pointer_remove;

#[cfg(target_os = "linux")]
use super::purge_source_derivation;
use super::{
    edge::{records_edge_writer, scoped_edge_replay_error},
    transient,
};

impl MetadataDb {
    /// Apply a WAL-durable reclamation decision, shared by live maintenance and replay.
    /// The row removal and retirement commit together; repeated application is safe.
    /// Apply the evidence-removal scoring and retirement rules at the WAL
    /// timestamp. In a space records store the memory also leaves its shared
    /// related groups.
    ///
    /// Removes the vector pointer; an absent pointer is a no-op. This does not
    /// reclaim frame bytes: the frame retains the row's sealed vector until
    /// compaction rewrites it. Erasure relies on destroying the sealing key, not
    /// overwriting the frame.
    pub fn apply_reclaim(&self, lsn: u64, p: &ReclaimPayload) -> Result<(), MetadataSinkError> {
        p.validate()
            .map_err(|reason| MetadataSinkError::Corruption(reason.into()))?;
        let wtxn = self.statement_write_txn().map_err(transient)?;
        let row = reclaim_row(&wtxn, p.memory_id)?;
        reclaim_in_txn(&wtxn, lsn, p, row.as_ref())?;
        self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        wtxn.commit().map_err(transient)?;
        // Aids are derived, but replay also completes the post-commit cleanup.
        // On failure the caller must not publish this record as applied.
        if let Some(aids) = self.aids() {
            let txn = aids.write_txn().map_err(transient)?;
            crate::hype_vectors_delete_memory(&txn, p.memory_id).map_err(transient)?;
            txn.commit().map_err(transient)?;
        }
        Ok(())
    }
}

pub fn reclaim_row(
    txn: &StatementWriteTransaction,
    id: MemoryId,
) -> Result<Option<MemoryMetadata>, MetadataSinkError> {
    let row = txn
        .open_table(MEMORIES_TABLE)
        .map_err(transient)?
        .get(id.to_be_bytes())
        .map_err(transient)?
        .map(|row| row.value());
    if row.as_ref().is_some_and(|row| row.memory_id() != id) {
        return Err(MetadataSinkError::Corruption(
            "reclaim source does not match its stored row".into(),
        ));
    }
    Ok(row)
}

/// Retire the occupant and its records within the caller's transaction.
pub fn reclaim_in_txn(
    wtxn: &StatementWriteTransaction,
    lsn: u64,
    p: &ReclaimPayload,
    row: Option<&MemoryMetadata>,
) -> Result<(), MetadataSinkError> {
    wtxn.with_physical_maintenance(|wtxn| reclaim_physical_rows(wtxn, lsn, p, row))
}

fn reclaim_physical_rows(
    wtxn: &StatementWriteTransaction,
    lsn: u64,
    p: &ReclaimPayload,
    row: Option<&MemoryMetadata>,
) -> Result<(), MetadataSinkError> {
    let key = p.memory_id.to_be_bytes();
    memory_vector_pointer_remove(wtxn, p.memory_id).map_err(transient)?;
    if let Some(row) = row {
        #[cfg(target_os = "linux")]
        purge_source_derivation(wtxn, row, p.at_unix_nanos)?;

        crate::space_session_index::remove_session_memory(wtxn, row).map_err(transient)?;
        wtxn.open_table(MEMORIES_TABLE)
            .map_err(transient)?
            .remove(&key)
            .map_err(transient)?;
        let namespace_id = row.namespace_id;
        let space_id_bytes = row.space_id_bytes;
        MemoryVersion::erase(
            wtxn,
            RowScope::from_bytes(namespace_id, space_id_bytes),
            p.memory_id,
        )
        .map_err(transient)?;
        let was_active = row.is_active();
        let _work = record_transition(
            wtxn,
            &StatsBudget::PER_SPACE,
            Some(StatsImage::of(row)),
            None,
        )?;
        memory_scope_index_remove(wtxn, namespace_id, space_id_bytes, key).map_err(transient)?;
        if let Some(said_at) = SaidAtKey::of(row) {
            said_at.remove(wtxn).map_err(transient)?;
        }
        drop_space_memory(wtxn, namespace_id, space_id_bytes, was_active).map_err(transient)?;
        drop_session_memory(
            wtxn,
            namespace_id,
            space_id_bytes,
            row.session_id,
            was_active,
        )
        .map_err(transient)?;

        strip_evidence_rows(
            wtxn,
            namespace_id,
            space_id_bytes,
            p.memory_id,
            p.at_unix_nanos,
            lsn,
        )?;
        strip_undo_rows(
            wtxn,
            RowScope::from_bytes(namespace_id, space_id_bytes),
            p.memory_id,
        )?;
    }
    // By-id cleanup is safe even if a prior apply already removed the row.
    crate::space_derivation::remove_memory_write_identity(wtxn, p.memory_id).map_err(transient)?;
    memory_payload::remove_artifacts(wtxn, p.memory_id).map_err(transient)?;
    purge_memory_source(wtxn, p.memory_id).map_err(transient)?;
    purge_adjacent_edges(
        wtxn,
        NodeRef::Memory(p.memory_id),
        row.map(|row| RowScope::from_bytes(row.namespace_id, row.space_id_bytes)),
    )?;
    {
        let mut texts = wtxn.open_table(TEXTS_TABLE).map_err(transient)?;
        texts.remove(&key).map_err(transient)?;
    }

    // The stored value is the version the slot's next occupant carries.
    // A monotonic maximum keeps that version from moving down.
    {
        let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).map_err(transient)?;
        let current = t
            .get(&p.slot_id)
            .map_err(transient)?
            .map_or(0u32, |v| v.value());
        t.insert(&p.slot_id, &current.max(p.new_version))
            .map_err(transient)?;
    }
    Ok(())
}

/// In a records store, reclamation removes all forward rows and reverse-index
/// entries for an adjacent builtin memory-to-memory edge and decrements its counts.
/// Other edges, and all edges in a shared store, lose only the rows anchored at
/// the reclaimed memory. The edge-scrub worker handles surviving forward rows
/// (crates/brain-workers/src/workers/edge_scrub.rs:87).
fn purge_adjacent_edges(
    wtxn: &redb::WriteTransaction,
    node: NodeRef,
    scope: Option<RowScope>,
) -> Result<(), MetadataSinkError> {
    let writer = match scope {
        Some(scope) => records_edge_writer(wtxn, scope)?,
        None => None,
    };
    let (low, high) = edge::range_bounds(node, None);
    let mut forward = wtxn.open_table(EDGES_TABLE).map_err(transient)?;
    let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE).map_err(transient)?;
    let mut victims = Vec::new();
    for (incoming, table) in [(false, &forward), (true, &reverse)] {
        for entry in table
            .range(low.as_slice()..=high.as_slice())
            .map_err(transient)?
        {
            let (key, _) = entry.map_err(transient)?;
            let key = EdgeKey::decode(key.value()).map_err(transient)?;
            victims.push((incoming, key));
        }
    }
    for (incoming, key) in victims {
        if let (Some(writer), NodeRef::Memory(_), EdgeKindRef::Builtin(_), NodeRef::Memory(_)) =
            (&writer, key.from, key.kind, key.to)
        {
            let key = if incoming {
                edge::reverse_index_key(key)
            } else {
                key
            };
            let removed = forward
                .remove(key.encode().as_slice())
                .map_err(transient)?
                .is_some();
            reverse
                .remove(edge::reverse_index_key(key).encode().as_slice())
                .map_err(transient)?;
            if removed {
                writer
                    .count_removed_row(key)
                    .map_err(scoped_edge_replay_error)?;
            }
        } else {
            let table = if incoming { &mut reverse } else { &mut forward };
            table.remove(key.encode().as_slice()).map_err(transient)?;
        }
    }
    Ok(())
}

/// Remove the memory’s citations and their index entries. The confidence score
/// reflects the surviving evidence at reclaim time. When only metadata-free
/// citations survive, freeze the prior aggregate if it carried confidence.
/// Exhausted evidence tombstones the claim.
/// Reclaim and the FORGET cascade both rescore through `rescore_after_removal`,
/// and the first to run removes the memory's evidence, so a statement ends with
/// the same evidence and tombstone whichever runs first; its confidence is
/// scored at that removal's instant.
/// Cross-scope hits leave the foreign statement and its index entry untouched.
fn strip_evidence_rows(
    wtxn: &StatementWriteTransaction,
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    id: MemoryId,
    at_unix_nanos: u64,
    lsn: u64,
) -> Result<(), MetadataSinkError> {
    let key = id.to_be_bytes();
    let lo = (namespace_id, space_id_bytes, key, [0u8; 16]);
    let hi = (namespace_id, space_id_bytes, key, [0xFFu8; 16]);
    let victims: Vec<[u8; 16]> = {
        let evidence = wtxn
            .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
            .map_err(transient)?;
        let rows = evidence
            .range(lo..=hi)
            .map_err(transient)?
            .map(|entry| entry.map(|(key, _)| key.value().3).map_err(transient))
            .collect::<Result<_, _>>();
        rows?
    };
    let mut evidence_effects = Vec::new();
    let scope = RowScope::from_bytes(namespace_id, space_id_bytes);
    {
        let mut statements = wtxn.open_statement_rows_mut().map_err(transient)?;
        for statement_id in &victims {
            let row = statements
                .get(statement_id)
                .map_err(transient)?
                .map(|row| row.value());
            if let Some(mut row) = row {
                if row.scope() != scope {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        skipped_id = ?brain_core::StatementId::from_bytes(*statement_id),
                        memory_id = ?id,
                        namespace_id,
                        space_id = ?space_id_bytes,
                        statement_namespace_id = row.namespace_id,
                        statement_space_id = ?row.space_id_bytes,
                        refusal = "statement belongs to another scope",
                        "reclaimed memory's evidence rewrite refused; skipping statement",
                    );
                    continue;
                }
                wtxn.set_statement_evidence(&row, key, false)
                    .map_err(transient)?;
                if let Some(prior_evidence) =
                    remove_evidence_memory(wtxn, &mut row, id).map_err(transient)?
                {
                    let surviving =
                        read_statement_evidence_entries_w(wtxn, &row).map_err(transient)?;
                    evidence_effects.push(rescore_after_removal(
                        &mut row,
                        &surviving,
                        &prior_evidence,
                        at_unix_nanos,
                    ));
                    statements
                        .put_graph_row(statement_id, &row)
                        .map_err(transient)?;
                }
            } else {
                let orphan = orphan_posting_row(scope, id, *statement_id);
                wtxn.set_statement_evidence(&orphan, key, false)
                    .map_err(transient)?;
            }
        }
    }
    for effects in evidence_effects {
        let _ = effects.finish(wtxn).map_err(transient)?;
    }
    Ok(())
}

/// An orphan posting carries only the scoped key of an absent statement.
fn orphan_posting_row(scope: RowScope, memory: MemoryId, id: [u8; 16]) -> StatementMetadata {
    let mut row = metadata_from_statement(
        &Statement::new_root(
            StatementId::from_bytes(id),
            StatementKind::Fact,
            SubjectRef::Memory(memory),
            PredicateId(0),
            StatementObject::Memory(memory),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(0),
            0.0,
            EvidenceRef::default(),
            ExtractorId::from(0),
            0,
            0,
        ),
        scope,
    );
    row.tombstoned = 1;
    row
}

/// Reclamation is the only reaping site for the undo journal: past grace,
/// a soft FORGET is irreversible, and the dropped-entry columns these rows
/// carry are writer-identity residue.
fn strip_undo_rows(
    wtxn: &redb::WriteTransaction,
    scope: RowScope,
    id: MemoryId,
) -> Result<(), MetadataSinkError> {
    let key = id.to_be_bytes();
    let mut undo = wtxn.open_table(FORGET_UNDO_LOG_TABLE).map_err(transient)?;
    let (lo, hi) = forget_undo_memory_bounds(scope, key);
    let victims: Vec<[u8; 16]> = undo
        .range(lo..=hi)
        .map_err(transient)?
        .map(|entry| entry.map(|(key, _)| key.value().3).map_err(transient))
        .collect::<Result<_, _>>()?;
    for dependent in victims {
        undo.remove(&forget_undo_key(scope, key, dependent))
            .map_err(transient)?;
    }
    Ok(())
}

#[cfg(all(test, not(miri), target_os = "linux"))]
pub use super::tests::open_lifecycle_records;

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::schema::predicate::predicate_intern_or_get;
    use crate::space_history::{HistoryChange, HistoryPosition, HistorySnapshot};
    use crate::statement::{pack_evidence_entries, read_evidence_ids, statement_create};
    use crate::tables::edge::{derived_by, origin, EdgeData};
    use crate::tables::forget_undo::{outcome, record_kind, ForgetUndoRecord};
    use crate::tables::memory::MEMORIES_BY_SCOPE_TABLE;
    use crate::tables::memory_artifacts::ARTIFACT_SECTIONS_TABLE;
    use crate::tables::statement::OpenStatementRows;
    use crate::tables::statement::{
        confidence_bucket, evidence_overflow_key, statement_from_metadata, EvidenceEntryRow,
        StatementMetadata, EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_PREDICATE_TABLE,
    };
    use crate::tables::vector_pointer::memory_vector_pointer_get;
    use crate::test_support;
    use crate::DeclScope;
    use brain_core::{
        aggregate_confidence, ConfidenceConfig, EdgeKind, EvidenceEntry, ExtractorId, NamespaceId,
        Polarity, RequestId, SourceGroup, SpaceId, Statement, StatementId, StatementKind,
        StatementObject, StatementValue, SubjectRef, TombstoneReason, TrustTier, WriterChannel,
        INLINE_EVIDENCE_CAP,
    };
    use brain_core::{MemoryKind, SessionId};
    use brain_storage::recovery::MetadataSink;
    use brain_storage::wal::payload::{
        EncodePayload, ForgetMode, ForgetPayload, ForgetReason, WalPayload,
    };
    use redb::{ReadableTableMetadata, TableHandle};
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    const TS: u64 = 1_700_000_000_000_000_000;
    const STATEMENT: [u8; 16] = [3; 16];
    const DEPENDENT: [u8; 16] = [4; 16];

    fn open_db(dir: &tempfile::TempDir) -> MetadataDb {
        MetadataDb::open(dir.path().join("reclaim.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(Arc::new(crate::registry::keys::InMemorySpaceKeys::new()))
    }

    fn aid(byte: u8) -> SpaceId {
        let mut bytes = [0u8; 16];
        bytes[15] = byte;
        bytes.into()
    }

    fn rid(byte: u8) -> RequestId {
        let mut bytes = [0u8; 16];
        bytes[15] = byte;
        RequestId::from(bytes)
    }

    fn mid(slot: u64, version: u32) -> MemoryId {
        MemoryId::pack(1, slot, version)
    }

    fn sample_encode(slot: u64, byte: u8) -> EncodePayload {
        let keys = crate::tables::entity_mention::fixture_entity_keys();
        let sealed = crate::recovery::memory::seal_encode_payloads(
            Some(&keys as &dyn crate::tables::entity_mention::SubjectDataKeys),
            crate::RowScope::from_bytes(u32::from(byte), aid(byte).into()),
            mid(slot, 1),
            None,
            &format!("text for memory {byte}"),
            &vec![0.0; brain_core::VECTOR_DIM],
        )
        .expect("the fixture key source holds the space-level payload key");
        EncodePayload {
            sealed_source_context: Vec::new(),
            memory_id: mid(slot, 1),
            request_id: rid(byte),
            space_id: aid(byte),
            namespace_id: NamespaceId::from(u32::from(byte)),
            session_id: SessionId(42),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [byte; 16],
            sealed_text: sealed.sealed_text,
            text_len: sealed.text_len,
            sealed_vector: sealed.sealed_vector,
            vector_dims: sealed.vector_dims,
            edges: Vec::new(),
            request_hash: [byte; 32],
            response_payload: vec![],
            content_hash: None,
            created_at_unix_nanos: TS,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
        }
    }

    /// Artifacts whose graph holds nodes and an edge between them.
    fn graph_bundle() -> crate::ArtifactBundle {
        crate::ArtifactBundle::of_outputs(brain_protocol::envelope::response::EncodeStageArtifact {
            graph: Some(crate::test_support::graph_with_nodes_and_edges()),
            ..Default::default()
        })
    }

    fn seed_artifact(db: &MetadataDb, id: MemoryId) {
        use crate::tables::memory_payload as payload;
        let wtxn = db.write_txn().unwrap();
        let keying = payload::keying_of_row_in_write(&wtxn, id).unwrap();
        let keys = db.subject_keys(keying.scope());
        let keys = keys
            .as_deref()
            .map(|keys| keys as &dyn crate::SubjectDataKeys);
        payload::put_artifacts_keyed(&wtxn, keys, &keying, id, graph_bundle()).unwrap();
        crate::memory_frames::append_memory_frame(db, &wtxn, id, &[0.25; brain_core::VECTOR_DIM])
            .unwrap();
        wtxn.commit().unwrap();
    }

    #[cfg(target_os = "linux")]
    fn soft_forget(
        db: &MetadataDb,
        pin: &crate::PublishedSpaceRecords,
        active: crate::SpacePlacement,
        lsn: u64,
        ts: u64,
        id: MemoryId,
    ) {
        forget_in_space(db, pin, active, (lsn, ts), id, ForgetMode::Soft, 200);
    }

    #[cfg(target_os = "linux")]
    fn forget_in_space(
        db: &MetadataDb,
        pin: &crate::PublishedSpaceRecords,
        active: crate::SpacePlacement,
        (lsn, ts): (u64, u64),
        id: MemoryId,
        mode: ForgetMode,
        request: u8,
    ) {
        use super::super::tests::lifecycle_group;
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        let namespace = NamespaceId::from(1u32);
        let payload = ForgetPayload {
            memory_id: id,
            request_id: rid(request),
            space_id: pin.identity().space(),
            namespace_id: namespace,
            mode,
            reason: ForgetReason::ClientRequest,
        };
        let group = lifecycle_group(
            pin,
            lsn,
            ts,
            SpaceTransactionOperation::forget(payload, [request; 32], ts).unwrap(),
        );
        pin.commit_space_transaction_without_keys(db, namespace, active, Lsn(lsn), &group)
            .unwrap();
    }

    fn reclaim(db: &MetadataDb, lsn: u64, id: MemoryId) {
        db.apply(
            lsn,
            TS + lsn + 1_000_000_000,
            &WalPayload::Reclaim(ReclaimPayload {
                slot_id: id.slot(),
                old_version: id.version(),
                new_version: id.version() + 1,
                memory_id: id,
                at_unix_nanos: TS + lsn,
            }),
        )
        .unwrap();
    }

    fn seed_evidence_claim(db: &MetadataDb, entries: Vec<EvidenceEntry>) -> StatementMetadata {
        let scope = RowScope::from_bytes(1, aid(1).into());
        let subject = mid(1_000, 1);
        let wtxn = db.statement_write_txn().unwrap();
        test_support::write_memory(&wtxn, scope, subject).unwrap();
        for entry in &entries {
            test_support::write_memory(&wtxn, scope, entry.memory_id).unwrap();
        }
        let predicate =
            predicate_intern_or_get(&wtxn, DeclScope::base("test"), "claim", 0, TS).unwrap();
        let evidence = pack_evidence_entries(&wtxn, scope, entries, TS).unwrap();
        let claim = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Memory(subject),
            predicate,
            StatementObject::Value(StatementValue::Text("retained claim".into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            evidence,
            ExtractorId::from(1),
            TS,
            1,
        );
        assert_eq!(
            statement_create(&wtxn, scope, SessionId::NONE, &claim, TS).unwrap(),
            claim.id,
        );
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        let statements = rtxn.open_statement_rows().unwrap();
        let row = statements.get(&claim.id.to_bytes()).unwrap().unwrap();
        row.value()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reclaim_and_hard_forget_strip_the_same_evidence_and_citations() {
        use brain_core::nodes::statement::EvidenceSpan;

        let entries = evidence_entries(2);
        let victim = entries[0].memory_id;
        let survivor = entries[1].memory_id;
        let run = |forget| {
            let dir = tempfile::tempdir().unwrap();
            let (db, pin, active) = super::super::tests::open_lifecycle_records(dir.path());
            let mut before = seed_evidence_claim(&db, entries.clone());
            let id = before.statement_id_bytes;
            before.extend_canonical_citations(&[
                EvidenceSpan::whole(victim, "withdrawn").unwrap(),
                EvidenceSpan::whole(survivor, "retained").unwrap(),
            ]);
            let txn = db.statement_write_txn().unwrap();
            txn.open_statement_rows_mut()
                .unwrap()
                .put_graph_row(&id, &before)
                .unwrap();
            txn.commit().unwrap();

            if forget {
                forget_in_space(&db, &pin, active, (1, TS + 1), victim, ForgetMode::Hard, 21);
            } else {
                reclaim(&db, 1, victim);
            }

            let read = db.read_txn().unwrap();
            let rows = read.open_statement_rows().unwrap();
            let row = rows.get(&id).unwrap().unwrap().value();
            let evidence = statement_from_metadata(&row).unwrap().evidence;
            let ids = read_evidence_ids(&read, row.scope(), &evidence).unwrap();
            let mut expected_row = row.clone();
            before.remove_canonical_citations(victim);
            expected_row.set_citations_from(&[&before]);
            assert_eq!(row, expected_row);
            ids
        };
        assert_eq!(run(false), vec![survivor]);
        assert_eq!(run(true), vec![survivor]);
    }

    fn evidence_entries(entry_count: u16) -> Vec<EvidenceEntry> {
        (0..entry_count)
            .map(|i| {
                EvidenceEntry::from_parts(
                    mid(u64::from(i) + 1, 1),
                    SourceGroup::from_group_id(u64::from(i) + 1),
                    0.7,
                    TS + u64::from(i),
                    ExtractorId::from(u32::from(i)),
                )
            })
            .collect()
    }

    fn assert_reclaimed_evidence(entry_count: u16) {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let entries = evidence_entries(entry_count);
        let victim = entries[0].memory_id;
        let original = seed_evidence_claim(&db, entries.clone());
        let single_source = seed_evidence_claim(&db, vec![entries[0]]);
        assert_eq!(
            original.evidence_overflow_id_bytes.is_some(),
            usize::from(entry_count) > INLINE_EVIDENCE_CAP,
        );

        reclaim(&db, 1, victim);

        let after_first = {
            let rtxn = db.read_txn().unwrap();
            let statements = rtxn.open_statement_rows().unwrap();
            let overflow = rtxn.open_table(EVIDENCE_OVERFLOW_TABLE).unwrap();
            let mut rows = Vec::new();
            let mut expected_index = BTreeSet::new();
            let mut expected_predicate_index = BTreeSet::new();
            for mut before in [original.clone(), single_source] {
                let row = statements
                    .get(&before.statement_id_bytes)
                    .unwrap()
                    .unwrap()
                    .value();
                let claim = statement_from_metadata(&row).unwrap();
                let ids = read_evidence_ids(&rtxn, row.scope(), &claim.evidence).unwrap();
                let expected: Vec<_> = if row.statement_id_bytes == original.statement_id_bytes {
                    entries[1..].to_vec()
                } else {
                    Vec::new()
                };
                assert_eq!(
                    ids,
                    expected
                        .iter()
                        .map(|entry| entry.memory_id)
                        .collect::<Vec<_>>(),
                );
                let stored_entries = match row.evidence_overflow_id_bytes {
                    Some(id) => {
                        assert!(row.evidence_inline.is_empty());
                        assert_ne!(Some(id), before.evidence_overflow_id_bytes);
                        overflow
                            .get(&evidence_overflow_key(row.scope(), id))
                            .unwrap()
                            .unwrap()
                            .value()
                            .to_entries()
                    }
                    None => row
                        .evidence_inline
                        .iter()
                        .map(EvidenceEntryRow::to_entry)
                        .collect(),
                };
                assert_eq!(stored_entries, expected);
                assert_eq!(
                    row.evidence_overflow_id_bytes.is_some(),
                    expected.len() > INLINE_EVIDENCE_CAP,
                );
                if let Some(id) = before.evidence_overflow_id_bytes {
                    assert!(overflow
                        .get(&evidence_overflow_key(before.scope(), id))
                        .unwrap()
                        .is_none());
                }
                for id in ids {
                    expected_index.insert((
                        row.namespace_id,
                        row.space_id_bytes,
                        id.to_be_bytes(),
                        row.statement_id_bytes,
                    ));
                }
                before.confidence = aggregate_confidence(
                    &expected,
                    TS + 1,
                    StatementKind::from_u8(before.kind),
                    &ConfidenceConfig::standard(),
                );
                if expected.is_empty() {
                    before.tombstoned = 1;
                    before.tombstoned_at_unix_nanos = Some(TS + 1);
                    before.tombstone_reason = TombstoneReason::SourceMemoryForgotten.as_u8();
                    before.record_invalidated_at_unix_nanos = Some(TS + 1);
                    if before.is_current != 0 {
                        before.currency = crate::statement::resolve::currency_to_byte(
                            brain_core::Currency::Unsupported,
                        );
                        before.state_since_unix_nanos = TS + 1;
                    }
                    before.is_current = 0;
                } else {
                    assert!(!row.is_tombstoned());
                    expected_predicate_index.insert((
                        row.namespace_id,
                        row.space_id_bytes,
                        row.predicate_id,
                        row.kind,
                        confidence_bucket(row.confidence),
                        row.statement_id_bytes,
                    ));
                }
                before.evidence_inline = row.evidence_inline.clone();
                before.evidence_overflow_id_bytes = row.evidence_overflow_id_bytes;
                assert_eq!(row, before);
                rows.push(row);
            }
            assert_eq!(statements.len().unwrap(), rows.len() as u64);
            assert_eq!(
                overflow.len().unwrap(),
                u64::from(entries.len() - 1 > INLINE_EVIDENCE_CAP),
            );
            let index = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
            let actual_index: BTreeSet<_> = index
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().0.value())
                .collect();
            assert_eq!(actual_index, expected_index);
            let predicate_index = rtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE).unwrap();
            let actual_predicate_index: BTreeSet<_> = predicate_index
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().0.value())
                .collect();
            assert_eq!(actual_predicate_index, expected_predicate_index);
            let lo = (1, aid(1).into(), victim.to_be_bytes(), [0; 16]);
            let hi = (1, aid(1).into(), victim.to_be_bytes(), [0xFF; 16]);
            assert_eq!(index.range(lo..=hi).unwrap().count(), 0);
            rows
        };

        reclaim(&db, 1, victim);

        let rtxn = db.read_txn().unwrap();
        let statements = rtxn.open_statement_rows().unwrap();
        for before in after_first {
            let after = statements
                .get(&before.statement_id_bytes)
                .unwrap()
                .unwrap()
                .value();
            assert_eq!(after, before);
        }
    }

    #[test]
    fn memories_count_statements_reclaim() {
        use crate::cascade::statement_cascade_overflow_tests::{
            assert_statement_counts, count_fixture, statement_row,
        };
        use crate::tables::MemoryCounts;

        let (_dir, db, identity, memories, id) = count_fixture(1);
        let scope = statement_row(&db, id).scope();
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i == 0));
        assert!(
            MemoryCounts::dirty_memories(&db.read_txn().unwrap(), scope, 1)
                .unwrap()
                .is_empty()
        );
        for lsn in [1, 2] {
            reclaim(&db, lsn, memories[0]);
            assert!(!statement_row(&db, id).is_readable());
            assert_statement_counts(&db, identity, &memories, |_| 0);
            assert!(
                MemoryCounts::dirty_memories(&db.read_txn().unwrap(), scope, 1)
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[test]
    fn reclaim_rescores_inline_evidence_and_tombstones_exhausted_claims() {
        for count in [1, 3] {
            assert_reclaimed_evidence(count);
        }
    }

    #[test]
    fn reclaim_freezes_the_prior_aggregate_when_only_wire_evidence_survives() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let [extractor, wire] = [
            EvidenceEntry::from_parts(
                mid(1, 1),
                SourceGroup::from_group_id(1),
                0.7,
                TS,
                ExtractorId::from(1),
            ),
            EvidenceEntry::from_parts(
                mid(2, 1),
                SourceGroup::from_group_id(1),
                0.0,
                0,
                ExtractorId::from(0),
            ),
        ];
        let prior = [extractor, wire];
        let original = seed_evidence_claim(&db, prior.to_vec());
        let lsn = 86_400_000_000_000;
        let expected = aggregate_confidence(
            &prior,
            TS + lsn,
            StatementKind::Fact,
            &ConfidenceConfig::standard(),
        );
        assert_ne!(original.confidence, expected);

        reclaim(&db, lsn, extractor.memory_id);

        let rtxn = db.read_txn().unwrap();
        let statements = rtxn.open_statement_rows().unwrap();
        let row = statements
            .get(&original.statement_id_bytes)
            .unwrap()
            .unwrap()
            .value();
        assert!(!row.is_tombstoned());
        assert_eq!(
            row.evidence_inline.as_slice(),
            &[EvidenceEntryRow::from_entry(&wire)]
        );
        assert_eq!(row.confidence, expected);
    }

    #[test]
    fn reclaim_releases_overflow_when_remaining_evidence_fits_inline() {
        assert_reclaimed_evidence(9);
    }

    #[test]
    fn reclaim_repacks_overflow_when_remaining_evidence_exceeds_inline_cap() {
        assert_reclaimed_evidence(10);
    }

    #[test]
    fn reclaim_skips_cross_scope_evidence_and_preserves_in_scope_results() {
        use crate::recovery::log_capture;

        for count in [3, 10] {
            let run = |foreign_scope: Option<RowScope>| {
                let dir = tempfile::tempdir().unwrap();
                let db = open_db(&dir);
                let entries = evidence_entries(count);
                let victim = entries[0].memory_id;
                let survivor = seed_evidence_claim(&db, entries.clone());
                let exhausted = seed_evidence_claim(&db, vec![entries[0]]);
                let foreign = foreign_scope.map(|scope| {
                    let mut row = exhausted.clone();
                    // The foreign hit precedes every in-scope claim in the index walk.
                    row.statement_id_bytes = [0; 16];
                    row.namespace_id = scope.namespace_id;
                    row.space_id_bytes = scope.space_id_bytes;
                    let wtxn = db.statement_write_txn().unwrap();
                    wtxn.open_statement_rows_mut()
                        .unwrap()
                        .put_graph_row(&row.statement_id_bytes, &row)
                        .unwrap();
                    let posting = orphan_posting_row(
                        RowScope::from_bytes(1, aid(1).into()),
                        victim,
                        row.statement_id_bytes,
                    );
                    wtxn.set_statement_evidence(&posting, victim.to_be_bytes(), true)
                        .unwrap();
                    wtxn.commit().unwrap();
                    row
                });

                let ((), events) = log_capture::capture(|| reclaim(&db, 1, victim));
                let rtxn = db.read_txn().unwrap();
                let statements = rtxn.open_statement_rows().unwrap();
                let index = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
                if let Some(foreign) = foreign {
                    assert_eq!(
                        statements
                            .get(&foreign.statement_id_bytes)
                            .unwrap()
                            .unwrap()
                            .value(),
                        foreign,
                    );
                    assert!(index
                        .get(&(
                            1,
                            aid(1).into(),
                            victim.to_be_bytes(),
                            foreign.statement_id_bytes
                        ))
                        .unwrap()
                        .is_some());
                    let warning = log_capture::one_recovery_warning(&events);
                    assert_eq!(warning.field("lsn"), Some("1"));
                    assert_eq!(
                        warning.field("skipped_id"),
                        Some(format!("{:?}", StatementId::from_bytes([0; 16]))).as_deref(),
                    );
                    assert_eq!(
                        warning.field("memory_id"),
                        Some(format!("{victim:?}")).as_deref(),
                    );
                    assert_eq!(warning.field("namespace_id"), Some("1"));
                    assert_eq!(
                        warning.field("space_id"),
                        Some(format!("{:?}", <[u8; 16]>::from(aid(1)))).as_deref(),
                    );
                    assert_eq!(
                        warning.field("statement_namespace_id"),
                        Some(foreign.namespace_id.to_string()).as_deref(),
                    );
                    assert_eq!(
                        warning.field("statement_space_id"),
                        Some(format!("{:?}", foreign.space_id_bytes)).as_deref(),
                    );
                } else {
                    log_capture::no_recovery_warnings(&events);
                }
                assert!(rtxn
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .get(&victim.to_be_bytes())
                    .unwrap()
                    .is_none());
                assert_eq!(
                    rtxn.open_table(SLOT_VERSIONS_TABLE)
                        .unwrap()
                        .get(&victim.slot())
                        .unwrap()
                        .unwrap()
                        .value(),
                    victim.version() + 1,
                );
                let claims = [(&survivor, &entries[1..]), (&exhausted, &entries[..0])];
                claims.map(|(before, expected)| {
                    let row = statements
                        .get(&before.statement_id_bytes)
                        .unwrap()
                        .unwrap()
                        .value();
                    let claim = statement_from_metadata(&row).unwrap();
                    let ids = read_evidence_ids(&rtxn, row.scope(), &claim.evidence).unwrap();
                    let expected: Vec<_> = expected.iter().map(|entry| entry.memory_id).collect();
                    assert_eq!(ids, expected);
                    assert_eq!(row.is_tombstoned(), expected.is_empty());
                    assert!(index
                        .get(&(
                            1,
                            aid(1).into(),
                            victim.to_be_bytes(),
                            row.statement_id_bytes
                        ))
                        .unwrap()
                        .is_none());
                    (
                        row.confidence,
                        row.tombstoned,
                        row.tombstoned_at_unix_nanos,
                        row.tombstone_reason,
                    )
                })
            };
            let baseline = run(None);
            for foreign_scope in [
                RowScope::from_bytes(2, aid(1).into()),
                RowScope::from_bytes(1, aid(2).into()),
            ] {
                assert_eq!(run(Some(foreign_scope)), baseline);
            }
        }
    }

    #[test]
    fn evidence_removal_is_idempotent_and_removes_every_writer_citing_the_memory() {
        for count in [3, 10] {
            let dir = tempfile::tempdir().unwrap();
            let db = open_db(&dir);
            let mut entries = evidence_entries(count);
            let victim = entries[0].memory_id;
            entries[1].memory_id = victim;
            let original = seed_evidence_claim(&db, entries.clone());
            let mut row = original.clone();
            let wtxn = db.write_txn().unwrap();
            assert_eq!(
                remove_evidence_memory(&wtxn, &mut row, mid(999, 1)).unwrap(),
                None
            );
            assert_eq!(row, original);
            assert_eq!(
                remove_evidence_memory(&wtxn, &mut row, victim).unwrap(),
                Some(entries.clone())
            );
            let after = row.clone();
            assert_eq!(
                remove_evidence_memory(&wtxn, &mut row, victim).unwrap(),
                None
            );
            assert_eq!(row, after);
            let claim = statement_from_metadata(&row).unwrap();
            assert_eq!(
                crate::statement::read_evidence_entries_w(&wtxn, row.scope(), &claim.evidence)
                    .unwrap(),
                entries[2..],
            );
            if let Some(id) = original.evidence_overflow_id_bytes {
                assert!(wtxn
                    .open_table(EVIDENCE_OVERFLOW_TABLE)
                    .unwrap()
                    .get(&evidence_overflow_key(row.scope(), id))
                    .unwrap()
                    .is_none());
            }
        }
    }

    #[test]
    fn reclaim_replay_uses_stored_time_and_preserves_tombstones_on_repeat() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let entries = evidence_entries(1);
        let victim = entries[0].memory_id;
        let before = seed_evidence_claim(&db, entries);
        let scope = before.scope();
        let txn = db.statement_write_txn().unwrap();
        txn.stage_record_publication(scope, brain_storage::wal::Lsn(1), 0, TS)
            .unwrap();
        txn.commit().unwrap();
        let payload = WalPayload::Reclaim(ReclaimPayload {
            slot_id: victim.slot(),
            old_version: victim.version(),
            new_version: victim.version() + 1,
            memory_id: victim,
            at_unix_nanos: TS + 1,
        });
        db.apply(2, TS + 1_000_000_000, &payload).unwrap();
        let after = {
            let rtxn = db.read_txn().unwrap();
            let table = rtxn.open_statement_rows().unwrap();
            let guard = table.get(&before.statement_id_bytes).unwrap().unwrap();
            guard.value()
        };
        assert!(after.is_tombstoned());
        assert_eq!(after.tombstoned_at_unix_nanos, Some(TS + 1));
        assert_eq!(after.state_since_unix_nanos, TS + 1);
        assert_eq!(after.record_invalidated_at_unix_nanos, Some(TS + 1));
        assert_eq!(after.confidence, 0.0);
        db.apply(2, TS + 2_000_000_000, &payload).unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            StatementWriteTransaction::published_record(&rtxn, scope).unwrap(),
            Some((TS, 1, 0)),
            "reclaim must leave the logical publication frontier intact"
        );
        let table = rtxn.open_statement_rows().unwrap();
        assert_eq!(
            table
                .get(&before.statement_id_bytes)
                .unwrap()
                .unwrap()
                .value(),
            after,
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reclaim_decrements_space_and_session_counts_once() {
        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = super::super::tests::open_lifecycle_records(dir.path());
        let enc = sample_encode(1, 1);
        let victim = enc.memory_id;
        let mut other = sample_encode(2, 1);
        other.request_id = rid(2);
        let mut keeper = sample_encode(3, 1);
        keeper.request_id = rid(3);
        super::super::tests::lifecycle_encode(&db, &pin, active, 1, TS, enc);
        super::super::tests::lifecycle_encode(&db, &pin, active, 2, TS + 1, other);
        super::super::tests::lifecycle_encode(&db, &pin, active, 3, TS + 2, keeper);
        soft_forget(&db, &pin, active, 4, TS + 3, victim);
        let counts = || {
            let rtxn = db.read_txn().unwrap();
            let space = crate::registry::space_get(&rtxn, 1, aid(1).into())
                .unwrap()
                .unwrap();
            let session = crate::session_get(&rtxn, 1, aid(1).into(), 42)
                .unwrap()
                .unwrap();
            (
                space.memory_count,
                space.tombstone_count,
                session.memory_count,
            )
        };
        assert_eq!(counts(), (2, 1, 2));

        reclaim(&db, 5, mid(2, 1));
        assert_eq!(counts(), (1, 1, 1));
        reclaim(&db, 5, mid(2, 1));
        assert_eq!(counts(), (1, 1, 1));
        reclaim(&db, 6, victim);
        assert_eq!(counts(), (1, 0, 1));
        reclaim(&db, 6, victim);
        assert_eq!(counts(), (1, 0, 1));
    }

    /// A hard FORGET, and the reclamation of a soft-forgotten memory, remove
    /// the memory from its shared related groups; a soft FORGET keeps it there.
    /// Replaying the reclamation, or reclaiming the hard-forgotten memory,
    /// finds nothing left to remove.
    #[cfg(target_os = "linux")]
    #[test]
    fn memories_related_memberships_leave_with_hard_forget_and_reclaim() {
        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = super::super::tests::open_lifecycle_records(dir.path());
        let scope = RowScope::from_bytes(1, aid(1).into());
        let mut ids = Vec::new();
        for slot in 1..=3u8 {
            let mut enc = sample_encode(u64::from(slot), 1);
            enc.request_id = rid(slot);
            ids.push(enc.memory_id);
            let at = TS + u64::from(slot);
            super::super::tests::lifecycle_encode(&db, &pin, active, u64::from(slot), at, enc);
        }
        let (hard, soft, keeper) = (ids[0], ids[1], ids[2]);
        let entity = crate::RelatedAnchor::Entity(42);
        let wtxn = db.write_txn().unwrap();
        for &id in &ids {
            crate::set_related_membership(&wtxn, scope, entity, id, Some(500)).unwrap();
        }
        wtxn.commit().unwrap();
        let related = |id| {
            let rtxn = db.read_txn().unwrap();
            crate::related_page(
                &rtxn,
                scope,
                id,
                crate::RelatedGroup::SharedEntity,
                100,
                None,
                |_| Ok::<_, std::convert::Infallible>(true),
            )
            .unwrap()
            .items
            .into_iter()
            .map(|item| item.memory)
            .collect::<Vec<_>>()
        };
        assert_eq!(related(keeper), [hard, soft]);

        forget_in_space(&db, &pin, active, (4, TS + 4), hard, ForgetMode::Hard, 201);
        assert_eq!(related(keeper), [soft]);
        assert!(related(hard).is_empty());

        soft_forget(&db, &pin, active, 5, TS + 5, soft);
        assert_eq!(related(keeper), [soft], "a soft FORGET keeps its groups");

        reclaim(&db, 6, soft);
        assert!(related(keeper).is_empty());
        assert!(related(soft).is_empty());
        reclaim(&db, 6, soft);
        reclaim(&db, 7, hard);
        assert!(related(keeper).is_empty());
        assert!(related(hard).is_empty());
    }

    #[test]
    fn reclaim_without_a_space_row_does_not_create_one() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let scope = RowScope::from_bytes(1, aid(1).into());
        let victim = mid(1, 1);
        let wtxn = db.write_txn().unwrap();
        test_support::write_memory(&wtxn, scope, victim).unwrap();
        wtxn.commit().unwrap();

        reclaim(&db, 1, victim);
        reclaim(&db, 1, victim);

        let rtxn = db.read_txn().unwrap();
        assert!(crate::registry::space_get(&rtxn, 1, aid(1).into())
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&victim.to_be_bytes())
            .unwrap()
            .is_none());
    }

    fn edge_key(from: MemoryId, to: MemoryId) -> Vec<u8> {
        EdgeKey {
            from: NodeRef::Memory(from),
            kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            to: NodeRef::Memory(to),
            disambiguator: [0; 16],
        }
        .encode()
    }

    fn seed_residuals(
        db: &MetadataDb,
        victim: MemoryId,
        other: MemoryId,
        namespace_id: u32,
        space_id_bytes: [u8; 16],
        include_mirror: bool,
    ) {
        let wtxn = db.statement_write_txn().unwrap();
        let anchored = edge_key(victim, other);
        let data = EdgeData::new(1.0, origin::EXPLICIT, derived_by::CLIENT, TS);
        for definition in [EDGES_TABLE, EDGES_REVERSE_TABLE] {
            wtxn.open_table(definition)
                .unwrap()
                .insert(anchored.as_slice(), &data)
                .unwrap();
        }
        if include_mirror {
            wtxn.open_table(EDGES_TABLE)
                .unwrap()
                .insert(edge_key(other, victim).as_slice(), &data)
                .unwrap();
        }
        let posting = orphan_posting_row(
            RowScope::from_bytes(namespace_id, space_id_bytes),
            victim,
            STATEMENT,
        );
        wtxn.set_statement_evidence(&posting, victim.to_be_bytes(), true)
            .unwrap();
        let undo = ForgetUndoRecord {
            record_kind: record_kind::STATEMENT,
            dropped_memory_id_bytes: victim.to_be_bytes(),
            dropped_source_group_id: 0,
            dropped_confidence_milli: 0,
            dropped_timestamp_unix_nanos: 0,
            dropped_extractor_id: 0,
            prior_confidence: 0.0,
            prior_is_current: 0,
            prior_tombstone_reason: 0,
            prior_overflow_id_bytes: None,
            outcome: outcome::EVIDENCE_DROPPED,
            grace_expiry_unix_nanos: 0,
        };
        wtxn.open_table(FORGET_UNDO_LOG_TABLE)
            .unwrap()
            .insert(
                &forget_undo_key(
                    RowScope::from_bytes(namespace_id, space_id_bytes),
                    victim.to_be_bytes(),
                    DEPENDENT,
                ),
                &undo,
            )
            .unwrap();
        wtxn.commit().unwrap();
    }

    fn table_counts(db: &MetadataDb) -> BTreeMap<String, u64> {
        let rtxn = db.read_txn().unwrap();
        rtxn.list_tables()
            .unwrap()
            .map(|handle| {
                let name = handle.name().to_owned();
                let count = rtxn.open_untyped_table(handle).unwrap().len().unwrap();
                (name, count)
            })
            .collect()
    }

    #[test]
    fn reclaim_does_not_move_a_slot_version_down() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let id = mid(1, 1);
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(SLOT_VERSIONS_TABLE)
            .unwrap()
            .insert(&id.slot(), &9u32)
            .unwrap();
        wtxn.commit().unwrap();

        reclaim(&db, 1, id);

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            rtxn.open_table(SLOT_VERSIONS_TABLE)
                .unwrap()
                .get(&id.slot())
                .unwrap()
                .unwrap()
                .value(),
            9,
            "a replayed reclaim must not hand a slot a version below the one already recorded, \
             because a lower version re-issues an identifier the slot has used",
        );
    }

    #[test]
    fn reclaim_removes_vector_pointer_and_accepts_its_absence() {
        for has_pointer in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let db = open_db(&dir);
            let enc = sample_encode(1, 1);
            let id = enc.memory_id;
            db.apply(1, TS, &WalPayload::Encode(enc)).unwrap();
            let pointer = memory_vector_pointer_get(&db.read_txn().unwrap(), id)
                .unwrap()
                .expect("ENCODE publishes its frame pointer");
            let wtxn = db.write_txn().unwrap();
            if !has_pointer {
                memory_vector_pointer_remove(&wtxn, id).unwrap();
            }
            wtxn.commit().unwrap();
            assert_eq!(
                memory_vector_pointer_get(&db.read_txn().unwrap(), id).unwrap(),
                has_pointer.then_some(pointer),
            );

            for lsn in 2..=3 {
                reclaim(&db, lsn, id);

                let rtxn = db.read_txn().unwrap();
                assert!(memory_vector_pointer_get(&rtxn, id).unwrap().is_none());
                assert!(rtxn
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .get(&id.to_be_bytes())
                    .unwrap()
                    .is_none());
            }
        }
    }

    #[test]
    fn reclaim_leaves_no_payload_row_and_no_scope_index_entry_for_the_memory() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        let scope_key = (
            enc.namespace_id.raw(),
            enc.space_id.into(),
            id.to_be_bytes(),
        );
        db.apply(1, TS, &WalPayload::Encode(enc)).unwrap();
        seed_artifact(&db, id);

        reclaim(&db, 2, id);

        let rtxn = db.read_txn().unwrap();
        let key = id.to_be_bytes();
        assert!(rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .is_none());
        assert!(!memory_payload::artifact_sections_present(
            &rtxn.open_table(ARTIFACT_SECTIONS_TABLE).unwrap(),
            id
        )
        .unwrap());
        // The pair matters: a payload row whose scope-index entry is gone
        // is an orphan nothing can enumerate and nothing collects.
        assert!(rtxn
            .open_table(MEMORIES_BY_SCOPE_TABLE)
            .unwrap()
            .get(&scope_key)
            .unwrap()
            .is_none());
    }

    /// Reclaiming one memory removes every section of its graph-bearing
    /// artifacts and leaves another memory's graph, node ids and edge
    /// endpoints included, reading back equal.
    #[test]
    fn reclaim_removes_its_graph_artifacts_and_keeps_another_memorys_equal() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let victim_encode = sample_encode(1, 1);
        let victim = victim_encode.memory_id;
        let mut keeper_encode = sample_encode(2, 1);
        keeper_encode.request_id = rid(2);
        let keeper = keeper_encode.memory_id;
        db.apply(1, TS, &WalPayload::Encode(victim_encode)).unwrap();
        db.apply(2, TS + 1, &WalPayload::Encode(keeper_encode))
            .unwrap();
        seed_artifact(&db, victim);
        seed_artifact(&db, keeper);

        reclaim(&db, 3, victim);

        let rtxn = db.read_txn().unwrap();
        assert!(!memory_payload::artifact_sections_present(
            &rtxn.open_table(ARTIFACT_SECTIONS_TABLE).unwrap(),
            victim
        )
        .unwrap());
        let kept = crate::ArtifactReader::open(
            &rtxn,
            db.subject_keys(RowScope::from_bytes(1, aid(1).into()))
                .as_deref()
                .map(|keys| keys as _),
            RowScope::from_bytes(1, aid(1).into()),
        )
        .unwrap()
        .bundle(keeper)
        .unwrap()
        .expect("the other memory keeps its artifacts");
        assert_eq!(kept, graph_bundle());
        assert_eq!(
            kept.graph(),
            Some(&crate::test_support::graph_with_nodes_and_edges())
        );
    }

    #[test]
    fn reclaim_takes_the_adjacent_edges_evidence_and_undo_rows() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let enc = sample_encode(1, 1);
        let victim = enc.memory_id;
        let namespace_id = enc.namespace_id.raw();
        let space_id_bytes = enc.space_id.into();
        db.apply(1, TS, &WalPayload::Encode(enc)).unwrap();
        let mut other_enc = sample_encode(2, 1);
        other_enc.request_id = rid(2);
        let other = other_enc.memory_id;
        db.apply(2, TS + 1, &WalPayload::Encode(other_enc)).unwrap();
        seed_residuals(&db, victim, other, namespace_id, space_id_bytes, true);

        reclaim(&db, 3, victim);

        let rtxn = db.read_txn().unwrap();
        let anchored = edge_key(victim, other);
        for definition in [EDGES_TABLE, EDGES_REVERSE_TABLE] {
            assert!(rtxn
                .open_table(definition)
                .unwrap()
                .get(anchored.as_slice())
                .unwrap()
                .is_none());
        }
        assert!(rtxn
            .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
            .unwrap()
            .get(&(
                namespace_id,
                space_id_bytes,
                victim.to_be_bytes(),
                STATEMENT
            ))
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(FORGET_UNDO_LOG_TABLE)
            .unwrap()
            .get(&forget_undo_key(
                RowScope::from_bytes(namespace_id, space_id_bytes),
                victim.to_be_bytes(),
                DEPENDENT
            ))
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(EDGES_TABLE)
            .unwrap()
            .get(edge_key(other, victim).as_slice())
            .unwrap()
            .is_some());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reclaim_removes_payload_rows_and_preserves_retained_history() {
        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = super::super::tests::open_lifecycle_records(dir.path());
        let mut keeper_enc = sample_encode(1, 1);
        keeper_enc.sealed_vector.clear();
        keeper_enc.vector_dims = 0;
        let keeper = keeper_enc.memory_id;
        db.apply(1, TS, &WalPayload::Encode(keeper_enc)).unwrap();
        let before = table_counts(&db);

        let mut enc = sample_encode(2, 1);
        enc.request_id = rid(2);
        let victim = enc.memory_id;
        let namespace_id = enc.namespace_id.raw();
        let space_id_bytes = enc.space_id.into();
        enc.sealed_vector.clear();
        enc.vector_dims = 0;
        db.apply(2, TS + 1, &WalPayload::Encode(enc)).unwrap();
        let txn = db.write_txn().unwrap();
        let keying = crate::tables::memory_payload::keying_of_row_in_write(&txn, victim).unwrap();
        crate::tables::memory_payload::put_artifacts_keyed(
            &txn,
            db.subject_keys(keying.scope())
                .as_deref()
                .map(|keys| keys as _),
            &keying,
            victim,
            graph_bundle(),
        )
        .unwrap();
        let frames = pin.generation().frame_paths().unwrap();
        crate::memory_frames::append_memory_frame_at(
            &txn,
            &frames,
            crate::RowScope::from_bytes(namespace_id, space_id_bytes),
            &crate::tables::entity_mention::fixture_entity_keys(),
            victim,
            &[0.25; brain_core::VECTOR_DIM],
        )
        .unwrap();
        txn.commit().unwrap();
        soft_forget(&db, &pin, active, 3, TS + 2, victim);
        // In a shared store the other memory's forward mirror survives
        // reclamation. This fixture omits that mirror.
        seed_residuals(&db, victim, keeper, namespace_id, space_id_bytes, false);
        // The residual forward row carries the anatomy counts its link wrote.
        let txn = db.write_txn().unwrap();
        for (memory, delta) in [
            (victim, crate::tables::MemoryCountDelta::new(0, 0, 0, 0, 1)),
            (keeper, crate::tables::MemoryCountDelta::new(0, 0, 0, 1, 0)),
        ] {
            crate::tables::apply_memory_count_delta(
                &txn,
                crate::RowScope::from_bytes(namespace_id, space_id_bytes),
                pin.identity(),
                memory,
                delta,
            )
            .unwrap();
        }
        txn.commit().unwrap();
        reclaim(&db, 4, victim);
        let rtxn = db.read_txn().unwrap();
        let history = HistorySnapshot::open(&rtxn, db.history_retention(), TS + 4).unwrap();
        for (memory, time, lsn) in [(keeper, TS, 1), (victim, TS + 1, 2)] {
            let page = history
                .page(memory, None, NonZeroUsize::new(3).unwrap())
                .unwrap();
            let expected_entries = if memory == victim { 2 } else { 1 };
            assert_eq!(
                page.items.len(),
                expected_entries,
                "history entries for {memory:?}"
            );
            if memory == victim {
                assert_eq!(page.items[1].position, HistoryPosition::new(TS + 2, 3, 0));
                assert!(matches!(
                    page.items[1].event.change,
                    HistoryChange::Forgotten(_)
                ));
            }
            assert_eq!(page.items[0].position, HistoryPosition::new(time, lsn, 0));
            assert_eq!(page.items[0].event.change, HistoryChange::Stored);
        }
        assert_eq!(
            crate::pending_lexical_changes(&rtxn, None, brain_storage::wal::Lsn(u64::MAX), 16)
                .unwrap(),
            vec![crate::PendingLexicalChange::new(
                brain_storage::wal::Lsn(3),
                crate::LexicalSubject::Source(victim),
            )],
            "reclaim keeps the FORGET's pending re-projection of the victim's source, \
             which removes its documents from the statement index, and adds none",
        );
        let after = table_counts(&db);

        let expected_growth: &[(&str, u64)] = &[
            // Stored and Forgotten each have age and timeline entries.
            // Forgotten also has its link-endpoint lifecycle posting.
            // The memory retains one retention state.
            ("__memory_history", 2),
            ("__memory_history_by_age", 2),
            ("__memory_history_by_section", 1),
            ("__memory_history_timeline", 2),
            ("__memory_history_retention", 1),
            ("__settlement_journal", 2),
            ("__space_txn_receipts", 1),
            ("__space_txn_receipts_by_lsn", 1),
            // Encode and FORGET each retain a response; reclaim has no request id.
            ("idempotency", 2),
            // The retirement row keeps the next occupant above the reclaimed version.
            ("slot_versions", 1),
            // The recovery watermark occupies one row, rewritten in place.
            ("next_lsn", 0),
            ("__space_record_publications", 1),
            ("version_publications", 1),
            // The generation's count revision row, first written by the residual
            // link's counts and advanced in place by reclamation.
            ("memory_counts_records_revisions", 1),
            // The extraction trigger is the extractor worker's row: it is
            // reaped when that memory's extraction commits, and neither
            // reclamation path takes it. A memory reclaimed before its
            // extraction ever ran leaves one behind on both paths, so it is
            // convergent residue rather than a missing teardown step.
            ("extraction_queue", 1),
            // FORGET leaves its source re-projection pending until the
            // statement index publishes it; no indexer runs here, and
            // reclamation keeps that change.
            ("__space_lexical_changes", 1),
            // Every memory-row transition records one change position for resident
            // planning summaries: the victim's encode, its FORGET and reclamation's
            // row delete. The space's head row advances in place.
            ("memory_facet_changes", 3),
        ];
        let names: BTreeSet<_> = before.keys().chain(after.keys()).collect();
        for name in names {
            let before_count = before.get(name).copied().unwrap_or(0);
            let after_count = after.get(name).copied().unwrap_or(0);
            let delta = expected_growth
                .iter()
                .find_map(|(table, delta)| (*table == name.as_str()).then_some(*delta))
                .unwrap_or(0);
            assert_eq!(
                after_count,
                before_count + delta,
                "table {name}: before={before_count}, after={after_count}, \
                 expected delta={delta}",
            );
        }
    }
}
