//! Recovery apply paths for slot-recycling and consolidation payloads.
//!
//! Covers:
//! - [`ReclaimPayload`] — slot recycle: the memory row and every payload,
//!   index and graph row addressed by its id leave together, and the slot is
//!   retired at a version no later occupant can sit below.
//! - [`ConsolidatePayload`] — insert a freshly-summarised Consolidated
//!   memory row under the record's own tenant, and copy the record's sealed
//!   summary text and sealed summary embedding into their durable homes (the
//!   originating sources stay live until their own tombstone records run).
//!
//! ## A summary's payloads are COPIED, not re-sealed
//!
//! The consolidation path seals the summary's text and embedding before the
//! record is appended, under the **space-level payload key**: §8a clusters
//! within one `(space, subject)`, but a summary names no single contributing
//! end user and §3c refuses every candidate attribution for one. So replay
//! inserts the ciphertext verbatim and needs no key, and the binding travels
//! in the record — which is why the record carries its namespace and its space
//! in the clear, and why those two are what the row is rebuilt under.
//!
//! That buys **cover and not erasure**: a space purge destroys the key, and no
//! subject erasure can name it. The cover is only real if the space is
//! recorded as holding the row, so the space-membership index entry is written
//! in the same transaction — a purge enumerates through it, and a summary
//! missing from it would be a row whose only stated cover did not reach it.
//!
//! Both share the property that they leave the arena slot in a new
//! version; recovery just lays down the post-state.
//!
//! Each writes the memory row and the slot's version in one transaction on
//! one store, so the pair the id minter depends on is never split: a slot
//! whose row is gone always carries the version its next occupant must take,
//! and a slot whose row is present always carries that occupant's own.

use brain_core::{EdgeKindRef, MemoryId, MemoryKind, NodeRef, SessionId};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{ConsolidatePayload, ReclaimPayload};
use redb::ReadableTable;

use crate::cascade::DEFAULT_CASCADE_CONFIDENCE_THRESHOLD;
use crate::db::MetadataDb;
use crate::registry::drop_space_tombstone;
use crate::statement::evidence::{
    read_statement_evidence_entries_w, remove_evidence_memory, rescore_after_evidence_removal,
};
use crate::tables::edge::{EdgeKey, EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::forget_undo::{
    forget_undo_key, forget_undo_memory_bounds, FORGET_UNDO_LOG_TABLE,
};
use crate::tables::memory::{
    flags, memory_kind_to_u8, memory_scope_index_put, memory_scope_index_remove, MemoryMetadata,
    MEMORIES_TABLE,
};
use crate::tables::memory_payload;
use crate::tables::memory_vector::MEMORY_VECTORS_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::slot_version::SLOT_VERSIONS_TABLE;
use crate::tables::statement::{STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_TABLE};
use crate::tables::text::TEXTS_TABLE;
use crate::tables::vector_pointer::memory_vector_pointer_remove;

use super::memory::copy_sealed_into;
use super::transient;

impl MetadataDb {
    /// Apply a WAL-durable reclamation decision, shared by live maintenance and replay.
    /// The row removal and retirement commit together; repeated application is safe.
    /// Citing statements end in the state the FORGET cascade would leave them in,
    /// regardless of which runs first.
    ///
    /// Removes the vector pointer; an absent pointer is a no-op. This does not
    /// reclaim frame bytes: the frame retains the row's sealed vector until
    /// compaction rewrites it. Erasure relies on destroying the sealing key, not
    /// overwriting the frame.
    pub fn apply_reclaim(&self, lsn: u64, p: &ReclaimPayload) -> Result<(), MetadataSinkError> {
        p.validate()
            .map_err(|reason| MetadataSinkError::Corruption(reason.into()))?;
        let wtxn = self.db.begin_write().map_err(transient)?;
        {
            // O(1) delete: `ReclaimPayload.memory_id` carries the row's
            // primary key directly, so no scan is needed. The row names the
            // space that holds it, so the membership entry is dropped in the
            // same transaction: the space no longer holds a memory whose row
            // is gone.
            let key = p.memory_id.to_be_bytes();
            let scope = {
                let mut mems = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                let scope = mems.get(&key).map_err(transient)?.map(|row| {
                    let row = row.value();
                    (row.namespace_id, row.space_id_bytes)
                });
                mems.remove(&key).map_err(transient)?;
                scope
            };
            if let Some((namespace_id, space_id_bytes)) = scope {
                memory_scope_index_remove(&wtxn, namespace_id, space_id_bytes, key)
                    .map_err(transient)?;
                drop_space_tombstone(&wtxn, namespace_id, space_id_bytes).map_err(transient)?;

                strip_evidence_rows(
                    &wtxn,
                    namespace_id,
                    space_id_bytes,
                    p.memory_id,
                    p.at_unix_nanos,
                    lsn,
                )?;
                strip_undo_rows(
                    &wtxn,
                    RowScope::from_bytes(namespace_id, space_id_bytes),
                    p.memory_id,
                )?;
            }
            // By-id cleanup is safe even if a prior apply already removed the row.
            memory_payload::remove_artifacts(&wtxn, p.memory_id).map_err(transient)?;
            memory_payload::remove_vector(&wtxn, p.memory_id).map_err(transient)?;
            memory_vector_pointer_remove(&wtxn, p.memory_id).map_err(transient)?;
            purge_adjacent_edges(&wtxn, p.memory_id)?;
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

            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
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

    pub(super) fn apply_consolidate(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &ConsolidatePayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db.begin_write().map_err(transient)?;
        {
            let memory_id = p.new_memory_id;
            let slot_id = memory_id.slot();
            let slot_version = memory_id.version();

            // The tenant is the record's, never SYSTEM. A summary's payloads
            // are sealed under the space-level payload key of the space the
            // consolidation ran in and bound to that space's id, so a row
            // rebuilt under any other scope holds ciphertext that opens under
            // nothing — and it would also be a row one tenant's purge could
            // not reach and another's.
            //
            // The session is still the default: a summary is drawn from the
            // memories of many utterances and belongs to no one of them.
            // §12a: a consolidation is a derived row, so its tier is the
            // `MIN` over the tier of every source it summarises. The record
            // carries that minimum; replay reads it and does not recompute
            // it, because a source may have been forgotten or its slot
            // reclaimed since, and a minimum over the sources that remain is
            // higher than the one the summary was drawn from.
            let tier = crate::statement::resolve::tier_from_byte(p.tier).ok_or_else(|| {
                MetadataSinkError::Corruption(format!(
                    "WAL Consolidate record carries tier byte {} which is not a trust tier",
                    p.tier
                ))
            })?;
            let mem = MemoryMetadata {
                memory_id_bytes: memory_id.to_be_bytes(),
                namespace_id: p.namespace_id.raw(),
                space_id_bytes: <[u8; 16]>::from(p.space_id),
                session_id: SessionId::default().raw(),
                slot_id,
                slot_version,
                // A summary over several subjects' memories has no single
                // contributing subject, and §3c's shared-row mechanism — a
                // stored-random row key wrapped once per listed subject — is
                // not built. So it names none, and its typed-graph half is
                // refused like any other subjectless row.
                subject_bytes: None,
                tier: crate::statement::resolve::tier_to_byte(tier),
                kind: memory_kind_to_u8(MemoryKind::Consolidated),
                // Carried in the record: the text beside it is sealed, so
                // replay cannot measure the plaintext it describes.
                text_size: p.text_len,
                created_at_unix_nanos: timestamp_ns,
                last_accessed_at_unix_nanos: timestamp_ns,
                forgot_at_unix_nanos: None,
                tombstoned_at_unix_nanos: None,
                consolidated_at_unix_nanos: Some(timestamp_ns),
                // Consolidated rows synthesise content from sources; they
                // carry no client-supplied event time.
                occurred_at_unix_nanos: None,
                salience: 0.5,
                salience_initial: 0.5,
                access_count: 0,
                embedding_model_fp: p.embedding_model_fp,
                flags: flags::ACTIVE,
                edges_out_count: 0,
                edges_in_count: 0,
                // WAL-recovered Consolidated rows have no dedup
                // back-reference — consolidation never opts into
                // fingerprint dedup (see consolidation.rs).
                content_hash: None,
                // Recovery threads the WAL LSN through so a future
                // RECALL of a consolidated row can resume subscribe
                // from the moment consolidation ran.
                encoded_at_lsn: lsn,
            };

            {
                let mut t = wtxn.open_table(MEMORIES_TABLE).map_err(transient)?;
                t.insert(&memory_id.to_be_bytes(), &mem)
                    .map_err(transient)?;
            }
            // The space holds this summary from here until its row is deleted.
            // A space purge is this class's only cover, and a purge enumerates
            // through this index, so the entry is part of the guarantee rather
            // than part of the bookkeeping.
            memory_scope_index_put(
                &wtxn,
                mem.namespace_id,
                mem.space_id_bytes,
                mem.memory_id_bytes,
            )
            .map_err(transient)?;
            // The record's own ciphertext, copied in — never re-sealed. A
            // replay that sealed here would need a key, would pick whichever
            // space's key the handle it found happened to hold, and would put
            // a summary back in readable form after a purge destroyed the key
            // it was written under. Both classes are under the space-level
            // payload key, so the record names no subject and the variant must
            // be the space-keyed one.
            copy_sealed_into(&wtxn, TEXTS_TABLE, memory_id, false, &p.sealed_text)?;
            // §14's physics: a stored embedding reconstructs an approximation
            // of its source text, so the vector travels and lands under the
            // same key as the text it was derived from. The dimension is
            // checked against this build's, because the row store's vector
            // class is a fixed-width little-endian run.
            if p.vector_dims as usize != brain_core::VECTOR_DIM {
                return Err(MetadataSinkError::Corruption(format!(
                    "WAL Consolidate record declares a {}-dimension embedding; this build \
                     stores {}",
                    p.vector_dims,
                    brain_core::VECTOR_DIM
                )));
            }
            copy_sealed_into(
                &wtxn,
                MEMORY_VECTORS_TABLE,
                memory_id,
                false,
                &p.sealed_vector,
            )?;
            // The slot now holds this consolidation, so its row carries this
            // memory's own version, written beside the row in one transaction.
            // The slot's next occupant takes a version above it, which is the
            // reclaim path's business and not this one's.
            {
                let mut t = wtxn.open_table(SLOT_VERSIONS_TABLE).map_err(transient)?;
                t.insert(&slot_id, &slot_version).map_err(transient)?;
            }

            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }
}

/// A soft FORGET deliberately keeps its edges; reclamation is the only
/// path that removes those retained edges. The forward mirror anchored at
/// the other memory is deliberately left for the edge-scrub worker.
fn purge_adjacent_edges(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
) -> Result<(), MetadataSinkError> {
    let prefix = EdgeKey::from_prefix(NodeRef::Memory(id));
    let mut hi = prefix.to_vec();
    hi.extend_from_slice(&[0xFF; EdgeKindRef::MAX_BYTES + 17 + 16]);
    for definition in [EDGES_TABLE, EDGES_REVERSE_TABLE] {
        let mut edges = wtxn.open_table(definition).map_err(transient)?;
        let victims: Vec<Vec<u8>> = edges
            .range::<&[u8]>(prefix.as_slice()..=hi.as_slice())
            .map_err(transient)?
            .map(|entry| {
                entry
                    .map(|(key, _)| key.value().to_vec())
                    .map_err(transient)
            })
            .collect::<Result<_, _>>()?;
        for key in victims {
            edges.remove(key.as_slice()).map_err(transient)?;
        }
    }
    Ok(())
}

/// Citing statements end in the state the FORGET cascade would leave them in,
/// regardless of which runs first: surviving evidence determines confidence,
/// exhausted evidence tombstones the claim, and the evidence index agrees.
/// Cross-scope hits leave the foreign statement and its index entry untouched.
fn strip_evidence_rows(
    wtxn: &redb::WriteTransaction,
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
        evidence
            .range(lo..=hi)
            .map_err(transient)?
            .map(|entry| entry.map(|(key, _)| key.value().3).map_err(transient))
            .collect::<Result<_, _>>()?
    };
    let mut evidence_effects = Vec::new();
    let mut evidence_to_remove = Vec::new();
    {
        let mut statements = wtxn.open_table(STATEMENTS_TABLE).map_err(transient)?;
        for statement_id in &victims {
            let row = statements
                .get(statement_id)
                .map_err(transient)?
                .map(|row| row.value());
            if let Some(mut row) = row {
                if row.scope() != RowScope::from_bytes(namespace_id, space_id_bytes) {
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
                if remove_evidence_memory(wtxn, &mut row, id).map_err(transient)? {
                    let surviving =
                        read_statement_evidence_entries_w(wtxn, &row).map_err(transient)?;
                    evidence_effects.push(rescore_after_evidence_removal(
                        &mut row,
                        &surviving,
                        at_unix_nanos,
                        DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
                    ));
                    statements.insert(statement_id, &row).map_err(transient)?;
                }
            }
            evidence_to_remove.push(*statement_id);
        }
    }
    for effects in evidence_effects {
        let _ = effects.finish(wtxn).map_err(transient)?;
    }
    let mut evidence = wtxn
        .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
        .map_err(transient)?;
    for statement in evidence_to_remove {
        evidence
            .remove(&(namespace_id, space_id_bytes, key, statement))
            .map_err(transient)?;
    }
    Ok(())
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

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::schema::predicate::predicate_intern_or_get;
    use crate::statement::{pack_evidence_entries, read_evidence_ids, statement_create};
    use crate::tables::edge::{derived_by, origin, EdgeData};
    use crate::tables::forget_undo::{outcome, record_kind, ForgetUndoRecord};
    use crate::tables::memory::MEMORIES_BY_SCOPE_TABLE;
    use crate::tables::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
    use crate::tables::statement::{
        confidence_bucket, evidence_overflow_key, statement_from_metadata, EvidenceEntryRow,
        StatementMetadata, EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_PREDICATE_TABLE,
    };
    use crate::tables::vector_pointer::{
        memory_vector_pointer_get, memory_vector_pointer_put, SealedUnder, VectorPointer,
    };
    use crate::test_support;
    use crate::DeclScope;
    use brain_core::{
        aggregate_confidence, ConfidenceConfig, EdgeKind, EvidenceEntry, ExtractorId, NamespaceId,
        Polarity, RequestId, SourceGroup, SpaceId, Statement, StatementId, StatementKind,
        StatementObject, StatementValue, SubjectRef, TombstoneReason, TrustTier, WriterChannel,
        INLINE_EVIDENCE_CAP,
    };
    use brain_storage::recovery::MetadataSink;
    use brain_storage::wal::payload::{
        EncodePayload, ForgetMode, ForgetPayload, ForgetReason, WalPayload,
    };
    use redb::{ReadableTableMetadata, TableHandle};
    use std::collections::{BTreeMap, BTreeSet};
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
            deduplicate: false,
            content_hash: None,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: TS,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
        }
    }

    fn seed_artifact(db: &MetadataDb, id: MemoryId) {
        use crate::tables::memory_payload as payload;
        let wtxn = db.write_txn().unwrap();
        let keying = payload::keying_of_row_in_write(&wtxn, id).unwrap();
        let keys = db.subject_keys();
        payload::put_artifacts_keyed(&wtxn, keys, &keying, id, b"{}").unwrap();
        payload::put_vector_keyed(&wtxn, keys, &keying, id, &[1u8, 2, 3, 4]).unwrap();
        wtxn.commit().unwrap();
    }

    fn soft_forget(db: &MetadataDb, lsn: u64, ts: u64, id: MemoryId, byte: u8) {
        db.apply(
            lsn,
            ts,
            &WalPayload::Forget(ForgetPayload {
                memory_id: id,
                request_id: rid(200),
                space_id: aid(byte),
                namespace_id: NamespaceId::from(u32::from(byte)),
                mode: ForgetMode::Soft,
                reason: ForgetReason::ClientRequest,
            }),
        )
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
        let wtxn = db.write_txn().unwrap();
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
            statement_create(&wtxn, scope, SessionId::DEFAULT, &claim, TS).unwrap(),
            claim.id,
        );
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        let statements = rtxn.open_table(STATEMENTS_TABLE).unwrap();
        let row = statements.get(&claim.id.to_bytes()).unwrap().unwrap();
        row.value()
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
            let statements = rtxn.open_table(STATEMENTS_TABLE).unwrap();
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
                    &ConfidenceConfig::default_v1(),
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
        let statements = rtxn.open_table(STATEMENTS_TABLE).unwrap();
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
    fn reclaim_rescores_inline_evidence_and_tombstones_exhausted_claims() {
        for count in [1, 3] {
            assert_reclaimed_evidence(count);
        }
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
                    let wtxn = db.write_txn().unwrap();
                    wtxn.open_table(STATEMENTS_TABLE)
                        .unwrap()
                        .insert(&row.statement_id_bytes, &row)
                        .unwrap();
                    wtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                        .unwrap()
                        .insert(
                            &(
                                1,
                                aid(1).into(),
                                victim.to_be_bytes(),
                                row.statement_id_bytes,
                            ),
                            &(),
                        )
                        .unwrap();
                    wtxn.commit().unwrap();
                    row
                });

                let ((), events) = log_capture::capture(|| reclaim(&db, 1, victim));
                let rtxn = db.read_txn().unwrap();
                let statements = rtxn.open_table(STATEMENTS_TABLE).unwrap();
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
            assert!(!remove_evidence_memory(&wtxn, &mut row, mid(999, 1)).unwrap());
            assert_eq!(row, original);
            assert!(remove_evidence_memory(&wtxn, &mut row, victim).unwrap());
            let after = row.clone();
            assert!(!remove_evidence_memory(&wtxn, &mut row, victim).unwrap());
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
        let payload = WalPayload::Reclaim(ReclaimPayload {
            slot_id: victim.slot(),
            old_version: victim.version(),
            new_version: victim.version() + 1,
            memory_id: victim,
            at_unix_nanos: TS + 1,
        });
        db.apply(1, TS + 1_000_000_000, &payload).unwrap();
        let after = {
            let rtxn = db.read_txn().unwrap();
            let table = rtxn.open_table(STATEMENTS_TABLE).unwrap();
            table
                .get(&before.statement_id_bytes)
                .unwrap()
                .unwrap()
                .value()
        };
        assert!(after.is_tombstoned());
        assert_eq!(after.tombstoned_at_unix_nanos, Some(TS + 1));
        assert_eq!(after.state_since_unix_nanos, TS + 1);
        assert_eq!(after.record_invalidated_at_unix_nanos, Some(TS + 1));
        assert_eq!(after.confidence, 0.0);
        db.apply(1, TS + 2_000_000_000, &payload).unwrap();
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(STATEMENTS_TABLE).unwrap();
        assert_eq!(
            table
                .get(&before.statement_id_bytes)
                .unwrap()
                .unwrap()
                .value(),
            after,
        );
    }

    #[test]
    fn reclaim_decrements_space_tombstone_count_once_and_preserves_live_count() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let enc = sample_encode(1, 1);
        let victim = enc.memory_id;
        let mut other = sample_encode(2, 1);
        other.request_id = rid(2);
        db.apply(1, TS, &WalPayload::Encode(enc)).unwrap();
        db.apply(2, TS + 1, &WalPayload::Encode(other)).unwrap();
        soft_forget(&db, 3, TS + 2, victim, 1);
        let counts = || {
            let space = crate::registry::space_get(&db.read_txn().unwrap(), 1, aid(1).into())
                .unwrap()
                .unwrap();
            (
                space.memory_count,
                space.tombstone_count,
                space.rows_scanned(),
            )
        };
        assert_eq!(counts(), (1, 1, 2));

        reclaim(&db, 4, victim);
        assert_eq!(counts(), (1, 0, 1));
        reclaim(&db, 4, victim);
        assert_eq!(counts(), (1, 0, 1));
        soft_forget(&db, 5, TS + 4, mid(2, 1), 1);
        assert_eq!(counts(), (0, 1, 1));
        reclaim(&db, 6, mid(2, 1));
        assert_eq!(counts(), (0, 0, 0));
        reclaim(&db, 6, mid(2, 1));
        assert_eq!(counts(), (0, 0, 0));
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
        let wtxn = db.write_txn().unwrap();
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
        wtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)
            .unwrap()
            .insert(
                &(
                    namespace_id,
                    space_id_bytes,
                    victim.to_be_bytes(),
                    STATEMENT,
                ),
                &(),
            )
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
            let pointer =
                has_pointer.then(|| VectorPointer::new(1, 0, 0, SealedUnder::Space).unwrap());
            let wtxn = db.write_txn().unwrap();
            if let Some(pointer) = pointer {
                memory_vector_pointer_put(&wtxn, id, pointer).unwrap();
            }
            wtxn.commit().unwrap();
            assert_eq!(
                memory_vector_pointer_get(&db.read_txn().unwrap(), id).unwrap(),
                pointer,
            );

            reclaim(&db, 2, id);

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
        for definition in [TEXTS_TABLE, MEMORY_ARTIFACTS_TABLE, MEMORY_VECTORS_TABLE] {
            assert!(rtxn
                .open_table(definition)
                .unwrap()
                .get(&key)
                .unwrap()
                .is_none());
        }
        // The pair matters: a payload row whose scope-index entry is gone
        // is an orphan nothing can enumerate and nothing collects.
        assert!(rtxn
            .open_table(MEMORIES_BY_SCOPE_TABLE)
            .unwrap()
            .get(&scope_key)
            .unwrap()
            .is_none());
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

    #[test]
    fn reclaim_returns_the_store_to_the_counts_it_held_before_the_memory() {
        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        let keeper_enc = sample_encode(1, 1);
        let keeper = keeper_enc.memory_id;
        db.apply(1, TS, &WalPayload::Encode(keeper_enc)).unwrap();
        let before = table_counts(&db);

        let mut enc = sample_encode(2, 1);
        enc.request_id = rid(2);
        let victim = enc.memory_id;
        let namespace_id = enc.namespace_id.raw();
        let space_id_bytes = enc.space_id.into();
        db.apply(2, TS + 1, &WalPayload::Encode(enc)).unwrap();
        seed_artifact(&db, victim);
        soft_forget(&db, 3, TS + 2, victim, 1);
        // NOTE: The other memory's forward mirror is omitted here because it
        // survives reclamation by contract; the preceding test pins that residue.
        seed_residuals(&db, victim, keeper, namespace_id, space_id_bytes, false);
        reclaim(&db, 4, victim);
        let after = table_counts(&db);

        let expected_growth: &[(&str, u64)] = &[
            // Encode and FORGET each retain a response; reclaim has no request id.
            ("idempotency", 2),
            // The retirement row keeps the next occupant above the reclaimed version.
            ("slot_versions", 1),
            // The recovery watermark occupies one row, rewritten in place.
            ("next_lsn", 0),
            // The extraction trigger is the extractor worker's row: it is
            // reaped when that memory's extraction commits, and neither
            // reclamation path takes it. A memory reclaimed before its
            // extraction ever ran leaves one behind on both paths, so it is
            // convergent residue rather than a missing teardown step.
            ("extraction_queue", 1),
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
                 expected delta={delta}; \
                 unexpected growth identifies a missing reclaim teardown step",
            );
        }
    }
}
