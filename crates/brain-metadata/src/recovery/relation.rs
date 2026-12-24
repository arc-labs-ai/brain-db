//! Recovery apply paths for typed-relation WAL payloads.
//!
//! A relation create replays through the same `relation_create` the live
//! write path runs, so recovery settles on the state the write settled on:
//! both endpoint entities must be registered, the relation type must be
//! registered, declared endpoint types are enforced and an inverted pair is
//! exchanged, a symmetric relation's endpoints are canonicalised, a
//! byte-identical active edge deduplicates, and a single cardinality
//! conflict supersedes the row it retires instead of standing beside it.
//!
//! A supersede and a tombstone replay through `relation_supersede` and
//! `relation_tombstone` for the same reason: the replacement joins the chain
//! the retired row heads, a tombstoned or already-superseded row refuses a
//! second supersession, a replacement of a different relation type is
//! refused, and the caller's scope must own the row it retires.
//!
//! The WAL records a mutation before the apply rules on it, so a mutation the
//! write path refused is journalled with the same bytes as one it accepted.
//! Replay reproduces the refusal: the record is skipped with a warning
//! naming its LSN and relation id, rather than writing a relation the API
//! never accepted or refusing to boot over a request the API handled
//! correctly.
//!
//! The tenant wall is part of that. Every relation record carries the
//! `(namespace, space)` its write ran under, and replay touches only rows
//! that scope owns — a create and a supersession write under it, and a
//! tombstone retires a sidecar only when that sidecar belongs to it. A
//! record naming another tenant's relation is a skip, so recovery can never
//! perform a cross-tenant write the API refused.
//!
//! A relation keeps its session, evidence index, session index, sidecar row,
//! qualifications and unified edge rows across recovery. A record that
//! replays twice settles on one row.
//!
//! Properties arrive sealed under the contributing subject's data key.
//! Replay copies ciphertext rather than re-sealing: a destroyed key and an
//! absent key are different answers. The row retains its subject and binding,
//! and the first properties read enforces key availability.

use brain_core::{ExtractorId, NodeRef, Relation, RelationId};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::{
    RelationLinkPayload, RelationSupersedePayload, RelationTombstonePayload,
};
use redb::{ReadableTable, WriteTransaction};

use crate::db::MetadataDb;
use crate::relation::ops::{
    relation_create, relation_supersede, relation_tombstone, RelationOpError,
};
use crate::tables::entity_mention::MentionSeal;
use crate::tables::entity_mention::SubjectId;
use crate::tables::relation::{RelationAttribution, RELATION_METADATA_TABLE};
use crate::tables::scope::{DeclScope, RowScope};

use super::{names_another_tenants_row, transient};

/// The producer's sealed properties in the WAL's opaque byte
/// representation.
///
/// The encoding carries which key the properties are under, so a replay
/// restores the pairing the producer wrote rather than inferring one from
/// the record's subject field.
pub fn encode_properties(properties: Option<&MentionSeal>) -> Vec<u8> {
    properties
        .map(|p| {
            rkyv::to_bytes::<rkyv::rancor::Error>(p)
                .expect("MentionSeal is rkyv-serializable")
                .into_vec()
        })
        .unwrap_or_default()
}

/// The sealed properties a relation record carries, still ciphertext.
///
/// Decodes only. Whether the keying the blob declares is legal for the
/// record's subject and space is decided once, by
/// [`crate::tables::relation::seal_relation_properties`] on the
/// [`RelationAttribution::Sealed`] path, which is the same gate a live
/// write passes.
fn decode_properties(p: &RelationLinkPayload) -> Result<Option<MentionSeal>, MetadataSinkError> {
    if p.sealed_properties.is_empty() {
        return Ok(None);
    }
    let mut bytes = rkyv::util::AlignedVec::<16>::with_capacity(p.sealed_properties.len());
    bytes.extend_from_slice(&p.sealed_properties);
    rkyv::from_bytes::<MentionSeal, rkyv::rancor::Error>(&bytes)
        .map(Some)
        .map_err(|e| MetadataSinkError::Corruption(format!("relation sealed properties: {e}")))
}

impl super::RelationReplay for MetadataDb {
    fn apply_relation_link(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &RelationLinkPayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        {
            replay_relation_create(&wtxn, lsn, p, timestamp_ns)?;
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    fn apply_relation_supersede(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &RelationSupersedePayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        {
            replay_relation_supersede(&wtxn, lsn, p, timestamp_ns)?;
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    /// Replay a `RelationTombstone` payload through the `relation_tombstone`
    /// the live write path runs: the sidecar flips `tombstoned` and
    /// `is_current`, the unified edge row stays, and a row already
    /// tombstoned keeps the timestamp of the tombstone that retired it.
    ///
    /// Replay retires only a sidecar the record's own tenant owns. A
    /// tombstone naming a relation in another `(namespace, space)` is
    /// refused the way the write path refused it — the row it names stays
    /// current — and a tombstone naming no sidecar writes nothing. Either
    /// way one warning names the LSN and the relation id, and the boot
    /// completes.
    fn apply_relation_tombstone(
        &self,
        lsn: u64,
        p: &RelationTombstonePayload,
    ) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        {
            let owner = {
                let sidecar = wtxn
                    .open_table(RELATION_METADATA_TABLE)
                    .map_err(transient)?;
                let row = sidecar
                    .get(&p.relation_id.to_bytes())
                    .map_err(transient)?
                    .map(|g| g.value());
                row.map(|row| row.scope())
            };
            if names_another_tenants_row(owner, tombstone_scope(p)) {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    skipped_id = ?p.relation_id,
                    space_id = ?p.space_id,
                    reason = %p.reason,
                    at_unix_nanos = p.at_unix_nanos,
                    refusal = "relation belongs to another tenant",
                    "replayed relation tombstone refused at write time; skipping",
                );
            } else {
                match relation_tombstone(&wtxn, p.relation_id, p.at_unix_nanos) {
                    Ok(()) => {}
                    Err(e) if relation_rejection_is_replayable(&e) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            skipped_id = ?p.relation_id,
                            space_id = ?p.space_id,
                            reason = %p.reason,
                            at_unix_nanos = p.at_unix_nanos,
                            refusal = %e,
                            "replayed relation tombstone refused at write time; skipping",
                        );
                    }
                    Err(e) => {
                        return Err(MetadataSinkError::Corruption(format!(
                            "relation_tombstone: {e}"
                        )));
                    }
                }
            }
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }
}

/// Whether a relation-op rejection during replay means the record does not
/// apply, rather than that the store is damaged.
///
/// The WAL records a mutation before the apply rules on it, so a mutation the
/// API refused is in the log carrying the same bytes as one it accepted.
/// Replay reproduces the refusal by skipping the record: the invariant the
/// refusal protects is already held by the state that legitimately holds it,
/// and refusing to boot instead retires the whole shard over one request the
/// API handled correctly, on every boot, with no repair path. Schema and
/// entity movement reach the same place — a dropped relation type, or an
/// endpoint entity the reclaim sweep has since removed, leaves every record
/// naming it replaying into a rejection.
///
/// An absent sidecar is one of those refusals. A create the API refused is
/// skipped on replay, so the supersede and tombstone records that still name
/// that relation meet no row.
///
/// A record naming another tenant's relation never reaches this
/// classification: the tenant wall refuses it before the op runs.
///
/// Storage, table, edge and registry faults stay corruption: those say the
/// substrate is wrong rather than that the request was.
fn relation_rejection_is_replayable(e: &RelationOpError) -> bool {
    match e {
        RelationOpError::NotFound(_)
        | RelationOpError::AlreadyExists(_)
        | RelationOpError::UnknownRelationType(_)
        | RelationOpError::UnknownEntity(_)
        | RelationOpError::InvalidArgument(_)
        | RelationOpError::AlreadySuperseded(_, _)
        | RelationOpError::AlreadyTombstoned(_)
        | RelationOpError::TypeMismatch { .. }
        | RelationOpError::EndpointMismatch
        | RelationOpError::CardinalityViolation { .. }
        | RelationOpError::EndpointTypeViolation { .. } => true,
        // A hierarchy edge that would close a cycle is a refused request, not
        // a broken substrate: the record names an edge the API also refuses.
        // A hierarchy the engine could not consult is the substrate failing.
        RelationOpError::Hierarchy(h) => matches!(
            h,
            crate::schema::hierarchy::HierarchyError::WouldCloseCycle { .. }
        ),
        RelationOpError::Properties(_) => false,
        RelationOpError::Storage(_)
        | RelationOpError::Table(_)
        | RelationOpError::EdgeOp(_)
        | RelationOpError::EdgeKey(_)
        | RelationOpError::RelationTypeOp(_)
        | RelationOpError::EntityOp(_) => false,
    }
}

/// Replay one [`RelationLinkPayload`] through the `relation_create` the live
/// write path runs, inside the caller's write txn. Caller commits.
///
/// A relation already present at this id is left as it stands, so a record
/// that replays twice settles on one row. A create `relation_create` refuses
/// writes nothing and is logged at warn with its LSN, its relation id and the
/// refusal — the relation id being the only handle an operator has on the
/// write that produced the record.
fn replay_relation_create(
    wtxn: &WriteTransaction,
    lsn: u64,
    p: &RelationLinkPayload,
    now_unix_nanos: u64,
) -> Result<(), MetadataSinkError> {
    {
        let sidecar = wtxn
            .open_table(RELATION_METADATA_TABLE)
            .map_err(transient)?;
        if sidecar
            .get(&p.relation_id.to_bytes())
            .map_err(transient)?
            .is_some()
        {
            return Ok(());
        }
    }
    // A relation created as the root of its own chain carries version 1.
    let relation = relation_from_payload(wtxn, p, now_unix_nanos, 1)?;
    let properties = decode_properties(p)?;
    // Copy ciphertext rather than re-sealing: a destroyed key and an absent
    // key are different answers; the first read enforces key availability.
    match relation_create(
        wtxn,
        payload_scope(p),
        &RelationAttribution::Sealed {
            subject: p.subject.map(SubjectId::from_bytes),
            properties: properties.as_ref(),
        },
        p.session_id,
        &relation,
        now_unix_nanos,
    ) {
        Ok(_) => Ok(()),
        Err(e) if relation_rejection_is_replayable(&e) => {
            tracing::warn!(
                target: "brain_metadata::recovery",
                lsn,
                skipped_id = ?p.relation_id,
                from_entity = ?relation.from_entity,
                to_entity = ?relation.to_entity,
                relation_type = ?relation.relation_type,
                refusal = %e,
                "replayed relation create refused at write time; skipping",
            );
            Ok(())
        }
        Err(e) => Err(MetadataSinkError::Corruption(format!(
            "relation_create: {e}"
        ))),
    }
}

/// The `(namespace, space)` scope a relation payload's rows belong to. The
/// payload carries the scope the write ran under, so replay re-stamps the
/// same one.
fn payload_scope(p: &RelationLinkPayload) -> RowScope {
    RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id))
}

/// The `(namespace, space)` tenant a relation tombstone was issued by. Only
/// a sidecar owned by that tenant is the record's to retire.
fn tombstone_scope(p: &RelationTombstonePayload) -> RowScope {
    RowScope::from_bytes(p.namespace_id.raw(), <[u8; 16]>::from(p.space_id))
}

/// Replay one [`RelationSupersedePayload`] through the `relation_supersede`
/// the live write path runs, inside the caller's write txn. Caller commits.
///
/// `relation_supersede` stamps the chain position: the replacement carries
/// version one past the row it retires, so a relation superseded N times
/// comes back at version N + 1, it supersedes the retired id, it joins that
/// row's chain root, and it inherits the symmetry the relation type declares.
/// The retired row keeps its unified edge row and goes `is_current = 0` with
/// `valid_to` defaulting to the replacement's extracted_at; relation history
/// walks the sidecar chain.
///
/// A replacement already present at its id means the supersession ran, so a
/// record that replays twice settles on one chain. A supersession
/// `relation_supersede` refuses writes nothing and is logged at warn with its
/// LSN, both relation ids, the endpoints, the type and the refusal — the ids
/// being the only handle an operator has on the write that produced the
/// record.
fn replay_relation_supersede(
    wtxn: &WriteTransaction,
    lsn: u64,
    p: &RelationSupersedePayload,
    now_unix_nanos: u64,
) -> Result<(), MetadataSinkError> {
    {
        let sidecar = wtxn
            .open_table(RELATION_METADATA_TABLE)
            .map_err(transient)?;
        if sidecar
            .get(&p.new.relation_id.to_bytes())
            .map_err(transient)?
            .is_some()
        {
            return Ok(());
        }
    }
    // The chain position is `relation_supersede`'s to stamp, so the version
    // handed in is the placeholder a root would carry.
    let replacement = relation_from_payload(wtxn, &p.new, now_unix_nanos, 1)?;
    let properties = decode_properties(&p.new)?;
    match relation_supersede(
        wtxn,
        payload_scope(&p.new),
        &RelationAttribution::Sealed {
            subject: p.new.subject.map(SubjectId::from_bytes),
            properties: properties.as_ref(),
        },
        p.new.session_id,
        p.old_relation_id,
        &replacement,
        now_unix_nanos,
    ) {
        Ok(_) => Ok(()),
        Err(e) if relation_rejection_is_replayable(&e) => {
            tracing::warn!(
                target: "brain_metadata::recovery",
                lsn,
                superseded_id = ?p.old_relation_id,
                skipped_id = ?p.new.relation_id,
                from_entity = ?replacement.from_entity,
                to_entity = ?replacement.to_entity,
                relation_type = ?replacement.relation_type,
                refusal = %e,
                "replayed relation supersede refused at write time; skipping",
            );
            Ok(())
        }
        Err(e) => Err(MetadataSinkError::Corruption(format!(
            "relation_supersede: {e}"
        ))),
    }
}

/// Rebuild the [`Relation`] a payload describes, resolving its relation type
/// and chain position. `version` is the chain position the relation occupies.
fn relation_from_payload(
    wtxn: &WriteTransaction,
    p: &RelationLinkPayload,
    now_unix_nanos: u64,
    version: u32,
) -> Result<Relation, MetadataSinkError> {
    // Schemaless path: the relation type wasn't interned at WAL-append
    // time, so re-resolve it here. Deterministic in LSN order; idempotent.
    let relation_type_id = match &p.relation_type_intern_hint {
        None => p.relation_type_id,
        // The payload carries the space the create ran under, so replay
        // re-interns in that scope. Re-interning at the namespace base would
        // plant a space's own vocabulary where every sibling space resolves
        // it.
        Some((namespace, name)) => crate::relation::types::relation_type_intern_or_get(
            wtxn,
            DeclScope::space(namespace, p.space_id.into()),
            name,
            /* first_seen_lsn */ 0,
            now_unix_nanos,
        )
        .map_err(|e| MetadataSinkError::Corruption(format!("relation_type_intern_or_get: {e}")))?,
    };

    // A root relation's chain_root is its own id; a replacement inherits the
    // chain it joins.
    let carried_chain_root = p.chain_root.to_bytes();
    let chain_root_bytes = if p.supersedes.is_none() && carried_chain_root == [0u8; 16] {
        p.relation_id.to_bytes()
    } else {
        carried_chain_root
    };
    let (from_entity, to_entity) = match (p.from, p.to) {
        (NodeRef::Entity(a), NodeRef::Entity(b)) => (a, b),
        _ => {
            return Err(MetadataSinkError::Corruption(format!(
                "relation_link: relation {:?} endpoints are not entities",
                p.relation_id
            )))
        }
    };
    let relation = Relation {
        id: p.relation_id,
        relation_type: relation_type_id,
        from_entity,
        to_entity,
        open_label: None,
        properties_blob: Vec::new(),
        confidence: p.confidence,
        polarity: p.polarity,
        modality: p.modality,
        evidence: p.evidence.clone(),
        extractor_id: ExtractorId::from(p.extractor_id),
        extracted_at_unix_nanos: p.extracted_at_unix_nanos,
        asserted_by: p
            .subject
            .map(crate::tables::entity_mention::SubjectId::from_bytes),
        valid_from_unix_nanos: p.valid_from_unix_nanos,
        valid_to_unix_nanos: p.valid_to_unix_nanos,
        version,
        superseded_by: None,
        supersedes: p.supersedes,
        chain_root: RelationId::from(chain_root_bytes),
        tombstoned: false,
        tombstoned_at_unix_nanos: None,
        is_symmetric: p.is_symmetric,
    };
    Ok(relation)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::relation::ops::{relation_list_in_session, RelationListFilter};
    use crate::tables::edge::EDGES_TABLE;
    use crate::tables::relation::{RELATIONS_BY_SESSION_TABLE, RELATION_BY_EVIDENCE_TABLE};
    use brain_core::nodes::assertion::{Modality, Polarity};
    use brain_core::{
        canonical_pair, Cardinality, EntityId, MemoryId, NamespaceId, RelationTypeId, SessionId,
        SpaceId,
    };
    use brain_storage::recovery::MetadataSink;
    use brain_storage::wal::payload::{RelationLinkPayload, RelationSupersedePayload, WalPayload};

    const TS: u64 = 1_700_000_000_000_000_000;

    fn relation_id(byte: u8) -> RelationId {
        let mut bytes = [0u8; 16];
        bytes[15] = byte;
        RelationId::from(bytes)
    }

    fn entity_id(byte: u8) -> EntityId {
        let mut bytes = [0u8; 16];
        bytes[15] = byte;
        EntityId::from(bytes)
    }

    /// Register the endpoints and the relation type a `RelationLink` replay
    /// reads, then return the interned type id.
    fn seed_prereqs(db: &MetadataDb, endpoints: &[u8], is_symmetric: bool) -> RelationTypeId {
        seed_prereqs_with(db, endpoints, Cardinality::ManyToMany, is_symmetric)
    }

    fn seed_prereqs_with(
        db: &MetadataDb,
        endpoints: &[u8],
        cardinality: Cardinality,
        is_symmetric: bool,
    ) -> RelationTypeId {
        let ids: Vec<EntityId> = endpoints.iter().copied().map(entity_id).collect();
        crate::recovery::relation_prereqs::register(
            db,
            scope(),
            "recovery",
            "knows",
            cardinality,
            is_symmetric,
            &ids,
        )
    }

    fn sample_relation_link(
        relation_byte: u8,
        session_id: SessionId,
        ty: RelationTypeId,
    ) -> RelationLinkPayload {
        RelationLinkPayload {
            relation_id: relation_id(relation_byte),
            from: NodeRef::Entity(entity_id(1)),
            to: NodeRef::Entity(entity_id(2)),
            relation_type_id: ty,
            chain_root: relation_id(relation_byte),
            confidence: 0.92,
            polarity: Polarity::Affirmed,
            modality: Modality::Actual,
            valid_from_unix_nanos: Some(TS),
            valid_to_unix_nanos: None,
            supersedes: None,
            evidence: vec![MemoryId::pack(1, 50, 1), MemoryId::pack(1, 51, 1)],
            extractor_id: 7,
            is_symmetric: false,
            sealed_properties: Vec::new(),
            subject: None,
            extracted_at_unix_nanos: TS,
            space_id: SpaceId::from([1; 16]),
            namespace_id: NamespaceId::from(5),
            session_id,
            relation_type_intern_hint: None,
        }
    }

    fn scope() -> RowScope {
        RowScope::from_bytes(NamespaceId::from(5).raw(), [1; 16])
    }

    #[test]
    fn a_replayed_relation_row_names_no_subject_and_carries_no_properties() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2], false);
        let payload = sample_relation_link(1, SessionId::from(31), ty);
        let relation_id = payload.relation_id;
        db.apply(TS, TS, &WalPayload::RelationLink(payload))
            .unwrap();

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let row = sidecar
            .get(&relation_id.to_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(row.asserted_by(), None);
        assert!(!row.has_properties());
    }

    #[test]
    fn a_replayed_relation_copies_sealed_properties_after_subject_key_destruction() {
        use crate::tables::entity_mention::{InMemoryEntityKeys, MentionKeyError};
        use crate::tables::relation::{relation_properties, seal_relation_properties};

        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb")).unwrap();
        let ty = seed_prereqs(&db, &[1, 2], false);
        let mut payload = sample_relation_link(1, SessionId::from(31), ty);
        let subject = SubjectId::from_bytes([0x33; 16]);
        let mut keys = InMemoryEntityKeys::new([0x5A; 32]);
        keys.mint_subject(subject).unwrap();
        let sealed = seal_relation_properties(
            scope(),
            payload.relation_id,
            payload.extracted_at_unix_nanos,
            b"since=2024-03-01",
            &RelationAttribution::Subject {
                subject,
                keys: &keys,
            },
        )
        .unwrap()
        .unwrap();
        payload.sealed_properties = encode_properties(Some(&sealed));
        payload.subject = Some(subject.to_bytes());
        let relation_id = payload.relation_id;
        let mut replacement = sample_relation_link(2, SessionId::from(31), ty);
        replacement.extracted_at_unix_nanos = TS + 10;
        replacement.subject = Some(subject.to_bytes());
        let replacement_sealed = seal_relation_properties(
            scope(),
            replacement.relation_id,
            replacement.extracted_at_unix_nanos,
            b"since=2025-03-01",
            &RelationAttribution::Subject {
                subject,
                keys: &keys,
            },
        )
        .unwrap()
        .unwrap();
        replacement.sealed_properties = encode_properties(Some(&replacement_sealed));
        let replacement_id = replacement.relation_id;
        assert!(keys.destroy_subject(subject));

        db.apply(TS, TS + 1, &WalPayload::RelationLink(payload.clone()))
            .unwrap();
        db.apply(TS + 1, TS + 2, &WalPayload::RelationLink(payload))
            .unwrap();
        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let row = sidecar
            .get(&relation_id.to_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(row.asserted_by(), Some(subject));
        assert_eq!(row.sealed_properties, Some(sealed));
        assert_eq!(row.extracted_at_unix_nanos, TS);
        assert_eq!(
            relation_properties(&keys, scope(), relation_id, &row),
            Err(MentionKeyError::NoSubjectKey)
        );
        drop(sidecar);
        drop(rtxn);
        let supersede = WalPayload::RelationSupersede(RelationSupersedePayload {
            old_relation_id: relation_id,
            new: replacement,
        });
        db.apply(TS + 2, TS + 20, &supersede).unwrap();
        db.apply(TS + 3, TS + 30, &supersede).unwrap();
        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let row = sidecar
            .get(&replacement_id.to_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(row.asserted_by(), Some(subject));
        assert_eq!(row.sealed_properties, Some(replacement_sealed));
        assert_eq!(row.extracted_at_unix_nanos, TS + 10);
        assert_eq!(
            relation_properties(&keys, scope(), replacement_id, &row),
            Err(MentionKeyError::NoSubjectKey)
        );
    }

    #[test]
    fn replayed_relation_is_reachable_by_a_session_scoped_read() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2], false);
        let payload = sample_relation_link(1, SessionId::from(31), ty);
        let relation_id = payload.relation_id;

        db.apply(TS, TS, &WalPayload::RelationLink(payload))
            .unwrap();

        let rtxn = db.read_txn().unwrap();
        let rows = relation_list_in_session(
            &rtxn,
            scope(),
            SessionId::from(31),
            &RelationListFilter::default(),
            false,
        )
        .unwrap();
        assert_eq!(
            rows.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![relation_id]
        );
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        assert_eq!(
            sidecar
                .get(&relation_id.to_bytes())
                .unwrap()
                .unwrap()
                .value()
                .session_id,
            31
        );
    }

    #[test]
    fn replayed_relation_with_no_session_is_reachable_only_by_the_default_session_read() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2, 9], false);
        let payload = sample_relation_link(2, SessionId::NONE, ty);
        let relation_id = payload.relation_id;

        // A relation in a named session shares the shard: the default-session
        // read must not reach it, and a named-session read must not reach the
        // sessionless row.
        let mut named = sample_relation_link(3, SessionId::from(31), ty);
        named.to = NodeRef::Entity(entity_id(9));
        let named_id = named.relation_id;

        db.apply(TS, TS, &WalPayload::RelationLink(payload))
            .unwrap();
        db.apply(TS + 1, TS + 1, &WalPayload::RelationLink(named))
            .unwrap();

        let rtxn = db.read_txn().unwrap();
        let filter = RelationListFilter::default();
        assert_eq!(
            relation_list_in_session(&rtxn, scope(), SessionId::NONE, &filter, false)
                .unwrap()
                .iter()
                .map(|r| r.id)
                .collect::<Vec<_>>(),
            vec![relation_id]
        );
        assert_eq!(
            relation_list_in_session(&rtxn, scope(), SessionId::from(31), &filter, false)
                .unwrap()
                .iter()
                .map(|r| r.id)
                .collect::<Vec<_>>(),
            vec![named_id]
        );
        assert!(
            relation_list_in_session(&rtxn, scope(), SessionId::from(99), &filter, false)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn replayed_relation_supersede_indexes_the_replacement_in_its_session() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2], false);
        let old = sample_relation_link(3, SessionId::from(31), ty);
        let old_id = old.relation_id;
        db.apply(TS, TS, &WalPayload::RelationLink(old)).unwrap();

        let mut new = sample_relation_link(4, SessionId::from(31), ty);
        new.supersedes = Some(old_id);
        new.chain_root = old_id;
        let new_id = new.relation_id;
        db.apply(
            TS + 1,
            TS + 1,
            &WalPayload::RelationSupersede(RelationSupersedePayload {
                old_relation_id: old_id,
                new,
            }),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        let rows = relation_list_in_session(
            &rtxn,
            scope(),
            SessionId::from(31),
            &RelationListFilter::default(),
            false,
        )
        .unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().any(|r| r.id == old_id));
        assert!(rows.iter().any(|r| r.id == new_id));
        let by_session = rtxn.open_table(RELATIONS_BY_SESSION_TABLE).unwrap();
        assert!(by_session
            .get(&(
                scope().namespace_id,
                scope().space_id_bytes,
                31,
                new_id.to_bytes()
            ))
            .unwrap()
            .is_some());
    }

    #[test]
    fn replayed_relation_supersede_settles_on_one_chain_when_it_replays_twice() {
        // Recovery re-runs every record above the checkpoint watermark, so a
        // crash mid-replay re-applies the supersession. The second pass
        // leaves the chain exactly as the first did.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2], false);
        let old = sample_relation_link(50, SessionId::from(31), ty);
        let old_id = old.relation_id;
        db.apply(TS, TS, &WalPayload::RelationLink(old)).unwrap();

        let mut new = sample_relation_link(51, SessionId::from(31), ty);
        new.extracted_at_unix_nanos = TS + 1;
        new.valid_from_unix_nanos = Some(TS + 1);
        new.supersedes = Some(old_id);
        new.chain_root = old_id;
        let new_id = new.relation_id;
        let supersede = WalPayload::RelationSupersede(RelationSupersedePayload {
            old_relation_id: old_id,
            new,
        });

        db.apply(TS + 1, TS + 1, &supersede).unwrap();
        // A crash mid-replay re-applies the record. That is ordinary
        // recovery, not a refusal, so it settles on the same chain and
        // leaves the operator's log quiet.
        let (outcome, events) =
            crate::recovery::log_capture::capture(|| db.apply(TS + 1, TS + 2, &supersede));
        outcome.unwrap();
        crate::recovery::log_capture::no_recovery_warnings(&events);

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let old_meta = sidecar.get(&old_id.to_bytes()).unwrap().unwrap().value();
        let new_meta = sidecar.get(&new_id.to_bytes()).unwrap().unwrap().value();
        assert_eq!(old_meta.superseded_by_bytes, Some(new_id.to_bytes()));
        assert_eq!(
            old_meta.valid_to_unix_nanos,
            Some(TS + 1),
            "the retired row ends where the relation that retired it starts",
        );
        assert_eq!(new_meta.version, 2, "the chain does not advance twice");
        assert_eq!(
            sidecar
                .iter()
                .unwrap()
                .filter(|row| row.as_ref().unwrap().1.value().is_current == 1)
                .count(),
            1,
        );
        assert_eq!(
            rtxn.open_table(EDGES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            2,
            "one edge per relation, not a duplicate for the re-replay",
        );
    }

    #[test]
    fn replayed_supersession_chain_keeps_counting_past_version_two() {
        // A relation superseded three times comes back at version 4: each
        // replacement is one past the row it retires, so the version a
        // client reads after recovery is the number of times the claim has
        // been restated.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2], false);
        let root = sample_relation_link(10, SessionId::from(31), ty);
        let root_id = root.relation_id;
        db.apply(TS, TS, &WalPayload::RelationLink(root)).unwrap();

        let mut current = root_id;
        for (step, byte) in [11u8, 12, 13].into_iter().enumerate() {
            let mut new = sample_relation_link(byte, SessionId::from(31), ty);
            new.supersedes = Some(current);
            new.chain_root = root_id;
            let new_id = new.relation_id;
            let lsn = TS + step as u64 + 1;
            db.apply(
                lsn,
                lsn,
                &WalPayload::RelationSupersede(RelationSupersedePayload {
                    old_relation_id: current,
                    new,
                }),
            )
            .unwrap();
            current = new_id;
        }

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let version_of = |id: RelationId| {
            sidecar
                .get(&id.to_bytes())
                .unwrap()
                .expect("replayed relation present")
                .value()
                .version
        };
        assert_eq!(version_of(root_id), 1, "the chain root is version 1");
        assert_eq!(version_of(relation_id(11)), 2);
        assert_eq!(version_of(relation_id(12)), 3);
        assert_eq!(
            version_of(relation_id(13)),
            4,
            "the third replacement is version 4, not a flat 2"
        );
    }

    #[test]
    fn replayed_relation_keeps_its_evidence_and_edge_rows() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2], false);
        let mut asymmetric = sample_relation_link(5, SessionId::from(31), ty);
        asymmetric.polarity = Polarity::Denied;
        asymmetric.modality = Modality::Scheduled;
        db.apply(TS, TS, &WalPayload::RelationLink(asymmetric))
            .unwrap();
        {
            let rtxn = db.read_txn().unwrap();
            let filter = RelationListFilter::default();
            for rows in [
                crate::relation::ops::relation_list_from(&rtxn, scope(), entity_id(1), &filter),
                crate::relation::ops::relation_list_to(&rtxn, scope(), entity_id(2), &filter),
            ] {
                let rows = rows.unwrap();
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0].polarity, Polarity::Denied);
                assert_eq!(rows[0].modality, Modality::Scheduled);
                assert_eq!(rows[0].from_entity, entity_id(1));
                assert_eq!(rows[0].to_entity, entity_id(2));
            }
            assert_eq!(
                rtxn.open_table(RELATION_BY_EVIDENCE_TABLE)
                    .unwrap()
                    .iter()
                    .unwrap()
                    .count(),
                2
            );
            assert_eq!(
                rtxn.open_table(EDGES_TABLE)
                    .unwrap()
                    .iter()
                    .unwrap()
                    .count(),
                1
            );
        }

        let symmetric_dir = tempfile::tempdir().unwrap();
        let symmetric_db = MetadataDb::open(symmetric_dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        // A relation's symmetry is the one its relation type declares.
        let symmetric_ty = seed_prereqs(&symmetric_db, &[3, 4], true);
        let mut symmetric = sample_relation_link(6, SessionId::from(31), symmetric_ty);
        symmetric.from = NodeRef::Entity(entity_id(3));
        symmetric.to = NodeRef::Entity(entity_id(4));
        symmetric_db
            .apply(TS, TS, &WalPayload::RelationLink(symmetric))
            .unwrap();
        let rtxn = symmetric_db.read_txn().unwrap();
        assert_eq!(
            rtxn.open_table(EDGES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            2
        );
    }
    #[test]
    fn a_create_refused_at_write_time_is_skipped_not_replayed() {
        // The endpoint entity is never registered, which is what the live
        // write path refuses the create on. Replay reproduces the refusal:
        // no row, and the boot survives the record.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1], false);
        let payload = sample_relation_link(7, SessionId::from(31), ty);
        let relation_id = payload.relation_id;

        db.apply(TS, TS, &WalPayload::RelationLink(payload))
            .expect("a refused create must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        assert!(
            rtxn.open_table(RELATION_METADATA_TABLE)
                .unwrap()
                .get(&relation_id.to_bytes())
                .unwrap()
                .is_none(),
            "replay must not create the relation the write path refused",
        );
        assert_eq!(
            rtxn.open_table(EDGES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0,
            "and no edge row either",
        );
    }

    /// What an operator sees when a refused tombstone replays: one warning
    /// on the recovery target naming the LSN, the relation id and the
    /// refusal. Those are the only handles on the write that produced the
    /// record, so a silent skip would leave the refusal untraceable.
    #[test]
    fn a_refused_tombstone_leaves_the_operator_one_traceable_warning() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2], false);
        // Seed one live relation so the sidecar table exists.
        db.apply(
            TS,
            TS,
            &WalPayload::RelationLink(sample_relation_link(40, SessionId::from(31), ty)),
        )
        .unwrap();

        let ghost = relation_id(41);
        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply(
                99,
                TS + 1,
                &WalPayload::RelationTombstone(RelationTombstonePayload {
                    relation_id: ghost,
                    reason: "ghost".into(),
                    at_unix_nanos: TS + 1,
                    space_id: SpaceId::from([1; 16]),
                    namespace_id: NamespaceId::from(5),
                }),
            )
        });
        outcome.expect("a refused tombstone must not fail the boot");

        let warning = crate::recovery::log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("99"));
        assert_eq!(
            warning.field("skipped_id"),
            Some(format!("{ghost:?}")).as_deref()
        );
        assert!(
            warning
                .field("refusal")
                .is_some_and(|r| r.contains("not found")),
            "the refusal text is what tells the operator why, got {:?}",
            warning.field("refusal"),
        );
        assert_eq!(warning.field("reason"), Some("ghost"));
    }

    /// The same for a refused supersession, which carries more handles: both
    /// relation ids, the endpoints and the type.
    #[test]
    fn a_refused_supersede_leaves_the_operator_one_traceable_warning() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2], false);
        db.apply(
            TS,
            TS,
            &WalPayload::RelationLink(sample_relation_link(42, SessionId::from(31), ty)),
        )
        .unwrap();

        let ghost = relation_id(43);
        let mut new_p = sample_relation_link(44, SessionId::from(31), ty);
        new_p.supersedes = Some(ghost);
        new_p.chain_root = ghost;
        let new_id = new_p.relation_id;

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply(
                100,
                TS + 1,
                &WalPayload::RelationSupersede(RelationSupersedePayload {
                    old_relation_id: ghost,
                    new: new_p,
                }),
            )
        });
        outcome.expect("a refused supersede must not fail the boot");

        let warning = crate::recovery::log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("100"));
        assert_eq!(
            warning.field("superseded_id"),
            Some(format!("{ghost:?}")).as_deref()
        );
        assert_eq!(
            warning.field("skipped_id"),
            Some(format!("{new_id:?}")).as_deref()
        );
        assert_eq!(
            warning.field("from_entity"),
            Some(format!("{:?}", entity_id(1))).as_deref()
        );
        assert_eq!(
            warning.field("to_entity"),
            Some(format!("{:?}", entity_id(2))).as_deref()
        );
        assert!(warning.field("relation_type").is_some());
        assert!(warning.field("refusal").is_some());
    }

    /// A relation-tombstone record issued by `issuer`.
    fn relation_tombstone_from(
        issuer: RowScope,
        relation_id: RelationId,
        reason: &str,
        at_unix_nanos: u64,
    ) -> WalPayload {
        WalPayload::RelationTombstone(RelationTombstonePayload {
            relation_id,
            reason: reason.to_owned(),
            at_unix_nanos,
            space_id: SpaceId::from(issuer.space_id_bytes),
            namespace_id: NamespaceId::from(issuer.namespace_id),
        })
    }

    /// The tenant wall on a relation tombstone replay. A record naming a
    /// sidecar another space owns retires nothing and the row stays current;
    /// the owner's own record, replayed in the same pass, still retires its
    /// sidecar. One warning names the LSN, the relation id and the refusal.
    #[test]
    fn a_relation_tombstone_from_a_sibling_space_is_skipped_and_the_owners_applies() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2, 3], false);

        let defended = sample_relation_link(60, SessionId::from(31), ty);
        let mut retired = sample_relation_link(61, SessionId::from(31), ty);
        retired.to = NodeRef::Entity(entity_id(3));
        let (defended_id, retired_id) = (defended.relation_id, retired.relation_id);
        db.apply(TS, TS, &WalPayload::RelationLink(defended))
            .unwrap();
        db.apply(TS + 1, TS + 1, &WalPayload::RelationLink(retired))
            .unwrap();

        let sibling = RowScope::from_bytes(NamespaceId::from(5).raw(), [9; 16]);
        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply(
                70,
                TS + 2,
                &relation_tombstone_from(sibling, defended_id, "intruder", TS + 2),
            )?;
            db.apply(
                71,
                TS + 3,
                &relation_tombstone_from(scope(), retired_id, "owner", TS + 3),
            )
        });
        outcome.expect("a cross-tenant tombstone must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let defended_row = sidecar
            .get(&defended_id.to_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(
            defended_row.tombstoned, 0,
            "replay must not retire a row the record's tenant does not own",
        );
        assert_eq!(defended_row.is_current, 1);
        assert_eq!(
            sidecar
                .get(&retired_id.to_bytes())
                .unwrap()
                .unwrap()
                .value()
                .tombstoned,
            1,
            "the owner's own tombstone still applies",
        );

        let warning = crate::recovery::log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("70"));
        assert_eq!(
            warning.field("skipped_id"),
            Some(format!("{defended_id:?}")).as_deref()
        );
        assert_eq!(
            warning.field("refusal"),
            Some("relation belongs to another tenant"),
        );
    }

    /// The namespace half of the relation wall, and that no scope value is a
    /// wildcard: a record from another namespace at the row's own space, and
    /// one carrying the system namespace with the all-zero space, both retire
    /// nothing.
    #[test]
    fn a_relation_tombstone_from_another_namespace_or_a_zero_scope_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs(&db, &[1, 2], false);
        let p = sample_relation_link(62, SessionId::from(31), ty);
        let rid = p.relation_id;
        db.apply(TS, TS, &WalPayload::RelationLink(p)).unwrap();

        // Same space as the row, different namespace.
        let other_namespace = RowScope::from_bytes(7, scope().space_id_bytes);
        let zero = RowScope::from_bytes(0, crate::tables::scope::SPACE_BASE);
        for (lsn, issuer) in [(80u64, other_namespace), (81, zero)] {
            let (outcome, events) = crate::recovery::log_capture::capture(|| {
                db.apply(
                    lsn,
                    TS + 1,
                    &relation_tombstone_from(issuer, rid, "intruder", TS + 1),
                )
            });
            outcome.expect("a cross-tenant tombstone must not fail the boot");
            assert_eq!(
                crate::recovery::log_capture::one_recovery_warning(&events).field("refusal"),
                Some("relation belongs to another tenant"),
            );
        }

        let rtxn = db.read_txn().unwrap();
        let row = rtxn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(&rid.to_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(
            row.tombstoned, 0,
            "neither another namespace nor a default scope owns this row",
        );
        assert_eq!(row.is_current, 1);
    }

    /// The fail-stop half of the relation contract: a storage, table or
    /// nested-op fault is the substrate being wrong, not the request, and
    /// must keep aborting recovery. A refusal the write path hands a caller
    /// stays a skip.
    #[test]
    fn storage_faults_are_fail_stop_and_refusals_are_skips() {
        use crate::entity::ops::EntityOpError;
        for substrate in [
            RelationOpError::Storage(redb::StorageError::Corrupted("page".into())),
            RelationOpError::Table(redb::TableError::TableDoesNotExist("relations".into())),
            RelationOpError::EntityOp(EntityOpError::MergeRedirectCycle(entity_id(1))),
        ] {
            assert!(
                !relation_rejection_is_replayable(&substrate),
                "{substrate} is damage an operator repairs, not a refused request",
            );
        }
        for refusal in [
            RelationOpError::NotFound(relation_id(1)),
            RelationOpError::AlreadyTombstoned(relation_id(1)),
            RelationOpError::AlreadySuperseded(relation_id(1), relation_id(2)),
            RelationOpError::UnknownEntity(entity_id(1)),
        ] {
            assert!(
                relation_rejection_is_replayable(&refusal),
                "{refusal} is a refusal the write path hands its caller",
            );
        }
    }

    #[test]
    fn a_create_naming_an_unregistered_relation_type_is_skipped_not_replayed() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        seed_prereqs(&db, &[1, 2], false);
        let payload = sample_relation_link(8, SessionId::from(31), RelationTypeId::from(9_999));
        let relation_id = payload.relation_id;

        db.apply(TS, TS, &WalPayload::RelationLink(payload))
            .expect("a refused create must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(&relation_id.to_bytes())
            .unwrap()
            .is_none());
    }

    #[test]
    fn a_cardinality_conflicting_create_supersedes_on_replay() {
        // `ManyToOne` admits one outgoing relation of the type per `from`
        // entity, so the second create retires the first instead of
        // standing beside it — and replay settles where the write did.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs_with(&db, &[1, 2, 3], Cardinality::ManyToOne, false);

        let first = sample_relation_link(20, SessionId::from(31), ty);
        let first_id = first.relation_id;
        db.apply(TS, TS, &WalPayload::RelationLink(first)).unwrap();

        // The writer journals every create as the root of its own chain;
        // the supersession is the apply layer's doing.
        let mut second = sample_relation_link(21, SessionId::from(31), ty);
        second.to = NodeRef::Entity(entity_id(3));
        let second_id = second.relation_id;
        db.apply(TS + 1, TS + 1, &WalPayload::RelationLink(second))
            .unwrap();

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let first_meta = sidecar.get(&first_id.to_bytes()).unwrap().unwrap().value();
        let second_meta = sidecar.get(&second_id.to_bytes()).unwrap().unwrap().value();
        assert_eq!(
            first_meta.is_current, 0,
            "the retired relation is not current"
        );
        assert_eq!(
            first_meta.superseded_by_bytes,
            Some(second_id.to_bytes()),
            "and points at the relation that retired it",
        );
        assert_eq!(second_meta.is_current, 1);
        assert_eq!(second_meta.supersedes_bytes, Some(first_id.to_bytes()));
        assert_eq!(second_meta.chain_root_bytes, first_id.to_bytes());
        assert_eq!(second_meta.version, 2);
        assert_eq!(
            sidecar
                .iter()
                .unwrap()
                .filter(|row| row.as_ref().unwrap().1.value().is_current == 1)
                .count(),
            1,
            "exactly one relation is current after replay",
        );
    }

    #[test]
    fn a_symmetric_create_comes_back_with_canonicalised_endpoints() {
        // A symmetric relation stores its endpoints in canonical order, so
        // a payload carrying them the other way round comes back ordered.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb"))
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_prereqs_with(&db, &[1, 2], Cardinality::ManyToMany, true);

        let mut payload = sample_relation_link(30, SessionId::from(31), ty);
        payload.from = NodeRef::Entity(entity_id(2));
        payload.to = NodeRef::Entity(entity_id(1));
        let relation_id = payload.relation_id;
        db.apply(TS, TS, &WalPayload::RelationLink(payload))
            .unwrap();

        let (want_from, want_to) = canonical_pair(entity_id(2), entity_id(1));
        let rtxn = db.read_txn().unwrap();
        let meta = rtxn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(&relation_id.to_bytes())
            .unwrap()
            .expect("replayed relation present")
            .value();
        assert_eq!(meta.from_bytes, want_from.to_bytes());
        assert_eq!(meta.to_bytes, want_to.to_bytes());
        assert_eq!(meta.is_symmetric, 1, "symmetry is the relation type's");
    }
}
