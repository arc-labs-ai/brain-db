//! Internal write helpers the extractor pipeline worker shares with
//! the wire-driven `STATEMENT_CREATE` / `RELATION_CREATE` handlers.
//!
//! These take a `WriteTransaction` directly so the worker's `apply_extraction`
//! can resolve entities, intern predicates / relation types, write
//! statements + relations + mention edges, and commit — all inside one
//! txn. The wire handlers compose the same primitives behind their
//! request-validation + event-emit boilerplate; this module is the
//! seam where the two paths meet.
//!
//! ## Why not call the wire handlers directly?
//!
//! Wire handlers consult `OpsContext` for the schema gate, emit
//! typed-graph events on the bus, and project to wire view types. The
//! worker doesn't need those steps — the schema filter runs upstream,
//! events fire via the parent ENCODE notification, and the
//! mention edge / statement / relation rows are the worker's only
//! desired side-effect. Calling the wire handler from the worker
//! would re-enter the metadata lock and duplicate events.

use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::{
    EntityId, ExtractorId, MemoryId, PredicateId, RelationId, RelationTypeId, SessionId,
    StatementId,
};
use brain_core::{Relation, Statement, StatementKind, StatementObject, SubjectRef};
use brain_metadata::relation::ops::{relation_create, RelationOpError};
use brain_metadata::statement::{pack_evidence_ids, statement_create, StatementOpError};
use brain_metadata::RowScope;
use brain_metadata::StatementWriteTransaction;
use redb::WriteTransaction;

/// What the worker hands to [`statement_create_internal`]. Mirrors
/// the wire `StatementCreateRequest` minus schema-gate / event fields.
#[derive(Debug, Clone)]
pub struct StatementCreatePayload {
    pub kind: StatementKind,
    /// The statement's subject — an entity, or the source memory itself
    /// (temporal Events). Pending subjects are produced only by the
    /// resolver, not this internal path.
    pub subject: SubjectRef,
    pub predicate: PredicateId,
    pub object: StatementObject,
    pub confidence: f32,
    /// Memories backing this statement. The worker typically emits one
    /// evidence id (the originating memory) but the slot accepts any
    /// length — the helper spills to an overflow row when it exceeds
    /// the inline cap.
    pub evidence_memory_ids: Vec<MemoryId>,
    pub extractor_id: ExtractorId,
    /// Schema version stamped on the row. The worker passes `0` when
    /// no schema is active for the memory's namespace (schemaless
    /// mode); the predicate row's `SchemaOrigin` tracks provenance.
    pub schema_version: u32,
    pub extracted_at_unix_nanos: u64,
    /// Per-statement statefulness flag (copied from the predicate
    /// registry for schema-declared rows by the caller).
    pub is_stateful: bool,
    /// Event time, in unix-nanos, for `kind == Event` statements. An Event
    /// is rejected at create without one (`validate_statement_shape`); every
    /// other kind must leave this `None`. Carries the resolved occurrence
    /// time for temporal (memory-subject) events so they persist instead of
    /// being dropped.
    pub event_at_unix_nanos: Option<u64>,
    /// The per-utterance session this statement is extracted from — the
    /// source memory's `session_id`. Stamped onto the statement row so a
    /// session-scoped read sees this statement with its session's memories.
    pub session_id: SessionId,
    /// Whether the extracted claim affirms its object or denies it.
    pub polarity: brain_core::Polarity,
    /// The end user whose memory asserted this claim, read off the source
    /// memory row. `None` stores the claim with no contributing end user.
    pub asserted_by: Option<brain_metadata::tables::entity_mention::SubjectId>,
    /// The tier of the write this extraction read. An extractor's output
    /// can never exceed it (§12a), so the caller states the source tier
    /// rather than the extractor claiming one of its own.
    pub tier: brain_core::TrustTier,
    /// The channel of the write this extraction read. A derived claim
    /// disputes nothing its own source already said, so it inherits the
    /// source's channel instead of opening a second one.
    pub writer: brain_core::WriterChannel,
}

/// Inputs for a relation projection. Qualification comes from the assertion.
#[derive(Debug, Clone)]
pub struct RelationCreatePayload {
    pub relation_type: RelationTypeId,
    pub from_entity: EntityId,
    pub to_entity: EntityId,
    pub polarity: Polarity,
    pub modality: Modality,
    pub confidence: f32,
    pub evidence_memory_ids: Vec<MemoryId>,
    pub extractor_id: ExtractorId,
    pub is_symmetric: bool,
    pub extracted_at_unix_nanos: u64,
    /// The per-utterance session this relation is extracted from — the
    /// source memory's `session_id`. Stamped onto the relation row.
    pub session_id: SessionId,
    /// The subject whose memory asserted this edge. A relation row belongs
    /// to that subject and is erased with its data key; `None` stores the
    /// edge unattributed and **refuses** its properties, because a property
    /// blob with no subject has no key an erasure could destroy.
    pub subject: Option<brain_metadata::tables::entity_mention::SubjectId>,
}

/// Build a `Statement` value from `payload` and call
/// [`statement_create`]. Returns the newly-allocated `StatementId`.
pub fn statement_create_internal(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    payload: &StatementCreatePayload,
) -> Result<StatementId, StatementOpError> {
    let id = StatementId::new();
    // The citing writer is the channel the extraction inherited from the write
    // it read (`payload.writer`), not an identity of the extractor's own. An
    // extractor corroborates nothing: it re-reads what one writer already
    // said, so its citations key to that writer and a second extractor over
    // the same memory adds no evidence.
    let evidence = pack_evidence_ids(
        wtxn,
        scope,
        payload.evidence_memory_ids.clone(),
        payload.writer.source_group(),
        payload.confidence,
        payload.extracted_at_unix_nanos,
        payload.extractor_id,
    )?;
    let mut s = Statement::new_root(
        id,
        payload.kind,
        payload.subject,
        payload.predicate,
        payload.object.clone(),
        payload.polarity,
        payload.tier,
        payload.writer,
        payload.confidence,
        evidence,
        payload.extractor_id,
        payload.extracted_at_unix_nanos,
        payload.schema_version.max(1),
    );
    s.is_stateful = payload.is_stateful;
    s.asserted_by = payload.asserted_by;
    // An Event is point-in-time: it carries event_at, never a validity range.
    // The shape validator rejects an Event with valid_from/valid_to, so only a
    // non-Event gets the valid_from default (= extracted_at). Event time is set
    // strictly for Events so temporal events persist.
    if payload.kind == StatementKind::Event {
        s.event_at_unix_nanos = payload.event_at_unix_nanos;
    } else {
        s.valid_from_unix_nanos = Some(payload.extracted_at_unix_nanos);
    }
    statement_create(
        wtxn,
        scope,
        payload.session_id,
        &s,
        payload.extracted_at_unix_nanos,
    )
}

/// Build a `Relation` value from `payload` and call
/// [`relation_create`]. Returns the newly-allocated `RelationId`.
pub fn relation_create_internal(
    wtxn: &WriteTransaction,
    scope: RowScope,
    payload: &RelationCreatePayload,
    keys: Option<&dyn brain_metadata::tables::entity_mention::EntityKeys>,
) -> Result<RelationId, RelationOpError> {
    let id = RelationId::new();
    let r = Relation {
        polarity: payload.polarity,
        modality: payload.modality,
        ..Relation::new_root(
            id,
            payload.relation_type,
            payload.from_entity,
            payload.to_entity,
            payload.confidence,
            payload.evidence_memory_ids.clone(),
            payload.extractor_id,
            payload.extracted_at_unix_nanos,
            payload.is_symmetric,
        )
    };
    // The row's SPACE decides which key its properties go under. A
    // knowledge-space relation asserts something true for the tenant, so it
    // names no end user and seals under the space-level payload key; an
    // ordinary relation names the subject whose memory asserted it. A write
    // that can name neither stores no properties at all.
    let attribution = match (payload.subject, keys, scope.is_knowledge_space()) {
        (None, Some(k), true) => {
            brain_metadata::tables::relation::RelationAttribution::Tenant { keys: k }
        }
        (Some(s), Some(k), false) => {
            brain_metadata::tables::relation::RelationAttribution::Subject {
                subject: s,
                keys: k,
            }
        }
        _ => brain_metadata::tables::relation::RelationAttribution::Unattributed,
    };
    relation_create(
        wtxn,
        scope,
        &attribution,
        payload.session_id,
        &r,
        payload.extracted_at_unix_nanos,
    )
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::EntityType;
    use brain_core::SubjectRef;
    use brain_metadata::entity::types::entity_type_intern;
    use brain_metadata::relation::ops::relation_get;
    use brain_metadata::relation::types::relation_type_intern_or_get;
    use brain_metadata::schema::predicate::predicate_intern_or_get;
    use brain_metadata::statement::statement_get;
    use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::MetadataDb;
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
    }

    /// Evidence memories reside in the statement's namespace and space.
    fn seed_evidence_memory(wtxn: &redb::WriteTransaction, id: MemoryId) -> MemoryId {
        let scope = test_scope();
        let row = MemoryMetadata::new_active(
            id,
            scope.namespace(),
            scope.space(),
            SessionId::DEFAULT,
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0; 16],
            0.5,
            16,
            NOW,
        );
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            memories.insert(&id.to_be_bytes(), row).unwrap();
        }
        memory_scope_index_put(
            wtxn,
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
        )
        .unwrap();
        id
    }

    fn put_person(db: &mut MetadataDb, canonical: &str) -> EntityId {
        let e = brain_core::Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            canonical.to_owned(),
            brain_metadata::entity::ops::normalize_name(canonical),
            NOW,
        );
        let id = e.id;
        let wtxn = db.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            &e,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    #[test]
    fn statement_create_internal_writes_and_reads_back() {
        let dir = TempDir::new().unwrap();
        let mut db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("metadata.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let subject = put_person(&mut db, "Priya");

        let (predicate_id, statement_id) = {
            let wtxn = db.statement_write_txn().unwrap();
            let pid = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "current_role",
                0,
                NOW,
            )
            .unwrap();
            let payload = StatementCreatePayload {
                kind: StatementKind::Fact,
                subject: SubjectRef::Entity(subject),
                predicate: pid,
                object: StatementObject::Value(brain_core::StatementValue::Text(
                    "Senior Engineer".into(),
                )),
                confidence: 0.9,
                evidence_memory_ids: vec![seed_evidence_memory(&wtxn, MemoryId::pack(0, 7, 1))],
                extractor_id: ExtractorId::from(11),
                schema_version: 0,
                extracted_at_unix_nanos: NOW,
                is_stateful: false,
                event_at_unix_nanos: None,
                session_id: SessionId::DEFAULT,
                polarity: brain_core::Polarity::Affirmed,
                tier: brain_core::TrustTier::Observed,
                writer: brain_core::WriterChannel::first_party(1),
                asserted_by: None,
            };
            let sid = statement_create_internal(&wtxn, test_scope(), &payload).unwrap();
            wtxn.commit().unwrap();
            (pid, sid)
        };

        let rtxn = db.read_txn().unwrap();
        let got = statement_get(&rtxn, statement_id).unwrap().unwrap();
        assert_eq!(got.predicate, predicate_id);
        match got.subject {
            SubjectRef::Entity(e) => assert_eq!(e, subject),
            other => panic!("expected Entity subject, got {other:?}"),
        }
    }

    #[test]
    fn relation_create_internal_writes_and_reads_back() {
        let dir = TempDir::new().unwrap();
        let mut db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("metadata.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let from = put_person(&mut db, "Priya");
        let to = {
            // Distinct entity_type so we exercise interning.
            let wtxn = db.write_txn().unwrap();
            let org_type = entity_type_intern(
                &wtxn,
                brain_metadata::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
                "Organization",
                Vec::new(),
                NOW,
            )
            .unwrap();
            let e = brain_core::Entity::new_active(
                EntityId::new(),
                org_type,
                "Acme".into(),
                brain_metadata::entity::ops::normalize_name("Acme"),
                NOW,
            );
            let id = e.id;
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                test_scope(),
                &e,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
            id
        };
        let relation_id = {
            let wtxn = db.write_txn().unwrap();
            let rt = relation_type_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "works_at",
                0,
                NOW,
            )
            .unwrap();
            let payload = RelationCreatePayload {
                relation_type: rt,
                from_entity: from,
                to_entity: to,
                polarity: Polarity::Denied,
                modality: Modality::Permitted,
                confidence: 0.95,
                evidence_memory_ids: vec![MemoryId::pack(0, 7, 1)],
                extractor_id: ExtractorId::from(12),
                is_symmetric: false,
                extracted_at_unix_nanos: NOW,
                session_id: SessionId::DEFAULT,
                subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            };
            let rid = relation_create_internal(&wtxn, test_scope(), &payload, None).unwrap();
            wtxn.commit().unwrap();
            rid
        };
        let rtxn = db.read_txn().unwrap();
        let got = relation_get(&rtxn, relation_id).unwrap().unwrap();
        assert_eq!(got.from_entity, from);
        assert_eq!(got.to_entity, to);
        assert_eq!(got.polarity, Polarity::Denied);
        assert_eq!(got.modality, Modality::Permitted);
        assert!((got.confidence - 0.95).abs() < 1e-4);
    }
}
