//! A statement may cite only memories resident in its own namespace and space.

#[cfg(test)]
mod tests {
    use brain_core::{
        Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
        MemoryKind, NamespaceId, Polarity, PredicateId, SessionId, SourceGroup, Statement,
        StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier,
        WriterChannel,
    };
    use brain_metadata::cascade::{cascade_forget_to_edges, cascade_forget_to_statements};
    use brain_metadata::entity::ops::{entity_put_named, normalize_name};
    use brain_metadata::schema::predicate::predicate_intern;
    use brain_metadata::statement::{
        pack_evidence_entries, read_evidence_ids, statement_create, statement_get,
        statement_supersede, StatementOpError,
    };
    use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::tables::statement::{
        OpenStatementRows, StatementMetadata, STATEMENTS_BY_EVIDENCE_TABLE,
    };
    use brain_metadata::{DeclScope, MetadataDb, RowScope};
    use redb::{ReadableTable, WriteTransaction};

    const NOW: u64 = 1_700_000_000_000_000_000;

    struct Fixture {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        space_a: RowScope,
        space_b: RowScope,
        memory_a: MemoryId,
        memory_b: MemoryId,
        subject_a: EntityId,
        subject_b: EntityId,
        predicate: PredicateId,
    }

    fn put_memory(wtxn: &WriteTransaction, scope: RowScope, id: MemoryId) {
        let row = MemoryMetadata::new_active(
            id,
            scope.namespace(),
            scope.space(),
            SessionId::DEFAULT,
            0,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            NOW,
        );
        let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
        table.insert(&id.to_be_bytes(), &row).unwrap();
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = brain_metadata::test_support::open_fixture_store(
                dir.path().join("metadata.redb"),
                brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
            );
            let space_a = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xA1; 16]);
            let space_b = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xB2; 16]);
            let memory_a = MemoryId::from_raw(1);
            let memory_b = MemoryId::from_raw(2);
            let subject_a = EntityId::new();
            let subject_b = EntityId::new();
            let wtxn = db.write_txn().unwrap();
            put_memory(&wtxn, space_a, memory_a);
            put_memory(&wtxn, space_b, memory_b);
            for (scope, id, memory, name) in [
                (space_a, subject_a, memory_a, "Ada"),
                (space_b, subject_b, memory_b, "Grace"),
            ] {
                entity_put_named(
                    &wtxn,
                    &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                    scope,
                    &Entity::new_active(
                        id,
                        EntityType::PERSON_ID,
                        name.into(),
                        normalize_name(name),
                        NOW,
                    ),
                    Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                    SessionId::DEFAULT,
                    memory,
                    NOW,
                )
                .unwrap();
            }
            let predicate = predicate_intern(
                &wtxn,
                DeclScope::base("test"),
                "knows",
                Some(StatementKind::Fact),
                2,
                1,
                "",
                false,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
            Self {
                _dir: dir,
                db,
                space_a,
                space_b,
                memory_a,
                memory_b,
                subject_a,
                subject_b,
                predicate,
            }
        }

        fn claim(&self, subject: EntityId, evidence: EvidenceRef) -> Statement {
            Statement::new_root(
                StatementId::new(),
                StatementKind::Fact,
                SubjectRef::Entity(subject),
                self.predicate,
                StatementObject::Value(StatementValue::Text("compiler".into())),
                Polarity::Affirmed,
                TrustTier::Observed,
                WriterChannel::first_party(1),
                0.9,
                evidence,
                ExtractorId::from(0),
                NOW,
                1,
            )
        }
    }

    fn wire_evidence(memories: &[MemoryId]) -> EvidenceRef {
        brain_protocol::evidence_ref_from_wire(
            &brain_protocol::EvidenceRefWire::Inline(
                memories.iter().map(|id| id.to_be_bytes()).collect(),
            ),
            SourceGroup::from_group_id(1),
        )
        .unwrap()
    }

    fn entry(memory_id: MemoryId) -> EvidenceEntry {
        EvidenceEntry {
            memory_id,
            source_group: SourceGroup::from_group_id(1),
            confidence_milli: 0,
            timestamp_unix_nanos: 0,
            extractor_id: ExtractorId::from(0),
        }
    }

    /// Evidence outside the statement's scope refuses with the caller's own
    /// memory id and nothing else. Absent and foreign are the same refusal, so
    /// the error cannot report whether the id exists in a space the caller
    /// cannot see.
    fn assert_unknown_evidence(error: StatementOpError, memory: MemoryId) {
        match error {
            StatementOpError::UnknownEvidenceMemory(id) => assert_eq!(id, memory),
            other => panic!("expected the evidence residence refusal, got {other:?}"),
        }
    }

    /// The write was refused for evidence residence and nothing was written.
    /// The refusal's exact shape is pinned by
    /// `absent_and_foreign_evidence_have_identical_refusals_without_writes`;
    /// here only the refusal itself is the point.
    fn assert_evidence_refused(error: StatementOpError) {
        assert!(
            matches!(error, StatementOpError::UnknownEvidenceMemory(_)),
            "expected the evidence residence refusal, got {error:?}"
        );
    }

    fn row(db: &MetadataDb, id: StatementId) -> Option<StatementMetadata> {
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_statement_rows().unwrap();
        let row = table.get(&id.to_bytes()).unwrap().map(|row| row.value());
        row
    }

    fn evidence_present(
        db: &MetadataDb,
        scope: RowScope,
        memory: MemoryId,
        statement: StatementId,
    ) -> bool {
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        let hit = table
            .get(&(
                scope.namespace_id,
                scope.space_id_bytes,
                memory.to_be_bytes(),
                statement.to_bytes(),
            ))
            .unwrap();
        hit.is_some()
    }

    fn snapshot(f: &Fixture, id: StatementId) -> (StatementMetadata, bool, bool) {
        (
            row(&f.db, id).unwrap(),
            evidence_present(&f.db, f.space_b, f.memory_a, id),
            evidence_present(&f.db, f.space_b, f.memory_b, id),
        )
    }

    #[test]
    fn forget_in_a_leaves_bs_statement_and_evidence_index_untouched() {
        let f = Fixture::new();
        let claim_a = f.claim(f.subject_a, wire_evidence(&[f.memory_a]));
        let mut claim_b = f.claim(f.subject_b, wire_evidence(&[f.memory_a]));
        let wtxn = f.db.statement_write_txn().unwrap();
        assert_eq!(
            statement_create(&wtxn, f.space_a, SessionId::DEFAULT, &claim_a, NOW).unwrap(),
            claim_a.id,
        );

        // An admitted citation belongs to B's row and B's evidence index.
        // A refused citation leaves no row; B can still cite its own memory.
        let refused = match statement_create(&wtxn, f.space_b, SessionId::DEFAULT, &claim_b, NOW) {
            Ok(id) => {
                assert_eq!(id, claim_b.id);
                false
            }
            Err(error) => {
                assert_evidence_refused(error);
                claim_b.evidence = wire_evidence(&[f.memory_b]);
                assert_eq!(
                    statement_create(&wtxn, f.space_b, SessionId::DEFAULT, &claim_b, NOW).unwrap(),
                    claim_b.id,
                );
                true
            }
        };
        wtxn.commit().unwrap();
        let before = snapshot(&f, claim_b.id);
        assert_eq!(before.0.scope(), f.space_b);
        assert!(!before.0.is_tombstoned());
        assert_eq!(before.0.evidence_inline.len(), 1);
        assert_eq!(before.1, !refused);
        assert_eq!(before.2, refused);

        let wtxn = f.db.statement_write_txn().unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut forgotten = memories
                .get(&f.memory_a.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            forgotten.set_flag(flags::ACTIVE, false);
            forgotten.forgot_at_unix_nanos = Some(NOW);
            forgotten.tombstoned_at_unix_nanos = Some(NOW);
            memories
                .insert(&f.memory_a.to_be_bytes(), &forgotten)
                .unwrap();
        }
        let summary = cascade_forget_to_statements(&wtxn, f.memory_a, 0.2, 256, NOW, None).unwrap();
        cascade_forget_to_edges(&wtxn, f.space_a, f.memory_a, NOW, None).unwrap();
        wtxn.commit().unwrap();

        assert_eq!(
            snapshot(&f, claim_b.id),
            before,
            "FORGET in A must preserve B's entire statement and both evidence-index keys",
        );
        assert!(row(&f.db, claim_a.id).unwrap().is_tombstoned());
        assert!(!evidence_present(&f.db, f.space_a, f.memory_a, claim_a.id));
        assert_eq!(summary.tombstoned_statement_ids, vec![claim_a.id]);
        assert!(refused, "B must refuse evidence resident in A");
    }

    #[test]
    fn absent_and_foreign_evidence_have_identical_refusals_without_writes() {
        let f = Fixture::new();
        let foreign_namespace = RowScope::from_bytes(99, f.space_b.space_id_bytes);
        let foreign_memory = MemoryId::from_raw(3);
        let missing_memory = MemoryId::from_raw(4);
        let wtxn = f.db.write_txn().unwrap();
        put_memory(&wtxn, foreign_namespace, foreign_memory);
        wtxn.commit().unwrap();
        let mut candidate = f.claim(f.subject_b, EvidenceRef::default());
        let mut refusals = Vec::new();
        for memory in [missing_memory, f.memory_a, foreign_memory] {
            candidate.evidence = wire_evidence(&[memory]);
            let wtxn = f.db.statement_write_txn().unwrap();
            let error = statement_create(&wtxn, f.space_b, SessionId::DEFAULT, &candidate, NOW)
                .unwrap_err();
            refusals.push(std::mem::discriminant(&error));
            assert_unknown_evidence(error, memory);
            wtxn.commit().unwrap();
            assert_eq!(row(&f.db, candidate.id), None);
            assert!(!evidence_present(&f.db, f.space_b, memory, candidate.id));
        }
        // Absent, foreign-space and foreign-namespace evidence are one refusal:
        // the variant is the same and carries only the id the caller supplied.
        assert_eq!(refusals[0], refusals[1]);
        assert_eq!(refusals[0], refusals[2]);
    }

    #[test]
    fn overflow_checks_every_memory_and_accepts_resident_evidence() {
        let f = Fixture::new();
        let resident_ids: Vec<_> = (20..29).map(MemoryId::from_raw).collect();
        let wtxn = f.db.write_txn().unwrap();
        for memory in &resident_ids {
            put_memory(&wtxn, f.space_b, *memory);
        }
        wtxn.commit().unwrap();
        for unavailable in [f.memory_a, MemoryId::from_raw(99)] {
            let mut ids = resident_ids.clone();
            *ids.last_mut().unwrap() = unavailable;
            let wtxn = f.db.statement_write_txn().unwrap();
            let evidence =
                pack_evidence_entries(&wtxn, f.space_b, ids.into_iter().map(entry).collect(), NOW)
                    .unwrap();
            assert!(matches!(&evidence, EvidenceRef::Overflow(_)));
            let candidate = f.claim(f.subject_b, evidence);
            let error = statement_create(&wtxn, f.space_b, SessionId::DEFAULT, &candidate, NOW)
                .unwrap_err();
            assert_evidence_refused(error);
            wtxn.commit().unwrap();
            assert_eq!(row(&f.db, candidate.id), None);
            for memory in resident_ids.iter().copied().chain([unavailable]) {
                assert!(!evidence_present(&f.db, f.space_b, memory, candidate.id));
            }
        }
        let wtxn = f.db.statement_write_txn().unwrap();
        let evidence = pack_evidence_entries(
            &wtxn,
            f.space_b,
            resident_ids.iter().copied().map(entry).collect(),
            NOW,
        )
        .unwrap();
        let candidate = f.claim(f.subject_b, evidence);
        assert_eq!(
            statement_create(&wtxn, f.space_b, SessionId::DEFAULT, &candidate, NOW).unwrap(),
            candidate.id,
        );
        wtxn.commit().unwrap();
        let rtxn = f.db.read_txn().unwrap();
        let stored = statement_get(&rtxn, candidate.id).unwrap().unwrap();
        assert!(matches!(&stored.evidence, EvidenceRef::Overflow(_)));
        assert_eq!(
            read_evidence_ids(&rtxn, f.space_b, &stored.evidence).unwrap(),
            resident_ids
        );
        for memory in resident_ids {
            assert!(evidence_present(&f.db, f.space_b, memory, candidate.id));
        }
    }

    #[test]
    fn foreign_evidence_cannot_fold_into_a_resident_claim() {
        let f = Fixture::new();
        let resident = f.claim(f.subject_b, wire_evidence(&[f.memory_b]));
        let wtxn = f.db.statement_write_txn().unwrap();
        assert_eq!(
            statement_create(&wtxn, f.space_b, SessionId::DEFAULT, &resident, NOW).unwrap(),
            resident.id,
        );
        wtxn.commit().unwrap();
        let before = snapshot(&f, resident.id);
        let incoming = f.claim(f.subject_b, wire_evidence(&[f.memory_a]));
        let wtxn = f.db.statement_write_txn().unwrap();
        let error =
            statement_create(&wtxn, f.space_b, SessionId::DEFAULT, &incoming, NOW).unwrap_err();
        assert_evidence_refused(error);
        wtxn.commit().unwrap();
        assert_eq!(snapshot(&f, resident.id), before);
        assert_eq!(row(&f.db, incoming.id), None);
        assert!(!evidence_present(&f.db, f.space_b, f.memory_a, incoming.id));
    }

    #[test]
    fn explicit_supersession_cannot_insert_foreign_evidence() {
        let f = Fixture::new();
        let resident = f.claim(f.subject_b, wire_evidence(&[f.memory_b]));
        let wtxn = f.db.statement_write_txn().unwrap();
        statement_create(&wtxn, f.space_b, SessionId::DEFAULT, &resident, NOW).unwrap();
        wtxn.commit().unwrap();
        let before = snapshot(&f, resident.id);
        for unavailable in [f.memory_a, MemoryId::from_raw(99)] {
            let replacement = f.claim(f.subject_b, wire_evidence(&[unavailable]));
            let wtxn = f.db.statement_write_txn().unwrap();
            let error = statement_supersede(
                &wtxn,
                f.space_b,
                SessionId::DEFAULT,
                resident.id,
                &replacement,
                NOW,
            )
            .unwrap_err();
            assert_evidence_refused(error);
            drop(wtxn);
            assert_eq!(snapshot(&f, resident.id), before);
            assert_eq!(row(&f.db, replacement.id), None);
            assert!(!evidence_present(
                &f.db,
                f.space_b,
                unavailable,
                replacement.id
            ));
        }
    }
}
