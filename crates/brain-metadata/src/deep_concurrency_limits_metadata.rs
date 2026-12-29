//! Configured limits in the metadata store, each proved at limit−1, limit
//! and limit+1 with the stored rows read back after every step.
//!
//! - `evidence`: a claim and a supersede replacement cite 1..=8 distinct
//!   memories; 8 distinct are accepted and stored as 8 evidence-index rows,
//!   9 distinct are refused. A derived relation may carry no evidence only as
//!   an extracted relation, and no derivation that carries a relation graph
//!   admits one with an empty list.
//! - `history`: a memory's history holds at most `max_entries_per_memory`
//!   entries, the newest ones; the entries, age, timeline, section and
//!   retention-state tables agree after every trim, including when one record
//!   is wider than the cap. A lowered cap takes effect at the memory's next
//!   write, across a reopen of the store.

mod evidence {
    use std::collections::BTreeSet;

    use brain_core::{
        EntityId, EntityTypeId, ExtractorId, MemoryId, NamespaceId, RequestId, SessionId, SpaceId,
        StatementId, StatementKind, StatementObject, StatementValue, SubjectId,
        INLINE_EVIDENCE_CAP,
    };
    use brain_storage::wal::payload::ClaimWriter;
    use brain_storage::wal::Lsn;
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use redb::{ReadableTable, WriteTransaction};

    use crate::entity::types::entity_type_lookup;
    use crate::space_edit::{Replacement, ReplacementFields, SpaceEditInvalid};
    use crate::space_schema::{
        commit_space_schema, PredicateCardinality, PredicateDecl, QualifiedName, SpaceSchemaDecls,
        SpaceSchemaMode, SpaceSchemaOrigin, SpaceSchemaRequest,
    };
    use crate::system_schema::system_declarations;
    use crate::tables::memory::MEMORIES_TABLE;
    use crate::tables::scope::{RowScope, TypeScope};
    use crate::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use crate::tables::statement::{OpenStatementRows, STATEMENTS_BY_EVIDENCE_TABLE};
    use crate::{
        apply_space_claim_in_txn, read_space_claim_receipt, DerivationOrigin, DerivationSettlement,
        DerivedEntity, DerivedGraph, DerivedNode, DerivedRelation, SpaceClaim, SpaceClaimError,
        SpaceClaimInvalid, SpaceClaimOutcome, SpaceDerivation, SpaceDerivationInvalid,
    };

    const SUBJECT: EntityId = EntityId::from_bytes([0x31; 16]);
    const NAMESPACE: NamespaceId = NamespaceId(7);

    struct Space {
        _dir: tempfile::TempDir,
        db: crate::MetadataDb,
        identity: SpaceIdentity,
        scope: RowScope,
        memories: Vec<MemoryId>,
    }

    /// A space with `facts:likes` declared, the subject entity, and `count`
    /// active memories that can be cited.
    fn space(count: u64) -> Space {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let space = SpaceId::new();
        let identity =
            SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
        let scope = RowScope::new(NAMESPACE, space);
        let wtxn = db.write_txn().unwrap();
        let baseline = system_declarations()
            .unwrap()
            .baseline()
            .initial(identity)
            .unwrap();
        let mut owner = [0; 64];
        owner[..16].copy_from_slice(identity.namespace().as_bytes());
        owner[16..32].copy_from_slice(identity.space().0.as_bytes());
        owner[32..48].copy_from_slice(identity.generation().as_bytes());
        wtxn.open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        wtxn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(scope.namespace_id, scope.space_id_bytes),
                SpaceMetadata::new(1, "org:fixture".into(), None),
            )
            .unwrap();
        wtxn.open_table(crate::MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
            .unwrap()
            .insert(
                (),
                (
                    baseline.effective_epoch(),
                    *baseline.generation_id().as_bytes(),
                ),
            )
            .unwrap();
        wtxn.commit().unwrap();
        let likes = PredicateDecl::new(
            QualifiedName::new("facts:likes").unwrap(),
            PredicateCardinality::Multi,
            false,
            Some(StatementKind::Fact),
        )
        .unwrap();
        let origin = SpaceSchemaOrigin {
            identity,
            namespace: NAMESPACE,
            request_id: RequestId::new(),
            request_digest: [1; 32],
            at_unix_nanos: 5,
        };
        let declarations = SpaceSchemaDecls::new(Vec::new(), vec![likes], Vec::new()).unwrap();
        let request =
            SpaceSchemaRequest::new(origin, SpaceSchemaMode::Merge(declarations), 1).unwrap();
        commit_space_schema(db.statement_write_txn().unwrap(), &request, Lsn(1)).unwrap();
        let memories: Vec<_> = (1..=count)
            .map(|slot| MemoryId::pack(NAMESPACE.raw(), slot, 1))
            .collect();
        let wtxn = db.write_txn().unwrap();
        for &memory in &memories {
            crate::test_support::write_memory(&wtxn, scope, memory).unwrap();
            seed_citation(&wtxn, memory);
        }
        crate::test_support::fixture_entity_type(&wtxn, scope.namespace_id, "Person");
        put_subject(&wtxn, scope);
        wtxn.commit().unwrap();
        Space {
            _dir: dir,
            db,
            identity,
            scope,
            memories,
        }
    }

    fn seed_citation(txn: &WriteTransaction, memory: MemoryId) {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut row = memories.get(memory.to_be_bytes()).unwrap().unwrap().value();
        let text = b"claim evidence";
        row.text_size = text.len() as u32;
        memories.insert(memory.to_be_bytes(), &row).unwrap();
        drop(memories);
        crate::tables::memory_payload::put_text_self_scoped(
            txn,
            Some(&crate::tables::entity_mention::fixture_entity_keys()),
            memory,
            text,
        )
        .unwrap();
    }

    fn put_subject(wtxn: &WriteTransaction, scope: RowScope) {
        let person = entity_type_lookup(wtxn, TypeScope::base(scope.namespace_id), "Person")
            .unwrap()
            .unwrap();
        let entity = brain_core::Entity::new_active(
            SUBJECT,
            EntityTypeId::from(person.entity_type_id),
            "priya".to_owned(),
            crate::entity::ops::normalize_name("priya"),
            1,
        );
        crate::entity::ops::entity_put_named(
            wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            scope,
            &entity,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::NONE,
            MemoryId::from_raw(1),
            0,
        )
        .unwrap();
    }

    fn claim(
        identity: SpaceIdentity,
        request: RequestId,
        evidence: Vec<MemoryId>,
    ) -> Result<SpaceClaim, SpaceClaimError> {
        SpaceClaim::new(
            identity,
            NAMESPACE,
            request,
            [9; 32],
            StatementId::new(),
            SUBJECT,
            "facts".to_owned(),
            "likes".to_owned(),
            StatementKind::Fact,
            StatementObject::Value(StatementValue::Text("tea".to_owned())),
            0.8,
            evidence,
            10,
            None,
            ExtractorId::default(),
            SessionId(4),
            11,
            1,
            ClaimWriter::new(2, 7, 9, None, Some([0x44; 16])).unwrap(),
        )
    }

    /// The memories the evidence index lists for `statement`.
    fn indexed_evidence(space: &Space, statement: StatementId) -> BTreeSet<MemoryId> {
        let rtxn = space.db.read_txn().unwrap();
        let rows = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        rows.iter()
            .unwrap()
            .map(|row| row.unwrap().0.value())
            .filter(|key| {
                key.0 == space.scope.namespace_id
                    && key.1 == space.scope.space_id_bytes
                    && key.3 == statement.to_bytes()
            })
            .map(|key| MemoryId::from_be_bytes(key.2))
            .collect()
    }

    fn statement_count(space: &Space) -> u64 {
        use redb::ReadableTableMetadata;
        let rtxn = space.db.read_txn().unwrap();
        crate::space_stats::statement_snapshot(&rtxn)
            .unwrap()
            .len()
            .unwrap()
    }

    /// Commit a claim citing the first `cited` memories and prove the store
    /// holds exactly that statement with exactly those evidence rows.
    fn commit_and_read_back(cited: usize) {
        let space = space(cited as u64);
        let evidence = space.memories[..cited].to_vec();
        let request = RequestId::new();
        let claim = claim(space.identity, request, evidence.clone()).unwrap();
        let wtxn = space.db.statement_write_txn().unwrap();
        let outcome = apply_space_claim_in_txn(
            &wtxn,
            &claim,
            Lsn(2),
            &crate::tables::entity_mention::fixture_entity_keys(),
        )
        .unwrap();
        let SpaceClaimOutcome::Inserted(receipt) = outcome else {
            panic!("a first claim is inserted");
        };
        wtxn.commit().unwrap();
        let statement = receipt.statement_id();
        assert_eq!(statement_count(&space), 1);
        assert!(space
            .db
            .read_txn()
            .unwrap()
            .open_statement_rows()
            .unwrap()
            .get(&statement.to_bytes())
            .unwrap()
            .is_some());
        assert_eq!(
            indexed_evidence(&space, statement),
            evidence.iter().copied().collect::<BTreeSet<_>>(),
            "every cited memory has one evidence-index row"
        );
        assert_eq!(
            read_space_claim_receipt(
                &space.db.read_txn().unwrap(),
                space.identity,
                NAMESPACE,
                request
            )
            .unwrap(),
            Some(receipt)
        );
    }

    #[test]
    fn the_evidence_cap_is_eight() {
        assert_eq!(INLINE_EVIDENCE_CAP, 8);
    }

    #[test]
    fn a_claim_citing_seven_distinct_memories_stores_seven_evidence_rows() {
        commit_and_read_back(INLINE_EVIDENCE_CAP - 1);
    }

    #[test]
    fn a_claim_citing_eight_distinct_memories_stores_eight_evidence_rows() {
        commit_and_read_back(INLINE_EVIDENCE_CAP);
    }

    #[test]
    fn a_claim_citing_nine_distinct_memories_is_refused_and_stores_nothing() {
        let space = space(INLINE_EVIDENCE_CAP as u64 + 1);
        let distinct: BTreeSet<_> = space.memories.iter().copied().collect();
        assert_eq!(distinct.len(), INLINE_EVIDENCE_CAP + 1);
        assert!(matches!(
            claim(space.identity, RequestId::new(), space.memories.clone()),
            Err(SpaceClaimError::InvalidClaim(
                SpaceClaimInvalid::EvidenceCount
            ))
        ));
        assert_eq!(statement_count(&space), 0);
        let rtxn = space.db.read_txn().unwrap();
        let rows = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        assert_eq!(rows.iter().unwrap().count(), 0);
    }

    fn replacement(evidence: Vec<MemoryId>) -> Result<Replacement, SpaceEditInvalid> {
        Replacement::new(ReplacementFields {
            statement_id: StatementId::new(),
            kind: StatementKind::Fact,
            object: StatementObject::Value(StatementValue::Text("lisbon".to_owned())),
            confidence: 0.5,
            evidence,
            valid_from_unix_nanos: Some(2),
            valid_to_unix_nanos: None,
            extractor_id: ExtractorId::default(),
            session_id: SessionId::NONE,
            schema_version: 1,
        })
    }

    fn distinct_memories(count: u64) -> Vec<MemoryId> {
        (1..=count)
            .map(|slot| MemoryId::pack(NAMESPACE.raw(), slot, 1))
            .collect()
    }

    #[test]
    fn a_replacement_keeps_seven_and_eight_distinct_memories_and_refuses_nine() {
        let cap = INLINE_EVIDENCE_CAP as u64;
        for count in [cap - 1, cap] {
            let evidence = distinct_memories(count);
            let accepted = replacement(evidence.clone()).unwrap();
            assert_eq!(accepted.fields().evidence, evidence, "kept as given");
        }
        assert_eq!(
            replacement(distinct_memories(cap + 1)).unwrap_err(),
            SpaceEditInvalid::EvidenceCount
        );
    }

    const AT: u64 = 1_700_000_000_000_000_000;

    fn relation(evidence: Vec<MemoryId>) -> Result<DerivedRelation, SpaceDerivationInvalid> {
        DerivedRelation::new(
            brain_core::RelationId::from_bytes([7; 16]),
            crate::QualifiedName::parse("acme:r").unwrap(),
            DerivedNode::Derived(0),
            DerivedNode::Derived(1),
            0.5,
            ExtractorId::default(),
            evidence,
            None,
            None,
        )
    }

    fn graph_with(relation: DerivedRelation) -> DerivationSettlement {
        let entity = |id: u8, name: &str| {
            DerivedEntity::new(
                EntityId::from_bytes([id; 16]),
                crate::QualifiedName::parse("fixture:Person").unwrap(),
                name.into(),
                Vec::new(),
                0.9,
            )
            .unwrap()
        };
        DerivationSettlement::Graph(
            DerivedGraph::new(vec![entity(1, "a"), entity(2, "b")], vec![], vec![relation])
                .unwrap(),
        )
    }

    fn derivation(
        origin: DerivationOrigin,
        settlement: DerivationSettlement,
    ) -> Result<SpaceDerivation, SpaceDerivationInvalid> {
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([0x17; 16]),
        )
        .unwrap();
        SpaceDerivation::new(
            identity,
            NAMESPACE,
            origin,
            Some(SubjectId::from_bytes([0x22; 16])),
            SessionId(5),
            brain_core::derivation_order::DerivationStamp::new(
                brain_core::derivation_order::OriginKey::new(1).unwrap(),
                AT,
            )
            .unwrap(),
            settlement,
        )
    }

    fn requested() -> DerivationOrigin {
        DerivationOrigin::Request {
            request_id: RequestId(uuid::Uuid::from_bytes([0x71; 16])),
            request_digest: [3; 32],
        }
    }

    #[test]
    fn a_derived_relation_keeps_zero_to_eight_distinct_memories_and_refuses_nine() {
        let cap = INLINE_EVIDENCE_CAP as u64;
        for count in [0, cap - 1, cap] {
            let evidence = distinct_memories(count);
            assert!(
                relation(evidence).is_ok(),
                "{count} distinct memories are admitted"
            );
        }
        assert!(matches!(
            relation(distinct_memories(cap + 1)),
            Err(SpaceDerivationInvalid::EvidenceCount)
        ));
    }

    #[test]
    fn a_requested_derivation_refuses_a_relation_that_cites_no_memory() {
        let empty = relation(Vec::new()).unwrap();
        assert!(matches!(
            derivation(requested(), graph_with(empty)),
            Err(SpaceDerivationInvalid::EvidenceCount)
        ));
        for count in [1, INLINE_EVIDENCE_CAP as u64] {
            let cited = relation(distinct_memories(count)).unwrap();
            assert!(
                derivation(requested(), graph_with(cited)).is_ok(),
                "a requested relation citing {count} memories is admitted"
            );
        }
    }

    #[test]
    fn an_extracted_derivation_never_carries_a_relation_graph() {
        let memory_id = MemoryId::pack(NAMESPACE.raw(), 1, 1);
        for evidence in [Vec::new(), vec![memory_id]] {
            let graph = graph_with(relation(evidence).unwrap());
            assert!(matches!(
                derivation(DerivationOrigin::Extraction { memory_id }, graph),
                Err(SpaceDerivationInvalid::SettlementOrigin)
            ));
        }
    }
}

mod history {
    use std::collections::BTreeSet;
    use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
    use std::path::Path;
    use std::sync::Arc;

    use brain_core::MemoryId;
    use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition, Value};

    use crate::space_history::HistoryStatement;
    use crate::{
        append_history, HistoryChange, HistoryEvent, HistoryForgetMode, HistoryPosition,
        HistoryRetention, HistorySnapshot,
    };

    type Stamp = (u64, u64, u16, u16);
    type StoredState = ((u64, u16), u32, (u8, Stamp), u64);

    // The history tables, by their stored names and key types.
    const ENTRIES: TableDefinition<&[u8], &[u8]> = TableDefinition::new("__memory_history");
    const AGE: TableDefinition<(Stamp, u128), ()> = TableDefinition::new("__memory_history_by_age");
    const SECTIONS: TableDefinition<(u128, u8, Stamp), ()> =
        TableDefinition::new("__memory_history_by_section");
    const TIMELINE: TableDefinition<&[u8], ()> = TableDefinition::new("__memory_history_timeline");
    const STATE: TableDefinition<u128, &[u8]> = TableDefinition::new("__memory_history_retention");
    /// `HistorySection::LinkEndpointLifecycle`: Forgotten and Restored land in it.
    const LIFECYCLE_SECTION: u8 = 3;
    /// Reads happen at this instant; no entry ever ages out.
    const NOW: u64 = 1_000;

    fn retention(cap: u32) -> HistoryRetention {
        HistoryRetention::new(
            NonZeroU32::new(cap).unwrap(),
            NonZeroU64::new(u64::MAX).unwrap(),
        )
    }

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(7, slot, 1)
    }

    fn event(change: HistoryChange) -> HistoryEvent {
        HistoryEvent {
            change,
            by_memory: None,
            actor: None,
        }
    }

    /// The single event the `n`th record carries: Stored first, then forget
    /// and restore in turn, so every later entry also lands in a section.
    fn nth_change(n: u64) -> HistoryChange {
        match n {
            1 => HistoryChange::Stored,
            n if n % 2 == 0 => HistoryChange::Forgotten(HistoryForgetMode::Soft),
            _ => HistoryChange::Restored,
        }
    }

    fn retracted() -> HistoryChange {
        HistoryChange::FactRetracted(Arc::new(HistoryStatement {
            id: [0x5C; 16],
            confidence: 0.5,
            valid_from: None,
            valid_to: None,
            superseded_by: None,
            tombstoned_at: Some(3),
            evidence: Vec::new(),
        }))
    }

    /// Append one record at record time and WAL position `lsn`.
    fn append(
        db: &Database,
        memory: MemoryId,
        lsn: u64,
        events: &[HistoryEvent],
        cap: u32,
    ) -> Result<(), crate::HistoryStoreError> {
        let txn = db.begin_write().unwrap();
        append_history(&txn, memory, lsn, lsn, events, retention(cap))?;
        txn.commit().unwrap();
        Ok(())
    }

    /// What one entry is expected to be: its WAL position, event ordinal and
    /// change.
    type Expected = (u64, u32, HistoryChange);

    fn single(lsn: u64) -> Expected {
        (lsn, 0, nth_change(lsn))
    }

    fn decode_entry(key: &[u8]) -> (u128, Stamp) {
        let id = u128::from_be_bytes(key[..16].try_into().unwrap());
        let at = u64::from_be_bytes(key[16..24].try_into().unwrap());
        let lsn = u64::from_be_bytes(key[24..32].try_into().unwrap());
        let step = u16::from_be_bytes(key[32..34].try_into().unwrap());
        let ordinal = u16::from_be_bytes(key[34..36].try_into().unwrap());
        (id, (at, lsn, step, ordinal))
    }

    /// Read `memory`'s history through the page and timeline readers and
    /// through every index table, and prove all of them hold exactly
    /// `expected` with retained-history floor `floor`.
    fn assert_history(
        db: &Database,
        memory: MemoryId,
        cap: u32,
        expected: &[Expected],
        floor: Option<(u64, u32)>,
    ) {
        assert_history_read(db, memory, cap, expected, floor);
        assert_history_on_disk(db, memory, expected, floor);
    }

    fn assert_history_read(
        db: &Database,
        memory: MemoryId,
        cap: u32,
        expected: &[Expected],
        floor: Option<(u64, u32)>,
    ) {
        let rtxn = db.begin_read().unwrap();
        let snapshot = HistorySnapshot::open(&rtxn, retention(cap), NOW).unwrap();
        let limit = NonZeroUsize::new(64).unwrap();
        let want: Vec<_> = expected
            .iter()
            .map(|(lsn, ordinal, change)| {
                (
                    HistoryPosition::new(*lsn, *lsn, *ordinal).parts(),
                    change.clone(),
                )
            })
            .collect();
        let want_floor = floor.map(|(lsn, ordinal)| HistoryPosition::new(lsn, lsn, ordinal));
        for (reader, page) in [
            ("page", snapshot.page(memory, None, limit).unwrap()),
            (
                "timeline",
                snapshot.timeline_page(memory, None, limit).unwrap(),
            ),
        ] {
            let got: Vec<_> = page
                .items
                .iter()
                .map(|entry| (entry.position.parts(), entry.event.change.clone()))
                .collect();
            assert_eq!(got, want, "{reader} returns exactly the retained entries");
            assert_eq!(page.next, None, "{reader} is one page");
            assert_eq!(page.truncated_before, want_floor, "{reader} floor");
        }
    }

    fn assert_history_on_disk(
        db: &Database,
        memory: MemoryId,
        expected: &[Expected],
        floor: Option<(u64, u32)>,
    ) {
        let rtxn = db.begin_read().unwrap();
        let id = memory.raw();
        let stamp = |(lsn, ordinal, _): &Expected| (*lsn, *lsn, 0, *ordinal as u16);
        let stamps: BTreeSet<Stamp> = expected.iter().map(stamp).collect();
        let entries: BTreeSet<Stamp> = rtxn
            .open_table(ENTRIES)
            .unwrap()
            .iter()
            .unwrap()
            .map(|row| decode_entry(row.unwrap().0.value()))
            .filter(|(owner, _)| *owner == id)
            .map(|(_, stamp)| stamp)
            .collect();
        assert_eq!(entries, stamps, "entries table");
        let age: BTreeSet<Stamp> = rtxn
            .open_table(AGE)
            .unwrap()
            .iter()
            .unwrap()
            .map(|row| row.unwrap().0.value())
            .filter(|(_, owner)| *owner == id)
            .map(|(stamp, _)| stamp)
            .collect();
        assert_eq!(age, stamps, "age index has no orphan and no gap");
        let timeline: BTreeSet<Stamp> = rtxn
            .open_table(TIMELINE)
            .unwrap()
            .iter()
            .unwrap()
            .map(|row| decode_entry(row.unwrap().0.value()))
            .filter(|(owner, _)| *owner == id)
            .map(|(_, stamp)| stamp)
            .collect();
        assert_eq!(timeline, stamps, "every retained event is a timeline event");
        let sections: BTreeSet<(u8, Stamp)> = rtxn
            .open_table(SECTIONS)
            .unwrap()
            .iter()
            .unwrap()
            .map(|row| row.unwrap().0.value())
            .filter(|(owner, _, _)| *owner == id)
            .map(|(_, section, stamp)| (section, stamp))
            .collect();
        let want_sections: BTreeSet<(u8, Stamp)> = expected
            .iter()
            .filter(|(_, _, change)| {
                matches!(
                    change,
                    HistoryChange::Forgotten(_) | HistoryChange::Restored
                )
            })
            .map(|entry| (LIFECYCLE_SECTION, stamp(entry)))
            .collect();
        assert_eq!(sections, want_sections, "section index");
        let state = rtxn.open_table(STATE).unwrap();
        let state = state.get(id).unwrap().expect("a written memory has state");
        let (_, count, (has_floor, floor_stamp), _) =
            <StoredState as Value>::from_bytes(state.value());
        assert_eq!(count as usize, expected.len(), "retained count");
        assert_eq!(
            (has_floor == 1).then_some(floor_stamp),
            floor.map(|(lsn, ordinal)| (lsn, lsn, 0, ordinal as u16)),
            "persisted floor"
        );
    }

    fn create(path: &Path) -> Database {
        Database::create(path).unwrap()
    }

    /// Write `records` single-event records into one memory under `cap`,
    /// reading the history back after every write.
    fn fill(cap: u32, records: u64) {
        let dir = tempfile::tempdir().unwrap();
        let db = create(&dir.path().join("history.redb"));
        let memory = memory(1);
        for lsn in 1..=records {
            append(&db, memory, lsn, &[event(nth_change(lsn))], cap).unwrap();
            let kept = lsn.min(u64::from(cap));
            let expected: Vec<_> = (lsn - kept + 1..=lsn).map(single).collect();
            let floor = (lsn > kept).then_some((lsn - kept, 0));
            assert_history(&db, memory, cap, &expected, floor);
        }
    }

    const CAP: u32 = 4;

    #[test]
    fn a_memory_one_below_the_cap_keeps_every_entry_with_no_floor() {
        fill(CAP, u64::from(CAP) - 1);
    }

    #[test]
    fn a_memory_at_the_cap_keeps_every_entry_with_no_floor() {
        fill(CAP, u64::from(CAP));
    }

    #[test]
    fn one_record_past_the_cap_drops_only_the_oldest_from_every_index() {
        fill(CAP, u64::from(CAP) + 1);
    }

    #[test]
    fn a_cap_of_one_keeps_only_the_newest_entry() {
        fill(1, 3);
    }

    #[test]
    fn a_record_wider_than_the_cap_keeps_its_newest_events() {
        let dir = tempfile::tempdir().unwrap();
        let db = create(&dir.path().join("history.redb"));
        let memory = memory(1);
        append(&db, memory, 1, &[event(HistoryChange::Stored)], 1).unwrap();
        assert_history(&db, memory, 1, &[single(1)], None);

        let forget = HistoryChange::Forgotten(HistoryForgetMode::Soft);
        append(
            &db,
            memory,
            2,
            &[event(retracted()), event(forget.clone())],
            1,
        )
        .expect("a cascade wider than the cap is not an inconsistent index");
        assert_history(&db, memory, 1, &[(2, 1, forget)], Some((2, 0)));
    }

    #[test]
    fn a_record_wider_than_the_cap_keeps_a_dense_tail_of_ordinals() {
        let dir = tempfile::tempdir().unwrap();
        let db = create(&dir.path().join("history.redb"));
        let memory = memory(1);
        append(&db, memory, 1, &[event(HistoryChange::Stored)], 2).unwrap();
        assert_history(&db, memory, 2, &[single(1)], None);

        let forget = HistoryChange::Forgotten(HistoryForgetMode::Soft);
        let cascade = [
            event(retracted()),
            event(retracted()),
            event(forget.clone()),
        ];
        append(&db, memory, 2, &cascade, 2).unwrap();
        assert_history(
            &db,
            memory,
            2,
            &[(2, 1, retracted()), (2, 2, forget)],
            Some((2, 0)),
        );

        append(&db, memory, 3, &[event(HistoryChange::Restored)], 2).unwrap();
        assert_history(
            &db,
            memory,
            2,
            &[
                (2, 2, HistoryChange::Forgotten(HistoryForgetMode::Soft)),
                (3, 0, HistoryChange::Restored),
            ],
            Some((2, 1)),
        );
    }

    #[test]
    fn a_lowered_cap_limits_reads_immediately_and_trims_disk_at_the_next_write() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("history.redb");
        let written = memory(1);
        let untouched = memory(2);
        let ten: Vec<_> = (1..=10).map(single).collect();
        let capped = &ten[7..];
        {
            let db = create(&path);
            for lsn in 1..=10 {
                for memory in [written, untouched] {
                    append(&db, memory, lsn, &[event(nth_change(lsn))], 5_000).unwrap();
                }
            }
            for memory in [written, untouched] {
                assert_history(&db, memory, 5_000, &ten, None);
                assert_history_read(&db, memory, 3, capped, Some((7, 0)));
                assert_history_on_disk(&db, memory, &ten, None);
            }
        }

        let db = Database::open(&path).unwrap();
        for memory in [written, untouched] {
            assert_history_read(&db, memory, 3, capped, Some((7, 0)));
            assert_history_on_disk(&db, memory, &ten, None);
        }

        append(&db, written, 11, &[event(nth_change(11))], 3).unwrap();
        let newest: Vec<_> = (9..=11).map(single).collect();
        assert_history(&db, written, 3, &newest, Some((8, 0)));
        assert_history_read(&db, untouched, 3, capped, Some((7, 0)));
        assert_history_on_disk(&db, untouched, &ten, None);
        drop(db);

        let db = Database::open(&path).unwrap();
        assert_history(&db, written, 3, &newest, Some((8, 0)));
        assert_history_read(&db, untouched, 3, capped, Some((7, 0)));
        assert_history_on_disk(&db, untouched, &ten, None);
    }
}
