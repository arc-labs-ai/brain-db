use super::*;
use crate::entity::merge::{merge_entity, unmerge_entity, MergeActor};
use crate::recovery::currency::{void_statement, VoidOutcome};
use crate::schema::predicate::{predicate_get, predicate_intern, predicate_surface};
use crate::statement::{statement_create_resolved, statement_retract, CellEnding};
use crate::tables::entity_class::{classes_of_entity, ClassTagWriter, CLASSES_BY_ENTITY_TABLE};
use crate::tables::entity_type::{intern_open_class_type, OpenClassName, ENTITY_TYPES_TABLE};
use crate::tables::lexical_postings::{
    generation_term_frontier, lexical_key, LEXICAL_FORWARD_TABLE,
};
use crate::tables::scope::DeclScope;
use crate::tables::statement::{
    statement_from_metadata, OpenStatementRows, STATEMENTS_BY_EVIDENCE_TABLE,
};
use crate::{AnalyzerFingerprint, LexicalAnalyzer};
use brain_core::{
    Entity, EntityId, EvidenceEntry, EvidenceRef, ExtractorId, Polarity, PredicateId, Statement,
    StatementId, StatementKind, StatementObject, SubjectRef, TombstoneReason, TrustTier,
    WriterChannel,
};
use proptest::prelude::*;
use redb::{
    MultimapTableDefinition, ReadTransaction, ReadableMultimapTable, TableDefinition,
    WriteTransaction,
};
use std::collections::{BTreeMap, BTreeSet};

const BODY: &str = "shared shared native";
const AT: u64 = 1_700_000_000_000_004_000;
const FIRST_COMMIT: Lsn = Lsn(2);
type Point = ([u8; 16], [u8; 32]);
type Counts = BTreeMap<Point, (bool, u32)>;

#[derive(Clone)]
struct Analyzer;

impl LexicalAnalyzer for Analyzer {
    fn fingerprint(&self) -> AnalyzerFingerprint {
        AnalyzerFingerprint::new([0x41; 32])
    }

    fn terms(&self, text: &str, out: &mut Vec<String>) {
        out.extend(text.split_whitespace().map(str::to_ascii_lowercase));
    }
}

fn keys() -> InMemoryEntityKeys {
    InMemoryEntityKeys::new([9; 32])
}

fn begin(db: &MetadataDb, scope: RowScope, lsn: Lsn) -> StatementWriteTransaction {
    db.statement_write_txn_with_generation_terms(scope, lsn, Arc::new(Analyzer), &keys())
        .unwrap()
}

fn provision() -> (tempfile::TempDir, MetadataDb, RowScope, std::path::PathBuf) {
    let (root, db, pin, _) = open_records(0);
    let identity = pin.identity();
    let scope = RowScope::new(NAMESPACE, identity.space());
    let untracked = db.statement_write_txn().unwrap();
    untracked.commit().unwrap();
    assert_eq!(
        generation_term_frontier(&db.read_txn().unwrap()).unwrap(),
        Lsn::ZERO
    );
    let write = begin(&db, scope, FIRST_COMMIT);
    let keys = keys();
    let indexer = LexicalIndexing::new(&Analyzer, &keys);
    for lsn in 1..=FIRST_COMMIT.raw() {
        let id = memory(lsn);
        let sealed = seal_encode_payloads(Some(&keys), scope, id, None, BODY, &[]).unwrap();
        let mut body = fingerprint_test_body(id, NAMESPACE, scope.space(), lsn as u8, [0; 32]);
        body.content_hash = None;
        body.sealed_text = sealed.sealed_text;
        body.text_len = sealed.text_len;
        let encode = SpaceEncodePayload::new(identity, body.request_id, body).unwrap();
        pin.write_space_encode_stored(
            &db,
            &write,
            NAMESPACE,
            Lsn(lsn),
            &encode,
            &keys,
            Some(&indexer),
        )
        .unwrap();
    }
    write.commit().unwrap();
    let path = std::fs::canonicalize(db.path()).unwrap();
    (root, db, scope, path)
}

fn full_recount(read: &ReadTransaction, scope: RowScope) -> Counts {
    let key = lexical_key(read, Some(&keys()), scope.namespace_id, scope.space()).unwrap();
    let mut counts = Counts::new();
    let body = read.open_multimap_table(LEXICAL_FORWARD_TABLE).unwrap();
    let statements = read.open_statement_rows().unwrap();
    let evidence = read.open_table(STATEMENTS_BY_EVIDENCE_TABLE).ok();
    let classes = read.open_table(CLASSES_BY_ENTITY_TABLE).ok();
    let types = read.open_table(ENTITY_TYPES_TABLE).unwrap();
    for memory in read.open_table(MEMORIES_TABLE).unwrap().iter().unwrap() {
        let (id, row) = memory.unwrap();
        let (id, row) = (id.value(), row.value());
        if !row.is_active() || !scope.owns(row.namespace_id, row.space_id_bytes) {
            continue;
        }
        for entry in body.get(id).unwrap() {
            let (term, frequency) = entry.unwrap().value();
            if frequency > 0 {
                counts.entry((id, term)).or_default().0 = true;
            }
        }
        for entry in statements.iter().unwrap() {
            let (_, row) = entry.unwrap();
            let row = row.value();
            if row.scope() != scope
                || !row.is_current()
                || !row.is_readable()
                || !evidence.as_ref().is_some_and(|index| {
                    index
                        .get((
                            scope.namespace_id,
                            scope.space_id_bytes,
                            id,
                            row.statement_id_bytes,
                        ))
                        .unwrap()
                        .is_some()
                })
            {
                continue;
            }
            let fact = statement_from_metadata(&row).unwrap();
            let mut terms = Vec::new();
            if let Some(predicate) = predicate_get(read, fact.predicate).unwrap() {
                Analyzer.terms(
                    &predicate_surface(&predicate.name).replace('_', " "),
                    &mut terms,
                );
            }
            let subject = match fact.subject {
                SubjectRef::Entity(entity) => Some(entity),
                _ => None,
            };
            let object = match fact.object {
                StatementObject::Entity(entity) => Some(entity),
                _ => None,
            };
            if let Some(classes) = &classes {
                for entity in subject.into_iter().chain(object) {
                    let row = crate::entity::ops::entity_identity_get(read, entity)
                        .unwrap()
                        .unwrap();
                    if !row.is_tombstoned() && row.scope() == scope {
                        for class in classes_of_entity(classes, scope, entity, usize::MAX).unwrap()
                        {
                            let definition = types.get(class.raw()).unwrap().unwrap().value();
                            Analyzer.terms(&definition.name, &mut terms);
                        }
                    }
                }
            }
            for term in terms
                .iter()
                .map(|term| *key.digest(term).as_bytes())
                .collect::<BTreeSet<_>>()
            {
                counts.entry((id, term)).or_default().1 += 1;
            }
        }
    }
    counts
}

fn assert_recount(db: &MetadataDb, scope: RowScope, through: Lsn) {
    // Inspect all four persisted views of the generation term counts.
    let read = db.read_txn().unwrap();
    let expected = full_recount(&read, scope);
    let points = TableDefinition::<Point, (bool, u32)>::new("lexical_generation_term_counts");
    let forward =
        MultimapTableDefinition::<[u8; 16], [u8; 32]>::new("lexical_generation_term_forward");
    let inverted =
        MultimapTableDefinition::<[u8; 32], [u8; 16]>::new("lexical_generation_term_inverted");
    let frequencies =
        TableDefinition::<[u8; 32], u64>::new("lexical_generation_term_document_frequencies");
    let actual: Counts = read
        .open_table(points)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| {
            let (key, value) = entry.unwrap();
            (key.value(), value.value())
        })
        .collect();
    assert_eq!(actual, expected, "point counts through {through:?}");
    let expected_members: BTreeSet<_> = expected.keys().copied().collect();
    let mut members = BTreeSet::new();
    for row in read.open_multimap_table(forward).unwrap().iter().unwrap() {
        let (memory, terms) = row.unwrap();
        members.extend(terms.map(|term| (memory.value(), term.unwrap().value())));
    }
    assert_eq!(members, expected_members);
    members.clear();
    for row in read.open_multimap_table(inverted).unwrap().iter().unwrap() {
        let (term, memories) = row.unwrap();
        members.extend(memories.map(|memory| (memory.unwrap().value(), term.value())));
    }
    assert_eq!(members, expected_members);
    let mut expected_frequencies = BTreeMap::<_, u64>::new();
    for (_, term) in expected_members {
        *expected_frequencies.entry(term).or_default() += 1;
    }
    let actual_frequencies: BTreeMap<_, _> = read
        .open_table(frequencies)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| {
            let (key, value) = entry.unwrap();
            (key.value(), value.value())
        })
        .collect();
    assert_eq!(actual_frequencies, expected_frequencies);
    assert_eq!(generation_term_frontier(&read).unwrap(), through);
}

fn register_entity(
    txn: &WriteTransaction,
    scope: RowScope,
    name: &str,
    source: MemoryId,
) -> EntityId {
    let id = EntityId::new();
    let entity_type = crate::test_support::fixture_entity_type(txn, scope.namespace_id, "Person");
    let entity = Entity::new_active(id, entity_type, name.into(), name.into(), AT);
    crate::entity::ops::entity_put_named(
        txn,
        &keys(),
        scope,
        &entity,
        None,
        SessionId::NONE,
        source,
        AT,
    )
    .unwrap();
    id
}

fn attribute(
    subject: EntityId,
    object: EntityId,
    predicate: PredicateId,
    kind: StatementKind,
    tier: TrustTier,
    sources: &[MemoryId],
) -> Statement {
    let writer = WriterChannel::first_party(u64::from(tier as u8) + 1);
    let evidence = sources
        .iter()
        .map(|&source| {
            EvidenceEntry::from_parts(
                source,
                writer.source_group(),
                0.8,
                AT,
                ExtractorId::default(),
            )
        })
        .collect();
    Statement::new_root(
        StatementId::new(),
        kind,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Entity(object),
        Polarity::Affirmed,
        tier,
        writer,
        0.8,
        EvidenceRef::inline(evidence),
        ExtractorId::default(),
        AT,
        1,
    )
}

fn stage_forget(
    db: &MetadataDb,
    txn: &StatementWriteTransaction,
    scope: RowScope,
    id: MemoryId,
    lsn: Lsn,
) {
    let payload = ForgetPayload {
        memory_id: id,
        request_id: RequestId::from([0x77; 16]),
        space_id: scope.space(),
        namespace_id: scope.namespace(),
        mode: ForgetMode::Soft,
        reason: ForgetReason::ClientRequest,
    };
    let at = AT + lsn.raw();
    let prior = db
        .forget_memory_in_txn(txn, lsn.raw(), at, &payload)
        .unwrap();
    cascade_space_forget(txn, &payload, lsn.raw(), prior, at, db.forget_grace()).unwrap();
}

fn stage_restore(txn: &StatementWriteTransaction, scope: RowScope, id: MemoryId, lsn: Lsn) {
    let payload = RestorePayload {
        memory_id: id,
        request_id: RequestId::from([0x78; 16]),
        space_id: scope.space(),
        namespace_id: scope.namespace(),
    };
    let at = AT + lsn.raw();
    assert!(MetadataDb::apply_restore_in_txn(txn, lsn.raw(), at, &payload, false).unwrap());
    revert_space_forget(txn, scope, id, at).unwrap();
    SourceEvidence::restore(txn, scope, id, at).unwrap();
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 12, failure_persistence: None, ..ProptestConfig::default() })]
    #[test]
    fn generation_term_lifecycle_matches_a_full_recount(
        class_number in 0..256_u16,
        original_slot in 1..=2_u64,
        retag_requests in prop::collection::vec(any::<bool>(), 0..6),
    ) {
        let (_root, db, scope, _path) = provision();
        assert_recount(&db, scope, FIRST_COMMIT);
        let original = memory(original_slot);
        let other = memory(3 - original_slot);
        let mut through = FIRST_COMMIT.raw();
        let mut step = || {
            through += 1;
            (begin(&db, scope, Lsn(through)), Lsn(through))
        };
        let finish = |write: StatementWriteTransaction, lsn| {
            write.commit().unwrap();
            assert_recount(&db, scope, lsn);
        };

        let (write, lsn) = step();
        let subject = register_entity(&write, scope, "subject", other);
        let object = register_entity(&write, scope, "object", original);
        let replacement = register_entity(&write, scope, "replacement", other);
        let relation = predicate_intern(&write, DeclScope::base("fixture"), "shared_relation",
            Some(StatementKind::Fact), 1, 1, "", false, AT).unwrap();
        let predicate = predicate_intern(&write, DeclScope::base("fixture"), "shared_position",
            Some(StatementKind::Attribute), 1, 1, "", false, AT).unwrap();
        let class = intern_open_class_type(&write, scope,
            &OpenClassName::parse(&format!("class{class_number}")).unwrap(), AT).unwrap();
        let reference = attribute(subject, object, relation, StatementKind::Fact, TrustTier::Observed, &[other]);
        let self_reference = attribute(object, object, relation, StatementKind::Fact, TrustTier::Observed, &[original]);
        let old = attribute(subject, object, predicate, StatementKind::Attribute, TrustTier::Observed, &[original]);
        for fact in [&reference, &self_reference, &old] {
            assert_eq!(statement_create_resolved(&write, scope, SessionId::NONE, fact, AT).unwrap(), CellEnding::Admitted);
        }
        finish(write, lsn);

        for tagged in retag_requests.into_iter().chain([true]) {
            let (write, lsn) = step();
            {
                let mut tags = ClassTagWriter::open(&write).unwrap();
                if tagged {
                    tags.tag(scope, object, class).unwrap();
                    assert!(!tags.tag(scope, object, class).unwrap());
                } else {
                    tags.untag(scope, object, class).unwrap();
                    assert!(!tags.untag(scope, object, class).unwrap());
                }
            }
            finish(write, lsn);
        }

        let (write, lsn) = step();
        let winner = attribute(subject, replacement, predicate, StatementKind::Attribute, TrustTier::Asserted, &[other]);
        assert!(matches!(
            statement_create_resolved(&write, scope, SessionId::NONE, &winner, AT + lsn.raw()).unwrap(),
            CellEnding::Won { superseded, .. } if superseded == [old.id]
        ));
        finish(write, lsn);

        let (write, lsn) = step();
        assert!(matches!(void_statement(&write, scope, winner.id, None, &[old.id.to_bytes()], AT + lsn.raw()).unwrap(), VoidOutcome::Voided { .. }));
        finish(write, lsn);

        let (write, lsn) = step();
        let actor = MergeActor::Space(scope.space_id_bytes);
        let merge = merge_entity(&write, replacement, object, 1.0, "fixture".into(), actor, 1, AT + lsn.raw()).unwrap();
        assert!(merge.statements_rerouted > 0);
        finish(write, lsn);

        let (write, lsn) = step();
        assert_eq!(unmerge_entity(&write, object, actor, AT + lsn.raw()).unwrap(), replacement);
        finish(write, lsn);

        let (write, lsn) = step();
        stage_forget(&db, &write, scope, original, lsn);
        finish(write, lsn);
        {
            let read = db.read_txn().unwrap();
            let tags = read.open_table(CLASSES_BY_ENTITY_TABLE).unwrap();
            assert!(classes_of_entity(&tags, scope, object, usize::MAX).unwrap().is_empty());
        }

        let (write, lsn) = step();
        stage_restore(&write, scope, original, lsn);
        finish(write, lsn);
        {
            let read = db.read_txn().unwrap();
            let tags = read.open_table(CLASSES_BY_ENTITY_TABLE).unwrap();
            assert_eq!(classes_of_entity(&tags, scope, object, usize::MAX).unwrap(), [class]);
        }

        let (write, lsn) = step();
        statement_retract(&write, old.id, TombstoneReason::Retract, AT + lsn.raw()).unwrap();
        finish(write, lsn);
    }
}

#[test]
fn generation_term_recount_recovers_at_the_records_commit_boundary() {
    const PATH: &str = "BRAIN_TEST_TERM_SEAM_RECORDS";
    const AFTER: &str = "BRAIN_TEST_TERM_SEAM_AFTER_COMMIT";
    const EXIT_AT_BOUNDARY: i32 = 42;
    let claim_lsn = Lsn(FIRST_COMMIT.raw() + 1);
    let lsn = Lsn(claim_lsn.raw() + 1);
    let scope = RowScope::new(NAMESPACE, SpaceId::from([7; 16]));
    let id = memory(1);

    if let Some(path) = std::env::var_os(PATH) {
        let db = MetadataDb::open(path).unwrap();
        let write = begin(&db, scope, lsn);
        stage_forget(&db, &write, scope, id, lsn);
        if std::env::var_os(AFTER).is_some() {
            write.commit_durable().unwrap();
        }
        std::process::exit(EXIT_AT_BOUNDARY);
    }

    for committed in [false, true] {
        let (_root, db, provisioned_scope, path) = provision();
        assert_eq!(scope, provisioned_scope);
        let write = begin(&db, scope, claim_lsn);
        let subject = register_entity(&write, scope, "witness", id);
        let object = register_entity(&write, scope, "event", id);
        let predicate = predicate_intern(
            &write,
            DeclScope::base("fixture"),
            "involved_in",
            Some(StatementKind::Fact),
            1,
            1,
            "",
            false,
            AT,
        )
        .unwrap();
        let fact = attribute(
            subject,
            object,
            predicate,
            StatementKind::Fact,
            TrustTier::Observed,
            &[id],
        );
        assert_eq!(
            statement_create_resolved(&write, scope, SessionId::NONE, &fact, AT).unwrap(),
            CellEnding::Admitted,
        );
        write.commit().unwrap();
        assert_recount(&db, scope, claim_lsn);
        drop(db);
        let (_, module) = module_path!().split_once("::").unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .arg("--exact")
            .arg(format!(
                "{module}::generation_term_recount_recovers_at_the_records_commit_boundary"
            ))
            .env(PATH, &path)
            .env_remove(AFTER);
        if committed {
            child.env(AFTER, "1");
        }
        assert_eq!(child.status().unwrap().code(), Some(EXIT_AT_BOUNDARY));

        let db = MetadataDb::open(&path).unwrap();
        let read = db.read_txn().unwrap();
        assert_eq!(
            read.open_table(MEMORIES_TABLE)
                .unwrap()
                .get(id.to_be_bytes())
                .unwrap()
                .unwrap()
                .value()
                .is_active(),
            !committed
        );
        drop(read);
        assert_recount(&db, scope, if committed { lsn } else { claim_lsn });
        let replay = begin(&db, scope, lsn);
        stage_forget(&db, &replay, scope, id, lsn);
        replay.commit().unwrap();
        assert_recount(&db, scope, lsn);
    }
}
