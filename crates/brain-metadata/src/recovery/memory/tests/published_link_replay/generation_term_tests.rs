use super::*;
use crate::entity::merge::{merge_entity, unmerge_entity, MergeActor};
use crate::recovery::currency::{void_statement, VoidOutcome};
use crate::schema::predicate::{predicate_get, predicate_intern, predicate_surface};
use crate::statement::{statement_create_resolved, statement_retract, CellEnding};
use crate::tables::entity_class::{
    classes_of_entity, ClassTagWriter, GenerationTermSources, CLASSES_BY_ENTITY_TABLE,
};
use crate::tables::entity_type::{intern_open_class_type, OpenClassName, ENTITY_TYPES_TABLE};
use crate::tables::lexical_postings::{
    ensure_lexical_key, generation_term_frontier, generation_terms_cover, lexical_key,
    stamp_analyzer, GenerationTermReader, GenerationTermRebuild, LEXICAL_FORWARD_TABLE,
    LEXICAL_KEY_ID_TABLE, LEXICAL_KEY_TABLE,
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
use std::num::NonZeroUsize;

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
    let identity = crate::PublishedSpaceRecords::read_snapshot_owner(read)
        .unwrap()
        .unwrap();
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
        let questions = crate::space_derivation::source_hype_questions(
            read,
            identity,
            scope,
            MemoryId::from_be_bytes(id),
            row.subject(),
            &keys(),
        )
        .unwrap();
        for question in questions {
            let mut terms = Vec::new();
            Analyzer.terms(question.text(), &mut terms);
            for term in terms {
                counts
                    .entry((id, *key.digest(&term).as_bytes()))
                    .or_default()
                    .0 = true;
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
    // A snapshot reads the term rows only when they cover its records frontier.
    let records = read
        .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
        .ok()
        .and_then(|table| table.get(()).unwrap().map(|row| Lsn(row.value() - 1)));
    let reader =
        GenerationTermReader::at_records_frontier(&read, scope, &keys(), Analyzer.fingerprint())
            .unwrap();
    let Some(reader) = reader else {
        assert_ne!(
            records,
            Some(through),
            "covered rows refused through {through:?}"
        );
        return;
    };
    assert_eq!(records, Some(through));
    let key = lexical_key(&read, Some(&keys()), scope.namespace_id, scope.space()).unwrap();
    for term in [
        "shared", "native", "relation", "position", "absent", "which", "asked",
    ] {
        assert_eq!(
            reader.document_frequency(term).unwrap(),
            expected_frequencies
                .get(key.digest(term).as_bytes())
                .copied()
                .unwrap_or(0),
            "{term} through {through:?}"
        );
    }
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
        let finish = |write: StatementWriteTransaction, lsn: Lsn| {
            write.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE).unwrap()
                .insert((), lsn.next().raw()).unwrap();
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
        let merge = merge_entity(&write, replacement, object, 1.0, "fixture".into(), actor, crate::entity::merge::MergeAuthority::Reviewer, 1, AT + lsn.raw()).unwrap();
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
        rebuild_terms(&db, scope, &Analyzer, lsn);
        assert_recount(&db, scope, lsn);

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

fn rebuild_terms(db: &MetadataDb, scope: RowScope, analyzer: &dyn LexicalAnalyzer, through: Lsn) {
    let read = db.read_txn().unwrap();
    let keys = keys();
    let key = match lexical_key(&read, Some(&keys), scope.namespace_id, scope.space()) {
        Ok(key) => Some(key),
        Err(crate::tables::lexical_postings::LexicalPostingsError::KeyAbsent) => None,
        Err(error) => panic!("{error}"),
    };
    let mut rebuild = GenerationTermRebuild::begin(db, NonZeroUsize::MIN).unwrap();
    let documents = crate::SourceDerivedTexts::recount_generation_terms(
        &read,
        scope,
        &keys,
        analyzer,
        key.as_ref(),
        &mut rebuild,
    )
    .unwrap();
    drop(read);
    rebuild
        .publish(through, key.as_ref(), analyzer.fingerprint(), documents)
        .unwrap();
}

#[test]
fn fresh_generation_term_rebuild_matches_incremental_counts_and_replaces_the_lexical_basis() {
    let (_root, db, scope, _) = provision();
    let through = FIRST_COMMIT.next();
    let write = begin(&db, scope, through);
    let subject = register_entity(&write, scope, "source", memory(1));
    let object = register_entity(&write, scope, "target", memory(2));
    let relation = predicate_intern(
        &write,
        DeclScope::base("fixture"),
        "shared_relation_relation",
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
        relation,
        StatementKind::Fact,
        TrustTier::Observed,
        &[memory(1), memory(2)],
    );
    assert_eq!(
        statement_create_resolved(&write, scope, SessionId::NONE, &fact, AT).unwrap(),
        CellEnding::Admitted
    );
    write
        .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
        .unwrap()
        .insert((), through.next().raw())
        .unwrap();
    write.commit().unwrap();

    assert_recount(&db, scope, through);
    rebuild_terms(&db, scope, &Analyzer, through);
    assert_recount(&db, scope, through);

    struct Uppercase;
    impl LexicalAnalyzer for Uppercase {
        fn fingerprint(&self) -> AnalyzerFingerprint {
            AnalyzerFingerprint::new([0x42; 32])
        }
        fn terms(&self, text: &str, out: &mut Vec<String>) {
            out.extend(text.split_whitespace().map(str::to_uppercase));
        }
    }

    let old = db.read_txn().unwrap();
    let keys = keys();
    let old_key = lexical_key(&old, Some(&keys), scope.namespace_id, scope.space()).unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let keyed = MetadataDb::open(scratch.path().join("new-key.redb")).unwrap();
    let mint = keyed.statement_write_txn().unwrap();
    let new_key =
        ensure_lexical_key(&mint, Some(&keys), scope.namespace_id, scope.space()).unwrap();
    assert_ne!(old_key.id(), new_key.id());
    let payload = mint
        .open_table(LEXICAL_KEY_TABLE)
        .unwrap()
        .get(0)
        .unwrap()
        .unwrap()
        .value();
    let write = db.statement_write_txn().unwrap();
    write
        .open_table(LEXICAL_KEY_TABLE)
        .unwrap()
        .insert(0, &payload)
        .unwrap();
    write
        .open_table(LEXICAL_KEY_ID_TABLE)
        .unwrap()
        .insert(0, new_key.id())
        .unwrap();
    stamp_analyzer(&write, Uppercase.fingerprint()).unwrap();
    write.commit().unwrap();

    // A tail write can commit records while the term corpus still uses the old basis.
    let replacement = through.next();
    let tail = db
        .statement_write_txn_with_generation_terms(scope, replacement, Arc::new(Uppercase), &keys)
        .unwrap();
    tail.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
        .unwrap()
        .insert((), replacement.next().raw())
        .unwrap();
    tail.commit().unwrap();
    let invalidated = db.read_txn().unwrap();
    assert_eq!(generation_term_frontier(&invalidated).unwrap(), Lsn::ZERO);
    assert!(
        !crate::tables::lexical_postings::generation_terms_can_advance(
            &invalidated,
            &old_key,
            Analyzer.fingerprint(),
        )
        .unwrap()
    );
    drop(invalidated);

    rebuild_terms(&db, scope, &Uppercase, replacement);
    let read = db.read_txn().unwrap();
    let expected = [memory(1), memory(2)].into_iter().flat_map(|memory| {
        ["SHARED", "NATIVE", "RELATION"]
            .into_iter()
            .map(move |term| (memory, term))
    });
    let reader = GenerationTermReader::after_recount(
        &read,
        scope,
        &keys,
        Uppercase.fingerprint(),
        replacement,
        expected,
    )
    .unwrap();
    assert_eq!(reader.through(), replacement);
    assert_eq!(reader.document_frequency("SHARED").unwrap(), 2);
    assert!(reader.memory_holds(memory(1), "RELATION").unwrap());
    assert_eq!(reader.document_frequency("relation").unwrap(), 0);

    assert!(GenerationTermReader::after_recount(
        &read,
        scope,
        &keys,
        Uppercase.fingerprint(),
        replacement,
        [memory(1), memory(2)]
            .into_iter()
            .flat_map(|memory| ["SHARED", "NATIVE", "RELATION"]
                .into_iter()
                .map(move |term| (memory, term)))
            .chain([(memory(1), "QUESTIONONLY")]),
    )
    .is_err());

    let old_reader = GenerationTermReader::after_recount(
        &old,
        scope,
        &keys,
        Analyzer.fingerprint(),
        through,
        [memory(1), memory(2)].into_iter().flat_map(|memory| {
            ["shared", "native", "relation"]
                .into_iter()
                .map(move |term| (memory, term))
        }),
    )
    .unwrap();
    assert_eq!(old_reader.document_frequency("relation").unwrap(), 2);
}

#[test]
fn a_fresh_empty_generation_certifies_generation_terms_at_zero() {
    let (_root, db, pin, _) = open_records(0);
    let scope = RowScope::new(NAMESPACE, pin.identity().space());
    let write = db.statement_write_txn().unwrap();
    stamp_analyzer(&write, Analyzer.fingerprint()).unwrap();
    write.commit().unwrap();
    let keys = keys();
    let absent = db.read_txn().unwrap();
    assert!(GenerationTermReader::after_recount(
        &absent,
        scope,
        &keys,
        Analyzer.fingerprint(),
        Lsn::ZERO,
        [],
    )
    .is_err());
    assert!(GenerationTermReader::at_records_frontier(
        &absent,
        scope,
        &keys,
        Analyzer.fingerprint()
    )
    .unwrap()
    .is_none());

    rebuild_terms(&db, scope, &Analyzer, Lsn::ZERO);
    let certified = db.read_txn().unwrap();
    assert!(generation_terms_cover(&certified, Analyzer.fingerprint(), Lsn::ZERO).unwrap());
    let reader = GenerationTermReader::after_recount(
        &certified,
        scope,
        &keys,
        Analyzer.fingerprint(),
        Lsn::ZERO,
        [],
    )
    .unwrap();
    assert_eq!(reader.through(), Lsn::ZERO);
    assert_eq!(reader.document_frequency("unfiled").unwrap(), 0);
    assert!(reader.memories("unfiled").unwrap().next().is_none());
}

#[test]
fn a_records_commit_that_changes_no_term_source_keeps_term_rows_covering_the_records() {
    let (_root, db, scope, _path) = provision();
    let commit = |lsn: u64, changes_a_term_source: bool| {
        let write = db.statement_write_txn().unwrap();
        if changes_a_term_source {
            GenerationTermSources::touch_memory(&write, scope, MemoryId::from_be_bytes([9; 16]))
                .unwrap();
        }
        crate::records_frontier::advance_next_lsn(&write, Lsn(lsn)).unwrap();
        write.commit().unwrap();
    };
    let covered = || {
        let read = db.read_txn().unwrap();
        GenerationTermReader::at_records_frontier(&read, scope, &keys(), Analyzer.fingerprint())
            .unwrap()
            .map(|reader| reader.through())
    };
    commit(FIRST_COMMIT.raw(), false);
    assert_eq!(covered(), Some(FIRST_COMMIT));

    let neutral = FIRST_COMMIT.raw() + 1;
    commit(neutral, false);
    assert_eq!(covered(), Some(Lsn(neutral)));
    assert_recount(&db, scope, Lsn(neutral));

    // A term source changed outside a term advance leaves the rows behind the
    // records, and a later neutral commit cannot cover what they never counted.
    commit(neutral + 1, true);
    assert_eq!(covered(), None);
    commit(neutral + 2, false);
    assert_eq!(covered(), None);
    assert_eq!(
        generation_term_frontier(&db.read_txn().unwrap()).unwrap(),
        Lsn(neutral)
    );
}

#[test]
fn answered_question_terms_count_once_per_active_memory_through_derive_withdraw_forget_restore_and_rebuild(
) {
    use crate::space_derivation::{publish_answered_questions, HypeQuestion};
    use brain_core::nodes::assertion_derivation::AnsweredQuestion;

    let (_root, db, scope, _path) = provision();
    let identity = crate::PublishedSpaceRecords::read_snapshot_owner(&db.read_txn().unwrap())
        .unwrap()
        .unwrap();
    let mut through = FIRST_COMMIT.raw();
    let mut commit = |stage: &dyn Fn(&StatementWriteTransaction, Lsn)| {
        through += 1;
        let lsn = Lsn(through);
        let write = begin(&db, scope, lsn);
        stage(&write, lsn);
        write
            .open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)
            .unwrap()
            .insert((), lsn.next().raw())
            .unwrap();
        write.commit().unwrap();
        assert_recount(&db, scope, lsn);
        lsn
    };
    let derive = |write: &StatementWriteTransaction, memory: MemoryId, texts: &[&str]| {
        let answer = brain_core::time::Span::new(0, 6).unwrap();
        let questions: Vec<HypeQuestion> = texts
            .iter()
            .map(|text| HypeQuestion::new(&AnsweredQuestion::new(text, answer).unwrap(), None))
            .collect();
        publish_answered_questions(
            write,
            identity,
            scope,
            memory,
            BODY,
            None,
            &keys(),
            &questions,
        )
        .unwrap();
    };
    let holders = |term: &str| {
        let read = db.read_txn().unwrap();
        GenerationTermReader::at_records_frontier(&read, scope, &keys(), Analyzer.fingerprint())
            .unwrap()
            .expect("the term rows cover the records")
            .document_frequency(term)
            .unwrap()
    };
    let counts = |terms: [&str; 4]| terms.map(&holders);
    const TERMS: [&str; 4] = ["which", "asked", "native", "shared"];

    // A question's word counts once per memory, also when its body holds it.
    commit(&|write, _| {
        derive(write, memory(1), &["which native ?", "which shared ?"]);
        derive(write, memory(2), &["which asked ?"]);
    });
    assert_eq!(counts(TERMS), [2, 1, 2, 2]);

    // A derivation that answers no question withdraws its source's words.
    commit(&|write, _| derive(write, memory(2), &[]));
    assert_eq!(counts(TERMS), [1, 0, 2, 2]);

    // A repeated derivation files the same words once.
    for _ in 0..2 {
        commit(&|write, _| derive(write, memory(2), &["which asked ?"]));
        assert_eq!(counts(TERMS), [2, 1, 2, 2]);
    }

    // A forgotten memory's questions stop counting until it is restored.
    commit(&|write, lsn| stage_forget(&db, write, scope, memory(2), lsn));
    assert_eq!(counts(TERMS), [1, 0, 1, 1]);
    let restored = commit(&|write, lsn| stage_restore(write, scope, memory(2), lsn));
    assert_eq!(counts(TERMS), [2, 1, 2, 2]);

    // A rebuild from the records counts exactly what the commits counted,
    // also for a memory forgotten when it runs and restored after it.
    rebuild_terms(&db, scope, &Analyzer, restored);
    assert_recount(&db, scope, restored);
    assert_eq!(counts(TERMS), [2, 1, 2, 2]);
    let forgotten = commit(&|write, lsn| stage_forget(&db, write, scope, memory(1), lsn));
    rebuild_terms(&db, scope, &Analyzer, forgotten);
    assert_recount(&db, scope, forgotten);
    assert_eq!(counts(TERMS), [1, 1, 1, 1]);
    commit(&|write, lsn| stage_restore(write, scope, memory(1), lsn));
    assert_eq!(counts(TERMS), [2, 1, 2, 2]);
}
