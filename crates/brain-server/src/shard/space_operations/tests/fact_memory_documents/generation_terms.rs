use std::collections::BTreeSet;
use std::rc::Rc;

use brain_core::{StatementObject, SubjectRef};
use brain_metadata::schema::predicate::{predicate_get, predicate_surface};
use brain_metadata::tables::entity_class::{classes_of_entity, CLASSES_BY_ENTITY_TABLE};
use brain_metadata::tables::entity_type::ENTITY_TYPES_TABLE;
use brain_metadata::tables::lexical_postings::{
    generation_term_frontier, lexical_key, GenerationTermReader, LEXICAL_FORWARD_TABLE,
};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::statement::{
    statement_from_metadata, OpenStatementRows, STATEMENTS_BY_EVIDENCE_TABLE,
};
use brain_metadata::{RowScope, SubjectDataKeys};
use brain_planner::executor::ProcessLexicalAnalyzer;
use brain_protocol::{ForgetMode, ForgetRequest};
use brain_storage::arena::ArenaFile;
use brain_storage::wal::{Wal, WalReader};
use redb::{
    MultimapTableDefinition, ReadTransaction, ReadableMultimapTable, ReadableTable, TableDefinition,
};

use super::*;

type Point = ([u8; 16], [u8; 32]);
type Counts = BTreeMap<Point, (bool, u32)>;

fn full_recount(read: &ReadTransaction, scope: RowScope, keys: &dyn SubjectDataKeys) -> Counts {
    let analyzer = ProcessLexicalAnalyzer::shared();
    let key = lexical_key(read, Some(keys), scope.namespace_id, scope.space()).unwrap();
    let memories = read.open_table(MEMORIES_TABLE).unwrap();
    let native = read.open_multimap_table(LEXICAL_FORWARD_TABLE).unwrap();
    let statements = read.open_statement_rows().unwrap();
    let evidence = read.open_table(STATEMENTS_BY_EVIDENCE_TABLE).ok();
    let classes = read.open_table(CLASSES_BY_ENTITY_TABLE).ok();
    let types = read.open_table(ENTITY_TYPES_TABLE).unwrap();
    let mut counts = Counts::new();
    for memory in memories.iter().unwrap() {
        let (id, row) = memory.unwrap();
        let (id, row) = (id.value(), row.value());
        if !row.is_active() || !scope.owns(row.namespace_id, row.space_id_bytes) {
            continue;
        }
        for term in native.get(id).unwrap() {
            let (digest, frequency) = term.unwrap().value();
            if frequency > 0 {
                counts.entry((id, digest)).or_default().0 = true;
            }
        }
        for row in statements.iter().unwrap() {
            let row = row.unwrap().1.value();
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
                analyzer.terms(
                    &predicate_surface(&predicate.name).replace('_', " "),
                    &mut terms,
                );
            }
            let entities: BTreeSet<_> = [
                match fact.subject {
                    SubjectRef::Entity(entity) => Some(entity),
                    _ => None,
                },
                match fact.object {
                    StatementObject::Entity(entity) => Some(entity),
                    _ => None,
                },
            ]
            .into_iter()
            .flatten()
            .collect();
            if let Some(classes) = &classes {
                for entity in entities {
                    let identity = brain_metadata::entity::ops::entity_identity_get(read, entity)
                        .unwrap()
                        .unwrap();
                    if identity.scope() == scope && !identity.is_tombstoned() {
                        for class in classes_of_entity(classes, scope, entity, usize::MAX).unwrap()
                        {
                            let name = types.get(class.raw()).unwrap().unwrap().value().name;
                            analyzer.terms(&name, &mut terms);
                        }
                    }
                }
            }
            for digest in terms
                .iter()
                .map(|term| *key.digest(term).as_bytes())
                .collect::<BTreeSet<_>>()
            {
                counts.entry((id, digest)).or_default().1 += 1;
            }
        }
    }
    counts
}

fn recount(
    read: &ReadTransaction,
    scope: RowScope,
    keys: &dyn SubjectDataKeys,
    through: Lsn,
) -> Counts {
    let expected = full_recount(read, scope, keys);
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
    assert_eq!(
        actual, expected,
        "generation term point counts through {through:?}"
    );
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
    assert_eq!(generation_term_frontier(read).unwrap(), through);
    assert!(
        GenerationTermReader::at_records_frontier(
            read,
            scope,
            keys,
            brain_metadata::LexicalAnalyzer::fingerprint(&ProcessLexicalAnalyzer)
        )
        .unwrap()
        .is_some(),
        "generation term rows cover every record committed through {through:?}"
    );
    actual
}

async fn live_counts(owner: &DocumentOwner, fixture: &Fixture) -> Counts {
    let published = owner
        .owner
        .published(DocumentOwner::key(fixture), JobClass::Foreground, None)
        .await
        .unwrap();
    let read = published.read().unwrap();
    let through = Lsn(*owner.lsn.borrow());
    read.records()
        .with_scoped_snapshot(unavailable, |txn, scope| {
            Ok(recount(txn, scope, read.keys(), through))
        })
        .unwrap()
}

fn cold_counts(fixture: &Fixture, through: Lsn) -> Counts {
    fixture.stored(fixture.first, |resident, root, binding| {
        let keys = root.entity_keys(binding).unwrap();
        resident
            .with_scoped_snapshot(unavailable, |txn, scope| {
                Ok(recount(txn, scope, &keys, through))
            })
            .unwrap()
    })
}

fn forget(
    owner: &DocumentOwner,
    fixture: &Fixture,
    memory: MemoryId,
) -> impl Future<Output = Result<ResponseBody, OpError>> + 'static {
    let caller = owner.caller(fixture);
    let operation = brain_ops::NativeSingleOperation::prepare(
        &caller,
        RequestBody::Forget(ForgetRequest {
            memory_id: memory.raw(),
            mode: ForgetMode::Soft,
            txn_id: None,
            act_as: None,
        }),
    )
    .unwrap();
    owner.owner.clone().single_operation(caller, operation)
}

async fn withdraw_and_restore(owner: &DocumentOwner, fixture: &Fixture, memory: MemoryId) {
    let before = live_counts(owner, fixture).await;
    assert!(matches!(
        owner.written(forget(owner, fixture, memory)).await,
        ResponseBody::Forget(result) if !result.was_already_forgotten
    ));
    let forgotten = live_counts(owner, fixture).await;
    assert_eq!(
        forgotten,
        before
            .iter()
            .filter(|((id, _), _)| *id != memory.to_be_bytes())
            .map(|(point, count)| (*point, *count))
            .collect()
    );
    assert_eq!(
        owner
            .written(owner.owner.clone().restore_memory(
                NAMESPACE.into(),
                fixture.first.space(),
                memory
            ))
            .await,
        brain_ops::AdminRestoreOutcome::Restored
    );
    assert_eq!(live_counts(owner, fixture).await, before);
}

async fn forget_session(owner: &DocumentOwner, fixture: &Fixture, slot: u64) {
    let caller = owner.caller(fixture);
    let session = SessionId(slot);
    let mut phase = fixture.memory_phase(fixture.first, &caller, slot, TEXT, None);
    let Phase::UpsertMemory { session_id, .. } = &mut phase else {
        unreachable!("a fixture memory phase is an upsert");
    };
    *session_id = session;
    let request = RequestId::from(caller.operation_key().unwrap());
    let intent = fixture.intent_for_phase(fixture.first, request, slot as u8, phase);
    owner
        .written(owner.owner.clone().persist_encode(caller, intent))
        .await;
    let memory = fixture.memory(slot).to_be_bytes();
    assert!(live_counts(owner, fixture)
        .await
        .keys()
        .any(|(id, _)| *id == memory));
    let deleted = owner
        .written(owner.owner.clone().delete_session(
            owner.caller(fixture),
            brain_protocol::SessionDeleteRequest {
                session_id: session.raw(),
                hard: false,
                act_as: None,
            },
        ))
        .await;
    assert_eq!(deleted.memories_forgotten, 1);
    assert!(live_counts(owner, fixture)
        .await
        .keys()
        .all(|(id, _)| *id != memory));
}

#[test]
fn live_generation_terms_match_a_recount_through_claim_edits_and_memory_lifecycle() {
    let fixture = Fixture::with_space_schema(&format!(
        "{}\ndefine predicate bind {{\nkind: Fact\nsubject: Entity<Person>\nobject: Entity<Person>\n}}",
        Fixture::assertion_schema(),
    ));
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let subject = owner.entity(&fixture, ":Person", "Priya Nair").await;
        let survivor = owner.entity(&fixture, ":Person", "Other Person").await;
        let evidence = [fixture.memory(1)];
        let mut both = assertion(subject, "bind", "", &evidence);
        both.object = brain_protocol::StatementObjectWire::EntityRef(subject);
        owner
            .written(
                owner
                    .owner
                    .clone()
                    .write_claim(owner.caller(&fixture), RequestBody::StatementCreate(both)),
            )
            .await;
        let untagged = live_counts(&owner, &fixture).await;
        let target = derivation::target(&fixture, fixture.first);
        for slot in [2, 3] {
            let input = queued_input(&owner.owner, target, fixture.memory(slot)).await;
            let member = AssertionFixture::PERSON.classified_member(&input, Some("researcher"));
            let server = owner.owner.clone();
            let outcomes = owner
                .written(async move {
                    server
                        .commit_derivations(
                            target,
                            vec![member],
                            brain_workers::workers::CommitGate::default(),
                        )
                        .await
                        .map_err(unavailable)
                })
                .await;
            assert!(matches!(
                outcomes.as_slice(),
                [brain_workers::workers::DerivationMemberOutcome::Committed(
                    _
                )]
            ));
            let counts = live_counts(&owner, &fixture).await;
            assert!(counts
                .iter()
                .any(|(point, count)| point.0 == evidence[0].to_be_bytes()
                    && count.1 == 1
                    && !untagged.contains_key(point)));
        }

        let old = owner
            .claim(&fixture, subject, "affect", "measured effect", &evidence)
            .await;
        live_counts(&owner, &fixture).await;
        let replacement = owner
            .supersede(
                &fixture,
                old,
                subject,
                "affect",
                "corrected effect",
                &[fixture.memory(4)],
            )
            .await;
        live_counts(&owner, &fixture).await;
        let void = RequestBody::StatementVoid(brain_protocol::StatementVoidRequest {
            statement_id: replacement,
            reason_message: "measurement rejected".into(),
            act_as: None,
        });
        assert!(matches!(
            owner
                .written(owner.owner.clone().edit(owner.caller(&fixture), void))
                .await,
            ResponseBody::StatementVoid(_)
        ));
        live_counts(&owner, &fixture).await;
        owner.retract(&fixture, old).await;
        live_counts(&owner, &fixture).await;
        let merge = RequestBody::EntityMerge(brain_protocol::EntityMergeRequest {
            survivor,
            merged: subject,
            confidence: 1.0,
            reason: "aliases refer to the same entity".into(),
            act_as: None,
        });
        assert!(matches!(
            owner
                .written(owner.owner.clone().edit(owner.caller(&fixture), merge))
                .await,
            ResponseBody::EntityMerge(_)
        ));
        live_counts(&owner, &fixture).await;
        withdraw_and_restore(&owner, &fixture, evidence[0]).await;
        forget_session(&owner, &fixture, MEMORIES + 1).await;
        owner.stop().await;
    });
}

const SHARD: [u8; 16] = [5; 16];

async fn recording_owner(fixture: &Fixture) -> (DocumentOwner, Rc<Wal>) {
    let paths = ShardPaths::at(fixture.stores.catalog().shard_root());
    let wal = Rc::new(Wal::create(paths.wal_dir(), SHARD).await.unwrap());
    (resume_owner(fixture, &wal), wal)
}

fn resume_owner(fixture: &Fixture, wal: &Rc<Wal>) -> DocumentOwner {
    let mut owner = DocumentOwner::start(fixture);
    *owner.lsn.get_mut() = wal.next_lsn() - 1;
    owner.wal = Some(Rc::clone(wal));
    owner
}

fn replay(fixture: &Fixture) -> Lsn {
    let paths = ShardPaths::at(fixture.stores.catalog().shard_root());
    let mut arena = ArenaFile::open(paths.arena(), SHARD, MEMORIES).unwrap();
    let sinks = crate::shard::ShardRecoverySinks::new(fixture.stores.clone())
        .with_space_custody(
            Some(Arc::clone(&fixture.keys)),
            Vec::new(),
            NonZeroUsize::MIN,
        )
        .unwrap();
    let (report, _) =
        brain_storage::recovery::recover(&mut arena, &paths.wal_dir(), SHARD, &sinks).unwrap();
    sinks
        .space
        .as_ref()
        .unwrap()
        .finish(&fixture.stores)
        .unwrap();
    Lsn(report.next_lsn - 1)
}

#[test]
fn restarted_generation_replays_identical_term_counts_and_covers_an_equal_frontier() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let (owner, wal) = recording_owner(&fixture).await;
        owner.encode(&fixture, 1).await;
        owner.encode(&fixture, 2).await;
        let subject = owner.entity(&fixture, ":Person", "Source Person").await;
        let start = live_counts(&owner, &fixture).await;
        owner.stop().await;
        let records = fixture.frame_paths(fixture.first).records();
        let checkpoint = fixture._root.path().join("before-facts.redb");
        std::fs::copy(&records, &checkpoint).unwrap();

        let owner = resume_owner(&fixture, &wal);
        let id = owner
            .claim(
                &fixture,
                subject,
                "govern",
                "original",
                &[fixture.memory(1)],
            )
            .await;
        owner
            .supersede(
                &fixture,
                id,
                subject,
                "govern",
                "replacement",
                &[fixture.memory(2)],
            )
            .await;
        withdraw_and_restore(&owner, &fixture, fixture.memory(2)).await;
        let through = Lsn(*owner.lsn.borrow());
        let expected = live_counts(&owner, &fixture).await;
        assert_ne!(expected, start);
        owner.stop().await;
        wal.shutdown_in_place().await.unwrap();
        std::fs::copy(&checkpoint, &records).unwrap();

        assert_eq!(replay(&fixture), through);
        assert_eq!(cold_counts(&fixture, through), expected);
        assert_eq!(replay(&fixture), through);
        assert_eq!(cold_counts(&fixture, through), expected);
    });
}

#[test]
fn a_forget_synced_before_the_records_commit_recovers_the_generation_term_counts() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let (owner, wal) = recording_owner(&fixture).await;
        owner.encode(&fixture, 1).await;
        owner.encode(&fixture, 2).await;
        let subject = owner.entity(&fixture, ":Person", "Source Person").await;
        let memory = fixture.memory(1);
        owner
            .claim(
                &fixture,
                subject,
                "govern",
                "object",
                &[memory, fixture.memory(2)],
            )
            .await;
        let before = live_counts(&owner, &fixture).await;
        let old_frontier = Lsn(*owner.lsn.borrow());
        let pending = glommio::spawn_local(forget(&owner, &fixture, memory));
        let message = owner.drain.recv_async().await.unwrap();
        let [lsn]: [Lsn; 1] = wal
            .append_many(message.records)
            .await
            .unwrap()
            .try_into()
            .unwrap();
        // Stop the live apply at the transport boundary after the durable append.
        drop(message.reply);
        assert!(pending.await.is_err());
        owner.stop().await;
        wal.shutdown_in_place().await.unwrap();
        let paths = ShardPaths::at(fixture.stores.catalog().shard_root());
        let durable = WalReader::iter_from(paths.wal_dir(), SHARD, lsn.raw())
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        assert_eq!(durable.lsn, lsn);
        assert_eq!(cold_counts(&fixture, old_frontier), before);
        assert_eq!(replay(&fixture), lsn);
        let expected = before
            .into_iter()
            .filter(|((id, _), _)| *id != memory.to_be_bytes())
            .collect();
        assert_eq!(cold_counts(&fixture, lsn), expected);
    });
}

mod recall_parity;
