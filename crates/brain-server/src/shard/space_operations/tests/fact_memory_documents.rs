//! A memory's lexical document carries the relation words and entity classes
//! of the facts it evidences. Every committed claim, superseding edit,
//! withdrawal and graph-written fact leaves each memory's live document equal
//! to the document a rebuild projects from the records, so the number of
//! memories holding a relation word is exact after every write.
//!
//! The owner's memory index is the stream of memory batches it publishes:
//! each batch replaces or removes the documents it names. The rebuild is
//! every active memory's document projected from one records snapshot.

use std::cell::RefCell;
use std::collections::BTreeMap;

use proptest::prelude::*;
use proptest::sample::Index;
use tracing::Instrument;

use brain_ops::index::text_indexer::memory::MemoryDocument;
use brain_ops::index::text_indexer::{
    lexical_indexes, spawn_statement_text_indexer_local, CommitPolicy, LexicalUpdates,
    MemoryTextDispatcher, MemoryTextOp, StatementTextDispatcher,
};
use brain_protocol::{RequestBody, ResponseBody};

use super::derivation::encode;
use super::*;

/// The fact predicates of the schema below, each over a person subject.
const PREDICATES: [&str; 3] = ["affect", "govern", "observe"];

/// The memories every case encodes before its facts, slots `1..=MEMORIES`.
const MEMORIES: u64 = 4;

fn schema() -> String {
    let mut source = format!(
        "namespace {NAMESPACE}\n\
         define entity_type Concept {{}}\n\
         define entity_type Person {{}}\n"
    );
    for predicate in PREDICATES {
        source.push_str(&format!(
            "define predicate {predicate} {{\n    kind: Fact\n    subject: Entity<Person>\n    object: Value<text>\n}}\n"
        ));
    }
    source
}

/// A space owner publishing memory documents to a recorded memory index and
/// statement documents to a live statement indexer.
struct DocumentOwner {
    owner: Arc<SpaceOperations>,
    drain: flume::Receiver<WalAppendMessage>,
    memory_ops: flume::Receiver<MemoryTextOp>,
    live: RefCell<BTreeMap<MemoryId, MemoryDocument>>,
    lsn: RefCell<u64>,
    wal: Option<std::rc::Rc<brain_storage::wal::Wal>>,
    shutdown: flume::Sender<()>,
    _control: flume::Sender<brain_ops::index::text_indexer::IndexerControl>,
    indexer: glommio::Task<()>,
}

impl DocumentOwner {
    fn start(fixture: &Fixture) -> Self {
        let generation_lexical = Arc::new(crate::shard::tantivy_recovery::GenerationLexical::new(
            fixture.stores.clone(),
            Arc::new(CustodyCache::new(Some(fixture.keys.clone()))),
            brain_core::bounds::SlotStoreBounds::for_machine(brain_core::bounds::active()),
        ));
        let indexes = lexical_indexes(generation_lexical.dirs());
        let (statements, documents) = StatementTextDispatcher::default_channel();
        let (shutdown, stopping) = flume::bounded(1);
        let (control, controls) = flume::bounded(1);
        let indexer = spawn_statement_text_indexer_local(
            indexes,
            documents,
            CommitPolicy::new(256, Duration::from_secs(60)),
            stopping,
            controls,
            statements.ready().clone(),
        );
        let (memory, memory_ops) = MemoryTextDispatcher::default_channel();
        let lexical = LexicalUpdates::new(Some(Arc::new(memory)), Some(Arc::new(statements)));
        let (wal, drain) = channel_wal_sink();
        let owner = SpaceOperations::new(
            fixture.stores.clone(),
            Some(Arc::clone(&fixture.keys)),
            wal,
            RedbCommittedWatermark::new(),
        )
        .unwrap()
        .with_lexical_updates(lexical);
        Self {
            owner: Arc::new(owner),
            drain,
            memory_ops,
            live: RefCell::new(BTreeMap::new()),
            lsn: RefCell::new(1),
            wal: None,
            shutdown,
            _control: control,
            indexer,
        }
    }

    fn next_lsn(&self) -> u64 {
        let mut lsn = self.lsn.borrow_mut();
        *lsn += 1;
        *lsn
    }

    fn key(fixture: &Fixture) -> SlotKey {
        SlotKey::new(fixture.namespace, fixture.first.space()).unwrap()
    }

    /// Apply every memory batch the owner has published to the recorded
    /// index. A write publishes its batch before it answers.
    fn take_published(&self) {
        let mut live = self.live.borrow_mut();
        while let Ok(op) = self.memory_ops.try_recv() {
            let MemoryTextOp::ApplyBatch(batch) = op else {
                panic!("the owner publishes memory documents only as batches: {op:?}");
            };
            for (id, document) in batch.changed() {
                match document {
                    Some(document) => live.insert(id, document.clone()),
                    None => live.remove(&id),
                };
            }
        }
    }

    async fn encode(&self, fixture: &Fixture, slot: u64) {
        if self.wal.is_some() {
            let caller = self.caller(fixture);
            let request = RequestId::from([slot as u8; 16]);
            let intent = fixture.intent(fixture.first, &caller, slot, request, 11);
            self.written(self.owner.clone().persist_encode(caller, intent))
                .await;
        } else {
            encode(fixture, &self.owner, &self.drain, slot, self.next_lsn()).await;
            self.take_published();
        }
    }

    /// Run `write`, committing the record it appends at the next LSN. A
    /// write refused before it appends fails the test with its refusal.
    async fn written<T: std::fmt::Debug + 'static>(
        &self,
        write: impl std::future::Future<Output = Result<T, OpError>> + 'static,
    ) -> T {
        enum Next<T> {
            Appended(WalAppendMessage),
            Answered(Result<T, OpError>),
        }
        let mut task = glommio::spawn_local(write.in_current_span());
        let next = futures_lite::future::or(
            async { Next::Appended(self.drain.recv_async().await.unwrap()) },
            async { Next::Answered((&mut task).await) },
        )
        .await;
        let message = match next {
            Next::Appended(message) => message,
            Next::Answered(answer) => panic!("the write answered before it appended: {answer:?}"),
        };
        let lsn = Lsn(self.next_lsn());
        if let Some(wal) = &self.wal {
            assert_eq!(
                wal.append_many(message.records.clone()).await.unwrap(),
                [lsn]
            );
        }
        deliver(message, &self.owner, lsn);
        let answer = task.await.unwrap();
        if self.wal.is_some() {
            // The recovery fixture only samples the records store.
            self.memory_ops.drain().for_each(drop);
        } else {
            self.take_published();
        }
        answer
    }

    /// The caller of the next write, under an operation key of its own; a
    /// retraction moves a fact's currency, which the caller's key must allow.
    fn caller(&self, fixture: &Fixture) -> RequestCaller {
        RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE
                | brain_metadata::api_keys::bits::RECALL
                | brain_metadata::api_keys::bits::RESOLVE
                | brain_metadata::api_keys::bits::FORGET,
        )
        .delegated(Some(SubjectId::from_bytes([9; 16])))
        .with_operation_key(u128::from(*self.lsn.borrow() + 1).to_be_bytes())
    }

    /// Create the entity `name` of the type whose name ends in `kind`.
    async fn entity(&self, fixture: &Fixture, kind: &str, name: &str) -> [u8; 16] {
        let caller = self.caller(fixture);
        let read = brain_ops::NativeSpaceRead::prepare(
            &caller,
            RequestBody::EntityTypeList(brain_protocol::EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: None,
            }),
        )
        .unwrap();
        let ResponseBody::EntityTypeList(types) = self
            .owner
            .clone()
            .read_space(caller.clone(), read)
            .await
            .unwrap()
        else {
            panic!("ENTITY_TYPE_LIST answers a type list");
        };
        let entity_type_id = types
            .items
            .iter()
            .find(|item| item.type_qname.ends_with(kind))
            .expect("the schema declares the entity type")
            .entity_type_id;
        let body = RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
            entity_type_id,
            canonical_name: name.into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: None,
        });
        let ResponseBody::EntityCreate(created) = self
            .written(self.owner.clone().write_graph(caller, body))
            .await
        else {
            panic!("ENTITY_CREATE answers the entity it created");
        };
        created.entity_id
    }

    /// Assert `subject` `predicate`s `object`, on `evidence`.
    async fn claim(
        &self,
        fixture: &Fixture,
        subject: [u8; 16],
        predicate: &str,
        object: &str,
        evidence: &[MemoryId],
    ) -> [u8; 16] {
        let body = RequestBody::StatementCreate(assertion(subject, predicate, object, evidence));
        self.written(self.owner.clone().write_claim(self.caller(fixture), body))
            .await
            .statement_id
    }

    /// Supersede `old` with `subject` `predicate`ing `object`, on `evidence`.
    async fn supersede(
        &self,
        fixture: &Fixture,
        old: [u8; 16],
        subject: [u8; 16],
        predicate: &str,
        object: &str,
        evidence: &[MemoryId],
    ) -> [u8; 16] {
        let body = RequestBody::StatementSupersede(brain_protocol::StatementSupersedeRequest {
            old_statement_id: old,
            new_statement: assertion(subject, predicate, object, evidence),
            act_as: None,
        });
        let answer = self
            .written(self.owner.clone().edit(self.caller(fixture), body))
            .await;
        let ResponseBody::StatementSupersede(superseded) = answer else {
            panic!("STATEMENT_SUPERSEDE answers the new fact: {answer:?}");
        };
        superseded.new_statement_id
    }

    /// Retract the fact `id`.
    async fn retract(&self, fixture: &Fixture, id: [u8; 16]) {
        let body = RequestBody::StatementRetract(brain_protocol::StatementRetractRequest {
            statement_id: id,
            reason: brain_core::TombstoneReason::UserRequest.as_u8(),
            reason_message: "withdrawn".into(),
            act_as: None,
        });
        let answer = self
            .written(self.owner.clone().edit(self.caller(fixture), body))
            .await;
        assert!(
            matches!(answer, ResponseBody::StatementRetract(_)),
            "{answer:?}"
        );
    }

    /// Relate `from` to `to`, on `evidence`, by a graph write.
    async fn relate(&self, fixture: &Fixture, from: [u8; 16], to: [u8; 16], evidence: &[MemoryId]) {
        let body = RequestBody::RelationCreate(brain_protocol::RelationCreateRequest {
            relation_type: "brain:related_to".into(),
            definition: None,
            from_entity: from,
            to_entity: to,
            properties_blob: Vec::new(),
            evidence: inline(evidence),
            extractor_id: 0,
            confidence: 0.9,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            session_id: 0,
            act_as: None,
        });
        let answer = self
            .written(self.owner.clone().write_graph(self.caller(fixture), body))
            .await;
        assert!(
            matches!(answer, ResponseBody::RelationCreate(_)),
            "{answer:?}"
        );
    }

    /// Every active memory's document, projected from one records snapshot as
    /// a rebuild projects it.
    async fn rebuilt(&self, fixture: &Fixture) -> BTreeMap<MemoryId, MemoryDocument> {
        use redb::ReadableTable;
        let published = self
            .owner
            .published(Self::key(fixture), JobClass::Foreground, None)
            .await
            .unwrap();
        let read = published.read().unwrap();
        read.records()
            .with_scoped_snapshot(unavailable, |txn, scope| {
                let keys = read.keys();
                let texts = brain_metadata::TextReader::open(txn, Some(keys), scope)
                    .map_err(unavailable)?;
                let memories = txn
                    .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                    .map_err(unavailable)?;
                let mut documents = BTreeMap::new();
                for row in memories.iter().map_err(unavailable)? {
                    let row = row.map_err(unavailable)?.1.value();
                    if !row.is_active() || !scope.owns(row.namespace_id, row.space_id_bytes) {
                        continue;
                    }
                    let document = MemoryDocument::from_records(
                        read.records().identity(),
                        txn,
                        &texts,
                        Some(keys),
                        Some(keys),
                        &row,
                    )
                    .map_err(unavailable)?
                    .expect("an active memory has a document");
                    documents.insert(document.id(), document);
                }
                Ok(documents)
            })
            .unwrap()
    }

    /// The live documents equal the rebuild's, and each relation word is held
    /// by exactly the memories `expected` names for it.
    async fn assert_matches_rebuild(
        &self,
        fixture: &Fixture,
        expected: &BTreeMap<String, Vec<MemoryId>>,
        after: &str,
    ) {
        let rebuilt = self.rebuilt(fixture).await;
        let live = self.live.borrow();
        assert_eq!(
            *live, rebuilt,
            "after {after}, the live memory documents equal a rebuild's"
        );
        for (word, holders) in expected {
            assert_eq!(
                &holders_of(&live, word),
                holders,
                "after {after}, exactly these memories hold {word:?}"
            );
        }
    }

    async fn stop(self) {
        self.owner.close().await;
        self.shutdown.send(()).unwrap();
        self.indexer.await;
    }
}

fn inline(memories: &[MemoryId]) -> brain_protocol::EvidenceRefWire {
    brain_protocol::EvidenceRefWire::Inline(
        memories.iter().map(|memory| memory.to_be_bytes()).collect(),
    )
}

fn assertion(
    subject: [u8; 16],
    predicate: &str,
    object: &str,
    evidence: &[MemoryId],
) -> brain_protocol::StatementCreateRequest {
    use brain_protocol::{StatementKindWire, StatementObjectWire, StatementValueWire};
    brain_protocol::StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: format!("{NAMESPACE}:{predicate}"),
        object: StatementObjectWire::Value(StatementValueWire::Text(object.into())),
        confidence: 0.9,
        evidence: inline(evidence),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: None,
    }
}

/// The memories whose document holds `word` among its derived texts.
fn holders_of(documents: &BTreeMap<MemoryId, MemoryDocument>, word: &str) -> Vec<MemoryId> {
    documents
        .values()
        .filter(|document| document.derived().iter().any(|text| text == word))
        .map(MemoryDocument::id)
        .collect()
}

/// The fixture memories a bit mask selects, slot `n` at bit `n - 1`.
fn memories_of(fixture: &Fixture, mask: u8) -> Vec<MemoryId> {
    (1..=MEMORIES)
        .filter(|slot| mask & (1 << (slot - 1)) != 0)
        .map(|slot| fixture.memory(slot))
        .collect()
}

/// A fixture space with the schema above and an owner that encoded the
/// fixture memories.
async fn encoded(fixture: &Fixture) -> DocumentOwner {
    let owner = DocumentOwner::start(fixture);
    for slot in 1..=MEMORIES {
        owner.encode(fixture, slot).await;
    }
    owner
}

#[test]
fn a_claimed_fact_puts_its_relation_word_in_each_cited_memory_document_and_counts_each_holder() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let subject = owner.entity(&fixture, ":Person", "Subject One").await;
        let cited = [fixture.memory(1), fixture.memory(3)];
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("govern".to_owned(), Vec::new())]),
                "encoding",
            )
            .await;

        owner
            .claim(&fixture, subject, "govern", "first object", &cited)
            .await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("govern".to_owned(), cited.to_vec())]),
                "a STATEMENT_CREATE citing memories 1 and 3",
            )
            .await;
        owner.stop().await;
    });
}

#[test]
fn a_superseding_fact_puts_its_relation_word_in_the_memory_documents_it_newly_cites() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let subject = owner.entity(&fixture, ":Person", "Subject One").await;
        let old = owner
            .claim(
                &fixture,
                subject,
                "observe",
                "first object",
                &[fixture.memory(1)],
            )
            .await;

        owner
            .supersede(
                &fixture,
                old,
                subject,
                "observe",
                "second object",
                &[fixture.memory(2), fixture.memory(4)],
            )
            .await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("observe".to_owned(), memories_of(&fixture, 0b1010))]),
                "a supersede citing memories 2 and 4",
            )
            .await;
        owner.stop().await;
    });
}

/// A relation is no fact a memory evidences: its cited memory's document
/// gains no relation word, live or rebuilt.
#[test]
fn a_graph_written_relation_leaves_the_cited_memory_document_equal_to_a_rebuild() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let person = owner.entity(&fixture, ":Person", "Subject One").await;
        let concept = owner.entity(&fixture, ":Concept", "Thing One").await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("related to".to_owned(), Vec::new())]),
                "creating the entities",
            )
            .await;

        owner
            .relate(&fixture, person, concept, &[fixture.memory(2)])
            .await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("related to".to_owned(), Vec::new())]),
                "a RELATION_CREATE citing memory 2",
            )
            .await;
        owner.stop().await;
    });
}

#[test]
fn a_retracted_fact_takes_its_relation_word_out_of_the_memory_documents_no_other_fact_gives_it() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let first = owner.entity(&fixture, ":Person", "Subject One").await;
        let second = owner.entity(&fixture, ":Person", "Subject Two").await;
        let retracted = owner
            .claim(
                &fixture,
                first,
                "affect",
                "first object",
                &memories_of(&fixture, 0b0011),
            )
            .await;
        owner
            .claim(
                &fixture,
                second,
                "affect",
                "second object",
                &[fixture.memory(2)],
            )
            .await;

        owner.retract(&fixture, retracted).await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("affect".to_owned(), vec![fixture.memory(2)])]),
                "retracting the fact memories 1 and 2 evidenced",
            )
            .await;
        owner.stop().await;
    });
}

/// One write of a generated sequence. A target picks among the facts that
/// are current when the step runs; with none current the step writes nothing.
#[derive(Clone, Debug)]
enum Step {
    Assert { predicate: usize, evidence: u8 },
    Supersede { target: Index, evidence: u8 },
    Retract { target: Index },
}

fn step() -> impl Strategy<Value = Step> {
    let evidence = 1_u8..(1 << MEMORIES);
    prop_oneof![
        (0..PREDICATES.len(), evidence.clone()).prop_map(|(predicate, evidence)| Step::Assert {
            predicate,
            evidence
        }),
        (any::<Index>(), evidence)
            .prop_map(|(target, evidence)| Step::Supersede { target, evidence }),
        any::<Index>().prop_map(|target| Step::Retract { target }),
    ]
}

/// A fact the sequence wrote, as the model tracks it.
struct Fact {
    id: [u8; 16],
    subject: [u8; 16],
    predicate: usize,
    evidence: u8,
    state: FactState,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FactState {
    Current,
    Superseded,
    Retracted,
}

/// Each relation word and the memories evidencing a current fact that supplies it.
fn expected_holders(fixture: &Fixture, facts: &[Fact]) -> BTreeMap<String, Vec<MemoryId>> {
    PREDICATES
        .iter()
        .enumerate()
        .map(|(predicate, word)| {
            let mask = facts
                .iter()
                .filter(|fact| fact.predicate == predicate && fact.state == FactState::Current)
                .fold(0, |mask, fact| mask | fact.evidence);
            ((*word).to_owned(), memories_of(fixture, mask))
        })
        .collect()
}

proptest! {
    // Each case opens a resident space and writes its whole sequence; the
    // case count bounds the test's run time and is no property of the data.
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn live_memory_documents_equal_a_rebuild_after_any_sequence_of_claims_supersedes_and_retractions(
        steps in proptest::collection::vec(step(), 1..=8),
    ) {
        let fixture = Fixture::with_space_schema(&schema());
        run_on_shard(move || async move {
            let owner = encoded(&fixture).await;
            let mut facts: Vec<Fact> = Vec::new();
            for (index, step) in steps.iter().enumerate() {
                let current: Vec<usize> = (0..facts.len())
                    .filter(|&fact| facts[fact].state == FactState::Current)
                    .collect();
                match *step {
                    Step::Assert { predicate, evidence } => {
                        let subject = owner
                            .entity(&fixture, ":Person", &format!("Subject {index}"))
                            .await;
                        let id = owner
                            .claim(
                                &fixture,
                                subject,
                                PREDICATES[predicate],
                                &format!("object {index}"),
                                &memories_of(&fixture, evidence),
                            )
                            .await;
                        facts.push(Fact { id, subject, predicate, evidence, state: FactState::Current });
                    }
                    Step::Supersede { ref target, evidence } if !current.is_empty() => {
                        let old = current[target.index(current.len())];
                        let (subject, predicate) = (facts[old].subject, facts[old].predicate);
                        let id = owner
                            .supersede(
                                &fixture,
                                facts[old].id,
                                subject,
                                PREDICATES[predicate],
                                &format!("object {index}"),
                                &memories_of(&fixture, evidence),
                            )
                            .await;
                        facts[old].state = FactState::Superseded;
                        facts.push(Fact { id, subject, predicate, evidence, state: FactState::Current });
                    }
                    Step::Retract { ref target } if !current.is_empty() => {
                        let fact = current[target.index(current.len())];
                        owner.retract(&fixture, facts[fact].id).await;
                        facts[fact].state = FactState::Retracted;
                    }
                    Step::Supersede { .. } | Step::Retract { .. } => continue,
                }
                owner
                    .assert_matches_rebuild(
                        &fixture,
                        &expected_holders(&fixture, &facts),
                        &format!("step {index} of {steps:?}"),
                    )
                    .await;
            }
            owner.stop().await;
        });
    }
}

mod edges;

mod live_fact_withdrawal;

mod generation_terms;
