//! STATEMENT_CREATE latency with the memory lexical
//! index enabled, for a fact-heavy ingest and for many claims on one memory.
//! Run with --nocapture --test-threads=1 to measure projection work in isolation.

use std::cell::Cell;
use std::time::Instant;

use tracing::Instrument;

use brain_metadata::SourceDerivedTexts;
use brain_ops::index::text_indexer::{
    lexical_indexes, spawn_statement_text_indexer_local, CommitPolicy, LexicalUpdates,
    MemoryTextDispatcher, MemoryTextOp, StatementTextDispatcher,
};
use brain_protocol::{RequestBody, ResponseBody};

use super::derivation::encode;
use super::*;

fn schema() -> String {
    format!(
        "namespace {NAMESPACE}\n\
         define entity_type Person {{}}\n\
         define predicate govern {{\n    kind: Fact\n    subject: Entity<Person>\n    object: Value<text>\n}}\n"
    )
}

struct Probe {
    owner: Arc<SpaceOperations>,
    drain: flume::Receiver<WalAppendMessage>,
    ops: flume::Receiver<MemoryTextOp>,
    lsn: Cell<u64>,
    batches: Cell<u64>,
    shutdown: flume::Sender<()>,
    _control: flume::Sender<brain_ops::index::text_indexer::IndexerControl>,
    indexer: glommio::Task<()>,
}

impl Probe {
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
        let (memory, ops) = MemoryTextDispatcher::default_channel();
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
            ops,
            lsn: Cell::new(1),
            batches: Cell::new(0),
            shutdown,
            _control: control,
            indexer,
        }
    }

    fn next(&self) -> u64 {
        self.lsn.set(self.lsn.get() + 1);
        self.lsn.get()
    }

    fn drop_published(&self) {
        while self.ops.try_recv().is_ok() {
            self.batches.set(self.batches.get() + 1);
        }
    }

    async fn written<T: 'static>(
        &self,
        write: impl std::future::Future<Output = Result<T, OpError>> + 'static,
    ) -> T {
        let task = glommio::spawn_local(write.in_current_span());
        deliver(
            self.drain.recv_async().await.unwrap(),
            &self.owner,
            Lsn(self.next()),
        );
        let answer = task.await.unwrap();
        self.drop_published();
        answer
    }

    fn caller(&self, fixture: &Fixture) -> RequestCaller {
        fixture
            .caller(fixture.first, Some(SubjectId::from_bytes([9; 16])))
            .with_operation_key(u128::from(self.lsn.get() + 1).to_be_bytes())
    }

    async fn person_type(&self, fixture: &Fixture) -> u32 {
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
        let ResponseBody::EntityTypeList(types) =
            self.owner.clone().read_space(caller, read).await.unwrap()
        else {
            panic!()
        };
        types
            .items
            .iter()
            .find(|item| item.type_qname.ends_with(":Person"))
            .unwrap()
            .entity_type_id
    }

    async fn entity(&self, fixture: &Fixture, entity_type_id: u32, name: &str) -> [u8; 16] {
        let body = RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
            entity_type_id,
            canonical_name: name.into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: None,
        });
        let ResponseBody::EntityCreate(created) = self
            .written(self.owner.clone().write_graph(self.caller(fixture), body))
            .await
        else {
            panic!()
        };
        created.entity_id
    }

    /// Answers the claim's latency, from submission to answer.
    async fn claim(
        &self,
        fixture: &Fixture,
        subject: [u8; 16],
        object: &str,
        memory: MemoryId,
    ) -> Duration {
        use brain_protocol::{StatementKindWire, StatementObjectWire, StatementValueWire};
        let body = RequestBody::StatementCreate(brain_protocol::StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject,
            predicate: format!("{NAMESPACE}:govern"),
            object: StatementObjectWire::Value(StatementValueWire::Text(object.into())),
            confidence: 0.9,
            evidence: brain_protocol::EvidenceRefWire::Inline(vec![memory.to_be_bytes()]),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            act_as: None,
        });
        let started = Instant::now();
        self.written(self.owner.clone().write_claim(self.caller(fixture), body))
            .await;
        started.elapsed()
    }

    /// Submit one claim per subject at once, each citing `memory`, and
    /// deliver every append the lane makes; answers each claim's latency.
    async fn claim_wave(
        &self,
        fixture: &Fixture,
        subjects: &[[u8; 16]],
        memory: MemoryId,
    ) -> Vec<Duration> {
        use brain_protocol::{StatementKindWire, StatementObjectWire, StatementValueWire};
        let started = Instant::now();
        let mut tasks = Vec::new();
        for (index, subject) in subjects.iter().enumerate() {
            let body = RequestBody::StatementCreate(brain_protocol::StatementCreateRequest {
                kind: StatementKindWire::Fact,
                subject: *subject,
                predicate: format!("{NAMESPACE}:govern"),
                object: StatementObjectWire::Value(StatementValueWire::Text(format!(
                    "wave {index}"
                ))),
                confidence: 0.9,
                evidence: brain_protocol::EvidenceRefWire::Inline(vec![memory.to_be_bytes()]),
                extractor_id: 0,
                valid_from_unix_nanos: 0,
                valid_to_unix_nanos: 0,
                event_at_unix_nanos: 0,
                schema_version: 0,
                session_id: 0,
                act_as: None,
            });
            let caller = fixture
                .caller(fixture.first, Some(SubjectId::from_bytes([9; 16])))
                .with_operation_key(
                    u128::from(0xF1_0000_u64 + self.lsn.get() * 4096 + index as u64).to_be_bytes(),
                );
            let owner = self.owner.clone();
            tasks.push(glommio::spawn_local(async move {
                owner.write_claim(caller, body).await.unwrap();
                started.elapsed()
            }));
        }
        let mut delivered = 0;
        let mut appends = 0;
        while delivered < subjects.len() {
            let message = self.drain.recv_async().await.unwrap();
            let lsns: Vec<Lsn> = message.records.iter().map(|_| Lsn(self.next())).collect();
            delivered += lsns.len();
            appends += 1;
            super::super::super::WalReplyDisposition::for_records(&message.records).complete(
                &self.owner.watermark,
                message.reply,
                Ok(lsns
                    .into_iter()
                    .map(brain_storage::wal::DurableLsn::fixture)
                    .collect()),
            );
        }
        let mut samples = Vec::new();
        for task in tasks {
            samples.push(task.await);
        }
        self.drop_published();
        println!(
            "F1 wave of {} claims in {} appends",
            subjects.len(),
            appends
        );
        samples
    }

    async fn stop(self) {
        self.owner.close().await;
        self.shutdown.send(()).unwrap();
        self.indexer.await;
    }
}

fn run<F: std::future::Future<Output = ()> + 'static>(make: impl FnOnce() -> F + Send + 'static) {
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move { make().await })
        .unwrap()
        .join()
        .unwrap();
}

fn summary(label: &str, mut samples: Vec<Duration>) {
    samples.sort_unstable();
    let at = |q: f64| samples[((samples.len() as f64 - 1.0) * q).round() as usize];
    let total: Duration = samples.iter().sum();
    println!(
        "F1 {label}: n={} p50_us={} p90_us={} p99_us={} max_us={} total_ms={}",
        samples.len(),
        at(0.5).as_micros(),
        at(0.9).as_micros(),
        at(0.99).as_micros(),
        samples.last().unwrap().as_micros(),
        total.as_millis()
    );
}

fn env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Many claims, one at a time, all citing one memory.
#[test]
fn sequential_claim_latency_on_one_memory() {
    let claims = env("F1_HUB", 1000);
    let fixture = Fixture::with_space_schema(&schema());
    run(move || async move {
        let probe = Probe::start(&fixture);
        encode(&fixture, &probe.owner, &probe.drain, 1, probe.next()).await;
        let person = probe.person_type(&fixture).await;
        let mut subjects = Vec::new();
        for index in 0..claims {
            subjects.push(
                probe
                    .entity(&fixture, person, &format!("Subject {index}"))
                    .await,
            );
        }
        let mut samples = Vec::new();
        let mut first_visits = 0;
        let mut last_visits = 0;
        for (index, subject) in subjects.into_iter().enumerate() {
            let before = SourceDerivedTexts::diagnostic_fact_rows_visited();
            samples.push(
                probe
                    .claim(
                        &fixture,
                        subject,
                        &format!("object {index}"),
                        fixture.memory(1),
                    )
                    .await,
            );
            last_visits = SourceDerivedTexts::diagnostic_fact_rows_visited() - before;
            if index == 0 {
                first_visits = last_visits;
            }
        }
        let n = samples.len();
        let window = (n / 10).max(1);
        summary(&format!("hub claims={claims} all"), samples.clone());
        summary(
            &format!("hub claims={claims} first10pct"),
            samples[..window].to_vec(),
        );
        summary(
            &format!("hub claims={claims} last10pct"),
            samples[n - window..].to_vec(),
        );
        println!("F1 hub fact rows visited first_claim={first_visits} last_claim={last_visits}");
        println!("F1 hub memory batches published={}", probe.batches.get());
        probe.stop().await;
    });
}

/// A fact-heavy ingest: many memories, several claims citing each.
#[test]
fn sequential_claim_latency_across_memories() {
    let memories = env("F1_MEMORIES", 200);
    let per = env("F1_PER", 5);
    let fixture = Fixture::with_space_schema(&schema());
    run(move || async move {
        let probe = Probe::start(&fixture);
        for slot in 1..=memories {
            encode(&fixture, &probe.owner, &probe.drain, slot, probe.next()).await;
            probe.drop_published();
        }
        let person = probe.person_type(&fixture).await;
        let mut subjects = Vec::new();
        for index in 0..memories * per {
            subjects.push(
                probe
                    .entity(&fixture, person, &format!("Subject {index}"))
                    .await,
            );
        }
        let mut samples = Vec::new();
        for (index, subject) in subjects.into_iter().enumerate() {
            let slot = (index as u64 % memories) + 1;
            samples.push(
                probe
                    .claim(
                        &fixture,
                        subject,
                        &format!("object {index}"),
                        fixture.memory(slot),
                    )
                    .await,
            );
        }
        summary(&format!("ingest memories={memories} per={per}"), samples);
        println!("F1 ingest memory batches published={}", probe.batches.get());
        probe.stop().await;
    });
}

/// Many claims on one memory, submitted in concurrent waves.
#[test]
fn concurrent_claim_latency_on_one_memory() {
    let claims = env("F1_HUB", 1000);
    let wave = env("F1_WAVE", 50) as usize;
    let fixture = Fixture::with_space_schema(&schema());
    run(move || async move {
        let probe = Probe::start(&fixture);
        encode(&fixture, &probe.owner, &probe.drain, 1, probe.next()).await;
        let person = probe.person_type(&fixture).await;
        let mut subjects = Vec::new();
        for index in 0..claims {
            subjects.push(
                probe
                    .entity(&fixture, person, &format!("Subject {index}"))
                    .await,
            );
        }
        let started = Instant::now();
        let mut samples = Vec::new();
        for chunk in subjects.chunks(wave) {
            samples.extend(probe.claim_wave(&fixture, chunk, fixture.memory(1)).await);
        }
        let total = started.elapsed();
        summary(&format!("hub waves claims={claims} wave={wave}"), samples);
        println!(
            "F1 hub waves wall_ms={} batches={}",
            total.as_millis(),
            probe.batches.get()
        );
        probe.stop().await;
    });
}
