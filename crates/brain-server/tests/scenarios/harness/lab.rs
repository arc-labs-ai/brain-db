//! One scenario's Brain: a real-keystore shard with statement vectors, the
//! scenario's composer and name detector, a keyword embedder, and one created
//! space watched by a SUBSCRIBE stream from before its first write.
//!
//! A write returns once the stage stream ends it: `Settled`, or `Halted`
//! with the stage that failed. Nothing waits on a timer.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use brain_core::nodes::{
    AgentKind, AudienceMember, CreatedAt, SourceContext, SourceContextParts, SourceIdentity,
    SourceKind, UtteranceParts,
};
use brain_core::time::{TimePoint, TimePrecision};
use brain_protocol::ops::subscribe::{LifecycleEvent, LifecycleState};
use brain_protocol::{
    EncodeRequest, ErrorCodeWire, LifecycleFailureCause, LifecycleStage, RequestBody, ResponseBody,
    SessionCreateRequest, SpaceStatusRequest, SpaceStatusResponse, WaitMode,
};
use brain_server::config;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use super::composer::{Composer, Reply};
use super::embedder::MeaningEmbedder;
use super::facts::{Composition, Kind};
use crate::support_derived::{Client, Space, Subscription};
use crate::support_harness::{self, ProviderKey, Server};

pub const NAMESPACE: &str = "scenario_lab";
/// The space every scenario writes into.
pub const SPACE: Space = Space::new(NAMESPACE, "scenario");
/// A second space of the same namespace, for isolation scenarios.
pub const OTHER: Space = Space::new(NAMESPACE, "neighbour");
/// A space of the scenario space's name in another namespace, for isolation
/// scenarios.
pub const ELSEWHERE: Space = Space::new("scenario_lab_elsewhere", "scenario");
pub const SUBJECT: &str = "scenario-owner";
/// The longest a write, or a batch of writes issued together, may take from
/// its acknowledgement to its end on the stage stream, retries of a refused
/// compose call included. It stays well inside the server's idle window
/// (300 s, then 30 s for a pong this client never sends), so a write that
/// never ends is reported as such before the server closes the idle
/// connection.
pub const WRITE_DEADLINE: Duration = Duration::from_secs(90);

/// Scenarios of one test binary booting a shard at once.
const CONCURRENT_LABS: u32 = 3;
static LABS: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(CONCURRENT_LABS as usize)));

/// One memory as a source states it.
#[derive(Clone, Debug)]
pub struct Memory {
    pub text: String,
    /// The day the source said it, `YYYY-MM-DD`; `None` dates it by ingestion.
    pub said_on: Option<&'static str>,
    pub session: u64,
    /// The conversation turn's speaker and the one person it addresses.
    pub turn: Option<(&'static str, &'static str)>,
    /// The one who wrote a document or note no audience is declared for,
    /// and what the source is.
    pub author: Option<(&'static str, SourceKind)>,
    /// The BCP-47 language the source declares.
    pub lang: &'static str,
}

impl Memory {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            said_on: None,
            session: 0,
            turn: None,
            author: None,
            lang: "en",
        }
    }

    /// A `kind` of source `author` wrote, addressed to no declared audience
    /// (a clinician's note, a lease).
    pub fn authored_by(mut self, author: &'static str, kind: SourceKind) -> Self {
        self.author = Some((author, kind));
        self
    }

    /// The language the source declares, as a BCP-47 tag.
    pub fn lang(mut self, lang: &'static str) -> Self {
        self.lang = lang;
        self
    }

    /// A chat turn `speaker`, a person, says to `listener`, the two taking
    /// part in the conversation.
    pub fn turn(mut self, speaker: &'static str, listener: &'static str) -> Self {
        self.turn = Some((speaker, listener));
        self
    }

    pub fn said_on(mut self, day: &'static str) -> Self {
        self.said_on = Some(day);
        self
    }

    pub fn session(mut self, session: u64) -> Self {
        self.session = session;
        self
    }
}

/// How a scenario's shard is built.
#[derive(Clone, Debug)]
pub struct Setup {
    synonyms: Vec<(&'static str, usize)>,
    hints: bool,
    compose_attempts: u32,
    measured: bool,
    generated_links: bool,
    alone: bool,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            synonyms: Vec::new(),
            hints: true,
            compose_attempts: 3,
            measured: false,
            generated_links: true,
            alone: false,
        }
    }
}

impl Setup {
    /// Word prefixes the embedder reads as one meaning, by shared axis.
    pub fn synonyms(mut self, synonyms: &[(&'static str, usize)]) -> Self {
        self.synonyms = synonyms.to_vec();
        self
    }

    /// The embedder gives the texts of `harness::measured::MEASURED` the
    /// vectors a real model gave them.
    pub fn measured(mut self) -> Self {
        self.measured = true;
        self
    }

    /// No other scenario of this test binary runs while this one does, so a
    /// process-wide counter moves only by this scenario's writes.
    pub fn alone(mut self) -> Self {
        self.alone = true;
        self
    }

    /// The detector finds no names: entities come only from the composer.
    pub fn without_hints(mut self) -> Self {
        self.hints = false;
        self
    }

    /// Times the extractor applies one memory before it fails the stage.
    pub fn compose_attempts(mut self, attempts: u32) -> Self {
        self.compose_attempts = attempts;
        self
    }

    pub fn without_generated_links(mut self) -> Self {
        self.generated_links = false;
        self
    }
}

type Hints = Arc<Mutex<HashMap<String, Vec<(String, Kind)>>>>;

/// Detects, in each memory, the names its composition lists, as the
/// referent detector of a live deployment hints them.
struct NameHints(Hints);

impl brain_extractors::ClassifierModel for NameHints {
    fn predict(
        &self,
        text: &str,
        labels: &[&str],
    ) -> Result<Vec<brain_extractors::ClassifiedSpan>, brain_extractors::ExtractorError> {
        let hints = self.0.lock().expect("hints");
        Ok(hints
            .get(text)
            .into_iter()
            .flatten()
            .filter(|(_, kind)| labels.contains(&kind.prompt()))
            .flat_map(|(name, kind)| {
                text.match_indices(name.as_str()).map(move |(start, _)| {
                    brain_extractors::ClassifiedSpan {
                        label: kind.prompt().into(),
                        text: name.clone(),
                        char_start: start,
                        char_end: start + name.len(),
                        confidence: 0.95,
                    }
                })
            })
            .collect())
    }

    fn version(&self) -> &str {
        "scenario-name-hints"
    }
}

/// How the stage stream ended one write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteEnd {
    Settled,
    Halted {
        stage: LifecycleStage,
        cause: LifecycleFailureCause,
    },
    /// A deduplicated write binds an existing memory and starts no stages.
    Deduplicated,
}

/// One acknowledged write and what the stage stream reported for it.
#[derive(Clone, Debug)]
pub struct Written {
    pub memory: u128,
    pub lsn: u64,
    pub ingested_at: u64,
    pub end: WriteEnd,
    pub events: Vec<LifecycleEvent>,
}

impl Written {
    /// Panics unless the write settled.
    pub fn settled(self) -> Self {
        assert_eq!(
            self.end,
            WriteEnd::Settled,
            "write {} did not settle: {:?}",
            self.memory,
            self.events
        );
        self
    }

    /// The stages the stream reported completed for this write, in order.
    pub fn completed_stages(&self) -> Vec<LifecycleStage> {
        self.events
            .iter()
            .filter_map(|event| match event.state {
                LifecycleState::Completed { obligation, .. } => Some(obligation.stage),
                _ => None,
            })
            .collect()
    }

    /// The items the stream reported `stage` completed for this write.
    pub fn completed_count(&self, stage: LifecycleStage) -> u64 {
        self.events
            .iter()
            .filter_map(|event| match event.state {
                LifecycleState::Completed {
                    obligation, count, ..
                } if obligation.stage == stage => Some(count),
                _ => None,
            })
            .sum()
    }

    /// The stages the stream reported failed for this write.
    pub fn failed_stages(&self) -> Vec<LifecycleStage> {
        self.events
            .iter()
            .filter_map(|event| match event.state {
                LifecycleState::Failed { stage, .. } => Some(stage),
                _ => None,
            })
            .collect()
    }

    /// The (entities, statements) the extraction verdict reported deriving.
    pub fn extracted(&self) -> Option<(u64, u64)> {
        self.events.iter().find_map(|event| match event.state {
            LifecycleState::Completed {
                obligation,
                extracted: Some(extracted),
                ..
            } if obligation.stage == LifecycleStage::Extraction => Some((
                u64::from(extracted.entities),
                u64::from(extracted.statements),
            )),
            _ => None,
        })
    }
}

/// One scenario's running Brain and its created space.
pub struct Lab {
    pub client: Client,
    pub embedder: Arc<MeaningEmbedder>,
    pub composer: Composer,
    server: Server,
    stream: Subscription,
    other_stream: Option<Subscription>,
    /// A connection scoped to [`ELSEWHERE`]'s namespace alone, once reached.
    elsewhere: Option<Client>,
    hints: Hints,
    sessions: Vec<u64>,
    data: tempfile::TempDir,
    turn: OwnedSemaphorePermit,
    setup: Setup,
}

impl Lab {
    pub async fn boot(setup: Setup) -> Self {
        let seats = if setup.alone { CONCURRENT_LABS } else { 1 };
        let turn = Arc::clone(&LABS)
            .acquire_many_owned(seats)
            .await
            .expect("the lab gate stays open");
        support_harness::install_multi_namespace_bounds();
        let data = tempfile::tempdir().expect("isolated real-keystore data");
        let composer = Composer::start().await;
        let embedder = Arc::new(MeaningEmbedder::new(&setup.synonyms, setup.measured));
        let hints: Hints = Arc::default();
        let server = start(data.path(), &setup, &composer, &embedder, &hints).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        client.create_space(SPACE, SUBJECT).await;
        let stream = Subscription::open(&server, SPACE).await;
        Self {
            client,
            embedder,
            composer,
            server,
            stream,
            other_stream: None,
            elsewhere: None,
            hints,
            sessions: vec![0],
            data,
            turn,
            setup,
        }
    }

    /// Declare the test vocabulary and return the type IDs admitted by this space.
    pub async fn declare_fixture_vocabulary(&self) -> crate::support_derived::FixtureTypes {
        crate::support_derived::declare_fixture_vocabulary(&self.server, SPACE, SUBJECT).await
    }

    pub async fn space_client(&self, space: Space, permissions: u32) -> Client {
        let token = self.server.mint(space.namespace, space.id(), permissions);
        Client::connect_with_token(&self.server, &token).await
    }

    pub async fn declare_schema(&self, document: &str) {
        crate::support_derived::declare_schema(&self.server, SPACE, SUBJECT, document).await;
    }

    pub async fn sdk_recall_client(&self) -> brain_db_sdk::BrainClient {
        let token = self.server.mint(
            SPACE.namespace,
            SPACE.id(),
            brain_metadata::api_keys::bits::RECALL,
        );
        brain_db_sdk::BrainClient::connect(
            self.server.data_plane_addr,
            brain_db_sdk::Auth::Token(token),
        )
        .await
        .expect("connect the pinned SDK to the native listener")
    }

    pub async fn sdk_wire_client(&self) -> brain_db_sdk::MuxConnection<tokio::net::TcpStream> {
        use brain_db_sdk::wire::types::{
            AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
        };
        let token = self.server.mint(
            SPACE.namespace,
            SPACE.id(),
            brain_metadata::api_keys::bits::RECALL,
        );
        let stream = tokio::net::TcpStream::connect(self.server.data_plane_addr)
            .await
            .unwrap();
        let (client, _) = brain_db_sdk::MuxConnection::handshake(
            stream,
            HelloPayload {
                client_id: "assertion graph fixture".into(),
                protocol_version: brain_protocol::connection::handshake::PROTOCOL_VERSION,
                capabilities: HelloCapabilities { streaming: true },
            },
            AuthPayload {
                method: AuthMethod::Token,
                credentials: AuthCredentials::Token(token),
            },
            Some(WRITE_DEADLINE),
        )
        .await
        .unwrap();
        client
    }

    /// Renew the primary connections after the previous batch has settled.
    pub async fn renew_primary_connections(&mut self) {
        self.client = Client::connect(&self.server, &[NAMESPACE]).await;
        self.stream = Subscription::open(&self.server, SPACE).await;
    }

    /// Creates the second space of the namespace and watches its stages.
    pub async fn create_other_space(&mut self) {
        self.client.create_space(OTHER, SUBJECT).await;
        self.other_stream = Some(Subscription::open(&self.server, OTHER).await);
    }

    /// Connects to [`ELSEWHERE`]'s namespace with a token for it alone, and
    /// creates [`ELSEWHERE`] when `create`.
    pub async fn reach_elsewhere(&mut self, create: bool) {
        let mut client = Client::connect(&self.server, &[ELSEWHERE.namespace]).await;
        if create {
            client.create_space(ELSEWHERE, SUBJECT).await;
        }
        self.elsewhere = Some(client);
    }

    /// Records `composition` for the memory and writes it into `space`
    /// ([`SPACE`] or a created [`OTHER`]) until it ends.
    pub async fn write_in(
        &mut self,
        space: Space,
        memory: &Memory,
        composition: &Composition,
    ) -> Written {
        self.record(memory, composition);
        self.composer.record(&memory.text, composition.reply());
        let acked = self.encode_in(space, memory, false).await;
        self.follow_in(space, acked).await
    }

    /// Records `document` as the composer's answer for the memory and
    /// `hints` as what the referent detector finds in it, and writes it into
    /// `space` ([`SPACE`] or a created [`OTHER`]) until it ends.
    pub async fn write_document_in(
        &mut self,
        space: Space,
        memory: &Memory,
        document: serde_json::Value,
        hints: Vec<(String, Kind)>,
    ) -> Written {
        self.hints
            .lock()
            .expect("hints")
            .insert(memory.text.clone(), hints);
        self.composer
            .record(&memory.text, Reply::Document(document));
        let acked = self.encode_in(space, memory, false).await;
        self.follow_in(space, acked).await
    }

    /// Records `composition` for the memory and writes it until it ends.
    pub async fn write(&mut self, memory: &Memory, composition: &Composition) -> Written {
        self.record(memory, composition);
        self.write_reply(memory, composition.reply()).await
    }

    /// Writes the memory with `reply` as its composer's answer and no hints.
    pub async fn write_reply(&mut self, memory: &Memory, reply: Reply) -> Written {
        self.composer.record(&memory.text, reply);
        let acked = self.encode(memory).await;
        self.follow(acked).await
    }

    /// Records each of `compositions` for the memory, answered to its compose
    /// calls in turn (the hints come from the first), and writes it until it
    /// ends.
    pub async fn write_composed_in_turn(
        &mut self,
        memory: &Memory,
        compositions: &[Reply],
        hints: &Composition,
    ) -> Written {
        self.record(memory, hints);
        self.composer
            .record_in_turn(&memory.text, compositions.to_vec());
        let acked = self.encode(memory).await;
        self.follow(acked).await
    }

    /// Writes every memory before waiting, then waits for each to end.
    pub async fn write_all(&mut self, steps: &[(Memory, Composition)]) -> Vec<Written> {
        let mut acked = Vec::with_capacity(steps.len());
        for (memory, composition) in steps {
            self.record(memory, composition);
            self.composer.record(&memory.text, composition.reply());
            acked.push(self.encode(memory).await);
        }
        self.follow_all(acked).await
    }

    /// Records each composition, then writes every memory at once over
    /// `connections` connections and waits for each write to end.
    pub async fn write_together(
        &mut self,
        steps: &[(Memory, Composition)],
        connections: usize,
    ) -> Vec<Written> {
        for (memory, composition) in steps {
            self.record(memory, composition);
        }
        let replies = steps
            .iter()
            .map(|(memory, composition)| (memory.clone(), composition.reply()))
            .collect();
        self.write_replies_together(replies, connections).await
    }

    /// Writes every memory, each with its composer's answer and no hints,
    /// at once over `connections` connections, the memories dealt to them in
    /// turn and each connection sending its own one after another; then
    /// waits for each write to end. Answers in the order of `steps`.
    pub async fn write_replies_together(
        &mut self,
        steps: Vec<(Memory, Reply)>,
        connections: usize,
    ) -> Vec<Written> {
        assert!(connections > 0, "at least one connection writes");
        let mut dealt: Vec<Vec<(usize, Memory)>> = vec![Vec::new(); connections];
        for (index, (memory, reply)) in steps.into_iter().enumerate() {
            assert!(
                self.sessions.contains(&memory.session),
                "writes issued together use an opened session"
            );
            self.composer.record(&memory.text, reply);
            dealt[index % connections].push((index, memory));
        }
        let mut writers = tokio::task::JoinSet::new();
        for memories in dealt.into_iter().filter(|memories| !memories.is_empty()) {
            let mut client = Client::connect(&self.server, &[NAMESPACE]).await;
            writers.spawn(async move {
                let mut acked = Vec::with_capacity(memories.len());
                for (index, memory) in memories {
                    acked.push((
                        index,
                        acknowledged(&mut client, SPACE, &memory, false).await,
                    ));
                }
                acked
            });
        }
        let mut acked = Vec::new();
        while let Some(answered) = writers.join_next().await {
            acked.extend(answered.expect("a writing connection ran to its end"));
        }
        acked.sort_by_key(|(index, _)| *index);
        self.follow_all(acked.into_iter().map(|(_, ack)| ack).collect())
            .await
    }

    /// Waits on the stage stream until every acknowledged write ends;
    /// answers in the order of `acked`.
    async fn follow_all(&mut self, acked: Vec<brain_protocol::EncodeResponse>) -> Vec<Written> {
        let mut written = Vec::with_capacity(acked.len());
        let mut pending: HashMap<u64, Vec<LifecycleEvent>> = acked
            .iter()
            .filter(|ack| !ack.was_deduplicated)
            .map(|ack| (ack.lsn, Vec::new()))
            .collect();
        let mut ends = HashMap::new();
        tokio::time::timeout(WRITE_DEADLINE, async {
            while ends.len() < pending.len() {
                let event = self.stream.next_lifecycle().await;
                if let Some(events) = pending.get_mut(&event.write_lsn) {
                    events.push(event);
                    if let Some(end) = terminal(&event.state) {
                        ends.insert(event.write_lsn, end);
                    }
                }
            }
        })
        .await
        .unwrap_or_else(|_| panic!("writes never all ended: {ends:?}"));
        for ack in acked {
            let (end, events) = if ack.was_deduplicated {
                (WriteEnd::Deduplicated, Vec::new())
            } else {
                (
                    ends[&ack.lsn],
                    pending.remove(&ack.lsn).expect("tracked write"),
                )
            };
            written.push(Written {
                memory: ack.memory_id,
                lsn: ack.lsn,
                ingested_at: ack.ingested_at,
                end,
                events,
            });
        }
        written
    }

    fn record(&mut self, memory: &Memory, composition: &Composition) {
        self.hints
            .lock()
            .expect("hints")
            .insert(memory.text.clone(), composition.hints());
    }

    async fn encode(&mut self, memory: &Memory) -> brain_protocol::EncodeResponse {
        self.encode_in(SPACE, memory, false).await
    }

    /// ENCODE of `memory` into `space`, acknowledged.
    pub async fn encode_in(
        &mut self,
        space: Space,
        memory: &Memory,
        allow_duplicates: bool,
    ) -> brain_protocol::EncodeResponse {
        if !self.sessions.contains(&memory.session) {
            let (_, body) = self
                .client
                .call(RequestBody::SessionCreate(SessionCreateRequest {
                    session_id: memory.session,
                    title: None,
                    act_as: space.act_as(SUBJECT),
                }))
                .await;
            assert!(
                matches!(&body, ResponseBody::SessionCreate(created) if created.created),
                "{body:?}"
            );
            self.sessions.push(memory.session);
        }
        acknowledged(&mut self.client, space, memory, allow_duplicates).await
    }

    /// Waits on the stage stream until the acknowledged write ends.
    pub async fn follow(&mut self, acked: brain_protocol::EncodeResponse) -> Written {
        self.follow_in(SPACE, acked).await
    }

    /// Waits on `space`'s stage stream until the acknowledged write ends.
    pub async fn follow_in(
        &mut self,
        space: Space,
        acked: brain_protocol::EncodeResponse,
    ) -> Written {
        let stream = if space.name == SPACE.name {
            &mut self.stream
        } else {
            self.other_stream
                .as_mut()
                .expect("create_other_space opens the other space's stream")
        };
        let mut events = Vec::new();
        let end = if acked.was_deduplicated {
            WriteEnd::Deduplicated
        } else {
            tokio::time::timeout(WRITE_DEADLINE, async {
                loop {
                    let event = stream.next_lifecycle().await;
                    if event.write_lsn != acked.lsn {
                        continue;
                    }
                    let end = terminal(&event.state);
                    events.push(event);
                    if let Some(end) = end {
                        return end;
                    }
                }
            })
            .await
            .unwrap_or_else(|_| panic!("write {} never ended: {events:?}", acked.memory_id))
        };
        Written {
            memory: acked.memory_id,
            lsn: acked.lsn,
            ingested_at: acked.ingested_at,
            end,
            events,
        }
    }

    /// The sum of every sample of the counter `name` whose labels contain
    /// `labels`, or its one unlabelled sample when `labels` is empty, scraped
    /// from the server's admin `/metrics`.
    pub async fn metric(&self, name: &str, labels: &str) -> u64 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut admin = tokio::net::TcpStream::connect(self.server.admin_addr)
            .await
            .expect("the admin listener accepts");
        admin
            .write_all(b"GET /metrics HTTP/1.0\r\nHost: localhost\r\n\r\n")
            .await
            .expect("the metrics request is sent");
        let mut body = String::new();
        admin
            .read_to_string(&mut body)
            .await
            .expect("the metrics page is read");
        body.lines()
            .filter(|line| {
                line.strip_prefix(name).is_some_and(|rest| {
                    if labels.is_empty() {
                        rest.starts_with(' ')
                    } else {
                        rest.starts_with('{') && rest.contains(labels)
                    }
                })
            })
            .map(|line| {
                line.rsplit(' ')
                    .next()
                    .and_then(|value| value.parse::<u64>().ok())
                    .unwrap_or_else(|| panic!("an integer counter sample: {line}"))
            })
            .sum()
    }

    pub async fn status(&mut self) -> SpaceStatusResponse {
        self.status_of(SPACE).await
    }

    pub async fn status_of(&mut self, space: Space) -> SpaceStatusResponse {
        let client = if space.namespace == NAMESPACE {
            &mut self.client
        } else {
            self.elsewhere
                .as_mut()
                .expect("reach_elsewhere connects to another namespace")
        };
        let (_, body) = client
            .call(RequestBody::SpaceStatus(SpaceStatusRequest {
                act_as: space.act_as(SUBJECT),
            }))
            .await;
        match body {
            ResponseBody::SpaceStatus(status) => status,
            other => panic!("SPACE_STATUS {space:?} failed: {other:?}"),
        }
    }

    /// The error code a request is refused with, panicking on success.
    pub async fn refusal(&mut self, request: RequestBody) -> ErrorCodeWire {
        match self.client.call(request).await {
            (_, ResponseBody::Error(error)) => error.code,
            (_, other) => panic!("the request was answered: {other:?}"),
        }
    }

    pub async fn stop(self) {
        self.pause().await;
    }

    /// Release the shard's records and custody handles while preserving its data and fixture.
    pub async fn pause(self) -> PausedLab {
        let unscripted = self.composer.unscripted();
        assert!(
            unscripted.is_empty(),
            "compose calls for memories the scenario never recorded: {unscripted:?}"
        );
        let other_exists = self.other_stream.is_some();
        drop(self.client);
        drop(self.elsewhere);
        drop(self.stream);
        drop(self.other_stream);
        self.server.stop().await;
        PausedLab {
            data: self.data,
            turn: self.turn,
            setup: self.setup,
            embedder: self.embedder,
            composer: self.composer,
            hints: self.hints,
            sessions: self.sessions,
            other_exists,
        }
    }
}

pub struct PausedLab {
    data: tempfile::TempDir,
    turn: OwnedSemaphorePermit,
    setup: Setup,
    embedder: Arc<MeaningEmbedder>,
    composer: Composer,
    hints: Hints,
    sessions: Vec<u64>,
    other_exists: bool,
}

impl PausedLab {
    pub async fn reopen(self) -> Lab {
        let server = start(
            self.data.path(),
            &self.setup,
            &self.composer,
            &self.embedder,
            &self.hints,
        )
        .await;
        let client = Client::connect(&server, &[NAMESPACE]).await;
        let stream = Subscription::open(&server, SPACE).await;
        let other_stream = if self.other_exists {
            Some(Subscription::open(&server, OTHER).await)
        } else {
            None
        };
        Lab {
            client,
            embedder: self.embedder,
            composer: self.composer,
            server,
            stream,
            other_stream,
            elsewhere: None,
            hints: self.hints,
            sessions: self.sessions,
            data: self.data,
            turn: self.turn,
            setup: self.setup,
        }
    }

    /// The paused shard's data directory, which nothing holds open.
    pub fn data_path(&self) -> &std::path::Path {
        self.data.path()
    }

    /// Open the settled generation and its existing custody on the same read pin.
    pub fn with_records<T>(
        &self,
        space: Space,
        namespace: brain_core::NamespaceId,
        apply: impl FnOnce(
            brain_storage::SpaceIdentity,
            brain_metadata::RowScope,
            &redb::ReadTransaction,
            &dyn brain_metadata::EntityKeys,
        ) -> T,
    ) -> T {
        read_records(self.data.path(), space, |identity, _, txn, keys| {
            apply(
                identity,
                brain_metadata::RowScope::new(namespace, identity.space()),
                txn,
                keys,
            )
        })
    }
}

impl Lab {
    /// Read `space`'s generation and its custody, as of now, from a byte copy
    /// of the running shard's data: the space's scope, read pin and entity
    /// keys. `None` for the scope when the space holds no memory yet.
    pub fn with_live_records<T>(
        &self,
        space: Space,
        apply: impl FnOnce(
            Option<brain_metadata::RowScope>,
            &redb::ReadTransaction,
            &dyn brain_metadata::EntityKeys,
        ) -> T,
    ) -> T {
        let copy = tempfile::tempdir().expect("scratch for a copy of the shard's data");
        copy_tree(self.data.path(), copy.path());
        read_records(copy.path(), space, |_, scope, txn, keys| {
            apply(scope, txn, keys)
        })
    }
}

/// Copies every file under `from` to the same path under `to`. The shard is
/// live, so a file it removes or renames after the listing is no longer part
/// of its state and is not copied.
fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
    let entries = match std::fs::read_dir(from) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => panic!("read the shard's data: {error}"),
    };
    for entry in entries {
        let entry = entry.expect("a data entry");
        let target = to.join(entry.file_name());
        let kind = entry.file_type().expect("a data entry's type");
        if kind.is_dir() {
            std::fs::create_dir_all(&target).expect("copy a data directory");
            copy_tree(&entry.path(), &target);
        } else if kind.is_file() {
            match std::fs::copy(entry.path(), &target) {
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => panic!("copy a data file: {error}"),
            }
        }
    }
}

/// Opens `space`'s active generation under `data` with its existing custody,
/// and applies `apply` to its identity, its row scope (read from its first
/// memory; `None` when it holds none), one read pin and its entity keys.
fn read_records<T>(
    data: &std::path::Path,
    space: Space,
    apply: impl FnOnce(
        brain_storage::SpaceIdentity,
        Option<brain_metadata::RowScope>,
        &redb::ReadTransaction,
        &dyn brain_metadata::EntityKeys,
    ) -> T,
) -> T {
    use brain_metadata::{GenerationKeyState, GenerationRootKeys, MetadataDb, RowScope};
    use redb::ReadableTable;

    let paths = crate::support_derived::namespace_paths(data, space.namespace, None);
    let (identity, records) = crate::support_derived::active_records(data, space, None);
    let custody = brain_server::shard::keys::open(
        &config::KeystoreConfig {
            dir: Some(data.join("keystore")),
            replica_dir: Some(data.join("destruction-log")),
            signing_seed: None,
        },
        data,
        None,
    )
    .expect("scenario custody opens");
    let (_, mut keystore, ring) = custody
        .open_generation_custody_existing(&paths)
        .expect("scenario generation custody opens")
        .into_parts();
    let root = GenerationRootKeys::new(identity, &mut keystore, &ring).unwrap();
    let GenerationKeyState::Live(snapshot) = root.lookup_existing().unwrap() else {
        panic!("the scenario generation has live custody");
    };
    let keys = root.entity_keys(snapshot.binding()).unwrap();
    let db = MetadataDb::open(records).expect("settled scenario records open");
    let txn = db.read_txn().unwrap();
    let scope = match txn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) {
        Ok(memories) => memories
            .first()
            .expect("read the first memory")
            .map(|(_, row)| RowScope::new(row.value().namespace(), identity.space())),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => panic!("open the memories table: {error}"),
    };
    apply(identity, scope, &txn, &keys)
}

async fn start(
    data: &std::path::Path,
    setup: &Setup,
    composer: &Composer,
    embedder: &Arc<MeaningEmbedder>,
    hints: &Hints,
) -> Server {
    let detector = setup.hints.then(|| Arc::new(NameHints(Arc::clone(hints))));
    let attempts = setup.compose_attempts;
    let generated_links = setup.generated_links;
    support_harness::start_with_statement_vectors_and_provider(
        data,
        embedder.clone(),
        &[ProviderKey {
            namespace: NAMESPACE,
            provider: "openai",
            base_url: &composer.base_url,
            model: "scenario-chat",
            api_key: "sk-scenario-fixture",
        }],
        move |cfg: &mut config::Config| {
            cfg.retrieval.query_embed_hedge_ms = 0;
            cfg.workers.extractor.interval_ms = 50;
            cfg.workers.extractor.max_apply_attempts_per_memory = attempts;
            if !generated_links {
                cfg.workers.auto_edge.enabled = false;
                cfg.workers.succession.enabled = false;
            }
        },
        move |spawn| match &detector {
            Some(detector) => spawn.with_fixture_classifier(detector.clone()),
            None => spawn,
        },
    )
    .await
}

/// ENCODE of `memory` into `space` over `client`, acknowledged once the
/// space's write lane admits it.
async fn acknowledged(
    client: &mut Client,
    space: Space,
    memory: &Memory,
    allow_duplicates: bool,
) -> brain_protocol::EncodeResponse {
    let (_, body) = client
        .call_admitted(RequestBody::Encode(EncodeRequest {
            text: memory.text.clone(),
            session_id: memory.session,
            txn_id: None,
            source_context: source_context(memory),
            act_as: space.act_as(SUBJECT),
            wait: WaitMode::Ack,
            allow_duplicates,
        }))
        .await;
    match body {
        ResponseBody::Encode(acked) => acked,
        other => panic!("ENCODE {:?} failed: {other:?}", memory.text),
    }
}

fn terminal(state: &LifecycleState) -> Option<WriteEnd> {
    match *state {
        LifecycleState::Settled => Some(WriteEnd::Settled),
        LifecycleState::Halted { stage, cause } => Some(WriteEnd::Halted { stage, cause }),
        _ => None,
    }
}

/// Unix nanoseconds of noon UTC on the ISO day `day`.
pub fn noon_nanos(day: &str) -> u64 {
    u64::try_from(signed_noon_nanos(day)).expect("a day after 1970")
}

fn signed_noon_nanos(day: &str) -> i64 {
    let mut parts = day
        .split('-')
        .map(|part| part.parse::<i64>().expect("ISO day"));
    let (year, month, day) = (
        parts.next().expect("year"),
        parts.next().expect("month"),
        parts.next().expect("day"),
    );
    // Days from the civil date, proleptic Gregorian (Howard Hinnant's algorithm).
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let day_of_year = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    let days = era * 146_097 + day_of_era - 719_468;
    (days * 86_400 + 12 * 3_600) * 1_000_000_000
}

/// The source context `memory` declares, when it declares a day or a turn.
fn source_context(
    memory: &Memory,
) -> Option<brain_protocol::ops::assertion_read::SourceContextView> {
    if memory.said_on.is_none() && memory.turn.is_none() && memory.author.is_none() {
        return None;
    }
    let agent = |name: &str| SourceIdentity::new(name.to_owned()).expect("a valid agent");
    let context = SourceContext::new(
        SourceContextParts {
            created_at: memory.said_on.map(|day| {
                CreatedAt::new(
                    TimePoint::Instant(i128::from(signed_noon_nanos(day))),
                    TimePrecision::Minute,
                    None,
                )
                .expect("a valid creation time")
            }),
            creator: memory
                .turn
                .map(|(speaker, _)| speaker)
                .or(memory.author.map(|(author, _)| author))
                .map(agent),
            submitter: None,
            audience: memory
                .turn
                .map(|(_, listener)| AudienceMember {
                    agent: agent(listener),
                    primary: true,
                })
                .into_iter()
                .collect(),
            source: None,
            attachments: Vec::new(),
            lang: Some(memory.lang.into()),
            region: None,
            segments: Vec::new(),
        },
        &memory.text,
    )
    .expect("a valid source context");
    let view: brain_protocol::ops::assertion_read::SourceContextView = (&context).into();
    Some(match (memory.turn, memory.author) {
        (Some((speaker, listener)), _) => view
            .with_utterance(UtteranceParts {
                source_kind: Some(SourceKind::ConversationTurn),
                creator_kind: Some(AgentKind::Person),
                participants: vec![agent(speaker), agent(listener)],
                ..UtteranceParts::default()
            })
            .expect("a valid utterance"),
        (None, Some((_, kind))) => view
            .with_utterance(UtteranceParts {
                source_kind: Some(kind),
                ..UtteranceParts::default()
            })
            .expect("a valid utterance"),
        (None, None) => view,
    })
}

#[path = "settlement.rs"]
mod settlement;
