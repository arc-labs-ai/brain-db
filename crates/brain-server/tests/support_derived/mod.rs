//! Shared wire client and on-disk readers for the derived-index tests of
//! created spaces: links between memories and the entity vectors behind the
//! embedding tier of ENTITY_RESOLVE.
//!
//! A service principal drives every space through `act_as` with a named
//! subject, as the hosted gateway does. The on-disk readers open a stopped
//! server's files, or a copy of a running server's, and never write.

#![cfg(target_os = "linux")]
// Compiled into each derived-index test binary, and no binary uses every
// helper in it.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, ForgetMode, ForgetRequest, RequestBody, SpaceCreateRequest, SubscribeRequest,
    SubscriptionFilter,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::ops::subscribe::{LifecycleEvent, LifecycleState, SubscriptionJournalEvent};
use brain_protocol::{
    ActAs, EncodeResponse, EntityCreateRequest, EntityGetRequest, EntityResolveRequest,
    EntityResolveResponse, ErrorCodeWire, Frame, GraphFetchRequest, GraphFetchResponseFrame,
    LifecycleStage,
};
use brain_storage::wal::WalRecordKind;
use redb::ReadableTableMetadata;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::support_harness::Server;

pub const FLAG_EOS: u8 = 1 << 7;
pub const POLL_DEADLINE: Duration = Duration::from_secs(30);
pub const POLL_INTERVAL: Duration = Duration::from_millis(100);
/// Sends of one write that [`Client::call_admitted`] makes before it gives
/// up on the space's lane admitting it.
pub const ADMISSION_ATTEMPTS: usize = 32;
pub const PERSON: u32 = 1;
pub const ORGANIZATION: u32 = 2;

/// The entity-type ids one space resolves for the fixture vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixtureTypes {
    pub person: u32,
    pub organization: u32,
    pub project: u32,
    pub event: u32,
    pub place: u32,
    pub concept: u32,
}

/// A connection whose principal may upload schema for `space`.
async fn schema_uploader(server: &Server, space: Space) -> Client {
    let token = server.mint_with_may_act(
        "fixture-schema",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec![space.namespace.to_owned()],
    );
    Client::connect_with_token(server, &token).await
}

/// Declares `document` in `space` at space scope; panics on any refusal or
/// validation error.
pub async fn declare_schema(server: &Server, space: Space, subject: &str, document: &str) {
    let mut uploader = schema_uploader(server, space).await;
    let mut actor = space.act_as(subject).expect("exact space");
    actor.grant |= bits::SCHEMA_UPLOAD;
    let (_, body) = uploader
        .call(RequestBody::SchemaUpload(
            brain_protocol::SchemaUploadRequest {
                schema_document: document.to_owned(),
                dry_run: false,
                act_as: Some(actor),
                scope: brain_protocol::SchemaScope::Space,
            },
        ))
        .await;
    match body {
        ResponseBody::SchemaUpload(upload) => assert!(
            upload.validation_errors.is_empty(),
            "schema refused in {space:?}: {upload:?}"
        ),
        other => panic!("SCHEMA_UPLOAD into {space:?} failed: {other:?}"),
    }
}

/// Declares the fixture vocabulary in `space` through a principal that may
/// upload schema, and answers the id `space` resolves for each type by name.
/// Ids are store-wide and assigned by the registry, so callers read them
/// here rather than assume a number.
pub async fn declare_fixture_vocabulary(
    server: &Server,
    space: Space,
    subject: &str,
) -> FixtureTypes {
    declare_schema(
        server,
        space,
        subject,
        &crate::support_harness::fixture_vocabulary(space.namespace),
    )
    .await;
    let mut uploader = schema_uploader(server, space).await;
    let (_, listed) = uploader
        .call(RequestBody::EntityTypeList(
            brain_protocol::EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: space.act_as(subject),
            },
        ))
        .await;
    let ResponseBody::EntityTypeList(listed) = listed else {
        panic!("ENTITY_TYPE_LIST in {space:?} failed: {listed:?}");
    };
    let id = |name: &str| {
        let qname = format!("{}:{name}", space.namespace);
        listed
            .items
            .iter()
            .find(|item| item.type_qname == qname)
            .unwrap_or_else(|| panic!("{qname} is not declared in {space:?}: {listed:?}"))
            .entity_type_id
    };
    FixtureTypes {
        person: id("Person"),
        organization: id("Organization"),
        project: id("Project"),
        event: id("Event"),
        place: id("Place"),
        concept: id("Concept"),
    }
}

/// One created space of one namespace, as a service principal names it.
#[derive(Clone, Copy, Debug)]
pub struct Space {
    pub namespace: &'static str,
    pub name: &'static str,
}

impl Space {
    pub const fn new(namespace: &'static str, name: &'static str) -> Self {
        Self { namespace, name }
    }

    pub fn id(self) -> [u8; 16] {
        *brain_core::SpaceId::derive_from_string(self.namespace, self.name)
            .0
            .as_bytes()
    }

    /// Acting for `subject` in this space with the standard space grant.
    pub fn act_as(self, subject: &str) -> Option<ActAs> {
        Some(ActAs {
            namespace: self.namespace.to_owned(),
            space: self.name.to_owned(),
            subject: subject.to_owned(),
            grant: bits::STANDARD_SPACE,
        })
    }
}

pub fn memory_bytes(memory: u128) -> [u8; 16] {
    brain_core::MemoryId::from_raw(memory).to_be_bytes()
}

pub async fn read_one_frame(stream: &mut TcpStream) -> Frame {
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header read");
    let payload_len = brain_protocol::Header::decode(&header)
        .expect("frame header")
        .payload_len_u32() as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await
            .expect("payload read");
    }
    let (frame, _) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    frame
}

async fn send_frame(stream: &mut TcpStream, frame: Frame) {
    stream.write_all(&frame.encode()).await.expect("send");
    stream.flush().await.expect("flush");
}

async fn handshake(stream: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "space-derived-tester".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
    };
    send_frame(
        stream,
        Frame::new(
            Opcode::Hello.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Hello(hello).encode(),
        ),
    )
    .await;
    let welcome = read_one_frame(stream).await;
    assert_eq!(welcome.header.opcode_u16(), Opcode::Welcome.as_u16());
    let auth = AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(token.to_vec()),
    };
    send_frame(
        stream,
        Frame::new(
            Opcode::Auth.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Auth(auth).encode(),
        ),
    )
    .await;
    let auth_ok = read_one_frame(stream).await;
    assert_eq!(auth_ok.header.opcode_u16(), Opcode::AuthOk.as_u16());
}

/// A service-principal key that may act for `namespaces`.
fn service_token(server: &Server, namespaces: &[&str]) -> Vec<u8> {
    server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE,
        namespaces.iter().map(|ns| (*ns).to_owned()).collect(),
    )
}

/// A service-principal connection that numbers its own streams.
pub struct Client {
    stream: TcpStream,
    next_stream: u32,
}

impl Client {
    pub async fn connect(server: &Server, namespaces: &[&str]) -> Self {
        Self::connect_with_token(server, &service_token(server, namespaces)).await
    }

    pub async fn connect_with_token(server: &Server, token: &[u8]) -> Self {
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect service principal");
        handshake(&mut stream, token).await;
        Self {
            stream,
            next_stream: 1,
        }
    }

    /// One request and its answer. Background derivation never holds a
    /// request back, so no answer is Overloaded.
    pub async fn call(&mut self, req: RequestBody) -> (u16, ResponseBody) {
        let opcode = req.opcode().as_u16();
        let (resp_opcode, body) = self.exchange(req).await;
        if let ResponseBody::Error(error) = &body {
            assert_ne!(
                error.code,
                ErrorCodeWire::Overloaded,
                "opcode {opcode} answered Overloaded: {error:?}"
            );
        }
        (resp_opcode, body)
    }

    /// One request and its answer once the space's write lane admits it.
    /// Writes the caller issues at once queue on one lane, and a write the
    /// lane cannot start within its wait is answered Overloaded without
    /// running; it is resent after the answer's `retry_after_ms`, at most
    /// [`ADMISSION_ATTEMPTS`] times.
    pub async fn call_admitted(&mut self, req: RequestBody) -> (u16, ResponseBody) {
        let opcode = req.opcode().as_u16();
        for _ in 0..ADMISSION_ATTEMPTS {
            match self.exchange(req.clone()).await {
                (_, ResponseBody::Error(error)) if error.code == ErrorCodeWire::Overloaded => {
                    let wait = error
                        .retry_after_ms
                        .expect("Overloaded carries retry_after_ms");
                    tokio::time::sleep(Duration::from_millis(u64::from(wait))).await;
                }
                answer => return answer,
            }
        }
        panic!("opcode {opcode} stayed Overloaded through {ADMISSION_ATTEMPTS} attempts");
    }

    /// One request whose deadline is `timeout_ms` from its send, and its
    /// answer, whatever it is.
    pub async fn call_within(
        &mut self,
        req: RequestBody,
        timeout_ms: std::num::NonZeroU32,
    ) -> (u16, ResponseBody) {
        let mut payload = Vec::new();
        brain_protocol::envelope::RequestEnvelope {
            timeout_ms: Some(timeout_ms),
            ..Default::default()
        }
        .encode_into(&mut payload)
        .expect("encode the request envelope");
        payload.extend(req.encode());
        self.exchange_payload(req.opcode().as_u16(), payload).await
    }

    /// One request and its answer, whatever it is.
    async fn exchange(&mut self, req: RequestBody) -> (u16, ResponseBody) {
        let payload = crate::support_harness::operation_payload(&req, None);
        self.exchange_payload(req.opcode().as_u16(), payload).await
    }

    /// Send a pre-encoded operation body with the default request envelope.
    pub async fn call_raw_body(&mut self, opcode: Opcode, body: &[u8]) -> (u16, ResponseBody) {
        let mut payload = Vec::new();
        brain_protocol::envelope::RequestEnvelope::default()
            .encode_into(&mut payload)
            .expect("encode the request envelope");
        payload.extend_from_slice(body);
        self.exchange_payload(opcode.as_u16(), payload).await
    }

    async fn exchange_payload(&mut self, opcode: u16, payload: Vec<u8>) -> (u16, ResponseBody) {
        let stream_id = self.next_stream;
        self.next_stream += 2;
        send_frame(
            &mut self.stream,
            Frame::new(opcode, FLAG_EOS, stream_id, payload),
        )
        .await;
        let resp = read_one_frame(&mut self.stream).await;
        let resp_opcode = resp.header.opcode_u16();
        let body = ResponseBody::decode(
            Opcode::from_u16(resp_opcode).expect("known opcode"),
            crate::support_harness::operation_response(&resp.payload),
        )
        .expect("decode resp");
        (resp_opcode, body)
    }

    pub async fn create_space(&mut self, space: Space, subject: &str) {
        self.create_space_extracting(space, subject, brain_protocol::ExtractionMode::Enabled)
            .await;
    }

    /// Create `space` with `extraction` as its derivation mode.
    pub async fn create_space_extracting(
        &mut self,
        space: Space,
        subject: &str,
        extraction: brain_protocol::ExtractionMode,
    ) {
        let request = RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: space.act_as(subject),
            extraction,
        });
        match self.call(request).await {
            (_, ResponseBody::SpaceCreate(response)) => {
                assert!(response.created, "SPACE_CREATE publishes {space:?}");
            }
            (opcode, other) => panic!("SPACE_CREATE {space:?} failed: opcode={opcode} {other:?}"),
        }
    }

    pub async fn encode(&mut self, space: Space, subject: &str, text: &str) -> EncodeResponse {
        let request = RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: space.act_as(subject),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        });
        match self.call(request).await {
            (_, ResponseBody::Encode(response)) => response,
            (opcode, body) => panic!("ENCODE into {space:?} failed: opcode={opcode} {body:?}"),
        }
    }

    /// The space's settlement status.
    pub async fn space_status(
        &mut self,
        space: Space,
        subject: &str,
    ) -> brain_protocol::SpaceStatusResponse {
        let request = RequestBody::SpaceStatus(brain_protocol::SpaceStatusRequest {
            act_as: space.act_as(subject),
        });
        match self.call(request).await {
            (_, ResponseBody::SpaceStatus(status)) => status,
            (opcode, other) => panic!("SPACE_STATUS {space:?} failed: opcode={opcode} {other:?}"),
        }
    }

    /// Wait until every acknowledged memory of `space` has its embedding:
    /// meaning reads and similarity see a memory only from then on.
    pub async fn wait_embedded(&mut self, space: Space, subject: &str) {
        tokio::time::timeout(POLL_DEADLINE, async {
            while self.space_status(space, subject).await.embedding_pending != 0 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{space:?} memories were not embedded"));
    }

    /// Wait until every accepted write of `space` has settled: its embedding,
    /// links and extraction have landed or ended in a reported failure.
    pub async fn wait_settled(&mut self, space: Space, subject: &str) {
        tokio::time::timeout(POLL_DEADLINE, async {
            while !self.space_status(space, subject).await.settled {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{space:?} writes did not settle"));
    }

    pub async fn create_entity(
        &mut self,
        space: Space,
        subject: &str,
        entity_type_id: u32,
        name: &str,
    ) -> [u8; 16] {
        let request = RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id,
            canonical_name: name.into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: space.act_as(subject),
        });
        match self.call(request).await {
            (_, ResponseBody::EntityCreate(created)) => created.entity_id,
            (opcode, body) => panic!("ENTITY_CREATE {name} failed: opcode={opcode:#06x} {body:?}"),
        }
    }

    /// FORGET (soft) one memory of the subject.
    pub async fn forget(&mut self, space: Space, subject: &str, memory: u128) {
        let request = RequestBody::Forget(ForgetRequest {
            memory_id: memory,
            mode: ForgetMode::Soft,
            txn_id: None,
            act_as: space.act_as(subject),
        });
        match self.call(request).await {
            (_, ResponseBody::Forget(_)) => {}
            (opcode, body) => panic!("FORGET failed: opcode={opcode:#06x} {body:?}"),
        }
    }

    /// A lookup-only ENTITY_RESOLVE of `candidate` with `type_hint`.
    pub async fn resolve(
        &mut self,
        space: Space,
        candidate: &str,
        type_hint: u32,
    ) -> EntityResolveResponse {
        let request = RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: candidate.into(),
            resolution_context: String::new(),
            entity_type_hint: type_hint,
            allow_create: false,
            act_as: space.act_as("resolver"),
        });
        match self.call(request).await {
            (_, ResponseBody::EntityResolve(answer)) => answer,
            (opcode, body) => panic!("ENTITY_RESOLVE {candidate} failed: opcode={opcode} {body:?}"),
        }
    }

    /// Read an entity named by a completed extraction.
    pub async fn extracted_entity(&mut self, space: Space, name: &str) -> ([u8; 16], u32) {
        let answer = self.resolve(space, name, 0).await;
        assert_eq!(
            answer.outcome,
            brain_protocol::ResolutionOutcomeWire::Resolved,
            "{name} was not extracted in {space:?}"
        );
        let entity = answer.resolved_entity;
        let request = RequestBody::EntityGet(EntityGetRequest {
            entity_id: entity,
            act_as: space.act_as("reader"),
        });
        match self.call(request).await {
            (_, ResponseBody::EntityGet(got)) => (entity, got.entity.entity_type_id),
            (opcode, body) => panic!("ENTITY_GET {name} failed: opcode={opcode} {body:?}"),
        }
    }

    /// Poll until tier 3 lists `candidate`'s vector neighbours as candidates,
    /// and answer the listing. A cosine never binds a name, so tier 3 answers
    /// Ambiguous, never Resolved.
    pub async fn wait_listed_by_vector(
        &mut self,
        space: Space,
        candidate: &str,
        type_hint: u32,
    ) -> EntityResolveResponse {
        let started = Instant::now();
        loop {
            let answer = self.resolve(space, candidate, type_hint).await;
            if answer.outcome == brain_protocol::ResolutionOutcomeWire::Ambiguous {
                assert_eq!(
                    answer.tier, 3,
                    "{candidate} is listed by vector: {answer:?}"
                );
                assert_eq!(answer.resolved_entity, [0; 16], "{answer:?}");
                return answer;
            }
            assert_eq!(
                answer.outcome,
                brain_protocol::ResolutionOutcomeWire::NotFound,
                "{answer:?}"
            );
            assert!(
                started.elapsed() < POLL_DEADLINE,
                "{candidate} was never listed by vector in {space:?}"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// The space's graph page with its memories and the links between them.
    pub async fn memory_graph(&mut self, space: Space) -> GraphFetchResponseFrame {
        let request = RequestBody::GraphFetch(GraphFetchRequest {
            limit: 500,
            cursor: Vec::new(),
            include_statements: false,
            include_memories: true,
            include_memory_edges: true,
            include_tombstoned: false,
            validity: brain_protocol::ValidityFilterWire::Any,
            act_as: space.act_as("reader"),
        });
        match self.call(request).await {
            (_, ResponseBody::GraphFetch(frame)) => frame,
            (opcode, body) => panic!("GRAPH_FETCH {space:?} failed: opcode={opcode} {body:?}"),
        }
    }
}

const LINK_STAGES: [LifecycleStage; 2] = [LifecycleStage::AutoEdges, LifecycleStage::TemporalEdges];

/// One link obligation's completion and the number of edges it wrote. A
/// stage the shard runs with its worker disabled is skipped and writes none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkCompletion {
    pub memory: u128,
    pub stage: LifecycleStage,
    pub count: u64,
    pub skipped: bool,
}

/// A SUBSCRIBE stream over one space.
pub struct Subscription {
    stream: TcpStream,
    completed_links: BTreeSet<(u128, u8)>,
}

impl Subscription {
    pub async fn open(server: &Server, space: Space) -> Self {
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect subscriber");
        handshake(&mut stream, &service_token(server, &[space.namespace])).await;
        let request = SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: None,
                kinds: None,
                similar_to: None,
                spaces: Some(vec![space.id()]),
                memory_ids: None,
            },
            include_history: false,
            from_cursor: None,
            max_inflight: 1000,
            act_as: space.act_as("subscriber"),
        };
        send_frame(
            &mut stream,
            Frame::new(
                Opcode::SubscribeReq.as_u16(),
                FLAG_EOS,
                1,
                crate::support_harness::operation_payload(&RequestBody::Subscribe(request), None),
            ),
        )
        .await;
        let opening = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            read_one_frame(&mut stream),
        )
        .await
        .expect("subscription opener");
        assert!(
            crate::support_harness::is_subscription_opener(&opening),
            "{opening:?}"
        );
        Self {
            stream,
            completed_links: BTreeSet::new(),
        }
    }

    /// The next link completion or skip within the deadline. A failed link
    /// stage, lag, a stream error or a repeated completion fails the test.
    pub async fn next_stage(&mut self, within: Duration) -> Option<LinkCompletion> {
        tokio::time::timeout(within, async {
            loop {
                let event = self.lifecycle().await;
                let (obligation, count, skipped) = match event.state {
                    LifecycleState::Completed {
                        obligation, count, ..
                    } => (obligation, count, false),
                    LifecycleState::Skipped { obligation } => (obligation, 0, true),
                    LifecycleState::Failed { stage, .. } if LINK_STAGES.contains(&stage) => {
                        panic!("link stage failed: {event:?}");
                    }
                    _ => continue,
                };
                if !LINK_STAGES.contains(&obligation.stage) {
                    continue;
                }
                let memory = u128::from_be_bytes(obligation.item);
                let stage = obligation.stage;
                assert!(
                    self.completed_links.insert((memory, stage as u8)),
                    "duplicate {stage:?} completion for memory {memory}: {event:?}"
                );
                return LinkCompletion {
                    memory,
                    stage,
                    count,
                    skipped,
                };
            }
        })
        .await
        .ok()
    }

    /// Wait for successful extraction of every requested memory.
    pub async fn wait_for_extraction(&mut self, memories: &[u128]) {
        tokio::time::timeout(POLL_DEADLINE, self.extraction_completed(memories))
            .await
            .unwrap_or_else(|_| panic!("extraction did not complete for {memories:?}"));
    }

    /// Observe committed extraction while other obligations may still be pending.
    pub async fn extraction_completed(&mut self, memories: &[u128]) {
        let mut pending = memories.to_vec();
        while !pending.is_empty() {
            let event = self.lifecycle().await;
            if let LifecycleState::Completed { obligation, .. } = event.state {
                if obligation.stage == LifecycleStage::Extraction {
                    let memory = u128::from_be_bytes(obligation.item);
                    pending.retain(|id| *id != memory);
                }
            }
        }
    }

    pub async fn wait_for_settlement(&mut self, lsn: u64) {
        tokio::time::timeout(POLL_DEADLINE, async {
            loop {
                let event = self.lifecycle().await;
                if event.write_lsn == lsn {
                    match event.state {
                        LifecycleState::Settled => return,
                        LifecycleState::Failed { .. } => panic!("write failed: {event:?}"),
                        _ => {}
                    }
                }
            }
        })
        .await
        .unwrap_or_else(|_| panic!("write {lsn} did not settle"));
    }

    /// The next lifecycle event of the space, whatever its write.
    pub async fn next_lifecycle(&mut self) -> LifecycleEvent {
        self.lifecycle().await
    }

    async fn lifecycle(&mut self) -> LifecycleEvent {
        loop {
            let frame = read_one_frame(&mut self.stream).await;
            let opcode = frame.header.opcode_u16();
            if opcode == Opcode::Error.as_u16() {
                let body = ResponseBody::decode(Opcode::Error, &frame.payload);
                panic!("subscription answered an error: {body:?}");
            }
            if opcode != Opcode::SubscribeEvent.as_u16() {
                continue;
            }
            let Ok(ResponseBody::SubscribeEvent(event)) =
                ResponseBody::decode(Opcode::SubscribeEvent, &frame.payload)
            else {
                panic!("undecodable subscription event");
            };
            match event.journal.as_deref() {
                Some(SubscriptionJournalEvent::Lifecycle(event)) => return *event,
                Some(SubscriptionJournalEvent::Lagged(event)) => {
                    panic!("lifecycle subscription lagged: {event:?}");
                }
                Some(SubscriptionJournalEvent::LiveLagged(event)) => {
                    panic!("lifecycle subscription live-lagged: {event:?}");
                }
                Some(SubscriptionJournalEvent::Superseded(_)) => {}
                Some(SubscriptionJournalEvent::Forgotten(_)) => {}
                Some(SubscriptionJournalEvent::Restored(_)) => {}
                None => {}
            }
        }
    }

    /// Collect link completions until both stages have completed for every
    /// requested memory, including any other link completions seen in the wait.
    pub async fn link_events(&mut self, memories: &[u128]) -> Vec<LinkCompletion> {
        let started = Instant::now();
        let mut seen: Vec<LinkCompletion> = Vec::new();
        loop {
            let complete = memories.iter().all(|memory| {
                LINK_STAGES.iter().all(|stage| {
                    seen.iter()
                        .any(|event| event.memory == *memory && event.stage == *stage)
                })
            });
            if complete {
                return seen;
            }
            let left = POLL_DEADLINE
                .checked_sub(started.elapsed())
                .unwrap_or_default();
            let Some(event) = self.next_stage(left).await else {
                panic!("link stages of {memories:?} never all completed; saw {seen:?}");
            };
            seen.push(event);
        }
    }
}

/// The one completion of `stage` for `memory` among `events`.
pub fn only_event(
    events: &[LinkCompletion],
    memory: u128,
    stage: LifecycleStage,
) -> LinkCompletion {
    let matching: Vec<_> = events
        .iter()
        .filter(|event| event.memory == memory && event.stage == stage)
        .collect();
    assert_eq!(
        matching.len(),
        1,
        "one {stage:?} completion for {memory}: {events:?}"
    );
    *matching[0]
}

// ---------------------------------------------------------------------------
// On-disk readers
// ---------------------------------------------------------------------------

/// Opens a store file in place, or, when `live` names a scratch directory
/// because a server holds the file, a byte copy of it there.
pub fn open_store(path: &Path, live: Option<&Path>) -> brain_metadata::MetadataDb {
    match live {
        None => brain_metadata::MetadataDb::open(path).expect("open store file"),
        Some(scratch) => open_copy(path, scratch).expect("a copy of an idle store opens"),
    }
}

/// The namespace's storage paths on shard 0. `live` is a scratch directory
/// when a server is running over `data_dir`.
pub fn namespace_paths(
    data_dir: &Path,
    namespace: &str,
    live: Option<&Path>,
) -> brain_storage::NamespacePaths {
    let shard_root = data_dir.join("0");
    let shard_db = open_store(&shard_root.join("metadata.redb"), live);
    let id = {
        let rtxn = shard_db.read_txn().expect("read namespace registry");
        brain_metadata::namespace::namespace_lookup_by_name(&rtxn, namespace)
            .expect("lookup namespace")
            .expect("namespace exists")
    };
    drop(shard_db);
    let entry = brain_storage::load_catalog(&shard_root)
        .expect("load namespace catalog")
        .into_iter()
        .find(|entry| entry.id == id.raw())
        .expect("namespace has a durable address");
    brain_storage::NamespacePaths::at(&shard_root, entry.uuid)
}

/// The space's active generation and its records file. `live` is a scratch
/// directory when a server is running over `data_dir`.
pub fn active_records(
    data_dir: &Path,
    space: Space,
    live: Option<&Path>,
) -> (brain_storage::SpaceIdentity, PathBuf) {
    let paths = namespace_paths(data_dir, space.namespace, live);
    let control = open_store(&paths.metadata_db(), live);
    let placements =
        brain_metadata::SpacePlacements::new(control.db(), paths.uuid(), std::num::NonZeroU64::MIN)
            .expect("open space placements");
    let placement = placements
        .lookup(brain_core::SpaceId::from(space.id()))
        .expect("read placement")
        .expect("the space has a placement");
    let identity = placement.intent().identity();
    let generation =
        brain_storage::SpaceGenerationPaths::new(&data_dir.join("0"), &paths, identity)
            .expect("derive generation paths");
    let records = generation.records();
    assert!(records.is_file(), "generation records exist: {records:?}");
    (identity, records)
}

/// The cosine the keyword fixture gives two texts that share no keyword.
pub const ORTHOGONAL: f32 = 0.0;

/// Stores in each of `spaces`' active generations warm memory-text and
/// entity-name calibrations of `model`, measured over many arbitrary pairs
/// all at `cosine`: a pair the space embeds closer is related, and the few
/// pairs a test's own writes add almost never move the bar. The server that
/// owns `data_dir` must be stopped.
pub fn calibrate(data_dir: &Path, spaces: &[Space], model: [u8; 16], cosine: f32) {
    use brain_core::similarity_calibration::{pair_draw, SimilarityPopulation, SAMPLE};
    let samples: Vec<_> = (0..(SAMPLE * 1024) as u32)
        .map(|index| brain_metadata::PairSample::new(cosine, pair_draw([1; 16], [2; 16], index)))
        .collect();
    for space in spaces {
        let (_, records) = active_records(data_dir, *space, None);
        let db = brain_metadata::MetadataDb::open(&records).expect("open generation records");
        let txn = db.write_txn().expect("calibration write");
        for population in [
            SimilarityPopulation::MemoryText,
            SimilarityPopulation::EntityName,
        ] {
            brain_metadata::observe_calibration(&txn, model, population, &samples)
                .expect("store calibration");
        }
        txn.commit().expect("commit calibration");
    }
}

/// The namespace's control store, which holds its spaces' work hints.
pub fn control_store(data_dir: &Path, namespace: &str, live: Option<&Path>) -> PathBuf {
    namespace_paths(data_dir, namespace, live).metadata_db()
}

/// A store file opened from a byte copy under `scratch`, so a running
/// server's file is read without contending for it. `None` when the copy
/// caught a commit midway and does not open.
pub fn open_copy(path: &Path, scratch: &Path) -> Option<brain_metadata::MetadataDb> {
    let copy = scratch.join(format!("copy-{}.redb", uuid::Uuid::now_v7().as_simple()));
    std::fs::copy(path, &copy).expect("copy store file");
    brain_metadata::MetadataDb::open(&copy).ok()
}

/// The other memories `memory` has a stored `kind` edge to.
pub fn edges_from(
    db: &brain_metadata::MetadataDb,
    memory: u128,
    kind: brain_core::EdgeKind,
) -> Vec<u128> {
    let txn = db.read_txn().expect("read generation records");
    let page = brain_metadata::tables::edge::list_memory_edges_from(
        &txn,
        brain_core::MemoryId::from_raw(memory),
        Some(kind),
        0,
    )
    .expect("list memory edges");
    let mut to: Vec<u128> = page.rows.iter().map(|(_, to, _)| to.raw()).collect();
    to.sort_unstable();
    to
}

/// Every stored memory edge of the generation: `(from, kind, to)`.
pub fn all_memory_edges(
    db: &brain_metadata::MetadataDb,
    memories: &[u128],
) -> Vec<(u128, u8, u128)> {
    let txn = db.read_txn().expect("read generation records");
    let mut out = Vec::new();
    for memory in memories {
        let page = brain_metadata::tables::edge::list_memory_edges_from(
            &txn,
            brain_core::MemoryId::from_raw(*memory),
            None,
            0,
        )
        .expect("list memory edges");
        out.extend(
            page.rows
                .iter()
                .map(|(kind, to, _)| (*memory, *kind as u8, to.raw())),
        );
    }
    out.sort_unstable();
    out
}

/// Rows of the generation table named `name`, zero when it was never made.
pub fn table_rows(db: &brain_metadata::MetadataDb, name: &str) -> u64 {
    let txn = db.read_txn().expect("read generation records");
    let Some(handle) = txn
        .list_tables()
        .expect("list tables")
        .find(|handle| redb::TableHandle::name(handle) == name)
    else {
        return 0;
    };
    txn.open_untyped_table(handle)
        .expect("open table")
        .len()
        .expect("count rows")
}

/// Memories queued for links.
pub fn link_queue_len(db: &brain_metadata::MetadataDb) -> u64 {
    table_rows(db, "__space_link_queue")
}

/// Memories queued for extraction.
pub fn extraction_queue_len(db: &brain_metadata::MetadataDb) -> u64 {
    let txn = db.read_txn().expect("read generation records");
    match txn.open_table(brain_metadata::tables::extraction_queue::EXTRACTION_QUEUE_TABLE) {
        Ok(table) => table.len().expect("count queue rows"),
        Err(redb::TableError::TableDoesNotExist(_)) => 0,
        Err(error) => panic!("open extraction queue: {error}"),
    }
}

/// Entities queued for a vector.
pub fn embed_queue_len(db: &brain_metadata::MetadataDb) -> u64 {
    table_rows(db, "__space_entity_embed_queue")
}

/// Entities holding a stored vector.
pub fn entity_vectors(db: &brain_metadata::MetadataDb) -> u64 {
    table_rows(db, "__space_entity_vectors")
}

/// Whether `space`'s `kind` work hint is set in a namespace control store.
pub fn hint_pending(
    control: &brain_metadata::MetadataDb,
    space: Space,
    kind: brain_metadata::SpaceWork,
) -> bool {
    let txn = control.read_txn().expect("read control store");
    brain_metadata::work_pending_get(&txn, brain_core::SpaceId::from(space.id()))
        .expect("read work hint")
        .is_some_and(|hint| hint.is_pending(kind))
}

/// Polls byte copies of `namespace`'s control store under `scratch` until
/// the `kind` hint of the space `space` names is clear. A write marks the
/// hint durably before its record reaches the WAL, and a worker clears it only
/// once it finds the space's queue empty after every record it committed
/// applied: from then on that worker writes nothing more to the space.
pub async fn wait_hint_cleared(
    data_dir: &Path,
    namespace: &str,
    space: [u8; 16],
    kind: brain_metadata::SpaceWork,
    scratch: &Path,
) {
    let control = control_store(data_dir, namespace, Some(scratch));
    let started = Instant::now();
    loop {
        let pending = open_copy(&control, scratch).map(|db| {
            let txn = db.read_txn().expect("read control store");
            brain_metadata::work_pending_get(&txn, brain_core::SpaceId::from(space))
                .expect("read work hint")
                .is_some_and(|hint| hint.is_pending(kind))
        });
        if pending == Some(false) {
            return;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the {kind:?} hint of space {space:02x?} never cleared"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// The post-ack work an ENCODE leaves that logs space records of its own:
/// its derivation, and its links or (when it embeds later) its embedding.
pub const ENCODE_FOLLOW_UP_WORK: [brain_metadata::SpaceWork; 3] = [
    brain_metadata::SpaceWork::Derivation,
    brain_metadata::SpaceWork::Links,
    brain_metadata::SpaceWork::MemoryVectors,
];

/// Wait until every space in `spaces` has no [`ENCODE_FOLLOW_UP_WORK`] left,
/// so a server booted on `data_dir` next logs no record of that work before
/// the request it is given.
pub async fn wait_encode_follow_ups_settled(
    data_dir: &Path,
    namespace: &str,
    spaces: &[[u8; 16]],
    scratch: &Path,
) {
    for space in spaces {
        for kind in ENCODE_FOLLOW_UP_WORK {
            wait_hint_cleared(data_dir, namespace, *space, kind, scratch).await;
        }
    }
}

/// The kind of the WAL record a post-sync crash child synced and never
/// applied: the record at the LSN its `marker` names, which is the last
/// record of the shard's log.
pub fn held_record_kind(data_dir: &Path, marker: &Path) -> WalRecordKind {
    let held: u64 = std::fs::read_to_string(marker)
        .expect("read post-sync marker")
        .trim()
        .parse()
        .expect("synced WAL position");
    let shard = data_dir.join("0");
    let shard_uuid = std::fs::read(shard.join("shard.uuid"))
        .expect("read shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    let last = brain_storage::wal::WalReader::open(shard.join("wal"), shard_uuid)
        .expect("open WAL")
        .map(|record| record.expect("decode WAL record"))
        .last()
        .expect("the crash child synced a record");
    assert_eq!(last.lsn.raw(), held, "no record follows the held one");
    last.kind
}

/// The shard's WAL records of `kind`, by the batch id their payload names.
pub fn wal_batches(data_dir: &Path, kind: WalRecordKind) -> BTreeMap<[u8; 16], usize> {
    let shard = data_dir.join("0");
    let shard_uuid = std::fs::read(shard.join("shard.uuid"))
        .expect("read shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    let mut batches = BTreeMap::new();
    for record in brain_storage::wal::WalReader::open(shard.join("wal"), shard_uuid)
        .expect("open WAL")
        .map(|record| record.expect("decode WAL record"))
        .filter(|record| record.kind == kind)
    {
        let batch = match kind {
            WalRecordKind::SpaceLink => {
                brain_storage::wal::payload::SpaceLinkPayload::decode(&record.payload)
                    .expect("decode link payload")
                    .batch()
            }
            WalRecordKind::SpaceEntityVectors => {
                brain_storage::wal::payload::SpaceEntityVectorsPayload::decode(&record.payload)
                    .expect("decode entity vectors payload")
                    .batch()
            }
            other => panic!("no batch id in {other:?} records"),
        };
        *batches.entry(batch).or_insert(0) += 1;
    }
    batches
}
