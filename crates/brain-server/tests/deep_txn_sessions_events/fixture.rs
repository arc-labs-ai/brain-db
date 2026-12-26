//! The node every test drives: one data directory, the real-keystore server
//! running over it, the wire calls of transactions, sessions and memories,
//! and a SUBSCRIBE reader with bounded waits.
//!
//! An unclean stop runs a named scenario in a child process of this test
//! binary ([`crate::crash::child`]) which is killed once the scenario has
//! written what it was answered, so the next boot recovers from the
//! write-ahead log alone.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use brain_embed::Dispatcher;
use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::*;
use tempfile::TempDir;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

use crate::config;
use crate::support_derived::{read_one_frame, Client, Space, FLAG_EOS};
use crate::support_harness::{self, Server};

pub const SPACE: Space = Space::new("deep_txn_events", "ledger");
pub const OTHER: Space = Space::new("deep_txn_events", "annex");
pub const SUBJECT: &str = "keeper";
/// How long a feed must stay silent before a reader takes it as drained.
pub const QUIET: Duration = Duration::from_millis(1500);

const CHILD_DIR: &str = "BRAIN_DEEP_TXN_EVENTS_DIR";
const CHILD_SCENARIO: &str = "BRAIN_DEEP_TXN_EVENTS_SCENARIO";
const CHILD_MARKER: &str = "deep-txn-events-acknowledged";

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

async fn boot(data: &Path, dispatcher: Arc<dyn Dispatcher>) -> Server {
    support_harness::start_with_real_keystore_from_config(
        data,
        dispatcher,
        |config: &mut config::Config| {
            config.workers.extractor.drain_per_cycle = 0;
            config.workers.auto_edge.enabled = false;
            config.workers.temporal_edge.enabled = false;
        },
    )
    .await
}

/// The servers of this binary share one process. A test that needs the
/// process to itself takes this exclusively; every other node shares it.
static TURN: std::sync::LazyLock<Arc<tokio::sync::RwLock<()>>> =
    std::sync::LazyLock::new(|| Arc::new(tokio::sync::RwLock::new(())));

/// A node's hold on [`TURN`] for its whole life.
enum Turn {
    Shared(#[allow(dead_code)] tokio::sync::OwnedRwLockReadGuard<()>),
    Alone(#[allow(dead_code)] tokio::sync::OwnedRwLockWriteGuard<()>),
}

/// One data directory and the server running over it, when one is.
pub struct Node {
    dir: TempDir,
    dispatcher: Arc<dyn Dispatcher>,
    server: Option<Server>,
    _turn: Turn,
}

impl Node {
    /// Boot on an empty directory with the zero-vector embedder and create
    /// [`SPACE`] with extraction off.
    pub async fn start() -> Self {
        Self::start_with(support_harness::stub_dispatcher()).await
    }

    /// [`Node::start`] with no other node of this binary running beside it.
    pub async fn start_alone() -> Self {
        let turn = Turn::Alone(TURN.clone().write_owned().await);
        Self::start_in_turn(support_harness::stub_dispatcher(), turn).await
    }

    pub async fn start_with(dispatcher: Arc<dyn Dispatcher>) -> Self {
        let turn = Turn::Shared(TURN.clone().read_owned().await);
        Self::start_in_turn(dispatcher, turn).await
    }

    async fn start_in_turn(dispatcher: Arc<dyn Dispatcher>, turn: Turn) -> Self {
        let mut node = Self {
            dir: tempfile::tempdir().expect("data directory"),
            dispatcher,
            server: None,
            _turn: turn,
        };
        node.boot().await;
        node.create(SPACE).await;
        node
    }

    async fn boot(&mut self) {
        assert!(self.server.is_none(), "one server per directory");
        self.server = Some(boot(self.dir.path(), self.dispatcher.clone()).await);
    }

    pub fn server(&self) -> &Server {
        self.server.as_ref().expect("a server is running")
    }

    /// A new service-principal connection that may act in this namespace.
    pub async fn client(&self) -> Client {
        Client::connect(self.server(), &[SPACE.namespace]).await
    }

    pub async fn create(&self, space: Space) {
        self.client()
            .await
            .create_space_extracting(space, SUBJECT, ExtractionMode::Disabled)
            .await;
    }

    pub async fn stop(&mut self) {
        if let Some(server) = self.server.take() {
            server.stop().await;
        }
    }

    pub async fn reopen_clean(&mut self) {
        self.stop().await;
        self.boot().await;
    }

    /// Stop cleanly, run `scenario` in a child server over the same
    /// directory, kill it once the scenario wrote what it was answered, then
    /// boot again: the boot recovers the scenario from the write-ahead log.
    pub async fn killed_after(&mut self, scenario: &str) -> Marker {
        self.stop().await;
        let written = run_child(self.dir.path(), scenario).await;
        self.boot().await;
        written
    }

    pub async fn finish(mut self) {
        self.stop().await;
    }
}

// ---------------------------------------------------------------------------
// The killed child
// ---------------------------------------------------------------------------

/// What a killed child wrote before it was killed: one `key value` line per
/// fact, a key repeating for a list.
#[derive(Clone, Debug, Default)]
pub struct Marker {
    lines: Vec<(String, String)>,
}

impl Marker {
    pub fn put(&mut self, key: &str, value: impl std::fmt::Display) {
        let value = value.to_string();
        assert!(!value.contains('\n'), "one line per fact: {value:?}");
        self.lines.push((key.to_owned(), value));
    }

    pub fn all(&self, key: &str) -> Vec<&str> {
        self.lines
            .iter()
            .filter(|(at, _)| at == key)
            .map(|(_, value)| value.as_str())
            .collect()
    }

    pub fn one(&self, key: &str) -> &str {
        let values = self.all(key);
        assert_eq!(values.len(), 1, "one {key} in {self:?}");
        values[0]
    }

    pub fn u128(&self, key: &str) -> u128 {
        self.one(key).parse().expect("a number")
    }

    fn render(&self) -> String {
        self.lines
            .iter()
            .map(|(key, value)| format!("{key} {value}\n"))
            .collect()
    }

    fn parse(written: &str) -> Self {
        let lines = written
            .lines()
            .map(|line| {
                let (key, value) = line.split_once(' ').unwrap_or((line, ""));
                (key.to_owned(), value.to_owned())
            })
            .collect();
        Self { lines }
    }
}

/// Beside the data directory, never inside it: the server owns that tree.
fn marker_path(data: &Path) -> PathBuf {
    let name = data.file_name().expect("a named data directory");
    data.with_file_name(format!("{}-{CHILD_MARKER}", name.to_string_lossy()))
}

struct ChildProcess(std::process::Child);

impl Drop for ChildProcess {
    fn drop(&mut self) {
        if let Ok(None) = self.0.try_wait() {
            if let Err(error) = self.0.kill() {
                eprintln!("deep txn child cleanup: {error}");
            }
            if let Err(error) = self.0.wait() {
                eprintln!("deep txn child reap: {error}");
            }
        }
    }
}

async fn run_child(data: &Path, scenario: &str) -> Marker {
    let marker = marker_path(data);
    let _ = std::fs::remove_file(&marker);
    let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
    command
        .args(["--exact", "crash::child", "--nocapture", "--test-threads=1"])
        .env(CHILD_DIR, data)
        .env(CHILD_SCENARIO, scenario);
    let mut child = ChildProcess(command.spawn().expect("start the child server"));
    tokio::time::timeout(Duration::from_secs(180), async {
        while !marker.exists() {
            assert!(
                child.0.try_wait().expect("poll child").is_none(),
                "the child server exited before acknowledging {scenario}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the child acknowledges its scenario");
    let written = std::fs::read_to_string(&marker).expect("read the child's acknowledgement");
    child.0.kill().expect("kill the child server");
    assert!(!child.0.wait().expect("reap the child").success());
    std::fs::remove_file(&marker).expect("remove the acknowledgement");
    Marker::parse(&written)
}

/// The child side of [`Node::killed_after`]: boot over the parent's
/// directory, run the scenario, write what it was answered, then wait to be
/// killed. Returns at once when the parent did not start this process.
pub async fn child_main() {
    let Some(data) = std::env::var_os(CHILD_DIR) else {
        return;
    };
    let data = PathBuf::from(data);
    let scenario = std::env::var(CHILD_SCENARIO).expect("a scenario name");
    let server = boot(&data, support_harness::stub_dispatcher()).await;
    let written = match scenario.as_str() {
        crate::txn::EMPTY_COMMIT => crate::txn::empty_commit_scenario(&server).await,
        crate::txn::OPEN_TXN => crate::txn::open_txn_scenario(&server).await,
        crate::events::JOURNAL_CURSOR => crate::events::journal_cursor_scenario(&server).await,
        crate::session::SESSION_COUNTS => crate::session::session_counts_scenario(&server).await,
        other => panic!("unknown scenario {other:?}"),
    };
    let marker = marker_path(&data);
    let staged = marker.with_extension("partial");
    std::fs::write(&staged, written.render()).expect("stage the acknowledgement");
    std::fs::rename(&staged, &marker).expect("publish the acknowledgement");
    std::future::pending::<()>().await;
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

/// The refusal a request answered; panics on any success.
pub fn refusal(response: ResponseBody) -> ErrorResponse {
    match response {
        ResponseBody::Error(error) => error,
        other => panic!("expected a refusal: {other:?}"),
    }
}

pub fn encode_req(space: Space, session: u64, text: &str, txn: Option<[u8; 16]>) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: session,
        txn_id: txn,
        source_context: None,
        act_as: space.act_as(SUBJECT),
        wait: WaitMode::Ack,
        allow_duplicates: false,
    })
}

pub fn recall_req(space: Space, cue: &str, txn: Option<[u8; 16]>) -> RequestBody {
    RequestBody::Recall(RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 50,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: MemoryListStateWire::Current,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        txn_id: txn,
        act_as: space.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    })
}

pub fn txn_id() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
}

pub async fn encode(
    client: &mut Client,
    space: Space,
    session: u64,
    text: &str,
    txn: Option<[u8; 16]>,
) -> Result<EncodeResponse, ErrorResponse> {
    match client
        .call_admitted(encode_req(space, session, text, txn))
        .await
    {
        (_, ResponseBody::Encode(encoded)) => Ok(encoded),
        (_, other) => Err(refusal(other)),
    }
}

/// An ENCODE that must be admitted; its memory id.
pub async fn write(client: &mut Client, space: Space, session: u64, text: &str) -> EncodeResponse {
    encode(client, space, session, text, None)
        .await
        .unwrap_or_else(|error| panic!("ENCODE {text:?}: {error:?}"))
}

pub async fn begin(client: &mut Client, txn: [u8; 16]) -> Result<TxnBeginResponse, ErrorResponse> {
    match client
        .call_admitted(RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: txn,
            timeout_seconds: 30,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::TxnBegin(begun)) => Ok(begun),
        (_, other) => Err(refusal(other)),
    }
}

pub async fn commit(
    client: &mut Client,
    txn: [u8; 16],
) -> Result<TxnCommitResponse, ErrorResponse> {
    commit_as(client, txn, SPACE).await
}

pub async fn commit_as(
    client: &mut Client,
    txn: [u8; 16],
    space: Space,
) -> Result<TxnCommitResponse, ErrorResponse> {
    send_commit(client, txn, space.act_as(SUBJECT)).await
}

pub async fn commit_undelegated(
    client: &mut Client,
    txn: [u8; 16],
) -> Result<TxnCommitResponse, ErrorResponse> {
    send_commit(client, txn, None).await
}

async fn send_commit(
    client: &mut Client,
    txn_id: [u8; 16],
    act_as: Option<ActAs>,
) -> Result<TxnCommitResponse, ErrorResponse> {
    match client
        .call_admitted(RequestBody::TxnCommit(TxnCommitRequest { txn_id, act_as }))
        .await
    {
        (_, ResponseBody::TxnCommit(committed)) => Ok(committed),
        (_, other) => Err(refusal(other)),
    }
}

pub async fn abort(client: &mut Client, txn: [u8; 16]) -> Result<TxnAbortResponse, ErrorResponse> {
    match client
        .call_admitted(RequestBody::TxnAbort(TxnAbortRequest {
            txn_id: txn,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::TxnAbort(aborted)) => Ok(aborted),
        (_, other) => Err(refusal(other)),
    }
}

pub async fn forget(
    client: &mut Client,
    space: Space,
    memory: u128,
    mode: ForgetMode,
    txn: Option<[u8; 16]>,
) -> Result<ForgetResponse, ErrorResponse> {
    match client
        .call_admitted(RequestBody::Forget(ForgetRequest {
            memory_id: memory,
            mode,
            txn_id: txn,
            act_as: space.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::Forget(forgotten)) => Ok(forgotten),
        (_, other) => Err(refusal(other)),
    }
}

pub async fn link(
    client: &mut Client,
    source: u128,
    target: u128,
    txn: Option<[u8; 16]>,
) -> Result<LinkResponse, ErrorResponse> {
    match client
        .call_admitted(RequestBody::Link(
            brain_protocol::envelope::request::LinkRequest {
                source,
                target,
                kind: brain_protocol::envelope::request::EdgeKindWire::References,
                weight: 1.0,
                txn_id: txn,
                act_as: SPACE.act_as(SUBJECT),
            },
        ))
        .await
    {
        (_, ResponseBody::Link(linked)) => Ok(linked),
        (_, other) => Err(refusal(other)),
    }
}

pub async fn supersede(
    client: &mut Client,
    memory: u128,
    session: u64,
    text: &str,
) -> MemorySupersedeResponse {
    match client
        .call_admitted(RequestBody::MemorySupersede(MemorySupersedeRequest {
            memory_id: memory,
            text: text.into(),
            session_id: session,
            source_context: Some(support_harness::creator_context(SUBJECT, text)),
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::MemorySupersede(answer)) => answer,
        (_, other) => panic!("MEMORY_SUPERSEDE {memory}: {other:?}"),
    }
}

pub async fn restore(client: &mut Client, memory: u128) -> RestoreResponse {
    match client
        .call_admitted(RequestBody::Restore(RestoreRequest {
            memory_id: memory,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::Restore(answer)) => answer,
        (_, other) => panic!("RESTORE {memory}: {other:?}"),
    }
}

pub async fn get(
    client: &mut Client,
    space: Space,
    memory: u128,
) -> Result<MemoryGetResponse, ErrorResponse> {
    match client
        .call(RequestBody::MemoryGet(MemoryGetRequest {
            memory_id: memory,
            act_as: space.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::MemoryGet(row)) => {
            assert_eq!(row.memory.memory_id, memory);
            Ok(row)
        }
        (_, other) => Err(refusal(other)),
    }
}

/// MEMORY_GET of a memory that must not exist.
pub async fn assert_absent(client: &mut Client, space: Space, memory: u128) {
    let error = get(client, space, memory)
        .await
        .err()
        .unwrap_or_else(|| panic!("memory {memory} must not exist"));
    assert_eq!(error.code, ErrorCodeWire::MemoryNotFound, "{error:?}");
}

/// The space's `memory_count` as SPACE_LIST reports it.
pub async fn memory_count(client: &mut Client, space: Space) -> u64 {
    match client
        .call(RequestBody::SpaceList(SpaceListRequest {
            limit: 10,
            cursor: Vec::new(),
            spaces: vec![space.name.to_owned()],
            act_as: space.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::SpaceList(listed)) => {
            assert_eq!(listed.spaces.len(), 1, "{listed:?}");
            listed.spaces[0].memory_count
        }
        (_, other) => panic!("SPACE_LIST: {other:?}"),
    }
}

/// Every row MEMORY_LIST pages out for `state`, optionally of one session.
pub async fn list(
    client: &mut Client,
    state: MemoryListStateWire,
    session: Option<u64>,
) -> Vec<MemoryListItem> {
    let mut request = MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Asc,
        limit: 50,
        cursor: Vec::new(),
        kinds: Vec::new(),
        q: None,
        state,
        pipeline: None,
        speaker: None,
        entity: None,
        session,
        ids: Vec::new(),
        ingested_from: None,
        ingested_to: None,
        act_as: SPACE.act_as(SUBJECT),
    };
    let mut items = Vec::new();
    for _ in 0..64 {
        let (_, response) = client.call(RequestBody::MemoryList(request.clone())).await;
        let ResponseBody::MemoryList(page) = response else {
            panic!("MEMORY_LIST {state:?}: {response:?}");
        };
        items.extend(page.items);
        if page.next_cursor.is_empty() {
            return items;
        }
        request.cursor = page.next_cursor;
    }
    panic!("MEMORY_LIST {state:?} did not exhaust");
}

pub async fn session_create(
    client: &mut Client,
    session: u64,
    title: &str,
) -> SessionCreateResponse {
    match client
        .call_admitted(RequestBody::SessionCreate(SessionCreateRequest {
            session_id: session,
            title: Some(title.to_owned()),
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::SessionCreate(created)) => created,
        (_, other) => panic!("SESSION_CREATE {session}: {other:?}"),
    }
}

pub async fn session_get(client: &mut Client, session: u64) -> Option<SessionView> {
    match client
        .call(RequestBody::SessionGet(SessionGetRequest {
            session_id: session,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::SessionGet(view)) => {
            assert_eq!(view.session_id, session);
            Some(view)
        }
        (_, ResponseBody::Error(error)) => {
            assert_eq!(error.category, ErrorCategoryWire::NotFound, "{error:?}");
            None
        }
        (_, other) => panic!("SESSION_GET {session}: {other:?}"),
    }
}

/// Every session SESSION_LIST pages out.
pub async fn session_list(client: &mut Client) -> Vec<SessionView> {
    let mut cursor = Vec::new();
    let mut sessions = Vec::new();
    for _ in 0..64 {
        let (_, response) = client
            .call(RequestBody::SessionList(SessionListRequest {
                limit: 50,
                cursor: cursor.clone(),
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        let ResponseBody::SessionList(page) = response else {
            panic!("SESSION_LIST: {response:?}");
        };
        sessions.extend(page.sessions);
        if page.next_cursor.is_empty() {
            return sessions;
        }
        cursor = page.next_cursor;
    }
    panic!("SESSION_LIST did not exhaust");
}

pub async fn session_delete(
    client: &mut Client,
    session: u64,
    hard: bool,
) -> SessionDeleteResponse {
    match client
        .call_admitted(RequestBody::SessionDelete(SessionDeleteRequest {
            session_id: session,
            hard,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::SessionDelete(deleted)) => deleted,
        (_, other) => panic!("SESSION_DELETE {session}: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// SUBSCRIBE
// ---------------------------------------------------------------------------

/// One frame a subscription delivered.
#[derive(Clone, Debug)]
pub enum Seen {
    Event(Box<SubscriptionEvent>),
    /// The stream ended with an error frame.
    Refused(ErrorResponse),
    /// The stream ended with its final EOS.
    Ended,
}

pub fn no_filter() -> SubscriptionFilter {
    SubscriptionFilter {
        session_filter: None,
        kinds: None,
        similar_to: None,
        spaces: None,
        memory_ids: None,
    }
}

/// A subscription to `space`'s feeds, acting for its subscriber. A filter
/// naming no spaces names the subscriber's own: the wire admits a filter only
/// when its space list is exactly the effective space.
pub fn subscribe_req(
    space: Space,
    mut filter: SubscriptionFilter,
    include_history: bool,
    from_cursor: Option<SubscriptionCursor>,
) -> SubscribeRequest {
    filter.spaces.get_or_insert_with(|| vec![space.id()]);
    SubscribeRequest {
        filter,
        include_history,
        from_cursor,
        max_inflight: 1000,
        act_as: space.act_as("subscriber"),
    }
}

async fn send_frame(stream: &mut TcpStream, frame: Frame) {
    stream.write_all(&frame.encode()).await.expect("send");
    stream.flush().await.expect("flush");
}

/// HELLO and AUTH as a service principal that may act in [`SPACE`]'s
/// namespace.
pub async fn handshake(server: &Server, stream: &mut TcpStream) {
    let token = server.mint_with_may_act(
        "deep-subscriber",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE,
        vec![SPACE.namespace.to_owned()],
    );
    send_frame(
        stream,
        Frame::new(
            Opcode::Hello.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Hello(HelloPayload {
                client_id: "deep-txn-events".into(),
                protocol_version: brain_protocol::PROTOCOL_VERSION,
                capabilities: HelloCapabilities { streaming: true },
            })
            .encode(),
        ),
    )
    .await;
    let welcome = read_one_frame(stream).await;
    assert_eq!(welcome.header.opcode_u16(), Opcode::Welcome.as_u16());
    send_frame(
        stream,
        Frame::new(
            Opcode::Auth.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Auth(AuthPayload {
                method: AuthMethod::Token,
                credentials: AuthCredentials::Token(token),
            })
            .encode(),
        ),
    )
    .await;
    let auth_ok = read_one_frame(stream).await;
    assert_eq!(auth_ok.header.opcode_u16(), Opcode::AuthOk.as_u16());
}

/// One SUBSCRIBE stream, read with bounded waits.
pub struct Feed {
    stream: TcpStream,
    stream_id: u32,
    ended: bool,
}

impl Feed {
    /// Open `request` on a new connection; the refusal when the server
    /// refuses it before its opening frame.
    pub async fn open(server: &Server, request: SubscribeRequest) -> Result<Self, ErrorResponse> {
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect subscriber");
        handshake(server, &mut stream).await;
        Self::open_on(stream, request).await
    }

    /// Open `request` on an authenticated connection.
    pub async fn open_on(
        mut stream: TcpStream,
        request: SubscribeRequest,
    ) -> Result<Self, ErrorResponse> {
        let stream_id = 1;
        send_frame(
            &mut stream,
            Frame::new(
                Opcode::SubscribeReq.as_u16(),
                FLAG_EOS,
                stream_id,
                support_harness::operation_payload(&RequestBody::Subscribe(request), None),
            ),
        )
        .await;
        let opening = tokio::time::timeout(Duration::from_secs(5), read_one_frame(&mut stream))
            .await
            .expect("the subscription answers within five seconds");
        if support_harness::is_subscription_opener(&opening) {
            return Ok(Self {
                stream,
                stream_id,
                ended: false,
            });
        }
        assert_eq!(
            opening.header.opcode_u16(),
            Opcode::Error.as_u16(),
            "a subscription opens or is refused: {opening:?}"
        );
        Err(error_of(&opening))
    }

    /// The next frame within `within`, or `None` when none arrived.
    pub async fn next(&mut self, within: Duration) -> Option<Seen> {
        if self.ended {
            return None;
        }
        let frame = tokio::time::timeout(within, read_one_frame(&mut self.stream))
            .await
            .ok()?;
        assert_eq!(frame.header.stream_id_u32(), self.stream_id, "{frame:?}");
        let opcode = frame.header.opcode_u16();
        if opcode == Opcode::Error.as_u16() {
            // After the opener delivered the receipt, every frame of the
            // stream carries only its body, the terminal ERROR included.
            self.ended = true;
            return match ResponseBody::decode(Opcode::Error, &frame.payload) {
                Ok(ResponseBody::Error(error)) => Some(Seen::Refused(error)),
                other => panic!("undecodable terminal error frame: {other:?}"),
            };
        }
        assert_eq!(opcode, Opcode::SubscribeEvent.as_u16(), "{frame:?}");
        if frame.header.flags_u8() & FLAG_EOS != 0 {
            self.ended = true;
            return Some(Seen::Ended);
        }
        match ResponseBody::decode(Opcode::SubscribeEvent, &frame.payload) {
            Ok(ResponseBody::SubscribeEvent(event)) => Some(Seen::Event(Box::new(event))),
            other => panic!("undecodable subscription event: {other:?}"),
        }
    }

    /// Every frame until the feed stays silent for [`QUIET`] or ends.
    pub async fn drain(&mut self) -> Vec<Seen> {
        let started = tokio::time::Instant::now();
        let mut seen = Vec::new();
        while let Some(frame) = self.next(QUIET).await {
            seen.push(frame);
            assert!(
                started.elapsed() < Duration::from_secs(120),
                "the feed never went quiet: {} frames",
                seen.len()
            );
        }
        seen
    }
}

fn error_of(frame: &Frame) -> ErrorResponse {
    match ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(frame)) {
        Ok(ResponseBody::Error(error)) => error,
        other => panic!("undecodable error frame: {other:?}"),
    }
}

/// The journal events among `seen`, in delivery order. Panics on a lag
/// notice, a refusal or an end of stream.
pub fn journal_of(seen: &[Seen]) -> Vec<SubscriptionJournalEvent> {
    seen.iter()
        .filter_map(|frame| match frame {
            Seen::Event(event) => event.journal.as_deref().cloned(),
            other => panic!("the feed ended: {other:?}"),
        })
        .inspect(|event| {
            assert!(
                !matches!(event, SubscriptionJournalEvent::Lagged(_)),
                "the journal lagged: {event:?}"
            );
        })
        .collect()
}

/// The business events among `seen`, in delivery order.
pub fn business_of(seen: &[Seen]) -> Vec<SubscriptionEvent> {
    seen.iter()
        .filter_map(|frame| match frame {
            Seen::Event(event) if event.journal.is_none() => Some((**event).clone()),
            _ => None,
        })
        .collect()
}

pub fn cursor_of(event: &SubscriptionJournalEvent) -> SubscriptionCursor {
    match event {
        SubscriptionJournalEvent::Lifecycle(event) => event.cursor,
        SubscriptionJournalEvent::Superseded(event) => event.cursor,
        SubscriptionJournalEvent::Forgotten(event) => event.cursor,
        SubscriptionJournalEvent::Restored(event) => event.cursor,
        SubscriptionJournalEvent::Lagged(event) => event.cursor,
        SubscriptionJournalEvent::LiveLagged(event) => event.cursor,
    }
}

/// The memory a journal event names, when it names one.
pub fn memory_of(event: &SubscriptionJournalEvent) -> Option<u128> {
    match event {
        SubscriptionJournalEvent::Lifecycle(event) => event.memory_id,
        SubscriptionJournalEvent::Superseded(event) => Some(event.memory_id),
        SubscriptionJournalEvent::Forgotten(event) => Some(event.memory_id),
        SubscriptionJournalEvent::Restored(event) => Some(event.memory_id),
        SubscriptionJournalEvent::Lagged(_) => None,
        SubscriptionJournalEvent::LiveLagged(_) => None,
    }
}

/// Every journal event of a feed that names `memory`.
pub fn naming(events: &[SubscriptionJournalEvent], memory: u128) -> Vec<SubscriptionJournalEvent> {
    events
        .iter()
        .filter(|event| memory_of(event) == Some(memory))
        .cloned()
        .collect()
}

/// The space's whole retained journal, replayed from position 0 on a new
/// connection once every write has settled.
pub async fn journal(server: &Server, space: Space) -> Vec<SubscriptionJournalEvent> {
    Client::connect(server, &[space.namespace])
        .await
        .wait_settled(space, SUBJECT)
        .await;
    let mut feed = Feed::open(server, subscribe_req(space, no_filter(), true, None))
        .await
        .expect("a history subscription opens");
    journal_of(&feed.drain().await)
}

/// Positions run strictly upward with no gap.
pub fn assert_contiguous(events: &[SubscriptionJournalEvent]) {
    for pair in events.windows(2) {
        assert_eq!(
            cursor_of(&pair[1]).position,
            cursor_of(&pair[0]).position + 1,
            "journal positions are contiguous: {:?} then {:?}",
            pair[0],
            pair[1]
        );
    }
}
