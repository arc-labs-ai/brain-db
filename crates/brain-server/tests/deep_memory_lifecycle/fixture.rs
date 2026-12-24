//! The run every lifecycle test drives: one created space on a real-keystore
//! shard, the wire calls of each lifecycle step, a model of what each step
//! must leave behind, and the census that compares the two.
//!
//! A step runs against the server and against the [`Model`] together, and the
//! answers must agree. The census then reads the space back — MEMORY_LIST in
//! each lifecycle state and both directions, MEMORY_INSPECT and MEMORY_GET of
//! every memory, SPACE_LIST's `memory_count`, SESSION_GET of every session —
//! and holds it to the model and to the cross-read invariants:
//!
//! - no memory is listed twice, and a page's `total` equals the rows listed;
//! - each row is listed under exactly the state the model gives it;
//! - rows run in timeline-key order `(ingested_at, memory_id)`, and keep the
//!   `ingested_at` their write answered across every reopen;
//! - `memory_count` equals the current rows plus the superseded rows.
//!
//! An unclean stop runs its steps in a child process of this test binary
//! ([`crate::crash::child`]) which is killed once they are acknowledged, so
//! the next boot recovers them from the write-ahead log.

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::*;
use brain_server::config;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::support_derived::{Client, Space};
use crate::support_harness::{self, Server};

pub const SPACE: Space = Space::new("deep_lifecycle", "ledger");
pub const SUBJECT: &str = "keeper";
pub const DEADLINE: Duration = Duration::from_secs(30);

const CHILD_DIR: &str = "BRAIN_DEEP_LIFECYCLE_DIR";
const CHILD_OPS: &str = "BRAIN_DEEP_LIFECYCLE_OPS";
const CHILD_IDS: &str = "BRAIN_DEEP_LIFECYCLE_IDS";
const CHILD_GRACE: &str = "BRAIN_DEEP_LIFECYCLE_GRACE";
const CHILD_MARKER: &str = "deep-lifecycle-acknowledged";
const OP_SEP: char = '\u{1f}';
const FIELD_SEP: char = '\u{1e}';

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

/// Server settings a run boots with, in every process it boots.
#[derive(Clone, Copy, Debug, Default)]
pub struct Knobs {
    /// `[memory] forget_grace` in seconds; `None` keeps the default window.
    pub grace_secs: Option<u64>,
    /// Slot reclamation cadence in seconds; `None` keeps the default.
    pub reclaim_every_secs: Option<u64>,
}

impl Knobs {
    pub fn grace(secs: u64) -> Self {
        Self {
            grace_secs: Some(secs),
            reclaim_every_secs: None,
        }
    }
}

async fn boot(data: &Path, knobs: Knobs) -> Server {
    support_harness::start_with_real_keystore_from_config(
        data,
        support_harness::stub_dispatcher(),
        move |config: &mut config::Config| {
            config.workers.extractor.drain_per_cycle = 0;
            config.workers.auto_edge.enabled = false;
            config.workers.temporal_edge.enabled = false;
            if let Some(secs) = knobs.grace_secs {
                config.memory =
                    toml::from_str(&format!("forget_grace = {secs}")).expect("memory section");
            }
            if let Some(secs) = knobs.reclaim_every_secs {
                config.workers.slot_reclamation_interval_sec = Some(secs);
            }
        },
    )
    .await
}

/// A POST to the admin plane, answered with its status code.
async fn admin_post(addr: SocketAddr, path: &str) -> u16 {
    let mut stream = TcpStream::connect(addr).await.expect("connect admin");
    let request = format!(
        "POST {path} HTTP/1.1\r\nhost: localhost\r\ncontent-type: application/json\r\n\
         authorization: Bearer test-admin-token\r\ncontent-length: 0\r\n\
         connection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).await.expect("send");
    stream.flush().await.expect("flush");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.expect("read");
    String::from_utf8_lossy(&buf)
        .lines()
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Steps and their answers
// ---------------------------------------------------------------------------

/// One lifecycle step. Memories are named by their index in creation order:
/// the n-th memory an ENCODE or SUPERSEDE brought into being is `n`.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Encode {
        text: String,
        session: u64,
    },
    Supersede {
        of: usize,
        text: String,
    },
    Forget {
        of: usize,
        mode: ForgetMode,
    },
    Restore {
        of: usize,
    },
    DeleteSession {
        session: u64,
        hard: bool,
    },
    /// A checkpoint: `CheckpointEnd` moves the log's recovery point past
    /// every record before it.
    Checkpoint,
}

pub fn encode(text: &str) -> Op {
    Op::Encode {
        text: text.into(),
        session: 0,
    }
}

pub fn encode_in(session: u64, text: &str) -> Op {
    Op::Encode {
        text: text.into(),
        session,
    }
}

pub fn supersede(of: usize, text: &str) -> Op {
    Op::Supersede {
        of,
        text: text.into(),
    }
}

pub fn soft(of: usize) -> Op {
    Op::Forget {
        of,
        mode: ForgetMode::Soft,
    }
}

pub fn hard(of: usize) -> Op {
    Op::Forget {
        of,
        mode: ForgetMode::Hard,
    }
}

pub fn restore(of: usize) -> Op {
    Op::Restore { of }
}

pub fn delete_session(session: u64, hard: bool) -> Op {
    Op::DeleteSession { session, hard }
}

impl Op {
    fn render(&self) -> String {
        let f = FIELD_SEP;
        match self {
            Self::Encode { text, session } => format!("E{f}{session}{f}{text}"),
            Self::Supersede { of, text } => format!("S{f}{of}{f}{text}"),
            Self::Forget { of, mode } => {
                format!("F{f}{of}{f}{}", u8::from(*mode == ForgetMode::Hard))
            }
            Self::Restore { of } => format!("R{f}{of}"),
            Self::DeleteSession { session, hard } => format!("D{f}{session}{f}{}", u8::from(*hard)),
            Self::Checkpoint => "C".into(),
        }
    }

    fn parse(rendered: &str) -> Self {
        let fields: Vec<&str> = rendered.split(FIELD_SEP).collect();
        let num = |i: usize| -> u64 { fields[i].parse().expect("numeric step field") };
        match fields[0] {
            "E" => Self::Encode {
                session: num(1),
                text: fields[2].into(),
            },
            "S" => Self::Supersede {
                of: num(1) as usize,
                text: fields[2].into(),
            },
            "F" => Self::Forget {
                of: num(1) as usize,
                mode: if num(2) == 1 {
                    ForgetMode::Hard
                } else {
                    ForgetMode::Soft
                },
            },
            "R" => Self::Restore {
                of: num(1) as usize,
            },
            "D" => Self::DeleteSession {
                session: num(1),
                hard: num(2) == 1,
            },
            "C" => Self::Checkpoint,
            other => panic!("unknown step {other:?}"),
        }
    }
}

fn render_ops(ops: &[Op]) -> String {
    ops.iter()
        .map(Op::render)
        .collect::<Vec<_>>()
        .join(&OP_SEP.to_string())
}

fn parse_ops(rendered: &str) -> Vec<Op> {
    if rendered.is_empty() {
        return Vec::new();
    }
    rendered.split(OP_SEP).map(Op::parse).collect()
}

/// Why a step was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NotFound,
    Lifecycle(MemoryLifecycleReason),
}

/// What a step answered, in model terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// A new memory came into being at this index.
    Stored(usize),
    /// The write collapsed into the memory at this index.
    Deduplicated(usize),
    Forgotten {
        already: bool,
    },
    Restored(RestoreOutcome),
    SessionDeleted {
        existed: bool,
        forgotten: u64,
    },
    Refused(Refusal),
    Checkpointed,
}

pub fn refusal_of(response: ResponseBody) -> Refusal {
    let ResponseBody::Error(error) = response else {
        panic!("expected a refusal: {response:?}");
    };
    match error.code {
        ErrorCodeWire::MemoryNotFound => Refusal::NotFound,
        ErrorCodeWire::TransactionConflict => Refusal::Lifecycle(
            error
                .details
                .and_then(|details| details.lifecycle_reason)
                .expect("a lifecycle conflict names its reason"),
        ),
        _ => panic!("unexpected refusal: {error:?}"),
    }
}

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

/// Where a memory stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Life {
    Current,
    Superseded(usize),
    Forgotten,
    HardForgotten,
}

#[derive(Clone, Debug)]
struct Memory {
    text: String,
    session: u64,
    /// Written under the SUBJECT creator (a supersede replacement), so its
    /// content identity is the creator plus the text, never the bare text.
    by_creator: bool,
    replaced_by: Option<usize>,
    forgotten: Option<ForgetMode>,
}

impl Memory {
    fn life(&self) -> Life {
        match (self.forgotten, self.replaced_by) {
            (Some(ForgetMode::Hard), _) => Life::HardForgotten,
            (Some(ForgetMode::Soft), _) => Life::Forgotten,
            (None, Some(by)) => Life::Superseded(by),
            (None, None) => Life::Current,
        }
    }

    fn live(&self) -> bool {
        self.forgotten.is_none()
    }
}

/// What every step must leave behind, inside the forget grace window.
#[derive(Clone, Debug, Default)]
pub struct Model {
    memories: Vec<Memory>,
    sessions: BTreeSet<u64>,
}

impl Model {
    pub fn len(&self) -> usize {
        self.memories.len()
    }

    pub fn life(&self, of: usize) -> Life {
        self.memories[of].life()
    }

    /// Current plus superseded: the rows `memory_count` counts.
    pub fn live(&self) -> usize {
        self.memories.iter().filter(|memory| memory.live()).count()
    }

    fn session_count(&self, session: u64) -> u32 {
        self.memories
            .iter()
            .filter(|memory| memory.session == session && memory.live())
            .count() as u32
    }

    pub fn apply(&mut self, op: &Op) -> Outcome {
        match op {
            Op::Encode { text, session } => {
                // The dedup index holds the content of current memories
                // only: a forget and a supersede each evict it. A plain
                // ENCODE names no creator, so it matches only memories
                // written without one.
                if let Some(at) = self.memories.iter().position(|memory| {
                    memory.text == *text && !memory.by_creator && memory.life() == Life::Current
                }) {
                    return Outcome::Deduplicated(at);
                }
                self.memories.push(Memory {
                    text: text.clone(),
                    session: *session,
                    by_creator: false,
                    replaced_by: None,
                    forgotten: None,
                });
                if *session != 0 {
                    self.sessions.insert(*session);
                }
                Outcome::Stored(self.memories.len() - 1)
            }
            Op::Supersede { of, text } => match self.memories[*of].life() {
                Life::Forgotten | Life::HardForgotten => {
                    Outcome::Refused(Refusal::Lifecycle(MemoryLifecycleReason::Forgotten))
                }
                Life::Superseded(_) => {
                    Outcome::Refused(Refusal::Lifecycle(MemoryLifecycleReason::AlreadySuperseded))
                }
                Life::Current => {
                    let at = self.memories.len();
                    self.memories.push(Memory {
                        text: text.clone(),
                        session: 0,
                        by_creator: true,
                        replaced_by: None,
                        forgotten: None,
                    });
                    self.memories[*of].replaced_by = Some(at);
                    Outcome::Stored(at)
                }
            },
            Op::Forget { of, mode } => {
                let memory = &mut self.memories[*of];
                match (memory.forgotten, *mode) {
                    (None, _) | (Some(ForgetMode::Soft), ForgetMode::Hard) => {
                        memory.forgotten = Some(*mode);
                        Outcome::Forgotten { already: false }
                    }
                    _ => Outcome::Forgotten { already: true },
                }
            }
            Op::Restore { of } => {
                let memory = &mut self.memories[*of];
                match memory.forgotten {
                    None => Outcome::Restored(RestoreOutcome::AlreadyActive),
                    Some(ForgetMode::Hard) => {
                        Outcome::Refused(Refusal::Lifecycle(MemoryLifecycleReason::HardForgotten))
                    }
                    Some(ForgetMode::Soft) => {
                        memory.forgotten = None;
                        if memory.session != 0 {
                            self.sessions.insert(memory.session);
                        }
                        Outcome::Restored(RestoreOutcome::Restored)
                    }
                }
            }
            Op::DeleteSession { session, hard } => {
                let existed = self.sessions.remove(session);
                let mode = if *hard {
                    ForgetMode::Hard
                } else {
                    ForgetMode::Soft
                };
                let mut forgotten = 0;
                for memory in &mut self.memories {
                    if memory.session == *session && memory.live() {
                        memory.forgotten = Some(mode);
                        forgotten += 1;
                    }
                }
                Outcome::SessionDeleted { existed, forgotten }
            }
            Op::Checkpoint => Outcome::Checkpointed,
        }
    }
}

// ---------------------------------------------------------------------------
// The tenant: the wire side of every step
// ---------------------------------------------------------------------------

/// The space's caller, and what the server answered so far: the id of each
/// memory index, the `ingested_at` each write answered, and the restore
/// deadline each soft forget answered.
pub struct Tenant {
    pub client: Client,
    admin: SocketAddr,
    pub ids: Vec<u128>,
    pub ingested: BTreeMap<u128, u64>,
    pub deadlines: BTreeMap<u128, u64>,
}

impl Tenant {
    pub async fn connect(server: &Server) -> Self {
        Self {
            client: Client::connect(server, &[SPACE.namespace]).await,
            admin: server.admin_addr,
            ids: Vec::new(),
            ingested: BTreeMap::new(),
            deadlines: BTreeMap::new(),
        }
    }

    fn adopt(&mut self, id: u128) -> Outcome {
        match self.ids.iter().position(|known| *known == id) {
            Some(at) => Outcome::Deduplicated(at),
            None => {
                self.ids.push(id);
                Outcome::Stored(self.ids.len() - 1)
            }
        }
    }

    pub async fn apply(&mut self, op: &Op) -> Outcome {
        let act_as = SPACE.act_as(SUBJECT);
        match op {
            Op::Encode { text, session } => {
                let (_, response) = self
                    .client
                    .call_admitted(RequestBody::Encode(EncodeRequest {
                        text: text.clone(),
                        session_id: *session,
                        txn_id: None,
                        source_context: None,
                        act_as,
                        wait: WaitMode::Ack,
                        allow_duplicates: false,
                    }))
                    .await;
                let ResponseBody::Encode(encoded) = response else {
                    panic!("ENCODE {text:?}: {response:?}");
                };
                let outcome = self.adopt(encoded.memory_id);
                assert_eq!(
                    encoded.was_deduplicated,
                    matches!(outcome, Outcome::Deduplicated(_)),
                    "was_deduplicated agrees with the id the write answered: {encoded:?}"
                );
                if !encoded.was_deduplicated {
                    self.ingested.insert(encoded.memory_id, encoded.ingested_at);
                }
                outcome
            }
            Op::Supersede { of, text } => {
                let (_, response) = self
                    .client
                    .call_admitted(RequestBody::MemorySupersede(MemorySupersedeRequest {
                        memory_id: self.ids[*of],
                        text: text.clone(),
                        session_id: 0,
                        source_context: Some(support_harness::creator_context(SUBJECT, text)),
                        act_as,
                    }))
                    .await;
                let ResponseBody::MemorySupersede(answer) = response else {
                    return Outcome::Refused(refusal_of(response));
                };
                assert_eq!(answer.superseded_id, self.ids[*of]);
                let outcome = self.adopt(answer.memory_id);
                let row = get(&mut self.client, answer.memory_id)
                    .await
                    .expect("a replacement reads back");
                self.ingested
                    .insert(answer.memory_id, row.memory.ingested_at);
                outcome
            }
            Op::Forget { of, mode } => {
                let id = self.ids[*of];
                let (_, response) = self
                    .client
                    .call_admitted(RequestBody::Forget(ForgetRequest {
                        memory_id: id,
                        mode: *mode,
                        txn_id: None,
                        act_as,
                    }))
                    .await;
                let ResponseBody::Forget(answer) = response else {
                    return Outcome::Refused(refusal_of(response));
                };
                assert_eq!(answer.memory_id, id);
                match (*mode, answer.was_already_forgotten) {
                    (ForgetMode::Soft, false) => {
                        let deadline = answer.restore_until.expect("a soft forget has a deadline");
                        self.deadlines.insert(id, deadline);
                    }
                    (ForgetMode::Hard, _) => {
                        assert_eq!(answer.restore_until, None, "a hard forget is final");
                        self.deadlines.remove(&id);
                    }
                    (ForgetMode::Soft, true) => {}
                }
                Outcome::Forgotten {
                    already: answer.was_already_forgotten,
                }
            }
            Op::Restore { of } => {
                let id = self.ids[*of];
                let (_, response) = self
                    .client
                    .call_admitted(RequestBody::Restore(RestoreRequest {
                        memory_id: id,
                        act_as,
                    }))
                    .await;
                let ResponseBody::Restore(answer) = response else {
                    return Outcome::Refused(refusal_of(response));
                };
                assert_eq!(answer.memory_id, id);
                if answer.outcome == RestoreOutcome::Restored {
                    self.deadlines.remove(&id);
                }
                Outcome::Restored(answer.outcome)
            }
            Op::DeleteSession { session, hard } => {
                let (_, response) = self
                    .client
                    .call_admitted(RequestBody::SessionDelete(SessionDeleteRequest {
                        session_id: *session,
                        hard: *hard,
                        act_as,
                    }))
                    .await;
                let ResponseBody::SessionDelete(answer) = response else {
                    panic!("SESSION_DELETE {session}: {response:?}");
                };
                assert_eq!(answer.session_id, *session);
                Outcome::SessionDeleted {
                    existed: answer.existed,
                    forgotten: answer.memories_forgotten,
                }
            }
            Op::Checkpoint => {
                assert_eq!(
                    admin_post(self.admin, "/v1/snapshots?shard=0").await,
                    201,
                    "the checkpoint is taken"
                );
                Outcome::Checkpointed
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Reads
// ---------------------------------------------------------------------------

pub fn list_request(
    state: MemoryListStateWire,
    dir: MemoryListDirWire,
    limit: u32,
) -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir,
        limit,
        cursor: Vec::new(),
        kinds: Vec::new(),
        q: None,
        state,
        pipeline: None,
        speaker: None,
        entity: None,
        session: None,
        ids: Vec::new(),
        ingested_from: None,
        ingested_to: None,
        act_as: SPACE.act_as(SUBJECT),
    }
}

/// Every row MEMORY_LIST pages out for `state`, and the first page's total.
pub async fn list_all(
    client: &mut Client,
    state: MemoryListStateWire,
    dir: MemoryListDirWire,
    limit: u32,
) -> (Vec<MemoryListItem>, MemoryListTotalWire) {
    let mut request = list_request(state, dir, limit);
    let mut items = Vec::new();
    let mut total = None;
    for _ in 0..256 {
        let (_, response) = client.call(RequestBody::MemoryList(request.clone())).await;
        let ResponseBody::MemoryList(page) = response else {
            panic!("MEMORY_LIST {state:?}: {response:?}");
        };
        assert!(page.items.len() <= limit as usize);
        total.get_or_insert(page.total);
        items.extend(page.items);
        if page.next_cursor.is_empty() {
            return (items, total.expect("one page was read"));
        }
        assert_ne!(page.next_cursor, request.cursor, "a cursor advances");
        request.cursor = page.next_cursor;
    }
    panic!("MEMORY_LIST {state:?} did not exhaust");
}

pub async fn get(client: &mut Client, memory_id: u128) -> Result<MemoryGetResponse, Refusal> {
    let (_, response) = client
        .call(RequestBody::MemoryGet(MemoryGetRequest {
            memory_id,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    match response {
        ResponseBody::MemoryGet(row) => {
            assert_eq!(row.memory.memory_id, memory_id);
            Ok(row)
        }
        other => Err(refusal_of(other)),
    }
}

pub async fn inspect(
    client: &mut Client,
    memory_id: u128,
) -> Result<Box<MemoryInspectResponse>, Refusal> {
    let (_, response) = client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
            trace: false,
            limit: None,
            cursors: None,
        }))
        .await;
    match response {
        ResponseBody::MemoryInspect(answer) => {
            assert_eq!(answer.memory_id, memory_id);
            Ok(answer)
        }
        other => Err(refusal_of(other)),
    }
}

/// The space's `memory_count` as SPACE_LIST reports it.
pub async fn memory_count(client: &mut Client) -> u64 {
    let (_, response) = client
        .call(RequestBody::SpaceList(SpaceListRequest {
            limit: 10,
            cursor: Vec::new(),
            spaces: vec![SPACE.name.to_owned()],
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::SpaceList(listed) = response else {
        panic!("SPACE_LIST: {response:?}");
    };
    assert_eq!(
        listed.spaces.len(),
        1,
        "the space is listed once: {listed:?}"
    );
    listed.spaces[0].memory_count
}

/// The session's `memory_count`, or `None` when it has no row.
pub async fn session_count(client: &mut Client, session: u64) -> Option<u32> {
    let (_, response) = client
        .call(RequestBody::SessionGet(SessionGetRequest {
            session_id: session,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    match response {
        ResponseBody::SessionGet(view) => {
            assert_eq!(view.session_id, session);
            Some(view.memory_count)
        }
        ResponseBody::Error(error) => {
            assert_eq!(error.category, ErrorCategoryWire::NotFound, "{error:?}");
            None
        }
        other => panic!("SESSION_GET {session}: {other:?}"),
    }
}

/// MEMORY_HISTORY of one memory, every page.
pub async fn history(client: &mut Client, memory_id: u128) -> Vec<MemoryHistoryEntry> {
    let mut entries = Vec::new();
    let mut cursor = Vec::new();
    for _ in 0..64 {
        let (_, response) = client
            .call(RequestBody::MemoryHistory(MemoryHistoryRequest {
                memory_id,
                limit: 10,
                cursor: cursor.clone(),
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        let ResponseBody::MemoryHistory(page) = response else {
            panic!("MEMORY_HISTORY: {response:?}");
        };
        entries.extend(page.items);
        if page.next_cursor.is_empty() {
            return entries;
        }
        cursor = page.next_cursor;
    }
    panic!("MEMORY_HISTORY did not exhaust");
}

/// The three lifecycle listings, read once every total is exact: a space
/// opening after a restart reports `Unknown` until its census is rebuilt.
pub struct Listing {
    pub current: Vec<MemoryListItem>,
    pub superseded: Vec<MemoryListItem>,
    pub forgotten: Vec<MemoryListItem>,
}

pub async fn exact_listing(client: &mut Client) -> Listing {
    let started = tokio::time::Instant::now();
    loop {
        let mut pages = Vec::with_capacity(3);
        let mut exact = true;
        for state in [
            MemoryListStateWire::Current,
            MemoryListStateWire::Superseded,
            MemoryListStateWire::Forgotten,
        ] {
            let (items, total) = list_all(client, state, MemoryListDirWire::Asc, 100).await;
            match total {
                MemoryListTotalWire::Exact { value } => {
                    assert_eq!(
                        value,
                        items.len() as u64,
                        "{state:?} total equals the rows listed: {:?}",
                        ids_of(&items)
                    );
                }
                _ => exact = false,
            }
            pages.push(items);
        }
        if exact {
            let forgotten = pages.pop().expect("forgotten page");
            let superseded = pages.pop().expect("superseded page");
            let current = pages.pop().expect("current page");
            return Listing {
                current,
                superseded,
                forgotten,
            };
        }
        assert!(
            started.elapsed() < DEADLINE,
            "the space's lifecycle totals never became exact"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

pub fn ids_of(items: &[MemoryListItem]) -> Vec<u128> {
    items.iter().map(|item| item.memory_id).collect()
}

/// Rows in timeline-key order, none twice.
pub fn assert_timeline(state: &str, items: &[MemoryListItem]) {
    let unique: BTreeSet<u128> = items.iter().map(|item| item.memory_id).collect();
    assert_eq!(
        unique.len(),
        items.len(),
        "{state}: a memory is listed twice: {:?}",
        ids_of(items)
    );
    for pair in items.windows(2) {
        assert!(
            (pair[0].ingested_at, pair[0].memory_id) < (pair[1].ingested_at, pair[1].memory_id),
            "{state}: rows out of timeline order: {:?} then {:?}",
            (pair[0].ingested_at, pair[0].memory_id),
            (pair[1].ingested_at, pair[1].memory_id),
        );
    }
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

/// One data directory, the server running over it (when one is), the
/// tenant's view and the model.
pub struct Run {
    dir: TempDir,
    knobs: Knobs,
    server: Option<Server>,
    tenant: Option<Tenant>,
    pub model: Model,
    ids: Vec<u128>,
    ingested: BTreeMap<u128, u64>,
    deadlines: BTreeMap<u128, u64>,
}

impl Run {
    /// Boot on an empty directory and create the space.
    pub async fn start(knobs: Knobs) -> Self {
        let mut run = Self {
            dir: tempfile::tempdir().expect("data directory"),
            knobs,
            server: None,
            tenant: None,
            model: Model::default(),
            ids: Vec::new(),
            ingested: BTreeMap::new(),
            deadlines: BTreeMap::new(),
        };
        run.boot().await;
        run.client()
            .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
            .await;
        run
    }

    pub fn data(&self) -> &Path {
        self.dir.path()
    }

    async fn boot(&mut self) {
        assert!(self.server.is_none(), "one server per directory");
        let server = boot(self.dir.path(), self.knobs).await;
        let mut tenant = Tenant::connect(&server).await;
        tenant.ids = self.ids.clone();
        tenant.ingested = self.ingested.clone();
        tenant.deadlines = self.deadlines.clone();
        self.server = Some(server);
        self.tenant = Some(tenant);
    }

    /// Stop the server cleanly, keeping what the tenant learned.
    pub async fn stop(&mut self) {
        if let Some(tenant) = self.tenant.take() {
            self.ids = tenant.ids;
            self.ingested = tenant.ingested;
            self.deadlines = tenant.deadlines;
        }
        if let Some(server) = self.server.take() {
            server.stop().await;
        }
    }

    pub fn tenant(&mut self) -> &mut Tenant {
        self.tenant.as_mut().expect("a server is running")
    }

    pub fn client(&mut self) -> &mut Client {
        &mut self.tenant().client
    }

    pub fn id(&self, of: usize) -> u128 {
        self.tenant.as_ref().map_or(&self.ids, |tenant| &tenant.ids)[of]
    }

    pub fn ids(&self) -> Vec<u128> {
        self.tenant
            .as_ref()
            .map_or(&self.ids, |tenant| &tenant.ids)
            .clone()
    }

    /// Run one step on the server and on the model; both must answer alike.
    pub async fn step(&mut self, op: Op) -> Outcome {
        let expected = self.model.apply(&op);
        let observed = self.tenant().apply(&op).await;
        assert_eq!(observed, expected, "step {op:?}");
        observed
    }

    pub async fn steps(&mut self, ops: &[Op]) {
        for op in ops {
            self.step(op.clone()).await;
        }
    }

    /// Record a memory the test wrote outside [`Op`], as current.
    pub fn adopt_current(&mut self, text: &str, id: u128, ingested_at: u64) {
        let at = self.model.len();
        assert_eq!(
            self.model.apply(&encode(text)),
            Outcome::Stored(at),
            "an adopted memory is new"
        );
        let tenant = self.tenant();
        tenant.ids.push(id);
        tenant.ingested.insert(id, ingested_at);
    }

    pub async fn reopen_clean(&mut self) {
        self.stop().await;
        self.boot().await;
    }

    pub async fn checkpoint(&mut self) {
        self.step(Op::Checkpoint).await;
    }

    /// Stop cleanly, run `ops` in a child server over the same directory,
    /// kill it once every step is acknowledged, then boot again: the boot
    /// recovers the steps from the write-ahead log.
    pub async fn killed_after(&mut self, ops: &[Op]) {
        self.stop().await;
        for op in ops {
            self.model.apply(op);
        }
        let acknowledged = run_child(self.dir.path(), self.knobs, ops, &self.ids).await;
        assert_eq!(
            acknowledged.ids.len(),
            self.model.len(),
            "the killed server brought the memories the model expects into being"
        );
        assert_eq!(acknowledged.ids[..self.ids.len()], self.ids[..]);
        self.ids = acknowledged.ids;
        self.ingested.extend(acknowledged.ingested);
        for (id, deadline) in acknowledged.deadlines {
            self.deadlines.insert(id, deadline);
        }
        for (of, memory) in self.model.memories.iter().enumerate() {
            if memory.forgotten != Some(ForgetMode::Soft) {
                self.deadlines.remove(&self.ids[of]);
            }
        }
        self.boot().await;
    }

    /// Read the space back and hold it to the model and the invariants.
    pub async fn assert_census(&mut self) {
        let model = self.model.clone();
        let tenant = self.tenant.as_mut().expect("a server is running");
        let ids = tenant.ids.clone();
        assert_eq!(ids.len(), model.len(), "one id per modelled memory");
        let listing = exact_listing(&mut tenant.client).await;

        let want = |pick: fn(Life) -> bool| -> BTreeSet<u128> {
            (0..model.len())
                .filter(|of| pick(model.life(*of)))
                .map(|of| ids[of])
                .collect()
        };
        for (state, items, expected) in [
            (
                "current",
                &listing.current,
                want(|life| life == Life::Current),
            ),
            (
                "superseded",
                &listing.superseded,
                want(|life| matches!(life, Life::Superseded(_))),
            ),
            (
                "forgotten",
                &listing.forgotten,
                want(|life| life == Life::Forgotten),
            ),
        ] {
            assert_timeline(state, items);
            let listed: BTreeSet<u128> = items.iter().map(|item| item.memory_id).collect();
            assert_eq!(listed, expected, "{state} rows");
            for item in items.iter() {
                assert_eq!(item.space_id, SPACE.id());
                if let Some(at) = tenant.ingested.get(&item.memory_id) {
                    assert_eq!(
                        item.ingested_at, *at,
                        "{state}: memory {} keeps the ingestion time its write answered",
                        item.memory_id
                    );
                }
            }
        }
        for item in &listing.current {
            assert_eq!(item.lifecycle, MemoryLifecycleWire::Current);
        }
        for item in &listing.superseded {
            let of = ids.iter().position(|id| *id == item.memory_id).unwrap();
            let Life::Superseded(by) = model.life(of) else {
                unreachable!("listed as superseded")
            };
            assert_eq!(
                item.lifecycle,
                MemoryLifecycleWire::Superseded {
                    superseded_by: ids[by]
                }
            );
        }
        for item in &listing.forgotten {
            let MemoryLifecycleWire::Forgotten {
                forgotten_at,
                restore_until: Some(deadline),
            } = item.lifecycle
            else {
                panic!("a soft-forgotten row carries its deadline: {item:?}");
            };
            assert!(deadline > forgotten_at);
            if let Some(answered) = tenant.deadlines.get(&item.memory_id) {
                assert_eq!(
                    deadline, *answered,
                    "memory {} keeps the restore deadline its forget answered",
                    item.memory_id
                );
            }
        }

        let (descending, _) = list_all(
            &mut tenant.client,
            MemoryListStateWire::Current,
            MemoryListDirWire::Desc,
            100,
        )
        .await;
        let mut ascending = ids_of(&listing.current);
        ascending.reverse();
        assert_eq!(ids_of(&descending), ascending, "DESC reverses ASC");

        let live = listing.current.len() + listing.superseded.len();
        assert_eq!(live, model.live(), "live rows");
        assert_eq!(
            memory_count(&mut tenant.client).await,
            live as u64,
            "memory_count equals the current plus superseded rows listed"
        );

        for (of, id) in ids.iter().enumerate() {
            let life = model.life(of);
            let inspected = inspect(&mut tenant.client, *id).await;
            let detail = get(&mut tenant.client, *id).await;
            match life {
                Life::Current | Life::Superseded(_) => {
                    assert!(inspected.is_ok(), "inspect {id}: {inspected:?}");
                    let detail = detail.expect("a live memory reads back");
                    let listed = listing
                        .current
                        .iter()
                        .chain(&listing.superseded)
                        .find(|item| item.memory_id == *id)
                        .expect("listed");
                    assert_eq!(detail.memory.lifecycle, listed.lifecycle);
                    assert_eq!(detail.memory.ingested_at, listed.ingested_at);
                    let replaced = match life {
                        Life::Superseded(by) => Some(ids[by]),
                        _ => None,
                    };
                    assert_eq!(detail.superseded_by, replaced);
                }
                Life::Forgotten => {
                    assert_eq!(inspected.err(), Some(Refusal::NotFound), "inspect {id}");
                    assert!(matches!(
                        detail
                            .expect("a soft-forgotten memory reads back")
                            .memory
                            .lifecycle,
                        MemoryLifecycleWire::Forgotten { .. }
                    ));
                }
                Life::HardForgotten => {
                    assert_eq!(inspected.err(), Some(Refusal::NotFound), "inspect {id}");
                    assert_eq!(detail.err(), Some(Refusal::NotFound), "get {id}");
                }
            }
        }

        for session in &model.sessions {
            assert_eq!(
                session_count(&mut tenant.client, *session).await,
                Some(model.session_count(*session)),
                "session {session} counts its live memories"
            );
        }
    }

    pub async fn finish(mut self) {
        self.stop().await;
    }
}

/// The same steps in every way a server can stop: in process followed by a
/// clean reopen and a checkpointed reopen; in a killed child with no
/// checkpoint, replayed twice; and in a killed child with a checkpoint before
/// and after the steps. After each, the census must hold.
pub async fn survives_every_stop(knobs: Knobs, setup: &[Op], under_test: &[Op]) {
    let mut run = Run::start(knobs).await;
    run.steps(setup).await;
    run.steps(under_test).await;
    run.assert_census().await;
    run.reopen_clean().await;
    run.assert_census().await;
    run.checkpoint().await;
    run.reopen_clean().await;
    run.assert_census().await;
    run.finish().await;

    let mut run = Run::start(knobs).await;
    run.steps(setup).await;
    run.killed_after(under_test).await;
    run.assert_census().await;
    run.killed_after(&[]).await;
    run.assert_census().await;
    run.finish().await;

    for checkpointed in [
        [&[Op::Checkpoint], under_test].concat(),
        [under_test, &[Op::Checkpoint]].concat(),
    ] {
        let mut run = Run::start(knobs).await;
        run.steps(setup).await;
        run.killed_after(&checkpointed).await;
        run.assert_census().await;
        run.killed_after(&[]).await;
        run.assert_census().await;
        run.finish().await;
    }
}

// ---------------------------------------------------------------------------
// The killed child
// ---------------------------------------------------------------------------

/// Beside the data directory, never inside it: the server owns that tree.
fn marker_path(data: &Path) -> PathBuf {
    let name = data.file_name().expect("a named data directory");
    data.with_file_name(format!("{}-{CHILD_MARKER}", name.to_string_lossy()))
}

struct Acknowledged {
    ids: Vec<u128>,
    ingested: BTreeMap<u128, u64>,
    deadlines: BTreeMap<u128, u64>,
}

struct ChildProcess(std::process::Child);

impl Drop for ChildProcess {
    fn drop(&mut self) {
        if let Ok(None) = self.0.try_wait() {
            if let Err(error) = self.0.kill() {
                eprintln!("lifecycle child cleanup: {error}");
            }
            if let Err(error) = self.0.wait() {
                eprintln!("lifecycle child reap: {error}");
            }
        }
    }
}

async fn run_child(data: &Path, knobs: Knobs, ops: &[Op], ids: &[u128]) -> Acknowledged {
    let marker = marker_path(data);
    let _ = std::fs::remove_file(&marker);
    let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
    command
        .args(["--exact", "crash::child", "--nocapture", "--test-threads=1"])
        .env(CHILD_DIR, data)
        .env(CHILD_OPS, render_ops(ops))
        .env(
            CHILD_IDS,
            ids.iter()
                .map(u128::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
    if let Some(secs) = knobs.grace_secs {
        command.env(CHILD_GRACE, secs.to_string());
    }
    let mut child = ChildProcess(command.spawn().expect("start the child server"));
    tokio::time::timeout(Duration::from_secs(120), async {
        while !marker.exists() {
            assert!(
                child.0.try_wait().expect("poll child").is_none(),
                "the child server exited before acknowledging its steps"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the child acknowledges its steps");
    let written = std::fs::read_to_string(&marker).expect("read the child's acknowledgement");
    child.0.kill().expect("kill the child server");
    assert!(!child.0.wait().expect("reap the child").success());
    std::fs::remove_file(&marker).expect("remove the acknowledgement");
    parse_acknowledged(&written)
}

fn parse_acknowledged(written: &str) -> Acknowledged {
    let mut acknowledged = Acknowledged {
        ids: Vec::new(),
        ingested: BTreeMap::new(),
        deadlines: BTreeMap::new(),
    };
    for line in written.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let id: u128 = fields[1].parse().expect("memory id");
        match fields[0] {
            "id" => acknowledged.ids.push(id),
            "ingested" => {
                acknowledged
                    .ingested
                    .insert(id, fields[2].parse().expect("ingested_at"));
            }
            "deadline" => {
                acknowledged
                    .deadlines
                    .insert(id, fields[2].parse().expect("restore_until"));
            }
            other => panic!("unknown acknowledgement line {other:?}"),
        }
    }
    acknowledged
}

/// The child side of [`Run::killed_after`]: boot over the parent's
/// directory, run the steps, write what they answered, then wait to be
/// killed. Returns at once when the parent did not start this process.
pub async fn child_main() {
    let Some(data) = std::env::var_os(CHILD_DIR) else {
        return;
    };
    let data = PathBuf::from(data);
    let ops = parse_ops(&std::env::var(CHILD_OPS).unwrap_or_default());
    let knobs = Knobs {
        grace_secs: std::env::var(CHILD_GRACE)
            .ok()
            .map(|secs| secs.parse().expect("grace seconds")),
        reclaim_every_secs: None,
    };
    let server = boot(&data, knobs).await;
    let mut tenant = Tenant::connect(&server).await;
    tenant.ids = std::env::var(CHILD_IDS)
        .unwrap_or_default()
        .split(',')
        .filter(|id| !id.is_empty())
        .map(|id| id.parse().expect("memory id"))
        .collect();
    for op in &ops {
        tenant.apply(op).await;
    }
    let mut written = String::new();
    for id in &tenant.ids {
        written.push_str(&format!("id {id}\n"));
    }
    for (id, at) in &tenant.ingested {
        written.push_str(&format!("ingested {id} {at}\n"));
    }
    for (id, deadline) in &tenant.deadlines {
        written.push_str(&format!("deadline {id} {deadline}\n"));
    }
    let marker = marker_path(&data);
    let staged = marker.with_extension("partial");
    std::fs::write(&staged, written).expect("stage the acknowledgement");
    std::fs::rename(&staged, &marker).expect("publish the acknowledgement");
    std::future::pending::<()>().await;
}
