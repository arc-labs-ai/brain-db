//! A created space's derived indexes answer exactly what its records hold.
//!
//! The records of a space generation — its memory rows, their vector pointers,
//! its statement rows — are the truth. Every derived structure is rebuilt from
//! them and must agree with them after each state transition:
//!
//! - the memory-text tantivy index holds one document per active memory, and a
//!   memory's own term finds that memory and no other;
//! - the semantic lane finds an embedded memory by its vector, and every active
//!   memory holds exactly one vector pointer once the embed queue drains;
//! - the memory graph shows only active memories and edges between them;
//! - a space's statement vectors are exactly its embeddable claims.
//!
//! Each sub-concern drives the server over the wire, stops it, and reads the
//! generation records and the lexical index from disk as the oracle. The
//! embedder is the keyword fixture: every memory carries one keyword of its
//! own on its own axis, and an alias sharing that axis but no letters with it
//! reaches the memory only through its vector. Identical vectors appear only
//! where they are the subject.

#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use brain_core::{MemoryId, SpaceId};
use brain_index::{
    IndexStatus, LexicalDirs, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope,
    RankedItemId, SpaceAddress, SpaceLexical, TantivyLexicalRetriever,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_protocol::{
    ForgetMode, ForgetRequest, MemoryListStateWire, MemoryResult, MemorySupersedeRequest,
    RecallRequest, RequestBody, ResponseBody, RetrieverNameWire,
};
use redb::ReadableTable;
use tempfile::TempDir;

use brain_server::config;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{
    active_records, memory_bytes, Client, Space, Subscription, POLL_DEADLINE, POLL_INTERVAL,
};
use support_harness::{KeywordDispatcher, Server};

const SPACE: Space = Space::new("tenant_deep_derived_indexes", "indexes");
const SUBJECT: &str = "owner";
const MODEL: [u8; 16] = [0x7D; 16];

/// One keyword per memory, each on its own axis: the memory's lexical and
/// vector identity at once.
const WORDS: [&str; 16] = [
    "zorvex", "quillan", "brontal", "mavrik", "telvane", "yorbic", "drassel", "pexton", "fennick",
    "glovar", "kelvoz", "sarnith", "voltrem", "jaxleb", "wumbrel", "tizmar",
];

/// The alias of `WORDS[i]`: the same axis, no shared term.
const ALIASES: [&str; 16] = [
    "amberly", "cobaltin", "dunmere", "emberlo", "frostal", "garnetto", "hollin", "irisven",
    "jadeport", "kestrin", "lumarra", "mosswick", "nightor", "oakhurst", "pinemar", "quartzel",
];

/// The memories a typical test writes.
const MEMORIES: usize = 12;

/// The text of the memory carrying `WORDS[index]`.
fn text(index: usize) -> String {
    format!("Ledger entry {} filed.", WORDS[index])
}

fn keyword_dispatcher() -> Arc<KeywordDispatcher> {
    let keywords: Vec<(&'static str, usize)> = WORDS
        .iter()
        .enumerate()
        .chain(ALIASES.iter().enumerate())
        .map(|(axis, word)| (*word, axis))
        .collect();
    KeywordDispatcher::new(&keywords, MODEL)
}

// ---------------------------------------------------------------------------
// Fixture: one data directory, booted and stopped as a test needs.
// ---------------------------------------------------------------------------

struct Stack {
    data: TempDir,
    dispatcher: Arc<KeywordDispatcher>,
}

impl Stack {
    fn new() -> Self {
        // One process-wide sizing for every test of this binary: the first
        // test to boot fixes it, so every fixture installs the same one.
        support_harness::install_multi_namespace_bounds();
        Self {
            data: tempfile::tempdir().expect("isolated data directory"),
            dispatcher: keyword_dispatcher(),
        }
    }

    fn data(&self) -> &Path {
        self.data.path()
    }

    async fn boot(&self) -> (Server, Client) {
        let server = support_harness::start_with_real_keystore_with_dispatcher(
            self.data(),
            self.dispatcher.clone(),
        )
        .await;
        let client = Client::connect(&server, &[SPACE.namespace]).await;
        (server, client)
    }

    /// Boot, create the space with extraction off, and return it ready.
    async fn create(&self) -> (Server, Client) {
        let (server, mut client) = self.boot().await;
        client
            .create_space_extracting(SPACE, SUBJECT, brain_protocol::ExtractionMode::Disabled)
            .await;
        (server, client)
    }
}

async fn stop(server: Server, client: Client) {
    drop(client);
    server.stop().await;
}

/// ENCODE `WORDS[index]`'s memory and answer its id.
async fn encode(client: &mut Client, index: usize) -> u128 {
    client.encode(SPACE, SUBJECT, &text(index)).await.memory_id
}

/// ENCODE the first `count` memories, in order, and answer their ids.
async fn encode_first(client: &mut Client, count: usize) -> Vec<u128> {
    let mut ids = Vec::with_capacity(count);
    for index in 0..count {
        ids.push(encode(client, index).await);
    }
    ids
}

async fn forget(client: &mut Client, memory: u128, mode: ForgetMode) {
    let request = RequestBody::Forget(ForgetRequest {
        memory_id: memory,
        mode,
        txn_id: None,
        act_as: SPACE.act_as(SUBJECT),
    });
    match client.call(request).await {
        (_, ResponseBody::Forget(answer)) => {
            assert_eq!(answer.memory_id, memory);
            assert!(!answer.was_already_forgotten, "{memory} was active");
        }
        (opcode, body) => panic!("FORGET {mode:?} failed: opcode={opcode:#06x} {body:?}"),
    }
}

/// MEMORY_SUPERSEDE `old` with `text`; answers the replacement's id.
async fn supersede(client: &mut Client, old: u128, text: &str) -> u128 {
    let request = RequestBody::MemorySupersede(MemorySupersedeRequest {
        memory_id: old,
        text: text.into(),
        session_id: 0,
        source_context: None,
        act_as: SPACE.act_as(SUBJECT),
    });
    match client.call(request).await {
        (_, ResponseBody::MemorySupersede(answer)) => {
            assert_eq!(answer.superseded_id, old);
            assert_ne!(answer.memory_id, old);
            answer.memory_id
        }
        (opcode, body) => panic!("MEMORY_SUPERSEDE failed: opcode={opcode:#06x} {body:?}"),
    }
}

// ---------------------------------------------------------------------------
// Wire reads: RECALL and its lanes.
// ---------------------------------------------------------------------------

fn recall_request(cue: &str, state: MemoryListStateWire) -> RecallRequest {
    RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 25,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        txn_id: None,
        act_as: SPACE.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

async fn recall_in(
    client: &mut Client,
    cue: &str,
    state: MemoryListStateWire,
) -> Vec<MemoryResult> {
    match client
        .call(RequestBody::Recall(recall_request(cue, state)))
        .await
    {
        (_, ResponseBody::Recall(frame)) => {
            assert!(frame.is_final);
            frame.memories
        }
        (opcode, body) => panic!("RECALL {cue:?} failed: opcode={opcode:#06x} {body:?}"),
    }
}

async fn recall(client: &mut Client, cue: &str) -> Vec<MemoryResult> {
    recall_in(client, cue, MemoryListStateWire::Current).await
}

fn ids(hits: &[MemoryResult]) -> BTreeSet<u128> {
    hits.iter().map(|hit| hit.memory_id).collect()
}

/// Whether `memory` is among `hits` and `lane` contributed it.
fn found_by(hits: &[MemoryResult], memory: u128, lane: RetrieverNameWire) -> bool {
    hits.iter()
        .any(|hit| hit.memory_id == memory && hit.contributing_retrievers.contains(&lane))
}

/// Recall `cue` until `lane` contributes `memory`; a memory is visible to
/// recall shortly after its acknowledgement, not at it.
async fn recall_until_found(
    client: &mut Client,
    cue: &str,
    memory: u128,
    lane: RetrieverNameWire,
) -> Vec<MemoryResult> {
    let started = Instant::now();
    loop {
        let hits = recall(client, cue).await;
        if found_by(&hits, memory, lane) {
            return hits;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the {lane:?} lane never returned {memory} for {cue:?}; last answer {:?}",
            ids(&hits)
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// Every one of `memories` (by `WORDS` index) is found by both lanes: by its
/// own term through the lexical lane and by its alias through the semantic
/// lane alone.
async fn assert_every_lane_finds(client: &mut Client, memories: &[(usize, u128)]) {
    client.wait_embedded(SPACE, SUBJECT).await;
    for &(index, memory) in memories {
        recall_until_found(client, WORDS[index], memory, RetrieverNameWire::Lexical).await;
        recall_until_found(client, ALIASES[index], memory, RetrieverNameWire::Semantic).await;
    }
}

/// No current recall returns `memory`: not by its term, its alias, or the
/// text it was written with.
async fn assert_no_lane_returns(client: &mut Client, index: usize, memory: u128) {
    for cue in [
        WORDS[index].to_owned(),
        ALIASES[index].to_owned(),
        text(index),
    ] {
        let hits = recall(client, &cue).await;
        assert!(
            !ids(&hits).contains(&memory),
            "{memory} came back for {cue:?}: {hits:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Disk reads of a stopped server: the generation records and its indexes.
// ---------------------------------------------------------------------------

/// Every memory row of the space's active generation, by id.
fn memory_rows(data: &Path) -> BTreeMap<u128, MemoryMetadata> {
    let (_, records) = active_records(data, SPACE, None);
    let db = MetadataDb::open(&records).expect("open stopped generation records");
    let txn = db.read_txn().expect("read generation records");
    let table = txn.open_table(MEMORIES_TABLE).expect("open memories");
    table
        .iter()
        .expect("scan memories")
        .map(|entry| {
            let (_, row) = entry.expect("read memory row");
            let row = row.value();
            (row.memory_id().raw(), row)
        })
        .collect()
}

fn active_ids(rows: &BTreeMap<u128, MemoryMetadata>) -> BTreeSet<u128> {
    rows.iter()
        .filter(|(_, row)| row.is_active())
        .map(|(id, _)| *id)
        .collect()
}

/// The active memories no replacement supersedes: the rows a lexical lane
/// answers for. A superseded row stays active but leaves the text index.
fn current_ids(rows: &BTreeMap<u128, MemoryMetadata>) -> BTreeSet<u128> {
    rows.iter()
        .filter(|(_, row)| row.is_active() && row.superseded_by().is_none())
        .map(|(id, _)| *id)
        .collect()
}

/// Which of `memories` hold a vector pointer, and the embed queue's length.
fn vector_state(data: &Path, memories: &[u128]) -> (BTreeSet<u128>, u64) {
    let (_, records) = active_records(data, SPACE, None);
    let db = MetadataDb::open(&records).expect("open stopped generation records");
    let txn = db.read_txn().expect("read generation records");
    let pointed = memories
        .iter()
        .copied()
        .filter(|memory| {
            brain_metadata::memory_vector_pointer_get(&txn, MemoryId::from_raw(*memory))
                .expect("read vector pointer")
                .is_some()
        })
        .collect();
    let queued = brain_metadata::memory_embed_queue_len(&txn).expect("read embed queue");
    (pointed, queued)
}

/// Offline access to the space's lexical indexes through the deployment's own
/// key custody, as a stopped server left them.
struct DiskLexical {
    dirs: Arc<brain_ops::index::text_indexer::ShardLexicalDirs>,
    address: SpaceAddress,
}

impl DiskLexical {
    fn open(data: &Path) -> Self {
        let shard_dir = data.join("0");
        let shard = MetadataDb::open(brain_storage::ShardPaths::at(&shard_dir).metadata_db())
            .expect("open stopped shard registry");
        let namespace = {
            let txn = shard.read_txn().expect("read namespace registry");
            brain_metadata::namespace::namespace_lookup_by_name(&txn, SPACE.namespace)
                .expect("look up namespace")
                .expect("namespace exists")
        };
        let stores =
            brain_planner::executor::context::NamespaceStores::try_new(Arc::new(shard), &shard_dir)
                .expect("reconcile shard catalog");
        Self {
            dirs: support_harness::offline_lexical_dirs(stores, data),
            address: SpaceAddress::new(namespace, SpaceId::from(SPACE.id())),
        }
    }

    /// The memory-text index's open status.
    fn memory_status(&self) -> IndexStatus {
        let startup = SpaceLexical::open(self.dirs.as_ref(), self.address).expect("open lexical");
        startup.memory_status
    }

    /// Live documents in the memory-text index.
    fn memory_docs(&self) -> u64 {
        let startup = SpaceLexical::open(self.dirs.as_ref(), self.address).expect("open lexical");
        startup
            .lexical
            .memory_text
            .index
            .reader()
            .expect("memory-text reader")
            .searcher()
            .num_docs()
    }

    /// The memories the memory-text index answers for `term`.
    fn memory_hits(&self, term: &str) -> BTreeSet<u128> {
        let retriever = TantivyLexicalRetriever::new(
            brain_ops::index::text_indexer::lexical_indexes(self.dirs.clone()),
        );
        retriever
            .retrieve(
                self.address.namespace(),
                &[self.address.space()],
                &LexicalQuery {
                    terms: vec![term.into()],
                    ..Default::default()
                },
                LexicalScope::MemoryText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("retrieve from memory text")
            .into_iter()
            .map(|hit| match hit.id {
                RankedItemId::Memory(id) => id.raw(),
                other => panic!("memory text answered {other:?}"),
            })
            .collect()
    }

    fn memory_dir(&self) -> PathBuf {
        self.dirs
            .dir(self.address, LexicalScope::MemoryText)
            .expect("memory-text placement")
    }
}

/// The memory-text index equals the records: one live document per current
/// memory, and each current memory's own term finds it alone.
fn assert_memory_text_matches_records(data: &Path, words: &BTreeMap<u128, usize>) {
    let rows = memory_rows(data);
    let active = current_ids(&rows);
    let lexical = DiskLexical::open(data);
    assert!(
        matches!(lexical.memory_status(), IndexStatus::Ready),
        "the memory-text index reopens Ready"
    );
    assert_eq!(
        lexical.memory_docs(),
        active.len() as u64,
        "one document per current memory"
    );
    for (memory, index) in words {
        let hits = lexical.memory_hits(WORDS[*index]);
        if active.contains(memory) {
            assert_eq!(
                hits,
                BTreeSet::from([*memory]),
                "{} finds its memory",
                WORDS[*index]
            );
        } else {
            assert!(
                !hits.contains(memory),
                "the inactive {memory} is still indexed under {}",
                WORDS[*index]
            );
        }
    }
}

fn by_word(memories: &[u128]) -> BTreeMap<u128, usize> {
    memories.iter().copied().zip(0..).collect()
}

// ---------------------------------------------------------------------------
// After ENCODE.
// ---------------------------------------------------------------------------

mod encode {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_encoded_memory_is_the_only_lexical_document_for_its_own_term() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        stop(server, client).await;

        let rows = memory_rows(stack.data());
        assert_eq!(
            active_ids(&rows),
            memories.iter().copied().collect(),
            "every acknowledged memory has an active row"
        );
        assert_memory_text_matches_records(stack.data(), &by_word(&memories));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_embedded_memory_holds_one_vector_pointer_and_leaves_the_embed_queue() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        stop(server, client).await;

        let (pointed, queued) = vector_state(stack.data(), &memories);
        assert_eq!(pointed, memories.iter().copied().collect::<BTreeSet<_>>());
        assert_eq!(queued, 0, "no embedded memory is still queued");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_semantic_lane_finds_each_memory_by_a_cue_that_shares_only_its_vector() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        for (index, memory) in memories.iter().copied().enumerate() {
            let hits = recall_until_found(
                &mut client,
                ALIASES[index],
                memory,
                RetrieverNameWire::Semantic,
            )
            .await;
            assert_eq!(
                hits[0].memory_id, memory,
                "{} ranks its own memory first: {hits:?}",
                ALIASES[index]
            );
            assert!(
                !found_by(&hits, memory, RetrieverNameWire::Lexical),
                "{} shares no term with its memory",
                ALIASES[index]
            );
        }
        stop(server, client).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_lexical_lane_finds_each_memory_by_its_own_term_and_no_other_memory() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        for (index, memory) in memories.iter().copied().enumerate() {
            let hits = recall_until_found(
                &mut client,
                WORDS[index],
                memory,
                RetrieverNameWire::Lexical,
            )
            .await;
            let lexical: BTreeSet<u128> = hits
                .iter()
                .filter(|hit| {
                    hit.contributing_retrievers
                        .contains(&RetrieverNameWire::Lexical)
                })
                .map(|hit| hit.memory_id)
                .collect();
            assert_eq!(lexical, BTreeSet::from([memory]), "{}", WORDS[index]);
        }
        stop(server, client).await;
    }
}

// ---------------------------------------------------------------------------
// After FORGET: a forgotten memory never comes back from any lane.
// ---------------------------------------------------------------------------

mod forget {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_soft_forgotten_memory_is_returned_by_no_lane_of_a_current_recall() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        assert_every_lane_finds(&mut client, &[(3, memories[3]), (4, memories[4])]).await;

        forget(&mut client, memories[3], ForgetMode::Soft).await;
        assert_no_lane_returns(&mut client, 3, memories[3]).await;
        // The read is not vacuous: its neighbour still answers both lanes.
        assert_every_lane_finds(&mut client, &[(4, memories[4])]).await;
        // The row is still there, restorable, to a recall of forgotten state.
        let forgotten = recall_in(&mut client, WORDS[3], MemoryListStateWire::Forgotten).await;
        assert_eq!(ids(&forgotten), BTreeSet::from([memories[3]]));
        stop(server, client).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_soft_forget_removes_the_lexical_document_and_keeps_the_vector_pointer() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        forget(&mut client, memories[5], ForgetMode::Soft).await;
        stop(server, client).await;

        let rows = memory_rows(stack.data());
        assert!(
            rows[&memories[5]].is_tombstoned(),
            "the forgotten row is tombstoned"
        );
        assert_memory_text_matches_records(stack.data(), &by_word(&memories));
        let (pointed, _) = vector_state(stack.data(), &memories);
        assert!(
            pointed.contains(&memories[5]),
            "a soft forget keeps the pointer until the grace ends"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_hard_forget_removes_the_lexical_document_and_the_vector_pointer() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        forget(&mut client, memories[6], ForgetMode::Hard).await;
        assert_no_lane_returns(&mut client, 6, memories[6]).await;
        stop(server, client).await;

        assert_memory_text_matches_records(stack.data(), &by_word(&memories));
        let (pointed, queued) = vector_state(stack.data(), &memories);
        let mut expected: BTreeSet<u128> = memories.iter().copied().collect();
        expected.remove(&memories[6]);
        assert_eq!(
            pointed, expected,
            "only the hard-forgotten memory lost its pointer"
        );
        assert_eq!(queued, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_forgotten_memory_stays_out_of_every_lane_across_a_reboot() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        forget(&mut client, memories[7], ForgetMode::Soft).await;
        forget(&mut client, memories[8], ForgetMode::Hard).await;
        stop(server, client).await;

        let (server, mut client) = stack.boot().await;
        assert_no_lane_returns(&mut client, 7, memories[7]).await;
        assert_no_lane_returns(&mut client, 8, memories[8]).await;
        assert_every_lane_finds(&mut client, &[(9, memories[9])]).await;
        stop(server, client).await;
        assert_memory_text_matches_records(stack.data(), &by_word(&memories));
    }

    /// FollowedBy as GRAPH_FETCH reports it.
    const WIRE_FOLLOWED_BY: u8 = 5;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_forgotten_memory_leaves_the_graph_with_every_edge_that_touched_it() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let mut events = Subscription::open(&server, SPACE).await;
        let memories = encode_first(&mut client, 3).await;
        events.link_events(&memories).await;
        let [a, b, c] = [memories[0], memories[1], memories[2]].map(memory_bytes);

        let before = client.memory_graph(SPACE).await;
        assert!(
            before.edges.iter().any(|edge| edge.kind == WIRE_FOLLOWED_BY
                && (edge.from_id == b || edge.to_id == b)),
            "the middle memory is linked in its session before its forget: {before:?}"
        );

        forget(&mut client, memories[1], ForgetMode::Soft).await;
        let after = client.memory_graph(SPACE).await;
        let nodes: BTreeSet<[u8; 16]> = after.nodes.iter().map(|node| node.id).collect();
        assert!(
            !nodes.contains(&b),
            "the forgotten memory is no node: {after:?}"
        );
        assert!(nodes.contains(&a) && nodes.contains(&c), "{after:?}");
        assert!(
            after
                .edges
                .iter()
                .all(|edge| edge.from_id != b && edge.to_id != b),
            "no edge touches the forgotten memory: {after:?}"
        );
        stop(server, client).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_memory_forgotten_then_re_encoded_with_identical_text_is_found_only_by_its_new_id() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        let old = memories[2];
        forget(&mut client, old, ForgetMode::Soft).await;
        let new = encode(&mut client, 2).await;
        assert_ne!(
            new, old,
            "a forgotten memory is never the target of a content hit"
        );
        assert_every_lane_finds(&mut client, &[(2, new)]).await;
        for cue in [WORDS[2], ALIASES[2]] {
            assert!(
                !ids(&recall(&mut client, cue).await).contains(&old),
                "{cue}"
            );
        }
        stop(server, client).await;

        let rows = memory_rows(stack.data());
        assert!(rows[&old].is_tombstoned());
        assert!(rows[&new].is_active());
        let lexical = DiskLexical::open(stack.data());
        assert_eq!(lexical.memory_hits(WORDS[2]), BTreeSet::from([new]));
        assert_eq!(lexical.memory_docs(), MEMORIES as u64);
        // The reader holds the shard store; the vector read opens it again.
        drop(lexical);
        let (pointed, queued) = vector_state(stack.data(), &[new]);
        assert_eq!(pointed, BTreeSet::from([new]));
        assert_eq!(queued, 0);
    }
}

// ---------------------------------------------------------------------------
// After MEMORY_SUPERSEDE.
// ---------------------------------------------------------------------------

mod supersede {
    use super::*;

    /// The replacement carries a keyword of its own, so each lane can tell
    /// the two memories apart.
    const REPLACEMENT_WORD: usize = 15;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_superseded_memory_is_returned_by_no_lane_and_its_replacement_is() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        let old = memories[1];
        let new = supersede(&mut client, old, &text(REPLACEMENT_WORD)).await;

        assert_no_lane_returns(&mut client, 1, old).await;
        assert_every_lane_finds(&mut client, &[(REPLACEMENT_WORD, new)]).await;
        stop(server, client).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_supersede_moves_the_lexical_document_to_the_replacement_and_links_both_rows() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        let old = memories[0];
        let new = supersede(&mut client, old, &text(REPLACEMENT_WORD)).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        stop(server, client).await;

        let rows = memory_rows(stack.data());
        assert!(
            rows[&old].is_active(),
            "a superseded row stays active, counted and readable under its replacement"
        );
        assert_eq!(rows[&old].superseded_by(), Some(MemoryId::from_raw(new)));
        assert_eq!(rows[&new].supersedes(), Some(MemoryId::from_raw(old)));
        let mut words = by_word(&memories);
        words.insert(new, REPLACEMENT_WORD);
        assert_memory_text_matches_records(stack.data(), &words);
        let (pointed, queued) = vector_state(stack.data(), &[new]);
        assert_eq!(
            pointed,
            BTreeSet::from([new]),
            "the replacement is embedded"
        );
        assert_eq!(queued, 0);
    }
}

// ---------------------------------------------------------------------------
// After a reopen, and after an index publish that lags its records.
// ---------------------------------------------------------------------------

mod reopen {
    use super::*;

    fn stack_with_recovery_logs() -> Stack {
        static LOGS: std::sync::Once = std::sync::Once::new();
        LOGS.call_once(|| {
            tracing_subscriber::fmt()
                .with_env_filter("brain_server::shard::tantivy_recovery=warn")
                .with_ansi(false)
                .try_init()
                .expect("install recovery tracing");
        });
        Stack::new()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_clean_reboot_leaves_every_lane_and_the_memory_text_index_as_they_were() {
        let stack = stack_with_recovery_logs();
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        stop(server, client).await;
        assert_memory_text_matches_records(stack.data(), &by_word(&memories));

        let (server, mut client) = stack.boot().await;
        let all: Vec<(usize, u128)> = memories.iter().copied().enumerate().collect();
        assert_every_lane_finds(&mut client, &all).await;
        stop(server, client).await;
        assert_memory_text_matches_records(stack.data(), &by_word(&memories));
        let (pointed, queued) = vector_state(stack.data(), &memories);
        assert_eq!(pointed.len(), MEMORIES);
        assert_eq!(queued, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_graph_write_leaves_the_memory_text_coverage_level_with_the_records() {
        let stack = stack_with_recovery_logs();
        let (server, mut client) = stack.create().await;
        encode_first(&mut client, 3).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        let types = support_derived::declare_fixture_vocabulary(&server, SPACE, SUBJECT).await;
        client
            .create_entity(SPACE, SUBJECT, types.person, "Ada Byron")
            .await;
        stop(server, client).await;

        assert_memory_text_coverage_at_frontier(stack.data());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_clean_stop_after_writes_that_change_no_memory_text_leaves_the_coverage_level_with_the_records(
    ) {
        let stack = stack_with_recovery_logs();
        let (server, mut client) = stack.create().await;
        encode_first(&mut client, 3).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        stop(server, client).await;

        let (server, mut client) = stack.boot().await;
        let types = support_derived::declare_fixture_vocabulary(&server, SPACE, SUBJECT).await;
        client
            .create_entity(SPACE, SUBJECT, types.person, "Ada Byron")
            .await;
        stop(server, client).await;

        assert_memory_text_coverage_at_frontier(stack.data());
    }

    fn assert_memory_text_coverage_at_frontier(data: &Path) {
        use brain_index::tantivy_shard::LexicalCoverage;
        use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;
        use brain_server::shard::tantivy_recovery::lexical_identity;

        let (identity, records) = active_records(data, SPACE, None);
        let db = MetadataDb::open(&records).expect("open stopped generation records");
        let txn = db.read_txn().expect("read generation records");
        let next_lsn = txn
            .open_table(NEXT_LSN_TABLE)
            .expect("open record frontier")
            .get(())
            .expect("read record frontier")
            .expect("applied writes")
            .value();

        let disk = DiskLexical::open(data);
        let physical = lexical_identity(identity).expect("lexical generation identity");
        let startup = SpaceLexical::open_generation(disk.dirs.as_ref(), disk.address, physical)
            .expect("open generation lexical indexes");
        let memory = &startup.lexical.memory_text;
        let coverage = LexicalCoverage::load(&memory.index, physical, memory.scope)
            .expect("load memory text coverage");
        assert_eq!(coverage, LexicalCoverage::Complete(next_lsn - 1));
    }

    /// Copy every file of `dir` into `into`.
    fn copy_files(dir: &Path, into: &Path) {
        std::fs::create_dir_all(into).expect("snapshot directory");
        for entry in std::fs::read_dir(dir).expect("read index directory") {
            let entry = entry.expect("index entry");
            if entry.file_type().expect("entry type").is_file() {
                std::fs::copy(entry.path(), into.join(entry.file_name())).expect("copy index file");
            }
        }
    }

    /// Replace the files of `live` with the files of `snapshot`, keeping the
    /// directory itself.
    fn restore_files(snapshot: &Path, live: &Path) {
        for entry in std::fs::read_dir(live).expect("read live index") {
            let entry = entry.expect("live entry");
            if entry.file_type().expect("entry type").is_file() {
                std::fs::remove_file(entry.path()).expect("remove live index file");
            }
        }
        copy_files(snapshot, live);
    }

    /// The first five memories are published to the memory-text index; the
    /// next five are applied to the records only: the index the disk holds is
    /// the one committed before them, as when a process dies between its
    /// records commit and its index commit.
    async fn index_behind_records(stack: &Stack) -> (Vec<u128>, Vec<u128>) {
        let snapshot = tempfile::tempdir().expect("index snapshot");
        let (server, mut client) = stack.create().await;
        let published = encode_first(&mut client, 5).await;
        stop(server, client).await;
        let live = DiskLexical::open(stack.data()).memory_dir();
        copy_files(&live, snapshot.path());

        let (server, mut client) = stack.boot().await;
        let mut unpublished = Vec::new();
        for index in 5..10 {
            unpublished.push(encode(&mut client, index).await);
        }
        client.wait_embedded(SPACE, SUBJECT).await;
        stop(server, client).await;
        restore_files(snapshot.path(), &live);
        assert_eq!(
            DiskLexical::open(stack.data()).memory_docs(),
            5,
            "the restored index predates the last five memories"
        );
        (published, unpublished)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_index_behind_its_records_still_answers_every_acknowledged_memory_lexically() {
        let stack = stack_with_recovery_logs();
        let (published, unpublished) = index_behind_records(&stack).await;

        let (server, mut client) = stack.boot().await;
        for (index, memory) in published.iter().chain(&unpublished).copied().enumerate() {
            recall_until_found(
                &mut client,
                WORDS[index],
                memory,
                RetrieverNameWire::Lexical,
            )
            .await;
        }
        stop(server, client).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_index_behind_its_records_holds_every_active_memory_once_the_space_reopens_and_writes(
    ) {
        let stack = stack_with_recovery_logs();
        let (published, unpublished) = index_behind_records(&stack).await;

        let (server, mut client) = stack.boot().await;
        let next = encode(&mut client, 10).await;
        recall_until_found(&mut client, WORDS[10], next, RetrieverNameWire::Lexical).await;
        stop(server, client).await;

        let mut memories = published;
        memories.extend(unpublished);
        memories.push(next);
        assert_memory_text_matches_records(stack.data(), &by_word(&memories));
    }
}

// ---------------------------------------------------------------------------
// After WAL replay of an encode that synced and never applied.
// ---------------------------------------------------------------------------

#[cfg(feature = "wal-crash-test-hooks")]
mod wal_replay {
    use super::*;

    /// The data directory of the child that dies after its first synced write.
    const CHILD_ENV: &str = "BRAIN_DEEP_DERIVED_INDEXES_CHILD";
    const CHILD_TEST: &str = "wal_replay::derived_indexes_crash_child";
    const MARKER: &str = "deep-derived-indexes.marker";
    /// The memory the child writes.
    const CRASHED: usize = 5;

    struct KillOnDrop(std::process::Child);

    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    /// The crashing child: boots paused after its first synced space write,
    /// encodes [`CRASHED`]'s memory, and exits once that record has synced.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn derived_indexes_crash_child() {
        let Ok(data) = std::env::var(CHILD_ENV) else {
            return;
        };
        support_harness::install_multi_namespace_bounds();
        let data = Path::new(&data);
        let marker = data.join(MARKER);
        let server = support_harness::start_with_real_keystore_with_dispatcher_paused_after_sync(
            data,
            &marker,
            keyword_dispatcher(),
            |config| config,
        )
        .await;
        let mut client = Client::connect(&server, &[SPACE.namespace]).await;
        tokio::spawn(async move {
            client.encode(SPACE, SUBJECT, &text(CRASHED)).await;
        });
        let started = Instant::now();
        while !marker.is_file() {
            assert!(started.elapsed() < POLL_DEADLINE, "the encode never synced");
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        std::process::exit(0);
    }

    async fn crash_after_sync(data: &Path) {
        let marker = data.join(MARKER);
        let _ = std::fs::remove_file(&marker);
        let mut child = KillOnDrop(
            std::process::Command::new(std::env::current_exe().expect("test executable"))
                .args(["--exact", CHILD_TEST, "--nocapture"])
                .env(CHILD_ENV, data)
                .spawn()
                .expect("start crashing child"),
        );
        let started = Instant::now();
        let status = loop {
            if let Some(status) = child.0.try_wait().expect("poll child") {
                break status;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE * 2,
                "the child never synced"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        };
        assert!(status.success(), "the child exited with {status}");
        assert_eq!(
            support_derived::held_record_kind(data, &marker),
            brain_storage::wal::WalRecordKind::SpaceEncode,
            "the record synced and never applied is the child's ENCODE"
        );
    }

    /// Five applied memories, then a sixth whose record synced and whose
    /// process died before applying it. Answers the five.
    async fn synced_not_applied(stack: &Stack) -> Vec<u128> {
        let (server, mut client) = stack.create().await;
        let applied = encode_first(&mut client, CRASHED).await;
        // Every follow-up of the applied writes (embedding, links,
        // extraction) lands first, so the child's first synced space record
        // is its own ENCODE.
        client.wait_settled(SPACE, SUBJECT).await;
        stop(server, client).await;
        crash_after_sync(stack.data()).await;
        assert_eq!(
            memory_rows(stack.data()).len(),
            CRASHED,
            "the synced encode was never applied"
        );
        applied
    }

    /// The one memory replay added beyond `applied`.
    fn replayed(data: &Path, applied: &[u128]) -> u128 {
        let rows = memory_rows(data);
        let added: Vec<u128> = rows
            .keys()
            .copied()
            .filter(|id| !applied.contains(id))
            .collect();
        assert_eq!(
            added.len(),
            1,
            "replay applies the synced encode exactly once"
        );
        added[0]
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_encode_synced_before_a_crash_replays_once_into_every_lane() {
        let stack = Stack::new();
        let applied = synced_not_applied(&stack).await;

        let (server, mut client) = stack.boot().await;
        client.wait_embedded(SPACE, SUBJECT).await;
        stop(server, client).await;
        let crashed = replayed(stack.data(), &applied);
        let (pointed, queued) = vector_state(stack.data(), &[crashed]);
        assert_eq!(
            pointed,
            BTreeSet::from([crashed]),
            "the replayed memory is embedded"
        );
        assert_eq!(queued, 0);

        let (server, mut client) = stack.boot().await;
        assert_every_lane_finds(&mut client, &[(CRASHED, crashed)]).await;
        let mut all: Vec<(usize, u128)> = applied.iter().copied().enumerate().collect();
        all.push((CRASHED, crashed));
        assert_every_lane_finds(&mut client, &all).await;
        stop(server, client).await;
        assert_eq!(
            memory_rows(stack.data()).len(),
            CRASHED + 1,
            "a reboot replays nothing twice"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_encode_replayed_after_a_crash_reaches_the_memory_text_index() {
        let stack = Stack::new();
        let applied = synced_not_applied(&stack).await;

        let (server, client) = stack.boot().await;
        stop(server, client).await;
        let crashed = replayed(stack.data(), &applied);
        let mut words = by_word(&applied);
        words.insert(crashed, CRASHED);
        assert_memory_text_matches_records(stack.data(), &words);
    }
}

// ---------------------------------------------------------------------------
// The lexical index's stamp: a stale index never opens Ready.
// ---------------------------------------------------------------------------

mod lexical_stamp {
    use super::*;
    use brain_index::tantivy_shard::{active_lexical_language, BRAIN_TOKENIZER_NAME};

    fn foreign_language() -> &'static str {
        if active_lexical_language() == "turkish" {
            "english"
        } else {
            "turkish"
        }
    }

    fn writer(index: &tantivy::Index) -> tantivy::IndexWriter<tantivy::TantivyDocument> {
        index
            .writer_with_num_threads(
                1,
                usize::try_from(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES)
                    .expect("writer heap fits usize"),
            )
            .expect("open memory-text writer")
    }

    /// Re-commit the memory-text index of a stopped server under a payload
    /// naming another stemming language.
    fn restamp_language(data: &Path) {
        let lexical = DiskLexical::open(data);
        let startup =
            SpaceLexical::open(lexical.dirs.as_ref(), lexical.address).expect("open lexical");
        let index = &startup.lexical.memory_text.index;
        let payload = index
            .load_metas()
            .expect("memory-text metas")
            .payload
            .expect("a committed index carries its stamp");
        let active = format!("\"lexical_language\":\"{}\"", active_lexical_language());
        assert!(
            payload.contains(&active),
            "the stamp names its language: {payload}"
        );
        let foreign = payload.replace(
            &active,
            &format!("\"lexical_language\":\"{}\"", foreign_language()),
        );
        let mut writer = writer(index);
        let mut commit = writer.prepare_commit().expect("prepare restamp");
        commit.set_payload(&foreign);
        commit.commit().expect("commit restamp");
    }

    async fn encoded_space(stack: &Stack) -> Vec<u128> {
        let (server, mut client) = stack.create().await;
        let memories = encode_first(&mut client, MEMORIES).await;
        stop(server, client).await;
        memories
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_index_stamped_with_another_stemming_language_opens_as_needing_a_rebuild() {
        let stack = Stack::new();
        encoded_space(&stack).await;
        restamp_language(stack.data());

        let status = DiskLexical::open(stack.data()).memory_status();
        assert!(
            matches!(
                &status,
                IndexStatus::NeedsRebuild {
                    reason: brain_index::TantivyRebuildReason::LexicalLanguageMismatch { found, .. }
                } if found == foreign_language()
            ),
            "{status:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn boot_rebuilds_an_index_stamped_with_another_language_from_the_records() {
        let stack = Stack::new();
        let memories = encoded_space(&stack).await;
        restamp_language(stack.data());

        let (server, mut client) = stack.boot().await;
        for (index, memory) in memories.iter().copied().enumerate() {
            recall_until_found(
                &mut client,
                WORDS[index],
                memory,
                RetrieverNameWire::Lexical,
            )
            .await;
        }
        stop(server, client).await;
        assert_memory_text_matches_records(stack.data(), &by_word(&memories));
    }

    /// A memory whose words the active analyzer stems.
    const INFLECTED: &str = "The engineers were running diagnostics";

    /// Rewrite every document of the stopped server's memory-text index with
    /// an unstemmed analyzer and stamp the analyzer that emitted its terms.
    fn reindex_unstemmed(data: &Path, memories: &[(u128, String)]) {
        use tantivy::tokenizer::{LowerCaser, SimpleTokenizer, TextAnalyzer};

        let lexical = DiskLexical::open(data);
        let startup =
            SpaceLexical::open(lexical.dirs.as_ref(), lexical.address).expect("open lexical");
        let index = &startup.lexical.memory_text.index;
        let payload = index
            .load_metas()
            .expect("memory-text metas")
            .payload
            .expect("a committed index carries its stamp");
        let mut analyzer = TextAnalyzer::builder(SimpleTokenizer::default())
            .filter(LowerCaser)
            .build();
        let fingerprint =
            brain_index::tantivy_shard::tokenizer::analyzer_fingerprint(&mut analyzer);
        let mut payload: serde_json::Value =
            serde_json::from_str(&payload).expect("parse commit stamp");
        payload["analyzer_fingerprint"] = serde_json::json!(fingerprint);
        index.tokenizers().register(BRAIN_TOKENIZER_NAME, analyzer);
        let schema = index.schema();
        let id_field = schema.get_field("memory_id").expect("memory_id field");
        let text_field = schema.get_field("text").expect("text field");
        let mut writer = writer(index);
        writer.delete_all_documents().expect("clear memory text");
        for (memory, text) in memories {
            let mut document = tantivy::TantivyDocument::default();
            document.add_bytes(id_field, &MemoryId::from_raw(*memory).to_be_bytes());
            document.add_text(text_field, text);
            writer
                .add_document(document)
                .expect("add unstemmed document");
        }
        let mut commit = writer.prepare_commit().expect("prepare reindex");
        commit.set_payload(&payload.to_string());
        commit.commit().expect("commit reindex");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_index_whose_terms_another_analyzer_emitted_does_not_open_ready() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let memory = client.encode(SPACE, SUBJECT, INFLECTED).await.memory_id;
        stop(server, client).await;
        assert_eq!(
            DiskLexical::open(stack.data()).memory_hits("running"),
            BTreeSet::from([memory]),
            "the active analyzer finds its own document"
        );

        reindex_unstemmed(stack.data(), &[(memory, INFLECTED.to_owned())]);
        let lexical = DiskLexical::open(stack.data());
        let status = lexical.memory_status();
        assert!(
            matches!(status, IndexStatus::NeedsRebuild { .. }),
            "an index holding terms the active analyzer never emits must be rebuilt: {status:?}"
        );
        drop(lexical);
        let (server, client) = stack.boot().await;
        stop(server, client).await;
        let lexical = DiskLexical::open(stack.data());
        assert_eq!(lexical.memory_hits("running"), BTreeSet::from([memory]));
    }
}

// ---------------------------------------------------------------------------
// Boundaries: an empty space, one memory, memories sharing one vector.
// ---------------------------------------------------------------------------

mod boundaries {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_empty_space_answers_every_lane_empty_across_a_reboot_and_then_finds_its_first_memory(
    ) {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        for cue in [WORDS[0], ALIASES[0]] {
            assert!(recall(&mut client, cue).await.is_empty(), "{cue}");
        }
        stop(server, client).await;
        assert!(memory_rows(stack.data()).is_empty());

        let (server, mut client) = stack.boot().await;
        for cue in [WORDS[0], ALIASES[0]] {
            assert!(
                recall(&mut client, cue).await.is_empty(),
                "{cue} after a reboot"
            );
        }
        let first = encode(&mut client, 0).await;
        assert_every_lane_finds(&mut client, &[(0, first)]).await;
        stop(server, client).await;
        assert_memory_text_matches_records(stack.data(), &by_word(&[first]));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_single_memory_space_is_found_by_both_lanes_and_holds_nothing_after_its_forget() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let only = encode(&mut client, 0).await;
        assert_every_lane_finds(&mut client, &[(0, only)]).await;
        forget(&mut client, only, ForgetMode::Hard).await;
        assert_no_lane_returns(&mut client, 0, only).await;
        stop(server, client).await;

        let lexical = DiskLexical::open(stack.data());
        assert_eq!(lexical.memory_docs(), 0, "the index holds no document");
        assert!(lexical.memory_hits(WORDS[0]).is_empty());
        // The reader holds the shard store; the vector read opens it again.
        drop(lexical);
        let (pointed, queued) = vector_state(stack.data(), &[only]);
        assert!(pointed.is_empty());
        assert_eq!(queued, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn memories_sharing_one_vector_are_all_returned_by_the_semantic_lane() {
        let stack = Stack::new();
        let (server, mut client) = stack.create().await;
        let mut shared = BTreeSet::new();
        for suffix in ["north", "south", "east"] {
            let text = format!("Ledger entry {} filed {suffix}.", WORDS[4]);
            shared.insert(client.encode(SPACE, SUBJECT, &text).await.memory_id);
        }
        encode_first(&mut client, 3).await;
        client.wait_embedded(SPACE, SUBJECT).await;

        let started = Instant::now();
        loop {
            let hits = recall(&mut client, ALIASES[4]).await;
            let semantic: BTreeSet<u128> = hits
                .iter()
                .filter(|hit| {
                    hit.contributing_retrievers
                        .contains(&RetrieverNameWire::Semantic)
                })
                .map(|hit| hit.memory_id)
                .collect();
            if shared.is_subset(&semantic) {
                assert!(
                    hits.iter()
                        .take(shared.len())
                        .all(|hit| shared.contains(&hit.memory_id)),
                    "the identical vectors outrank every orthogonal one: {hits:?}"
                );
                break;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE,
                "the semantic lane returned {semantic:?}, not every one of {shared:?}"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
        stop(server, client).await;
        let (pointed, _) = vector_state(stack.data(), &shared.iter().copied().collect::<Vec<_>>());
        assert_eq!(pointed, shared);
    }
}

// ---------------------------------------------------------------------------
// Statement vectors: exactly the space's embeddable claims.
// ---------------------------------------------------------------------------

mod statement_vectors {
    use super::*;
    use brain_metadata::SpaceWork;
    use brain_protocol::{
        EvidenceRefWire, StatementCreateRequest, StatementKindWire, StatementObjectWire,
        StatementRetractRequest, StatementValueWire,
    };
    use support_derived::{open_copy, wait_hint_cleared};

    const CLAIMS: Space = Space::new("tenant_deep_derived_claims", "claims");
    const ENTITY: &str = "A. Johnson";
    /// Names its entity as the subject of a fact with no object, so the
    /// space's statements are the claims a test creates.
    const EVIDENCE: &str = "The notebook belongs to A. Johnson.";
    const PREDICATE: &str = "collects";
    const VALUES: [&str; 3] = ["relic", "jasper", "baseline"];

    /// The statement suites share one fixture provider process.
    static HARNESS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    struct Claims {
        data: TempDir,
        copies: TempDir,
        dispatcher: Arc<KeywordDispatcher>,
        provider: support_extraction_provider::Provider,
    }

    impl Claims {
        async fn new() -> Self {
            support_harness::install_multi_namespace_bounds();
            Self {
                provider: support_compose::composer().await,
                data: tempfile::tempdir().expect("isolated data"),
                copies: tempfile::tempdir().expect("store copies"),
                dispatcher: KeywordDispatcher::new(
                    &[(VALUES[0], 1), (VALUES[1], 2), (VALUES[2], 3)],
                    MODEL,
                ),
            }
        }

        async fn boot(&self) -> (Server, Client) {
            let server = support_compose::start_with_statement_vectors(
                self.data.path(),
                &[CLAIMS.namespace],
                &self.provider,
                self.dispatcher.clone(),
                |cfg| {
                    cfg.statement_vectors.width = 256;
                    cfg.retrieval.query_embed_hedge_ms = 0;
                    cfg.workers.extractor.interval_ms = 50;
                },
            )
            .await;
            let token = server.mint_with_may_act(
                "svc",
                CLAIMS.id(),
                brain_metadata::api_keys::bits::ACT_AS | support_compose::GRANT,
                vec![CLAIMS.namespace.into()],
            );
            let client = Client::connect_with_token(&server, &token).await;
            (server, client)
        }

        /// Create the space, declare the claim predicate, and extract the
        /// entity the claims are about.
        async fn create(&self) -> (Server, Client, [u8; 16], u128) {
            let (server, mut client) = self.boot().await;
            client.create_space(CLAIMS, SUBJECT).await;
            let mut actor = CLAIMS.act_as(SUBJECT).expect("exact space");
            actor.grant |= support_compose::GRANT;
            let (_, declared) = client
                .call(RequestBody::SchemaUpload(
                    brain_protocol::SchemaUploadRequest {
                        schema_document: format!(
                            "{}define predicate {PREDICATE} {{ kind: Fact object: Value<text> }}\n",
                            support_compose::names_schema(CLAIMS.namespace)
                        ),
                        dry_run: false,
                        act_as: Some(actor),
                        scope: brain_protocol::SchemaScope::Space,
                    },
                ))
                .await;
            support_compose::assert_declared(&declared);
            let mut events = Subscription::open(&server, CLAIMS).await;
            let encoded = client.encode(CLAIMS, SUBJECT, EVIDENCE).await;
            events.wait_for_settlement(encoded.lsn).await;
            let (entity, _) = client.extracted_entity(CLAIMS, ENTITY).await;
            (server, client, entity, encoded.memory_id)
        }

        async fn wait_vectors_settled(&self) {
            wait_hint_cleared(
                self.data.path(),
                CLAIMS.namespace,
                CLAIMS.id(),
                SpaceWork::StatementVectors,
                self.copies.path(),
            )
            .await;
        }

        /// Durable statement vectors and queued statement embeddings, read
        /// from a copy of the generation records of a stopped server: a live
        /// generation commits non-durably and its file is current only after
        /// a checkpoint, which the shutdown takes.
        fn counts(&self) -> (u64, u64) {
            let (_, records) = active_records(self.data.path(), CLAIMS, Some(self.copies.path()));
            let db = open_copy(&records, self.copies.path()).expect("copy generation records");
            let txn = db.read_txn().expect("read copied records");
            (
                brain_metadata::statement_vector_count(&txn).expect("count statement vectors"),
                brain_metadata::statement_embed_queue_len(&txn).expect("count queued claims"),
            )
        }
    }

    async fn create_claim(
        client: &mut Client,
        entity: [u8; 16],
        evidence: u128,
        value: &str,
    ) -> [u8; 16] {
        let request = RequestBody::StatementCreate(StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject: entity,
            predicate: format!("{}:{PREDICATE}", CLAIMS.namespace),
            object: StatementObjectWire::Value(StatementValueWire::Text(value.into())),
            confidence: 0.9,
            evidence: EvidenceRefWire::Inline(vec![memory_bytes(evidence)]),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            act_as: CLAIMS.act_as(SUBJECT),
        });
        match client.call(request).await {
            (_, ResponseBody::StatementCreate(created)) => created.statement_id,
            (opcode, body) => panic!("STATEMENT_CREATE failed: opcode={opcode:#06x} {body:?}"),
        }
    }

    /// Retract `id` on a key of the space's own, as an editor does.
    async fn retract(server: &Server, id: [u8; 16]) {
        let token = server.mint(
            CLAIMS.namespace,
            CLAIMS.id(),
            brain_metadata::api_keys::bits::FULL | brain_metadata::api_keys::bits::RESOLVE,
        );
        let mut editor = Client::connect_with_token(server, &token).await;
        let request = RequestBody::StatementRetract(StatementRetractRequest {
            statement_id: id,
            reason: brain_core::TombstoneReason::UserRequest as u8,
            reason_message: "entered in error".into(),
            act_as: None,
        });
        match editor.call(request).await {
            (_, ResponseBody::StatementRetract(_)) => {}
            (opcode, body) => panic!("STATEMENT_RETRACT failed: opcode={opcode:#06x} {body:?}"),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_created_claim_holds_exactly_one_statement_vector_and_none_stays_queued() {
        let _harness = HARNESS.lock().await;
        let claims = Claims::new().await;
        let (server, mut client, entity, evidence) = claims.create().await;
        for value in VALUES {
            create_claim(&mut client, entity, evidence, value).await;
        }
        claims.wait_vectors_settled().await;
        stop(server, client).await;
        assert_eq!(claims.counts(), (VALUES.len() as u64, 0));

        // A reboot neither loses a vector nor embeds a claim twice.
        let embedded = claims.dispatcher.calls_matching(names_a_claim);
        let (server, client) = claims.boot().await;
        claims.wait_vectors_settled().await;
        stop(server, client).await;
        assert_eq!(claims.counts(), (VALUES.len() as u64, 0));
        assert_eq!(
            claims.dispatcher.calls_matching(names_a_claim),
            embedded,
            "no claim is embedded again after a reboot"
        );
    }

    fn names_a_claim(text: &str) -> bool {
        VALUES.iter().any(|value| text.ends_with(value))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_retracted_claim_holds_no_statement_vector_from_its_retraction_on() {
        let _harness = HARNESS.lock().await;
        let claims = Claims::new().await;
        let (server, mut client, entity, evidence) = claims.create().await;
        let mut ids = Vec::new();
        for value in VALUES {
            ids.push(create_claim(&mut client, entity, evidence, value).await);
        }
        claims.wait_vectors_settled().await;
        stop(server, client).await;
        assert_eq!(claims.counts(), (VALUES.len() as u64, 0));

        let (server, client) = claims.boot().await;
        retract(&server, ids[1]).await;
        stop(server, client).await;
        assert_eq!(
            claims.counts(),
            (VALUES.len() as u64 - 1, 0),
            "the retraction drops the claim's vector and queues nothing"
        );

        let (server, client) = claims.boot().await;
        claims.wait_vectors_settled().await;
        stop(server, client).await;
        assert_eq!(
            claims.counts(),
            (VALUES.len() as u64 - 1, 0),
            "across a reboot"
        );
    }
}
