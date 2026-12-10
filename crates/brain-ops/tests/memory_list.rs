//! MEMORY_LIST pagination and validation against published generation records.

#![cfg(target_os = "linux")]

use std::{num::NonZeroU64, sync::Arc};

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId, TrustTier};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::tables::memory::{
    space_timeline_key, MemoryMetadata, MemorySubject, MEMORIES_BY_SPACE_TIMELINE_TABLE,
    MEMORIES_TABLE,
};
use brain_metadata::tables::memory_payload::{seal, MemoryKeying, MemoryPayloadClass};
use brain_metadata::tables::text::TEXTS_TABLE;
use brain_metadata::{RowScope, SpacePlacements};
use brain_ops::{NativeSpaceRead, OpError, RequestCaller};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    MemoryListDirWire, MemoryListRequest, MemoryListResponseFrame, MemoryListSortWire,
    MemoryListTimeAxisWire,
};
use brain_storage::SpaceGenerationPaths;

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::PublishedSpace;

struct MockDispatcher;

impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, byte) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*byte) / 255.0;
            }
            Ok(v)
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(self.embed(t).await?);
            }
            Ok(out)
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

fn records(fixture: &PublishedSpace, space: SpaceId) -> redb::Database {
    let stores = &fixture.context_for(space).executor.stores;
    let catalog = stores.catalog();
    let locator = catalog.lookup(fixture.namespace()).unwrap();
    let tenant = stores.get(fixture.namespace()).unwrap();
    let placement = SpacePlacements::new(tenant.db(), locator.uuid(), NonZeroU64::MIN)
        .unwrap()
        .lookup(space)
        .unwrap()
        .unwrap();
    let paths = SpaceGenerationPaths::new(
        catalog.shard_root(),
        &locator,
        placement.intent().identity(),
    )
    .unwrap();
    redb::Database::open(paths.records()).unwrap()
}

fn read(
    fixture: &PublishedSpace,
    caller: RequestCaller,
    body: RequestBody,
) -> Result<ResponseBody, OpError> {
    let space = caller.space_id;
    let request = NativeSpaceRead::prepare(&caller, body)?;
    fixture.read(space).with_scoped_snapshot(
        |error| OpError::Internal(error.to_string()),
        |txn, scope| request.read(txn, scope, &fixture_entity_keys()),
    )
}

const SPACE_A: &str = "primary";
const SPACE_B: &str = "secondary";

fn build_fixture() -> PublishedSpace {
    PublishedSpace::new(Arc::new(MockDispatcher), &[SPACE_A, SPACE_B])
}

fn seed_memories(
    fixture: &PublishedSpace,
    space: SpaceId,
    texts: &[String],
    unreadable_slot: Option<u64>,
) -> Vec<u128> {
    let namespace = fixture.namespace();
    let scope = RowScope::new(namespace, space);
    let db = records(fixture, space);
    let txn = db.begin_write().unwrap();
    let keys = fixture_entity_keys();
    let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
    let mut timeline = txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
    let mut payloads = txn.open_table(TEXTS_TABLE).unwrap();
    let ids = texts
        .iter()
        .enumerate()
        .map(|(index, text)| {
            let ordinal = index as u64 + 1;
            let slot = if space == fixture.space(SPACE_B) {
                ordinal + 1000
            } else {
                ordinal
            };
            let id = MemoryId::pack(namespace.raw(), slot, 1);
            let row = MemoryMetadata::new_active(
                id,
                namespace,
                space,
                SessionId::DEFAULT,
                slot,
                id.version(),
                Some(MemorySubject::new(FIXTURE_SUBJECT).unwrap()),
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                u32::try_from(text.len()).unwrap(),
                slot,
            );
            let key = space_timeline_key(namespace.raw(), space.into(), slot, 0, id.to_be_bytes());
            let bytes = if unreadable_slot == Some(ordinal) {
                &[0xff]
            } else {
                text.as_bytes()
            };
            let keying = MemoryKeying::of_row(scope, &row).unwrap();
            let sealed = seal(Some(&keys), &keying, MemoryPayloadClass::Text, bytes).unwrap();
            memories.insert(id.to_be_bytes(), &row).unwrap();
            timeline.insert(key.as_slice(), ()).unwrap();
            payloads.insert(id.to_be_bytes(), sealed).unwrap();
            id.raw()
        })
        .collect();
    drop((memories, timeline, payloads));
    txn.commit().unwrap();
    ids
}

fn list_req() -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Desc,
        limit: 100,
        cursor: Vec::new(),
        kinds: Vec::new(),
        include_tombstoned: false,
        time_axis: MemoryListTimeAxisWire::Created,
        from_unix_nanos: 0,
        to_unix_nanos: 0,
        salience_min: 0.0,
        salience_max: 1.0,
        text_contains: String::new(),
        act_as: None,
    }
}

fn list(
    fixture: &PublishedSpace,
    caller: RequestCaller,
    req: MemoryListRequest,
) -> MemoryListResponseFrame {
    match read(fixture, caller, RequestBody::MemoryList(req)).unwrap() {
        ResponseBody::MemoryList(frame) => frame,
        other => panic!("expected MemoryList response, got {other:?}"),
    }
}

/// Full enumeration across keyset pages returns every memory exactly once,
/// with no duplicates and no skips, and the last page carries an empty
/// cursor.
#[test]
fn paginates_full_corpus_without_dup_or_skip() {
    let fix = build_fixture();
    let caller = || fix.caller(fix.space(SPACE_A), FULL);

    const N: usize = 25;
    let texts: Vec<_> = (0..N).map(|i| format!("memory number {i}")).collect();
    let encoded = seed_memories(&fix, fix.space(SPACE_A), &texts, None);

    // Page through with a small limit to force multiple keyset seeks.
    let mut seen: Vec<u128> = Vec::new();
    let mut cursor = Vec::new();
    let mut pages = 0;
    loop {
        let mut req = list_req();
        req.limit = 7;
        req.cursor = cursor.clone();
        let frame = list(&fix, caller(), req);
        assert!(frame.is_final, "each MEMORY_LIST frame is final in v1");
        assert!(frame.items.len() <= 7, "page must not exceed limit");
        for it in &frame.items {
            seen.push(it.memory_id);
        }
        pages += 1;
        if frame.next_cursor.is_empty() {
            break;
        }
        cursor = frame.next_cursor;
        assert!(pages < 100, "pagination must terminate");
    }

    assert!(
        pages >= 4,
        "25 items at limit 7 should span >=4 pages, got {pages}"
    );

    // No duplicates.
    let mut dedup = seen.clone();
    dedup.sort_unstable();
    dedup.dedup();
    assert_eq!(
        dedup.len(),
        seen.len(),
        "no memory_id may repeat across pages"
    );

    // Exact set equality with what we encoded (no skips).
    let mut want = encoded.clone();
    want.sort_unstable();
    assert_eq!(
        dedup, want,
        "enumeration must return exactly the encoded set"
    );
}

#[test]
fn large_text_pages_fit_the_byte_budget_and_resume() {
    let fix = build_fixture();
    let caller = || fix.caller(fix.space(SPACE_A), FULL);

    let text = "x".repeat(1024 * 1024);
    let texts = vec![text.clone(); 30];
    let mut expected = seed_memories(&fix, fix.space(SPACE_A), &texts, None);

    let budget = brain_protocol::MAX_PAYLOAD_BYTES - brain_protocol::MAX_PAYLOAD_BYTES / 4;
    let mut req = list_req();
    let mut seen = Vec::new();
    let mut first_page_len = 0;
    for page_index in 0..expected.len() {
        let frame = list(&fix, caller(), req.clone());
        assert!(!frame.items.is_empty());
        if page_index == 0 {
            first_page_len = frame.items.len();
            assert!(first_page_len < expected.len());
            assert!(!frame.next_cursor.is_empty());
        }
        for item in &frame.items {
            assert_eq!(item.text.len(), text.len());
            seen.push(item.memory_id);
        }
        req.cursor.clone_from(&frame.next_cursor);
        assert!(ResponseBody::MemoryList(frame).encode().len() <= budget);
        if req.cursor.is_empty() {
            break;
        }
    }

    assert!(req.cursor.is_empty(), "pagination must terminate");
    expected.reverse();
    assert_eq!(seen, expected);

    let first_unsent = MemoryId::from_raw(expected[first_page_len]);
    let corrupt_space = fix.space(SPACE_B);
    seed_memories(&fix, corrupt_space, &texts, Some(first_unsent.slot()));
    let caller = || fix.caller(corrupt_space, FULL);
    let first = list(&fix, caller(), list_req());
    assert_eq!(first.items.len(), first_page_len);
    let mut resume = list_req();
    resume.cursor = first.next_cursor;
    let err = read(&fix, caller(), RequestBody::MemoryList(resume))
        .expect_err("unreadable text must refuse the page that admits it");
    assert!(matches!(err, OpError::Internal(message) if message.starts_with("text read:")));
}

#[test]
fn small_texts_fill_the_requested_hundred_rows() {
    let fix = build_fixture();
    let caller = || fix.caller(fix.space(SPACE_A), FULL);

    let texts: Vec<_> = (0..101).map(|i| format!("memory {i}")).collect();
    seed_memories(&fix, fix.space(SPACE_A), &texts, None);

    let first = list(&fix, caller(), list_req());
    assert_eq!(first.items.len(), 100);
    assert!(!first.next_cursor.is_empty());

    let mut req = list_req();
    req.cursor = first.next_cursor;
    let last = list(&fix, caller(), req);
    assert_eq!(last.items.len(), 1);
    assert!(last.next_cursor.is_empty());
    assert!(first
        .items
        .iter()
        .all(|item| item.memory_id != last.items[0].memory_id));
}

/// Changing a filter between the cursor mint and the resume request is
/// rejected as a stale cursor — the resumed page would otherwise belong to
/// a different result set.
#[test]
fn stale_cursor_rejected_on_filter_change() {
    let fix = build_fixture();
    let caller = || fix.caller(fix.space(SPACE_A), FULL);

    let texts: Vec<_> = (0..10).map(|i| format!("item {i}")).collect();
    seed_memories(&fix, fix.space(SPACE_A), &texts, None);

    let mut req = list_req();
    req.limit = 3;
    let frame = list(&fix, caller(), req);
    assert!(!frame.next_cursor.is_empty(), "expected a non-empty cursor");
    let cursor = frame.next_cursor;

    // Resume with a DIFFERENT filter (salience floor changed) → stale.
    let mut changed = list_req();
    changed.limit = 3;
    changed.cursor = cursor.clone();
    changed.salience_min = 0.4;
    let outcome = read(&fix, caller(), RequestBody::MemoryList(changed));
    let err = outcome.expect_err("filter change must reject the cursor");
    assert!(
        format!("{err}").contains("stale_cursor"),
        "expected stale_cursor error, got {err}"
    );

    // Same filter resumes fine.
    let mut same = list_req();
    same.limit = 3;
    same.cursor = cursor;
    assert!(!list(&fix, caller(), same).items.is_empty());
}

/// The kind filter narrows to the requested kinds; a kind that no memory
/// has yields an empty page.
#[test]
fn kind_filter_narrows_results() {
    let fix = build_fixture();
    let caller = || fix.caller(fix.space(SPACE_A), FULL);

    let texts: Vec<_> = (0..5).map(|i| format!("fact {i}")).collect();
    seed_memories(&fix, fix.space(SPACE_A), &texts, None);

    // Discover the kinds present in the space.
    let all = list(&fix, caller(), list_req());
    assert_eq!(all.items.len(), 5);
    let present: std::collections::BTreeSet<u8> = all.items.iter().map(|i| i.kind).collect();

    // Filtering to every present kind returns everything.
    let mut req = list_req();
    req.kinds = present
        .iter()
        .map(|&k| match k {
            0 => brain_protocol::MemoryKindWire::Episodic,
            1 => brain_protocol::MemoryKindWire::Semantic,
            _ => brain_protocol::MemoryKindWire::Consolidated,
        })
        .collect();
    let filtered = list(&fix, caller(), req);
    assert_eq!(filtered.items.len(), 5, "all present kinds return all rows");

    // Filtering to an absent kind returns nothing.
    let absent = [
        brain_protocol::MemoryKindWire::Episodic,
        brain_protocol::MemoryKindWire::Semantic,
        brain_protocol::MemoryKindWire::Consolidated,
    ]
    .into_iter()
    .find(|k| !present.contains(&(*k as u8)));
    if let Some(k) = absent {
        let mut req = list_req();
        req.kinds = vec![k];
        let none = list(&fix, caller(), req);
        assert!(none.items.is_empty(), "absent-kind filter must be empty");
    }
}

/// The created time-range filter admits only rows whose `created_at` falls
/// in `[from, to]`.
#[test]
fn created_time_range_filter() {
    let fix = build_fixture();
    let caller = || fix.caller(fix.space(SPACE_A), FULL);

    let texts: Vec<_> = (0..6).map(|i| format!("dated {i}")).collect();
    seed_memories(&fix, fix.space(SPACE_A), &texts, None);

    // Ascending so we can pick a middle window by created_at.
    let mut all_req = list_req();
    all_req.dir = MemoryListDirWire::Asc;
    let all = list(&fix, caller(), all_req);
    assert_eq!(all.items.len(), 6);
    let times: Vec<u64> = all.items.iter().map(|i| i.created_at_unix_nanos).collect();

    // Window bounding the middle rows (indices 1..=4 inclusive).
    let from = times[1];
    let to = times[4];
    let mut req = list_req();
    req.dir = MemoryListDirWire::Asc;
    req.from_unix_nanos = from;
    req.to_unix_nanos = to;
    let frame = list(&fix, caller(), req);
    for it in &frame.items {
        assert!(
            it.created_at_unix_nanos >= from && it.created_at_unix_nanos <= to,
            "row {} outside [{from}, {to}]",
            it.created_at_unix_nanos
        );
    }
    // Every row in the window must be present.
    let want: Vec<u128> = all.items[1..=4].iter().map(|it| it.memory_id).collect();
    let got: std::collections::BTreeSet<u128> = frame.items.iter().map(|it| it.memory_id).collect();
    for id in want {
        assert!(got.contains(&id), "windowed row {id} missing");
    }
}

/// The salience-range filter excludes rows outside `[min, max]`.
#[test]
fn salience_range_filter() {
    let fix = build_fixture();
    let caller = || fix.caller(fix.space(SPACE_A), FULL);

    let texts: Vec<_> = (0..4).map(|i| format!("sal {i}")).collect();
    seed_memories(&fix, fix.space(SPACE_A), &texts, None);

    let all = list(&fix, caller(), list_req());
    assert_eq!(all.items.len(), 4);
    let sal = all.items[0].salience;

    // A floor just above the assigned salience empties the result.
    let mut high = list_req();
    high.salience_min = (sal + 0.1).min(1.0);
    let none = list(&fix, caller(), high);
    assert!(
        none.items.is_empty(),
        "floor above salience {sal} must be empty"
    );

    // A ceiling just below empties it too.
    let mut low = list_req();
    low.salience_max = (sal - 0.1).max(0.0);
    let none = list(&fix, caller(), low);
    assert!(
        none.items.is_empty(),
        "ceiling below salience must be empty"
    );
}

#[test]
fn rejects_non_finite_salience_bounds() {
    let fix = build_fixture();
    let caller = || fix.caller(fix.space(SPACE_A), FULL);

    for (min, max, expected_field) in [
        (f32::NAN, 1.0, "salience_min"),
        (0.0, f32::NAN, "salience_max"),
        (f32::NEG_INFINITY, 1.0, "salience_min"),
        (0.0, f32::INFINITY, "salience_max"),
    ] {
        let mut req = list_req();
        req.salience_min = min;
        req.salience_max = max;
        let err = read(&fix, caller(), RequestBody::MemoryList(req))
            .expect_err("non-finite salience must be rejected");
        assert!(matches!(err, OpError::InvalidField { field, .. } if field == expected_field));
    }
}

#[test]
fn kinds_filter_accepts_64_entries_and_rejects_65() {
    let fix = build_fixture();
    let caller = || fix.caller(fix.space(SPACE_A), FULL);

    let mut req = list_req();
    req.kinds = vec![brain_protocol::MemoryKindWire::Episodic; 64];
    let frame = list(&fix, caller(), req.clone());
    assert!(frame.items.is_empty());

    req.kinds.push(brain_protocol::MemoryKindWire::Episodic);
    let err =
        read(&fix, caller(), RequestBody::MemoryList(req)).expect_err("65 kinds must be rejected");
    assert!(matches!(err, OpError::InvalidField { field, .. } if field == "kinds"));
}

/// A second space's memories are never returned to the first space, even
/// inside the same namespace.
#[test]
fn scope_isolation_between_spaces() {
    let fix = build_fixture();

    let a_mem = seed_memories(&fix, fix.space(SPACE_A), &["space A private".into()], None)[0];
    let b_mem = seed_memories(&fix, fix.space(SPACE_B), &["space B private".into()], None)[0];
    assert_ne!(a_mem, b_mem);

    let a_view = list(&fix, fix.caller(fix.space(SPACE_A), FULL), list_req());
    let a_ids: Vec<u128> = a_view.items.iter().map(|it| it.memory_id).collect();
    assert!(a_ids.contains(&a_mem), "A must see its own memory");
    assert!(
        !a_ids.contains(&b_mem),
        "SCOPE BREACH: A's list returned B's memory"
    );

    let b_view = list(&fix, fix.caller(fix.space(SPACE_B), FULL), list_req());
    let b_ids: Vec<u128> = b_view.items.iter().map(|it| it.memory_id).collect();
    assert!(b_ids.contains(&b_mem), "B must see its own memory");
    assert!(
        !b_ids.contains(&a_mem),
        "SCOPE BREACH: B's list returned A's memory"
    );
}

/// Enumerating an space with no memories yields an empty page with an
/// empty cursor.
#[test]
fn empty_result_when_no_memories() {
    let fix = build_fixture();

    let frame = list(&fix, fix.caller(fix.space(SPACE_A), FULL), list_req());
    assert!(frame.items.is_empty(), "no memories → empty page");
    assert!(
        frame.next_cursor.is_empty(),
        "empty page → exhausted cursor"
    );
    assert_eq!(frame.cumulative_count, 0);
    assert!(frame.is_final);
}

/// Rejects an out-of-range limit.
#[test]
fn rejects_bad_limit() {
    let fix = build_fixture();

    let mut req = list_req();
    req.limit = 0;
    let err = read(
        &fix,
        fix.caller(fix.space(SPACE_A), FULL),
        RequestBody::MemoryList(req),
    )
    .expect_err("limit 0 must be rejected");
    assert!(format!("{err}").contains("limit"));

    let mut req = list_req();
    req.limit = 101;
    let err = read(
        &fix,
        fix.caller(fix.space(SPACE_A), FULL),
        RequestBody::MemoryList(req),
    )
    .expect_err("limit 101 must be rejected");
    assert!(format!("{err}").contains("limit"));
}
