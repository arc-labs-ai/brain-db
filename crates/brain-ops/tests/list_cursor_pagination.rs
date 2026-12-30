//! Keyset pagination of entities, statements and relations in a published space.

#![cfg(target_os = "linux")]

use brain_metadata::StatementWriteTransaction;
use redb::ReadableTable;
use std::{collections::BTreeSet, num::NonZeroU64, sync::Arc};

use brain_core::{
    EntityId, EntityKind, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, Polarity, Relation,
    RelationId, SessionId, SourceGroup, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits::FULL;
use brain_metadata::entity::ops::{put_assertion_entity, MentionWrite, OPEN_ASSERTION_ENTITY_TYPE};
use brain_metadata::relation::{ops::relation_create, types::relation_type_intern_or_get};
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::tables::entity_mention::{
    fixture_entity_keys, AttributeIntent, MentionPayload, FIXTURE_SUBJECT,
};
use brain_metadata::tables::memory::{MemoryVersion, MEMORIES_TABLE};
use brain_metadata::tables::relation::RelationAttribution;
use brain_metadata::tables::scope::DeclScope;
use brain_metadata::{RowScope, SpacePlacements};
use brain_ops::{NativeSpaceRead, OpError, RequestCaller};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EntityListRequest, EntityListResponseFrame, RelationListFromRequest,
    RelationListFromResponseFrame, RelationListToRequest, RelationListToResponseFrame,
    StatementListRequest, StatementListResponseFrame,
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
    let resident = fixture.read(space);
    resident.with_scoped_snapshot(
        |error| OpError::Internal(error.to_string()),
        |txn, scope| request.read(txn, scope, resident.identity(), &fixture_entity_keys()),
    )
}

const SPACE: &str = "graph";

fn build_fixture() -> PublishedSpace {
    PublishedSpace::new(Arc::new(MockDispatcher), &[SPACE])
}

fn seed_entity(txn: &redb::WriteTransaction, scope: RowScope, id: u32, name: &str) -> [u8; 16] {
    let id = EntityId::from_bytes((u128::from(id) + 1).to_be_bytes());
    let mention = MentionWrite {
        subject: Some(FIXTURE_SUBJECT),
        session: SessionId::NONE,
        memory_id: MemoryId::from_raw(1),
        recorded_at_unix_nanos: 1,
        payload: MentionPayload::new(name, AttributeIntent::Set(Vec::new())),
    };
    put_assertion_entity(
        txn,
        &fixture_entity_keys(),
        scope,
        id,
        OPEN_ASSERTION_ENTITY_TYPE,
        EntityKind::new("person").as_ref(),
        &mention,
    )
    .unwrap();
    id.to_bytes()
}

/// A transaction whose graph edits publish as one WAL member at the next WAL
/// position when it commits with `commit_fixture_graph`; reads see only
/// published versions.
fn begin_graph(db: &redb::Database, scope: RowScope) -> StatementWriteTransaction {
    let txn = StatementWriteTransaction::begin(db, None).unwrap();
    txn.begin_fixture_graph(scope);
    txn
}

/// The resident memory every seeded claim cites, published with the
/// transaction. A claim is listed only while it cites a live source.
fn seed_source(txn: &StatementWriteTransaction, scope: RowScope) -> MemoryId {
    let source = MemoryId::pack(scope.namespace_id, 900, 1);
    brain_metadata::test_support::write_memory(txn, scope, source).unwrap();
    brain_metadata::test_support::write_memory_text(txn, source, "evidence");
    let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
    let row = memories.get(source.to_be_bytes()).unwrap().unwrap().value();
    MemoryVersion::write_head(txn, &mut memories, &row).unwrap();
    source
}

/// Create one claim about `subject`, cited by `source`.
fn seed_statement(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    source: MemoryId,
    subject: [u8; 16],
    predicate: &str,
    value: &str,
) -> [u8; 16] {
    let predicate = predicate_intern_or_get(
        txn,
        DeclScope::base(published_space::NAMESPACE_NAME),
        predicate,
        1,
        1,
    )
    .unwrap();
    let statement = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(EntityId::from_bytes(subject)),
        predicate,
        StatementObject::Value(StatementValue::Text(value.into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.95,
        EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            source,
            SourceGroup::from_group_id(1),
            0.95,
            1,
            ExtractorId::from(0),
        )]),
        ExtractorId::from(0),
        1,
        1,
    );
    txn.create_authored_fact(
        scope,
        SessionId::NONE,
        &statement,
        &fixture_entity_keys(),
        1,
    )
    .unwrap()
    .stored_id(statement.id)
    .to_bytes()
}

fn seed_relation(
    txn: &redb::WriteTransaction,
    scope: RowScope,
    from: [u8; 16],
    to: [u8; 16],
) -> [u8; 16] {
    let relation_type = relation_type_intern_or_get(
        txn,
        DeclScope::base(published_space::NAMESPACE_NAME),
        "knows",
        1,
        1,
    )
    .unwrap();
    relation_create(
        txn,
        scope,
        &RelationAttribution::Unattributed,
        SessionId::NONE,
        &Relation::new_root(
            RelationId::new(),
            relation_type,
            EntityId::from_bytes(from),
            EntityId::from_bytes(to),
            0.95,
            Vec::new(),
            ExtractorId::from(0),
            1,
            false,
        ),
        1,
    )
    .unwrap()
    .to_bytes()
}

fn entity_page(fix: &PublishedSpace, c: RequestCaller, limit: u32, cursor: Vec<u8>) -> Page {
    let req = EntityListRequest {
        entity_type_id: 0,
        name_prefix: String::new(),
        kind: "person".into(),
        mention_count_min: 0,
        include_tombstoned: false,
        include_merged: false,
        limit,
        cursor,
        act_as: None,
    };
    let outcome = read(fix, c, RequestBody::EntityList(req)).expect("entity_list read");
    match outcome {
        ResponseBody::EntityList(EntityListResponseFrame {
            items, next_cursor, ..
        }) => Page {
            ids: items.into_iter().map(|i| i.entity.entity_id).collect(),
            next_cursor,
        },
        other => panic!("expected EntityList, got {other:?}"),
    }
}

fn statement_page(
    fix: &PublishedSpace,
    c: RequestCaller,
    subject: [u8; 16],
    limit: u32,
    cursor: Vec<u8>,
) -> Page {
    let req = StatementListRequest {
        subject,
        predicate: String::new(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: true,
        include_tombstoned: false,
        limit,
        cursor,
        act_as: None,
    };
    let outcome = read(fix, c, RequestBody::StatementList(req)).expect("statement_list read");
    match outcome {
        ResponseBody::StatementList(StatementListResponseFrame {
            items, next_cursor, ..
        }) => Page {
            ids: items.into_iter().map(|s| s.statement_id).collect(),
            next_cursor,
        },
        other => panic!("expected StatementList, got {other:?}"),
    }
}

fn relation_from_page(
    fix: &PublishedSpace,
    c: RequestCaller,
    from: [u8; 16],
    limit: u32,
    cursor: Vec<u8>,
) -> Page {
    let req = RelationListFromRequest {
        from_entity: from,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        include_tombstoned: false,
        limit,
        cursor,
        act_as: None,
    };
    let outcome =
        read(fix, c, RequestBody::RelationListFrom(req)).expect("relation_list_from read");
    match outcome {
        ResponseBody::RelationListFrom(RelationListFromResponseFrame {
            items,
            next_cursor,
            ..
        }) => Page {
            ids: typed_relation_ids(items),
            next_cursor,
        },
        other => panic!("expected RelationListFrom, got {other:?}"),
    }
}

fn relation_to_page(
    fix: &PublishedSpace,
    c: RequestCaller,
    to: [u8; 16],
    limit: u32,
    cursor: Vec<u8>,
) -> Page {
    let req = RelationListToRequest {
        to_entity: to,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        include_tombstoned: false,
        limit,
        cursor,
        act_as: None,
    };
    let outcome = read(fix, c, RequestBody::RelationListTo(req)).expect("relation_list_to read");
    match outcome {
        ResponseBody::RelationListTo(RelationListToResponseFrame {
            items, next_cursor, ..
        }) => Page {
            ids: typed_relation_ids(items),
            next_cursor,
        },
        other => panic!("expected RelationListTo, got {other:?}"),
    }
}

fn typed_relation_ids(items: Vec<brain_protocol::RelationView>) -> Vec<[u8; 16]> {
    items
        .into_iter()
        .map(|row| row.identity.relation_id)
        .collect()
}

struct Page {
    ids: Vec<[u8; 16]>,
    next_cursor: Vec<u8>,
}

/// Assert the walked pages tile `expected` exactly: same set, no
/// duplicates, and only the last page carries an empty cursor.
fn assert_tiles(pages: &[Vec<[u8; 16]>], limit: usize, expected: &BTreeSet<[u8; 16]>) {
    let mut seen: Vec<[u8; 16]> = Vec::new();
    for (i, page) in pages.iter().enumerate() {
        let is_last = i + 1 == pages.len();
        if !is_last {
            assert_eq!(page.len(), limit, "non-final page must be full");
        }
        assert!(!page.is_empty(), "no empty pages before exhaustion");
        seen.extend(page.iter().copied());
    }
    // (a) exactly once each — no duplicate across pages.
    let unique: BTreeSet<[u8; 16]> = seen.iter().copied().collect();
    assert_eq!(unique.len(), seen.len(), "a row appeared on two pages");
    // (b) no gaps / no overlaps versus the full expected set.
    assert_eq!(&unique, expected, "pages did not tile the full set");
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

const LIMIT: u32 = 3;
const N: u32 = 7; // 7 rows over a limit of 3 → pages of 3, 3, 1.

#[test]
fn entity_list_pages_cover_every_row_once() {
    let fix = build_fixture();
    let space = fix.space(SPACE);
    let c = || fix.caller(space, FULL);
    let scope = RowScope::new(fix.namespace(), space);
    let db = records(&fix, space);
    let txn = begin_graph(&db, scope);

    let mut expected = BTreeSet::new();
    for i in 0..N {
        let id = seed_entity(&txn, scope, i, &format!("Person {i}"));
        expected.insert(id);
    }

    txn.commit_fixture_graph(scope, 1, &fixture_entity_keys());
    drop(db);

    let mut pages: Vec<Vec<[u8; 16]>> = Vec::new();
    let mut cursor = Vec::new();
    loop {
        let page = entity_page(&fix, c(), LIMIT, cursor);
        let next = page.next_cursor.clone();
        pages.push(page.ids);
        if next.is_empty() {
            break;
        }
        cursor = next;
    }
    assert_tiles(&pages, LIMIT as usize, &expected);
    assert!(
        pages.last().unwrap().len() < LIMIT as usize
            || pages.len() * (LIMIT as usize) == N as usize,
        "final page short",
    );

    // (d) A malformed cursor is rejected.
    let bad = EntityListRequest {
        entity_type_id: 0,
        name_prefix: String::new(),
        kind: "person".into(),
        mention_count_min: 0,
        include_tombstoned: false,
        include_merged: false,
        limit: LIMIT,
        cursor: vec![9, 9, 9],
        act_as: None,
    };
    assert!(read(&fix, c(), RequestBody::EntityList(bad)).is_err());
}

#[test]
fn statement_list_pages_cover_every_row_once() {
    let fix = build_fixture();
    let space = fix.space(SPACE);
    let c = || fix.caller(space, FULL);
    let scope = RowScope::new(fix.namespace(), space);
    let db = records(&fix, space);
    let txn = begin_graph(&db, scope);

    let subject = seed_entity(&txn, scope, 1000, "Subject");
    let source = seed_source(&txn, scope);
    let mut expected = BTreeSet::new();
    for i in 0..N {
        // Distinct predicate per statement so each stays a separate
        // current Fact (no supersession / consolidation collapse).
        let id = seed_statement(
            &txn,
            scope,
            source,
            subject,
            &format!("attr{i}"),
            &format!("value {i}"),
        );
        expected.insert(id);
    }

    txn.commit_fixture_graph(scope, 1, &fixture_entity_keys());
    drop(db);

    let mut pages: Vec<Vec<[u8; 16]>> = Vec::new();
    let mut cursor = Vec::new();
    loop {
        let page = statement_page(&fix, c(), subject, LIMIT, cursor);
        let next = page.next_cursor.clone();
        pages.push(page.ids);
        if next.is_empty() {
            break;
        }
        cursor = next;
    }
    assert_tiles(&pages, LIMIT as usize, &expected);

    let bad = StatementListRequest {
        subject,
        predicate: String::new(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: true,
        include_tombstoned: false,
        limit: LIMIT,
        cursor: vec![1, 2, 3, 4],
        act_as: None,
    };
    assert!(read(&fix, c(), RequestBody::StatementList(bad)).is_err());
}

/// Each of the 1,050 statements under one subject appears exactly once.
#[test]
fn statement_list_pages_past_one_thousand() {
    let fix = build_fixture();
    let space = fix.space(SPACE);
    let c = || fix.caller(space, FULL);
    let scope = RowScope::new(fix.namespace(), space);
    let db = records(&fix, space);
    let txn = begin_graph(&db, scope);

    let subject = seed_entity(&txn, scope, 1_000_000, "BigSubject");
    let source = seed_source(&txn, scope);
    const BIG: u32 = 1050; // strictly past the 1000-row ceiling.
    let mut expected = BTreeSet::new();
    for i in 0..BIG {
        let id = seed_statement(
            &txn,
            scope,
            source,
            subject,
            &format!("attr{i}"),
            &format!("value {i}"),
        );
        expected.insert(id);
    }
    assert_eq!(expected.len(), BIG as usize, "creates must be distinct");

    let page_limit: u32 = 250;
    txn.commit_fixture_graph(scope, 1, &fixture_entity_keys());
    drop(db);

    let mut pages: Vec<Vec<[u8; 16]>> = Vec::new();
    let mut cursor = Vec::new();
    loop {
        let page = statement_page(&fix, c(), subject, page_limit, cursor);
        let next = page.next_cursor.clone();
        pages.push(page.ids);
        if next.is_empty() {
            break;
        }
        cursor = next;
    }
    assert_tiles(&pages, page_limit as usize, &expected);
    // Must have needed more than four full pages of 250 — i.e. we
    // genuinely paged past 1000.
    let total: usize = pages.iter().map(Vec::len).sum();
    assert_eq!(total, BIG as usize, "every row past 1000 reachable");
    assert!(pages.len() >= 5, "should span > 1000 rows across pages");
}

/// Same reachability guarantee for the relation edge-index walk.
#[test]
fn relation_list_from_pages_past_one_thousand() {
    let fix = build_fixture();
    let space = fix.space(SPACE);
    let c = || fix.caller(space, FULL);
    let scope = RowScope::new(fix.namespace(), space);
    let db = records(&fix, space);
    let txn = begin_graph(&db, scope);

    let from = seed_entity(&txn, scope, 1_000_000, "BigFrom");
    const BIG: u32 = 1050;
    let mut expected = BTreeSet::new();
    for i in 0..BIG {
        let to = seed_entity(&txn, scope, 2_000_000 + i, &format!("To {i}"));
        let id = seed_relation(&txn, scope, from, to);
        expected.insert(id);
    }
    assert_eq!(expected.len(), BIG as usize, "creates must be distinct");

    let page_limit: u32 = 250;
    txn.commit_fixture_graph(scope, 1, &fixture_entity_keys());
    drop(db);

    let mut pages: Vec<Vec<[u8; 16]>> = Vec::new();
    let mut cursor = Vec::new();
    loop {
        let page = relation_from_page(&fix, c(), from, page_limit, cursor);
        let next = page.next_cursor.clone();
        pages.push(page.ids);
        if next.is_empty() {
            break;
        }
        cursor = next;
    }
    assert_tiles(&pages, page_limit as usize, &expected);
    let total: usize = pages.iter().map(Vec::len).sum();
    assert_eq!(total, BIG as usize, "every relation past 1000 reachable");
    assert!(pages.len() >= 5, "should span > 1000 rows across pages");
}

#[test]
fn relation_list_from_pages_cover_every_row_once() {
    let fix = build_fixture();
    let space = fix.space(SPACE);
    let c = || fix.caller(space, FULL);
    let scope = RowScope::new(fix.namespace(), space);
    let db = records(&fix, space);
    let txn = begin_graph(&db, scope);

    let from = seed_entity(&txn, scope, 1000, "From");
    let mut expected = BTreeSet::new();
    for i in 0..N {
        let to = seed_entity(&txn, scope, 2000 + i, &format!("To {i}"));
        let id = seed_relation(&txn, scope, from, to);
        expected.insert(id);
    }

    txn.commit_fixture_graph(scope, 1, &fixture_entity_keys());
    drop(db);

    let mut pages: Vec<Vec<[u8; 16]>> = Vec::new();
    let mut cursor = Vec::new();
    loop {
        let page = relation_from_page(&fix, c(), from, LIMIT, cursor);
        let next = page.next_cursor.clone();
        pages.push(page.ids);
        if next.is_empty() {
            break;
        }
        cursor = next;
    }
    assert_tiles(&pages, LIMIT as usize, &expected);

    let bad = RelationListFromRequest {
        from_entity: from,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        include_tombstoned: false,
        limit: LIMIT,
        cursor: vec![0xFF; 8],
        act_as: None,
    };
    assert!(read(&fix, c(), RequestBody::RelationListFrom(bad)).is_err());
}

#[test]
fn relation_list_to_pages_cover_every_row_once() {
    let fix = build_fixture();
    let space = fix.space(SPACE);
    let c = || fix.caller(space, FULL);
    let scope = RowScope::new(fix.namespace(), space);
    let db = records(&fix, space);
    let txn = begin_graph(&db, scope);

    let to = seed_entity(&txn, scope, 1000, "To");
    let mut expected = BTreeSet::new();
    for i in 0..N {
        let from = seed_entity(&txn, scope, 2000 + i, &format!("From {i}"));
        let id = seed_relation(&txn, scope, from, to);
        expected.insert(id);
    }

    txn.commit_fixture_graph(scope, 1, &fixture_entity_keys());
    drop(db);

    let mut pages: Vec<Vec<[u8; 16]>> = Vec::new();
    let mut cursor = Vec::new();
    loop {
        let page = relation_to_page(&fix, c(), to, LIMIT, cursor);
        let next = page.next_cursor.clone();
        pages.push(page.ids);
        if next.is_empty() {
            break;
        }
        cursor = next;
    }
    assert_tiles(&pages, LIMIT as usize, &expected);

    let bad = RelationListToRequest {
        to_entity: to,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        include_tombstoned: false,
        limit: LIMIT,
        cursor: vec![7; 40],
        act_as: None,
    };
    assert!(read(&fix, c(), RequestBody::RelationListTo(bad)).is_err());
}
