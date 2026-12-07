use super::*;
use brain_core::{NamespaceId, SpaceId};
use brain_metadata::InMemoryEntityKeys;
use brain_protocol::{
    MemoryInspectRequest, MemoryListDirWire, MemoryListSortWire, MemoryListTimeAxisWire,
};

fn caller(permissions: u32) -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::from([7u8; 16]),
        [0u8; 16],
        [0u8; 16],
        String::new(),
        permissions,
    )
}

fn get() -> RequestBody {
    RequestBody::StatementGet(StatementGetRequest {
        statement_id: [4; 16],
        follow_supersession: false,
        act_as: None,
    })
}

fn history() -> RequestBody {
    RequestBody::StatementHistory(StatementHistoryRequest {
        anchor_id: [4; 16],
        include_tombstoned: false,
        limit: 10,
        cursor: Vec::new(),
        act_as: None,
    })
}

fn list(limit: u32) -> RequestBody {
    RequestBody::StatementList(StatementListRequest {
        subject: [1; 16],
        predicate: String::new(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: false,
        include_tombstoned: false,
        limit,
        cursor: Vec::new(),
        act_as: None,
    })
}

fn memory_list(limit: u32) -> RequestBody {
    RequestBody::MemoryList(MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Desc,
        limit,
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
    })
}

/// A generation key source that holds no key.
fn no_keys(_: Option<SubjectId>) -> Result<InMemoryEntityKeys, GenerationKeyError> {
    Err(GenerationKeyError::ScopeMismatch)
}

#[test]
fn memory_and_statement_reads_are_served_by_the_exact_generation() {
    assert!(NativeSpaceRead::serves(&memory_list(10)));
    assert!(NativeSpaceRead::serves(&get()));
    assert!(NativeSpaceRead::serves(&history()));
    assert!(NativeSpaceRead::serves(&list(10)));
    assert!(!NativeSpaceRead::serves(&RequestBody::MemoryInspect(
        MemoryInspectRequest {
            memory_id: 1,
            act_as: None,
        }
    )));
    assert!(!NativeSpaceRead::serves(&RequestBody::StatementTombstone(
        brain_protocol::StatementTombstoneRequest {
            statement_id: [4; 16],
            reason: 0,
            reason_message: String::new(),
            request_id: [3; 16],
            act_as: None,
        }
    )));
}

#[test]
fn statement_read_requires_the_recall_permission() {
    let bits = brain_metadata::api_keys::bits::ENCODE;
    for body in [get(), memory_list(10)] {
        let error = NativeSpaceRead::prepare(&caller(bits), body).unwrap_err();
        assert!(matches!(error, OpError::Unauthorized(_)), "{error:?}");
    }
    let error = NativeSpaceRead::prepare(
        &caller(brain_metadata::api_keys::bits::FULL),
        RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id: 1,
            act_as: None,
        }),
    )
    .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
}

#[test]
fn reads_of_an_empty_generation_find_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let txn = db.read_txn().unwrap();
    let scope = RowScope::new(NamespaceId::from(3u32), SpaceId::from([7u8; 16]));
    let prepare = |body| {
        NativeSpaceRead::prepare(&caller(brain_metadata::api_keys::bits::FULL), body).unwrap()
    };

    for body in [get(), history()] {
        let error = prepare(body).read(&txn, scope, no_keys).unwrap_err();
        assert!(matches!(error, OpError::NotFound { .. }), "{error:?}");
    }
    let ResponseBody::StatementList(page) = prepare(list(10)).read(&txn, scope, no_keys).unwrap()
    else {
        panic!("a STATEMENT_LIST answers a list page");
    };
    assert!(page.items.is_empty());
    assert!(page.next_cursor.is_empty());

    let error = prepare(list(0)).read(&txn, scope, no_keys).unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");

    let ResponseBody::MemoryList(page) =
        prepare(memory_list(10)).read(&txn, scope, no_keys).unwrap()
    else {
        panic!("a MEMORY_LIST answers a list page");
    };
    assert!(page.items.is_empty());
    assert!(page.next_cursor.is_empty());
    let error = prepare(memory_list(0))
        .read(&txn, scope, no_keys)
        .unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
}
