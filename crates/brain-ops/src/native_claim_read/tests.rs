use super::*;
use brain_core::{NamespaceId, SpaceId};
use brain_protocol::MemoryInspectRequest;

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

#[test]
fn statement_reads_are_served_by_the_exact_generation() {
    assert!(NativeClaimRead::serves(&get()));
    assert!(NativeClaimRead::serves(&history()));
    assert!(NativeClaimRead::serves(&list(10)));
    assert!(!NativeClaimRead::serves(&RequestBody::MemoryInspect(
        MemoryInspectRequest {
            memory_id: 1,
            act_as: None,
        }
    )));
    assert!(!NativeClaimRead::serves(&RequestBody::StatementTombstone(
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
    let error = NativeClaimRead::prepare(&caller(bits), get()).unwrap_err();
    assert!(matches!(error, OpError::Unauthorized(_)), "{error:?}");
    let error = NativeClaimRead::prepare(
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
fn statement_reads_of_a_generation_without_claims_find_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let txn = db.read_txn().unwrap();
    let scope = RowScope::new(NamespaceId::from(3u32), SpaceId::from([7u8; 16]));
    let prepare = |body| {
        NativeClaimRead::prepare(&caller(brain_metadata::api_keys::bits::FULL), body).unwrap()
    };

    for body in [get(), history()] {
        let error = prepare(body).read(&txn, scope).unwrap_err();
        assert!(matches!(error, OpError::NotFound { .. }), "{error:?}");
    }
    let ResponseBody::StatementList(page) = prepare(list(10)).read(&txn, scope).unwrap() else {
        panic!("a STATEMENT_LIST answers a list page");
    };
    assert!(page.items.is_empty());
    assert!(page.next_cursor.is_empty());

    let error = prepare(list(0)).read(&txn, scope).unwrap_err();
    assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
}
