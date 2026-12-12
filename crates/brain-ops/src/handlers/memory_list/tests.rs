use brain_metadata::tables::memory::space_timeline_key;
use brain_metadata::RowScope;
use brain_protocol::{
    MemoryKindWire, MemoryListDirWire, MemoryListRequest, MemoryListSortWire,
    MemoryListTimeAxisWire,
};

use super::{decode_cursor, encode_cursor, filter_signature, CURSOR_LEN};
use crate::error::OpError;

const SCOPE_A: RowScope = RowScope {
    namespace_id: 7,
    space_id_bytes: [0xA1; 16],
};
const SCOPE_B: RowScope = RowScope {
    namespace_id: 7,
    space_id_bytes: [0xB2; 16],
};

fn request() -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Desc,
        limit: 2,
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

fn key_in(scope: RowScope) -> [u8; super::SPACE_TIMELINE_KEY_LEN] {
    space_timeline_key(
        scope.namespace_id,
        scope.space_id_bytes,
        1_700_000_000_000_000_000,
        0,
        [0x5C; 16],
    )
}

fn minted(scope: RowScope, req: &MemoryListRequest) -> Vec<u8> {
    encode_cursor(req, &filter_signature(req), &key_in(scope))
}

fn opened(
    cursor: &[u8],
    scope: RowScope,
    req: &MemoryListRequest,
) -> Result<[u8; super::SPACE_TIMELINE_KEY_LEN], OpError> {
    decode_cursor(cursor, scope, req, &filter_signature(req))
}

fn refusal(result: Result<[u8; super::SPACE_TIMELINE_KEY_LEN], OpError>) -> String {
    match result {
        Err(OpError::InvalidRequest(message)) => message,
        other => panic!("expected an InvalidRequest refusal, got {other:?}"),
    }
}

#[test]
fn memory_list_cursor_round_trips() {
    let req = request();
    let cursor = minted(SCOPE_A, &req);
    assert_eq!(cursor.len(), CURSOR_LEN);
    assert_eq!(opened(&cursor, SCOPE_A, &req).unwrap(), key_in(SCOPE_A));

    // The page size is not part of the result set.
    let mut wider = req.clone();
    wider.limit = 50;
    assert_eq!(opened(&cursor, SCOPE_A, &wider).unwrap(), key_in(SCOPE_A));
}

#[test]
fn memory_list_cursor_refuses_every_flipped_byte() {
    let req = request();
    let cursor = minted(SCOPE_A, &req);
    for index in 0..cursor.len() {
        let mut altered = cursor.clone();
        altered[index] ^= 0x01;
        assert_eq!(
            refusal(opened(&altered, SCOPE_A, &req)),
            "malformed cursor",
            "byte {index} was flipped"
        );
    }
}

#[test]
fn memory_list_cursor_refuses_a_flipped_position_byte() {
    let req = request();
    let mut cursor = minted(SCOPE_A, &req);
    // The last byte of the timeline key: the memory id disambiguator.
    let position = super::CURSOR_BODY_LEN - 1;
    cursor[position] ^= 0x80;
    assert_eq!(refusal(opened(&cursor, SCOPE_A, &req)), "malformed cursor");
}

#[test]
fn memory_list_cursor_refuses_another_scope() {
    let req = request();
    let cursor = minted(SCOPE_A, &req);
    assert_eq!(
        refusal(opened(&cursor, SCOPE_B, &req)),
        "cursor does not belong to the caller's tenant"
    );

    let other_namespace = RowScope {
        namespace_id: SCOPE_A.namespace_id + 1,
        space_id_bytes: SCOPE_A.space_id_bytes,
    };
    assert_eq!(
        refusal(opened(&cursor, other_namespace, &req)),
        "cursor does not belong to the caller's tenant"
    );
}

#[test]
fn memory_list_cursor_is_stale_after_a_direction_or_filter_change() {
    let req = request();
    let cursor = minted(SCOPE_A, &req);

    let mut changed = Vec::new();
    let mut asc = req.clone();
    asc.dir = MemoryListDirWire::Asc;
    changed.push(asc);
    let mut tombstoned = req.clone();
    tombstoned.include_tombstoned = true;
    changed.push(tombstoned);
    let mut kinds = req.clone();
    kinds.kinds = vec![MemoryKindWire::Episodic];
    changed.push(kinds);
    let mut ranged = req.clone();
    ranged.from_unix_nanos = 1;
    changed.push(ranged);
    let mut band = req.clone();
    band.salience_max = 0.99;
    changed.push(band);

    for changed_req in changed {
        let message = refusal(opened(&cursor, SCOPE_A, &changed_req));
        assert!(
            message.starts_with("stale_cursor"),
            "{changed_req:?} refused with {message}"
        );
    }
}

#[test]
fn memory_list_cursor_refuses_malformed_bytes() {
    let req = request();
    let cursor = minted(SCOPE_A, &req);
    for bad in [
        Vec::new(),
        vec![0xFF],
        cursor[..cursor.len() - 1].to_vec(),
        [cursor.as_slice(), &[0]].concat(),
        vec![0xA5; cursor.len()],
    ] {
        assert_eq!(refusal(opened(&bad, SCOPE_A, &req)), "malformed cursor");
    }
}
