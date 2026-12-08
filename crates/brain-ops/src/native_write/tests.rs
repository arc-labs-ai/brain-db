use super::*;
use brain_protocol::envelope::request::EncodeRequest;
use brain_protocol::MemoryInspectRequest;

fn caller() -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::from([7u8; 16]),
        [0u8; 16],
        [0u8; 16],
        String::new(),
        brain_metadata::api_keys::bits::FULL,
    )
}

fn forget(request_id: [u8; 16], memory_id: u128, txn_id: Option<[u8; 16]>) -> RequestBody {
    RequestBody::Forget(ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
        request_id,
        txn_id,
        act_as: None,
    })
}

fn link(request_id: [u8; 16], source: u128, target: u128) -> RequestBody {
    RequestBody::Link(LinkRequest {
        source,
        target,
        kind: EdgeKindWire::Supports,
        weight: 0.5,
        request_id,
        txn_id: None,
        act_as: None,
    })
}

#[test]
fn memory_writes_outside_a_transaction_are_single_operations() {
    assert_eq!(
        NativeMemoryWrite::of(&forget([1; 16], 9, None)),
        NativeMemoryWrite::SingleOperation
    );
    assert_eq!(
        NativeMemoryWrite::of(&link([1; 16], 1, 2)),
        NativeMemoryWrite::SingleOperation
    );
    assert_eq!(
        NativeMemoryWrite::of(&RequestBody::Unlink(UnlinkRequest {
            source: 1,
            target: 2,
            kind: EdgeKindWire::Supports,
            request_id: [1; 16],
            txn_id: None,
            act_as: None,
        })),
        NativeMemoryWrite::SingleOperation
    );
}

#[test]
fn transaction_operations_are_buffered_and_reads_write_nothing() {
    assert_eq!(
        NativeMemoryWrite::of(&forget([1; 16], 9, Some([2; 16]))),
        NativeMemoryWrite::Buffered
    );
    let encode = EncodeRequest {
        text: "x".into(),
        session_id: 0,
        request_id: [1; 16],
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    assert_eq!(
        NativeMemoryWrite::of(&RequestBody::Encode(encode.clone())),
        NativeMemoryWrite::Encode
    );
    assert_eq!(
        NativeMemoryWrite::of(&RequestBody::Encode(EncodeRequest {
            txn_id: Some([2; 16]),
            ..encode
        })),
        NativeMemoryWrite::Buffered
    );
    assert_eq!(
        NativeMemoryWrite::of(&RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id: 1,
            act_as: None,
        })),
        NativeMemoryWrite::None
    );
}

#[test]
fn statement_create_is_a_claim_and_statement_reads_write_nothing() {
    let create = RequestBody::StatementCreate(brain_protocol::StatementCreateRequest {
        kind: brain_protocol::StatementKindWire::Fact,
        subject: [1; 16],
        predicate: "test:predicate".into(),
        object: brain_protocol::StatementObjectWire::EntityRef([2; 16]),
        confidence: 0.9,
        evidence: brain_protocol::EvidenceRefWire::Inline(vec![]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        request_id: [3; 16],
        act_as: None,
    });
    assert_eq!(NativeMemoryWrite::of(&create), NativeMemoryWrite::Claim);
    assert_eq!(
        NativeMemoryWrite::of(&RequestBody::StatementGet(
            brain_protocol::StatementGetRequest {
                statement_id: [4; 16],
                follow_supersession: false,
                act_as: None,
            }
        )),
        NativeMemoryWrite::None
    );
}

#[test]
fn transaction_id_depends_only_on_the_request_id() {
    let first = NativeSingleOperation::prepare(&caller(), forget([3; 16], 9, None)).unwrap();
    let same_request = NativeSingleOperation::prepare(&caller(), link([3; 16], 1, 2)).unwrap();
    let other_request =
        NativeSingleOperation::prepare(&caller(), forget([4; 16], 9, None)).unwrap();
    assert_eq!(first.transaction_id(), same_request.transaction_id());
    assert_ne!(first.transaction_id(), other_request.transaction_id());
    assert_ne!(first.transaction_id().0.as_bytes(), &[3; 16]);
    assert!(!first.transaction_id().0.is_nil());
}

#[test]
fn prepare_refuses_transactions_missing_request_ids_and_bad_links() {
    for body in [
        forget([3; 16], 9, Some([2; 16])),
        forget([0; 16], 9, None),
        link([3; 16], 5, 5),
    ] {
        let error = NativeSingleOperation::prepare(&caller(), body).unwrap_err();
        assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
    }
}

#[test]
fn prepare_requires_the_forget_permission() {
    let caller = RequestCaller::from_scope(
        SpaceId::from([7u8; 16]),
        [0u8; 16],
        [0u8; 16],
        String::new(),
        brain_metadata::api_keys::bits::RECALL,
    );
    let error = NativeSingleOperation::prepare(&caller, forget([3; 16], 9, None)).unwrap_err();
    assert!(matches!(error, OpError::Unauthorized(_)), "{error:?}");
}

#[test]
fn a_member_carries_the_request_identity_and_its_stamp() {
    let operation = NativeSingleOperation::prepare(&caller(), forget([3; 16], 9, None)).unwrap();
    let member = operation.member_at(42);
    let TxnBufferOperation::Forget(forget) = member.operation() else {
        panic!("a FORGET commits a FORGET member");
    };
    assert_eq!(forget.request_id, [3; 16]);
    assert_eq!(forget.created_at_unix_nanos, 42);
    assert_eq!(forget.space_id, SpaceId::from([7u8; 16]));
    assert_ne!(forget.request_hash, [0; 32]);
}

#[test]
fn graph_creates_are_graph_writes_and_graph_edits_are_unsupported() {
    let entity = RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
        entity_type_id: 1,
        canonical_name: "Acme".into(),
        aliases: vec![],
        attributes_blob: vec![],
        session_id: 0,
        request_id: [1; 16],
        act_as: None,
    });
    let relation = RequestBody::RelationCreate(brain_protocol::RelationCreateRequest {
        relation_type: "test:works_at".into(),
        from_entity: [1; 16],
        to_entity: [2; 16],
        properties_blob: vec![],
        evidence: brain_protocol::EvidenceRefWire::Inline(vec![]),
        extractor_id: 0,
        confidence: 0.9,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        session_id: 0,
        request_id: [2; 16],
        act_as: None,
    });
    assert_eq!(NativeMemoryWrite::of(&entity), NativeMemoryWrite::Graph);
    assert_eq!(NativeMemoryWrite::of(&relation), NativeMemoryWrite::Graph);
    let entity_tombstone = RequestBody::EntityTombstone(brain_protocol::EntityTombstoneRequest {
        entity_id: [1; 16],
        reason: "gone".into(),
        request_id: [3; 16],
        act_as: None,
    });
    let relation_tombstone =
        RequestBody::RelationTombstone(brain_protocol::RelationTombstoneRequest {
            relation_id: [1; 16],
            reason: 0,
            reason_message: String::new(),
            request_id: [4; 16],
            act_as: None,
        });
    assert_eq!(
        NativeMemoryWrite::of(&entity_tombstone),
        NativeMemoryWrite::Unsupported
    );
    assert_eq!(
        NativeMemoryWrite::of(&relation_tombstone),
        NativeMemoryWrite::Unsupported
    );
    let resolve = |allow_create: bool| {
        RequestBody::EntityResolve(brain_protocol::EntityResolveRequest {
            candidate_name: "Acme".into(),
            resolution_context: String::new(),
            entity_type_hint: 0,
            allow_create,
            request_id: [5; 16],
            act_as: None,
        })
    };
    assert_eq!(
        NativeMemoryWrite::of(&resolve(true)),
        NativeMemoryWrite::Unsupported
    );
    assert_eq!(
        NativeMemoryWrite::of(&resolve(false)),
        NativeMemoryWrite::None
    );
    assert_eq!(
        NativeMemoryWrite::of(&RequestBody::EntityList(
            brain_protocol::EntityListRequest {
                entity_type_id: 1,
                name_prefix: String::new(),
                mention_count_min: 0,
                include_tombstoned: false,
                include_merged: false,
                limit: 10,
                cursor: vec![],
                act_as: None,
            }
        )),
        NativeMemoryWrite::None
    );
}
