use super::*;

fn caller() -> RequestCaller {
    RequestCaller::from_scope(
        SpaceId::from([7u8; 16]),
        [0u8; 16],
        [0u8; 16],
        String::new(),
        brain_metadata::api_keys::bits::FULL,
    )
}

fn forget(memory_id: u128, txn_id: Option<[u8; 16]>) -> RequestBody {
    RequestBody::Forget(ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
        txn_id,
        act_as: None,
    })
}

fn link(source: u128, target: u128) -> RequestBody {
    RequestBody::Link(LinkRequest {
        source,
        target,
        kind: EdgeKindWire::Supports,
        weight: 0.5,
        txn_id: None,
        act_as: None,
    })
}

#[test]
fn transaction_id_depends_only_on_the_request_id() {
    let first =
        NativeSingleOperation::prepare(&caller().with_operation_key([3; 16]), forget(9, None))
            .unwrap();
    let same_request =
        NativeSingleOperation::prepare(&caller().with_operation_key([3; 16]), link(1, 2)).unwrap();
    let other_request =
        NativeSingleOperation::prepare(&caller().with_operation_key([4; 16]), forget(9, None))
            .unwrap();
    assert_eq!(first.transaction_id(), same_request.transaction_id());
    assert_ne!(first.transaction_id(), other_request.transaction_id());
    assert_ne!(first.transaction_id().0.as_bytes(), &[3; 16]);
    assert!(!first.transaction_id().0.is_nil());
}

#[test]
fn prepare_refuses_transactions_missing_request_ids_and_bad_links() {
    for (key, body) in [
        ([3; 16], forget(9, Some([2; 16]))),
        ([0; 16], forget(9, None)),
        ([3; 16], link(5, 5)),
    ] {
        let error =
            NativeSingleOperation::prepare(&caller().with_operation_key(key), body).unwrap_err();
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
    let error =
        NativeSingleOperation::prepare(&caller.with_operation_key([3; 16]), forget(9, None))
            .unwrap_err();
    assert!(matches!(error, OpError::Unauthorized(_)), "{error:?}");
}

#[test]
fn a_member_carries_the_request_identity_and_its_stamp() {
    let operation =
        NativeSingleOperation::prepare(&caller().with_operation_key([3; 16]), forget(9, None))
            .unwrap();
    let member = operation.member_at(42);
    let TxnBufferOperation::Forget(forget) = member.operation() else {
        panic!("a FORGET commits a FORGET member");
    };
    assert_eq!(forget.request_id, [3; 16]);
    assert_eq!(forget.created_at_unix_nanos, 42);
    assert_eq!(forget.space_id, SpaceId::from([7u8; 16]));
    assert_ne!(forget.request_hash, [0; 32]);
}
