//! A 16-byte id is a 16-byte CBOR byte string wherever it sits in a request
//! body: alone, optional, or as an element of an id list. Chunked byte strings
//! count by their joined length.

use brain_protocol::ops::subscribe::{SubscribeRequest, SubscriptionFilter};
use brain_protocol::{Opcode, ProtocolError, RequestBody, TxnCommitRequest};
use ciborium::Value;

fn cbor(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    ciborium::into_writer(value, &mut out).expect("encode CBOR value");
    out
}

fn entries_of(bytes: &[u8]) -> Vec<(Value, Value)> {
    match ciborium::from_reader::<Value, _>(bytes).expect("CBOR map") {
        Value::Map(entries) => entries,
        other => panic!("expected a CBOR map, got {other:?}"),
    }
}

fn field_mut<'a>(entries: &'a mut [(Value, Value)], key: &str) -> &'a mut Value {
    &mut entries
        .iter_mut()
        .find(|(k, _)| k.as_text() == Some(key))
        .unwrap_or_else(|| panic!("missing field {key}"))
        .1
}

#[track_caller]
fn assert_malformed<T: std::fmt::Debug>(result: Result<T, ProtocolError>, case: &str) {
    assert!(
        matches!(result, Err(ProtocolError::MalformedPayload(_))),
        "{case}: expected MalformedPayload, got {result:?}"
    );
}

fn subscribe(spaces: Option<Vec<[u8; 16]>>) -> RequestBody {
    RequestBody::Subscribe(SubscribeRequest {
        filter: SubscriptionFilter {
            session_filter: None,
            kinds: None,
            similar_to: None,
            spaces,
            memory_ids: None,
        },
        include_history: false,
        from_cursor: None,
        max_inflight: 1,
        act_as: None,
    })
}

/// The SUBSCRIBE body with its `filter.spaces` replaced by `spaces`.
fn subscribe_with_spaces(spaces: Value) -> Vec<u8> {
    let mut entries = entries_of(&subscribe(Some(vec![[1; 16]])).encode());
    let Value::Map(filter) = field_mut(&mut entries, "filter") else {
        panic!("filter is a map");
    };
    *field_mut(filter, "spaces") = spaces;
    cbor(&Value::Map(entries))
}

#[test]
fn a_space_list_decodes_only_when_every_element_is_a_sixteen_byte_string() {
    let good = Value::Array(vec![Value::Bytes(vec![1; 16]), Value::Bytes(vec![2; 16])]);
    assert_eq!(
        RequestBody::decode(Opcode::SubscribeReq, &subscribe_with_spaces(good)),
        Ok(subscribe(Some(vec![[1; 16], [2; 16]])))
    );
    let integers = Value::Array(vec![Value::Integer(1.into()); 16]);
    for (case, element) in [
        ("an element given as 16 integers", integers),
        ("an empty element", Value::Bytes(vec![])),
        ("a 15-byte element", Value::Bytes(vec![1; 15])),
        ("a 17-byte element", Value::Bytes(vec![1; 17])),
        ("a text element", Value::Text("0123456789abcdef".into())),
    ] {
        let spaces = Value::Array(vec![Value::Bytes(vec![1; 16]), element]);
        assert_malformed(
            RequestBody::decode(Opcode::SubscribeReq, &subscribe_with_spaces(spaces)),
            case,
        );
    }
}

#[test]
fn an_absent_or_empty_space_list_decodes_for_the_handler_to_judge() {
    assert_eq!(
        RequestBody::decode(Opcode::SubscribeReq, &subscribe_with_spaces(Value::Null)),
        Ok(subscribe(None))
    );
    assert_eq!(
        RequestBody::decode(
            Opcode::SubscribeReq,
            &subscribe_with_spaces(Value::Array(vec![]))
        ),
        Ok(subscribe(Some(vec![])))
    );
}

/// A TXN_COMMIT body whose `txn_id` is the raw CBOR item `id`.
fn txn_commit_with_raw_id(id: &[u8]) -> Vec<u8> {
    let mut body = vec![0xa1, 0x66];
    body.extend_from_slice(b"txn_id");
    body.extend_from_slice(id);
    body
}

fn chunked(chunks: &[&[u8]]) -> Vec<u8> {
    let mut out = vec![0x5f];
    for chunk in chunks {
        let len = u8::try_from(chunk.len()).expect("short chunk");
        assert!(len < 24, "one-byte heads only");
        out.push(0x40 | len);
        out.extend_from_slice(chunk);
    }
    out.push(0xff);
    out
}

#[test]
fn a_chunked_id_counts_its_joined_length() {
    let id = txn_commit_with_raw_id(&chunked(&[&[0xaa; 8], &[0xbb; 8]]));
    let mut expected = [0xaa; 16];
    expected[8..].fill(0xbb);
    assert_eq!(
        RequestBody::decode(Opcode::TxnCommit, &id),
        Ok(RequestBody::TxnCommit(TxnCommitRequest {
            txn_id: expected,
            act_as: None
        }))
    );
    for (case, chunks) in [
        ("17 joined bytes", vec![&[0xaa; 8][..], &[0xbb; 9][..]]),
        ("15 joined bytes", vec![&[0xaa; 8][..], &[0xbb; 7][..]]),
        ("no chunks", vec![]),
    ] {
        assert_malformed(
            RequestBody::decode(
                Opcode::TxnCommit,
                &txn_commit_with_raw_id(&chunked(&chunks)),
            ),
            case,
        );
    }
}

#[test]
fn a_required_id_that_is_null_empty_or_missing_is_refused() {
    assert_malformed(
        RequestBody::decode(Opcode::TxnCommit, &txn_commit_with_raw_id(&[0xf6])),
        "null txn_id",
    );
    assert_malformed(
        RequestBody::decode(Opcode::TxnCommit, &txn_commit_with_raw_id(&[0x40])),
        "empty txn_id",
    );
    assert_malformed(
        RequestBody::decode(Opcode::TxnCommit, &[0xa0]),
        "missing txn_id",
    );
}
