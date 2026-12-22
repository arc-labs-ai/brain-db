use brain_protocol::codec::opcode::Opcode;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    AnswerShapeWire, MatchedQuestion, MatchedQuestionSourceWire, MatchedStatement, MemoryKindWire,
    MemoryResult, RecallResponseFrame, RetrieverNameWire, ShapeDispositionWire,
};
use brain_protocol::{Known, MemoryLifecycleWire, MemoryPipelineWire, UnknownReason};
use ciborium::Value;

fn hit(memory_id: u128) -> MemoryResult {
    MemoryResult {
        attachments: Vec::new(),
        speaker: None,
        memory_id,
        text: "Ana likes coffee.".into(),
        similarity_score: 0.5,
        confidence: 0.5,
        salience_now: 0.5,
        kind: MemoryKindWire::Episodic,
        space_id: [0x22; 16],
        session_id: 1,
        session_ordinal: None,
        lifecycle: MemoryLifecycleWire::Current,
        counts: Known::Unknown {
            reason: UnknownReason::Unavailable,
        },
        pipeline: MemoryPipelineWire::Unknown {
            reason: UnknownReason::Unavailable,
        },
        ingested_at: 1_700_000_000_000_000_000,
        edges: None,
        contributing_retrievers: vec![RetrieverNameWire::Lexical],
        matched_statements: Vec::new(),
        matched_question: None,
        exchange: Vec::new(),
        fused_score: 0.0,
        rerank_score: None,
        salience_initial: 0.5,
        lsn: 1,
        flags: 0x1,
        consolidated_at_unix_nanos: None,
        created_at: None,
        promoted_assertion: None,
        edges_out_count: 0,
        edges_in_count: 0,
        graph: None,
    }
}

fn frame(memories: Vec<MemoryResult>) -> RecallResponseFrame {
    RecallResponseFrame {
        event_result: None,
        shape: AnswerShapeWire::Passages,
        shape_disposition: ShapeDispositionWire::NotDeclared,
        empty_reason: None,
        emptied_by_state: None,
        cell: None,
        claims: Vec::new(),
        claims_next_cursor: Vec::new(),
        evidence_complete: true,
        relevance: brain_protocol::ops::memory::RecallRelevanceWire::Unjudged,
        premise: None,
        is_final: true,
        cumulative_count: memories.len() as u32,
        memories,
        estimated_remaining: None,
        trace: None,
        settled_through_lsn: 0,
        accepted_write_lsn: 0,
        degraded: None,
    }
}

fn decode_frame(bytes: &[u8]) -> RecallResponseFrame {
    match ResponseBody::decode(Opcode::RecallResp, bytes).expect("recall frame decodes") {
        ResponseBody::Recall(frame) => frame,
        other => panic!("expected a recall response, got {other:?}"),
    }
}

#[test]
fn recall_round_trips_populated_and_empty_statement_matches() {
    let expected = frame(vec![
        MemoryResult {
            attachments: Vec::new(),
            contributing_retrievers: vec![RetrieverNameWire::Lexical, RetrieverNameWire::Statement],
            matched_question: Some(MatchedQuestion {
                ordinal: 3,
                source: MatchedQuestionSourceWire::Hyde,
                text: "What coffee did Ana try?".into(),
                answer_range: brain_protocol::ops::memory::InspectTextRangeWire {
                    start: 0,
                    end: 19,
                },
            }),
            matched_statements: vec![
                MatchedStatement {
                    text: "Ana tried espresso.".into(),
                    subject: "Ana".into(),
                    event_at_unix_nanos: Some(1_700_000_000_000_000_001),
                    polarity: brain_core::nodes::Polarity::Positive,
                },
                MatchedStatement {
                    text: "Ana likes coffee.".into(),
                    subject: "Ana".into(),
                    event_at_unix_nanos: None,
                    polarity: brain_core::nodes::Polarity::Positive,
                },
            ],
            ..hit(7)
        },
        hit(8),
    ]);
    let bytes = ResponseBody::Recall(expected.clone()).encode();

    assert_eq!(decode_frame(&bytes), expected);
}

#[test]
fn recall_rejects_an_omitted_matched_statements_key() {
    let expected = frame(vec![hit(7)]);
    let bytes = ResponseBody::Recall(expected).encode();
    decode_frame(&bytes);
    let mut payload: Value = ciborium::from_reader(bytes.as_slice()).expect("read CBOR frame");
    let (_, memories) = payload
        .as_map_mut()
        .expect("frame map")
        .iter_mut()
        .find(|(key, _)| key.as_text() == Some("memories"))
        .expect("memories key");
    let hit_map = memories.as_array_mut().expect("memories array")[0]
        .as_map_mut()
        .expect("hit map");
    let field_index = hit_map
        .iter()
        .position(|(key, _)| key.as_text() == Some("matched_statements"))
        .expect("matched_statements key before omission");
    let (_, matches) = hit_map.remove(field_index);
    assert!(matches
        .as_array()
        .expect("matched_statements array")
        .is_empty());

    let mut bytes_without_key = Vec::new();
    ciborium::into_writer(&payload, &mut bytes_without_key).expect("write CBOR without the key");

    let error = ResponseBody::decode(Opcode::RecallResp, &bytes_without_key)
        .expect_err("matched_statements is required");
    assert!(error.to_string().contains("matched_statements"), "{error}");
}

#[test]
fn retriever_numeric_values_are_stable() {
    for (variant, expected_bytes) in [
        (RetrieverNameWire::Semantic, &[0x00][..]),
        (RetrieverNameWire::Lexical, &[0x01]),
        (RetrieverNameWire::Graph, &[0x02]),
        (RetrieverNameWire::Statement, &[0x03]),
    ] {
        let mut bytes = Vec::new();
        ciborium::into_writer(&variant, &mut bytes).expect("encode retriever");
        assert_eq!(bytes, expected_bytes, "wire value for {variant:?}");

        let decoded: RetrieverNameWire =
            ciborium::from_reader(bytes.as_slice()).expect("decode retriever");
        assert_eq!(decoded, variant);
    }
}

#[test]
fn retriever_decode_refuses_unknown_discriminants() {
    for bytes in [[0x18, 0xfe], [0x18, 0xff]] {
        assert!(ciborium::from_reader::<RetrieverNameWire, _>(&bytes[..]).is_err());
    }
}
