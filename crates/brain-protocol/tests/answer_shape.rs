//! The answer has a shape, and the wire has to be able to say which.
//!
//! Six shapes exist; three of the distinctions between them are the reason
//! the shape is on the wire at all, and each one is asserted here against the
//! encoding rather than against a constructor:
//!
//! - `EMPTY` is the cell index saying there is no current claim. An empty
//!   `PASSAGES` is the engine saying it could not locate the question. A wire
//!   that encodes both as "no memories" cannot report the first, which is the
//!   one metric a top-K response structurally cannot produce.
//! - `CONTESTED` is a labelled state, not a count. A frame carrying several
//!   claims because the cell is multi-valued and a frame carrying several
//!   claims because they disagree are different answers.
//! - A shape the caller did not ask for is reported as not-declared. The
//!   engine does not infer which cell a cue is about — that was measured and
//!   it does not work — so a `PASSAGES` answer must say it is the omission
//!   rule's result and not a judgement about the cue.
//!
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    AnswerShapeWire, Capped, CheckedAnswerWire, CheckedRowWire, CheckedStopWire, CheckedValueWire,
    ClaimStateWire, ClaimValueWire, ClaimView, EmptyReasonWire, MemoryKindWire, MemoryResult,
    ProtocolError, RecallDegradedWire, RecallRequest, RecallResponseFrame, ResolvedCell,
    ShapeDispositionWire, StatementKindWire, StatementObjectWire, StatementValueWire,
    StatementView, WantWire, MAX_CHECKED_ROWS, MAX_CHECKED_SOURCES,
};
use brain_protocol::{Known, MemoryLifecycleWire, MemoryPipelineWire, UnknownReason};

fn decode_frame(bytes: &[u8]) -> RecallResponseFrame {
    match ResponseBody::decode(Opcode::RecallResp, bytes).expect("recall frame decodes") {
        ResponseBody::Recall(frame) => frame,
        other => panic!("decoded to the wrong body: {other:?}"),
    }
}

fn round_trip(frame: &RecallResponseFrame) -> RecallResponseFrame {
    let bytes = ResponseBody::Recall(frame.clone()).encode();
    let back = decode_frame(&bytes);
    assert_eq!(&back, frame, "a frame must survive its own encoding");
    back
}

fn cell() -> ResolvedCell {
    ResolvedCell {
        subject: [0x44; 16],
        predicate: "acme:deploy_command".into(),
    }
}

fn claim(id: u8, label: &str, state: ClaimStateWire, tier: u8) -> ClaimView {
    ClaimView {
        statement_id: [id; 16],
        object_label: label.into(),
        object_entity_id: None,
        object_value: None,
        state,
        polarity: brain_core::nodes::Polarity::Positive,
        tier,
        confidence: 0.75,
        valid_from_unix_nanos: 1_700_000_000_000_000_000,
        valid_to_unix_nanos: 0,
        evidence: vec![7u128],
    }
}

fn base_frame() -> RecallResponseFrame {
    RecallResponseFrame {
        event_result: None,
        checked_answer: None,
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
        memories: Vec::new(),
        sets: Default::default(),
        paths: Default::default(),
        is_final: true,
        cumulative_count: 0,
        estimated_remaining: None,
        trace: None,
        settled_through_lsn: 0,
        accepted_write_lsn: 0,
        degraded: None,
    }
}

fn memory() -> MemoryResult {
    MemoryResult {
        attachments: Vec::new(),
        speaker: None,
        claims: Default::default(),
        matched_question: None,
        exchange: Vec::new(),
        memory_id: 7u128,
        text: "deploy with just deploy".into(),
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
        contributing_retrievers: Vec::new(),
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

fn base_request() -> RecallRequest {
    RecallRequest {
        cue_text: "what is the deploy command".into(),
        subject_name: String::new(),
        max_results: 10,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: Default::default(),
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        txn_id: None,
        trace: false,
        act_as: None,
        scope: Default::default(),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

fn decode_request(bytes: &[u8]) -> RecallRequest {
    match RequestBody::decode(Opcode::RecallReq, bytes).expect("recall request decodes") {
        RequestBody::Recall(req) => req,
        other => panic!("decoded to the wrong body: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// EMPTY is not an empty PASSAGES.
// ---------------------------------------------------------------------------

/// The distinction §5b exists to make reportable. Both frames carry zero
/// memories and zero claims; if the wire ever collapses them again this
/// `assert_ne!` is what fails.
#[test]
fn empty_and_an_empty_passages_encode_to_different_values() {
    let empty = RecallResponseFrame {
        shape: AnswerShapeWire::Empty,
        shape_disposition: ShapeDispositionWire::Honoured,
        empty_reason: Some(EmptyReasonWire::NoCurrentClaim),
        emptied_by_state: Some(ClaimStateWire::Superseded),
        cell: Some(cell()),
        ..base_frame()
    };
    let empty_passages = base_frame();

    assert_eq!(empty.memories.len(), empty_passages.memories.len());
    assert_eq!(empty.claims.len(), empty_passages.claims.len());

    let empty_bytes = ResponseBody::Recall(empty.clone()).encode();
    let passages_bytes = ResponseBody::Recall(empty_passages.clone()).encode();
    assert_ne!(
        empty_bytes, passages_bytes,
        "the explicit nothing and an unlocatable question must not share an encoding"
    );

    let empty_back = decode_frame(&empty_bytes);
    let passages_back = decode_frame(&passages_bytes);
    assert_ne!(
        empty_back, passages_back,
        "EMPTY and an empty PASSAGES must decode to different values"
    );
    assert!(empty_back.is_explicitly_empty());
    assert!(!passages_back.is_explicitly_empty());
    assert_eq!(empty_back.shape, AnswerShapeWire::Empty);
    assert_eq!(passages_back.shape, AnswerShapeWire::Passages);
}

/// `EMPTY` names the state that emptied the cell when there is one, and names
/// none when there is not: a lapsed lease is a `CURRENT` claim that is not in
/// force, and time eligibility is never a stored state.
#[test]
fn empty_names_a_state_only_when_a_state_emptied_the_cell() {
    let no_current = round_trip(&RecallResponseFrame {
        shape: AnswerShapeWire::Empty,
        shape_disposition: ShapeDispositionWire::Honoured,
        empty_reason: Some(EmptyReasonWire::NoCurrentClaim),
        emptied_by_state: Some(ClaimStateWire::Retracted),
        cell: Some(cell()),
        ..base_frame()
    });
    assert_eq!(
        no_current.emptied_by_state,
        Some(ClaimStateWire::Retracted),
        "the state that emptied the cell is the whole content of this reason"
    );

    let not_in_force = round_trip(&RecallResponseFrame {
        shape: AnswerShapeWire::Empty,
        shape_disposition: ShapeDispositionWire::Honoured,
        empty_reason: Some(EmptyReasonWire::NotInForce),
        emptied_by_state: None,
        cell: Some(cell()),
        ..base_frame()
    });
    assert_eq!(not_in_force.emptied_by_state, None);

    let no_cell = round_trip(&RecallResponseFrame {
        shape: AnswerShapeWire::Empty,
        shape_disposition: ShapeDispositionWire::Honoured,
        empty_reason: Some(EmptyReasonWire::NoCell),
        emptied_by_state: None,
        cell: Some(cell()),
        ..base_frame()
    });
    assert_eq!(no_cell.emptied_by_state, None);

    assert_ne!(no_current, not_in_force);
    assert_ne!(not_in_force, no_cell);
}

// ---------------------------------------------------------------------------
// CONTESTED is a label, not a count.
// ---------------------------------------------------------------------------

/// A contested cell and a multi-valued cell both return several claims. The
/// shape is what separates "these disagree" from "these are all true", and a
/// caller that reads the claim count instead gets the two backwards.
#[test]
fn a_contested_frame_is_distinguishable_from_a_set_of_several_claims() {
    let contested = round_trip(&RecallResponseFrame {
        shape: AnswerShapeWire::Contested,
        shape_disposition: ShapeDispositionWire::Displaced,
        cell: Some(cell()),
        claims: vec![
            claim(0xA1, "just deploy", ClaimStateWire::Contested, 1),
            claim(0xA2, "make deploy", ClaimStateWire::Contested, 3),
        ],
        memories: vec![memory()],
        evidence_complete: false,
        ..base_frame()
    });
    let set = round_trip(&RecallResponseFrame {
        shape: AnswerShapeWire::Set,
        shape_disposition: ShapeDispositionWire::Honoured,
        cell: Some(cell()),
        claims: vec![
            claim(0xA1, "just deploy", ClaimStateWire::Current, 1),
            claim(0xA2, "make deploy", ClaimStateWire::Current, 3),
        ],
        memories: vec![memory()],
        evidence_complete: false,
        ..base_frame()
    });

    assert_eq!(contested.claims.len(), set.claims.len());
    assert_ne!(
        contested, set,
        "a disagreement and a complete multi-valued set must not encode alike"
    );
    assert_eq!(contested.contesting_claims().len(), 2);
    assert!(
        set.contesting_claims().is_empty(),
        "a SET carrying several claims is not a contest"
    );
    assert!(contested.claims.iter().all(|c| c.state.is_contested()));
    assert!(set.claims.iter().all(|c| c.state.reportable()));
}

/// A contested answer is only useful if the caller can act on it, and the
/// operation that closes a contest names the survivor by its statement id.
#[test]
fn every_contesting_claim_names_the_statement_the_resolving_op_takes() {
    let frame = round_trip(&RecallResponseFrame {
        shape: AnswerShapeWire::Contested,
        shape_disposition: ShapeDispositionWire::Displaced,
        cell: Some(cell()),
        claims: vec![
            claim(0xA1, "just deploy", ClaimStateWire::Contested, 1),
            claim(0xA2, "make deploy", ClaimStateWire::Contested, 3),
        ],
        ..base_frame()
    });
    let ids: Vec<_> = frame
        .contesting_claims()
        .iter()
        .map(|c| c.statement_id)
        .collect();
    assert_eq!(ids, vec![[0xA1; 16], [0xA2; 16]]);
    // The gate on resolving is the highest tier present in the contest, so
    // the tiers have to travel with the claims or a caller cannot know
    // whether it may close this contest at all.
    let highest = frame
        .contesting_claims()
        .iter()
        .map(|c| c.tier)
        .max()
        .expect("a contest has claims");
    assert_eq!(highest, 3);
}

// ---------------------------------------------------------------------------
// An omitted want is reported, not inferred.
// ---------------------------------------------------------------------------

/// The engine never derives a shape. A caller that declares no `want` gets
/// `PASSAGES`, and the frame says the shape was not declared — the engine
/// having had nothing to work from is a different statement from the engine
/// having worked something out.
#[test]
fn an_omitted_want_yields_passages_reported_as_not_declared() {
    let request = round_trip_request(&base_request());
    assert_eq!(request.want, None, "no want was declared");

    let frame = round_trip(&base_frame());
    assert_eq!(frame.shape, AnswerShapeWire::Passages);
    assert_eq!(
        frame.shape_disposition,
        ShapeDispositionWire::NotDeclared,
        "PASSAGES by omission must not be reported as a shape the engine chose"
    );
}

/// A declared cell does not license the engine to pick a shape from it.
/// Choosing `SINGULAR` because the cell happens to hold one claim is the
/// engine deriving a shape, which it is forbidden to do; the cell is still
/// reported so the caller can see what was resolved.
#[test]
fn a_declared_cell_without_a_want_still_yields_passages_not_declared() {
    let request = round_trip_request(&RecallRequest {
        resolved_cell: Some(cell()),
        ..base_request()
    });
    assert!(request
        .resolved_cell
        .as_ref()
        .expect("the cell survives the wire")
        .addresses_a_cell());
    assert_eq!(request.want, None);

    let frame = round_trip(&RecallResponseFrame {
        cell: Some(cell()),
        ..base_frame()
    });
    assert_eq!(frame.shape, AnswerShapeWire::Passages);
    assert_eq!(frame.shape_disposition, ShapeDispositionWire::NotDeclared);
    assert_eq!(
        frame.cell,
        Some(cell()),
        "the declared cell is reported even when it decided nothing"
    );
}

/// Asked `SINGULAR`, state `CONTESTED`: the answer is the contest and the
/// frame says the want was displaced rather than honoured. Honoured and
/// displaced must not look alike, or "never silently" is unenforceable.
#[test]
fn a_displaced_want_is_reported_as_displaced_not_honoured() {
    let asked = round_trip_request(&RecallRequest {
        want: Some(WantWire::Singular),
        resolved_cell: Some(cell()),
        ..base_request()
    });
    assert_eq!(asked.want, Some(WantWire::Singular));
    assert!(asked
        .want
        .expect("a want was declared")
        .needs_a_declared_cell());

    let displaced = round_trip(&RecallResponseFrame {
        shape: AnswerShapeWire::Contested,
        shape_disposition: ShapeDispositionWire::Displaced,
        cell: Some(cell()),
        claims: vec![claim(0xA1, "just deploy", ClaimStateWire::Contested, 1)],
        ..base_frame()
    });
    let honoured = round_trip(&RecallResponseFrame {
        shape: AnswerShapeWire::Singular,
        shape_disposition: ShapeDispositionWire::Honoured,
        cell: Some(cell()),
        claims: vec![claim(0xA1, "just deploy", ClaimStateWire::Current, 1)],
        ..base_frame()
    });
    assert_ne!(displaced.shape_disposition, honoured.shape_disposition);
    assert_ne!(displaced, honoured);
}

fn round_trip_request(request: &RecallRequest) -> RecallRequest {
    let bytes = RequestBody::Recall(request.clone()).encode();
    let back = decode_request(&bytes);
    assert_eq!(&back, request, "a request must survive its own encoding");
    back
}

// ---------------------------------------------------------------------------
// Peers on either side of this change.
// ---------------------------------------------------------------------------

#[test]
fn recall_frame_requires_shape_and_evidence_fields() {
    #[derive(serde::Serialize)]
    struct IncompleteRecall {
        memories: Vec<MemoryResult>,
        is_final: bool,
        cumulative_count: u32,
        estimated_remaining: Option<u32>,
    }

    let reply = IncompleteRecall {
        memories: vec![],
        is_final: true,
        cumulative_count: 0,
        estimated_remaining: None,
    };
    let mut bytes = Vec::new();
    ciborium::into_writer(&reply, &mut bytes).expect("encode incomplete reply");
    assert!(ResponseBody::decode(Opcode::RecallResp, &bytes).is_err());
}

#[test]
fn an_undeclared_want_and_cell_are_absent_from_the_wire() {
    let bytes = RequestBody::Recall(base_request()).encode();
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert!(
        !text.contains("want"),
        "an omitted want must not be encoded"
    );
    assert!(
        !text.contains("resolved_cell"),
        "an omitted cell must not be encoded"
    );
    // `claims_cursor` is a plain Vec, so it is encoded empty rather than
    // omitted; a caller paging a SET has to be able to send an empty cursor
    // for the first page and a cursor it was given for the next.
    assert!(text.contains("claims_cursor"));
}

#[test]
fn recall_frame_refuses_an_unknown_shape() {
    let mut bytes = ResponseBody::Recall(RecallResponseFrame {
        memories: vec![memory()],
        ..base_frame()
    })
    .encode();
    // Overwrite the `shape` value in place: CBOR text(5) "shape" followed by
    // a one-byte unsigned integer, rewritten to an unallocated discriminant.
    let key = b"eshape";
    let at = bytes
        .windows(key.len())
        .position(|w| w == key)
        .expect("the frame carries a shape key");
    let value_at = at + key.len();
    assert_eq!(bytes[value_at], AnswerShapeWire::Passages as u8);
    bytes[value_at] = 10;

    assert!(ResponseBody::decode(Opcode::RecallResp, &bytes).is_err());
}

/// A cell is addressable by the pair alone, so a declaration missing either
/// half addresses nothing — and a caller that sent half a declaration must
/// be refused rather than answered about some other cell.
#[test]
fn half_a_declaration_addresses_no_cell() {
    let no_subject = ResolvedCell {
        subject: [0u8; 16],
        predicate: "acme:deploy_command".into(),
    };
    let no_predicate = ResolvedCell {
        subject: [0x44; 16],
        predicate: String::new(),
    };
    assert!(!no_subject.addresses_a_cell());
    assert!(!no_predicate.addresses_a_cell());
    assert!(cell().addresses_a_cell());

    // Both halves survive the wire, so the refusal is decidable server-side
    // from what the caller actually sent.
    let back = round_trip_request(&RecallRequest {
        resolved_cell: Some(no_subject.clone()),
        want: Some(WantWire::Singular),
        ..base_request()
    });
    assert_eq!(back.resolved_cell, Some(no_subject));
}

#[test]
fn local_recall_wire_refuses_unknown_selectors() {
    let mut bytes = RequestBody::Recall(RecallRequest {
        want: Some(WantWire::Passages),
        ..base_request()
    })
    .encode();
    let key = b"dwant";
    let at = bytes
        .windows(key.len())
        .position(|w| w == key)
        .expect("the request carries a want key");
    let value_at = at + key.len();
    assert_eq!(bytes[value_at], WantWire::Passages as u8);
    for value in [7, 9] {
        bytes[value_at] = value;
        assert!(
            matches!(
                RequestBody::decode(Opcode::RecallReq, &bytes),
                Err(ProtocolError::MalformedPayload(_))
            ),
            "unknown recall selector {value}"
        );
    }
}

#[test]
fn checked_answer_wire_selectors_are_explicit_and_keep_the_cell_contract() {
    for (want, tag) in [
        (WantWire::Checked, 4),
        (WantWire::CheckedList, 5),
        (WantWire::CheckedCount, 6),
    ] {
        let request = RecallRequest {
            want: Some(want),
            ..base_request()
        };
        assert_eq!(want as u8, tag);
        assert!(want.is_checked());
        assert!(!want.needs_a_declared_cell());
        assert_eq!(round_trip_request(&request), request);
    }
}

#[test]
fn local_recall_wire_preserves_all_supported_selectors() {
    let wants = [
        WantWire::Singular,
        WantWire::Set,
        WantWire::Scalar,
        WantWire::Passages,
        WantWire::Checked,
        WantWire::CheckedList,
        WantWire::CheckedCount,
    ];
    for (tag, want) in (0_u8..).zip(wants) {
        let request = RecallRequest {
            want: Some(want),
            ..base_request()
        };
        let bytes = RequestBody::Recall(request.clone()).encode();
        let key = b"\x64want";
        let at = bytes
            .windows(key.len())
            .position(|window| window == key)
            .expect("an explicit selector encodes a want key");
        assert_eq!(bytes[at + key.len()], tag);
        assert_eq!(want.is_checked(), tag >= 4);
        assert_eq!(want.needs_a_declared_cell(), tag <= 1);
        assert_eq!(round_trip_request(&request), request);
    }
    assert_eq!(round_trip_request(&base_request()).want, None);
}

#[test]
fn local_recall_wire_preserves_the_unbound_checked_disposition() {
    let frame = RecallResponseFrame {
        checked_answer: Some(Box::new(CheckedAnswerWire::Incomplete {
            reason: CheckedStopWire::Unbound,
        })),
        degraded: Some(RecallDegradedWire::SemanticUnavailable),
        ..base_frame()
    };
    round_trip(&frame);
}

#[test]
fn checked_answer_wire_round_trips_typed_results_and_large_source_ids() {
    let source_id = (1u128 << 100) | 0x1234;
    let sources = Capped::new(vec![source_id]).unwrap();
    let literal = CheckedRowWire {
        value: CheckedValueWire::Claim {
            value: ClaimValueWire::Literal {
                text: "verified value".into(),
            },
        },
        sources: sources.clone(),
    };
    let mut source = memory();
    source.memory_id = source_id;
    for answer in [
        CheckedAnswerWire::Value {
            row: CheckedRowWire {
                value: CheckedValueWire::Boolean { value: true },
                sources: sources.clone(),
            },
        },
        CheckedAnswerWire::List {
            rows: Capped::new(vec![literal]).unwrap(),
        },
        CheckedAnswerWire::Count {
            count: (1u64 << 54) | 1,
            sources,
        },
        CheckedAnswerWire::Absent,
        CheckedAnswerWire::Ambiguous,
        CheckedAnswerWire::Incomplete {
            reason: CheckedStopWire::PageBudget,
        },
    ] {
        let frame = RecallResponseFrame {
            checked_answer: Some(Box::new(answer)),
            memories: vec![source.clone()],
            cumulative_count: 1,
            ..base_frame()
        };
        round_trip(&frame);
    }
}

#[test]
fn checked_answer_wire_omits_unrequested_answer_and_refuses_nonfinal_publication() {
    let bytes = ResponseBody::Recall(base_frame()).encode();
    assert!(!bytes
        .windows(b"checked_answer".len())
        .any(|window| window == b"checked_answer"));
    assert!(decode_frame(&bytes).checked_answer.is_none());

    let bytes = ResponseBody::Recall(RecallResponseFrame {
        checked_answer: Some(Box::new(CheckedAnswerWire::Absent)),
        is_final: false,
        ..base_frame()
    })
    .encode();
    assert!(ResponseBody::decode(Opcode::RecallResp, &bytes).is_err());
}

#[test]
fn checked_answer_wire_enforces_row_source_and_disposition_bounds() {
    use ciborium::{cbor, Value};

    let row = |id: usize| {
        cbor!({
            "value" => {"kind" => "boolean", "value" => true},
            "sources" => [id],
        })
        .unwrap()
    };
    let rows = vec![row(1); MAX_CHECKED_ROWS + 1];
    let sources = vec![1; MAX_CHECKED_SOURCES + 1];
    let all_sources: Vec<usize> = (1..=MAX_CHECKED_SOURCES).collect();
    let first_row = row(1);
    let disjoint_row = row(MAX_CHECKED_SOURCES + 1);
    let invalids: [Value; 6] = [
        cbor!({"status" => "list", "rows" => rows}).unwrap(),
        cbor!({"status" => "count", "count" => 1, "sources" => sources}).unwrap(),
        cbor!({
            "status" => "list",
            "rows" => [
                {"value" => {"kind" => "boolean", "value" => true}, "sources" => all_sources},
                disjoint_row,
            ],
        })
        .unwrap(),
        cbor!({"status" => "list", "rows" => []}).unwrap(),
        cbor!({"status" => "incomplete", "reason" => "row_budget", "row" => first_row.clone()})
            .unwrap(),
        cbor!({"status" => "count", "count" => 1}).unwrap(),
    ];
    for valid in [
        cbor!({"status" => "list", "rows" => [first_row.clone()]}).unwrap(),
        cbor!({"status" => "count", "count" => 1, "sources" => [1]}).unwrap(),
    ] {
        let mut bytes = Vec::new();
        ciborium::into_writer(&valid, &mut bytes).unwrap();
        ciborium::from_reader::<CheckedAnswerWire, _>(bytes.as_slice())
            .unwrap_or_else(|err| panic!("{valid:?}: {err}"));
    }
    for invalid in invalids {
        let mut bytes = Vec::new();
        ciborium::into_writer(&invalid, &mut bytes).unwrap();
        assert!(
            ciborium::from_reader::<CheckedAnswerWire, _>(bytes.as_slice()).is_err(),
            "{invalid:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// A claim's state is not a flag bit.
// ---------------------------------------------------------------------------

fn statement_view(flags: u32, state: ClaimStateWire) -> StatementView {
    StatementView {
        statement_id: [0x11; 16],
        kind: StatementKindWire::Fact,
        subject: [0x44; 16],
        subject_pending_audit_id: [0u8; 16],
        predicate: "acme:deploy_command".into(),
        object: StatementObjectWire::Value(StatementValueWire::Text("just deploy".into())),
        subject_caption: Default::default(),
        object_caption: Default::default(),
        polarity: brain_core::nodes::Polarity::Positive,
        confidence: 0.9,
        evidence: brain_protocol::EvidenceRefWire::Inline(vec![[0x07; 16]]),
        extractor_id: 0,
        extracted_at_unix_nanos: 1_700_000_000_000_000_000,
        schema_version: 1,
        valid_from_unix_nanos: Some(1_700_000_000_000_000_000),
        valid_to_unix_nanos: None,
        event_at_unix_nanos: None,
        assertion_times: Vec::new(),
        event_time: None,
        version: 1,
        superseded_by: [0u8; 16],
        supersedes: [0u8; 16],
        chain_root: [0x11; 16],
        tombstoned: false,
        tombstoned_at_unix_nanos: 0,
        tombstone_reason: 0,
        flags,
        is_stateful: false,
        state,
    }
}

/// `flags` discriminates the subject's kind and carries no currency. A
/// pending subject and a contested claim are set from different columns, and
/// a reader that treats `flags & 1` as a currency bit reports every pending
/// subject as a disagreement.
#[test]
fn a_pending_subject_is_not_a_contested_claim() {
    let pending = statement_view(1, ClaimStateWire::Current);
    let contested = statement_view(0, ClaimStateWire::Contested);

    assert!(pending.is_subject_pending());
    assert!(!pending.is_contested());
    assert!(contested.is_contested());
    assert!(!contested.is_subject_pending());

    let both = statement_view(1, ClaimStateWire::Contested);
    assert!(both.is_subject_pending() && both.is_contested());
}

/// Absence of a state is not an assertion of currency. A view from a peer
/// that carries no state reads as unspecified, which is reportable by
/// nothing, so a caller cannot mistake silence for "believed".
#[test]
fn a_claim_state_a_peer_omits_does_not_read_as_current() {
    let unspecified = ClaimStateWire::default();
    assert_eq!(unspecified, ClaimStateWire::Unspecified);
    assert!(
        !unspecified.reportable(),
        "a value must never be reported from a state the peer did not state"
    );
    assert_eq!(unspecified.to_currency(), None);
    assert!(!unspecified.is_contested());
}
