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
//! The legacy-frame cases carry byte strings captured from the committed
//! conformance corpus before the shape fields existed. They are frozen here
//! deliberately: re-blessing the corpus replaces those files, so without a
//! copy nothing would still assert that a peer built before this change can
//! be decoded.

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    AnswerShapeWire, ClaimStateWire, ClaimView, EmptyReasonWire, MemoryKindWire, MemoryResult,
    RecallRequest, RecallResponseFrame, ResolvedCell, ShapeDispositionWire, StatementKindWire,
    StatementObjectWire, StatementValueWire, StatementView, WantWire,
};

/// A RECALL response frame encoded by a build that had `answer_kind` and no
/// shape at all: `{answer_kind: "None", memories: [], is_final: true,
/// cumulative_count: 0, estimated_remaining: 0}`. Copied from the corpus
/// fixture `resp_recall.bin` as it stood before the shape fields existed.
const LEGACY_RECALL_FRAME_HEX: &str = "a56b616e737765725f6b696e64644e6f6e65686d656d6f7269\
6573806869735f66696e616cf57063756d756c61746976655f636f756e740073657374696d617465645f7265\
6d61696e696e6700";

/// A RECALL request encoded by a build with no `want`, no `resolved_cell` and
/// no `claims_cursor`. Copied from the corpus fixture `req_recall.bin` as it
/// stood before those fields existed.
const LEGACY_RECALL_REQUEST_HEX: &str = "b0686375655f74657874757768617420636f6c6f7220697320\
74686520736b796c7375626a6563745f6e616d6563736b796b6d61785f726573756c74730a74636f6e666964\
656e63655f7468726573686f6c64fa3e99999a6e73657373696f6e5f66696c7465728101746167655f626f75\
6e645f756e69785f6e616e6f73f6781c61735f6f665f7265636f72645f74696d655f756e69785f6e616e6f73\
1b17bb23f0a5eb00006b6b696e645f66696c74657281006e73616c69656e63655f666c6f6f72fa3dcccccd6d\
696e636c7564655f6564676573f56d696e636c7564655f6772617068f46c696e636c7564655f74657874f56a\
726571756573745f69645011111111111111111111111111111111667478
6e5f6964f6657472616365f56573636f7065655370616365";

fn hex(s: &str) -> Vec<u8> {
    let clean: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    assert!(clean.len().is_multiple_of(2), "hex literal has a half byte");
    (0..clean.len() / 2)
        .map(|i| u8::from_str_radix(&clean[i * 2..i * 2 + 2], 16).expect("hex digit"))
        .collect()
}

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
        state,
        tier,
        confidence: 0.75,
        valid_from_unix_nanos: 1_700_000_000_000_000_000,
        valid_to_unix_nanos: 0,
        evidence: vec![7u128],
    }
}

fn base_frame() -> RecallResponseFrame {
    RecallResponseFrame {
        shape: AnswerShapeWire::Passages,
        shape_disposition: ShapeDispositionWire::NotDeclared,
        empty_reason: None,
        emptied_by_state: None,
        cell: None,
        claims: Vec::new(),
        claims_next_cursor: Vec::new(),
        evidence_complete: true,
        memories: Vec::new(),
        is_final: true,
        cumulative_count: 0,
        estimated_remaining: None,
        trace: None,
    }
}

fn memory() -> MemoryResult {
    MemoryResult {
        memory_id: 7u128,
        text: "deploy with just deploy".into(),
        similarity_score: 0.5,
        confidence: 0.5,
        salience: 0.5,
        kind: MemoryKindWire::Episodic,
        space_id: [0x22; 16],
        session_id: 1,
        created_at_unix_nanos: 1_700_000_000_000_000_000,
        last_accessed_at_unix_nanos: 1_700_000_000_000_000_000,
        edges: None,
        contributing_retrievers: Vec::new(),
        fused_score: 0.0,
        rerank_score: None,
        salience_initial: 0.5,
        access_count: 0,
        lsn: 1,
        flags: 0x1,
        consolidated_at_unix_nanos: None,
        occurred_at_unix_nanos: None,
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
        kind_filter: None,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        request_id: None,
        txn_id: None,
        trace: false,
        act_as: None,
        scope: Default::default(),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        include_kb: false,
        kb_weight: None,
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

/// A frame a peer wrote before any shape existed still decodes, and reads as
/// the only thing it can have been: `PASSAGES`, declared by nobody. Its
/// `answer_kind` key is ignored rather than rejected.
#[test]
fn a_recall_frame_written_before_the_shape_existed_still_decodes() {
    let frame = decode_frame(&hex(LEGACY_RECALL_FRAME_HEX));
    assert_eq!(
        frame.shape,
        AnswerShapeWire::Passages,
        "every recall predating the shape was passages"
    );
    assert_eq!(frame.shape_disposition, ShapeDispositionWire::NotDeclared);
    assert_eq!(frame.empty_reason, None);
    assert_eq!(frame.emptied_by_state, None);
    assert_eq!(frame.cell, None);
    assert!(frame.claims.is_empty());
    assert!(frame.claims_next_cursor.is_empty());
    assert!(
        !frame.evidence_complete,
        "a frame that asserts nothing about its evidence must not read as complete"
    );
    // The old frame's own fields survive unchanged.
    assert!(frame.memories.is_empty());
    assert!(frame.is_final);
    assert_eq!(frame.cumulative_count, 0);
    assert_eq!(frame.estimated_remaining, Some(0));
    assert_eq!(frame.trace, None);
    // An old `answer_kind: None` frame is an empty PASSAGES, never the
    // explicit EMPTY: the wire it was written on could not express EMPTY.
    assert!(!frame.is_explicitly_empty());
}

/// A request a peer wrote before `want` existed still decodes, and declares
/// no shape and no cell — so it answers as passages, which is what it always
/// did.
#[test]
fn a_recall_request_written_before_the_want_existed_still_decodes() {
    let request = decode_request(&hex(LEGACY_RECALL_REQUEST_HEX));
    assert_eq!(request.want, None);
    assert_eq!(request.resolved_cell, None);
    assert!(request.claims_cursor.is_empty());
    // The old request's own fields survive unchanged.
    assert_eq!(request.cue_text, "what color is the sky");
    assert_eq!(request.subject_name, "sky");
    assert_eq!(request.max_results, 10);
    assert!(request.trace);
    assert_eq!(
        request.as_of_record_time_unix_nanos,
        Some(1_710_000_000_000_000_000)
    );
}

/// A caller that declares nothing pays nothing: the three request fields are
/// omitted from the map entirely, so an undeclared recall is byte-identical
/// to one from a peer that never had them, bar the one defaulted key.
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

/// A shape this build cannot name costs the one field and not the answer: a
/// peer one version ahead must still be readable.
#[test]
fn a_shape_a_newer_peer_names_does_not_destroy_the_frame() {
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

    let frame = decode_frame(&bytes);
    assert_eq!(
        frame.shape,
        AnswerShapeWire::Unknown,
        "an unnameable shape reads as unknown"
    );
    assert_eq!(frame.memories.len(), 1, "the rest of the frame survives");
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

/// A want this build cannot name costs the one field and not the request, so
/// a server one version behind refuses a want it does not know instead of
/// failing to decode the frame at all.
#[test]
fn a_want_a_newer_peer_names_does_not_destroy_the_request() {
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
    bytes[value_at] = 9;

    let request = decode_request(&bytes);
    assert_eq!(request.want, Some(WantWire::Unknown));
    assert_eq!(request.cue_text, base_request().cue_text);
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
        confidence: 0.9,
        evidence: brain_protocol::EvidenceRefWire::Inline(vec![[0x07; 16]]),
        extractor_id: 0,
        extracted_at_unix_nanos: 1_700_000_000_000_000_000,
        schema_version: 1,
        valid_from_unix_nanos: 1_700_000_000_000_000_000,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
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
